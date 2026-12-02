#!/usr/bin/env python3
"""ROS 2 simulation node: the sim2claw capability lab as Kinex devices.

Runs inside the pixi ``sim`` environment (rclpy + MuJoCo 3.10.0) with the
repository's ``src/`` on ``PYTHONPATH``; ``ros2/launch_sim.sh`` starts it.
It owns one MuJoCo capability lab (``sim2claw.capability.lab``) and the left
arm's ``SimArmDevice``, steps physics at the model timestep paced by the wall
clock, publishes simulation time on ``/clock`` and serves the endpoints in
``sim2claw.capability.ros.sim_endpoints`` (the Kinex profiles in
``.kinex/devices/`` declare the same ones):

* ``/kinex/so101_left/joint_state`` (JointState, 5 arm joints, 50 Hz),
  ``/kinex/so101_left/joint_target`` (JointTrajectory), ``/kinex/so101_left/stop``;
* ``/kinex/so101_left_gripper/joint_state`` (50 Hz), ``.../target`` (Float64),
  ``.../stop``;
* ``/kinex/interface_panel/lamps`` (String, JSON ``{"lamp_a": bool, ...}``, 20 Hz);
* ``/kinex/panel_camera/image`` (Image, rgb8 320x240 of ``panel_cam``, 5 Hz);
* ``/kinex/sim_world/{now,wait,stop}`` (Kinex ``custom_interfaces``), when
  they are built (``ros2/build_kinex_interfaces.sh``).

Command semantics (validation, contact rule, stops) are those of
``sim2claw.capability.ros.sim_runtime.LabRuntime``; rejected commands are
logged as warnings and change nothing.

Authority: simulation only. The node opens no serial port, servo or camera,
and refuses to start when an argument or environment variable asks for a
hardware port. ``ROS_DOMAIN_ID`` comes from the environment (default 61) and
discovery is loopback only (``ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
import traceback
from typing import Any

import mujoco
import rclpy
from builtin_interfaces.msg import Time
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from sim2claw.capability.ros.sim_endpoints import (
    ARM_DEVICE,
    CAMERA_DEVICE,
    CLOCK_QOS,
    CLOCK_TOPIC,
    GRIPPER_DEVICE,
    IMAGE_ENCODING,
    IMAGE_HEIGHT,
    IMAGE_HZ,
    IMAGE_WIDTH,
    JOINT_STATE_HZ,
    LAMPS_HZ,
    NODE_NAME,
    OPERATIONS,
    PANEL_DEVICE,
    WORLD_DEVICE,
    Qos,
)
from sim2claw.capability.ros.sim_runtime import LabRuntime, domain_id, hardware_request

MAX_BACKLOG_S = 0.25  # fall further behind real time than this and the backlog is dropped
WAIT_TIME_TOLERANCE_S = 1e-6


def _qos(spec: Qos) -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=spec.depth,
        reliability=(
            ReliabilityPolicy.RELIABLE if spec.reliability == "reliable" else ReliabilityPolicy.BEST_EFFORT
        ),
        durability=(
            DurabilityPolicy.TRANSIENT_LOCAL
            if spec.durability == "transient_local"
            else DurabilityPolicy.VOLATILE
        ),
    )


def _stamp(seconds: float) -> Time:
    whole = int(math.floor(seconds))
    nanosec = min(int(round((seconds - whole) * 1e9)), 999_999_999)
    return Time(sec=whole, nanosec=nanosec)


def _seconds(duration: Any) -> float:
    return float(duration.sec) + float(duration.nanosec) * 1e-9


def _every(hz: float, dt: float) -> int:
    steps = round(1.0 / (hz * dt))
    if steps < 1 or not math.isclose(steps * dt * hz, 1.0, rel_tol=1e-6):
        raise ValueError(f"{hz} Hz is not a whole number of {dt} s physics steps")
    return steps


class SimNode(Node):
    """The node's ROS surface; physics runs in :meth:`run` on the calling thread."""

    def __init__(self, runtime: LabRuntime, world_interfaces: Any | None) -> None:
        super().__init__(NODE_NAME)
        self.runtime = runtime
        ops = OPERATIONS
        group = ReentrantCallbackGroup()

        def publisher(msg_type: Any, device: str, operation: str) -> Any:
            spec = ops[device][operation]
            return self.create_publisher(msg_type, spec.endpoint, _qos(spec.qos))

        self.arm_state = publisher(JointState, ARM_DEVICE, "joint_state")
        self.gripper_state = publisher(JointState, GRIPPER_DEVICE, "joint_state")
        self.lamps = publisher(String, PANEL_DEVICE, "lamps")
        self.image = publisher(Image, CAMERA_DEVICE, "image")
        self.clock = self.create_publisher(Clock, CLOCK_TOPIC, _qos(CLOCK_QOS))
        self.create_subscription(
            JointTrajectory,
            ops[ARM_DEVICE]["joint_target"].endpoint,
            self.on_joint_target,
            _qos(ops[ARM_DEVICE]["joint_target"].qos),
            callback_group=group,
        )
        self.create_subscription(
            Float64,
            ops[GRIPPER_DEVICE]["target"].endpoint,
            self.on_gripper_target,
            _qos(ops[GRIPPER_DEVICE]["target"].qos),
            callback_group=group,
        )
        self.create_service(
            Trigger, ops[ARM_DEVICE]["stop"].endpoint, self.on_arm_stop, callback_group=group
        )
        self.create_service(
            Trigger, ops[GRIPPER_DEVICE]["stop"].endpoint, self.on_gripper_stop, callback_group=group
        )
        # World waits block their callback until simulation time passes; the
        # reentrant group lets stop, commands and other waits run meanwhile.
        self._tick = threading.Condition()
        self._wait_pending = False
        self._wait_cancelled = False
        self._closing = False
        self.failure = ""  # why the node stopped itself, if it did
        self.world = world_interfaces is not None
        if world_interfaces is not None:
            now_srv, wait_srv = world_interfaces
            self.create_service(
                now_srv, ops[WORLD_DEVICE]["now"].endpoint, self.on_now, callback_group=group
            )
            self.create_service(
                wait_srv, ops[WORLD_DEVICE]["wait"].endpoint, self.on_wait, callback_group=group
            )
            self.create_service(
                Trigger, ops[WORLD_DEVICE]["stop"].endpoint, self.on_world_stop, callback_group=group
            )

    # ------------------------------------------------------------- commands
    def on_joint_target(self, msg: JointTrajectory) -> None:
        points = [(tuple(p.positions), _seconds(p.time_from_start)) for p in msg.points]
        problem = self.runtime.submit_trajectory(tuple(msg.joint_names), points)
        if problem:
            self.get_logger().warning(f"rejected {ARM_DEVICE} joint_target: {problem}")
        else:
            self.get_logger().info(
                f"{ARM_DEVICE}: trajectory over {list(msg.joint_names)}, "
                f"{len(points)} points, {points[-1][1]:.3f} s"
            )

    def on_gripper_target(self, msg: Float64) -> None:
        problem = self.runtime.set_gripper_target(float(msg.data))
        if problem:
            self.get_logger().warning(f"rejected {GRIPPER_DEVICE} target: {problem}")

    def on_arm_stop(self, _request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        response.success, response.message = True, self.runtime.stop_arm()
        return response

    def on_gripper_stop(self, _request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        response.success, response.message = True, self.runtime.stop_gripper()
        return response

    # ---------------------------------------------------------------- world
    def on_now(self, _request: Any, response: Any) -> Any:
        response.time_s, response.used_s, response.max_s = self.runtime.time_s, math.nan, math.nan
        return response

    def on_wait(self, request: Any, response: Any) -> Any:
        seconds = float(request.seconds)
        response.ended = []
        with self._tick:
            if self._wait_pending:
                success, message = False, "another wait is pending; world waits are sequential"
            elif math.isnan(seconds) or seconds < 0.0:
                success, message = False, "seconds must be nonnegative"
            else:
                self._wait_pending, self._wait_cancelled = True, False
                target = self.runtime.time_s + seconds
                first_step = self.runtime.steps
                while True:
                    if self._closing:
                        success, message = False, "the simulation node is shutting down"
                        break
                    if self._wait_cancelled:
                        success, message = False, "cancelled"
                        break
                    # Every wait, one of no seconds included, ends after a
                    # physics step: an observation barrier.
                    if (
                        self.runtime.steps > first_step
                        and self.runtime.time_s >= target - WAIT_TIME_TOLERANCE_S
                    ):
                        success, message = True, "ok"
                        break
                    self._tick.wait(timeout=0.1)
                self._wait_pending = False
        response.success, response.message, response.time_s = success, message, self.runtime.time_s
        return response

    def on_world_stop(self, _request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        with self._tick:
            pending = self._wait_pending
            self._wait_cancelled = pending
            self._tick.notify_all()
        response.success = True
        response.message = "cancelled the pending wait" if pending else "no wait is pending"
        return response

    def close(self) -> None:
        """Release blocked waits so the executor can shut down."""

        with self._tick:
            self._closing = True
            self._tick.notify_all()

    # --------------------------------------------------------------- physics
    def run(self, stop: threading.Event) -> None:
        """Step physics in real time until ``stop`` is set, publishing as it goes.

        The camera renders on its own thread (MuJoCo releases the GIL while
        rendering), so a 30-50 ms frame never holds physics back.
        """

        runtime = self.runtime
        dt = runtime.dt
        joint_every = _every(JOINT_STATE_HZ, dt)
        lamps_every = _every(LAMPS_HZ, dt)
        log = self.get_logger()
        dropped_s = 0.0
        camera = threading.Thread(target=self._camera_loop, args=(stop,), name="panel-camera")
        self._publish_clock()
        self._publish_joints()
        self._publish_lamps()
        camera.start()
        try:
            start = time.monotonic()
            done = 0
            while not stop.is_set():
                due = int((time.monotonic() - start) / dt) - done
                if due * dt > MAX_BACKLOG_S:
                    # A stall (e.g. the machine was busy): resume real time from
                    # here instead of racing to catch up.
                    dropped_s += (due - 1) * dt
                    start += (due - 1) * dt
                    log.warning(
                        f"physics fell {due * dt:.3f} s behind real time; dropped that backlog "
                        f"({dropped_s:.3f} s so far)",
                        throttle_duration_sec=5.0,
                    )
                    due = 1
                for _ in range(max(0, due)):
                    for event in runtime.step():
                        if event.kind == "succeeded":
                            log.info(f"{ARM_DEVICE}: {event.message}")
                        else:
                            detail = f" ({', '.join(event.contacts)})" if event.contacts else ""
                            log.warning(f"{ARM_DEVICE}: {event.kind}: {event.message}{detail}")
                    done += 1
                    self._publish_clock()
                    if done % joint_every == 0:
                        self._publish_joints()
                    if done % lamps_every == 0:
                        self._publish_lamps()
                if due > 0:
                    with self._tick:
                        self._tick.notify_all()
                delay = start + (done + 1) * dt - time.monotonic()
                if delay > 0.0:
                    stop.wait(delay)
        finally:
            stop.set()
            camera.join()

    def _camera_loop(self, stop: threading.Event) -> None:
        """Render ``panel_cam`` every 1/IMAGE_HZ s of simulation time.

        A failure here is logged and stops the whole node (a camera device
        that silently stops publishing would look like a stalled simulation).
        """

        try:
            self._render_frames(stop)
        except Exception:  # noqa: BLE001 - report any failure, then stop the node
            self.failure = "panel camera failed"
            self.get_logger().error(f"{self.failure}:\n{traceback.format_exc()}")
            stop.set()

    def _render_frames(self, stop: threading.Event) -> None:
        period = 1.0 / IMAGE_HZ
        renderer = mujoco.Renderer(self.runtime.lab.model, IMAGE_HEIGHT, IMAGE_WIDTH)
        try:
            due = 0.0
            while not stop.is_set():
                now = self.runtime.time_s
                if now + WAIT_TIME_TOLERANCE_S >= due:
                    self._publish_image(renderer)
                    # A frame slower than the period skips frames, never queues them.
                    due = max(due + period, math.floor(now / period) * period + period)
                stop.wait(0.005)
        finally:
            renderer.close()

    def _publish_clock(self) -> None:
        self.clock.publish(Clock(clock=_stamp(self.runtime.time_s)))

    def _publish_joints(self) -> None:
        for publisher, reading in zip((self.arm_state, self.gripper_state), self.runtime.joint_readings()):
            msg = JointState()
            msg.header.stamp = _stamp(reading.time_s)
            msg.name = list(reading.name)
            msg.position = list(reading.position)
            msg.velocity = list(reading.velocity)
            publisher.publish(msg)

    def _publish_lamps(self) -> None:
        lamps, _ = self.runtime.lamps()
        self.lamps.publish(String(data=json.dumps(lamps, sort_keys=True)))

    def _publish_image(self, renderer: mujoco.Renderer) -> None:
        shown = self.runtime.update_scene(renderer)
        pixels = renderer.render()
        msg = Image()
        msg.header.stamp = _stamp(shown)
        msg.header.frame_id = f"{CAMERA_DEVICE}/base"
        msg.height, msg.width = int(pixels.shape[0]), int(pixels.shape[1])
        msg.encoding = IMAGE_ENCODING
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = pixels.tobytes()
        self.image.publish(msg)


def _world_interfaces(required: bool) -> Any | None:
    try:
        from custom_interfaces.srv import Now, Wait
    except ImportError as exc:
        if required:
            raise SystemExit(f"[sim-node] Kinex custom_interfaces are required but missing: {exc}")
        sys.stderr.write(
            "[sim-node] Kinex custom_interfaces not built: serving no sim_world device "
            "(see ros2/build_kinex_interfaces.sh)\n"
        )
        return None
    return Now, Wait


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    problem = hardware_request(argv, os.environ)
    if problem:
        sys.stderr.write(f"[sim-node] refusing to start: {problem}\n")
        return 2
    try:
        domain = domain_id(os.environ)
    except ValueError as exc:
        sys.stderr.write(f"[sim-node] {exc}\n")
        return 2
    parser = argparse.ArgumentParser(description="sim2claw ROS 2 simulation node (simulation only)")
    parser.add_argument(
        "--require-world",
        action="store_true",
        help="exit unless Kinex custom_interfaces are importable (the sim_world device)",
    )
    args = parser.parse_args(remove_ros_args(args=["sim2claw_sim_node", *argv])[1:])
    world = _world_interfaces(args.require_world)

    # A private, loopback-only ROS graph.
    os.environ["ROS_DOMAIN_ID"] = str(domain)
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(args=["sim2claw_sim_node", *argv], signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()

    def on_signal(_signum: int, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    node = SimNode(LabRuntime(), world)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, name="rclpy-spin", daemon=True)
    spinner.start()
    devices = "so101_left, so101_left_gripper, interface_panel, panel_camera"
    sys.stderr.write(
        f"[sim-node] serving {devices}{', sim_world' if node.world else ''} on ROS domain "
        f"{domain} (loopback); physics dt {node.runtime.dt} s, simulation only\n"
    )
    sys.stderr.flush()
    try:
        node.run(stop)
    finally:
        node.close()
        executor.shutdown(timeout_sec=5.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        sys.stderr.write(f"[sim-node] stopped{': ' + node.failure if node.failure else ''}\n")
    return 1 if node.failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
