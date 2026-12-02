"""ROS 2 simulation node: the capability lab served as Kinex devices.

The first part tests :class:`~sim2claw.capability.ros.sim_runtime.LabRuntime`
(the node's ROS-free core) and the start-up refusal in the uv environment: it
validates and collides exactly like ``SimArmDevice.execute``.

The node tests are skipped unless the pixi ``sim`` environment exists
(``ros2/.pixi/envs/sim``) and ``SIM2CLAW_RUN_ROS_SIM=1``. They launch
``ros2/launch_sim.sh`` in its own session on a random private ROS domain,
drive it from an rclpy client inside the pixi environment (read a joint state,
move the arm with a short in-range trajectory, stop it mid-motion, move the
gripper, read lamps JSON, one image frame, ``/clock`` and the world services)
and then stop everything, checking by process identity that nothing is left.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from sim2claw.capability.lab import GRIPPER_CLOSED_RAD, READY_POSE_LEFT, CapabilityLab
from sim2claw.capability.ros.sim_endpoints import (
    ARM_DEVICE,
    ARM_JOINT_NAMES,
    CAMERA_DEVICE,
    CLOCK_TOPIC,
    GRIPPER_DEVICE,
    GRIPPER_JOINT_NAME,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    OPERATIONS,
    PANEL_DEVICE,
    WORLD_DEVICE,
)
from sim2claw.capability.ros.sim_runtime import LabRuntime, domain_id, hardware_request
from sim2claw.capability.sim_device import FORCE_TOLERANCE_N, SimArmDevice
from sim2claw.capability.types import ExecutionStatus, JointTrajectory, TrajectoryPoint

REPO = Path(__file__).resolve().parents[1]
ROS2 = REPO / "ros2"
NODE_SCRIPT = ROS2 / "sim2claw_sim_node.py"
SHM_DIR = Path("/tmp/boost_interprocess")
PAN = ARM_JOINT_NAMES[0]

# wrist_flex -1.5 and shoulder_lift +1.0 over 5 s: the camera mount meets the
# panel housing at t = 4.02 s (found with SimArmDevice.execute).
COLLIDING_DELTAS = {"left_wrist_flex": -1.5, "left_shoulder_lift": 1.0}


# --------------------------------------------------------------------------
# start-up refusal


@pytest.mark.parametrize(
    ("argv", "env"),
    [
        (["--port", "/dev/tty.usbmodem5A7A0185861"], {}),
        (["--serial=/dev/cu.usbserial-0001"], {}),
        (["/dev/ttyACM0"], {}),
        (["--require-world", "COM3"], {}),
        (["--camera", "0"], {}),
        ([], {"FOLLOWER_PORT": "/dev/ttyACM0"}),
        ([], {"LEROBOT_ROBOT_PORT": "anything"}),
        ([], {"SIM2CLAW_CAMERA_INDEX": "0"}),
        ([], {"SOME_SETTING": "/dev/video0"}),
        ([], {"MOTOR_BUS": "/dev/ttyUSB0"}),
        (["/dev/ttyO1"], {}),
        (["--require-world", "/dev/ttymxc0"], {}),
        ([], {"SOME_SETTING": "/dev/rfcomm0"}),
        ([], {"SOME_SETTING": "/dev/ttyCH341USB0"}),
        ([], {"PATHS": "/usr/bin:/dev/ttyACM0"}),
    ],
)
def test_hardware_requests_are_refused(argv, env):
    problem = hardware_request(argv, env)
    assert problem and "simulation only" in problem and "physical gateway" in problem


def test_ordinary_arguments_and_environment_are_accepted():
    env = {
        "GPG_TTY": "/dev/ttys003",  # a terminal, not a hardware port
        "ROS_DOMAIN_ID": "61",
        "SIM2CLAW_STUDIO_PORT": "8080",
        "PATH": "/usr/bin:/bin",
        "MUJOCO_GL": "cgl",
        "EMPTY_SERIAL_PORT": "",
        # a "dev" directory is not a device node
        "PROJECT_PATH": "/Users/x/dev/video-tools/bin:/Users/x/dev/usb-notes",
        "LOG_FILE": "/Users/x/dev/ttyUSB-logs/run.txt",
    }
    argv = ["--require-world", "--ros-args", "-r", "__node:=sim", "--log-level", "info"]
    assert hardware_request(argv, env) == ""


def test_domain_id_defaults_to_61_and_is_checked():
    assert domain_id({}) == 61
    assert domain_id({"ROS_DOMAIN_ID": " 75 "}) == 75
    for bad in ("abc", "-1", "233", "1.5"):
        with pytest.raises(ValueError):
            domain_id({"ROS_DOMAIN_ID": bad})


# --------------------------------------------------------------------------
# LabRuntime (the node's ROS-free core)


def _goal(lab: CapabilityLab, deltas: dict[str, float]) -> np.ndarray:
    q = lab.joint_state().positions(ARM_JOINT_NAMES)
    for name, delta in deltas.items():
        q[ARM_JOINT_NAMES.index(name)] += delta
    return q


def _run(runtime: LabRuntime, seconds: float) -> list:
    events = []
    for _ in range(round(seconds / runtime.dt)):
        events += runtime.step()
    return events


def test_runtime_follows_an_in_range_trajectory():
    runtime = LabRuntime()
    start = runtime.lab.joint_state().positions(ARM_JOINT_NAMES)
    goal = _goal(runtime.lab, {PAN: 0.15})
    assert runtime.submit_trajectory(ARM_JOINT_NAMES, [(goal, 0.6)]) == ""
    assert runtime.active
    events = _run(runtime, 1.0)
    assert [e.kind for e in events] == ["succeeded"]
    assert not runtime.active
    final = runtime.lab.joint_state().positions(ARM_JOINT_NAMES)
    assert final[0] == pytest.approx(goal[0], abs=0.01)
    np.testing.assert_allclose(final[1:], start[1:], atol=0.01)


def test_runtime_rejects_what_sim_arm_device_rejects():
    runtime = LabRuntime()
    reference = SimArmDevice(CapabilityLab())
    command = runtime.command()
    high = float(runtime.lab.joint_limits[0, 1])
    out_of_range = JointTrajectory((PAN,), (TrajectoryPoint((high + 0.1,), 1.0),))
    problem = runtime.submit_trajectory((PAN,), [((high + 0.1,), 1.0)])
    expected = reference.execute(out_of_range)
    assert expected.status is ExecutionStatus.REJECTED
    assert problem == expected.message
    unknown = runtime.submit_trajectory(("left_elbow",), [((0.0,), 1.0)])
    assert unknown.startswith("unknown joints")
    assert "more than once" in runtime.submit_trajectory((PAN, PAN), [((-1.5, -1.5), 1.0)])
    assert "gripper" in runtime.submit_trajectory((PAN, GRIPPER_JOINT_NAME), [((-1.5, 0.0), 1.0)])
    assert "no points" in runtime.submit_trajectory((PAN,), [])
    assert "strictly increasing" in runtime.submit_trajectory((PAN,), [((-1.5,), 1.0), ((-1.4,), 1.0)])
    assert "non-finite" in runtime.submit_trajectory((PAN,), [((math.nan,), 1.0)])
    assert "width" in runtime.submit_trajectory((PAN,), [((-1.5, 0.0), 1.0)])
    assert not runtime.active
    np.testing.assert_array_equal(runtime.command(), command)


def test_runtime_collides_exactly_like_sim_arm_device_and_holds():
    runtime = LabRuntime()
    goal = _goal(runtime.lab, COLLIDING_DELTAS)
    reference_lab = CapabilityLab()
    reference = SimArmDevice(reference_lab).execute(
        JointTrajectory(ARM_JOINT_NAMES, (TrajectoryPoint(tuple(goal), 5.0),))
    )
    assert reference.status is ExecutionStatus.COLLISION

    assert runtime.submit_trajectory(ARM_JOINT_NAMES, [(goal, 5.0)]) == ""
    events = []
    while not events:
        events = runtime.step()
        assert runtime.time_s < 5.5
    (event,) = events
    assert event.kind == "collision"
    assert event.contacts == reference.disallowed_contacts
    assert runtime.time_s == pytest.approx(reference_lab.data.time)
    assert not runtime.active
    held = runtime.lab.joint_state().positions()
    # The arm holds where it stopped; the gripper (not in the contact) keeps
    # its target, as Kinex's gripper contract requires.
    np.testing.assert_allclose(runtime.command()[:5], held[:5])
    assert runtime.command()[5] == GRIPPER_CLOSED_RAD
    # The contact it stopped in is the new baseline. The arm's momentum may
    # push it in further for a step or two; each time it holds again, then
    # rests in contact.
    stopped_at = runtime.time_s
    settling = []
    for _ in range(round(0.5 / runtime.dt)):
        settling += [(runtime.time_s, e) for e in runtime.step()]
    assert all(e.kind == "collision" for _, e in settling)
    assert all(t < stopped_at + 0.05 for t, _ in settling)
    assert _run(runtime, 0.5) == []
    np.testing.assert_allclose(runtime.lab.joint_state().velocity, 0.0, atol=1e-3)
    np.testing.assert_allclose(
        runtime.lab.joint_state().positions(ARM_JOINT_NAMES), held[:5], atol=0.02
    )
    assert "left_camera_box2|panel_housing" in runtime.lab.disallowed_contact_pairs()


def _resting_in_contact() -> LabRuntime:
    """A runtime whose arm rests against the panel housing after a collision."""

    runtime = LabRuntime()
    goal = _goal(runtime.lab, COLLIDING_DELTAS)
    assert runtime.submit_trajectory(ARM_JOINT_NAMES, [(goal, 5.0)]) == ""
    while not runtime.step():
        pass
    _run(runtime, 0.5)
    return runtime


def _push_in(runtime: LabRuntime, *, stream_gripper: bool) -> tuple[float, float, list]:
    """Press 0.1 rad further in over 10 s; return (seconds to the first event,
    the largest contact force before it, the events)."""

    pushed = runtime.lab.joint_state().positions(ARM_JOINT_NAMES)
    pushed[ARM_JOINT_NAMES.index("left_shoulder_lift")] += 0.1
    assert runtime.submit_trajectory(ARM_JOINT_NAMES, [(pushed, 10.0)]) == ""
    start, worst = runtime.time_s, 0.0
    for _ in range(round(10.5 / runtime.dt)):
        if stream_gripper:  # the same target again and again, plus stops
            assert runtime.set_gripper_target(float(runtime.command()[5])) == ""
            runtime.stop_gripper()
        events = runtime.step()
        if events:
            return runtime.time_s - start, worst, events
        pairs = runtime.lab.disallowed_contact_pairs().values()
        worst = max(worst, sum(pair.normal_force_n for pair in pairs))
    return math.inf, worst, []


def test_streamed_gripper_commands_do_not_relax_the_contact_baseline():
    baseline = sum(
        pair.normal_force_n for pair in _resting_in_contact().lab.disallowed_contact_pairs().values()
    )
    alone = _push_in(_resting_in_contact(), stream_gripper=False)
    streamed = _push_in(_resting_in_contact(), stream_gripper=True)
    assert [e.kind for e in alone[2]] == ["collision"]
    assert [e.kind for e in streamed[2]] == ["collision"]
    assert streamed[0] == pytest.approx(alone[0])  # stopped at the same step
    assert streamed[1] <= baseline + FORCE_TOLERANCE_N + 1.0


def test_a_jaw_collision_also_holds_the_gripper(monkeypatch):
    runtime = LabRuntime()
    assert runtime.set_gripper_target(1.2) == ""
    _run(runtime, 0.2)  # the jaw is still opening
    jaw = sorted(name for name in runtime._jaw_geoms if "/" not in name)[0]
    calls = iter([[f"{jaw}|panel_housing"]])
    real = runtime.device.step_checked

    def step_checked(tolerated, *, record=True):
        real(tolerated, record=record)
        return next(calls, [])

    monkeypatch.setattr(runtime.device, "step_checked", step_checked)
    (event,) = runtime.step()
    assert event.kind == "collision" and "arm and gripper" in event.message
    measured = runtime.lab.joint_state().positions()
    np.testing.assert_allclose(runtime.command(), measured)
    assert runtime.command()[5] < 1.1  # the 1.2 rad target was replaced by the hold


def test_runtime_aborts_on_tracking_error_like_sim_arm_device():
    runtime = LabRuntime()
    goal = _goal(runtime.lab, {"left_shoulder_lift": 1.0})
    reference = SimArmDevice(CapabilityLab()).execute(
        JointTrajectory(ARM_JOINT_NAMES, (TrajectoryPoint(tuple(goal), 1.0),))
    )
    assert reference.status is ExecutionStatus.ABORTED
    assert runtime.submit_trajectory(ARM_JOINT_NAMES, [(goal, 1.0)]) == ""
    events = _run(runtime, 1.5)
    assert [e.kind for e in events] == ["aborted"]
    assert reference.message.split(" rad exceeds")[0] in events[0].message
    assert not runtime.active


def test_runtime_stop_holds_the_measured_posture():
    runtime = LabRuntime()
    goal = _goal(runtime.lab, {PAN: 0.6})
    assert runtime.submit_trajectory(ARM_JOINT_NAMES, [(goal, 3.0)]) == ""
    _run(runtime, 0.5)
    message = runtime.stop_arm()
    assert message.startswith("stopped the active trajectory")
    stopped = runtime.lab.joint_state().positions(ARM_JOINT_NAMES)
    np.testing.assert_allclose(runtime.command()[:5], stopped)
    assert _run(runtime, 1.0) == []
    after = runtime.lab.joint_state().positions(ARM_JOINT_NAMES)
    assert after[0] == pytest.approx(stopped[0], abs=0.01)
    assert after[0] < goal[0] - 0.3
    assert runtime.stop_arm().startswith("no active trajectory")


def test_runtime_gripper_target_persists_and_stop_keeps_it():
    runtime = LabRuntime()
    measured_before = runtime.lab.joint_state().positions()[5]
    assert runtime.stop_gripper().startswith("no grip target yet")
    assert runtime.command()[5] == pytest.approx(measured_before)
    low, high = runtime.lab.joint_limits[5]
    assert "outside its range" in runtime.set_gripper_target(high + 0.01)
    assert "outside its range" in runtime.set_gripper_target(math.inf)
    assert runtime.set_gripper_target(0.6) == ""
    assert _run(runtime, 1.0) == []
    assert runtime.lab.joint_state().positions()[5] == pytest.approx(0.6, abs=0.05)
    assert runtime.stop_gripper() == "keeping the active grip target"
    assert runtime.command()[5] == pytest.approx(0.6)


# --------------------------------------------------------------------------
# the node, in the pixi ROS 2 environment

PIXI = shutil.which("pixi")
RUN_NODE = (
    (ROS2 / ".pixi" / "envs" / "sim").is_dir()
    and PIXI is not None
    and os.environ.get("SIM2CLAW_RUN_ROS_SIM") == "1"
)
needs_ros = pytest.mark.skipif(
    not RUN_NODE, reason="needs ros2/.pixi/envs/sim, pixi on PATH and SIM2CLAW_RUN_ROS_SIM=1"
)
INTERFACES = ROS2 / "generated" / "kinex_interfaces" / "install" / "local_setup.bash"


def _pixi_env(domain: int) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
    env.update(ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    return env


def _processes() -> dict[int, tuple[float, str]]:
    """pid -> (start time in epoch seconds, command line)."""

    listing = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,lstart=,command="],
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
        check=True,
    ).stdout
    out = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) < 7:
            continue
        try:
            started = time.mktime(time.strptime(" ".join(fields[1:6]), "%a %b %d %H:%M:%S %Y"))
            out[int(fields[0])] = (started, " ".join(fields[6:]))
        except ValueError:
            continue
    return out


NODE_PID = re.compile(r"\[launch\] simulation node pid (\d+)")


def _ours(markers: tuple[str, ...], not_before: float, log: str) -> list[int]:
    """The node process this run started, if it is still alive: the pid its
    launcher logged, still running one of ``markers`` and started no earlier
    than the launch (``ps`` start times have one-second resolution). A bare
    pid, or a command line alone, could name another run's process."""

    pids = {int(match) for match in NODE_PID.findall(log)}
    return sorted(
        pid
        for pid, (started, command) in _processes().items()
        if pid in pids
        and started >= not_before - 1.0
        and any(marker in command for marker in markers)
    )


def _unheld(paths: list[Path]) -> list[Path]:
    """Our own ``paths`` that no live process maps or holds open.

    Paths are resolved first: macOS lsof reports ``/tmp/...`` as
    ``/private/tmp/...``. Other users' files are never ours to judge (lsof
    cannot see their processes).
    """

    mine = [Path(os.path.realpath(p)) for p in paths if p.exists() and p.stat().st_uid == os.getuid()]
    if not mine:
        return []
    listing = subprocess.run(
        ["lsof", "-Fn", "--", *map(str, mine)], capture_output=True, text=True
    ).stdout
    held = {line[1:] for line in listing.splitlines() if line.startswith("n")}
    return [path for path in mine if path.exists() and str(path) not in held]


CLEANUP = ROS2 / "fastdds_shm_cleanup.sh"


@pytest.mark.skipif(shutil.which("lsof") is None, reason="needs lsof")
def test_shm_cleanup_removes_only_this_runs_unheld_files(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "boost_interprocess"  # a symlinked directory, like /tmp on macOS
    link.symlink_to(real)
    (real / "fastdds_port_before").write_text("older run")
    snapshot = tmp_path / "snapshot"
    with snapshot.open("w") as out:
        subprocess.run([str(CLEANUP), "snapshot", str(link)], stdout=out, check=True)
    for name in ("fastdds_held", "fastdds_mapped", "fastdds_zombie", "other_file"):
        (real / name).write_bytes(b"\0" * 4096)
    (real / "fastdds_dir").mkdir()
    # One file held open by another process, one only memory-mapped by it.
    holder = subprocess.Popen(
        [shutil.which("python3") or "python3", "-c",
         "import mmap, os, sys, time\n"
         "held = open(sys.argv[1], 'rb')\n"
         "fd = os.open(sys.argv[2], os.O_RDWR)\n"
         "mapped = mmap.mmap(fd, 0)\n"
         "os.close(fd)\n"
         "print('ready', flush=True)\n"
         "time.sleep(60)\n",
         str(link / "fastdds_held"), str(link / "fastdds_mapped")],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "ready"
        cleaned = subprocess.run(
            [str(CLEANUP), "clean", str(link), str(snapshot)], capture_output=True, text=True, check=True
        )
        left = sorted(p.name for p in real.iterdir())
        assert left == [
            "fastdds_dir", "fastdds_held", "fastdds_mapped", "fastdds_port_before", "other_file"
        ], cleaned.stderr
        assert "removed 1 " in cleaned.stderr and "2 still in use" in cleaned.stderr
    finally:
        holder.kill()
        holder.wait()
    # Once nothing holds them, they go too; the older run's file never does.
    subprocess.run([str(CLEANUP), "clean", str(link), str(snapshot)], capture_output=True, check=True)
    assert sorted(p.name for p in real.iterdir()) == ["fastdds_dir", "fastdds_port_before", "other_file"]


@needs_ros
def test_node_refuses_hardware_ports_before_starting_ros():
    for args, extra in (
        (["--port", "/dev/ttyUSB0"], {}),
        ([], {"FOLLOWER_PORT": "/dev/tty.usbmodem1"}),
    ):
        env = {**_pixi_env(61), "PYTHONPATH": str(REPO / "src"), **extra}
        completed = subprocess.run(
            [PIXI, "run", "--manifest-path", str(ROS2 / "pixi.toml"), "-e", "sim",
             "python", str(NODE_SCRIPT), *args],
            capture_output=True,
            text=True,
            env=env,
            cwd=REPO,
            timeout=120,
        )
        assert completed.returncode == 2, completed.stderr
        assert "refusing to start" in completed.stderr
        assert "simulation only" in completed.stderr


@needs_ros
def test_launcher_exits_with_the_nodes_status():
    not_before = time.time()
    env = {**_pixi_env(random.SystemRandom().randint(62, 101)), "FOLLOWER_PORT": "/dev/ttyACM0"}
    completed = subprocess.run(
        [str(ROS2 / "launch_sim.sh"), "--no-world"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        timeout=180,
        start_new_session=True,
    )
    assert completed.returncode == 2, completed.stderr[-4000:]
    assert "refusing to start" in completed.stderr
    assert "simulation node exited with status 2" in completed.stderr
    assert "[launch] stopped" in completed.stderr
    assert NODE_PID.search(completed.stderr)
    assert not _ours((str(NODE_SCRIPT),), not_before, completed.stderr)


CAMERA_FAILURE = r'''
import sys, threading
sys.path.insert(0, sys.argv[1])
import sim2claw_sim_node as node_module

class Log:
    def __init__(self):
        self.errors = []
    def error(self, message):
        self.errors.append(message)

class Node:
    failure = ""
    log = Log()
    def get_logger(self):
        return self.log
    def _render_frames(self, stop):
        raise RuntimeError("renderer lost its GL context")

node, stop = Node(), threading.Event()
node_module.SimNode._camera_loop(node, stop)
assert stop.is_set(), "the node was not stopped"
assert node.failure == "panel camera failed"
assert "renderer lost its GL context" in node.log.errors[0]
print("ok")
'''


@needs_ros
def test_a_camera_failure_is_logged_and_stops_the_node(tmp_path):
    script = tmp_path / "camera_failure.py"
    script.write_text(CAMERA_FAILURE)
    completed = subprocess.run(
        [PIXI, "run", "--manifest-path", str(ROS2 / "pixi.toml"), "-e", "sim",
         "python", str(script), str(ROS2)],
        capture_output=True,
        text=True,
        env={**_pixi_env(61), "PYTHONPATH": str(REPO / "src")},
        cwd=tmp_path,
        timeout=120,
    )
    assert completed.returncode == 0 and completed.stdout.strip() == "ok", completed.stderr[-4000:]


CLIENT = r'''
import json, math, sys, threading, time
import rclpy
from builtin_interfaces.msg import Duration
from custom_interfaces.srv import Now, Wait
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

cfg = json.loads(sys.argv[1])
t0 = time.monotonic()
timing = {}
rclpy.init()
node = rclpy.create_node("sim2claw_sim_node_test_client")
cond = threading.Condition()
latest = {}

def qos(q):
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=q["depth"],
        reliability=ReliabilityPolicy.RELIABLE if q["reliability"] == "reliable" else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if q["durability"] == "transient_local" else DurabilityPolicy.VOLATILE)

def keep(key):
    def callback(msg):
        with cond:
            seq = latest.get(key, (None, 0, 0))[2] + 1
            latest[key] = (msg, time.monotonic(), seq)
            cond.notify_all()
    return callback

TYPES = {"arm": JointState, "gripper": JointState, "lamps": String, "image": Image, "clock": Clock}
for key, spec in cfg["subscribe"].items():
    node.create_subscription(TYPES[key], spec["endpoint"], keep(key), qos(spec["qos"]))
target_pub = node.create_publisher(JointTrajectory, cfg["joint_target"]["endpoint"], qos(cfg["joint_target"]["qos"]))
grip_pub = node.create_publisher(Float64, cfg["gripper_target"]["endpoint"], qos(cfg["gripper_target"]["qos"]))
clients = {
    "arm_stop": node.create_client(Trigger, cfg["arm_stop"]),
    "gripper_stop": node.create_client(Trigger, cfg["gripper_stop"]),
    "now": node.create_client(Now, cfg["now"]),
    "wait": node.create_client(Wait, cfg["wait"]),
    "world_stop": node.create_client(Trigger, cfg["world_stop"]),
}
executor = MultiThreadedExecutor(num_threads=3)
executor.add_node(node)
spinner = threading.Thread(target=executor.spin, daemon=True)
spinner.start()

def wait_for(key, predicate=lambda msg: True, after=0, timeout=30.0):
    deadline = time.monotonic() + timeout
    with cond:
        while True:
            item = latest.get(key)
            if item and item[2] > after and predicate(item[0]):
                return item[0]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no matching {key} message in {timeout} s")
            cond.wait(remaining)

def seq(key):
    with cond:
        return latest.get(key, (None, 0, 0))[2]

def call(name, request, timeout=15.0):
    future = clients[name].call_async(request)
    deadline = time.monotonic() + timeout
    while not future.done():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{name} did not answer in {timeout} s")
        time.sleep(0.01)
    return future.result()

def pan(msg):
    return msg.position[msg.name.index(cfg["pan"])]

def trajectory(names, positions, seconds):
    msg = JointTrajectory()
    msg.joint_names = list(names)
    point = JointTrajectoryPoint()
    point.positions = [float(v) for v in positions]
    point.time_from_start = Duration(sec=int(seconds), nanosec=int(round((seconds % 1) * 1e9)))
    msg.points = [point]
    return msg

def publish_when_matched(publisher, msg, timeout=10.0):
    deadline = time.monotonic() + timeout
    while publisher.get_subscription_count() < 1:
        if time.monotonic() > deadline:
            raise TimeoutError("the node never subscribed")
        time.sleep(0.01)
    publisher.publish(msg)

out = {}
try:
    arm = wait_for("arm", timeout=60.0)
    timing["first_joint_state_s"] = time.monotonic() - t0
    out["arm_names"] = list(arm.name)
    out["arm_positions"] = list(arm.position)
    out["arm_stamp_s"] = arm.header.stamp.sec + arm.header.stamp.nanosec * 1e-9
    gripper = wait_for("gripper")
    out["gripper_names"] = list(gripper.name)
    out["gripper_position"] = gripper.position[0]
    clock = wait_for("clock")
    out["clock_s"] = clock.clock.sec + clock.clock.nanosec * 1e-9
    lamps = wait_for("lamps")
    out["lamps"] = json.loads(lamps.data)
    t = time.monotonic()
    image = wait_for("image", after=seq("image"))
    timing["image_wait_s"] = time.monotonic() - t
    pixels = bytes(image.data)
    out["image"] = {"width": image.width, "height": image.height, "encoding": image.encoding,
                    "step": image.step, "bytes": len(pixels), "frame_id": image.header.frame_id,
                    "mean": sum(pixels[::97]) / len(pixels[::97])}
    for name, client in clients.items():
        if not client.wait_for_service(timeout_sec=30.0):
            raise TimeoutError(f"service {name} not available")
    timing["services_ready_s"] = time.monotonic() - t0

    # World time: now, a timed wait, a rejected second wait, a cancelled wait.
    before = call("now", Now.Request())
    out["now"] = {"time_s": before.time_s, "used_s_nan": math.isnan(before.used_s), "max_s_nan": math.isnan(before.max_s)}
    t = time.monotonic()
    reply = call("wait", Wait.Request(seconds=0.5))
    out["wait"] = {"success": reply.success, "advanced_s": reply.time_s - before.time_s,
                   "wall_s": time.monotonic() - t, "ended": len(reply.ended)}
    pending = clients["wait"].call_async(Wait.Request(seconds=math.inf))
    time.sleep(0.3)
    second = call("wait", Wait.Request(seconds=0.0))
    cancel = call("world_stop", Trigger.Request())
    deadline = time.monotonic() + 5.0
    while not pending.done() and time.monotonic() < deadline:
        time.sleep(0.01)
    first = pending.result()
    out["wait_cancel"] = {"second_success": second.success, "second_message": second.message,
                          "stop_success": cancel.success, "first_success": first.success,
                          "first_message": first.message}

    # A rejected trajectory changes nothing.
    start = pan(wait_for("arm", after=seq("arm")))
    publish_when_matched(target_pub, trajectory([cfg["pan"]], [cfg["pan_high"] + 0.2], 1.0))
    time.sleep(0.5)
    out["rejected_pan_change"] = pan(wait_for("arm", after=seq("arm"))) - start

    # A short in-range trajectory moves the arm.
    goal = start + 0.15
    t = time.monotonic()
    publish_when_matched(target_pub, trajectory([cfg["pan"]], [goal], 0.6))
    wait_for("arm", lambda m: pan(m) > start + 0.05, after=seq("arm"), timeout=10.0)
    timing["motion_visible_s"] = time.monotonic() - t
    settled = wait_for("arm", lambda m: abs(pan(m) - goal) < 0.01, after=seq("arm"), timeout=10.0)
    timing["motion_settled_s"] = time.monotonic() - t
    out["moved"] = {"start": start, "goal": goal, "final": pan(settled)}

    # stop: hold the measured posture mid-motion.
    publish_when_matched(target_pub, trajectory([cfg["pan"]], [start], 3.0))
    wait_for("arm", lambda m: pan(m) < goal - 0.03, after=seq("arm"), timeout=10.0)
    t = time.monotonic()
    stop = call("arm_stop", Trigger.Request())
    timing["arm_stop_call_s"] = time.monotonic() - t
    at_stop = pan(wait_for("arm", after=seq("arm")))
    time.sleep(0.6)
    later = pan(wait_for("arm", after=seq("arm")))
    out["stop"] = {"success": stop.success, "message": stop.message, "at_stop": at_stop,
                   "later": later, "start": start}

    # The gripper follows a target; its stop keeps the target.
    publish_when_matched(grip_pub, Float64(data=0.6))
    t = time.monotonic()
    grip = wait_for("gripper", lambda m: m.position[0] > 0.3, after=seq("gripper"), timeout=10.0)
    timing["gripper_visible_s"] = time.monotonic() - t
    gstop = call("gripper_stop", Trigger.Request())
    out["gripper"] = {"moved_to": grip.position[0], "stop_success": gstop.success, "stop_message": gstop.message}
    out["lamps_after"] = json.loads(wait_for("lamps", after=seq("lamps")).data)
finally:
    timing["client_total_s"] = time.monotonic() - t0
    out["timing"] = timing
    print(json.dumps(out), flush=True)
    executor.shutdown(timeout_sec=5.0)
    node.destroy_node()
    rclpy.shutdown()
'''


def _client_config() -> dict:
    def spec(device: str, operation: str) -> dict:
        op = OPERATIONS[device][operation]
        return {"endpoint": op.endpoint, "qos": vars(op.qos)}

    lab_high = float(CapabilityLab().joint_limits[0, 1])
    return {
        "subscribe": {
            "arm": spec(ARM_DEVICE, "joint_state"),
            "gripper": spec(GRIPPER_DEVICE, "joint_state"),
            "lamps": spec(PANEL_DEVICE, "lamps"),
            "image": spec(CAMERA_DEVICE, "image"),
            "clock": {
                "endpoint": CLOCK_TOPIC,
                "qos": {"depth": 1, "reliability": "reliable", "durability": "transient_local"},
            },
        },
        "joint_target": spec(ARM_DEVICE, "joint_target"),
        "gripper_target": spec(GRIPPER_DEVICE, "target"),
        "arm_stop": OPERATIONS[ARM_DEVICE]["stop"].endpoint,
        "gripper_stop": OPERATIONS[GRIPPER_DEVICE]["stop"].endpoint,
        "now": OPERATIONS[WORLD_DEVICE]["now"].endpoint,
        "wait": OPERATIONS[WORLD_DEVICE]["wait"].endpoint,
        "world_stop": OPERATIONS[WORLD_DEVICE]["stop"].endpoint,
        "pan": PAN,
        "pan_high": lab_high,
    }


@needs_ros
def test_node_serves_the_lab_as_kinex_devices(tmp_path):
    domain = random.SystemRandom().randint(62, 101)  # private, inside the portable 0..101 range
    log_path = tmp_path / "launch.log"
    client_path = tmp_path / "client.py"
    client_path.write_text(CLIENT)
    env = {**_pixi_env(domain), "ROS_LOG_DIR": str(tmp_path / "ros_logs")}
    shm_before = set(os.listdir(SHM_DIR)) if SHM_DIR.is_dir() else set()
    markers = (str(NODE_SCRIPT),)
    not_before = time.time()
    started = time.monotonic()
    with log_path.open("w") as log:
        launcher = subprocess.Popen(
            [str(ROS2 / "launch_sim.sh")],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
            cwd=REPO,
        )
    client = None
    try:
        # The launcher builds the Kinex interfaces first when they are missing.
        while not INTERFACES.is_file() or "[launch] simulation node pid" not in log_path.read_text():
            if launcher.poll() is not None:
                pytest.fail(f"launcher exited early:\n{log_path.read_text()[-4000:]}")
            if time.monotonic() - started > 300.0:
                pytest.fail(f"launcher not running in 300 s:\n{log_path.read_text()[-4000:]}")
            time.sleep(0.2)
        launched_s = time.monotonic() - started
        client = subprocess.run(
            [PIXI, "run", "--manifest-path", str(ROS2 / "pixi.toml"), "-e", "sim", "bash", "-c",
             '. "$1" && exec python "$2" "$3"', "client", str(INTERFACES), str(client_path),
             json.dumps(_client_config())],
            capture_output=True,
            text=True,
            env=env,
            cwd=tmp_path,
            timeout=240,
        )
        assert client.returncode == 0, f"{client.stderr[-4000:]}\n{log_path.read_text()[-4000:]}"
        result = json.loads(client.stdout.strip().splitlines()[-1])
    finally:
        stop_started = time.monotonic()
        launcher.send_signal(signal.SIGTERM)
        try:
            launcher.wait(timeout=30)
        except subprocess.TimeoutExpired:
            # Still alive and unreaped, so its process group id is still ours.
            os.killpg(launcher.pid, signal.SIGKILL)
            launcher.wait()
        stop_s = time.monotonic() - stop_started
        leftovers = _ours(markers, not_before, log_path.read_text())
        for pid in leftovers:
            os.kill(pid, signal.SIGKILL)
    launch_log = log_path.read_text()
    timing = result["timing"]
    print(
        f"\nsim node: launcher to node start {launched_s:.1f} s; client: first joint state "
        f"{timing['first_joint_state_s']:.2f} s, services ready {timing['services_ready_s']:.2f} s, "
        f"motion visible {timing['motion_visible_s']:.3f} s, settled {timing['motion_settled_s']:.3f} s, "
        f"gripper visible {timing['gripper_visible_s']:.3f} s, client total {timing['client_total_s']:.1f} s; "
        f"wait(0.5) took {result['wait']['wall_s']:.3f} s wall; shutdown {stop_s:.2f} s "
        f"(ROS domain {domain})"
    )
    assert not leftovers, f"processes the launcher left behind: {leftovers}"
    assert NODE_PID.search(launch_log)
    assert not _ours(markers, not_before, launch_log)
    assert "[sim-node] stopped" in launch_log and "[launch] stopped" in launch_log
    shm_after = set(os.listdir(SHM_DIR)) if SHM_DIR.is_dir() else set()
    new_files = sorted(SHM_DIR / n for n in shm_after - shm_before if n.startswith("fastdds_"))
    assert not _unheld(new_files), "Fast DDS shared-memory files this run left behind"

    # joint states: five prefixed arm joints at the lab's ready pose
    assert result["arm_names"] == list(ARM_JOINT_NAMES)
    ready = [READY_POSE_LEFT[name] for name in ARM_JOINT_NAMES]
    np.testing.assert_allclose(result["arm_positions"], ready, atol=0.05)
    assert result["gripper_names"] == [GRIPPER_JOINT_NAME]
    assert result["clock_s"] >= 0.0 and result["arm_stamp_s"] >= 0.0
    # lamps and camera
    assert result["lamps"] == {"lamp_a": False, "lamp_b": False, "lamp_c": False}
    assert result["lamps_after"].keys() == result["lamps"].keys()
    image = result["image"]
    assert (image["width"], image["height"], image["encoding"]) == (IMAGE_WIDTH, IMAGE_HEIGHT, "rgb8")
    assert image["step"] == IMAGE_WIDTH * 3 and image["bytes"] == IMAGE_WIDTH * IMAGE_HEIGHT * 3
    assert image["frame_id"] == f"{CAMERA_DEVICE}/base" and image["mean"] > 10.0
    # world
    assert result["now"]["time_s"] > 0.0 and result["now"]["used_s_nan"] and result["now"]["max_s_nan"]
    wait = result["wait"]
    assert wait["success"] and wait["ended"] == 0 and wait["advanced_s"] >= 0.5 - 1e-6
    assert 0.4 < wait["wall_s"] < 1.5  # real time
    cancel = result["wait_cancel"]
    assert not cancel["second_success"] and "pending" in cancel["second_message"]
    assert cancel["stop_success"] and not cancel["first_success"] and cancel["first_message"] == "cancelled"
    # commands
    assert abs(result["rejected_pan_change"]) < 0.01
    assert "rejected so101_left joint_target" in launch_log and "outside its range" in launch_log
    moved = result["moved"]
    assert moved["final"] == pytest.approx(moved["goal"], abs=0.01)
    stop = result["stop"]
    assert stop["success"] and stop["message"].startswith("stopped the active trajectory")
    assert stop["later"] == pytest.approx(stop["at_stop"], abs=0.01)
    assert stop["later"] > stop["start"] + 0.03  # it did not finish the trajectory
    gripper = result["gripper"]
    assert gripper["moved_to"] > 0.3 and gripper["stop_success"]
    assert gripper["stop_message"] == "keeping the active grip target"
