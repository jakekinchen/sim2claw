"""Direct Python joint control through the SO-101 follower gateway.

read_joints() is passive. run_controller() energizes the follower and calls
controller(elapsed_seconds, measured_positions) at 20 Hz. Return absolute
joint targets (body degrees, gripper percent), {} to retain the last target,
or None to release. Use a fast, nonblocking callback.
"""

from __future__ import annotations

import math
from queue import Empty, Queue
from threading import Thread
from collections.abc import Callable, Mapping

import numpy as np

from .digital_follower import (
    CONTROL_HZ, ROOT, follower_endpoint, make_digital_gateway, read_follower_passive,
)
from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS
from .sync_route import SyncRoute
from .sync_session import exclusive_session


def read_joints() -> dict:
    """Read the six encoders, retained targets and torque bits without writes."""
    with exclusive_session(ROOT):
        port, profile = follower_endpoint()
        report = read_follower_passive(port)
    return {**report, "port": port, "profile_sha256": profile, "joints": list(ROBOT_JOINTS)}


def _controller_worker(controller, requests, replies):
    while (request := requests.get()) is not None:
        try:
            update = controller(*request)
            replies.put((None if update is None else dict(update), None))
        except BaseException as error:
            replies.put((None, error))
            return


def run_controller(
    controller: Callable[[float, dict[str, float]], Mapping[str, float] | None],
    *,
    duration_s: float,
    trace: dict | None = None,
) -> int:
    """Return the command count. Supply an empty dict for last-sample and release evidence."""
    if not callable(controller) or not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Specify a controller and a positive finite duration_s.")
    if trace is not None and (type(trace) is not dict or trace):
        raise ValueError("Use a fresh, empty trace dictionary for each session.")
    with exclusive_session(ROOT):
        gateway = make_digital_gateway()
        route = SyncRoute(gateway.identity.follower_calibration_sha256)
        requests, replies = Queue(), Queue()
        worker = Thread(target=_controller_worker, args=(controller, requests, replies), daemon=True)
        worker.start()
        try:
            registration = gateway.arm_digital_leader(route=route, reuse_nearby_retained_goal=True)
            if trace is not None:
                trace["startup"] = registration
            target = np.array(registration["digital_leader_seed_degrees"], dtype=float)
            measured = dict(zip(ROBOT_JOINTS, registration["loaded_settle"][-1]["position"], strict=True))
            start = gateway.clock()
            samples = 0
            while True:
                due = start + (samples + 1) / CONTROL_HZ
                gateway.sleep(max(0.0, min(due, start + duration_s) - gateway.clock()))
                now = gateway.clock()
                if now - start >= duration_s:
                    break
                if now - due >= 1 / CONTROL_HZ:
                    raise PhysicalGatewayError("Controller missed its command interval.")
                if trace is not None:
                    trace["last_callback"] = {"host_monotonic_s": now, "measured": measured.copy()}
                requests.put((now - start, measured.copy()))
                deadline = min(due + 1 / CONTROL_HZ, start + duration_s)
                try:
                    updates, error = replies.get(timeout=max(0.0, deadline - gateway.clock()))
                except Empty as exc:
                    raise PhysicalGatewayError("Controller callback timed out.") from exc
                if error is not None:
                    raise error
                if updates is None:
                    break
                for joint, value in updates.items():
                    index = ROBOT_JOINTS.index(joint)
                    if not math.isfinite(value) or not gateway.lower_limits[index] <= value <= gateway.upper_limits[index]:
                        raise ValueError(f"Invalid calibrated target for {joint}: {value}")
                    target[index] = value
                now = gateway.clock()
                if now - start >= duration_s:
                    break
                if now - due >= 1 / CONTROL_HZ:
                    raise PhysicalGatewayError("Controller callback missed its command interval.")
                gateway.leader.set_target(target.copy())
                sample = gateway.sample(now - start)
                if trace is not None:
                    trace["last_completed_sample"] = sample
                measured = dict(zip(ROBOT_JOINTS, sample["follower_actual_position_degrees"], strict=True))
                samples += 1
            return samples
        finally:
            requests.put(None)
            if gateway.connected:
                release = gateway.release_with_trace()
                if trace is not None:
                    trace["release"] = release
                if release["errors"] or not release["all_off_sampled"]:
                    raise PhysicalGatewayError("Follower torque release could not be verified.", details=release)
            else:
                gateway.close()
