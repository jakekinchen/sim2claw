"""Direct Python joint control through the SO-101 follower gateway.

read_joints() is passive. run_controller() energizes the follower and calls
controller(elapsed_seconds, measured_positions) at 20 Hz. Return absolute
joint targets (body degrees, gripper percent), {} to retain the last target,
or None to release. Use a fast, nonblocking callback.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Callable, Mapping
from copy import copy
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Literal

import numpy as np

from . import sync_capture
from .digital_follower import (
    CONTROL_HZ, ROOT, follower_endpoint, make_digital_gateway, normalize_raw,
    read_follower_passive, validate_program,
)
from .learning_factory_artifacts import atomic_write_json, sha256_file
from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS
from .release_evidence import RAW_TOLERANCE, release_issue, startup_assessment
from .sync_route import SyncRoute
from .sync_session import exclusive_session
from .teleop_recording import _calibration_paths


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


def verify_release(release: dict, *, historical: bool = False) -> None:
    """Report a torque, observation or travel failure after gateway shutdown."""
    issue = release_issue(release, historical=historical)
    if issue:
        raise PhysicalGatewayError(issue, details=release)


def run_controller(
    controller: Callable[[float, dict[str, float]], Mapping[str, float] | None],
    *,
    duration_s: float,
    trace: dict | None = None,
    expected_start: dict | None = None,
    origin: Literal["retained", "measured"] = "retained",
    sync_stale_goals: bool = False,
) -> int:
    """Return the command count. An empty trace dict opts into per-sample and release evidence.

    Each completed sample pairs the retained callback target, gateway request,
    command and observation. Gateway timestamps are host events, not servo
    acknowledgements. Missing timestamps remain unknown.

    The bench-style measured origin initializes every callback target from
    the pre-enable encoders. An empty first update then requests that pose,
    including axes omitted from a partial update. Existing callers and
    frozen programs retain their stored targets by default. Set
    ``sync_stale_goals=True`` with ``origin="measured"`` to synchronize stale
    (>6 count) retained goals to the exact measured pose before enabling.
    """
    if origin not in ("retained", "measured"):
        raise ValueError("Choose a retained or measured controller origin.")
    if sync_stale_goals and origin != "measured":
        raise ValueError("Stale-goal synchronization requires origin='measured'.")
    use_retained_origin = origin == "retained"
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
        controller_fault = None
        try:
            bounds = {}
            if expected_start is not None:
                if (expected_start["profile_sha256"] != gateway.identity.follower_calibration_sha256
                        or expected_start["torque"] != [0] * 6
                        or expected_start["port"] != gateway.identity.follower_port):
                    raise PhysicalGatewayError("Expected a matching torque-off follower.")
                bounds = {
                    "expected_start_raw": list(expected_start["raw"]),
                    "body_travel_limit_degrees": 0.65,
                    "gripper_travel_limit": 0.6,
                }
                if use_retained_origin:
                    bounds["expected_retained_raw"] = list(expected_start["retained_goal_raw"])
                else:
                    bounds["preview_retained_raw"] = tuple(expected_start["retained_goal_raw"])
            registration = gateway.arm_digital_leader(
                route=route, reuse_nearby_retained_goal=use_retained_origin,
                sync_stale_goals_to_measured=sync_stale_goals, **bounds,
            )
            if trace is not None:
                trace["controller_origin"] = origin
                trace["startup"] = registration
                trace["samples"] = []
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
                    trace["samples"].append({
                        "t": now - start,
                        "callback_monotonic_s": trace["last_callback"]["host_monotonic_s"],
                        **({"retained_handoff": sample["retained_handoff"]}
                           if "retained_handoff" in sample else {}),
                        "desired": target.tolist(),
                        "requested": copy(sample.get("follower_requested_degrees")),
                        "command": copy(sample.get("follower_command_degrees")),
                        "actual": copy(sample["follower_actual_position_degrees"]),
                        "observability_timestamps": copy(sample.get("observability_timestamps")),
                    })
                measured = dict(zip(ROBOT_JOINTS, sample["follower_actual_position_degrees"], strict=True))
                samples += 1
            return samples
        except Exception as error:
            controller_fault = error
            raise
        finally:
            requests.put(None)
            try:
                if gateway.connected:
                    release = gateway.release_with_trace()
                    if trace is not None:
                        trace["release"] = release
                    verify_release(release)
                else:
                    gateway.close()
            finally:
                # An independent release fault can supersede the primary error.
                # Keep both observations without delaying the shutdown attempt.
                if trace is not None and "startup" in trace and controller_fault is not None:
                    trace["controller_fault"] = {
                        "type": type(controller_fault).__name__, "message": str(controller_fault),
                    }


def _bound_program(plan):
    if (plan["proof_class"] != "simulation" or plan["motion_authority"] is not False
            or plan["hz"] != CONTROL_HZ or not plan["sha256"]):
        raise ValueError("Use a frozen simulation plan at the direct controller's cadence.")
    expected = plan["start"]
    if (expected["proof_class"] != "physical_read_only"
            or expected["all_six_torque_off"] is not True
            or expected["torque"] != [0] * 6 or expected["joints"] != list(ROBOT_JOINTS)):
        raise ValueError("The plan requires an ordered, independently measured torque-off start.")
    calibration_path = _calibration_paths()["follower"]
    calibration_bytes = calibration_path.read_bytes()
    if hashlib.sha256(calibration_bytes).hexdigest() != expected["profile_sha256"]:
        raise ValueError("Follower calibration changed after the plan was frozen.")
    calibration = json.loads(calibration_bytes)
    issue = startup_assessment(expected)["issue"]
    if issue:
        raise ValueError("Frozen start failed retained-goal checks. " + issue)
    measured = normalize_raw(calibration, expected["raw"])
    retained = normalize_raw(calibration, expected["retained_goal_raw"])
    targets = np.asarray(plan["targets"], dtype=float)
    if (targets.ndim != 2 or targets.shape[1] != 6 or len(targets) < 2
            or not np.allclose(targets[0], retained, rtol=0, atol=1e-9)
            or not np.allclose(plan["measured"], measured, rtol=0, atol=1e-9)):
        raise ValueError("The plan must match the calibrated start and retained target.")
    limits = np.asarray(plan["limits"], dtype=float)
    lateness = float(plan.get("max_callback_lateness_s", 0.035))
    tracking = float(plan.get("wrist_error_stop_deg", 0.75))
    if (limits.shape != (6,) or not np.all(limits > 0)
            or not np.all(limits <= [0.65, 0.65, 0.65, 0.65, 2.0, 0.6])
            or not 0 < lateness <= 0.035 or not 0 < tracking <= 0.75):
        raise ValueError("The plan requires bounded travel, timing and wrist tracking limits.")
    if not np.all(np.abs(targets - measured) <= limits):
        raise ValueError("The program leaves the reviewed start envelope.")
    route = SyncRoute(expected["profile_sha256"])
    bounds = np.rad2deg(route.limits)
    bounds[5] = [0, 100]
    route.check_power_transition(measured, retained, lambda: None)
    validate_program(targets, *bounds.T, route)
    return expected, targets, measured, limits, lateness, tracking


def run_bound_session(
    prediction: Path, directory: Path, *, prediction_sha256: str, camera_helper: Path | None = None,
) -> dict:
    """Run an operator-authorized frozen program through the existing follower gateway.

    The plan is evidence, not authorization. Choose a new directory under runs/.
    The caller can score the completed receipt separately. Faults save a receipt
    and propagate to the caller, including interruptions after recording starts.
    """
    if not directory.resolve().is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Use a new experiment directory under runs/.")
    directory.mkdir(parents=True, exist_ok=False)
    destination = directory / "receipt.json"
    receipt = {
        "schema": "so101.bound_session.v1",
        "proof_class": "preflight",
        "created": datetime.now(UTC).isoformat(),
        "prediction_sha256": prediction_sha256,
        "status": "running",
        "passed": False,
        "trace": {},
        "cameras": {},
        "before": None,
        "after": None,
        "sent_samples": 0,
    }
    atomic_write_json(destination, receipt)
    try:
        data = prediction.read_bytes()
        if hashlib.sha256(data).hexdigest() != prediction_sha256:
            raise ValueError("Frozen prediction digest differs.")
        plan = json.loads(data)
        receipt["head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5,
        ).strip()
        sources = {str(ROOT / path): digest for path, digest in plan["sha256"].items()}
        runner_sources = [
            Path(__file__), Path(sync_capture.__file__),
            ROOT / sync_capture.CAMERA_CONFIG,
            *(Path(__file__).with_name(name) for name in (
                "digital_follower.py", "physical_gateway.py", "sync_route.py", "torque_readback.py",
                "release_evidence.py",
            )),
        ]
        for path in runner_sources:
            sources.setdefault(str(path), sha256_file(path))
        receipt["source_sha256"] = sources

        def verify_sources():
            for path, digest in sources.items():
                if sha256_file(Path(path)) != digest:
                    raise ValueError(f"Frozen source changed: {path}")

        verify_sources()
        expected, targets, measured_start, limits, lateness, tracking = _bound_program(plan)
        tick = 0
        with sync_capture.record_bound_cameras(ROOT, directory, receipt, helper=camera_helper) as check_cameras:
            before = receipt["before"] = read_joints()
            receipt["proof_class"] = "physical_read_only"
            if before != expected:
                raise PhysicalGatewayError("Fresh passive read differs from the frozen start.")
            verify_sources()
            check_cameras()

            def controller(elapsed, measured):
                nonlocal tick
                check_cameras()
                actual = np.asarray([measured[joint] for joint in ROBOT_JOINTS])
                if not np.all(np.abs(actual - measured_start) <= limits):
                    raise PhysicalGatewayError("Observed travel left the frozen start envelope.")
                if abs(actual[4] - targets[tick, 4]) > tracking:
                    raise PhysicalGatewayError("Wrist departed the frozen tracking limit.")
                if abs(elapsed - (tick + 1) / CONTROL_HZ) > lateness:
                    raise PhysicalGatewayError("Controller timing departed the frozen interval.")
                if tick == len(targets) - 1:
                    return None
                tick += 1
                return dict(zip(ROBOT_JOINTS, targets[tick], strict=True))

            receipt["start"] = time.monotonic()
            receipt["proof_class"] = "physical_wrist_characterization"
            try:
                run_controller(
                    controller, duration_s=(len(targets) + 1) / CONTROL_HZ,
                    trace=receipt["trace"], expected_start=expected,
                )
            finally:
                receipt["end"] = time.monotonic()
                receipt["sent_samples"] = len(receipt["trace"].get("samples", []))
                try:
                    receipt["after"] = read_joints()
                except Exception as error:
                    receipt["post_read_error"] = str(error)
                time.sleep(0.1)
        verify_sources()
        after = receipt["after"] or {}
        trace = receipt["trace"]
        if receipt["sent_samples"] != len(targets) - 1:
            raise PhysicalGatewayError("The frozen waveform did not complete.")
        stamps = np.asarray([
            [(sample["observability_timestamps"] or {}).get(name, np.nan) for name in (
                "follower_command_call_completed_monotonic_seconds",
                "follower_position_read_completed_monotonic_seconds",
            )]
            for sample in trace["samples"]
        ], dtype=float).ravel()
        if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
            raise PhysicalGatewayError("Command and observation clocks are incomplete or out of order.")
        issue = release_issue(trace["release"], after)
        if issue:
            raise PhysicalGatewayError(issue)
        if (after.get("retained_goal_raw") != expected["retained_goal_raw"]
                or np.max(np.abs(np.subtract(after["raw"], expected["retained_goal_raw"]))) > RAW_TOLERANCE):
            raise PhysicalGatewayError("Fresh torque-off read is outside the retained-goal envelope.")
        if (receipt["camera_errors"] or not receipt["cameras"]
                or any(not stream["first_host_s"] < receipt["start"] < receipt["end"] < stream["last_host_s"]
                       for stream in receipt["cameras"].values())):
            raise RuntimeError("Camera evidence did not cover the control interval.")
        receipt.update(status="complete", passed=True)
        return receipt
    except BaseException as error:
        receipt.update(status="failed", fault=repr(error), details=getattr(error, "details", None))
        raise
    finally:
        atomic_write_json(destination, receipt)
