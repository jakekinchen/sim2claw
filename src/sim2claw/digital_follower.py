"""Digital leader driving the physical SO-101 follower through the reviewed gateway.

No physical leader is opened. The leader is an in-process source seeded once
from the follower's measured torque-off pose; a precompiled program then moves
that target and the gateway sends each sample as an exact, checked command.

Default and ``--read-only`` modes send no register writes. ``--execute`` needs a
pinned independent review of these exact bindings and an operator confirmation
at the supply cutoff that is at most 60 seconds old when torque is requested.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

from .physical_gateway import (
    BODY_COMMAND_RATE_LIMIT_DEG_S,
    BODY_EXCURSION_LIMIT_DEG,
    GRIPPER_COMMAND_RATE_LIMIT_S,
    GRIPPER_EXCURSION_LIMIT,
    WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S,
    WRIST_ROLL_EXCURSION_LIMIT_DEG,
    GatewayIdentity,
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
    inspect_isolated_servo_read_only,
    shortest_delta_degrees,
)

ROOT = Path(__file__).resolve().parents[2]
SCOPE = "digital_leader_whole_arm_follow_v1"
DIGITAL_LEADER_PORT = "in-process://digital-leader"
DIGITAL_LEADER_SHA256 = sha256(b"sim2claw.digital_leader.v1").hexdigest()
FOLLOWER_ADAPTER_SERIAL = "5B3D044814"
CONFIRMATION_MAX_AGE_SECONDS = 60.0
CAMERA_READY_TIMEOUT_SECONDS = 40.0
CONTROL_HZ = 20.0
MOVE_OBSERVED_FRACTION = 0.75


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PhysicalGatewayError(message)


class DigitalLeaderBus:
    """Stands in for the leader bus. It has no port and no torque."""

    in_process_command_source = True

    def __init__(self) -> None:
        self.is_connected = False

    def connect(self) -> None:
        self.is_connected = True

    def disable_torque(self, *, num_retry: int = 0, motors: Any = None) -> None:
        del num_retry, motors

    def disconnect(self, _disable_torque: bool = True) -> None:
        self.is_connected = False


class DigitalLeader:
    """Frozen command source. It never reads the follower after seeding."""

    is_calibrated = True

    def __init__(self) -> None:
        self.bus = DigitalLeaderBus()
        self.anchor: np.ndarray | None = None
        self.target: np.ndarray | None = None

    def seed(self, pose: np.ndarray) -> None:
        pose = np.array(pose, dtype=np.float64)
        require(self.anchor is None, "The digital leader is seeded once per session.")
        require(pose.shape == (6,) and bool(np.all(np.isfinite(pose))), "Invalid digital-leader seed.")
        self.anchor, self.target = pose.copy(), pose.copy()

    def set_target(self, pose: np.ndarray) -> None:
        pose = np.array(pose, dtype=np.float64)
        require(self.anchor is not None, "The digital leader has no measured seed.")
        require(pose.shape == (6,) and bool(np.all(np.isfinite(pose))), "Invalid digital-leader target.")
        self.target = pose

    def get_action(self) -> dict[str, float]:
        require(self.target is not None, "The digital leader has no measured seed.")
        return {f"{joint}.pos": float(v) for joint, v in zip(ROBOT_JOINTS, self.target, strict=True)}


@dataclass(frozen=True)
class ProgramSpec:
    """Hold, one smooth out-and-back move on a single joint, hold to the end."""

    joint: str = "wrist_roll"
    delta: float = 8.0
    duration_seconds: float = 20.0
    lead_in_seconds: float = 4.0
    move_seconds: float = 2.0
    dwell_seconds: float = 2.0

    def as_dict(self) -> dict[str, Any]:
        return {"joint": self.joint, "delta": self.delta, "duration_seconds": self.duration_seconds,
                "lead_in_seconds": self.lead_in_seconds, "move_seconds": self.move_seconds,
                "dwell_seconds": self.dwell_seconds, "control_hz": CONTROL_HZ}


def compile_program(anchor: np.ndarray, spec: ProgramSpec) -> np.ndarray:
    """Targets at 20 Hz, including time zero. Stationary rows are the anchor bytes."""
    anchor = np.asarray(anchor, dtype=np.float64)
    require(spec.joint in ROBOT_JOINTS and np.isfinite(spec.delta), "Unknown program joint or delta.")
    out_start, out_end = spec.lead_in_seconds, spec.lead_in_seconds + spec.move_seconds
    back_start = out_end + spec.dwell_seconds
    back_end = back_start + spec.move_seconds
    require(min(spec.lead_in_seconds, spec.move_seconds, spec.dwell_seconds) > 0
            and back_end < spec.duration_seconds, "Program segments do not fit its duration.")
    steps = round(spec.duration_seconds * CONTROL_HZ)
    index = ROBOT_JOINTS.index(spec.joint)
    targets = np.tile(anchor, (steps + 1, 1))
    for row in range(steps + 1):
        t = row / CONTROL_HZ
        if out_start < t < out_end:
            fraction = (t - out_start) / spec.move_seconds
        elif out_end <= t <= back_start:
            fraction = 1.0
        elif back_start < t < back_end:
            fraction = 1.0 - (t - back_start) / spec.move_seconds
        else:
            continue
        targets[row, index] = anchor[index] + spec.delta * fraction * fraction * (3.0 - 2.0 * fraction)
    return targets


def validate_program(targets: np.ndarray, lower: np.ndarray, upper: np.ndarray, route=None) -> dict[str, Any]:
    """Apply the gateway's numeric bounds and, when given, the workcell route."""
    require(targets.ndim == 2 and targets.shape[1] == 6 and len(targets) >= 2
            and bool(np.all(np.isfinite(targets))), "Malformed digital program.")
    anchor = targets[0]
    require(targets[-1].tobytes() == anchor.tobytes(), "The program must return to its measured start.")
    require(bool(np.all(targets >= lower) and np.all(targets <= upper)),
            "The program leaves the follower's calibrated range.")
    steps = np.diff(targets, axis=0)
    rates = np.asarray([BODY_COMMAND_RATE_LIMIT_DEG_S] * 4
                       + [WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S, GRIPPER_COMMAND_RATE_LIMIT_S])
    require(bool(np.all(np.abs(steps) <= rates / CONTROL_HZ)), "The program exceeds a command rate limit.")
    excursion = np.max(np.abs(targets - anchor), axis=0)
    limits = np.asarray([BODY_EXCURSION_LIMIT_DEG] * 4
                        + [WRIST_ROLL_EXCURSION_LIMIT_DEG, GRIPPER_EXCURSION_LIMIT])
    require(bool(np.all(excursion <= limits)), "The program exceeds the excursion envelope.")
    if route is not None:
        route.check_observation(anchor)
        for previous, current in zip(targets[:-1], targets[1:], strict=True):
            if previous.tobytes() != current.tobytes():
                route.check(previous, current, lambda: None)
    return {"samples": len(targets), "peak_excursion": excursion.tolist(),
            "peak_step": np.max(np.abs(steps), axis=0).tolist(), "route_checked": route is not None}


def normalize_raw(calibration: dict[str, Any], raw: Any) -> np.ndarray:
    """LeRobot's degree and 0-100 conversions, for offline planning only."""
    values = []
    for joint, count in zip(ROBOT_JOINTS, raw, strict=True):
        low, high = calibration[joint]["range_min"], calibration[joint]["range_max"]
        if joint == "gripper":
            values.append((min(max(count, low), high) - low) / (high - low) * 100.0)
        else:
            values.append((count - (low + high) / 2.0) * 360.0 / 4095.0)
    return np.asarray(values, dtype=np.float64)


def read_follower_passive(port: str, serial: str = FOLLOWER_ADAPTER_SERIAL,
                          *, inspect=inspect_isolated_servo_read_only) -> dict[str, Any]:
    """Six-motor position, goal and torque read on a fresh port. Zero writes."""
    report = inspect(port, serial, candidate_ids=(1, 2, 3, 4, 5, 6), include_configuration=True)
    require(report["port_closed"] and not report["register_writes_sent"]
            and not report["motion_commands_sent"]
            and [row["id"] for row in report["probes"]] == [1, 2, 3, 4, 5, 6],
            "Incomplete read-only follower inspection.")
    raw, goals, torque = [], [], []
    for row in report["probes"]:
        registers = row.get("registers") or {}
        require(row["model_number"] == 777 and not row["communication_result"] and not row["device_error"]
                and all(name in registers and registers[name]["complete"]
                        and not registers[name]["communication_result"] and not registers[name]["device_error"]
                        for name in ("torque_enable", "present_telemetry", "runtime_configuration")),
                f"Incomplete read-only reply from follower ID {row['id']}.")
        telemetry = registers["present_telemetry"]["data"]
        runtime = registers["runtime_configuration"]["data"]
        raw.append(telemetry[0] | telemetry[1] << 8)
        goals.append(runtime[2] | runtime[3] << 8)
        torque.append(registers["torque_enable"]["data"][0])
    return {"proof_class": "physical_read_only", "raw": raw, "retained_goal_raw": goals,
            "torque": torque, "all_six_torque_off": torque == [0] * 6,
            "register_writes_sent": 0, "motion_commands_sent": 0, "physical_leader_opened": False}


def follower_endpoint() -> tuple[str, str]:
    from .teleop_recording import recorder_preflight

    preflight = recorder_preflight()
    port, digest = preflight["devices"]["follower"]["port"], preflight["calibrations"]["follower"]["sha256"]
    require(bool(port and digest and preflight["runtime"]["lerobot_version"]),
            "The follower bus, its calibration and LeRobot are required.")
    return str(port), str(digest)


def _digital_devices(identity: GatewayIdentity) -> tuple[Any, Any]:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    follower = SO101Follower(SO101FollowerConfig(
        port=identity.follower_port, id="so101_follower", use_degrees=True,
        max_relative_target=None, disable_torque_on_disconnect=True,
    ))
    return DigitalLeader(), follower


def make_digital_gateway() -> SO101PhysicalGateway:
    """Follower-only gateway with the Sync worker's ownership and readback options."""
    from .gravity_lag import default_gravity_lag_model

    port, digest = follower_endpoint()
    alias = port.replace("/cu.", "/tty.")
    owner = subprocess.run(["/usr/sbin/lsof", "-nP", "-t", port, *([alias] if Path(alias).exists() else [])],
                           capture_output=True, text=True, timeout=3)
    require(not owner.stdout.strip() and owner.returncode == 1 and not owner.stderr.strip(),
            "Could not establish exclusive follower bus access. Close any other robot controller.")
    return SO101PhysicalGateway(
        GatewayIdentity(DIGITAL_LEADER_PORT, port, DIGITAL_LEADER_SHA256, digest),
        device_factory=_digital_devices, configure_devices=False,
        gravity_lag_model=default_gravity_lag_model(),
        require_initial_follower_torque_off=True, exclusive_bus=True, verify_arm_goal_readback=True,
    )


def run_digital_follower(
    gateway: SO101PhysicalGateway,
    spec: ProgramSpec,
    *,
    route,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    check_alive: Callable[[], None] = lambda: None,
    on_sample: Callable[[float, dict[str, Any]], None] = lambda _stamp, _row: None,
    expected_start_raw: list[int] | None = None,
) -> dict[str, Any]:
    """Arm at the measured pose, follow the program, and always release.

    One attempt: nothing here retries a failed or uncertain motion.
    """
    result: dict[str, Any] = {"status": "not_started", "samples": [], "program": spec.as_dict(),
                              "registration": None, "fault": None}
    rows = result["samples"]
    try:
        # The gateway compares the reviewed start on the owned bus before any write.
        registration = result["registration"] = gateway.arm_digital_leader(
            route=route, check_alive=check_alive, expected_start_raw=expected_start_raw)
        anchor = np.asarray(registration["digital_leader_seed_degrees"], dtype=np.float64)
        targets = compile_program(anchor, spec)
        # The route is enforced again by the gateway on every command and reading.
        result["program_check"] = validate_program(
            targets, np.asarray(registration["follower_calibrated_minimum"]),
            np.asarray(registration["follower_calibrated_maximum"]))
        result["status"] = "following"
        start = clock()
        for index in range(1, len(targets)):
            due = start + index / CONTROL_HZ
            while (remaining := due - clock()) > 0:
                check_alive()
                sleep(min(remaining, 0.005))
            require(clock() - due <= 1.0 / CONTROL_HZ, "The controller fell behind its 20 Hz schedule.")
            check_alive()
            gateway.leader.set_target(targets[index])
            sample = gateway.sample(index / CONTROL_HZ, exact_requested_degrees=targets[index])
            row = {"t": index / CONTROL_HZ, "host_monotonic_s": clock(),
                   "requested": sample["follower_requested_degrees"],
                   "command": sample["follower_command_degrees"],
                   "measured": sample["follower_actual_position_degrees"],
                   "command_minus_measured": sample["leader_follower_error_degrees"],
                   "current_raw": sample["available_motor_current_raw"]}
            rows.append(row)
            on_sample(row["host_monotonic_s"], row)
        result["status"] = "completed"
    except BaseException as error:
        result["status"] = "fault" if rows or result["registration"] else "refused_before_follow"
        result["fault"] = f"{type(error).__name__}: {error}"
        details = getattr(error, "details", None)
        if details is not None:
            result["fault_details"] = details
        if not isinstance(error, Exception):
            result["interrupted"] = True
    finally:
        result["release"] = gateway.release_with_trace()
    result["powered_tracking_seconds"] = rows[-1]["t"] if rows else 0.0
    if rows:
        measured = np.asarray([row["measured"] for row in rows])
        error = np.abs(np.asarray([row["command_minus_measured"] for row in rows]))
        index = ROBOT_JOINTS.index(spec.joint)
        travel = measured[:, index] - measured[0, index]
        if index == 4:
            travel = np.asarray([shortest_delta_degrees(float(v), float(measured[0, index]))
                                 for v in measured[:, index]])
        peak = float(np.max(travel * np.sign(spec.delta)))
        result["tracking"] = {
            "peak_abs_command_minus_measured": np.max(error, axis=0).tolist(),
            "requested_move": spec.delta,
            "peak_measured_move_toward_request": peak,
            "final_measured_minus_start": (measured[-1] - measured[0]).tolist(),
        }
        # A completed schedule is not tracking: the encoder must show most of the
        # requested move and the return. A flat response stays unproven.
        result["encoder_move_and_return_observed"] = bool(
            result["status"] == "completed"
            and peak >= MOVE_OBSERVED_FRACTION * abs(spec.delta)
            and abs(travel[-1]) <= (1.0 - MOVE_OBSERVED_FRACTION) * abs(spec.delta)
        )
    result.setdefault("encoder_move_and_return_observed", False)
    return result


# --- authority, evidence and command line ---------------------------------


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def bindings(anchor_raw: list[int], spec: ProgramSpec, profile_sha256: str) -> dict[str, Any]:
    source = ROOT / "src/sim2claw"
    paths = {
        "runner": Path(__file__), "gateway": source / "physical_gateway.py",
        "route": source / "sync_route.py", "workcell": source / "current_workcell.py",
        "camera_runner": source / "sync_capture.py", "gravity_lag": source / "gravity_lag.py",
        "camera_config": ROOT / "configs/studio/sync_button_cameras.json", "requirements": ROOT / "uv.lock",
    }
    return {"scope": SCOPE, "sha256": {name: _digest(path) for name, path in paths.items()},
            "anchor_raw": list(anchor_raw), "program": spec.as_dict(),
            "follower_profile_sha256": profile_sha256}


def read_authority(directory: Path, bound: dict[str, Any], *, now: datetime | None = None) -> dict[str, str]:
    """Pinned independent review of these bindings plus a fresh operator confirmation."""
    try:
        pin = (directory / "authorized-review.sha256").read_text().strip()
        review_bytes = (directory / "independent-review.json").read_bytes()
        operator_bytes = (directory / "operator-confirmation.json").read_bytes()
        review, operator = json.loads(review_bytes), json.loads(operator_bytes)
        approved_at = datetime.fromisoformat(review["reviewed_utc"])
        confirmed_at = datetime.fromisoformat(operator["confirmed_utc"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PhysicalGatewayError(f"Review or operator confirmation is missing or unreadable: {error}") from error
    require(pin == sha256(review_bytes).hexdigest() and review.get("approved") is True
            and review.get("scope") == SCOPE and review.get("bindings") == bound
            and all(isinstance(review.get(key), str) and review[key].strip() for key in ("reviewer", "decision_id")),
            "Independent review does not bind this exact trial.")
    now = now or datetime.now(UTC)
    require(approved_at.utcoffset() is not None and confirmed_at.utcoffset() is not None
            and approved_at <= confirmed_at <= now, "Review and confirmation times are inconsistent.")
    require((now - confirmed_at).total_seconds() <= CONFIRMATION_MAX_AGE_SECONDS,
            "Operator confirmation expired. Reconfirm at the supply cutoff; no power was applied.")
    require(operator.get("scope") == SCOPE and operator.get("approved_review_sha256") == pin
            and all(operator.get(key) is True for key in (
                "at_working_independent_supply_switch", "hands_and_cables_clear",
                "arm_motion_and_release_corridor_clear", "jaws_empty"))
            and isinstance(operator.get("confirmation_source"), str) and operator["confirmation_source"].strip(),
            "Fresh operator confirmation at the cutoff is required.")
    return {"review_sha256": pin, "operator_sha256": sha256(operator_bytes).hexdigest()}


def _claim(path: Path, value: dict[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def execute(
    directory: Path,
    anchor_raw: list[int],
    spec: ProgramSpec,
    *,
    endpoint=follower_endpoint,
    passive_read=read_follower_passive,
    gateway_factory=make_digital_gateway,
    route_factory=None,
    capture_factory=None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    root: Path = ROOT,
) -> dict[str, Any]:
    """One reviewed, operator-confirmed powered attempt. Never retried."""
    from .sync_session import exclusive_session

    port, profile = endpoint()
    bound = bindings(anchor_raw, spec, profile)
    authority = read_authority(directory, bound, now=now())
    receipt: dict[str, Any] = {"scope": SCOPE, "proof_class": "physical_follower_tracking_attempt",
                               "bindings": bound, "authority": authority, "physical_leader_opened": False}
    before = receipt["before"] = passive_read(port)
    require(before["all_six_torque_off"] and before["raw"] == list(anchor_raw),
            "The follower is not torque-off at the reviewed start. No power was applied.")
    if route_factory is None:
        from .sync_route import SyncRoute
        route_factory = lambda: SyncRoute(profile)  # noqa: E731
    if capture_factory is None:
        from .sync_capture import Capture
        capture_factory = Capture
    with exclusive_session(root):
        route = route_factory()
        ready, ended = threading.Event(), threading.Event()
        notes: list[str] = []

        def notify(recording, message, bundle=None):
            notes.append(message)
            receipt["camera_bundle"] = bundle or receipt.get("camera_bundle")
            (ready if recording == "recording" else ended if recording == "idle" else threading.Event()).set()

        capture = capture_factory(root, {"proof_class": receipt["proof_class"], "scope": SCOPE}, notify)
        capture.thread.start()
        try:
            deadline = time.monotonic() + CAMERA_READY_TIMEOUT_SECONDS
            while not ready.is_set():
                require(not ended.is_set() and time.monotonic() < deadline,
                        "Cameras were not recording. No power was applied. " + "; ".join(notes))
                capture.sample(time.monotonic(), {"phase": "pre_arm_torque_off"})
                time.sleep(0.1)
            # The confirmation must still be fresh now that the cameras are running.
            require(read_authority(directory, bound, now=now()) == authority,
                    "Authority changed before arming. No power was applied.")
            attempt = directory / "one-shot"
            attempt.mkdir(exist_ok=True)
            _claim(attempt / "attempt-claim.json", authority)

            def cameras_recording():
                # A camera fault ends the recorder; stop motion and release at once.
                require(not ended.is_set(), "Camera recording stopped during the powered run. " + "; ".join(notes))

            run = receipt["run"] = run_digital_follower(
                gateway_factory(), spec, route=route, expected_start_raw=anchor_raw,
                on_sample=capture.sample, check_alive=cameras_recording)
        finally:
            capture.stop()
            capture.thread.join()
    after = receipt["after"] = passive_read(port)
    receipt["independent_all_six_torque_off"] = after["all_six_torque_off"]
    receipt["final_minus_start_raw"] = (np.asarray(after["raw"]) - np.asarray(before["raw"])).tolist()
    receipt["released_and_verified_off"] = bool(
        after["all_six_torque_off"] and run["release"]["all_off_sampled"] and not run["release"]["errors"])
    receipt["passed"] = bool(run["status"] == "completed" and run["encoder_move_and_return_observed"]
                             and receipt["released_and_verified_off"])
    # Encoders alone decide `passed`. The movies are scored separately.
    receipt["camera_motion_confirmation"] = "not evaluated by this runner"
    return receipt


def plan(anchor_raw: list[int], spec: ProgramSpec, calibration_path: Path) -> dict[str, Any]:
    """Offline description of the trial. Opens no camera or serial port."""
    from .sync_route import SyncRoute

    calibration_bytes = calibration_path.read_bytes()
    profile = sha256(calibration_bytes).hexdigest()
    calibration = json.loads(calibration_bytes)
    anchor = normalize_raw(calibration, anchor_raw)
    lower = normalize_raw(calibration, [calibration[j]["range_min"] for j in ROBOT_JOINTS])
    upper = normalize_raw(calibration, [calibration[j]["range_max"] for j in ROBOT_JOINTS])
    targets = compile_program(anchor, spec)
    return {"execution": "offline only, zero hardware access", "anchor_degrees": anchor.tolist(),
            "program_check": validate_program(targets, lower, upper, SyncRoute(profile)),
            "bindings": bindings(anchor_raw, spec, profile)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True, help="Trial directory for review files and receipts.")
    parser.add_argument("--anchor-raw", type=int, nargs=6, required=True, metavar="COUNT")
    parser.add_argument("--joint", default="wrist_roll", choices=ROBOT_JOINTS)
    parser.add_argument("--delta", type=float, default=8.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--read-only", action="store_true", help="Zero-write follower read on the live bus.")
    mode.add_argument("--execute", action="store_true", help="One reviewed, operator-confirmed powered attempt.")
    args = parser.parse_args(argv)
    spec = ProgramSpec(joint=args.joint, delta=args.delta)
    args.directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    if args.execute:
        name = f"receipt-{stamp}.json"
        try:
            report = execute(args.directory, args.anchor_raw, spec)
        except PhysicalGatewayError as error:
            report = {"scope": SCOPE, "passed": False, "refused": str(error)}
    elif args.read_only:
        name = f"read-only-{stamp}.json"
        port, _profile = follower_endpoint()
        report = read_follower_passive(port)
        report["matches_anchor"] = report["raw"] == list(args.anchor_raw)
    else:
        from .teleop_recording import _calibration_paths

        name = "plan.json"
        report = plan(args.anchor_raw, spec, _calibration_paths()["follower"])
    text = json.dumps(report, indent=2, allow_nan=False, default=str)
    (args.directory / name).write_text(text + "\n")
    summary = {k: v for k, v in report.items() if k not in ("run", "bindings", "before", "after")}
    print(json.dumps(summary, indent=2, default=str))
    if args.execute and isinstance(report.get("run"), dict):
        print(json.dumps({k: report["run"].get(k) for k in ("status", "fault", "powered_tracking_seconds", "tracking")},
                         indent=2, default=str))
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
