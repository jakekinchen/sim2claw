"""Wrist roll alone follows a frozen digital out, reverse and return; five peers stay off.

This is a limited physical digital-follow demonstration from the parked pose.
It is not whole-arm sync and qualifies nothing about the loaded joints.

Default and ``--bindings`` modes open no camera or serial port. ``--execute``
needs an independent review pinned to these bindings and an operator
confirmation at the supply cutoff, at most 60 seconds old at the first
activating write. One attempt; nothing is retried.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from .id6_retained_start import claim
from .physical_gateway import (
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SINGLE_AXIS_CAP,
    inspect_isolated_servo_read_only,
)

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "runs/sync-button/id5-digital-follow-20261205"
EVIDENCE = ROOT / "runs/sync-button/digital-follower-20261205"
CORRIDOR_RESULT = EVIDENCE / "id5-corridor.json"
CORRIDOR_RESULT_SHA256 = "6db7e50e16748c563dcb101b38e1cf1275ea4ab8dcd668651ea5bdd7058c2926"
BASELINE = EVIDENCE / "read-only-20261205T055933557906Z.json"
CAMERA_CONFIG = ROOT / "configs/studio/sync_button_cameras.json"
CAMERA_HELPER = Path("/Applications/SO101SyncButton.app/Contents/Resources/so101-camera-recorder")
SCOPE = "assembled_id5_digital_out_reverse_return_peers_off_cap50"
PROFILE = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"
FOLLOWER_SERIAL = "5B3D044814"
FIRMWARE = [3, 9]
JOINT, INDEX = "wrist_roll", 4
ANCHOR = (2043, 1085, 2874, 1205, 3560, 2045)
GOALS = (1983, 928, 3060, 933, 3566, 2051)
CAPS = (1000, 1000, 1000, 1000, 1000, 500)
CAP = SINGLE_AXIS_CAP
LIMITED = (*CAPS[:INDEX], CAP, *CAPS[INDEX + 1:])
# Every measured wrist count must stay inside the independently screened corridor.
CORRIDOR = (3542, 3578)
# Device commands. The last assembled forward move stopped six counts short of
# its command, so the return command leads the anchor by six, as the earlier
# reviewed 3566 command did. It equals the goal the servo retained before.
OUT, REVERSE, RETURN = 3574, 3546, 3566
# Measured plateaus that count. The three bands do not overlap.
OUT_BAND = (3564, 3578)
REVERSE_BAND = (3542, 3556)
RETURN_BAND = (3557, 3563)
PERIOD_SECONDS = 0.1
TRACKING_LIMIT_COUNTS = 12
# (seconds, command at the end of the segment). Ramps are smoothstep.
SEGMENTS = ((2.0, ANCHOR[INDEX]), (2.0, OUT), (3.0, OUT), (4.0, REVERSE), (3.0, REVERSE),
            (3.0, RETURN), (3.0, RETURN))
TARGETS_SHA256 = "15d5b6762100520e1c246e71b8dcb74b7fcbbe6591410a60501707e331f928e5"
PLATEAU_SAMPLES = 5
CAMERA_IDS = frozenset({"innomaker_312", "innomaker_833", "logitech_overhead"})
CAMERA_MAX_AGE_SECONDS = 0.25
CAMERA_START_SECONDS = 6.0
OPERATOR_SECONDS = 60.0


def require(condition: Any, message: str) -> None:
    if not condition:
        raise PhysicalGatewayError(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def compile_targets() -> list[int]:
    """The frozen 10 Hz command list, including time zero."""
    targets, value = [ANCHOR[INDEX]], ANCHOR[INDEX]
    for seconds, end in SEGMENTS:
        steps = round(seconds / PERIOD_SECONDS)
        for step in range(1, steps + 1):
            fraction = step / steps
            targets.append(value + round((end - value) * fraction * fraction * (3 - 2 * fraction)))
        value = end
    return targets


def targets_sha256(targets: list[int]) -> str:
    return sha256(json.dumps(targets, separators=(",", ":")).encode()).hexdigest()


def frozen_targets() -> list[int]:
    targets = compile_targets()
    require(targets_sha256(targets) == TARGETS_SHA256 and len(targets) == 201
            and targets[0] == ANCHOR[INDEX] and targets[-1] == RETURN
            and (max(targets), min(targets)) == (OUT, REVERSE),
            "The command list differs from the frozen plan.")
    return targets


def verify_corridor_evidence() -> dict[str, Any]:
    """The independent geometry result must be the pinned file, for this exact start."""
    require(digest(CORRIDOR_RESULT) == CORRIDOR_RESULT_SHA256, "The corridor result is not the reviewed file.")
    result = json.loads(CORRIDOR_RESULT.read_bytes())
    require(result.get("all_passed") is True and result.get("failure_count") == 0
            and result.get("geometry_only") is True and result.get("anchor_raw") == list(ANCHOR)
            and result.get("retained_goals_raw") == list(GOALS)
            and result.get("roll_corridor_raw") == list(CORRIDOR)
            and result.get("peer_noise_counts_each") == 1
            and result.get("calibration_sha256") == PROFILE,
            "The corridor result does not cover this start, corridor and calibration.")
    sources = result.get("source_sha256_by_path_relative_to_repo") or {}
    baseline_key = str(BASELINE.relative_to(ROOT))
    require(baseline_key in sources, "The corridor result does not bind the read-only baseline.")
    for relative, expected in sources.items():
        require(digest(ROOT / relative) == expected, f"A corridor source changed: {relative}")
    baseline = json.loads(BASELINE.read_bytes())
    require(baseline.get("raw") == list(ANCHOR) and baseline.get("retained_goal_raw") == list(GOALS)
            and baseline.get("all_six_torque_off") is True and baseline.get("register_writes_sent") == 0
            and baseline.get("profile_sha256") == PROFILE, "The read-only baseline is not this start.")
    return {"corridor_result_sha256": CORRIDOR_RESULT_SHA256, "baseline_sha256": sources[baseline_key],
            "tested_states": result.get("tested_states"), "verified_sources": len(sources)}


SDK_MODULES = ("lerobot.motors.feetech.feetech", "lerobot.motors.motors_bus", "scservo_sdk.port_handler",
               "scservo_sdk.protocol_packet_handler", "scservo_sdk.group_sync_read",
               "scservo_sdk.group_sync_write", "serial.serialposix")
BUS_CLASS = "lerobot.motors.feetech.feetech.FeetechMotorsBus"


def sdk_sha256() -> dict[str, str]:
    """Hashes of the servo SDK files this interpreter would load."""
    from importlib.util import find_spec

    return {name: digest(Path(find_spec(name).origin)) for name in SDK_MODULES}


def check_bus(bus: Any, port: str) -> dict[str, Any]:
    """The owned bus must be the reviewed SDK class, on the follower port, from the bound files."""
    name = f"{type(bus).__module__}.{type(bus).__qualname__}"
    loaded = {module: digest(Path(sys.modules[module].__file__)) for module in SDK_MODULES
              if module in sys.modules}
    expected = sdk_sha256()
    require(name == BUS_CLASS and bus.port == port
            and all(loaded.get(module) == expected[module] for module in SDK_MODULES[:4]),
            "The owned bus is not the reviewed SDK on the follower port.")
    return {"class": name, "port": port, "loaded_sdk_sha256": loaded}


def bindings() -> dict[str, Any]:
    source = ROOT / "src/sim2claw"
    paths = {
        "trial": Path(__file__), "gateway": source / "physical_gateway.py",
        "gateway_factory": source / "digital_follower.py", "time_guard": source / "id6_retained_start.py",
        "session": source / "sync_session.py", "camera_runner": source / "sync_capture.py",
        "camera_config": CAMERA_CONFIG, "camera_helper": CAMERA_HELPER, "requirements": ROOT / "uv.lock",
    }
    targets = frozen_targets()
    return {
        "scope": SCOPE, "sha256": {name: digest(path) for name, path in paths.items()},
        "sdk_sha256": sdk_sha256(), "bus_class": BUS_CLASS, "follower_serial": FOLLOWER_SERIAL,
        "evidence": verify_corridor_evidence(), "follower_profile_sha256": PROFILE,
        "anchor_raw": list(ANCHOR), "retained_goals_raw": list(GOALS), "original_caps": list(CAPS),
        "cap": CAP, "corridor_raw": list(CORRIDOR), "commands_raw": {"out": OUT, "reverse": REVERSE, "return": RETURN},
        "bands_raw": {"out": list(OUT_BAND), "reverse": list(REVERSE_BAND), "return": list(RETURN_BAND)},
        "targets_sha256": TARGETS_SHA256, "target_count": len(targets), "period_seconds": PERIOD_SECONDS,
        "tracking_limit_counts": TRACKING_LIMIT_COUNTS, "peer_drift_counts": 1,
        "camera_ids": sorted(CAMERA_IDS), "camera_frame_max_age_seconds": CAMERA_MAX_AGE_SECONDS,
        "whole_arm_sync": False,
    }


def read_authority(*, now: datetime | None = None) -> dict[str, str]:
    """Nothing here creates these files. Review and bench confirmation are separate acts."""
    try:
        pin = (DIRECTORY / "authorized-review.sha256").read_text().strip()
        review_bytes = (DIRECTORY / "independent-review.json").read_bytes()
        operator_bytes = (DIRECTORY / "operator-confirmation.json").read_bytes()
        review, operator = json.loads(review_bytes), json.loads(operator_bytes)
        reviewed = datetime.fromisoformat(review["reviewed_utc"])
        confirmed = datetime.fromisoformat(operator["confirmed_utc"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PhysicalGatewayError(
            f"Independent review, its pin and a fresh operator confirmation are required: {error}") from error
    require(pin == sha256(review_bytes).hexdigest() and review.get("approved") is True
            and review.get("scope") == SCOPE and review.get("bindings") == bindings()
            and all(isinstance(review.get(key), str) and review[key].strip() for key in ("reviewer", "decision_id")),
            "Independent review does not bind this exact trial.")
    now = now or datetime.now(UTC)
    require(reviewed.utcoffset() is not None and confirmed.utcoffset() is not None
            and reviewed <= confirmed <= now, "Review and confirmation times are inconsistent.")
    require((now - confirmed).total_seconds() <= OPERATOR_SECONDS,
            "Operator confirmation expired. Reconfirm at the supply cutoff; no power was applied.")
    require(operator.get("scope") == SCOPE and operator.get("approved_review_sha256") == pin
            and all(operator.get(key) is True for key in (
                "at_working_independent_supply_switch", "hands_and_cables_clear",
                "wrist_roll_corridor_and_wrist_cable_clear", "jaws_empty_and_pink_material_secure_or_removed"))
            and isinstance(operator.get("confirmation_source"), str) and operator["confirmation_source"].strip(),
            "Fresh operator confirmation at the cutoff is required.")
    return {"review_sha256": pin, "operator_sha256": sha256(operator_bytes).hexdigest()}


def read_stopped(port: str, *, inspect=inspect_isolated_servo_read_only) -> dict[str, Any]:
    """Independent six-motor witness on a fresh port. Zero writes."""
    started = time.monotonic()
    current = inspect(port, FOLLOWER_SERIAL, candidate_ids=tuple(range(1, 7)), include_configuration=True)
    require(current["port_closed"] and not current["register_writes_sent"]
            and not current["motion_commands_sent"]
            and [row["id"] for row in current["probes"]] == list(range(1, 7)),
            "Invalid independent read-only witness.")
    raw, goals, caps, torque, effective = [], [], [], [], []
    for reply in current["probes"]:
        registers = reply.get("registers") or {}
        require(reply["model_number"] == 777 and not reply["communication_result"] and not reply["device_error"]
                and all(name in registers and registers[name]["complete"]
                        and not registers[name]["communication_result"] and not registers[name]["device_error"]
                        for name in ("torque_enable", "present_telemetry", "runtime_configuration",
                                     "persistent_configuration")),
                f"Incomplete reply from follower ID {reply['id']}.")
        runtime = registers["runtime_configuration"]["data"]
        config = registers["persistent_configuration"]["data"]
        feedback = registers["present_telemetry"]["data"]
        standalone = registers["torque_enable"]["data"]
        # Runtime block starts at 40: enable, acceleration, goal, time, speed, output limit.
        # Feedback block starts at 56: position, speed, duty, volts, temperature, pending,
        # status, moving, effective target, current.
        require(len(runtime) == 10 and len(config) == 40 and len(feedback) == 15 and len(standalone) == 1
                and config[:2] == FIRMWARE and config[5] == reply["id"] and config[33] == 0
                and runtime[0] == standalone[0] and runtime[1] == 0 and runtime[4:8] == [0] * 4
                and feedback[8:10] == [0, 0] and 105 <= feedback[6] <= 126 and feedback[7] < 50,
                f"Follower ID {reply['id']} is not a healthy position-mode servo.")
        if standalone[0] == 0:
            require(feedback[2:6] == [0] * 4 and feedback[10] == 0
                    and int.from_bytes(bytes(feedback[13:15]), "little") in (0, 32768),
                    f"Stopped follower ID {reply['id']} reports velocity, duty, motion or current.")
        effective.append(int.from_bytes(bytes(feedback[11:13]), "little"))
        raw.append(int.from_bytes(bytes(feedback[:2]), "little"))
        goals.append(int.from_bytes(bytes(runtime[2:4]), "little"))
        caps.append(int.from_bytes(bytes(runtime[8:10]), "little"))
        torque.append(registers["torque_enable"]["data"][0])
    return {"proof_class": "physical_read_only", "raw": raw, "goals": goals, "caps": caps, "torque": torque,
            "effective_targets": effective,
            "all_six_torque_off": torque == [0] * 6, "register_writes_sent": 0,
            "read_started_s": started, "read_completed_s": time.monotonic()}


def camera_stamps(cameras: dict[str, Any]) -> dict[str, float]:
    """Host time of each camera's last completed frame."""
    stamps = {}
    for name, camera in cameras.items():
        if not camera.check():
            continue
        lines = camera.index.read_bytes().split(b"\n")
        if len(lines) >= 2:
            stamps[name] = json.loads(lines[-2])["host_monotonic_s"]
    return stamps


def fresh_cameras(cameras: dict[str, Any], *, clock=time.monotonic) -> dict[str, float]:
    """All three assigned streams must have a frame newer than a quarter second."""
    stamps = camera_stamps(cameras)
    now = clock()
    require(set(stamps) == CAMERA_IDS and all(-0.03 <= now - stamp <= CAMERA_MAX_AGE_SECONDS
                                               for stamp in stamps.values()),
            "A reviewed camera has no fresh frame.")
    return stamps


def plateau(rows: list[dict[str, Any]], command: int) -> dict[str, Any] | None:
    """Last powered reads while one command was held, if the wrist had stopped."""
    held = [row for row in rows if row["target"] == command and row["torque"][INDEX] == 1][-PLATEAU_SAMPLES:]
    tail = [row["raw"][INDEX] for row in held]
    if (len(tail) < PLATEAU_SAMPLES or max(tail) - min(tail) > 1
            or any(row["speed"][INDEX] or row["effective_target"][INDEX] != command
                   or set(row["cameras"]) != CAMERA_IDS for row in held)):
        return None
    return {"command": command, "measured": tail[-1], "reads": tail, "t": held[-1]["t"]}


def evaluate(action: dict[str, Any]) -> dict[str, Any]:
    """Encoder evidence for out, powered reverse and powered return. No inference from commands."""
    rows = action.get("samples") or []
    out_rows = [row for row in rows if row["t"] <= sum(s for s, _ in SEGMENTS[:3]) + 1e-9]
    back_rows = [row for row in rows if row not in out_rows]
    found = {"out": plateau(out_rows, OUT), "reverse": plateau(back_rows, REVERSE),
             "return": plateau(back_rows, RETURN)}
    bands = {"out": OUT_BAND, "reverse": REVERSE_BAND, "return": RETURN_BAND}
    reached = {name: bool(found[name] and bands[name][0] <= found[name]["measured"] <= bands[name][1])
               for name in bands}
    peers = max((abs(row["raw"][i] - ANCHOR[i]) for row in rows for i in range(6) if i != INDEX), default=None)
    return {
        "plateaus": found, "bands_raw": {name: list(band) for name, band in bands.items()}, "reached": reached,
        "nominal_powered_seconds": rows[-1]["t"] if rows else 0.0,
        "host_monotonic_powered_seconds": (
            rows[-1]["host_end_s"] - action["first_write_host_s"]
            if rows and "first_write_host_s" in action else 0.0),
        "peak_abs_command_minus_measured_counts": max(
            (abs(row["target"] - row["raw"][INDEX]) for row in rows), default=None),
        "peak_abs_peer_travel_counts": peers,
        "peak_abs_wrist_duty_raw": max((abs(row["load"][INDEX]) for row in rows), default=None),
        "out_reverse_return_observed": bool(action.get("status") == "completed" and all(reached.values())),
    }


def operator_panic(message: str) -> None:
    """Loud on the terminal and, where available, on the desktop and speaker."""
    print("\a\n*** " + message + " ***\n", file=sys.stderr, flush=True)
    for command in (["/usr/bin/osascript", "-e", f'display alert "SO-101" message "{message}" as critical'],
                    ["/usr/bin/say", message]):
        try:
            subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def run_live(*, gateway_factory=None, endpoint=None, camera_factory=None, enumerate_devices=None,
             inspect=inspect_isolated_servo_read_only, now=lambda: datetime.now(UTC),
             bus_check=check_bus) -> dict[str, Any]:
    """The single reviewed attempt. Every refusal before the claim leaves the trial unconsumed."""
    from . import digital_follower
    from .sync_capture import Camera, assigned_cameras, inventory
    from .sync_session import exclusive_session
    from .teleop_recording import _atomic_json

    gateway_factory = gateway_factory or digital_follower.make_digital_gateway
    endpoint = endpoint or digital_follower.follower_endpoint
    camera_factory, enumerate_devices = camera_factory or Camera, enumerate_devices or inventory
    targets = frozen_targets()
    authority = read_authority(now=now())
    with exclusive_session(ROOT):
        out = DIRECTORY / "one-shot"
        require(not (out / "session-claim.json").exists(), "This trial was already consumed.")
        port, profile = endpoint()
        require(profile == PROFILE, "Follower calibration changed.")
        gateway = gateway_factory()
        require(gateway.identity.follower_port == port
                and gateway.identity.follower_calibration_sha256 == PROFILE, "Bench identity changed.")
        initial = read_stopped(port, inspect=inspect)
        require(initial["all_six_torque_off"] and tuple(initial["raw"]) == ANCHOR
                and tuple(initial["goals"]) == GOALS and tuple(initial["caps"]) == CAPS,
                "The follower is not at the reviewed start, goals and limits. No power was applied.")
        require(read_authority(now=now()) == authority, "Authority changed after the initial read.")
        out.mkdir(parents=True, exist_ok=True)
        claim(out / "session-claim.json", authority)
        report: dict[str, Any] = {"scope": SCOPE, "proof_class": "physical_single_axis_digital_follow_attempt",
                                  "whole_arm_sync": False, "physical_leader_opened": False,
                                  "authority": authority, "bindings": bindings(), "initial": initial, "errors": []}
        _atomic_json(out / "receipt.json", report)
        cameras: dict[str, Any] = {}

        def failed(stage, error):
            report["errors"].append(f"{stage}: {type(error).__name__}: {error}")

        def gate():
            # Judged at the first activating write, not when the files were first read.
            require(read_authority(now=now()) == authority, "Authority changed or expired before the first write.")
            return {"authority_fresh": True, "checked_utc": now().isoformat()}

        action: dict[str, Any] = {}
        try:
            assigned, missing = assigned_cameras(json.loads(CAMERA_CONFIG.read_bytes()), enumerate_devices())
            require(not missing and {camera["id"] for camera in assigned} == CAMERA_IDS,
                    "One or more reviewed cameras are missing.")
            for camera in assigned:
                cameras[camera["id"]] = camera_factory(CAMERA_HELPER, camera, out / camera["id"])
            deadline = time.monotonic() + CAMERA_START_SECONDS
            while set(camera_stamps(cameras)) != CAMERA_IDS:
                require(time.monotonic() < deadline, "Reviewed cameras did not start. No power was applied.")
                time.sleep(0.02)
            require(read_authority(now=now()) == authority,
                    "Authority changed or expired before opening the gateway. No power was applied.")
            action = report["action"] = gateway.follow_single_axis(
                JOINT, targets, start_raw=list(ANCHOR), retained_goals_raw=list(GOALS),
                original_caps=list(CAPS), cap=CAP, corridor_raw=CORRIDOR,
                tracking_limit_counts=TRACKING_LIMIT_COUNTS, period_seconds=PERIOD_SECONDS,
                clearance_guard=lambda: fresh_cameras(cameras), activation_gate=gate, panic=operator_panic,
                bus_check=lambda bus: bus_check(bus, port))
            report["errors"].extend(action["errors"])
        except BaseException as error:
            failed("Action", error)
        finally:
            try:
                gateway.close()
            except BaseException as error:
                failed("Release", error)
            try:
                final = report["independent_final"] = read_stopped(port, inspect=inspect)
            except BaseException as error:
                final = None
                failed("Independent final read", error)
                operator_panic("Independent torque-off read failed. Operator: use the supply cutoff now.")
            if final is not None and not final["all_six_torque_off"]:
                failed("Independent final read", PhysicalGatewayError(f"torque still on: {final['torque']}"))
                operator_panic("A follower motor is still powered. Operator: use the supply cutoff now.")
            _atomic_json(out / "receipt.json", report)
            for name, camera in cameras.items():
                try:
                    camera.stop()
                except BaseException as error:
                    failed(f"Stop camera {name}", error)
            for name, camera in cameras.items():
                try:
                    report.setdefault("recordings", {})[name] = camera.finish()
                except BaseException as error:
                    failed(f"Finish camera {name}", error)
            release = action.get("release", {})
            streams = report.get("recordings", {})
            powered = "first_write_host_s" in action
            report["recordings_bracket_first_write_and_release"] = bool(
                powered and release.get("immediate_all_off_host_s") and set(streams) == CAMERA_IDS
                and all(stream["first_host_s"] <= action["first_write_host_s"]
                        and release["immediate_all_off_host_s"] <= stream["last_host_s"]
                        for stream in streams.values()))
            report["encoder"] = evaluate(action)
            report["terminal"] = {
                "all_six_torque_off": bool(final and final["all_six_torque_off"]),
                "wrist_in_return_band": bool(final and RETURN_BAND[0] <= final["raw"][INDEX] <= RETURN_BAND[1]),
                "peers_within_one_count": bool(final and all(
                    abs(final["raw"][i] - ANCHOR[i]) <= 1 for i in range(6) if i != INDEX)),
                "output_limits_restored": bool(final and tuple(final["caps"]) == CAPS),
                "goals_as_found": bool(final and tuple(final["goals"]) == GOALS),
                "release_path_in_corridor": bool(
                    not powered or release.get("trajectory_in_corridor_and_peers_still")),
                "immediate_all_off_after_priority_release": bool(release.get("immediate_all_off")),
            }
            report["released_and_verified_off"] = bool(
                report["terminal"]["all_six_torque_off"] and (not powered or release.get("immediate_all_off")))
            report["passed"] = bool(
                not report["errors"] and report["encoder"]["out_reverse_return_observed"]
                and all(report["terminal"].values()) and report["recordings_bracket_first_write_and_release"])
            # Encoders and register reads decide `passed`. The movies are scored separately.
            report["camera_motion_confirmation"] = "not evaluated by this runner"
            _atomic_json(out / "receipt.json", report)
        return report


def describe() -> dict[str, Any]:
    targets = frozen_targets()
    return {"execution": "offline only, zero hardware access", "scope": SCOPE, "whole_arm_sync": False,
            "anchor_raw": list(ANCHOR), "corridor_raw": list(CORRIDOR), "cap": CAP,
            "commands_raw": {"out": OUT, "reverse": REVERSE, "return": RETURN},
            "bands_raw": {"out": list(OUT_BAND), "reverse": list(REVERSE_BAND), "return": list(RETURN_BAND)},
            "target_count": len(targets), "duration_seconds": (len(targets) - 1) * PERIOD_SECONDS,
            "largest_step_counts": max(abs(b - a) for a, b in zip(targets, targets[1:])),
            "goal_writes_expected": 1 + sum(a != b for a, b in zip(targets, targets[1:])),
            "review_directory": str(DIRECTORY)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bindings", action="store_true", help="Print the exact review bindings. No hardware.")
    mode.add_argument("--execute", action="store_true", help="Run only with the pinned review and a live operator.")
    options = parser.parse_args(argv)
    if options.bindings:
        print(json.dumps(bindings(), indent=2))
        return 0
    if not options.execute:
        print(json.dumps(describe(), indent=2))
        return 0

    def interrupt(_signum, _frame):
        raise InterruptedError("External stop requested.")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        report = run_live()
    except PhysicalGatewayError as error:
        print(json.dumps({"scope": SCOPE, "passed": False, "refused": str(error)}, indent=2))
        return 1
    print(json.dumps({key: report.get(key) for key in (
        "passed", "errors", "encoder", "terminal", "released_and_verified_off",
        "recordings_bracket_first_write_and_release", "camera_motion_confirmation")}, indent=2, default=str))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
