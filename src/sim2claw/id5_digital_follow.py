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
DIRECTORY = ROOT / "runs/sync-button/id5-digital-follow-20261205/park-0854"
EVIDENCE = ROOT / "runs/sync-button/digital-follower-20261205/park-0854"
CORRIDOR_RESULT = EVIDENCE / "id5-corridor.json"
CORRIDOR_RESULT_SHA256 = "ffe96c4a7e1e61f761ac6e8d5086ea61f1c210a1906bcab8ef1dc948ea343e8d"
IDLE_CURRENT_SURVEY = ROOT / "runs/sync-button/neon-commissioning-20261205T225357614818Z/passive-current-survey"
IDLE_CURRENT_ACTIVITY = IDLE_CURRENT_SURVEY / "activity.json"
IDLE_CURRENT_ACTIVITY_SHA256 = "6b20f25855f18c3556af231d1e0fbaddceff66874d1c7f162aec9eadd1c75b41"
IDLE_CURRENT_OPTICS = IDLE_CURRENT_SURVEY / "activity-optics.json"
IDLE_CURRENT_OPTICS_SHA256 = "59a270ebf1149d28734e1135926baeb8b528cb6e2b2b175534b5ad33d3f25eee"
IDLE_CURRENT_PACKETS = IDLE_CURRENT_SURVEY / "readbacks.jsonl"
IDLE_CURRENT_PACKETS_SHA256 = "070fd9072539a88656aca4e2605f4b047bdd056b7dab5378256298ae15128a79"
BASELINE = DIRECTORY.parent / "park-observation-20261205T085534Z.json"
CAMERA_CONFIG = ROOT / "configs/studio/sync_button_cameras.json"
CAMERA_HELPER = Path("/Applications/SO101SyncButton.app/Contents/Resources/so101-camera-recorder")
SCOPE = "assembled_id5_digital_out_reverse_return_park0854_peers_off_cap50"
PROFILE = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"
FOLLOWER_SERIAL = "5B3D044814"
FIRMWARE = [3, 9]
JOINT, INDEX = "wrist_roll", 4
ANCHOR = (2043, 1086, 2887, 1205, 3561, 2045)
GOALS = (2043, 1085, 2874, 1204, 3560, 2045)
CAPS = (1000, 1000, 1000, 1000, 1000, 500)
CAP = SINGLE_AXIS_CAP
LIMITED = (*CAPS[:INDEX], CAP, *CAPS[INDEX + 1:])
# Every measured wrist count must stay inside the independently screened corridor.
CORRIDOR = (3542, 3578)
# Finish the reverse stroke with the prior six-count forward compensation,
# then settle at the original stored goal while the wrist is still monitored.
OUT, REVERSE, RETURN = 3574, 3546, 3566
# Measured plateaus that count. The three bands do not overlap.
OUT_BAND = (3565, 3578)
REVERSE_BAND = (3542, 3556)
RETURN_BAND = (3558, 3564)
PERIOD_SECONDS = 0.1
TRACKING_LIMIT_COUNTS = 12
# (seconds, command at the end of the segment). Ramps are smoothstep.
SEGMENTS = ((2.0, ANCHOR[INDEX]), (2.0, OUT), (3.0, OUT), (4.0, REVERSE), (3.0, REVERSE),
            (3.0, RETURN), (1.0, RETURN), (1.0, GOALS[INDEX]), (1.0, GOALS[INDEX]))
TARGETS_SHA256 = "3e4f72d1b450b24772a847550e7bed1e807969a59cee3e0860ddfd6f638119d8"
PLATEAU_SAMPLES = 5
CAMERA_IDS = frozenset({"innomaker_312", "innomaker_833", "logitech_overhead"})
CAMERA_MAX_AGE_SECONDS = 0.25
CAMERA_START_SECONDS = 6.0
OPERATOR_SECONDS = 60.0
STOPPED_ZERO_CURRENT_WORDS = (0, 32768)
MEASURED_IDLE_CURRENT_WORD = 1
IDLE_CURRENT_CONFIRMATION_READS = 1
STOPPED_CURRENT_POLICY = {
    "zero_words": list(STOPPED_ZERO_CURRENT_WORDS),
    "confirmed_single_axis_plus1_word": MEASURED_IDLE_CURRENT_WORD,
    "max_confirmation_reads": IDLE_CURRENT_CONFIRMATION_READS,
    "require_all_six_torque_off_both_banks": True,
    "require_zero_velocity_duty_moving_pending_status": True,
    "require_effective_target_equals_position": True,
    "require_unchanged_raw_goals_caps_effective_targets_on_confirm": True,
    "strict_zero_current_on_confirm": True,
}


def require(condition: Any, message: str, *, details: dict[str, Any] | None = None) -> None:
    if not condition:
        raise PhysicalGatewayError(message, details=details)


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
            and targets[0] == ANCHOR[INDEX] and targets[-1] == GOALS[INDEX]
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
    samples = baseline["samples"]
    require(baseline["profile_sha256"] == PROFILE and len(samples) == 26
            and all(row["stopped"] and row["parsed"]["raw"] == list(ANCHOR)
                    and row["parsed"]["goals"] == list(GOALS) and row["parsed"]["caps"] == list(CAPS)
                    and row["parsed"]["all_six_torque_off"] and row["parsed"]["register_writes_sent"] == 0
                    for row in samples), "The stopped samples differ from the screened pose.")
    return {"corridor_result_sha256": CORRIDOR_RESULT_SHA256, "baseline_sha256": sources[baseline_key],
            "tested_states": result.get("tested_states"), "verified_sources": len(sources)}


def verify_idle_current_evidence() -> dict[str, Any]:
    """The zero-write +1 idle-current survey must be the pinned evidence."""
    require(digest(IDLE_CURRENT_ACTIVITY) == IDLE_CURRENT_ACTIVITY_SHA256,
            "The idle-current survey summary is not the pinned file.")
    require(digest(IDLE_CURRENT_OPTICS) == IDLE_CURRENT_OPTICS_SHA256,
            "The idle-current survey optics summary is not the pinned file.")
    require(digest(IDLE_CURRENT_PACKETS) == IDLE_CURRENT_PACKETS_SHA256,
            "The idle-current survey packet log is not the pinned file.")
    activity = json.loads(IDLE_CURRENT_ACTIVITY.read_bytes())
    events = activity.get("events") or []
    ranges = activity.get("raw_ranges_by_joint") or []
    require(activity.get("samples") == 610 and activity.get("samples_triggering_guard") == 12
            and len(events) == 12 and activity.get("register_writes") == 0
            and activity.get("sampled_torque_bank_pairs") == [[0, 0]]
            and len(ranges) == 6 and all(len(span) == 2 and span[0] == span[1] for span in ranges)
            and all(event.get("current_word") == MEASURED_IDLE_CURRENT_WORD
                    and event.get("speed_word") == 0 and event.get("drive_word") == 0
                    and event.get("moving") == 0 and event.get("pending") == 0
                    and event.get("status") == 0 and event.get("actual_target") == event.get("position")
                    for event in events),
            "The idle-current survey does not support the single-axis +1 confirmation rule.")
    return {
        "activity_sha256": IDLE_CURRENT_ACTIVITY_SHA256,
        "optics_sha256": IDLE_CURRENT_OPTICS_SHA256,
        "packets_sha256": IDLE_CURRENT_PACKETS_SHA256,
        "samples": activity["samples"],
        "events": len(events),
    }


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
        "evidence": verify_corridor_evidence(), "idle_current_evidence": verify_idle_current_evidence(),
        "stopped_current_policy": STOPPED_CURRENT_POLICY,
        "follower_profile_sha256": PROFILE,
        "anchor_raw": list(ANCHOR), "retained_goals_raw": list(GOALS), "original_caps": list(CAPS),
        "cap": CAP, "corridor_raw": list(CORRIDOR), "commands_raw": {"out": OUT, "reverse": REVERSE, "return": RETURN, "restore": GOALS[INDEX]},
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


def _signed_word(data: list[int], offset: int, sign_bit: int) -> int:
    value = int.from_bytes(bytes(data[offset:offset + 2]), "little")
    return -(value & ~(1 << sign_bit)) if value & (1 << sign_bit) else value


def _probe_diagnostics(reply: Any) -> dict[str, Any]:
    """Decode one read-only probe reply without mutating or re-reading hardware."""
    if not isinstance(reply, dict):
        return {"malformed": True, "reply": reply}
    servo_id = reply.get("id")
    joint = ROBOT_JOINTS[servo_id - 1] if isinstance(servo_id, int) and 1 <= servo_id <= len(ROBOT_JOINTS) else None
    registers = reply.get("registers") or {}
    required = ("torque_enable", "present_telemetry", "runtime_configuration", "persistent_configuration")
    row: dict[str, Any] = {
        "id": servo_id,
        "joint": joint,
        "model_number": reply.get("model_number"),
        "communication_result": reply.get("communication_result"),
        "device_error": reply.get("device_error"),
        "registers_complete": {
            name: bool(isinstance(registers.get(name), dict) and registers[name].get("complete")
                       and not registers[name].get("communication_result")
                       and not registers[name].get("device_error"))
            for name in required
        },
    }
    if not all(row["registers_complete"].values()):
        return row
    runtime = list(registers["runtime_configuration"]["data"])
    config = list(registers["persistent_configuration"]["data"])
    feedback = list(registers["present_telemetry"]["data"])
    standalone = list(registers["torque_enable"]["data"])
    row["lengths"] = {
        "runtime": len(runtime), "config": len(config),
        "feedback": len(feedback), "standalone": len(standalone),
    }
    if len(runtime) != 10 or len(config) != 40 or len(feedback) != 15 or len(standalone) != 1:
        row["health_failures"] = ["register_lengths"]
        return row
    if any(type(value) is not int or not 0 <= value <= 255
           for value in (*runtime, *config, *feedback, *standalone)):
        row["health_failures"] = ["invalid_byte_value"]
        return row
    health_failures: list[str] = []
    if config[:2] != FIRMWARE:
        health_failures.append("firmware")
    if config[5] != servo_id:
        health_failures.append("config_id")
    if config[33] != 0:
        health_failures.append("operating_mode")
    if runtime[0] != standalone[0]:
        health_failures.append("torque_enable_mismatch")
    if runtime[1] != 0:
        health_failures.append("acceleration")
    if runtime[4:8] != [0] * 4:
        health_failures.append("goal_time_or_speed")
    if feedback[8] != 0:
        health_failures.append("pending")
    if feedback[9] != 0:
        health_failures.append("status")
    if not 105 <= feedback[6] <= 126:
        health_failures.append("voltage")
    if not feedback[7] < 50:
        health_failures.append("temperature")
    velocity_word = int.from_bytes(bytes(feedback[2:4]), "little")
    duty_word = int.from_bytes(bytes(feedback[4:6]), "little")
    current_word = int.from_bytes(bytes(feedback[13:15]), "little")
    position_raw = int.from_bytes(bytes(feedback[:2]), "little")
    effective_target_raw = int.from_bytes(bytes(feedback[11:13]), "little")
    stopped_activity_fields: list[str] = []
    if standalone[0] == 0:
        if feedback[2:4] != [0, 0]:
            stopped_activity_fields.append("velocity")
        if feedback[4:6] != [0, 0]:
            stopped_activity_fields.append("duty")
        if feedback[10] != 0:
            stopped_activity_fields.append("moving")
        if current_word not in STOPPED_ZERO_CURRENT_WORDS:
            stopped_activity_fields.append("current")
    matches_measured_idle_current_plus1 = bool(
        not health_failures
        and standalone[0] == 0
        and runtime[0] == 0
        and stopped_activity_fields == ["current"]
        and current_word == MEASURED_IDLE_CURRENT_WORD
        and effective_target_raw == position_raw
    )
    row.update(
        firmware=config[:2],
        config_id=config[5],
        operating_mode=config[33],
        torque_enable_standalone=standalone[0],
        torque_enable_runtime=runtime[0],
        acceleration=runtime[1],
        goal_raw=int.from_bytes(bytes(runtime[2:4]), "little"),
        goal_time_speed_bytes=runtime[4:8],
        cap_raw=int.from_bytes(bytes(runtime[8:10]), "little"),
        position_raw=position_raw,
        velocity_bytes=feedback[2:4],
        velocity_word=velocity_word,
        velocity_raw=_signed_word(feedback, 2, 15),
        duty_bytes=feedback[4:6],
        duty_word=duty_word,
        duty_raw=_signed_word(feedback, 4, 10),
        voltage_raw=feedback[6],
        voltage_volts=feedback[6] / 10.0,
        temperature_c=feedback[7],
        pending=feedback[8],
        status=feedback[9],
        moving=feedback[10],
        effective_target_raw=effective_target_raw,
        current_bytes=feedback[13:15],
        current_word=current_word,
        current_raw=_signed_word(feedback, 13, 15),
        health_failures=health_failures,
        stopped_activity_fields=stopped_activity_fields,
        matches_measured_idle_current_plus1=matches_measured_idle_current_plus1,
    )
    return row


def _witness_diagnostics(current: Any, *, started_s: float, completed_s: float, check: str,
                         failed_servo_id: int | None = None,
                         failed_fields: list[str] | None = None) -> dict[str, Any]:
    probes = current.get("probes") if isinstance(current, dict) and isinstance(current.get("probes"), list) else []
    details: dict[str, Any] = {
        "stage": "read_stopped",
        "check": check,
        "read_started_s": started_s,
        "read_completed_s": completed_s,
        "port_closed": current.get("port_closed") if isinstance(current, dict) else None,
        "register_writes_sent": current.get("register_writes_sent") if isinstance(current, dict) else None,
        "motion_commands_sent": current.get("motion_commands_sent") if isinstance(current, dict) else None,
        "probe_ids": [row.get("id") for row in probes if isinstance(row, dict)],
        "probes": [_probe_diagnostics(reply) for reply in probes],
        "matches_measured_idle_current_plus1": False,
        "confirmation_attempted": False,
        "raw_witness": current,
    }
    if failed_servo_id is not None:
        details["failed_servo_id"] = failed_servo_id
        if isinstance(failed_servo_id, int) and 1 <= failed_servo_id <= len(ROBOT_JOINTS):
            details["failed_joint"] = ROBOT_JOINTS[failed_servo_id - 1]
    if failed_fields is not None:
        details["failed_fields"] = list(failed_fields)
    return details


def _validate_stopped_witness(current: Any, *, started_s: float, completed_s: float) -> dict[str, Any]:
    """Validate one zero-write six-motor witness strictly with zero idle current."""
    if not (isinstance(current, dict) and current.get("port_closed")
            and not current.get("register_writes_sent")
            and not current.get("motion_commands_sent")
            and isinstance(current.get("probes"), list)
            and [row.get("id") for row in current["probes"] if isinstance(row, dict)] == list(range(1, 7))):
        raise PhysicalGatewayError(
            "Invalid independent read-only witness.",
            details=_witness_diagnostics(current, started_s=started_s, completed_s=completed_s, check="witness_envelope"),
        )
    raw, goals, caps, torque, effective = [], [], [], [], []
    activity_failures: list[tuple[int, list[str], dict[str, Any]]] = []
    for reply in current["probes"]:
        registers = reply.get("registers") or {}
        if not (reply["model_number"] == 777 and not reply["communication_result"] and not reply["device_error"]
                and all(name in registers and registers[name]["complete"]
                        and not registers[name]["communication_result"] and not registers[name]["device_error"]
                        for name in ("torque_enable", "present_telemetry", "runtime_configuration",
                                     "persistent_configuration"))):
            raise PhysicalGatewayError(
                f"Incomplete reply from follower ID {reply['id']}.",
                details=_witness_diagnostics(current, started_s=started_s, completed_s=completed_s,
                                             check="probe_completeness", failed_servo_id=reply["id"]),
            )
        runtime = registers["runtime_configuration"]["data"]
        config = registers["persistent_configuration"]["data"]
        feedback = registers["present_telemetry"]["data"]
        standalone = registers["torque_enable"]["data"]
        # Runtime block starts at 40: enable, acceleration, goal, time, speed, output limit.
        # Feedback block starts at 56: position, speed, duty, volts, temperature, pending,
        # status, moving, effective target, current.
        if not (len(runtime) == 10 and len(config) == 40 and len(feedback) == 15 and len(standalone) == 1
                and all(type(value) is int and 0 <= value <= 255
                        for value in (*runtime, *config, *feedback, *standalone))
                and config[:2] == FIRMWARE and config[5] == reply["id"] and config[33] == 0
                and runtime[0] == standalone[0] and runtime[1] == 0 and runtime[4:8] == [0] * 4
                and feedback[8:10] == [0, 0] and 105 <= feedback[6] <= 126 and feedback[7] < 50):
            probe = _probe_diagnostics(reply)
            raise PhysicalGatewayError(
                f"Follower ID {reply['id']} is not a healthy position-mode servo.",
                details=_witness_diagnostics(current, started_s=started_s, completed_s=completed_s,
                                             check="healthy_position_mode", failed_servo_id=reply["id"],
                                             failed_fields=probe.get("health_failures", [])),
            )
        pos = int.from_bytes(bytes(feedback[:2]), "little")
        eff = int.from_bytes(bytes(feedback[11:13]), "little")
        effective.append(eff)
        raw.append(pos)
        goals.append(int.from_bytes(bytes(runtime[2:4]), "little"))
        caps.append(int.from_bytes(bytes(runtime[8:10]), "little"))
        torque.append(standalone[0])
        if standalone[0] == 0:
            current_word = int.from_bytes(bytes(feedback[13:15]), "little")
            if not (feedback[2:6] == [0] * 4 and feedback[10] == 0
                    and current_word in STOPPED_ZERO_CURRENT_WORDS):
                probe = _probe_diagnostics(reply)
                activity_failures.append((reply["id"], probe.get("stopped_activity_fields", []), probe))
    if activity_failures:
        first_id, first_fields, first_probe = activity_failures[0]
        matches_plus1 = (
            torque == [0] * 6
            and len(activity_failures) == 1
            and first_fields == ["current"]
            and first_probe["current_word"] == MEASURED_IDLE_CURRENT_WORD
            and all(eff == pos for eff, pos in zip(effective, raw, strict=True))
        )
        details = _witness_diagnostics(
            current, started_s=started_s, completed_s=completed_s,
            check="stopped_activity", failed_servo_id=first_id, failed_fields=first_fields,
        )
        details["matches_measured_idle_current_plus1"] = matches_plus1
        details["activity_failure_servo_ids"] = [servo_id for servo_id, _, _ in activity_failures]
        details["parsed_state"] = {
            "raw": raw, "goals": goals, "caps": caps, "torque": torque, "effective_targets": effective,
        }
        raise PhysicalGatewayError(
            f"Stopped follower ID {first_id} reports velocity, duty, motion or current.",
            details=details,
        )
    return {"proof_class": "physical_read_only", "raw": raw, "goals": goals, "caps": caps, "torque": torque,
            "effective_targets": effective,
            "all_six_torque_off": torque == [0] * 6, "register_writes_sent": 0,
            "read_started_s": started_s, "read_completed_s": completed_s}


def read_stopped(port: str, *, inspect=inspect_isolated_servo_read_only,
                 confirm_idle_current_plus1: bool = False) -> dict[str, Any]:
    """Independent six-motor witness on a fresh port. Zero writes.

    Default mode validates one packet strictly (zero current words 0 or 32768 only).
    With ``confirm_idle_current_plus1=True``, a single-axis raw ``+1`` idle-current
    reading matching the pinned 60 s zero-write survey triggers at most one zero-write
    confirmation read that must pass strictly with zero current and identical state.
    """
    started = time.monotonic()
    current = inspect(port, FOLLOWER_SERIAL, candidate_ids=tuple(range(1, 7)), include_configuration=True)
    completed = time.monotonic()
    try:
        return _validate_stopped_witness(current, started_s=started, completed_s=completed)
    except PhysicalGatewayError as initial_error:
        initial_details = initial_error.details if isinstance(initial_error.details, dict) else {}
        if not (confirm_idle_current_plus1 and initial_details.get("matches_measured_idle_current_plus1") is True):
            raise
        servo_id = initial_details["failed_servo_id"]
        initial_state = initial_details["parsed_state"]
        trigger_probe = initial_details["probes"][servo_id - 1]
        confirm_started = time.monotonic()
        try:
            confirm_raw = inspect(port, FOLLOWER_SERIAL, candidate_ids=tuple(range(1, 7)), include_configuration=True)
            confirm_completed = time.monotonic()
            confirmed = _validate_stopped_witness(
                confirm_raw, started_s=confirm_started, completed_s=confirm_completed
            )
        except PhysicalGatewayError as confirm_error:
            confirm_details = confirm_error.details if isinstance(confirm_error.details, dict) else {}
            details: dict[str, Any] = {
                "stage": "read_stopped",
                "check": "idle_current_plus1_confirmation",
                "failed_servo_id": servo_id,
                "failed_joint": ROBOT_JOINTS[servo_id - 1],
                "failed_fields": ["current"],
                "matches_measured_idle_current_plus1": True,
                "confirmation_attempted": True,
                "confirmation_reads": IDLE_CURRENT_CONFIRMATION_READS,
                "confirmation_error": str(confirm_error),
                "confirmation_failed_servo_id": confirm_details.get("failed_servo_id"),
                "confirmation_failed_fields": confirm_details.get("failed_fields"),
                "read_started_s": started,
                "read_completed_s": confirm_details.get("read_completed_s", time.monotonic()),
                "probes": confirm_details.get("probes", initial_details.get("probes", [])),
                "raw_witness": confirm_details.get("raw_witness", current),
                "initial_witness": initial_details,
                "confirmation_witness": confirm_details,
            }
            raise PhysicalGatewayError(
                f"{initial_error} Zero-write confirmation failed: {confirm_error}",
                details=details,
            ) from confirm_error
        except Exception as confirm_error:
            details = {
                "stage": "read_stopped",
                "check": "idle_current_plus1_confirmation_io",
                "failed_servo_id": servo_id,
                "failed_joint": ROBOT_JOINTS[servo_id - 1],
                "failed_fields": ["current"],
                "matches_measured_idle_current_plus1": True,
                "confirmation_attempted": True,
                "confirmation_reads": IDLE_CURRENT_CONFIRMATION_READS,
                "confirmation_error": f"{type(confirm_error).__name__}: {confirm_error}",
                "read_started_s": started,
                "read_completed_s": time.monotonic(),
                "probes": initial_details.get("probes", []),
                "raw_witness": current,
                "initial_witness": initial_details,
            }
            raise PhysicalGatewayError(
                f"{initial_error} Zero-write confirmation failed: {type(confirm_error).__name__}: {confirm_error}",
                details=details,
            ) from confirm_error
        changed_fields = [
            key for key in ("torque", "raw", "goals", "caps", "effective_targets")
            if confirmed[key] != initial_state[key]
        ]
        if not confirmed["all_six_torque_off"] or changed_fields:
            if not confirmed["all_six_torque_off"] and "torque" not in changed_fields:
                changed_fields.insert(0, "torque")
            confirm_witness = _witness_diagnostics(
                confirm_raw, started_s=confirm_started, completed_s=confirm_completed,
                check="idle_current_plus1_confirmation_state_changed",
                failed_servo_id=servo_id, failed_fields=changed_fields,
            )
            details = {
                "stage": "read_stopped",
                "check": "idle_current_plus1_confirmation_state_changed",
                "failed_servo_id": servo_id,
                "failed_joint": ROBOT_JOINTS[servo_id - 1],
                "failed_fields": ["current"],
                "changed_fields": changed_fields,
                "matches_measured_idle_current_plus1": True,
                "confirmation_attempted": True,
                "confirmation_reads": IDLE_CURRENT_CONFIRMATION_READS,
                "read_started_s": started,
                "read_completed_s": confirm_completed,
                "initial_state": initial_state,
                "confirmation_state": {
                    key: confirmed[key] for key in ("torque", "raw", "goals", "caps", "effective_targets")
                },
                "probes": confirm_witness["probes"],
                "raw_witness": confirm_raw,
                "initial_witness": initial_details,
                "confirmation_witness": confirm_witness,
            }
            raise PhysicalGatewayError(
                f"{initial_error} Zero-write confirmation observed changed state ({', '.join(changed_fields)}).",
                details=details,
            )
        confirmed["idle_current_plus1_confirmed"] = {
            "servo_id": servo_id,
            "joint": ROBOT_JOINTS[servo_id - 1],
            "current_word": MEASURED_IDLE_CURRENT_WORD,
            "current_bytes": list(trigger_probe["current_bytes"]),
            "confirmation_reads": IDLE_CURRENT_CONFIRMATION_READS,
            "initial_read_started_s": started,
            "initial_read_completed_s": completed,
            "initial_probe": trigger_probe,
            "initial_raw_witness": current,
        }
        return confirmed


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
    if not (set(stamps) == CAMERA_IDS and all(-0.03 <= now - stamp <= CAMERA_MAX_AGE_SECONDS
                                              for stamp in stamps.values())):
        raise PhysicalGatewayError(
            "A reviewed camera has no fresh frame.",
            details={
                "stage": "fresh_cameras",
                "clock_monotonic_s": now,
                "camera_stamps": stamps,
                "ages_s": {name: now - stamp for name, stamp in stamps.items()},
                "missing_cameras": sorted(CAMERA_IDS - set(stamps)),
                "max_age_seconds": CAMERA_MAX_AGE_SECONDS,
            },
        )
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
    time_out, time_reverse, time_return = (sum(s for s, _ in SEGMENTS[:end]) for end in (3, 5, 7))
    found = {
        "out": plateau([r for r in rows if r["t"] <= time_out], OUT),
        "reverse": plateau([r for r in rows if time_out < r["t"] <= time_reverse], REVERSE),
        "return": plateau([r for r in rows if time_reverse < r["t"] <= time_return], RETURN),
        "restore": plateau([r for r in rows if r["t"] > time_return], GOALS[INDEX]),
    }
    bands = {"out": OUT_BAND, "reverse": REVERSE_BAND, "return": RETURN_BAND, "restore": RETURN_BAND}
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
        captured_witness: list[Any] = []

        def observing_inspect(*args: Any, **kwargs: Any) -> Any:
            result = inspect(*args, **kwargs)
            captured_witness.append(result)
            return result

        def persist_preclaim_refusal(stage: str, error: PhysicalGatewayError,
                                     *, initial_state: dict[str, Any] | None = None) -> None:
            details = dict(error.details) if isinstance(error.details, dict) else {}
            details.setdefault("stage", stage)
            if initial_state is not None and "initial" not in details:
                details["initial"] = initial_state
            if captured_witness and "raw_witness" not in details:
                details["raw_witness"] = captured_witness[-1]
            if "probes" not in details and isinstance(details.get("raw_witness"), dict):
                probes = details["raw_witness"].get("probes")
                if isinstance(probes, list):
                    details["probes"] = [_probe_diagnostics(reply) for reply in probes]
            try:
                refused_at = now()
            except Exception:
                refused_at = datetime.now(UTC)
            record: dict[str, Any] = {
                "schema_version": 1,
                "proof_class": "physical_read_only_preflight_refusal",
                "scope": SCOPE,
                "trial_consumed": False,
                "power_applied": False,
                "refused_utc": refused_at.isoformat(),
                "stage": stage,
                "refused": str(error),
                "authority": authority,
                "details": details,
            }
            witness_payload = details.get("raw_witness")
            if isinstance(witness_payload, dict):
                record["register_writes_sent"] = witness_payload.get("register_writes_sent")
                record["motion_commands_sent"] = witness_payload.get("motion_commands_sent")
                record["port_closed"] = witness_payload.get("port_closed")
            refusals_dir = DIRECTORY / "refusals"
            try:
                refusals_dir.mkdir(parents=True, exist_ok=True)
                stamp = refused_at.strftime("%Y%m%dT%H%M%S%fZ")
                path = refusals_dir / f"preflight-refusal-{stamp}.json"
                seq = 1
                while path.exists():
                    path = refusals_dir / f"preflight-refusal-{stamp}-{seq:02d}.json"
                    seq += 1
                _atomic_json(path, record)
                details["refusal_record"] = str(path)
            except OSError as io_error:
                details["refusal_record_error"] = str(io_error)
            error.details = details

        port, profile = endpoint()
        require(profile == PROFILE, "Follower calibration changed.")
        gateway = gateway_factory()
        require(gateway.identity.follower_port == port
                and gateway.identity.follower_calibration_sha256 == PROFILE, "Bench identity changed.")
        try:
            initial = read_stopped(port, inspect=observing_inspect, confirm_idle_current_plus1=True)
        except PhysicalGatewayError as error:
            persist_preclaim_refusal("initial_read_stopped", error)
            raise
        raw = initial["raw"]
        if not (initial["all_six_torque_off"] and raw[INDEX] == ANCHOR[INDEX]
                and all(abs(value - center) <= 1 for value, center in zip(raw, ANCHOR, strict=True))
                and tuple(initial["goals"]) == GOALS and tuple(initial["caps"]) == CAPS):
            mismatches: list[str] = []
            if not initial["all_six_torque_off"]:
                mismatches.append("torque_not_all_off")
            if raw[INDEX] != ANCHOR[INDEX]:
                mismatches.append("wrist_anchor")
            if any(abs(raw[i] - ANCHOR[i]) > 1 for i in range(6) if i != INDEX):
                mismatches.append("peer_drift")
            if tuple(initial["goals"]) != GOALS:
                mismatches.append("goals")
            if tuple(initial["caps"]) != CAPS:
                mismatches.append("caps")
            error = PhysicalGatewayError(
                "The follower is not at the reviewed start, goals and limits. No power was applied.",
                details={
                    "stage": "initial_start_state",
                    "check": "reviewed_start_state",
                    "mismatches": mismatches,
                    "expected": {
                        "anchor_raw": list(ANCHOR),
                        "goals_raw": list(GOALS),
                        "caps": list(CAPS),
                        "torque": [0] * 6,
                    },
                    "initial": initial,
                    "raw_minus_anchor": [value - center for value, center in zip(raw, ANCHOR, strict=True)],
                },
            )
            persist_preclaim_refusal("initial_start_state", error, initial_state=initial)
            raise error
        try:
            require(read_authority(now=now()) == authority, "Authority changed after the initial read.")
        except PhysicalGatewayError as error:
            persist_preclaim_refusal("post_read_authority", error, initial_state=initial)
            raise
        out.mkdir(parents=True, exist_ok=True)
        claim(out / "session-claim.json", authority)
        report: dict[str, Any] = {"scope": SCOPE, "proof_class": "physical_single_axis_digital_follow_attempt",
                                  "whole_arm_sync": False, "physical_leader_opened": False,
                                  "authority": authority, "bindings": bindings(), "initial": initial, "errors": []}
        _atomic_json(out / "receipt.json", report)
        cameras: dict[str, Any] = {}

        def failed(stage, error):
            report["errors"].append(f"{stage}: {type(error).__name__}: {error}")
            details = getattr(error, "details", None)
            if details is not None:
                report.setdefault("error_details", []).append(
                    {"stage": stage, "error": f"{type(error).__name__}: {error}", "details": details}
                )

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
                final = report["independent_final"] = read_stopped(
                    port, inspect=inspect, confirm_idle_current_plus1=True
                )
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
            "commands_raw": {"out": OUT, "reverse": REVERSE, "return": RETURN, "restore": GOALS[INDEX]},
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
        payload: dict[str, Any] = {"scope": SCOPE, "passed": False, "refused": str(error)}
        details = error.details
        if isinstance(details, dict):
            for key in ("stage", "check", "failed_servo_id", "failed_joint", "failed_fields",
                        "changed_fields", "matches_measured_idle_current_plus1",
                        "confirmation_attempted", "confirmation_error",
                        "mismatches", "refusal_record", "refusal_record_error",
                        "read_started_s", "read_completed_s", "raw_minus_anchor"):
                if key in details:
                    payload[key] = details[key]
            if "probes" in details:
                payload["probes"] = details["probes"]
            elif "initial" in details:
                payload["initial"] = details["initial"]
        print(json.dumps(payload, indent=2, default=str))
        return 1
    print(json.dumps({key: report.get(key) for key in (
        "passed", "errors", "encoder", "terminal", "released_and_verified_off",
        "recordings_bracket_first_write_and_release", "camera_motion_confirmation")}, indent=2, default=str))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
