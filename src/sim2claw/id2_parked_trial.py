"""Run one independently reviewed, shoulder-only load pickup from the measured park.

Default mode describes the test offline. --execute requires an exact independent
review, a fresh bench confirmation and an unused one-shot claim.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import signal
import time

from . import digital_follower, id2_retained_start as shoulder, id5_digital_follow as bench
from .id6_retained_start import claim
from .physical_gateway import PhysicalGatewayError, inspect_isolated_servo_read_only
from .sync_capture import Camera, assigned_cameras, inventory
from .sync_session import exclusive_session
from .teleop_recording import _atomic_json

DIRECTORY = bench.ROOT / "runs/sync-button/id2-retained-start-20261205"
REFERENCE = DIRECTORY / "passive-20261205T233038826980Z/passive.json"
SINGLE_AXIS_SCREEN = bench.IDLE_CURRENT_SURVEY.parent / "shoulder-only-screen.json"
SCOPE = "assembled_id2_parked_explicit_enable_cap50_zero_goal_writes"
CONFIRM_SECONDS = 60


def require(condition, reason):
    if not condition:
        raise PhysicalGatewayError(reason)


def config_bytes(packet):
    return [p["registers"]["persistent_configuration"]["data"] for p in packet["probes"]]


def bindings():
    """The independent reviewer supplies and binds its clearance assessment."""
    source = Path(__file__).parent
    sources = {
        "runner": Path(__file__), "procedure": source / "id2_retained_start.py",
        "gateway": source / "physical_gateway.py", "factory": source / "digital_follower.py",
        "camera_and_reader": source / "id5_digital_follow.py", "deadline_and_claim": source / "id6_retained_start.py",
        "camera": source / "sync_capture.py", "session": source / "sync_session.py",
        "preflight": source / "teleop_recording.py", "camera_config": bench.CAMERA_CONFIG,
        "camera_helper": bench.CAMERA_HELPER, "requirements": bench.ROOT / "uv.lock",
        "park_reference": REFERENCE, "shoulder_pose_screen": SINGLE_AXIS_SCREEN,
        "clearance_assessment": DIRECTORY / "geometry" / "assessment.json",
    }
    return {
        "scope": SCOPE, "sha256": {key: bench.digest(path) for key, path in sources.items()},
        "sdk_sha256": bench.sdk_sha256(), "bus_class": bench.BUS_CLASS, "serial": bench.FOLLOWER_SERIAL,
        "profile": bench.PROFILE, "stopped_reader_evidence": bench.verify_idle_current_evidence(),
        "stopped_current_policy": bench.STOPPED_CURRENT_POLICY,
        "anchor": list(shoulder.ANCHOR), "goals": list(shoulder.GOALS), "caps": list(shoulder.CAPS),
        "limited": list(shoulder.LIMITED), "shoulder_trip_counts": shoulder.TRIP_COUNTS,
        "peer_trip_counts": shoulder.PEER_TRIP_COUNTS, "screened_counts": list(shoulder.CORRIDOR),
        "hard_deadline_s": shoulder.ACTIVE_SECONDS, "observation_s": shoulder.OBSERVE_SECONDS,
        "release_reserve_s": shoulder.RELEASE_RESERVE_SECONDS, "post_release_samples": shoulder.POST_RELEASE_SAMPLES,
        "permitted_position_writes": 0, "active_joint": "shoulder_lift", "physical_leader": False,
    }


def authority():
    """Require a trial-specific, affirmative decision from an independent reviewer."""
    review_path = DIRECTORY / "independent-review.json"
    operator_path = DIRECTORY / "operator-confirmation.json"
    review_bytes, op_bytes = review_path.read_bytes(), operator_path.read_bytes()
    pin = sha256(review_bytes).hexdigest()
    review, op = json.loads(review_bytes), json.loads(op_bytes)
    require((DIRECTORY / "authorized-review.sha256").read_text().strip() == pin
            and review.get("approved") is True and review.get("scope") == SCOPE
            and review.get("bindings") == bindings()
            and all(isinstance(review.get(key), str) and review[key].strip() for key in ("reviewer", "decision_id"))
            and review.get("physical_engagement_and_release_clearance_accepted") is True,
            "Independent code and physical release review required for this exact shoulder trial.")
    assessment = json.loads((DIRECTORY / "geometry" / "assessment.json").read_bytes())
    require(assessment.get("physical_release_envelope_bounded") is True,
            "The reviewed evidence does not bound the arm's travel after motor power is lost.")
    require(op.get("scope") == SCOPE and op.get("approved_review_sha256") == pin
            and all(op.get(key) is True for key in (
                "at_working_independent_supply_switch", "shoulder_and_peer_release_path_clear",
                "hands_and_cables_clear", "jaws_empty_and_pad_secure"))
            and isinstance(op.get("confirmation_source"), str) and op["confirmation_source"].strip(),
            "The shoulder trial requires its own operator confirmation at the cutoff.")
    reviewed = datetime.fromisoformat(review["reviewed_utc"])
    confirmed = datetime.fromisoformat(op["confirmed_utc"])
    now = datetime.now(UTC)
    require(reviewed.utcoffset() is not None and confirmed.utcoffset() is not None
            and reviewed <= confirmed <= now and (now - confirmed).total_seconds() <= CONFIRM_SECONDS,
            "Operator confirmation is missing, expired or has an invalid timestamp.")
    return {"review_sha256": pin, "operator_sha256": sha256(op_bytes).hexdigest()}


def stopped(port, *, initial):
    packets = []

    def inspect(*args, **kw):
        packet = inspect_isolated_servo_read_only(*args, **kw)
        packets.append(packet)
        return packet
    row = bench.read_stopped(port, inspect=inspect, confirm_idle_current_plus1=True)
    reference = json.loads(REFERENCE.read_bytes())
    expected_config = config_bytes(reference["packets"][0]["packet"])
    require(all(p["port"] == port and p["baudrate"] == 1_000_000
                and p["adapter_serial_number"] == bench.FOLLOWER_SERIAL
                and config_bytes(p) == expected_config for p in packets),
            "Live device identity or stored configuration differs from the measured park.")
    row["raw_packets"] = packets
    if initial and not (row["all_six_torque_off"] and tuple(row["caps"]) == shoulder.CAPS
                        and tuple(row["goals"]) == shoulder.GOALS and tuple(row["raw"]) == shoulder.ANCHOR
                        and row["raw"] == row["effective_targets"]):
        raise PhysicalGatewayError("Start pose, torque bank, stored goals, limits or effective targets changed.",
                                   details=row)
    return row


def terminal_ok(row):
    return (row.get("all_six_torque_off") and tuple(row["caps"]) == shoulder.CAPS
            and tuple(row["goals"]) == shoulder.GOALS and row["effective_targets"] == row["raw"]
            and all(abs(val - ref) < (shoulder.TRIP_COUNTS if i == 1 else shoulder.PEER_TRIP_COUNTS)
                    for i, (val, ref) in enumerate(zip(row["raw"], shoulder.ANCHOR, strict=True))))


def run():
    checked = authority()
    out = DIRECTORY / "one-shot"
    with exclusive_session(bench.ROOT):
        require(not (out / "session-claim.json").exists(), "This shoulder trial has already been consumed.")
        gateway = digital_follower.make_digital_gateway()
        port = gateway.identity.follower_port
        require(gateway.identity.follower_calibration_sha256 == bench.PROFILE
                and gateway.identity.leader_port == digital_follower.DIGITAL_LEADER_PORT,
                "The bench gateway identity changed.")
        try:
            initial = stopped(port, initial=True)
        except PhysicalGatewayError as exc:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            _atomic_json(DIRECTORY / f"preflight-refused-{stamp}.json",
                         {"error": str(exc), "details": exc.details, "power_applied": False})
            raise
        out.mkdir(exist_ok=True)
        claim(out / "session-claim.json", checked)
        report = {"scope": SCOPE, "authority": checked, "initial": initial, "errors": [],
                  "proof_class": "physical_single_shoulder_activation_attempt", "passed": False}
        _atomic_json(out / "receipt.json", report)
        cameras = {}

        def report_error(stage, exc):
            report["errors"].append(f"{stage}: {type(exc).__name__}: {exc}")
            if getattr(exc, "details", None) is not None:
                report.setdefault("error_details", []).append({"stage": stage, "details": exc.details})

        def gate():
            require(authority() == checked, "Shoulder trial authority changed before activation.")
            return {"checked_utc": datetime.now(UTC).isoformat(), **checked}
        try:
            assigned, missing = assigned_cameras(json.loads(bench.CAMERA_CONFIG.read_bytes()), inventory())
            require(not missing and {x["id"] for x in assigned} == bench.CAMERA_IDS,
                    "The three reviewed cameras must be present.")
            for entry in assigned:
                name = entry["id"]
                cameras[name] = Camera(bench.CAMERA_HELPER, entry, out / name)
            deadline = time.monotonic() + bench.CAMERA_START_SECONDS
            while set(bench.camera_stamps(cameras)) != bench.CAMERA_IDS:
                require(time.monotonic() < deadline, "Missing camera frames during initialization.")
                time.sleep(.02)
            gate()
            action = report["action"] = shoulder.execute(
                gateway, clearance_guard=lambda: bench.fresh_cameras(cameras), activation_gate=gate,
                bus_check=lambda bus: bench.check_bus(bus, port), panic=bench.operator_panic)
            report["errors"].extend(action["errors"])
        except BaseException as exc:
            report_error("Shoulder trial", exc)
        finally:
            # The procedure closes the guarded bus; do not reopen a writer during verification.
            try:
                final = report["independent_final"] = stopped(port, initial=False)
                require(final["all_six_torque_off"], "A motor is still powered.")
            except BaseException as exc:
                report_error("Independent torque read", exc)
                bench.operator_panic("Shoulder test: six motors off could not be verified. Cut motor power now.")
            for name, cam in cameras.items():
                try:
                    cam.stop()
                except BaseException as exc:
                    report_error(f"Stop {name}", exc)
            for name, cam in cameras.items():
                try:
                    report.setdefault("recordings", {})[name] = cam.finish()
                except BaseException as exc:
                    report_error(f"Finish {name}", exc)
            action = report.get("action", {})
            streams = report.get("recordings", {})
            enable, off = action.get("enable_host_s"), action.get("immediate_all_off_host_s")
            report["recordings_bracket_activation_release"] = bool(
                enable and off and enable <= off and set(streams) == bench.CAMERA_IDS
                and all(x["first_host_s"] <= enable and x["last_host_s"] >= off for x in streams.values()))
            report["passed"] = bool(
                not report["errors"] and action.get("status") == "completed"
                and report["recordings_bracket_activation_release"] and terminal_ok(report.get("independent_final", {})))
            _atomic_json(out / "receipt.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--bindings", action="store_true")
    opts.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(bindings() if args.bindings else {"scope": SCOPE, "opens_hardware": False}, indent=2))
        return 0

    def interrupt(signum, frame):
        raise InterruptedError(f"Trial interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        result = run()
    except (OSError, ValueError, KeyError, PhysicalGatewayError) as exc:
        print(json.dumps({"scope": SCOPE, "passed": False, "error": str(exc)}))
        return 1
    print(json.dumps({"scope": SCOPE, "passed": result["passed"], "errors": result["errors"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
