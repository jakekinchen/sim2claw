"""Run one absolute workcell XYZ request and return to Ready in simulation only."""

import argparse
from hashlib import sha256
import json
import sys
from pathlib import Path

import numpy as np

from sim2claw.autonomous_rehearsal import Scenario, prepare, rehearse
from sim2claw.digital_follower import FOLLOWER_ADAPTER_SERIAL, normalize_raw
from sim2claw.pendant_studio import PendantKinematicsService
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.release_evidence import MAX_GAP_S, RELEASE_SAMPLES, startup_assessment
from sim2claw.robot_bench import DEFAULT_SYSID_V2_MODEL
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE
from sim2claw.teleop_recording import _calibration_paths
from sim2claw.torque_readback import inspect_reply

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.benchmark_autonomous import MODEL, baseline, diagnose, sha
from tools.record_follower_rest import summarize


def recorded_start(document):
    """Accept legacy snapshots or the recorder's raw inspection, never a summary alone."""
    try:
        if "rest_trace" not in document and "samples" in document and "probes" not in document:
            return baseline(document["samples"]), None
        return _rest_trace(document)
    except (KeyError, IndexError, TypeError, OverflowError) as error:
        raise ValueError("Malformed follower recording") from error


def _rest_trace(doc):
    trace = doc["rest_trace"]
    rows = trace["samples"]
    if ("samples" in doc or doc["schema_version"] != "sim2claw.isolated_servo_read_only.v1"
            or doc["proof_class"] != "physical_read_only_servo_identity_and_health"
            or doc["adapter_serial_number"] != FOLLOWER_ADAPTER_SERIAL
            or doc["candidate_ids"] != list(range(1, 7)) or doc["port_closed"] is not True
            or trace["hardware_authority"] is not False or trace["release_observed"] is not False
            or len(rows) != RELEASE_SAMPLES or trace["expected_samples"] != RELEASE_SAMPLES):
        raise ValueError("Expected a complete stationary follower recording")
    summary = summarize(doc)
    inventory = summary["inventory"]
    if not inventory or not inventory["all_six_torque_off"] or summary["completed_sweeps"] != len(rows):
        raise ValueError("Incomplete or active follower recording")
    packets = doc["transmitted_packets"]
    # Each ID has a ping, model read and five inventory reads.
    n_inventory = 7 * len(doc["probes"])
    if len(packets) != n_inventory + 12 * len(rows) or any(
        p[:2] != [255, 255] or p[2] not in range(1, 7) or len(p) != p[3] + 4
        or sum(p[2:]) % 256 != 255 or (p[3:5] != [2, 1] and p[3:5] != [4, 2])
        for p in packets
    ):
        raise ValueError("Invalid passive request log")

    # Independently compare all six register pairs to the inventory. An
    # isolated current report can coexist with an unchanged *kinematic*
    # starting pose. Preserve the failed diagnostic separately in that case.
    events, last_end = [], {}
    previous = rows[0]["start"]
    for sweep, row in enumerate(rows, 1):
        if len(row["reads"]) != 12 or not previous <= row["start"] <= row["end"] <= previous + MAX_GAP_S:
            raise ValueError("Missing or stale sweep")
        previous = row["start"]
        for index, entry in enumerate(row["reads"]):
            motor = 1 + index // 2
            key, address, size = (("runtime_configuration", 40, 10), ("present_telemetry", 56, 15))[index % 2]
            data = entry["data"]
            wire = bytes.fromhex(entry["rx_hex"])
            reply = inspect_reply(wire, [motor], size)
            position = (motor, address)
            packet = packets[n_inventory + (sweep - 1) * 12 + index]
            if ((entry["id"], entry["address"]) != position or packet[2:7] != [motor, 4, 2, address, size]
                    or entry["truncated"] or entry["communication_result"] or entry["device_error"]
                    or entry["received_bytes"] != len(wire) or reply["issue"]
                    or bytes(data).hex() != reply["frames"][0]["payload_hex"]
                    or not previous <= entry["start"] <= entry["end"] <= row["end"]
                    or entry["end"] - last_end.get(position, row["start"]) > MAX_GAP_S):
                raise ValueError("Missing, invalid or stale recorded reply")
            previous = last_end[position] = entry["end"]
            ref = doc["probes"][motor - 1]["registers"][key]["data"]
            if address == 40:
                if data[0] or data != ref:
                    raise ValueError("Torque or goal changed during recording")
            else:
                if any(data[2:6] + data[8:11]) or data[:2] != ref[:2] or data[11:13] != ref[11:13]:
                    raise ValueError("Moving or inconsistent follower recording")
                current = int.from_bytes(bytes(data[13:]), "little")
                if current:
                    events.append(dict(id=motor, sweep=sweep, raw=current))
        if previous != row["end"]:
            raise ValueError("Sweep timing disagrees with last reply")
    expected_issue = f"ID {events[0]['id']} nonzero current feedback" if events else None
    if events != trace["current_events"] or trace["issue"] != expected_issue:
        raise ValueError("Current diagnostic disagrees with wire data")
    if (doc["profile_sha256"] != RECALIBRATED_FOLLOWER_PROFILE or summary["duration_s"] < 3
            or any(not 0 <= v <= 4095 for k in ("raw", "retained_goal_raw") for v in inventory[k])):
        raise ValueError("Invalid follower profile, counts or duration")
    return inventory, dict(sweeps=len(rows), issue=trace["issue"], current_events=events,
                           duration_s=summary["duration_s"], port_closed=True)


def simulate(inspection, xyz_mm):
    calibration = _calibration_paths()["follower"]
    model_path = DEFAULT_SYSID_V2_MODEL
    if sha(calibration) != RECALIBRATED_FOLLOWER_PROFILE or sha(model_path) != MODEL:
        raise ValueError("Unexpected model or calibration")
    raw = inspection.read_bytes()
    row, recording = recorded_start(json.loads(raw))
    service = PendantKinematicsService()
    model = json.loads(model_path.read_text())
    config = json.loads(calibration.read_text())
    q, assessment = diagnose(service, row, config, model)
    report = dict(proof_class="simulation", hardware_authority=False, release_evaluated=False,
                  assumption="Already aligned and held at the measured rest position",
                  inspection_sha256=sha256(raw).hexdigest(), model_sha256=MODEL, inspection=assessment,
                  startup=startup_assessment(row), recording=recording, powered_start_evaluated=False,
                  xyz_mm=xyz_mm, route_passed=False, passed=False)
    try:
        target = np.asarray(xyz_mm, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Expected three finite millimeter coordinates")
        rad = physical_values_to_sim(q, service.joint_ranges[-1])
        ready = service.ready_plan(rad, speed_percent=50, use_feedforward=True)
        origin = 1000*np.array(ready["target"]["tcp_xyz_m"])
        plan = prepare(service, q, [target-origin, [0,0,0]], depart=True, hold_s=2.15)
        if not np.allclose(plan["goals"][1], target, rtol=0, atol=1e-6):
            raise ValueError("Requested point changed during planning")
        cases = [Scenario("nominal"), Scenario("stress", 10, 1.2),
                 Scenario("stress_encoder_grid", 10, 1.2, encoder_grid=True)]
        if recording:
            # Separate experiment, same requested route. The drive's actual
            # command history on enable is unknown even with stable feedback.
            prior = normalize_raw(config, row["retained_goal_raw"])
            report["retained_history_simulations"] = [
                rehearse(service, plan, model, case, settle_gain=.7, initial_command_phys=prior)
                for case in cases
            ]
        results = report["simulations"] = []
        for case in cases:
            result = rehearse(service, plan, model, case, settle_gain=.7,
                              initial_command_phys=q if recording else None)
            results.append(result)
            if not result["passed"]:
                report["reason"] = result["reason"]
                return report
        report["route_passed"] = True
        if recording and recording["issue"]:
            report["reason"] = "Recorded diagnostic failed: " + recording["issue"]
        elif recording and not all(r["passed"] for r in report["retained_history_simulations"]):
            report["reason"] = "Retained command history failed the simulated route"
        else:
            report.update(passed=True, reason="All simulated routes passed")
    except ValueError as error:
        report["reason"] = str(error)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inspection", type=Path,
                        help="Raw inspection.json from record_follower_rest or a legacy snapshot series")
    parser.add_argument("--xyz-mm", type=float, nargs=3, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.xyz_mm).all():
        parser.error("Nonfinite request")
    try:
        result = simulate(args.inspection, args.xyz_mm)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 2)
