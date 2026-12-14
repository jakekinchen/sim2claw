"""Offline target and return from a hypothetical park. No live execution path."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim2claw.autonomous_rehearsal import WINDOW, Scenario, prepare, rehearse
from sim2claw.digital_follower import normalize_raw
from sim2claw.pendant_studio import PendantKinematicsService
from sim2claw.release_evidence import RAW_TOLERANCE, alignment_issue, startup_assessment
from sim2claw.robot_bench import DEFAULT_SYSID_V2_MODEL
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE
from sim2claw.teleop_recording import _calibration_paths
from tools.benchmark_autonomous import MODEL, baseline, diagnose, sha


def handoff(phase, park, scale):
    """Estimate count differences at the powered endpoint, before any release."""
    hold = np.asarray(phase["park_hold"])
    if hold.shape != (WINDOW, 2, 6) or not np.isfinite(hold).all():
        raise ValueError("Missing park commands or observations")
    goal = np.floor((hold[:, 0] - park) * scale + 1e-9)
    measured = np.rint((hold[:, 1] - park) * scale)
    gaps = np.stack([measured - goal, measured, goal]).astype(int)
    return dict(measured_minus_goal=gaps[0].tolist(), measured_minus_park=gaps[1].tolist(),
                goal_minus_park=gaps[2].tolist(), peak_counts=int(abs(gaps).max()))


def run(path, folder, *, measured_departure=False):
    calibration = _calibration_paths()["follower"]
    if sha(calibration) != RECALIBRATED_FOLLOWER_PROFILE or sha(DEFAULT_SYSID_V2_MODEL) != MODEL:
        raise ValueError("Need reviewed calibration and fitted model")
    sample = baseline(json.loads(path.read_text())["samples"])
    cal = json.loads(calibration.read_text())
    model = json.loads(DEFAULT_SYSID_V2_MODEL.read_text())
    service = PendantKinematicsService()
    park = normalize_raw(cal, sample["retained_goal_raw"])
    jaw = cal["gripper"]
    scale = np.array([4095/360]*5 + [(jaw["range_max"]-jaw["range_min"])/100])
    measured, current = diagnose(service, sample, cal, model)
    current["alignment_issue"] = alignment_issue(sample["raw"], sample["retained_goal_raw"])
    _, alternative = diagnose(service, dict(sample, raw=sample["retained_goal_raw"]), cal, model)
    scenarios = [Scenario("nominal"), Scenario("stress", 10, 1.2),
                 Scenario("stress_grid", 10, 1.2, encoder_grid=True)]
    if measured_departure:
        # Evaluate both histories even if the actual gateway would refuse.
        # The retained bank is only a hypothetical supported destination.
        start = measured
        histories = {"matched": measured, "retained_pending": park}
    else:
        start = park
        histories = {"park": None}
    targets = [[8,0,0], [-8,0,0], [0,8,0], [0,-8,0], [0,0,8], [0,0,-8], [2,0,0]]
    unseen = [[x, y, 0] for x in (-5, 5) for y in (-5, 5)]
    targets.extend(unseen)
    files = [path, calibration, DEFAULT_SYSID_V2_MODEL, Path(__file__), Path("tools/benchmark_autonomous.py"),
             *[Path("src/sim2claw") / (s+".py") for s in (
               "autonomous_rehearsal","pendant_motion","pendant_studio","pendant_trajectory",
               "sync_route","physical_sim_replay","robot_bench","current_workcell",
               "release_evidence","digital_follower")]]
    inputs = {str(f): sha(f) for f in files}
    design = dict(proof_class="simulation", inputs=inputs, hardware_authority=False, physical_trials=0,
                  startup_assessment=startup_assessment(sample), measured_departure=measured_departure,
                  histories=list(histories), initial_hold_s=int(measured_departure),
                  release_modeled=False, activation_modeled=False, support_verified=False,
                  passive_inspection_analysis=current, hypothetical_start_at_retained_goals=alternative,
                  scenarios=[vars(s) for s in scenarios], offsets_mm=targets, new_offsets_mm=unseen,
                  hold_s=2.15, settle_gain=.7, endpoint_count_limit=RAW_TOLERANCE)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"design.json").write_text(json.dumps(design, indent=2, allow_nan=False))
    rows = []
    for offset in targets:
        try:
            plan = prepare(service, start, [offset], park_cycle=True, hold_s=design["hold_s"],
                           depart=measured_departure, separate_park=park if measured_departure else None)
        except ValueError as exc:
            rows.extend(dict(offset_mm=offset, scenario=vars(s), history=h, passed=False, reason=str(exc))
                        for s in scenarios for h in histories)
            continue
        for scenario, history in ((s, h) for s in scenarios for h in histories):
            r = rehearse(service, plan, model, scenario, settle_gain=design["settle_gain"],
                         initial_command_phys=histories[history])
            r["history"] = history
            r["offset_mm"] = offset
            if r["passed"]:
                h = r["pre_release"] = handoff(r["phases"][-1], park, scale)
                if h["peak_counts"] > RAW_TOLERANCE:
                    r.update(passed=False, reason="Powered endpoint outside park tolerance")
            rows.append(r)
            print(offset, scenario.label, history, r["reason"], r.get("pre_release", {}).get("peak_counts"), flush=True)
    if any(sha(Path(f)) != digest for f, digest in inputs.items()):
        raise ValueError("Inputs changed during run")
    result = dict(proof_class="simulation", hardware_authority=False, design_sha256=sha(folder/"design.json"),
                  passed=sum(r["passed"] for r in rows), total=len(rows), episodes=rows,
                  by_history={h: sum(r["passed"] for r in rows if r["history"] == h) for h in histories})
    (folder/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inspection", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--measured-departure", action="store_true",
                        help="Start at saved encoder readings and compare two initial command histories")
    args = parser.parse_args()
    run(args.inspection, args.destination, measured_departure=args.measured_departure)
