"""Offline comparison of hypothetical powered command histories at a saved pose."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim2claw.autonomous_rehearsal import Scenario, tcp_mm
from sim2claw.digital_follower import normalize_raw
from sim2claw.pendant_motion import STS3215ActuatorPlant
from sim2claw.pendant_studio import PendantKinematicsService
from sim2claw.robot_bench import DEFAULT_SYSID_V2_MODEL
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE
from sim2claw.teleop_recording import _calibration_paths
from tools.benchmark_autonomous import MODEL, baseline, sha

STEP_MS = 5
DURATION_MS = 1000
# Hypotheses only. None means the measured pose is never substituted.
STALE_MS = (0, 5, 20, 50, 100, 250, None)


def compare(service, measured, retained, model, scenario, *, stale_ms, retained_preloaded=False):
    """Compare one history to a matched hold on the same powered plant.

    stale_ms controls the duration of the stale input after time zero. With
    retained_preloaded, the delay buffer already contains the old goal when
    simulation begins. Neither condition is inferred from the passive read.
    """
    if stale_ms is not None and (
        type(stale_ms) is not int or not 0 <= stale_ms < DURATION_MS or stale_ms % STEP_MS
    ):
        raise ValueError("Stale duration must be on the sample grid or None")
    if (type(retained_preloaded) is not bool or scenario.encoder_grid or scenario.feedback_age_ms
            or not np.isfinite([scenario.delay_ms, scenario.deadband_scale]).all()
            or scenario.delay_ms < 0 or scenario.deadband_scale <= 0):
        raise ValueError("Invalid startup scenario")

    def plant(history):
        p = STS3215ActuatorPlant(measured, initial_command_phys=history, model_payload=model)
        p.delay_s += scenario.delay_ms / 1000
        p.deadband *= scenario.deadband_scale
        return p

    matched = plant(measured)
    trial = plant(retained if retained_preloaded else measured)
    q0 = matched.position_phys
    tip0 = tcp_mm(service, q0)
    trace = []
    for t in range(0, DURATION_MS + STEP_MS, STEP_MS):
        if t:
            # The sample at t is the end of the preceding command interval.
            stale = stale_ms is None or t <= stale_ms
            trial.step(retained if stale else measured, STEP_MS / 1000)
            matched.step(measured, STEP_MS / 1000)
        q, ref = trial.position_phys, matched.position_phys
        tip = tcp_mm(service, q)
        ref_tip = tcp_mm(service, ref)
        trace.append(dict(
            time_ms=t, tip_error_mm=float(np.linalg.norm(tip - ref_tip)),
            tip_from_start_mm=float(np.linalg.norm(tip - tip0)),
            elbow_from_start_deg=float(q[2] - q0[2]), joint_error_vs_matched=(q - ref).tolist(),
        ))
    # max returns the first occurrence on a plateau.
    peak = max(trace, key=lambda row: row["tip_error_mm"])
    return dict(
        proof_class="simulation", hardware_authority=False, scenario=scenario.label,
        retained_preloaded=retained_preloaded, stale_ms=stale_ms,
        peak_mm=peak["tip_error_mm"], first_peak_ms=peak["time_ms"],
        final_mm=trace[-1]["tip_error_mm"], final_elbow_deg=trace[-1]["elbow_from_start_deg"],
        samples=trace,
    )


def run(path: Path, folder: Path):
    calibration = _calibration_paths()["follower"]
    sources = [path, calibration, DEFAULT_SYSID_V2_MODEL, Path(__file__),
               Path("tools/benchmark_autonomous.py"),
               *[Path("src/sim2claw") / (name + ".py") for name in (
                   "pendant_motion", "pendant_studio", "autonomous_rehearsal", "digital_follower",
                   "robot_bench", "physical_sim_replay", "sync_route", "current_workcell")]]
    inputs = {str(f): sha(f) for f in sources}
    if (inputs[str(calibration)] != RECALIBRATED_FOLLOWER_PROFILE
            or inputs[str(DEFAULT_SYSID_V2_MODEL)] != MODEL):
        raise ValueError("Need reviewed calibration and fitted model")
    row = baseline(json.loads(path.read_text())["samples"])
    cal = json.loads(calibration.read_text())
    measured, retained = (normalize_raw(cal, row[k]) for k in ("raw", "retained_goal_raw"))
    model = json.loads(DEFAULT_SYSID_V2_MODEL.read_text())
    scenarios = [Scenario("nominal"), Scenario("stress", delay_ms=10, deadband_scale=1.2)]
    design = dict(
        proof_class="simulation", hardware_authority=False, physical_trials=0,
        inputs=inputs, raw=row["raw"], retained_goal_raw=row["retained_goal_raw"],
        scenarios=[vars(s) for s in scenarios], step_ms=STEP_MS, duration_ms=DURATION_MS,
        stale_ms=STALE_MS, retained_preloaded=[False, True],
        reference="Same measured start, matched command history and matched hold throughout",
        stale_ms_definition="Old input duration after t=0, null means sustained",
        retained_preloaded_definition="Old goal already in delay buffer at t=0",
        omitted=["electrical activation", "partial engagement", "support", "contact dynamics",
                 "passive release", "motion authorization"],
    )
    folder.mkdir(parents=True, exist_ok=False)
    frozen = folder / "design.json"
    frozen.write_text(json.dumps(design, indent=2, allow_nan=False))
    service = PendantKinematicsService()
    episodes = folder / "episodes.jsonl"
    cases = []
    with episodes.open("x") as out:
        for scenario in scenarios:
            for preloaded in design["retained_preloaded"]:
                for duration in STALE_MS:
                    report = compare(service, measured, retained, model, scenario,
                                     stale_ms=duration, retained_preloaded=preloaded)
                    print(json.dumps(report, allow_nan=False), file=out, flush=True)
                    cases.append({k: v for k, v in report.items() if k != "samples"})
    if any(sha(f) != inputs[str(f)] for f in sources):
        raise RuntimeError("Inputs changed during evaluation")
    summary = dict(proof_class="simulation", hardware_authority=False, physical_trials=0,
                   design_sha256=sha(frozen), episodes_sha256=sha(episodes), cases=cases)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inspection", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.inspection, args.destination)
