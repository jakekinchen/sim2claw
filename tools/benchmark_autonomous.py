"""Simulate independent continuous routes using a saved passive inspection.

No hardware access. A matched initial goal is an explicit counterfactual.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sim2claw.autonomous_rehearsal import Scenario, prepare, rehearse, tcp_mm
from sim2claw.digital_follower import normalize_raw
from sim2claw.pendant_motion import STS3215ActuatorPlant
from sim2claw.pendant_studio import PendantKinematicsService
from sim2claw.release_evidence import RAW_TOLERANCE
from sim2claw.robot_bench import DEFAULT_SYSID_V2_MODEL
from sim2claw.scene import ROBOT_JOINTS
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SYNC_CLEARANCE_M, SyncRoute
from sim2claw.teleop_recording import _calibration_paths

MODEL = "08aec20fa57a73fa1220c9c344d9b88e948ee523cbab88b0821ebddf6295824f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline(samples):
    times = [t for t, _ in samples]
    if (len(times) < 4 or not all(math.isfinite(t) for t in times) or min(np.diff(times)) <= 0
            or times[-1]-times[0] < 3):
        raise ValueError("Need four distinct passive readings over at least three seconds")
    first = samples[0][1]
    for _, s in samples:
        if (s["proof_class"] != "physical_read_only" or s["torque"] != [0]*6
                or s["all_six_torque_off"] is not True or s["register_writes_sent"] != 0
                or s["motion_commands_sent"] != 0 or s["joints"] != list(ROBOT_JOINTS)
                or s["profile_sha256"] != RECALIBRATED_FOLLOWER_PROFILE or s["port"] != first["port"]
                or any(s[k] != first[k] or len(s[k]) != 6
                       or not all(type(x) is int and 0 <= x <= 4095 for x in s[k])
                       for k in ("raw", "retained_goal_raw"))):
            raise ValueError("Mixed, incomplete or moving passive baseline")
    return first


def diagnose(service, sample, calibration, model):
    measured, retained = (normalize_raw(calibration, sample[k]) for k in ("raw", "retained_goal_raw"))
    gap = np.subtract(sample["raw"], sample["retained_goal_raw"])
    strict = SyncRoute(service.follower_profile, allow_folded_rest_departure=False)
    issue = None
    try:
        strict.check_observation(measured)
    except ValueError as error:
        issue = str(error)
    margin = strict._housing_gap_m(strict.data) - strict.folded_gap_bias_m - SYNC_CLEARANCE_M
    tip = tcp_mm(service, measured)
    forecasts = {}
    for name, goal in (("observed_retained", retained), ("hypothetical_matched", measured)):
        plant = STS3215ActuatorPlant(measured, model_payload=model)
        pos = np.array([plant.step(goal,.05) for _ in range(20)])
        predictions = np.array([tcp_mm(service, p) for p in pos])
        forecasts[name] = dict(peak_tip_mm=float(max(np.linalg.norm(predictions-tip, axis=1))),
                               elbow_delta_deg=float(pos[-1,2]-measured[2]))
    return measured, dict(measured_minus_goal_counts=gap.tolist(), strict_clearance_issue=issue,
                          housing_margin_mm=1000*margin, initial_tip_mm=tip.tolist(),
                          mismatches=[j for j, v in zip(ROBOT_JOINTS, gap, strict=True)
                                      if abs(v) > RAW_TOLERANCE],
                          one_second_simulation=forecasts)


def run(path, folder, *, candidate=False):
    calibration = _calibration_paths()["follower"]
    if sha(calibration) != RECALIBRATED_FOLLOWER_PROFILE or sha(DEFAULT_SYSID_V2_MODEL) != MODEL:
        raise ValueError("Need reviewed calibration and fitted model")
    sample = baseline(json.loads(path.read_text())["samples"])
    model = json.loads(DEFAULT_SYSID_V2_MODEL.read_text())
    service = PendantKinematicsService()
    q, assessment = diagnose(service, sample, json.loads(calibration.read_text()), model)
    scenarios = [Scenario("nominal"), Scenario("stress", delay_ms=10, deadband_scale=1.2)]
    targets = {str(a): [8*math.cos(math.radians(a)), 8*math.sin(math.radians(a)), 0.]
               for a in range(0, 360, 15)}
    targets.update(lift=[0,0,8], fine=[2,0,0])
    extra = []
    if candidate:
        scenarios.append(Scenario("stress_encoder_grid", delay_ms=10, deadband_scale=1.2, encoder_grid=True))
        for a in np.arange(7.5, 360, 45):
            targets[str(a)] = [8*math.cos(math.radians(a)), 8*math.sin(math.radians(a)), 0.]
            extra.append(str(a))
    sources = [path, calibration, DEFAULT_SYSID_V2_MODEL, Path(__file__),
               *[Path("src/sim2claw") / (s+".py") for s in (
                   "autonomous_rehearsal","pendant_motion","pendant_studio","pendant_trajectory",
                   "sync_route","physical_sim_replay","robot_bench","current_workcell","release_evidence",
                   "digital_follower")]]
    design = dict(inputs={str(f):sha(f) for f in sources}, hardware_authority=False,
                  proof_class="simulation", start="hypothetical_matched_hold_at_passive_pose",
                  scenarios=[vars(s) for s in scenarios], offsets_mm=targets, inspection=assessment,
                  physical_trials=0, release_modeled=False, speed_percent=50,
                  extra_directions=extra, hold_s=2.15 if candidate else 1.5,
                  settle_gain=.7 if candidate else 0.)
    folder.mkdir(parents=True, exist_ok=False)
    frozen = folder/"design.json"
    frozen.write_text(json.dumps(design, indent=2, allow_nan=False))
    results = {}
    with (folder/"episodes.jsonl").open("x") as log:
        for label, offset in targets.items():
            try:
                plan = prepare(service, q, [offset, [0,0,0]], depart=True, hold_s=design["hold_s"])
            except ValueError as error:
                results[label] = [{"passed":False, "reason":str(error)} for _ in scenarios]
            else:
                results[label] = [rehearse(service, plan, model, s, settle_gain=design["settle_gain"])
                                  for s in scenarios]
            print(json.dumps(dict(target=label, cases=results[label]), allow_nan=False), file=log, flush=True)
    if any(sha(f) != design["inputs"][str(f)] for f in sources):
        raise RuntimeError("Inputs changed during evaluation")
    verdict = dict(hardware_authority=False, physical_trials=0, release_modeled=False,
                   design_sha256=sha(frozen), episodes_sha256=sha(folder/"episodes.jsonl"),
                   condition=design["start"], scenarios={})
    for i, scenario in enumerate(scenarios):
        failed = {k:v[i]["reason"] for k,v in results.items() if not v[i]["passed"]}
        verdict["scenarios"][scenario.label] = dict(
            passed=len(targets)-len(failed), total=len(targets), failures=failed,
            peak_passed_mm=max((p["peak_mm"] for v in results.values() if v[i]["passed"]
                                for p in v[i]["phases"]),default=None))
    verdict["passed_all_scenarios"] = [k for k,v in results.items() if all(r["passed"] for r in v)]
    (folder/"summary.json").write_text(json.dumps(verdict,indent=2,allow_nan=False))
    print(json.dumps(verdict["scenarios"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inspection", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    run(args.inspection, args.folder, candidate=args.candidate)
