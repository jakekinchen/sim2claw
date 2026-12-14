"""Compare saved startup banks and a fixed XYZ park cycle. No physical execution."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim2claw.autonomous_rehearsal import Scenario, prepare, rehearse
from sim2claw.digital_follower import normalize_raw, preview_power_transition
from sim2claw.pendant_studio import PendantKinematicsService
from sim2claw.release_evidence import MAX_GAP_S, RAW_TOLERANCE, alignment_issue
from sim2claw.robot_bench import DEFAULT_SYSID_V2_MODEL
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from sim2claw.teleop_recording import _calibration_paths
from tools.benchmark_autonomous import MODEL, sha
from tools.benchmark_park_cycle import handoff

XYZ_MM = [-47.619, 843.734, 1152.860]


def screen(sample, calibration):
    if sample.get("proof_class") != "physical_read_only" or any(
        type(sample.get(k)) is not int or sample[k] != 0
        for k in ("register_writes_sent", "motion_commands_sent")
    ):
        raise ValueError("Missing passive read-only evidence")
    result = preview_power_transition(sample, sample.get("profile_sha256"), calibration)
    return dict(raw=sample["raw"], retained_goal_raw=sample["retained_goal_raw"],
                alignment_issue=result["alignment"]["issue"], route_issue=result["route_issue"])


def replay_release(release, final, goals):
    """Transfer observed relative motion as a stress case, never as a prediction."""
    start = np.asarray(release["before"]["raw"])
    rows = release["after"]
    if release["errors"] != [] or release["all_off_sampled"] is not True or len(rows) < 40:
        raise ValueError("Incomplete observed release")
    times = [release["before"]["read_completed"], release["release_call_started"],
             release["release_call_completed"], *(row["read_completed"] for row in rows)]
    if (not all(type(t) in (int, float) and np.isfinite(t) for t in times)
            or min(np.diff(times)) < 0 or min(np.diff(times[3:])) <= 0
            or max(np.diff(times)) > MAX_GAP_S or times[3]-times[0] > MAX_GAP_S):
        raise ValueError("Incomplete release timing")
    if any(row["torque"] != [0]*6 or any(type(b) is not int for b in row["torque"]) for row in rows):
        raise ValueError("Active or unknown drive during release")
    positions = np.asarray([row["raw"] for row in rows])
    if (positions.shape != (len(rows), 6) or start.shape != (6,) or
            any(x.dtype.kind not in "iu" or x.min() < 0 or x.max() > 4095 for x in (positions, start))):
        raise ValueError("Invalid release readings")
    delta = positions.astype(int) - start.astype(int)
    peak = np.max(abs(delta), axis=0)
    end = (np.asarray(final) + delta[-1]).tolist()
    return dict(window_s=times[-1]-times[3], peak_counts=peak.tolist(),
                drift_over_limit=bool(max(peak) > RAW_TOLERANCE),
                post_raw=end, alignment_issue=alignment_issue(end, goals))


def run(inputs, releases, destination):
    calibration = _calibration_paths()["follower"]
    if sha(calibration) != RECALIBRATED_FOLLOWER_PROFILE or sha(DEFAULT_SYSID_V2_MODEL) != MODEL:
        raise ValueError("Unexpected model or calibration")
    files = [*inputs, *releases, calibration, DEFAULT_SYSID_V2_MODEL, Path(__file__),
             Path("tools/benchmark_park_cycle.py"), *[Path("src/sim2claw") / (s+".py") for s in (
                 "autonomous_rehearsal", "digital_follower", "sync_route", "release_evidence",
                 "robot_bench", "pendant_motion", "pendant_studio", "pendant_trajectory")]]
    digests = {str(p): sha(p) for p in files}
    destination.mkdir(parents=True, exist_ok=False)
    scenarios = [Scenario("nominal"), Scenario("stress", 10, 1.2),
                 Scenario("stress_grid", 10, 1.2, encoder_grid=True)]
    design = dict(inputs=digests, target_mm=XYZ_MM, scenarios=[vars(s) for s in scenarios],
                  proof_class="simulation", hardware_authority=False, releases=list(map(str, releases)),
                  settle_gain=.7, hold_s=2.15)
    (destination/"design.json").write_text(json.dumps(design, indent=2))
    payload = calibration.read_bytes()
    cal, model = json.loads(payload), json.loads(DEFAULT_SYSID_V2_MODEL.read_bytes())
    scale = np.array([4095/360]*5 + [(cal["gripper"]["range_max"]-cal["gripper"]["range_min"])/100])
    service = PendantKinematicsService()
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    traces = {}
    for path in releases:
        trace = json.loads(path.read_bytes())["trace"]
        if trace["startup"]["follower_calibration_sha256"] != RECALIBRATED_FOLLOWER_PROFILE:
            raise ValueError("Release calibration differs")
        traces[str(path)] = trace["release"]
    records = []
    simulated = {}
    for path in inputs:
        data = json.loads(path.read_bytes())
        sample = dict(data.get("before_passive") or data.get("before") or data)
        startup = data.get("registration") or data.get("startup") or data.get("trace", {}).get("startup") or {}
        profile = startup.get("follower_calibration_sha256") or data.get("profile_sha256")
        sample.setdefault("profile_sha256", profile)
        if profile != sample["profile_sha256"]:
            raise ValueError("Mixed profiles")
        record = dict(source=str(path), **screen(sample, calibration),
                      historical_reuse=startup.get("retained_goal_reused"), simulations=[])
        records.append(record)
        if record["alignment_issue"] or record["route_issue"]:
            continue
        key = (tuple(sample["raw"]), tuple(sample["retained_goal_raw"]))
        if key in simulated:
            record["duplicate_of"] = simulated[key]
            continue
        simulated[key] = str(path)
        park = normalize_raw(cal, sample["retained_goal_raw"])
        try:
            stage = prepare(service, park, [[0,0,0]], park_cycle=True, hold_s=design["hold_s"])
            offset = np.array(XYZ_MM) - stage["origin"]
            plan = prepare(service, park, [offset], park_cycle=True, hold_s=design["hold_s"])
            if not np.allclose(plan["goals"][1], XYZ_MM, rtol=0, atol=1e-6):
                raise ValueError("Requested point changed")
        except ValueError as e:
            record["planning_error"] = str(e)
            continue
        for case in scenarios:
            r = rehearse(service, plan, model, case, settle_gain=design["settle_gain"],
                         retained_start=sample, calibration_bytes=payload)
            record["simulations"].append(r)
            if not r["passed"]:
                continue
            h = r["pre_release"] = handoff(r["phases"][-1], park, scale)
            if h["peak_counts"] > RAW_TOLERANCE:
                r.update(passed=False, reason="Powered endpoint outside park tolerance")
                continue
            goals = np.array(sample["retained_goal_raw"]) + h["goal_minus_park"][-1]
            final = np.array(sample["retained_goal_raw"]) + h["measured_minus_park"][-1]
            stress = r["release_sensitivity"] = {}
            for name, release in traces.items():
                result = stress[name] = replay_release(release, final, goals.tolist())
                try:
                    route.check_power_transition(normalize_raw(cal, result["post_raw"]),
                                                 normalize_raw(cal, goals), lambda: None)
                    result["post_route_issue"] = None
                except ValueError as e:
                    result["post_route_issue"] = str(e)
    if any(sha(Path(f)) != digest for f, digest in digests.items()):
        raise ValueError("Input changed")
    cases = [case for record in records for case in record["simulations"]]
    out = dict(proof_class="simulation", hardware_authority=False, physical_trials=0,
               distinct_start_banks=len(simulated), powered_cases=len(cases),
               powered_passes=sum(case["passed"] for case in cases),
               release_dynamics_modeled=False, activation_modeled=False,
               design_sha256=sha(destination/"design.json"), records=records)
    (destination/"report.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    for row in records:
        print(row["source"], row["alignment_issue"], row["route_issue"], row.get("planning_error"),
              [(s["reason"], round(s.get("hold_peak_mm", 0), 3)) for s in row["simulations"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--release", action="append", required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.release, args.destination)
