"""Offline only. Compare browser-selected XYZ, motion execution and earlier bench holds."""

import argparse
import contextlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_motion_prediction import MODEL_SHA, PendantReplay, check, digest, tcp_mm, units
from sim2claw import pendant_trajectory

LIMIT_MM = 3.0
STEPS = 6  # six 20 Hz samples spanning the final 250 ms


def measure(positions, target):
    positions = np.asarray(positions, dtype=float)
    target = np.asarray(target, dtype=float)
    if (positions.shape != (STEPS, 3) or target.shape != (3,)
            or not np.isfinite(positions).all() or not np.isfinite(target).all()):
        raise ValueError("Need six complete millimeter observations and a finite XYZ")
    errors = np.linalg.norm(positions - target, axis=1)
    return dict(final_mm=float(errors[-1]), peak_mm=float(max(errors)),
                within_limit=bool(max(errors) <= LIMIT_MM), end_xyz_mm=positions[-1].tolist())


def validate(row):
    plan = row["plan"]
    goal = np.array(row["target"])
    if not (goal.shape == (3,) and np.isfinite(goal).all()
            and plan["execution_authorized"] is False
            and row["request"]["speed_percent"] == 50
            and row["request"]["use_feedforward"] is False
            and row["request"]["start_joints_rad"] == plan["start_joints_rad"]
            and plan["requested_tcp_xyz_m"] == row["request"]["target_tcp_xyz_m"]
            and np.allclose(goal, np.array(plan["requested_tcp_xyz_m"]) * 1000, atol=1e-6, rtol=0)):
        raise ValueError("Original XYZ or browser settings changed")
    if row["name"] == "outside":
        if plan["ok"] or not row["disabled"] or row["start"] != row["end"]:
            raise ValueError("Unreachable control was not rejected")
        return
    if (not plan["ok"] or not plan["trajectory_validated"] or row["disabled"]
            or not math.dist(goal, row["end"]) <= LIMIT_MM):
        raise ValueError("Incomplete or inaccurate browser preview")


def execute(row, ff, folder, *, stress=False):
    from tools import probe_pendant_tracking as probe
    plan = row["plan"]
    svc = probe.svc
    requested = plan["requested_tcp_xyz_m"]
    target = plan["target"]["joints_rad"]
    start = np.array(plan["start_joints_rad"])
    replay = svc.plan_trajectory(start_joints_rad=start, target_joints_rad=target,
                                 requested_tcp_xyz_m=requested, speed_percent=50, use_feedforward=ff)
    if (not replay["ok"] or replay["plan_sha256"] != plan["plan_sha256"]
            or (not ff and replay["motion_sha256"] != plan["motion_sha256"])):
        raise ValueError("Preview no longer matches executor")
    # Only a synthetic follower. Readiness and heartbeats belong to this test double.
    gw = probe.FakeServos(probe._sim_rad_to_physical_units(start, probe.grip))
    if stress:
        gw.plant.delay_s += .010
        gw.plant.deadband *= 1.2
    clock = 0.0
    seq = 2

    def sleep(dt):
        nonlocal clock, seq
        clock += dt
        seq += 1
        ex.heartbeat(ex.session_id, probe.owner, seq, ex.snapshot()["ready_token"])

    ex = probe.PendantPhysicalExecutor(
        folder, gateway_factory=lambda: gw, kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext, clock=lambda: clock, sleep=sleep,
    )
    ex.start_move(dict(gesture_id=probe.owner, workcell_clear_confirmed=True, supply_cutoff_ready=True,
                       preview_start_joints_rad=start.tolist(), target_joints_rad=target,
                       requested_tcp_xyz_m=requested, speed_percent=50, use_feedforward=ff,
                       plan_sha256=plan["plan_sha256"], motion_sha256=replay["motion_sha256"]))
    try:
        ex.heartbeat(ex.session_id, probe.owner, 1)
        end = time.monotonic() + 4
        while ex.is_active() and not ex.snapshot()["ready_token"] and time.monotonic() < end:
            time.sleep(.001)
        if ex.is_active() and ex.snapshot()["ready_token"]:
            ex.heartbeat(ex.session_id, probe.owner, 2, ex.snapshot()["ready_token"])
        ex.thread.join(5)
        if ex.is_active():
            raise RuntimeError("Simulated executor timeout")
    finally:
        if ex.is_active():
            ex.shutdown()
    final = ex.snapshot()
    receipt = json.loads((folder / final["receipt_path"]).read_text())
    trace = receipt["trace"]
    if (receipt["proof_class"] != "fake_gateway_move" or receipt["feedforward_active"] != ff
            or receipt["executed_motion_sha256"] != replay["motion_sha256"]
            or receipt["release_verified"] is not True or not trace):
        raise ValueError("Incomplete simulated execution evidence")
    result = dict(state=final["state"], reason=final["stop_reason"], error=final["error"],
                  hold_s=pendant_trajectory.SETTLE_HOLD_S, stress=stress, feedforward=ff,
                  motion_sha256=replay["motion_sha256"], samples=len(trace), passed=False,
                  trace=trace)
    if len(trace) == receipt["total_steps"] and len(trace) >= STEPS:
        tail = trace[-STEPS:]
        if not np.allclose(np.diff([s["t"] for s in tail]), .05):
            raise ValueError("Missing hold samples")
        if not np.allclose(units(tail, "desired"), units(tail, "desired")[-1]):
            raise ValueError("Expected a stationary terminal goal")
        xyz = tcp_mm(svc, units(tail, "actual"))
        result.update(measure(xyz, row["target"]))
        result["passed"] = final["state"] == "completed" and result["within_limit"]
    return result


def historical():
    """Score prior joint-specified holds in the current gripper frame, separately."""
    from tools import probe_pendant_tracking as probe

    model = PendantReplay(json.loads(probe.DEFAULT_SYSID_V2_MODEL.read_text()))
    evidence = []
    for ts in ("191203", "192425", "193401"):
        folder = probe.recording.parent.parent / f"demo_live_ab_20261210T{ts}Z"
        path = folder / "telemetry.jsonl"
        meta = folder / "metadata.json"
        if json.loads(meta.read_text())["status"] != "completed":
            raise ValueError("Incomplete historical demo")
        rows = list(map(json.loads, path.read_text().splitlines()))
        measured = units(rows, "measured_deg")
        xyz = tcp_mm(probe.svc, measured)
        # Nominal clocks only in these older logs. Seed the whole trace once.
        t = np.array([r["t_s"] for r in rows])
        if len(rows) != 806 or not np.allclose(np.diff(t), .05):
            raise ValueError("Historical command cadence changed")
        predicted = tcp_mm(probe.svc, model.rollout(
            t, t - .003, units(rows, "command_deg"), measured[0]))
        planned = tcp_mm(probe.svc, units(rows, "desired_deg"))
        for end in (196, 272, 344):
            item = dict(recording=folder.name, sha256=digest(path), target_mm=planned[end-1].tolist())
            for phase, stop in (("baseline", end), ("sysid_v2", end+276)):
                window = slice(stop-STEPS, stop)
                if (not all(r["phase"] == phase and r["step"] == i
                            for i, r in enumerate(rows[window], stop-STEPS+1))
                        or not np.allclose(np.diff([r["t_s"] for r in rows[window]]), .05)
                        or not np.allclose(planned[window], planned[end-1], atol=1e-6, rtol=0)):
                    raise ValueError("Unmatched historical windows")
                score = measure(xyz[window], planned[end-1])
                score["simulated"] = measure(predicted[window], planned[end-1])
                score["sim_to_encoder_peak_mm"] = float(max(
                    np.linalg.norm(predicted[window]-xyz[window], axis=1)))
                score["last_step"] = stop
                score["logged_peak_mm"] = max(r["ee_err_mm"] for r in rows[window])
                item[phase] = score
            evidence.append(item)
    return evidence


def compare(row, folder):
    plan = row["plan"]
    score = dict(target_mm=row["target"], admitted=plan["ok"], ik_mm=plan["ik_residual_mm"])
    if not plan["ok"]:
        score["reason"] = plan["reason"]
        return score
    for ff in (False, True):
        score["feedforward" if ff else "default"] = execute(row, ff, folder)
    # Isolated sensitivity experiment in this offline process. Recompile,
    # revalidate and bind a separate trajectory for the different duration.
    with patch.object(pendant_trajectory, "SETTLE_HOLD_S", 1.5):
        score["extended_ff"] = execute(row, True, folder)
        score["extended_stress_ff"] = execute(row, True, folder, stress=True)
    return score


def benchmark(path):
    from tools import probe_pendant_tracking as probe

    check(probe.DEFAULT_SYSID_V2_MODEL, MODEL_SHA)
    preview = json.loads(path.read_text())
    rows = preview["rows"]
    if (preview.get("read_only") is not True or preview["proof_class"] != "simulation_browser_preview"
            or [r["name"] for r in rows] != ["x", "diagonal", "lift", "fine", "outside"]):
        raise ValueError("Expected the complete browser test")
    files = [path, Path(__file__), Path("tools/check_point_target.js"), Path("tools/audit_motion_prediction.py"),
             Path("src/sim2claw/studio_web/pendant.js"), Path("src/sim2claw/release_evidence.py"),
             Path("tests/release_fixture.py")]
    report = dict(proof_class="offline_point_benchmark", hardware_authority=False,
                  prospective_physical_pairs=0, limit_mm=LIMIT_MM, hold_samples=STEPS,
                  inputs={**probe.hashes(), **{str(p): digest(p) for p in files}}, points={})
    seed = json.loads(probe.recording.read_text())["startup"]["follower_start_degrees"]
    ready = probe.svc.ready_plan(probe.physical_values_to_sim(seed, probe.grip))
    if not ready["ok"]:
        raise ValueError("Recorded Ready plan unavailable")
    telemetry = probe.recording.with_name("telemetry.jsonl")
    report["inputs"][str(telemetry)] = digest(telemetry)
    middle = json.loads(telemetry.read_text().splitlines()[547])
    if middle["step"] != 548 or middle["phase"] != "sysid_v2":
        raise ValueError("Missing recorded center hold")
    starts = {"home": np.array(rows[0]["plan"]["start_joints_rad"]),
              "recorded_ready": np.array(ready["target"]["joints_rad"]),
              "recorded_center": probe.physical_values_to_sim(middle["measured_deg"], probe.grip)}
    report["coverage"] = probe.coverage(starts)
    report["other_simulated_starts"] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            validate(row)
            score = report["points"][row["name"]] = compare(row, Path(tmp))
            if score["admitted"]:
                score["preview_mm"] = math.dist(row["target"], row["end"])
        for key in ("recorded_ready", "recorded_center"):
            q = starts[key]
            start_mm = 1000 * np.asarray(probe.svc.forward_kinematics(q)["tcp_xyz_m"])
            group = report["other_simulated_starts"][key] = {}
            for row in rows[:-1]:
                target = start_mm + (np.asarray(row["target"]) - preview["home"])
                plan = probe.svc.plan_trajectory(
                    start_joints_rad=q, target_tcp_xyz_m=target/1000, speed_percent=50,
                    wrist_roll_rad=q[4], gripper_rad=q[5], approach_mode="preserve")
                group[row["name"]] = compare(dict(target=target.tolist(), plan=plan), Path(tmp))
    report["historical_clock"] = "Nominal 20 Hz, assumed 3 ms from command to observation"
    report["historical_encoder_holds"] = historical()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preview", type=Path)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.preview), indent=2, allow_nan=False))
