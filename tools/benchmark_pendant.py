"""Offline fixed-case comparison. Never constructs a hardware gateway.

Freeze: 24 x 8 mm XY per seed, <=1 mm endpoint; preserve Home 24/24,
<=6 deg peak local joint travel, >=7 mm tangent, immediate upward escape,
zero invalid admissions or wrist jumps, 14 deg/s body limit, <50 ms p95 IK.
Report disadvantaged starts even when deliberately blocked.
"""
import hashlib
import inspect
import sys
import json
from pathlib import Path
import time

import numpy as np

from sim2claw.pendant_executor import PendantPhysicalExecutor
from sim2claw.pendant_studio import PendantKinematicsService, _sim_rad_to_physical_units
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.robot_bench import Waypoint, compile_trajectory
from sim2claw.sync_route import FOLDED_HOUSING_CONTACT_POSE

EVIDENCE = Path("/Users/kelly/Developer/world-forge/outputs/raw_intake/physical_so101_bench/demo_live_ab_20261210T193401Z/metadata.json")
EDGE = [-0.223276, 0.565466, -0.5011, 0.716233, 1.964844, 0.45]


def main():
    s = PendantKinematicsService()
    e = PendantPhysicalExecutor(Path.cwd())
    # Freeze the original six-decimal Home input even with full-precision FK.
    home = np.round(s.bootstrap()["home"]["joints_rad"], 6)
    recorded = json.loads(EVIDENCE.read_text())["startup"]["follower_start_degrees"]
    grip = s.joint_ranges[-1]
    measured = physical_values_to_sim(np.array(recorded), grip)
    new = hasattr(s, "project_drag")
    report = {"historical_input_sha": hashlib.sha256(EVIDENCE.read_bytes()).hexdigest()}
    seeds = [("home", home), ("recorded", measured),
             ("folded", physical_values_to_sim(np.array(FOLDED_HOUSING_CONTACT_POSE), grip))]
    for name, q in seeds:
        if new and not name.endswith("_ready") and s.posture(q)["limited"]:
            plan = s.ready_plan(q)
            report[name+"_transition"] = {k:plan[k] for k in
                ["fraction", "ready_pose", "posture", "target_posture", "duration_s","ok"]}
            seeds.append((name+"_ready",np.array(plan["target"]["joints_rad"])))
        start = np.array(s.forward_kinematics(q)["tcp_xyz_m"])
        rows = []
        for a in np.arange(24) * np.pi / 12:
            d = np.array([np.cos(a), np.sin(a), 0]) * .008
            t = time.perf_counter()
            solve = s.project_drag if new else s.solve_ik
            r = solve(current_joints_rad=q, target_tcp_xyz_m=start+d, approach_mode="preserve")
            ms = (time.perf_counter() - t) * 1000
            actual = np.array(r["tcp_xyz_m"]) - start
            angle = np.rad2deg(np.arccos(np.clip(actual @ d / max(1e-14, np.linalg.norm(actual)*.008), -1, 1)))
            rows.append([np.linalg.norm(actual-d)*1000, np.max(np.abs(np.rad2deg(q-r["joints_rad"]))),
                         np.linalg.norm(actual)*1000, angle, ms, not r["sync_route_ok"]])
        err, travel, step, angle, lat, invalid = np.array(rows).T
        report[name] = dict(hits=int(sum(err<=1)), mean_error_mm=err.mean(), max_deg=travel.max(),
                            x_deg=travel[0], mean_step_mm=step.mean(), mean_angle_deg=angle[step>.01].mean() if any(step>.01) else None,
                            p95_ms=np.percentile(lat,95), unsafe=int(sum(invalid)), stopped=int(sum(step<.01)))
    result = s.solve_ik(current_joints_rad=home, delta_xyz_m=[0,0,.22], approach_mode="preserve")
    args = {"requested_tcp_xyz_m": result["requested_tcp_xyz_m"]} if "requested_tcp_xyz_m" in inspect.signature(s.plan_trajectory).parameters else {}
    p = s.plan_trajectory(start_joints_rad=home, target_joints_rad=result["joints_rad"], **args)
    report["up"] = [result["ik_residual_mm"], p["ik_residual_mm"], p["ok"]]
    p = s.plan_trajectory(start_joints_rad=measured, target_joints_rad=home)
    traj = compile_trajectory(recorded, [Waypoint("home", _sim_rad_to_physical_units(home, grip), hold_s=.35, max_speed_deg_s=14)])
    q = traj["q_des"][:,:5]
    report["wrist"] = [p["ok"], q[:,4].min(), np.abs(np.diff(q[:,4])).max(), traj["duration_s"]]
    report["peaks"] = [np.max(np.abs(np.diff(q,n=k,axis=0))) * traj["control_hz"]**k for k in (1,2,3)]
    pos = np.array(s.forward_kinematics(EDGE)["tcp_xyz_m"])
    for d in [[8,0,0],[8,0,-4],[0,0,-8],[0,0,8]]:
        c, xyz, _, _ = e._constrain_drag_target(s, np.array(EDGE), {"target_tcp_xyz_m":pos+np.array(d)/1000}, None, None)
        if c is not None:
            s.check_drag_transition(np.array(EDGE),c)
        report[str(d)] = (xyz-pos*1000).round(3).tolist()
    print(json.dumps(report, indent=2, allow_nan=False))
    if "--check" in sys.argv:
        assert report["historical_input_sha"] == "02073503ac97d67ff87f39045b489562496ed11a8b49fac24ee76723d975e984"
        assert report["home"]["hits"] == 24
        for name, _ in seeds:
            row = report[name]
            assert not row["unsafe"] and row["max_deg"] <= 6 and row["p95_ms"] < 50, (name, row)
        assert report["[8, 0, -4]"][0] >= 7 and report["[0, 0, 8]"][2] > 0
        assert not report["up"][2] and abs(report["up"][1]-report["up"][0]) <= .01
        assert not report["wrist"][0] and report["wrist"][2] <= .701 and report["peaks"][0] <= 14


if __name__ == "__main__":
    main()
