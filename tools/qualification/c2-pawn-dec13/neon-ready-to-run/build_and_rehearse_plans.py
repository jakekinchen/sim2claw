"""Build, offline-preview, and simulate the full 3-run qualification chain (serial-blocked).

Proof class: simulation / simulated_gateway only. Zero physical hardware access.
Creates verified JSON plans for:
  - Run 1a: supervised --sync-stale-goals recovery + empty-jaw 4% park_3030 + park_goal_align_hold
  - Run 1b: strict default (sync_stale_goals=False) back-to-back warm restart verification
  - Run 2:  strict default 10-point 3-camera hand-eye calibration sweep -> park_rest (4% jaw)
"""

from __future__ import annotations

from contextlib import nullcontext
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import serial


def _forbid_serial(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("Physical serial.Serial.open is forbidden in offline builder.")


serial.Serial.open = _forbid_serial

ROOT = Path("/Users/kelly/Developer/sim2claw")
OUT_DIR = Path(__file__).resolve().parent
ASTRA_PREFLIGHT = ROOT / "runs/qualification/c2-pawn-dec13/neon-astra-buWJQcu3/preflight.json"
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import pytest

from test_robot_bench import SAMPLE_CAL, _FakeBus, _FakeFollower

from sim2claw import bench_closed_loop as closed
from sim2claw import robot_bench as bench
from sim2claw.bench_closed_loop import build_calibration_sweep_waypoints
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, ROBOT_JOINTS, SO101PhysicalGateway
from sim2claw.robot_bench import (
    RobotKinematics,
    Waypoint,
    execute_plan,
    load_calibration,
    load_waypoint_plan,
    preview_plan,
    raw_to_units,
    units_to_raw,
)
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE


class _StickSlipSimBus(_FakeBus):
    """Realistic PD stick-slip bus matching Dec 13 stage1/stage2 telemetry."""

    def __init__(self, start_raw: list[int], initial_goals_raw: list[int]) -> None:
        super().__init__(start_raw, initial_goals_raw=initial_goals_raw)
        self.breakaway = {"shoulder_pan": 2, "shoulder_lift": 2, "elbow_flex": 2, "wrist_flex": 6, "wrist_roll": 7, "gripper": 8}
        self.arrest = {"shoulder_pan": 1, "shoulder_lift": 1, "elbow_flex": 1, "wrist_flex": 4, "wrist_roll": 5, "gripper": 5}
        self.moving = {j: 0 for j in ROBOT_JOINTS}
        self.write_log: list[str] = []

    def reset_log(self) -> None:
        self.write_log.clear()

    def sync_write(self, register: str, values: Any, normalize: bool = True, num_retry: int = 0) -> None:
        self.transaction()
        if register == "Torque_Enable":
            val = int(values) if not isinstance(values, dict) else None
            self.write_log.append(f"write Torque_Enable={val}")
            for j in ROBOT_JOINTS:
                self.torque[j] = int(values[j] if isinstance(values, dict) else values)
                if self.torque[j] == 0:
                    self.moving[j] = 0
            return
        if register == "Lock":
            self.write_log.append("write Lock")
            for j in ROBOT_JOINTS:
                self.lock[j] = int(values[j] if isinstance(values, dict) else values)
            return
        if register == "Goal_Position":
            self.write_log.append("goal")
            if all(v == 0 for v in self.torque.values()):
                for j in ROBOT_JOINTS:
                    self.torque[j] = 1
            for j, val in values.items():
                raw_val = (
                    self._unnormalize({SAMPLE_CAL[j]["id"]: float(val)})[SAMPLE_CAL[j]["id"]]
                    if normalize
                    else int(val)
                )
                self.goals[j] = raw_val
                if self.torque[j] != 1:
                    continue
                brk, arr = self.breakaway[j], self.arrest[j]
                err = raw_val - self.raw[j]
                mv = self.moving[j]
                if mv == 0:
                    if err >= brk:
                        mv = 1
                    elif err <= -brk:
                        mv = -1
                else:
                    if mv == 1 and err <= arr:
                        mv = 0
                    elif mv == -1 and err >= -arr:
                        mv = 0
                    elif mv == 1 and err <= -brk:
                        mv = -1
                    elif mv == -1 and err >= brk:
                        mv = 1
                self.moving[j] = mv
                if mv == 1:
                    self.raw[j] = max(self.raw[j], raw_val - arr)
                elif mv == -1:
                    self.raw[j] = min(self.raw[j], raw_val + arr)


def main() -> None:
    preflight = json.loads(ASTRA_PREFLIGHT.read_text(encoding="utf-8"))
    pose_2245 = list(preflight["passive_1"]["raw"])
    goals_2245 = list(preflight["passive_1"]["retained_goal_raw"])
    cal = load_calibration()
    kin = RobotKinematics(PROFILE, calibration=cal)
    q_start_2245 = raw_to_units(cal, pose_2245).tolist()

    # Park pose: same proven 3029/3030 arm rest (+3.03 mm modeled margin, 14/14 zero-release travel)
    # with empty jaws at 4.0% (~2082 raw) to stay clear of any closed-jaw foam contact!
    q_park_4pct = [round(float(x), 3) for x in q_start_2245[:5]] + [4.0]
    raw_park_4pct = units_to_raw(cal, q_park_4pct)

    # --- Plan 1a: Supervised recovery + empty-jaw sweep + park_3030 (4.0% jaw) ---
    plan_1a = {
        "description": "Run 1a: supervised --sync-stale-goals recovery from 2051/2043, bounded unfold/hover, and aligned 4% empty-jaw park_3030.",
        "recommended_cli": "uv run --locked python -m sim2claw.robot_bench run-plan --plan runs/qualification/c2-pawn-dec13/neon-ready-to-run/run1a_recover_and_park.json --out runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_run1a --no-sysid-v2 --sync-stale-goals",
        "body_excursion_limit_deg": 180.0,
        "waypoints": [
            {
                "label": "unfold_clear",
                "target_deg": [-0.4, -84.0, 65.0, -96.0, -73.0, 6.0],
                "duration_s": 2.4,
                "hold_s": 0.2,
                "max_speed_deg_s": 20.0,
                "max_gripper_speed_pct_s": 25.0,
            },
            {
                "label": "ready_open",
                "target_deg": [0.0, -48.0, 40.0, -35.0, -45.0, 22.0],
                "duration_s": 3.0,
                "hold_s": 0.5,
                "max_speed_deg_s": 22.0,
                "max_gripper_speed_pct_s": 25.0,
            },
            {
                "label": "approach_park",
                "target_deg": [q_park_4pct[0], -84.0, 65.0, q_park_4pct[3], q_park_4pct[4], 6.0],
                "duration_s": 3.0,
                "hold_s": 0.2,
                "max_speed_deg_s": 22.0,
                "max_gripper_speed_pct_s": 25.0,
            },
            {
                "label": "park_3030",
                "target_deg": q_park_4pct,
                "duration_s": 2.4,
                "hold_s": 0.6,
                "max_speed_deg_s": 20.0,
                "max_gripper_speed_pct_s": 25.0,
            },
        ],
    }

    # --- Plan 1b: Immediate back-to-back strict default warm restart (NO --sync-stale-goals!) ---
    plan_1b = {
        "description": "Run 1b: immediate back-to-back warm restart verification under strict default sync_stale_goals=False (zero pre-enable goal writes).",
        "recommended_cli": "uv run --locked python -m sim2claw.robot_bench run-plan --plan runs/qualification/c2-pawn-dec13/neon-ready-to-run/run1b_warm_restart.json --out runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_run1b --no-sysid-v2",
        "body_excursion_limit_deg": 180.0,
        "waypoints": [
            {
                "label": "unfold_clear",
                "target_deg": [-0.4, -84.0, 65.0, -96.0, -73.0, 6.0],
                "duration_s": 2.2,
                "hold_s": 0.2,
                "max_speed_deg_s": 20.0,
                "max_gripper_speed_pct_s": 25.0,
            },
            {
                "label": "ready_check",
                "target_deg": [-8.0, -52.0, 44.0, -30.0, -40.0, 18.0],
                "duration_s": 2.8,
                "hold_s": 0.4,
                "max_speed_deg_s": 22.0,
                "max_gripper_speed_pct_s": 25.0,
            },
            {
                "label": "approach_park",
                "target_deg": [q_park_4pct[0], -84.0, 65.0, q_park_4pct[3], q_park_4pct[4], 6.0],
                "duration_s": 2.8,
                "hold_s": 0.2,
                "max_speed_deg_s": 22.0,
                "max_gripper_speed_pct_s": 25.0,
            },
            {
                "label": "park_3030",
                "target_deg": q_park_4pct,
                "duration_s": 2.2,
                "hold_s": 0.6,
                "max_speed_deg_s": 20.0,
                "max_gripper_speed_pct_s": 25.0,
            },
        ],
    }

    # --- Plan 2: 10-point 3-camera hand-eye calibration sweep (strict default, ends in aligned park_rest @ 4% jaw!) ---
    cal_wps, cal_meta = build_calibration_sweep_waypoints(kin, q_park_4pct)
    # Keep final park_rest at 4.0% empty jaw (consistent with Run 1a/1b) while keeping cal points at 2.0% closed pink tip!
    cal_wps[-1] = Waypoint(label="park_rest", target_deg=q_park_4pct, max_speed_deg_s=22.0, hold_s=0.60)
    plan_2 = {
        "description": "Run 2: 10-point open-air 3D hand-eye calibration sweep (all targets Z >= 862 mm) -> aligned park_rest @ 4% jaw, under strict default sync_stale_goals=False.",
        "recommended_cli": "uv run --locked python -m sim2claw.robot_bench run-plan --plan runs/qualification/c2-pawn-dec13/neon-ready-to-run/run2_camera_cal_sweep.json --out runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_run2_cal --no-sysid-v2",
        "body_excursion_limit_deg": 180.0,
        "calibration_points": cal_meta,
        "waypoints": [
            {
                "label": wp.label,
                "target_deg": [round(float(x), 4) for x in wp.target_deg],
                "duration_s": wp.duration_s,
                "hold_s": wp.hold_s,
                "max_speed_deg_s": wp.max_speed_deg_s,
                "max_gripper_speed_pct_s": wp.max_gripper_speed_pct_s,
                "grip_contact_latch": wp.grip_contact_latch,
            }
            for wp in cal_wps
        ],
    }

    paths = {
        "run1a": OUT_DIR / "run1a_recover_and_park.json",
        "run1b": OUT_DIR / "run1b_warm_restart.json",
        "run2": OUT_DIR / "run2_camera_cal_sweep.json",
    }
    paths["run1a"].write_text(json.dumps(plan_1a, indent=2), encoding="utf-8")
    paths["run1b"].write_text(json.dumps(plan_1b, indent=2), encoding="utf-8")
    paths["run2"].write_text(json.dumps(plan_2, indent=2), encoding="utf-8")

    # 1. Offline SyncRoute + FK preview of ALL THREE plans
    previews: dict[str, Any] = {}
    for key, start_q in (("run1a", q_start_2245), ("run1b", q_park_4pct), ("run2", q_park_4pct)):
        wps, _opts = load_waypoint_plan(paths[key])
        prev = preview_plan(start_q, wps, follower_profile=PROFILE, calibration=cal)
        assert prev["ok"], f"{key} offline preview FAILED: {prev['violations']}"
        previews[key] = {
            "ok": prev["ok"],
            "samples": prev["samples"],
            "duration_s": round(prev["duration_s"], 2),
            "min_table_clearance_mm": round(prev["min_table_clearance_mm"], 2),
            "min_housing_gap_mm": round(prev["min_housing_gap_mm"], 2),
            "max_excursion_deg": prev["max_excursion_deg"],
        }
        print(f"PREVIEW PASS {key}: {previews[key]}")

    # 2. Full end-to-end simulated-gateway rehearsal: Run 1a (--sync-stale-goals) -> Run 1b (strict) -> Run 2 (strict)
    rehearsal: dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as td:
        bus = _StickSlipSimBus(pose_2245, goals_2245)
        now_s = [5000.0]

        def _clock() -> float:
            return now_s[0]

        def _sleep(dt: float) -> None:
            now_s[0] += max(0.0, dt)

        bus.transaction = lambda: _sleep(0.002)
        mp.setattr(fcntl, "ioctl", lambda *a, **k: 0)
        mp.setattr(bench, "_ensure_camera_helper_env", lambda: None)

        def _gw_factory() -> SO101PhysicalGateway:
            return SO101PhysicalGateway(
                GatewayIdentity("digital", "memory://rehearsal", "digital", PROFILE),
                device_factory=lambda _id: (DigitalLeader(), _FakeFollower(bus)),
                configure_devices=False,
                require_initial_follower_torque_off=True,
                exclusive_bus=True,
                verify_arm_goal_readback=True,
                clock=_clock,
                sleep=_sleep,
            )

        def _passive(_port: str) -> dict[str, Any]:
            return {
                "proof_class": "physical_read_only",
                "raw": [bus.raw[j] for j in ROBOT_JOINTS],
                "retained_goal_raw": [bus.goals[j] for j in ROBOT_JOINTS],
                "torque": [bus.torque[j] for j in ROBOT_JOINTS],
                "all_six_torque_off": all(bus.torque[j] == 0 for j in ROBOT_JOINTS),
            }

        for key, sync_flag in (("run1a", True), ("run1b", False), ("run2", False)):
            bus.reset_log()
            wps, _opts = load_waypoint_plan(paths[key])
            rec = execute_plan(
                wps,
                out_dir=Path(td) / key,
                use_sysid_v2=False,
                record_cameras=False,
                sync_stale_goals=sync_flag,
                align_terminal_hold=True,
                gateway_factory=_gw_factory,
                endpoint_fn=lambda: ("memory://rehearsal", PROFILE),
                passive_fn=_passive,
                capture_factory=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("No camera")),
                exclusive_ctx=nullcontext,
                calibration=cal,
            )
            assert rec["passed"], f"Rehearsal {key} FAILED: {rec['errors']}"
            assert rec["release_issue"] is None
            assert rec["after_passive"]["all_six_torque_off"] is True
            assert rec["after_passive"]["raw"] == rec["after_passive"]["retained_goal_raw"]
            if sync_flag:
                assert rec["registration"]["goal_synchronized_to_measured"] is True
                pre_enable_goals = 1
            else:
                assert rec["registration"]["retained_goal_reused"] is True
                first_en = bus.write_log.index("write Torque_Enable=1")
                pre_enable_goals = bus.write_log[:first_en].count("goal")
                assert pre_enable_goals == 0

            rehearsal[key] = {
                "passed": rec["passed"],
                "startup_policy": rec["startup_policy"]["policy"],
                "retained_goal_reused": rec["registration"]["retained_goal_reused"],
                "goal_synchronized_to_measured": rec["registration"]["goal_synchronized_to_measured"],
                "pre_enable_goal_writes": pre_enable_goals,
                "park_align_attempted": rec["park_goal_alignment"]["attempted"],
                "park_align_before_counts": rec["park_goal_alignment"]["residual_counts_before"],
                "park_align_after_counts": rec["park_goal_alignment"]["residual_counts_after"],
                "after_raw": rec["after_passive"]["raw"],
                "after_retained_goal_raw": rec["after_passive"]["retained_goal_raw"],
            }
            print(f"REHEARSAL PASS {key}: {rehearsal[key]}")

    summary = {
        "proof_class": "offline_preview_and_simulated_gateway_rehearsal",
        "hardware_authority": False,
        "serial_open_blocked": True,
        "start_pose_2245": pose_2245,
        "start_goals_2245": goals_2245,
        "target_park_4pct_deg": q_park_4pct,
        "target_park_4pct_raw": raw_park_4pct,
        "previews": previews,
        "rehearsal_chain": rehearsal,
        "plan_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
    }
    (OUT_DIR / "rehearsal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", OUT_DIR / "rehearsal_summary.json")


if __name__ == "__main__":
    main()
