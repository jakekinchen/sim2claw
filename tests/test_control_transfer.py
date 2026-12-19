"""Offline tests for calibrated board-frame chess transfers, recalibration, retargeting, and cameras."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from sim2claw.control import cameras
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.board_calibration import (
    BOARD_CALIBRATION_SCHEMA,
    MAX_HISTORY_ENTRIES,
    BoardCalibration,
    audit_calibration_consistency,
    baseline_board_calibration,
    load_board_calibration,
    save_board_calibration,
)
from sim2claw.control.chess_transfer import (
    IK_GRASP_Z_M,
    IK_LIFT_CARRY_Z_M,
    IK_PLACE_Z_M,
    IK_PRE_GRASP_Z_M,
    IK_RETREAT_Z_M,
    PRECISION_TRIM_PHASES,
    TRIAL06_C1_C2_KEYFRAMES,
    VALID_SQUARES,
    gripper_pitch_tilt_deg,
    jaw_alignment_error_deg,
    jaw_tip_clearances_mm,
    plan_transfer,
    retarget_joint_skill,
    run_transfer,
    solve_square_ik,
    square_ik_error_mm,
)
from sim2claw.control.poses import JOINTS, REST_RAW, joint_limits, load_calibration, pose_raw_to_user

EXPECTED_CALIBRATED_PHASES = [
    "elbow_clearance_lift",
    "unfold",
    "pre_grasp_open",
    "descend_to_grasp",
    "grasp_close",
    "lift",
    "carry",
    "lower_to_place",
    "release_open",
    "retreat",
    "unfold_return",
    "park_rest",
]


def _assert_within_limits(pose: dict[str, float], limits: dict[str, dict[str, float | str]]) -> None:
    for j in JOINTS:
        assert j in pose
        lo = float(limits[j]["min"])
        hi = float(limits[j]["max"])
        assert lo - 1e-3 <= pose[j] <= hi + 1e-3, f"{j}={pose[j]} outside [{lo}, {hi}]"


def test_calibrated_c1_to_c2_and_c2_to_c1_precision_and_geometry() -> None:
    cal = load_calibration()
    limits = joint_limits(cal)
    bcal = baseline_board_calibration()
    rest_pose = pose_raw_to_user(REST_RAW, cal)

    # Confirm legacy Trial 06 C1 grasp was >12 mm off-center, while calibrated IK is <1.0 mm, vertical, and row-aligned.
    t06 = {name: pose for name, pose, _ in TRIAL06_C1_C2_KEYFRAMES}
    assert square_ik_error_mm("C1", t06["grasp_close"], z_offset_m=IK_GRASP_Z_M, board_cal=bcal) > 12.0

    for src, dst in (("C1", "C2"), ("C2", "C1")):
        plan = plan_transfer(src, dst, rest_pose, cal=cal, return_to_park=True, speed_scale=1.0, board_cal=bcal)
        names = [p for p, _, _ in plan]
        assert names == EXPECTED_CALIBRATED_PHASES

        # Elbow clearance opens elbow_flex by ~20 deg while keeping all other joints steady.
        clear_pose = plan[0][1]
        assert pytest.approx(clear_pose["elbow_flex"], abs=0.2) == rest_pose["elbow_flex"] - 20.0
        for j in ("shoulder_pan", "shoulder_lift", "wrist_flex", "wrist_roll", "gripper"):
            assert pytest.approx(clear_pose[j], abs=0.05) == rest_pose[j]

        by_phase = {name: pose for name, pose, _ in plan}
        # Pinch-midpoint accuracy < 1.0 mm, dead-vertical < 1.0 deg, row-aligned < 0.5 deg, safe tip Z >= 10 mm
        for phase_name, sq, z_m in (
            ("descend_to_grasp", src, IK_GRASP_Z_M),
            ("grasp_close", src, IK_GRASP_Z_M),
            ("lower_to_place", dst, IK_PLACE_Z_M),
            ("release_open", dst, IK_PLACE_Z_M),
        ):
            pose = by_phase[phase_name]
            assert square_ik_error_mm(sq, pose, z_offset_m=z_m, board_cal=bcal) < 1.0
            assert gripper_pitch_tilt_deg(pose, board_cal=bcal) < 1.0
            assert jaw_alignment_error_deg(pose, board_cal=bcal) < 0.5
            clr = jaw_tip_clearances_mm(pose, board_cal=bcal)
            assert clr["min_tip_z_mm"] >= 10.0

        # Arm stays stationary while closing/opening gripper on the pawn
        for j in JOINTS[:5]:
            assert by_phase["descend_to_grasp"][j] == pytest.approx(by_phase["grasp_close"][j], abs=1e-3)
            assert by_phase["lower_to_place"][j] == pytest.approx(by_phase["release_open"][j], abs=1e-3)
        assert by_phase["descend_to_grasp"]["gripper"] > 10.0
        assert by_phase["grasp_close"]["gripper"] == pytest.approx(0.0)
        assert by_phase["lower_to_place"]["gripper"] == pytest.approx(0.0)
        assert by_phase["release_open"]["gripper"] > 10.0

        for _, pose, dur in plan:
            assert dur > 0.0
            _assert_within_limits(pose, limits)

    # Speed scaling and return_to_park=False
    plan = plan_transfer("C1", "C2", rest_pose, cal=cal, return_to_park=True, speed_scale=1.0, board_cal=bcal)
    fast_plan = plan_transfer("c1", "c2", rest_pose, cal=cal, return_to_park=True, speed_scale=2.0, board_cal=bcal)
    assert sum(d for _, _, d in fast_plan) == pytest.approx(0.5 * sum(d for _, _, d in plan), rel=0.02)

    no_park = plan_transfer("C1", "C2", rest_pose, cal=cal, return_to_park=False, board_cal=bcal)
    assert no_park[-1][0] == "unfold_return"
    assert all(name != "park_rest" for name, _, _ in no_park)


def test_calibrated_plan_from_hand_moved_poses() -> None:
    cal = load_calibration()
    limits = joint_limits(cal)
    bcal = baseline_board_calibration()
    rest_pose = pose_raw_to_user(REST_RAW, cal)

    # Case 1: hand-moved while still folded (elbow_flex > 80 deg, wrist rolled +45 deg)
    folded_moved = {**rest_pose, "elbow_flex": 88.0, "wrist_roll": 45.0, "shoulder_pan": 12.0}
    plan_folded = plan_transfer("C1", "C2", folded_moved, cal=cal, board_cal=bcal)
    assert plan_folded[0][0] == "elbow_clearance_lift"
    assert pytest.approx(plan_folded[0][1]["elbow_flex"], abs=0.1) == 68.0
    assert pytest.approx(plan_folded[0][1]["wrist_roll"], abs=0.1) == 45.0
    assert pytest.approx(plan_folded[0][1]["shoulder_pan"], abs=0.1) == 12.0
    for _, pose, _ in plan_folded:
        _assert_within_limits(pose, limits)

    # Case 2: hand-moved already unfolded (elbow_flex <= 80 deg, wrist far rotated)
    unfolded_moved = {
        "shoulder_pan": 25.0,
        "shoulder_lift": -30.0,
        "elbow_flex": 42.0,
        "wrist_flex": 10.0,
        "wrist_roll": 115.0,
        "gripper": 20.0,
    }
    plan_open = plan_transfer("C1", "C2", unfolded_moved, cal=cal, board_cal=bcal)
    assert plan_open[0][0] == "unfold"
    # Large 150-deg wrist_roll delta should scale first segment gently (>= 150/45 = 3.33s)
    assert plan_open[0][2] >= 3.3
    for _, pose, _ in plan_open:
        _assert_within_limits(pose, limits)


@pytest.mark.parametrize("from_sq,to_sq", [("C1", "C2"), ("D2", "D4"), ("E2", "E4"), ("B1", "C3")])
def test_general_calibrated_ik_square_transfers(from_sq: str, to_sq: str) -> None:
    cal = load_calibration()
    limits = joint_limits(cal)
    bcal = baseline_board_calibration()
    rest_pose = pose_raw_to_user(REST_RAW, cal)

    # Direct IK convergence, determinism, limits, speed, and jaw clearance in board_calibration_v3 frame
    _ = solve_square_ik(from_sq, z_offset_m=IK_GRASP_Z_M, board_cal=bcal)  # warm cached MjModel
    t0 = time.perf_counter()
    sol_a = solve_square_ik(from_sq, z_offset_m=IK_GRASP_Z_M, gripper_pct=16.0, board_cal=bcal)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    sol_b = solve_square_ik(from_sq, z_offset_m=IK_GRASP_Z_M, gripper_pct=16.0, board_cal=bcal)
    assert sol_a == sol_b
    assert elapsed_ms < 100.0
    _assert_within_limits(sol_a, limits)
    assert square_ik_error_mm(from_sq, sol_a, z_offset_m=IK_GRASP_Z_M, board_cal=bcal) < 2.0
    assert jaw_tip_clearances_mm(sol_a, board_cal=bcal)["min_tip_z_mm"] >= 8.0

    sol_dst = solve_square_ik(to_sq, z_offset_m=IK_PLACE_Z_M, gripper_pct=0.0, board_cal=bcal)
    _assert_within_limits(sol_dst, limits)
    assert square_ik_error_mm(to_sq, sol_dst, z_offset_m=IK_PLACE_Z_M, board_cal=bcal) < 2.0
    assert jaw_tip_clearances_mm(sol_dst, board_cal=bcal)["min_tip_z_mm"] >= 8.0

    # Full 11-phase (+ elbow clearance) plan verification
    plan = plan_transfer(from_sq, to_sq, rest_pose, cal=cal, return_to_park=True, board_cal=bcal)
    assert [name for name, _, _ in plan] == EXPECTED_CALIBRATED_PHASES
    by_phase = {name: pose for name, pose, _ in plan}
    assert square_ik_error_mm(from_sq, by_phase["pre_grasp_open"], z_offset_m=IK_PRE_GRASP_Z_M, board_cal=bcal) < 2.0
    assert square_ik_error_mm(from_sq, by_phase["descend_to_grasp"], z_offset_m=IK_GRASP_Z_M, board_cal=bcal) < 2.0
    assert square_ik_error_mm(from_sq, by_phase["lift"], z_offset_m=IK_LIFT_CARRY_Z_M, board_cal=bcal) < 2.0
    assert square_ik_error_mm(to_sq, by_phase["carry"], z_offset_m=IK_LIFT_CARRY_Z_M, board_cal=bcal) < 2.0
    assert square_ik_error_mm(to_sq, by_phase["lower_to_place"], z_offset_m=IK_PLACE_Z_M, board_cal=bcal) < 2.0
    assert square_ik_error_mm(to_sq, by_phase["retreat"], z_offset_m=IK_RETREAT_Z_M, board_cal=bcal) < 2.0
    assert jaw_tip_clearances_mm(by_phase["descend_to_grasp"], board_cal=bcal)["min_tip_z_mm"] >= 8.0
    assert jaw_tip_clearances_mm(by_phase["grasp_close"], board_cal=bcal)["min_tip_z_mm"] >= 8.0
    assert jaw_tip_clearances_mm(by_phase["lower_to_place"], board_cal=bcal)["min_tip_z_mm"] >= 8.0
    assert by_phase["descend_to_grasp"]["gripper"] > 10.0
    assert by_phase["grasp_close"]["gripper"] == pytest.approx(0.0)
    assert by_phase["carry"]["gripper"] == pytest.approx(0.0)
    assert by_phase["release_open"]["gripper"] > 10.0
    for _, pose, _ in plan:
        _assert_within_limits(pose, limits)


def test_board_calibration_bounds_recalibration_audit_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sim2claw.control import board_calibration
    default = tmp_path / "board_calibration.json"
    monkeypatch.setattr(board_calibration, "DEFAULT_BOARD_CALIBRATION_PATH", default)
    save_board_calibration(baseline_board_calibration())
    assert default.exists()
    cal = load_board_calibration()
    assert cal.to_dict()["schema"] == BOARD_CALIBRATION_SCHEMA
    assert cal.robot_in_board_frame["left_base_origin_board_m"][2] == pytest.approx(-0.02143, abs=1e-4)
    assert cal.robot_in_board_frame["left_base_yaw_rel_rank_deg"] == pytest.approx(-3.5976, abs=0.05)

    # Audit reports clean invariants + exact stale Polycam discrepancy (~96 mm XY, ~19.5 mm Z)
    audit = audit_calibration_consistency(cal)
    assert audit["ok"] is True
    assert audit["stale_polycam_discrepancy"]["c1"]["xy_mm"] > 90.0
    assert audit["stale_polycam_discrepancy"]["c1"]["dz_mm"] == pytest.approx(19.55, abs=0.2)
    assert audit["stale_polycam_discrepancy"]["c2"]["xy_mm"] > 90.0

    # Atomic save + reload roundtrip + missing-file fallback
    custom_path = tmp_path / "board_cal.json"
    save_board_calibration(cal, custom_path)
    assert load_board_calibration(custom_path).to_dict() == cal.to_dict()
    assert load_board_calibration(tmp_path / "nonexistent.json").to_dict() == baseline_board_calibration().to_dict()

    # Bounded apply_board_delta succeeds within bounds and updates robot_in_board_frame consistently
    shifted = cal.apply_board_delta(df_mm=8.0, dr_mm=-5.0, dz_mm=2.0, dyaw_deg=4.0, reason="bench_bump")
    assert len(shifted.history) == min(MAX_HISTORY_ENTRIES, len(cal.history) + 1)
    assert shifted.board_top_z_m == pytest.approx(cal.board_top_z_m + 0.002, abs=1e-9)
    assert shifted.origin_c2_world_m[2] == pytest.approx(shifted.board_top_z_m, abs=1e-9)
    assert shifted.robot_in_board_frame["left_base_origin_board_m"][2] == pytest.approx(
        cal.robot_in_board_frame["left_base_origin_board_m"][2] - 0.002, abs=1e-6
    )
    assert shifted.robot_in_board_frame["left_base_yaw_rel_rank_deg"] == pytest.approx(
        cal.robot_in_board_frame["left_base_yaw_rel_rank_deg"] - 4.0, abs=1e-4
    )
    # Playing-field center shifted by exactly (+8, -5, +2) mm along old board axes
    center_delta = cal.world_to_board_mm(shifted.playing_field_center_world(), anchor_square="center")
    assert center_delta == pytest.approx((8.0, -5.0, 2.0), abs=1e-5)

    # Fail-closed bounds reject excessive XY, Z, or yaw shifts unless force=True
    with pytest.raises(ValueError, match="XY shift"):
        cal.apply_board_delta(df_mm=30.0, dr_mm=20.0)  # hypot = 36.06 > 35
    with pytest.raises(ValueError, match="Z shift"):
        cal.apply_board_delta(dz_mm=12.0)
    with pytest.raises(ValueError, match="yaw shift"):
        cal.apply_board_delta(dyaw_deg=-16.0)
    forced = cal.apply_board_delta(df_mm=40.0, force=True)
    assert forced.world_to_board_mm(cal.playing_field_center_world(), anchor_square="center")[0] == pytest.approx(
        -40.0, abs=1e-4
    )

    # History cap at MAX_HISTORY_ENTRIES
    cur = cal
    for _ in range(MAX_HISTORY_ENTRIES + 5):
        cur = cur.apply_board_delta(df_mm=0.5, reason="tiny")
    assert len(cur.history) == MAX_HISTORY_ENTRIES

    # Correspondence rigid recalibration recovers synthetic (+8 mm, -5 mm, +4 deg) shift to < 0.1 mm
    synth = cal.apply_board_delta(df_mm=8.0, dr_mm=-5.0, dz_mm=0.0, dyaw_deg=4.0, reason="synthetic")
    pairs = [
        (
            cal.world_to_board_mm(cal.square_center_world(sq))[:2],
            cal.world_to_board_mm(synth.square_center_world(sq))[:2],
        )
        for sq in ("A1", "H1", "C2", "F6")
    ]
    recovered, report = cal.fit_board_delta_from_correspondences(pairs, allow_rotation=True, max_residual_mm=3.0)
    assert report["fitted_rotation"] is True
    assert report["df_mm"] == pytest.approx(8.0, abs=0.05)
    assert report["dr_mm"] == pytest.approx(-5.0, abs=0.05)
    assert report["dyaw_deg"] == pytest.approx(4.0, abs=0.05)
    assert report["max_residual_mm"] < 0.1
    for sq in ("A1", "C1", "C2", "D4", "H8"):
        err_mm = float(np.linalg.norm(recovered.square_center_world(sq) - synth.square_center_world(sq)) * 1000.0)
        assert err_mm < 0.1

    # Single-pair translation-only fit works
    t_only = cal.apply_board_delta(df_mm=4.5, dr_mm=-3.2, dyaw_deg=0.0)
    one_pair = [
        (
            cal.world_to_board_mm(cal.square_center_world("C1"))[:2],
            cal.world_to_board_mm(t_only.square_center_world("C1"))[:2],
        )
    ]
    rec_1, rep_1 = cal.fit_board_delta_from_correspondences(one_pair)
    assert rep_1["fitted_rotation"] is False
    assert rep_1["df_mm"] == pytest.approx(4.5, abs=0.05)
    assert rep_1["dr_mm"] == pytest.approx(-3.2, abs=0.05)
    assert float(np.linalg.norm(rec_1.square_center_world("C2") - t_only.square_center_world("C2")) * 1000.0) < 0.1

    # Outlier correspondence rejected fail-closed
    bad_pairs = list(pairs)
    bad_pairs[0] = (bad_pairs[0][0], (bad_pairs[0][1][0] + 15.0, bad_pairs[0][1][1] - 12.0))
    with pytest.raises(ValueError, match="residual"):
        cal.fit_board_delta_from_correspondences(bad_pairs, max_residual_mm=3.0)


def test_retarget_joint_skill_preserves_board_accuracy_across_shifted_calibration() -> None:
    cal = load_calibration()
    rest = pose_raw_to_user(REST_RAW, cal)
    src_bcal = baseline_board_calibration()
    tgt_bcal = src_bcal.apply_board_delta(df_mm=8.0, dr_mm=-5.0, dz_mm=2.0, dyaw_deg=4.0, reason="retarget_test")

    src_plan = plan_transfer("C1", "C2", rest, cal=cal, return_to_park=True, board_cal=src_bcal)
    retargeted = retarget_joint_skill(src_plan, src_bcal, tgt_bcal, cal=cal)
    assert [p for p, _, _ in retargeted] == [p for p, _, _ in src_plan]

    by_phase = {name: pose for name, pose, _ in retargeted}
    # Robot-base posture phases unchanged; board-relative contact phases hit shifted C1/C2 to < 0.5 mm!
    assert by_phase["unfold"] == dict(src_plan[1][1])
    assert by_phase["park_rest"] == dict(src_plan[-1][1])
    for phase_name, sq, z_m in (
        ("descend_to_grasp", "C1", IK_GRASP_Z_M),
        ("grasp_close", "C1", IK_GRASP_Z_M),
        ("lower_to_place", "C2", IK_PLACE_Z_M),
        ("release_open", "C2", IK_PLACE_Z_M),
    ):
        assert square_ik_error_mm(sq, by_phase[phase_name], z_offset_m=z_m, board_cal=tgt_bcal) < 0.5
        assert jaw_alignment_error_deg(by_phase[phase_name], board_cal=tgt_bcal) < 0.5


def test_square_and_speed_validation() -> None:
    assert len(VALID_SQUARES) == 64
    cal = load_calibration()
    rest = pose_raw_to_user(REST_RAW, cal)
    with pytest.raises(ValueError):
        plan_transfer("C1", "C1", rest, cal=cal)
    with pytest.raises(ValueError):
        plan_transfer("Z9", "C2", rest, cal=cal)
    with pytest.raises(ValueError):
        plan_transfer("C1", "C2", rest, cal=cal, speed_scale=0.0)
    with pytest.raises(ValueError):
        solve_square_ik("I1")


def test_cameras_non_blocking_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    t0 = time.perf_counter()
    cams = cameras.list_cameras()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 100.0
    ids = {c["id"] for c in cams}
    assert {"logitech_overhead", "innomaker_833", "innomaker_312"} <= ids
    for c in cams:
        assert c["unique_id"]
        assert c["name"]

    assert cameras.list_cameras(tmp_path / "missing.json") == []
    assert cameras.capture_jpeg("nonexistent_camera") is None

    # Busy / timed-out camera returns None cleanly and never raises.
    monkeypatch.setattr(cameras, "_discover_avfoundation_indices", lambda _t: {"0x83100000ffff003": 1})

    def _boom(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=0.2)

    monkeypatch.setattr(cameras.subprocess, "run", _boom)
    assert cameras.capture_jpeg("logitech_overhead", timeout_s=0.2) is None
    assert cameras.check_squares_optional("C1", "C2", timeout_s=0.2) is None

    # Optional square check returns advisory payload when JPEG is available.
    monkeypatch.setattr(cameras, "capture_jpeg", lambda *_a, **_kw: b"\xff\xd8\xff\xe0fakejpeg")
    info = cameras.check_squares_optional("c1", "c2")
    assert info is not None
    assert info["advisory"] is True
    assert info["blocking"] is False
    assert info["from_sq"] == "C1"
    assert info["to_sq"] == "C2"


def test_run_transfer_full_mock_arm_c1_to_c2(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    try:
        res = run_transfer(arm, from_sq="C1", to_sq="C2", return_to_park=True, speed_scale=100.0)
        assert res["ok"] is True
        assert res["from_sq"] == "C1"
        assert res["to_sq"] == "C2"
        assert res["planner"] == "calibrated_board_ik"
        assert res["used_trial06"] is False
        assert res["phases"] == len(EXPECTED_CALIBRATED_PHASES)
        assert res["duration_s"] > 0.0
        assert res["telemetry_path"] is not None
        telem_path = Path(res["telemetry_path"])
        assert telem_path.exists()
        rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) >= res["phases"]

        # Arm finished parked and softly put to sleep (all torques disabled).
        assert res["state"]["awake"] is False
        assert all(v == 0 for v in bus.torque_enabled.values())
        assert len(bus.torque_limit_history) > 0
    finally:
        arm.disconnect()


def test_run_transfer_general_ik_hold_end(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    try:
        res = run_transfer(arm, from_sq="D2", to_sq="D4", return_to_park=False, speed_scale=100.0)
        assert res["ok"] is True
        assert res["used_trial06"] is False
        assert res["phases"] == len(EXPECTED_CALIBRATED_PHASES) - 1  # no park_rest
        assert res["state"]["awake"] is True
        assert "descend_to_grasp" in PRECISION_TRIM_PHASES
        assert "lower_to_place" in PRECISION_TRIM_PHASES
    finally:
        arm.disconnect()


def test_run_transfer_respects_estop_abort(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    sleep_called = False
    orig_sleep = arm.sleep

    def _track_sleep(*args, **kwargs):
        nonlocal sleep_called
        sleep_called = True
        return orig_sleep(*args, **kwargs)

    arm.sleep = _track_sleep  # type: ignore[method-assign]
    writes = 0
    orig_write_goal = bus.write_goal_raw

    def _estop_mid_motion(goals):
        nonlocal writes
        orig_write_goal(goals)
        writes += 1
        if writes == 3:
            arm.estop()

    bus.write_goal_raw = _estop_mid_motion  # type: ignore[method-assign]
    try:
        res = run_transfer(arm, from_sq="C1", to_sq="C2", return_to_park=True, speed_scale=100.0)
        assert res["ok"] is False
        assert sleep_called is False
        assert all(v == 0 for v in bus.torque_enabled.values())
    finally:
        arm.disconnect()
