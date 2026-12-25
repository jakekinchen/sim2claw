"""Regression tests for joint-space gravity-consistent pre-close backlash windup and precise trim.

Verifies without hardware (MockArmBus only):
1. Windup planning positions both shoulder_lift and elbow_flex strictly above aligned_approach
   across first- and second-rank squares while raising Z and respecting neighbor/tip clearances.
2. Asymmetric gravity-lagged MockArmBus (calibrated to measured SO-101 upward breakaway & droop)
   converges accurately in both F1->D1 and D1->F1 directions without parasitic rank drop or
   file overshoot, including the tiny-rank-step case (|step_dr| < 0.05 mm).
3. All existing safety protections remain fail-closed: 1.5 mm center tolerance, no-progress
   abort, divergence abort, neighbor/bounds limits, and safe open retreat to torque-off park.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control import board_calibration, chess_transfer, poses, wrist_observer
from sim2claw.control.arm import MockArmBus, SO101Arm


class _AsymmetricGravityLagBus(MockArmBus):
    """MockArmBus with asymmetric upward gravity breakaway, downward droop, and symmetric friction."""

    def __init__(
        self,
        cal: dict[str, poses.JointCalibration],
        *,
        up_lag: dict[str, int] | None = None,
        down_lag: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.calibration = cal
        self.up_lag = up_lag or {
            "shoulder_pan": 6,
            "shoulder_lift": 40,
            "elbow_flex": 28,
            "wrist_flex": 7,
            "wrist_roll": 5,
        }
        self.down_lag = down_lag or {
            "shoulder_pan": 6,
            "shoulder_lift": -6,
            "elbow_flex": 3,
            "wrist_flex": 7,
            "wrist_roll": 5,
        }
        self.frozen = False

    def write_goal_raw(self, raw_targets: dict[str, int]) -> None:
        with self._lock:
            for j, raw_val in raw_targets.items():
                cal = self.calibration[j]
                cmd = max(cal.range_min, min(cal.range_max, int(raw_val)))
                self.goal_raw[j] = cmd
                if self.torque_enabled.get(j, 0) != 1 or self.torque_limit.get(j, 0) <= 0:
                    continue
                if j == "gripper":
                    # Stop at realistic wooden-pawn retained opening (~6.63%) on grasp_close.
                    pawn_stop_raw = poses.user_to_raw("gripper", 6.63, self.calibration)
                    if cmd < pawn_stop_raw and self.positions_raw[j] >= pawn_stop_raw:
                        self.positions_raw[j] = pawn_stop_raw
                    else:
                        self.positions_raw[j] = cmd
                    continue
                if self.frozen:
                    continue
                cur = int(self.positions_raw[j])
                up = int(self.up_lag.get(j, 0))
                dn = int(self.down_lag.get(j, 0))
                if j == "shoulder_lift":
                    droop = abs(dn)
                    if cmd < cur - up:
                        new_pos = cmd + up
                    elif cmd + droop > cur:
                        new_pos = cmd + droop
                    else:
                        new_pos = cur
                elif j == "elbow_flex":
                    # Upward gravity+stiction breakaway (~28 ticks); downward motion lags slightly behind cmd (~3 ticks).
                    if cmd < cur - up:
                        new_pos = cmd + up
                    elif cmd > cur + dn:
                        new_pos = cmd - dn
                    else:
                        new_pos = cur
                else:
                    if cmd > cur + dn:
                        new_pos = cmd - dn
                    elif cmd < cur - up:
                        new_pos = cmd + up
                    else:
                        new_pos = cur
                self.positions_raw[j] = max(cal.range_min, min(cal.range_max, int(new_pos)))


class _Obs:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class _StubOverhead:
    def __init__(
        self,
        src_mm: tuple[float, float],
        neighbors_mm: dict[str, list[float]] | None = None,
    ) -> None:
        self.src_mm = src_mm
        self.neighbors_mm = neighbors_mm or {}

    def capture_reference(self, save_dir: Path | None = None) -> dict[str, Any]:
        return {"ok": True}

    def observe_pawn_for_transfer(
        self, src: str, dst: str, max_attempts: int = 3, save_dir: Path | None = None
    ) -> tuple[Any, Any]:
        return (
            _Obs(
                ok=True, square=src, status="occupied", reason="mock_pawn",
                df_mm=self.src_mm[0], dr_mm=self.src_mm[1], uncertainty_mm=0.4,
                attempts=1, reacquired=False, neighbors_mm=dict(self.neighbors_mm),
            ),
            _Obs(
                ok=True, square=dst, status="empty", reason="mock_empty",
                df_mm=None, dr_mm=None, uncertainty_mm=0.4,
                attempts=1, reacquired=False, neighbors_mm={},
            ),
        )

    def verify_post_release(self, src: str, dst: str, **kw: Any) -> dict[str, Any]:
        return {
            "ok": True, "from_empty": True, "to_occupied": True,
            "neighbors_undisturbed": True, "to_error_mm": 0.4,
        }


class _StubWrist:
    def __init__(
        self,
        src_sq: str,
        board_cal: board_calibration.BoardCalibration,
        pawn_true_mm: tuple[float, float],
        *,
        diverge_after_first: bool = False,
        constant_err_mm: tuple[float, float] | None = None,
    ) -> None:
        self.src_sq = src_sq
        self.board_cal = board_cal
        self.pawn_true_mm = pawn_true_mm
        self.diverge_after_first = diverge_after_first
        self.constant_err_mm = constant_err_mm
        self.seq = 100
        self.calls = 0
        self.calibration = wrist_observer.load_wrist_calibration()
        self.stream = None

    def check_preclose_alignment(self, arm: Any, board_cal: Any = None, **kw: Any) -> Any:
        self.calls += 1
        self.seq += 10
        pose = arm.read_state().positions
        bx, by, bz = chess_transfer._pinch_rel_square_mm(pose, self.src_sq, self.board_cal)
        if self.constant_err_mm is not None:
            df_err, dr_err = self.constant_err_mm
        else:
            df_err = bx - self.pawn_true_mm[0]
            dr_err = by - self.pawn_true_mm[1]
            if self.diverge_after_first and self.calls >= 2:
                df_err += 3.5
                dr_err += 3.5
        return _Obs(
            ok=True, pawn_detected=True,
            df_err_mm=round(df_err, 3), dr_err_mm=round(dr_err, 3),
            applied_df_mm=round(-df_err, 3), applied_dr_mm=round(-dr_err, 3),
            uncertainty_mm=0.14, score=0.75, fk_z_mm=round(bz, 2),
            pose_skew_ms=3.0, frame_seq=self.seq, attempts=2,
            reacquired=False, occluded=False, clamped=False,
            reason="preclose_verified_2frame",
        )

    def verify_grasp_after_lift(self, arm: Any, **kw: Any) -> Any:
        self.seq += 10
        return wrist_observer.WristGraspVerification(
            ok=True, held=True, grip_type="plinth", gap_px=42.0,
            pose_skew_ms=3.0, frame_seq=self.seq, attempts=2, reason="mock_held",
        )

    def measure_in_hand_offset(self, arm: Any, **kw: Any) -> Any:
        self.seq += 10
        return wrist_observer.WristInHandOffset(
            ok=True, pawn_detected=True, grip_type="plinth",
            held_df_mm=0.1, held_dr_mm=-0.2, place_z_adjust_mm=0.0,
            uncertainty_mm=0.2, frame_seq=self.seq, attempts=2,
            reason="mock_in_hand",
        )


@pytest.mark.parametrize("sq", ["A1", "C1", "D1", "E1", "F1", "H1", "C2", "D2", "E2", "F2"])
@pytest.mark.parametrize("with_yaw", [False, True])
def test_plan_preclose_windup_guarantees_downward_gravity_flank_and_5mm_board_bound(
    sq: str, with_yaw: bool
) -> None:
    """Across first- and second-rank squares, windup lifts shoulder_lift/elbow_flex within <=5mm per board axis."""
    cal = poses.load_calibration()
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()

    aligned = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik(sq, z_offset_m=0.046, gripper_pct=24.0, df_mm=-2.0, dr_mm=0.5, board_cal=bcal),
        bcal,
        limits,
    )
    before = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik(sq, z_offset_m=0.046, gripper_pct=24.0, df_mm=-0.9, dr_mm=0.6, board_cal=bcal),
        bcal,
        limits,
    )
    align_df, align_dr, _ = chess_transfer._pinch_rel_square_mm(aligned, sq, bcal)
    wind, axes, eff_takeup, wind_z_m = chess_transfer._plan_preclose_windup_pose(
        sq,
        aligned,
        before,
        approach_z_m=0.046,
        approach_sign_f=1.0,
        approach_sign_yaw=1.0,
        need_windup_f=True,
        need_windup_r=False,
        need_windup_yaw=with_yaw,
        base_takeup_mm=chess_transfer.GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM,
        prev_stalled_yaw=False,
        neighbors_mm=None,
        board_cal=bcal,
        limits=limits,
    )
    assert wind is not None
    assert eff_takeup <= chess_transfer.GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM
    assert "file" in axes and "z" in axes
    if with_yaw:
        assert "yaw" in axes
    w_df, w_dr, _ = chess_transfer._pinch_rel_square_mm(wind, sq, bcal)
    # Strict per-axis 5.0 mm board-frame AND Z-lift excursion enforcement (combined gravity + pan + yaw).
    assert abs(w_df - align_df) <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    assert abs(w_dr - align_dr) <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    assert (wind_z_m - 0.046) * 1000.0 <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    # Both gravity-loaded joints strictly above aligned_approach -> downward approach with gravity.
    assert wind["shoulder_lift"] < aligned["shoulder_lift"] - 0.5
    assert wind["elbow_flex"] < aligned["elbow_flex"] - 0.5
    assert wind_z_m > 0.046 + 0.002
    tips = chess_transfer.jaw_tip_clearances_mm(wind, board_cal=bcal)
    assert tips["min_tip_z_mm"] >= chess_transfer.GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM


def test_plan_preclose_windup_shrinks_or_rejects_oversize_candidates() -> None:
    """Oversize takeup or distant pose_before must shrink within 5.0 mm per axis or reject cleanly."""
    cal = poses.load_calibration()
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()

    aligned = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.046, gripper_pct=24.0, df_mm=-2.0, dr_mm=0.5, board_cal=bcal),
        bcal,
        limits,
    )
    align_df, align_dr, _ = chess_transfer._pinch_rel_square_mm(aligned, "F1", bcal)

    # Case 1: Large requested takeup (10 mm) shrinks strictly inside 5.0 mm per board axis.
    wind_big, _axes, eff_big, _wz = chess_transfer._plan_preclose_windup_pose(
        "F1",
        aligned,
        aligned,
        approach_z_m=0.046,
        approach_sign_f=1.0,
        approach_sign_yaw=1.0,
        need_windup_f=True,
        need_windup_r=True,
        need_windup_yaw=True,
        base_takeup_mm=10.0,
        prev_stalled_yaw=True,
        neighbors_mm=None,
        board_cal=bcal,
        limits=limits,
    )
    assert wind_big is not None
    w_df, w_dr, _ = chess_transfer._pinch_rel_square_mm(wind_big, "F1", bcal)
    assert abs(w_df - align_df) <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    assert abs(w_dr - align_dr) <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    assert eff_big < 10.0

    # Case 2: Extreme oversize takeup (40 mm, even 0.25x = 10 mm lift > 5 mm) must REJECT (return None), never bypass.
    wind_reject, axes_rej, eff_rej, _ = chess_transfer._plan_preclose_windup_pose(
        "F1",
        aligned,
        aligned,
        approach_z_m=0.046,
        approach_sign_f=1.0,
        approach_sign_yaw=1.0,
        need_windup_f=True,
        need_windup_r=True,
        need_windup_yaw=False,
        base_takeup_mm=40.0,
        prev_stalled_yaw=False,
        neighbors_mm=None,
        board_cal=bcal,
        limits=limits,
    )
    assert wind_reject is None
    assert axes_rej == []
    assert eff_rej == 0.0

    # Case 3: Distant pose_before (-9 mm in file/rank, higher shoulder/elbow) still never exceeds 5 mm from aligned.
    distant_before = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.056, gripper_pct=24.0, df_mm=-10.0, dr_mm=-7.0, board_cal=bcal),
        bcal,
        limits,
    )
    wind_dist, _a, _e, _z = chess_transfer._plan_preclose_windup_pose(
        "F1",
        aligned,
        distant_before,
        approach_z_m=0.046,
        approach_sign_f=1.0,
        approach_sign_yaw=1.0,
        need_windup_f=True,
        need_windup_r=True,
        need_windup_yaw=False,
        base_takeup_mm=chess_transfer.GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM,
        prev_stalled_yaw=False,
        neighbors_mm=None,
        board_cal=bcal,
        limits=limits,
    )
    if wind_dist is not None:
        wd_f, wd_r, _ = chess_transfer._pinch_rel_square_mm(wind_dist, "F1", bcal)
        assert abs(wd_f - align_df) <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
        assert abs(wd_r - align_dr) <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6


def test_descent_hover_trim_carry_rejects_stale_unsafe_and_stacked_candidates() -> None:
    """Negative tests: stale trim, alignment/Z/limit violations, stacking, and downward bias fall back cleanly."""
    from sim2claw.control.grasp_tracking import plan_vertical_descent

    cal = poses.load_calibration()
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()

    hover_plan = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.046, gripper_pct=24.0, df_mm=-2.0, dr_mm=0.5, board_cal=bcal),
        bcal,
        limits,
    )
    hover_meas = dict(hover_plan)
    target_z_m = 0.020
    baseline = plan_vertical_descent("F1", target_z_m, hover_meas, hover_plan, board_cal=bcal, limits=limits)
    assert baseline.ok
    base_cmd = {j: float(baseline.bend_targets[j]) for j in baseline.bend_targets}
    fresh_5 = {j: float(hover_plan[j]) for j in poses.JOINTS[:5]}

    # 1. Stale _last_trim_arm_targets (mismatched joint angle from another pose/square) -> rejected.
    stale_targets = dict(fresh_5, shoulder_pan=fresh_5["shoulder_pan"] + 1.5)
    stale_arm = _Obs(
        _last_trim_arm_targets=stale_targets,
        _last_trim_bias_raw={"shoulder_lift": -10, "elbow_flex": -3, "wrist_flex": -5},
    )
    cmd_stale, meta_stale = chess_transfer._carry_hover_trim_into_descent(
        "F1", target_z_m, hover_meas, hover_plan, baseline, stale_arm, cal, bcal, limits
    )
    assert cmd_stale == pytest.approx(base_cmd)
    assert meta_stale["hover_trim_carried"] is False
    assert meta_stale["hover_trim_reason"] == "stale_trim_target_mismatch:shoulder_pan"

    # 2. Partial _last_trim_arm_targets (bend-only from prior descent) -> rejected.
    partial_arm = _Obs(
        _last_trim_arm_targets={j: fresh_5[j] for j in ("shoulder_lift", "elbow_flex", "wrist_flex")},
        _last_trim_bias_raw={"shoulder_lift": -10, "elbow_flex": -3, "wrist_flex": -5},
    )
    cmd_part, meta_part = chess_transfer._carry_hover_trim_into_descent(
        "F1", target_z_m, hover_meas, hover_plan, baseline, partial_arm, cal, bcal, limits
    )
    assert cmd_part == pytest.approx(base_cmd)
    assert meta_part["hover_trim_carried"] is False
    assert meta_part["hover_trim_reason"] == "stale_or_partial_trim_targets"

    # 3. Inconsistent _last_trim_cmd_raw cache -> rejected.
    bad_cmd_arm = _Obs(
        _last_trim_arm_targets=fresh_5,
        _last_trim_bias_raw={"shoulder_lift": -10, "elbow_flex": -3, "wrist_flex": -5},
        _last_trim_cmd_raw={
            "shoulder_lift": poses.user_to_raw("shoulder_lift", hover_plan["shoulder_lift"], cal) + 50,
            "elbow_flex": poses.user_to_raw("elbow_flex", hover_plan["elbow_flex"], cal) - 3,
            "wrist_flex": poses.user_to_raw("wrist_flex", hover_plan["wrist_flex"], cal) - 5,
        },
    )
    cmd_incons, meta_incons = chess_transfer._carry_hover_trim_into_descent(
        "F1", target_z_m, hover_meas, hover_plan, baseline, bad_cmd_arm, cal, bcal, limits
    )
    assert cmd_incons == pytest.approx(base_cmd)
    assert meta_incons["hover_trim_carried"] is False
    assert meta_incons["hover_trim_reason"] == "inconsistent_trim_cmd:shoulder_lift"

    # 4. Positive (downward-pushing) bias on shoulder_lift/elbow_flex -> never applied.
    down_arm = _Obs(
        _last_trim_arm_targets=fresh_5,
        _last_trim_bias_raw={"shoulder_lift": 15, "elbow_flex": 10, "wrist_flex": 0},
    )
    cmd_down, meta_down = chess_transfer._carry_hover_trim_into_descent(
        "F1", target_z_m, hover_meas, hover_plan, baseline, down_arm, cal, bcal, limits
    )
    assert cmd_down == pytest.approx(base_cmd)
    assert meta_down["hover_trim_carried"] is False
    assert meta_down["hover_trim_reason"] == "zero_effective_bias"

    # 5. Alignment violation (tilt > 2.5 deg on biased command_pose) -> rejected by canonical planner.
    tilt_arm = _Obs(
        _last_trim_arm_targets=fresh_5,
        _last_trim_bias_raw={"shoulder_lift": -15, "elbow_flex": -15, "wrist_flex": -12},
    )
    cmd_tilt, meta_tilt = chess_transfer._carry_hover_trim_into_descent(
        "F1", target_z_m, hover_meas, hover_plan, baseline, tilt_arm, cal, bcal, limits
    )
    assert cmd_tilt == pytest.approx(base_cmd)
    assert meta_tilt["hover_trim_carried"] is False
    assert meta_tilt["hover_trim_reason"].startswith("rejected_by_planner:")
    assert "command_misaligned" in meta_tilt["hover_trim_reason"]

    # 6. Command Z offset violation (> 5.0 mm even with valid tilt <= 2.5 deg) -> rejected by canonical planner.
    z_arm = _Obs(
        _last_trim_arm_targets=fresh_5,
        _last_trim_bias_raw={"shoulder_lift": -15, "elbow_flex": -12, "wrist_flex": 12},
    )
    cmd_z, meta_z = chess_transfer._carry_hover_trim_into_descent(
        "F1", target_z_m, hover_meas, hover_plan, baseline, z_arm, cal, bcal, limits
    )
    assert cmd_z == pytest.approx(base_cmd)
    assert meta_z["hover_trim_carried"] is False
    assert meta_z["hover_trim_reason"] == "rejected_by_planner:command_z_offset_exceeded"

    # 7. Joint limit violation on biased command -> rejected by canonical planner.
    tight_limits = {j: dict(v) for j, v in limits.items()}
    tight_limits["shoulder_lift"]["min"] = min(hover_plan["shoulder_lift"], baseline.desired_pose["shoulder_lift"]) - 0.1
    lim_arm = _Obs(
        _last_trim_arm_targets=fresh_5,
        _last_trim_bias_raw={"shoulder_lift": -10, "elbow_flex": -3, "wrist_flex": -5},
    )
    baseline_lim = plan_vertical_descent("F1", target_z_m, hover_meas, hover_plan, board_cal=bcal, limits=tight_limits)
    assert baseline_lim.ok
    cmd_lim, meta_lim = chess_transfer._carry_hover_trim_into_descent(
        "F1", target_z_m, hover_meas, hover_plan, baseline_lim, lim_arm, cal, bcal, tight_limits
    )
    assert cmd_lim == pytest.approx({j: float(baseline_lim.bend_targets[j]) for j in baseline_lim.bend_targets})
    assert meta_lim["hover_trim_carried"] is False
    assert meta_lim["hover_trim_reason"].startswith("rejected_by_planner:")

    # 8. No stacking when baseline hover residual already provides >= 15 ticks upward offset.
    sagged_hover = dict(hover_plan, shoulder_lift=hover_plan["shoulder_lift"] + 1.5, elbow_flex=hover_plan["elbow_flex"] + 1.5)
    base_sagged = plan_vertical_descent("F1", target_z_m, sagged_hover, hover_plan, board_cal=bcal, limits=limits)
    if base_sagged.ok:
        stack_arm = _Obs(
            _last_trim_arm_targets=fresh_5,
            _last_trim_bias_raw={"shoulder_lift": -12, "elbow_flex": -12, "wrist_flex": 0},
        )
        cmd_stack, meta_stack = chess_transfer._carry_hover_trim_into_descent(
            "F1", target_z_m, sagged_hover, hover_plan, base_sagged, stack_arm, cal, bcal, limits
        )
        assert cmd_stack == pytest.approx({j: float(base_sagged.bend_targets[j]) for j in base_sagged.bend_targets})
        assert meta_stack["hover_trim_carried"] is False
        assert meta_stack["hover_trim_reason"] == "zero_effective_bias"


def test_descent_hover_trim_carry_handles_heavy_droop_end_to_end(tmp_path: Path) -> None:
    """Heavy 12-tick shoulder droop clears planner-validated hover trim carry and completes transfer."""
    cal = poses.load_calibration()
    bcal = board_calibration.load_board_calibration()
    wcal = wrist_observer.load_wrist_calibration()

    prof = chess_transfer._release_profile_for_route(
        "pawn-first-rank-1218-v2", "F1", "D1", bcal.calibration_id, wcal.calibration_id
    )
    bias = prof["pickup_approach_mm"]
    pawn_true = (3.915 + bias[0] - 3.9, 1.864 + bias[1] + 0.282)
    bus = _AsymmetricGravityLagBus(
        cal,
        down_lag={"shoulder_pan": 6, "shoulder_lift": -12, "elbow_flex": 3, "wrist_flex": 7, "wrist_roll": 5},
    )
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="F1",
            to_sq="D1",
            observer=_StubOverhead((3.915, 1.864)),
            wrist_observer=_StubWrist("F1", bcal, pawn_true),
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()
    assert receipt["ok"] is True
    assert receipt["stage"] == "completed"
    assert receipt["pickup_alignment"]["descent"]["hover_trim_carried"] is True
    assert receipt["pickup_alignment"]["descent"]["hover_trim_reason"] == "validated_by_planner"
    assert receipt["pickup_alignment"]["center_error_mm"] <= 1.5
    assert receipt["pickup_alignment"]["pinch_height_mm"] >= 17.0
    assert receipt["state"]["awake"] is False


def test_center_piece_path_leaves_descent_trim_carry_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """center_piece=True must never invoke _carry_hover_trim_into_descent."""
    cal = poses.load_calibration()
    bcal = board_calibration.load_board_calibration()

    def _forbid_carry(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_carry_hover_trim_into_descent must not be called for center_piece=True")

    monkeypatch.setattr(chess_transfer, "_carry_hover_trim_into_descent", _forbid_carry)
    bus = _AsymmetricGravityLagBus(
        cal,
        up_lag={"shoulder_pan": 4, "shoulder_lift": 10, "elbow_flex": 8, "wrist_flex": 4, "wrist_roll": 4},
        down_lag={"shoulder_pan": 4, "shoulder_lift": -3, "elbow_flex": 2, "wrist_flex": 4, "wrist_roll": 4},
    )
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()

    class _CenterOverhead(_StubOverhead):
        def observe_pawn_for_transfer(self, src: str, dst: str, max_attempts: int = 3, save_dir: Path | None = None):
            src_o = _Obs(
                ok=True, square=src, status="occupied", reason="mock_pawn",
                df_mm=self.src_mm[0], dr_mm=self.src_mm[1], uncertainty_mm=0.4,
                attempts=1, reacquired=False, neighbors_mm={},
            )
            return src_o, src_o

    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D1",
            to_sq="D1",
            observer=_CenterOverhead((4.0, 2.0)),
            wrist_observer=_StubWrist("D1", bcal, (4.0, 2.0)),
            use_wrist=True,
            center_piece=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()
    assert receipt["ok"] is True
    assert "hover_trim_carried" not in receipt["pickup_alignment"]["descent"]
    assert receipt["state"]["awake"] is False


def test_plan_preclose_windup_scales_down_or_respects_tight_neighbor_clearance() -> None:
    """Windup must never violate MIN_NEIGHBOR_COLLISION_MM even when an adjacent square is close."""
    cal = poses.load_calibration()
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()

    aligned = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("E1", z_offset_m=0.046, gripper_pct=24.0, df_mm=-10.0, dr_mm=0.0, board_cal=bcal),
        bcal,
        limits,
    )
    # Place a neighbor on D1 shifted +12 mm toward E1 (center-to-center ~18 mm at df=-10).
    tight_neighbors = {"D1": [12.0, 0.0]}
    wind, _axes, eff_takeup, _wind_z = chess_transfer._plan_preclose_windup_pose(
        "E1",
        aligned,
        aligned,
        approach_z_m=0.046,
        approach_sign_f=1.0,
        approach_sign_yaw=1.0,
        need_windup_f=True,
        need_windup_r=True,
        need_windup_yaw=False,
        base_takeup_mm=chess_transfer.GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM,
        prev_stalled_yaw=False,
        neighbors_mm=tight_neighbors,
        board_cal=bcal,
        limits=limits,
    )
    if wind is not None:
        w_df, w_dr, _ = chess_transfer._pinch_rel_square_mm(wind, "E1", bcal)
        clr = chess_transfer._evaluate_neighbor_clearance("E1", w_df, w_dr, tight_neighbors, bcal)
        assert not clr["collision_risk"]
        assert eff_takeup <= chess_transfer.GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM


@pytest.mark.parametrize(
    "src,dst,src_obs_mm,init_err_mm",
    [
        ("F1", "D1", (3.915, 1.864), (3.900, -0.282)),  # vision-1406 Attempt 01 full initial error
        ("F1", "D1", (1.575, 2.033), (1.873, 0.079)),   # vision-1406 Step-2 tiny-rank-command case
        ("D1", "F1", (2.133, 2.403), (2.398, 2.656)),   # reverse direction D1->F1
    ],
)
def test_asymmetric_gravity_lag_converges_without_overshoot_or_z_collapse(
    tmp_path: Path,
    src: str,
    dst: str,
    src_obs_mm: tuple[float, float],
    init_err_mm: tuple[float, float],
) -> None:
    """Under measured SO-101 asymmetric gravity lag, both F1->D1 and D1->F1 trim accurately and succeed."""
    cal = poses.load_calibration()
    bcal = board_calibration.load_board_calibration()
    wcal = wrist_observer.load_wrist_calibration()
    prof = chess_transfer._release_profile_for_route(
        "pawn-first-rank-1218-v2", src, dst, bcal.calibration_id, wcal.calibration_id
    )
    bias = prof["pickup_approach_mm"]
    pawn_true = (src_obs_mm[0] + bias[0] - init_err_mm[0], src_obs_mm[1] + bias[1] - init_err_mm[1])

    bus = _AsymmetricGravityLagBus(cal)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()

    recorded_trim_calls: list[dict[str, Any]] = []
    align_track_errors: list[tuple[float, float, float]] = []
    align_joint_tick_errors: list[dict[str, int]] = []
    orig_move = arm.move_trajectory

    def _spy_move(segments: Any, **kwargs: Any) -> dict[str, Any]:
        names = [n for n, _, _ in segments]
        if "wrist_preclose_align" in names:
            recorded_trim_calls.append({
                "names": names,
                "trim_phases": set(kwargs.get("trim_phases") or ()),
                "precise_trim_phases": set(kwargs.get("precise_trim_phases") or ()),
                "trim_approach_keys": set((kwargs.get("trim_approach") or {}).keys()),
            })
        res = orig_move(segments, **kwargs)
        if "wrist_preclose_align" in names:
            tgt = [p for n, p, _ in segments if n == "wrist_preclose_align"][-1]
            t_rel = chess_transfer._pinch_rel_square_mm(tgt, src, bcal)
            st = arm.read_state()
            a_rel = chess_transfer._pinch_rel_square_mm(st.positions, src, bcal)
            align_track_errors.append((a_rel[0] - t_rel[0], a_rel[1] - t_rel[1], a_rel[2] - t_rel[2]))
            align_joint_tick_errors.append({
                j: int(st.raw[j]) - poses.user_to_raw(j, float(tgt[j]), cal)
                for j in poses.JOINTS[:5]
            })
        return res

    arm.move_trajectory = _spy_move  # type: ignore[method-assign]
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq=src,
            to_sq=dst,
            observer=_StubOverhead(src_obs_mm),
            wrist_observer=_StubWrist(src, bcal, pawn_true),
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True
    assert receipt["stage"] == "completed"
    assert receipt["state"]["awake"] is False
    assert all(int(v) == 0 for v in receipt["state"]["torque_enabled"].values())

    pa = receipt["pickup_alignment"]
    assert pa["converged"] is True
    assert pa["final_error_mm"] <= chess_transfer.GUIDED_PRECLOSE_TOL_MM
    assert recorded_trim_calls
    for call in recorded_trim_calls:
        assert "wrist_preclose_backlash_windup" in call["trim_phases"]
        assert "wrist_preclose_align" in call["trim_phases"]
        assert "wrist_preclose_align" not in call["precise_trim_phases"]
        assert "wrist_preclose_align" in call["trim_approach_keys"]
    for step in pa["steps"]:
        if step["backlash_windup"]["used"]:
            assert step["backlash_windup"]["z_lift_mm"] <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    # Tracking error on wrist_preclose_align stays tightly bounded (original <= 0.45 mm XY, <= 0.8 mm Z,
    # PLUS every arm joint within +/-1 raw tick and no ~1.5 mm rank drop or -3 mm Z collapse).
    for j_errs in align_joint_tick_errors:
        assert all(abs(e) <= 1 for e in j_errs.values()), f"Joint exceeded tol_ticks=1: {j_errs}"
    for df_e, dr_e, dz_e in align_track_errors:
        assert math.hypot(df_e, dr_e) <= 0.45, f"Excessive XY tracking error: {(df_e, dr_e, dz_e)}"
        assert abs(dz_e) <= 0.8, f"Excessive Z tracking error: {(df_e, dr_e, dz_e)}"


@pytest.mark.parametrize(
    "mode,expected_stop",
    [
        ("jam", "no_measured_progress"),
        ("diverge", "diverged"),
        ("tol_boundary", "no_measured_progress"),
    ],
)
def test_preclose_safety_guards_remain_fail_closed_and_park_safely(
    tmp_path: Path, mode: str, expected_stop: str
) -> None:
    """No-progress abort, divergence abort, 1.5 mm tolerance, and safe retreat stay strictly enforced."""
    cal = poses.load_calibration()
    bcal = board_calibration.load_board_calibration()
    bus = _AsymmetricGravityLagBus(cal)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()

    orig_move = arm.move_trajectory

    def _maybe_jam(segments: Any, **kwargs: Any) -> dict[str, Any]:
        names = [n for n, _, _ in segments]
        if mode == "jam" and "wrist_preclose_align" in names:
            bus.frozen = True
        res = orig_move(segments, **kwargs)
        if mode == "jam" and "wrist_preclose_align" in names:
            bus.frozen = False
        return res

    arm.move_trajectory = _maybe_jam  # type: ignore[method-assign]
    wobs = _StubWrist(
        "F1",
        bcal,
        pawn_true_mm=(-3.2, 1.2),
        diverge_after_first=(mode == "diverge"),
        constant_err_mm=(1.58, 0.0) if mode == "tol_boundary" else None,
    )
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="F1",
            to_sq="D1",
            observer=_StubOverhead((3.915, 1.864)),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is False
    assert receipt["aborted"] is True
    assert receipt["stage"] == "wrist_preclose_align"
    assert receipt["error"] == "unconfirmed_wrist_correction"
    pa = receipt["pickup_alignment"]
    assert pa["converged"] is False
    assert pa["stop_reason"] == expected_stop
    assert pa["safe_retreat_ok"] is True
    assert receipt["state"]["awake"] is False
    assert all(int(v) == 0 for v in receipt["state"]["torque_enabled"].values())


class _StickSlipAsymmetricLagBus(MockArmBus):
    """Calibrated STS3215 stick-slip + asymmetric gravity droop bus fitted to live traces.

    Models static breakaway > kinetic holding lag (creating the empirical 3-4 tick minimum slip
    quantum from rest) plus asymmetric upward breakaway (-41/-32) vs downward gravity droop (-7/-2).
    """

    def __init__(
        self,
        cal: dict[str, poses.JointCalibration],
        *,
        lift_down_droop: int = 7,
        elbow_down_droop: int = 2,
    ) -> None:
        super().__init__()
        self.calibration = cal
        self.lift_down_droop = int(lift_down_droop)
        self.elbow_down_droop = int(elbow_down_droop)
        self.breakaway_pos = {"shoulder_pan": 9, "wrist_flex": 11, "wrist_roll": 8}
        self.breakaway_neg = {
            "shoulder_pan": 9,
            "shoulder_lift": 41,
            "elbow_flex": 32,
            "wrist_flex": 11,
            "wrist_roll": 8,
        }
        self.kinetic_pos = {"shoulder_pan": 6, "wrist_flex": 7, "wrist_roll": 5}
        self.kinetic_neg = {
            "shoulder_pan": 5,
            "shoulder_lift": 39,
            "elbow_flex": 29,
            "wrist_flex": 7,
            "wrist_roll": 4,
        }
        self.moving_dir: dict[str, int] = {j: 0 for j in poses.JOINTS[:5]}

    def read_positions_raw(self) -> dict[str, int]:
        with self._lock:
            for j in self.moving_dir:
                self.moving_dir[j] = 0
        return super().read_positions_raw()

    def write_goal_raw(self, raw_targets: dict[str, int]) -> None:
        with self._lock:
            for j, raw_val in raw_targets.items():
                cal = self.calibration[j]
                cmd = max(cal.range_min, min(cal.range_max, int(raw_val)))
                self.goal_raw[j] = cmd
                if self.torque_enabled.get(j, 0) != 1 or self.torque_limit.get(j, 0) <= 0:
                    continue
                if j == "gripper":
                    pawn_stop_raw = poses.user_to_raw("gripper", 6.63, self.calibration)
                    if cmd < pawn_stop_raw and self.positions_raw[j] >= pawn_stop_raw:
                        self.positions_raw[j] = pawn_stop_raw
                    else:
                        self.positions_raw[j] = cmd
                    continue
                cur = int(self.positions_raw[j])
                if j in ("shoulder_lift", "elbow_flex"):
                    droop = self.lift_down_droop if j == "shoulder_lift" else self.elbow_down_droop
                    up_thresh = self.kinetic_neg[j] if self.moving_dir[j] == -1 else self.breakaway_neg[j]
                    if cmd <= cur - up_thresh:
                        new_pos = cmd + self.kinetic_neg[j]
                        self.moving_dir[j] = -1
                    elif cmd + droop > cur:
                        new_pos = cmd + droop
                        self.moving_dir[j] = 1
                    else:
                        new_pos = cur
                        self.moving_dir[j] = 0
                else:
                    p_thresh = self.kinetic_pos[j] if self.moving_dir[j] == 1 else self.breakaway_pos[j]
                    n_thresh = self.kinetic_neg[j] if self.moving_dir[j] == -1 else self.breakaway_neg[j]
                    if cmd >= cur + p_thresh:
                        new_pos = cmd - self.kinetic_pos[j]
                        self.moving_dir[j] = 1
                    elif cmd <= cur - n_thresh:
                        new_pos = cmd + self.kinetic_neg[j]
                        self.moving_dir[j] = -1
                    else:
                        new_pos = cur
                        self.moving_dir[j] = 0
                self.positions_raw[j] = max(cal.range_min, min(cal.range_max, int(new_pos)))


def test_snapshot_fresh_hover_trim_bias_rejects_stale_inconsistent_and_upward_climb_bias() -> None:
    """Fresh hover bias snapshot accepts valid downward hover trim and rejects stale/upward-climb bias."""
    cal = poses.load_calibration()
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()
    hover = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.046, gripper_pct=24.0, df_mm=-1.0, dr_mm=0.5, board_cal=bcal),
        bcal,
        limits,
    )
    fresh_5 = {j: float(hover[j]) for j in poses.JOINTS[:5]}
    good_bias = {"shoulder_pan": 5, "shoulder_lift": -7, "elbow_flex": -2, "wrist_flex": -8, "wrist_roll": 4}
    good_cmd = {j: poses.user_to_raw(j, hover[j], cal) + good_bias[j] for j in poses.JOINTS[:5]}

    arm_ok = _Obs(_last_trim_arm_targets=fresh_5, _last_trim_bias_raw=good_bias, _last_trim_cmd_raw=good_cmd)
    assert chess_transfer._snapshot_fresh_hover_trim_bias(arm_ok, hover, cal) == good_bias

    # Rejects upward-climb shoulder_lift bias (e.g. -39 from windup or Z-lift reacquire).
    upward_bias = dict(good_bias, shoulder_lift=-39, elbow_flex=-29)
    arm_up = _Obs(_last_trim_arm_targets=fresh_5, _last_trim_bias_raw=upward_bias)
    assert chess_transfer._snapshot_fresh_hover_trim_bias(arm_up, hover, cal) is None

    # On rank-2 descend_approach (downward shoulder_lift=-7, upward elbow_flex=-29), preserves
    # downward shoulder_lift and friction biases while zeroing upward-climb elbow_flex bias.
    rank2_bias = dict(good_bias, shoulder_lift=-7, elbow_flex=-29)
    arm_r2 = _Obs(_last_trim_arm_targets=fresh_5, _last_trim_bias_raw=rank2_bias)
    snap_r2 = chess_transfer._snapshot_fresh_hover_trim_bias(arm_r2, hover, cal)
    assert snap_r2 is not None
    assert snap_r2["shoulder_lift"] == -7
    assert snap_r2["elbow_flex"] == 0

    # Rejects stale target mismatch.
    stale_targets = dict(fresh_5, shoulder_pan=fresh_5["shoulder_pan"] + 0.5)
    arm_stale = _Obs(_last_trim_arm_targets=stale_targets, _last_trim_bias_raw=good_bias)
    assert chess_transfer._snapshot_fresh_hover_trim_bias(arm_stale, hover, cal) is None

    # Rejects inconsistent cached command.
    bad_cmd = dict(good_cmd, wrist_flex=good_cmd["wrist_flex"] + 10)
    arm_bad_cmd = _Obs(_last_trim_arm_targets=fresh_5, _last_trim_bias_raw=good_bias, _last_trim_cmd_raw=bad_cmd)
    assert chess_transfer._snapshot_fresh_hover_trim_bias(arm_bad_cmd, hover, cal) is None


def test_build_preclose_trim_approach_directional_sign_and_post_bias_path_checks() -> None:
    """Validates directional bias sign filtering and fail-safe neutral fallback on every post-bias violation."""
    cal = poses.load_calibration()
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()

    target = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.046, gripper_pct=24.0, df_mm=-2.0, dr_mm=0.5, board_cal=bcal),
        bcal,
        limits,
    )
    a_df, a_dr, _ = chess_transfer._pinch_rel_square_mm(target, "F1", bcal)
    neutral = {j: float(target[j]) for j in poses.JOINTS[:5]}

    # Start pose strictly above target on lift/elbow, opposite pan/roll/wrist signs.
    start_same_dir = dict(
        target,
        shoulder_pan=target["shoulder_pan"] - 1.0,
        shoulder_lift=target["shoulder_lift"] - 0.8,
        elbow_flex=target["elbow_flex"] - 0.8,
        wrist_flex=target["wrist_flex"] + 1.6,
        wrist_roll=target["wrist_roll"] - 1.0,
    )
    hover_bias = {"shoulder_pan": 6, "shoulder_lift": -7, "elbow_flex": -2, "wrist_flex": -8, "wrist_roll": 5}
    app_ok, meta_ok = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_align",
        start_same_dir,
        target,
        hover_bias,
        approach_z_m=0.046,
        align_df_mm=a_df,
        align_dr_mm=a_dr,
        neighbors_mm=None,
        cal=cal,
        board_cal=bcal,
        limits=limits,
    )
    assert meta_ok["applied"] is True
    assert meta_ok["reason"] == "validated"
    assert meta_ok["bias_ticks"] == {
        "shoulder_pan": 6,
        "shoulder_lift": -7,
        "elbow_flex": -2,
        "wrist_flex": -7,
        "wrist_roll": 5,
    }
    assert meta_ok["min_tip_z_mm"] >= chess_transfer.GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM
    assert app_ok != neutral

    # Reversing friction joints (+pan, -wrist, +roll vs opposite hover bias) MUST reset friction bias to 0.
    rev_bias = {"shoulder_pan": -6, "shoulder_lift": -7, "elbow_flex": -2, "wrist_flex": 8, "wrist_roll": -5}
    _app_rev, meta_rev = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_align",
        start_same_dir,
        target,
        rev_bias,
        approach_z_m=0.046,
        align_df_mm=a_df,
        align_dr_mm=a_dr,
        neighbors_mm=None,
        cal=cal,
        board_cal=bcal,
        limits=limits,
    )
    assert meta_rev["applied"] is True
    assert meta_rev["bias_ticks"]["shoulder_pan"] == 0
    assert meta_rev["bias_ticks"]["wrist_flex"] == 0
    assert meta_rev["bias_ticks"]["wrist_roll"] == 0
    assert meta_rev["bias_ticks"]["shoulder_lift"] == -7

    # Post-bias check 1: joint limit violation -> falls back to neutral.
    tight_limits = {j: dict(v) for j, v in limits.items()}
    tight_limits["shoulder_lift"]["min"] = target["shoulder_lift"] - 0.05
    app_lim, meta_lim = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_align",
        start_same_dir,
        target,
        hover_bias,
        approach_z_m=0.046,
        align_df_mm=a_df,
        align_dr_mm=a_dr,
        neighbors_mm=None,
        cal=cal,
        board_cal=bcal,
        limits=tight_limits,
    )
    assert app_lim == pytest.approx(neutral)
    assert meta_lim["applied"] is False
    assert meta_lim["reason"] == "joint_limit_exceeded:shoulder_lift"

    # Post-bias check 2: excessive tilt (> 2.5 deg) -> falls back to neutral.
    tilt_bias = {"shoulder_pan": 0, "shoulder_lift": -15, "elbow_flex": -12, "wrist_flex": -7, "wrist_roll": 0}
    app_tilt, meta_tilt = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_align",
        start_same_dir,
        target,
        tilt_bias,
        approach_z_m=0.046,
        align_df_mm=a_df,
        align_dr_mm=a_dr,
        neighbors_mm=None,
        cal=cal,
        board_cal=bcal,
        limits=limits,
    )
    assert app_tilt == pytest.approx(neutral)
    assert meta_tilt["applied"] is False
    assert "tilt" in meta_tilt["reason"]

    # Post-bias check 3: Z command offset > 5.0 mm (even with tilt <= 2.5 deg) -> falls back to neutral.
    start_wrist_pos = dict(start_same_dir, wrist_flex=target["wrist_flex"] - 1.6)
    z_bias = {"shoulder_pan": 0, "shoulder_lift": -15, "elbow_flex": -12, "wrist_flex": 7, "wrist_roll": 0}
    app_z, meta_z = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_align",
        start_wrist_pos,
        target,
        z_bias,
        approach_z_m=0.046,
        align_df_mm=a_df,
        align_dr_mm=a_dr,
        neighbors_mm=None,
        cal=cal,
        board_cal=bcal,
        limits=limits,
    )
    assert app_z == pytest.approx(neutral)
    assert meta_z["applied"] is False
    assert meta_z["reason"] == "post_bias_z_bound_exceeded"

    # Post-bias check 4: board-plane 5.0 mm excursion violation -> falls back to neutral.
    app_exc, meta_exc = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_backlash_windup",
        start_same_dir,
        target,
        hover_bias,
        approach_z_m=0.046,
        align_df_mm=a_df - 4.8,
        align_dr_mm=a_dr,
        neighbors_mm=None,
        cal=cal,
        board_cal=bcal,
        limits=limits,
    )
    assert app_exc == pytest.approx(neutral)
    assert meta_exc["applied"] is False
    assert meta_exc["reason"] == "post_bias_board_excursion_exceeded"

    # Post-bias check 5: neighbor collision risk -> falls back to neutral.
    # Place G1 neighbor 15.5 mm in +file from target (safe >= 15.0 mm at target); +6 tick pan bias
    # shifts +1.77 mm toward G1, dropping clearance below MIN_NEIGHBOR_COLLISION_MM (15.0 mm).
    nb_g1_df = round(a_df + 15.5 - bcal.pitch_file_mm, 3)
    assert not chess_transfer._evaluate_neighbor_clearance("F1", a_df, a_dr, {"G1": [nb_g1_df, a_dr]}, bcal)["collision_risk"]
    pan_only_bias = {"shoulder_pan": 6, "shoulder_lift": 0, "elbow_flex": 0, "wrist_flex": 0, "wrist_roll": 0}
    app_nb, meta_nb = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_align",
        start_same_dir,
        target,
        pan_only_bias,
        approach_z_m=0.046,
        align_df_mm=a_df,
        align_dr_mm=a_dr,
        neighbors_mm={"G1": [nb_g1_df, a_dr]},
        cal=cal,
        board_cal=bcal,
        limits=limits,
    )
    assert app_nb == pytest.approx(neutral)
    assert meta_nb["applied"] is False
    assert "neighbor_collision_risk" in meta_nb["reason"]

    # Post-bias check 6: low dense swept jaw-tip clearance (< 20 mm) -> falls back to neutral.
    low_target = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.014, gripper_pct=24.0, df_mm=-2.0, dr_mm=0.5, board_cal=bcal),
        bcal,
        limits,
    )
    low_start = dict(low_target, shoulder_lift=low_target["shoulder_lift"] - 0.5, elbow_flex=low_target["elbow_flex"] - 0.5)
    app_tip, meta_tip = chess_transfer._build_preclose_trim_approach(
        "F1",
        "wrist_preclose_align",
        low_start,
        low_target,
        {"shoulder_pan": 0, "shoulder_lift": -7, "elbow_flex": -2, "wrist_flex": 0, "wrist_roll": 0},
        approach_z_m=0.014,
        align_df_mm=a_df,
        align_dr_mm=a_dr,
        neighbors_mm=None,
        cal=cal,
        board_cal=bcal,
        limits=limits,
    )
    assert app_tip == pytest.approx({j: float(low_target[j]) for j in poses.JOINTS[:5]})
    assert meta_tip["applied"] is False
    assert meta_tip["reason"] == "post_bias_tip_clearance_too_low"


@pytest.mark.parametrize(
    "src,dst,src_obs_mm,init_err_mm,profile",
    [
        ("F1", "D1", (3.407, 3.268), (1.997, 0.324), "pawn-first-rank-1218-v2"),   # Q/M 20:35 exact +file/+rank err
        ("F1", "D1", (2.000, 1.500), (-2.200, -1.600), "pawn-first-rank-1218-v2"), # F1->D1 opposite sign (-err -> +step)
        ("D1", "F1", (2.133, 2.403), (2.398, 2.656), "pawn-first-rank-1218-v2"),   # D1->F1 reverse route (+err -> -step)
        ("D1", "F1", (1.200, 1.100), (-2.500, -2.100), "pawn-first-rank-1218-v2"), # D1->F1 opposite sign (-err -> +step)
        ("C1", "D1", (0.500, 0.500), (2.600, -1.800), None),                       # C1->D1 approach_sign_f=-1 (+df, -dr)
        ("C1", "D1", (0.500, 0.500), (-2.600, 1.800), None),                       # C1->D1 approach_sign_f=-1 (-df, +dr)
        ("D2", "D1", (-2.000, -1.500), (-1.912, 1.954), None),                     # D2->D1 2nd rank (-df, +dr)
        ("D2", "D1", (1.500, 1.500), (2.200, -1.900), None),                       # D2->D1 2nd rank (+df, -dr)
    ],
)
def test_stick_slip_and_reverse_bias_regression_both_directions_and_both_signs(
    tmp_path: Path,
    src: str,
    dst: str,
    src_obs_mm: tuple[float, float],
    init_err_mm: tuple[float, float],
    profile: str | None,
) -> None:
    """Calibrated stick-slip + asymmetric-gravity bus converges in both directions and both error signs."""
    cal = poses.load_calibration()
    bcal = board_calibration.load_board_calibration()
    wcal = wrist_observer.load_wrist_calibration()
    bias = [0.0, 0.0]
    if profile is not None:
        prof = chess_transfer._release_profile_for_route(profile, src, dst, bcal.calibration_id, wcal.calibration_id)
        bias = prof["pickup_approach_mm"]
    pawn_true = (src_obs_mm[0] + bias[0] - init_err_mm[0], src_obs_mm[1] + bias[1] - init_err_mm[1])

    bus = _StickSlipAsymmetricLagBus(cal)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq=src,
            to_sq=dst,
            observer=_StubOverhead(src_obs_mm),
            wrist_observer=_StubWrist(src, bcal, pawn_true),
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile=profile,
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True, receipt.get("error")
    assert receipt["stage"] == "completed"
    pa = receipt["pickup_alignment"]
    assert pa["converged"] is True
    assert pa["final_error_mm"] <= chess_transfer.GUIDED_PRECLOSE_TOL_MM
    assert pa["steps_executed"] >= 1
    for step in pa["steps"]:
        assert step["start_basis"] == "measured_encoder_trimmed"
        assert step["planned_travel_mm"] == pytest.approx(step["commanded_step_mm"], abs=0.01)
        if step["backlash_windup"]["used"]:
            assert step["backlash_windup"]["z_lift_mm"] <= chess_transfer.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
        assert "align" in step["trim_approach"]
        assert step["trim_approach"]["align"]["applied"] is True
    assert receipt["state"]["awake"] is False
    assert all(int(v) == 0 for v in receipt["state"]["torque_enabled"].values())


@pytest.mark.parametrize("inject_offset_pan_ticks", [-5, 5])
def test_measured_start_basis_prevents_overshoot_truncation_and_residual_double_count(
    tmp_path: Path, inject_offset_pan_ticks: int
) -> None:
    """Even if descend_approach settles +/-5 ticks off plan, planned_travel matches commanded_step_mm."""
    cal = poses.load_calibration()
    bcal = board_calibration.load_board_calibration()
    wcal = wrist_observer.load_wrist_calibration()
    prof = chess_transfer._release_profile_for_route(
        "pawn-first-rank-1218-v2", "F1", "D1", bcal.calibration_id, wcal.calibration_id
    )
    bias = prof["pickup_approach_mm"]
    src_obs_mm = (3.407, 3.268)
    pawn_true = (src_obs_mm[0] + bias[0] - 2.0, src_obs_mm[1] + bias[1] - 0.3)

    bus = _StickSlipAsymmetricLagBus(cal)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    orig_move = arm.move_trajectory
    injected = {"done": False}

    def _inject_after_descend(segments: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_move(segments, **kwargs)
        if not injected["done"] and any(n == "descend_approach" for n, _, _ in segments):
            injected["done"] = True
            with bus._lock:
                bus.positions_raw["shoulder_pan"] += inject_offset_pan_ticks
        return res

    arm.move_trajectory = _inject_after_descend  # type: ignore[method-assign]
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="F1",
            to_sq="D1",
            observer=_StubOverhead(src_obs_mm),
            wrist_observer=_StubWrist("F1", bcal, pawn_true),
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True
    step1 = receipt["pickup_alignment"]["steps"][0]
    assert step1["start_basis"] == "measured_encoder_trimmed"
    assert abs(step1["previous_target_mm"][0] - step1["measured_before_mm"][0]) >= 0.6
    # Planned travel must match the visual commanded step (never truncated or inflated by previous-measured).
    assert step1["planned_travel_mm"] == pytest.approx(step1["commanded_step_mm"], abs=0.01)


def test_tol0_reverse_bias_triggers_stick_slip_while_directional_trim_approach_settles_cleanly(
    tmp_path: Path,
) -> None:
    """Direct bus comparison: legacy reverse-bias + tol_ticks=0 snaps wrist_flex; directional trim_approach + tol_ticks=1 does not."""
    cal = poses.load_calibration()
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()
    before = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.046, gripper_pct=24.0, df_mm=-0.62, dr_mm=2.45, board_cal=bcal),
        bcal,
        limits,
    )
    aligned = chess_transfer.align_pose_yaw(
        chess_transfer.solve_square_ik("F1", z_offset_m=0.046, seed_deg=before, gripper_pct=24.0, df_mm=-1.82, dr_mm=2.25, board_cal=bcal),
        bcal,
        limits,
    )
    wind, _axes, _eff, _wz = chess_transfer._plan_preclose_windup_pose(
        "F1",
        aligned,
        before,
        approach_z_m=0.046,
        approach_sign_f=1.0,
        approach_sign_yaw=1.0,
        need_windup_f=True,
        need_windup_r=True,
        need_windup_yaw=False,
        base_takeup_mm=chess_transfer.GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM,
        prev_stalled_yaw=False,
        neighbors_mm=None,
        board_cal=bcal,
        limits=limits,
    )
    assert wind is not None
    a_df, a_dr, _ = chess_transfer._pinch_rel_square_mm(aligned, "F1", bcal)

    # Legacy path (no trim_approach, precise_trim_phases={"wrist_preclose_align"}):
    # carries windup's upward -39/-29 gravity bias into downward align and triggers stick-slip chasing.
    bus_old = _StickSlipAsymmetricLagBus(cal)
    arm_old = SO101Arm(bus=bus_old, telemetry_root=tmp_path / "old")
    arm_old.connect()
    try:
        arm_old.wake(torque_ramp_s=0.0)
        pre = chess_transfer.solve_square_ik("F1", z_offset_m=0.085, gripper_pct=24.0, df_mm=-0.62, dr_mm=2.45, board_cal=bcal)
        arm_old.move_trajectory(
            [("pre_grasp_open", pre, 0.04), ("descend_approach", before, 0.04)],
            record=False,
            hold_end=True,
            trim_phases={"pre_grasp_open", "descend_approach"},
            precise_trim_phases={"descend_approach"},
            trim_settle_s=0.0,
        )
        old_res = arm_old.move_trajectory(
            [
                ("wrist_preclose_backlash_windup", wind, 0.04),
                ("wrist_preclose_align", aligned, 0.04),
            ],
            record=True,
            hold_end=True,
            trim_phases={"wrist_preclose_backlash_windup", "wrist_preclose_align"},
            precise_trim_phases={"wrist_preclose_align"},
            trim_settle_s=0.0,
        )
        assert old_res["ok"] is True
        import json as _json
        old_events = [
            _json.loads(line)
            for line in (Path(old_res["telemetry_path"]).with_name("goal_events.jsonl")).read_text().splitlines()
            if line.strip()
        ]
        old_align_segs = [
            e for e in old_events if e.get("phase") == "wrist_preclose_align" and e.get("kind") == "segment_start"
        ]
        # Verify legacy carried windup's upward gravity bias (-39/-29) into downward align interpolation!
        assert old_align_segs
        want_lift_raw = poses.user_to_raw("shoulder_lift", aligned["shoulder_lift"], cal)
        old_carried_lift_bias = int(old_align_segs[-1]["goal_raw"]["shoulder_lift"]) - want_lift_raw
        assert old_carried_lift_bias <= -35
        old_align_trims = [
            e for e in old_events if e.get("phase") == "wrist_preclose_align" and e.get("kind") == "goal" and e.get("stage") == "trim"
        ]
        assert len(old_align_trims) >= 3  # Burns multiple trim passes unwinding poisoned upward windup bias
    finally:
        arm_old.disconnect()

    # New path: 5-joint arm-only segments + directional trim_approach + tol_ticks=1
    bus_new = _StickSlipAsymmetricLagBus(cal)
    arm_new = SO101Arm(bus=bus_new, telemetry_root=tmp_path / "new")
    arm_new.connect()
    try:
        arm_new.wake(torque_ramp_s=0.0)
        arm_new.move_trajectory(
            [("pre_grasp_open", pre, 0.04), ("descend_approach", before, 0.04)],
            record=False,
            hold_end=True,
            trim_phases={"pre_grasp_open", "descend_approach"},
            trim_settle_s=0.0,
        )
        fresh_bias = chess_transfer._snapshot_fresh_hover_trim_bias(arm_new, before, cal)
        assert fresh_bias is not None
        wind_app, _ = chess_transfer._build_preclose_trim_approach(
            "F1", "wrist_preclose_backlash_windup", before, wind, fresh_bias,
            approach_z_m=0.046, align_df_mm=a_df, align_dr_mm=a_dr,
            neighbors_mm=None, cal=cal, board_cal=bcal, limits=limits,
        )
        align_app, align_meta = chess_transfer._build_preclose_trim_approach(
            "F1", "wrist_preclose_align", wind, aligned, fresh_bias,
            approach_z_m=0.046, align_df_mm=a_df, align_dr_mm=a_dr,
            neighbors_mm=None, cal=cal, board_cal=bcal, limits=limits,
        )
        assert align_meta["applied"] is True
        res = arm_new.move_trajectory(
            [
                ("wrist_preclose_backlash_windup", {j: float(wind[j]) for j in poses.JOINTS[:5]}, 0.04),
                ("wrist_preclose_align", {j: float(aligned[j]) for j in poses.JOINTS[:5]}, 0.04),
            ],
            record=True,
            hold_end=True,
            trim_phases={"wrist_preclose_backlash_windup", "wrist_preclose_align"},
            trim_approach={"wrist_preclose_backlash_windup": wind_app, "wrist_preclose_align": align_app},
            trim_settle_s=0.0,
        )
        assert res["ok"] is True
        raw_after = bus_new.read_positions_raw()
        for j in poses.JOINTS[:5]:
            want = poses.user_to_raw(j, aligned[j], cal)
            assert abs(raw_after[j] - want) <= 1, f"{j} settled off target: {raw_after[j]} vs {want}"
        new_events = [
            _json.loads(line)
            for line in (Path(res["telemetry_path"]).with_name("goal_events.jsonl")).read_text().splitlines()
            if line.strip()
        ]
        new_align_segs = [
            e for e in new_events if e.get("phase") == "wrist_preclose_align" and e.get("kind") == "segment_start"
        ]
        assert new_align_segs
        new_carried_lift_bias = int(new_align_segs[-1]["goal_raw"]["shoulder_lift"]) - want_lift_raw
        assert -12 <= new_carried_lift_bias <= 0  # Fresh downward gravity hold, NOT windup's -39!
        new_align_trims = [
            e for e in new_events if e.get("phase") == "wrist_preclose_align" and e.get("kind") == "goal" and e.get("stage") == "trim"
        ]
        assert len(new_align_trims) < len(old_align_trims)
    finally:
        arm_new.disconnect()

    # Neutral fallback path (hover_bias=None): neutral trim_approach MUST override windup's -39/-29
    # trim with exact 0-tick bias (never reapplying windup trim into wrist_preclose_align!).
    bus_neut = _StickSlipAsymmetricLagBus(cal)
    arm_neut = SO101Arm(bus=bus_neut, telemetry_root=tmp_path / "neutral")
    arm_neut.connect()
    try:
        arm_neut.wake(torque_ramp_s=0.0)
        arm_neut.move_trajectory(
            [("pre_grasp_open", pre, 0.04), ("descend_approach", before, 0.04)],
            record=False,
            hold_end=True,
            trim_phases={"pre_grasp_open", "descend_approach"},
            trim_settle_s=0.0,
        )
        wind_neut, wind_neut_meta = chess_transfer._build_preclose_trim_approach(
            "F1", "wrist_preclose_backlash_windup", before, wind, None,
            approach_z_m=0.046, align_df_mm=a_df, align_dr_mm=a_dr,
            neighbors_mm=None, cal=cal, board_cal=bcal, limits=limits,
        )
        align_neut, align_neut_meta = chess_transfer._build_preclose_trim_approach(
            "F1", "wrist_preclose_align", wind, aligned, None,
            approach_z_m=0.046, align_df_mm=a_df, align_dr_mm=a_dr,
            neighbors_mm=None, cal=cal, board_cal=bcal, limits=limits,
        )
        assert wind_neut_meta["applied"] is False and align_neut_meta["applied"] is False
        res_neut = arm_neut.move_trajectory(
            [
                ("wrist_preclose_backlash_windup", {j: float(wind[j]) for j in poses.JOINTS[:5]}, 0.04),
                ("wrist_preclose_align", {j: float(aligned[j]) for j in poses.JOINTS[:5]}, 0.04),
            ],
            record=True,
            hold_end=True,
            trim_phases={"wrist_preclose_backlash_windup", "wrist_preclose_align"},
            trim_approach={"wrist_preclose_backlash_windup": wind_neut, "wrist_preclose_align": align_neut},
            trim_settle_s=0.0,
        )
        assert res_neut["ok"] is True
        neut_events = [
            _json.loads(line)
            for line in (Path(res_neut["telemetry_path"]).with_name("goal_events.jsonl")).read_text().splitlines()
            if line.strip()
        ]
        neut_align_segs = [
            e for e in neut_events if e.get("phase") == "wrist_preclose_align" and e.get("kind") == "segment_start"
        ]
        assert neut_align_segs
        for j in poses.JOINTS[:5]:
            want_j = poses.user_to_raw(j, aligned[j], cal)
            assert int(neut_align_segs[-1]["goal_raw"][j]) == want_j, f"Neutral trim_approach leaked windup bias on {j}"
    finally:
        arm_neut.disconnect()


def test_failed_post_align_snapshot_invalidates_stale_hover_bias_on_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If fresh hover snapshot returns None after step 1, step 2 must NOT reuse step 1's stale hover bias."""
    cal = poses.load_calibration()
    bcal = board_calibration.load_board_calibration()
    wcal = wrist_observer.load_wrist_calibration()
    prof = chess_transfer._release_profile_for_route(
        "pawn-first-rank-1218-v2", "F1", "D1", bcal.calibration_id, wcal.calibration_id
    )
    bias = prof["pickup_approach_mm"]
    src_obs_mm = (3.915, 1.864)
    pawn_true = (src_obs_mm[0] + bias[0] - 3.9, src_obs_mm[1] + bias[1] + 0.282)

    orig_snap = chess_transfer._snapshot_fresh_hover_trim_bias
    snap_calls = {"n": 0}

    def _invalidate_after_step1(arm_inst: Any, expected_pose: Any, cal_arg: Any):
        snap_calls["n"] += 1
        if snap_calls["n"] == 2:
            return None  # Simulate failed/stale snapshot right after step 1 alignment
        return orig_snap(arm_inst, expected_pose, cal_arg)

    monkeypatch.setattr(chess_transfer, "_snapshot_fresh_hover_trim_bias", _invalidate_after_step1)

    bus = _StickSlipAsymmetricLagBus(cal)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="F1",
            to_sq="D1",
            observer=_StubOverhead(src_obs_mm),
            wrist_observer=_StubWrist("F1", bcal, pawn_true),
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    steps = receipt["pickup_alignment"]["steps"]
    assert len(steps) >= 2
    assert steps[0]["trim_approach"]["align"]["applied"] is True
    assert steps[1]["trim_approach"]["align"]["applied"] is False
    assert steps[1]["trim_approach"]["align"]["reason"] == "no_fresh_hover_bias"
    assert all(v == 0 for v in steps[1]["trim_approach"]["align"]["bias_ticks"].values())
