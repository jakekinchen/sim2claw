"""Targeted regression & accuracy tests for Lane 10 SO-101 control fixes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import pytest

from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.board_calibration import BoardCalibration, load_board_calibration
from sim2claw.control.board_observer import InHandOffsetMeasurement, PawnObservation
from sim2claw.control.chess_transfer import (
    IK_APPROACH_Z_M,
    IK_PLACE_Z_M,
    MAX_KINEMATIC_FALLBACK_COMP_MM,
    kinematic_held_pinch_shift_mm,
    run_observed_transfer,
    solve_square_ik,
)
from sim2claw.control.poses import JOINTS, load_calibration, pose_raw_to_user, user_to_raw
from sim2claw.control import wrist_observer as wrist_obs_mod
from sim2claw.control.wrist_observer import WristAlignmentResult, WristCalibration, WristObserver


def _synthetic_board_cal() -> BoardCalibration:
    return load_board_calibration()


def _synthetic_wrist_cal() -> WristCalibration:
    return WristCalibration(
        calibration_id="lane10_unit_wrist_cal",
        pre_fk_z_ref_mm=40.0,
        pre_ku_dz_px_per_mm=3.32,
        pre_kv_dz_px_per_mm=-0.97,
        pre_max_correction_mm=6.0,
        pre_deadband_mm=0.35,
    )


class _LaggingArmBus(MockArmBus):
    """MockArmBus with constant gravity-like tracking lag on arm joints (JOINTS[:5])."""

    def __init__(self, lag_raw: Mapping[str, int]) -> None:
        super().__init__()
        self.lag_raw = {j: int(lag_raw.get(j, 0)) for j in JOINTS}
        self.goal_writes: list[dict[str, int]] = []

    def write_goal_raw(self, goals: Mapping[str, int]) -> None:
        self.goal_writes.append({k: int(v) for k, v in goals.items()})
        with self._lock:
            for j, val in goals.items():
                clamped = max(0, min(4095, int(val)))
                self.goal_raw[j] = clamped
                if self.torque_enabled.get(j, 0) == 1 and self.torque_limit.get(j, 0) > 0:
                    lagged = max(0, min(4095, clamped + self.lag_raw[j]))
                    self.positions_raw[j] = lagged


class _DummyObserver:
    def __init__(
        self,
        *,
        in_hand_ok: bool = False,
        in_hand_df: float = 0.0,
        in_hand_dr: float = 0.0,
    ) -> None:
        self._in_hand_ok = in_hand_ok
        self._in_hand_df = in_hand_df
        self._in_hand_dr = in_hand_dr
        self._shared_stream = None

    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]:
        del save_dir
        return {"ok": True}

    def observe_pawn_for_transfer(
        self, from_sq: str, to_sq: str, *, max_attempts: int = 3, save_dir: Path | None = None
    ) -> tuple[PawnObservation, PawnObservation]:
        del max_attempts, save_dir
        return (
            PawnObservation(
                ok=True, square=from_sq, status="occupied", reason="ok",
                df_mm=0.0, dr_mm=0.0, uncertainty_mm=0.5, attempts=1,
                reacquired=False, source="unit_test", grid_rmse_mm=0.5,
                foot_refined=True, neighbors_mm={},
            ),
            PawnObservation(
                ok=True, square=to_sq, status="empty", reason="ok",
                df_mm=None, dr_mm=None, uncertainty_mm=0.5, attempts=1,
                reacquired=False, source="unit_test", grid_rmse_mm=0.5,
                foot_refined=False, neighbors_mm={},
            ),
        )

    def measure_in_hand_offset(
        self, *, target_sq: str, fk_pinch_board_mm: Any, z_base_mm: float = 15.0,
        reference: Any = None, save_dir: Path | None = None,
    ) -> InHandOffsetMeasurement:
        del target_sq, fk_pinch_board_mm, z_base_mm, reference, save_dir
        if not self._in_hand_ok:
            return InHandOffsetMeasurement(
                ok=False, reason="simulated_unavailable",
                held_df_mm=0.0, held_dr_mm=0.0, uncertainty_mm=99.0,
                pawn_detected=False, clamped=False,
            )
        return InHandOffsetMeasurement(
            ok=True, reason="visual_ok",
            held_df_mm=self._in_hand_df, held_dr_mm=self._in_hand_dr,
            uncertainty_mm=0.5, pawn_detected=True, clamped=False,
        )

    def verify_post_release(
        self, from_sq: str, to_sq: str, *, before_neighbors_mm: Any = None, save_dir: Path | None = None
    ) -> dict[str, Any]:
        del before_neighbors_mm, save_dir
        return {"ok": True, "from_sq": from_sq, "to_sq": to_sq, "to_error_mm": 0.5}


@dataclass
class _FakeFrame:
    seq: int
    t_mono: float
    jpeg: bytes


def test_wrist_preclose_alignment_real_pitch_tilt_and_z_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Regression test for Phase 1 T01/T03/T04/T05 TypeError bug, S3 Z-gate, and T04 outlier gate."""
    board_cal = _synthetic_board_cal()
    wrist_cal = _synthetic_wrist_cal()
    obs = WristObserver(stream=None, calibration=wrist_cal)
    obs._sleep = lambda _: None  # type: ignore[method-assign]

    pose_vertical = solve_square_ik("E2", z_offset_m=IK_APPROACH_Z_M, gripper_pct=24.0, board_cal=board_cal)
    bgr = np.full((480, 640, 3), 180, dtype=np.uint8)
    ok_enc, buf = cv2.imencode(".jpg", bgr)
    assert ok_enc
    seq_box = [0]

    def _fake_acquire(*args: Any, **kwargs: Any):
        seq_box[0] += 1
        return (
            _FakeFrame(seq=seq_box[0], t_mono=10.0 + seq_box[0] * 0.1, jpeg=buf.tobytes()),
            bgr,
            {"ok": True, "positions": dict(pose_vertical), "skew_ms": 2.0},
            "ok",
        )

    monkeypatch.setattr(obs, "capture_matched_frame", _fake_acquire)

    # Case 1: Inside Z calibration envelope (fk_z = 46.0 mm vs ref 40.0 mm -> |dz| = 6.0 <= 9.0)
    monkeypatch.setattr(
        wrist_obs_mod,
        "analyze_preclose_frame",
        lambda *_a, **_kw: WristAlignmentResult(
            ok=True, pawn_detected=True, occluded=False, score=0.74,
            df_err_mm=2.25, dr_err_mm=0.0, uncertainty_mm=0.6, fk_z_mm=46.0, reason="ok",
        ),
    )
    res_in = obs.check_preclose_alignment(
        arm=None, board_cal=board_cal, max_attempts=3, save_dir=tmp_path
    )
    assert res_in.ok is True
    assert res_in.pawn_detected is True
    assert res_in.reason == "preclose_verified_2frame"
    assert res_in.applied_df_mm == pytest.approx(-2.25, abs=0.05)
    assert res_in.diagnostics["z_out_of_cal"] is False

    # Case 2: Outside Z calibration envelope (S3 replay: fk_z = 54.53 mm -> |dz| = 14.53 > 9.0)
    monkeypatch.setattr(
        wrist_obs_mod,
        "analyze_preclose_frame",
        lambda *_a, **_kw: WristAlignmentResult(
            ok=True, pawn_detected=True, occluded=False, score=0.70,
            df_err_mm=4.46, dr_err_mm=0.0, uncertainty_mm=0.6, fk_z_mm=54.53, reason="ok",
        ),
    )
    res_out = obs.check_preclose_alignment(
        arm=None, board_cal=board_cal, max_attempts=3, save_dir=tmp_path
    )
    assert res_out.ok is True
    assert res_out.pawn_detected is True
    assert res_out.reason.startswith("preclose_verified_z_gate:")
    assert res_out.applied_df_mm == 0.0
    assert res_out.applied_dr_mm == 0.0
    assert res_out.diagnostics["z_out_of_cal"] is True

    # Case 3: Dark-square collar/shadow outlier (T04_E1 replay: df=+9.19, dr=+5.92, score=0.589)
    monkeypatch.setattr(
        wrist_obs_mod,
        "analyze_preclose_frame",
        lambda *_a, **_kw: WristAlignmentResult(
            ok=True, pawn_detected=True, occluded=False, score=0.589,
            df_err_mm=9.19, dr_err_mm=5.92, uncertainty_mm=0.17, fk_z_mm=47.19, reason="ok",
        ),
    )
    res_outlier = obs.check_preclose_alignment(
        arm=None, board_cal=board_cal, max_attempts=3, save_dir=tmp_path
    )
    assert res_outlier.ok is True
    assert res_outlier.pawn_detected is True
    assert res_outlier.reason.startswith("preclose_verified_outlier_gate:")
    assert res_outlier.applied_df_mm == 0.0
    assert res_outlier.applied_dr_mm == 0.0
    assert res_outlier.diagnostics["outlier_untrusted"] is True


def test_arm_trim_preserved_across_gripper_only_and_carried_on_local_descent(tmp_path: Path) -> None:
    """Verify gravity-sag trim is preserved across gripper-only phases and carried on local precision moves."""
    jcal = load_calibration()
    bus = _LaggingArmBus({"shoulder_lift": -12, "elbow_flex": -8})
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.wake(torque_ramp_s=0.0)

    board_cal = _synthetic_board_cal()
    p_app = solve_square_ik("E2", z_offset_m=IK_APPROACH_Z_M, gripper_pct=24.0, board_cal=board_cal)
    p_low = solve_square_ik("E2", z_offset_m=IK_PLACE_Z_M, seed_deg=p_app, gripper_pct=24.0, board_cal=board_cal)
    p_close = {**p_low, "gripper": 0.0}

    res = arm.move_trajectory(
        [
            ("descend_approach", p_app, 0.06),
            ("descend_to_grasp", p_low, 0.06),
            ("grasp_close", p_close, 0.06),
        ],
        record=False,
        hold_end=True,
        trim_phases={"descend_approach", "descend_to_grasp"},
        trim_settle_s=0.0,
    )
    assert res["ok"] is True

    # After grasp_close (gripper-only phase!), shoulder_lift and elbow_flex must STILL be at exact target!
    actual_raw = bus.read_positions_raw()
    for j in ("shoulder_lift", "elbow_flex"):
        want_raw = user_to_raw(j, p_low[j], jcal)
        assert abs(actual_raw[j] - want_raw) <= 1, f"{j} sagged during grasp_close: {actual_raw[j]} vs {want_raw}"

    # Verify the last goal writes (during grasp_close) ONLY touched gripper, never arm joints!
    assert len(bus.goal_writes) > 0
    assert set(bus.goal_writes[-1].keys()) == {"gripper"}

    # Sleep must clear cached trim carry state.
    arm.sleep(soft_ramp_s=0.0)
    assert arm._last_trim_bias_raw is None
    assert arm._last_trim_arm_targets is None


def test_bend_only_approach_compensates_lag_once_after_full_hover(tmp_path: Path) -> None:
    cal = load_calibration()
    lag = {"shoulder_lift": 10, "elbow_flex": 2, "wrist_flex": 0}
    bus = _LaggingArmBus(lag)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.wake(torque_ramp_s=0.0)
    hover = solve_square_ik("F1", z_offset_m=IK_APPROACH_Z_M, gripper_pct=24.0)
    arm.move_trajectory([("hover", hover, 0.04)], record=False, trim_phases={"hover"}, trim_settle_s=0)
    goal = solve_square_ik("F1", z_offset_m=0.020, seed_deg=hover, gripper_pct=24.0)
    bend = {j: goal[j] for j in lag}
    approach = {j: goal[j] - lag[j] * 360 / 4095 for j in lag}
    bus.goal_writes.clear()
    result = arm.move_trajectory(
        [("down", bend, 0.04)], record=False, trim_phases={"down"}, trim_settle_s=0,
        trim_approach={"down": approach},
    )
    assert result["ok"]
    assert all(set(cmd) <= set(lag) for cmd in bus.goal_writes)
    desired = {j: user_to_raw(j, bend[j], cal) for j in lag}
    assert bus.goal_writes[-1] == {j: desired[j] - lag[j] for j in lag}
    assert {j: bus.read_positions_raw()[j] for j in lag} == desired
    assert arm._last_trim_arm_targets == bend


def test_invalid_trim_approach_rejected_before_wake(tmp_path: Path) -> None:
    bus = _LaggingArmBus({})
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    for joint, phase, value in (("gripper", "down", 1), ("shoulder_lift", "other", 1),
                                ("shoulder_lift", "down", 12)):
        with pytest.raises(ValueError, match="Approach"):
            arm.move_trajectory(
                [("down", {joint: 0.0}, 0.04)], trim_phases={"down"},
                trim_approach={phase: {joint: value}},
            )
    assert not bus.goal_writes


def test_arm_never_unclamps_stalled_gripper_across_hold_segments(tmp_path: Path) -> None:
    """Verify consecutive segments holding gripper=0% never write actual stalled width (unclamping pawn)."""
    jcal = load_calibration()
    closed_raw = user_to_raw("gripper", 0.0, jcal)
    stalled_raw = user_to_raw("gripper", 6.5, jcal)
    gripper_writes_after_close: list[int] = []
    recording = [False]

    class _StalledGripperBus(MockArmBus):
        def write_goal_raw(self, goals: Mapping[str, int]) -> None:
            if recording[0] and "gripper" in goals:
                gripper_writes_after_close.append(int(goals["gripper"]))
            super().write_goal_raw(goals)
            if "gripper" in goals and int(goals["gripper"]) < stalled_raw:
                with self._lock:
                    self.positions_raw["gripper"] = stalled_raw

    board_cal = _synthetic_board_cal()
    bus = _StalledGripperBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.wake(torque_ramp_s=0.0)
    p_grasp = solve_square_ik("E2", z_offset_m=0.018, gripper_pct=0.0, board_cal=board_cal)
    p_lift = solve_square_ik("E2", z_offset_m=0.090, seed_deg=p_grasp, gripper_pct=0.0, board_cal=board_cal)
    p_carry = solve_square_ik("E3", z_offset_m=0.090, seed_deg=p_lift, gripper_pct=0.0, board_cal=board_cal)
    p_lower = solve_square_ik("E3", z_offset_m=0.018, seed_deg=p_carry, gripper_pct=0.0, board_cal=board_cal)

    # First trajectory: grasp_close -> lift (lift is NOT trimmed, hold_end=True)
    arm.move_trajectory([("grasp_close", p_grasp, 0.04)], record=False, hold_end=True)
    recording[0] = True
    arm.move_trajectory([("lift", p_lift, 0.06)], record=False, hold_end=True)
    # Second trajectory: carry -> lower (separate move_trajectory call, still holding 0.0%!)
    arm.move_trajectory([("carry", p_carry, 0.06), ("lower_to_place", p_lower, 0.06)], record=False, hold_end=True)

    # Every gripper write across lift, carry, lower MUST remain at closed_raw (NEVER jump up to stalled_raw!)
    assert all(abs(v - closed_raw) <= 1 for v in gripper_writes_after_close), gripper_writes_after_close
    arm.sleep(soft_ramp_s=0.0)
    assert arm._last_gripper_goal_raw is None


def test_run_observed_transfer_exception_safe_retract(tmp_path: Path) -> None:
    """Verify unexpected observer exception after arm.wake() retracts and parks safely instead of stalling."""
    board_cal = _synthetic_board_cal()
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)

    class _CrashingWristObserver:
        calibration = _synthetic_wrist_cal()
        stream = None

        def check_preclose_alignment(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("simulated_mid_transfer_observer_crash")

    receipt = run_observed_transfer(
        arm,
        from_sq="D3",
        to_sq="D4",
        observer=_DummyObserver(),
        wrist_observer=_CrashingWristObserver(),
        use_wrist=True,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
        evidence_dir=tmp_path / "ev",
        record_video=False,
    )
    assert receipt["ok"] is False
    assert receipt["aborted"] is True
    assert receipt["stage"] == "exception_safe_retract"
    assert "RuntimeError:simulated_mid_transfer_observer_crash" in str(receipt["error"])
    # Arm MUST be safely disarmed / parked after exception-safe retract!
    assert arm.read_state().awake is False
    assert (tmp_path / "ev" / "trial_receipt.json").is_file()


def test_kinematic_gripper_fallback_and_stage3_phases(tmp_path: Path) -> None:
    """Verify kinematic fallback applies ONLY when visual in-hand is unavailable, and Stage 3 adds align/retreat_clear."""
    board_cal = _synthetic_board_cal()
    jcal = load_calibration()

    # Subclass MockArmBus so gripper stalls at 3.8% (realistic waist grasp) when closing toward 0%
    class _StallGripperBus(MockArmBus):
        def write_goal_raw(self, goals: Mapping[str, int]) -> None:
            patched = dict(goals)
            if "gripper" in patched:
                min_raw = user_to_raw("gripper", 3.8, jcal)
                if patched["gripper"] < min_raw:
                    patched["gripper"] = min_raw
            super().write_goal_raw(patched)

    # 1. Visual unavailable + compensate_in_hand=True + kinematic_gripper_fallback=True -> kinematic centering applies
    # while keeping visual release_compensation_mm.applied == False (honest visual status!).
    arm1 = SO101Arm(bus=_StallGripperBus(), telemetry_root=tmp_path / "t1")
    recorded_phases: list[str] = []
    orig_mt = arm1.move_trajectory

    def _rec_mt(segments: Any, **kwargs: Any) -> Any:
        recorded_phases.extend([name for name, _, _ in segments])
        return orig_mt(segments, **kwargs)

    arm1.move_trajectory = _rec_mt  # type: ignore[method-assign]
    rec1 = run_observed_transfer(
        arm1, "E2", "E3",
        observer=_DummyObserver(in_hand_ok=False),
        use_wrist=False,
        board_cal=board_cal,
        return_to_park=False,
        speed_scale=20.0,
        compensate_in_hand=True,
        kinematic_gripper_fallback=True,
    )
    assert rec1["ok"] is True
    assert rec1["release_compensation_mm"]["applied"] is False
    kc1 = rec1["kinematic_gripper_centering_mm"]
    assert kc1["applied"] is True
    nom_low = solve_square_ik("E3", z_offset_m=IK_PLACE_Z_M, board_cal=board_cal)
    k_df, k_dr, _ = kinematic_held_pinch_shift_mm(nom_low, rec1["held_gripper_pct"], board_cal=board_cal)
    assert kc1["dr_mm"] == pytest.approx(max(-MAX_KINEMATIC_FALLBACK_COMP_MM, min(MAX_KINEMATIC_FALLBACK_COMP_MM, -k_dr)), abs=0.05)
    assert "align_above_place" in recorded_phases
    assert "retreat_clear" in recorded_phases
    assert recorded_phases.index("align_above_place") < recorded_phases.index("lower_to_place")
    assert recorded_phases.index("release_open") < recorded_phases.index("retreat_clear") < recorded_phases.index("retreat")

    # 2. Visual SUCCEEDS -> kinematic fallback MUST NOT double-apply!
    arm2 = SO101Arm(bus=_StallGripperBus(), telemetry_root=tmp_path / "t2")
    rec2 = run_observed_transfer(
        arm2, "E2", "E3",
        observer=_DummyObserver(in_hand_ok=True, in_hand_df=1.2, in_hand_dr=-2.4),
        use_wrist=False,
        board_cal=board_cal,
        return_to_park=False,
        speed_scale=20.0,
        compensate_in_hand=True,
        kinematic_gripper_fallback=True,
    )
    assert rec2["ok"] is True
    rc2 = rec2["release_compensation_mm"]
    assert rc2["applied"] is True
    assert rc2["source"] == "overhead"
    assert rc2["df_mm"] == pytest.approx(-1.2, abs=0.02)
    assert rc2["dr_mm"] == pytest.approx(2.4, abs=0.02)
    assert rec2["kinematic_gripper_centering_mm"]["applied"] is False

    # 3. Default kinematic_gripper_fallback=False with visual unavailable -> neither applies!
    arm3 = SO101Arm(bus=_StallGripperBus(), telemetry_root=tmp_path / "t3")
    rec3 = run_observed_transfer(
        arm3, "E2", "E3",
        observer=_DummyObserver(in_hand_ok=False),
        use_wrist=False,
        board_cal=board_cal,
        return_to_park=False,
        speed_scale=20.0,
        compensate_in_hand=True,
    )
    assert rec3["ok"] is True
    assert rec3["release_compensation_mm"]["applied"] is False
    assert rec3["kinematic_gripper_centering_mm"]["applied"] is False


def test_run_observed_transfer_stage4_exception_does_not_rewake_or_lunge(tmp_path: Path) -> None:
    """Stage 4 post-release verification crash must NOT re-wake parked arm or lunge back over board."""
    board_cal = _synthetic_board_cal()
    jcal = load_calibration()

    class _StallGripperBus(MockArmBus):
        def write_goal_raw(self, goals: Mapping[str, int]) -> None:
            patched = dict(goals)
            if "gripper" in patched:
                min_raw = user_to_raw("gripper", 4.5, jcal)
                if patched["gripper"] < min_raw:
                    patched["gripper"] = min_raw
            super().write_goal_raw(patched)

    class _Stage4CrashingObserver(_DummyObserver):
        def __init__(self, post_phase_log: list[str]) -> None:
            super().__init__(in_hand_ok=False)
            self._post_phase_log = post_phase_log
            self.stage4_entered = False

        def verify_post_release(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            self.stage4_entered = True
            raise RuntimeError("simulated_stage4_post_release_io_error")

    bus = _StallGripperBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    post_stage4_calls: list[str] = []
    obs = _Stage4CrashingObserver(post_stage4_calls)

    orig_wake = arm.wake
    orig_mt = arm.move_trajectory

    def _tracked_wake(*args: Any, **kwargs: Any) -> Any:
        if obs.stage4_entered:
            post_stage4_calls.append("wake")
        return orig_wake(*args, **kwargs)

    def _tracked_mt(segments: Any, **kwargs: Any) -> Any:
        if obs.stage4_entered:
            post_stage4_calls.append(f"move:{[name for name, _, _ in segments]}")
        return orig_mt(segments, **kwargs)

    arm.wake = _tracked_wake  # type: ignore[method-assign]
    arm.move_trajectory = _tracked_mt  # type: ignore[method-assign]

    receipt = run_observed_transfer(
        arm,
        from_sq="D3",
        to_sq="D4",
        observer=obs,
        use_wrist=False,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
        evidence_dir=tmp_path / "ev",
        record_video=False,
    )
    assert obs.stage4_entered is True
    assert receipt["ok"] is False
    assert receipt["aborted"] is True
    assert receipt["stage"] == "exception_fail_closed"
    assert "RuntimeError:simulated_stage4_post_release_io_error" in str(receipt["error"])
    assert post_stage4_calls == []
    assert arm.read_state().awake is False


def test_run_observed_transfer_pre_unfold_and_stage0_exceptions_fail_closed(tmp_path: Path) -> None:
    """Exceptions at wake, during Stage 0b after clear, or mid-approach must never lunge a folded/unknown arm."""
    board_cal = _synthetic_board_cal()

    # Subcase A: arm.wake() raises before arm moves off rest_pose -> zero move_trajectory calls.
    arm_a = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path / "a")
    mt_calls_a: list[list[str]] = []
    orig_mt_a = arm_a.move_trajectory

    def _rec_mt_a(segments: Any, **kwargs: Any) -> Any:
        mt_calls_a.append([name for name, _, _ in segments])
        return orig_mt_a(segments, **kwargs)

    arm_a.move_trajectory = _rec_mt_a  # type: ignore[method-assign]
    arm_a.wake = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("wake_bus_error"))  # type: ignore[method-assign]

    rec_a = run_observed_transfer(
        arm_a, "D3", "D4",
        observer=_DummyObserver(),
        use_wrist=False,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
    )
    assert rec_a["ok"] is False
    assert rec_a["stage"] == "exception_fail_closed"
    assert mt_calls_a == []
    assert arm_a.read_state().awake is False

    # Subcase B: Stage 0 clears arm from over-board to rest_pose, then Stage 0b throws ->
    # no unfold/re-park cycle after clear_board, arm disarmed at rest.
    bus_b = MockArmBus()
    arm_b = SO101Arm(bus=bus_b, telemetry_root=tmp_path / "b")
    arm_b.connect()
    jcal = load_calibration()
    over_board_pose = solve_square_ik("D3", z_offset_m=IK_APPROACH_Z_M, gripper_pct=24.0, board_cal=board_cal)
    for j in JOINTS:
        bus_b.positions_raw[j] = user_to_raw(j, over_board_pose[j], jcal)

    mt_calls_b: list[list[str]] = []
    orig_mt_b = arm_b.move_trajectory

    def _rec_mt_b(segments: Any, **kwargs: Any) -> Any:
        mt_calls_b.append([name for name, _, _ in segments])
        return orig_mt_b(segments, **kwargs)

    arm_b.move_trajectory = _rec_mt_b  # type: ignore[method-assign]

    class _Stage0bCrashingObserver(_DummyObserver):
        def observe_pawn_for_transfer(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("overhead_camera_disconnected")

    rec_b = run_observed_transfer(
        arm_b, "D3", "D4",
        observer=_Stage0bCrashingObserver(),
        use_wrist=False,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
    )
    assert rec_b["ok"] is False
    assert rec_b["stage"] == "exception_fail_closed"
    assert mt_calls_b == [["unfold_clear", "park_clear"]]
    assert arm_b.read_state().awake is False

    # Subcase C: move_trajectory throws mid-approach (unknown arm pose) -> zero recovery motion.
    arm_c = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path / "c")
    mt_calls_c: list[list[str]] = []

    def _crashing_mt_c(segments: Any, **kwargs: Any) -> Any:
        mt_calls_c.append([name for name, _, _ in segments])
        raise RuntimeError("bus_write_timeout_mid_approach")

    arm_c.move_trajectory = _crashing_mt_c  # type: ignore[method-assign]

    class _NoopWristObserver:
        calibration = _synthetic_wrist_cal()
        stream = None

    rec_c = run_observed_transfer(
        arm_c, "D3", "D4",
        observer=_DummyObserver(),
        wrist_observer=_NoopWristObserver(),
        use_wrist=True,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
    )
    assert rec_c["ok"] is False
    assert rec_c["stage"] == "exception_fail_closed"
    assert len(mt_calls_c) == 1


def test_run_observed_transfer_post_pick_and_unknown_state_exceptions_fail_closed(tmp_path: Path) -> None:
    """Exceptions after pick (unknown or held grasp) or unreadable arm state must fail closed without new motion."""
    board_cal = _synthetic_board_cal()
    jcal = load_calibration()

    class _StallGripperBus(MockArmBus):
        retained_pct = 4.5

        def write_goal_raw(self, goals: Mapping[str, int]) -> None:
            patched = dict(goals)
            if "gripper" in patched:
                min_raw = user_to_raw("gripper", self.retained_pct, jcal)
                if patched["gripper"] < min_raw:
                    patched["gripper"] = min_raw
            super().write_goal_raw(patched)

    # Subcase A: Exception in verify_grasp_after_lift (unknown grasp after lift) ->
    # must NOT descend to pre_grasp, must NOT open gripper, must NOT move arm.
    bus_a = _StallGripperBus()
    # The guided close stops at 6%, so simulate contact above that goal.
    bus_a.retained_pct = 6.7
    arm_a = SO101Arm(bus=bus_a, telemetry_root=tmp_path / "a")
    post_pick_moves_a: list[list[str]] = []
    verify_entered = [False]
    lifted = [False]
    orig_mt_a = arm_a.move_trajectory

    def _rec_mt_a(segments: Any, **kwargs: Any) -> Any:
        if verify_entered[0]:
            post_pick_moves_a.append([name for name, _, _ in segments])
        result = orig_mt_a(segments, **kwargs)
        if any(name == "lift" for name, _, _ in segments):
            lifted[0] = True
        return result

    arm_a.move_trajectory = _rec_mt_a  # type: ignore[method-assign]

    class _CrashingVerifyWrist:
        calibration = _synthetic_wrist_cal()
        stream = None

        def check_preclose_alignment(self, *args: Any, **kwargs: Any) -> WristAlignmentResult:
            return WristAlignmentResult(
                ok=True, pawn_detected=True, occluded=False, score=0.8,
                df_err_mm=0.0, dr_err_mm=0.0, applied_df_mm=0.0, applied_dr_mm=0.0,
                uncertainty_mm=0.4, reason="ok",
            )

        def verify_grasp_after_lift(self, *args: Any, **kwargs: Any) -> Any:
            from sim2claw.control.wrist_observer import WristGraspVerification

            if not lifted[0]:
                return WristGraspVerification(ok=True, held=True, grip_type="plinth")
            verify_entered[0] = True
            raise RuntimeError("wrist_verify_crash_after_lift")

    rec_a = run_observed_transfer(
        arm_a, "D2", "D1",  # D3 fails the guided tilt check before reaching lift.
        observer=_DummyObserver(),
        wrist_observer=_CrashingVerifyWrist(),
        use_wrist=True,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
    )
    assert lifted[0] and verify_entered[0], rec_a["error"]
    assert rec_a["ok"] is False
    assert rec_a["stage"] == "exception_fail_closed"
    assert post_pick_moves_a == []
    assert arm_a.read_state().awake is True
    assert arm_a.read_state().positions["gripper"] == pytest.approx(bus_a.retained_pct, abs=0.3)

    # Subcase B: Exception in Stage 2 measure_in_hand_offset while pawn is confirmed held ->
    # must NOT move or unclamp pawn.
    bus_b = _StallGripperBus()
    arm_b = SO101Arm(bus=bus_b, telemetry_root=tmp_path / "b")
    in_hand_entered = [False]
    post_in_hand_moves_b: list[list[str]] = []
    orig_mt_b = arm_b.move_trajectory

    def _rec_mt_b(segments: Any, **kwargs: Any) -> Any:
        if in_hand_entered[0]:
            post_in_hand_moves_b.append([name for name, _, _ in segments])
        return orig_mt_b(segments, **kwargs)

    arm_b.move_trajectory = _rec_mt_b  # type: ignore[method-assign]

    class _InHandCrashingObserver(_DummyObserver):
        def measure_in_hand_offset(self, *args: Any, **kwargs: Any) -> Any:
            in_hand_entered[0] = True
            raise RuntimeError("in_hand_observer_crash")

    rec_b = run_observed_transfer(
        arm_b, "D3", "D4",
        observer=_InHandCrashingObserver(),
        use_wrist=False,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
    )
    assert in_hand_entered[0] is True
    assert rec_b["ok"] is False
    assert rec_b["stage"] == "exception_fail_closed"
    assert post_in_hand_moves_b == []
    assert arm_b.read_state().awake is True
    assert arm_b.read_state().positions["gripper"] == pytest.approx(4.5, abs=0.3)

    # Subcase C: Unknown arm state (read_state fails during exception recovery) ->
    # zero retract motion and clean fail-closed receipt.
    arm_c = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path / "c")
    crash_fired = [False]
    post_crash_moves_c: list[list[str]] = []
    orig_mt_c = arm_c.move_trajectory
    orig_read_c = arm_c.read_state

    def _rec_mt_c(segments: Any, **kwargs: Any) -> Any:
        if crash_fired[0]:
            post_crash_moves_c.append([name for name, _, _ in segments])
        return orig_mt_c(segments, **kwargs)

    def _failing_read_c(*args: Any, **kwargs: Any) -> Any:
        if crash_fired[0]:
            raise OSError("serial_bus_disconnected")
        return orig_read_c(*args, **kwargs)

    arm_c.move_trajectory = _rec_mt_c  # type: ignore[method-assign]
    arm_c.read_state = _failing_read_c  # type: ignore[method-assign]

    class _CrashingPrecloseWrist:
        calibration = _synthetic_wrist_cal()
        stream = None

        def check_preclose_alignment(self, *args: Any, **kwargs: Any) -> Any:
            crash_fired[0] = True
            raise RuntimeError("preclose_crash_with_lost_bus")

    rec_c = run_observed_transfer(
        arm_c, "D3", "D4",
        observer=_DummyObserver(),
        wrist_observer=_CrashingPrecloseWrist(),
        use_wrist=True,
        board_cal=board_cal,
        return_to_park=True,
        speed_scale=20.0,
    )
    assert rec_c["ok"] is False
    assert rec_c["stage"] == "exception_fail_closed"
    assert rec_c["state"] is None
    assert post_crash_moves_c == []


def test_settle_trim_arm_caps_cumulative_windup_on_stalled_joint(tmp_path: Path) -> None:
    """Cumulative settle-trim command must stay bounded within +/- max_nudge_ticks of target_raw."""
    jcal = load_calibration()
    target_pose = {"shoulder_lift": 0.0, "elbow_flex": 0.0}
    target_raw = {j: user_to_raw(j, target_pose[j], jcal) for j in target_pose}

    class _StalledBus(MockArmBus):
        def __init__(self, stall_offsets: Mapping[str, int]) -> None:
            super().__init__()
            self.stall_offsets = dict(stall_offsets)
            self.goal_writes: list[dict[str, int]] = []

        def write_goal_raw(self, goals: Mapping[str, int]) -> None:
            self.goal_writes.append({k: int(v) for k, v in goals.items()})
            super().write_goal_raw(goals)
            with self._lock:
                for j, offset in self.stall_offsets.items():
                    self.positions_raw[j] = target_raw[j] + offset

    # Stall shoulder_lift at -120 ticks and elbow_flex at +120 ticks while pre-biased +/-35 ticks.
    bus = _StalledBus({"shoulder_lift": -120, "elbow_flex": +120})
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.wake(torque_ramp_s=0.0)
    bus.goal_writes.clear()
    with bus._lock:
        bus.positions_raw["shoulder_lift"] = target_raw["shoulder_lift"] - 120
        bus.positions_raw["elbow_flex"] = target_raw["elbow_flex"] + 120

    max_nudge = 40
    initial_cmd = {
        "shoulder_lift": target_raw["shoulder_lift"] + 35,
        "elbow_flex": target_raw["elbow_flex"] - 35,
    }
    aborted = arm._settle_trim_arm(
        target_pose,
        max_passes=4,
        max_nudge_ticks=max_nudge,
        settle_s=0.0,
        initial_cmd_raw=initial_cmd,
    )
    assert aborted is False
    assert len(bus.goal_writes) == 1  # Hits cap on pass 1 and stops instead of winding up across 4 passes.
    for write in bus.goal_writes:
        for j, val in write.items():
            assert abs(val - target_raw[j]) <= max_nudge, f"{j} wound up: {val} vs {target_raw[j]}"
    assert arm._last_settle_trim_raw["shoulder_lift"] == target_raw["shoulder_lift"] + max_nudge
    assert arm._last_settle_trim_raw["elbow_flex"] == target_raw["elbow_flex"] - max_nudge


def test_wrist_preclose_outlier_gate_holds_under_default_calibration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Default WristCalibration() (pre_max_correction_mm=7.0) must still gate >8.5 mm radial outliers."""
    board_cal = _synthetic_board_cal()
    obs = WristObserver(stream=None, calibration=WristCalibration())
    obs._sleep = lambda _: None  # type: ignore[method-assign]

    pose_vertical = solve_square_ik("E2", z_offset_m=IK_APPROACH_Z_M, gripper_pct=24.0, board_cal=board_cal)
    bgr = np.full((480, 640, 3), 180, dtype=np.uint8)
    ok_enc, buf = cv2.imencode(".jpg", bgr)
    assert ok_enc
    seq_box = [0]

    def _fake_acquire(*args: Any, **kwargs: Any):
        seq_box[0] += 1
        return (
            _FakeFrame(seq=seq_box[0], t_mono=10.0 + seq_box[0] * 0.1, jpeg=buf.tobytes()),
            bgr,
            {"ok": True, "positions": dict(pose_vertical), "skew_ms": 2.0},
            "ok",
        )

    monkeypatch.setattr(obs, "capture_matched_frame", _fake_acquire)
    # Radial error hypot(7.0, 5.6) = 8.96 mm (> 8.5 mm, < 10.5 mm) with high score (0.80 >= 0.65).
    monkeypatch.setattr(
        wrist_obs_mod,
        "analyze_preclose_frame",
        lambda *_a, **_kw: WristAlignmentResult(
            ok=True, pawn_detected=True, occluded=False, score=0.80,
            df_err_mm=7.0, dr_err_mm=5.6, uncertainty_mm=0.2, fk_z_mm=41.0, reason="ok",
        ),
    )
    res = obs.check_preclose_alignment(arm=None, board_cal=board_cal, max_attempts=3, save_dir=tmp_path)
    assert res.ok is True
    assert res.pawn_detected is True
    assert res.diagnostics["outlier_untrusted"] is True
    assert res.reason.startswith("preclose_verified_outlier_gate:")
    assert res.applied_df_mm == 0.0
    assert res.applied_dr_mm == 0.0
