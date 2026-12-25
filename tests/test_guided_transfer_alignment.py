"""Offline mock tests for guided preclose alignment convergence in run_observed_transfer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control import board_calibration, chess_transfer
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.board_observer import InHandOffsetMeasurement, PawnObservation
from sim2claw.control.poses import JOINTS, pose_raw_to_user, user_to_raw
from sim2claw.control.wrist_observer import (
    WristAlignmentResult,
    WristGraspVerification,
    WristInHandOffset,
    load_wrist_calibration,
)


class _GuidedSimWorld:
    """Physics-consistent offline simulator with optional mechanical backlash and yaw lag."""

    def __init__(
        self,
        *,
        src_sq: str = "D1",
        dst_sq: str = "D2",
        start_offset_mm: tuple[float, float] = (0.0, 0.0),
        overhead_bias_mm: tuple[float, float] = (3.75, 3.325),
        closure_shift_mm: tuple[float, float] = (0.0, 0.0),
        board_cal: board_calibration.BoardCalibration,
        neighbors_mm: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.src_sq = src_sq
        self.dst_sq = dst_sq
        self.board_cal = board_cal
        self.true_pawn_sq = src_sq
        self.true_pawn_offset = list(start_offset_mm)
        self.overhead_bias = overhead_bias_mm
        self.closure_shift = closure_shift_mm
        self.neighbors_mm = dict(neighbors_mm or {})
        self.held = False
        self.held_offset_mm = [0.0, 0.0]
        self.preclose_calls = 0
        self.grasp_verify_calls = 0
        self.in_hand_calls = 0
        self.seq = 100

    def next_seq(self) -> int:
        self.seq += 5
        return self.seq

    def on_grasp_close(self, pinch_xy_sq_mm: tuple[float, float]) -> float:
        self.held = True
        self.held_offset_mm = [
            (self.true_pawn_offset[0] - pinch_xy_sq_mm[0]) + self.closure_shift[0],
            (self.true_pawn_offset[1] - pinch_xy_sq_mm[1]) + self.closure_shift[1],
        ]
        return 7.9

    def on_release(self, pinch_xy_dst_mm: tuple[float, float]) -> None:
        if self.held:
            self.true_pawn_sq = self.dst_sq
            self.true_pawn_offset = [
                pinch_xy_dst_mm[0] + self.held_offset_mm[0],
                pinch_xy_dst_mm[1] + self.held_offset_mm[1],
            ]
            self.held = False


class _GuidedOverheadObserver:
    def __init__(self, world: _GuidedSimWorld) -> None:
        self.w = world

    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]:
        del save_dir
        return {"ok": True, "reason": "sim_ref"}

    def observe_pawn_for_transfer(
        self, from_sq: str, to_sq: str, *, max_attempts: int = 3, save_dir: Path | None = None
    ) -> tuple[PawnObservation, PawnObservation]:
        del max_attempts, save_dir
        src_obs = PawnObservation(
            ok=True,
            square=from_sq,
            status="occupied",
            reason="sim_occupied",
            df_mm=round(self.w.true_pawn_offset[0] + self.w.overhead_bias[0], 3),
            dr_mm=round(self.w.true_pawn_offset[1] + self.w.overhead_bias[1], 3),
            uncertainty_mm=0.65,
            attempts=1,
            reacquired=False,
            source="sim_overhead",
            grid_rmse_mm=0.5,
            foot_refined=True,
            neighbors_mm=dict(self.w.neighbors_mm),
        )
        dst_obs = PawnObservation(
            ok=True,
            square=to_sq,
            status="empty",
            reason="sim_empty",
            df_mm=None,
            dr_mm=None,
            uncertainty_mm=0.5,
            attempts=1,
            reacquired=False,
            source="sim_overhead",
            grid_rmse_mm=0.5,
            foot_refined=False,
            neighbors_mm=dict(self.w.neighbors_mm),
        )
        return src_obs, dst_obs

    def measure_in_hand_offset(self, **kwargs: Any) -> InHandOffsetMeasurement:
        raise AssertionError("Overhead in-hand should not run when wrist guidance is active")

    def verify_post_release(
        self, from_sq: str, to_sq: str, *, before_neighbors_mm: Any = None, save_dir: Path | None = None
    ) -> dict[str, Any]:
        del before_neighbors_mm, save_dir
        to_df, to_dr = self.w.true_pawn_offset
        return {
            "ok": self.w.true_pawn_sq == to_sq,
            "from_empty": self.w.true_pawn_sq != from_sq,
            "to_occupied": self.w.true_pawn_sq == to_sq,
            "to_df_mm": round(to_df, 3),
            "to_dr_mm": round(to_dr, 3),
            "to_error_mm": round(math.hypot(to_df, to_dr), 3),
            "to_uncertainty_mm": 0.65,
            "neighbors_undisturbed": True,
        }


class _BacklashPawnSimBus(MockArmBus):
    """MockArmBus supporting mechanical output-shaft backlash, deadband, and yaw lag."""

    def __init__(
        self,
        world: _GuidedSimWorld,
        arm_holder: dict[str, Any],
        *,
        backlash_half_ticks: dict[str, int] | None = None,
        deadband_ticks: dict[str, int] | None = None,
        initial_yaw_lag_deg: float = 0.0,
        jam_yaw_deg: float | None = None,
    ) -> None:
        super().__init__()
        self.w = world
        self.arm_holder = arm_holder
        self.backlash_half_ticks = dict(backlash_half_ticks or {})
        self.deadband_ticks = dict(deadband_ticks or {})
        self.initial_yaw_lag_deg = float(initial_yaw_lag_deg)
        self.jam_yaw_deg = jam_yaw_deg
        self._was_open = False
        self._applied_initial_yaw_lag = False
        self._jammed_roll_raw: int | None = None
        self.physical_raw: dict[str, int] = dict(self.positions_raw)

    def _sync_physical_joint(self, j: str, motor_raw: int) -> int:
        half = int(self.backlash_half_ticks.get(j, 0))
        cur_phys = int(self.physical_raw[j])
        if half <= 0:
            self.physical_raw[j] = motor_raw
            return motor_raw
        if motor_raw - cur_phys > half:
            self.physical_raw[j] = motor_raw - half
        elif cur_phys - motor_raw > half:
            self.physical_raw[j] = motor_raw + half
        return self.physical_raw[j]

    def write_goal_raw(self, goals: Any) -> None:
        arm: SO101Arm | None = self.arm_holder.get("arm")
        filtered: dict[str, int] = {}
        for j, raw_goal in dict(goals).items():
            target = int(raw_goal)
            cur = int(self.positions_raw[j])
            db = int(self.deadband_ticks.get(j, 0))
            if db > 0 and abs(target - cur) < db:
                filtered[j] = cur
            else:
                filtered[j] = target

        super().write_goal_raw(filtered)

        for j in JOINTS[:5]:
            if j in filtered:
                self._sync_physical_joint(j, int(self.positions_raw[j]))
        if "gripper" in filtered:
            self.physical_raw["gripper"] = int(self.positions_raw["gripper"])

        if arm is None:
            return

        if self.jam_yaw_deg is not None and "wrist_roll" in filtered:
            pos = pose_raw_to_user(self.positions_raw, arm.calibration)
            # Once unfolded over the board, physically jam wrist_roll at a fixed skewed angle.
            if pos["elbow_flex"] < 40.0:
                if self._jammed_roll_raw is None:
                    self._jammed_roll_raw = user_to_raw(
                        "wrist_roll", float(pos["wrist_roll"]) + float(self.jam_yaw_deg), arm.calibration
                    )
                self.positions_raw["wrist_roll"] = self._jammed_roll_raw
                self.physical_raw["wrist_roll"] = self._jammed_roll_raw
            else:
                self._jammed_roll_raw = None

        if "gripper" not in filtered:
            return

        pos = pose_raw_to_user(self.physical_raw, arm.calibration)
        g_pct = float(pos["gripper"])
        bx, by, bz = chess_transfer.pinch_board_mm(pos, self.w.board_cal)
        if g_pct > 15.0:
            if not self._was_open and self.w.held and bz < 35.0:
                cf = (chess_transfer.BOARD_FILES.index(self.w.dst_sq[0]) - 3.5) * self.w.board_cal.pitch_file_mm
                cr = (chess_transfer.BOARD_RANKS.index(self.w.dst_sq[1]) - 3.5) * self.w.board_cal.pitch_rank_mm
                self.w.on_release((bx - cf, by - cr))
            self._was_open = True
            return
        if self._was_open and g_pct <= 6.1 and bz < 30.0:
            self._was_open = False
            cf = (chess_transfer.BOARD_FILES.index(self.w.src_sq[0]) - 3.5) * self.w.board_cal.pitch_file_mm
            cr = (chess_transfer.BOARD_RANKS.index(self.w.src_sq[1]) - 3.5) * self.w.board_cal.pitch_rank_mm
            held_pct = self.w.on_grasp_close((bx - cf, by - cr))
            held_raw = user_to_raw("gripper", held_pct, arm.calibration)
            self.positions_raw["gripper"] = held_raw
            self.physical_raw["gripper"] = held_raw
        elif self.w.held:
            held_raw = user_to_raw("gripper", 7.9, arm.calibration)
            if self.positions_raw["gripper"] < held_raw:
                self.positions_raw["gripper"] = held_raw
                self.physical_raw["gripper"] = held_raw

    def inject_one_shot_yaw_lag(self, arm: SO101Arm) -> None:
        if self._applied_initial_yaw_lag or abs(self.initial_yaw_lag_deg) <= 1e-6:
            return
        self._applied_initial_yaw_lag = True
        pos = pose_raw_to_user(self.positions_raw, arm.calibration)
        lagged = user_to_raw("wrist_roll", pos["wrist_roll"] + self.initial_yaw_lag_deg, arm.calibration)
        self.positions_raw["wrist_roll"] = lagged
        self.physical_raw["wrist_roll"] = lagged


class _GuidedWristObserver:
    """Offline wrist observer reading physical_raw (including downstream backlash) with fresh seqs."""

    def __init__(
        self,
        world: _GuidedSimWorld,
        board_cal: board_calibration.BoardCalibration,
        *,
        bus: _BacklashPawnSimBus,
        use_physical_pose: bool = True,
    ) -> None:
        self.w = world
        self.board_cal = board_cal
        self.bus = bus
        self.use_physical_pose = use_physical_pose
        self.calibration = load_wrist_calibration()
        self.stream = None
        self.after_monos: list[float | None] = []

    def _pinch_rel_sq(self, arm: SO101Arm, sq: str) -> tuple[float, float]:
        if self.use_physical_pose:
            pos = pose_raw_to_user(self.bus.physical_raw, arm.calibration)
        else:
            pos = arm.read_state().positions
        bx, by, _ = chess_transfer.pinch_board_mm(pos, self.board_cal)
        cf = (chess_transfer.BOARD_FILES.index(sq[0]) - 3.5) * self.board_cal.pitch_file_mm
        cr = (chess_transfer.BOARD_RANKS.index(sq[1]) - 3.5) * self.board_cal.pitch_rank_mm
        return bx - cf, by - cr

    def check_preclose_alignment(self, arm: SO101Arm, **kwargs: Any) -> WristAlignmentResult:
        self.w.preclose_calls += 1
        self.after_monos.append(kwargs.get("after_mono"))
        pf, pr = self._pinch_rel_sq(arm, self.w.src_sq)
        arm_err_f = pf - self.w.true_pawn_offset[0]
        arm_err_r = pr - self.w.true_pawn_offset[1]
        app_f = max(-7.0, min(7.0, -arm_err_f))
        app_r = max(-7.0, min(7.0, -arm_err_r))
        return WristAlignmentResult(
            ok=True,
            pawn_detected=True,
            df_err_mm=round(arm_err_f, 3),
            dr_err_mm=round(arm_err_r, 3),
            applied_df_mm=round(app_f, 3),
            applied_dr_mm=round(app_r, 3),
            uncertainty_mm=0.35,
            score=0.72,
            frame_seq=self.w.next_seq(),
            attempts=2,
            reason="preclose_verified_2frame",
        )

    def verify_grasp_after_lift(self, arm: SO101Arm, **kwargs: Any) -> WristGraspVerification:
        del arm, kwargs
        self.w.grasp_verify_calls += 1
        return WristGraspVerification(
            ok=True,
            held=self.w.held,
            grip_type="plinth" if self.w.held else "none",
            gap_px=128.0 if self.w.held else 0.0,
            attempts=2,
            reason="pawn_held_plinth" if self.w.held else "jaws_touching_empty",
        )

    def measure_in_hand_offset(self, arm: SO101Arm, **kwargs: Any) -> WristInHandOffset:
        del arm
        self.w.in_hand_calls += 1
        return WristInHandOffset(
            ok=True,
            pawn_detected=True,
            grip_type="plinth",
            held_df_mm=round(self.w.held_offset_mm[0], 3),
            held_dr_mm=round(self.w.held_offset_mm[1], 3),
            uncertainty_mm=0.35,
            occluded=False,
            view_used=str(kwargs.get("view_label", "carry")),
            attempts=2,
            reason="wrist_in_hand_verified_2frame",
        )


def _make_harness(
    tmp_path: Path,
    *,
    src_sq: str = "D1",
    dst_sq: str = "D2",
    start_offset_mm: tuple[float, float] = (0.0, 0.0),
    overhead_bias_mm: tuple[float, float] = (3.75, 3.325),
    neighbors_mm: dict[str, tuple[float, float]] | None = None,
    backlash_half_ticks: dict[str, int] | None = None,
    deadband_ticks: dict[str, int] | None = None,
    initial_yaw_lag_deg: float = 0.0,
    jam_yaw_deg: float | None = None,
) -> tuple[
    board_calibration.BoardCalibration,
    _GuidedSimWorld,
    _BacklashPawnSimBus,
    SO101Arm,
    list[tuple[str, dict[str, float], float]],
]:
    bcal = board_calibration.load_board_calibration()
    world = _GuidedSimWorld(
        src_sq=src_sq,
        dst_sq=dst_sq,
        start_offset_mm=start_offset_mm,
        overhead_bias_mm=overhead_bias_mm,
        board_cal=bcal,
        neighbors_mm=neighbors_mm,
    )
    holder: dict[str, Any] = {}
    bus = _BacklashPawnSimBus(
        world,
        holder,
        backlash_half_ticks=backlash_half_ticks,
        deadband_ticks=deadband_ticks,
        initial_yaw_lag_deg=initial_yaw_lag_deg,
        jam_yaw_deg=jam_yaw_deg,
    )
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "tel")
    arm.connect()
    holder["arm"] = arm
    phases: list[tuple[str, dict[str, float], float]] = []
    orig_move = arm.move_trajectory

    def _record_move(segments: Any, **kwargs: Any) -> dict[str, Any]:
        for name, cmd, dur in segments:
            phases.append((str(name), dict(cmd), float(dur)))
        res = orig_move(segments, **kwargs)
        if any(name == "descend_approach" for name, _, _ in segments):
            bus.inject_one_shot_yaw_lag(arm)
        return res

    arm.move_trajectory = _record_move  # type: ignore[method-assign]
    return bcal, world, bus, arm, phases


@pytest.fixture()
def no_default_pickup_offset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start from exactly the error a test sets up, not one shifted by the bench's pickup calibration."""
    monkeypatch.setattr(chess_transfer, "RELEASE_PROFILE_PATH", tmp_path / "no_release_profile.json")


@pytest.mark.parametrize("src,dst", [("D1", "D2"), ("D2", "D1")])
@pytest.mark.usefixtures("no_default_pickup_offset")
def test_guided_preclose_multistep_converges_from_transfer4_5mm_error(
    tmp_path: Path, src: str, dst: str
) -> None:
    """Reproduces transfer4's 5.01mm initial error (3.75, 3.325) on D1->D2 and D2->D1."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq=src,
        dst_sq=dst,
        overhead_bias_mm=(3.75, 3.325),
    )
    wobs = _GuidedWristObserver(world, bcal, bus=bus)
    ev_dir = tmp_path / f"ev_{src}_{dst}"
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq=src,
            to_sq=dst,
            observer=_GuidedOverheadObserver(world),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
            evidence_dir=ev_dir,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True and receipt["aborted"] is False
    pa = receipt["pickup_alignment"]
    assert pa["tolerance_mm"] == 1.5
    assert pa["converged"] is True
    assert pa["stop_reason"] == "converged"
    assert 2 <= pa["steps_executed"] <= chess_transfer.GUIDED_PRECLOSE_MAX_STEPS
    assert pa["initial_error_mm"] > 4.5
    assert pa["final_error_mm"] <= 1.5
    assert abs(pa["final_yaw_deg"]) <= 1.0
    assert pa["total_progress_mm"] > 3.5

    # Every monitored step must advance frame_seq and show measured error reduction.
    seqs = [s["frame_seq"] for s in pa["steps"]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert all(s["progress_mm"] >= chess_transfer.GUIDED_PRECLOSE_MIN_PROGRESS_MM for s in pa["steps"])
    assert receipt["post_release_verification"]["to_error_mm"] < 1.0
    assert receipt["state"]["awake"] is False

    # Persisted trial_receipt.json matches structured receipt.
    disk = json.loads((ev_dir / "trial_receipt.json").read_text(encoding="utf-8"))
    assert disk["pickup_alignment"]["stop_reason"] == "converged"
    assert disk["pickup_alignment"]["steps_executed"] == pa["steps_executed"]
    assert "wrist_preclose_align" in [p[0] for p in phases]


@pytest.mark.parametrize("src,dst", [("D1", "D2"), ("D2", "D1")])
@pytest.mark.usefixtures("no_default_pickup_offset")
def test_guided_preclose_backlash_hysteresis_and_deadband_converge(
    tmp_path: Path, src: str, dst: str
) -> None:
    """Output-shaft gear backlash (~1.6mm half-band) and stiction deadband converge via windup."""
    # ~3 ticks half-backlash on shoulder_pan (~0.26 deg * 2 = 0.52 deg ~ 1.7mm full lash)
    # plus 4-tick stiction deadband that would swallow naive small moves.
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq=src,
        dst_sq=dst,
        overhead_bias_mm=(2.8, 2.2),
        backlash_half_ticks={"shoulder_pan": 3, "shoulder_lift": 2, "elbow_flex": 2, "wrist_roll": 2},
        deadband_ticks={"shoulder_pan": 4, "wrist_roll": 3},
    )
    wobs = _GuidedWristObserver(world, bcal, bus=bus, use_physical_pose=True)
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq=src,
            to_sq=dst,
            observer=_GuidedOverheadObserver(world),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True
    pa = receipt["pickup_alignment"]
    assert pa["converged"] is True
    assert pa["final_error_mm"] <= 1.5
    assert abs(pa["final_yaw_deg"]) <= 1.0
    names = [p[0] for p in phases]
    assert "wrist_preclose_backlash_windup" in names
    assert any(s["backlash_windup"]["used"] and "file" in s["backlash_windup"]["axes"] for s in pa["steps"])
    assert receipt["state"]["awake"] is False


def test_guided_preclose_stall_retry_escalates_backlash_takeup_and_converges(tmp_path: Path) -> None:
    """If step 1 stalls on encoder deadband, controller retries once with escalated takeup."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq="D2",
        dst_sq="D1",
        overhead_bias_mm=(2.4, 0.0),
    )
    orig_move = arm.move_trajectory
    stalled_once = {"done": False}

    def _stall_first_align(segments: Any, **kwargs: Any) -> dict[str, Any]:
        names = [n for n, _, _ in segments]
        if "wrist_preclose_align" in names and not stalled_once["done"]:
            stalled_once["done"] = True
            for n, c, d in segments:
                phases.append((str(n), dict(c), float(d)))
            return {"ok": True, "aborted": False, "phases_completed": len(segments), "state": arm.read_state().to_dict()}
        return orig_move(segments, **kwargs)

    arm.move_trajectory = _stall_first_align  # type: ignore[method-assign]
    wobs = _GuidedWristObserver(world, bcal, bus=bus)
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D2",
            to_sq="D1",
            observer=_GuidedOverheadObserver(world),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True
    pa = receipt["pickup_alignment"]
    assert pa["converged"] is True
    assert pa["steps_executed"] == 2
    assert pa["steps"][0]["encoder_move_mm"] < 0.05
    assert pa["steps"][0]["backlash_windup"]["takeup_mm"] == pytest.approx(
        chess_transfer.GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM
    )
    assert pa["steps"][1]["backlash_windup"]["takeup_mm"] == pytest.approx(
        chess_transfer.GUIDED_PRECLOSE_MAX_BACKLASH_TAKEUP_MM
    )
    assert pa["final_error_mm"] <= 1.5


@pytest.mark.usefixtures("no_default_pickup_offset")
def test_align_pose_yaw_and_yaw_lag_recovery_and_jammed_yaw_abort(tmp_path: Path) -> None:
    """Verifies align_pose_yaw helper, yaw-only recovery on lag, and fail-closed on jammed yaw."""
    bcal = board_calibration.load_board_calibration()
    for sq in ("D1", "D2", "E2"):
        pose = chess_transfer.solve_square_ik(sq, z_offset_m=0.048, gripper_pct=24.0, board_cal=bcal)
        skewed = dict(pose, wrist_roll=pose["wrist_roll"] + 6.5)
        assert abs(chess_transfer.pawn_alignment(skewed, bcal)["yaw_deg"]) > 5.0
        fixed = chess_transfer.align_pose_yaw(skewed, bcal)
        assert abs(chess_transfer.pawn_alignment(fixed, bcal)["yaw_deg"]) <= 0.05

    # Case A: Recoverable 1.8 deg yaw lag while XY is already within 1.5 mm.
    bcal1, world1, bus1, arm1, phases1 = _make_harness(
        tmp_path / "yaw_ok",
        src_sq="D1",
        dst_sq="D2",
        overhead_bias_mm=(0.4, -0.3),
        initial_yaw_lag_deg=1.8,
    )
    try:
        r_ok = chess_transfer.run_observed_transfer(
            arm1,
            from_sq="D1",
            to_sq="D2",
            observer=_GuidedOverheadObserver(world1),
            wrist_observer=_GuidedWristObserver(world1, bcal1, bus=bus1),
            use_wrist=True,
            board_cal=bcal1,
            speed_scale=30.0,
        )
    finally:
        arm1.disconnect()

    assert r_ok["ok"] is True
    pa_ok = r_ok["pickup_alignment"]
    assert abs(pa_ok["initial_yaw_deg"]) > 1.0
    assert pa_ok["steps"][0]["mode"] == "yaw_only"
    assert "yaw" in pa_ok["steps"][0]["backlash_windup"]["axes"]
    assert abs(pa_ok["final_yaw_deg"]) <= 1.0
    assert pa_ok["final_error_mm"] <= 1.5
    assert "wrist_preclose_backlash_windup" in [p[0] for p in phases1]

    # Case B: Jammed yaw fails closed before descending and safely retreats to park.
    bcal2, world2, bus2, arm2, phases2 = _make_harness(
        tmp_path / "yaw_jam",
        src_sq="D1",
        dst_sq="D2",
        overhead_bias_mm=(0.4, -0.3),
        jam_yaw_deg=2.2,
    )
    try:
        r_jam = chess_transfer.run_observed_transfer(
            arm2,
            from_sq="D1",
            to_sq="D2",
            observer=_GuidedOverheadObserver(world2),
            wrist_observer=_GuidedWristObserver(world2, bcal2, bus=bus2),
            use_wrist=True,
            board_cal=bcal2,
            speed_scale=30.0,
        )
    finally:
        arm2.disconnect()

    assert r_jam["ok"] is False and r_jam["aborted"] is True
    assert r_jam["error"] == "preclose_yaw_misaligned"
    assert r_jam["pickup_alignment"]["safe_retreat_ok"] is True
    assert "grasp_close" not in [p[0] for p in phases2]
    assert "descend_to_grasp" not in [p[0] for p in phases2]
    assert r_jam["state"]["awake"] is False


@pytest.mark.usefixtures("no_default_pickup_offset")
def test_fresh_reacquisition_recovers_inconsistent_spread_and_stale_frames(tmp_path: Path) -> None:
    """Reproduces transfer4's preclose_frame_spread_exceeded on recheck and verifies fresh recovery."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq="D1",
        dst_sq="D2",
        overhead_bias_mm=(3.5, 3.0),
    )

    class _FlakyObserver(_GuidedWristObserver):
        def __init__(self) -> None:
            super().__init__(world, bcal, bus=bus)
            self._injected_spread = False
            self._injected_stale = False
            self._last_good_seq: int | None = None

        def check_preclose_alignment(self, arm_arg: SO101Arm, **kwargs: Any) -> WristAlignmentResult:
            res = super().check_preclose_alignment(arm_arg, **kwargs)
            # First post-step observation hits transfer4's preclose_frame_spread_exceeded.
            if self.w.preclose_calls == 2 and not self._injected_spread:
                self._injected_spread = True
                res.ok = False
                res.occluded = False
                res.reason = "preclose_frame_spread_exceeded"
                return res
            # Second post-step observation first yields a stale frame_seq, then fresh on reacquire.
            if self.w.preclose_calls == 4 and not self._injected_stale and self._last_good_seq is not None:
                self._injected_stale = True
                res.frame_seq = self._last_good_seq
                return res
            self._last_good_seq = res.frame_seq
            return res

    wobs = _FlakyObserver()
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D1",
            to_sq="D2",
            observer=_GuidedOverheadObserver(world),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True
    pa = receipt["pickup_alignment"]
    assert pa["converged"] is True
    assert pa["reacquire_count"] >= 2
    assert pa["steps"][0]["reacquire"]["attempted"] is True
    assert pa["steps"][0]["reacquire"]["succeeded"] is True
    assert "preclose_frame_spread_exceeded" in pa["steps"][0]["reacquire"]["reasons"]
    assert pa["steps"][1]["reacquire"]["attempted"] is True
    assert pa["steps"][1]["reacquire"]["succeeded"] is True
    assert "stale_frame_seq" in pa["steps"][1]["reacquire"]["reasons"]
    assert pa["final_error_mm"] <= 1.5
    assert "grasp_close" in [p[0] for p in phases]


def test_initial_occluded_triggers_z_lift_reacquisition(tmp_path: Path) -> None:
    """Persistent initial occlusion executes bounded stationary + Z-lift reacquisition."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq="D2",
        dst_sq="D1",
        overhead_bias_mm=(1.9, 0.0),
    )

    class _OccludedTwiceObserver(_GuidedWristObserver):
        def check_preclose_alignment(self, arm_arg: SO101Arm, **kwargs: Any) -> WristAlignmentResult:
            res = super().check_preclose_alignment(arm_arg, **kwargs)
            if self.w.preclose_calls <= 2:
                res.ok = False
                res.pawn_detected = False
                res.occluded = True
                res.reason = "low_preclose_match_score:0.210"
            return res

    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D2",
            to_sq="D1",
            observer=_GuidedOverheadObserver(world),
            wrist_observer=_OccludedTwiceObserver(world, bcal, bus=bus),
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True
    pa = receipt["pickup_alignment"]
    assert pa["initial_reacquire"]["attempted"] is True
    assert pa["initial_reacquire"]["used_z_lift"] is True
    assert pa["initial_reacquire"]["succeeded"] is True
    targets = {name: goal for name, goal, _ in phases}
    initial = chess_transfer.pinch_board_mm(targets["descend_approach"], bcal)[2]
    reacquired = chess_transfer.pinch_board_mm(targets["wrist_preclose_reacquire"], bcal)[2]
    assert 34 < initial < reacquired <= 49
    assert pa["final_error_mm"] <= 1.5


@pytest.mark.parametrize("mode", ["diverged", "no_progress", "threshold_1p5_strict"])
def test_stops_on_divergence_no_progress_and_keeps_1p5mm_threshold(
    tmp_path: Path, mode: str
) -> None:
    """Stops immediately on divergence or lack of progress, and never relaxes 1.5mm threshold."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq="D1",
        dst_sq="D2",
        overhead_bias_mm=(3.0, 0.0),
    )

    class _FaultObserver(_GuidedWristObserver):
        def check_preclose_alignment(self, arm_arg: SO101Arm, **kwargs: Any) -> WristAlignmentResult:
            res = super().check_preclose_alignment(arm_arg, **kwargs)
            if mode == "diverged" and self.w.preclose_calls == 2:
                res.df_err_mm = 3.6
                res.dr_err_mm = 0.0
                res.applied_df_mm = -3.6
                res.applied_dr_mm = 0.0
            elif mode == "no_progress" and self.w.preclose_calls == 2:
                res.df_err_mm = 2.9
                res.dr_err_mm = 0.0
                res.applied_df_mm = -2.9
                res.applied_dr_mm = 0.0
            elif mode == "threshold_1p5_strict":
                # Monotonically decreasing error that stalls at 1.52 mm (> 1.5 mm) at max_preclose_steps=2.
                vals = {1: 2.5, 2: 2.0, 3: 1.52}
                v = vals.get(self.w.preclose_calls, 1.52)
                res.df_err_mm = v
                res.dr_err_mm = 0.0
                res.applied_df_mm = -v
                res.applied_dr_mm = 0.0
            return res

    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D1",
            to_sq="D2",
            observer=_GuidedOverheadObserver(world),
            wrist_observer=_FaultObserver(world, bcal, bus=bus),
            use_wrist=True,
            board_cal=bcal,
            max_preclose_steps=2 if mode == "threshold_1p5_strict" else 5,
            speed_scale=30.0,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is False and receipt["aborted"] is True
    assert receipt["stage"] == "wrist_preclose_align"
    assert receipt["error"] == "unconfirmed_wrist_correction"
    pa = receipt["pickup_alignment"]
    assert pa["converged"] is False
    assert pa["safe_retreat_ok"] is True
    expected_stop = {
        "diverged": "diverged",
        "no_progress": "no_measured_progress",
        "threshold_1p5_strict": "max_steps_exhausted",
    }[mode]
    assert pa["stop_reason"] == expected_stop
    if mode in ("diverged", "no_progress"):
        assert pa["steps_executed"] == 1
    else:
        assert pa["steps_executed"] == 2
        assert pa["final_error_mm"] == pytest.approx(1.52, abs=1e-3)
    names = [p[0] for p in phases]
    assert "grasp_close" not in names and "descend_to_grasp" not in names
    assert "unfold_return" in names
    assert receipt["state"]["awake"] is False


@pytest.mark.parametrize(
    "bad_kind,expected_error",
    [
        ("nan_err", "invalid_wrist_alignment_observation"),
        ("contradictory_sign", "invalid_wrist_alignment_observation"),
        ("persistent_stale_seq", "invalid_wrist_alignment_observation"),
        ("none_obs", "invalid_wrist_alignment_observation"),
        ("clamped", "wrist_observation_outside_calibration"),
        ("z_gate", "wrist_observation_outside_calibration"),
        ("pawn_missing", "preclose_pawn_missing"),
        ("persistent_recheck_spread", "unconfirmed_wrist_correction"),
    ],
)
def test_invalid_observations_and_gates_fail_closed_with_safe_retreat(
    tmp_path: Path, bad_kind: str, expected_error: str
) -> None:
    """Every malformed, stale, out-of-calibration, or unverified observation fails closed cleanly."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq="D1",
        dst_sq="D2",
        overhead_bias_mm=(2.5, 0.0),
    )

    class _BadObserver(_GuidedWristObserver):
        def check_preclose_alignment(self, arm_arg: SO101Arm, **kwargs: Any) -> Any:
            res = super().check_preclose_alignment(arm_arg, **kwargs)
            if bad_kind == "none_obs":
                return None
            if bad_kind == "nan_err":
                res.df_err_mm = float("nan")
                return res
            if bad_kind == "contradictory_sign":
                res.df_err_mm = 3.0
                res.applied_df_mm = 3.0  # Opposite of required -df_err
                return res
            if bad_kind == "clamped":
                res.clamped = True
                return res
            if bad_kind == "z_gate":
                res.reason = "preclose_verified_z_gate:55.0mm"
                return res
            if bad_kind == "pawn_missing":
                res.pawn_detected = False
                return res
            if bad_kind == "persistent_stale_seq":
                res.frame_seq = 500  # Never advances after call 1
                return res
            if bad_kind == "persistent_recheck_spread" and self.w.preclose_calls >= 2:
                res.ok = False
                res.occluded = False
                res.reason = "preclose_frame_spread_exceeded"
                return res
            return res

    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D1",
            to_sq="D2",
            observer=_GuidedOverheadObserver(world),
            wrist_observer=_BadObserver(world, bcal, bus=bus),
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is False and receipt["aborted"] is True
    assert receipt["error"] == expected_error
    assert receipt["pickup_alignment"]["safe_retreat_ok"] is True
    names = [p[0] for p in phases]
    assert "grasp_close" not in names and "descend_to_grasp" not in names
    assert "unfold_return" in names
    assert receipt["state"]["awake"] is False


@pytest.mark.usefixtures("no_default_pickup_offset")
def test_invalid_arguments_and_neighbor_bounds_fail_closed(tmp_path: Path) -> None:
    """Invalid control arguments raise ValueError pre-motion; neighbor collision aborts safely."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq="D1",
        dst_sq="D2",
        start_offset_mm=(0.0, 0.0),
        overhead_bias_mm=(16.5, 0.0),
    )
    wobs = _GuidedWristObserver(world, bcal, bus=bus)
    ov = _GuidedOverheadObserver(world)
    try:
        for bad_steps in (0, -2, 13, True):
            with pytest.raises(ValueError, match="max_preclose_steps"):
                chess_transfer.run_observed_transfer(
                    arm,
                    from_sq="D1",
                    to_sq="D2",
                    observer=ov,
                    wrist_observer=wobs,
                    use_wrist=True,
                    board_cal=bcal,
                    max_preclose_steps=bad_steps,  # type: ignore[arg-type]
                )
        for bad_reacq in (0, -1, False):
            with pytest.raises(ValueError, match="max_reacquire_attempts"):
                chess_transfer.run_observed_transfer(
                    arm,
                    from_sq="D1",
                    to_sq="D2",
                    observer=ov,
                    wrist_observer=wobs,
                    use_wrist=True,
                    board_cal=bcal,
                    max_reacquire_attempts=bad_reacq,  # type: ignore[arg-type]
                )
        assert not arm.read_state().awake
        assert phases == []

        # Neighbor collision risk on Step 1: D1 at +17.5mm with neighbor E1 at -6.0mm starts safe
        # (~17.9mm >= 15.0mm), while a +3.5mm step toward E1 drops clearance to ~14.4mm < 15.0mm.
        world.overhead_bias = (17.5, 0.0)
        world.neighbors_mm = {"E1": (-6.0, 0.0)}

        class _PushOutObserver(_GuidedWristObserver):
            def check_preclose_alignment(self, arm_arg: SO101Arm, **kwargs: Any) -> WristAlignmentResult:
                res = super().check_preclose_alignment(arm_arg, **kwargs)
                res.df_err_mm = -8.5
                res.dr_err_mm = 0.0
                res.applied_df_mm = 5.5
                res.applied_dr_mm = 0.0
                return res

        r_oob = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D1",
            to_sq="D2",
            observer=ov,
            wrist_observer=_PushOutObserver(world, bcal, bus=bus),
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
        )
        assert r_oob["ok"] is False and r_oob["aborted"] is True
        assert r_oob["error"] == "preclose_correction_out_of_bounds"
        assert r_oob["pickup_alignment"]["stop_reason"] == "out_of_bounds"
        assert r_oob["pickup_alignment"]["steps_executed"] == 0
        assert r_oob["pickup_alignment"]["safe_retreat_ok"] is True
        assert "grasp_close" not in [p[0] for p in phases]
        assert r_oob["state"]["awake"] is False
    finally:
        arm.disconnect()


def test_estop_during_guided_align_halts_immediately_without_extra_motion(tmp_path: Path) -> None:
    """An E-STOP during a guided preclose step halts immediately and never continues or retracts."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path,
        src_sq="D1",
        dst_sq="D2",
        overhead_bias_mm=(3.5, 2.5),
    )
    orig_move = arm.move_trajectory

    def _estop_on_align(segments: Any, **kwargs: Any) -> dict[str, Any]:
        names = [n for n, _, _ in segments]
        if "wrist_preclose_align" in names:
            arm.estop()
            return {"ok": False, "aborted": True, "phases_completed": 0, "state": arm.read_state().to_dict()}
        return orig_move(segments, **kwargs)

    arm.move_trajectory = _estop_on_align  # type: ignore[method-assign]
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm,
            from_sq="D1",
            to_sq="D2",
            observer=_GuidedOverheadObserver(world),
            wrist_observer=_GuidedWristObserver(world, bcal, bus=bus),
            use_wrist=True,
            board_cal=bcal,
            speed_scale=30.0,
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is False and receipt["aborted"] is True
    assert receipt["error"] == "aborted_during_align"
    assert receipt["pickup_alignment"]["stop_reason"] == "interrupted"
    assert "unfold_return" not in [p[0] for p in phases]
    assert "grasp_close" not in [p[0] for p in phases]
    assert receipt["state"]["estop_triggered"] is True


@pytest.mark.parametrize("neighbor_mm,refused", [((-6.95, -2.43), True), ((6.0, 0.0), False)])
def test_default_pickup_offset_keeps_the_neighbor_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, neighbor_mm: tuple[float, float], refused: bool
) -> None:
    """The offset applied by default must be reported, and a step too near a neighbor still refused."""
    bcal, world, bus, arm, phases = _make_harness(
        tmp_path, src_sq="D1", dst_sq="D2", start_offset_mm=(0.0, 0.0), overhead_bias_mm=(17.5, 0.0)
    )
    world.neighbors_mm = {"E1": neighbor_mm}
    wobs = _GuidedWristObserver(world, bcal, bus=bus)
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "board_id": bcal.calibration_id,
        "wrist_id": wobs.calibration.calibration_id,
        "pickup_by_square_mm": {"D1": [-0.95, -2.43]},
    }), encoding="utf-8")
    monkeypatch.setattr(chess_transfer, "RELEASE_PROFILE_PATH", profile)
    look = wobs.check_preclose_alignment

    def push_toward_neighbor(arm_arg: SO101Arm, **kwargs: Any) -> WristAlignmentResult:
        res = look(arm_arg, **kwargs)
        res.df_err_mm, res.dr_err_mm = -8.5, 0.0
        res.applied_df_mm, res.applied_dr_mm = 5.5, 0.0
        return res

    monkeypatch.setattr(wobs, "check_preclose_alignment", push_toward_neighbor)
    try:
        receipt = chess_transfer.run_observed_transfer(
            arm, from_sq="D1", to_sq="D2", observer=_GuidedOverheadObserver(world), wrist_observer=wobs,
            use_wrist=True, board_cal=bcal, speed_scale=30.0,
        )
    finally:
        arm.disconnect()
    pa = receipt["pickup_alignment"]
    assert pa["approach_bias_source"] == "exact_square"
    assert pa["approach_bias_mm"] == [-0.95, -2.43]
    assert receipt["ok"] is False and "grasp_close" not in [p[0] for p in phases]
    if refused:
        assert receipt["error"] == "preclose_correction_out_of_bounds"
        assert (pa["stop_reason"], pa["steps_executed"]) == ("out_of_bounds", 0)
    else:
        assert pa["steps_executed"] == 1  # a clear neighbor does not block the step
