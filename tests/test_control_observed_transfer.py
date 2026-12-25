"""Offline simulation tests for fail-closed observed-position and in-hand compensated transfers."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.board_calibration import (
    BOARD_FILES,
    BOARD_RANKS,
    BoardCalibration,
    audit_calibration_consistency,
    load_board_calibration,
)
from sim2claw.control.chess_transfer import (
    IK_GRASP_Z_M,
    IK_INSPECT_Z_M,
    IK_PLACE_Z_M,
    MIN_HELD_GRIPPER_PCT,
    jaw_tip_clearances_mm,
    pinch_board_mm,
    plan_transfer,
    run_observed_transfer,
    solve_square_ik,
    square_ik_error_mm,
)
from sim2claw.control.poses import (
    JOINTS,
    REST_RAW,
    load_calibration,
    pose_raw_to_user,
    user_to_raw,
)

try:
    from sim2claw.control.board_observer import InHandOffsetMeasurement, PawnObservation
except ImportError:

    @dataclass(frozen=True)
    class PawnObservation:  # type: ignore[no-redef]
        ok: bool
        square: str
        status: str
        reason: str
        df_mm: float | None
        dr_mm: float | None
        uncertainty_mm: float
        attempts: int
        reacquired: bool
        source: str
        grid_rmse_mm: float | None
        foot_refined: bool
        neighbors_mm: dict[str, tuple[float, float]]
        frame_path: str | None = None
        diagnostics: dict[str, Any] = field(default_factory=dict)

    @dataclass(frozen=True)
    class InHandOffsetMeasurement:  # type: ignore[no-redef]
        ok: bool
        reason: str
        held_df_mm: float
        held_dr_mm: float
        uncertainty_mm: float
        pawn_detected: bool
        clamped: bool
        frame_path: str | None = None
        diagnostics: dict[str, Any] = field(default_factory=dict)


def _square_center_board_xy_mm(square: str, board_cal: BoardCalibration) -> tuple[float, float]:
    pt = board_cal.square_center_world(square, z_above_board_m=0.0)
    bx, by, _ = board_cal.world_to_board_mm(pt, anchor_square="center")
    return bx, by


def _board_xy_to_square_offset(
    x_mm: float, y_mm: float, board_cal: BoardCalibration
) -> tuple[str, float, float]:
    best_sq = "C1"
    best_d = float("inf")
    best_df = 0.0
    best_dr = 0.0
    for f in BOARD_FILES:
        for r in BOARD_RANKS:
            sq = f"{f}{r}"
            cx, cy = _square_center_board_xy_mm(sq, board_cal)
            df, dr = x_mm - cx, y_mm - cy
            d = math.hypot(df, dr)
            if d < best_d:
                best_d = d
                best_sq = sq
                best_df = df
                best_dr = dr
    return best_sq, best_df, best_dr


class PawnSimArmBus(MockArmBus):
    """MockArmBus coupled to MuJoCo FK that simulates physical pawn pickup, closure shift, and drop."""

    def __init__(
        self,
        board_cal: BoardCalibration,
        pawns: Mapping[str, tuple[float, float]],
        *,
        closure_shift_mm: tuple[float, float] = (0.0, 0.0),
        air_grasp: bool = False,
        air_grasp_gripper_pct: float = 0.5,
        held_gripper_floor_pct: float = 4.0,
    ) -> None:
        super().__init__()
        self.board_cal = board_cal
        self.joint_cal = load_calibration()
        self.pawns: dict[str, tuple[float, float]] = {
            sq.upper(): (float(v[0]), float(v[1])) for sq, v in pawns.items()
        }
        self.closure_shift_mm = (float(closure_shift_mm[0]), float(closure_shift_mm[1]))
        self.air_grasp = bool(air_grasp)
        self.air_grasp_gripper_pct = float(air_grasp_gripper_pct)
        self.held_gripper_floor_pct = float(held_gripper_floor_pct)
        self.held_pawn: bool = False
        self.held_offset_mm: tuple[float, float] = (0.0, 0.0)
        self.grasp_pinch_board_mm: tuple[float, float, float] | None = None
        self.grasp_residual_mm: float | None = None
        self.release_pinch_board_mm: tuple[float, float, float] | None = None
        self.dropped_square: str | None = None
        self.dropped_offset_mm: tuple[float, float] | None = None
        self._held_floor_raw = user_to_raw("gripper", self.held_gripper_floor_pct, self.joint_cal)
        self._air_floor_raw = user_to_raw("gripper", self.air_grasp_gripper_pct, self.joint_cal)

    def write_goal_raw(self, goals: Mapping[str, int]) -> None:
        super().write_goal_raw(goals)
        if "gripper" not in goals:
            return
        if self.torque_enabled.get("gripper", 0) != 1 or self.torque_limit.get("gripper", 0) <= 0:
            return

        pose = pose_raw_to_user(self.positions_raw, self.joint_cal)
        goal_grip_pct = pose_raw_to_user({**self.positions_raw, "gripper": int(goals["gripper"])}, self.joint_cal)[
            "gripper"
        ]

        if goal_grip_pct <= 2.0:
            if not self.held_pawn and not self.air_grasp:
                px, py, pz = pinch_board_mm(pose, self.board_cal)
                if pz <= 22.0:
                    # Capture pawn if pinch point is within physical capture window
                    for sq, (df, dr) in list(self.pawns.items()):
                        cx, cy = _square_center_board_xy_mm(sq, self.board_cal)
                        pawn_x, pawn_y = cx + df, cy + dr
                        res_f = pawn_x - px
                        res_r = pawn_y - py
                        if math.hypot(res_f, res_r) <= 14.0:
                            del self.pawns[sq]
                            self.held_pawn = True
                            self.grasp_pinch_board_mm = (px, py, pz)
                            self.grasp_residual_mm = math.hypot(res_f, res_r)
                            self.held_offset_mm = (
                                res_f + self.closure_shift_mm[0],
                                res_r + self.closure_shift_mm[1],
                            )
                            break
            if self.held_pawn:
                self.positions_raw["gripper"] = max(self.positions_raw["gripper"], self._held_floor_raw)
            elif self.air_grasp:
                self.positions_raw["gripper"] = max(self.positions_raw["gripper"], self._air_floor_raw)
        elif goal_grip_pct >= 12.0 and self.held_pawn:
            rx, ry, rz = pinch_board_mm(pose, self.board_cal)
            self.release_pinch_board_mm = (rx, ry, rz)
            final_x = rx + self.held_offset_mm[0]
            final_y = ry + self.held_offset_mm[1]
            sq, df, dr = _board_xy_to_square_offset(final_x, final_y, self.board_cal)
            self.pawns[sq] = (df, dr)
            self.dropped_square = sq
            self.dropped_offset_mm = (df, dr)
            self.held_pawn = False


class SimulatedBoardObserver:
    """Deterministic simulated BoardObserver matching the exact board_observer.py contract."""

    def __init__(
        self,
        bus: PawnSimArmBus,
        *,
        transient_ambiguities: int = 0,
        persistent_failure_status: str | None = None,
        persistent_failure_reason: str = "multiple_candidates",
        in_hand_override: InHandOffsetMeasurement | None = None,
    ) -> None:
        self.bus = bus
        self.transient_ambiguities = int(transient_ambiguities)
        self.persistent_failure_status = persistent_failure_status
        self.persistent_failure_reason = persistent_failure_reason
        self.in_hand_override = in_hand_override
        self.capture_reference_calls = 0
        self.observe_calls = 0
        self.in_hand_calls = 0
        self.verify_calls = 0
        self.last_in_hand_args: dict[str, Any] | None = None

    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]:
        self.capture_reference_calls += 1
        return {"reference_id": f"sim_ref_{self.capture_reference_calls}", "save_dir": str(save_dir) if save_dir else None}

    def _neighbors_for(self, sq: str) -> dict[str, tuple[float, float]]:
        return {k: v for k, v in self.bus.pawns.items() if k != sq}

    def observe_pawn_for_transfer(
        self,
        from_sq: str,
        to_sq: str,
        *,
        max_attempts: int = 3,
        save_dir: Path | None = None,
    ) -> tuple[PawnObservation, PawnObservation]:
        self.observe_calls += 1
        src = from_sq.upper()
        dst = to_sq.upper()

        if self.persistent_failure_status is not None:
            src_obs = PawnObservation(
                ok=False,
                square=src,
                status=self.persistent_failure_status,
                reason=self.persistent_failure_reason,
                df_mm=None,
                dr_mm=None,
                uncertainty_mm=99.0,
                attempts=max_attempts,
                reacquired=False,
                source="sim_observer",
                grid_rmse_mm=0.3,
                foot_refined=False,
                neighbors_mm=self._neighbors_for(src),
            )
        else:
            attempts = min(max_attempts, 1 + self.transient_ambiguities)
            if self.transient_ambiguities >= max_attempts:
                src_obs = PawnObservation(
                    ok=False,
                    square=src,
                    status="ambiguous",
                    reason="multiple_candidates",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=99.0,
                    attempts=max_attempts,
                    reacquired=False,
                    source="sim_observer",
                    grid_rmse_mm=0.3,
                    foot_refined=False,
                    neighbors_mm=self._neighbors_for(src),
                )
            elif src in self.bus.pawns:
                df, dr = self.bus.pawns[src]
                src_obs = PawnObservation(
                    ok=True,
                    square=src,
                    status="occupied",
                    reason="ok",
                    df_mm=df,
                    dr_mm=dr,
                    uncertainty_mm=0.4,
                    attempts=attempts,
                    reacquired=self.transient_ambiguities > 0,
                    source="sim_observer",
                    grid_rmse_mm=0.25,
                    foot_refined=True,
                    neighbors_mm=self._neighbors_for(src),
                )
            else:
                src_obs = PawnObservation(
                    ok=False,
                    square=src,
                    status="empty",
                    reason="source_square_empty",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=0.4,
                    attempts=attempts,
                    reacquired=False,
                    source="sim_observer",
                    grid_rmse_mm=0.25,
                    foot_refined=False,
                    neighbors_mm=self._neighbors_for(src),
                )

        if dst in self.bus.pawns:
            ddf, ddr = self.bus.pawns[dst]
            dst_obs = PawnObservation(
                ok=True,
                square=dst,
                status="occupied",
                reason="occupied",
                df_mm=ddf,
                dr_mm=ddr,
                uncertainty_mm=0.4,
                attempts=1,
                reacquired=False,
                source="sim_observer",
                grid_rmse_mm=0.25,
                foot_refined=True,
                neighbors_mm=self._neighbors_for(dst),
            )
        else:
            dst_obs = PawnObservation(
                ok=True,
                square=dst,
                status="empty",
                reason="empty",
                df_mm=None,
                dr_mm=None,
                uncertainty_mm=0.4,
                attempts=1,
                reacquired=False,
                source="sim_observer",
                grid_rmse_mm=0.25,
                foot_refined=False,
                neighbors_mm=self._neighbors_for(dst),
            )

        return src_obs, dst_obs

    def measure_in_hand_offset(
        self,
        *,
        target_sq: str,
        fk_pinch_board_mm: tuple[float, float, float],
        z_base_mm: float,
        reference: dict[str, Any] | None = None,
        save_dir: Path | None = None,
    ) -> InHandOffsetMeasurement:
        self.in_hand_calls += 1
        self.last_in_hand_args = {
            "target_sq": target_sq,
            "fk_pinch_board_mm": fk_pinch_board_mm,
            "z_base_mm": z_base_mm,
            "reference": reference,
        }
        if self.in_hand_override is not None:
            return self.in_hand_override
        if not self.bus.held_pawn:
            return InHandOffsetMeasurement(
                ok=True,
                reason="pawn_not_detected",
                held_df_mm=0.0,
                held_dr_mm=0.0,
                uncertainty_mm=0.5,
                pawn_detected=False,
                clamped=False,
            )
        return InHandOffsetMeasurement(
            ok=True,
            reason="ok",
            held_df_mm=self.bus.held_offset_mm[0],
            held_dr_mm=self.bus.held_offset_mm[1],
            uncertainty_mm=0.35,
            pawn_detected=True,
            clamped=False,
        )

    def verify_post_release(
        self,
        from_sq: str,
        to_sq: str,
        *,
        before_neighbors_mm: Mapping[str, tuple[float, float]] | None = None,
        save_dir: Path | None = None,
    ) -> dict[str, Any]:
        self.verify_calls += 1
        src = from_sq.upper()
        dst = to_sq.upper()
        src_empty = src not in self.bus.pawns
        dst_pos = self.bus.pawns.get(dst)
        dst_occupied = dst_pos is not None
        radial_err = math.hypot(dst_pos[0], dst_pos[1]) if dst_pos is not None else None
        neighbors_intact = True
        if before_neighbors_mm:
            for nsq, (bf, br) in before_neighbors_mm.items():
                cur = self.bus.pawns.get(nsq.upper())
                if cur is None or math.hypot(cur[0] - bf, cur[1] - br) > 1.0:
                    neighbors_intact = False
        return {
            "ok": bool(src_empty and dst_occupied and neighbors_intact),
            "from_sq": src,
            "to_sq": dst,
            "source_empty": src_empty,
            "destination_occupied": dst_occupied,
            "dst_df_mm": round(dst_pos[0], 3) if dst_pos is not None else None,
            "dst_dr_mm": round(dst_pos[1], 3) if dst_pos is not None else None,
            "radial_err_mm": round(radial_err, 3) if radial_err is not None else None,
            "neighbors_intact": neighbors_intact,
        }


def test_updated_board_calibration_and_place_z_clearances() -> None:
    bcal = load_board_calibration()
    audit = audit_calibration_consistency(bcal)
    assert audit["ok"] is True
    assert bcal.gripper_model["open_cmd_pct"] == pytest.approx(24.0)
    assert len(bcal.history) >= 1
    assert abs(bcal.history[-1]["applied_delta"]["df_mm"]) <= 5.0
    assert abs(bcal.history[-1]["applied_delta"]["dr_mm"]) <= 5.0
    assert 0.014 <= IK_PLACE_Z_M <= 0.020

    # Verify jaw tip clearances across C1..E4 and pinch_board_mm round-trip accuracy
    for f in "CDE":
        for r in "1234":
            sq = f"{f}{r}"
            pose = solve_square_ik(sq, z_offset_m=IK_PLACE_Z_M, gripper_pct=0.0, board_cal=bcal)
            clr = jaw_tip_clearances_mm(pose, board_cal=bcal)
            if r in "123":
                assert clr["min_tip_z_mm"] >= 13.5, f"{sq}: {clr}"
            else:
                assert clr["min_tip_z_mm"] >= 11.5, f"{sq}: {clr}"
            px, py, pz = pinch_board_mm(pose, bcal)
            cx, cy = _square_center_board_xy_mm(sq, bcal)
            assert math.hypot(px - cx, py - cy) < 0.2
            assert pz == pytest.approx(IK_PLACE_Z_M * 1000.0, abs=0.2)

    # Verify plan_transfer optional src_offset_mm / dst_offset_mm
    cal = load_calibration()
    rest = pose_raw_to_user(REST_RAW, cal)
    plan = plan_transfer(
        "C1",
        "C2",
        rest,
        cal=cal,
        board_cal=bcal,
        src_offset_mm=(8.0, -5.0),
        dst_offset_mm=(-6.0, 4.0),
    )
    by_phase = {name: pose for name, pose, _ in plan}
    assert square_ik_error_mm("C1", by_phase["descend_to_grasp"], z_offset_m=IK_GRASP_Z_M, df_mm=8.0, dr_mm=-5.0, board_cal=bcal) < 0.5
    assert square_ik_error_mm("C2", by_phase["lower_to_place"], z_offset_m=IK_PLACE_Z_M, df_mm=-6.0, dr_mm=4.0, board_cal=bcal) < 0.5


@pytest.mark.parametrize(
    "from_sq,to_sq,offset_mm",
    [
        ("C1", "C2", (10.0, 0.0)),
        ("C2", "D2", (-10.0, 0.0)),
        ("D2", "C3", (0.0, 10.0)),
        ("B1", "B2", (0.0, -10.0)),
        ("C2", "C1", (8.0, -8.0)),
    ],
)
def test_observed_transfer_offset_pawns_five_directions_and_multi_squares(
    tmp_path: Path,
    from_sq: str,
    to_sq: str,
    offset_mm: tuple[float, float],
) -> None:
    bcal = load_board_calibration()
    # Add a safe neighbor pawn on an unrelated square to ensure neighbor tracking stays intact
    neighbor_sq = "E1" if from_sq != "E1" and to_sq != "E1" else "A1"
    bus = PawnSimArmBus(bcal, {from_sq: offset_mm, neighbor_sq: (0.0, 0.0)})
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "telemetry")
    arm.connect()
    obs = SimulatedBoardObserver(bus)
    ev_dir = tmp_path / f"evidence_{from_sq}_{to_sq}"

    try:
        res = run_observed_transfer(
            arm,
            from_sq=from_sq,
            to_sq=to_sq,
            observer=obs,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=100.0,
            compensate_in_hand=True,
            evidence_dir=ev_dir,
        )
        assert res["ok"] is True
        assert res["aborted"] is False
        assert res["stage"] == "completed"
        assert res["held_gripper_pct"] >= MIN_HELD_GRIPPER_PCT
        assert len(res["telemetry_paths"]) == 3
        for p in res["telemetry_paths"]:
            assert Path(p).exists()

        # Grasp IK targeted the observed offset pawn center to < 0.5 mm
        assert bus.grasp_residual_mm is not None
        assert bus.grasp_residual_mm < 0.5

        # Final placement landed <= 0.5 mm from destination center
        pv = res["post_release_verification"]
        assert pv["ok"] is True
        assert pv["source_empty"] is True
        assert pv["destination_occupied"] is True
        assert pv["radial_err_mm"] <= 0.5
        assert pv["neighbors_intact"] is True

        # Inspect height passed correctly to observer
        assert obs.last_in_hand_args is not None
        expected_z_base = IK_INSPECT_Z_M * 1000.0 - float(bcal.gripper_model["grasp_z_mm"])
        assert obs.last_in_hand_args["fk_pinch_board_mm"][2] == pytest.approx(IK_INSPECT_Z_M * 1000.0, abs=1.0)
        assert obs.last_in_hand_args["z_base_mm"] == pytest.approx(expected_z_base, abs=1.0)

        # Structured receipt persisted cleanly
        receipt_path = ev_dir / "trial_receipt.json"
        assert receipt_path.exists()
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert saved["ok"] is True
        assert saved["from_sq"] == from_sq
        assert saved["to_sq"] == to_sq

        # Parked & softly put to sleep
        assert all(v == 0 for v in bus.torque_enabled.values())
    finally:
        arm.disconnect()


@pytest.mark.parametrize(
    "shift_mm",
    [
        (11.3, 0.0),   # Run 2 cam-out right squirt
        (-8.0, 0.0),   # Left in-hand shift
        (6.0, -7.0),   # Diagonal in-hand shift
    ],
)
def test_in_hand_compensation_cancels_closure_shift(
    tmp_path: Path,
    shift_mm: tuple[float, float],
) -> None:
    bcal = load_board_calibration()
    expected_mag = math.hypot(shift_mm[0], shift_mm[1])

    # Uncompensated run leaves the full closure shift error on destination square
    bus_uncomp = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)}, closure_shift_mm=shift_mm)
    arm_uncomp = SO101Arm(bus=bus_uncomp, telemetry_root=tmp_path / "uncomp")
    arm_uncomp.connect()
    obs_uncomp = SimulatedBoardObserver(bus_uncomp)
    try:
        res_uncomp = run_observed_transfer(
            arm_uncomp,
            from_sq="C1",
            to_sq="C2",
            observer=obs_uncomp,
            board_cal=bcal,
            speed_scale=100.0,
            compensate_in_hand=False,
        )
        assert res_uncomp["ok"] is True
        assert res_uncomp["release_compensation_mm"]["applied"] is False
        assert obs_uncomp.in_hand_calls == 0
        uncomp_err = res_uncomp["post_release_verification"]["radial_err_mm"]
        assert uncomp_err == pytest.approx(expected_mag, abs=0.6)
    finally:
        arm_uncomp.disconnect()

    # Compensated run measures shift in Stage 2 and cancels it cleanly to < 0.5 mm
    bus_comp = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)}, closure_shift_mm=shift_mm)
    arm_comp = SO101Arm(bus=bus_comp, telemetry_root=tmp_path / "comp")
    arm_comp.connect()
    obs_comp = SimulatedBoardObserver(bus_comp)
    try:
        res_comp = run_observed_transfer(
            arm_comp,
            from_sq="C1",
            to_sq="C2",
            observer=obs_comp,
            board_cal=bcal,
            speed_scale=100.0,
            compensate_in_hand=True,
        )
        assert res_comp["ok"] is True
        assert obs_comp.in_hand_calls == 1
        comp_rec = res_comp["release_compensation_mm"]
        assert comp_rec["applied"] is True
        assert comp_rec["df_mm"] == pytest.approx(-shift_mm[0], abs=0.5)
        assert comp_rec["dr_mm"] == pytest.approx(-shift_mm[1], abs=0.5)
        assert res_comp["post_release_verification"]["radial_err_mm"] < 0.5
    finally:
        arm_comp.disconnect()


def test_ambiguity_reacquisition_and_fail_closed_gates(tmp_path: Path) -> None:
    bcal = load_board_calibration()

    # 1. Transient ambiguity resolves on retry -> succeeds with reacquired=True
    bus_ok = PawnSimArmBus(bcal, {"C1": (5.0, -3.0)})
    arm_ok = SO101Arm(bus=bus_ok, telemetry_root=tmp_path / "reacquire")
    arm_ok.connect()
    obs_ok = SimulatedBoardObserver(bus_ok, transient_ambiguities=1)
    try:
        res = run_observed_transfer(
            arm_ok, from_sq="C1", to_sq="C2", observer=obs_ok, board_cal=bcal, speed_scale=100.0
        )
        assert res["ok"] is True
        assert res["source_observation"]["reacquired"] is True
        assert res["source_observation"]["attempts"] == 2
        assert res["post_release_verification"]["radial_err_mm"] < 0.5
    finally:
        arm_ok.disconnect()

    # 2. Persistent ambiguity ("multiple_candidates" and "occluded") -> fails closed, arm never woken/moved
    for status, reason in (("ambiguous", "multiple_candidates"), ("occluded", "hand_occluding_square")):
        bus_fail = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)})
        arm_fail = SO101Arm(bus=bus_fail, telemetry_root=tmp_path / f"fail_{status}")
        arm_fail.connect()
        obs_fail = SimulatedBoardObserver(
            bus_fail, persistent_failure_status=status, persistent_failure_reason=reason
        )
        try:
            res = run_observed_transfer(
                arm_fail, from_sq="C1", to_sq="C2", observer=obs_fail, board_cal=bcal, speed_scale=100.0
            )
            assert res["ok"] is False
            assert res["aborted"] is True
            assert res["stage"] == "observe_source"
            assert res["error"] == reason
            assert bus_fail.torque_enable_history == []
            assert bus_fail.positions_raw == REST_RAW
            assert res["telemetry_paths"] == []
        finally:
            arm_fail.disconnect()

    # 3. Destination already occupied -> fails closed, arm never woken/moved
    bus_occ = PawnSimArmBus(bcal, {"C1": (0.0, 0.0), "C2": (0.0, 0.0)})
    arm_occ = SO101Arm(bus=bus_occ, telemetry_root=tmp_path / "dst_occ")
    arm_occ.connect()
    obs_occ = SimulatedBoardObserver(bus_occ)
    try:
        res = run_observed_transfer(
            arm_occ, from_sq="C1", to_sq="C2", observer=obs_occ, board_cal=bcal, speed_scale=100.0
        )
        assert res["ok"] is False
        assert res["aborted"] is True
        assert res["stage"] == "observe_destination"
        assert res["error"] == "destination_occupied"
        assert bus_occ.torque_enable_history == []
        assert bus_occ.positions_raw == REST_RAW
    finally:
        arm_occ.disconnect()

    # 4. Source offset out of bounds -> fails closed, arm never woken/moved
    bus_oob = PawnSimArmBus(bcal, {"C1": (15.0, 15.0)})
    arm_oob = SO101Arm(bus=bus_oob, telemetry_root=tmp_path / "oob")
    arm_oob.connect()
    obs_oob = SimulatedBoardObserver(bus_oob)
    try:
        res = run_observed_transfer(
            arm_oob, from_sq="C1", to_sq="C2", observer=obs_oob, board_cal=bcal, speed_scale=100.0
        )
        assert res["ok"] is False
        assert res["stage"] == "observe_source"
        assert res["error"] == "source_offset_out_of_bounds"
        assert bus_oob.torque_enable_history == []
    finally:
        arm_oob.disconnect()

    # 5. Neighbor collision (< 15 mm lateral separation along file) -> fails closed before waking arm
    bus_col = PawnSimArmBus(bcal, {"C1": (14.0, 0.0), "D1": (-14.0, 0.0)})
    arm_col = SO101Arm(bus=bus_col, telemetry_root=tmp_path / "neighbor_col")
    arm_col.connect()
    obs_col = SimulatedBoardObserver(bus_col)
    try:
        res = run_observed_transfer(
            arm_col, from_sq="C1", to_sq="C2", observer=obs_col, board_cal=bcal, speed_scale=100.0
        )
        assert res["ok"] is False
        assert res["stage"] == "neighbor_clearance"
        assert res["error"] == "neighbor_clearance_collision_risk"
        assert res["neighbor_clearance_mm"] < 15.0
        assert bus_col.torque_enable_history == []
    finally:
        arm_col.disconnect()


def test_air_grasp_detection_aborts_before_release_and_parks_safely(tmp_path: Path) -> None:
    bcal = load_board_calibration()
    bus = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)}, air_grasp=True, air_grasp_gripper_pct=0.5)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "air_grasp")
    arm.connect()
    obs = SimulatedBoardObserver(bus)

    try:
        res = run_observed_transfer(
            arm, from_sq="C1", to_sq="C2", observer=obs, board_cal=bcal, return_to_park=True, speed_scale=100.0
        )
        assert res["ok"] is False
        assert res["aborted"] is True
        assert res["stage"] == "pickup_verify"
        assert res["error"] == "air_grasp_detected"
        assert res["held_gripper_pct"] < MIN_HELD_GRIPPER_PCT
        assert obs.in_hand_calls == 0
        assert obs.verify_calls == 0
        assert bus.release_pinch_board_mm is None
        # Safely parked and put to sleep
        assert res["state"]["awake"] is False
        assert all(v == 0 for v in bus.torque_enabled.values())
        assert len(bus.torque_limit_history) > 0
    finally:
        arm.disconnect()


def test_in_hand_dropped_pawn_and_unavailable_measurement_fallback(tmp_path: Path) -> None:
    bcal = load_board_calibration()

    # Case A: in-hand verification confirms pawn was dropped -> abort cleanly to park
    bus_drop = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)})
    arm_drop = SO101Arm(bus=bus_drop, telemetry_root=tmp_path / "dropped")
    arm_drop.connect()
    obs_drop = SimulatedBoardObserver(
        bus_drop,
        in_hand_override=InHandOffsetMeasurement(
            ok=True,
            reason="pawn_not_detected",
            held_df_mm=0.0,
            held_dr_mm=0.0,
            uncertainty_mm=0.5,
            pawn_detected=False,
            clamped=False,
        ),
    )
    try:
        res = run_observed_transfer(
            arm_drop, from_sq="C1", to_sq="C2", observer=obs_drop, board_cal=bcal, speed_scale=100.0
        )
        assert res["ok"] is False
        assert res["aborted"] is True
        assert res["stage"] == "in_hand_verify"
        assert res["error"] == "pawn_dropped_in_hand"
        assert bus_drop.release_pinch_board_mm is None
        assert all(v == 0 for v in bus_drop.torque_enabled.values())
    finally:
        arm_drop.disconnect()

    # Case B: in-hand camera measurement unavailable (ok=False) -> fallback (0, 0) & complete safely
    bus_fb = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)})
    arm_fb = SO101Arm(bus=bus_fb, telemetry_root=tmp_path / "fallback")
    arm_fb.connect()
    obs_fb = SimulatedBoardObserver(
        bus_fb,
        in_hand_override=InHandOffsetMeasurement(
            ok=False,
            reason="camera_timeout",
            held_df_mm=0.0,
            held_dr_mm=0.0,
            uncertainty_mm=99.0,
            pawn_detected=False,
            clamped=False,
        ),
    )
    try:
        res = run_observed_transfer(
            arm_fb, from_sq="C1", to_sq="C2", observer=obs_fb, board_cal=bcal, speed_scale=100.0
        )
        assert res["ok"] is True
        assert res["stage"] == "completed"
        assert res["release_compensation_mm"]["applied"] is False
        assert res["release_compensation_mm"]["reason"] == "camera_timeout"
        assert res["post_release_verification"]["radial_err_mm"] < 0.5
    finally:
        arm_fb.disconnect()


def test_estop_during_observation_cannot_be_cleared_by_transfer(tmp_path: Path) -> None:
    bcal = load_board_calibration()
    bus = PawnSimArmBus(bcal, {"C2": (0.7, -1.9)})
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "stop_during_observation")
    arm.connect()
    obs = SimulatedBoardObserver(bus)
    observe = obs.observe_pawn_for_transfer
    enable = bus.write_torque_enable
    enabled_after_stop = []

    def stop_after_image(*args, **kwargs):
        pair = observe(*args, **kwargs)
        arm.estop()

        def track_enable(states):
            if any(states.values()):
                enabled_after_stop.append(dict(states))
            return enable(states)

        bus.write_torque_enable = track_enable
        return pair

    obs.observe_pawn_for_transfer = stop_after_image
    try:
        result = run_observed_transfer(
            arm, from_sq="C2", to_sq="C4", observer=obs, board_cal=bcal, speed_scale=100.0
        )
        assert obs.observe_calls > 0
        assert not enabled_after_stop
        assert result["aborted"] and not result["ok"]
        assert arm.read_state().estop_triggered
        assert bus.grasp_pinch_board_mm is None
        assert not any(bus.torque_enabled.values())
    finally:
        arm.disconnect()


def test_estop_mid_stage1_and_mid_stage2(tmp_path: Path) -> None:
    bcal = load_board_calibration()

    # E-STOP mid Stage 1 (during pick)
    bus1 = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)})
    arm1 = SO101Arm(bus=bus1, telemetry_root=tmp_path / "estop_s1")
    arm1.connect()
    obs1 = SimulatedBoardObserver(bus1)
    sleep_called_1 = False
    orig_sleep_1 = arm1.sleep

    def _track_sleep_1(*args, **kwargs):
        nonlocal sleep_called_1
        sleep_called_1 = True
        return orig_sleep_1(*args, **kwargs)

    arm1.sleep = _track_sleep_1  # type: ignore[method-assign]
    writes_1 = 0
    orig_write_1 = bus1.write_goal_raw

    def _estop_stage1(goals):
        nonlocal writes_1
        orig_write_1(goals)
        writes_1 += 1
        if writes_1 == 4:
            arm1.estop()

    bus1.write_goal_raw = _estop_stage1  # type: ignore[method-assign]
    try:
        res1 = run_observed_transfer(
            arm1, from_sq="C1", to_sq="C2", observer=obs1, board_cal=bcal, return_to_park=True, speed_scale=100.0
        )
        assert res1["ok"] is False
        assert res1["aborted"] is True
        assert res1["stage"] == "stage1_pick"
        assert sleep_called_1 is False
        assert obs1.in_hand_calls == 0
        assert all(v == 0 for v in bus1.torque_enabled.values())
    finally:
        arm1.disconnect()

    # E-STOP mid Stage 2 (after pickup succeeded, during carry/inspect trajectory)
    bus2 = PawnSimArmBus(bcal, {"C1": (0.0, 0.0)})
    arm2 = SO101Arm(bus=bus2, telemetry_root=tmp_path / "estop_s2")
    arm2.connect()
    obs2 = SimulatedBoardObserver(bus2)
    sleep_called_2 = False
    orig_sleep_2 = arm2.sleep

    def _track_sleep_2(*args, **kwargs):
        nonlocal sleep_called_2
        sleep_called_2 = True
        return orig_sleep_2(*args, **kwargs)

    arm2.sleep = _track_sleep_2  # type: ignore[method-assign]
    orig_move_traj_2 = arm2.move_trajectory
    traj_count = 0

    def _estop_on_second_stage(segments, *args, **kwargs):
        nonlocal traj_count
        traj_count += 1
        if traj_count == 2:
            # Trigger E-STOP mid-Stage-2 after first goal write of carry/inspect
            s2_writes = 0
            orig_w = bus2.write_goal_raw

            def _trigger_s2(goals):
                nonlocal s2_writes
                orig_w(goals)
                s2_writes += 1
                if s2_writes == 2:
                    arm2.estop()

            bus2.write_goal_raw = _trigger_s2  # type: ignore[method-assign]
        return orig_move_traj_2(segments, *args, **kwargs)

    arm2.move_trajectory = _estop_on_second_stage  # type: ignore[method-assign]
    try:
        res2 = run_observed_transfer(
            arm2, from_sq="C1", to_sq="C2", observer=obs2, board_cal=bcal, return_to_park=True, speed_scale=100.0
        )
        assert res2["ok"] is False
        assert res2["aborted"] is True
        assert res2["stage"] == "stage2_inspect"
        assert sleep_called_2 is False
        assert obs2.in_hand_calls == 0
        assert bus2.release_pinch_board_mm is None
        assert all(v == 0 for v in bus2.torque_enabled.values())
    finally:
        arm2.disconnect()


def test_post_release_unobserved_neighbor_preserves_refusal_with_mock_arm_bus(tmp_path: Path) -> None:
    """An unobserved neighbor at post-release verification must stay fail-closed
    (ok=False, aborted=False, stage='post_release_verification') on MockArmBus
    while distinguishing neighbor_observation_failure from confirmed disturbance.
    """
    bcal = load_board_calibration()
    bus = PawnSimArmBus(bcal, {"C1": (0.0, 0.0), "D1": (0.0, 0.0)})
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "unobs_neighbor")
    arm.connect()
    obs = SimulatedBoardObserver(bus)
    orig_verify = obs.verify_post_release

    def _unobserved_d1(*args, **kwargs):
        res = orig_verify(*args, **kwargs)
        res["ok"] = False
        res["neighbors_undisturbed"] = False
        res["neighbor_shifts_mm"] = {"D1": None}
        res["reason"] = "neighbors_unobserved:D1:occluded:occluded"
        res["failure_category"] = "neighbor_observation_failure"
        return res

    obs.verify_post_release = _unobserved_d1  # type: ignore[method-assign]
    try:
        res = run_observed_transfer(
            arm, from_sq="C1", to_sq="C2", observer=obs, board_cal=bcal, speed_scale=100.0
        )
        assert res["ok"] is False
        assert res["aborted"] is False
        assert res["stage"] == "post_release_verification"
        assert res["error"] == "unverified_transfer"
        pv = res["post_release_verification"]
        assert pv["failure_category"] == "neighbor_observation_failure"
        assert pv["reason"].startswith("neighbors_unobserved:D1:")
        assert all(v == 0 for v in bus.torque_enabled.values())
    finally:
        arm.disconnect()
