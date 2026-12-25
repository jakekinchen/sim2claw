"""Comprehensive offline tests for piece-aware SO-101 transfers (rook, asymmetric knight, pawn)."""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import chess_transfer as ct
from sim2claw.control import server as control_server
from sim2claw.control import wrist_observer as wo
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.board_calibration import load_board_calibration
from sim2claw.control.board_observer import InHandOffsetMeasurement, PawnObservation
from sim2claw.control.cameras import CameraFrame
from sim2claw.control.piece_profile import (
    PawnOnlyProfileMismatchError,
    PieceTransferSpec,
    asymmetric_width_bounds_mm,
    build_piece_transfer_spec,
    evaluate_oriented_jaw_neighbor_clearance,
    resolve_piece_transfer_spec,
)
from sim2claw.control.poses import JOINTS, joint_limits, load_calibration


def _encode_jpg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr)
    assert ok
    return bytes(buf.tobytes())


def _make_synthetic_piece_wrist_closed(
    *,
    held: bool = True,
    touching: bool = False,
    gap_px: int = 168,
    u_edge: float = 615.0,
    base_diam_px: int = 165,
    bg_val: int = 175,
    jaw_bgr: tuple[int, int, int] = (148, 146, 144),
    pad_mode: str = "neutral",
    occlude_rim: bool = False,
    noise_seed: int = 42,
) -> np.ndarray:
    """Synthetic 1280x720 wrist frame for arbitrary-width piece (rook/knight) on neutral or pink pads."""
    img = np.full((720, 1280, 3), bg_val, dtype=np.uint8)
    img[:, :140] = (24, 24, 24)
    rng = np.random.default_rng(noise_seed)
    tex = rng.integers(-6, 7, size=(470, 420, 1), dtype=np.int16)
    img[200:670, 340:760] = np.clip(img[200:670, 340:760].astype(np.int16) + tex, 0, 255).astype(np.uint8)

    if touching:
        if pad_mode == "pink":
            img[280:455, 360:510] = (145, 110, 210)
        else:
            img[235:595, 245:505] = jaw_bgr
            img[405:420, 355:505] = (18, 18, 20)
        return img

    y_top = 342
    y_bot = min(665, y_top + int(gap_px))
    cy_mid = (y_top + y_bot) // 2

    if pad_mode == "pink":
        img[max(200, y_top - 80) : y_top, 370:510] = (145, 110, 210)
        img[y_bot : min(705, y_bot + 75), 370:510] = (145, 110, 210)
    else:
        # Unpainted white fixed jaw (top) + black silicone pad
        img[230 : y_top - 6, 245:505] = jaw_bgr
        img[y_top - 6 : y_top, 355:505] = (18, 18, 20)
        # Unpainted white moving jaw (bottom) dynamically shifted down for wider piece
        img[y_bot : y_bot + 6, 355:505] = (18, 18, 20)
        img[y_bot + 6 : min(715, y_bot + 76), 310:505] = jaw_bgr

    if held:
        r_y = max(45, int(round(base_diam_px * 0.5)))
        cv2.rectangle(img, (365, y_top), (min(510, int(round(u_edge - 25))), y_bot), (16, 18, 22), -1)
        cv2.rectangle(
            img,
            (500, max(120, cy_mid - r_y)),
            (int(round(u_edge - 12)), min(700, cy_mid + r_y)),
            (16, 18, 22),
            -1,
        )
        cv2.ellipse(
            img,
            (int(round(u_edge - 34)), cy_mid),
            (34, r_y),
            0.0,
            0.0,
            360.0,
            (16, 18, 22),
            -1,
        )
        if occlude_rim:
            # Dark occluder right behind base rim
            img[max(100, cy_mid - r_y - 20) : min(710, cy_mid + r_y + 20), int(round(u_edge - 4)) : int(round(u_edge + 65))] = (
                22,
                24,
                28,
            )

    assert wo.is_bgr_frame_clean(img)
    return img


def _make_synthetic_piece_preclose(
    *,
    u_center: float = 550.0,
    v_center: float = 415.0,
    width_px: int = 80,
    height_px: int = 95,
    include_piece: bool = True,
    bg_bgr: tuple[int, int, int] = (182, 184, 188),
    jaw_bgr: tuple[int, int, int] = (152, 148, 146),
) -> np.ndarray:
    img = np.full((720, 1280, 3), bg_bgr, dtype=np.uint8)
    img[:, :120] = (24, 24, 24)
    img[220:356, 230:506] = jaw_bgr
    img[356:369, 410:506] = (18, 18, 20)
    if include_piece:
        x0 = int(round(u_center - width_px * 0.5))
        x1 = int(round(u_center + width_px * 0.5))
        y0 = int(round(v_center - height_px * 0.5))
        y1 = int(round(v_center + height_px * 0.5))
        cv2.rectangle(img, (x0, y0), (x1, y1), (20, 24, 34), -1)
    assert wo.is_bgr_frame_clean(img)
    return img


class _PieceSimBus(MockArmBus):
    """Offline mock bus with realistic piece-held gripper resistance floor and optional slip."""

    def __init__(self, *, held_aperture_pct: float = 11.4, slip_on_lift_pct: float | None = None) -> None:
        super().__init__()
        self.held_aperture_pct = float(held_aperture_pct)
        self.slip_on_lift_pct = slip_on_lift_pct
        self._cal = load_calibration()
        self._lifted = False
        self._closing = False

    def write_goal_raw(self, goals):  # type: ignore[override]
        adjusted = dict(goals)
        if "gripper" in adjusted:
            g_cal = self._cal["gripper"]
            span = g_cal.range_max - g_cal.range_min
            target_pct = (int(adjusted["gripper"]) - g_cal.range_min) * 100.0 / span
            if target_pct < 16.0:
                self._closing = True
                eff_floor = (
                    self.slip_on_lift_pct
                    if (self._lifted and self.slip_on_lift_pct is not None)
                    else self.held_aperture_pct
                )
                if target_pct < eff_floor:
                    adjusted["gripper"] = int(round(g_cal.range_min + eff_floor * span / 100.0))
            elif target_pct >= 24.0:
                self._closing = False
        if self._closing and "shoulder_lift" in adjusted and "gripper" not in adjusted:
            self._lifted = True
            if self.slip_on_lift_pct is not None:
                g_cal = self._cal["gripper"]
                span = g_cal.range_max - g_cal.range_min
                adjusted["gripper"] = int(round(g_cal.range_min + self.slip_on_lift_pct * span / 100.0))
        super().write_goal_raw(adjusted)


class _StubPieceBoardObserver:
    def __init__(
        self,
        *,
        src_sq: str,
        dst_sq: str,
        src_offset_mm: tuple[float, float] = (0.8, -0.6),
        neighbors_mm: dict[str, tuple[float, float]] | None = None,
        src_ambiguous_parallax: bool = False,
    ) -> None:
        self.src_sq = src_sq
        self.dst_sq = dst_sq
        self.src_offset_mm = src_offset_mm
        self.neighbors_mm = dict(neighbors_mm or {})
        self.src_ambiguous_parallax = src_ambiguous_parallax
        self.post_verify_specs: list[Any] = []

    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]:
        del save_dir
        return {"ok": True, "bgr": None, "pnp": None}

    def observe_pawn_for_transfer(
        self,
        from_sq: str,
        to_sq: str,
        *,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> tuple[PawnObservation, PawnObservation]:
        del max_attempts, save_dir, piece_spec
        if self.src_ambiguous_parallax:
            src_obs = PawnObservation(
                ok=False,
                square=from_sq,
                status="ambiguous",
                reason="tall_piece_parallax",
                df_mm=None,
                dr_mm=None,
                uncertainty_mm=9.0,
                attempts=2,
                reacquired=False,
                source="gyroid_overhead_direct",
                grid_rmse_mm=0.5,
                foot_refined=False,
                neighbors_mm=dict(self.neighbors_mm),
            )
        else:
            src_obs = PawnObservation(
                ok=True,
                square=from_sq,
                status="occupied",
                reason="piece_base_rim_verified",
                df_mm=self.src_offset_mm[0],
                dr_mm=self.src_offset_mm[1],
                uncertainty_mm=0.9,
                attempts=1,
                reacquired=False,
                source="gyroid_overhead_direct",
                grid_rmse_mm=0.5,
                foot_refined=True,
                neighbors_mm=dict(self.neighbors_mm),
            )
        dst_obs = PawnObservation(
            ok=True,
            square=to_sq,
            status="empty",
            reason="clear_board_tile",
            df_mm=None,
            dr_mm=None,
            uncertainty_mm=0.5,
            attempts=1,
            reacquired=False,
            source="gyroid_overhead_direct",
            grid_rmse_mm=0.5,
            foot_refined=False,
            neighbors_mm=dict(self.neighbors_mm),
        )
        return src_obs, dst_obs

    def measure_in_hand_offset(self, **kwargs: Any) -> InHandOffsetMeasurement:
        del kwargs
        return InHandOffsetMeasurement(
            ok=True,
            reason="ok",
            held_df_mm=0.0,
            held_dr_mm=0.0,
            uncertainty_mm=0.5,
            pawn_detected=True,
            clamped=False,
        )

    def verify_post_release(
        self,
        from_sq: str,
        to_sq: str,
        *,
        center_piece: bool = False,
        before_neighbors_mm: dict[str, tuple[float, float]] | None = None,
        save_dir: Path | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> dict[str, Any]:
        del center_piece, save_dir
        self.post_verify_specs.append(piece_spec)
        return {
            "ok": True,
            "reason": "transfer_verified",
            "failure_category": "verified",
            "piece_family": piece_spec.piece_family if piece_spec else "pawn",
            "from_sq": from_sq,
            "to_sq": to_sq,
            "from_empty": True,
            "to_occupied": True,
            "from_status": "empty",
            "to_status": "occupied",
            "to_df_mm": 0.4,
            "to_dr_mm": -0.3,
            "to_error_mm": 0.5,
            "to_uncertainty_mm": 0.7,
            "neighbors_undisturbed": True,
            "neighbor_shifts_mm": {sq: 0.1 for sq in (before_neighbors_mm or {})},
            "max_neighbor_shift_mm": 0.1 if before_neighbors_mm else 0.0,
        }


class _SequenceWristObserver(wo.WristObserver):
    """Deterministic WristObserver serving fresh synthetic frames per stage (zero hardware)."""

    def __init__(
        self,
        *,
        preclose_bgr: np.ndarray,
        contact_bgr: np.ndarray,
        lift_bgr: np.ndarray,
        carry_bgr: np.ndarray,
    ) -> None:
        super().__init__(sleeper=lambda _s: None)
        self._seq = 100
        self._preclose_bgr = preclose_bgr
        self._contact_bgr = contact_bgr
        self._lift_bgr = lift_bgr
        self._carry_bgr = carry_bgr
        self._stage = "preclose"
        self.seen_piece_specs: list[Any] = []

    def _next_frame(self, after_mono: float | None, *, after_seq: int | None = None, timeout_s: float = 3.0) -> CameraFrame:
        del timeout_s
        self._seq += 1
        if after_seq is not None and self._seq <= after_seq:
            self._seq = after_seq + 1
        base_img = {
            "preclose": self._preclose_bgr,
            "contact": self._contact_bgr,
            "lift": self._lift_bgr,
            "carry": self._carry_bgr,
        }[self._stage].copy()
        # Vary a small bright background patch outside ROI so JPEG quantization preserves fresh sensor frames
        rng = np.random.default_rng(self._seq * 997 + 13)
        patch = rng.integers(150, 210, size=(48, 64, 3), dtype=np.uint8)
        base_img[24:72, 1140:1204] = patch
        t_mono = max(time.monotonic(), float(after_mono or 0.0) + 0.01)
        return CameraFrame(
            camera_id="innomaker_312",
            seq=self._seq,
            t_wall=time.time(),
            t_recv_mono=t_mono,
            t_exposure_mono=t_mono,
            jpeg=_encode_jpg(base_img),
        )

    def check_preclose_alignment(self, arm: Any, **kwargs: Any) -> wo.WristAlignmentResult:
        self._stage = "preclose"
        self.seen_piece_specs.append(("preclose", kwargs.get("piece_spec")))
        return super().check_preclose_alignment(arm, **kwargs)

    def verify_grasp_after_lift(self, arm: Any, **kwargs: Any) -> wo.WristGraspVerification:
        self._stage = "lift" if kwargs.get("lift_reference") is not None else "contact"
        self.seen_piece_specs.append((self._stage, kwargs.get("piece_spec")))
        return super().verify_grasp_after_lift(arm, **kwargs)

    def measure_in_hand_offset(self, arm: Any, **kwargs: Any) -> wo.WristInHandOffset:
        self._stage = "carry"
        self.seen_piece_specs.append(("carry", kwargs.get("piece_spec")))
        return super().measure_in_hand_offset(arm, **kwargs)

    def measure_in_hand_offset_for_piece(self, arm: Any, **kwargs: Any) -> wo.WristInHandOffset:
        self._stage = "carry"
        self.seen_piece_specs.append(("carry", kwargs.get("piece_spec")))
        return super().measure_in_hand_offset_for_piece(arm, **kwargs)


# =============================================================================
# 1. Fail-Closed Enforcement: NO Unmodified Pawn Primitive on Non-Pawn
# =============================================================================


def test_no_unmodified_pawn_primitive_on_non_pawn(tmp_path: Path) -> None:
    arm = SO101Arm(bus=MockArmBus(), sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()
    obs = _StubPieceBoardObserver(src_sq="H3", dst_sq="H4")

    # 1. Pawn-only release profile on rook -> fail closed with typed error, zero arm wake
    rook_spec = build_piece_transfer_spec("rook", jaw_azimuth_deg=90.0)
    with pytest.raises(PawnOnlyProfileMismatchError) as exc_info:
        ct.run_observed_transfer(
            arm,
            from_sq="H3",
            to_sq="H4",
            observer=obs,
            use_wrist=True,
            release_profile="pawn-first-rank-1218-v2",
            piece_family="rook",
            piece_spec=rook_spec,
        )
    assert exc_info.value.code == "pawn_only_profile_forbidden_for_non_pawn"
    assert not arm.read_state().awake

    # 2. Non-pawn without piece_spec -> fail closed
    with pytest.raises(PawnOnlyProfileMismatchError) as exc2:
        ct.run_observed_transfer(
            arm,
            from_sq="H2",
            to_sq="H1",
            observer=obs,
            use_wrist=True,
            piece_family="knight",
            piece_spec=None,
        )
    assert exc2.value.code == "piece_aware_spec_required_for_non_pawn"
    assert not arm.read_state().awake

    # 3. Pawn-only approach Z (48 mm) on 48 mm rook -> fail closed
    with pytest.raises(PawnOnlyProfileMismatchError) as exc3:
        build_piece_transfer_spec("rook", approach_z_mm=48.0)
    assert exc3.value.code == "insufficient_approach_clearance_for_piece_crown"

    # 4. Pawn-only retreat clearance (48 mm) on 46 mm knight -> fail closed
    with pytest.raises(PawnOnlyProfileMismatchError) as exc4:
        build_piece_transfer_spec("knight", retreat_clear_z_mm=48.0)
    assert exc4.value.code == "insufficient_retreat_clearance_for_piece_crown"

    # 5. Pawn-only pinch target (6.0%) on wide 22 mm rook -> fail closed
    with pytest.raises(PawnOnlyProfileMismatchError) as exc5:
        build_piece_transfer_spec("rook", expected_grip_width_mm=22.0, grip_goal_pct=6.0)
    assert exc5.value.code == "pawn_only_pinch_goal_forbidden_for_wider_piece"

    # 6. Pawn-only narrow pre-grasp opening on 22 mm rook -> fail closed
    with pytest.raises(PawnOnlyProfileMismatchError) as exc6:
        build_piece_transfer_spec("rook", expected_grip_width_mm=22.0, open_cmd_pct=16.0, release_open_cmd_pct=18.0)
    assert exc6.value.code == "insufficient_pregrasp_opening_for_piece"

    # 7. Pawn-only CenterPiece on knight -> fail closed
    with pytest.raises(PawnOnlyProfileMismatchError):
        ct.run_observed_transfer(
            arm,
            from_sq="D1",
            to_sq="D1",
            observer=obs,
            use_wrist=True,
            center_piece=True,
            piece_family="knight",
            piece_spec=build_piece_transfer_spec("knight"),
        )


# =============================================================================
# 2. Arbitrary Calibrated Routes, EEPROM Travel Limits & Crowded Neighbor Clearance
# =============================================================================


@pytest.mark.parametrize(
    "piece_family,from_sq,to_sq,jaw_az",
    [
        ("pawn", "G2", "E1", 0.0),
        ("pawn", "G2", "D2", 0.0),
        ("pawn", "G2", "G1", 0.0),
        ("rook", "H3", "H4", 90.0),
        ("rook", "H3", "G4", 90.0),
        ("rook", "H3", "G3", 90.0),
        ("rook", "H3", "D1", 90.0),
        ("knight", "H2", "H1", 90.0),
        ("knight", "H2", "G2", 45.0),
        ("knight", "H2", "E1", 90.0),
        ("knight", "H2", "D1", 45.0),
    ],
)
def test_arbitrary_calibrated_routes_ik_reachability_and_eeprom_limits(
    piece_family: str,
    from_sq: str,
    to_sq: str,
    jaw_az: float,
) -> None:
    bc = load_board_calibration()
    limits = joint_limits(load_calibration())
    spec = build_piece_transfer_spec(piece_family, jaw_azimuth_deg=jaw_az)
    max_tilt = 15.0 if piece_family == "pawn" and from_sq == "G2" else spec.max_pitch_tilt_deg

    for sq, z_mm, grip in (
        (from_sq, spec.pre_grasp_z_mm, spec.open_cmd_pct),
        (from_sq, spec.approach_z_mm, spec.open_cmd_pct),
        (from_sq, spec.grasp_z_mm, spec.open_cmd_pct),
        (from_sq, spec.lift_carry_z_mm, spec.grip_goal_pct),
        (to_sq, spec.lift_carry_z_mm, spec.grip_goal_pct),
        (to_sq, spec.place_z_mm, spec.grip_goal_pct),
        (to_sq, spec.retreat_clear_z_mm, spec.release_open_cmd_pct),
        (to_sq, spec.retreat_z_mm, spec.release_open_cmd_pct),
    ):
        pose = ct.align_pose_yaw(
            ct.solve_square_ik(sq, z_offset_m=z_mm / 1000.0, gripper_pct=grip, jaw_azimuth_deg=jaw_az, board_cal=bc),
            bc,
            limits,
            target_azimuth_deg=jaw_az,
        )
        ik_err = ct.square_ik_error_mm(sq, pose, z_offset_m=z_mm / 1000.0, board_cal=bc)
        assert ik_err <= 1.5, f"{piece_family} {sq}@{z_mm}mm IK error {ik_err:.2f} mm"
        for j in JOINTS:
            assert float(limits[j]["min"]) <= float(pose[j]) <= float(limits[j]["max"]), f"{j} out of EEPROM limits"
        al = ct.pawn_alignment(pose, bc, target_azimuth_deg=jaw_az, yaw_tol_deg=spec.jaw_yaw_tol_deg, max_tilt_deg=max_tilt)
        assert abs(float(al["yaw_deg"])) <= spec.jaw_yaw_tol_deg
        tips = ct.jaw_tip_clearances_mm(pose, board_cal=bc)
        assert tips["min_tip_z_mm"] >= 11.0
        if z_mm == spec.approach_z_mm and piece_family != "pawn":
            assert tips["min_tip_z_mm"] > spec.piece_height_mm + 12.0


def test_crowded_h3_rook_and_h2_knight_jaw_azimuth_clearance() -> None:
    bc = load_board_calibration()
    limits = joint_limits(load_calibration())
    rook_ns = build_piece_transfer_spec("rook", jaw_azimuth_deg=0.0, neighbor_heights_mm={"H2": 46.0}, neighbor_radii_mm={"H2": 10.4})
    rook_ew = build_piece_transfer_spec("rook", jaw_azimuth_deg=90.0, neighbor_heights_mm={"H2": 46.0}, neighbor_radii_mm={"H2": 10.4})

    # H3 rook with H2 knight 41 mm South: N-S jaws (az=0) MUST collide; E-W jaws (az=90) MUST clear!
    c_ns = evaluate_oriented_jaw_neighbor_clearance(
        "H3", 0.0, 0.0, {"H2": (0.0, 0.0)}, bc,
        jaw_azimuth_deg=0.0, open_cmd_pct=rook_ns.open_cmd_pct, grasp_z_mm=rook_ns.grasp_z_mm,
        neighbor_radii_mm={"H2": 10.4}, neighbor_heights_mm={"H2": 46.0},
    )
    assert c_ns["collision_risk"] is True
    assert c_ns["blocking_neighbor"] == "H2"

    c_ew = evaluate_oriented_jaw_neighbor_clearance(
        "H3", 0.0, 0.0, {"H2": (0.0, 0.0)}, bc,
        jaw_azimuth_deg=90.0, open_cmd_pct=rook_ew.open_cmd_pct, grasp_z_mm=rook_ew.grasp_z_mm,
        neighbor_radii_mm={"H2": 10.4}, neighbor_heights_mm={"H2": 46.0},
    )
    assert c_ew["collision_risk"] is False
    assert c_ew["min_effective_clearance_mm"] >= 18.0

    # Auto-select jaw azimuth on crowded H3 picks collision-free orientation automatically
    rook_auto = build_piece_transfer_spec("rook", jaw_azimuth_deg=0.0, auto_select_jaw_azimuth=True)
    best_az, best_clear = ct.select_piece_jaw_azimuth("H3", 0.0, 0.0, {"H2": (0.0, 0.0)}, bc, rook_auto, limits)
    assert best_clear["collision_risk"] is False
    assert abs(best_az) >= 60.0

    # H2 knight flanked by H3 rook (N) and G2 pawn (W): N-S and E-W collide; diagonal 45 deg clears both!
    knight = build_piece_transfer_spec("knight", piece_yaw_deg=45.0, jaw_azimuth_deg=45.0)
    nb_h2 = {"H3": (0.0, 0.0), "G2": (0.0, 0.0)}
    for bad_az in (0.0, 90.0):
        c_bad = evaluate_oriented_jaw_neighbor_clearance(
            "H2", 0.0, 0.0, nb_h2, bc,
            jaw_azimuth_deg=bad_az, open_cmd_pct=knight.open_cmd_pct, grasp_z_mm=knight.grasp_z_mm,
            neighbor_radii_mm={"H3": 10.3, "G2": 9.1}, neighbor_heights_mm={"H3": 48.0, "G2": 34.0},
        )
        assert c_bad["collision_risk"] is True
    c_diag = evaluate_oriented_jaw_neighbor_clearance(
        "H2", 0.0, 0.0, nb_h2, bc,
        jaw_azimuth_deg=45.0, open_cmd_pct=knight.open_cmd_pct, grasp_z_mm=knight.grasp_z_mm,
        neighbor_radii_mm={"H3": 10.3, "G2": 9.1}, neighbor_heights_mm={"H3": 48.0, "G2": 34.0},
    )
    assert c_diag["collision_risk"] is False


# =============================================================================
# 3. Generalized Wrist Verification: Rook (20-26 mm), Multi-Yaw Knight, Lighting, Slips & Negatives
# =============================================================================


@pytest.mark.parametrize("width_mm,gap_px,held_pct,pad_mode,bg_val", [
    (20.0, 165, 11.4, "neutral", 175),
    (23.0, 190, 13.1, "neutral", 185),
    (26.0, 215, 14.8, "neutral", 160),
    (22.0, 180, 12.5, "pink", 180),
])
def test_rook_wrist_grasp_verify_and_in_hand_across_widths_and_lighting(
    width_mm: float, gap_px: int, held_pct: float, pad_mode: str, bg_val: int
) -> None:
    spec = build_piece_transfer_spec("rook", expected_grip_width_mm=width_mm, jaw_azimuth_deg=90.0)
    bgr = _make_synthetic_piece_wrist_closed(
        held=True, gap_px=gap_px, base_diam_px=165, pad_mode=pad_mode, bg_val=bg_val
    )
    gv = wo.analyze_piece_grasp_verify_frame(bgr, piece_spec=spec, held_gripper_pct=held_pct)
    assert gv.ok and gv.held and gv.grip_type == "rook_body"
    # Neutral pads include 2x6px black silicone pads between white jaw faces (+12 px total).
    expected_gap = gap_px + (12 if pad_mode == "neutral" else 0)
    assert abs(gv.gap_px - expected_gap) <= 4.0

    ih = wo.analyze_held_piece_frame(bgr, piece_spec=spec, held_gripper_pct=held_pct, jaw_yaw_deg=90.0)
    assert ih.ok and ih.pawn_detected and not ih.occluded
    assert ih.grip_type == "rook_body"


@pytest.mark.parametrize("piece_yaw_deg", [0.0, 45.0, 90.0, 135.0, 180.0])
def test_asymmetric_knight_multi_yaw_width_and_wrist_verification(piece_yaw_deg: float) -> None:
    # Jaw azimuth 90 deg => jaws open/close East-West (0/180 deg)
    spec = build_piece_transfer_spec(
        "knight",
        piece_yaw_deg=piece_yaw_deg,
        yaw_uncertainty_deg=10.0,
        jaw_azimuth_deg=90.0,
    )
    w_min, w_nom, w_max = asymmetric_width_bounds_mm(
        12.8, 20.4, jaw_azimuth_deg=90.0, piece_yaw_deg=piece_yaw_deg, yaw_uncertainty_deg=10.0
    )
    assert abs(spec.expected_grip_width_mm - w_nom) < 0.05
    assert w_min <= w_nom <= w_max
    if piece_yaw_deg in (0.0, 180.0):
        assert spec.expected_grip_width_mm >= 19.5  # clamping snout-to-mane
    elif piece_yaw_deg == 90.0:
        assert spec.expected_grip_width_mm <= 13.5  # clamping cheeks
    else:
        assert 15.0 <= spec.expected_grip_width_mm <= 18.5  # diagonal

    # Simulate physical held aperture & visual gap matching this yaw orientation
    held_pct = round(spec.expected_grip_width_mm / 1.76, 2)
    gap_px = int(round(spec.expected_grip_width_mm * 8.2))
    bgr = _make_synthetic_piece_wrist_closed(held=True, gap_px=gap_px, base_diam_px=160, pad_mode="neutral")
    gv = wo.analyze_piece_grasp_verify_frame(bgr, piece_spec=spec, held_gripper_pct=held_pct)
    assert gv.ok and gv.held and gv.grip_type == "knight_body"


def test_piece_wrist_negative_controls_empty_corridor_missed_grasp_occluder_and_slip() -> None:
    rook = build_piece_transfer_spec("rook", expected_grip_width_mm=22.0, jaw_azimuth_deg=90.0)

    # 1. Empty open corridor at rook aperture (12.5%) -> MUST NOT false-hold!
    empty_open = _make_synthetic_piece_wrist_closed(held=False, touching=False, gap_px=180, bg_val=175)
    gv_empty = wo.analyze_piece_grasp_verify_frame(empty_open, piece_spec=rook, held_gripper_pct=12.5)
    assert gv_empty.ok is True
    assert gv_empty.held is False
    assert "empty_pinch_corridor" in gv_empty.reason

    # 2. Empty touching jaws -> held=False
    touching = _make_synthetic_piece_wrist_closed(held=False, touching=True)
    gv_touch = wo.analyze_piece_grasp_verify_frame(touching, piece_spec=rook, held_gripper_pct=12.5)
    assert gv_touch.ok is True and gv_touch.held is False

    # 3. Missed grasp: aperture closed past rook minimum (< held_aperture_min_pct)
    held_img = _make_synthetic_piece_wrist_closed(held=True, gap_px=180)
    gv_miss = wo.analyze_piece_grasp_verify_frame(held_img, piece_spec=rook, held_gripper_pct=6.0)
    assert gv_miss.ok is True and gv_miss.held is False and "aperture_below_piece_min" in gv_miss.reason

    # 4. Occluded dark background behind rim -> fails closed!
    occ_img = _make_synthetic_piece_wrist_closed(held=True, gap_px=180, occlude_rim=True)
    gv_occ = wo.analyze_piece_grasp_verify_frame(occ_img, piece_spec=rook, held_gripper_pct=12.5)
    assert not gv_occ.ok and not gv_occ.held

    # 5. Severe dim lighting -> fails closed!
    dim_img = (held_img.astype(np.float32) * 0.25).astype(np.uint8)
    gv_dim = wo.analyze_piece_grasp_verify_frame(dim_img, piece_spec=rook, held_gripper_pct=12.5)
    assert not gv_dim.ok and not gv_dim.held

    # 6. Slip detection via LiftReference
    contact = wo.analyze_piece_grasp_verify_frame(held_img, piece_spec=rook, held_gripper_pct=12.5)
    assert contact.ok and contact.held
    ref = wo.LiftReference.from_contact({"gripper": 12.5}, contact, piece_spec=rook)
    slipped_ap, detail_ap = ref.check_slip(current_aperture_pct=10.5, current_gap_px=contact.gap_px)
    assert slipped_ap is True and detail_ap["slip_reason"] == "aperture_drop_exceeded"
    slipped_gap, detail_gap = ref.check_slip(current_aperture_pct=12.4, current_gap_px=contact.gap_px - 22.0)
    assert slipped_gap is True and detail_gap["slip_reason"] == "visual_gap_delta_exceeded"
    no_slip, _ = ref.check_slip(current_aperture_pct=12.4, current_gap_px=contact.gap_px - 2.0)
    assert no_slip is False


# =============================================================================
# 4. End-to-End Offline Piece-Aware Transfers (Rook, Multi-Yaw Knight, Slip & Crowded Aborts)
# =============================================================================


def test_end_to_end_observed_rook_transfer_h3_to_h4_clearing_h2_knight(tmp_path: Path) -> None:
    rook_spec = build_piece_transfer_spec(
        "rook",
        expected_grip_width_mm=20.5,
        jaw_azimuth_deg=90.0,
        neighbor_heights_mm={"H2": 46.0},
        neighbor_radii_mm={"H2": 10.4},
    )
    bus = _PieceSimBus(held_aperture_pct=11.8)
    arm = SO101Arm(bus=bus, sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()

    pre_img = _make_synthetic_piece_preclose()
    held_img = _make_synthetic_piece_wrist_closed(held=True, gap_px=170, base_diam_px=165)
    obs = _StubPieceBoardObserver(src_sq="H3", dst_sq="H4", neighbors_mm={"H2": (0.0, 0.0)})
    wrist = _SequenceWristObserver(
        preclose_bgr=pre_img, contact_bgr=held_img, lift_bgr=held_img, carry_bgr=held_img
    )

    receipt = ct.run_observed_transfer(
        arm,
        from_sq="H3",
        to_sq="H4",
        observer=obs,
        wrist_observer=wrist,
        use_wrist=True,
        speed_scale=10.0,
        piece_family="rook",
        piece_spec=rook_spec,
        attempt_kind="first_attempt",
        adaptation_step=0,
        evidence_dir=tmp_path / "ev",
    )
    assert receipt["ok"] is True, receipt
    assert receipt["stage"] == "completed"
    assert receipt["piece_family"] == "rook"
    assert receipt["attempt_kind"] == "first_attempt"
    assert receipt["adaptation_step"] == 0
    assert receipt["jaw_azimuth_deg"] == 90.0
    assert receipt["grip_goal_pct"] == rook_spec.grip_goal_pct
    assert receipt["pickup_alignment"]["lift_tip_z_mm"] > rook_spec.min_lift_tip_z_mm
    assert receipt["placement_alignment"]["retreat_tip_z_mm"] > rook_spec.min_retreat_tip_z_mm
    assert receipt["oriented_neighbor_clearance"]["collision_risk"] is False
    assert all(v == 0 for v in receipt["state"]["torque_enabled"].values())
    assert obs.post_verify_specs and obs.post_verify_specs[-1].piece_family == "rook"


def test_end_to_end_rook_transfer_aborts_on_post_lift_slip(tmp_path: Path) -> None:
    rook_spec = build_piece_transfer_spec("rook", expected_grip_width_mm=21.0, jaw_azimuth_deg=90.0)
    bus = _PieceSimBus(held_aperture_pct=12.0, slip_on_lift_pct=9.6)  # drops > 1.2% on lift!
    arm = SO101Arm(bus=bus, sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()

    pre_img = _make_synthetic_piece_preclose()
    contact_img = _make_synthetic_piece_wrist_closed(held=True, gap_px=174, base_diam_px=165)
    slipped_img = _make_synthetic_piece_wrist_closed(held=True, gap_px=142, base_diam_px=165)
    obs = _StubPieceBoardObserver(src_sq="H3", dst_sq="G3")
    wrist = _SequenceWristObserver(
        preclose_bgr=pre_img, contact_bgr=contact_img, lift_bgr=slipped_img, carry_bgr=slipped_img
    )

    receipt = ct.run_observed_transfer(
        arm,
        from_sq="H3",
        to_sq="G3",
        observer=obs,
        wrist_observer=wrist,
        use_wrist=True,
        speed_scale=10.0,
        piece_family="rook",
        piece_spec=rook_spec,
        attempt_kind="first_attempt",
        adaptation_step=0,
    )
    assert receipt["ok"] is False
    assert receipt["aborted"] is True
    assert receipt["stage"] == "pickup_verify"
    assert receipt["error"] == "piece_slipped_in_grasp"


def test_end_to_end_knight_adapted_attempt_with_multiview_measured_offset(tmp_path: Path) -> None:
    knight_spec = build_piece_transfer_spec(
        "knight",
        piece_yaw_deg=45.0,
        yaw_uncertainty_deg=10.0,
        jaw_azimuth_deg=90.0,
        attempt_kind="adapted_attempt",
        adaptation_step=1,
        adaptation_reason="lowered_2.5mm_after_first_attempt_slip",
        measured_source_offset_mm=(1.2, -0.8),
        measured_source_uncertainty_mm=1.4,
        neighbor_heights_mm={"H3": 48.0},
        neighbor_radii_mm={"H3": 10.3},
    )
    held_pct = round(knight_spec.expected_grip_width_mm / 1.76, 2)
    gap_px = int(round(knight_spec.expected_grip_width_mm * 8.2))
    bus = _PieceSimBus(held_aperture_pct=held_pct)
    arm = SO101Arm(bus=bus, sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()

    pre_img = _make_synthetic_piece_preclose()
    held_img = _make_synthetic_piece_wrist_closed(held=True, gap_px=gap_px, base_diam_px=160)
    # Single-camera overhead reports tall_piece_parallax ambiguity; calibrated multi-view offset resolves it!
    obs = _StubPieceBoardObserver(
        src_sq="H2",
        dst_sq="H1",
        neighbors_mm={"H3": (0.0, 0.0)},
        src_ambiguous_parallax=True,
    )
    wrist = _SequenceWristObserver(
        preclose_bgr=pre_img, contact_bgr=held_img, lift_bgr=held_img, carry_bgr=held_img
    )

    receipt = ct.run_observed_transfer(
        arm,
        from_sq="H2",
        to_sq="H1",
        observer=obs,
        wrist_observer=wrist,
        use_wrist=True,
        speed_scale=10.0,
        piece_family="knight",
        piece_spec=knight_spec,
        attempt_kind="adapted_attempt",
        adaptation_step=1,
    )
    assert receipt["ok"] is True, receipt
    assert receipt["piece_family"] == "knight"
    assert receipt["attempt_kind"] == "adapted_attempt"
    assert receipt["adaptation_step"] == 1
    assert receipt["pickup_alignment"]["source_localization_mode"] == "calibrated_multiview_measured_offset"


def test_crowded_h3_rook_ns_orientation_aborts_before_waking_arm(tmp_path: Path) -> None:
    rook_ns = build_piece_transfer_spec(
        "rook",
        jaw_azimuth_deg=0.0,
        auto_select_jaw_azimuth=False,
        neighbor_heights_mm={"H2": 46.0},
        neighbor_radii_mm={"H2": 10.4},
    )
    arm = SO101Arm(bus=MockArmBus(), sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()
    obs = _StubPieceBoardObserver(src_sq="H3", dst_sq="H4", neighbors_mm={"H2": (0.0, 0.0)})

    receipt = ct.run_observed_transfer(
        arm,
        from_sq="H3",
        to_sq="H4",
        observer=obs,
        use_wrist=False,
        piece_family="rook",
        piece_spec=rook_ns,
    )
    assert receipt["ok"] is False
    assert receipt["stage"] == "neighbor_clearance"
    assert receipt["error"] == "oriented_jaw_neighbor_collision_risk"
    assert not arm.read_state().awake


# =============================================================================
# 5. ControlServer HTTP API Contract (/api/status capability & /api/transfer fail-closed)
# =============================================================================


def test_http_server_piece_aware_capability_and_pawn_only_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(control_server, "list_cameras", lambda: [])
    arm = SO101Arm(sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()
    srv = control_server.create_server(arm, host="127.0.0.1", port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"

    def _req(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    try:
        code, st = _req("GET", "/api/status")
        assert code == 200
        assert st["capabilities"]["piece_aware_transfer_v1"] is True

        # Reject pawn-only profile on rook with HTTP 400 BEFORE waking arm
        code_bad, resp_bad = _req(
            "POST",
            "/api/transfer",
            {
                "from_sq": "H3",
                "to_sq": "H4",
                "observed": True,
                "use_wrist": True,
                "release_profile": "pawn-first-rank-1218-v2",
                "piece_family": "rook",
                "piece_spec": build_piece_transfer_spec("rook", jaw_azimuth_deg=90.0).to_dict(),
            },
        )
        assert code_bad == 400
        assert resp_bad["error_code"] == "pawn_only_profile_forbidden_for_non_pawn"
        assert not arm.read_state().awake

        # Reject missing piece_spec on knight with HTTP 400
        code_miss, resp_miss = _req(
            "POST",
            "/api/transfer",
            {
                "from_sq": "H2",
                "to_sq": "H1",
                "observed": True,
                "use_wrist": True,
                "piece_family": "knight",
            },
        )
        assert code_miss == 400
        assert resp_miss["error_code"] == "piece_aware_spec_required_for_non_pawn"

        # Reject observed=false on rook with HTTP 400
        code_blind, resp_blind = _req(
            "POST",
            "/api/transfer",
            {
                "from_sq": "H3",
                "to_sq": "H4",
                "observed": False,
                "piece_family": "rook",
                "piece_spec": build_piece_transfer_spec("rook", jaw_azimuth_deg=90.0).to_dict(),
            },
        )
        assert code_blind == 400
        assert resp_blind["error_code"] == "non_pawn_requires_observed_transfer"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
        arm.disconnect()


def test_lane3_staged_3leg_separate_pick_place_azimuths_and_wrist_roll_eeprom_limits(tmp_path: Path) -> None:
    """Verify Lane 3's MuJoCo 3D-link clearance sequence (separate pick & place azimuths):
      1. G2 -> D1 pawn   (open_az 90/90 -> hinge 0/0, z=55/17/105)
      2. H2 -> E1 knight (open_az 165/90 -> hinge +75/0, wrist_roll ~ +114/+15, z=69/20/107.5)
      3. H3 -> H1 rook   (open_az 165/165 -> hinge +75/+75, wrist_roll ~ +111/+120, z=67/23/110.5)
      Plus direct -105 deg camera-flipped wrist_roll (-67..-71 deg) on H3->D1.
    """
    bc = load_board_calibration()
    limits = joint_limits(load_calibration())

    lane3_specs = [
        (
            "G2",
            "D1",
            build_piece_transfer_spec(
                "pawn",
                grasp_z_mm=17.0,
                place_z_mm=18.0,
                approach_z_mm=55.0,
                lift_carry_z_mm=105.0,
                retreat_clear_z_mm=57.0,
                jaw_azimuth_deg=0.0,
                place_jaw_azimuth_deg=0.0,
                max_pitch_tilt_deg=34.0,
                jaw_yaw_tol_deg=4.5,
            ),
        ),
        (
            "H2",
            "E1",
            build_piece_transfer_spec(
                "knight",
                piece_height_mm=46.0,
                grasp_z_mm=20.0,
                place_z_mm=21.0,
                approach_z_mm=69.0,
                lift_carry_z_mm=107.5,
                retreat_clear_z_mm=71.0,
                jaw_azimuth_deg=75.0,
                place_jaw_azimuth_deg=0.0,
                piece_yaw_deg=45.0,
                yaw_uncertainty_deg=10.0,
            ),
        ),
        (
            "H3",
            "H1",
            build_piece_transfer_spec(
                "rook",
                piece_height_mm=48.0,
                grasp_z_mm=23.0,
                place_z_mm=24.0,
                approach_z_mm=67.0,
                lift_carry_z_mm=110.5,
                retreat_clear_z_mm=69.0,
                jaw_azimuth_deg=75.0,
                place_jaw_azimuth_deg=75.0,
            ),
        ),
        (
            "H3",
            "D1",
            build_piece_transfer_spec(
                "rook",
                piece_height_mm=48.0,
                grasp_z_mm=23.0,
                place_z_mm=24.0,
                approach_z_mm=67.0,
                lift_carry_z_mm=110.5,
                retreat_clear_z_mm=69.0,
                jaw_azimuth_deg=-105.0,
                place_jaw_azimuth_deg=0.0,
            ),
        ),
    ]
    for src, dst, sp in lane3_specs:
        p_pick = ct.solve_square_ik(src, z_offset_m=sp.grasp_z_mm / 1000.0, jaw_azimuth_deg=sp.jaw_azimuth_deg, board_cal=bc)
        p_place = ct.solve_square_ik(
            dst, z_offset_m=sp.place_z_mm / 1000.0, jaw_azimuth_deg=sp.effective_place_jaw_azimuth_deg, board_cal=bc
        )
        for pose, az in ((p_pick, sp.jaw_azimuth_deg), (p_place, sp.effective_place_jaw_azimuth_deg)):
            for j in JOINTS:
                assert float(limits[j]["min"]) <= float(pose[j]) <= float(limits[j]["max"])
            al = ct.pawn_alignment(
                pose, bc, target_azimuth_deg=az, yaw_tol_deg=sp.jaw_yaw_tol_deg, max_tilt_deg=sp.max_pitch_tilt_deg
            )
            assert al["aligned"] is True, (src, dst, az, al)

    # End-to-end Leg 2 H2 -> E1 knight with DISTINCT pick (+75 deg -> roll ~+114) & place (0 deg -> roll ~+15)
    knight_leg2 = lane3_specs[1][2]
    held_pct = round(knight_leg2.expected_grip_width_mm / 1.76, 2)
    gap_px = int(round(knight_leg2.expected_grip_width_mm * 8.2))
    bus = _PieceSimBus(held_aperture_pct=held_pct)
    arm = SO101Arm(bus=bus, sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()
    pre_img = _make_synthetic_piece_preclose()
    held_img = _make_synthetic_piece_wrist_closed(held=True, gap_px=gap_px, base_diam_px=160)
    obs = _StubPieceBoardObserver(src_sq="H2", dst_sq="E1", neighbors_mm={"H3": (0.0, 0.0), "F1": (0.0, 0.0)})
    wrist = _SequenceWristObserver(preclose_bgr=pre_img, contact_bgr=held_img, lift_bgr=held_img, carry_bgr=held_img)
    receipt = ct.run_observed_transfer(
        arm,
        from_sq="H2",
        to_sq="E1",
        observer=obs,
        wrist_observer=wrist,
        use_wrist=True,
        speed_scale=10.0,
        piece_family="knight",
        piece_spec=knight_leg2,
        attempt_kind="first_attempt",
        adaptation_step=0,
    )
    assert receipt["ok"] is True, receipt
    assert receipt["jaw_azimuth_deg"] == 75.0
    assert receipt["place_jaw_azimuth_deg"] == 0.0
    assert receipt["piece_family"] == "knight"
