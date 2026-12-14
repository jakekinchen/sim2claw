"""Separately versioned Stage 0A fixed-jaw pickup metrology, alignment, and swept-envelope verification.

Offline-only geometry, kinematics, and statistical gating module for qualifying fixed-pad
targeting accuracy and selecting the smallest supported inside-pad grasp gap before any
physical contact trials.

Strict invariants:
- ``hardware_authority = False`` — zero serial, camera, or actuator access.
- Preserves the frozen placement scorer (``bench_placement_metrology.py``) and frozen
  campaign manifest untouched.
- Verifies fixed vs. moving pad identity directly from the MuJoCo mechanism bodies
  (``left_gripper`` vs. ``left_moving_jaw_so101_v1``), independent of image orientation.
- Keeps the three orientation measurements separate:
    1. ``fixed_edge_vs_row_deg`` (lower working edge vs. painted A->H row tangent),
    2. ``opening_vs_rank_deg`` (fixed->moving opening vector vs. C1->C2 rank direction),
    3. ``jaw_tilt_from_vertical_deg`` (fixed-jaw pointing axis vs. downward board normal).
- Never allows a short visual height estimate to shrink a verified piece crown envelope.
- Never uses the 0.67 mm drawing-arm repeatability aspiration as a collision clearance margin.
- Never counts frames within one descent as independent trials.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .bench_closed_loop import (
    BenchCameraCalibration,
    projection_jacobian_xyz,
    shortest_delta_degrees,
    solve_pinch_ik,
)
from .bench_vision_adapt import square_to_xyz_m
from .robot_bench import PhysicalGatewayError, RobotKinematics, SyncRoute

SCHEMA = "sim2claw.bench_pickup_stage0a.v1"
DRAWING_ARM_REPEATABILITY_REF_MM = 0.67

# Mechanism-owned MuJoCo geom names (verified from body membership, never image orientation).
FIXED_JAW_BODY_NAME = "left_gripper"
MOVING_JAW_BODY_NAME = "left_moving_jaw_so101_v1"

FIXED_PAD_WORKING_GEOMS: tuple[str, ...] = (
    "left_fixed_jaw_sph_tip1",
    "left_fixed_jaw_sph_tip2",
    "left_fixed_jaw_sph_tip3",
    "left_fixed_jaw_box3",
    "left_fixed_jaw_box4",
    "left_fixed_jaw_box5",
    "left_fixed_jaw_box6",
)

MOVING_PAD_WORKING_GEOMS: tuple[str, ...] = (
    "left_moving_jaw_sph_tip1",
    "left_moving_jaw_sph_tip2",
    "left_moving_jaw_sph_tip3",
    "left_moving_jaw_box2",
    "left_moving_jaw_box3",
)


# --- 1. Local Board Coordinate Frame & Robot Base-Frame Coordinates ---------


@dataclass(frozen=True)
class LocalBoardFrame:
    """Right-handed orthonormal frame anchored to the calibrated painted chessboard.

    Axes in world coordinates:
    - ``e_row``: unit tangent along painted A -> H row direction (from C2 -> D2 in XY).
    - ``e_open_pref``: unit in-plane direction perpendicular to ``e_row`` pointing away
      from the robot (roughly C1 -> C2), so keeping the fixed pad on the robot side means
      ``dot(opening_vec_xy, e_open_pref) > 0``.
    - ``e_normal``: unit upward board normal ``[0, 0, +1]`` (until multi-corner board tilt
      is calibrated directly from landmarks).
    """

    e_row: tuple[float, float, float]
    e_open_pref: tuple[float, float, float]
    e_normal: tuple[float, float, float]
    c1_xy_m: tuple[float, float]
    c2_xy_m: tuple[float, float]
    d2_xy_m: tuple[float, float]
    board_top_z_m: float
    robot_pan_anchor_xyz_m: tuple[float, float, float]
    row_to_rank_raw_angle_deg: float

    def world_delta_to_local_mm(self, delta_xyz_m: Sequence[float]) -> dict[str, float]:
        """Project a world-frame 3D vector (m) into signed board-frame offsets (mm)."""
        d_mm = np.asarray(delta_xyz_m, dtype=np.float64).reshape(3) * 1000.0
        er = np.asarray(self.e_row, dtype=np.float64)
        eo = np.asarray(self.e_open_pref, dtype=np.float64)
        en = np.asarray(self.e_normal, dtype=np.float64)
        return {
            "tangent_row_mm": float(np.dot(d_mm, er)),
            "opening_rank_mm": float(np.dot(d_mm, eo)),
            "normal_z_mm": float(np.dot(d_mm, en)),
        }

    def square_base_polar(
        self, square: str, cal: BenchCameraCalibration
    ) -> dict[str, Any]:
        """Compute robot base-frame horizontal range (mm) and bearing (deg) for a square.

        Bearing is 0 deg along ``e_open_pref`` (straight away from the robot along ranks),
        positive toward ``+e_row`` (toward file H), negative toward ``-e_row`` (toward file A).
        """
        xyz_m = square_to_xyz_m(square, cal=cal, height_above_board_m=0.0)
        pan = np.asarray(self.robot_pan_anchor_xyz_m, dtype=np.float64)
        rel_mm = (xyz_m - pan) * 1000.0
        er = np.asarray(self.e_row, dtype=np.float64)
        eo = np.asarray(self.e_open_pref, dtype=np.float64)
        proj_row = float(np.dot(rel_mm, er))
        proj_rank = float(np.dot(rel_mm, eo))
        range_mm = math.hypot(proj_row, proj_rank)
        bearing_deg = math.degrees(math.atan2(proj_row, proj_rank))
        return {
            "square": square.upper(),
            "xyz_board_mm": [round(float(v * 1000.0), 2) for v in xyz_m],
            "base_range_mm": round(range_mm, 2),
            "base_bearing_deg": round(bearing_deg, 2),
            "base_row_offset_mm": round(proj_row, 2),
            "base_rank_offset_mm": round(proj_rank, 2),
        }


def build_local_board_frame(
    kin: RobotKinematics,
    cal: BenchCameraCalibration,
) -> LocalBoardFrame:
    """Construct the calibrated local board coordinate frame and robot base reference."""
    c1 = square_to_xyz_m("C1", cal=cal, height_above_board_m=0.0)
    c2 = square_to_xyz_m("C2", cal=cal, height_above_board_m=0.0)
    d2 = square_to_xyz_m("D2", cal=cal, height_above_board_m=0.0)

    en = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    row_vec = np.array([d2[0] - c2[0], d2[1] - c2[1], 0.0], dtype=np.float64)
    row_norm = float(np.linalg.norm(row_vec))
    if row_norm < 1e-6:
        raise ValueError("Degenerate calibrated C2->D2 row vector.")
    er = row_vec / row_norm

    raw_rank = np.array([c2[0] - c1[0], c2[1] - c1[1], 0.0], dtype=np.float64)
    raw_rank_norm = float(np.linalg.norm(raw_rank))
    if raw_rank_norm < 1e-6:
        raise ValueError("Degenerate calibrated C1->C2 rank vector.")
    raw_rank_u = raw_rank / raw_rank_norm
    raw_angle_deg = math.degrees(
        math.acos(float(np.clip(np.dot(er, raw_rank_u), -1.0, 1.0)))
    )

    # Orthonormal in-plane opening direction roughly along C1 -> C2 (away from robot)
    eo = np.cross(er, en)
    eo /= float(np.linalg.norm(eo))
    if float(np.dot(eo, raw_rank_u)) < 0.0:
        eo = -eo

    # Query shoulder_pan joint anchor in MuJoCo world frame
    kin._set_pose([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    j_pan = mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_JOINT, "left_shoulder_pan")
    pan_xyz = kin.data.xanchor[j_pan].copy()

    return LocalBoardFrame(
        e_row=(float(er[0]), float(er[1]), float(er[2])),
        e_open_pref=(float(eo[0]), float(eo[1]), float(eo[2])),
        e_normal=(float(en[0]), float(en[1]), float(en[2])),
        c1_xy_m=(float(c1[0]), float(c1[1])),
        c2_xy_m=(float(c2[0]), float(c2[1])),
        d2_xy_m=(float(d2[0]), float(d2[1])),
        board_top_z_m=float(cal.board_top_z_m),
        robot_pan_anchor_xyz_m=(float(pan_xyz[0]), float(pan_xyz[1]), float(pan_xyz[2])),
        row_to_rank_raw_angle_deg=round(raw_angle_deg, 2),
    )


# --- 2. Pad Surface & Piece Profile Envelopes (With Explicit Provenance) -----


@dataclass(frozen=True)
class PadSurfaceUncertainty:
    """Uncertain physical rubber pad dimensions relative to bare MuJoCo jaw geoms.

    Physical pink rubber sleeves on the SO-101 jaws have NOT yet been caliper-measured.
    Until caliper receipts are recorded, ``provenance_status`` remains ``unknown`` /
    ``unmeasured_pending_caliper`` and swept checks inflate bare geoms by the upper bound.
    """

    rubber_thickness_nominal_mm: float = 1.5
    rubber_thickness_min_mm: float = 0.5
    rubber_thickness_max_mm: float = 3.0
    rubber_tip_overhang_z_nominal_mm: float = 2.0
    rubber_tip_overhang_z_max_mm: float = 4.0
    pad_flex_max_mm: float = 0.75
    provenance_status: str = "unmeasured_pending_caliper"

    @property
    def conservative_radial_inflation_mm(self) -> float:
        """Worst-case outward inflation of bare MuJoCo pad surfaces toward collision."""
        return float(self.rubber_thickness_max_mm)

    @property
    def conservative_bottom_overhang_mm(self) -> float:
        """Worst-case downward extension below bare MuJoCo tip geoms toward board."""
        return float(self.rubber_tip_overhang_z_max_mm)


@dataclass(frozen=True)
class PieceProfileSection:
    """One height band of a chess piece's axisymmetric outer radius envelope."""

    band_name: str
    z_low_mm: float
    z_high_mm: float
    radius_mm: float


@dataclass(frozen=True)
class VerifiedPieceEnvelope:
    """Full height-dependent outer radius profile R(z) of a chess piece with provenance.

    ``radius_at_z_mm(z_mm)`` returns the conservative outer radius (including radial
    uncertainty and, for asymmetric pieces, directional facing overhang).
    """

    piece_type: str
    height_mm: float
    height_uncertainty_mm: float
    base_radius_mm: float
    radius_uncertainty_mm: float
    grasp_z_min_mm: float
    grasp_z_max_mm: float
    grasp_nominal_z_mm: float
    sections: tuple[PieceProfileSection, ...]
    provenance_status: str
    height_and_base_measured: bool
    intermediate_bands_measured: bool
    asymmetric_facing_required: bool = False
    facing_overhang_mm: float = 0.0
    notes: str = ""

    @property
    def max_height_upper_mm(self) -> float:
        return float(self.height_mm + self.height_uncertainty_mm)

    @property
    def max_crown_radius_upper_mm(self) -> float:
        return max(
            float(s.radius_mm + self.radius_uncertainty_mm + self.facing_overhang_mm)
            for s in self.sections
        )

    def nominal_radius_at_z_mm(self, z_mm: float) -> float:
        """Nominal piece radius (mm) at height ``z_mm`` above board top; 0 outside piece."""
        if z_mm < 0.0 or z_mm > self.max_height_upper_mm:
            return 0.0
        for sec in self.sections:
            if sec.z_low_mm <= z_mm <= sec.z_high_mm:
                return float(sec.radius_mm)
        # Between nominal height and upper uncertainty cap: retain crown top radius!
        if self.sections and z_mm > self.sections[-1].z_high_mm:
            return float(self.sections[-1].radius_mm)
        return float(self.base_radius_mm)

    def upper_radius_at_z_mm(self, z_mm: float) -> float:
        """Conservative outer radius (mm) at height ``z_mm`` including uncertainty & facing."""
        if z_mm < 0.0 or z_mm > self.max_height_upper_mm:
            return 0.0
        return float(
            self.nominal_radius_at_z_mm(z_mm)
            + self.radius_uncertainty_mm
            + self.facing_overhang_mm
        )

    def grasp_band_radius_upper_mm(self) -> float:
        """Maximum conservative radius within the intended grasp height band."""
        zs = np.linspace(self.grasp_z_min_mm, self.grasp_z_max_mm, 9)
        return max(self.upper_radius_at_z_mm(float(z)) for z in zs)

    def crown_overhang_above_grasp_mm(self) -> float:
        """Positive overhang (mm) if any section above grasp band is wider than grasp band."""
        grasp_r = self.grasp_band_radius_upper_mm()
        above_r = max(
            (
                float(s.radius_mm + self.radius_uncertainty_mm + self.facing_overhang_mm)
                for s in self.sections
                if s.z_high_mm > self.grasp_z_max_mm
            ),
            default=0.0,
        )
        return max(0.0, above_r - grasp_r)


def get_verified_piece_envelope(
    piece_type: str,
    *,
    facing: str | None = None,
) -> VerifiedPieceEnvelope:
    """Return the conservative verified piece profile envelope for Stage 0A."""
    ptype = piece_type.strip().lower()
    if ptype == "pawn":
        # Height (35.0 mm) and base diameter (19.5 mm) are steel-ruler measured in Gyroid's
        # physical_workstation_3d_v1.json; intermediate collar/neck/crown widths remain
        # unmeasured by caliper and therefore carry explicit conservative radii + uncertainty.
        return VerifiedPieceEnvelope(
            piece_type="pawn",
            height_mm=35.0,
            height_uncertainty_mm=0.5,
            base_radius_mm=9.75,
            radius_uncertainty_mm=0.75,
            grasp_z_min_mm=6.0,
            grasp_z_max_mm=15.0,
            grasp_nominal_z_mm=8.0,
            sections=(
                PieceProfileSection("base_plinth", 0.0, 5.5, 9.75),
                PieceProfileSection("lower_body_grasp_band", 5.5, 16.0, 7.75),
                PieceProfileSection("upper_neck", 16.0, 23.0, 5.75),
                PieceProfileSection("collar", 23.0, 26.0, 6.75),
                PieceProfileSection("crown_finial", 26.0, 35.0, 6.75),
            ),
            provenance_status="ruler_height_and_base_measured__profile_bands_pending_caliper",
            height_and_base_measured=True,
            intermediate_bands_measured=False,
            asymmetric_facing_required=False,
            facing_overhang_mm=0.0,
            notes="Base=19.5 mm and height=35.0 mm from steel ruler (Gyroid v1); neck/collar/crown radii are conservative upper envelopes pending caliper measurement.",
        )
    if ptype == "rook":
        return VerifiedPieceEnvelope(
            piece_type="rook",
            height_mm=45.0,
            height_uncertainty_mm=2.0,
            base_radius_mm=11.5,
            radius_uncertainty_mm=1.5,
            grasp_z_min_mm=8.0,
            grasp_z_max_mm=18.0,
            grasp_nominal_z_mm=10.0,
            sections=(
                PieceProfileSection("base_plinth", 0.0, 7.0, 11.5),
                PieceProfileSection("lower_shaft_grasp_band", 7.0, 26.0, 9.5),
                PieceProfileSection("upper_shaft", 26.0, 35.0, 8.75),
                PieceProfileSection("crenellated_turret_crown", 35.0, 45.0, 10.75),
            ),
            provenance_status="visually_estimated_pending_ruler_and_caliper",
            height_and_base_measured=False,
            intermediate_bands_measured=False,
            asymmetric_facing_required=False,
            facing_overhang_mm=0.0,
            notes="Turret crown overhangs upper shaft (+1.25 mm above grasp band); pending direct ruler/caliper check.",
        )
    if ptype == "bishop":
        return VerifiedPieceEnvelope(
            piece_type="bishop",
            height_mm=56.0,
            height_uncertainty_mm=2.5,
            base_radius_mm=11.5,
            radius_uncertainty_mm=1.5,
            grasp_z_min_mm=8.0,
            grasp_z_max_mm=19.0,
            grasp_nominal_z_mm=11.0,
            sections=(
                PieceProfileSection("base_plinth", 0.0, 7.5, 11.5),
                PieceProfileSection("lower_stem_grasp_band", 7.5, 24.0, 9.25),
                PieceProfileSection("collar", 24.0, 31.0, 8.5),
                PieceProfileSection("miter_head", 31.0, 50.0, 9.75),
                PieceProfileSection("miter_finial", 50.0, 56.0, 5.5),
            ),
            provenance_status="visually_estimated_pending_ruler_and_caliper",
            height_and_base_measured=False,
            intermediate_bands_measured=False,
            asymmetric_facing_required=False,
            facing_overhang_mm=0.0,
            notes="Tall tapered miter with slight miter bulge above lower stem; pending direct ruler/caliper check.",
        )
    if ptype == "knight":
        # Asymmetric horse head protrudes significantly along facing direction!
        facing_norm = (facing or "unknown").strip().lower()
        # Unknown facing adds conservative full snout overhang radially.
        overhang = 2.5 if facing_norm in ("facing_rank8", "facing_fileh", "n", "e", "s", "w") else 4.0
        return VerifiedPieceEnvelope(
            piece_type="knight",
            height_mm=50.0,
            height_uncertainty_mm=2.5,
            base_radius_mm=12.0,
            radius_uncertainty_mm=1.5,
            grasp_z_min_mm=8.0,
            grasp_z_max_mm=19.0,
            grasp_nominal_z_mm=11.8,
            sections=(
                PieceProfileSection("base_plinth", 0.0, 7.5, 12.0),
                PieceProfileSection("lower_chest_grasp_band", 7.5, 22.0, 10.25),
                PieceProfileSection("upper_neck_mane", 22.0, 34.0, 10.75),
                PieceProfileSection("horse_head_snout", 34.0, 50.0, 12.25),
            ),
            provenance_status="visually_estimated_pending_ruler_and_caliper",
            height_and_base_measured=False,
            intermediate_bands_measured=False,
            asymmetric_facing_required=True,
            facing_overhang_mm=overhang,
            notes=f"Asymmetric knight (facing={facing_norm!r}): horse head/snout overhangs lower grasp band; must record facing orientation on every trial.",
        )
    raise ValueError(f"Unsupported piece_type for Stage 0A envelope: {piece_type!r}")


def resolve_piece_envelope_with_vision(
    envelope: VerifiedPieceEnvelope,
    *,
    vision_est_height_mm: float | None = None,
    vision_est_width_mm: float | None = None,
) -> dict[str, Any]:
    """Combine a verified piece envelope with an online vision estimate WITHOUT shrinking it.

    Implements the Stage 0A height-floor invariant: a short visual silhouette estimate
    (e.g. 26.7, 27.4, or 8.2 mm on a 35.0 mm pawn) NEVER shrinks the crown clearance
    envelope; instead it flags ``vision_height_underreported = True`` and preserves the
    verified floor.
    """
    effective_height_upper_mm = envelope.max_height_upper_mm
    underreported = False
    height_deficit_mm = 0.0
    expanded_by_vision = False

    if vision_est_height_mm is not None and math.isfinite(float(vision_est_height_mm)):
        vh = float(vision_est_height_mm)
        height_deficit_mm = round(envelope.height_mm - vh, 2)
        if vh < envelope.height_mm - 3.0:
            underreported = True
        if vh > effective_height_upper_mm:
            effective_height_upper_mm = vh
            expanded_by_vision = True

    effective_base_radius_upper_mm = envelope.base_radius_mm + envelope.radius_uncertainty_mm
    width_underreported = False
    if vision_est_width_mm is not None and math.isfinite(float(vision_est_width_mm)):
        vr = 0.5 * float(vision_est_width_mm)
        if vr < envelope.base_radius_mm - 2.0:
            width_underreported = True
        effective_base_radius_upper_mm = max(effective_base_radius_upper_mm, vr)

    return {
        "piece_type": envelope.piece_type,
        "verified_height_mm": envelope.height_mm,
        "verified_height_upper_mm": envelope.max_height_upper_mm,
        "vision_est_height_mm": None if vision_est_height_mm is None else round(float(vision_est_height_mm), 2),
        "effective_crown_clearance_height_mm": round(effective_height_upper_mm, 2),
        "vision_height_underreported": underreported,
        "vision_height_deficit_mm": height_deficit_mm,
        "envelope_shrunk_by_vision": False,  # Hard invariant: always False!
        "envelope_expanded_by_vision": expanded_by_vision,
        "vision_est_width_mm": None if vision_est_width_mm is None else round(float(vision_est_width_mm), 2),
        "effective_base_radius_upper_mm": round(effective_base_radius_upper_mm, 2),
        "vision_width_underreported": width_underreported,
        "crown_overhang_above_grasp_mm": round(envelope.crown_overhang_above_grasp_mm(), 2),
    }


# --- 3. Mechanism-Verified Jaw Geometry & Alignment Inspection --------------


def _geom_world_bounding_sphere_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> tuple[np.ndarray, float, float]:
    """Return ``(center_mm, bounding_radius_mm, lowest_z_mm)`` for a MuJoCo primitive geom."""
    pos_mm = data.geom_xpos[geom_id].copy() * 1000.0
    gtype = int(model.geom_type[geom_id])
    sz_mm = model.geom_size[geom_id] * 1000.0
    R = data.geom_xmat[geom_id].reshape(3, 3)

    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(sz_mm[0])
        return pos_mm, r, float(pos_mm[2] - r)
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        rad = float(sz_mm[0])
        half_len = float(sz_mm[1])
        axis_z_mm = abs(float(R[2, 2])) * half_len
        return pos_mm, rad + half_len, float(pos_mm[2] - axis_z_mm - rad)
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        hx, hy, hz = float(sz_mm[0]), float(sz_mm[1]), float(sz_mm[2])
        # Exact lowest Z of oriented box
        dz_mm = abs(float(R[2, 0])) * hx + abs(float(R[2, 1])) * hy + abs(float(R[2, 2])) * hz
        return pos_mm, math.sqrt(hx * hx + hy * hy + hz * hz), float(pos_mm[2] - dz_mm)
    r = float(model.geom_rbound[geom_id]) * 1000.0
    return pos_mm, r, float(pos_mm[2] - r)


def _sample_geom_surface_points_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> tuple[np.ndarray, float]:
    """Return representative center points (N, 3) in mm + spherical radius (mm) for a pad geom.

    Using box corners / capsule endpoints + exact radius gives exact conservative signed
    distance to an axisymmetric vertical piece cylinder/profile without over-inflating
    long boxes by their diagonal bounding sphere.
    """
    pos_mm = data.geom_xpos[geom_id].copy() * 1000.0
    gtype = int(model.geom_type[geom_id])
    sz_mm = model.geom_size[geom_id] * 1000.0
    R = data.geom_xmat[geom_id].reshape(3, 3)

    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return pos_mm.reshape(1, 3), float(sz_mm[0])
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        rad = float(sz_mm[0])
        half_len = float(sz_mm[1])
        axis = R[:, 2]
        pts = np.vstack(
            [pos_mm - half_len * axis, pos_mm, pos_mm + half_len * axis]
        )
        return pts, rad
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        # Sample 8 corners + 6 face centers + center; radius=0 for corners (we add rubber outside)
        hx, hy, hz = float(sz_mm[0]), float(sz_mm[1]), float(sz_mm[2])
        local_pts = []
        for sx in (-1.0, 0.0, 1.0):
            for sy in (-1.0, 0.0, 1.0):
                for sz in (-1.0, 0.0, 1.0):
                    if sx == 0.0 and sy == 0.0 and sz == 0.0:
                        continue
                    local_pts.append([sx * hx, sy * hy, sz * hz])
        pts = pos_mm + (np.asarray(local_pts, dtype=np.float64) @ R.T)
        return pts, 0.0
    return pos_mm.reshape(1, 3), float(model.geom_rbound[geom_id]) * 1000.0


def inspect_jaw_pad_geometry(
    kin: RobotKinematics,
    q_deg: Sequence[float],
    board_frame: LocalBoardFrame,
    *,
    pad_uncertainty: PadSurfaceUncertainty | None = None,
    reference_xyz_m: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Inspect both fixed and moving jaw pads in board-frame coordinates from the MuJoCo mechanism.

    Verifies fixed-vs-moving body ownership directly from ``kin.model`` (never image orientation)
    and returns all three orientation angles separately:
    - ``fixed_edge_vs_row_deg`` (0..90 deg, plus signed version)
    - ``opening_vs_rank_deg`` (0..180 deg from ``e_open_pref``)
    - ``jaw_tilt_from_vertical_deg`` (0..90 deg from ``[0, 0, -1]``)
    """
    pad_u = pad_uncertainty or PadSurfaceUncertainty()
    q_arr = np.asarray(q_deg, dtype=np.float64).reshape(6)
    kin._set_pose(q_arr)
    m, d = kin.model, kin.data

    fixed_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, FIXED_JAW_BODY_NAME)
    moving_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, MOVING_JAW_BODY_NAME)
    if fixed_bid < 0 or moving_bid < 0:
        raise RuntimeError("Missing expected SO-101 jaw bodies in MuJoCo model.")

    # Verify body ownership of every working geom
    g_f1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip1")
    g_f2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip2")
    g_f3 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip3")
    g_m1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_moving_jaw_sph_tip1")
    g_m2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_moving_jaw_sph_tip2")
    g_m3 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_moving_jaw_sph_tip3")
    for gid in (g_f1, g_f2, g_f3):
        if int(m.geom_bodyid[gid]) != fixed_bid:
            raise RuntimeError(f"Geom {gid} is not owned by fixed body {FIXED_JAW_BODY_NAME}.")
    for gid in (g_m1, g_m2, g_m3):
        if int(m.geom_bodyid[gid]) != moving_bid:
            raise RuntimeError(f"Geom {gid} is not owned by moving body {MOVING_JAW_BODY_NAME}.")

    f1 = d.geom_xpos[g_f1].copy()
    f2 = d.geom_xpos[g_f2].copy()
    f3 = d.geom_xpos[g_f3].copy()
    m1 = d.geom_xpos[g_m1].copy()
    m2 = d.geom_xpos[g_m2].copy()
    m3 = d.geom_xpos[g_m3].copy()

    r_f1_mm = float(m.geom_size[g_f1, 0]) * 1000.0
    r_m1_mm = float(m.geom_size[g_m1, 0]) * 1000.0

    er = np.asarray(board_frame.e_row, dtype=np.float64)
    eo = np.asarray(board_frame.e_open_pref, dtype=np.float64)
    en = np.asarray(board_frame.e_normal, dtype=np.float64)

    # 1) Fixed lower working edge direction (f2 -> f3) projected into board plane vs e_row
    edge_vec = f3 - f2
    edge_xy = np.array([edge_vec[0], edge_vec[1], 0.0], dtype=np.float64)
    edge_xy_norm = float(np.linalg.norm(edge_xy))
    if edge_xy_norm > 1e-9:
        edge_u = edge_xy / edge_xy_norm
        # Align undirected line with +e_row so signed angle is in [-90, +90]
        if float(np.dot(edge_u, er)) < 0.0:
            edge_u = -edge_u
        c_row = float(np.clip(np.dot(edge_u, er), -1.0, 1.0))
        s_row = float(np.dot(edge_u, eo))
        fixed_edge_vs_row_signed_deg = math.degrees(math.atan2(s_row, c_row))
        fixed_edge_vs_row_deg = abs(fixed_edge_vs_row_signed_deg)
    else:
        fixed_edge_vs_row_signed_deg = 90.0
        fixed_edge_vs_row_deg = 90.0

    # 2) Opening direction (fixed_tip1 -> moving_tip1) projected into board plane vs e_open_pref
    open_vec = m1 - f1
    open_dist_mm = float(np.linalg.norm(open_vec) * 1000.0)
    open_xy = np.array([open_vec[0], open_vec[1], 0.0], dtype=np.float64)
    open_xy_norm = float(np.linalg.norm(open_xy))
    if open_xy_norm > 1e-9:
        open_u = open_xy / open_xy_norm
        c_op = float(np.clip(np.dot(open_u, eo), -1.0, 1.0))
        s_op = float(np.dot(open_u, er))
        opening_vs_rank_signed_deg = math.degrees(math.atan2(s_op, c_op))
        opening_vs_rank_deg = abs(opening_vs_rank_signed_deg)
        fixed_toward_robot_by_rank = bool(c_op > 0.0)
    else:
        opening_vs_rank_signed_deg = 180.0
        opening_vs_rank_deg = 180.0
        fixed_toward_robot_by_rank = False

    pan_xy = np.asarray(board_frame.robot_pan_anchor_xyz_m[:2], dtype=np.float64)
    fixed_range_mm = float(np.linalg.norm(f1[:2] - pan_xy) * 1000.0)
    moving_range_mm = float(np.linalg.norm(m1[:2] - pan_xy) * 1000.0)
    fixed_toward_robot_by_range = bool(fixed_range_mm < moving_range_mm)

    # 3) Fixed jaw tilt from downward vertical (-e_normal)
    # Use left_gripperframe pointing axis (+X of site_xmat, verified in RobotKinematics.fk)
    jaw_R = d.site_xmat[kin.jaw_site_id].reshape(3, 3)
    point_axis = jaw_R[:, 0]
    point_axis = point_axis / max(float(np.linalg.norm(point_axis)), 1e-12)
    jaw_tilt_from_vertical_deg = math.degrees(
        math.acos(float(np.clip(np.dot(point_axis, -en), -1.0, 1.0)))
    )

    # Lowest bare Z of fixed and moving pad working geoms
    fixed_lowest_z_mm = float("inf")
    fixed_lowest_geom = ""
    for gname in FIXED_PAD_WORKING_GEOMS:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            _, _, lz = _geom_world_bounding_sphere_mm(m, d, gid)
            if lz < fixed_lowest_z_mm:
                fixed_lowest_z_mm = lz
                fixed_lowest_geom = gname

    moving_lowest_z_mm = float("inf")
    moving_lowest_geom = ""
    for gname in MOVING_PAD_WORKING_GEOMS:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            _, _, lz = _geom_world_bounding_sphere_mm(m, d, gid)
            if lz < moving_lowest_z_mm:
                moving_lowest_z_mm = lz
                moving_lowest_geom = gname

    # Inside working surface of fixed pad: shifted toward moving jaw along open_u
    # by bare tip radius (0.75 mm) + rubber thickness (nominal or conservative upper).
    open_3d_u = open_vec / max(float(np.linalg.norm(open_vec)), 1e-9)
    fixed_inside_bare_m = f1 + open_3d_u * (r_f1_mm / 1000.0)
    fixed_inside_nom_m = f1 + open_3d_u * ((r_f1_mm + pad_u.rubber_thickness_nominal_mm) / 1000.0)
    fixed_inside_upper_m = f1 + open_3d_u * ((r_f1_mm + pad_u.rubber_thickness_max_mm) / 1000.0)
    moving_inside_bare_m = m1 - open_3d_u * (r_m1_mm / 1000.0)
    moving_inside_upper_m = m1 - open_3d_u * ((r_m1_mm + pad_u.rubber_thickness_max_mm) / 1000.0)

    bare_inside_aperture_mm = open_dist_mm - r_f1_mm - r_m1_mm
    rubber_nom_aperture_mm = bare_inside_aperture_mm - 2.0 * pad_u.rubber_thickness_nominal_mm
    rubber_min_aperture_mm = bare_inside_aperture_mm - 2.0 * pad_u.rubber_thickness_max_mm

    out: dict[str, Any] = {
        "mechanism_verified_fixed_body": FIXED_JAW_BODY_NAME,
        "mechanism_verified_moving_body": MOVING_JAW_BODY_NAME,
        "q_deg": [round(float(v), 3) for v in q_arr],
        "fixed_tip1_xyz_mm": [round(float(v * 1000.0), 3) for v in f1],
        "fixed_tip2_xyz_mm": [round(float(v * 1000.0), 3) for v in f2],
        "fixed_tip3_xyz_mm": [round(float(v * 1000.0), 3) for v in f3],
        "moving_tip1_xyz_mm": [round(float(v * 1000.0), 3) for v in m1],
        "moving_tip2_xyz_mm": [round(float(v * 1000.0), 3) for v in m2],
        "moving_tip3_xyz_mm": [round(float(v * 1000.0), 3) for v in m3],
        "fixed_inside_bare_xyz_mm": [round(float(v * 1000.0), 3) for v in fixed_inside_bare_m],
        "fixed_inside_rubber_nominal_xyz_mm": [round(float(v * 1000.0), 3) for v in fixed_inside_nom_m],
        "fixed_inside_rubber_upper_xyz_mm": [round(float(v * 1000.0), 3) for v in fixed_inside_upper_m],
        "moving_inside_bare_xyz_mm": [round(float(v * 1000.0), 3) for v in moving_inside_bare_m],
        "moving_inside_rubber_upper_xyz_mm": [round(float(v * 1000.0), 3) for v in moving_inside_upper_m],
        "fixed_edge_vs_row_deg": round(fixed_edge_vs_row_deg, 2),
        "fixed_edge_vs_row_signed_deg": round(fixed_edge_vs_row_signed_deg, 2),
        "opening_vs_rank_deg": round(opening_vs_rank_deg, 2),
        "opening_vs_rank_signed_deg": round(opening_vs_rank_signed_deg, 2),
        "jaw_tilt_from_vertical_deg": round(jaw_tilt_from_vertical_deg, 2),
        "fixed_side_toward_robot": bool(fixed_toward_robot_by_rank and fixed_toward_robot_by_range),
        "fixed_toward_robot_by_rank": fixed_toward_robot_by_rank,
        "fixed_toward_robot_by_range": fixed_toward_robot_by_range,
        "fixed_tip_base_range_mm": round(fixed_range_mm, 2),
        "moving_tip_base_range_mm": round(moving_range_mm, 2),
        "tip_center_distance_mm": round(open_dist_mm, 2),
        "bare_inside_aperture_mm": round(bare_inside_aperture_mm, 2),
        "rubber_nominal_inside_aperture_mm": round(rubber_nom_aperture_mm, 2),
        "rubber_conservative_min_aperture_mm": round(rubber_min_aperture_mm, 2),
        "fixed_lowest_bare_z_mm": round(fixed_lowest_z_mm, 2),
        "fixed_lowest_bare_geom": fixed_lowest_geom,
        "fixed_lowest_rubber_upper_z_mm": round(
            fixed_lowest_z_mm - pad_u.conservative_bottom_overhang_mm, 2
        ),
        "moving_lowest_bare_z_mm": round(moving_lowest_z_mm, 2),
        "moving_lowest_bare_geom": moving_lowest_geom,
        "moving_lowest_rubber_upper_z_mm": round(
            moving_lowest_z_mm - pad_u.conservative_bottom_overhang_mm, 2
        ),
        "pad_uncertainty_provenance": pad_u.provenance_status,
    }

    if reference_xyz_m is not None:
        ref = np.asarray(reference_xyz_m, dtype=np.float64).reshape(3)
        out["fixed_tip1_offset_from_ref_mm"] = {
            k: round(v, 3) for k, v in board_frame.world_delta_to_local_mm(f1 - ref).items()
        }
        out["fixed_inside_upper_offset_from_ref_mm"] = {
            k: round(v, 3)
            for k, v in board_frame.world_delta_to_local_mm(fixed_inside_upper_m - ref).items()
        }
        out["moving_inside_upper_offset_from_ref_mm"] = {
            k: round(v, 3)
            for k, v in board_frame.world_delta_to_local_mm(moving_inside_upper_m - ref).items()
        }
    return out


# --- 4. Joint Wrist-Roll + Pitch Row-Parallel Fixed-Pad Solver --------------


def _solve_fixed_inside_ik(
    kin: RobotKinematics,
    target_fixed_inside_xyz_m: Sequence[float],
    board_frame: LocalBoardFrame,
    *,
    gripper_pct: float,
    seed_deg: Sequence[float],
    pitch_deg: float,
    wrist_roll_deg: float,
    pad_radial_offset_mm: float,
) -> list[float]:
    """Solve IK so the inside surface of the fixed pad hits ``target_fixed_inside_xyz_m``."""
    target = np.asarray(target_fixed_inside_xyz_m, dtype=np.float64).reshape(3)
    rad = math.radians(pitch_deg)
    axis = np.array([0.02, -math.sin(rad), -math.cos(rad)], dtype=np.float64)
    axis /= np.linalg.norm(axis)

    jaw_t = target.copy()
    q_cur = list(seed_deg)
    g_f1 = mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip1")
    g_m1 = mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_GEOM, "left_moving_jaw_sph_tip1")
    residual_mm = 999.0

    for _ in range(7):
        sol = kin.solve_ik(
            jaw_t,
            approach_axis=axis,
            seed_deg=q_cur,
            wrist_roll_deg=wrist_roll_deg,
            gripper_pct=gripper_pct,
        )
        q_sol = list(sol["q_deg"])
        kin._set_pose(q_sol)
        f1 = kin.data.geom_xpos[g_f1].copy()
        m1 = kin.data.geom_xpos[g_m1].copy()
        open_v = m1 - f1
        open_u = open_v / max(float(np.linalg.norm(open_v)), 1e-9)
        fixed_inside = f1 + open_u * (pad_radial_offset_mm / 1000.0)
        err = target - fixed_inside
        residual_mm = float(np.linalg.norm(err) * 1000.0)
        if not math.isfinite(residual_mm) or not np.isfinite(q_sol).all():
            raise PhysicalGatewayError("Non-finite fixed-pad IK solution.")
        jaw_t = jaw_t + err
        q_cur = q_sol[:5] + [float(gripper_pct)]
        if residual_mm < 0.15:
            break

    if residual_mm > 2.5:
        raise PhysicalGatewayError(
            f"Fixed-pad IK missed requested inside-pad target by {residual_mm:.2f} mm.",
            details={"fixed_pad_error_mm": residual_mm, "tolerance_mm": 2.5},
        )
    return q_cur


def solve_fixed_pad_aligned_ik(
    kin: RobotKinematics,
    piece_center_xyz_m: Sequence[float],
    board_frame: LocalBoardFrame,
    *,
    targeting_mode: str = "fixed_pad_offset",
    target_fixed_gap_mm: float = 4.0,
    piece_grasp_radius_upper_mm: float = 8.5,
    gripper_pct: float = 26.0,
    pinch_ref_grip_pct: float = 17.8,
    align_edge_to_row: bool = True,
    fixed_wrist_roll_deg: float = -15.0,
    preferred_pitch_deg: float = 10.0,
    fallback_pitches_deg: Sequence[float] = (16.0, 22.0, 28.0),
    seed_deg: Sequence[float] = (-22.0, -18.0, 26.0, 68.0, -15.0, 26.0),
    start_deg: Sequence[float] | None = None,
    max_excursion_deg: float = 175.0,
    pad_uncertainty: PadSurfaceUncertainty | None = None,
    route: SyncRoute | None = None,
    require_fixed_toward_robot: bool = True,
    max_row_angle_deg: float = 10.0,
) -> dict[str, Any]:
    """Solve joint wrist_roll + pitch IK for fixed-pad or midpoint targeting with row alignment.

    When ``align_edge_to_row=True``, iteratively updates ``wrist_roll`` inside calibrated
    joint limits and excursion bounds to drive ``fixed_edge_vs_row_deg -> 0 deg`` while
    keeping ``fixed_side_toward_robot = True``. Never silently ignores an infeasible pose;
    returns ``feasible = False`` with explicit ``refusal_reason`` if no valid pose exists.
    """
    pad_u = pad_uncertainty or PadSurfaceUncertainty()
    piece_xyz = np.asarray(piece_center_xyz_m, dtype=np.float64).reshape(3)
    eo = np.asarray(board_frame.e_open_pref, dtype=np.float64)

    # Inside fixed pad sits on the robot side (-e_open_pref) of piece center by
    # (piece_grasp_radius_upper_mm + target_fixed_gap_mm).
    target_fixed_inside_m = piece_xyz - eo * (
        (piece_grasp_radius_upper_mm + target_fixed_gap_mm) / 1000.0
    )
    g_f1 = mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip1")
    r_f1_mm = float(kin.model.geom_size[g_f1, 0]) * 1000.0
    pad_radial_offset_mm = r_f1_mm + pad_u.conservative_radial_inflation_mm

    pitches = [float(preferred_pitch_deg)] + [
        float(p)
        for p in fallback_pitches_deg
        if abs(float(p) - float(preferred_pitch_deg)) > 0.5
    ]
    start_arr = np.asarray(start_deg, dtype=np.float64)[:5] if start_deg is not None else None

    # Determine calibrated wrist_roll limits (with 1 deg margin)
    wr_lo_deg = float(np.rad2deg(kin.limits[4, 0])) + 1.0
    wr_hi_deg = float(np.rad2deg(kin.limits[4, 1])) - 1.0
    if kin.calibration is not None:
        from .robot_bench import calibrated_bounds_units

        c_lo, c_hi = calibrated_bounds_units(kin.calibration)
        wr_lo_deg = max(wr_lo_deg, float(c_lo[4]) + 1.0)
        wr_hi_deg = min(wr_hi_deg, float(c_hi[4]) - 1.0)

    def _solve_one(pitch_d: float, roll_d: float, q_s: Sequence[float]) -> list[float]:
        if targeting_mode == "pinch_midpoint":
            return solve_pinch_ik(
                kin,
                piece_xyz,
                gripper_pct=gripper_pct,
                seed_deg=q_s,
                pitch_deg=pitch_d,
                wrist_roll_deg=roll_d,
                pinch_ref_grip_pct=pinch_ref_grip_pct,
            )
        if targeting_mode == "fixed_pad_offset":
            return _solve_fixed_inside_ik(
                kin,
                target_fixed_inside_m,
                board_frame,
                gripper_pct=gripper_pct,
                seed_deg=q_s,
                pitch_deg=pitch_d,
                wrist_roll_deg=roll_d,
                pad_radial_offset_mm=pad_radial_offset_mm,
            )
        raise ValueError(f"Unknown targeting_mode: {targeting_mode!r}")

    def _check_excursion(q_sol: Sequence[float]) -> float:
        if start_arr is None:
            return 0.0
        exc = np.abs(np.asarray(q_sol[:5], dtype=np.float64) - start_arr)
        exc[4] = abs(shortest_delta_degrees(float(q_sol[4]), float(start_arr[4])))
        return float(np.max(exc))

    refusals: list[str] = []
    best_any: dict[str, Any] | None = None

    for pitch_d in pitches:
        # Step 1: initial solve at fixed_wrist_roll_deg
        roll_cur = float(np.clip(fixed_wrist_roll_deg, wr_lo_deg, wr_hi_deg))
        try:
            q_cur = _solve_one(pitch_d, roll_cur, seed_deg)
        except Exception as exc:
            refusals.append(f"pitch={pitch_d:.1f}: initial IK failed ({exc})")
            continue

        # Step 2: if align_edge_to_row, determine numerical derivative d(signed_edge_angle)/d(roll)
        # and iterate up to 6 steps to zero fixed_edge_vs_row_signed_deg!
        if align_edge_to_row:
            slope_est: float | None = None
            for _ in range(6):
                geom = inspect_jaw_pad_geometry(
                    kin, q_cur, board_frame, pad_uncertainty=pad_u, reference_xyz_m=piece_xyz
                )
                err_deg = float(geom["fixed_edge_vs_row_signed_deg"])
                if abs(err_deg) <= 0.4 and (
                    not require_fixed_toward_robot or geom["fixed_side_toward_robot"]
                ):
                    break
                # Estimate local sensitivity d(err)/d(roll) once via +2 deg perturbation, then reuse
                if slope_est is None:
                    step_probe = 2.0 if roll_cur + 2.0 <= wr_hi_deg else -2.0
                    try:
                        q_probe = _solve_one(pitch_d, roll_cur + step_probe, q_cur)
                        g_probe = inspect_jaw_pad_geometry(
                            kin, q_probe, board_frame, pad_uncertainty=pad_u
                        )
                        d_err = float(g_probe["fixed_edge_vs_row_signed_deg"]) - err_deg
                        if d_err > 90.0:
                            d_err -= 180.0
                        elif d_err < -90.0:
                            d_err += 180.0
                        slope_est = d_err / step_probe
                    except Exception:
                        slope_est = 1.0
                    if abs(slope_est) < 0.15:
                        slope_est = 1.0 if slope_est >= 0.0 else -1.0
                delta_roll = float(np.clip(-err_deg / slope_est, -45.0, 45.0))
                cand_roll = float(np.clip(roll_cur + delta_roll, wr_lo_deg, wr_hi_deg))
                if abs(cand_roll - roll_cur) < 0.05:
                    break
                try:
                    q_next = _solve_one(pitch_d, cand_roll, q_cur)
                except Exception:
                    break
                q_cur = q_next
                roll_cur = cand_roll
                geom_post = None
            if True:
                geom_post = inspect_jaw_pad_geometry(
                    kin, q_cur, board_frame, pad_uncertainty=pad_u, reference_xyz_m=piece_xyz
                )
            if require_fixed_toward_robot and not geom_post["fixed_side_toward_robot"]:
                for flip in (roll_cur + 180.0, roll_cur - 180.0):
                    if wr_lo_deg <= flip <= wr_hi_deg:
                        try:
                            q_flip = _solve_one(pitch_d, flip, q_cur)
                            g_flip = inspect_jaw_pad_geometry(
                                kin, q_flip, board_frame, pad_uncertainty=pad_u, reference_xyz_m=piece_xyz
                            )
                            if g_flip["fixed_side_toward_robot"]:
                                q_cur = q_flip
                                roll_cur = flip
                                geom_post = g_flip
                                break
                        except Exception:
                            continue
        else:
            geom_post = inspect_jaw_pad_geometry(
                kin, q_cur, board_frame, pad_uncertainty=pad_u, reference_xyz_m=piece_xyz
            )

        exc_deg = _check_excursion(q_cur)
        if exc_deg > float(max_excursion_deg):
            refusals.append(
                f"pitch={pitch_d:.1f}: excursion {exc_deg:.1f} deg > {max_excursion_deg:.1f} deg"
            )
            continue

        sync_ok = True
        sync_err = None
        if route is not None:
            try:
                route.check_observation(np.asarray(q_cur, dtype=np.float64))
            except Exception as exc:
                sync_ok = False
                sync_err = str(exc)
        if not sync_ok:
            refusals.append(f"pitch={pitch_d:.1f}: SyncRoute rejected ({sync_err})")
            continue

        cand = {
            "feasible": True,
            "targeting_mode": targeting_mode,
            "align_edge_to_row": bool(align_edge_to_row),
            "pitch_deg": float(pitch_d),
            "wrist_roll_deg": round(float(roll_cur), 2),
            "q_deg": [round(float(v), 3) for v in q_cur],
            "excursion_deg": round(exc_deg, 2),
            "geometry": geom_post,
            "refusal_reason": None,
            "prior_pitch_refusals": list(refusals),
        }

        if require_fixed_toward_robot and not geom_post["fixed_side_toward_robot"]:
            refusals.append(
                f"pitch={pitch_d:.1f}: fixed pad not toward robot (opening_vs_rank={geom_post['opening_vs_rank_deg']:.1f} deg)"
            )
            if best_any is None:
                best_any = {**cand, "feasible": False, "refusal_reason": refusals[-1]}
            continue

        if align_edge_to_row and float(geom_post["fixed_edge_vs_row_deg"]) > float(max_row_angle_deg):
            refusals.append(
                f"pitch={pitch_d:.1f}: achieved fixed_edge_vs_row={geom_post['fixed_edge_vs_row_deg']:.1f} deg > {max_row_angle_deg:.1f} deg"
            )
            if best_any is None:
                best_any = {**cand, "feasible": False, "refusal_reason": refusals[-1]}
            continue

        return cand

    if best_any is not None:
        best_any["prior_pitch_refusals"] = list(refusals)
        return best_any
    return {
        "feasible": False,
        "targeting_mode": targeting_mode,
        "align_edge_to_row": bool(align_edge_to_row),
        "pitch_deg": None,
        "wrist_roll_deg": None,
        "q_deg": None,
        "excursion_deg": None,
        "geometry": None,
        "refusal_reason": "; ".join(refusals) if refusals else "No feasible IK pose found.",
        "prior_pitch_refusals": list(refusals),
    }


# --- 5. Continuous Crown-to-Grasp Swept-Volume Verification -----------------


def _signed_sep_pad_to_piece_mm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_names: Sequence[str],
    piece_base_xyz_m: np.ndarray,
    envelope: VerifiedPieceEnvelope,
    pad_uncertainty: PadSurfaceUncertainty,
    *,
    effective_crown_height_mm: float | None = None,
) -> dict[str, Any]:
    """Compute exact conservative signed 3D separation (mm) between one pad and a piece envelope.

    Positive = clear; negative = penetration into the verified piece + rubber envelope.
    """
    p_base_mm = piece_base_xyz_m * 1000.0
    h_max = (
        float(effective_crown_height_mm)
        if effective_crown_height_mm is not None
        else envelope.max_height_upper_mm
    )
    rub = pad_uncertainty.conservative_radial_inflation_mm
    min_sep = float("inf")
    worst_geom = ""
    worst_z_above_board_mm = 0.0
    lowest_pad_z_mm = float("inf")

    for gname in geom_names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid < 0:
            continue
        pts_mm, bare_rad = _sample_geom_surface_points_mm(model, data, gid)
        eff_rad = bare_rad + rub
        for pt in pts_mm:
            z_rel = float(pt[2] - p_base_mm[2])
            lowest_pad_z_mm = min(lowest_pad_z_mm, float(pt[2] - bare_rad))
            r_xy = float(math.hypot(float(pt[0] - p_base_mm[0]), float(pt[1] - p_base_mm[1])))

            # Distance to the full vertical stack of piece sections
            if z_rel > h_max:
                dz = z_rel - h_max
                top_r = envelope.upper_radius_at_z_mm(h_max)
                dr = max(0.0, r_xy - top_r)
                dist = math.hypot(dr, dz) - eff_rad
            elif z_rel < 0.0:
                dz = -z_rel
                bot_r = envelope.upper_radius_at_z_mm(0.0)
                dr = max(0.0, r_xy - bot_r)
                dist = math.hypot(dr, dz) - eff_rad
            else:
                # Inside [0, h_max]: check against every section band cleanly
                best_d_pt = float("inf")
                for sec in envelope.sections:
                    sec_hi = h_max if sec is envelope.sections[-1] else sec.z_high_mm
                    r_sec = float(
                        sec.radius_mm + envelope.radius_uncertainty_mm + envelope.facing_overhang_mm
                    )
                    if z_rel < sec.z_low_mm:
                        dz = sec.z_low_mm - z_rel
                    elif z_rel > sec_hi:
                        dz = z_rel - sec_hi
                    else:
                        dz = 0.0
                    dr = r_xy - r_sec
                    if dz == 0.0:
                        d_sec = dr - eff_rad
                    elif dr <= 0.0:
                        d_sec = dz - eff_rad
                    else:
                        d_sec = math.hypot(dr, dz) - eff_rad
                    if d_sec < best_d_pt:
                        best_d_pt = d_sec
                dist = best_d_pt

            if dist < min_sep:
                min_sep = float(dist)
                worst_geom = gname
                worst_z_above_board_mm = z_rel

    return {
        "signed_separation_mm": round(min_sep, 3),
        "worst_geom": worst_geom,
        "worst_z_above_board_mm": round(worst_z_above_board_mm, 2),
        "lowest_bare_z_mm": round(lowest_pad_z_mm, 2),
    }


def _max_pad_point_step_mm(
    prev_pts: dict[str, np.ndarray],
    curr_pts: dict[str, np.ndarray],
) -> float:
    """Maximum Euclidean displacement (mm) of any pad geom center between consecutive samples."""
    max_step = 0.0
    for k, p1 in curr_pts.items():
        if k in prev_pts:
            step = float(np.linalg.norm(p1 - prev_pts[k]))
            if step > max_step:
                max_step = step
    return max_step


def verify_swept_descent_envelope(
    kin: RobotKinematics,
    q_path_deg: Sequence[Sequence[float]],
    piece_base_xyz_m: Sequence[float],
    envelope: VerifiedPieceEnvelope,
    board_frame: LocalBoardFrame,
    *,
    pad_uncertainty: PadSurfaceUncertainty | None = None,
    neighbor_bases_xyz_m: Mapping[str, tuple[Sequence[float], VerifiedPieceEnvelope]] | None = None,
    uncertainty_bound_mm: float = 0.0,
    board_z_uncertainty_mm: float = 3.5,
    required_piece_clearance_mm: float = 1.0,
    required_board_clearance_mm: float = 2.0,
    required_neighbor_clearance_mm: float = 2.5,
    effective_crown_height_mm: float | None = None,
    subdivide_max_joint_step_deg: float = 1.2,
) -> dict[str, Any]:
    """Verify BOTH pads along a full opening+descent path with conservative inter-sample bounds.

    Automatically subdivides consecutive waypoints in joint space (pure FK, zero IK) so the
    between-sample pad displacement ``step_mm`` stays tightly bounded (~0.5-1.2 mm), then
    applies the exact Lipschitz continuous-sweep lower bound ``min(sep_k, sep_{k+1}) - 0.5*step_mm``.
    """
    pad_u = pad_uncertainty or PadSurfaceUncertainty()
    p_base = np.asarray(piece_base_xyz_m, dtype=np.float64).reshape(3)
    m, d = kin.model, kin.data
    h_eff = (
        float(effective_crown_height_mm)
        if effective_crown_height_mm is not None
        else envelope.max_height_upper_mm
    )

    # Densify waypoint path in joint space for tight continuous-sweep bounds
    dense_path: list[np.ndarray] = []
    raw_pts = [np.asarray(q, dtype=np.float64).reshape(6) for q in q_path_deg]
    for i, q0 in enumerate(raw_pts):
        if i == 0:
            dense_path.append(q0)
            continue
        q_prev = raw_pts[i - 1]
        max_dq = float(np.max(np.abs(q0 - q_prev)))
        n_sub = max(1, int(math.ceil(max_dq / max(float(subdivide_max_joint_step_deg), 0.2))))
        for s in range(1, n_sub + 1):
            a = float(s) / float(n_sub)
            dense_path.append((1.0 - a) * q_prev + a * q0)

    all_pad_geoms = FIXED_PAD_WORKING_GEOMS + MOVING_PAD_WORKING_GEOMS
    pad_gids = {
        g: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in all_pad_geoms
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) >= 0
    }

    samples: list[dict[str, Any]] = []
    prev_centers: dict[str, np.ndarray] = {}
    prev_fix_sep: float | None = None
    prev_mov_sep: float | None = None
    prev_board_sep: float | None = None
    prev_nb_sep: float | None = None

    min_fix_discrete = float("inf")
    min_mov_discrete = float("inf")
    min_fix_cont = float("inf")
    min_mov_cont = float("inf")
    min_board_cont = float("inf")
    min_nb_cont = float("inf")
    worst_nb_name: str | None = None
    max_step_mm = 0.0

    # Track horizontal XY sway of fixed inside pad below crown height
    below_crown_fix_xy: list[np.ndarray] = []
    below_crown_mov_xy: list[np.ndarray] = []
    edge_angles: list[float] = []
    fixed_toward_all = True

    for idx, q_arr in enumerate(dense_path):
        kin._set_pose(q_arr)

        curr_centers = {g: d.geom_xpos[gid].copy() * 1000.0 for g, gid in pad_gids.items()}
        step_mm = _max_pad_point_step_mm(prev_centers, curr_centers) if prev_centers else 0.0
        max_step_mm = max(max_step_mm, step_mm)

        fix_eval = _signed_sep_pad_to_piece_mm(
            m, d, FIXED_PAD_WORKING_GEOMS, p_base, envelope, pad_u,
            effective_crown_height_mm=h_eff,
        )
        mov_eval = _signed_sep_pad_to_piece_mm(
            m, d, MOVING_PAD_WORKING_GEOMS, p_base, envelope, pad_u,
            effective_crown_height_mm=h_eff,
        )
        geom_info = inspect_jaw_pad_geometry(
            kin, q_arr, board_frame, pad_uncertainty=pad_u, reference_xyz_m=p_base
        )
        edge_angles.append(float(geom_info["fixed_edge_vs_row_deg"]))
        if not geom_info["fixed_side_toward_robot"]:
            fixed_toward_all = False

        # Lowest pad Z relative to board top (accounting for rubber bottom overhang + Z uncertainty)
        lowest_bare_z = min(
            float(geom_info["fixed_lowest_bare_z_mm"]),
            float(geom_info["moving_lowest_bare_z_mm"]),
        )
        board_sep_mm = (
            lowest_bare_z
            - pad_u.conservative_bottom_overhang_mm
            - float(p_base[2] * 1000.0)
            - float(board_z_uncertainty_mm)
        )

        # Neighbor clearance (both pads against all occupied neighbors)
        nb_sep_here = float("inf")
        nb_who_here: str | None = None
        if neighbor_bases_xyz_m:
            for nb_sq, (nb_xyz, nb_env) in neighbor_bases_xyz_m.items():
                nb_base = np.asarray(nb_xyz, dtype=np.float64).reshape(3)
                nf = _signed_sep_pad_to_piece_mm(
                    m, d, FIXED_PAD_WORKING_GEOMS, nb_base, nb_env, pad_u
                )
                nm = _signed_sep_pad_to_piece_mm(
                    m, d, MOVING_PAD_WORKING_GEOMS, nb_base, nb_env, pad_u
                )
                s_nb = min(float(nf["signed_separation_mm"]), float(nm["signed_separation_mm"]))
                if s_nb < nb_sep_here:
                    nb_sep_here = s_nb
                    nb_who_here = nb_sq

        f_sep = float(fix_eval["signed_separation_mm"])
        m_sep = float(mov_eval["signed_separation_mm"])
        min_fix_discrete = min(min_fix_discrete, f_sep)
        min_mov_discrete = min(min_mov_discrete, m_sep)

        # Inter-sample continuous lower bound on segment [idx-1, idx]
        half_step = 0.5 * step_mm
        f_cont = f_sep if prev_fix_sep is None else min(prev_fix_sep, f_sep) - half_step
        m_cont = m_sep if prev_mov_sep is None else min(prev_mov_sep, m_sep) - half_step
        b_cont = board_sep_mm if prev_board_sep is None else min(prev_board_sep, board_sep_mm) - half_step
        min_fix_cont = min(min_fix_cont, f_cont)
        min_mov_cont = min(min_mov_cont, m_cont)
        min_board_cont = min(min_board_cont, b_cont)

        if neighbor_bases_xyz_m:
            n_cont = nb_sep_here if prev_nb_sep is None else min(prev_nb_sep, nb_sep_here) - half_step
            if n_cont < min_nb_cont:
                min_nb_cont = n_cont
                worst_nb_name = nb_who_here
            prev_nb_sep = nb_sep_here

        # Track horizontal XY span below nominal crown height
        f_tip_z_rel = float(geom_info["fixed_tip1_xyz_mm"][2] - p_base[2] * 1000.0)
        if f_tip_z_rel <= h_eff:
            below_crown_fix_xy.append(np.asarray(geom_info["fixed_tip1_xyz_mm"][:2], dtype=np.float64))
            below_crown_mov_xy.append(np.asarray(geom_info["moving_tip1_xyz_mm"][:2], dtype=np.float64))

        samples.append(
            {
                "idx": idx,
                "fixed_tip_z_above_board_mm": round(f_tip_z_rel, 2),
                "fixed_sep_mm": f_sep,
                "moving_sep_mm": m_sep,
                "board_sep_mm": round(board_sep_mm, 2),
                "step_mm": round(step_mm, 2),
                "fixed_edge_vs_row_deg": geom_info["fixed_edge_vs_row_deg"],
                "opening_vs_rank_deg": geom_info["opening_vs_rank_deg"],
                "jaw_tilt_from_vertical_deg": geom_info["jaw_tilt_from_vertical_deg"],
            }
        )

        prev_centers = curr_centers
        prev_fix_sep = f_sep
        prev_mov_sep = m_sep
        prev_board_sep = board_sep_mm

    def _pairwise_xy_span(pts: list[np.ndarray]) -> float:
        if len(pts) < 2:
            return 0.0
        arr = np.asarray(pts, dtype=np.float64)
        diff = arr[:, None, :] - arr[None, :, :]
        return float(np.max(np.linalg.norm(diff, axis=-1)))

    fix_xy_span_mm = _pairwise_xy_span(below_crown_fix_xy)
    mov_xy_span_mm = _pairwise_xy_span(below_crown_mov_xy)

    # Margin after subtracting one-sided tracking/model uncertainty bound U_bound
    u_mm = float(uncertainty_bound_mm)
    fix_margin_mm = min_fix_cont - u_mm - float(required_piece_clearance_mm)
    mov_margin_mm = min_mov_cont - u_mm - float(required_piece_clearance_mm)
    board_margin_mm = min_board_cont - u_mm - float(required_board_clearance_mm)
    nb_margin_mm = (
        (min_nb_cont - u_mm - float(required_neighbor_clearance_mm))
        if neighbor_bases_xyz_m
        else None
    )

    blockers: list[str] = []
    if fix_margin_mm < 0.0:
        blockers.append(
            f"fixed_pad_swept_clearance_violation (cont={min_fix_cont:.2f} - U={u_mm:.2f} < req={required_piece_clearance_mm:.2f} mm)"
        )
    if mov_margin_mm < 0.0:
        blockers.append(
            f"moving_pad_swept_clearance_violation (cont={min_mov_cont:.2f} - U={u_mm:.2f} < req={required_piece_clearance_mm:.2f} mm)"
        )
    if board_margin_mm < 0.0:
        blockers.append(
            f"board_clearance_violation (cont={min_board_cont:.2f} - U={u_mm:.2f} < req={required_board_clearance_mm:.2f} mm)"
        )
    if nb_margin_mm is not None and nb_margin_mm < 0.0:
        blockers.append(
            f"neighbor_{worst_nb_name}_clearance_violation (cont={min_nb_cont:.2f} - U={u_mm:.2f} < req={required_neighbor_clearance_mm:.2f} mm)"
        )

    final_fix_gap_mm = samples[-1]["fixed_sep_mm"] if samples else None
    final_mov_gap_mm = samples[-1]["moving_sep_mm"] if samples else None

    return {
        "passed": len(blockers) == 0,
        "blockers": blockers,
        "n_samples": len(samples),
        "max_inter_sample_pad_step_mm": round(max_step_mm, 3),
        "uncertainty_bound_mm": round(u_mm, 3),
        "board_z_uncertainty_mm": round(float(board_z_uncertainty_mm), 3),
        "min_fixed_discrete_sep_mm": round(min_fix_discrete, 3),
        "min_fixed_continuous_sep_mm": round(min_fix_cont, 3),
        "min_moving_discrete_sep_mm": round(min_mov_discrete, 3),
        "min_moving_continuous_sep_mm": round(min_mov_cont, 3),
        "min_board_continuous_sep_mm": round(min_board_cont, 3),
        "min_neighbor_continuous_sep_mm": None if not neighbor_bases_xyz_m else round(min_nb_cont, 3),
        "worst_neighbor": worst_nb_name,
        "fixed_margin_mm": round(fix_margin_mm, 3),
        "moving_margin_mm": round(mov_margin_mm, 3),
        "board_margin_mm": round(board_margin_mm, 3),
        "neighbor_margin_mm": None if nb_margin_mm is None else round(nb_margin_mm, 3),
        "final_grasp_fixed_gap_mm": final_fix_gap_mm,
        "final_grasp_moving_gap_mm": final_mov_gap_mm,
        "fixed_xy_span_below_crown_mm": round(fix_xy_span_mm, 3),
        "moving_xy_span_below_crown_mm": round(mov_xy_span_mm, 3),
        "max_fixed_edge_vs_row_deg": round(max(edge_angles), 2) if edge_angles else None,
        "final_fixed_edge_vs_row_deg": edge_angles[-1] if edge_angles else None,
        "fixed_side_toward_robot_all_samples": fixed_toward_all,
        "samples_summary": [samples[0], samples[len(samples) // 2], samples[-1]] if samples else [],
    }


def build_descent_paths(
    kin: RobotKinematics,
    piece_base_xyz_m: Sequence[float],
    envelope: VerifiedPieceEnvelope,
    board_frame: LocalBoardFrame,
    *,
    targeting_mode: str = "fixed_pad_offset",
    target_fixed_gap_mm: float = 4.0,
    open_grip_pct: float = 26.0,
    pinch_ref_grip_pct: float = 17.8,
    pre_grasp_clearance_m: float = 0.046,
    align_edge_to_row: bool = True,
    fixed_wrist_roll_deg: float = -15.0,
    preferred_pitch_deg: float = 10.0,
    fallback_pitches_deg: Sequence[float] = (16.0, 22.0, 28.0),
    n_descent_steps: int = 16,
    start_deg: Sequence[float] | None = None,
    pad_uncertainty: PadSurfaceUncertainty | None = None,
    route: SyncRoute | None = None,
    max_row_angle_deg: float = 10.0,
) -> dict[str, Any]:
    """Build BOTH a joint-interpolated descent and a constant-orientation Cartesian final descent.

    Also verifies moving-pad contact reachability on closure (from ``open_grip_pct`` down to
    ``closed_grip_pct = 2%``).
    """
    pad_u = pad_uncertainty or PadSurfaceUncertainty()
    p_base = np.asarray(piece_base_xyz_m, dtype=np.float64).reshape(3)
    grasp_xyz = p_base + np.array([0.0, 0.0, envelope.grasp_nominal_z_mm / 1000.0], dtype=np.float64)
    pre_xyz = p_base + np.array(
        [0.0, 0.0, max(pre_grasp_clearance_m, (envelope.max_height_upper_mm + 10.0) / 1000.0)],
        dtype=np.float64,
    )
    grasp_r_u = envelope.grasp_band_radius_upper_mm()

    # Solve bottom grasp pose first so pitch is consistent across the final descent
    bot = solve_fixed_pad_aligned_ik(
        kin,
        grasp_xyz,
        board_frame,
        targeting_mode=targeting_mode,
        target_fixed_gap_mm=target_fixed_gap_mm,
        piece_grasp_radius_upper_mm=grasp_r_u,
        gripper_pct=open_grip_pct,
        pinch_ref_grip_pct=pinch_ref_grip_pct,
        align_edge_to_row=align_edge_to_row,
        fixed_wrist_roll_deg=fixed_wrist_roll_deg,
        preferred_pitch_deg=preferred_pitch_deg,
        fallback_pitches_deg=fallback_pitches_deg,
        start_deg=start_deg,
        pad_uncertainty=pad_u,
        route=route,
        max_row_angle_deg=max_row_angle_deg,
    )
    if not bot["feasible"] or bot["q_deg"] is None:
        return {
            "feasible": False,
            "refusal_reason": bot["refusal_reason"],
            "bottom_solution": bot,
        }

    chosen_pitch = float(bot["pitch_deg"])
    q_bot = np.asarray(bot["q_deg"], dtype=np.float64)

    # Solve top pre-grasp open pose at the same pitch so descent stays clean
    top = solve_fixed_pad_aligned_ik(
        kin,
        pre_xyz,
        board_frame,
        targeting_mode=targeting_mode,
        target_fixed_gap_mm=target_fixed_gap_mm,
        piece_grasp_radius_upper_mm=grasp_r_u,
        gripper_pct=open_grip_pct,
        pinch_ref_grip_pct=pinch_ref_grip_pct,
        align_edge_to_row=align_edge_to_row,
        fixed_wrist_roll_deg=float(bot["wrist_roll_deg"]),
        preferred_pitch_deg=chosen_pitch,
        fallback_pitches_deg=(chosen_pitch,),
        seed_deg=q_bot,
        start_deg=start_deg,
        pad_uncertainty=pad_u,
        route=route,
        max_row_angle_deg=max_row_angle_deg,
    )
    if not top["feasible"] or top["q_deg"] is None:
        return {
            "feasible": False,
            "refusal_reason": f"pre_grasp_open infeasible: {top['refusal_reason']}",
            "bottom_solution": bot,
            "top_solution": top,
        }

    q_top = np.asarray(top["q_deg"], dtype=np.float64)
    # 1) Joint-space linear interpolation (includes opening at top from closed 2% -> open_grip_pct)
    q_open_path = [
        (q_top[:5].tolist() + [float(g)])
        for g in np.linspace(2.0, float(open_grip_pct), 5)
    ]
    q_joint_desc = [
        ((1.0 - a) * q_top + a * q_bot).tolist()
        for a in np.linspace(0.0, 1.0, n_descent_steps)
    ]
    joint_full_path = q_open_path[:-1] + q_joint_desc

    # 2) Cartesian constant-orientation final descent (solve aligned IK at every Z slice)
    cart_desc: list[list[float]] = [q_top.tolist()]
    cart_feasible = True
    cart_refusal = None
    q_prev = q_top.copy()
    for a in np.linspace(0.0, 1.0, n_descent_steps)[1:-1]:
        z_pt = (1.0 - float(a)) * pre_xyz + float(a) * grasp_xyz
        sl = solve_fixed_pad_aligned_ik(
            kin,
            z_pt,
            board_frame,
            targeting_mode=targeting_mode,
            target_fixed_gap_mm=target_fixed_gap_mm,
            piece_grasp_radius_upper_mm=grasp_r_u,
            gripper_pct=open_grip_pct,
            pinch_ref_grip_pct=pinch_ref_grip_pct,
            align_edge_to_row=align_edge_to_row,
            fixed_wrist_roll_deg=float(q_prev[4]),
            preferred_pitch_deg=chosen_pitch,
            fallback_pitches_deg=(chosen_pitch,),
            seed_deg=q_prev,
            start_deg=start_deg,
            pad_uncertainty=pad_u,
            route=route,
            max_row_angle_deg=max_row_angle_deg,
        )
        if not sl["feasible"] or sl["q_deg"] is None:
            cart_feasible = False
            cart_refusal = f"Cartesian slice alpha={a:.2f} failed: {sl['refusal_reason']}"
            break
        q_prev = np.asarray(sl["q_deg"], dtype=np.float64)
        cart_desc.append(q_prev.tolist())
    cart_desc.append(q_bot.tolist())
    cart_full_path = (q_open_path[:-1] + cart_desc) if cart_feasible else None

    # 3) Verify moving-pad contact reachability on closure at q_bot!
    # Check that closing from open_grip_pct -> 2.0% moves the moving pad across the piece's
    # grasp body (signed_sep becomes <= -2.0 mm, i.e., definite contact grip before hitting 2%).
    kin._set_pose(q_bot[:5].tolist() + [2.0])
    m, d = kin.model, kin.data
    close_mov = _signed_sep_pad_to_piece_mm(
        m, d, MOVING_PAD_WORKING_GEOMS, p_base, envelope, pad_u
    )
    moving_contact_reachable = bool(float(close_mov["signed_separation_mm"]) <= -2.0)

    return {
        "feasible": True,
        "chosen_pitch_deg": chosen_pitch,
        "bottom_solution": bot,
        "top_solution": top,
        "joint_path_deg": joint_full_path,
        "cartesian_feasible": cart_feasible,
        "cartesian_refusal_reason": cart_refusal,
        "cartesian_path_deg": cart_full_path,
        "moving_contact_reachable_on_close": moving_contact_reachable,
        "moving_closed_2pct_signed_sep_mm": close_mov["signed_separation_mm"],
    }


def select_smallest_supported_fixed_gap(
    kin: RobotKinematics,
    piece_base_xyz_m: Sequence[float],
    envelope: VerifiedPieceEnvelope,
    board_frame: LocalBoardFrame,
    *,
    candidate_gaps_mm: Sequence[float] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0),
    candidate_open_grips_pct: Sequence[float] = (24.0, 26.0, 28.0, 30.0, 34.0),
    uncertainty_bound_mm: float = 2.5,
    board_z_uncertainty_mm: float = 3.5,
    required_piece_clearance_mm: float = 1.0,
    required_board_clearance_mm: float = 2.0,
    required_neighbor_clearance_mm: float = 2.5,
    neighbor_bases_xyz_m: Mapping[str, tuple[Sequence[float], VerifiedPieceEnvelope]] | None = None,
    path_mode: str = "cartesian",
    align_edge_to_row: bool = True,
    pad_uncertainty: PadSurfaceUncertainty | None = None,
    start_deg: Sequence[float] | None = None,
    route: SyncRoute | None = None,
    vision_est_height_mm: float | None = None,
    n_descent_steps: int = 8,
    stop_at_first_feasible_gap: bool = True,
) -> dict[str, Any]:
    """Select the smallest supported inside fixed-pad gap at grasp height via swept verification.

    Checks BOTH pads across opening and the full crown-to-grasp envelope, respects the
    verified height floor (never shrinking for short vision heights), requires moving-pad
    contact reachability on closure, and refuses if no candidate clears all safety gates.
    """
    pad_u = pad_uncertainty or PadSurfaceUncertainty()
    height_check = resolve_piece_envelope_with_vision(
        envelope, vision_est_height_mm=vision_est_height_mm
    )
    h_eff = float(height_check["effective_crown_clearance_height_mm"])

    evaluated: list[dict[str, Any]] = []
    feasible_records: list[dict[str, Any]] = []
    sorted_apertures = sorted(float(o) for o in candidate_open_grips_pct)
    mid_aperture = sorted_apertures[len(sorted_apertures) // 2]

    for gap_mm in sorted(float(g) for g in candidate_gaps_mm):
        # Fixed jaw arm joints q[:5] depend on gap_mm (not on moving-jaw aperture); solve once
        # at mid_aperture and verify every candidate aperture with full exact swept checking!
        built_base = build_descent_paths(
            kin,
            piece_base_xyz_m,
            envelope,
            board_frame,
            targeting_mode="fixed_pad_offset",
            target_fixed_gap_mm=gap_mm,
            open_grip_pct=mid_aperture,
            align_edge_to_row=align_edge_to_row,
            n_descent_steps=n_descent_steps,
            pad_uncertainty=pad_u,
            start_deg=start_deg,
            route=route,
        )
        if not built_base["feasible"]:
            for open_pct in sorted_apertures:
                evaluated.append(
                    {
                        "target_fixed_gap_mm": gap_mm,
                        "open_grip_pct": open_pct,
                        "feasible": False,
                        "reason": built_base["refusal_reason"],
                    }
                )
            continue
        if path_mode == "cartesian" and not built_base["cartesian_feasible"]:
            for open_pct in sorted_apertures:
                evaluated.append(
                    {
                        "target_fixed_gap_mm": gap_mm,
                        "open_grip_pct": open_pct,
                        "feasible": False,
                        "reason": built_base["cartesian_refusal_reason"],
                    }
                )
            continue

        base_arm_path = (
            built_base["cartesian_path_deg"]
            if path_mode == "cartesian"
            else built_base["joint_path_deg"]
        )
        q_top_arm = list(built_base["top_solution"]["q_deg"][:5])
        # Extract descent segment after the 4 opening steps
        n_open = 4
        desc_arm_seg = [list(q[:5]) for q in base_arm_path[n_open:]]

        for open_pct in sorted_apertures:
            q_open_seg = [q_top_arm + [float(g)] for g in np.linspace(2.0, open_pct, 5)]
            q_desc_seg = [qa + [open_pct] for qa in desc_arm_seg]
            use_path = q_open_seg[:-1] + q_desc_seg

            swept = verify_swept_descent_envelope(
                kin,
                use_path,
                piece_base_xyz_m,
                envelope,
                board_frame,
                pad_uncertainty=pad_u,
                neighbor_bases_xyz_m=neighbor_bases_xyz_m,
                uncertainty_bound_mm=uncertainty_bound_mm,
                board_z_uncertainty_mm=board_z_uncertainty_mm,
                required_piece_clearance_mm=required_piece_clearance_mm,
                required_board_clearance_mm=required_board_clearance_mm,
                required_neighbor_clearance_mm=required_neighbor_clearance_mm,
                effective_crown_height_mm=h_eff,
            )

            ok = bool(swept["passed"] and built_base["moving_contact_reachable_on_close"])
            reason = None
            if not built_base["moving_contact_reachable_on_close"]:
                reason = "moving_pad_cannot_reach_contact_band_on_close"
            elif not swept["passed"]:
                reason = "; ".join(swept["blockers"])

            rec = {
                "target_fixed_gap_mm": gap_mm,
                "open_grip_pct": open_pct,
                "path_mode": path_mode,
                "pitch_deg": built_base["chosen_pitch_deg"],
                "wrist_roll_deg": built_base["bottom_solution"]["wrist_roll_deg"],
                "feasible": ok,
                "reason": reason,
                "final_grasp_fixed_gap_mm": swept["final_grasp_fixed_gap_mm"],
                "final_grasp_moving_gap_mm": swept["final_grasp_moving_gap_mm"],
                "min_fixed_continuous_sep_mm": swept["min_fixed_continuous_sep_mm"],
                "min_moving_continuous_sep_mm": swept["min_moving_continuous_sep_mm"],
                "min_board_continuous_sep_mm": swept["min_board_continuous_sep_mm"],
                "min_neighbor_continuous_sep_mm": swept["min_neighbor_continuous_sep_mm"],
                "fixed_edge_vs_row_deg": swept["final_fixed_edge_vs_row_deg"],
                "fixed_xy_span_below_crown_mm": swept["fixed_xy_span_below_crown_mm"],
                "moving_contact_reachable_on_close": built_base["moving_contact_reachable_on_close"],
            }
            evaluated.append(rec)
            if ok:
                feasible_records.append(rec)
        if stop_at_first_feasible_gap and feasible_records:
            break

    if not feasible_records:
        return {
            "selected": None,
            "feasible": False,
            "refusal_reason": "No candidate (gap, open_grip_pct) satisfied full swept clearance and contact reachability under current uncertainty.",
            "height_floor_check": height_check,
            "crown_overhang_above_grasp_mm": round(envelope.crown_overhang_above_grasp_mm(), 2),
            "uncertainty_bound_mm": round(float(uncertainty_bound_mm), 3),
            "repeatability_0_67mm_used_as_margin": False,
            "n_candidates_evaluated": len(evaluated),
            "evaluated": evaluated,
        }

    # Primary: smallest remaining grasp-band fixed gap; secondary: row-parallel edge, low XY sway, smaller aperture
    feasible_records.sort(
        key=lambda r: (
            float(r["final_grasp_fixed_gap_mm"]),
            float(r["fixed_edge_vs_row_deg"]),
            float(r["fixed_xy_span_below_crown_mm"]),
            float(r["open_grip_pct"]),
        )
    )
    best = feasible_records[0]
    return {
        "selected": best,
        "feasible": True,
        "refusal_reason": None,
        "height_floor_check": height_check,
        "crown_overhang_above_grasp_mm": round(envelope.crown_overhang_above_grasp_mm(), 2),
        "uncertainty_bound_mm": round(float(uncertainty_bound_mm), 3),
        "repeatability_0_67mm_used_as_margin": False,
        "n_candidates_evaluated": len(evaluated),
        "n_feasible": len(feasible_records),
        "evaluated": evaluated,
    }


# --- 6. One-Sided Trial-Max Descent Uncertainty Bound -----------------------


# One-sided 95% Student-t critical values t_{0.95, df} for df = 1..30 (exact lookup, no SciPy needed)
_T95_ONE_SIDED: dict[int, float] = {
    1: 6.3138, 2: 2.9200, 3: 2.3534, 4: 2.1318, 5: 2.0150,
    6: 1.9432, 7: 1.8946, 8: 1.8595, 9: 1.8331, 10: 1.8125,
    11: 1.7959, 12: 1.7823, 13: 1.7709, 14: 1.7613, 15: 1.7531,
    16: 1.7459, 17: 1.7396, 18: 1.7341, 19: 1.7291, 20: 1.7247,
    25: 1.7081, 30: 1.6973,
}


def _t_one_sided_95(df: int) -> float:
    if df <= 1:
        return _T95_ONE_SIDED[1]
    if df in _T95_ONE_SIDED:
        return _T95_ONE_SIDED[df]
    if df < 25:
        return _T95_ONE_SIDED[20]
    if df < 30:
        return _T95_ONE_SIDED[25]
    return 1.6449


def compute_descent_uncertainty_bound(
    trials: Sequence[Mapping[str, Any]],
    *,
    unmodeled_geometry_bias_mm: float = 0.0,
    timing_and_interp_budget_mm: float = 0.5,
    min_independent_trials_for_qualification: int = 5,
    unqualified_conservative_floor_mm: float = 5.0,
) -> dict[str, Any]:
    """Compute a conservative one-sided upper bound on trial-max separation loss over a descent.

    Each element of ``trials`` represents ONE independent physical descent trial (NEVER one
    video frame!) containing ``heights_mm`` / ``separation_losses_mm`` where loss is
    ``predicted_sep_mm - observed_sep_mm`` (positive toward collision).

    Taking ``trial_max_loss = max_h(loss(h))`` preserves arbitrary cross-height correlation
    within each descent without assuming independence across heights or frames.
    """
    seen_ids: set[str] = set()
    trial_maxima: list[float] = []
    total_frames = 0

    for i, tr in enumerate(trials):
        tid = str(tr.get("trial_id") or f"trial_{i}")
        if tid in seen_ids:
            raise ValueError(
                f"Duplicate trial_id {tid!r} — frames from the same descent must be aggregated into one trial."
            )
        seen_ids.add(tid)
        losses = tr.get("separation_losses_mm")
        if not losses:
            continue
        vals = [float(x) for x in losses if math.isfinite(float(x))]
        if not vals:
            continue
        total_frames += len(vals)
        trial_maxima.append(max(vals))

    n = len(trial_maxima)
    extra_budget = max(0.0, float(unmodeled_geometry_bias_mm)) + max(
        0.0, float(timing_and_interp_budget_mm)
    )

    if n < min_independent_trials_for_qualification:
        obs_max = max(trial_maxima) if trial_maxima else 0.0
        conservative_bound = max(
            float(unqualified_conservative_floor_mm),
            obs_max + extra_budget + 1.5,
        )
        return {
            "qualified": False,
            "status": "unqualified_sparse_trials",
            "n_independent_trials": n,
            "total_frames_collapsed": total_frames,
            "min_trials_required": int(min_independent_trials_for_qualification),
            "observed_trial_max_mean_mm": None if n == 0 else round(float(np.mean(trial_maxima)), 3),
            "observed_trial_max_sd_mm": None if n < 2 else round(float(np.std(trial_maxima, ddof=1)), 3),
            "observed_trial_max_worst_mm": None if n == 0 else round(obs_max, 3),
            "one_sided_95_upper_prediction_mm": None,
            "recommended_uncertainty_bound_mm": round(conservative_bound, 3),
            "repeatability_0_67mm_used_as_margin": False,
            "note": (
                f"Only {n} independent trial(s) (< {min_independent_trials_for_qualification}); "
                "cannot qualify a tight gap. Retaining conservative unqualified bound."
            ),
        }

    arr = np.asarray(trial_maxima, dtype=np.float64)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1))
    worst_v = float(np.max(arr))
    t_crit = _t_one_sided_95(n - 1)
    # One-sided 95% upper prediction limit for the NEXT independent descent trial:
    # mean + t_{0.95, n-1} * sd * sqrt(1 + 1/n)
    upl_95 = mean_v + t_crit * sd_v * math.sqrt(1.0 + 1.0 / n)
    # Never below the observed worst trial maximum!
    bound = max(upl_95, worst_v) + extra_budget
    return {
        "qualified": True,
        "status": "qualified_from_independent_trials",
        "n_independent_trials": n,
        "total_frames_collapsed": total_frames,
        "min_trials_required": int(min_independent_trials_for_qualification),
        "observed_trial_max_mean_mm": round(mean_v, 3),
        "observed_trial_max_sd_mm": round(sd_v, 3),
        "observed_trial_max_worst_mm": round(worst_v, 3),
        "one_sided_95_upper_prediction_mm": round(upl_95, 3),
        "extra_geometry_and_timing_budget_mm": round(extra_budget, 3),
        "recommended_uncertainty_bound_mm": round(bound, 3),
        "repeatability_0_67mm_used_as_margin": False,
        "note": (
            "One-sided 95% upper prediction bound on trial-max separation loss (max over heights "
            "per independent trial) plus geometry/timing budget; never uses 0.67 mm repeatability."
        ),
    }


# --- 7. Post-Open Pre-Descent Visual Correction Gate ------------------------


def evaluate_post_open_correction(
    *,
    lowest_pad_z_above_board_mm: float,
    envelope: VerifiedPieceEnvelope,
    wrist_delta_xy_mm: Sequence[float] | None,
    independent_delta_xy_mm: Sequence[float] | None,
    wrist_age_ms: float,
    independent_age_ms: float,
    wrist_confidence: float,
    independent_confidence: float,
    max_age_ms: float = 250.0,
    min_confidence: float = 0.65,
    max_view_disagreement_mm: float = 4.0,
    max_single_step_mm: float = 8.0,
    obstacle_ceiling_margin_mm: float = 6.0,
    vision_est_height_mm: float | None = None,
) -> dict[str, Any]:
    """Gate bounded horizontal pre-descent visual correction after opening the jaws.

    Safety invariants:
    - Permitted ONLY when the lowest pad surface (including rubber overhang) is strictly
      above the verified obstacle envelope (``max(verified_height_upper, vision_height) + margin``).
      NO blind lateral correction while straddling the piece!
    - Rejects stale, low-confidence, occluded, or cross-view-inconsistent measurements.
    - Caller MUST re-verify the entire remaining swept descent for BOTH pads after applying.
    """
    h_info = resolve_piece_envelope_with_vision(
        envelope, vision_est_height_mm=vision_est_height_mm
    )
    obstacle_ceiling_mm = float(h_info["effective_crown_clearance_height_mm"]) + float(
        obstacle_ceiling_margin_mm
    )

    if lowest_pad_z_above_board_mm <= obstacle_ceiling_mm:
        return {
            "accepted": False,
            "applied_delta_xy_mm": [0.0, 0.0],
            "rejection_reason": (
                f"below_obstacle_envelope (pad_z={lowest_pad_z_above_board_mm:.1f} <= "
                f"ceiling={obstacle_ceiling_mm:.1f} mm; no lateral trim while straddling piece)"
            ),
            "requires_full_remaining_sweep_recheck": False,
            "obstacle_ceiling_mm": round(obstacle_ceiling_mm, 2),
        }

    if wrist_delta_xy_mm is None or independent_delta_xy_mm is None:
        return {
            "accepted": False,
            "applied_delta_xy_mm": [0.0, 0.0],
            "rejection_reason": "occluded_or_missing_view (requires wrist AND independent side/overhead check)",
            "requires_full_remaining_sweep_recheck": False,
            "obstacle_ceiling_mm": round(obstacle_ceiling_mm, 2),
        }

    if wrist_age_ms > max_age_ms or independent_age_ms > max_age_ms:
        return {
            "accepted": False,
            "applied_delta_xy_mm": [0.0, 0.0],
            "rejection_reason": (
                f"stale_observation (wrist={wrist_age_ms:.0f}ms, indep={independent_age_ms:.0f}ms > {max_age_ms:.0f}ms)"
            ),
            "requires_full_remaining_sweep_recheck": False,
            "obstacle_ceiling_mm": round(obstacle_ceiling_mm, 2),
        }

    if wrist_confidence < min_confidence or independent_confidence < min_confidence:
        return {
            "accepted": False,
            "applied_delta_xy_mm": [0.0, 0.0],
            "rejection_reason": (
                f"low_confidence (wrist={wrist_confidence:.2f}, indep={independent_confidence:.2f} < {min_confidence:.2f})"
            ),
            "requires_full_remaining_sweep_recheck": False,
            "obstacle_ceiling_mm": round(obstacle_ceiling_mm, 2),
        }

    dw = np.asarray(wrist_delta_xy_mm, dtype=np.float64).reshape(2)
    di = np.asarray(independent_delta_xy_mm, dtype=np.float64).reshape(2)
    if not (np.isfinite(dw).all() and np.isfinite(di).all()):
        return {
            "accepted": False,
            "applied_delta_xy_mm": [0.0, 0.0],
            "rejection_reason": "non_finite_delta",
            "requires_full_remaining_sweep_recheck": False,
            "obstacle_ceiling_mm": round(obstacle_ceiling_mm, 2),
        }

    disagree = float(np.linalg.norm(dw - di))
    if disagree > max_view_disagreement_mm:
        return {
            "accepted": False,
            "applied_delta_xy_mm": [0.0, 0.0],
            "rejection_reason": (
                f"inconsistent_views (wrist vs independent differ by {disagree:.2f} mm > {max_view_disagreement_mm:.2f} mm)"
            ),
            "requires_full_remaining_sweep_recheck": False,
            "obstacle_ceiling_mm": round(obstacle_ceiling_mm, 2),
        }

    # Confidence-weighted fusion clamped to max_single_step_mm
    w_tot = float(wrist_confidence + independent_confidence)
    fused = (float(wrist_confidence) * dw + float(independent_confidence) * di) / w_tot
    mag = float(np.linalg.norm(fused))
    clamped = False
    if mag > max_single_step_mm:
        fused = fused * (max_single_step_mm / mag)
        clamped = True

    return {
        "accepted": True,
        "applied_delta_xy_mm": [round(float(fused[0]), 3), round(float(fused[1]), 3)],
        "step_magnitude_mm": round(float(np.linalg.norm(fused)), 3),
        "clamped": clamped,
        "view_disagreement_mm": round(disagree, 3),
        "rejection_reason": None,
        "requires_full_remaining_sweep_recheck": True,
        "obstacle_ceiling_mm": round(obstacle_ceiling_mm, 2),
    }


# --- 8. Camera vs. Model Z Reconciliation & v_board_cut Diagnostic ----------


def reconcile_camera_vs_model_z(
    kin: RobotKinematics,
    cal: BenchCameraCalibration,
    *,
    gyroid_workstation_path: Path | None = None,
    run10_c1_v_bot_px: float | None = 663.0,
) -> dict[str, Any]:
    """Quantitatively decompose the ~22.61 mm Z gap between camera (822.49 mm) and MuJoCo (799.88 mm).

    Also quantifies the rank-dependent bottom-clipping bug caused by the single-XY
    ``v_board_cut`` in ``bench_vision_adapt.py``.
    """
    m, d = kin.model, kin.data
    kin._set_pose([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    table_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
    board_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "board_collision")
    model_table_top_z_mm = float((d.geom_xpos[table_id, 2] + m.geom_size[table_id, 2]) * 1000.0)
    model_board_top_z_mm = float((d.geom_xpos[board_id, 2] + m.geom_size[board_id, 2]) * 1000.0)
    model_board_thickness_mm = model_board_top_z_mm - model_table_top_z_mm
    camera_board_top_z_mm = float(cal.board_top_z_m * 1000.0)

    # Read Gyroid steel-ruler record if present
    base_float_mm: float | None = None
    inherited_board_thick_mm: float | None = None
    board_thick_provenance = "unknown"
    if gyroid_workstation_path is not None and gyroid_workstation_path.exists():
        gdata = json.loads(gyroid_workstation_path.read_text(encoding="utf-8"))
        for item in gdata.get("bundle_discrepancy_audit", {}).get("items", []):
            if item.get("parameter") == "robot_base_z_above_countertop_mm":
                base_float_mm = float(item["delta_bundle_minus_physical"])
        t_obj = gdata.get("chessboard", {}).get("thickness_m", {})
        if t_obj.get("value_m") is not None:
            inherited_board_thick_mm = float(t_obj["value_m"]) * 1000.0
            board_thick_provenance = str(t_obj.get("provenance_status", "unknown"))

    # Quantify _estimate_board_top_z_m XY-mismatch bias on Run 10 C1 pawn
    P833 = cal.projections["innomaker_833"]
    J_ref = projection_jacobian_xyz(P833, [-0.02, 0.67, cal.board_top_z_m])
    c1_xy = square_to_xyz_m("C1", cal=cal, height_above_board_m=0.0)[:2]
    run10_c1_implied_z_mm: float | None = None
    run10_xy_mismatch_bias_mm: float | None = None
    if run10_c1_v_bot_px is not None:
        z_est = 0.820
        for _ in range(10):
            uv = cal.project("innomaker_833", [float(c1_xy[0]), float(c1_xy[1]), z_est])
            Jc = projection_jacobian_xyz(P833, [float(c1_xy[0]), float(c1_xy[1]), z_est])
            z_est += (float(run10_c1_v_bot_px) - float(uv[1])) / float(Jc[1, 2])
        run10_c1_implied_z_mm = round(z_est * 1000.0, 2)
        run10_xy_mismatch_bias_mm = round(camera_board_top_z_mm - run10_c1_implied_z_mm, 2)

    # Check bare fixed jaw vertical overhang of box3 below tip1 center using exact geom orientation
    g_f1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip1")
    g_b3 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_box3")
    # Inspect in body-local frame using exact geom_quat (capsule axis is local Z rotated by geom_quat)
    f1_local_z_mm = float(m.geom_pos[g_f1, 2] * 1000.0)
    b3_mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(b3_mat, m.geom_quat[g_b3])
    b3_R = b3_mat.reshape(3, 3)
    b3_rad_mm = float(m.geom_size[g_b3, 0] * 1000.0)
    b3_hlen_mm = float(m.geom_size[g_b3, 1] * 1000.0)
    b3_dz_local_mm = abs(float(b3_R[2, 2])) * b3_hlen_mm + b3_rad_mm
    b3_lowest_local_z_mm = float(m.geom_pos[g_b3, 2] * 1000.0) - b3_dz_local_mm
    bare_box3_below_tip1_center_mm = round(f1_local_z_mm - b3_lowest_local_z_mm, 2)

    # Per-square v_board_cut clipping audit (reproducing bench_vision_adapt.py line 779)
    v_cut = int(round(float(cal.project("innomaker_833", [-0.03, 0.70, cal.board_top_z_m])[1]))) + 6
    per_square_v_cut: dict[str, Any] = {}
    for sq in ("C1", "D1", "B1", "C2", "D2", "B2", "E3", "C4", "A2", "F2", "H1", "G2"):
        xyz_b = square_to_xyz_m(sq, cal=cal, height_above_board_m=0.0)
        xyz_t = square_to_xyz_m(sq, cal=cal, height_above_board_m=0.035)
        uv_b = cal.project("innomaker_833", xyz_b)
        uv_t = cal.project("innomaker_833", xyz_t)
        px_per_mm_z = float((uv_b[1] - uv_t[1]) / 35.0)
        clipped_px = max(0.0, float(uv_b[1] - v_cut))
        per_square_v_cut[sq] = {
            "uv_bot_px": [round(float(uv_b[0]), 1), round(float(uv_b[1]), 1)],
            "uv_top35_px": [round(float(uv_t[0]), 1), round(float(uv_t[1]), 1)],
            "v_board_cut_px": v_cut,
            "bottom_clipped_px": round(clipped_px, 1),
            "bottom_clipped_mm_equiv": round(clipped_px / max(px_per_mm_z, 0.1), 2),
        }

    predicted_robot_rel_board_z_mm = None
    if base_float_mm is not None and inherited_board_thick_mm is not None:
        predicted_robot_rel_board_z_mm = round(
            model_board_top_z_mm + base_float_mm + (inherited_board_thick_mm - model_board_thickness_mm),
            2,
        )

    return {
        "schema": f"{SCHEMA}.z_reconciliation",
        "model_table_top_z_mm": round(model_table_top_z_mm, 3),
        "model_board_top_z_mm": round(model_board_top_z_mm, 3),
        "model_board_thickness_mm": round(model_board_thickness_mm, 3),
        "camera_board_top_z_mm": round(camera_board_top_z_mm, 3),
        "total_camera_minus_model_z_mm": round(camera_board_top_z_mm - model_board_top_z_mm, 3),
        "components": {
            "mujoco_left_base_float_above_countertop_mm": {
                "value_mm": base_float_mm,
                "provenance": "measured_gyroid_physical_workstation_3d_v1" if base_float_mm is not None else "unknown",
                "sign_explanation": "Physical robot base is flush on countertop while MuJoCo left_base floats +12.72 mm; FK-calibrated camera frame therefore sees physical countertop +12.72 mm higher.",
            },
            "board_thickness_excess_over_mujoco_16mm": {
                "value_mm": None if inherited_board_thick_mm is None else round(inherited_board_thick_mm - model_board_thickness_mm, 3),
                "inherited_physical_thickness_mm": inherited_board_thick_mm,
                "provenance": board_thick_provenance,
                "unresolved_blocker": board_thick_provenance != "measured",
            },
            "predicted_robot_relative_board_z_mm": predicted_robot_rel_board_z_mm,
            "estimate_board_top_z_xy_mismatch_bias_mm": {
                "run10_c1_implied_board_z_mm": run10_c1_implied_z_mm,
                "bias_mm": run10_xy_mismatch_bias_mm,
                "p833_dv_dy_px_per_mm": round(float(J_ref[1, 1] / 1000.0), 4),
                "p833_dv_dz_px_per_mm": round(float(J_ref[1, 2] / 1000.0), 4),
                "explanation": "_estimate_board_top_z_m solved C1 pawn v_bot at hardcoded XY (-20, 670 mm) instead of C1 (-34.9, 695.7 mm), shifting Z upward by +3.26 mm.",
            },
            "pink_rubber_tip_vertical_overhang_mm": {
                "bare_box3_below_tip1_center_mm": bare_box3_below_tip1_center_mm,
                "rubber_sleeve_extra_overhang_mm": None,
                "provenance": "unmeasured_pending_caliper",
                "explanation": "calibrate_cameras matches bottom-most pink rubber pixel (tip_v=ys.max()) to bare tip1 sphere center, shifting camera Z upward by unmeasured physical sleeve overhang.",
            },
        },
        "absolute_z_clearance_certified": False,
        "v_board_cut_rank_clipping_audit": per_square_v_cut,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
