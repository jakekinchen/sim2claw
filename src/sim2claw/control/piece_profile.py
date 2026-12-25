"""Piece-aware transfer geometry, grasp parameterization, clearance, and fail-closed guards.

Provides a single calibrated representation (:class:`PieceTransferSpec`) shared by
``chess_transfer``, ``wrist_observer``, ``board_observer``, and ``server`` so non-pawn
pieces (rook, asymmetric knight, bishop, queen, king) never run unmodified pawn-only
heights, pinch targets, wrist-aperture windows, or release profiles.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .board_calibration import BOARD_FILES, BOARD_RANKS, VALID_SQUARES, BoardCalibration

PIECE_TRANSFER_SPEC_SCHEMA = "sim2claw.piece_transfer_spec.v1"

SUPPORTED_PIECE_FAMILIES: tuple[str, ...] = (
    "pawn",
    "rook",
    "knight",
    "bishop",
    "queen",
    "king",
)
VALID_ATTEMPT_KINDS: frozenset[str] = frozenset({"first_attempt", "adapted_attempt"})

# Calibrated SO-101 physical gripper clear-gap model verified via MuJoCo FK + neutral-pad bench:
#   cmd=0.0%   -> tip_center_dist=13.93 mm (touching)
#   cmd=7.58%  -> tip_center_dist=27.41 mm -> clear_gap ~= 13.48 mm (~1.778 mm / cmd_pct)
#   cmd=24.0%  -> tip_center_dist=56.20 mm -> clear_gap ~= 42.27 mm (~1.761 mm / cmd_pct)
SO101_CLEAR_GAP_MM_PER_CMD_PCT = 1.76
SO101_JAW_FINGER_THICKNESS_MM = 8.5
SO101_JAW_FINGER_WIDTH_PERP_MM = 11.0
SO101_JAW_APPROACH_MARGIN_MM = 7.5
SO101_MIN_SAFETY_CLEARANCE_MM = 2.5
SO101_MAX_OPEN_CMD_PCT = 38.0
SO101_MIN_OPEN_CMD_PCT = 24.0

# Canonical bench-grounded piece geometry defaults (mm), matching Gyroid piece_asset_pipeline
# and physical mixed-piece-demo-1223 / h3_h2_read_only_audit measurements.
_CANONICAL_DEFAULTS_MM: dict[str, dict[str, Any]] = {
    "pawn": {
        "height_mm": 34.0,
        "base_diameter_mm": 18.2,
        "crown_diameter_mm": 14.5,
        "grasp_z_mm": 18.5,
        "expected_grip_width_mm": 13.0,
        "grip_width_min_mm": 11.0,
        "grip_width_max_mm": 15.0,
        "asymmetric": False,
        "cheek_width_mm": None,
        "profile_width_mm": None,
    },
    "rook": {
        "height_mm": 48.0,
        "base_diameter_mm": 20.6,
        "crown_diameter_mm": 22.0,
        "grasp_z_mm": 24.0,
        "expected_grip_width_mm": 20.0,
        "grip_width_min_mm": 15.5,
        "grip_width_max_mm": 26.0,
        "asymmetric": False,
        "cheek_width_mm": None,
        "profile_width_mm": None,
    },
    "knight": {
        "height_mm": 46.0,
        "base_diameter_mm": 20.8,
        "crown_diameter_mm": 20.8,
        "grasp_z_mm": 23.5,
        "expected_grip_width_mm": 16.5,
        "grip_width_min_mm": 12.0,
        "grip_width_max_mm": 21.5,
        "asymmetric": True,
        "cheek_width_mm": 12.8,
        "profile_width_mm": 20.4,
    },
    "bishop": {
        "height_mm": 54.0,
        "base_diameter_mm": 19.6,
        "crown_diameter_mm": 17.5,
        "grasp_z_mm": 26.0,
        "expected_grip_width_mm": 15.0,
        "grip_width_min_mm": 12.5,
        "grip_width_max_mm": 18.5,
        "asymmetric": False,
        "cheek_width_mm": None,
        "profile_width_mm": None,
    },
    "queen": {
        "height_mm": 60.0,
        "base_diameter_mm": 22.0,
        "crown_diameter_mm": 21.0,
        "grasp_z_mm": 28.0,
        "expected_grip_width_mm": 17.5,
        "grip_width_min_mm": 14.0,
        "grip_width_max_mm": 22.0,
        "asymmetric": False,
        "cheek_width_mm": None,
        "profile_width_mm": None,
    },
    "king": {
        "height_mm": 66.0,
        "base_diameter_mm": 23.5,
        "crown_diameter_mm": 22.5,
        "grasp_z_mm": 30.0,
        "expected_grip_width_mm": 18.5,
        "grip_width_min_mm": 15.0,
        "grip_width_max_mm": 23.0,
        "asymmetric": False,
        "cheek_width_mm": None,
        "profile_width_mm": None,
    },
}


class PawnOnlyProfileMismatchError(ValueError):
    """Fail-closed typed error when a pawn-only profile or primitive is requested on a non-pawn."""

    def __init__(self, message: str, *, code: str = "pawn_only_profile_mismatch") -> None:
        self.code = str(code)
        super().__init__(message)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def normalize_piece_family(piece_family: str | None) -> str:
    fam = "pawn" if piece_family is None else str(piece_family).strip().lower()
    if fam not in SUPPORTED_PIECE_FAMILIES:
        raise ValueError(
            f"Unsupported piece_family {piece_family!r}; expected one of {SUPPORTED_PIECE_FAMILIES}"
        )
    return fam


def normalize_attempt_kind(attempt_kind: str | None, adaptation_step: int = 0) -> tuple[str, int]:
    if isinstance(adaptation_step, bool) or not isinstance(adaptation_step, int) or adaptation_step < 0:
        raise ValueError(f"adaptation_step must be a non-negative int, got {adaptation_step!r}")
    kind = "first_attempt" if attempt_kind is None else str(attempt_kind).strip().lower()
    if kind not in VALID_ATTEMPT_KINDS:
        raise ValueError(f"attempt_kind must be one of {sorted(VALID_ATTEMPT_KINDS)}, got {attempt_kind!r}")
    if kind == "first_attempt" and adaptation_step != 0:
        raise ValueError("attempt_kind='first_attempt' requires adaptation_step == 0")
    if kind == "adapted_attempt" and adaptation_step < 1:
        raise ValueError("attempt_kind='adapted_attempt' requires adaptation_step >= 1")
    return kind, int(adaptation_step)


def is_pawn_only_release_profile(release_profile: str | None) -> bool:
    if release_profile is None:
        return False
    cleaned = str(release_profile).strip().lower()
    return bool(cleaned) and ("pawn" in cleaned or cleaned == "pawn-first-rank-1218-v2")


def cmd_pct_to_clear_gap_mm(cmd_pct: float) -> float:
    return max(0.0, float(cmd_pct) * SO101_CLEAR_GAP_MM_PER_CMD_PCT)


def clear_gap_mm_to_cmd_pct(gap_mm: float) -> float:
    return max(0.0, min(100.0, float(gap_mm) / SO101_CLEAR_GAP_MM_PER_CMD_PCT))


def fold_azimuth_deg(angle_deg: float) -> float:
    """Fold board-frame jaw hinge azimuth into (-180, 180]."""
    val = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    return 180.0 if math.isclose(val, -180.0, abs_tol=1e-9) else val


def asymmetric_width_bounds_mm(
    cheek_width_mm: float,
    profile_width_mm: float,
    *,
    jaw_azimuth_deg: float,
    piece_yaw_deg: float | None,
    yaw_uncertainty_deg: float = 12.0,
) -> tuple[float, float, float]:
    """Compute ``(min_mm, nominal_mm, max_mm)`` effective piece width along the jaw closing axis.

    In board frame, when jaw hinge azimuth is ``jaw_azimuth_deg`` (0 deg = hinge along +file),
    the opposing jaws open and close along ``jaw_open_axis_deg = jaw_azimuth_deg + 90 deg``.
    ``piece_yaw_deg`` is the direction of the piece's longer snout-to-mane axis in board frame
    (0 deg = along +file, 90 deg = along +rank).
    """
    cheek = max(5.0, float(cheek_width_mm))
    prof = max(cheek, float(profile_width_mm))
    if piece_yaw_deg is None:
        nom = round(0.5 * (cheek + prof), 3)
        return round(max(5.0, cheek - 0.8), 3), nom, round(prof + 1.1, 3)

    jaw_open_deg = float(jaw_azimuth_deg) + 90.0
    sigma = max(0.0, float(yaw_uncertainty_deg))
    samples_deg = (-sigma, -0.5 * sigma, 0.0, 0.5 * sigma, sigma)
    widths: list[float] = []
    nom_w = cheek
    for delta in samples_deg:
        ang = math.radians(jaw_open_deg - (float(piece_yaw_deg) + delta))
        w = math.sqrt((prof * math.cos(ang)) ** 2 + (cheek * math.sin(ang)) ** 2)
        widths.append(w)
        if delta == 0.0:
            nom_w = w
    w_lo = max(5.0, min(widths) - 1.0)
    w_hi = max(widths) + 1.5
    return round(w_lo, 3), round(nom_w, 3), round(w_hi, 3)


@dataclass(frozen=True)
class PieceTransferSpec:
    """Validated piece-aware transfer specification consumed by sim2claw control."""

    piece_family: str
    profile_id: str
    piece_height_mm: float
    base_diameter_mm: float
    crown_diameter_mm: float
    expected_grip_width_mm: float
    grip_width_min_mm: float
    grip_width_max_mm: float
    grasp_z_mm: float
    place_z_mm: float
    approach_z_mm: float
    pre_grasp_z_mm: float
    lift_carry_z_mm: float
    retreat_clear_z_mm: float
    retreat_z_mm: float
    min_pinch_height_mm: float
    min_lift_tip_z_mm: float
    min_retreat_tip_z_mm: float
    jaw_azimuth_deg: float = 0.0
    place_jaw_azimuth_deg: float | None = None
    jaw_yaw_tol_deg: float = 1.5
    max_pitch_tilt_deg: float = 2.5
    open_cmd_pct: float = 24.0
    release_open_cmd_pct: float = 24.0
    grip_goal_pct: float = 6.0
    held_aperture_min_pct: float = 6.5
    held_aperture_max_pct: float = 8.2
    min_retained_gap_margin_pct: float = 0.5
    wrist_gap_px_min: float = 80.0
    wrist_gap_px_max: float = 135.0
    wrist_rim_diam_px_min: float = 80.0
    wrist_rim_diam_px_max: float = 205.0
    max_slip_gap_delta_px: float = 10.0
    max_slip_aperture_drop_pct: float = 1.2
    asymmetric: bool = False
    piece_yaw_deg: float | None = None
    yaw_uncertainty_deg: float = 0.0
    cheek_width_mm: float | None = None
    profile_width_mm: float | None = None
    auto_select_jaw_azimuth: bool = False
    attempt_kind: str = "first_attempt"
    adaptation_step: int = 0
    adaptation_reason: str | None = None
    measured_source_offset_mm: tuple[float, float] | None = None
    measured_source_uncertainty_mm: float | None = None
    neighbor_heights_mm: tuple[tuple[str, float], ...] = ()
    neighbor_radii_mm: tuple[tuple[str, float], ...] = ()
    schema: str = PIECE_TRANSFER_SPEC_SCHEMA

    def neighbor_height_map(self) -> dict[str, float]:
        return {sq: float(h) for sq, h in self.neighbor_heights_mm}

    def neighbor_radius_map(self) -> dict[str, float]:
        return {sq: float(r) for sq, r in self.neighbor_radii_mm}

    @property
    def base_radius_mm(self) -> float:
        return 0.5 * float(self.base_diameter_mm)

    @property
    def is_non_pawn(self) -> bool:
        return self.piece_family != "pawn"

    @property
    def effective_place_jaw_azimuth_deg(self) -> float:
        return float(self.jaw_azimuth_deg if self.place_jaw_azimuth_deg is None else self.place_jaw_azimuth_deg)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["neighbor_heights_mm"] = self.neighbor_height_map()
        raw["neighbor_radii_mm"] = self.neighbor_radius_map()
        if self.measured_source_offset_mm is not None:
            raw["measured_source_offset_mm"] = [
                round(float(self.measured_source_offset_mm[0]), 3),
                round(float(self.measured_source_offset_mm[1]), 3),
            ]
        return raw


def build_piece_transfer_spec(
    piece_family: str = "pawn",
    *,
    profile_id: str | None = None,
    piece_height_mm: float | None = None,
    base_diameter_mm: float | None = None,
    crown_diameter_mm: float | None = None,
    expected_grip_width_mm: float | None = None,
    grip_width_min_mm: float | None = None,
    grip_width_max_mm: float | None = None,
    grasp_z_mm: float | None = None,
    place_z_mm: float | None = None,
    approach_z_mm: float | None = None,
    pre_grasp_z_mm: float | None = None,
    lift_carry_z_mm: float | None = None,
    retreat_clear_z_mm: float | None = None,
    retreat_z_mm: float | None = None,
    jaw_azimuth_deg: float = 0.0,
    place_jaw_azimuth_deg: float | None = None,
    jaw_yaw_tol_deg: float | None = None,
    max_pitch_tilt_deg: float | None = None,
    open_cmd_pct: float | None = None,
    release_open_cmd_pct: float | None = None,
    grip_goal_pct: float | None = None,
    held_aperture_min_pct: float | None = None,
    held_aperture_max_pct: float | None = None,
    piece_yaw_deg: float | None = None,
    yaw_uncertainty_deg: float | None = None,
    cheek_width_mm: float | None = None,
    profile_width_mm: float | None = None,
    auto_select_jaw_azimuth: bool = False,
    attempt_kind: str = "first_attempt",
    adaptation_step: int = 0,
    adaptation_reason: str | None = None,
    measured_source_offset_mm: Sequence[float] | None = None,
    measured_source_uncertainty_mm: float | None = None,
    neighbor_heights_mm: Mapping[str, float] | None = None,
    neighbor_radii_mm: Mapping[str, float] | None = None,
) -> PieceTransferSpec:
    """Construct a calibrated, physically validated :class:`PieceTransferSpec`."""
    fam = normalize_piece_family(piece_family)
    kind, step = normalize_attempt_kind(attempt_kind, adaptation_step)
    defaults = _CANONICAL_DEFAULTS_MM[fam]

    h_mm = _finite_float(defaults["height_mm"] if piece_height_mm is None else piece_height_mm, "piece_height_mm")
    base_d = _finite_float(
        defaults["base_diameter_mm"] if base_diameter_mm is None else base_diameter_mm,
        "base_diameter_mm",
    )
    crown_d = _finite_float(
        defaults["crown_diameter_mm"] if crown_diameter_mm is None else crown_diameter_mm,
        "crown_diameter_mm",
    )
    az_deg = fold_azimuth_deg(_finite_float(jaw_azimuth_deg, "jaw_azimuth_deg"))
    place_az_deg = (
        None
        if place_jaw_azimuth_deg is None
        else fold_azimuth_deg(_finite_float(place_jaw_azimuth_deg, "place_jaw_azimuth_deg"))
    )
    asym = bool(defaults["asymmetric"] or (cheek_width_mm is not None and profile_width_mm is not None))
    c_w = defaults["cheek_width_mm"] if cheek_width_mm is None else _finite_float(cheek_width_mm, "cheek_width_mm")
    p_w = (
        defaults["profile_width_mm"]
        if profile_width_mm is None
        else _finite_float(profile_width_mm, "profile_width_mm")
    )
    p_yaw = None if piece_yaw_deg is None else fold_azimuth_deg(_finite_float(piece_yaw_deg, "piece_yaw_deg"))
    y_unc = (
        (12.0 if (asym and p_yaw is not None) else 0.0)
        if yaw_uncertainty_deg is None
        else max(0.0, _finite_float(yaw_uncertainty_deg, "yaw_uncertainty_deg"))
    )

    if asym and c_w is not None and p_w is not None and expected_grip_width_mm is None:
        w_min_auto, w_nom_auto, w_max_auto = asymmetric_width_bounds_mm(
            c_w,
            p_w,
            jaw_azimuth_deg=az_deg,
            piece_yaw_deg=p_yaw,
            yaw_uncertainty_deg=y_unc,
        )
    else:
        w_nom_auto = float(defaults["expected_grip_width_mm"])
        w_min_auto = float(defaults["grip_width_min_mm"])
        w_max_auto = float(defaults["grip_width_max_mm"])

    w_nom = _finite_float(w_nom_auto if expected_grip_width_mm is None else expected_grip_width_mm, "expected_grip_width_mm")
    w_min = _finite_float(
        (min(w_min_auto, w_nom - 2.0) if expected_grip_width_mm is not None else w_min_auto)
        if grip_width_min_mm is None
        else grip_width_min_mm,
        "grip_width_min_mm",
    )
    w_max = _finite_float(
        (max(w_max_auto, w_nom + 2.5) if expected_grip_width_mm is not None else w_max_auto)
        if grip_width_max_mm is None
        else grip_width_max_mm,
        "grip_width_max_mm",
    )
    if not (5.0 <= w_min <= w_nom <= w_max <= 38.0):
        raise ValueError(
            f"Invalid grip width interval [{w_min}, {w_nom}, {w_max}] mm; expected 5 <= min <= nom <= max <= 38"
        )

    gz_mm = _finite_float(defaults["grasp_z_mm"] if grasp_z_mm is None else grasp_z_mm, "grasp_z_mm")
    pz_mm = _finite_float((gz_mm + 0.5) if place_z_mm is None else place_z_mm, "place_z_mm")

    nb_h_pairs: list[tuple[str, float]] = []
    max_nb_h = 34.0
    if neighbor_heights_mm:
        for raw_sq, raw_h in sorted(neighbor_heights_mm.items()):
            sq = str(raw_sq).strip().upper()
            if sq in VALID_SQUARES:
                hv = _finite_float(raw_h, f"neighbor_heights_mm[{sq}]")
                nb_h_pairs.append((sq, hv))
                max_nb_h = max(max_nb_h, hv)
    nb_r_pairs: list[tuple[str, float]] = []
    if neighbor_radii_mm:
        for raw_sq, raw_r in sorted(neighbor_radii_mm.items()):
            sq = str(raw_sq).strip().upper()
            if sq in VALID_SQUARES:
                nb_r_pairs.append((sq, _finite_float(raw_r, f"neighbor_radii_mm[{sq}]")))

    crown_env_mm = max(h_mm, max_nb_h if fam != "pawn" else h_mm)
    if fam == "pawn":
        app_z = 46.0 if approach_z_mm is None else _finite_float(approach_z_mm, "approach_z_mm")
        pre_z = 85.0 if pre_grasp_z_mm is None else _finite_float(pre_grasp_z_mm, "pre_grasp_z_mm")
        lift_z = 105.0 if lift_carry_z_mm is None else _finite_float(lift_carry_z_mm, "lift_carry_z_mm")
        ret_clr_z = 48.0 if retreat_clear_z_mm is None else _finite_float(retreat_clear_z_mm, "retreat_clear_z_mm")
        ret_z = 90.0 if retreat_z_mm is None else _finite_float(retreat_z_mm, "retreat_z_mm")
        min_pinch_z = 17.0
        min_lift_tip = 2.0 * h_mm
        min_ret_tip = h_mm
        pitch_lim = 2.5 if max_pitch_tilt_deg is None else _finite_float(max_pitch_tilt_deg, "max_pitch_tilt_deg")
        open_pct_default = 24.0
        rel_open_default = 24.0
        goal_pct_default = 6.0
        ap_min_default = 6.5
        ap_max_default = 9.5
        gap_px_min, gap_px_max = 80.0, 155.0
        rim_px_min, rim_px_max = 80.0, 205.0
        slip_gap_px = 10.0
    else:
        app_z = (
            max(68.0, round(h_mm + 20.0, 1))
            if approach_z_mm is None
            else _finite_float(approach_z_mm, "approach_z_mm")
        )
        pre_z = (
            max(95.0, round(crown_env_mm + 46.0, 1))
            if pre_grasp_z_mm is None
            else _finite_float(pre_grasp_z_mm, "pre_grasp_z_mm")
        )
        lift_z = (
            min(125.0, max(116.0, round(h_mm + crown_env_mm + 20.0, 1)))
            if lift_carry_z_mm is None
            else _finite_float(lift_carry_z_mm, "lift_carry_z_mm")
        )
        ret_clr_z = (
            max(70.0, round(h_mm + 22.0, 1))
            if retreat_clear_z_mm is None
            else _finite_float(retreat_clear_z_mm, "retreat_clear_z_mm")
        )
        ret_z = (
            max(105.0, round(crown_env_mm + 52.0, 1))
            if retreat_z_mm is None
            else _finite_float(retreat_z_mm, "retreat_z_mm")
        )
        min_pinch_z = max(14.5, round(gz_mm - 3.0, 2))
        # Held piece bottom clears standing neighbors (and at least ~1.95x piece height)
        min_lift_tip = round(min(lift_z - 10.0, max(h_mm + max_nb_h, 1.95 * h_mm)), 1)
        min_ret_tip = round(h_mm + 6.0, 1)
        # Outer squares (G2/H2/H3/H4) have kinematic pitch 3..32 deg even at 0.1 mm IK error
        pitch_lim = 34.0 if max_pitch_tilt_deg is None else _finite_float(max_pitch_tilt_deg, "max_pitch_tilt_deg")

        clearance_need_mm = max(w_max, crown_d) + 2.0 * SO101_JAW_APPROACH_MARGIN_MM
        open_pct_default = round(
            max(28.0, min(SO101_MAX_OPEN_CMD_PCT, clear_gap_mm_to_cmd_pct(clearance_need_mm) + 4.5)),
            2,
        )
        rel_open_default = round(min(42.0, max(open_pct_default + 3.0, 32.0)), 2)
        # Bench knights only held with a 6.4 goal. Every lower goal (2.5 to 5.65) closed on air.
        goal_floor = 6.4
        goal_pct_default = round(
            max(goal_floor, min(24.0, clear_gap_mm_to_cmd_pct(max(9.0 if fam == "knight" else 10.5, w_min - 2.5)))),
            2,
        )
        ap_min_default = round(
            max(
                (goal_pct_default if grip_goal_pct is None else _finite_float(grip_goal_pct, "grip_goal_pct")) + 0.65,
                clear_gap_mm_to_cmd_pct(max(10.0 if fam == "knight" else 11.0, w_min - 1.8)),
            ),
            2,
        )
        ap_max_default = round(min(42.0, max(ap_min_default + 3.0, clear_gap_mm_to_cmd_pct(w_max + 3.5))), 2)
        gap_px_min = round(max(68.0, w_min * 5.8), 1)
        gap_px_max = round(min(265.0, w_max * 9.8 + 18.0), 1)
        rim_px_min = round(max(78.0, base_d * 4.2), 1)
        rim_px_max = round(min(265.0, base_d * 11.4), 1)
        slip_gap_px = 12.0

    o_pct = open_pct_default if open_cmd_pct is None else _finite_float(open_cmd_pct, "open_cmd_pct")
    ro_pct = rel_open_default if release_open_cmd_pct is None else _finite_float(release_open_cmd_pct, "release_open_cmd_pct")
    g_pct = goal_pct_default if grip_goal_pct is None else _finite_float(grip_goal_pct, "grip_goal_pct")
    ap_min = ap_min_default if held_aperture_min_pct is None else _finite_float(held_aperture_min_pct, "held_aperture_min_pct")
    ap_max = ap_max_default if held_aperture_max_pct is None else _finite_float(held_aperture_max_pct, "held_aperture_max_pct")

    src_off: tuple[float, float] | None = None
    if measured_source_offset_mm is not None:
        if len(measured_source_offset_mm) != 2:
            raise ValueError("measured_source_offset_mm must be a 2-element sequence [df_mm, dr_mm]")
        src_off = (
            _finite_float(measured_source_offset_mm[0], "measured_source_offset_mm[0]"),
            _finite_float(measured_source_offset_mm[1], "measured_source_offset_mm[1]"),
        )
    src_unc = (
        None
        if measured_source_uncertainty_mm is None
        else _finite_float(measured_source_uncertainty_mm, "measured_source_uncertainty_mm")
    )

    spec = PieceTransferSpec(
        piece_family=fam,
        profile_id=str(profile_id or f"piece-aware-{fam}-v1"),
        piece_height_mm=round(h_mm, 2),
        base_diameter_mm=round(base_d, 2),
        crown_diameter_mm=round(crown_d, 2),
        expected_grip_width_mm=round(w_nom, 2),
        grip_width_min_mm=round(w_min, 2),
        grip_width_max_mm=round(w_max, 2),
        grasp_z_mm=round(gz_mm, 2),
        place_z_mm=round(pz_mm, 2),
        approach_z_mm=round(app_z, 2),
        pre_grasp_z_mm=round(pre_z, 2),
        lift_carry_z_mm=round(lift_z, 2),
        retreat_clear_z_mm=round(ret_clr_z, 2),
        retreat_z_mm=round(ret_z, 2),
        min_pinch_height_mm=round(min_pinch_z, 2),
        min_lift_tip_z_mm=round(min_lift_tip, 2),
        min_retreat_tip_z_mm=round(min_ret_tip, 2),
        jaw_azimuth_deg=round(az_deg, 2),
        place_jaw_azimuth_deg=None if place_az_deg is None else round(place_az_deg, 2),
        jaw_yaw_tol_deg=(
            (1.0 if fam == "pawn" else 4.5)
            if jaw_yaw_tol_deg is None
            else _finite_float(jaw_yaw_tol_deg, "jaw_yaw_tol_deg")
        ),
        max_pitch_tilt_deg=round(pitch_lim, 2),
        open_cmd_pct=round(o_pct, 2),
        release_open_cmd_pct=round(ro_pct, 2),
        grip_goal_pct=round(g_pct, 2),
        held_aperture_min_pct=round(ap_min, 2),
        held_aperture_max_pct=round(ap_max, 2),
        min_retained_gap_margin_pct=0.5 if fam == "pawn" else 0.65,
        wrist_gap_px_min=gap_px_min,
        wrist_gap_px_max=gap_px_max,
        wrist_rim_diam_px_min=rim_px_min,
        wrist_rim_diam_px_max=rim_px_max,
        max_slip_gap_delta_px=slip_gap_px,
        max_slip_aperture_drop_pct=1.2,
        asymmetric=asym,
        piece_yaw_deg=None if p_yaw is None else round(p_yaw, 2),
        yaw_uncertainty_deg=round(y_unc, 2),
        cheek_width_mm=None if c_w is None else round(float(c_w), 2),
        profile_width_mm=None if p_w is None else round(float(p_w), 2),
        auto_select_jaw_azimuth=bool(auto_select_jaw_azimuth),
        attempt_kind=kind,
        adaptation_step=step,
        adaptation_reason=None if adaptation_reason is None else str(adaptation_reason),
        measured_source_offset_mm=src_off,
        measured_source_uncertainty_mm=src_unc,
        neighbor_heights_mm=tuple(nb_h_pairs),
        neighbor_radii_mm=tuple(nb_r_pairs),
    )
    validate_piece_transfer_spec(spec, release_profile=None)
    return spec


def piece_spec_from_mapping(
    raw: Mapping[str, Any],
    *,
    piece_family: str | None = None,
    attempt_kind: str | None = None,
    adaptation_step: int | None = None,
) -> PieceTransferSpec:
    """Parse and validate a wire JSON dict into a :class:`PieceTransferSpec`."""
    if not isinstance(raw, Mapping):
        raise ValueError("piece_spec must be a JSON object")
    fam = normalize_piece_family(raw.get("piece_family") if piece_family is None else piece_family)
    if piece_family is not None and raw.get("piece_family") is not None:
        raw_fam = normalize_piece_family(str(raw["piece_family"]))
        if raw_fam != fam:
            raise ValueError(f"piece_family {fam!r} conflicts with piece_spec.piece_family {raw_fam!r}")

    eff_kind = raw.get("attempt_kind", "first_attempt") if attempt_kind is None else attempt_kind
    eff_step = int(raw.get("adaptation_step", 0)) if adaptation_step is None else int(adaptation_step)

    raw_az = raw.get("jaw_azimuth_deg")
    if raw_az is None and raw.get("pick_opening_az_deg") is not None:
        raw_az = fold_azimuth_deg(_finite_float(raw["pick_opening_az_deg"], "pick_opening_az_deg") - 90.0)
    raw_place_az = raw.get("place_jaw_azimuth_deg")
    if raw_place_az is None and raw.get("place_opening_az_deg") is not None:
        raw_place_az = fold_azimuth_deg(_finite_float(raw["place_opening_az_deg"], "place_opening_az_deg") - 90.0)

    return build_piece_transfer_spec(
        fam,
        profile_id=raw.get("profile_id"),
        piece_height_mm=raw.get("piece_height_mm"),
        base_diameter_mm=raw.get("base_diameter_mm"),
        crown_diameter_mm=raw.get("crown_diameter_mm"),
        expected_grip_width_mm=raw.get("expected_grip_width_mm"),
        grip_width_min_mm=raw.get("grip_width_min_mm"),
        grip_width_max_mm=raw.get("grip_width_max_mm"),
        grasp_z_mm=raw.get("grasp_z_mm"),
        place_z_mm=raw.get("place_z_mm"),
        approach_z_mm=raw.get("approach_z_mm"),
        pre_grasp_z_mm=raw.get("pre_grasp_z_mm"),
        lift_carry_z_mm=raw.get("lift_carry_z_mm"),
        retreat_clear_z_mm=raw.get("retreat_clear_z_mm"),
        retreat_z_mm=raw.get("retreat_z_mm"),
        jaw_azimuth_deg=0.0 if raw_az is None else raw_az,
        place_jaw_azimuth_deg=raw_place_az,
        jaw_yaw_tol_deg=raw.get("jaw_yaw_tol_deg"),
        max_pitch_tilt_deg=raw.get("max_pitch_tilt_deg"),
        open_cmd_pct=raw.get("open_cmd_pct"),
        release_open_cmd_pct=raw.get("release_open_cmd_pct"),
        grip_goal_pct=raw.get("grip_goal_pct"),
        held_aperture_min_pct=raw.get("held_aperture_min_pct"),
        held_aperture_max_pct=raw.get("held_aperture_max_pct"),
        piece_yaw_deg=raw.get("piece_yaw_deg"),
        yaw_uncertainty_deg=raw.get("yaw_uncertainty_deg"),
        cheek_width_mm=raw.get("cheek_width_mm"),
        profile_width_mm=raw.get("profile_width_mm"),
        auto_select_jaw_azimuth=bool(raw.get("auto_select_jaw_azimuth", False)),
        attempt_kind=str(eff_kind),
        adaptation_step=eff_step,
        adaptation_reason=raw.get("adaptation_reason"),
        measured_source_offset_mm=raw.get("measured_source_offset_mm"),
        measured_source_uncertainty_mm=raw.get("measured_source_uncertainty_mm"),
        neighbor_heights_mm=raw.get("neighbor_heights_mm"),
        neighbor_radii_mm=raw.get("neighbor_radii_mm"),
    )


def validate_piece_transfer_spec(
    spec: PieceTransferSpec,
    *,
    release_profile: str | None = None,
) -> None:
    """Enforce fail-closed physical and anti-pawn-primitive safety invariants."""
    fam = normalize_piece_family(spec.piece_family)
    normalize_attempt_kind(spec.attempt_kind, spec.adaptation_step)

    if fam != "pawn":
        if is_pawn_only_release_profile(release_profile):
            raise PawnOnlyProfileMismatchError(
                f"Pawn-only release profile {release_profile!r} is forbidden for non-pawn piece_family={fam!r}. "
                "Supply a piece-aware piece_spec without a pawn-only release_profile.",
                code="pawn_only_profile_forbidden_for_non_pawn",
            )
        if is_pawn_only_release_profile(spec.profile_id):
            raise PawnOnlyProfileMismatchError(
                f"Pawn-only profile_id {spec.profile_id!r} is forbidden for non-pawn piece_family={fam!r}.",
                code="pawn_only_profile_forbidden_for_non_pawn",
            )
        # Crown clearance checks: reject unmodified pawn heights (46-48 mm) on tall pieces (46-66 mm)
        min_safe_approach = spec.piece_height_mm + 16.0
        if spec.approach_z_mm < min_safe_approach - 1e-6:
            raise PawnOnlyProfileMismatchError(
                f"approach_z_mm={spec.approach_z_mm:.1f} mm is below safe crown clearance "
                f"{min_safe_approach:.1f} mm for {fam} (height={spec.piece_height_mm:.1f} mm).",
                code="insufficient_approach_clearance_for_piece_crown",
            )
        min_safe_retreat_clear = spec.piece_height_mm + 16.0
        if spec.retreat_clear_z_mm < min_safe_retreat_clear - 1e-6:
            raise PawnOnlyProfileMismatchError(
                f"retreat_clear_z_mm={spec.retreat_clear_z_mm:.1f} mm is below safe crown clearance "
                f"{min_safe_retreat_clear:.1f} mm for {fam} (height={spec.piece_height_mm:.1f} mm).",
                code="insufficient_retreat_clearance_for_piece_crown",
            )
        min_safe_lift = spec.piece_height_mm + 40.0
        if spec.lift_carry_z_mm < min_safe_lift - 1e-6:
            raise PawnOnlyProfileMismatchError(
                f"lift_carry_z_mm={spec.lift_carry_z_mm:.1f} mm is below safe transit clearance "
                f"{min_safe_lift:.1f} mm for {fam}.",
                code="insufficient_lift_clearance_for_piece",
            )
        if spec.expected_grip_width_mm >= 16.0 and spec.grip_goal_pct <= 6.2:
            raise PawnOnlyProfileMismatchError(
                f"Pawn-only pinch target grip_goal_pct={spec.grip_goal_pct:.2f}% is forbidden for wider "
                f"{fam} (expected_grip_width_mm={spec.expected_grip_width_mm:.1f} mm).",
                code="pawn_only_pinch_goal_forbidden_for_wider_piece",
            )
        min_open_clear_mm = max(spec.expected_grip_width_mm, spec.crown_diameter_mm) + 10.0
        if cmd_pct_to_clear_gap_mm(spec.open_cmd_pct) < min_open_clear_mm - 1e-6:
            raise PawnOnlyProfileMismatchError(
                f"open_cmd_pct={spec.open_cmd_pct:.1f}% (~{cmd_pct_to_clear_gap_mm(spec.open_cmd_pct):.1f} mm) "
                f"cannot safely clear {fam} crown/grip width ({min_open_clear_mm:.1f} mm required).",
                code="insufficient_pregrasp_opening_for_piece",
            )

    if not (13.5 <= spec.grasp_z_mm <= spec.piece_height_mm - 6.0):
        raise ValueError(
            f"grasp_z_mm={spec.grasp_z_mm} must lie in [13.5, {spec.piece_height_mm - 6.0:.1f}] mm"
        )
    if not (13.5 <= spec.place_z_mm <= spec.piece_height_mm - 5.0):
        raise ValueError(
            f"place_z_mm={spec.place_z_mm} must lie in [13.5, {spec.piece_height_mm - 5.0:.1f}] mm"
        )
    if not (0.0 <= spec.grip_goal_pct < spec.held_aperture_min_pct < spec.held_aperture_max_pct <= 55.0):
        raise ValueError(
            f"Invalid aperture ordering: goal={spec.grip_goal_pct}, "
            f"min={spec.held_aperture_min_pct}, max={spec.held_aperture_max_pct}"
        )
    if not (spec.held_aperture_max_pct <= spec.open_cmd_pct <= 55.0):
        raise ValueError(
            f"open_cmd_pct={spec.open_cmd_pct} must be >= held_aperture_max_pct={spec.held_aperture_max_pct}"
        )
    if spec.release_open_cmd_pct < spec.open_cmd_pct - 1e-6:
        raise ValueError(
            f"release_open_cmd_pct={spec.release_open_cmd_pct} must be >= open_cmd_pct={spec.open_cmd_pct}"
        )
    if spec.measured_source_uncertainty_mm is not None and spec.measured_source_uncertainty_mm < 0.0:
        raise ValueError("measured_source_uncertainty_mm must be >= 0")


def resolve_piece_transfer_spec(
    *,
    piece_family: str | None = None,
    piece_spec: PieceTransferSpec | Mapping[str, Any] | None = None,
    release_profile: str | None = None,
    attempt_kind: str | None = None,
    adaptation_step: int | None = None,
) -> PieceTransferSpec | None:
    """Resolve and strictly validate piece-aware request parameters.

    Returns ``None`` ONLY for unmodified legacy pawn transfers (``piece_family in (None, 'pawn')``
    and ``piece_spec is None``) so existing pawn flows remain 100% unchanged.
    For ANY non-pawn ``piece_family``, a validated piece-aware :class:`PieceTransferSpec` is
    mandatory and pawn-only profiles fail closed with :class:`PawnOnlyProfileMismatchError`.
    """
    fam_norm = (
        normalize_piece_family(piece_family)
        if piece_family is not None
        else (
            normalize_piece_family(
                piece_spec.piece_family if isinstance(piece_spec, PieceTransferSpec) else piece_spec.get("piece_family")
            )
            if piece_spec is not None
            else "pawn"
        )
    )

    if fam_norm != "pawn":
        if is_pawn_only_release_profile(release_profile):
            raise PawnOnlyProfileMismatchError(
                f"Refused unmodified pawn-only release_profile={release_profile!r} on piece_family={fam_norm!r}.",
                code="pawn_only_profile_forbidden_for_non_pawn",
            )
        if piece_spec is None:
            raise PawnOnlyProfileMismatchError(
                f"Refused unmodified pawn primitive on non-pawn piece_family={fam_norm!r}: "
                "explicit piece_spec with piece-aware clearances and grasp parameters is required.",
                code="piece_aware_spec_required_for_non_pawn",
            )

    if piece_spec is None:
        if attempt_kind is not None or (adaptation_step is not None and adaptation_step != 0):
            normalize_attempt_kind(attempt_kind, 0 if adaptation_step is None else adaptation_step)
        return None

    if isinstance(piece_spec, PieceTransferSpec):
        if piece_family is not None and piece_spec.piece_family != fam_norm:
            raise ValueError(
                f"piece_family={fam_norm!r} conflicts with piece_spec.piece_family={piece_spec.piece_family!r}"
            )
        if attempt_kind is not None or adaptation_step is not None:
            eff_kind = piece_spec.attempt_kind if attempt_kind is None else attempt_kind
            eff_step = piece_spec.adaptation_step if adaptation_step is None else adaptation_step
            normalize_attempt_kind(eff_kind, eff_step)
            spec = PieceTransferSpec(**{**asdict(piece_spec), "attempt_kind": eff_kind, "adaptation_step": eff_step})
        else:
            spec = piece_spec
    else:
        spec = piece_spec_from_mapping(
            piece_spec,
            piece_family=piece_family,
            attempt_kind=attempt_kind,
            adaptation_step=adaptation_step,
        )

    validate_piece_transfer_spec(spec, release_profile=release_profile)
    return spec


def evaluate_oriented_jaw_neighbor_clearance(
    target_sq: str,
    target_df_mm: float,
    target_dr_mm: float,
    neighbors_mm: Mapping[str, Sequence[float]] | None,
    board_cal: BoardCalibration,
    *,
    jaw_azimuth_deg: float,
    open_cmd_pct: float,
    grasp_z_mm: float,
    target_pos_uncertainty_mm: float = 1.5,
    neighbor_radii_mm: Mapping[str, float] | None = None,
    neighbor_heights_mm: Mapping[str, float] | None = None,
    default_neighbor_radius_mm: float = 10.4,
    default_neighbor_height_mm: float = 48.0,
    min_safety_clearance_mm: float = SO101_MIN_SAFETY_CLEARANCE_MM,
) -> dict[str, Any]:
    """Compute oriented swept-jaw OBB clearance against every occupied neighbor.

    At ``jaw_azimuth_deg``, the jaw hinge axis points along ``(cos(az), sin(az))`` in board
    (file, rank), so the two open fingers separate along ``jaw_open_axis = az + 90 deg``.
    """
    sq = str(target_sq).strip().upper()
    if sq not in VALID_SQUARES:
        raise ValueError(f"Invalid square {target_sq!r}")

    clear_gap_mm = cmd_pct_to_clear_gap_mm(open_cmd_pct)
    half_u = 0.5 * clear_gap_mm + SO101_JAW_FINGER_THICKNESS_MM
    half_v = 0.5 * SO101_JAW_FINGER_WIDTH_PERP_MM
    open_rad = math.radians(float(jaw_azimuth_deg) + 90.0)
    ca = math.cos(open_rad)
    sa = math.sin(open_rad)

    if not neighbors_mm:
        return {
            "jaw_azimuth_deg": round(float(jaw_azimuth_deg), 2),
            "jaw_open_axis_deg": round(fold_azimuth_deg(float(jaw_azimuth_deg) + 90.0), 2),
            "pre_open_gap_mm": round(clear_gap_mm, 2),
            "min_raw_clearance_mm": None,
            "min_effective_clearance_mm": None,
            "blocking_neighbor": None,
            "safe_margin": True,
            "collision_risk": False,
            "per_square": {},
        }

    src_f_idx = BOARD_FILES.index(sq[0])
    src_r_idx = BOARD_RANKS.index(sq[1])
    nb_r_map = {str(k).strip().upper(): float(v) for k, v in (neighbor_radii_mm or {}).items()}
    nb_h_map = {str(k).strip().upper(): float(v) for k, v in (neighbor_heights_mm or {}).items()}

    min_raw = float("inf")
    min_eff = float("inf")
    blocking: str | None = None
    per_sq: dict[str, dict[str, float]] = {}

    for raw_nb, coords in neighbors_mm.items():
        nb_sq = str(raw_nb).strip().upper()
        if nb_sq not in VALID_SQUARES or nb_sq == sq:
            continue
        if not isinstance(coords, Sequence) or len(coords) < 2:
            continue
        nf, nr = float(coords[0]), float(coords[1])
        if not (math.isfinite(nf) and math.isfinite(nr)):
            continue

        nb_f_idx = BOARD_FILES.index(nb_sq[0])
        nb_r_idx = BOARD_RANKS.index(nb_sq[1])
        nb_c_f = (nb_f_idx - 3.5) * board_cal.pitch_file_mm
        nb_c_r = (nb_r_idx - 3.5) * board_cal.pitch_rank_mm
        if math.hypot(nf, nr) > 28.0 and math.hypot(nf - nb_c_f, nr - nb_c_r) < 25.0:
            nb_df, nb_dr = nf - nb_c_f, nr - nb_c_r
        else:
            nb_df, nb_dr = nf, nr

        dx = (nb_f_idx - src_f_idx) * board_cal.pitch_file_mm + nb_df - float(target_df_mm)
        dy = (nb_r_idx - src_r_idx) * board_cal.pitch_rank_mm + nb_dr - float(target_dr_mm)
        nb_r = nb_r_map.get(nb_sq, float(default_neighbor_radius_mm))
        nb_h = nb_h_map.get(nb_sq, float(default_neighbor_height_mm))

        if nb_h < (float(grasp_z_mm) - 5.5):
            raw_c = 100.0
            eff_c = 100.0
        else:
            u_along = dx * ca + dy * sa
            v_perp = -dx * sa + dy * ca
            du = max(0.0, abs(u_along) - half_u)
            dv = max(0.0, abs(v_perp) - half_v)
            if du == 0.0 and dv == 0.0:
                dist_box = -min(half_u - abs(u_along), half_v - abs(v_perp))
            else:
                dist_box = math.hypot(du, dv)
            raw_c = dist_box - nb_r
            unc_budget = max(0.0, float(target_pos_uncertainty_mm)) + 1.5
            eff_c = raw_c - unc_budget

        per_sq[nb_sq] = {
            "center_dist_mm": round(math.hypot(dx, dy), 2),
            "raw_clearance_mm": round(raw_c, 2),
            "effective_clearance_mm": round(eff_c, 2),
            "neighbor_radius_mm": round(nb_r, 2),
            "neighbor_height_mm": round(nb_h, 2),
        }
        if eff_c < min_eff:
            min_eff = eff_c
            min_raw = raw_c
            blocking = nb_sq

    if not per_sq:
        return {
            "jaw_azimuth_deg": round(float(jaw_azimuth_deg), 2),
            "jaw_open_axis_deg": round(fold_azimuth_deg(float(jaw_azimuth_deg) + 90.0), 2),
            "pre_open_gap_mm": round(clear_gap_mm, 2),
            "min_raw_clearance_mm": None,
            "min_effective_clearance_mm": None,
            "blocking_neighbor": None,
            "safe_margin": True,
            "collision_risk": False,
            "per_square": {},
        }

    collision = bool(min_eff < float(min_safety_clearance_mm))
    return {
        "jaw_azimuth_deg": round(float(jaw_azimuth_deg), 2),
        "jaw_open_axis_deg": round(fold_azimuth_deg(float(jaw_azimuth_deg) + 90.0), 2),
        "pre_open_gap_mm": round(clear_gap_mm, 2),
        "min_raw_clearance_mm": round(min_raw, 2),
        "min_effective_clearance_mm": round(min_eff, 2),
        "blocking_neighbor": blocking,
        "safe_margin": not collision,
        "collision_risk": collision,
        "per_square": per_sq,
    }


__all__ = [
    "PIECE_TRANSFER_SPEC_SCHEMA",
    "SO101_CLEAR_GAP_MM_PER_CMD_PCT",
    "SO101_JAW_APPROACH_MARGIN_MM",
    "SO101_JAW_FINGER_THICKNESS_MM",
    "SO101_JAW_FINGER_WIDTH_PERP_MM",
    "SO101_MIN_SAFETY_CLEARANCE_MM",
    "SUPPORTED_PIECE_FAMILIES",
    "VALID_ATTEMPT_KINDS",
    "PawnOnlyProfileMismatchError",
    "PieceTransferSpec",
    "asymmetric_width_bounds_mm",
    "build_piece_transfer_spec",
    "clear_gap_mm_to_cmd_pct",
    "cmd_pct_to_clear_gap_mm",
    "evaluate_oriented_jaw_neighbor_clearance",
    "fold_azimuth_deg",
    "is_pawn_only_release_profile",
    "normalize_attempt_kind",
    "normalize_piece_family",
    "piece_spec_from_mapping",
    "resolve_piece_transfer_spec",
    "validate_piece_transfer_spec",
]
