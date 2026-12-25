"""Calibrated wrist-camera perception for pre-close alignment, grasp verify, and in-hand offset.

Uses the single shared timestamped wrist-camera stream (:class:`SharedCameraStream`) and matches
each frame's exposure timestamp against the arm's pose history (:meth:`SO101Arm.pose_at`) so
working-height parallax, jaw yaw, and exposure skew are explicitly accounted for.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cameras import CameraFrame, _has_horizontal_tear, is_torn_uvc_frame
from .piece_profile import PieceTransferSpec
from .poses import JOINTS

DEFAULT_WRIST_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "control" / "wrist_calibration.json"
)
MAX_POSE_SKEW_S = 0.35


@dataclass(frozen=True)
class WristCalibration:
    """Persisted working-height calibration for the SO-101 wrist camera (innomaker_312)."""

    calibration_id: str = "wrist_calibration_v1_20261218"
    camera_id: str = "innomaker_312"
    exposure_latency_s: float = 0.075
    # Pre-close working-height (z=48mm, fk_z ~ 40mm) pose-aware calibration
    pre_working_height_z_mm: float = 48.0
    pre_fk_z_ref_mm: float = 40.0
    pre_u_head_0: float = 528.26
    pre_ku_df_px_per_mm: float = 6.51
    pre_ku_dz_px_per_mm: float = 5.91
    pre_v_head_0: float = 434.03
    pre_kv_dr_px_per_mm: float = -7.01
    pre_kv_dz_px_per_mm: float = -3.75
    pre_kernel_scale: float = 1.08
    pre_min_match_score: float = 0.38
    pre_search_half_u_px: int = 65
    pre_search_half_v_px: int = 70
    pre_max_correction_mm: float = 7.0
    pre_deadband_mm: float = 0.6
    pre_max_frame_spread_mm: float = 1.4
    pre_rmse_file_mm: float = 0.47
    pre_rmse_rank_mm: float = 1.04
    # Grasp verification thresholds
    min_jaw_gap_px: float = 18.0
    plinth_min_gap_px: float = 80.0
    max_pinch_p25_v: float = 112.0
    min_jaw_pad_area_px: int = 2000
    neutral_plinth_aperture_min_pct: float = 7.0
    neutral_plinth_aperture_max_pct: float = 8.2
    neutral_lift_ref_min_pct: float = 7.0
    neutral_lift_ref_max_pct: float = 8.2
    # Held-pawn base rim offset model
    held_u_edge_0_plinth: float = 583.0
    held_su_px_per_mm: float = 10.6
    held_v_base_0_plinth: float = 435.0
    held_sv_px_per_mm: float = 8.57
    held_u_edge_0_waist: float = 583.0
    held_waist_hang_px_per_mm: float = 8.5
    held_waist_rank_gain: float = 0.40
    held_waist_place_z_lift_gain: float = 0.5
    held_waist_place_z_lift_max_mm: float = 4.0
    held_min_edge_gx: float = 28.0
    held_min_right_bg_v: float = 74.0
    neutral_min_rim_diameter_px: float = 80.0
    held_max_frame_spread_mm: float = 1.2
    held_max_uncertainty_mm: float = 1.8
    held_rmse_file_mm: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_wrist_calibration(path: Path | str | None = None) -> WristCalibration:
    """Load persisted wrist calibration JSON, falling back to verified defaults if absent."""
    cal_path = Path(path) if path is not None else DEFAULT_WRIST_CALIBRATION_PATH
    if not cal_path.is_file():
        return WristCalibration()
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    pre = data.get("pre_close", {})
    gv = data.get("grasp_verify", {})
    hp = data.get("held_pawn", {})
    pre_val = pre.get("validation", {})
    hp_val = hp.get("validation", {})
    return WristCalibration(
        calibration_id=str(data.get("calibration_id", WristCalibration.calibration_id)),
        camera_id=str(data.get("camera_id", WristCalibration.camera_id)),
        exposure_latency_s=float(data.get("exposure_latency_s", WristCalibration.exposure_latency_s)),
        pre_working_height_z_mm=float(pre.get("working_height_z_mm", WristCalibration.pre_working_height_z_mm)),
        pre_fk_z_ref_mm=float(pre.get("fk_z_ref_mm", WristCalibration.pre_fk_z_ref_mm)),
        pre_u_head_0=float(pre.get("u_head_0", WristCalibration.pre_u_head_0)),
        pre_ku_df_px_per_mm=float(pre.get("ku_df_px_per_mm", WristCalibration.pre_ku_df_px_per_mm)),
        pre_ku_dz_px_per_mm=float(pre.get("ku_dz_px_per_mm", WristCalibration.pre_ku_dz_px_per_mm)),
        pre_v_head_0=float(pre.get("v_head_0", WristCalibration.pre_v_head_0)),
        pre_kv_dr_px_per_mm=float(pre.get("kv_dr_px_per_mm", WristCalibration.pre_kv_dr_px_per_mm)),
        pre_kv_dz_px_per_mm=float(pre.get("kv_dz_px_per_mm", WristCalibration.pre_kv_dz_px_per_mm)),
        pre_kernel_scale=float(pre.get("kernel_scale", WristCalibration.pre_kernel_scale)),
        pre_min_match_score=float(pre.get("min_match_score", WristCalibration.pre_min_match_score)),
        pre_search_half_u_px=int(pre.get("search_half_u_px", WristCalibration.pre_search_half_u_px)),
        pre_search_half_v_px=int(pre.get("search_half_v_px", WristCalibration.pre_search_half_v_px)),
        pre_max_correction_mm=float(pre.get("max_correction_mm", WristCalibration.pre_max_correction_mm)),
        pre_deadband_mm=float(pre.get("deadband_mm", WristCalibration.pre_deadband_mm)),
        pre_max_frame_spread_mm=float(pre.get("max_frame_spread_mm", WristCalibration.pre_max_frame_spread_mm)),
        pre_rmse_file_mm=float(pre_val.get("rmse_file_mm", WristCalibration.pre_rmse_file_mm)),
        pre_rmse_rank_mm=float(pre_val.get("rmse_rank_mm", WristCalibration.pre_rmse_rank_mm)),
        min_jaw_gap_px=float(gv.get("min_jaw_gap_px", WristCalibration.min_jaw_gap_px)),
        plinth_min_gap_px=float(gv.get("plinth_min_gap_px", WristCalibration.plinth_min_gap_px)),
        max_pinch_p25_v=float(gv.get("max_pinch_p25_v", WristCalibration.max_pinch_p25_v)),
        min_jaw_pad_area_px=int(gv.get("min_jaw_pad_area_px", WristCalibration.min_jaw_pad_area_px)),
        neutral_plinth_aperture_min_pct=float(
            gv.get("neutral_plinth_aperture_min_pct", WristCalibration.neutral_plinth_aperture_min_pct)
        ),
        neutral_plinth_aperture_max_pct=float(
            gv.get("neutral_plinth_aperture_max_pct", WristCalibration.neutral_plinth_aperture_max_pct)
        ),
        neutral_lift_ref_min_pct=float(
            gv.get("neutral_lift_ref_min_pct", WristCalibration.neutral_lift_ref_min_pct)
        ),
        neutral_lift_ref_max_pct=float(
            gv.get("neutral_lift_ref_max_pct", WristCalibration.neutral_lift_ref_max_pct)
        ),
        held_u_edge_0_plinth=float(hp.get("u_edge_0_plinth", WristCalibration.held_u_edge_0_plinth)),
        held_su_px_per_mm=float(hp.get("su_held_px_per_mm", WristCalibration.held_su_px_per_mm)),
        held_v_base_0_plinth=float(hp.get("v_base_0_plinth", WristCalibration.held_v_base_0_plinth)),
        held_sv_px_per_mm=float(hp.get("sv_held_px_per_mm", WristCalibration.held_sv_px_per_mm)),
        held_u_edge_0_waist=float(hp.get("u_edge_0_waist", WristCalibration.held_u_edge_0_waist)),
        held_waist_hang_px_per_mm=float(hp.get("waist_hang_px_per_mm", WristCalibration.held_waist_hang_px_per_mm)),
        held_waist_rank_gain=float(hp.get("waist_rank_gain", WristCalibration.held_waist_rank_gain)),
        held_waist_place_z_lift_gain=float(hp.get("waist_place_z_lift_gain", WristCalibration.held_waist_place_z_lift_gain)),
        held_waist_place_z_lift_max_mm=float(hp.get("waist_place_z_lift_max_mm", WristCalibration.held_waist_place_z_lift_max_mm)),
        held_min_edge_gx=float(hp.get("min_edge_gx", WristCalibration.held_min_edge_gx)),
        held_min_right_bg_v=float(hp.get("min_right_bg_v", WristCalibration.held_min_right_bg_v)),
        neutral_min_rim_diameter_px=float(
            hp.get("neutral_min_rim_diameter_px", WristCalibration.neutral_min_rim_diameter_px)
        ),
        held_max_frame_spread_mm=float(hp.get("max_frame_spread_mm", WristCalibration.held_max_frame_spread_mm)),
        held_max_uncertainty_mm=float(hp.get("max_uncertainty_mm", WristCalibration.held_max_uncertainty_mm)),
        held_rmse_file_mm=float(hp_val.get("rmse_file_mm", WristCalibration.held_rmse_file_mm)),
    )


@dataclass
class WristAlignmentResult:
    ok: bool
    pawn_detected: bool
    df_err_mm: float = 0.0
    dr_err_mm: float = 0.0
    applied_df_mm: float = 0.0
    applied_dr_mm: float = 0.0
    uncertainty_mm: float = 99.0
    score: float = 0.0
    u_head: float | None = None
    v_head: float | None = None
    fk_z_mm: float | None = None
    pose_skew_ms: float | None = None
    frame_seq: int | None = None
    attempts: int = 0
    reacquired: bool = False
    occluded: bool = False
    clamped: bool = False
    reason: str = ""
    frame_path: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class WristGraspVerification:
    ok: bool
    held: bool
    grip_type: str = "none"  # "plinth" | "waist" | "none"
    gap_px: float = 0.0
    pinch_p25_v: float | None = None
    pose_skew_ms: float | None = None
    frame_seq: int | None = None
    attempts: int = 0
    reason: str = ""
    frame_path: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class WristInHandOffset:
    ok: bool
    pawn_detected: bool
    grip_type: str = "none"
    held_df_mm: float = 0.0
    held_dr_mm: float = 0.0
    place_z_adjust_mm: float = 0.0
    uncertainty_mm: float = 99.0
    clamped: bool = False
    occluded: bool = False
    reacquired: bool = False
    attempts: int = 0
    view_used: str = ""
    u_edge: float | None = None
    v_base: float | None = None
    D_base_px: float | None = None
    edge_gx: float | None = None
    right_bg_v: float | None = None
    pose_skew_ms: float | None = None
    frame_seq: int | None = None
    reason: str = ""
    frame_path: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _rotate_2d_deg(df: float, dr: float, yaw_deg: float) -> tuple[float, float]:
    if abs(yaw_deg) < 1e-6:
        return df, dr
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    return df * c - dr * s, df * s + dr * c


@functools.lru_cache(maxsize=8)
def _preclose_pawn_kernel(scale: float) -> tuple[np.ndarray, int, int]:
    """Zero-mean geometric matched filter for a standing pawn at pre-close working height (z=48mm).

    Includes a bright-background cap immediately right of the base plinth so adjacent pawns on
    the left (+file) never pull the match away from the target pawn.
    """
    s = float(scale)
    u_min, u_max = int(-42 * s), int(186 * s)
    v_min, v_max = int(-74 * s), int(74 * s)
    yy, xx = np.mgrid[v_min : v_max + 1, u_min : u_max + 1].astype(np.float32)
    head = (xx**2 + yy**2) <= (33.0 * s) ** 2
    neck = (xx >= 20.0 * s) & (xx <= 82.0 * s) & (np.abs(yy) <= 27.0 * s)
    base = (((xx - 106.0 * s) / (42.0 * s)) ** 2 + (yy / (50.0 * s)) ** 2) <= 1.0
    fg = head | neck | base

    bg_ab = (
        (xx >= -20.0 * s)
        & (xx <= 145.0 * s)
        & (
            ((np.abs(yy) >= 42.0 * s) & (np.abs(yy) <= 68.0 * s) & (xx <= 62.0 * s))
            | ((np.abs(yy) >= 56.0 * s) & (np.abs(yy) <= 72.0 * s) & (xx > 62.0 * s))
        )
        & (~fg)
    )
    bg_right = (xx >= 156.0 * s) & (xx <= 182.0 * s) & (np.abs(yy) <= 38.0 * s)
    bg = bg_ab | bg_right

    k = np.zeros_like(xx, dtype=np.float32)
    k[fg] = -1.0
    k[bg] = +1.0
    sup = k != 0
    k[sup] -= float(k[sup].mean())
    k /= float(np.linalg.norm(k) + 1e-6)
    return k, -u_min, -v_min


def is_bgr_frame_clean(bgr: np.ndarray | None) -> bool:
    """Return False if a decoded BGR frame is missing, wrong size, or vertically torn/wrapped."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[0] < 240 or bgr.shape[1] < 320:
        return False
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Downsample 4x for sub-millisecond full-width seam detection.
    return not _has_horizontal_tear(g[::4, ::4], full_gray=g)


def _pink_pixels(bgr: np.ndarray, hsv: np.ndarray, min_red: int) -> np.ndarray:
    b, g, r = (bgr[:, :, i].astype(np.float32) for i in range(3))
    hh, ss = hsv[:, :, 0], hsv[:, :, 1]
    return (
        (r > 1.24 * g)
        & (b >= 0.92 * g)
        & (r >= min_red)
        & (ss >= 45)
        & ((hh >= 150) | (hh <= 4))
    )


def _held_pawn_rim_failure(
    sample: np.ndarray,
    cal: WristCalibration,
    *,
    contacts: dict[str, Any] | None = None,
    held_gripper_pct: float | None = None,
) -> dict[str, Any] | None:
    """Require an unobstructed calibrated base rim and direct dark-to-light contrast."""
    rim_detector = "shadow" if contacts is not None else "pink"
    rim = analyze_held_pawn_frame(
        sample, cal=cal, held_gripper_pct=held_gripper_pct, _contacts=contacts
    )
    if not rim.ok or not rim.pawn_detected or rim.occluded or rim.clamped or rim.u_edge is None:
        return {
            "shadow_rim": rim.reason,
            "rim_detector": rim_detector,
            "gx": rim.edge_gx,
            "bg": rim.right_bg_v,
            "diameter": rim.D_base_px,
        }
    jaws = contacts if contacts is not None else detect_pink_jaw_pads(
        sample, min_area_px=cal.min_jaw_pad_area_px, open_jaws_only=False
    )
    if not jaws.get("ok") or jaws.get("fixed") is None or jaws.get("moving") is None:
        return {"shadow_rim": "jaws_not_detected", "rim_detector": rim_detector}
    # A flat occluder can leave a strong background-subtracted Sobel
    # response. Also require a real dark-to-light edge on most rows.
    h_img, w_img = sample.shape[:2]
    cx = round(rim.u_edge)
    cy = (int(jaws["fixed"]["y1"]) + int(jaws["moving"]["y0"])) // 2
    r0, r1 = max(0, cy - 24), min(h_img, cy + 24)
    in0, in1 = max(0, cx - 40), max(0, cx - 15)
    out0, out1 = min(w_img, cx + 12), min(w_img, cx + 37)
    if r1 <= r0 or in1 <= in0 or out1 <= out0:
        return {"shadow_rim": "rim_out_of_bounds", "rim_detector": rim_detector}
    rows = jaws["vv"][r0:r1]
    inside = np.median(rows[:, in0:in1], axis=1)
    outside = np.median(rows[:, out0:out1], axis=1)
    dc_p25 = float(np.percentile(outside - inside, 25))
    if dc_p25 < cal.held_min_edge_gx:
        return {
            "shadow_rim": "missing_direct_contrast",
            "rim_detector": rim_detector,
            "gx": rim.edge_gx,
            "bg": rim.right_bg_v,
            "diameter": rim.D_base_px,
            "direct_contrast_p25": round(dc_p25, 1),
        }
    return None


def _wrist_exposure_failure(
    bgr: np.ndarray,
    cal: WristCalibration,
    *,
    closed: bool,
    held_gripper_pct: float | None = None,
) -> dict[str, Any] | None:
    """Check usable intensity, independent pad support and grip stability at analysis exposure."""
    if cal.camera_id != "innomaker_312" or bgr.shape[:2] != (720, 1280):
        return None
    # Transfers 12–26 had P90 196–211. At 85% signal, two carry images
    # changed grip class. Check the jaw window independently of a bright board.
    gray = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    p90 = int(np.percentile(gray, 90))
    roi = bgr[200:670, 300:560]
    # Split at the same image row as the jaw detector. A well-lit fixed
    # pad can otherwise mask disappearance of the moving pad in shadow.
    strong = _pink_pixels(roi, cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), 150)
    fixed = int(np.count_nonzero(strong[:395 - 200]))
    moving = int(np.count_nonzero(strong[395 - 200:]))
    metrics = {"luma_p90": p90, "fixed_strong_px": fixed, "moving_strong_px": moving}
    min_signal = cal.min_jaw_pad_area_px / 2
    if p90 < 190 or fixed < min_signal or (closed and moving < min_signal):
        return metrics
    if closed:
        # A 2% change alone flipped the inferred grip on a saved D1 carry.
        # Perturbations can only veto. Never average them or count them as frames.
        raw = analyze_grasp_verify_frame(bgr, cal=cal)
        if raw.ok:
            for gain in (1.02, 1.05):
                probe = analyze_grasp_verify_frame(cv2.convertScaleAbs(bgr, alpha=gain), cal=cal)
                if not probe.ok or (raw.held, raw.grip_type) != (probe.held, probe.grip_type):
                    return {
                        **metrics, "raw_grip": raw.grip_type, "raw_gap_px": raw.gap_px,
                        "probe_gain": gain, "probe_grip": probe.grip_type, "probe_gap_px": probe.gap_px,
                    }
            # A dark pinch between separated pads cannot identify a pawn on its own.
            # Require calibrated rim geometry and direct dark-to-light contrast.
            if raw.held:
                rim_failure = _held_pawn_rim_failure(bgr, cal, held_gripper_pct=held_gripper_pct)
                if rim_failure is not None:
                    return {**metrics, **rim_failure}
    return None


def _wrist_white_reference(bgr: np.ndarray, cal: WristCalibration, *, closed: bool = False) -> np.ndarray:
    """Use the white fixed finger, upstream of the rubber, to measure red attenuation."""
    if cal.camera_id != "innomaker_312" or bgr.shape[:2] != (720, 1280):
        return bgr
    patch = bgr[246:290, 254:340]
    blue, green, red = np.median(patch, axis=(0, 1))
    # Closed-pose neutral ratios from transfers 13–26. Do not force the
    # mildly cool factory-calibrated finger to pure gray during grip checks.
    if (closed and 50 <= green <= 150 and 0.9 <= red / green <= 1.06
            and 0.95 <= blue / green <= 1.15 and patch.std(axis=(0, 1)).max() < 15):
        return cv2.transform(bgr, np.diag([
            np.clip(1.035 * green / blue, .9, 1.1), 1., np.clip(.965 * green / red, .9, 1.1),
        ]))
    if not closed and 50 <= green <= 150 and patch.std(axis=(0, 1)).max() < 15:
        # Auto white balance can move a neutral fingertip across R=G
        # between consecutive frames. Separate that from pad contrast.
        dim_pad = (green < 100 and cal.calibration_id == "wrist_calibration_v2_20261218"
                   and green - 2 <= blue <= green * 1.32 and -3 <= green - red <= 10
                   and np.count_nonzero(_magenta_support(bgr[230:380, 330:520]))
                   >= cal.min_jaw_pad_area_px)
        if not dim_pad and not (2 < blue - green <= 16 and 0 < green - red <= 10):
            return bgr
        balanced = cv2.transform(bgr, np.diag([1.0, 1.0, min(1.10, green / red)]))
        # Low light compresses chroma in the fixed rubber. Recover the
        # difference only with independent raw magenta support. This leaves
        # neutral surfaces neutral and keeps the usual brightness probes.
        if dim_pad:
            balanced = cv2.transform(balanced, np.array([
                [1., 0., 0.], [0., 1., 0.], [0., -.35, 1.35],
            ]))
        return balanced
    return bgr


def _has_pink_closed_pads(bgr: np.ndarray, cal: WristCalibration) -> bool:
    del cal
    f_tip = bgr[320:350, 415:495]
    m_tip = bgr[490:525, 415:495]
    return bool(
        float(_magenta_support(f_tip).mean()) >= 0.25
        or float(_magenta_support(m_tip).mean()) >= 0.25
    )


def _detect_neutral_open_fixed_jaw(
    bgr: np.ndarray | None,
    *,
    _check_clean: bool = True,
) -> dict[str, Any] | None:
    """Detect the unpainted white fixed SO-101 jaw + thin black silicone grip pad (open jaws)."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != (720, 1280):
        return None
    if _check_clean and not is_bgr_frame_clean(bgr):
        return None

    f_ref = bgr[246:290, 254:340]
    f_ref_med = np.median(f_ref, axis=(0, 1)).astype(np.float64)
    f_ref_g = float(f_ref_med[1])
    if not (65.0 <= f_ref_g <= 235.0):
        return None
    if float(f_ref.std(axis=(0, 1)).max()) >= 15.0:
        return None
    if (float(f_ref_med.max()) - float(f_ref_med.min())) / max(1.0, f_ref_g) > 0.17:
        return None

    f_tip = bgr[320:350, 415:495]
    f_tip_med = np.median(f_tip, axis=(0, 1)).astype(np.float64)
    f_tip_g = float(f_tip_med[1])
    if f_tip_g < 75.0 or not (0.78 * f_ref_g <= f_tip_g <= 1.38 * f_ref_g):
        return None
    f_tip_std = float(f_tip.std(axis=(0, 1)).max())
    if f_tip_std >= 36.0 or (f_tip_std / f_tip_g) >= 0.22:
        return None
    if (float(f_tip_med.max()) - float(f_tip_med.min())) / max(1.0, f_tip_g) > 0.18:
        return None
    if float(np.abs(f_tip_med / f_tip_g - f_ref_med / f_ref_g).max()) > 0.10:
        return None

    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    strip = g[315:385, 415:495].astype(np.int16)
    diff = strip[6:] - strip[:-6]
    search = diff[25:58]
    min_d = search.min(axis=0)
    y_col = 315 + 3 + 25 + search.argmin(axis=0)
    min_drop = max(30.0, 0.30 * f_tip_g)
    valid = min_d <= -min_drop
    if int(np.count_nonzero(valid)) < 50:
        return None
    med_y = int(np.median(y_col[valid]))
    agree = int(np.count_nonzero(valid & (np.abs(y_col - med_y) <= 6)))
    if agree < 48 or not (346 <= med_y <= 366):
        return None
    pad_strip = g[med_y + 3 : min(720, med_y + 13), 415:495]
    if pad_strip.size == 0 or float(np.median(pad_strip)) > max(65.0, 0.55 * f_tip_g):
        return None

    row_med = np.median(g[325:350, 480:526], axis=0)
    above = np.flatnonzero(row_med >= 0.72 * f_tip_g)
    fx1 = int(np.clip(480 + int(above[-1]), 492, 514)) if above.size else 506
    fy1 = min(378, med_y + 15)
    return {
        "ok": True,
        "fx1": fx1,
        "fy1": fy1,
        "y_edge": med_y,
        "f_ref_g": round(f_ref_g, 1),
        "f_tip_g": round(f_tip_g, 1),
    }


def _neutral_closed_jaw_tips_present(bgr: np.ndarray | None) -> tuple[bool, dict[str, Any]]:
    """Verify both unpainted white jaw bodies are visible and uniform without requiring pink rubber bands."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != (720, 1280):
        return False, {"neutral_rejected": "unsupported_shape"}
    if not is_bgr_frame_clean(bgr):
        return False, {"neutral_rejected": "torn_or_invalid_frame"}

    f_ref = bgr[246:290, 254:340]
    m_ref = bgr[555:590, 320:400]
    f_tip = bgr[320:350, 415:495]
    m_tip = bgr[490:525, 415:495]

    if float(_magenta_support(f_tip).mean()) >= 0.25 or float(_magenta_support(m_tip).mean()) >= 0.25:
        return False, {"neutral_rejected": "pink_pads_present"}

    for label, ref in (("fixed_ref", f_ref), ("moving_ref", m_ref)):
        med = np.median(ref, axis=(0, 1)).astype(np.float64)
        g = float(med[1])
        std = float(ref.std(axis=(0, 1)).max())
        cast = (float(med.max()) - float(med.min())) / max(1.0, g)
        if g < 55.0 or std >= 15.0 or cast > 0.17:
            return False, {"neutral_rejected": f"{label}_invalid", "g": round(g, 1), "std": round(std, 2), "cast": round(cast, 3)}

    f_ref_med = np.median(f_ref, axis=(0, 1)).astype(np.float64)
    m_ref_med = np.median(m_ref, axis=(0, 1)).astype(np.float64)
    f_ref_g = float(f_ref_med[1])
    m_ref_g = float(m_ref_med[1])

    for label, tip, ref_med, ref_g in (
        ("fixed_tip", f_tip, f_ref_med, f_ref_g),
        ("moving_tip", m_tip, m_ref_med, m_ref_g),
    ):
        med = np.median(tip, axis=(0, 1)).astype(np.float64)
        g = float(med[1])
        std = float(tip.std(axis=(0, 1)).max())
        cast = (float(med.max()) - float(med.min())) / max(1.0, g)
        cd = float(np.abs(med / max(1.0, g) - ref_med / max(1.0, ref_g)).max())
        if g < 55.0 or not (0.72 * ref_g <= g <= 1.38 * ref_g) or std >= 28.0 or cast > 0.18 or cd > 0.10:
            return False, {
                "neutral_rejected": f"{label}_invalid",
                "g": round(g, 1),
                "ref_g": round(ref_g, 1),
                "std": round(std, 2),
                "cast": round(cast, 3),
                "chroma_diff": round(cd, 3),
            }

    return True, {"neutral_pads_verified": True, "f_ref_g": round(f_ref_g, 1), "m_ref_g": round(m_ref_g, 1)}


def _try_open_jaw_shadow_gain(
    bgr: np.ndarray,
    cal: WristCalibration,
    high: float,
) -> tuple[np.ndarray, float, dict[str, Any] | None] | None:
    """Recover open fixed-jaw contrast when a bright desk strip casts a shadow over the pad.

    Requires raw pink-pad support BEFORE scaling (rejects truly dim/occluded frames),
    uses strictly uniform linear gain capped at 2.2x, and re-runs ``_wrist_exposure_failure``.
    """
    if cal.camera_id != "innomaker_312" or bgr.shape[:2] != (720, 1280) or high < 150.0:
        return None
    neut_1x = _detect_neutral_open_fixed_jaw(bgr, _check_clean=False)
    if neut_1x is not None and float(neut_1x.get("f_ref_g") or 0.0) >= 175.0:
        return None
    roi = bgr[200:395, 300:560]
    raw_pink = (
        _pink_pixels(roi, cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), 65)
        & (roi[:, :, 2] >= 65)
        & (cv2.subtract(roi[:, :, 2], roi[:, :, 1]) >= 15)
    )
    if int(np.count_nonzero(raw_pink)) < cal.min_jaw_pad_area_px:
        return None
    pad_r90 = float(np.percentile(roi[:, :, 2][raw_pink], 90))
    if not (70.0 <= pad_r90 < 155.0):
        return None
    gain = min(2.2, 185.0 / pad_r90)
    sample = cv2.convertScaleAbs(bgr, alpha=gain)
    if _wrist_exposure_failure(sample, cal, closed=False) is not None:
        return None
    jaws = detect_pink_jaw_pads(sample, min_area_px=cal.min_jaw_pad_area_px, open_jaws_only=True)
    has_pink_strict = False
    if jaws.get("ok") and jaws.get("fixed") is not None:
        _, _, _, _, strict_tip = _isolate_open_fixed_jaw_mask(
            sample, jaws, min_area_px=cal.min_jaw_pad_area_px
        )
        has_pink_strict = strict_tip is not None
    if not has_pink_strict and _detect_neutral_open_fixed_jaw(sample, _check_clean=False) is None:
        return None
    return sample, gain, None


def _wrist_sample(
    bgr: np.ndarray,
    cal: WristCalibration,
    *,
    closed: bool,
    held_gripper_pct: float | None = None,
) -> tuple[np.ndarray, float, dict[str, Any] | None]:
    """Normalize moderate dimming only when the raw jaw colors remain measurable.

    The wrist has independent white balance. A board color transform would
    invalidate its pink pad evidence. Preserve B:G:R ratios, require signal
    in the raw image, and veto illumination-sensitive gap measurements.
    """
    if cal.camera_id != "innomaker_312" or bgr.shape[:2] != (720, 1280):
        return bgr, 1.0, None
    if not is_bgr_frame_clean(bgr):
        return bgr, 1.0, {"torn_or_invalid_frame": True}
    gray = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (10, 90))
    if closed:
        roi_g = cv2.cvtColor(bgr[200:670, 300:700], cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(roi_g, cv2.CV_64F).var())
        if lap_var < 4.5:
            return bgr, 1.0, {
                "raw_luma_p90": float(high),
                "sharpness_lap_var": round(lap_var, 2),
                "blurred": True,
            }
    if high >= 190:
        clipped_frac = float(np.mean(gray >= 250))
        if (high >= 253 and clipped_frac >= 0.25) or (high >= 245 and clipped_frac >= 0.20):
            return bgr, 1.0, {
                "raw_luma_p90": float(high),
                "raw_clipped_frac": round(clipped_frac, 3),
                "overexposed": True,
            }
        failure = _wrist_exposure_failure(
            bgr, cal, closed=closed, held_gripper_pct=held_gripper_pct
        )
        if failure is not None and not closed and failure.get("fixed_strong_px", 0) < cal.min_jaw_pad_area_px / 2:
            recovered = _try_open_jaw_shadow_gain(bgr, cal, float(high))
            if recovered is not None:
                return recovered
            if high - low >= 45.0 and _detect_neutral_open_fixed_jaw(bgr) is not None:
                return bgr, 1.0, None
        return bgr, 1.0, failure
    metrics = {"raw_luma_p90": float(high), "raw_luma_p10": float(low)}
    if high < 90 or high - low < 45:
        return bgr, 1.0, metrics
    roi = bgr[200:670, 300:560]
    # The worktop dominates P90 when the arm casts a shadow over the
    # pinch. Measure the finger in the same shadow as the rubber instead.
    finger = bgr[246:290, 254:340]
    level = float(np.median(finger[:, :, 1]))
    shadow = (closed and low < high * 0.25 and 60 <= level < high * 0.8
              and finger.std(axis=(0, 1)).max() < 15)
    local_gain = min(3., 182. / level) if shadow else 1.
    min_red = max(40, round(115 / local_gain)) if shadow else 65
    # At lift the moving band loses red contrast while the fixed band
    # stays visible. Use the same chroma correction for segmentation and
    # analysis. Independently require red intensity and separation on
    # the input pixels, before contrast expansion or noise reduction.
    # In deeper shadow the existing high luminance gain already
    # separates the pads. More chroma there merges the contours.
    moderate_shadow = shadow and local_gain < 2.5
    boost = 0.6 if moderate_shadow else 0.4
    chroma = np.array([[1., 0., 0.], [0., 1., 0.], [0., -boost, 1. + boost]])
    color = cv2.transform(roi, chroma) if shadow else roi
    pink = _pink_pixels(color, cv2.cvtColor(color, cv2.COLOR_BGR2HSV), min_red)
    pink &= roi[:, :, 2] >= min_red
    pink &= cv2.subtract(roi[:, :, 2], roi[:, :, 1]) >= (max(9, round(20 / local_gain)) if shadow else 15)
    fixed = int(np.count_nonzero(pink[:195]))
    moving = int(np.count_nonzero(pink[195:]))
    metrics.update(raw_fixed_px=fixed, raw_moving_px=moving)
    if fixed < cal.min_jaw_pad_area_px or (closed and moving < cal.min_jaw_pad_area_px):
        if not closed and high >= 115.0:
            neut = _detect_neutral_open_fixed_jaw(bgr)
            if neut is not None:
                f_ref_g = float(neut.get("f_ref_g") or 0.0)
                if f_ref_g >= 145.0:
                    return bgr, 1.0, None
                raw_gain = float((202.0 + 13.0 * min(1.0, (190.0 - high) / 70.0)) / high)
                capped_gain = min(raw_gain, 200.0 / max(1.0, f_ref_g)) if f_ref_g > 0.0 else raw_gain
                if capped_gain <= 1.04:
                    return bgr, 1.0, None
                sample = cv2.convertScaleAbs(bgr, alpha=capped_gain)
                if _detect_neutral_open_fixed_jaw(sample) is not None:
                    return sample, capped_gain, None
                return bgr, 1.0, None
        return bgr, 1.0, metrics
    # In the open pose the fixed jaw is shaded. At half signal the pad
    # contour disappears before the wood does. Leave the brighter closed
    # pose at its measured reference, while keeping the open probe below
    # saturation (215 * 1.07). Do not adjust individual pixels or hues.
    target = 202.0 if closed else 202.0 + 13.0 * min(1.0, (190.0 - high) / 70.0)
    gain = local_gain if shadow else float(target / high)
    if shadow:
        # Preserve black and the measured white reference. In the cast
        # shadow the red-green separation of rubber falls faster than its
        # luminance. Restore only that difference, leaving neutral pixels
        # neutral. Keep the support test above on the input signal.
        values = np.arange(256) * gain / 182.0
        curve = np.clip(182.0 * values ** 0.9, 0, 255).astype(np.uint8)
        # Filter isolated sensor noise before amplifying it into pad edges.
        # The dark rim in deep shadow loses its edge under median filtering.
        denoised = cv2.medianBlur(bgr, 5) if moderate_shadow else cv2.GaussianBlur(bgr, (7, 7), 0.7)
        sample = cv2.transform(cv2.LUT(denoised, curve), chroma)
    else:
        sample = cv2.convertScaleAbs(bgr, alpha=gain)
    failure = _wrist_exposure_failure(
        sample, cal, closed=closed, held_gripper_pct=held_gripper_pct
    )
    if failure is not None:
        if not closed and failure.get("fixed_strong_px", 0) < cal.min_jaw_pad_area_px / 2:
            recovered = _try_open_jaw_shadow_gain(bgr, cal, float(high))
            if recovered is not None:
                return recovered
            if high >= 115.0:
                neut = _detect_neutral_open_fixed_jaw(bgr)
                if neut is not None:
                    f_ref_g = float(neut.get("f_ref_g") or 0.0)
                    if f_ref_g >= 145.0:
                        return bgr, 1.0, None
                    raw_gain = float((202.0 + 13.0 * min(1.0, (190.0 - high) / 70.0)) / high)
                    n_gain = min(raw_gain, 200.0 / max(1.0, f_ref_g)) if f_ref_g > 0.0 else raw_gain
                    if n_gain <= 1.04:
                        return bgr, 1.0, None
                    n_sample = cv2.convertScaleAbs(bgr, alpha=n_gain)
                    if _detect_neutral_open_fixed_jaw(n_sample) is not None:
                        return n_sample, n_gain, None
                    return bgr, 1.0, None
        return bgr, gain, {**metrics, **failure}
    if not closed and gain > 1.04:
        # Guard against warm wood triggering the pink-pixel pre-count on a neutral white+black
        # silicone jaw: if gain amplification clipped the neutral fixed jaw and no real pink jaw
        # exists in `sample`, keep the clean 1x frame (or bounded neutral gain) instead of clipping.
        neut_raw = _detect_neutral_open_fixed_jaw(bgr)
        if neut_raw is not None and _detect_neutral_open_fixed_jaw(sample) is None:
            jaws_check = detect_pink_jaw_pads(
                sample, min_area_px=cal.min_jaw_pad_area_px, open_jaws_only=True
            )
            has_strict_pink = False
            if jaws_check.get("ok") and jaws_check.get("fixed") is not None:
                _, _, _, _, st_check = _isolate_open_fixed_jaw_mask(
                    sample, jaws_check, min_area_px=cal.min_jaw_pad_area_px
                )
                has_strict_pink = st_check is not None
            if not has_strict_pink:
                f_ref_g = float(neut_raw.get("f_ref_g") or 0.0)
                if f_ref_g >= 145.0:
                    return bgr, 1.0, None
                n_gain = min(gain, 200.0 / max(1.0, f_ref_g)) if f_ref_g > 0.0 else 1.0
                if n_gain <= 1.04:
                    return bgr, 1.0, None
                n_sample = cv2.convertScaleAbs(bgr, alpha=n_gain)
                if _detect_neutral_open_fixed_jaw(n_sample) is not None:
                    return n_sample, n_gain, None
                return bgr, 1.0, None
    if closed:
        grip = analyze_grasp_verify_frame(sample, cal=cal)
        if not grip.ok:
            return bgr, gain, metrics
        # A small red-channel error can merge the two pink bands, or split
        # one into two. Require the same grip across both color probes.
        for red_scale in (0.975, 1.025):
            probe = analyze_grasp_verify_frame(cv2.transform(sample, np.diag([1., 1., red_scale])), cal=cal)
            if not probe.ok or (probe.held, probe.grip_type) != (grip.held, grip.grip_type):
                return bgr, gain, {**metrics, "gap_px": grip.gap_px, "color_probe_gap_px": probe.gap_px}
        for factor in (0.94, 1.07):
            probe = analyze_grasp_verify_frame(cv2.convertScaleAbs(sample, alpha=factor), cal=cal)
            if (not probe.ok or (probe.held, probe.grip_type) != (grip.held, grip.grip_type)
                    or abs(probe.gap_px - grip.gap_px) > 10):
                return bgr, gain, {**metrics, "gap_px": grip.gap_px, "probe_gap_px": probe.gap_px}
    return sample, gain, None


def _magenta_support(patch: np.ndarray) -> np.ndarray:
    blue, green, red = cv2.split(patch.astype(np.float32))
    # Magenta has excess red AND blue relative to green. Use the signed
    # differences so a neutral fingertip and warm wood cannot vote pink.
    return ((red >= 40) & (red >= 1.12 * green) & (blue > green)
            & (red - green >= 7) & (red + blue - 2 * green >= 13))


def _shadow_contacts(
    bgr: np.ndarray,
    cal: WristCalibration,
    *,
    bright_finger: bool = False,
    dark_limit: float = 34.0,
    allow_neutral_pads: bool = False,
) -> tuple[dict | None, dict]:
    """Measure dark pawn contact from opposed edges, independently of pad color area.

    On the 720p 312 wrist the pink band thins unevenly when the worktop
    brightens. Its first surviving pixel is a poor estimate of the contact.
    Look for both pads in their mechanical windows and measure the dark
    silhouette between them over 80 columns across the head instead.
    """
    patch = cv2.GaussianBlur(bgr[220:600, 320:520], (7, 7), 1.3)
    pink = _magenta_support(patch)
    fixed = pink[10:150, 10:190]
    moving = pink[240:370, 10:190]
    info = {"raw_fixed_px": int(fixed.sum()), "raw_moving_px": int(moving.sum())}
    use_neutral = False
    if min(info.values()) < cal.min_jaw_pad_area_px:
        if not allow_neutral_pads:
            return None, info
        ok_neutral, n_info = _neutral_closed_jaw_tips_present(bgr)
        if not ok_neutral:
            return None, {**info, **n_info}
        info.update(n_info)
        use_neutral = True

    # For each column find light-to-dark above, dark-to-light below.
    strip = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[103:280, 55:155].astype(np.int16)
    diff = strip[8:] - strip[:-8]
    # Bound each search to the calibrated head silhouette. An earlier
    # falling edge at row 346 belongs to the back of the fixed pad.
    # A rising edge around row 427 is the highlight inside the pawn.
    # In the darker contact pose neither reflection dominates. Retain
    # the wider window there to avoid clipping the head at the pad.
    top_start, bottom_start = (25, 120) if bright_finger else (0, 100)
    upper, lower = diff[top_start:68], diff[bottom_start:]
    top = 327 + top_start + upper.argmin(axis=0)
    bottom = 327 + bottom_start + lower.argmax(axis=0)
    valid = ((upper.min(axis=0) < -12) & (lower.max(axis=0) > 10)
             & (np.median(strip[67:107], axis=0) < dark_limit))
    # A glossy pad can produce two rising edges, 20 px apart. The
    # stronger one switches as exposure changes. Locate the first
    # sustained rise from the dark neck relative to its own contrast.
    # Keep the original edge-strength and dark-interior requirements.
    baseline = np.median(strip[131:141], axis=0)
    exterior = np.median(strip[168:177], axis=0)
    threshold = baseline + .30 * (exterior - baseline)
    rising = strip[140:172] >= threshold
    sustained = rising[:-4] & rising[1:-3] & rising[2:-2] & rising[3:-1] & rising[4:]
    stable = (baseline < 34) & (exterior - baseline > 15) & sustained.any(axis=0)
    if stable[:80].sum() >= 48:
        bottom = np.where(stable, 463 + sustained.argmax(axis=0), bottom)
    if valid[:80].sum() < 48:
        return None, {**info, "contact_columns": int(valid[:80].sum())}
    # The next edge beyond the pawn can be the back of the finger.
    # Select the densest pair of aligned transitions, not that outer edge.
    votes = ((abs(top[:, None] - top) <= 12) & (abs(bottom[:, None] - bottom) <= 12)
             & valid[:, None] & valid)
    # If the central 80 columns split between the rim and the rubber,
    # use the adjoining 20 at the neck to resolve the tie. They may only
    # corroborate an existing central pair, never propose a new one.
    core = votes[:80, :80]
    counts = core.sum(axis=1)
    if counts.max() >= 40:
        agree = core[counts.argmax()]
        top, bottom = top[:80], bottom[:80]
    else:
        support = votes[:80].sum(axis=1)
        support[counts < 24] = 0
        if not support.any():
            return None, {**info, "contact_columns": int(counts.max())}
        agree = votes[support.argmax()]
    if agree.sum() < 32:
        return None, {**info, "contact_columns": int(agree.sum())}
    t, b = int(np.median(top[agree])), int(np.median(bottom[agree]))
    if not (cal.plinth_min_gap_px <= b - t <= 135 and 390 <= (b + t) / 2 <= 435):
        return None, {**info, "gap_px": b - t}
    if use_neutral:
        return {
            "ok": True,
            "gap_px": b - t,
            "fixed": {"y1": t, "cy": 335.0},
            "moving": {"y0": b, "cy": 507.0},
            "pad_mode": "neutral",
        }, info
    return {
        "ok": True, "gap_px": b - t,
        "fixed": {"y1": t, "cy": float(230 + np.nonzero(fixed)[0].mean())},
        "moving": {"y0": b, "cy": float(460 + np.nonzero(moving)[0].mean())},
    }, info


def _daylight_contact_reference(bgr: np.ndarray) -> bool:
    """Validate the upper boundary encoder tick against both white fingers.

    6.8% rounds to 101 of 1478 ticks on this bench. Use the silhouette
    method at that tick only under the observed cool, uniform illumination.
    The contact, rim, perturbation and two-frame tests remain mandatory.
    """
    fixed, moving = bgr[246:290, 254:340], bgr[555:590, 320:400]
    for patch in (fixed, moving):
        blue, green, red = np.median(patch, axis=(0, 1))
        if (patch.std(axis=(0, 1)).max() >= 8 or not 74 <= green <= 112
                or not 1.02 <= blue / green <= 1.18 or not .94 <= red / green <= 1.06):
            return False
    return abs(float(np.median(fixed[:, :, 1])) - float(np.median(moving[:, :, 1]))) <= 10


def _closed_wrist_sample(bgr: np.ndarray, cal: WristCalibration, opening: float | None,
                         *, remeter: bool = False):
    """Use the silhouette only in the calibrated dark-pawn aperture and exposure range."""
    pink_aperture_ok = (
        opening is not None
        and (
            abs(opening - 6.5) <= 0.3
            or (abs(opening - 100 * 101 / 1478) <= 0.0005 and _daylight_contact_reference(bgr))
        )
    )
    neutral_aperture_ok = (
        opening is not None
        and cal.neutral_plinth_aperture_min_pct <= opening <= cal.neutral_plinth_aperture_max_pct
        and _neutral_closed_jaw_tips_present(bgr)[0]
    ) if (cal.camera_id == "innomaker_312" and cal.calibration_id == "wrist_calibration_v2_20261218"
          and bgr.shape[:2] == (720, 1280)) else False
    if (cal.camera_id == "innomaker_312" and cal.calibration_id == "wrist_calibration_v2_20261218"
            and bgr.shape[:2] == (720, 1280) and (pink_aperture_ok or neutral_aperture_ok)):
        if not is_bgr_frame_clean(bgr):
            return bgr, 1., {"torn_or_invalid_frame": True}, None
        low, high = np.percentile(cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY), (10, 90))
        roi_g = cv2.cvtColor(bgr[200:670, 300:700], cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(roi_g, cv2.CV_64F).var())
        if lap_var < 4.5:
            return bgr, 1., {
                "raw_luma_p90": float(high),
                "sharpness_lap_var": round(lap_var, 2),
                "blurred": True,
            }, None
        raw_white = bgr[555:590, 320:400] if remeter else None
        # The bright worktop can move a closed daylight frame outside
        # the silhouette detector's range. Meter both unpainted fingers,
        # never the pawn. Retain the pad, perturbation and base-edge checks.
        if 120 <= high < 225 and high - low >= 45 and is_bgr_frame_clean(bgr):
            gray_sub = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
            clipped_frac = float(np.mean(gray_sub >= 250))
            whites = (bgr[246:290, 254:340], bgr[555:590, 320:400])
            levels = np.array([np.median(p, axis=(0, 1)) for p in whites])
            is_neutral_only = bool(neutral_aperture_ok and not pink_aperture_ok)
            sunlit = high >= 190 and levels[:, 1].min() >= 175
            ptp_rel_limit = _bright_unclipped_ptp_rel_limit(
                sunlit, clipped_frac, neutral_pads=is_neutral_only
            )
            sunlit_green_max = _bright_unclipped_green_max(
                sunlit, clipped_frac, neutral_pads=is_neutral_only
            )
            # Oblique ambient daylight and ordinary indoor lamps cast a consistent
            # 16-20% brightness gradient between the unpainted fixed and moving
            # fingers at board-surface contact (e.g. s2573: fixed_g=125,
            # moving_g=149, ptp_rel=0.1752) while keeping both uniform, neutral,
            # and chromaticity-matched. Cap non-sunlit relative gradient at 0.22;
            # for unclipped bright ambient neutral-pad frames (no pink fallback),
            # permit bounded gradients up to 0.15 and g_max<=216 metered to 88,
            # while preserving 0.07/210/100 for clipped glare and pink-pad frames.
            # The fixed finger can be shaded while the moving one is
            # bright enough to meter. Select the detector from both white
            # references before looking at any contact evidence. In the indoor
            # range compare variation at the normalized intensity. Never
            # use normalization to rescue an occluded raw reference.
            indoor = (150 <= high < 190 and levels[:, 1].min() >= 105
                      and 121 <= levels[:, 1].max() <= 175)
            alpha = (
                _bright_unclipped_sunlit_target(
                    clipped_frac,
                    neutral_pads=is_neutral_only,
                ) / max(1., levels[:, 1].mean())
                if sunlit
                else min(112. / max(1., levels[:, 1].mean()),
                         116. / max(1., levels[0, 1]), 120. / max(1., levels[1, 1]))
            )
            deviation_scale = min(1., alpha) if indoor else 1.
            max_deviation = max(p.std(axis=(0, 1)).max() for p in whites)
            if ((sunlit or levels[0, 1] >= 121 or indoor)
                    and (175 if sunlit else 105) <= levels[:, 1].min()
                    and levels[:, 1].max() <= sunlit_green_max
                    # Both references must share the same cast. Cool
                    # daylight measured B-R = 19 and 17 at green ~141.
                    and np.ptp(levels, axis=0).max() <= (ptp_rel_limit * levels[:, 1].mean())
                    and np.ptp(levels / levels[:, 1:2], axis=0).max() <= (
                        MAX_INTER_FINGER_CHROMA_PTP_SUNLIT if sunlit else MAX_INTER_FINGER_CHROMA_PTP
                    )
                    and (np.ptp(levels, axis=1) / levels[:, 1]).max() <= .17
                    and max_deviation < 15 and max_deviation * deviation_scale < 8):
                bgr = cv2.convertScaleAbs(bgr, alpha=alpha)
                low, high = np.percentile(cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY), (10, 90))
            elif indoor:
                # A split or strongly tinted white reference cannot support
                # metering. Do not switch to a pink-only vote on that frame.
                _, _, failure = _wrist_sample(
                    _wrist_white_reference(bgr, cal, closed=True), cal,
                    closed=True, held_gripper_pct=opening,
                )
                return bgr, 1., failure or {
                    "raw_luma_p90": float(high), "invalid_finger_reference": True,
                }, None
        if high < 150:
            finger = bgr[246:290, 254:340]
            level = float(np.median(finger[:, :, 1]))
            # Over B1 the dark board fills most of the field. Only use a
            # local exposure reference when both unpainted fingertips are
            # uniform, independently visible and agree on the illumination.
            # Retain raw contrast, aperture, bilateral pad and rim checks.
            if (high < 90 and high - low >= 45 and 60 <= level < 75
                    and finger.std(axis=(0, 1)).max() < 8 and is_bgr_frame_clean(bgr)):
                other = bgr[555:590, 320:400]
                white = float(np.median(other[:, :, 1]))
                if (other.std(axis=(0, 1)).max() < 8 and level <= white <= 1.2 * level
                        and 1.25 * level <= high <= 1.5 * level):
                    bgr = cv2.convertScaleAbs(bgr, alpha=81. / level)
                    low, high = np.percentile(cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY), (10, 90))
                    finger = bgr[246:290, 254:340]
                    level = float(np.median(finger[:, :, 1]))
            if (high < 90 or high - low < 45 or not 60 <= level <= 120
                    or finger.std(axis=(0, 1)).max() >= 15 or not is_bgr_frame_clean(bgr)):
                return bgr, 1., {"raw_luma_p90": float(high), "finger": level}, None
            # The moving finger can sit lower in the cast shadow than
            # the fixed reference. Normalize its illumination from a
            # second uniform white patch before testing the contact.
            moving = bgr[555:590, 320:400]
            blue, white, red = np.median(moving, axis=(0, 1)).astype(float)
            contact_gain = 1.
            uniform = moving.std(axis=(0, 1)).max() < 8
            if uniform and 68 <= white < 90:
                # F1 contact measured 84 counts on this reference. Below
                # that, contrast across the dark D1 rim falls faster than
                # finger luminance. Bound the additional shadow gain and
                # recheck each edge under all four exposure perturbations.
                contact_gain = min(1.5, 90. / white * max(1., 84. / white) ** 2)
            # At lift the camera can swing from cool to warm in two
            # exposures. Use the unpainted moving finger as a neutral
            # reference, independent of the rubber and the pawn silhouette.
            balanced = bgr
            if (uniform and 84 <= white <= 120 and .9 * white <= blue <= 1.2 * white
                    and .9 * white <= red <= 1.1 * white):
                balanced = cv2.transform(bgr, np.diag([
                    np.clip(white / blue, 1., 1.10), 1., np.clip(white / red, 1., 1.06),
                ]))
            contact_frame = cv2.convertScaleAbs(balanced, alpha=contact_gain)
            # Use the same measured reference for every color probe.
            bright_finger = level >= 75
            # Only for stationary lift re-observation. Lock the unperturbed
            # neutral reference across probes so +7% remains a real challenge.
            dark_limit = 34.
            if (raw_white is not None and uniform and raw_white.std(axis=(0, 1)).max() < 8
                    and .9 * white <= blue <= 1.2 * white and .9 * white <= red <= 1.1 * white):
                dark_limit *= float(np.clip(np.median(raw_white[:, :, 1]) / 95., 1., 1.12))
            jaws, info = _shadow_contacts(
                contact_frame,
                cal,
                bright_finger=bright_finger,
                dark_limit=dark_limit,
                allow_neutral_pads=neutral_aperture_ok,
            )
            if jaws is None:
                return bgr, 1., info, None
            for scale in ((1., 1., .975), (1., 1., 1.025), (.94,) * 3, (1.07,) * 3):
                probe, detail = _shadow_contacts(
                    cv2.transform(balanced, np.diag(scale) * contact_gain),
                    cal,
                    bright_finger=bright_finger,
                    dark_limit=dark_limit,
                    allow_neutral_pads=neutral_aperture_ok,
                )
                if probe is not None and abs(probe["gap_px"] - jaws["gap_px"]) > 10:
                    return bgr, 1., {**info, "gap_px": jaws["gap_px"], "probe_gap_px": probe["gap_px"],
                                      "probe_scale": scale}, None
                if probe is None:
                    return bgr, 1., {**info, "probe": detail, "probe_scale": scale}, None
            gain = min(3., 182. / level)
            # Use the open-camera white reference for cool daylight.
            # No gain selection based on the observed rim or grip score.
            white_target = 212. if _daylight_contact_reference(bgr) else 182.
            curve = np.clip(white_target * (np.arange(256) * gain / 182.) ** .9, 0, 255).astype(np.uint8)
            gain *= white_target / 182.
            sample = cv2.LUT(bgr, curve)
            jaws["vv"] = sample.max(axis=2)
            rim_failure = _held_pawn_rim_failure(
                sample, cal, contacts=jaws, held_gripper_pct=opening
            )
            if rim_failure is not None:
                return bgr, gain, {**info, **rim_failure}, None
            jaws["dark_limit"] = dark_limit
            return sample, gain, None, jaws
    sample, gain, failure = _wrist_sample(
        _wrist_white_reference(bgr, cal, closed=True),
        cal,
        closed=True,
        held_gripper_pct=opening,
    )
    return sample, gain, failure, None


def detect_pink_jaw_pads(
    bgr: np.ndarray,
    *,
    min_area_px: int = 2000,
    open_jaws_only: bool = False,
) -> dict[str, Any]:
    """Detect the pink rubber jaw bands (fixed top jaw, moving bottom jaw) in wrist camera view.

    Uses ``R > 1.24*G`` and ``B >= 0.92*G`` (magenta-pink) which cleanly separates the rubber
    bands from warm mahogany pawns and walnut squares (where ``G > B``).
    """
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    vv = hsv[:, :, 2]
    pink = _pink_pixels(bgr, hsv, 115).astype(np.uint8)
    v_max_band = 400 if open_jaws_only else min(h_img, 670)
    pink[:200, :] = 0
    pink[v_max_band:, :] = 0
    pink[:, :300] = 0
    pink[:, min(w_img, 560) :] = 0
    pink_mask = cv2.morphologyEx(pink * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    pink_mask = cv2.morphologyEx(pink_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    nl, _, st, ce = cv2.connectedComponentsWithStats(pink_mask)
    comps: list[dict[str, Any]] = []
    for i in range(1, nl):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < int(min_area_px):
            continue
        x0, y0 = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
        bw, bh = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        comps.append(
            {
                "area": area,
                "cx": float(ce[i][0]),
                "cy": float(ce[i][1]),
                "x0": x0,
                "x1": x0 + bw,
                "y0": y0,
                "y1": y0 + bh,
            }
        )

    if not comps:
        return {"ok": False, "fixed": None, "moving": None, "gap_px": 0.0, "pink_mask": pink_mask, "vv": vv}

    if open_jaws_only:
        fixed = max(comps, key=lambda c: c["area"])
        return {"ok": True, "fixed": fixed, "moving": None, "gap_px": 0.0, "pink_mask": pink_mask, "vv": vv}

    if len(comps) == 1:
        # Single merged pad => jaws are closed tightly touching each other (empty).
        return {
            "ok": True,
            "fixed": comps[0],
            "moving": None,
            "gap_px": 0.0,
            "touching": True,
            "pink_mask": pink_mask,
            "vv": vv,
        }

    top_c = [c for c in comps if c["cy"] < 395.0]
    bot_c = [c for c in comps if c["cy"] >= 395.0]
    if not top_c or not bot_c:
        return {
            "ok": True,
            "fixed": max(comps, key=lambda c: c["area"]),
            "moving": None,
            "gap_px": 0.0,
            "touching": True,
            "pink_mask": pink_mask,
            "vv": vv,
        }

    fixed = max(top_c, key=lambda c: c["area"])
    moving = max(bot_c, key=lambda c: c["area"])
    gap_px = float(max(0.0, moving["y0"] - fixed["y1"]))
    return {
        "ok": True,
        "fixed": fixed,
        "moving": moving,
        "gap_px": gap_px,
        "touching": gap_px < 1.0,
        "pink_mask": pink_mask,
        "vv": vv,
    }


def _parabolic_subpx_1d(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-6:
        return float(idx)
    return float(idx) + max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))


def _isolate_open_fixed_jaw_mask(
    bgr: np.ndarray,
    jaws: Mapping[str, Any],
    *,
    min_area_px: int,
) -> tuple[np.ndarray, int, int, np.ndarray, tuple[int, int] | None]:
    """Separate the open fixed pink rubber jaw pad from warm walnut wood bleed.

    On Rank 1 (e.g. D1), the reddish-brown walnut board border and adjacent dark tiles can
    satisfy the broad pink predicate and merge with the fixed jaw component up to ``x=560,
    y=400``. Tightening magenta chroma separates the rubber pad so the jaw-occlusion mask
    cannot overwrite the standing pawn head.
    """
    h_img, w_img = bgr.shape[:2]
    fixed_loose = jaws["fixed"]
    pm_loose: np.ndarray = jaws["pink_mask"]

    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss = hsv[:, :, 0], hsv[:, :, 1]

    strict_raw = (
        (r > 1.28 * g)
        & ((r - g) >= 34.0)
        & (b >= 1.02 * g)
        & (r >= 125.0)
        & (ss >= 45)
        & ((hh >= 150) | (hh <= 4))
    ).astype(np.uint8)
    strict_raw[:200, :] = 0
    strict_raw[min(h_img, 400) :, :] = 0
    strict_raw[:, :300] = 0
    strict_raw[:, min(w_img, 540) :] = 0
    strict_pm = cv2.morphologyEx(strict_raw * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    strict_pm = cv2.morphologyEx(strict_pm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    nl_s, labels_s, st_s, _ = cv2.connectedComponentsWithStats(strict_pm)
    s_comps = [
        (int(st_s[i, cv2.CC_STAT_AREA]), i)
        for i in range(1, nl_s)
        if int(st_s[i, cv2.CC_STAT_AREA]) >= int(min_area_px)
    ]
    if not s_comps:
        return pm_loose, int(fixed_loose["x1"]), int(fixed_loose["y1"]), pm_loose, None

    _, best_si = max(s_comps)
    sx0 = int(st_s[best_si, cv2.CC_STAT_LEFT])
    sy0 = int(st_s[best_si, cv2.CC_STAT_TOP])
    sx1 = sx0 + int(st_s[best_si, cv2.CC_STAT_WIDTH])
    sy1 = sy0 + int(st_s[best_si, cv2.CC_STAT_HEIGHT])
    strict_core = labels_s == best_si
    strict_mask = np.where(strict_core, np.uint8(255), np.uint8(0))

    # Bound the loose mask to the strict rubber pad's right/upper extent to strip walnut bleed
    # while retaining shaded pad pixels on the lower-left jaw underside.
    pm_clean = pm_loose.copy()
    pm_clean[:, min(w_img, sx1 + 6) :] = 0
    if sy0 > 215:
        pm_clean[: sy0 - 8, sx0:] = 0

    nl_c, labels_c, st_c, _ = cv2.connectedComponentsWithStats(pm_clean)
    best_ci: int | None = None
    best_ov = 0
    for i in range(1, nl_c):
        ov = int(np.count_nonzero(strict_core & (labels_c == i)))
        if ov > best_ov:
            best_ov = ov
            best_ci = i

    if best_ci is not None and int(st_c[best_ci, cv2.CC_STAT_AREA]) >= int(min_area_px):
        pm_eff = np.where(labels_c == best_ci, np.uint8(255), np.uint8(0))
        fx1 = int(st_c[best_ci, cv2.CC_STAT_LEFT]) + int(st_c[best_ci, cv2.CC_STAT_WIDTH])
        fy1 = min(
            int(st_c[best_ci, cv2.CC_STAT_TOP]) + int(st_c[best_ci, cv2.CC_STAT_HEIGHT]),
            sy1 + 26,
        )
    else:
        pm_eff = strict_mask
        fx1, fy1 = sx1, sy1

    return pm_eff, fx1, fy1, strict_mask, (sx1, sy1)


def _fit_circle_huber_irls(
    px: np.ndarray,
    py: np.ndarray,
    weights: np.ndarray,
    *,
    u0: float,
    v0: float,
    r0: float,
    r_lo: float,
    r_hi: float,
    max_shift: float = 18.0,
) -> tuple[float, float, float, np.ndarray]:
    """Fast pure-NumPy Huber IRLS geometric circle fit for subpixel pawn-head edge validation."""
    cx, cy, rr = float(u0), float(v0), float(r0)
    base_w = np.asarray(weights, dtype=np.float64)
    for _ in range(10):
        dx = px - cx
        dy = py - cy
        dist = np.hypot(dx, dy) + 1e-9
        res = dist - rr
        abs_r = np.abs(res)
        hw = np.where(abs_r <= 1.5, 1.0, 1.5 / (abs_r + 1e-9))
        wt = base_w * hw
        jac = np.column_stack([-dx / dist, -dy / dist, -np.ones_like(dist)])
        jw = jac * wt[:, None]
        hess = jw.T @ jac + np.diag([1e-4, 1e-4, 1e-4])
        grad = jw.T @ res
        try:
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        cx = float(np.clip(cx + step[0], u0 - max_shift, u0 + max_shift))
        cy = float(np.clip(cy + step[1], v0 - max_shift, v0 + max_shift))
        rr = float(np.clip(rr + step[2], r_lo, r_hi))
        if float(np.linalg.norm(step)) < 1e-3:
            break
    raw_res = np.abs(np.hypot(px - cx, py - cy) - rr)
    return cx, cy, rr, raw_res


def _fit_preclose_head_edge(
    bgr: np.ndarray,
    *,
    u_seed: float,
    v_seed: float,
    fk_z_mm: float = 40.0,
    jaw_excl: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Fit the pawn head's dark-to-light outer boundary arc (excluding neck and specular glare)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 1.0)
    h_img, w_img = gray.shape
    r_nom = max(33.0, min(45.0, 42.5 - 0.35 * (float(fk_z_mm) - 40.0)))
    angles_deg = np.arange(72.0, 289.0, 3.0)
    angles = np.deg2rad(angles_deg)
    ca, sa = np.cos(angles), np.sin(angles)
    radii = np.arange(14.0, 58.0, 0.5, dtype=np.float32)

    u_c, v_c, r_c = float(u_seed), float(v_seed), float(r_nom)
    raw_r: np.ndarray | None = None
    pa_l: list[float] = []
    px_l: list[float] = []

    for it in range(2):
        xs = (u_c + ca[:, None] * radii[None, :]).astype(np.float32)
        ys = (v_c + sa[:, None] * radii[None, :]).astype(np.float32)
        prof = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dprof = np.gradient(prof, 0.5, axis=1)
        win = 10.0 if it == 0 else 6.0
        i_lo = int((max(24.0, r_nom - win) - radii[0]) / 0.5)
        i_hi = int((min(52.0, r_nom + win) - radii[0]) / 0.5)

        px_l, py_l, pw_l, pa_l = [], [], [], []
        for i in range(len(angles)):
            seg = dprof[i, i_lo:i_hi]
            best_pk: int | None = None
            best_sc = 0.0
            for j in range(1, len(seg) - 1):
                gv = float(seg[j])
                if gv < 2.2 or gv < float(seg[j - 1]) or gv < float(seg[j + 1]):
                    continue
                pk = i_lo + j
                in_b = prof[i, max(0, pk - 10) : max(1, pk - 2)]
                ex_b = prof[i, min(len(radii) - 1, pk + 3) : min(len(radii), pk + 10)]
                if in_b.size == 0 or ex_b.size == 0:
                    continue
                in_m = float(np.median(in_b))
                ex_m = float(np.median(ex_b))
                if in_m > 98.0 or (ex_m - in_m) < 12.0:
                    continue
                rc = float(radii[pk])
                if jaw_excl is not None:
                    tx = int(round(u_c + float(ca[i]) * rc))
                    ty = int(round(v_c + float(sa[i]) * rc))
                    if 0 <= ty < h_img and 0 <= tx < w_img and jaw_excl[ty, tx] > 0:
                        continue
                sc = gv * min(1.5, (ex_m - in_m) / 25.0) * math.exp(-0.5 * ((rc - r_nom) / 9.0) ** 2)
                if sc > best_sc:
                    best_sc = sc
                    best_pk = pk
            if best_pk is None:
                continue
            dr_s = 0.0
            if 1 <= best_pk < len(radii) - 1:
                y0, y1, y2 = float(dprof[i, best_pk - 1]), float(dprof[i, best_pk]), float(dprof[i, best_pk + 1])
                den = y0 - 2.0 * y1 + y2
                if abs(den) > 1e-6:
                    dr_s = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)) * 0.5
            rh = float(radii[best_pk]) + dr_s
            px_l.append(u_c + float(ca[i]) * rh)
            py_l.append(v_c + float(sa[i]) * rh)
            pw_l.append(min(float(dprof[i, best_pk]), 25.0))
            pa_l.append(float(angles_deg[i]))

        if len(px_l) < 15:
            return None
        pxa = np.asarray(px_l, dtype=np.float64)
        pya = np.asarray(py_l, dtype=np.float64)
        wa = np.asarray(pw_l, dtype=np.float64)
        u_c, v_c, r_c, raw_r = _fit_circle_huber_irls(
            pxa, pya, wa, u0=u_c, v0=v_c, r0=r_c, r_lo=r_nom - 7.5, r_hi=r_nom + 6.0
        )

    assert raw_r is not None
    inl = raw_r < 1.8
    span = float(np.ptp(np.asarray(pa_l)[inl])) if inl.any() else 0.0
    mad = float(np.median(raw_r))
    return {
        "ok": bool(int(inl.sum()) >= 18 and span >= 120.0 and mad < 2.5),
        "u": round(u_c, 2),
        "v": round(v_c, 2),
        "r": round(r_c, 2),
        "mad": round(mad, 3),
        "inliers": int(inl.sum()),
        "points": len(px_l),
        "span_deg": round(span, 1),
    }


def _analyze_preclose_frame_clean(
    bgr: np.ndarray,
    *,
    fk_z_mm: float = 40.0,
    cal: WristCalibration | None = None,
    jaw_yaw_deg: float = 0.0,
) -> WristAlignmentResult:
    """Measure pre-close alignment on a frame whose raw camera input already passed tear checks."""
    c = cal if cal is not None else load_wrist_calibration()
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] < 240 or bgr.shape[1] < 320:
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="torn_or_invalid_frame")

    h_img, w_img = bgr.shape[:2]
    jaw_detector = "pink_pad"
    jaws = detect_pink_jaw_pads(bgr, min_area_px=c.min_jaw_pad_area_px, open_jaws_only=True)
    if jaws["ok"] and jaws["fixed"] is not None:
        fixed = jaws["fixed"]
        vv = jaws["vv"]
        pm_eff, fx1, fy1, strict_mask, strict_tip = _isolate_open_fixed_jaw_mask(
            bgr, jaws, min_area_px=c.min_jaw_pad_area_px
        )
    else:
        fixed = None
        vv = None
        pm_eff = np.zeros((h_img, w_img), dtype=np.uint8)
        fx1 = fy1 = 0
        strict_mask = pm_eff
        strict_tip = None

    # The loose mask alone also fires on the wooden border with no jaw in view.
    # Also recover neutral white-jaw + black-silicone-pad frames when pink bands are absent
    # or when walnut border bleed places a spurious strict_tip well above the silicone pad.
    if strict_tip is None or strict_tip[1] < 335:
        neutral = _detect_neutral_open_fixed_jaw(bgr, _check_clean=False)
        if neutral is not None:
            fx1, fy1 = int(neutral["fx1"]), int(neutral["fy1"])
            strict_tip = (fx1, fy1)
            vv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
            pm_eff = np.zeros((h_img, w_img), dtype=np.uint8)
            strict_mask = pm_eff
            fixed = {"x1": fx1, "y1": fy1}
            jaw_detector = "neutral_pad"
    if strict_tip is None or fixed is None or vv is None:
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="fixed_jaw_not_detected")

    v_clean = vv.astype(np.float32).copy()
    v_clean[pm_eff > 0] = 165.0
    v_clean[: min(h_img, fy1 + 4), : min(w_img, fx1 + 10)] = 175.0

    dz = float(fk_z_mm) - c.pre_fk_z_ref_mm
    u_exp = c.pre_u_head_0 + c.pre_ku_dz_px_per_mm * dz
    v_exp = c.pre_v_head_0 + c.pre_kv_dz_px_per_mm * dz

    k, ox, oy = _preclose_pawn_kernel(c.pre_kernel_scale)
    kh, kw = k.shape

    u_lo = max(ox, max(455, int(round(u_exp - c.pre_search_half_u_px))))
    u_hi = min(w_img - (kw - ox) - 1, min(660, int(round(u_exp + c.pre_search_half_u_px))))
    v_lo = max(oy, max(330, int(round(v_exp - c.pre_search_half_v_px))))
    v_hi = min(h_img - (kh - oy) - 1, min(535, int(round(v_exp + c.pre_search_half_v_px))))
    if u_hi <= u_lo + 4 or v_hi <= v_lo + 4:
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="search_roi_out_of_bounds")

    patch = v_clean[v_lo - oy : v_hi + (kh - oy), u_lo - ox : u_hi + (kw - ox)]
    res = cv2.matchTemplate(patch, k, cv2.TM_CCOEFF_NORMED)

    # Gate darkness on raw V with only the true pink pad + strict jaw arm masked so a loose
    # bounding box cannot punch a bright cliff across a nearby pawn head.
    v_head_chk = vv.astype(np.float32).copy()
    v_head_chk[strict_mask > 0] = 165.0
    if strict_tip is not None:
        v_head_chk[: min(h_img, strict_tip[1]), : min(w_img, strict_tip[0])] = 175.0
    head_v = cv2.blur(v_head_chk[v_lo : v_hi + 1, u_lo : u_hi + 1], (25, 25))
    res_g = np.where(head_v < 98.0, res, -1.0)
    _, mv, _, ml = cv2.minMaxLoc(res_g)
    score = float(mv)
    if score < c.pre_min_match_score:
        return WristAlignmentResult(
            ok=False,
            pawn_detected=False,
            score=round(score, 3),
            fk_z_mm=round(float(fk_z_mm), 2),
            occluded=True,
            reason=f"low_preclose_match_score:{score:.3f}",
        )

    px, py = int(ml[0]), int(ml[1])
    dx = 0.0
    dy = 0.0
    if 1 <= px < res.shape[1] - 1:
        d0 = float(res[py, px - 1] - 2.0 * res[py, px] + res[py, px + 1])
        if abs(d0) > 1e-6:
            dx = max(-0.5, min(0.5, 0.5 * float(res[py, px - 1] - res[py, px + 1]) / d0))
    if 1 <= py < res.shape[0] - 1:
        d0 = float(res[py - 1, px] - 2.0 * res[py, px] + res[py + 1, px])
        if abs(d0) > 1e-6:
            dy = max(-0.5, min(0.5, 0.5 * float(res[py - 1, px] - res[py + 1, px]) / d0))

    u_head = float(u_lo + px + dx)
    v_head = float(v_lo + py + dy)

    jaw_excl = np.zeros((h_img, w_img), dtype=np.uint8)
    jx_e = strict_tip[0] if strict_tip is not None else fx1
    jy_e = strict_tip[1] if strict_tip is not None else fy1
    jaw_excl[: min(h_img, jy_e + 6), : min(w_img, jx_e + 6)] = 255
    edge_fit = _fit_preclose_head_edge(
        bgr,
        u_seed=u_head + max(0.0, 1.3 * dz),
        v_seed=v_head,
        fk_z_mm=fk_z_mm,
        jaw_excl=jaw_excl,
    )

    # Positive arm_df_err means arm is at +file relative to pawn (so correction is -arm_df_err).
    arm_df_grip = (u_head - u_exp) / c.pre_ku_df_px_per_mm
    arm_dr_grip = (v_head - v_exp) / c.pre_kv_dr_px_per_mm
    arm_df_board, arm_dr_board = _rotate_2d_deg(arm_df_grip, arm_dr_grip, jaw_yaw_deg)

    # When the head is hidden, the body can score well several millimeters away.
    # Do not promote an uncorroborated outlier to a valid single-frame detection.
    if (edge_fit is None or not edge_fit["ok"]) and math.hypot(
        arm_df_board, arm_dr_board
    ) > c.pre_max_correction_mm:
        return WristAlignmentResult(
            ok=False, pawn_detected=False, occluded=True, reason="preclose_head_unconfirmed"
        )

    # Uncertainty combines calibration RMSE with match-score penalty.
    score_pen = max(0.0, (0.60 - score) * 2.5)
    unc_mm = float(math.hypot(c.pre_rmse_file_mm, c.pre_rmse_rank_mm) + score_pen)

    diag: dict[str, Any] = {
        "u_exp": round(u_exp, 2),
        "v_exp": round(v_exp, 2),
        "fixed_jaw_tip": [fx1, fy1],
        "raw_jaw_tip": [int(fixed["x1"]), int(fixed["y1"])],
        "jaw_yaw_deg": round(float(jaw_yaw_deg), 2),
        "jaw_detector": jaw_detector,
    }
    if strict_tip is not None:
        diag["strict_jaw_tip"] = [strict_tip[0], strict_tip[1]]
    if edge_fit is not None:
        diag["edge_head"] = edge_fit

    return WristAlignmentResult(
        ok=True,
        pawn_detected=True,
        df_err_mm=round(arm_df_board, 3),
        dr_err_mm=round(arm_dr_board, 3),
        uncertainty_mm=round(unc_mm, 3),
        score=round(score, 3),
        u_head=round(u_head, 2),
        v_head=round(v_head, 2),
        fk_z_mm=round(float(fk_z_mm), 2),
        occluded=False,
        reason="preclose_pawn_aligned",
        diagnostics=diag,
    )


def analyze_preclose_frame(
    bgr: np.ndarray,
    *,
    fk_z_mm: float = 40.0,
    cal: WristCalibration | None = None,
    jaw_yaw_deg: float = 0.0,
) -> WristAlignmentResult:
    """Measure arm-vs-pawn alignment at pre-close working height (z=48mm, open jaws).

    Returns ``df_err_mm`` / ``dr_err_mm`` representing the arm's offset relative to the pawn
    (i.e. the correction to ADD to the arm target is ``(-df_err_mm, -dr_err_mm)``).
    """
    if not is_bgr_frame_clean(bgr):
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="torn_or_invalid_frame")
    return _analyze_preclose_frame_clean(bgr, fk_z_mm=fk_z_mm, cal=cal, jaw_yaw_deg=jaw_yaw_deg)


def analyze_grasp_verify_frame(
    bgr: np.ndarray,
    *,
    cal: WristCalibration | None = None,
    _contacts: dict | None = None,
) -> WristGraspVerification:
    """Verify whether a pawn is visually held between the two pink jaw pads after lift."""
    c = cal if cal is not None else load_wrist_calibration()
    # Shadow contacts were measured on a clean native exposure. The
    # amplified copy is for metrology only, not a new camera frame.
    if _contacts is None and not is_bgr_frame_clean(bgr):
        res = WristGraspVerification(ok=False, held=False, reason="torn_or_invalid_frame")
        res.diagnostics["failure_classification"] = classify_wrist_failure(res, cal=c)
        return res

    h_img, w_img = bgr.shape[:2]
    jaws = _contacts or detect_pink_jaw_pads(bgr, min_area_px=c.min_jaw_pad_area_px, open_jaws_only=False)
    if not jaws["ok"]:
        res = WristGraspVerification(ok=False, held=False, reason="jaws_not_detected")
        res.diagnostics["failure_classification"] = classify_wrist_failure(res, cal=c)
        return res

    fixed = jaws["fixed"]
    moving = jaws["moving"]
    gap_px = float(jaws["gap_px"])
    if moving is None or jaws.get("touching") or gap_px < c.min_jaw_gap_px:
        res = WristGraspVerification(
            ok=True,
            held=False,
            grip_type="none",
            gap_px=round(gap_px, 1),
            reason="jaws_touching_empty",
            diagnostics={"fixed": fixed, "moving": moving},
        )
        res.diagnostics["failure_classification"] = classify_wrist_failure(res, cal=c)
        return res

    vv = jaws["vv"]
    v_in0 = min(h_img - 10, int(fixed["y1"] + 6))
    v_in1 = max(v_in0 + 8, int(moving["y0"] - 6))
    pinch_v = vv[v_in0:v_in1, 355 : min(w_img, 495)]
    p25 = float(np.percentile(pinch_v, 25))
    p50 = float(np.percentile(pinch_v, 50))
    if p25 > c.max_pinch_p25_v:
        res = WristGraspVerification(
            ok=True,
            held=False,
            grip_type="none",
            gap_px=round(gap_px, 1),
            pinch_p25_v=round(p25, 1),
            reason=f"empty_pinch_corridor_p25={p25:.1f}",
            diagnostics={"p50": round(p50, 1)},
        )
        res.diagnostics["failure_classification"] = classify_wrist_failure(res, cal=c)
        return res

    grip_type = "plinth" if gap_px >= c.plinth_min_gap_px else "waist"
    return WristGraspVerification(
        ok=True,
        held=True,
        grip_type=grip_type,
        gap_px=round(gap_px, 1),
        pinch_p25_v=round(p25, 1),
        reason=f"pawn_held_{grip_type}",
        diagnostics={
            "p50": round(p50, 1),
            "fixed_cy": round(fixed["cy"], 1),
            "moving_cy": round(moving["cy"], 1),
        },
    )


def analyze_held_pawn_frame(
    bgr: np.ndarray,
    *,
    cal: WristCalibration | None = None,
    _contacts: dict | None = None,
    held_gripper_pct: float | None = None,
    jaw_yaw_deg: float = 0.0,
    max_comp_mm: float = 10.0,
) -> WristInHandOffset:
    """Estimate held pawn base offset ``(held_df_mm, held_dr_mm)`` relative to gripper pinch.

    Uses border-cancelling Sobel gradients on the circular base plinth so checkerboard tile edges
    cancel out, and explicitly flags background/shadow occlusion when right-edge contrast is weak
    or dark background clutter touches the rim.
    """
    c = cal if cal is not None else load_wrist_calibration()
    gv = analyze_grasp_verify_frame(bgr, cal=c, _contacts=_contacts)
    if not gv.ok:
        return WristInHandOffset(ok=False, pawn_detected=False, occluded=True, reason=gv.reason)
    if not gv.held:
        return WristInHandOffset(ok=True, pawn_detected=False, grip_type="none", reason=gv.reason)

    h_img, w_img = bgr.shape[:2]
    jaws = _contacts or detect_pink_jaw_pads(bgr, min_area_px=c.min_jaw_pad_area_px, open_jaws_only=False)
    fixed, moving = jaws["fixed"], jaws["moving"]
    assert fixed is not None and moving is not None
    gap_px = float(jaws["gap_px"])
    vv = jaws["vv"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    is_waist = (gv.grip_type == "waist") or (
        held_gripper_pct is not None and float(held_gripper_pct) < 5.0
    )
    grip_type = "waist" if is_waist else "plinth"

    v_c = int(round(0.5 * (fixed["y1"] + moving["y0"])))
    half_h = min(45, max(22, int(round(gap_px * 0.36))))
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx_full = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gx_in = np.mean(gx_full[max(0, v_c - half_h) : min(h_img, v_c + half_h), :], axis=0)
    ab_lo, ab_hi = max(0, v_c - 155), max(10, v_c - 105)
    bl_lo, bl_hi = min(h_img - 10, v_c + 105), min(h_img, v_c + 155)
    gx_bg = 0.5 * (np.mean(gx_full[ab_lo:ab_hi, :], axis=0) + np.mean(gx_full[bl_lo:bl_hi, :], axis=0))
    gx_net = gx_in - 0.85 * gx_bg

    if not is_waist:
        s_lo, s_hi = 510, min(w_img - 5, 660)
    else:
        s_lo, s_hi = 540, min(w_img - 5, 700)

    idx_edge = s_lo + int(np.argmax(gx_net[s_lo:s_hi]))
    edge_gx = float(gx_net[idx_edge])
    u_edge = _parabolic_subpx_1d(gx_net, idx_edge)

    r_u0 = min(w_img - 2, int(round(u_edge)) + 10)
    r_u1 = min(w_img, int(round(u_edge)) + 48)
    right_strip = vv[max(0, v_c - 30) : min(h_img, v_c + 30), r_u0:r_u1]
    right_bg_v = float(np.median(right_strip)) if right_strip.size > 0 else 0.0

    # Background/shadow occlusion check: dark square shadow or standing background pawn behind rim.
    occluded = bool(edge_gx < c.held_min_edge_gx or right_bg_v < c.held_min_right_bg_v)

    gy_full = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    u_b0 = max(380, int(round(u_edge)) - 70)
    u_b1 = max(u_b0 + 15, int(round(u_edge)) - 15)
    gy_prof = np.mean(gy_full[:, u_b0:u_b1], axis=1)
    t_lo, t_hi = max(180, v_c - 105), max(200, v_c - 20)
    b_lo, b_hi = min(h_img - 25, v_c + 20), min(h_img - 5, v_c + 105)
    if _contacts is not None:
        # Beyond the silhouette a checker boundary can be much sharper
        # than the plinth. Search around the first exit from the dark
        # interior in each direction, never a more distant board stripe.
        levels = np.mean(blur[:, u_b0:u_b1], axis=1)
        boundary = np.median(levels[v_c - 15:v_c + 15]) + c.held_min_edge_gx
        above = np.flatnonzero(levels[t_lo:t_hi] >= boundary)
        below = np.flatnonzero(levels[b_lo:b_hi] >= boundary)
        if not above.size or not below.size:
            return WristInHandOffset(ok=False, pawn_detected=True, occluded=True, reason="incomplete_rim")
        upper, lower = t_lo + int(above[-1]), b_lo + int(below[0])
        t_lo, t_hi = max(t_lo, upper - 16), min(t_hi, upper + 16)
        b_lo, b_hi = max(b_lo, lower - 16), min(b_hi, lower + 16)
    idx_top = t_lo + int(np.argmin(gy_prof[t_lo:t_hi]))
    idx_bot = b_lo + int(np.argmax(gy_prof[b_lo:b_hi]))
    v_top = _parabolic_subpx_1d(gy_prof, idx_top)
    v_bot = _parabolic_subpx_1d(gy_prof, idx_bot)
    v_base = 0.5 * (v_top + v_bot)
    D_base = float(v_bot - v_top)

    if not is_waist:
        # Plinth grip: u_edge gives file offset relative to gripper (u_edge < u_0 => +file).
        df_grip = -(u_edge - c.held_u_edge_0_plinth) / c.held_su_px_per_mm
        dr_grip = max(-3.0, min(3.0, (v_base - c.held_v_base_0_plinth) / c.held_sv_px_per_mm))
        place_z_adj = 0.0
    else:
        # Waist grip: verified on ground-truth B1->E2 (-6.85 mm) that the unified u_edge_0
        # tracks file offset to 0.43 mm while damped v_base tracks rank shift to 0.12 mm.
        dz_hang_mm = max(0.0, (u_edge - c.held_u_edge_0_plinth) / c.held_waist_hang_px_per_mm)
        place_z_adj = min(c.held_waist_place_z_lift_max_mm, c.held_waist_place_z_lift_gain * dz_hang_mm)
        df_grip = -(u_edge - c.held_u_edge_0_waist) / c.held_su_px_per_mm
        dr_from_v = (v_base - c.held_v_base_0_plinth) / c.held_sv_px_per_mm
        dr_grip = max(-4.0, min(2.0, c.held_waist_rank_gain * dr_from_v))

    df_board, dr_board = _rotate_2d_deg(df_grip, dr_grip, jaw_yaw_deg)

    # Sanity check diameter (real Ø18.2 mm base plinth spans ~120..180 px on pink pads;
    # crisp black-silicone neutral-pad silhouettes measure down to ~92-93 px).
    is_neutral = isinstance(_contacts, Mapping) and _contacts.get("pad_mode") == "neutral"
    min_diam = c.neutral_min_rim_diameter_px if is_neutral else 95.0
    diam_bad = D_base < min_diam or D_base > 205.0
    if diam_bad:
        occluded = True

    clamped = abs(df_board) > max_comp_mm or abs(dr_board) > max_comp_mm
    df_out = max(-max_comp_mm, min(max_comp_mm, df_board))
    dr_out = max(-max_comp_mm, min(max_comp_mm, dr_board))

    gx_pen = max(0.0, (55.0 - edge_gx) * 0.025)
    unc_mm = float(c.held_rmse_file_mm + gx_pen + (0.6 if is_waist else 0.0) + (3.0 if occluded else 0.0))

    reason = (
        "occluded_or_low_contrast_rim"
        if occluded
        else f"wrist_held_offset_{grip_type}"
    )
    return WristInHandOffset(
        ok=not occluded,
        pawn_detected=True,
        grip_type=grip_type,
        held_df_mm=round(df_out, 3),
        held_dr_mm=round(dr_out, 3),
        place_z_adjust_mm=round(place_z_adj, 3),
        uncertainty_mm=round(unc_mm, 3),
        clamped=clamped,
        occluded=occluded,
        u_edge=round(u_edge, 2),
        v_base=round(v_base, 2),
        D_base_px=round(D_base, 2),
        edge_gx=round(edge_gx, 1),
        right_bg_v=round(right_bg_v, 1),
        reason=reason,
        diagnostics={
            "gap_px": round(gap_px, 1),
            "fixed_cy": round(fixed["cy"], 1),
            "moving_cy": round(moving["cy"], 1),
            "jaw_yaw_deg": round(float(jaw_yaw_deg), 2),
            "diam_bad": diam_bad,
        },
    )


def _signed_jaw_yaw_board_deg(pose_deg: Mapping[str, float], board_cal: Any | None) -> float:
    """Compute signed yaw angle (deg) of the jaw hinge axis relative to board +file axis."""
    try:
        from . import chess_transfer

        active_board = board_cal if board_cal is not None else chess_transfer.load_board_calibration()
        ctx = chess_transfer._ik_context()
        with chess_transfer._IK_LOCK:
            chess_transfer._forward_pose_locked(
                ctx,
                pose_deg,
                active_board,
                model_pct=active_board.gripper_model["pinch_ref_model_pct"],
            )
            jaw_xy = ctx["data"].xaxis[ctx["jaw_joint_id"]][:2].copy()
        file_xy = active_board.file_axis_world[:2].copy()
        rank_xy = active_board.rank_axis_world[:2].copy()
        jn = float(np.linalg.norm(jaw_xy))
        if jn <= 1e-9:
            return 0.0
        j_hat = jaw_xy / jn
        return math.degrees(math.atan2(float(np.dot(j_hat, rank_xy)), float(np.dot(j_hat, file_xy))))
    except Exception:
        return 0.0


def _contradictory_light(detail: Mapping[str, Any]) -> bool:
    return any("gap_px" in key or key == "shadow_rim" for key in detail) or (
        isinstance(detail.get("probe"), Mapping) and _contradictory_light(detail["probe"])
    )


WRIST_FAILURE_CATEGORIES: tuple[str, ...] = (
    "ok",
    "tearing",
    "drift_or_stale",
    "blur",
    "saturation",
    "empty_jaws",
    "grip_loss",
    "occlusion",
    "glare_or_cast",
    "finger_nonuniform",
    "uneven_finger_illumination",
    "gap_disagreement",
    "low_light",
    "unavailable",
)


MAX_INTER_FINGER_CHROMA_PTP: float = 0.085
MAX_INTER_FINGER_CHROMA_PTP_SUNLIT: float = 0.045


def _bright_unclipped_ptp_rel_limit(
    sunlit: bool,
    clipped_frac: float,
    *,
    neutral_pads: bool = True,
) -> float:
    """Avoid a discontinuous 0.22->0.07 cliff under unclipped uniform bright indoor lighting.

    Keep the strict 0.07 limit when highlights clip (genuine harsh sunlit glare,
    ``clipped_frac >= 0.01``) or on legacy pink-pad captures that fall back to direct
    pink detection, while permitting bounded oblique finger gradients up to 0.15 for
    unclipped bright ambient neutral-pad exposures (< 1% clipped). All downstream
    uniformity, chromaticity, 4-probe perturbation, pad, and rim checks remain unchanged.
    """
    if not sunlit:
        return 0.22
    if not neutral_pads or float(clipped_frac) >= 0.01:
        return 0.07
    return 0.15


def _bright_unclipped_green_max(
    sunlit: bool,
    clipped_frac: float,
    *,
    neutral_pads: bool = True,
) -> float:
    """Keep strict 210 cap when highlights clip or on pink pads; allow unclipped neutral up to 216."""
    if not sunlit:
        return 175.0
    if not neutral_pads or float(clipped_frac) >= 0.01:
        return 210.0
    return 216.0


def _bright_unclipped_sunlit_target(
    clipped_frac: float,
    *,
    neutral_pads: bool = False,
) -> float:
    """Scale unclipped bright ambient neutral-pad exposures to finger green=88 (inside 60..120).

    Keep the calibrated 100.0 target for legacy pink-pad frames and clipped sunlit glare
    (``clipped_frac >= 0.01``). For unclipped bright ambient neutral black-silicone pad
    exposures next to the white worktop (raw p90=190..220, clip < 1%), metering to 88
    preserves the calibrated dark silhouette margin under all four exposure perturbations
    while keeping non-dark objects strictly above ``dark_limit``.
    """
    if not neutral_pads or float(clipped_frac) >= 0.01:
        return 100.0
    return 88.0


def _inspect_closed_finger_reference(
    bgr: Any,
    cal: WristCalibration | None = None,
) -> dict[str, Any] | None:
    """Measure unpainted fixed/moving finger photometry and identify violated reference gates."""
    c = cal if cal is not None else load_wrist_calibration()
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or c.camera_id != "innomaker_312"
        or bgr.shape[:2] != (720, 1280)
    ):
        return None
    gray = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (10, 90))
    clipped_frac = float(np.mean(gray >= 250))
    whites = (bgr[246:290, 254:340], bgr[555:590, 320:400])
    levels = np.array([np.median(p, axis=(0, 1)) for p in whites], dtype=np.float64)
    stds = [float(p.std(axis=(0, 1)).max()) for p in whites]
    g_min = float(levels[:, 1].min())
    g_max = float(levels[:, 1].max())
    g_mean = float(levels[:, 1].mean())
    sunlit = bool(high >= 190.0 and g_min >= 175.0)
    ptp_rel_green = float(np.ptp(levels, axis=0).max() / max(g_mean, 1e-6))
    chroma_ptp = float(np.ptp(levels / np.maximum(levels[:, 1:2], 1e-6), axis=0).max())
    cast_ptp = float((np.ptp(levels, axis=1) / np.maximum(levels[:, 1], 1e-6)).max())
    ptp_rel_max = _bright_unclipped_ptp_rel_limit(sunlit, clipped_frac)
    chroma_ptp_max = MAX_INTER_FINGER_CHROMA_PTP_SUNLIT if sunlit else MAX_INTER_FINGER_CHROMA_PTP
    green_min = 175.0 if sunlit else 105.0
    green_max = 216.0 if (sunlit and clipped_frac < 0.01) else 210.0

    issues: list[str] = []
    if stds[0] >= 8.0:
        issues.append("fixed_finger_nonuniform")
    if stds[1] >= 8.0:
        issues.append("moving_finger_nonuniform")
    if chroma_ptp > chroma_ptp_max:
        issues.append("finger_chroma_mismatch")
    if cast_ptp > 0.17:
        issues.append("finger_color_cast")
    if g_min < (60.0 if high < 120.0 else green_min):
        issues.append("finger_dark_or_occluded")
    if g_max > green_max:
        issues.append("finger_overexposed")
    if ptp_rel_green > ptp_rel_max:
        issues.append("oblique_finger_gradient_exceeded")

    return {
        "raw_luma_p10": round(float(low), 1),
        "raw_luma_p90": round(float(high), 1),
        "raw_luma_contrast": round(float(high - low), 1),
        "raw_clipped_frac": round(clipped_frac, 3),
        "fixed_median_bgr": [round(float(v), 1) for v in levels[0]],
        "moving_median_bgr": [round(float(v), 1) for v in levels[1]],
        "fixed_max_std": round(stds[0], 2),
        "moving_max_std": round(stds[1], 2),
        "inter_finger_ptp_rel_green": round(ptp_rel_green, 4),
        "inter_finger_chroma_ptp": round(chroma_ptp, 4),
        "within_finger_cast_ptp": round(cast_ptp, 4),
        "sunlit": sunlit,
        "ptp_rel_limit": ptp_rel_max,
        "chroma_ptp_limit": chroma_ptp_max,
        "issues": issues,
    }


def classify_wrist_failure(
    result_or_diag: WristGraspVerification | WristInHandOffset | WristAlignmentResult | Mapping[str, Any],
    *,
    reason: str = "",
    ok: bool | None = None,
    held: bool | None = None,
    frame: Any | None = None,
    cal: WristCalibration | None = None,
) -> dict[str, Any]:
    """Classify a wrist observation failure into a structured, JSON-serializable taxonomy.

    Distinguishes tearing, drift/stale pose, blur, saturation, empty jaws / grip loss,
    rim/pad/finger occlusion, glare/cast, nonuniform finger reference, uneven/oblique
    finger illumination, exposure-probe or pre/post-lift gap disagreement, and low light.
    """
    c = cal if cal is not None else load_wrist_calibration()
    if isinstance(result_or_diag, WristGraspVerification):
        diag: Mapping[str, Any] = result_or_diag.diagnostics or {}
        eff_reason = reason or result_or_diag.reason
        eff_ok = result_or_diag.ok if ok is None else ok
        eff_held = result_or_diag.held if held is None else held
    elif isinstance(result_or_diag, WristInHandOffset):
        diag = result_or_diag.diagnostics or {}
        eff_reason = reason or result_or_diag.reason
        eff_ok = result_or_diag.ok if ok is None else ok
        eff_held = result_or_diag.pawn_detected if held is None else held
    elif isinstance(result_or_diag, WristAlignmentResult):
        diag = result_or_diag.diagnostics or {}
        eff_reason = reason or result_or_diag.reason
        eff_ok = result_or_diag.ok if ok is None else ok
        eff_held = result_or_diag.pawn_detected if held is None else held
    elif isinstance(result_or_diag, Mapping):
        diag = result_or_diag
        eff_reason = reason
        eff_ok = ok
        eff_held = held
    else:
        diag = {}
        eff_reason = reason
        eff_ok = ok
        eff_held = held

    if eff_ok is True and eff_held is True:
        return {
            "category": "ok",
            "subcategory": eff_reason or "verified",
            "contradictory": False,
            "evidence": {},
        }

    # Unwrap remeter_failure when it carries an inner light diagnostic mapping.
    remeter_failure = diag.get("remeter_failure")
    remeter_rej = diag.get("remeter_rejection") if isinstance(diag.get("remeter_rejection"), Mapping) else {}
    inner_diag: Mapping[str, Any] = (
        remeter_failure if isinstance(remeter_failure, Mapping) else diag
    )
    contradictory = bool(
        _contradictory_light(inner_diag)
        or inner_diag.get("conflicting_grips")
        or inner_diag.get("incompatible_lift_geometry")
        or inner_diag.get("detector_mismatch")
        or remeter_failure == "conflicting_grip"
    )

    frame_torn = isinstance(frame, np.ndarray) and not is_bgr_frame_clean(frame)
    finger_ref: dict[str, Any] | None = None
    if isinstance(diag.get("finger_reference"), Mapping):
        finger_ref = dict(diag["finger_reference"])
    elif isinstance(frame, np.ndarray) and not frame_torn:
        finger_ref = _inspect_closed_finger_reference(frame, c)

    def _emit(category: str, subcategory: str, *, contra: bool | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        ev: dict[str, Any] = {}
        for k in (
            "raw_luma_p90",
            "raw_luma_p10",
            "raw_clipped_frac",
            "sharpness_lap_var",
            "finger",
            "raw_fixed_px",
            "raw_moving_px",
            "contact_columns",
            "gap_px",
            "probe_gap_px",
            "color_probe_gap_px",
            "probe_gain",
            "shadow_rim",
            "rim_detector",
            "first_gap",
            "second_gap",
            "first_detector",
            "second_detector",
        ):
            if k in inner_diag and inner_diag[k] is not None:
                val = inner_diag[k]
                ev[k] = float(val) if isinstance(val, np.floating) else int(val) if isinstance(val, np.integer) else val
        if finger_ref is not None:
            ev["finger_issues"] = list(finger_ref.get("issues", []))
            ev["finger_reference"] = finger_ref
        if extra:
            ev.update(extra)
        return {
            "category": category,
            "subcategory": subcategory,
            "contradictory": contradictory if contra is None else bool(contra),
            "evidence": ev,
        }

    # 1. Frame row tearing / invalid shape
    if (
        eff_reason in ("torn_or_invalid_frame", "all_wrist_frames_torn")
        or inner_diag.get("torn_or_invalid_frame") is True
        or diag.get("torn_or_invalid_frame") is True
        or frame_torn
    ):
        sub = "all_frames_torn" if eff_reason == "all_wrist_frames_torn" else "horizontal_row_tear"
        return _emit("tearing", sub, contra=False)

    # 2. Pose mismatch, drift, stale exposure/sequence, or duplicate static pixels
    pose_detail = diag.get("pose_detail") or diag.get("pose_instability")
    if isinstance(pose_detail, Mapping):
        return _emit(
            "drift_or_stale",
            str(pose_detail.get("failure") or "pose_mismatch"),
            contra=False,
            extra={"pose_detail": dict(pose_detail)},
        )
    if isinstance(remeter_failure, str) and remeter_failure in (
        "unconfirmed_lift_pose",
        "duplicate_contact_frame",
        "duplicate_remeter_frame",
        "static_background_no_motion",
        "corridor_lock_lost",
        "moving_jaw_geometry_shift",
    ):
        sub = str(remeter_rej.get("failure") or remeter_rej.get("reason") or remeter_failure)
        return _emit("drift_or_stale", sub, contra=False, extra={"remeter_failure": remeter_failure})
    if diag.get("duplicate_frame_pixels") is True:
        return _emit("drift_or_stale", "duplicate_frame_pixels", contra=False)
    if eff_reason in ("unconfirmed_lift_pose", "pose_match_failed", "pose_skew_exceeded"):
        return _emit("drift_or_stale", eff_reason, contra=False)

    # 3. Blur / low sharpness
    if inner_diag.get("blurred") is True or (
        isinstance(inner_diag.get("sharpness_lap_var"), (int, float, np.number))
        and float(inner_diag["sharpness_lap_var"]) < 4.5
    ):
        return _emit("blur", "low_laplacian_sharpness", contra=False)

    # 4. Saturation / overexposure whiteout
    if inner_diag.get("overexposed") is True or (
        finger_ref is not None
        and (
            (finger_ref["raw_luma_p90"] >= 253.0 and finger_ref["raw_clipped_frac"] >= 0.25)
            or (finger_ref["raw_luma_p90"] >= 245.0 and finger_ref["raw_clipped_frac"] >= 0.20)
        )
    ):
        return _emit("saturation", "overexposed_whiteout", contra=False)

    # 5. Empty jaws / actual loss of grip
    if eff_reason == "jaws_touching_empty":
        return _emit("empty_jaws", "touching_pads", contra=False)
    if eff_reason.startswith("empty_pinch_corridor"):
        return _emit("empty_jaws", "empty_corridor", contra=False)
    if eff_reason in ("wrist_air_grasp_detected", "air_grasp_detected"):
        return _emit("empty_jaws", eff_reason, contra=False)
    if remeter_failure == "corridor_darkness_lost":
        return _emit("grip_loss", "corridor_darkness_lost", contra=False)
    if remeter_rej.get("reason") == "not_plinth_held":
        return _emit(
            "grip_loss",
            "not_plinth_held",
            contra=True,
            extra={"vote_reason": remeter_rej.get("vote_reason")},
        )

    has_probe_or_conflict = bool(
        any(
            k in inner_diag
            for k in (
                "probe_gap_px",
                "color_probe_gap_px",
                "probe_grip",
                "probe_gain",
                "probe",
                "conflicting_grips",
                "incompatible_lift_geometry",
                "detector_mismatch",
            )
        )
        or remeter_failure == "conflicting_grip"
    )
    if not has_probe_or_conflict:
        if inner_diag.get("contact_columns") == 0:
            return _emit("grip_loss", "no_dark_corridor_contacts", contra=False)
        if "gap_px" in inner_diag and "shadow_rim" not in inner_diag:
            return _emit("grip_loss", "slipped_gap_out_of_range", contra=True)

    # 6. Rim occlusion
    if "shadow_rim" in inner_diag or eff_reason in ("occluded_or_low_contrast_rim", "incomplete_rim"):
        rim_reason = str(inner_diag.get("shadow_rim") or eff_reason)
        return _emit("occlusion", f"rim_occlusion:{rim_reason}", contra=True)

    # 7. Gap / grip disagreement (exposure probes, color probes, inter-vote, pre-vs-post-lift)
    if diag.get("incompatible_lift_geometry") is True or remeter_rej.get("reason") in (
        "reference_gap_conflict",
        "reference_grip_type_conflict",
        "inter_vote_gap_conflict",
    ):
        sub = str(
            (diag.get("pre_lift_reference") or {}).get("conflict_reason")
            or remeter_rej.get("reason")
            or "pre_post_lift_gap_conflict"
        )
        return _emit("gap_disagreement", sub, contra=True)
    if diag.get("detector_mismatch") is True or diag.get("conflicting_grips") is True:
        sub = "detector_mismatch" if diag.get("detector_mismatch") else "inter_vote_gap_conflict"
        return _emit("gap_disagreement", sub, contra=True)
    if "color_probe_gap_px" in inner_diag:
        return _emit("gap_disagreement", "color_probe_gap_shift", contra=True)
    if any(k in inner_diag for k in ("probe_gap_px", "probe_grip", "probe_gain")):
        return _emit("gap_disagreement", "exposure_probe_gap_shift", contra=True)
    if isinstance(inner_diag.get("probe"), Mapping):
        probe_d = inner_diag["probe"]
        if "gap_px" in probe_d:
            return _emit(
                "gap_disagreement",
                "exposure_probe_gap_shift",
                contra=True,
                extra={"probe_gap_px": probe_d.get("gap_px")},
            )
        return _emit(
            "gap_disagreement",
            "exposure_probe_contact_loss",
            contra=False,
            extra={"probe_contact_columns": probe_d.get("contact_columns")},
        )

    # 8. Unpainted finger reference failures (nonuniform, glare/cast, finger occlusion, oblique gradient)
    if finger_ref is not None or "finger" in inner_diag:
        issues = list(finger_ref.get("issues", [])) if finger_ref is not None else []
        p90_val = float(
            finger_ref["raw_luma_p90"]
            if finger_ref is not None
            else inner_diag.get("raw_luma_p90", 0.0)
        )
        contrast_val = (
            float(finger_ref["raw_luma_contrast"])
            if finger_ref is not None
            else (
                float(inner_diag["raw_luma_p90"]) - float(inner_diag["raw_luma_p10"])
                if "raw_luma_p90" in inner_diag and "raw_luma_p10" in inner_diag
                else 999.0
            )
        )
        # Missing pads check takes precedence over minor finger issues when pads themselves are occluded
        raw_fixed = inner_diag.get("raw_fixed_px")
        raw_moving = inner_diag.get("raw_moving_px")
        pads_missing = (
            (raw_fixed is not None and int(raw_fixed) < c.min_jaw_pad_area_px)
            or (raw_moving is not None and int(raw_moving) < c.min_jaw_pad_area_px)
        )
        if not pads_missing:
            if p90_val > 0.0 and (p90_val < 90.0 or contrast_val < 45.0):
                return _emit("low_light", "low_contrast" if p90_val >= 90.0 else "dark_frame", contra=False)
            if "fixed_finger_nonuniform" in issues or "moving_finger_nonuniform" in issues:
                sub = "fixed_finger_nonuniform" if "fixed_finger_nonuniform" in issues else "moving_finger_nonuniform"
                return _emit("finger_nonuniform", sub, contra=False)
            if "finger_chroma_mismatch" in issues or "finger_color_cast" in issues:
                sub = "chroma_mismatch" if "finger_chroma_mismatch" in issues else "color_cast"
                return _emit("glare_or_cast", sub, contra=False)
            if "finger_dark_or_occluded" in issues:
                return _emit("occlusion", "finger_occlusion", contra=False)
            if "oblique_finger_gradient_exceeded" in issues:
                return _emit("uneven_finger_illumination", "oblique_finger_gradient_exceeded", contra=False)
            if "finger_overexposed" in issues:
                return _emit("saturation", "finger_overexposed", contra=False)
            if "finger" in inner_diag:
                f_val = float(inner_diag["finger"])
                if f_val < 60.0:
                    return _emit("occlusion", "finger_occlusion", contra=False)
                if f_val > 120.0:
                    return _emit("uneven_finger_illumination", "finger_above_shadow_range", contra=False)

    # 9. Pad occlusion / partial contact occlusion / low light
    if eff_reason in ("jaws_not_detected", "fixed_jaw_not_detected", "preclose_head_unconfirmed"):
        return _emit("occlusion", eff_reason, contra=False)
    if "contact_columns" in inner_diag and 0 < int(inner_diag["contact_columns"]) < 48:
        return _emit("occlusion", "weak_contact_columns", contra=False)
    min_strong = c.min_jaw_pad_area_px / 2
    if (
        (inner_diag.get("raw_fixed_px") is not None and int(inner_diag["raw_fixed_px"]) < c.min_jaw_pad_area_px)
        or (inner_diag.get("raw_moving_px") is not None and int(inner_diag["raw_moving_px"]) < c.min_jaw_pad_area_px)
        or (inner_diag.get("fixed_strong_px") is not None and int(inner_diag["fixed_strong_px"]) < min_strong)
        or (inner_diag.get("moving_strong_px") is not None and int(inner_diag["moving_strong_px"]) < min_strong)
    ):
        raw_p90 = inner_diag.get("raw_luma_p90")
        if raw_p90 is not None and float(raw_p90) < 90.0:
            return _emit("low_light", "dark_frame", contra=False)
        return _emit("occlusion", "jaw_pad_missing_or_occluded", contra=False)
    if "raw_luma_p90" in inner_diag:
        hi = float(inner_diag["raw_luma_p90"])
        lo = float(inner_diag["raw_luma_p10"]) if "raw_luma_p10" in inner_diag else 0.0
        if hi < 90.0:
            return _emit("low_light", "dark_frame", contra=False)
        if "raw_luma_p10" in inner_diag and hi - lo < 45.0:
            return _emit("low_light", "low_contrast", contra=False)
    if "luma_p90" in inner_diag and float(inner_diag["luma_p90"]) < 190.0:
        return _emit("low_light", "insufficient_exposure_luma", contra=False)

    # 10. Unavailable / timeout / untrusted reference / insufficient votes
    sub = (
        str(remeter_failure)
        if isinstance(remeter_failure, str)
        else ("insufficient_votes" if diag.get("insufficient_votes") else (eff_reason or "wrist_unavailable"))
    )
    return _emit("unavailable", sub, contra=False)


def _is_transient_in_hand_exposure_light(
    bgr: Any,
    light: Mapping[str, Any],
    cal: WristCalibration,
) -> bool:
    """Return True only for non-contradictory, well-lit, clean transient exposure rejections.

    Hard-stops immediately on contradictory gap/grip conflicts, obstructed/bad rim geometry,
    low light (P90 < 90 or dark finger < 60), low contrast (P90 - P10 < 45), non-uniform/occluded
    reference finger (std >= 15), or torn/invalid raw frames.
    """
    if not isinstance(bgr, np.ndarray) or not is_bgr_frame_clean(bgr):
        return False
    if _contradictory_light(light) or any(
        k in light
        for k in ("raw_grip", "probe_grip", "color_probe_gap_px", "probe_gap_px", "conflicting_grips")
    ):
        return False
    if set(light) <= {"raw_fixed_px", "raw_moving_px", "contact_columns"}:
        return True
    if _weak_columns(light):
        return True
    if set(light) == {"raw_luma_p90", "finger"}:
        if cal.camera_id != "innomaker_312" or bgr.shape[:2] != (720, 1280):
            return False
        low, high = np.percentile(cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY), (10, 90))
        finger = bgr[246:290, 254:340]
        level = float(np.median(finger[:, :, 1]))
        finger_std = float(finger.std(axis=(0, 1)).max())
        return bool(
            float(high) >= 90.0
            and float(high - low) >= 45.0
            and level >= 60.0
            and finger_std < 15.0
        )
    return False


def _weak_columns(detail: Mapping[str, Any]) -> bool:
    # Missing pads, invalid exposure, and inconsistent geometry are ineligible.
    probe = detail.get("probe", detail)
    if not isinstance(probe, Mapping):
        return False
    return 32 <= probe.get("contact_columns", 0) < 48


def _diagnostic_pink_gap(bgr: Any, cal: WristCalibration) -> float | None:
    """Single-pass raw/WB pink pad gap for diagnostics only. Never authorizes a vote."""
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or cal.camera_id != "innomaker_312"
        or bgr.shape[:2] != (720, 1280)
        or not is_bgr_frame_clean(bgr)
    ):
        return None
    wb = _wrist_white_reference(bgr, cal, closed=True)
    jaws = detect_pink_jaw_pads(wb, min_area_px=cal.min_jaw_pad_area_px, open_jaws_only=False)
    if not jaws["ok"]:
        return None
    if jaws.get("touching") or jaws.get("moving") is None:
        return 0.0
    return round(float(jaws["gap_px"]), 1)


def _trustworthy_pink_reference(
    bgr: Any, cal: WristCalibration
) -> tuple[float | None, dict[str, Any]]:
    """Measure an unamplified, exposure- and color-stable pink pad gap for same-method comparison.

    Never authorizes a hold on its own; requires raw brightness P90 >= 190, strong bilateral pink
    support, plinth geometry, and <= 10 px gap stability across all six brightness/red probes.
    """
    if not isinstance(bgr, np.ndarray):
        return None, {"pink_reference_rejected": "non_image_frame"}
    if cal.camera_id != "innomaker_312" or bgr.shape[:2] != (720, 1280):
        return None, {"pink_reference_rejected": "unsupported_camera_or_shape"}
    if not is_bgr_frame_clean(bgr):
        return None, {"pink_reference_rejected": "torn_or_invalid_frame"}
    wb = _wrist_white_reference(bgr, cal, closed=True)
    gray = cv2.cvtColor(wb[::3, ::3], cv2.COLOR_BGR2GRAY)
    p90 = int(np.percentile(gray, 90))
    roi = wb[200:670, 300:560]
    strong = _pink_pixels(roi, cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), 150)
    fixed = int(np.count_nonzero(strong[:395 - 200]))
    moving = int(np.count_nonzero(strong[395 - 200:]))
    metrics: dict[str, Any] = {
        "p90": p90,
        "fixed_strong_px": fixed,
        "moving_strong_px": moving,
    }
    min_signal = cal.min_jaw_pad_area_px / 2
    if p90 < 190 or fixed < min_signal or moving < min_signal:
        return None, {**metrics, "pink_reference_rejected": "insufficient_raw_pink_signal"}
    raw = analyze_grasp_verify_frame(wb, cal=cal)
    if not (raw.ok and raw.held and raw.grip_type == "plinth"):
        return None, {
            **metrics,
            "pink_reference_rejected": f"not_plinth_held:{raw.reason}",
            "pink_gap_px": raw.gap_px if raw.ok else None,
            "pink_grip_type": raw.grip_type,
        }
    rim_failure = _held_pawn_rim_failure(wb, cal)
    if rim_failure is not None:
        return None, {
            **metrics,
            **rim_failure,
            "pink_reference_rejected": f"rim_failed:{rim_failure['shadow_rim']}",
            "pink_gap_px": raw.gap_px,
        }
    max_delta = 0.0
    for gain in (0.94, 1.02, 1.05, 1.07):
        probe = analyze_grasp_verify_frame(cv2.convertScaleAbs(wb, alpha=gain), cal=cal)
        delta = abs(probe.gap_px - raw.gap_px) if probe.ok else None
        if not probe.ok or (probe.held, probe.grip_type) != (True, "plinth") or delta is None or delta > 10.0:
            return None, {
                **metrics,
                "pink_reference_rejected": f"probe_gain_{gain}_unstable",
                "pink_gap_px": raw.gap_px,
                "probe_gap_px": probe.gap_px if probe.ok else None,
                "probe_grip_type": probe.grip_type if probe.ok else None,
                "probe_reason": probe.reason,
            }
        max_delta = max(max_delta, delta)
    for red_scale in (0.975, 1.025):
        probe = analyze_grasp_verify_frame(
            cv2.transform(wb, np.diag([1.0, 1.0, red_scale])), cal=cal
        )
        delta = abs(probe.gap_px - raw.gap_px) if probe.ok else None
        if not probe.ok or (probe.held, probe.grip_type) != (True, "plinth") or delta is None or delta > 10.0:
            return None, {
                **metrics,
                "pink_reference_rejected": f"probe_red_{red_scale}_unstable",
                "pink_gap_px": raw.gap_px,
                "probe_gap_px": probe.gap_px if probe.ok else None,
                "probe_grip_type": probe.grip_type if probe.ok else None,
                "probe_reason": probe.reason,
            }
        max_delta = max(max_delta, delta)
    gap = round(float(raw.gap_px), 1)
    return gap, {**metrics, "pink_gap_px": gap, "max_probe_delta_px": round(max_delta, 1)}


def _trustworthy_shadow_reference(
    bgr: Any,
    cal: WristCalibration,
    held_gripper_pct: float | None,
) -> tuple[float | None, dict[str, Any]]:
    """Measure a finger-metered, probe- and rim-verified shadow plinth gap for matched comparison.

    Symmetric counterpart to :func:`_trustworthy_pink_reference`. Never authorizes a hold on its
    own; enforces the full shadow-silhouette aperture, tear, sharpness, dual-finger neutrality and
    uniformity, 4-probe exposure/color stability (<= 10 px), base-rim, and plinth checks across
    the continuous [105, 210] unclipped finger range so a 1-count straddle at 175 never blocks a
    valid same-detector comparison.
    """
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None, {"shadow_reference_rejected": "non_image_frame"}
    if (
        cal.camera_id != "innomaker_312"
        or cal.calibration_id != "wrist_calibration_v2_20261218"
        or bgr.shape[:2] != (720, 1280)
    ):
        return None, {"shadow_reference_rejected": "unsupported_camera_or_shape"}
    if held_gripper_pct is None:
        return None, {"shadow_reference_rejected": "missing_aperture"}
    opening = float(held_gripper_pct)
    pink_aperture_ok = (
        abs(opening - 6.5) <= 0.3
        or (abs(opening - 100 * 101 / 1478) <= 0.0005 and _daylight_contact_reference(bgr))
    )
    neutral_aperture_ok = (
        cal.neutral_plinth_aperture_min_pct <= opening <= cal.neutral_plinth_aperture_max_pct
        and _neutral_closed_jaw_tips_present(bgr)[0]
    )
    if not (pink_aperture_ok or neutral_aperture_ok):
        return None, {"shadow_reference_rejected": "unsupported_aperture", "opening_pct": round(opening, 3)}
    if not is_bgr_frame_clean(bgr):
        return None, {"shadow_reference_rejected": "torn_or_invalid_frame"}

    gray_sub = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray_sub, (10, 90))
    clipped_frac = float(np.mean(gray_sub >= 250))
    roi_g = cv2.cvtColor(bgr[200:670, 300:700], cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(roi_g, cv2.CV_64F).var())
    metrics: dict[str, Any] = {
        "raw_luma_p90": round(float(high), 1),
        "raw_luma_contrast": round(float(high - low), 1),
        "raw_clipped_frac": round(clipped_frac, 3),
        "sharpness_lap_var": round(lap_var, 2),
    }
    if lap_var < 4.5:
        return None, {**metrics, "shadow_reference_rejected": "blurred"}
    if clipped_frac >= 0.20 or high >= 225:
        return None, {**metrics, "shadow_reference_rejected": "overexposed_or_clipped"}

    work = bgr
    if high >= 150:
        if high - low < 45:
            return None, {**metrics, "shadow_reference_rejected": "low_contrast"}
        whites = (bgr[246:290, 254:340], bgr[555:590, 320:400])
        levels = np.array([np.median(p, axis=(0, 1)) for p in whites], dtype=np.float64)
        g_min = float(levels[:, 1].min())
        g_max = float(levels[:, 1].max())
        g_mean = float(levels[:, 1].mean())
        sunlit = bool(high >= 190 and g_min >= 175)
        alpha = (
            _bright_unclipped_sunlit_target(clipped_frac) / max(1.0, g_mean)
            if sunlit
            else min(
                112.0 / max(1.0, g_mean),
                116.0 / max(1.0, float(levels[0, 1])),
                120.0 / max(1.0, float(levels[1, 1])),
            )
        )
        deviation_scale = 1.0 if sunlit else min(1.0, alpha)
        max_deviation = max(float(p.std(axis=(0, 1)).max()) for p in whites)
        ptp_rel = float(np.ptp(levels, axis=0).max() / max(1.0, g_mean))
        chroma_ptp = float(np.ptp(levels / np.maximum(levels[:, 1:2], 1e-6), axis=0).max())
        cast_ptp = float((np.ptp(levels, axis=1) / np.maximum(levels[:, 1], 1e-6)).max())
        metrics.update({
            "fixed_green": round(float(levels[0, 1]), 1),
            "moving_green": round(float(levels[1, 1]), 1),
            "inter_finger_ptp_rel": round(ptp_rel, 4),
            "inter_finger_chroma_ptp": round(chroma_ptp, 4),
            "within_finger_cast_ptp": round(cast_ptp, 4),
            "finger_max_std": round(max_deviation, 2),
        })
        if not (
            (175.0 if sunlit else 105.0) <= g_min
            and g_max <= (216.0 if (sunlit and clipped_frac < 0.01) else 210.0)
            and ptp_rel <= _bright_unclipped_ptp_rel_limit(sunlit, clipped_frac, neutral_pads=False)
            and chroma_ptp <= (MAX_INTER_FINGER_CHROMA_PTP_SUNLIT if sunlit else MAX_INTER_FINGER_CHROMA_PTP)
            and cast_ptp <= 0.17
            and max_deviation < 15.0
            and max_deviation * deviation_scale < 8.0
        ):
            return None, {**metrics, "shadow_reference_rejected": "invalid_finger_reference"}
        work = cv2.convertScaleAbs(bgr, alpha=alpha)
        low, high = np.percentile(cv2.cvtColor(work[::3, ::3], cv2.COLOR_BGR2GRAY), (10, 90))

    if high >= 150:
        return None, {**metrics, "shadow_reference_rejected": "post_scale_too_bright"}

    finger = work[246:290, 254:340]
    level = float(np.median(finger[:, :, 1]))
    if (
        high < 90
        and high - low >= 45
        and 60 <= level < 75
        and finger.std(axis=(0, 1)).max() < 8
        and is_bgr_frame_clean(work)
    ):
        other = work[555:590, 320:400]
        white_other = float(np.median(other[:, :, 1]))
        if (
            other.std(axis=(0, 1)).max() < 8
            and level <= white_other <= 1.2 * level
            and 1.25 * level <= high <= 1.5 * level
        ):
            work = cv2.convertScaleAbs(work, alpha=81.0 / level)
            low, high = np.percentile(cv2.cvtColor(work[::3, ::3], cv2.COLOR_BGR2GRAY), (10, 90))
            finger = work[246:290, 254:340]
            level = float(np.median(finger[:, :, 1]))

    if (
        high < 90
        or high - low < 45
        or not 60 <= level <= 120
        or finger.std(axis=(0, 1)).max() >= 15
        or not is_bgr_frame_clean(work)
    ):
        return None, {**metrics, "shadow_reference_rejected": "finger_or_luma_out_of_range", "finger": round(level, 1)}

    moving = work[555:590, 320:400]
    blue, white, red = np.median(moving, axis=(0, 1)).astype(float)
    contact_gain = 1.0
    uniform = moving.std(axis=(0, 1)).max() < 8
    if uniform and 68 <= white < 90:
        contact_gain = min(1.5, 90.0 / white * max(1.0, 84.0 / white) ** 2)
    balanced = work
    if (
        uniform
        and 84 <= white <= 120
        and 0.9 * white <= blue <= 1.2 * white
        and 0.9 * white <= red <= 1.1 * white
    ):
        balanced = cv2.transform(
            work,
            np.diag([np.clip(white / blue, 1.0, 1.10), 1.0, np.clip(white / red, 1.0, 1.06)]),
        )
    contact_frame = cv2.convertScaleAbs(balanced, alpha=contact_gain)
    bright_finger = level >= 75
    jaws, info = _shadow_contacts(
        contact_frame,
        cal,
        bright_finger=bright_finger,
        dark_limit=34.0,
        allow_neutral_pads=neutral_aperture_ok,
    )
    if jaws is None:
        return None, {**metrics, **info, "shadow_reference_rejected": "shadow_contacts_failed"}

    max_delta = 0.0
    for scale in ((1.0, 1.0, 0.975), (1.0, 1.0, 1.025), (0.94,) * 3, (1.07,) * 3):
        probe, detail = _shadow_contacts(
            cv2.transform(balanced, np.diag(scale) * contact_gain),
            cal,
            bright_finger=bright_finger,
            dark_limit=34.0,
            allow_neutral_pads=neutral_aperture_ok,
        )
        if probe is None:
            return None, {
                **metrics,
                **info,
                "shadow_reference_rejected": f"probe_failed:{scale}",
                "probe": detail,
            }
        delta = abs(float(probe["gap_px"]) - float(jaws["gap_px"]))
        if delta > 10.0:
            return None, {
                **metrics,
                **info,
                "shadow_reference_rejected": f"probe_unstable:{scale}",
                "shadow_gap_px": float(jaws["gap_px"]),
                "probe_gap_px": float(probe["gap_px"]),
            }
        max_delta = max(max_delta, delta)

    gain = min(3.0, 182.0 / level)
    white_target = 212.0 if _daylight_contact_reference(work) else 182.0
    curve = np.clip(white_target * (np.arange(256) * gain / 182.0) ** 0.9, 0, 255).astype(np.uint8)
    sample = cv2.LUT(work, curve)
    jaws["vv"] = sample.max(axis=2)
    rim_failure = _held_pawn_rim_failure(sample, cal, contacts=jaws, held_gripper_pct=opening)
    if rim_failure is not None:
        return None, {
            **metrics,
            **info,
            **rim_failure,
            "shadow_reference_rejected": f"rim_failed:{rim_failure['shadow_rim']}",
            "shadow_gap_px": float(jaws["gap_px"]),
        }
    gv = analyze_grasp_verify_frame(sample, cal=cal, _contacts=jaws)
    if not (gv.ok and gv.held and gv.grip_type == "plinth"):
        return None, {
            **metrics,
            **info,
            "shadow_reference_rejected": f"not_plinth_held:{gv.reason}",
            "shadow_gap_px": gv.gap_px if gv.ok else None,
            "shadow_grip_type": gv.grip_type,
        }
    gap = round(float(gv.gap_px), 1)
    return gap, {**metrics, "shadow_gap_px": gap, "max_probe_delta_px": round(max_delta, 1)}


def _is_valid_seq(val: Any) -> bool:
    return type(val) is int and val >= 0


def _is_valid_pos_finite(val: Any) -> bool:
    return (
        type(val) is not bool
        and not isinstance(val, np.bool_)
        and isinstance(val, (int, float, np.number))
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def _is_valid_skew_ms(val: Any, max_pose_skew_s: float) -> bool:
    return (
        type(val) is not bool
        and not isinstance(val, np.bool_)
        and isinstance(val, (int, float, np.number))
        and math.isfinite(float(val))
        and abs(float(val)) <= float(max_pose_skew_s) * 1000.0
    )


def _diagnose_lift_pose_mismatch(
    reference: LiftReference,
    frame: Any,
    pose_match: Mapping[str, Any],
    *,
    previous_time: float,
    previous_seq: int | None,
) -> dict[str, Any] | None:
    """Return structured freshness/pose mismatch diagnostics, or None when valid."""
    raw_exposure = getattr(frame, "t_exposure_mono", None)
    if not _is_valid_pos_finite(raw_exposure) or not (float(raw_exposure) > previous_time):
        return {
            "failure": "stale_exposure",
            "t_exposure_mono": round(float(raw_exposure), 4) if _is_valid_pos_finite(raw_exposure) else None,
            "gate_mono": round(float(previous_time), 4),
        }
    seq = getattr(frame, "seq", None)
    if not _is_valid_seq(seq):
        return {
            "failure": "invalid_seq",
            "seq": seq,
        }
    if previous_seq is not None and seq <= previous_seq:
        return {
            "failure": "non_increasing_seq",
            "seq": seq,
            "previous_seq": previous_seq,
        }
    if reference.contact_frame_seq is not None and seq <= reference.contact_frame_seq:
        return {
            "failure": "seq_not_after_contact",
            "seq": seq,
            "contact_frame_seq": reference.contact_frame_seq,
        }
    if "skew_ms" in pose_match and not _is_valid_skew_ms(pose_match.get("skew_ms"), MAX_POSE_SKEW_S):
        return {
            "failure": "invalid_pose_skew",
            "skew_ms": pose_match.get("skew_ms"),
        }
    positions = pose_match.get("positions", {})
    if not isinstance(positions, Mapping) or not reference.matches(positions):
        gripper = positions.get("gripper") if isinstance(positions, Mapping) else None
        drifted: dict[str, float] = {}
        missing: list[str] = []
        for joint in JOINTS:
            if not isinstance(positions, Mapping) or joint not in positions or joint not in reference.pose:
                missing.append(joint)
            else:
                delta = abs(float(positions[joint]) - float(reference.pose[joint]))
                limit = 0.1 if joint == "gripper" else 0.5
                if delta > limit:
                    drifted[joint] = round(delta, 4)
        return {
            "failure": (
                "missing_joint"
                if missing
                else "gripper_out_of_range"
                if gripper is None or not (reference.aperture_min_pct <= float(gripper) <= reference.aperture_max_pct)
                else "pose_drift"
            ),
            "gripper_pct": round(float(gripper), 3) if gripper is not None else None,
            "missing_joints": missing,
            "drifted_joints": drifted,
        }
    return None


_TEMPORAL_PINCH_ROI = (370, 450, 420, 580)
_TEMPORAL_TEMPLATE_ROI = (350, 470, 420, 620)
_TEMPORAL_SEARCH_ROI = (300, 520, 360, 700)
_TEMPORAL_OUTER_BG_ROI = (150, 570, 800, 1180)
_TEMPORAL_JAW_SEARCH_ROI = (440, 660, 320, 540)
_TEMPORAL_JAW_MARGIN = 25


@dataclass(frozen=True)
class ContactTemporalAnchor:
    """Compact normalized visual anchor captured only on verified pre-lift plinth contact.

    Never serialized into JSON receipts; used strictly to verify non-duplicate temporal
    co-motion, outer background lift displacement, and moving-jaw geometry stability
    when pre-lift contact succeeded via bright pink without a probe-stable pink gap.
    """

    frame_seq: int | None
    t_exposure_mono: float | None
    frame_sha256: str
    thumb_u8: np.ndarray
    pinch_dark_frac: float
    corridor_template: np.ndarray
    outer_bg_patch: np.ndarray
    outer_bg_raw_std: float
    outer_bg_norm_std: float
    moving_jaw_template: np.ndarray

    def summary(self) -> dict[str, Any]:
        return {
            "frame_seq": self.frame_seq,
            "t_exposure_mono": round(float(self.t_exposure_mono), 4) if self.t_exposure_mono is not None else None,
            "frame_sha256": self.frame_sha256[:16],
            "pinch_dark_frac": round(float(self.pinch_dark_frac), 3),
            "outer_bg_raw_std": round(float(self.outer_bg_raw_std), 2),
            "outer_bg_norm_std": round(float(self.outer_bg_norm_std), 3),
        }


def _temporal_norm_luma(bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32)
    p2, p90 = np.percentile(gray[::3, ::3], (2, 90))
    span = float(p90 - p2)
    if span < 25.0:
        return None, None, span
    norm = np.clip((gray - float(p2)) / span, 0.0, 1.0).astype(np.float32)
    return gray_u8, norm, span


def _temporal_ncc_same_shape(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(np.float32) - float(a.mean())
    bb = b.astype(np.float32) - float(b.mean())
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    if denom < 1e-6:
        return 0.0
    return float(np.sum(aa * bb) / denom)


def _build_contact_temporal_anchor(
    bgr: Any,
    cal: WristCalibration,
    *,
    frame_seq: int | None,
    t_exposure_mono: float | None,
) -> tuple[ContactTemporalAnchor | None, dict[str, Any]]:
    """Build a verified pre-lift temporal contact anchor from a clean 720p wrist frame."""
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or cal.camera_id != "innomaker_312"
        or bgr.shape[:2] != (720, 1280)
        or not is_bgr_frame_clean(bgr)
    ):
        return None, {"temporal_anchor_rejected": "invalid_contact_frame"}
    gray_u8, norm, span = _temporal_norm_luma(bgr)
    if gray_u8 is None or norm is None:
        return None, {"temporal_anchor_rejected": "low_frame_contrast", "luma_span": round(span, 1)}

    py0, py1, px0, px1 = _TEMPORAL_PINCH_ROI
    dark_frac = float(np.mean(norm[py0:py1, px0:px1] < 0.35))
    by0, by1, bx0, bx1 = _TEMPORAL_OUTER_BG_ROI
    bg_raw_std = float(gray_u8[by0:by1, bx0:bx1].astype(np.float32).std())
    bg_patch = norm[by0:by1, bx0:bx1].copy()
    bg_norm_std = float(bg_patch.std())
    if dark_frac < 0.70:
        return None, {
            "temporal_anchor_rejected": "insufficient_contact_corridor_darkness",
            "pinch_dark_frac": round(dark_frac, 3),
        }
    if bg_raw_std < 8.0 or bg_norm_std < 0.05:
        return None, {
            "temporal_anchor_rejected": "low_contact_background_contrast",
            "outer_bg_raw_std": round(bg_raw_std, 2),
            "outer_bg_norm_std": round(bg_norm_std, 3),
        }

    if not _is_valid_seq(frame_seq) or not _is_valid_pos_finite(t_exposure_mono):
        return None, {
            "temporal_anchor_rejected": "missing_or_invalid_contact_metadata",
            "frame_seq": frame_seq,
            "t_exposure_mono": t_exposure_mono if _is_valid_pos_finite(t_exposure_mono) else None,
        }

    ty0, ty1, tx0, tx1 = _TEMPORAL_TEMPLATE_ROI
    jy0, jy1, jx0, jx1 = _TEMPORAL_JAW_SEARCH_ROI
    jm = _TEMPORAL_JAW_MARGIN
    anchor = ContactTemporalAnchor(
        frame_seq=int(frame_seq),
        t_exposure_mono=float(t_exposure_mono),
        frame_sha256=hashlib.sha256(bgr.tobytes()).hexdigest(),
        thumb_u8=cv2.resize(gray_u8, (160, 90), interpolation=cv2.INTER_AREA),
        pinch_dark_frac=dark_frac,
        corridor_template=norm[ty0:ty1, tx0:tx1].copy(),
        outer_bg_patch=bg_patch,
        outer_bg_raw_std=bg_raw_std,
        outer_bg_norm_std=bg_norm_std,
        moving_jaw_template=norm[jy0 + jm : jy1 - jm, jx0 + jm : jx1 - jm].copy(),
    )
    return anchor, anchor.summary()


def _verify_temporal_lift_continuity(
    anchor: ContactTemporalAnchor,
    bgr: Any,
    cal: WristCalibration,
    *,
    frame_seq: int | None,
    t_exposure_mono: float | None,
    pose_skew_ms: Any = 0.0,
    max_pose_skew_s: float = MAX_POSE_SKEW_S,
) -> tuple[bool, dict[str, Any]]:
    """Verify synchronized non-duplicate co-motion, real lift background change, and jaw stability."""
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or cal.camera_id != "innomaker_312"
        or bgr.shape[:2] != (720, 1280)
        or not is_bgr_frame_clean(bgr)
    ):
        return False, {"reason": "invalid_remeter_frame"}
    if not _is_valid_seq(anchor.frame_seq) or not _is_valid_pos_finite(anchor.t_exposure_mono):
        return False, {"reason": "invalid_contact_anchor_metadata"}
    if not _is_valid_seq(frame_seq) or int(frame_seq) <= int(anchor.frame_seq):
        return False, {"reason": "seq_not_after_contact", "seq": frame_seq, "contact_seq": anchor.frame_seq}
    if not _is_valid_pos_finite(t_exposure_mono) or float(t_exposure_mono) <= float(anchor.t_exposure_mono):
        return False, {"reason": "exposure_not_after_contact"}
    if not _is_valid_skew_ms(pose_skew_ms, max_pose_skew_s):
        return False, {"reason": "invalid_or_stale_pose_skew", "pose_skew_ms": pose_skew_ms}

    gray_u8, norm, span = _temporal_norm_luma(bgr)
    if gray_u8 is None or norm is None:
        return False, {"reason": "low_frame_contrast", "luma_span": round(span, 1)}

    cur_sha = hashlib.sha256(bgr.tobytes()).hexdigest()
    cur_thumb = cv2.resize(gray_u8, (160, 90), interpolation=cv2.INTER_AREA)
    pixel_mad = float(np.mean(np.abs(cur_thumb.astype(np.float32) - anchor.thumb_u8.astype(np.float32))))
    if cur_sha == anchor.frame_sha256 or pixel_mad <= 0.5:
        return False, {"reason": "duplicate_frame_pixels", "pixel_mad": round(pixel_mad, 3)}

    by0, by1, bx0, bx1 = _TEMPORAL_OUTER_BG_ROI
    bg_raw_std_end = float(gray_u8[by0:by1, bx0:bx1].astype(np.float32).std())
    bg_end = norm[by0:by1, bx0:bx1]
    bg_norm_std_end = float(bg_end.std())
    bg_ncc = _temporal_ncc_same_shape(anchor.outer_bg_patch, bg_end)
    bg_mad = float(np.mean(np.abs(anchor.outer_bg_patch - bg_end)))

    py0, py1, px0, px1 = _TEMPORAL_PINCH_ROI
    dark_end = float(np.mean(norm[py0:py1, px0:px1] < 0.35))

    ty0, ty1, tx0, tx1 = _TEMPORAL_TEMPLATE_ROI
    sy0, sy1, sx0, sx1 = _TEMPORAL_SEARCH_ROI
    ncc_zero = _temporal_ncc_same_shape(anchor.corridor_template, norm[ty0:ty1, tx0:tx1])
    corr = cv2.matchTemplate(norm[sy0:sy1, sx0:sx1], anchor.corridor_template, cv2.TM_CCOEFF_NORMED)
    _, ncc_best, _, ml = cv2.minMaxLoc(corr)
    du = int((sx0 + ml[0]) - tx0)
    dv = int((sy0 + ml[1]) - ty0)
    shift_mag = math.hypot(du, dv)

    jy0, jy1, jx0, jx1 = _TEMPORAL_JAW_SEARCH_ROI
    jm = _TEMPORAL_JAW_MARGIN
    jcorr = cv2.matchTemplate(norm[jy0:jy1, jx0:jx1], anchor.moving_jaw_template, cv2.TM_CCOEFF_NORMED)
    _, jaw_ncc, _, jml = cv2.minMaxLoc(jcorr)
    jaw_du = int(jml[0] - jm)
    jaw_dv = int(jml[1] - jm)

    detail: dict[str, Any] = {
        "pixel_mad": round(pixel_mad, 2),
        "dark_start": round(anchor.pinch_dark_frac, 3),
        "dark_end": round(dark_end, 3),
        "ncc_zero_shift": round(ncc_zero, 4),
        "ncc_best_shift": round(float(ncc_best), 4),
        "shift_du_px": du,
        "shift_dv_px": dv,
        "shift_mag_px": round(shift_mag, 2),
        "bg_raw_std_end": round(bg_raw_std_end, 2),
        "bg_norm_std_end": round(bg_norm_std_end, 3),
        "bg_ncc": round(bg_ncc, 4),
        "bg_mad": round(bg_mad, 4),
        "jaw_du_px": jaw_du,
        "jaw_dv_px": jaw_dv,
        "jaw_ncc": round(float(jaw_ncc), 4),
    }

    if bg_raw_std_end < 8.0 or bg_norm_std_end < 0.05:
        return False, {**detail, "reason": "low_background_contrast"}
    if bg_ncc > 0.94 or bg_mad < 0.025:
        return False, {**detail, "reason": "static_background_no_motion"}
    if dark_end < 0.70:
        return False, {**detail, "reason": "corridor_darkness_lost"}
    if ncc_zero < 0.70 or abs(du) > 8 or abs(dv) > 8 or shift_mag > 10.0:
        return False, {**detail, "reason": "corridor_lock_lost"}
    if float(jaw_ncc) < 0.65 or abs(jaw_dv) > 8 or abs(jaw_du) > 10:
        return False, {**detail, "reason": "moving_jaw_geometry_shift"}
    return True, {**detail, "reason": "verified_temporal_lift_continuity"}


@dataclass(frozen=True)
class LiftReference:
    """Evidence for re-metering only after a confirmed close and settled lift."""

    pose: Mapping[str, float]
    contact_gap_px: float
    contact_method: str | None = None
    method_gaps: Mapping[str, float] = field(default_factory=dict)
    contact_frame_seq: int | None = None
    contact_diagnostics: Mapping[str, Any] = field(default_factory=dict)
    temporal_anchor: ContactTemporalAnchor | None = field(default=None, repr=False, compare=False)
    aperture_min_pct: float = 6.5
    aperture_max_pct: float = 6.8
    piece_family: str = "pawn"
    contact_aperture_pct: float | None = None
    max_slip_gap_delta_px: float = 10.0
    max_slip_aperture_drop_pct: float = 1.2

    @classmethod
    def from_contact(
        cls,
        pose: Mapping[str, float],
        contact: WristGraspVerification,
        *,
        cal: WristCalibration | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> LiftReference:
        """Build a lift-scoped reference carrying explicit method provenance from verified contact."""
        diag = getattr(contact, "diagnostics", None)
        diag_map = diag if isinstance(diag, Mapping) else {}
        method = diag_map.get("detector")
        contact_method = str(method) if method in ("shadow", "pink", "piece_neutral", "piece_pink") else None
        raw_gaps = diag_map.get("method_gaps")
        method_gaps = (
            {
                str(k): float(v)
                for k, v in raw_gaps.items()
                if k in ("shadow", "pink", "piece_neutral", "piece_pink")
            }
            if isinstance(raw_gaps, Mapping)
            else {}
        )
        ref_diag = diag_map.get("reference_diagnostics")
        contact_diagnostics: dict[str, Any] = (
            dict(ref_diag) if isinstance(ref_diag, Mapping) else {}
        )
        contact_diagnostics["method_gaps_explicit"] = True
        ap_min, ap_max = 6.5, 6.8
        piece_fam = "pawn"
        max_gap_delta = 10.0
        max_ap_drop = 1.2
        if piece_spec is not None and piece_spec.is_non_pawn:
            ap_min = float(piece_spec.held_aperture_min_pct)
            ap_max = float(piece_spec.held_aperture_max_pct)
            piece_fam = piece_spec.piece_family
            max_gap_delta = float(piece_spec.max_slip_gap_delta_px)
            max_ap_drop = float(piece_spec.max_slip_aperture_drop_pct)
            contact_diagnostics["piece_family"] = piece_fam
            if diag_map.get("pad_mode"):
                contact_diagnostics["pad_mode"] = diag_map["pad_mode"]
        elif diag_map.get("pad_mode") == "neutral":
            c = cal if cal is not None else load_wrist_calibration()
            ap_min = float(c.neutral_lift_ref_min_pct)
            ap_max = float(c.neutral_lift_ref_max_pct)
            contact_diagnostics["pad_mode"] = "neutral"
        raw_anchor = getattr(contact, "_temporal_anchor", None)
        temporal_anchor = raw_anchor if isinstance(raw_anchor, ContactTemporalAnchor) else None
        if temporal_anchor is not None:
            contact_diagnostics["temporal_anchor"] = temporal_anchor.summary()
        seq = getattr(contact, "frame_seq", None)
        contact_frame_seq = int(seq) if isinstance(seq, int) else None
        contact_ap = float(pose["gripper"]) if "gripper" in pose else None
        return cls(
            pose=dict(pose),
            contact_gap_px=float(contact.gap_px),
            contact_method=contact_method,
            method_gaps=method_gaps,
            contact_frame_seq=contact_frame_seq,
            contact_diagnostics=contact_diagnostics,
            temporal_anchor=temporal_anchor,
            aperture_min_pct=ap_min,
            aperture_max_pct=ap_max,
            piece_family=piece_fam,
            contact_aperture_pct=contact_ap,
            max_slip_gap_delta_px=max_gap_delta,
            max_slip_aperture_drop_pct=max_ap_drop,
        )

    def check_slip(
        self,
        *,
        current_aperture_pct: float | None,
        current_gap_px: float | None,
    ) -> tuple[bool, dict[str, Any]]:
        """Detect post-lift slip via aperture drop or visual jaw-gap shift."""
        detail: dict[str, Any] = {
            "piece_family": self.piece_family,
            "contact_gap_px": round(float(self.contact_gap_px), 1),
            "contact_aperture_pct": (
                None if self.contact_aperture_pct is None else round(float(self.contact_aperture_pct), 3)
            ),
        }
        if current_aperture_pct is not None and math.isfinite(float(current_aperture_pct)):
            cur_ap = float(current_aperture_pct)
            detail["current_aperture_pct"] = round(cur_ap, 3)
            if cur_ap < self.aperture_min_pct:
                detail["slip_reason"] = "aperture_dropped_below_min"
                return True, detail
            if (
                self.contact_aperture_pct is not None
                and (float(self.contact_aperture_pct) - cur_ap) > self.max_slip_aperture_drop_pct
            ):
                detail["aperture_drop_pct"] = round(float(self.contact_aperture_pct) - cur_ap, 3)
                detail["slip_reason"] = "aperture_drop_exceeded"
                return True, detail
        if current_gap_px is not None and math.isfinite(float(current_gap_px)):
            cur_gap = float(current_gap_px)
            delta_px = cur_gap - float(self.contact_gap_px)
            detail["current_gap_px"] = round(cur_gap, 1)
            detail["gap_delta_px"] = round(delta_px, 1)
            if abs(delta_px) > self.max_slip_gap_delta_px:
                detail["slip_reason"] = "visual_gap_delta_exceeded"
                return True, detail
        return False, detail

    def matches(self, positions: Mapping[str, float]) -> bool:
        return (self.aperture_min_pct <= positions.get("gripper", 0.) <= self.aperture_max_pct
                and all(j in positions and j in self.pose
                        and abs(positions[j] - self.pose[j]) <= (.1 if j == "gripper" else .5)
                        for j in JOINTS))

    def trustworthy_gaps(self) -> dict[str, float]:
        """Return only trustworthy, method-tagged pre-lift reference gaps."""
        if self.method_gaps:
            return {
                method: float(gap)
                for method, gap in self.method_gaps.items()
                if method in ("shadow", "pink")
            }
        if self.contact_diagnostics.get("method_gaps_explicit"):
            return {}
        if self.contact_method in ("shadow", "pink"):
            return {self.contact_method: float(self.contact_gap_px)}
        return {}


class WristObserver:
    """Live/replay wrist-camera observer bound to a single :class:`SharedCameraStream`."""

    def __init__(
        self,
        *,
        stream: Any | None = None,
        calibration: WristCalibration | None = None,
        calibration_path: Path | str | None = None,
        frame_provider: Callable[[float | None], CameraFrame | None] | None = None,
        max_pose_skew_s: float = MAX_POSE_SKEW_S,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.stream = stream
        self.calibration = (
            calibration if calibration is not None else load_wrist_calibration(calibration_path)
        )
        self._frame_provider = frame_provider
        self.max_pose_skew_s = float(max_pose_skew_s)
        self._sleep = sleeper

    def _next_frame(self, after_mono: float | None, *, after_seq: int | None = None, timeout_s: float = 3.0) -> CameraFrame | None:
        if self._frame_provider is not None:
            return self._frame_provider(after_mono)
        if self.stream is not None:
            return self.stream.wait_for_fresh_frame(after_mono=after_mono, after_seq=after_seq, timeout_s=timeout_s)
        return None

    def _match_pose(self, arm: Any, frame: CameraFrame) -> dict[str, Any]:
        if hasattr(arm, "pose_at") and callable(arm.pose_at):
            return arm.pose_at(frame.t_exposure_mono, max_skew_s=self.max_pose_skew_s, allow_live_read=True)
        # Fallback for mock arms without pose_at()
        st = arm.read_state()
        pos = st.positions if hasattr(st, "positions") else dict(st.get("positions", {}))
        return {"ok": bool(pos), "positions": pos, "skew_ms": 0.0, "interpolated": False, "reason": "fallback_read"}

    def capture_matched_frame(
        self,
        arm: Any,
        *,
        after_mono: float | None = None,
        after_seq: int | None = None,
        timeout_s: float = 4.5,
        max_torn_skips: int = 12,
    ) -> tuple[CameraFrame | None, np.ndarray | None, dict[str, Any], str]:
        """Acquire one clean, tear-free wrist frame exposed after ``after_mono`` and matched to arm pose."""
        cur_seq = after_seq
        for _ in range(max(1, int(max_torn_skips))):
            frame = self._next_frame(after_mono, after_seq=cur_seq, timeout_s=timeout_s)
            if frame is None:
                return None, None, {"ok": False, "reason": "wrist_frame_timeout"}, "wrist_frame_timeout"
            cur_seq = frame.seq
            if is_torn_uvc_frame(frame.jpeg):
                continue
            bgr = frame.decode_bgr()
            if not is_bgr_frame_clean(bgr):
                continue
            pose_match = self._match_pose(arm, frame)
            if not pose_match.get("ok") or not isinstance(pose_match.get("positions"), Mapping):
                return frame, bgr, pose_match, str(pose_match.get("reason") or "pose_match_failed")
            return frame, bgr, pose_match, "ok"
        return None, None, {"ok": False, "reason": "all_wrist_frames_torn"}, "all_wrist_frames_torn"

    @staticmethod
    def _save_frame(bgr: np.ndarray | None, save_dir: Path | None, name: str) -> str | None:
        if bgr is None or save_dir is None:
            return None
        try:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / name
            if cv2.imwrite(str(path), bgr):
                return str(path)
        except Exception:
            pass
        return None

    def check_preclose_alignment(
        self,
        arm: Any,
        *,
        board_cal: Any | None = None,
        after_mono: float | None = None,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> WristAlignmentResult:
        """Check jaw-vs-piece alignment at pre-close working height using 2 fresh pose-matched frames."""
        if piece_spec is not None and piece_spec.is_non_pawn:
            return self._check_piece_preclose_alignment(
                arm,
                piece_spec=piece_spec,
                board_cal=board_cal,
                after_mono=after_mono,
                max_attempts=max_attempts,
                save_dir=save_dir,
            )
        from . import chess_transfer

        c = self.calibration
        t_gate = float(after_mono) if after_mono is not None else time.monotonic()
        good: list[WristAlignmentResult] = []
        last_res: WristAlignmentResult | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None

        for attempt in range(1, max(2, int(max_attempts)) + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                good.clear()
                if frame is not None:
                    last_seq = frame.seq
                last_res = WristAlignmentResult(
                    ok=False,
                    pawn_detected=False,
                    occluded=True,
                    attempts=attempt,
                    reason=err,
                    pose_skew_ms=pose_match.get("skew_ms"),
                )
                # A complete frame timeout has already consumed the wait
                # budget. Let the controller reacquire from a fresh pose.
                if err == "wrist_frame_timeout":
                    return last_res
                self._sleep(0.08)
                continue
            last_seq = frame.seq
            last_bgr = bgr
            # Verify tear/corruption on the original raw 1x camera frame before any
            # white-balance or gain amplification. Never allow a torn frame to cast a vote.
            if not is_bgr_frame_clean(bgr):
                good.clear()
                last_res = WristAlignmentResult(
                    ok=False,
                    pawn_detected=False,
                    occluded=True,
                    frame_seq=frame.seq,
                    attempts=attempt,
                    reason="torn_or_invalid_frame",
                    pose_skew_ms=pose_match.get("skew_ms"),
                )
                if attempt + 2 <= max_attempts:
                    self._sleep(0.05)
                    continue
                return last_res
            balanced = _wrist_white_reference(bgr, c)
            sample, gain, light = _wrist_sample(balanced, c, closed=False)
            if light is not None:
                last_res = WristAlignmentResult(
                    ok=False, pawn_detected=False, reason="wrist_exposure_unstable",
                    frame_seq=frame.seq, attempts=attempt, diagnostics=light,
                    frame_path=self._save_frame(bgr, save_dir, f"wrist_preclose_light_s{frame.seq}.jpg"),
                )
                # Exposure and white balance can lag an approach. Use only
                # the remaining stationary samples, with two new votes.
                if attempt + 2 <= max_attempts:
                    good.clear()
                    self._sleep(0.05)
                    continue
                return last_res
            fk_mm = chess_transfer.pinch_board_mm(pose_match["positions"], board_cal)
            yaw_deg = _signed_jaw_yaw_board_deg(pose_match["positions"], board_cal)
            if gain != 1.0:
                # Raw camera frame `bgr` already passed is_bgr_frame_clean() above.
                # Analyze the gain-amplified sample and stability probes without re-running
                # fixed-1x tear thresholds on the scaled copies.
                res = _analyze_preclose_frame_clean(sample, fk_z_mm=float(fk_mm[2]), cal=c, jaw_yaw_deg=yaw_deg)
                if res.ok:
                    for factor in (0.94, 1.07):
                        probe = _analyze_preclose_frame_clean(
                            cv2.convertScaleAbs(balanced, alpha=gain * factor),
                            fk_z_mm=float(fk_mm[2]), cal=c, jaw_yaw_deg=yaw_deg,
                        )
                        if not probe.ok or math.hypot(
                            probe.df_err_mm - res.df_err_mm, probe.dr_err_mm - res.dr_err_mm
                        ) > 0.5 * c.pre_max_frame_spread_mm:
                            res = WristAlignmentResult(
                                ok=False, pawn_detected=False, reason="wrist_exposure_unstable",
                                frame_seq=frame.seq, attempts=attempt, diagnostics={"gain": gain, "probe": factor},
                                frame_path=self._save_frame(bgr, save_dir, f"wrist_preclose_light_s{frame.seq}.jpg"),
                            )
                            if attempt + 2 > max_attempts:
                                return res
                            good.clear()
                            break
            else:
                res = analyze_preclose_frame(sample, fk_z_mm=float(fk_mm[2]), cal=c, jaw_yaw_deg=yaw_deg)
            res.diagnostics["exposure_gain"] = gain
            res.frame_seq = frame.seq
            res.pose_skew_ms = pose_match.get("skew_ms")
            res.attempts = attempt
            last_res = res
            if res.ok and res.pawn_detected:
                good.append(res)
                if len(good) >= 2:
                    spread = math.hypot(good[-1].df_err_mm - good[-2].df_err_mm, good[-1].dr_err_mm - good[-2].dr_err_mm)
                    if spread <= c.pre_max_frame_spread_mm:
                        avg_df = 0.5 * (good[-1].df_err_mm + good[-2].df_err_mm)
                        avg_dr = 0.5 * (good[-1].dr_err_mm + good[-2].dr_err_mm)
                        avg_unc = max(0.5 * (good[-1].uncertainty_mm + good[-2].uncertainty_mm), 0.5 * spread)
                        fpath = self._save_frame(bgr, save_dir, f"wrist_preclose_s{frame.seq}.jpg")
                        pitch_tilt_deg = float(
                            chess_transfer.gripper_pitch_tilt_deg(
                                pose_match["positions"], board_cal=board_cal
                            )
                        )
                        max_tilt_deg = (
                            float(piece_spec.max_pitch_tilt_deg)
                            if (piece_spec is not None and piece_spec.max_pitch_tilt_deg is not None)
                            else 2.5
                        )
                        high_tilt = pitch_tilt_deg > max_tilt_deg
                        fk_z_val = float(good[-1].fk_z_mm) if good[-1].fk_z_mm is not None else float(c.pre_fk_z_ref_mm)
                        z_ref_mm = (
                            float(piece_spec.approach_z_mm) - 8.0
                            if (piece_spec is not None and float(piece_spec.approach_z_mm) > 49.0)
                            else float(c.pre_fk_z_ref_mm)
                        )
                        z_tol_mm = 16.0 if piece_spec is not None else 9.0
                        z_out_of_cal = abs(fk_z_val - z_ref_mm) > z_tol_mm
                        avg_score = 0.5 * (float(good[-1].score) + float(good[-2].score))
                        raw_radial = math.hypot(avg_df, avg_dr)
                        raw_clamped = (
                            abs(avg_df) > c.pre_max_correction_mm
                            or abs(avg_dr) > c.pre_max_correction_mm
                        )
                        outlier_untrusted = (
                            raw_radial > min(8.5, 1.5 * float(c.pre_max_correction_mm))
                            or (raw_clamped and avg_score < 0.65)
                        )
                        # Correction to ADD to arm target = -arm_err (gated to vertical grasps within Z/confidence bounds)
                        gated = high_tilt or z_out_of_cal or outlier_untrusted
                        raw_corr_df = 0.0 if gated else -avg_df
                        raw_corr_dr = 0.0 if gated else -avg_dr
                        clamped = (
                            abs(raw_corr_df) > c.pre_max_correction_mm
                            or abs(raw_corr_dr) > c.pre_max_correction_mm
                        )
                        app_df = max(-c.pre_max_correction_mm, min(c.pre_max_correction_mm, raw_corr_df))
                        app_dr = max(-c.pre_max_correction_mm, min(c.pre_max_correction_mm, raw_corr_dr))
                        if math.hypot(app_df, app_dr) < c.pre_deadband_mm:
                            app_df, app_dr = 0.0, 0.0
                        if high_tilt:
                            align_reason = f"preclose_verified_tilt_gate:{pitch_tilt_deg:.1f}deg"
                        elif z_out_of_cal:
                            align_reason = f"preclose_verified_z_gate:{fk_z_val:.1f}mm"
                        elif outlier_untrusted:
                            align_reason = f"preclose_verified_outlier_gate:{raw_radial:.1f}mm_s{avg_score:.2f}"
                        else:
                            align_reason = "preclose_verified_2frame"
                        return WristAlignmentResult(
                            ok=True,
                            pawn_detected=True,
                            df_err_mm=round(avg_df, 3),
                            dr_err_mm=round(avg_dr, 3),
                            applied_df_mm=round(app_df, 3),
                            applied_dr_mm=round(app_dr, 3),
                            uncertainty_mm=round(avg_unc, 3),
                            score=round(avg_score, 3),
                            u_head=good[-1].u_head,
                            v_head=good[-1].v_head,
                            fk_z_mm=good[-1].fk_z_mm,
                            pose_skew_ms=good[-1].pose_skew_ms,
                            frame_seq=frame.seq,
                            attempts=attempt,
                            reacquired=attempt > 2,
                            occluded=False,
                            clamped=clamped,
                            reason=align_reason,
                            frame_path=fpath,
                            diagnostics={
                                **good[-1].diagnostics,
                                "frame_spread_mm": round(spread, 3),
                                "pitch_tilt_deg": round(pitch_tilt_deg, 2),
                                "z_out_of_cal": z_out_of_cal,
                                "outlier_untrusted": outlier_untrusted,
                            },
                        )
            else:
                good.clear()
            self._sleep(0.05)

        fpath = self._save_frame(last_bgr, save_dir, "wrist_preclose_failed.jpg")
        if last_res is not None:
            last_res.frame_path = fpath
            last_res.attempts = max(2, int(max_attempts))
            last_res.ok = False
            if last_res.reason == "preclose_pawn_aligned":
                last_res.reason = "preclose_frame_spread_exceeded"
            return last_res
        return WristAlignmentResult(
            ok=False,
            pawn_detected=False,
            occluded=True,
            attempts=max(2, int(max_attempts)),
            reason="wrist_preclose_unavailable",
            frame_path=fpath,
        )

    def verify_grasp_after_lift(
        self,
        arm: Any,
        *,
        board_cal: Any | None = None,
        held_gripper_pct: float | None = None,
        after_mono: float | None = None,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        lift_reference: LiftReference | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> WristGraspVerification:
        """Verify piece presence between the jaw pads after close or lift."""
        if piece_spec is not None:
            return self._verify_piece_grasp_after_lift(
                arm,
                piece_spec=piece_spec,
                held_gripper_pct=held_gripper_pct,
                after_mono=after_mono,
                max_attempts=max_attempts,
                save_dir=save_dir,
                lift_reference=lift_reference,
            )
        del board_cal
        reference_summary: dict[str, Any] | None = None
        if lift_reference is not None:
            has_provenance = bool(
                lift_reference.contact_method is not None
                or lift_reference.method_gaps
                or lift_reference.contact_diagnostics.get("method_gaps_explicit")
            )
            reference_summary = {
                "source": "explicit" if has_provenance else "untagged",
                "contact_method": lift_reference.contact_method,
                "contact_gap_px": round(float(lift_reference.contact_gap_px), 1),
                "trustworthy_gaps": lift_reference.trustworthy_gaps(),
                "contact_frame_seq": lift_reference.contact_frame_seq,
                "contact_diagnostics": dict(lift_reference.contact_diagnostics),
            }
        t_gate = float(after_mono) if after_mono is not None else time.monotonic()
        first_gap: float | None = None
        first_grip: tuple[bool, str] | None = None
        first_detector: str | None = None
        first_method_gaps: dict[str, float] = {}
        first_ref_diag: dict[str, Any] = {}
        light_failure: WristGraspVerification | None = None
        last_res: WristGraspVerification | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None
        limit = max(2, int(max_attempts))
        recovery = lift_reference if limit >= 4 else None
        remeter_ineligible_reason: str | None = (
            "no_lift_reference"
            if lift_reference is None
            else ("max_attempts_below_4" if limit < 4 else None)
        )
        weak_frames: list[dict[str, Any]] = []
        attempts_log: list[dict[str, Any]] = []
        previous_time = t_gate

        for attempt in range(1, limit + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                if recovery is not None:
                    recovery = None
                    remeter_ineligible_reason = f"capture_error:{err}"
                cap_cls = classify_wrist_failure({}, reason=err, ok=False, held=False, cal=self.calibration)
                attempts_log.append({
                    "attempt": attempt,
                    "phase": "ordinary",
                    "seq": getattr(frame, "seq", None) if frame is not None else None,
                    "pose_skew_ms": pose_match.get("skew_ms"),
                    "outcome": "capture_error",
                    "rejection_reason": err,
                    "failure_class": cap_cls["category"],
                    "failure_subcategory": cap_cls["subcategory"],
                })
                last_res = WristGraspVerification(
                    ok=False,
                    held=False,
                    attempts=attempt,
                    reason=err,
                    pose_skew_ms=pose_match.get("skew_ms"),
                    diagnostics={
                        "failure_classification": cap_cls,
                        "attempts_log": attempts_log,
                        **({"reference": reference_summary} if reference_summary is not None else {}),
                        **({"remeter_ineligible_reason": remeter_ineligible_reason}
                           if remeter_ineligible_reason is not None else {}),
                    },
                )
                if err == "wrist_frame_timeout":
                    return last_res
                self._sleep(0.08)
                continue
            exposure = float(getattr(frame, "t_exposure_mono", 0.0))
            if recovery is not None:
                pose_issue = _diagnose_lift_pose_mismatch(
                    recovery, frame, pose_match, previous_time=previous_time, previous_seq=last_seq,
                )
                if pose_issue is not None:
                    pose_cls = classify_wrist_failure(
                        {"pose_detail": pose_issue},
                        reason="unconfirmed_lift_pose",
                        ok=False,
                        held=False,
                        cal=self.calibration,
                    )
                    attempts_log.append({
                        "attempt": attempt,
                        "phase": "ordinary",
                        "seq": frame.seq,
                        "t_exposure_mono": round(exposure, 4),
                        "pose_skew_ms": pose_match.get("skew_ms"),
                        "outcome": "unconfirmed_lift_pose",
                        "rejection_reason": pose_issue["failure"],
                        "failure_class": pose_cls["category"],
                        "failure_subcategory": pose_cls["subcategory"],
                        "pose_detail": pose_issue,
                    })
                    return WristGraspVerification(
                        False,
                        False,
                        reason="unconfirmed_lift_pose",
                        frame_seq=frame.seq,
                        attempts=attempt,
                        diagnostics={
                            "pose_detail": pose_issue,
                            "failure_classification": pose_cls,
                            "attempts_log": attempts_log,
                            **({"reference": reference_summary} if reference_summary is not None else {}),
                        },
                    )
                previous_time = exposure
            last_seq = frame.seq
            last_bgr = bgr
            sample, gain, light, contacts = _closed_wrist_sample(bgr, self.calibration, held_gripper_pct)
            if light is not None:
                contradictory = _contradictory_light(light)
                weak = (not contradictory) and _weak_columns(light)
                probe_obj = light.get("probe", light)
                contact_cols = probe_obj.get("contact_columns") if isinstance(probe_obj, Mapping) else None
                diag_pink = _diagnostic_pink_gap(bgr, self.calibration)
                light_cls = classify_wrist_failure(
                    light,
                    reason="wrist_exposure_unstable",
                    ok=False,
                    held=False,
                    frame=bgr,
                    cal=self.calibration,
                )
                if recovery is not None:
                    if not weak:
                        recovery = None
                        remeter_ineligible_reason = (
                            "contradictory_light" if contradictory else "non_weak_light_failure"
                        )
                    else:
                        weak_frames.append({
                            "seq": frame.seq,
                            **light,
                            **({"paired_pink_gap_px": diag_pink} if diag_pink is not None else {}),
                        })
                attempts_log.append({
                    "attempt": attempt,
                    "phase": "ordinary",
                    "seq": frame.seq,
                    "t_exposure_mono": round(exposure, 4) if exposure else None,
                    "pose_skew_ms": pose_match.get("skew_ms"),
                    "outcome": "light_reject",
                    "detector": light.get("rim_detector")
                    or ("shadow" if (contact_cols is not None or "shadow_rim" in light) else None),
                    "paired_pink_gap_px": diag_pink,
                    "contradictory": contradictory,
                    "weak_columns": weak,
                    "contact_columns": contact_cols,
                    "probe_scale": light.get("probe_scale"),
                    "shadow_rim": light.get("shadow_rim"),
                    "rejection_reason": (
                        "contradictory_light"
                        if contradictory
                        else ("weak_shadow_columns" if weak else "non_weak_light_failure")
                    ),
                    "failure_class": light_cls["category"],
                    "failure_subcategory": light_cls["subcategory"],
                })
                light_failure = WristGraspVerification(
                    ok=False,
                    held=False,
                    reason="wrist_exposure_unstable",
                    frame_seq=frame.seq,
                    attempts=attempt,
                    diagnostics={**dict(light), "failure_classification": light_cls},
                    frame_path=self._save_frame(bgr, save_dir, f"wrist_grasp_light_s{frame.seq}.jpg"),
                )
                # Reacquire weak pad signal at the same pose only. A
                # contradictory gap or rim is a hard stop.
                if contradictory:
                    light_failure.diagnostics["attempts_log"] = attempts_log
                    if reference_summary is not None:
                        light_failure.diagnostics["reference"] = reference_summary
                    if remeter_ineligible_reason is not None:
                        light_failure.diagnostics["remeter_ineligible_reason"] = remeter_ineligible_reason
                    return light_failure
                if attempt < limit:
                    self._sleep(0.04)
                continue
            if recovery is not None:
                recovery = None
                remeter_ineligible_reason = "mixed_with_ordinary_vote"
            detector = "shadow" if contacts is not None else "pink"
            res = analyze_grasp_verify_frame(sample, cal=self.calibration, _contacts=contacts)
            res.diagnostics["detector"] = detector
            if contacts is not None and contacts.get("pad_mode"):
                res.diagnostics["pad_mode"] = contacts["pad_mode"]
            res.diagnostics["exposure_gain"] = gain
            res.frame_seq = frame.seq
            res.pose_skew_ms = pose_match.get("skew_ms")
            res.attempts = attempt
            if held_gripper_pct is not None:
                res.diagnostics["held_gripper_pct"] = round(float(held_gripper_pct), 3)
            frame_method_gaps: dict[str, float] = {}
            frame_ref_diag: dict[str, Any] = {}
            if res.ok and res.held and res.grip_type == "plinth":
                if detector == "shadow":
                    frame_method_gaps["shadow"] = round(float(res.gap_px), 1)
                    if isinstance(bgr, np.ndarray):
                        pk_gap, pk_diag = _trustworthy_pink_reference(bgr, self.calibration)
                        if pk_gap is not None:
                            frame_method_gaps["pink"] = pk_gap
                        else:
                            frame_ref_diag["pink_aux"] = pk_diag
                else:
                    pk_gap, pk_diag = _trustworthy_pink_reference(bgr, self.calibration)
                    if pk_gap is not None:
                        frame_method_gaps["pink"] = pk_gap
                    else:
                        frame_ref_diag["pink_reference"] = pk_diag
                    if isinstance(bgr, np.ndarray):
                        sh_gap, sh_diag = _trustworthy_shadow_reference(
                            bgr, self.calibration, held_gripper_pct
                        )
                        if sh_gap is not None:
                            frame_method_gaps["shadow"] = sh_gap
                        else:
                            frame_ref_diag["shadow_aux"] = sh_diag
            last_res = res
            if res.ok:
                current_grip = (res.held, res.grip_type)
                if first_grip is not None:
                    grip_class_mismatch = first_grip != current_grip
                    primary_switched = first_detector != detector
                    common_methods = [
                        m
                        for m in ("shadow", "pink")
                        if m in first_method_gaps and m in frame_method_gaps
                    ]
                    inter_vote_deltas = {
                        m: round(float(frame_method_gaps[m]) - float(first_method_gaps[m]), 1)
                        for m in common_methods
                    }
                    inter_vote_conflicts = {
                        m: d for m, d in inter_vote_deltas.items() if abs(d) > 10.0
                    }
                    # When primary detectors switch between Vote 1 and Vote 2, require at least
                    # one common trustworthy detector (shadow or pink) measured cleanly on BOTH
                    # votes and agreeing within <= 10.0 px on EVERY common detector. Never compare
                    # shadow against pink; hold unresolved when no matching detector exists.
                    detector_mismatch = primary_switched and (
                        not res.held or not common_methods
                    )
                    gap_conflict = (
                        (
                            not primary_switched
                            and first_gap is not None
                            and res.held
                            and abs(first_gap - res.gap_px) > 10.0
                        )
                        or (primary_switched and bool(common_methods) and bool(inter_vote_conflicts))
                    )
                    if grip_class_mismatch or detector_mismatch or gap_conflict:
                        attempts_log.append({
                            "attempt": attempt,
                            "phase": "ordinary",
                            "seq": frame.seq,
                            "t_exposure_mono": round(exposure, 4) if exposure else None,
                            "pose_skew_ms": pose_match.get("skew_ms"),
                            "outcome": "vote_conflict",
                            "detector": detector,
                            "held": res.held,
                            "grip_type": res.grip_type,
                            "gap_px": res.gap_px,
                            "method_gaps": frame_method_gaps,
                            "rejection_reason": (
                                "grip_class_mismatch"
                                if grip_class_mismatch
                                else ("detector_mismatch" if detector_mismatch else "gap_conflict")
                            ),
                            **({"inter_vote_deltas_px": inter_vote_deltas} if inter_vote_deltas else {}),
                            **({"inter_vote_conflicts_px": inter_vote_conflicts} if inter_vote_conflicts else {}),
                        })
                        conflict_diag = {
                            "conflicting_grips": True,
                            "detector_mismatch": detector_mismatch,
                            "first_detector": first_detector,
                            "second_detector": detector,
                            "first_gap": first_gap,
                            "second_gap": res.gap_px,
                            "first_method_gaps": dict(first_method_gaps),
                            "second_method_gaps": dict(frame_method_gaps),
                            **({"inter_vote_deltas_px": inter_vote_deltas} if inter_vote_deltas else {}),
                            **({"inter_vote_conflicts_px": inter_vote_conflicts} if inter_vote_conflicts else {}),
                            "attempts_log": attempts_log,
                            **({"reference": reference_summary} if reference_summary is not None else {}),
                        }
                        conflict_cls = classify_wrist_failure(
                            conflict_diag,
                            reason="wrist_exposure_unstable",
                            ok=False,
                            held=False,
                            frame=bgr,
                            cal=self.calibration,
                        )
                        attempts_log[-1]["failure_class"] = conflict_cls["category"]
                        attempts_log[-1]["failure_subcategory"] = conflict_cls["subcategory"]
                        conflict_diag["failure_classification"] = conflict_cls
                        return WristGraspVerification(
                            ok=False,
                            held=False,
                            reason="wrist_exposure_unstable",
                            frame_seq=frame.seq,
                            attempts=attempt,
                            diagnostics=conflict_diag,
                            frame_path=self._save_frame(bgr, save_dir, f"wrist_conflict_s{frame.seq}.jpg"),
                        )
                    confirmed_gaps: dict[str, float] = {}
                    gap_pairs: dict[str, list[float]] = {}
                    for method_name in ("shadow", "pink"):
                        if (
                            method_name in first_method_gaps
                            and method_name in frame_method_gaps
                            and abs(first_method_gaps[method_name] - frame_method_gaps[method_name]) <= 10.0
                        ):
                            confirmed_gaps[method_name] = frame_method_gaps[method_name]
                            gap_pairs[method_name] = [
                                first_method_gaps[method_name],
                                frame_method_gaps[method_name],
                            ]
                    combined_ref_diag: dict[str, Any] = {}
                    if first_ref_diag:
                        combined_ref_diag["first_vote"] = first_ref_diag
                    if frame_ref_diag:
                        combined_ref_diag["second_vote"] = frame_ref_diag
                    if gap_pairs:
                        combined_ref_diag["method_gap_pairs"] = gap_pairs
                    attempts_log.append({
                        "attempt": attempt,
                        "phase": "ordinary",
                        "seq": frame.seq,
                        "t_exposure_mono": round(exposure, 4) if exposure else None,
                        "pose_skew_ms": pose_match.get("skew_ms"),
                        "outcome": "vote_confirmed",
                        "detector": detector,
                        "held": res.held,
                        "grip_type": res.grip_type,
                        "gap_px": res.gap_px,
                        "method_gaps": confirmed_gaps,
                        **({"primary_detectors_switched": True, "first_detector": first_detector, "matched_detectors": list(common_methods)} if primary_switched else {}),
                    })
                    res.diagnostics["method_gaps"] = confirmed_gaps
                    if primary_switched:
                        res.diagnostics["primary_detectors_switched"] = True
                        res.diagnostics["first_detector"] = first_detector
                        res.diagnostics["second_detector"] = detector
                        res.diagnostics["matched_detectors"] = list(common_methods)
                        res.diagnostics["inter_vote_deltas_px"] = inter_vote_deltas
                    if combined_ref_diag:
                        res.diagnostics["reference_diagnostics"] = combined_ref_diag
                    res.diagnostics["attempts_log"] = attempts_log
                    if res.ok and res.held and res.grip_type == "plinth" and isinstance(bgr, np.ndarray):
                        t_anchor, t_anchor_diag = _build_contact_temporal_anchor(
                            bgr,
                            self.calibration,
                            frame_seq=frame.seq,
                            t_exposure_mono=exposure if exposure else None,
                        )
                        if t_anchor is not None:
                            setattr(res, "_temporal_anchor", t_anchor)
                        res.diagnostics["temporal_anchor"] = t_anchor_diag
                    if reference_summary is not None:
                        pre_cmp: dict[str, Any] = dict(reference_summary)
                        ref_gaps = lift_reference.trustworthy_gaps() if lift_reference is not None else {}
                        method_checks: dict[str, dict[str, Any]] = {}
                        conflict_method: str | None = None
                        conflict_delta: float | None = None
                        if lift_reference is not None and res.held:
                            # Guard BOTH ordinary held votes against pre-lift for every common
                            # trustworthy detector without stopping at the first common method.
                            for cmp_m in ("shadow", "pink"):
                                if cmp_m not in ref_gaps:
                                    continue
                                v1 = first_method_gaps.get(cmp_m)
                                v2 = frame_method_gaps.get(cmp_m)
                                vote_vals = [v for v in (v1, v2) if v is not None]
                                if not vote_vals:
                                    continue
                                ref_g = float(ref_gaps[cmp_m])
                                deltas = [round(float(v) - ref_g, 1) for v in vote_vals]
                                method_checks[cmp_m] = {
                                    "reference_gap_px": ref_g,
                                    "vote_gaps_px": [round(float(v), 1) for v in vote_vals],
                                    "vote_deltas_px": deltas,
                                    "both_votes_matched": bool(v1 is not None and v2 is not None),
                                }
                                if conflict_method is None:
                                    for v, d in zip(vote_vals, deltas):
                                        if abs(float(v) - ref_g) > 10.0:
                                            conflict_method = cmp_m
                                            conflict_delta = d
                                            break
                            # Primary same-detector comparison across before_lift + BOTH post-lift
                            # votes (valid when all 3 frames ran the same probe-verified detector).
                            if lift_reference.contact_method in ("shadow", "pink"):
                                cm = lift_reference.contact_method
                                ref_g = float(ref_gaps.get(cm, lift_reference.contact_gap_px))
                                if not primary_switched and cm == detector:
                                    vote_vals = [
                                        v for v in (first_gap, float(res.gap_px)) if v is not None
                                    ]
                                    deltas = [round(float(v) - ref_g, 1) for v in vote_vals]
                                    if cm not in method_checks or len(vote_vals) > len(
                                        method_checks[cm]["vote_gaps_px"]
                                    ):
                                        method_checks[cm] = {
                                            "reference_gap_px": ref_g,
                                            "vote_gaps_px": [round(float(v), 1) for v in vote_vals],
                                            "vote_deltas_px": deltas,
                                            "both_votes_matched": len(vote_vals) == 2,
                                        }
                                    if conflict_method is None:
                                        for v, d in zip(vote_vals, deltas):
                                            if abs(float(v) - ref_g) > 10.0:
                                                conflict_method = cm
                                                conflict_delta = d
                                                break
                                elif primary_switched:
                                    # Still check whichever single vote used cm as primary so a
                                    # >10 px conflict on that vote can never go undetected.
                                    single_vals = [
                                        v
                                        for det_i, v in ((first_detector, first_gap), (detector, float(res.gap_px)))
                                        if det_i == cm and v is not None
                                    ]
                                    if single_vals and cm not in method_checks:
                                        deltas = [round(float(v) - ref_g, 1) for v in single_vals]
                                        method_checks[cm] = {
                                            "reference_gap_px": ref_g,
                                            "vote_gaps_px": [round(float(v), 1) for v in single_vals],
                                            "vote_deltas_px": deltas,
                                            "both_votes_matched": False,
                                        }
                                        if conflict_method is None:
                                            for v, d in zip(single_vals, deltas):
                                                if abs(float(v) - ref_g) > 10.0:
                                                    conflict_method = cm
                                                    conflict_delta = d
                                                    break
                        matched_both_votes_methods = [
                            m for m, info in method_checks.items() if info.get("both_votes_matched")
                        ]
                        if method_checks:
                            pre_cmp["method_checks"] = method_checks
                            pre_cmp["matched_methods"] = matched_both_votes_methods
                            lead_m = (
                                conflict_method
                                or (
                                    detector
                                    if detector in matched_both_votes_methods
                                    else (
                                        matched_both_votes_methods[0]
                                        if matched_both_votes_methods
                                        else next(iter(method_checks))
                                    )
                                )
                            )
                            pre_cmp["comparison_method"] = lead_m
                            pre_cmp["delta_px"] = (
                                conflict_delta
                                if conflict_delta is not None
                                else method_checks[lead_m]["vote_deltas_px"][-1]
                            )
                        grip_mismatch = bool(
                            lift_reference is not None
                            and res.held
                            and lift_reference.contact_gap_px >= self.calibration.plinth_min_gap_px
                            and res.grip_type != "plinth"
                        )
                        gap_conflict_ref = bool(res.held and conflict_method is not None)
                        unmatched_ref = bool(
                            lift_reference is not None
                            and res.held
                            and not grip_mismatch
                            and not gap_conflict_ref
                            and not matched_both_votes_methods
                        )
                        if grip_mismatch or gap_conflict_ref or unmatched_ref:
                            conflict_reason = (
                                "reference_grip_type_conflict"
                                if grip_mismatch
                                else (
                                    "reference_gap_conflict"
                                    if gap_conflict_ref
                                    else "unmatched_reference_detector"
                                )
                            )
                            pre_cmp["conflict_reason"] = conflict_reason
                            attempts_log[-1]["outcome"] = "reference_geometry_conflict"
                            attempts_log[-1]["rejection_reason"] = conflict_reason
                            ref_conflict_diag = {
                                "conflicting_grips": True,
                                "incompatible_lift_geometry": True,
                                "detector": detector,
                                "grip_type": res.grip_type,
                                "gap_px": res.gap_px,
                                "pre_lift_reference": pre_cmp,
                                "attempts_log": attempts_log,
                            }
                            ref_conflict_cls = classify_wrist_failure(
                                ref_conflict_diag,
                                reason="wrist_exposure_unstable",
                                ok=False,
                                held=False,
                                frame=bgr,
                                cal=self.calibration,
                            )
                            attempts_log[-1]["failure_class"] = ref_conflict_cls["category"]
                            attempts_log[-1]["failure_subcategory"] = ref_conflict_cls["subcategory"]
                            ref_conflict_diag["failure_classification"] = ref_conflict_cls
                            return WristGraspVerification(
                                ok=False,
                                held=False,
                                reason="wrist_exposure_unstable",
                                frame_seq=frame.seq,
                                attempts=attempt,
                                diagnostics=ref_conflict_diag,
                                frame_path=self._save_frame(bgr, save_dir, f"wrist_conflict_s{frame.seq}.jpg"),
                            )
                        res.diagnostics["pre_lift_reference"] = pre_cmp
                    if res.held and inter_vote_conflicts:
                        # Secondary common trustworthy detector disagreed >10 px between votes
                        # even though primary detector and pre-lift did not already flag it.
                        attempts_log[-1]["outcome"] = "vote_conflict"
                        attempts_log[-1]["rejection_reason"] = "secondary_inter_vote_gap_conflict"
                        sec_conflict_diag = {
                            "conflicting_grips": True,
                            "detector_mismatch": False,
                            "first_detector": first_detector,
                            "second_detector": detector,
                            "first_gap": first_gap,
                            "second_gap": res.gap_px,
                            "first_method_gaps": dict(first_method_gaps),
                            "second_method_gaps": dict(frame_method_gaps),
                            "inter_vote_deltas_px": inter_vote_deltas,
                            "inter_vote_conflicts_px": inter_vote_conflicts,
                            "attempts_log": attempts_log,
                            **({"reference": reference_summary} if reference_summary is not None else {}),
                        }
                        sec_conflict_cls = classify_wrist_failure(
                            sec_conflict_diag,
                            reason="wrist_exposure_unstable",
                            ok=False,
                            held=False,
                            frame=bgr,
                            cal=self.calibration,
                        )
                        attempts_log[-1]["failure_class"] = sec_conflict_cls["category"]
                        attempts_log[-1]["failure_subcategory"] = sec_conflict_cls["subcategory"]
                        sec_conflict_diag["failure_classification"] = sec_conflict_cls
                        return WristGraspVerification(
                            ok=False,
                            held=False,
                            reason="wrist_exposure_unstable",
                            frame_seq=frame.seq,
                            attempts=attempt,
                            diagnostics=sec_conflict_diag,
                            frame_path=self._save_frame(bgr, save_dir, f"wrist_conflict_s{frame.seq}.jpg"),
                        )
                    res.frame_path = self._save_frame(bgr, save_dir, f"wrist_grasp_verify_s{frame.seq}.jpg")
                    return res
                first_grip = current_grip
                first_detector = detector
                first_gap = float(res.gap_px) if res.held else None
                first_method_gaps = frame_method_gaps
                first_ref_diag = frame_ref_diag
                attempts_log.append({
                    "attempt": attempt,
                    "phase": "ordinary",
                    "seq": frame.seq,
                    "t_exposure_mono": round(exposure, 4) if exposure else None,
                    "pose_skew_ms": pose_match.get("skew_ms"),
                    "outcome": "vote_first",
                    "detector": detector,
                    "held": res.held,
                    "grip_type": res.grip_type,
                    "gap_px": res.gap_px,
                    "method_gaps": frame_method_gaps,
                    **({"reference_diagnostics": frame_ref_diag} if frame_ref_diag else {}),
                })
            else:
                attempts_log.append({
                    "attempt": attempt,
                    "phase": "ordinary",
                    "seq": frame.seq,
                    "t_exposure_mono": round(exposure, 4) if exposure else None,
                    "pose_skew_ms": pose_match.get("skew_ms"),
                    "outcome": "vote_not_ok",
                    "detector": detector,
                    "rejection_reason": res.reason,
                })
            self._sleep(0.04)

        if light_failure is not None and recovery is not None and len(weak_frames) == limit:
            return self._remeter_lift(
                arm, recovery, light_failure, weak_frames, previous_time, save_dir,
                attempts_log=attempts_log, reference_summary=reference_summary,
            )
        if light_failure is not None:
            light_failure.diagnostics["attempts_log"] = attempts_log
            if reference_summary is not None:
                light_failure.diagnostics["reference"] = reference_summary
            if remeter_ineligible_reason is not None:
                light_failure.diagnostics["remeter_ineligible_reason"] = remeter_ineligible_reason
            if first_grip is not None:
                light_failure.diagnostics["first_vote"] = {
                    "detector": first_detector,
                    "held": first_grip[0],
                    "grip_type": first_grip[1],
                    "gap_px": first_gap,
                }
            return light_failure
        if first_grip is not None:
            insuff_diag = {
                "insufficient_votes": True,
                "first_vote": {
                    "detector": first_detector,
                    "held": first_grip[0],
                    "grip_type": first_grip[1],
                    "gap_px": first_gap,
                },
                "attempts_log": attempts_log,
                **({"reference": reference_summary} if reference_summary is not None else {}),
            }
            insuff_diag["failure_classification"] = classify_wrist_failure(
                insuff_diag,
                reason="wrist_exposure_unstable",
                ok=False,
                held=False,
                cal=self.calibration,
            )
            return WristGraspVerification(
                ok=False,
                held=False,
                reason="wrist_exposure_unstable",
                diagnostics=insuff_diag,
            )
        fpath = self._save_frame(last_bgr, save_dir, "wrist_grasp_verify.jpg")
        if last_res is not None:
            last_res.frame_path = fpath
            last_res.diagnostics["attempts_log"] = attempts_log
            if reference_summary is not None:
                last_res.diagnostics["reference"] = reference_summary
            if not (last_res.ok and last_res.held):
                last_res.diagnostics["failure_classification"] = classify_wrist_failure(
                    last_res, frame=last_bgr, cal=self.calibration
                )
            return last_res
        unavail_diag = {
            "attempts_log": attempts_log,
            **({"reference": reference_summary} if reference_summary is not None else {}),
        }
        unavail_diag["failure_classification"] = classify_wrist_failure(
            unavail_diag,
            reason="wrist_unavailable",
            ok=False,
            held=False,
            cal=self.calibration,
        )
        return WristGraspVerification(
            ok=False,
            held=False,
            attempts=max(2, int(max_attempts)),
            reason="wrist_unavailable",
            diagnostics=unavail_diag,
        )

    def _remeter_lift(
        self,
        arm: Any,
        reference: LiftReference,
        failure: WristGraspVerification,
        weak_frames: list[dict],
        previous_time: float,
        save_dir: Path | None,
        *,
        attempts_log: list[dict[str, Any]] | None = None,
        reference_summary: dict[str, Any] | None = None,
    ) -> WristGraspVerification:
        """One fresh pair only. Neither old frames nor ordinary votes can be reused."""
        gate = max(time.monotonic(), previous_time)
        previous_seq = failure.frame_seq
        opening = reference.pose["gripper"]
        votes: list[dict[str, Any]] = []
        log = list(attempts_log) if attempts_log is not None else []
        ref_gaps = reference.trustworthy_gaps()
        has_temporal_fallback = bool(
            reference.temporal_anchor is not None and reference.contact_method == "pink"
        )
        ref_info = reference_summary if reference_summary is not None else {
            "source": "explicit",
            "contact_method": reference.contact_method,
            "contact_gap_px": round(float(reference.contact_gap_px), 1),
            "trustworthy_gaps": ref_gaps,
            "contact_frame_seq": reference.contact_frame_seq,
            "contact_diagnostics": dict(reference.contact_diagnostics),
        }
        failure.diagnostics = dict(
            failure.diagnostics,
            remeter="unresolved",
            weak_frames=weak_frames,
            votes=votes,
            reference=ref_info,
            attempts_log=log,
        )
        def _fail_remeter(frame_img: Any = None) -> WristGraspVerification:
            f_cls = classify_wrist_failure(failure, frame=frame_img, cal=self.calibration)
            failure.diagnostics["failure_classification"] = f_cls
            if log:
                log[-1]["failure_class"] = f_cls["category"]
                log[-1]["failure_subcategory"] = f_cls["subcategory"]
            return failure

        if not ref_gaps and not has_temporal_fallback:
            failure.diagnostics["remeter_failure"] = "untrusted_contact_reference"
            failure.diagnostics["remeter_rejection"] = {
                "reason": "untrusted_contact_reference",
                "reference_method": reference.contact_method,
                "reference_gap_px": round(float(reference.contact_gap_px), 1),
                "trustworthy_gaps": ref_gaps,
            }
            return _fail_remeter()
        seen_remeter_shas: set[str] = set()
        for _ in range(2):
            frame, image, match, err = self.capture_matched_frame(
                arm, after_mono=gate, after_seq=previous_seq, timeout_s=.5, max_torn_skips=1,
            )
            failure.attempts += 1
            if frame is None or image is None or err != "ok":
                log.append({
                    "attempt": failure.attempts,
                    "phase": "remeter",
                    "seq": getattr(frame, "seq", None) if frame is not None else None,
                    "pose_skew_ms": match.get("skew_ms"),
                    "outcome": "capture_error",
                    "rejection_reason": err,
                })
                failure.diagnostics["remeter_failure"] = err
                return _fail_remeter(image)
            pose_issue = _diagnose_lift_pose_mismatch(
                reference, frame, match, previous_time=gate, previous_seq=previous_seq,
            )
            if pose_issue is not None:
                log.append({
                    "attempt": failure.attempts,
                    "phase": "remeter",
                    "seq": frame.seq,
                    "t_exposure_mono": round(float(getattr(frame, "t_exposure_mono", 0.0)), 4),
                    "pose_skew_ms": match.get("skew_ms"),
                    "outcome": "unconfirmed_lift_pose",
                    "rejection_reason": pose_issue["failure"],
                    "pose_detail": pose_issue,
                })
                failure.diagnostics["remeter_failure"] = "unconfirmed_lift_pose"
                failure.diagnostics["remeter_rejection"] = pose_issue
                return _fail_remeter(image)
            gate, previous_seq = frame.t_exposure_mono, frame.seq
            path = self._save_frame(image, save_dir, f"wrist_remeter_s{frame.seq}.jpg")
            # A fresh exposure may already be usable. Never reinterpret a
            # negative or a gap/rim conflict by adjusting the reference.
            sample, gain, light, contacts = _closed_wrist_sample(image, self.calibration, opening)
            adjusted = light is not None and not _contradictory_light(light) and _weak_columns(light)
            if adjusted:
                sample, gain, light, contacts = _closed_wrist_sample(
                    image, self.calibration, opening, remeter=True,
                )
            if light is not None or not contacts or (adjusted and contacts.get("dark_limit", 34.) <= 34.):
                diag_pink = _diagnostic_pink_gap(image, self.calibration)
                rej_reason = light or "no_shadow_reference"
                log.append({
                    "attempt": failure.attempts,
                    "phase": "remeter",
                    "seq": frame.seq,
                    "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                    "pose_skew_ms": match.get("skew_ms"),
                    "outcome": "remeter_rejected",
                    "adjusted": adjusted,
                    "paired_pink_gap_px": diag_pink,
                    "rejection_reason": (
                        "shadow_rim"
                        if isinstance(light, Mapping) and "shadow_rim" in light
                        else ("no_shadow_reference" if light is None else "remeter_light_reject")
                    ),
                    "detail": rej_reason,
                })
                failure.diagnostics["remeter_failure"] = rej_reason
                return _fail_remeter(image)
            vote = analyze_grasp_verify_frame(sample, cal=self.calibration, _contacts=contacts)
            if not (vote.ok and vote.held and vote.grip_type == "plinth"):
                rej = {
                    "seq": frame.seq,
                    "reason": "not_plinth_held",
                    "vote_ok": vote.ok,
                    "vote_held": vote.held,
                    "vote_grip_type": vote.grip_type,
                    "vote_detector": "shadow",
                    "shadow_gap_px": vote.gap_px,
                    "vote_reason": vote.reason,
                }
                log.append({
                    "attempt": failure.attempts,
                    "phase": "remeter",
                    "seq": frame.seq,
                    "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                    "pose_skew_ms": match.get("skew_ms"),
                    "outcome": "remeter_rejected",
                    "detector": "shadow",
                    "gap_px": vote.gap_px,
                    "adjusted": adjusted,
                    "rejection_reason": "not_plinth_held",
                })
                failure.diagnostics["remeter_failure"] = "conflicting_grip"
                failure.diagnostics["remeter_rejection"] = rej
                return _fail_remeter(image)

            # Same-method pre/post-lift comparison only: never subtract a shadow gap from a pink gap.
            # Guard against exact duplicate pixels replayed from contact OR reissued across the two
            # post-lift remeter votes under distinct seq/timestamps.
            if isinstance(image, np.ndarray):
                cur_sha = hashlib.sha256(image.tobytes()).hexdigest()
                if reference.temporal_anchor is not None and cur_sha == reference.temporal_anchor.frame_sha256:
                    rej = {
                        "seq": frame.seq,
                        "reason": "duplicate_contact_frame",
                        "vote_detector": "shadow",
                        "shadow_gap_px": vote.gap_px,
                    }
                    log.append({
                        "attempt": failure.attempts,
                        "phase": "remeter",
                        "seq": frame.seq,
                        "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                        "pose_skew_ms": match.get("skew_ms"),
                        "outcome": "remeter_rejected",
                        "detector": "shadow",
                        "gap_px": vote.gap_px,
                        "adjusted": adjusted,
                        "rejection_reason": "duplicate_contact_frame",
                    })
                    failure.diagnostics["remeter_failure"] = "duplicate_contact_frame"
                    failure.diagnostics["remeter_rejection"] = rej
                    return _fail_remeter(image)
                if cur_sha in seen_remeter_shas:
                    rej = {
                        "seq": frame.seq,
                        "reason": "duplicate_remeter_frame",
                        "vote_detector": "shadow",
                        "shadow_gap_px": vote.gap_px,
                    }
                    log.append({
                        "attempt": failure.attempts,
                        "phase": "remeter",
                        "seq": frame.seq,
                        "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                        "pose_skew_ms": match.get("skew_ms"),
                        "outcome": "remeter_rejected",
                        "detector": "shadow",
                        "gap_px": vote.gap_px,
                        "adjusted": adjusted,
                        "rejection_reason": "duplicate_remeter_frame",
                    })
                    failure.diagnostics["remeter_failure"] = "duplicate_remeter_frame"
                    failure.diagnostics["remeter_rejection"] = rej
                    return _fail_remeter(image)
                seen_remeter_shas.add(cur_sha)

            pink_diag: dict[str, Any] | None = None
            temporal_diag: dict[str, Any] | None = None
            ref_gap: float | None
            if "shadow" in ref_gaps:
                cmp_method = "shadow"
                ref_gap = ref_gaps["shadow"]
                post_gap = float(vote.gap_px)
            elif "pink" in ref_gaps:
                post_pink, pink_diag = _trustworthy_pink_reference(image, self.calibration)
                if post_pink is None:
                    rej = {
                        "seq": frame.seq,
                        "reason": "untrusted_remeter_pink_reference",
                        "vote_detector": "shadow",
                        "shadow_gap_px": vote.gap_px,
                        "reference_method": "pink",
                        "reference_gap_px": ref_gaps["pink"],
                        "pink_detail": pink_diag,
                    }
                    log.append({
                        "attempt": failure.attempts,
                        "phase": "remeter",
                        "seq": frame.seq,
                        "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                        "pose_skew_ms": match.get("skew_ms"),
                        "outcome": "remeter_rejected",
                        "detector": "shadow",
                        "gap_px": vote.gap_px,
                        "comparison_method": "pink",
                        "reference_gap_px": ref_gaps["pink"],
                        "adjusted": adjusted,
                        "rejection_reason": pink_diag.get("pink_reference_rejected", "untrusted_remeter_pink_reference"),
                    })
                    failure.diagnostics["remeter_failure"] = "untrusted_remeter_pink_reference"
                    failure.diagnostics["remeter_rejection"] = rej
                    return _fail_remeter(image)
                cmp_method = "pink"
                ref_gap = ref_gaps["pink"]
                post_gap = float(post_pink)
            elif has_temporal_fallback and reference.temporal_anchor is not None:
                t_ok, temporal_diag = _verify_temporal_lift_continuity(
                    reference.temporal_anchor,
                    image,
                    self.calibration,
                    frame_seq=frame.seq,
                    t_exposure_mono=getattr(frame, "t_exposure_mono", None),
                    pose_skew_ms=match.get("skew_ms"),
                    max_pose_skew_s=self.max_pose_skew_s,
                )
                if not t_ok:
                    rej = {
                        "seq": frame.seq,
                        "reason": str(temporal_diag.get("reason", "temporal_continuity_rejected")),
                        "vote_detector": "shadow",
                        "shadow_gap_px": vote.gap_px,
                        "comparison_method": "temporal_shadow",
                        "temporal_detail": temporal_diag,
                    }
                    log.append({
                        "attempt": failure.attempts,
                        "phase": "remeter",
                        "seq": frame.seq,
                        "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                        "pose_skew_ms": match.get("skew_ms"),
                        "outcome": "remeter_rejected",
                        "detector": "shadow",
                        "gap_px": vote.gap_px,
                        "comparison_method": "temporal_shadow",
                        "adjusted": adjusted,
                        "rejection_reason": rej["reason"],
                    })
                    failure.diagnostics["remeter_failure"] = rej["reason"]
                    failure.diagnostics["remeter_rejection"] = rej
                    return _fail_remeter(image)
                cmp_method = "temporal_shadow"
                # No pre-lift shadow gap is available under temporal_shadow; never self-compare.
                ref_gap = None
                post_gap = float(vote.gap_px)
            else:
                failure.diagnostics["remeter_failure"] = "incompatible_detector_method"
                return _fail_remeter(image)

            delta_px = round(post_gap - ref_gap, 1) if ref_gap is not None else None
            inter_cmp_delta = (
                round(post_gap - votes[0]["comparison_gap_px"], 1) if votes else 0.0
            )
            inter_shadow_delta = (
                round(float(vote.gap_px) - votes[0]["gap_px"], 1) if votes else 0.0
            )
            ref_gap_conflict = ref_gap is not None and abs(post_gap - ref_gap) > 10.0
            if (
                ref_gap_conflict
                or (votes and votes[0]["comparison_method"] != cmp_method)
                or abs(inter_cmp_delta) > 10.0
                or abs(inter_shadow_delta) > 10.0
            ):
                rej = {
                    "seq": frame.seq,
                    "reason": (
                        "reference_gap_conflict"
                        if ref_gap_conflict
                        else "inter_vote_gap_conflict"
                    ),
                    "vote_detector": "shadow",
                    "shadow_gap_px": vote.gap_px,
                    "comparison_method": cmp_method,
                    "comparison_gap_px": post_gap,
                    "reference_method": reference.contact_method,
                    "reference_gap_px": ref_gap,
                    "delta_px": delta_px,
                    "inter_vote_cmp_delta_px": inter_cmp_delta,
                    "inter_vote_shadow_delta_px": inter_shadow_delta,
                }
                log.append({
                    "attempt": failure.attempts,
                    "phase": "remeter",
                    "seq": frame.seq,
                    "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                    "pose_skew_ms": match.get("skew_ms"),
                    "outcome": "remeter_rejected",
                    "detector": "shadow",
                    "gap_px": vote.gap_px,
                    "comparison_method": cmp_method,
                    "comparison_gap_px": post_gap,
                    "reference_gap_px": ref_gap,
                    "delta_px": delta_px,
                    "adjusted": adjusted,
                    "rejection_reason": rej["reason"],
                })
                failure.diagnostics["remeter_failure"] = "conflicting_grip"
                failure.diagnostics["remeter_rejection"] = rej
                return _fail_remeter(image)

            vote_entry = {
                "seq": frame.seq,
                "detector": "shadow",
                "gap_px": vote.gap_px,
                "dark_limit": contacts["dark_limit"],
                "adjusted": adjusted,
                "comparison_method": cmp_method,
                "comparison_gap_px": post_gap,
                "reference_gap_px": ref_gap,
                "delta_px": delta_px,
                **({"inter_vote_shadow_delta_px": inter_shadow_delta} if votes else {}),
                **({"pink_detail": pink_diag} if pink_diag is not None else {}),
                **({"temporal_detail": temporal_diag} if temporal_diag is not None else {}),
            }
            votes.append(vote_entry)
            log.append({
                "attempt": failure.attempts,
                "phase": "remeter",
                "seq": frame.seq,
                "t_exposure_mono": round(float(frame.t_exposure_mono), 4),
                "pose_skew_ms": match.get("skew_ms"),
                "outcome": "remeter_vote",
                "detector": "shadow",
                "gap_px": vote.gap_px,
                "comparison_method": cmp_method,
                "comparison_gap_px": post_gap,
                "reference_gap_px": ref_gap,
                "delta_px": delta_px,
                "adjusted": adjusted,
            })
        vote.frame_seq, vote.pose_skew_ms = frame.seq, match.get("skew_ms")
        vote.attempts, vote.frame_path = failure.attempts, path
        vote.diagnostics.update(
            detector="shadow",
            remeter="confirmed",
            comparison_method=votes[-1]["comparison_method"],
            reference=ref_info,
            weak_frames=weak_frames,
            votes=votes,
            attempts_log=log,
            exposure_gain=gain,
            held_gripper_pct=opening,
        )
        return vote

    def measure_in_hand_offset_for_piece(
        self,
        arm: Any,
        *,
        piece_spec: PieceTransferSpec,
        board_cal: Any | None = None,
        held_gripper_pct: float | None = None,
        after_mono: float | None = None,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        view_label: str = "carry",
        max_comp_mm: float = 10.0,
    ) -> WristInHandOffset:
        """Piece-aware held offset measurement (keeps ``measure_in_hand_offset`` signature frozen)."""
        if piece_spec is not None:
            return self._measure_piece_in_hand_offset(
                arm,
                piece_spec=piece_spec,
                board_cal=board_cal,
                held_gripper_pct=held_gripper_pct,
                after_mono=after_mono,
                max_attempts=max_attempts,
                save_dir=save_dir,
                view_label=view_label,
                max_comp_mm=max_comp_mm,
            )
        return self.measure_in_hand_offset(
            arm,
            board_cal=board_cal,
            held_gripper_pct=held_gripper_pct,
            after_mono=after_mono,
            max_attempts=max_attempts,
            save_dir=save_dir,
            view_label=view_label,
            max_comp_mm=max_comp_mm,
        )

    def measure_in_hand_offset(
        self,
        arm: Any,
        *,
        board_cal: Any | None = None,
        held_gripper_pct: float | None = None,
        after_mono: float | None = None,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        view_label: str = "carry",
        max_comp_mm: float = 10.0,
    ) -> WristInHandOffset:
        """Measure held pawn offset relative to gripper using 2 agreeing pose-matched wrist frames."""
        c = self.calibration
        t_gate = float(after_mono) if after_mono is not None else time.monotonic()
        limit = max(2, int(max_attempts))
        good: list[WristInHandOffset] = []
        good_shas: list[str] = []
        attempts_log: list[dict[str, Any]] = []
        transient_retries = 0
        weak_view: WristInHandOffset | None = None
        last_res: WristInHandOffset | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None
        prev_seq: int | None = None
        prev_exposure: float | None = None
        ref_pose: dict[str, float] | None = None

        for attempt in range(1, limit + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                good.clear()
                good_shas.clear()
                if frame is not None:
                    last_seq = frame.seq
                attempts_log.append({
                    "attempt": attempt,
                    "seq": getattr(frame, "seq", None) if frame is not None else None,
                    "pose_skew_ms": pose_match.get("skew_ms") if isinstance(pose_match, Mapping) else None,
                    "outcome": "capture_error",
                    "rejection_reason": err,
                })
                last_res = WristInHandOffset(
                    ok=False,
                    pawn_detected=False,
                    occluded=True,
                    attempts=attempt,
                    view_used=view_label,
                    reason=err,
                    pose_skew_ms=pose_match.get("skew_ms") if isinstance(pose_match, Mapping) else None,
                    diagnostics={
                        "transient_exposure_retries": transient_retries,
                        "attempts_log": list(attempts_log),
                    },
                )
                if err == "wrist_frame_timeout":
                    return last_res
                self._sleep(0.08)
                continue
            last_seq = frame.seq
            last_bgr = bgr

            # Reject torn/corrupted raw input immediately before any detector or voting.
            if not is_bgr_frame_clean(bgr):
                good.clear()
                good_shas.clear()
                torn_cls = classify_wrist_failure(
                    {"torn_or_invalid_frame": True},
                    reason="wrist_exposure_unstable",
                    ok=False,
                    held=False,
                    cal=c,
                )
                attempts_log.append({
                    "attempt": attempt,
                    "seq": getattr(frame, "seq", None),
                    "outcome": "torn_or_invalid_frame",
                    "rejection_reason": "torn_or_invalid_frame",
                    "failure_class": torn_cls["category"],
                    "failure_subcategory": torn_cls["subcategory"],
                })
                return WristInHandOffset(
                    ok=False,
                    pawn_detected=False,
                    reason="wrist_exposure_unstable",
                    frame_seq=frame.seq,
                    attempts=attempt,
                    view_used=view_label,
                    diagnostics={
                        "torn_or_invalid_frame": True,
                        "failure_classification": torn_cls,
                        "transient_exposure_retries": transient_retries,
                        "attempts_log": list(attempts_log),
                    },
                    frame_path=self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_light_s{frame.seq}.jpg"),
                )

            # Enforce frame freshness, bounded pose skew, and stationary gripper/arm stability.
            seq_val = getattr(frame, "seq", None)
            raw_exp = getattr(frame, "t_exposure_mono", None)
            skew_val = pose_match.get("skew_ms") if isinstance(pose_match, Mapping) else None
            cur_pos = pose_match.get("positions") if isinstance(pose_match, Mapping) else None
            pose_issue: dict[str, Any] | None = None
            if prev_seq is not None and isinstance(seq_val, int) and seq_val <= prev_seq:
                pose_issue = {"failure": "non_increasing_seq", "seq": seq_val, "previous_seq": prev_seq}
            elif raw_exp is not None and (
                not _is_valid_pos_finite(raw_exp)
                or (prev_exposure is not None and float(raw_exp) <= prev_exposure)
            ):
                pose_issue = {"failure": "stale_exposure", "t_exposure_mono": raw_exp}
            elif isinstance(pose_match, Mapping) and "skew_ms" in pose_match and not _is_valid_skew_ms(
                skew_val, self.max_pose_skew_s
            ):
                pose_issue = {"failure": "invalid_pose_skew", "skew_ms": skew_val}
            elif isinstance(cur_pos, Mapping) and "gripper" in cur_pos:
                g_raw = cur_pos.get("gripper")
                if (
                    type(g_raw) is bool
                    or not isinstance(g_raw, (int, float, np.number))
                    or not math.isfinite(float(g_raw))
                ):
                    pose_issue = {"failure": "invalid_gripper", "gripper": g_raw}
                else:
                    g_val = float(g_raw)
                    if (
                        held_gripper_pct is not None
                        and math.isfinite(float(held_gripper_pct))
                        and abs(g_val - float(held_gripper_pct)) > 0.3
                    ):
                        pose_issue = {
                            "failure": "gripper_mismatch_held",
                            "gripper_pct": round(g_val, 3),
                            "held_gripper_pct": round(float(held_gripper_pct), 3),
                        }
                    elif ref_pose is None:
                        parsed: dict[str, float] = {}
                        for j in JOINTS:
                            if j in cur_pos:
                                jv = cur_pos[j]
                                if (
                                    type(jv) is bool
                                    or not isinstance(jv, (int, float, np.number))
                                    or not math.isfinite(float(jv))
                                ):
                                    pose_issue = {"failure": "invalid_joint", "joint": j}
                                    break
                                parsed[j] = float(jv)
                        if pose_issue is None:
                            ref_pose = parsed
                    else:
                        drifted: dict[str, float] = {}
                        for j, rv in ref_pose.items():
                            jv = cur_pos.get(j)
                            if (
                                jv is None
                                or type(jv) is bool
                                or not isinstance(jv, (int, float, np.number))
                                or not math.isfinite(float(jv))
                            ):
                                drifted[j] = float("nan")
                                continue
                            delta = abs(float(jv) - rv)
                            if delta > (0.1 if j == "gripper" else 0.5):
                                drifted[j] = round(delta, 4)
                        if drifted:
                            pose_issue = {
                                "failure": "gripper_drift" if "gripper" in drifted else "pose_drift",
                                "drifted_joints": drifted,
                                "gripper_pct": round(g_val, 3),
                            }
            if pose_issue is not None:
                good.clear()
                good_shas.clear()
                pose_cls = classify_wrist_failure(
                    {"pose_instability": pose_issue},
                    reason="wrist_exposure_unstable",
                    ok=False,
                    held=False,
                    cal=c,
                )
                attempts_log.append({
                    "attempt": attempt,
                    "seq": seq_val,
                    "t_exposure_mono": round(float(raw_exp), 4) if _is_valid_pos_finite(raw_exp) else None,
                    "pose_skew_ms": skew_val,
                    "outcome": "pose_rejected",
                    "rejection_reason": pose_issue["failure"],
                    "failure_class": pose_cls["category"],
                    "failure_subcategory": pose_cls["subcategory"],
                    "pose_detail": pose_issue,
                })
                return WristInHandOffset(
                    ok=False,
                    pawn_detected=False,
                    reason="wrist_exposure_unstable",
                    frame_seq=frame.seq,
                    attempts=attempt,
                    view_used=view_label,
                    pose_skew_ms=skew_val if _is_valid_skew_ms(skew_val, self.max_pose_skew_s) else None,
                    diagnostics={
                        "pose_instability": pose_issue,
                        "failure_classification": pose_cls,
                        "transient_exposure_retries": transient_retries,
                        "attempts_log": list(attempts_log),
                    },
                    frame_path=self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_light_s{frame.seq}.jpg"),
                )
            if isinstance(seq_val, int):
                prev_seq = seq_val
            if _is_valid_pos_finite(raw_exp):
                prev_exposure = float(raw_exp)

            sample, gain, light, contacts = _closed_wrist_sample(bgr, c, held_gripper_pct)
            if light is not None:
                good.clear()
                good_shas.clear()
                transient = _is_transient_in_hand_exposure_light(bgr, light, c)
                can_reobserve = transient and (attempt + 2 <= limit)
                light_cls = classify_wrist_failure(
                    light,
                    reason="wrist_exposure_unstable",
                    ok=False,
                    held=False,
                    frame=bgr,
                    cal=c,
                )
                attempts_log.append({
                    "attempt": attempt,
                    "seq": frame.seq,
                    "t_exposure_mono": round(float(raw_exp), 4) if _is_valid_pos_finite(raw_exp) else None,
                    "pose_skew_ms": skew_val,
                    "gripper_pct": round(float(cur_pos["gripper"]), 3)
                    if isinstance(cur_pos, Mapping) and "gripper" in cur_pos
                    else None,
                    "outcome": "light_reject",
                    "transient_eligible": transient,
                    "reobserving": can_reobserve,
                    "failure_class": light_cls["category"],
                    "failure_subcategory": light_cls["subcategory"],
                    "light": dict(light),
                })
                diag_out = {
                    **dict(light),
                    "failure_classification": light_cls,
                    "transient_exposure_retries": transient_retries,
                    "attempts_log": list(attempts_log),
                }
                if transient and not can_reobserve:
                    diag_out["persistent_exposure_failure"] = True
                weak_view = WristInHandOffset(
                    ok=False,
                    pawn_detected=False,
                    reason="wrist_exposure_unstable",
                    frame_seq=frame.seq,
                    attempts=attempt,
                    view_used=view_label,
                    diagnostics=diag_out,
                    frame_path=self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_light_s{frame.seq}.jpg"),
                )
                # Bounded stationary reobservation ONLY for non-contradictory, well-lit,
                # clean transient exposure lag when room remains for 2 consecutive valid frames.
                if can_reobserve:
                    transient_retries += 1
                    self._sleep(0.05)
                    continue
                return weak_view

            yaw_deg = _signed_jaw_yaw_board_deg(pose_match["positions"], board_cal)
            res = analyze_held_pawn_frame(
                sample,
                cal=c,
                _contacts=contacts,
                held_gripper_pct=held_gripper_pct,
                jaw_yaw_deg=yaw_deg,
                max_comp_mm=max_comp_mm,
            )
            res.frame_seq = frame.seq
            res.pose_skew_ms = skew_val
            res.attempts = attempt
            res.diagnostics["exposure_gain"] = gain
            res.view_used = view_label
            last_res = res

            if res.ok and not res.pawn_detected:
                good.clear()
                good_shas.clear()
                empty_cls = classify_wrist_failure(res, frame=bgr, cal=c)
                attempts_log.append({
                    "attempt": attempt,
                    "seq": frame.seq,
                    "outcome": "empty_detected",
                    "reason": res.reason,
                    "failure_class": empty_cls["category"],
                    "failure_subcategory": empty_cls["subcategory"],
                })
                res.diagnostics["failure_classification"] = empty_cls
                res.diagnostics["transient_exposure_retries"] = transient_retries
                res.diagnostics["attempts_log"] = list(attempts_log)
                res.frame_path = self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_empty.jpg")
                return res

            if res.ok and res.pawn_detected and not res.occluded:
                frame_sha = hashlib.sha256(bgr.tobytes()).hexdigest()
                if good_shas and frame_sha == good_shas[-1]:
                    good.clear()
                    good_shas.clear()
                    dup_cls = classify_wrist_failure(
                        {"duplicate_frame_pixels": True},
                        reason="wrist_exposure_unstable",
                        ok=False,
                        held=False,
                        cal=c,
                    )
                    attempts_log.append({
                        "attempt": attempt,
                        "seq": frame.seq,
                        "outcome": "duplicate_frame_pixels",
                        "rejection_reason": "duplicate_frame_pixels",
                        "failure_class": dup_cls["category"],
                        "failure_subcategory": dup_cls["subcategory"],
                    })
                    return WristInHandOffset(
                        ok=False,
                        pawn_detected=False,
                        reason="wrist_exposure_unstable",
                        frame_seq=frame.seq,
                        attempts=attempt,
                        view_used=view_label,
                        diagnostics={
                            "duplicate_frame_pixels": True,
                            "failure_classification": dup_cls,
                            "transient_exposure_retries": transient_retries,
                            "attempts_log": list(attempts_log),
                        },
                        frame_path=self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_light_s{frame.seq}.jpg"),
                    )
                good.append(res)
                good_shas.append(frame_sha)
                attempts_log.append({
                    "attempt": attempt,
                    "seq": frame.seq,
                    "t_exposure_mono": round(float(raw_exp), 4) if _is_valid_pos_finite(raw_exp) else None,
                    "pose_skew_ms": skew_val,
                    "gripper_pct": round(float(cur_pos["gripper"]), 3)
                    if isinstance(cur_pos, Mapping) and "gripper" in cur_pos
                    else None,
                    "outcome": "vote_first" if len(good) == 1 else "vote_second",
                    "grip_type": res.grip_type,
                    "held_df_mm": res.held_df_mm,
                    "held_dr_mm": res.held_dr_mm,
                })
                if len(good) >= 2:
                    spread = math.hypot(
                        good[-1].held_df_mm - good[-2].held_df_mm,
                        good[-1].held_dr_mm - good[-2].held_dr_mm,
                    )
                    if spread <= c.held_max_frame_spread_mm and good[-1].grip_type == good[-2].grip_type:
                        avg_df = 0.5 * (good[-1].held_df_mm + good[-2].held_df_mm)
                        avg_dr = 0.5 * (good[-1].held_dr_mm + good[-2].held_dr_mm)
                        avg_pz = 0.5 * (good[-1].place_z_adjust_mm + good[-2].place_z_adjust_mm)
                        avg_unc = max(0.5 * (good[-1].uncertainty_mm + good[-2].uncertainty_mm), 0.5 * spread)
                        fpath = self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_s{frame.seq}.jpg")
                        attempts_log[-1]["outcome"] = "vote_confirmed"
                        return WristInHandOffset(
                            ok=avg_unc <= c.held_max_uncertainty_mm,
                            pawn_detected=True,
                            grip_type=good[-1].grip_type,
                            held_df_mm=round(avg_df, 3),
                            held_dr_mm=round(avg_dr, 3),
                            place_z_adjust_mm=round(avg_pz, 3),
                            uncertainty_mm=round(avg_unc, 3),
                            clamped=bool(good[-1].clamped or good[-2].clamped),
                            occluded=False,
                            reacquired=attempt > 2,
                            attempts=attempt,
                            view_used=view_label,
                            u_edge=good[-1].u_edge,
                            v_base=good[-1].v_base,
                            D_base_px=good[-1].D_base_px,
                            edge_gx=good[-1].edge_gx,
                            right_bg_v=good[-1].right_bg_v,
                            pose_skew_ms=good[-1].pose_skew_ms,
                            frame_seq=frame.seq,
                            reason="wrist_in_hand_verified_2frame"
                            if avg_unc <= c.held_max_uncertainty_mm
                            else "wrist_in_hand_uncertainty_exceeded",
                            frame_path=fpath,
                            diagnostics={
                                **good[-1].diagnostics,
                                "frame_spread_mm": round(spread, 3),
                                "transient_exposure_retries": transient_retries,
                                "attempts_log": list(attempts_log),
                            },
                        )
            else:
                good.clear()
                good_shas.clear()
                attempts_log.append({
                    "attempt": attempt,
                    "seq": frame.seq,
                    "outcome": "vote_not_ok",
                    "rejection_reason": res.reason,
                })
            self._sleep(0.05)

        if weak_view is not None:
            weak_view.diagnostics["persistent_exposure_failure"] = True
            weak_view.diagnostics["transient_exposure_retries"] = transient_retries
            weak_view.diagnostics["attempts_log"] = list(attempts_log)
            return weak_view
        fpath = self._save_frame(last_bgr, save_dir, f"wrist_in_hand_{view_label}_uncertain.jpg")
        if last_res is not None:
            last_res.frame_path = fpath
            last_res.ok = False
            last_res.diagnostics["transient_exposure_retries"] = transient_retries
            last_res.diagnostics["attempts_log"] = list(attempts_log)
            if last_res.reason.startswith("wrist_held_offset"):
                last_res.reason = "wrist_in_hand_frame_spread_exceeded"
            return last_res
        return WristInHandOffset(
            ok=False,
            pawn_detected=False,
            occluded=True,
            attempts=limit,
            view_used=view_label,
            reason="wrist_in_hand_unavailable",
            frame_path=fpath,
            diagnostics={
                "transient_exposure_retries": transient_retries,
                "attempts_log": list(attempts_log),
            },
        )

    def _check_piece_preclose_alignment(
        self,
        arm: Any,
        *,
        piece_spec: PieceTransferSpec,
        board_cal: Any | None = None,
        after_mono: float | None = None,
        max_attempts: int = 3,
        save_dir: Path | None = None,
    ) -> WristAlignmentResult:
        """Two-frame pose-matched pre-close silhouette verification for non-pawn pieces."""
        from . import chess_transfer

        c = self.calibration
        t_gate = float(after_mono) if after_mono is not None else time.monotonic()
        good: list[WristAlignmentResult] = []
        last_res: WristAlignmentResult | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None
        limit = max(2, int(max_attempts))

        for attempt in range(1, limit + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                good.clear()
                if frame is not None:
                    last_seq = frame.seq
                last_res = WristAlignmentResult(
                    ok=False,
                    pawn_detected=False,
                    occluded=True,
                    attempts=attempt,
                    reason=err,
                    pose_skew_ms=pose_match.get("skew_ms"),
                )
                if err == "wrist_frame_timeout":
                    return last_res
                self._sleep(0.06)
                continue
            last_seq = frame.seq
            last_bgr = bgr
            fk_mm = chess_transfer.pinch_board_mm(pose_match["positions"], board_cal)
            yaw_deg = _signed_jaw_yaw_board_deg(pose_match["positions"], board_cal)
            pitch_tilt_live = float(
                chess_transfer.gripper_pitch_tilt_deg(pose_match["positions"], board_cal=board_cal)
            )
            res = analyze_piece_preclose_frame(
                bgr,
                piece_spec=piece_spec,
                fk_z_mm=float(fk_mm[2]),
                cal=c,
                jaw_yaw_deg=yaw_deg,
                pitch_tilt_deg=pitch_tilt_live,
            )
            res.frame_seq = frame.seq
            res.pose_skew_ms = pose_match.get("skew_ms")
            res.attempts = attempt
            last_res = res
            if res.ok and res.pawn_detected:
                good.append(res)
                if len(good) >= 2:
                    spread = math.hypot(
                        good[-1].df_err_mm - good[-2].df_err_mm,
                        good[-1].dr_err_mm - good[-2].dr_err_mm,
                    )
                    max_spread = (
                        6.0
                        if (
                            piece_spec.is_non_pawn
                            and 8.0 < pitch_tilt_live <= float(piece_spec.max_pitch_tilt_deg)
                        )
                        else max(c.pre_max_frame_spread_mm, 1.8)
                    )
                    if spread <= max_spread:
                        avg_df = 0.5 * (good[-1].df_err_mm + good[-2].df_err_mm)
                        avg_dr = 0.5 * (good[-1].dr_err_mm + good[-2].dr_err_mm)
                        avg_unc = max(0.5 * (good[-1].uncertainty_mm + good[-2].uncertainty_mm), 0.5 * spread)
                        fpath = self._save_frame(bgr, save_dir, f"wrist_piece_preclose_s{frame.seq}.jpg")
                        pitch_tilt_deg = float(
                            chess_transfer.gripper_pitch_tilt_deg(
                                pose_match["positions"], board_cal=board_cal
                            )
                        )
                        high_tilt = pitch_tilt_deg > float(piece_spec.max_pitch_tilt_deg)
                        tilted_presence_only = (
                            piece_spec.is_non_pawn
                            and not high_tilt
                            and pitch_tilt_deg > 8.0
                        )
                        fk_z_val = float(good[-1].fk_z_mm) if good[-1].fk_z_mm is not None else piece_spec.approach_z_mm
                        z_out_of_cal = abs(fk_z_val - float(piece_spec.approach_z_mm)) > 16.0
                        if tilted_presence_only and not z_out_of_cal:
                            # At outer-square pitch tilt (8..34 deg), the 0-deg linear pixel-to-mm model is
                            # uncalibrated; preserve full 2-frame exposure, fixed-jaw, and piece-silhouette
                            # presence verification while relying on calibrated overhead/multi-view XY.
                            return WristAlignmentResult(
                                ok=True,
                                pawn_detected=True,
                                df_err_mm=0.0,
                                dr_err_mm=0.0,
                                applied_df_mm=0.0,
                                applied_dr_mm=0.0,
                                uncertainty_mm=round(avg_unc, 3),
                                score=round(0.5 * (good[-1].score + good[-2].score), 3),
                                u_head=good[-1].u_head,
                                v_head=good[-1].v_head,
                                fk_z_mm=good[-1].fk_z_mm,
                                pose_skew_ms=good[-1].pose_skew_ms,
                                frame_seq=frame.seq,
                                attempts=attempt,
                                reacquired=attempt > 2,
                                occluded=False,
                                clamped=False,
                                reason=f"piece_preclose_presence_verified_tilted:{piece_spec.piece_family}",
                                frame_path=fpath,
                                diagnostics={
                                    **good[-1].diagnostics,
                                    "piece_family": piece_spec.piece_family,
                                    "frame_spread_mm": round(spread, 3),
                                    "pitch_tilt_deg": round(pitch_tilt_deg, 2),
                                    "z_out_of_cal": z_out_of_cal,
                                    "tilted_presence_only": True,
                                    "raw_uncalibrated_df_mm": round(avg_df, 3),
                                    "raw_uncalibrated_dr_mm": round(avg_dr, 3),
                                },
                            )
                        raw_corr_df = 0.0 if (high_tilt or z_out_of_cal) else -avg_df
                        raw_corr_dr = 0.0 if (high_tilt or z_out_of_cal) else -avg_dr
                        clamped = (
                            abs(raw_corr_df) > c.pre_max_correction_mm
                            or abs(raw_corr_dr) > c.pre_max_correction_mm
                        )
                        app_df = max(-c.pre_max_correction_mm, min(c.pre_max_correction_mm, raw_corr_df))
                        app_dr = max(-c.pre_max_correction_mm, min(c.pre_max_correction_mm, raw_corr_dr))
                        if math.hypot(app_df, app_dr) < c.pre_deadband_mm:
                            app_df, app_dr = 0.0, 0.0
                        if high_tilt:
                            reason = f"piece_preclose_tilt_gate:{pitch_tilt_deg:.1f}deg"
                        elif z_out_of_cal:
                            reason = f"piece_preclose_z_gate:{fk_z_val:.1f}mm"
                        else:
                            reason = f"piece_preclose_verified_2frame:{piece_spec.piece_family}"
                        return WristAlignmentResult(
                            ok=True,
                            pawn_detected=True,
                            df_err_mm=round(avg_df, 3),
                            dr_err_mm=round(avg_dr, 3),
                            applied_df_mm=round(app_df, 3),
                            applied_dr_mm=round(app_dr, 3),
                            uncertainty_mm=round(avg_unc, 3),
                            score=round(0.5 * (good[-1].score + good[-2].score), 3),
                            u_head=good[-1].u_head,
                            v_head=good[-1].v_head,
                            fk_z_mm=good[-1].fk_z_mm,
                            pose_skew_ms=good[-1].pose_skew_ms,
                            frame_seq=frame.seq,
                            attempts=attempt,
                            reacquired=attempt > 2,
                            occluded=False,
                            clamped=clamped,
                            reason=reason,
                            frame_path=fpath,
                            diagnostics={
                                **good[-1].diagnostics,
                                "piece_family": piece_spec.piece_family,
                                "frame_spread_mm": round(spread, 3),
                                "pitch_tilt_deg": round(pitch_tilt_deg, 2),
                                "z_out_of_cal": z_out_of_cal,
                            },
                        )
            else:
                good.clear()
            self._sleep(0.05)

        fpath = self._save_frame(last_bgr, save_dir, "wrist_piece_preclose_failed.jpg")
        if last_res is not None:
            last_res.frame_path = fpath
            last_res.ok = False
            last_res.attempts = limit
            return last_res
        return WristAlignmentResult(
            ok=False,
            pawn_detected=False,
            occluded=True,
            attempts=limit,
            reason="wrist_preclose_unavailable",
            frame_path=fpath,
        )

    def _verify_piece_grasp_after_lift(
        self,
        arm: Any,
        *,
        piece_spec: PieceTransferSpec,
        held_gripper_pct: float | None = None,
        after_mono: float | None = None,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        lift_reference: LiftReference | None = None,
    ) -> WristGraspVerification:
        """Two-frame piece-aware grasp verification with slip and empty-corridor guards."""
        c = self.calibration
        t_gate = float(after_mono) if after_mono is not None else time.monotonic()
        limit = max(2, int(max_attempts))
        votes: list[WristGraspVerification] = []
        vote_shas: list[str] = []
        attempts_log: list[dict[str, Any]] = []
        last_res: WristGraspVerification | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None

        for attempt in range(1, limit + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                votes.clear()
                vote_shas.clear()
                if frame is not None:
                    last_seq = frame.seq
                attempts_log.append({"attempt": attempt, "outcome": "capture_error", "reason": err})
                last_res = WristGraspVerification(
                    ok=False,
                    held=False,
                    attempts=attempt,
                    reason=err,
                    pose_skew_ms=pose_match.get("skew_ms"),
                    diagnostics={"piece_family": piece_spec.piece_family, "attempts_log": list(attempts_log)},
                )
                if err == "wrist_frame_timeout":
                    return last_res
                self._sleep(0.06)
                continue
            last_seq = frame.seq
            last_bgr = bgr
            cur_pos = pose_match.get("positions") if isinstance(pose_match, Mapping) else {}
            eff_aperture = (
                float(cur_pos["gripper"])
                if isinstance(cur_pos, Mapping) and "gripper" in cur_pos and not isinstance(cur_pos["gripper"], bool)
                else held_gripper_pct
            )
            res = analyze_piece_grasp_verify_frame(
                bgr,
                piece_spec=piece_spec,
                held_gripper_pct=eff_aperture,
                cal=c,
            )
            res.frame_seq = frame.seq
            res.pose_skew_ms = pose_match.get("skew_ms")
            res.attempts = attempt
            last_res = res

            if not res.ok:
                votes.clear()
                vote_shas.clear()
                attempts_log.append({
                    "attempt": attempt,
                    "seq": frame.seq,
                    "outcome": "frame_rejected",
                    "reason": res.reason,
                })
                res.diagnostics["attempts_log"] = list(attempts_log)
                if res.reason in ("wrist_exposure_unstable", "torn_or_invalid_frame") and attempt < limit:
                    self._sleep(0.04)
                    continue
                res.frame_path = self._save_frame(bgr, save_dir, f"wrist_piece_verify_fail_s{frame.seq}.jpg")
                return res

            # Explicit slip detection against pre-lift contact reference
            if res.held and lift_reference is not None:
                slipped, slip_detail = lift_reference.check_slip(
                    current_aperture_pct=eff_aperture,
                    current_gap_px=res.gap_px,
                )
                if slipped:
                    attempts_log.append({
                        "attempt": attempt,
                        "seq": frame.seq,
                        "outcome": "slip_detected",
                        **slip_detail,
                    })
                    return WristGraspVerification(
                        ok=False,
                        held=False,
                        grip_type="none",
                        gap_px=res.gap_px,
                        pinch_p25_v=res.pinch_p25_v,
                        pose_skew_ms=res.pose_skew_ms,
                        frame_seq=frame.seq,
                        attempts=attempt,
                        reason="piece_slipped_in_grasp",
                        frame_path=self._save_frame(bgr, save_dir, f"wrist_piece_slip_s{frame.seq}.jpg"),
                        diagnostics={
                            **res.diagnostics,
                            "slip_detail": slip_detail,
                            "attempts_log": list(attempts_log),
                        },
                    )

            frame_sha = hashlib.sha256(bgr.tobytes()).hexdigest()
            if vote_shas and frame_sha == vote_shas[-1]:
                # Require two distinct camera frames, never accept a frozen/duplicate buffer.
                votes.clear()
                vote_shas.clear()
                attempts_log.append({"attempt": attempt, "seq": frame.seq, "outcome": "duplicate_frame_rejected"})
                self._sleep(0.04)
                continue

            if votes:
                prev = votes[-1]
                if (prev.held, prev.grip_type) != (res.held, res.grip_type):
                    attempts_log.append({
                        "attempt": attempt,
                        "seq": frame.seq,
                        "outcome": "vote_conflict",
                        "prev_held": prev.held,
                        "cur_held": res.held,
                    })
                    return WristGraspVerification(
                        ok=False,
                        held=False,
                        reason="wrist_exposure_unstable",
                        frame_seq=frame.seq,
                        attempts=attempt,
                        diagnostics={
                            "piece_family": piece_spec.piece_family,
                            "conflicting_grips": True,
                            "first_gap": prev.gap_px,
                            "second_gap": res.gap_px,
                            "attempts_log": list(attempts_log),
                        },
                        frame_path=self._save_frame(bgr, save_dir, f"wrist_piece_conflict_s{frame.seq}.jpg"),
                    )
                if res.held and abs(prev.gap_px - res.gap_px) > piece_spec.max_slip_gap_delta_px:
                    attempts_log.append({
                        "attempt": attempt,
                        "seq": frame.seq,
                        "outcome": "inter_vote_gap_conflict",
                        "first_gap": prev.gap_px,
                        "second_gap": res.gap_px,
                    })
                    return WristGraspVerification(
                        ok=False,
                        held=False,
                        reason="wrist_exposure_unstable",
                        frame_seq=frame.seq,
                        attempts=attempt,
                        diagnostics={
                            "piece_family": piece_spec.piece_family,
                            "conflicting_grips": True,
                            "first_gap": prev.gap_px,
                            "second_gap": res.gap_px,
                            "attempts_log": list(attempts_log),
                        },
                        frame_path=self._save_frame(bgr, save_dir, f"wrist_piece_conflict_s{frame.seq}.jpg"),
                    )
                attempts_log.append({
                    "attempt": attempt,
                    "seq": frame.seq,
                    "outcome": "vote_confirmed",
                    "held": res.held,
                    "grip_type": res.grip_type,
                    "gap_px": res.gap_px,
                })
                res.diagnostics["attempts_log"] = list(attempts_log)
                if lift_reference is not None:
                    res.diagnostics["pre_lift_reference"] = {
                        "contact_gap_px": round(float(lift_reference.contact_gap_px), 1),
                        "delta_px": round(float(res.gap_px) - float(lift_reference.contact_gap_px), 1),
                        "piece_family": piece_spec.piece_family,
                    }
                res.frame_path = self._save_frame(bgr, save_dir, f"wrist_piece_verify_s{frame.seq}.jpg")
                return res

            votes.append(res)
            vote_shas.append(frame_sha)
            attempts_log.append({
                "attempt": attempt,
                "seq": frame.seq,
                "outcome": "vote_first",
                "held": res.held,
                "grip_type": res.grip_type,
                "gap_px": res.gap_px,
            })
            self._sleep(0.04)

        fpath = self._save_frame(last_bgr, save_dir, "wrist_piece_verify_unresolved.jpg")
        if last_res is not None:
            last_res.ok = False
            last_res.held = False
            last_res.frame_path = fpath
            last_res.diagnostics["attempts_log"] = list(attempts_log)
            return last_res
        return WristGraspVerification(
            ok=False,
            held=False,
            attempts=limit,
            reason="wrist_unavailable",
            frame_path=fpath,
            diagnostics={"piece_family": piece_spec.piece_family, "attempts_log": list(attempts_log)},
        )

    def _measure_piece_in_hand_offset(
        self,
        arm: Any,
        *,
        piece_spec: PieceTransferSpec,
        board_cal: Any | None = None,
        held_gripper_pct: float | None = None,
        after_mono: float | None = None,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        view_label: str = "carry",
        max_comp_mm: float = 10.0,
    ) -> WristInHandOffset:
        """Two-frame piece-aware held base offset measurement."""
        c = self.calibration
        t_gate = float(after_mono) if after_mono is not None else time.monotonic()
        limit = max(2, int(max_attempts))
        good: list[WristInHandOffset] = []
        good_shas: list[str] = []
        last_res: WristInHandOffset | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None

        for attempt in range(1, limit + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                good.clear()
                good_shas.clear()
                if frame is not None:
                    last_seq = frame.seq
                last_res = WristInHandOffset(
                    ok=False,
                    pawn_detected=False,
                    occluded=True,
                    attempts=attempt,
                    view_used=view_label,
                    reason=err,
                    pose_skew_ms=pose_match.get("skew_ms"),
                )
                if err == "wrist_frame_timeout":
                    return last_res
                self._sleep(0.06)
                continue
            last_seq = frame.seq
            last_bgr = bgr
            yaw_deg = _signed_jaw_yaw_board_deg(pose_match["positions"], board_cal)
            cur_pos = pose_match.get("positions") if isinstance(pose_match, Mapping) else {}
            eff_aperture = (
                float(cur_pos["gripper"])
                if isinstance(cur_pos, Mapping) and "gripper" in cur_pos and not isinstance(cur_pos["gripper"], bool)
                else held_gripper_pct
            )
            res = analyze_held_piece_frame(
                bgr,
                piece_spec=piece_spec,
                cal=c,
                held_gripper_pct=eff_aperture,
                jaw_yaw_deg=yaw_deg,
                max_comp_mm=max_comp_mm,
            )
            res.frame_seq = frame.seq
            res.pose_skew_ms = pose_match.get("skew_ms")
            res.attempts = attempt
            res.view_used = view_label
            last_res = res

            if res.ok and not res.pawn_detected:
                res.frame_path = self._save_frame(bgr, save_dir, f"wrist_piece_in_hand_{view_label}_empty.jpg")
                return res

            if res.ok and res.pawn_detected and not res.occluded:
                sha = hashlib.sha256(bgr.tobytes()).hexdigest()
                if good_shas and sha == good_shas[-1]:
                    good.clear()
                    good_shas.clear()
                    self._sleep(0.04)
                    continue
                good.append(res)
                good_shas.append(sha)
                if len(good) >= 2:
                    spread = math.hypot(
                        good[-1].held_df_mm - good[-2].held_df_mm,
                        good[-1].held_dr_mm - good[-2].held_dr_mm,
                    )
                    if spread <= max(c.held_max_frame_spread_mm, 1.5):
                        avg_df = 0.5 * (good[-1].held_df_mm + good[-2].held_df_mm)
                        avg_dr = 0.5 * (good[-1].held_dr_mm + good[-2].held_dr_mm)
                        avg_pz = 0.5 * (good[-1].place_z_adjust_mm + good[-2].place_z_adjust_mm)
                        avg_unc = max(0.5 * (good[-1].uncertainty_mm + good[-2].uncertainty_mm), 0.5 * spread)
                        fpath = self._save_frame(bgr, save_dir, f"wrist_piece_in_hand_{view_label}_s{frame.seq}.jpg")
                        return WristInHandOffset(
                            ok=avg_unc <= max(c.held_max_uncertainty_mm, 2.2),
                            pawn_detected=True,
                            grip_type=good[-1].grip_type,
                            held_df_mm=round(avg_df, 3),
                            held_dr_mm=round(avg_dr, 3),
                            place_z_adjust_mm=round(avg_pz, 3),
                            uncertainty_mm=round(avg_unc, 3),
                            clamped=bool(good[-1].clamped or good[-2].clamped),
                            occluded=False,
                            reacquired=attempt > 2,
                            attempts=attempt,
                            view_used=view_label,
                            u_edge=good[-1].u_edge,
                            v_base=good[-1].v_base,
                            D_base_px=good[-1].D_base_px,
                            edge_gx=good[-1].edge_gx,
                            right_bg_v=good[-1].right_bg_v,
                            pose_skew_ms=good[-1].pose_skew_ms,
                            frame_seq=frame.seq,
                            reason=f"wrist_piece_in_hand_verified_2frame:{piece_spec.piece_family}",
                            frame_path=fpath,
                            diagnostics={
                                **good[-1].diagnostics,
                                "frame_spread_mm": round(spread, 3),
                            },
                        )
            else:
                good.clear()
                good_shas.clear()
            self._sleep(0.05)

        fpath = self._save_frame(last_bgr, save_dir, f"wrist_piece_in_hand_{view_label}_uncertain.jpg")
        if last_res is not None:
            last_res.ok = False
            last_res.frame_path = fpath
            return last_res
        return WristInHandOffset(
            ok=False,
            pawn_detected=False,
            occluded=True,
            attempts=limit,
            view_used=view_label,
            reason="wrist_in_hand_unavailable",
            frame_path=fpath,
        )


def _neutral_fixed_jaw_tip_present(bgr: np.ndarray) -> bool:
    """True when the stationary fixed jaw body+tip is unpainted white without pink pads.

    Width-invariant across narrow pawns and wide rooks/knights because the fixed jaw does not move.
    Prevents warm wood board borders or dark brown chess pieces from tripping pink-pad heuristics.
    """
    if bgr.ndim != 3 or bgr.shape[:2] != (720, 1280):
        return False
    f_ref = bgr[246:290, 254:340]
    f_tip = bgr[305:335, 415:495]
    if float(_magenta_support(bgr[305:350, 415:495]).mean()) >= 0.12:
        return False
    ref_med = np.median(f_ref, axis=(0, 1)).astype(np.float64)
    ref_g = float(ref_med[1])
    ref_std = float(f_ref.std(axis=(0, 1)).max())
    ref_cast = (float(ref_med.max()) - float(ref_med.min())) / max(1.0, ref_g)
    if ref_g < 50.0 or (ref_std / max(1.0, ref_g)) >= 0.14 or ref_cast > 0.19:
        return False
    tip_med = np.median(f_tip, axis=(0, 1)).astype(np.float64)
    tip_g = float(tip_med[1])
    tip_std = float(f_tip.std(axis=(0, 1)).max())
    tip_cast = (float(tip_med.max()) - float(tip_med.min())) / max(1.0, tip_g)
    cd = float(np.abs(tip_med / max(1.0, tip_g) - ref_med / max(1.0, ref_g)).max())
    return bool(
        tip_g >= 50.0
        and 0.68 * ref_g <= tip_g <= 1.42 * ref_g
        and (tip_std / max(1.0, tip_g)) < 0.165
        and tip_cast <= 0.19
        and cd <= 0.12
    )


def _detect_piece_closed_jaws_single(
    bgr: np.ndarray,
    cal: WristCalibration,
    piece_spec: PieceTransferSpec,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Detect opposed jaws + held dark piece corridor for arbitrary piece widths (rook/knight/etc.)."""
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    vv = hsv[:, :, 2]

    # 1. Try expanded pink-pad detection only when the stationary fixed jaw is NOT an unpainted
    # neutral white jaw (prevents warm wood board borders / held walnut pieces from mimicking pink).
    p_comps: list[dict[str, Any]] = []
    if not _neutral_fixed_jaw_tip_present(bgr):
        pink = _pink_pixels(bgr, hsv, 115).astype(np.uint8)
        pink[:190, :] = 0
        pink[min(h_img, 710) :, :] = 0
        pink[:, :300] = 0
        pink[:, min(w_img, 560) :] = 0
        pm = cv2.morphologyEx(pink * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        pm = cv2.morphologyEx(pm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        nl, _, st, ce = cv2.connectedComponentsWithStats(pm)
        for i in range(1, nl):
            area = int(st[i, cv2.CC_STAT_AREA])
            if area < int(cal.min_jaw_pad_area_px):
                continue
            x0 = int(st[i, cv2.CC_STAT_LEFT])
            x1 = x0 + int(st[i, cv2.CC_STAT_WIDTH])
            y0 = int(st[i, cv2.CC_STAT_TOP])
            y1 = y0 + int(st[i, cv2.CC_STAT_HEIGHT])
            if float(_magenta_support(bgr[y0:y1, x0:x1]).mean()) < 0.20:
                continue
            p_comps.append(
                {
                    "area": area,
                    "cx": float(ce[i][0]),
                    "cy": float(ce[i][1]),
                    "x0": x0,
                    "x1": x1,
                    "y0": y0,
                    "y1": y1,
                }
            )
    if p_comps:
        if len(p_comps) == 1:
            return {
                "ok": True,
                "touching": True,
                "gap_px": 0.0,
                "fixed": p_comps[0],
                "moving": None,
                "vv": vv,
                "pad_mode": "pink",
                "detector": "piece_pink",
            }, {"detector": "piece_pink"}
        top_c = [cp for cp in p_comps if cp["cy"] < 405.0]
        bot_c = [cp for cp in p_comps if cp["cy"] >= 405.0]
        if not top_c or not bot_c:
            return {
                "ok": True,
                "touching": True,
                "gap_px": 0.0,
                "fixed": max(p_comps, key=lambda c0: c0["area"]),
                "moving": None,
                "vv": vv,
                "pad_mode": "pink",
                "detector": "piece_pink",
            }, {"detector": "piece_pink"}
        fixed = max(top_c, key=lambda c0: c0["area"])
        moving = max(bot_c, key=lambda c0: c0["area"])
        gap_px = float(max(0.0, moving["y0"] - fixed["y1"]))
        if gap_px < cal.min_jaw_gap_px:
            return {
                "ok": True,
                "touching": True,
                "gap_px": gap_px,
                "fixed": fixed,
                "moving": moving,
                "vv": vv,
                "pad_mode": "pink",
                "detector": "piece_pink",
            }, {"detector": "piece_pink"}
        v0 = min(h_img - 10, int(fixed["y1"]) + 6)
        v1 = max(v0 + 8, int(moving["y0"]) - 6)
        pinch_v = vv[v0:v1, 355 : min(w_img, 495)]
        p25 = float(np.percentile(pinch_v, 25))
        p50 = float(np.percentile(pinch_v, 50))
        dark_fill = float(np.mean(pinch_v < 115))
        if p25 > cal.max_pinch_p25_v or dark_fill < 0.45:
            return {
                "ok": True,
                "empty_corridor": True,
                "gap_px": gap_px,
                "fixed": fixed,
                "moving": moving,
                "pinch_p25_v": p25,
                "pinch_p50_v": p50,
                "dark_fill_frac": dark_fill,
                "vv": vv,
                "pad_mode": "pink",
                "detector": "piece_pink",
            }, {"detector": "piece_pink", "dark_fill_frac": round(dark_fill, 3)}
        return {
            "ok": True,
            "gap_px": gap_px,
            "fixed": fixed,
            "moving": moving,
            "pinch_p25_v": p25,
            "pinch_p50_v": p50,
            "dark_fill_frac": dark_fill,
            "vv": vv,
            "pad_mode": "pink",
            "detector": "piece_pink",
        }, {"detector": "piece_pink", "dark_fill_frac": round(dark_fill, 3)}

    # 2. Neutral white jaws + black silicone pads (dynamic moving-jaw tracking for wider pieces)
    f_ref = bgr[246:290, 254:340]
    f_ref_med = np.median(f_ref, axis=(0, 1)).astype(np.float64)
    f_ref_g = float(f_ref_med[1])
    f_ref_std = float(f_ref.std(axis=(0, 1)).max())
    f_ref_cast = (float(f_ref_med.max()) - float(f_ref_med.min())) / max(1.0, f_ref_g)
    if f_ref_g < 50.0 or f_ref_std >= 18.0 or f_ref_cast > 0.19:
        return None, {"neutral_rejected": "fixed_ref_invalid", "f_ref_g": round(f_ref_g, 1)}

    # Check if jaws are tightly touching (single bright white mass across y=260..560 with thin seam)
    g_img = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (7, 7), 1.2)
    seam_band = g_img[340:540, 375:475]
    dark_rows = np.mean(seam_band < max(55.0, 0.45 * f_ref_g), axis=1)
    dark_idx = np.flatnonzero(dark_rows >= 0.55)
    # Locate neutral moving white jaw body below y=445
    moving_y_found: int | None = None
    moving_g_found: float = f_ref_g
    search_y_start = 450
    search_y_end = min(h_img - 28, 680)
    for y_cand in range(search_y_start, search_y_end, 6):
        band = bgr[y_cand : y_cand + 24, 340:495]
        if band.size == 0:
            continue
        med = np.median(band, axis=(0, 1)).astype(np.float64)
        bg_g = float(med[1])
        b_std = float(band.std(axis=(0, 1)).max())
        b_cast = (float(med.max()) - float(med.min())) / max(1.0, bg_g)
        cd = float(np.abs(med / max(1.0, bg_g) - f_ref_med / max(1.0, f_ref_g)).max())
        if (
            bg_g >= 50.0
            and 0.65 * f_ref_g <= bg_g <= 1.45 * f_ref_g
            and (b_std / max(1.0, bg_g)) < 0.165
            and b_cast <= 0.19
            and cd <= 0.12
        ):
            moving_y_found = y_cand
            moving_g_found = bg_g
            break

    if dark_idx.size > 0 and (int(dark_idx[-1]) - int(dark_idx[0]) + 1) < cal.min_jaw_gap_px:
        # Thin dark silicone seam between touching white jaws -> empty jaws touching!
        mid_seam = 340 + int(np.median(dark_idx))
        if moving_y_found is not None or float(np.median(g_img[mid_seam + 18 : min(h_img, mid_seam + 65), 375:475])) >= 0.65 * f_ref_g:
            return {
                "ok": True,
                "touching": True,
                "gap_px": float(int(dark_idx[-1]) - int(dark_idx[0])),
                "fixed": {"y1": 340 + int(dark_idx[0]), "cy": 335.0},
                "moving": {"y0": 340 + int(dark_idx[-1]), "cy": float(mid_seam + 60)},
                "vv": vv,
                "pad_mode": "neutral",
                "detector": "piece_neutral",
            }, {"detector": "piece_neutral", "touching_seam": True}

    if moving_y_found is None:
        return None, {"neutral_rejected": "moving_jaw_not_detected", "f_ref_g": round(f_ref_g, 1)}

    # Locate top falling edge (fixed white jaw -> black pad) and bottom rising edge (black pad -> moving white jaw).
    # Bound bot_lo tightly near moving_y_found so bright board slivers inside the corridor cannot out-vote the pad edge.
    f_bot_limit = min(415, moving_y_found - 30)
    top_strip = g_img[305:f_bot_limit, 375:475].astype(np.int16)
    bot_lo = max(385, moving_y_found - 22)
    bot_hi = min(h_img - 4, moving_y_found + 32)
    bot_strip = g_img[bot_lo:bot_hi, 375:475].astype(np.int16)
    if top_strip.shape[0] < 16 or bot_strip.shape[0] < 16:
        return None, {"neutral_rejected": "corridor_window_invalid"}

    top_diff = top_strip[6:] - top_strip[:-6]
    bot_diff = bot_strip[6:] - bot_strip[:-6]
    top_col = 305 + 3 + top_diff.argmin(axis=0)
    bot_col = bot_lo + 3 + bot_diff.argmax(axis=0)
    top_drop = top_diff.min(axis=0)
    bot_rise = bot_diff.max(axis=0)

    # First check raw corridor darkness between rough jaw inner faces (catches empty open jaws cleanly!)
    rough_t = int(np.median(top_col))
    rough_b = int(np.median(bot_col))
    if rough_b <= rough_t + 16:
        return {
            "ok": True,
            "touching": True,
            "gap_px": max(0.0, float(rough_b - rough_t)),
            "fixed": {"y1": rough_t, "cy": 335.0},
            "moving": {"y0": rough_b, "cy": float(moving_y_found + 18)},
            "vv": vv,
            "pad_mode": "neutral",
            "detector": "piece_neutral",
        }, {"detector": "piece_neutral"}

    v0 = min(h_img - 10, rough_t + 8)
    v1 = max(v0 + 8, rough_b - 8)
    pinch_v = vv[v0:v1, 365 : min(w_img, 495)]
    p25 = float(np.percentile(pinch_v, 25))
    p50 = float(np.percentile(pinch_v, 50))
    dark_fill = float(np.mean(pinch_v < 115))
    if p25 > cal.max_pinch_p25_v or p50 > 128.0 or dark_fill < 0.45:
        return {
            "ok": True,
            "empty_corridor": True,
            "gap_px": float(rough_b - rough_t),
            "fixed": {"y1": rough_t, "cy": 335.0},
            "moving": {"y0": rough_b, "cy": float(moving_y_found + 18)},
            "pinch_p25_v": p25,
            "pinch_p50_v": p50,
            "dark_fill_frac": dark_fill,
            "vv": vv,
            "pad_mode": "neutral",
            "detector": "piece_neutral",
        }, {"detector": "piece_neutral", "dark_fill_frac": round(dark_fill, 3)}

    # Validate bilateral column consensus across the held dark piece
    mid_lo = max(0, rough_t + max(8, (rough_b - rough_t) // 4))
    mid_hi = min(h_img, rough_b - max(8, (rough_b - rough_t) // 4))
    mid_med = np.median(g_img[mid_lo:mid_hi, 375:475], axis=0)
    dark_thr = max(48.0, min(115.0, 0.60 * max(f_ref_g, moving_g_found)))
    valid = (top_drop <= -12) & (bot_rise >= 10) & (mid_med <= dark_thr)
    if int(np.count_nonzero(valid)) < 40:
        return None, {
            "detector": "piece_neutral",
            "contact_columns": int(np.count_nonzero(valid)),
            "f_ref_g": round(f_ref_g, 1),
            "moving_g": round(moving_g_found, 1),
        }
    med_t = int(np.median(top_col[valid]))
    med_b = int(np.median(bot_col[valid]))
    agree = valid & (np.abs(top_col - med_t) <= 14) & (np.abs(bot_col - med_b) <= 14)
    if int(np.count_nonzero(agree)) < 36:
        return None, {
            "detector": "piece_neutral",
            "contact_columns": int(np.count_nonzero(agree)),
        }
    t_final = int(np.median(top_col[agree]))
    b_final = int(np.median(bot_col[agree]))
    gap_px = float(b_final - t_final)
    return {
        "ok": True,
        "gap_px": gap_px,
        "fixed": {"y1": t_final, "cy": 335.0},
        "moving": {"y0": b_final, "cy": float(moving_y_found + 18)},
        "pinch_p25_v": p25,
        "pinch_p50_v": p50,
        "dark_fill_frac": dark_fill,
        "vv": vv,
        "pad_mode": "neutral",
        "detector": "piece_neutral",
        "contact_columns": int(np.count_nonzero(agree)),
    }, {
        "detector": "piece_neutral",
        "contact_columns": int(np.count_nonzero(agree)),
        "dark_fill_frac": round(dark_fill, 3),
        "f_ref_g": round(f_ref_g, 1),
        "moving_g": round(moving_g_found, 1),
    }


def analyze_piece_preclose_frame(
    bgr: np.ndarray,
    *,
    piece_spec: PieceTransferSpec,
    fk_z_mm: float,
    cal: WristCalibration | None = None,
    jaw_yaw_deg: float = 0.0,
    pitch_tilt_deg: float = 0.0,
) -> WristAlignmentResult:
    """Piece-aware pre-close dark-silhouette verification for tall/non-pawn pieces."""
    c = cal if cal is not None else load_wrist_calibration()
    if not piece_spec.is_non_pawn and float(fk_z_mm) <= 49.0:
        return analyze_preclose_frame(bgr, fk_z_mm=fk_z_mm, cal=c, jaw_yaw_deg=jaw_yaw_deg)
    if not is_bgr_frame_clean(bgr):
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="torn_or_invalid_frame")

    h_img, w_img = bgr.shape[:2]
    gray_sub = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray_sub, (10, 90))
    clipped_frac = float(np.mean(gray_sub >= 250))
    if high < 85.0 or (high - low) < 40.0 or (high >= 245.0 and clipped_frac >= 0.20):
        return WristAlignmentResult(
            ok=False,
            pawn_detected=False,
            occluded=True,
            reason="wrist_exposure_unstable",
            diagnostics={"raw_luma_p10": round(float(low), 1), "raw_luma_p90": round(float(high), 1)},
        )

    # Verify open fixed jaw is visible (pink or neutral pad)
    jaw_detector = "pink_pad"
    jaws = detect_pink_jaw_pads(bgr, min_area_px=c.min_jaw_pad_area_px, open_jaws_only=True)
    if jaws["ok"] and jaws["fixed"] is not None:
        _, fx1, fy1, _, strict_tip = _isolate_open_fixed_jaw_mask(
            bgr, jaws, min_area_px=c.min_jaw_pad_area_px
        )
    else:
        fx1 = fy1 = 0
        strict_tip = None
    if strict_tip is None or strict_tip[1] < 335:
        neutral = _detect_neutral_open_fixed_jaw(bgr, _check_clean=False)
        if neutral is not None:
            fx1, fy1 = int(neutral["fx1"]), int(neutral["fy1"])
            strict_tip = (fx1, fy1)
            jaw_detector = "neutral_pad"
    if strict_tip is None:
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="fixed_jaw_not_detected")

    # Height- and tilt-aware expected piece center in wrist view (anchored near open-jaw target center)
    dz_rel = float(fk_z_mm) - float(piece_spec.approach_z_mm)
    tilt_shift = max(0.0, float(pitch_tilt_deg) - 8.0)
    u_exp = 550.0 + 2.8 * dz_rel + 4.5 * tilt_shift
    v_exp = 415.0 - 0.8 * dz_rel + 2.5 * tilt_shift
    roi_u0 = max(440, int(round(u_exp - 105)))
    roi_u1 = min(w_img - 20, int(round(u_exp + 165)))
    roi_v0 = max(260, int(round(v_exp - 105)))
    roi_v1 = min(h_img - 20, int(round(v_exp + 135)))

    vv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    vv[: min(h_img, fy1 + 4), : min(w_img, fx1 + 10)] = 180.0
    roi = vv[roi_v0:roi_v1, roi_u0:roi_u1]
    if roi.size < 200:
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="search_roi_out_of_bounds")
    bg_level = float(np.percentile(roi, 85))
    dark_mask = ((roi < 96.0) & ((bg_level - roi) >= 28.0)).astype(np.uint8)
    dark_mask = cv2.morphologyEx(dark_mask * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nl, _, st, ce = cv2.connectedComponentsWithStats(dark_mask)
    best_i: int | None = None
    best_area = 0
    for i in range(1, nl):
        area = int(st[i, cv2.CC_STAT_AREA])
        if 1200 <= area <= 45000 and area > best_area:
            best_area = area
            best_i = i
    if best_i is None:
        return WristAlignmentResult(
            ok=True,
            pawn_detected=False,
            fk_z_mm=round(float(fk_z_mm), 2),
            occluded=False,
            reason=f"piece_preclose_not_detected:{piece_spec.piece_family}",
            diagnostics={"piece_family": piece_spec.piece_family, "jaw_detector": jaw_detector},
        )

    u_c = float(roi_u0) + float(ce[best_i][0])
    v_c = float(roi_v0) + float(ce[best_i][1])
    # Scale pixel sensitivity gently with working height
    height_scale = max(0.55, min(1.15, 42.0 / max(24.0, float(fk_z_mm) - float(piece_spec.grasp_z_mm))))
    ku = c.pre_ku_df_px_per_mm * height_scale
    kv = c.pre_kv_dr_px_per_mm * height_scale
    arm_df_grip = (u_c - u_exp) / ku
    arm_dr_grip = (v_c - v_exp) / kv
    arm_df_board, arm_dr_board = _rotate_2d_deg(arm_df_grip, arm_dr_grip, jaw_yaw_deg)
    contrast_score = min(1.0, (bg_level - float(np.median(roi[dark_mask > 0]))) / 110.0)
    unc_mm = float(math.hypot(c.pre_rmse_file_mm, c.pre_rmse_rank_mm) + max(0.0, (0.7 - contrast_score) * 2.0))
    return WristAlignmentResult(
        ok=True,
        pawn_detected=True,
        df_err_mm=round(arm_df_board, 3),
        dr_err_mm=round(arm_dr_board, 3),
        uncertainty_mm=round(unc_mm, 3),
        score=round(contrast_score, 3),
        u_head=round(u_c, 2),
        v_head=round(v_c, 2),
        fk_z_mm=round(float(fk_z_mm), 2),
        occluded=False,
        reason=f"piece_preclose_aligned:{piece_spec.piece_family}",
        diagnostics={
            "piece_family": piece_spec.piece_family,
            "detector": "piece_silhouette_preclose",
            "jaw_detector": jaw_detector,
            "silhouette_area_px": best_area,
            "u_exp": round(u_exp, 2),
            "v_exp": round(v_exp, 2),
            "jaw_yaw_deg": round(float(jaw_yaw_deg), 2),
        },
    )


def analyze_piece_grasp_verify_frame(
    bgr: np.ndarray,
    *,
    piece_spec: PieceTransferSpec,
    held_gripper_pct: float | None = None,
    cal: WristCalibration | None = None,
) -> WristGraspVerification:
    """Piece-aware closed-jaw grasp verification with aperture, gap, corridor, and probe guards."""
    c = cal if cal is not None else load_wrist_calibration()
    if not is_bgr_frame_clean(bgr):
        return WristGraspVerification(
            ok=False,
            held=False,
            reason="torn_or_invalid_frame",
            diagnostics={"piece_family": piece_spec.piece_family},
        )

    # 1. Strict encoder aperture guard against piece-family bounds
    if held_gripper_pct is not None and math.isfinite(float(held_gripper_pct)):
        ap = float(held_gripper_pct)
        if ap < piece_spec.held_aperture_min_pct:
            return WristGraspVerification(
                ok=True,
                held=False,
                grip_type="none",
                gap_px=0.0,
                reason=f"aperture_below_piece_min:{ap:.2f}<{piece_spec.held_aperture_min_pct:.2f}",
                diagnostics={
                    "piece_family": piece_spec.piece_family,
                    "held_gripper_pct": round(ap, 3),
                    "expected_aperture_range_pct": [
                        piece_spec.held_aperture_min_pct,
                        piece_spec.held_aperture_max_pct,
                    ],
                },
            )
        if ap > piece_spec.held_aperture_max_pct:
            return WristGraspVerification(
                ok=False,
                held=False,
                grip_type="none",
                gap_px=0.0,
                reason=f"aperture_above_piece_max:{ap:.2f}>{piece_spec.held_aperture_max_pct:.2f}",
                diagnostics={
                    "piece_family": piece_spec.piece_family,
                    "held_gripper_pct": round(ap, 3),
                    "expected_aperture_range_pct": [
                        piece_spec.held_aperture_min_pct,
                        piece_spec.held_aperture_max_pct,
                    ],
                },
            )

    # 2. Image quality / exposure / blur guards
    gray_sub = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray_sub, (10, 90))
    clipped_frac = float(np.mean(gray_sub >= 250))
    roi_g = cv2.cvtColor(bgr[200:670, 300:700], cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(roi_g, cv2.CV_64F).var())
    if lap_var < 4.5 or high < 80.0 or (high - low) < 40.0 or (high >= 245.0 and clipped_frac >= 0.20):
        return WristGraspVerification(
            ok=False,
            held=False,
            reason="wrist_exposure_unstable",
            diagnostics={
                "piece_family": piece_spec.piece_family,
                "raw_luma_p10": round(float(low), 1),
                "raw_luma_p90": round(float(high), 1),
                "sharpness_lap_var": round(lap_var, 2),
                "raw_clipped_frac": round(clipped_frac, 3),
            },
        )

    # 3. Opposed jaw & corridor measurement
    jaws, info = _detect_piece_closed_jaws_single(bgr, c, piece_spec)
    if jaws is None:
        return WristGraspVerification(
            ok=False,
            held=False,
            reason="wrist_exposure_unstable",
            diagnostics={"piece_family": piece_spec.piece_family, **info},
        )
    if jaws.get("touching"):
        return WristGraspVerification(
            ok=True,
            held=False,
            grip_type="none",
            gap_px=round(float(jaws.get("gap_px", 0.0)), 1),
            reason="jaws_touching_empty",
            diagnostics={"piece_family": piece_spec.piece_family, **info},
        )
    if jaws.get("empty_corridor"):
        p25 = float(jaws.get("pinch_p25_v", 255.0))
        return WristGraspVerification(
            ok=True,
            held=False,
            grip_type="none",
            gap_px=round(float(jaws["gap_px"]), 1),
            pinch_p25_v=round(p25, 1),
            reason=f"empty_pinch_corridor_p25={p25:.1f}",
            diagnostics={
                "piece_family": piece_spec.piece_family,
                "p50": round(float(jaws.get("pinch_p50_v", 255.0)), 1),
                "dark_fill_frac": round(float(jaws.get("dark_fill_frac", 0.0)), 3),
                **info,
            },
        )

    gap_px = float(jaws["gap_px"])
    if not (piece_spec.wrist_gap_px_min <= gap_px <= piece_spec.wrist_gap_px_max):
        return WristGraspVerification(
            ok=False,
            held=False,
            grip_type="none",
            gap_px=round(gap_px, 1),
            pinch_p25_v=round(float(jaws.get("pinch_p25_v", 0.0)), 1),
            reason=(
                f"piece_gap_out_of_range:{gap_px:.1f}"
                f"_not_in_[{piece_spec.wrist_gap_px_min:.1f},{piece_spec.wrist_gap_px_max:.1f}]"
            ),
            diagnostics={
                "piece_family": piece_spec.piece_family,
                "expected_grip_width_mm": piece_spec.expected_grip_width_mm,
                "piece_yaw_deg": piece_spec.piece_yaw_deg,
                **info,
            },
        )

    # 4. Exposure & color perturbation stability guard (vetoes shadow/glare artifacts)
    for scale in ((1.0, 1.0, 0.975), (1.0, 1.0, 1.025), (0.94, 0.94, 0.94), (1.07, 1.07, 1.07)):
        perturbed = cv2.transform(bgr, np.diag(scale))
        p_jaws, p_info = _detect_piece_closed_jaws_single(perturbed, c, piece_spec)
        if (
            p_jaws is None
            or p_jaws.get("touching")
            or p_jaws.get("empty_corridor")
            or abs(float(p_jaws["gap_px"]) - gap_px) > piece_spec.max_slip_gap_delta_px
        ):
            return WristGraspVerification(
                ok=False,
                held=False,
                reason="wrist_exposure_unstable",
                gap_px=round(gap_px, 1),
                diagnostics={
                    "piece_family": piece_spec.piece_family,
                    "probe_scale": scale,
                    "probe_detail": p_info,
                    "gap_px": round(gap_px, 1),
                    "probe_gap_px": None if p_jaws is None else round(float(p_jaws.get("gap_px", 0.0)), 1),
                },
            )

    # 5. Require genuine silhouette rim & direct dark-to-light contrast (blocks flat occluders)
    rim = analyze_held_piece_frame(
        bgr,
        piece_spec=piece_spec,
        cal=c,
        _contacts=jaws,
        held_gripper_pct=held_gripper_pct,
    )
    if not rim.ok or not rim.pawn_detected or rim.occluded:
        return WristGraspVerification(
            ok=False,
            held=False,
            gap_px=round(gap_px, 1),
            pinch_p25_v=round(float(jaws.get("pinch_p25_v", 0.0)), 1),
            reason="wrist_exposure_unstable",
            diagnostics={
                "piece_family": piece_spec.piece_family,
                "shadow_rim": rim.reason,
                "rim_detector": jaws.get("detector"),
                "diameter": rim.D_base_px,
                "gx": rim.edge_gx,
                "bg": rim.right_bg_v,
                **info,
            },
        )

    grip_type = f"{piece_spec.piece_family}_body"
    return WristGraspVerification(
        ok=True,
        held=True,
        grip_type=grip_type,
        gap_px=round(gap_px, 1),
        pinch_p25_v=round(float(jaws.get("pinch_p25_v", 0.0)), 1),
        reason=f"piece_held_{piece_spec.piece_family}",
        diagnostics={
            "piece_family": piece_spec.piece_family,
            "piece_yaw_deg": piece_spec.piece_yaw_deg,
            "expected_grip_width_mm": piece_spec.expected_grip_width_mm,
            "p50": round(float(jaws.get("pinch_p50_v", 0.0)), 1),
            "dark_fill_frac": round(float(jaws.get("dark_fill_frac", 0.0)), 3),
            "fixed_cy": round(float(jaws["fixed"]["cy"]), 1),
            "moving_cy": round(float(jaws["moving"]["cy"]), 1),
            "pad_mode": jaws.get("pad_mode", "neutral"),
            "detector": jaws.get("detector", "piece_neutral"),
            "D_base_px": rim.D_base_px,
            "held_gripper_pct": None if held_gripper_pct is None else round(float(held_gripper_pct), 3),
            "method_gaps": {str(jaws.get("detector", "piece_neutral")): round(gap_px, 1)},
        },
    )


def analyze_held_piece_frame(
    bgr: np.ndarray,
    *,
    piece_spec: PieceTransferSpec,
    cal: WristCalibration | None = None,
    _contacts: dict[str, Any] | None = None,
    held_gripper_pct: float | None = None,
    jaw_yaw_deg: float = 0.0,
    max_comp_mm: float = 10.0,
) -> WristInHandOffset:
    """Estimate held piece base offset and verify rim geometry & contrast."""
    c = cal if cal is not None else load_wrist_calibration()
    if _contacts is None:
        if not is_bgr_frame_clean(bgr):
            return WristInHandOffset(ok=False, pawn_detected=False, occluded=True, reason="torn_or_invalid_frame")
        if held_gripper_pct is not None and math.isfinite(float(held_gripper_pct)):
            ap = float(held_gripper_pct)
            if ap < piece_spec.held_aperture_min_pct:
                return WristInHandOffset(
                    ok=True,
                    pawn_detected=False,
                    grip_type="none",
                    reason=f"aperture_below_piece_min:{ap:.2f}",
                )
            if ap > piece_spec.held_aperture_max_pct:
                return WristInHandOffset(
                    ok=False,
                    pawn_detected=False,
                    occluded=True,
                    reason=f"aperture_above_piece_max:{ap:.2f}",
                )
        jaws, info = _detect_piece_closed_jaws_single(bgr, c, piece_spec)
        if jaws is None:
            return WristInHandOffset(
                ok=False,
                pawn_detected=False,
                occluded=True,
                reason="jaws_not_detected",
                diagnostics={"piece_family": piece_spec.piece_family, **info},
            )
        if jaws.get("touching") or jaws.get("empty_corridor"):
            return WristInHandOffset(
                ok=True,
                pawn_detected=False,
                grip_type="none",
                reason="jaws_touching_empty" if jaws.get("touching") else "empty_pinch_corridor",
            )
    else:
        jaws = _contacts

    h_img, w_img = bgr.shape[:2]
    fixed, moving = jaws["fixed"], jaws["moving"]
    gap_px = float(jaws["gap_px"])
    vv = jaws["vv"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    v_c = int(round(0.5 * (int(fixed["y1"]) + int(moving["y0"]))))
    half_h = min(34, max(24, int(round(gap_px * 0.20))))
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx_full = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gx_in = np.mean(gx_full[max(0, v_c - half_h) : min(h_img, v_c + half_h), :], axis=0)
    ab_lo, ab_hi = max(0, v_c - 175), max(10, v_c - 120)
    bl_lo, bl_hi = min(h_img - 10, v_c + 120), min(h_img, v_c + 175)
    gx_bg = 0.5 * (np.mean(gx_full[ab_lo:ab_hi, :], axis=0) + np.mean(gx_full[bl_lo:bl_hi, :], axis=0))
    gx_net = gx_in - 0.85 * gx_bg

    s_lo, s_hi = 500, min(w_img - 5, 665)

    def _eval_rim_candidate(cand_idx: int) -> tuple[float, float, float, float, float]:
        cand_gx = float(gx_net[cand_idx])
        cand_u = _parabolic_subpx_1d(gx_net, cand_idx)
        r_u0 = min(w_img - 2, int(round(cand_u)) + 10)
        r_u1 = min(w_img, int(round(cand_u)) + 48)
        right_strip = vv[max(0, v_c - 30) : min(h_img, v_c + 30), r_u0:r_u1]
        cand_bg = float(np.median(right_strip)) if right_strip.size > 0 else 0.0
        cx = int(round(cand_u))
        r0, r1 = max(0, v_c - 24), min(h_img, v_c + 24)
        in0, in1 = max(0, cx - 40), max(0, cx - 15)
        out0, out1 = min(w_img, cx + 12), min(w_img, cx + 37)
        cand_dc = 0.0
        cand_dc50 = 0.0
        if r1 > r0 and in1 > in0 and out1 > out0:
            rows = vv[r0:r1]
            row_diffs = np.median(rows[:, out0:out1], axis=1) - np.median(rows[:, in0:in1], axis=1)
            cand_dc = float(np.percentile(row_diffs, 25))
            cand_dc50 = float(np.percentile(row_diffs, 50))
        return cand_gx, cand_u, cand_bg, cand_dc, cand_dc50

    idx_edge = s_lo + int(np.argmax(gx_net[s_lo:s_hi]))
    edge_gx, u_edge, right_bg_v, direct_contrast_p25, direct_contrast_p50 = _eval_rim_candidate(idx_edge)

    # An internal specular ring/collar inside a glossy wood piece can occasionally slightly exceed
    # the outer dark-to-light silhouette rim in Sobel gx while still sitting on dark wood on both
    # sides (low right_bg_v / negative direct_contrast_p25). Prefer the strongest local peak that
    # satisfies the full outer-rim contrast contract without weakening any threshold.
    if (
        edge_gx >= c.held_min_edge_gx
        and (right_bg_v < c.held_min_right_bg_v or direct_contrast_p25 < c.held_min_edge_gx)
    ):
        local_peaks = [
            u
            for u in range(s_lo + 1, s_hi - 1)
            if gx_net[u] >= c.held_min_edge_gx and gx_net[u] >= gx_net[u - 1] and gx_net[u] >= gx_net[u + 1]
        ]
        local_peaks.sort(key=lambda u: float(gx_net[u]), reverse=True)
        for cand_idx in local_peaks:
            c_gx, c_u, c_bg, c_dc, c_dc50 = _eval_rim_candidate(cand_idx)
            if c_bg >= c.held_min_right_bg_v and c_dc >= c.held_min_edge_gx:
                idx_edge = cand_idx
                edge_gx, u_edge, right_bg_v, direct_contrast_p25, direct_contrast_p50 = (
                    c_gx,
                    c_u,
                    c_bg,
                    c_dc,
                    c_dc50,
                )
                break

    sharp_rim = edge_gx >= c.held_min_edge_gx
    # A tall dark non-pawn sitting on a dark square casts a soft penumbra across its base rim,
    # widening the 1-px Sobel slope (e.g. gx=16..26) even when the actual dark-to-light rim step
    # and bright background are very strong (dc25 >= 40, right_bg_v >= 115).
    soft_shadow_rim = (
        piece_spec.is_non_pawn
        and edge_gx >= 14.0
        and direct_contrast_p25 >= 40.0
        and right_bg_v >= 115.0
    )
    # Directional lighting past the fixed jaw tip can cast a narrow shadow band across ~25-30% of
    # the ±24 px contrast strip even when the rim itself is razor-sharp (gx >= 36, right_bg_v >= 95,
    # median contrast p50 >= 55, and even the shadowed quartile remains positive dc25 >= 10).
    partial_jaw_shadow_rim = (
        piece_spec.is_non_pawn
        and edge_gx >= 36.0
        and right_bg_v >= 95.0
        and direct_contrast_p50 >= 55.0
        and direct_contrast_p25 >= 10.0
    )
    occluded = bool(
        not partial_jaw_shadow_rim
        and (
            (not (sharp_rim or soft_shadow_rim))
            or right_bg_v < c.held_min_right_bg_v
            or direct_contrast_p25 < c.held_min_edge_gx
        )
    )

    gy_full = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    u_b0 = max(380, int(round(u_edge)) - 75)
    u_b1 = max(u_b0 + 15, int(round(u_edge)) - 15)
    gy_prof = np.mean(gy_full[:, u_b0:u_b1], axis=1)
    half_search = max(110, int(round(0.65 * piece_spec.wrist_rim_diam_px_max)))
    t_lo, t_hi = max(100, v_c - half_search), max(120, v_c - 20)
    b_lo, b_hi = min(h_img - 25, v_c + 20), min(h_img - 5, v_c + half_search)
    idx_top = t_lo + int(np.argmin(gy_prof[t_lo:t_hi]))
    idx_bot = b_lo + int(np.argmax(gy_prof[b_lo:b_hi]))
    v_top = _parabolic_subpx_1d(gy_prof, idx_top)
    v_bot = _parabolic_subpx_1d(gy_prof, idx_bot)
    v_base = 0.5 * (v_top + v_bot)
    D_base = float(v_bot - v_top)

    diam_bad = D_base < piece_spec.wrist_rim_diam_px_min or D_base > piece_spec.wrist_rim_diam_px_max
    if diam_bad:
        occluded = True

    df_grip = -(u_edge - c.held_u_edge_0_plinth) / c.held_su_px_per_mm
    dr_grip = max(-4.0, min(4.0, (v_base - c.held_v_base_0_plinth) / c.held_sv_px_per_mm))
    df_board, dr_board = _rotate_2d_deg(df_grip, dr_grip, jaw_yaw_deg)

    clamped = abs(df_board) > max_comp_mm or abs(dr_board) > max_comp_mm
    df_out = max(-max_comp_mm, min(max_comp_mm, df_board))
    dr_out = max(-max_comp_mm, min(max_comp_mm, dr_board))

    gx_pen = max(0.0, (55.0 - edge_gx) * 0.025)
    unc_mm = float(c.held_rmse_file_mm + gx_pen + 0.35 + (3.0 if occluded else 0.0))
    grip_type = f"{piece_spec.piece_family}_body"
    reason = "occluded_or_low_contrast_rim" if occluded else f"wrist_held_offset_{grip_type}"
    return WristInHandOffset(
        ok=not occluded,
        pawn_detected=True,
        grip_type=grip_type,
        held_df_mm=round(df_out, 3),
        held_dr_mm=round(dr_out, 3),
        place_z_adjust_mm=0.0,
        uncertainty_mm=round(unc_mm, 3),
        clamped=clamped,
        occluded=occluded,
        u_edge=round(u_edge, 2),
        v_base=round(v_base, 2),
        D_base_px=round(D_base, 2),
        edge_gx=round(edge_gx, 1),
        right_bg_v=round(right_bg_v, 1),
        reason=reason,
        diagnostics={
            "piece_family": piece_spec.piece_family,
            "piece_yaw_deg": piece_spec.piece_yaw_deg,
            "gap_px": round(gap_px, 1),
            "fixed_cy": round(float(fixed["cy"]), 1),
            "moving_cy": round(float(moving["cy"]), 1),
            "jaw_yaw_deg": round(float(jaw_yaw_deg), 2),
            "diam_bad": diam_bad,
            "direct_contrast_p25": round(direct_contrast_p25, 1),
        },
    )


__all__ = [
    "DEFAULT_WRIST_CALIBRATION_PATH",
    "LiftReference",
    "WRIST_FAILURE_CATEGORIES",
    "WristAlignmentResult",
    "WristCalibration",
    "WristGraspVerification",
    "WristInHandOffset",
    "WristObserver",
    "analyze_grasp_verify_frame",
    "analyze_held_pawn_frame",
    "analyze_held_piece_frame",
    "analyze_piece_grasp_verify_frame",
    "analyze_piece_preclose_frame",
    "analyze_preclose_frame",
    "classify_wrist_failure",
    "detect_pink_jaw_pads",
    "is_bgr_frame_clean",
    "load_wrist_calibration",
]
