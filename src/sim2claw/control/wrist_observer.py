"""Calibrated wrist-camera perception for pre-close alignment, grasp verify, and in-hand offset.

Uses the single shared timestamped wrist-camera stream (:class:`SharedCameraStream`) and matches
each frame's exposure timestamp against the arm's pose history (:meth:`SO101Arm.pose_at`) so
working-height parallax, jaw yaw, and exposure skew are explicitly accounted for.
"""

from __future__ import annotations

import functools
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cameras import CameraFrame, is_torn_uvc_frame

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
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] < 240 or bgr.shape[1] < 320:
        return False
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Downsample 4x for sub-millisecond full-width seam detection.
    small = g[::4, ::4]
    rd = np.abs(np.diff(small, axis=0)).mean(axis=1)
    med = float(np.median(rd))
    peak = float(rd.max())
    py = int(np.argmax(rd))
    col_frac = float((np.abs(small[py + 1] - small[py]) > 18.0).mean())
    return not (peak > 15.0 and (peak / max(med, 0.5)) > 4.5 and col_frac > 0.35)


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
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    pink = (
        (r > 1.24 * g)
        & (b >= 0.92 * g)
        & (r >= 115.0)
        & (ss >= 45)
        & ((hh >= 150) | (hh <= 4))
    ).astype(np.uint8)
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
    c = cal if cal is not None else load_wrist_calibration()
    if not is_bgr_frame_clean(bgr):
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="torn_or_invalid_frame")

    h_img, w_img = bgr.shape[:2]
    jaws = detect_pink_jaw_pads(bgr, min_area_px=c.min_jaw_pad_area_px, open_jaws_only=True)
    if not jaws["ok"] or jaws["fixed"] is None:
        return WristAlignmentResult(ok=False, pawn_detected=False, occluded=True, reason="fixed_jaw_not_detected")

    fixed = jaws["fixed"]
    vv = jaws["vv"]
    pm_eff, fx1, fy1, strict_mask, strict_tip = _isolate_open_fixed_jaw_mask(
        bgr, jaws, min_area_px=c.min_jaw_pad_area_px
    )

    # The loose mask alone also fires on the wooden border with no jaw in view.
    if strict_tip is None:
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


def analyze_grasp_verify_frame(
    bgr: np.ndarray,
    *,
    cal: WristCalibration | None = None,
) -> WristGraspVerification:
    """Verify whether a pawn is visually held between the two pink jaw pads after lift."""
    c = cal if cal is not None else load_wrist_calibration()
    if not is_bgr_frame_clean(bgr):
        return WristGraspVerification(ok=False, held=False, reason="torn_or_invalid_frame")

    h_img, w_img = bgr.shape[:2]
    jaws = detect_pink_jaw_pads(bgr, min_area_px=c.min_jaw_pad_area_px, open_jaws_only=False)
    if not jaws["ok"]:
        return WristGraspVerification(ok=False, held=False, reason="jaws_not_detected")

    fixed = jaws["fixed"]
    moving = jaws["moving"]
    gap_px = float(jaws["gap_px"])
    if moving is None or jaws.get("touching") or gap_px < c.min_jaw_gap_px:
        return WristGraspVerification(
            ok=True,
            held=False,
            grip_type="none",
            gap_px=round(gap_px, 1),
            reason="jaws_touching_empty",
            diagnostics={"fixed": fixed, "moving": moving},
        )

    vv = jaws["vv"]
    v_in0 = min(h_img - 10, int(fixed["y1"] + 6))
    v_in1 = max(v_in0 + 8, int(moving["y0"] - 6))
    pinch_v = vv[v_in0:v_in1, 355 : min(w_img, 495)]
    p25 = float(np.percentile(pinch_v, 25))
    p50 = float(np.percentile(pinch_v, 50))
    if p25 > c.max_pinch_p25_v:
        return WristGraspVerification(
            ok=True,
            held=False,
            grip_type="none",
            gap_px=round(gap_px, 1),
            pinch_p25_v=round(p25, 1),
            reason=f"empty_pinch_corridor_p25={p25:.1f}",
            diagnostics={"p50": round(p50, 1)},
        )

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
    gv = analyze_grasp_verify_frame(bgr, cal=c)
    if not gv.ok:
        return WristInHandOffset(ok=False, pawn_detected=False, occluded=True, reason=gv.reason)
    if not gv.held:
        return WristInHandOffset(ok=True, pawn_detected=False, grip_type="none", reason=gv.reason)

    h_img, w_img = bgr.shape[:2]
    jaws = detect_pink_jaw_pads(bgr, min_area_px=c.min_jaw_pad_area_px, open_jaws_only=False)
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
        s_lo, s_hi = 510, min(w_img - 5, 620)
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

    # Sanity check diameter (real Ø18.2 mm base plinth spans ~120..180 px).
    diam_bad = D_base < 95.0 or D_base > 205.0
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
    ) -> WristAlignmentResult:
        """Check jaw-vs-pawn alignment at pre-close working height using 2 fresh pose-matched frames."""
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
            fk_mm = chess_transfer.pinch_board_mm(pose_match["positions"], board_cal)
            yaw_deg = _signed_jaw_yaw_board_deg(pose_match["positions"], board_cal)
            res = analyze_preclose_frame(bgr, fk_z_mm=float(fk_mm[2]), cal=c, jaw_yaw_deg=yaw_deg)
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
                        high_tilt = pitch_tilt_deg > 2.5
                        fk_z_val = float(good[-1].fk_z_mm) if good[-1].fk_z_mm is not None else float(c.pre_fk_z_ref_mm)
                        z_out_of_cal = abs(fk_z_val - float(c.pre_fk_z_ref_mm)) > 9.0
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
    ) -> WristGraspVerification:
        """Verify pawn presence between the two red jaw pads after lift."""
        del board_cal
        t_gate = float(after_mono) if after_mono is not None else time.monotonic()
        votes_held = 0
        votes_empty = 0
        last_res: WristGraspVerification | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None

        for attempt in range(1, max(2, int(max_attempts)) + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                last_res = WristGraspVerification(
                    ok=False, held=False, attempts=attempt, reason=err, pose_skew_ms=pose_match.get("skew_ms")
                )
                self._sleep(0.08)
                continue
            last_seq = frame.seq
            last_bgr = bgr
            res = analyze_grasp_verify_frame(bgr, cal=self.calibration)
            res.frame_seq = frame.seq
            res.pose_skew_ms = pose_match.get("skew_ms")
            res.attempts = attempt
            if held_gripper_pct is not None:
                res.diagnostics["held_gripper_pct"] = round(float(held_gripper_pct), 3)
            last_res = res
            if res.ok:
                if res.held:
                    votes_held += 1
                else:
                    votes_empty += 1
                if votes_held >= 2 or votes_empty >= 2:
                    res.frame_path = self._save_frame(bgr, save_dir, f"wrist_grasp_verify_s{frame.seq}.jpg")
                    return res
            self._sleep(0.04)

        fpath = self._save_frame(last_bgr, save_dir, "wrist_grasp_verify.jpg")
        if last_res is not None:
            last_res.frame_path = fpath
            return last_res
        return WristGraspVerification(ok=False, held=False, attempts=max(2, int(max_attempts)), reason="wrist_unavailable")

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
        good: list[WristInHandOffset] = []
        last_res: WristInHandOffset | None = None
        last_bgr: np.ndarray | None = None
        last_seq: int | None = None

        for attempt in range(1, max(2, int(max_attempts)) + 1):
            frame, bgr, pose_match, err = self.capture_matched_frame(
                arm, after_mono=t_gate, after_seq=last_seq, timeout_s=4.5
            )
            if frame is None or bgr is None or err != "ok":
                last_res = WristInHandOffset(
                    ok=False,
                    pawn_detected=False,
                    occluded=True,
                    attempts=attempt,
                    view_used=view_label,
                    reason=err,
                    pose_skew_ms=pose_match.get("skew_ms"),
                )
                self._sleep(0.08)
                continue
            last_seq = frame.seq
            last_bgr = bgr
            yaw_deg = _signed_jaw_yaw_board_deg(pose_match["positions"], board_cal)
            res = analyze_held_pawn_frame(
                bgr,
                cal=c,
                held_gripper_pct=held_gripper_pct,
                jaw_yaw_deg=yaw_deg,
                max_comp_mm=max_comp_mm,
            )
            res.frame_seq = frame.seq
            res.pose_skew_ms = pose_match.get("skew_ms")
            res.attempts = attempt
            res.view_used = view_label
            last_res = res

            if res.ok and not res.pawn_detected:
                res.frame_path = self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_empty.jpg")
                return res

            if res.ok and res.pawn_detected and not res.occluded:
                good.append(res)
                if len(good) >= 2:
                    spread = math.hypot(
                        good[-1].held_df_mm - good[-2].held_df_mm,
                        good[-1].held_dr_mm - good[-2].held_dr_mm,
                    )
                    if spread <= c.held_max_frame_spread_mm:
                        avg_df = 0.5 * (good[-1].held_df_mm + good[-2].held_df_mm)
                        avg_dr = 0.5 * (good[-1].held_dr_mm + good[-2].held_dr_mm)
                        avg_pz = 0.5 * (good[-1].place_z_adjust_mm + good[-2].place_z_adjust_mm)
                        avg_unc = max(0.5 * (good[-1].uncertainty_mm + good[-2].uncertainty_mm), 0.5 * spread)
                        fpath = self._save_frame(bgr, save_dir, f"wrist_in_hand_{view_label}_s{frame.seq}.jpg")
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
                            diagnostics={**good[-1].diagnostics, "frame_spread_mm": round(spread, 3)},
                        )
            self._sleep(0.05)

        fpath = self._save_frame(last_bgr, save_dir, f"wrist_in_hand_{view_label}_uncertain.jpg")
        if last_res is not None:
            last_res.frame_path = fpath
            last_res.ok = False
            if last_res.reason.startswith("wrist_held_offset"):
                last_res.reason = "wrist_in_hand_frame_spread_exceeded"
            return last_res
        return WristInHandOffset(
            ok=False,
            pawn_detected=False,
            occluded=True,
            attempts=max(2, int(max_attempts)),
            view_used=view_label,
            reason="wrist_in_hand_unavailable",
            frame_path=fpath,
        )


__all__ = [
    "DEFAULT_WRIST_CALIBRATION_PATH",
    "WristAlignmentResult",
    "WristCalibration",
    "WristGraspVerification",
    "WristInHandOffset",
    "WristObserver",
    "analyze_grasp_verify_frame",
    "analyze_held_pawn_frame",
    "analyze_preclose_frame",
    "detect_pink_jaw_pads",
    "is_bgr_frame_clean",
    "load_wrist_calibration",
]
