"""Offline shadow low-light pre-close wrist perception estimator.

Builds strictly on top of existing :mod:`sim2claw.control.wrist_observer` primitives
without modifying ``wrist_observer.py`` or adding any live hardware/controller path.

Design principles:
- Normal-light frames (``raw_luma_p90 >= 90`` and ``span >= 45``) pass through the
  existing ``wrist_observer`` white-reference, exposure-sample, and pre-close analysis
  path unchanged so normal-light behavior and raw dropouts remain intact.
- Shadow-regime frames (e.g., ``P90 ≈ 62``, ``contrast ≈ 53`` under cast arm shadow)
  must pass independent raw 1x signal checks (tear check, local white fixed-finger
  reference neutrality & uniformity, raw unamplified magenta jaw-pad support, head-ROI
  contrast-to-noise ratio, and sharpness) BEFORE adaptive normalization.
- Multi-frame estimation enforces measured pose stationarity and scene stillness, then
  performs pixel-wise temporal median denoising before gain amplification, while
  cross-checking against individual normalized frames and dual gain probes (0.88x/1.12x).
- Uncertainty accounting explicitly preserves calibration RMSE and an uncalibrated
  shadow systematic floor; correlated consecutive frames NEVER reduce systematic error
  by ``1 / sqrt(N)``.
- An optional independently measured :class:`PreclosePrior` may be supplied strictly
  for disagreement rejection (veto only; never blended or used to guess).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from . import wrist_observer as wo
from .poses import JOINTS

# Local anatomical ROIs matching wrist_observer.py (1280x720 innomaker_312 geometry).
_FINGER_SLICE = (slice(246, 290), slice(254, 340))
_PAD_SLICE = (slice(230, 380), slice(330, 520))
_HEAD_ROI_SLICE = (slice(330, 520), slice(460, 650))


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class PoseContext:
    """Honest measured per-frame pose & timing context (never fabricated)."""

    fk_z_mm: float
    jaw_yaw_deg: float = 0.0
    pitch_tilt_deg: float | None = None
    positions_deg: Mapping[str, float] | None = None
    frame_seq: int | None = None
    t_exposure_mono: float | None = None
    pose_skew_ms: float | None = None


@dataclass(frozen=True)
class PreclosePrior:
    """Optional independently measured prior used strictly for rejection (veto only)."""

    df_err_mm: float
    dr_err_mm: float
    uncertainty_mm: float
    source: str
    max_residual_mm: float | None = None


@dataclass(frozen=True)
class LowlightPrecloseConfig:
    """Explicit physical signal, stationarity, normalization, and geometry thresholds."""

    # Preserve existing normal-light behavior above these thresholds.
    normal_light_p90_min: float = 90.0
    normal_light_span_min: float = 45.0

    # Shadow-regime raw 1x signal floors (all required simultaneously).
    shadow_p90_min: float = 48.0
    shadow_span_min: float = 35.0
    finger_green_min: float = 32.0
    finger_green_max: float = 165.0
    finger_std_max: float = 15.0
    finger_rg_range: tuple[float, float] = (0.80, 1.25)
    finger_bg_range: tuple[float, float] = (0.80, 1.35)
    min_raw_magenta_ratio: float = 0.75
    head_roi_span_min: float = 28.0
    min_head_cnr: float = 12.0
    min_norm_sharpness_lap_var: float = 10.0

    # Adaptive local-reference normalization bounds.
    max_gain: float = 3.8
    target_p90: float = 198.0
    target_finger_green: float = 152.0
    max_p95_scaled: float = 242.0
    wb_clip: tuple[float, float] = (0.85, 1.18)
    shadow_chroma_boost: float = 0.35

    # Pose & temporal stationarity checks.
    max_pose_skew_ms: float = wo.MAX_POSE_SKEW_S * 1000
    max_frame_gap_s: float = 0.5  # Offline bursts include sparse 30 fps samples up to 10 frames apart.
    max_joint_drift_deg: float = 0.25
    max_fk_z_spread_mm: float = 0.5
    max_yaw_spread_deg: float = 0.5
    max_interframe_mad: float = 6.5
    max_local_luma_change: float = 0.20  # Fraction of raw head contrast
    min_shadow_frames: int = 2
    require_distinct_seqs_if_present: bool = True

    # Geometry, occlusion, and gain-perturbation vetoes.
    gain_probe_factors: tuple[float, float] = (0.88, 1.12)
    normal_probe_factors: tuple[float, float] = (0.94, 1.07)
    max_gain_probe_shift_mm: float = 0.60
    require_edge_confirmation: bool = True
    min_edge_inliers: int = 20
    min_edge_span_deg: float = 120.0
    max_edge_mad_px: float = 2.2
    max_template_edge_residual_px: float = 9.0
    min_head_flank_contrast: float = 18.0
    max_head_half_luma: float = 85.0
    jaw_tip_u_bounds: tuple[int, int] = (460, 545)
    jaw_tip_v_bounds: tuple[int, int] = (335, 405)
    max_fused_vs_frame_median_mm: float = 0.50
    max_pitch_tilt_deg: float = 2.5
    max_z_offset_from_cal_mm: float = 9.0

    # Honest conservative uncertainty floors (never divided by sqrt(N)).
    shadow_systematic_floor_mm: float = 0.35
    shadow_single_frame_extra_mm: float = 0.20


@dataclass
class ShadowPrecloseResult:
    """Audit-ready offline pre-close alignment estimate with explicit vetoes & evidence."""

    ok: bool
    pawn_detected: bool
    mode: str = "rejected"
    df_err_mm: float | None = None
    dr_err_mm: float | None = None
    uncertainty_mm: float = 99.0
    uncertainty_breakdown: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    u_head: float | None = None
    v_head: float | None = None
    fk_z_mm: float | None = None
    jaw_yaw_deg: float | None = None
    rejection_reason: str | None = None
    rejection_reasons: list[str] = field(default_factory=list)
    frames_input: int = 0
    frames_used: int = 0
    frames_rejected: int = 0
    gain_applied: float = 1.0
    white_balance_bgr: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    chroma_boost: float = 0.0
    confidence_evidence: dict[str, Any] = field(default_factory=dict)
    hardware_authority: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _reject(
    reasons: list[str],
    *,
    frames_input: int = 1,
    frames_used: int = 0,
    frames_rejected: int | None = None,
    fk_z_mm: float | None = None,
    jaw_yaw_deg: float | None = None,
    score: float = 0.0,
    gain_applied: float = 1.0,
    wb: Sequence[float] = (1.0, 1.0, 1.0),
    chroma_boost: float = 0.0,
    evidence: dict[str, Any] | None = None,
) -> ShadowPrecloseResult:
    dedup = list(dict.fromkeys(r for r in reasons if r))
    if not dedup:
        dedup = ["rejected"]
    return ShadowPrecloseResult(
        ok=False,
        pawn_detected=False,
        mode="rejected",
        df_err_mm=None,
        dr_err_mm=None,
        uncertainty_mm=99.0,
        score=round(float(score), 3),
        fk_z_mm=round(float(fk_z_mm), 3) if fk_z_mm is not None and _is_finite_number(fk_z_mm) else None,
        jaw_yaw_deg=round(float(jaw_yaw_deg), 3) if jaw_yaw_deg is not None and _is_finite_number(jaw_yaw_deg) else None,
        rejection_reason=dedup[0],
        rejection_reasons=dedup,
        frames_input=int(frames_input),
        frames_used=int(frames_used),
        frames_rejected=int(frames_rejected if frames_rejected is not None else frames_input - frames_used),
        gain_applied=round(float(gain_applied), 4),
        white_balance_bgr=[round(float(x), 4) for x in wb],
        chroma_boost=round(float(chroma_boost), 4),
        confidence_evidence=dict(evidence or {}),
        hardware_authority=False,
    )


def _validate_pose_context(pose: PoseContext, cfg: LowlightPrecloseConfig) -> list[str]:
    reasons: list[str] = []
    if not isinstance(pose, PoseContext):
        return ["invalid_pose_context"]
    if not _is_finite_number(pose.fk_z_mm) or not _is_finite_number(pose.jaw_yaw_deg):
        reasons.append("invalid_pose_context")
    if pose.pitch_tilt_deg is not None:
        if not _is_finite_number(pose.pitch_tilt_deg):
            reasons.append("invalid_pose_context")
        elif abs(float(pose.pitch_tilt_deg)) > cfg.max_pitch_tilt_deg:
            reasons.append("high_pitch_tilt")
    if pose.pose_skew_ms is not None:
        if not _is_finite_number(pose.pose_skew_ms):
            reasons.append("invalid_pose_context")
        elif abs(float(pose.pose_skew_ms)) > cfg.max_pose_skew_ms:
            reasons.append("pose_skew_exceeded")
    if pose.positions_deg is not None:
        if not isinstance(pose.positions_deg, Mapping) or set(pose.positions_deg.keys()) != set(JOINTS):
            reasons.append("invalid_pose_context")
        elif any(not _is_finite_number(pose.positions_deg[j]) for j in JOINTS):
            reasons.append("invalid_pose_context")
    if pose.frame_seq is not None:
        if isinstance(pose.frame_seq, bool) or not isinstance(pose.frame_seq, (int, np.integer)) or int(pose.frame_seq) < 0:
            reasons.append("invalid_pose_context")
    if pose.t_exposure_mono is not None and (
        not _is_finite_number(pose.t_exposure_mono) or pose.t_exposure_mono < 0
    ):
        reasons.append("invalid_pose_context")
    return reasons


def _validate_prior(prior: PreclosePrior | None) -> list[str]:
    if prior is None:
        return []
    if (
        not isinstance(prior, PreclosePrior)
        or not _is_finite_number(prior.df_err_mm)
        or not _is_finite_number(prior.dr_err_mm)
        or not _is_finite_number(prior.uncertainty_mm)
        or float(prior.uncertainty_mm) <= 0.0
        or not isinstance(prior.source, str)
        or not prior.source.strip()
        or (prior.max_residual_mm is not None and (not _is_finite_number(prior.max_residual_mm) or float(prior.max_residual_mm) <= 0.0))
    ):
        return ["invalid_prior"]
    return []


def _estimate_spatial_noise_sigma(gray_patch: np.ndarray) -> float:
    """Robust Immerseel-style Laplacian MAD spatial noise estimate on a flat patch."""
    lap = cv2.Laplacian(gray_patch.astype(np.float32), cv2.CV_32F)
    return float(np.median(np.abs(lap)) * 1.4826 / math.sqrt(20.0))


def assess_preclose_signal(
    bgr: np.ndarray,
    *,
    cal: wo.WristCalibration | None = None,
    config: LowlightPrecloseConfig | None = None,
) -> dict[str, Any]:
    """Inspect raw 1x BGR frame signal, tear cleanliness, finger reference, and pad support."""
    c = cal if cal is not None else wo.load_wrist_calibration()
    cfg = config if config is not None else LowlightPrecloseConfig()

    if (
        bgr is None
        or not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or bgr.shape[2] != 3
        or bgr.dtype != np.uint8
        or bgr.shape[:2] != (720, 1280)
    ):
        return {"ok": False, "regime": "rejected", "rejection_reasons": ["torn_or_invalid_frame"]}

    if not wo.is_bgr_frame_clean(bgr):
        return {"ok": False, "regime": "rejected", "rejection_reasons": ["torn_or_invalid_frame"]}

    gray_sub = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    p10, p50, p90, p95 = [float(x) for x in np.percentile(gray_sub, (10, 50, 90, 95))]
    span = p90 - p10
    clipped_frac = float(np.mean(gray_sub >= 250))

    if (p90 >= 253.0 and clipped_frac >= 0.25) or (p90 >= 245.0 and clipped_frac >= 0.20):
        return {
            "ok": False,
            "regime": "rejected",
            "rejection_reasons": ["overexposed_frame"],
            "raw_luma_p10": round(p10, 3),
            "raw_luma_p50": round(p50, 3),
            "raw_luma_p90": round(p90, 3),
            "raw_luma_p95": round(p95, 3),
            "raw_luma_span": round(span, 3),
            "raw_clipped_frac": round(clipped_frac, 4),
        }

    finger = bgr[_FINGER_SLICE]
    fb, fg, fr = [float(x) for x in np.median(finger, axis=(0, 1))]
    f_std_max = float(finger.std(axis=(0, 1)).max())
    finger_gray = cv2.cvtColor(finger, cv2.COLOR_BGR2GRAY)
    spatial_noise = _estimate_spatial_noise_sigma(finger_gray)

    pad_roi = bgr[_PAD_SLICE]
    raw_magenta_px = int(np.count_nonzero(wo._magenta_support(pad_roi)))
    pad_rg = cv2.subtract(pad_roi[:, :, 2], pad_roi[:, :, 1])
    raw_pad_rg_ge8_px = int(np.count_nonzero(pad_rg >= 8))

    # Bounded 1x white-reference chromatic adaptation (zero luminance gain, zero chroma boost)
    # preserves true magenta reflectance under cool/warm illuminants while neutral gray/wood
    # still fail _magenta_support (requires simultaneous R > G and B > G).
    finger_valid_for_wb = (
        cfg.finger_green_min <= fg <= cfg.finger_green_max
        and f_std_max <= cfg.finger_std_max
        and fg >= 1.0
        and cfg.finger_rg_range[0] <= (fr / fg) <= cfg.finger_rg_range[1]
        and cfg.finger_bg_range[0] <= (fb / fg) <= cfg.finger_bg_range[1]
    )
    if finger_valid_for_wb:
        wb_b = float(np.clip(fg / max(fb, 1.0), cfg.wb_clip[0], cfg.wb_clip[1]))
        wb_r = float(np.clip(fg / max(fr, 1.0), cfg.wb_clip[0], cfg.wb_clip[1]))
        pad_wb1x = cv2.transform(pad_roi, np.diag([wb_b, 1.0, wb_r]))
        wb1x_magenta_px = int(np.count_nonzero(wo._magenta_support(pad_wb1x)))
        wb1x_pad_rg_ge8_px = int(np.count_nonzero(cv2.subtract(pad_wb1x[:, :, 2], pad_wb1x[:, :, 1]) >= 8))
    else:
        wb1x_magenta_px = raw_magenta_px
        wb1x_pad_rg_ge8_px = raw_pad_rg_ge8_px

    head_gray = cv2.cvtColor(bgr[_HEAD_ROI_SLICE], cv2.COLOR_BGR2GRAY)
    hp10, hp50, hp90 = [float(x) for x in np.percentile(head_gray, (10, 50, 90))]
    head_span = hp90 - hp10
    head_cnr = head_span / max(spatial_noise, 1.0)
    raw_head_lap = float(cv2.Laplacian(head_gray, cv2.CV_64F).var())

    base_metrics: dict[str, Any] = {
        "raw_luma_p10": round(p10, 3),
        "raw_luma_p50": round(p50, 3),
        "raw_luma_p90": round(p90, 3),
        "raw_luma_p95": round(p95, 3),
        "raw_luma_span": round(span, 3),
        "raw_clipped_frac": round(clipped_frac, 4),
        "finger_med_bgr": [round(fb, 2), round(fg, 2), round(fr, 2)],
        "finger_std_max": round(f_std_max, 3),
        "spatial_noise_sigma": round(spatial_noise, 3),
        "raw_magenta_px": raw_magenta_px,
        "raw_pad_rg_ge8_px": raw_pad_rg_ge8_px,
        "wb1x_magenta_px": wb1x_magenta_px,
        "wb1x_pad_rg_ge8_px": wb1x_pad_rg_ge8_px,
        "finger_valid_for_wb": finger_valid_for_wb,
        "head_roi_p10_p50_p90": [round(hp10, 2), round(hp50, 2), round(hp90, 2)],
        "head_roi_span": round(head_span, 2),
        "head_roi_cnr": round(head_cnr, 2),
        "head_roi_lap_var_raw": round(raw_head_lap, 2),
    }

    # Always compute finger ratios for diagnostics even in normal light.
    if fg >= 1.0:
        base_metrics["finger_rg_ratio"] = round(fr / fg, 3)
        base_metrics["finger_bg_ratio"] = round(fb / fg, 3)

    # Normal-light regime: preserve exact existing wrist_observer gate boundary.
    if p90 >= cfg.normal_light_p90_min and span >= cfg.normal_light_span_min:
        return {"ok": True, "regime": "normal_light", "rejection_reasons": [], **base_metrics}

    # Shadow low-light regime: enforce ALL independent physical signal checks.
    reasons = _shadow_signal_rejections(base_metrics, c, cfg)
    if reasons:
        return {"ok": False, "regime": "rejected", "rejection_reasons": reasons, **base_metrics}
    return {"ok": True, "regime": "shadow_lowlight", "rejection_reasons": [], **base_metrics}


def _shadow_signal_rejections(
    metrics: Mapping[str, Any],
    cal: wo.WristCalibration,
    cfg: LowlightPrecloseConfig,
) -> list[str]:
    """Validate all independent raw 1x shadow signal requirements."""
    reasons: list[str] = []
    p90 = float(metrics["raw_luma_p90"])
    span = float(metrics["raw_luma_span"])
    fb, fg, fr = [float(x) for x in metrics["finger_med_bgr"]]
    f_std_max = float(metrics["finger_std_max"])
    raw_magenta_px = int(metrics["raw_magenta_px"])
    raw_pad_rg_ge8_px = int(metrics["raw_pad_rg_ge8_px"])
    head_span = float(metrics["head_roi_span"])
    head_cnr = float(metrics["head_roi_cnr"])

    if p90 < cfg.shadow_p90_min:
        reasons.append("insufficient_signal_dark")
    if span < cfg.shadow_span_min:
        reasons.append("insufficient_signal_contrast")
    if fg < cfg.finger_green_min:
        reasons.append("finger_reference_too_dark")
    elif fg > cfg.finger_green_max:
        reasons.append("finger_reference_too_bright")
    if f_std_max > cfg.finger_std_max:
        reasons.append("finger_reference_nonuniform")
    if fg >= 1.0:
        rg_ratio = fr / fg
        bg_ratio = fb / fg
        if not (cfg.finger_rg_range[0] <= rg_ratio <= cfg.finger_rg_range[1]) or not (
            cfg.finger_bg_range[0] <= bg_ratio <= cfg.finger_bg_range[1]
        ):
            reasons.append("finger_color_cast_invalid")
    else:
        reasons.append("finger_color_cast_invalid")

    min_mag = int(round(cfg.min_raw_magenta_ratio * cal.min_jaw_pad_area_px))
    if bool(metrics.get("finger_valid_for_wb")):
        eff_magenta_px = max(raw_magenta_px, int(metrics.get("wb1x_magenta_px", raw_magenta_px)))
        eff_pad_rg_ge8_px = max(raw_pad_rg_ge8_px, int(metrics.get("wb1x_pad_rg_ge8_px", raw_pad_rg_ge8_px)))
    else:
        eff_magenta_px = raw_magenta_px
        eff_pad_rg_ge8_px = raw_pad_rg_ge8_px
    if eff_magenta_px < min_mag or eff_pad_rg_ge8_px < cal.min_jaw_pad_area_px:
        reasons.append("raw_pad_support_insufficient")
    if head_span < cfg.head_roi_span_min:
        reasons.append("head_contrast_too_low")
    if head_cnr < cfg.min_head_cnr:
        reasons.append("head_cnr_too_low")
    return reasons


def normalize_shadow_preclose_frame(
    bgr: np.ndarray,
    *,
    cal: wo.WristCalibration | None = None,
    config: LowlightPrecloseConfig | None = None,
    signal: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adaptively normalize a verified shadow-regime frame using local finger & pad references."""
    c = cal if cal is not None else wo.load_wrist_calibration()
    cfg = config if config is not None else LowlightPrecloseConfig()
    sig = dict(signal) if signal is not None else assess_preclose_signal(bgr, cal=c, config=cfg)
    if not sig.get("ok") or sig.get("regime") != "shadow_lowlight":
        raise ValueError(f"Frame failed shadow signal checks: {sig.get('rejection_reasons')}")

    fb, fg, fr = [float(x) for x in sig["finger_med_bgr"]]
    p90 = float(sig["raw_luma_p90"])
    p95 = float(sig["raw_luma_p95"])

    wb_b = float(np.clip(fg / max(fb, 1.0), cfg.wb_clip[0], cfg.wb_clip[1]))
    wb_r = float(np.clip(fg / max(fr, 1.0), cfg.wb_clip[0], cfg.wb_clip[1]))
    wb_mat = np.diag([wb_b, 1.0, wb_r])
    balanced = cv2.transform(bgr, wb_mat)

    g_p90 = cfg.target_p90 / max(p90, 1.0)
    g_fing = cfg.target_finger_green / max(fg, 1.0)
    g_clip = cfg.max_p95_scaled / max(p95, 1.0)
    gain = float(max(1.0, min(cfg.max_gain, g_clip, 0.5 * (g_p90 + g_fing))))

    scaled = cv2.convertScaleAbs(balanced, alpha=gain)
    boost = float(cfg.shadow_chroma_boost)
    if boost > 0.0:
        chroma = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -boost, 1.0 + boost]],
            dtype=np.float64,
        )
        normalized = cv2.transform(scaled, chroma)
    else:
        normalized = scaled

    norm_head_gray = cv2.cvtColor(normalized[_HEAD_ROI_SLICE], cv2.COLOR_BGR2GRAY)
    norm_lap = float(cv2.Laplacian(norm_head_gray, cv2.CV_64F).var())
    meta = {
        "white_balance_bgr": [round(wb_b, 4), 1.0, round(wb_r, 4)],
        "gain_applied": round(gain, 4),
        "chroma_boost": round(boost, 4),
        "norm_head_lap_var": round(norm_lap, 2),
    }
    return normalized, meta


def _check_head_occlusion(
    norm_bgr: np.ndarray,
    u_head: float,
    v_head: float,
    fk_z_mm: float,
    strict_tip: Sequence[int] | None,
    cfg: LowlightPrecloseConfig,
) -> tuple[bool, dict[str, Any]]:
    """Verify full-head silhouette contrast across all four exterior flanks and interior halves.

    ``wrist_observer._fit_preclose_head_edge`` only scans the left 72..288 deg arc, so a dark
    or mid-tone occluder over the right half of the pawn head can pass the left arc fit.
    Check dark-to-light contrast across right/left/top/bottom exterior flanks (excluding the
    narrow neck corridor and fixed jaw) and verify no interior head half is bright-occluded.
    """
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    r_nom = max(33.0, min(45.0, 42.5 - 0.35 * (float(fk_z_mm) - 40.0)))
    cx, cy = float(u_head), float(v_head)
    pad = int(math.ceil(1.5 * r_nom)) + 2
    y0, y1 = max(0, int(math.floor(cy)) - pad), min(h, int(math.ceil(cy)) + pad + 1)
    x0, x1 = max(0, int(math.floor(cx)) - pad), min(w, int(math.ceil(cx)) + pad + 1)
    patch = gray[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx = xx - cx
    dy = yy - cy
    rr = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx))

    jaw_mask = np.zeros(patch.shape, dtype=bool)
    if strict_tip is not None and len(strict_tip) == 2:
        jy = min(y1, int(strict_tip[1]) + 6) - y0
        jx = min(x1, int(strict_tip[0]) + 6) - x0
        if jy > 0 and jx > 0:
            jaw_mask[:jy, :jx] = True

    in_mask = (rr <= 0.78 * r_nom) & (~jaw_mask)
    if not in_mask.any():
        return False, {"reason": "empty_head_interior"}
    in_med = float(np.median(patch[in_mask]))
    half_masks = {
        "L": in_mask & (dx < 0),
        "R": in_mask & (dx >= 0),
        "T": in_mask & (dy < 0),
        "B": in_mask & (dy >= 0),
    }
    in_halves = {k: round(float(np.median(patch[m])), 1) for k, m in half_masks.items() if m.any()}
    max_in_half = max(in_halves.values()) if in_halves else 255.0

    ext_ring = (rr >= 1.12 * r_nom) & (rr <= 1.45 * r_nom) & (~jaw_mask)
    rt = ext_ring & (ang >= -85.0) & (ang <= -32.0)
    rb = ext_ring & (ang >= 32.0) & (ang <= 85.0)
    lt = ext_ring & (ang >= -155.0) & (ang <= -95.0)
    lb = ext_ring & (ang >= 95.0) & (ang <= 155.0)
    flanks = {"R": rt | rb, "L": lt | lb, "T": rt | lt, "B": rb | lb}
    flank_c = {
        k: round(float(np.median(patch[m])) - in_med, 1) if m.any() else -99.0
        for k, m in flanks.items()
    }
    min_flank_c = min(flank_c.values())
    ok = (min_flank_c >= cfg.min_head_flank_contrast) and (max_in_half <= cfg.max_head_half_luma)
    return ok, {
        "flank_contrast": flank_c,
        "min_flank_contrast": round(min_flank_c, 1),
        "in_half_med": in_halves,
        "max_in_half_luma": round(max_in_half, 1),
        "ok": ok,
    }


def _check_geometry_and_probes(
    norm_bgr: np.ndarray,
    pose: PoseContext,
    *,
    cal: wo.WristCalibration,
    cfg: LowlightPrecloseConfig,
    is_shadow: bool,
    probe_source_bgr: np.ndarray | None = None,
    base_gain: float = 1.0,
) -> tuple[wo.WristAlignmentResult, list[str], dict[str, Any]]:
    """Run existing wrist_observer pre-close analysis + independent geometry & gain-probe vetoes."""
    res = wo._analyze_preclose_frame_clean(
        norm_bgr, fk_z_mm=float(pose.fk_z_mm), cal=cal, jaw_yaw_deg=float(pose.jaw_yaw_deg)
    )
    reasons: list[str] = []
    ev: dict[str, Any] = {}

    if not res.ok or not res.pawn_detected:
        code = res.reason.split(":")[0] if res.reason else "preclose_analysis_failed"
        reasons.append(code)
        ev["observer_reason"] = res.reason
        return res, reasons, ev

    # 1. Rigidly-mounted fixed jaw tip envelope check in shadow mode (catches jaw occlusion / mask bleed).
    strict_tip = (res.diagnostics or {}).get("strict_jaw_tip")
    ev["strict_jaw_tip"] = strict_tip
    if is_shadow:
        if strict_tip is None or len(strict_tip) != 2:
            reasons.append("fixed_jaw_not_detected")
        else:
            tx, ty = int(strict_tip[0]), int(strict_tip[1])
            if not (cfg.jaw_tip_u_bounds[0] <= tx <= cfg.jaw_tip_u_bounds[1]) or not (
                cfg.jaw_tip_v_bounds[0] <= ty <= cfg.jaw_tip_v_bounds[1]
            ):
                reasons.append("jaw_tip_out_of_bounds")

    # 2. Independent head-edge circle fit confirmation (mandatory in shadow mode).
    edge = (res.diagnostics or {}).get("edge_head")
    ev["edge_head"] = edge
    dz = float(pose.fk_z_mm) - float(cal.pre_fk_z_ref_mm)
    if is_shadow and cfg.require_edge_confirmation:
        if not isinstance(edge, Mapping) or not edge.get("ok"):
            reasons.append("edge_head_unconfirmed")
        else:
            inliers = int(edge.get("inliers", 0))
            span_deg = float(edge.get("span_deg", 0.0))
            mad_px = float(edge.get("mad", 99.0))
            if inliers < cfg.min_edge_inliers or span_deg < cfg.min_edge_span_deg or mad_px > cfg.max_edge_mad_px:
                reasons.append("edge_head_unconfirmed")
            if res.u_head is not None and res.v_head is not None:
                tpl_edge_res_px = math.hypot(float(edge["u"]) - float(res.u_head), float(edge["v"]) - float(res.v_head))
                ev["template_edge_residual_px"] = round(tpl_edge_res_px, 3)
                if tpl_edge_res_px > cfg.max_template_edge_residual_px:
                    reasons.append("template_edge_disagreement")

    # 2b. Full-head bilateral flank & half-interior occlusion check in shadow mode.
    if is_shadow and res.u_head is not None and res.v_head is not None:
        occ_ok, occ_info = _check_head_occlusion(
            norm_bgr, float(res.u_head), float(res.v_head), float(pose.fk_z_mm), strict_tip, cfg
        )
        ev["head_occlusion"] = occ_info
        if not occ_ok:
            reasons.append("head_partially_occluded")

    # 3. Working-height calibration range & outlier check (matching wrist_observer.check_preclose_alignment).
    if abs(dz) > cfg.max_z_offset_from_cal_mm:
        reasons.append("z_out_of_cal")
    radial = math.hypot(float(res.df_err_mm), float(res.dr_err_mm))
    clamped = abs(float(res.df_err_mm)) > cal.pre_max_correction_mm or abs(float(res.dr_err_mm)) > cal.pre_max_correction_mm
    if radial > min(8.5, 1.5 * float(cal.pre_max_correction_mm)) or (clamped and float(res.score) < 0.65):
        reasons.append("outlier_untrusted")

    # 4. Exposure/gain perturbation stability probes.
    factors = cfg.gain_probe_factors if is_shadow else (cfg.normal_probe_factors if base_gain != 1.0 else ())
    max_shift = cfg.max_gain_probe_shift_mm if is_shadow else 0.5 * float(cal.pre_max_frame_spread_mm)
    probe_shifts: dict[str, float | None] = {}
    probe_failed = False
    for factor in factors:
        if is_shadow:
            p_bgr = cv2.convertScaleAbs(norm_bgr, alpha=float(factor))
        else:
            src = probe_source_bgr if probe_source_bgr is not None else norm_bgr
            p_bgr = cv2.convertScaleAbs(src, alpha=float(base_gain) * float(factor))
        pr = wo._analyze_preclose_frame_clean(
            p_bgr, fk_z_mm=float(pose.fk_z_mm), cal=cal, jaw_yaw_deg=float(pose.jaw_yaw_deg)
        )
        if not pr.ok or not pr.pawn_detected:
            probe_shifts[f"{factor:.2f}"] = None
            probe_failed = True
        else:
            shift = math.hypot(float(pr.df_err_mm) - float(res.df_err_mm), float(pr.dr_err_mm) - float(res.dr_err_mm))
            probe_shifts[f"{factor:.2f}"] = round(shift, 4)
            if shift > max_shift:
                probe_failed = True
    ev["gain_probe_shifts_mm"] = probe_shifts
    valid_shifts = [v for v in probe_shifts.values() if v is not None]
    ev["max_gain_probe_shift_mm"] = round(max(valid_shifts), 4) if valid_shifts else 0.0
    if probe_failed:
        reasons.append("gain_probe_unstable" if is_shadow else "wrist_exposure_unstable")

    return res, reasons, ev


def _check_prior_veto(
    df_err_mm: float,
    dr_err_mm: float,
    est_unc_mm: float,
    prior: PreclosePrior | None,
) -> tuple[list[str], dict[str, Any] | None]:
    if prior is None:
        return [], None
    residual = math.hypot(df_err_mm - float(prior.df_err_mm), dr_err_mm - float(prior.dr_err_mm))
    limit = (
        float(prior.max_residual_mm)
        if prior.max_residual_mm is not None
        else max(2.5, 2.5 * math.hypot(float(prior.uncertainty_mm), float(est_unc_mm)))
    )
    info = {
        "source": prior.source,
        "prior_df_dr_mm": [round(float(prior.df_err_mm), 3), round(float(prior.dr_err_mm), 3)],
        "prior_uncertainty_mm": round(float(prior.uncertainty_mm), 3),
        "residual_mm": round(residual, 3),
        "veto_limit_mm": round(limit, 3),
        "vetoed": bool(residual > limit),
        "used_for_blending": False,
    }
    return (["prior_disagreement_veto"] if residual > limit else []), info


def _build_uncertainty(
    cal: wo.WristCalibration,
    cfg: LowlightPrecloseConfig,
    *,
    score: float,
    gain_sens_mm: float,
    frame_spread_mm: float,
    edge_mad_px: float | None,
    is_shadow: bool,
    single_frame: bool,
    correlated_consecutive: bool,
) -> tuple[float, dict[str, Any]]:
    cal_rmse = math.hypot(float(cal.pre_rmse_file_mm), float(cal.pre_rmse_rank_mm))
    score_pen = max(0.0, (0.60 - float(score)) * 2.5)
    min_k = min(abs(float(cal.pre_ku_df_px_per_mm)), abs(float(cal.pre_kv_dr_px_per_mm)))
    edge_res_mm = (float(edge_mad_px) / max(min_k, 1.0)) if edge_mad_px is not None else 0.0
    shadow_floor = float(cfg.shadow_systematic_floor_mm) if is_shadow else 0.0
    single_extra = float(cfg.shadow_single_frame_extra_mm) if (is_shadow and single_frame) else 0.0

    # Combine independent calibration/systematic terms in quadrature + conservative spread/gain floors;
    # NEVER divide calibration or systematic error by sqrt(N) on correlated video frames.
    if is_shadow:
        total = math.hypot(cal_rmse, shadow_floor, edge_res_mm, gain_sens_mm, 0.5 * frame_spread_mm) + score_pen + single_extra
    else:
        total = max(cal_rmse + score_pen, 0.5 * frame_spread_mm, gain_sens_mm)

    breakdown = {
        "calibration_rmse_mm": round(cal_rmse, 4),
        "score_penalty_mm": round(score_pen, 4),
        "gain_sensitivity_mm": round(gain_sens_mm, 4),
        "frame_spread_mm": round(frame_spread_mm, 4),
        "edge_residual_mm": round(edge_res_mm, 4),
        "shadow_systematic_floor_mm": round(shadow_floor, 4),
        "single_frame_shadow_extra_mm": round(single_extra, 4),
        "correlated_consecutive_frames": bool(correlated_consecutive),
        "note": "Systematic/calibration terms are never divided by sqrt(N).",
    }
    return round(total, 3), breakdown


def estimate_preclose_frame(
    bgr: np.ndarray,
    pose: PoseContext,
    *,
    cal: wo.WristCalibration | None = None,
    config: LowlightPrecloseConfig | None = None,
    prior: PreclosePrior | None = None,
) -> ShadowPrecloseResult:
    """Estimate pre-close arm-vs-pawn offset on a single BGR frame (offline only)."""
    c = cal if cal is not None else wo.load_wrist_calibration()
    cfg = config if config is not None else LowlightPrecloseConfig()

    pose_errs = _validate_pose_context(pose, cfg) + _validate_prior(prior)
    if pose_errs:
        return _reject(pose_errs, frames_input=1)

    sig = assess_preclose_signal(bgr, cal=c, config=cfg)
    if not sig.get("ok"):
        return _reject(
            list(sig.get("rejection_reasons") or ["insufficient_signal"]),
            frames_input=1,
            fk_z_mm=pose.fk_z_mm,
            jaw_yaw_deg=pose.jaw_yaw_deg,
            evidence={"signal": sig},
        )

    if sig["regime"] == "normal_light":
        # Exact preservation of existing wrist_observer normal-light pipeline.
        balanced = wo._wrist_white_reference(bgr, c, closed=False)
        sample, gain, light = wo._wrist_sample(balanced, c, closed=False)
        if light is not None:
            return _reject(
                ["wrist_exposure_unstable"],
                frames_input=1,
                fk_z_mm=pose.fk_z_mm,
                jaw_yaw_deg=pose.jaw_yaw_deg,
                gain_applied=float(gain),
                evidence={"signal": sig, "wrist_sample_light_reject": light},
            )
        res, geo_errs, geo_ev = _check_geometry_and_probes(
            sample, pose, cal=c, cfg=cfg, is_shadow=False, probe_source_bgr=balanced, base_gain=float(gain)
        )
        if geo_errs:
            return _reject(
                geo_errs,
                frames_input=1,
                fk_z_mm=pose.fk_z_mm,
                jaw_yaw_deg=pose.jaw_yaw_deg,
                score=res.score,
                gain_applied=float(gain),
                evidence={"signal": sig, "geometry": geo_ev},
            )
        edge = (res.diagnostics or {}).get("edge_head")
        unc, unc_bk = _build_uncertainty(
            c, cfg,
            score=float(res.score),
            gain_sens_mm=float(geo_ev.get("max_gain_probe_shift_mm", 0.0)),
            frame_spread_mm=0.0,
            edge_mad_px=float(edge["mad"]) if isinstance(edge, Mapping) and edge.get("mad") is not None else None,
            is_shadow=False,
            single_frame=True,
            correlated_consecutive=False,
        )
        prior_errs, prior_info = _check_prior_veto(float(res.df_err_mm), float(res.dr_err_mm), unc, prior)
        if prior_errs:
            return _reject(
                prior_errs,
                frames_input=1,
                fk_z_mm=pose.fk_z_mm,
                jaw_yaw_deg=pose.jaw_yaw_deg,
                score=res.score,
                gain_applied=float(gain),
                evidence={"signal": sig, "geometry": geo_ev, "prior": prior_info},
            )
        return ShadowPrecloseResult(
            ok=True,
            pawn_detected=True,
            mode="normal_light_passthrough",
            df_err_mm=round(float(res.df_err_mm), 3),
            dr_err_mm=round(float(res.dr_err_mm), 3),
            uncertainty_mm=unc,
            uncertainty_breakdown=unc_bk,
            score=round(float(res.score), 3),
            u_head=res.u_head,
            v_head=res.v_head,
            fk_z_mm=round(float(pose.fk_z_mm), 3),
            jaw_yaw_deg=round(float(pose.jaw_yaw_deg), 3),
            frames_input=1,
            frames_used=1,
            frames_rejected=0,
            gain_applied=round(float(gain), 4),
            white_balance_bgr=[1.0, 1.0, 1.0],
            chroma_boost=0.0,
            confidence_evidence={
                "signal": sig,
                "geometry": geo_ev,
                "observer_diagnostics": res.diagnostics,
                **({"prior": prior_info} if prior_info is not None else {}),
            },
            hardware_authority=False,
        )

    # Shadow low-light single-frame branch.
    norm_bgr, norm_meta = normalize_shadow_preclose_frame(bgr, cal=c, config=cfg, signal=sig)
    if float(norm_meta["norm_head_lap_var"]) < cfg.min_norm_sharpness_lap_var:
        return _reject(
            ["blurred_frame"],
            frames_input=1,
            fk_z_mm=pose.fk_z_mm,
            jaw_yaw_deg=pose.jaw_yaw_deg,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={"signal": sig, "normalization": norm_meta},
        )

    res, geo_errs, geo_ev = _check_geometry_and_probes(
        norm_bgr, pose, cal=c, cfg=cfg, is_shadow=True, base_gain=float(norm_meta["gain_applied"])
    )
    if geo_errs:
        return _reject(
            geo_errs,
            frames_input=1,
            fk_z_mm=pose.fk_z_mm,
            jaw_yaw_deg=pose.jaw_yaw_deg,
            score=res.score,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={"signal": sig, "normalization": norm_meta, "geometry": geo_ev},
        )

    edge = (res.diagnostics or {}).get("edge_head")
    unc, unc_bk = _build_uncertainty(
        c, cfg,
        score=float(res.score),
        gain_sens_mm=float(geo_ev.get("max_gain_probe_shift_mm", 0.0)),
        frame_spread_mm=0.0,
        edge_mad_px=float(edge["mad"]) if isinstance(edge, Mapping) and edge.get("mad") is not None else None,
        is_shadow=True,
        single_frame=True,
        correlated_consecutive=False,
    )
    prior_errs, prior_info = _check_prior_veto(float(res.df_err_mm), float(res.dr_err_mm), unc, prior)
    if prior_errs:
        return _reject(
            prior_errs,
            frames_input=1,
            fk_z_mm=pose.fk_z_mm,
            jaw_yaw_deg=pose.jaw_yaw_deg,
            score=res.score,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={"signal": sig, "normalization": norm_meta, "geometry": geo_ev, "prior": prior_info},
        )

    return ShadowPrecloseResult(
        ok=True,
        pawn_detected=True,
        mode="shadow_lowlight_single",
        df_err_mm=round(float(res.df_err_mm), 3),
        dr_err_mm=round(float(res.dr_err_mm), 3),
        uncertainty_mm=unc,
        uncertainty_breakdown=unc_bk,
        score=round(float(res.score), 3),
        u_head=res.u_head,
        v_head=res.v_head,
        fk_z_mm=round(float(pose.fk_z_mm), 3),
        jaw_yaw_deg=round(float(pose.jaw_yaw_deg), 3),
        frames_input=1,
        frames_used=1,
        frames_rejected=0,
        gain_applied=float(norm_meta["gain_applied"]),
        white_balance_bgr=list(norm_meta["white_balance_bgr"]),
        chroma_boost=float(norm_meta["chroma_boost"]),
        confidence_evidence={
            "signal": sig,
            "normalization": norm_meta,
            "geometry": geo_ev,
            "observer_diagnostics": res.diagnostics,
            **({"prior": prior_info} if prior_info is not None else {}),
        },
        hardware_authority=False,
    )


def estimate_preclose_multiframe(
    frames: Sequence[tuple[np.ndarray, PoseContext]],
    *,
    cal: wo.WristCalibration | None = None,
    config: LowlightPrecloseConfig | None = None,
    prior: PreclosePrior | None = None,
) -> ShadowPrecloseResult:
    """Stationary multi-frame offline pre-close estimator with temporal median fusion."""
    c = cal if cal is not None else wo.load_wrist_calibration()
    cfg = config if config is not None else LowlightPrecloseConfig()
    n_in = len(frames) if frames is not None else 0

    prior_val_errs = _validate_prior(prior)
    if prior_val_errs:
        return _reject(prior_val_errs, frames_input=n_in)
    if type(cfg.min_shadow_frames) is not int or cfg.min_shadow_frames < 2:
        return _reject(["invalid_min_shadow_frames"], frames_input=n_in)
    if not n_in or any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in frames):
        return _reject(["invalid_input"], frames_input=0)
    if n_in == 1:
        bgr0, pose0 = frames[0]
        single_res = estimate_preclose_frame(bgr0, pose0, cal=c, config=cfg, prior=prior)
        if single_res.ok and single_res.mode == "shadow_lowlight_single" and cfg.min_shadow_frames > 1:
            return _reject(
                ["insufficient_valid_frames"],
                frames_input=1,
                frames_used=1,
                frames_rejected=0,
                fk_z_mm=pose0.fk_z_mm,
                jaw_yaw_deg=pose0.jaw_yaw_deg,
                evidence={"single_frame_result": single_res.to_dict()},
            )
        return single_res

    # 1. Validate pose contexts and raw 1x signal per frame; reject corrupt/torn frames before fusion.
    valid_items: list[tuple[np.ndarray, PoseContext, dict[str, Any]]] = []
    rejected_per_frame: list[dict[str, Any]] = []
    all_reject_codes: list[str] = []
    last_seq = last_time = None
    poses = [pose for _, pose in frames]
    for idx, (bgr, pose) in enumerate(frames):
        errors = _validate_pose_context(pose, cfg)
        if errors:
            return _reject(errors, frames_input=n_in, evidence={"index": idx})
        if cfg.require_distinct_seqs_if_present and pose.frame_seq is not None:
            seq = int(pose.frame_seq)
            if last_seq is not None and seq <= last_seq:
                reason = "duplicate_frame_seq" if seq == last_seq else "unordered_frame_seq"
                return _reject([reason], frames_input=n_in, evidence={"index": idx})
            last_seq = seq
        if pose.t_exposure_mono is not None:
            if last_time is not None and pose.t_exposure_mono <= last_time:
                return _reject(["unordered_exposure"], frames_input=n_in, evidence={"index": idx})
            if last_time is not None and pose.t_exposure_mono - last_time > cfg.max_frame_gap_s:
                return _reject(["exposure_gap"], frames_input=n_in, evidence={"index": idx})
            last_time = pose.t_exposure_mono
        sig = assess_preclose_signal(bgr, cal=c, config=cfg)
        if not sig.get("ok"):
            r_codes = list(sig.get("rejection_reasons") or ["insufficient_signal"])
            rejected_per_frame.append({"index": idx, "seq": pose.frame_seq, "reasons": r_codes})
            all_reject_codes.extend(r_codes)
            continue
        valid_items.append((bgr, pose, sig))

    # An older clear view cannot establish that the current pickup site is clear.
    if rejected_per_frame and rejected_per_frame[-1]["index"] == n_in - 1:
        return _reject(
            [*rejected_per_frame[-1]["reasons"], "last_frame_unconfirmed"],
            frames_input=n_in, frames_rejected=len(rejected_per_frame),
            evidence={"rejected_frames": rejected_per_frame},
        )
    if len(valid_items) < 2:
        return _reject(
            [*all_reject_codes, "insufficient_valid_frames"],
            frames_input=n_in, frames_rejected=len(rejected_per_frame),
            evidence={"rejected_frames": rejected_per_frame},
        )

    # Include pose samples even when an interior image was torn.
    zs = [float(p.fk_z_mm) for p in poses]
    yaws = [float(p.jaw_yaw_deg) for p in poses]
    z_spread = max(zs) - min(zs)
    yaw_spread = max(yaws) - min(yaws)
    max_joint_drift = 0.0
    pos_list = [p.positions_deg for p in poses if p.positions_deg is not None]
    if len(pos_list) >= 2:
        for j in JOINTS:
            vals = [float(pd[j]) for pd in pos_list]
            max_joint_drift = max(max_joint_drift, max(vals) - min(vals))

    stationarity_ev = {
        "fk_z_spread_mm": round(z_spread, 4),
        "jaw_yaw_spread_deg": round(yaw_spread, 4),
        "max_joint_drift_deg": round(max_joint_drift, 4),
        "pose_context_count_with_joints": len(pos_list),
    }
    if (
        z_spread > cfg.max_fk_z_spread_mm
        or yaw_spread > cfg.max_yaw_spread_deg
        or max_joint_drift > cfg.max_joint_drift_deg
    ):
        return _reject(
            ["pose_not_stationary"],
            frames_input=n_in,
            frames_used=0,
            frames_rejected=n_in,
            fk_z_mm=float(np.median(zs)),
            jaw_yaw_deg=float(np.median(yaws)),
            evidence={"stationarity": stationarity_ev, "rejected_frames": rejected_per_frame},
        )

    # 3. Verify raw scene stillness across consecutive valid frames & measure real temporal noise.
    raw_imgs = [im for im, _, _ in valid_items]
    inter_mads: list[float] = []
    temporal_sigmas: list[float] = []
    for i in range(1, len(raw_imgs)):
        diff = raw_imgs[i].astype(np.float32) - raw_imgs[i - 1].astype(np.float32)
        inter_mads.append(float(np.mean(np.abs(diff))))
        temporal_sigmas.append(float(np.std(diff)) / math.sqrt(2.0))
    max_inter_mad = max(inter_mads) if inter_mads else 0.0
    med_temporal_sigma = float(np.median(temporal_sigmas)) if temporal_sigmas else 0.0
    stationarity_ev["max_interframe_mad"] = round(max_inter_mad, 4)
    stationarity_ev["median_temporal_noise_sigma"] = round(med_temporal_sigma, 4)
    if max_inter_mad > cfg.max_interframe_mad:
        return _reject(
            ["scene_motion_detected"],
            frames_input=n_in,
            frames_used=0,
            frames_rejected=n_in,
            fk_z_mm=float(np.median(zs)),
            jaw_yaw_deg=float(np.median(yaws)),
            evidence={"stationarity": stationarity_ev, "rejected_frames": rejected_per_frame},
        )

    # Full-frame means can hide a moving pawn. Compare smoothed local
    # luminance to the first view so that cumulative drift is visible too.
    def local_view(image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image[_HEAD_ROI_SLICE], cv2.COLOR_BGR2GRAY)
        return cv2.blur(gray.astype(np.float32), (9, 9))

    first = local_view(raw_imgs[0])
    contrast = max(1.0, float(valid_items[0][2]["head_roi_span"]))
    local_change = max(
        float(np.percentile(cv2.absdiff(first, local_view(image)), 99.5)) / contrast
        for image in raw_imgs[1:]
    )
    stationarity_ev["local_change"] = round(local_change, 4)
    if local_change > cfg.max_local_luma_change:
        return _reject(
            ["local_scene_motion"], frames_input=n_in, frames_rejected=n_in,
            evidence={"stationarity": stationarity_ev},
        )

    regimes = [sig["regime"] for _, _, sig in valid_items]
    all_normal = all(r == "normal_light" for r in regimes)
    med_pose = PoseContext(
        fk_z_mm=float(np.median(zs)),
        jaw_yaw_deg=float(np.median(yaws)),
        pitch_tilt_deg=float(np.median([float(p.pitch_tilt_deg) for _, p, _ in valid_items if p.pitch_tilt_deg is not None]))
        if any(p.pitch_tilt_deg is not None for _, p, _ in valid_items)
        else None,
    )

    # 4A. Normal-light multi-frame pass-through: evaluate each frame via existing wrist_observer path.
    if all_normal:
        per_res: list[ShadowPrecloseResult] = []
        for bgr, pose, _ in valid_items:
            r = estimate_preclose_frame(bgr, pose, cal=c, config=cfg, prior=None)
            if r.ok and r.pawn_detected:
                per_res.append(r)
            else:
                rejected_per_frame.append({"seq": pose.frame_seq, "reasons": r.rejection_reasons})
        if not r.ok or not r.pawn_detected:
            return _reject(
                [*r.rejection_reasons, "last_frame_unconfirmed"], frames_input=n_in,
                frames_rejected=len(rejected_per_frame), evidence={"rejected_frames": rejected_per_frame},
            )
        if len(per_res) < 2:
            codes = [rc for rf in rejected_per_frame for rc in rf["reasons"]] or ["insufficient_valid_frames"]
            return _reject(
                codes,
                frames_input=n_in,
                frames_used=len(per_res),
                frames_rejected=n_in - len(per_res),
                fk_z_mm=med_pose.fk_z_mm,
                jaw_yaw_deg=med_pose.jaw_yaw_deg,
                evidence={"stationarity": stationarity_ev, "rejected_frames": rejected_per_frame},
            )
        dfs = [float(r.df_err_mm) for r in per_res if r.df_err_mm is not None]
        drs = [float(r.dr_err_mm) for r in per_res if r.dr_err_mm is not None]
        spread = max(
            math.hypot(dfs[i] - dfs[j], drs[i] - drs[j])
            for i in range(len(dfs))
            for j in range(i + 1, len(dfs))
        )
        if spread > float(c.pre_max_frame_spread_mm):
            return _reject(
                ["frame_spread_exceeded"],
                frames_input=n_in,
                frames_used=len(per_res),
                frames_rejected=n_in - len(per_res),
                fk_z_mm=med_pose.fk_z_mm,
                jaw_yaw_deg=med_pose.jaw_yaw_deg,
                evidence={"frame_spread_mm": round(spread, 4), "stationarity": stationarity_ev},
            )
        avg_df = float(np.median(dfs))
        avg_dr = float(np.median(drs))
        avg_score = float(np.median([r.score for r in per_res]))
        max_gain_sens = max(
            float(r.confidence_evidence.get("geometry", {}).get("max_gain_probe_shift_mm", 0.0))
            for r in per_res
        )
        edge_mads = [
            float(r.confidence_evidence["geometry"]["edge_head"]["mad"])
            for r in per_res
            if isinstance(r.confidence_evidence.get("geometry", {}).get("edge_head"), Mapping)
        ]
        unc, unc_bk = _build_uncertainty(
            c, cfg,
            score=avg_score,
            gain_sens_mm=max_gain_sens,
            frame_spread_mm=spread,
            edge_mad_px=float(np.median(edge_mads)) if edge_mads else None,
            is_shadow=False,
            single_frame=False,
            correlated_consecutive=True,
        )
        prior_errs, prior_info = _check_prior_veto(avg_df, avg_dr, unc, prior)
        if prior_errs:
            return _reject(
                prior_errs,
                frames_input=n_in,
                frames_used=len(per_res),
                frames_rejected=n_in - len(per_res),
                fk_z_mm=med_pose.fk_z_mm,
                jaw_yaw_deg=med_pose.jaw_yaw_deg,
                score=avg_score,
                evidence={"stationarity": stationarity_ev, "prior": prior_info},
            )
        return ShadowPrecloseResult(
            ok=True,
            pawn_detected=True,
            mode="normal_light_passthrough",
            df_err_mm=round(avg_df, 3),
            dr_err_mm=round(avg_dr, 3),
            uncertainty_mm=unc,
            uncertainty_breakdown=unc_bk,
            score=round(avg_score, 3),
            u_head=round(float(np.median([float(r.u_head) for r in per_res if r.u_head is not None])), 2),
            v_head=round(float(np.median([float(r.v_head) for r in per_res if r.v_head is not None])), 2),
            fk_z_mm=round(med_pose.fk_z_mm, 3),
            jaw_yaw_deg=round(med_pose.jaw_yaw_deg, 3),
            frames_input=n_in,
            frames_used=len(per_res),
            frames_rejected=n_in - len(per_res),
            gain_applied=round(float(np.median([r.gain_applied for r in per_res])), 4),
            white_balance_bgr=[1.0, 1.0, 1.0],
            chroma_boost=0.0,
            confidence_evidence={
                "stationarity": stationarity_ev,
                "frame_spread_mm": round(spread, 4),
                "per_frame_df_dr": [[r.df_err_mm, r.dr_err_mm, r.score] for r in per_res],
                "rejected_frames": rejected_per_frame,
                **({"prior": prior_info} if prior_info is not None else {}),
            },
            hardware_authority=False,
        )

    # 4B. Shadow low-light multi-frame temporal median fusion branch.
    if len(valid_items) < cfg.min_shadow_frames:
        codes = all_reject_codes + ["insufficient_valid_frames"]
        return _reject(
            codes,
            frames_input=n_in,
            frames_used=len(valid_items),
            frames_rejected=n_in - len(valid_items),
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            evidence={"stationarity": stationarity_ev, "rejected_frames": rejected_per_frame},
        )

    # Pixel-wise temporal median in raw 1x space BEFORE normalization (preserves edges, drops transient noise).
    fused_raw = np.median(np.stack(raw_imgs, axis=0), axis=0).astype(np.uint8)
    fused_sig = assess_preclose_signal(fused_raw, cal=c, config=cfg)
    if not fused_sig.get("ok"):
        return _reject(
            list(fused_sig.get("rejection_reasons") or ["insufficient_signal"]),
            frames_input=n_in,
            frames_used=0,
            frames_rejected=n_in,
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            evidence={"fused_signal": fused_sig, "stationarity": stationarity_ev},
        )

    # If border-case mixed frames produced fused p90 just above normal cutoff, still validate ALL shadow gates.
    if fused_sig["regime"] != "shadow_lowlight":
        shadow_errs = _shadow_signal_rejections(fused_sig, c, cfg)
        if shadow_errs:
            return _reject(
                shadow_errs,
                frames_input=n_in,
                frames_used=0,
                frames_rejected=n_in,
                fk_z_mm=med_pose.fk_z_mm,
                jaw_yaw_deg=med_pose.jaw_yaw_deg,
                evidence={"fused_signal": fused_sig, "stationarity": stationarity_ev},
            )
        fused_sig = {**fused_sig, "regime": "shadow_lowlight"}

    norm_fused, norm_meta = normalize_shadow_preclose_frame(fused_raw, cal=c, config=cfg, signal=fused_sig)
    if float(norm_meta["norm_head_lap_var"]) < cfg.min_norm_sharpness_lap_var:
        return _reject(
            ["blurred_frame"],
            frames_input=n_in,
            frames_used=0,
            frames_rejected=n_in,
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={"fused_signal": fused_sig, "normalization": norm_meta, "stationarity": stationarity_ev},
        )

    res_fused, geo_errs, geo_ev = _check_geometry_and_probes(
        norm_fused, med_pose, cal=c, cfg=cfg, is_shadow=True, base_gain=float(norm_meta["gain_applied"])
    )
    if geo_errs:
        return _reject(
            geo_errs,
            frames_input=n_in,
            frames_used=len(valid_items),
            frames_rejected=n_in - len(valid_items),
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            score=res_fused.score,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={
                "fused_signal": fused_sig,
                "normalization": norm_meta,
                "geometry": geo_ev,
                "stationarity": stationarity_ev,
            },
        )

    # Cross-check fused estimate against each individual normalized frame (catches transient occlusion/flicker).
    per_frame_est: list[dict[str, Any]] = []
    per_frame_ok: list[tuple[float, float, float]] = []
    for i, (bgr, pose, sig) in enumerate(valid_items):
        if sig["regime"] != "shadow_lowlight":
            s_errs = _shadow_signal_rejections(sig, c, cfg)
            if s_errs:
                per_frame_est.append({"seq": pose.frame_seq, "ok": False, "reason": s_errs[0]})
                continue
            sig_s = {**sig, "regime": "shadow_lowlight"}
        else:
            sig_s = sig
        try:
            nf, meta = normalize_shadow_preclose_frame(bgr, cal=c, config=cfg, signal=sig_s)
            if i == len(valid_items) - 1:
                if float(meta["norm_head_lap_var"]) < cfg.min_norm_sharpness_lap_var:
                    return _reject(
                        ["blurred_frame", "last_frame_unconfirmed"],
                        frames_input=n_in,
                        evidence={"last_frame_normalization": meta, "seq": pose.frame_seq},
                    )
                # Check edges and exposure stability again without the temporal median.
                r_i, errors, details = _check_geometry_and_probes(
                    nf, pose, cal=c, cfg=cfg, is_shadow=True, base_gain=float(meta["gain_applied"])
                )
                if errors:
                    return _reject(
                        [*errors, "last_frame_unconfirmed"], frames_input=n_in,
                        evidence={"last_frame_geometry": details, "seq": pose.frame_seq},
                    )
            else:
                r_i = wo._analyze_preclose_frame_clean(
                    nf, fk_z_mm=float(pose.fk_z_mm), cal=c, jaw_yaw_deg=float(pose.jaw_yaw_deg)
                )
            per_frame_est.append({
                "seq": pose.frame_seq,
                "ok": bool(r_i.ok and r_i.pawn_detected),
                "df_err_mm": r_i.df_err_mm if r_i.ok else None,
                "dr_err_mm": r_i.dr_err_mm if r_i.ok else None,
                "score": r_i.score,
                "reason": r_i.reason,
            })
            if r_i.ok and r_i.pawn_detected:
                per_frame_ok.append((float(r_i.df_err_mm), float(r_i.dr_err_mm), float(r_i.score)))
        except ValueError as exc:
            per_frame_est.append({"seq": pose.frame_seq, "ok": False, "reason": str(exc)})

    if not per_frame_est[-1]["ok"]:
        return _reject(
            ["last_frame_unconfirmed"], frames_input=n_in, evidence={"per_frame": per_frame_est},
        )
    if len(per_frame_ok) < cfg.min_shadow_frames:
        return _reject(
            ["insufficient_valid_frames"],
            frames_input=n_in,
            frames_used=len(per_frame_ok),
            frames_rejected=n_in - len(per_frame_ok),
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            score=res_fused.score,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={"per_frame": per_frame_est, "stationarity": stationarity_ev},
        )

    dfs = [x[0] for x in per_frame_ok]
    drs = [x[1] for x in per_frame_ok]
    spread = max(
        math.hypot(dfs[i] - dfs[j], drs[i] - drs[j])
        for i in range(len(dfs))
        for j in range(i + 1, len(dfs))
    )
    med_df = float(np.median(dfs))
    med_dr = float(np.median(drs))
    fused_vs_med = math.hypot(float(res_fused.df_err_mm) - med_df, float(res_fused.dr_err_mm) - med_dr)

    cross_ev = {
        "per_frame_ok_count": len(per_frame_ok),
        "frame_spread_mm": round(spread, 4),
        "per_frame_median_df_dr_mm": [round(med_df, 3), round(med_dr, 3)],
        "fused_vs_frame_median_mm": round(fused_vs_med, 4),
        "per_frame": per_frame_est,
    }
    if spread > float(c.pre_max_frame_spread_mm):
        return _reject(
            ["frame_spread_exceeded"],
            frames_input=n_in,
            frames_used=len(valid_items),
            frames_rejected=n_in - len(valid_items),
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            score=res_fused.score,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={"cross_frame": cross_ev, "stationarity": stationarity_ev},
        )
    if fused_vs_med > cfg.max_fused_vs_frame_median_mm:
        return _reject(
            ["fused_frame_disagreement"],
            frames_input=n_in,
            frames_used=len(valid_items),
            frames_rejected=n_in - len(valid_items),
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            score=res_fused.score,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={"cross_frame": cross_ev, "stationarity": stationarity_ev},
        )

    edge = (res_fused.diagnostics or {}).get("edge_head")
    unc, unc_bk = _build_uncertainty(
        c, cfg,
        score=float(res_fused.score),
        gain_sens_mm=float(geo_ev.get("max_gain_probe_shift_mm", 0.0)),
        frame_spread_mm=spread,
        edge_mad_px=float(edge["mad"]) if isinstance(edge, Mapping) and edge.get("mad") is not None else None,
        is_shadow=True,
        single_frame=False,
        correlated_consecutive=True,
    )
    prior_errs, prior_info = _check_prior_veto(float(res_fused.df_err_mm), float(res_fused.dr_err_mm), unc, prior)
    if prior_errs:
        return _reject(
            prior_errs,
            frames_input=n_in,
            frames_used=len(valid_items),
            frames_rejected=n_in - len(valid_items),
            fk_z_mm=med_pose.fk_z_mm,
            jaw_yaw_deg=med_pose.jaw_yaw_deg,
            score=res_fused.score,
            gain_applied=float(norm_meta["gain_applied"]),
            wb=norm_meta["white_balance_bgr"],
            chroma_boost=float(norm_meta["chroma_boost"]),
            evidence={
                "fused_signal": fused_sig,
                "normalization": norm_meta,
                "geometry": geo_ev,
                "cross_frame": cross_ev,
                "stationarity": stationarity_ev,
                "prior": prior_info,
            },
        )

    return ShadowPrecloseResult(
        ok=True,
        pawn_detected=True,
        mode="shadow_lowlight_fused",
        df_err_mm=round(float(res_fused.df_err_mm), 3),
        dr_err_mm=round(float(res_fused.dr_err_mm), 3),
        uncertainty_mm=unc,
        uncertainty_breakdown=unc_bk,
        score=round(float(res_fused.score), 3),
        u_head=res_fused.u_head,
        v_head=res_fused.v_head,
        fk_z_mm=round(med_pose.fk_z_mm, 3),
        jaw_yaw_deg=round(med_pose.jaw_yaw_deg, 3),
        frames_input=n_in,
        frames_used=len(valid_items),
        frames_rejected=n_in - len(valid_items),
        gain_applied=float(norm_meta["gain_applied"]),
        white_balance_bgr=list(norm_meta["white_balance_bgr"]),
        chroma_boost=float(norm_meta["chroma_boost"]),
        confidence_evidence={
            "fused_signal": fused_sig,
            "normalization": norm_meta,
            "geometry": geo_ev,
            "cross_frame": cross_ev,
            "stationarity": stationarity_ev,
            "observer_diagnostics": res_fused.diagnostics,
            "rejected_frames": rejected_per_frame,
            **({"prior": prior_info} if prior_info is not None else {}),
        },
        hardware_authority=False,
    )
