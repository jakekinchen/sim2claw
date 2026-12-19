"""Frozen independent placement metrology, repeatability statistics, and separated bias learning.

Strict epistemic invariants:
- ``hardware_authority = False`` across every function in this module.
- Independent board-plane scoring uses ONLY the settled overhead image's own painted
  chessboard X-corner homography (``H_board_to_ov`` / ``H_ov_to_board``), reporting BOTH
  scale-free ``board_df_dr_squares`` AND ruler-scaled ``board_df_dr_mm`` using the
  steel-ruler workstation record (``41.375 x 41.000 mm`` pitch, ``19.5 mm`` pawn base,
  ``~/Developer/Gyroid/configs/physical_workstation_3d_v1.json``). Never uses
  robot FK or camera projection matrix ``P_ov`` inside the board-plane scorer.
- Rejects ill-conditioned homographies, vanishing-line blowups, clipped silhouettes,
  low-point arcs, and poor rim fits explicitly — preserving ALL misses and ambiguous
  cases alongside coverage rates.
- Explicitly distinguishes static camera jitter from trial-to-trial repeatability,
  marks singleton (``n < 2``) scatter as unavailable (``None``), labels the isotropic
  Gaussian chi-square interval as conditional, and supports block-bootstrap intervals
  when session/lighting drift or anisotropy is present.
- ``PlacementBiasEstimator`` strictly separates between-run bias learning from within-move
  visual servoing and refuses updates from ``held_out`` or ambiguous observations.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.stats import chi2, t as student_t

METROLOGY_SCHEMA = "sim2claw.bench_placement_metrology.v2"
BIAS_ESTIMATOR_SCHEMA = "sim2claw.placement_bias_estimator.v1"

# Steel-metric-ruler workstation record (~/Developer/Gyroid/configs/physical_workstation_3d_v1.json,
# capture_date 2026-12-14, uncertainty_mm = 1.0 across 8 squares -> +/- 0.125 mm/square).
RULER_SQUARE_PITCH_FILE_MM = 41.375  # 331.0 / 8 mm
RULER_SQUARE_PITCH_RANK_MM = 41.000  # 328.0 / 8 mm
RULER_PAWN_BASE_RADIUS_MM = 9.75  # 19.5 mm diameter, 35.0 mm height
RULER_RECORD_PROVENANCE = "measured_steel_ruler_gyroid_physical_workstation_3d_v1"

# External drawing-arm reference (Hadrien Cornier SO-101 blog: 0.67 mm pairwise spread,
# 0.72 mm about repeat mean). Reference benchmark ONLY — not a demonstrated chess floor,
# and distinct from absolute accuracy to painted square center.
DRAWING_ARM_REPEAT_REF_MM = 0.67


def scorer_sha256() -> str:
    """Return deterministic SHA-256 digest of this frozen metrology scorer module."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def square_to_grid_fr(square: str) -> tuple[float, float]:
    """Convert chess square ``A1..H8`` to painted-grid coordinates centered at ``C2 = (0, 0)``."""
    sq = str(square).strip().upper()
    if len(sq) != 2 or sq[0] not in "ABCDEFGH" or sq[1] not in "12345678":
        raise ValueError(f"Invalid chess square {square!r}; expected A1..H8.")
    return float(ord(sq[0]) - ord("C")), float(int(sq[1]) - 2)


def _safe_perspective_transform(pts_xy: np.ndarray, H: np.ndarray, *, min_w: float = 0.08) -> tuple[np.ndarray, bool]:
    """Apply 3x3 homography with explicit projective denominator & finiteness checks."""
    arr = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64), False
    if not np.isfinite(H).all() or not np.isfinite(arr).all():
        return np.zeros_like(arr), False
    try:
        cond = float(np.linalg.cond(H))
    except np.linalg.LinAlgError:
        return np.zeros_like(arr), False
    if not math.isfinite(cond) or cond > 1e7:
        return np.zeros_like(arr), False
    hom = np.column_stack([arr, np.ones(arr.shape[0], dtype=np.float64)])
    proj = hom @ H.T
    w = proj[:, 2]
    if not np.isfinite(proj).all() or float(np.min(np.abs(w))) < min_w:
        return np.zeros_like(arr), False
    out = proj[:, :2] / w.reshape(-1, 1)
    if not np.isfinite(out).all() or float(np.max(np.abs(out))) > 1e4:
        return np.zeros_like(arr), False
    return out, True


def summarize_camera_frame_latency(frames_jsonl: Path) -> dict[str, Any]:
    """Summarize ``host_monotonic_s - source_pts_s`` latency proxy from ``frames.jsonl``.

    Distinct from nearest-frame timestamp matching residual; measures callback delivery
    offset relative to AVFoundation source PTS (conditional on comparable monotonic clocks).
    """
    if not frames_jsonl.exists():
        return {"status": "missing", "n": 0}
    diffs_ms: list[float] = []
    for line in frames_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        hs = row.get("host_monotonic_s")
        pts = row.get("source_pts_s")
        if hs is not None and pts is not None:
            d = (float(hs) - float(pts)) * 1000.0
            if math.isfinite(d):
                diffs_ms.append(d)
    if not diffs_ms:
        return {"status": "unavailable", "n": 0}
    arr = np.asarray(diffs_ms, dtype=np.float64)
    p05, p50, p95 = [round(float(x), 2) for x in np.percentile(arr, [5, 50, 95])]
    return {
        "status": "ok",
        "metric": "host_callback_minus_source_pts_ms_proxy",
        "n": int(arr.size),
        "p05_ms": p05,
        "median_ms": p50,
        "p95_ms": p95,
    }


def _segment_piece_crop_ov(
    crop_bgr: np.ndarray,
    *,
    piece_color: str = "dark",
    dark_square_levels: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Segment dark or light standing chess piece silhouette inside a local overhead crop."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    bg_p80 = float(np.percentile(gray, 80))
    bg_p20 = float(np.percentile(gray, 20))
    meta: dict[str, Any] = {"bg_p80": round(bg_p80, 1), "bg_p20": round(bg_p20, 1), "piece_color": piece_color}

    if piece_color == "dark":
        # Adaptive dark-piece gate: stays below dark squares (~85-100 in daylight) and
        # tightens cleanly when local square is dark (bg_p80 < 120) to avoid square merging.
        thr = min(82.0, max(38.0, bg_p80 * 0.48))
        if dark_square_levels is not None:
            core, wood = dark_square_levels
            # The full silhouette crop includes bright adjacent squares. On
            # dark wood that makes the projected shadow part of the base.
            # Keep the darkest quarter of the local core-to-wood contrast.
            thr = min(thr, core + (wood - core) * 0.25)
            meta["square_levels"] = [core, wood]
        mask = (gray < thr).astype(np.uint8) * 255
        meta["gray_thr"] = round(thr, 1)
    else:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.magnitude(gx, gy)
        edge_mask = (gmag > 34.0).astype(np.uint8) * 255
        edge_mask[:8, :] = 0
        edge_mask[-8:, :] = 0
        edge_mask[:, :8] = 0
        edge_mask[:, -8:] = 0
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 15))
        mask = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, k_close)
        dark_mask = (gray < min(80.0, bg_p80 * 0.46)).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(dark_mask, np.ones((5, 5), np.uint8))))
        meta["grad_thr"] = 34.0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask, meta


def measure_settled_piece_ov_independent(
    ov_bgr: np.ndarray,
    square: str,
    *,
    H_board_to_ov: np.ndarray,
    H_ov_to_board: np.ndarray,
    piece_color: str = "dark",
    pitch_file_mm: float = RULER_SQUARE_PITCH_FILE_MM,
    pitch_rank_mm: float = RULER_SQUARE_PITCH_RANK_MM,
    fixed_base_radius_mm: float | None = None,
    expected_base_radius_mm: tuple[float, float] = (6.5, 16.5),
    local_dark_contrast: bool = False,
) -> dict[str, Any]:
    """Independent settled base-contact measurement on the painted board plane.

    Uses ONLY the painted-grid homography (``H_board_to_ov`` / ``H_ov_to_board``) and
    the settled overhead image — ZERO robot FK and ZERO camera projection matrix ``P_ov``.
    Reports BOTH dimensionless ``board_df_dr_squares`` and ruler-scaled ``board_df_dr_mm``
    (with explicit provenance). Rejects ill-conditioned homographies, clipped crops,
    sparse rims, and poorly conditioned circle fits explicitly.
    """
    f_idx, r_idx = square_to_grid_fr(square)
    H_b2o = np.asarray(H_board_to_ov, dtype=np.float64).reshape(3, 3)
    H_o2b = np.asarray(H_ov_to_board, dtype=np.float64).reshape(3, 3)

    sq_pts, ok_sq = _safe_perspective_transform(
        np.array([[f_idx, r_idx], [f_idx + 0.5, r_idx], [f_idx, r_idx + 0.5]], dtype=np.float64),
        H_b2o,
    )
    if not ok_sq:
        return {"schema": METROLOGY_SCHEMA, "status": "ambiguous_homography_conditioning", "square": square.upper()}
    uv_sq, p_df, p_dr = sq_pts[0], sq_pts[1], sq_pts[2]
    u0, v0 = int(round(uv_sq[0])), int(round(uv_sq[1]))

    pad = 64
    x0, y0 = max(0, u0 - pad), max(0, v0 - pad)
    x1, y1 = min(ov_bgr.shape[1], u0 + pad), min(ov_bgr.shape[0], v0 + pad)
    if x1 - x0 < 36 or y1 - y0 < 36:
        return {
            "schema": METROLOGY_SCHEMA,
            "status": "miss_out_of_frame",
            "square": square.upper(),
            "uv_sq": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)],
        }

    crop = ov_bgr[y0:y1, x0:x1]
    levels = None
    if local_dark_contrast and piece_color == "dark":
        # Sample the interior in board space, independently of the arc fit.
        # Retain the full silhouette (including its crown) in the actual crop.
        offsets = np.linspace(-0.42, 0.42, 41)
        grid = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
        uv, valid = _safe_perspective_transform(grid + [f_idx, r_idx], H_b2o)
        if not valid or np.any(uv < 0) or np.any(uv >= np.array(ov_bgr.shape[1::-1]) - 1):
            return {"schema": METROLOGY_SCHEMA, "status": "ambiguous_square", "square": square}
        u, v = np.rint(uv).astype(int).T
        pixels = cv2.cvtColor(ov_bgr[v, u].reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY)
        core, wood = np.percentile(pixels, [10, 80])
        if wood - core >= 40:
            levels = (float(core), float(wood))
    mask, seg_meta = _segment_piece_crop_ov(crop, piece_color=piece_color, dark_square_levels=levels)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 280 or area > 11000:
            continue
        cu = float(centroids[i][0]) + x0
        cv_y = float(centroids[i][1]) + y0
        dist = math.hypot(cu - uv_sq[0], cv_y - uv_sq[1])
        cands.append((dist, i, area, cu, cv_y))

    if not cands:
        return {
            "schema": METROLOGY_SCHEMA,
            "status": "miss",
            "square": square.upper(),
            "uv_sq": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)],
            "seg_meta": seg_meta,
        }

    cands.sort(key=lambda item: item[0])
    dist, best_i, area, cu_all, cv_all = cands[0]
    if dist > 56.0:
        return {
            "schema": METROLOGY_SCHEMA,
            "status": "miss_out_of_square",
            "square": square.upper(),
            "nearest_dist_px": round(dist, 2),
            "uv_sq": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)],
        }
    ambiguous_neighbor = len(cands) > 1 and cands[1][0] < 48.0

    ys, xs = np.where(labels == best_i)
    # Reject silhouettes touching the bottom or side crop edges (likely merged with border/neighbor)
    ch, cw = crop.shape[:2]
    clipped_bottom_or_side = bool(
        int(ys.max()) >= ch - 2 or int(xs.min()) <= 1 or int(xs.max()) >= cw - 2
    )
    if clipped_bottom_or_side:
        return {
            "schema": METROLOGY_SCHEMA,
            "status": "ambiguous_clipped",
            "square": square.upper(),
            "area_px": area,
        }

    xs_f = xs.astype(np.float64) + x0
    ys_f = ys.astype(np.float64) + y0
    v_bot = float(ys_f.max())
    v_top = float(ys_f.min())
    sil_h = max(1.0, v_bot - v_top)

    px_per_mm_file = float(np.linalg.norm(p_df - uv_sq)) / (0.5 * pitch_file_mm)
    px_per_mm_rank = float(np.linalg.norm(p_dr - uv_sq)) / (0.5 * pitch_rank_mm)
    if px_per_mm_file < 0.5 or px_per_mm_rank < 0.5:
        return {"schema": METROLOGY_SCHEMA, "status": "ambiguous_homography_conditioning", "square": square.upper()}
    aspect_v_over_u = px_per_mm_rank / px_per_mm_file

    lower_rows = []
    y_lo_scan = int(round(v_bot)) - int(max(12, sil_h * 0.36))
    for vy in range(y_lo_scan, int(round(v_bot)) + 1):
        row_xs = xs_f[np.abs(ys_f - vy) < 0.5]
        if len(row_xs) >= 8:
            lower_rows.append(
                (float(vy), float(row_xs.min()), float(row_xs.max()), float(row_xs.max() - row_xs.min()))
            )
    if len(lower_rows) < 5:
        return {
            "schema": METROLOGY_SCHEMA,
            "status": "ambiguous_base_rows",
            "square": square.upper(),
            "area_px": area,
            "n_lower_rows": len(lower_rows),
        }

    widest = max(lower_rows, key=lambda r: r[3])
    v_widest, xl_w, xr_w, diam_u_px = widest
    u_base_mid = 0.5 * (xl_w + xr_w)
    ru_px = 0.5 * diam_u_px
    rv_px = ru_px * aspect_v_over_u

    bot_arc = ys_f >= (v_bot - max(4.0, 0.72 * rv_px))
    u_bot_arc = float(np.mean(xs_f[bot_arc]))

    rim_uv: list[list[float]] = []
    for vy, xl, xr, _w_row in lower_rows:
        if vy >= v_widest - 2.0:
            rim_uv.append([xl, vy])
            rim_uv.append([xr, vy])
    for ux in np.unique(xs_f[bot_arc]):
        col_ys = ys_f[(xs_f == ux) & bot_arc]
        if len(col_ys) > 0:
            rim_uv.append([float(ux), float(col_ys.max())])

    if len(rim_uv) < 12:
        return {
            "schema": METROLOGY_SCHEMA,
            "status": "ambiguous_sparse_rim",
            "square": square.upper(),
            "n_rim_points": len(rim_uv),
        }

    rim_fr, ok_rim = _safe_perspective_transform(np.asarray(rim_uv, dtype=np.float64), H_o2b)
    if not ok_rim:
        return {"schema": METROLOGY_SCHEMA, "status": "ambiguous_homography_conditioning", "square": square.upper()}

    rim_mm = np.column_stack(
        [
            (rim_fr[:, 0] - f_idx) * pitch_file_mm,
            (rim_fr[:, 1] - r_idx) * pitch_rank_mm,
        ]
    )

    u_init = 0.5 * (u_base_mid + u_bot_arc)
    v_init = v_bot - rv_px
    fr_init_arr, ok_init = _safe_perspective_transform(np.array([[u_init, v_init]], dtype=np.float64), H_o2b)
    if not ok_init:
        return {"schema": METROLOGY_SCHEMA, "status": "ambiguous_homography_conditioning", "square": square.upper()}
    fr_init = fr_init_arr[0]
    cx_mm = float((fr_init[0] - f_idx) * pitch_file_mm)
    cy_mm = float((fr_init[1] - r_idx) * pitch_rank_mm)
    r_lo, r_hi = expected_base_radius_mm
    r_mm = float(fixed_base_radius_mm) if fixed_base_radius_mm is not None else float(
        np.clip(ru_px / px_per_mm_file, r_lo, r_hi)
    )

    for _ in range(14):
        dx = rim_mm[:, 0] - cx_mm
        dy = rim_mm[:, 1] - cy_mm
        di = np.maximum(np.hypot(dx, dy), 1e-6)
        res = di - r_mm
        if fixed_base_radius_mm is not None:
            J = np.column_stack([-dx / di, -dy / di])
        else:
            J = np.column_stack([-dx / di, -dy / di, -np.ones_like(di)])
        try:
            step = -np.linalg.lstsq(J, res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        cx_mm += float(step[0])
        cy_mm += float(step[1])
        if fixed_base_radius_mm is None:
            r_mm = float(np.clip(r_mm + float(step[2]), r_lo, r_hi))
        if float(np.linalg.norm(step)) < 1e-4:
            break

    rim_fit_rmse_mm = float(np.sqrt(np.mean((np.hypot(rim_mm[:, 0] - cx_mm, rim_mm[:, 1] - cy_mm) - r_mm) ** 2)))
    df_sq = cx_mm / pitch_file_mm
    dr_sq = cy_mm / pitch_rank_mm

    uv_base_arr, ok_back = _safe_perspective_transform(
        np.array([[f_idx + df_sq, r_idx + dr_sq]], dtype=np.float64),
        H_b2o,
    )
    if not ok_back:
        return {"schema": METROLOGY_SCHEMA, "status": "ambiguous_homography_conditioning", "square": square.upper()}
    uv_base = uv_base_arr[0]

    # Strict physical & geometric validity gates (reject impossible fits explicitly!)
    if (
        not math.isfinite(cx_mm)
        or not math.isfinite(cy_mm)
        or rim_fit_rmse_mm > 1.5
        or abs(df_sq) > 0.55
        or abs(dr_sq) > 0.55
        or (fixed_base_radius_mm is None and (r_mm <= r_lo + 0.05 or r_mm >= r_hi - 0.05))
    ):
        status = "ambiguous_base_fit"
    elif ambiguous_neighbor:
        status = "ambiguous_neighbor"
    else:
        status = "ok"

    return {
        "schema": METROLOGY_SCHEMA,
        "status": status,
        "square": square.upper(),
        "piece_color": piece_color,
        "area_px": area,
        "n_rim_points": len(rim_uv),
        "uv_sq": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)],
        "uv_base_fit": [round(float(uv_base[0]), 2), round(float(uv_base[1]), 2)],
        **({"segmentation": seg_meta} if local_dark_contrast else {}),
        "uv_whole_centroid": [round(cu_all, 2), round(cv_all, 2)],
        "board_df_dr_squares": [round(df_sq, 4), round(dr_sq, 4)],
        "radial_squares": round(math.hypot(df_sq, dr_sq), 4),
        "board_df_dr_mm": [round(cx_mm, 3), round(cy_mm, 3)],
        "radial_mm": round(math.hypot(cx_mm, cy_mm), 3),
        "pitch_mm": [pitch_file_mm, pitch_rank_mm],
        "pitch_provenance": RULER_RECORD_PROVENANCE,
        "radius_mode": "fixed" if fixed_base_radius_mm is not None else "free",
        "base_radius_mm": round(r_mm, 2),
        "rim_fit_rmse_mm": round(rim_fit_rmse_mm, 3),
        "px_per_mm_file": round(px_per_mm_file, 3),
        "px_per_mm_rank": round(px_per_mm_rank, 3),
    }


def measure_collateral_neighbor_shifts(
    ov_before_bgr: np.ndarray,
    ov_after_bgr: np.ndarray,
    neighbor_squares: Sequence[tuple[str, str]],
    *,
    H_board_to_ov: np.ndarray,
    H_ov_to_board: np.ndarray,
    pitch_file_mm: float = RULER_SQUARE_PITCH_FILE_MM,
    pitch_rank_mm: float = RULER_SQUARE_PITCH_RANK_MM,
    max_plausible_shift_mm: float = 35.0,
) -> dict[str, dict[str, Any]]:
    """Measure collateral displacement (mm & square fractions) of standing neighbors on ONE shared grid."""
    out: dict[str, dict[str, Any]] = {}
    for sq, color in neighbor_squares:
        m0 = measure_settled_piece_ov_independent(
            ov_before_bgr,
            sq,
            H_board_to_ov=H_board_to_ov,
            H_ov_to_board=H_ov_to_board,
            piece_color=color,
            pitch_file_mm=pitch_file_mm,
            pitch_rank_mm=pitch_rank_mm,
        )
        m1 = measure_settled_piece_ov_independent(
            ov_after_bgr,
            sq,
            H_board_to_ov=H_board_to_ov,
            H_ov_to_board=H_ov_to_board,
            piece_color=color,
            pitch_file_mm=pitch_file_mm,
            pitch_rank_mm=pitch_rank_mm,
        )
        if m0.get("status") == "ok" and m1.get("status") == "ok":
            d_mm = np.asarray(m1["board_df_dr_mm"]) - np.asarray(m0["board_df_dr_mm"])
            d_sq = np.asarray(m1["board_df_dr_squares"]) - np.asarray(m0["board_df_dr_squares"])
            rad = float(np.linalg.norm(d_mm))
            if not math.isfinite(rad) or rad > max_plausible_shift_mm:
                out[sq.upper()] = {
                    "status": "rejected_implausible_shift",
                    "raw_shift_radial_mm": round(rad, 3) if math.isfinite(rad) else None,
                }
            else:
                out[sq.upper()] = {
                    "status": "ok",
                    "shift_df_dr_mm": [round(float(d_mm[0]), 3), round(float(d_mm[1]), 3)],
                    "shift_df_dr_squares": [round(float(d_sq[0]), 4), round(float(d_sq[1]), 4)],
                    "shift_radial_mm": round(rad, 3),
                }
        else:
            out[sq.upper()] = {
                "status": "ambiguous_or_miss",
                "before_status": m0.get("status"),
                "after_status": m1.get("status"),
            }
    return out


def compute_repeatability_and_accuracy_stats(
    xy_errors_mm: Sequence[Sequence[float]],
    *,
    block_ids: Sequence[Any] | None = None,
    n_total_attempts: int | None = None,
    bootstrap_iters: int = 4000,
    seed: int = 0,
    repeat_ref_mm: float = DRAWING_ARM_REPEAT_REF_MM,
) -> dict[str, Any]:
    """Compute repeatability (within-condition variation) vs absolute accuracy with honest uncertainty.

    Peer-review invariants enforced:
    - Singleton (``n < 2``) scatter is ALWAYS ``None`` (``scatter_status = 'unavailable_singleton'``),
      never ``0.0``.
    - Isotropic Gaussian chi-square interval is explicitly labeled ``conditional_isotropic_gaussian_chi2_ci95_mm``
      and warned as invalid under strong anisotropy or session/block drift.
    - When ``block_ids`` has >= 2 distinct blocks, computes block-resampled bootstrap 95% CI
      so session/lighting drift is preserved in the uncertainty bound.
    - Always reports ``coverage_rate = n_usable / n_total_attempts`` when provided.
    """
    pts = np.asarray(xy_errors_mm, dtype=np.float64).reshape(-1, 2) if len(xy_errors_mm) else np.zeros((0, 2))
    n = int(pts.shape[0])
    total = int(n_total_attempts) if n_total_attempts is not None else n
    coverage = round(float(n / total), 4) if total > 0 else 0.0
    if n == 0:
        return {"n_usable": 0, "n_total": total, "coverage_rate": coverage, "status": "no_usable_samples"}

    mean_xy = np.mean(pts, axis=0)
    radii = np.linalg.norm(pts, axis=1)
    abs_rmse = float(np.sqrt(np.mean(radii * radii)))
    abs_median = float(np.median(radii))
    abs_p95 = float(np.percentile(radii, 95))
    bias_mag = float(np.linalg.norm(mean_xy))

    if n < 2:
        return {
            "n_usable": n,
            "n_total": total,
            "coverage_rate": coverage,
            "scatter_status": "unavailable_singleton",
            "signed_bias_xy_mm": [round(float(mean_xy[0]), 3), round(float(mean_xy[1]), 3)],
            "signed_bias_x_ci95_mm": None,
            "signed_bias_y_ci95_mm": None,
            "bias_magnitude_mm": round(bias_mag, 3),
            "abs_radial_rmse_mm": round(abs_rmse, 3),
            "abs_radial_median_mm": round(abs_median, 3),
            "abs_radial_p95_mm": round(abs_p95, 3),
            "within_condition_radial_rms_mm": None,
            "within_condition_radial_sd_mm": None,
            "within_condition_axis_sd_mm": None,
            "anisotropy_ratio": None,
            "conditional_isotropic_gaussian_chi2_ci95_mm": None,
            "bootstrap_radial_rms_ci95_mm": None,
            "block_bootstrap_radial_rms_ci95_mm": None,
            "repeat_reference_mm": repeat_ref_mm,
            "meets_repeat_ref_point_estimate": None,
            "meets_repeat_ref_ci95_upper": None,
        }

    centered = pts - mean_xy.reshape(1, 2)
    sq_dev = np.sum(centered * centered, axis=1)
    within_rms = float(np.sqrt(np.mean(sq_dev)))
    within_sd = float(np.sqrt(np.sum(sq_dev) / float(n - 1)))
    sd_x = float(np.std(pts[:, 0], ddof=1))
    sd_y = float(np.std(pts[:, 1], ddof=1))
    aniso = round(max(sd_x, sd_y) / max(min(sd_x, sd_y), 1e-6), 2) if max(sd_x, sd_y) > 1e-6 else 1.0

    t_crit = float(student_t.ppf(0.975, df=n - 1))
    ci_mean_x = [
        round(float(mean_xy[0] - t_crit * sd_x / math.sqrt(n)), 3),
        round(float(mean_xy[0] + t_crit * sd_x / math.sqrt(n)), 3),
    ]
    ci_mean_y = [
        round(float(mean_xy[1] - t_crit * sd_y / math.sqrt(n)), 3),
        round(float(mean_xy[1] + t_crit * sd_y / math.sqrt(n)), 3),
    ]

    # Conditional isotropic Gaussian chi-square CI (valid ONLY under i.i.d. isotropic zero-drift)
    df_2d = 2 * (n - 1)
    ss_tot = float(np.sum(sq_dev))
    ci_chi2 = [
        round(math.sqrt(2.0 * ss_tot / float(chi2.ppf(0.975, df=df_2d))), 3),
        round(math.sqrt(2.0 * ss_tot / float(chi2.ppf(0.025, df=df_2d))), 3),
    ]

    rng = np.random.default_rng(seed)
    boot_rms = np.empty(bootstrap_iters, dtype=np.float64)
    for b in range(bootstrap_iters):
        idx = rng.integers(0, n, size=n)
        samp = pts[idx]
        c = samp - np.mean(samp, axis=0, keepdims=True)
        boot_rms[b] = math.sqrt(float(np.mean(np.sum(c * c, axis=1))))
    ci_boot = [round(float(np.percentile(boot_rms, 2.5)), 3), round(float(np.percentile(boot_rms, 97.5)), 3)]

    # Optional block-bootstrap CI when trials span multiple sessions/blocks (captures drift!)
    ci_block_boot: list[float] | None = None
    if block_ids is not None and len(block_ids) == n:
        unique_blocks = sorted(set(block_ids))
        if len(unique_blocks) >= 2:
            by_block = [pts[np.array([bid == ub for bid in block_ids])] for ub in unique_blocks]
            b_rms = np.empty(bootstrap_iters, dtype=np.float64)
            nb = len(by_block)
            for b in range(bootstrap_iters):
                b_idx = rng.integers(0, nb, size=nb)
                samp = np.vstack([by_block[k] for k in b_idx])
                c = samp - np.mean(samp, axis=0, keepdims=True)
                b_rms[b] = math.sqrt(float(np.mean(np.sum(c * c, axis=1))))
            ci_block_boot = [round(float(np.percentile(b_rms, 2.5)), 3), round(float(np.percentile(b_rms, 97.5)), 3)]

    upper_bound = ci_block_boot[1] if ci_block_boot is not None else max(ci_boot[1], ci_chi2[1])
    return {
        "n_usable": n,
        "n_total": total,
        "coverage_rate": coverage,
        "scatter_status": "ok",
        "signed_bias_xy_mm": [round(float(mean_xy[0]), 3), round(float(mean_xy[1]), 3)],
        "signed_bias_x_ci95_mm": ci_mean_x,
        "signed_bias_y_ci95_mm": ci_mean_y,
        "bias_magnitude_mm": round(bias_mag, 3),
        "abs_radial_rmse_mm": round(abs_rmse, 3),
        "abs_radial_median_mm": round(abs_median, 3),
        "abs_radial_p95_mm": round(abs_p95, 3),
        "within_condition_radial_rms_mm": round(within_rms, 3),
        "within_condition_radial_sd_mm": round(within_sd, 3),
        "within_condition_axis_sd_mm": [round(sd_x, 3), round(sd_y, 3)],
        "anisotropy_ratio": aniso,
        "conditional_isotropic_gaussian_chi2_ci95_mm": ci_chi2,
        "bootstrap_radial_rms_ci95_mm": ci_boot,
        "block_bootstrap_radial_rms_ci95_mm": ci_block_boot,
        "interval_caveat": (
            "Chi-square CI is conditional on i.i.d. isotropic Gaussian zero-drift error; "
            "use block bootstrap when anisotropy > 1.5 or session drift is present."
        ),
        "repeat_reference_mm": repeat_ref_mm,
        "meets_repeat_ref_point_estimate": bool(within_rms <= repeat_ref_mm),
        "meets_repeat_ref_ci95_upper": bool(upper_bound <= repeat_ref_mm),
    }


def size_repeats_from_pilot_variance(
    pilot_radial_sd_mm: float,
    *,
    target_upper_ci_mm: float = DRAWING_ARM_REPEAT_REF_MM,
    max_rel_half_width: float = 0.25,
    alpha: float = 0.05,
    min_n: int = 6,
    max_n: int = 60,
) -> dict[str, Any]:
    """Size per-cell repeat count N from pilot radial SD (conditional isotropic Gaussian sizing).

    Note: If block/session drift or strong XY anisotropy is observed in the pilot, treat
    these counts as lower bounds and size whole blocks via block bootstrap.
    """
    sd = float(pilot_radial_sd_mm)
    if sd <= 0.0 or not math.isfinite(sd):
        raise ValueError("pilot_radial_sd_mm must be finite and > 0.")

    n_precision = max_n
    for n in range(min_n, max_n + 1):
        df = 2 * (n - 1)
        upper_factor = math.sqrt(df / float(chi2.ppf(alpha / 2.0, df=df)))
        if upper_factor <= 1.0 + max_rel_half_width:
            n_precision = n
            break

    n_prove: int | None = None
    if sd < target_upper_ci_mm:
        for n in range(min_n, max_n + 1):
            df = 2 * (n - 1)
            upper_bound = sd * math.sqrt(df / float(chi2.ppf(alpha / 2.0, df=df)))
            if upper_bound <= target_upper_ci_mm:
                n_prove = n
                break

    return {
        "pilot_radial_sd_mm": round(sd, 3),
        "target_upper_ci_mm": round(float(target_upper_ci_mm), 3),
        "max_rel_half_width": float(max_rel_half_width),
        "n_for_ci_precision": int(n_precision),
        "n_to_prove_below_target": n_prove,
        "feasible_within_max_n": bool(n_prove is not None),
        "sizing_caveat": "Conditional on i.i.d. isotropic Gaussian zero-drift error; lower bound under drift/anisotropy.",
    }


@dataclass
class PlacementBiasEstimator:
    """Bounded, shrinkage-regularized between-run placement bias estimator.

    Strictly separated from within-move visual servoing:
    - Updates ONLY from completed, unambiguously observed ``train`` / ``calibration`` / ``pilot`` outcomes.
    - Hard-refuses any update with ``split == 'held_out'``, ``observation_status != 'ok'``, or ``frozen=True``.
    - Shrinks small-sample estimates toward zero via ``n / (n + prior_strength)`` and
      clamps the emitted feed-forward compensation vector to ``<= max_abs_bias_mm``.
    """

    max_abs_bias_mm: float = 4.0
    prior_strength: float = 2.0
    per_cell_weight: float = 0.65
    frozen: bool = False
    global_observations: list[list[float]] = field(default_factory=list)
    cell_observations: dict[str, list[list[float]]] = field(default_factory=dict)

    def freeze(self) -> None:
        self.frozen = True

    def record_outcome(
        self,
        observed_settled_err_xy_mm: Sequence[float],
        *,
        cell_key: str,
        split: str = "train",
        observation_status: str = "ok",
    ) -> dict[str, Any]:
        """Record one completed settled placement error (world or board XY mm)."""
        if self.frozen:
            raise ValueError("PlacementBiasEstimator is frozen; no updates permitted.")
        if str(split).strip().lower() not in {"train", "calibration", "pilot"}:
            raise ValueError(f"Refusing bias update from non-training split {split!r} (held-out leakage blocked).")
        if str(observation_status).strip().lower() != "ok":
            raise ValueError(f"Refusing bias update from non-ok observation status {observation_status!r}.")
        err = np.asarray(observed_settled_err_xy_mm, dtype=np.float64).reshape(2)
        if not np.isfinite(err).all():
            raise ValueError("Observed settled error must be finite.")
        self.global_observations.append([float(err[0]), float(err[1])])
        self.cell_observations.setdefault(str(cell_key), []).append([float(err[0]), float(err[1])])
        return self.estimate_compensation_mm(cell_key=cell_key)

    def estimate_compensation_mm(self, *, cell_key: str | None = None) -> dict[str, Any]:
        """Return bounded feed-forward target compensation ``-estimated_bias_mm``."""
        k0 = max(1e-6, float(self.prior_strength))
        g_obs = (
            np.asarray(self.global_observations, dtype=np.float64).reshape(-1, 2)
            if self.global_observations
            else np.zeros((0, 2))
        )
        n_g = int(g_obs.shape[0])
        g_bias = (n_g / (n_g + k0)) * np.mean(g_obs, axis=0) if n_g > 0 else np.zeros(2, dtype=np.float64)

        c_list = self.cell_observations.get(str(cell_key), []) if cell_key is not None else []
        n_c = len(c_list)
        if n_c > 0:
            c_arr = np.asarray(c_list, dtype=np.float64).reshape(-1, 2)
            c_resid = np.mean(c_arr, axis=0) - g_bias
            c_shrink = (n_c / (n_c + k0)) * float(self.per_cell_weight)
            est_bias = g_bias + c_shrink * c_resid
        else:
            est_bias = g_bias.copy()

        comp = -est_bias
        norm = float(np.linalg.norm(comp))
        clamped = False
        if norm > self.max_abs_bias_mm:
            comp = comp * (self.max_abs_bias_mm / norm)
            clamped = True

        return {
            "schema": BIAS_ESTIMATOR_SCHEMA,
            "frozen": bool(self.frozen),
            "cell_key": cell_key,
            "n_global": n_g,
            "n_cell": n_c,
            "estimated_bias_xy_mm": [round(float(est_bias[0]), 3), round(float(est_bias[1]), 3)],
            "compensation_xy_mm": [round(float(comp[0]), 3), round(float(comp[1]), 3)],
            "clamped": clamped,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": BIAS_ESTIMATOR_SCHEMA,
            "max_abs_bias_mm": self.max_abs_bias_mm,
            "prior_strength": self.prior_strength,
            "per_cell_weight": self.per_cell_weight,
            "frozen": self.frozen,
            "global_observations": self.global_observations,
            "cell_observations": self.cell_observations,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlacementBiasEstimator":
        return cls(
            max_abs_bias_mm=float(data.get("max_abs_bias_mm", 4.0)),
            prior_strength=float(data.get("prior_strength", 2.0)),
            per_cell_weight=float(data.get("per_cell_weight", 0.65)),
            frozen=bool(data.get("frozen", False)),
            global_observations=[list(map(float, p)) for p in data.get("global_observations", [])],
            cell_observations={
                str(k): [list(map(float, p)) for p in v]
                for k, v in dict(data.get("cell_observations", {})).items()
            },
        )
