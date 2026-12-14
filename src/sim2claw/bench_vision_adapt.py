"""Deterministic adaptive vision, illumination normalization, and drift watchdog.

Makes the calibrated SO-101 bench perception resilient to room lighting changes
(brightness, color temperature, shadows), detects camera or chessboard shifts
before energizing servos, maps arbitrary chess squares ``A1``-``H8`` to metric
3D targets, and adapts asymmetric-jaw straddle clearance to measured piece width.

All functions in this module are pure perception/geometry (`physical_authority: False`)
and never open serial ports or issue motor commands.
"""

from __future__ import annotations

import base64
import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .bench_closed_loop import BenchCameraCalibration, detect_pink_jaw_centroid

VISION_ADAPT_SCHEMA = "sim2claw.bench_vision_adapt.v1"
FINGERPRINT_SCHEMA = "sim2claw.bench_scene_fingerprint.v1"
BOARD_GRID_SCHEMA = "sim2claw.bench_board_grid.v1"

# Canonical physical chessboard basis measured from Run 2 / Run 4 / Run 5b
# (C2, D2, C1, D1 stereo-triangulated centers; orthogonal ~39.7 mm squares).
_BOARD_C2_XY_M = np.array([-0.04166, 0.65816], dtype=np.float64)
_BOARD_FILE_STEP_XY_M = np.array([0.03752, -0.01308], dtype=np.float64)  # C -> D (+file)
_BOARD_RANK_STEP_XY_M = np.array([-0.01308, -0.03751], dtype=np.float64)  # 1 -> 2 (+rank)

# Reference neutral photometry (Run 2 calibrated neutral bench lighting)
_REF_LIGHT_SQ_BGR = np.array([175.0, 188.0, 206.0], dtype=np.float64)
_REF_DARK_SQ_BGR = np.array([93.0, 101.0, 133.0], dtype=np.float64)
_REF_WALL_833_BGR = np.array([180.0, 180.0, 179.0], dtype=np.float64)
_REF_MID_833_BGR = np.array([58.0, 54.0, 75.0], dtype=np.float64)


# --- 1. Chessboard A1..H8 Metric Grid & Adaptive Grasp Width -----------------


def square_to_xyz_m(
    square: str,
    *,
    board_top_z_m: float | None = None,
    height_above_board_m: float = 0.008,
    cal: BenchCameraCalibration | None = None,
    board_grid: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Convert chess square name (e.g. ``'C2'``, ``'e4'``) to calibrated 3D workcell coords.

    When ``board_grid`` (or ``cal.board_grid``) carries a fitted painted-corner homography
    ``H_board_to_ov`` and ``cal`` has ``logitech_overhead``, projects the exact painted
    square center onto ``Z = board_top_z_m`` and lifts vertically by ``height_above_board_m``.
    Falls back cleanly to the canonical linear basis when no painted grid is available.
    """
    sq = str(square).strip().upper()
    if len(sq) != 2 or sq[0] not in "ABCDEFGH" or sq[1] not in "12345678":
        raise ValueError(f"Invalid chess square {square!r}; expected A1..H8.")
    d_file = ord(sq[0]) - ord("C")
    d_rank = int(sq[1]) - 2
    z_board = (
        float(board_top_z_m)
        if board_top_z_m is not None
        else (float(cal.board_top_z_m) if cal is not None else 0.82295)
    )
    grid = board_grid if board_grid is not None else (getattr(cal, "board_grid", None) if cal is not None else None)
    if (
        isinstance(grid, Mapping)
        and "H_board_to_ov" in grid
        and cal is not None
        and "logitech_overhead" in cal.projections
    ):
        H_b2ov = np.asarray(grid["H_board_to_ov"], dtype=np.float64).reshape(3, 3)
        pt = np.array([[[float(d_file), float(d_rank)]]], dtype=np.float64)
        uv_ov = cv2.perspectiveTransform(pt, H_b2ov)[0, 0]
        # Intersect painted square pixel center with flat board plane Z = z_board,
        # then rise straight up by height_above_board_m so XY is dead-center on the board.
        from .bench_closed_loop import intersect_ray_with_z_plane

        board_xyz = intersect_ray_with_z_plane(cal.projections["logitech_overhead"], uv_ov, z_board)
        return np.array(
            [float(board_xyz[0]), float(board_xyz[1]), float(z_board + height_above_board_m)],
            dtype=np.float64,
        )
    xy = _BOARD_C2_XY_M + d_file * _BOARD_FILE_STEP_XY_M + d_rank * _BOARD_RANK_STEP_XY_M
    return np.array([float(xy[0]), float(xy[1]), float(z_board + height_above_board_m)], dtype=np.float64)


def xyz_to_square(
    xyz_m: Sequence[float],
    *,
    cal: BenchCameraCalibration | None = None,
    board_grid: Mapping[str, Any] | None = None,
) -> tuple[str | None, float]:
    """Map workcell 3D coordinates to the nearest chess square ``A1..H8`` and offset in mm."""
    xy = np.asarray(xyz_m, dtype=np.float64)[:2]
    grid = board_grid if board_grid is not None else (getattr(cal, "board_grid", None) if cal is not None else None)
    if (
        isinstance(grid, Mapping)
        and "H_ov_to_board" in grid
        and cal is not None
        and "logitech_overhead" in cal.projections
    ):
        H_ov2b = np.asarray(grid["H_ov_to_board"], dtype=np.float64).reshape(3, 3)
        uv_ov = cal.project("logitech_overhead", [float(xy[0]), float(xy[1]), float(cal.board_top_z_m)])
        fr = cv2.perspectiveTransform(np.array([[[float(uv_ov[0]), float(uv_ov[1])]]], dtype=np.float64), H_ov2b)[0, 0]
        f_idx = int(round(float(fr[0]))) + 2
        r_idx = int(round(float(fr[1]))) + 2
    else:
        basis = np.column_stack([_BOARD_FILE_STEP_XY_M, _BOARD_RANK_STEP_XY_M])
        coords = np.linalg.solve(basis, xy - _BOARD_C2_XY_M)
        f_idx = int(round(float(coords[0]))) + 2  # C = index 2
        r_idx = int(round(float(coords[1]))) + 2  # rank 2
    if not (0 <= f_idx <= 7 and 1 <= r_idx <= 8):
        return None, 999.0
    sq = f"{'ABCDEFGH'[f_idx]}{r_idx}"
    center = square_to_xyz_m(sq, cal=cal, board_grid=grid)[:2]
    offset_mm = float(np.linalg.norm(xy - center) * 1000.0)
    return sq, round(offset_mm, 2)


def fit_chessboard_grid_from_overhead(
    ov_bgr: np.ndarray,
    cal: BenchCameraCalibration,
    *,
    min_inliers: int = 12,
    max_reproj_rmse_px: float = 2.5,
) -> dict[str, Any] | None:
    """Fit exact painted chessboard square homography ``(d_file, d_rank) -> (u_ov, v_ov)``.

    Orthorectifies ``logitech_overhead`` onto the calibrated ``Z = cal.board_top_z_m``
    plane, detects unobstructed painted interior X-corners with an illumination-invariant
    signed 4-quadrant matched filter, verifies alternating checkerboard parity, and fits
    a RANSAC projective homography anchored to ``C2 = (0, 0)``.
    """
    if cal is None or "logitech_overhead" not in cal.projections:
        return None
    ov_norm, photo = normalize_illumination(ov_bgr, "logitech_overhead", cal)
    if photo["synthetic_flat"]:
        return None

    u_hat = _BOARD_FILE_STEP_XY_M / max(float(np.linalg.norm(_BOARD_FILE_STEP_XY_M)), 1e-9)
    v_hat = _BOARD_RANK_STEP_XY_M / max(float(np.linalg.norm(_BOARD_RANK_STEP_XY_M)), 1e-9)
    ppm = 2.0
    f_min, f_max = -140.0, 260.0
    r_min, r_max = -75.0, 340.0
    w_rect = int(round((f_max - f_min) * ppm))
    h_rect = int(round((r_max - r_min) * ppm))

    def _rect_to_world_xy(px_x: float, px_y: float) -> np.ndarray:
        return (
            _BOARD_C2_XY_M
            + ((f_min + px_x / ppm) / 1000.0) * u_hat
            + ((r_min + px_y / ppm) / 1000.0) * v_hat
        )

    src_rect = np.array([[0, 0], [w_rect, 0], [w_rect, h_rect], [0, h_rect]], dtype=np.float32)
    dst_ov = np.array(
        [
            cal.project("logitech_overhead", [*_rect_to_world_xy(float(x), float(y)), cal.board_top_z_m])
            for x, y in src_rect
        ],
        dtype=np.float32,
    )
    M_ov_to_rect = cv2.getPerspectiveTransform(dst_ov, src_rect)
    try:
        M_rect_to_ov = np.linalg.inv(M_ov_to_rect)
    except np.linalg.LinAlgError:
        return None

    rect_bgr = cv2.warpPerspective(ov_norm, M_ov_to_rect, (w_rect, h_rect), flags=cv2.INTER_LINEAR)
    rect_gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    k_half = 20
    yy, xx = np.mgrid[-k_half:k_half + 1, -k_half:k_half + 1]
    w_ring = np.exp(-0.5 * (xx ** 2 + yy ** 2) / (12.0 ** 2)) * (
        (np.abs(xx) >= 2) & (np.abs(yy) >= 2)
    ).astype(np.float32)
    kernel = np.sign(xx * yy).astype(np.float32) * w_ring
    kernel /= max(float(np.sum(np.abs(kernel))), 1e-9)

    resp = cv2.filter2D(rect_gray, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
    abs_resp = np.abs(resp)
    dil = cv2.dilate(abs_resp, np.ones((35, 35), np.uint8))
    peaks_mask = (abs_resp == dil) & (abs_resp > 18.0)
    margin = k_half + 5
    peaks_mask[:margin, :] = False
    peaks_mask[-margin:, :] = False
    peaks_mask[:, :margin] = False
    peaks_mask[:, -margin:] = False
    pys, pxs = np.where(peaks_mask)
    if len(pxs) < min_inliers:
        return None

    pts_rect_list: list[list[float]] = []
    pts_fr_list: list[list[float]] = []
    signs_list: list[int] = []
    scores_list: list[float] = []
    for px, py in zip(pxs, pys):
        sx, sy = float(px), float(py)
        dx_d = float(abs_resp[py, px - 1] - 2.0 * abs_resp[py, px] + abs_resp[py, px + 1])
        if abs(dx_d) > 1e-6:
            sx += float(np.clip(0.5 * (abs_resp[py, px - 1] - abs_resp[py, px + 1]) / dx_d, -0.5, 0.5))
        dy_d = float(abs_resp[py - 1, px] - 2.0 * abs_resp[py, px] + abs_resp[py + 1, px])
        if abs(dy_d) > 1e-6:
            sy += float(np.clip(0.5 * (abs_resp[py - 1, px] - abs_resp[py + 1, px]) / dy_d, -0.5, 0.5))
        pts_rect_list.append([sx, sy])
        pts_fr_list.append([f_min + sx / ppm, r_min + sy / ppm])
        signs_list.append(1 if float(resp[py, px]) > 0.0 else -1)
        scores_list.append(float(abs_resp[py, px]))

    pts_rect = np.asarray(pts_rect_list, dtype=np.float64)
    pts_fr = np.asarray(pts_fr_list, dtype=np.float64)
    signs_arr = np.asarray(signs_list, dtype=int)
    scores_arr = np.asarray(scores_list, dtype=np.float64)

    # Estimate lattice steps robustly from opposite-sign adjacent corner pairs (34..56 mm)
    df_list: list[np.ndarray] = []
    dr_list: list[np.ndarray] = []
    for k in range(len(pts_fr)):
        diffs = pts_fr - pts_fr[k]
        m_f = (diffs[:, 0] >= 34.0) & (diffs[:, 0] <= 56.0) & (np.abs(diffs[:, 1]) <= 9.0) & (signs_arr == -signs_arr[k])
        for d in diffs[m_f]:
            df_list.append(d)
        m_r = (diffs[:, 1] >= 34.0) & (diffs[:, 1] <= 56.0) & (np.abs(diffs[:, 0]) <= 9.0) & (signs_arr == -signs_arr[k])
        for d in diffs[m_r]:
            dr_list.append(d)
    if len(df_list) < 4 or len(dr_list) < 4:
        return None
    f_step_init = np.median(np.asarray(df_list, dtype=np.float64), axis=0)
    r_step_init = np.median(np.asarray(dr_list, dtype=np.float64), axis=0)

    # Consensus phase relative to C2=(0,0) center; painted corners sit at half-integers (i+0.5, j+0.5)
    B0 = np.column_stack([f_step_init, r_step_init])
    try:
        uv_lat = np.linalg.solve(B0, pts_fr.T).T
    except np.linalg.LinAlgError:
        return None
    ang_f = 2.0 * math.pi * (uv_lat[:, 0] - 0.5)
    ang_r = 2.0 * math.pi * (uv_lat[:, 1] - 0.5)
    off_f = float(np.angle(np.sum(scores_arr * np.exp(1j * ang_f))) / (2.0 * math.pi))
    off_r = float(np.angle(np.sum(scores_arr * np.exp(1j * ang_r))) / (2.0 * math.pi))

    ij = np.round(uv_lat - np.array([0.5 + off_f, 0.5 + off_r])).astype(int)
    pred0 = (ij[:, 0:1] + 0.5 + off_f) * f_step_init + (ij[:, 1:2] + 0.5 + off_r) * r_step_init
    err0 = np.linalg.norm(pts_fr - pred0, axis=1)
    par = np.where((ij[:, 0] + ij[:, 1]) % 2 == 0, 1, -1)
    good0 = err0 < 4.5
    if int(np.count_nonzero(good0)) < min_inliers:
        return None
    dom_sign = 1 if float(np.sum(scores_arr[good0] * (signs_arr[good0] * par[good0]))) >= 0.0 else -1
    inliers = (err0 < 4.5) & ((signs_arr * par) == dom_sign)
    if int(np.count_nonzero(inliers)) < min_inliers:
        return None

    pts_rect_h = np.hstack([pts_rect[inliers], np.ones((int(np.count_nonzero(inliers)), 1), dtype=np.float64)])
    ov_h = (M_rect_to_ov @ pts_rect_h.T).T
    pts_ov = ov_h[:, :2] / ov_h[:, 2:3]
    board_df_dr = np.column_stack([ij[inliers, 0] + 0.5, ij[inliers, 1] + 0.5]).astype(np.float64)

    H_b2ov, hmask = cv2.findHomography(board_df_dr, pts_ov, cv2.RANSAC, ransacReprojThreshold=2.5)
    if H_b2ov is None or hmask is None:
        return None
    h_in = hmask.ravel().astype(bool)
    n_in = int(np.count_nonzero(h_in))
    if n_in < min_inliers:
        return None
    H_b2ov, _ = cv2.findHomography(board_df_dr[h_in], pts_ov[h_in], 0)
    if H_b2ov is None:
        return None
    try:
        H_ov2b = np.linalg.inv(H_b2ov)
    except np.linalg.LinAlgError:
        return None

    pred_ov = cv2.perspectiveTransform(board_df_dr[h_in].reshape(-1, 1, 2), H_b2ov).reshape(-1, 2)
    reproj_px = np.linalg.norm(pred_ov - pts_ov[h_in], axis=1)
    rmse_px = float(np.sqrt(np.mean(reproj_px ** 2)))
    max_px = float(np.max(reproj_px))
    if rmse_px > max_reproj_rmse_px:
        return None

    grid: dict[str, Any] = {
        "schema": BOARD_GRID_SCHEMA,
        "anchor_square": "C2",
        "H_board_to_ov": H_b2ov.tolist(),
        "H_ov_to_board": H_ov2b.tolist(),
        "inlier_corners": n_in,
        "total_corners": int(len(pts_ov)),
        "reproj_rmse_px": round(rmse_px, 3),
        "reproj_max_px": round(max_px, 3),
    }
    c2_xyz = square_to_xyz_m("C2", cal=cal, board_grid=grid, height_above_board_m=0.0)
    c1_xyz = square_to_xyz_m("C1", cal=cal, board_grid=grid, height_above_board_m=0.0)
    d2_xyz = square_to_xyz_m("D2", cal=cal, board_grid=grid, height_above_board_m=0.0)
    if float(np.linalg.norm(c2_xyz[:2] - _BOARD_C2_XY_M) * 1000.0) > 25.0:
        return None
    grid["c2_xy_m"] = [round(float(c2_xyz[0]), 5), round(float(c2_xyz[1]), 5)]
    grid["c1_xy_m"] = [round(float(c1_xyz[0]), 5), round(float(c1_xyz[1]), 5)]
    grid["d2_xy_m"] = [round(float(d2_xyz[0]), 5), round(float(d2_xyz[1]), 5)]
    return grid


def compute_adaptive_pinch_ref_pct(piece_width_mm: float, *, rubber_pad_mm: float = 4.0) -> float:
    """Choose asymmetric-jaw ``pinch_ref_grip_pct`` so the fixed jaw clears the piece cleanly.

    Derived from SO-101 jaw kinematics:
    - ``pinch_ref = 6%`` -> centerline aperture ``11.7 mm`` (fixed jaw only 5.8 mm from center)
    - ``pinch_ref = 18%`` -> centerline aperture ``29.8 mm`` (fixed jaw 14.9 mm from center)
    - Slope is ``~1.51 mm`` aperture per ``1%`` gripper command.
    Target centerline aperture = ``piece_width_mm + 2 * rubber_pad_mm + 2.5 mm`` clearance.
    """
    w = float(np.clip(piece_width_mm, 8.0, 32.0))
    desired_ap_mm = w + 2.0 * float(rubber_pad_mm) + 2.5
    ref_pct = 6.0 + (desired_ap_mm - 11.7) / 1.51
    return round(float(np.clip(ref_pct, 12.0, 23.0)), 1)


def compute_adaptive_piece_grasp_params(
    piece_width_mm: float,
    piece_height_mm: float,
    *,
    rubber_pad_mm: float = 4.0,
) -> dict[str, float]:
    """Compute height- and width-adaptive grasp clearance, aperture, and waist height.

    Preserves exact proven pawn parameters (``~18-20 mm`` wide, ``~34 mm`` tall ->
    ``grasp_h = 8 mm``, ``open_grip = 26%``, ``pre_grasp = 44 mm``, ``lift = 86 mm``)
    while automatically scaling crown clearance, waist height, and jaw opening for
    taller/wider chess pieces (rook, knight, bishop, queen, king up to ~75 mm tall).
    """
    w_mm = float(np.clip(piece_width_mm, 8.0, 34.0))
    h_mm = float(np.clip(piece_height_mm, 24.0, 82.0))
    pinch_ref_pct = compute_adaptive_pinch_ref_pct(w_mm, rubber_pad_mm=rubber_pad_mm)

    # Open jaw aperture: piece width + pads + >= 14 mm sweep clearance (26% floor for pawns)
    desired_open_ap_mm = w_mm + 2.0 * float(rubber_pad_mm) + 14.0
    open_grip_pct = round(float(np.clip(6.0 + (desired_open_ap_mm - 11.7) / 1.51, 26.0, 42.0)), 1)

    # Grasp height above board: 8 mm for pawns (<= 40 mm), scaling smoothly up to waist (~30% H)
    if h_mm <= 40.0:
        grasp_h_m = 0.008
    else:
        grasp_h_m = round(float(np.clip(0.008 + 0.38 * (h_mm - 40.0) / 1000.0, 0.008, 0.022)), 4)

    # Pre-grasp clearance above grasp_z: guarantee >= 18 mm clear above the piece's crown!
    min_pre_grasp_m = (h_mm / 1000.0) + 0.018 - grasp_h_m
    pre_grasp_clearance_m = round(float(np.clip(max(0.044, min_pre_grasp_m), 0.044, 0.088)), 4)

    # Lift clearance above grasp_z: clear neighboring standing pieces safely within SyncRoute
    lift_clearance_m = round(float(np.clip(max(0.086, (h_mm / 1000.0) + 0.045), 0.086, 0.115)), 4)

    return {
        "recommended_pinch_ref_pct": pinch_ref_pct,
        "recommended_open_grip_pct": open_grip_pct,
        "recommended_grasp_height_m": grasp_h_m,
        "recommended_pre_grasp_clearance_m": pre_grasp_clearance_m,
        "recommended_lift_clearance_m": lift_clearance_m,
    }


# --- 2. Illumination Normalization (Per-Frame White-Balance & Contrast) ------


def estimate_board_photometry(
    img_bgr: np.ndarray,
    cam: str,
    cal: BenchCameraCalibration | None = None,
) -> dict[str, Any]:
    """Measure scene white-balance, ambient exposure, and dark-square contrast baseline."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if cam == "logitech_overhead":
        mask = np.zeros((h, w), dtype=np.uint8)
        if cal is not None and cam in cal.projections:
            corners_3d = np.array(
                [
                    [-0.085, 0.745, cal.board_top_z_m],
                    [0.085, 0.745, cal.board_top_z_m],
                    [0.085, 0.560, cal.board_top_z_m],
                    [-0.085, 0.560, cal.board_top_z_m],
                ],
                dtype=np.float64,
            )
            poly = np.round(cal.project(cam, corners_3d)).astype(np.int32)
            cv2.fillConvexPoly(mask, poly, 255)
        if int(np.count_nonzero(mask)) < 500:
            mask[int(h * 0.18):int(h * 0.52), int(w * 0.30):int(w * 0.62)] = 255

        vals = gray[mask > 0]
        std_val = float(np.std(vals))
        p10, p20, p38, p50, p75, p92 = [float(x) for x in np.percentile(vals, [10, 20, 38, 50, 75, 92])]
        light_sel = (mask > 0) & (gray >= p75) & (gray <= p92)
        dark_sel = (mask > 0) & (gray >= p20) & (gray <= p38)
        light_bgr = (
            np.median(img_bgr[light_sel], axis=0).astype(np.float64)
            if int(np.count_nonzero(light_sel)) >= 50
            else _REF_LIGHT_SQ_BGR.copy()
        )
        dark_bgr = (
            np.median(img_bgr[dark_sel], axis=0).astype(np.float64)
            if int(np.count_nonzero(dark_sel)) >= 50
            else np.array([93.0, 101.0, 133.0], dtype=np.float64)
        )
        synthetic_flat = std_val < 12.0 or (p92 - p20) < 18.0
        if synthetic_flat:
            gains = np.ones(3, dtype=np.float64)
            exposure_ratio = 1.0
            ref_for_wb = _REF_LIGHT_SQ_BGR
            meas_for_wb = light_bgr
        elif float(np.max(light_bgr)) >= 242.0 and float(np.max(dark_bgr)) < 242.0:
            # Light squares clipped near 255 under bright/warm lighting: use unclipped dark squares!
            gains = np.clip(_REF_DARK_SQ_BGR / np.maximum(dark_bgr, 12.0), 0.35, 3.2)
            exposure_ratio = float(np.mean(dark_bgr) / np.mean(_REF_DARK_SQ_BGR))
            ref_for_wb = _REF_DARK_SQ_BGR
            meas_for_wb = dark_bgr
        else:
            gains = np.clip(_REF_LIGHT_SQ_BGR / np.maximum(light_bgr, 12.0), 0.35, 5.2)
            exposure_ratio = float(np.mean(light_bgr) / np.mean(_REF_LIGHT_SQ_BGR))
            ref_for_wb = _REF_LIGHT_SQ_BGR
            meas_for_wb = light_bgr
        dark_sq_gray = float(0.114 * dark_bgr[0] + 0.587 * dark_bgr[1] + 0.299 * dark_bgr[2])
        light_sq_gray = float(0.114 * light_bgr[0] + 0.587 * light_bgr[1] + 0.299 * light_bgr[2])
    else:
        # Side-833: prefer the arm-free upper-right neutral gray backsplash wall
        # (y=25%..45%, x=72%..92%, outside the entire robot sweep envelope) for
        # white-balance & exposure whenever unclipped (< 242) so moving arm poses
        # never perturb background-subtraction gains and neutral white surfaces stay
        # color-neutral even under dim red lighting. Fall back to the unclipped front
        # wood rail only when extreme bright light clips the backsplash near 255!
        wall_roi = img_bgr[int(h * 0.25):int(h * 0.45), int(w * 0.72):int(w * 0.92)]
        g_wall = gray[int(h * 0.25):int(h * 0.45), int(w * 0.72):int(w * 0.92)]
        wp25, wall_p50, wp75 = [float(x) for x in np.percentile(g_wall, [25, 50, 75])]
        wall_sel = (g_wall >= wp25) & (g_wall <= wp75) & (np.max(wall_roi, axis=2) < 242)
        wall_bgr = (
            np.median(wall_roi[wall_sel], axis=0).astype(np.float64)
            if int(np.count_nonzero(wall_sel)) >= 80
            else None
        )

        rail_roi = img_bgr[int(h * 0.67):int(h * 0.74), int(w * 0.48):int(w * 0.88)]
        g_rail = gray[int(h * 0.67):int(h * 0.74), int(w * 0.48):int(w * 0.88)]
        std_val = float(np.std(g_rail))
        rp25, rp50, rp75 = [float(x) for x in np.percentile(g_rail, [25, 50, 75])]
        rail_sel = (g_rail >= rp25) & (g_rail <= rp75) & (np.max(rail_roi, axis=2) < 245)

        synthetic_flat = std_val < 2.5 and (rp75 - rp25) < 4.0 and float(rp50) < 45.0
        if synthetic_flat:
            gains = np.ones(3, dtype=np.float64)
            exposure_ratio = 1.0
            ref_for_wb = _REF_WALL_833_BGR
            meas_for_wb = _REF_WALL_833_BGR.copy()
        elif wall_bgr is not None and wp75 < 238.0 and float(np.max(wall_bgr)) < 235.0 and float(np.min(wall_bgr)) >= 20.0:
            gains = np.clip(_REF_WALL_833_BGR / np.maximum(wall_bgr, 12.0), 0.35, 5.2)
            exposure_ratio = float(np.mean(wall_bgr) / np.mean(_REF_WALL_833_BGR))
            ref_for_wb = _REF_WALL_833_BGR
            meas_for_wb = wall_bgr
        elif int(np.count_nonzero(rail_sel)) >= 80:
            mid_bgr = np.median(rail_roi[rail_sel], axis=0).astype(np.float64)
            gains = np.clip(_REF_MID_833_BGR / np.maximum(mid_bgr, 12.0), 0.35, 5.2)
            exposure_ratio = float(np.mean(mid_bgr) / np.mean(_REF_MID_833_BGR))
            ref_for_wb = _REF_MID_833_BGR
            meas_for_wb = mid_bgr
        else:
            gains = np.ones(3, dtype=np.float64)
            exposure_ratio = 1.0
            ref_for_wb = _REF_WALL_833_BGR
            meas_for_wb = _REF_WALL_833_BGR.copy()
        light_bgr = meas_for_wb
        dark_sq_gray = float(wall_p50 * 0.65)
        light_sq_gray = float(wall_p50)

    # Color-temperature shift metric (R/B ratio change relative to calibrated neutral)
    rb_live = float(meas_for_wb[2]) / max(float(meas_for_wb[0]), 1.0)
    rb_ref = float(ref_for_wb[2]) / max(float(ref_for_wb[0]), 1.0)
    wb_ratio_shift = rb_live / max(rb_ref, 1e-6)

    return {
        "cam": cam,
        "synthetic_flat": bool(synthetic_flat),
        "light_ref_bgr": [round(float(x), 1) for x in light_bgr],
        "light_sq_gray": round(light_sq_gray, 1),
        "dark_sq_gray": round(dark_sq_gray, 1),
        "wb_gains_bgr": [round(float(x), 4) for x in gains],
        "exposure_ratio": round(exposure_ratio, 3),
        "wb_rb_ratio_vs_ref": round(wb_ratio_shift, 3),
    }


def normalize_illumination(
    img_bgr: np.ndarray,
    cam: str,
    cal: BenchCameraCalibration | None = None,
    *,
    photometry: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply per-frame white-balance and exposure gain derived from bench reference surfaces."""
    photo = dict(photometry) if photometry is not None else estimate_board_photometry(img_bgr, cam, cal)
    if photo["synthetic_flat"]:
        return img_bgr.copy(), photo
    gains = np.asarray(photo["wb_gains_bgr"], dtype=np.float32).reshape(1, 1, 3)
    norm = np.clip(img_bgr.astype(np.float32) * gains, 0.0, 255.0).astype(np.uint8)
    return norm, photo


# --- 3. Illumination-Invariant Pink Jaw-Tip Detector -------------------------


def detect_pink_jaw_adaptive(
    img_bgr: np.ndarray,
    cam: str,
    cal: BenchCameraCalibration | None = None,
    *,
    roi_center: tuple[float, float] | None = None,
    roi_radius_px: int = 240,
    min_area: int = 60,
    bg_bgr: np.ndarray | None = None,
    single_tip: bool = False,
    photometry: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Illumination-invariant pink rubber jaw-tip detector (white-balanced CIE-Lab + diff).

    Normalizes both ``img_bgr`` and ``bg_bgr`` independently using their own frame's
    reference photometry so brightness swings (0.4x-1.8x) and color-temperature shifts
    (warm tungsten <-> cool daylight) cancel out before Lab ``a*`` + chromaticity gating.
    """
    norm_img, photo = normalize_illumination(img_bgr, cam, cal, photometry=photometry)
    if photo["synthetic_flat"]:
        return detect_pink_jaw_centroid(
            img_bgr,
            cam,
            roi_center=roi_center,
            roi_radius_px=roi_radius_px,
            min_area=min_area,
            bg_bgr=bg_bgr,
            single_tip=single_tip,
        )

    norm_bg: np.ndarray | None = None
    if bg_bgr is not None and bg_bgr.shape == img_bgr.shape:
        # When caller passes a fixed settled photometry (e.g. calibration sweep), normalize bg
        # with the same gains so moving arm silhouettes never distort background subtraction.
        norm_bg, _ = normalize_illumination(bg_bgr, cam, cal, photometry=photometry)

    h, w = norm_img.shape[:2]
    lab = cv2.cvtColor(norm_img, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    a_ch = lab[:, :, 1].astype(np.float32)  # > 128 = magenta/red
    b_ch = lab[:, :, 2].astype(np.float32)  # > 128 = yellow, < 128 = blue
    b_f = norm_img[:, :, 0].astype(np.float32)
    g_f = norm_img[:, :, 1].astype(np.float32)
    r_f = norm_img[:, :, 2].astype(np.float32)

    if cam == "innomaker_833":
        # Two physically distinct appearances of the pink rubber jaw sleeve after
        # backsplash white-balance:
        # 1) Standard neutral / warm / cool lighting: R dominates G (>14) and B (>3) with Lab a* >= 135.
        # 2) Dim-red lighting after neutral-wall WB: blue channel amplifies slightly above red
        #    relative to green, yielding strong magenta bias (a*-b* >= 13, b-g >= 13) well above
        #    mahogany wood/board reflections (b-g <= 9).
        b_neutral = (
            (l_ch >= 42.0)
            & (l_ch <= 165.0)
            & (a_ch >= 135.0)
            & ((r_f - g_f) > 14.0)
            & ((r_f - b_f) > 3.0)
            & (r_f > 52.0)
        )
        b_dim_magenta = (
            (l_ch >= 35.0)
            & (l_ch <= 165.0)
            & (a_ch >= 134.0)
            & ((a_ch - b_ch) >= 13.0)
            & ((b_f - g_f) >= 13.0)
            & ((r_f - g_f) > 9.0)
            & (r_f > 42.0)
        )
        mask = (b_neutral | b_dim_magenta).astype(np.uint8) * 255
        if norm_bg is not None:
            diff = np.max(np.abs(norm_img.astype(np.int16) - norm_bg.astype(np.int16)), axis=2)
            mask = cv2.bitwise_and(mask, (diff > 16).astype(np.uint8) * 255)
        if roi_center is None:
            mask[:, :340] = 0
            mask[670:, :] = 0
            mask[:140, :] = 0
        else:
            mask[:, :340] = 0
            mask[720:, :] = 0
            mask[:140, :] = 0
    elif cam == "logitech_overhead":
        # Normalized magenta-crimson rubber sleeve: strong Lab a* (>143),
        # R dominates G (r > 1.65*g), and magenta bias over yellow-brown wood
        mask = (
            (a_ch >= 143.0)
            & ((a_ch - b_ch) >= 4.0)
            & (r_f > 64.0)
            & ((r_f - g_f) > 32.0)
            & (r_f > 1.65 * (g_f + 1.0))
            & (b_f >= g_f - 8.0)
        ).astype(np.uint8) * 255
        if norm_bg is not None:
            diff = np.max(np.abs(norm_img.astype(np.int16) - norm_bg.astype(np.int16)), axis=2)
            mask = cv2.bitwise_and(mask, (diff > 16).astype(np.uint8) * 255)
        if roi_center is None:
            mask[:, :580] = 0
            mask[:, 1060:] = 0
            mask[:120, :] = 0
            mask[500:, :] = 0
    else:
        mask = ((a_ch >= 140.0) & ((r_f - g_f) > 16.0)).astype(np.uint8) * 255

    if roi_center is not None:
        cx, cy = int(round(roi_center[0])), int(round(roi_center[1]))
        roi_mask = np.zeros_like(mask)
        cv2.circle(roi_mask, (cx, cy), int(roi_radius_px), 255, -1)
        mask = cv2.bitwise_and(mask, roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    blobs: list[dict[str, Any]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > 25000:
            continue
        ys, xs = np.where(labels == i)
        tip_v = float(ys.max())
        tip_u = float(xs[ys >= ys.max() - 4].mean())
        ab_score = float(np.mean(a_ch[ys, xs] - b_ch[ys, xs]))
        magenta_rank = ab_score * math.sqrt(min(float(area), 900.0))
        blobs.append(
            {
                "area": area,
                "cx": float(centroids[i][0]),
                "cy": float(centroids[i][1]),
                "tip_u": tip_u,
                "tip_v": tip_v,
                "magenta_rank": magenta_rank,
                "bbox": [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])],
            }
        )
    if not blobs:
        return None

    all_blobs_top = sorted(blobs, key=lambda d: -d["magenta_rank"])[:6]
    max_area = max(d["area"] for d in blobs)
    blobs = [d for d in blobs if d["area"] >= max_area * 0.20]

    def _dist_to_roi(d: dict[str, Any]) -> float:
        assert roi_center is not None
        if cam in ("innomaker_833", "logitech_overhead"):
            return math.hypot(d["tip_u"] - roi_center[0], d["tip_v"] - roi_center[1])
        return math.hypot(d["cx"] - roi_center[0], d["cy"] - roi_center[1])

    if single_tip:
        if cam == "logitech_overhead":
            # Prefer lowest substantial tip among blobs near roi_center (beats upper cuff
            # ~45 px above without jumping to tiny dim-light wood specks at the ROI rim).
            if roi_center is not None:
                near = [d for d in blobs if _dist_to_roi(d) <= 75.0]
                strong_near = [d for d in near if d["area"] >= max_area * 0.45]
                pool = strong_near if strong_near else near
                primary = max(pool, key=lambda d: d["tip_v"]) if pool else min(blobs, key=_dist_to_roi)
            else:
                primary = max(blobs, key=lambda d: d["tip_v"])
        elif cam == "innomaker_833":
            if roi_center is not None:
                primary = min(blobs, key=_dist_to_roi)
            else:
                primary = max(blobs, key=lambda d: d["magenta_rank"])
        pair = [primary]
    elif roi_center is not None:
        blobs.sort(key=_dist_to_roi)
        primary = blobs[0]
        pair = [primary]
        for b2 in blobs[1:]:
            if (
                b2["area"] >= primary["area"] * 0.25
                and math.hypot(b2["cx"] - primary["cx"], b2["cy"] - primary["cy"]) <= 185.0
            ):
                pair.append(b2)
                break
    else:
        blobs.sort(key=lambda d: -d["area"])
        primary = blobs[0]
        pair = [primary]
        for b2 in blobs[1:]:
            if b2["area"] >= primary["area"] * 0.25 and math.hypot(
                b2["cx"] - primary["cx"], b2["cy"] - primary["cy"]
            ) <= 185.0:
                pair.append(b2)
                break

    if cam in ("innomaker_833", "logitech_overhead"):
        u_mid = float(np.mean([d["tip_u"] for d in pair]))
        v_mid = float(np.mean([d["tip_v"] for d in pair]))
    else:
        u_mid = float(np.mean([d["cx"] for d in pair]))
        v_mid = float(np.mean([d["cy"] for d in pair]))

    return {
        "u": u_mid,
        "v": v_mid,
        "num_blobs": len(pair),
        "total_area": int(sum(d["area"] for d in pair)),
        "blobs": pair,
        "all_blobs": all_blobs_top,
        "adaptive_photometry": photo,
    }


# --- 4. Relative-Contrast Dark Pawn Detector + Width/Square Estimator --------


def detect_dark_pawns_adaptive(
    img_overhead: np.ndarray,
    img_833_upright: np.ndarray,
    cal: BenchCameraCalibration,
    *,
    pawn_height_m: float = 0.034,
    grasp_height_above_board_m: float = 0.008,
    x_bounds_m: tuple[float, float] = (-0.085, 0.085),
    y_bounds_m: tuple[float, float] = (0.560, 0.745),
    diagnostics: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Illumination-invariant stereo pawn detector with width, square & straddle estimates.

    Normalizes both cameras against their measured scene references and thresholds
    dark pieces relative to the measured dark-square / wall brightness rather than
    fixed grayscale constants.
    """
    ov_norm, photo_ov = normalize_illumination(img_overhead, "logitech_overhead", cal)
    s8_norm, photo_83 = normalize_illumination(img_833_upright, "innomaker_833", cal)

    gray_ov = cv2.cvtColor(ov_norm, cv2.COLOR_BGR2GRAY)
    hsv_ov = cv2.cvtColor(ov_norm, cv2.COLOR_BGR2HSV)
    # Relative threshold against normalized dark-square baseline (~108 -> ~54)
    if photo_ov["synthetic_flat"]:
        ov_g_thr, ov_v_thr = 48.0, 65.0
    else:
        dark_norm = float(photo_ov["dark_sq_gray"]) * float(np.mean(photo_ov["wb_gains_bgr"]))
        ov_g_thr = float(np.clip(0.46 * dark_norm, 36.0, 56.0))
        ov_v_thr = float(np.clip(ov_g_thr * 1.35, 48.0, 78.0))

    dark = ((gray_ov < ov_g_thr) & (hsv_ov[:, :, 2] < ov_v_thr)).astype(np.uint8) * 255
    x_lo, x_hi = float(x_bounds_m[0]), float(x_bounds_m[1])
    y_lo, y_hi = float(y_bounds_m[0]), float(y_bounds_m[1])
    corners_3d = np.array(
        [
            [x_lo, y_hi, cal.board_top_z_m],
            [x_hi, y_hi, cal.board_top_z_m],
            [x_hi, y_lo, cal.board_top_z_m],
            [x_lo, y_lo, cal.board_top_z_m],
        ],
        dtype=np.float64,
    )
    poly_ov = np.round(cal.project("logitech_overhead", corners_3d)).astype(np.int32)
    ws_mask = np.zeros_like(dark)
    cv2.fillConvexPoly(ws_mask, poly_ov, 255)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(dark)
    gray_833 = cv2.cvtColor(s8_norm, cv2.COLOR_BGR2GRAY)
    if photo_83["synthetic_flat"]:
        s8_thr = 52.0
    else:
        wall_norm = float(photo_83["light_sq_gray"]) * float(np.mean(photo_83["wb_gains_bgr"]))
        s8_thr = float(np.clip(0.32 * wall_norm, 36.0, 52.0))

    side_dark = (gray_833 < s8_thr).astype(np.uint8)
    # Clip below the chessboard top plane so front-rank pawns (e.g. C1) never merge
    # with the dark wooden chessboard side frame directly below their base!
    v_board_cut = int(round(float(cal.project("innomaker_833", [-0.03, 0.70, cal.board_top_z_m])[1]))) + 6
    if 0 < v_board_cut < side_dark.shape[0]:
        side_dark[v_board_cut:, :] = 0
    _, side_labels, side_stats, side_centers = cv2.connectedComponentsWithStats(side_dark)
    low, high = corners_3d[:, :2].min(axis=0), corners_3d[:, :2].max(axis=0)

    def in_workspace(xyz: Sequence[float]) -> bool:
        xy = np.asarray(xyz)[:2]
        return bool(np.all(low <= xy) and np.all(xy <= high))

    candidates: list[dict[str, Any]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h, _ = stats[i]
        if area < 450 or area > 14000 or w > 140 or h > 200:
            continue
        if x == 0 or y == 0 or x + w >= dark.shape[1] or y + h >= dark.shape[0]:
            continue
        support = (labels[y:y + h, x:x + w] == i) & (ws_mask[y:y + h, x:x + w] != 0)
        area_in_workspace = int(np.count_nonzero(support))
        if area_in_workspace < 450:
            continue
        uv_ov_body = np.array([float(centroids[i][0]), float(centroids[i][1])], dtype=np.float64)
        xyz_init = cal.intersect_board(
            "logitech_overhead", uv_ov_body, height_above_board_m=grasp_height_above_board_m + 0.008
        )
        info = None
        if diagnostics is not None:
            info = {
                "uv_overhead": uv_ov_body.tolist(),
                "area_ov": area,
                "area_ov_in_workspace": area_in_workspace,
                "overhead_body_m": xyz_init.tolist(),
                "status": "outside_workspace",
            }
            diagnostics.append(info)
        if not in_workspace(xyz_init):
            continue
        if info is not None:
            info["status"] = "no_unique_side_match"

        uv833_top = cal.project("innomaker_833", [xyz_init[0], xyz_init[1], cal.board_top_z_m + max(pawn_height_m, 0.075)])
        uv833_bot = cal.project("innomaker_833", [xyz_init[0], xyz_init[1], cal.board_top_z_m])
        u_pred = float(0.5 * (uv833_top[0] + uv833_bot[0]))
        v_top_pred = float(min(uv833_top[1], uv833_bot[1]))
        v_bot_pred = float(max(uv833_top[1], uv833_bot[1]))

        u0 = max(0, int(u_pred - 45))
        u1 = min(gray_833.shape[1], int(u_pred + 45))
        v0 = max(0, int(v_top_pred - 25))
        v1 = min(gray_833.shape[0], int(v_bot_pred + 15))
        if u1 <= u0 or v1 <= v0:
            continue
        side_band = side_labels[v0:v1, u0:u1]
        side_matches = []
        for sid in np.unique(side_band):
            if sid == 0:
                continue
            sx, sy, sw, sh, sarea = side_stats[int(sid)]
            if sarea < 250 or sw > 135 or sh > 340 or sh < 25:
                continue
            if int(np.count_nonzero(side_band == sid)) < 250:
                continue
            scx, scy = float(side_centers[int(sid)][0]), float(side_centers[int(sid)][1])
            if not (u0 <= scx <= u1 and v0 <= scy <= v1):
                continue
            side_matches.append((abs(scx - u_pred), scx, scy, int(sarea), int(sw), int(sh)))
        side_matches.sort(key=lambda m: m[0])
        if not side_matches:
            if info is not None:
                info["side_match_count"] = 0
            continue
        if len(side_matches) > 1:
            # Disambiguate when a neighbor piece lies near the ROI rim: accept only a clear
            # epipolar winner (within 18 px of u_pred and >= 12 px closer than runner-up).
            if not (side_matches[0][0] <= 18.0 and side_matches[1][0] >= side_matches[0][0] + 12.0):
                if info is not None:
                    info["side_match_count"] = len(side_matches)
                continue
        _, u_833_meas, v_833_body, dark_px, side_w_px, side_h_px = side_matches[0]
        xyz_tri, reproj_px = cal.triangulate(uv_ov_body, np.array([u_833_meas, v_833_body]))
        if info is not None:
            info.update(
                {
                    "uv_833": [u_833_meas, v_833_body],
                    "stereo_body_m": xyz_tri.tolist(),
                    "reproj_px": float(reproj_px),
                }
            )
        if reproj_px < 18.0 and abs(float(xyz_tri[2]) - cal.board_top_z_m) < 0.075:
            xyz_grasp = np.array(
                [float(xyz_tri[0]), float(xyz_tri[1]), cal.board_top_z_m + grasp_height_above_board_m],
                dtype=np.float64,
            )
            source = "stereo_triangulated"
        else:
            xyz_grasp = cal.intersect_board(
                "logitech_overhead", uv_ov_body, height_above_board_m=grasp_height_above_board_m
            )
            source = "overhead_board_plane"

        if not in_workspace(xyz_grasp):
            if info is not None:
                info["status"] = "outside_workspace"
            continue
        if info is not None:
            info["status"] = source

        # Estimate physical piece width & height in mm via local camera Jacobian scale
        px_per_m_ov = float(
            np.linalg.norm(
                cal.project("logitech_overhead", xyz_grasp + np.array([0.01, 0.0, 0.0]))
                - cal.project("logitech_overhead", xyz_grasp)
            )
            * 100.0
        )
        px_per_m_z83 = float(
            np.linalg.norm(
                cal.project("innomaker_833", xyz_grasp + np.array([0.0, 0.0, 0.01]))
                - cal.project("innomaker_833", xyz_grasp)
            )
            * 100.0
        )
        est_width_mm = round(float(w) / max(px_per_m_ov, 1.0) * 1000.0, 1)
        est_height_mm = round(float(side_h_px) / max(px_per_m_z83, 1.0) * 1000.0, 1)
        grasp_params = compute_adaptive_piece_grasp_params(est_width_mm, est_height_mm)
        sq, sq_err_mm = xyz_to_square(xyz_grasp, cal=cal)

        candidates.append(
            {
                "color": "dark",
                "uv_overhead": [round(float(uv_ov_body[0]), 1), round(float(uv_ov_body[1]), 1)],
                "uv_833_pred": [round(u_pred, 1), round(v_bot_pred - 0.30 * (v_bot_pred - v_top_pred), 1)],
                "uv_833_meas": [round(u_833_meas, 1), round(v_833_body, 1)],
                "xyz_grasp_m": [round(float(v), 5) for v in xyz_grasp],
                "xyz_tri_m": [round(float(v), 5) for v in xyz_tri],
                "reproj_px": round(float(reproj_px), 2),
                "source": source,
                "area_ov": area,
                "area_ov_in_workspace": area_in_workspace,
                "dark_px_833": dark_px,
                "est_width_mm": est_width_mm,
                "est_height_mm": est_height_mm,
                **grasp_params,
                "square": sq,
                "square_offset_mm": sq_err_mm,
            }
        )

    candidates.sort(key=lambda c: (-c["xyz_grasp_m"][1], c["xyz_grasp_m"][0]))
    return candidates


def detect_chess_pieces_adaptive(
    img_overhead: np.ndarray,
    img_833_upright: np.ndarray,
    cal: BenchCameraCalibration,
    *,
    piece_colors: Sequence[str] = ("dark", "light"),
    pawn_height_m: float = 0.034,
    grasp_height_above_board_m: float = 0.008,
    x_bounds_m: tuple[float, float] = (-0.085, 0.085),
    y_bounds_m: tuple[float, float] = (0.560, 0.745),
    diagnostics: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Unified illumination-invariant stereo detector for BOTH dark and light chess pieces.

    - Dark pieces: relative dark-square/wall contrast + epipolar stereo match.
    - Light (white/maple) pieces: 3D interior shading gradient inside painted square
      interiors (rejects empty light/dark squares cleanly across lighting shifts) paired
      with warm-cream wood chroma vs neutral backsplash wall in ``innomaker_833``.
    Each piece carries measured width/height and height-adaptive grasp parameters.
    """
    colors = {str(c).strip().lower() for c in piece_colors}
    results: list[dict[str, Any]] = []
    if "dark" in colors:
        results.extend(
            detect_dark_pawns_adaptive(
                img_overhead,
                img_833_upright,
                cal,
                pawn_height_m=pawn_height_m,
                grasp_height_above_board_m=grasp_height_above_board_m,
                x_bounds_m=x_bounds_m,
                y_bounds_m=y_bounds_m,
                diagnostics=diagnostics,
            )
        )
    if "light" not in colors:
        return results

    ov_norm, photo_ov = normalize_illumination(img_overhead, "logitech_overhead", cal)
    s8_norm, photo_83 = normalize_illumination(img_833_upright, "innomaker_833", cal)
    h_ov, w_ov = ov_norm.shape[:2]
    gray_ov = cv2.cvtColor(ov_norm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv_ov = cv2.cvtColor(ov_norm, cv2.COLOR_BGR2HSV)

    x_lo, x_hi = float(x_bounds_m[0]), float(x_bounds_m[1])
    y_lo, y_hi = float(y_bounds_m[0]), float(y_bounds_m[1])
    corners_3d = np.array(
        [
            [x_lo, y_hi, cal.board_top_z_m],
            [x_hi, y_hi, cal.board_top_z_m],
            [x_hi, y_lo, cal.board_top_z_m],
            [x_lo, y_lo, cal.board_top_z_m],
        ],
        dtype=np.float64,
    )
    poly_ov = np.round(cal.project("logitech_overhead", corners_3d)).astype(np.int32)
    ws_mask = np.zeros((h_ov, w_ov), dtype=np.uint8)
    cv2.fillConvexPoly(ws_mask, poly_ov, 255)
    low, high = corners_3d[:, :2].min(axis=0), corners_3d[:, :2].max(axis=0)

    def _in_ws(xyz: Sequence[float]) -> bool:
        xy = np.asarray(xyz)[:2]
        return bool(np.all(low <= xy) and np.all(xy <= high))

    if photo_ov["synthetic_flat"]:
        ov_g_thr, ov_v_thr = 48.0, 65.0
        light_m = ((gray_ov > 165.0) & (ws_mask > 0)).astype(np.uint8) * 255
    else:
        dark_norm = float(photo_ov["dark_sq_gray"]) * float(np.mean(photo_ov["wb_gains_bgr"]))
        ov_g_thr = float(np.clip(0.46 * dark_norm, 36.0, 56.0))
        ov_v_thr = float(np.clip(ov_g_thr * 1.35, 48.0, 78.0))
        dark_m = ((gray_ov < ov_g_thr) & (hsv_ov[:, :, 2] < ov_v_thr)).astype(np.uint8) * 255
        dark_dil = cv2.dilate(dark_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))

        # Build square-interior mask from painted board_grid so painted square borders never fire Sobel
        interior_mask = np.zeros((h_ov, w_ov), dtype=np.uint8)
        grid = getattr(cal, "board_grid", None)
        if isinstance(grid, Mapping) and "H_board_to_ov" in grid:
            H_b2ov = np.asarray(grid["H_board_to_ov"], dtype=np.float64).reshape(3, 3)
            for df in range(-2, 3):
                for dr in range(-1, 7):
                    inner = np.array(
                        [[[df - 0.38, dr - 0.38]], [[df + 0.38, dr - 0.38]], [[df + 0.38, dr + 0.38]], [[df - 0.38, dr + 0.38]]],
                        dtype=np.float64,
                    )
                    cv2.fillConvexPoly(
                        interior_mask,
                        np.round(cv2.perspectiveTransform(inner, H_b2ov).reshape(-1, 2)).astype(np.int32),
                        255,
                    )
            interior_mask = cv2.bitwise_and(interior_mask, ws_mask)
        else:
            interior_mask = ws_mask.copy()

        g_sm = cv2.GaussianBlur(gray_ov, (5, 5), 1.0)
        gmag = cv2.magnitude(
            cv2.Sobel(g_sm, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(g_sm, cv2.CV_32F, 0, 1, ksize=3),
        )
        light_raw = (
            (interior_mask > 0)
            & (dark_dil == 0)
            & (gmag > 42.0)
            & (gray_ov > ov_g_thr + 22.0)
        ).astype(np.uint8) * 255
        # Vertical elliptical close bridges a white piece's head/base cleanly across a square seam
        light_m = cv2.morphologyEx(
            light_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 21))
        )
        light_m = cv2.morphologyEx(
            light_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )

    # Side-833 light piece mask: warm natural wood (L < wall_L - 10, warm b* or R - B >= 10)
    h8, w8 = s8_norm.shape[:2]
    gray_833 = cv2.cvtColor(s8_norm, cv2.COLOR_BGR2GRAY)
    if photo_83["synthetic_flat"]:
        side_light = (gray_833 > 160).astype(np.uint8)
    else:
        lab_833 = cv2.cvtColor(s8_norm, cv2.COLOR_BGR2LAB).astype(np.float32)
        wall_roi_lab = lab_833[int(h8 * 0.38):int(h8 * 0.55), int(w8 * 0.50):int(w8 * 0.78)]
        wall_l = float(np.median(wall_roi_lab[:, :, 0]))
        wall_b = float(np.median(wall_roi_lab[:, :, 2]))
        b8_f = s8_norm[:, :, 0].astype(np.float32)
        r8_f = s8_norm[:, :, 2].astype(np.float32)
        is_pink_83 = (lab_833[:, :, 1] >= 135.0) & ((lab_833[:, :, 1] - lab_833[:, :, 2]) >= 3.0)
        side_light = (
            (~is_pink_83)
            & (lab_833[:, :, 0] >= 72.0)
            & (lab_833[:, :, 0] <= max(wall_l - 10.0, 120.0))
            & ((lab_833[:, :, 2] >= wall_b + 3.5) | ((r8_f - b8_f) >= 10.0))
        ).astype(np.uint8)
    v_board_cut = int(round(float(cal.project("innomaker_833", [-0.03, 0.70, cal.board_top_z_m])[1]))) + 6
    if 0 < v_board_cut < h8:
        side_light[v_board_cut:, :] = 0
    side_light = cv2.morphologyEx(
        side_light * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    side_light = cv2.morphologyEx(
        side_light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 9))
    )
    _, side_labels, side_stats, side_centers = cv2.connectedComponentsWithStats(side_light)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(light_m)
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h, _ = stats[i]
        if area < 350 or area > 14000 or w > 140 or h > 200:
            continue
        if x == 0 or y == 0 or x + w >= w_ov or y + h >= h_ov:
            continue
        support = (labels[y:y + h, x:x + w] == i) & (ws_mask[y:y + h, x:x + w] != 0)
        area_in_ws = int(np.count_nonzero(support))
        if area_in_ws < 350:
            continue
        uv_ov_body = np.array([float(centroids[i][0]), float(centroids[i][1])], dtype=np.float64)
        xyz_init = cal.intersect_board(
            "logitech_overhead", uv_ov_body, height_above_board_m=grasp_height_above_board_m + 0.008
        )
        if not _in_ws(xyz_init):
            continue
        # Skip if already matched to a dark piece within 18 mm
        if any(
            float(np.linalg.norm((np.asarray(prev["xyz_grasp_m"]) - xyz_init)[:2]) * 1000.0) < 18.0
            for prev in results
        ):
            continue

        uv833_top = cal.project("innomaker_833", [xyz_init[0], xyz_init[1], cal.board_top_z_m + max(pawn_height_m, 0.080)])
        uv833_bot = cal.project("innomaker_833", [xyz_init[0], xyz_init[1], cal.board_top_z_m])
        u_pred = float(0.5 * (uv833_top[0] + uv833_bot[0]))
        v_top_pred = float(min(uv833_top[1], uv833_bot[1]))
        v_bot_pred = float(max(uv833_top[1], uv833_bot[1]))
        u0, u1 = max(0, int(u_pred - 48)), min(w8, int(u_pred + 48))
        v0, v1 = max(0, int(v_top_pred - 25)), min(h8, int(v_bot_pred + 15))
        if u1 <= u0 or v1 <= v0:
            continue
        side_band = side_labels[v0:v1, u0:u1]
        side_matches = []
        for sid in np.unique(side_band):
            if sid == 0:
                continue
            sx, sy, sw, sh, sarea = side_stats[int(sid)]
            if sarea < 220 or sw > 135 or sh > 340 or sh < 24:
                continue
            if int(np.count_nonzero(side_band == sid)) < 220:
                continue
            scx, scy = float(side_centers[int(sid)][0]), float(side_centers[int(sid)][1])
            if not (u0 <= scx <= u1 and v0 <= scy <= v1):
                continue
            side_matches.append((abs(scx - u_pred), scx, scy, int(sarea), int(sw), int(sh)))
        side_matches.sort(key=lambda m: m[0])
        if not side_matches:
            continue
        if len(side_matches) > 1 and not (
            side_matches[0][0] <= 18.0 and side_matches[1][0] >= side_matches[0][0] + 12.0
        ):
            continue
        _, u_833_meas, v_833_body, light_px, side_w_px, side_h_px = side_matches[0]
        xyz_tri, reproj_px = cal.triangulate(uv_ov_body, np.array([u_833_meas, v_833_body]))
        if reproj_px < 18.0 and abs(float(xyz_tri[2]) - cal.board_top_z_m) < 0.080:
            xyz_grasp = np.array(
                [float(xyz_tri[0]), float(xyz_tri[1]), cal.board_top_z_m + grasp_height_above_board_m],
                dtype=np.float64,
            )
            source = "stereo_triangulated"
        else:
            xyz_grasp = cal.intersect_board(
                "logitech_overhead", uv_ov_body, height_above_board_m=grasp_height_above_board_m
            )
            source = "overhead_board_plane"
        if not _in_ws(xyz_grasp):
            continue

        px_per_m_ov = float(
            np.linalg.norm(
                cal.project("logitech_overhead", xyz_grasp + np.array([0.01, 0.0, 0.0]))
                - cal.project("logitech_overhead", xyz_grasp)
            )
            * 100.0
        )
        px_per_m_z83 = float(
            np.linalg.norm(
                cal.project("innomaker_833", xyz_grasp + np.array([0.0, 0.0, 0.01]))
                - cal.project("innomaker_833", xyz_grasp)
            )
            * 100.0
        )
        est_width_mm = round(float(w) / max(px_per_m_ov, 1.0) * 1000.0, 1)
        est_height_mm = round(float(side_h_px) / max(px_per_m_z83, 1.0) * 1000.0, 1)
        grasp_params = compute_adaptive_piece_grasp_params(est_width_mm, est_height_mm)
        sq, sq_err_mm = xyz_to_square(xyz_grasp, cal=cal)
        results.append(
            {
                "color": "light",
                "uv_overhead": [round(float(uv_ov_body[0]), 1), round(float(uv_ov_body[1]), 1)],
                "uv_833_pred": [round(u_pred, 1), round(v_bot_pred - 0.30 * (v_bot_pred - v_top_pred), 1)],
                "uv_833_meas": [round(u_833_meas, 1), round(v_833_body, 1)],
                "xyz_grasp_m": [round(float(v), 5) for v in xyz_grasp],
                "xyz_tri_m": [round(float(v), 5) for v in xyz_tri],
                "reproj_px": round(float(reproj_px), 2),
                "source": source,
                "area_ov": area,
                "area_ov_in_workspace": area_in_ws,
                "side_px_833": light_px,
                "est_width_mm": est_width_mm,
                "est_height_mm": est_height_mm,
                **grasp_params,
                "square": sq,
                "square_offset_mm": sq_err_mm,
            }
        )

    results.sort(key=lambda c: (-c["xyz_grasp_m"][1], c["xyz_grasp_m"][0]))
    return results


# --- 4b. Pre-Place Hanging-Pawn Base Detector & Orthogonal Servo Solver ------


def detect_held_pawn_base_adaptive(
    img_bgr: np.ndarray,
    cam: str,
    cal: BenchCameraCalibration | None = None,
    *,
    roi_center: tuple[float, float],
    bg_bgr: np.ndarray | None = None,
    roi_radius_px: int = 120,
    min_area: int = 280,
    piece_color: str = "dark",
    photometry: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Detect the flat bottom base of a held dark or light chess piece above the chessboard.

    In ``innomaker_833`` (unoccluded side view), isolates the hanging piece silhouette
    below the pink rubber jaw tips and returns the horizontal center and bottom edge
    ``(u_base, v_base)`` of the circular base. Supports ``piece_color`` in
    ``("dark", "light", "auto")`` plus synthetic flat dry-run frames.
    """
    color_mode = str(piece_color).strip().lower()
    if color_mode == "auto":
        det_d = detect_held_pawn_base_adaptive(
            img_bgr,
            cam,
            cal,
            roi_center=roi_center,
            bg_bgr=bg_bgr,
            roi_radius_px=roi_radius_px,
            min_area=min_area,
            piece_color="dark",
            photometry=photometry,
        )
        if det_d is not None:
            return det_d
        return detect_held_pawn_base_adaptive(
            img_bgr,
            cam,
            cal,
            roi_center=roi_center,
            bg_bgr=bg_bgr,
            roi_radius_px=roi_radius_px,
            min_area=min_area,
            piece_color="light",
            photometry=photometry,
        )

    norm_img, photo = normalize_illumination(img_bgr, cam, cal, photometry=photometry)
    norm_bg: np.ndarray | None = None
    if bg_bgr is not None and bg_bgr.shape == img_bgr.shape:
        norm_bg, _ = normalize_illumination(bg_bgr, cam, cal)

    h, w = norm_img.shape[:2]
    gray = cv2.cvtColor(norm_img, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(norm_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Magenta pink jaw sleeve (a* >= 135 AND magenta bias a* - b* >= 3 so warm cream wood is preserved!)
    is_pink = (lab[:, :, 1] >= 135.0) & ((lab[:, :, 1] - lab[:, :, 2]) >= 3.0) & (lab[:, :, 0] >= 52.0)

    if color_mode == "light":
        if photo["synthetic_flat"]:
            mask = ((gray > 165) & (~is_pink)).astype(np.uint8) * 255
            if norm_bg is not None:
                diff = np.max(np.abs(norm_img.astype(np.int16) - norm_bg.astype(np.int16)), axis=2)
                mask = cv2.bitwise_and(mask, (diff > 6).astype(np.uint8) * 255)
        else:
            wall_roi_lab = lab[int(h * 0.38):int(h * 0.55), int(w * 0.50):int(w * 0.78)]
            wall_b = float(np.median(wall_roi_lab[:, :, 2])) if wall_roi_lab.size else 127.0
            b_f = norm_img[:, :, 0].astype(np.float32)
            r_f = norm_img[:, :, 2].astype(np.float32)
            # Warm cream wood hanging below pink jaws (excludes neutral white plastic fingers!)
            mask = (
                (~is_pink)
                & (lab[:, :, 0] >= 65.0)
                & (lab[:, :, 0] <= 200.0)
                & ((lab[:, :, 2] >= wall_b + 3.0) | ((r_f - b_f) >= 10.0))
            ).astype(np.uint8) * 255
            if norm_bg is not None:
                diff = np.max(np.abs(norm_img.astype(np.int16) - norm_bg.astype(np.int16)), axis=2)
                mask = cv2.bitwise_and(mask, (diff > 16).astype(np.uint8) * 255)
    elif photo["synthetic_flat"]:
        # Synthetic dry-run image: dark pawn marker (< 18 gray) that changed vs bg (if provided)
        mask = ((gray < 18) & (~is_pink)).astype(np.uint8) * 255
        if norm_bg is not None:
            diff = np.max(np.abs(norm_img.astype(np.int16) - norm_bg.astype(np.int16)), axis=2)
            mask = cv2.bitwise_and(mask, (diff > 6).astype(np.uint8) * 255)
    else:
        if cam == "innomaker_833":
            wall_norm = float(photo["light_sq_gray"]) * float(np.mean(photo["wb_gains_bgr"]))
            dark_thr = float(np.clip(0.36 * wall_norm, 42.0, 60.0))
        else:
            dark_norm = float(photo["dark_sq_gray"]) * float(np.mean(photo["wb_gains_bgr"]))
            dark_thr = float(np.clip(0.52 * dark_norm, 38.0, 58.0))
        mask = ((gray < dark_thr) & (~is_pink)).astype(np.uint8) * 255
        if norm_bg is not None:
            diff = np.max(np.abs(norm_img.astype(np.int16) - norm_bg.astype(np.int16)), axis=2)
            mask = cv2.bitwise_and(mask, (diff > 16).astype(np.uint8) * 255)

    cx, cy = int(round(roi_center[0])), int(round(roi_center[1]))
    roi_mask = np.zeros_like(mask)
    cv2.circle(roi_mask, (cx, cy), int(roi_radius_px), 255, -1)
    if cam == "innomaker_833" and cal is not None and cam in cal.projections:
        # Never merge the hanging base with the dark chessboard top rail below it
        v_board = int(round(float(cal.project(cam, [-0.03, 0.70, cal.board_top_z_m])[1]))) - 4
        if 0 < v_board < mask.shape[0]:
            roi_mask[v_board:, :] = 0
    mask = cv2.bitwise_and(mask, roi_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    best: dict[str, Any] | None = None
    best_dist = 1e9
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > 22000:
            continue
        ys, xs = np.where(labels == i)
        tilt_deg: float | None = None
        if cam == "innomaker_833":
            v_bot = float(ys.max())
            bot_xs = xs[ys >= v_bot - 10]
            u_bot = float(0.5 * (np.percentile(bot_xs, 10) + np.percentile(bot_xs, 90)))
            bu, bv = u_bot, v_bot
            # Principal-axis tilt relative to vertical (+deg = bottom leans right in 833)
            if len(xs) >= 20:
                pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
                pts -= np.mean(pts, axis=0, keepdims=True)
                cov = (pts.T @ pts) / float(len(xs))
                eigvals, eigvecs = np.linalg.eigh(cov)
                maj = eigvecs[:, int(np.argmax(eigvals))]
                if maj[1] < 0.0:
                    maj = -maj
                tilt_deg = round(float(math.degrees(math.atan2(maj[0], max(maj[1], 1e-6)))), 2)
        else:
            bu, bv = float(centroids[i][0]), float(centroids[i][1])
        dist = float(math.hypot(bu - roi_center[0], bv - roi_center[1]))
        if dist < best_dist:
            best_dist = dist
            best = {
                "u": bu,
                "v": bv,
                "area": area,
                "tilt_deg": tilt_deg,
                "color": color_mode,
                "bbox": [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])],
                "cam": cam,
                "adaptive_photometry": photo,
            }
    return best


def solve_pre_place_xy_correction(
    cam_cal: BenchCameraCalibration,
    *,
    held_pinch_fk: Sequence[float],
    place_ref_fk: Sequence[float],
    place_xyz: Sequence[float],
    det_833_base: Mapping[str, Any] | None,
    det_ov_pink: Mapping[str, Any] | None = None,
    max_833_resid_px: float = 75.0,
    max_ov_resid_px: float = 35.0,
    damping: float = 0.85,
    max_step_m: float = 0.012,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute bounded horizontal ``(dx, dy, 0)`` trim to center a hanging pawn over ``place_xyz``.

    Uses an orthogonal decomposition so the two cameras never fight each other:
    - Axis ``e1`` (parallel to ``innomaker_833``'s horizontal sensitivity ``J_833[0, :2]``,
      82% aligned with jaw closing & pawn tilt): owned directly by the unoccluded hanging
      pawn base ``det_833_base`` after solving its exact hanging height ``z_base`` from
      ``v_base``.
    - Axis ``e2`` (orthogonal to ``e1``, depth along ``833``'s ray): refined by outlier-gated
      ``logitech_overhead`` jaw tracking (cleanly zeroed when occluded or noisy).
    """
    held_fk = np.asarray(held_pinch_fk, dtype=np.float64).reshape(3)
    ref_fk = np.asarray(place_ref_fk, dtype=np.float64).reshape(3)
    target = np.asarray(place_xyz, dtype=np.float64).reshape(3)
    diag: dict[str, Any] = {"mode": "pre_place_held_pawn", "cams": {}}

    if det_833_base is None or "innomaker_833" not in cam_cal.projections:
        diag["skipped"] = "833_pawn_base_not_detected"
        return np.zeros(3, dtype=np.float64), diag

    u83 = float(det_833_base["u"])
    v83 = float(det_833_base["v"])
    # Solve exact hanging base height z_base directly from v83!
    z_base = float(held_fk[2] - 0.008)
    for _ in range(6):
        uv_z = cam_cal.project("innomaker_833", [ref_fk[0], ref_fk[1], z_base])
        J_z = cam_cal.jacobian_px_per_m("innomaker_833", [ref_fk[0], ref_fk[1], z_base])
        if abs(float(J_z[1, 2])) < 1e-6:
            break
        z_base += (v83 - float(uv_z[1])) / float(J_z[1, 2])
    z_base = float(np.clip(z_base, held_fk[2] - 0.024, held_fk[2] + 0.004))

    des_uv83 = cam_cal.project("innomaker_833", [target[0], target[1], z_base])
    du83 = float(des_uv83[0] - u83)
    diag["z_base_above_board_mm"] = round((z_base - cam_cal.board_top_z_m) * 1000.0, 2)
    diag["cams"]["innomaker_833"] = {
        "base_uv": [round(u83, 1), round(v83, 1)],
        "des_base_uv": [round(float(des_uv83[0]), 1), round(float(des_uv83[1]), 1)],
        "du_px": round(du83, 1),
        "area": int(det_833_base.get("area", 0)),
    }
    if abs(du83) > max_833_resid_px:
        diag["skipped"] = "833_residual_out_of_gate"
        return np.zeros(3, dtype=np.float64), diag

    J83 = cam_cal.jacobian_px_per_m("innomaker_833", [target[0], target[1], z_base])[0, :2]
    j_norm = float(np.linalg.norm(J83))
    if j_norm < 1e-6:
        diag["skipped"] = "degenerate_833_jacobian"
        return np.zeros(3, dtype=np.float64), diag
    e1 = J83 / j_norm
    e2 = np.array([-e1[1], e1[0]], dtype=np.float64)
    s1 = du83 / j_norm

    s2 = 0.0
    ov_used = False
    if det_ov_pink is not None and "logitech_overhead" in cam_cal.projections:
        des_ov = cam_cal.project(
            "logitech_overhead",
            [
                target[0] + (held_fk[0] - ref_fk[0]),
                target[1] + (held_fk[1] - ref_fk[1]),
                held_fk[2],
            ],
        )
        jaw_ov = np.array([float(det_ov_pink["u"]), float(det_ov_pink["v"])], dtype=np.float64)
        duv_ov = des_ov - jaw_ov
        ov_norm_px = float(np.linalg.norm(duv_ov))
        diag["cams"]["logitech_overhead"] = {
            "jaw_uv": [round(float(jaw_ov[0]), 1), round(float(jaw_ov[1]), 1)],
            "des_uv": [round(float(des_ov[0]), 1), round(float(des_ov[1]), 1)],
            "duv_px": [round(float(duv_ov[0]), 1), round(float(duv_ov[1]), 1)],
            "gated_in": bool(ov_norm_px <= max_ov_resid_px),
        }
        if ov_norm_px <= max_ov_resid_px:
            J_ov = cam_cal.jacobian_px_per_m("logitech_overhead", held_fk)[:, :2]
            H_ov = J_ov.T @ J_ov + 1e-4 * np.eye(2)
            dxy_ov = np.linalg.solve(H_ov, J_ov.T @ duv_ov)
            s2 = float(np.dot(dxy_ov, e2))
            ov_used = True

    dxy = float(damping) * (s1 * e1 + s2 * e2)
    xy_norm = float(np.linalg.norm(dxy))
    if xy_norm > max_step_m:
        dxy *= max_step_m / xy_norm
    dxyz = np.array([float(dxy[0]), float(dxy[1]), 0.0], dtype=np.float64)
    diag["s1_mm"] = round(s1 * 1000.0, 2)
    diag["s2_mm"] = round(s2 * 1000.0, 2)
    diag["ov_used"] = ov_used
    diag["step_mm"] = round(float(np.linalg.norm(dxy) * 1000.0), 2)
    diag["dxyz_mm"] = np.round(dxyz * 1000.0, 2).tolist()
    return dxyz, diag


class PrePlaceServoState:
    """Per-move stateful controller memory for bounded adaptive pre-place centering.

    Strictly within-move (reset at every new move; zero cross-run learning):
    - Tracks signed axis residuals (``s1``, ``s2``) and commanded steps across iterations.
    - Shrinks gain by ``0.5x`` on sign reversal or poor measured response, and stops
      trimming an axis after repeated reversal or non-contraction.
    """

    def __init__(self, *, base_damping: float = 0.72) -> None:
        self.base_damping = float(base_damping)
        self.gain_e1 = float(base_damping)
        self.gain_e2 = float(base_damping)
        self.prev_s1_mm: float | None = None
        self.prev_s2_mm: float | None = None
        self.prev_cmd_s1_mm: float | None = None
        self.prev_cmd_s2_mm: float | None = None
        self.reversals_e1 = 0
        self.reversals_e2 = 0
        self.stopped_e1 = False
        self.stopped_e2 = False

    def snapshot(self) -> dict[str, Any]:
        return {
            "gain_e1": round(self.gain_e1, 3),
            "gain_e2": round(self.gain_e2, 3),
            "reversals_e1": self.reversals_e1,
            "reversals_e2": self.reversals_e2,
            "stopped_e1": self.stopped_e1,
            "stopped_e2": self.stopped_e2,
        }


def solve_pre_place_xy_correction_adaptive(
    cam_cal: BenchCameraCalibration,
    *,
    held_pinch_fk: Sequence[float],
    place_ref_fk: Sequence[float],
    place_xyz: Sequence[float],
    det_833_base: Mapping[str, Any] | None,
    det_ov_pink: Mapping[str, Any] | None,
    state: PrePlaceServoState,
    age_833_ms: float | None = None,
    age_ov_ms: float | None = None,
    max_step_m: float = 0.0085,
    max_833_resid_px: float = 75.0,
    max_ov_resid_px: float = 28.0,
    ov_jaw_proxy_max_weight: float = 0.55,
    reversal_deadband_mm: float = 0.50,
    verify_only: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Confidence-weighted, sign-reversal-guarded pre-place XY correction.

    Key differences from unchanged baseline ``solve_pre_place_xy_correction``:
    1. Confidence-weights ``innomaker_833`` direct piece-base ``e1`` by blob area,
       horizontal compactness (penalizing merged/crowded blobs), residual gate margin,
       and frame age.
    2. Explicitly distinguishes the ``logitech_overhead`` jaw-sleeve proxy from the held
       piece: caps overhead weight (``<= ov_jaw_proxy_max_weight``), penalizes frame age
       and multi-blob ambiguity, and cross-checks ``ov``'s ``e1`` projection against
       ``833``'s direct piece-base ``s1`` (shrinking ``w_ov`` when jaw-vs-piece
       discrepancy exceeds 2.5 mm, preventing systematic jaw-proxy push!).
    3. Shrinks axis gain ``0.5x`` on sign reversal (or weak measured response) and stops
       trimming an axis on repeated reversal or non-contraction.
    4. Supports ``verify_only=True`` to record post-trim residual after the last move
       without emitting another command or mutating axis gains.
    """
    held_fk = np.asarray(held_pinch_fk, dtype=np.float64).reshape(3)
    ref_fk = np.asarray(place_ref_fk, dtype=np.float64).reshape(3)
    target = np.asarray(place_xyz, dtype=np.float64).reshape(3)
    diag: dict[str, Any] = {
        "mode": "pre_place_held_pawn_adaptive_v2",
        "verify_only": bool(verify_only),
        "cams": {},
    }

    if det_833_base is None or "innomaker_833" not in cam_cal.projections:
        diag["skipped"] = "833_pawn_base_not_detected"
        return np.zeros(3, dtype=np.float64), diag

    u83 = float(det_833_base["u"])
    v83 = float(det_833_base["v"])
    z_base = float(held_fk[2] - 0.008)
    for _ in range(6):
        uv_z = cam_cal.project("innomaker_833", [ref_fk[0], ref_fk[1], z_base])
        J_z = cam_cal.jacobian_px_per_m("innomaker_833", [ref_fk[0], ref_fk[1], z_base])
        if abs(float(J_z[1, 2])) < 1e-6:
            break
        z_base += (v83 - float(uv_z[1])) / float(J_z[1, 2])
    z_base = float(np.clip(z_base, held_fk[2] - 0.024, held_fk[2] + 0.004))

    des_uv83 = cam_cal.project("innomaker_833", [target[0], target[1], z_base])
    du83 = float(des_uv83[0] - u83)
    area_833 = int(det_833_base.get("area", 0))
    bbox_833 = det_833_base.get("bbox")
    bw_833 = int(bbox_833[2]) if isinstance(bbox_833, (list, tuple)) and len(bbox_833) >= 3 else 45
    diag["z_base_above_board_mm"] = round((z_base - cam_cal.board_top_z_m) * 1000.0, 2)
    diag["cams"]["innomaker_833"] = {
        "base_uv": [round(u83, 1), round(v83, 1)],
        "des_base_uv": [round(float(des_uv83[0]), 1), round(float(des_uv83[1]), 1)],
        "du_px": round(du83, 1),
        "area": area_833,
        "width_px": bw_833,
        "age_ms": None if age_833_ms is None else round(float(age_833_ms), 1),
    }
    if abs(du83) > max_833_resid_px:
        diag["skipped"] = "833_residual_out_of_gate"
        return np.zeros(3, dtype=np.float64), diag

    J83 = cam_cal.jacobian_px_per_m("innomaker_833", [target[0], target[1], z_base])[0, :2]
    j_norm = float(np.linalg.norm(J83))
    if j_norm < 1e-6:
        diag["skipped"] = "degenerate_833_jacobian"
        return np.zeros(3, dtype=np.float64), diag
    e1 = J83 / j_norm
    e2 = np.array([-e1[1], e1[0]], dtype=np.float64)
    s1_m = du83 / j_norm
    s1_mm = s1_m * 1000.0

    # --- Confidence weight for direct 833 held-piece base ---
    w_833 = 1.0
    if area_833 < 450:
        w_833 *= max(0.25, area_833 / 450.0)
    elif area_833 > 6500:
        w_833 *= max(0.30, 6500.0 / float(area_833))
    if bw_833 > 82:
        w_833 *= max(0.30, 82.0 / float(bw_833))
    if age_833_ms is not None and age_833_ms > 150.0:
        w_833 *= max(0.0, 1.0 - (float(age_833_ms) - 150.0) / 150.0)
    w_833 *= max(0.25, 1.0 - 0.5 * (abs(du83) / max_833_resid_px))
    w_833 = float(np.clip(w_833, 0.0, 1.0))

    # --- Confidence-weighted overhead jaw proxy on orthogonal axis e2 ---
    s2_m = 0.0
    s2_mm = 0.0
    w_ov = 0.0
    ov_used = False
    e1_discrepancy_mm: float | None = None
    if det_ov_pink is not None and "logitech_overhead" in cam_cal.projections:
        des_ov = cam_cal.project(
            "logitech_overhead",
            [
                target[0] + (held_fk[0] - ref_fk[0]),
                target[1] + (held_fk[1] - ref_fk[1]),
                held_fk[2],
            ],
        )
        jaw_ov = np.array([float(det_ov_pink["u"]), float(det_ov_pink["v"])], dtype=np.float64)
        duv_ov = des_ov - jaw_ov
        ov_norm_px = float(np.linalg.norm(duv_ov))
        ov_area = int(det_ov_pink.get("total_area", det_ov_pink.get("area", 400)))
        ov_nblobs = int(det_ov_pink.get("num_blobs", 1))
        if ov_norm_px <= max_ov_resid_px:
            J_ov = cam_cal.jacobian_px_per_m("logitech_overhead", held_fk)[:, :2]
            H_ov = J_ov.T @ J_ov + 1e-4 * np.eye(2)
            dxy_ov = np.linalg.solve(H_ov, J_ov.T @ duv_ov)
            s1_ov_mm = float(np.dot(dxy_ov, e1) * 1000.0)
            s2_m = float(np.dot(dxy_ov, e2))
            s2_mm = s2_m * 1000.0
            e1_discrepancy_mm = abs(s1_ov_mm - s1_mm)

            # Cap trust because overhead observes the jaw sleeve proxy, NOT the piece base!
            w_ov = float(ov_jaw_proxy_max_weight)
            if ov_nblobs > 1:
                w_ov *= 0.65
            if ov_area < 140:
                w_ov *= max(0.25, ov_area / 140.0)
            if age_ov_ms is not None and age_ov_ms > 150.0:
                w_ov *= max(0.0, 1.0 - (float(age_ov_ms) - 150.0) / 150.0)
            # Cross-view consistency gate: if ov jaw disagrees with 833 piece base along e1,
            # jaw-vs-piece slip or jaw-proxy projection bias is active -> shrink w_ov!
            if e1_discrepancy_mm > 2.5:
                w_ov *= float(np.exp(-0.35 * (e1_discrepancy_mm - 2.5)))
            w_ov = float(np.clip(w_ov, 0.0, ov_jaw_proxy_max_weight))
            ov_used = w_ov > 0.05

        diag["cams"]["logitech_overhead"] = {
            "jaw_uv": [round(float(jaw_ov[0]), 1), round(float(jaw_ov[1]), 1)],
            "des_uv": [round(float(des_ov[0]), 1), round(float(des_ov[1]), 1)],
            "duv_px": [round(float(duv_ov[0]), 1), round(float(duv_ov[1]), 1)],
            "gated_in": bool(ov_norm_px <= max_ov_resid_px),
            "area": ov_area,
            "num_blobs": ov_nblobs,
            "age_ms": None if age_ov_ms is None else round(float(age_ov_ms), 1),
            "e1_discrepancy_vs_833_mm": None if e1_discrepancy_mm is None else round(e1_discrepancy_mm, 2),
        }

    diag["s1_mm"] = round(s1_mm, 2)
    diag["s2_mm"] = round(s2_mm, 2)
    diag["w_833"] = round(w_833, 3)
    diag["w_ov"] = round(w_ov, 3)
    diag["ov_used"] = ov_used

    if verify_only:
        diag["servo_state"] = state.snapshot()
        diag["step_mm"] = 0.0
        diag["dxyz_mm"] = [0.0, 0.0, 0.0]
        return np.zeros(3, dtype=np.float64), diag

    # --- Per-axis sign-reversal shrink / stop & measured-response check ---
    axis_events: list[str] = []
    if state.prev_s1_mm is not None and not state.stopped_e1:
        if abs(state.prev_s1_mm) >= reversal_deadband_mm and (s1_mm * state.prev_s1_mm < 0.0):
            state.reversals_e1 += 1
            state.gain_e1 *= 0.5
            axis_events.append(f"e1_sign_reversal_{state.reversals_e1}")
            if state.reversals_e1 >= 2 or abs(s1_mm) >= 0.85 * abs(state.prev_s1_mm):
                state.stopped_e1 = True
                axis_events.append("e1_stopped_after_reversal")
        elif (
            state.prev_cmd_s1_mm is not None
            and abs(state.prev_cmd_s1_mm) >= 1.0
            and abs(s1_mm) >= 0.90 * abs(state.prev_s1_mm)
        ):
            state.gain_e1 *= 0.5
            axis_events.append("e1_weak_response_shrink")

    if ov_used and state.prev_s2_mm is not None and not state.stopped_e2:
        if abs(state.prev_s2_mm) >= reversal_deadband_mm and (s2_mm * state.prev_s2_mm < 0.0):
            state.reversals_e2 += 1
            state.gain_e2 *= 0.5
            axis_events.append(f"e2_sign_reversal_{state.reversals_e2}")
            if state.reversals_e2 >= 2 or abs(s2_mm) >= 0.85 * abs(state.prev_s2_mm):
                state.stopped_e2 = True
                axis_events.append("e2_stopped_after_reversal")
        elif (
            state.prev_cmd_s2_mm is not None
            and abs(state.prev_cmd_s2_mm) >= 1.0
            and abs(s2_mm) >= 0.90 * abs(state.prev_s2_mm)
        ):
            state.gain_e2 *= 0.5
            axis_events.append("e2_weak_response_shrink")

    cmd_s1_m = 0.0 if state.stopped_e1 else (state.gain_e1 * w_833 * s1_m)
    cmd_s2_m = 0.0 if (state.stopped_e2 or not ov_used) else (state.gain_e2 * w_ov * s2_m)
    dxy = cmd_s1_m * e1 + cmd_s2_m * e2
    xy_norm = float(np.linalg.norm(dxy))
    if xy_norm > max_step_m:
        scale = max_step_m / xy_norm
        dxy *= scale
        cmd_s1_m *= scale
        cmd_s2_m *= scale

    state.prev_s1_mm = s1_mm
    state.prev_cmd_s1_mm = cmd_s1_m * 1000.0
    if ov_used:
        state.prev_s2_mm = s2_mm
        state.prev_cmd_s2_mm = cmd_s2_m * 1000.0

    dxyz = np.array([float(dxy[0]), float(dxy[1]), 0.0], dtype=np.float64)
    diag["axis_events"] = axis_events
    diag["servo_state"] = state.snapshot()
    diag["step_mm"] = round(float(np.linalg.norm(dxy) * 1000.0), 2)
    diag["dxyz_mm"] = np.round(dxyz * 1000.0, 2).tolist()
    return dxyz, diag


# --- 5. Pre-Flight Static Scene Fingerprint & Camera/Board Drift Watchdog ----


def _encode_patch_b64(gray_patch: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", gray_patch)
    if not ok:
        raise ValueError("Failed to encode fingerprint patch.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_patch_b64(data_b64: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(data_b64), dtype=np.uint8)
    patch = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if patch is None:
        raise ValueError("Failed to decode fingerprint patch.")
    return patch


def _grad_u8(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    p99 = max(float(np.percentile(mag, 99.0)), 1.0)
    return np.clip(mag / p99 * 255.0, 0.0, 255.0).astype(np.uint8)


def _anchor_specs(h: int, w: int, cam: str) -> list[dict[str, Any]]:
    """Static bench anchor boxes (outside the arm's parked and active sweep silhouettes)."""
    if cam == "logitech_overhead":
        # Unobstructed static high-contrast corners: board left-front AprilTag corner,
        # board left-back corner, and static right-table AprilTag/clamp region (100% clear of arm).
        return [
            {"id": "ov_board_front_left", "group": "board", "x": int(w * 0.295), "y": int(h * 0.48), "w": 130, "h": 120},
            {"id": "ov_board_back_left", "group": "board", "x": int(w * 0.295), "y": int(h * 0.025), "w": 130, "h": 110},
            {"id": "ov_table_far_right", "group": "table", "x": int(w * 0.83), "y": int(h * 0.14), "w": 160, "h": 150},
        ]
    # Side-833: static robot base block (left), front chessboard latch & edge (right-lower)
    return [
        {"id": "s833_robot_base", "group": "base", "x": int(w * 0.08), "y": int(h * 0.50), "w": 220, "h": 180},
        {"id": "s833_board_front_latch", "group": "board", "x": int(w * 0.74), "y": int(h * 0.67), "w": 190, "h": 140},
    ]


def capture_scene_fingerprint(
    ov_bgr: np.ndarray,
    s833_bgr: np.ndarray,
    cal: BenchCameraCalibration,
) -> dict[str, Any]:
    """Capture a compact illumination-invariant static scene fingerprint at calibration time."""
    anchors: dict[str, list[dict[str, Any]]] = {}
    baseline_photometry: dict[str, Any] = {}
    for cam, img in (("logitech_overhead", ov_bgr), ("innomaker_833", s833_bgr)):
        norm, photo = normalize_illumination(img, cam, cal)
        baseline_photometry[cam] = photo
        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
        grad = _grad_u8(gray)
        h, w = gray.shape[:2]
        cam_anchors = []
        for spec in _anchor_specs(h, w, cam):
            x, y, pw, ph = spec["x"], spec["y"], spec["w"], spec["h"]
            x = max(0, min(w - pw, x))
            y = max(0, min(h - ph, y))
            # Store 2x downsampled gradient + zero-mean grayscale patches (~3 KB total per anchor)
            g_small = cv2.resize(grad[y:y + ph, x:x + pw], (pw // 2, ph // 2), interpolation=cv2.INTER_AREA)
            cam_anchors.append(
                {
                    "id": spec["id"],
                    "group": spec["group"],
                    "x": x,
                    "y": y,
                    "w": pw,
                    "h": ph,
                    "scale": 2,
                    "grad_png_b64": _encode_patch_b64(g_small),
                }
            )
        anchors[cam] = cam_anchors

    return {
        "schema": FINGERPRINT_SCHEMA,
        "baseline_photometry": baseline_photometry,
        "anchors": anchors,
    }


def check_scene_drift(
    ov_bgr: np.ndarray | None,
    s833_bgr: np.ndarray | None,
    cal: BenchCameraCalibration,
    fingerprint: Mapping[str, Any] | None = None,
    *,
    max_drift_px: float = 4.0,
    search_pad_px: int = 56,
    min_ncc_score: float = 0.42,
) -> dict[str, Any]:
    """Compare live pre-arm frames against the calibration scene fingerprint.

    Returns a deterministic verdict classifying the bench into:
    - ``GREEN``: cameras and board aligned (< ``max_drift_px``) and lighting nominal.
    - ``LIGHTING_SHIFTED``: geometry aligned (< ``max_drift_px``) while brightness or
      white balance shifted — adaptive perception handles this automatically.
    - ``BOARD_SHIFTED``: table/base anchors held still while chessboard anchors moved.
    - ``CAMERA_SHIFTED``: camera moved (>= ``max_drift_px``) or lost anchor match —
      triggers recalibration sweep recommendation before energizing servos.
    """
    fp = fingerprint if fingerprint is not None else getattr(cal, "scene_fingerprint", None)
    frames = {"logitech_overhead": ov_bgr, "innomaker_833": s833_bgr}
    live_photometry: dict[str, Any] = {}
    lighting_shifted = False
    lighting_notes: list[str] = []

    base_photo_map = (fp.get("baseline_photometry") or {}) if isinstance(fp, Mapping) else {}
    for cam, img in frames.items():
        if img is None:
            continue
        photo = estimate_board_photometry(img, cam, cal)
        live_photometry[cam] = photo
        base_p = base_photo_map.get(cam) if isinstance(base_photo_map, Mapping) else None
        base_exp = float(base_p.get("exposure_ratio", 1.0)) if isinstance(base_p, Mapping) else 1.0
        base_wb = float(base_p.get("wb_rb_ratio_vs_ref", 1.0)) if isinstance(base_p, Mapping) else 1.0
        exp_r = float(photo["exposure_ratio"]) / max(base_exp, 1e-6)
        wb_r = float(photo["wb_rb_ratio_vs_ref"]) / max(base_wb, 1e-6)
        if not photo["synthetic_flat"]:
            if exp_r < 0.80 or exp_r > 1.25:
                lighting_shifted = True
                lighting_notes.append(f"{cam}: exposure {exp_r:.2f}x")
            if wb_r < 0.85 or wb_r > 1.18:
                lighting_shifted = True
                lighting_notes.append(f"{cam}: wb_rb {wb_r:.2f}x")

    if not fp or not isinstance(fp, Mapping) or "anchors" not in fp:
        return {
            "schema": VISION_ADAPT_SCHEMA,
            "status": "LIGHTING_SHIFTED" if lighting_shifted else "NO_FINGERPRINT",
            "ok_to_proceed": True,
            "recalibration_recommended": False,
            "lighting_shifted": lighting_shifted,
            "lighting_notes": lighting_notes,
            "photometry": live_photometry,
            "cameras": {},
            "note": "No baseline scene fingerprint stored in calibration; photometry adapted only.",
        }

    cam_reports: dict[str, Any] = {}
    any_camera_shifted = False
    any_board_only_shifted = False

    for cam, img in frames.items():
        if img is None or cam not in fp["anchors"]:
            continue
        norm, _ = normalize_illumination(img, cam, cal, photometry=live_photometry.get(cam))
        grad_full = _grad_u8(cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY))
        h, w = grad_full.shape[:2]
        grad_half = cv2.resize(grad_full, (w // 2, h // 2), interpolation=cv2.INTER_AREA)

        anchor_results = []
        board_drifts: list[float] = []
        static_drifts: list[float] = []
        for anc in fp["anchors"][cam]:
            scale = int(anc.get("scale", 2))
            tmpl = _decode_patch_b64(anc["grad_png_b64"])
            th, tw = tmpl.shape[:2]
            x0 = int(anc["x"]) // scale
            y0 = int(anc["y"]) // scale
            pad = int(search_pad_px) // scale
            sx0 = max(0, x0 - pad)
            sy0 = max(0, y0 - pad)
            sx1 = min(grad_half.shape[1], x0 + tw + pad)
            sy1 = min(grad_half.shape[0], y0 + th + pad)
            search = grad_half[sy0:sy1, sx0:sx1]
            if search.shape[0] < th or search.shape[1] < tw:
                continue
            res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            # Sub-pixel parabolic peak refinement in 3x3 neighborhood
            mx, my = int(max_loc[0]), int(max_loc[1])
            sub_x, sub_y = float(mx), float(my)
            if 0 < mx < res.shape[1] - 1:
                denom = float(res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1])
                if abs(denom) > 1e-6:
                    sub_x += float(np.clip(0.5 * (res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
            if 0 < my < res.shape[0] - 1:
                denom = float(res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx])
                if abs(denom) > 1e-6:
                    sub_y += float(np.clip(0.5 * (res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))

            dx_px = ((sx0 + sub_x) - x0) * scale
            dy_px = ((sy0 + sub_y) - y0) * scale
            drift_px = float(math.hypot(dx_px, dy_px))
            matched = float(max_val) >= float(min_ncc_score)
            anchor_results.append(
                {
                    "id": anc["id"],
                    "group": anc["group"],
                    "dx_px": round(dx_px, 2),
                    "dy_px": round(dy_px, 2),
                    "drift_px": round(drift_px, 2),
                    "ncc_score": round(float(max_val), 3),
                    "matched": matched,
                }
            )
            if not matched:
                any_camera_shifted = True
            elif anc["group"] == "board":
                board_drifts.append(drift_px)
            else:
                static_drifts.append(drift_px)

        max_all = max((a["drift_px"] for a in anchor_results), default=0.0)
        max_board = max(board_drifts, default=0.0)
        max_static = max(static_drifts, default=0.0)
        cam_shifted = any(not a["matched"] for a in anchor_results) or max_static >= max_drift_px
        board_only = (not cam_shifted) and (max_board >= max_drift_px)
        if cam_shifted:
            any_camera_shifted = True
        elif board_only:
            any_board_only_shifted = True

        cam_reports[cam] = {
            "max_drift_px": round(max_all, 2),
            "max_board_drift_px": round(max_board, 2),
            "max_static_drift_px": round(max_static, 2),
            "camera_shifted": bool(cam_shifted),
            "board_only_shifted": bool(board_only),
            "anchors": anchor_results,
        }

    if any_camera_shifted:
        status = "CAMERA_SHIFTED"
        ok_to_proceed = False
        recal = True
        action = "Camera moved or lost anchor lock; run 10-point calibration sweep before picking."
    elif any_board_only_shifted:
        status = "BOARD_SHIFTED"
        ok_to_proceed = False
        recal = False
        action = "Chessboard shifted while cameras stayed fixed; re-localize board squares or re-seat board."
    elif lighting_shifted:
        status = "LIGHTING_SHIFTED"
        ok_to_proceed = True
        recal = False
        action = "Lighting/white-balance shifted; adaptive photometry active — safe to proceed."
    else:
        status = "GREEN"
        ok_to_proceed = True
        recal = False
        action = "Cameras, board, and lighting nominal."

    return {
        "schema": VISION_ADAPT_SCHEMA,
        "status": status,
        "ok_to_proceed": ok_to_proceed,
        "recalibration_recommended": recal,
        "lighting_shifted": lighting_shifted,
        "lighting_notes": lighting_notes,
        "max_drift_px_threshold": float(max_drift_px),
        "photometry": live_photometry,
        "cameras": cam_reports,
        "recommended_action": action,
    }
