"""Serial-blocked forensic audit of Runs 11-13 (and Run 9 cross-check).

Measures from saved synchronized dual-camera footage and 20 Hz telemetry:
1. Coordinate frames, board-grid vs world-frame scale, and scorer independence.
2. Requested vs actually-applied pre_place trims (checking B1 1.41 mm < 1.5 mm).
3. Stage-by-stage piece-base tracking across pre_place -> trim -> lower_to_place ->
   release_open -> retreat_up -> park_rest (separating jaw-proxy bias, descent motion,
   release kick, and settling).
4. Independent painted-grid base-contact metrology in overhead (base rim vs biased
   whole-body centroid) cross-checked against innomaker_833 base contact.
5. Static settled measurement noise floor (multi-frame jitter) and camera latency.
6. Collateral motion of standing neighbor pawns.
7. Preserves all misses and ambiguous detections explicitly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import serial

serial.Serial.open = lambda *_a, **_k: (_ for _ in ()).throw(
    AssertionError("Offline forensic audit only; serial access is forbidden.")
)

import cv2
import numpy as np

from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    RobotKinematics,
    _orient_camera_frame,
    extract_frame_nearest_host_s,
)
from sim2claw.bench_vision_adapt import (
    detect_held_pawn_base_adaptive,
    detect_pink_jaw_adaptive,
    fit_chessboard_grid_from_overhead,
    normalize_illumination,
    square_to_xyz_m,
)


def _read_static_frames(cam_dir: Path, start_host_s: float, max_frames: int = 15) -> list[tuple[float, np.ndarray]]:
    """Read up to max_frames settled frames from cam_dir/video.mov with host_monotonic_s >= start_host_s."""
    idx_path = cam_dir / "frames.jsonl"
    vid_path = cam_dir / "video.mov"
    if not idx_path.exists() or not vid_path.exists():
        return []
    picks: list[tuple[int, float]] = []
    for line in idx_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        hs = float(row["host_monotonic_s"])
        if hs >= start_host_s:
            picks.append((int(row["frame"]), hs))
    if not picks:
        return []
    picks = picks[-max_frames:]
    cap = cv2.VideoCapture(str(vid_path))
    out: list[tuple[float, np.ndarray]] = []
    for fidx, hs in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if ok and frame is not None:
            out.append((hs, frame))
    cap.release()
    return out


def _measure_standing_pawn_ov_independent(
    ov_bgr: np.ndarray,
    H_board_to_ov: np.ndarray,
    H_ov_to_board: np.ndarray,
    sq: str,
    *,
    pitch_mm_file: float,
    pitch_mm_rank: float,
    cal: BenchCameraCalibration,
) -> dict:
    """Measure standing pawn in overhead TWO ways:
    1) Old whole-silhouette centroid intersected at Z = board + 12 mm (to audit old bias)
    2) Independent board-plane BASE-CONTACT rim (bottom-edge circle fit at Z = board_top_z_m,
       projected through pure image-fitted H_ov_to_board — ZERO robot FK / P_ov dependency!).
    """
    # H_board_to_ov uses (d_file = ord(sq[0]) - ord('C'), d_rank = int(sq[1]) - 2) with C2 = (0, 0)!
    f_idx = float(ord(sq[0].upper()) - ord("C"))
    r_idx = float(int(sq[1]) - 2)
    # Square center in board grid coordinates (d_file, d_rank)
    sq_pt = np.array([[[f_idx, r_idx]]], dtype=np.float64)
    uv_sq = cv2.perspectiveTransform(sq_pt, H_board_to_ov)[0, 0]
    u0, v0 = int(round(uv_sq[0])), int(round(uv_sq[1]))

    # Local crop around painted square center (within +/- 58 px ~ +/- 0.72 square)
    pad = 58
    x0, y0 = max(0, u0 - pad), max(0, v0 - pad)
    x1, y1 = min(ov_bgr.shape[1], u0 + pad), min(ov_bgr.shape[0], v0 + pad)
    crop = ov_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Adaptive dark threshold relative to local square background (p80 in crop)
    bg_p80 = float(np.percentile(gray, 80))
    thr = min(92.0, max(58.0, bg_p80 * 0.52))
    mask = (gray < thr).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 300 or area > 8500:
            continue
        cu = float(centroids[i][0]) + x0
        cv_y = float(centroids[i][1]) + y0
        dist = math.hypot(cu - uv_sq[0], cv_y - uv_sq[1])
        cands.append((dist, i, area, cu, cv_y))
    if not cands:
        return {"status": "miss", "sq": sq, "uv_sq": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)]}

    cands.sort(key=lambda x: x[0])
    dist, best_i, area, cu_all, cv_all = cands[0]
    ambiguous = len(cands) > 1 and cands[1][0] < 48.0
    if dist > 48.0:
        return {"status": "miss_out_of_square", "sq": sq, "nearest_dist_px": round(dist, 2)}

    ys, xs = np.where(labels == best_i)
    xs_f = xs.astype(np.float64) + x0
    ys_f = ys.astype(np.float64) + y0

    # --- Base-contact rim estimation in overhead ---
    # Camera looks from south (+Y, bottom of image) toward north (-Y, top of image) at ~38-45 deg.
    # Therefore:
    # - The pawn's 3D head projects UP (smaller v, -Y) from its board contact foot!
    # - The circular base touches Z = board_top_z_m. Its FRONT semicircle forms the bottom-most
    #   arc of the silhouette (ys near y_max), and its widest horizontal chord near the base
    #   defines the base diameter D_px!
    v_bot = float(ys_f.max())
    # Measure horizontal width across the lower 35% of the silhouette (base skirt, below tapered neck)
    v_top = float(ys_f.min())
    sil_h = max(1.0, v_bot - v_top)
    lower_rows = []
    for vy in range(int(round(v_bot)) - int(max(12, sil_h * 0.38)), int(round(v_bot)) + 1):
        row_xs = xs_f[np.abs(ys_f - vy) < 0.5]
        if len(row_xs) >= 8:
            lower_rows.append((float(vy), float(row_xs.min()), float(row_xs.max()), float(row_xs.max() - row_xs.min())))
    if not lower_rows:
        return {"status": "ambiguous_base_rows", "sq": sq, "area": area}

    # Widest chord in lower skirt = circular base diameter in pixels
    widest = max(lower_rows, key=lambda r: r[3])
    v_widest, x_left_w, x_right_w, diam_u_px = widest
    u_base_mid = 0.5 * (x_left_w + x_right_w)

    # Also compute exact local board-plane aspect ratio (dv/d_rank vs du/d_file) at this square
    # so a true circle of diameter D_mm on Z = board_top_z_m has known pixel semi-axes (ru_px, rv_px)!
    p_c = cv2.perspectiveTransform(np.array([[[float(f_idx), float(r_idx)]]], dtype=np.float64), H_board_to_ov)[0, 0]
    p_df = cv2.perspectiveTransform(np.array([[[float(f_idx) + 0.5, float(r_idx)]]], dtype=np.float64), H_board_to_ov)[0, 0]
    p_dr = cv2.perspectiveTransform(np.array([[[float(f_idx), float(r_idx) + 0.5]]], dtype=np.float64), H_board_to_ov)[0, 0]
    px_per_mm_file = float(np.linalg.norm(p_df - p_c)) / (0.5 * pitch_mm_file)
    px_per_mm_rank = float(np.linalg.norm(p_dr - p_c)) / (0.5 * pitch_mm_rank)
    aspect_v_over_u = px_per_mm_rank / max(px_per_mm_file, 1e-6)

    # Method A (chord center): widest base chord midpoint (u_base_mid, v_widest)
    # Method B (front-rim circle back-offset): bottom-most contact pixels sit at v_bot = v_center + rv_px,
    # where rv_px = (0.5 * diam_u_px) * aspect_v_over_u!
    ru_px = 0.5 * diam_u_px
    rv_px = ru_px * aspect_v_over_u
    # Refine u_front from bottom arc (within 0.65 * rv_px of v_bot)
    bot_arc = ys_f >= (v_bot - max(4.0, 0.70 * rv_px))
    u_bot_arc = float(np.mean(xs_f[bot_arc]))
    # Fit exact circle on board-plane coords (mapped via H_ov_to_board!) to the front-rim boundary points!
    # Extract bottom/side boundary pixels of lower skirt (bottom pixel for each u + left/right edges)
    rim_uv = []
    for vy, xl, xr, w_row in lower_rows:
        if vy >= v_widest - 2.0:
            rim_uv.append([xl, vy])
            rim_uv.append([xr, vy])
    for ux in np.unique(xs_f[bot_arc]):
        col_ys = ys_f[(xs_f == ux) & bot_arc]
        if len(col_ys) > 0:
            rim_uv.append([float(ux), float(col_ys.max())])
    rim_uv_arr = np.array(rim_uv, dtype=np.float64).reshape(-1, 1, 2)
    rim_fr = cv2.perspectiveTransform(rim_uv_arr, H_ov_to_board).reshape(-1, 2)
    # Convert board-grid (df, dr) around square center to metric board-plane mm!
    rim_mm = np.column_stack([
        (rim_fr[:, 0] - f_idx) * pitch_mm_file,
        (rim_fr[:, 1] - r_idx) * pitch_mm_rank,
    ])
    # Algebraic / Gauss-Newton circle fit to front semicircle with known physical pawn base radius prior check
    # Minimize sum((sqrt((x-cx)^2 + (y-cy)^2) - r)^2)
    u_rim_est = 0.5 * (u_base_mid + u_bot_arc)
    v_rim_est = v_bot - rv_px
    fr_init = cv2.perspectiveTransform(np.array([[[u_rim_est, v_rim_est]]], dtype=np.float64), H_ov_to_board)[0, 0]
    cx_mm = float((fr_init[0] - f_idx) * pitch_mm_file)
    cy_mm = float((fr_init[1] - r_idx) * pitch_mm_rank)
    r_mm = float(ru_px / max(px_per_mm_file, 1e-6))
    for _ in range(12):
        dx = rim_mm[:, 0] - cx_mm
        dy = rim_mm[:, 1] - cy_mm
        di = np.maximum(np.hypot(dx, dy), 1e-6)
        res = di - r_mm
        J = np.column_stack([-dx / di, -dy / di, -np.ones_like(di)])
        try:
            step = -np.linalg.lstsq(J, res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        cx_mm += float(step[0])
        cy_mm += float(step[1])
        r_mm = float(np.clip(r_mm + float(step[2]), 6.0, 18.0))
        if float(np.linalg.norm(step)) < 1e-4:
            break
    rim_fit_rmse_mm = float(np.sqrt(np.mean((np.hypot(rim_mm[:, 0] - cx_mm, rim_mm[:, 1] - cy_mm) - r_mm) ** 2)))

    # Project fitted base center back to image UV AND convert board-frame (df, dr) -> world-frame (dx, dy)!
    fr_base = np.array([[[f_idx + cx_mm / pitch_mm_file, r_idx + cy_mm / pitch_mm_rank]]], dtype=np.float64)
    uv_base_fit = cv2.perspectiveTransform(fr_base, H_board_to_ov)[0, 0]

    # Also compute pure Method B (v_bot - rv_px) in board-frame mm
    fr_b = cv2.perspectiveTransform(np.array([[[u_rim_est, v_rim_est]]], dtype=np.float64), H_ov_to_board)[0, 0]
    df_b_mm = float((fr_b[0] - f_idx) * pitch_mm_file)
    dr_b_mm = float((fr_b[1] - r_idx) * pitch_mm_rank)

    # Also compute OLD whole-silhouette centroid in board-frame mm & world-frame mm (for direct audit!)
    fr_old = cv2.perspectiveTransform(np.array([[[cu_all, cv_all]]], dtype=np.float64), H_ov_to_board)[0, 0]
    df_old_mm = float((fr_old[0] - f_idx) * pitch_mm_file)
    dr_old_mm = float((fr_old[1] - r_idx) * pitch_mm_rank)
    # World-frame delta via calibrated board plane (for comparing against robot X/Y trims!)
    xyz_sq = square_to_xyz_m(sq, cal=cal, height_above_board_m=0.0)
    xyz_base_world = cal.intersect_board("logitech_overhead", uv_base_fit, height_above_board_m=0.0)
    xyz_old_world = cal.intersect_board("logitech_overhead", [cu_all, cv_all], height_above_board_m=0.012)
    xyz_b_world = cal.intersect_board("logitech_overhead", [u_rim_est, v_rim_est], height_above_board_m=0.0)

    return {
        "status": "ambiguous_neighbor" if ambiguous else "ok",
        "sq": sq,
        "area_px": area,
        "uv_sq": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)],
        "uv_old_centroid": [round(cu_all, 2), round(cv_all, 2)],
        "uv_base_circle_fit": [round(float(uv_base_fit[0]), 2), round(float(uv_base_fit[1]), 2)],
        "uv_base_bot_offset": [round(float(u_rim_est), 2), round(float(v_rim_est), 2)],
        "base_diam_px": round(float(diam_u_px), 2),
        "base_radius_fit_mm": round(float(r_mm), 2),
        "rim_fit_rmse_mm": round(float(rim_fit_rmse_mm), 3),
        "px_per_mm_file": round(px_per_mm_file, 3),
        "px_per_mm_rank": round(px_per_mm_rank, 3),
        # Independent painted-grid coordinates (+file = toward higher letter, +rank = toward rank 8)
        "board_base_fit_df_dr_mm": [round(cx_mm, 2), round(cy_mm, 2)],
        "board_base_fit_radial_mm": round(math.hypot(cx_mm, cy_mm), 2),
        "board_bot_offset_df_dr_mm": [round(df_b_mm, 2), round(dr_b_mm, 2)],
        "board_bot_offset_radial_mm": round(math.hypot(df_b_mm, dr_b_mm), 2),
        "board_old_centroid_df_dr_mm": [round(df_old_mm, 2), round(dr_old_mm, 2)],
        # Robot world coordinates (+X, +Y in meters -> mm)
        "world_base_fit_dx_dy_mm": [
            round(float((xyz_base_world[0] - xyz_sq[0]) * 1000.0), 2),
            round(float((xyz_base_world[1] - xyz_sq[1]) * 1000.0), 2),
        ],
        "world_base_fit_radial_mm": round(float(np.linalg.norm((xyz_base_world - xyz_sq)[:2]) * 1000.0), 2),
        "world_bot_offset_dx_dy_mm": [
            round(float((xyz_b_world[0] - xyz_sq[0]) * 1000.0), 2),
            round(float((xyz_b_world[1] - xyz_sq[1]) * 1000.0), 2),
        ],
        "world_old_centroid_z12_dx_dy_mm": [
            round(float((xyz_old_world[0] - xyz_sq[0]) * 1000.0), 2),
            round(float((xyz_old_world[1] - xyz_sq[1]) * 1000.0), 2),
        ],
    }


def _measure_standing_pawn_833_base(
    s8_bgr: np.ndarray,
    cal: BenchCameraCalibration,
    sq: str,
    *,
    bg_bgr: np.ndarray | None = None,
) -> dict:
    """Cross-check settled piece base in innomaker_833 along 833's horizontal axis e1."""
    xyz_sq = square_to_xyz_m(sq, cal=cal, height_above_board_m=0.0)
    uv_sq = cal.project("innomaker_833", xyz_sq)
    u0, v0 = int(round(uv_sq[0])), int(round(uv_sq[1]))
    norm, _ = normalize_illumination(s8_bgr, "innomaker_833", cal)
    lab = cv2.cvtColor(norm, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)

    # Crop tightly around expected standing base (v_sq is board top; pawn body spans v_sq-120..v_sq+8)
    x0, x1 = max(0, u0 - 75), min(norm.shape[1], u0 + 75)
    y0, y1 = max(0, v0 - 125), min(norm.shape[0], v0 + 12)
    sub_L = L[y0:y1, x0:x1]
    # Dark pawn vs neutral gray wall (L~180): L < 95 cleanly isolates dark pawn body above wood rail
    mask = (sub_L < 95.0).astype(np.uint8) * 255
    # Clip below board top v0 + 4 so front wood rail never merges!
    clip_y = min(mask.shape[0], max(0, (v0 + 4) - y0))
    mask[clip_y:, :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 400 or area > 14000:
            continue
        ys, xs = np.where(labels == i)
        # Bottom base slice: lowest 18 pixels of pawn body
        v_bot = float(ys.max())
        u_base = float(np.mean(xs[ys >= v_bot - 14])) + x0
        v_base = v_bot + y0
        cands.append((abs(u_base - uv_sq[0]), i, area, u_base, v_base, int(stats[i, cv2.CC_STAT_WIDTH])))
    if not cands:
        return {"status": "miss", "sq": sq, "uv_sq_833": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)]}
    cands.sort(key=lambda x: x[0])
    du_abs, _, area, u_base, v_base, bw = cands[0]
    ambiguous = bw > 82 or (len(cands) > 1 and cands[1][0] < 45.0)
    J83 = cal.jacobian_px_per_m("innomaker_833", xyz_sq)[0, :2]
    j_norm = float(np.linalg.norm(J83))
    e1 = J83 / max(j_norm, 1e-9)
    du_px = float(u_base - uv_sq[0])
    s1_mm = float(du_px / max(j_norm, 1e-9) * 1000.0)
    return {
        "status": "ambiguous_merged_or_crowded" if ambiguous else "ok",
        "sq": sq,
        "area_px": area,
        "width_px": bw,
        "uv_sq_833": [round(float(uv_sq[0]), 2), round(float(uv_sq[1]), 2)],
        "uv_base_833": [round(u_base, 2), round(v_base, 2)],
        "du_px": round(du_px, 2),
        "dv_px": round(float(v_base - uv_sq[1]), 2),
        "e1_world_unit": [round(float(e1[0]), 4), round(float(e1[1]), 4)],
        "px_per_mm_e1": round(j_norm / 1000.0, 3),
        "signed_e1_mm": round(s1_mm, 2),
    }


def main() -> int:
    base_dir = Path("runs/qualification/c2-pawn-dec13/neon-ready-to-run")
    out_dir = base_dir / "precision_audit_dec14"
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_day = BenchCameraCalibration.load(Path("runs/sync-button/calibration/bench_cameras_v1.json"))
    kin = RobotKinematics()

    # 1. Check board coordinate frame & physical square pitch from daylight calibration
    c2_0 = square_to_xyz_m("C2", cal=cal_day, height_above_board_m=0.0)
    d2_0 = square_to_xyz_m("D2", cal=cal_day, height_above_board_m=0.0)
    c1_0 = square_to_xyz_m("C1", cal=cal_day, height_above_board_m=0.0)
    file_vec = (d2_0 - c2_0)[:2] * 1000.0
    rank_vec = (c2_0 - c1_0)[:2] * 1000.0
    pitch_file_mm = float(np.linalg.norm(file_vec))
    pitch_rank_mm = float(np.linalg.norm(rank_vec))
    ortho_deg = float(np.degrees(np.arccos(np.clip(np.dot(file_vec, rank_vec) / (pitch_file_mm * pitch_rank_mm), -1.0, 1.0))))

    # Also check canonical square pitch (39.73 mm physical board square size from Run 2/4/5b)
    canonical_sq_mm = 39.73
    frame_audit = {
        "file_step_C2_to_D2_world_mm": [round(float(file_vec[0]), 3), round(float(file_vec[1]), 3)],
        "rank_step_C1_to_C2_world_mm": [round(float(rank_vec[0]), 3), round(float(rank_vec[1]), 3)],
        "cal_day_pitch_file_mm": round(pitch_file_mm, 3),
        "cal_day_pitch_rank_mm": round(pitch_rank_mm, 3),
        "canonical_physical_square_mm": canonical_sq_mm,
        "cal_day_scale_vs_canonical_pct": {
            "file_pct": round((pitch_file_mm / canonical_sq_mm - 1.0) * 100.0, 2),
            "rank_pct": round((pitch_rank_mm / canonical_sq_mm - 1.0) * 100.0, 2),
        },
        "board_axes_angle_deg": round(ortho_deg, 2),
        "jacobians_px_per_mm": {},
    }
    # Use canonical physical square size (39.73 mm) for truly independent board-plane mm scoring!
    pitch_file_mm = canonical_sq_mm
    pitch_rank_mm = canonical_sq_mm
    for sq in ("C2", "D1", "B1", "C1"):
        p = square_to_xyz_m(sq, cal=cal_day, height_above_board_m=0.0)
        Jov = cal_day.jacobian_px_per_m("logitech_overhead", p)[:, :2] / 1000.0
        J83 = cal_day.jacobian_px_per_m("innomaker_833", p)[:, :2] / 1000.0
        frame_audit["jacobians_px_per_mm"][sq] = {
            "ov_J_2x2": np.round(Jov, 3).tolist(),
            "ov_sv_px_per_mm": [round(float(x), 3) for x in np.linalg.svd(Jov, compute_uv=False)],
            "s833_du_dxy": np.round(J83[0], 3).tolist(),
            "s833_px_per_mm_e1": round(float(np.linalg.norm(J83[0])), 3),
            "s833_e1_unit_world": np.round(J83[0] / np.linalg.norm(J83[0]), 4).tolist(),
        }

    # 2. Audit Runs 11, 12, 13 (same daylight calibration!)
    run_specs = [
        ("Run11_C1_to_C2", base_dir / "live_run11_c1_to_c2", "C1", "C2", ["D2", "B2", "A3"]),
        ("Run12_D2_to_D1", base_dir / "live_run12_d2_to_d1", "D2", "D1", ["C2", "B2", "A3"]),
        ("Run13_B2_to_B1", base_dir / "live_run13_b2_to_b1", "B2", "B1", ["C2", "D1", "A3"]),
    ]

    run_audits = []
    overlay_panels = []
    for label, rdir, src_sq, dst_sq, neighbors in run_specs:
        rec = json.loads((rdir / "receipt.json").read_text())
        telem = [json.loads(l) for l in (rdir / "telemetry.jsonl").read_text().splitlines() if l.strip()]
        bundle = Path(rec["camera_bundle"])

        # Fit FRESH independent painted-grid homography directly on the settled end overhead frame!
        hs_start = float(telem[0]["host_monotonic_s"])
        hs_end = float(telem[-1]["host_monotonic_s"])
        ov_start, _, dt_s = extract_frame_nearest_host_s(bundle / "logitech_overhead", hs_start)
        ov_start = _orient_camera_frame("logitech_overhead", ov_start)
        s8_start, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_833", hs_start)
        s8_start = _orient_camera_frame("innomaker_833", s8_start)
        ov_end, _, dt_e = extract_frame_nearest_host_s(bundle / "logitech_overhead", hs_end)
        ov_end = _orient_camera_frame("logitech_overhead", ov_end)
        s8_end, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_833", hs_end)
        s8_end = _orient_camera_frame("innomaker_833", s8_end)

        # Independent homography fitted directly to THIS image's painted board corners (no P_ov/FK!)
        grid_indep = fit_chessboard_grid_from_overhead(ov_end, cal_day)
        assert grid_indep is not None
        H_b2o = np.asarray(grid_indep["H_board_to_ov"], dtype=np.float64)
        H_o2b = np.asarray(grid_indep["H_ov_to_board"], dtype=np.float64)

        # A. Requested vs Applied Trims audit!
        pp_events = [e for e in rec.get("servo_events", []) if e.get("mode") == "pre_place_held_pawn"]
        tol_mm = 1.5  # baseline pre_place_servo_tol_mm
        trim_audit = []
        req_total = np.zeros(2)
        app_total = np.zeros(2)
        for ev in pp_events:
            it = int(ev.get("iter", 0))
            dxy = np.asarray(ev.get("dxyz_mm", [0.0, 0.0])[:2], dtype=np.float64)
            step_mm = float(ev.get("step_mm", 0.0))
            trim_phase = f"pre_place_trim_i{it}"
            has_trim_motion = any(str(r["phase"]).startswith(trim_phase) for r in telem)
            req_total += dxy
            if has_trim_motion:
                app_total += dxy
            # Also check actual FK displacement across pre_place_trim_i{it} if executed!
            fk_delta_mm = None
            if has_trim_motion:
                rows_p = [r for r in telem if str(r["phase"]).startswith(trim_phase)]
                # Compare pre_place_settle_i{it} end vs pre_place_trim_i{it} end
                rows_prev = [r for r in telem if str(r["phase"]).startswith(f"pre_place_settle_i{it}")]
                if rows_prev and rows_p:
                    q0 = rows_prev[-1]["measured_deg"][:5] + [17.5]
                    q1 = rows_p[-1]["measured_deg"][:5] + [17.5]
                    fk0 = 0.5 * (np.asarray(kin.fk(q0)["fixed_tip_xyz_m"]) + np.asarray(kin.fk(q0)["moving_tip_xyz_m"]))
                    fk1 = 0.5 * (np.asarray(kin.fk(q1)["fixed_tip_xyz_m"]) + np.asarray(kin.fk(q1)["moving_tip_xyz_m"]))
                    fk_delta_mm = np.round((fk1 - fk0)[:2] * 1000.0, 2).tolist()
            trim_audit.append({
                "iter": it,
                "requested_dxy_mm": np.round(dxy, 2).tolist(),
                "requested_step_mm": round(step_mm, 2),
                "s1_mm": ev.get("s1_mm"),
                "s2_mm": ev.get("s2_mm"),
                "applied_in_telemetry": has_trim_motion,
                "blocked_by_tol_1p5mm": (not has_trim_motion) and (step_mm < tol_mm),
                "measured_fk_dxy_mm": fk_delta_mm,
            })

        # B. Stage-by-stage piece base tracking in innomaker_833 across pre_place -> lower -> release -> retreat -> park!
        xyz_dst = square_to_xyz_m(dst_sq, cal=cal_day, height_above_board_m=0.0)
        uv_dst_83 = cal_day.project("innomaker_833", xyz_dst)
        J83_dst = cal_day.jacobian_px_per_m("innomaker_833", xyz_dst)[0, :2]
        j83_norm = float(np.linalg.norm(J83_dst))

        stage_phases = [
            "pre_place_hold",
            "pre_place_settle_i0_hold",
            "pre_place_trim_i0_hold",
            "pre_place_settle_i1_hold",
            "pre_place_trim_i1_hold",
            "lower_to_place_hold",
            "release_open_hold",
            "retreat_up_hold",
            "park_goal_align_hold",
        ]
        stage_trace = []
        for sph in stage_phases:
            srows = [r for r in telem if str(r["phase"]) == sph]
            if not srows:
                continue
            row = srows[-1]
            hs = float(row["host_monotonic_s"])
            f83, ts83, _idx83 = extract_frame_nearest_host_s(bundle / "innomaker_833", hs)
            fov, tsov, _idxov = extract_frame_nearest_host_s(bundle / "logitech_overhead", hs)
            lag83_s = (hs - ts83) if ts83 is not None else None
            lagov_s = (hs - tsov) if tsov is not None else None
            f83 = _orient_camera_frame("innomaker_833", f83)
            fov = _orient_camera_frame("logitech_overhead", fov)

            fk_m = kin.fk(row["measured_deg"])
            mid_m = 0.5 * (np.asarray(fk_m["fixed_tip_xyz_m"]) + np.asarray(fk_m["moving_tip_xyz_m"]))
            fk_ref = kin.fk(row["measured_deg"][:5] + [17.5])
            ref_m = 0.5 * (np.asarray(fk_ref["fixed_tip_xyz_m"]) + np.asarray(fk_ref["moving_tip_xyz_m"]))

            if sph in ("retreat_up_hold", "park_goal_align_hold"):
                det_b = _measure_standing_pawn_833_base(f83, cal_day, dst_sq)
                u_meas = det_b.get("uv_base_833", [None, None])[0]
                v_meas = det_b.get("uv_base_833", [None, None])[1]
                st_det = det_b.get("status")
            else:
                # Track hanging/touching pawn base with detect_held_pawn_base_adaptive
                est_z = max(cal_day.board_top_z_m, float(mid_m[2] - 0.008))
                pred_uv = cal_day.project("innomaker_833", [ref_m[0], ref_m[1], est_z])
                det_h = detect_held_pawn_base_adaptive(
                    f83, "innomaker_833", cal_day,
                    roi_center=(float(pred_uv[0]), float(pred_uv[1])),
                    bg_bgr=s8_start,
                    roi_radius_px=125,
                    piece_color="dark",
                )
                u_meas = det_h["u"] if det_h else None
                v_meas = det_h["v"] if det_h else None
                st_det = "ok" if det_h else "miss"

            # Convert u_meas to signed e1 mm relative to painted dst square at same z_base!
            e1_err_mm = None
            z_base_above_mm = None
            if u_meas is not None and v_meas is not None:
                # Solve z_base from v_meas
                zb = float(cal_day.board_top_z_m)
                for _ in range(5):
                    uvz = cal_day.project("innomaker_833", [xyz_dst[0], xyz_dst[1], zb])
                    Jz = cal_day.jacobian_px_per_m("innomaker_833", [xyz_dst[0], xyz_dst[1], zb])
                    zb += (float(v_meas) - float(uvz[1])) / float(Jz[1, 2])
                z_base_above_mm = round((zb - cal_day.board_top_z_m) * 1000.0, 2)
                des_u = float(cal_day.project("innomaker_833", [xyz_dst[0], xyz_dst[1], zb])[0])
                e1_err_mm = round((float(u_meas) - des_u) / j83_norm * 1000.0, 2)

            # Check overhead pink jaw error too during pre_place / lower
            ov_jaw_err_px = None
            if sph.startswith("pre_place") or sph == "lower_to_place_hold":
                pred_ov = cal_day.project("logitech_overhead", mid_m)
                det_ov = detect_pink_jaw_adaptive(
                    fov, "logitech_overhead", cal_day,
                    roi_center=(float(pred_ov[0]), float(pred_ov[1])),
                    roi_radius_px=60, min_area=80, bg_bgr=ov_start, single_tip=True,
                )
                if det_ov is not None:
                    des_ov = cal_day.project("logitech_overhead", [xyz_dst[0] + (mid_m[0] - ref_m[0]), xyz_dst[1] + (mid_m[1] - ref_m[1]), mid_m[2]])
                    ov_jaw_err_px = [round(float(det_ov["u"] - des_ov[0]), 2), round(float(det_ov["v"] - des_ov[1]), 2)]

            stage_trace.append({
                "phase": sph,
                "grip_pct": round(float(row["measured_deg"][5]), 2),
                "mid_fk_above_board_mm": round((float(mid_m[2]) - cal_day.board_top_z_m) * 1000.0, 2),
                "ref_fk_minus_dst_xy_mm": np.round((ref_m - xyz_dst)[:2] * 1000.0, 2).tolist(),
                "cam833_lag_ms": round(abs(float(lag83_s)) * 1000.0, 1) if lag83_s is not None else None,
                "camov_lag_ms": round(abs(float(lagov_s)) * 1000.0, 1) if lagov_s is not None else None,
                "det_833_status": st_det,
                "base_833_uv": [round(float(u_meas), 2), round(float(v_meas), 2)] if u_meas is not None else None,
                "z_base_above_board_mm": z_base_above_mm,
                "signed_e1_mm": e1_err_mm,
                "ov_jaw_minus_des_px": ov_jaw_err_px,
            })

        # C. Independent settled base-contact measurement after clearance (park_rest)
        ov_settled = _measure_standing_pawn_ov_independent(
            ov_end, H_b2o, H_o2b, dst_sq,
            pitch_mm_file=pitch_file_mm, pitch_mm_rank=pitch_rank_mm, cal=cal_day,
        )
        s8_settled = _measure_standing_pawn_833_base(s8_end, cal_day, dst_sq)

        # Cross-check: project overhead base-circle-fit world delta onto 833's axis e1!
        e1_vec = np.asarray(frame_audit["jacobians_px_per_mm"][dst_sq]["s833_e1_unit_world"], dtype=np.float64)
        ov_e1_mm = None
        if ov_settled.get("world_base_fit_dx_dy_mm"):
            ov_e1_mm = round(float(np.dot(np.asarray(ov_settled["world_base_fit_dx_dy_mm"]), e1_vec)), 2)

        # Save 833 stage-by-stage crop strip (pre_place_settle_i0 -> lower -> release -> retreat -> park)
        strip_crops = []
        u8_c, v8_c = int(round(uv_dst_83[0])), int(round(uv_dst_83[1]))
        for sph_show in ("pre_place_settle_i0_hold", "pre_place_settle_i1_hold", "lower_to_place_hold", "release_open_hold", "retreat_up_hold", "park_goal_align_hold"):
            srows = [r for r in telem if str(r["phase"]) == sph_show]
            if not srows:
                continue
            hs_s = float(srows[-1]["host_monotonic_s"])
            im83, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_833", hs_s)
            if im83 is None:
                continue
            im83 = _orient_camera_frame("innomaker_833", im83)
            c83 = im83[max(0, v8_c - 170):min(1080, v8_c + 40), max(0, u8_c - 90):min(1920, u8_c + 90)].copy()
            lx = u8_c - max(0, u8_c - 90)
            ly = v8_c - max(0, v8_c - 170)
            cv2.line(c83, (lx, 0), (lx, c83.shape[0] - 1), (0, 255, 0), 1)
            cv2.line(c83, (0, ly), (c83.shape[1] - 1, ly), (0, 255, 0), 1)
            c83 = cv2.resize(c83, (240, 280), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(c83, (0, 0), (240, 28), (15, 15, 15), -1)
            cv2.putText(c83, sph_show.replace("_hold", ""), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1)
            strip_crops.append(c83)
        if strip_crops:
            cv2.imwrite(str(out_dir / f"{label}_833_stage_strip.jpg"), cv2.hconcat(strip_crops))

        # D. Static measurement noise across last 15 settled frames of the recording (after robot parked!)
        park_rows = [r for r in telem if str(r["phase"]).startswith("park_goal_align_hold")]
        t_park0 = float(park_rows[0]["host_monotonic_s"]) if park_rows else hs_end - 0.5
        ov_static = _read_static_frames(bundle / "logitech_overhead", t_park0, max_frames=15)
        s8_static = _read_static_frames(bundle / "innomaker_833", t_park0, max_frames=15)
        ov_pts = []
        ov_old_pts = []
        for _hs_f, raw_im in ov_static:
            im = _orient_camera_frame("logitech_overhead", raw_im)
            m = _measure_standing_pawn_ov_independent(
                im, H_b2o, H_o2b, dst_sq,
                pitch_mm_file=pitch_file_mm, pitch_mm_rank=pitch_rank_mm, cal=cal_day,
            )
            if m.get("board_base_fit_df_dr_mm") is not None:
                ov_pts.append(m["board_base_fit_df_dr_mm"])
                ov_old_pts.append(m["board_old_centroid_df_dr_mm"])
        s8_vals = []
        for _hs_f, raw_im in s8_static:
            im = _orient_camera_frame("innomaker_833", raw_im)
            m = _measure_standing_pawn_833_base(im, cal_day, dst_sq)
            if m.get("signed_e1_mm") is not None:
                s8_vals.append(m["signed_e1_mm"])

        def _rms_var_2d(pts: list[list[float]]) -> float | None:
            if len(pts) < 2:
                return None
            a = np.asarray(pts, dtype=np.float64)
            c = a - np.mean(a, axis=0, keepdims=True)
            return round(float(np.sqrt(np.mean(np.sum(c * c, axis=1)))), 4)

        noise_audit = {
            "n_ov_static_frames": len(ov_pts),
            "ov_base_fit_radial_rms_jitter_mm": _rms_var_2d(ov_pts),
            "ov_old_centroid_radial_rms_jitter_mm": _rms_var_2d(ov_old_pts),
            "n_833_static_frames": len(s8_vals),
            "s833_e1_std_mm": round(float(np.std(s8_vals)), 4) if len(s8_vals) >= 2 else None,
        }

        # E. Collateral motion of standing neighbor pawns (before vs after move!)
        grid_start = fit_chessboard_grid_from_overhead(ov_start, cal_day)
        collateral = {}
        if grid_start is not None:
            H_b2o_s = np.asarray(grid_start["H_board_to_ov"], dtype=np.float64)
            H_o2b_s = np.asarray(grid_start["H_ov_to_board"], dtype=np.float64)
            for nb in neighbors:
                m_before = _measure_standing_pawn_ov_independent(
                    ov_start, H_b2o_s, H_o2b_s, nb,
                    pitch_mm_file=pitch_file_mm, pitch_mm_rank=pitch_rank_mm, cal=cal_day,
                )
                m_after = _measure_standing_pawn_ov_independent(
                    ov_end, H_b2o, H_o2b, nb,
                    pitch_mm_file=pitch_file_mm, pitch_mm_rank=pitch_rank_mm, cal=cal_day,
                )
                if m_before.get("board_base_fit_df_dr_mm") and m_after.get("board_base_fit_df_dr_mm"):
                    b0 = np.asarray(m_before["board_base_fit_df_dr_mm"])
                    b1 = np.asarray(m_after["board_base_fit_df_dr_mm"])
                    collateral[nb] = {
                        "status": "ok",
                        "shift_df_dr_mm": np.round(b1 - b0, 2).tolist(),
                        "shift_radial_mm": round(float(np.linalg.norm(b1 - b0)), 2),
                    }
                else:
                    collateral[nb] = {
                        "status": f"before={m_before.get('status')},after={m_after.get('status')}",
                    }

        # Visual verification crop comparing OLD centroid (red) vs BASE CIRCLE FIT (cyan) vs PAINTED CENTER (green)!
        uv_sq = ov_settled["uv_sq"]
        u0, v0 = int(round(uv_sq[0])), int(round(uv_sq[1]))
        z = ov_end[max(0, v0 - 80):min(1080, v0 + 80), max(0, u0 - 80):min(1920, u0 + 80)].copy()
        ox, oy = max(0, u0 - 80), max(0, v0 - 80)
        z = cv2.resize(z, (400, 400), interpolation=cv2.INTER_CUBIC)
        s = 400.0 / 160.0
        def _pt(uv):
            return (int(round((uv[0] - ox) * s)), int(round((uv[1] - oy) * s)))
        cv2.drawMarker(z, _pt(uv_sq), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        if ov_settled.get("uv_old_centroid"):
            cv2.circle(z, _pt(ov_settled["uv_old_centroid"]), 8, (0, 0, 255), 2)
        if ov_settled.get("uv_base_circle_fit"):
            cv2.circle(z, _pt(ov_settled["uv_base_circle_fit"]), 8, (255, 255, 0), 2)
            # Draw fitted base ellipse radius
            ru = int(round(0.5 * ov_settled["base_diam_px"] * s))
            rv = int(round(ru * (ov_settled["px_per_mm_rank"] / ov_settled["px_per_mm_file"])))
            cv2.ellipse(z, _pt(ov_settled["uv_base_circle_fit"]), (ru, rv), 0, 0, 360, (255, 255, 0), 2)
        cv2.rectangle(z, (0, 0), (400, 52), (16, 16, 16), -1)
        cv2.putText(z, f"{dst_sq} BaseFit={ov_settled.get('board_base_fit_radial_mm')}mm", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2)
        cv2.putText(z, f"OldCent={round(math.hypot(*ov_settled.get('world_old_centroid_z12_dx_dy_mm',[0,0])),2)}mm | 833e1={s8_settled.get('signed_e1_mm')}mm", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 255), 1)
        overlay_panels.append(z)

        run_audits.append({
            "run": label,
            "src": src_sq,
            "dst": dst_sq,
            "indep_grid_reproj_px": grid_indep.get("reproj_rmse_px"),
            "requested_total_dxy_mm": np.round(req_total, 2).tolist(),
            "applied_total_dxy_mm": np.round(app_total, 2).tolist(),
            "trim_audit": trim_audit,
            "stage_trace_833_and_ov": stage_trace,
            "ov_settled_independent": ov_settled,
            "s833_settled_cross_check": s8_settled,
            "ov_vs_833_e1_agreement_mm": {
                "ov_base_projected_onto_e1_mm": ov_e1_mm,
                "s833_base_measured_e1_mm": s8_settled.get("signed_e1_mm"),
                "diff_mm": round(ov_e1_mm - s8_settled["signed_e1_mm"], 2) if (ov_e1_mm is not None and s8_settled.get("signed_e1_mm") is not None) else None,
            },
            "static_noise_audit": noise_audit,
            "collateral_neighbor_motion": collateral,
        })

    cv2.imwrite(str(out_dir / "base_vs_centroid_overlay.jpg"), cv2.hconcat(overlay_panels))
    report = {
        "proof_class": "offline_forensic_audit_from_recorded_physical_runs",
        "hardware_authority": False,
        "coordinate_frame_audit": frame_audit,
        "runs": run_audits,
    }
    out_json = out_dir / "runs_11_13_forensic_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Wrote", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
