"""Offline unit tests for illumination-invariant vision, drift watchdog & Studio /api/pendant/vision."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from sim2claw.bench_closed_loop import BenchCameraCalibration, fit_camera_projection, project_points
from sim2claw.bench_vision_adapt import (
    capture_scene_fingerprint,
    check_scene_drift,
    compute_adaptive_piece_grasp_params,
    compute_adaptive_pinch_ref_pct,
    detect_chess_pieces_adaptive,
    detect_held_pawn_base_adaptive,
    detect_pink_jaw_adaptive,
    estimate_board_photometry,
    fit_chessboard_grid_from_overhead,
    normalize_illumination,
    solve_pre_place_xy_correction,
    square_to_xyz_m,
    xyz_to_square,
)
from sim2claw.studio_server import StudioServer


def _make_textured_scene() -> tuple[np.ndarray, np.ndarray, BenchCameraCalibration]:
    rng = np.random.default_rng(42)
    h, w = 720, 1280
    ov = np.full((h, w, 3), 185, dtype=np.uint8)
    s8 = np.full((h, w, 3), 160, dtype=np.uint8)
    # Draw high-contrast chessboard & corner markers inside anchor ROIs
    for r in range(8):
        for c in range(8):
            col = (95, 102, 130) if (r + c) % 2 == 0 else (175, 188, 208)
            x0, y0 = 320 + c * 60, 140 + r * 55
            cv2.rectangle(ov, (x0, y0), (x0 + 60, y0 + 55), col, -1)
    # High-contrast anchor landmarks matching _anchor_specs(720, 1280)
    cv2.rectangle(ov, (390, 360), (470, 440), (20, 20, 20), 6)
    cv2.circle(ov, (430, 400), 18, (240, 240, 240), -1)
    cv2.rectangle(ov, (390, 28), (470, 108), (20, 20, 20), 6)
    cv2.line(ov, (390, 28), (470, 108), (240, 240, 240), 5)
    cv2.rectangle(ov, (1080, 115), (1200, 235), (25, 25, 25), 6)
    cv2.circle(ov, (1140, 175), 26, (235, 235, 235), 5)

    cv2.rectangle(s8, (130, 390), (280, 510), (30, 30, 30), 6)
    cv2.circle(s8, (205, 450), 28, (245, 245, 245), -1)
    cv2.rectangle(s8, (970, 500), (1110, 595), (25, 25, 25), 6)
    cv2.line(s8, (970, 500), (1110, 595), (235, 235, 235), 5)
    # Subtle grain so std > synthetic threshold
    ov = np.clip(ov.astype(np.int16) + rng.integers(-3, 4, size=ov.shape), 0, 255).astype(np.uint8)
    s8 = np.clip(s8.astype(np.int16) + rng.integers(-3, 4, size=s8.shape), 0, 255).astype(np.uint8)

    # Dummy valid camera calibration
    pts_3d = np.array(
        [
            [-0.08, 0.74, 0.82], [0.08, 0.74, 0.82], [0.08, 0.56, 0.82], [-0.08, 0.56, 0.82],
            [-0.05, 0.70, 0.90], [0.05, 0.70, 0.90], [0.05, 0.60, 0.90], [-0.05, 0.60, 0.90],
        ],
        dtype=np.float64,
    )
    uv_ov = np.column_stack([640 - pts_3d[:, 0] * 2500, 340 + (pts_3d[:, 1] - 0.65) * 2000])
    uv_83 = np.column_stack([640 + pts_3d[:, 0] * 2000, 500 - (pts_3d[:, 2] - 0.82) * 2000])
    cal = BenchCameraCalibration(
        projections={
            "logitech_overhead": fit_camera_projection(pts_3d, uv_ov)["P"],
            "innomaker_833": fit_camera_projection(pts_3d, uv_83)["P"],
        },
        board_top_z_m=0.82295,
        reproj_rmse_px={"logitech_overhead": 1.2, "innomaker_833": 1.1},
        loo_3d_rmse_mm=1.8,
    )
    return ov, s8, cal


def test_chessboard_grid_round_trip_and_adaptive_pinch_width() -> None:
    c2 = square_to_xyz_m("c2")
    d1 = square_to_xyz_m("D1")
    sq_c2, err_c2 = xyz_to_square(c2)
    sq_d1, err_d1 = xyz_to_square(d1)
    assert sq_c2 == "C2" and err_c2 == 0.0
    assert sq_d1 == "D1" and err_d1 == 0.0
    # Verify C2->D2 spacing is ~39.7 mm
    d2 = square_to_xyz_m("D2")
    assert 39.0 <= float(np.linalg.norm((d2 - c2)[:2]) * 1000.0) <= 40.5
    with pytest.raises(ValueError):
        square_to_xyz_m("Z9")

    # Standard 18-20 mm wooden pawn -> ~18% straddle pinch ref; wider rook -> higher
    p_pawn = compute_adaptive_pinch_ref_pct(19.0)
    p_rook = compute_adaptive_pinch_ref_pct(25.0)
    assert 17.0 <= p_pawn <= 19.5
    assert p_rook > p_pawn


def test_illumination_normalization_and_pink_detection_under_lighting_shift() -> None:
    ov, s8, cal = _make_textured_scene()
    # Paint a magenta-pink tip blob on a moved frame
    ov_tip = ov.copy()
    cv2.circle(ov_tip, (640, 340), 16, (95, 40, 185), -1)

    # Severe dim + warm tungsten shift
    gain = np.array([0.50, 0.62, 0.85], dtype=np.float32).reshape(1, 1, 3)
    ov_bg_dim = np.clip(ov.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    ov_tip_dim = np.clip(ov_tip.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    photo = estimate_board_photometry(ov_tip_dim, "logitech_overhead", cal)
    assert not photo["synthetic_flat"]
    assert photo["exposure_ratio"] < 0.75
    norm, _ = normalize_illumination(ov_tip_dim, "logitech_overhead", cal)
    assert float(np.mean(norm)) > float(np.mean(ov_tip_dim))

    det = detect_pink_jaw_adaptive(
        ov_tip_dim,
        "logitech_overhead",
        cal,
        roi_center=(640.0, 340.0),
        roi_radius_px=120,
        bg_bgr=ov_bg_dim,
        single_tip=True,
    )
    assert det is not None
    assert abs(det["u"] - 640.0) < 4.0
    assert abs(det["v"] - 356.0) < 4.0


def test_scene_fingerprint_distinguishes_lighting_vs_camera_shift(tmp_path: Path) -> None:
    ov, s8, cal = _make_textured_scene()
    fp = capture_scene_fingerprint(ov, s8, cal)
    cal.scene_fingerprint = fp
    saved = cal.save(tmp_path / "bench_cameras_v1.json")
    reloaded = BenchCameraCalibration.load(saved)
    assert reloaded.scene_fingerprint is not None

    # 1. Exact baseline -> GREEN
    res_green = check_scene_drift(ov, s8, reloaded)
    assert res_green["status"] == "GREEN"
    assert res_green["ok_to_proceed"] is True

    # 2. Strong dim + warm lighting shift -> LIGHTING_SHIFTED (still ok_to_proceed!)
    gain = np.array([0.52, 0.65, 0.88], dtype=np.float32).reshape(1, 1, 3)
    ov_dim = np.clip(ov.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    s8_dim = np.clip(s8.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    res_light = check_scene_drift(ov_dim, s8_dim, reloaded)
    assert res_light["status"] == "LIGHTING_SHIFTED"
    assert res_light["ok_to_proceed"] is True

    # 3. Camera bumped by (14 px, -8 px) -> CAMERA_SHIFTED (blocks & recommends recalibration!)
    M = np.array([[1.0, 0.0, 14.0], [0.0, 1.0, -8.0]], dtype=np.float32)
    ov_bumped = cv2.warpAffine(ov, M, (ov.shape[1], ov.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    res_bump = check_scene_drift(ov_bumped, s8, reloaded)
    assert res_bump["status"] == "CAMERA_SHIFTED"
    assert res_bump["ok_to_proceed"] is False
    assert res_bump["recalibration_recommended"] is True
    assert res_bump["cameras"]["logitech_overhead"]["max_drift_px"] >= 10.0


def test_studio_pendant_vision_endpoint_read_only(tmp_path: Path) -> None:
    ov, s8, cal = _make_textured_scene()
    cal.scene_fingerprint = capture_scene_fingerprint(ov, s8, cal)
    cal_file = tmp_path / "runs/sync-button/calibration/bench_cameras_v1.json"
    cal.save(cal_file)

    server = StudioServer(("127.0.0.1", 0), repo_root=tmp_path, read_only=True)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/pendant/vision") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["physical_authority"] is False
        assert data["calibration_loaded"] is True
        assert data["has_scene_fingerprint"] is True
        assert data["loo_3d_rmse_mm"] == pytest.approx(1.8)
    finally:
        server.shutdown()
        server.server_close()


def test_painted_board_grid_fit_and_persistence(tmp_path: Path) -> None:
    """Verify orthorectified X-corner homography recovers true shifted painted square centers."""
    # Realistic camera setup projecting a 43 mm pitched chessboard shifted [-5, +4] mm from default prior
    pts_3d = np.array(
        [
            [-0.14, 0.78, 0.82295], [0.16, 0.78, 0.82295], [0.16, 0.45, 0.82295], [-0.14, 0.45, 0.82295],
            [-0.10, 0.72, 0.92], [0.10, 0.72, 0.92], [0.10, 0.52, 0.92], [-0.10, 0.52, 0.92],
        ],
        dtype=np.float64,
    )
    # Match real overhead camera orientation: +X goes left (-u), +Y goes down (+v), +Z goes up (-v)
    uv_ov = np.column_stack([
        960.0 - (pts_3d[:, 0] + 0.04) * 2500.0 + (pts_3d[:, 1] - 0.66) * 800.0,
        420.0 + (pts_3d[:, 1] - 0.66) * 2200.0 - (pts_3d[:, 2] - 0.82295) * 1800.0,
    ])
    uv_83 = np.column_stack([
        1180.0 - (pts_3d[:, 0] + 0.04) * 2600.0 - (pts_3d[:, 1] - 0.66) * 1800.0,
        660.0 - (pts_3d[:, 2] - 0.82295) * 3400.0,
    ])
    cal = BenchCameraCalibration(
        projections={
            "logitech_overhead": fit_camera_projection(pts_3d, uv_ov)["P"],
            "innomaker_833": fit_camera_projection(pts_3d, uv_83)["P"],
        },
        board_top_z_m=0.82295,
        reproj_rmse_px={"logitech_overhead": 0.4, "innomaker_833": 0.4},
        loo_3d_rmse_mm=0.9,
    )

    # True painted board basis shifted by [-5.2 mm, +3.6 mm] with 43.0 mm square pitch
    true_c2 = np.array([-0.04686, 0.66176], dtype=np.float64)
    ang = np.deg2rad(-19.2)
    true_f = 0.043 * np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
    true_r = 0.043 * np.array([np.sin(ang), -np.cos(ang)], dtype=np.float64)

    ov = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    for fi in range(-2, 6):
        for rj in range(-1, 7):
            col = (182, 194, 212) if (fi + rj) % 2 == 0 else (88, 96, 128)
            corners = []
            for df, dr in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                xy = true_c2 + (fi + df) * true_f + (rj + dr) * true_r
                corners.append(cal.project("logitech_overhead", [xy[0], xy[1], cal.board_top_z_m]))
            cv2.fillConvexPoly(ov, np.round(np.array(corners)).astype(np.int32), col)

    grid = fit_chessboard_grid_from_overhead(ov, cal)
    assert grid is not None
    assert grid["inlier_corners"] >= 20
    assert grid["reproj_rmse_px"] < 1.0
    cal.board_grid = grid

    # Persist and reload via BenchCameraCalibration
    saved = cal.save(tmp_path / "bench_cameras_grid.json")
    reloaded = BenchCameraCalibration.load(saved)
    assert reloaded.board_grid is not None

    c2_fit = square_to_xyz_m("C2", cal=reloaded, height_above_board_m=0.0)
    c1_fit = square_to_xyz_m("C1", cal=reloaded, height_above_board_m=0.0)
    d2_fit = square_to_xyz_m("D2", cal=reloaded, height_above_board_m=0.0)
    assert float(np.linalg.norm(c2_fit[:2] - true_c2) * 1000.0) < 0.8
    assert float(np.linalg.norm(c1_fit[:2] - (true_c2 - true_r)) * 1000.0) < 0.8
    assert float(np.linalg.norm(d2_fit[:2] - (true_c2 + true_f)) * 1000.0) < 0.8

    for sq in ("B1", "C1", "C2", "D2", "E3"):
        p = square_to_xyz_m(sq, cal=reloaded)
        back_sq, off_mm = xyz_to_square(p, cal=reloaded)
        assert back_sq == sq and off_mm < 0.05


def test_held_pawn_base_detector_and_orthogonal_preplace_solver() -> None:
    """Verify hanging pawn base detection, exact z_base recovery, and outlier-gated orthogonal fusion."""
    ov, s8, cal = _make_textured_scene()
    place_xyz = np.array([-0.030, 0.690, cal.board_top_z_m + 0.008], dtype=np.float64)
    held_fk = np.array([-0.028, 0.692, cal.board_top_z_m + 0.036], dtype=np.float64)
    ref_fk = np.array([-0.030, 0.690, cal.board_top_z_m + 0.036], dtype=np.float64)

    # Inject a real hanging pawn slip: base is +5 mm X, -4 mm Y from place_xyz and -11 mm below held_fk!
    true_base = np.array([place_xyz[0] + 0.005, place_xyz[1] - 0.004, held_fk[2] - 0.011], dtype=np.float64)
    uv_base_83 = cal.project("innomaker_833", true_base)
    s8_live = s8.copy()
    u0, v0 = int(round(uv_base_83[0])), int(round(uv_base_83[1]))
    # Draw hanging dark pawn silhouette whose flat bottom sits right at v0
    cv2.rectangle(s8_live, (u0 - 16, v0 - 46), (u0 + 16, v0), (16, 16, 18), -1)

    # Dim lighting shift (0.55x warm)
    gain = np.array([0.48, 0.58, 0.78], dtype=np.float32).reshape(1, 1, 3)
    s8_bg_dim = np.clip(s8.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    s8_live_dim = np.clip(s8_live.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    pred_83 = cal.project("innomaker_833", [ref_fk[0], ref_fk[1], held_fk[2] - 0.008])
    det = detect_held_pawn_base_adaptive(
        s8_live_dim,
        "innomaker_833",
        cal,
        roi_center=(float(pred_83[0]), float(pred_83[1])),
        bg_bgr=s8_bg_dim,
        roi_radius_px=120,
    )
    assert det is not None
    assert abs(det["u"] - uv_base_83[0]) <= 2.5
    assert abs(det["v"] - uv_base_83[1]) <= 2.0

    # 1. Clean overhead jaw also reflects the same +5 mm X / -4 mm Y arm offset -> cancels both axes!
    uv_ov_meas = cal.project("logitech_overhead", [held_fk[0] + 0.005, held_fk[1] - 0.004, held_fk[2]])
    dxyz, diag = solve_pre_place_xy_correction(
        cal,
        held_pinch_fk=held_fk,
        place_ref_fk=ref_fk,
        place_xyz=place_xyz,
        det_833_base=det,
        det_ov_pink={"u": float(uv_ov_meas[0]), "v": float(uv_ov_meas[1])},
        damping=1.0,
    )
    assert diag["ov_used"] is True
    assert abs(diag["z_base_above_board_mm"] - (true_base[2] - cal.board_top_z_m) * 1000.0) < 1.2
    # Desired shift is [-5.0, +4.0] mm
    assert abs(dxyz[0] * 1000.0 - (-5.0)) < 1.5
    assert abs(dxyz[1] * 1000.0 - 4.0) < 1.5

    # 2. Noisy overhead outlier (60 px away) must be cleanly gated out without corrupting 833 axis!
    dxyz_g, diag_g = solve_pre_place_xy_correction(
        cal,
        held_pinch_fk=held_fk,
        place_ref_fk=ref_fk,
        place_xyz=place_xyz,
        det_833_base=det,
        det_ov_pink={"u": float(uv_ov_meas[0] + 60.0), "v": float(uv_ov_meas[1] - 45.0)},
        damping=1.0,
    )
    assert diag_g["ov_used"] is False
    assert diag_g["s2_mm"] == 0.0
    assert abs(dxyz_g[0] * 1000.0 - (-5.0)) < 1.5


def test_height_adaptive_grasp_params_and_white_piece_detection() -> None:
    """Verify height/width grasp scaling and unified dark+light stereo & pre-place detection."""
    # 1. Standard 19 mm x 34 mm pawn keeps exact proven parameters
    p_pawn = compute_adaptive_piece_grasp_params(19.0, 34.0)
    assert p_pawn["recommended_open_grip_pct"] == 26.0
    assert p_pawn["recommended_grasp_height_m"] == 0.008
    assert p_pawn["recommended_pre_grasp_clearance_m"] == 0.044
    assert p_pawn["recommended_lift_clearance_m"] == 0.086

    # 2. Tall wide king (28 mm x 70 mm) scales opening, waist grasp height, crown clearance & lift!
    p_king = compute_adaptive_piece_grasp_params(28.0, 70.0)
    assert p_king["recommended_open_grip_pct"] >= 30.0
    assert p_king["recommended_pinch_ref_pct"] >= 20.0
    assert p_king["recommended_grasp_height_m"] >= 0.016
    assert (p_king["recommended_grasp_height_m"] + p_king["recommended_pre_grasp_clearance_m"]) >= 0.086
    assert p_king["recommended_lift_clearance_m"] >= 0.105

    # 3. Unified dark + light piece stereo detection on a textured perspective board (with empty squares!)
    pts_3d = np.array(
        [
            [-0.14, 0.78, 0.82295], [0.16, 0.78, 0.82295], [0.16, 0.45, 0.82295], [-0.14, 0.45, 0.82295],
            [-0.10, 0.72, 0.92], [0.10, 0.72, 0.92], [0.10, 0.52, 0.92], [-0.10, 0.52, 0.92],
        ],
        dtype=np.float64,
    )
    uv_ov = np.column_stack([
        960.0 - (pts_3d[:, 0] + 0.04) * 2500.0 + (pts_3d[:, 1] - 0.66) * 800.0,
        420.0 + (pts_3d[:, 1] - 0.66) * 2200.0 - (pts_3d[:, 2] - 0.82295) * 1800.0,
    ])
    uv_83 = np.column_stack([
        1180.0 - (pts_3d[:, 0] + 0.04) * 2600.0 - (pts_3d[:, 1] - 0.66) * 1800.0,
        680.0 - (pts_3d[:, 2] - 0.82295) * 3400.0,
    ])
    cal = BenchCameraCalibration(
        projections={
            "logitech_overhead": fit_camera_projection(pts_3d, uv_ov)["P"],
            "innomaker_833": fit_camera_projection(pts_3d, uv_83)["P"],
        },
        board_top_z_m=0.82295,
        reproj_rmse_px={"logitech_overhead": 0.4, "innomaker_833": 0.4},
        loo_3d_rmse_mm=0.9,
    )
    true_c2 = np.array([-0.045, 0.652], dtype=np.float64)
    ang = np.deg2rad(-19.2)
    true_f = 0.042 * np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
    true_r = 0.042 * np.array([np.sin(ang), -np.cos(ang)], dtype=np.float64)
    ov = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    for fi in range(-2, 5):
        for rj in range(-1, 6):
            col = (182, 194, 212) if (fi + rj) % 2 == 0 else (88, 96, 128)
            corners = [
                cal.project("logitech_overhead", [*(true_c2 + (fi + df) * true_f + (rj + dr) * true_r), cal.board_top_z_m])
                for df, dr in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
            ]
            cv2.fillConvexPoly(ov, np.round(np.array(corners)).astype(np.int32), col)
    cal.board_grid = fit_chessboard_grid_from_overhead(ov, cal)
    assert cal.board_grid is not None

    # Neutral backsplash wall in 833
    s8_bg = np.full((1080, 1920, 3), (188, 183, 186), dtype=np.uint8)
    s8_bg[690:, :] = (64, 59, 82)  # wooden board rail below surface
    s8 = s8_bg.copy()

    # Place a DARK pawn on C2 and a tall LIGHT (warm cream maple) rook on D2 (dark square) & B1 (light square)!
    c2_xyz = square_to_xyz_m("C2", cal=cal, height_above_board_m=0.016)
    d2_xyz = square_to_xyz_m("D2", cal=cal, height_above_board_m=0.025)
    b1_xyz = square_to_xyz_m("B1", cal=cal, height_above_board_m=0.025)

    # Draw dark pawn at C2
    uv_c2_ov = cal.project("logitech_overhead", c2_xyz)
    cv2.circle(ov, (int(round(uv_c2_ov[0])), int(round(uv_c2_ov[1]))), 19, (18, 18, 22), -1)
    uv_c2_bot = cal.project("innomaker_833", [c2_xyz[0], c2_xyz[1], cal.board_top_z_m])
    uv_c2_top = cal.project("innomaker_833", [c2_xyz[0], c2_xyz[1], cal.board_top_z_m + 0.034])
    cv2.rectangle(s8, (int(uv_c2_bot[0]) - 18, int(uv_c2_top[1])), (int(uv_c2_bot[0]) + 18, int(uv_c2_bot[1])), (18, 18, 22), -1)

    # Draw tall warm-cream white rook on D2 (dark square) and B1 (light square) with realistic 3D shading rings!
    for w_xyz in (d2_xyz, b1_xyz):
        uv_o = cal.project("logitech_overhead", w_xyz)
        cx, cy = int(round(uv_o[0])), int(round(uv_o[1]))
        cv2.circle(ov, (cx, cy), 22, (110, 128, 152), -1)   # shaded base rim
        cv2.circle(ov, (cx, cy - 3), 17, (175, 195, 220), -1)  # bright wood highlight
        cv2.circle(ov, (cx, cy - 5), 10, (118, 134, 158), 3)   # collar ring
        uv_b = cal.project("innomaker_833", [w_xyz[0], w_xyz[1], cal.board_top_z_m])
        uv_t = cal.project("innomaker_833", [w_xyz[0], w_xyz[1], cal.board_top_z_m + 0.056])
        cv2.rectangle(s8, (int(uv_b[0]) - 20, int(uv_t[1])), (int(uv_b[0]) + 20, int(uv_b[1])), (122, 138, 162), -1)

    pieces = detect_chess_pieces_adaptive(ov, s8, cal, x_bounds_m=(-0.10, 0.06), y_bounds_m=(0.60, 0.74))
    by_sq = {p["square"]: p for p in pieces}
    assert "C2" in by_sq and by_sq["C2"]["color"] == "dark"
    assert "D2" in by_sq and by_sq["D2"]["color"] == "light"
    assert "B1" in by_sq and by_sq["B1"]["color"] == "light"
    assert by_sq["D2"]["est_height_mm"] >= 46.0
    assert by_sq["D2"]["recommended_pre_grasp_clearance_m"] > 0.044

    # 4. Light held-piece base detection in 833 at pre_place (while ignoring neutral white plastic fingers!)
    s8_hold = s8_bg.copy()
    held_base = np.array([-0.032, 0.695, cal.board_top_z_m + 0.022], dtype=np.float64)
    uv_hb = cal.project("innomaker_833", held_base)
    uh, vh = int(round(uv_hb[0])), int(round(uv_hb[1]))
    # Neutral white finger above (should NOT match warm cream wood!)
    cv2.rectangle(s8_hold, (uh - 22, vh - 120), (uh + 22, vh - 60), (218, 215, 218), -1)
    # Warm cream hanging white piece below jaws!
    cv2.rectangle(s8_hold, (uh - 18, vh - 52), (uh + 18, vh), (120, 136, 162), -1)
    det_w = detect_held_pawn_base_adaptive(
        s8_hold, "innomaker_833", cal, roi_center=(float(uh), float(vh)), bg_bgr=s8_bg, piece_color="auto"
    )
    assert det_w is not None and det_w["color"] == "light"
    assert abs(det_w["u"] - uv_hb[0]) <= 2.5
    assert abs(det_w["v"] - uv_hb[1]) <= 2.0


def test_sync_route_ignore_movable_chess_pieces_opt_in_only() -> None:
    """Opt-in ignore_movable_chess_pieces ignores only jaw vs placeholder pawns, never board/table."""
    import pytest
    from sim2claw.bench_closed_loop import RobotKinematics, solve_pinch_ik
    from sim2claw.sync_route import SyncRoute

    kin = RobotKinematics()
    route_strict = SyncRoute()
    # Read exact static placeholder brown_pawn_d1 position in the workcell model
    pawn_pos = route_strict.model.body("brown_pawn_d1").pos.copy()
    pinch_target = [float(pawn_pos[0]), float(pawn_pos[1]), float(pawn_pos[2]) + 0.015]
    seed = [0.0, -25.0, 20.0, 65.0, -15.0, 4.0]
    q_d2 = np.asarray(
        solve_pinch_ik(
            kin,
            pinch_target,
            gripper_pct=4.0,
            seed_deg=seed,
            pitch_deg=10.0,
            pinch_ref_grip_pct=6.0,
        ),
        dtype=np.float64,
    )

    # Default SyncRoute keeps placeholder-pawn contact blocking intact
    with pytest.raises(ValueError, match="Sync path"):
        route_strict.check(q_d2, q_d2, lambda: None)

    # Opt-in SyncRoute clears placeholder-pawn jaw contacts...
    route_movable = SyncRoute(ignore_movable_chess_pieces=True)
    route_movable.check(q_d2, q_d2, lambda: None)

    # ...while STILL rejecting real chessboard slab / tabletop contacts!
    q_board = np.asarray(
        solve_pinch_ik(
            kin,
            [float(pawn_pos[0]), float(pawn_pos[1]), float(pawn_pos[2]) - 0.025],
            gripper_pct=26.0,
            seed_deg=seed,
            pitch_deg=10.0,
            pinch_ref_grip_pct=17.0,
        ),
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="Sync path"):
        route_movable.check(q_board, q_board, lambda: None)

