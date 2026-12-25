"""Offline tests for cameras.py and GyroidBoardObserver (Run 2 recorded frames + pure synthetic)."""

from __future__ import annotations

import json
import math
import signal
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import board_observer, cameras
from sim2claw.control.board_observer import (
    DEFAULT_GYROID_OPTICS_PATH,
    DEFAULT_PITCH_MM,
    GyroidBoardObserver,
    InHandOffsetMeasurement,
    PawnObservation,
    ensure_gyroid_importable,
    fit_board_pnp_from_frame,
    measure_in_hand_from_frames,
    overhead_camera_intrinsics,
    plane_homography_from_pnp,
    read_world_state_fast_path,
    refine_pawn_base_on_board,
    square_center_mm,
)

RUN2_MP4 = (Path.home() / "Developer/sim2claw/runs/local-fixtures/c1_to_c2_live_run2.mp4")
RUN2_TELEMETRY = (Path.home() / "Developer/sim2claw/runs/control/20261217T231802_213325Z/telemetry.jsonl")
HAS_RUN2_RECORDING = RUN2_MP4.is_file() and DEFAULT_GYROID_OPTICS_PATH.is_file()


def _read_video_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        assert ok and frame is not None, f"Failed to read frame {frame_idx} from {video_path}"
        return frame
    finally:
        cap.release()


def _synthetic_camera_pose(
    width: int = 1280, height: int = 720
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return realistic oblique overhead camera ``(K, dist, rvec, tvec, H_px_to_board)``."""
    K, _ = overhead_camera_intrinsics(width, height)
    dist = np.zeros(5, dtype=np.float64)
    cam_pos = np.array([-0.14, -0.43, 0.46], dtype=np.float64)
    look_at = np.array([0.0, -0.02, 0.0], dtype=np.float64)
    z_cam = look_at - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # image +v points down
    R = np.vstack([x_cam, y_cam, z_cam])
    tvec = (-R @ cam_pos).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    H_b2p = plane_homography_from_pnp(K, rvec, tvec, z_m=0.0)
    H_p2b = np.linalg.inv(H_b2p)
    return K, dist, rvec, tvec, H_p2b


def _project_pts(
    pts_3d_m: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, dist: np.ndarray
) -> np.ndarray:
    uv, _ = cv2.projectPoints(np.asarray(pts_3d_m, dtype=np.float64).reshape(-1, 3), rvec, tvec, K, dist)
    return uv[:, 0, :]


def _render_synthetic_board(
    pawns: list[tuple[float, float]] | None = None,
    *,
    width: int = 1280,
    height: int = 720,
    occluder_sq: str | None = None,
    extra_dark_blobs: list[tuple[float, float, float]] | None = None,
    held_pawn_xyz_mm: tuple[float, float, float] | None = None,
    gripper_xyz_mm: tuple[float, float, float] | None = None,
    pitch_mm: tuple[float, float] = DEFAULT_PITCH_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render a realistic warm-wood 3D perspective chessboard with optional upright/held pawns."""
    K, dist, rvec, tvec, H_p2b = _synthetic_camera_pose(width, height)
    img = np.full((height, width, 3), (178, 178, 182), dtype=np.uint8)

    pf_m, pr_m = pitch_mm[0] / 1000.0, pitch_mm[1] / 1000.0
    # Wooden border
    bx, by = 4.45 * pf_m, 4.45 * pr_m
    border_pts = np.array([[-bx, -by, 0.0], [bx, -by, 0.0], [bx, by, 0.0], [-bx, by, 0.0]])
    border_uv = np.rint(_project_pts(border_pts, rvec, tvec, K, dist)).astype(np.int32)
    cv2.fillConvexPoly(img, border_uv, (62, 84, 122))

    # 8x8 warm maple (light) / walnut (dark) tiles
    for f_idx in range(8):
        for r_idx in range(8):
            x0, x1 = (f_idx - 4.0) * pf_m, (f_idx - 3.0) * pf_m
            y0, y1 = (r_idx - 4.0) * pr_m, (r_idx - 3.0) * pr_m
            corners = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
            uv = np.rint(_project_pts(corners, rvec, tvec, K, dist)).astype(np.int32)
            is_light = ((f_idx + r_idx) & 1) == 1
            color_bgr = (146, 162, 188) if is_light else (64, 76, 108)
            cv2.fillConvexPoly(img, uv, color_bgr)

    # Render upright dark espresso wooden pawns (back-to-front by rank)
    def _draw_3d_pawn(cx_mm: float, cy_mm: float, z0_mm: float = 0.0, base_r_mm: float = 9.1) -> None:
        cx_m, cy_m, z0_m = cx_mm / 1000.0, cy_mm / 1000.0, z0_mm / 1000.0
        # Sliced circular layers from z0_mm up to z0_mm + 34 mm (base -> tapered waist -> round head)
        profile = [
            (0.0, base_r_mm),
            (2.0, base_r_mm),
            (5.0, base_r_mm * 0.85),
            (10.0, 5.2),
            (18.0, 4.4),
            (24.0, 5.8),
            (29.0, 6.2),
            (34.0, 4.2),
        ]
        ang = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        for dz_mm, rad_mm in profile:
            r_m = rad_mm / 1000.0
            pts = np.column_stack(
                [cx_m + r_m * np.cos(ang), cy_m + r_m * np.sin(ang), np.full_like(ang, z0_m + dz_mm / 1000.0)]
            )
            uv = np.rint(_project_pts(pts, rvec, tvec, K, dist)).astype(np.int32)
            cv2.fillConvexPoly(img, uv, (16, 12, 22))

    for px_mm, py_mm in sorted(pawns or [], key=lambda p: -p[1]):
        _draw_3d_pawn(px_mm, py_mm, z0_mm=0.0, base_r_mm=9.1)

    for bx_mm, by_mm, br_mm in extra_dark_blobs or []:
        _draw_3d_pawn(bx_mm, by_mm, z0_mm=0.0, base_r_mm=br_mm)

    if occluder_sq is not None:
        ox_mm, oy_mm = square_center_mm(occluder_sq, pitch_mm)
        ox_m, oy_m = ox_mm / 1000.0, oy_mm / 1000.0
        patch_pts = np.array(
            [
                [ox_m - 0.018, oy_m - 0.018, 0.02],
                [ox_m + 0.018, oy_m - 0.018, 0.02],
                [ox_m + 0.018, oy_m + 0.018, 0.02],
                [ox_m - 0.018, oy_m + 0.018, 0.02],
            ]
        )
        uv = np.rint(_project_pts(patch_pts, rvec, tvec, K, dist)).astype(np.int32)
        # Bright orange occluder matching Gyroid's explicit occluder HSV range
        cv2.fillConvexPoly(img, uv, (20, 145, 245))

    # Optional held pawn at Z = z_base_mm + overhead white gripper / crimson jaw band
    if held_pawn_xyz_mm is not None:
        _draw_3d_pawn(held_pawn_xyz_mm[0], held_pawn_xyz_mm[1], z0_mm=held_pawn_xyz_mm[2], base_r_mm=9.1)

    if gripper_xyz_mm is not None:
        gx_m = gripper_xyz_mm[0] / 1000.0
        gy_m = gripper_xyz_mm[1] / 1000.0
        gz_m = gripper_xyz_mm[2] / 1000.0
        # Red jaw tip gripping around z = gz_m + 14 mm (partially occluding upper-left of pawn)
        jaw_pts = np.array(
            [
                [gx_m - 0.008, gy_m - 0.005, gz_m + 0.012],
                [gx_m + 0.004, gy_m - 0.005, gz_m + 0.012],
                [gx_m + 0.004, gy_m + 0.010, gz_m + 0.012],
                [gx_m - 0.008, gy_m + 0.010, gz_m + 0.012],
            ]
        )
        jaw_uv = np.rint(_project_pts(jaw_pts, rvec, tvec, K, dist)).astype(np.int32)
        cv2.fillConvexPoly(img, jaw_uv, (25, 18, 120))  # crimson BGR (H~175, S>200)
        # White wrist body extending upward (+Z)
        wrist_pts = np.array(
            [
                [gx_m - 0.011, gy_m + 0.002, gz_m + 0.020],
                [gx_m + 0.011, gy_m + 0.002, gz_m + 0.020],
                [gx_m + 0.013, gy_m + 0.014, gz_m + 0.075],
                [gx_m - 0.013, gy_m + 0.014, gz_m + 0.075],
            ]
        )
        wrist_uv = np.rint(_project_pts(wrist_pts, rvec, tvec, K, dist)).astype(np.int32)
        cv2.fillConvexPoly(img, wrist_uv, (215, 215, 220))

    return img, K, dist, rvec, tvec, H_p2b


# ---------------------------------------------------------------------------
# 1. Recorded Run 2 Video Forensics Verification (offline from MP4 + telemetry)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RUN2_RECORDING, reason="Run 2 recorded video or Gyroid optics profile unavailable")
def test_run2_before_frame5_c1_c2_and_neighbors(tmp_path: Path) -> None:
    f5 = _read_video_frame(RUN2_MP4, 5)
    obs = GyroidBoardObserver(
        frame_provider=lambda _sz: f5,
        use_world_state_fast_path=False,
        retry_delay_s=0.0,
    )

    ref = obs.capture_reference(save_dir=tmp_path)
    assert ref["ok"] is True
    assert ref["grid_rmse_mm"] < 1.0
    assert ref["n_corners"] >= 35
    assert ref["frame_path"] is not None and Path(ref["frame_path"]).is_file()

    from_obs, to_obs = obs.observe_pawn_for_transfer("C1", "C2", save_dir=tmp_path)
    assert isinstance(from_obs, PawnObservation)
    assert isinstance(to_obs, PawnObservation)
    assert from_obs.ok is True
    assert from_obs.square == "C1"
    assert from_obs.status == "occupied"
    assert from_obs.foot_refined is True
    assert from_obs.source == "gyroid_overhead_direct"
    assert from_obs.attempts == 1
    assert from_obs.reacquired is False
    assert from_obs.grid_rmse_mm is not None and from_obs.grid_rmse_mm < 1.0
    assert from_obs.uncertainty_mm < 1.5
    assert from_obs.df_mm is not None and from_obs.dr_mm is not None
    # Within 1.5 mm of forensics ground truth (+0.2, -0.3) mm
    err_c1 = math.hypot(from_obs.df_mm - 0.2, from_obs.dr_mm - (-0.3))
    assert err_c1 < 1.5, f"C1 error {err_c1:.2f} mm (got ({from_obs.df_mm}, {from_obs.dr_mm}))"

    assert to_obs.ok is True
    assert to_obs.square == "C2"
    assert to_obs.status == "empty"
    assert "B1" in from_obs.neighbors_mm and "D1" in from_obs.neighbors_mm


@pytest.mark.skipif(not HAS_RUN2_RECORDING, reason="Run 2 recorded video or Gyroid optics profile unavailable")
def test_run2_in_hand_offset_f254_and_f180(tmp_path: Path) -> None:
    # Verify telemetry accompanies the recorded run if present.
    if RUN2_TELEMETRY.is_file():
        rows = [json.loads(line) for line in RUN2_TELEMETRY.read_text(encoding="utf-8").splitlines() if line.strip()]
        phases = {r["phase"] for r in rows}
        assert {"lift", "lower_to_place", "release_open"} <= phases

    f5 = _read_video_frame(RUN2_MP4, 5)
    f180 = _read_video_frame(RUN2_MP4, 180)
    f254 = _read_video_frame(RUN2_MP4, 254)
    current = {"frame": f5}
    obs = GyroidBoardObserver(
        frame_provider=lambda _sz: current["frame"],
        use_world_state_fast_path=False,
        retry_delay_s=0.0,
    )
    ref = obs.capture_reference(save_dir=tmp_path)
    assert ref["ok"] is True

    # Frame 254: lower_to_place on C2, z_base ~ 2.0 mm -> forensics ground truth ~ +11.8 mm
    c2x, c2y = square_center_mm("C2")
    current["frame"] = f254
    m254 = obs.measure_in_hand_offset(
        target_sq="C2",
        fk_pinch_board_mm=(c2x, c2y, 15.8),
        z_base_mm=2.0,
        reference=ref,
        save_dir=tmp_path,
    )
    assert isinstance(m254, InHandOffsetMeasurement)
    assert m254.ok is True
    assert m254.pawn_detected is True
    assert m254.clamped is False
    assert abs(m254.held_df_mm - 11.8) < 2.0, f"f=254 held_df_mm={m254.held_df_mm} vs +11.8"
    assert abs(m254.held_dr_mm) < 3.5
    assert m254.frame_path is not None and Path(m254.frame_path).is_file()

    # Frame 180: lift over C1, z_base ~ 76.0 mm -> forensics ground truth ~ +11.0 mm
    c1x, c1y = square_center_mm("C1")
    current["frame"] = f180
    m180 = obs.measure_in_hand_offset(
        target_sq="C1",
        fk_pinch_board_mm=(c1x, c1y, 89.4),
        z_base_mm=76.0,
        reference=ref,
        save_dir=tmp_path,
    )
    assert m180.ok is True
    assert m180.pawn_detected is True
    assert m180.clamped is False
    assert abs(m180.held_df_mm - 11.0) < 2.0, f"f=180 held_df_mm={m180.held_df_mm} vs +11.0"
    assert abs(m180.held_dr_mm) < 3.5

    # Empty frame (before vs before) must fail closed with pawn_detected=False
    current["frame"] = f5
    m_empty = obs.measure_in_hand_offset(
        target_sq="C2",
        fk_pinch_board_mm=(c2x, c2y, 15.8),
        z_base_mm=2.0,
        reference=ref,
    )
    assert m_empty.ok is False
    assert m_empty.pawn_detected is False


@pytest.mark.skipif(not HAS_RUN2_RECORDING, reason="Run 2 recorded video or Gyroid optics profile unavailable")
def test_run2_post_release_frame405_and_undisturbed_neighbors(tmp_path: Path) -> None:
    f5 = _read_video_frame(RUN2_MP4, 5)
    f405 = _read_video_frame(RUN2_MP4, 405)
    current = {"frame": f5}
    obs = GyroidBoardObserver(
        frame_provider=lambda _sz: current["frame"],
        use_world_state_fast_path=False,
        retry_delay_s=0.0,
    )
    from_before, _ = obs.observe_pawn_for_transfer("C1", "C2")
    assert from_before.ok is True
    assert {"B1", "D1"} <= set(from_before.neighbors_mm.keys())

    current["frame"] = f405
    post = obs.verify_post_release("C1", "C2", before_neighbors_mm=from_before.neighbors_mm, save_dir=tmp_path)
    assert post["ok"] is True
    assert post["from_empty"] is True
    assert post["to_occupied"] is True
    assert post["foot_refined"] is True
    assert post["grid_rmse_mm"] is not None and post["grid_rmse_mm"] < 1.0
    err_c2 = math.hypot(float(post["to_df_mm"]) - 13.6, float(post["to_dr_mm"]) - 0.0)
    assert err_c2 < 1.5, f"C2 error {err_c2:.2f} mm (got ({post['to_df_mm']}, {post['to_dr_mm']}))"
    assert post["neighbors_undisturbed"] is True
    assert post["max_neighbor_shift_mm"] is not None and post["max_neighbor_shift_mm"] < 1.5
    assert post["neighbor_shifts_mm"]["B1"] < 1.5
    assert post["neighbor_shifts_mm"]["D1"] < 1.5
    assert post["frame_path"] is not None and Path(post["frame_path"]).is_file()


# ---------------------------------------------------------------------------
# 2. Pure Synthetic Offline Tests (always run in CI, zero hardware/recordings)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "square,offset_mm",
    [
        ("C1", (+8.5, 0.0)),   # +file on dark square
        ("C2", (-9.0, 0.0)),   # -file on light square
        ("D4", (0.0, +7.5)),   # +rank on light square
        ("E5", (0.0, -8.0)),   # -rank on light square
        ("C2", (+14.0, -1.5)), # large off-center near square border (<= 17.5 mm)
    ],
)
def test_synthetic_offcenter_pawns_four_directions(square: str, offset_mm: tuple[float, float]) -> None:
    cx, cy = square_center_mm(square)
    target_sq = "C3" if square != "C3" else "C4"
    img, K, dist, _rvec, _tvec, H_p2b = _render_synthetic_board(
        [(cx + offset_mm[0], cy + offset_mm[1])]
    )
    obs = GyroidBoardObserver(
        frame_provider=lambda _sz: img,
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        retry_delay_s=0.0,
    )
    from_obs, to_obs = obs.observe_pawn_for_transfer(square, target_sq)
    assert from_obs.ok is True, f"Failed on {square} {offset_mm}: {from_obs}"
    assert from_obs.status == "occupied"
    assert from_obs.foot_refined is True
    assert from_obs.grid_rmse_mm is not None and from_obs.grid_rmse_mm < 0.8
    assert from_obs.df_mm is not None and from_obs.dr_mm is not None
    err = math.hypot(from_obs.df_mm - offset_mm[0], from_obs.dr_mm - offset_mm[1])
    assert err < 1.5, f"{square} expected {offset_mm}, got ({from_obs.df_mm}, {from_obs.dr_mm}), err={err:.2f}mm"
    assert to_obs.ok is True and to_obs.status == "empty"


@pytest.mark.parametrize("square", ["C2", "G2"])
def test_bright_square_glossy_rim(square: str) -> None:
    """A lighter outer ring must not move the fitted foot onto its dark core."""
    img, K, dist, rvec, tvec, _ = _render_synthetic_board([])
    pnp = dict(K=K, dist=dist, rvec=rvec, tvec=tvec, cam_pos_m=(-cv2.Rodrigues(rvec)[0].T @ tvec).ravel())
    center = np.array(square_center_mm(square))
    seed = tuple(center + [3.0, 4.0])
    assert refine_pawn_base_on_board(img, pnp, seed, adaptive_contrast=True) is None
    theta = np.linspace(0, 2 * math.pi, 120)
    for radius, level in [(9.1, 65), (6.5, 22)]:
        xy = center + radius * np.column_stack([np.cos(theta), np.sin(theta)])
        uv = _project_pts(np.column_stack([xy / 1000, np.zeros(len(xy))]), rvec, tvec, K, dist)
        cv2.fillConvexPoly(img, np.rint(uv * 16).astype(np.int32), (level,) * 3, shift=4)
    img = cv2.GaussianBlur(img, (3, 3), 0.65)
    fit = refine_pawn_base_on_board(img, pnp, seed, adaptive_contrast=True)
    assert fit is not None and fit["n_inliers"] > 45
    assert math.dist((fit["x_mm"], fit["y_mm"]), center) < 0.6


@pytest.mark.parametrize("factor", [1.0, 0.5])
def test_synthetic_ambiguity_reacquisition_and_fail_closed(factor: float) -> None:
    c1x, c1y = square_center_mm("C1")
    clean_img, K, dist, _, _, H_p2b = _render_synthetic_board([(c1x + 4.0, c1y - 3.0)])
    clean_img_shifted, _, _, _, _, _ = _render_synthetic_board([(c1x - 5.0, c1y + 4.0)])
    empty_img, _, _, _, _, _ = _render_synthetic_board([])
    occluded_img, _, _, _, _, _ = _render_synthetic_board([(c1x + 4.0, c1y - 3.0)], occluder_sq="C1")
    # Oversized / merged double-blob inside C1 triggers multiple_candidates
    multi_img, _, _, _, _, _ = _render_synthetic_board(
        [(c1x - 6.0, c1y)], extra_dark_blobs=[(c1x + 6.0, c1y, 9.1)]
    )

    def _make_observer(seq: list[np.ndarray]) -> GyroidBoardObserver:
        it = iter(seq)
        last = {"f": seq[-1]}

        def _prov(_sz: str) -> np.ndarray:
            last["f"] = next(it, last["f"])
            return cv2.convertScaleAbs(last["f"], alpha=factor)

        return GyroidBoardObserver(
            frame_provider=_prov,
            use_world_state_fast_path=False,
            homography_override=H_p2b,
            camera_intrinsics=(K, dist),
            retry_delay_s=0.0,
        )

    # 1. Persistent empty fails closed after max_attempts
    obs_empty = _make_observer([empty_img, empty_img, empty_img])
    fr, _ = obs_empty.observe_pawn_for_transfer("C1", "C2", max_attempts=3)
    assert fr.ok is False and fr.status == "empty" and fr.df_mm is None and fr.attempts == 3

    # 2. Persistent occlusion fails closed
    obs_occ = _make_observer([occluded_img, occluded_img, occluded_img])
    fr, _ = obs_occ.observe_pawn_for_transfer("C1", "C2", max_attempts=3)
    assert fr.ok is False and fr.status == "occluded" and fr.df_mm is None and fr.attempts == 3

    # 3. Persistent multiple_candidates / oversized blob fails closed as ambiguous
    obs_multi = _make_observer([multi_img, multi_img, multi_img])
    fr, _ = obs_multi.observe_pawn_for_transfer("C1", "C2", max_attempts=3)
    assert fr.ok is False and fr.status == "ambiguous" and fr.df_mm is None and fr.attempts == 3

    # 4. Transient occlusion on attempt 1 followed by 2 consistent clean frames -> reacquired=True!
    obs_rec = _make_observer([occluded_img, clean_img, clean_img])
    fr, to = obs_rec.observe_pawn_for_transfer("C1", "C2", max_attempts=3)
    assert fr.ok is True
    assert fr.status == "occupied"
    assert fr.reacquired is True
    assert fr.attempts == 3
    assert fr.df_mm is not None and fr.dr_mm is not None
    assert math.hypot(fr.df_mm - 4.0, fr.dr_mm - (-3.0)) < 1.5
    assert to.status == "empty"

    # 5. Transient occlusion followed by 2 INCONSISTENT frames (>2.5 mm apart) -> fails closed!
    obs_inc = _make_observer([occluded_img, clean_img, clean_img_shifted])
    fr, _ = obs_inc.observe_pawn_for_transfer("C1", "C2", max_attempts=3)
    assert fr.ok is False
    assert fr.status == "ambiguous"
    assert fr.reason == "reacquisition_inconsistent"
    assert fr.df_mm is None

    # A valid but noisy first registration must not win over two agreeing
    # registrations at the actual location of the stationary pawn.
    noisy = _make_observer([clean_img_shifted, clean_img, clean_img])
    observe = noisy._observe_single_frame
    quality = iter((1.45, 0.52, 0.51))

    def with_grid_noise(*args, **kwargs):
        result = observe(*args, **kwargs)
        result["grid_rmse_mm"] = next(quality)
        return result

    noisy._observe_single_frame = with_grid_noise
    fr, to = noisy.observe_pawn_for_transfer("C1", "C2", max_attempts=3)
    assert fr.ok and fr.reacquired and fr.attempts == 3
    assert math.dist((fr.df_mm, fr.dr_mm), (4.0, -3.0)) < 1.5
    assert to.status == "empty"


def test_synthetic_in_hand_offset_and_clamping() -> None:
    before_img, K, dist, _, _, H_p2b = _render_synthetic_board([])
    pnp = fit_board_pnp_from_frame(before_img, H_p2b, K=K, dist=dist)
    assert pnp is not None
    assert pnp["grid_rmse_mm"] < 0.5

    c2x, c2y = square_center_mm("C2")
    z_base = 14.0
    fk_pinch = (c2x, c2y, 28.0)

    # Case 1: Held pawn shifted (+8.0, -4.0) mm with white/red gripper partially occluding upper-left
    ins_pos, _, _, _, _, _ = _render_synthetic_board(
        [],
        held_pawn_xyz_mm=(c2x + 8.0, c2y - 4.0, z_base),
        gripper_xyz_mm=(c2x, c2y, z_base),
    )
    m1 = measure_in_hand_from_frames(
        ins_pos, before_img, pnp, target_sq="C2", fk_pinch_board_mm=fk_pinch, z_base_mm=z_base
    )
    assert m1.ok is True and m1.pawn_detected is True and m1.clamped is False
    assert math.hypot(m1.held_df_mm - 8.0, m1.held_dr_mm - (-4.0)) < 2.0

    # Case 2: Held pawn shifted (-7.0, +4.0) mm (unoccluded gripper offset test)
    ins_neg, _, _, _, _, _ = _render_synthetic_board(
        [],
        held_pawn_xyz_mm=(c2x - 7.0, c2y + 4.0, z_base),
        gripper_xyz_mm=(c2x - 7.0, c2y + 4.0, z_base),
    )
    m2 = measure_in_hand_from_frames(
        ins_neg, before_img, pnp, target_sq="C2", fk_pinch_board_mm=fk_pinch, z_base_mm=z_base
    )
    assert m2.ok is True and m2.pawn_detected is True and m2.clamped is False
    assert math.hypot(m2.held_df_mm - (-7.0), m2.held_dr_mm - 4.0) < 2.0

    # Case 3: Excessive offset (+18.5, 0.0) mm -> detected and safely clamped to +16.0 mm
    ins_clamp, _, _, _, _, _ = _render_synthetic_board(
        [],
        held_pawn_xyz_mm=(c2x + 18.5, c2y, z_base),
    )
    m3 = measure_in_hand_from_frames(
        ins_clamp, before_img, pnp, target_sq="C2", fk_pinch_board_mm=fk_pinch, z_base_mm=z_base
    )
    assert m3.ok is True and m3.pawn_detected is True and m3.clamped is True
    assert m3.held_df_mm == pytest.approx(16.0, abs=1e-3)

    # Case 4: Empty gripper (no dark pawn) -> fails closed
    ins_empty_hand, _, _, _, _, _ = _render_synthetic_board([], gripper_xyz_mm=(c2x, c2y, z_base))
    m4 = measure_in_hand_from_frames(
        ins_empty_hand, before_img, pnp, target_sq="C2", fk_pinch_board_mm=fk_pinch, z_base_mm=z_base
    )
    assert m4.ok is False and m4.pawn_detected is False


def test_bench_exposure_preserves_raw_and_normalizes_reference_and_held(tmp_path: Path) -> None:
    ensure_gyroid_importable()
    from gyroid.pawn_exposure import normalize_bench_rgb

    cx, cy = square_center_mm("C2")
    before, K, dist, _, _, H = _render_synthetic_board([square_center_mm("C1")])
    carry, *_ = _render_synthetic_board(
        [], held_pawn_xyz_mm=(cx + 8, cy - 4, 14), gripper_xyz_mm=(cx, cy, 14)
    )
    dim = cv2.convertScaleAbs(before, alpha=0.5)
    raw = dim.copy()
    image = dim
    obs = GyroidBoardObserver(
        frame_provider=lambda _: image, homography_override=H, camera_intrinsics=(K, dist), sleeper=lambda _: None
    )
    normal, gain = obs._prepare_overhead(before)
    assert normal is before and gain == 1.0
    other = np.zeros((1080, 1920, 3), np.uint8)
    assert obs._prepare_overhead(other)[0] is other
    assert GyroidBoardObserver(camera_id="other")._prepare_overhead(dim)[0] is dim
    expected, expected_gain = normalize_bench_rgb(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    ref = obs.capture_reference(save_dir=tmp_path)
    assert ref["ok"] and ref["exposure_gain"] == expected_gain > 1
    assert np.array_equal(ref["bgr"], cv2.cvtColor(expected, cv2.COLOR_RGB2BGR))
    assert np.array_equal(dim, raw)
    assert Path(ref["frame_path"]).read_bytes() == cv2.imencode(".jpg", raw)[1].tobytes()
    src, dst = obs.observe_pawn_for_transfer("C1", "C2")
    assert src.ok and src.foot_refined and dst.status == "empty"
    assert src.diagnostics["exposure_gain"] == dst.diagnostics["exposure_gain"] == expected_gain

    image = cv2.convertScaleAbs(carry, alpha=0.4)
    for reference in (ref, None):  # explicit clear-board image and cached observation
        held = obs.measure_in_hand_offset(
            target_sq="C2", fk_pinch_board_mm=(cx, cy, 28), z_base_mm=14, reference=reference
        )
        assert held.ok and math.dist((held.held_df_mm, held.held_dr_mm), (8, -4)) < 2
        assert held.diagnostics["exposure_gain"] > held.diagnostics["reference_exposure_gain"] == expected_gain


@pytest.mark.parametrize("level", [8, 115])
def test_bad_exposure_never_establishes_an_empty_square_or_hold(level: int, monkeypatch: pytest.MonkeyPatch) -> None:
    clean, K, dist, _, _, H = _render_synthetic_board([square_center_mm("C1")])
    bad = np.full_like(clean, level)
    image = clean
    obs = GyroidBoardObserver(homography_override=H, camera_intrinsics=(K, dist), sleeper=lambda _: None)
    monkeypatch.setattr(obs, "_capture_frame", lambda **_: image)
    monkeypatch.setattr(board_observer, "read_world_state_fast_path", lambda *a, **kw: pytest.fail("stale shortcut"))
    good_ref = obs.capture_reference()
    assert good_ref["ok"]
    image = bad
    ref = obs.capture_reference()
    assert not ref["ok"] and ref["reason"] == board_observer.INSUFFICIENT_EXPOSURE
    src, dst = obs.observe_pawn_for_transfer("C1", "C2")
    assert not src.ok and not dst.ok and src.status == dst.status == "error" and src.attempts == 3
    assert board_observer.INSUFFICIENT_EXPOSURE in src.reason
    post = obs.verify_post_release("C1", "C2")
    assert not post["ok"] and not post["from_empty"] and not post["to_occupied"]
    assert board_observer.INSUFFICIENT_EXPOSURE in post["reason"]
    held = obs.measure_in_hand_offset(
        target_sq="C2", fk_pinch_board_mm=(0, 0, 28), z_base_mm=14, reference=good_ref
    )
    assert not held.ok and not held.pawn_detected and held.reason == board_observer.INSUFFICIENT_EXPOSURE
    assert obs._last_reference is None
    frames = iter([bad, clean, clean])
    monkeypatch.setattr(obs, "_capture_frame", lambda **_: next(frames))
    src, dst = obs.observe_pawn_for_transfer("C1", "C2")
    assert src.ok and src.reacquired and src.attempts == 3 and dst.status == "empty"


def test_dim_neighbor_recheck_reuses_grid_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    board, K, dist, _, _, H = _render_synthetic_board([square_center_mm(sq) for sq in ("B1", "C2")])
    dim = cv2.convertScaleAbs(board, alpha=0.5)
    obs = GyroidBoardObserver(frame_provider=lambda _: dim, homography_override=H, camera_intrinsics=(K, dist))
    observe = obs._observe_single_frame
    refine = board_observer.refine_pawn_base_on_board
    calls = []

    def ambiguous_neighbor(*args, **kwargs):
        result = observe(*args, **kwargs)
        result["squares"]["B1"]["status"] = "ambiguous"
        return result

    def record_refinement(bgr, *args, **kwargs):
        calls.append((bgr, kwargs["max_shift_mm"]))
        return refine(bgr, *args, **kwargs)

    monkeypatch.setattr(obs, "_observe_single_frame", ambiguous_neighbor)
    monkeypatch.setattr(board_observer, "refine_pawn_base_on_board", record_refinement)
    post = obs.verify_post_release("C1", "C2", before_neighbors_mm={"B1": (0.0, 0.0)})
    assert post["ok"] and post["neighbor_shifts_mm"]["B1"] < 1.5
    assert len(calls) >= 2 and calls[-1][1] == 5.0
    assert calls[0][0] is calls[-1][0] and calls[0][0] is not dim


@pytest.mark.parametrize("factor", [1.0, 0.5])
def test_synthetic_post_release_detects_disturbed_neighbor(factor: float) -> None:
    b1x, b1y = square_center_mm("B1")
    c1x, c1y = square_center_mm("C1")
    d1x, d1y = square_center_mm("D1")
    c2x, c2y = square_center_mm("C2")

    before_img, K, dist, _, _, H_p2b = _render_synthetic_board([(b1x, b1y), (c1x, c1y), (d1x, d1y)])
    after_clean, _, _, _, _, _ = _render_synthetic_board([(b1x, b1y), (c2x + 1.0, c2y - 0.5), (d1x, d1y)])
    after_knocked, _, _, _, _, _ = _render_synthetic_board([(b1x, b1y), (c2x + 1.0, c2y - 0.5), (d1x + 8.5, d1y)])

    state = {"img": before_img}
    obs = GyroidBoardObserver(
        frame_provider=lambda _sz: cv2.convertScaleAbs(state["img"], alpha=factor),
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        retry_delay_s=0.0,
    )
    from_obs, _ = obs.observe_pawn_for_transfer("C1", "C2")
    assert from_obs.ok is True and {"B1", "D1"} <= set(from_obs.neighbors_mm.keys())

    state["img"] = after_clean
    res_ok = obs.verify_post_release("C1", "C2", before_neighbors_mm=from_obs.neighbors_mm)
    assert res_ok["ok"] is True
    assert (res_ok["exposure_gain"] > 1.0) == (factor < 1.0)
    assert res_ok["neighbors_undisturbed"] is True
    assert res_ok["max_neighbor_shift_mm"] < 1.5

    state["img"] = after_knocked
    res_bad = obs.verify_post_release("C1", "C2", before_neighbors_mm=from_obs.neighbors_mm)
    assert res_bad["ok"] is False
    assert res_bad["neighbors_undisturbed"] is False
    assert res_bad["neighbor_shifts_mm"]["D1"] > 6.0


def test_world_state_fast_path_fresh_stale_and_conflict(tmp_path: Path) -> None:
    ensure_gyroid_importable()
    from gyroid.world_state import WorldState

    t_now = 1_000_000.0
    ws = WorldState(tmp_path, clock=lambda: t_now)
    c1x, c1y = square_center_mm("C1")
    try:
        ws.registry()
        ws.apply(
            "chess_bench",
            "reg-1",
            {
                "kind": "register",
                "at": t_now - 10.0,
                "source": "logitech-overhead",
                "calibration": "cal-v1",
                "transform": np.eye(4).tolist(),
                "sigma_m": 0.001,
                "origin": "painted-board-center",
                "clock": "scene_seconds",
                "mount": "fixed",
                "proof": "proof-1",
            },
        )
        ws.apply(
            "chess_bench",
            "obs-1",
            {
                "kind": "observation",
                "at": t_now - 0.1,
                "source": "logitech-overhead",
                "calibration": "cal-v1",
                "origin": "painted-board-center",
                "clock": "scene_seconds",
                "clock_error": 0.05,
                "ttl": 2.0,
                "sequence": 1,
                "entity": "pawn-1",
                "status": "located",
                "xyz_m": [(c1x + 1.5) / 1000.0, (c1y - 1.0) / 1000.0, 0.017],
                "sigma_m": 0.002,
                "evidence": "ev-1",
            },
        )
    finally:
        ws.close()

    db_path = tmp_path / "scene.sqlite"
    # Fresh, single-pawn, located on C1 -> hits fast-path!
    hit = read_world_state_fast_path("C1", db_path=db_path, now=t_now)
    assert hit is not None
    assert hit.ok is True and hit.source == "gyroid_world_state" and hit.square == "C1"
    assert hit.df_mm == pytest.approx(1.5, abs=0.05)
    assert hit.dr_mm == pytest.approx(-1.0, abs=0.05)

    # Wrong square -> falls through (None)
    assert read_world_state_fast_path("C2", db_path=db_path, now=t_now) is None
    # Stale (now > expires) -> falls through (None)
    assert read_world_state_fast_path("C1", db_path=db_path, now=t_now + 5.0) is None

    # Adding a second pawn entity -> multi-pawn -> falls through (None)
    ws2 = WorldState(tmp_path, clock=lambda: t_now + 0.2)
    d1x, d1y = square_center_mm("D1")
    try:
        ws2.apply(
            "chess_bench",
            "obs-2",
            {
                "kind": "observation",
                "at": t_now + 0.1,
                "source": "logitech-overhead",
                "calibration": "cal-v1",
                "origin": "painted-board-center",
                "clock": "scene_seconds",
                "clock_error": 0.05,
                "ttl": 2.0,
                "sequence": 2,
                "entity": "pawn-2",
                "status": "located",
                "xyz_m": [d1x / 1000.0, d1y / 1000.0, 0.017],
                "sigma_m": 0.002,
                "evidence": "ev-2",
            },
        )
    finally:
        ws2.close()
    assert read_world_state_fast_path("C1", db_path=db_path, now=t_now + 0.2) is None


# ---------------------------------------------------------------------------
# 3. Cameras.py Upgrade Tests (offline, zero USB hardware access)
# ---------------------------------------------------------------------------


def test_cameras_index_matching_capture_bgr_and_recorder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    avf_devs = [
        (0, "C922 Pro Stream Webcam"),
        (1, "Innomaker-U20CAM-1080p-S1"),
        (2, "Innomaker-U20CAM-1080p-S1"),
    ]
    # Forward DiscoverySession order (matches ffmpeg 8) -> exact 312=1, 833=2
    disc_fwd = [
        ("0x83100000ffff003", "C922 Pro Stream Webcam"),
        ("0x31200000ffff001", "Innomaker-U20CAM-1080p-S1"),
        ("0x83300000ffff002", "Innomaker-U20CAM-1080p-S1"),
    ]
    assert cameras._match_avf_devices(disc_fwd, avf_devs) == {
        "0x83100000ffff003": 0,
        "0x31200000ffff001": 1,
        "0x83300000ffff002": 2,
    }

    # Reversed legacy enumeration ([833, 312, C922] vs ffmpeg [C922, 312, 833]) -> auto-realigns!
    disc_rev = list(reversed(disc_fwd))
    assert cameras._match_avf_devices(disc_rev, avf_devs) == {
        "0x83100000ffff003": 0,
        "0x31200000ffff001": 1,
        "0x83300000ffff002": 2,
    }

    # Fallback to system_profiler when DiscoverySession returns empty
    sp_rows = [
        {"spcamera_unique-id": "0x83100000ffff003", "_name": "C922 Pro Stream Webcam"},
        {"spcamera_unique-id": "0x31200000ffff001", "_name": "Innomaker-U20CAM-1080p-S1"},
        {"spcamera_unique-id": "0x83300000ffff002", "_name": "Innomaker-U20CAM-1080p-S1"},
    ]
    assert cameras._match_avf_devices([], avf_devs, sp_rows) == {
        "0x83100000ffff003": 0,
        "0x31200000ffff001": 1,
        "0x83300000ffff002": 2,
    }

    # Verify capture_jpeg flags (-probesize, -analyzeduration, -video_size, -vf hflip,vflip) and capture_bgr
    monkeypatch.setattr(cameras, "_discover_avfoundation_indices", lambda _t: {"0x83100000ffff003": 0})
    monkeypatch.setattr(cameras.shutil, "which", lambda _name: "/opt/homebrew/bin/ffmpeg")
    sample_img = np.full((32, 48, 3), (40, 120, 200), dtype=np.uint8)
    ok_enc, enc_buf = cv2.imencode(".jpg", sample_img)
    assert ok_enc
    sample_jpeg = enc_buf.tobytes()

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=sample_jpeg, stderr=b"")

    monkeypatch.setattr(cameras.subprocess, "run", _fake_run)
    bgr = cameras.capture_bgr("logitech_overhead", video_size="1920x1080", flip_180=True)
    assert bgr is not None and bgr.shape == (32, 48, 3)
    cmd = captured_cmds[-1]
    assert "-probesize" in cmd and cmd[cmd.index("-probesize") + 1] == "1000000"
    assert "-analyzeduration" in cmd and cmd[cmd.index("-analyzeduration") + 1] == "500000"
    assert "-video_size" in cmd and cmd[cmd.index("-video_size") + 1] == "1920x1080"
    assert "-vf" in cmd and cmd[cmd.index("-vf") + 1] == "hflip,vflip"

    # Verify OverheadVideoRecorder sends q\n cleanly and falls back to SIGINT when needed
    out_mp4 = tmp_path / "rec.mp4"
    events: list[str] = []

    class _FakeStdin:
        def write(self, data: bytes) -> int:
            events.append(f"write:{data!r}")
            return len(data)

        def flush(self) -> None:
            events.append("flush")

        def close(self) -> None:
            events.append("stdin_close")

    class _FakeProc:
        def __init__(self, timeout_on_q: bool = False) -> None:
            self.stdin = _FakeStdin()
            self.stderr = None
            self._alive = True
            self._timeout_on_q = timeout_on_q
            self._wait_calls = 0

        def poll(self) -> int | None:
            return None if self._alive else 0

        def wait(self, timeout: float | None = None) -> int:
            self._wait_calls += 1
            if self._timeout_on_q and self._wait_calls == 1:
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 1.0)
            self._alive = False
            out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42moov")
            return 0

        def send_signal(self, sig: int) -> None:
            events.append(f"sig:{sig}")

    monkeypatch.setattr(cameras.subprocess, "Popen", lambda *a, **kw: _FakeProc(timeout_on_q=False))
    with cameras.OverheadVideoRecorder(out_mp4, fps=15, video_size="1280x720") as rec:
        assert rec.is_running is True
    assert "write:b'q\\n'" in events
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    # SIGINT fallback when q\n times out
    events.clear()
    out_mp4.unlink()
    monkeypatch.setattr(cameras.subprocess, "Popen", lambda *a, **kw: _FakeProc(timeout_on_q=True))
    rec2 = cameras.OverheadVideoRecorder()
    assert rec2.start(out_mp4) is True
    stopped = rec2.stop(timeout_s=0.5)
    assert stopped == out_mp4
    assert f"sig:{int(signal.SIGINT)}" in events


def test_center_f1_replacement_requires_a_measured_base(monkeypatch):
    image, K, dist, _, _, H = _render_synthetic_board([square_center_mm("F1")])
    obs = GyroidBoardObserver(homography_override=H, camera_intrinsics=(K, dist), sleeper=lambda _: None)
    monkeypatch.setattr(obs, "_capture_frame", lambda **_: image)
    result = obs.verify_post_release("F1", "F1", center_piece=True, before_neighbors_mm={})
    assert result["ok"] and result["reason"] == "replaced", result
    monkeypatch.setattr(board_observer, "refine_pawn_base_on_board", lambda *a, **kw: None)
    bad = obs.verify_post_release("F1", "F1", center_piece=True, before_neighbors_mm={})
    assert not bad["ok"] and bad["failure_category"] == "centering_unverified"


def test_luminance_rim_fallback_and_post_release_failure_distinctions() -> None:
    """Verify Y-channel rim fallback for warm reddish-brown dark pawns while rejecting
    blue/light/empty impostors, and confirm verify_post_release distinguishes confirmed
    disturbance (shifted/absent), failure to observe (occluded), and release failure.
    """
    c1x, c1y = square_center_mm("C1")
    c2x, c2y = square_center_mm("C2")
    d1x, d1y = square_center_mm("D1")
    b1x, b1y = square_center_mm("B1")

    # 1. Warm reddish-brown espresso pawn (RGB=(54, 35, 25) -> BGR=(25, 35, 54)):
    #    V = 54 > 48 fails V-channel, while Y = 39 <= 48 succeeds via guarded Y-channel fallback.
    base_img, K, dist, rvec, tvec, H_p2b = _render_synthetic_board([(c2x, c2y)])
    pnp = fit_board_pnp_from_frame(base_img, H_p2b, K=K, dist=dist)
    assert pnp is not None

    def _paint_3d_pawn(img: np.ndarray, cx_mm: float, cy_mm: float, bgr_col: tuple[int, int, int]) -> None:
        ang = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        for dz_mm, rad_mm in (
            (0.0, 9.1), (2.0, 9.1), (5.0, 7.7), (10.0, 5.2),
            (18.0, 4.4), (24.0, 5.8), (29.0, 6.2), (34.0, 4.2),
        ):
            pts = np.column_stack([
                cx_mm / 1000.0 + (rad_mm / 1000.0) * np.cos(ang),
                cy_mm / 1000.0 + (rad_mm / 1000.0) * np.sin(ang),
                np.full_like(ang, dz_mm / 1000.0),
            ])
            uv = np.rint(_project_pts(pts, rvec, tvec, K, dist)).astype(np.int32)
            cv2.fillConvexPoly(img, uv, bgr_col)

    warm_img = base_img.copy()
    _paint_3d_pawn(warm_img, d1x, d1y, (25, 35, 54))  # RGB=(54, 35, 25)
    rim_y = refine_pawn_base_on_board(warm_img, pnp, (d1x, d1y), adaptive_contrast=True)
    assert rim_y is not None and rim_y["rim_channel"] == "y"
    assert math.hypot(rim_y["x_mm"] - d1x, rim_y["y_mm"] - d1y) < 1.5

    # Pure-blue (BGR=(255,0,0) -> Y=29, V=255) and dark-blue (BGR=(70,15,10)) impostors MUST fail rim fit.
    for bad_bgr in ((255, 0, 0), (70, 15, 10), (166, 198, 212)):
        bad_img = base_img.copy()
        _paint_3d_pawn(bad_img, d1x, d1y, bad_bgr)
        assert refine_pawn_base_on_board(bad_img, pnp, (d1x, d1y), adaptive_contrast=True) is None
    # Empty square MUST fail rim fit.
    assert refine_pawn_base_on_board(base_img, pnp, (b1x, b1y), adaptive_contrast=True) is None

    # 2. Post-release diagnostics: undisturbed warm pawn (no prior-seeded recheck), absent, shifted, occluded, release failure.
    obs_ok = GyroidBoardObserver(
        frame_provider=lambda _sz: warm_img,
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    res_ok = obs_ok.verify_post_release("C1", "C2", before_neighbors_mm={"D1": (0.0, 0.0)})
    assert res_ok["ok"] is True
    assert res_ok["failure_category"] == "verified"
    assert res_ok["neighbor_diagnostics"]["D1"]["outcome"] == "undisturbed"
    assert res_ok["neighbor_diagnostics"]["D1"]["direct_rim_recheck"] is False
    assert res_ok["neighbor_diagnostics"]["D1"]["rim"]["rim_channel"] == "y"

    # Absent neighbor (D1 positively empty) -> confirmed neighbor disturbance, fail-closed
    obs_absent = GyroidBoardObserver(
        frame_provider=lambda _sz: base_img,
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    res_abs = obs_absent.verify_post_release("C1", "C2", before_neighbors_mm={"D1": (0.0, 0.0)})
    assert res_abs["ok"] is False
    assert res_abs["neighbors_undisturbed"] is False
    assert res_abs["failure_category"] == "neighbor_disturbance"
    assert res_abs["reason"] == "neighbors_disturbed:D1:absent"
    assert res_abs["neighbor_diagnostics"]["D1"]["outcome"] == "disturbed_absent"

    # Occluded neighbor (orange occluder on D1) -> neighbor_observation_failure, fail-closed, NEVER bypassed!
    occ_img, _, _, _, _, _ = _render_synthetic_board([(c2x, c2y), (d1x, d1y)], occluder_sq="D1")
    obs_occ = GyroidBoardObserver(
        frame_provider=lambda _sz: occ_img,
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    res_occ = obs_occ.verify_post_release("C1", "C2", before_neighbors_mm={"D1": (0.0, 0.0)})
    assert res_occ["ok"] is False
    assert res_occ["neighbors_undisturbed"] is False
    assert res_occ["failure_category"] == "neighbor_observation_failure"
    assert res_occ["reason"].startswith("neighbors_unobserved:D1:occluded:")
    assert res_occ["neighbor_diagnostics"]["D1"]["outcome"] == "unobserved"
    assert res_occ["neighbor_diagnostics"]["D1"]["direct_rim_recheck"] is False

    # Release failure: source C1 still occupied -> release_failure
    both_img, _, _, _, _, _ = _render_synthetic_board([(c1x, c1y), (c2x, c2y)])
    obs_rel = GyroidBoardObserver(
        frame_provider=lambda _sz: both_img,
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    res_rel = obs_rel.verify_post_release("C1", "C2", before_neighbors_mm={})
    assert res_rel["ok"] is False
    assert res_rel["failure_category"] == "release_failure"
    assert res_rel["reason"].startswith("from_sq_not_empty:occupied:")


def test_post_release_rejects_single_frame_high_rmse_uniform_shift() -> None:
    """A single noisy registration frame (high RMSE/holdout, uniform shift) is rejected and reacquired cleanly."""
    c2x, c2y = square_center_mm("C2")
    g2x, g2y = square_center_mm("G2")
    clean_img, K, dist, _, _, H_p2b = _render_synthetic_board([(c2x, c2y), (g2x, g2y)])
    # Simulate a uniform shifted/noisy frame on attempt 1, followed by clean frames.
    shifted_img, _, _, _, _, _ = _render_synthetic_board([(c2x - 2.35, c2y - 1.97), (g2x - 2.35, g2y - 1.97)])
    # Also craft a genuine single-frame spike that passes registration quality check.
    spike_img, _, _, _, _, _ = _render_synthetic_board([(c2x, c2y), (g2x - 3.5, g2y - 2.0)])

    call_idx = {"n": 0}
    frames = [shifted_img, clean_img, clean_img]

    class _ControlledObserver(GyroidBoardObserver):
        def _observe_single_frame(self, bgr, req_squares, *, from_sq=None, to_sq=None, frame_path=None, include_bgr=False):
            idx = call_idx["n"]
            call_idx["n"] += 1
            res = super()._observe_single_frame(
                bgr, req_squares, from_sq=from_sq, to_sq=to_sq, frame_path=frame_path, include_bgr=include_bgr
            )
            if idx == 0:
                res["grid_rmse_mm"] = 1.53
                res["reg_info"] = {
                    **res.get("reg_info", {}),
                    "grid_holdout_max_mm": 3.3548,
                    "markers": [5, 7],
                }
            else:
                res["grid_rmse_mm"] = 0.52
                res["reg_info"] = {
                    **res.get("reg_info", {}),
                    "grid_holdout_max_mm": 0.91,
                    "markers": [4, 5, 6, 7],
                }
            return res

    it = iter(frames)
    obs = _ControlledObserver(
        frame_provider=lambda _sz: next(it, clean_img),
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    res = obs.verify_post_release("D1", "C2", before_neighbors_mm={"G2": (0.0, 0.0)})
    assert res["ok"] is True
    assert res["neighbors_undisturbed"] is True
    assert len(res["registration_rejects"]) == 1
    assert "grid_rmse_mm=1.530" in res["registration_rejects"][0]["reason"]
    assert res["median_neighbor_shifts_mm"]["G2"] < 1.5

    # Now verify a single-frame spike that passes registration quality is ALSO cleared by 3-frame median consensus.
    seq2 = [spike_img, clean_img, clean_img]
    it2 = iter(seq2)
    obs2 = GyroidBoardObserver(
        frame_provider=lambda _sz: next(it2, clean_img),
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    res2 = obs2.verify_post_release("D1", "C2", before_neighbors_mm={"G2": (0.0, 0.0)})
    assert res2["ok"] is True
    assert res2["neighbors_undisturbed"] is True
    assert len(res2["consensus_frames"]) == 3
    assert res2["median_neighbor_shifts_mm"]["G2"] < 1.5


def test_post_release_consensus_still_aborts_on_real_neighbor_displacement() -> None:
    """A genuinely moved neighbor stays shifted across all consensus frames and still aborts."""
    c2x, c2y = square_center_mm("C2")
    g2x, g2y = square_center_mm("G2")
    moved_img, K, dist, _, _, H_p2b = _render_synthetic_board([(c2x, c2y), (g2x + 6.5, g2y)])
    obs = GyroidBoardObserver(
        frame_provider=lambda _sz: moved_img,
        use_world_state_fast_path=False,
        homography_override=H_p2b,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    res = obs.verify_post_release("D1", "C2", before_neighbors_mm={"G2": (0.0, 0.0)})
    assert res["ok"] is False
    assert res["failure_category"] == "neighbor_disturbance"
    assert res["neighbors_undisturbed"] is False
    assert len(res["consensus_frames"]) == 3
    assert res["median_neighbor_shifts_mm"]["G2"] > 4.5
    assert any(item.startswith("G2:shifted_") for item in res["confirmed_disturbed_neighbors"])


def test_destination_specular_retry_margin_accepts_border_glare_and_fails_closed(monkeypatch) -> None:
    """Sub-3% destination specular border with zero adjacent overlap verifies via
    template+rim; >=3% occluder or nonzero adjacent overlap still fails closed."""
    f1x, f1y = square_center_mm("F1")
    image, K, dist, _, _, H = _render_synthetic_board([(f1x, f1y)])
    obs = GyroidBoardObserver(
        use_world_state_fast_path=False,
        homography_override=H,
        camera_intrinsics=(K, dist),
        sleeper=lambda _: None,
    )
    obs._ensure_gyroid_profile()
    import gyroid.pawn_inventory as pi
    import gyroid.square_observation as sq_obs
    import numpy as np

    def _run_case(occ_frac: float, foreign_frac: float, adj_overlap: float) -> dict:
        def _fake_observe(**_kw):
            return {
                "registration": {"valid": True, "grid_max_mm": 0.52},
                "squares": {
                    "F1": {
                        "state": "unknown",
                        "occupancy": "occluded",
                        "reason": "partial_occlusion",
                        "candidate_count": 1,
                        "surface": {
                            "occluder_fraction": occ_frac,
                            "foreign_fraction": foreign_frac,
                            "adjacent_pawn_overlap_fraction": adj_overlap,
                        },
                    }
                },
            }

        monkeypatch.setattr(sq_obs, "observe_overhead_squares", _fake_observe)
        monkeypatch.setattr(pi, "geometry", lambda *_a, **_kw: {})
        monkeypatch.setattr(pi, "templates", lambda *_a, **_kw: {})
        monkeypatch.setattr(
            pi,
            "detect_projected",
            lambda *_a, **_kw: ({"F1": ("dark", np.array([0.0, 0.0], dtype=np.float64))}, {}),
        )
        monkeypatch.setattr(
            board_observer,
            "refine_pawn_base_on_board",
            lambda *_a, **_kw: {"x_mm": f1x, "y_mm": f1y, "rim_rmse_mm": 0.35, "n_inliers": 48},
        )
        res = obs._observe_single_frame(image, ["F1"], from_sq="D1", to_sq="F1")
        return res["squares"]["F1"]

    ok_sq = _run_case(0.0185, 0.0185, 0.0)
    assert ok_sq["status"] == "occupied"
    assert ok_sq["reason"] == "template_and_rim"

    bad_occ = _run_case(0.032, 0.0185, 0.0)
    assert bad_occ["status"] == "occluded"

    bad_foreign = _run_case(0.0185, 0.031, 0.0)
    assert bad_foreign["status"] == "occluded"

    bad_adj = _run_case(0.012, 0.012, 0.01)
    assert bad_adj["status"] == "occluded"
