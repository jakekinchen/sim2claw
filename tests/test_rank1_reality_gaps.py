"""Tests for Rank 1 reality-gap fixes: dynamic AprilTag calibration, speed clamping, finalize, metrology, sim parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.action_harness.adapters.so101_physical import (
    measure_independent_pawn_placement,
)
from sim2claw.action_harness.adapters.so101_sim import (
    SO101PawnSimAdapter,
    _CausalActuatorPlant,
)
from sim2claw.action_harness.fiducial_calibration import (
    StaticFiducialAnchor,
    WorkspaceFiducialMap,
    bootstrap_workspace_fiducial_map_from_plane,
    calibrate_wrist_camera_from_apriltags,
    check_and_recalibrate_fixed_camera,
    default_pinhole_intrinsics,
    detect_apriltags_robust,
    detect_chessboard_grid_anchors,
    fuse_wrist_hand_eye_observations,
    invert_se3,
    make_se3,
    projection_matrix_from_k_and_se3,
    se3_delta_metrics,
    square_tag_corners_world,
)
from sim2claw.bench_closed_loop import BenchCameraCalibration, LiveSession
from sim2claw.robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    Waypoint,
    _orient_camera_frame,
    compile_trajectory,
)

from test_action_harness_adapters import _make_mock_live_session_kwargs
from test_robot_bench import SAMPLE_CAL, _FakeBus

CAL_PATH = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/calibration/bench_cameras_v1.json")
T01_BUNDLE = Path(
    "/Users/kelly/Developer/action-harness-worktrees/sim2claw/runs/sync-button/recordings/20261211T184300Z-180bfa24fc"
)
T01_DIR = Path(
    "/Users/kelly/Developer/action-harness-worktrees/sim2claw/runs/physical_ab_20261211/live_pilot_p3_a1/trial_01_b0_p3_to_a1_B_ff_on"
)
WORKCELL_CAL_PATH = Path(
    "/Users/kelly/Developer/action-harness-worktrees/world-forge/outputs/bundles/so101_pawn_bench_calibrated/workcell_description.json"
)


def _render_synthetic_tags_view(
    anchors: list[StaticFiducialAnchor],
    T_world_cam: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    *,
    width: int = 1280,
    height: int = 720,
    extra_tags: list[tuple[int, np.ndarray]] | None = None,
) -> np.ndarray:
    """Render crisp planar DICT_APRILTAG_36h11 markers using exact pinhole projection."""
    canvas = np.full((height, width, 3), 232, dtype=np.uint8)
    d36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    T_cw = invert_se3(T_world_cam)
    rvec, _ = cv2.Rodrigues(T_cw[:3, :3])
    tvec = T_cw[:3, 3]

    items: list[tuple[int, np.ndarray]] = [
        (int(a.tag_id), np.asarray(a.corners_world_m, dtype=np.float64))
        for a in anchors
        if a.tag_id is not None
    ]
    if extra_tags:
        items.extend(extra_tags)

    for tid, w_pts in items:
        # Render tag with explicit 1-cell white border pad so edge transitions sit exactly on dst corners
        marker = cv2.aruco.generateImageMarker(d36, tid, 240)
        marker_rgb = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        src = np.array([[0.0, 0.0], [240.0, 0.0], [240.0, 240.0], [0.0, 240.0]], dtype=np.float32)
        dst, _ = cv2.projectPoints(w_pts, rvec, tvec, K, dist)
        dst = dst.reshape(4, 2).astype(np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(marker_rgb, H, (width, height), borderValue=(232, 232, 232))
        mask = cv2.warpPerspective(np.full((240, 240), 255, dtype=np.uint8), H, (width, height))
        canvas[mask > 128] = warped[mask > 128]
    return canvas


def test_dynamic_apriltag_wrist_calibration_recovers_rubber_band_shifts_and_propagates() -> None:
    """Monte Carlo verification: rubber-band wrist shifts (+/-15 mm, +/-12 deg) recovered dynamically."""
    K, dist = default_pinhole_intrinsics(1280, 720, hfov_deg=78.0)
    a5 = StaticFiducialAnchor(
        anchor_id="board_bl_tag5",
        kind="apriltag_36h11",
        tag_id=5,
        role="static_workspace",
        size_m=0.024,
        corners_world_m=square_tag_corners_world((0.065, 0.720, 0.809), 0.024),
    )
    a2 = StaticFiducialAnchor(
        anchor_id="board_br_tag2",
        kind="apriltag_36h11",
        tag_id=2,
        role="static_workspace",
        size_m=0.024,
        corners_world_m=square_tag_corners_world((-0.025, 0.720, 0.809), 0.024),
    )
    a0_desk = StaticFiducialAnchor(
        anchor_id="desk_paper_tag0",
        kind="apriltag_36h11",
        tag_id=0,
        role="static_workspace",
        size_m=0.040,
        corners_world_m=square_tag_corners_world((0.020, 0.655, 0.809), 0.040),
    )
    a0_link = StaticFiducialAnchor(
        anchor_id="robot_elbow_tag0",
        kind="apriltag_36h11",
        tag_id=0,
        role="robot_link",  # Must NEVER be treated as static world anchor!
        size_m=0.020,
        corners_world_m=square_tag_corners_world((0.15, 0.85, 0.95), 0.020),
    )
    fmap = WorkspaceFiducialMap(
        map_id="bench_apriltags_v1",
        frame_id="bench_world",
        anchors=(a5, a2, a0_desk, a0_link),
    )

    T_world_grip = make_se3(np.diag([1.0, -1.0, -1.0]), [0.020, 0.695, 1.03])
    T_grip_cam_prior = make_se3(np.eye(3), [0.0, 0.0, 0.015])

    rng = np.random.default_rng(20261211)
    max_err_mm = 0.0
    max_err_deg = 0.0
    for trial in range(8):
        dt_m = rng.uniform(-0.014, 0.014, size=3)
        drot_rad = np.deg2rad(rng.uniform(-10.0, 10.0, size=3))
        R_shift, _ = cv2.Rodrigues(drot_rad)
        T_grip_cam_true = make_se3(R_shift, T_grip_cam_prior[:3, 3] + dt_m)
        T_wc_true = T_world_grip @ T_grip_cam_true

        # Include a rogue duplicate ID 0 (simulating a moving link tag) on trial 0!
        extra = (
            [(0, np.asarray(square_tag_corners_world((0.12, 0.77, 0.90), 0.014)))]
            if trial == 0
            else None
        )
        img = _render_synthetic_tags_view([a5, a2, a0_desk], T_wc_true, K, dist, extra_tags=extra)
        ext = calibrate_wrist_camera_from_apriltags(
            img,
            T_world_parent_4x4=T_world_grip,
            fiducial_map=fmap,
            K=K,
            dist_coeffs=dist,
            T_parent_cam_prior=T_grip_cam_prior,
        )
        assert ext.valid is True, ext.abstention_reason
        assert "robot_elbow_tag0" not in ext.anchors_used
        assert ext.reproj_rmse_px is not None and ext.reproj_rmse_px < 1.5
        err_mm, err_deg = se3_delta_metrics(np.asarray(ext.T_parent_cam_4x4), T_grip_cam_true)
        max_err_mm = max(max_err_mm, err_mm)
        max_err_deg = max(max_err_deg, err_deg)

        # Verify FK propagation to a new close-up pose (tags out of FOV) predicts board coordinates cleanly!
        T_wg_new = make_se3(np.diag([1.0, -1.0, -1.0]), [-0.030, 0.650, 0.92])
        prop = ext.predict_at_parent_pose(T_wg_new)
        true_pt = np.array([-0.032, 0.656, 0.809], dtype=np.float64)
        uv_pred = prop.project(true_pt)
        hit = prop.intersect_z_plane(uv_pred, 0.809)
        assert np.linalg.norm(hit - true_pt) * 1000.0 < 1.5

    assert max_err_mm < 2.0, f"max rubber-band recovery translation error {max_err_mm:.2f} mm"
    assert max_err_deg < 1.0, f"max rubber-band recovery rotation error {max_err_deg:.2f} deg"

    # Single-tag IPPE-Square + multi-frame SE(3) fusion test
    R_s, _ = cv2.Rodrigues(np.deg2rad([6.0, -7.0, 5.0]))
    T_gc_true = make_se3(R_s, [0.010, -0.009, 0.022])
    poses = [
        make_se3(np.diag([1.0, -1.0, -1.0]), [0.055, 0.720, 0.99]),
        make_se3(np.diag([1.0, -1.0, -1.0]), [0.072, 0.708, 1.01]),
    ]
    obs_pairs = [
        (_render_synthetic_tags_view([a5], Twg @ T_gc_true, K, dist), Twg)
        for Twg in poses
    ]
    fused = fuse_wrist_hand_eye_observations(
        obs_pairs,
        fiducial_map=fmap,
        K=K,
        dist_coeffs=dist,
        T_parent_cam_prior=T_grip_cam_prior,
    )
    assert fused.valid is True, fused.abstention_reason
    f_err_mm, f_err_deg = se3_delta_metrics(np.asarray(fused.T_parent_cam_4x4), T_gc_true)
    assert f_err_mm < 2.5 and f_err_deg < 1.2

    # Fail-closed abstention on blank frame (no tags visible)
    blank = np.full((720, 1280, 3), 200, dtype=np.uint8)
    bad = calibrate_wrist_camera_from_apriltags(
        blank, T_world_parent_4x4=T_world_grip, fiducial_map=fmap, K=K, dist_coeffs=dist
    )
    assert bad.valid is False
    assert bad.abstention_reason == "no_apriltags_detected"


def test_fixed_camera_bootstrap_drift_detection_and_recalibration() -> None:
    """Bootstrap static AprilTag map from plane, simulate camera bump, and dynamically re-anchor P."""
    K, dist = default_pinhole_intrinsics(1280, 720, hfov_deg=70.0)
    anchors = [
        StaticFiducialAnchor(
            anchor_id="tag_a",
            kind="apriltag_36h11",
            tag_id=5,
            role="static_workspace",
            size_m=0.032,
            corners_world_m=square_tag_corners_world((0.08, 0.72, 0.809), 0.032),
        ),
        StaticFiducialAnchor(
            anchor_id="tag_b",
            kind="apriltag_36h11",
            tag_id=1,
            role="static_workspace",
            size_m=0.032,
            corners_world_m=square_tag_corners_world((-0.07, 0.64, 0.809), 0.032),
        ),
    ]
    T_wc_nom = make_se3(np.diag([1.0, -1.0, -1.0]), [0.00, 0.68, 1.32])
    P_nom = projection_matrix_from_k_and_se3(K, invert_se3(T_wc_nom))
    img_nom = _render_synthetic_tags_view(anchors, T_wc_nom, K, dist)

    # 1. Auto-bootstrap static fiducial map from calibrated nominal camera + board Z
    boot_map = bootstrap_workspace_fiducial_map_from_plane(
        img_nom, cam_id="logitech_overhead", P_3x4=P_nom, plane_z_m=0.809, enable_upscale_pass=False
    )
    assert len(boot_map.static_apriltag_anchors) == 2

    # 2. Nominal check reports zero drift
    nom_rep = check_and_recalibrate_fixed_camera(
        img_nom, camera_id="logitech_overhead", P_current_3x4=P_nom, K=K, dist_coeffs=dist, fiducial_map=boot_map
    )
    assert nom_rep["status"] == "nominal_no_drift"
    assert nom_rep["drift_detected"] is False

    # 3. Bump fixed camera by 14 mm + 4.5 deg -> detects drift and dynamically re-anchors P!
    R_bump, _ = cv2.Rodrigues(np.deg2rad([2.5, -3.0, 2.0]))
    T_wc_bumped = make_se3(T_wc_nom[:3, :3] @ R_bump, T_wc_nom[:3, 3] + np.array([0.010, -0.008, 0.006]))
    img_bumped = _render_synthetic_tags_view(anchors, T_wc_bumped, K, dist)
    bump_rep = check_and_recalibrate_fixed_camera(
        img_bumped, camera_id="logitech_overhead", P_current_3x4=P_nom, K=K, dist_coeffs=dist, fiducial_map=boot_map
    )
    assert bump_rep["status"] == "recalibrated"
    assert bump_rep["drift_detected"] is True
    assert bump_rep["median_drift_px"] > 10.0
    assert bump_rep["reproj_rmse_px"] < 1.5


def test_real_t01_wrist_frame_apriltag_and_chessboard_detection() -> None:
    """Offline replay check on retained Dec 11 T01 wrist video: detects Tag 5 and board grid."""
    mov = T01_BUNDLE / "innomaker_312" / "video.mov"
    if not mov.is_file():
        pytest.skip("Retained T01 wrist video not present")
    cap = cv2.VideoCapture(str(mov))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 297)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    tags = detect_apriltags_robust(frame)
    assert any(t.tag_id == 5 and t.mean_edge_px >= 100.0 for t in tags)
    grid = detect_chessboard_grid_anchors(frame)
    assert grid is not None and grid["num_corners"] >= 9


def test_compile_trajectory_caps_true_smoothstep_peak_speed() -> None:
    """Verify smoothstep 1.5x peak factor prevents unfold_return from exceeding gateway 1.5 deg/tick cap."""
    q_start = [-16.0, -6.1, 13.1, 62.5, -15.2, 26.0]
    q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0]
    compiled = compile_trajectory(
        q_start,
        [Waypoint(label="unfold_return", target_deg=q_unfold, max_speed_deg_s=24.0, hold_s=0.30)],
        control_hz=20.0,
    )
    q_des = compiled["q_des"]
    max_step_per_tick = float(np.max(np.abs(np.diff(q_des[:, :5], axis=0))))
    # Peak speed must strictly respect max_speed_deg_s (24 deg/s = 1.20 deg/tick), well below 1.5 deg/tick!
    assert max_step_per_tick <= 1.22, f"Peak step {max_step_per_tick:.3f} deg/tick exceeds 24 deg/s cap!"


def test_live_session_attenuates_ff_near_folded_park_without_relaxing_sync_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for T02 safe_finalize_failed: FF overshoot into park clearance attenuates cleanly."""
    if not DEFAULT_SYSID_V2_MODEL.is_file():
        pytest.skip("SysID v2 model not present")
    from sim2claw.robot_bench import units_to_raw

    q_park = [0.04, -102.99, 93.32, -102.15, -75.82, 2.24]
    bus = _FakeBus(units_to_raw(SAMPLE_CAL, q_park))
    kwargs = _make_mock_live_session_kwargs(bus, monkeypatch)
    kwargs["use_sysid_v2"] = True
    kwargs["sysid_model_path"] = DEFAULT_SYSID_V2_MODEL

    q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0]
    with LiveSession(tmp_path / "park_ff_test", **kwargs) as sess:
        sess.move_to("unfold_high", q_unfold, max_speed_deg_s=24.0, hold_s=0.15)
        # Returning straight to exact folded park pose with SysID v2 FF MUST NOT raise clearance error!
        sess.move_to("park_rest", q_park, max_speed_deg_s=22.0, hold_s=0.20)
    assert sess.receipt is not None and sess.receipt["passed"] is True


def test_t01_independent_stereo_metrology_refinement() -> None:
    """Verify dark-wood base contact refinement & board-plane fallback on real T01 before/after frames."""
    if not (CAL_PATH.is_file() and (T01_DIR / "before_logitech_overhead.jpg").is_file()):
        pytest.skip("Retained T01 before/after frames not present")
    cal = BenchCameraCalibration.load(CAL_PATH)
    before = {
        "logitech_overhead": cv2.imread(str(T01_DIR / "before_logitech_overhead.jpg")),
        "innomaker_833": cv2.imread(str(T01_DIR / "before_innomaker_833.jpg")),
    }
    after = {
        "logitech_overhead": cv2.imread(str(T01_DIR / "after_logitech_overhead.jpg")),
        "innomaker_833": cv2.imread(str(T01_DIR / "after_innomaker_833.jpg")),
    }
    res = measure_independent_pawn_placement(
        before_frames=before,
        after_frames=after,
        cal=cal,
        pick_target_m=(0.0073, 0.6809, 0.82463),
        place_target_m=(0.032, 0.652, 0.82463),
    )
    assert res["available"] is True
    assert res["moved_detected"] is True
    assert res["upright"] is True
    assert "position_sources" in res
    # In T01, side-833 has overlapping pawn silhouettes (raw stereo reproj > 10 px); verify
    # calibrated overhead board-plane fallback rejects the side-833 pull and stays within 5 mm of true P3!
    if res["stereo_reproj_px"]["start_bot"] > 10.0:
        assert res["position_sources"]["start"] == "overhead_board_plane_fallback"
    assert res["start_offset_from_pick_target_mm"] is not None
    assert res["start_offset_from_pick_target_mm"] <= 5.0
    assert 6.0 <= res["displacement_mm"] <= 20.0


def test_sim_adapter_hybrid_v2_residual_delay_and_backlash_hysteresis() -> None:
    """Verify gear backlash play operator and calibrated residual-delay parity in SO101PawnSimAdapter."""
    plant = _CausalActuatorPlant(
        delay_s=np.full(6, 0.05),
        tau_s=np.full(6, 0.03),
        deadband=np.zeros(6),
        bias=np.zeros(6),
        vmax=np.full(6, 3.0),
        grav_enabled=False,
        sign_elbow=-1.0,
        sign_wrist=1.0,
        gp=np.zeros(6),
        ge=np.zeros(6),
        gw=np.zeros(6),
        backlash_half=np.array([np.deg2rad(0.5)] * 5 + [0.0]),
        residual_only=True,
    )
    q0 = np.zeros(6, dtype=np.float64)
    plant.reset(q0)
    # 1. Step +0.3 deg (inside +/-0.5 deg play band) -> output stays strictly at 0.0 deg!
    for _ in range(4):
        out = plant.step(np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0]), dt_s=0.05)
    assert abs(out[0]) < 1e-6
    # 2. Step +2.0 deg -> after 1-tick (50 ms) delay, output advances to 2.0 - 0.5 = 1.5 deg!
    out_delay = plant.step(np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dt_s=0.05)
    assert abs(out_delay[0]) < 0.01  # Still delayed by 1 tick
    out_moved = plant.step(np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dt_s=0.05)
    assert abs(out_moved[0] - 1.5) < 1e-3
    # 3. Reverse to +1.2 deg (within 1.5 +/- 0.5 play band) -> output holds at 1.5 deg!
    for _ in range(3):
        out_rev = plant.step(np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0]), dt_s=0.05)
    assert abs(out_rev[0] - 1.5) < 1e-3

    # Verify calibrated SO101PawnSimAdapter activates residual_only causal delay on sysid_compiled bundle
    if WORKCELL_CAL_PATH.is_file():
        ad = SO101PawnSimAdapter(workcell_path=WORKCELL_CAL_PATH, plant_mode="calibrated", seed=0)
        ad.validate_prerequisites(strict_calibrated=True)
        assert ad._plant is not None
        assert ad._plant.residual_only is True
