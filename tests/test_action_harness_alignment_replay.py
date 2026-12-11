"""Contract tests and real-recording replay tests for reusable alignment & post-grasp verification.

Strictly separates:
- Synthetic/offline contract checks (core ``alignment.py`` gates and mock adapter integration).
- Offline replay of retained physical recordings (``phase8`` warm success, ``T01`` and ``T02``
  daylight misses) — replay proves detector/localizer/alignment behavior on recorded pixels, NOT
  new physical bench execution.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.action_harness import (
    AlignmentPolicy,
    EndEffectorObservation,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    PrerequisiteError,
    TargetEstimate,
    compute_bounded_alignment_correction,
    sha256_file,
    sha256_of,
)
from sim2claw.action_harness.adapters.so101_physical import (
    SO101PhysicalBenchAdapter,
    measure_independent_pawn_placement,
)
from sim2claw.action_harness.lifecycle import ActionHarnessRunner
from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    detect_dark_pawns_epipolar,
    detect_pink_jaw_centroid,
    extract_frame_nearest_host_s,
    project_points,
)
from sim2claw.physical_gateway import GATEWAY_SCHEMA
from sim2claw.robot_bench import DEFAULT_CALIBRATION_PATH, RobotKinematics, _orient_camera_frame
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute

from test_bench_closed_loop import _make_synthetic_camera_matrix
from test_robot_bench import SAMPLE_CAL

CAL_PATH = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/calibration/bench_cameras_v1.json")
PHASE8_BUNDLE = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/recordings/20261211T093311Z-0f621be0fa")
PHASE8_TELEM = Path(
    "/Users/kelly/Developer/skill-bridge/runs/live-readonly-inspection-20261211/phase8_freeze_stall_pick_place/telemetry.jsonl"
)
T01_BUNDLE = Path(
    "/Users/kelly/Developer/action-harness-worktrees/sim2claw/runs/sync-button/recordings/20261211T184300Z-180bfa24fc"
)
T01_TELEM = Path(
    "/Users/kelly/Developer/action-harness-worktrees/sim2claw/runs/physical_ab_20261211/live_pilot_p3_a1/trial_01_b0_p3_to_a1_B_ff_on/telemetry.jsonl"
)
T02_BUNDLE = Path(
    "/Users/kelly/Developer/action-harness-worktrees/sim2claw/runs/sync-button/recordings/20261211T184528Z-444485977b"
)
T02_TELEM = Path(
    "/Users/kelly/Developer/action-harness-worktrees/sim2claw/runs/physical_ab_20261211/live_pilot_phase8_corridor/trial_01_b0_c2_to_c1_B_ff_on/telemetry.jsonl"
)


def _load_video_frame(bundle: Path, cam: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(bundle / cam / "video.mov"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx if frame_idx >= 0 else max(0, n + frame_idx))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    return _orient_camera_frame(cam, frame)


def test_alignment_core_gates_bounding_and_safe_abstention() -> None:
    cal_sha = "a" * 64
    now = 100.0
    anchor = (0.000, 0.685, 0.8246)
    target = TargetEstimate(
        target_id="obj_1",
        pose_world_m=anchor,
        frame_id="workcell_world",
        source_method="calibrated_vision",
        confidence=0.85,
        uncertainty_mm=2.2,
        reprojection_error_px=3.5,
        observed_monotonic_s=now - 0.5,
        max_age_s=10.0,
        calibration_id="cam_cal",
        calibration_sha256=cal_sha,
    )
    ee = EndEffectorObservation(
        pose_world_m=(0.000, 0.685, 0.868),
        observed_feature_kind="fixed_tip",
        confidence=0.80,
        observed_monotonic_s=now - 0.15,
        max_age_s=1.5,
        calibration_id="cam_cal",
        calibration_sha256=cal_sha,
        has_full_xy_observability=True,
    )
    pol = AlignmentPolicy(
        max_age_s=1.5,
        min_target_confidence=0.40,
        min_ee_confidence=0.40,
        max_reprojection_error_px=10.0,
        tolerance_m=0.0025,
        damping_gain=0.80,
        max_step_xy_m=0.010,
        max_cumulative_xy_m=0.015,
        fix_z=True,
    )

    # 1. Calibration SHA-256 mismatch -> fail-closed abstain
    d_bad_cal = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.006, -0.004, 0.005),
        target_estimate=target,
        ee_observation=ee,
        expected_calibration_sha256="b" * 64,
        now_monotonic_s=now,
        policy=pol,
    )
    assert d_bad_cal.action == "abstain"
    assert "calibration_sha256_mismatch" in d_bad_cal.reason

    # 2. Stale EE observation -> abstain
    d_stale = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.006, 0.0, 0.0),
        target_estimate=target,
        ee_observation=ee,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now + 5.0,
        policy=pol,
    )
    assert d_stale.action == "abstain"
    assert "stale_ee_observation" in d_stale.reason
    assert d_stale.fresh is False

    # 3. Low EE confidence -> abstain
    low_ee = EndEffectorObservation(
        pose_world_m=ee.pose_world_m,
        observed_feature_kind="fixed_tip",
        confidence=0.20,
        observed_monotonic_s=now - 0.1,
        max_age_s=1.5,
        calibration_id="cam_cal",
        calibration_sha256=cal_sha,
    )
    d_low = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.006, 0.0, 0.0),
        target_estimate=target,
        ee_observation=low_ee,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now,
        policy=pol,
    )
    assert d_low.action == "abstain"
    assert "low_ee_confidence" in d_low.reason

    # 4. Single-axis underconstrained (no full XY observability) -> abstain
    side_only = EndEffectorObservation(
        pose_world_m=ee.pose_world_m,
        observed_feature_kind="single_tip",
        confidence=0.90,
        observed_monotonic_s=now - 0.1,
        max_age_s=1.5,
        calibration_id="cam_cal",
        calibration_sha256=cal_sha,
        has_full_xy_observability=False,
    )
    d_1d = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.006, 0.0, 0.0),
        target_estimate=target,
        ee_observation=side_only,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now,
        policy=pol,
    )
    assert d_1d.action == "abstain"
    assert "insufficient_xy_observability" in d_1d.reason

    # 5. High target reprojection error -> abstain
    noisy_target = TargetEstimate(
        target_id=target.target_id,
        pose_world_m=anchor,
        frame_id="workcell_world",
        source_method="stereo_triangulated",
        confidence=0.70,
        uncertainty_mm=5.0,
        reprojection_error_px=15.4,
        observed_monotonic_s=now - 0.5,
        max_age_s=10.0,
        calibration_id="cam_cal",
        calibration_sha256=cal_sha,
    )
    d_reproj = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.006, 0.0, 0.0),
        target_estimate=noisy_target,
        ee_observation=ee,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now,
        policy=pol,
    )
    assert d_reproj.action == "abstain"
    assert "high_target_reprojection_error" in d_reproj.reason

    # 6. Feasibility / collision guard rejection -> abstain without moving
    d_feas = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.008, 0.0, 0.0),
        target_estimate=target,
        ee_observation=ee,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now,
        policy=pol,
        feasibility_check_fn=lambda _xyz: (False, "collision_margin_violated"),
    )
    assert d_feas.action == "abstain"
    assert "feasibility_guard_rejected:collision_margin_violated" in d_feas.reason
    assert d_feas.delta_xyz_m == (0.0, 0.0, 0.0)

    # 7. Within tolerance -> no-op
    d_tol = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.0012, -0.0010, 0.003),
        target_estimate=target,
        ee_observation=ee,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now,
        policy=pol,
    )
    assert d_tol.action == "within_tolerance"
    assert d_tol.delta_xyz_m == (0.0, 0.0, 0.0)

    # 8. Large residual -> damped, step-clamped to 10 mm, Z fixed to 0
    d_ok = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=anchor,
        raw_delta_xyz_m=(0.025, 0.0, 0.015),
        target_estimate=target,
        ee_observation=ee,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now,
        policy=pol,
        feasibility_check_fn=lambda _xyz: (True, "ok"),
    )
    assert d_ok.action == "apply_correction"
    assert d_ok.clamped is True
    assert d_ok.delta_xyz_m[2] == 0.0
    assert pytest.approx(d_ok.delta_xyz_m[0], abs=1e-6) == 0.010

    # 9. Cumulative clamping relative to anchor (already 12 mm away -> max +3 mm more)
    cur_shifted = (anchor[0] + 0.012, anchor[1], anchor[2])
    d_cum = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=cur_shifted,
        raw_delta_xyz_m=(0.010, 0.0, 0.0),
        target_estimate=target,
        ee_observation=ee,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now,
        policy=pol,
    )
    assert d_cum.action == "apply_correction"
    assert d_cum.clamped is True
    assert pytest.approx(d_cum.cumulative_correction_mm, abs=0.05) == 15.0
    assert pytest.approx(d_cum.delta_xyz_m[0], abs=1e-5) == 0.003


def test_physical_adapter_closed_loop_alignment_persists_decisions_and_post_grasp_verification(
    tmp_path: Path,
) -> None:
    """Offline mock session verifies pre-grasp alignment trims bias & writes audit artifacts."""
    P_ov = _make_synthetic_camera_matrix(
        np.array([0.02, 0.96, 1.38]), np.array([0.0, 0.68, 0.82]), fx=1150.0
    )
    P_83 = _make_synthetic_camera_matrix(
        np.array([-0.40, 0.56, 0.87]), np.array([0.0, 0.68, 0.84]), fx=1200.0
    )
    cam_p = tmp_path / "bench_cameras_v1.json"
    BenchCameraCalibration(
        projections={"logitech_overhead": P_ov, "innomaker_833": P_83},
        board_top_z_m=0.809131,
        reproj_rmse_px={"logitech_overhead": 0.4, "innomaker_833": 0.4},
        loo_3d_rmse_mm=0.35,
    ).save(cam_p)
    motor_p = tmp_path / "so101_follower.json"
    motor_p.write_text(json.dumps(SAMPLE_CAL), encoding="utf-8")
    mass_p = tmp_path / "follower_mass_profile_innomaker_v1.json"
    mass_p.write_text(json.dumps({"total_g": 1016.5}), encoding="utf-8")
    wc_sha = sha256_of(
        {
            "workcell_id": "so101_physical_bench_direct",
            "calibrations": {
                "bench_cameras": sha256_file(cam_p),
                "motor_eeprom": sha256_file(motor_p),
                "mass_profile": sha256_file(mass_p),
            },
        }
    )
    now = datetime.now(UTC)
    auth = PhysicalExecutionAuthorization(
        authorization_id="auth-alignment-unit",
        operator_id="unit_test_op",
        operator_ready=True,
        reviewed_gateway_schema=GATEWAY_SCHEMA,
        allowed_workcell_sha256=wc_sha,
        issued_utc=(now - timedelta(minutes=1)).isoformat(),
        expires_utc=(now + timedelta(minutes=20)).isoformat(),
        max_trials=3,
    )

    fk_bias_m = np.array([0.006, -0.004, 0.0], dtype=np.float64)

    class _AlignedMockSession:
        def __init__(self, out_dir: Path, **kwargs: Any) -> None:
            self.out_dir = Path(out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.record_cameras = True
            self.kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=SAMPLE_CAL)
            self.start_deg = np.array([0.04, -102.99, 93.32, -102.15, -75.82, 2.24])
            self.measured_deg = self.start_deg.copy()
            self.latched_grip_pct: float | None = None
            self.servo_events: list[dict[str, Any]] = []
            self.moves: list[str] = []
            self.receipt: dict[str, Any] | None = None

        def __enter__(self) -> "_AlignedMockSession":
            return self

        def snapshot_live(
            self,
            *,
            cams: tuple[str, ...] = ("logitech_overhead", "innomaker_833"),
            min_host_s: float | None = None,
            wait_timeout_s: float = 0.55,
        ) -> dict[str, dict[str, Any]]:
            import time as _time

            del min_host_s, wait_timeout_s
            fk = self.kin.fk(self.measured_deg)
            fk_c2 = self.kin.fk(list(self.measured_deg[:5]) + [2.0])
            fixed_ref = (
                0.5 * (np.asarray(fk_c2["fixed_tip_xyz_m"]) + np.asarray(fk_c2["moving_tip_xyz_m"]))
                + fk_bias_m
            )
            open_mid = (
                0.5 * (np.asarray(fk["fixed_tip_xyz_m"]) + np.asarray(fk["moving_tip_xyz_m"]))
                + fk_bias_m
            )
            now_s = _time.monotonic()
            out: dict[str, dict[str, Any]] = {}
            for cam in cams:
                if cam not in ("logitech_overhead", "innomaker_833"):
                    continue
                img = np.full((1080, 1920, 3), 25, dtype=np.uint8)
                P = P_ov if cam == "logitech_overhead" else P_83
                if len(self.moves) > 0:
                    uv = project_points(P, fixed_ref if cam == "logitech_overhead" else open_mid)
                    pt = (int(round(uv[0])), int(round(uv[1] - 12)))
                    if 20 <= pt[0] < 1900 and 20 <= pt[1] < 1060:
                        cv2.circle(img, pt, 16, (120, 45, 220), -1)
                out[cam] = {
                    "image": img,
                    "frame": len(self.moves) + 1,
                    "host_monotonic_s": now_s,
                    "age_ms": 12.0,
                }
            return out

        def move_to(self, label: str, target_deg: Any = None, **kwargs: Any) -> dict[str, Any]:
            self.moves.append(label)
            if target_deg is not None:
                self.measured_deg = np.asarray(target_deg, dtype=np.float64).copy()
            if label.startswith("grasp_close"):
                self.measured_deg[5] = 6.2
                self.latched_grip_pct = 4.0
            elif label == "release_open":
                self.latched_grip_pct = None
            elif kwargs.get("grip_contact_latch") and self.latched_grip_pct is not None:
                self.measured_deg[5] = 6.2
            return {
                "label": label,
                "measured_deg": self.measured_deg.tolist(),
                "desired_deg": self.measured_deg.tolist(),
                "latched_grip_pct": self.latched_grip_pct,
            }

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            self.receipt = {
                "passed": True,
                "errors": [],
                "after_passive": {"all_six_torque_off": True},
                "tracking_summary": {"arm5_rmse_deg": 0.45, "duration_s": 8.0},
                "servo_events": self.servo_events,
            }

    out_dir = tmp_path / "aligned_run"
    ad = SO101PhysicalBenchAdapter(
        out_dir=out_dir,
        use_sysid_v2=False,
        cam_cal_path=cam_p,
        motor_cal_path=motor_p,
        mass_profile_path=mass_p,
        open_grip_pct=22.0,
        session_factory=_AlignedMockSession,
    )
    req = PickPlaceTaskRequest(
        task_id="aligned_mock_pick",
        object_id="pawn_target",
        pick_pose_hint_m=(0.0005, 0.6874, 0.82463),
        place_pose_target_m=(-0.03249, 0.69608, 0.82463),
        allow_visual_servo=True,
        max_visual_servo_iters=2,
        max_grasp_retries=0,
    )
    rec = ActionHarnessRunner().run(ad, req, physical_auth=auth)
    assert rec.passed is True

    decisions_data = json.loads((out_dir / "alignment_decisions.json").read_text(encoding="utf-8"))
    assert decisions_data["calibration_sha256"] == sha256_file(cam_p)
    assert any(d["action"] == "apply_correction" for d in decisions_data["decisions"])
    # Bias (+6 mm X, -4 mm Y) should have been cancelled toward (-6 mm X, +4 mm Y) offset!
    anchor = np.array(decisions_data["anchor_pick_xyz_m"])
    final_pick = np.array(decisions_data["final_pick_xyz_m"])
    expected_pick = anchor - fk_bias_m
    assert np.linalg.norm((final_pick - expected_pick)[:2]) * 1000.0 < 2.5

    pgv = json.loads((out_dir / "post_grasp_verification.json").read_text(encoding="utf-8"))
    assert pgv["observed_contact"] is True
    assert pgv["observed_lift_held"] is True
    assert pgv["uses_independent_sensors"] is False
    assert pgv["abstention_reason"] == "independent_stereo_metrology_unavailable"

    # Left alcove wall guardrail MUST refuse column-1 targets (x > max_safe_x_m = 0.020 m) fail-closed!
    req_col1 = PickPlaceTaskRequest(
        task_id="forbidden_col1_pick",
        object_id="pawn_target",
        pick_pose_hint_m=(0.035, 0.676, 0.82463),
        place_pose_target_m=(-0.032, 0.656, 0.82463),
    )
    ad_col1 = SO101PhysicalBenchAdapter(
        out_dir=tmp_path / "col1_refused",
        use_sysid_v2=False,
        cam_cal_path=cam_p,
        motor_cal_path=motor_p,
        mass_profile_path=mass_p,
        session_factory=_AlignedMockSession,
    )
    with pytest.raises(PrerequisiteError, match="left alcove wall"):
        ActionHarnessRunner().run(ad_col1, req_col1, physical_auth=auth)


def test_replay_phase8_success_warm_lighting(tmp_path: Path) -> None:
    """Offline replay of retained warm-lighting successful physical run (phase8)."""
    if not (CAL_PATH.is_file() and (PHASE8_BUNDLE / "logitech_overhead" / "video.mov").is_file() and PHASE8_TELEM.is_file()):
        pytest.skip("Retained phase8 physical recording not present")

    cal = BenchCameraCalibration.load(CAL_PATH)
    cal_sha = sha256_file(CAL_PATH)
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=json.loads(DEFAULT_CALIBRATION_PATH.read_text()))
    rows = [json.loads(line) for line in PHASE8_TELEM.read_text().splitlines() if line.strip()]
    r0 = rows[0]
    rp = [r for r in rows if "servo_settle_a0_i0" in str(r["phase"])][-1]

    # 1. Target localization accuracy on unobstructed start frame vs phase8 actual open_mid_fk [-37.1, 685.6]
    ov0 = _load_video_frame(PHASE8_BUNDLE, "logitech_overhead", 2)
    s80 = _load_video_frame(PHASE8_BUNDLE, "innomaker_833", 2)
    pawns = detect_dark_pawns_epipolar(ov0, s80, cal, grasp_height_above_board_m=0.0155)
    assert len(pawns) >= 1
    gt_pick = np.array([-0.03249, 0.69608, 0.82463])
    gt_open_mid = np.array([-0.0371, 0.6856, 0.82463])
    nearest = min(pawns, key=lambda c: float(np.linalg.norm(np.array(c["xyz_grasp_m"][:2]) - gt_open_mid[:2])))
    err_mm = float(np.linalg.norm(np.array(nearest["xyz_grasp_m"][:2]) - gt_open_mid[:2]) * 1000.0)
    assert err_mm <= 3.5, f"phase8 zero-parallax pawn center error too high: {err_mm:.2f} mm"

    # 2. Jaw detection in warm lighting: overhead sees 1-blob fixed_tip matching closed_2pct_fk!
    f_ov, _, _ = extract_frame_nearest_host_s(PHASE8_BUNDLE / "logitech_overhead", float(rp["host_monotonic_s"]))
    f_83, _, _ = extract_frame_nearest_host_s(PHASE8_BUNDLE / "innomaker_833", float(rp["host_monotonic_s"]))
    img_ov = _orient_camera_frame("logitech_overhead", f_ov)
    img_83 = _orient_camera_frame("innomaker_833", f_83)
    q = rp["measured_deg"]
    fk_c2 = kin.fk(q[:5] + [2.0])
    fixed_ref = 0.5 * (np.asarray(fk_c2["fixed_tip_xyz_m"]) + np.asarray(fk_c2["moving_tip_xyz_m"]))
    fk_open = kin.fk(q)
    open_mid = 0.5 * (np.asarray(fk_open["fixed_tip_xyz_m"]) + np.asarray(fk_open["moving_tip_xyz_m"]))
    fk_c6 = kin.fk(q[:5] + [6.0])
    closed_pinch = 0.5 * (np.asarray(fk_c6["fixed_tip_xyz_m"]) + np.asarray(fk_c6["moving_tip_xyz_m"]))

    pred_ov_ref = cal.project("logitech_overhead", fixed_ref)
    pred_83_om = cal.project("innomaker_833", open_mid)
    det_ov = detect_pink_jaw_centroid(
        img_ov, "logitech_overhead", roi_center=(float(pred_ov_ref[0]), float(pred_ov_ref[1])), roi_radius_px=130, bg_bgr=ov0
    )
    det_83 = detect_pink_jaw_centroid(
        img_83, "innomaker_833", roi_center=(float(pred_83_om[0]), float(pred_83_om[1])), roi_radius_px=170, bg_bgr=s80
    )
    assert det_ov is not None
    assert det_ov["lighting_branch"] == "warm_crimson"
    assert det_ov["observed_feature_kind"] == "fixed_tip"
    assert np.hypot(det_ov["u"] - pred_ov_ref[0], det_ov["v"] - pred_ov_ref[1]) <= 10.0
    assert det_83 is not None
    assert det_83["observed_feature_kind"] == "open_midpoint"

    # Feature-matched residual should NOT produce the old ~11 mm Y phantom offset!
    target_above = np.array([gt_pick[0], gt_pick[1], closed_pinch[2]])
    des_ov = cal.project("logitech_overhead", target_above) + (pred_ov_ref - cal.project("logitech_overhead", closed_pinch))
    duv_ov = des_ov - np.array([det_ov["u"], det_ov["v"]])
    raw_delta = cal.solve_3d_delta_from_uv_residuals(closed_pinch, {"logitech_overhead": duv_ov.tolist()}, fix_z=True)
    assert float(np.linalg.norm(raw_delta[:2]) * 1000.0) <= 5.0

    # Feed into core alignment decision
    now_s = float(rp["host_monotonic_s"]) + 0.05
    dec = compute_bounded_alignment_correction(
        anchor_target_m=gt_pick,
        current_target_m=gt_pick,
        raw_delta_xyz_m=raw_delta,
        target_estimate=TargetEstimate(
            target_id="pawn_phase8",
            pose_world_m=tuple(float(v) for v in nearest["xyz_grasp_m"]),
            frame_id="bench_world",
            source_method=nearest["source"],
            confidence=nearest["confidence"],
            uncertainty_mm=cal.loo_3d_rmse_mm,
            reprojection_error_px=cal.reproj_rmse_px["logitech_overhead"],
            observed_monotonic_s=float(r0["host_monotonic_s"]),
            max_age_s=120.0,
            calibration_id="bench_cameras",
            calibration_sha256=cal_sha,
        ),
        ee_observation=EndEffectorObservation(
            pose_world_m=tuple(float(v) for v in closed_pinch),
            observed_feature_kind=det_ov["observed_feature_kind"],
            confidence=det_ov["confidence"],
            observed_monotonic_s=float(rp["host_monotonic_s"]),
            max_age_s=1.5,
            calibration_id="bench_cameras",
            calibration_sha256=cal_sha,
            has_full_xy_observability=True,
        ),
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now_s,
    )
    assert dec.action in ("within_tolerance", "apply_correction")
    assert float(np.linalg.norm(dec.delta_xyz_m[:2]) * 1000.0) <= 4.0


def test_replay_t01_miss_daylight_jaw_detection_and_targeting_bias_fix(tmp_path: Path) -> None:
    """Offline replay of retained daylight miss T01 (P3 -> a1)."""
    if not (CAL_PATH.is_file() and (T01_BUNDLE / "logitech_overhead" / "video.mov").is_file() and T01_TELEM.is_file()):
        pytest.skip("Retained T01 physical recording not present")

    cal = BenchCameraCalibration.load(CAL_PATH)
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=json.loads(DEFAULT_CALIBRATION_PATH.read_text()))
    rows = [json.loads(line) for line in T01_TELEM.read_text().splitlines() if line.strip()]
    rp = [r for r in rows if "servo_probe_a0" in str(r["phase"])][-1]

    ov0 = _load_video_frame(T01_BUNDLE, "logitech_overhead", 2)
    s80 = _load_video_frame(T01_BUNDLE, "innomaker_833", 2)
    ov_end = _load_video_frame(T01_BUNDLE, "logitech_overhead", -3)
    s8_end = _load_video_frame(T01_BUNDLE, "innomaker_833", -3)

    # 1. Daylight overhead jaw detection (previously 0/2 None!) now succeeds cleanly at <= 5 px!
    f_ov, _, _ = extract_frame_nearest_host_s(T01_BUNDLE / "logitech_overhead", float(rp["host_monotonic_s"]))
    f_83, _, _ = extract_frame_nearest_host_s(T01_BUNDLE / "innomaker_833", float(rp["host_monotonic_s"]))
    img_ov = _orient_camera_frame("logitech_overhead", f_ov)
    img_83 = _orient_camera_frame("innomaker_833", f_83)
    q = rp["measured_deg"]
    fk_c2 = kin.fk(q[:5] + [2.0])
    fixed_ref = 0.5 * (np.asarray(fk_c2["fixed_tip_xyz_m"]) + np.asarray(fk_c2["moving_tip_xyz_m"]))
    fk_open = kin.fk(q)
    open_mid = 0.5 * (np.asarray(fk_open["fixed_tip_xyz_m"]) + np.asarray(fk_open["moving_tip_xyz_m"]))
    pred_ov = cal.project("logitech_overhead", fixed_ref)
    pred_83 = cal.project("innomaker_833", open_mid)

    det_ov = detect_pink_jaw_centroid(
        img_ov, "logitech_overhead", roi_center=(float(pred_ov[0]), float(pred_ov[1])), roi_radius_px=130, bg_bgr=ov0
    )
    det_83 = detect_pink_jaw_centroid(
        img_83, "innomaker_833", roi_center=(float(pred_83[0]), float(pred_83[1])), roi_radius_px=170, bg_bgr=s80
    )
    assert det_ov is not None
    assert det_ov["lighting_branch"] == "daylight_pink"
    assert det_ov["observed_feature_kind"] == "fixed_tip"
    assert det_ov["confidence"] >= 0.50
    assert np.hypot(det_ov["u"] - pred_ov[0], det_ov["v"] - pred_ov[1]) <= 5.0
    assert det_83 is not None
    assert det_83["observed_feature_kind"] == "open_midpoint"

    # 2. Zero-parallax target localization eliminates T01's +10 mm bias on P3 (true P3 center near [+2, 672] mm)
    pawns_start = detect_dark_pawns_epipolar(ov0, s80, cal, grasp_height_above_board_m=0.0155)
    p3_start = pawns_start[0]
    assert p3_start["source"] in ("stereo_triangulated", "overhead_base_to_waist")
    # T01's biased target was [+12.0, 685.5] mm; zero-parallax P3 center is ~10 mm further back/right.
    assert -0.002 <= p3_start["xyz_grasp_m"][0] <= 0.008
    assert 0.665 <= p3_start["xyz_grasp_m"][1] <= 0.680

    # 3. Post-nudge re-track on T01_end cleanly tracks P3 ~9-10 mm left (around [-2.1, 681.2] mm)
    pawns_end = detect_dark_pawns_epipolar(ov_end, s8_end, cal, grasp_height_above_board_m=0.0155)
    p3_end = pawns_end[0]
    nudge_mm = float(np.linalg.norm(np.array(p3_end["xyz_grasp_m"][:2]) - np.array(p3_start["xyz_grasp_m"][:2])) * 1000.0)
    assert 6.0 <= nudge_mm <= 18.0

    # 4. Independent stereo metrology confirms miss (upright nudge, nowhere near a1=[+32, 652])
    metro = measure_independent_pawn_placement(
        before_frames={"logitech_overhead": ov0, "innomaker_833": s80},
        after_frames={"logitech_overhead": ov_end, "innomaker_833": s8_end},
        cal=cal,
        pick_target_m=(0.012, 0.6855, 0.82463),
        place_target_m=(0.032, 0.652, 0.82463),
        out_proof_path=tmp_path / "t01_metro.jpg",
    )
    assert metro["uses_robot_encoders"] is False
    assert metro["upright"] is True
    assert metro["placement_error_mm"] is not None and metro["placement_error_mm"] > 30.0


def test_replay_t02_miss_daylight_jaw_detection_and_retry_retrack_safety() -> None:
    """Offline replay of retained daylight miss T02 (P0 -> c1) + SyncRoute abstention check."""
    if not (CAL_PATH.is_file() and (T02_BUNDLE / "logitech_overhead" / "video.mov").is_file() and T02_TELEM.is_file()):
        pytest.skip("Retained T02 physical recording not present")

    cal = BenchCameraCalibration.load(CAL_PATH)
    cal_sha = sha256_file(CAL_PATH)
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=json.loads(DEFAULT_CALIBRATION_PATH.read_text()))
    rows = [json.loads(line) for line in T02_TELEM.read_text().splitlines() if line.strip()]
    rp = [r for r in rows if "servo_probe_a0" in str(r["phase"])][-1]

    ov0 = _load_video_frame(T02_BUNDLE, "logitech_overhead", 2)
    s80 = _load_video_frame(T02_BUNDLE, "innomaker_833", 2)
    ov_end = _load_video_frame(T02_BUNDLE, "logitech_overhead", -3)
    s8_end = _load_video_frame(T02_BUNDLE, "innomaker_833", -3)

    # 1. Daylight overhead jaw detection (previously 0/2 None!) now succeeds within <= 6 px!
    f_ov, _, _ = extract_frame_nearest_host_s(T02_BUNDLE / "logitech_overhead", float(rp["host_monotonic_s"]))
    f_83, _, _ = extract_frame_nearest_host_s(T02_BUNDLE / "innomaker_833", float(rp["host_monotonic_s"]))
    img_ov = _orient_camera_frame("logitech_overhead", f_ov)
    img_83 = _orient_camera_frame("innomaker_833", f_83)
    q = rp["measured_deg"]
    fk_c2 = kin.fk(q[:5] + [2.0])
    fixed_ref = 0.5 * (np.asarray(fk_c2["fixed_tip_xyz_m"]) + np.asarray(fk_c2["moving_tip_xyz_m"]))
    fk_open = kin.fk(q)
    open_mid = 0.5 * (np.asarray(fk_open["fixed_tip_xyz_m"]) + np.asarray(fk_open["moving_tip_xyz_m"]))
    pred_ov = cal.project("logitech_overhead", fixed_ref)
    pred_83 = cal.project("innomaker_833", open_mid)

    det_ov = detect_pink_jaw_centroid(
        img_ov, "logitech_overhead", roi_center=(float(pred_ov[0]), float(pred_ov[1])), roi_radius_px=130, bg_bgr=ov0
    )
    det_83 = detect_pink_jaw_centroid(
        img_83, "innomaker_833", roi_center=(float(pred_83[0]), float(pred_83[1])), roi_radius_px=170, bg_bgr=s80
    )
    assert det_ov is not None
    assert det_ov["lighting_branch"] == "daylight_pink"
    assert det_ov["observed_feature_kind"] == "fixed_tip"
    assert np.hypot(det_ov["u"] - pred_ov[0], det_ov["v"] - pred_ov[1]) <= 6.0
    assert det_83 is not None
    assert det_83["observed_feature_kind"] == "open_midpoint"

    # 2. Exposes T02's targeting offset on P0 and tracks the ~15 mm post-nudge displacement!
    pawns_start = detect_dark_pawns_epipolar(ov0, s80, cal, grasp_height_above_board_m=0.0155)
    pawns_end = detect_dark_pawns_epipolar(ov_end, s8_end, cal, grasp_height_above_board_m=0.0155)
    p0_start = min(pawns_start, key=lambda c: c["xyz_grasp_m"][0])
    p0_end = min(pawns_end, key=lambda c: c["xyz_grasp_m"][0])
    # Before T02: P0 near [-30.2, 643.2] mm; after T02 graze: pushed left near [-43.0, 652.5] mm!
    shift_mm = float(np.linalg.norm(np.array(p0_end["xyz_grasp_m"][:2]) - np.array(p0_start["xyz_grasp_m"][:2])) * 1000.0)
    assert shift_mm >= 10.0

    # 3. SyncRoute feasibility gate MUST safely abstain if retry tries to chase into a blocked pose!
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    from sim2claw.bench_closed_loop import solve_pinch_ik

    def _sync_feas_26pct(xyz: Any) -> tuple[bool, str]:
        p = np.asarray(xyz, dtype=np.float64)
        q_pre = solve_pinch_ik(kin, [p[0], p[1], p[2] + 0.044], gripper_pct=26.0, seed_deg=[-25, -16, 22, 70, -15, 26.0], pitch_deg=21.0)
        q_desc = solve_pinch_ik(kin, p, gripper_pct=26.0, seed_deg=q_pre, pitch_deg=10.0)
        for q_test in (q_pre, q_desc):
            try:
                route.check_observation(q_test)
            except Exception as exc:
                return False, str(exc)
        return True, "ok"

    # Moving toward P1 / brown_pawn_d1 ([-0.014, 0.631, 0.8246]) at 26% MUST be rejected & abstained!
    now_s = 50.0
    t_est = TargetEstimate(
        target_id="pawn_p0_nudged",
        pose_world_m=(-0.014, 0.631, 0.8246),
        frame_id="bench_world",
        source_method="stereo_triangulated",
        confidence=0.80,
        uncertainty_mm=2.2,
        reprojection_error_px=4.0,
        observed_monotonic_s=now_s - 0.2,
        max_age_s=10.0,
        calibration_id="bench_cameras",
        calibration_sha256=cal_sha,
    )
    ee_obs = EndEffectorObservation(
        pose_world_m=(-0.025, 0.640, 0.868),
        observed_feature_kind="retry_board_retrack",
        confidence=0.80,
        observed_monotonic_s=now_s - 0.2,
        max_age_s=5.0,
        calibration_id="bench_cameras",
        calibration_sha256=cal_sha,
    )
    dec = compute_bounded_alignment_correction(
        anchor_target_m=(-0.024, 0.638, 0.8246),
        current_target_m=(-0.024, 0.638, 0.8246),
        raw_delta_xyz_m=(0.010, -0.007, 0.0),
        target_estimate=t_est,
        ee_observation=ee_obs,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=now_s,
        policy=AlignmentPolicy(damping_gain=1.0, max_step_xy_m=0.020, max_cumulative_xy_m=0.025),
        feasibility_check_fn=_sync_feas_26pct,
        mode="retry_retrack",
    )
    assert dec.action == "abstain"
    assert "feasibility_guard_rejected" in dec.reason
