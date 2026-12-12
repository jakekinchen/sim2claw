"""Unit and offline physical-recording replay tests for targeting v2 (Phase 0-2).

Covers:
  1. Cross-morphology ``compute_twin_grasp_spec`` (SO-101 hinge jaw + Cartesian gantry suction).
  2. Real Trial 1 overhead metrology fix (line-312 single-cam waist-plane symmetry).
  3. Real Trial 4 Set-of-Mark candidate proposal, overlay rendering, valid & fail-closed VLM parsing.
  4. Real Trials 1-4 ``innomaker_312`` wrist detector + StationaryDwellGate + corridor gate + IBVS.
  5. Constant-pitch Cartesian Z straightness + gravity-assisted elbow FF damping on Trial 4.
  6. End-to-end offline ``SO101PhysicalBenchAdapter`` lifecycle with twin release & wrist IBVS.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.action_harness import (
    ActionHarnessRunner,
    InPlaceBenchmarkConfig,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    ProofClass,
    SetOfMarkSelector,
    StationaryDwellGate,
    WristIBVSPolicy,
    WristPreClosePocketPolicy,
    build_in_place_task_request,
    build_som_prompt_payload,
    classify_grasp_latch,
    compute_grasp_aperture_band,
    compute_pre_close_retract_decision,
    compute_release_command_from_latch,
    compute_twin_grasp_spec,
    compute_wrist_ibvs_decision,
    evaluate_in_place_benchmark,
    evaluate_pre_close_pocket_gate,
    evaluate_wrist_corridor_gate,
    parse_and_validate_som_selection,
    render_set_of_mark_overlay,
)
from sim2claw.action_harness.adapters.so101_physical import (
    SO101PhysicalBenchAdapter,
    measure_in_place_pawn_return,
    measure_independent_pawn_placement,
    propose_som_candidates_from_overhead,
    so101_aperture_to_grip_pct,
)
from sim2claw.action_harness.physical_ab_runner import run_physical_in_place_benchmark
from sim2claw.bench_closed_loop import (
    DEFAULT_BENCH_CAM_CAL,
    DEFAULT_WRIST_CONSTANT_PITCH_DESCENT_SHIFT_UV,
    DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
    DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV,
    BenchCameraCalibration,
    RobotKinematics,
    build_board_grounded_zero_skew_calibration,
    compile_cartesian_z_waypoints,
    compile_trajectory,
    compute_jaw_frame_wrist_jacobian,
    detect_pink_jaw_centroid,
    detect_wrist_grasp_retention,
    detect_wrist_jaw_and_target,
    detect_wrist_pre_close_pocket,
    extract_frame_nearest_host_s,
    fit_board_plane_abc,
    fit_zero_skew_pinhole_projection,
    load_calibration,
    solve_pinch_ik,
)
from sim2claw.physical_gateway import GATEWAY_SCHEMA
from sim2claw.robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    SysIDv2Feedforward,
    Waypoint,
    _orient_camera_frame,
)
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute

SIM2CLAW_WT = Path(__file__).resolve().parents[1]
WF_BUNDLES = Path("/Users/kelly/Developer/action-harness-worktrees/world-forge/outputs/bundles")
SO101_WORKCELL = WF_BUNDLES / "so101_pawn_bench_calibrated" / "workcell_description.json"
GANTRY_WORKCELL = WF_BUNDLES / "cartesian_gantry_cell" / "workcell_description.json"
STUDY_DIR = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "live_ab_option1_c1_c2"
BENCH_CAM_CAL = (
    DEFAULT_BENCH_CAM_CAL
    if DEFAULT_BENCH_CAM_CAL.is_file()
    else Path("/Users/kelly/Developer/sim2claw/runs/sync-button/calibration/bench_cameras_v1.json")
)


def test_twin_grasp_spec_cross_morphology_so101_and_gantry() -> None:
    if not SO101_WORKCELL.is_file() or not GANTRY_WORKCELL.is_file():
        pytest.skip("World Forge workcell bundles unavailable")

    so101_wc = json.loads(SO101_WORKCELL.read_text(encoding="utf-8"))
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    spec = compute_twin_grasp_spec(
        so101_wc,
        "pawn_target",
        aperture_to_command_fn=lambda w_m: so101_aperture_to_grip_pct(kin, w_m),
        command_units_override="pct",
    )
    assert spec.gripper_kind == "hinge_jaw"
    assert spec.object_grasp_width_m == pytest.approx(0.0112, abs=1e-4)
    assert spec.object_clear_width_m == pytest.approx(0.0124, abs=1e-4)
    # Approach captures pawn + pads + 2*uncertainty (~30 mm -> ~18%), release stays tight (~21.4 mm -> ~12.5%)
    assert 15.0 <= spec.approach_open_command <= 21.0
    assert 10.0 <= spec.release_open_command <= 15.0
    assert spec.release_open_command < spec.approach_open_command
    rel_from_latch = compute_release_command_from_latch(spec, latched_command=9.16, min_delta_past_latch=4.5)
    assert 13.0 <= rel_from_latch <= 15.0  # tightly bounded (< 26% hardcoded!)

    # Completely different morphology: 4-DOF Cartesian prismatic gantry with vacuum suction
    gantry_wc = json.loads(GANTRY_WORKCELL.read_text(encoding="utf-8"))
    g_spec = compute_twin_grasp_spec(gantry_wc, "target_puck")
    assert g_spec.gripper_kind == "suction"
    assert g_spec.approach_open_width_m is None
    assert g_spec.release_open_command == pytest.approx(0.0)
    assert g_spec.pinch_ref_command == pytest.approx(1.0)
    assert compute_release_command_from_latch(g_spec, latched_command=1.0) == pytest.approx(0.0)


def test_trial1_single_cam_metrology_fix_matches_calibrated_twin() -> None:
    t1_dir = STUDY_DIR / "trial_01_b0_p0_c1_to_c2_B_ff_on"
    if not (t1_dir / "before_logitech_overhead.jpg").is_file() or not BENCH_CAM_CAL.is_file():
        pytest.skip("Saved Trial 1 images or camera calibration unavailable")

    cal = BenchCameraCalibration.load(BENCH_CAM_CAL)
    before_ov = cv2.imread(str(t1_dir / "before_logitech_overhead.jpg"))
    after_ov = cv2.imread(str(t1_dir / "after_logitech_overhead.jpg"))
    before_833 = cv2.imread(str(t1_dir / "before_innomaker_833.jpg"))
    after_833 = cv2.imread(str(t1_dir / "after_innomaker_833.jpg"))
    assert before_ov is not None and after_ov is not None and before_833 is not None and after_833 is not None

    rec = json.loads((t1_dir / "physical_ab_trial.json").read_text(encoding="utf-8"))
    res = measure_independent_pawn_placement(
        before_frames={"logitech_overhead": before_ov, "innomaker_833": before_833},
        after_frames={"logitech_overhead": after_ov, "innomaker_833": after_833},
        cal=cal,
        pick_target_m=rec["pick_target_m"],
        place_target_m=rec["place_target_m"],
    )
    assert res["moved_detected"] is True
    assert res["upright"] is True
    # Fixing the height=0.0 vs waist-15.5mm asymmetry removes +11.7 mm bias -> ~13.34 mm (within 15 mm!)
    assert res["placement_error_mm"] is not None
    assert 10.0 <= float(res["placement_error_mm"]) <= 15.5


def test_set_of_mark_replay_on_real_trial4_overhead_and_fail_closed_validation() -> None:
    t4_ov_path = STUDY_DIR / "trial_04_b0_p1_c2_to_c1_B_ff_on" / "before_logitech_overhead.jpg"
    if not t4_ov_path.is_file() or not BENCH_CAM_CAL.is_file():
        pytest.skip("Saved Trial 4 overhead image unavailable")

    cal = BenchCameraCalibration.load(BENCH_CAM_CAL)
    img = cv2.imread(str(t4_ov_path))
    assert img is not None

    cands = propose_som_candidates_from_overhead(
        img,
        cal,
        named_slots_xyz_m={"c1_empty": (-0.0320, 0.7030, 0.8230)},
    )
    objs = [c for c in cands if c.kind == "object"]
    slots = [c for c in cands if c.kind == "slot"]
    # Trial 4 had 4 standing dark pawns along rank 2 (b2, c2, d2, e2) plus slot c1
    assert len(objs) >= 4
    assert len(slots) == 1

    # Find the candidate closest to c2 (-0.0435, 0.6570) using base-referenced waist ray
    c2_cand = min(
        objs,
        key=lambda c: float(np.hypot(c.world_xyz_m[0] - (-0.0435), c.world_xyz_m[1] - 0.6570)),  # type: ignore[index]
    )
    err_c2_mm = float(np.hypot(c2_cand.world_xyz_m[0] - (-0.0435), c2_cand.world_xyz_m[1] - 0.6570) * 1e3)  # type: ignore[index]
    assert err_c2_mm < 5.0

    prompt = build_som_prompt_payload(cands, "Pick the pawn on c2 and place it on c1_empty.")
    assert len(prompt["objects"]) == len(objs)
    assert len(prompt["slots"]) == 1

    # Valid discrete selection -> grounded TargetEstimate
    def _mock_vlm_ok(overlay: np.ndarray, payload: Any) -> str:
        assert overlay.shape == img.shape
        return json.dumps(
            {
                "pick_mark_id": c2_cand.mark_id,
                "place_slot_id": slots[0].mark_id,
                "grasp_intent": "pick_and_place",
                "confidence": 0.92,
                "rationale": "Selected rank-2 c2 pawn and empty c1 slot.",
                "abstain": False,
                "abstention_reason": None,
            }
        )

    selector = SetOfMarkSelector(_mock_vlm_ok, proposer_id="test_mock_vlm")
    sel, est, slot_cand, vis = selector.select(
        img,
        cands,
        "Pick the pawn on c2 and place it on c1_empty.",
        calibration_id="bench_cameras",
        calibration_sha256="a" * 64,
        uncertainty_mm=2.21,
        require_place_slot=True,
    )
    assert not sel.abstained
    assert sel.pick_mark_id == c2_cand.mark_id
    assert slot_cand is not None and slot_cand.label == "c1_empty"
    assert est is not None and est.abstention_reason is None
    assert est.source_method == "set_of_mark_vlm_grounded"
    assert vis.shape == img.shape

    # Fail-closed rejection of hallucinated mark_id, low confidence, and malformed JSON
    bad_halluc = parse_and_validate_som_selection(
        {"pick_mark_id": 999, "place_slot_id": slots[0].mark_id, "confidence": 0.95}, cands
    )
    assert bad_halluc.abstained and "hallucinated_pick_mark_id" in str(bad_halluc.abstention_reason)

    bad_conf = parse_and_validate_som_selection(
        {"pick_mark_id": c2_cand.mark_id, "confidence": 0.20}, cands, min_confidence=0.45
    )
    assert bad_conf.abstained and "low_selection_confidence" in str(bad_conf.abstention_reason)

    bad_json = parse_and_validate_som_selection("not-json{{{", cands)
    assert bad_json.abstained and "invalid_json_response" in str(bad_json.abstention_reason)


def test_stationary_dwell_gate_and_wrist_ibvs_replay_across_all_4_real_trials() -> None:
    gate_dwell = StationaryDwellGate(min_dwell_s=0.25, camera_latency_offset_s=0.105)
    q = [0.0, -10.0, 20.0, 60.0, -15.0, 24.0]
    settled0, el0 = gate_dwell.update(q, 100.00)
    assert not settled0 and el0 == 0.0
    settled1, _ = gate_dwell.update(q, 100.20)
    assert not settled1
    settled2, el2 = gate_dwell.update(q, 100.40)
    assert settled2 and el2 >= 0.355
    assert not gate_dwell.frame_is_stationary_fresh(100.25)
    assert gate_dwell.frame_is_stationary_fresh(100.38)
    # Moving a joint resets dwell timer fail-closed
    settled3, el3 = gate_dwell.update([1.0, -10.0, 20.0, 60.0, -15.0, 24.0], 100.45)
    assert not settled3 and el3 == 0.0

    # Replay all 4 real Trials' innomaker_312 pre_grasp_a0 frames
    trials = [
        ("trial_01_b0_p0_c1_to_c2_B_ff_on", True),
        ("trial_02_b0_p1_c2_to_c1_A_ff_off", False),
        ("trial_03_b0_p0_c1_to_c2_A_ff_off", False),
        ("trial_04_b0_p1_c2_to_c1_B_ff_on", False),
    ]
    if not all((STUDY_DIR / t / "live_session" / "receipt.json").is_file() for t, _ in trials):
        pytest.skip("Saved Trials 1-4 camera bundles unavailable")

    expected_rel = (279.9, -97.1)
    J = np.array([[0.0, -0.000236], [-0.000236, 0.0]], dtype=np.float64)
    pol = WristIBVSPolicy()
    cal_sha = "ab6c661f20acfdc0a0e64337fc0838e444e4bd3e5471f9faa3250d512b9c583d"

    for tname, expect_clear in trials:
        td = STUDY_DIR / tname
        ls = json.loads((td / "live_session" / "receipt.json").read_text(encoding="utf-8"))
        bundle = Path(ls["camera_bundle"])
        if not (bundle / "innomaker_312" / "video.mov").is_file():
            pytest.skip(f"Missing video.mov for {tname}")
        rows = [
            json.loads(ln)
            for ln in (td / "live_session" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        sr = [r for r in rows if r.get("phase") == "pre_grasp_a0"][-1]
        frame, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_312", float(sr["host_monotonic_s"]))
        assert frame is not None
        frame = _orient_camera_frame("innomaker_312", frame)
        obs = detect_wrist_jaw_and_target(
            frame, observed_monotonic_s=100.0, dwell_elapsed_s=0.40
        )
        assert obs.abstention_reason is None, f"{tname}: {obs.abstention_reason}"
        assert obs.jaw_area_px >= 14000
        assert obs.target_area_px >= 2000

        gate, dec = compute_wrist_ibvs_decision(
            anchor_target_m=[-0.034, 0.680, 0.823],
            current_target_m=[-0.034, 0.680, 0.823],
            obs=obs,
            expected_rel_uv=expected_rel,
            jacobian_xy_m_per_px=J,
            expected_calibration_sha256=cal_sha,
            now_monotonic_s=100.1,
            policy=pol,
        )
        if expect_clear:
            assert gate.ok and gate.status == "clear_in_corridor"
            assert dec.action == "within_tolerance"
        else:
            # All 3 real misses (T2 droop, T3 occluded-overhead droop, T4 c2 targeting error) caught BEFORE descending!
            assert not gate.ok and gate.status == "misaligned_needs_trim"
            assert dec.action == "apply_correction"
            assert float(np.linalg.norm(dec.delta_xyz_m[:2])) <= pol.max_step_xy_m + 1e-6

    # Verify fail-closed refusal when feasibility callback rejects the trim
    td4 = STUDY_DIR / "trial_04_b0_p1_c2_to_c1_B_ff_on"
    ls4 = json.loads((td4 / "live_session" / "receipt.json").read_text(encoding="utf-8"))
    rows4 = [json.loads(ln) for ln in (td4 / "live_session" / "telemetry.jsonl").read_text().splitlines() if ln.strip()]
    frame4, _, _ = extract_frame_nearest_host_s(
        Path(ls4["camera_bundle"]) / "innomaker_312",
        float([r for r in rows4 if r.get("phase") == "pre_grasp_a0"][-1]["host_monotonic_s"]),
    )
    assert frame4 is not None
    obs4 = detect_wrist_jaw_and_target(_orient_camera_frame("innomaker_312", frame4), observed_monotonic_s=100.0, dwell_elapsed_s=0.40)
    _, dec_blocked = compute_wrist_ibvs_decision(
        anchor_target_m=[-0.0436, 0.6533, 0.823],
        current_target_m=[-0.0436, 0.6533, 0.823],
        obs=obs4,
        expected_rel_uv=expected_rel,
        jacobian_xy_m_per_px=J,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=100.1,
        policy=pol,
        feasibility_check_fn=lambda _xyz: (False, "sync_route_blocked"),
    )
    assert dec_blocked.action == "abstain" and "feasibility_guard_rejected" in dec_blocked.reason


def test_constant_pitch_cartesian_z_and_gravity_assist_ff_damping() -> None:
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    p_pick = np.array([-0.0436, 0.6533, 0.8230])
    p_pre = p_pick + np.array([0.0, 0.0, 0.044])
    q_seed = [-25.0, -16.0, 22.0, 70.0, -15.0, 24.0]
    q_pre = solve_pinch_ik(kin, p_pre, gripper_pct=24.0, seed_deg=q_seed, pitch_deg=10.0)

    # Constant-pitch Cartesian Z eliminates joint-space mid-descent XY bow
    wps = compile_cartesian_z_waypoints(
        kin, p_pre, p_pick, gripper_pct=24.0, seed_deg=q_pre, pitch_deg=10.0, n_steps=8
    )
    q_des = compile_trajectory(q_pre, wps, control_hz=20.0)["q_des"]
    max_xy_bow_mm = 0.0
    for q in q_des:
        fk6 = kin.fk(list(q[:5]) + [6.0])
        mid = 0.5 * (np.asarray(fk6["fixed_tip_xyz_m"]) + np.asarray(fk6["moving_tip_xyz_m"]))
        max_xy_bow_mm = max(max_xy_bow_mm, float(np.linalg.norm(mid[:2] - p_pick[:2]) * 1e3))
    assert max_xy_bow_mm < 0.25

    # Gravity-assist damping cuts downward elbow FF over-lead on c2 descent
    if DEFAULT_SYSID_V2_MODEL.is_file():
        ff_old = SysIDv2Feedforward.from_json(DEFAULT_SYSID_V2_MODEL, gravity_assist_lead_scale=1.0)
        ff_new = SysIDv2Feedforward.from_json(DEFAULT_SYSID_V2_MODEL, gravity_assist_lead_scale=0.35)
        lo = np.array([-110.0, -107.0, -97.0, -104.0, -157.0, 0.0])
        hi = np.array([110.0, 107.0, 97.0, 104.0, 157.0, 100.0])
        # Mid-descent where elbow_flex unfolds downward (qdot[2] < 0) with gravity
        k_mid = len(q_des) // 2
        u_old = ff_old.step(q_des, k_mid, 0.05, q_des[k_mid], lower_limits=lo, upper_limits=hi)
        u_new = ff_new.step(q_des, k_mid, 0.05, q_des[k_mid], lower_limits=lo, upper_limits=hi)
        # Elbow command should lead LESS negatively when gravity-assisted damping is active
        lead_old = float(u_old[2] - q_des[k_mid, 2])
        lead_new = float(u_new[2] - q_des[k_mid, 2])
        assert abs(lead_new) <= abs(lead_old) + 1e-6


def test_offline_adapter_uses_twin_release_aperture_and_vertical_clear(tmp_path: Path) -> None:
    if not SO101_WORKCELL.is_file() or not BENCH_CAM_CAL.is_file():
        pytest.skip("Workcell or camera calibration unavailable")

    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    move_log: list[tuple[str, list[float] | None]] = []

    class _MockSess:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.kin = kin
            self.record_cameras = False
            self.measured_deg = [-0.5, -101.0, 88.0, -95.0, -75.0, 2.0]
            self.latched_grip_pct: float | None = None
            self.servo_events: list[dict[str, Any]] = []
            self.errors: list[str] = []
            self.receipt: dict[str, Any] = {
                "passed": True,
                "errors": [],
                "use_sysid_v2_active": True,
                "tracking_summary": {"arm5_rmse_deg": 0.41, "per_joint_rmse_deg": {}, "per_joint_max_abs_deg": {}, "duration_s": 28.0},
                "after_passive": {"all_six_torque_off": True},
            }

        def __enter__(self) -> "_MockSess":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def move_to(self, label: str, target_deg: Any = None, **kwargs: Any) -> dict[str, Any]:
            if target_deg is not None:
                self.measured_deg = list(target_deg)
                if label.startswith("grasp_close"):
                    self.measured_deg[5] = 9.16
                    self.latched_grip_pct = 6.96
                elif kwargs.get("grip_contact_latch") and self.latched_grip_pct is not None:
                    self.measured_deg[5] = 9.16
            move_log.append((label, list(self.measured_deg)))
            return {
                "measured_deg": list(self.measured_deg),
                "latched_grip_pct": self.latched_grip_pct,
                "grip_event": None,
            }

        def move_waypoints(self, label: str, waypoints: Any, **kwargs: Any) -> dict[str, Any]:
            return self.move_to(label, waypoints[-1].target_deg, **kwargs)

        def finalize_receipt(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "passed": True,
                "errors": [],
                "use_sysid_v2_active": True,
                "tracking_summary": {"arm5_rmse_deg": 0.41, "per_joint_rmse_deg": {}, "per_joint_max_abs_deg": {}, "duration_s": 28.0},
                "after_passive": {"all_six_torque_off": True},
            }

    wc = json.loads(SO101_WORKCELL.read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    auth = PhysicalExecutionAuthorization(
        authorization_id="test-offline-twin-release",
        operator_id="unit_test",
        operator_ready=True,
        reviewed_gateway_schema=GATEWAY_SCHEMA,
        allowed_workcell_sha256=wc["workcell_sha256"],
        issued_utc=now.isoformat().replace("+00:00", "Z"),
        expires_utc=(now + timedelta(minutes=10)).isoformat().replace("+00:00", "Z"),
        max_trials=1,
    )
    adapter = SO101PhysicalBenchAdapter(
        out_dir=tmp_path / "run_offline",
        workcell_path=SO101_WORKCELL,
        cam_cal_path=BENCH_CAM_CAL,
        use_sysid_v2=True,
        open_grip_pct=24.0,
        use_twin_grasp_spec=True,
        use_constant_pitch_cartesian_z=True,
        session_factory=_MockSess,
    )
    req = PickPlaceTaskRequest(
        task_id="offline_twin_release_check",
        object_id="pawn_target",
        pick_pose_hint_m=(-0.0343, 0.6980, 0.8230),
        place_pose_target_m=(-0.0320, 0.6560, 0.8230),
    )
    receipt = ActionHarnessRunner().run(adapter, req, strict_calibrated=True, physical_auth=auth)
    assert receipt.passed

    by_label = dict(move_log)
    assert "release_open" in by_label
    assert "retreat_vertical_clear" in by_label
    # Release width is twin-derived (~13.7%), NOT hardcoded 26%!
    rel_grip_pct = by_label["release_open"][5]  # type: ignore[index]
    assert 11.0 <= rel_grip_pct <= 16.0
    # Vertical clear executed strictly BEFORE retreat_up
    labels = [lbl for lbl, _ in move_log]
    assert labels.index("retreat_vertical_clear") < labels.index("retreat_up")


def test_step1_auto_square_wrist_roll_and_sync_route_across_board() -> None:
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    q_park = [-0.5, -101.0, 88.0, -95.0, -75.0, 2.0]
    q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, 18.1]
    q_seed = [-25.0, -16.0, 22.0, 70.0, 0.0, 18.1]

    for sq_name, xy, require_sync in (
        ("c1", (-0.0410, 0.7100), True),
        ("c2", (-0.0435, 0.6570), True),
        ("d2", (-0.0820, 0.6670), False),
        ("e2", (-0.1250, 0.6830), True),
    ):
        p_pick = np.array([xy[0], xy[1], 0.8230], dtype=np.float64)
        p_pre = p_pick + np.array([0.0, 0.0, 0.044], dtype=np.float64)
        p_lift = p_pick + np.array([0.0, 0.0, 0.086], dtype=np.float64)

        q_legacy = solve_pinch_ik(
            kin, p_pick, gripper_pct=18.1, seed_deg=q_seed, pitch_deg=10.0, align_jaw_to_board_y=False
        )
        fk_leg = kin.fk(q_legacy)
        leg_twist = abs(
            float(np.degrees(np.arctan2(fk_leg["jaw_open_axis"][0], -fk_leg["jaw_open_axis"][1])))
        )
        assert leg_twist > 20.0, f"Expected >20 deg legacy twist at {sq_name}, got {leg_twist:.2f}"

        q_pre = solve_pinch_ik(
            kin, p_pre, gripper_pct=18.1, seed_deg=q_seed, pitch_deg=10.0, align_jaw_to_board_y=True
        )
        desc_wps = compile_cartesian_z_waypoints(
            kin,
            p_pre,
            p_pick,
            gripper_pct=18.1,
            seed_deg=q_pre,
            pitch_deg=10.0,
            align_jaw_to_board_y=True,
            n_steps=6,
            label="descend",
        )
        q_desc = list(desc_wps[-1].target_deg)  # type: ignore[arg-type]
        fk_sq = kin.fk(q_desc)
        sq_twist = abs(
            float(np.degrees(np.arctan2(fk_sq["jaw_open_axis"][0], -fk_sq["jaw_open_axis"][1])))
        )
        assert sq_twist < 0.35, f"Squared twist at {sq_name} too large: {sq_twist:.3f} deg"

        # Verify rotated jaw-frame Jacobian aligns squarely with world (+X, -Y) when squared
        J_sq = compute_jaw_frame_wrist_jacobian(fk_sq["jaw_open_axis"][:2])
        assert J_sq[0, 0] > 0.00010 and J_sq[1, 1] < -0.00010
        assert abs(J_sq[0, 1]) < 0.00002 and abs(J_sq[1, 0]) < 0.00002

        if require_sync:
            q_close = q_desc[:5] + [9.0]
            q_lift = solve_pinch_ik(
                kin, p_lift, gripper_pct=9.0, seed_deg=q_pre, pitch_deg=33.0, align_jaw_to_board_y=True
            )
            q_dn = solve_pinch_ik(
                kin,
                p_pick + np.array([0.0, 0.0, 0.003]),
                gripper_pct=9.0,
                seed_deg=q_lift,
                pitch_deg=12.0,
                pinch_ref_grip_pct=9.0,
                align_jaw_to_board_y=True,
            )
            q_rel = q_dn[:5] + [13.5]
            clr_wps = compile_cartesian_z_waypoints(
                kin,
                p_pick + np.array([0.0, 0.0, 0.003]),
                p_pick + np.array([0.0, 0.0, 0.047]),
                gripper_pct=13.5,
                seed_deg=q_rel,
                pitch_deg=12.0,
                pinch_ref_grip_pct=9.0,
                align_jaw_to_board_y=True,
                n_steps=4,
                label="clear",
            )
            q_ret = solve_pinch_ik(
                kin,
                p_pick + np.array([0.0, 0.0, 0.070]),
                gripper_pct=13.5,
                seed_deg=list(clr_wps[-1].target_deg),  # type: ignore[arg-type]
                pitch_deg=26.0,
                align_jaw_to_board_y=True,
            )
            wps = [
                Waypoint("unfold", q_unfold, 24.0, 0.15),
                Waypoint("pre", q_pre, 20.0, 0.15),
                *desc_wps,
                Waypoint("close", q_close, 12.0, 0.15),
                Waypoint("lift", q_lift, 13.0, 0.15),
                Waypoint("dn", q_dn, 11.0, 0.15),
                Waypoint("rel", q_rel, 14.0, 0.15),
                *clr_wps,
                Waypoint("ret", q_ret, 18.0, 0.15),
                Waypoint("unfold_ret", q_unfold, 24.0, 0.15),
                Waypoint("park", q_park, 22.0, 0.15),
            ]
            q_traj = compile_trajectory(q_park, wps, control_hz=20.0)["q_des"]
            route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
            for row in q_traj:
                route.check_observation(row)


def test_step2_widened_dual_claw_detector_day_night_recall_and_retention() -> None:
    r1_dir = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "targeting_v2_validation_c2_to_c1"
    r2_dir = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "targeting_v2_validation_c1_to_c2_waistfix"
    p8_cb = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/recordings/20261211T093311Z-0f621be0fa")
    p8_tel = Path(
        "/Users/kelly/Developer/skill-bridge/runs/live-readonly-inspection-20261211/"
        "phase8_freeze_stall_pick_place/telemetry.jsonl"
    )
    if not (r1_dir / "live_session" / "receipt.json").is_file() or not (r2_dir / "live_session" / "receipt.json").is_file():
        pytest.skip("Saved Targeting v2 Run 1 / Run 2 bundles unavailable")

    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    pol = WristIBVSPolicy()
    cal_sha = "ab6c661f20acfdc0a0e64337fc0838e444e4bd3e5471f9faa3250d512b9c583d"

    # 1. Run 2 dual-claw corridor recovery (previously clipped by v_hi = jv + 65!)
    ls2 = json.loads((r2_dir / "live_session" / "receipt.json").read_text(encoding="utf-8"))
    rows2 = [json.loads(ln) for ln in (r2_dir / "live_session" / "telemetry.jsonl").read_text().splitlines() if ln.strip()]
    sr2 = [r for r in rows2 if r.get("phase") == "pre_grasp_a0"][-1]
    fr2, _, _ = extract_frame_nearest_host_s(Path(ls2["camera_bundle"]) / "innomaker_312", float(sr2["host_monotonic_s"]))
    assert fr2 is not None
    obs2 = detect_wrist_jaw_and_target(
        _orient_camera_frame("innomaker_312", fr2),
        observed_monotonic_s=100.0,
        dwell_elapsed_s=0.40,
        expected_rel_uv=DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
    )
    assert obs2.abstention_reason is None
    assert obs2.jaw_fixed_uv is not None and obs2.jaw_moving_uv is not None
    assert obs2.target_uv is not None and 560.0 <= obs2.target_uv[1] <= 630.0  # c1 pawn inside [fx_v=506, mv_v=1039]
    fk2 = kin.fk(sr2["measured_deg"])
    j2 = compute_jaw_frame_wrist_jacobian(fk2["jaw_open_axis"][:2])
    gate2, dec2 = compute_wrist_ibvs_decision(
        anchor_target_m=[-0.0372, 0.7193, 0.8230],
        current_target_m=[-0.0372, 0.7193, 0.8230],
        obs=obs2,
        expected_rel_uv=DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
        jacobian_xy_m_per_px=j2,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=100.1,
        policy=pol,
    )
    assert dec2.action == "apply_correction"
    # Run 2 (c1->c2 waistfix) only grazed at 3.87% because rel_u=+341.5 was +81 px right of true center (+260.6, +75.2):
    # with jaw_open_axis at roll=-15 deg, wrist IBVS trims cleanly in (+X, -Y) onto dead-center waist!
    assert dec2.delta_xyz_m[0] > 0.004 and dec2.delta_xyz_m[1] < -0.002

    # 2. Run 1 off-target front miss caught BEFORE descending AND trimmed in (-X, +Y)!
    ls1 = json.loads((r1_dir / "live_session" / "receipt.json").read_text(encoding="utf-8"))
    rows1 = [json.loads(ln) for ln in (r1_dir / "live_session" / "telemetry.jsonl").read_text().splitlines() if ln.strip()]
    sr1 = [r for r in rows1 if r.get("phase") == "pre_grasp_a0"][-1]
    fr1, _, _ = extract_frame_nearest_host_s(Path(ls1["camera_bundle"]) / "innomaker_312", float(sr1["host_monotonic_s"]))
    assert fr1 is not None
    obs1 = detect_wrist_jaw_and_target(
        _orient_camera_frame("innomaker_312", fr1),
        observed_monotonic_s=100.0,
        dwell_elapsed_s=0.40,
        expected_rel_uv=DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
    )
    assert obs1.abstention_reason is None
    fk1 = kin.fk(sr1["measured_deg"])
    j1 = compute_jaw_frame_wrist_jacobian(fk1["jaw_open_axis"][:2])
    gate1, dec1 = compute_wrist_ibvs_decision(
        anchor_target_m=[-0.0450, 0.6540, 0.8230],
        current_target_m=[-0.0450, 0.6540, 0.8230],
        obs=obs1,
        expected_rel_uv=DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
        jacobian_xy_m_per_px=j1,
        expected_calibration_sha256=cal_sha,
        now_monotonic_s=100.1,
        policy=pol,
    )
    assert not gate1.ok and gate1.corridor_margin_px is not None and gate1.corridor_margin_px < 0.0
    assert dec1.action == "apply_correction"
    # Run 1 missed purely in front (-Y); with the physically anchored setpoint, wrist IBVS trims cleanly forward (+Y)!
    assert abs(dec1.delta_xyz_m[0]) < 0.003 and dec1.delta_xyz_m[1] > 0.008

    # 3. Warm-lamp nighttime recall (phase8 03:33 AM) + post-lift wrist retention discrimination (N4)
    if p8_cb.is_dir() and p8_tel.is_file():
        rows_p8 = [json.loads(ln) for ln in p8_tel.read_text().splitlines() if ln.strip()]
        sr_p8_pre = [r for r in rows_p8 if r.get("phase") == "pre_grasp_a0"][-1]
        fr_p8_pre, _, _ = extract_frame_nearest_host_s(p8_cb / "innomaker_312", float(sr_p8_pre["host_monotonic_s"]))
        assert fr_p8_pre is not None
        obs_p8 = detect_wrist_jaw_and_target(
            _orient_camera_frame("innomaker_312", fr_p8_pre), observed_monotonic_s=100.0, dwell_elapsed_s=0.40
        )
        assert obs_p8.abstention_reason is None and obs_p8.jaw_area_px >= 12000 and obs_p8.target_area_px >= 20000

        sr_p8_lift = [r for r in rows_p8 if str(r.get("phase")).startswith("lift_high")][-1]
        fr_p8_lift, _, _ = extract_frame_nearest_host_s(p8_cb / "innomaker_312", float(sr_p8_lift["host_monotonic_s"]))
        assert fr_p8_lift is not None
        ret_p8 = detect_wrist_grasp_retention(_orient_camera_frame("innomaker_312", fr_p8_lift))
        assert ret_p8.object_retained is True and ret_p8.object_area_px >= 30000

        sr_p8_ret = [r for r in rows_p8 if str(r.get("phase")).startswith("retreat_up")][-1]
        fr_p8_ret, _, _ = extract_frame_nearest_host_s(p8_cb / "innomaker_312", float(sr_p8_ret["host_monotonic_s"]))
        assert fr_p8_ret is not None
        ret_p8_empty = detect_wrist_grasp_retention(_orient_camera_frame("innomaker_312", fr_p8_ret))
        assert ret_p8_empty.object_retained is False

    # Retention true positive on Run 2 lift_high & true negative on Run 2 unfold_high / retreat_up
    sr2_lift = [r for r in rows2 if r.get("phase") == "lift_high"][-1]
    fr2_lift, _, _ = extract_frame_nearest_host_s(Path(ls2["camera_bundle"]) / "innomaker_312", float(sr2_lift["host_monotonic_s"]))
    assert fr2_lift is not None
    assert detect_wrist_grasp_retention(_orient_camera_frame("innomaker_312", fr2_lift)).object_retained is True

    sr2_ret = [r for r in rows2 if r.get("phase") == "retreat_up"][-1]
    fr2_ret, _, _ = extract_frame_nearest_host_s(Path(ls2["camera_bundle"]) / "innomaker_312", float(sr2_ret["host_monotonic_s"]))
    assert fr2_ret is not None
    assert detect_wrist_grasp_retention(_orient_camera_frame("innomaker_312", fr2_ret)).object_retained is False

    # 4. Live evening merged-pawn regression (in_place_benchmark_c2_20261211_1743):
    #    both fixed & shaded moving claws detected, and touching d2+c2 pawns split cleanly onto c2!
    live_dir = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "in_place_benchmark_c2_20261211_1743"
    if (live_dir / "live_session" / "receipt.json").is_file():
        ls_l = json.loads((live_dir / "live_session" / "receipt.json").read_text(encoding="utf-8"))
        rows_l = [
            json.loads(ln)
            for ln in (live_dir / "live_session" / "telemetry.jsonl").read_text().splitlines()
            if ln.strip()
        ]
        sr_l0 = [r for r in rows_l if r.get("phase") == "wrist_ibvs_dwell_a0_i0_hold"][-1]
        fr_l0, _, _ = extract_frame_nearest_host_s(
            Path(ls_l["camera_bundle"]) / "innomaker_312", float(sr_l0["host_monotonic_s"])
        )
        assert fr_l0 is not None
        obs_l0 = detect_wrist_jaw_and_target(
            _orient_camera_frame("innomaker_312", fr_l0),
            observed_monotonic_s=100.0,
            dwell_elapsed_s=0.40,
            expected_rel_uv=DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
        )
        assert obs_l0.abstention_reason is None
        assert obs_l0.jaw_moving_uv is not None
        assert obs_l0.target_uv is not None and 970.0 <= obs_l0.target_uv[0] <= 1030.0
        fk_l0 = kin.fk(sr_l0["measured_deg"])
        j_l0 = compute_jaw_frame_wrist_jacobian(fk_l0["jaw_open_axis"][:2])
        _, dec_l0 = compute_wrist_ibvs_decision(
            anchor_target_m=[-0.04823, 0.65100, 0.8230],
            current_target_m=[-0.04823, 0.65100, 0.8230],
            obs=obs_l0,
            expected_rel_uv=DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
            jacobian_xy_m_per_px=j_l0,
            expected_calibration_sha256=cal_sha,
            now_monotonic_s=100.1,
            policy=pol,
        )
        assert dec_l0.action == "apply_correction"
        # Cleanly trims onto c2 in (+X, +Y) toward the physically anchored dead-center pocket (away from d2)!
        assert dec_l0.delta_xyz_m[0] > 0.004 and dec_l0.delta_xyz_m[1] > 0.007


def test_step3_zero_skew_brown_conrady_calibration_and_board_plane(tmp_path: Path) -> None:
    p6_tel = Path(
        "/Users/kelly/Developer/skill-bridge/runs/live-readonly-inspection-20261211/"
        "phase6_bench_camera_calibration/telemetry.jsonl"
    )
    p6_cb = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/recordings/20261211T091217Z-66741848f0")
    t1_dir = STUDY_DIR / "trial_01_b0_p0_c1_to_c2_B_ff_on"
    t4_dir = STUDY_DIR / "trial_04_b0_p1_c2_to_c1_B_ff_on"
    if not (BENCH_CAM_CAL.is_file() and p6_tel.is_file() and p6_cb.is_dir() and t1_dir.is_dir() and t4_dir.is_dir()):
        pytest.skip("Saved calibration sweep or Trial 1/4 recordings unavailable")

    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    base_cal = BenchCameraCalibration.load(BENCH_CAM_CAL)

    p6_rows = [json.loads(ln) for ln in p6_tel.read_text(encoding="utf-8").splitlines() if ln.strip()]
    park_sr = [r for r in p6_rows if str(r.get("phase")).startswith("park_rest")][-1]
    bg6, _, _ = extract_frame_nearest_host_s(p6_cb / "logitech_overhead", float(park_sr["host_monotonic_s"]))
    assert bg6 is not None
    bg6 = _orient_camera_frame("logitech_overhead", bg6)

    elev_X, elev_U = [], []
    for idx in range(1, 11):
        prs = [r for r in p6_rows if r.get("phase") == f"cal_p{idx:02d}_hold"]
        sr = prs[len(prs) // 2]
        fk = kin.fk(sr["measured_deg"])
        mid = 0.5 * (np.asarray(fk["fixed_tip_xyz_m"]) + np.asarray(fk["moving_tip_xyz_m"]))
        pred_uv = base_cal.project("logitech_overhead", mid)
        fr, _, _ = extract_frame_nearest_host_s(p6_cb / "logitech_overhead", float(sr["host_monotonic_s"]))
        assert fr is not None
        det = detect_pink_jaw_centroid(
            _orient_camera_frame("logitech_overhead", fr),
            "logitech_overhead",
            roi_center=(float(pred_uv[0]), float(pred_uv[1])),
            roi_radius_px=40,
            bg_bgr=bg6,
        )
        if det is not None and float(np.hypot(det["u"] - pred_uv[0], det["v"] - pred_uv[1])) < 4.0:
            elev_X.append(mid)
            elev_U.append([det["u"], det["v"]])
    assert len(elev_X) == 10

    def _collect_unoccluded(rdir: Path, phases: tuple[str, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
        ls = json.loads((rdir / "live_session" / "receipt.json").read_text(encoding="utf-8"))
        cb = Path(ls["camera_bundle"])
        bg = cv2.imread(str(rdir / "before_logitech_overhead.jpg"))
        rows = [json.loads(ln) for ln in (rdir / "live_session" / "telemetry.jsonl").read_text().splitlines() if ln.strip()]
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for ph in phases:
            prs = [r for r in rows if r.get("phase") == ph]
            if not prs:
                continue
            sr = prs[-1]
            fk2 = kin.fk(list(sr["measured_deg"][:5]) + [2.0])
            mid2 = 0.5 * (np.asarray(fk2["fixed_tip_xyz_m"]) + np.asarray(fk2["moving_tip_xyz_m"]))
            pred_uv = base_cal.project("logitech_overhead", mid2)
            fr, _, _ = extract_frame_nearest_host_s(cb / "logitech_overhead", float(sr["host_monotonic_s"]))
            if fr is None:
                continue
            det = detect_pink_jaw_centroid(
                _orient_camera_frame("logitech_overhead", fr),
                "logitech_overhead",
                roi_center=(float(pred_uv[0]), float(pred_uv[1])),
                roi_radius_px=80,
                bg_bgr=bg,
            )
            if det is not None and det["total_area"] >= 350:
                out.append((mid2, np.array([det["u"], det["v"]], dtype=np.float64)))
        return out

    t1_board = _collect_unoccluded(t1_dir, ("descend_a0", "lower_to_place"))
    held_pts = _collect_unoccluded(t1_dir, ("pre_grasp_a0",)) + _collect_unoccluded(t4_dir, ("pre_grasp_a0",))
    assert len(t1_board) == 2 and len(held_pts) == 2

    train_X = np.vstack([np.asarray(elev_X), np.asarray([p[0] for p in t1_board])])
    train_U = np.vstack([np.asarray(elev_U), np.asarray([p[1] for p in t1_board])])
    held_X = np.asarray([p[0] for p in held_pts])
    held_U = np.asarray([p[1] for p in held_pts])

    plane_abc = fit_board_plane_abc(
        np.array(
            [
                [-0.08, 0.72, base_cal.board_top_z_m],
                [0.04, 0.72, base_cal.board_top_z_m],
                [-0.04, 0.62, base_cal.board_top_z_m],
            ]
        )
    )
    v2_path = tmp_path / "bench_cameras_v2_zeroskew.json"
    cal_v2 = build_board_grounded_zero_skew_calibration(
        base_cal,
        cam="logitech_overhead",
        train_xyz_m=train_X,
        train_uv_px=train_U,
        held_out_xyz_m=held_X,
        held_out_uv_px=held_U,
        board_plane_abc=plane_abc,
        save_path=v2_path,
    )
    assert cal_v2.schema == "sim2claw.bench_cameras.v2"
    assert cal_v2.has_zero_skew_pinhole("logitech_overhead") is True
    assert cal_v2.source_calibration_sha256 is not None
    # Tier 1 gate: held-out board-grounded RMSE <= 2.5 mm and skew == 0.0!
    assert cal_v2.held_out_board_rmse_mm is not None and cal_v2.held_out_board_rmse_mm <= 2.5

    # Round-trip load and verify exact ray-plane round-trip & tamper rejection on non-zero skew
    reloaded = BenchCameraCalibration.load(v2_path)
    assert reloaded.has_zero_skew_pinhole("logitech_overhead") is True
    p_test = np.array([-0.0435, 0.6570, reloaded.board_top_z_m + 0.0155])
    uv_rt = reloaded.project("logitech_overhead", p_test)
    p_back = reloaded.intersect_board("logitech_overhead", uv_rt, height_above_board_m=0.0155)
    assert float(np.linalg.norm(p_back - p_test) * 1000.0) < 0.05

    tampered = json.loads(v2_path.read_text(encoding="utf-8"))
    tampered["pinhole_models"]["logitech_overhead"]["K"][0][1] = -81.37
    bad_path = tmp_path / "bad_skew.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="zero-skew"):
        BenchCameraCalibration.load(bad_path)


def test_step4_aperture_band_and_in_place_benchmark_offline(tmp_path: Path) -> None:
    if not SO101_WORKCELL.is_file() or not GANTRY_WORKCELL.is_file() or not BENCH_CAM_CAL.is_file():
        pytest.skip("Workcell bundles or camera calibration unavailable")

    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    so101_wc = json.loads(SO101_WORKCELL.read_text(encoding="utf-8"))
    spec = compute_twin_grasp_spec(
        so101_wc,
        "pawn_target",
        aperture_to_command_fn=lambda w_m: so101_aperture_to_grip_pct(kin, w_m),
        command_units_override="pct",
    )
    band = compute_grasp_aperture_band(spec)
    assert classify_grasp_latch(spec, 1.2, band=band)["classification"] == "empty_air"
    assert classify_grasp_latch(spec, 3.9, band=band)["classification"] == "edge_pinch"  # Run 2 edge pinch!
    assert classify_grasp_latch(spec, 9.0, band=band)["classification"] == "full_waist"  # T1 / Phase8 full waist!
    assert classify_grasp_latch(spec, 18.5, band=band)["classification"] == "oversized_jam"

    gantry_wc = json.loads(GANTRY_WORKCELL.read_text(encoding="utf-8"))
    g_spec = compute_twin_grasp_spec(gantry_wc, "target_puck")
    assert classify_grasp_latch(g_spec, 1.0)["classification"] == "suction_engaged"
    assert classify_grasp_latch(g_spec, 0.0)["classification"] == "suction_missed"

    # Real-image same-square metrology check (0.0 mm shift on identical unobstructed before frames,
    # where pixel differencing would report moved_detected=False!)
    r2_dir = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "targeting_v2_validation_c1_to_c2_waistfix"
    if (r2_dir / "after_logitech_overhead.jpg").is_file():
        cal = BenchCameraCalibration.load(BENCH_CAM_CAL)
        ov_after = cv2.imread(str(r2_dir / "after_logitech_overhead.jpg"))
        assert ov_after is not None
        ip_res = measure_in_place_pawn_return(
            before_frames={"logitech_overhead": ov_after},
            after_frames={"logitech_overhead": ov_after},
            cal=cal,
            pick_target_m=(-0.0620, 0.6550, 0.8230),
            place_target_m=(-0.0620, 0.6550, 0.8230),
            out_proof_path=tmp_path / "in_place_proof.jpg",
        )
        assert ip_res["available"] is True
        assert ip_res["upright"] is True
        assert ip_res["displacement_mm"] == pytest.approx(0.0, abs=1e-3)
        assert ip_res["return_pixel_shift_px"] == [0.0, 0.0]
        assert (tmp_path / "in_place_proof.jpg").is_file()

    # End-to-end offline run_physical_in_place_benchmark() with mock session & perturbed hint
    cfg = InPlaceBenchmarkConfig(
        benchmark_id="c2_in_place_v1",
        object_id="pawn_target",
        target_slot_label="c2",
        nominal_pose_m=(-0.0435, 0.6570, 0.8230),
        hint_perturbation_xy_m=(0.008, -0.006),
        return_tolerance_mm=8.0,
        require_full_waist_latch=True,
    )
    req = build_in_place_task_request(cfg)
    assert req.pick_pose_hint_m[0] == pytest.approx(-0.0355, abs=1e-6)
    assert req.place_pose_target_m == (-0.0435, 0.6570, 0.8230)

    # Verify fail-closed evaluation rejects edge_pinch even when displacement is 0.5 mm
    edge_eval = evaluate_in_place_benchmark(
        cfg,
        proof_class=ProofClass.SIMULATION_NOMINAL,
        physical_validated=False,
        grasp_succeeded=True,
        lift_succeeded=True,
        slip_detected=False,
        grasp_latch_command=3.9,
        grasp_aperture_class="edge_pinch",
        before_xy_m=(-0.0435, 0.6570),
        after_xy_m=(-0.0430, 0.6570),
        upright=True,
    )
    assert not edge_eval.passed
    assert any("grasp_aperture_not_full_waist" in r for r in edge_eval.failure_reasons)

    class _MockInPlaceSess:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.kin = kin
            self.record_cameras = False
            self.measured_deg = [-0.5, -101.0, 88.0, -95.0, -75.0, 2.0]
            self.latched_grip_pct: float | None = None
            self.servo_events: list[dict[str, Any]] = []
            self.errors: list[str] = []
            self.receipt: dict[str, Any] = {
                "passed": True,
                "errors": [],
                "use_sysid_v2_active": True,
                "tracking_summary": {
                    "arm5_rmse_deg": 0.43,
                    "per_joint_rmse_deg": {},
                    "per_joint_max_abs_deg": {},
                    "duration_s": 27.5,
                },
                "after_passive": {"all_six_torque_off": True},
            }

        def __enter__(self) -> "_MockInPlaceSess":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def move_to(self, label: str, target_deg: Any = None, **kwargs: Any) -> dict[str, Any]:
            if target_deg is not None:
                self.measured_deg = list(target_deg)
                if label.startswith("grasp_close"):
                    self.measured_deg[5] = 9.05
                    self.latched_grip_pct = 7.10
                elif kwargs.get("grip_contact_latch") and self.latched_grip_pct is not None:
                    self.measured_deg[5] = 9.05
            return {
                "measured_deg": list(self.measured_deg),
                "latched_grip_pct": self.latched_grip_pct,
                "grip_event": None,
            }

        def move_waypoints(self, label: str, waypoints: Any, **kwargs: Any) -> dict[str, Any]:
            return self.move_to(label, waypoints[-1].target_deg, **kwargs)

    now = datetime.now(UTC)
    auth = PhysicalExecutionAuthorization(
        authorization_id="test-in-place-offline",
        operator_id="unit_test",
        operator_ready=True,
        reviewed_gateway_schema=GATEWAY_SCHEMA,
        allowed_workcell_sha256=so101_wc["workcell_sha256"],
        issued_utc=now.isoformat().replace("+00:00", "Z"),
        expires_utc=(now + timedelta(minutes=10)).isoformat().replace("+00:00", "Z"),
        max_trials=1,
    )
    res = run_physical_in_place_benchmark(
        config=cfg,
        out_dir=tmp_path / "in_place_offline_run",
        workcell_path=SO101_WORKCELL,
        physical_auth=auth,
        cam_cal_path=BENCH_CAM_CAL,
        session_factory=_MockInPlaceSess,
    )
    assert res.passed is True
    assert res.physical_validated is False
    assert res.proof_class == ProofClass.SIMULATION_NOMINAL
    assert res.grasp_aperture_class == "full_waist"
    assert res.return_displacement_mm is not None and res.return_displacement_mm < 1.0
    assert (tmp_path / "in_place_offline_run" / "in_place_benchmark_result.json").is_file()


def test_vfr_extract_frame_nearest_host_s_matches_sequential_decode_on_1806() -> None:
    """Regression test: VFR .mov decoding must be bit-identical to sequential decode (no POS_FRAMES drift)."""
    r1806 = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "in_place_benchmark_c2_20261211_1806"
    if not (r1806 / "live_session" / "receipt.json").is_file():
        pytest.skip("Saved 18:06 physical run unavailable")
    ls = json.loads((r1806 / "live_session" / "receipt.json").read_text(encoding="utf-8"))
    cam_dir = Path(ls["camera_bundle"]) / "innomaker_312"
    if not (cam_dir / "video.mov").is_file():
        pytest.skip("Saved 18:06 innomaker_312 video unavailable")
    rows = [
        json.loads(ln)
        for ln in (r1806 / "live_session" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sr = [r for r in rows if r.get("phase") == "descend_a1_hold"][-1]
    frame, _, fidx = extract_frame_nearest_host_s(cam_dir, float(sr["host_monotonic_s"]))
    assert frame is not None and fidx is not None and fidx > 500

    # Independent sequential reference read
    cap = cv2.VideoCapture(str(cam_dir / "video.mov"))
    ref = None
    for idx in range(fidx + 1):
        ok, img = cap.read()
        assert ok
        if idx == fidx:
            ref = img
    cap.release()
    assert ref is not None
    assert int(np.max(np.abs(frame.astype(np.int16) - ref.astype(np.int16)))) == 0


def test_physical_grasp_pocket_consistency_and_pre_close_gate_across_real_runs() -> None:
    """Ground-truth invariant: constant-pitch setpoint + descent shift must hit real 9% grasp pocket,
    and pre-close pocket gate must PASS T1/Phase8 (9%) while REJECTING 18:06 a0/a1 & 17:43 misses!"""
    # 1. Closed-form physical consistency invariant (prevents biased SoM==FK regressions!)
    predicted_desc_u = DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV[0] + DEFAULT_WRIST_CONSTANT_PITCH_DESCENT_SHIFT_UV[0]
    predicted_desc_v = DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV[1] + DEFAULT_WRIST_CONSTANT_PITCH_DESCENT_SHIFT_UV[1]
    assert abs(predicted_desc_u - DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV[0]) <= 20.0
    assert abs(predicted_desc_v - DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV[1]) <= 25.0

    # 2. Real physical recordings replay: T1 (9.02%), Phase8 (8.96%), 17:43 (0.34%), 18:06 a0/a1 (0.34%)
    p8_dir = Path("/Users/kelly/Developer/skill-bridge/runs/live-readonly-inspection-20261211/phase8_freeze_stall_pick_place")
    t1_dir = STUDY_DIR / "trial_01_b0_p0_c1_to_c2_B_ff_on"
    r1743 = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "in_place_benchmark_c2_20261211_1743"
    r1806 = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "in_place_benchmark_c2_20261211_1806"
    if not all(p.is_dir() for p in (p8_dir, t1_dir, r1743, r1806)):
        pytest.skip("Saved real physical runs unavailable")

    def _run_pre_close_replay(
        run_dir: Path, pre_phase: str, desc_phase: str
    ) -> tuple[Any, Any, dict[str, Any]]:
        ls_dir = run_dir / "live_session" if (run_dir / "live_session").is_dir() else run_dir
        rec = json.loads((ls_dir / "receipt.json").read_text(encoding="utf-8"))
        bundle_s = rec.get("camera_bundle") or rec.get("camera_bundle_dir") or rec.get("capture", {}).get("bundle_dir")
        bundle = Path(bundle_s)
        if not bundle.is_dir():
            bundle = Path("/Users/kelly/Developer/sim2claw") / bundle_s
        rows = [
            json.loads(ln)
            for ln in (ls_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        r_pre = [r for r in rows if r.get("phase") == pre_phase][-1]
        r_desc = [r for r in rows if r.get("phase") == desc_phase][-1]
        fr_pre, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_312", float(r_pre["host_monotonic_s"]))
        fr_desc, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_312", float(r_desc["host_monotonic_s"]))
        assert fr_pre is not None and fr_desc is not None
        det_pre = detect_wrist_jaw_and_target(_orient_camera_frame("innomaker_312", fr_pre))
        assert det_pre.jaw_fixed_uv is not None
        obs_pc = detect_wrist_pre_close_pocket(
            _orient_camera_frame("innomaker_312", fr_desc),
            jaw_anchor_uv=det_pre.jaw_fixed_uv,
            moving_jaw_anchor_uv=det_pre.jaw_moving_uv,
            observed_monotonic_s=100.0,
        )
        gate_pc = evaluate_pre_close_pocket_gate(obs_pc, DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV)
        return obs_pc, gate_pc, r_desc

    obs_t1, gate_t1, _ = _run_pre_close_replay(t1_dir, "pre_grasp_a0_hold", "descend_a0_hold")
    assert gate_t1.ok and gate_t1.status == "pocket_aligned_ready_to_close"
    assert obs_t1.pinch_fill_fraction >= 0.85

    obs_p8, gate_p8, _ = _run_pre_close_replay(p8_dir, "pre_grasp_a0_hold", "descend_a0_hold")
    assert gate_p8.ok and gate_p8.status == "pocket_aligned_ready_to_close"
    assert obs_p8.pinch_fill_fraction >= 0.65

    obs_1743, gate_1743, _ = _run_pre_close_replay(r1743, "wrist_ibvs_dwell_a0_i2_hold", "descend_a0_hold")
    assert not gate_1743.ok and gate_1743.status == "pocket_misaligned_retract"
    assert obs_1743.pinch_fill_fraction < 0.35

    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    cal_sha = "ab6c661f20acfdc0a0e64337fc0838e444e4bd3e5471f9faa3250d512b9c583d"
    for att, pre_ph, desc_ph in [
        ("a0", "wrist_ibvs_dwell_a0_i2_hold", "descend_a0_hold"),
        ("a1", "wrist_ibvs_dwell_a1_i1_hold", "descend_a1_hold"),
    ]:
        obs_pc, gate_pc, r_desc = _run_pre_close_replay(r1806, pre_ph, desc_ph)
        assert not gate_pc.ok and gate_pc.status == "pocket_misaligned_retract", f"18:06 {att} must be caught!"
        fk = kin.fk(r_desc["measured_deg"])
        j_world = compute_jaw_frame_wrist_jacobian(fk["jaw_open_axis"][:2])
        _, dec_pc = compute_pre_close_retract_decision(
            anchor_target_m=[-0.04562, 0.65798, 0.8230],
            current_target_m=[-0.04562, 0.65798, 0.8230],
            obs=obs_pc,
            expected_rel_uv=DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV,
            jacobian_xy_m_per_px=j_world,
            expected_calibration_sha256=cal_sha,
            now_monotonic_s=100.1,
        )
        assert dec_pc.action == "apply_correction"
        # Independently confirmed by overhead metrology (+12.09 mm X): pre-close trim moves cleanly in (+X, +Y)!
        assert dec_pc.delta_xyz_m[0] > 0.004 and dec_pc.delta_xyz_m[1] > 0.003


def test_so101_adapter_pre_close_pocket_retract_trim_and_fail_closed_abstain(tmp_path: Path) -> None:
    """Verify SO101PhysicalBenchAdapter retracts vertically on pre-close miss, trims + re-descends,
    and abstains safely without ever commanding grasp_close when pocket remains misaligned."""
    r1806 = SIM2CLAW_WT / "runs" / "physical_ab_20261211" / "in_place_benchmark_c2_20261211_1806"
    p8_dir = Path("/Users/kelly/Developer/skill-bridge/runs/live-readonly-inspection-20261211/phase8_freeze_stall_pick_place")
    if not (SO101_WORKCELL.is_file() and BENCH_CAM_CAL.is_file() and (r1806 / "live_session" / "receipt.json").is_file() and p8_dir.is_dir()):
        pytest.skip("Saved workcell or 18:06/Phase8 recordings unavailable")

    ls1806 = json.loads((r1806 / "live_session" / "receipt.json").read_text(encoding="utf-8"))
    rows1806 = [json.loads(ln) for ln in (r1806 / "live_session" / "telemetry.jsonl").read_text().splitlines() if ln.strip()]
    fr_pre_1806, _, _ = extract_frame_nearest_host_s(
        Path(ls1806["camera_bundle"]) / "innomaker_312",
        float([r for r in rows1806 if r.get("phase") == "wrist_ibvs_dwell_a1_i1_hold"][-1]["host_monotonic_s"]),
    )
    fr_miss_1806, _, _ = extract_frame_nearest_host_s(
        Path(ls1806["camera_bundle"]) / "innomaker_312",
        float([r for r in rows1806 if r.get("phase") == "descend_a1_hold"][-1]["host_monotonic_s"]),
    )
    rec_p8 = json.loads((p8_dir / "receipt.json").read_text(encoding="utf-8"))
    b_p8 = Path(rec_p8["camera_bundle"]) if Path(rec_p8["camera_bundle"]).is_dir() else Path("/Users/kelly/Developer/sim2claw") / rec_p8["camera_bundle"]
    rows_p8 = [json.loads(ln) for ln in (p8_dir / "telemetry.jsonl").read_text().splitlines() if ln.strip()]
    fr_ok_p8, _, _ = extract_frame_nearest_host_s(
        b_p8 / "innomaker_312",
        float([r for r in rows_p8 if r.get("phase") == "descend_a0_hold"][-1]["host_monotonic_s"]),
    )
    assert fr_pre_1806 is not None and fr_miss_1806 is not None and fr_ok_p8 is not None
    # Shift Phase8 frame vertically by -7 px / horizontally -30 px to share 18:06's fixed-jaw anchor (651, 524) vs Phase8 (681, 531)
    M_align = np.float32([[1.0, 0.0, -30.0], [0.0, 1.0, -7.0]])
    fr_ok_aligned = cv2.warpAffine(fr_ok_p8, M_align, (fr_ok_p8.shape[1], fr_ok_p8.shape[0]))

    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=load_calibration())
    so101_wc = json.loads(SO101_WORKCELL.read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    auth = PhysicalExecutionAuthorization(
        authorization_id="test-pre-close-gate",
        operator_id="unit_test",
        operator_ready=True,
        reviewed_gateway_schema=GATEWAY_SCHEMA,
        allowed_workcell_sha256=so101_wc["workcell_sha256"],
        issued_utc=now.isoformat().replace("+00:00", "Z"),
        expires_utc=(now + timedelta(minutes=10)).isoformat().replace("+00:00", "Z"),
        max_trials=2,
    )

    def _make_mock_session_cls(pre_close_frames: list[np.ndarray]) -> tuple[type[Any], list[str]]:
        moved_labels: list[str] = []

        class _Sess:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs
                self.kin = kin
                self.record_cameras = True
                self.measured_deg = [-0.5, -101.0, 88.0, -95.0, -75.0, 2.0]
                self.latched_grip_pct: float | None = None
                self.servo_events: list[dict[str, Any]] = []
                self.errors: list[str] = []
                self._pc_idx = 0
                self._in_pre_close = False
                self.receipt: dict[str, Any] = {
                    "passed": True,
                    "errors": [],
                    "use_sysid_v2_active": True,
                    "tracking_summary": {"arm5_rmse_deg": 0.4, "duration_s": 12.0},
                    "after_passive": {"all_six_torque_off": True},
                }

            def __enter__(self) -> "_Sess":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def move_to(self, label: str, target_deg: Any = None, **kwargs: Any) -> dict[str, Any]:
                moved_labels.append(label)
                if label.startswith("pre_close_dwell"):
                    self._in_pre_close = True
                elif label.startswith("wrist_ibvs_dwell"):
                    self._in_pre_close = False
                if target_deg is not None:
                    self.measured_deg = list(target_deg)
                    if label.startswith("grasp_close"):
                        self.measured_deg[5] = 9.05
                        self.latched_grip_pct = 7.10
                return {
                    "measured_deg": list(self.measured_deg),
                    "latched_grip_pct": self.latched_grip_pct,
                    "grip_event": None,
                }

            def move_waypoints(self, label: str, waypoints: Any, **kwargs: Any) -> dict[str, Any]:
                return self.move_to(label, waypoints[-1].target_deg, **kwargs)

            def snapshot_live(self, cams: Any = None, **kwargs: Any) -> dict[str, Any]:
                del cams, kwargs
                if self._in_pre_close:
                    img = pre_close_frames[min(self._pc_idx, len(pre_close_frames) - 1)]
                    self._pc_idx += 1
                else:
                    img = fr_pre_1806
                return {"innomaker_312": {"image": img.copy(), "host_monotonic_s": time.monotonic()}}

        return _Sess, moved_labels

    # Case A: Perturbed hint -> hover IBVS trims toward c2 -> first descend sees 18:06 miss ->
    # retracts vertically -> trims +7.2mm cleanly -> re-descends -> passes pre-close -> grasps!
    sess_ok_cls, labels_ok = _make_mock_session_cls([fr_miss_1806, fr_ok_aligned])
    req = PickPlaceTaskRequest(
        task_id="test_pc_retract_recover",
        object_id="pawn_target",
        pick_pose_hint_m=(-0.0560, 0.6480, 0.8230),
        place_pose_target_m=(-0.0435, 0.6570, 0.8230),
        allow_visual_servo=True,
        max_visual_servo_iters=1,
        max_grasp_retries=0,
    )
    adapter_ok = SO101PhysicalBenchAdapter(
        out_dir=tmp_path / "pc_recover",
        workcell_path=SO101_WORKCELL,
        cam_cal_path=BENCH_CAM_CAL,
        enable_wrist_ibvs=True,
        enable_pre_close_pocket_gate=True,
        pre_close_pocket_policy=WristPreClosePocketPolicy(max_retracks=1),
        session_factory=sess_ok_cls,
    )
    receipt_ok = ActionHarnessRunner().run(adapter_ok, req, out_dir=tmp_path / "pc_recover", physical_auth=auth)
    assert "pre_close_retract_a0_c0" in labels_ok
    assert "pre_close_trim_a0_c0" in labels_ok
    assert "descend_a0_pc1" in labels_ok
    assert "grasp_close_a0" in labels_ok
    assert labels_ok.index("pre_close_retract_a0_c0") < labels_ok.index("grasp_close_a0")
    assert receipt_ok.metrics.grasp_succeeded is True
    assert (tmp_path / "pc_recover" / "pre_close_pocket_a0_c0.jpg").is_file()
    assert (tmp_path / "pc_recover" / "pre_close_pocket_a0_c1.jpg").is_file()

    # Case B: Both descends remain misaligned -> NEVER closes jaws on empty air; retracts & abstains safely!
    sess_bad_cls, labels_bad = _make_mock_session_cls([fr_miss_1806, fr_miss_1806])
    adapter_bad = SO101PhysicalBenchAdapter(
        out_dir=tmp_path / "pc_abstain",
        workcell_path=SO101_WORKCELL,
        cam_cal_path=BENCH_CAM_CAL,
        enable_wrist_ibvs=True,
        enable_pre_close_pocket_gate=True,
        pre_close_pocket_policy=WristPreClosePocketPolicy(max_retracks=1),
        session_factory=sess_bad_cls,
    )
    receipt_bad = ActionHarnessRunner().run(adapter_bad, req, out_dir=tmp_path / "pc_abstain", physical_auth=auth)
    assert "pre_close_retract_a0_c0" in labels_bad
    assert "pre_close_retract_a0_c1" in labels_bad
    assert "grasp_close_a0" not in labels_bad  # NEVER closed blindly on empty air!
    assert adapter_bad._at_board_level is False
    assert receipt_bad.metrics.grasp_succeeded is False
    assert any(p.failure_code == "pre_close_pocket_misaligned" for p in receipt_bad.phases)
