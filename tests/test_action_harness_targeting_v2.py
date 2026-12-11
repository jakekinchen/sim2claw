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
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.action_harness import (
    ActionHarnessRunner,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    SetOfMarkSelector,
    StationaryDwellGate,
    WristIBVSPolicy,
    build_som_prompt_payload,
    compute_release_command_from_latch,
    compute_twin_grasp_spec,
    compute_wrist_ibvs_decision,
    evaluate_wrist_corridor_gate,
    parse_and_validate_som_selection,
    render_set_of_mark_overlay,
)
from sim2claw.action_harness.adapters.so101_physical import (
    SO101PhysicalBenchAdapter,
    measure_independent_pawn_placement,
    propose_som_candidates_from_overhead,
    so101_aperture_to_grip_pct,
)
from sim2claw.bench_closed_loop import (
    DEFAULT_BENCH_CAM_CAL,
    BenchCameraCalibration,
    RobotKinematics,
    compile_cartesian_z_waypoints,
    compile_trajectory,
    detect_wrist_jaw_and_target,
    extract_frame_nearest_host_s,
    load_calibration,
    solve_pinch_ik,
)
from sim2claw.physical_gateway import GATEWAY_SCHEMA
from sim2claw.robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    SysIDv2Feedforward,
    _orient_camera_frame,
)
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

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
