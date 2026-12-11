"""Offline tests for physical A/B safety finalization, stereo metrology, and study aggregation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.action_harness.adapters.so101_physical import (
    SO101PhysicalBenchAdapter,
    measure_independent_pawn_placement,
)
from sim2claw.action_harness.contracts import (
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    ProofClass,
    sha256_file,
    sha256_of,
)
from sim2claw.action_harness.lifecycle import ActionHarnessRunner
from sim2claw.action_harness.physical_ab_runner import (
    PHYSICAL_AB_SUMMARY_SCHEMA,
    PHYSICAL_AB_TRIAL_SCHEMA,
    build_sync_verified_physical_ab_protocol,
    summarize_physical_ab_study,
)
from sim2claw.bench_closed_loop import BenchCameraCalibration
from sim2claw.physical_gateway import GATEWAY_SCHEMA, PhysicalGatewayError
from sim2claw.robot_bench import RobotKinematics, _orient_camera_frame
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

from test_robot_bench import SAMPLE_CAL


def _setup_mock_cals(tmp_path: Path) -> tuple[dict[str, Path], PhysicalExecutionAuthorization]:
    cam_p = tmp_path / "bench_cameras_v1.json"
    BenchCameraCalibration(
        projections={"logitech_overhead": np.eye(3, 4), "innomaker_833": np.eye(3, 4)},
        board_top_z_m=0.809131,
        reproj_rmse_px={"logitech_overhead": 1.0, "innomaker_833": 2.0},
        loo_3d_rmse_mm=2.21,
    ).save(cam_p)
    motor_p = tmp_path / "so101_follower.json"
    motor_p.write_text(json.dumps(SAMPLE_CAL), encoding="utf-8")
    mass_p = tmp_path / "follower_mass_profile_innomaker_v1.json"
    mass_p.write_text(json.dumps({"total_g": 1016.5}), encoding="utf-8")
    sysid_p = tmp_path / "candidate_actuator_model.json"
    sysid_p.write_text(json.dumps({"model": {"model_id": "test"}}), encoding="utf-8")
    expected_wc_sha = sha256_of(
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
        authorization_id="auth-offline-unit-test",
        operator_id="unit_test_op",
        operator_ready=True,
        reviewed_gateway_schema=GATEWAY_SCHEMA,
        allowed_workcell_sha256=expected_wc_sha,
        issued_utc=(now - timedelta(minutes=1)).isoformat(),
        expires_utc=(now + timedelta(minutes=20)).isoformat(),
        max_trials=5,
    )
    return {"cam": cam_p, "motor": motor_p, "mass": mass_p, "sysid": sysid_p}, auth


def test_physical_adapter_skips_motion_on_gateway_fault_and_retreats_on_clean_miss(
    tmp_path: Path,
) -> None:
    cals, auth = _setup_mock_cals(tmp_path)

    class _TrackingSession:
        def __init__(
            self,
            out_dir: Path,
            *,
            fault_on_label: str | None = None,
            always_miss_grasp: bool = False,
            **kwargs: Any,
        ) -> None:
            self.out_dir = Path(out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.fault_on_label = fault_on_label
            self.always_miss_grasp = always_miss_grasp
            self.record_cameras = False
            self.kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=SAMPLE_CAL)
            self.start_deg = np.array([0.04, -102.99, 93.32, -102.15, -75.82, 2.24])
            self.measured_deg = self.start_deg.copy()
            self.latched_grip_pct: float | None = None
            self.moves: list[str] = []
            self.exited = False
            self.receipt: dict[str, Any] | None = None

        def __enter__(self) -> "_TrackingSession":
            return self

        def move_to(self, label: str, target_deg: Any = None, **kwargs: Any) -> dict[str, Any]:
            self.moves.append(label)
            if self.fault_on_label and label == self.fault_on_label:
                raise PhysicalGatewayError(f"Simulated gateway fault at {label}")
            if target_deg is not None:
                self.measured_deg = np.asarray(target_deg, dtype=np.float64).copy()
            if label.startswith("grasp_close") and self.always_miss_grasp:
                self.measured_deg[5] = 0.2
                self.latched_grip_pct = None
            return {
                "label": label,
                "measured_deg": self.measured_deg.tolist(),
                "desired_deg": self.measured_deg.tolist(),
                "latched_grip_pct": self.latched_grip_pct,
            }

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            self.exited = True
            self.receipt = {
                "passed": self.fault_on_label is None,
                "errors": ["gateway fault"] if self.fault_on_label else [],
                "after_passive": {"all_six_torque_off": True},
                "tracking_summary": {"arm5_rmse_deg": 0.5, "duration_s": 5.0},
            }

    req = PickPlaceTaskRequest(
        task_id="fault_test",
        object_id="pawn_target",
        pick_pose_hint_m=(-0.03249, 0.69608, 0.82463),
        place_pose_target_m=(-0.03200, 0.65600, 0.82463),
        max_grasp_retries=0,
    )

    # 1. Gateway fault at descend_a0 -> safe_finalize MUST NOT issue unfold_return or park_rest!
    fault_sessions: list[_TrackingSession] = []

    def _fault_factory(od: Path, **kw: Any) -> _TrackingSession:
        s = _TrackingSession(od, fault_on_label="descend_a0", **kw)
        fault_sessions.append(s)
        return s

    ad_fault = SO101PhysicalBenchAdapter(
        out_dir=tmp_path / "fault_run",
        use_sysid_v2=False,
        cam_cal_path=cals["cam"],
        motor_cal_path=cals["motor"],
        mass_profile_path=cals["mass"],
        session_factory=_fault_factory,
    )
    rec_fault = ActionHarnessRunner().run(ad_fault, req, physical_auth=auth)
    assert rec_fault.passed is False
    assert fault_sessions[0].exited is True
    assert "unfold_return" not in fault_sessions[0].moves
    assert "park_rest" not in fault_sessions[0].moves

    # 2. Clean final grasp miss at board level -> MUST execute abort_reopen + abort_retreat before unfold!
    miss_sessions: list[_TrackingSession] = []

    def _miss_factory(od: Path, **kw: Any) -> _TrackingSession:
        s = _TrackingSession(od, always_miss_grasp=True, **kw)
        miss_sessions.append(s)
        return s

    ad_miss = SO101PhysicalBenchAdapter(
        out_dir=tmp_path / "miss_run",
        use_sysid_v2=False,
        cam_cal_path=cals["cam"],
        motor_cal_path=cals["motor"],
        mass_profile_path=cals["mass"],
        session_factory=_miss_factory,
    )
    rec_miss = ActionHarnessRunner().run(ad_miss, req, physical_auth=auth)
    assert rec_miss.passed is False
    moves = miss_sessions[0].moves
    assert "abort_reopen" in moves and "abort_retreat" in moves
    assert moves.index("abort_retreat") < moves.index("unfold_return") < moves.index("park_rest")


def test_independent_stereo_metrology_on_retained_phase8_recording(tmp_path: Path) -> None:
    cal_p = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/calibration/bench_cameras_v1.json")
    p8_bundle = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/recordings/20261211T093311Z-0f621be0fa")
    if not cal_p.is_file() or not (p8_bundle / "logitech_overhead" / "video.mov").is_file():
        pytest.skip("Retained phase8 camera bundle not present")

    cal = BenchCameraCalibration.load(cal_p)
    before: dict[str, np.ndarray] = {}
    after: dict[str, np.ndarray] = {}
    for cam in ("logitech_overhead", "innomaker_833"):
        cap = cv2.VideoCapture(str(p8_bundle / cam / "video.mov"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 2)
        _, f0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 3))
        _, f1 = cap.read()
        cap.release()
        before[cam] = _orient_camera_frame(cam, f0)
        after[cam] = _orient_camera_frame(cam, f1)

    proof_p = tmp_path / "phase8_metro_proof.jpg"
    res = measure_independent_pawn_placement(
        before_frames=before,
        after_frames=after,
        cal=cal,
        pick_target_m=(-0.03249, 0.69608, 0.82463),
        place_target_m=(-0.03200, 0.65600, 0.82463),
        out_proof_path=proof_p,
    )
    assert res["uses_robot_encoders"] is False
    assert res["available"] is True
    assert res["moved_detected"] is True
    assert res["upright"] is True
    assert res["end_height_mm"] is not None and res["end_height_mm"] >= 30.0
    assert res["placement_error_mm"] is not None and res["placement_error_mm"] <= 15.0
    assert proof_p.is_file()


def test_sync_verified_protocol_and_study_summary(tmp_path: Path) -> None:
    wf_wc = (
        Path(__file__).resolve().parents[2]
        / "world-forge"
        / "outputs"
        / "bundles"
        / "so101_pawn_bench_calibrated"
        / "workcell_description.json"
    )
    if not wf_wc.is_file():
        pytest.skip("Calibrated pawn workcell bundle not present")

    proto = build_sync_verified_physical_ab_protocol(workcell_path=wf_wc)
    assert proto["sync_route_20hz_verified_both_arms"] is True
    assert proto["design"]["sample_size"]["total_physical_trials"] == 20
    assert len(proto["pinned_calibrations"]["workcell_sha256"]) == 64

    # Build a synthetic physical study directory with 2 paired blocks and verify aggregation
    study = tmp_path / "study"
    proto_p = study / "protocol.json"
    study.mkdir()
    proto_p.write_text(json.dumps(proto), encoding="utf-8")

    for t_i, blk, pid, arm, passed, rmse, err in [
        (1, 0, "sq0_c1_to_c2", "A_ff_off", False, 1.45, None),
        (2, 0, "sq0_c1_to_c2", "B_ff_on", True, 0.68, 6.2),
        (3, 0, "sq2_a1_to_a2", "A_ff_off", True, 1.38, 11.4),
        (4, 0, "sq2_a1_to_a2", "B_ff_on", True, 0.62, 5.1),
    ]:
        tdir = study / f"trial_{t_i:02d}_b{blk}_{pid}_{arm}"
        tdir.mkdir()
        rec = {
            "schema": PHYSICAL_AB_TRIAL_SCHEMA,
            "proof_class": ProofClass.PHYSICAL_ROBOT_BENCH.value,
            "authority_tier": "physical",
            "physical_validated": True,
            "trial_index": t_i,
            "block": blk,
            "pair_id": pid,
            "arm": arm,
            "passed_independent": passed,
            "gateway_clean": True,
            "all_six_torque_off_verified": True,
            "human_intervention": False,
            "metrics": {
                "grasp_succeeded": passed,
                "lift_succeeded": passed,
                "slip_detected": False,
                "arm5_rmse_deg": rmse,
                "independent_placement_error_mm": err,
                "duration_s": 32.0,
                "overhead_jaw_detected": True,
            },
        }
        (tdir / "physical_ab_trial.json").write_text(json.dumps(rec), encoding="utf-8")

    summary = summarize_physical_ab_study(study, protocol_path=proto_p)
    assert summary["schema"] == PHYSICAL_AB_SUMMARY_SCHEMA
    assert summary["completed_total_trials"] == 4
    assert summary["completed_pairs"] == 2
    assert summary["paired_comparison_b_minus_a"]["arm_b_only_wins"] == 1
    assert summary["paired_comparison_b_minus_a"]["tracking_rmse_delta_deg"]["mean"] < -0.7

    # Mixing a simulated record into a physical study dir MUST fail closed!
    bad = study / "trial_99_b0_fake_A_ff_off"
    bad.mkdir()
    (bad / "physical_ab_trial.json").write_text(
        json.dumps({"proof_class": ProofClass.SIMULATION_CALIBRATED.value, "physical_validated": False}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-physical trial record"):
        summarize_physical_ab_study(study, protocol_path=proto_p)
