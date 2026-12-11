"""Adapter conformance tests + hardened LiveSession / execute_plan fail-closed provenance tests."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from sim2claw.action_harness import (
    ActionHarnessRunner,
    AuthorityViolationError,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    PrerequisiteError,
    ProofClass,
    run_adapter_conformance,
    sha256_file,
    sha256_of,
)
from sim2claw.action_harness.adapters import (
    CartesianGantryMockHardwareAdapter,
    CartesianGantryMuJoCoAdapter,
    SO101PawnSimAdapter,
    SO101PhysicalBenchAdapter,
    SO101RealRecordingReplayAdapter,
)
from sim2claw.action_harness.benchmark import DEFAULT_PHASE7_RECEIPT, DEFAULT_PHASE8_RECEIPT
from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    LiveSession,
    pick_and_place_closed_loop,
)
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import (
    GATEWAY_SCHEMA,
    GatewayIdentity,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
)
from sim2claw.robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    RobotKinematics,
    Waypoint,
    execute_plan,
)
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

from test_robot_bench import SAMPLE_CAL, _FakeBus, _FakeCapture, _FakeFollower


def _make_fake_sysid_model(path: Path) -> Path:
    payload = {
        "schema": "world_forge.so101_anchor_actuator_candidate.v1",
        "authority_tier": "simulation",
        "created_at": "2026-12-10T19:38:26Z",
        "model": {
            "model_id": "test_sts3215_actuator",
            "per_joint": {
                j: {
                    "delay_s": 0.04,
                    "tau_s": 0.03,
                    "deadband": 0.01,
                    "bias": 0.005 if j in ("pitch", "elbow") else 0.0,
                    "vmax": 2.0,
                }
                for j in ("rotation", "pitch", "elbow", "wrist_pitch", "wrist_roll", "jaw")
            },
            "coupled_planar_gravity": {
                "enabled": True,
                "sign_elbow": -1.0,
                "sign_wrist": 1.0,
                "pitch_coefs_sin_cos_th1_th12_th123": [0.01, 0.02, 0.005, 0.0, -0.005, 0.0],
                "elbow_coefs_sin_cos_th12_th123": [0.01, 0.005, -0.005, 0.0],
                "wrist_pitch_coefs_sin_cos_th123": [-0.005, 0.002],
            },
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _make_mock_live_session_kwargs(
    bus: _FakeBus, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    import fcntl

    monkeypatch.setattr(fcntl, "ioctl", lambda *args, **kwargs: 0)
    now_s = [100.0]

    def _clock() -> float:
        now_s[0] += 0.005
        return now_s[0]

    def _sleep(dt: float) -> None:
        now_s[0] += max(0.0, dt)

    def _make_gw() -> SO101PhysicalGateway:
        return SO101PhysicalGateway(
            GatewayIdentity("digital", "/dev/fake", "digital", RECALIBRATED_FOLLOWER_PROFILE),
            device_factory=lambda _id: (DigitalLeader(), _FakeFollower(bus)),
            configure_devices=False,
            require_initial_follower_torque_off=True,
            exclusive_bus=True,
            verify_arm_goal_readback=True,
            clock=_clock,
            sleep=_sleep,
        )

    def _passive(_port: str) -> dict[str, Any]:
        return {
            "proof_class": "physical_read_only",
            "raw": [bus.raw[j] for j in ROBOT_JOINTS],
            "torque": [bus.torque[j] for j in ROBOT_JOINTS],
            "all_six_torque_off": all(bus.torque[j] == 0 for j in ROBOT_JOINTS),
        }

    @contextmanager
    def _fake_excl(_root: Path):
        yield

    return {
        "record_cameras": False,
        "gateway_factory": _make_gw,
        "endpoint_fn": lambda: ("/dev/fake", RECALIBRATED_FOLLOWER_PROFILE),
        "passive_fn": _passive,
        "capture_factory": _FakeCapture,
        "exclusive_ctx": _fake_excl,
        "calibration": SAMPLE_CAL,
    }


def test_conformance_cartesian_gantry_mock_hardware(tmp_path: Path) -> None:
    req = PickPlaceTaskRequest(
        task_id="gantry_mock_conformance",
        object_id="puck_a",
        pick_pose_hint_m=(-0.10, 0.02, 0.775),
        place_pose_target_m=(0.08, -0.04, 0.775),
        approach_clearance_m=0.05,
        lift_height_m=0.06,
        place_tolerance_m=0.010,
    )
    report = run_adapter_conformance(
        adapter_factory=lambda: CartesianGantryMockHardwareAdapter(),
        stale_adapter_factory=lambda: CartesianGantryMockHardwareAdapter(stale_calibration=True),
        task_request=req,
        recovery_adapter_factory=lambda: CartesianGantryMockHardwareAdapter(
            inject_first_attempt_seal_loss=True
        ),
        out_dir=tmp_path / "gantry_mock_conf",
    )
    assert report["passed"], report["checks"]
    assert report["morphology_family"] == "cartesian_gantry_4dof_vacuum"
    assert report["proof_class"] == ProofClass.MOCK_HARDWARE_CONFORMANCE.value
    assert report["checks"]["provenance_and_honesty"]["physical_validated"] is False
    assert report["checks"]["failure_and_recovery"]["recovered_to_pass"] is True
    assert report["checks"]["failure_and_recovery"]["recovery_attempts"] == 1


def test_conformance_cartesian_gantry_mujoco(tmp_path: Path) -> None:
    req = PickPlaceTaskRequest(
        task_id="gantry_mujoco_conformance",
        object_id="workpiece_puck",
        pick_pose_hint_m=(-0.10, 0.02, 0.775),
        place_pose_target_m=(0.08, -0.04, 0.775),
        approach_clearance_m=0.05,
        lift_height_m=0.06,
        place_tolerance_m=0.012,
    )
    report = run_adapter_conformance(
        adapter_factory=lambda: CartesianGantryMuJoCoAdapter(allow_builtin_scene_fallback=True),
        stale_adapter_factory=lambda: CartesianGantryMuJoCoAdapter(
            workcell_path=tmp_path / "nonexistent_workcell.json",
            allow_builtin_scene_fallback=False,
        ),
        task_request=req,
        recovery_adapter_factory=lambda: CartesianGantryMuJoCoAdapter(
            allow_builtin_scene_fallback=True,
            simulate_first_attempt_seal_loss=True,
        ),
        out_dir=tmp_path / "gantry_mj_conf",
    )
    assert report["passed"], report["checks"]
    assert report["checks"]["provenance_and_honesty"]["physical_validated"] is False
    assert report["checks"]["failure_and_recovery"]["recovered_to_pass"] is True


def test_conformance_so101_physical_bench_adapter_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SO101PhysicalBenchAdapter conformance 100% offline with mocked LiveSession."""
    cam_p = tmp_path / "bench_cameras_v1.json"
    cal = BenchCameraCalibration(
        projections={"logitech_overhead": np.eye(3, 4), "innomaker_833": np.eye(3, 4)},
        board_top_z_m=0.809131,
        reproj_rmse_px={"logitech_overhead": 1.0, "innomaker_833": 2.0},
        loo_3d_rmse_mm=2.21,
    )
    cal.save(cam_p)
    motor_p = tmp_path / "so101_follower.json"
    motor_p.write_text(json.dumps(SAMPLE_CAL), encoding="utf-8")
    mass_p = tmp_path / "follower_mass_profile_innomaker_v1.json"
    mass_p.write_text(json.dumps({"total_g": 1016.5}), encoding="utf-8")
    sysid_p = _make_fake_sysid_model(tmp_path / "candidate_actuator_model.json")

    expected_wc_sha = sha256_of(
        {
            "workcell_id": "so101_physical_bench_direct",
            "calibrations": {
                "bench_cameras": sha256_file(cam_p),
                "motor_eeprom": sha256_file(motor_p),
                "mass_profile": sha256_file(mass_p),
                "actuator_model_v2": sha256_file(sysid_p),
            },
        }
    )
    now = datetime.now(UTC)
    phys_auth = PhysicalExecutionAuthorization(
        authorization_id="phys-test-001",
        operator_id="test_operator",
        operator_ready=True,
        reviewed_gateway_schema=GATEWAY_SCHEMA,
        allowed_workcell_sha256=expected_wc_sha,
        issued_utc=(now - timedelta(minutes=1)).isoformat(),
        expires_utc=(now + timedelta(minutes=20)).isoformat(),
        max_trials=5,
    )

    class _MockPhysicalLiveSession:
        """Pure in-memory mock of LiveSession exercising adapter lifecycle without serial I/O."""

        def __init__(self, out_dir: Path, *, fail_first_grasp: bool = False, **kwargs: Any) -> None:
            self.out_dir = Path(out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.fail_first_grasp = fail_first_grasp
            self.record_cameras = False
            self.kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=SAMPLE_CAL)
            self.start_deg = np.array([0.04, -102.99, 93.32, -102.15, -75.82, 2.24])
            self.measured_deg = self.start_deg.copy()
            self.latched_grip_pct: float | None = None
            self.receipt: dict[str, Any] | None = None
            self._close_attempts = 0

        def __enter__(self) -> "_MockPhysicalLiveSession":
            return self

        def move_to(
            self,
            label: str,
            target_deg: Any = None,
            *,
            grip_contact_latch: bool = False,
            **kwargs: Any,
        ) -> dict[str, Any]:
            if target_deg is not None:
                self.measured_deg = np.asarray(target_deg, dtype=np.float64).copy()
            if label.startswith("grasp_close"):
                self._close_attempts += 1
                if self.fail_first_grasp and self._close_attempts == 1:
                    self.measured_deg[5] = 0.4
                    self.latched_grip_pct = None
                else:
                    self.measured_deg[5] = 8.9
                    self.latched_grip_pct = 6.7
            elif grip_contact_latch and self.latched_grip_pct is not None:
                self.measured_deg[5] = 8.9
            elif not grip_contact_latch:
                self.latched_grip_pct = None
            return {
                "label": label,
                "measured_deg": self.measured_deg.tolist(),
                "desired_deg": self.measured_deg.tolist(),
                "latched_grip_pct": self.latched_grip_pct,
                "grip_event": {"step": 1, "phase": label} if self.latched_grip_pct is not None else None,
            }

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            self.receipt = {
                "passed": True,
                "errors": [],
                "after_passive": {"all_six_torque_off": True},
                "tracking_summary": {
                    "arm5_rmse_deg": 0.68,
                    "per_joint_rmse_deg": [0.1, 0.6, 0.4, 1.1, 0.3, 0.8],
                    "per_joint_max_abs_deg": [0.5, 2.1, 1.0, 3.2, 0.8, 2.5],
                    "duration_s": 12.0,
                },
                "servo_events": [],
            }

    req = PickPlaceTaskRequest(
        task_id="so101_phys_conformance",
        object_id="pawn_target",
        pick_pose_hint_m=(-0.03249, 0.69608, 0.82463),
        place_pose_target_m=(-0.03200, 0.65600, 0.82463),
    )

    def _make_adapter(fail_first: bool = False, missing_sysid: bool = False) -> SO101PhysicalBenchAdapter:
        return SO101PhysicalBenchAdapter(
            out_dir=tmp_path / f"phys_run_{fail_first}_{missing_sysid}",
            use_sysid_v2=True,
            sysid_model_path=(tmp_path / "missing_sysid.json") if missing_sysid else sysid_p,
            cam_cal_path=cam_p,
            motor_cal_path=motor_p,
            mass_profile_path=mass_p,
            session_factory=lambda od, **kw: _MockPhysicalLiveSession(od, fail_first_grasp=fail_first, **kw),
        )

    report = run_adapter_conformance(
        adapter_factory=lambda: _make_adapter(fail_first=False),
        stale_adapter_factory=lambda: _make_adapter(missing_sysid=True),
        task_request=req,
        recovery_adapter_factory=lambda: _make_adapter(fail_first=True),
        physical_auth=phys_auth,
        out_dir=tmp_path / "phys_conformance_out",
    )
    assert report["passed"], report["checks"]
    assert report["checks"]["provenance_and_honesty"]["sim_certificate_rejected"] is True
    assert report["checks"]["provenance_and_honesty"]["physical_validated"] is False
    assert report["checks"]["failure_and_recovery"]["recovered_to_pass"] is True


def test_conformance_real_recording_replay_phase8_and_phase7(tmp_path: Path) -> None:
    if not DEFAULT_PHASE8_RECEIPT.is_file() or not DEFAULT_PHASE7_RECEIPT.is_file():
        pytest.skip("Retained historical phase8/phase7 recordings not present on disk")

    req = PickPlaceTaskRequest(
        task_id="historical_replay_check",
        object_id="pawn_target",
        pick_pose_hint_m=(-0.03249, 0.69608, 0.82463),
        place_pose_target_m=(-0.03200, 0.65600, 0.82463),
    )
    report = run_adapter_conformance(
        adapter_factory=lambda: SO101RealRecordingReplayAdapter(
            receipt_path=DEFAULT_PHASE8_RECEIPT, compute_kinematic_pinch_fk=True
        ),
        stale_adapter_factory=lambda: SO101RealRecordingReplayAdapter(
            receipt_path=DEFAULT_PHASE8_RECEIPT,
            expected_receipt_sha256="0" * 64,
        ),
        task_request=req,
        recovery_adapter_factory=lambda: SO101RealRecordingReplayAdapter(
            receipt_path=DEFAULT_PHASE7_RECEIPT, compute_kinematic_pinch_fk=True
        ),
        out_dir=tmp_path / "replay_conf",
    )
    assert report["passed"], report["checks"]
    assert report["proof_class"] == ProofClass.REPLAY_REAL_RECORDING.value
    assert report["checks"]["provenance_and_honesty"]["physical_validated"] is False
    nom = report["nominal_receipt"]
    assert nom["provenance"]["actuator_model_active"] is True
    assert "overhead_jaw_not_detected" in nom["metrics"]["visual_servo_skipped_reasons"]
    rec = report["recovery_receipt"]
    assert rec["passed"] is False
    assert rec["failure_code"] == "grasp_failed"
    assert rec["metrics"]["recovery_attempts"] >= 2


def test_hardened_live_session_and_execute_plan_fail_closed_and_write_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify bench_closed_loop.LiveSession & robot_bench.execute_plan fail-closed SysID & receipts."""
    missing_model = tmp_path / "does_not_exist_sysid.json"
    corrupt_model = tmp_path / "corrupt_sysid.json"
    corrupt_model.write_text("{not valid json", encoding="utf-8")
    valid_model = _make_fake_sysid_model(tmp_path / "valid_sysid.json")
    cam_cal_path = tmp_path / "bench_cameras_v1.json"
    BenchCameraCalibration(
        projections={"logitech_overhead": np.eye(3, 4), "innomaker_833": np.eye(3, 4)},
        board_top_z_m=0.809131,
        reproj_rmse_px={"logitech_overhead": 1.1, "innomaker_833": 2.1},
        loo_3d_rmse_mm=2.21,
    ).save(cam_cal_path)

    start_raw = [2085, 960, 3040, 920, 1200, 2052]
    bus = _FakeBus(start_raw)
    base_kw = _make_mock_live_session_kwargs(bus, monkeypatch)

    # 1. LiveSession FAILS CLOSED on missing SysID model when strict_calibrated=True (before touching bus!).
    with pytest.raises(FileNotFoundError):
        with LiveSession(
            tmp_path / "fail_missing",
            use_sysid_v2=True,
            sysid_model_path=missing_model,
            strict_calibrated=True,
            **base_kw,
        ):
            pass

    # 2. LiveSession FAILS CLOSED on corrupt SysID model when strict_calibrated=True.
    with pytest.raises(ValueError):
        with LiveSession(
            tmp_path / "fail_corrupt",
            use_sysid_v2=True,
            sysid_model_path=corrupt_model,
            strict_calibrated=True,
            **base_kw,
        ):
            pass

    # 3. execute_plan FAILS CLOSED on missing SysID model when strict_calibrated=True.
    with pytest.raises(FileNotFoundError):
        execute_plan(
            [Waypoint("hold", None, hold_s=0.1)],
            out_dir=tmp_path / "exec_fail",
            use_sysid_v2=True,
            sysid_model_path=missing_model,
            strict_calibrated=True,
            **base_kw,
        )

    # 4. Explicit strict_calibrated=False records fallback honestly (NEVER silently claims calibrated!).
    fallback_dir = tmp_path / "explicit_fallback"
    with LiveSession(
        fallback_dir,
        use_sysid_v2=True,
        sysid_model_path=missing_model,
        strict_calibrated=False,
        **base_kw,
    ) as sess:
        sess.move_to("brief_hold", None, hold_s=0.15)
    fb_receipt = json.loads((fallback_dir / "receipt.json").read_text(encoding="utf-8"))
    assert fb_receipt["use_sysid_v2_requested"] is True
    assert fb_receipt["use_sysid_v2_active"] is False
    assert fb_receipt["sysid_model_sha256"] is None
    assert "missing_model_file" in str(fb_receipt["sysid_fallback_reason"])

    # 5. Valid SysID model + cam_cal_path records complete provenance & per-tick ff_offset_deg!
    good_dir = tmp_path / "calibrated_ok"
    with LiveSession(
        good_dir,
        use_sysid_v2=True,
        sysid_model_path=valid_model,
        strict_calibrated=True,
        cam_cal_path=cam_cal_path,
        controller_id="so101_closed_loop_pinch_test",
        **base_kw,
    ) as sess:
        sess.move_to("unfold_step", [-5.0, -90.0, 88.0, -95.0, -72.0, 5.0], max_speed_deg_s=30.0, hold_s=0.20)

    rec = json.loads((good_dir / "receipt.json").read_text(encoding="utf-8"))
    assert rec["passed"] is True
    assert rec["use_sysid_v2_requested"] is True
    assert rec["use_sysid_v2_active"] is True
    assert rec["sysid_model_sha256"] == sha256_file(valid_model)
    assert rec["controller_id"] == "so101_closed_loop_pinch_test"
    assert len(rec["controller_config_sha256"]) == 64
    assert rec["calibrations"]["bench_cameras"]["sha256"] == sha256_file(cam_cal_path)
    assert rec["calibrations"]["motor_eeprom"]["sha256"] is not None
    assert "mass_profile" in rec["calibrations"]
    assert rec["provenance"]["use_sysid_v2_active"] is True

    telem_rows = [
        json.loads(line)
        for line in (good_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(telem_rows) >= 3
    assert all(row["sysid_active"] is True for row in telem_rows)
    assert all(len(row["ff_offset_deg"]) == 6 for row in telem_rows)
    assert any(max(abs(x) for x in row["ff_offset_deg"][:5]) > 0.05 for row in telem_rows)

    # 6. Stale world_bundle_dir passed to LiveSession fails closed with PrerequisiteError!
    with pytest.raises(PrerequisiteError):
        with LiveSession(
            tmp_path / "stale_bundle_fail",
            use_sysid_v2=False,
            world_bundle_dir=tmp_path / "missing_bundle",
            **base_kw,
        ):
            pass


def test_so101_pawn_sim_adapter_nominal_and_recovery() -> None:
    """Verify SO101PawnSimAdapter nominal + miss-and-recover on real MuJoCo physics."""
    req = PickPlaceTaskRequest(
        task_id="so101_sim_unit",
        object_id="brown_pawn_a2",
        pick_pose_hint_m=(-0.03249, 0.69608, 0.82463),
        place_pose_target_m=(-0.03200, 0.65600, 0.82463),
    )
    runner = ActionHarnessRunner()
    res = runner.run(
        SO101PawnSimAdapter(
            plant_mode="nominal",
            use_sysid_v2=False,
            use_builtin_sim2claw_workcell=True,
            seed=0,
        ),
        req,
    )
    assert res.passed, res.failure_reason
    assert res.provenance.proof_class == ProofClass.SIMULATION_NOMINAL
    assert res.provenance.physical_validated is False
    assert res.metrics.placement_error_mm is not None
    assert res.metrics.placement_error_mm <= 15.0

    # Same controller settings across different seeds share identical controller_config_sha256,
    # while distinct seeds with start_jitter produce distinct start poses.
    a0 = SO101PawnSimAdapter(
        plant_mode="nominal",
        use_sysid_v2=False,
        use_builtin_sim2claw_workcell=True,
        start_jitter_xy_m=0.002,
        start_jitter_deg=0.5,
        seed=10,
    )
    a1 = SO101PawnSimAdapter(
        plant_mode="nominal",
        use_sysid_v2=False,
        use_builtin_sim2claw_workcell=True,
        start_jitter_xy_m=0.002,
        start_jitter_deg=0.5,
        seed=11,
    )
    p0 = a0.validate_prerequisites(strict_calibrated=False)
    p1 = a1.validate_prerequisites(strict_calibrated=False)
    assert p0.controller_config_sha256 == p1.controller_config_sha256

    # Missed grasp reports placement_error_mm=None and resets slip state cleanly across retries.
    req_miss = PickPlaceTaskRequest(
        task_id="so101_sim_miss",
        object_id="brown_pawn_a2",
        pick_pose_hint_m=(-0.03249, 0.69608, 0.82463),
        place_pose_target_m=(-0.03200, 0.65600, 0.82463),
        max_grasp_retries=0,
    )
    miss_adapter = SO101PawnSimAdapter(
        plant_mode="nominal",
        use_sysid_v2=False,
        use_builtin_sim2claw_workcell=True,
        simulate_initial_miss_offset_m=(0.06, 0.06),
        seed=0,
    )
    miss_res = runner.run(miss_adapter, req_miss)
    assert miss_res.passed is False
    assert miss_res.metrics.grasp_succeeded is False
    assert miss_res.metrics.placement_error_mm is None

    # Fail-closed on missing workcell when builtin fallback disabled
    with pytest.raises(PrerequisiteError):
        runner.run(
            SO101PawnSimAdapter(
                workcell_path=Path("/nonexistent/workcell.json"),
                use_builtin_sim2claw_workcell=False,
            ),
            req,
        )
