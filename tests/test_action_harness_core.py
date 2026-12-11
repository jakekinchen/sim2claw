"""Core action harness tests: zero-SO-101 AST audit, fail-closed loader, auth, lifecycle."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from typing import Any

import pytest

from sim2claw.action_harness import (
    ACTION_HARNESS_VERSION,
    FAILURE_FEEDBACK_SCHEMA,
    ActionHarnessRunner,
    ActionRunReceipt,
    AdapterActionPlan,
    AuthorityTier,
    AuthorityViolationError,
    BackendDifferences,
    CalibrationRecord,
    LifecyclePhase,
    ObservationContract,
    PhaseOutcome,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    PrerequisiteError,
    ProofClass,
    RunProvenance,
    TrialMetrics,
    canonical_json_bytes,
    compute_workcell_sha256,
    ensure_physical_authorization,
    evaluate_pick_place_success,
    load_and_verify_workcell,
    sha256_file,
    sha256_of,
    verify_world_bundle_dir,
)

CORE_MODULE_DIR = (
    Path(__file__).resolve().parents[1] / "src" / "sim2claw" / "action_harness"
)
CORE_FILES = (
    "__init__.py",
    "alignment.py",
    "contracts.py",
    "grasp_planner.py",
    "in_place_benchmark.py",
    "som_targeting.py",
    "wrist_ibvs.py",
    "workcell_loader.py",
    "lifecycle.py",
    "conformance.py",
)
FORBIDDEN_ROBOT_TOKENS = (
    "so101",
    "shoulder_pan",
    "innomaker",
    "sts3215",
    "feetech",
    "left_gripper",
)


def test_core_modules_contain_zero_so101_assumptions_ast_and_text() -> None:
    """AST + raw-source audit proving core harness modules have zero robot-specific strings/identifiers."""
    violations: list[str] = []
    for fname in CORE_FILES:
        path = CORE_MODULE_DIR / fname
        assert path.is_file(), f"Missing core module {path}"
        source = path.read_text(encoding="utf-8")
        lower_src = source.lower()
        for tok in FORBIDDEN_ROBOT_TOKENS:
            if tok in lower_src:
                violations.append(f"{fname}: forbidden token {tok!r} in source text")

        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            candidates: list[str] = []
            if isinstance(node, ast.Name):
                candidates.append(node.id)
            elif isinstance(node, ast.Attribute):
                candidates.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                candidates.append(node.name)
            elif isinstance(node, ast.arg):
                candidates.append(node.arg)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                candidates.append(node.value)
            for item in candidates:
                item_l = item.lower()
                for tok in FORBIDDEN_ROBOT_TOKENS:
                    if tok in item_l:
                        violations.append(
                            f"{fname}: forbidden AST token {tok!r} in {item!r}"
                        )
    assert not violations, "Robot-specific leakage in core harness:\n" + "\n".join(violations)


def _make_verified_bundle_and_workcell(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a minimal verified WorldBundle.v1 + WorkcellDescription.v1 + calibration file."""
    bundle_dir = tmp_path / "bundle_ok"
    (bundle_dir / "runtimes" / "mujoco").mkdir(parents=True)
    xml_path = bundle_dir / "runtimes" / "mujoco" / "scene.xml"
    xml_path.write_text("<mujoco><worldbody/></mujoco>\n", encoding="utf-8")
    xml_sha = sha256_file(xml_path)

    bundle_json = {
        "schema": "world_forge.bundle.v1",
        "world_id": "test_generic_cell",
        "version": "0.1.0",
        "description": "Minimal generic bundle fixture.",
        "created_at": "2026-12-11T00:00:00Z",
        "authority_tier": "simulation",
        "claimed_proof_ceiling": "dynamics_smoke_verified",
        "runtime": {
            "backend": "mujoco",
            "entrypoint": "runtimes/mujoco/scene.xml",
            "timestep_s": 0.005,
            "frame_convention": {"length": "m", "up_axis": "+Z", "quaternion": "wxyz"},
            "assets": [
                {
                    "relpath": "runtimes/mujoco/scene.xml",
                    "sha256": xml_sha,
                    "byte_size": xml_path.stat().st_size,
                    "role": "entrypoint",
                }
            ],
        },
    }
    (bundle_dir / "bundle.json").write_text(json.dumps(bundle_json), encoding="utf-8")
    (bundle_dir / "evidence.json").write_text(
        json.dumps({"schema": "world_forge.evidence.v1", "raw_sources": [], "field_evidence": {}}),
        encoding="utf-8",
    )
    (bundle_dir / "appearance.json").write_text(
        json.dumps({"schema": "world_forge.appearance.v1", "visual_only_geoms": []}),
        encoding="utf-8",
    )
    (bundle_dir / "collision.json").write_text(
        json.dumps({"schema": "world_forge.collision.v1", "collision_geoms": []}),
        encoding="utf-8",
    )

    input_hashes = {
        "bundle.json": sha256_file(bundle_dir / "bundle.json"),
        "evidence.json": sha256_file(bundle_dir / "evidence.json"),
        "appearance.json": sha256_file(bundle_dir / "appearance.json"),
        "collision.json": sha256_file(bundle_dir / "collision.json"),
        "runtimes/mujoco/scene.xml": xml_sha,
    }
    bundle_sha = sha256_of(input_hashes)
    mjb_sha = sha256_of({"mjb": "fixture"})
    certs = [
        {
            "name": name,
            "status": "passed",
            "inputs_sha256": input_hashes,
            "summary": "ok",
            "details": {"compiled_mjb_sha256": mjb_sha} if name == "RuntimeCompiles" else {},
        }
        for name in (
            "SchemaValid",
            "SourcesBound",
            "ProvenanceHonest",
            "RuntimeCompiles",
            "DynamicsSmoke",
            "ObservabilityCaptured",
        )
    ]
    receipt = {
        "schema": "world_forge.receipt.v1",
        "world_id": "test_generic_cell",
        "version": "0.1.0",
        "authority_tier": "simulation",
        "verified_at": "2026-12-11T00:00:00Z",
        "bundle_sha256": bundle_sha,
        "compiled_mjb_sha256": mjb_sha,
        "input_hashes": input_hashes,
        "claimed_proof_ceiling": "dynamics_smoke_verified",
        "verified_proof_ceiling": "dynamics_smoke_verified",
        "overall_status": "verified",
        "certificates": certs,
    }
    (bundle_dir / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    cal_file = tmp_path / "sensor_cal.json"
    cal_file.write_text(json.dumps({"gain": 1.0}), encoding="utf-8")
    cal_sha = sha256_file(cal_file)

    wc_body = {
        "schema": "world_forge.workcell_description.v1",
        "version": "0.1.0",
        "workcell_id": "generic_test_workcell",
        "world_id": "test_generic_cell",
        "authority_tier": "simulation",
        "claimed_proof_ceiling": "dynamics_smoke_verified",
        "description": "Generic workcell fixture",
        "world_bundle_ref": {
            "bundle_dir": str(bundle_dir),
            "world_id": "test_generic_cell",
            "bundle_sha256": bundle_sha,
            "compiled_mjb_sha256": mjb_sha,
        },
        "calibrations": [
            {
                "calibration_id": "sensor_cal",
                "kind": "sensor_intrinsics",
                "source_path": str(cal_file),
                "sha256": cal_sha,
                "calibrated_utc": "2026-12-11T00:00:00Z",
                "required": True,
            }
        ],
    }
    wc_sha = compute_workcell_sha256(wc_body)
    wc_payload = dict(wc_body, created_at="2026-12-11T00:00:00Z", workcell_sha256=wc_sha)
    wc_path = tmp_path / "workcell_description.json"
    wc_path.write_text(json.dumps(wc_payload), encoding="utf-8")
    return bundle_dir, wc_path, cal_file


def test_workcell_loader_verifies_fresh_and_fails_closed_on_tamper_or_stale(tmp_path: Path) -> None:
    bundle_dir, wc_path, cal_file = _make_verified_bundle_and_workcell(tmp_path)

    # Fresh bundle + workcell passes cleanly.
    wc, binfo, cals = load_and_verify_workcell(wc_path, strict_calibrated=True)
    assert wc["workcell_id"] == "generic_test_workcell"
    assert binfo["is_stale"] is False
    assert len(cals) == 1 and cals[0].fresh is True

    # 1. Calibration file drift on disk fails closed!
    cal_file.write_text(json.dumps({"gain": 999.0}), encoding="utf-8")
    with pytest.raises(PrerequisiteError, match="drifted on disk"):
        load_and_verify_workcell(wc_path, strict_calibrated=True)
    cal_file.write_text(json.dumps({"gain": 1.0}), encoding="utf-8")

    # 2. Stale XML edit in WorldBundle fails closed!
    xml_path = bundle_dir / "runtimes" / "mujoco" / "scene.xml"
    orig_xml = xml_path.read_text(encoding="utf-8")
    xml_path.write_text("<mujoco><worldbody><light/></worldbody></mujoco>\n", encoding="utf-8")
    with pytest.raises(PrerequisiteError, match="Stale world bundle"):
        verify_world_bundle_dir(bundle_dir)
    with pytest.raises(PrerequisiteError, match="Stale world bundle"):
        load_and_verify_workcell(wc_path, strict_calibrated=True)
    xml_path.write_text(orig_xml, encoding="utf-8")

    # 3. Tampered workcell_sha256 fails closed!
    tampered = json.loads(wc_path.read_text(encoding="utf-8"))
    tampered["description"] = "mutated after hash"
    wc_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(PrerequisiteError, match="workcell_sha256 integrity failure"):
        load_and_verify_workcell(wc_path, strict_calibrated=True)


def test_physical_authorization_strictly_rejects_simulation_certificates_and_expiry() -> None:
    wc_sha = sha256_of({"workcell": "demo"})
    now = datetime.now(UTC)

    # Simulation receipt / bundle certificate MUST raise AuthorityViolationError!
    for sim_cert in (
        {
            "schema": "world_forge.receipt.v1",
            "authority_tier": "simulation",
            "overall_status": "verified",
            "certificates": [{"name": "DynamicsSmoke", "status": "passed"}],
        },
        {
            "schema": "world_forge.bundle.v1",
            "authority_tier": "simulation",
            "claimed_proof_ceiling": "dynamics_smoke_verified",
        },
        {
            "schema": "action_harness.physical_authorization.v1",
            "source_kind": "simulation_certificate",
            "authorization_id": "fake",
            "operator_id": "op",
            "operator_ready": True,
            "reviewed_gateway_schema": "sim2claw.reviewed_gateway.v2",
            "allowed_workcell_sha256": wc_sha,
            "issued_utc": (now - timedelta(minutes=1)).isoformat(),
            "expires_utc": (now + timedelta(minutes=10)).isoformat(),
            "max_trials": 1,
        },
        {
            "schema": "action_harness.physical_authorization.v1",
            "authority_tier": "mock_hardware",
            "authorization_id": "fake-mock",
            "operator_id": "op",
            "operator_ready": True,
            "reviewed_gateway_schema": "reviewed.physical_gateway.v2",
            "allowed_workcell_sha256": wc_sha,
            "issued_utc": (now - timedelta(minutes=1)).isoformat(),
            "expires_utc": (now + timedelta(minutes=10)).isoformat(),
            "max_trials": 1,
        },
        {
            "schema": "action_harness.physical_authorization.v1",
            "proof_class": "replay_real_recording",
            "authorization_id": "fake-replay",
            "operator_id": "op",
            "operator_ready": True,
            "reviewed_gateway_schema": "reviewed.physical_gateway.v2",
            "allowed_workcell_sha256": wc_sha,
            "issued_utc": (now - timedelta(minutes=1)).isoformat(),
            "expires_utc": (now + timedelta(minutes=10)).isoformat(),
            "max_trials": 1,
        },
        {
            "schema": "action_harness.physical_authorization.v1",
            "proof_class": "physical_read_only",
            "authorization_id": "fake-ro",
            "operator_id": "op",
            "operator_ready": True,
            "reviewed_gateway_schema": "reviewed.physical_gateway.v2",
            "allowed_workcell_sha256": wc_sha,
            "issued_utc": (now - timedelta(minutes=1)).isoformat(),
            "expires_utc": (now + timedelta(minutes=10)).isoformat(),
            "max_trials": 1,
        },
    ):
        with pytest.raises(AuthorityViolationError):
            ensure_physical_authorization(sim_cert, workcell_sha256=wc_sha)

    # Missing authorization fails closed with PrerequisiteError.
    with pytest.raises(PrerequisiteError):
        ensure_physical_authorization(None, workcell_sha256=wc_sha)

    # Valid authorization passes, but wrong workcell hash raises AuthorityViolationError.
    good_auth = PhysicalExecutionAuthorization(
        authorization_id="auth-001",
        operator_id="kelly",
        operator_ready=True,
        reviewed_gateway_schema="reviewed.physical_gateway.v2",
        allowed_workcell_sha256=wc_sha,
        issued_utc=(now - timedelta(minutes=1)).isoformat(),
        expires_utc=(now + timedelta(minutes=15)).isoformat(),
        max_trials=5,
    )
    assert ensure_physical_authorization(
        good_auth,
        workcell_sha256=wc_sha,
        expected_gateway_schema="reviewed.physical_gateway.v2",
    ) == good_auth

    with pytest.raises(AuthorityViolationError, match="workcell hash"):
        ensure_physical_authorization(
            good_auth,
            workcell_sha256=sha256_of({"workcell": "different"}),
        )

    # Expired authorization fails closed.
    expired = PhysicalExecutionAuthorization(
        authorization_id="auth-expired",
        operator_id="kelly",
        operator_ready=True,
        reviewed_gateway_schema="reviewed.physical_gateway.v2",
        allowed_workcell_sha256=wc_sha,
        issued_utc=(now - timedelta(hours=2)).isoformat(),
        expires_utc=(now - timedelta(hours=1)).isoformat(),
        max_trials=1,
    )
    with pytest.raises(PrerequisiteError, match="expired"):
        ensure_physical_authorization(expired, workcell_sha256=wc_sha)

    # operator_ready=False fails closed.
    not_ready = PhysicalExecutionAuthorization(
        authorization_id="auth-unready",
        operator_id="kelly",
        operator_ready=False,
        reviewed_gateway_schema="reviewed.physical_gateway.v2",
        allowed_workcell_sha256=wc_sha,
        issued_utc=(now - timedelta(minutes=1)).isoformat(),
        expires_utc=(now + timedelta(minutes=15)).isoformat(),
        max_trials=1,
    )
    with pytest.raises(PrerequisiteError, match="operator_ready"):
        ensure_physical_authorization(not_ready, workcell_sha256=wc_sha)


def test_provenance_honesty_and_shared_success_semantics() -> None:
    diffs = BackendDifferences("s", "t", "a", "u")
    with pytest.raises(AuthorityViolationError):
        RunProvenance(
            world_id="w",
            world_bundle_sha256=None,
            compiled_mjb_sha256=None,
            world_bundle_stale=None,
            workcell_id="wc",
            workcell_sha256=None,
            action_harness_version=ACTION_HARNESS_VERSION,
            task_id="t1",
            task_config_sha256=sha256_of({"t": 1}),
            action_plan_sha256=None,
            adapter_id="ad",
            adapter_version="1.0",
            robot_id="r",
            morphology_family="generic",
            controller_id="c",
            controller_config_sha256=sha256_of({"c": 1}),
            controller_settings={},
            actuator_model_requested=False,
            actuator_model_active=False,
            actuator_model_id=None,
            actuator_model_path=None,
            actuator_model_sha256=None,
            calibrations=(),
            proof_class=ProofClass.SIMULATION_CALIBRATED,
            authority_tier=AuthorityTier.SIMULATION,
            physical_authorized=False,
            physical_validated=True,  # ILLEGAL for simulation!
            gateway_schema_version=None,
            backend_differences=diffs,
        )

    assert evaluate_pick_place_success(
        grasp_succeeded=True,
        lift_succeeded=True,
        slip_detected=False,
        placement_error_m=0.008,
        place_tolerance_m=0.015,
        disallowed_contacts=0,
        emergency_stops=0,
        human_intervention=False,
    )[0] is True

    assert evaluate_pick_place_success(
        grasp_succeeded=True,
        lift_succeeded=True,
        slip_detected=False,
        placement_error_m=0.020,
        place_tolerance_m=0.015,
        disallowed_contacts=0,
        emergency_stops=0,
        human_intervention=False,
    )[:2] == (False, "placement_out_of_tolerance")

    assert evaluate_pick_place_success(
        grasp_succeeded=True,
        lift_succeeded=True,
        slip_detected=True,
        placement_error_m=0.002,
        place_tolerance_m=0.015,
        disallowed_contacts=0,
        emergency_stops=0,
        human_intervention=False,
    )[:2] == (False, "object_slip")

    assert evaluate_pick_place_success(
        grasp_succeeded=True,
        lift_succeeded=True,
        slip_detected=False,
        placement_error_m=None,
        place_tolerance_m=0.015,
        disallowed_contacts=0,
        emergency_stops=0,
        human_intervention=False,
    )[:2] == (False, "placement_unmeasured")


class _StubRecoveryAdapter:
    """Minimal generic stub exercising FAILURE -> RECOVERY -> retry & feedback emission."""

    adapter_id = "generic_stub"
    adapter_version = "1.0.0"
    robot_id = "generic_robot_1"
    morphology_family = "generic_3dof"
    proof_class = ProofClass.SIMULATION_NOMINAL
    authority_tier = AuthorityTier.SIMULATION
    backend_differences = BackendDifferences("stub", "stub", "stub", "stub")

    def __init__(
        self,
        *,
        fail_attempts: int = 1,
        always_fail: bool = False,
        fail_verify: bool = False,
        raise_interrupt_in_grasp: bool = False,
    ) -> None:
        self.fail_attempts = fail_attempts
        self.always_fail = always_fail
        self.fail_verify = fail_verify
        self.raise_interrupt_in_grasp = raise_interrupt_in_grasp
        self.finalized = False
        self.recover_calls = 0
        self._grasped = False
        self._lifted = False

    def validate_prerequisites(self, *, strict_calibrated=True, physical_auth=None) -> RunProvenance:
        del strict_calibrated, physical_auth
        return RunProvenance(
            world_id="stub_world",
            world_bundle_sha256=sha256_of({"stub": True}),
            compiled_mjb_sha256=None,
            world_bundle_stale=False,
            workcell_id="stub_wc",
            workcell_sha256=sha256_of({"wc": True}),
            action_harness_version=ACTION_HARNESS_VERSION,
            task_id="pending",
            task_config_sha256=sha256_of({"p": True}),
            action_plan_sha256=None,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            robot_id=self.robot_id,
            morphology_family=self.morphology_family,
            controller_id="stub_ctrl",
            controller_config_sha256=sha256_of({"ctrl": True}),
            controller_settings={},
            actuator_model_requested=False,
            actuator_model_active=False,
            actuator_model_id=None,
            actuator_model_path=None,
            actuator_model_sha256=None,
            calibrations=(CalibrationRecord("c1", "stub", None, sha256_of({"c": 1}), None, "verified", True, True),),
            proof_class=self.proof_class,
            authority_tier=self.authority_tier,
            physical_authorized=False,
            physical_validated=False,
            gateway_schema_version=None,
            backend_differences=self.backend_differences,
        )

    def observe(self, phase_hint: str = "observe") -> ObservationContract:
        return ObservationContract(
            timestamp_s=0.0,
            clock_domain="stub_s",
            joint_names=("j0", "j1", "j2"),
            joint_positions=(0.0, 0.0, 0.0),
            joint_velocities=None,
            joint_efforts=None,
            joint_units=("m", "m", "m"),
            end_effector_pose_m=(0.0, 0.0, 0.5),
            end_effector_axis=(0.0, 0.0, -1.0),
            gripper_state={"kind": "suction", "engaged": self._grasped},
            target_estimates={},
            sensor_health={"hint": phase_hint},
            safety_state={"disallowed_contacts": 0, "torque_enabled": True, "limits_ok": True, "emergency_stop": False},
        )

    def plan(self, obs: ObservationContract, request: PickPlaceTaskRequest) -> AdapterActionPlan:
        del obs
        return AdapterActionPlan("p1", self.adapter_id, self.robot_id, request.sha256, ({"stage": "all"},), 1.0)

    def approach(self, plan, obs, attempt: int) -> PhaseOutcome:
        del plan, obs
        return PhaseOutcome(LifecyclePhase.APPROACH, True, "approached", 0.0, 0.1, 0.1)

    def grasp(self, plan, obs, attempt: int) -> PhaseOutcome:
        del plan, obs
        if self.raise_interrupt_in_grasp:
            raise KeyboardInterrupt("operator interrupt")
        if self.always_fail or attempt < self.fail_attempts:
            self._grasped = False
            return PhaseOutcome(LifecyclePhase.GRASP, False, "missed", 0.1, 0.2, 0.1, failure_code="grasp_failed")
        self._grasped = True
        return PhaseOutcome(LifecyclePhase.GRASP, True, "grasped", 0.1, 0.2, 0.1)

    def lift(self, plan, obs, attempt: int) -> PhaseOutcome:
        del plan, obs, attempt
        self._lifted = True
        return PhaseOutcome(LifecyclePhase.LIFT, True, "lifted", 0.2, 0.3, 0.1, metrics={"slip_detected": False})

    def place(self, plan, obs, attempt: int) -> PhaseOutcome:
        del plan, obs, attempt
        return PhaseOutcome(LifecyclePhase.PLACE, True, "placed", 0.3, 0.4, 0.1)

    def recover(self, plan, failure: PhaseOutcome, attempt: int) -> PhaseOutcome:
        del plan, failure, attempt
        self.recover_calls += 1
        return PhaseOutcome(LifecyclePhase.RECOVERY, True, "recovered", 0.2, 0.25, 0.05)

    def verify(self, plan, initial_obs, final_obs) -> PhaseOutcome:
        del plan, initial_obs, final_obs
        ok = self._grasped and self._lifted and not self.fail_verify
        return PhaseOutcome(
            LifecyclePhase.VERIFY,
            ok,
            "verified" if ok else ("knocked_over" if self.fail_verify else "failed"),
            0.4,
            0.41,
            0.01,
            failure_code="object_knocked_over" if self.fail_verify else None,
            metrics={"placement_error_m": 0.002 if (self._grasped and self._lifted) else None},
        )

    def safe_finalize(self) -> PhaseOutcome:
        self.finalized = True
        return PhaseOutcome(LifecyclePhase.COMPLETE, True, "safe_finalized", 0.41, 0.45, 0.04)

    def collect_metrics(self, phases, verify_outcome) -> TrialMetrics:
        rec_n = sum(1 for p in phases if p.phase == LifecyclePhase.RECOVERY)
        err = verify_outcome.metrics.get("placement_error_m")
        return TrialMetrics(
            grasp_succeeded=self._grasped,
            lift_succeeded=self._lifted,
            slip_detected=False,
            placement_error_m=err,
            placement_error_mm=None if err is None else err * 1000.0,
            target_displacement_m=0.05 if self._grasped else 0.0,
            disallowed_contacts=0,
            emergency_stops=0,
            human_intervention=False,
            tracking_primary_rmse=0.1,
            tracking_primary_units="mm",
            per_joint_rmse={"j0": 0.1},
            per_joint_max_abs={"j0": 0.2},
            visual_servo_attempts=0,
            visual_servo_skipped_reasons=(),
            uncertainty_mm=0.2,
            duration_s=0.45,
            phase_durations_s={},
            recovery_attempts=rec_n,
        )


def test_lifecycle_recovery_and_failure_feedback_emission(tmp_path: Path) -> None:
    req = PickPlaceTaskRequest(
        task_id="stub_task",
        object_id="puck_1",
        pick_pose_hint_m=(0.0, 0.0, 0.1),
        place_pose_target_m=(0.1, 0.0, 0.1),
        max_grasp_retries=2,
    )
    runner = ActionHarnessRunner()

    # 1. Fail attempt 0 -> FAILURE -> RECOVERY -> succeed on attempt 1!
    ad_rec = _StubRecoveryAdapter(fail_attempts=1)
    receipt = runner.run(ad_rec, req, out_dir=tmp_path / "rec_pass")
    assert ad_rec.finalized is True
    assert receipt.passed is True
    assert receipt.metrics.recovery_attempts == 1
    phase_names = [p.phase for p in receipt.phases]
    assert LifecyclePhase.FAILURE in phase_names
    assert LifecyclePhase.RECOVERY in phase_names
    assert phase_names[-1] == LifecyclePhase.COMPLETE
    # Round-trip receipt determinism
    raw1 = canonical_json_bytes(receipt.to_json())
    raw2 = canonical_json_bytes(ActionRunReceipt.from_json(json.loads(raw1)).to_json())
    assert raw1 == raw2

    # 2. Exhaust retries -> ABORTED + emits world_forge.failure_feedback.v1!
    ad_fail = _StubRecoveryAdapter(always_fail=True)
    fail_out = tmp_path / "rec_fail"
    fail_receipt = runner.run(ad_fail, req, out_dir=fail_out, emit_failure_feedback=True)
    assert ad_fail.finalized is True
    assert fail_receipt.passed is False
    assert fail_receipt.failure_code == "grasp_failed"
    fb_path = fail_out / "failure_feedback.json"
    assert fb_path.is_file()
    fb = json.loads(fb_path.read_text(encoding="utf-8"))
    assert fb["schema"] == FAILURE_FEEDBACK_SCHEMA
    assert fb["authority_tier"] == "simulation"
    assert fb["world_id"] == "stub_world"
    assert fb["failure_class"] == "tracking_or_actuation"
    # Final failed attempt must NOT invoke a redundant recover() (2 retries -> exactly 2 recoveries).
    assert ad_fail.recover_calls == 2

    # 3. verify_outcome.ok == False MUST fail trial even when scalar placement error is small.
    ad_knocked = _StubRecoveryAdapter(fail_attempts=0, fail_verify=True)
    knocked_rec = runner.run(ad_knocked, req)
    assert ad_knocked.finalized is True
    assert knocked_rec.passed is False
    assert knocked_rec.failure_code == "object_knocked_over"

    # 4. KeyboardInterrupt must propagate (never swallowed) while still calling safe_finalize().
    ad_irq = _StubRecoveryAdapter(raise_interrupt_in_grasp=True)
    with pytest.raises(KeyboardInterrupt):
        runner.run(ad_irq, req)
    assert ad_irq.finalized is True
