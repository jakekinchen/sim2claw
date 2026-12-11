"""Robot-independent adapter conformance suite.

Verifies that any RobotActionAdapter satisfies:
1. Fail-closed prerequisite refusal on missing/stale input.
2. Full nominal lifecycle completion (observe -> plan -> approach -> grasp ->
   lift -> place -> verify -> safe_finalize -> complete).
3. Failure + recovery lifecycle path when ``recovery_adapter_factory`` is given.
4. Complete provenance hashes, explicit backend_differences, and honest proof
   class (never claiming physical_validated on simulation or mock hardware, and
   rejecting simulation certificates on physical adapters).
5. Deterministic JSON round-trip of ActionRunReceipt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .contracts import (
    ActionRunReceipt,
    AuthorityTier,
    AuthorityViolationError,
    LifecyclePhase,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    PrerequisiteError,
    RobotActionAdapter,
    canonical_json_bytes,
    is_valid_sha256,
)
from .lifecycle import ActionHarnessRunner


def run_adapter_conformance(
    adapter_factory: Callable[[], RobotActionAdapter],
    stale_adapter_factory: Callable[[], RobotActionAdapter],
    task_request: PickPlaceTaskRequest,
    *,
    recovery_adapter_factory: Callable[[], RobotActionAdapter] | None = None,
    physical_auth: PhysicalExecutionAuthorization | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the standardized conformance suite against one robot adapter."""
    runner = ActionHarnessRunner()
    checks: dict[str, dict[str, Any]] = {}

    # 1. Fail-closed prerequisite refusal on stale/missing calibration or bundle.
    stale_refused = False
    stale_error: str | None = None
    try:
        runner.run(
            stale_adapter_factory(),
            task_request,
            strict_calibrated=True,
            physical_auth=physical_auth,
        )
    except PrerequisiteError as exc:
        stale_refused = True
        stale_error = str(exc)
    checks["fail_closed_prerequisites"] = {
        "passed": stale_refused,
        "error_message": stale_error,
    }

    # 2. Full nominal lifecycle completion.
    nominal_adapter = adapter_factory()
    nominal_out = None if out_dir is None else Path(out_dir) / "nominal"
    nominal_receipt = runner.run(
        nominal_adapter,
        task_request,
        out_dir=nominal_out,
        strict_calibrated=True,
        physical_auth=physical_auth,
    )
    phase_seq = [p.phase for p in nominal_receipt.phases]
    required_order = [
        LifecyclePhase.OBSERVE,
        LifecyclePhase.PLAN,
        LifecyclePhase.APPROACH,
        LifecyclePhase.GRASP,
        LifecyclePhase.LIFT,
        LifecyclePhase.PLACE,
        LifecyclePhase.VERIFY,
        LifecyclePhase.COMPLETE,
    ]
    cursor = 0
    for phase in phase_seq:
        if cursor < len(required_order) and phase == required_order[cursor]:
            cursor += 1
    order_ok = cursor == len(required_order)
    finalize_seen = any(
        "finaliz" in p.status.lower() or "park" in p.status.lower() or "disarm" in p.status.lower() or "safe" in p.status.lower()
        for p in nominal_receipt.phases
    )
    checks["nominal_lifecycle"] = {
        "passed": bool(nominal_receipt.passed and order_ok and finalize_seen),
        "receipt_passed": nominal_receipt.passed,
        "phase_order_ok": order_ok,
        "safe_finalize_seen": finalize_seen,
        "phases": [p.value for p in phase_seq],
        "failure_code": nominal_receipt.failure_code,
    }

    # 3. Failure + recovery lifecycle path (optional).
    recovery_receipt: ActionRunReceipt | None = None
    if recovery_adapter_factory is not None:
        rec_out = None if out_dir is None else Path(out_dir) / "recovery"
        recovery_receipt = runner.run(
            recovery_adapter_factory(),
            task_request,
            out_dir=rec_out,
            strict_calibrated=True,
            physical_auth=physical_auth,
            emit_failure_feedback=True,
        )
        rec_phases = [p.phase for p in recovery_receipt.phases]
        has_failure = LifecyclePhase.FAILURE in rec_phases
        has_recovery = LifecyclePhase.RECOVERY in rec_phases
        terminal_ok = rec_phases[-1] in (LifecyclePhase.COMPLETE, LifecyclePhase.ABORTED)
        checks["failure_and_recovery"] = {
            "passed": bool(has_failure and has_recovery and terminal_ok),
            "has_failure_phase": has_failure,
            "has_recovery_phase": has_recovery,
            "recovered_to_pass": recovery_receipt.passed,
            "recovery_attempts": recovery_receipt.metrics.recovery_attempts,
            "phases": [p.value for p in rec_phases],
        }
    else:
        checks["failure_and_recovery"] = {
            "passed": True,
            "skipped": True,
        }

    # 4. Complete provenance hashes, explicit backend_differences, and honest proof class.
    prov = nominal_receipt.provenance
    hashes_ok = all(
        is_valid_sha256(h)
        for h in (
            prov.task_config_sha256,
            prov.action_plan_sha256,
            prov.controller_config_sha256,
        )
    )
    diff = prov.backend_differences
    diffs_ok = all(
        bool(str(getattr(diff, attr)).strip())
        for attr in ("sensing", "timing", "actuation", "uncertainty")
    )
    if prov.authority_tier in (AuthorityTier.SIMULATION, AuthorityTier.MOCK_HARDWARE):
        honest_proof = (not prov.physical_validated) and (not prov.physical_authorized)
        sim_cert_rejected = True
    else:
        honest_proof = bool(prov.physical_authorized)
        # Also verify physical adapter strictly rejects a simulation certificate.
        sim_cert_rejected = False
        try:
            runner.run(
                adapter_factory(),
                task_request,
                strict_calibrated=True,
                physical_auth={
                    "schema": "world_forge.receipt.v1",
                    "authority_tier": "simulation",
                    "overall_status": "verified",
                    "certificates": [{"name": "DynamicsSmoke", "status": "passed"}],
                },
            )
        except AuthorityViolationError:
            sim_cert_rejected = True
    checks["provenance_and_honesty"] = {
        "passed": bool(hashes_ok and diffs_ok and honest_proof and sim_cert_rejected),
        "hashes_ok": hashes_ok,
        "backend_differences_ok": diffs_ok,
        "honest_proof_class": honest_proof,
        "sim_certificate_rejected": sim_cert_rejected,
        "proof_class": prov.proof_class.value,
        "authority_tier": prov.authority_tier.value,
        "physical_validated": prov.physical_validated,
    }

    # 5. Deterministic JSON round-trip of ActionRunReceipt.
    raw_bytes_1 = canonical_json_bytes(nominal_receipt.to_json())
    parsed = ActionRunReceipt.from_json(json.loads(raw_bytes_1.decode("utf-8")))
    raw_bytes_2 = canonical_json_bytes(parsed.to_json())
    roundtrip_ok = raw_bytes_1 == raw_bytes_2
    checks["deterministic_receipt_roundtrip"] = {
        "passed": roundtrip_ok,
        "receipt_sha256": nominal_receipt.sha256,
    }

    all_passed = all(bool(item["passed"]) for item in checks.values())
    return {
        "passed": all_passed,
        "adapter_id": prov.adapter_id,
        "robot_id": prov.robot_id,
        "morphology_family": prov.morphology_family,
        "proof_class": prov.proof_class.value,
        "authority_tier": prov.authority_tier.value,
        "checks": checks,
        "nominal_receipt": nominal_receipt.to_json(),
        "recovery_receipt": None if recovery_receipt is None else recovery_receipt.to_json(),
    }
