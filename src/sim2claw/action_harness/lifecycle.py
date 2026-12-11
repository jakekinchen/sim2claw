"""Robot-independent execution lifecycle runner for the action harness.

Enforces fail-closed prerequisite and authority verification before any motion,
runs the standardized OBSERVE -> PLAN -> APPROACH -> GRASP -> LIFT -> PLACE ->
VERIFY lifecycle with structured FAILURE / RECOVERY retries, guarantees
``safe_finalize()`` in ``finally``, applies uniform pick-and-place success
semantics, and writes deterministic receipts (plus optional upstream
``world_forge.failure_feedback.v1`` records).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Mapping
import uuid

from .contracts import (
    ALLOWED_FAILURE_FEEDBACK_CLASSES,
    FAILURE_FEEDBACK_SCHEMA,
    ActionRunReceipt,
    AuthorityTier,
    AuthorityViolationError,
    LifecyclePhase,
    ObservationContract,
    PhaseOutcome,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    PrerequisiteError,
    ProofClass,
    RobotActionAdapter,
    TrialMetrics,
    ensure_physical_authorization,
    evaluate_pick_place_success,
    utc_now_iso,
)


def _map_failure_code_to_feedback_class(failure_code: str | None) -> str:
    mapping = {
        "disallowed_contact": "disallowed_contact",
        "emergency_stop": "tracking_or_actuation",
        "grasp_failed": "tracking_or_actuation",
        "lift_failed": "tracking_or_actuation",
        "object_slip": "tracking_or_actuation",
        "approach_failed": "kinematic_reachability",
        "place_failed": "goal_not_satisfied",
        "placement_out_of_tolerance": "goal_not_satisfied",
        "placement_unmeasured": "missing_observable",
        "human_intervention": "certification_withheld",
    }
    candidate = mapping.get(str(failure_code or ""), "goal_not_satisfied")
    return candidate if candidate in ALLOWED_FAILURE_FEEDBACK_CLASSES else "goal_not_satisfied"


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


class ActionHarnessRunner:
    """Executes any RobotActionAdapter through the uniform pick-and-place lifecycle."""

    def run(
        self,
        adapter: RobotActionAdapter,
        request: PickPlaceTaskRequest,
        *,
        out_dir: Path | None = None,
        strict_calibrated: bool = True,
        physical_auth: PhysicalExecutionAuthorization | Mapping[str, Any] | None = None,
        emit_failure_feedback: bool = False,
        run_id: str | None = None,
    ) -> ActionRunReceipt:
        """Run one end-to-end trial with fail-closed gates and guaranteed safe finalization."""
        # Step 0: Reject authority/certificate mismatches upfront before touching adapter state.
        if adapter.authority_tier != AuthorityTier.PHYSICAL:
            if adapter.proof_class == ProofClass.PHYSICAL_ROBOT_BENCH:
                raise AuthorityViolationError(
                    f"Adapter {adapter.adapter_id!r} declares authority_tier={adapter.authority_tier.value!r} "
                    "but claims proof_class='physical_robot_bench'."
                )
        else:
            # Physical adapters require valid operator authorization; simulation certificates are rejected here.
            validated_auth = ensure_physical_authorization(physical_auth)
            physical_auth = validated_auth

        # Step 1: Fail-closed prerequisite validation before any observation or motion.
        provenance = adapter.validate_prerequisites(
            strict_calibrated=strict_calibrated,
            physical_auth=physical_auth if isinstance(physical_auth, PhysicalExecutionAuthorization) else None,
        )

        # Verify provenance honesty against adapter declarations.
        if provenance.authority_tier != adapter.authority_tier:
            raise AuthorityViolationError(
                f"Provenance authority_tier={provenance.authority_tier.value!r} "
                f"!= adapter authority_tier={adapter.authority_tier.value!r}"
            )
        if provenance.proof_class != adapter.proof_class:
            raise AuthorityViolationError(
                f"Provenance proof_class={provenance.proof_class.value!r} "
                f"!= adapter proof_class={adapter.proof_class.value!r}"
            )
        if adapter.authority_tier != AuthorityTier.PHYSICAL and (
            provenance.physical_authorized or provenance.physical_validated
        ):
            raise AuthorityViolationError(
                f"Non-physical adapter {adapter.adapter_id!r} cannot claim physical authorization or validation."
            )
        if adapter.authority_tier == AuthorityTier.PHYSICAL and not provenance.physical_authorized:
            raise AuthorityViolationError(
                f"Physical adapter {adapter.adapter_id!r} must record physical_authorized=True after authorization."
            )

        effective_run_id = run_id or f"{adapter.adapter_id}-{request.task_id}-{uuid.uuid4().hex[:8]}"
        phases: list[PhaseOutcome] = []
        initial_obs: ObservationContract | None = None
        final_obs: ObservationContract | None = None
        verify_outcome: PhaseOutcome | None = None
        runtime_error: str | None = None
        finalize_outcome: PhaseOutcome | None = None

        t_run_start = time.monotonic()

        try:
            # OBSERVE
            t0 = time.monotonic()
            initial_obs = adapter.observe(phase_hint="observe")
            t1 = time.monotonic()
            phases.append(
                PhaseOutcome(
                    phase=LifecyclePhase.OBSERVE,
                    ok=True,
                    status="observed",
                    started_s=t0 - t_run_start,
                    ended_s=t1 - t_run_start,
                    duration_s=max(0.0, t1 - t0),
                    message="Captured initial workcell observation.",
                    metrics={"clock_domain": initial_obs.clock_domain},
                )
            )

            # PLAN
            t0 = time.monotonic()
            plan = adapter.plan(initial_obs, request)
            t1 = time.monotonic()
            provenance = provenance.with_task_and_plan(
                task_id=request.task_id,
                task_config_sha256=request.sha256,
                action_plan_sha256=plan.sha256,
            )
            phases.append(
                PhaseOutcome(
                    phase=LifecyclePhase.PLAN,
                    ok=True,
                    status="planned",
                    started_s=t0 - t_run_start,
                    ended_s=t1 - t_run_start,
                    duration_s=max(0.0, t1 - t0),
                    message=f"Compiled plan {plan.plan_id!r} ({len(plan.phases)} stage(s)).",
                    metrics={
                        "plan_id": plan.plan_id,
                        "plan_sha256": plan.sha256,
                        "expected_duration_s": plan.expected_duration_s,
                    },
                )
            )

            # RETRY LOOP: APPROACH -> GRASP -> LIFT -> PLACE -> VERIFY
            cur_obs = initial_obs
            for attempt in range(request.max_grasp_retries + 1):
                if attempt > 0:
                    t0 = time.monotonic()
                    cur_obs = adapter.observe(phase_hint=f"retry_observe_{attempt}")
                    t1 = time.monotonic()
                    phases.append(
                        PhaseOutcome(
                            phase=LifecyclePhase.OBSERVE,
                            ok=True,
                            status=f"retry_observed_{attempt}",
                            started_s=t0 - t_run_start,
                            ended_s=t1 - t_run_start,
                            duration_s=max(0.0, t1 - t0),
                            message=f"Re-observed before retry attempt {attempt}.",
                        )
                    )

                # APPROACH
                approach_out = adapter.approach(plan, cur_obs, attempt)
                phases.append(approach_out)
                if not approach_out.ok:
                    fail_out = PhaseOutcome(
                        phase=LifecyclePhase.FAILURE,
                        ok=False,
                        status="approach_failed",
                        started_s=approach_out.ended_s,
                        ended_s=approach_out.ended_s,
                        duration_s=0.0,
                        message=approach_out.message or "Approach phase failed.",
                        failure_code=approach_out.failure_code or "approach_failed",
                        disallowed_contacts=approach_out.disallowed_contacts,
                        emergency_stop=approach_out.emergency_stop,
                    )
                    phases.append(fail_out)
                    if approach_out.emergency_stop or attempt >= request.max_grasp_retries:
                        break
                    rec_out = adapter.recover(plan, fail_out, attempt)
                    phases.append(rec_out)
                    if not rec_out.ok or rec_out.emergency_stop:
                        break
                    continue

                # GRASP
                grasp_out = adapter.grasp(plan, cur_obs, attempt)
                phases.append(grasp_out)
                if not grasp_out.ok:
                    fail_out = PhaseOutcome(
                        phase=LifecyclePhase.FAILURE,
                        ok=False,
                        status="grasp_failed",
                        started_s=grasp_out.ended_s,
                        ended_s=grasp_out.ended_s,
                        duration_s=0.0,
                        message=grasp_out.message or "Grasp attempt missed or failed to latch.",
                        failure_code=grasp_out.failure_code or "grasp_failed",
                        disallowed_contacts=grasp_out.disallowed_contacts,
                        emergency_stop=grasp_out.emergency_stop,
                    )
                    phases.append(fail_out)
                    if grasp_out.emergency_stop or attempt >= request.max_grasp_retries:
                        break
                    rec_out = adapter.recover(plan, fail_out, attempt)
                    phases.append(rec_out)
                    if not rec_out.ok or rec_out.emergency_stop:
                        break
                    continue

                # LIFT
                lift_out = adapter.lift(plan, cur_obs, attempt)
                phases.append(lift_out)
                slipped = bool(lift_out.metrics.get("slip_detected", False))
                if not lift_out.ok or slipped:
                    fcode = lift_out.failure_code or ("object_slip" if slipped else "lift_failed")
                    fail_out = PhaseOutcome(
                        phase=LifecyclePhase.FAILURE,
                        ok=False,
                        status=fcode,
                        started_s=lift_out.ended_s,
                        ended_s=lift_out.ended_s,
                        duration_s=0.0,
                        message=lift_out.message or f"Lift failed ({fcode}).",
                        failure_code=fcode,
                        metrics={"slip_detected": slipped},
                        disallowed_contacts=lift_out.disallowed_contacts,
                        emergency_stop=lift_out.emergency_stop,
                    )
                    phases.append(fail_out)
                    if lift_out.emergency_stop or attempt >= request.max_grasp_retries:
                        break
                    rec_out = adapter.recover(plan, fail_out, attempt)
                    phases.append(rec_out)
                    if not rec_out.ok or rec_out.emergency_stop:
                        break
                    continue

                # PLACE
                place_out = adapter.place(plan, cur_obs, attempt)
                phases.append(place_out)
                if not place_out.ok:
                    fail_out = PhaseOutcome(
                        phase=LifecyclePhase.FAILURE,
                        ok=False,
                        status="place_failed",
                        started_s=place_out.ended_s,
                        ended_s=place_out.ended_s,
                        duration_s=0.0,
                        message=place_out.message or "Place phase failed.",
                        failure_code=place_out.failure_code or "place_failed",
                        disallowed_contacts=place_out.disallowed_contacts,
                        emergency_stop=place_out.emergency_stop,
                    )
                    phases.append(fail_out)
                    if not place_out.emergency_stop:
                        rec_out = adapter.recover(plan, fail_out, attempt)
                        phases.append(rec_out)
                    break

                # VERIFY after successful PLACE
                final_obs = adapter.observe(phase_hint="verify")
                verify_outcome = adapter.verify(plan, initial_obs, final_obs)
                phases.append(verify_outcome)
                break

            if verify_outcome is None:
                final_obs = adapter.observe(phase_hint="post_failure")
                verify_outcome = adapter.verify(plan, initial_obs, final_obs)
                phases.append(verify_outcome)
        except Exception as exc:
            runtime_error = f"{type(exc).__name__}: {exc}"
            t_err = time.monotonic() - t_run_start
            phases.append(
                PhaseOutcome(
                    phase=LifecyclePhase.FAILURE,
                    ok=False,
                    status="runtime_exception",
                    started_s=t_err,
                    ended_s=t_err,
                    duration_s=0.0,
                    message=runtime_error,
                    failure_code="runtime_exception",
                    emergency_stop=True,
                )
            )
            if verify_outcome is None:
                verify_outcome = PhaseOutcome(
                    phase=LifecyclePhase.VERIFY,
                    ok=False,
                    status="aborted_before_verify",
                    started_s=t_err,
                    ended_s=t_err,
                    duration_s=0.0,
                    message=runtime_error,
                    failure_code="runtime_exception",
                )
                phases.append(verify_outcome)
            if isinstance(exc, (PrerequisiteError, AuthorityViolationError)):
                # Safe finalize still runs in finally, then re-raise contract/authority violation.
                raise
        finally:
            finalize_outcome = adapter.safe_finalize()
            phases.append(finalize_outcome)

        assert verify_outcome is not None
        metrics: TrialMetrics = adapter.collect_metrics(phases, verify_outcome)

        if runtime_error is not None:
            passed = False
            failure_code: str | None = "runtime_exception"
            failure_reason = runtime_error
        elif finalize_outcome is not None and not finalize_outcome.ok:
            passed = False
            failure_code = finalize_outcome.failure_code or "safe_finalize_failed"
            failure_reason = finalize_outcome.message or "Safe finalization failed."
        else:
            passed, failure_code, failure_reason = evaluate_pick_place_success(
                grasp_succeeded=metrics.grasp_succeeded,
                lift_succeeded=metrics.lift_succeeded,
                slip_detected=metrics.slip_detected,
                placement_error_m=metrics.placement_error_m,
                place_tolerance_m=request.place_tolerance_m,
                disallowed_contacts=metrics.disallowed_contacts,
                emergency_stops=metrics.emergency_stops,
                human_intervention=metrics.human_intervention,
            )
            if passed and not verify_outcome.ok:
                passed = False
                failure_code = verify_outcome.failure_code or "verification_failed"
                failure_reason = verify_outcome.message or "Adapter verification check failed."

        t_end = time.monotonic() - t_run_start
        phases.append(
            PhaseOutcome(
                phase=LifecyclePhase.COMPLETE if passed else LifecyclePhase.ABORTED,
                ok=passed,
                status="complete" if passed else "aborted",
                started_s=t_end,
                ended_s=t_end,
                duration_s=0.0,
                message=failure_reason,
                failure_code=failure_code,
            )
        )

        artifacts: dict[str, str | None] = {}
        receipt = ActionRunReceipt(
            run_id=effective_run_id,
            completed_utc=utc_now_iso(),
            passed=passed,
            failure_code=failure_code,
            failure_reason=failure_reason,
            provenance=provenance,
            metrics=metrics,
            phases=tuple(phases),
            initial_observation=initial_obs,
            final_observation=final_obs,
            artifacts=artifacts,
        )

        if out_dir is not None:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            receipt_path = out_path / "receipt.json"
            artifacts["receipt"] = str(receipt_path)

            if not passed and emit_failure_feedback:
                fb_path = out_path / "failure_feedback.json"
                feedback_payload = {
                    "schema": FAILURE_FEEDBACK_SCHEMA,
                    "feedback_id": f"fb-{effective_run_id}",
                    "world_id": provenance.world_id or "unbound_world",
                    "bundle_sha256": provenance.world_bundle_sha256,
                    "source_system": "sim2claw.action_harness",
                    "failure_class": _map_failure_code_to_feedback_class(failure_code),
                    "summary": f"{failure_code}: {failure_reason}",
                    "created_at": utc_now_iso(),
                    "proof_class": provenance.proof_class.value,
                    "authority_tier": "simulation",
                    "capability_id": request.task_id,
                    "metrics": {
                        "failure_code": failure_code,
                        "placement_error_mm": metrics.placement_error_mm,
                        "tracking_primary_rmse": metrics.tracking_primary_rmse,
                        "disallowed_contacts": metrics.disallowed_contacts,
                        "recovery_attempts": metrics.recovery_attempts,
                    },
                    "suspected_model_gaps": [
                        g
                        for g in (
                            failure_code,
                            *(
                                f"visual_servo_skipped:{r}"
                                for r in metrics.visual_servo_skipped_reasons
                            ),
                        )
                        if g
                    ],
                    "evidence_paths": [str(receipt_path)],
                }
                _write_json(fb_path, feedback_payload)
                artifacts["failure_feedback"] = str(fb_path)

            receipt = ActionRunReceipt(
                run_id=receipt.run_id,
                completed_utc=receipt.completed_utc,
                passed=receipt.passed,
                failure_code=receipt.failure_code,
                failure_reason=receipt.failure_reason,
                provenance=receipt.provenance,
                metrics=receipt.metrics,
                phases=receipt.phases,
                initial_observation=receipt.initial_observation,
                final_observation=receipt.final_observation,
                artifacts=artifacts,
            )
            _write_json(receipt_path, receipt.to_json())

        return receipt
