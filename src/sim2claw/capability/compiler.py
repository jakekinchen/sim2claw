"""Capability compiler: choose a backend, prove it, publish it.

:meth:`CapabilityCompiler.compile` turns a :class:`CapabilitySpec` and a
:class:`FunctionalModel` into a published, certified capability:

1. **Evaluate first.** Unless an evaluator is supplied, one is frozen
   (:func:`~sim2claw.capability.evaluator.freeze_evaluator`) before any trial
   of any backend; a supplied one must match the spec and the current
   evaluation code.
2. **Escalate.** For each rung of the ladder (default
   :func:`~sim2claw.capability.backends.default_ladder`: classical MuJoCo,
   classical MoveIt, agent program, learned policy, RL): skip it if
   unavailable; build a program (or record why it cannot express the goal);
   run the development seeds; if the development success rate reaches the
   manifest's ``min_success_lower_bound`` (or the manifest has no development
   seeds), certify on the held-out seeds; if
   the certificate passes, publish to the registry and stop. Otherwise the
   reason is recorded and the next rung is tried. A certification the ledger
   refuses (a repeat of the same evaluator and program) stops the ladder
   instead of escalating: trying other backends against held-out seeds after
   a refusal would be shopping for a pass.
3. **Report.** Every rung's availability, build result, development results
   and certificate summary, plus the publication, go into a
   :class:`CompileReport`, also written as JSON under ``reports_root``.

:func:`make_executor` returns the :class:`ProgramExecutor` the gateway
injects: it runs a published program once in a fresh capability lab.

Proof class: simulation. Nothing here reaches hardware.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..paths import REPO_ROOT
from .backends import Backend, backend_for_program, default_ladder
from .evaluator import (
    DEFAULT_PERTURBATIONS,
    DEFAULT_WORKERS,
    CertificationRefused,
    certify,
    check_code_identity,
    freeze_evaluator,
    goal_satisfied,
    run_trials,
)
from .identity import write_json_atomic
from .lab import CAPABILITY_LAB_ID, CapabilityLab
from .planning import ArmKinematics
from .registry import CapabilityRegistry, RegistryError
from .sim_device import SimArmDevice
from .spec import (
    PROOF_CLASS_SIMULATION,
    CapabilityProgram,
    CapabilitySpec,
    Certificate,
    EvaluatorManifest,
    FunctionalModel,
    Publication,
    TrialResult,
)

DEFAULT_REPORTS_ROOT = REPO_ROOT / "runs" / "capability-compile"
LEDGER_NAME = "certification-ledger.jsonl"
REPORT_SCHEMA = "sim2claw.capability_compile_report.v1"


def _trial_json(trial: TrialResult) -> dict[str, Any]:
    return {
        "seed": trial.seed,
        "success": trial.success,
        "duration_s": round(trial.duration_s, 4),
        "disallowed_contacts": trial.disallowed_contacts,
        "failure_reason": trial.failure_reason,
        "after": dict(trial.measurements.get("after", {})),
        "actuations": trial.measurements.get("actuations"),
    }


def certificate_summary(certificate: Certificate) -> dict[str, Any]:
    return {
        "certificate_sha256": certificate.sha256,
        "backend_id": certificate.backend_id,
        "successes": certificate.successes,
        "trials": len(certificate.trials),
        "success_lower_bound": round(certificate.success_lower_bound, 6),
        "min_success_lower_bound": certificate.min_success_lower_bound,
        "passed": certificate.passed,
        "seeds": [t.seed for t in certificate.trials],
        "failures": [
            {"seed": t.seed, "reason": t.failure_reason} for t in certificate.trials if not t.success
        ],
        "proof_class": certificate.proof_class,
        "issued_at": certificate.issued_at,
    }


@dataclass(frozen=True)
class CompileReport:
    """What one :meth:`CapabilityCompiler.compile` call did.

    ``status`` is ``published``, ``failed`` (no rung certified) or
    ``refused`` (the ledger refused a repeat certification). ``attempts`` has
    one JSON-ready record per rung, in ladder order, each with an
    ``outcome`` sentence.
    """

    capability_id: str
    spec_sha256: str
    functional_model_id: str
    functional_model_sha256: str
    evaluator: EvaluatorManifest
    attempts: tuple[Mapping[str, Any], ...]
    status: str
    publication: Publication | None
    certificate: Certificate | None
    program: CapabilityProgram | None
    wall_time_s: float
    report_path: str | None = None
    proof_class: str = PROOF_CLASS_SIMULATION

    @property
    def published(self) -> bool:
        return self.status == "published" and self.publication is not None

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": REPORT_SCHEMA,
            "capability_id": self.capability_id,
            "spec_sha256": self.spec_sha256,
            "functional_model_id": self.functional_model_id,
            "functional_model_sha256": self.functional_model_sha256,
            "evaluator_sha256": self.evaluator.sha256,
            "evaluator": self.evaluator.to_json(),
            "attempts": [dict(attempt) for attempt in self.attempts],
            "status": self.status,
            "publication": None if self.publication is None else self.publication.to_json(),
            "certificate": None if self.certificate is None else certificate_summary(self.certificate),
            "program_sha256": None if self.program is None else self.program.sha256,
            "wall_time_s": round(self.wall_time_s, 3),
            "report_path": self.report_path,
            "proof_class": self.proof_class,
        }


class CapabilityCompiler:
    """Climb the backend ladder for a spec and publish the first certified rung."""

    def __init__(
        self,
        registry: CapabilityRegistry,
        *,
        backends: Sequence[Backend] | None = None,
        workers: int = DEFAULT_WORKERS,
        reports_root: Path = DEFAULT_REPORTS_ROOT,
        ledger_path: Path | None = None,
    ) -> None:
        self.registry = registry
        self.backends = list(default_ladder() if backends is None else backends)
        if not self.backends:
            raise ValueError("the ladder needs at least one backend")
        self.workers = int(workers)
        self.reports_root = Path(reports_root)
        self.ledger_path = Path(ledger_path) if ledger_path is not None else Path(registry.root) / LEDGER_NAME

    def compile(
        self,
        spec: CapabilitySpec,
        model: FunctionalModel,
        *,
        evaluator: EvaluatorManifest | None = None,
    ) -> CompileReport:
        """Compile ``spec`` against ``model`` (see the module doc)."""

        started = time.perf_counter()
        if spec.workcell_id not in ("", CAPABILITY_LAB_ID):
            raise ValueError(f"spec targets workcell {spec.workcell_id!r}; trials run in {CAPABILITY_LAB_ID}")
        if model.workcell_id != CAPABILITY_LAB_ID:
            raise ValueError(f"functional model is for {model.workcell_id!r}, not {CAPABILITY_LAB_ID}")
        if evaluator is None:
            evaluator = freeze_evaluator(spec)
        else:
            if evaluator.capability_id != spec.capability_id or evaluator.spec_sha256 != spec.sha256:
                raise ValueError("the evaluator was not frozen for this spec")
            check_code_identity(evaluator)

        attempts: list[dict[str, Any]] = []
        status = "failed"
        publication: Publication | None = None
        certificate: Certificate | None = None
        chosen: CapabilityProgram | None = None
        threshold = evaluator.min_success_lower_bound
        for backend in self.backends:
            attempt: dict[str, Any] = {"backend": backend.name, "backend_id": backend.backend_id}
            attempts.append(attempt)
            try:
                ok, why = backend.available()
            except Exception as exc:  # a broken rung is recorded and skipped
                ok, why = False, f"availability check raised {type(exc).__name__}: {exc}"
            attempt["available"] = bool(ok)
            attempt["availability"] = why
            if not ok:
                attempt["outcome"] = f"unavailable: {why}"
                continue
            try:
                program, reason = backend.try_build(spec, model)
            except Exception as exc:
                program, reason = None, f"build raised {type(exc).__name__}: {exc}"
            attempt["build"] = {
                "built": program is not None,
                "reason": reason,
                "program_sha256": None if program is None else program.sha256,
                "program": None if program is None else program.to_json(),
            }
            if program is None:
                attempt["outcome"] = f"cannot express the goal: {reason}"
                continue

            dev_started = time.perf_counter()
            dev = run_trials(evaluator, program, evaluator.development_seeds, workers=self.workers)
            successes = sum(1 for t in dev if t.success)
            rate = successes / len(dev) if dev else None
            attempt["development"] = {
                "seeds": [t.seed for t in dev],
                "successes": successes,
                "trials": len(dev),
                "success_rate": rate,
                "threshold": threshold,
                "wall_time_s": round(time.perf_counter() - dev_started, 3),
                "results": [_trial_json(t) for t in dev],
            }
            if rate is not None and rate < threshold:
                attempt["outcome"] = (
                    f"development success rate {successes}/{len(dev)} = {rate:.2f} is below "
                    f"the threshold {threshold:.2f}; not certified"
                )
                continue

            cert_started = time.perf_counter()
            try:
                cert = certify(evaluator, program, ledger_path=self.ledger_path, workers=self.workers)
            except CertificationRefused as exc:
                attempt["certificate"] = {"refused": str(exc)}
                attempt["outcome"] = f"certification refused: {exc}"
                status = "refused"
                break
            summary = certificate_summary(cert)
            summary["wall_time_s"] = round(time.perf_counter() - cert_started, 3)
            attempt["certificate"] = summary
            if not cert.passed:
                attempt["outcome"] = (
                    f"certificate failed: held-out {cert.successes}/{len(cert.trials)}, Wilson lower "
                    f"bound {cert.success_lower_bound:.3f} < {cert.min_success_lower_bound:.3f}"
                )
                continue
            try:
                publication = self.registry.publish(spec, evaluator, cert, program)
            except RegistryError as exc:
                attempt["outcome"] = f"certified but publication failed: {exc}"
                certificate, chosen = cert, program
                status = "failed"
                break
            attempt["publication"] = publication.to_json()
            attempt["outcome"] = (
                f"published {spec.capability_id} {publication.version} as {publication.tool_name}"
            )
            certificate, chosen, status = cert, program, "published"
            break

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        report_path = self.reports_root / f"{stamp}-{spec.capability_id}-{evaluator.sha256[:8]}.json"
        report = CompileReport(
            capability_id=spec.capability_id,
            spec_sha256=spec.sha256,
            functional_model_id=model.model_id,
            functional_model_sha256=model.sha256,
            evaluator=evaluator,
            attempts=tuple(attempts),
            status=status,
            publication=publication,
            certificate=certificate,
            program=chosen,
            wall_time_s=time.perf_counter() - started,
            report_path=str(report_path),
        )
        write_json_atomic(report_path, report.to_json())
        return report

    def make_executor(self) -> "SimulationExecutor":
        return make_executor(registry=self.registry)


class SimulationExecutor:
    """:class:`~sim2claw.capability.spec.ProgramExecutor` over a fresh capability lab.

    With ``seed=None`` the lab starts nominal (no perturbations). With a seed
    it is reset with that seed and the perturbations of the evaluator that
    certified the program (looked up in ``registry`` by program hash), or
    :data:`DEFAULT_PERTURBATIONS` when no registry knows the program; a
    held-out seed of that evaluator is refused. Success means the run
    completed, the spec's goal holds by :func:`goal_satisfied` and there was
    no disallowed contact. Programs take no arguments yet: the gateway has
    already validated ``arguments`` against the spec's input schema.
    """

    def __init__(self, registry: CapabilityRegistry | None = None) -> None:
        self.registry = registry

    def _evaluator_for(self, program: CapabilityProgram, spec: CapabilitySpec) -> EvaluatorManifest | None:
        if self.registry is None:
            return None
        for version in self.registry.versions(spec.capability_id):
            try:
                entry = self.registry.load(spec.capability_id, version)
            except RegistryError:
                continue
            if entry.program.sha256 == program.sha256:
                return entry.evaluator
        return None

    def __call__(
        self,
        program: CapabilityProgram,
        spec: CapabilitySpec,
        *,
        seed: int | None = None,
        arguments: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str, Mapping[str, Any], Mapping[str, Any], float]:
        started = time.perf_counter()
        if program.capability_id != spec.capability_id:
            raise ValueError(f"program is for {program.capability_id}, not {spec.capability_id}")
        backend = backend_for_program(program)
        lab = CapabilityLab(arm=str(program.body.get("arm", "left")))
        if seed is None:
            lab.reset()
        else:
            evaluator = self._evaluator_for(program, spec)
            if evaluator is not None and int(seed) in evaluator.heldout_seeds:
                raise ValueError(f"seed {seed} is a held-out certification seed")
            perturbations = DEFAULT_PERTURBATIONS if evaluator is None else evaluator.perturbations
            lab.reset(int(seed), dict(perturbations))
        trial_seed = 0 if seed is None else int(seed)
        device = SimArmDevice(lab)
        kinematics = ArmKinematics(lab.model, lab.arm)
        planner = backend.make_planner(lab, trial_seed)
        result = backend.run(program, device, planner, kinematics, lab, seed=trial_seed)
        achieved = goal_satisfied(spec.goal, result)
        channel = spec.goal.get("channel")
        reads = f"{channel} reads {result.observations_after.get(channel)!r}"
        if spec.goal.get("kind") == "observable_pulse":
            seen = bool(result.channels_seen_true.get(channel))
            reads = f"{channel} {'was' if seen else 'was not'} seen true during the run; now {reads}"
        if result.disallowed_contacts:
            success, message = False, f"disallowed contact: {list(result.disallowed_contacts)}"
        elif not result.success:
            success, message = False, f"run failed: {result.message}"
        elif not achieved:
            success, message = False, f"goal not satisfied: {reads}"
        else:
            success, message = True, f"goal satisfied: {reads} ({result.message})"
        message = f"{message} [proof class {PROOF_CLASS_SIMULATION}, backend {program.backend_id}]"
        return (
            success,
            message,
            dict(result.observations_before),
            dict(result.observations_after),
            time.perf_counter() - started,
        )


def make_executor(*, registry: CapabilityRegistry | None = None) -> SimulationExecutor:
    """The gateway's :class:`~sim2claw.capability.spec.ProgramExecutor`."""

    return SimulationExecutor(registry)


__all__ = [
    "CapabilityCompiler",
    "CompileReport",
    "DEFAULT_REPORTS_ROOT",
    "LEDGER_NAME",
    "SimulationExecutor",
    "certificate_summary",
    "make_executor",
]
