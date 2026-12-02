"""Capability compiler: choose a backend, prove it, publish it.

:meth:`CapabilityCompiler.compile` turns a :class:`CapabilitySpec` and a
:class:`FunctionalModel` into a published, certified capability:

1. **Build.** Every rung of the ladder (default
   :func:`~sim2claw.capability.backends.default_ladder`: classical MuJoCo,
   classical MoveIt, agent program, learned policy, RL) reports whether it is
   available and, if so, builds a program or says why it cannot express the
   goal. Building runs no trial.
2. **Evaluate before experimenting.** Unless an evaluator is supplied, one
   is frozen (:func:`~sim2claw.capability.evaluator.freeze_evaluator`) before
   any trial of any rung. Its held-out block is the first one that no
   *other* program has consumed for this capability (per the certification
   ledger and the registry): a program built here may meet the seeds it was
   certified on before (and is then refused as a repeat), but a different
   program always gets held-out seeds no earlier program saw. A supplied
   evaluator must match the spec, its goal and the current evaluation code.
3. **Escalate.** For each built program, in ladder order: run the
   development seeds; if the development success rate reaches the
   manifest's ``min_success_lower_bound`` (or the manifest has no development
   seeds), certify on the held-out seeds; if the certificate passes, publish
   to the registry and stop. Otherwise the reason is recorded and the next
   rung is tried. A certification the ledger refuses (this program was
   already certified on these seeds) stops the ladder instead of escalating,
   and so does an unexpected error (status ``error``).
4. **Report.** Every rung's availability, build result, development results
   and certificate summary, the held-out block choice and the publication go
   into a :class:`CompileReport`, always written as JSON under
   ``reports_root``, also when compilation fails or errors. Held-out results
   appear only as counts and failure categories, never per seed, so they
   cannot steer development.

:func:`make_executor` returns the :class:`ProgramExecutor` the gateway
injects: it runs a program once in a fresh capability lab, agent programs in
a child process under a wall-clock limit and a memory watchdog, and refuses
held-out seeds.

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
    HELDOUT_SEED_FLOOR,
    MEMORY_LIMIT_BYTES,
    TRIAL_TIMEOUT_S,
    CertificationRefused,
    canonical_predicate,
    certify,
    check_code_identity,
    consumed_heldout,
    failure_categories,
    freeze_evaluator,
    goal_satisfied,
    heldout_block_seeds,
    recorded_heldout_seeds,
    run_isolated,
    run_trials,
)
from .identity import write_json_atomic
from .lab import CAPABILITY_LAB_ID, CapabilityLab
from .planning import ArmKinematics
from .registry import CapabilityRegistry, RegistryEntry, RegistryError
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
REPORT_SCHEMA = "sim2claw.capability_compile_report.v2"
EXECUTOR_TIMEOUT_S = 120.0
_EVALUATOR_OPTIONS = frozenset(
    {"evaluator_id", "development", "heldout", "base_seed", "perturbations", "min_success_lower_bound"}
)


def _trial_json(trial: TrialResult) -> dict[str, Any]:
    """A development trial in full (development seeds are free to inspect)."""

    return {
        "seed": trial.seed,
        "success": trial.success,
        "duration_s": round(trial.duration_s, 4),
        "disallowed_contacts": trial.disallowed_contacts,
        "failure_reason": trial.failure_reason,
        "failure_category": trial.measurements.get("failure_category"),
        "after": dict(trial.measurements.get("after", {})),
        "actuations": trial.measurements.get("actuations"),
    }


def certificate_summary(certificate: Certificate) -> dict[str, Any]:
    """Counts and failure categories only: no per-seed held-out outcome."""

    return {
        "certificate_sha256": certificate.sha256,
        "backend_id": certificate.backend_id,
        "successes": certificate.successes,
        "trials": len(certificate.trials),
        "success_lower_bound": round(certificate.success_lower_bound, 6),
        "min_success_lower_bound": certificate.min_success_lower_bound,
        "passed": certificate.passed,
        "failure_categories": failure_categories(certificate.trials),
        "proof_class": certificate.proof_class,
        "issued_at": certificate.issued_at,
    }


@dataclass(frozen=True)
class CompileReport:
    """What one :meth:`CapabilityCompiler.compile` call did.

    ``status`` is ``published``, ``failed`` (no rung certified), ``refused``
    (the ledger refused a repeat certification) or ``error`` (``error`` says
    what raised). ``attempts`` has one JSON-ready record per rung, in ladder
    order, each with an ``outcome`` sentence. ``heldout_block`` records how
    the evaluator's held-out seeds were chosen.
    """

    capability_id: str
    spec_sha256: str
    functional_model_id: str
    functional_model_sha256: str
    evaluator: EvaluatorManifest | None
    attempts: tuple[Mapping[str, Any], ...]
    status: str
    publication: Publication | None
    certificate: Certificate | None
    program: CapabilityProgram | None
    wall_time_s: float
    report_path: str | None = None
    heldout_block: Mapping[str, Any] | None = None
    error: str | None = None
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
            "evaluator_sha256": None if self.evaluator is None else self.evaluator.sha256,
            "evaluator": None if self.evaluator is None else self.evaluator.to_json(),
            "heldout_block": None if self.heldout_block is None else dict(self.heldout_block),
            "attempts": [dict(attempt) for attempt in self.attempts],
            "status": self.status,
            "error": self.error,
            "publication": None if self.publication is None else self.publication.to_json(),
            "certificate": None if self.certificate is None else certificate_summary(self.certificate),
            "program_sha256": None if self.program is None else self.program.sha256,
            "wall_time_s": round(self.wall_time_s, 3),
            "report_path": self.report_path,
            "proof_class": self.proof_class,
        }


def _registry_entries(registry: CapabilityRegistry | None, capability_id: str) -> list[RegistryEntry]:
    if registry is None:
        return []
    entries = []
    for version in registry.versions(capability_id):
        try:
            entries.append(registry.load(capability_id, version))
        except RegistryError:
            continue
    return entries


class CapabilityCompiler:
    """Climb the backend ladder for a spec and publish the first certified rung.

    ``evaluator_options`` are :func:`freeze_evaluator` keyword arguments
    (``development``, ``heldout``, ``base_seed``, ``perturbations``,
    ``min_success_lower_bound``, ``evaluator_id``) for evaluators this
    compiler freezes itself; the held-out block is always chosen here.
    """

    def __init__(
        self,
        registry: CapabilityRegistry,
        *,
        backends: Sequence[Backend] | None = None,
        workers: int = DEFAULT_WORKERS,
        reports_root: Path = DEFAULT_REPORTS_ROOT,
        ledger_path: Path | None = None,
        evaluator_options: Mapping[str, Any] | None = None,
        trial_timeout_s: float = TRIAL_TIMEOUT_S,
    ) -> None:
        self.registry = registry
        self.backends = list(default_ladder() if backends is None else backends)
        if not self.backends:
            raise ValueError("the ladder needs at least one backend")
        self.workers = int(workers)
        self.reports_root = Path(reports_root)
        self.ledger_path = Path(ledger_path) if ledger_path is not None else Path(registry.root) / LEDGER_NAME
        options = dict(evaluator_options or {})
        unknown = sorted(set(options) - _EVALUATOR_OPTIONS)
        if unknown:
            raise ValueError(f"unknown evaluator options {unknown}; allowed: {sorted(_EVALUATOR_OPTIONS)}")
        self.evaluator_options = options
        self.trial_timeout_s = float(trial_timeout_s)

    # -- evaluator choice ----------------------------------------------------

    def _check_supplied(self, evaluator: EvaluatorManifest, spec: CapabilitySpec) -> None:
        if evaluator.capability_id != spec.capability_id or evaluator.spec_sha256 != spec.sha256:
            raise ValueError("the evaluator was not frozen for this spec")
        if canonical_predicate(evaluator.success_predicate) != canonical_predicate(spec.goal):
            raise ValueError("the evaluator's success predicate is not the spec's goal")
        check_code_identity(evaluator)

    def _fresh_evaluator(
        self, spec: CapabilitySpec, candidate_programs: Sequence[str]
    ) -> tuple[EvaluatorManifest, dict[str, Any]]:
        """Freeze an evaluator on the first held-out block no other program consumed."""

        base = int(self.evaluator_options.get("base_seed", 1000))
        heldout = int(self.evaluator_options.get("heldout", 20))
        consumed = list(consumed_heldout(self.ledger_path, spec.capability_id))
        consumed += [
            (frozenset(entry.evaluator.heldout_seeds), entry.program.sha256)
            for entry in _registry_entries(self.registry, spec.capability_id)
        ]
        candidates = set(candidate_programs)
        skipped = []
        block = 0
        while True:
            seeds = set(heldout_block_seeds(base, heldout, block))
            others = sorted({program for used, program in consumed if used & seeds and program not in candidates})
            if not others:
                break
            skipped.append({"block": block, "first_seed": min(seeds), "consumed_by_programs": others})
            block += 1
        evaluator = freeze_evaluator(spec, heldout_block=block, **self.evaluator_options)
        info = {
            "supplied": False,
            "block": block,
            "first_seed": evaluator.heldout_seeds[0],
            "count": len(evaluator.heldout_seeds),
            "skipped_blocks": skipped,
            "reason": (
                "default block" if not skipped
                else f"blocks {[s['block'] for s in skipped]} were consumed by other programs"
            ),
        }
        return evaluator, info

    # -- compiling -----------------------------------------------------------

    def compile(
        self,
        spec: CapabilitySpec,
        model: FunctionalModel,
        *,
        evaluator: EvaluatorManifest | None = None,
    ) -> CompileReport:
        """Compile ``spec`` against ``model`` (see the module doc).

        Raises only for caller errors found before anything runs (a workcell
        mismatch, or a supplied evaluator that does not fit the spec or the
        current code); everything later is recorded in the report.
        """

        started = time.perf_counter()
        if spec.workcell_id not in ("", CAPABILITY_LAB_ID):
            raise ValueError(f"spec targets workcell {spec.workcell_id!r}; trials run in {CAPABILITY_LAB_ID}")
        if model.workcell_id != CAPABILITY_LAB_ID:
            raise ValueError(f"functional model is for {model.workcell_id!r}, not {CAPABILITY_LAB_ID}")
        if evaluator is not None:
            self._check_supplied(evaluator, spec)

        attempts: list[dict[str, Any]] = []
        built: list[tuple[dict[str, Any], CapabilityProgram]] = []
        status, error = "failed", None
        publication: Publication | None = None
        certificate: Certificate | None = None
        chosen: CapabilityProgram | None = None
        block: dict[str, Any] | None = None
        current: dict[str, Any] | None = None
        try:
            for backend in self.backends:
                current = {"backend": backend.name, "backend_id": backend.backend_id}
                attempts.append(current)
                program = self._build(backend, spec, model, current)
                if program is not None:
                    built.append((current, program))
            current = None

            if evaluator is None:
                evaluator, block = self._fresh_evaluator(spec, [p.sha256 for _, p in built])
            else:
                block = {"supplied": True, "first_seed": evaluator.heldout_seeds[0],
                         "count": len(evaluator.heldout_seeds)}

            for position, (attempt, program) in enumerate(built):
                current = attempt
                outcome, publication, certificate = self._climb(spec, evaluator, attempt, program)
                if outcome == "next":  # recorded on the attempt; escalate
                    certificate = None
                    continue
                status = outcome  # published, refused, or failed (certified, not published)
                chosen = program if certificate is not None else None
                for later, _ in built[position + 1:]:
                    later["outcome"] = f"not tried: the ladder stopped at {attempt['backend']} ({status})"
                break
            current = None
        except Exception as exc:  # recorded, never lost: the report is written below
            status, error = "error", f"{type(exc).__name__}: {exc}"
            if current is not None and "outcome" not in current:
                current["outcome"] = f"error: {error}"
            publication = None

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        tag = "unfrozen" if evaluator is None else evaluator.sha256[:8]
        report_path = self.reports_root / f"{stamp}-{spec.capability_id}-{tag}.json"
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
            heldout_block=block,
            error=error,
        )
        write_json_atomic(report_path, report.to_json())
        return report

    def _build(
        self, backend: Backend, spec: CapabilitySpec, model: FunctionalModel, attempt: dict[str, Any]
    ) -> CapabilityProgram | None:
        try:
            ok, why = backend.available()
        except Exception as exc:  # a broken rung is recorded and skipped
            ok, why = False, f"availability check raised {type(exc).__name__}: {exc}"
        attempt["available"] = bool(ok)
        attempt["availability"] = why
        if not ok:
            attempt["outcome"] = f"unavailable: {why}"
            return None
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
        return program

    def _climb(
        self,
        spec: CapabilitySpec,
        evaluator: EvaluatorManifest,
        attempt: dict[str, Any],
        program: CapabilityProgram,
    ) -> tuple[str, Publication | None, Certificate | None]:
        """One rung: development, certification, publication. Returns
        ``(status, publication, certificate)``; status ``next`` escalates."""

        threshold = evaluator.min_success_lower_bound
        dev_started = time.perf_counter()
        dev = run_trials(
            evaluator, program, evaluator.development_seeds,
            workers=self.workers, trial_timeout_s=self.trial_timeout_s,
        )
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
            return "next", None, None

        cert_started = time.perf_counter()
        try:
            cert = certify(
                evaluator, program, ledger_path=self.ledger_path,
                workers=self.workers, trial_timeout_s=self.trial_timeout_s,
            )
        except CertificationRefused as exc:
            attempt["certificate"] = {"refused": str(exc)}
            attempt["outcome"] = f"certification refused: {exc}"
            return "refused", None, None
        summary = certificate_summary(cert)
        summary["wall_time_s"] = round(time.perf_counter() - cert_started, 3)
        attempt["certificate"] = summary
        if not cert.passed:
            attempt["outcome"] = (
                f"certificate failed: held-out {cert.successes}/{len(cert.trials)}, Wilson lower "
                f"bound {cert.success_lower_bound:.3f} < {cert.min_success_lower_bound:.3f}"
            )
            return "next", None, None
        try:
            publication = self.registry.publish(spec, evaluator, cert, program)
        except RegistryError as exc:
            attempt["outcome"] = f"certified but publication failed: {exc}"
            return "failed", None, cert
        attempt["publication"] = publication.to_json()
        attempt["outcome"] = f"published {spec.capability_id} {publication.version} as {publication.tool_name}"
        return "published", publication, cert

    def make_executor(self) -> "SimulationExecutor":
        return make_executor(registry=self.registry, ledger_path=self.ledger_path)


# --------------------------------------------------------------------------
# Executor
# --------------------------------------------------------------------------


def _judge(spec: CapabilitySpec, program: CapabilityProgram, result: Any) -> tuple[bool, str]:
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
    return success, f"{message} [proof class {PROOF_CLASS_SIMULATION}, backend {program.backend_id}]"


def execute_once(payload: Sequence[Any]) -> tuple[bool, str, dict[str, Any], dict[str, Any], float]:
    """Run ``(program_json, spec_json, seed | None, perturbations | None)`` once
    in a fresh lab; top level so a child process can run it."""

    program_json, spec_json, seed, perturbations = payload
    started = time.perf_counter()
    program = CapabilityProgram.from_json(program_json)
    spec = CapabilitySpec.from_json(spec_json)
    backend = backend_for_program(program)
    lab = CapabilityLab(arm=str(program.body.get("arm", "left")))
    if seed is None:
        lab.reset()
    else:
        lab.reset(int(seed), dict(perturbations or {}))
    trial_seed = 0 if seed is None else int(seed)
    device = SimArmDevice(lab)
    kinematics = ArmKinematics(lab.model, lab.arm)
    planner = backend.make_planner(lab, trial_seed)
    result = backend.run(program, device, planner, kinematics, lab, seed=trial_seed)
    success, message = _judge(spec, program, result)
    return (
        success,
        message,
        dict(result.observations_before),
        dict(result.observations_after),
        time.perf_counter() - started,
    )


class SimulationExecutor:
    """:class:`~sim2claw.capability.spec.ProgramExecutor` over a fresh capability lab.

    With ``seed=None`` the lab starts nominal (no perturbations). A seeded run
    is a development run: it needs a ``registry`` or ``ledger_path`` to check
    against, and refuses every seed at or above
    :data:`~sim2claw.capability.evaluator.HELDOUT_SEED_FLOOR` and every
    held-out seed the ledger or registry records for the capability. It uses
    the perturbations of the evaluator that certified the program (found in
    the registry by program hash), else
    :data:`~sim2claw.capability.evaluator.DEFAULT_PERTURBATIONS`.

    Agent programs (and every program with ``isolate_all``) run in a child
    process under ``timeout_s`` of wall time and a resident-memory watchdog
    (``memory_limit_bytes``; plus ``RLIMIT_AS`` where the OS allows it); a
    run cut off that way is reported as a failure, not raised. Success means
    the run completed, the spec's goal holds by :func:`goal_satisfied` and
    there was no disallowed contact. Programs take no arguments yet: the
    gateway has already validated ``arguments`` against the input schema.
    """

    def __init__(
        self,
        registry: CapabilityRegistry | None = None,
        *,
        ledger_path: Path | None = None,
        timeout_s: float = EXECUTOR_TIMEOUT_S,
        memory_limit_bytes: int | None = MEMORY_LIMIT_BYTES,
        isolate_all: bool = False,
    ) -> None:
        self.registry = registry
        if ledger_path is None and registry is not None:
            ledger_path = Path(registry.root) / LEDGER_NAME
        self.ledger_path = None if ledger_path is None else Path(ledger_path)
        self.timeout_s = float(timeout_s)
        self.memory_limit_bytes = memory_limit_bytes
        self.isolate_all = bool(isolate_all)

    def _seeded_perturbations(
        self, program: CapabilityProgram, spec: CapabilitySpec, seed: int
    ) -> Mapping[str, float]:
        if self.registry is None and self.ledger_path is None:
            raise ValueError(
                "a seeded run needs a registry or certification ledger to check held-out seeds against"
            )
        if seed < 0 or seed >= HELDOUT_SEED_FLOOR:
            raise ValueError(
                f"seed {seed} lies in the held-out seed space (>= {HELDOUT_SEED_FLOOR}); "
                "seeded runs take development seeds"
            )
        held: set[int] = set()
        if self.ledger_path is not None:
            held |= recorded_heldout_seeds(self.ledger_path, spec.capability_id)
        evaluator = None
        for entry in _registry_entries(self.registry, spec.capability_id):
            held |= set(entry.evaluator.heldout_seeds)
            if entry.program.sha256 == program.sha256:
                evaluator = entry.evaluator
        if seed in held:
            raise ValueError(f"seed {seed} is a held-out certification seed of {spec.capability_id}")
        return DEFAULT_PERTURBATIONS if evaluator is None else evaluator.perturbations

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
        perturbations = None
        if seed is not None:
            seed = int(seed)
            perturbations = dict(self._seeded_perturbations(program, spec, seed))
        payload = (program.to_json(), spec.to_json(), seed, perturbations)
        if not (self.isolate_all or program.backend_id == "agent_program"):
            return execute_once(payload)
        outcome = run_isolated(
            execute_once, [payload], workers=1, timeout_s=self.timeout_s,
            memory_limit_bytes=self.memory_limit_bytes,
        )[0]
        if outcome.status == "ok":
            return outcome.value
        return (
            False,
            f"{program.backend_id} program stopped ({outcome.status}): {outcome.message} "
            f"[proof class {PROOF_CLASS_SIMULATION}, backend {program.backend_id}]",
            {},
            {},
            time.perf_counter() - started,
        )


def make_executor(
    *,
    registry: CapabilityRegistry | None = None,
    ledger_path: Path | None = None,
    timeout_s: float = EXECUTOR_TIMEOUT_S,
    memory_limit_bytes: int | None = MEMORY_LIMIT_BYTES,
) -> SimulationExecutor:
    """The gateway's :class:`~sim2claw.capability.spec.ProgramExecutor`."""

    return SimulationExecutor(
        registry, ledger_path=ledger_path, timeout_s=timeout_s, memory_limit_bytes=memory_limit_bytes
    )


__all__ = [
    "CapabilityCompiler",
    "CompileReport",
    "DEFAULT_REPORTS_ROOT",
    "EXECUTOR_TIMEOUT_S",
    "LEDGER_NAME",
    "SimulationExecutor",
    "certificate_summary",
    "execute_once",
    "make_executor",
]
