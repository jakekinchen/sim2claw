"""Capability evaluator: frozen manifests, trials and certification.

Order of operations (Evaluate is fixed before Experiment):

1. :func:`freeze_evaluator` fixes the success predicate (the spec's goal), the
   development and held-out seed blocks, the perturbation magnitudes, the
   pass threshold and the identity of the evaluation code *before* any trial
   of any backend.
2. Development trials (:func:`run_trials` on ``development_seeds``) may be run
   freely while compiling.
3. :func:`certify` runs every held-out seed exactly once and issues the
   :class:`~sim2claw.capability.spec.Certificate`. Held-out seeds are refused
   everywhere else, and a certification ledger (JSONL) refuses a second
   certification of the same (evaluator, program) pair, so held-out results
   cannot be re-rolled. The ledger keys on the manifest hash: re-freezing an
   evaluator (new ``frozen_at``) yields a new key even with the same seeds,
   so the ledger stops accidental repeats, not a determined operator.

A trial (:func:`run_trial`) builds a fresh :class:`CapabilityLab`, resets it
with the seed and the manifest's perturbations, runs the program once through
its backend and judges the outcome with the manifest's
``success_predicate`` (:func:`goal_satisfied`). The backend's own verdict is
necessary but not sufficient; a disallowed contact beyond
``max_disallowed_contacts`` (0 by default) fails the trial.

Trials run in a ``spawn`` process pool: the top-level worker receives the
manifest JSON, the program JSON and a seed and rebuilds everything itself.

Proof class: simulation. A certificate here is simulation-class evidence and
is never physical success.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import fcntl
import json
import math
import multiprocessing
import sys
import time
import traceback
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

from . import backends as backends_module
from . import constraints as constraints_module
from . import functional as functional_module
from . import lab as lab_module
from . import primitives as primitives_module
from . import sim_device as sim_device_module
from .backends import GOAL_KINDS, RunResult, backend_for_program
from .identity import module_identity, utc_now_iso
from .lab import PERTURBATION_KEYS, CapabilityLab
from .planning import ArmKinematics
from .planning import kinematics as kinematics_module
from .planning import moveit_planner as moveit_planner_module
from .planning import mujoco_planner as mujoco_planner_module
from .sim_device import SimArmDevice
from .spec import (
    PROOF_CLASS_SIMULATION,
    CapabilityProgram,
    CapabilitySpec,
    Certificate,
    EvaluatorManifest,
    TrialResult,
    heldout_and_development_seeds,
)

DEFAULT_PERTURBATIONS: Mapping[str, float] = MappingProxyType(
    {
        "panel_xy_m": 0.004,
        "start_joint_rad": 0.05,
        "initial_lamp_state_random": 1.0,
    }
)
DEFAULT_WORKERS = 4


class CertificationRefused(RuntimeError):
    """Certification was refused before any held-out trial ran."""


def evaluator_code_identity() -> dict[str, str]:
    """SHA-256 of every module whose behaviour decides a trial's outcome: the
    lab, simulated device, primitives, constraint stages, planners, the
    functional action builders, the backends and this evaluator."""

    return module_identity(
        lab_module,
        sim_device_module,
        primitives_module,
        constraints_module,
        kinematics_module,
        mujoco_planner_module,
        moveit_planner_module,
        functional_module,
        backends_module,
        sys.modules[__name__],
    )


def _validated_perturbations(perturbations: Mapping[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in perturbations.items():
        if key not in PERTURBATION_KEYS:
            raise ValueError(f"unknown perturbation {key!r}; expected a subset of {PERTURBATION_KEYS}")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"perturbation {key} must be finite and >= 0")
        out[key] = number
    return out


def freeze_evaluator(
    spec: CapabilitySpec,
    *,
    evaluator_id: str | None = None,
    development: int = 5,
    heldout: int = 20,
    base_seed: int = 1000,
    perturbations: Mapping[str, float] | None = None,
    min_success_lower_bound: float = 0.8,
) -> EvaluatorManifest:
    """Freeze the evaluator for ``spec`` (before any trial; see the module doc)."""

    if spec.goal.get("kind") not in GOAL_KINDS:
        raise ValueError(f"cannot evaluate goal kind {spec.goal.get('kind')!r}; supported: {list(GOAL_KINDS)}")
    if development < 0 or heldout < 1:
        raise ValueError("development must be >= 0 and heldout >= 1")
    dev, held = heldout_and_development_seeds(int(base_seed), int(development), int(heldout))
    values = _validated_perturbations(DEFAULT_PERTURBATIONS if perturbations is None else perturbations)
    return EvaluatorManifest(
        evaluator_id=evaluator_id or f"{spec.capability_id.replace('.', '_')}_eval_v1",
        capability_id=spec.capability_id,
        spec_sha256=spec.sha256,
        success_predicate=json.loads(json.dumps(dict(spec.goal))),
        development_seeds=dev,
        heldout_seeds=held,
        perturbations=values,
        min_success_lower_bound=float(min_success_lower_bound),
        max_disallowed_contacts=0,
        code_identity=evaluator_code_identity(),
    )


def goal_satisfied(predicate: Mapping[str, Any], run_result: RunResult) -> bool:
    """Judge a run against a goal predicate from its observations alone.

    ``observable_equals``: the channel reads ``value`` after the run.
    ``observable_pulse``: the channel read true at some point during the run
    (during an actuation's contact phase, or after the run).
    """

    kind = predicate.get("kind")
    channel = predicate.get("channel")
    after = run_result.observations_after
    if kind == "observable_equals":
        value = predicate.get("value")
        return isinstance(after.get(channel), bool) and after.get(channel) == value
    if kind == "observable_pulse":
        return bool(run_result.channels_seen_true.get(channel)) or after.get(channel) is True
    raise ValueError(f"unsupported goal kind {kind!r}; supported: {list(GOAL_KINDS)}")


def _channels(observation: Mapping[str, Any]) -> dict[str, bool]:
    return {key: value for key, value in observation.items() if isinstance(value, bool)}


def _run_trial(manifest: EvaluatorManifest, program: CapabilityProgram, seed: int) -> TrialResult:
    """One trial without the held-out guard (used by workers and :func:`certify`)."""

    started = time.perf_counter()
    measurements: dict[str, Any] = {"backend_id": program.backend_id, "proof_class": PROOF_CLASS_SIMULATION}
    try:
        backend = backend_for_program(program)
        lab = CapabilityLab(arm=str(program.body.get("arm", "left")))
        lab.reset(int(seed), dict(manifest.perturbations))
        device = SimArmDevice(lab)
        kinematics = ArmKinematics(lab.model, lab.arm)
        planner = backend.make_planner(lab, int(seed))
        result = backend.run(program, device, planner, kinematics, lab, seed=int(seed))
        achieved = goal_satisfied(manifest.success_predicate, result)
    except Exception as exc:  # a crashed trial is a failed trial, with the reason kept
        return TrialResult(
            seed=int(seed),
            success=False,
            duration_s=time.perf_counter() - started,
            failure_reason=f"trial raised {type(exc).__name__}: {exc}",
            measurements={**measurements, "traceback": traceback.format_exc(limit=6)},
        )
    contacts = len(result.disallowed_contacts)
    measurements.update(
        {
            "before": _channels(result.observations_before),
            "after": _channels(result.observations_after),
            "seen_true": dict(result.channels_seen_true),
            "disallowed_contacts": list(result.disallowed_contacts),
            "run_message": result.message,
            "actuations": sum(1 for s in result.steps if s.get("op") == "actuate" and not s.get("skipped")),
            "sim_s": float(lab.data.time),
        }
    )
    failure = None
    if contacts > manifest.max_disallowed_contacts:
        failure = f"{contacts} disallowed contact(s): {list(result.disallowed_contacts)}"
    elif not result.success:
        failure = f"run failed: {result.message}"
    elif not achieved:
        channel = manifest.success_predicate.get("channel")
        failure = (
            f"goal not satisfied: {channel} reads {result.observations_after.get(channel)!r}, "
            f"predicate {dict(manifest.success_predicate)}"
        )
    return TrialResult(
        seed=int(seed),
        success=failure is None,
        duration_s=time.perf_counter() - started,
        disallowed_contacts=contacts,
        failure_reason=failure,
        measurements=measurements,
    )


def _refuse_heldout(manifest: EvaluatorManifest, seeds: Sequence[int]) -> None:
    held = sorted(set(int(s) for s in seeds) & set(manifest.heldout_seeds))
    if held:
        raise ValueError(f"held-out seeds {held} are used only by certify()")


def run_trial(manifest: EvaluatorManifest, program: CapabilityProgram, seed: int) -> TrialResult:
    """Run ``program`` once on a fresh lab reset with ``seed`` (not a held-out seed)."""

    _refuse_heldout(manifest, [seed])
    return _run_trial(manifest, program, seed)


def trial_worker(payload: tuple[Mapping[str, Any], Mapping[str, Any], int]) -> TrialResult:
    """Spawn-pool entry point: rebuild manifest and program from JSON, run one seed."""

    manifest_json, program_json, seed = payload
    return _run_trial(
        EvaluatorManifest.from_json(manifest_json), CapabilityProgram.from_json(program_json), int(seed)
    )


def _run_trials(
    manifest: EvaluatorManifest, program: CapabilityProgram, seeds: Sequence[int], workers: int
) -> list[TrialResult]:
    seeds = [int(s) for s in seeds]
    if workers < 1:
        raise ValueError("workers must be at least 1")
    pool_size = min(int(workers), len(seeds))
    if pool_size <= 1:
        return [_run_trial(manifest, program, seed) for seed in seeds]
    manifest_json = manifest.to_json()
    program_json = program.to_json()
    payloads = [(manifest_json, program_json, seed) for seed in seeds]
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=pool_size, mp_context=context) as pool:
        return list(pool.map(trial_worker, payloads))


def run_trials(
    manifest: EvaluatorManifest,
    program: CapabilityProgram,
    seeds: Sequence[int],
    *,
    workers: int = DEFAULT_WORKERS,
) -> list[TrialResult]:
    """Run one trial per seed (in seed order) in a spawn process pool.

    Held-out seeds are refused: only :func:`certify` runs them.
    """

    _refuse_heldout(manifest, seeds)
    return _run_trials(manifest, program, seeds, workers)


# --------------------------------------------------------------------------
# Certification
# --------------------------------------------------------------------------


@contextlib.contextmanager
def _locked(ledger_path: Path) -> Iterator[None]:
    """Exclusive lock beside the ledger for the whole certification."""

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_name(ledger_path.name + ".lock")
    with lock_path.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    """Ledger rows; an unreadable row raises :class:`CertificationRefused`."""

    path = Path(ledger_path)
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CertificationRefused(f"certification ledger {path} line {number} is not JSON: {exc}") from None
        if not isinstance(row, dict):
            raise CertificationRefused(f"certification ledger {path} line {number} is not an object")
        rows.append(row)
    return rows


def check_code_identity(manifest: EvaluatorManifest) -> None:
    """Raise :class:`CertificationRefused` unless the evaluation code is the code
    the manifest was frozen with."""

    if not manifest.code_identity:
        raise CertificationRefused("the evaluator manifest records no code identity; freeze it with freeze_evaluator")
    current = evaluator_code_identity()
    changed = sorted(
        name for name in set(current) | set(manifest.code_identity)
        if current.get(name) != manifest.code_identity.get(name)
    )
    if changed:
        raise CertificationRefused(
            f"evaluation code changed since the evaluator was frozen: {changed}; freeze a new evaluator"
        )


def certify(
    manifest: EvaluatorManifest,
    program: CapabilityProgram,
    *,
    ledger_path: Path,
    workers: int = DEFAULT_WORKERS,
) -> Certificate:
    """Run every held-out seed once and issue the certificate.

    Refuses (:class:`CertificationRefused`, before any trial) when the program
    belongs to another capability, the evaluation code differs from the
    manifest's ``code_identity``, or the ledger already holds this (evaluator,
    program) pair. Appends ``{evaluator_sha256, program_sha256, successes,
    trials, issued_at, ...}`` to the JSONL ledger. Development seeds are never
    used here.
    """

    if program.capability_id != manifest.capability_id:
        raise CertificationRefused(
            f"program is for {program.capability_id}, the evaluator for {manifest.capability_id}"
        )
    check_code_identity(manifest)
    ledger_path = Path(ledger_path)
    evaluator_sha, program_sha = manifest.sha256, program.sha256
    with _locked(ledger_path):
        for row in read_ledger(ledger_path):
            if row.get("evaluator_sha256") == evaluator_sha and row.get("program_sha256") == program_sha:
                raise CertificationRefused(
                    f"evaluator {evaluator_sha[:12]} already certified program {program_sha[:12]} "
                    f"at {row.get('issued_at')} ({row.get('successes')}/{row.get('trials')}); "
                    "held-out trials are not repeated"
                )
        trials = tuple(_run_trials(manifest, program, manifest.heldout_seeds, workers))
        certificate = Certificate(
            capability_id=manifest.capability_id,
            spec_sha256=manifest.spec_sha256,
            evaluator_sha256=evaluator_sha,
            program_sha256=program_sha,
            backend_id=program.backend_id,
            trials=trials,
            min_success_lower_bound=manifest.min_success_lower_bound,
            proof_class=PROOF_CLASS_SIMULATION,
            issued_at=utc_now_iso(),
        )
        row = {
            "capability_id": manifest.capability_id,
            "evaluator_sha256": evaluator_sha,
            "program_sha256": program_sha,
            "backend_id": program.backend_id,
            "certificate_sha256": certificate.sha256,
            "successes": certificate.successes,
            "trials": len(trials),
            "success_lower_bound": round(certificate.success_lower_bound, 6),
            "passed": certificate.passed,
            "proof_class": PROOF_CLASS_SIMULATION,
            "issued_at": certificate.issued_at,
        }
        with ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
    return certificate


__all__ = [
    "CertificationRefused",
    "DEFAULT_PERTURBATIONS",
    "certify",
    "check_code_identity",
    "evaluator_code_identity",
    "freeze_evaluator",
    "goal_satisfied",
    "read_ledger",
    "run_trial",
    "run_trials",
    "trial_worker",
]
