"""Capability evaluator: frozen manifests, trials and certification.

Order of operations (Evaluate is fixed before Experiment):

1. :func:`freeze_evaluator` fixes the success predicate (the spec's goal), the
   development seeds, one held-out seed *block*, the perturbation magnitudes,
   the pass threshold and the identity of the evaluation code *before* any
   trial of any backend.
2. Development trials (:func:`run_trials` on ``development_seeds``) may be run
   freely while compiling.
3. :func:`certify` runs every held-out seed exactly once and issues the
   :class:`~sim2claw.capability.spec.Certificate`.

Seed space. Development seeds lie below :data:`HELDOUT_SEED_FLOOR` (10 000);
held-out block ``k`` of an evaluator with base seed ``b`` is
``b + 10 000 (k + 1) + [0, heldout)`` (block 0 is what
:func:`~sim2claw.capability.spec.heldout_and_development_seeds` returns).
:func:`run_trial` and :func:`run_trials` refuse every seed at or above the
floor and the manifest's held-out seeds; only :func:`certify` runs them, and
the exported pool entry point :func:`trial_worker` runs a held-out seed only
with the one-time token :func:`certify` hands its own worker pool.

Re-roll protection. **A held-out seed, once consumed for a capability, is
never used again for that capability** -- by any program, evaluator setting,
spec text or backend. :func:`certify` appends an ``intent`` row recording the
held-out seeds *before* the first held-out trial (so an aborted certification
still consumes them) and a ``result`` row after the last, and refuses, under
the ledger lock and before any trial, a manifest whose held-out seeds overlap
the seeds the ledger records as consumed for the capability
(:func:`consumed_heldout`). Rows also carry an :func:`evaluation_key`
(capability, spec hash, canonical predicate, held-out seeds, perturbations,
program hash) for audit. The compiler picks fully unconsumed blocks, and the
executor refuses consumed seeds.

Isolation. Every :func:`run_trials` / :func:`certify` trial runs in a
``spawn`` worker process (:func:`run_isolated`): the worker receives the
manifest JSON, the program JSON and a seed and rebuilds everything itself.
Each trial has a wall-clock limit (``trial_timeout_s``); worker resident
memory is polled against :data:`MEMORY_LIMIT_BYTES` and, where the OS accepts
it (Linux; macOS refuses lowering ``RLIMIT_AS`` below what a MuJoCo process
already maps), ``RLIMIT_AS`` is set too. A trial that times out, exceeds
memory or loses its worker is a *failed* trial with a failure category, and
the pool is killed and recreated; every trial of one run executes the same
program, so a crash fails all trials in flight. Workers exit when their
parent process dies (a watcher thread notices within
:data:`PARENT_POLL_S`, for example when a stdio gateway is stopped with
``SIGTERM``), or, if the job holds the GIL in C code so that thread cannot
run, at the job's deadline: each job arms ``ITIMER_REAL`` with the default
``SIGALRM`` action, so the kernel terminates the worker at its timeout plus
:data:`WORKER_DEADLINE_GRACE_S` (10 s). :func:`run_trial` runs in this
process without those limits.

Ledger. The certification ledger is the registry's
(:func:`~sim2claw.capability.ledger.ledger_path_for`); rows are read and
appended through :mod:`sim2claw.capability.ledger`, which the registry also
reads when it publishes.

Judging. A trial builds a fresh :class:`CapabilityLab`, resets it with the
seed and the manifest's perturbations, runs the program once through its
backend and judges the outcome with the manifest's ``success_predicate``
(:func:`goal_satisfied`). The backend's own verdict is necessary but not
sufficient; a disallowed contact beyond ``max_disallowed_contacts`` (0 by
default) fails the trial.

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
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, deque
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import backends as backends_module
from . import constraints as constraints_module
from . import functional as functional_module
from . import lab as lab_module
from . import ledger as ledger_module
from . import primitives as primitives_module
from . import sim_device as sim_device_module
from . import spec as spec_module
from .backends import GOAL_KINDS, RunResult, backend_for_program, uses_shared_planner
from .identity import module_identity, sha256_of, utc_now_iso
from .lab import PERTURBATION_KEYS, CapabilityLab
from .ledger import LedgerCorrupt, append_row, read_rows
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
)

DEFAULT_PERTURBATIONS: Mapping[str, float] = MappingProxyType(
    {
        "panel_xy_m": 0.004,
        "start_joint_rad": 0.05,
        "initial_lamp_state_random": 1.0,
    }
)
DEFAULT_WORKERS = 4
HELDOUT_SEED_FLOOR = 10_000
HELDOUT_BLOCK_STRIDE = 10_000
TRIAL_TIMEOUT_S = 120.0
STARTUP_TIMEOUT_S = 120.0
MEMORY_LIMIT_BYTES = 4 << 30
ADDRESS_SPACE_LIMIT_BYTES = 32 << 30
LEDGER_LOCK_TIMEOUT_S = 30.0
RESULT_LOCK_TIMEOUT_S = 300.0
WORKER_DEADLINE_GRACE_S = 10.0
PARENT_POLL_S = 0.5
POLL_S = 0.25
MEMORY_POLL_S = 0.5

FAILURE_CATEGORIES = (
    "disallowed_contact",
    "run_failed",
    "goal_not_satisfied",
    "error",
    "timeout",
    "worker_died",
    "memory_limit",
)


class CertificationRefused(RuntimeError):
    """Certification was refused before any held-out trial ran."""


def evaluator_code_identity() -> dict[str, str]:
    """SHA-256 of every module whose behaviour decides a trial's outcome or
    a certificate: the records (spec), the lab, simulated device, primitives,
    constraint stages, planners, the functional action builders, the
    backends, the ledger reader, this evaluator and the compiler."""

    from . import compiler as compiler_module  # imports this module; resolved at call time

    return module_identity(
        spec_module,
        lab_module,
        sim_device_module,
        primitives_module,
        constraints_module,
        kinematics_module,
        mujoco_planner_module,
        moveit_planner_module,
        functional_module,
        backends_module,
        ledger_module,
        sys.modules[__name__],
        compiler_module,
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


def canonical_predicate(predicate: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(predicate), sort_keys=True))


def heldout_block_seeds(base_seed: int, heldout: int, block: int = 0) -> tuple[int, ...]:
    """Held-out block ``block`` for ``base_seed`` (see the module doc)."""

    start = int(base_seed) + HELDOUT_BLOCK_STRIDE * (int(block) + 1)
    return tuple(range(start, start + int(heldout)))


def freeze_evaluator(
    spec: CapabilitySpec,
    *,
    evaluator_id: str | None = None,
    development: int = 5,
    heldout: int = 20,
    base_seed: int = 1000,
    perturbations: Mapping[str, float] | None = None,
    min_success_lower_bound: float = 0.8,
    heldout_block: int = 0,
) -> EvaluatorManifest:
    """Freeze the evaluator for ``spec`` (before any trial; see the module doc)."""

    if spec.goal.get("kind") not in GOAL_KINDS:
        raise ValueError(f"cannot evaluate goal kind {spec.goal.get('kind')!r}; supported: {list(GOAL_KINDS)}")
    if development < 0 or not 1 <= heldout <= HELDOUT_BLOCK_STRIDE:
        raise ValueError(f"development must be >= 0 and heldout in [1, {HELDOUT_BLOCK_STRIDE}]")
    if base_seed < 0 or base_seed + development > HELDOUT_SEED_FLOOR:
        raise ValueError(f"development seeds must lie in [0, {HELDOUT_SEED_FLOOR})")
    if heldout_block < 0:
        raise ValueError("heldout_block must be >= 0")
    dev = tuple(range(int(base_seed), int(base_seed) + int(development)))
    held = heldout_block_seeds(base_seed, heldout, heldout_block)
    values = _validated_perturbations(DEFAULT_PERTURBATIONS if perturbations is None else perturbations)
    return EvaluatorManifest(
        evaluator_id=evaluator_id or f"{spec.capability_id.replace('.', '_')}_eval_v1",
        capability_id=spec.capability_id,
        spec_sha256=spec.sha256,
        success_predicate=canonical_predicate(spec.goal),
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
    """One trial in this process, without seed guards (workers and tests)."""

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
            measurements={
                **measurements,
                "failure_category": "error",
                "traceback": traceback.format_exc(limit=6),
            },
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
    failure = category = None
    if contacts > manifest.max_disallowed_contacts:
        failure = f"{contacts} disallowed contact(s): {list(result.disallowed_contacts)}"
        category = "disallowed_contact"
    elif not result.success:
        failure, category = f"run failed: {result.message}", "run_failed"
    elif not achieved:
        channel = manifest.success_predicate.get("channel")
        failure = (
            f"goal not satisfied: {channel} reads {result.observations_after.get(channel)!r}, "
            f"predicate {dict(manifest.success_predicate)}"
        )
        category = "goal_not_satisfied"
    if category is not None:
        measurements["failure_category"] = category
    return TrialResult(
        seed=int(seed),
        success=failure is None,
        duration_s=time.perf_counter() - started,
        disallowed_contacts=contacts,
        failure_reason=failure,
        measurements=measurements,
    )


def is_heldout_seed(manifest: EvaluatorManifest, seed: int) -> bool:
    """The manifest's held-out seeds and the whole held-out seed space."""

    return int(seed) in set(manifest.heldout_seeds) or int(seed) >= HELDOUT_SEED_FLOOR


def _refuse_heldout(manifest: EvaluatorManifest, seeds: Sequence[int]) -> None:
    held = sorted(int(s) for s in seeds if is_heldout_seed(manifest, s))
    if held:
        raise ValueError(
            f"seeds {held} are held-out (the manifest's, or at or above {HELDOUT_SEED_FLOOR}); "
            "only certify() runs them"
        )


def run_trial(manifest: EvaluatorManifest, program: CapabilityProgram, seed: int) -> TrialResult:
    """Run ``program`` once, in this process (no time or memory limit), on a
    fresh lab reset with a development ``seed``."""

    _refuse_heldout(manifest, [seed])
    return _run_trial(manifest, program, seed)


# --------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------

_CERTIFY_TOKEN: str | None = None


def _apply_address_space_limit(limit_bytes: int | None) -> bool:
    if not limit_bytes:
        return False
    try:
        import resource
    except ImportError:  # not POSIX
        return False
    try:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = int(limit_bytes) if hard == resource.RLIM_INFINITY else min(int(limit_bytes), hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    except (ValueError, OSError):  # macOS: the mapped address space already exceeds it
        return False
    return True


def _watch_parent(parent_pid: int) -> None:
    while True:
        time.sleep(PARENT_POLL_S)
        if os.getppid() != parent_pid:  # reparented: the pool's parent is gone
            os._exit(70)


def _worker_init(token: str | None, address_space_limit: int | None) -> None:
    """Worker initializer: remember the certify token, keep stdout free (a
    stdio MCP server's stdout carries protocol only), cap the address space
    where the OS allows it and exit as soon as the parent process dies."""

    global _CERTIFY_TOKEN
    _CERTIFY_TOKEN = token
    with contextlib.suppress(OSError):
        os.dup2(2, 1)
    _apply_address_space_limit(address_space_limit)
    threading.Thread(target=_watch_parent, args=(os.getppid(),), daemon=True, name="parent-watch").start()


def _ping() -> int:
    return os.getpid()


def _deadline_call(job: tuple[Callable[[Any], Any], Any, float]) -> Any:
    """Run one job under a hard deadline: when ``ITIMER_REAL`` expires, the
    default ``SIGALRM`` action terminates this worker (no Python handler, so
    it works even inside long C calls)."""

    fn, payload, deadline_s = job
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, float(deadline_s))
    try:
        return fn(payload)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)


def trial_worker(payload: Sequence[Any]) -> TrialResult:
    """Pool entry point: ``(manifest_json, program_json, seed[, token])``.

    Rebuilds manifest and program from JSON and runs one seed. A held-out
    seed runs only with the token :func:`certify` gave this worker pool.
    """

    manifest_json, program_json, seed, *rest = payload
    token = rest[0] if rest else None
    manifest = EvaluatorManifest.from_json(manifest_json)
    if is_heldout_seed(manifest, seed) and (token is None or token != _CERTIFY_TOKEN):
        raise PermissionError(f"held-out seed {seed} runs only inside certify()")
    return _run_trial(manifest, CapabilityProgram.from_json(program_json), int(seed))


_trial_entry: Callable[[Sequence[Any]], TrialResult] = trial_worker


@dataclass(frozen=True)
class JobOutcome:
    """``status``: ``ok`` (``value`` holds the result), ``timeout``, ``died``
    (the worker process died), ``memory`` (the memory watchdog killed it) or
    ``error`` (the function raised; ``message`` says what)."""

    status: str
    value: Any = None
    message: str = ""
    wall_s: float = 0.0


def _pool_pids(pool: concurrent.futures.ProcessPoolExecutor) -> list[int]:
    processes = getattr(pool, "_processes", None) or {}  # CPython detail; no public API
    return [int(p.pid) for p in processes.values() if p.pid]


def _kill_pool(pool: concurrent.futures.ProcessPoolExecutor) -> None:
    processes = list((getattr(pool, "_processes", None) or {}).values())
    for process in processes:
        with contextlib.suppress(Exception):
            process.kill()
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        with contextlib.suppress(Exception):
            process.join(timeout=5.0)


def _rss_bytes(pids: Sequence[int]) -> dict[int, int]:
    """Resident memory per pid from ``ps`` (empty when ``ps`` is unavailable)."""

    if not pids:
        return {}
    try:
        out = subprocess.run(
            ["ps", "-o", "pid=,rss=", "-p", ",".join(str(p) for p in pids)],
            capture_output=True, text=True, timeout=5.0, check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    sizes: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            sizes[int(parts[0])] = int(parts[1]) * 1024
    return sizes


def run_isolated(
    fn: Callable[[Any], Any],
    payloads: Sequence[Any],
    *,
    workers: int,
    timeout_s: float,
    memory_limit_bytes: int | None = MEMORY_LIMIT_BYTES,
    startup_timeout_s: float = STARTUP_TIMEOUT_S,
) -> list[JobOutcome]:
    """Run ``fn(payload)`` for every payload in ``spawn`` worker processes.

    ``fn`` must be a picklable top-level function. At most ``workers`` jobs
    run at once; a job's clock starts when it is handed to an idle, started
    worker. A job past ``timeout_s`` is a ``timeout``; when any worker's
    resident memory exceeds ``memory_limit_bytes`` every job in flight is a
    ``memory`` failure; a dead worker makes every job in flight ``died``. In
    each case the pool is killed and recreated, and jobs that were merely in
    flight beside a timed-out one run again. Workers also enforce their own
    deadline and exit when this process dies (see the module doc). Outcomes
    are in payload order.
    """

    return _run_isolated(
        fn, payloads, workers=workers, timeout_s=timeout_s,
        memory_limit_bytes=memory_limit_bytes, startup_timeout_s=startup_timeout_s,
    )


def _run_isolated(
    fn: Callable[[Any], Any],
    payloads: Sequence[Any],
    *,
    workers: int,
    timeout_s: float,
    memory_limit_bytes: int | None = MEMORY_LIMIT_BYTES,
    startup_timeout_s: float = STARTUP_TIMEOUT_S,
    token: str | None = None,
) -> list[JobOutcome]:
    """:func:`run_isolated`, plus the certify token for the workers (private:
    only :func:`certify` passes one)."""

    if workers < 1:
        raise ValueError("workers must be at least 1")
    if not (math.isfinite(timeout_s) and timeout_s > 0):
        raise ValueError("timeout_s must be finite and positive")
    outcomes: list[JobOutcome | None] = [None] * len(payloads)
    queue = deque(range(len(payloads)))
    context = multiprocessing.get_context("spawn")
    while queue:
        size = min(int(workers), len(queue))
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=size, mp_context=context, initializer=_worker_init,
            initargs=(token, ADDRESS_SPACE_LIMIT_BYTES),
        )
        clean = False
        try:
            warm = [pool.submit(_ping) for _ in range(size)]
            done, pending = concurrent.futures.wait(warm, timeout=startup_timeout_s)
            if pending or any(future.exception() is not None for future in done):
                for index in queue:
                    outcomes[index] = JobOutcome("died", message="worker processes did not start")
                queue.clear()
                continue
            in_flight: dict[concurrent.futures.Future, tuple[int, float]] = {}
            last_memory_check = 0.0
            while queue or in_flight:
                while queue and len(in_flight) < size:
                    index = queue.popleft()
                    job = (fn, payloads[index], timeout_s + WORKER_DEADLINE_GRACE_S)
                    in_flight[pool.submit(_deadline_call, job)] = (index, time.monotonic())
                earliest = min(start for _, start in in_flight.values()) + timeout_s
                done, _ = concurrent.futures.wait(
                    list(in_flight),
                    timeout=max(0.0, min(POLL_S, earliest - time.monotonic())),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                broken = False
                for future in done:
                    index, start = in_flight.pop(future)
                    wall = time.monotonic() - start
                    try:
                        outcomes[index] = JobOutcome("ok", future.result(), wall_s=wall)
                    except BrokenProcessPool:
                        outcomes[index] = JobOutcome("died", message="a worker process died", wall_s=wall)
                        broken = True
                    except Exception as exc:
                        outcomes[index] = JobOutcome("error", message=f"{type(exc).__name__}: {exc}", wall_s=wall)
                if broken:  # everything still in flight went down with the pool
                    for index, start in in_flight.values():
                        outcomes[index] = JobOutcome(
                            "died", message="lost when a worker process died", wall_s=time.monotonic() - start
                        )
                    in_flight.clear()
                    break
                now = time.monotonic()
                expired = [f for f, (_, start) in in_flight.items() if now - start >= timeout_s]
                over: dict[int, int] = {}
                if memory_limit_bytes and in_flight and now - last_memory_check >= MEMORY_POLL_S:
                    last_memory_check = now
                    over = {
                        pid: rss for pid, rss in _rss_bytes(_pool_pids(pool)).items()
                        if rss > memory_limit_bytes
                    }
                if not expired and not over:
                    continue
                for future in expired:
                    index, start = in_flight.pop(future)
                    outcomes[index] = JobOutcome(
                        "timeout", message=f"no result within {timeout_s:g} s", wall_s=now - start
                    )
                if over:
                    peak = max(over.values()) / 2**30
                    for index, start in in_flight.values():
                        outcomes[index] = JobOutcome(
                            "memory",
                            message=(
                                f"a worker's resident memory reached {peak:.2f} GiB "
                                f"(limit {memory_limit_bytes / 2**30:.2f} GiB)"
                            ),
                            wall_s=now - start,
                        )
                    in_flight.clear()
                for index in sorted((i for i, _ in in_flight.values()), reverse=True):
                    queue.appendleft(index)  # innocent bystanders of a timeout run again
                in_flight.clear()
                break
            else:
                clean = True
        finally:
            if clean:
                pool.shutdown(wait=True)
            else:
                _kill_pool(pool)
    return [outcome if outcome is not None else JobOutcome("error", message="not run") for outcome in outcomes]


_LOST_CATEGORY = {"timeout": "timeout", "died": "worker_died", "memory": "memory_limit", "error": "error"}


def _lost_trial(seed: int, program: CapabilityProgram, outcome: JobOutcome) -> TrialResult:
    category = _LOST_CATEGORY.get(outcome.status, "error")
    return TrialResult(
        seed=int(seed),
        success=False,
        duration_s=float(outcome.wall_s),
        failure_reason=f"{category}: {outcome.message}",
        measurements={
            "backend_id": program.backend_id,
            "proof_class": PROOF_CLASS_SIMULATION,
            "failure_category": category,
        },
    )


def trial_workers_for(program: CapabilityProgram, workers: int) -> int:
    """Worker count for ``program``: one for programs that share an external
    planner (MoveIt's single planning scene), else ``workers``."""

    if workers < 1:
        raise ValueError("workers must be at least 1")
    return 1 if uses_shared_planner(program) else int(workers)


def _run_trials(
    manifest: EvaluatorManifest,
    program: CapabilityProgram,
    seeds: Sequence[int],
    workers: int,
    *,
    timeout_s: float,
    token: str | None = None,
) -> list[TrialResult]:
    seeds = [int(s) for s in seeds]
    if not seeds:
        return []
    manifest_json, program_json = manifest.to_json(), program.to_json()
    outcomes = _run_isolated(
        _trial_entry,
        [(manifest_json, program_json, seed, token) for seed in seeds],
        workers=trial_workers_for(program, workers),
        timeout_s=timeout_s,
        token=token,
    )
    return [
        outcome.value if outcome.status == "ok" else _lost_trial(seed, program, outcome)
        for seed, outcome in zip(seeds, outcomes)
    ]


def run_trials(
    manifest: EvaluatorManifest,
    program: CapabilityProgram,
    seeds: Sequence[int],
    *,
    workers: int = DEFAULT_WORKERS,
    trial_timeout_s: float = TRIAL_TIMEOUT_S,
) -> list[TrialResult]:
    """Run one trial per development seed, in seed order, in isolated worker
    processes (see the module doc). Held-out seeds are refused."""

    _refuse_heldout(manifest, seeds)
    return _run_trials(manifest, program, seeds, workers, timeout_s=trial_timeout_s)


# --------------------------------------------------------------------------
# Ledger and certification
# --------------------------------------------------------------------------


def evaluation_key(manifest: EvaluatorManifest, program: CapabilityProgram) -> str:
    """What makes two certifications the same evaluation (see the module doc)."""

    return sha256_of(
        {
            "capability_id": manifest.capability_id,
            "spec_sha256": manifest.spec_sha256,
            "success_predicate": canonical_predicate(manifest.success_predicate),
            "heldout_seeds": sorted(int(s) for s in manifest.heldout_seeds),
            "perturbations": {k: float(v) for k, v in sorted(manifest.perturbations.items())},
            "program_sha256": program.sha256,
        }
    )


class LedgerWriteError(RuntimeError):
    """A certification ran but its result row could not be written in time;
    its held-out seeds stay consumed by its intent row."""


@contextlib.contextmanager
def _locked(ledger_path: Path, timeout_s: float, *, refusing: bool = True) -> Iterator[None]:
    """Exclusive lock beside the ledger, waiting at most ``timeout_s``.

    On timeout, raises :class:`CertificationRefused` (``refusing``: before any
    trial) or :class:`LedgerWriteError` (after the trials)."""

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_name(ledger_path.name + ".lock")
    deadline = time.monotonic() + float(timeout_s)
    with lock_path.open("a") as handle:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    message = f"the certification ledger {ledger_path} stayed locked for {timeout_s:g} s"
                    if refusing:
                        raise CertificationRefused(message + "; nothing ran, try again") from None
                    raise LedgerWriteError(
                        message + "; the certificate's result row was not written and its held-out "
                        "seeds stay consumed"
                    ) from None
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    """Ledger rows; an unreadable row raises :class:`CertificationRefused`."""

    try:
        return read_rows(Path(ledger_path))
    except LedgerCorrupt as exc:
        raise CertificationRefused(str(exc)) from None


def consumed_heldout(ledger_path: Path, capability_id: str) -> list[tuple[frozenset[int], str]]:
    """``(held-out seeds, program sha256)`` for every certification of
    ``capability_id`` the ledger records (started or finished)."""

    seen: dict[tuple[frozenset[int], str], None] = {}
    for row in read_ledger(ledger_path):
        if row.get("capability_id") == capability_id and row.get("heldout_seeds"):
            seen[(frozenset(int(s) for s in row["heldout_seeds"]), str(row.get("program_sha256")))] = None
    return list(seen)


def recorded_heldout_seeds(ledger_path: Path, capability_id: str) -> set[int]:
    return {seed for seeds, _ in consumed_heldout(ledger_path, capability_id) for seed in seeds}


def check_heldout_space(manifest: EvaluatorManifest) -> None:
    """Refuse repeated held-out seeds and held-out seeds below
    :data:`HELDOUT_SEED_FLOOR` (development space)."""

    if len(set(manifest.heldout_seeds)) != len(tuple(manifest.heldout_seeds)):
        raise CertificationRefused("held-out seeds must be unique: a repeated seed would count one trial twice")
    low = sorted(int(s) for s in manifest.heldout_seeds if int(s) < HELDOUT_SEED_FLOOR)
    if low:
        raise CertificationRefused(
            f"held-out seeds {low[:5]}{'...' if len(low) > 5 else ''} lie below {HELDOUT_SEED_FLOOR}, "
            "in the development seed space"
        )


def consumed_overlap(rows: Sequence[Mapping[str, Any]], manifest: EvaluatorManifest) -> list[Mapping[str, Any]]:
    """Ledger rows whose held-out seeds for the manifest's capability overlap
    the manifest's held-out seeds."""

    held = {int(s) for s in manifest.heldout_seeds}
    return [
        row for row in rows
        if row.get("capability_id") == manifest.capability_id
        and held & {int(s) for s in row.get("heldout_seeds") or ()}
    ]


def describe_consumption(rows: Sequence[Mapping[str, Any]], manifest: EvaluatorManifest) -> str:
    held = {int(s) for s in manifest.heldout_seeds}
    overlap = sorted(held & {int(s) for row in rows for s in row.get("heldout_seeds") or ()})
    by_key: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_key.setdefault(str(row.get("evaluation_key")), []).append(row)
    parts = []
    for evaluation in by_key.values():
        results = [r for r in evaluation if r.get("kind", "result") == "result"]
        program = str(evaluation[0].get("program_sha256"))[:12]
        if results:
            last = results[-1]
            parts.append(
                f"program {program} certified at {last.get('issued_at')} "
                f"({last.get('successes')}/{last.get('trials')})"
            )
        else:
            parts.append(f"program {program}, started at {evaluation[-1].get('started_at')} and never finished")
    shown = f"{overlap[:5]}{'...' if len(overlap) > 5 else ''}"
    return (
        f"held-out seeds {shown} ({len(overlap)}) of {manifest.capability_id} were already consumed by "
        + "; ".join(parts)
        + "; every certification needs held-out seeds never used for this capability"
    )


def _append(ledger_path: Path, row: Mapping[str, Any]) -> None:
    append_row(ledger_path, row)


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


def failure_categories(trials: Sequence[TrialResult]) -> dict[str, int]:
    counts = Counter(
        str(t.measurements.get("failure_category", "error")) for t in trials if not t.success
    )
    return dict(sorted(counts.items()))


def certify(
    manifest: EvaluatorManifest,
    program: CapabilityProgram,
    *,
    ledger_path: Path,
    workers: int = DEFAULT_WORKERS,
    trial_timeout_s: float = TRIAL_TIMEOUT_S,
    lock_timeout_s: float = LEDGER_LOCK_TIMEOUT_S,
) -> Certificate:
    """Run every held-out seed once and issue the certificate.

    Refuses (:class:`CertificationRefused`, before any trial) when the program
    belongs to another capability, the evaluation code differs from the
    manifest's ``code_identity``, a held-out seed lies below
    :data:`HELDOUT_SEED_FLOOR`, any held-out seed was already consumed for
    this capability (by any earlier certification, finished or not), or the
    ledger stays locked for ``lock_timeout_s`` before the trials. Appends an
    ``intent`` row before the first trial and a ``result`` row
    (``evaluator_sha256, program_sha256, successes, trials, issued_at, ...``)
    after the last; if the ledger then stays locked for
    :data:`RESULT_LOCK_TIMEOUT_S`, :class:`LedgerWriteError` is raised and the
    seeds stay consumed. Development seeds are never used here.
    """

    if program.capability_id != manifest.capability_id:
        raise CertificationRefused(
            f"program is for {program.capability_id}, the evaluator for {manifest.capability_id}"
        )
    check_code_identity(manifest)
    check_heldout_space(manifest)
    ledger_path = Path(ledger_path)
    key = evaluation_key(manifest, program)
    evaluator_sha, program_sha = manifest.sha256, program.sha256
    row = {
        "capability_id": manifest.capability_id,
        "spec_sha256": manifest.spec_sha256,
        "evaluation_key": key,
        "evaluator_sha256": evaluator_sha,
        "program_sha256": program_sha,
        "backend_id": program.backend_id,
        "heldout_seeds": [int(s) for s in manifest.heldout_seeds],
        "proof_class": PROOF_CLASS_SIMULATION,
    }
    with _locked(ledger_path, lock_timeout_s):
        rows = read_ledger(ledger_path)
        consumed = consumed_overlap(rows, manifest)
        if consumed:
            raise CertificationRefused(describe_consumption(consumed, manifest))
        legacy = [
            r for r in rows
            if "heldout_seeds" not in r
            and r.get("evaluator_sha256") == evaluator_sha and r.get("program_sha256") == program_sha
        ]
        if legacy:
            raise CertificationRefused(
                f"evaluator {evaluator_sha[:12]} already certified program {program_sha[:12]}; "
                "held-out trials are not repeated"
            )
        _append(ledger_path, {**row, "kind": "intent", "started_at": utc_now_iso(),
                              "trial_timeout_s": float(trial_timeout_s)})
    token = secrets.token_hex(16)
    trials = tuple(
        _run_trials(manifest, program, manifest.heldout_seeds, workers, timeout_s=trial_timeout_s, token=token)
    )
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
    with _locked(ledger_path, max(lock_timeout_s, RESULT_LOCK_TIMEOUT_S), refusing=False):
        _append(
            ledger_path,
            {
                **row,
                "kind": "result",
                "certificate_sha256": certificate.sha256,
                "successes": certificate.successes,
                "trials": len(trials),
                "success_lower_bound": round(certificate.success_lower_bound, 6),
                "passed": certificate.passed,
                "failure_categories": failure_categories(trials),
                "issued_at": certificate.issued_at,
            },
        )
    return certificate


__all__ = [
    "ADDRESS_SPACE_LIMIT_BYTES",
    "CertificationRefused",
    "DEFAULT_PERTURBATIONS",
    "FAILURE_CATEGORIES",
    "HELDOUT_SEED_FLOOR",
    "JobOutcome",
    "LEDGER_LOCK_TIMEOUT_S",
    "LedgerWriteError",
    "MEMORY_LIMIT_BYTES",
    "TRIAL_TIMEOUT_S",
    "canonical_predicate",
    "certify",
    "check_code_identity",
    "check_heldout_space",
    "consumed_heldout",
    "consumed_overlap",
    "describe_consumption",
    "evaluation_key",
    "evaluator_code_identity",
    "failure_categories",
    "freeze_evaluator",
    "goal_satisfied",
    "heldout_block_seeds",
    "is_heldout_seed",
    "read_ledger",
    "recorded_heldout_seeds",
    "run_isolated",
    "run_trial",
    "run_trials",
    "trial_worker",
    "trial_workers_for",
]
