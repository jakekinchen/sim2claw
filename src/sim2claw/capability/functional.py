"""Functional modeling: find out what unfamiliar interface elements do.

:func:`discover` acts on every interface candidate of a lab and watches the
observable channels (the lamps), then summarizes the evidence as a
:class:`~sim2claw.capability.spec.FunctionalModel`.

What discovery may know. From the lab it reads only
``interface_candidates()`` (surface centre, normal, extent), ``tangent_axes()``
and the names / values of the boolean channels in ``observe()``; it acts only
through the :class:`SimArmDevice`, the arm's :class:`ArmKinematics` and a
:class:`MujocoPlanner` (which sees the compiled model for collision checking
only). It never reads the panel's wiring, element types, joints or geometry
types: every candidate gets the same experiments.

Experiments. For each candidate, two *series*, each run sequentially in one
fresh lab so state carries from trial to trial:

* ``press`` ``presses`` times, along ``-normal`` to :func:`press_depth_m`;
* ``slide`` along the long tangent axis, alternating ``+, -, +, -, ...``
  (``slides_per_direction`` trials each way), :data:`SLIDE_TRAVEL_M` of
  travel, engaging the element's side at :func:`press_depth_m` below its top.

Different series run in parallel ``spawn`` worker processes (the
evaluator's :func:`~sim2claw.capability.evaluator.run_isolated`), each with
a fresh lab from ``lab_factory`` and a seed derived from ``seed``. Each
series has a wall-clock limit (``series_timeout_s``, default
:data:`SERIES_TIMEOUT_S`); a series that exceeds it, exceeds the worker
memory limit or loses its worker is recorded as a failed series (every trial
failed, the reason kept) instead of stalling discovery. With ``workers=1``
series run in this process, without those limits.

Press-depth rule (:func:`press_depth_m`). Nothing says how far an unknown
element travels, so presses assume the nominal :data:`NOMINAL_PRESS_TRAVEL_M`
(6 mm, a common panel push-button stroke) and go to
:data:`PRESS_DEPTH_FRACTION` (60 %) of it: 3.6 mm, past the half-travel point
most momentary contacts switch at, with 2.4 mm of margin before a hard stop.
The candidate's extent can lower that assumption but never raise it: an
element whose extent (a radius-like half-size) is under 6 mm is assumed to
travel no more than its extent, so the depth is
``0.6 * min(6 mm, extent)``. Both lab element kinds (extents 9 and 7 mm) get
3.6 mm.

Classification (:func:`classify_channel`), per channel, over one action's
trials; failed trials (the primitive failed: no plan, a collision, an
obstruction) are inconsistent with every kind and the rules below look at
the successful trials only:

* ``momentary``: false before and after, seen true during, every trial;
* ``toggle``: after differs from before every trial, *and* the trials
  started from both states (otherwise toggling cannot be told apart from
  set / reset, and the simpler set / reset is chosen);
* ``set``: true after every trial, false before at least once;
* ``reset``: false after every trial, true before at least once;
* otherwise ``none``.

``confidence`` is the fraction of all trials (failed ones included)
consistent with the chosen kind. An element model lists its non-``none``
effects; when every channel is ``none`` it keeps a single ``none`` effect on
channel ``"*"`` (all channels) whose confidence is the fraction of trials
that succeeded and changed no channel. Evidence records every trial (before,
after, seen-true, success and the primitive's message and stages).

Proof class: simulation. Nothing here reaches hardware.
"""

from __future__ import annotations

import math
import pickle
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .lab import CAPABILITY_LAB_ID
from .planning import ArmKinematics, MujocoPlanner
from .primitives import execute_action, observable_channels
from .sim_device import SimArmDevice
from .spec import (
    PROOF_CLASS_SIMULATION,
    ActionPrimitive,
    ElementModel,
    FunctionalEffect,
    FunctionalModel,
    InterfaceCandidate,
)

NOMINAL_PRESS_TRAVEL_M = 0.006
PRESS_DEPTH_FRACTION = 0.6
SLIDE_TRAVEL_M = 0.012
# Wall-clock limit of one series in a worker process (a series takes seconds).
SERIES_TIMEOUT_S = 300.0
ALL_CHANNELS = "*"
EFFECT_KINDS = ("momentary", "toggle", "set", "reset", "none")

LabFactory = Callable[[], Any]


def press_depth_m(candidate: InterfaceCandidate) -> float:
    """Press depth for an unknown element (see the module doc's rule)."""

    extent = float(candidate.extent_m)
    travel = NOMINAL_PRESS_TRAVEL_M
    if math.isfinite(extent) and 0.0 < extent < travel:
        travel = extent
    return PRESS_DEPTH_FRACTION * travel


def press_action(candidate: InterfaceCandidate) -> ActionPrimitive:
    normal = np.asarray(candidate.normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    return ActionPrimitive(
        kind="press",
        direction=tuple(float(v) for v in -normal),
        depth_m=press_depth_m(candidate),
    )


def slide_action(candidate: InterfaceCandidate, direction: Sequence[float]) -> ActionPrimitive:
    return ActionPrimitive(
        kind="slide",
        direction=tuple(float(v) for v in direction),
        depth_m=press_depth_m(candidate),
        travel_m=SLIDE_TRAVEL_M,
    )


def _action_json(action: ActionPrimitive) -> dict[str, Any]:
    return {
        "kind": action.kind,
        "direction": list(action.direction),
        "depth_m": action.depth_m,
        "travel_m": action.travel_m,
        "hold_s": action.hold_s,
    }


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesTask:
    """One (candidate, action family) series, picklable for a spawn worker."""

    index: int
    element_id: str
    family: str  # "press" or "slide"
    seed: int
    trials: int
    lab_factory: LabFactory


_STAGE_EVIDENCE_KEYS = (
    "name",
    "motion",
    "planned",
    "executed",
    "status",
    "tool_error_m",
    "message",
    "corrections",
    "max_tracking_error_rad",
    "sim_s",
)
# Wall-clock timings vary run to run, so they go to the DiscoveryReport and
# never into the (hashed) functional model.
_STAGE_TIMING_KEYS = ("wall_s", "solve_wall_s", "plan_wall_s", "execute_wall_s")


def _summarize_stage(stage: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(evidence, timing)`` for one stage record: deterministic fields and
    wall-clock timings, kept apart."""

    summary = {key: stage[key] for key in _STAGE_EVIDENCE_KEYS if key in stage}
    if "seen_true" in stage:
        summary["seen_true"] = dict(stage["seen_true"])
    if "slide_roll" in stage:
        summary["slide_roll_aligned"] = bool(stage["slide_roll"].get("aligned"))
    timing = {"name": stage.get("name")}
    timing.update({key: stage[key] for key in _STAGE_TIMING_KEYS if key in stage})
    return summary, timing


def run_series(task: SeriesTask) -> dict[str, Any]:
    """Run one series in a fresh lab (worker entry point; top level so it pickles)."""

    started = time.perf_counter()
    trials: list[dict[str, Any]] = []
    try:
        lab = task.lab_factory()
        device = SimArmDevice(lab)
        kinematics = ArmKinematics(lab.model, lab.arm)
        planner = MujocoPlanner(lab.model, arms=(lab.arm,), seed=task.seed)
        long_axis = np.asarray(lab.tangent_axes()[0], dtype=float)
        for trial in range(task.trials):
            candidate = _candidate(lab, task.element_id)
            if task.family == "press":
                sign = 0
                action = press_action(candidate)
            else:
                sign = 1 if trial % 2 == 0 else -1
                action = slide_action(candidate, sign * long_axis)
            outcome = execute_action(
                device, planner, kinematics, candidate, action, seed=task.seed + trial
            )
            stages = [_summarize_stage(stage) for stage in outcome.stages]
            trials.append(
                {
                    "trial": trial,
                    "family": task.family,
                    "direction_sign": sign,
                    "action": _action_json(action),
                    "candidate_position": list(candidate.position),
                    "success": outcome.success,
                    "message": outcome.message,
                    "before": dict(outcome.channels_before),
                    "after": dict(outcome.channels_after),
                    "seen_true": dict(outcome.channels_seen_true),
                    "disallowed_contacts": list(outcome.disallowed_contacts),
                    "stages": [evidence for evidence, _ in stages],
                    "sim_s": outcome.sim_time_s,
                    "timing": {
                        "trial": trial,
                        "wall_s": outcome.wall_time_s,
                        "stages": [timing for _, timing in stages],
                    },
                }
            )
        error = None
    except Exception as exc:  # recorded as evidence; the series' remaining trials fail
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"
    return {
        "index": task.index,
        "element_id": task.element_id,
        "family": task.family,
        "seed": task.seed,
        "trials": trials,
        "error": error,
        "wall_s": time.perf_counter() - started,
    }


def _candidate(lab: Any, element_id: str) -> InterfaceCandidate:
    for candidate in lab.interface_candidates():
        if candidate.element_id == element_id:
            return candidate
    raise KeyError(f"lab has no interface candidate {element_id!r}")


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


def _consistent(kind: str, trial: Mapping[str, Any], channel: str) -> bool:
    if not trial.get("success") or trial.get("disallowed_contacts"):
        return False
    before = bool(trial["before"].get(channel, False))
    after = bool(trial["after"].get(channel, False))
    seen = bool(trial["seen_true"].get(channel, False))
    if kind == "momentary":
        return not before and not after and seen
    if kind == "toggle":
        return after != before
    if kind == "set":
        return after
    if kind == "reset":
        return not after
    if kind == "none":
        return after == before and not (seen and not before)
    raise ValueError(f"unknown effect kind {kind!r}")


def classify_channel(trials: Sequence[Mapping[str, Any]], channel: str) -> tuple[str, float]:
    """``(kind, confidence)`` of one channel over one action's trials (module doc)."""

    if not trials:
        return "none", 0.0
    good = [t for t in trials if t.get("success")]
    kind = "none"
    if good:
        befores = {bool(t["before"].get(channel, False)) for t in good}
        if all(_consistent("momentary", t, channel) for t in good):
            kind = "momentary"
        elif all(_consistent("toggle", t, channel) for t in good) and befores == {True, False}:
            kind = "toggle"
        elif all(_consistent("set", t, channel) for t in good) and False in befores:
            kind = "set"
        elif all(_consistent("reset", t, channel) for t in good) and True in befores:
            kind = "reset"
    confidence = sum(_consistent(kind, t, channel) for t in trials) / len(trials)
    return kind, float(confidence)


def effects_for(
    trials: Sequence[Mapping[str, Any]], channels: Sequence[str]
) -> tuple[FunctionalEffect, ...]:
    """Non-``none`` effects, or one ``none`` effect on ``"*"`` (module doc)."""

    effects = []
    for channel in channels:
        kind, confidence = classify_channel(trials, channel)
        if kind != "none":
            effects.append(FunctionalEffect(channel, kind, confidence, len(trials)))
    if effects:
        return tuple(effects)
    unchanged = sum(
        all(_consistent("none", t, channel) for channel in channels) for t in trials
    )
    confidence = unchanged / len(trials) if trials else 0.0
    return (FunctionalEffect(ALL_CHANNELS, "none", float(confidence), len(trials)),)


def _trial_evidence(trial: Mapping[str, Any], element_id: str) -> dict[str, Any]:
    evidence = {
        "element_id": element_id,
        "trial": trial["trial"],
        "success": bool(trial["success"]),
        "message": trial["message"],
        "before": dict(trial["before"]),
        "after": dict(trial["after"]),
        "seen_true": dict(trial["seen_true"]),
        "disallowed_contacts": list(trial["disallowed_contacts"]),
        "candidate_position": list(trial["candidate_position"]),
        "stages": list(trial["stages"]),
        "sim_s": trial["sim_s"],
    }
    if "error" in trial:
        evidence["error"] = trial["error"]
    if not trial["success"]:
        evidence["inconsistent_because"] = f"primitive failed: {trial['message']}"
    elif trial["disallowed_contacts"]:
        evidence["inconsistent_because"] = (
            f"disallowed contact during the trial: {list(trial['disallowed_contacts'])}"
        )
    return evidence


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------


def series_seeds(seed: int, count: int) -> list[int]:
    """Deterministic per-series seeds derived from ``seed``."""

    children = np.random.SeedSequence(int(seed)).spawn(count)
    return [int(child.generate_state(1)[0] % (2**31 - 1)) for child in children]


@dataclass(frozen=True)
class DiscoveryReport:
    """Wall-clock facts about one discovery run (kept out of the model, whose
    hash must not depend on timing).

    ``series`` has one entry per (candidate, action family) series:
    ``element_id``, ``family``, ``seed``, ``wall_s``, ``error`` and
    ``trials`` (each ``{"trial", "wall_s", "stages": [per-stage wall
    timings]}``).
    """

    wall_time_s: float
    workers: int
    series: tuple[Mapping[str, Any], ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "wall_time_s": self.wall_time_s,
            "workers": self.workers,
            "series": [dict(item) for item in self.series],
        }


def discover(
    lab_factory: LabFactory,
    *,
    seed: int = 0,
    presses: int = 3,
    slides_per_direction: int = 2,
    workers: int = 4,
    series_timeout_s: float = SERIES_TIMEOUT_S,
) -> FunctionalModel:
    """Act on every candidate and build a functional model (module doc).

    ``lab_factory`` returns a fresh lab (a :class:`CapabilityLab` or anything
    with the same candidate / observation / device interface). With
    ``workers > 1`` it must pickle (a top-level function, a class or a
    ``functools.partial`` of one), since series run in spawn worker
    processes; ``workers=1`` runs every series in this process. The model
    holds no wall-clock data, so the same lab and seed give the same model
    content (and, with equal ``created_at``, the same ``sha256``);
    :func:`discover_with_report` also returns the timings.
    """

    return discover_with_report(
        lab_factory,
        seed=seed,
        presses=presses,
        slides_per_direction=slides_per_direction,
        workers=workers,
        series_timeout_s=series_timeout_s,
    )[0]


def discover_with_report(
    lab_factory: LabFactory,
    *,
    seed: int = 0,
    presses: int = 3,
    slides_per_direction: int = 2,
    workers: int = 4,
    series_timeout_s: float = SERIES_TIMEOUT_S,
) -> tuple[FunctionalModel, DiscoveryReport]:
    """:func:`discover`, plus a :class:`DiscoveryReport` of wall-clock timings."""

    started = time.perf_counter()
    if presses < 1 or slides_per_direction < 1:
        raise ValueError("presses and slides_per_direction must be at least 1")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if not (math.isfinite(series_timeout_s) and series_timeout_s > 0):
        raise ValueError("series_timeout_s must be finite and positive")
    probe = lab_factory()
    candidates = tuple(probe.interface_candidates())
    channels = tuple(observable_channels(probe.observe()))
    workcell_id = str(getattr(probe, "workcell_id", None) or CAPABILITY_LAB_ID)
    long_axis = np.asarray(probe.tangent_axes()[0], dtype=float)
    del probe

    plan = [(candidate, family) for candidate in candidates for family in ("press", "slide")]
    seeds = series_seeds(seed, len(plan))
    tasks = [
        SeriesTask(
            index=index,
            element_id=candidate.element_id,
            family=family,
            seed=seeds[index],
            trials=presses if family == "press" else 2 * slides_per_direction,
            lab_factory=lab_factory,
        )
        for index, (candidate, family) in enumerate(plan)
    ]
    pool_size = min(workers, len(tasks))
    if pool_size > 1:
        try:
            pickle.dumps(lab_factory)
        except Exception as exc:
            raise TypeError(
                "lab_factory must be picklable to run series in worker processes "
                "(use a top-level function, a class or functools.partial); "
                f"or pass workers=1: {exc}"
            ) from None
        from .evaluator import run_isolated  # the evaluator imports this module

        outcomes = run_isolated(run_series, tasks, workers=pool_size, timeout_s=float(series_timeout_s))
        results = [
            outcome.value if outcome.status == "ok" else _lost_series(task, outcome.status, outcome.message, outcome.wall_s)
            for task, outcome in zip(tasks, outcomes)
        ]
    else:
        results = [run_series(task) for task in tasks]
    results.sort(key=lambda result: result["index"])

    elements: list[ElementModel] = []
    for (candidate, family), task, result in zip(plan, tasks, results):
        trials = list(result["trials"])
        if result["error"] is not None:
            for trial in range(len(trials), task.trials):
                trials.append(_failed_trial(trial, family, result["error"]))
        if family == "press":
            groups = [(press_action(candidate), trials)]
        else:
            groups = [
                (
                    slide_action(candidate, sign * long_axis),
                    [t for t in trials if t["direction_sign"] == sign],
                )
                for sign in (1, -1)
            ]
        for action, group in groups:
            elements.append(
                ElementModel(
                    candidate=candidate,
                    action=action,
                    effects=effects_for(group, channels),
                    evidence=tuple(_trial_evidence(t, candidate.element_id) for t in group),
                )
            )
    model = FunctionalModel(
        model_id=f"functional_{workcell_id}_seed{seed}",
        workcell_id=workcell_id,
        observable_channels=channels,
        elements=tuple(elements),
        proof_class=PROOF_CLASS_SIMULATION,
    )
    report = DiscoveryReport(
        wall_time_s=time.perf_counter() - started,
        workers=pool_size,
        series=tuple(
            {
                "element_id": result["element_id"],
                "family": result["family"],
                "seed": result["seed"],
                "wall_s": result["wall_s"],
                "error": result["error"],
                "trials": [trial["timing"] for trial in result["trials"]],
            }
            for result in results
        ),
    )
    return model, report


def _lost_series(task: SeriesTask, status: str, message: str, wall_s: float) -> dict[str, Any]:
    """A series whose worker gave no result (timeout, memory, died, error)."""

    return {
        "index": task.index,
        "element_id": task.element_id,
        "family": task.family,
        "seed": task.seed,
        "trials": [],
        "error": f"series {status}: {message}",
        "wall_s": float(wall_s),
    }


def _failed_trial(trial: int, family: str, error: str) -> dict[str, Any]:
    return {
        "trial": trial,
        "family": family,
        "direction_sign": 0 if family == "press" else (1 if trial % 2 == 0 else -1),
        "candidate_position": [],
        "success": False,
        "message": f"series raised before this trial: {error.splitlines()[0]}",
        "before": {},
        "after": {},
        "seen_true": {},
        "disallowed_contacts": [],
        "stages": [],
        "sim_s": 0.0,
        "timing": {"trial": trial, "wall_s": 0.0, "stages": []},
        "error": error,
    }


__all__ = [
    "ALL_CHANNELS",
    "EFFECT_KINDS",
    "NOMINAL_PRESS_TRAVEL_M",
    "PRESS_DEPTH_FRACTION",
    "SERIES_TIMEOUT_S",
    "SLIDE_TRAVEL_M",
    "DiscoveryReport",
    "SeriesTask",
    "classify_channel",
    "discover",
    "discover_with_report",
    "effects_for",
    "press_action",
    "press_depth_m",
    "run_series",
    "series_seeds",
    "slide_action",
]
