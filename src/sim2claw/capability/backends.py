"""Capability backends: the escalation ladder the compiler climbs.

A backend turns a :class:`~sim2claw.capability.spec.CapabilitySpec` plus a
:class:`~sim2claw.capability.spec.FunctionalModel` (from discovery) into a
re-executable :class:`~sim2claw.capability.spec.CapabilityProgram`, and runs
such a program once on a device. The compiler tries them cheapest first:

1. :class:`ClassicalBackend` ``("mujoco")`` -- explicit steps executed with
   :func:`~sim2claw.capability.primitives.execute_action` and the seeded
   MuJoCo planner (deterministic per seed).
2. :class:`ClassicalBackend` ``("moveit")`` -- the same steps planned through
   the MoveIt 2 bridge; available only while a bridge for the capability
   lab answers (:meth:`MoveItPlanner.available`). MoveIt/OMPL plans are not
   deterministic.
3. :class:`AgentProgramBackend` -- a small Python program ``run(api)``,
   supplied (for example by an agent) or synthesized by template from the
   functional model.
4. :class:`LearnedPolicyBackend` (VLA policies) and :class:`RLBackend` --
   placeholders that report why they cannot run unless a checkpoint is
   configured, so the ladder records why it did not escalate further.

Goal resolution (:func:`resolve_goal`) is shared: it picks the element and
action from the functional model and emits JSON steps::

    {"op": "actuate", "element_id": ..., "action": <ActionPrimitive JSON>,
     "candidate": <InterfaceCandidate JSON>, "effect": {...},
     "when": {"channel": ..., "equals": ...} | null}
    {"op": "verify", "kind": ..., "channel": ..., "equals": ...}

``when`` makes an actuation conditional on the channel's value at run time
(a toggle is pressed only when the channel reads the wrong value).

Re-planning at invocation. A step's ``candidate`` is where discovery found the
element. At run time the element is perceived again
(``lab.interface_candidates()``, matched by ``element_id``) and the action is
planned against that live candidate, so a shifted panel or a switch left at
another position is handled; a perceived element more than
:data:`MAX_CANDIDATE_DRIFT_M` from the compiled one fails the step instead of
acting on what may be a different element. The classical program's
``constraints`` are the compile-time constraint stages
(:func:`~sim2claw.capability.constraints.stages_for`) for the compiled
candidates, kept for inspection; :func:`execute_action` re-derives them from
the live candidate.

Agent programs: trust boundary, not a sandbox. :class:`AgentProgramBackend`
runs program source with ``exec`` in a namespace whose ``__builtins__`` is the
small allow-list :data:`AGENT_BUILTINS` (no ``import``, ``open``, ``eval``,
``exec``, ``getattr``, ``print``...), after an AST check that admits only an
allow-list of syntax (no ``match``, ``class``, ``async``, ``with``, ``yield``,
``global``, ``import``, bare ``except``...) and rejects names, attributes,
parameters, keyword arguments and exception bindings starting with ``_``,
frame and code introspection attributes, ``str.format`` / ``format_map``
(their fields read attributes by name) and string constants containing
``__``. The program's only handle on the world is :class:`AgentAPI`
(``observe``, ``actuate``, ``wait``), with per-run budgets on actuations and
waiting that the program cannot catch. This stops honest mistakes in local,
reviewed programs; it is NOT a security sandbox: CPython offers no in-process
isolation and a determined program can still find a way out. Time and memory
are bounded outside this module: the evaluator runs every trial in a worker
process with a wall-clock timeout and a memory watchdog, and the executor
runs agent programs in a child process the same way. Run only programs whose
source has been reviewed; the source is part of the program body, so its
SHA-256 is bound into the certificate and the publication.

Authority: simulation tier only. Nothing here opens a camera or serial port
or commands physical motion.
"""

from __future__ import annotations

import ast
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from .constraints import stages_for
from .functional import press_action, slide_action
from .planning import PLANNER_ID as MUJOCO_PLANNER_ID
from .planning import ArmKinematics, MujocoPlanner
from .primitives import execute_action, observable_channels
from .spec import (
    ActionPrimitive,
    CapabilityProgram,
    CapabilitySpec,
    ElementModel,
    FunctionalEffect,
    FunctionalModel,
    InterfaceCandidate,
)

GOAL_KINDS = ("observable_equals", "observable_pulse")
MOVEIT_PLANNER_ID = "moveit2_ompl_v1"
DEFAULT_MOVEIT_URL = "http://127.0.0.1:8765"
DEFAULT_ARM = "left"
MAX_CANDIDATE_DRIFT_M = 0.03
AGENT_TEMPLATE_ID = "retry_until_goal_v1"
AGENT_TEMPLATE_ATTEMPTS = 3
AGENT_MAX_ACTUATIONS = 10
AGENT_MAX_WAIT_S = 10.0
AGENT_MAX_SOURCE_CHARS = 20_000


class GoalResolutionError(ValueError):
    """The functional model cannot express the goal."""


class AgentProgramError(ValueError):
    """Agent program source failed validation."""


class AgentBudgetExceeded(BaseException):
    """An agent program exceeded its actuation or wait budget.

    Derives from ``BaseException`` so a program's ``except RuntimeError`` /
    ``except ValueError`` cannot swallow it (bare ``except:`` is rejected by
    :func:`validate_agent_source` and ``BaseException`` is not an allowed
    builtin); the session also remembers the breach, so the run fails even
    if the exception were swallowed."""


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------


def action_to_json(action: ActionPrimitive) -> dict[str, Any]:
    return {
        "kind": action.kind,
        "direction": [float(v) for v in action.direction],
        "depth_m": float(action.depth_m),
        "travel_m": float(action.travel_m),
        "hold_s": float(action.hold_s),
    }


def action_from_json(payload: Mapping[str, Any]) -> ActionPrimitive:
    return ActionPrimitive(
        kind=str(payload["kind"]),
        direction=tuple(float(v) for v in payload["direction"]),
        depth_m=float(payload.get("depth_m", 0.0)),
        travel_m=float(payload.get("travel_m", 0.0)),
        hold_s=float(payload.get("hold_s", 0.3)),
    )


def candidate_to_json(candidate: InterfaceCandidate) -> dict[str, Any]:
    return {
        "element_id": candidate.element_id,
        "position": [float(v) for v in candidate.position],
        "normal": [float(v) for v in candidate.normal],
        "extent_m": float(candidate.extent_m),
        "source": candidate.source,
    }


def candidate_from_json(payload: Mapping[str, Any]) -> InterfaceCandidate:
    return InterfaceCandidate(
        element_id=str(payload["element_id"]),
        position=tuple(float(v) for v in payload["position"]),
        normal=tuple(float(v) for v in payload["normal"]),
        extent_m=float(payload["extent_m"]),
        source=str(payload.get("source", "perception")),
    )


def observation_json(observation: Mapping[str, Any]) -> dict[str, Any]:
    """A device observation as JSON-ready data (``JointState`` via ``to_json``)."""

    out: dict[str, Any] = {}
    for key, value in observation.items():
        if hasattr(value, "to_json"):
            out[str(key)] = value.to_json()
        elif isinstance(value, (bool, np.bool_)):
            out[str(key)] = bool(value)
        elif isinstance(value, (np.integer, np.floating)):
            out[str(key)] = value.item()
        elif value is None or isinstance(value, (int, float, str)):
            out[str(key)] = value
        else:
            out[str(key)] = repr(value)
    return out


# --------------------------------------------------------------------------
# Goal resolution
# --------------------------------------------------------------------------


def _ranked(
    options: Sequence[tuple[int, ElementModel, FunctionalEffect]],
) -> tuple[int, ElementModel, FunctionalEffect]:
    """Most confident, then best supported, then first in the model."""

    return sorted(
        options,
        key=lambda item: (-item[2].confidence, -item[2].trials, item[1].candidate.element_id, item[0]),
    )[0]


def _actuate_step(
    element: ElementModel, effect: FunctionalEffect, when: Mapping[str, Any] | None
) -> dict[str, Any]:
    return {
        "op": "actuate",
        "element_id": element.candidate.element_id,
        "action": action_to_json(element.action),
        "candidate": candidate_to_json(element.candidate),
        "effect": {
            "channel": effect.channel,
            "kind": effect.kind,
            "confidence": float(effect.confidence),
            "trials": int(effect.trials),
        },
        "when": None if when is None else dict(when),
    }


def resolve_goal(goal: Mapping[str, Any], model: FunctionalModel) -> list[dict[str, Any]]:
    """Steps that achieve ``goal`` with the elements of ``model``.

    ``observable_equals`` true: an element whose effect is ``set``
    (unconditional), else ``toggle`` (only when the channel reads false), else
    fail; false: ``reset``, else ``toggle`` (only when it reads true), else
    fail. ``observable_pulse``: ``momentary``, else ``toggle`` (only when the
    channel reads false), else ``set``. Among elements with the same effect
    kind the most confident (then best-supported) one wins. Raises
    :class:`GoalResolutionError` with the reason when the model cannot
    express the goal.
    """

    kind = goal.get("kind")
    if kind not in GOAL_KINDS:
        raise GoalResolutionError(f"unsupported goal kind {kind!r}; supported: {list(GOAL_KINDS)}")
    channel = goal.get("channel")
    if not isinstance(channel, str) or not channel:
        raise GoalResolutionError("the goal needs a non-empty 'channel'")
    if channel not in model.observable_channels:
        raise GoalResolutionError(
            f"channel {channel!r} is not an observable channel of functional model "
            f"{model.model_id} (observable: {list(model.observable_channels)})"
        )
    by_kind: dict[str, list[tuple[int, ElementModel, FunctionalEffect]]] = {}
    index = 0
    for element in model.elements:
        for effect in element.effects:
            if effect.channel == channel and effect.kind != "none" and effect.confidence > 0.0:
                by_kind.setdefault(effect.kind, []).append((index, element, effect))
            index += 1
    known = sorted(by_kind) or ["none"]

    def step(effect_kind: str, when: Mapping[str, Any] | None) -> dict[str, Any]:
        _, element, effect = _ranked(by_kind[effect_kind])
        return _actuate_step(element, effect, when)

    if kind == "observable_equals":
        value = goal.get("value")
        if not isinstance(value, bool):
            raise GoalResolutionError("an observable_equals goal needs a boolean 'value'")
        if value:
            if "set" in by_kind:
                actuate = step("set", None)
            elif "toggle" in by_kind:
                actuate = step("toggle", {"channel": channel, "equals": False})
            elif "momentary" in by_kind:
                raise GoalResolutionError(
                    f"momentary effects cannot hold a state: {channel} reads true only "
                    "while its element is actuated, and no element sets or toggles it"
                )
            else:
                raise GoalResolutionError(
                    f"no element is known to make {channel} read true "
                    f"(needs a set or toggle effect; the model shows {known})"
                )
        else:
            if "reset" in by_kind:
                actuate = step("reset", None)
            elif "toggle" in by_kind:
                actuate = step("toggle", {"channel": channel, "equals": True})
            else:
                raise GoalResolutionError(
                    f"no element is known to make {channel} read false "
                    f"(needs a reset or toggle effect; the model shows {known})"
                )
        verify = {"op": "verify", "kind": kind, "channel": channel, "equals": value}
    else:
        if "momentary" in by_kind:
            actuate = step("momentary", None)
        elif "toggle" in by_kind:
            actuate = step("toggle", {"channel": channel, "equals": False})
        elif "set" in by_kind:
            actuate = step("set", None)
        else:
            raise GoalResolutionError(
                f"no element is known to make {channel} read true at all "
                f"(needs a momentary, toggle or set effect; the model shows {known})"
            )
        verify = {"op": "verify", "kind": kind, "channel": channel, "equals": True}
    return [actuate, verify]


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    """One execution of a program on a device.

    ``success`` is the backend's own verdict (every step ran, its verify step
    held, no disallowed contact); the evaluator judges the goal separately
    from the observations. ``observations_*`` are JSON-ready (joint state via
    ``to_json``). ``channels_seen_true`` is true for a channel that read true
    during any actuation's contact phase. ``steps`` has one record per step
    or program action.
    """

    success: bool
    message: str
    observations_before: Mapping[str, Any]
    observations_after: Mapping[str, Any]
    channels_seen_true: Mapping[str, bool]
    disallowed_contacts: tuple[str, ...] = ()
    steps: tuple[Mapping[str, Any], ...] = ()

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["disallowed_contacts"] = list(self.disallowed_contacts)
        payload["steps"] = [dict(step) for step in self.steps]
        return payload


def _live_candidate(lab: Any, element_id: str, compiled: InterfaceCandidate | None) -> InterfaceCandidate:
    """The element as perceived now (see the module doc); raises ``LookupError``."""

    perceive = getattr(lab, "interface_candidates", None)
    if perceive is None:
        if compiled is None:
            raise LookupError(f"no perception and no compiled candidate for {element_id}")
        return compiled
    for candidate in perceive():
        if candidate.element_id == element_id:
            if compiled is not None:
                drift = float(np.linalg.norm(np.subtract(candidate.position, compiled.position)))
                if drift > MAX_CANDIDATE_DRIFT_M:
                    raise LookupError(
                        f"perceived {element_id} is {drift * 1000:.1f} mm from where the "
                        f"functional model found it (limit {MAX_CANDIDATE_DRIFT_M * 1000:.0f} mm); "
                        "rediscover and recompile"
                    )
            return candidate
    raise LookupError(f"element {element_id} is not among the perceived interface candidates")


class _Actuator:
    """Runs actuations on one device and accumulates what they saw."""

    def __init__(self, device: Any, planner: Any, kinematics: ArmKinematics, lab: Any, seed: int) -> None:
        self.device = device
        self.planner = planner
        self.kinematics = kinematics
        self.lab = lab
        self.seed = int(seed)
        observation = device.observe()
        self.before = observation_json(observation)
        self.seen: dict[str, bool] = dict.fromkeys(observable_channels(observation), False)
        self.contacts: list[str] = []
        self.records: list[dict[str, Any]] = []
        self.actuations = 0

    def channels(self) -> dict[str, bool]:
        return observable_channels(self.device.observe())

    def actuate(
        self,
        element_id: str,
        action_for: Any,
        compiled: InterfaceCandidate | None,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """Perceive the element, build its action (``action_for(candidate)``) and run it."""

        started = time.perf_counter()
        index = self.actuations
        self.actuations += 1
        try:
            candidate = _live_candidate(self.lab, element_id, compiled)
            action = action_for(candidate)
        except (LookupError, ValueError) as exc:
            record.update({"success": False, "message": str(exc)})
            self.records.append(record)
            return {"success": False, "message": str(exc), "before": self.channels(),
                    "after": self.channels(), "seen_true": {}}
        outcome = execute_action(
            self.device, self.planner, self.kinematics, candidate, action, seed=self.seed + index
        )
        for channel, value in outcome.channels_seen_true.items():
            self.seen[channel] = self.seen.get(channel, False) or bool(value)
        self.contacts.extend(outcome.disallowed_contacts)
        record.update(
            {
                "success": outcome.success,
                "message": outcome.message,
                "candidate_position": [float(v) for v in candidate.position],
                "channels_before": dict(outcome.channels_before),
                "channels_after": dict(outcome.channels_after),
                "seen_true": dict(outcome.channels_seen_true),
                "disallowed_contacts": list(outcome.disallowed_contacts),
                "sim_s": outcome.sim_time_s,
                "wall_s": time.perf_counter() - started,
            }
        )
        self.records.append(record)
        return {
            "success": outcome.success,
            "message": outcome.message,
            "before": dict(outcome.channels_before),
            "after": dict(outcome.channels_after),
            "seen_true": dict(outcome.channels_seen_true),
        }

    def result(self, failure: str, success_message: str) -> RunResult:
        contacts = tuple(dict.fromkeys(self.contacts))
        if not failure and contacts:
            failure = f"disallowed contact during the run: {list(contacts)}"
        return RunResult(
            success=not failure,
            message=failure or success_message,
            observations_before=self.before,
            observations_after=observation_json(self.device.observe()),
            channels_seen_true=dict(self.seen),
            disallowed_contacts=contacts,
            steps=tuple(self.records),
        )


def _verify_holds(step: Mapping[str, Any], channels: Mapping[str, bool], seen: Mapping[str, bool]) -> bool:
    channel = step["channel"]
    if step.get("kind") == "observable_pulse":
        return bool(seen.get(channel)) or bool(channels.get(channel))
    return channel in channels and channels[channel] == bool(step["equals"])


def execute_steps(
    steps: Sequence[Mapping[str, Any]],
    device: Any,
    planner: Any,
    kinematics: ArmKinematics,
    lab: Any,
    *,
    seed: int = 0,
) -> RunResult:
    """Run classical steps in order; stop at the first failed step."""

    run = _Actuator(device, planner, kinematics, lab, seed)
    failure = ""
    for index, step in enumerate(steps):
        op = step.get("op")
        if op == "actuate":
            element_id = str(step["element_id"])
            record: dict[str, Any] = {"index": index, "op": op, "element_id": element_id}
            when = step.get("when")
            if when is not None:
                current = run.channels().get(when["channel"])
                if current != bool(when["equals"]):
                    record.update({"skipped": True, "reason": f"{when['channel']} reads {current}"})
                    run.records.append(record)
                    continue
            action = action_from_json(step["action"])
            outcome = run.actuate(
                element_id, lambda _candidate: action, candidate_from_json(step["candidate"]), record
            )
            if not outcome["success"]:
                failure = f"step {index} actuate {element_id} failed: {outcome['message']}"
                break
        elif op == "verify":
            channels = run.channels()
            held = _verify_holds(step, channels, run.seen)
            run.records.append(
                {"index": index, "op": op, "channel": step.get("channel"), "held": held,
                 "reads": channels.get(step.get("channel"))}
            )
            if not held:
                failure = (
                    f"verify failed: {step.get('channel')} reads {channels.get(step.get('channel'))}, "
                    f"wanted {step.get('equals')} ({step.get('kind')})"
                )
                break
        else:
            failure = f"step {index} has unknown op {op!r}"
            break
    return run.result(failure, f"completed {len(steps)} steps")


# --------------------------------------------------------------------------
# Backend protocol
# --------------------------------------------------------------------------


@runtime_checkable
class Backend(Protocol):
    """One rung of the ladder.

    ``backend_id`` goes into the program and certificate; ``name`` labels the
    rung in compile reports (two classical rungs share a ``backend_id``).
    ``build`` returns None when the backend cannot express the goal;
    ``try_build`` also returns the reason.
    """

    backend_id: str
    name: str

    def available(self) -> tuple[bool, str]: ...

    def try_build(
        self, spec: CapabilitySpec, model: FunctionalModel
    ) -> tuple[CapabilityProgram | None, str]: ...

    def build(self, spec: CapabilitySpec, model: FunctionalModel) -> CapabilityProgram | None: ...

    def make_planner(self, lab: Any, seed: int) -> Any: ...

    def run(
        self,
        program: CapabilityProgram,
        device: Any,
        planner: Any,
        kinematics: ArmKinematics,
        lab: Any,
        *,
        seed: int = 0,
    ) -> RunResult: ...


class _BackendBase:
    backend_id = ""
    name = ""

    def try_build(
        self, spec: CapabilitySpec, model: FunctionalModel
    ) -> tuple[CapabilityProgram | None, str]:
        raise NotImplementedError

    def build(self, spec: CapabilitySpec, model: FunctionalModel) -> CapabilityProgram | None:
        return self.try_build(spec, model)[0]

    def _check_program(self, program: CapabilityProgram) -> None:
        if program.backend_id != self.backend_id:
            raise ValueError(f"{self.name} cannot run a {program.backend_id!r} program")


def _mujoco_planner(lab: Any, seed: int) -> MujocoPlanner:
    return MujocoPlanner(lab.model, arms=(lab.arm,), seed=int(seed))


# --------------------------------------------------------------------------
# Classical planning
# --------------------------------------------------------------------------


class ClassicalBackend(_BackendBase):
    """Explicit steps from :func:`resolve_goal`, run with :func:`execute_action`.

    ``planner="mujoco"`` plans with the seeded :class:`MujocoPlanner`;
    ``planner="moveit"`` with :class:`MoveItPlanner` through the loopback
    bridge at ``moveit_url`` (nondeterministic; available only while a bridge
    for the capability lab's tool site answers).
    """

    backend_id = "classical"

    def __init__(self, planner: str = "mujoco", *, moveit_url: str = DEFAULT_MOVEIT_URL, arm: str = DEFAULT_ARM) -> None:
        if planner not in ("mujoco", "moveit"):
            raise ValueError("planner must be 'mujoco' or 'moveit'")
        self.planner = planner
        self.planner_id = MUJOCO_PLANNER_ID if planner == "mujoco" else MOVEIT_PLANNER_ID
        self.moveit_url = moveit_url
        self.arm = arm
        self.name = f"classical[{planner}]"

    def available(self) -> tuple[bool, str]:
        if self.planner == "mujoco":
            return True, f"in-process MuJoCo planner {MUJOCO_PLANNER_ID} (seeded, deterministic)"
        try:
            from .planning.moveit_planner import MoveItPlanner
        except ImportError as exc:  # the ROS-side client is optional
            return False, f"the MoveIt planner client is not installed: {exc}"
        probe = MoveItPlanner(
            self.moveit_url, arm=self.arm, tool_site=f"{self.arm}_press_tip",
            timeout_s=2.0, planning_time_s=1.0,
        )
        if probe.available():
            return True, (
                f"MoveIt 2 bridge at {self.moveit_url} plans for {self.arm}_press_tip "
                "(OMPL plans are not deterministic)"
            )
        return False, (
            f"no MoveIt 2 bridge for the capability lab answers at {self.moveit_url} "
            "(start ros2/launch_moveit.sh --workcell lab to enable this rung)"
        )

    def try_build(
        self, spec: CapabilitySpec, model: FunctionalModel
    ) -> tuple[CapabilityProgram | None, str]:
        try:
            steps = resolve_goal(spec.goal, model)
            constraints = [
                [stage.to_json() for stage in stages_for(
                    candidate_from_json(step["candidate"]), action_from_json(step["action"])
                )]
                for step in steps
                if step["op"] == "actuate"
            ]
        except (GoalResolutionError, ValueError) as exc:
            return None, str(exc)
        program = CapabilityProgram(
            capability_id=spec.capability_id,
            backend_id=self.backend_id,
            body={
                "steps": steps,
                "planner": self.planner_id,
                "constraints": constraints,
                "arm": self.arm,
                "functional_model_id": model.model_id,
                "functional_model_sha256": model.sha256,
                # The bridge the availability check probed is the bridge trials use.
                **({"moveit_url": self.moveit_url} if self.planner == "moveit" else {}),
            },
        )
        actuate = steps[0]
        return program, (
            f"{actuate['effect']['kind']} effect of {actuate['element_id']} "
            f"({actuate['action']['kind']}) on {actuate['effect']['channel']}"
            + ("" if actuate["when"] is None else f", only when it reads {actuate['when']['equals']}")
        )

    def make_planner(self, lab: Any, seed: int) -> Any:
        if self.planner == "mujoco":
            return _mujoco_planner(lab, seed)
        from .planning.moveit_planner import MoveItPlanner

        planner = MoveItPlanner(self.moveit_url, arm=lab.arm)
        planner.sync_scene(lab.model, lab.data)
        return planner

    def run(
        self,
        program: CapabilityProgram,
        device: Any,
        planner: Any,
        kinematics: ArmKinematics,
        lab: Any,
        *,
        seed: int = 0,
    ) -> RunResult:
        self._check_program(program)
        if program.body.get("planner") != self.planner_id:
            raise ValueError(
                f"{self.name} runs {self.planner_id} programs, not {program.body.get('planner')!r}"
            )
        return execute_steps(program.body["steps"], device, planner, kinematics, lab, seed=seed)


# --------------------------------------------------------------------------
# Agent programs
# --------------------------------------------------------------------------

# Builtins an agent program may use. Deliberately absent: __import__ (so no
# import), open, eval, exec, compile, getattr / setattr / delattr / hasattr,
# globals / locals / vars / dir, type / object / super, print (stdout carries
# the MCP protocol when the gateway serves over stdio), input, breakpoint.
AGENT_BUILTINS: Mapping[str, Any] = MappingProxyType({
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "RuntimeError": RuntimeError,
    "ValueError": ValueError,
})

# Attribute names that reach frames, code or globals without a leading "_",
# and str.format / format_map, whose replacement fields ("{0._x}") read
# attributes by name at run time.
_FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await",
        "ag_frame", "ag_code", "ag_await", "f_back", "f_globals", "f_locals",
        "f_builtins", "f_code", "tb_frame", "tb_next", "co_code", "func_globals",
        "mro", "format", "format_map",
    }
)

# The only syntax an agent program may use (an allow-list: anything newer or
# rarer, such as match statements, class or async definitions, with, yield,
# global / nonlocal, import, type aliases or except*, is rejected).
_ALLOWED_NODES: tuple[type, ...] = (
    ast.Module, ast.Expr, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
    ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Pass, ast.Break,
    ast.Continue, ast.Raise, ast.Try, ast.ExceptHandler, ast.Assert, ast.Delete,
    ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.keyword,
    ast.IfExp, ast.Lambda, ast.NamedExpr, ast.Dict, ast.List, ast.Tuple, ast.Set,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.Slice, ast.Starred,
    ast.JoinedStr, ast.FormattedValue,
    ast.expr_context, ast.boolop, ast.operator, ast.unaryop, ast.cmpop,
)


def validate_agent_source(source: str) -> ast.Module:
    """Parse and check agent program source (see the module doc); raises
    :class:`AgentProgramError`."""

    if not isinstance(source, str) or not source.strip():
        raise AgentProgramError("agent program source is empty")
    if len(source) > AGENT_MAX_SOURCE_CHARS:
        raise AgentProgramError(f"agent program source exceeds {AGENT_MAX_SOURCE_CHARS} characters")
    try:
        tree = ast.parse(source, filename="<agent_program>", mode="exec")
    except SyntaxError as exc:
        raise AgentProgramError(f"agent program does not parse: {exc}") from None
    for node in ast.walk(tree):
        where = f" (line {getattr(node, 'lineno', '?')})"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise AgentProgramError("agent programs may not import modules" + where)
        if not isinstance(node, _ALLOWED_NODES):
            raise AgentProgramError(f"agent programs may not use {type(node).__name__}" + where)
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                raise AgentProgramError("agent programs may not use a bare except" + where)
            if node.name is not None and node.name.startswith("_"):
                raise AgentProgramError(f"agent programs may not bind {node.name!r}" + where)
        if isinstance(node, ast.keyword) and node.arg is not None and node.arg.startswith("_"):
            raise AgentProgramError(f"agent programs may not pass {node.arg!r}" + where)
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise AgentProgramError(f"agent programs may not use the name {node.id!r}" + where)
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRIBUTES
        ):
            raise AgentProgramError(f"agent programs may not access .{node.attr}" + where)
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            names = [a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)]
            names += [a.arg for a in (node.args.vararg, node.args.kwarg) if a is not None]
            if isinstance(node, ast.FunctionDef):
                names.append(node.name)
            for name in names:
                if name.startswith("_"):
                    raise AgentProgramError(f"agent programs may not define {name!r}" + where)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise AgentProgramError("agent programs may not use strings containing '__'" + where)
    has_run = any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body)
    if not has_run:
        raise AgentProgramError("an agent program must define run(api) at top level")
    return tree


class AgentAPI:
    """The only handle an agent program has: ``observe``, ``actuate``, ``wait``.

    * ``observe() -> dict`` -- the boolean observable channels (lamps).
    * ``actuate(element_id, kind, direction=None) -> dict`` -- ``kind`` is
      ``"press"`` (along the element's inward normal) or ``"slide"`` (along
      ``direction``, three numbers, projected into the element's surface);
      returns ``{"success", "message", "before", "after", "seen_true"}``.
    * ``wait(seconds)`` -- hold the arm still (0 to 5 s per call).

    At most :data:`AGENT_MAX_ACTUATIONS` actuations and
    :data:`AGENT_MAX_WAIT_S` of waiting per run.
    """

    __slots__ = ("_session",)

    def __init__(self, session: "_AgentSession") -> None:
        self._session = session

    def observe(self) -> dict[str, bool]:
        return self._session.actuator.channels()

    def actuate(self, element_id: str, kind: str, direction: Sequence[float] | None = None) -> dict[str, Any]:
        return self._session.actuate(element_id, kind, direction)

    def wait(self, seconds: float) -> None:
        self._session.wait(seconds)


class _AgentSession:
    def __init__(self, actuator: _Actuator) -> None:
        self.actuator = actuator
        self.waited_s = 0.0
        self.breach = ""

    def exceed(self, what: str) -> AgentBudgetExceeded:
        self.breach = self.breach or what
        return AgentBudgetExceeded(what)

    def actuate(self, element_id: Any, kind: Any, direction: Any) -> dict[str, Any]:
        if self.actuator.actuations >= AGENT_MAX_ACTUATIONS:
            raise self.exceed(f"more than {AGENT_MAX_ACTUATIONS} actuations")
        if not isinstance(element_id, str):
            raise ValueError("element_id must be a string")
        record: dict[str, Any] = {"op": "actuate", "element_id": element_id, "kind": kind}
        if kind == "press":
            action_for = press_action
        elif kind == "slide":
            vector = np.asarray(direction if direction is not None else (), dtype=float).reshape(-1)
            if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                raise ValueError("a slide needs a direction of three finite numbers")
            record["direction"] = [float(v) for v in vector]
            action_for = lambda candidate: slide_action(candidate, vector)  # noqa: E731
        else:
            raise ValueError(f"kind must be 'press' or 'slide', got {kind!r}")
        return self.actuator.actuate(element_id, action_for, None, record)

    def wait(self, seconds: Any) -> None:
        value = float(seconds)
        if not (math.isfinite(value) and 0.0 <= value <= 5.0):
            raise ValueError("wait(seconds) takes 0 to 5 seconds")
        if self.waited_s + value > AGENT_MAX_WAIT_S:
            raise self.exceed(f"more than {AGENT_MAX_WAIT_S} s of waiting")
        self.waited_s += value
        result = self.actuator.device.hold(value)
        self.actuator.contacts.extend(getattr(result, "disallowed_contacts", ()) or ())
        self.actuator.records.append({"op": "wait", "seconds": value, "ok": bool(result.ok)})


def synthesize_agent_source(spec: CapabilitySpec, model: FunctionalModel) -> str:
    """Template program :data:`AGENT_TEMPLATE_ID` for ``spec`` (the stand-in for
    an agent- or LLM-written program): retry the resolved actuation up to
    :data:`AGENT_TEMPLATE_ATTEMPTS` times until the goal reads true. Raises
    :class:`GoalResolutionError` when the model cannot express the goal."""

    steps = resolve_goal(spec.goal, model)
    actuations = []
    for step in steps:
        if step["op"] != "actuate":
            continue
        action = step["action"]
        direction = None if action["kind"] == "press" else [float(v) for v in action["direction"]]
        actuations.append((step["element_id"], action["kind"], direction))
    channel = spec.goal["channel"]
    # Every value from the spec or model enters the source as a repr() literal,
    # never as free text, so no identifier can inject code.
    header = (
        '"""Agent program synthesized by template: actuate ACTUATIONS until the\n'
        'goal reads true, at most MAX_ATTEMPTS times."""\n\n'
        f"TEMPLATE = {AGENT_TEMPLATE_ID!r}\n"
        f"CAPABILITY = {spec.capability_id!r}\n"
        f"FUNCTIONAL_MODEL = {model.model_id!r}\n"
        f"CHANNEL = {channel!r}\n"
        f"ACTUATIONS = {actuations!r}\n"
        f"MAX_ATTEMPTS = {AGENT_TEMPLATE_ATTEMPTS}\n"
    )
    if spec.goal["kind"] == "observable_equals":
        body = (
            f"WANTED = {bool(spec.goal['value'])!r}\n\n\n"
            "def goal_holds(api):\n"
            "    return api.observe().get(CHANNEL) == WANTED\n\n\n"
            "def run(api):\n"
            "    for attempt in range(MAX_ATTEMPTS):\n"
            "        if goal_holds(api):\n"
            '            return "goal holds after " + str(attempt) + " attempt(s)"\n'
            "        for element_id, kind, direction in ACTUATIONS:\n"
            "            api.actuate(element_id, kind, direction)\n"
            "    if goal_holds(api):\n"
            '        return "goal holds after " + str(MAX_ATTEMPTS) + " attempt(s)"\n'
            '    raise RuntimeError("goal not reached after " + str(MAX_ATTEMPTS) + " attempts")\n'
        )
    else:
        body = (
            "\n\n"
            "def run(api):\n"
            "    for attempt in range(MAX_ATTEMPTS):\n"
            "        if api.observe().get(CHANNEL):\n"
            '            return "channel reads true"\n'
            "        for element_id, kind, direction in ACTUATIONS:\n"
            "            result = api.actuate(element_id, kind, direction)\n"
            '            if result["seen_true"].get(CHANNEL):\n'
            '                return "pulse seen on attempt " + str(attempt + 1)\n'
            '    raise RuntimeError("no pulse after " + str(MAX_ATTEMPTS) + " attempts")\n'
        )
    return header + body


class AgentProgramBackend(_BackendBase):
    """Python programs ``run(api)`` over :class:`AgentAPI` (see the module doc
    on the trust boundary). With ``source`` the program is that source; without
    it one is synthesized from the functional model by template."""

    backend_id = "agent_program"
    name = "agent_program"

    def __init__(self, source: str | None = None, *, arm: str = DEFAULT_ARM) -> None:
        self.source = source
        self.arm = arm

    def available(self) -> tuple[bool, str]:
        return True, (
            "runs reviewed Python programs in-process with an allow-listed builtins "
            "namespace (a trust boundary, not a sandbox)"
        )

    def try_build(
        self, spec: CapabilitySpec, model: FunctionalModel
    ) -> tuple[CapabilityProgram | None, str]:
        if self.source is None:
            try:
                source = synthesize_agent_source(spec, model)
            except GoalResolutionError as exc:
                return None, f"template {AGENT_TEMPLATE_ID} cannot express the goal: {exc}"
            origin = f"template:{AGENT_TEMPLATE_ID}"
        else:
            source = self.source
            origin = "supplied"
        try:
            validate_agent_source(source)
        except AgentProgramError as exc:
            return None, f"program rejected: {exc}"
        program = CapabilityProgram(
            capability_id=spec.capability_id,
            backend_id=self.backend_id,
            body={
                "source": source,
                "origin": origin,
                "planner": MUJOCO_PLANNER_ID,
                "arm": self.arm,
                "functional_model_id": model.model_id,
                "functional_model_sha256": model.sha256,
            },
        )
        return program, f"{origin} program, {len(source.splitlines())} lines"

    def make_planner(self, lab: Any, seed: int) -> Any:
        return _mujoco_planner(lab, seed)

    def run(
        self,
        program: CapabilityProgram,
        device: Any,
        planner: Any,
        kinematics: ArmKinematics,
        lab: Any,
        *,
        seed: int = 0,
    ) -> RunResult:
        self._check_program(program)
        actuator = _Actuator(device, planner, kinematics, lab, seed)
        source = program.body.get("source", "")
        try:
            tree = validate_agent_source(source)
        except AgentProgramError as exc:
            return actuator.result(f"program rejected: {exc}", "")
        namespace: dict[str, Any] = {"__builtins__": dict(AGENT_BUILTINS)}
        session = _AgentSession(actuator)
        try:
            exec(compile(tree, "<agent_program>", "exec"), namespace)  # noqa: S102 (see module doc)
            returned = namespace["run"](AgentAPI(session))
        except AgentBudgetExceeded as exc:
            return actuator.result(f"program exceeded its budget: {exc}", "")
        except Exception as exc:  # the program's own failure, recorded as the run's outcome
            if session.breach:
                return actuator.result(f"program exceeded its budget: {session.breach}", "")
            return actuator.result(f"program raised {type(exc).__name__}: {exc}", "")
        if session.breach:  # swallowed somehow: the breach still fails the run
            return actuator.result(f"program exceeded its budget: {session.breach}", "")
        message = "program finished" if returned is None else f"program returned: {str(returned)[:200]}"
        return actuator.result("", message)


# --------------------------------------------------------------------------
# Learned policies and RL (not yet compiled here)
# --------------------------------------------------------------------------


class _CheckpointBackend(_BackendBase):
    kind = ""

    def __init__(self, checkpoint: str | Path | None = None) -> None:
        self.checkpoint = None if checkpoint is None else Path(checkpoint)
        self.name = self.backend_id

    def available(self) -> tuple[bool, str]:
        if self.checkpoint is None:
            return False, f"no {self.kind} checkpoint is configured"
        if not self.checkpoint.is_file():
            return False, f"the configured {self.kind} checkpoint {self.checkpoint} does not exist"
        return True, f"{self.kind} checkpoint {self.checkpoint}"

    def try_build(
        self, spec: CapabilitySpec, model: FunctionalModel
    ) -> tuple[CapabilityProgram | None, str]:
        return None, (
            f"compiling a {self.kind} into a capability program is not implemented in this "
            "stack; the checkpoint would need its own reviewed runtime and evaluator wiring"
        )

    def make_planner(self, lab: Any, seed: int) -> Any:
        return _mujoco_planner(lab, seed)

    def run(self, program: CapabilityProgram, device: Any, planner: Any,
            kinematics: ArmKinematics, lab: Any, *, seed: int = 0) -> RunResult:
        raise NotImplementedError(f"{self.name} programs cannot be executed yet")


class LearnedPolicyBackend(_CheckpointBackend):
    """Placeholder rung for VLA / learned policies (see the module doc)."""

    backend_id = "learned_policy"
    kind = "learned-policy (VLA)"


class RLBackend(_CheckpointBackend):
    """Placeholder rung for reinforcement-learned policies (see the module doc)."""

    backend_id = "rl_policy"
    kind = "reinforcement-learning policy"


def uses_shared_planner(program: CapabilityProgram) -> bool:
    """True for programs whose planner is one shared external service (the
    MoveIt bridge holds a single planning scene, which ``make_planner``
    replaces), so their trials must run one at a time."""

    return program.backend_id == "classical" and program.body.get("planner") == MOVEIT_PLANNER_ID


def default_ladder() -> list[Backend]:
    return [
        ClassicalBackend("mujoco"),
        ClassicalBackend("moveit"),
        AgentProgramBackend(),
        LearnedPolicyBackend(),
        RLBackend(),
    ]


def backend_for_program(program: CapabilityProgram, *, moveit_url: str = DEFAULT_MOVEIT_URL) -> Backend:
    """The backend that executes ``program`` (by ``backend_id`` and planner;
    a MoveIt program's own ``moveit_url`` wins over ``moveit_url``)."""

    arm = str(program.body.get("arm", DEFAULT_ARM))
    if program.backend_id == "classical":
        planner = program.body.get("planner")
        if planner == MUJOCO_PLANNER_ID:
            return ClassicalBackend("mujoco", arm=arm)
        if planner == MOVEIT_PLANNER_ID:
            url = str(program.body.get("moveit_url", moveit_url))
            return ClassicalBackend("moveit", moveit_url=url, arm=arm)
        raise ValueError(f"no classical executor for planner {planner!r}")
    if program.backend_id == "agent_program":
        return AgentProgramBackend(arm=arm)
    raise ValueError(f"no executor for {program.backend_id!r} programs")


__all__ = [
    "AGENT_BUILTINS",
    "AGENT_MAX_ACTUATIONS",
    "AGENT_MAX_WAIT_S",
    "AGENT_TEMPLATE_ID",
    "AgentAPI",
    "AgentBudgetExceeded",
    "AgentProgramBackend",
    "AgentProgramError",
    "Backend",
    "ClassicalBackend",
    "GOAL_KINDS",
    "GoalResolutionError",
    "LearnedPolicyBackend",
    "MAX_CANDIDATE_DRIFT_M",
    "RLBackend",
    "RunResult",
    "action_from_json",
    "action_to_json",
    "backend_for_program",
    "candidate_from_json",
    "candidate_to_json",
    "default_ladder",
    "uses_shared_planner",
    "execute_steps",
    "observation_json",
    "resolve_goal",
    "synthesize_agent_source",
    "validate_agent_source",
]
