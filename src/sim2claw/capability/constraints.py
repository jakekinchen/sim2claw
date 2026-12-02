"""Constraint stages: a small, inspectable ReKep-style geometric layer.

ReKep (Huang et al., 2024) writes a manipulation task as a sequence of stages
over keypoint constraints: *subgoal* constraints that must hold when a stage
ends and *path* constraints that must hold while it runs, each solved by
numerical optimization. This module keeps that shape with one keypoint (the
arm's tool point, ``<arm>_press_tip``) and three constraint kinds:

``tool_at``
    the tool point is at ``target`` (residual: distance, m);
``tool_axis_along``
    the tool axis (:meth:`ArmKinematics.tool_axis`) points along ``axis``
    (residual: angle, rad);
``keep_height``
    the tool point stays in the plane through ``target`` normal to ``axis``
    (residual: ``|(p - target) . axis|``, m).

A :class:`ConstraintStage` also names its ``motion``: ``"free"`` (planned
collision-free joint motion to the stage's end configuration) or
``"linear"`` (the tool point follows the straight line from where the
previous stage ended to this stage's ``tool_at`` target). Path constraints
hold along that line *and* at its end, so :func:`solve_stage` includes them
in the end-configuration cost too.

:func:`stages_for` turns an interface candidate plus an action primitive into
stages; :func:`solve_stage` finds the end configuration of one stage.
Geometry only: nothing here moves an arm or reads simulation state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from .planning.kinematics import ArmKinematics
from .spec import ActionPrimitive, InterfaceCandidate

CONSTRAINT_KINDS = ("tool_at", "tool_axis_along", "keep_height")
STAGE_MOTIONS = ("free", "linear")

# Default tolerances. Position tolerances are well below the 3.6 mm press
# depth; the axis tolerance (about 3 degrees) keeps the tool square to the
# panel.
TOOL_AT_TOLERANCE_M = 1e-3
AXIS_TOLERANCE_RAD = 0.05
KEEP_HEIGHT_TOLERANCE_M = 1e-3

# Slide geometry (task 6 brief): the slide starts this far, plus half the
# candidate's extent, behind the element's surface centre.
SLIDE_START_GAP_M = 0.012

SOLVE_IK_RESTARTS = 4
SOLVE_MAX_ITERATIONS = 200


def _vec3(values: Sequence[float] | np.ndarray, label: str) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be three finite numbers")
    return (float(array[0]), float(array[1]), float(array[2]))


def _unit(values: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(_vec3(values, label))
    norm = float(np.linalg.norm(array))
    if norm < 1e-9:
        raise ValueError(f"{label} must be a non-zero direction")
    return array / norm


@dataclass(frozen=True)
class Constraint:
    """One geometric constraint on the tool point / tool axis.

    ``target`` is used by ``tool_at`` and ``keep_height``; ``axis`` by
    ``tool_axis_along`` (the desired tool direction) and ``keep_height`` (the
    plane normal). ``weight`` scales the constraint's term in the solve cost;
    ``tolerance`` is the residual (m or rad) at which it counts as met.
    """

    kind: str
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weight: float = 1.0
    tolerance: float = TOOL_AT_TOLERANCE_M

    def __post_init__(self) -> None:
        if self.kind not in CONSTRAINT_KINDS:
            raise ValueError(
                f"constraint kind must be one of {CONSTRAINT_KINDS}, got {self.kind!r}"
            )
        object.__setattr__(self, "target", _vec3(self.target, "target"))
        object.__setattr__(self, "axis", _vec3(self.axis, "axis"))
        if self.kind in ("tool_axis_along", "keep_height"):
            norm = float(np.linalg.norm(np.asarray(self.axis)))
            # An axis that is already unit (to rounding) is kept bit-for-bit,
            # so to_json / from_json round trips are exact.
            if abs(norm - 1.0) >= 1e-12:
                object.__setattr__(
                    self, "axis", tuple(float(v) for v in _unit(self.axis, "axis"))
                )
        if not (math.isfinite(self.weight) and self.weight > 0):
            raise ValueError("weight must be finite and positive")
        if not (math.isfinite(self.tolerance) and self.tolerance > 0):
            raise ValueError("tolerance must be finite and positive")

    def residual(self, position: np.ndarray, tool_axis: np.ndarray) -> float:
        """The constraint's residual for a tool point and unit tool axis."""

        if self.kind == "tool_at":
            return float(np.linalg.norm(position - np.asarray(self.target)))
        if self.kind == "tool_axis_along":
            axis = np.asarray(self.axis)
            sine = float(np.linalg.norm(np.cross(tool_axis, axis)))
            return float(math.atan2(sine, float(tool_axis @ axis)))
        return float(abs((position - np.asarray(self.target)) @ np.asarray(self.axis)))

    def cost(self, position: np.ndarray, tool_axis: np.ndarray) -> float:
        """Smooth, tolerance-normalized cost: ``weight * (residual / tolerance)^2``.

        The axis term uses ``2 (1 - cos angle)`` (equal to ``angle^2`` to
        second order) so the cost is differentiable at zero.
        """

        if self.kind == "tool_axis_along":
            squared = 2.0 * (1.0 - float(np.clip(tool_axis @ np.asarray(self.axis), -1.0, 1.0)))
        else:
            squared = self.residual(position, tool_axis) ** 2
        return self.weight * squared / (self.tolerance * self.tolerance)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": list(self.target),
            "axis": list(self.axis),
            "weight": self.weight,
            "tolerance": self.tolerance,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "Constraint":
        return cls(
            kind=str(payload["kind"]),
            target=tuple(payload.get("target", (0.0, 0.0, 0.0))),
            axis=tuple(payload.get("axis", (0.0, 0.0, 0.0))),
            weight=float(payload.get("weight", 1.0)),
            tolerance=float(payload.get("tolerance", TOOL_AT_TOLERANCE_M)),
        )


@dataclass(frozen=True)
class ConstraintStage:
    """One stage: how the arm moves and what holds at its end / along it."""

    name: str
    motion: str
    subgoal: tuple[Constraint, ...]
    path: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        if self.motion not in STAGE_MOTIONS:
            raise ValueError(f"motion must be one of {STAGE_MOTIONS}, got {self.motion!r}")
        object.__setattr__(self, "subgoal", tuple(self.subgoal))
        object.__setattr__(self, "path", tuple(self.path))
        if self.motion == "linear" and self.tool_target is None:
            raise ValueError("a linear stage needs a tool_at subgoal (its line's end point)")

    @property
    def tool_target(self) -> np.ndarray | None:
        """The first ``tool_at`` subgoal target, if any."""

        for constraint in self.subgoal:
            if constraint.kind == "tool_at":
                return np.asarray(constraint.target)
        return None

    @property
    def tool_axis(self) -> np.ndarray | None:
        """The first ``tool_axis_along`` axis (subgoal first, then path)."""

        for constraint in (*self.subgoal, *self.path):
            if constraint.kind == "tool_axis_along":
                return np.asarray(constraint.axis)
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "motion": self.motion,
            "subgoal": [c.to_json() for c in self.subgoal],
            "path": [c.to_json() for c in self.path],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ConstraintStage":
        return cls(
            name=str(payload["name"]),
            motion=str(payload["motion"]),
            subgoal=tuple(Constraint.from_json(c) for c in payload.get("subgoal", ())),
            path=tuple(Constraint.from_json(c) for c in payload.get("path", ())),
        )


def _tool_at(point: np.ndarray) -> Constraint:
    return Constraint("tool_at", target=tuple(point), tolerance=TOOL_AT_TOLERANCE_M)


def _axis_along(axis: np.ndarray) -> Constraint:
    return Constraint("tool_axis_along", axis=tuple(axis), tolerance=AXIS_TOLERANCE_RAD)


def _keep_height(point: np.ndarray, normal: np.ndarray) -> Constraint:
    return Constraint(
        "keep_height", target=tuple(point), axis=tuple(normal), tolerance=KEEP_HEIGHT_TOLERANCE_M
    )


def slide_direction(candidate: InterfaceCandidate, action: ActionPrimitive) -> np.ndarray:
    """``action.direction`` projected into the candidate's surface plane, unit length."""

    normal = _unit(candidate.normal, "candidate normal")
    direction = np.asarray(_vec3(action.direction, "action direction"))
    in_plane = direction - (direction @ normal) * normal
    norm = float(np.linalg.norm(in_plane))
    if norm < 1e-6:
        raise ValueError("a slide direction must have a component in the surface plane")
    return in_plane / norm


def stages_for(
    candidate: InterfaceCandidate,
    action: ActionPrimitive,
    *,
    clearance_m: float = 0.03,
) -> tuple[ConstraintStage, ...]:
    """Constraint stages that perform ``action`` on ``candidate``.

    With surface centre ``s``, outward unit normal ``n``, clearance ``c``,
    ``depth = action.depth_m`` and every stage keeping the tool axis along
    ``-n`` (a subgoal of the free approach, a path constraint of each linear
    stage):

    ``press``
        ``approach`` (free) to ``s + n c``; ``contact`` (linear) to
        ``s - n depth``; ``retract`` (linear) back to ``s + n c``.
    ``slide`` along the unit in-plane direction ``d`` (``action.direction``
    projected onto the surface plane), starting behind the element at
    ``b = s - d (extent / 2 + 0.012)``
        ``approach`` (free) to ``b + n c``; ``lower`` (linear) to
        ``b - n depth``; ``push`` (linear) along ``d`` by
        ``0.012 + travel_m`` to ``e = b + d (0.012 + travel_m) - n depth``,
        with path constraint ``keep_height`` at ``b - n depth``; ``retract``
        (linear) up by ``c`` to ``e + n c``.

    The push length differs from the task brief's ``travel_m + extent / 2``
    (which ends the tool point at the element's starting centre, wherever it
    starts): it carries the tool point back across the ``0.012`` start gap
    and then ``travel_m`` further, so an element whose trailing edge sits
    ``extent / 2`` behind its centre is displaced by about ``travel_m`` plus
    the tool's half-width. With the brief's length the lab's switch moved
    only ~9 mm of the 11.2 mm it needs to latch (see the task 6 report).
    """

    if not (math.isfinite(clearance_m) and clearance_m > 0):
        raise ValueError("clearance_m must be finite and positive")
    surface = np.asarray(_vec3(candidate.position, "candidate position"))
    normal = _unit(candidate.normal, "candidate normal")
    down = -normal
    depth = float(action.depth_m)
    if not (math.isfinite(depth) and depth >= 0):
        raise ValueError("depth_m must be finite and non-negative")

    if action.kind == "press":
        above = surface + normal * clearance_m
        return (
            ConstraintStage("approach", "free", (_tool_at(above), _axis_along(down))),
            ConstraintStage(
                "contact", "linear", (_tool_at(surface - normal * depth),), (_axis_along(down),)
            ),
            ConstraintStage("retract", "linear", (_tool_at(above),), (_axis_along(down),)),
        )
    if action.kind == "slide":
        travel = float(action.travel_m)
        if not (math.isfinite(travel) and travel > 0):
            raise ValueError("a slide needs a positive travel_m")
        direction = slide_direction(candidate, action)
        behind = surface - direction * (candidate.extent_m / 2.0 + SLIDE_START_GAP_M)
        low = behind - normal * depth
        end = low + direction * (SLIDE_START_GAP_M + travel)
        return (
            ConstraintStage(
                "approach", "free", (_tool_at(behind + normal * clearance_m), _axis_along(down))
            ),
            ConstraintStage("lower", "linear", (_tool_at(low),), (_axis_along(down),)),
            ConstraintStage(
                "push",
                "linear",
                (_tool_at(end),),
                (_axis_along(down), _keep_height(low, normal)),
            ),
            ConstraintStage(
                "retract", "linear", (_tool_at(end + normal * clearance_m),), (_axis_along(down),)
            ),
        )
    raise ValueError(f"unsupported action kind {action.kind!r}; expected 'press' or 'slide'")


@dataclass(frozen=True)
class SolveResult:
    """End configuration of one stage.

    ``residuals`` maps ``"subgoal.<i>.<kind>"`` / ``"path.<i>.<kind>"`` to the
    residual at ``q``; ``cost`` is the weighted, tolerance-normalized sum the
    optimizer minimized. ``success`` means every subgoal constraint, and every
    path constraint evaluated at ``q`` (the end of the path), is within its
    tolerance.
    """

    success: bool
    q: np.ndarray
    cost: float
    residuals: Mapping[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "q": [float(v) for v in self.q],
            "cost": self.cost,
            "residuals": dict(self.residuals),
        }


def _evaluate(kinematics: ArmKinematics, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tool point and unit tool axis at ``q``."""

    position, rotation = kinematics.fk(q)
    return position, rotation @ kinematics.tool_axis_local


def solve_stage(
    stage: ConstraintStage,
    kinematics: ArmKinematics,
    q_seed: Sequence[float],
    *,
    seed: int = 0,
) -> SolveResult:
    """Find the arm configuration that ends ``stage``.

    Starts from :meth:`ArmKinematics.ik` for the stage's ``tool_at`` target
    (with its ``tool_axis_along`` axis as the approach axis, first attempt at
    ``q_seed``, then seeded restarts), then minimizes the weighted sum of
    every subgoal and path constraint cost with ``scipy.optimize.minimize``
    (L-BFGS-B within the joint limits). The refined configuration replaces
    the IK one only if it lowers the cost. Without a ``tool_at`` subgoal the
    optimization starts at ``q_seed``.
    """

    limits = np.asarray(kinematics.limits, dtype=float)
    q_start = np.clip(np.asarray(q_seed, dtype=float).reshape(5), limits[:, 0], limits[:, 1])
    constraints = (*stage.subgoal, *stage.path)
    target = stage.tool_target
    if target is not None:
        ik = kinematics.ik(
            target,
            approach_axis=stage.tool_axis,
            q_seed=q_start,
            restarts=SOLVE_IK_RESTARTS,
            seed=seed,
            pos_tol=TOOL_AT_TOLERANCE_M,
            axis_tol_rad=0.15,
        )
        q_start = np.asarray(ik.q, dtype=float)

    def cost(q: np.ndarray) -> float:
        position, axis = _evaluate(kinematics, q)
        return float(sum(c.cost(position, axis) for c in constraints))

    best_q, best_cost = q_start, cost(q_start)
    if constraints and best_cost > 0.0:
        result = minimize(
            cost,
            q_start,
            method="L-BFGS-B",
            bounds=[tuple(row) for row in limits],
            options={"maxiter": SOLVE_MAX_ITERATIONS, "ftol": 1e-15, "gtol": 1e-12},
        )
        refined = np.clip(np.asarray(result.x, dtype=float), limits[:, 0], limits[:, 1])
        refined_cost = cost(refined)
        if refined_cost < best_cost:
            best_q, best_cost = refined, refined_cost

    position, axis = _evaluate(kinematics, best_q)
    residuals: dict[str, float] = {}
    success = True
    for group, items in (("subgoal", stage.subgoal), ("path", stage.path)):
        for index, constraint in enumerate(items):
            value = constraint.residual(position, axis)
            residuals[f"{group}.{index}.{constraint.kind}"] = value
            success &= value <= constraint.tolerance
    return SolveResult(bool(success), best_q, float(best_cost), residuals)


__all__ = [
    "AXIS_TOLERANCE_RAD",
    "CONSTRAINT_KINDS",
    "Constraint",
    "ConstraintStage",
    "KEEP_HEIGHT_TOLERANCE_M",
    "SLIDE_START_GAP_M",
    "STAGE_MOTIONS",
    "SolveResult",
    "TOOL_AT_TOLERANCE_M",
    "slide_direction",
    "solve_stage",
    "stages_for",
]
