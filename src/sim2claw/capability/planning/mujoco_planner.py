"""MuJoCo-native classical motion planner (``mujoco_rrtconnect_v1``).

Implements :class:`sim2claw.capability.types.MotionPlanner` on a compiled
``mujoco.MjModel``: joint-space RRT-Connect with shortcut smoothing,
synchronized trapezoidal time parameterization, IK-based pose goals and
straight-line Cartesian tool moves. All collision checking goes through
:class:`~sim2claw.capability.planning.kinematics.CollisionChecker`; the planned
arm's gripper and every other joint (the other arm, free objects) are held at
the planner's scene state (``scene_qpos``, default ``model.qpos0``; sync it
from a live simulation with :meth:`MujocoPlanner.set_scene_qpos`).

``allowed_bodies`` are exempt from collision checking in every plan (pressing
a button means touching it). Plans are simulation artifacts only; nothing here
commands hardware.

Clearance. Joint-space edges (straight segment, RRT-Connect, shortcuts) are
checked every :data:`EDGE_RESOLUTION_RAD` against a checker whose arm geoms
carry a :data:`EDGE_CLEARANCE_M` margin. Arm points move only millimetres
between two checks, so the margin keeps the unchecked stretch between them
contact-free (a zero-margin search grazes obstacles that a finer check then
finds). When the start or goal itself lies inside that clearance (but is
still contact-free), the plan falls back to a zero-margin checker at
:data:`FALLBACK_RESOLUTION_RAD` and reports ``clearance_m = 0`` in the
diagnostics. Cartesian moves are checked with zero margin every
:data:`CARTESIAN_RESOLUTION_RAD`. The planned arm's self-contacts are not
checked (see :class:`CollisionChecker`).

Joint limits. Goals must lie within the joint limits; a start may sit up to
:data:`START_LIMIT_TOLERANCE_RAD` past one, as a state read back from a
running simulation can.
"""

from __future__ import annotations

import math
import time
from typing import Any, Iterable, Sequence

import mujoco
import numpy as np

from ..types import JointTrajectory, PlanResult, TrajectoryPoint
from .kinematics import ArmKinematics, CollisionChecker

PLANNER_ID = "mujoco_rrtconnect_v1"

RRT_STEP_RAD = 0.15
RRT_MAX_ITERATIONS = 4000
EDGE_RESOLUTION_RAD = 0.01
EDGE_CLEARANCE_M = 0.003
FALLBACK_RESOLUTION_RAD = 0.005
SHORTCUT_ATTEMPTS = 60
SAMPLE_DT_S = 0.02
GOAL_LIMIT_TOLERANCE_RAD = 1e-6
# A start measured from a running simulation may sit slightly past a soft
# joint limit (an IK goal clamped onto a limit, then tracked); accept that.
START_LIMIT_TOLERANCE_RAD = 0.02
POSE_IK_SEEDS = 8
CARTESIAN_STEP_M = 0.002
CARTESIAN_MAX_JOINT_JUMP_RAD = 0.2
CARTESIAN_RESOLUTION_RAD = 0.005
CARTESIAN_AXIS_TOL_RAD = 0.15


class _Reject(Exception):
    """A request the planner refuses; becomes ``PlanResult(success=False)``."""

    def __init__(self, message: str, **diagnostics: Any) -> None:
        super().__init__(message)
        self.message = message
        self.diagnostics = diagnostics


class _Tree:
    """RRT node store with vectorized nearest-neighbour lookup."""

    def __init__(self, root: np.ndarray, capacity: int = 512) -> None:
        self.nodes = np.empty((capacity, root.size), dtype=float)
        self.parents = np.empty(capacity, dtype=int)
        self.nodes[0] = root
        self.parents[0] = -1
        self.size = 1

    def add(self, q: np.ndarray, parent: int) -> int:
        if self.size == len(self.nodes):
            self.nodes = np.concatenate([self.nodes, np.empty_like(self.nodes)])
            self.parents = np.concatenate([self.parents, np.empty_like(self.parents)])
        self.nodes[self.size] = q
        self.parents[self.size] = parent
        self.size += 1
        return self.size - 1

    def nearest(self, q: np.ndarray) -> int:
        diff = self.nodes[: self.size] - q
        return int(np.argmin(np.einsum("ij,ij->i", diff, diff)))

    def branch(self, index: int) -> list[np.ndarray]:
        """Configurations from the root to ``index``."""

        out = []
        while index >= 0:
            out.append(self.nodes[index].copy())
            index = int(self.parents[index])
        return out[::-1]


_TRAPPED, _ADVANCED, _REACHED = 0, 1, 2


def _per_joint(value: float | Sequence[float], label: str) -> np.ndarray:
    array = np.broadcast_to(np.asarray(value, dtype=float), (5,)).astype(float)
    if not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError(f"{label} must be finite and positive")
    return array


def _floats(array: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(array).reshape(-1)]


class MujocoPlanner:
    """Collision-aware classical planning for the SO-101 arms of a MuJoCo model.

    ``max_joint_velocity`` / ``max_joint_acceleration`` may be scalars or
    five per-joint values (rad/s, rad/s^2). ``seed`` makes every plan
    deterministic: each call draws from a fresh ``default_rng(seed)``, so the
    same request on the same scene returns the identical trajectory.
    """

    planner_id = PLANNER_ID

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        arms: Iterable[str] = ("left",),
        allowed_bodies: Iterable[str] = (),
        seed: int = 0,
        max_joint_velocity: float | Sequence[float] = 1.0,
        max_joint_acceleration: float | Sequence[float] = 3.0,
        cartesian_speed_m_s: float = 0.03,
        scene_qpos: Sequence[float] | None = None,
    ) -> None:
        self.model = model
        self.arms = tuple(arms)
        if not self.arms:
            raise ValueError("at least one arm is required")
        self.allowed_bodies = tuple(allowed_bodies)
        self.seed = int(seed)
        self.max_joint_velocity = _per_joint(max_joint_velocity, "max_joint_velocity")
        self.max_joint_acceleration = _per_joint(max_joint_acceleration, "max_joint_acceleration")
        if not math.isfinite(cartesian_speed_m_s) or cartesian_speed_m_s <= 0:
            raise ValueError("cartesian_speed_m_s must be finite and positive")
        self.cartesian_speed_m_s = float(cartesian_speed_m_s)
        self._kinematics = {arm: ArmKinematics(model, arm) for arm in self.arms}
        self._checkers = {
            arm: CollisionChecker(model, arm, allowed_bodies=self.allowed_bodies)
            for arm in self.arms
        }
        self._clearance_checkers = {
            arm: CollisionChecker(
                model, arm, allowed_bodies=self.allowed_bodies, margin_m=EDGE_CLEARANCE_M
            )
            for arm in self.arms
        }
        if scene_qpos is not None:
            self.set_scene_qpos(scene_qpos)

    # -- scene and accessors -------------------------------------------------

    def set_scene_qpos(self, qpos: Sequence[float]) -> None:
        """Hold every joint not being planned at ``qpos`` (full ``model.nq``)."""

        for checker in (*self._checkers.values(), *self._clearance_checkers.values()):
            checker.set_scene_qpos(qpos)

    def kinematics(self, arm: str) -> ArmKinematics:
        return self._kinematics[arm]

    def checker(self, arm: str) -> CollisionChecker:
        """The zero-margin checker used to validate starts, goals and Cartesian moves."""

        return self._checkers[arm]

    # -- MotionPlanner -------------------------------------------------------

    def plan_to_joint(
        self, arm: str, q_start: Sequence[float], q_goal: Sequence[float]
    ) -> PlanResult:
        started = time.perf_counter()
        try:
            self._require_arm(arm)
            start = self._configuration(arm, q_start, "q_start", START_LIMIT_TOLERANCE_RAD)
            goal = self._configuration(arm, q_goal, "q_goal", GOAL_LIMIT_TOLERANCE_RAD)
            self._require_free(arm, start, "start")
            self._require_free(arm, goal, "goal")
            path, diagnostics = self._search(arm, start, goal)
        except _Reject as reject:
            return self._failure(started, reject, arm)
        trajectory = self._time_parameterize(arm, path)
        diagnostics.update(self._trajectory_diagnostics(trajectory))
        return PlanResult(
            success=True,
            planner_id=self.planner_id,
            trajectory=trajectory,
            planning_time_s=time.perf_counter() - started,
            message=f"joint-space plan via {diagnostics['method']}",
            diagnostics={"arm": arm, **diagnostics},
        )

    def plan_to_pose(
        self,
        arm: str,
        q_start: Sequence[float],
        target_position: Sequence[float],
        approach_axis: Sequence[float] | None = None,
    ) -> PlanResult:
        started = time.perf_counter()
        try:
            self._require_arm(arm)
            start = self._configuration(arm, q_start, "q_start", START_LIMIT_TOLERANCE_RAD)
            target = self._vector(target_position, 3, "target_position")
            axis = None if approach_axis is None else self._direction(approach_axis)
            self._require_free(arm, start, "start")
            goal, ik_diagnostics = self._pose_goal(arm, start, target, axis)
        except _Reject as reject:
            return self._failure(started, reject, arm)
        joint_plan = self.plan_to_joint(arm, start, goal)
        diagnostics = {
            **joint_plan.diagnostics,
            "ik": ik_diagnostics,
            "target_position": _floats(target),
            "approach_axis": None if axis is None else _floats(axis),
        }
        return PlanResult(
            success=joint_plan.success,
            planner_id=self.planner_id,
            trajectory=joint_plan.trajectory,
            planning_time_s=time.perf_counter() - started,
            message=("pose plan: " + joint_plan.message),
            diagnostics=diagnostics,
        )

    def plan_cartesian(
        self,
        arm: str,
        q_start: Sequence[float],
        waypoints: Sequence[Sequence[float]],
        approach_axis: Sequence[float] | None = None,
    ) -> PlanResult:
        started = time.perf_counter()
        try:
            self._require_arm(arm)
            start = self._configuration(arm, q_start, "q_start", START_LIMIT_TOLERANCE_RAD)
            try:
                points = np.asarray(waypoints, dtype=float)
            except (TypeError, ValueError) as error:
                raise _Reject(f"waypoints are not numeric 3-D points: {error}") from None
            if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
                raise _Reject("waypoints must be a non-empty sequence of 3-D points")
            if not np.all(np.isfinite(points)):
                raise _Reject("waypoints contain a non-finite value")
            axis = None if approach_axis is None else self._direction(approach_axis)
            self._require_free(arm, start, "start")
            configurations, arc_lengths, diagnostics = self._cartesian_path(
                arm, start, points, axis
            )
        except _Reject as reject:
            return self._failure(started, reject, arm)
        trajectory = self._time_cartesian(arm, configurations, arc_lengths)
        diagnostics.update(self._trajectory_diagnostics(trajectory))
        return PlanResult(
            success=True,
            planner_id=self.planner_id,
            trajectory=trajectory,
            planning_time_s=time.perf_counter() - started,
            message="cartesian tool-line plan",
            diagnostics={"arm": arm, **diagnostics},
        )

    # -- validation ----------------------------------------------------------

    def _require_arm(self, arm: str) -> None:
        if arm not in self._kinematics:
            raise _Reject(
                f"arm {arm!r} is not planned by this planner (arms: {list(self.arms)})"
            )

    @staticmethod
    def _vector(values: Sequence[float], size: int, label: str) -> np.ndarray:
        try:
            array = np.asarray(values, dtype=float).reshape(-1)
        except (TypeError, ValueError) as error:
            raise _Reject(f"{label} is not numeric: {error}") from None
        if array.shape != (size,):
            raise _Reject(f"{label} must have {size} values, got {array.size}")
        if not np.all(np.isfinite(array)):
            raise _Reject(f"{label} contains a non-finite value")
        return array

    def _direction(self, values: Sequence[float]) -> np.ndarray:
        axis = self._vector(values, 3, "approach_axis")
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            raise _Reject("approach_axis must be a non-zero direction")
        return axis / norm

    def _configuration(
        self, arm: str, values: Sequence[float], label: str, tolerance: float
    ) -> np.ndarray:
        q = self._vector(values, 5, label)
        kin = self._kinematics[arm]
        lo, hi = kin.limits[:, 0], kin.limits[:, 1]
        outside = (q < lo - tolerance) | (q > hi + tolerance)
        if outside.any():
            bad = [
                f"{kin.joint_names[j]}={q[j]:.4f} outside [{lo[j]:.4f}, {hi[j]:.4f}]"
                for j in np.flatnonzero(outside)
            ]
            raise _Reject(f"{label} violates joint limits: " + "; ".join(bad), limit_violations=bad)
        return q

    def _require_free(self, arm: str, q: np.ndarray, label: str) -> None:
        contacts = self._checkers[arm].contacts(q)
        if contacts:
            raise _Reject(
                f"{label} configuration is in collision ({len(contacts)} contact pairs)",
                **{f"{label}_contacts": contacts},
            )

    def _failure(self, started: float, reject: _Reject, arm: str) -> PlanResult:
        return PlanResult(
            success=False,
            planner_id=self.planner_id,
            trajectory=None,
            planning_time_s=time.perf_counter() - started,
            message=reject.message,
            diagnostics={"arm": arm, **reject.diagnostics},
        )

    # -- joint-space search --------------------------------------------------

    def _search(
        self, arm: str, start: np.ndarray, goal: np.ndarray
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        clearance = self._clearance_checkers[arm]
        if clearance.is_free(start) and clearance.is_free(goal):
            checker, resolution, clearance_m = clearance, EDGE_RESOLUTION_RAD, EDGE_CLEARANCE_M
        else:
            checker, resolution, clearance_m = (
                self._checkers[arm],
                FALLBACK_RESOLUTION_RAD,
                0.0,
            )
        diagnostics: dict[str, Any] = {
            "clearance_m": clearance_m,
            "edge_resolution_rad": resolution,
        }

        def edge_free(q0: np.ndarray, q1: np.ndarray, include_start: bool = False) -> bool:
            return checker.segment_free(q0, q1, resolution, include_start=include_start)

        if edge_free(start, goal):
            diagnostics.update(method="straight", rrt_iterations=0, raw_waypoints=2)
            return [start, goal], diagnostics

        rng = np.random.default_rng(self.seed)
        kin = self._kinematics[arm]
        raw, iterations, tree_sizes = self._rrt_connect(start, goal, kin.limits, edge_free, rng)
        diagnostics.update(rrt_iterations=iterations, tree_sizes=tree_sizes)
        if raw is None:
            raise _Reject(
                f"no collision-free path found within {RRT_MAX_ITERATIONS} RRT-Connect iterations",
                **diagnostics,
            )
        path = self._shortcut(raw, edge_free, rng)
        diagnostics.update(method="rrt_connect", raw_waypoints=len(raw))
        return path, diagnostics

    @staticmethod
    def _rrt_connect(
        start: np.ndarray,
        goal: np.ndarray,
        limits: np.ndarray,
        edge_free,
        rng: np.random.Generator,
    ) -> tuple[list[np.ndarray] | None, int, list[int]]:
        start_tree, goal_tree = _Tree(start), _Tree(goal)
        lo, hi = limits[:, 0], limits[:, 1]

        def extend(tree: _Tree, target: np.ndarray) -> tuple[int, int]:
            near = tree.nearest(target)
            q_near = tree.nodes[near]
            delta = target - q_near
            distance = float(np.linalg.norm(delta))
            if distance <= RRT_STEP_RAD:
                q_new, status = target, _REACHED
            else:
                q_new, status = q_near + delta * (RRT_STEP_RAD / distance), _ADVANCED
            if not edge_free(q_near, q_new):
                return _TRAPPED, -1
            return status, tree.add(q_new, near)

        tree_a, tree_b = start_tree, goal_tree
        for iteration in range(1, RRT_MAX_ITERATIONS + 1):
            sample = rng.uniform(lo, hi)
            status, new_index = extend(tree_a, sample)
            if status != _TRAPPED:
                q_new = tree_a.nodes[new_index].copy()
                while True:
                    status_b, index_b = extend(tree_b, q_new)
                    if status_b != _ADVANCED:
                        break
                if status_b == _REACHED:
                    branch_a = tree_a.branch(new_index)
                    branch_b = tree_b.branch(index_b)
                    if tree_a is start_tree:
                        path = branch_a + branch_b[::-1][1:]
                    else:
                        path = branch_b + branch_a[::-1][1:]
                    return path, iteration, [start_tree.size, goal_tree.size]
            tree_a, tree_b = tree_b, tree_a
        return None, RRT_MAX_ITERATIONS, [start_tree.size, goal_tree.size]

    def _shortcut(
        self, path: list[np.ndarray], edge_free, rng: np.random.Generator
    ) -> list[np.ndarray]:
        """Shorten the executed (rest-to-rest timed) duration of ``path``.

        Every waypoint is a full stop under :meth:`_time_parameterize`, so the
        objective is the timed duration, not joint-path length: a shortcut is
        accepted only when it is collision-free *and* strictly lowers the
        duration. Greedy pass first (from each kept vertex, jump to the
        farthest vertex that is visible and faster to reach directly), then
        seeded random partial shortcuts between points on two different
        segments; these add a stop at each splice point, so most are rejected
        unless they cut a corner worth the extra stops. The result is never
        slower than the input path.
        """

        duration = self._segment_duration
        segment = [duration(b - a) for a, b in zip(path[:-1], path[1:])]
        elapsed = np.concatenate([[0.0], np.cumsum(segment)])
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not (
                duration(path[j] - path[i]) < elapsed[j] - elapsed[i] - 1e-9
                and edge_free(path[i], path[j])
            ):
                j -= 1
            out.append(path[j])
            i = j
        path = out

        for _ in range(SHORTCUT_ATTEMPTS):
            if len(path) < 3:
                break
            nodes = np.asarray(path)
            lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
            cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
            a, b = np.sort(rng.uniform(0.0, cumulative[-1], size=2))
            ia = int(np.searchsorted(cumulative, a, side="right") - 1)
            ib = int(np.searchsorted(cumulative, b, side="right") - 1)
            ia, ib = min(ia, len(path) - 2), min(ib, len(path) - 2)
            if ia == ib or lengths[ia] < 1e-12 or lengths[ib] < 1e-12:
                continue
            qa = nodes[ia] + (nodes[ia + 1] - nodes[ia]) * ((a - cumulative[ia]) / lengths[ia])
            qb = nodes[ib] + (nodes[ib + 1] - nodes[ib]) * ((b - cumulative[ib]) / lengths[ib])
            before = sum(duration(nodes[k + 1] - nodes[k]) for k in range(ia, ib + 1))
            after = duration(qa - nodes[ia]) + duration(qb - qa) + duration(nodes[ib + 1] - qb)
            # The splice point qa lies between the parent edge's check points,
            # so it is checked explicitly (include_start=True).
            if after < before - 1e-9 and edge_free(qa, qb, include_start=True):
                path = path[: ia + 1] + [qa, qb] + path[ib + 1 :]

        cleaned = [path[0]]
        for q in path[1:]:
            if float(np.max(np.abs(q - cleaned[-1]))) > 1e-9:
                cleaned.append(q)
        if len(cleaned) == 1:
            cleaned.append(path[-1])
        return cleaned

    # -- pose goals ------------------------------------------------------------

    def _pose_goal(
        self, arm: str, start: np.ndarray, target: np.ndarray, axis: np.ndarray | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        kin = self._kinematics[arm]
        checker = self._checkers[arm]
        rng = np.random.default_rng(self.seed)
        seeds = [start] + [
            rng.uniform(kin.limits[:, 0], kin.limits[:, 1]) for _ in range(POSE_IK_SEEDS)
        ]
        free_solutions: list[np.ndarray] = []
        colliding: list[list[str]] = []
        best_error: tuple[float, float] | None = None
        for q_seed in seeds:
            result = kin.ik(target, approach_axis=axis, q_seed=q_seed, restarts=0)
            if not result.success:
                if best_error is None or result.position_error_m < best_error[0]:
                    best_error = (result.position_error_m, result.axis_error_rad)
                continue
            contacts = checker.contacts(result.q)
            if contacts:
                colliding.append(contacts)
            else:
                free_solutions.append(result.q)
        diagnostics: dict[str, Any] = {
            "seeds": len(seeds),
            "collision_free_solutions": len(free_solutions),
            "colliding_solutions": len(colliding),
            "tool_site": kin.tool_site,
        }
        if not free_solutions:
            if colliding:
                diagnostics["solution_contacts"] = colliding[0]
                raise _Reject(
                    f"all {len(colliding)} IK solutions for the target are in collision",
                    ik=diagnostics,
                )
            if best_error is not None:
                diagnostics["best_position_error_m"] = best_error[0]
                diagnostics["best_axis_error_rad"] = best_error[1]
            raise _Reject("target is unreachable: no IK solution within tolerance", ik=diagnostics)
        distances = [float(np.linalg.norm(q - start)) for q in free_solutions]
        best = int(np.argmin(distances))
        diagnostics["goal_q"] = _floats(free_solutions[best])
        diagnostics["goal_distance_rad"] = distances[best]
        return free_solutions[best], diagnostics

    # -- Cartesian lines -------------------------------------------------------

    def _cartesian_path(
        self, arm: str, start: np.ndarray, waypoints: np.ndarray, axis: np.ndarray | None
    ) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
        kin = self._kinematics[arm]
        checker = self._checkers[arm]
        start_position, _ = kin.fk(start)
        if axis is not None:
            start_axis = kin.tool_axis(start)
            deviation = math.atan2(
                float(np.linalg.norm(np.cross(start_axis, axis))), float(start_axis @ axis)
            )
            if deviation > CARTESIAN_AXIS_TOL_RAD:
                raise _Reject(
                    f"start tool axis is {deviation:.3f} rad from approach_axis; "
                    "reach an aligned pose first (plan_to_pose)",
                    start_axis_error_rad=deviation,
                )
        corners = np.vstack([start_position, waypoints])
        configurations = [start]
        arc_lengths = [0.0]
        travelled = 0.0
        worst_error = 0.0
        q_prev = start
        for segment, (a, b) in enumerate(zip(corners[:-1], corners[1:])):
            length = float(np.linalg.norm(b - a))
            steps = int(math.ceil(length / CARTESIAN_STEP_M))
            for k in range(1, steps + 1):
                target = a + (b - a) * (k / steps)
                result = kin.ik(
                    target,
                    approach_axis=axis,
                    q_seed=q_prev,
                    restarts=0,
                    axis_tol_rad=CARTESIAN_AXIS_TOL_RAD,
                )
                where = {
                    "segment": segment,
                    "distance_m": travelled + length * k / steps,
                    "target": _floats(target),
                }
                if not result.success:
                    raise _Reject(
                        "cartesian line leaves the reachable workspace "
                        f"{where['distance_m']:.4f} m along the path",
                        position_error_m=result.position_error_m,
                        axis_error_rad=result.axis_error_rad,
                        **where,
                    )
                jump = float(np.max(np.abs(result.q - q_prev)))
                if jump > CARTESIAN_MAX_JOINT_JUMP_RAD:
                    raise _Reject(
                        f"joint jump of {jump:.3f} rad between consecutive samples "
                        f"(limit {CARTESIAN_MAX_JOINT_JUMP_RAD} rad)",
                        joint_jump_rad=jump,
                        **where,
                    )
                if not checker.segment_free(
                    q_prev, result.q, CARTESIAN_RESOLUTION_RAD, include_start=False
                ):
                    raise _Reject(
                        f"cartesian line collides {where['distance_m']:.4f} m along the path",
                        contacts=checker.contacts(result.q),
                        **where,
                    )
                worst_error = max(worst_error, result.position_error_m)
                configurations.append(result.q)
                arc_lengths.append(travelled + length * k / steps)
                q_prev = result.q
            travelled += length
        diagnostics = {
            "method": "cartesian",
            "samples": len(configurations),
            "path_length_m": travelled,
            "max_ik_position_error_m": worst_error,
            "tool_site": kin.tool_site,
        }
        return configurations, arc_lengths, diagnostics

    # -- time parameterization -------------------------------------------------

    def _time_parameterize(self, arm: str, path: list[np.ndarray]) -> JointTrajectory:
        """Rest-to-rest synchronized trapezoidal profile on every path segment.

        All joints of a segment start and stop together; the segment's
        normalized speed and acceleration are bounded by the most limiting
        joint, so no joint exceeds its velocity or acceleration limit.
        Samples are at most :data:`SAMPLE_DT_S` apart.
        """

        names = self._kinematics[arm].joint_names
        zeros = np.zeros(5)
        points = [TrajectoryPoint(tuple(path[0]), 0.0, tuple(zeros))]
        offset = 0.0
        for a, b in zip(path[:-1], path[1:]):
            delta = b - a
            profile = self._segment_profile(delta)
            if profile is None:
                continue
            duration, t_acc, accel, peak = profile
            count = max(1, int(math.ceil(duration / SAMPLE_DT_S)))
            times = np.linspace(0.0, duration, count + 1)[1:]
            s = np.where(
                times < t_acc,
                0.5 * accel * times**2,
                np.where(
                    times <= duration - t_acc,
                    0.5 * accel * t_acc**2 + peak * (times - t_acc),
                    1.0 - 0.5 * accel * (duration - times) ** 2,
                ),
            )
            s_dot = np.where(
                times < t_acc,
                accel * times,
                np.where(times <= duration - t_acc, peak, accel * (duration - times)),
            )
            s[-1], s_dot[-1] = 1.0, 0.0
            for t, s_value, s_rate in zip(times, s, s_dot):
                position = b if s_value >= 1.0 else a + delta * s_value
                points.append(
                    TrajectoryPoint(tuple(position), offset + float(t), tuple(delta * s_rate))
                )
            offset += duration
        return JointTrajectory(names, tuple(points))

    def _segment_profile(self, delta: np.ndarray) -> tuple[float, float, float, float] | None:
        """``(duration, t_acc, accel, peak)`` of the normalized rest-to-rest
        trapezoid ``s: 0 -> 1`` moving every joint by ``delta`` (``None`` if
        nothing moves). Speed and acceleration of ``s`` are bounded by the most
        limiting joint."""

        magnitude = np.abs(delta)
        moving = magnitude > 1e-12
        if not moving.any():
            return None
        speed = float(np.min(self.max_joint_velocity[moving] / magnitude[moving]))
        accel = float(np.min(self.max_joint_acceleration[moving] / magnitude[moving]))
        if speed * speed / accel >= 1.0:  # triangular: cruise speed never reached
            t_acc = math.sqrt(1.0 / accel)
            duration = 2.0 * t_acc
        else:
            t_acc = speed / accel
            duration = 2.0 * t_acc + (1.0 - speed * t_acc) / speed
        return duration, t_acc, accel, accel * t_acc

    def _segment_duration(self, delta: np.ndarray) -> float:
        profile = self._segment_profile(delta)
        return 0.0 if profile is None else profile[0]

    def _time_cartesian(
        self, arm: str, configurations: list[np.ndarray], arc_lengths: list[float]
    ) -> JointTrajectory:
        """Constant tool speed, slowed where a joint would exceed its velocity limit.

        Knots are the IK samples (every <= 2 mm); intermediate points are
        linear joint interpolations so samples are <= ``SAMPLE_DT_S`` apart.
        The move starts and ends at the cruise speed (no acceleration ramp),
        so ``max_joint_acceleration`` does not bound Cartesian moves.
        """

        names = self._kinematics[arm].joint_names
        q = np.asarray(configurations)
        if len(q) == 1:
            only = TrajectoryPoint(tuple(q[0]), 0.0, tuple(np.zeros(5)))
            return JointTrajectory(names, (only,))
        ds = np.diff(np.asarray(arc_lengths))
        dq = np.diff(q, axis=0)
        dt = np.maximum(
            ds / self.cartesian_speed_m_s,
            np.max(np.abs(dq) / self.max_joint_velocity, axis=1),
        )
        dt = np.maximum(dt, 1e-6)
        interval_velocity = dq / dt[:, None]
        knot_velocity = np.zeros_like(q)
        knot_velocity[1:-1] = 0.5 * (interval_velocity[:-1] + interval_velocity[1:])
        points = [TrajectoryPoint(tuple(q[0]), 0.0, tuple(knot_velocity[0]))]
        offset = 0.0
        for i in range(len(dt)):
            count = max(1, int(math.ceil(dt[i] / SAMPLE_DT_S)))
            for k in range(1, count + 1):
                fraction = k / count
                if k == count:
                    position, velocity = q[i + 1], knot_velocity[i + 1]
                else:
                    position, velocity = q[i] + dq[i] * fraction, interval_velocity[i]
                t = float(offset + dt[i] * fraction)
                points.append(TrajectoryPoint(tuple(position), t, tuple(velocity)))
            offset += float(dt[i])
        return JointTrajectory(names, tuple(points))

    @staticmethod
    def _trajectory_diagnostics(trajectory: JointTrajectory) -> dict[str, Any]:
        steps = np.diff(trajectory.positions_array(), axis=0)
        return {
            "duration_s": trajectory.duration_s,
            "points": len(trajectory.points),
            "joint_path_length_rad": float(np.sum(np.linalg.norm(steps, axis=1))),
            "max_joint_step_rad": float(np.max(np.abs(steps))) if steps.size else 0.0,
        }
