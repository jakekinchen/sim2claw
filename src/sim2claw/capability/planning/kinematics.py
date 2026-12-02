"""Kinematics and collision queries for one SO-101 arm of a compiled MuJoCo model.

Everything here works on a ``mujoco.MjModel`` alone (no panel, scene-builder
or device code) and keeps its own private ``mujoco.MjData`` so queries never
disturb a live simulation.

Tool point. :class:`ArmKinematics` uses the ``<arm>_press_tip`` site when the
model has one and falls back to ``<arm>_gripperframe``. The tool *axis* is the
site's local +z axis, except for the ``<arm>_gripperframe`` fallback: that
site's +z runs across the jaws (fixed jaw to moving jaw), and the direction
the gripper points (wrist toward fingertips, the negated ``wrist_roll`` axis)
is the site's local +x axis, so that is the tool axis used there.

Collision semantics. :class:`CollisionChecker` reports a contact when one geom
belongs to the arm (the subtree rooted at ``<arm>_base``) and the other geom
belongs to neither the arm nor one of ``allowed_bodies`` (exact body names, not
their subtrees), and their signed distance is below ``margin_m``. The arm's own
self-contacts are ignored. Everything that is not the planned arm -- including
the other arm, held at its scene pose -- is an obstacle.
"""

from __future__ import annotations

import copy
import functools
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import mujoco
import numpy as np


ARM_JOINT_SUFFIXES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
GRIPPER_SUFFIX = "gripper"
PRESS_TIP_SUFFIX = "press_tip"
GRIPPERFRAME_SUFFIX = "gripperframe"

# DLS inverse kinematics parameters.
_IK_MAX_ITERATIONS = 120
_IK_POSITION_DAMPING_SQ = 1e-4  # (m)^2
_IK_AXIS_DAMPING_SQ = 1e-3
_IK_PINV_RCOND = 1e-3
_IK_MAX_CARTESIAN_STEP_M = 0.05
_IK_MAX_AXIS_STEP_RAD = 0.5
_IK_MAX_JOINT_STEP_RAD = 0.25
_IK_AXIS_GAIN = 1.0
_IK_STALL_RAD = 1e-7
_IK_REFINE_FRACTION = 0.01  # keep iterating until errors fall below 1 % of tolerance
_IK_PROGRESS_WINDOW = 15  # give up an attempt that improved < 2 % over this many iterations
_IK_PROGRESS_RATIO = 0.98


def arm_joint_names(arm: str) -> tuple[str, ...]:
    """The five prefixed arm joints of ``arm`` in workcell order."""

    return tuple(f"{arm}_{suffix}" for suffix in ARM_JOINT_SUFFIXES)


def _require_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, kind, name)
    if obj_id < 0:
        raise ValueError(f"model has no {kind.name.removeprefix('mjOBJ_').lower()} named {name!r}")
    return int(obj_id)


def _arm_joint_ids(model: mujoco.MjModel, arm: str) -> np.ndarray:
    ids = []
    for name in arm_joint_names(arm):
        joint_id = _require_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"arm joint {name!r} is not a hinge joint")
        ids.append(joint_id)
    return np.asarray(ids, dtype=int)


def _joint_limits(model: mujoco.MjModel, joint_ids: np.ndarray) -> np.ndarray:
    limits = np.empty((len(joint_ids), 2), dtype=float)
    for row, joint_id in enumerate(joint_ids):
        if model.jnt_limited[joint_id]:
            limits[row] = model.jnt_range[joint_id]
        else:
            limits[row] = (-math.pi, math.pi)
    return limits


def arm_body_ids(model: mujoco.MjModel, arm: str) -> np.ndarray:
    """Bodies of ``arm``: the subtree rooted at its topmost ``<arm>_`` ancestor.

    Starting from the body that carries ``<arm>_shoulder_pan``, walk up while
    the parent is not the world and is still named with the ``<arm>_`` prefix
    (this reaches ``<arm>_base``), then take that body's whole subtree.
    """

    joint_id = _require_id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_shoulder_pan")
    root = int(model.jnt_bodyid[joint_id])
    while True:
        parent = int(model.body_parentid[root])
        if parent == 0 or not model.body(parent).name.startswith(f"{arm}_"):
            break
        root = parent
    in_subtree = np.zeros(model.nbody, dtype=bool)
    in_subtree[root] = True
    for body in range(root + 1, model.nbody):  # parents precede children
        if in_subtree[model.body_parentid[body]]:
            in_subtree[body] = True
    return np.flatnonzero(in_subtree)


def _as_vector(values: Sequence[float] | np.ndarray, size: int, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.shape != (size,):
        raise ValueError(f"{label} must have {size} values, got {array.size}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} contains a non-finite value")
    return array


def _unit(values: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    vector = _as_vector(values, 3, label)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        raise ValueError(f"{label} must be a non-zero direction")
    return vector / norm


@dataclass(frozen=True)
class IKResult:
    """Outcome of :meth:`ArmKinematics.ik`.

    ``q`` is the best configuration found (the first that met both tolerances
    when ``success``). ``axis_error_rad`` is 0.0 when no approach axis was
    requested. ``iterations`` counts damped-least-squares iterations across
    every attempt (seed plus restarts).
    """

    success: bool
    q: np.ndarray
    position_error_m: float
    axis_error_rad: float
    iterations: int


class ArmKinematics:
    """Forward and inverse kinematics of one arm's tool site.

    ``joint_names`` are the five prefixed arm joints; ``limits`` is their
    ``(5, 2)`` range. Only these joints move; the gripper and every other joint
    stay at the model's ``qpos0`` in the private data (none of them affect the
    tool site, which rides on the gripper body).
    """

    def __init__(self, model: mujoco.MjModel, arm: str, tool_site: str | None = None) -> None:
        self.model = model
        self.arm = arm
        self.joint_names = arm_joint_names(arm)
        self._joint_ids = _arm_joint_ids(model, arm)
        self._qpos_adr = model.jnt_qposadr[self._joint_ids].astype(int)
        self.limits = _joint_limits(model, self._joint_ids)
        self.limits.setflags(write=False)
        if tool_site is None:
            press_tip = f"{arm}_{PRESS_TIP_SUFFIX}"
            has_press_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, press_tip) >= 0
            tool_site = press_tip if has_press_tip else f"{arm}_{GRIPPERFRAME_SUFFIX}"
        self.tool_site = tool_site
        self._site_id = _require_id(model, mujoco.mjtObj.mjOBJ_SITE, tool_site)
        if tool_site == f"{arm}_{GRIPPERFRAME_SUFFIX}":
            local_axis = (1.0, 0.0, 0.0)  # gripper pointing direction, see module doc
        else:
            local_axis = (0.0, 0.0, 1.0)
        self.tool_axis_local = np.asarray(local_axis, dtype=float)
        self.tool_axis_local.setflags(write=False)
        self._data = mujoco.MjData(model)
        self._lo = self.limits[:, 0]
        self._hi = self.limits[:, 1]

    # -- forward kinematics -------------------------------------------------

    def _set(self, q: np.ndarray) -> None:
        self._data.qpos[self._qpos_adr] = q
        mujoco.mj_kinematics(self.model, self._data)

    def fk(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """World position ``(3,)`` and rotation ``(3, 3)`` of the tool site."""

        self._set(_as_vector(q, 5, "q"))
        return (
            self._data.site_xpos[self._site_id].copy(),
            self._data.site_xmat[self._site_id].reshape(3, 3).copy(),
        )

    def tool_axis(self, q: Sequence[float]) -> np.ndarray:
        """The tool axis in world coordinates (see the module doc)."""

        _, rotation = self.fk(q)
        return rotation @ self.tool_axis_local

    def _jacobians(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Tool position, translational and rotational Jacobians (hinge joints)."""

        position = self._data.site_xpos[self._site_id]
        axes = self._data.xaxis[self._joint_ids]
        anchors = self._data.xanchor[self._joint_ids]
        jac_pos = np.cross(axes, position - anchors).T
        return position, jac_pos, axes.T

    # -- inverse kinematics -------------------------------------------------

    def ik(
        self,
        target_position: Sequence[float],
        *,
        approach_axis: Sequence[float] | None = None,
        q_seed: Sequence[float] | None = None,
        restarts: int = 8,
        seed: int = 0,
        pos_tol: float = 1e-3,
        axis_tol_rad: float = 0.15,
    ) -> IKResult:
        """Solve for a configuration placing the tool point at ``target_position``.

        Damped least squares on the tool position; when ``approach_axis`` is
        given, aligning the tool axis with it is a gain-weighted secondary task
        solved in the (exact) null space of the position task, so position wins
        when both cannot hold and the axis error is then only minimized.
        Joint limits use active-set clamping: a joint at a limit whose step
        points outward is frozen and the step re-solved; every iterate is
        clipped to the limits. An attempt stops on convergence (errors below
        1 % of the tolerances), a stalled step, no progress over 15 iterations
        or 120 iterations. The first attempt
        starts at ``q_seed`` (or the middle of the joint limits); ``restarts``
        further attempts start at configurations drawn uniformly within the
        limits from ``numpy.random.default_rng(seed)``. Returns on the first
        attempt meeting both tolerances, else the best attempt with
        ``success=False``.
        """

        target = _as_vector(target_position, 3, "target_position")
        axis_goal = None if approach_axis is None else _unit(approach_axis, "approach_axis")
        if restarts < 0:
            raise ValueError("restarts must be non-negative")
        if pos_tol <= 0 or axis_tol_rad <= 0:
            raise ValueError("tolerances must be positive")
        if q_seed is None:
            first = 0.5 * (self._lo + self._hi)
        else:
            first = np.clip(_as_vector(q_seed, 5, "q_seed"), self._lo, self._hi)
        rng = np.random.default_rng(seed)
        seeds = [first] + [rng.uniform(self._lo, self._hi) for _ in range(restarts)]

        best: tuple[float, np.ndarray, float, float] | None = None
        total_iterations = 0
        for start in seeds:
            q, pos_err, axis_err, iterations = self._solve(
                start, target, axis_goal, pos_tol, axis_tol_rad
            )
            total_iterations += iterations
            if pos_err <= pos_tol and (axis_goal is None or axis_err <= axis_tol_rad):
                return IKResult(True, q, pos_err, axis_err, total_iterations)
            score = pos_err / pos_tol + (axis_err / axis_tol_rad if axis_goal is not None else 0.0)
            if best is None or score < best[0]:
                best = (score, q, pos_err, axis_err)
        assert best is not None
        return IKResult(False, best[1], best[2], best[3], total_iterations)

    def _axis_error(self, axis_goal: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        rotation = self._data.site_xmat[self._site_id].reshape(3, 3)
        axis = rotation @ self.tool_axis_local
        cross = np.cross(axis, axis_goal)
        sin_angle = float(np.linalg.norm(cross))
        angle = math.atan2(sin_angle, float(axis @ axis_goal))
        if sin_angle > 1e-9:
            rotation_vector = cross * (min(angle, _IK_MAX_AXIS_STEP_RAD) / sin_angle)
        elif angle > 1.0:  # anti-parallel: rotate about any perpendicular
            perpendicular = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
            rotation_vector = perpendicular / np.linalg.norm(perpendicular) * _IK_MAX_AXIS_STEP_RAD
        else:
            rotation_vector = np.zeros(3)
        return axis, rotation_vector, angle

    def _solve(
        self,
        q0: np.ndarray,
        target: np.ndarray,
        axis_goal: np.ndarray | None,
        pos_tol: float,
        axis_tol: float,
    ) -> tuple[np.ndarray, float, float, int]:
        q = q0.astype(float).copy()
        eye3 = np.eye(3)
        iterations = 0
        progress: list[float] = []
        for iterations in range(1, _IK_MAX_ITERATIONS + 1):
            self._set(q)
            position, jac_pos, jac_rot = self._jacobians()
            error = target - position
            pos_err = float(np.linalg.norm(error))
            if axis_goal is not None:
                axis, rotation_vector, axis_err = self._axis_error(axis_goal)
                # Only rotation perpendicular to the tool axis changes it.
                jac_axis = (eye3 - np.outer(axis, axis)) @ jac_rot
            else:
                axis_err = 0.0
            if pos_err <= _IK_REFINE_FRACTION * pos_tol and (
                axis_goal is None or axis_err <= _IK_REFINE_FRACTION * axis_tol
            ):
                break
            progress.append(pos_err / pos_tol + axis_err / axis_tol)
            if (
                len(progress) > _IK_PROGRESS_WINDOW
                and progress[-1] > 1.0  # not yet near convergence
                and progress[-1] > _IK_PROGRESS_RATIO * progress[-1 - _IK_PROGRESS_WINDOW]
            ):
                break  # stuck (typically against a joint limit); let a restart try
            if pos_err > _IK_MAX_CARTESIAN_STEP_M:
                error = error * (_IK_MAX_CARTESIAN_STEP_M / pos_err)
            # Active-set joint-limit clamping: a joint sitting at a limit whose
            # step would push it further out is frozen and the step re-solved.
            free = np.ones(5, dtype=bool)
            for _ in range(3):
                mask = free.astype(float)
                masked_pos = jac_pos * mask
                jac_pinv = masked_pos.T @ np.linalg.inv(
                    masked_pos @ masked_pos.T + _IK_POSITION_DAMPING_SQ * eye3
                )
                dq = jac_pinv @ error
                if axis_goal is not None:
                    # Exact (undamped) null-space projector of the position
                    # task, so the axis step cannot leak into the position.
                    pinv = np.linalg.pinv(masked_pos, rcond=_IK_PINV_RCOND)
                    null = np.diag(mask) - pinv @ masked_pos
                    masked_axis = jac_axis * mask
                    projected = masked_axis @ null
                    residual = _IK_AXIS_GAIN * rotation_vector - masked_axis @ dq
                    dq = dq + projected.T @ np.linalg.solve(
                        projected @ projected.T + _IK_AXIS_DAMPING_SQ * eye3, residual
                    )
                blocked = free & (
                    ((q <= self._lo + 1e-9) & (dq < 0)) | ((q >= self._hi - 1e-9) & (dq > 0))
                )
                if not blocked.any():
                    break
                free &= ~blocked
            largest = float(np.max(np.abs(dq)))
            if largest > _IK_MAX_JOINT_STEP_RAD:
                dq *= _IK_MAX_JOINT_STEP_RAD / largest
            q_next = np.clip(q + dq, self._lo, self._hi)
            if float(np.max(np.abs(q_next - q))) < _IK_STALL_RAD:
                break
            q = q_next
        # Errors reported for the returned q.
        self._set(q)
        pos_err = float(np.linalg.norm(target - self._data.site_xpos[self._site_id]))
        axis_err = self._axis_error(axis_goal)[2] if axis_goal is not None else 0.0
        return q, pos_err, axis_err, iterations


class CollisionChecker:
    """Contacts between one arm and its surroundings at a joint configuration.

    Keeps a private ``MjData`` holding the scene state (``scene_qpos``,
    default ``model.qpos0``): every joint other than the five arm joints --
    the gripper, the other arm, free objects -- stays at that state. With
    ``margin_m > 0`` a private model copy inflates the arm geoms'
    ``geom_margin`` so that near misses closer than ``margin_m`` count as
    contacts. Each query runs ``mj_kinematics`` + ``mj_collision`` only.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        arm: str,
        *,
        allowed_bodies: Iterable[str] = (),
        margin_m: float = 0.0,
        scene_qpos: Sequence[float] | None = None,
    ) -> None:
        if not math.isfinite(margin_m) or margin_m < 0:
            raise ValueError("margin_m must be finite and non-negative")
        self.arm = arm
        self.margin_m = float(margin_m)
        contact_disabled = bool(
            model.opt.disableflags
            & (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        )
        if margin_m > 0 or contact_disabled:
            model = copy.deepcopy(model)
            model.opt.disableflags &= ~int(
                mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
            )
        self.model = model
        self.joint_names = arm_joint_names(arm)
        joint_ids = _arm_joint_ids(model, arm)
        self._qpos_adr = model.jnt_qposadr[joint_ids].astype(int)
        gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_{GRIPPER_SUFFIX}")
        self._gripper_adr = int(model.jnt_qposadr[gripper_id]) if gripper_id >= 0 else None

        self._arm_bodies = arm_body_ids(model, arm)
        self._arm_geom = np.isin(model.geom_bodyid, self._arm_bodies)
        self.allowed_bodies = tuple(allowed_bodies)
        allowed_ids = [
            _require_id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.allowed_bodies
        ]
        self._allowed_geom = np.isin(model.geom_bodyid, np.asarray(allowed_ids, dtype=int))
        if margin_m > 0:
            model.geom_margin[self._arm_geom] = np.maximum(
                model.geom_margin[self._arm_geom], self.margin_m
            )
        self._data = mujoco.MjData(model)
        self._scene_qpos = model.qpos0.copy()
        if scene_qpos is not None:
            self.set_scene_qpos(scene_qpos)
        else:
            self._data.qpos[:] = self._scene_qpos

    def set_scene_qpos(self, qpos: Sequence[float]) -> None:
        """Hold every non-arm joint at ``qpos`` (a full ``model.nq`` vector)."""

        self._scene_qpos = _as_vector(qpos, self.model.nq, "scene qpos")
        self._data.qpos[:] = self._scene_qpos

    @property
    def scene_gripper(self) -> float | None:
        """The gripper value held during queries that do not pass one."""

        return None if self._gripper_adr is None else float(self._scene_qpos[self._gripper_adr])

    def _collide(self, q: np.ndarray, gripper: float | None) -> np.ndarray:
        """Indices into ``data.contact`` of disallowed contacts at ``q``."""

        data = self._data
        data.qpos[self._qpos_adr] = q
        if self._gripper_adr is not None:
            data.qpos[self._gripper_adr] = (
                self._scene_qpos[self._gripper_adr] if gripper is None else gripper
            )
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_collision(self.model, data)
        if data.ncon == 0:
            return np.empty(0, dtype=int)
        geoms = data.contact.geom[: data.ncon]
        is_arm = self._arm_geom[geoms]
        crossing = is_arm[:, 0] != is_arm[:, 1]
        other = np.where(is_arm[:, 0], geoms[:, 1], geoms[:, 0])
        disallowed = crossing & ~self._allowed_geom[other]
        disallowed &= data.contact.dist[: data.ncon] < self.margin_m
        return np.flatnonzero(disallowed)

    def _label(self, geom: int) -> str:
        body = self.model.body(int(self.model.geom_bodyid[geom])).name
        name = self.model.geom(geom).name or f"geom{geom}"
        return f"{body}:{name}"

    def contacts(self, q: Sequence[float], gripper: float | None = None) -> list[str]:
        """Sorted ``"<arm body>:<geom> <-> <other body>:<geom>"`` contact pairs."""

        hits = self._collide(_as_vector(q, 5, "q"), gripper)
        pairs = set()
        for index in hits:
            g1, g2 = (int(g) for g in self._data.contact.geom[index])
            arm_geom, other_geom = (g1, g2) if self._arm_geom[g1] else (g2, g1)
            pairs.add(f"{self._label(arm_geom)} <-> {self._label(other_geom)}")
        return sorted(pairs)

    def is_free(self, q: Sequence[float], gripper: float | None = None) -> bool:
        return self._collide(_as_vector(q, 5, "q"), gripper).size == 0

    def segment_free(
        self,
        q0: Sequence[float],
        q1: Sequence[float],
        resolution_rad: float = 0.02,
        *,
        gripper: float | None = None,
        include_start: bool = True,
    ) -> bool:
        """Whether the straight joint-space segment ``q0 -> q1`` is free.

        Checks configurations no more than ``resolution_rad`` apart in every
        joint, coarse-to-fine (endpoints, midpoint, quarter points, ...) so a
        blocked segment fails early. ``include_start=False`` skips ``q0`` when
        the caller has already checked it.
        """

        if resolution_rad <= 0:
            raise ValueError("resolution_rad must be positive")
        start = _as_vector(q0, 5, "q0")
        end = _as_vector(q1, 5, "q1")
        delta = end - start
        steps = max(1, int(math.ceil(float(np.max(np.abs(delta))) / resolution_rad)))
        for k in _coarse_to_fine(steps):
            if k == 0 and not include_start:
                continue
            if self._collide(start + delta * (k / steps), gripper).size:
                return False
        return True


@functools.lru_cache(maxsize=512)
def _coarse_to_fine(steps: int) -> tuple[int, ...]:
    """``0..steps`` ordered endpoints first, then by repeated bisection."""

    order = [steps, 0]
    seen = {0, steps}
    queue = [(0, steps)]
    while queue:
        next_queue = []
        for lo, hi in queue:
            if hi - lo < 2:
                continue
            mid = (lo + hi) // 2
            if mid not in seen:
                seen.add(mid)
                order.append(mid)
            next_queue.extend(((lo, mid), (mid, hi)))
        queue = next_queue
    return tuple(order)
