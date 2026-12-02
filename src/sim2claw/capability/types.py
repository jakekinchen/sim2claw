"""ROS 2-shaped messages and the device / planner protocols.

The dataclasses mirror ``sensor_msgs/JointState``,
``trajectory_msgs/JointTrajectory`` and the ``control_msgs/FollowJointTrajectory``
result so that a simulated device, a ROS 2 device and a MoveIt planner are
interchangeable behind :class:`ArmDevice` and :class:`MotionPlanner`. Field
names follow the ROS messages; times are float seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np


class AuthorityTier(str, Enum):
    """Where an action may run. Only ``SIMULATION`` is executable here."""

    SIMULATION = "simulation"
    PHYSICAL = "physical"


def _floats(values: Sequence[float] | np.ndarray, label: str) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)
    if any(not np.isfinite(v) for v in out):
        raise ValueError(f"{label} contains a non-finite value")
    return out


@dataclass(frozen=True)
class JointState:
    """``sensor_msgs/JointState`` (positions in rad, gripper in its joint unit)."""

    name: tuple[str, ...]
    position: tuple[float, ...]
    velocity: tuple[float, ...] = ()
    effort: tuple[float, ...] = ()
    stamp_s: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", tuple(self.name))
        object.__setattr__(self, "position", _floats(self.position, "position"))
        object.__setattr__(self, "velocity", _floats(self.velocity, "velocity"))
        object.__setattr__(self, "effort", _floats(self.effort, "effort"))
        if len(self.position) != len(self.name):
            raise ValueError("JointState position and name lengths differ")
        for label, values in (("velocity", self.velocity), ("effort", self.effort)):
            if values and len(values) != len(self.name):
                raise ValueError(f"JointState {label} and name lengths differ")

    def positions(self, names: Sequence[str] | None = None) -> np.ndarray:
        """Positions as an array, optionally reordered to ``names``."""

        if names is None:
            return np.asarray(self.position, dtype=float)
        lookup = dict(zip(self.name, self.position))
        return np.asarray([lookup[n] for n in names], dtype=float)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": list(self.name),
            "position": list(self.position),
            "velocity": list(self.velocity),
            "effort": list(self.effort),
            "stamp_s": self.stamp_s,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "JointState":
        return cls(
            name=tuple(payload["name"]),
            position=tuple(payload["position"]),
            velocity=tuple(payload.get("velocity", ())),
            effort=tuple(payload.get("effort", ())),
            stamp_s=float(payload.get("stamp_s", 0.0)),
        )


@dataclass(frozen=True)
class TrajectoryPoint:
    """``trajectory_msgs/JointTrajectoryPoint``."""

    positions: tuple[float, ...]
    time_from_start_s: float
    velocities: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", _floats(self.positions, "positions"))
        object.__setattr__(self, "velocities", _floats(self.velocities, "velocities"))
        if not np.isfinite(self.time_from_start_s) or self.time_from_start_s < 0:
            raise ValueError("time_from_start_s must be finite and non-negative")


@dataclass(frozen=True)
class JointTrajectory:
    """``trajectory_msgs/JointTrajectory`` with strictly increasing times."""

    joint_names: tuple[str, ...]
    points: tuple[TrajectoryPoint, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "joint_names", tuple(self.joint_names))
        object.__setattr__(self, "points", tuple(self.points))
        if not self.points:
            raise ValueError("JointTrajectory needs at least one point")
        width = len(self.joint_names)
        previous = -1.0
        for point in self.points:
            if len(point.positions) != width:
                raise ValueError("trajectory point width differs from joint_names")
            if point.velocities and len(point.velocities) != width:
                raise ValueError("trajectory velocity width differs from joint_names")
            if point.time_from_start_s <= previous:
                raise ValueError("trajectory times must be strictly increasing")
            previous = point.time_from_start_s

    @property
    def duration_s(self) -> float:
        return self.points[-1].time_from_start_s

    def positions_array(self) -> np.ndarray:
        return np.asarray([p.positions for p in self.points], dtype=float)

    def times_array(self) -> np.ndarray:
        return np.asarray([p.time_from_start_s for p in self.points], dtype=float)

    def sample(self, t: float) -> np.ndarray:
        """Piecewise-linear position at time ``t`` (clamped to the ends)."""

        times = self.times_array()
        positions = self.positions_array()
        if t <= times[0]:
            return positions[0].copy()
        if t >= times[-1]:
            return positions[-1].copy()
        return np.asarray(
            [np.interp(t, times, positions[:, j]) for j in range(positions.shape[1])]
        )

    def then(self, other: "JointTrajectory") -> "JointTrajectory":
        """Concatenate ``other`` after this trajectory (same joints)."""

        if other.joint_names != self.joint_names:
            raise ValueError("cannot concatenate trajectories over different joints")
        offset = self.duration_s
        points = list(self.points)
        for point in other.points:
            shifted = point.time_from_start_s + offset
            if shifted <= points[-1].time_from_start_s:
                continue  # drop a duplicate junction sample
            points.append(
                TrajectoryPoint(point.positions, shifted, point.velocities)
            )
        return JointTrajectory(self.joint_names, tuple(points))

    def to_json(self) -> dict[str, Any]:
        return {
            "joint_names": list(self.joint_names),
            "points": [
                {
                    "positions": list(p.positions),
                    "velocities": list(p.velocities),
                    "time_from_start_s": p.time_from_start_s,
                }
                for p in self.points
            ],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "JointTrajectory":
        return cls(
            joint_names=tuple(payload["joint_names"]),
            points=tuple(
                TrajectoryPoint(
                    positions=tuple(p["positions"]),
                    velocities=tuple(p.get("velocities", ())),
                    time_from_start_s=float(p["time_from_start_s"]),
                )
                for p in payload["points"]
            ),
        )


class ExecutionStatus(str, Enum):
    """Mirrors ``FollowJointTrajectory`` result codes plus safety outcomes."""

    SUCCEEDED = "succeeded"
    ABORTED = "aborted"  # tracking error or controller fault
    REJECTED = "rejected"  # invalid goal, refused before motion
    COLLISION = "collision"  # disallowed contact during execution
    REFUSED_AUTHORITY = "refused_authority"  # tier not permitted


@dataclass(frozen=True)
class ExecutionResult:
    status: ExecutionStatus
    final_state: JointState | None
    message: str = ""
    disallowed_contacts: tuple[str, ...] = ()
    max_tracking_error_rad: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status is ExecutionStatus.SUCCEEDED


@runtime_checkable
class ArmDevice(Protocol):
    """One arm as seen by a capability program.

    A simulated arm, a ROS 2 arm and (later, behind the reviewed gateway) a
    physical arm all satisfy this protocol. ``joint_names`` are the workcell's
    prefixed joint names, arm joints first and the gripper last (for example
    ``left_shoulder_pan`` ... ``left_wrist_roll``, ``left_gripper``).
    ``execute`` accepts a trajectory over any subset of ``joint_names``; joints
    it omits hold their current command. ``observe`` returns every observable
    channel the device exposes (for the interface panel these are lamp states
    such as ``{"lamp_a": False}``) plus ``"joint_state"``.
    """

    arm: str
    joint_names: tuple[str, ...]
    tier: AuthorityTier

    def joint_state(self) -> JointState: ...

    def execute(self, trajectory: JointTrajectory) -> ExecutionResult: ...

    def observe(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class PlanResult:
    success: bool
    planner_id: str
    trajectory: JointTrajectory | None = None
    planning_time_s: float = 0.0
    message: str = ""
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class MotionPlanner(Protocol):
    """Collision-aware planning for one arm of a known workcell.

    ``q_start`` / ``q_goal`` hold the five arm joints of ``arm`` in workcell
    order (``<arm>_shoulder_pan`` ... ``<arm>_wrist_roll``); returned
    trajectories name those five prefixed joints and never move the gripper.
    Positions are world-frame metres of the arm's tool point; an
    ``approach_axis`` is the unit world direction the tool should point along
    (for a downward press, ``(0, 0, -1)``).

    Optional scene hook (not part of the protocol check): a planner may also
    define ``set_scene_qpos(qpos)``, taking a full ``model.nq`` state of the
    workcell it plans in; callers that run a live simulation (the action
    primitives) call it before every plan so moved objects are where they
    really are. A planner without it plans against the scene it was given.
    """

    planner_id: str

    def plan_to_joint(
        self, arm: str, q_start: Sequence[float], q_goal: Sequence[float]
    ) -> PlanResult: ...

    def plan_to_pose(
        self,
        arm: str,
        q_start: Sequence[float],
        target_position: Sequence[float],
        approach_axis: Sequence[float] | None = None,
    ) -> PlanResult: ...

    def plan_cartesian(
        self,
        arm: str,
        q_start: Sequence[float],
        waypoints: Sequence[Sequence[float]],
        approach_axis: Sequence[float] | None = None,
    ) -> PlanResult: ...
