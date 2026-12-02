"""Simulated arm device: the capability lab's arm behind :class:`ArmDevice`.

``SimArmDevice`` drives the lab arm's MuJoCo position actuators the way a
``FollowJointTrajectory`` controller would: it samples the trajectory at every
physics step, holds joints the trajectory omits at their current command, then
settles. Execution stops at the first new disallowed contact (``COLLISION``) or
when tracking error exceeds the limit (``ABORTED``); on either the arm holds
where it is. The SO-101 actuators are P-only, so the arm sags slightly under
gravity; there is no gravity compensation here and callers that need accuracy
correct from measured joint state.

Contact rule. A disallowed contact pair (see
:meth:`CapabilityLab.disallowed_contacts`) that is already present when a
motion (``execute`` or ``hold``) starts is tolerated while it persists, unless
its penetration grows by more than :data:`PENETRATION_TOLERANCE_M` or its
normal force by more than :data:`FORCE_TOLERANCE_N` beyond their values at the
start. Any other pair, including a tolerated pair that separated and then
touched again, stops the motion with ``COLLISION``. So after a collision a
retreat out of contact succeeds, while pushing further in does not (contacts
are stiff, so pushing shows up as force long before depth).

Authority: ``tier`` is ``SIMULATION``; nothing here reaches hardware.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .lab import CapabilityLab, ContactPair
from .types import (
    AuthorityTier,
    ExecutionResult,
    ExecutionStatus,
    JointState,
    JointTrajectory,
    TrajectoryPoint,
)

PENETRATION_TOLERANCE_M = 0.001
FORCE_TOLERANCE_N = 5.0


class SimArmDevice:
    """One lab arm as an :class:`~sim2claw.capability.types.ArmDevice`."""

    tier = AuthorityTier.SIMULATION

    def __init__(self, lab: CapabilityLab) -> None:
        self.lab = lab
        self.arm = lab.arm
        self.joint_names = lab.joint_names
        self.last_trace: list[dict[str, Any]] = []

    def joint_state(self) -> JointState:
        return self.lab.joint_state()

    def observe(self) -> dict[str, Any]:
        return self.lab.observe()

    def execute(
        self,
        trajectory: JointTrajectory,
        *,
        settle_s: float = 0.3,
        max_tracking_error_rad: float = 0.35,
    ) -> ExecutionResult:
        """Follow ``trajectory`` then hold its last point for ``settle_s``.

        Like a ROS joint-trajectory controller, a first point with
        ``time_from_start_s > 0`` is reached by interpolating from the current
        command. Tracking error is measured on the trajectory's joints against
        the command at each step. Contacts follow the module's contact rule.
        Arm self-contacts are not disallowed, so a self-jammed arm can finish
        ``SUCCEEDED`` short of its goal; callers check ``final_state``.
        ``last_trace`` is replaced with one ``{"time_s", "lamp_a", "lamp_b",
        "lamp_c"}`` entry per physics step.
        """

        self.last_trace = []
        problem = self.validate(trajectory)
        if problem:
            return ExecutionResult(
                ExecutionStatus.REJECTED, self.joint_state(), message=problem
            )
        columns = [self.joint_names.index(name) for name in trajectory.joint_names]
        command = self.lab.command()
        if trajectory.points[0].time_from_start_s > 0.0:
            start = TrajectoryPoint(tuple(command[columns]), 0.0)
            trajectory = JointTrajectory(
                trajectory.joint_names, (start, *trajectory.points)
            )

        dt = float(self.lab.model.opt.timestep)
        motion_steps = math.ceil(trajectory.duration_s / dt - 1e-9)
        settle_steps = max(0, round(settle_s / dt))
        tolerated = self.lab.disallowed_contact_pairs()
        worst = 0.0
        for step in range(1, motion_steps + settle_steps + 1):
            command[columns] = trajectory.sample(step * dt)
            self.lab.set_command(command)
            contacts = self.step_checked(tolerated)
            if contacts:
                return self._collision(contacts, worst)
            measured = self.joint_state().positions()
            error = float(np.max(np.abs(measured[columns] - command[columns])))
            worst = max(worst, error)
            if error > max_tracking_error_rad:
                self.hold_measured()
                return ExecutionResult(
                    ExecutionStatus.ABORTED,
                    self.joint_state(),
                    message=(
                        f"tracking error {error:.3f} rad exceeds "
                        f"{max_tracking_error_rad:.3f} rad"
                    ),
                    max_tracking_error_rad=worst,
                )
        return ExecutionResult(
            ExecutionStatus.SUCCEEDED,
            self.joint_state(),
            max_tracking_error_rad=worst,
        )

    def hold(self, seconds: float) -> ExecutionResult:
        """Keep the current commands for ``seconds``, appending to ``last_trace``.

        Returns ``SUCCEEDED``, or ``COLLISION`` (and stops, holding the
        measured pose) at the first new disallowed contact under the module's
        contact rule.
        """

        steps = max(0, round(seconds / float(self.lab.model.opt.timestep)))
        tolerated = self.lab.disallowed_contact_pairs()
        for _ in range(steps):
            contacts = self.step_checked(tolerated)
            if contacts:
                return self._collision(contacts, 0.0)
        return ExecutionResult(ExecutionStatus.SUCCEEDED, self.joint_state())

    def step_checked(
        self, tolerated: dict[str, ContactPair], *, record: bool = True
    ) -> list[str]:
        """Step physics once and return the contacts the contact rule does not allow.

        ``tolerated`` (pair -> its :class:`ContactPair` when the motion
        started, from :meth:`CapabilityLab.disallowed_contact_pairs`) is
        updated in place: pairs that separate are dropped. With ``record`` the
        step's lamp states are appended to ``last_trace``.
        """

        self.lab.step(1)
        if record:
            entry: dict[str, Any] = {"time_s": float(self.lab.data.time)}
            entry.update(self.lab.lamp_states())
            self.last_trace.append(entry)
        current = self.lab.disallowed_contact_pairs()
        for name in [name for name in tolerated if name not in current]:
            del tolerated[name]
        return [
            name
            for name, pair in current.items()
            if name not in tolerated
            or pair.distance_m < tolerated[name].distance_m - PENETRATION_TOLERANCE_M
            or pair.normal_force_n > tolerated[name].normal_force_n + FORCE_TOLERANCE_N
        ]

    def _collision(self, contacts: list[str], worst: float) -> ExecutionResult:
        self.hold_measured()
        return ExecutionResult(
            ExecutionStatus.COLLISION,
            self.joint_state(),
            message=f"disallowed contact at t={self.lab.data.time:.3f}s",
            disallowed_contacts=tuple(contacts),
            max_tracking_error_rad=worst,
        )

    def validate(self, trajectory: JointTrajectory) -> str:
        """Why :meth:`execute` would reject ``trajectory`` (``""`` if it would
        not): no joints, unknown or repeated joints, targets outside the joint
        ranges."""

        names = trajectory.joint_names
        if not names:
            return "trajectory names no joints"
        unknown = [name for name in names if name not in self.joint_names]
        if unknown:
            return f"unknown joints {unknown}; this device drives {list(self.joint_names)}"
        if len(set(names)) != len(names):
            return "trajectory names a joint more than once"
        positions = trajectory.positions_array()
        for column, name in enumerate(names):
            low, high = self.lab.joint_limits[self.joint_names.index(name)]
            values = positions[:, column]
            if np.any(values < low) or np.any(values > high):
                return (
                    f"{name} target outside its range [{low:.4f}, {high:.4f}] rad: "
                    f"min {values.min():.4f}, max {values.max():.4f}"
                )
        return ""

    def hold_measured(self, joints: Sequence[str] | None = None) -> None:
        """Command ``joints`` (default: all six) to their measured positions;
        the other commands are left as they are."""

        measured = self.joint_state().positions()
        if joints is None:
            self.lab.set_command(measured)
            return
        columns = [self.joint_names.index(name) for name in joints]
        command = self.lab.command()
        command[columns] = measured[columns]
        self.lab.set_command(command)


__all__ = ["FORCE_TOLERANCE_N", "PENETRATION_TOLERANCE_M", "SimArmDevice"]
