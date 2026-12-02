"""Capability stack: functional modeling, capability compilation and publication.

Layering (top to bottom):

* ``gateway``     -- publishes certified, versioned, permissioned capabilities as
                     MCP tools (and a loopback REST mirror).
* ``compiler``    -- Discover, Experiment, Evaluate, Certify, Publish. Chooses the
                     cheapest backend that certifies: classical planning first,
                     then agent-generated programs, then learned policies.
* ``functional``  -- discovers what unfamiliar interface elements do by acting on
                     them and watching observable channels.
* ``planning``    -- motion planners behind one protocol (MuJoCo-native classical
                     planner; MoveIt 2 through ROS 2 when a ROS runtime exists).
* ``types``       -- ROS 2-shaped joint state / trajectory messages and the
                     ``ArmDevice`` protocol shared by simulated and ROS devices.

Authority boundary: everything in this package runs at the ``simulation`` tier.
Nothing here opens a camera or serial port or commands physical motion. A
physical request is refused with a pointer to the reviewed
:mod:`sim2claw.physical_gateway` procedures; certification in simulation is a
simulation-class proof and is never relabeled as physical success.
"""

from __future__ import annotations

from .types import (
    AuthorityTier,
    ExecutionResult,
    ExecutionStatus,
    JointState,
    JointTrajectory,
    PlanResult,
    TrajectoryPoint,
)

__all__ = [
    "AuthorityTier",
    "ExecutionResult",
    "ExecutionStatus",
    "JointState",
    "JointTrajectory",
    "PlanResult",
    "TrajectoryPoint",
]
