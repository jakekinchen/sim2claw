#!/usr/bin/env python3
"""Loopback HTTP/JSON bridge from sim2claw to MoveIt 2 ``move_group``.

Runs inside the pixi ROS 2 environment (rclpy + moveit_msgs) next to a
planning-only ``move_group``; ``ros2/launch_moveit.sh`` starts it. It never
executes a trajectory, publishes no joint commands and opens no device: it
only calls the move_group planning services and returns their answers.

Endpoints (JSON bodies, 127.0.0.1 only):

* ``GET /health`` -- bridge identity and whether every move_group service is
  ready (``move_group_ready``).
* ``POST /scene`` -- replace the world collision objects through
  ``/apply_planning_scene``. Body: ``objects`` (from
  ``sim2claw.capability.ros.description.planning_scene_objects``), optional
  ``allowed`` (object ids the robot may touch, e.g. a button to press),
  optional ``robot_state`` (``{"name": [...], "position": [...]}``, e.g. the
  gripper) and optional ``padding_m`` (robot link padding).
* ``POST /plan`` -- ``/plan_kinematic_path``. Body: ``start`` (five arm
  joints) and ``goal``: ``{"joints": [...]}`` or ``{"position": [x, y, z],
  "approach_axis": [ax, ay, az] | null, "position_tolerance_m": 0.001,
  "axis_tolerance_rad": 0.15}``. The approach axis is the world direction of
  ``tool_link`` +z; rotation about it is free.
* ``POST /cartesian`` -- straight tool-point lines through ``waypoints``
  (metres) via ``/compute_cartesian_path``, guided by seeded ``/compute_ik``
  steps so the requested poses are reachable for a five-joint arm, with an
  optional ``approach_axis`` path constraint. Success needs the full path
  (``fraction`` 1.0).
* ``POST /ik`` -- ``/compute_ik`` for a tool position (optional approach
  axis), seeded from ``seed``.

Trajectories come back as ``{"joint_names": [...], "points": [{"positions",
"velocities", "time_from_start_s"}]}``, time-parameterized by MoveIt.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from moveit_msgs.msg import (
    AllowedCollisionMatrix,
    CollisionObject,
    Constraints,
    JointConstraint,
    LinkPadding,
    MotionPlanRequest,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningScene,
    PlanningSceneComponents,
    PositionConstraint,
    PositionIKRequest,
    RobotState,
)
from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetCartesianPath,
    GetMotionPlan,
    GetPlanningScene,
    GetPositionFK,
    GetPositionIK,
)
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

HOST = "127.0.0.1"
SUCCESS = MoveItErrorCodes.SUCCESS
ERROR_NAMES = {
    value: name
    for name, value in vars(MoveItErrorCodes).items()
    if name.isupper() and isinstance(value, int)
}
PRIMITIVES = {
    "box": SolidPrimitive.BOX,
    "sphere": SolidPrimitive.SPHERE,
    "cylinder": SolidPrimitive.CYLINDER,
}


class BridgeError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _floats(values: Any, length: int | None, label: str) -> list[float]:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise BridgeError(400, f"{label} must be a list of numbers") from exc
    if length is not None and len(out) != length:
        raise BridgeError(400, f"{label} needs {length} values, got {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise BridgeError(400, f"{label} contains a non-finite value")
    return out


def _seconds(duration: Duration) -> float:
    return float(duration.sec) + float(duration.nanosec) * 1e-9


def _duration(seconds: float) -> Duration:
    whole = int(math.floor(seconds))
    return Duration(sec=whole, nanosec=int(round((seconds - whole) * 1e9)))


def _quat_z_to(axis: list[float]) -> Quaternion:
    """A quaternion whose rotated +z is ``axis`` (rotation about it arbitrary)."""

    norm = math.sqrt(sum(a * a for a in axis))
    if norm < 1e-9:
        raise BridgeError(400, "approach_axis must be non-zero")
    z = [a / norm for a in axis]
    ref = [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0]
    x = [ref[i] - z[i] * sum(ref[j] * z[j] for j in range(3)) for i in range(3)]
    xn = math.sqrt(sum(v * v for v in x))
    x = [v / xn for v in x]
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    m = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w, qx, qy, qz = 0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w, qx, qy, qz = (m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w, qx, qy, qz = (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w, qx, qy, qz = (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s
    return Quaternion(x=qx, y=qy, z=qz, w=w)


def _trajectory_json(robot_trajectory) -> dict[str, Any]:
    jt = robot_trajectory.joint_trajectory
    return {
        "joint_names": list(jt.joint_names),
        "points": [
            {
                "positions": list(p.positions),
                "velocities": list(p.velocities),
                "time_from_start_s": _seconds(p.time_from_start),
            }
            for p in jt.points
        ],
    }


class MoveItBridge:
    def __init__(self, config: dict[str, Any]) -> None:
        self.arm = config["arm"]
        self.group = config["group"]
        self.frame = config["planning_frame"]
        self.tool_link = config["tool_link"]
        self.arm_joints = list(config["arm_joints"])
        self.gripper_joint = config["gripper_joint"]
        self.links = list(config["links"])
        self.pipeline = config["pipeline"]
        self.planner = config["planner"]
        self.node = rclpy.create_node(f"sim2claw_moveit_bridge_{self.arm}")
        self.clients = {
            "apply_planning_scene": self.node.create_client(ApplyPlanningScene, "/apply_planning_scene"),
            "get_planning_scene": self.node.create_client(GetPlanningScene, "/get_planning_scene"),
            "plan_kinematic_path": self.node.create_client(GetMotionPlan, "/plan_kinematic_path"),
            "compute_cartesian_path": self.node.create_client(GetCartesianPath, "/compute_cartesian_path"),
            "compute_ik": self.node.create_client(GetPositionIK, "/compute_ik"),
            "compute_fk": self.node.create_client(GetPositionFK, "/compute_fk"),
        }
        self.scene_lock = threading.Lock()
        self.round_trip_ok = False
        # Joints outside the planning group (the gripper) held at a known
        # value in every start state; /scene ``robot_state`` updates them.
        self.held_joints = {self.gripper_joint: float(config.get("gripper_default", 0.0))}

    # -- ROS plumbing -------------------------------------------------------

    def call(self, service: str, request: Any, timeout_s: float, attempts: int = 2) -> Any:
        """Call a move_group service; a lost response is retried once.

        Every service used here is idempotent (scene updates replace, plans
        and kinematics queries have no side effects), so a request whose
        response never arrives (a DDS matching race) is simply sent again.
        """

        client = self.clients[service]
        if not client.wait_for_service(timeout_sec=min(timeout_s, 5.0)):
            raise BridgeError(503, f"move_group service /{service} is not available")
        for _ in range(attempts):
            future = client.call_async(request)
            done = threading.Event()
            future.add_done_callback(lambda _f, event=done: event.set())
            if done.wait(timeout_s):
                return future.result()
            client.remove_pending_request(future)
        raise BridgeError(504, f"/{service} did not answer within {timeout_s:.1f} s ({attempts} tries)")

    def move_group_ready(self, ready: dict[str, bool]) -> bool:
        """All services discovered and one real round trip answered.

        Discovery alone can report a stale or half-matched server, so the
        first ready check also makes a cheap ``/get_planning_scene`` call.
        """

        if self.round_trip_ok:
            return all(ready.values())
        if not all(ready.values()):
            return False
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.SCENE_SETTINGS
        try:
            self.call("get_planning_scene", request, timeout_s=2.0, attempts=1)
        except BridgeError:
            return False
        self.round_trip_ok = True
        return True

    def health(self) -> dict[str, Any]:
        ready = {name: client.service_is_ready() for name, client in self.clients.items()}
        return {
            "ok": True,
            "arm": self.arm,
            "group": self.group,
            "planning_frame": self.frame,
            "tool_link": self.tool_link,
            "arm_joints": self.arm_joints,
            "services": ready,
            "move_group_ready": self.move_group_ready(ready),
            "held_joints": dict(self.held_joints),
            "execution": "disabled",
        }

    def start_state(self, payload: dict[str, Any]) -> RobotState:
        names = list(self.arm_joints)
        positions = _floats(payload.get("start"), len(names), "start")
        held = dict(self.held_joints)
        if payload.get("gripper") is not None:
            held[self.gripper_joint] = _floats([payload["gripper"]], 1, "gripper")[0]
        for name, value in held.items():
            names.append(name)
            positions.append(value)
        # A complete (non-diff) state: move_group then does not wait for
        # /joint_states, which nothing publishes in this planning-only stack.
        state = RobotState()
        state.is_diff = False
        state.joint_state = JointState(name=names, position=positions)
        return state

    def position_constraint(self, position: list[float], tolerance: float) -> PositionConstraint:
        constraint = PositionConstraint()
        constraint.header.frame_id = self.frame
        constraint.link_name = self.tool_link
        region = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[tolerance])
        constraint.constraint_region.primitives = [region]
        constraint.constraint_region.primitive_poses = [
            Pose(position=Point(x=position[0], y=position[1], z=position[2]))
        ]
        constraint.weight = 1.0
        return constraint

    def axis_constraint(self, axis: list[float], tolerance: float) -> OrientationConstraint:
        # XYZ Euler error R = Rx(a) Ry(b) Rz(c): the tilt of tool +z depends
        # only on a and b (cos tilt = cos a cos b), so |a|, |b| <= tol / sqrt(2)
        # keeps the tilt within ``tolerance``; c (about the tool axis) is free.
        per_axis = tolerance / math.sqrt(2.0)
        constraint = OrientationConstraint()
        constraint.header.frame_id = self.frame
        constraint.link_name = self.tool_link
        constraint.orientation = _quat_z_to(axis)
        constraint.absolute_x_axis_tolerance = per_axis
        constraint.absolute_y_axis_tolerance = per_axis
        constraint.absolute_z_axis_tolerance = math.pi
        constraint.parameterization = OrientationConstraint.XYZ_EULER_ANGLES
        constraint.weight = 1.0
        return constraint

    @staticmethod
    def error(code: int) -> str:
        return ERROR_NAMES.get(int(code), f"UNKNOWN_{int(code)}")

    # -- endpoints ----------------------------------------------------------

    def scene(self, payload: dict[str, Any]) -> dict[str, Any]:
        timeout = float(payload.get("timeout_s", 10.0))
        scene = PlanningScene()
        scene.is_diff = True
        objects = []
        if payload.get("replace", True):
            clear = CollisionObject(id="", operation=CollisionObject.REMOVE)
            clear.header.frame_id = self.frame
            objects.append(clear)
        ids = []
        for entry in payload.get("objects", []):
            obj = CollisionObject()
            obj.header.frame_id = entry.get("frame_id", self.frame)
            obj.id = str(entry["id"])
            obj.operation = CollisionObject.ADD
            obj.pose = Pose()  # identity: primitive poses are in the frame
            for prim in entry["primitives"]:
                if prim["type"] not in PRIMITIVES:
                    raise BridgeError(400, f"unsupported primitive {prim['type']!r}")
                obj.primitives.append(
                    SolidPrimitive(
                        type=PRIMITIVES[prim["type"]],
                        dimensions=_floats(prim["dimensions"], None, "dimensions"),
                    )
                )
                p = _floats(prim["position"], 3, "position")
                q = _floats(prim.get("orientation_xyzw", (0, 0, 0, 1)), 4, "orientation_xyzw")
                obj.primitive_poses.append(
                    Pose(
                        position=Point(x=p[0], y=p[1], z=p[2]),
                        orientation=Quaternion(x=q[0], y=q[1], z=q[2], w=q[3]),
                    )
                )
            objects.append(obj)
            ids.append(obj.id)
        scene.world.collision_objects = objects
        held = {}
        if payload.get("robot_state"):
            state = payload["robot_state"]
            names = [str(n) for n in state["name"]]
            positions = _floats(state["position"], len(names), "robot_state.position")
            unknown = [n for n in names if n not in self.held_joints and n not in self.arm_joints]
            if unknown:
                raise BridgeError(400, f"robot_state names unknown joints {unknown}")
            held = {n: v for n, v in zip(names, positions) if n in self.held_joints}
            scene.robot_state.is_diff = True
            scene.robot_state.joint_state = JointState(name=names, position=positions)
        if payload.get("padding_m") is not None:
            padding = _floats([payload["padding_m"]], 1, "padding_m")[0]
            scene.link_padding = [LinkPadding(link_name=link, padding=padding) for link in self.links]
        allowed = payload.get("allowed")
        with self.scene_lock:
            if allowed is not None:
                scene.allowed_collision_matrix = self.allowed_matrix([str(a) for a in allowed], timeout)
            response = self.call(
                "apply_planning_scene", ApplyPlanningScene.Request(scene=scene), timeout
            )
            if response.success:
                self.held_joints.update(held)
        return {
            "success": bool(response.success),
            "objects": ids,
            "allowed": allowed or [],
            "held_joints": dict(self.held_joints),
        }

    def allowed_matrix(self, allowed: list[str], timeout: float) -> AllowedCollisionMatrix:
        """The robot's current ACM plus ``allowed`` objects (allowed with everything).

        MoveIt reports object names inside ``entry_names`` once they have a
        default entry, so every row and column that is not a robot link is
        dropped first; previously allowed objects are thereby forgotten.
        """

        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        current = self.call("get_planning_scene", request, timeout).scene.allowed_collision_matrix
        robot = set(self.links) | {self.frame, self.tool_link}
        keep = [i for i, name in enumerate(current.entry_names) if name in robot]
        matrix = AllowedCollisionMatrix()
        matrix.entry_names = [current.entry_names[i] for i in keep]
        for i in keep:
            row = current.entry_values[i]
            row.enabled = [bool(row.enabled[j]) for j in keep]
            matrix.entry_values.append(row)
        defaults = [
            (name, bool(value))
            for name, value in zip(current.default_entry_names, current.default_entry_values)
            if name in robot
        ]
        matrix.default_entry_names = [n for n, _ in defaults] + allowed
        matrix.default_entry_values = [v for _, v in defaults] + [True] * len(allowed)
        return matrix

    def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        goal = payload.get("goal") or {}
        request = MotionPlanRequest()
        request.group_name = self.group
        request.pipeline_id = self.pipeline
        request.planner_id = str(payload.get("planner", self.planner))
        request.start_state = self.start_state(payload)
        request.num_planning_attempts = int(payload.get("attempts", 1))
        request.allowed_planning_time = float(payload.get("planning_time_s", 5.0))
        request.max_velocity_scaling_factor = float(payload.get("velocity_scaling", 1.0))
        request.max_acceleration_scaling_factor = float(payload.get("acceleration_scaling", 1.0))
        workspace = request.workspace_parameters
        workspace.header.frame_id = self.frame
        workspace.min_corner.x, workspace.min_corner.y, workspace.min_corner.z = -3.0, -3.0, -1.0
        workspace.max_corner.x, workspace.max_corner.y, workspace.max_corner.z = 3.0, 3.0, 3.0
        constraints = Constraints()
        if "joints" in goal:
            tolerance = float(goal.get("joint_tolerance_rad", 1e-3))
            for name, value in zip(self.arm_joints, _floats(goal["joints"], len(self.arm_joints), "goal.joints")):
                constraints.joint_constraints.append(
                    JointConstraint(
                        joint_name=name,
                        position=value,
                        tolerance_above=tolerance,
                        tolerance_below=tolerance,
                        weight=1.0,
                    )
                )
        elif "position" in goal:
            position = _floats(goal["position"], 3, "goal.position")
            constraints.position_constraints.append(
                self.position_constraint(position, float(goal.get("position_tolerance_m", 1e-3)))
            )
            if goal.get("approach_axis") is not None:
                axis = _floats(goal["approach_axis"], 3, "goal.approach_axis")
                constraints.orientation_constraints.append(
                    self.axis_constraint(axis, float(goal.get("axis_tolerance_rad", 0.15)))
                )
        else:
            raise BridgeError(400, "goal needs 'joints' or 'position'")
        request.goal_constraints = [constraints]
        timeout = float(payload.get("timeout_s", request.allowed_planning_time + 5.0))
        started = time.monotonic()
        response = self.call(
            "plan_kinematic_path", GetMotionPlan.Request(motion_plan_request=request), timeout
        ).motion_plan_response
        code = int(response.error_code.val)
        out = {
            "success": code == SUCCESS,
            "error_code": code,
            "error_name": self.error(code),
            "message": response.error_code.message,
            "planning_time_s": float(response.planning_time),
            "service_time_s": time.monotonic() - started,
        }
        if code == SUCCESS:
            out["trajectory"] = _trajectory_json(response.trajectory)
        return out

    def fk(self, state: RobotState, timeout: float) -> Pose:
        """World pose of ``tool_link`` in ``state`` (``/compute_fk``)."""

        request = GetPositionFK.Request()
        request.header.frame_id = self.frame
        request.fk_link_names = [self.tool_link]
        request.robot_state = state
        response = self.call("compute_fk", request, timeout)
        if int(response.error_code.val) != SUCCESS or not response.pose_stamped:
            raise BridgeError(500, f"compute_fk failed: {self.error(response.error_code.val)}")
        return response.pose_stamped[0].pose

    def solve_ik(
        self,
        seed: RobotState,
        position: list[float],
        axis: list[float] | None,
        axis_tolerance: float,
        avoid_collisions: bool,
        ik_timeout_s: float,
    ) -> list[float] | None:
        """Arm joints placing ``tool_link`` at ``position`` (``/compute_ik``).

        KDL solves position only (five joints) starting from ``seed``; an
        approach axis is enforced as an orientation constraint, which makes
        the solver retry from random seeds until it holds or time runs out.
        """

        ik = PositionIKRequest()
        ik.group_name = self.group
        ik.robot_state = seed
        ik.avoid_collisions = avoid_collisions
        ik.ik_link_name = self.tool_link
        ik.pose_stamped = PoseStamped()
        ik.pose_stamped.header.frame_id = self.frame
        ik.pose_stamped.pose.position = Point(x=position[0], y=position[1], z=position[2])
        if axis is not None:
            ik.pose_stamped.pose.orientation = _quat_z_to(axis)
            ik.constraints.orientation_constraints = [self.axis_constraint(axis, axis_tolerance)]
        ik.timeout = _duration(ik_timeout_s)
        response = self.call("compute_ik", GetPositionIK.Request(ik_request=ik), ik_timeout_s + 5.0)
        if int(response.error_code.val) != SUCCESS:
            return None
        lookup = dict(zip(response.solution.joint_state.name, response.solution.joint_state.position))
        return [float(lookup[name]) for name in self.arm_joints]

    def cartesian(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Straight tool-point lines through ``waypoints``.

        MoveIt's Cartesian interpolator checks the full pose (orientation to
        0.01 rad) between steps, but a five-joint arm cannot hold an arbitrary
        orientation while KDL solves position only. So the bridge first walks
        the densified line with seeded, collision-aware IK (rejecting joint
        jumps), reads the tool orientation each solution actually has, and
        hands MoveIt those reachable poses; ``/compute_cartesian_path`` then
        re-solves, validates (collisions, jumps, the approach-axis path
        constraint) and time-parameterizes the path.
        """

        timeout = float(payload.get("timeout_s", 30.0))
        start = self.start_state(payload)
        waypoints = [_floats(w, 3, "waypoint") for w in payload.get("waypoints") or []]
        if not waypoints:
            raise BridgeError(400, "waypoints must be a non-empty list of [x, y, z]")
        max_step = float(payload.get("max_step_m", 0.002))
        if not 0.0 < max_step <= 0.05:
            raise BridgeError(400, "max_step_m must be in (0, 0.05]")
        jump = float(payload.get("revolute_jump_threshold_rad", 0.2))
        avoid = bool(payload.get("avoid_collisions", True))
        axis = payload.get("approach_axis")
        axis = None if axis is None else _floats(axis, 3, "approach_axis")
        axis_tolerance = float(payload.get("axis_tolerance_rad", 0.15))
        ik_timeout = float(payload.get("ik_timeout_s", 0.05))
        started = time.monotonic()

        origin = self.fk(start, timeout).position
        corners = [[origin.x, origin.y, origin.z], *waypoints]
        targets: list[list[float]] = []
        for a, b in zip(corners, corners[1:]):
            length = math.dist(a, b)
            steps = max(1, math.ceil(length / max_step))
            targets += [[a[k] + (b[k] - a[k]) * i / steps for k in range(3)] for i in range(1, steps + 1)]

        joints = _floats(payload.get("start"), len(self.arm_joints), "start")
        guided: list[Pose] = []
        stop_reason = ""
        for target in targets:
            seed = self.start_state({**payload, "start": joints})
            solution = self.solve_ik(seed, target, axis, axis_tolerance, avoid, ik_timeout)
            if solution is None:
                stop_reason = "no collision-free IK solution for the next step"
                break
            if jump > 0 and max(abs(a - b) for a, b in zip(solution, joints)) > jump:
                stop_reason = f"joint jump above {jump:.2f} rad between steps"
                break
            state = self.start_state({**payload, "start": solution})
            pose = self.fk(state, timeout)
            pose.position = Point(x=target[0], y=target[1], z=target[2])
            guided.append(pose)
            joints = solution
        guided_fraction = len(guided) / len(targets)
        out: dict[str, Any] = {
            "success": False,
            "fraction": 0.0,
            "guided_fraction": guided_fraction,
            "steps": len(targets),
            "message": stop_reason,
        }
        if not guided:
            out.update(error_code=0, error_name="NO_PATH")
            out["service_time_s"] = time.monotonic() - started
            return out

        request = GetCartesianPath.Request()
        request.header.frame_id = self.frame
        request.start_state = start
        request.group_name = self.group
        request.link_name = self.tool_link
        request.waypoints = guided
        request.max_step = max_step
        request.jump_threshold = 0.0
        request.revolute_jump_threshold = jump
        request.prismatic_jump_threshold = 0.0
        request.avoid_collisions = avoid
        request.max_velocity_scaling_factor = float(payload.get("velocity_scaling", 1.0))
        request.max_acceleration_scaling_factor = float(payload.get("acceleration_scaling", 1.0))
        if axis is not None:
            request.path_constraints.orientation_constraints = [
                self.axis_constraint(axis, axis_tolerance)
            ]
        response = self.call("compute_cartesian_path", request, timeout)
        code = int(response.error_code.val)
        fraction = float(response.fraction) * guided_fraction
        out.update(
            success=code == SUCCESS and fraction >= 1.0 - 1e-9,
            fraction=fraction,
            error_code=code,
            error_name=self.error(code),
            service_time_s=time.monotonic() - started,
        )
        if not out["message"]:
            out["message"] = response.error_code.message
        if response.solution.joint_trajectory.points:
            out["trajectory"] = _trajectory_json(response.solution)
        return out

    def ik(self, payload: dict[str, Any]) -> dict[str, Any]:
        seed = self.start_state({"start": payload.get("seed"), "gripper": payload.get("gripper")})
        position = _floats(payload.get("position"), 3, "position")
        axis = payload.get("approach_axis")
        solution = self.solve_ik(
            seed,
            position,
            None if axis is None else _floats(axis, 3, "approach_axis"),
            float(payload.get("axis_tolerance_rad", 0.15)),
            bool(payload.get("avoid_collisions", True)),
            float(payload.get("ik_timeout_s", 1.0)),
        )
        if solution is None:
            return {"success": False, "error_name": "NO_IK_SOLUTION"}
        return {"success": True, "joints": solution}


def make_handler(bridge: MoveItBridge):
    routes = {
        "/scene": bridge.scene,
        "/plan": bridge.plan,
        "/cartesian": bridge.cartesian,
        "/ik": bridge.ik,
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "sim2claw-moveit-bridge/1"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if self.path == "/health":
                self._send(200, bridge.health())
            else:
                self._send(404, {"error": f"unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            route = routes.get(self.path)
            if route is None:
                self._send(404, {"error": f"unknown endpoint {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise BridgeError(400, "body must be a JSON object")
                self._send(200, route(payload))
            except BridgeError as exc:
                self._send(exc.status, {"success": False, "error": str(exc)})
            except (KeyError, TypeError, ValueError) as exc:
                self._send(400, {"success": False, "error": f"bad request: {exc!r}"})
            except Exception as exc:  # report, keep serving
                self._send(500, {"success": False, "error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stderr.write(f"[bridge] {self.address_string()} {format % args}\n")

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="sim2claw MoveIt 2 HTTP bridge (planning only)")
    parser.add_argument("--config", required=True, type=Path, help="generated bridge.json")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    try:
        from rclpy.signals import SignalHandlerOptions

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:  # older rclpy
        rclpy.init()
    bridge = MoveItBridge(config)
    executor = SingleThreadedExecutor()
    executor.add_node(bridge.node)
    spinner = threading.Thread(target=executor.spin, name="rclpy-spin", daemon=True)
    spinner.start()
    server = ThreadingHTTPServer((HOST, args.port), make_handler(bridge))
    server.daemon_threads = True

    def stop(signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    sys.stderr.write(f"[bridge] serving arm {bridge.arm} on http://{HOST}:{args.port}\n")
    sys.stderr.flush()
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        executor.shutdown()
        bridge.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
