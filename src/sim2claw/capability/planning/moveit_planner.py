"""MoveIt 2 (OMPL) motion planning through the loopback ROS 2 bridge.

:class:`MoveItPlanner` satisfies :class:`sim2claw.capability.types.MotionPlanner`
by calling ``ros2/sim2claw_moveit_bridge.py`` (started by
``ros2/launch_moveit.sh``) over HTTP on the loopback interface, using only
the standard library. MoveIt plans against a URDF/SRDF generated from the
same MuJoCo model (:mod:`sim2claw.capability.ros.description`) and returns
trajectories time-parameterized by its own time-optimal parameterization;
they are converted to :class:`JointTrajectory` over the five prefixed arm
joints and never move the gripper.

Planning only: neither this client nor the bridge executes anything. A plan
is simulation-class evidence and is labelled ``proof_class: "simulation"``.

Plans are **not deterministic**: OMPL's sampling planners in MoveIt expose no
seed, so the same request can return different (equally valid) trajectories
from run to run, and every result carries ``diagnostics["deterministic"] =
False``. Selection and certification must not assume a repeatable
trajectory from this backend (the MuJoCo planner is seeded).

The bridge is launched for one workcell model (``ros2/launch_moveit.sh
--workcell lab|canonical``); its ``/health`` reports the tool site and the
SHA-256 of its URDF. :meth:`MoveItPlanner.sync_scene` refuses a model whose
tool site or URDF differs, and :meth:`MoveItPlanner.available` is False once
the expected tool site is known and the bridge disagrees, so MoveIt's tool
point can never silently differ from the MuJoCo planner's.

Live scene. :meth:`MoveItPlanner.set_scene_qpos` is the optional
``MotionPlanner`` scene hook the action primitives call before every plan:
it re-sends the planning scene for the model of the last
:meth:`~MoveItPlanner.sync_scene` at the given ``qpos`` whenever a joint other
than the planned arm's five moved by more than
:data:`SCENE_RESYNC_TOLERANCE` since the last sync (a slid switch, a pressed
button that has not returned), so MoveIt never plans against the reset-time
scene. A refresh that fails makes every later plan fail with the reason
until a sync succeeds.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from ..types import JointTrajectory, PlanResult, TrajectoryPoint

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# A non-arm joint (rad or m; quaternion components of free joints) that moved
# less than this since the last scene sync does not trigger a new sync.
SCENE_RESYNC_TOLERANCE = 5e-4
_LOOPBACK = {"127.0.0.1", "localhost"}
# The bridge is loopback-only: never route its requests through a proxy taken
# from the environment (HTTP_PROXY / ALL_PROXY).
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class MoveItBridgeError(RuntimeError):
    """The bridge was unreachable or answered with an error."""


class MoveItPlanner:
    """``MotionPlanner`` backed by MoveIt 2 ``move_group`` (OMPL RRTConnect).

    One instance serves the one arm its bridge was launched for. Planning
    failures (unreachable goal, no path, bridge down) come back as
    ``PlanResult(success=False, ...)``; malformed inputs raise ``ValueError``.
    Call :meth:`sync_scene` before planning so MoveIt sees the workcell's
    obstacles, and :meth:`set_scene_qpos` (the optional ``MotionPlanner``
    scene hook) whenever the scene may have moved since; ``allowed_bodies``
    names scene objects (MuJoCo body names) the arm may touch, such as a
    button it is meant to press.

    ``tool_site`` (optional) is the tool site the caller plans with, e.g.
    ``"left_press_tip"``; :meth:`sync_scene` sets it (and the URDF hash) from
    the model. Plans are not deterministic (see the module docstring).
    """

    planner_id = "moveit2_ompl_v1"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        *,
        arm: str = "left",
        timeout_s: float = 10.0,
        planning_time_s: float = 5.0,
        position_tolerance_m: float = 1e-3,
        axis_tolerance_rad: float = 0.15,
        cartesian_step_m: float = 0.002,
        allowed_bodies: Iterable[str] = (),
        tool_site: str | None = None,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in _LOOPBACK or parsed.port is None:
            raise ValueError("MoveItPlanner only talks to a loopback http://host:port bridge")
        if planning_time_s >= timeout_s:
            raise ValueError("timeout_s must exceed planning_time_s")
        self.base_url = base_url.rstrip("/")
        self.arm = arm
        self.timeout_s = float(timeout_s)
        self.planning_time_s = float(planning_time_s)
        self.position_tolerance_m = float(position_tolerance_m)
        self.axis_tolerance_rad = float(axis_tolerance_rad)
        self.cartesian_step_m = float(cartesian_step_m)
        self.allowed_bodies = tuple(allowed_bodies)
        self.joint_names = tuple(f"{arm}_{j}" for j in ARM_JOINTS)
        self.expected_tool_site = tool_site
        self.expected_urdf_sha256: str | None = None
        # The scene of the last successful sync_scene (see set_scene_qpos).
        self._scene_model: Any | None = None
        self._scene_mocap: tuple[np.ndarray, np.ndarray] | None = None
        self._scene_mask: np.ndarray | None = None
        self._synced_qpos: np.ndarray | None = None
        self._scene_error: str | None = None

    # -- transport ------------------------------------------------------------

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.base_url + path
        if payload is None:
            request = urllib.request.Request(url, method="GET")
        else:
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with _OPENER.open(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read() or b"{}")
                detail = detail.get("error", "") if isinstance(detail, dict) else ""
            except (ValueError, OSError, http.client.HTTPException):
                detail = ""
            raise MoveItBridgeError(f"bridge {path} returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
            raise MoveItBridgeError(f"bridge {path} unreachable: {exc}") from exc
        if not isinstance(body, dict):
            raise MoveItBridgeError(f"bridge {path} answered with a non-object")
        return body

    def health(self) -> dict[str, Any]:
        return self._request("/health")

    def available(self) -> bool:
        """True when the bridge answers for this arm and move_group is ready.

        False as well when the bridge's tool site or URDF differs from the
        expected ones (set by ``tool_site`` or by :meth:`sync_scene`).
        """

        try:
            health = self.health()
        except MoveItBridgeError:
            return False
        if not (health.get("ok") and health.get("move_group_ready") and health.get("arm") == self.arm):
            return False
        return self._identity_mismatch(health) is None

    def _identity_mismatch(self, health: dict[str, Any]) -> str | None:
        """Why the bridge does not plan for the expected robot, or None."""

        if self.expected_tool_site is not None and health.get("tool_site") != self.expected_tool_site:
            return (
                f"the MoveIt bridge plans for tool site {health.get('tool_site')!r} "
                f"(workcell {health.get('workcell')!r}) but this planner expects "
                f"{self.expected_tool_site!r}; relaunch ros2/launch_moveit.sh with the "
                "workcell the model comes from (--workcell lab|canonical)"
            )
        if self.expected_urdf_sha256 is not None and health.get("urdf_sha256") != self.expected_urdf_sha256:
            return (
                f"the MoveIt bridge's URDF (sha256 {str(health.get('urdf_sha256'))[:12]}) differs from "
                f"the model's ({self.expected_urdf_sha256[:12]}); relaunch ros2/launch_moveit.sh "
                "for this model's workcell"
            )
        return None

    def sync_scene(self, model: Any, data: Any | None = None) -> dict[str, Any]:
        """Replace MoveIt's world with the workcell's non-arm collision geoms.

        Poses (and the gripper opening MoveIt assumes) come from ``data`` when
        given, else from the parked workcell. Raises :class:`MoveItBridgeError`
        when the bridge plans for a different tool site or URDF than ``model``
        (and then also leaves :meth:`available` False) or when the scene could
        not be applied.
        """

        import mujoco

        from ..ros.description import (
            parked_configuration,
            planning_scene_objects,
            tool_site_name,
            urdf_sha256,
        )

        self.expected_tool_site = tool_site_name(model, self.arm)
        self.expected_urdf_sha256 = urdf_sha256(model, self.arm)
        mismatch = self._identity_mismatch(self.health())
        if mismatch:
            raise MoveItBridgeError(mismatch)
        objects = planning_scene_objects(model, self.arm, data=data)
        gripper_name = f"{self.arm}_gripper"
        if data is None:
            gripper = parked_configuration(model, self.arm)[gripper_name]
        else:
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, gripper_name)
            gripper = float(data.qpos[model.jnt_qposadr[joint]])
        known = {o["id"] for o in objects}
        unknown = [b for b in self.allowed_bodies if b not in known]
        if unknown:
            raise ValueError(f"allowed_bodies not in the planning scene: {unknown}")
        response = self._request(
            "/scene",
            {
                "objects": objects,
                "replace": True,
                "allowed": list(self.allowed_bodies),
                "robot_state": {"name": [gripper_name], "position": [gripper]},
            },
        )
        if not response.get("success"):
            raise MoveItBridgeError(f"planning scene not applied: {response}")
        if self._scene_model is not model:
            arm_adr = [
                int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
                for name in self.joint_names
            ]
            mask = np.ones(int(model.nq), dtype=bool)
            mask[arm_adr] = False
            self._scene_model, self._scene_mask = model, mask
        if data is None:
            self._synced_qpos, self._scene_mocap = None, None
        else:
            self._synced_qpos = np.array(data.qpos, dtype=float)
            self._scene_mocap = (np.array(data.mocap_pos), np.array(data.mocap_quat))
        self._scene_error = None
        return response

    def set_scene_qpos(self, qpos: Sequence[float]) -> None:
        """Optional ``MotionPlanner`` hook: make MoveIt's world match ``qpos``.

        ``qpos`` is a full ``model.nq`` state of the model last given to
        :meth:`sync_scene`. The scene is re-sent (one ``/health`` and one
        ``/scene`` request) only when a joint other than this arm's five moved
        by more than :data:`SCENE_RESYNC_TOLERANCE` since the last sync. When
        there is no synced model yet, or the refresh fails, every later plan
        fails with the reason (a stale scene is never planned against) until
        :meth:`sync_scene` succeeds.
        """

        import mujoco

        model = self._scene_model
        if model is None:
            self._scene_error = (
                "planning scene not refreshed: call sync_scene(model) before planning in a live scene"
            )
            return
        values = np.asarray(qpos, dtype=float).reshape(-1)
        if values.size != int(model.nq) or not np.all(np.isfinite(values)):
            raise ValueError(f"qpos needs {int(model.nq)} finite values")
        mask = self._scene_mask
        assert mask is not None
        if (
            self._scene_error is None
            and self._synced_qpos is not None
            and float(np.max(np.abs(values[mask] - self._synced_qpos[mask]), initial=0.0))
            <= SCENE_RESYNC_TOLERANCE
        ):
            return
        data = mujoco.MjData(model)
        data.qpos[:] = values
        if self._scene_mocap is not None:
            data.mocap_pos[:], data.mocap_quat[:] = self._scene_mocap
        try:
            self.sync_scene(model, data)
        except MoveItBridgeError as exc:
            self._scene_error = f"planning scene not refreshed: {exc}"

    # -- MotionPlanner --------------------------------------------------------

    def plan_to_joint(
        self, arm: str, q_start: Sequence[float], q_goal: Sequence[float]
    ) -> PlanResult:
        refused = self._check_arm(arm)
        if refused:
            return refused
        payload = {
            "start": self._joints(q_start, "q_start"),
            "goal": {"joints": self._joints(q_goal, "q_goal")},
            "planning_time_s": self.planning_time_s,
        }
        return self._plan("/plan", payload)

    def plan_to_pose(
        self,
        arm: str,
        q_start: Sequence[float],
        target_position: Sequence[float],
        approach_axis: Sequence[float] | None = None,
    ) -> PlanResult:
        refused = self._check_arm(arm)
        if refused:
            return refused
        goal: dict[str, Any] = {
            "position": self._vector(target_position, "target_position"),
            "position_tolerance_m": self.position_tolerance_m,
        }
        if approach_axis is not None:
            goal["approach_axis"] = self._axis(approach_axis)
            goal["axis_tolerance_rad"] = self.axis_tolerance_rad
        payload = {
            "start": self._joints(q_start, "q_start"),
            "goal": goal,
            "planning_time_s": self.planning_time_s,
        }
        return self._plan("/plan", payload)

    def plan_cartesian(
        self,
        arm: str,
        q_start: Sequence[float],
        waypoints: Sequence[Sequence[float]],
        approach_axis: Sequence[float] | None = None,
    ) -> PlanResult:
        refused = self._check_arm(arm)
        if refused:
            return refused
        points = [self._vector(w, "waypoint") for w in waypoints]
        if not points:
            raise ValueError("waypoints must not be empty")
        payload: dict[str, Any] = {
            "start": self._joints(q_start, "q_start"),
            "waypoints": points,
            "max_step_m": self.cartesian_step_m,
            "avoid_collisions": True,
        }
        if approach_axis is not None:
            payload["approach_axis"] = self._axis(approach_axis)
            payload["axis_tolerance_rad"] = self.axis_tolerance_rad
        return self._plan("/cartesian", payload)

    def solve_ik(
        self,
        q_seed: Sequence[float],
        target_position: Sequence[float],
        approach_axis: Sequence[float] | None = None,
        *,
        ik_timeout_s: float = 1.0,
    ) -> tuple[bool, np.ndarray | None]:
        """Collision-aware IK of the tool point through MoveIt (``/compute_ik``)."""

        payload: dict[str, Any] = {
            "seed": self._joints(q_seed, "q_seed"),
            "position": self._vector(target_position, "target_position"),
            "ik_timeout_s": ik_timeout_s,
        }
        if approach_axis is not None:
            payload["approach_axis"] = self._axis(approach_axis)
            payload["axis_tolerance_rad"] = self.axis_tolerance_rad
        try:
            response = self._request("/ik", payload)
        except MoveItBridgeError:
            return False, None
        if not response.get("success"):
            return False, None
        return True, np.asarray(response["joints"], dtype=float)

    # -- helpers --------------------------------------------------------------

    def _check_arm(self, arm: str) -> PlanResult | None:
        if arm == self.arm:
            return None
        return PlanResult(
            success=False,
            planner_id=self.planner_id,
            message=f"this MoveIt bridge plans for arm {self.arm!r}, not {arm!r}",
            diagnostics={"proof_class": "simulation", "deterministic": False},
        )

    def _joints(self, values: Sequence[float], label: str) -> list[float]:
        out = [float(v) for v in values]
        if len(out) != len(self.joint_names) or not np.all(np.isfinite(out)):
            raise ValueError(f"{label} needs {len(self.joint_names)} finite joint values")
        return out

    @staticmethod
    def _vector(values: Sequence[float], label: str) -> list[float]:
        out = [float(v) for v in values]
        if len(out) != 3 or not np.all(np.isfinite(out)):
            raise ValueError(f"{label} needs 3 finite values")
        return out

    @classmethod
    def _axis(cls, values: Sequence[float]) -> list[float]:
        axis = np.asarray(cls._vector(values, "approach_axis"))
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            raise ValueError("approach_axis must be non-zero")
        return [float(v) for v in axis / norm]

    def _plan(self, path: str, payload: dict[str, Any]) -> PlanResult:
        started = time.monotonic()
        if self._scene_error is not None:
            return PlanResult(
                success=False,
                planner_id=self.planner_id,
                message=self._scene_error,
                diagnostics={"proof_class": "simulation", "deterministic": False, "bridge_error": True},
            )
        try:
            response = self._request(path, payload)
        except MoveItBridgeError as exc:
            return PlanResult(
                success=False,
                planner_id=self.planner_id,
                planning_time_s=time.monotonic() - started,
                message=str(exc),
                diagnostics={"proof_class": "simulation", "deterministic": False, "bridge_error": True},
            )
        wall = time.monotonic() - started
        diagnostics = {
            "proof_class": "simulation",
            "deterministic": False,
            "error_code": response.get("error_code"),
            "error_name": response.get("error_name"),
            "wall_time_s": wall,
        }
        if "fraction" in response:
            diagnostics["fraction"] = response["fraction"]
        planning_time = float(response.get("planning_time_s", response.get("service_time_s", wall)))
        message = response.get("message") or response.get("error_name") or response.get("error", "")
        if not response.get("success"):
            if "fraction" in response:
                message = f"cartesian path covers {response['fraction']:.3f} of the line: {message}"
            return PlanResult(
                success=False,
                planner_id=self.planner_id,
                planning_time_s=planning_time,
                message=str(message),
                diagnostics=diagnostics,
            )
        try:
            trajectory = self._trajectory(response["trajectory"])
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            return PlanResult(
                success=False,
                planner_id=self.planner_id,
                planning_time_s=planning_time,
                message=f"unusable MoveIt trajectory: {exc}",
                diagnostics=diagnostics,
            )
        return PlanResult(
            success=True,
            planner_id=self.planner_id,
            trajectory=trajectory,
            planning_time_s=planning_time,
            message=str(message),
            diagnostics=diagnostics,
        )

    def _trajectory(self, payload: dict[str, Any]) -> JointTrajectory:
        """MoveIt joint trajectory -> ``JointTrajectory`` over the arm joints."""

        names = list(payload["joint_names"])
        missing = [n for n in self.joint_names if n not in names]
        if missing:
            raise ValueError(f"trajectory lacks joints {missing}")
        order = [names.index(n) for n in self.joint_names]
        points: list[TrajectoryPoint] = []
        for point in payload["points"]:
            t = float(point["time_from_start_s"])
            if points and t <= points[-1].time_from_start_s:
                continue  # drop a repeated time stamp
            positions = [float(point["positions"][i]) for i in order]
            velocities = point.get("velocities") or []
            velocities = [float(velocities[i]) for i in order] if velocities else []
            points.append(TrajectoryPoint(tuple(positions), t, tuple(velocities)))
        return JointTrajectory(self.joint_names, tuple(points))
