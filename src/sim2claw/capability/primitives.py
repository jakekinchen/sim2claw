"""Action primitives: perform a press or a slide on an interface candidate.

:func:`execute_action` turns ``(candidate, action)`` into constraint stages
(:func:`~sim2claw.capability.constraints.stages_for`), solves each stage's end
configuration (:func:`~sim2claw.capability.constraints.solve_stage`) and moves
the arm through an :class:`~sim2claw.capability.types.ArmDevice`:

* ``free`` stages: ``planner.plan_to_joint`` from the current command to the
  solved configuration (collision-checked against the whole scene, the
  panel's elements included).
* ``linear`` stages: the tool point follows the straight line from where the
  previous stage left it to this stage's target. The line is split at the
  *standoff plane* :data:`STANDOFF_M` above the candidate's surface. The part
  on the far side of that plane goes through ``planner.plan_cartesian``
  (collision-checked); the part between the plane and the element (entering
  it for ``contact`` / ``lower`` / ``push``, leaving it for ``retract``) is an
  IK-interpolated tool line executed without planner collision checks: the
  planner cannot know which body is the element being operated, so this
  phase is guarded by the device's disallowed-contact monitor, which only
  tolerates contact with the panel's operable elements. A ``lower`` stage
  ends beside the element and must touch nothing, so its entering part is
  also checked first with a zero-margin
  :class:`~sim2claw.capability.planning.kinematics.CollisionChecker` that
  the action owns (no exempt bodies), so any
  :class:`~sim2claw.capability.types.MotionPlanner` works here, MoveIt
  included.

Self-contact. Neither the planner nor the device treats the arm touching
itself as a collision (a jammed arm just stops short), so every trajectory is
checked for new arm self-contacts before it runs (:class:`SelfContactChecker`),
and a free motion that ends more than :data:`REACH_TOLERANCE_M` from its
target is ``obstructed``.

Contact. Entering parts run with a tight tracking-error limit
(:data:`CONTACT_TRACKING_LIMIT_RAD`). In a stage that expects contact
(``contact``, ``push``), the element did not yield (a rigid element, or one
at its travel stop) when the device stops the part on tracking error, or when
a sag-correction step (below) fails to shrink the tool error: the arm is then
re-commanded to its measured pose to release the push, and the stage ends
``blocked``. That is an observation about the element, not a failure; a
following slide ``retract`` lifts from where the tool stopped, and every
retract first releases the arm. A stage that does not expect contact
stopping on tracking error, or ending (after correction) more than
:data:`REACH_TOLERANCE_M` from its target, is ``obstructed`` (a failure).
The end-of-line error alone never marks a stage ``blocked``: sag would be
mistaken for resistance.

Sag correction. After each stage the tool position from forward kinematics
of the *measured* joint state is compared with the stage target and the arm
is re-commanded to ``command - error`` (up to ``correction_iterations``
times, each step at most :data:`MAX_CORRECTION_STEP_M`, the total at most
:data:`MAX_CORRECTION_M`, stopping once the error is below
:data:`CORRECTION_TOLERANCE_M` or a step makes no progress). A ``blocked``
stage is not corrected: the error there is the element's resistance, and
correcting would only push harder. The accumulated correction is fed forward
into the following linear stages and reset at each free stage. The simulated
actuators sag only ~0.2 mm; the loop matters on hardware, whose P-only servos
sag several millimetres.

Slides. With the tool pointing down, the SO-101's wrist roll is nearly free,
and it decides which side of the jaw leads a slide. Within 3.6 mm of the tool
point the jaw's footprint is narrowest across the press-tip site's y axis
(about -4.0..+4.4 mm, against -4.3..+10.6 mm along its x axis, where the
moving jaw sits), so a slide seeds its approach solve with a wrist roll that
turns the site's y axis along the slide direction (the smaller of the two
such rolls that is reachable without self-contact; otherwise the unrotated
solution, whose ``lower`` stage is still checked).

The gripper is never commanded: every trajectory names the five arm joints
only, so the device holds the gripper at its current command. When the device
exposes its simulation (``device.lab``, as :class:`SimArmDevice` does), the
action's own checkers (self-contact and zero-margin scene contact) are synced
from the live state before every check, and a planner that offers the
optional ``set_scene_qpos(qpos)`` hook (see
:class:`~sim2claw.capability.types.MotionPlanner`; both
:class:`~sim2claw.capability.planning.MujocoPlanner` and
:class:`~sim2claw.capability.planning.moveit_planner.MoveItPlanner` do) gets
the live state before every plan, so moved elements (a slid switch) and the
other arm are where they really are. A planner without the hook plans
against whatever scene it was given. Nothing else is required of the planner
beyond the protocol.

Authority: simulation tier only; nothing here reaches hardware.
"""

from __future__ import annotations

import math
import time
import weakref
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .constraints import ConstraintStage, SolveResult, slide_direction, solve_stage, stages_for
from .planning.kinematics import ArmKinematics, CollisionChecker, arm_body_ids
from .spec import ActionPrimitive, InterfaceCandidate
from .types import ExecutionResult, ExecutionStatus, JointTrajectory, TrajectoryPoint

STANDOFF_M = 0.005
LINE_STEP_M = 0.001
LINE_SPEED_M_S = 0.02
LINE_MAX_JOINT_SPEED_RAD_S = 0.5
LINE_MAX_JOINT_JUMP_RAD = 0.1
# A tool line starts by re-aligning the tool axis in place (tool point fixed)
# when the commanded configuration's axis is further than this from the
# line's axis, as a configuration from another planner can be (MoveIt's
# Cartesian moves hold the axis only to the planner's 0.15 rad tolerance);
# the line IK would otherwise make that whole correction in its first 1 mm.
LINE_REALIGN_TOLERANCE_RAD = 0.03
LINE_MAX_REALIGN_JUMP_RAD = 0.3
STAGE_SETTLE_S = 0.15
CONTACT_TRACKING_LIMIT_RAD = 0.008
FREE_TRACKING_LIMIT_RAD = 0.35
REACH_TOLERANCE_M = 0.003
CORRECTION_TOLERANCE_M = 1e-4
MAX_CORRECTION_STEP_M = 0.003
MAX_CORRECTION_M = 0.01
CORRECTION_MIN_DURATION_S = 0.2
RELAX_DURATION_S = 0.1
SELF_CHECK_RESOLUTION_RAD = 0.02
SLIDE_ROLL_ALIGN_TOLERANCE_RAD = math.radians(20.0)

ENTERING_STAGES = frozenset({"contact", "lower", "push"})
CONTACT_STAGES = frozenset({"contact", "push"})
OK_STATUSES = frozenset({"succeeded", "blocked"})


@dataclass(frozen=True)
class PrimitiveOutcome:
    """What one action did.

    ``channels_seen_true`` is true for a channel that read true at any
    physics step of the ``contact`` / ``push`` stages (including their hold).
    ``stages`` has one JSON-ready dict per stage attempted (``name``,
    ``motion``, ``planned``, ``executed``, ``status``, ``tool_error_m``,
    ``seen_true`` and timing / plan diagnostics). ``success`` is false when
    a stage could not be solved or planned, execution was rejected, aborted
    in free motion or obstructed where no contact was expected, or a
    disallowed contact was reported at any point (``disallowed_contacts``
    is then non-empty).
    """

    success: bool
    message: str
    channels_before: dict[str, bool]
    channels_after: dict[str, bool]
    channels_seen_true: dict[str, bool]
    stages: tuple[dict, ...] = ()
    disallowed_contacts: tuple[str, ...] = ()
    wall_time_s: float = 0.0
    sim_time_s: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "channels_before": dict(self.channels_before),
            "channels_after": dict(self.channels_after),
            "channels_seen_true": dict(self.channels_seen_true),
            "stages": [dict(stage) for stage in self.stages],
            "disallowed_contacts": list(self.disallowed_contacts),
            "wall_time_s": self.wall_time_s,
            "sim_time_s": self.sim_time_s,
        }


def observable_channels(observation: Mapping[str, Any]) -> dict[str, bool]:
    """The boolean observable channels of a device observation (lamps)."""

    return {
        name: bool(value)
        for name, value in sorted(observation.items())
        if isinstance(value, (bool, np.bool_))
    }


def _floats(values: Sequence[float] | np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=float).reshape(-1)]


class SelfContactChecker:
    """Arm-on-arm contacts of one arm at a configuration (private ``MjData``).

    MuJoCo already filters parent/child and excluded pairs, so any remaining
    contact between two geoms of the arm's subtree is a self-contact. Every
    joint other than the five arm joints is held at the scene state
    (:meth:`set_scene_qpos`, default ``model.qpos0``).
    """

    def __init__(self, model: mujoco.MjModel, arm: str) -> None:
        self.model = model
        self._data = mujoco.MjData(model)
        kin = ArmKinematics(model, arm)
        self._qpos_adr = np.array(
            [model.jnt_qposadr[model.joint(name).id] for name in kin.joint_names]
        )
        self._arm_geom = np.isin(model.geom_bodyid, arm_body_ids(model, arm))
        self._scene = model.qpos0.copy()

    def set_scene_qpos(self, qpos: Sequence[float]) -> None:
        self._scene = np.asarray(qpos, dtype=float).copy()

    def contacts(self, q: Sequence[float]) -> list[str]:
        data = self._data
        data.qpos[:] = self._scene
        data.qpos[self._qpos_adr] = np.asarray(q, dtype=float)
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_collision(self.model, data)
        if data.ncon == 0:
            return []
        geoms = data.contact.geom[: data.ncon]
        inside = self._arm_geom[geoms[:, 0]] & self._arm_geom[geoms[:, 1]]
        inside &= data.contact.dist[: data.ncon] < 0.0
        names = set()
        for g1, g2 in geoms[inside]:
            names.add(f"{self._label(int(g1))}|{self._label(int(g2))}")
        return sorted(names)

    def path_contacts(self, configurations: Sequence[np.ndarray]) -> list[str]:
        """Self-contacts anywhere along the joint-space polyline."""

        previous = None
        for q in configurations:
            q = np.asarray(q, dtype=float)
            if previous is None:
                samples = [q]
            else:
                span = float(np.max(np.abs(q - previous)))
                steps = max(1, int(math.ceil(span / SELF_CHECK_RESOLUTION_RAD)))
                samples = [previous + (q - previous) * (k / steps) for k in range(1, steps + 1)]
            for sample in samples:
                found = self.contacts(sample)
                if found:
                    return found
            previous = q
        return []

    def _label(self, geom: int) -> str:
        name = self.model.geom(geom).name
        return name or f"{self.model.body(int(self.model.geom_bodyid[geom])).name}/geom{geom}"


_SELF_CHECKERS: "weakref.WeakKeyDictionary[ArmKinematics, SelfContactChecker]" = (
    weakref.WeakKeyDictionary()
)


def _self_checker(kinematics: ArmKinematics) -> SelfContactChecker:
    """One cached checker per kinematics object (dropped with it)."""

    checker = _SELF_CHECKERS.get(kinematics)
    if checker is None:
        checker = SelfContactChecker(kinematics.model, kinematics.arm)
        _SELF_CHECKERS[kinematics] = checker
    return checker


_SCENE_CHECKERS: "weakref.WeakKeyDictionary[ArmKinematics, CollisionChecker]" = (
    weakref.WeakKeyDictionary()
)


def _scene_checker(kinematics: ArmKinematics) -> CollisionChecker:
    """One cached zero-margin arm-versus-scene checker per kinematics object
    (no exempt bodies; the same check the MuJoCo planner validates goals and
    Cartesian moves with), owned by the action rather than the planner."""

    checker = _SCENE_CHECKERS.get(kinematics)
    if checker is None:
        checker = CollisionChecker(kinematics.model, kinematics.arm)
        _SCENE_CHECKERS[kinematics] = checker
    return checker


class _ActionRun:
    """Mutable state of one :func:`execute_action` call."""

    def __init__(
        self,
        device: Any,
        planner: Any,
        kinematics: ArmKinematics,
        candidate: InterfaceCandidate,
        action: ActionPrimitive,
        *,
        correction_iterations: int,
        seed: int,
    ) -> None:
        self.device = device
        self.planner = planner
        self.kin = kinematics
        self.arm = kinematics.arm
        self.action = action
        self.correction_iterations = int(correction_iterations)
        self.seed = int(seed)
        self.surface = np.asarray(candidate.position, dtype=float)
        normal = np.asarray(candidate.normal, dtype=float)
        self.normal = normal / np.linalg.norm(normal)
        self.columns = [device.joint_names.index(name) for name in kinematics.joint_names]
        self.q_cmd = self.measured_q()
        self.correction = np.zeros(3)
        self.contacts: list[str] = []
        self.collided = False  # any COLLISION result, wherever it happened
        self.moved = False  # any trajectory reached the device
        self.channels = tuple(observable_channels(device.observe()))
        self.self_checker = _self_checker(kinematics)
        self.scene_checker = _scene_checker(kinematics)

    # -------------------------------------------------------------- reading
    def measured_q(self) -> np.ndarray:
        return self.device.joint_state().positions()[self.columns]

    def measured_tool(self) -> np.ndarray:
        return self.kin.fk(self.measured_q())[0]

    def commanded_point(self) -> np.ndarray:
        """The nominal tool point the current command aims at (correction removed)."""

        return self.kin.fk(self.q_cmd)[0] - self.correction

    def height(self, point: np.ndarray) -> float:
        return float((point - self.surface) @ self.normal)

    def sim_time(self) -> float:
        return float(self.device.joint_state().stamp_s)

    def sync_scene(self, *, planner: bool = True) -> None:
        """Sync the action's checkers (and, with ``planner``, the planner's
        scene through its optional ``set_scene_qpos`` hook) from the live
        simulation, when the device exposes one."""

        lab = getattr(self.device, "lab", None)
        data = getattr(lab, "data", None)
        if data is None:
            return
        qpos = np.asarray(data.qpos)
        if planner and hasattr(self.planner, "set_scene_qpos"):
            self.planner.set_scene_qpos(qpos)
        if self.self_checker.model.nq == qpos.size:
            self.self_checker.set_scene_qpos(qpos)
        if self.scene_checker.model.nq == qpos.size:
            self.scene_checker.set_scene_qpos(qpos)

    # -------------------------------------------------------------- moving
    def execute(
        self, trajectory: JointTrajectory, record: dict, seen: dict[str, bool], *, limit: float
    ) -> ExecutionResult:
        started = time.perf_counter()
        result = self.device.execute(
            trajectory, settle_s=STAGE_SETTLE_S, max_tracking_error_rad=limit
        )
        record["execute_wall_s"] += time.perf_counter() - started
        self.absorb_trace(seen)
        if result.status is not ExecutionStatus.REJECTED:
            self.moved = True
        if result.status is ExecutionStatus.COLLISION:
            self.collided = True
        if result.ok:
            self.q_cmd = np.asarray(trajectory.points[-1].positions, dtype=float)
        else:  # the device holds the measured pose after a stop
            self.q_cmd = self.measured_q()
        self.contacts.extend(result.disallowed_contacts)
        record["max_tracking_error_rad"] = max(
            record["max_tracking_error_rad"], float(result.max_tracking_error_rad)
        )
        return result

    def hold(self, seconds: float, seen: dict[str, bool]) -> ExecutionResult:
        start = len(getattr(self.device, "last_trace", []))
        result = self.device.hold(seconds)
        self.absorb_trace(seen, start=start)
        self.contacts.extend(result.disallowed_contacts)
        if result.status is ExecutionStatus.COLLISION:
            self.collided = True
        if not result.ok:
            self.q_cmd = self.measured_q()
        return result

    def relax(self, record: dict, seen: dict[str, bool]) -> str:
        """Command the measured pose so a blocked push stops pushing.

        Returns ``"succeeded"`` or the failure status (``"collision"`` when
        the release hit a disallowed contact); a failure is written to
        ``record``.
        """

        here = self.measured_q()
        trajectory = JointTrajectory(
            self.kin.joint_names, (TrajectoryPoint(tuple(here), RELAX_DURATION_S),)
        )
        result = self.execute(trajectory, record, seen, limit=FREE_TRACKING_LIMIT_RAD)
        if result.ok:
            return "succeeded"
        status = self.status(result, record, expects_contact=False, entering=False)
        record["message"] = f"release failed: {result.message}"
        return status

    def absorb_trace(self, seen: dict[str, bool], start: int = 0) -> None:
        for entry in list(getattr(self.device, "last_trace", []))[start:]:
            for channel in self.channels:
                if entry.get(channel):
                    seen[channel] = True

    def line_trajectory(
        self, start: np.ndarray, end: np.ndarray, axis: np.ndarray | None
    ) -> tuple[JointTrajectory | None, str]:
        """IK-interpolated tool line from the current command (no collision checks).

        ``start`` / ``end`` are command-space tool points. Samples every
        :data:`LINE_STEP_M` at :data:`LINE_SPEED_M_S`, slowed so no joint
        exceeds :data:`LINE_MAX_JOINT_SPEED_RAD_S`; the first sample lies in
        the future, so the device interpolates to it from its current command.
        When the current command's tool axis is more than
        :data:`LINE_REALIGN_TOLERANCE_RAD` from ``axis``, the line first
        re-aligns it at ``start`` (one IK point, at most
        :data:`LINE_MAX_REALIGN_JUMP_RAD` from the command); the callers'
        self-contact and scene checks cover that point too.
        """

        length = float(np.linalg.norm(end - start))
        steps = max(1, int(math.ceil(length / LINE_STEP_M)))
        nominal_dt = max(length / steps / LINE_SPEED_M_S, 0.01)
        q_prev = self.q_cmd
        points = []
        elapsed = 0.0
        if axis is not None:
            unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
            tilt = math.acos(float(np.clip(self.kin.tool_axis(q_prev) @ unit, -1.0, 1.0)))
            if tilt > LINE_REALIGN_TOLERANCE_RAD:
                aligned = self.kin.ik(
                    start, approach_axis=axis, q_seed=q_prev, restarts=0, pos_tol=2e-4, axis_tol_rad=0.1
                )
                if not aligned.success:
                    return None, f"IK failed re-aligning the tool axis ({tilt:.3f} rad off) at the line start"
                jump = float(np.max(np.abs(aligned.q - q_prev)))
                if jump > LINE_MAX_REALIGN_JUMP_RAD:
                    return None, f"re-aligning the tool axis ({tilt:.3f} rad off) needs a {jump:.3f} rad joint jump"
                elapsed += max(nominal_dt, jump / LINE_MAX_JOINT_SPEED_RAD_S)
                points.append(TrajectoryPoint(tuple(aligned.q), elapsed))
                q_prev = aligned.q
        for k in range(1, steps + 1):
            target = start + (end - start) * (k / steps)
            result = self.kin.ik(
                target,
                approach_axis=axis,
                q_seed=q_prev,
                restarts=0,
                pos_tol=2e-4,
                axis_tol_rad=0.1,
            )
            where = f"{k * length / steps:.4f} m along the line"
            if not result.success:
                return None, f"IK failed {where}"
            jump = float(np.max(np.abs(result.q - q_prev)))
            if jump > LINE_MAX_JOINT_JUMP_RAD:
                return None, f"joint jump {jump:.3f} rad {where}"
            elapsed += max(nominal_dt, jump / LINE_MAX_JOINT_SPEED_RAD_S)
            points.append(TrajectoryPoint(tuple(result.q), elapsed))
            q_prev = result.q
        return JointTrajectory(self.kin.joint_names, tuple(points)), ""

    def self_contacts(self, trajectory: JointTrajectory) -> list[str]:
        self.sync_scene(planner=False)
        return self.self_checker.path_contacts([self.q_cmd, *trajectory.positions_array()])

    def scene_contacts(self, trajectory: JointTrajectory) -> list[str]:
        """Contacts the action's zero-margin scene checker finds along ``trajectory``."""

        self.sync_scene(planner=False)
        checker = self.scene_checker
        previous = self.q_cmd
        for q in trajectory.positions_array():
            if not checker.segment_free(previous, q, 0.005, include_start=False):
                return checker.contacts(q) or ["contact between samples"]
            previous = q
        return []

    # -------------------------------------------------------------- stages
    def new_record(self, name: str, motion: str) -> dict[str, Any]:
        return {
            "name": name,
            "motion": motion,
            "planned": False,
            "executed": False,
            "status": "pending",
            "tool_error_m": None,
            "message": "",
            "corrections": 0,
            "max_tracking_error_rad": 0.0,
            "solve_wall_s": 0.0,
            "plan_wall_s": 0.0,
            "execute_wall_s": 0.0,
        }

    def finish(self, record: dict, started: float, sim_start: float) -> dict:
        record["wall_s"] = time.perf_counter() - started
        record["sim_s"] = self.sim_time() - sim_start
        return record

    def run_stage(
        self,
        stage: ConstraintStage,
        q_seed: np.ndarray | None = None,
        *,
        release_first: bool = False,
    ) -> tuple[dict, dict[str, bool]]:
        started = time.perf_counter()
        sim_start = self.sim_time()
        record = self.new_record(stage.name, stage.motion)
        record["constraints"] = stage.to_json()
        seen = dict.fromkeys(self.channels, False)
        target = stage.tool_target
        if release_first:
            # Leaving a contact: stop pushing first so friction does not hold
            # the tool against the element.
            released = self.relax(record, seen)
            if released != "succeeded":
                record["status"] = released
                return self.finish(record, started, sim_start), seen

        solve_started = time.perf_counter()
        solve = solve_stage(
            stage, self.kin, self.q_cmd if q_seed is None else q_seed, seed=self.seed
        )
        record["solve_wall_s"] = time.perf_counter() - solve_started
        record["solve"] = {
            "success": solve.success,
            "cost": solve.cost,
            "residuals": dict(solve.residuals),
        }
        if not solve.success:
            record.update(
                status="solve_failed", message="no configuration meets the stage's constraints"
            )
            return self.finish(record, started, sim_start), seen

        if stage.motion == "free":
            status = self.free(solve, record, seen)
        else:
            status = self.linear(stage, record, seen)
        record["status"] = status
        if status == "succeeded":
            self.correct(stage, record, seen)
        if target is not None:
            record["tool_error_m"] = float(np.linalg.norm(self.measured_tool() - target))
        if (
            stage.name not in CONTACT_STAGES
            and record["status"] == "succeeded"
            and record["tool_error_m"] is not None
            and record["tool_error_m"] > REACH_TOLERANCE_M
        ):
            record["status"] = "obstructed"
            record["message"] = (
                f"{stage.motion} motion ended {record['tool_error_m'] * 1000:.1f} mm "
                "from its target"
            )
        return self.finish(record, started, sim_start), seen

    def free(self, solve: SolveResult, record: dict, seen: dict[str, bool]) -> str:
        self.correction = np.zeros(3)
        self.sync_scene()
        plan_started = time.perf_counter()
        plan = self.planner.plan_to_joint(self.arm, self.q_cmd, solve.q)
        problem = ""
        if plan.success and plan.trajectory is not None:
            self_contacts = self.self_contacts(plan.trajectory)
            if self_contacts:
                problem = f"planned path has arm self-contact {self_contacts[:3]}"
        record["plan_wall_s"] += time.perf_counter() - plan_started
        record["plan"] = {"success": plan.success, "message": plan.message}
        if not plan.success or plan.trajectory is None or problem:
            record["message"] = problem or f"free motion plan failed: {plan.message}"
            return "plan_failed"
        record["planned"] = True
        result = self.execute(plan.trajectory, record, seen, limit=FREE_TRACKING_LIMIT_RAD)
        record["executed"] = True
        return self.status(result, record, expects_contact=False, entering=False)

    def linear(self, stage: ConstraintStage, record: dict, seen: dict[str, bool]) -> str:
        target = stage.tool_target
        assert target is not None
        axis = stage.tool_axis
        expects_contact = stage.name in CONTACT_STAGES
        line_start = self.commanded_point()
        h0, h1 = self.height(line_start), self.height(target)
        parts: list[tuple[str, np.ndarray, np.ndarray]] = []
        if max(h0, h1) <= STANDOFF_M or min(h0, h1) >= STANDOFF_M:
            near = max(h0, h1) <= STANDOFF_M
            parts.append(("zone" if near else "free", line_start, target))
        else:
            split = line_start + (target - line_start) * ((h0 - STANDOFF_M) / (h0 - h1))
            first, second = (line_start, split), (split, target)
            if h0 > h1:  # moving toward the element: free part first
                parts += [("free", *first), ("zone", *second)]
            else:
                parts += [("zone", *first), ("free", *second)]
        record["parts"] = []
        for kind, a, b in parts:
            b_cmd = b + self.correction
            part: dict[str, Any] = {"kind": kind, "from": _floats(a), "to": _floats(b)}
            record["parts"].append(part)
            plan_started = time.perf_counter()
            if kind == "free":
                self.sync_scene()
                plan = self.planner.plan_cartesian(
                    self.arm, self.q_cmd, [b_cmd], approach_axis=axis
                )
                part["plan"] = {"success": plan.success, "message": plan.message}
                trajectory = plan.trajectory if plan.success else None
                problem = "" if trajectory is not None else f"cartesian plan failed: {plan.message}"
                limit = FREE_TRACKING_LIMIT_RAD
            else:
                trajectory, problem = self.line_trajectory(a + self.correction, b_cmd, axis)
                if trajectory is not None and stage.name == "lower":
                    touching = self.scene_contacts(trajectory)
                    if touching:
                        trajectory, problem = None, f"lowering would touch {touching[:3]}"
                limit = (
                    CONTACT_TRACKING_LIMIT_RAD
                    if stage.name in ENTERING_STAGES
                    else FREE_TRACKING_LIMIT_RAD
                )
            if trajectory is not None:
                self_contacts = self.self_contacts(trajectory)
                if self_contacts:
                    trajectory, problem = None, f"arm self-contact {self_contacts[:3]}"
            record["plan_wall_s"] += time.perf_counter() - plan_started
            if trajectory is None:
                record["message"] = f"{kind} part not executable: {problem}"
                part["status"] = "plan_failed"
                return "plan_failed"
            record["planned"] = True
            result = self.execute(trajectory, record, seen, limit=limit)
            record["executed"] = True
            entering = kind == "zone" and stage.name in ENTERING_STAGES
            status = self.status(
                result, record, expects_contact=entering and expects_contact, entering=entering
            )
            part["shortfall_m"] = float(np.linalg.norm(self.measured_tool() - b))
            if status == "blocked":
                released = self.relax(record, seen)
                if released != "succeeded":
                    status = released
            part["status"] = status
            if status != "succeeded":
                return status
        return "succeeded"

    def status(
        self, result: ExecutionResult, record: dict, *, expects_contact: bool, entering: bool
    ) -> str:
        if result.ok:
            return "succeeded"
        record["message"] = result.message
        if result.status is ExecutionStatus.COLLISION:
            record["disallowed_contacts"] = list(result.disallowed_contacts)
            return "collision"
        if result.status is ExecutionStatus.ABORTED and entering:
            return "blocked" if expects_contact else "obstructed"
        return result.status.value

    def correct(self, stage: ConstraintStage, record: dict, seen: dict[str, bool]) -> None:
        """Measured-joint-state sag correction (see the module doc).

        A correction step that does not shrink the error by 10 % means the
        tool is held back: in a stage that expects contact the stage becomes
        ``blocked``; either way the arm is released to its measured pose and
        the step is not kept.
        """

        target = stage.tool_target
        if target is None or self.correction_iterations <= 0:
            return
        axis = stage.tool_axis
        entering = stage.name in ENTERING_STAGES
        expects_contact = stage.name in CONTACT_STAGES
        limit = CONTACT_TRACKING_LIMIT_RAD if entering else FREE_TRACKING_LIMIT_RAD
        size = float(np.linalg.norm(self.measured_tool() - target))
        errors = [size]
        for _ in range(self.correction_iterations):
            if size <= CORRECTION_TOLERANCE_M:
                break
            error = self.measured_tool() - target
            step = error * min(1.0, MAX_CORRECTION_STEP_M / size)
            correction = self.correction - step
            total = float(np.linalg.norm(correction))
            if total > MAX_CORRECTION_M:
                correction *= MAX_CORRECTION_M / total
            result = self.kin.ik(
                target + correction,
                approach_axis=axis,
                q_seed=self.q_cmd,
                restarts=0,
                pos_tol=1e-4,
                axis_tol_rad=0.1,
            )
            if not result.success:
                break
            move = float(np.max(np.abs(result.q - self.q_cmd)))
            duration = max(CORRECTION_MIN_DURATION_S, move / LINE_MAX_JOINT_SPEED_RAD_S)
            trajectory = JointTrajectory(
                self.kin.joint_names, (TrajectoryPoint(tuple(result.q), duration),)
            )
            outcome = self.execute(trajectory, record, seen, limit=limit)
            record["corrections"] += 1
            if not outcome.ok:
                status = self.status(
                    outcome, record, expects_contact=expects_contact, entering=entering
                )
                record["status"] = status
                if status == "blocked":
                    released = self.relax(record, seen)
                    if released != "succeeded":
                        record["status"] = released
                break
            new_size = float(np.linalg.norm(self.measured_tool() - target))
            errors.append(new_size)
            if new_size > 0.9 * size:
                if expects_contact:
                    record["status"] = "blocked"
                    record["message"] = (
                        f"correction made no progress ({size * 1000:.2f} -> "
                        f"{new_size * 1000:.2f} mm): the element stopped the tool"
                    )
                released = self.relax(record, seen)
                if released != "succeeded":
                    record["status"] = released
                break
            self.correction = correction
            size = new_size
        record["correction_errors_m"] = errors
        record["correction_m"] = _floats(self.correction)

    # -------------------------------------------------------------- slides
    def slide_seed(
        self, stages: Sequence[ConstraintStage], direction: np.ndarray
    ) -> tuple[np.ndarray, dict]:
        """A seed for the slide's approach solve whose wrist roll puts the
        site's y axis along ``direction``.

        Of the two such rolls (y along ``+direction`` or ``-direction``), the
        smaller change is tried first; a roll is accepted when every stage of
        the slide solves from it in turn, its approach pose is clear of the
        scene, and the joint path through the stage ends (from the current
        command) has no arm self-contact. Otherwise the unrotated approach
        solution is returned.
        """

        approach = stages[0]
        info: dict[str, Any] = {"aligned": False}
        base = solve_stage(approach, self.kin, self.q_cmd, seed=self.seed)
        if not base.success:
            return self.q_cmd, info
        roll_index = len(self.kin.joint_names) - 1
        low, high = self.kin.limits[roll_index]
        _, rotation = self.kin.fk(base.q)
        x_axis, z_axis = rotation[:, 0], rotation[:, 2]
        wanted = np.cross(z_axis, direction)
        if float(np.linalg.norm(wanted)) < 1e-6:
            return base.q, info
        wanted /= np.linalg.norm(wanted)
        # Which way the tool frame turns about its z for increasing wrist roll.
        nudged = base.q.copy()
        nudged[roll_index] += 1e-3 if nudged[roll_index] + 1e-3 <= high else -1e-3
        rotated = self.kin.fk(nudged)[1][:, 0]
        turn = math.atan2(float(np.cross(x_axis, rotated) @ z_axis), float(x_axis @ rotated))
        sign = 1.0 if turn * (nudged[roll_index] - base.q[roll_index]) > 0 else -1.0
        angle = math.atan2(float(np.cross(x_axis, wanted) @ z_axis), float(x_axis @ wanted))
        options = sorted((sign * a for a in (angle, angle - math.pi, angle + math.pi)), key=abs)
        self.sync_scene(planner=False)
        checker = self.scene_checker
        rejected = []
        for delta in options:
            roll = base.q[roll_index] + delta
            if not low <= roll <= high:
                continue
            seed_q = base.q.copy()
            seed_q[roll_index] = roll
            problem, solved = self._slide_chain(stages, seed_q, checker, direction)
            if problem:
                rejected.append(f"roll {roll:.2f}: {problem}")
                continue
            info.update(aligned=True, roll=float(solved[roll_index]), rejected=rejected)
            return solved, info
        info["rejected"] = rejected
        return base.q, info

    def _slide_chain(
        self,
        stages: Sequence[ConstraintStage],
        seed_q: np.ndarray,
        checker: Any,
        direction: np.ndarray,
    ) -> tuple[str, np.ndarray]:
        """Kinematic dry run of a slide from an approach seed; ``("", q)`` if usable."""

        approach = solve_stage(stages[0], self.kin, seed_q, seed=self.seed)
        if not approach.success:
            return "no approach solution", seed_q
        if not checker.is_free(approach.q):
            return "approach pose touches the scene", seed_q
        misalignment = math.asin(min(1.0, abs(float(self.kin.fk(approach.q)[1][:, 0] @ direction))))
        if misalignment > SLIDE_ROLL_ALIGN_TOLERANCE_RAD:
            return f"misaligned by {misalignment:.2f} rad", seed_q
        chain = [self.q_cmd, approach.q]
        for stage in stages[1:]:
            solved = solve_stage(stage, self.kin, chain[-1], seed=self.seed)
            if not solved.success:
                return f"no {stage.name} solution", seed_q
            chain.append(solved.q)
        self_contacts = self.self_checker.path_contacts(chain)
        if self_contacts:
            return f"self-contact {self_contacts[:2]}", seed_q
        return "", approach.q

    def retargeted_retract(
        self, stage: ConstraintStage, planned_end: np.ndarray
    ) -> ConstraintStage:
        """Shift a slide retract by how far short of its end the push stopped
        (tangential part only), so it lifts from where the tool is."""

        shift = self.commanded_point() - planned_end
        shift -= (shift @ self.normal) * self.normal
        subgoal = tuple(
            replace(c, target=tuple(np.asarray(c.target) + shift)) if c.kind == "tool_at" else c
            for c in stage.subgoal
        )
        return replace(stage, subgoal=subgoal)

    def recover(self, clearance_m: float) -> dict:
        """Lift the tool straight out along the normal after a failed stage."""

        started = time.perf_counter()
        sim_start = self.sim_time()
        record = self.new_record("recover", "linear")
        position = self.measured_tool()
        goal = position + self.normal * max(0.0, clearance_m - self.height(position))
        if float(np.linalg.norm(goal - position)) < 1e-4:
            record.update(status="succeeded", message="already clear")
            return self.finish(record, started, sim_start)
        self.q_cmd = self.measured_q()
        self.correction = np.zeros(3)
        trajectory, problem = self.line_trajectory(position, goal, -self.normal)
        if trajectory is None:
            record.update(status="plan_failed", message=problem)
            return self.finish(record, started, sim_start)
        record["planned"] = True
        result = self.execute(trajectory, record, {}, limit=FREE_TRACKING_LIMIT_RAD)
        record["executed"] = True
        record["status"] = self.status(result, record, expects_contact=False, entering=False)
        record["tool_error_m"] = float(np.linalg.norm(self.measured_tool() - goal))
        return self.finish(record, started, sim_start)


def execute_action(
    device: Any,
    planner: Any,
    kinematics: ArmKinematics,
    candidate: InterfaceCandidate,
    action: ActionPrimitive,
    *,
    clearance_m: float = 0.03,
    settle_s: float = 0.4,
    correction_iterations: int = 2,
    seed: int = 0,
) -> PrimitiveOutcome:
    """Perform ``action`` on ``candidate`` with ``device`` (see the module doc).

    Channels are observed before the first stage, during the ``contact`` /
    ``push`` stages (every physics step of the device trace, including the
    ``action.hold_s`` hold at the end of those stages) and after a final
    ``settle_s`` hold. If a stage fails after the arm has moved (in any
    stage), the tool is lifted straight out to ``clearance_m`` above the
    surface (a ``recover`` stage) before the final observation. ``success``
    is false whenever any disallowed contact or collision was reported
    anywhere in the action (stage motions, holds, releases, the recovery or
    the final settle). ``seed`` seeds the stage solves' IK restarts.
    """

    started = time.perf_counter()
    stages = stages_for(candidate, action, clearance_m=clearance_m)
    run = _ActionRun(
        device,
        planner,
        kinematics,
        candidate,
        action,
        correction_iterations=correction_iterations,
        seed=seed,
    )
    sim_start = run.sim_time()
    before = observable_channels(device.observe())
    seen_true = dict.fromkeys(before, False)
    records: list[dict] = []
    failure = ""
    direction = slide_direction(candidate, action) if action.kind == "slide" else None
    previous: tuple[ConstraintStage, dict] | None = None
    for stage in stages:
        q_seed = None
        roll_info = None
        if direction is not None and stage.name == "approach":
            q_seed, roll_info = run.slide_seed(stages, direction)
        if (
            stage.name == "retract"
            and previous is not None
            and previous[1]["status"] == "blocked"
            and previous[0].tool_target is not None
        ):
            stage = run.retargeted_retract(stage, previous[0].tool_target)
        release_first = (
            stage.name == "retract"
            and previous is not None
            and previous[0].name in CONTACT_STAGES
        )
        record, seen = run.run_stage(stage, q_seed, release_first=release_first)
        if roll_info is not None:
            record["slide_roll"] = roll_info
        if stage.name in CONTACT_STAGES and record["status"] in OK_STATUSES:
            held = run.hold(action.hold_s, seen)
            if not held.ok:
                record["status"] = "collision"
                record["message"] = held.message
                record["disallowed_contacts"] = list(held.disallowed_contacts)
        record["seen_true"] = dict(seen)
        if stage.name in CONTACT_STAGES:
            for channel, value in seen.items():
                seen_true[channel] = seen_true.get(channel, False) or value
        records.append(record)
        if record["status"] not in OK_STATUSES:
            failure = f"{stage.name} {record['status']}: {record['message']}".strip()
            if run.moved:  # any earlier motion may have left the tool near the element
                records.append(run.recover(clearance_m))
            break
        previous = (stage, record)
    settled = run.hold(settle_s, {})
    if not settled.ok and not failure:
        failure = f"settle {settled.status.value}: {settled.message}".strip()
    after = observable_channels(device.observe())
    contacts = tuple(dict.fromkeys(run.contacts))
    if not failure and (contacts or run.collided):
        failure = f"disallowed contact during the action: {list(contacts)}"
    blocked = [r["name"] for r in records if r["status"] == "blocked"]
    if failure:
        message = failure
    elif blocked:
        message = f"completed; the element stopped the tool during {', '.join(blocked)}"
    else:
        message = "completed"
    return PrimitiveOutcome(
        success=not failure,
        message=message,
        channels_before=before,
        channels_after=after,
        channels_seen_true=seen_true,
        stages=tuple(records),
        disallowed_contacts=contacts,
        wall_time_s=time.perf_counter() - started,
        sim_time_s=run.sim_time() - sim_start,
    )


__all__ = [
    "CONTACT_TRACKING_LIMIT_RAD",
    "PrimitiveOutcome",
    "STANDOFF_M",
    "SelfContactChecker",
    "execute_action",
    "observable_channels",
]
