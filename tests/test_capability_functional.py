"""Constraint stages, action primitives and functional modeling (simulation only)."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from sim2claw.capability import constraints as constraints_module
from sim2claw.capability import functional as functional_module
from sim2claw.capability import primitives as primitives_module
from sim2claw.capability.constraints import (
    SLIDE_START_GAP_M,
    Constraint,
    ConstraintStage,
    solve_stage,
    stages_for,
)
from sim2claw.capability.functional import (
    ALL_CHANNELS,
    classify_channel,
    discover,
    discover_with_report,
    effects_for,
    press_action,
    press_depth_m,
    slide_action,
)
from sim2claw.capability.lab import LAMPS, CapabilityLab
from sim2claw.capability.planning import ArmKinematics, MujocoPlanner
from sim2claw.capability.primitives import PrimitiveOutcome, execute_action
from sim2claw.capability.sim_device import SimArmDevice
from sim2claw.capability.spec import (
    ActionPrimitive,
    FunctionalModel,
    InterfaceCandidate,
    PROOF_CLASS_SIMULATION,
)
from sim2claw.capability.constraints import SolveResult
from sim2claw.capability.primitives import RELAX_DURATION_S
from sim2claw.capability.types import (
    ExecutionResult,
    ExecutionStatus,
    JointTrajectory,
    TrajectoryPoint,
)

DOWN = np.array([0.0, 0.0, -1.0])


class _Rig:
    def __init__(self) -> None:
        self.lab = CapabilityLab()
        self.device = SimArmDevice(self.lab)
        self.kinematics = ArmKinematics(self.lab.model, self.lab.arm)
        self.planner = MujocoPlanner(self.lab.model, arms=(self.lab.arm,), seed=0)

    def candidate(self, element_id: str) -> InterfaceCandidate:
        return {c.element_id: c for c in self.lab.interface_candidates()}[element_id]

    def long_axis(self) -> np.ndarray:
        return np.asarray(self.lab.tangent_axes()[0])

    def act(
        self, candidate: InterfaceCandidate, action: ActionPrimitive, **kwargs
    ) -> PrimitiveOutcome:
        return execute_action(
            self.device, self.planner, self.kinematics, candidate, action, **kwargs
        )


@pytest.fixture()
def rig() -> _Rig:
    return _Rig()


# ------------------------------------------------------------------ constraints
def test_constraint_and_stage_json_round_trip():
    constraint = Constraint(
        "keep_height", target=(0.1, 0.8, 0.82), axis=(0, 0, 2.0), weight=2.0, tolerance=5e-4
    )
    assert constraint.axis == (0.0, 0.0, 1.0)  # directions are normalized
    payload = json.loads(json.dumps(constraint.to_json()))
    assert Constraint.from_json(payload) == constraint

    candidate = InterfaceCandidate("element_x", (0.1, 0.8, 0.82), (0.0, 0.0, 1.0), 0.009)
    for action in (
        ActionPrimitive("press", (0.0, 0.0, -1.0), depth_m=0.0036),
        ActionPrimitive("slide", (1.0, 0.0, 0.0), depth_m=0.0036, travel_m=0.012),
    ):
        stages = stages_for(candidate, action)
        text = json.dumps([stage.to_json() for stage in stages])
        assert tuple(ConstraintStage.from_json(item) for item in json.loads(text)) == stages

    with pytest.raises(ValueError):
        Constraint("tool_near", target=(0, 0, 0))
    with pytest.raises(ValueError):
        Constraint("tool_axis_along", axis=(0, 0, 0))
    with pytest.raises(ValueError):
        ConstraintStage("bad", "teleport", ())
    with pytest.raises(ValueError):
        stages_for(candidate, ActionPrimitive("twist", (0, 0, 1)))


def test_constraint_json_round_trip_is_exact_for_random_axes():
    rng = np.random.default_rng(20261202)
    for _ in range(2000):
        kind = str(rng.choice(["tool_at", "tool_axis_along", "keep_height"]))
        axis = rng.normal(size=3)
        constraint = Constraint(
            kind,
            target=tuple(rng.uniform(-1.0, 1.0, size=3)),
            axis=tuple(axis / np.linalg.norm(axis)),
            weight=float(rng.uniform(0.1, 5.0)),
            tolerance=float(rng.uniform(1e-4, 0.2)),
        )
        again = Constraint.from_json(json.loads(json.dumps(constraint.to_json())))
        assert again == constraint
        assert Constraint.from_json(again.to_json()) == again
    for _ in range(100):
        normal = rng.normal(size=3)
        candidate = InterfaceCandidate(
            "e", tuple(rng.uniform(-1, 1, size=3)), tuple(normal), float(rng.uniform(0.002, 0.02))
        )
        for action in (
            ActionPrimitive("press", tuple(-normal), depth_m=0.003),
            ActionPrimitive("slide", tuple(rng.normal(size=3)), depth_m=0.003, travel_m=0.012),
        ):
            for stage in stages_for(candidate, action):
                payload = json.loads(json.dumps(stage.to_json()))
                assert ConstraintStage.from_json(payload) == stage


def test_stages_for_press_and_slide_geometry():
    surface = np.array([0.1, 0.8, 0.82])
    normal = np.array([0.0, 0.0, 1.0])
    candidate = InterfaceCandidate("element_x", tuple(surface), tuple(normal), 0.008)

    press_primitive = ActionPrimitive("press", tuple(-normal), depth_m=0.0036)
    press = stages_for(candidate, press_primitive, clearance_m=0.03)
    assert [(s.name, s.motion) for s in press] == [
        ("approach", "free"),
        ("contact", "linear"),
        ("retract", "linear"),
    ]
    assert press[0].tool_target == pytest.approx(surface + 0.03 * normal)
    assert press[0].tool_axis == pytest.approx(-normal)
    assert press[1].tool_target == pytest.approx(surface - 0.0036 * normal)
    assert press[2].tool_target == pytest.approx(press[0].tool_target)

    # A direction with an out-of-plane part is projected into the surface plane.
    slide = stages_for(
        candidate,
        ActionPrimitive("slide", (2.0, 0.0, 0.5), depth_m=0.003, travel_m=0.012),
        clearance_m=0.03,
    )
    assert [(s.name, s.motion) for s in slide] == [
        ("approach", "free"),
        ("lower", "linear"),
        ("push", "linear"),
        ("retract", "linear"),
    ]
    d = np.array([1.0, 0.0, 0.0])
    behind = surface - d * (0.004 + SLIDE_START_GAP_M)
    assert slide[0].tool_target == pytest.approx(behind + 0.03 * normal)
    assert slide[1].tool_target == pytest.approx(behind - 0.003 * normal)
    end = behind - 0.003 * normal + d * (SLIDE_START_GAP_M + 0.012)
    assert slide[2].tool_target == pytest.approx(end)
    assert {c.kind for c in slide[2].path} == {"tool_axis_along", "keep_height"}
    keep = next(c for c in slide[2].path if c.kind == "keep_height")
    assert np.asarray(keep.target) == pytest.approx(behind - 0.003 * normal)
    assert slide[3].tool_target == pytest.approx(end + 0.03 * normal)
    for stage in slide:
        assert stage.tool_axis == pytest.approx(-normal)


def test_solve_stage_meets_tolerances_for_press_approach_above_element_1():
    lab = CapabilityLab()
    kinematics = ArmKinematics(lab.model, lab.arm)
    candidate = lab.interface_candidates()[0]
    stage = stages_for(candidate, press_action(candidate))[0]
    q_seed = lab.joint_state().positions()[:5]
    result = solve_stage(stage, kinematics, q_seed, seed=0)
    assert result.success, result.residuals
    for index, constraint in enumerate(stage.subgoal):
        assert result.residuals[f"subgoal.{index}.{constraint.kind}"] <= constraint.tolerance
    # Independent check of the returned configuration.
    position, rotation = kinematics.fk(result.q)
    target = np.asarray(candidate.position) + 0.03 * np.asarray(candidate.normal)
    assert np.linalg.norm(position - target) < 1e-3
    axis_error = math.acos(float(np.clip(rotation[:, 2] @ DOWN, -1.0, 1.0)))
    assert axis_error < 0.05
    low, high = kinematics.limits.T
    assert np.all(result.q >= low) and np.all(result.q <= high)
    assert result.cost >= 0.0 and json.dumps(result.to_json())

    # The L-BFGS-B refinement also holds a keep_height path constraint at the end.
    keep = Constraint("keep_height", target=tuple(target), axis=(0.0, 0.0, 1.0))
    refined = solve_stage(
        ConstraintStage("hover", "free", stage.subgoal, (keep,)), kinematics, q_seed
    )
    assert refined.success and refined.residuals["path.0.keep_height"] < 1e-3


# ------------------------------------------------------------------ primitives
def test_press_on_element_1_lights_lamp_a_only_while_pressed(rig):
    candidate = rig.candidate("element_1")
    action = press_action(candidate)
    assert action.depth_m == pytest.approx(0.0036)
    outcome = rig.act(candidate, action)
    assert outcome.success, outcome.message
    assert outcome.disallowed_contacts == ()
    assert outcome.channels_before == dict.fromkeys(LAMPS, False)
    assert outcome.channels_seen_true["lamp_a"]
    assert not outcome.channels_after["lamp_a"]
    assert not outcome.channels_seen_true["lamp_b"] and not outcome.channels_seen_true["lamp_c"]
    assert [s["name"] for s in outcome.stages] == ["approach", "contact", "retract"]
    for stage in outcome.stages:
        assert stage["planned"] and stage["executed"] and stage["status"] == "succeeded", stage
        assert stage["tool_error_m"] < 1e-3
    assert outcome.stages[1]["seen_true"]["lamp_a"]
    # The gripper was never commanded.
    gripper = rig.device.joint_state().positions()[5]
    assert rig.lab.command()[5] == pytest.approx(-0.17)
    assert gripper == pytest.approx(-0.17, abs=0.01)
    json.dumps(outcome.to_json())


def test_slide_on_the_switch_sets_then_resets_lamp_c(rig):
    candidate = rig.candidate("element_4")
    long_axis = rig.long_axis()
    on = rig.act(candidate, slide_action(candidate, long_axis))
    assert on.success, on.message
    assert on.disallowed_contacts == ()
    assert not on.channels_before["lamp_c"] and on.channels_after["lamp_c"]
    assert [s["name"] for s in on.stages] == ["approach", "lower", "push", "retract"]
    assert on.stages[0]["slide_roll"]["aligned"]
    moved = rig.candidate("element_4")
    assert (np.asarray(moved.position) - np.asarray(candidate.position)) @ long_axis > 0.011

    off = rig.act(moved, slide_action(moved, -long_axis))
    assert off.success, off.message
    assert off.disallowed_contacts == ()
    assert off.channels_before["lamp_c"] and not off.channels_after["lamp_c"]
    assert not any(off.channels_after[lamp] for lamp in ("lamp_a", "lamp_b"))


class _ProtocolPlanner:
    """Only the MotionPlanner protocol (what MoveItPlanner offers), backed by
    the MuJoCo planner; ``hook`` adds the optional ``set_scene_qpos``."""

    def __init__(self, inner: MujocoPlanner) -> None:
        self._inner = inner
        self.planner_id = inner.planner_id

    def plan_to_joint(self, *args, **kwargs):
        return self._inner.plan_to_joint(*args, **kwargs)

    def plan_to_pose(self, *args, **kwargs):
        return self._inner.plan_to_pose(*args, **kwargs)

    def plan_cartesian(self, *args, **kwargs):
        return self._inner.plan_cartesian(*args, **kwargs)


class _HookedPlanner(_ProtocolPlanner):
    def __init__(self, inner: MujocoPlanner) -> None:
        super().__init__(inner)
        self.scenes: list[np.ndarray] = []

    def set_scene_qpos(self, qpos):
        self.scenes.append(np.array(qpos, dtype=float))
        self._inner.set_scene_qpos(qpos)


@pytest.mark.parametrize("planner_class", [_ProtocolPlanner, _HookedPlanner], ids=["protocol", "hook"])
def test_slides_need_only_the_planner_protocol(rig, planner_class):
    """A slide (approach roll seed, zero-margin lower check) uses checkers the
    action owns, never a MuJoCo-planner-only method, so the MoveIt rung can
    run slide programs; the optional hook receives the moved switch."""

    from sim2claw.capability.types import MotionPlanner

    planner = planner_class(MujocoPlanner(rig.lab.model, arms=(rig.lab.arm,), seed=0))
    assert isinstance(planner, MotionPlanner) and not hasattr(planner, "checker")
    candidate = rig.candidate("element_4")
    long_axis = rig.long_axis()
    on = execute_action(rig.device, planner, rig.kinematics, candidate, slide_action(candidate, long_axis))
    assert on.success, on.message
    assert on.channels_after["lamp_c"] and on.disallowed_contacts == ()
    assert on.stages[0]["slide_roll"]["aligned"]
    moved = rig.candidate("element_4")
    off = execute_action(rig.device, planner, rig.kinematics, moved, slide_action(moved, -long_axis))
    assert off.success, off.message
    assert not off.channels_after["lamp_c"] and off.disallowed_contacts == ()
    if planner_class is _HookedPlanner:
        arm = [rig.lab.model.jnt_qposadr[rig.lab.model.joint(n).id] for n in rig.kinematics.joint_names]
        others = np.ones(rig.lab.model.nq, dtype=bool)
        others[arm] = False
        moved_by = [float(np.max(np.abs(q[others] - planner.scenes[0][others]))) for q in planner.scenes]
        assert len(planner.scenes) >= 4 and max(moved_by) > 0.01  # the switch slid ~16 mm


def test_a_tool_line_first_realigns_a_tilted_axis_in_place(rig, monkeypatch):
    """A configuration from another planner (MoveIt holds the axis only to
    0.15 rad in Cartesian moves) starts a tool line with an in-place
    re-alignment instead of a joint jump in the line's first millimetre."""

    candidate = rig.candidate("element_4")
    run = primitives_module._ActionRun(
        rig.device, rig.planner, rig.kinematics, candidate,
        slide_action(candidate, rig.long_axis()), correction_iterations=2, seed=0,
    )
    point = np.asarray(candidate.position) + 0.005 * np.asarray(candidate.normal)
    tilted_axis = np.array([0.0, math.sin(0.14), -math.cos(0.14)])
    # The five-joint arm cannot tilt the axis every way; the best attempt holds
    # the point exactly with a tilted axis, which is all this needs.
    solved = rig.kinematics.ik(point, approach_axis=tilted_axis, q_seed=run.q_cmd, restarts=8, axis_tol_rad=0.02)
    assert solved.position_error_m < 1e-6
    tilt = lambda q: math.acos(float(np.clip(rig.kinematics.tool_axis(q) @ DOWN, -1.0, 1.0)))  # noqa: E731
    assert tilt(solved.q) > primitives_module.LINE_REALIGN_TOLERANCE_RAD
    run.q_cmd = solved.q
    start = rig.kinematics.fk(solved.q)[0]
    end = start + 0.006 * DOWN
    trajectory, problem = run.line_trajectory(start, end, DOWN)
    assert problem == "" and trajectory is not None
    first = np.asarray(trajectory.points[0].positions)
    assert np.linalg.norm(rig.kinematics.fk(first)[0] - start) < 2e-4  # the tool point stays put
    assert tilt(first) < 0.01
    jump = float(np.max(np.abs(first - solved.q)))
    assert trajectory.points[0].time_from_start_s >= jump / primitives_module.LINE_MAX_JOINT_SPEED_RAD_S - 1e-9
    steps = np.abs(np.diff(trajectory.positions_array(), axis=0))
    assert steps.max() <= primitives_module.LINE_MAX_JOINT_JUMP_RAD
    # An aligned start gets no extra point.
    run.q_cmd = first
    aligned, _ = run.line_trajectory(start, end, DOWN)
    assert len(aligned.points) == len(trajectory.points) - 1
    # A re-alignment that needs too large a joint jump is refused.
    run.q_cmd = solved.q
    monkeypatch.setattr(primitives_module, "LINE_MAX_REALIGN_JUMP_RAD", 0.01)
    refused, problem = run.line_trajectory(start, end, DOWN)
    assert refused is None and "re-aligning the tool axis" in problem


def test_rigid_contacts_end_blocked_not_failed(rig):
    switch = rig.candidate("element_4")
    pressed = rig.act(switch, press_action(switch))
    assert pressed.success and pressed.disallowed_contacts == ()
    assert pressed.stages[1]["status"] == "blocked"
    assert pressed.channels_after == pressed.channels_before

    button = rig.candidate("element_3")
    slid = rig.act(button, slide_action(button, rig.long_axis()))
    assert slid.success and slid.disallowed_contacts == ()
    assert slid.stages[2]["status"] == "blocked"
    assert slid.stages[3]["status"] == "succeeded"  # lifted from where the push stopped
    assert not any(slid.channels_seen_true.values())


class _SaggingDevice(SimArmDevice):
    """Simulated arm whose shoulder droops a fixed amount below every command."""

    DROOP_RAD = 0.01

    def execute(self, trajectory, **kwargs):
        column = list(trajectory.joint_names).index("left_shoulder_lift")
        points = []
        for point in trajectory.points:
            positions = list(point.positions)
            positions[column] += self.DROOP_RAD
            points.append(
                TrajectoryPoint(tuple(positions), point.time_from_start_s, point.velocities)
            )
        return super().execute(JointTrajectory(trajectory.joint_names, tuple(points)), **kwargs)


def test_sag_correction_uses_the_measured_joint_state():
    errors = {}
    for iterations in (0, 2):
        rig = _Rig()
        rig.device = _SaggingDevice(rig.lab)
        candidate = rig.candidate("element_3")
        outcome = rig.act(candidate, press_action(candidate), correction_iterations=iterations)
        assert outcome.success, outcome.message
        approach = outcome.stages[0]
        assert approach["status"] == "succeeded", approach
        errors[iterations] = approach["tool_error_m"]
        assert (approach["corrections"] > 0) == (iterations > 0)
    assert errors[0] > 1.5e-3  # the droop puts the tool millimetres off target
    assert errors[2] < 0.3e-3  # re-commanding from measured FK removes it


def test_unreachable_candidate_fails_without_moving(rig):
    far = InterfaceCandidate("element_far", (0.9, 0.9, 0.85), (0.0, 0.0, 1.0), 0.009)
    before = rig.device.joint_state().positions()
    outcome = rig.act(far, press_action(far))
    assert not outcome.success
    assert outcome.stages[0]["status"] == "solve_failed"
    assert len(outcome.stages) == 1
    assert rig.device.joint_state().positions()[:5] == pytest.approx(before[:5], abs=1e-3)


def _outcome_trial(outcome: PrimitiveOutcome) -> dict:
    """The trial record discovery builds from an outcome (the fields it classifies)."""

    return {
        "success": outcome.success,
        "before": outcome.channels_before,
        "after": outcome.channels_after,
        "seen_true": outcome.channels_seen_true,
        "disallowed_contacts": list(outcome.disallowed_contacts),
    }


INJECTED = "left_gripper/injected|tabletop"


class _CollidingDevice(SimArmDevice):
    """Reports a disallowed contact on chosen calls: the release (a one-point
    move to the measured pose over RELAX_DURATION_S) or a hold of a given
    length."""

    def __init__(self, lab, *, on_release=False, on_hold_s=None):
        super().__init__(lab)
        self.on_release = on_release
        self.on_hold_s = on_hold_s

    def _collide(self, result):
        return ExecutionResult(
            ExecutionStatus.COLLISION,
            result.final_state,
            message="injected collision",
            disallowed_contacts=(INJECTED,),
        )

    def execute(self, trajectory, **kwargs):
        result = super().execute(trajectory, **kwargs)
        release = (
            len(trajectory.points) == 1
            and trajectory.points[0].time_from_start_s == RELAX_DURATION_S
        )
        if self.on_release and release:
            self.on_release = False
            return self._collide(result)
        return result

    def hold(self, seconds):
        result = super().hold(seconds)
        if self.on_hold_s is not None and seconds == pytest.approx(self.on_hold_s):
            self.on_hold_s = None
            return self._collide(result)
        return result


def test_a_collision_while_releasing_fails_the_action(rig):
    rig.device = _CollidingDevice(rig.lab, on_release=True)
    switch = rig.candidate("element_4")
    outcome = rig.act(switch, press_action(switch))  # rigid top: blocked, then released
    assert not outcome.success
    assert INJECTED in outcome.disallowed_contacts
    contact = outcome.stages[1]
    assert contact["name"] == "contact" and contact["status"] == "collision", contact
    assert outcome.stages[-1]["name"] == "recover"
    trial = _outcome_trial(outcome)
    assert all(classify_channel([trial], lamp)[1] == 0.0 for lamp in LAMPS)
    (effect,) = effects_for([trial], LAMPS)
    assert (effect.kind, effect.confidence) == ("none", 0.0)


def test_a_collision_during_the_final_settle_fails_the_action(rig):
    rig.device = _CollidingDevice(rig.lab, on_hold_s=0.4)
    candidate = rig.candidate("element_1")
    outcome = rig.act(candidate, press_action(candidate), settle_s=0.4)
    # Every stage went fine and lamp_a behaved momentarily ...
    assert [s["status"] for s in outcome.stages] == ["succeeded"] * 3
    assert outcome.channels_seen_true["lamp_a"] and not outcome.channels_after["lamp_a"]
    # ... but the settle hold reported a disallowed contact.
    assert not outcome.success and outcome.message.startswith("settle collision")
    assert outcome.disallowed_contacts == (INJECTED,)
    trial = _outcome_trial(outcome)
    assert classify_channel([trial], "lamp_a") == ("none", 0.0)
    # Discovery's evidence rejects such a trial even if success were misreported.
    trial["success"] = True
    assert classify_channel([trial], "lamp_a") == ("none", 0.0)


def test_a_stage_failing_before_it_moves_still_recovers(rig, monkeypatch):
    original = primitives_module.solve_stage

    def failing_retract(stage, kinematics, q_seed, *, seed=0):
        if stage.name == "retract":
            return SolveResult(False, np.asarray(q_seed, dtype=float), 1e9, {})
        return original(stage, kinematics, q_seed, seed=seed)

    monkeypatch.setattr(primitives_module, "solve_stage", failing_retract)
    candidate = rig.candidate("element_1")
    outcome = rig.act(candidate, press_action(candidate), clearance_m=0.03)
    assert not outcome.success
    retract = outcome.stages[2]
    assert retract["status"] == "solve_failed" and not retract["executed"]
    recover = outcome.stages[3]
    assert recover["name"] == "recover" and recover["status"] == "succeeded", recover
    height = (rig.lab.tool_position() - np.asarray(candidate.position)) @ np.asarray(
        candidate.normal
    )
    assert height > 0.025  # lifted clear instead of being left on the button
    assert not outcome.channels_after["lamp_a"]


# -------------------------------------------------------------- classification
def _trial(before, after, seen, success=True):
    return {
        "success": success,
        "before": {"c": before},
        "after": {"c": after},
        "seen_true": {"c": seen},
    }


def test_classification_rules():
    assert classify_channel([_trial(False, False, True)] * 3, "c") == ("momentary", 1.0)
    toggles = [_trial(False, True, True), _trial(True, False, True), _trial(False, True, True)]
    assert classify_channel(toggles, "c") == ("toggle", 1.0)
    # Alternating set/reset: each direction starts from one state only.
    assert classify_channel([_trial(False, True, True)] * 2, "c") == ("set", 1.0)
    assert classify_channel([_trial(True, False, True)] * 2, "c") == ("reset", 1.0)
    from_both = [_trial(True, True, True), _trial(False, True, True)]
    assert classify_channel(from_both, "c") == ("set", 1.0)
    assert classify_channel([_trial(False, False, False)] * 2, "c") == ("none", 1.0)
    # A failed trial is inconsistent with every kind.
    mixed = [_trial(False, False, True), _trial(False, False, False, success=False)]
    assert classify_channel(mixed, "c") == ("momentary", 0.5)
    assert classify_channel([_trial(False, False, False, success=False)], "c") == ("none", 0.0)
    # Inconsistent changes fall back to none.
    flaky = [_trial(False, True, True), _trial(False, False, False)]
    kind, confidence = classify_channel(flaky, "c")
    assert kind == "none" and confidence == 0.5

    failed = dict(_trial(False, False, False, success=False), message="lower plan_failed: x")
    failed.update(
        trial=0, disallowed_contacts=[], candidate_position=[], stages=[], wall_s=0.0, sim_s=0.0
    )
    evidence = functional_module._trial_evidence(failed, "element_9")
    assert evidence["inconsistent_because"] == "primitive failed: lower plan_failed: x"

    state = {"a": False, "b": True}
    quiet = [{"success": True, "before": state, "after": state, "seen_true": state}]
    (effect,) = effects_for(quiet, ("a", "b"))
    summary = (effect.channel, effect.kind, effect.confidence, effect.trials)
    assert summary == (ALL_CHANNELS, "none", 1.0, 1)


def test_press_depth_rule():
    def candidate(extent):
        return InterfaceCandidate("e", (0, 0, 0), (0, 0, 1), extent)

    assert press_depth_m(candidate(0.009)) == pytest.approx(0.0036)
    assert press_depth_m(candidate(0.007)) == pytest.approx(0.0036)
    assert press_depth_m(candidate(0.02)) == pytest.approx(0.0036)  # never deeper
    assert press_depth_m(candidate(0.004)) == pytest.approx(0.0024)  # small element


# ------------------------------------------------------------------- discovery
def test_discovery_code_does_not_read_wiring_or_element_types():
    forbidden = (
        "_WIRING",
        "_ELEMENT_KINDS",
        "_PanelLogic",
        "_element_fractions",
        "element_joint_name",
        "element_body_name",
        "element_geom_name",
        "panel_element",
        "SWITCH_",
        "BUTTON_",
        "geom_type",
        "jnt_stiffness",
        "lamp_states",
    )
    for module in (constraints_module, primitives_module, functional_module):
        source = Path(module.__file__).read_text()
        found = [token for token in forbidden if token in source]
        assert not found, (module.__name__, found)


class _OneElementLab(CapabilityLab):
    def interface_candidates(self):
        return tuple(c for c in super().interface_candidates() if c.element_id == "element_3")


@dataclass(frozen=True)
class _HangsInWorkers:
    """A lab factory that never returns in a worker process (the parent's
    probe still gets a lab)."""

    parent_pid: int

    def __call__(self) -> CapabilityLab:
        if os.getpid() != self.parent_pid:
            time.sleep(300)
        return _OneElementLab()


def test_a_series_that_hangs_is_recorded_as_failed_not_waited_for():
    started = time.perf_counter()
    model, report = discover_with_report(
        _HangsInWorkers(os.getpid()), seed=0, workers=2, series_timeout_s=2.0
    )
    wall = time.perf_counter() - started
    assert wall < 90  # one round of two 2 s series, plus worker start-up
    assert [(s["element_id"], s["family"]) for s in report.series] == [("element_3", "press"), ("element_3", "slide")]
    assert all(s["error"].startswith("series timeout: no result within 2 s") for s in report.series)
    assert [e.action.kind for e in model.elements] == ["press", "slide", "slide"]
    for element in model.elements:
        assert element.evidence and not any(trial["success"] for trial in element.evidence)
        assert all("series timeout" in trial["message"] for trial in element.evidence)
    with pytest.raises(ValueError, match="series_timeout_s"):
        discover(CapabilityLab, workers=2, series_timeout_s=0)


def test_discover_needs_a_picklable_factory_for_workers():
    with pytest.raises(TypeError, match="picklable"):
        discover(lambda: CapabilityLab(), workers=2)


@pytest.fixture(scope="module")
def discovered():
    started = time.perf_counter()
    model, report = discover_with_report(CapabilityLab, seed=0, workers=8)
    wall = time.perf_counter() - started
    print(f"\ndiscovery wall time {wall:.1f} s with 8 workers")
    return model, report, wall


def test_discovered_model_is_reproducible_and_holds_no_wall_clock_data(discovered):
    model, report, _ = discovered
    assert report.workers == 8 and report.wall_time_s > 0
    assert len(report.series) == 8
    assert all(trial["wall_s"] > 0 for series in report.series for trial in series["trials"])
    json.dumps(report.to_json())
    text = json.dumps(model.to_json())
    assert "wall_s" not in text

    again = discover(CapabilityLab, seed=0, workers=4)  # other pool size, same seed
    fixed = "2026-12-02T00:00:00Z"
    assert replace(again, created_at=fixed).sha256 == replace(model, created_at=fixed).sha256


def test_discover_recovers_the_hidden_wiring(discovered):
    from sim2claw.capability import lab as lab_module

    model, _, wall = discovered

    assert model.proof_class == PROOF_CLASS_SIMULATION
    assert model.observable_channels == LAMPS
    assert FunctionalModel.from_json(json.loads(json.dumps(model.to_json()))).sha256 == model.sha256

    # Ground truth, read from the lab's private wiring inside this test only.
    expected: set[tuple[str, str, str, str]] = set()
    for index, (behaviour, lamp) in lab_module._WIRING.items():
        element = f"element_{index}"
        if behaviour in ("momentary", "toggle"):
            expected.add((element, "press", lamp, behaviour))
        elif behaviour == "switch":
            expected.add((element, "slide", lamp, "set"))
            expected.add((element, "slide", lamp, "reset"))

    found = set()
    by_element: dict[str, list] = {}
    for element in model.elements:
        element_id = element.candidate.element_id
        by_element.setdefault(element_id, []).append(element)
        assert len(element.evidence) == element.effects[0].trials
        assert all(trial["success"] for trial in element.evidence), element_id
        for effect in element.effects:
            assert effect.confidence == 1.0, (element_id, element.action.kind, effect)
            if effect.kind != "none":
                found.add((element_id, element.action.kind, effect.channel, effect.kind))
    assert found == expected

    # Three element models per candidate: press, slide +long, slide -long.
    long_axis = np.asarray(CapabilityLab().tangent_axes()[0])
    for element_id, elements in by_element.items():
        assert [e.action.kind for e in elements] == ["press", "slide", "slide"]
        assert [len(e.evidence) for e in elements] == [3, 2, 2]
        signs = [float(np.sign(np.asarray(e.action.direction) @ long_axis)) for e in elements[1:]]
        assert signs == [1.0, -1.0]
    # The decoy does nothing, measured with full confidence.
    decoy_press = by_element["element_3"][0]
    assert [(f.channel, f.kind, f.confidence) for f in decoy_press.effects] == [
        (ALL_CHANNELS, "none", 1.0)
    ]
    # Set and reset come from opposite directions of the switch.
    switch = {e.effects[0].kind: e.action.direction for e in by_element["element_4"][1:]}
    assert np.asarray(switch["set"]) @ np.asarray(switch["reset"]) < -0.99
    assert wall < 60.0
