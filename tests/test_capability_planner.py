"""MuJoCo-native classical planner on the canonical workcell (simulation only)."""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import pytest

from sim2claw.capability.planning import (
    ArmKinematics,
    CollisionChecker,
    MujocoPlanner,
    arm_body_ids,
    arm_joint_names,
)
from sim2claw.capability.planning import mujoco_planner
from sim2claw.capability.planning.kinematics import _coarse_to_fine
from sim2claw.capability.types import MotionPlanner
from sim2claw.current_workcell import build_current_workcell_spec, initialize_robot_poses

DOWN = (0.0, 0.0, -1.0)
PRESS_XY = (0.15, 0.75)


def _compile(spec: mujoco.MjSpec) -> tuple[mujoco.MjModel, np.ndarray]:
    model = spec.compile()
    data = mujoco.MjData(model)
    initialize_robot_poses(model, data)
    return model, data.qpos.copy()


@pytest.fixture(scope="module")
def workcell() -> tuple[mujoco.MjModel, np.ndarray]:
    return _compile(build_current_workcell_spec())


@pytest.fixture(scope="module")
def table_top(workcell) -> float:
    model, _ = workcell
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    geom = model.geom("tabletop").id
    return float(data.geom_xpos[geom][2] + model.geom_size[geom][2])


@pytest.fixture(scope="module")
def kin(workcell) -> ArmKinematics:
    return ArmKinematics(workcell[0], "left")


def _press_pose(kin: ArmKinematics, table_top: float, height: float, **kwargs) -> np.ndarray:
    result = kin.ik([*PRESS_XY, table_top + height], approach_axis=DOWN, **kwargs)
    assert result.success, result
    return result.q


def _distance_to_segment(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    direction = b - a
    s = np.clip((point - a) @ direction / (direction @ direction), 0.0, 1.0)
    return float(np.linalg.norm(point - (a + s * direction)))


# -- kinematics -----------------------------------------------------------------


def test_tool_site_falls_back_to_gripperframe_pointing_axis(workcell) -> None:
    model, _ = workcell
    kin = ArmKinematics(model, "left")
    assert kin.tool_site == "left_gripperframe"
    assert kin.joint_names == arm_joint_names("left")
    assert kin.limits.shape == (5, 2)
    np.testing.assert_allclose(kin.tool_axis_local, (1.0, 0.0, 0.0))
    # The fallback axis points from the wrist-roll joint toward the tool point.
    q = np.array([0.2, -0.4, 0.6, 0.5, 0.3])
    position, rotation = kin.fk(q)
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr[[model.joint(n).id for n in kin.joint_names]]] = q
    mujoco.mj_kinematics(model, data)
    anchor = data.xanchor[model.joint("left_wrist_roll").id]
    outward = (position - anchor) / np.linalg.norm(position - anchor)
    assert kin.tool_axis(q) @ outward > 0.95
    np.testing.assert_allclose(kin.tool_axis(q), rotation[:, 0])


def test_press_tip_site_is_preferred_and_uses_its_z_axis() -> None:
    spec = build_current_workcell_spec()
    spec.body("left_gripper").add_site(
        name="left_press_tip", pos=[0.0, 0.0, -0.11], quat=[0.0, 1.0, 0.0, 0.0]
    )
    model, _ = _compile(spec)
    kin = ArmKinematics(model, "left")
    assert kin.tool_site == "left_press_tip"
    q = np.array([-0.3, 0.2, 0.1, 0.4, -0.2])
    _, rotation = kin.fk(q)
    np.testing.assert_allclose(kin.tool_axis(q), rotation[:, 2])
    explicit = ArmKinematics(model, "left", tool_site="left_gripperframe")
    assert explicit.tool_site == "left_gripperframe"


def test_fk_ik_round_trip_on_random_configurations(kin: ArmKinematics) -> None:
    rng = np.random.default_rng(7)
    trials = 100
    within = 0
    for _ in range(trials):
        q = rng.uniform(kin.limits[:, 0], kin.limits[:, 1])
        target, _ = kin.fk(q)
        result = kin.ik(target, seed=1)
        reached, _ = kin.fk(result.q)
        within += float(np.linalg.norm(reached - target)) <= 1e-3
        assert np.all(result.q >= kin.limits[:, 0]) and np.all(result.q <= kin.limits[:, 1])
    assert within / trials >= 0.95


def test_ik_round_trip_with_approach_axis(kin: ArmKinematics) -> None:
    rng = np.random.default_rng(11)
    trials = 60
    solved = 0
    for _ in range(trials):
        q = rng.uniform(kin.limits[:, 0], kin.limits[:, 1])
        target, _ = kin.fk(q)
        solved += kin.ik(target, approach_axis=kin.tool_axis(q), seed=2).success
    assert solved / trials >= 0.9


def test_ik_reaches_downward_press_pose_above_table(kin: ArmKinematics, table_top: float) -> None:
    target = np.array([*PRESS_XY, table_top + 0.05])
    result = kin.ik(target, approach_axis=DOWN)
    assert result.success
    position, _ = kin.fk(result.q)
    assert np.linalg.norm(position - target) <= 1e-3
    axis_error = math.acos(np.clip(kin.tool_axis(result.q) @ np.array(DOWN), -1.0, 1.0))
    assert axis_error < 0.15
    assert result.axis_error_rad == pytest.approx(axis_error, abs=1e-6)


def test_ik_reports_unreachable_target(kin: ArmKinematics) -> None:
    result = kin.ik([1.0, 0.9, 0.85], restarts=3)
    assert not result.success
    assert result.position_error_m > 0.1


# -- collision checking -----------------------------------------------------------


def test_collision_checker_flags_gripper_in_table(workcell, kin, table_top) -> None:
    model, scene = workcell
    checker = CollisionChecker(model, "left", scene_qpos=scene)
    above = _press_pose(kin, table_top, 0.05)
    into = _press_pose(kin, table_top, -0.01, q_seed=above)
    assert checker.is_free(above)
    assert checker.contacts(above) == []
    contacts = checker.contacts(into)
    assert contacts and all("measured_table:tabletop" in pair for pair in contacts)
    assert not checker.is_free(into)
    assert not checker.segment_free(above, into)

    allowed = CollisionChecker(model, "left", allowed_bodies=("measured_table",), scene_qpos=scene)
    assert allowed.is_free(into)
    inflated = CollisionChecker(model, "left", margin_m=0.1, scene_qpos=scene)
    assert not inflated.is_free(above)
    assert inflated.model is not model and model.geom_margin.max() < 0.1


def test_collision_queries_match_mj_forward(workcell, kin) -> None:
    model, scene = workcell
    checker = CollisionChecker(model, "left", scene_qpos=scene)
    reference = mujoco.MjData(model)
    bodies = arm_body_ids(model, "left")
    names = {model.body(b).name for b in bodies}
    assert names >= {"left_base", "left_gripper", "left_camera_mount"}
    assert not any(name.startswith("right_") for name in names)
    arm_geom = np.isin(model.geom_bodyid, bodies)
    adr = model.jnt_qposadr[[model.joint(n).id for n in kin.joint_names]]
    rng = np.random.default_rng(3)
    for _ in range(40):
        q = rng.uniform(kin.limits[:, 0], kin.limits[:, 1])
        reference.qpos[:] = scene
        reference.qpos[adr] = q
        mujoco.mj_forward(model, reference)
        geoms = reference.contact.geom[: reference.ncon]
        crossing = arm_geom[geoms[:, 0]] != arm_geom[geoms[:, 1]]
        expected = bool(np.any(crossing & (reference.contact.dist[: reference.ncon] < 0)))
        assert checker.is_free(q) is (not expected)


def test_coarse_to_fine_covers_every_step_once() -> None:
    for steps in (1, 2, 3, 8, 13):
        order = _coarse_to_fine(steps)
        assert sorted(order) == list(range(steps + 1))
        assert order[:2] == (steps, 0)


# -- planning -------------------------------------------------------------------


@pytest.fixture(scope="module")
def box_scene(kin, table_top):
    """A box on the straight joint-space path between two press-ready poses."""

    start = _press_pose(kin, table_top, 0.08)
    goal = kin.ik([-0.05, 0.62, table_top + 0.08], approach_axis=DOWN, q_seed=start).q
    middle, _ = kin.fk(0.5 * (start + goal))
    spec = build_current_workcell_spec()
    spec.worldbody.add_geom(
        name="planner_test_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.03, 0.03, 0.06],
        pos=[middle[0], middle[1], table_top + 0.06],
    )
    model, scene = _compile(spec)
    return model, scene, start, goal


def _assert_valid_trajectory(trajectory, start, goal, vmax: float) -> None:
    positions = trajectory.positions_array()
    times = trajectory.times_array()
    np.testing.assert_array_equal(positions[0], start)
    np.testing.assert_allclose(positions[-1], goal, atol=1e-12)
    dt = np.diff(times)
    assert np.all(dt > 0) and dt.max() <= 0.02 + 1e-12
    finite_difference = np.abs(np.diff(positions, axis=0)) / dt[:, None]
    assert finite_difference.max() <= vmax * (1 + 1e-9)
    reported = np.abs([p.velocities for p in trajectory.points])
    assert reported.max() <= vmax * (1 + 1e-9)


def test_plan_around_box_obstacle_is_collision_free(box_scene) -> None:
    model, scene, start, goal = box_scene
    planner = MujocoPlanner(model, scene_qpos=scene)
    checker = CollisionChecker(model, "left", scene_qpos=scene)
    assert checker.is_free(start) and checker.is_free(goal)
    assert not checker.segment_free(start, goal, 0.01)

    result = planner.plan_to_joint("left", start, goal)
    assert result.success, result.message
    assert result.planner_id == "mujoco_rrtconnect_v1"
    assert result.diagnostics["method"] == "rrt_connect"
    assert result.planning_time_s < 3.0
    trajectory = result.trajectory
    assert trajectory.joint_names == arm_joint_names("left")
    _assert_valid_trajectory(trajectory, start, goal, vmax=1.0)
    positions = trajectory.positions_array()
    for a, b in zip(positions[:-1], positions[1:]):
        assert checker.segment_free(a, b, resolution_rad=0.01)


def test_plan_is_deterministic_for_a_seed(box_scene) -> None:
    model, scene, start, goal = box_scene
    first = MujocoPlanner(model, scene_qpos=scene, seed=5).plan_to_joint("left", start, goal)
    planner = MujocoPlanner(model, scene_qpos=scene, seed=5)
    second = planner.plan_to_joint("left", start, goal)
    third = planner.plan_to_joint("left", start, goal)
    assert first.success and second.success and third.success
    for other in (second, third):
        np.testing.assert_array_equal(
            first.trajectory.positions_array(), other.trajectory.positions_array()
        )
        np.testing.assert_array_equal(
            first.trajectory.times_array(), other.trajectory.times_array()
        )


def test_smoothing_never_lengthens_the_timed_trajectory(box_scene, monkeypatch) -> None:
    """Every waypoint is a full stop, so shortcuts must lower the timed duration."""

    model, scene, start, goal = box_scene
    seeds = range(6)

    def durations() -> dict[int, float]:
        out = {}
        for seed in seeds:
            result = MujocoPlanner(model, scene_qpos=scene, seed=seed).plan_to_joint(
                "left", start, goal
            )
            assert result.success and result.diagnostics["method"] == "rrt_connect"
            out[seed] = result.trajectory.duration_s
        return out

    splice_checks = []
    segment_free = CollisionChecker.segment_free

    def spy(self, q0, q1, resolution_rad=0.02, *, gripper=None, include_start=True):
        if include_start:
            splice_checks.append(np.asarray(q0, dtype=float).copy())
        return segment_free(
            self, q0, q1, resolution_rad, gripper=gripper, include_start=include_start
        )

    with monkeypatch.context() as patch:
        patch.setattr(CollisionChecker, "segment_free", spy)
        smoothed = durations()
    with monkeypatch.context() as patch:
        patch.setattr(mujoco_planner, "SHORTCUT_ATTEMPTS", 0)
        greedy_only = durations()
    with monkeypatch.context() as patch:
        patch.setattr(MujocoPlanner, "_shortcut", lambda self, path, edge_free, rng: path)
        unsmoothed = durations()

    for seed in seeds:
        assert smoothed[seed] <= greedy_only[seed] + 1e-9
        assert greedy_only[seed] <= unsmoothed[seed] + 1e-9
        assert smoothed[seed] < unsmoothed[seed]
    # Partial shortcuts that pass the duration test check their splice point.
    assert splice_checks


def test_plan_respects_per_joint_limits(box_scene) -> None:
    model, scene, start, goal = box_scene
    planner = MujocoPlanner(
        model, scene_qpos=scene, max_joint_velocity=0.5, max_joint_acceleration=1.0
    )
    result = planner.plan_to_joint("left", start, goal)
    assert result.success
    _assert_valid_trajectory(result.trajectory, start, goal, vmax=0.5)


def test_plan_to_pose_then_cartesian_press_line(workcell, kin, table_top) -> None:
    model, scene = workcell
    planner = MujocoPlanner(model, scene_qpos=scene)
    assert isinstance(planner, MotionPlanner)
    start = _press_pose(kin, table_top, 0.10)
    above = np.array([*PRESS_XY, table_top + 0.05])
    approach = planner.plan_to_pose("left", start, above, approach_axis=DOWN)
    assert approach.success, approach.message
    q_above = approach.trajectory.positions_array()[-1]
    assert np.linalg.norm(kin.fk(q_above)[0] - above) <= 1e-3

    bottom = above - np.array([0.0, 0.0, 0.03])
    line = planner.plan_cartesian("left", q_above, [bottom], approach_axis=DOWN)
    assert line.success, line.message
    trajectory = line.trajectory
    np.testing.assert_array_equal(trajectory.positions_array()[0], q_above)
    for q in trajectory.positions_array():
        position, _ = kin.fk(q)
        assert _distance_to_segment(position, above, bottom) <= 1.5e-3
        assert kin.tool_axis(q) @ np.array(DOWN) > math.cos(0.15)
    assert np.linalg.norm(kin.fk(trajectory.positions_array()[-1])[0] - bottom) <= 1.5e-3
    assert trajectory.duration_s == pytest.approx(0.03 / 0.03, rel=0.02)
    assert np.diff(trajectory.times_array()).max() <= 0.02 + 1e-12


def test_failures_return_plan_results(workcell, kin, table_top) -> None:
    model, scene = workcell
    planner = MujocoPlanner(model, scene_qpos=scene)
    start = _press_pose(kin, table_top, 0.05)

    unreachable = planner.plan_to_pose("left", start, [1.0, 0.9, 0.85])
    assert not unreachable.success and unreachable.trajectory is None
    assert "unreachable" in unreachable.message
    assert unreachable.diagnostics["ik"]["best_position_error_m"] > 0.1

    into_table = planner.plan_cartesian(
        "left", start, [[*PRESS_XY, table_top - 0.05]], approach_axis=DOWN
    )
    assert not into_table.success
    assert any("measured_table" in pair for pair in into_table.diagnostics["contacts"])

    beyond = start.copy()
    beyond[1] = kin.limits[1, 1] + 0.1
    limits = planner.plan_to_joint("left", start, beyond)
    assert not limits.success and "joint limits" in limits.message

    assert not planner.plan_to_joint("right", start, start).success
    assert not planner.plan_to_joint("left", start, [0.0, 0.0]).success
    assert not planner.plan_cartesian("left", start, [[0.0, 0.0]]).success
    for failure in (unreachable, into_table, limits):
        json.dumps(dict(failure.diagnostics))


def test_start_slightly_past_a_soft_limit_is_accepted(workcell, kin, table_top) -> None:
    model, scene = workcell
    planner = MujocoPlanner(model, scene_qpos=scene)
    goal = _press_pose(kin, table_top, 0.10)
    start = _press_pose(kin, table_top, 0.10)
    assert start[3] == pytest.approx(kin.limits[3, 1])  # wrist flex clamped on its limit
    start[3] += 0.005  # as a tracked simulation may report it
    result = planner.plan_to_joint("left", start, goal)
    assert result.success, result.message
    np.testing.assert_array_equal(result.trajectory.positions_array()[0], start)
    json.dumps(dict(result.diagnostics))
    assert not planner.plan_to_joint("left", goal, start).success  # goals stay strict


def test_start_in_collision_is_rejected_unless_body_is_allowed(workcell, kin, table_top) -> None:
    model, scene = workcell
    above = _press_pose(kin, table_top, 0.05)
    pressed = _press_pose(kin, table_top, -0.005, q_seed=above)
    strict = MujocoPlanner(model, scene_qpos=scene).plan_to_joint("left", pressed, above)
    assert not strict.success
    assert strict.diagnostics["start_contacts"]
    relaxed = MujocoPlanner(model, scene_qpos=scene, allowed_bodies=("measured_table",))
    result = relaxed.plan_to_joint("left", pressed, above)
    assert result.success, result.message


def test_start_inside_clearance_falls_back_to_zero_margin(workcell, kin, table_top) -> None:
    model, scene = workcell
    strict = CollisionChecker(model, "left", scene_qpos=scene)
    padded = CollisionChecker(model, "left", margin_m=0.003, scene_qpos=scene)
    q = _press_pose(kin, table_top, 0.05)
    height = 0.05
    while padded.is_free(q):
        height -= 0.001
        q = _press_pose(kin, table_top, height, q_seed=q)
    assert strict.is_free(q)
    planner = MujocoPlanner(model, scene_qpos=scene)
    result = planner.plan_to_joint("left", q, _press_pose(kin, table_top, 0.08))
    assert result.success, result.message
    assert result.diagnostics["clearance_m"] == 0.0


def test_two_arm_planner_plans_the_right_arm(workcell) -> None:
    model, scene = workcell
    planner = MujocoPlanner(model, arms=("left", "right"), scene_qpos=scene)
    right = planner.kinematics("right")
    park = scene[model.jnt_qposadr[[model.joint(n).id for n in right.joint_names]]]
    assert planner.checker("right").is_free(park)
    goal = park + np.array([-0.3, 0.3, 0.2, -0.2, 0.0])
    result = planner.plan_to_joint("right", park, goal)
    assert result.success, result.message
    assert result.trajectory.joint_names == arm_joint_names("right")
