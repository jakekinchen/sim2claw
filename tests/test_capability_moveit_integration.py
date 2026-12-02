"""MoveIt 2 integration: launch the ROS 2 stack and plan in the canonical workcell.

Skipped unless the pixi ROS 2 environment exists (``ros2/.pixi``) and
``SIM2CLAW_RUN_MOVEIT=1``. Starts ``ros2/launch_moveit.sh`` in its own process
group on a free loopback port and a private ROS domain, plans with
:class:`MoveItPlanner`, and checks every plan against MuJoCo contacts. The
whole process group is stopped when the module finishes.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim2claw.capability.planning.moveit_planner import MoveItPlanner
from sim2claw.capability.ros.description import tool_site_name
from sim2claw.capability.types import MotionPlanner
from sim2claw.current_workcell import build_current_workcell_spec
from sim2claw.scene import initialize_robot_poses

REPO = Path(__file__).resolve().parents[1]
ROS2 = REPO / "ros2"
ARM = "left"
JOINTS = tuple(
    f"{ARM}_{j}" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
)

pytestmark = pytest.mark.skipif(
    not ((ROS2 / ".pixi").is_dir() and os.environ.get("SIM2CLAW_RUN_MOVEIT") == "1"),
    reason="needs ros2/.pixi and SIM2CLAW_RUN_MOVEIT=1",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Workcell:
    """Direct MuJoCo contact check of the arm (no Task 2 checker on this branch)."""

    def __init__(self) -> None:
        self.model = build_current_workcell_spec().compile()
        self.data = mujoco.MjData(self.model)
        initialize_robot_poses(self.model, self.data)
        m = self.model
        self.adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]
        joint_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.lows = np.array([m.jnt_range[j][0] for j in joint_ids])
        self.highs = np.array([m.jnt_range[j][1] for j in joint_ids])
        base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{ARM}_base")
        self.arm_bodies = {base}
        for body in range(base + 1, m.nbody):
            if m.body_parentid[body] in self.arm_bodies:
                self.arm_bodies.add(body)
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, tool_site_name(m, ARM))
        self.work = mujoco.MjData(m)
        self.work.qpos[:] = self.data.qpos

    def contacts(self, q) -> list[str]:
        m, d = self.model, self.work
        d.qpos[self.adr] = q
        mujoco.mj_forward(m, d)
        out = []
        for i in range(d.ncon):
            contact = d.contact[i]
            b1 = int(m.geom_bodyid[contact.geom1])
            b2 = int(m.geom_bodyid[contact.geom2])
            if b1 in self.arm_bodies or b2 in self.arm_bodies:
                names = sorted(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in (b1, b2))
                out.append("/".join(names))
        return out

    def tool(self, q) -> tuple[np.ndarray, np.ndarray]:
        self.work.qpos[self.adr] = q
        mujoco.mj_kinematics(self.model, self.work)
        return (
            self.work.site_xpos[self.site].copy(),
            self.work.site_xmat[self.site].reshape(3, 3)[:, 2].copy(),
        )

    def sample_free(self, rng, predicate, attempts: int = 20000) -> np.ndarray:
        for _ in range(attempts):
            q = rng.uniform(self.lows, self.highs)
            if predicate(self.tool(q)[0]) and not self.contacts(q):
                return q
        raise AssertionError("no collision-free configuration matched")

    def trajectory_contacts(self, trajectory, resolution_rad: float = 0.01) -> list[str]:
        points = trajectory.positions_array()
        hits: list[str] = []
        for a, b in zip(points[:-1], points[1:]):
            steps = max(1, int(np.ceil(np.abs(b - a).max() / resolution_rad)))
            for s in np.linspace(0.0, 1.0, steps + 1):
                hits += self.contacts(a + s * (b - a))
        return hits


@pytest.fixture(scope="module")
def workcell() -> _Workcell:
    return _Workcell()


@pytest.fixture(scope="module")
def planner(tmp_path_factory, workcell):
    port = _free_port()
    log_path = tmp_path_factory.mktemp("moveit") / "stack.log"
    env = dict(os.environ, ROS_DOMAIN_ID="61", ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    started = time.monotonic()
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [str(ROS2 / "launch_moveit.sh"), "--arm", ARM, "--port", str(port)],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
            cwd=REPO,
        )
    client = MoveItPlanner(f"http://127.0.0.1:{port}", arm=ARM, timeout_s=15.0)
    try:
        while not client.available():
            if proc.poll() is not None:
                pytest.fail(f"MoveIt stack exited early:\n{log_path.read_text()[-4000:]}")
            if time.monotonic() - started > 180.0:
                pytest.fail(f"MoveIt stack not ready in 180 s:\n{log_path.read_text()[-4000:]}")
            time.sleep(0.5)
        print(f"\nMoveIt stack ready in {time.monotonic() - started:.1f} s (port {port})")
        scene = client.sync_scene(workcell.model)
        assert "measured_table" in scene["objects"]
        yield client
    finally:
        # The launcher's own cleanup stops its children; then the whole
        # process group is killed so nothing can outlive the test.
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


@pytest.fixture(scope="module")
def configurations(workcell):
    """Seeded, collision-free start / goal / target in the canonical scene."""

    rng = np.random.default_rng(2026)
    table_top = 0.784
    # start: tool well above the table; goal: tool low over the board,
    # among the pieces; pose target: another low, reachable tool point.
    def over_board(p):
        return -0.29 < p[0] < 0.12 and 0.29 < p[1] < 0.69 and table_top + 0.04 < p[2] < table_top + 0.09

    start = workcell.sample_free(rng, lambda p: p[2] > table_top + 0.20)
    goal = workcell.sample_free(rng, over_board)
    target_q = workcell.sample_free(rng, over_board)
    return start, goal, target_q


def test_planner_satisfies_protocol(planner):
    assert isinstance(planner, MotionPlanner)
    assert planner.planner_id == "moveit2_ompl_v1"
    assert planner.available()


def _check_trajectory(result, workcell, q_start):
    assert result.success, result.message
    trajectory = result.trajectory
    assert trajectory.joint_names == JOINTS
    np.testing.assert_allclose(trajectory.positions_array()[0], q_start, atol=1e-6)
    assert np.all(np.diff(trajectory.times_array()) > 0)
    assert np.all(np.diff(trajectory.times_array()) <= 0.1 + 1e-9)
    speeds = np.abs(np.diff(trajectory.positions_array(), axis=0)) / np.diff(trajectory.times_array())[:, None]
    assert speeds.max() <= 1.0 * 1.05  # MoveIt joint velocity limit (rad/s)
    assert workcell.trajectory_contacts(trajectory) == []
    assert result.diagnostics["proof_class"] == "simulation"


def test_joint_goal_plan_is_collision_free_in_mujoco(planner, workcell, configurations):
    start, goal, _ = configurations
    t0 = time.monotonic()
    result = planner.plan_to_joint(ARM, start, goal)
    wall = time.monotonic() - t0
    _check_trajectory(result, workcell, start)
    np.testing.assert_allclose(result.trajectory.positions_array()[-1], goal, atol=2e-3)
    print(
        f"joint goal: planning {result.planning_time_s:.3f} s, wall {wall:.3f} s, "
        f"{len(result.trajectory.points)} points, duration {result.trajectory.duration_s:.2f} s"
    )


def test_position_goal_plan_reaches_target(planner, workcell, configurations):
    start, _, target_q = configurations
    target, axis = workcell.tool(target_q)
    t0 = time.monotonic()
    result = planner.plan_to_pose(ARM, start, target)
    wall = time.monotonic() - t0
    _check_trajectory(result, workcell, start)
    reached, _ = workcell.tool(result.trajectory.positions_array()[-1])
    assert np.linalg.norm(reached - target) < 2e-3
    print(
        f"position goal: planning {result.planning_time_s:.3f} s, wall {wall:.3f} s, "
        f"error {1000 * np.linalg.norm(reached - target):.2f} mm"
    )

    t0 = time.monotonic()
    aligned = planner.plan_to_pose(ARM, start, target, approach_axis=axis)
    wall = time.monotonic() - t0
    _check_trajectory(aligned, workcell, start)
    reached, tool_axis = workcell.tool(aligned.trajectory.positions_array()[-1])
    axis_error = float(np.arccos(np.clip(tool_axis @ axis, -1.0, 1.0)))
    assert np.linalg.norm(reached - target) < 2e-3
    assert axis_error < 0.15 + 1e-3  # MoveItPlanner default axis_tolerance_rad
    print(f"position + approach axis: wall {wall:.3f} s, axis error {axis_error:.3f} rad")


def test_cartesian_line_and_ik(planner, workcell, configurations):
    start, _, target_q = configurations
    origin, axis = workcell.tool(start)
    end = origin + np.array([0.0, 0.0, -0.03])
    result = planner.plan_cartesian(ARM, start, [end])
    _check_trajectory(result, workcell, start)
    direction = (end - origin) / np.linalg.norm(end - origin)
    deviation = 0.0
    for q in result.trajectory.positions_array():
        offset = workcell.tool(q)[0] - origin
        deviation = max(deviation, float(np.linalg.norm(offset - (offset @ direction) * direction)))
    assert deviation < 1.5e-3
    assert np.linalg.norm(workcell.tool(result.trajectory.positions_array()[-1])[0] - end) < 1.5e-3

    target, target_axis = workcell.tool(target_q)
    ok, q = planner.solve_ik(start, target, approach_axis=target_axis)
    assert ok
    reached, reached_axis = workcell.tool(q)
    assert np.linalg.norm(reached - target) < 1e-3
    assert np.arccos(np.clip(reached_axis @ target_axis, -1, 1)) < 0.15 + 1e-3
    assert workcell.contacts(q) == []


def test_allowed_bodies_relax_only_named_contacts(planner, workcell, configurations):
    """The parked pose rests on a pawn: refused until that pawn is allowed."""

    parked = workcell.data.qpos[workcell.adr].copy()
    assert set(workcell.contacts(parked)) == {"brown_pawn_e2/left_camera_mount"}
    _, goal, _ = configurations
    # MoveIt 2.15.2's CheckStartStateCollision adapter aborts with a generic
    # FAILURE code (the reason only reaches the move_group log).
    refused = planner.plan_to_joint(ARM, parked, goal)
    assert not refused.success and refused.trajectory is None
    permissive = MoveItPlanner(
        planner.base_url, arm=ARM, timeout_s=planner.timeout_s, allowed_bodies=("brown_pawn_e2",)
    )
    try:
        permissive.sync_scene(workcell.model)
        result = permissive.plan_to_joint(ARM, parked, goal)
        assert result.success, result.message
        hits = set(workcell.trajectory_contacts(result.trajectory))
        assert hits <= {"brown_pawn_e2/left_camera_mount"}
    finally:
        planner.sync_scene(workcell.model)  # restore: nothing allowed
    assert not planner.plan_to_joint(ARM, parked, goal).success


def test_unreachable_goal_fails_cleanly(planner):
    start = np.zeros(5)
    result = planner.plan_to_pose(ARM, start, [3.0, 3.0, 3.0])
    assert not result.success and result.trajectory is None
    other = planner.plan_to_joint("right", start, start)
    assert not other.success and "left" in other.message
