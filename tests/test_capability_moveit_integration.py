"""MoveIt 2 integration: launch the ROS 2 stack and plan in the capability lab.

Skipped unless the pixi ROS 2 environment exists (``ros2/.pixi``) and
``SIM2CLAW_RUN_MOVEIT=1``. Starts ``ros2/launch_moveit.sh --workcell lab`` in
its own process group on a free loopback port and a random private ROS
domain, plans with :class:`MoveItPlanner` against the lab model (tool site
``<arm>_press_tip``, interface panel in the scene) and checks every plan
with Task 2's :class:`CollisionChecker` and :class:`ArmKinematics` on the
same model. Every process is stopped when the module finishes.
"""

from __future__ import annotations

import os
import random
import signal
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from sim2claw.capability.lab import CapabilityLab
from sim2claw.capability.planning import ArmKinematics, CollisionChecker
from sim2claw.capability.planning.moveit_planner import MoveItBridgeError, MoveItPlanner
from sim2claw.capability.ros.description import build_workcell_model
from sim2claw.capability.types import MotionPlanner

REPO = Path(__file__).resolve().parents[1]
ROS2 = REPO / "ros2"
ARM = "left"
WORKCELL = "lab"
JOINTS = tuple(
    f"{ARM}_{j}" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
)
DOWN = (0.0, 0.0, -1.0)
AXIS_TOL = 0.15  # MoveItPlanner default axis_tolerance_rad

pytestmark = pytest.mark.skipif(
    not ((ROS2 / ".pixi").is_dir() and os.environ.get("SIM2CLAW_RUN_MOVEIT") == "1"),
    reason="needs ros2/.pixi and SIM2CLAW_RUN_MOVEIT=1",
)


def _processes() -> dict[int, tuple[int, float, str]]:
    """pid -> (process group, start time in epoch seconds, command line)."""

    listing = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,pgid=,lstart=,command="],
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
        check=True,
    ).stdout
    out = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) < 8:
            continue
        try:
            started = time.mktime(time.strptime(" ".join(fields[2:7]), "%a %b %d %H:%M:%S %Y"))
            out[int(fields[0])] = (int(fields[1]), started, " ".join(fields[7:]))
        except ValueError:
            continue
    return out


def _ours(entry: tuple[int, float, str] | None, markers: tuple[str, ...], not_before: float) -> bool:
    """A process started by this test run: it runs one of our generated
    configs (``markers``) and started no earlier than the launch (``ps``
    start times have one-second resolution)."""

    if entry is None:
        return False
    _, started, command = entry
    return started >= not_before - 1.0 and any(marker in command for marker in markers)


def _stop_leftovers(move_group_pid: int | None, markers: tuple[str, ...], not_before: float) -> list[int]:
    """SIGKILL processes of this run that outlived the launcher (identity-checked)."""

    table = _processes()
    candidates = {pid for pid, entry in table.items() if _ours(entry, markers, not_before)}
    if move_group_pid is not None and _ours(table.get(move_group_pid), markers, not_before):
        candidates.add(move_group_pid)
    killed = []
    for pid in sorted(candidates):
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            pass
    return killed


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Lab:
    """The lab scene at its reset state plus Task 2's MuJoCo kinematics/checker."""

    def __init__(self) -> None:
        self.lab = CapabilityLab(arm=ARM)
        self.model = self.lab.model
        self.data = self.lab.data
        self.kin = ArmKinematics(self.model, ARM)
        assert self.kin.tool_site == f"{ARM}_press_tip"
        self.checker = CollisionChecker(self.model, ARM, scene_qpos=self.data.qpos)
        self.ready = self.data.qpos[[self.model.joint(n).qposadr[0] for n in JOINTS]].copy()
        self.table_top = 0.784
        self.candidates = {c.element_id: c for c in self.lab.interface_candidates()}

    def tool(self, q) -> tuple[np.ndarray, np.ndarray]:
        position, _ = self.kin.fk(q)
        return position, self.kin.tool_axis(q)

    def checker_allowing(self, *bodies: str) -> CollisionChecker:
        return CollisionChecker(self.model, ARM, allowed_bodies=bodies, scene_qpos=self.data.qpos)

    def sample_free(self, rng, predicate, attempts: int = 20000) -> np.ndarray:
        lows, highs = self.kin.limits[:, 0], self.kin.limits[:, 1]
        for _ in range(attempts):
            q = rng.uniform(lows, highs)
            if predicate(self.tool(q)[0]) and self.checker.is_free(q):
                return q
        raise AssertionError("no collision-free configuration matched")

    def trajectory_free(self, trajectory, checker: CollisionChecker | None = None) -> bool:
        checker = checker or self.checker
        points = trajectory.positions_array()
        return all(
            checker.segment_free(a, b, resolution_rad=0.01, include_start=(i == 0))
            for i, (a, b) in enumerate(zip(points[:-1], points[1:]))
        )


@pytest.fixture(scope="module")
def lab() -> _Lab:
    return _Lab()


@pytest.fixture(scope="module")
def planner(tmp_path_factory, lab):
    port = _free_port()
    domain = random.SystemRandom().randint(62, 101)  # private, inside the portable 0..101 range
    log_path = tmp_path_factory.mktemp("moveit") / "stack.log"
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    # A config directory of this run's own: this run's processes are the ones
    # running its generated configs, which no other run (or human launch) uses.
    out_dir = Path(os.path.abspath(tmp_path_factory.mktemp("moveit-config")))
    pid_file = out_dir / "move_group.pid"
    markers = tuple(str(out_dir / name) for name in ("move_group.yaml", "robot_state_publisher.yaml", "bridge.json"))
    not_before = time.time()
    started = time.monotonic()
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [str(ROS2 / "launch_moveit.sh"), "--workcell", WORKCELL, "--arm", ARM, "--port", str(port),
             "--out", str(out_dir)],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
            cwd=REPO,
        )
    client = MoveItPlanner(f"http://127.0.0.1:{port}", arm=ARM, timeout_s=15.0)
    move_group_pid = None
    try:
        while not client.available():
            if move_group_pid is None and pid_file.is_file():
                move_group_pid = int(pid_file.read_text().strip() or 0) or None
            if proc.poll() is not None:
                pytest.fail(f"MoveIt stack exited early:\n{log_path.read_text()[-4000:]}")
            if time.monotonic() - started > 180.0:
                pytest.fail(f"MoveIt stack not ready in 180 s:\n{log_path.read_text()[-4000:]}")
            time.sleep(0.5)
        if move_group_pid is None and pid_file.is_file():
            move_group_pid = int(pid_file.read_text().strip() or 0) or None
        print(f"\nMoveIt stack ready in {time.monotonic() - started:.1f} s (port {port}, ROS domain {domain})")
        scene = client.sync_scene(lab.model, lab.data)
        assert {"measured_table", "interface_panel", "panel_element_1"} <= set(scene["objects"])
        yield client
    finally:
        # The launcher's own cleanup stops its children (move_group runs in its
        # own session). Only if it hangs is its process group killed -- while
        # the launcher is still alive and unreaped, so the group id cannot have
        # been reused. Anything of this run that is left after that is found
        # by identity (generated config path and start time), never by a bare
        # pid.
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        leftovers = _stop_leftovers(move_group_pid, markers, not_before)
        if leftovers:
            print(f"killed processes the launcher left behind: {leftovers}")
        assert not [pid for pid, e in _processes().items() if _ours(e, markers, not_before)]


@pytest.fixture(scope="module")
def configurations(lab):
    """Seeded, collision-free start / goal / target in the lab scene."""

    rng = np.random.default_rng(2026)
    top = lab.table_top

    def over_board(p):
        return -0.29 < p[0] < 0.12 and 0.29 < p[1] < 0.69 and top + 0.04 < p[2] < top + 0.09

    start = lab.sample_free(rng, lambda p: p[2] > top + 0.20)
    goal = lab.sample_free(rng, over_board)
    target_q = lab.sample_free(rng, over_board)
    return start, goal, target_q


def _check(result, lab, q_start, checker=None):
    assert result.success, result.message
    trajectory = result.trajectory
    assert trajectory.joint_names == JOINTS
    np.testing.assert_allclose(trajectory.positions_array()[0], q_start, atol=1e-6)
    times = trajectory.times_array()
    assert np.all(np.diff(times) > 0) and np.all(np.diff(times) <= 0.1 + 1e-9)
    speeds = np.abs(np.diff(trajectory.positions_array(), axis=0)) / np.diff(times)[:, None]
    assert speeds.max() <= 1.0 * 1.05  # MoveIt joint velocity limit (rad/s)
    assert lab.trajectory_free(trajectory, checker)
    assert result.diagnostics["proof_class"] == "simulation"
    assert result.diagnostics["deterministic"] is False


def test_bridge_plans_for_the_lab_tool_site(planner, lab):
    assert isinstance(planner, MotionPlanner)
    assert planner.planner_id == "moveit2_ompl_v1"
    health = planner.health()
    assert health["workcell"] == WORKCELL and health["tool_site"] == f"{ARM}_press_tip"
    assert planner.available()
    canonical = MoveItPlanner(planner.base_url, arm=ARM, timeout_s=planner.timeout_s)
    with pytest.raises(MoveItBridgeError, match="tool site"):
        canonical.sync_scene(build_workcell_model("canonical"))
    assert not canonical.available()


def test_joint_goal_plan_is_collision_free(planner, lab, configurations):
    start, goal, _ = configurations
    t0 = time.monotonic()
    result = planner.plan_to_joint(ARM, start, goal)
    wall = time.monotonic() - t0
    _check(result, lab, start)
    np.testing.assert_allclose(result.trajectory.positions_array()[-1], goal, atol=2e-3)
    print(
        f"joint goal: planning {result.planning_time_s:.3f} s, wall {wall:.3f} s, "
        f"{len(result.trajectory.points)} points, duration {result.trajectory.duration_s:.2f} s"
    )


def test_position_goal_plans_reach_the_press_tip_target(planner, lab, configurations):
    start, _, target_q = configurations
    target, axis = lab.tool(target_q)
    t0 = time.monotonic()
    result = planner.plan_to_pose(ARM, start, target)
    wall = time.monotonic() - t0
    _check(result, lab, start)
    reached, _ = lab.tool(result.trajectory.positions_array()[-1])
    assert np.linalg.norm(reached - target) < 2e-3
    print(
        f"position goal: planning {result.planning_time_s:.3f} s, wall {wall:.3f} s, "
        f"error {1000 * np.linalg.norm(reached - target):.2f} mm"
    )
    t0 = time.monotonic()
    aligned = planner.plan_to_pose(ARM, start, target, approach_axis=axis)
    wall = time.monotonic() - t0
    _check(aligned, lab, start)
    reached, tool_axis = lab.tool(aligned.trajectory.positions_array()[-1])
    axis_error = float(np.arccos(np.clip(tool_axis @ axis, -1.0, 1.0)))
    assert np.linalg.norm(reached - target) < 2e-3 and axis_error < AXIS_TOL + 1e-3
    print(f"position + approach axis: wall {wall:.3f} s, axis error {axis_error:.3f} rad")


def test_downward_approach_above_a_panel_element(planner, lab):
    """Press-ready pose 3 cm above element 1, tool pointing down, then 2 cm down."""

    element = lab.candidates["element_1"]
    top = np.asarray(element.position)
    normal = np.asarray(element.normal)
    above = top + 0.03 * normal
    t0 = time.monotonic()
    result = planner.plan_to_pose(ARM, lab.ready, above, approach_axis=DOWN)
    wall = time.monotonic() - t0
    _check(result, lab, lab.ready)
    q_above = result.trajectory.positions_array()[-1]
    reached, tool_axis = lab.tool(q_above)
    axis_error = float(np.arccos(np.clip(tool_axis @ np.asarray(DOWN), -1.0, 1.0)))
    assert np.linalg.norm(reached - above) < 2e-3 and axis_error < AXIS_TOL + 1e-3
    print(
        f"panel approach (element_1 + 3 cm, axis down): wall {wall:.3f} s, "
        f"error {1000 * np.linalg.norm(reached - above):.2f} mm, axis error {axis_error:.3f} rad"
    )
    near = top + 0.01 * normal
    descent = planner.plan_cartesian(ARM, q_above, [near], approach_axis=DOWN)
    _check(descent, lab, q_above)
    end, end_axis = lab.tool(descent.trajectory.positions_array()[-1])
    assert np.linalg.norm(end - near) < 1.5e-3
    assert float(np.arccos(np.clip(end_axis @ np.asarray(DOWN), -1.0, 1.0))) < AXIS_TOL + 1e-3
    print(f"cartesian descent to element_1 + 1 cm: {len(descent.trajectory.points)} points")


def test_cartesian_line_and_ik(planner, lab, configurations):
    start, _, target_q = configurations
    origin, _ = lab.tool(start)
    end = origin + np.array([0.0, 0.0, -0.03])
    result = planner.plan_cartesian(ARM, start, [end])
    _check(result, lab, start)
    direction = (end - origin) / np.linalg.norm(end - origin)
    deviation = 0.0
    for q in result.trajectory.positions_array():
        offset = lab.tool(q)[0] - origin
        deviation = max(deviation, float(np.linalg.norm(offset - (offset @ direction) * direction)))
    assert deviation < 1.5e-3
    assert np.linalg.norm(lab.tool(result.trajectory.positions_array()[-1])[0] - end) < 1.5e-3

    target, target_axis = lab.tool(target_q)
    ok, q = planner.solve_ik(start, target, approach_axis=target_axis)
    assert ok
    reached, reached_axis = lab.tool(q)
    assert np.linalg.norm(reached - target) < 1e-3
    assert np.arccos(np.clip(reached_axis @ target_axis, -1, 1)) < AXIS_TOL + 1e-3
    assert lab.checker.is_free(q)


def test_allowed_bodies_relax_only_named_contacts(planner, lab, configurations):
    """A pose pressing 2 mm into element 1 is refused until that element is allowed."""

    element = lab.candidates["element_1"]
    top, normal = np.asarray(element.position), np.asarray(element.normal)
    hover = lab.kin.ik(top + 0.02 * normal, approach_axis=DOWN, q_seed=lab.ready)
    assert hover.success
    pressed = lab.kin.ik(top - 0.002 * normal, approach_axis=DOWN, q_seed=hover.q)
    assert pressed.success
    contacts = lab.checker.contacts(pressed.q)
    assert contacts and all(c.split(" <-> ")[1].startswith("panel_element_1:") for c in contacts)
    assert lab.checker_allowing("panel_element_1").is_free(pressed.q)

    _, goal, _ = configurations
    # MoveIt 2.15.2's CheckStartStateCollision aborts with a generic FAILURE
    # code (the reason only reaches the move_group log).
    refused = planner.plan_to_joint(ARM, pressed.q, goal)
    assert not refused.success and refused.trajectory is None
    permissive = MoveItPlanner(
        planner.base_url, arm=ARM, timeout_s=planner.timeout_s, allowed_bodies=("panel_element_1",)
    )
    try:
        permissive.sync_scene(lab.model, lab.data)
        result = permissive.plan_to_joint(ARM, pressed.q, goal)
        _check(result, lab, pressed.q, checker=lab.checker_allowing("panel_element_1"))
    finally:
        planner.sync_scene(lab.model, lab.data)  # restore: nothing allowed
    assert not planner.plan_to_joint(ARM, pressed.q, goal).success


def test_unreachable_goal_fails_cleanly(planner, lab):
    result = planner.plan_to_pose(ARM, lab.ready, [3.0, 3.0, 3.0])
    assert not result.success and result.trajectory is None
    other = planner.plan_to_joint("right", lab.ready, lab.ready)
    assert not other.success and "left" in other.message
