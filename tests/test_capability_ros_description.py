"""URDF / SRDF / MoveIt config generated from the MuJoCo workcell (no ROS)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from sim2claw.capability.ros.description import (
    build_workcell_model,
    export_srdf,
    export_urdf,
    planning_scene_objects,
    tool_site_name,
    urdf_sha256,
    write_moveit_config,
)
from sim2claw.current_workcell import build_current_workcell_spec

ARM = "left"
ARM_JOINTS = tuple(
    f"{ARM}_{j}" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
)
GRIPPER = f"{ARM}_gripper"


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_current_workcell_spec().compile()


@pytest.fixture(scope="module")
def urdf(model) -> ET.Element:
    return ET.fromstring(export_urdf(model, ARM))


@pytest.fixture(scope="module")
def srdf(model) -> ET.Element:
    return ET.fromstring(export_srdf(model, ARM))


# -- a tiny, independent URDF forward-kinematics ---------------------------


def _rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _origin_tf(element: ET.Element | None) -> np.ndarray:
    tf = np.eye(4)
    if element is None:
        return tf
    xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
    tf[:3, :3] = _rot_rpy(*rpy)
    tf[:3, 3] = xyz
    return tf


def _urdf_link_poses(robot: ET.Element, q: dict[str, float]) -> dict[str, np.ndarray]:
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    poses: dict[str, np.ndarray] = {}

    def pose(link: str) -> np.ndarray:
        if link in poses:
            return poses[link]
        joint = joints.get(link)
        if joint is None:
            poses[link] = np.eye(4)
            return poses[link]
        tf = pose(joint.find("parent").get("link")) @ _origin_tf(joint.find("origin"))
        if joint.get("type") == "revolute":
            motion = np.eye(4)
            axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
            motion[:3, :3] = _rot_axis(axis, q.get(joint.get("name"), 0.0))
            tf = tf @ motion
        poses[link] = tf
        return tf

    for link in robot.findall("link"):
        pose(link.get("name"))
    return poses


def _random_configs(model: mujoco.MjModel, count: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        q = {}
        for name in (*ARM_JOINTS, GRIPPER):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            low, high = model.jnt_range[joint]
            q[name] = float(rng.uniform(low, high))
        out.append(q)
    return out


def _mujoco_data(model: mujoco.MjModel, q: dict[str, float]) -> mujoco.MjData:
    data = mujoco.MjData(model)
    for name, value in q.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_kinematics(model, data)
    return data


# -- tests ------------------------------------------------------------------


def test_urdf_has_the_arm_joints_with_mujoco_limits(model, urdf):
    revolute = {j.get("name"): j for j in urdf.findall("joint") if j.get("type") == "revolute"}
    assert set(ARM_JOINTS) <= set(revolute)
    assert set(revolute) == {*ARM_JOINTS, GRIPPER}  # the jaw moves, outside the group
    for name in (*ARM_JOINTS, GRIPPER):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        limit = revolute[name].find("limit")
        assert float(limit.get("lower")) == pytest.approx(model.jnt_range[joint][0], abs=1e-9)
        assert float(limit.get("upper")) == pytest.approx(model.jnt_range[joint][1], abs=1e-9)
        assert float(limit.get("velocity")) > 0
    links = {link.get("name") for link in urdf.findall("link")}
    assert {"world", f"{ARM}_base", "tool_link"} <= links
    fixed = {j.find("child").get("link"): j for j in urdf.findall("joint") if j.get("type") == "fixed"}
    assert fixed[f"{ARM}_base"].find("parent").get("link") == "world"
    assert "tool_link" in fixed
    assert urdf.find(".//mesh") is None  # primitives only


def test_urdf_tool_link_matches_mujoco_tool_site(model, urdf):
    from sim2claw.capability.planning.kinematics import ArmKinematics

    site_name = tool_site_name(model, ARM)
    assert site_name in (f"{ARM}_press_tip", f"{ARM}_gripperframe")
    kinematics = ArmKinematics(model, ARM)
    assert kinematics.tool_site == site_name
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    worst_pos = worst_axis = 0.0
    for q in _random_configs(model, 50, seed=7):
        tool = _urdf_link_poses(urdf, q)["tool_link"]
        data = _mujoco_data(model, q)
        worst_pos = max(worst_pos, float(np.linalg.norm(tool[:3, 3] - data.site_xpos[site])))
        axis = kinematics.tool_axis([q[name] for name in ARM_JOINTS])
        worst_axis = max(worst_axis, float(np.abs(tool[:3, 2] - axis).max()))
    assert worst_pos < 5e-4
    assert worst_axis < 1e-6  # tool_link +z is the MuJoCo planner's tool axis


def test_urdf_collision_primitives_follow_mujoco_geoms(model, urdf):
    """Each single-primitive collision sits where its MuJoCo geom is."""

    checked = 0
    for q in _random_configs(model, 5, seed=11):
        poses = _urdf_link_poses(urdf, q)
        data = _mujoco_data(model, q)
        for link in urdf.findall("link"):
            for collision in link.findall("collision"):
                name = collision.get("name")
                tag = name.rsplit("_g", 1)[1]
                if "_" in tag:  # capsule split: checked through its cylinder only
                    if not tag.endswith("_0"):
                        continue
                    tag = tag.split("_")[0]
                geom = int(tag)
                world = poses[link.get("name")] @ _origin_tf(collision.find("origin"))
                expected = data.geom_xpos[geom].copy()
                if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    expected += data.geom_xmat[geom].reshape(3, 3) @ model.geom_aabb[geom][:3]
                assert np.linalg.norm(world[:3, 3] - expected) < 1e-6, name
                checked += 1
    assert checked > 50


def test_srdf_group_parked_state_and_disabled_pairs(model, srdf):
    group = srdf.find("group")
    assert group.get("name") == f"{ARM}_arm"
    chain = group.find("chain")
    assert chain.get("base_link") == f"{ARM}_base" and chain.get("tip_link") == "tool_link"
    state = srdf.find("group_state")
    assert state.get("name") == "parked" and state.get("group") == f"{ARM}_arm"
    assert [j.get("name") for j in state.findall("joint")] == list(ARM_JOINTS)
    disabled = {
        frozenset((d.get("link1"), d.get("link2"))): d.get("reason")
        for d in srdf.findall("disable_collisions")
    }
    chain_links = [
        f"{ARM}_{name}" for name in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
    ]
    for a, b in zip(chain_links, chain_links[1:]):
        assert disabled[frozenset((a, b))] == "Adjacent"
    assert disabled[frozenset((f"{ARM}_gripper", f"{ARM}_moving_jaw_so101_v1"))] == "Adjacent"
    # non-adjacent links that do meet in some configurations stay checked
    assert frozenset((f"{ARM}_shoulder", f"{ARM}_wrist")) not in disabled
    assert set(disabled.values()) <= {"Adjacent", "Always", "Never"}


def test_planning_scene_objects_include_tabletop(model):
    objects = planning_scene_objects(model, ARM)
    by_id = {o["id"]: o for o in objects}
    assert "measured_table" in by_id and "chess_board" in by_id
    tops = [
        p["position"][2] + p["dimensions"][2] / 2
        for p in by_id["measured_table"]["primitives"]
        if p["type"] == "box"
    ]
    assert max(tops) == pytest.approx(0.784, abs=0.005)
    assert any(o["id"].startswith("brown_pawn") for o in objects)
    assert "right_upper_arm" in by_id  # the other arm is an obstacle
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{ARM}_base")
    arm_bodies = {base}
    for body in range(base + 1, model.nbody):
        if model.body_parentid[body] in arm_bodies:
            arm_bodies.add(body)
    for obj in objects:  # the planned arm is never an obstacle for itself
        assert obj["body"] not in arm_bodies
        assert obj["frame_id"] == "world"
        for prim in obj["primitives"]:
            assert prim["type"] in {"box", "sphere", "cylinder"}
            assert len(prim["position"]) == 3
            assert np.linalg.norm(prim["orientation_xyzw"]) == pytest.approx(1.0)
            assert all(d > 0 for d in prim["dimensions"])


def test_write_moveit_config(model, tmp_path):
    paths = write_moveit_config(model, tmp_path, ARM, samples=2000)
    for key in ("urdf", "srdf", "kinematics", "joint_limits", "ompl_planning", "moveit_controllers", "move_group"):
        assert paths[key].is_file()
    kinematics = paths["kinematics"].read_text()
    assert "KDLKinematicsPlugin" in kinematics and "position_only_ik: true" in kinematics
    assert "allow_trajectory_execution: false" in paths["moveit_controllers"].read_text()
    move_group = paths["move_group"].read_text()
    assert move_group.startswith("move_group:\n  ros__parameters:\n")
    for limit_joint in ARM_JOINTS:
        assert limit_joint in paths["joint_limits"].read_text()
    ET.fromstring(paths["urdf"].read_text())
    ET.fromstring(paths["srdf"].read_text())


# -- the capability-lab workcell (press-tip tool site, interface panel) --------


@pytest.fixture(scope="module")
def lab_model() -> mujoco.MjModel:
    return build_workcell_model("lab")


def test_lab_workcell_uses_press_tip_and_puts_the_panel_in_the_scene(lab_model, model):
    assert tool_site_name(lab_model, ARM) == f"{ARM}_press_tip"
    assert tool_site_name(model, ARM) == f"{ARM}_gripperframe"
    assert urdf_sha256(lab_model, ARM) != urdf_sha256(model, ARM)
    robot = ET.fromstring(export_urdf(lab_model, ARM))
    site = mujoco.mj_name2id(lab_model, mujoco.mjtObj.mjOBJ_SITE, f"{ARM}_press_tip")
    for q in _random_configs(lab_model, 20, seed=5):
        tool = _urdf_link_poses(robot, q)["tool_link"]
        data = _mujoco_data(lab_model, q)
        assert np.linalg.norm(tool[:3, 3] - data.site_xpos[site]) < 5e-4
        # press tip: tool_link is the site frame itself (+z out of the tip)
        np.testing.assert_allclose(tool[:3, :3], data.site_xmat[site].reshape(3, 3), atol=1e-6)
    ids = {o["id"] for o in planning_scene_objects(lab_model, ARM)}
    assert {"interface_panel", "panel_element_1", "panel_element_4", "measured_table"} <= ids
    assert not ids & {"lamp_a", "lamp_b", "lamp_c"}  # visual-only geoms stay out


def test_cli_writes_the_selected_workcell(tmp_path):
    import json

    from sim2claw.capability.ros.description import main

    assert main(["--workcell", "lab", "--arm", ARM, "--out", str(tmp_path), "--samples", "500"]) == 0
    bridge = json.loads((tmp_path / "bridge.json").read_text())
    assert bridge["workcell"] == "lab" and bridge["tool_site"] == f"{ARM}_press_tip"
    assert bridge["gripper_default"] == pytest.approx(-0.17)
    urdf = (tmp_path / "robot.urdf").read_text()
    import hashlib

    assert bridge["urdf_sha256"] == hashlib.sha256(urdf.encode()).hexdigest()
    with pytest.raises(SystemExit):
        main(["--workcell", "mars", "--out", str(tmp_path)])


# -- MoveItPlanner client against a canned loopback bridge (no ROS) ----------


@pytest.fixture()
def fake_bridge(model):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen: list[tuple[str, dict]] = []
    health = {
        "ok": True,
        "arm": "left",
        "move_group_ready": True,
        "workcell": "canonical",
        "tool_site": tool_site_name(model, ARM),
        "urdf_sha256": urdf_sha256(model, ARM),
    }
    names = ["left_elbow_flex", "left_shoulder_pan", "left_shoulder_lift", "left_wrist_roll", "left_wrist_flex"]

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self._reply(health)

        def do_POST(self):  # noqa: N802
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, payload))
            if self.path == "/scene":
                self._reply({"success": True, "objects": [o["id"] for o in payload["objects"]]})
            elif self.path == "/plan" and payload["goal"].get("joints") == [9, 9, 9, 9, 9]:
                narrow = [{"positions": [1], "time_from_start_s": 0.0}]  # width 1, not 5
                self._reply({"success": True, "trajectory": {"joint_names": names, "points": narrow}})
            elif self.path == "/plan":
                points = [
                    {"positions": [3, 1, 2, 5, 4], "velocities": [], "time_from_start_s": 0.0},
                    {"positions": [3, 1, 2, 5, 4], "velocities": [], "time_from_start_s": 0.0},
                    {"positions": [6, 2, 4, 10, 8], "velocities": [], "time_from_start_s": 0.5},
                ]
                self._reply(
                    {"success": True, "error_code": 1, "error_name": "SUCCESS", "planning_time_s": 0.01,
                     "trajectory": {"joint_names": names, "points": points}}
                )
            else:
                self._reply({"success": False, "fraction": 0.4, "error_code": 1, "error_name": "SUCCESS",
                             "message": "joint jump"})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", seen
    server.shutdown()
    server.server_close()


def test_moveit_planner_converts_and_reorders_trajectories(fake_bridge):
    from sim2claw.capability.planning.moveit_planner import MoveItPlanner
    from sim2claw.capability.types import MotionPlanner

    url, seen = fake_bridge
    planner = MoveItPlanner(url, arm="left")
    assert isinstance(planner, MotionPlanner) and planner.available()
    result = planner.plan_to_joint("left", [1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert result.success and result.planner_id == "moveit2_ompl_v1"
    assert result.trajectory.joint_names == ARM_JOINTS
    np.testing.assert_allclose(result.trajectory.positions_array(), [[1, 2, 3, 4, 5], [2, 4, 6, 8, 10]])
    assert result.diagnostics["proof_class"] == "simulation"
    assert result.diagnostics["deterministic"] is False
    sent = {"start": [1, 2, 3, 4, 5], "goal": {"joints": [2, 4, 6, 8, 10]}, "planning_time_s": 5.0}
    assert seen[-1] == ("/plan", sent)
    axis = planner.plan_to_pose("left", [0] * 5, [0.1, 0.6, 0.85], approach_axis=(0, 0, -2))
    assert axis.success and seen[-1][1]["goal"]["approach_axis"] == [0.0, 0.0, -1.0]
    partial = planner.plan_cartesian("left", [0] * 5, [[0.1, 0.6, 0.8]])
    assert not partial.success and partial.trajectory is None
    assert partial.diagnostics["fraction"] == 0.4 and "0.400" in partial.message
    assert partial.diagnostics["deterministic"] is False
    malformed = planner.plan_to_joint("left", [0] * 5, [9] * 5)  # point of width 1
    assert not malformed.success and "unusable MoveIt trajectory" in malformed.message


def test_moveit_planner_refuses_a_bridge_for_another_tool_site(fake_bridge, model, lab_model):
    from sim2claw.capability.planning.moveit_planner import MoveItBridgeError, MoveItPlanner

    url, seen = fake_bridge  # the fake bridge was launched for the canonical workcell
    planner = MoveItPlanner(url, arm="left")
    with pytest.raises(MoveItBridgeError, match="press_tip"):
        planner.sync_scene(lab_model)
    assert not any(path == "/scene" for path, _ in seen)  # nothing was sent
    assert not planner.available()
    assert not MoveItPlanner(url, arm="left", tool_site="left_press_tip").available()
    matching = MoveItPlanner(url, arm="left")
    response = matching.sync_scene(model)
    assert "measured_table" in response["objects"] and matching.available()
    assert seen[-1][1]["robot_state"]["name"] == ["left_gripper"]


def test_moveit_planner_ignores_environment_proxies(fake_bridge, monkeypatch):
    from sim2claw.capability.planning.moveit_planner import MoveItPlanner

    url, _ = fake_bridge
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # discard port: unusable proxy
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    assert MoveItPlanner(url, arm="left").available()


def test_moveit_planner_fails_cleanly_without_bridge():
    import socket

    from sim2claw.capability.planning.moveit_planner import MoveItPlanner

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    planner = MoveItPlanner(f"http://127.0.0.1:{port}", arm="left", timeout_s=2.0, planning_time_s=1.0)
    assert not planner.available()
    result = planner.plan_to_joint("left", [0] * 5, [0.1] * 5)
    assert not result.success and "unreachable" in result.message
    assert result.diagnostics["deterministic"] is False
    assert not planner.plan_to_joint("right", [0] * 5, [0] * 5).success
    with pytest.raises(ValueError):
        MoveItPlanner("http://192.168.1.5:8765")
    with pytest.raises(ValueError):
        MoveItPlanner("http://127.0.0.1")  # no port
    with pytest.raises(ValueError):
        planner.plan_to_joint("left", [0] * 4, [0] * 5)
