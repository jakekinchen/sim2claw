"""Kinex 1.1.4 device profiles for the ROS 2 simulation node.

The committed ``.kinex/devices/*/profile.yaml`` files must be exactly what
:mod:`sim2claw.capability.ros.kinex_profiles` renders, declare the node's
endpoints (:mod:`sim2claw.capability.ros.sim_endpoints`), name no hardware,
and pass the installed Kinex package's own checks: its Zod schema, its URDF
reader and its model/frame checks (skipped with a message when Kinex or Node
is not installed). Their frames, URDFs and camera intrinsics must put every
link, tool point and pixel where MuJoCo has it.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim2claw.capability.lab import LAMPS, READY_POSE_LEFT, CapabilityLab
from sim2claw.capability.ros import kinex_profiles as kp
from sim2claw.capability.ros.description import build_workcell_model, export_urdf
from sim2claw.capability.ros.sim_endpoints import (
    ARM_DEVICE,
    ARM_JOINT_NAMES,
    CAMERA_DEVICE,
    DEFAULT_DOMAIN_ID,
    DEVICES,
    GRIPPER_DEVICE,
    GRIPPER_JOINT_NAME,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    OPERATIONS,
    PANEL_DEVICE,
    WORLD_DEVICE,
)

REPO = Path(__file__).resolve().parents[1]
DEVICES_DIR = REPO / ".kinex" / "devices"
NODE_SOURCE = REPO / "ros2" / "sim2claw_sim_node.py"
HARDWARE = re.compile(r"/dev/|serial|\busb|tty|\bCOM\d|feetech|lerobot|camera_index", re.IGNORECASE)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_workcell_model("lab")


@pytest.fixture(scope="module")
def rendered(model) -> dict:
    return kp.profiles(model)


def _kinex_core() -> Path:
    try:
        core = kp.kinex_core_dir()
    except kp.KinexUnavailable as exc:
        pytest.skip(f"Kinex validation skipped: {exc}")
    if shutil.which("node") is None:
        pytest.skip("Kinex validation skipped: node is not on PATH")
    return core


@pytest.fixture(scope="module")
def workspace(tmp_path_factory, model) -> Path:
    """A copy of the committed profiles with their URDFs generated next to them."""

    root = tmp_path_factory.mktemp("kinex") / "devices"
    shutil.copytree(DEVICES_DIR, root, ignore=shutil.ignore_patterns("*.urdf"))
    kp.write_urdfs(root, model)
    return root


@pytest.fixture(scope="module")
def kinex_report(workspace) -> dict:
    return kp.validate_with_kinex(workspace, _kinex_core())


# --------------------------------------------------------------------------
# committed profiles


def test_committed_profiles_are_what_the_helper_renders(model):
    assert sorted(p.name for p in DEVICES_DIR.iterdir() if p.is_dir()) == sorted(DEVICES)
    assert kp.check_profiles(DEVICES_DIR, model) == []


def test_profile_operations_equal_the_node_endpoint_constants(rendered):
    for device in DEVICES:
        profile = rendered[device]
        assert profile["name"] == device
        assert profile["loaded"] is False
        runtime = profile["runtime"]
        assert runtime["domain_id"] == DEFAULT_DOMAIN_ID and runtime["nodes"] == []
        assert set(runtime) <= {"domain_id", "nodes", "observation"}
        assert runtime.get("observation", next(iter(OPERATIONS[device]))) in OPERATIONS[device]
        assert profile["operations"].keys() == OPERATIONS[device].keys()
        for name, spec in OPERATIONS[device].items():
            op = profile["operations"][name]
            assert (op["transport"], op["direction"], op["endpoint"], op["type"]) == (
                spec.transport,
                spec.direction,
                spec.endpoint,
                spec.type,
            )
            if spec.transport == "topic":
                assert op["qos"] == vars(spec.qos)
    # The node takes every endpoint from the same constants: no endpoint
    # literal in its code (its docstring lists them for readers).
    tree = ast.parse(NODE_SOURCE.read_text())
    docstring = tree.body[0].value
    literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node is not docstring
    ]
    assert not [text for text in literals if "/kinex/" in text or text == "/clock"]
    assert any(isinstance(n, ast.Name) and n.id == "OPERATIONS" for n in ast.walk(tree))


def test_actuators_hold_on_stop_and_check_limits(rendered):
    arm, gripper = rendered[ARM_DEVICE], rendered[GRIPPER_DEVICE]
    assert arm["limits"] == "strict"
    assert arm["stop"] == {"behavior": "hold", "affected_devices": [ARM_DEVICE]}
    assert gripper["stop"] == {"behavior": "hold", "affected_devices": [GRIPPER_DEVICE]}
    assert arm["home"] == {name: READY_POSE_LEFT[name] for name in ARM_JOINT_NAMES}
    assert gripper["grip"]["joint"] == GRIPPER_JOINT_NAME
    from sim2claw.grasp import JAW_OPEN_RAD

    assert gripper["grip"]["open"] == JAW_OPEN_RAD


def test_no_profile_names_hardware():
    for device in DEVICES:
        text = (DEVICES_DIR / device / "profile.yaml").read_text()
        assert not HARDWARE.findall(text), (device, HARDWARE.findall(text))


def test_panel_profile_does_not_reveal_the_wiring():
    text = (DEVICES_DIR / PANEL_DEVICE / "profile.yaml").read_text().lower()
    for word in ("momentary", "toggle", "button", "switch", "wiring", "wired"):
        assert word not in text
    for lamp in LAMPS:
        assert f'\\"{lamp}\\": bool' in text


# --------------------------------------------------------------------------
# URDFs


def _joints(xml: str) -> list[tuple[str, str]]:
    return [(j.get("name"), j.get("type")) for j in ElementTree.fromstring(xml).findall("joint")]


def test_urdfs_split_the_arm_at_the_gripper(model):
    arm = _joints(kp.arm_urdf(model))
    gripper = _joints(kp.gripper_urdf(model))
    movable = [name for name, kind in arm if kind != "fixed"]
    assert movable == list(ARM_JOINT_NAMES)
    assert gripper == [(GRIPPER_JOINT_NAME, "revolute")]
    full = {name for name, _ in _joints(export_urdf(model, "left"))}
    assert {name for name, _ in arm} | {GRIPPER_JOINT_NAME} == full
    assert "moving_jaw" not in kp.arm_urdf(model)


# --------------------------------------------------------------------------
# the installed Kinex package's own checks


def _tree_state(root: Path) -> dict[str, tuple[int, int]]:
    """Every path under ``root`` -> (mtime_ns, size)."""

    state = {}
    for directory, dirs, files in os.walk(root):
        for name in (*dirs, *files):
            path = Path(directory) / name
            info = path.lstat()
            state[str(path.relative_to(root))] = (info.st_mtime_ns, info.st_size)
    return state


def test_kinex_validation_writes_nothing_into_the_kinex_install(workspace, rendered):
    # Runs before any other Kinex call in this module, so a first-import
    # bytecode cache (or any other write) would show up here.
    core = _kinex_core()
    install = core.parents[2]  # .../install/node_modules/@kinex/core -> .../install
    before = _tree_state(install)
    report = kp.validate_with_kinex(workspace, core)
    arm_xml = (workspace / ARM_DEVICE / kp.URDF_FILES[ARM_DEVICE]).read_text()
    kp.kinex_urdf(
        core,
        {ARM_DEVICE: (arm_xml, kp.ARM_BASE_LINK)},
        [{"device": ARM_DEVICE, "link": "tool_link", "positions": rendered[ARM_DEVICE]["home"]}],
    )
    after = _tree_state(install)
    assert kp.validation_problems(report) == []
    assert sorted(set(after) - set(before)) == []
    assert {path for path in before if before[path] != after.get(path)} == set()


def test_kinex_accepts_every_profile(kinex_report, workspace):
    assert sorted(kinex_report["devices"]) == sorted(DEVICES)
    assert kp.validation_problems(kinex_report) == []
    for device in DEVICES:
        parsed = kinex_report["devices"][device]["profile"]
        for name, spec in OPERATIONS[device].items():
            assert parsed["operations"][name]["endpoint"] == spec.endpoint
            assert parsed["operations"][name]["type"] == spec.type
    camera = kinex_report["devices"][CAMERA_DEVICE]["profile"]["color"]
    assert camera["fov"]["vertical_deg"] == pytest.approx(40.0, abs=1e-6)  # panel_cam fovy


def test_kinex_rejects_a_broken_profile(workspace, tmp_path):
    _kinex_core()
    broken = tmp_path / "devices"
    shutil.copytree(workspace, broken)
    arm = broken / ARM_DEVICE / "profile.yaml"
    arm.write_text(arm.read_text().replace('"std_srvs/srv/Trigger"', '"std_srvs/srv/Empty"'))
    gripper = broken / GRIPPER_DEVICE / "profile.yaml"
    gripper.write_text(gripper.read_text().replace("open: 1.35", "open: 2.5"))
    problems = kp.validation_problems(kp.validate_with_kinex(broken))
    assert any(p.startswith(f"{ARM_DEVICE}: operations.stop") for p in problems), problems
    assert any(p.startswith(f"{GRIPPER_DEVICE}: grip open/closed") for p in problems), problems


def _compose(parent: tuple[np.ndarray, np.ndarray], child: tuple[np.ndarray, np.ndarray]):
    return parent[0] + parent[1] @ child[0], parent[1] @ child[1]


def _pose(values) -> tuple[np.ndarray, np.ndarray]:
    """[x, y, z, qx, qy, qz, qw] -> (position, rotation)."""

    x, y, z, qx, qy, qz, qw = values
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.array([qw, qx, qy, qz]))
    return np.array([x, y, z]), rotation.reshape(3, 3)


def _frame(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    return _pose([*frame["translation_m"], *frame["rotation_xyzw"]])


def test_kinex_frames_put_tool_and_grasp_points_where_mujoco_has_them(workspace, rendered, model):
    core = _kinex_core()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(9)
    lab = CapabilityLab()
    limits = lab.joint_limits
    arm_xml = (workspace / ARM_DEVICE / kp.URDF_FILES[ARM_DEVICE]).read_text()
    gripper_xml = (workspace / GRIPPER_DEVICE / kp.URDF_FILES[GRIPPER_DEVICE]).read_text()
    configurations = [rng.uniform(limits[:, 0], limits[:, 1]) for _ in range(4)]
    requests = []
    for q in configurations:
        positions = dict(zip(lab.joint_names, map(float, q)))
        requests += [
            {"device": ARM_DEVICE, "link": "tool_link", "positions": positions},
            {"device": ARM_DEVICE, "link": kp.GRIPPER_LINK, "positions": positions},
            {"device": GRIPPER_DEVICE, "link": "left_moving_jaw_so101_v1", "positions": positions},
        ]
    poses = kp.kinex_urdf(
        core,
        {ARM_DEVICE: (arm_xml, kp.ARM_BASE_LINK), GRIPPER_DEVICE: (gripper_xml, kp.GRIPPER_LINK)},
        requests,
    )["poses"]
    arm_base = _frame(rendered[ARM_DEVICE]["frames"]["base"])
    tcp = _frame(rendered[GRIPPER_DEVICE]["frames"]["tcp"])
    assert rendered[GRIPPER_DEVICE]["frames"]["base"]["parent"] == f"{ARM_DEVICE}:{kp.GRIPPER_LINK}"
    for index, q in enumerate(configurations):
        for name, value in zip(lab.joint_names, q):
            data.qpos[model.joint(name).qposadr[0]] = value
        mujoco.mj_kinematics(model, data)
        tool, gripper_link, jaw = (_pose(p) for p in poses[3 * index : 3 * index + 3])
        # tool_link = press tip, +z its tool axis (the site's +z)
        site = model.site("left_press_tip").id
        world_tool = _compose(arm_base, tool)
        np.testing.assert_allclose(world_tool[0], data.site_xpos[site], atol=1e-6)
        np.testing.assert_allclose(world_tool[1][:, 2], data.site_xmat[site].reshape(3, 3)[:, 2], atol=1e-6)
        # gripper base = the arm's left_gripper link; tcp = gripperframe, +z its +x
        world_link = _compose(arm_base, gripper_link)
        expected_link = kp.gripper_link_pose(model, data)
        np.testing.assert_allclose(world_link[0], expected_link[0], atol=1e-6)
        np.testing.assert_allclose(world_link[1], expected_link[1], atol=1e-6)
        world_tcp = _compose(world_link, tcp)
        expected_tcp = kp.tcp_pose(model, data)
        np.testing.assert_allclose(world_tcp[0], expected_tcp[0], atol=1e-6)
        np.testing.assert_allclose(world_tcp[1], expected_tcp[1], atol=1e-6)
        # the moving jaw: its MuJoCo body moved to its joint anchor
        world_jaw = _compose(world_link, jaw)
        body = model.body("left_moving_jaw_so101_v1").id
        anchor = data.xpos[body] + data.xmat[body].reshape(3, 3) @ model.joint(GRIPPER_JOINT_NAME).pos
        np.testing.assert_allclose(world_jaw[0], anchor, atol=1e-6)
        np.testing.assert_allclose(world_jaw[1], data.xmat[body].reshape(3, 3), atol=1e-6)


def test_camera_profile_projects_world_points_onto_their_pixels(rendered):
    camera = rendered[CAMERA_DEVICE]
    projection = camera["color"]["projection"]
    position, rotation = _frame(camera["frames"]["base"])
    lab = CapabilityLab()
    model, data = lab.model, lab.data
    renderer = mujoco.Renderer(model, IMAGE_HEIGHT, IMAGE_WIDTH)
    try:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="panel_cam")
        segments = renderer.render()
    finally:
        renderer.close()
    for name in (*LAMPS, "panel_element_1_geom", "panel_element_4_geom"):
        geom = model.geom(name).id
        local = rotation.T @ (data.geom_xpos[geom] - position)  # optical frame: +z forward
        assert local[2] > 0.0
        u = projection["fx"] * local[0] / local[2] + projection["cx"]
        v = projection["fy"] * local[1] / local[2] + projection["cy"]
        pixel = segments[int(round(v)), int(round(u))]
        assert (pixel[0], pixel[1]) == (geom, mujoco.mjtObj.mjOBJ_GEOM), name


def test_world_profile_is_the_mujoco_world(rendered, model):
    world = rendered[WORLD_DEVICE]
    assert world["frames"]["base"] == {"parent": None, "translation_m": None, "rotation_xyzw": None}
    for device in (ARM_DEVICE, PANEL_DEVICE, CAMERA_DEVICE):
        assert rendered[device]["frames"]["base"]["parent"] == f"{WORLD_DEVICE}:base"
    (table,) = world["surfaces"]
    assert table["pose"]["translation_m"][2] == pytest.approx(0.784, abs=1e-3)
    assert all(math.isfinite(v) for v in table["extent"]["size_m"])
    assert json.loads(json.dumps(world))  # plain data
