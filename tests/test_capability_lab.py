from __future__ import annotations

import json
import math
from dataclasses import asdict

import mujoco
import numpy as np
import pytest

from sim2claw.capability import lab as lab_module
from sim2claw.capability.lab import (
    BUTTON_TRAVEL_M,
    GRIPPER_CLOSED_RAD,
    LAMPS,
    PANEL_BODY,
    PANEL_CAMERA,
    READY_POSE_LEFT,
    SWITCH_TRAVEL_M,
    CapabilityLab,
    element_body_name,
    element_joint_name,
)
from sim2claw.capability.sim_device import SimArmDevice
from sim2claw.capability.types import (
    ArmDevice,
    AuthorityTier,
    ExecutionStatus,
    JointTrajectory,
    TrajectoryPoint,
)

DOWN = np.array([0.0, 0.0, -1.0])
WIRING_WORDS = ("lamp", "button", "switch", "toggle", "momentary", "decoy", "wiring")


@pytest.fixture(scope="module")
def lab() -> CapabilityLab:
    return CapabilityLab()


# --------------------------------------------------------------------- helpers
def _press_ik(
    lab: CapabilityLab, target, axis=DOWN, iters: int = 400
) -> tuple[np.ndarray, float, float]:
    """Damped-least-squares IK for the five arm joints.

    Puts ``<arm>_press_tip`` at ``target`` with the site's +z along ``axis``.
    Returns (q, position error m, axis error deg); works on a scratch copy.
    """

    model = lab.model
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = lab.data.qpos
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, lab.tool_site)
    joints = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in lab.joint_names[:5]
    ]
    adr = model.jnt_qposadr[joints]
    dof = model.jnt_dofadr[joints]
    low, high = model.jnt_range[joints].T
    target = np.asarray(target, dtype=float)
    axis = np.asarray(axis, dtype=float)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    q = scratch.qpos[adr].copy()
    for _ in range(iters):
        scratch.qpos[adr] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        position_error = target - scratch.site_xpos[site]
        axis_error = np.cross(scratch.site_xmat[site].reshape(3, 3)[:, 2], axis)
        if np.linalg.norm(position_error) < 2e-5 and np.linalg.norm(axis_error) < 1e-4:
            break
        mujoco.mj_jacSite(model, scratch, jacp, jacr, site)
        jac = np.vstack([jacp[:, dof], 0.1 * jacr[:, dof]])
        err = np.concatenate([position_error, 0.1 * axis_error])
        q = np.clip(q + jac.T @ np.linalg.solve(jac @ jac.T + 4e-4 * np.eye(6), err), low, high)
    scratch.qpos[adr] = q
    mujoco.mj_kinematics(model, scratch)
    z = scratch.site_xmat[site].reshape(3, 3)[:, 2]
    return (
        q,
        float(np.linalg.norm(target - scratch.site_xpos[site])),
        math.degrees(math.acos(float(np.clip(z @ axis, -1.0, 1.0)))),
    )


def _arm_trajectory(lab: CapabilityLab, *points) -> JointTrajectory:
    return JointTrajectory(
        lab.joint_names[:5],
        tuple(TrajectoryPoint(tuple(float(v) for v in q), t) for q, t in points),
    )


def _element_address(lab: CapabilityLab, index: int) -> tuple[int, int]:
    joint = mujoco.mj_name2id(
        lab.model, mujoco.mjtObj.mjOBJ_JOINT, element_joint_name(index)
    )
    return int(lab.model.jnt_qposadr[joint]), int(lab.model.jnt_dofadr[joint])


def _set_arm(lab: CapabilityLab, q) -> None:
    """Place the five arm joints kinematically (no physics step)."""

    for name, value in zip(lab.joint_names[:5], q):
        joint = mujoco.mj_name2id(lab.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lab.data.qpos[lab.model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(lab.model, lab.data)


def _arm_self_contacts(lab: CapabilityLab) -> list[tuple[int, int]]:
    model, data = lab.model, lab.data
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{lab.arm}_base")

    def in_arm(geom: int) -> bool:
        body = int(model.geom_bodyid[geom])
        while body not in (0, base):
            body = int(model.body_parentid[body])
        return body == base

    return [
        (data.contact[i].geom1, data.contact[i].geom2)
        for i in range(data.ncon)
        if in_arm(data.contact[i].geom1) and in_arm(data.contact[i].geom2)
    ]


def _drive_element(lab: CapabilityLab, index: int, value: float, steps: int) -> None:
    """Hold an element joint at ``value`` by direct manipulation, stepping physics."""

    qadr, dof = _element_address(lab, index)
    for _ in range(steps):
        lab.data.qpos[qadr] = value
        lab.data.qvel[dof] = 0.0
        lab.step(1)


def _lamps(lab: CapabilityLab) -> dict[str, bool]:
    return {lamp: lab.observe()[lamp] for lamp in LAMPS}


def _rect_corners(model, data, geom) -> np.ndarray:
    rotation = data.geom_xmat[geom].reshape(3, 3)
    half = model.geom_size[geom]
    return np.array(
        [
            data.geom_xpos[geom][:2] + rotation[:2, :2] @ (half[:2] * np.array([sx, sy]))
            for sx in (-1, 1)
            for sy in (-1, 1)
        ]
    )


# ------------------------------------------------------------- scene and reset
def test_lab_compiles_with_panel_camera_and_tool_sites(lab):
    model = lab.model
    assert model.opt.timestep == pytest.approx(0.005)
    obj = mujoco.mjtObj
    assert mujoco.mj_name2id(model, obj.mjOBJ_BODY, PANEL_BODY) >= 0
    assert mujoco.mj_name2id(model, obj.mjOBJ_CAMERA, PANEL_CAMERA) >= 0
    for arm in ("left", "right"):
        site = mujoco.mj_name2id(model, obj.mjOBJ_SITE, f"{arm}_press_tip")
        gripper = mujoco.mj_name2id(model, obj.mjOBJ_BODY, f"{arm}_gripper")
        assert model.site_bodyid[site] == gripper
    housing = mujoco.mj_name2id(model, obj.mjOBJ_GEOM, "panel_housing")
    assert 2 * model.geom_size[housing] == pytest.approx([0.13, 0.08, 0.025])
    for lamp in LAMPS:
        geom = mujoco.mj_name2id(model, obj.mjOBJ_GEOM, lamp)
        assert (model.geom_contype[geom], model.geom_conaffinity[geom]) == (0, 0)
    assert lab.joint_names == (
        "left_shoulder_pan",
        "left_shoulder_lift",
        "left_elbow_flex",
        "left_wrist_flex",
        "left_wrist_roll",
        "left_gripper",
    )


def test_reset_starts_from_the_ready_pose_with_zero_contacts(lab):
    observation = lab.reset()
    assert lab.data.ncon == 0  # no contact of any kind, arm self-contact included
    assert lab.disallowed_contacts() == []
    assert {lamp: observation[lamp] for lamp in LAMPS} == dict.fromkeys(LAMPS, False)
    state = observation["joint_state"]
    assert state.name == lab.joint_names
    assert state.positions(list(READY_POSE_LEFT)) == pytest.approx(list(READY_POSE_LEFT.values()))
    assert READY_POSE_LEFT["left_gripper"] == GRIPPER_CLOSED_RAD
    assert lab.command() == pytest.approx(state.positions())
    assert state.stamp_s == 0.0
    # The press tip waits over the panel side, well above the press surfaces.
    surfaces = np.array([c.position for c in lab.interface_candidates()])
    tip = lab.tool_position()
    assert np.linalg.norm(tip[:2] - surfaces[:, :2].mean(axis=0)) < 0.1
    assert tip[2] - surfaces[:, 2].max() > 0.06
    lab.step(200)
    assert lab.disallowed_contacts() == []
    for seed in range(8):
        lab.reset(seed, {"panel_xy_m": 0.01, "start_joint_rad": 0.1})
        assert lab.data.ncon == 0, seed
        lab.step(40)
        assert lab.disallowed_contacts() == [], seed


def test_panel_is_clear_of_board_pieces_and_right_arm(lab):
    lab.reset()
    model, data = lab.model, lab.data
    obj = mujoco.mjtObj
    housing = mujoco.mj_name2id(model, obj.mjOBJ_GEOM, "panel_housing")
    fromto = np.zeros(6)
    board = mujoco.mj_name2id(model, obj.mjOBJ_GEOM, "board_collision")
    assert mujoco.mj_geomDistance(model, data, housing, board, 1.0, fromto) > 0.1
    piece_distances = [
        mujoco.mj_geomDistance(model, data, housing, geom, 1.0, fromto)
        for geom in range(model.ngeom)
        if (mujoco.mj_id2name(model, obj.mjOBJ_BODY, model.geom_bodyid[geom]) or "")
        .split("_")[0]
        in {"white", "black", "brown", "tan"}
        and model.geom_contype[geom]
    ]
    assert piece_distances and min(piece_distances) > 0.1
    right_base = data.xpos[mujoco.mj_name2id(model, obj.mjOBJ_BODY, "right_base")]
    panel = data.xpos[mujoco.mj_name2id(model, obj.mjOBJ_BODY, PANEL_BODY)]
    assert np.linalg.norm(right_base[:2] - panel[:2]) > 0.5
    # The housing footprint lies on the tabletop.
    table = mujoco.mj_name2id(model, obj.mjOBJ_GEOM, "tabletop")
    table_rotation = data.geom_xmat[table].reshape(3, 3)[:2, :2]
    for corner in _rect_corners(model, data, housing):
        local = table_rotation.T @ (corner - data.geom_xpos[table][:2])
        assert np.all(np.abs(local) < model.geom_size[table][:2] - 0.01)


def test_every_press_point_is_reachable_from_above_without_disallowed_contact(lab):
    lab.reset()
    low, high = lab.joint_limits[:5].T
    for index, candidate in enumerate(lab.interface_candidates(), start=1):
        surface = np.asarray(candidate.position)
        normal = np.asarray(candidate.normal)
        for offset in (0.03, -BUTTON_TRAVEL_M):
            q, position_error, axis_error = _press_ik(lab, surface + offset * normal)
            assert position_error < 5e-4, (index, offset, position_error)
            assert axis_error < 0.5, (index, offset, axis_error)
            assert np.all(q - low > 0.05) and np.all(high - q > 0.05), (index, offset, q)
        # Pressed pose with the element at full travel: only the element touches.
        _set_arm(lab, q)
        if index < 4:
            lab.data.qpos[_element_address(lab, index)[0]] = -BUTTON_TRAVEL_M
            mujoco.mj_forward(lab.model, lab.data)
        assert lab.disallowed_contacts() == [], index
        # Self-contacts are not "disallowed", but one would stall the press.
        assert _arm_self_contacts(lab) == [], index
        lab.reset()


def test_press_tip_site_is_the_fixed_jaw_tip_pointing_out(lab):
    lab.reset()
    model, data = lab.model, lab.data
    obj = mujoco.mjtObj
    site = mujoco.mj_name2id(model, obj.mjOBJ_SITE, "left_press_tip")
    gripper = mujoco.mj_name2id(model, obj.mjOBJ_BODY, "left_gripper")
    site_axes = data.site_xmat[site].reshape(3, 3)
    body_axes = data.xmat[gripper].reshape(3, 3)
    assert site_axes[:, 2] @ body_axes[:, 2] == pytest.approx(-1.0)
    assert site_axes[:, 0] @ body_axes[:, 0] == pytest.approx(1.0)
    spheres = [
        data.geom_xpos[mujoco.mj_name2id(model, obj.mjOBJ_GEOM, f"left_fixed_jaw_sph_tip{i}")]
        for i in (1, 2, 3)
    ]
    assert np.linalg.norm(lab.tool_position() - np.mean(spheres, axis=0)) < 0.007

    # Hover over element 2 tool-down, then ray-cast back at the jaw along -z.
    candidate = lab.interface_candidates()[1]
    q, _, _ = _press_ik(lab, np.asarray(candidate.position) + 0.03 * np.asarray(candidate.normal))
    _set_arm(lab, q)
    tip = lab.tool_position()
    out = data.site_xmat[site].reshape(3, 3)
    collision_groups = np.array([0, 0, 0, 1, 1, 0], dtype=np.uint8)
    hit = np.zeros(1, dtype=np.int32)
    distance = mujoco.mj_ray(
        model, data, tip + 0.01 * out[:, 2], -out[:, 2], collision_groups, 1, -1, hit
    )
    assert distance == pytest.approx(0.01, abs=5e-4)
    assert model.geom_bodyid[hit[0]] == gripper
    for dx in np.linspace(-0.012, 0.012, 9):
        for dy in np.linspace(-0.012, 0.012, 9):
            start = tip + out @ np.array([dx, dy, 0.01])
            distance = mujoco.mj_ray(
                model, data, start, -out[:, 2], collision_groups, 1, -1, hit
            )
            assert distance < 0 or distance > 0.01 - 2e-4, (dx, dy, distance)
    lab.reset()


# ---------------------------------------------------------- candidates, axes
def test_candidates_are_ordered_geometry_with_no_wiring(lab):
    lab.reset()
    candidates = lab.interface_candidates()
    assert [c.element_id for c in candidates] == [f"element_{i}" for i in range(1, 5)]
    assert {c.source for c in candidates} == {"fixture_geometry"}
    long_axis, _ = (np.asarray(a) for a in lab.tangent_axes())
    positions = np.array([c.position for c in candidates])
    assert np.all(np.diff(positions @ long_axis) > 0)
    gaps = [
        np.linalg.norm(a - b) for i, a in enumerate(positions) for b in positions[i + 1 :]
    ]
    assert min(gaps) >= 0.03 - 1e-9
    for index, candidate in enumerate(candidates, start=1):
        assert np.asarray(candidate.normal) == pytest.approx([0.0, 0.0, 1.0])
        assert 0.005 < candidate.extent_m < 0.015
        body = mujoco.mj_name2id(lab.model, mujoco.mjtObj.mjOBJ_BODY, element_body_name(index))
        assert np.linalg.norm(positions[index - 1][:2] - lab.data.xpos[body][:2]) < 1e-9

    text = json.dumps([asdict(c) for c in candidates]).lower()
    assert not [word for word in WIRING_WORDS if word in text]
    public = [name for name in dir(lab_module) if not name.startswith("_")]
    assert not [name for name in public if "wiring" in name.lower()]


def test_tangent_axes_span_the_panel_plane(lab):
    lab.reset()
    long_axis, short_axis = (np.asarray(a) for a in lab.tangent_axes())
    normal = np.asarray(lab.interface_candidates()[0].normal)
    assert np.linalg.norm(long_axis) == pytest.approx(1.0)
    assert np.linalg.norm(short_axis) == pytest.approx(1.0)
    assert long_axis @ short_axis == pytest.approx(0.0, abs=1e-12)
    assert long_axis @ normal == pytest.approx(0.0, abs=1e-12)
    assert np.cross(long_axis, short_axis) == pytest.approx(normal)


# ------------------------------------------------------------------- rendering
def test_rendered_lamps_agree_with_logical_lamps(lab):
    lab.reset()
    renderer = mujoco.Renderer(lab.model, 240, 320)
    try:
        seen = []

        def check() -> None:
            logical = _lamps(lab)
            assert lab.observe_rendered(renderer) == logical
            seen.append(tuple(logical.values()))

        check()
        _drive_element(lab, 2, -BUTTON_TRAVEL_M, 10)
        lab.step(40)
        check()  # lamp_b only
        _drive_element(lab, 4, SWITCH_TRAVEL_M, 10)
        check()  # lamp_b, lamp_c
        _drive_element(lab, 1, -BUTTON_TRAVEL_M, 10)
        check()  # all three
        lab.step(40)
        _drive_element(lab, 4, -SWITCH_TRAVEL_M, 10)
        _drive_element(lab, 1, -BUTTON_TRAVEL_M, 10)
        check()  # lamp_a, lamp_b
        assert len(set(seen)) == 5
    finally:
        renderer.close()
    assert lab.observe_rendered() == _lamps(lab)


def test_rendered_lamp_hidden_by_the_arm_reads_none(lab):
    lab.reset()
    _drive_element(lab, 2, -BUTTON_TRAVEL_M, 10)
    lab.step(40)
    assert _lamps(lab) == {"lamp_a": False, "lamp_b": True, "lamp_c": False}
    lamp_b = mujoco.mj_name2id(lab.model, mujoco.mjtObj.mjOBJ_GEOM, "lamp_b")
    _, short_axis = (np.asarray(a) for a in lab.tangent_axes())
    target = lab.data.geom_xpos[lamp_b] + 0.03 * short_axis + np.array([0.0, 0.0, 0.02])
    q, _, _ = _press_ik(lab, target)
    _set_arm(lab, q)  # gripper between panel_cam and lamp_b
    assert lab.disallowed_contacts() == []
    renderer = mujoco.Renderer(lab.model, 240, 320)
    try:
        assert lab.observe_rendered(renderer) == {
            "lamp_a": False,
            "lamp_b": None,
            "lamp_c": False,
        }
        _drive_element(lab, 2, -BUTTON_TRAVEL_M, 10)  # lamp_b off, still hidden
        lab.step(40)
        _set_arm(lab, q)
        assert not lab.observe()["lamp_b"]
        assert lab.observe_rendered(renderer)["lamp_b"] is None
    finally:
        renderer.close()


def _press_and_hold(lab, device, index, depth):
    """Move over an element and press it, leaving the arm pressing."""

    candidate = lab.interface_candidates()[index - 1]
    surface = np.asarray(candidate.position)
    normal = np.asarray(candidate.normal)
    hover, _, _ = _press_ik(lab, surface + 0.03 * normal)
    pressed, _, _ = _press_ik(lab, surface - depth * normal)
    assert device.execute(_arm_trajectory(lab, (hover, 1.5))).ok
    assert device.execute(_arm_trajectory(lab, (pressed, 0.8)), settle_s=0.3).ok
    return hover


def test_rendered_lamps_agree_while_each_element_is_actuated(lab):
    renderer = mujoco.Renderer(lab.model, 240, 320)
    device = SimArmDevice(lab)
    try:
        for index, depth in ((1, 0.007), (2, 0.007), (3, 0.007), (3, 0.003)):
            lab.reset()
            hover = _press_and_hold(lab, device, index, depth)
            assert lab.observe_rendered(renderer) == _lamps(lab), (index, depth)
            if index == 1:
                assert _lamps(lab)["lamp_a"]  # momentary, seen while held
            assert device.execute(_arm_trajectory(lab, (hover, 0.8))).ok
            assert lab.observe_rendered(renderer) == _lamps(lab), (index, "released")

        lab.reset()
        candidate = lab.interface_candidates()[3]
        surface = np.asarray(candidate.position)
        normal = np.asarray(candidate.normal)
        long_axis = np.asarray(lab.tangent_axes()[0])
        hover, _, _ = _press_ik(lab, surface + 0.03 * normal)
        assert device.execute(_arm_trajectory(lab, (hover, 1.5))).ok
        path = []
        for step, fraction in enumerate(np.linspace(0.0, 1.0, 9)):
            q, _, _ = _press_ik(lab, surface - 0.001 * normal + 0.018 * fraction * long_axis)
            path.append((q, 0.8 + 0.25 * step))
            if step in (0, 4, 8):
                assert device.execute(_arm_trajectory(lab, *path), settle_s=0.1).ok
                path = []
                assert lab.observe_rendered(renderer) == _lamps(lab), ("slide", fraction)
        assert _lamps(lab)["lamp_c"]
    finally:
        renderer.close()


# ------------------------------------------------------- reset and perturbation
def test_reset_is_deterministic_for_a_seed(lab):
    perturbations = {"panel_xy_m": 0.01, "start_joint_rad": 0.05, "initial_lamp_state_random": 1.0}

    def snapshot(seed):
        observation = lab.reset(seed, perturbations)
        return (
            lab.data.qpos.copy(),
            lab.model.body_pos.copy(),
            {lamp: observation[lamp] for lamp in LAMPS},
        )

    first, again, other = snapshot(7), snapshot(7), snapshot(8)
    assert np.array_equal(first[0], again[0])
    assert np.array_equal(first[1], again[1])
    assert first[2] == again[2]
    assert not np.array_equal(first[0], other[0])
    lab.step(50)
    lab.reset(7, perturbations)
    lab.step(50)
    replay = lab.data.qpos.copy()
    lab.reset(7, perturbations)
    lab.step(50)
    assert np.array_equal(replay, lab.data.qpos)


def test_perturbations_move_panel_and_arm_and_randomize_lamps(lab):
    nominal = lab.reset()
    panel = mujoco.mj_name2id(lab.model, mujoco.mjtObj.mjOBJ_BODY, PANEL_BODY)
    nominal_panel = lab.model.body_pos[panel].copy()
    nominal_candidate = np.asarray(lab.interface_candidates()[0].position)
    nominal_q = nominal["joint_state"].positions()

    lab.reset(1, {"panel_xy_m": 0.02})
    offset = lab.model.body_pos[panel] - nominal_panel
    assert 0 < np.abs(offset[:2]).max() <= 0.02 and offset[2] == 0.0
    moved = np.asarray(lab.interface_candidates()[0].position) - nominal_candidate
    assert moved == pytest.approx(offset, abs=1e-9)

    q = lab.reset(1, {"start_joint_rad": 0.05})["joint_state"].positions()
    assert 0 < np.abs(q[:5] - nominal_q[:5]).max() <= 0.05
    assert q[5] == nominal_q[5]
    assert lab.command()[:5] == pytest.approx(q[:5])

    toggles, switches = set(), []
    qadr, _ = _element_address(lab, 4)
    for seed in range(20):
        observation = lab.reset(seed, {"initial_lamp_state_random": 1.0})
        toggles.add(observation["lamp_b"])
        position = lab.data.qpos[qadr]
        switches.append(position)
        if position > 0.4 * SWITCH_TRAVEL_M:
            assert observation["lamp_c"]
        if position < -0.4 * SWITCH_TRAVEL_M:
            assert not observation["lamp_c"]
        assert not observation["lamp_a"]
    assert toggles == {True, False}
    assert np.ptp(switches) > SWITCH_TRAVEL_M

    lab.reset()
    assert lab.model.body_pos[panel] == pytest.approx(nominal_panel)
    with pytest.raises(ValueError, match="unknown perturbation"):
        lab.reset(0, {"lighting": 0.1})
    with pytest.raises(ValueError):
        lab.reset(0, {"panel_xy_m": -0.01})


# ------------------------------------------------- element physics and wiring
def test_element_1_is_momentary(lab):
    lab.reset()
    _drive_element(lab, 1, -0.4 * BUTTON_TRAVEL_M, 10)
    assert not lab.observe()["lamp_a"]
    _drive_element(lab, 1, -BUTTON_TRAVEL_M, 10)
    assert _lamps(lab) == {"lamp_a": True, "lamp_b": False, "lamp_c": False}
    lab.step(20)  # released: the spring returns it within 0.1 s
    assert not lab.observe()["lamp_a"]


def test_element_2_toggles_once_per_press(lab):
    lab.reset()
    _drive_element(lab, 2, -0.4 * BUTTON_TRAVEL_M, 10)
    assert not lab.observe()["lamp_b"]
    lab.step(20)
    states = []
    for _ in range(3):
        _drive_element(lab, 2, -BUTTON_TRAVEL_M, 30)  # long hold: one flip only
        lab.step(40)
        states.append(lab.observe()["lamp_b"])
    assert states == [True, False, True]
    assert not lab.observe()["lamp_a"] and not lab.observe()["lamp_c"]


def test_element_3_changes_nothing(lab):
    lab.reset()
    before = _lamps(lab)
    for _ in range(2):
        _drive_element(lab, 3, -BUTTON_TRAVEL_M, 20)
        assert _lamps(lab) == before
        lab.step(40)
        assert _lamps(lab) == before


def test_element_4_switch_latches_and_stays_where_pushed(lab):
    lab.reset()
    qadr, _ = _element_address(lab, 4)
    assert lab.data.qpos[qadr] == pytest.approx(-SWITCH_TRAVEL_M)
    _drive_element(lab, 4, SWITCH_TRAVEL_M, 5)
    lab.step(100)
    assert lab.data.qpos[qadr] == pytest.approx(SWITCH_TRAVEL_M, abs=2e-4)
    assert lab.observe()["lamp_c"]
    _drive_element(lab, 4, 0.0, 5)  # between the thresholds: unchanged
    lab.step(100)
    assert lab.data.qpos[qadr] == pytest.approx(0.0, abs=2e-4)
    assert lab.observe()["lamp_c"]
    _drive_element(lab, 4, -SWITCH_TRAVEL_M, 5)
    lab.step(100)
    assert not lab.observe()["lamp_c"]
    assert _lamps(lab) == dict.fromkeys(LAMPS, False)


def test_buttons_spring_back_and_rest_without_jitter(lab):
    lab.reset()
    for index in (1, 2, 3):
        qadr, dof = _element_address(lab, index)
        _drive_element(lab, index, -BUTTON_TRAVEL_M, 10)
        lab.step(20)  # 0.1 s after release it is back at the top stop
        assert lab.data.qpos[qadr] > -2e-4, index
        lab.step(20)
        speeds = []
        for _ in range(100):
            lab.step(1)
            speeds.append(abs(lab.data.qvel[dof]))
        assert max(speeds) < 1e-5, index
        assert abs(lab.data.qpos[qadr]) < 2e-4, index


# --------------------------------------------------------------- SimArmDevice
def test_device_satisfies_protocol_and_rejects_bad_goals(lab):
    lab.reset()
    device = SimArmDevice(lab)
    assert isinstance(device, ArmDevice)
    assert device.arm == "left" and device.tier is AuthorityTier.SIMULATION
    assert device.joint_names == lab.joint_names
    unknown = JointTrajectory(
        ("left_elbow_flex", "right_elbow_flex"), (TrajectoryPoint((0.0, 0.0), 1.0),)
    )
    result = device.execute(unknown)
    assert result.status is ExecutionStatus.REJECTED and "right_elbow_flex" in result.message
    out_of_range = JointTrajectory(("left_elbow_flex",), (TrajectoryPoint((2.0,), 1.0),))
    result = device.execute(out_of_range)
    assert result.status is ExecutionStatus.REJECTED and "range" in result.message
    empty = JointTrajectory((), (TrajectoryPoint((), 1.0),))
    result = device.execute(empty)
    assert result.status is ExecutionStatus.REJECTED and "no joints" in result.message
    assert lab.data.time == 0.0 and device.last_trace == []
    assert result.final_state == device.joint_state()


def test_device_executes_short_trajectory_within_tolerance(lab):
    lab.reset()
    device = SimArmDevice(lab)
    start = device.joint_state().positions()
    goal = start[:5] + np.array([0.1, -0.1, 0.1, -0.1, 0.1])
    result = device.execute(_arm_trajectory(lab, (goal, 1.0)), settle_s=0.3)
    assert result.ok, result.message
    final = result.final_state.positions()
    assert final[:5] == pytest.approx(goal, abs=0.01)
    assert final[5] == pytest.approx(start[5], abs=0.01)  # omitted gripper held
    assert result.max_tracking_error_rad < 0.05
    assert len(device.last_trace) == 260
    assert set(device.last_trace[0]) == {"time_s", *LAMPS}
    assert device.last_trace[-1]["time_s"] == pytest.approx(1.3)
    assert device.observe()["joint_state"] == device.joint_state()


def test_device_aborts_on_tracking_error(lab):
    lab.reset()
    device = SimArmDevice(lab)
    goal = device.joint_state().positions()[:5] + 0.2
    result = device.execute(_arm_trajectory(lab, (goal, 0.5)), max_tracking_error_rad=1e-5)
    assert result.status is ExecutionStatus.ABORTED
    assert result.max_tracking_error_rad > 1e-5


def _drive_into_table(lab: CapabilityLab, device: SimArmDevice):
    """Hover over element_2, move over bare tabletop, then aim 2 cm into it."""

    candidate = lab.interface_candidates()[1]
    surface = np.asarray(candidate.position)
    hover, _, _ = _press_ik(lab, surface + 0.03 * np.asarray(candidate.normal))
    _, short_axis = (np.asarray(a) for a in lab.tangent_axes())
    panel = lab.data.xpos[mujoco.mj_name2id(lab.model, mujoco.mjtObj.mjOBJ_BODY, PANEL_BODY)]
    spot = panel - 0.08 * short_axis  # bare tabletop beside the housing
    above, _, _ = _press_ik(lab, spot + np.array([0.0, 0.0, 0.04]))
    below, position_error, _ = _press_ik(lab, spot + np.array([0.0, 0.0, -0.02]))
    assert position_error < 1e-3
    result = device.execute(_arm_trajectory(lab, (hover, 1.5), (above, 2.5), (below, 3.5)))
    return result, spot, above, below


def test_device_reports_collision_when_driven_into_table(lab):
    lab.reset()
    device = SimArmDevice(lab)
    result, spot, _, _ = _drive_into_table(lab, device)
    assert result.status is ExecutionStatus.COLLISION
    assert any(name.endswith("|tabletop") for name in result.disallowed_contacts)
    assert 2.5 < lab.data.time < 3.5
    assert device.last_trace[-1]["time_s"] == pytest.approx(lab.data.time)
    # The arm stops where it hit instead of pushing on to the goal.
    lab.step(100)
    assert lab.tool_position()[2] > spot[2] - 0.003


def test_device_recovers_from_a_collision_by_retreating(lab):
    lab.reset()
    device = SimArmDevice(lab)
    result, _, above, below = _drive_into_table(lab, device)
    assert result.status is ExecutionStatus.COLLISION
    assert lab.disallowed_contacts()  # still touching the table
    # Pushing further into a tolerated contact is still a collision ...
    deeper = device.execute(_arm_trajectory(lab, (below, 1.0)))
    assert deeper.status is ExecutionStatus.COLLISION
    assert any(name.endswith("|tabletop") for name in deeper.disallowed_contacts)
    # ... but a retreat out of it succeeds and the contact clears.
    retreat = device.execute(_arm_trajectory(lab, (above, 1.0)))
    assert retreat.ok, (retreat.message, retreat.disallowed_contacts)
    assert lab.disallowed_contacts() == []
    # Touching the table again after separating is a new collision.
    again = device.execute(_arm_trajectory(lab, (below, 1.0)))
    assert again.status is ExecutionStatus.COLLISION


def test_hold_reports_a_new_disallowed_contact(lab):
    lab.reset()
    device = SimArmDevice(lab)
    result, _, above, below = _drive_into_table(lab, device)
    assert device.execute(_arm_trajectory(lab, (above, 1.0))).ok
    command = lab.command()
    command[:5] = below
    lab.set_command(command)  # a stale command that drives into the table
    before = len(device.last_trace)
    held = device.hold(1.0)
    assert held.status is ExecutionStatus.COLLISION
    assert any(name.endswith("|tabletop") for name in held.disallowed_contacts)
    assert 0 < len(device.last_trace) - before < 200  # stopped early


def _press(lab, device, index, depth):
    candidate = lab.interface_candidates()[index - 1]
    surface = np.asarray(candidate.position)
    normal = np.asarray(candidate.normal)
    hover, _, _ = _press_ik(lab, surface + 0.03 * normal)
    pressed, _, _ = _press_ik(lab, surface - depth * normal)
    assert device.execute(_arm_trajectory(lab, (hover, 1.5))).ok
    down = device.execute(_arm_trajectory(lab, (hover, 0.0), (pressed, 0.8)), settle_s=0.3)
    trace = list(device.last_trace)
    up = device.execute(_arm_trajectory(lab, (pressed, 0.0), (hover, 0.8)), settle_s=0.3)
    return down, up, trace + device.last_trace


def test_device_presses_buttons_with_the_tool_tip(lab):
    lab.reset()
    device = SimArmDevice(lab)
    down, up, trace = _press(lab, device, 1, depth=0.007)
    assert down.ok and up.ok, (down.disallowed_contacts, up.disallowed_contacts)
    assert any(entry["lamp_a"] for entry in trace)
    assert _lamps(lab) == dict.fromkeys(LAMPS, False)
    down, up, trace = _press(lab, device, 2, depth=0.007)
    assert down.ok and up.ok
    assert _lamps(lab) == {"lamp_a": False, "lamp_b": True, "lamp_c": False}
    assert not any(entry["lamp_a"] for entry in trace)


def test_device_slides_the_switch_with_the_tool_tip(lab):
    lab.reset()
    device = SimArmDevice(lab)
    candidate = lab.interface_candidates()[3]
    surface = np.asarray(candidate.position)
    normal = np.asarray(candidate.normal)
    long_axis = np.asarray(lab.tangent_axes()[0])
    hover, _, _ = _press_ik(lab, surface + 0.03 * normal)
    assert device.execute(_arm_trajectory(lab, (hover, 1.5))).ok
    path = [(hover, 0.0)]
    for step, fraction in enumerate(np.linspace(0.0, 1.0, 9)):
        q, error, _ = _press_ik(lab, surface - 0.001 * normal + 0.018 * fraction * long_axis)
        assert error < 1e-3
        path.append((q, 0.8 + 0.25 * step))
    lift, _, _ = _press_ik(lab, surface + 0.018 * long_axis + 0.03 * normal)
    path.append((lift, path[-1][1] + 0.8))
    result = device.execute(_arm_trajectory(lab, *path), settle_s=0.5)
    assert result.ok, result.disallowed_contacts
    qadr, _ = _element_address(lab, 4)
    assert lab.data.qpos[qadr] > 0.4 * SWITCH_TRAVEL_M
    assert lab.observe()["lamp_c"]


def test_gravity_sag_tool_error_at_a_press_pose_is_small(lab):
    lab.reset()
    device = SimArmDevice(lab)
    candidate = lab.interface_candidates()[1]
    target = np.asarray(candidate.position) + 0.01 * np.asarray(candidate.normal)
    q, _, _ = _press_ik(lab, target)
    assert device.execute(_arm_trajectory(lab, (q, 1.5)), settle_s=1.0).ok
    # Measured ~0.2 mm (P-only servos, no gravity compensation); bound is generous.
    assert np.linalg.norm(lab.tool_position() - target) < 0.002


def test_hold_keeps_commands_and_appends_to_trace(lab):
    lab.reset()
    device = SimArmDevice(lab)
    here = device.joint_state().positions()[:5]
    assert device.execute(_arm_trajectory(lab, (here, 0.1)), settle_s=0.0).ok
    before = len(device.last_trace)
    command = lab.command()
    held = device.hold(0.25)
    assert held.ok and held.final_state == device.joint_state()
    assert len(device.last_trace) == before + 50
    assert lab.command() == pytest.approx(command)


def test_right_arm_lab_and_invalid_arm():
    right = CapabilityLab(arm="right")
    assert right.joint_names[0] == "right_shoulder_pan"
    assert right.data.ncon == 0 and right.disallowed_contacts() == []
    assert right.observe()["joint_state"].positions(["right_gripper"])[0] == pytest.approx(
        GRIPPER_CLOSED_RAD
    )
    with pytest.raises(ValueError):
        CapabilityLab(arm="middle")
