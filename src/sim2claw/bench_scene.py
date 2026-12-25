"""Opt-in December bench model. All transforms map local coordinates to their parent."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .current_workcell import ROBOT_JOINTS, current_square_center
from .home_workcell import (
    HOME_VISUAL_CONFIG,
    _add_marker_pattern,
    _replace_hackathon_visuals,
)
from .paths import DEFAULT_CAPTURE_CONFIG, REPO_ROOT
from .post_hackathon_home_workspace_geometry_camera import _candidate_spec

PROFILE = REPO_ROOT / "configs/scenes/so101_bench_dec01_v1.json"
NAMES = tuple("left_" + name for name in ROBOT_JOINTS)
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def pose(rotation, translation):
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def rotvec_pose(v):
    return pose(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6])


def scene_inputs():
    """Apply reviewed home measurements to the existing scene generator."""
    cfg = json.loads(DEFAULT_CAPTURE_CONFIG.read_text())
    decisions = REPO_ROOT / "configs/decisions"
    metrology = json.loads(
        (
            decisions / "post_hackathon_home_workspace_metrology_v1_closeout.json"
        ).read_text()
    )
    geometry = json.loads(
        (
            decisions / "post_hackathon_home_workspace_geometry_camera_v2_closeout.json"
        ).read_text()
    )["board_object_geometry"]
    estimates = cfg["simulation_estimates"]
    estimates["board"].update(
        side_m=geometry["candidate_playing_side_m"],
        frame_width_m=geometry["candidate_frame_width_m"],
        thickness_m=metrology["board_geometry"]["candidate_thickness_m"],
    )
    mount = metrology["translation_candidate"]["candidate_mount_in_table_frame_xyz_m"]
    estimates["robots"][0]["mount_in_table_frame_xyz_m"] = mount
    estimates["robots"][0]["clamp_contact_in_table_frame_xy_m"] = mount[:2]
    return cfg, geometry["candidate_pawn_height_m"]


def base_spec():
    cfg, pawn_height = scene_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.json"
        path.write_text(json.dumps(cfg))
        spec = _candidate_spec(
            path, pawn_height_m=pawn_height, canonical_piece_reset=True
        )
        _replace_hackathon_visuals(
            spec,
            config_path=path,
            visual_config_path=HOME_VISUAL_CONFIG,
            board_center_in_table_frame_xy_m=None,
            board_yaw_relative_to_table_degrees=None,
        )
        a1, b1, a2 = [
            np.asarray(current_square_center(s, config_path=path))
            for s in ("a1", "b1", "a2")
        ]
    dx, dy = b1 - a1, a2 - a1
    board = pose(
        np.column_stack([dx / np.linalg.norm(dx), dy / np.linalg.norm(dy), [0, 0, 1]]),
        a1 - (dx + dy) / 2,
    )
    for geom in spec.geoms:
        if geom.name.startswith("home_") and (
            "wall" in geom.name or "backsplash" in geom.name
        ):
            geom.group = 0
    # The filmed near-left square (a1) is dark. Preserve the same materials.
    light = spec.geom("square_0_0").rgba.copy()
    dark = spec.geom("square_0_1").rgba.copy()
    for x in range(8):
        for y in range(8):
            spec.geom(f"square_{x}_{y}").rgba = dark if (x + y) % 2 == 0 else light
    for name in ("right_base", "right_edge_clamp"):
        spec.delete(spec.body(name))
    # Two front frame tags are visible in the December C922 image.
    corner = spec.body("home_small_board_frame_tag")
    opposite = corner.parent.add_body(
        name="bench_opposite_front_tag", pos=corner.pos.copy(), quat=corner.quat.copy()
    )
    # Express the measured image-side placement symmetrically in board coordinates.
    span = (
        cfg["simulation_estimates"]["board"]["side_m"]
        + 2 * cfg["simulation_estimates"]["board"]["frame_width_m"]
    )
    opposite.pos[0] += span - 2 * 0.018
    _add_marker_pattern(
        opposite,
        prefix="bench_opposite_tag",
        center_xy=(0.0, 0.0),
        black_boundary_side=0.02,
        z=float(corner.geoms[0].pos[2]),
    )
    return spec, board


def place(element, transform):
    element.pos = transform[:3, 3]
    element.quat = Rotation.from_matrix(transform[:3, :3]).as_quat(scalar_first=True)


def build_bench(profile=None):
    """Return an independent MuJoCo model and its board-to-world matrix in metres."""
    p = json.loads(PROFILE.read_text()) if profile is None else profile
    spec, board = base_spec()
    initial = spec.compile()
    base = initial.body("left_base")
    base_board = np.linalg.inv(board) @ pose(
        Rotation.from_quat(base.quat, scalar_first=True).as_matrix(), base.pos
    )
    shift = p["base_delta_board_m_yaw_rad"]
    base_board[:3, 3] += shift[:3]
    base_board[:3, :3] = (
        Rotation.from_rotvec([0, 0, shift[3]]).as_matrix() @ base_board[:3, :3]
    )
    # Attached arm base is a child of the named mount frame.
    original_world = pose(
        Rotation.from_quat(base.quat, scalar_first=True).as_matrix(), base.pos
    )
    place(spec.body("left_base"), np.linalg.inv(original_world) @ board @ base_board)
    clamp = spec.body("left_edge_clamp")
    clamp.pos[:] += board[:3, :3] @ np.asarray(shift[:3])
    for camera, cal in p["fixed_cameras"].items():
        size = cal["size_px"]
        cam = spec.worldbody.add_camera(name=camera)
        place(cam, board @ np.linalg.inv(rotvec_pose(cal["board_to_cv"])) @ CV_TO_GL)
        cam.fovy = np.rad2deg(2 * np.arctan(size[1] / (2 * cal["focal_px"])))
        cam.resolution = size
    wrist = spec.body("left_gripper").add_camera(name="bench_wrist")
    place(wrist, np.linalg.inv(rotvec_pose(p["tool_to_cv"])) @ CV_TO_GL)
    wrist.fovy = np.rad2deg(2 * np.arctan(360 / p["wrist_focal_px"]))
    wrist.resolution = [1280, 720]
    # Appearance-only approximations of the exposed camera board and rubber
    # pads. The measured mass/CAD inertia prior remains independent of these.
    mount = spec.body("left_gripper")
    cv_local = np.linalg.inv(rotvec_pose(p["tool_to_cv"]))
    housing = mount.add_geom(
        name="bench_innomaker_housing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.013, 0.013, 0.007],
        rgba=[0.1, 0.12, 0.12, 1],
        mass=0,
        contype=0,
        conaffinity=0,
    )
    place(housing, cv_local @ pose(np.eye(3), [0, 0, -0.008]))
    for body, point in p["pad_sites_m"].items():
        spec.body(body).add_geom(
            name="bench_rubber_" + body,
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=point,
            size=[0.006, 0.008, 0.007],
            rgba=[0.64, 0.13, 0.16, 1],
            mass=0,
            contype=0,
            conaffinity=0,
        )
        spec.body(body).add_site(
            name="bench_pad_" + body, pos=point, size=[0.002] * 3, group=3
        )
    model = spec.compile()
    for i, name in enumerate(NAMES):
        joint, act = model.joint(name), model.actuator(name)
        joint.range[:] = act.ctrlrange[:] = to_model(p["native_limits"][i], i, p)
        stiffness = p["kp_Nm_per_rad"][i]
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = (
            stiffness,
            -stiffness,
            -p["kv_Nms_per_rad"][i],
        )
        model.dof_frictionloss[joint.dofadr] = p["friction_Nm"][i]
        model.dof_solimp[joint.dofadr, :2] = 0.99
    return model, board


def to_model(value, i, profile):
    return np.asarray(value) * profile["scale_rad"][i] + profile["offset_rad"][i]


def project(data, name, xyz_world, focal, size, radial=(0.0, 0.0)):
    cam = data.camera(name)
    cv = (
        (np.atleast_2d(xyz_world) - cam.xpos)
        @ cam.xmat.reshape(3, 3)
        @ CV_TO_GL[:3, :3]
    )
    if np.any(cv[:, 2] <= 0):
        raise ValueError(f"point behind {name}")
    xy = cv[:, :2] / cv[:, 2, None]
    r2 = np.sum(xy**2, axis=1, keepdims=True)
    return np.asarray(size) / 2 + focal * xy * (1 + r2 * (radial[0] + radial[1] * r2))
