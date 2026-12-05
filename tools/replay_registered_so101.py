"""Build an offline MuJoCo replay of a photographed SO-101 posture.

The fitted mount maps base-local points into the board frame (+file, +rank, up).
The six model angles belong to the observed raw sample and calibration profile.
The output includes the scene and a named rest keyframe for kinematic inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sim2claw.capture import load_capture_config
from sim2claw.current_workcell import (
    ROBOT_JOINTS,
    build_current_workcell_spec,
    current_square_center,
    initialize_robot_poses,
)
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.scene import scene_geometry


def read(path: Path):
    return json.loads(path.read_bytes())


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def board_to_world(config_path: Path):
    a1, b1, a2 = (
        np.array(current_square_center(s, config_path=config_path))
        for s in ("a1", "b1", "a2")
    )
    u, v = b1 - a1, a2 - a1
    result = np.eye(4)
    result[:3, :3] = np.column_stack(
        (u / np.linalg.norm(u), v / np.linalg.norm(v), [0.0, 0.0, 1.0])
    )
    result[:3, 3] = a1 - (u + v) * 0.5
    return result


def rigid(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4 by 4 base-to-board transform")
    rotation = matrix[:3, :3]
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("The mount must be a proper rotation and translation")
    return matrix


def sample_angles(sample, observation, observation_hash):
    physical = observation["pair"]["follower"]
    if (
        sample["observation_sha256"] != observation_hash
        or sample["raw"] != physical["raw"]
        or sample["follower_calibration_sha256"]
        != observation["identity"]["follower_calibration_sha256"]
        or sample["joint_names"] != list(ROBOT_JOINTS)
    ):
        raise ValueError("Joint solution and gateway observation do not match")
    angles = np.asarray(sample["model_angles_rad"], dtype=float)
    if angles.shape != (6,) or not np.isfinite(angles).all():
        raise ValueError("Expected six finite MuJoCo joint angles")
    return angles


def verify_mapping(recipe, pose, gripper_range, angles):
    signs = np.asarray(recipe.get("signs", [1] * 5))
    offsets = np.asarray(recipe.get("offsets_deg", [0] * 5), dtype=float)
    if (
        signs.shape != (5,)
        or not np.isin(signs, [-1, 1]).all()
        or offsets.shape != (5,)
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("Expected five axis signs and five finite zero offsets")
    expected = physical_values_to_sim(pose, gripper_range)
    expected[:5] = expected[:5] * signs + np.deg2rad(offsets)
    if not np.allclose(angles, expected, rtol=0, atol=1e-8):
        raise ValueError("Model angles disagree with the observed pose and axis mapping")


def registered_workcell_spec(recipe_path: Path):
    """Prepare the verified arm pose and board frame for offline task scenes."""
    recipe = read(recipe_path)
    paths = {k: recipe_path.parent / v["path"] for k, v in recipe["inputs"].items()}
    for name, path in paths.items():
        if digest(path) != recipe["inputs"][name]["sha256"]:
            raise ValueError(f"{name} does not match the replay input digest")
    observation = read(paths["observation"])
    angles = sample_angles(recipe["sample"], observation, digest(paths["observation"]))
    mount = rigid(read(paths["base_fit"])["candidate"]["board_T_left_base_m"])
    config = load_capture_config()
    pitch = float(recipe["pitch_m"])
    surface = float(recipe["table_to_playing_surface_m"])
    if not (np.isfinite([pitch, surface]).all() and pitch > 0 and surface > 0.001):
        raise ValueError("Invalid board dimensions")
    board = config["simulation_estimates"]["board"]
    board["side_m"] = 8 * pitch
    # scene.py places the upper face of the playing squares 1 mm above the board slab.
    board["thickness_m"] = surface - 0.001
    with TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "capture.json"
        cfg.write_text(json.dumps(config))
        world_board = board_to_world(cfg)
        desired = world_board @ mount
        geom = scene_geometry(config)
        base = next(
            r for r in config["simulation_estimates"]["robots"] if r["name"] == "left"
        )
        table_rot = Rotation.from_euler("z", geom.table_yaw_degrees, degrees=True)
        local = table_rot.inv().apply(desired[:3, 3] - np.asarray(geom.table_center))
        yaw = np.degrees(np.arctan2(desired[1, 0], desired[0, 0]))
        base["mount_in_table_frame_xyz_m"] = [
            float(local[0]),
            float(local[1]),
            float(desired[2, 3]),
        ]
        base["yaw_relative_to_table_degrees"] = float(yaw - geom.table_yaw_degrees)
        base["confidence"] = "offline_fixed_base_camera_fit"
        cfg.write_text(json.dumps(config))
        spec = build_current_workcell_spec(config_path=cfg)
        local_rotation = Rotation.from_euler(
            "z", yaw, degrees=True
        ).inv() * Rotation.from_matrix(desired[:3, :3])
        spec.body("left_base").quat = local_rotation.as_quat(scalar_first=True)
        model = spec.compile()
        verify_mapping(
            recipe,
            observation["pair"]["follower"]["pose"],
            model.jnt_range[model.joint("left_gripper").id],
            angles,
        )
        data = mujoco.MjData(model)
        initialize_robot_poses(model, data, config_path=cfg)
        for name, angle in zip(ROBOT_JOINTS, angles, strict=True):
            data.qpos[model.joint("left_" + name).qposadr[0]] = angle
            data.ctrl[model.actuator("left_" + name).id] = angle
        spec.add_key(name="observed_rest", qpos=data.qpos.copy(), ctrl=data.ctrl.copy())
    return spec, world_board, mount, angles


def replay(recipe_path: Path, output: Path):
    spec, world_board, mount, angles = registered_workcell_spec(recipe_path)
    desired = world_board @ mount
    model = spec.compile()

    def check_pose(model):
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("observed_rest").id)
        mujoco.mj_forward(model, data)
        actual = np.eye(4)
        actual[:3, :3] = data.body("left_base").xmat.reshape(3, 3)
        actual[:3, 3] = data.body("left_base").xpos
        if not np.allclose(actual, desired, rtol=0, atol=1e-7):
            raise ValueError("Compiled base differs from supplied registration")
        joints = [model.joint("left_" + k).id for k in ROBOT_JOINTS]
        np.testing.assert_allclose(
            data.qpos[model.jnt_qposadr[joints]], angles, rtol=0, atol=1e-10
        )
        xyz = {
            name: data.xanchor[j].copy()
            for name, j in zip(ROBOT_JOINTS, joints, strict=True)
        }
        for finger in ("fixed", "moving"):
            xyz[finger + "_tip"] = np.mean(
                [data.geom(f"left_{finger}_jaw_sph_tip{k}").xpos for k in (1, 2, 3)],
                axis=0,
            )
        return {
            k: (world_board[:3, :3].T @ (v - world_board[:3, 3])).tolist()
            for k, v in xyz.items()
        }

    check_pose(model)
    output.mkdir(parents=True, exist_ok=False)
    binary = output / "observed-rest.mjb"
    mujoco.mj_saveModel(model, str(binary))
    xyz = check_pose(mujoco.MjModel.from_binary_path(str(binary)))
    report = {
        "proof_class": "offline_fitted_kinematic_replay",
        "powered_tracking_verified": False,
        "control_eligible": False,
        "recipe_sha256": digest(recipe_path),
        "scene_sha256": digest(binary),
        "model_angles_rad": angles.tolist(),
        "board_T_left_base_m": mount.tolist(),
        "board_points_m": xyz,
        "keyframe": "observed_rest",
        "notes": "Pose and mount replay only. Other workcell props, loads and contact dynamics use the source scene.",
    }
    (output / "replay.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.recipe, args.output)
