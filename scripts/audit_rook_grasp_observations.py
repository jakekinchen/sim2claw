"""Validate the frozen development dataset and replay its full-rate command prefixes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from sim2claw.groot_chess import _evaluate_groot_sampled_controls
from sim2claw.rook_observations import (
    PROTOCOL,
    development_contract,
    digest,
    write_json,
)
from sim2claw.scene import board_square_center, registered_board_center


def check(condition, message):
    if not condition:
        raise ValueError(message)


def initial_depth_measurement(depth, cam, square):
    # Use only metric depth, the registered starting square and camera calibration.
    # Median visible surface XY is a crude proxy for the object axis.
    v, u = np.indices(depth.shape)
    rays = np.stack(
        ((u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], np.ones_like(u)),
        axis=-1,
    )
    rotation = np.asarray(cam["world_from_optical_rotation"])
    xyz = (rays * depth[:, :, None]) @ rotation.T + cam["optical_origin_world_m"]
    keep = (
        (np.linalg.norm(xyz[:, :, :2] - square[:2], axis=-1) < 0.022225)
        & (xyz[:, :, 2] > square[2] + 0.003)
        & (xyz[:, :, 2] < square[2] + 0.085)
    )
    return np.median(xyz[keep, :2], axis=0) if keep.any() else None


def camera_ray_errors(env, cam, depth, mask):
    # Independent geometric check at visible rook pixels. Compare optical Z
    # only when the exact camera ray first intersects the rook in MuJoCo.
    rotation = np.asarray(cam["world_from_optical_rotation"])
    origin = np.asarray(cam["optical_origin_world_m"])
    groups = mujoco.MjvOption().geomgroup
    errors = []
    for v, u in zip(*np.where(mask == 1), strict=True):
        ray = rotation @ [(u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], 1.0]
        length = np.linalg.norm(ray)
        geom = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(
            env.model, env.data, origin, ray / length, groups, True, -1, geom
        )
        if distance >= 0 and env.model.geom_bodyid[geom[0]] == env.piece_body:
            errors.append(abs(depth[v, u] - distance / length) * 1000)
    return errors


def audit_episode(task, index, directory, row):
    info = json.loads((directory / "episode.json").read_text())
    for key, value in row.items():
        check(info[key] == value, f"reset mismatch {directory} {key}")
    for name, sha in info["file_sha256"].items():
        check(digest(directory / name) == sha, f"file hash mismatch {directory} {name}")
    arrays = {}
    for name in ("observations", "camera", "labels", "mask_labels", "commands"):
        with np.load(directory / (name + ".npz"), allow_pickle=False) as f:
            arrays[name] = dict(f)
    obs, labels, camera, mask = (
        arrays[k] for k in ("observations", "labels", "camera", "mask_labels")
    )
    cmds = arrays["commands"]["joint_target_rad"]
    complete = info["verdict"] is not None
    expected = (
        ("placed" if info["verdict"]["success"] else "failed_gates")
        if complete
        else "ik_aborted"
    )
    check(
        info["status"] == expected and (info["error"] is None) == complete,
        "verdict/status mismatch",
    )
    steps = obs["step"]
    stride = task["episode"]["sample_every_physics_steps"]
    dt = task["episode"]["physics_timestep_seconds"]
    check(
        cmds.shape == (info["physics_actions"], 6) and np.isfinite(cmds).all(),
        "invalid commands",
    )
    check(
        np.array_equal(steps, np.arange(0, len(cmds) + int(complete), stride)),
        "state cadence mismatch",
    )
    check(
        np.array_equal(labels["step"], steps)
        and np.array_equal(camera["step"], mask["step"]),
        "alignment",
    )
    check(
        np.allclose(np.diff(obs["sim_time_s"]), stride * dt, atol=1e-12, rtol=0),
        "clock drift",
    )
    check(
        np.array_equal(steps, np.unique(steps))
        and np.isin(camera["step"], steps).all(),
        "frame clock",
    )
    sample = np.searchsorted(steps, camera["step"])
    phases = labels["phase"]
    frame_phases = phases[sample]
    check(set(frame_phases) == set(phases), "missing phase imagery")
    check(
        np.allclose(
            labels["piece_world_m"],
            labels["pinch_world_m"]
            + np.einsum(
                "nij,nj->ni",
                labels["world_from_jaw_rotation"],
                labels["piece_in_jaw_m"],
            ),
            atol=1e-12,
            rtol=0,
        ),
        "jaw transform round trip",
    )
    check(
        np.isfinite(camera["depth_m"]).all() and np.all(camera["depth_m"] > 0),
        "invalid depth",
    )
    check(
        np.array_equal(camera["rgb"].shape, (*camera["depth_m"].shape, 3)),
        "image dimensions",
    )
    cam = info["calibration"]
    mask_px = (mask["instance"] == 1).sum(axis=(1, 2))
    simultaneous = (
        (mask_px > 0)
        & ((mask["instance"] == 2).any(axis=(1, 2)))
        & ((mask["instance"] == 3).any(axis=(1, 2)))
    )
    ray_errors = []

    def controls(env):
        ray_errors.extend(
            camera_ray_errors(env, cam, camera["depth_m"][0], mask["instance"][0])
        )
        for step, command in enumerate(cmds):
            if step % stride == 0:
                check(
                    np.array_equal(
                        env.data.qpos[env.qpos_addresses],
                        obs["joint_position_rad"][step // stride],
                    ),
                    "replay qpos differs",
                )
            yield command
        if complete:
            check(
                np.array_equal(
                    env.data.qpos[env.qpos_addresses], obs["joint_position_rad"][-1]
                ),
                "terminal replay",
            )

    verdict = _evaluate_groot_sampled_controls(
        task, split="training", episode_index=index, controls=controls
    )
    if complete:
        check(verdict == info["verdict"], "replayed verdict differs")
    check(bool(ray_errors), "no initial rook ray matched")
    square = np.asarray(
        board_square_center(
            "a8",
            board_center_in_table_frame_xy_m=registered_board_center(
                task["scene"]["scene_id"]
            ),
        )
    )
    estimate = initial_depth_measurement(camera["depth_m"][0], cam, square)
    position = labels["piece_world_m"]
    cam_xyz = np.asarray(cam["world_from_optical_rotation"]).T @ (
        position[0] - cam["optical_origin_world_m"]
    )
    projected = np.asarray([cam["fx"], cam["fy"]]) * cam_xyz[:2] / cam_xyz[2] + [
        cam["cx"],
        cam["cy"],
    ]
    phase_entry = {}
    for phase in dict.fromkeys(phases):
        j = int(np.where(phases == phase)[0][0])
        phase_entry[str(phase)] = {
            "step": int(steps[j]),
            "piece_in_jaw_mm": (labels["piece_in_jaw_m"][j] * 1000).tolist(),
            "rise_mm": float(1000 * (position[j, 2] - position[0, 2])),
            "upright": float(labels["upright_cosine"][j]),
            "fixed_contact": bool(labels["fixed_contact"][j]),
            "moving_contact": bool(labels["moving_contact"][j]),
            "goal_error_xy_mm": float(
                1000 * np.linalg.norm(position[j, :2] - info["goal_world_m"][:2])
            ),
        }
    tipping_phase = None
    upright = (
        labels["upright_cosine"] >= task["evaluator"]["minimum_final_upright_cosine"]
    )
    if complete and not upright[-1]:
        good = np.flatnonzero(upright)
        tipping_phase = str(phases[good[-1] + 1 if len(good) else 0])
    return {
        "seed": row["seed"],
        "goal": row["target_square"],
        "status": info["status"],
        "physics_actions": len(cmds),
        "samples": len(steps),
        "frames": len(mask_px),
        "terminal_tilt_began_in": tipping_phase,
        "initial_projected_piece_uv": projected.tolist(),
        "initial_visible_rook_px": int(mask_px[0]),
        "initial_depth_only_xy_m": None if estimate is None else estimate.tolist(),
        "initial_depth_only_error_mm": None
        if estimate is None
        else float(np.linalg.norm(estimate - position[0, :2]) * 1000),
        "initial_square_center_error_mm": float(
            np.linalg.norm(position[0, :2] - square[:2]) * 1000
        ),
        "initial_ray_depth_errors_mm": [float(e) for e in ray_errors],
        "phase_entry": phase_entry,
        "visibility": {
            str(p): {
                "frames": int((frame_phases == p).sum()),
                "rook_visible": int(((frame_phases == p) & (mask_px > 0)).sum()),
                "rook_and_both_jaw_bodies_visible": int(
                    ((frame_phases == p) & simultaneous).sum()
                ),
            }
            for p in dict.fromkeys(phases)
        },
        "replayed_20hz_states_exact": True,
        "complete_verdict_reproduced": True if complete else None,
    }


def audit(root):
    protocol = json.loads(PROTOCOL.read_text())
    task, reserved = development_contract(protocol)
    manifest = json.loads((root / "manifest.json").read_text())
    check(
        manifest["protocol_sha256"] == digest(PROTOCOL)
        and manifest["reserved_reset_count"] == len(reserved)
        and manifest["reserved_runs"] == 0,
        "frozen protocol mismatch",
    )
    results = []
    for index, (entry, row) in enumerate(
        zip(manifest["episodes"], task["training_episodes"], strict=True)
    ):
        directory = root / entry["directory"]
        check(
            entry["seed"] == row["seed"]
            and digest(directory / "episode.json") == entry["episode_sha256"],
            "episode receipt mismatch",
        )
        item = audit_episode(task, index, directory, row)
        check(item["status"] == entry["status"], "status mismatch")
        results.append(item)
    check(
        manifest["demonstration_seeds"]
        == [r["seed"] for r in results if r["status"] == "placed"],
        "demonstration index mismatch",
    )
    check(
        manifest["diagnostic_failure_seeds"]
        == [r["seed"] for r in results if r["status"] != "placed"],
        "failure index mismatch",
    )
    return {
        "manifest_sha256": digest(root / "manifest.json"),
        "counts": dict(Counter(r["status"] for r in results)),
        "episodes": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.dataset)
    write_json(args.output, result)
    print(result["counts"])
