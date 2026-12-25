"""Paired nominal simulation replays to distinguish timing and destination errors."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim2claw.alignment import _camera_project
from sim2claw.chess_task import ChessRookLiftEnv
from sim2claw.groot_chess import (
    _episode_shim,
    _evaluate_groot_sampled_controls,
    load_groot_task_contract,
)
from sim2claw.groot_execution import physics_targets_from_waypoints, sample_phase
from sim2claw.offline_waypoints import (
    UnreachablePlacement,
    load_training_trajectories,
    translate_placement_waypoints,
)
from sim2claw.rook_observations import PROTOCOL, development_contract, jaw_pose_labels
from sim2claw.scene import board_square_center, registered_board_center


def paired_replay(task, index, donor, goal, adapter, actions, *, record_grasp=False):
    snapshots = {}
    donor_goal = np.asarray(donor.goal_world_m)

    def controls(env):
        for i, action in enumerate(actions):
            following = actions[i + 1] if i + 1 < len(actions) else None
            targets, info = physics_targets_from_waypoints(
                task,
                sample_step=i,
                current=action,
                next_waypoint=following,
                adapter=adapter,
            )
            yield from targets
            phase = info["sample_phase"]
            if following is None or phase != sample_phase(task, i + 1):
                position = env.piece_position()
                snapshots[phase] = {
                    "piece_world_m": position.tolist(),
                    "to_goal_xy_mm": float(
                        np.linalg.norm(position[:2] - goal[:2]) * 1000
                    ),
                    "to_donor_xy_mm": float(
                        np.linalg.norm(position[:2] - donor_goal[:2]) * 1000
                    ),
                }
                if record_grasp:
                    scratch = mujoco.MjData(env.model)
                    scratch.qpos[:] = env.data.qpos
                    mujoco.mj_fwdPosition(env.model, scratch)
                    grasp = jaw_pose_labels(env, scratch)
                    snapshots[phase].update(
                        piece_in_jaw_m=grasp["piece_in_jaw_m"].tolist(),
                        touching_jaw_bodies=int(grasp["fixed_contact"])
                        + int(grasp["moving_contact"]),
                        rise_m=float(
                            scratch.xpos[env.piece_body, 2] - env.initial_piece_height_m
                        ),
                        upright_cosine=float(grasp["upright_cosine"]),
                    )

    verdict = _evaluate_groot_sampled_controls(
        task, split="training", episode_index=index, controls=controls
    )
    return {
        "placed": verdict["success"],
        "lifted": verdict["gates"]["minimum_piece_rise"]["passed"],
        "phases": snapshots,
        **({"gates": verdict["gates"]} if record_grasp else {}),
    }


def frozen_rook_replay(task, bank):
    dev, _ = development_contract(json.loads(PROTOCOL.read_text()))
    donor = next(row for row in bank if row.seed == 1301)
    center = registered_board_center(task["scene"]["scene_id"])
    results = []
    for i, row in enumerate(dev["training_episodes"]):
        goal = board_square_center(
            row["target_square"], board_center_in_table_frame_xy_m=center
        )
        try:
            actions = translate_placement_waypoints(task, donor, goal)
        except UnreachablePlacement as exc:
            outcome = {"placed": False, "rollout_executed": False, "reason": str(exc)}
        else:
            outcome = paired_replay(
                dev, i, donor, goal, "linear_same_phase", actions, record_grasp=True
            )
            outcome["rollout_executed"] = True
        results.append({**row, **outcome})
    return {
        "reference": "post_lift_world_goal_translation",
        "source_seed": donor.seed,
        "donor_parquet_sha256": donor.parquet_sha256,
        "reserved_runs": 0,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dataset", type=Path, required=True)
    parser.add_argument("--translate-goal", action="store_true")
    parser.add_argument(
        "--rook-development",
        action="store_true",
        help="Run the frozen translated donor on the new rook development protocol",
    )
    args = parser.parse_args()
    task = load_groot_task_contract()
    bank = load_training_trajectories(args.training_dataset)
    if args.rook_development:
        print(json.dumps(frozen_rook_replay(task, bank), indent=2))
        return
    donors = [row for row in bank if row.seed in (1301, 1311, 1321)]
    results = []
    for i, episode in enumerate(bank):
        if episode.seed in (1301, 1311, 1321):
            continue
        for donor in donors:
            if donor.piece != episode.piece:
                continue
            if args.translate_goal:
                actions = translate_placement_waypoints(
                    task, donor, episode.goal_world_m
                )
                adapters = ("linear_same_phase",)
            else:
                actions = donor.joint_target_rad
                adapters = ("sample_hold", "linear_same_phase")
            for adapter in adapters:
                row = paired_replay(
                    task, i, donor, episode.goal_world_m, adapter, actions
                )
                results.append(
                    dict(
                        row,
                        seed=episode.seed,
                        case=episode.case_id,
                        donor_seed=donor.seed,
                        donor_case=donor.case_id,
                        adapter=adapter,
                    )
                )
    nominal = task["training_episodes"]
    projected_offset_px = {}
    for case in task["training_cases"]:
        env = ChessRookLiftEnv(
            _episode_shim(task, case), seed=0, piece_offset_xy_m=(0, 0)
        )
        camera = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_CAMERA, task["scene"]["camera"]
        )
        start = env.piece_position()
        points = [start] + [
            start + np.asarray([*spec["piece_planar_offset_m"], 0.0])
            for spec in nominal
            if spec["case_id"] == case["case_id"]
        ]
        pixels = _camera_project(
            env.model,
            env.data,
            camera,
            np.asarray(points),
            task["episode"]["render_width"],
            task["episode"]["render_height"],
        )
        projected_offset_px[case["case_id"]] = float(
            np.linalg.norm(pixels[1:] - pixels[0], axis=1).max()
        )
    report = {
        "unique_initial_joint_observations": len(
            np.unique([s.joint_position_rad[0] for s in bank], axis=0)
        ),
        "unique_nominal_reset_offsets": len(
            {tuple(s["piece_planar_offset_m"]) for s in nominal}
        ),
        "max_projected_reset_offset_px": projected_offset_px,
        "results": results,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
