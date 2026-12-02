"""Read historical simulated SO-101 trajectories and evaluate open-loop reference plans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pyarrow.parquet as pq

from .groot_chess import (
    groot_task_contract_sha256,
    load_groot_task_contract,
    replay_groot_sampled_actions,
)
from .groot_multisource_dataset import (
    _episode_path,
    _verify_source_dataset,
    load_groot_multisource_contract,
)
from .scene import board_square_center, registered_board_center


@dataclass(frozen=True)
class SimTrajectory:
    seed: int
    case_id: str
    piece: str
    goal_world_m: tuple[float, float, float]
    time_s: np.ndarray
    joint_position_rad: np.ndarray
    joint_target_rad: np.ndarray
    parquet_sha256: str


def load_training_trajectories(root: Path) -> list[SimTrajectory]:
    """Load the pinned nominal simulation cohort, with one boundary per episode."""
    task = load_groot_task_contract()
    cohort = next(
        c
        for c in load_groot_multisource_contract()["cohorts"]
        if c["cohort_id"] == "historical_nominal_rook_king_v1"
    )
    receipt, info, episodes, tasks = _verify_source_dataset(root, cohort)
    if receipt["task_contract_sha256"] != groot_task_contract_sha256():
        raise ValueError("source trajectories belong to a different task")
    features = info["features"]
    if (
        features["observation.state"]["names"] != task["observation"]["state_features"]
        or features["action"]["names"] != task["action"]["features"]
    ):
        raise ValueError("trajectory joint names, order or units differ from the task")
    cases = {case["case_id"]: case for case in task["training_cases"]}
    instructions = {row["task"]: row["task_index"] for row in tasks}
    center = registered_board_center(task["scene"]["scene_id"])
    result = []
    for index, (spec, evidence, ledger) in enumerate(
        zip(
            task["training_episodes"],
            receipt["episode_evidence"],
            episodes,
            strict=True,
        )
    ):
        case = cases[spec["case_id"]]
        if (
            evidence["episode_index"] != index
            or ledger["episode_index"] != index
            or evidence["seed"] != spec["seed"]
            or evidence["case_id"] != spec["case_id"]
            or evidence["piece_offset_xy_m"] != spec["piece_planar_offset_m"]
            or ledger["tasks"] != [case["instruction"]]
        ):
            raise ValueError(f"training episode identity mismatch at index {index}")
        path = _episode_path(root, "data", index)
        table = pq.read_table(
            path,
            columns=[
                "timestamp",
                "frame_index",
                "episode_index",
                "task_index",
                "observation.state",
                "action",
            ],
        )
        frames = np.arange(ledger["length"])
        time_s = table["timestamp"].to_numpy()
        if (
            not np.array_equal(table["frame_index"].to_numpy(), frames)
            or not np.array_equal(time_s, frames.astype(np.float32) / info["fps"])
            or not np.all(table["episode_index"].to_numpy() == index)
            or not np.all(
                table["task_index"].to_numpy() == instructions[case["instruction"]]
            )
        ):
            raise ValueError(
                f"training episode cadence or labels mismatch at index {index}"
            )
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if (
            states.shape != (len(frames), task["observation"]["state_dimension"])
            or actions.shape != (len(frames), task["action"]["dimension"])
            or not np.isfinite(states).all()
            or not np.isfinite(actions).all()
        ):
            raise ValueError(f"invalid joint trajectory at index {index}")
        goal = board_square_center(
            case["target_square"], board_center_in_table_frame_xy_m=center
        )
        result.append(
            SimTrajectory(
                seed=spec["seed"],
                case_id=case["case_id"],
                piece=case["piece"],
                goal_world_m=goal,
                time_s=time_s,
                joint_position_rad=states,
                joint_target_rad=actions,
                parquet_sha256=receipt["files"][path.relative_to(root).as_posix()],
            )
        )
    return result


def waypoint_reference_report(training_root: Path) -> dict[str, Any]:
    """Replay a training demonstration on each held-out reset. Only its task goal is supplied."""
    training = load_training_trajectories(training_root)
    task = load_groot_task_contract()
    cases = {c["case_id"]: c for c in task["held_out_cases"]}
    center = registered_board_center(task["scene"]["scene_id"])
    adapters = ("sample_hold", "linear_same_phase")
    results = []
    for index, spec in enumerate(task["held_out_episodes"]):
        case = cases[spec["case_id"]]
        goal = board_square_center(
            case["target_square"], board_center_in_table_frame_xy_m=center
        )
        source = min(
            (example for example in training if example.piece == case["piece"]),
            key=lambda example: (
                np.linalg.norm(np.subtract(example.goal_world_m, goal)),
                example.seed,
            ),
        )
        verdicts = {
            adapter: replay_groot_sampled_actions(
                task,
                split="held_out",
                episode_index=index,
                actions=source.joint_target_rad,
                adapter=adapter,
            )
            for adapter in adapters
        }
        results.append(
            {
                "seed": spec["seed"],
                "case": case["case_id"],
                "goal_world_m": goal,
                "source_seed": source.seed,
                "source_case": source.case_id,
                "source_goal_world_m": source.goal_world_m,
                "source_parquet_sha256": source.parquet_sha256,
                "verdicts": verdicts,
            }
        )
    return {
        "proof_class": "historical_simulation_open_loop_waypoint_replay",
        "task_contract_sha256": groot_task_contract_sha256(),
        "scene": task["scene"]["scene_id"],
        "mujoco_version": mujoco.__version__,
        "training_episode_count": len(training),
        "training_rows": sum(len(t.time_s) for t in training),
        "sample_fps": task["episode"]["sample_fps"],
        "held_out_demonstration_rows_read": 0,
        "pass_counts": {
            a: sum(r["verdicts"][a]["success"] for r in results) for a in adapters
        },
        "results": results,
    }
