"""Read historical simulated SO-101 trajectories and evaluate open-loop reference plans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pyarrow.parquet as pq

from .chess_task import ChessRookLiftEnv, _goal_vector
from .grasp import _pinch_point, _solve_reach
from .groot_chess import (
    _episode_shim,
    groot_task_contract_sha256,
    load_groot_task_contract,
    replay_groot_sampled_actions,
)
from .groot_execution import sample_phase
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


class UnreachablePlacement(ValueError):
    """A translated phase endpoint exceeds the expert's reach residual limit."""


def translate_placement_waypoints(
    task: dict[str, Any], donor: SimTrajectory, goal_world_m: tuple[float, float, float]
) -> np.ndarray:
    """Translate the donor's post-lift pinch targets in the historical world frame."""
    delta = np.asarray(goal_world_m) - np.asarray(donor.goal_world_m)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("placement goal must contain three finite world coordinates")
    source = donor.joint_target_rad
    actions = source.copy()
    if not np.any(delta):
        return actions
    # Only the donor's static arm model is needed for forward and inverse kinematics.
    case = next(c for c in task["training_cases"] if c["case_id"] == donor.case_id)
    arm = ChessRookLiftEnv(
        _episode_shim(task, case), seed=donor.seed, piece_offset_xy_m=(0.0, 0.0)
    )
    scratch = mujoco.MjData(arm.model)
    scratch.qpos[:] = arm.data.qpos
    phases = np.array([sample_phase(task, i) for i in range(len(source))])
    previous_shift = np.zeros(source.shape[1] - 1)
    for phase in ("transit", "lower", "release", "retreat", "settle"):
        indices = np.flatnonzero(phases == phase)
        start, end = int(indices[0]), int(indices[-1])
        before, endpoint = source[start - 1], source[end]
        scratch.qpos[arm.qpos_addresses] = endpoint
        mujoco.mj_forward(arm.model, scratch)
        pinch = _pinch_point(arm.model, scratch, arm.arm, arm.pinch_local)
        pose, residual = _solve_reach(
            arm.model, scratch, arm.arm, pinch + delta, arm.pinch_local
        )
        if residual > 0.003:
            raise UnreachablePlacement(
                f"{phase} translation exceeds the 3 mm reach tolerance: {residual:.6f} m"
            )
        end_shift = _goal_vector(pose, float(endpoint[-1]))[:-1] - endpoint[:-1]
        # The recorded expert ramps between joint targets then dwells. Use its
        # recorded progress to interpolate the correction on exactly those rows.
        motion = endpoint.astype(np.float64) - before
        distance_squared = float(motion @ motion)
        if distance_squared > 0:
            progress = np.clip(
                (source[indices] - before) @ motion / distance_squared, 0, 1
            )
            shifts = previous_shift + progress[:, None] * (end_shift - previous_shift)
        else:
            shifts = end_shift
        actions[indices, :-1] += shifts
        previous_shift = end_shift
    return actions


def waypoint_reference_report(
    training_root: Path, *, translate_goal: bool = False
) -> dict[str, Any]:
    """Replay a training demonstration on each held-out reset. Only its task goal is supplied."""
    training = load_training_trajectories(training_root)
    task = load_groot_task_contract()
    cases = {c["case_id"]: c for c in task["held_out_cases"]}
    center = registered_board_center(task["scene"]["scene_id"])
    adapters = (
        ("linear_same_phase",)
        if translate_goal
        else ("sample_hold", "linear_same_phase")
    )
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
        try:
            actions = (
                translate_placement_waypoints(task, source, goal)
                if translate_goal
                else source.joint_target_rad
            )
        except UnreachablePlacement as exc:
            verdicts = {
                "linear_same_phase": {
                    "success": False,
                    "rollout_executed": False,
                    "reason": str(exc),
                }
            }
        else:
            verdicts = {
                adapter: replay_groot_sampled_actions(
                    task,
                    split="held_out",
                    episode_index=index,
                    actions=actions,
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
    report = {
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
    if translate_goal:
        report["plan"] = "post_lift_world_goal_translation"
    return report
