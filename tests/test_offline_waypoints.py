"""Regression checks for the offline waypoint reference and its input boundary."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from sim2claw.cli import main
from sim2claw.groot_chess import (
    collect_groot_expert_episode,
    load_groot_task_contract,
    replay_groot_sampled_actions,
)
from sim2claw.offline_waypoints import (
    SimTrajectory,
    UnreachablePlacement,
    translate_placement_waypoints,
)
from sim2claw.scene import board_square_center, registered_board_center


def test_foreign_receipt_fails_before_opening_any_episode(tmp_path, capsys):
    (tmp_path / "dataset_receipt.json").write_text('{"split":"held_out"}')
    with patch("pyarrow.parquet.read_table") as reader:
        result = main(
            ["offline-waypoint-reference", "--training-dataset", str(tmp_path)]
        )
    assert result == 1
    assert "source receipt drifted" in json.loads(capsys.readouterr().out)["error"]
    reader.assert_not_called()


def test_default_replay_is_sample_hold_and_rejects_unknown_adapters():
    task = load_groot_task_contract()
    args = {"split": "training", "episode_index": 0, "actions": np.zeros((2, 6))}
    assert replay_groot_sampled_actions(task, **args) == replay_groot_sampled_actions(
        task, **args, adapter="sample_hold"
    )
    with pytest.raises(ValueError, match="unsupported action execution adapter"):
        replay_groot_sampled_actions(task, **args, adapter="unknown")


def test_translation_preserves_nominal_pickup_and_jaw_schedule():
    task = load_groot_task_contract()
    source = collect_groot_expert_episode(
        task, split="training", episode_index=8, render_frames=False
    )
    center = registered_board_center(task["scene"]["scene_id"])
    goal = board_square_center("d6", board_center_in_table_frame_xy_m=center)
    donor = SimTrajectory(
        source.seed,
        source.case_id,
        source.piece,
        goal,
        np.arange(len(source.states)) / 20,
        source.states,
        source.actions,
        "",
    )
    original = source.actions.copy()
    np.testing.assert_array_equal(
        translate_placement_waypoints(task, donor, goal), original
    )
    other = board_square_center("c6", board_center_in_table_frame_xy_m=center)
    translated = translate_placement_waypoints(task, donor, other)
    transit = source.phases.index("transit")
    np.testing.assert_array_equal(translated[:transit], original[:transit])
    np.testing.assert_array_equal(translated[:, -1], original[:, -1])
    assert not np.array_equal(translated[transit:, :-1], original[transit:, :-1])
    np.testing.assert_array_equal(source.actions, original)
    with pytest.raises(UnreachablePlacement):
        translate_placement_waypoints(task, donor, (10, 10, 10))
