"""Regression checks for the offline waypoint reference and its input boundary."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from sim2claw.cli import main
from sim2claw.groot_chess import load_groot_task_contract, replay_groot_sampled_actions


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
