"""Synthetic fixtures for the decision boundaries. No device or model runtime."""

import copy
import json
from pathlib import Path

import pytest

from sim2claw.motion_qualification import simulated
from tools.score_pendant_qualification import stop_test

SPEC = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "configs/evaluations/pendant_unloaded_xy_v1.json"
    ).read_text()
)


def test_score_against_original_through_dwell():
    case = {
        "reason": "deadman_released",
        "error": None,
        "status": "stopped",
        "release_verified": True,
        "active": True,
        "feedforward": True,
        "samples": 41,
        "accepted": 20,
        "mode": "renew",
        "trace": [{"intent_stale": False} for _ in range(41)],
        "predicted_m": [[0.008, 0, 0] for _ in range(41)],
        "original_m": [0.008, 0, 0],
        "intents": [
            {"request_m": [0.008, 0, 0], "admitted_mm": [8, 0, 0], "blocked": False}
            for _ in range(20)
        ],
    }
    assert simulated(case, SPEC) == "pass"
    for offset in range(1, 7):
        drift = copy.deepcopy(case)
        drift["predicted_m"][-offset][1] = 0.0031
        assert simulated(drift, SPEC) == "settling"
    case["intents"][0]["admitted_mm"] = [4, 0, 0]
    assert simulated(case, SPEC) == "projection"
    case["trace"][2]["intent_stale"] = True
    assert simulated(case, SPEC) == "stale"


@pytest.mark.parametrize("fault", ["renew", "late", "release"])
def test_disconnect_verifies_brake_and_terminal_state(fault):
    row = {
        "mode": "disconnect",
        "release_verified": True,
        "accepted": 1,
        "intents": [{"t": 0.05}],
        "terminal_s": 0.46,
        "reason": "deadman_heartbeat_timeout",
        "trace": [
            {"t": 0.1, "command": [1]},
            {"t": 0.25, "intent_stale": True, "decision_goal_degrees": [1]},
        ],
        "predicted_m": [[0, 0, 0], [0.001, 0, 0]],
    }
    assert stop_test(row)["passed"]
    if fault == "renew":
        row["trace"][1]["decision_goal_degrees"] = [2]
    elif fault == "late":
        row["terminal_s"] = 0.7
    else:
        row["release_verified"] = False
    assert not stop_test(row)["passed"]


@pytest.mark.parametrize("filename", ["design.json", "traces.jsonl"])
def test_changed_prediction_invalidates_review(tmp_path, filename):
    from tools.score_pendant_qualification import check_inputs, digest

    files = ["design.json", "traces.jsonl"]
    for name in files:
        (tmp_path / name).write_text("{}")
    (tmp_path / "binding.json").write_text(
        json.dumps({name: digest(tmp_path / name) for name in files})
    )
    (tmp_path / filename).write_text("modified")
    with pytest.raises(ValueError, match="Changed predictions or design"):
        check_inputs(tmp_path, {})


def test_speed_selection_is_a_separate_design():
    from sim2claw.motion_qualification import matrix, profile

    primary, candidate = profile(75), profile(50)
    assert primary == SPEC
    for key in ["seed", "speed_percent", "class"]:
        assert primary[key] != candidate[key]
    assert all(
        primary[k] == candidate[k]
        for k in primary
        if k not in {"speed_percent", "class", "seed"}
    )
    assert matrix(primary)[:7] == matrix(candidate)
    with pytest.raises(ValueError, match="Unsupported"):
        profile(100)
