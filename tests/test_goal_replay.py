"""Recording to offline replay, using a simulated bus and temporary files."""

import hashlib
import json
from pathlib import Path

import pytest

from sim2claw.control import MockArmBus, SO101Arm
from sim2claw.control.goal_replay import load_goal_replay, pickup_summary


@pytest.fixture
def arm(tmp_path):
    bus = MockArmBus(tracking_lag_raw={"shoulder_pan": -14, "gripper": 9})
    robot = SO101Arm(bus=bus, calibration_path=tmp_path / "fallback", telemetry_root=tmp_path)
    robot.connect()
    robot.wake(torque_ramp_s=0)
    return robot


def record(arm, *segments):
    result = arm.move_trajectory(segments, trim_phases={"descend_to_grasp"}, trim_settle_s=0)
    assert result["ok"]
    return Path(result["telemetry_path"])


def test_suppressed_writes_and_sparse_corrections(arm):
    path = record(arm, ("descend_to_grasp", {"shoulder_pan": 0, "gripper": 20}, 0),
                  ("grasp_close", {"shoulder_pan": 0, "gripper": 6}, 0),
                  ("lift", {"shoulder_lift": -39, "gripper": 6}, 0))
    run = load_goal_replay(path)
    assert run["trim_writes"] > 0
    assert all(set(w["goal_raw"]) == {"shoulder_pan"} for w in run["writes"] if w["stage"] == "trim")
    assert all(set(w["goal_raw"]) == {"gripper"} for w in run["writes"] if w["phase"] == "grasp_close")
    summary = pickup_summary([run])
    assert summary["lift_peak_minus_close_pp"] == 0
    assert summary["reopening_commanded"] is False
    assert summary["close_requested_pct"] == 6
    assert summary["close_returned_pct"] < run["encoders"][-1]["measured_deg"]["gripper"]
    assert not summary["preclose_forecast_eligible"]
    assert pickup_summary([load_goal_replay(record(arm, ("hold", {"gripper": 6}, 0)))]) is None


def test_coalesced_ticks_are_not_writes(arm):
    run = load_goal_replay(record(arm, ("grasp_close", {"gripper": 0}, .1)))
    assert run["coalesced"] == 4
    assert len(run["writes"]) == 1
    assert run["writes"][0]["index"] == 5


@pytest.mark.parametrize("target,expected", [({"gripper": 9}, True), ({"shoulder_lift": -30}, None)])
def test_split_pickup_keeps_clocks_local_and_missing_grip_unknown(arm, target, expected):
    close = load_goal_replay(record(arm, ("grasp_approach", {"gripper": 10}, 0),
                                    ("grasp_close", {"gripper": 6}, 0)))
    lift = load_goal_replay(record(arm, ("lift", target, 0)))
    summary = pickup_summary([close, lift])
    assert summary["first_closing_phase_write"]["phase"] == "grasp_approach"
    assert summary["first_close_write"]["phase"] == "grasp_close"
    assert summary["first_close_write"]["run_id"] == close["run_id"]
    assert summary["reopening_commanded"] is expected
    if expected is None:
        assert summary["lift_peak_minus_close_pp"] is None
    with pytest.raises(ValueError, match="ambiguous"):
        pickup_summary([lift, close])
    with pytest.raises(ValueError, match="duplicate"):
        pickup_summary([close, close])
    lift["mode"] = "different"
    with pytest.raises(ValueError, match="incompatible"):
        pickup_summary([close, lift])


def test_legacy_or_unbound_telemetry_cannot_prove_commands(arm):
    path = record(arm, ("lift", {"gripper": 6}, 0))
    sample = json.loads(path.read_bytes())
    sample["target_deg"]["gripper"] = 9
    path.write_text(json.dumps(sample) + "\n")
    with pytest.raises(ValueError, match="digest"):
        load_goal_replay(path)
    sidecar = path.with_name("goal_events.jsonl")
    events = [json.loads(line) for line in sidecar.read_text().splitlines()]
    events[-1]["telemetry_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar.write_text("".join(json.dumps(r) + "\n" for r in events))
    with pytest.raises(ValueError, match="sampled target"):
        load_goal_replay(path)
    sidecar.unlink()
    with pytest.raises(ValueError, match="samples alone"):
        load_goal_replay(path)


def test_incomplete_or_inconsistent_recording_is_rejected(arm):
    path = record(arm, ("lift", {"gripper": 10}, 0))
    sidecar = path.with_name("goal_events.jsonl")
    rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
    goal, sample = rows[3:5]
    for row, field, wrong in [
        (rows[0], "run_id", "unrelated"), (rows[1], "steps", 2),
        (rows[0]["calibration"]["gripper"], "range_max", 4000),
        (goal, "t", float("nan")), (goal, "end_t", 0), (goal, "seq", 1),
        (goal, "outcome", "failed"), (sample, "telemetry_step", 4),
        (sample, "timestamp", 0), (rows[-1], "returned_writes", 0), (rows[-1], "outcome", "aborted"),
    ]:
        value = row[field]
        row[field] = wrong
        sidecar.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(ValueError):
            load_goal_replay(path)
        row[field] = value
    sidecar.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    with pytest.raises(ValueError, match="incomplete"):
        load_goal_replay(path)
