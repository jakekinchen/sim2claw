"""Effective SO-101 goals recorded from a mock bus only."""

from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from pathlib import Path

import pytest

from sim2claw.control import (
    READY_POSE,
    MockArmBus,
    SO101Arm,
    pose_raw_to_user,
    user_to_raw,
)


def mock_arm(root: Path):
    bus = MockArmBus(tracking_lag_raw={"shoulder_pan": -14, "gripper": 9})
    arm = SO101Arm(bus=bus, calibration_path=root / "fallback.json", telemetry_root=root)
    arm.connect()
    arm.wake(torque_ramp_s=0.0)
    writes = []
    original = bus.write_goal_raw

    def write(cmd):
        original(cmd)
        writes.append(dict(cmd))

    bus.write_goal_raw = write
    return arm, writes


def sample_pickup(root: Path, *, record=True):
    arm, writes = mock_arm(root)
    down = dict(READY_POSE, gripper=26.0)
    close = dict(down, gripper=6.0)
    lift = dict(close, shoulder_lift=-39.0)
    result = arm.move_trajectory(
        [("descend_to_grasp", down, 0.12), ("grasp_close", close, 0.1), ("lift", lift, 0.12)],
        trim_phases={"descend_to_grasp"},
        trim_settle_s=0,
        record=record,
    )
    return result, writes, arm


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def events(path):
    rows = lines(path.with_name("goal_events.jsonl"))
    assert rows[0]["schema"] == "sim2claw.goal_events.v1"
    assert rows[0]["run_id"] == path.parent.name
    assert rows[0]["telemetry_file"] == path.name
    assert rows[-1]["kind"] == "end"
    assert rows[-1]["telemetry_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert rows[-1]["returned_writes"] == sum(
        row["kind"] == "goal" and row["outcome"] == "returned" for row in rows
    )
    assert [r["seq"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(0 <= a["t"] <= b["t"] for a, b in pairwise(rows))
    return rows


def test_pickup_preserves_trim_and_stalled_gripper(tmp_path):
    result, written, arm = sample_pickup(tmp_path)
    assert result["ok"]
    path = Path(result["telemetry_path"])
    trace = events(path)
    assert trace[-1]["outcome"] == "completed"
    assert [row["phase"] for row in trace if row["kind"] == "segment_start"] == [
        "descend_to_grasp",
        "grasp_close",
        "lift",
    ]
    measured = [row for row in trace if row["kind"] == "encoder" and row["telemetry_step"] is not None]
    for row, sample in zip(measured, lines(path), strict=True):
        assert row["telemetry_step"] == sample["step"]
        assert row["timestamp"] == sample["encoder_timestamp"]
        assert row["raw"] == sample["raw"]
        assert row["measured_deg"] == sample["measured_deg"]
        assert row["t"] <= sample["t"] + 0.00005
    starts = [row for row in trace if row["kind"] == "segment_start"]
    assert starts[1]["requested_deg"]["gripper"] == 6.0
    assert "shoulder_pan" in starts[1]["requested_deg"]
    assert set(starts[1]["goal_raw"]) == {"gripper"}
    goals = [row for row in trace if row["kind"] == "goal" and row["outcome"] == "returned"]
    assert [row["goal_raw"] for row in goals] == written
    assert trace[-1]["returned_writes"] == len(written)
    for row in goals:
        assert row["goal_deg"] == pose_raw_to_user(row["goal_raw"], arm.calibration)
        assert row["t"] <= row["end_t"] <= trace[row["seq"]]["t"]
        assert row["timestamp"] <= row["end_timestamp"]
    trim = [row for row in goals if row["stage"] == "trim"]
    assert trim and all(set(row["goal_raw"]) == {"shoulder_pan"} for row in trim)
    first = next(row["seq"] for row in trace if row["kind"] == "trim_start")
    last = next(row["seq"] for row in trace if row["kind"] == "trim_end")
    assert first < trim[0]["seq"] <= trim[-1]["seq"] < last < starts[1]["seq"]
    closed = starts[1]["goal_raw"]["gripper"]
    assert all(row["goal_raw"]["gripper"] == closed for row in goals if row["segment"] == 3)
    assert measured[-1]["raw"]["gripper"] == closed + 9
    no_record = tmp_path / "unrecorded"
    result, other, _ = sample_pickup(no_record, record=False)
    assert result["telemetry_path"] is None and not no_record.exists()
    assert other == written


def test_duplicate_and_clamped_goals_are_distinct(tmp_path):
    arm, writes = mock_arm(tmp_path)
    arm.bus.positions_raw["gripper"] = arm.calibration["gripper"].range_min
    arm.move_to({"gripper": -10}, duration_s=0.1, record=True)
    trace = events(next(tmp_path.glob("*/telemetry.jsonl")))
    start = next(row for row in trace if row["kind"] == "segment_start")
    assert start["requested_deg"] == {"gripper": -10}
    assert start["goal_raw"] == {"gripper": arm.calibration["gripper"].range_min}
    goals = [row for row in trace if row["kind"] == "goal"]
    assert [r["outcome"] for r in goals] == ["coalesced"] * 4 + ["returned"]
    assert all(r["end_t"] is None and r["end_timestamp"] is None for r in goals[:-1])
    assert writes == [goals[-1]["goal_raw"]]


def test_split_runs_keep_approach_bias_and_trim_carry(tmp_path):
    arm, writes = mock_arm(tmp_path)
    down = arm.move_trajectory(
        [("descend_to_grasp", {"shoulder_pan": 0}, 0)],
        trim_approach={"descend_to_grasp": {"shoulder_pan": 1}},
        trim_phases={"descend_to_grasp"},
        trim_settle_s=0,
    )
    close = arm.move_trajectory([("grasp_close", {"shoulder_pan": 0, "gripper": 6}, 0)])
    first, second = [events(Path(run["telemetry_path"])) for run in (down, close)]
    assert first[0]["run_id"] != second[0]["run_id"]
    assert first[1]["requested_deg"] == {"shoulder_pan": 0}
    assert (
        first[1]["goal_raw"] == writes[0] == {"shoulder_pan": user_to_raw("shoulder_pan", 1, arm.calibration)}
    )
    assert second[1]["segment"] == 1
    assert set(second[1]["goal_raw"]) == set(writes[-1]) == {"gripper"}
    assert lines(Path(close["telemetry_path"]))[0]["step"] == 1
    assert first[-1]["returned_writes"] + second[-1]["returned_writes"] == len(writes)


def test_failed_write_is_never_counted_as_returned(tmp_path):
    arm, _ = mock_arm(tmp_path)

    def fail(cmd):
        raise OSError("mock failure")

    arm.bus.write_goal_raw = fail
    with pytest.raises(OSError, match="mock failure"):
        arm.move_trajectory([("close", {"gripper": 30}, 0)])
    trace = events(next(tmp_path.glob("*/telemetry.jsonl")))
    assert [row["outcome"] for row in trace if row["kind"] == "goal"] == ["failed"]
    assert trace[-2]["kind"] == "segment_end"
    assert trace[-2]["outcome"] == trace[-1]["outcome"] == "failed"


def test_estop_in_trim_preserves_interrupted_event(tmp_path):
    arm, writes = mock_arm(tmp_path)
    orig = arm.bus.write_goal_raw

    def stop(cmd):
        orig(cmd)
        if len(writes) == 2:
            arm.estop()

    arm.bus.write_goal_raw = stop
    result = arm.move_trajectory([("down", {"shoulder_pan": 0}, 0)], trim_phases={"down"}, trim_settle_s=0)
    assert result["aborted"] and not any(arm.bus.torque_enabled.values())
    trace = events(Path(result["telemetry_path"]))
    assert [r["kind"] for r in trace[-3:]] == ["trim_end", "segment_end", "end"]
    assert all(r["outcome"] == "aborted" for r in trace[-3:])
    assert len(writes) == 2


def test_sidecar_error_never_masks_bus_outcome(tmp_path, monkeypatch, caplog):
    arm, writes = mock_arm(tmp_path)
    original = Path.open

    def fail_sidecar(path, *args, **kwargs):
        if path.name == "goal_events.jsonl":
            raise OSError("mock disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_sidecar)
    result = arm.move_trajectory([("close", {"gripper": 30}, 0)])
    assert result["ok"] and len(writes) == 1
    assert lines(Path(result["telemetry_path"]))
    assert "Incomplete goal events" in caplog.text

    def fail_write(cmd):
        raise OSError("mock write")

    arm.bus.write_goal_raw = fail_write
    with pytest.raises(OSError, match="mock write"):
        arm.move_trajectory([("open", {"gripper": 60}, 0)])
