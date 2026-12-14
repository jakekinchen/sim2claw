"""Use only the gateway's fake serial device to record test inputs."""

import json

import pytest

from sim2claw.digital_follower import FOLLOWER_ADAPTER_SERIAL
from sim2claw.scene import ROBOT_JOINTS
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE
from test_follower_rest_trace import adapter, run, sensor  # noqa: F401
from tools.rehearse_point import recorded_start


def recording():
    doc = run()
    doc.update(adapter_serial_number=FOLLOWER_ADAPTER_SERIAL, profile_sha256=RECALIBRATED_FOLLOWER_PROFILE,
               started_utc="2026-12-13T00:00:00Z", closed_utc="2026-12-13T00:00:05Z")
    return json.loads(json.dumps(doc))


def test_snapshot_format_still_supported():
    sample = dict(proof_class="physical_read_only", port="fixture", joints=list(ROBOT_JOINTS),
                  profile_sha256=RECALIBRATED_FOLLOWER_PROFILE, raw=[3051]*6, retained_goal_raw=[2979]*6,
                  torque=[0]*6, all_six_torque_off=True, register_writes_sent=0, motion_commands_sent=0)
    assert recorded_start({"samples": [[i, sample] for i in range(4)]}) == (sample, None)


@pytest.mark.parametrize("flag", [False, True])
def test_wire_recording_preserves_target_and_current_flags(sensor, flag):
    send = sensor.write

    def inject(packet):
        sensor.memory[69] = int(flag and len(sensor.frames) - 42 in (17, 33))
        return send(packet)

    sensor.write = inject
    doc = recording()
    frames = len(sensor.frames)
    row, record = recorded_start(doc)
    assert sensor.closed and len(sensor.frames) == frames
    assert row["raw"] == [3051]*6 and row["retained_goal_raw"] == [2979]*6
    assert record["sweeps"] == 121 and bool(record["issue"]) == flag
    assert record["current_events"] == ([dict(id=3, sweep=2, raw=1), dict(id=5, sweep=3, raw=1)] if flag else [])
    if flag:
        doc["rest_trace"]["current_events"].clear()
        with pytest.raises(ValueError, match="Current"):
            recorded_start(doc)


@pytest.mark.parametrize("fault", ["loss", "stale", "wrong_id", "mismatch", "drift", "goal", "partial",
                                    "short", "wrong_profile", "open", "write", "summary", "mixed"])
def test_invalid_data_never_becomes_a_rehearsal_pose(sensor, fault):
    doc = recording()
    rows = doc["rest_trace"]["samples"]
    reads = rows[60]["reads"]
    if fault == "loss":
        reads.pop()
    elif fault == "stale":
        reads[4]["start"] -= .15
    elif fault == "wrong_id":
        reads[5]["id"] = 5
    elif fault == "mismatch":
        reads[4]["data"][2] += 1
    elif fault in ("drift", "goal", "partial"):
        entry = reads[5 if fault == "drift" else 4]
        index = 2 if fault == "goal" else 0
        entry["data"][index] += 1
        wire = bytearray.fromhex(entry["rx_hex"])
        wire[5 + index] += 1
        wire[-1] = (~sum(wire[2:-1])) & 255
        entry["rx_hex"] = wire.hex()
    elif fault == "short":
        rows.pop()
    elif fault == "wrong_profile":
        doc["profile_sha256"] = "other"
    elif fault == "open":
        doc["port_closed"] = False
    elif fault == "write":
        doc["transmitted_packets"][1][4] = 3
    elif fault == "summary":
        doc = {"inventory": {}}
    elif fault == "mixed":
        doc["samples"] = []
    with pytest.raises(ValueError):
        recorded_start(doc)
