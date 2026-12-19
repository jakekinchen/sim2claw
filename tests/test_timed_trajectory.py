"""Guard and measured-state checks using only a simulated SO-101."""

import itertools

import pytest
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.trajectory import Rejected, follow


@pytest.fixture
def rig():
    bus = MockArmBus()
    arm = SO101Arm(bus=bus)
    state = arm.connect()
    arm.wake(joints=["wrist_roll"], torque_ramp_s=0)
    start = state.positions["wrist_roll"]
    body = {
        "mode": "sim",
        "port": state.port,
        "joints": ["wrist_roll"],
        "tolerance_deg": 1,
        "grace_s": 0.2,
        "points": [
            {"time": 0.15, "degrees": [start + 2]},
            {"time": 0.3, "degrees": [start]},
        ],
    }
    return arm, bus, body


@pytest.mark.parametrize(
    "fault",
    [
        "device",
        "mode",
        "duration",
        "range",
        "nan",
        "speed",
        "duplicate",
        "gripper",
        "silenced",
        "estop",
    ],
)
def test_preflight(rig, fault):
    arm, bus, body = rig
    if fault == "device":
        body["port"] = "other"
    if fault == "mode":
        body["mode"] = "live"
    if fault == "duration":
        body["points"][1]["time"] = 0.1
    if fault == "range":
        body["points"][1]["degrees"] = [400]
    if fault == "nan":
        body["points"][1]["degrees"] = [float("nan")]
    if fault == "speed":
        body["points"][1]["degrees"] = [0]
    if fault == "duplicate":
        body["joints"] *= 2
    if fault == "gripper":
        body["joints"] = ["gripper"]
    if fault == "silenced":
        arm.sleep(soft_ramp_s=0)
    if fault == "estop":
        arm.estop()
    trace = []
    bus.write_goal_raw = trace.append
    with pytest.raises(Rejected):
        follow(arm, body, trace.append, lambda: False)
    assert trace == []


def test_feedback_tracks_real_lag(rig):
    arm, bus, body = rig
    bus.tracking_lag_raw["wrist_roll"] = 4
    trace = []
    follow(arm, body, trace.append, lambda: False)
    assert len(trace) >= 5
    assert trace[-1]["actual"][0] == arm.encoder_sample()["positions"]["wrist_roll"]
    assert abs(trace[-1]["actual"][0] - trace[-1]["desired"][0]) > 0.3
    assert all(a["timestamp"] < b["timestamp"] for a, b in itertools.pairwise(trace))
    assert not arm.is_busy()


def test_fixed_hold_does_not_reset_to_encoder(rig):
    arm, bus, body = rig
    body["points"].insert(1, {"time": 0.28, "degrees": body["points"][0]["degrees"]})
    body["points"][-1]["time"] = 0.45
    bus.tracking_lag_raw["wrist_roll"] = 5
    trace = []
    receipt = follow(arm, body, trace.append, lambda: False)
    held = [r for r in trace if 0.155 < r["elapsed"] < 0.28]
    assert len(held) > 2
    assert all(r["desired"] == body["points"][0]["degrees"] for r in held)
    assert all(abs(r["desired"][0] - r["actual"][0]) > 0.3 for r in held)
    assert len(receipt["reads"]) == len(trace)
    assert all(w["t"] <= receipt["reads"][-1]["t"] for w in receipt["writes"])
    assert all(list(w["raw"]) == body["joints"] for w in receipt["writes"])
    assert all(
        a["t"] < b["t"] for a, b in zip(receipt["writes"], receipt["writes"][1:])
    )


def test_feedforward_and_trim_receipt(rig, tmp_path, monkeypatch):
    import json

    from sim2claw import actuator_feedforward as ff

    model = tmp_path / "actuator.json"
    model.write_text(
        json.dumps(
            {
                "per_joint": {
                    j: {
                        "delay_s": 0.038,
                        "tau_s": 0.048,
                        "deadband": 0.0086,
                        "bias": 0.0,
                    }
                    for j in ff.SYSID_JOINT_ORDER
                }
            }
        )
    )
    monkeypatch.setattr(ff, "DEFAULT_SYSID_V2_MODEL", model)
    arm, bus, body = rig
    body.update(compensation="wrist_feedforward", precision_finish=True, grace_s=0.6)
    bus.tracking_lag_raw["wrist_roll"] = 3
    receipt = follow(arm, body, lambda r: None, lambda: False)
    assert receipt["feedforward_sha256"]
    assert receipt["precision_finish"]
    assert any(w["t"] > 0.4 for w in receipt["writes"])
    assert all(list(w["raw"]) == body["joints"] for w in receipt["writes"])
    assert any(
        abs(w["desired"]["wrist_roll"] - w["command"]["wrist_roll"]) > 0.15
        for w in receipt["writes"]
    )


@pytest.mark.parametrize(
    "policy",
    [
        {"compensation": "invalid"},
        {"precision_finish": True},
        {"compensation": "wrist_feedforward", "joints": ["shoulder_pan"]},
    ],
)
def test_bad_motion_policy_fails_before_writes(rig, policy):
    arm, bus, body = rig
    trace = []
    bus.write_goal_raw = trace.append
    with pytest.raises(Rejected):
        follow(arm, body | policy, trace.append, lambda: False)
    assert not trace


def test_encoder_timing_read_only(rig):
    from sim2claw.control.trajectory import probe_encoder_clock

    arm, bus, _ = rig
    with pytest.raises(Rejected):
        probe_encoder_clock(arm, 3)
    arm.sleep(soft_ramp_s=0)
    history = list(bus.torque_enable_history)
    bus.write_goal_raw = lambda _: pytest.fail("unexpected command")
    probe = probe_encoder_clock(arm, 3)
    assert len(probe["samples"]) == 3
    assert all(r["read"] >= r["dispatch"] for r in probe["samples"])
    assert bus.torque_enable_history == history


@pytest.mark.parametrize("subset", [False, True])
def test_arm_compensation_scope(rig, tmp_path, monkeypatch, subset):
    import json
    from sim2claw import actuator_feedforward as ff
    from sim2claw.control.poses import JOINTS, READY_POSE

    model = tmp_path / "model.json"
    model.write_text(
        json.dumps(
            {
                "per_joint": {
                    j: dict(delay_s=0.04, tau_s=0.06, deadband=0.008, bias=0)
                    for j in ff.SYSID_JOINT_ORDER
                }
            }
        )
    )
    monkeypatch.setattr(ff, "DEFAULT_SYSID_V2_MODEL", model)
    arm, bus, body = rig
    arm.wake(torque_ramp_s=0)
    names = list(reversed(JOINTS[:-1]))[:: 2 if subset else 1]
    arm.move_to(READY_POSE, duration_s=0.1)
    start = arm.read_state().positions
    body.update(
        joints=names,
        compensation="arm_feedforward",
        points=[
            dict(time=t, degrees=[start[j] + d for j in names])
            for t, d in [(0.2, 3), (0.4, 0), (0.6, 0)]
        ],
    )
    trace = follow(arm, body, lambda row: None, lambda: False)
    assert trace["dispatch_s"]
    assert all(set(w["raw"]) == set(names) for w in trace["writes"])
    for j in names:
        peak = max(abs(w["command"][j] - w["desired"][j]) for w in trace["writes"])
        assert 0.2 < peak < 1.12
