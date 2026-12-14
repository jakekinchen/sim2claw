"""Start from a verified hold on the gateway's in-memory Feetech bus."""
import json

import numpy as np
import pytest

from sim2claw import agent_control as control
from sim2claw.physical_gateway import PhysicalGatewayError
from test_digital_follower import PARK, ROUTE, all_off, build


@pytest.fixture
def rig(monkeypatch, tmp_path):
    gateway, bus, follower, leader, clock = build(monkeypatch, goal=PARK)
    monkeypatch.setattr(control, "make_digital_gateway", lambda: gateway)
    monkeypatch.setattr(control, "SyncRoute", lambda profile: ROUTE)
    monkeypatch.setattr(control, "ROOT", tmp_path)
    return gateway, bus, follower, leader, clock


@pytest.mark.parametrize("fault,reason", [
    ("torque", "Torque changed"), ("drift", "travel limits"),
    ("echo", "Goal changed"), ("lost", "lost mask"), ("slow", "Stale"),
])
@pytest.mark.parametrize("depart", [False, True])
def test_prewrite_detects_fault_after_callback(rig, monkeypatch, fault, reason, depart):
    gateway, bus, follower, _, clock = rig
    calls, trace = [], {}
    first = bus.sync_read

    def read(register, **kw):
        if register == "Torque_Enable":
            assert kw["num_retry"] == 0
            bus.sync_read = first
            if fault == "lost":
                raise ConnectionError("lost mask")
            clock.sleep(.101)
        return first(register, **kw)

    def command(t, pose):
        calls.append(t)
        if len(calls) == 1:
            return {}
        if fault == "torque":
            bus.state["Torque_Enable"]["elbow_flex"] = 0
            bus.goal_write_energizes = ("elbow_flex",)
        elif fault == "drift":
            bus.shift([0, 0, 66, 0, 0, 0])
        elif fault == "echo":
            bus.state["Goal_Position"]["elbow_flex"] -= 72
        else:
            monkeypatch.setattr(bus, "sync_read", read)
        return {"wrist_roll": pose["wrist_roll"] + .3} if depart else {}

    with pytest.raises((PhysicalGatewayError, ConnectionError)):
        control.run_controller(command, duration_s=.5, trace=trace)
    assert len(calls) == 2 and len(follower.commands) == len(trace["samples"]) == 1
    assert reason in trace["controller_fault"]["message"]
    last = trace["startup"]["arm_goal_readback"]["handoff"]
    assert "dispatch" not in last
    if fault == "torque":
        assert last["torque"] == [1, 1, 0, 1, 1, 1]
    if fault == "drift":
        assert last["position_raw"][2] == PARK[2] + 66
    if fault == "echo":
        assert last["goals_raw"][2] == PARK[2] - 72
    assert trace["release"]["all_off_sampled"] and all_off(bus)
    json.dumps(trace, allow_nan=False)


def test_drift_in_hold_feedback_rejected_before_another_callback(rig, monkeypatch):
    _, bus, follower, _, _ = rig
    send = follower.send_action
    calls, trace = [], {}

    def move_after_send(action):
        result = send(action)
        bus.shift([0, 0, 66, 0, 0, 0])
        return result

    monkeypatch.setattr(follower, "send_action", move_after_send)
    with pytest.raises(PhysicalGatewayError):
        control.run_controller(lambda t, _: calls.append(t) or {}, duration_s=.5, trace=trace)
    assert len(calls) == len(follower.commands) == 1 and not trace["samples"]
    last = trace["startup"]["arm_goal_readback"]["handoff"]
    assert last["after_hold"]["travel"][2] == pytest.approx(66 * 360 / 4095)
    assert "retained hold feedback" in trace["controller_fault"]["message"]
    assert all_off(bus)


def test_recovered_bit_cannot_clear_a_failed_handoff(rig):
    gateway, bus, follower, _, _ = rig
    try:
        gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
        bus.state["Torque_Enable"]["elbow_flex"] = 0
        with pytest.raises(PhysicalGatewayError, match="Torque changed"):
            gateway.sample(.05)
        bus.state["Torque_Enable"]["elbow_flex"] = 1
        with pytest.raises(PhysicalGatewayError, match="did not complete"):
            gateway.sample(.10)
        assert not follower.commands
    finally:
        gateway.close()
    assert all_off(bus)


def test_handoff_includes_first_changed_raw_command(rig):
    gateway, bus, follower, leader, clock = rig
    try:
        start = gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
        seed = np.asarray(start["digital_leader_seed_degrees"])
        for i, delta in enumerate([0., .001, .3, .6], 1):
            clock.sleep(.05)
            target = seed.copy()
            target[4] += delta
            leader.set_target(target)
            gateway.sample(i * .05)
            phase = start["arm_goal_readback"]["handoff"]
            assert phase["read_started"] <= phase["dispatch"] <= phase["feedback_at"]
            if i <= 2:
                assert phase["candidate_raw"] == list(PARK)
            if i == 3:
                assert phase["candidate_raw"] != list(PARK)
                departure = phase
            if i == 4:
                assert phase is departure
        assert len(follower.commands) == 4
    finally:
        gateway.close()
    assert all_off(bus)


def test_stale_route_blocks_dispatch_and_preserves_prewrite_evidence(rig):
    gateway, bus, follower, _, clock = rig
    try:
        report = gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
        gateway.command_guard = lambda: clock.sleep(.11)
        with pytest.raises(PhysicalGatewayError, match="Stale"):
            gateway.sample(.05)
        last = report["arm_goal_readback"]["handoff"]
        assert last["torque"] == [1] * 6 and "dispatch" not in last
        assert not follower.commands
    finally:
        gateway.close()
    assert all_off(bus)


def test_previous_handoff_records_survive_new_samples(rig):
    _, bus, follower, _, _ = rig
    trace = {}
    control.run_controller(lambda t, _: {} if t < .2 else None, duration_s=.5, trace=trace)
    phases = [s["retained_handoff"] for s in trace["samples"]]
    assert len(phases) == len(follower.commands) == 3
    assert len({p["dispatch"] for p in phases}) == 3
    for phase in phases:
        assert phase["goals_raw"] == phase["position_raw"] == list(PARK)
        assert phase["torque"] == [1] * 6
    assert all_off(bus)


@pytest.mark.parametrize("depart", [False, True])
@pytest.mark.parametrize("fault,reason", [
    ("torque", "Torque changed"), ("echo", "Goal echo"), ("lost", "lost reply"),
    ("stale", "Stale"), ("partial", "Incomplete"),
])
def test_dispatch_failure_cannot_be_hidden_by_next_command(rig, monkeypatch, depart, fault, reason):
    """The command can be accepted by the SDK and still fail at one drive."""
    gateway, bus, follower, _, clock = rig
    calls, trace, post_reads = [], {}, []
    send, read = follower.send_action, bus.sync_read

    def on_send(action):
        result = send(action)
        if len(follower.commands) == 1:
            if fault == "torque":
                bus.state["Torque_Enable"]["elbow_flex"] = 0
                bus.goal_write_energizes = ("elbow_flex",)
            elif fault == "echo":
                bus.state["Goal_Position"]["wrist_roll"] -= 1
            monkeypatch.setattr(bus, "sync_read", observe)
        return result

    def observe(register, **kw):
        values = read(register, **kw)
        if register in ("Torque_Enable", "Goal_Position") and all(bus.state["Lock"].values()):
            post_reads.append(register)
            assert kw["num_retry"] == 0
            if register == "Torque_Enable" and fault == "lost":
                monkeypatch.setattr(bus, "sync_read", read)
                raise ConnectionError("lost reply")
            if register == "Goal_Position" and fault in ("stale", "partial"):
                monkeypatch.setattr(bus, "sync_read", read)
                if fault == "stale":
                    clock.sleep(.101)
                else:
                    del values["elbow_flex"]
        return values

    def target(t, pose):
        calls.append(t)
        if len(calls) > 2:
            return None
        return {"wrist_roll": pose["wrist_roll"] + .3} if depart else {}

    monkeypatch.setattr(follower, "send_action", on_send)
    with pytest.raises((PhysicalGatewayError, ConnectionError), match=reason):
        control.run_controller(target, duration_s=.5, trace=trace)
    assert len(calls) == len(follower.commands) == 1 and not trace["samples"]
    assert post_reads[0] == "Torque_Enable"
    assert trace["release"]["all_off_sampled"] and all_off(bus)
    last = trace["startup"]["arm_goal_readback"]["handoff"]
    assert (last["candidate_raw"] != list(PARK)) == depart
    if fault == "torque":
        assert last["after_dispatch"]["torque"] == [1, 1, 0, 1, 1, 1]
        assert "goals_raw" not in last["after_dispatch"]
    if fault == "echo":
        assert last["after_dispatch"]["goals_raw"] != last["candidate_raw"]
    json.dumps(trace, allow_nan=False)


def test_every_incomplete_mask_after_first_departure_latches_until_close(monkeypatch):
    for mask in range(63):
        gateway, bus, follower, leader, clock = build(monkeypatch, goal=PARK)
        send = follower.send_action
        bits = [(mask >> i) & 1 for i in range(6)]

        def deliver(action):
            result = send(action)
            bus.state["Torque_Enable"] = dict(zip(bus.motors, bits, strict=True))
            return result

        follower.send_action = deliver
        try:
            report = gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
            goal = np.array(report["digital_leader_seed_degrees"])
            goal[4] += .3
            leader.set_target(goal)
            clock.sleep(.05)
            with pytest.raises(PhysicalGatewayError, match="Torque changed"):
                gateway.sample(.05)
            phase = report["arm_goal_readback"]["handoff"]
            assert phase["candidate_raw"] != list(PARK)
            assert phase["after_dispatch"]["torque"] == bits
            bus.state["Torque_Enable"] = dict.fromkeys(bus.motors, 1)
            with pytest.raises(PhysicalGatewayError, match="did not complete"):
                gateway.sample(.10)
            assert len(follower.commands) == 1
        finally:
            gateway.close()
        assert all_off(bus)
