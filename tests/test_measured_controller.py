"""Bench-style command origin on the existing gateway's in-memory bus."""

import json

import pytest

import test_digital_follower as fx
from sim2claw import agent_control as control
from sim2claw.physical_gateway import PhysicalGatewayError
from test_goal_first_replay import FOLD, RETAINED, fixture


def rig(monkeypatch, tmp_path, *, pose=fx.PARK, goals=fx.NEARBY, real_geometry=False):
    if real_geometry:
        gateway, bus, follower, clock = fixture(monkeypatch, pose, goals)
    else:
        gateway, bus, follower, _, clock = fx.build(monkeypatch, pose=pose, goal=goals)
        monkeypatch.setattr(control, "SyncRoute", lambda _: fx.ROUTE)
    monkeypatch.setattr(control, "ROOT", tmp_path)
    monkeypatch.setattr(control, "make_digital_gateway", lambda: gateway)
    expected = dict(profile_sha256=gateway.identity.follower_calibration_sha256,
                    port=gateway.identity.follower_port, torque=[0]*6, raw=list(pose),
                    retained_goal_raw=list(goals))
    return expected, bus, follower, clock


@pytest.mark.parametrize("origin", ["measured", "retained", None])
@pytest.mark.parametrize("bound", [False, True])
def test_first_hold_uses_selected_program_origin(monkeypatch, tmp_path, origin, bound):
    expected, bus, follower, _ = rig(monkeypatch, tmp_path)
    trace = {}

    def target(t, measured):
        if t > .075:
            return None
        assert not follower.commands
        assert bus.state["Goal_Position"] == fx.bank(fx.NEARBY)
        assert all(bus.state["Torque_Enable"].values())
        return {}

    options = {} if origin is None else {"origin": origin}
    count = control.run_controller(target, duration_s=.25, trace=trace,
                                   expected_start=expected if bound else None, **options)
    seed = list(fx.PARK if origin == "measured" else fx.NEARBY)
    assert count == len(follower.commands) == 1 and fx.all_off(bus)
    assert trace["controller_origin"] == (origin or "retained")
    assert trace["startup"]["digital_leader_seed_raw"] == seed
    assert trace["startup"]["arm_goal_readback"]["requested_raw"] == list(fx.NEARBY)
    assert len(trace["startup"]["loaded_settle"]) == 40
    record = trace["samples"][0]["retained_handoff"]
    assert record["goals_raw"] == list(fx.NEARBY)
    assert record["candidate_raw"] == record["after_dispatch"]["goals_raw"] == seed
    assert trace["release"]["all_off_sampled"]
    json.dumps(trace, allow_nan=False)


def test_observed_fold_refuses_stale_without_sync_and_allows_verified_sync(monkeypatch, tmp_path):
    expected, bus, follower, _ = rig(monkeypatch, tmp_path, pose=FOLD, goals=RETAINED, real_geometry=True)
    with pytest.raises(PhysicalGatewayError, match="six counts") as failure:
        control.run_controller(lambda *_: pytest.fail("callback"), duration_s=.25,
                               expected_start=expected, origin="measured")
    assert failure.value.details["activation_attempted"] is False
    assert not bus.log and not follower.commands and fx.all_off(bus)

    # With sync_stale_goals=True, measured-pose goal synchronization starts cleanly
    # from the recalibrated fold and verifies all six goal echoes before enable.
    expected2, bus2, follower2, _ = rig(monkeypatch, tmp_path, pose=FOLD, goals=RETAINED, real_geometry=True)
    trace = {}
    count = control.run_controller(
        lambda t, m: None if len(follower2.commands) > 1 else {"wrist_roll": m["wrist_roll"] + .3},
        duration_s=.25, trace=trace, expected_start=expected2, origin="measured", sync_stale_goals=True,
    )
    assert count == 1 and len(follower2.commands) == 2
    assert trace["startup"]["goal_synchronized_to_measured"] is True
    assert trace["startup"]["retained_goal_reused"] is False
    assert trace["release"]["all_off_sampled"] and fx.all_off(bus2)


@pytest.mark.parametrize("release_immediately", [False, True])
def test_measured_first_callback_on_earlier_pose(monkeypatch, tmp_path, release_immediately):
    # Recorded trial 9 start, with the same retained goals as the later fold.
    earlier = (2079, 954, 2984, 980, 1182, 2056)
    expected, bus, follower, _ = rig(
        monkeypatch, tmp_path, pose=earlier, goals=RETAINED, real_geometry=True,
    )
    trace = {}

    def target(t, measured):
        if release_immediately or follower.commands:
            return None
        return {"wrist_roll": measured["wrist_roll"] + .3}

    count = control.run_controller(target, duration_s=.25, trace=trace,
                                   expected_start=expected, origin="measured")
    assert trace["startup"]["arm_goal_readback"]["requested_raw"] == list(RETAINED)
    if release_immediately:
        assert count == 0 and not follower.commands and not trace["samples"]
        assert bus.state["Goal_Position"] == fx.bank(RETAINED)
    else:
        assert count == len(follower.commands) == 1
        handoff = trace["samples"][0]["retained_handoff"]
        sent = handoff["after_dispatch"]["goals_raw"]
        assert sent[4] != earlier[4] and sent[:4] + sent[5:] == list(earlier[:4] + earlier[5:])
    assert trace["release"]["all_off_sampled"] and fx.all_off(bus)


@pytest.mark.parametrize("changed", ["raw", "retained_goal_raw"])
def test_measured_origin_still_pins_both_banks(monkeypatch, tmp_path, changed):
    expected, bus, follower, _ = rig(monkeypatch, tmp_path)
    expected[changed][1] += 1
    with pytest.raises(PhysicalGatewayError) as failure:
        control.run_controller(lambda *_: pytest.fail("callback"), duration_s=.25,
                               expected_start=expected, origin="measured")
    assert failure.value.details["activation_attempted"] is False
    assert not bus.log and not follower.commands and fx.all_off(bus)


@pytest.mark.parametrize("issue", ["partial", "drift", "stale", "lost"])
def test_measured_start_still_checks_before_first_changed_write(monkeypatch, tmp_path, issue):
    _, bus, follower, clock = rig(monkeypatch, tmp_path)
    trace = {}

    def target(*_):
        if issue == "partial":
            bus.state["Torque_Enable"]["elbow_flex"] = 0
            bus.goal_write_energizes = ("elbow_flex",)
        elif issue == "drift":
            bus.shift([0, 0, 66, 0, 0, 0])
        elif issue == "stale":
            clock.sleep(.035)
            # Include a slow diagnostic in the same callback interval.
            read = bus.sync_read

            def slow(*a, **kw):
                bus.sync_read = read
                clock.sleep(.025)
                return read(*a, **kw)

            bus.sync_read = slow
        else:
            read = bus.sync_read

            def lost(*a, **kw):
                bus.sync_read = read
                raise ConnectionError("lost reply")

            bus.sync_read = lost
        return {}

    with pytest.raises((PhysicalGatewayError, ConnectionError)):
        control.run_controller(target, origin="measured", duration_s=.25, trace=trace)
    assert not trace["samples"] and not follower.commands
    assert trace["release"]["all_off_sampled"] and fx.all_off(bus)


def test_invalid_origin_fails_before_access(monkeypatch):
    monkeypatch.setattr(control, "make_digital_gateway", lambda: pytest.fail("gateway created"))
    with pytest.raises(ValueError, match="origin"):
        control.run_controller(lambda *_: {}, origin="unknown", duration_s=.25)


@pytest.mark.parametrize("fault", ["drop", "old_echo", None])
def test_measured_hold_remains_guarded_until_departure(monkeypatch, tmp_path, fault):
    expected, bus, follower, _ = rig(monkeypatch, tmp_path)
    trace = {}

    def target(t, measured):
        if len(follower.commands) < 2:
            return {}
        if len(follower.commands) > 2:
            return None
        assert bus.state["Goal_Position"] == fx.bank(fx.PARK)
        if fault == "drop":
            bus.state["Torque_Enable"]["elbow_flex"] = 0
            bus.goal_write_energizes = ("elbow_flex",)
        elif fault == "old_echo":
            bus.state["Goal_Position"] = fx.bank(fx.NEARBY)
        return {"wrist_roll": measured["wrist_roll"] + .3}

    def run():
        return control.run_controller(target, origin="measured", expected_start=expected,
                                      duration_s=.25, trace=trace)

    if fault:
        with pytest.raises(PhysicalGatewayError, match="changed during retained hold"):
            run()
        assert len(follower.commands) == 2
    else:
        assert run() == len(follower.commands) == 3
        last = trace["samples"][-1]["retained_handoff"]
        assert last["goals_raw"] == list(fx.PARK)
        sent = last["after_dispatch"]["goals_raw"]
        assert sent[4] != fx.PARK[4] and sent[:4] + sent[5:] == list(fx.PARK[:4] + fx.PARK[5:])
    assert trace["release"]["all_off_sampled"] and fx.all_off(bus)
