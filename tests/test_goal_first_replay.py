"""Counterfactual *powered* first command, confined to fixture memory.

No startup mode, device factory argument, port or live entry point. The production
gateway must keep rejecting these mismatches. Compare a single goal broadcast
with the historical follow-up enable under independent delivery faults.
"""

from itertools import product

import pytest

import test_digital_follower as fx
from sim2claw.physical_gateway import (
    DIGITAL_STARTUP_SAMPLE_INTERVAL_SECONDS,
    DIGITAL_STARTUP_SETTLE_SAMPLES,
    PhysicalGatewayError,
    ROBOT_JOINTS,
)
from sim2claw.release_evidence import RAW_TOLERANCE, release_issue
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute

# Dec 10's post-release restart and Dec 13's saved fold.
RESTART = (1838, 1808, 2631, 2745, 1822, 2610)
OLD = (1834, 1823, 2380, 2755, 1819, 2612)
FOLD = (2079, 954, 3051, 980, 1193, 2056)
RETAINED = (2082, 960, 2979, 985, 1188, 2053)
ALL = (1,) * 6
RECALIBRATED_BOUNDS = ((721, 3448), (890, 3325), (875, 3090), (880, 3266), (0, 4095), (2019, 3497))


@pytest.fixture
def route():
    return SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)


def fixture(monkeypatch, pose, goals):
    lower, upper = zip(*RECALIBRATED_BOUNDS, strict=True)
    monkeypatch.setattr(fx, "LOWER", lower)
    monkeypatch.setattr(fx, "UPPER", upper)
    monkeypatch.setattr(fx, "PROFILE", RECALIBRATED_FOLLOWER_PROFILE)
    gateway, bus, follower, _, clock = fx.build(monkeypatch, pose=pose, goal=goals)
    assert type(bus) is fx.ServoBus and type(follower) is fx.Follower
    bus.tracks = False  # never teleport to a new goal in a fault case
    return gateway, bus, follower, clock


def simulate(monkeypatch, route, *, pose=RESTART, goals=OLD, delivery=ALL, fault=None):
    gateway, bus, follower, clock = fixture(monkeypatch, pose, goals)
    active = [joint for joint, ok in zip(ROBOT_JOINTS, delivery, strict=True) if ok]
    bus.goal_write_energizes = active
    release = {"all_off_verified": False}
    samples = 0
    reason = None
    gateway._connect_torque_off(passive=True)
    try:
        source = gateway._checked_startup_raw_bank({}, "Present_Position")
        start = gateway._normalize_startup_position(source)
        route.check_power_transition(start, start, lambda: None)
        last = clock()
        if fault == "drift_before":
            bus.shift([0, 0, 1, 0, 0, 0])
        if fault == "stale_before":
            clock.sleep(.150)
        if (gateway._checked_torque_bank({}) != fx.bank((0,) * 6)
                or gateway._checked_startup_raw_bank({}, "Goal_Position") != fx.bank(goals)
                or gateway._checked_startup_raw_bank({}, "Present_Position") != source):
            raise ValueError("changed before command")
        gateway._check_startup_timing(last, clock(), "fixture dispatch")

        # The fake follower is the ONLY writer here. Simulate one deliberate
        # activation. No follow-up group enable, including on all-off feedback.
        gateway._digital_startup_passive = False
        follower.send_action({f"{j}.pos": q for j, q in zip(ROBOT_JOINTS, start, strict=True)})
        for joint, old in zip(ROBOT_JOINTS, goals, strict=True):
            if joint not in active:
                bus.state["Goal_Position"][joint] = old
        if fault == "two_only":
            bus.state["Torque_Enable"] = fx.bank((1, 1, 0, 0, 0, 0))
        if fault == "wrong_echo":
            bus.state["Goal_Position"]["elbow_flex"] = goals[2]
        read = bus.sync_read

        def first_reply(register, **options):
            bus.sync_read = read
            assert register == "Torque_Enable" and options["num_retry"] == 0
            if fault == "reply_lost":
                raise TimeoutError("lost reply")
            if fault == "stale":
                clock.sleep(.150)
            return read(register, **options)

        bus.sync_read = first_reply
        for index in range(DIGITAL_STARTUP_SETTLE_SAMPLES + 1):
            if index:
                clock.sleep(DIGITAL_STARTUP_SAMPLE_INTERVAL_SECONDS)
            if fault == "drift" and index == 7:
                bus.shift([0, 0, RAW_TOLERANCE + 1, 0, 0, 0])
            if gateway._checked_torque_bank({}) != fx.bank(ALL):
                raise ValueError("incomplete activation")
            if gateway._checked_startup_raw_bank({}, "Goal_Position") != source:
                raise ValueError("wrong goal")
            raw = gateway._checked_startup_raw_bank({}, "Present_Position")
            gateway._check_startup_timing(last, clock(), "fixture response")
            last = clock()
            if any(abs(raw[j] - source[j]) > RAW_TOLERANCE for j in ROBOT_JOINTS):
                raise ValueError("drift")
            actual = gateway._normalize_startup_position(raw)
            route.check_power_transition(actual, actual, lambda: None)
            samples += 1
    except (ValueError, TimeoutError, PhysicalGatewayError) as error:
        reason = str(error)
    finally:
        gateway.close(startup_release=release)
    assert fx.all_off(bus) and "write Torque_Enable=1" not in bus.log
    if follower.commands:
        assert bus.log == ["goal", "write Torque_Enable=0", "release"]
        assert release["all_off_verified"]
    else:
        assert not bus.log
    return reason, samples, bus.log


def test_one_broadcast_omissions(monkeypatch, route):
    for mask in product((0, 1), repeat=6):
        reason, samples, log = simulate(monkeypatch, route, delivery=mask)
        assert log.count("goal") == 1
        if mask == ALL:
            assert reason is None and samples == 41
        else:
            assert reason == "incomplete activation" and samples == 0


@pytest.mark.parametrize(("fault", "expected", "samples"), [
    ("drift_before", "changed before command", 0),
    ("stale_before", "Stale", 0),
    ("two_only", "incomplete activation", 0),
    ("wrong_echo", "wrong goal", 0),
    ("reply_lost", "lost reply", 0),
    ("stale", "Stale", 0),
    ("drift", "drift", 7),
])
def test_candidate_faults(monkeypatch, route, fault, expected, samples):
    reason, count, log = simulate(monkeypatch, route, fault=fault)
    assert expected in reason and count == samples
    assert log.count("goal") == (0 if fault.endswith("_before") else 1)


def test_fold_stops_before_any_fixture_command(monkeypatch):
    strict = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE, allow_folded_rest_departure=False)
    reason, count, log = simulate(monkeypatch, strict, pose=FOLD, goals=RETAINED)
    assert "clearance" in reason and count == 0 and not log


@pytest.mark.parametrize(("pose", "goal"), [(RESTART, OLD), (FOLD, RETAINED)])
def test_actual_start_never_uses_experimental_sequence(monkeypatch, route, pose, goal):
    gateway, bus, follower, _ = fixture(monkeypatch, pose, goal)
    gateway.immediate_group_enable_after_goal = True
    with pytest.raises(PhysicalGatewayError, match="six counts"):
        gateway.arm_digital_leader(route=route, expected_start_raw=list(pose), preview_retained_raw=list(goal))
    assert fx.all_off(bus) and not bus.log and not follower.commands


@pytest.mark.parametrize(("finish_at_measurement", "delayed_slip"), [
    (False, False), (True, False), (True, True),
])
def test_finish_powered_park_then_reopen(monkeypatch, route, finish_at_measurement, delayed_slip):
    # Stationary plant at the Dec 10 or trial 9 endpoint. The latter has
    # room inside calibration for the full observed 66-count excursion.
    if delayed_slip:
        pose = [2079, 954, 2984, 980, 1193, 2056]
        previous = list(RETAINED)
    else:
        pose = [2080, 992, 3028, 984, 1226, 2052]
        previous = [2084, 992, 3029, 981, 1217, 2045]
    gateway, bus, _, clock = fixture(monkeypatch, pose, pose)
    gateway.arm_digital_leader(route=route, expected_start_raw=pose, preview_retained_raw=pose)
    assert "goal" not in bus.log
    start = clock()

    def hold(raw):
        gateway.leader.set_target(gateway._normalize_startup_position(fx.bank(raw)))
        for _ in range(10):
            clock.sleep(.05)
            gateway.sample(clock() - start)
        assert bus.state["Goal_Position"] == fx.bank(raw)
        assert bus.state["Torque_Enable"] == fx.bank(ALL)

    hold(previous)
    if finish_at_measurement:
        measured = gateway._checked_startup_raw_bank({}, "Present_Position")
        hold([measured[j] for j in ROBOT_JOINTS])
    writes_before_release = len(bus.log)
    release_start = clock()

    def wait(seconds):
        clock.sleep(seconds)
        if delayed_slip and clock() - release_start >= .8:
            bus.state["Present_Position"]["elbow_flex"] = pose[2] + 66

    gateway.sleep = wait
    trace = gateway.release_with_trace()
    assert fx.all_off(bus) and trace["all_off_sampled"] and len(trace["after"]) == 121
    assert "goal" not in bus.log[writes_before_release:]
    assert trace["retained_goal_raw"] == (pose if finish_at_measurement else previous)
    raw, goals = trace["after"][-1]["raw"], trace["retained_goal_raw"]
    fresh, other, follower, _ = fixture(monkeypatch, raw, goals)
    new_route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    try:
        if finish_at_measurement and not delayed_slip:
            assert release_issue(trace) is None
            opened = fresh.arm_digital_leader(
                route=new_route, expected_start_raw=raw, expected_retained_raw=goals,
                reuse_nearby_retained_goal=True, body_travel_limit_degrees=.65, gripper_travel_limit=.6,
            )
            assert opened["retained_goal_reused"] and len(opened["loaded_settle"]) == 40
            assert other.log == ["write Torque_Enable=1", "write Lock=1"]
        else:
            assert ("moved 66" if delayed_slip else "9 counts") in release_issue(trace)
            with pytest.raises(PhysicalGatewayError, match="six counts"):
                fresh.arm_digital_leader(route=new_route, expected_start_raw=raw, preview_retained_raw=goals)
            assert not other.log
        assert not follower.commands
    finally:
        fresh.close()
