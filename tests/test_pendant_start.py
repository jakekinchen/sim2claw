"""The real gateway with an in-memory bus. No serial or camera access."""
import numpy as np
import pytest

from sim2claw.digital_follower import normalize_raw
from sim2claw.physical_gateway import PhysicalGatewayError
from test_digital_follower import CALIBRATION, PARK, ROUTE, all_off, build


@pytest.mark.parametrize("axis", range(6))
def test_one_encoder_count_since_preview_blocks_before_enable(monkeypatch, axis):
    gateway, bus, follower, _, _ = build(monkeypatch, goal=PARK)
    preview = list(PARK)
    preview[axis] += 1
    with pytest.raises(PhysicalGatewayError, match="preview"):
        gateway.arm_digital_leader(
            route=ROUTE, reuse_nearby_retained_goal=True,
            expected_start_units=np.round(normalize_raw(CALIBRATION, preview), 4),
        )
    assert not bus.log and not follower.commands and all_off(bus)


def test_matching_four_decimal_preview_reaches_fake_hold(monkeypatch):
    gateway, bus, _, _, _ = build(monkeypatch, goal=PARK)
    try:
        result = gateway.arm_digital_leader(
            route=ROUTE, reuse_nearby_retained_goal=True,
            expected_start_units=np.round(normalize_raw(CALIBRATION, PARK), 4),
        )
        assert result["loaded_settle"]
    finally:
        gateway.close()
    assert all_off(bus)


# Captured on Dec 16. The two banks differ on four axes beyond restart tolerance.
REST = (2087, 944, 3050, 1046, 1194, 2031)
OLD_GOALS = (2015, 994, 3044, 1048, 1279, 2081)


def _park_sample(monkeypatch, tmp_path, **changes):
    import json
    from sim2claw import studio_live
    from sim2claw.scene import ROBOT_JOINTS

    from test_goal_first_replay import RECALIBRATED_BOUNDS
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({joint: dict(range_min=lo, range_max=hi)
                                for joint, (lo, hi) in zip(ROBOT_JOINTS, RECALIBRATED_BOUNDS, strict=True)}))
    profile = studio_live.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(studio_live, "RECALIBRATED_FOLLOWER_PROFILE", profile)
    report = dict(raw=list(REST), retained_goal_raw=list(OLD_GOALS), goal_feedback_raw=list(REST),
                  torque=[0]*6, all_six_torque_off=True, register_writes_sent=0, motion_commands_sent=0)
    report.update(changes)
    monkeypatch.setattr(studio_live, "read_follower_passive", lambda port: report)
    from contextlib import nullcontext
    monkeypatch.setattr(studio_live, "exclusive_session", lambda root: nullcontext())
    return studio_live._default_passive_follower_read("memory", path)


def test_only_verified_measured_read_can_supply_alignment(monkeypatch, tmp_path):
    sample = _park_sample(monkeypatch, tmp_path)
    assert sample["startup_assessment"]["state"] == "goal_mismatch"
    assert sample["park_alignment"].raw == REST
    assert sample["park_alignment"].retained == OLD_GOALS
    moved = [REST[0]+1, *REST[1:]]
    assert _park_sample(monkeypatch, tmp_path, raw=moved, goal_feedback_raw=moved)["park_alignment"].raw == tuple(moved)
    away = [2300, *REST[1:]]
    read = _park_sample(monkeypatch, tmp_path, raw=away, goal_feedback_raw=away)
    assert not read["in_park_envelope"] and read["park_alignment"].raw == tuple(away)
    for changes in (dict(goal_feedback_raw=moved), dict(torque=[1]+[0]*5),
                    dict(register_writes_sent=1), dict(motion_commands_sent=1),
                    dict(goal_feedback_raw=None), dict(retained_goal_raw=[721, 890, 875, 879, 0, 2023]),
                    dict(retained_goal_raw=list(REST)), dict(retained_goal_raw=[0]*6)):
        assert _park_sample(monkeypatch, tmp_path, **changes)["park_alignment"] is None


@pytest.mark.parametrize(("rest", "goals"), [
    (REST, OLD_GOALS),
    # Operator-confirmed fold after programming the jaw minimum.
    ((2023, 944, 3063, 910, 1097, 2019), (2087, 944, 2995, 1046, 1195, 2031)),
    # On Dec 16 the wrist read 132 counts away from its stored goal.
    ((2087, 944, 3052, 914, 1195, 2031), (2087, 944, 2995, 1046, 1195, 2031)),
    ((2087, 944, 3052, 914, 1195, 2031), (2087, 944, 3052, 915, 1195, 2031)),
    ((2087, 944, 3037, 1046, 1194, 2031), (2087, 944, 3015, 1046, 1193, 2030)),
    (REST, (2087, 944, 3044, 1046, 1194, 2031)),
    (REST, (2087, 944, 3049, 1046, 1194, 2031)),
])
@pytest.mark.parametrize("drift", [None, "actual", "stored"])
def test_park_alignment_uses_exact_park_or_fails_without_writes(monkeypatch, tmp_path, drift, rest, goals):
    from sim2claw.pendant_executor import PendantPhysicalExecutor
    from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
    from test_goal_first_replay import fixture

    sample = _park_sample(monkeypatch, tmp_path, raw=list(rest), goal_feedback_raw=list(rest),
                          retained_goal_raw=list(goals))
    assert sample["park_alignment"] is not None
    actual = (rest[0]+1, *rest[1:]) if drift == "actual" else rest
    stored = (goals[0]+1, *goals[1:]) if drift == "stored" else goals
    gateway, bus, follower, clock = fixture(monkeypatch, actual, stored)
    ex = PendantPhysicalExecutor(tmp_path, gateway_factory=lambda: gateway,
                                 clock=clock, sleep=clock.sleep, readiness=lambda t: t == "mock")
    ex._begin(dict(gesture_id="fixture-parked-jog", live_session_id="mock", motion_sha256="mock"))
    ex.state.update(mode="move", state="arming")
    ex.last_heartbeat_s = clock()
    # The fixture advances a virtual clock during the 40-sample settle.
    def sleep(dt):
        clock.sleep(dt)
        ex.last_heartbeat_s = clock()
    gateway.sleep = sleep
    try:
        args = (gateway, SyncRoute(RECALIBRATED_FOLLOWER_PROFILE),
                np.array(sample["follower_degrees"]), sample["park_alignment"])
        if drift:
            with pytest.raises(PhysicalGatewayError, match="preview"):
                ex._arm(*args)
            assert not follower.commands and not bus.log
        else:
            registration = ex._arm(*args)
            assert registration["goal_synchronized_to_measured"]
            assert registration["digital_leader_seed_raw"] == list(rest)
            assert registration["retained_goal_raw_before"] == list(goals)
            assert all(row["raw"] == list(rest) for row in registration["loaded_settle"])
            assert bus.log.count("goal") == 1
            assert list(gateway._sync_hold_goal_counts(follower.commands[0]).values()) == list(rest)
    finally:
        gateway.close()
    assert all_off(bus)


@pytest.mark.parametrize("fault", [None, "gap", "goals", "torque", "drift", "slow"])
def test_wait_for_phone_keeps_checking_the_stationary_hold_without_writes(monkeypatch, fault):
    gateway, bus, follower, leader, clock = build(monkeypatch, goal=PARK)
    try:
        start = gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
        seed = np.array(start["digital_leader_seed_degrees"])
        # More than one 100 ms window, with a full bank check every 40 ms.
        for _ in range(6):
            clock.sleep(.04)
            np.testing.assert_allclose(gateway.observe_armed_follower(), seed)
        assert not follower.commands
        if fault is None:
            clock.sleep(.05)
            leader.set_target(seed)
            gateway.sample(.05, exact_requested_degrees=seed)
            assert len(follower.commands) == 1
            return
        if fault == "gap":
            clock.sleep(.101)
        elif fault == "goals":
            bus.state["Goal_Position"]["elbow_flex"] += 1
        elif fault == "torque":
            bus.state["Torque_Enable"]["elbow_flex"] = 0
        elif fault == "drift":
            bus.shift([0, 0, 66, 0, 0, 0])
        else:
            read = bus.sync_read
            def slow(register, **kw):
                if register == "Torque_Enable":
                    clock.sleep(.101)
                return read(register, **kw)
            monkeypatch.setattr(bus, "sync_read", slow)
        with pytest.raises(PhysicalGatewayError):
            gateway.observe_armed_follower()
        with pytest.raises(PhysicalGatewayError, match="did not complete"):
            gateway.sample(.05)
        assert not follower.commands
    finally:
        gateway.close()
        assert all_off(bus)


@pytest.mark.parametrize("axis", range(6))
def test_exact_preview_cannot_reuse_a_new_one_count_goal(monkeypatch, axis):
    # No alignment was needed at preview. Changing only a stored goal later
    # must not silently switch a pendant wake to the retained-only path.
    changed = list(PARK)
    changed[axis] += 1
    gateway, bus, follower, _, _ = build(monkeypatch, goal=changed)
    try:
        with pytest.raises(PhysicalGatewayError, match="preview"):
            gateway.arm_digital_leader(
                route=ROUTE, reuse_nearby_retained_goal=True,
                expected_start_units=np.round(normalize_raw(CALIBRATION, PARK), 4),
            )
        assert not bus.log and not follower.commands and all_off(bus)
    finally:
        gateway.close()
