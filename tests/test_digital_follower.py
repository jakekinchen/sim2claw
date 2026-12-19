"""Offline fixtures only: fake servo bus, artificial clock, no serial or camera access."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

from sim2claw import digital_follower as df
from sim2claw.physical_gateway import (
    GatewayIdentity,
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
)

PARK = (2043, 1085, 2874, 1205, 3560, 2045)
STALE = (1983, 928, 3060, 933, 3566, 2051)
NEARBY = (2044, 1086, 2873, 1204, 3562, 2046)
LOWER = (721, 922, 875, 933, 0, 2023)
UPPER = (3448, 3325, 3070, 3266, 4095, 3497)
PROFILE = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"
CALIBRATION = {j: {"range_min": lo, "range_max": hi} for j, lo, hi in zip(ROBOT_JOINTS, LOWER, UPPER, strict=True)}


def bank(values):
    return dict(zip(ROBOT_JOINTS, (int(v) for v in values), strict=True))


class ServoBus:
    """Six raw register banks behind LeRobot's real Feetech number conversions."""

    def __init__(self, pose=PARK, goal=STALE):
        modes = (MotorNormMode.DEGREES,) * 5 + (MotorNormMode.RANGE_0_100,)
        self.encoder = FeetechMotorsBus(
            "/dev/offline-digital-follower-fixture",
            {j: Motor(i, "sts3215", m) for i, (j, m) in enumerate(zip(ROBOT_JOINTS, modes, strict=True), 1)},
            {j: MotorCalibration(i, 0, 0, lo, hi)
             for i, (j, lo, hi) in enumerate(zip(ROBOT_JOINTS, LOWER, UPPER, strict=True), 1)},
        )
        self.motors = self.encoder.motors
        self._normalize, self._unnormalize = self.encoder._normalize, self.encoder._unnormalize
        self.state = {"Torque_Enable": bank((0,) * 6), "Goal_Position": bank(goal),
                      "Present_Position": bank(pose), "Lock": bank((0,) * 6),
                      "Operating_Mode": bank((0,) * 6)}
        self.is_connected = False
        self.log = []
        self.sag_on_enable = np.zeros(6, dtype=int)   # counts added when the group engages
        self.goal_write_energizes = ()                # joints a goal packet switches on
        self.release_travel = np.zeros(6, dtype=int)  # counts added when torque drops
        self.fail_release = False
        self.tracks = True
        self.port_handler = SimpleNamespace(ser=SimpleNamespace(fileno=lambda: 3))
        self.packet_handler = SimpleNamespace(readTxRx=self.read_block)

    def connect(self):
        self.is_connected = True

    def disconnect(self, _disable=True):
        self.is_connected = False

    def read_block(self, _port, servo_id, address, length):
        assert (address, length) == (56, 15)
        position = self.state["Present_Position"][ROBOT_JOINTS[servo_id - 1]]
        data = [0] * 15
        data[0], data[1], data[6] = position & 255, position >> 8, 121
        return data, 0, 0

    def sync_read(self, register, *, normalize=True, num_retry=0):
        if register == "Present_Current":
            raise KeyError(register)
        values = dict(self.state[register])
        if normalize and register in ("Present_Position", "Goal_Position"):
            ids = {j: self.motors[j].id for j in ROBOT_JOINTS}
            converted = self._normalize({ids[j]: v for j, v in values.items()})
            return {j: converted[ids[j]] for j in ROBOT_JOINTS}
        return values

    def sync_write(self, register, value, *, normalize=False, num_retry=0):
        self.log.append(f"write {register}={value}")
        was_off = not any(self.state["Torque_Enable"].values())
        self.state[register] = bank((value,) * 6)
        if register == "Torque_Enable" and value == 1 and was_off:
            self.shift(self.sag_on_enable)
        if register == "Torque_Enable" and value == 0 and not was_off:
            self.shift(self.release_travel)

    def disable_torque(self, motors=None, *, num_retry=0):
        self.log.append("release")
        if self.fail_release:
            raise ConnectionError("mock release timeout")
        if any(self.state["Torque_Enable"].values()):
            self.shift(self.release_travel)
        self.state["Torque_Enable"] = bank((0,) * 6)
        self.state["Lock"] = bank((0,) * 6)

    def shift(self, counts):
        self.state["Present_Position"] = bank(
            np.array(list(self.state["Present_Position"].values())) + counts)


class Follower:
    is_calibrated = True

    def __init__(self, bus):
        self.bus = bus
        self.calibration = {j: SimpleNamespace(range_min=lo, range_max=hi)
                            for j, lo, hi in zip(ROBOT_JOINTS, LOWER, UPPER, strict=True)}
        self.commands = []

    def get_observation(self):
        values = self.bus.sync_read("Present_Position")
        return {f"{j}.pos": values[j] for j in ROBOT_JOINTS}

    def send_action(self, action):
        bus = self.bus
        self.commands.append([action[f"{j}.pos"] for j in ROBOT_JOINTS])
        raw = bus._unnormalize({bus.motors[j].id: action[f"{j}.pos"] for j in ROBOT_JOINTS})
        bus.state["Goal_Position"] = bank(raw[bus.motors[j].id] for j in ROBOT_JOINTS)
        bus.log.append("goal")
        for joint in bus.goal_write_energizes:
            bus.state["Torque_Enable"][joint] = 1
        if all(bus.state["Torque_Enable"].values()) and bus.tracks:
            bus.state["Present_Position"] = dict(bus.state["Goal_Position"])
        return dict(action)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


ROUTE = SimpleNamespace(check_power_transition=lambda *_: {}, check=lambda *_: {}, check_observation=lambda _pose: {})


def build(monkeypatch, *, pose=PARK, goal=NEARBY, **options):
    import fcntl

    monkeypatch.setattr(fcntl, "ioctl", lambda *_: None)
    bus, clock = ServoBus(pose, goal), Clock()
    follower, leader = Follower(bus), df.DigitalLeader()
    settings = dict(configure_devices=False, require_initial_follower_torque_off=True,
                    exclusive_bus=True, verify_arm_goal_readback=True)
    settings.update(options)
    gateway = SO101PhysicalGateway(
        GatewayIdentity(df.DIGITAL_LEADER_PORT, "fake-follower", df.DIGITAL_LEADER_SHA256, PROFILE),
        device_factory=lambda _: (leader, follower), sleep=clock.sleep, clock=clock, **settings)
    return gateway, bus, follower, leader, clock


def run(gateway, clock, spec=df.ProgramSpec(), **options):
    return df.run_digital_follower(gateway, spec, route=ROUTE, clock=clock, sleep=clock.sleep, **options)


def all_off(bus):
    return not any(bus.state["Torque_Enable"].values()) and not bus.is_connected


def test_offline_normalization_matches_lerobot():
    bus = ServoBus()
    for raw in (PARK, STALE, LOWER, UPPER):
        expected = list(bus._normalize(dict(enumerate(raw, 1))).values())
        assert np.allclose(df.normalize_raw(CALIBRATION, raw), expected, atol=1e-12)


def test_program_is_exact_at_rest_and_within_gateway_bounds():
    anchor = df.normalize_raw(CALIBRATION, PARK)
    targets = df.compile_program(anchor, df.ProgramSpec())
    lower, upper = df.normalize_raw(CALIBRATION, LOWER), df.normalize_raw(CALIBRATION, UPPER)
    report = df.validate_program(targets, lower, upper)
    assert len(targets) == 401 and targets[0].tobytes() == targets[-1].tobytes() == anchor.tobytes()
    assert all(targets[i].tobytes() == anchor.tobytes() for i in (*range(81), *range(200, 401)))
    assert report["peak_excursion"][4] == pytest.approx(8.0) and sum(report["peak_excursion"]) == pytest.approx(8.0)
    assert report["peak_step"][4] < 0.31
    with pytest.raises(PhysicalGatewayError, match="rate limit"):
        df.validate_program(df.compile_program(anchor, df.ProgramSpec(joint="shoulder_pan", delta=80, move_seconds=1.0)),
                            lower, upper)
    with pytest.raises(PhysicalGatewayError, match="calibrated range"):
        df.validate_program(df.compile_program(anchor, df.ProgramSpec(joint="gripper", delta=-5)), lower, upper)


def test_digital_leader_is_frozen_and_seeded_once():
    leader = df.DigitalLeader()
    with pytest.raises(PhysicalGatewayError):
        leader.get_action()
    pose = np.arange(6.0)
    leader.seed(pose)
    pose[0] = 99.0
    assert leader.get_action()["shoulder_pan.pos"] == 0.0
    with pytest.raises(PhysicalGatewayError, match="once"):
        leader.seed(pose)


def test_follows_the_digital_program_from_the_measured_park_and_releases(monkeypatch):
    gateway, bus, follower, leader, clock = build(monkeypatch)
    result = run(gateway, clock, expected_start_raw=list(PARK))
    registration = result["registration"]
    assert result["status"] == "completed" and result["fault"] is None
    assert result["powered_tracking_seconds"] == 20.0 and len(result["samples"]) == 400
    assert registration["follower_start_raw"] == registration["digital_leader_seed_raw"] == list(PARK)
    assert registration["retained_goal_raw_before"] == list(NEARBY) and registration["retained_goal_reused"]
    assert registration["physical_leader_opened"] is False
    assert len(registration["loaded_settle"]) == 40
    # The physical hold uses the old bank, while the program retains its reviewed origin.
    assert registration["arm_goal_readback"]["requested_raw"] == list(NEARBY)
    assert bus.log.index("goal") > bus.log.index("write Torque_Enable=1")
    assert len(follower.commands) == 400
    tracking = result["tracking"]
    assert tracking["peak_measured_move_toward_request"] == pytest.approx(8.0, abs=0.1)
    assert max(tracking["peak_abs_command_minus_measured"]) < 0.1
    assert np.allclose(tracking["final_measured_minus_start"], 0, atol=1e-9)
    release = result["release"]
    assert release["all_off_sampled"] and not release["errors"] and len(release["after"]) == 121
    assert release["before"]["raw"] == list(PARK) and release["peak_release_travel_counts"] == [0] * 6
    assert release["release_call_started"] >= release["before"]["read_completed"]
    assert all_off(bus) and leader.anchor is not None


def test_retained_goal_equal_to_the_pose_is_reused_without_a_goal_write(monkeypatch):
    gateway, bus, follower, _, clock = build(monkeypatch, goal=PARK)
    gateway.arm_digital_leader(route=ROUTE)
    assert not follower.commands and "goal" not in bus.log
    assert gateway.arm_goal_readback["goal_reused"]
    gateway.release_with_trace()
    assert all_off(bus)


def test_startup_sag_is_caught_inside_the_settle_and_torque_is_released(monkeypatch):
    gateway, bus, follower, _, clock = build(monkeypatch)
    bus.sag_on_enable = np.array([0, -60, 67, -62, 0, 0])  # Dec. 3 full-output startups
    result = run(gateway, clock)
    assert result["status"] == "refused_before_follow" and not result["samples"]
    assert "position outside hold bounds" in result["fault"] or "loaded startup settle" in result["fault"]
    assert result["powered_tracking_seconds"] == 0.0 and not follower.commands
    assert all_off(bus) and bus.log[-1] == "release"


def test_slow_drift_after_engagement_stops_at_the_travel_limit(monkeypatch):
    gateway, bus, _, _, clock = build(monkeypatch)
    sleep = clock.sleep

    def creep(seconds):
        sleep(seconds)
        if all(bus.state["Torque_Enable"].values()):
            bus.shift(np.array([0, -3, 0, 0, 0, 0]))

    gateway.sleep = creep
    with pytest.raises(PhysicalGatewayError, match="shoulder_lift travelled") as error:
        gateway.arm_digital_leader(route=ROUTE, body_travel_limit_degrees=1.0)
    settle = error.value.details["settle"]
    assert 2 <= len(settle) <= 6 and abs(settle[-1]["travel"][1]) > 1.0 >= abs(settle[-2]["travel"][1])
    assert all_off(bus)


def test_travel_limit_cannot_be_widened(monkeypatch):
    gateway, bus, _, _, _ = build(monkeypatch)
    with pytest.raises(PhysicalGatewayError, match="only tighten"):
        gateway.arm_digital_leader(route=ROUTE, body_travel_limit_degrees=5.0)
    assert not bus.is_connected and not bus.log


def test_hold_outside_tighter_travel_limit_never_activates(monkeypatch):
    gateway, bus, follower, _, _ = build(monkeypatch)
    with pytest.raises(PhysicalGatewayError, match="retained hold preview"):
        gateway.arm_digital_leader(route=ROUTE, body_travel_limit_degrees=0.1)
    assert not follower.commands and "write Torque_Enable=1" not in bus.log and all_off(bus)


def test_one_bad_activation_sample_is_enough_to_release(monkeypatch):
    gateway, bus, follower, _, _ = build(monkeypatch, goal=PARK)
    original = bus.sync_read

    def spike(register, **options):
        values = original(register, **options)
        if register == "Present_Position" and all(bus.state["Torque_Enable"].values()):
            assert options["normalize"] is False
            values["elbow_flex"] += 9  # 0.79 degrees in the first raw reply only.
            monkeypatch.setattr(bus, "sync_read", original)
        return values

    monkeypatch.setattr(bus, "sync_read", spike)
    with pytest.raises(PhysicalGatewayError, match="activation_readback.*elbow_flex") as fault:
        gateway.arm_digital_leader(route=ROUTE, body_travel_limit_degrees=0.65)
    assert not fault.value.details["settle"]
    assert fault.value.details["activation_attempted"] and not follower.commands and all_off(bus)


def test_first_route_segment_uses_loaded_pose(monkeypatch):
    gateway, bus, _, _, _ = build(monkeypatch)
    bus.sag_on_enable[2] = 3
    try:
        result = gateway.arm_digital_leader(route=ROUTE)
        assert np.array_equal(gateway.sync_route_anchor, result["loaded_settle"][-1]["position"])
        assert not np.array_equal(gateway.sync_route_anchor, result["follower_start_degrees"])
    finally:
        gateway.close()


def test_rest_clearance_is_independent_of_the_retained_goal():
    from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute

    cal = {**CALIBRATION, "shoulder_lift": {"range_min": 890, "range_max": 3325},
           "elbow_flex": {"range_min": 875, "range_max": 3090},
           "wrist_flex": {"range_min": 880, "range_max": 3266}}
    rest = df.normalize_raw(cal, [2079, 954, 3051, 980, 1193, 2056])
    deeper = df.normalize_raw(cal, [2079, 954, 3065, 980, 1193, 2056])
    older = df.normalize_raw(cal, [2079, 954, 2984, 980, 1191, 2056])
    goal = df.normalize_raw(cal, [2082, 960, 2979, 985, 1188, 2053])
    strict = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE, allow_folded_rest_departure=False)
    for hold in (rest, goal):
        with pytest.raises(ValueError, match="clearance"):
            strict.check_power_transition(rest, hold, lambda: None)
    assert strict.check_power_transition(older, goal, lambda: None)["samples"] >= 2
    # Recalibrated folded-rest route permits stationary hold and monotonic outward opening,
    # while still blocking any transition that closes deeper into the fold.
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    route.check_observation(rest)
    assert route.check_power_transition(rest, rest, lambda: None)["samples"] >= 2
    assert route.check_power_transition(rest, goal, lambda: None)["samples"] >= 2
    with pytest.raises(ValueError, match="closes toward folded housing contact"):
        route.check_power_transition(rest, deeper, lambda: None)


@pytest.mark.parametrize("retained_origin", [False, True])
def test_no_pre_enable_goal_can_energize_a_subset(monkeypatch, retained_origin):
    gateway, bus, follower, _, _ = build(monkeypatch)
    bus.goal_write_energizes = ("shoulder_pan", "shoulder_lift")
    try:
        report = gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=retained_origin)
        assert report["digital_leader_seed_raw"] == list(NEARBY if retained_origin else PARK)
        assert np.allclose(gateway.previous_command, df.normalize_raw(CALIBRATION, NEARBY))
        assert not follower.commands and "goal" not in bus.log
        assert bus.log.count("write Torque_Enable=1") == 1
    finally:
        gateway.close()


@pytest.mark.parametrize("register", ["Goal_Position", "Present_Position", "Torque_Enable"])
def test_change_during_last_passive_diagnostic_aborts_enable(monkeypatch, register):
    gateway, bus, follower, _, _ = build(monkeypatch)
    original = gateway.read_motor_diagnostic_block

    def change(joint):
        result = original(joint)
        if joint == "wrist_flex":
            bus.state[register]["elbow_flex"] += 1
        return result

    monkeypatch.setattr(gateway, "read_motor_diagnostic_block", change)
    with pytest.raises(PhysicalGatewayError, match="changed|exact reviewed start") as fault:
        gateway.arm_digital_leader(route=ROUTE)
    assert fault.value.details["activation_attempted"] is False
    assert not follower.commands and "write Torque_Enable=1" not in bus.log and all_off(bus)


@pytest.mark.parametrize("fault", ["torque_on", "route", "out_of_range", "physical_leader", "options"])
def test_refusals_send_no_goal_and_no_enable(monkeypatch, fault):
    pose = (*PARK[:3], 925, *PARK[4:]) if fault == "out_of_range" else PARK
    options = {"verify_arm_goal_readback": False} if fault == "options" else {}
    gateway, bus, follower, _, _ = build(monkeypatch, pose=pose, **options)
    route = ROUTE
    if fault == "torque_on":
        bus.state["Torque_Enable"]["elbow_flex"] = 1
    if fault == "route":
        def blocked(_pose):
            raise ValueError("housings touch")
        route = SimpleNamespace(check=lambda *_: {}, check_observation=blocked)
    if fault == "physical_leader":
        gateway.leader = SimpleNamespace(bus=ServoBus(), get_action=dict, is_calibrated=True)
    with pytest.raises(PhysicalGatewayError):
        gateway.arm_digital_leader(route=route)
    assert not follower.commands and not any(entry.startswith("write") for entry in bus.log)
    assert not gateway.torque_enabled


def test_reviewed_start_is_compared_on_the_owned_bus_before_any_write(monkeypatch):
    gateway, bus, follower, _, clock = build(monkeypatch, pose=(PARK[0], PARK[1] - 1, *PARK[2:]))
    result = run(gateway, clock, expected_start_raw=list(PARK))
    assert result["status"] == "refused_before_follow" and "exact reviewed start" in result["fault"]
    assert not follower.commands and not any(entry.startswith("write") for entry in bus.log)
    assert all_off(bus)


def test_goal_change_before_first_write_is_refused(monkeypatch):
    gateway, bus, follower, _, _ = build(monkeypatch)
    original = bus.sync_read
    reads = []

    def changing_goal(register, **kwargs):
        if register == "Goal_Position":
            if reads:
                bus.state[register]["elbow_flex"] += 1
            reads.append(register)
        return original(register, **kwargs)

    monkeypatch.setattr(bus, "sync_read", changing_goal)
    with pytest.raises(PhysicalGatewayError, match="retained goals changed"):
        gateway.arm_digital_leader(route=ROUTE)
    assert not follower.commands and not any(entry.startswith("write") for entry in bus.log)


def test_motion_between_the_start_read_and_the_first_goal_is_refused(monkeypatch):
    gateway, bus, follower, _, _ = build(monkeypatch)
    calls = []

    def nudge_before_first_goal():
        calls.append(1)
        if len(calls) == 2:  # after the measured start, immediately before the goal
            bus.shift(np.array([0, -1, 0, 0, 0, 0]))

    with pytest.raises(PhysicalGatewayError, match="exact reviewed start"):
        gateway.arm_digital_leader(route=ROUTE, check_alive=nudge_before_first_goal,
                                   expected_start_raw=list(PARK))
    assert not follower.commands and not any(entry.startswith("write") for entry in bus.log)

    gateway, bus, follower, _, _ = build(monkeypatch)
    calls.clear()

    def energize_before_first_goal():
        calls.append(1)
        if len(calls) == 2:
            bus.state["Torque_Enable"]["wrist_flex"] = 1

    with pytest.raises(PhysicalGatewayError, match="torque changed before the first goal") as fault:
        gateway.arm_digital_leader(route=ROUTE, check_alive=energize_before_first_goal)
    assert not follower.commands and bus.log == ["write Torque_Enable=0", "release"]
    assert fault.value.details["activation_attempted"] is False
    assert fault.value.details["startup_abort_release"]["all_off_verified"]


def test_flat_measured_response_is_not_a_tracking_result(monkeypatch):
    gateway, bus, _, _, clock = build(monkeypatch)
    bus.tracks = False  # commands are accepted but the encoder never moves
    result = run(gateway, clock, df.ProgramSpec(delta=5.0))
    assert result["status"] == "completed" and len(result["samples"]) == 400
    assert result["tracking"]["peak_measured_move_toward_request"] == 0.0
    assert result["encoder_move_and_return_observed"] is False
    assert all_off(bus)

    gateway, bus, _, _, clock = build(monkeypatch)
    assert run(gateway, clock, df.ProgramSpec(delta=5.0))["encoder_move_and_return_observed"] is True

    gateway, bus, _, _, clock = build(monkeypatch)
    bus.sag_on_enable = np.array([0, -60, 67, -62, 0, 0])
    assert run(gateway, clock)["encoder_move_and_return_observed"] is False


def test_tracking_loss_mid_program_faults_and_releases_without_retry(monkeypatch):
    gateway, bus, follower, _, clock = build(monkeypatch)
    seen = []

    def freeze_during_move(_stamp, row):
        seen.append(row["t"])
        if row["t"] >= 4.5:
            bus.tracks = False

    result = run(gateway, clock, df.ProgramSpec(delta=40.0), on_sample=freeze_during_move)
    assert result["status"] == "fault" and "PhysicalGatewayError" in result["fault"]
    assert 4.5 < result["powered_tracking_seconds"] < 8.0
    assert bus.log.count("write Torque_Enable=1") == 1 and all_off(bus)
    assert result["release"]["all_off_sampled"]


def test_interrupt_and_overrun_release_torque(monkeypatch):
    gateway, bus, _, _, clock = build(monkeypatch)

    def stop(_stamp, row):
        if row["t"] >= 1.0:
            raise KeyboardInterrupt

    result = run(gateway, clock, on_sample=stop)
    assert result["interrupted"] and result["status"] == "fault" and all_off(bus)

    gateway, bus, _, _, clock = build(monkeypatch)

    def stall(_stamp, row):
        clock.now += 0.2

    result = run(gateway, clock, on_sample=stall)
    assert "fell behind" in result["fault"] and len(result["samples"]) == 1 and all_off(bus)


def test_release_reports_travel_and_never_claims_an_unverified_release(monkeypatch):
    gateway, bus, _, _, _ = build(monkeypatch)
    bus.release_travel = np.array([0, -152, 135, -161, 0, 0])  # archived collapse to the folded rest
    gateway.arm_digital_leader(route=ROUTE)
    trace = gateway.release_with_trace()
    assert trace["retained_goal_raw"] == [bus.state["Goal_Position"][j] for j in ROBOT_JOINTS]
    assert trace["all_off_sampled"] and trace["peak_release_travel_counts"] == [0, 152, 135, 161, 0, 0]

    gateway, bus, _, _, _ = build(monkeypatch)
    gateway.arm_digital_leader(route=ROUTE)
    bus.fail_release = True
    trace = gateway.release_with_trace()
    assert not trace["all_off_sampled"] and len(trace["errors"]) == 2
    assert bus.log.count("release") >= 7  # bulk attempt, close, then every motor separately


@pytest.mark.parametrize("slip", [0, 66])
def test_reopen_from_passive_state_never_rewrites_stale_goals(monkeypatch, slip):
    from sim2claw.release_evidence import release_issue

    pose = list(PARK)
    pose[2] += 6
    gateway, bus, _, _, _ = build(monkeypatch, pose=pose, goal=PARK)
    gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
    bus.release_travel[2] = slip
    release = gateway.release_with_trace()
    assert all_off(bus) and release["all_off_sampled"]
    assert bool(release_issue(release)) == bool(slip)
    fresh, next_bus, follower, _, _ = build(monkeypatch, pose=release["after"][-1]["raw"],
                                           goal=release["retained_goal_raw"])
    if slip:
        with pytest.raises(PhysicalGatewayError, match="exceeds six counts"):
            fresh.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
        assert not any(entry.startswith("write") for entry in next_bus.log)
    else:
        report = fresh.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
        assert report["retained_goal_reused"]
        assert release_issue(fresh.release_with_trace()) is None
    assert not follower.commands and all_off(next_bus)


def test_release_goal_timeout_keeps_arm_off_and_blocks_restart(monkeypatch):
    from sim2claw.release_evidence import release_issue

    gateway, bus, _, _, _ = build(monkeypatch)
    gateway.arm_digital_leader(route=ROUTE)
    original = bus.sync_read

    def timeout(register, **kwargs):
        if register == "Goal_Position":
            assert not any(bus.state["Torque_Enable"].values())
            raise ConnectionError("lost goal reply")
        return original(register, **kwargs)

    monkeypatch.setattr(bus, "sync_read", timeout)
    trace = gateway.release_with_trace()
    assert all_off(bus) and not bus.is_connected
    assert "lost goal reply" in trace["errors"][0] and release_issue(trace)


def test_real_route_admits_the_park_hold_and_wrist_roll_program():
    from sim2claw.sync_route import SyncRoute

    route = SyncRoute(PROFILE)
    anchor = df.normalize_raw(CALIBRATION, PARK)
    lower, upper = df.normalize_raw(CALIBRATION, LOWER), df.normalize_raw(CALIBRATION, UPPER)
    report = df.validate_program(df.compile_program(anchor, df.ProgramSpec()), lower, upper, route)
    assert report["route_checked"]
    # The folded rest the arm fell to after the archived startups is refused.
    with pytest.raises(ValueError):
        route.check_observation(df.normalize_raw(CALIBRATION, (2043, 933, 3060, 940, 3560, 2045)))


# --- authority and the single powered attempt ------------------------------


def probes(raw, goal, torque):
    rows = []
    for servo_id, (position, target, bit) in enumerate(zip(raw, goal, torque, strict=True), 1):
        telemetry, runtime = [0] * 15, [0] * 10
        runtime[0] = bit
        telemetry[:2] = position & 255, position >> 8
        runtime[2:4] = target & 255, target >> 8
        ok = {"complete": True, "communication_result": 0, "device_error": 0}
        rows.append({"id": servo_id, "model_number": 777, "communication_result": 0, "device_error": 0,
                     "registers": {"torque_enable": {"data": [bit], **ok},
                                   "present_telemetry": {"data": telemetry, **ok},
                                   "runtime_configuration": {"data": runtime, **ok}}})
    return {"probes": rows, "port_closed": True, "register_writes_sent": 0, "motion_commands_sent": 0}


def test_passive_read_decodes_position_goal_and_torque():
    report = df.read_follower_passive("port", inspect=lambda *_, **__: probes(PARK, STALE, (0,) * 6))
    assert report["raw"] == list(PARK) and report["retained_goal_raw"] == list(STALE)
    assert report["all_six_torque_off"]
    powered = df.read_follower_passive("port", inspect=lambda *_, **__: probes(PARK, STALE, (0, 0, 1, 0, 0, 0)))
    assert not powered["all_six_torque_off"]
    changed = probes(PARK, STALE, (0,) * 6)
    changed["probes"][2]["registers"]["runtime_configuration"]["data"][0] = 1
    with pytest.raises(PhysicalGatewayError, match="Torque changed.*ID 3"):
        df.read_follower_passive("port", inspect=lambda *_, **__: changed)
    broken = probes(PARK, STALE, (0,) * 6)
    broken["probes"][3]["registers"]["torque_enable"]["complete"] = False
    with pytest.raises(PhysicalGatewayError, match="ID 4"):
        df.read_follower_passive("port", inspect=lambda *_, **__: broken)


def test_preview_reports_alignment_and_clearance_separately(tmp_path, monkeypatch):
    from sim2claw import sync_route

    path = tmp_path / "profile.json"
    path.write_text(json.dumps(CALIBRATION))
    profile = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(sync_route, "MEASURED_FOLLOWER_PROFILE", profile)
    report = df.read_follower_passive("fixture", inspect=lambda *_, **__: probes(PARK, NEARBY, (0,) * 6))
    preview = df.preview_power_transition(report, profile, path)
    assert preview["alignment"]["issue"] is None and preview["route"]["samples"] >= 2
    assert preview["rest_geometry"]["samples"] >= 2 and preview["rest_geometry_issue"] is None
    assert preview["hardware_authority"] is False
    conflict = df.preview_power_transition(dict(report, profile_sha256="different"), profile, path)
    assert conflict["route"] is None and "profile" in conflict["rest_geometry_issue"]
    folded = [2043, 933, 3060, 940, 3560, 2045]
    toward_fold = df.preview_power_transition(dict(report, retained_goal_raw=folded), profile, path)
    assert toward_fold["rest_geometry"] and toward_fold["route_issue"]
    report["raw"] = folded
    preview = df.preview_power_transition(report, profile, path)
    assert preview["alignment"]["state"] == "goal_mismatch" and preview["route_issue"]
    assert preview["rest_geometry"] is None and preview["rest_geometry_issue"] == preview["route_issue"]
    path.write_text("{}")
    assert "profile" in df.preview_power_transition(report, profile, path)["route_issue"]


def authorize(directory, bound, *, confirmed, reviewed=None, **overrides):
    review = {"approved": True, "scope": df.SCOPE, "bindings": bound, "reviewer": "fixture",
              "decision_id": "fixture-1", "reviewed_utc": (reviewed or confirmed - timedelta(minutes=5)).isoformat()}
    body = json.dumps(review).encode()
    (directory / "independent-review.json").write_bytes(body)
    (directory / "authorized-review.sha256").write_text(sha256(body).hexdigest())
    operator = {"scope": df.SCOPE, "approved_review_sha256": sha256(body).hexdigest(),
                "confirmed_utc": confirmed.isoformat(), "confirmation_source": "fixture",
                "at_working_independent_supply_switch": True, "hands_and_cables_clear": True,
                "arm_motion_and_release_corridor_clear": True, "jaws_empty": True, **overrides}
    (directory / "operator-confirmation.json").write_text(json.dumps(operator))


def test_authority_requires_bound_review_and_unexpired_confirmation(tmp_path):
    bound = df.bindings(list(PARK), df.ProgramSpec(), PROFILE)
    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    with pytest.raises(PhysicalGatewayError, match="missing"):
        df.read_authority(tmp_path, bound, now=now)
    authorize(tmp_path, bound, confirmed=now - timedelta(seconds=59))
    assert set(df.read_authority(tmp_path, bound, now=now)) == {"review_sha256", "operator_sha256"}
    with pytest.raises(PhysicalGatewayError, match="expired"):
        df.read_authority(tmp_path, bound, now=now + timedelta(seconds=2))
    moved = df.bindings([PARK[0], PARK[1] - 1, *PARK[2:]], df.ProgramSpec(), PROFILE)
    with pytest.raises(PhysicalGatewayError, match="does not bind"):
        df.read_authority(tmp_path, moved, now=now)
    authorize(tmp_path, bound, confirmed=now, at_working_independent_supply_switch=False)
    with pytest.raises(PhysicalGatewayError, match="cutoff"):
        df.read_authority(tmp_path, bound, now=now)
    authorize(tmp_path, bound, confirmed=now + timedelta(seconds=5))
    with pytest.raises(PhysicalGatewayError, match="inconsistent"):
        df.read_authority(tmp_path, bound, now=now)


class CaptureFixture:
    fail_after = None

    def __init__(self, _root, _gateway, notify):
        self.notify, self.rows = notify, []
        self.thread = threading.Thread(target=lambda: None)

    def sample(self, stamp, row):
        self.rows.append(row)
        if len(self.rows) == 1:
            self.notify("recording", "cameras ready")
        if len(self.rows) == self.fail_after:
            self.notify("idle", "Partial recording: camera disconnected", "bundle")

    def stop(self):
        self.notify("idle", "saved", "bundle")


class LostCamera(CaptureFixture):
    fail_after = 60


def attempt(tmp_path, monkeypatch, *, now, before=PARK, torque=(0,) * 6, capture=CaptureFixture,
            tracks=True):
    gateway, bus, _, _, clock = build(monkeypatch)
    bus.tracks = tracks
    # Production defaults captured the real clock when the module was imported.
    runner = df.run_digital_follower
    monkeypatch.setattr(df, "run_digital_follower",
                        lambda *a, **kw: runner(*a, clock=clock, sleep=clock.sleep, **kw))
    monkeypatch.setattr(df.time, "monotonic", clock)
    monkeypatch.setattr(df.time, "sleep", clock.sleep)
    made = []

    def factory():
        made.append(gateway)
        return gateway

    def passive(_port):
        raw = list(bus.state["Present_Position"].values()) if made else list(before)
        return df.read_follower_passive("port", inspect=lambda *_, **__: probes(
            raw, bus.state["Goal_Position"].values(), bus.state["Torque_Enable"].values() if made else torque))

    def call():
        return df.execute(tmp_path, list(PARK), df.ProgramSpec(), endpoint=lambda: ("port", PROFILE),
                          passive_read=passive, gateway_factory=factory, route_factory=lambda: ROUTE,
                          capture_factory=capture, now=now, root=tmp_path)

    return call, bus, made


def test_execute_runs_once_with_fresh_authority_and_verifies_all_off(tmp_path, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(tmp_path, df.bindings(list(PARK), df.ProgramSpec(), PROFILE), confirmed=confirmed)
    call, bus, made = attempt(tmp_path, monkeypatch, now=lambda: confirmed + timedelta(seconds=10))
    receipt = call()
    assert receipt["passed"] and receipt["independent_all_six_torque_off"]
    assert receipt["run"]["powered_tracking_seconds"] == 20.0 and receipt["final_minus_start_raw"] == [0] * 6
    assert receipt["camera_bundle"] == "bundle" and all_off(bus)
    # The consumed claim blocks a second attempt before any gateway exists.
    made.clear()
    with pytest.raises(FileExistsError):
        call()
    assert not made


def test_camera_loss_during_the_powered_run_stops_and_releases(tmp_path, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(tmp_path, df.bindings(list(PARK), df.ProgramSpec(), PROFILE), confirmed=confirmed)
    call, bus, _ = attempt(tmp_path, monkeypatch, now=lambda: confirmed, capture=LostCamera)
    receipt = call()
    run_result = receipt["run"]
    assert run_result["status"] == "fault" and "Camera recording stopped" in run_result["fault"]
    assert 0 < run_result["powered_tracking_seconds"] < 4.0
    assert not receipt["passed"] and receipt["released_and_verified_off"] and all_off(bus)


def test_execute_does_not_pass_a_flat_encoder_response(tmp_path, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(tmp_path, df.bindings(list(PARK), df.ProgramSpec(), PROFILE), confirmed=confirmed)
    call, bus, _ = attempt(tmp_path, monkeypatch, now=lambda: confirmed, tracks=False)
    receipt = call()
    assert not receipt["passed"] and not receipt["run"]["encoder_move_and_return_observed"]
    assert receipt["released_and_verified_off"] and all_off(bus)
    assert receipt["camera_motion_confirmation"] == "not evaluated by this runner"


@pytest.mark.parametrize("fault", ["expired", "expires_while_cameras_start", "moved", "torque_on"])
def test_execute_refusals_never_build_a_gateway(tmp_path, monkeypatch, fault):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(tmp_path, df.bindings(list(PARK), df.ProgramSpec(), PROFILE), confirmed=confirmed)
    ages = iter([30, 61] if fault == "expires_while_cameras_start" else [61 if fault == "expired" else 5] * 2)
    call, bus, made = attempt(
        tmp_path, monkeypatch, now=lambda: confirmed + timedelta(seconds=next(ages)),
        before=(PARK[0], PARK[1] - 2, *PARK[2:]) if fault == "moved" else PARK,
        torque=(0, 1, 0, 0, 0, 0) if fault == "torque_on" else (0,) * 6)
    with pytest.raises(PhysicalGatewayError, match="expired" if "expire" in fault else "No power was applied"):
        call()
    assert not made and not bus.log and not (tmp_path / "one-shot").exists()


@pytest.mark.parametrize("action", ["follow", "bad_joint", "bad_value", "timeout", "stop"])
def test_direct_agent_controller(monkeypatch, tmp_path, action):
    from sim2claw import agent_control as control

    gateway, bus, follower, leader, clock = build(monkeypatch, goal=PARK)
    monkeypatch.setattr(control, "make_digital_gateway", lambda: gateway)
    monkeypatch.setattr(control, "SyncRoute", lambda profile: ROUTE)
    monkeypatch.setattr(control, "ROOT", tmp_path)
    observed = []
    unblock = threading.Event()

    def callback(elapsed, measured):
        observed.append(measured["wrist_roll"])
        if action == "bad_joint":
            return {"missing": 1}
        if action == "bad_value":
            return {"gripper": float("nan")}
        if action == "timeout":
            unblock.wait(1)
        if action == "stop":
            return None
        return {"wrist_roll": observed[0] + 1.0}

    try:
        if action in {"bad_joint", "bad_value"}:
            with pytest.raises(ValueError):
                control.run_controller(callback, duration_s=0.25)
        elif action == "timeout":
            with pytest.raises(PhysicalGatewayError, match="timed out"):
                control.run_controller(callback, duration_s=0.25)
        else:
            count = control.run_controller(callback, duration_s=0.25)
            if action == "stop":
                assert count == 0
            else:
                assert count >= 3 and max(observed) > observed[0] + 0.8
    finally:
        unblock.set()
    assert not any(bus.state["Torque_Enable"].values()) and not bus.is_connected

@pytest.mark.parametrize("offset,allowed", [(6, True), (-6, True), (7, False), (-7, False)])
def test_direct_nearby_hold_uses_group_enable_without_a_goal_write(monkeypatch, offset, allowed):
    goals = list(PARK)
    goals[3] += offset
    gateway, bus, follower, _, _ = build(monkeypatch, goal=goals)
    bus.goal_write_energizes = ("shoulder_lift", "elbow_flex")
    try:
        if allowed:
            report = gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
            assert report["retained_goal_reused"] and report["digital_leader_seed_raw"] == goals
            assert all(bus.state["Torque_Enable"].values())
        else:
            with pytest.raises(PhysicalGatewayError, match="six counts"):
                gateway.arm_digital_leader(route=ROUTE, reuse_nearby_retained_goal=True)
            assert not any(entry.startswith("write") for entry in bus.log)
        assert not follower.commands
    finally:
        gateway.close()


def test_direct_trace_includes_rejected_observation_and_release(monkeypatch, tmp_path):
    from sim2claw import agent_control as control

    gateway, bus, _, _, _ = build(monkeypatch, goal=PARK)
    monkeypatch.setattr(control, "make_digital_gateway", lambda: gateway)
    monkeypatch.setattr(control, "SyncRoute", lambda profile: ROUTE)
    monkeypatch.setattr(control, "ROOT", tmp_path)
    trace = {}
    observed = []

    def reject_second_sample(elapsed, measured):
        observed.append(measured.copy())
        if len(observed) == 2:
            raise RuntimeError("hold failed")
        return {}

    with pytest.raises(RuntimeError, match="hold failed"):
        control.run_controller(reject_second_sample, duration_s=0.5, trace=trace)
    assert trace["last_callback"]["measured"] == observed[1]
    assert trace["last_completed_sample"]["follower_actual_position_degrees"] == list(observed[1].values())
    assert trace["release"]["all_off_sampled"] and all_off(bus)
    assert trace["release"]["before"] and trace["release"]["after"]
    json.dumps(trace, allow_nan=False)

@pytest.mark.parametrize("goals", [STALE, (2043, 1085, 2802, 1205, 3560, 2045)])
def test_digital_start_never_replaces_large_retained_offset(monkeypatch, goals):
    gateway, bus, follower, _, _ = build(monkeypatch, goal=goals)
    with pytest.raises(PhysicalGatewayError, match="six counts"):
        gateway.arm_digital_leader(route=ROUTE)
    assert not follower.commands and "write Torque_Enable=1" not in bus.log and all_off(bus)


def test_passive_goal_mismatch_does_not_consume_powered_attempt(tmp_path, monkeypatch):
    now = datetime(2026, 12, 5, 12, tzinfo=UTC)
    authorize(tmp_path, df.bindings(list(PARK), df.ProgramSpec(), PROFILE), confirmed=now)
    call, bus, made = attempt(tmp_path, monkeypatch, now=lambda: now)
    bus.state["Goal_Position"]["elbow_flex"] = PARK[2] - 72
    with pytest.raises(PhysicalGatewayError, match="72 counts") as fault:
        call()
    assert fault.value.details["state"] == "goal_mismatch"
    assert not made and not bus.log and not (tmp_path / "one-shot").exists()


@pytest.mark.parametrize("goal", [PARK, NEARBY])
def test_startup_timing_bounds_observation_gap_without_extra_writes(monkeypatch, goal):
    gateway, bus, follower, _, _ = build(monkeypatch, goal=goal)
    gateway.immediate_group_enable_after_goal = True
    try:
        report = gateway.arm_digital_leader(route=ROUTE)
        pre, trace = report["pre_enable"], report["arm_goal_readback"]
        times = [pre["last_passive_position_completed"]]
        assert "goal_call_started" not in pre and not follower.commands
        assert [p["phase"] for p in trace["phases"]] == ["retained_goal", "activation_readback"]
        readback = trace["phases"][-1]
        assert readback["phase"] == "activation_readback"
        times.extend([trace["enable_call_started"], trace["enable_call_completed"],
                      readback["position_read_started"], readback["position_read_completed"],
                      report["loaded_settle"][0]["read_started"]])
        assert times == sorted(times)
        assert bus.log == ["write Torque_Enable=1", "write Lock=1"]
    finally:
        gateway.close()


@pytest.mark.parametrize("fault", ["late_reply", "lost_reply", "pending_write", "moving"])
def test_passive_digital_start_refuses_uncertain_state_without_any_write(monkeypatch, fault):
    gateway, bus, follower, _, clock = build(monkeypatch, goal=PARK)
    diagnostic = gateway.read_motor_diagnostic_block
    read = bus.sync_read
    diagnostics_finished = False

    def inspect(joint):
        nonlocal diagnostics_finished
        row = diagnostic(joint)
        if joint == "gripper":
            diagnostics_finished = True
            if fault == "pending_write":
                row["async_write_flag"] = 1
            if fault == "moving":
                row["velocity_raw"] = 1
        return row

    def read_bank(register, **kwargs):
        if diagnostics_finished and register == "Present_Position":
            assert kwargs["num_retry"] == 0
            if fault == "lost_reply":
                raise ConnectionError("missing final reply")
            if fault == "late_reply":
                clock.sleep(0.11)
        return read(register, **kwargs)

    monkeypatch.setattr(gateway, "read_motor_diagnostic_block", inspect)
    monkeypatch.setattr(bus, "sync_read", read_bank)
    message = {
        "late_reply": "Stale or invalid startup observation",
        "lost_reply": "missing final reply",
        "pending_write": "gripper has a pending registered write",
        "moving": "gripper is moving before enable",
    }[fault]
    with pytest.raises(PhysicalGatewayError, match=message) as fault_info:
        gateway.arm_digital_leader(route=ROUTE)
    assert fault_info.value.details["activation_attempted"] is False
    assert not bus.log and not follower.commands and all_off(bus)


@pytest.mark.parametrize("fault", ["partial", "send_uncertain", "off_reply_lost", "group_off_lost"])
def test_digital_activation_fault_sends_off_next_and_reports_verification(monkeypatch, fault):
    gateway, bus, follower, _, _ = build(monkeypatch, goal=PARK)
    write, read = bus.sync_write, bus.sync_read
    operations = []

    def write_bank(register, value, **kwargs):
        operations.append((register, value))
        assert kwargs["num_retry"] == 0
        if (register, value) == ("Torque_Enable", 1):
            bus.state[register] = bank((1, 1, 0, 0, 0, 0))
            if fault == "send_uncertain":
                raise ConnectionError("enable send outcome unknown")
        elif (register, value) == ("Torque_Enable", 0) and fault == "group_off_lost":
            raise ConnectionError("group off send failed")
        else:
            return write(register, value, **kwargs)

    def read_bank(register, **kwargs):
        operations.append((register, "read"))
        if fault == "off_reply_lost" and ("Torque_Enable", 0) in operations:
            raise ConnectionError("off readback missing")
        return read(register, **kwargs)

    monkeypatch.setattr(bus, "sync_write", write_bank)
    monkeypatch.setattr(bus, "sync_read", read_bank)
    with pytest.raises(PhysicalGatewayError) as failed:
        gateway.arm_digital_leader(route=ROUTE)
    enable = ("Torque_Enable", 1)
    assert operations.count(enable) == 1
    abort = operations[operations.index(enable) + 1:]
    expected_reads = [] if fault == "send_uncertain" else [("Torque_Enable", "read")]
    assert abort == [*expected_reads, ("Torque_Enable", 0), ("Torque_Enable", "read")]
    release = failed.value.details["startup_abort_release"]
    assert release["all_off_verified"] is (fault != "off_reply_lost")
    assert ("verification_error" in release) is (fault == "off_reply_lost")
    assert ("group_off_error" in release) is (fault == "group_off_lost")
    assert all_off(bus) and not follower.commands


@pytest.mark.parametrize("fault", ["stale_activation", "stale_settle", "lost_settle", "changed_goal"])
def test_digital_start_rejects_stale_or_changed_loaded_evidence(monkeypatch, fault):
    gateway, bus, follower, _, clock = build(monkeypatch, goal=PARK)
    read = bus.sync_read

    def read_bank(register, **kwargs):
        powered = all(bus.state["Torque_Enable"].values())
        locked = all(bus.state["Lock"].values())
        if powered and not locked and fault == "stale_activation" and register == "Present_Position":
            clock.sleep(0.11)
        if powered and locked:
            if register == "Present_Position" and fault == "stale_settle":
                clock.sleep(0.11)
            if register == "Present_Position" and fault == "lost_settle":
                raise ConnectionError("settle reply lost")
            if register == "Goal_Position" and fault == "changed_goal":
                bus.state[register]["elbow_flex"] += 1
        return read(register, **kwargs)

    monkeypatch.setattr(bus, "sync_read", read_bank)
    message = {
        "stale_activation": "Stale or invalid startup observation during activation_readback",
        "stale_settle": "Stale or invalid startup observation during loaded settle",
        "lost_settle": "settle reply lost",
        "changed_goal": "retained goals changed during the loaded settle",
    }[fault]
    with pytest.raises(PhysicalGatewayError, match=message) as failed:
        gateway.arm_digital_leader(route=ROUTE)
    assert failed.value.details["startup_abort_release"]["all_off_verified"]
    assert bus.log.count("write Torque_Enable=1") == 1
    assert not follower.commands and all_off(bus)
