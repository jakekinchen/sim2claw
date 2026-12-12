"""Offline fixtures only: a fake six-servo bus and an artificial clock. No serial, camera or power."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import time
from types import SimpleNamespace

import pytest

from sim2claw import id5_digital_follow as trial
from sim2claw.digital_follower import DIGITAL_LEADER_PORT, DIGITAL_LEADER_SHA256, DigitalLeader
from sim2claw.physical_gateway import (
    GatewayIdentity,
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
    single_axis_frame_allowed,
)

LOWER = (721, 922, 875, 933, 0, 2023)
UPPER = (3448, 3325, 3070, 3266, 4095, 3497)
ADDRESS = {"Torque_Enable": (40, 1), "Acceleration": (41, 1), "Goal_Position": (42, 2),
           "Torque_Limit": (48, 2), "Lock": (55, 1)}
WRIST = trial.INDEX


def bank(values):
    return dict(zip(ROBOT_JOINTS, (int(v) for v in values), strict=True))


def frame(servo_id, instruction, *params):
    return [255, 255, servo_id, len(params) + 2, instruction, *params, 0]


class ServoBus:
    """Raw registers for six servos. The wrist stops six counts short of a goal, as measured."""

    def __init__(self):
        zero = (0,) * 6
        self.state = {
            "Torque_Enable": bank(zero), "Goal_Position": bank(trial.GOALS),
            "Present_Position": bank(trial.ANCHOR), "Lock": bank(zero), "Operating_Mode": bank(zero),
            "Acceleration": bank(zero), "Goal_Time": bank(zero), "Goal_Velocity": bank(zero),
            "Torque_Limit": bank(trial.CAPS), "Max_Torque_Limit": bank((1000,) * 6),
            "Status": bank(zero), "Moving": bank(zero),
        }
        self.motors = {joint: SimpleNamespace(id=i) for i, joint in enumerate(ROBOT_JOINTS, 1)}
        self.is_connected = False
        self.sent = []
        self.deadband = 6
        self.goal_write_energizes = True
        self.fail_release = 0
        self.disconnect_on_failure = False
        self.release_jump = 0
        self.on_goal = None
        self.reappear = None
        self.pending = 0
        self.duty_scale = 6
        self.port_handler = SimpleNamespace(
            writePort=self.transmit, is_using=False,
            ser=SimpleNamespace(fileno=lambda: 3, reset_input_buffer=lambda: None))
        self.packet_handler = SimpleNamespace(readTxRx=self.read_block)

    def transmit(self, packet):
        self.sent.append(list(packet))
        return len(packet)

    def connect(self):
        self.is_connected = True

    def disconnect(self, _disable=True):
        self.is_connected = False

    def wrist_error(self):
        return self.state["Goal_Position"]["wrist_roll"] - self.state["Present_Position"]["wrist_roll"]

    def step(self):
        """One servo tick: the powered wrist creeps toward its goal until friction holds it."""
        error = self.wrist_error()
        if self.state["Torque_Enable"]["wrist_roll"] and abs(error) > self.deadband:
            self.state["Present_Position"]["wrist_roll"] += max(-2, min(2, error))

    def read_block(self, _port, servo_id, address, length):
        assert (address, length) == (56, 15)
        joint = ROBOT_JOINTS[servo_id - 1]
        position = self.state["Present_Position"][joint]
        data = [0] * 15
        data[0], data[1], data[6], data[7], data[8] = position & 255, position >> 8, 121, 30, self.pending
        target = self.state["Goal_Position"][joint] if self.state["Torque_Enable"][joint] else position
        data[11], data[12] = target & 255, target >> 8
        if joint == "wrist_roll" and self.state["Torque_Enable"][joint]:
            duty = min(self.state["Torque_Limit"][joint], abs(self.wrist_error()) * self.duty_scale)
            data[4], data[5] = duty & 255, duty >> 8
        return data, 0, 0

    def sync_read(self, register, *, normalize=False, num_retry=0):
        assert not normalize
        if register == "Torque_Enable":
            self.step()
            if self.reappear is not None and self.sent[-1][2:6] == [5, 4, 3, 40]:
                self.reappear -= 1
                if self.reappear == 0:
                    self.state["Torque_Enable"]["elbow_flex"] = 1
        return dict(self.state[register])

    def read(self, register, joint, *, normalize=False, num_retry=0):
        return self.state[register][joint]

    def write(self, register, joint, value, *, normalize=False, num_retry=0):
        if self.port_handler.is_using:
            raise ConnectionError("[TxRxResult] Port is in use!")
        address, size = ADDRESS[register]
        self.port_handler.writePort(frame(self.motors[joint].id, 3, address, *int(value).to_bytes(size, "little")))
        if register == "Torque_Enable" and value == 0 and self.state["Torque_Enable"][joint]:
            if self.fail_release:
                self.fail_release -= 1
                self.is_connected = not self.disconnect_on_failure
                raise ConnectionError("mock USB loss")
            self.state["Present_Position"][joint] += self.release_jump
        self.state[register][joint] = int(value)
        if register == "Goal_Position" and self.goal_write_energizes:
            self.state["Torque_Enable"][joint] = 1
        if register == "Goal_Position" and self.on_goal:
            self.on_goal()

    def sync_write(self, register, value, *, normalize=False, num_retry=0):
        address, size = ADDRESS[register]
        self.port_handler.writePort(frame(0xFE, 0x83, address, size, 1, int(value) & 255))
        self.state[register] = bank((value,) * 6)

    def disable_torque(self, motors=None, *, num_retry=0):
        for joint in ([motors] if isinstance(motors, str) else list(ROBOT_JOINTS)):
            self.write("Torque_Enable", joint, 0)
            self.write("Lock", joint, 0)


class Clock:
    def __init__(self):
        self.now = 500.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def build(monkeypatch):
    import fcntl

    monkeypatch.setattr(fcntl, "ioctl", lambda *_: None)
    bus, clock = ServoBus(), Clock()
    follower = SimpleNamespace(
        bus=bus, is_calibrated=True,
        calibration={joint: SimpleNamespace(id=i, drive_mode=0, range_min=lo, range_max=hi)
                     for i, (joint, lo, hi) in enumerate(zip(ROBOT_JOINTS, LOWER, UPPER, strict=True), 1)})
    gateway = SO101PhysicalGateway(
        GatewayIdentity(DIGITAL_LEADER_PORT, "fake-follower", DIGITAL_LEADER_SHA256, trial.PROFILE),
        device_factory=lambda _: (DigitalLeader(), follower), sleep=clock.sleep, clock=clock,
        configure_devices=False, require_initial_follower_torque_off=True, exclusive_bus=True,
        verify_arm_goal_readback=True)
    return gateway, bus, clock


CAMERAS = {name: 1.0 for name in trial.CAMERA_IDS}


def follow(gateway, **options):
    request = dict(start_raw=list(trial.ANCHOR), retained_goals_raw=list(trial.GOALS),
                   original_caps=list(trial.CAPS), cap=trial.CAP, corridor_raw=trial.CORRIDOR,
                   tracking_limit_counts=trial.TRACKING_LIMIT_COUNTS, period_seconds=trial.PERIOD_SECONDS,
                   clearance_guard=lambda: dict(CAMERAS))
    targets = options.pop("targets", None) or trial.frozen_targets()
    request.update(options)
    return gateway.follow_single_axis(trial.JOINT, targets, **request)


def writes(bus, address=None):
    rows = [(f[2], f[5], int.from_bytes(bytes(f[6:-1]), "little")) for f in bus.sent if f[4] == 3]
    return [row for row in rows if address is None or row[1] == address]


def stopped_and_restored(bus):
    return (not any(bus.state["Torque_Enable"].values()) and not bus.is_connected
            and tuple(bus.state["Torque_Limit"].values()) == trial.CAPS)


def test_frozen_plan_fits_the_reviewed_corridor():
    targets = trial.frozen_targets()
    plan = trial.describe()
    assert len(targets) == 201 and plan["duration_seconds"] == pytest.approx(20.0)
    assert plan["largest_step_counts"] == 1 and plan["goal_writes_expected"] == 68
    assert trial.CORRIDOR[0] < min(targets) == trial.REVERSE and max(targets) == trial.OUT < trial.CORRIDOR[1]
    assert targets[0] == trial.ANCHOR[WRIST] and targets[-1] == trial.GOALS[WRIST]
    bands = sorted([trial.REVERSE_BAND, trial.RETURN_BAND, trial.OUT_BAND])
    assert all(a[1] < b[0] for a, b in zip(bands, bands[1:]))
    assert all(trial.CORRIDOR[0] <= low <= high <= trial.CORRIDOR[1] for low, high in bands)
    assert trial.CAP == 50 and trial.LIMITED == (1000, 1000, 1000, 1000, 50, 500)


def test_transport_allowlist():
    goals, caps = {3560, 3574}, {50, 1000}
    ok = lambda f: single_axis_frame_allowed(f, 5, goals, caps)  # noqa: E731
    assert ok(frame(5, 3, 42, *(3574).to_bytes(2, "little"))) and ok(frame(5, 3, 40, 1))
    assert ok(frame(5, 3, 48, 50, 0)) and ok(frame(2, 3, 40, 0)) and ok(frame(3, 3, 55, 0))
    assert ok(frame(2, 2, 56, 15)) and ok(frame(0xFE, 0x82, 40, 1, 1, 2, 3)) and ok(frame(4, 1))
    for refused in (
        frame(5, 3, 42, *(3575).to_bytes(2, "little")),   # goal outside the frozen list
        frame(2, 3, 42, *(3574).to_bytes(2, "little")),   # goal to a peer
        frame(2, 3, 40, 1), frame(5, 3, 48, 100, 0),      # peer enable, unreviewed limit
        frame(5, 3, 55, 1), frame(5, 3, 41, 0),           # lock, another register
        frame(0xFE, 0x83, 42, 2, 5, 0, 14), frame(0xFE, 3, 40, 1),  # group and broadcast writes
        frame(5, 4, 42, 0, 14), frame(0xFE, 5), [255, 255, 5],      # staged write, action, malformed
    ):
        assert not ok(refused)


def test_wrist_follows_out_reverse_and_return_with_five_peers_off(monkeypatch):
    gateway, bus, clock = build(monkeypatch)
    after_connect = len(bus.sent)
    action = follow(gateway, activation_gate=lambda: {"authority_fresh": True})
    assert action["status"] == "completed" and not action["errors"] and action["rejected_frames"] == 0
    assert len(action["samples"]) == 201 and action["goal_writes"] == 68 and action["explicit_enable_writes"] == 0
    assert all(row["torque"] == [0, 0, 0, 0, 1, 0] for row in action["samples"])
    assert all(row["raw"][:4] == list(trial.ANCHOR[:4]) and row["raw"][5] == trial.ANCHOR[5]
               for row in action["samples"])
    result = trial.evaluate(action)
    assert {k: v["measured"] for k, v in result["plateaus"].items()} == {"out": 3569, "reverse": 3551, "return": 3561, "restore": 3561}
    assert result["out_reverse_return_observed"] and result["peak_abs_peer_travel_counts"] == 0
    assert result["peak_abs_wrist_duty_raw"] <= 50 and result["nominal_powered_seconds"] == pytest.approx(20.0)
    assert result["host_monotonic_powered_seconds"] == pytest.approx(20.0, abs=0.2)
    assert [check["first_target"] for check in action["phase_checks"]] == [3562, 3573, 3547, 3565]
    assert action["cameras_at_activation"] == CAMERAS and action["activation_gate"] == {"authority_fresh": True}
    # Every packet after connection: nothing but the wrist's goal, limit and off, plus all-off at close.
    session = [(f[2], f[5], int.from_bytes(bytes(f[6:-1]), "little")) for f in bus.sent[after_connect:]]
    assert all(servo == 5 or (address in (40, 55) and value == 0) for servo, address, value in session)
    assert [row for row in session if row[1] == 48] == [(5, 48, 50), (5, 48, 1000)]
    assert {value for _, address, value in session if address == 42} == set(trial.frozen_targets())
    assert not any(f[2] == 0xFE for f in bus.sent)
    release = action["release"]
    assert release["immediate_all_off"] and release["all_off_sampled"] and len(release["after"]) == 20
    assert release["masks_after_release"] == [[0] * 6] and "panic_announced" not in release
    assert release["stopped_after_restore"]["caps"] == list(trial.CAPS)
    assert all(set(row["cameras"]) == trial.CAMERA_IDS and row["speed"][WRIST] == 0
               for row in action["samples"][-5:])
    assert action["cap_restore"]["readback"] == 1000 and stopped_and_restored(bus)
    assert bus.state["Goal_Position"] == bank(trial.GOALS)  # the retained goals end as they were found


def test_explicit_enable_is_one_unicast_when_the_goal_does_not_energize(monkeypatch):
    gateway, bus, _ = build(monkeypatch)
    bus.goal_write_energizes = False
    action = follow(gateway)
    assert action["status"] == "completed" and action["explicit_enable_writes"] == 1
    assert writes(bus, 40).count((5, 40, 1)) == 1 and stopped_and_restored(bus)


def test_stuck_wrist_is_a_fault_and_never_a_tracking_result(monkeypatch):
    gateway, bus, _ = build(monkeypatch)
    bus.deadband = 99
    action = follow(gateway)
    result = trial.evaluate(action)
    assert action["status"] == "fault" and "stopped tracking" in action["errors"][0]
    assert not result["out_reverse_return_observed"] and result["plateaus"]["out"] is None
    assert stopped_and_restored(bus)


def test_completed_schedule_outside_a_band_is_not_passed():
    rows = []
    for tick, target in enumerate(trial.frozen_targets()):
        measured = {trial.OUT: 3568, trial.REVERSE: 3552}.get(target, 3560)
        if tick > 140:
            measured = 3553  # the wrist never came back to the anchor band
        rows.append({"t": tick / 10, "target": target, "torque": [0, 0, 0, 0, 1, 0],
                     "raw": [*trial.ANCHOR[:4], measured, trial.ANCHOR[5]], "load": [0] * 6,
                     "speed": [0] * 6, "effective_target": [0, 0, 0, 0, target, 0], "host_end_s": tick / 10,
                     "cameras": dict(CAMERAS)})
    result = trial.evaluate({"status": "completed", "samples": rows})
    assert result["reached"] == {"out": True, "reverse": True, "return": False, "restore": False}
    # Reaching the compensated return alone cannot pass a failed final stored-goal hold.
    valid_return = [dict(r, raw=[*trial.ANCHOR[:4], trial.ANCHOR[WRIST], trial.ANCHOR[5]])
                    if 14 < r["t"] <= 18 else r for r in rows]
    restored = trial.evaluate({"status": "completed", "samples": valid_return})
    assert restored["reached"]["return"] and not restored["reached"]["restore"]
    assert not restored["out_reverse_return_observed"]
    for change in ({"speed": [0, 0, 0, 0, 3, 0]}, {"effective_target": [0] * 6}, {"cameras": {"one": 1.0}}):
        moving = [dict(row, **change) if row["target"] == trial.OUT else row for row in rows]
        assert trial.evaluate({"status": "completed", "samples": moving})["reached"]["out"] is False
    assert not result["out_reverse_return_observed"]
    assert not trial.evaluate({"status": "fault", "samples": rows[:60]})["out_reverse_return_observed"]


@pytest.mark.parametrize("fault", ["peer_torque", "peer_moves", "duty", "stale_camera", "corridor"])
def test_mid_run_faults_release_the_wrist_first(monkeypatch, fault):
    gateway, bus, clock = build(monkeypatch)
    cameras = {"stale": False}

    def disturb(row):
        if row["t"] < 3.0:
            return
        if fault == "peer_torque":
            bus.state["Torque_Enable"]["elbow_flex"] = 1
        elif fault == "peer_moves":
            bus.state["Present_Position"]["shoulder_lift"] -= 2
        elif fault == "duty":
            bus.state["Torque_Limit"]["wrist_roll"], bus.duty_scale = 1000, 60
        elif fault == "stale_camera":
            cameras["stale"] = True
        elif fault == "corridor":
            bus.state["Present_Position"]["wrist_roll"], bus.deadband = trial.CORRIDOR[1] + 1, 99

    def guard():
        if cameras["stale"]:
            raise PhysicalGatewayError("A reviewed camera has no fresh frame.")
        return dict(CAMERAS)

    action = follow(gateway, on_sample=disturb, clearance_guard=guard)
    assert action["status"] == "fault" and 3.0 <= action["samples"][-1]["t"] <= 3.2
    session = writes(bus)
    last_goal = max(i for i, row in enumerate(session) if row[1] == 42)
    assert session[last_goal + 1] == (5, 40, 0)  # the first write after the last goal turns the wrist off
    assert not any(bus.state["Torque_Enable"].values()) and not bus.is_connected
    if fault == "peer_torque":
        assert action["release"]["masks_after_release"] == [[0, 0, 1, 0, 0, 0], [0] * 6]
        assert action["defensive_peer_writes"]["all_release_after_unexpected_mask"]
        assert action["release"]["immediate_all_off"]
    if fault == "stale_camera":
        assert any("release: cameras" in error for error in action["errors"])


def test_refused_packet_and_busy_port_do_not_block_the_release(monkeypatch):
    gateway, bus, _ = build(monkeypatch)

    def stray_group_command(row):
        if row["t"] >= 2.5:
            bus.port_handler.is_using = True  # what the SDK leaves behind on an aborted call
            bus.sync_write("Goal_Position", 3000)

    action = follow(gateway, on_sample=stray_group_command)
    assert action["status"] == "fault" and action["rejected_frames"] == 1
    assert "Transport refused" in action["errors"][0]
    assert not any(f[2] == 0xFE for f in bus.sent) and bus.state["Goal_Position"]["elbow_flex"] == trial.GOALS[2]
    assert action["release"]["immediate_all_off"] and stopped_and_restored(bus)


@pytest.mark.parametrize("disconnects", [False, True])
def test_unverified_release_tells_the_operator_at_once(monkeypatch, disconnects):
    gateway, bus, _ = build(monkeypatch)
    bus.fail_release, bus.disconnect_on_failure = 99, disconnects
    heard = []
    action = follow(gateway, panic=lambda message: heard.append((message, len(writes(bus, 40)))))
    release = action["release"]
    assert [message for message, _ in heard] == [
        "Wrist-roll release is unverified. Operator: use the independent supply cutoff now."]
    assert release["panic_announced"] and not release["immediate_all_off"] and not release["fallback_all_off"]
    # The operator hears before the second attempt, the cameras, the post samples and close.
    off_attempts = [row for row in writes(bus, 40) if row == (5, 40, 0)]
    assert heard[0][1] == [i for i, row in enumerate(writes(bus, 40)) if row == (5, 40, 0)][1] + 1
    assert len(off_attempts) >= 3 and "cameras_after_release" not in release
    assert release["after"] == [] and "reappeared_call_started" not in release
    assert not release["all_off_sampled"] and "cap_restore" not in action
    assert any(error.startswith("release priority:") for error in action["errors"])
    assert any(error.startswith("release fallback:") for error in action["errors"])


def test_one_failed_release_write_is_followed_by_a_bounded_wrist_first_fallback(monkeypatch):
    gateway, bus, _ = build(monkeypatch)
    bus.fail_release = 1
    heard = []
    action = follow(gateway, panic=heard.append)
    release = action["release"]
    assert len(heard) == 1 and release["panic_announced"] and release["fallback_all_off"]
    assert not release["immediate_all_off"] and release["all_off_sampled"] and action["errors"]
    assert stopped_and_restored(bus)


def test_release_path_outside_the_corridor_is_an_error(monkeypatch):
    gateway, bus, _ = build(monkeypatch)
    bus.release_jump = 20
    action = follow(gateway)
    assert action["status"] == "completed" and not action["release"]["trajectory_in_corridor_and_peers_still"]
    assert any("left its reviewed band" in error for error in action["errors"]) and stopped_and_restored(bus)


def test_limit_or_mask_change_is_caught_before_the_next_goal(monkeypatch):
    gateway, bus, _ = build(monkeypatch)

    def raise_limit(row):
        if row["t"] >= 2.5:
            bus.state["Torque_Limit"]["wrist_roll"] = 1000

    action = follow(gateway, on_sample=raise_limit)
    goals = [row for row in writes(bus, 42)]
    assert action["status"] == "fault" and "before a goal write" in action["errors"][0]
    assert len(goals) == action["goal_writes"] and action["samples"][-1]["target"] == goals[-1][2]


def test_owned_bus_must_be_the_reviewed_sdk_class(monkeypatch):
    gateway, bus, _ = build(monkeypatch)
    with pytest.raises(PhysicalGatewayError, match="not the reviewed SDK"):
        trial.check_bus(bus, "port")
    action = follow(gateway, bus_check=lambda owned: trial.check_bus(owned, "port"))
    assert action["status"] == "refused_before_power" and not writes(bus, 42) and not writes(bus, 48)
    assert set(trial.sdk_sha256()) == set(trial.SDK_MODULES)


@pytest.mark.parametrize("fault", ["gate", "cameras", "moved", "goal", "cap", "pending", "ids", "mode"])
def test_refusals_before_power_send_no_goal_and_no_enable(monkeypatch, fault):
    gateway, bus, _ = build(monkeypatch)
    options = {}
    if fault == "gate":
        def expired():
            raise PhysicalGatewayError("Authority changed or expired before the first write.")
        options["activation_gate"] = expired
    if fault == "cameras":
        def dark():
            raise PhysicalGatewayError("A reviewed camera has no fresh frame.")
        options["clearance_guard"] = dark
    if fault == "moved":
        bus.state["Present_Position"]["wrist_roll"] += 1
    if fault == "goal":
        bus.state["Goal_Position"]["elbow_flex"] += 1
    if fault == "cap":
        bus.state["Torque_Limit"]["gripper"] = 1000
    if fault == "pending":
        bus.pending = 1
    if fault == "ids":
        gateway.follower.calibration["elbow_flex"].id = 4
    if fault == "mode":
        bus.state["Acceleration"]["wrist_roll"] = 20
    action = follow(gateway, **options)
    assert action["status"] == "refused_before_power" and not action["samples"] and action["goal_writes"] == 0
    assert not writes(bus, 42) and (5, 40, 1) not in writes(bus, 40)
    assert "first_write_host_s" not in action and not any(bus.state["Torque_Enable"].values())
    assert tuple(bus.state["Torque_Limit"].values())[WRIST] == 1000 and not bus.is_connected
    if fault in ("cameras", "moved", "goal", "cap", "pending", "ids", "mode"):
        assert not writes(bus, 48)  # not even the output limit was staged


@pytest.mark.parametrize("change", [
    {"cap": 100}, {"cap": 60}, {"tracking_limit_counts": 13}, {"corridor_raw": (3550, 3578)},
    {"targets": [3560, 3563, 3560]}, {"targets": [3560, 3559]}, {"period_seconds": 0.5},
    {"clearance_guard": None},
])
def test_requests_outside_the_reviewed_form_never_connect(monkeypatch, change):
    gateway, bus, _ = build(monkeypatch)
    with pytest.raises(PhysicalGatewayError, match="outside its reviewed form"):
        follow(gateway, **change)
    with pytest.raises(PhysicalGatewayError, match="outside its reviewed form"):
        gateway.follow_single_axis("elbow_flex", trial.frozen_targets(), start_raw=list(trial.ANCHOR),
                                   retained_goals_raw=list(trial.GOALS), original_caps=list(trial.CAPS), cap=50,
                                   corridor_raw=trial.CORRIDOR, tracking_limit_counts=12, period_seconds=0.1,
                                   clearance_guard=dict)
    assert not bus.sent and not bus.is_connected


@pytest.mark.parametrize("change", ["limit", "peer_moved", "goal"])
def test_explicit_enable_is_refused_unless_the_stopped_bank_is_still_as_staged(monkeypatch, change):
    gateway, bus, _ = build(monkeypatch)
    bus.goal_write_energizes = False

    def disturb():
        if change == "limit":
            bus.state["Torque_Limit"]["wrist_roll"] = 1000
        elif change == "peer_moved":
            bus.state["Present_Position"]["elbow_flex"] += 2
        else:
            bus.state["Goal_Position"]["wrist_roll"] = 3570

    bus.on_goal = disturb
    action = follow(gateway)
    assert action["status"] == "fault" and action["explicit_enable_writes"] == 0 and not action["samples"]
    assert (5, 40, 1) not in writes(bus, 40) and not any(bus.state["Torque_Enable"].values())


def test_torque_reappearing_after_release_alerts_releases_and_fails(monkeypatch):
    gateway, bus, _ = build(monkeypatch)
    heard = []

    def arm_reappearance(row):
        if row["t"] >= 19.95:
            bus.reappear = 4

    action = follow(gateway, on_sample=arm_reappearance, panic=heard.append)
    release = action["release"]
    assert heard == ["Follower torque is on after release. Operator: use the independent supply cutoff now."]
    assert release["immediate_all_off"] and not release["all_off_sampled"] and release["reappeared_all_off"]
    assert any("torque on after release" in error for error in action["errors"]) and "cap_restore" not in action
    assert not any(bus.state["Torque_Enable"].values())


def test_blocked_serial_write_ends_within_one_tick_deadline_and_restores_the_timer(monkeypatch):
    import signal

    gateway, bus, _ = build(monkeypatch)
    handler = signal.getsignal(signal.SIGALRM)
    count = {"goals": 0}

    def block():
        count["goals"] += 1
        if count["goals"] == 5:
            time.sleep(5)  # serial write_timeout is None: a stalled write never returns by itself

    bus.on_goal = block
    began = time.monotonic()
    action = follow(gateway)
    assert time.monotonic() - began < 1.5
    assert action["status"] == "fault" and action["errors"][0].startswith("TimeoutError")
    assert action["goal_writes"] == 5 and action["release"]["immediate_all_off"] and stopped_and_restored(bus)
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0) and signal.getsignal(signal.SIGALRM) is handler


# --- evidence, authority and the single live attempt ------------------------


def test_corridor_evidence_must_be_the_pinned_file_with_unchanged_sources(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    stopped = {"raw": list(trial.ANCHOR), "goals": list(trial.GOALS), "caps": list(trial.CAPS),
               "all_six_torque_off": True, "register_writes_sent": 0}
    baseline.write_text(json.dumps({"profile_sha256": trial.PROFILE,
                                    "samples": [{"stopped": True, "parsed": stopped}] * 26}))
    result = {"all_passed": True, "failure_count": 0, "geometry_only": True, "anchor_raw": list(trial.ANCHOR),
              "retained_goals_raw": list(trial.GOALS), "roll_corridor_raw": list(trial.CORRIDOR),
              "peer_noise_counts_each": 1, "calibration_sha256": trial.PROFILE, "tested_states": 8991,
              "source_sha256_by_path_relative_to_repo": {"baseline.json": trial.digest(baseline)}}
    corridor = tmp_path / "corridor.json"
    corridor.write_text(json.dumps(result))
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setattr(trial, "BASELINE", baseline)
    monkeypatch.setattr(trial, "CORRIDOR_RESULT", corridor)
    with pytest.raises(PhysicalGatewayError, match="not the reviewed file"):
        trial.verify_corridor_evidence()
    monkeypatch.setattr(trial, "CORRIDOR_RESULT_SHA256", trial.digest(corridor))
    assert trial.verify_corridor_evidence()["tested_states"] == 8991
    baseline.write_text(baseline.read_text() + " ")
    with pytest.raises(PhysicalGatewayError, match="corridor source changed"):
        trial.verify_corridor_evidence()
    narrower = dict(result, roll_corridor_raw=[3548, 3572])
    corridor.write_text(json.dumps(narrower))
    monkeypatch.setattr(trial, "CORRIDOR_RESULT_SHA256", trial.digest(corridor))
    with pytest.raises(PhysicalGatewayError, match="does not cover"):
        trial.verify_corridor_evidence()


def authorize(directory, *, confirmed, **overrides):
    review = {"approved": True, "scope": trial.SCOPE, "bindings": trial.bindings(), "reviewer": "fixture",
              "decision_id": "fixture-1", "reviewed_utc": (confirmed - timedelta(minutes=5)).isoformat()}
    body = json.dumps(review).encode()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "independent-review.json").write_bytes(body)
    (directory / "authorized-review.sha256").write_text(sha256(body).hexdigest())
    operator = {"scope": trial.SCOPE, "approved_review_sha256": sha256(body).hexdigest(),
                "confirmed_utc": confirmed.isoformat(), "confirmation_source": "fixture",
                "at_working_independent_supply_switch": True, "hands_and_cables_clear": True,
                "wrist_roll_corridor_and_wrist_cable_clear": True,
                "jaws_empty_and_pink_material_secure_or_removed": True, **overrides}
    (directory / "operator-confirmation.json").write_text(json.dumps(operator))


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "DIRECTORY", tmp_path / "trial")
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setattr(trial, "bindings", lambda: {"scope": trial.SCOPE, "fixture": True})
    config = tmp_path / "cameras.json"
    config.write_text(json.dumps({"schema": "so101.sync_camera_assignments.v1", "cameras": [
        {"id": name, "unique_id": name.upper(), "name": name} for name in sorted(trial.CAMERA_IDS)]}))
    monkeypatch.setattr(trial, "CAMERA_CONFIG", config)
    return tmp_path


def test_authority_binds_the_review_and_expires_after_sixty_seconds(bench):
    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    with pytest.raises(PhysicalGatewayError, match="are required"):
        trial.read_authority(now=now)
    authorize(trial.DIRECTORY, confirmed=now - timedelta(seconds=59))
    assert set(trial.read_authority(now=now)) == {"review_sha256", "operator_sha256"}
    with pytest.raises(PhysicalGatewayError, match="expired"):
        trial.read_authority(now=now + timedelta(seconds=2))
    authorize(trial.DIRECTORY, confirmed=now, wrist_roll_corridor_and_wrist_cable_clear=False)
    with pytest.raises(PhysicalGatewayError, match="cutoff"):
        trial.read_authority(now=now)


class CameraFixture:
    """Always has a frame stamped now, like a healthy recorder."""

    def __init__(self, _helper, assigned, _directory):
        self.id = assigned["id"]
        self.index = SimpleNamespace(read_bytes=lambda: json.dumps(
            {"host_monotonic_s": time.monotonic()}).encode() + b"\n")

    def check(self):
        return True

    def stop(self):
        pass

    def finish(self):
        return {"frames": 3, "first_host_s": 0.0, "last_host_s": 1e12}


def witness(bus):
    def inspect(_port, _serial, *, candidate_ids, include_configuration):
        probes = []
        for servo_id, joint in enumerate(ROBOT_JOINTS, 1):
            config, telemetry, runtime = [0] * 40, [0] * 15, [0] * 10
            config[:2], config[5] = trial.FIRMWARE, servo_id
            telemetry[:2] = bus.state["Present_Position"][joint].to_bytes(2, "little")
            telemetry[6], telemetry[7] = 121, 30
            telemetry[11:13] = telemetry[:2]
            runtime[0] = bus.state["Torque_Enable"][joint]
            runtime[2:4] = bus.state["Goal_Position"][joint].to_bytes(2, "little")
            runtime[8:10] = bus.state["Torque_Limit"][joint].to_bytes(2, "little")
            ok = {"complete": True, "communication_result": 0, "device_error": 0}
            probes.append({"id": servo_id, "model_number": 777, "communication_result": 0, "device_error": 0,
                           "registers": {"torque_enable": {"data": [bus.state["Torque_Enable"][joint]], **ok},
                                         "present_telemetry": {"data": telemetry, **ok},
                                         "runtime_configuration": {"data": runtime, **ok},
                                         "persistent_configuration": {"data": config, **ok}}})
        return {"probes": probes, "port_closed": True, "register_writes_sent": 0, "motion_commands_sent": 0}
    return inspect


def live(monkeypatch, *, now):
    gateway, bus, _ = build(monkeypatch)
    made = []

    def factory():
        made.append(gateway)
        return gateway

    devices = [{"_name": name, "spcamera_unique-id": name.upper()} for name in trial.CAMERA_IDS]
    call = lambda: trial.run_live(  # noqa: E731
        gateway_factory=factory, endpoint=lambda: ("fake-follower", trial.PROFILE),
        camera_factory=CameraFixture, enumerate_devices=lambda: devices, inspect=witness(bus), now=now,
        bus_check=lambda _bus, port: {"port": port})
    return call, bus, made


def test_live_attempt_passes_only_on_encoder_bands_and_verified_terminal_state(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    call, bus, made = live(monkeypatch, now=lambda: confirmed + timedelta(seconds=20))
    report = call()
    assert report["passed"] and not report["errors"] and report["whole_arm_sync"] is False
    assert report["terminal"] == {"all_six_torque_off": True, "wrist_in_return_band": True,
                                  "peers_within_one_count": True, "output_limits_restored": True,
                                  "goals_as_found": True, "release_path_in_corridor": True,
                                  "immediate_all_off_after_priority_release": True}
    assert report["independent_final"]["raw"] == list(trial.ANCHOR)
    assert report["recordings_bracket_first_write_and_release"] and set(report["recordings"]) == trial.CAMERA_IDS
    saved = json.loads((trial.DIRECTORY / "one-shot/receipt.json").read_text())
    assert saved["passed"] and saved["camera_motion_confirmation"] == "not evaluated by this runner"
    made.clear()
    with pytest.raises(PhysicalGatewayError, match="already consumed"):
        call()
    assert not made


def test_live_attempt_with_a_weak_wrist_is_released_and_not_passed(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    call, bus, _ = live(monkeypatch, now=lambda: confirmed)
    bus.deadband = 12  # moves, but stops short of every band
    report = call()
    assert not report["passed"] and report["released_and_verified_off"]
    assert report["encoder"]["reached"]["out"] is False and report["terminal"]["all_six_torque_off"]


def test_parked_passive_wrist_within_reviewed_geometry(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    call, bus, _ = live(monkeypatch, now=lambda: confirmed)
    bus.state["Present_Position"]["wrist_flex"] -= 1
    report = call()
    assert report["passed"] and report["initial"]["raw"][3] == 1204
    assert report["terminal"]["all_six_torque_off"]


@pytest.mark.parametrize("fault", ["expired", "expires_before_first_write", "moved", "limit", "camera_missing"])
def test_live_refusals_never_send_a_goal(bench, monkeypatch, fault):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    ages = iter([61] * 9 if fault == "expired" else [5, 5, 61, 61, 61] if fault == "expires_before_first_write"
                else [5] * 9)
    call, bus, made = live(monkeypatch, now=lambda: confirmed + timedelta(seconds=next(ages)))
    if fault == "moved":
        bus.state["Present_Position"]["shoulder_lift"] -= 2
    if fault == "limit":
        bus.state["Torque_Limit"]["wrist_roll"] = 50
    if fault == "camera_missing":
        monkeypatch.setattr(trial, "CAMERA_IDS", frozenset({*trial.CAMERA_IDS, "absent"}))
    if fault in ("expired", "moved", "limit"):
        with pytest.raises(PhysicalGatewayError):
            call()
        assert not (trial.DIRECTORY / "one-shot").exists()
    else:
        report = call()
        assert not report["passed"] and report["errors"] and report["released_and_verified_off"]
    assert not writes(bus, 42) and (5, 40, 1) not in writes(bus, 40)
    assert not any(bus.state["Torque_Enable"].values())
    if fault == "expires_before_first_write":
        assert not bus.sent  # refused after the cameras were ready, before the gateway connected


def test_live_final_read_with_torque_on_alerts_the_operator(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    call, bus, _ = live(monkeypatch, now=lambda: confirmed)
    heard = []
    monkeypatch.setattr(trial, "operator_panic", heard.append)
    close = bus.disconnect

    def stuck(*args):
        close(*args)
        bus.state["Torque_Enable"]["wrist_roll"] = 1

    bus.disconnect = stuck
    report = call()
    assert heard == ["A follower motor is still powered. Operator: use the supply cutoff now."]
    assert not report["passed"] and not report["released_and_verified_off"]
    assert any("torque still on" in error for error in report["errors"])


@pytest.mark.parametrize("field", ["speed", "duty", "moving", "current", "runtime_bit", "pending"])
def test_independent_witness_refuses_a_servo_that_is_not_plainly_stopped(monkeypatch, field):
    _, bus, _ = build(monkeypatch)
    inspect = witness(bus)

    def altered(*args, **options):
        result = inspect(*args, **options)
        registers = result["probes"][4]["registers"]
        telemetry, runtime = registers["present_telemetry"]["data"], registers["runtime_configuration"]["data"]
        if field == "runtime_bit":
            runtime[0] = 1
        else:
            telemetry[{"speed": 2, "duty": 4, "moving": 10, "current": 13, "pending": 8}[field]] = 1
        return result

    assert trial.read_stopped("port", inspect=inspect)["effective_targets"] == list(trial.ANCHOR)
    with pytest.raises(PhysicalGatewayError) as exc:
        trial.read_stopped("port", inspect=altered)
    expected_field = {"speed": "velocity", "duty": "duty", "moving": "moving", "current": "current",
                      "runtime_bit": "torque_enable_mismatch", "pending": "pending"}[field]
    assert exc.value.details["failed_servo_id"] == 5 and exc.value.details["failed_joint"] == "wrist_roll"
    assert exc.value.details["failed_fields"] == [expected_field]
    assert len(exc.value.details["probes"]) == 6 and exc.value.details["raw_witness"]["register_writes_sent"] == 0


# Exact 6-servo register bytes captured read-only (zero writes, all six torque=0) on
# 2026-12-05T22:58:22.412017+00:00 in passive-watch/readbacks.jsonl sample 39:
# only gripper ID6 reported raw current +1 ([1, 0]) with steady position 2045 and zero speed/duty/moving.
CAPTURED_SAMPLE39_PROBES = (
    (1, [0], [251, 7, 0, 0, 0, 0, 121, 31, 0, 0, 0, 251, 7, 0, 0], [0, 0, 251, 7, 0, 0, 0, 0, 232, 3],
     [3, 9, 0, 9, 3, 1, 0, 0, 1, 209, 2, 120, 13, 70, 140, 40, 232, 3, 12, 44, 47, 16, 32, 0, 16, 0, 1, 1, 54, 1, 1, 70, 4, 0, 20, 200, 80, 10, 200, 200]),
    (2, [0], [61, 4, 0, 0, 0, 0, 122, 30, 0, 0, 0, 61, 4, 0, 0], [0, 0, 61, 4, 0, 0, 0, 0, 232, 3],
     [3, 9, 0, 9, 3, 2, 0, 0, 1, 154, 3, 253, 12, 70, 140, 40, 232, 3, 12, 44, 47, 16, 32, 0, 16, 0, 1, 1, 54, 1, 1, 191, 10, 0, 20, 250, 95, 10, 200, 200]),
    (3, [0], [71, 11, 0, 0, 0, 0, 122, 29, 0, 0, 0, 71, 11, 0, 0], [0, 0, 58, 11, 0, 0, 0, 0, 232, 3],
     [3, 9, 0, 9, 3, 3, 0, 0, 1, 107, 3, 254, 11, 70, 140, 40, 232, 3, 12, 44, 47, 16, 32, 0, 16, 0, 1, 1, 54, 1, 1, 168, 8, 0, 20, 200, 80, 10, 200, 200]),
    (4, [0], [181, 4, 0, 0, 0, 0, 122, 29, 0, 0, 0, 181, 4, 0, 0], [0, 0, 180, 4, 0, 0, 0, 0, 232, 3],
     [3, 9, 0, 9, 3, 4, 0, 0, 1, 165, 3, 194, 12, 70, 140, 40, 232, 3, 12, 44, 47, 16, 32, 0, 16, 0, 1, 1, 54, 1, 1, 250, 0, 0, 20, 200, 80, 10, 200, 200]),
    (5, [0], [233, 13, 0, 0, 0, 0, 122, 34, 0, 0, 0, 233, 13, 0, 0], [0, 0, 232, 13, 0, 0, 0, 0, 232, 3],
     [3, 9, 0, 9, 3, 5, 0, 0, 1, 0, 0, 255, 15, 70, 140, 40, 232, 3, 12, 44, 47, 16, 32, 0, 16, 0, 1, 1, 54, 1, 1, 247, 3, 0, 20, 200, 80, 10, 200, 200]),
    (6, [0], [253, 7, 0, 0, 0, 0, 124, 32, 0, 0, 0, 253, 7, 1, 0], [0, 0, 253, 7, 0, 0, 0, 0, 244, 1],
     [3, 9, 0, 9, 3, 6, 0, 0, 1, 231, 7, 169, 13, 70, 140, 40, 244, 1, 12, 44, 47, 16, 32, 0, 16, 0, 1, 1, 250, 0, 1, 97, 0, 0, 20, 200, 25, 10, 200, 200]),
)


def captured_sample39_packet():
    ok = {"complete": True, "communication_result": 0, "device_error": 0}
    probes = []
    for servo_id, torque, telemetry, runtime, config in CAPTURED_SAMPLE39_PROBES:
        probes.append({
            "id": servo_id, "model_number": 777, "communication_result": 0, "device_error": 0,
            "registers": {
                "torque_enable": {"address": 40, "data": list(torque), **ok},
                "present_telemetry": {"address": 56, "data": list(telemetry), **ok},
                "runtime_configuration": {"address": 40, "data": list(runtime), **ok},
                "persistent_configuration": {"address": 0, "data": list(config), **ok},
            },
        })
    return {
        "schema_version": "sim2claw.isolated_servo_read_only.v1",
        "proof_class": "physical_read_only_servo_identity_and_health",
        "port": "/dev/cu.usbmodem5B3D0448141", "adapter_serial_number": trial.FOLLOWER_SERIAL,
        "baudrate": 1000000, "candidate_ids": [1, 2, 3, 4, 5, 6],
        "probes": probes, "register_writes_sent": 0, "motion_commands_sent": 0, "port_closed": True,
    }


def test_real_sample39_gripper_current_plus1_still_refuses_and_preserves_evidence(bench, monkeypatch, capsys):
    packet = captured_sample39_packet()
    with pytest.raises(PhysicalGatewayError, match="Stopped follower ID 6 reports velocity, duty, motion or current.") as exc:
        trial.read_stopped("offline", inspect=lambda *_a, **_kw: packet)
    details = exc.value.details
    assert details["check"] == "stopped_activity" and details["failed_servo_id"] == 6 and details["failed_joint"] == "gripper"
    assert details["failed_fields"] == ["current"] and details["raw_witness"] == packet
    assert details["matches_measured_idle_current_plus1"] is True and details["confirmation_attempted"] is False
    id6 = details["probes"][5]
    assert id6["position_raw"] == 2045 and id6["goal_raw"] == 2045 and id6["effective_target_raw"] == 2045
    assert id6["torque_enable_standalone"] == 0 and id6["torque_enable_runtime"] == 0
    assert id6["velocity_raw"] == 0 and id6["duty_raw"] == 0 and id6["moving"] == 0
    assert id6["current_raw"] == 1 and id6["current_bytes"] == [1, 0]
    assert id6["matches_measured_idle_current_plus1"] is True

    confirmed = datetime(2026, 12, 5, 22, 58, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    gateway, bus, _ = build(monkeypatch)
    devices = [{"_name": name, "spcamera_unique-id": name.upper()} for name in trial.CAMERA_IDS]
    calls = {"n": 0}

    def persistent_sample39(*_a, **_kw):
        calls["n"] += 1
        return captured_sample39_packet()

    orig_run_live = trial.run_live
    monkeypatch.setattr(trial, "run_live", lambda: orig_run_live(
        gateway_factory=lambda: gateway, endpoint=lambda: ("fake-follower", trial.PROFILE),
        camera_factory=CameraFixture, enumerate_devices=lambda: devices,
        inspect=persistent_sample39,
        now=lambda: confirmed + timedelta(seconds=22), bus_check=lambda _bus, port: {"port": port}))
    assert trial.main(["--execute"]) == 1
    assert calls["n"] == 2  # initial + at most one zero-write confirmation read
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["refused"].startswith("Stopped follower ID 6 reports velocity, duty, motion or current.")
    assert "Zero-write confirmation failed" in out["refused"]
    assert out["failed_servo_id"] == 6 and out["failed_joint"] == "gripper" and out["failed_fields"] == ["current"]
    assert out["matches_measured_idle_current_plus1"] is True and out["confirmation_attempted"] is True
    assert not (trial.DIRECTORY / "one-shot").exists() and not bus.sent
    saved = json.loads(open(out["refusal_record"]).read())
    assert saved["trial_consumed"] is False and saved["power_applied"] is False
    assert saved["register_writes_sent"] == 0 and saved["motion_commands_sent"] == 0
    assert saved["details"]["initial_witness"]["raw_witness"] == packet
    assert saved["details"]["confirmation_witness"]["raw_witness"] == packet
    assert saved["details"]["probes"][5]["current_raw"] == 1
    # Unconsumed trial still passes on a subsequent clean read-only witness.
    monkeypatch.setattr(trial, "run_live", orig_run_live)
    clean_call, clean_bus, _ = live(monkeypatch, now=lambda: confirmed + timedelta(seconds=25))
    report = clean_call()
    assert report["passed"] and stopped_and_restored(clean_bus)


@pytest.mark.parametrize("mutation,expected_fields,expect_confirm", [
    ({2: 1}, ["velocity"], False),
    ({4: 50, 5: 4}, ["duty"], False),
    ({10: 1}, ["moving"], False),
    ({13: 1, 14: 0}, ["current"], True),
    ({13: 1, 14: 128}, ["current"], False),  # sign-magnitude -1
    ({4: 50, 10: 1, 13: 2}, ["duty", "moving", "current"], False),
])
def test_elbow_id3_preflight_refusal_is_reproduced_fail_closed_with_all_six_probes_saved(
    bench, monkeypatch, mutation, expected_fields, expect_confirm
):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    gateway, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)
    calls = {"n": 0}

    def elbow_active(*args, **kwargs):
        calls["n"] += 1
        result = base_inspect(*args, **kwargs)
        telemetry = result["probes"][2]["registers"]["present_telemetry"]["data"]
        for offset, byte in mutation.items():
            telemetry[offset] = byte
        return result

    devices = [{"_name": name, "spcamera_unique-id": name.upper()} for name in trial.CAMERA_IDS]
    with pytest.raises(PhysicalGatewayError, match="Stopped follower ID 3 reports velocity, duty, motion or current.") as exc:
        trial.run_live(
            gateway_factory=lambda: gateway, endpoint=lambda: ("fake-follower", trial.PROFILE),
            camera_factory=CameraFixture, enumerate_devices=lambda: devices,
            inspect=elbow_active, now=lambda: confirmed + timedelta(seconds=5),
            bus_check=lambda _bus, port: {"port": port},
        )
    assert calls["n"] == (2 if expect_confirm else 1)
    details = exc.value.details
    assert details["failed_servo_id"] == 3 and details["failed_joint"] == "elbow_flex"
    assert details["failed_fields"] == expected_fields
    assert details["confirmation_attempted"] is expect_confirm
    # All six probes (including IDs 4..6 after the failing ID 3) are preserved.
    assert [row["id"] for row in details["probes"]] == [1, 2, 3, 4, 5, 6]
    assert not (trial.DIRECTORY / "one-shot").exists() and not bus.sent
    saved = json.loads(open(details["refusal_record"]).read())
    assert saved["trial_consumed"] is False and saved["details"]["failed_fields"] == expected_fields
    assert len(saved["details"]["raw_witness"]["probes"]) == 6
    if expect_confirm:
        assert len(saved["details"]["initial_witness"]["raw_witness"]["probes"]) == 6
        assert len(saved["details"]["confirmation_witness"]["raw_witness"]["probes"]) == 6


def test_negative_zero_current_word_32768_preserves_exact_gate_behavior(monkeypatch):
    _, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)

    def neg_zero_current(*args, **kwargs):
        result = base_inspect(*args, **kwargs)
        result["probes"][5]["registers"]["present_telemetry"]["data"][13:15] = [0, 128]
        return result

    assert trial.read_stopped("port", inspect=neg_zero_current)["all_six_torque_off"] is True


def test_preclaim_start_state_refusal_records_mismatches_without_consuming_trial(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    call, bus, _ = live(monkeypatch, now=lambda: confirmed + timedelta(seconds=5))
    bus.state["Present_Position"]["elbow_flex"] += 13
    bus.state["Goal_Position"]["elbow_flex"] -= 5
    with pytest.raises(PhysicalGatewayError, match="not at the reviewed start") as exc:
        call()
    details = exc.value.details
    assert details["mismatches"] == ["peer_drift", "goals"]
    assert details["raw_minus_anchor"][2] == 13
    assert not (trial.DIRECTORY / "one-shot").exists() and not bus.sent
    saved = json.loads(open(details["refusal_record"]).read())
    assert saved["trial_consumed"] is False and saved["details"]["mismatches"] == ["peer_drift", "goals"]
    assert saved["details"]["raw_witness"]["register_writes_sent"] == 0


def test_post_claim_independent_final_refusal_preserves_witness_in_receipt_and_panics(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    gateway, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)
    calls = {"n": 0}

    def final_has_current_plus1(*args, **kwargs):
        calls["n"] += 1
        return captured_sample39_packet() if calls["n"] == 2 else base_inspect(*args, **kwargs)

    heard = []
    monkeypatch.setattr(trial, "operator_panic", heard.append)
    devices = [{"_name": name, "spcamera_unique-id": name.upper()} for name in trial.CAMERA_IDS]
    report = trial.run_live(
        gateway_factory=lambda: gateway, endpoint=lambda: ("fake-follower", trial.PROFILE),
        camera_factory=CameraFixture, enumerate_devices=lambda: devices,
        inspect=final_has_current_plus1, now=lambda: confirmed + timedelta(seconds=5),
        bus_check=lambda _bus, port: {"port": port},
    )
    assert not report["passed"] and not report["released_and_verified_off"]
    assert heard == ["Independent torque-off read failed. Operator: use the supply cutoff now."]
    saved = json.loads((trial.DIRECTORY / "one-shot/receipt.json").read_text())
    final_failure = saved["error_details"][-1]
    assert final_failure["stage"] == "Independent final read"
    assert final_failure["details"]["failed_servo_id"] == 6 and final_failure["details"]["failed_fields"] == ["current"]
    assert final_failure["details"]["raw_witness"]["register_writes_sent"] == 0


def test_fresh_cameras_refusal_records_stamps_and_ages():
    stale = {
        name: SimpleNamespace(
            check=lambda: True,
            index=SimpleNamespace(read_bytes=lambda t=stamp: json.dumps({"host_monotonic_s": t}).encode() + b"\n"),
        )
        for name, stamp in zip(sorted(trial.CAMERA_IDS), (10.0, 9.5, 10.0), strict=True)
    }
    with pytest.raises(PhysicalGatewayError, match="no fresh frame") as exc:
        trial.fresh_cameras(stale, clock=lambda: 10.05)
    assert exc.value.details["stage"] == "fresh_cameras"
    assert exc.value.details["ages_s"]["innomaker_833"] == pytest.approx(0.55)


def test_follow_single_axis_preserves_failure_details_on_observe_refusal_and_fault(monkeypatch):
    gateway, bus, _ = build(monkeypatch)
    bus.pending = 1
    action = follow(gateway)
    assert action["status"] == "refused_before_power" and action["goal_writes"] == 0
    assert action["failure_details"]["check"] == "health_pending_or_drive"
    assert action["failure_details"]["failed_fields"] == ["pending"]
    assert len(action["failure_details"]["motors"]) == 6

    gateway, bus, _ = build(monkeypatch)
    bus.state["Goal_Position"]["elbow_flex"] += 1
    action = follow(gateway)
    assert action["status"] == "refused_before_power" and action["failure_details"]["check"] == "goal_position"
    assert action["failure_details"]["observed_goals"][2] == trial.GOALS[2] + 1

    gateway, bus, _ = build(monkeypatch)
    def raise_limit(row):
        if row["t"] >= 2.5:
            bus.state["Torque_Limit"]["wrist_roll"] = 1000
    action = follow(gateway, on_sample=raise_limit)
    assert action["status"] == "fault" and action["failure_details"]["check"] == "pre_goal_torque_limit"
    assert action["failure_details"]["observed_caps"][WRIST] == 1000 and stopped_and_restored(bus)


@pytest.mark.parametrize("servo_id", [3, 6])
def test_transient_single_axis_plus1_idle_current_confirms_on_one_clean_identical_read(monkeypatch, servo_id):
    _, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)
    calls = {"n": 0}

    def transient_plus1(*args, **kwargs):
        calls["n"] += 1
        result = base_inspect(*args, **kwargs)
        if calls["n"] == 1:
            result["probes"][servo_id - 1]["registers"]["present_telemetry"]["data"][13:15] = [1, 0]
        return result

    verified = trial.read_stopped("port", inspect=transient_plus1, confirm_idle_current_plus1=True)
    assert calls["n"] == 2 and verified["all_six_torque_off"] is True and verified["register_writes_sent"] == 0
    note = verified["idle_current_plus1_confirmed"]
    assert note["servo_id"] == servo_id and note["joint"] == ROBOT_JOINTS[servo_id - 1]
    assert note["current_word"] == 1 and note["current_bytes"] == [1, 0] and note["confirmation_reads"] == 1
    assert note["initial_probe"]["matches_measured_idle_current_plus1"] is True
    assert len(note["initial_raw_witness"]["probes"]) == 6


def test_run_live_confirms_transient_plus1_on_initial_and_independent_final_without_false_refusal(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    gateway, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)
    calls = {"n": 0}

    def transient_initial_and_final(*args, **kwargs):
        calls["n"] += 1
        result = base_inspect(*args, **kwargs)
        if calls["n"] == 1:
            result["probes"][2]["registers"]["present_telemetry"]["data"][13:15] = [1, 0]  # ID3 elbow +1
        elif calls["n"] == 3:
            result["probes"][5]["registers"]["present_telemetry"]["data"][13:15] = [1, 0]  # ID6 gripper +1
        return result

    heard = []
    monkeypatch.setattr(trial, "operator_panic", heard.append)
    devices = [{"_name": name, "spcamera_unique-id": name.upper()} for name in trial.CAMERA_IDS]
    report = trial.run_live(
        gateway_factory=lambda: gateway, endpoint=lambda: ("fake-follower", trial.PROFILE),
        camera_factory=CameraFixture, enumerate_devices=lambda: devices,
        inspect=transient_initial_and_final, now=lambda: confirmed + timedelta(seconds=5),
        bus_check=lambda _bus, port: {"port": port},
    )
    assert calls["n"] == 4 and not heard and report["passed"] and stopped_and_restored(bus)
    assert report["initial"]["idle_current_plus1_confirmed"]["servo_id"] == 3
    assert report["independent_final"]["idle_current_plus1_confirmed"]["servo_id"] == 6


@pytest.mark.parametrize("change", ["raw", "goals", "caps", "torque", "effective_targets"])
def test_plus1_confirmation_fails_closed_on_any_state_change(monkeypatch, change):
    _, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)
    calls = {"n": 0}

    def shifting_confirm(*args, **kwargs):
        calls["n"] += 1
        result = base_inspect(*args, **kwargs)
        if calls["n"] == 1:
            result["probes"][2]["registers"]["present_telemetry"]["data"][13:15] = [1, 0]
            return result
        probe = result["probes"][1]["registers"]
        if change == "raw":
            pos = trial.ANCHOR[1] - 1
            probe["present_telemetry"]["data"][:2] = list(pos.to_bytes(2, "little"))
            probe["present_telemetry"]["data"][11:13] = list(pos.to_bytes(2, "little"))
        elif change == "goals":
            goal = trial.GOALS[1] + 1
            probe["runtime_configuration"]["data"][2:4] = list(goal.to_bytes(2, "little"))
        elif change == "caps":
            probe["runtime_configuration"]["data"][8:10] = list((50).to_bytes(2, "little"))
        elif change == "torque":
            probe["torque_enable"]["data"][0] = 1
            probe["runtime_configuration"]["data"][0] = 1
        elif change == "effective_targets":
            eff = trial.ANCHOR[1] + 1
            probe["present_telemetry"]["data"][11:13] = list(eff.to_bytes(2, "little"))
        return result

    with pytest.raises(PhysicalGatewayError, match="observed changed state") as exc:
        trial.read_stopped("port", inspect=shifting_confirm, confirm_idle_current_plus1=True)
    assert calls["n"] == 2
    details = exc.value.details
    assert details["check"] == "idle_current_plus1_confirmation_state_changed"
    assert change in details["changed_fields"] and details["confirmation_attempted"] is True
    assert len(details["initial_witness"]["probes"]) == 6 and len(details["confirmation_witness"]["probes"]) == 6


@pytest.mark.parametrize("case", [
    "current_minus1", "current_plus2", "two_servos_plus1", "velocity", "duty",
    "moving", "effective_target_mismatch", "other_servo_torque_on", "other_servo_unhealthy",
])
def test_non_matching_stopped_refusals_never_attempt_confirmation_read(monkeypatch, case):
    _, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)
    calls = {"n": 0}

    def non_matching(*args, **kwargs):
        calls["n"] += 1
        result = base_inspect(*args, **kwargs)
        p3 = result["probes"][2]["registers"]
        p5 = result["probes"][4]["registers"]
        if case == "current_minus1":
            p3["present_telemetry"]["data"][13:15] = [1, 128]
        elif case == "current_plus2":
            p3["present_telemetry"]["data"][13:15] = [2, 0]
        elif case == "two_servos_plus1":
            p3["present_telemetry"]["data"][13:15] = [1, 0]
            p5["present_telemetry"]["data"][13:15] = [1, 0]
        elif case == "velocity":
            p3["present_telemetry"]["data"][2:4] = [1, 0]
            p3["present_telemetry"]["data"][13:15] = [1, 0]
        elif case == "duty":
            p3["present_telemetry"]["data"][4:6] = [1, 0]
            p3["present_telemetry"]["data"][13:15] = [1, 0]
        elif case == "moving":
            p3["present_telemetry"]["data"][10] = 1
            p3["present_telemetry"]["data"][13:15] = [1, 0]
        elif case == "effective_target_mismatch":
            p3["present_telemetry"]["data"][13:15] = [1, 0]
            p3["present_telemetry"]["data"][11:13] = list((trial.ANCHOR[2] - 1).to_bytes(2, "little"))
        elif case == "other_servo_torque_on":
            p3["present_telemetry"]["data"][13:15] = [1, 0]
            p5["torque_enable"]["data"][0] = 1
            p5["runtime_configuration"]["data"][0] = 1
        elif case == "other_servo_unhealthy":
            p3["present_telemetry"]["data"][13:15] = [1, 0]
            p5["present_telemetry"]["data"][6] = 90
        return result

    with pytest.raises(PhysicalGatewayError) as exc:
        trial.read_stopped("port", inspect=non_matching, confirm_idle_current_plus1=True)
    assert calls["n"] == 1  # zero confirmation read for non-matching faults
    assert exc.value.details["matches_measured_idle_current_plus1"] is False
    assert exc.value.details["confirmation_attempted"] is False


def test_confirmation_io_error_fails_closed_and_preserves_initial_witness(bench, monkeypatch):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    gateway, bus, _ = build(monkeypatch)
    base_inspect = witness(bus)
    calls = {"n": 0}

    def glitch_on_confirm(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            result = base_inspect(*args, **kwargs)
            result["probes"][2]["registers"]["present_telemetry"]["data"][13:15] = [1, 0]
            return result
        raise ConnectionError("serial timeout on confirm")

    devices = [{"_name": name, "spcamera_unique-id": name.upper()} for name in trial.CAMERA_IDS]
    with pytest.raises(PhysicalGatewayError, match="Zero-write confirmation failed") as exc:
        trial.run_live(
            gateway_factory=lambda: gateway, endpoint=lambda: ("fake-follower", trial.PROFILE),
            camera_factory=CameraFixture, enumerate_devices=lambda: devices,
            inspect=glitch_on_confirm, now=lambda: confirmed + timedelta(seconds=5),
            bus_check=lambda _bus, port: {"port": port},
        )
    assert calls["n"] == 2 and not (trial.DIRECTORY / "one-shot").exists() and not bus.sent
    assert exc.value.details["check"] == "idle_current_plus1_confirmation_io"
    saved = json.loads(open(exc.value.details["refusal_record"]).read())
    assert saved["trial_consumed"] is False and len(saved["details"]["initial_witness"]["raw_witness"]["probes"]) == 6


def test_idle_current_evidence_must_be_pinned_and_bound_by_independent_review(tmp_path, monkeypatch):
    events = [{
        "sample": i, "id": 3, "position": 2887, "actual_target": 2887,
        "speed_word": 0, "drive_word": 0, "moving": 0, "current_word": 1, "pending": 0, "status": 0,
    } for i in range(12)]
    activity_payload = {
        "samples": 610, "samples_triggering_guard": 12, "register_writes": 0,
        "sampled_torque_bank_pairs": [[0, 0]],
        "raw_ranges_by_joint": [[v, v] for v in (2043, 1085, 2887, 1205, 3561, 2045)],
        "events": events,
    }
    activity = tmp_path / "activity.json"
    optics = tmp_path / "activity-optics.json"
    packets = tmp_path / "readbacks.jsonl"
    activity.write_text(json.dumps(activity_payload))
    optics.write_text(json.dumps({"cameras": {}}))
    packets.write_text("{}\n")
    monkeypatch.setattr(trial, "IDLE_CURRENT_ACTIVITY", activity)
    monkeypatch.setattr(trial, "IDLE_CURRENT_OPTICS", optics)
    monkeypatch.setattr(trial, "IDLE_CURRENT_PACKETS", packets)
    with pytest.raises(PhysicalGatewayError, match="not the pinned file"):
        trial.verify_idle_current_evidence()
    monkeypatch.setattr(trial, "IDLE_CURRENT_ACTIVITY_SHA256", trial.digest(activity))
    monkeypatch.setattr(trial, "IDLE_CURRENT_OPTICS_SHA256", trial.digest(optics))
    monkeypatch.setattr(trial, "IDLE_CURRENT_PACKETS_SHA256", trial.digest(packets))
    verified = trial.verify_idle_current_evidence()
    assert verified["samples"] == 610 and verified["events"] == 12

    bad_payload = dict(activity_payload, events=[dict(events[0], current_word=2), *events[1:]])
    activity.write_text(json.dumps(bad_payload))
    monkeypatch.setattr(trial, "IDLE_CURRENT_ACTIVITY_SHA256", trial.digest(activity))
    with pytest.raises(PhysicalGatewayError, match="does not support"):
        trial.verify_idle_current_evidence()


def test_independent_review_boundary_rejects_unpinned_policy_or_prior_park0854_review(tmp_path, monkeypatch):
    if not (trial.CORRIDOR_RESULT.exists() and trial.IDLE_CURRENT_ACTIVITY.exists()):
        pytest.skip("Pinned local survey/corridor run files are not present.")
    bound = trial.bindings()
    assert bound["stopped_current_policy"] == trial.STOPPED_CURRENT_POLICY
    assert bound["idle_current_evidence"]["samples"] == 610 and bound["idle_current_evidence"]["events"] == 12
    now = datetime(2026, 12, 5, 23, 30, tzinfo=UTC)
    review_dir = tmp_path / "review"
    monkeypatch.setattr(trial, "DIRECTORY", review_dir)
    authorize(review_dir, confirmed=now)
    assert set(trial.read_authority(now=now)) == {"review_sha256", "operator_sha256"}
    # A review missing stopped_current_policy (or pinning the older runner) is rejected.
    stale_bound = {k: v for k, v in bound.items() if k not in ("stopped_current_policy", "idle_current_evidence")}
    stale_review = {
        "approved": True, "scope": trial.SCOPE, "bindings": stale_bound,
        "reviewer": "fixture", "decision_id": "stale-1", "reviewed_utc": (now - timedelta(minutes=5)).isoformat(),
    }
    body = json.dumps(stale_review).encode()
    (review_dir / "independent-review.json").write_bytes(body)
    (review_dir / "authorized-review.sha256").write_text(sha256(body).hexdigest())
    operator = json.loads((review_dir / "operator-confirmation.json").read_text())
    operator["approved_review_sha256"] = sha256(body).hexdigest()
    (review_dir / "operator-confirmation.json").write_text(json.dumps(operator))
    with pytest.raises(PhysicalGatewayError, match="does not bind this exact trial"):
        trial.read_authority(now=now)
