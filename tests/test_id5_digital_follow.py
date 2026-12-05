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
    assert plan["largest_step_counts"] == 1 and plan["goal_writes_expected"] == 63
    assert trial.CORRIDOR[0] < min(targets) == trial.REVERSE and max(targets) == trial.OUT < trial.CORRIDOR[1]
    assert targets[0] == trial.ANCHOR[WRIST] and targets[-1] == trial.RETURN == trial.GOALS[WRIST]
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
    assert len(action["samples"]) == 201 and action["goal_writes"] == 63 and action["explicit_enable_writes"] == 0
    assert all(row["torque"] == [0, 0, 0, 0, 1, 0] for row in action["samples"])
    assert all(row["raw"][:4] == list(trial.ANCHOR[:4]) and row["raw"][5] == trial.ANCHOR[5]
               for row in action["samples"])
    result = trial.evaluate(action)
    assert {k: v["measured"] for k, v in result["plateaus"].items()} == {"out": 3568, "reverse": 3552, "return": 3560}
    assert result["out_reverse_return_observed"] and result["peak_abs_peer_travel_counts"] == 0
    assert result["peak_abs_wrist_duty_raw"] <= 50 and result["nominal_powered_seconds"] == pytest.approx(20.0)
    assert result["host_monotonic_powered_seconds"] == pytest.approx(20.0, abs=0.2)
    assert [check["first_target"] for check in action["phase_checks"]] == [3561, 3573, 3547]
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
    assert result["reached"] == {"out": True, "reverse": True, "return": False}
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
    assert len(off_attempts) >= 3 and "cameras_after_release" in release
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
    {"targets": [3560, 3563, 3560]}, {"targets": [3561, 3560]}, {"period_seconds": 0.5},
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
    baseline.write_text(json.dumps({"raw": list(trial.ANCHOR), "retained_goal_raw": list(trial.GOALS),
                                    "all_six_torque_off": True, "register_writes_sent": 0,
                                    "profile_sha256": trial.PROFILE}))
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


@pytest.mark.parametrize("fault", ["expired", "expires_before_first_write", "moved", "limit", "camera_missing"])
def test_live_refusals_never_send_a_goal(bench, monkeypatch, fault):
    confirmed = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    authorize(trial.DIRECTORY, confirmed=confirmed)
    ages = iter([61] * 9 if fault == "expired" else [5, 5, 61, 61, 61] if fault == "expires_before_first_write"
                else [5] * 9)
    call, bus, made = live(monkeypatch, now=lambda: confirmed + timedelta(seconds=next(ages)))
    if fault == "moved":
        bus.state["Present_Position"]["shoulder_lift"] -= 1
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
    with pytest.raises(PhysicalGatewayError):
        trial.read_stopped("port", inspect=altered)
