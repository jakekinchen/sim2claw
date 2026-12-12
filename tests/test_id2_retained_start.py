from collections import deque
from unittest.mock import Mock
import fcntl
import signal
import time

import pytest
import serial
from lerobot.motors.feetech.feetech import FeetechMotorsBus
from lerobot.motors.motors_bus import Motor, MotorCalibration, MotorNormMode

from sim2claw import id2_retained_start as trial
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, ROBOT_JOINTS, SO101PhysicalGateway


def wire(*fields):
    return (255, 255, *fields, 255 - (sum(fields) % 256))


class FakeSerial:
    """Feetech status-frame fixture accessed through the actual SDK and gateway."""

    def __init__(self, calibration, fault):
        self.calibration = calibration
        self.fault = fault
        self.now = 1.0
        self.received = deque()
        self.frames = []
        self.torque = list(trial.OFF)
        self.caps = list(trial.CAPS)
        self.goals = list(trial.GOALS)
        self.raw = list(trial.ANCHOR)
        self.current = [0] * 6
        self.enabled = False
        self.released = False
        self.closed = False
        self.interrupted = False
        self.released_bank_reads = 0

    @property
    def in_waiting(self):
        return len(self.received)

    def reset_input_buffer(self):
        self.received.clear()

    def flush(self):
        pass

    def close(self):
        self.closed = True
        if self.fault == "disconnect":
            raise OSError("fixture disconnect failed")

    def fileno(self):
        return 7

    def read(self, count):
        return bytes(self.received.popleft() for _ in range(min(count, len(self.received))))

    def reply(self, servo, data=(), error=0):
        self.received.extend(wire(servo, len(data) + 2, error, *data))

    def register(self, servo, address, length):
        i = servo - 1
        cal = self.calibration[ROBOT_JOINTS[i]]
        memory = bytearray(71)
        memory[0:2] = bytes(trial.FIRMWARE)
        memory[3:5] = (777).to_bytes(2, "little")
        memory[9:11] = cal.range_min.to_bytes(2, "little")
        memory[11:13] = cal.range_max.to_bytes(2, "little")
        memory[16:18] = trial.CAPS[i].to_bytes(2, "little")
        memory[40] = self.torque[i]
        memory[42:44] = self.goals[i].to_bytes(2, "little")
        memory[48:50] = self.caps[i].to_bytes(2, "little")
        memory[56:58] = self.raw[i].to_bytes(2, "little")
        if servo == trial.SERVO_ID and self.torque[i] and self.fault != "zero_drive":
            memory[60] = 40
            memory[69] = 7
        else:
            memory[69:71] = self.current[i].to_bytes(2, "little")
        memory[62:64] = bytes((122, 30))
        memory[67:69] = (trial.ANCHOR[i] if self.torque[i] else self.raw[i]).to_bytes(2, "little")
        return memory[address:address + length]

    def write(self, data):
        frame = tuple(data)
        self.frames.append(frame)
        self.now += .0002
        assert frame == wire(*frame[2:-1])
        servo, _, op, *params = frame[2:-1]
        if op == 1:
            self.reply(servo)
        elif op == 2:
            self.reply(servo, self.register(servo, *params))
        elif op == 0x82:
            address, length, *ids = params
            if self.enabled and not self.released and self.fault in ("read_stall", "interrupt") and not self.interrupted:
                self.interrupted = True
                if self.fault == "interrupt":
                    raise KeyboardInterrupt("fixture interrupted the powered read")
                time.sleep(1.0)
                raise AssertionError("Real host timer failed to interrupt a blocked SDK write")
            if self.enabled and self.released and self.fault == "lost_release_reads":
                return len(frame)
            if self.released and address == 40:
                self.released_bank_reads += 1
                if self.released_bank_reads == 2 and self.fault == "post_torque":
                    self.torque[-1] = 1
            for row_id in ids:
                self.reply(row_id, self.register(row_id, address, length))
        elif op == 3:
            address, *payload = params
            value = int.from_bytes(bytes(payload), "little")
            assert servo in trial.IDS and address in (40, 48, 55)
            if address == 40:
                if value == 1:
                    self.enabled = True
                    assert servo == trial.SERVO_ID and self.caps == list(trial.LIMITED)
                    self.torque[servo - 1] = int(self.fault != "no_activation")
                    if self.fault == "peer_energized":
                        self.torque[0] = 1
                    if self.fault == "peer_moved":
                        self.raw[2] -= 1
                    if self.fault == "shoulder_trip":
                        self.raw[trial.INDEX] += trial.TRIP_COUNTS
                    if self.fault == "bad_ack":
                        self.reply(servo, error=4)
                        return len(frame)
                    if self.fault == "lost_enable_ack":
                        return len(frame)
                else:
                    if servo == trial.SERVO_ID and self.enabled:
                        if self.fault == "stop_failure":
                            raise OSError("fixture disconnected during shoulder release")
                        self.released = True
                        if self.fault == "release_excursion":
                            self.raw[trial.INDEX] -= trial.TRIP_COUNTS
                    self.torque[servo - 1] = value
            if address == 48:
                if self.fault != "ignored_cap_restore" or value == trial.CAP:
                    self.caps[servo - 1] = value
                if value == trial.CAP and self.fault == "lost_cap_ack":
                    return len(frame)
            self.reply(servo)
        else:
            raise AssertionError(frame)
        return len(frame)


class FakeFollower:
    def __init__(self, bus, calibration):
        self.bus = bus
        self.calibration = calibration

    @property
    def is_calibrated(self):
        return self.bus.is_calibrated


def setup(monkeypatch, fault=None):
    calibration = {joint: MotorCalibration(i, 0, 0, 900 if i == 2 else 0, 4095)
                   for i, joint in enumerate(ROBOT_JOINTS, 1)}
    motors = {joint: Motor(cal.id, "sts3215", MotorNormMode.DEGREES) for joint, cal in calibration.items()}
    device = FakeSerial(calibration, fault)
    opener = Mock(return_value=device)
    monkeypatch.setattr(serial, "Serial", opener)
    monkeypatch.setattr(fcntl, "ioctl", Mock())
    leader = DigitalLeader()
    bus = FeetechMotorsBus("fake-follower", motors, calibration)
    follower = FakeFollower(bus, calibration)

    def clock():
        return device.now

    def sleep(seconds):
        device.now += seconds

    gateway = SO101PhysicalGateway(GatewayIdentity("digital", "fake-follower", "l" * 64, trial.PROFILE),
                                   device_factory=lambda _: (leader, follower), clock=clock, sleep=sleep,
                                   exclusive_bus=True, configure_devices=False, require_initial_follower_torque_off=True)
    panic = Mock()

    def cameras():
        age = .3 if fault == "stale_camera" and device.enabled else .001
        return dict.fromkeys(trial.CAMERA_IDS, clock() - age)

    def bind(bus):
        assert bus.port == "fake-follower" and not opener.called
        return {"fixture": True}

    callbacks = dict(clearance_guard=cameras, activation_gate=lambda: {"fixture": True}, bus_check=bind, panic=panic)
    return gateway, device, callbacks


def writes(device):
    return [(frame[2], frame[5], int.from_bytes(bytes(frame[6:-1]), "little"))
            for frame in device.frames if frame[4] == 3]


def test_real_sdk_sends_one_enable_and_no_position_write(monkeypatch):
    gateway, device, callbacks = setup(monkeypatch)
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["errors"] == []
    assert receipt["status"] == "completed"
    assert receipt["enable_attempts"] == 1 and receipt["position_write_attempts"] == 0
    assert device.frames.count(wire(2, 4, 3, 40, 1)) == 1
    assert [(i, a, v) for i, a, v in writes(device) if v] == [(2, 48, 50), (2, 40, 1), (2, 48, 1000)]
    assert receipt["cap_staging"]["readback"] == 50
    assert receipt["cap_restore"]["caps"] == trial.CAPS
    assert receipt["terminal_goals"] == trial.GOALS
    assert receipt["shoulder_response"]["drive_observed"]
    assert receipt["shoulder_response"]["peak_absolute_drive_raw"] == 40
    assert receipt["shoulder_response"]["peak_absolute_current_raw"] == 7
    assert all(r["torque"] == trial.ACTIVE and r["torque_after"] == trial.ACTIVE for r in receipt["samples"])
    release = receipt["release"]
    assert len(release["after"]) == trial.POST_RELEASE_SAMPLES >= 20
    assert release["all_off_sampled"] and all(r["torque"] == r["torque_after"] == trial.OFF for r in release["after"])
    assert all(len(r["motors"]) == 6 and r["host_start_s"] <= r["host_end_s"] for r in release["after"])
    assert receipt["enable_host_s"] < release["immediate_all_off_host_s"] < receipt["host_deadline_s"]
    assert not callbacks["panic"].called and device.closed
    assert (2, 40, 0) == writes(device)[writes(device).index((2, 40, 1)) + 1]
    assert device.torque == list(trial.OFF)


def test_enabled_with_zero_duty_does_not_report_that_drive_was_observed(monkeypatch):
    gateway, device, callbacks = setup(monkeypatch, "zero_drive")
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "completed" and device.enabled
    assert receipt["shoulder_response"]["drive_observed"] is False
    assert receipt["shoulder_response"]["peak_absolute_drive_raw"] == 0


@pytest.mark.parametrize("fault", ["lost_enable_ack", "bad_ack", "no_activation", "read_stall", "interrupt",
                                   "peer_energized", "peer_moved", "shoulder_trip", "stale_camera",
                                   "release_excursion", "disconnect"])
def test_faults_release_without_reenergizing_or_changing_goals(monkeypatch, fault):
    gateway, device, callbacks = setup(monkeypatch, fault)
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "fault" and receipt["errors"]
    assert receipt["enable_attempts"] == 1 and receipt["position_write_attempts"] == 0
    assert device.frames.count(wire(2, 4, 3, 40, 1)) == 1
    post_enable_writes = writes(device)[writes(device).index((2, 40, 1)) + 1:]
    assert post_enable_writes[0] == (2, 40, 0)
    assert device.caps == list(trial.CAPS) and device.goals == list(trial.GOALS)
    assert device.torque == list(trial.OFF) and device.closed
    assert not gateway.connected and not gateway.goal_write_may_have_armed
    if fault == "peer_energized":
        first = receipt["release"]["attempts"][0]
        assert first["priority_torque"] == (1, 0, 0, 0, 0, 0)
        assert first["defensive_torque"] == trial.OFF
        assert first["writes_returned"] == [2, 2, 1, 3, 4, 5, 6]
        release_index = device.frames.index(wire(2, 4, 3, 40, 0), device.frames.index(wire(2, 4, 3, 40, 1)))
        assert device.frames[release_index + 1] == wire(254, 10, 0x82, 40, 1, *trial.IDS)
    if fault == "peer_moved":
        assert receipt["minimum_delta_counts"][2] == -1
    if fault == "release_excursion":
        assert receipt["minimum_delta_counts"][trial.INDEX] == -trial.TRIP_COUNTS
        assert len(receipt["release"]["after"]) == 20
    if fault == "read_stall":
        assert any("host deadline expired" in error for error in receipt["errors"])


@pytest.mark.parametrize("fault", ["stop_failure", "lost_release_reads"])
def test_unverified_release_warns_keeps_reduced_cap_and_attempts_all_peers(monkeypatch, fault):
    gateway, device, callbacks = setup(monkeypatch, fault)
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "fault" and receipt["release"]["panic_announced"]
    assert not receipt["release"]["immediate_all_off"] and not receipt["release"]["all_off_sampled"]
    assert "cap_restore" not in receipt and device.caps == list(trial.LIMITED)
    assert device.closed and not gateway.connected
    assert callbacks["panic"].call_count == 1
    assert device.frames.count(wire(2, 4, 3, 40, 1)) == 1
    after_enable = writes(device)[writes(device).index((2, 40, 1)) + 1:]
    assert {i for i, a, v in after_enable if (a, v) == (40, 0)} == set(trial.IDS)


@pytest.mark.parametrize("annunciator", ["returns", "raises", "blocks"])
def test_failed_priority_verification_alerts_before_defensive_off_packets(monkeypatch, annunciator):
    gateway, device, callbacks = setup(monkeypatch, "peer_energized")
    frames_at_alert = []

    def alert(_message):
        frames_at_alert.append(len(device.frames))
        if annunciator == "raises":
            raise OSError("fixture alert failed")
        if annunciator == "blocks":
            time.sleep(1.0)
            raise AssertionError("The alert deadline failed to interrupt the annunciator")

    callbacks["panic"] = alert
    receipt = trial.execute(gateway, **callbacks)
    priority_off = wire(2, 4, 3, 40, 0)
    torque_bank = wire(254, 10, 0x82, 40, 1, *trial.IDS)
    alert_at, = frames_at_alert
    assert device.frames[alert_at - 2:alert_at] == [priority_off, torque_bank]
    assert device.frames[alert_at:alert_at + 6] == [wire(i, 4, 3, 40, 0) for i in (2, 1, 3, 4, 5, 6)]
    assert device.frames[alert_at + 6] == torque_bank
    release = receipt["release"]
    assert release["panic_announced"] and release.get("panic_returned", False) is (annunciator == "returns")
    if annunciator != "returns":
        error_type = "TimeoutError" if annunciator == "blocks" else "OSError"
        assert any(error.startswith(f"cutoff notice: {error_type}") for error in receipt["errors"])
    assert release["attempts"][0]["defensive_torque"] == trial.OFF
    assert release["immediate_all_off_host_s"] < receipt["host_deadline_s"]
    assert device.torque == list(trial.OFF) and device.closed


def test_ambiguous_staging_ack_never_enables_but_restores_verified_cap(monkeypatch):
    gateway, device, callbacks = setup(monkeypatch, "lost_cap_ack")
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "refused_before_power" and receipt["errors"]
    assert receipt["enable_attempts"] == 0 and receipt["cap_restore"]["caps"] == trial.CAPS
    assert device.closed and device.torque == list(trial.OFF)


def test_torque_reappearing_after_release_aborts_sampling_and_releases_peers(monkeypatch):
    gateway, device, callbacks = setup(monkeypatch, "post_torque")
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "fault" and not receipt["release"]["all_off_sampled"]
    assert receipt["release"]["after"][0]["torque"] == (0, 0, 0, 0, 0, 1)
    assert receipt["release"]["attempts"][-1]["defensive_torque"] == trial.OFF
    assert callbacks["panic"].call_count == 1 and device.torque == list(trial.OFF)


def test_unverified_cap_restore_cannot_report_completion(monkeypatch):
    gateway, device, callbacks = setup(monkeypatch, "ignored_cap_restore")
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "fault" and "cap_restore" not in receipt
    assert device.caps == list(trial.LIMITED) and device.torque == list(trial.OFF)


@pytest.mark.parametrize("fault", ["changed_raw", "changed_cap", "nonzero_current", "wrong_authority",
                                   "stale_camera", "slow_bus"])
def test_live_boundary_is_revalidated_after_authorization(monkeypatch, fault):
    gateway, device, callbacks = setup(monkeypatch)
    before = callbacks["clearance_guard"]
    gate_entered = False

    def authority():
        nonlocal gate_entered
        gate_entered = True
        if fault == "changed_raw":
            device.raw[trial.INDEX] += 1
        if fault == "changed_cap":
            device.caps[trial.INDEX] = trial.CAPS[trial.INDEX]
        if fault == "nonzero_current":
            device.current[trial.INDEX] = 1
        return {} if fault == "wrong_authority" else {"fixture": True}

    def cameras():
        if gate_entered and fault == "stale_camera":
            return dict.fromkeys(trial.CAMERA_IDS, 0.0)
        if gate_entered and fault == "slow_bus":
            device.now += trial.ACTIVATION_BOUNDARY_SECONDS + .01
        return before()

    callbacks.update(clearance_guard=cameras, activation_gate=authority)
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "refused_before_power" and receipt["errors"] and not device.enabled
    assert receipt["cap_restore"]["caps"] == trial.CAPS and device.closed


def test_busy_host_timer_blocks_before_serial_connect(monkeypatch):
    gateway, device, callbacks = setup(monkeypatch)
    monkeypatch.setattr(signal, "getitimer", lambda _: (1.0, 0.0))
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "refused_before_power" and receipt["errors"]
    assert not device.frames


def test_injected_goal_is_rejected_at_transport_during_power(monkeypatch):
    gateway, device, callbacks = setup(monkeypatch)
    cameras = callbacks["clearance_guard"]
    packet = wire(2, 5, 3, 42, 61, 4)

    def inject_goal():
        if device.enabled:
            gateway.follower.bus.port_handler.writePort(packet)
        return cameras()

    callbacks["clearance_guard"] = inject_goal
    receipt = trial.execute(gateway, **callbacks)
    assert receipt["status"] == "fault" and packet not in device.frames
    assert receipt["rejected_frames"][0]["phase"] == "powered"
    assert receipt["rejected_frames"][0]["frame"] == packet
    assert device.torque == list(trial.OFF)


@pytest.mark.parametrize("phase", ["binding", "opening", "stage", "enable", "powered", "release", "restore", "closing"])
def test_transport_allowlist_excludes_position_and_other_activation_shapes(phase):
    forbidden = (wire(2, 5, 3, 42, 61, 4), wire(1, 4, 3, 40, 1), wire(254, 4, 3, 40, 0),
                 wire(254, 6, 0x83, 40, 1, 2, 1), wire(2, 4, 4, 40, 1), wire(254, 2, 5),
                 wire(7, 4, 3, 40, 0), wire(2, 4, 3, 55, 1), wire(2, 5, 3, 48, 51, 0),
                 wire(254, 10, 0x82, 40, 1, 1, 2, 3, 4, 5, 7), wire(2, 4, 2, 44, 3),
                 (*wire(2, 4, 3, 40, 1)[:-1], 0))
    assert not any(trial.frame_allowed(packet, phase) for packet in forbidden)
    assert trial.frame_allowed(wire(2, 4, 3, 40, 1), phase) == (phase == "enable")
    assert trial.frame_allowed(wire(2, 5, 3, 48, 50, 0), phase) == (phase == "stage")
    assert trial.frame_allowed(wire(2, 5, 3, 48, 232, 3), phase) == (phase == "restore")
