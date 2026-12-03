from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json

import pytest
import scservo_sdk as scs

from sim2claw import follower_calibration_gateway as installer
from sim2claw.physical_gateway import PhysicalGatewayError, ROBOT_JOINTS
from test_isolated_servo_read_only import FakePort, FakeSerial


class FollowerSerial(FakeSerial):
    def __init__(self, profile):
        super().__init__()
        self.motors = {}
        self.fail = None
        self.lose_ack = None
        self.device_error = None
        for row in profile.values():
            servo_id = row["id"]
            registers = bytearray(80)
            registers[3:5] = b"\x09\x03"
            registers[5] = servo_id
            for address, value in installer._words(row).items():
                registers[address:address + 2] = value.to_bytes(2, "little")
            registers[55] = 1
            registers[56:58] = (2000).to_bytes(2, "little")
            self.motors[servo_id] = registers

    def write(self, packet):
        frame = list(packet)
        self.frames.append(frame)
        servo_id, command = frame[2], frame[4]
        registers = self.motors[servo_id]
        data = []
        if command == 2:
            data = list(registers[frame[5]:frame[5] + frame[6]])
        elif command == 3:
            address, payload = frame[5], bytes(frame[6:-1])
            assert registers[40] == 0
            assert address in (9, 11, 31, 55)
            assert address == 55 or registers[55] == 0
            if (servo_id, address) != self.fail:
                if address == 31:
                    decode = lambda v: -(v & 0x7FF) if v & 0x800 else v
                    before = decode(int.from_bytes(registers[31:33], "little"))
                    after = decode(int.from_bytes(payload, "little"))
                    position = int.from_bytes(registers[56:58], "little")
                    registers[56:58] = ((position + before - after) % 4096).to_bytes(2, "little")
                registers[address:address + len(payload)] = payload
            if (servo_id, address) == self.lose_ack:
                return len(frame)
        error = 4 if command == 3 and (servo_id, frame[5]) == self.device_error else 0
        response = [255, 255, servo_id, len(data) + 2, error, *data]
        response.append((~sum(response[2:])) & 255)
        self.pending = bytes(response)
        return len(frame)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    original = {
        joint: {"id": servo_id, "drive_mode": 0, "range_min": 800,
                "range_max": 3100, "homing_offset": 100}
        for servo_id, joint in enumerate(ROBOT_JOINTS, 1)
    }
    measured = deepcopy(original)
    for joint in ("shoulder_lift", "elbow_flex", "wrist_flex"):
        measured[joint].update(range_min=950, range_max=3050, homing_offset=-250)
    saved, candidate = tmp_path / "saved.json", tmp_path / "candidate.json"
    saved.write_text(json.dumps(original))
    candidate.write_text(json.dumps(measured))
    port = FakePort()
    port.ser = FollowerSerial(original)

    @contextmanager
    def owned(*_args):
        port.writePort = FakePort.writePort.__get__(port, FakePort)
        port.setBaudRate(1_000_000)
        try:
            yield port, scs.PacketHandler(0)
        finally:
            port.closePort()

    monkeypatch.setattr(installer, "_owned_follower_port", owned)
    monkeypatch.setattr(installer, "EEPROM_SETTLE_SECONDS", 0)
    options = {
        "saved_path": saved, "candidate_path": candidate,
        "baseline_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "session_lock": tmp_path / "lock", "receipt_dir": tmp_path / "receipt",
    }
    return port, options


def test_installs_exact_profile_and_restores_locks(bench):
    port, options = bench
    port.ser.lose_ack = (2, 31)
    report = installer.install_follower_calibration("/dev/test", "known", **options)
    assert report["status"] == "installed_and_verified_torque_off"
    assert options["saved_path"].read_bytes() == options["candidate_path"].read_bytes()
    writes = [packet for packet in port.ser.frames if packet[4] == 3]
    assert {packet[2] for packet in writes} == {2, 3, 4}
    assert {packet[5] for packet in writes} == {9, 11, 31, 55}
    assert sum(packet[2] == 2 and packet[5] == 31 for packet in writes) == 1
    assert port.ser.motors[2][31:33] == b"\xfa\x08"
    assert all(r[55] == 1 and r[40] == 0 for r in port.ser.motors.values())
    assert not port.is_open


@pytest.mark.parametrize("issue", ["torque", "wrong_calibration", "outside_range"])
def test_refuses_failed_preflight_without_sending_writes(bench, issue):
    port, options = bench
    if issue == "torque":
        port.ser.motors[6][40] = 1
    elif issue == "wrong_calibration":
        port.ser.motors[4][31] = 0
    else:
        port.ser.motors[4][56:58] = (3500).to_bytes(2, "little")
    report = installer.install_follower_calibration("/dev/test", "known", **options)
    assert report["status"] == "failed"
    assert not report["writes"] and all(f[4] != 3 for f in port.ser.frames)
    assert not port.is_open


def test_restores_partial_install_and_keeps_saved_profile(bench):
    port, options = bench
    baseline = options["saved_path"].read_bytes()
    before = {i: bytes(row) for i, row in port.ser.motors.items()}
    port.ser.fail = (3, 11)
    report = installer.install_follower_calibration("/dev/test", "known", **options)
    assert report["status"] == "failed"
    assert "write did not verify" in report["error"]
    assert report["restoration_errors"] == {}
    assert options["saved_path"].read_bytes() == baseline
    assert {i: bytes(row) for i, row in port.ser.motors.items()} == before
    assert not port.is_open


def test_transforms_a_wrapped_position(bench):
    port, options = bench
    port.ser.motors[2][56:58] = (4010).to_bytes(2, "little")
    candidate = options["candidate_path"]
    data = json.loads(candidate.read_bytes())
    data["shoulder_lift"]["range_min"] = 200
    candidate.write_text(json.dumps(data))
    options["candidate_sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    report = installer.install_follower_calibration("/dev/test", "known", **options)
    assert report["status"] == "installed_and_verified_torque_off"
    assert report["after"]["shoulder_lift"]["position"] == 264


def test_device_status_error_rolls_back_even_when_write_took_effect(bench):
    port, options = bench
    # Inject the servo status error only on the candidate write.
    original_write = port.ser.write

    def write(packet):
        port.ser.device_error = (
            (2, 31) if list(packet[2:8]) == [2, 5, 3, 31, 250, 8] else None
        )
        return original_write(packet)

    port.ser.write = write
    report = installer.install_follower_calibration("/dev/test", "known", **options)
    assert report["error"] == "Servo 2 reported an error writing register 31."
    assert report["restoration_errors"] == {}
    assert port.ser.motors[2][31:33] == b"d\x00"


def test_interrupted_after_replace_retains_verified_hardware_and_file(bench, monkeypatch):
    port, options = bench
    replace = installer.os.replace

    def replace_and_interrupt(source, destination):
        replace(source, destination)
        raise KeyboardInterrupt

    monkeypatch.setattr(installer.os, "replace", replace_and_interrupt)
    with pytest.raises(KeyboardInterrupt):
        installer.install_follower_calibration("/dev/test", "known", **options)
    report = json.loads((options["receipt_dir"] / "installation.json").read_bytes())
    assert report["status"] == "installed_and_verified_torque_off"
    assert options["saved_path"].read_bytes() == options["candidate_path"].read_bytes()
    assert port.ser.motors[2][31:33] == b"\xfa\x08"


def test_packet_guard_rejects_a_goal_write(bench):
    port, _ = bench
    port.setBaudRate(1_000_000)
    protocol = scs.PacketHandler(0)
    installer._CalibrationBus(port, protocol, [])
    with pytest.raises(PhysicalGatewayError, match="unapproved packet"):
        protocol.writeTxRx(port, 2, 42, 2, [0, 0])
    assert port.ser.frames == []


@pytest.mark.parametrize("address,size", [(9, 2), (55, 1)])
def test_verification_retries_reads_only_after_a_short_reply(bench, monkeypatch, address, size):
    port, options = bench
    original = port.ser.write
    short_reply_pending = False
    injected = False

    def delayed_reply(packet):
        nonlocal short_reply_pending, injected
        result = original(packet)
        if packet[2] == 2 and packet[4] == 3 and packet[5] == address and not injected:
            short_reply_pending = True
        elif short_reply_pending and list(packet[2:7]) == [2, 4, 2, address, size]:
            port.ser.pending = bytes([255, 255, 2, 2, 0, 251])
            short_reply_pending = False
            injected = True
        return result

    monkeypatch.setattr(port.ser, "write", delayed_reply)
    report = installer.install_follower_calibration("/dev/test", "known", **options)
    assert report["status"] == "installed_and_verified_torque_off"
    assert injected
    if address == 9:
        assert sum(p[2:6] == [2, 5, 3, 9] for p in port.ser.frames) == 1
        assert sum(p[2:7] == [2, 4, 2, 9, 2] for p in port.ser.frames) == 2
    else:
        assert [p[6] for p in port.ser.frames if p[2:6] == [2, 4, 3, 55]] == [0, 1]


@pytest.mark.parametrize("was_recorded", [True, False])
def test_resume_requires_recorded_partial_state(bench, was_recorded):
    port, options = bench
    port.ser.fail = (2, 11)
    initial = installer.install_follower_calibration("/dev/test", "known", **options)
    assert initial["status"] == "failed"
    baseline_receipt = options["receipt_dir"] / "installation.json"
    # Recreate the verified state of an interrupted attempt in which the
    # shoulder minimum was changed and its restoration never reached the bus.
    shoulder = port.ser.motors[2]
    shoulder[9:11] = (950).to_bytes(2, "little")
    if not was_recorded:
        shoulder[9:11] = (952).to_bytes(2, "little")
    port.ser.fail = None
    port.ser.frames.clear()
    options["receipt_dir"] = options["receipt_dir"].parent / "resume"
    report = installer.install_follower_calibration(
        "/dev/test", "known", resume_receipt=baseline_receipt, **options
    )
    new_writes = [packet for packet in port.ser.frames if packet[4] == 3]
    if was_recorded:
        assert report["status"] == "installed_and_verified_torque_off"
        assert not any(packet[2] == 2 and packet[5] == 9 for packet in new_writes)
    else:
        assert report["status"] == "failed"
        assert new_writes == []
