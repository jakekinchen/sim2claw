"""Install a measured follower profile without writing torque or position goals."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS


CALIBRATION_FIELDS = {"range_min": 9, "range_max": 11, "homing_offset": 31}
CALIBRATABLE_JOINTS = {"shoulder_lift", "elbow_flex", "wrist_flex"}
SERVO_IDS = tuple(range(1, len(ROBOT_JOINTS) + 1))
EEPROM_SETTLE_SECONDS = 0.08
READ_RETRY_SECONDS = 0.03


def _load_profile(path: Path, expected_sha256: str) -> tuple[bytes, dict]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise PhysicalGatewayError(f"Profile does not match the expected SHA-256: {path}")
    profile = json.loads(data)
    if not isinstance(profile, dict) or set(profile) != set(ROBOT_JOINTS):
        raise PhysicalGatewayError("Expected the complete SO-101 joint mapping.")
    for motor_id, joint in enumerate(ROBOT_JOINTS, 1):
        row = profile[joint]
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "drive_mode", *CALIBRATION_FIELDS}
            or any(type(value) is not int for value in row.values())
            or row["id"] != motor_id
            or row["drive_mode"] != 0
            or not -2047 <= row["homing_offset"] <= 2047
            or not 0 <= row["range_min"] < row["range_max"] <= 4095
        ):
            raise PhysicalGatewayError(f"Invalid calibration row: {joint}.")
    return data, profile


def _words(row: dict) -> dict[int, int]:
    words = {address: row[field] for field, address in CALIBRATION_FIELDS.items()}
    if words[31] < 0:
        words[31] = 0x800 | abs(words[31])
    return words


@contextmanager
def _owned_follower_port(port: str, serial_number: str, session_lock: Path):
    import fcntl
    import termios

    import scservo_sdk as scs
    from serial.tools import list_ports

    matches = [
        row for row in list_ports.comports()
        if row.device == port and row.serial_number == serial_number
        and row.vid == 0x1A86 and row.pid == 0x55D3
    ]
    if not serial_number or len(matches) != 1 or not port.startswith("/dev/cu."):
        raise PhysicalGatewayError("Follower adapter USB identity does not match.")
    alias = port.replace("/cu.", "/tty.", 1)
    with session_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owned = subprocess.run(
            ["/usr/sbin/lsof", "-nP", "-t", port, alias],
            capture_output=True, timeout=3,
        )
        if owned.returncode != 1 or owned.stdout.strip() or owned.stderr.strip():
            raise PhysicalGatewayError("Could not establish exclusive follower bus access.")
        handler = scs.PortHandler(port)
        try:
            if not handler.setBaudRate(1_000_000):
                raise PhysicalGatewayError("Could not open the follower adapter at 1 Mbps.")
            fcntl.ioctl(handler.ser.fileno(), termios.TIOCEXCL)
            yield handler, scs.PacketHandler(0)
        finally:
            if handler.is_open:
                handler.closePort()


class _CalibrationBus:
    def __init__(self, handler, protocol, writes: list):
        self.handler, self.protocol, self.writes = handler, protocol, writes
        self.pending_write = None
        self.transmit = handler.writePort
        handler.writePort = self._guarded_transmit

    def _guarded_transmit(self, packet):
        frame = list(packet)
        if (
            len(frame) < 6 or frame[:2] != [255, 255] or frame[2] not in SERVO_IDS
            or frame[3] != len(frame) - 4 or sum(frame[2:]) & 255 != 255
        ):
            raise PhysicalGatewayError("Invalid calibration packet.")
        operation = frame[4]
        if operation == 3 and tuple(frame[2:-1]) == self.pending_write:
            self.pending_write = None
            self.writes.append(frame)
        elif not (
            operation == 2 and len(frame) == 8 and tuple(frame[5:7]) in {
                (3, 2), (0, 40), (40, 1), (55, 1), (56, 15), (9, 2), (11, 2), (31, 2),
            }
        ):
            raise PhysicalGatewayError("Calibration gateway rejected an unapproved packet.")
        return self.transmit(packet)

    def read(self, servo_id: int, address: int, size: int) -> bytes:
        for attempt in range(3):
            if attempt:
                time.sleep(READ_RETRY_SECONDS)
            # A tardy write ACK has the same ID but no read payload.
            self.handler.ser.reset_input_buffer()
            request = [0, 0, servo_id, 4, 2, address, size, 0]
            response, status, error = self.protocol.txRxPacket(self.handler, request)
            if error:
                raise PhysicalGatewayError(f"Servo {servo_id} reported an error reading register {address}.")
            if (status == 0 and response is not None and len(response) == size + 6
                and response[2:4] == [servo_id, size + 2]):
                return bytes(response[5:-1])
        raise PhysicalGatewayError(f"Servo {servo_id} register {address} did not read back.")

    def torque_off(self):
        if any(self.read(servo_id, 40, 1) != b"\x00" for servo_id in SERVO_IDS):
            raise PhysicalGatewayError("Every follower servo must report torque off.")

    def snapshot(self, servo_id: int) -> dict:
        if int.from_bytes(self.read(servo_id, 3, 2), "little") != 777:
            raise PhysicalGatewayError(f"Servo {servo_id} identity check failed.")
        config = self.read(servo_id, 0, 40)
        torque = self.read(servo_id, 40, 1)[0]
        lock = self.read(servo_id, 55, 1)[0]
        feedback = self.read(servo_id, 56, 15)
        position = int.from_bytes(feedback[:2], "little")
        if (
            config[5] != servo_id or config[33] != 0 or torque != 0
            or lock not in (0, 1) or feedback[9:11] != b"\x00\x00"
            or position > 4095
        ):
            raise PhysicalGatewayError(f"Servo {servo_id} must be stationary, healthy and torque off in position mode.")
        return {
            "words": {address: int.from_bytes(config[address:address + 2], "little")
                      for address in CALIBRATION_FIELDS.values()},
            "lock": lock, "position": position,
        }

    def write_verified(self, servo_id: int, address: int, value: int):
        self.torque_off()
        size = 1 if address == 55 and value in (0, 1) else 2
        if size == 2 and address not in CALIBRATION_FIELDS.values():
            raise PhysicalGatewayError("Invalid calibration register.")
        data = value.to_bytes(size, "little")
        self.pending_write = (servo_id, size + 3, 3, address, *data)
        try:
            _, device_error = self.protocol.writeTxRx(
                self.handler, servo_id, address, size, list(data)
            )
        finally:
            self.pending_write = None
        if device_error:
            raise PhysicalGatewayError(f"Servo {servo_id} reported an error writing register {address}.")
        # The readback resolves even a missing acknowledgement without retrying the write.
        time.sleep(EEPROM_SETTLE_SECONDS)
        if self.read(servo_id, address, size) != data:
            raise PhysicalGatewayError(f"Servo {servo_id} register {address} write did not verify.")


def _update_servo(bus, servo_id: int, current: dict, words: dict, final_lock: int):
    if current["words"] != words:
        if current["lock"]:
            bus.write_verified(servo_id, 55, 0)
        for address, value in words.items():
            if current["words"][address] != value:
                bus.write_verified(servo_id, address, value)
        if final_lock:
            bus.write_verified(servo_id, 55, final_lock)
    elif current["lock"] != final_lock:
        bus.write_verified(servo_id, 55, final_lock)


def _resume_install_state(receipt, report, baseline, candidate, before):
    """Admit only previously recorded transitions from the same two profiles."""
    identity_fields = ("port", "serial_number", "baseline_sha256", "candidate_sha256")
    if (
        receipt["status"] != "failed"
        or any(receipt[key] != report[key] for key in identity_fields)
        or set(receipt["before"]) != set(ROBOT_JOINTS)
    ):
        raise PhysicalGatewayError("Resume receipt does not identify this failed installation.")
    transmitted = {
        (frame[2], frame[5], int.from_bytes(bytes(frame[6:-1]), "little"))
        for frame in receipt["writes"]
        if len(frame) in (8, 9) and frame[4] == 3
    }
    original = {}
    for joint in ROBOT_JOINTS:
        prior = receipt["before"][joint]
        current = before[joint]
        motor = baseline[joint]["id"]
        old = _words(baseline[joint])
        new = _words(candidate[joint])
        if {int(address): value for address, value in prior["words"].items()} != old:
            raise PhysicalGatewayError("Resume receipt has a different original calibration.")
        for address, value in current["words"].items():
            if value != old[address] and (value != new[address] or (motor, address, value) not in transmitted):
                raise PhysicalGatewayError(f"Unexpected live calibration during resume: {joint}.")
        lock = prior["lock"]
        if lock not in (0, 1) or (lock != current["lock"] and (motor, 55, current["lock"]) not in transmitted):
            raise PhysicalGatewayError(f"Unexpected EEPROM lock during resume: {joint}.")
        original[joint] = {"words": old, "lock": lock}
    return original


def install_follower_calibration(
    port: str, serial_number: str, *, saved_path: Path, candidate_path: Path,
    baseline_sha256: str, candidate_sha256: str, session_lock: Path, receipt_dir: Path,
    resume_receipt: Path | None = None,
) -> dict:
    """Verify and apply a measured profile to three follower joints with torque off."""
    baseline_bytes, baseline = _load_profile(saved_path, baseline_sha256)
    candidate_bytes, candidate = _load_profile(candidate_path, candidate_sha256)
    changed = [joint for joint in ROBOT_JOINTS if baseline[joint] != candidate[joint]]
    if not changed or set(changed) - CALIBRATABLE_JOINTS:
        raise PhysicalGatewayError("Expected changes to shoulder lift, elbow flex or wrist flex only.")
    for joint in changed:
        old, new = baseline[joint], candidate[joint]
        if max(old["range_min"], new["range_min"]) >= min(old["range_max"], new["range_max"]):
            raise PhysicalGatewayError(f"Non-overlapping encoder intervals for {joint}.")

    receipt_dir.mkdir()
    (receipt_dir / "baseline.json").write_bytes(baseline_bytes)
    (receipt_dir / "candidate.json").write_bytes(candidate_bytes)
    report = {
        "status": "failed", "port": port, "serial_number": serial_number,
        "baseline_sha256": baseline_sha256, "candidate_sha256": candidate_sha256,
        "changed_joints": changed, "writes": [], "restoration_errors": {},
        "motion_commands_sent": 0, "torque_writes_sent": 0,
    }
    previous = json.loads(resume_receipt.read_bytes()) if resume_receipt is not None else None
    if previous is not None:
        report["resumed_from"] = str(resume_receipt)
    receipt_path = receipt_dir / "installation.json"
    receipt_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        with _owned_follower_port(port, serial_number, session_lock) as (handler, protocol):
            bus = _CalibrationBus(handler, protocol, report["writes"])
            before = {joint: bus.snapshot(row["id"]) for joint, row in baseline.items()}
            report["live_before"] = before
            originals = before
            if previous is not None:
                originals = _resume_install_state(previous, report, baseline, candidate, before)
                report["writes"].extend(previous["writes"])
            report["before"] = originals
            expected_positions = {}
            for joint in ROBOT_JOINTS:
                old, new = baseline[joint], candidate[joint]
                live = before[joint]
                if previous is None and live["words"] != _words(old):
                    raise PhysicalGatewayError(f"Live calibration does not match {joint} baseline.")
                offset = new["homing_offset"] if live["words"][31] == _words(new)[31] else old["homing_offset"]
                position = (live["position"] + offset - new["homing_offset"]) % 4096
                if not new["range_min"] <= position <= new["range_max"]:
                    raise PhysicalGatewayError(f"Current {joint} pose falls outside the candidate range.")
                expected_positions[joint] = position
            report["expected_positions"] = expected_positions
            receipt_path.write_text(json.dumps(report, indent=2) + "\n")
            attempted = report["attempted_joints"] = [
                joint for joint in changed
                if (before[joint]["words"], before[joint]["lock"])
                != (originals[joint]["words"], originals[joint]["lock"])
            ]
            commit_started = False
            try:
                for joint in changed:
                    servo_id = baseline[joint]["id"]
                    current = bus.snapshot(servo_id)
                    initial = before[joint]
                    if (current["words"] != initial["words"]
                        or current["lock"] != initial["lock"]
                        or abs(current["position"] - initial["position"]) > 8):
                        raise PhysicalGatewayError(f"{joint} changed before its calibration update.")
                    if joint not in attempted:
                        attempted.append(joint)
                    receipt_path.write_text(json.dumps(report, indent=2) + "\n")
                    _update_servo(bus, servo_id, current, _words(candidate[joint]), originals[joint]["lock"])
                time.sleep(0.10)
                after = {joint: bus.snapshot(row["id"]) for joint, row in candidate.items()}
                report["after"] = after
                for joint, snapshot in after.items():
                    if (snapshot["words"] != _words(candidate[joint])
                        or snapshot["lock"] != originals[joint]["lock"]
                        or abs(snapshot["position"] - expected_positions[joint]) > 8
                        or not candidate[joint]["range_min"] <= snapshot["position"] <= candidate[joint]["range_max"]):
                        raise PhysicalGatewayError(f"Post-installation verification failed for {joint}.")
                if saved_path.read_bytes() != baseline_bytes:
                    raise PhysicalGatewayError("Saved calibration changed during installation.")
                with tempfile.NamedTemporaryFile(dir=saved_path.parent, delete=False) as stage:
                    staged = Path(stage.name)
                    try:
                        stage.write(candidate_bytes)
                        stage.flush()
                        os.fsync(stage.fileno())
                        commit_started = True
                        os.replace(staged, saved_path)
                    finally:
                        staged.unlink(missing_ok=True)
                report["status"] = "installed_and_verified_torque_off"
            except BaseException:
                # After publishing a fully verified profile, hardware and file
                # must stay together even if interrupted during cleanup.
                if commit_started and saved_path.read_bytes() == candidate_bytes:
                    report["status"] = "installed_and_verified_torque_off"
                    raise
                for joint in reversed(attempted):
                    servo_id = baseline[joint]["id"]
                    original = originals[joint]
                    try:
                        current = bus.snapshot(servo_id)
                        _update_servo(bus, servo_id, current, original["words"], original["lock"])
                        restored = bus.snapshot(servo_id)
                        if (restored["words"], restored["lock"]) != (original["words"], original["lock"]):
                            raise PhysicalGatewayError("Original calibration or lock did not verify.")
                    except Exception as error:
                        report["restoration_errors"][joint] = str(error)
                raise
    except Exception as error:
        if report["status"] == "installed_and_verified_torque_off":
            report["status"] = "installed_cleanup_failed"
        report["error"] = str(error)
    finally:
        receipt_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
