"""Fail-closed STS3215 hidden multi-turn wrap preflight check and torque-OFF clear.

Background
----------
STS3215 firmware 3.9 maintains a signed multi-turn revolution counter in volatile
RAM even when ``Phase`` bit 4 is cleared (``Phase=12``, single-turn 0..4095 display).
Crossing the ``0 / 4095`` encoder boundary while unpowered or during calibration
without a subsequent 12 V power cycle leaves hidden ``±4096 * N`` counts latched in
RAM.  When torque is later enabled and a single-turn ``Goal_Position`` is written,
the servo unwinds at full speed across ``N`` full revolutions.

This module inspects every motor with **torque strictly OFF**, temporarily enables
``Phase`` bit 4 (``0x10``) to read the signed 15-bit sign-magnitude extended
position, optionally clears wrapped servos via the official STS3215 ``0x0A``
multi-turn reset instruction (which clears volatile RAM without touching EEPROM
or moving the shaft), and unconditionally restores each servo's exact original
``Phase`` byte and ``Lock=1``, verifying byte-for-byte EEPROM invariance and
zero shaft motion.

A packet-level transmit allowlist prevents any torque enable, goal write,
broadcast packet, or unrelated EEPROM write from ever leaving the host.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from .digital_follower import FOLLOWER_ADAPTER_SERIAL, follower_endpoint
from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS
from .sync_session import exclusive_session

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "sim2claw.multiturn_preflight.v1"

ADDR_EEPROM_START = 0
EEPROM_LENGTH = 40
ADDR_PHASE = 18
ADDR_OPERATING_MODE = 33
ADDR_TORQUE_ENABLE = 40
ADDR_LOCK = 55
ADDR_PRESENT_POSITION = 56

PHASE_EXTENDED_BIT = 0x10
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_MULTITURN_RESET = 0x0A

DEFAULT_MOTOR_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
MAX_SHAFT_DRIFT_COUNTS = 2
EEPROM_WRITE_SETTLE_SECONDS = 0.20
RESET_SETTLE_SECONDS = 0.10


def decode_sts3215_sign_magnitude(raw_u16: int) -> int:
    """Decode STS3215 15-bit sign-magnitude position (bit 15 = negative sign)."""
    val = int(raw_u16) & 0xFFFF
    if val & 0x8000:
        return -(val & 0x7FFF)
    return val


def build_multiturn_reset_packet(servo_id: int) -> bytes:
    """Build official STS3215 6-byte ``0x0A`` multi-turn counter reset frame."""
    if not isinstance(servo_id, int) or not 0 <= servo_id <= 253:
        raise PhysicalGatewayError(f"Invalid unicast servo ID: {servo_id!r}")
    checksum = (~(servo_id + 2 + INST_MULTITURN_RESET)) & 0xFF
    return bytes([0xFF, 0xFF, servo_id, 2, INST_MULTITURN_RESET, checksum])


def _default_transport_factory(port: str, expected_serial_number: str) -> tuple[Any, Any, int]:
    import scservo_sdk as scs
    from serial.tools import list_ports

    matches = [
        item
        for item in list_ports.comports()
        if item.device == port
        and item.serial_number == expected_serial_number
        and item.vid == 0x1A86
        and item.pid == 0x55D3
    ]
    if not expected_serial_number or len(matches) != 1:
        raise PhysicalGatewayError("Servo adapter USB identity does not match.")
    handler = scs.PortHandler(port)
    protocol = scs.PacketHandler(0)
    return handler, protocol, int(scs.COMM_SUCCESS)


def _flush_rx(handler: Any) -> None:
    ser = getattr(handler, "ser", None)
    if ser is not None and hasattr(ser, "reset_input_buffer"):
        ser.reset_input_buffer()


def _read_bytes_retry(
    handler: Any,
    protocol: Any,
    comm_success: int,
    servo_id: int,
    address: int,
    length: int,
    *,
    retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> list[int]:
    last_err = None
    for attempt in range(retries):
        _flush_rx(handler)
        data, res, err = protocol.readTxRx(handler, servo_id, address, length)
        if res == comm_success and err == 0 and len(data) == length:
            return [int(b) for b in data]
        last_err = (res, err, len(data) if data is not None else 0)
        if attempt + 1 < retries:
            sleep(0.02)
    raise PhysicalGatewayError(
        f"Failed reading servo ID {servo_id} addr={address} len={length}: {last_err}"
    )


def _write_byte_verified(
    handler: Any,
    protocol: Any,
    comm_success: int,
    servo_id: int,
    address: int,
    value: int,
    *,
    settle_seconds: float,
    sleep: Callable[[float], None],
) -> None:
    """Write a single byte, flush stale bytes, wait for settle, and verify via readback."""
    _flush_rx(handler)
    # EEPROM byte writes can occasionally return COMM_RX_TIMEOUT while committing;
    # flush + settle + readback proves exact register state.
    protocol.write1ByteTxRx(handler, servo_id, address, int(value) & 0xFF)
    sleep(settle_seconds)
    _flush_rx(handler)
    rb = _read_bytes_retry(handler, protocol, comm_success, servo_id, address, 1, sleep=sleep)[0]
    if rb != (int(value) & 0xFF):
        raise PhysicalGatewayError(
            f"Register write verification failed on servo ID {servo_id} addr={address}: "
            f"expected {int(value) & 0xFF}, read back {rb}"
        )


def verify_multiturn_zero(
    port: str,
    expected_serial_number: str = FOLLOWER_ADAPTER_SERIAL,
    *,
    motor_ids: Sequence[int] = DEFAULT_MOTOR_IDS,
    clear_wrapped: bool = False,
    transport_factory: Callable[[str, str], tuple[Any, Any, int]] = _default_transport_factory,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Verify (and optionally clear torque-OFF) hidden multi-turn wraps on STS3215 servos.

    Fails closed (raises ``PhysicalGatewayError``) if:
    - Any servo has ``Torque_Enable != 0`` before or after inspection,
    - Any servo is not STS3215 model 777 or ``Operating_Mode != 0``,
    - Any servo reports non-zero hidden turns when ``clear_wrapped=False``,
    - A ``0x0A`` clear fails to zero hidden turns when ``clear_wrapped=True``,
    - Any of the 40 EEPROM bytes differ before vs after inspection,
    - Any servo moves more than ``MAX_SHAFT_DRIFT_COUNTS`` raw counts,
    - Any unauthorized packet (e.g. Torque_Enable, Goal_Position, broadcast) is attempted.
    """
    ids = tuple(int(i) for i in motor_ids)
    if not ids or len(set(ids)) != len(ids) or any(not 0 <= i <= 253 for i in ids):
        raise PhysicalGatewayError(f"Require distinct unicast servo IDs in [0, 253], got {motor_ids!r}")

    handler, protocol, comm_success = transport_factory(port, expected_serial_number)

    allowed_reads = {
        (3, 2),  # scservo_sdk ping() reads 2-byte Model_Number at address 3
        (ADDR_EEPROM_START, EEPROM_LENGTH),
        (ADDR_PHASE, 1),
        (ADDR_OPERATING_MODE, 1),
        (ADDR_TORQUE_ENABLE, 1),
        (ADDR_LOCK, 1),
        (ADDR_PRESENT_POSITION, 2),
    }
    allowed_phase_values: dict[int, set[int]] = {}
    reset_armed_ids: set[int] = set()
    raw_write_port = handler.writePort
    sent_write_frames = 0
    sent_reset_frames = 0

    def guarded_transmit(packet: Any) -> int:
        nonlocal sent_write_frames, sent_reset_frames
        frame = list(packet)
        valid = (
            len(frame) >= 6
            and frame[:2] == [0xFF, 0xFF]
            and frame[2] in ids
            and len(frame) == frame[3] + 4
            and (sum(frame[2:]) & 0xFF) == 0xFF
        )
        if not valid:
            raise PhysicalGatewayError("Multi-turn preflight rejected malformed or out-of-scope frame.")
        sid = frame[2]
        inst = frame[4]
        if inst == INST_PING and len(frame) == 6 and frame[3] == 2:
            return raw_write_port(packet)
        if inst == INST_READ and len(frame) == 8 and frame[3] == 4 and (frame[5], frame[6]) in allowed_reads:
            return raw_write_port(packet)
        if inst == INST_WRITE and len(frame) == 8 and frame[3] == 4:
            addr, val = frame[5], frame[6]
            if addr == ADDR_LOCK and val in (0, 1):
                sent_write_frames += 1
                return raw_write_port(packet)
            if addr == ADDR_PHASE and val in allowed_phase_values.get(sid, set()):
                sent_write_frames += 1
                return raw_write_port(packet)
            raise PhysicalGatewayError(
                f"Multi-turn preflight blocked unauthorized write to ID {sid} addr={addr} val={val}."
            )
        if inst == INST_MULTITURN_RESET and len(frame) == 6 and frame[3] == 2:
            if not clear_wrapped or sid not in reset_armed_ids:
                raise PhysicalGatewayError(
                    f"Multi-turn preflight blocked unauthorized 0x0A reset on ID {sid}."
                )
            sent_reset_frames += 1
            return raw_write_port(packet)
        raise PhysicalGatewayError(
            f"Multi-turn preflight blocked packet inst=0x{inst:02X} on ID {sid}."
        )

    handler.writePort = guarded_transmit

    per_servo: list[dict[str, Any]] = []
    pre_eeprom: dict[int, list[int]] = {}
    pre_single: dict[int, int] = {}
    orig_phase: dict[int, int] = {}
    opened = False

    try:
        if not handler.openPort():
            raise PhysicalGatewayError(f"Could not open servo port {port}.")
        opened = True
        if not handler.setBaudRate(1_000_000):
            raise PhysicalGatewayError(f"Could not set 1 Mbps baudrate on {port}.")

        # Phase 1: strictly read-only preconditions across ALL servos before ANY write
        for sid in ids:
            model, res, err = protocol.ping(handler, sid)
            if res != comm_success or err != 0 or model != 777:
                raise PhysicalGatewayError(
                    f"Expected STS3215 (model 777) at ID {sid}, got model={model} res={res} err={err}."
                )
            tq = _read_bytes_retry(handler, protocol, comm_success, sid, ADDR_TORQUE_ENABLE, 1, sleep=sleep)[0]
            if tq != 0:
                raise PhysicalGatewayError(
                    f"Refusing multi-turn check: servo ID {sid} has Torque_Enable={tq} (must be 0)."
                )
            op_mode = _read_bytes_retry(handler, protocol, comm_success, sid, ADDR_OPERATING_MODE, 1, sleep=sleep)[0]
            if op_mode != 0:
                raise PhysicalGatewayError(
                    f"Refusing multi-turn check: servo ID {sid} Operating_Mode={op_mode} (expected 0)."
                )
            eeprom = _read_bytes_retry(handler, protocol, comm_success, sid, ADDR_EEPROM_START, EEPROM_LENGTH, sleep=sleep)
            pos_bytes = _read_bytes_retry(handler, protocol, comm_success, sid, ADDR_PRESENT_POSITION, 2, sleep=sleep)
            pre_eeprom[sid] = eeprom
            orig_phase[sid] = eeprom[ADDR_PHASE]
            pre_single[sid] = pos_bytes[0] | (pos_bytes[1] << 8)

        # Phase 2: per-servo extended readback (with guaranteed original-Phase & Lock=1 restoration)
        wrapped_ids: list[dict[str, Any]] = []
        for idx, sid in enumerate(ids):
            joint = ROBOT_JOINTS[idx] if idx < len(ROBOT_JOINTS) else f"id_{sid}"
            base_phase = orig_phase[sid]
            ext_phase = base_phase | PHASE_EXTENDED_BIT
            allowed_phase_values[sid] = {base_phase, ext_phase}

            # Re-verify Torque_Enable=0 right before touching Phase/Lock
            tq_pre = _read_bytes_retry(handler, protocol, comm_success, sid, ADDR_TORQUE_ENABLE, 1, sleep=sleep)[0]
            if tq_pre != 0:
                raise PhysicalGatewayError(f"Servo ID {sid} torque changed to {tq_pre} before Phase toggle.")

            did_reset = False
            ext_before: int
            ext_after: int
            turns_before: int
            turns_after: int
            phase_changed = (base_phase & PHASE_EXTENDED_BIT) == 0

            try:
                if phase_changed:
                    _write_byte_verified(
                        handler, protocol, comm_success, sid, ADDR_LOCK, 0,
                        settle_seconds=0.05, sleep=sleep,
                    )
                    _write_byte_verified(
                        handler, protocol, comm_success, sid, ADDR_PHASE, ext_phase,
                        settle_seconds=EEPROM_WRITE_SETTLE_SECONDS, sleep=sleep,
                    )

                raw_ext_bytes = _read_bytes_retry(
                    handler, protocol, comm_success, sid, ADDR_PRESENT_POSITION, 2, sleep=sleep
                )
                ext_before = decode_sts3215_sign_magnitude(raw_ext_bytes[0] | (raw_ext_bytes[1] << 8))
                # If phase was already extended, single_pos mod 4096 is the reference
                single_ref = pre_single[sid] % 4096
                turns_before = int(round((ext_before - single_ref) / 4096.0))
                ext_after = ext_before
                turns_after = turns_before

                if turns_before != 0:
                    if clear_wrapped:
                        tq_reset = _read_bytes_retry(
                            handler, protocol, comm_success, sid, ADDR_TORQUE_ENABLE, 1, sleep=sleep
                        )[0]
                        if tq_reset != 0:
                            raise PhysicalGatewayError(
                                f"Servo ID {sid} torque changed to {tq_reset} before 0x0A reset."
                            )
                        reset_armed_ids.add(sid)
                        try:
                            pkt = build_multiturn_reset_packet(sid)
                            _flush_rx(handler)
                            handler.writePort(pkt)
                            did_reset = True
                        finally:
                            reset_armed_ids.discard(sid)
                        sleep(RESET_SETTLE_SECONDS)
                        _flush_rx(handler)
                        raw_after_bytes = _read_bytes_retry(
                            handler, protocol, comm_success, sid, ADDR_PRESENT_POSITION, 2, sleep=sleep
                        )
                        ext_after = decode_sts3215_sign_magnitude(
                            raw_after_bytes[0] | (raw_after_bytes[1] << 8)
                        )
                        turns_after = int(round((ext_after - single_ref) / 4096.0))
                    else:
                        wrapped_ids.append(
                            {
                                "id": sid,
                                "joint": joint,
                                "single_raw": pre_single[sid],
                                "extended_raw": ext_before,
                                "hidden_turns": turns_before,
                            }
                        )
            finally:
                if phase_changed:
                    _write_byte_verified(
                        handler, protocol, comm_success, sid, ADDR_PHASE, base_phase,
                        settle_seconds=EEPROM_WRITE_SETTLE_SECONDS, sleep=sleep,
                    )
                _write_byte_verified(
                    handler, protocol, comm_success, sid, ADDR_LOCK, 1,
                    settle_seconds=0.05, sleep=sleep,
                )

            # Post-restore checks on this servo
            post_eeprom = _read_bytes_retry(
                handler, protocol, comm_success, sid, ADDR_EEPROM_START, EEPROM_LENGTH, sleep=sleep
            )
            post_pos_bytes = _read_bytes_retry(
                handler, protocol, comm_success, sid, ADDR_PRESENT_POSITION, 2, sleep=sleep
            )
            post_single = post_pos_bytes[0] | (post_pos_bytes[1] << 8)
            post_tq = _read_bytes_retry(handler, protocol, comm_success, sid, ADDR_TORQUE_ENABLE, 1, sleep=sleep)[0]
            post_lock = _read_bytes_retry(handler, protocol, comm_success, sid, ADDR_LOCK, 1, sleep=sleep)[0]

            eeprom_ok = post_eeprom == pre_eeprom[sid]
            drift = abs(post_single - pre_single[sid])
            per_servo.append(
                {
                    "id": sid,
                    "joint": joint,
                    "single_raw_before": pre_single[sid],
                    "single_raw_after": post_single,
                    "shaft_drift_counts": drift,
                    "phase_original": base_phase,
                    "extended_raw_before": ext_before,
                    "hidden_turns_before": turns_before,
                    "reset_0x0A_sent": did_reset,
                    "extended_raw_after": ext_after,
                    "hidden_turns_after": turns_after,
                    "torque_enable_after": post_tq,
                    "lock_after": post_lock,
                    "eeprom_40b_unchanged": eeprom_ok,
                }
            )
            if not eeprom_ok:
                raise PhysicalGatewayError(
                    f"EEPROM 40-byte invariance violated on servo ID {sid} during multi-turn preflight."
                )
            if post_tq != 0:
                raise PhysicalGatewayError(
                    f"Servo ID {sid} ended multi-turn preflight with Torque_Enable={post_tq} (expected 0)."
                )
            if post_lock != 1:
                raise PhysicalGatewayError(
                    f"Servo ID {sid} ended multi-turn preflight with Lock={post_lock} (expected 1)."
                )
            if drift > MAX_SHAFT_DRIFT_COUNTS:
                raise PhysicalGatewayError(
                    f"Servo ID {sid} moved {drift} counts during torque-OFF multi-turn preflight."
                )
            if clear_wrapped and turns_after != 0:
                raise PhysicalGatewayError(
                    f"0x0A multi-turn reset failed to clear hidden turns on servo ID {sid}: "
                    f"still {turns_after} turns (ext={ext_after}, single={pre_single[sid]})."
                )

        if wrapped_ids and not clear_wrapped:
            summary = ", ".join(
                f"ID {w['id']} ({w['joint']}): {w['hidden_turns']:+d} turn(s) [ext={w['extended_raw']}, norm={w['single_raw']}]"
                for w in wrapped_ids
            )
            raise PhysicalGatewayError(
                f"Hidden STS3215 multi-turn wrap detected before arming: {summary}. "
                "Refusing to energize. Run torque-OFF clear (clear_wrapped=True) or power-cycle 12 V."
            )

        return {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "port": port,
            "adapter_serial_number": expected_serial_number,
            "clear_wrapped": bool(clear_wrapped),
            "all_torque_off": all(s["torque_enable_after"] == 0 for s in per_servo),
            "all_eeprom_unchanged": all(s["eeprom_40b_unchanged"] for s in per_servo),
            "all_hidden_turns_zero_after": all(s["hidden_turns_after"] == 0 for s in per_servo),
            "motion_commands_sent": 0,
            "phase_lock_writes_sent": sent_write_frames,
            "multiturn_resets_sent": sent_reset_frames,
            "servos": per_servo,
            "passed": True,
        }
    finally:
        if opened:
            handler.closePort()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sim2claw-multiturn-preflight",
        description="Verify (or torque-OFF clear) hidden STS3215 multi-turn counter wraps before arming.",
    )
    parser.add_argument(
        "--clear-wrapped",
        action="store_true",
        help="Send official STS3215 0x0A reset (with torque strictly OFF) to any wrapped servo IDs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save the JSON preflight receipt.",
    )
    args = parser.parse_args(argv)
    with exclusive_session(ROOT):
        port, _ = follower_endpoint()
        receipt = verify_multiturn_zero(port, clear_wrapped=bool(args.clear_wrapped))
    text = json.dumps(receipt, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
