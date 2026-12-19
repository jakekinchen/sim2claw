"""Observe one existing gateway sync read. No serial open, transmit or retry."""

from contextlib import contextmanager


STARTUP_REGISTER_BYTES = {
    "Operating_Mode": 1,
    "Torque_Enable": 1,
    "Present_Position": 2,
    "Goal_Position": 2,
    "Lock": 1,
}


def inspect_reply(raw, ids, payload_size):
    """Describe contiguous STS3215 replies up to the first wire discrepancy."""
    width = payload_size + 6
    frames = []
    for i, motor in enumerate(ids):
        frame = raw[width * i : width * (i + 1)]
        if not frame:
            issue = "missing_reply"
        elif len(frame) != width:
            issue = "partial_frame"
        elif frame[:2] != b"\xff\xff":
            issue = "bad_header"
        elif frame[2] != motor:
            issue = "unexpected_id"
        elif frame[3] != payload_size + 2:
            issue = "unexpected_length"
        elif sum(frame[2:]) % 256 != 255:
            issue = "checksum_error"
        elif frame[4]:
            issue = "servo_status_error"
        else:
            frames.append({"id": motor, "payload_hex": frame[5:-1].hex()})
            continue
        return {
            "frames": frames,
            "issue": {"kind": issue, "expected_id": motor, "frame_hex": frame.hex()},
        }
    extra = raw[width * len(ids):]
    return {
        "frames": frames,
        "issue": {"kind": "extra_bytes", "frame_hex": extra.hex()} if extra else None,
    }


def decode_torque_bank(raw, ids):
    """Require one complete, ordered, error-free one-byte status per motor."""
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("Expected six unique motor IDs")
    analysis = inspect_reply(raw, ids, 1)
    if analysis["issue"]:
        raise ValueError(f"Invalid torque reply: {analysis['issue']}")
    values = [int(frame["payload_hex"], 16) for frame in analysis["frames"]]
    if any(value not in (0, 1) for value in values):
        raise ValueError("Invalid torque bit")
    return values


@contextmanager
def capture_reply(port, clock, receipt):
    """Tap received bytes without changing the SDK clock, buffer or result."""
    read = port.readPort
    raw = bytearray()
    chunks = []
    byte_count = 0

    def observe(length):
        nonlocal byte_count
        packet = read(length)
        byte_count += len(packet)
        if packet and len(raw) < 64:
            chunks.append((clock(), len(packet)))
            raw.extend(packet[: 64 - len(raw)])
        return packet

    receipt["start"] = clock()
    port.readPort = observe
    try:
        yield raw
    finally:
        port.readPort = read
        receipt.update(
            end=clock(), rx_hex=raw.hex(), chunks=chunks,
            received_bytes=byte_count, truncated=byte_count > len(raw),
        )
