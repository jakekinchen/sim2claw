from types import SimpleNamespace

import pytest
from test_digital_follower import PARK, all_off, build

from sim2claw.torque_readback import STARTUP_REGISTER_BYTES, capture_reply, decode_torque_bank

IDS = list(range(1, 7))


def reply(motor, error=0, bit=0, width=1):
    body = bytes([motor, width + 2, error]) + bit.to_bytes(width, "little")
    return b"\xff\xff" + body + bytes([~sum(body) & 255])


def wire_reads(monkeypatch, bus, mutate=lambda _reg, data: data):
    """Attach reply bytes to the simulated bus's raw group and unicast reads."""
    port = bus.port_handler
    incoming = b""
    monkeypatch.setattr(port, "readPort", lambda _: incoming, raising=False)
    original = bus.sync_read

    def receive(data):
        nonlocal incoming
        incoming = data
        port.readPort(len(data))

    def sync(register, **kwargs):
        if register in STARTUP_REGISTER_BYTES:
            width = STARTUP_REGISTER_BYTES[register]
            data = b"".join(reply(m.id, bit=bus.state[register][joint], width=width)
                            for joint, m in bus.motors.items())
            receive(mutate(register, data))
        return original(register, **kwargs)

    def read(register, joint, **kwargs):
        value = bus.state[register][joint]
        receive(reply(bus.motors[joint].id, bit=value, width=STARTUP_REGISTER_BYTES[register]))
        return value

    monkeypatch.setattr(bus, "sync_read", sync)
    monkeypatch.setattr(bus, "read", read, raising=False)


def test_split_receive_and_restore():
    raw = b"".join(map(reply, IDS))
    pieces = iter([raw[:1], b"", raw[1:]])

    def read(_):
        return next(pieces)

    port = SimpleNamespace(readPort=read)
    receipt = {}
    with capture_reply(port, lambda: 1.0, receipt) as data:
        for _ in range(3):
            port.readPort(42)
    assert port.readPort is read
    assert decode_torque_bank(data, IDS) == [0] * 6
    assert receipt["rx_hex"] == raw.hex()


@pytest.mark.parametrize(
    "last",
    [
        b"",
        reply(6)[:5],
        reply(5),
        reply(6, 1),
        reply(6, 0, 2),
        reply(6) + b"x",
        reply(6)[:-1] + b"\0",
    ],
)
def test_bad_bank(last):
    with pytest.raises(ValueError):
        decode_torque_bank(b"".join(map(reply, IDS[:-1])) + last, IDS)


def test_disarmed_diagnostic(monkeypatch):
    gateway, bus, follower, _, _ = build(monkeypatch, goal=PARK)
    monkeypatch.setattr(
        bus, "read", lambda reg, j, **kw: bus.state[reg][j], raising=False
    )
    samples = []
    gateway.check_disarmed_bus(samples, 3)
    assert len(samples) == 3 and not follower.commands
    assert bus.log.count("write Torque_Enable=0") == 3
    assert "write Torque_Enable=1" not in bus.log and all_off(bus)
    assert not gateway.connected


@pytest.mark.parametrize("fault", ["missing", "off", "slow", "ok"])
def test_individual_verification_then_group_required(monkeypatch, fault):
    from test_digital_follower import ROUTE

    from sim2claw.physical_gateway import PhysicalGatewayError

    gateway, bus, follower, _, clock = build(monkeypatch, goal=PARK)
    calls = []
    wire_reads(monkeypatch, bus)
    unicast = bus.read

    def read(reg, joint, **kw):
        assert kw == {"normalize": False, "num_retry": 0}
        calls.append(joint)
        if len(calls) == 2:
            if fault == "missing":
                raise ConnectionError("missing")
            if fault == "off":
                return 0
            if fault == "slow":
                clock.sleep(0.016)
        return unicast(reg, joint, **kw)

    monkeypatch.setattr(bus, "read", read)
    old = bus.sync_read

    def sync(reg, **kw):
        if (
            reg == "Torque_Enable"
            and any(bus.state["Torque_Enable"].values())
            and calls
        ):
            assert len(calls) == 6
        return old(reg, **kw)

    monkeypatch.setattr(bus, "sync_read", sync)
    if fault == "ok":
        info = gateway.arm_digital_leader(route=ROUTE)
        phase = info["arm_goal_readback"]["phases"][-1]
        assert len(phase["individual_torque"]) == 6 and phase["torque"] == [1] * 6
        gateway.release_with_trace()
    else:
        with pytest.raises(PhysicalGatewayError, match="activation_readback"):
            gateway.arm_digital_leader(route=ROUTE)
        assert len(calls) == 2
    assert all_off(bus) and not follower.commands


@pytest.mark.parametrize(
    ("tail", "issue", "expected_id"),
    [
        (b"", "missing_reply", 2),
        (reply(2, bit=1)[:5], "partial_frame", 2),
        (reply(2, bit=1) + reply(3, bit=1)[:-1] + b"\x00", "checksum_error", 3),
    ],
)
def test_fault_receipt_keeps_raw_startup_reply_and_stops(monkeypatch, tail, issue, expected_id):
    from test_digital_follower import ROUTE

    from sim2claw.physical_gateway import PhysicalGatewayError

    gateway, bus, follower, _, _ = build(monkeypatch, goal=PARK)
    def mutate(register, data):
        if register == "Torque_Enable" and any(bus.state[register].values()):
            return reply(1, bit=1) + tail
        return data

    wire_reads(monkeypatch, bus, mutate)
    original = bus.sync_read

    def sync(register, **kwargs):
        result = original(register, **kwargs)
        if register == "Torque_Enable" and any(bus.state[register].values()):
            raise ConnectionError("Incorrect status packet")
        return result

    monkeypatch.setattr(bus, "sync_read", sync)
    with pytest.raises(PhysicalGatewayError, match="activation_readback") as error:
        gateway.arm_digital_leader(route=ROUTE)
    phase = error.value.details["arm_goal_readback"]["phases"][-1]
    wire = phase["torque_reply"]
    assert wire["rx_hex"] == (reply(1, bit=1) + tail).hex()
    assert wire["issue"]["kind"] == issue
    assert wire["issue"]["expected_id"] == expected_id
    assert wire["chunks"] and wire["end"] >= wire["start"]
    assert bus.log.count("write Torque_Enable=1") == 1
    assert all_off(bus) and not follower.commands


@pytest.mark.parametrize("fault", ["missing", "status", "different_payload"])
def test_passive_position_wire_fault_refuses_even_when_sdk_values_look_complete(monkeypatch, fault):
    from test_digital_follower import ROUTE

    from sim2claw.physical_gateway import PhysicalGatewayError

    gateway, bus, follower, _, _ = build(monkeypatch, goal=PARK)
    final_frame = {
        "missing": b"",
        "status": reply(6, error=1, bit=PARK[-1], width=2),
        "different_payload": reply(6, bit=PARK[-1] + 1, width=2),
    }[fault]
    wire_reads(monkeypatch, bus, lambda reg, data: data[:-8] + final_frame if reg == "Present_Position" else data)
    with pytest.raises(PhysicalGatewayError, match="Present_Position .*wire reply") as failed:
        gateway.arm_digital_leader(route=ROUTE)
    assert not failed.value.details["activation_attempted"]
    assert not bus.log and not follower.commands and all_off(bus)
