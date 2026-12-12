"""Offline unit tests for fail-closed STS3215 multi-turn wrap preflight."""

from __future__ import annotations

from dataclasses import dataclass, field
import pytest

from sim2claw.multiturn_preflight import (
    ADDR_LOCK,
    ADDR_OPERATING_MODE,
    ADDR_PHASE,
    ADDR_PRESENT_POSITION,
    ADDR_TORQUE_ENABLE,
    INST_MULTITURN_RESET,
    INST_WRITE,
    PHASE_EXTENDED_BIT,
    build_multiturn_reset_packet,
    decode_sts3215_sign_magnitude,
    verify_multiturn_zero,
)
from sim2claw.physical_gateway import PhysicalGatewayError


def _encode_sign_magnitude(val: int) -> tuple[int, int]:
    if val < 0:
        u16 = 0x8000 | (abs(val) & 0x7FFF)
    else:
        u16 = val & 0x7FFF
    return u16 & 0xFF, (u16 >> 8) & 0xFF


@dataclass
class FakeServo:
    servo_id: int
    single_pos: int
    hidden_turns: int = 0
    torque_enable: int = 0
    operating_mode: int = 0
    lock: int = 1
    phase: int = 12
    model: int = 777
    fail_reset: bool = False
    mutate_eeprom_byte: bool = False
    drift_on_restore: int = 0
    eeprom: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.eeprom:
            self.eeprom = [0] * 40
            self.eeprom[3] = 9
            self.eeprom[4] = 3
            self.eeprom[5] = self.servo_id
            self.eeprom[ADDR_PHASE] = self.phase
            self.eeprom[ADDR_OPERATING_MODE] = self.operating_mode


class FakeHandler:
    def __init__(self, servos: dict[int, FakeServo]) -> None:
        self.servos = servos
        self.opened = False
        self.closed = False
        self.baud = None
        self.frames: list[list[int]] = []

    def openPort(self) -> bool:
        self.opened = True
        return True

    def closePort(self) -> None:
        self.closed = True

    def setBaudRate(self, baud: int) -> bool:
        self.baud = baud
        return True

    def writePort(self, packet: bytes | list[int]) -> int:
        frame = list(packet)
        self.frames.append(frame)
        sid = frame[2]
        inst = frame[4]
        s = self.servos[sid]
        if inst == INST_WRITE:
            addr, val = frame[5], frame[6]
            if addr == ADDR_LOCK:
                s.lock = val
            elif addr == ADDR_PHASE:
                if s.lock == 0:
                    s.phase = val
                    s.eeprom[ADDR_PHASE] = val
                    if s.mutate_eeprom_byte and val == 12:
                        s.eeprom[31] ^= 0x01
                    if s.drift_on_restore and val == 12:
                        s.single_pos += s.drift_on_restore
        elif inst == INST_MULTITURN_RESET:
            if not s.fail_reset:
                s.hidden_turns = 0
        return len(frame)


class FakeProtocol:
    def __init__(self, servos: dict[int, FakeServo]) -> None:
        self.servos = servos

    def _frame(self, sid: int, inst: int, params: list[int]) -> bytes:
        length = len(params) + 2
        chk = (~(sid + length + inst + sum(params))) & 0xFF
        return bytes([0xFF, 0xFF, sid, length, inst, *params, chk])

    def ping(self, handler: FakeHandler, sid: int) -> tuple[int, int, int]:
        handler.writePort(self._frame(sid, 0x01, []))
        # Mirror scservo_sdk PacketHandler.ping() which reads 2-byte Model_Number at addr 3
        handler.writePort(self._frame(sid, 0x02, [3, 2]))
        return self.servos[sid].model, 0, 0

    def readTxRx(self, handler: FakeHandler, sid: int, addr: int, length: int) -> tuple[list[int], int, int]:
        handler.writePort(self._frame(sid, 0x02, [addr, length]))
        s = self.servos[sid]
        if (addr, length) == (0, 40):
            return list(s.eeprom), 0, 0
        if (addr, length) == (ADDR_TORQUE_ENABLE, 1):
            return [s.torque_enable], 0, 0
        if (addr, length) == (ADDR_OPERATING_MODE, 1):
            return [s.operating_mode], 0, 0
        if (addr, length) == (ADDR_PHASE, 1):
            return [s.phase], 0, 0
        if (addr, length) == (ADDR_LOCK, 1):
            return [s.lock], 0, 0
        if (addr, length) == (ADDR_PRESENT_POSITION, 2):
            if s.phase & PHASE_EXTENDED_BIT:
                ext = s.single_pos + s.hidden_turns * 4096
                lo, hi = _encode_sign_magnitude(ext)
                return [lo, hi], 0, 0
            return [s.single_pos & 0xFF, (s.single_pos >> 8) & 0xFF], 0, 0
        raise AssertionError(f"Unexpected read ({addr}, {length})")

    def write1ByteTxRx(self, handler: FakeHandler, sid: int, addr: int, val: int) -> tuple[int, int]:
        handler.writePort(self._frame(sid, INST_WRITE, [addr, val]))
        return 0, 0


def _make_bus(turns=(0, 0, 0, 0, 0, 0), **servo_kwargs):
    positions = (2077, 985, 3063, 978, 1211, 2035)
    servos = {
        i: FakeServo(i, pos, hidden_turns=t, **servo_kwargs)
        for i, (pos, t) in enumerate(zip(positions, turns, strict=True), start=1)
    }
    handler = FakeHandler(servos)
    proto = FakeProtocol(servos)
    return servos, handler, lambda _p, _s: (handler, proto, 0)


def test_sign_magnitude_and_reset_packet():
    assert decode_sts3215_sign_magnitude(5081) == 5081
    assert decode_sts3215_sign_magnitude(0x8000 | 1033) == -1033
    pkt = build_multiturn_reset_packet(2)
    assert list(pkt) == [0xFF, 0xFF, 2, 2, 0x0A, (~(2 + 2 + 0x0A)) & 0xFF]


def test_clean_zero_turn_arm_passes():
    servos, handler, factory = _make_bus()
    receipt = verify_multiturn_zero("/dev/fake", "FAKE", transport_factory=factory, sleep=lambda _: None)
    assert receipt["passed"] is True
    assert receipt["all_torque_off"] is True
    assert receipt["all_eeprom_unchanged"] is True
    assert receipt["all_hidden_turns_zero_after"] is True
    assert receipt["multiturn_resets_sent"] == 0
    assert receipt["motion_commands_sent"] == 0
    assert handler.closed is True
    assert all(s.phase == 12 and s.lock == 1 for s in servos.values())


def test_wrapped_servos_fail_closed_and_restore_phase_and_lock():
    servos, handler, factory = _make_bus(turns=(0, 1, -1, 1, 0, 0))
    with pytest.raises(PhysicalGatewayError, match="ID 2.*\\+1 turn.*ID 3.*-1 turn.*ID 4.*\\+1 turn"):
        verify_multiturn_zero(
            "/dev/fake", "FAKE", clear_wrapped=False, transport_factory=factory, sleep=lambda _: None
        )
    # Even after failing closed, every servo's Phase, Lock, and EEPROM must be restored and port closed
    assert handler.closed is True
    assert all(s.phase == 12 and s.lock == 1 and s.torque_enable == 0 for s in servos.values())
    assert not any(f[4] == INST_MULTITURN_RESET for f in handler.frames)


def test_clear_wrapped_sends_0x0a_only_to_wrapped_ids_and_verifies_zero():
    servos, handler, factory = _make_bus(turns=(0, 1, -1, 1, 0, 0))
    receipt = verify_multiturn_zero(
        "/dev/fake", "FAKE", clear_wrapped=True, transport_factory=factory, sleep=lambda _: None
    )
    assert receipt["passed"] is True
    assert receipt["multiturn_resets_sent"] == 3
    assert receipt["all_hidden_turns_zero_after"] is True
    assert receipt["all_eeprom_unchanged"] is True
    reset_ids = [s["id"] for s in receipt["servos"] if s["reset_0x0A_sent"]]
    assert reset_ids == [2, 3, 4]
    assert all(s.hidden_turns == 0 and s.phase == 12 and s.lock == 1 for s in servos.values())


def test_refuses_immediately_if_any_servo_has_torque_on():
    servos, handler, factory = _make_bus()
    servos[3].torque_enable = 1
    with pytest.raises(PhysicalGatewayError, match="ID 3.*Torque_Enable=1"):
        verify_multiturn_zero(
            "/dev/fake", "FAKE", clear_wrapped=True, transport_factory=factory, sleep=lambda _: None
        )
    # Zero writes or resets allowed before precondition failure!
    assert not any(f[4] in (INST_WRITE, INST_MULTITURN_RESET) for f in handler.frames)
    assert handler.closed is True


def test_detects_eeprom_mutation_or_shaft_drift_or_stuck_reset():
    _, _, factory_mut = _make_bus(mutate_eeprom_byte=True)
    with pytest.raises(PhysicalGatewayError, match="EEPROM 40-byte invariance"):
        verify_multiturn_zero("/dev/fake", "FAKE", transport_factory=factory_mut, sleep=lambda _: None)

    _, _, factory_drift = _make_bus(drift_on_restore=5)
    with pytest.raises(PhysicalGatewayError, match="moved 5 counts"):
        verify_multiturn_zero("/dev/fake", "FAKE", transport_factory=factory_drift, sleep=lambda _: None)

    _, _, factory_stuck = _make_bus(turns=(0, 1, 0, 0, 0, 0), fail_reset=True)
    with pytest.raises(PhysicalGatewayError, match="0x0A multi-turn reset failed"):
        verify_multiturn_zero(
            "/dev/fake", "FAKE", clear_wrapped=True, transport_factory=factory_stuck, sleep=lambda _: None
        )


def test_packet_allowlist_blocks_torque_enable_and_goal_writes():
    servos, handler, _ = _make_bus()

    class RogueProtocol(FakeProtocol):
        def ping(self, h, sid):
            # Attempt unauthorized Torque_Enable=1 write!
            h.writePort(self._frame(sid, INST_WRITE, [ADDR_TORQUE_ENABLE, 1]))
            return 777, 0, 0

    with pytest.raises(PhysicalGatewayError, match="blocked unauthorized write"):
        verify_multiturn_zero(
            "/dev/fake", "FAKE", transport_factory=lambda _p, _s: (handler, RogueProtocol(servos), 0),
            sleep=lambda _: None,
        )
    assert handler.closed is True
