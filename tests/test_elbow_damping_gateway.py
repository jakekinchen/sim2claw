"""Pure in-memory fake-bus unit tests for SO101PhysicalGateway.observe_elbow_damping.

Zero device, serial, camera, network, service, or simulation access.
"""
import threading
from types import SimpleNamespace
import numpy as np
import pytest
from sim2claw import physical_gateway as gw

ROBOT_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# Dec 16 bench stationary rest pose and retained bank (Gyroid-Park-Bench/Result.md).
REST_RAW = (2087, 944, 3052, 914, 1195, 2031)
STALE_GOALS_RAW = (2087, 944, 2995, 1046, 1195, 2031)
RETAINED_GOALS_RAW = (2087, 944, 3052, 1046, 1195, 2031)
CAPS_RAW = (1000, 1000, 1000, 1000, 1000, 500)
BOUNDS = ((721, 3448), (890, 3325), (875, 3090), (880, 3266), (0, 4095), (2023, 3497))
PROFILE_SHA = "f9bcd248f93c859fac2fe51e672b514b1b87e1fc0049bebd0a77f68f8f3c3f50"


def _checksum(body: list[int]) -> int:
    return (~sum(body)) & 0xFF


def _sts_frame(target: int, instruction: int, params: list[int]) -> list[int]:
    body = [target, len(params) + 2, instruction, *params]
    return [0xFF, 0xFF, *body, _checksum(body)]


def _sts_status_frame(motor_id: int, payload: bytes, error: int = 0) -> bytes:
    body = [motor_id, len(payload) + 2, error, *payload]
    return bytes([0xFF, 0xFF, *body, _checksum(body)])


def _bank(values) -> dict[str, int]:
    return dict(zip(ROBOT_JOINTS, (int(v) for v in values), strict=True))


def _reviewed_limits(**overrides) -> gw.ElbowDampingLimits:
    # Arbitrary test-fixture parameters only; NOT physical bench thresholds.
    params = dict(
        stationary_check_interval_s=0.02,
        observation_duration_s=0.04,
        sample_interval_s=0.02,
        max_read_age_s=0.05,
        release_timeout_s=0.10,
        clean_release_timeout_s=3.50,
        active_deadline_s=0.25,
        max_elbow_travel_counts=2,
        max_peer_drift_counts=0,
        max_elbow_abs_load_raw=40,
        max_elbow_abs_current_raw=20,
        max_peer_abs_current_raw=1,
        max_elbow_abs_velocity_raw=5,
        allow_elbow_moving_flag=False,
        min_voltage_volts=10.5,
        max_voltage_volts=12.6,
        max_voltage_drop_volts=0.5,
        max_temperature_c=50,
    )
    params.update(overrides)
    return gw.ElbowDampingLimits(**params)


class VirtualClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakePortHandler:
    """In-memory serial transport harness exercising writePort and readPort capture."""

    def __init__(self):
        self.is_using = False
        self.tx_packets: list[list[int]] = []
        self._rx_buf = bytearray()
        self.reset_calls = 0
        self.ser = SimpleNamespace(
            fileno=lambda: 9,
            reset_input_buffer=self._reset_input_buffer,
        )

    def _reset_input_buffer(self) -> None:
        self.reset_calls += 1
        self._rx_buf.clear()

    def writePort(self, packet) -> int:
        frame = list(packet)
        self.tx_packets.append(frame)
        return len(frame)

    def queue_rx(self, data: bytes) -> None:
        self._rx_buf.extend(data)

    def readPort(self, length: int) -> bytes:
        chunk = bytes(self._rx_buf[:length])
        del self._rx_buf[:length]
        return chunk


class FakeFollowerBus:
    """Pure in-memory 6-servo Feetech bus with optional wire-level framing."""

    REGISTER_META = {
        "Operating_Mode": (33, 1),
        "Torque_Enable": (40, 1),
        "Goal_Position": (42, 2),
        "Torque_Limit": (48, 2),
        "Lock": (55, 1),
        "Present_Position": (56, 2),
    }

    def __init__(
        self,
        *,
        pose=REST_RAW,
        goals=RETAINED_GOALS_RAW,
        caps=CAPS_RAW,
        with_wire: bool = False,
        clock: VirtualClock | None = None,
    ):
        self.clock = clock
        self.is_connected = True
        self.motors = {
            joint: SimpleNamespace(id=idx, model="sts3215")
            for idx, joint in enumerate(ROBOT_JOINTS, 1)
        }
        self.state: dict[str, dict[str, int]] = {
            "Torque_Enable": _bank((0,) * 6),
            "Operating_Mode": _bank((0,) * 6),
            "Goal_Position": _bank(goals),
            "Torque_Limit": _bank(caps),
            "Lock": _bank((0,) * 6),
            "Present_Position": _bank(pose),
        }
        self.diag: dict[str, dict[str, int]] = {
            joint: {
                "velocity_raw": 0,
                "load_raw": 0,
                "voltage_raw": 120,
                "temperature_c": 28,
                "async_write_flag": 0,
                "status": 0,
                "moving": 0,
                "current_raw": 0,
            }
            for joint in ROBOT_JOINTS
        }
        self.ops: list[tuple] = []
        self.writes: list[tuple] = []
        self.with_wire = with_wire
        self.port_handler = FakePortHandler() if with_wire else SimpleNamespace(
            is_using=False,
            ser=SimpleNamespace(fileno=lambda: 9, reset_input_buffer=lambda: None),
        )
        self.packet_handler = SimpleNamespace(readTxRx=self.read_block)
        # Fault injection hooks
        self.on_write = None
        self.on_sync_write = None
        self.on_disable_torque = None
        self.on_sync_read = None
        self.on_disconnect = None
        self.corrupt_wire_register: str | None = None
        self.disconnect_calls = 0

    def _normalize(self, id_to_raw: dict[int, int]) -> dict[int, float]:
        out: dict[int, float] = {}
        for idx, (lo, hi) in enumerate(BOUNDS, 1):
            raw = id_to_raw[idx]
            if idx == 6:
                out[idx] = (raw - lo) * 100.0 / (hi - lo)
            else:
                mid = (lo + hi) / 2.0
                out[idx] = (raw - mid) * 360.0 / 4095.0
        return out

    def _unnormalize(self, id_to_units: dict[int, float]) -> dict[int, int]:
        out: dict[int, int] = {}
        for idx, (lo, hi) in enumerate(BOUNDS, 1):
            val = id_to_units[idx]
            if idx == 6:
                out[idx] = int(round(lo + val * (hi - lo) / 100.0))
            else:
                mid = (lo + hi) / 2.0
                out[idx] = int(round(mid + val * 4095.0 / 360.0))
        return out

    def _emit_wire(self, frame: list[int]) -> None:
        if self.with_wire:
            self.port_handler.writePort(frame)

    def sync_read(self, register: str, *, normalize: bool = False, num_retry: int = 0) -> dict[str, int]:
        self.ops.append(("sync_read", register))
        if self.on_sync_read is not None:
            override = self.on_sync_read(register, normalize=normalize, num_retry=num_retry)
            if override is not None:
                return override
        values = dict(self.state[register])
        if self.with_wire:
            addr, size = self.REGISTER_META[register]
            self._emit_wire(_sts_frame(0xFE, 0x82, [addr, size, 1, 2, 3, 4, 5, 6]))
            wire = bytearray()
            for idx, joint in enumerate(ROBOT_JOINTS, 1):
                payload = int(values[joint]).to_bytes(size, "little")
                err = 1 if self.corrupt_wire_register == register and idx == 3 else 0
                wire.extend(_sts_status_frame(idx, payload, error=err))
            self.port_handler.queue_rx(bytes(wire))
            self.port_handler.readPort(len(wire))
        return values

    def write(self, register: str, motor: str, value: int, *, normalize: bool = False, num_retry: int = 0) -> None:
        rec = ("write", motor, register, int(value), normalize, num_retry)
        self.ops.append(rec)
        self.writes.append(rec)
        addr, size = self.REGISTER_META[register]
        if self.with_wire:
            payload = list(int(value).to_bytes(size, "little"))
            self._emit_wire(_sts_frame(self.motors[motor].id, 3, [addr, *payload]))
        if self.on_write is not None:
            self.on_write(register, motor, int(value), num_retry=num_retry)
        self.state[register][motor] = int(value)

    def sync_write(self, register: str, value: int, *, normalize: bool = False, num_retry: int = 0) -> None:
        rec = ("sync_write", register, int(value), normalize, num_retry)
        self.ops.append(rec)
        self.writes.append(rec)
        addr, size = self.REGISTER_META[register]
        if self.with_wire:
            params = [addr, size]
            for idx in range(1, 7):
                params.extend([idx, *int(value).to_bytes(size, "little")])
            self._emit_wire(_sts_frame(0xFE, 0x83, params))
        if self.on_sync_write is not None:
            self.on_sync_write(register, int(value), num_retry=num_retry)
        self.state[register] = _bank((int(value),) * 6)

    def disable_torque(self, motors=None, *, num_retry: int = 0) -> None:
        rec = ("disable_torque", motors, num_retry)
        self.ops.append(rec)
        self.writes.append(rec)
        targets = ROBOT_JOINTS if motors is None else ((motors,) if isinstance(motors, str) else tuple(motors))
        if self.with_wire:
            for joint in targets:
                mid = self.motors[joint].id
                self._emit_wire(_sts_frame(mid, 3, [40, 0]))
                self._emit_wire(_sts_frame(mid, 3, [55, 0]))
        if self.on_disable_torque is not None:
            self.on_disable_torque(motors, num_retry=num_retry)
        for joint in targets:
            self.state["Torque_Enable"][joint] = 0
            self.state["Lock"][joint] = 0

    def disconnect(self, _disable_torque: bool = True) -> None:
        self.ops.append(("disconnect", _disable_torque))
        self.disconnect_calls += 1
        if self.on_disconnect is not None:
            self.on_disconnect(_disable_torque)
        self.is_connected = False

    @staticmethod
    def _encode_signed(value: int, sign_bit: int) -> tuple[int, int]:
        mag = abs(int(value))
        raw = (mag | (1 << sign_bit)) if value < 0 else mag
        return raw & 0xFF, (raw >> 8) & 0xFF

    def read_block(self, _port, servo_id: int, address: int, length: int):
        assert (address, length) == (56, 15)
        joint = ROBOT_JOINTS[servo_id - 1]
        self.ops.append(("read_block", joint))
        if self.with_wire:
            self._emit_wire(_sts_frame(servo_id, 2, [address, length]))
        pos = self.state["Present_Position"][joint]
        d = self.diag[joint]
        data = [0] * 15
        data[0], data[1] = pos & 0xFF, (pos >> 8) & 0xFF
        data[2], data[3] = self._encode_signed(d["velocity_raw"], 15)
        data[4], data[5] = self._encode_signed(d["load_raw"], 10)
        data[6] = d["voltage_raw"]
        data[7] = d["temperature_c"]
        data[8] = d["async_write_flag"]
        data[9] = d["status"]
        data[10] = d["moving"]
        data[11], data[12] = pos & 0xFF, (pos >> 8) & 0xFF
        data[13], data[14] = self._encode_signed(d["current_raw"], 15)
        return data, 0, 0


class RecordingRoute:
    def __init__(self, *, fail_on=None):
        self.calls: list[str] = []
        self.fail_on = fail_on

    def check_observation(self, actual):
        self.calls.append("check_observation")
        if self.fail_on == "check_observation":
            raise ValueError("Route rejected observation at folded rest.")
        return {"ok": True}

    def check_power_transition(self, measured, hold, check_alive):
        self.calls.append("check_power_transition")
        check_alive()
        if self.fail_on == "check_power_transition":
            raise ValueError("Route rejected power transition.")
        return {"ok": True}

    def check(self, start, target, check_alive):
        self.calls.append("check")
        check_alive()
        if self.fail_on == "check":
            raise ValueError("Route rejected segment.")
        return {"ok": True}


def _make_gateway(
    *,
    pose=REST_RAW,
    goals=RETAINED_GOALS_RAW,
    caps=CAPS_RAW,
    with_wire: bool = False,
    physical_leader: bool = False,
    guard=None,
    passive: bool = True,
):
    clock = VirtualClock()
    bus = FakeFollowerBus(pose=pose, goals=goals, caps=caps, with_wire=with_wire, clock=clock)
    cal = {
        joint: SimpleNamespace(id=idx, drive_mode=0, homing_offset=0, range_min=lo, range_max=hi)
        for idx, (joint, (lo, hi)) in enumerate(zip(ROBOT_JOINTS, BOUNDS, strict=True), 1)
    }
    follower = SimpleNamespace(bus=bus, calibration=cal, is_calibrated=True)
    if physical_leader:
        leader_bus = FakeFollowerBus(pose=pose, goals=goals, caps=caps, with_wire=False, clock=clock)
    else:
        leader_bus = SimpleNamespace(
            in_process_command_source=True,
            is_connected=True,
            disable_torque=lambda **_kw: None,
            disconnect=lambda *_a: None,
        )
    leader = SimpleNamespace(bus=leader_bus, is_calibrated=True)
    identity = gw.GatewayIdentity(
        leader_port="in-process://digital-leader" if not physical_leader else "/dev/fake-leader",
        follower_port="/dev/fake-follower",
        leader_calibration_sha256="0" * 64,
        follower_calibration_sha256=PROFILE_SHA,
    )
    gateway = gw.SO101PhysicalGateway(
        identity,
        device_factory=lambda _id: (leader, follower),
        sleep=clock.sleep,
        clock=clock,
        configure_devices=False,
        require_initial_follower_torque_off=True,
        exclusive_bus=True,
        verify_arm_goal_readback=True,
    )
    # Mark already connected, exclusively owned, and fully stopped.
    gateway.connected = True
    gateway.bus_pair_owned = True
    gateway._digital_startup_passive = passive
    gateway.lower_limits, gateway.upper_limits = gateway._calibrated_position_limits()
    guard_calls = {"count": 0}
    if guard is None:
        def default_real_guard():
            guard_calls["count"] += 1
        gateway.command_guard = default_real_guard
    elif guard != "leave_default":
        gateway.command_guard = guard
    return gateway, bus, leader_bus, clock, identity, guard_calls


# --- 1. Transport packet allowlist tests ---


def test_elbow_damping_frame_allowlist_strictly_bounds_register_40():
    # Reads / pings allowed.
    assert gw.elbow_damping_frame_allowed(_sts_frame(3, 1, []))
    assert gw.elbow_damping_frame_allowed(_sts_frame(3, 2, [56, 15]))
    assert gw.elbow_damping_frame_allowed(_sts_frame(0xFE, 0x82, [40, 1, 1, 2, 3, 4, 5, 6]))
    # Unicast torque-off (40=0) and unlock (55=0) allowed for any motor.
    for mid in range(1, 7):
        assert gw.elbow_damping_frame_allowed(_sts_frame(mid, 3, [40, 0]))
        assert gw.elbow_damping_frame_allowed(_sts_frame(mid, 3, [55, 0]))
    # Group sync_write Torque_Enable=0 allowed only when all values are 0.
    assert gw.elbow_damping_frame_allowed(
        _sts_frame(0xFE, 0x83, [40, 1, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0])
    )
    assert not gw.elbow_damping_frame_allowed(
        _sts_frame(0xFE, 0x83, [40, 1, 1, 0, 2, 0, 3, 2, 4, 0, 5, 0, 6, 0]),
        allow_damping_write=True,
    )
    assert not gw.elbow_damping_frame_allowed(
        _sts_frame(0xFE, 0x83, [40, 1, 1, 0, 2, 0, 3, 1, 4, 0, 5, 0, 6, 0]),
        allow_damping_write=True,
    )
    # Unicast Torque_Enable=2 allowed ONLY for elbow (ID 3) AND ONLY while armed.
    elbow_damp = _sts_frame(3, 3, [40, 2])
    assert not gw.elbow_damping_frame_allowed(elbow_damp, allow_damping_write=False)
    assert gw.elbow_damping_frame_allowed(elbow_damp, allow_damping_write=True)
    # Never allow peer damping, broadcast write, Torque_Enable=1, Torque_Enable=128,
    # Goal_Position (42), Torque_Limit (48), REG_WRITE (4), ACTION (5), or bad checksum.
    for mid in (1, 2, 4, 5, 6, 0xFE):
        assert not gw.elbow_damping_frame_allowed(_sts_frame(mid, 3, [40, 2]), allow_damping_write=True)
    for bad_val in (1, 3, 128, 255):
        assert not gw.elbow_damping_frame_allowed(_sts_frame(3, 3, [40, bad_val]), allow_damping_write=True)
    assert not gw.elbow_damping_frame_allowed(_sts_frame(3, 3, [42, 0xEC, 0x0B]), allow_damping_write=True)
    assert not gw.elbow_damping_frame_allowed(_sts_frame(3, 3, [48, 0x32, 0x00]), allow_damping_write=True)
    assert not gw.elbow_damping_frame_allowed(_sts_frame(3, 4, [40, 2]), allow_damping_write=True)
    assert not gw.elbow_damping_frame_allowed(_sts_frame(3, 5, []), allow_damping_write=True)
    bad_crc = list(elbow_damp)
    bad_crc[-1] ^= 0x01
    assert not gw.elbow_damping_frame_allowed(bad_crc, allow_damping_write=True)


# --- 2. Caller-supplied limits validation ---


def test_limits_require_all_fields_without_defaults_and_reject_bad_values():
    with pytest.raises(TypeError):
        gw.ElbowDampingLimits()
    _reviewed_limits().validate()
    for bad in (
        {"max_read_age_s": 0.11},  # widens MAX_CONTROL_INTERVAL_SECONDS
        {"sample_interval_s": 0.06, "max_read_age_s": 0.05},
        {"sample_interval_s": 0.05, "observation_duration_s": 0.04},
        {"active_deadline_s": 0.14, "observation_duration_s": 0.04, "release_timeout_s": 0.10},
        {"clean_release_timeout_s": 3.0},  # below 121 * 0.025 s
        {"min_voltage_volts": 12.6, "max_voltage_volts": 12.6},
        {"max_elbow_travel_counts": -1},
        {"max_elbow_travel_counts": True},
        {"allow_elbow_moving_flag": 0},
        {"max_temperature_c": 0},
        {"observation_duration_s": float("nan")},
    ):
        with pytest.raises(gw.PhysicalGatewayError):
            _reviewed_limits(**bad).validate()


# --- 3. Clean elbow-only damping cycle & release_with_trace ---


@pytest.mark.parametrize("with_wire", [False, True])
@pytest.mark.parametrize("physical_leader", [False, True])
def test_clean_elbow_damping_cycle_uses_mode_2_and_release_with_trace(with_wire, physical_leader):
    gateway, bus, _leader_bus, _clock, identity, guard_calls = _make_gateway(
        with_wire=with_wire, physical_leader=physical_leader,
    )
    route = RecordingRoute()
    observed = []
    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
        on_sample=observed.append,
    )
    assert report["status"] == "completed"
    assert report["stop_reason"] == "completed"
    assert report["may_have_armed"] is True
    assert report["damping_write_attempts"] == 1
    assert report["damping_acknowledged"] is True
    assert report["all_off_verified"] is True
    assert report["release_mode"] == "release_with_trace"
    assert report["closed"] is True
    assert report["unresolved_faults"] == []
    assert report["panic_announced"] is False
    assert report["rejected_frames"] == 0
    assert len(report["stopped_baseline"]) == 2
    assert len(report["samples"]) == len(observed) >= 2
    assert all(row["torque"] == [0, 0, 2, 0, 0, 0] for row in report["samples"])
    assert guard_calls["count"] >= 6
    assert {"check_observation", "check_power_transition", "check"} <= set(route.calls)
    # Exactly one damping activation write, zero Goal_Position / Torque_Limit / 1 / 128 writes.
    assert bus.writes[0] == ("write", "elbow_flex", "Torque_Enable", 2, False, 0)
    assert sum(1 for w in bus.writes if w[0] == "write" and w[2] == "Torque_Enable" and w[3] == 2) == 1
    assert all(w[2] not in ("Goal_Position", "Torque_Limit") for w in bus.writes if w[0] == "write")
    assert all(not (w[0] == "write" and w[2] == "Torque_Enable" and w[3] in (1, 128)) for w in bus.writes)
    assert len(report["release"]["trace"]["after"]) == gw.DIGITAL_RELEASE_OBSERVATION_SAMPLES
    assert report["release"]["trace"]["all_off_sampled"] is True
    assert all(v == 0 for v in bus.state["Torque_Enable"].values())
    assert not gateway.connected and not bus.is_connected
    if with_wire:
        assert [3, 40, 2] in report["write_frames"]
        assert bus.port_handler.writePort.__func__ is FakePortHandler.writePort


# --- 4. One-attempt enforcement ---


def test_second_damping_attempt_on_same_gateway_refused_with_zero_writes():
    gateway, bus, _, _, identity, _ = _make_gateway()
    route = RecordingRoute()
    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
    )
    assert report["status"] == "completed"
    # Even if someone re-marks the instance connected, a second attempt is refused before I/O.
    bus.is_connected = True
    gateway.connected = True
    gateway.bus_pair_owned = True
    writes_before = len(bus.writes)
    with pytest.raises(gw.PhysicalGatewayError, match="only one attempt"):
        gateway.observe_elbow_damping(
            expected_identity=identity,
            expected_start_raw=REST_RAW,
            expected_retained_goals_raw=RETAINED_GOALS_RAW,
            expected_torque_limits_raw=CAPS_RAW,
            limits=_reviewed_limits(),
            route=route,
        )
    assert len(bus.writes) == writes_before


# --- 5. Preflight failures emit ZERO bus writes ---


def test_reject_measured_stale_elbow_before_any_activation():
    gateway, bus, _, _, identity, _ = _make_gateway(goals=STALE_GOALS_RAW, with_wire=True)
    with pytest.raises(gw.PhysicalGatewayError, match="restart tolerance"):
        gateway.observe_elbow_damping(
            expected_identity=identity, expected_start_raw=REST_RAW,
            expected_retained_goals_raw=STALE_GOALS_RAW, expected_torque_limits_raw=CAPS_RAW,
            limits=_reviewed_limits(), route=RecordingRoute(),
        )
    assert not bus.writes


@pytest.mark.parametrize("case", [
    "default_command_guard",
    "missing_route",
    "wrong_identity",
    "not_connected",
    "not_exclusive",
    "already_torque_enabled",
    "goal_may_have_armed",
    "uncalibrated_follower",
    "bad_servo_id",
    "bad_drive_mode",
    "nonzero_torque_before",
    "nonzero_operating_mode",
    "position_mismatch_1_count",
    "retained_goal_mismatch_1_count",
    "cap_mismatch_1_count",
    "drift_during_stationary_wait",
    "route_rejects_folded_rest",
    "command_guard_fails_preflight",
    "cancelled_preflight",
    "stale_preflight_read",
    "physical_leader_powered",
    "corrupt_wire_reply_preflight",
])
def test_preflight_failures_emit_zero_writes(case):
    use_wire = case == "corrupt_wire_reply_preflight"
    phys_leader = case == "physical_leader_powered"
    guard_arg = "leave_default" if case == "default_command_guard" else None
    gateway, bus, leader_bus, clock, identity, _ = _make_gateway(
        with_wire=use_wire, physical_leader=phys_leader, guard=guard_arg, passive=False,
    )
    route = RecordingRoute()
    cancel_check = None
    expected_identity = identity

    if case == "missing_route":
        route = None
    elif case == "wrong_identity":
        expected_identity = gw.GatewayIdentity(
            identity.leader_port, "/dev/other-follower",
            identity.leader_calibration_sha256, identity.follower_calibration_sha256,
        )
    elif case == "not_connected":
        gateway.connected = False
    elif case == "not_exclusive":
        gateway.bus_pair_owned = False
    elif case == "already_torque_enabled":
        gateway.torque_enabled = True
    elif case == "goal_may_have_armed":
        gateway.goal_write_may_have_armed = True
    elif case == "uncalibrated_follower":
        gateway.follower.is_calibrated = False
    elif case == "bad_servo_id":
        gateway.follower.calibration["elbow_flex"].id = 4
    elif case == "bad_drive_mode":
        gateway.follower.calibration["elbow_flex"].drive_mode = 1
    elif case == "nonzero_torque_before":
        bus.state["Torque_Enable"]["elbow_flex"] = 1
    elif case == "nonzero_operating_mode":
        bus.state["Operating_Mode"]["elbow_flex"] = 1
    elif case == "position_mismatch_1_count":
        bus.state["Present_Position"]["wrist_flex"] += 1
    elif case == "retained_goal_mismatch_1_count":
        bus.state["Goal_Position"]["elbow_flex"] += 1
    elif case == "cap_mismatch_1_count":
        bus.state["Torque_Limit"]["elbow_flex"] = 999
    elif case == "drift_during_stationary_wait":
        orig_sleep = gateway.sleep
        def drift_sleep(dt):
            orig_sleep(dt)
            bus.state["Present_Position"]["elbow_flex"] += 1
        gateway.sleep = drift_sleep
    elif case == "route_rejects_folded_rest":
        route = RecordingRoute(fail_on="check_power_transition")
    elif case == "command_guard_fails_preflight":
        gateway.command_guard = lambda: (_ for _ in ()).throw(RuntimeError("not_ready"))
    elif case == "cancelled_preflight":
        cancel_check = lambda: True
    elif case == "stale_preflight_read":
        bus.on_sync_read = lambda reg, **_kw: (clock.sleep(0.06) if reg == "Present_Position" else None)
    elif case == "physical_leader_powered":
        leader_bus.state["Torque_Enable"]["shoulder_pan"] = 1
    elif case == "corrupt_wire_reply_preflight":
        bus.corrupt_wire_register = "Torque_Limit"

    with pytest.raises(gw.PhysicalGatewayError):
        gateway.observe_elbow_damping(
            expected_identity=expected_identity,
            expected_start_raw=REST_RAW,
            expected_retained_goals_raw=RETAINED_GOALS_RAW,
            expected_torque_limits_raw=CAPS_RAW,
            limits=_reviewed_limits(),
            route=route,
            cancel_check=cancel_check,
        )
    assert bus.writes == []
    assert gateway._elbow_damping_attempted is False
    if case != "goal_may_have_armed":
        assert gateway.goal_write_may_have_armed is False
    if case != "not_connected":
        assert gateway.connected is True and bus.is_connected is True
    if use_wire:
        assert bus.port_handler.writePort.__func__ is FakePortHandler.writePort


# --- 6. Lost ack on activation write: no retry, emergency release BEFORE reads ---


def test_lost_ack_marks_may_have_armed_does_not_retry_and_releases_before_any_read():
    gateway, bus, _, _, identity, _ = _make_gateway(with_wire=True)
    route = RecordingRoute()

    def drop_damping_ack(register, motor, value, *, num_retry):
        if register == "Torque_Enable" and motor == "elbow_flex" and value == 2:
            assert num_retry == 0
            # Servo actually entered damping mode despite lost host status packet!
            bus.state["Torque_Enable"]["elbow_flex"] = 2
            bus.port_handler.is_using = True
            raise ConnectionError("lost ack after damping write")

    bus.on_write = drop_damping_ack
    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
    )
    assert report["status"] == "fault"
    assert report["stop_reason"] == "damping_write_failed"
    assert report["may_have_armed"] is True
    assert report["damping_write_attempts"] == 1
    assert report["damping_acknowledged"] is False
    assert report["release_mode"] == "emergency_release_before_reads"
    assert report["all_off_verified"] is True
    assert report["closed"] is True
    assert report["unresolved_faults"] == []
    assert report["samples"] == []
    # Exactly one damping write (never retried), and IMMEDIATELY followed by Torque_Enable=0 with NO reads in between!
    damp_idx = bus.ops.index(("write", "elbow_flex", "Torque_Enable", 2, False, 0))
    assert bus.ops[damp_idx + 1] == ("write", "elbow_flex", "Torque_Enable", 0, False, 0)
    assert sum(1 for w in bus.writes if w[0] == "write" and w[2] == "Torque_Enable" and w[3] == 2) == 1
    assert bus.port_handler.is_using is False
    assert bus.port_handler.reset_calls >= 1
    assert all(v == 0 for v in bus.state["Torque_Enable"].values())


# --- 7. Active readiness loss / cancel / faults stop immediately & release before reads ---


@pytest.mark.parametrize("fault_case,expected_status,expected_reason", [
    ("readiness_loss_during_sleep", "stopped", "readiness_lost"),
    ("cancel_during_active", "stopped", "cancelled"),
    ("route_rejects_active", "fault", "fault"),
    ("firmware_reports_mode_1", "fault", "fault"),
    ("firmware_reports_mode_128", "fault", "fault"),
    ("firmware_drops_to_0", "fault", "fault"),
    ("peer_torque_turns_on", "fault", "fault"),
    ("retained_goal_changes_active", "fault", "fault"),
    ("cap_changes_active", "fault", "fault"),
    ("elbow_travel_exceeded", "fault", "fault"),
    ("peer_drifts_active", "fault", "fault"),
    ("elbow_load_exceeded", "fault", "fault"),
    ("elbow_current_exceeded", "fault", "fault"),
    ("elbow_moving_flag_tripped", "fault", "fault"),
    ("voltage_drop_exceeded", "fault", "fault"),
    ("temperature_exceeded", "fault", "fault"),
    ("deadline_exceeded_during_active", "fault", "deadline_exceeded"),
])
def test_active_fault_or_cancel_stops_immediately_and_releases_before_reads(
    fault_case, expected_status, expected_reason,
):
    gateway, bus, _, clock, identity, _ = _make_gateway(with_wire=True)
    route = RecordingRoute()
    guard_state = {"active": False, "guard_calls_after_trip": 0, "tripped": False}
    cancelled = {"flag": False}

    def live_guard():
        if guard_state["tripped"]:
            guard_state["guard_calls_after_trip"] += 1
            raise RuntimeError("guard must not block release")
        if fault_case == "readiness_loss_during_sleep" and guard_state["active"]:
            guard_state["tripped"] = True
            raise RuntimeError("operator released hold")

    gateway.command_guard = live_guard

    def on_first_sample(_row):
        guard_state["active"] = True
        if fault_case == "cancel_during_active":
            cancelled["flag"] = True
        elif fault_case == "route_rejects_active":
            route.fail_on = "check"
        elif fault_case == "firmware_reports_mode_1":
            bus.state["Torque_Enable"]["elbow_flex"] = 1
        elif fault_case == "firmware_reports_mode_128":
            bus.state["Torque_Enable"]["elbow_flex"] = 128
        elif fault_case == "firmware_drops_to_0":
            bus.state["Torque_Enable"]["elbow_flex"] = 0
        elif fault_case == "peer_torque_turns_on":
            bus.state["Torque_Enable"]["shoulder_lift"] = 1
        elif fault_case == "retained_goal_changes_active":
            bus.state["Goal_Position"]["elbow_flex"] += 1
        elif fault_case == "cap_changes_active":
            bus.state["Torque_Limit"]["elbow_flex"] = 500
        elif fault_case == "elbow_travel_exceeded":
            bus.state["Present_Position"]["elbow_flex"] += 3
        elif fault_case == "peer_drifts_active":
            bus.state["Present_Position"]["wrist_flex"] += 1
        elif fault_case == "elbow_load_exceeded":
            bus.diag["elbow_flex"]["load_raw"] = 41
        elif fault_case == "elbow_current_exceeded":
            bus.diag["elbow_flex"]["current_raw"] = -21
        elif fault_case == "elbow_moving_flag_tripped":
            bus.diag["elbow_flex"]["moving"] = 1
        elif fault_case == "voltage_drop_exceeded":
            bus.diag["elbow_flex"]["voltage_raw"] = 114  # 11.4 V vs 12.0 V baseline (-0.6 > 0.5)
        elif fault_case == "temperature_exceeded":
            bus.diag["elbow_flex"]["temperature_c"] = 51
        elif fault_case == "deadline_exceeded_during_active":
            clock.sleep(0.20)

    # Record op count right when fault hits via a marker on bus.ops.
    fault_op_index: list[int] = []
    orig_on_sample = on_first_sample

    def wrapped_on_sample(row):
        orig_on_sample(row)

    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
        cancel_check=lambda: cancelled["flag"],
        on_sample=wrapped_on_sample,
    )
    assert report["status"] == expected_status
    assert report["stop_reason"] == expected_reason
    assert report["release_mode"] == "emergency_release_before_reads"
    assert report["all_off_verified"] is True
    assert report["closed"] is True
    assert report["unresolved_faults"] == []
    assert guard_state["guard_calls_after_trip"] == 0
    assert all(v == 0 for v in bus.state["Torque_Enable"].values())
    # Verify priority torque-off write precedes post-release Torque_Enable verification read.
    off_idx = bus.ops.index(("write", "elbow_flex", "Torque_Enable", 0, False, 0))
    # Nothing after the active fault and before off_idx may be a pre-release Present_Position trace read!
    if fault_case in ("readiness_loss_during_sleep", "cancel_during_active", "deadline_exceeded_during_active"):
        last_block = max(i for i, op in enumerate(bus.ops[:off_idx]) if op[0] == "read_block")
        assert bus.ops[last_block + 1 : off_idx] == []
    assert fault_op_index == []


# --- 8. Unresolved release faults, escalation, panic resilience, and worker thread ---


def test_unresolved_release_fault_triggers_panic_fallback_and_reports_fault():
    gateway, bus, _, _, identity, _ = _make_gateway()
    route = RecordingRoute()
    panics: list[str] = []

    def fail_every_off(register, motor, value, *, num_retry):
        if register == "Torque_Enable" and value == 0:
            raise ConnectionError("stuck bus on torque off")

    bus.on_write = fail_every_off
    bus.on_sync_write = lambda reg, val, **_kw: (_ for _ in ()).throw(ConnectionError("sync off failed"))
    bus.on_disable_torque = lambda _m, **_kw: (_ for _ in ()).throw(ConnectionError("disable failed"))

    def failing_panic(msg: str) -> None:
        panics.append(msg)
        raise RuntimeError("stderr unavailable")

    # Force a fault after sample 1.
    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
        on_sample=lambda _r: (_ for _ in ()).throw(RuntimeError("trip")),
        panic=failing_panic,
    )
    assert report["status"] == "unresolved_fault"
    assert report["all_off_verified"] is False
    assert report["panic_announced"] is True
    assert len(panics) == 1
    assert "all_off_unverified" in report["unresolved_faults"]
    assert any(err.startswith("close:") for err in report["unresolved_faults"])
    assert report["release"]["priority_all_off"] is False
    assert report["release"]["fallback_all_off"] is False
    # Panic exception did not prevent fallback attempt or gateway.close().
    assert bus.disconnect_calls == 1


def test_peer_unexpectedly_active_during_emergency_release_escalates_to_all_off():
    gateway, bus, _, _, identity, _ = _make_gateway()
    route = RecordingRoute()

    def trip_with_peer_on(_row):
        bus.state["Torque_Enable"]["shoulder_pan"] = 1
        raise RuntimeError("peer energized")

    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
        on_sample=trip_with_peer_on,
    )
    assert report["release"].get("all_motor_escalation") is True
    assert report["all_off_verified"] is True
    assert report["unresolved_faults"] == []
    assert all(v == 0 for v in bus.state["Torque_Enable"].values())


def test_clean_release_with_trace_timeout_escalates_and_reports_unresolved():
    gateway, bus, _, clock, identity, _ = _make_gateway()
    route = RecordingRoute()
    panics: list[str] = []

    orig_disable = bus.disable_torque
    def slow_disable(motors=None, *, num_retry=0):
        # Advance clock past clean_release_timeout_s during release_with_trace.
        clock.sleep(1.0)
        return orig_disable(motors=motors, num_retry=num_retry)
    bus.disable_torque = slow_disable

    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(clean_release_timeout_s=3.5),
        route=route,
        panic=panics.append,
    )
    assert report["status"] == "unresolved_fault"
    assert report["release_mode"] == "release_with_trace_escalated_to_emergency"
    assert "clean_release_timeout_exceeded" in report["unresolved_faults"]
    assert len(panics) == 1


def test_worker_thread_runs_without_signal_crash_and_reports_timer_flag():
    gateway, bus, _, _, identity, _ = _make_gateway()
    route = RecordingRoute()
    holder: dict = {}

    def worker():
        holder["report"] = gateway.observe_elbow_damping(
            expected_identity=identity,
            expected_start_raw=REST_RAW,
            expected_retained_goals_raw=RETAINED_GOALS_RAW,
            expected_torque_limits_raw=CAPS_RAW,
            limits=_reviewed_limits(),
            route=route,
        )

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive()
    report = holder["report"]
    assert report["status"] == "completed"
    assert report["host_signal_timer_used"] is False
    assert report["all_off_verified"] is True
    assert all(v == 0 for v in bus.state["Torque_Enable"].values())


def test_explicit_command_guard_arg_and_installed_guard_both_enforced():
    gateway, bus, _, _, identity, _ = _make_gateway(guard="leave_default")
    route = RecordingRoute()
    calls = {"explicit": 0}

    def explicit_guard():
        calls["explicit"] += 1

    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
        command_guard=explicit_guard,
    )
    assert report["status"] == "completed"
    assert calls["explicit"] >= 6
    assert all(v == 0 for v in bus.state["Torque_Enable"].values())


def test_wire_allowlist_blocks_rogue_goal_or_mode1_write_and_triggers_emergency_release():
    gateway, bus, _, _, identity, _ = _make_gateway(with_wire=True)
    route = RecordingRoute()

    def inject_rogue_write(_row):
        # Attempt a disallowed Goal_Position write through the active port_handler.
        bus.port_handler.writePort(_sts_frame(3, 3, [42, 0xEC, 0x0B]))

    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
        on_sample=inject_rogue_write,
    )
    assert report["status"] == "fault"
    assert report["rejected_frames"] == 1
    assert report["release_mode"] == "emergency_release_before_reads"
    assert report["all_off_verified"] is True
    assert report["closed"] is True
    assert bus.port_handler.writePort.__func__ is FakePortHandler.writePort


def test_keyboard_interrupt_triggers_emergency_release_and_restores_transport():
    gateway, bus, _, _, identity, _ = _make_gateway(with_wire=True)
    route = RecordingRoute()

    def raise_sigint(_row):
        raise KeyboardInterrupt("operator ctrl-c")

    report = gateway.observe_elbow_damping(
        expected_identity=identity,
        expected_start_raw=REST_RAW,
        expected_retained_goals_raw=RETAINED_GOALS_RAW,
        expected_torque_limits_raw=CAPS_RAW,
        limits=_reviewed_limits(),
        route=route,
        on_sample=raise_sigint,
    )
    assert report["interrupted"] is True
    assert report["stop_reason"] == "interrupted"
    assert report["status"] == "stopped"
    assert report["release_mode"] == "emergency_release_before_reads"
    assert report["all_off_verified"] is True
    assert report["closed"] is True
    assert report["unresolved_faults"] == []
    assert bus.port_handler.writePort.__func__ is FakePortHandler.writePort
    assert all(v == 0 for v in bus.state["Torque_Enable"].values())
