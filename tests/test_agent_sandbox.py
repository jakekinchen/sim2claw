"""Offline fixture tests for AgentSandbox: fake 6-servo bus, artificial clock, synthetic AprilTag."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

from sim2claw import agent_sandbox as sb
from sim2claw.digital_follower import DIGITAL_LEADER_PORT, DIGITAL_LEADER_SHA256, DigitalLeader
from sim2claw.id5_digital_follow import FIRMWARE
from sim2claw.physical_gateway import (
    GatewayIdentity,
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
)

PARK = (2043, 1085, 2887, 1205, 3561, 2045)
SAFE_PARK = (2043, 1120, 2820, 1220, 3561, 2045)
LOWER = (721, 922, 875, 933, 0, 2023)
UPPER = (3448, 3325, 3070, 3266, 4095, 3497)
PROFILE = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"


def bank(values):
    return dict(zip(ROBOT_JOINTS, (int(v) for v in values), strict=True))


class SimBus:
    """Offline 6-servo bus with optional gravity droop and rigid pawn gripper stop."""

    def __init__(self, pose=PARK, goal=PARK):
        modes = (MotorNormMode.DEGREES,) * 5 + (MotorNormMode.RANGE_0_100,)
        self.encoder = FeetechMotorsBus(
            "/dev/offline-sandbox-fixture",
            {j: Motor(i, "sts3215", m) for i, (j, m) in enumerate(zip(ROBOT_JOINTS, modes, strict=True), 1)},
            {j: MotorCalibration(i, 0, 0, lo, hi)
             for i, (j, lo, hi) in enumerate(zip(ROBOT_JOINTS, LOWER, UPPER, strict=True), 1)},
        )
        self.motors = self.encoder.motors
        self._normalize, self._unnormalize = self.encoder._normalize, self.encoder._unnormalize
        self.state = {
            "Torque_Enable": bank((0,) * 6),
            "Goal_Position": bank(goal),
            "Present_Position": bank(pose),
            "Torque_Limit": bank((1000, 1000, 1000, 1000, 1000, 500)),
            "Lock": bank((0,) * 6),
            "Operating_Mode": bank((0,) * 6),
        }
        self.is_connected = False
        self.elbow_droop_counts = 0   # simulates STS3215 proportional-only I=0 gravity sag
        self.pawn_stop_raw = None     # simulates rigid chess pawn blocking gripper close
        self.port_handler = SimpleNamespace(ser=SimpleNamespace(fileno=lambda: 3))
        self.packet_handler = SimpleNamespace(readTxRx=self.read_block)

    def connect(self):
        self.is_connected = True

    def disconnect(self, _disable=True):
        self.is_connected = False

    def read_block(self, _port, servo_id, address, length):
        assert (address, length) == (56, 15)
        pos = self.state["Present_Position"][ROBOT_JOINTS[servo_id - 1]]
        data = [0] * 15
        data[0], data[1], data[6], data[7] = pos & 255, pos >> 8, 121, 30
        data[11], data[12] = data[0], data[1]
        return data, 0, 0

    def sync_read(self, register, *, normalize=True, num_retry=0):
        if register == "Present_Current":
            return {j: 0 for j in ROBOT_JOINTS}
        values = dict(self.state[register])
        if normalize and register in ("Present_Position", "Goal_Position"):
            ids = {j: self.motors[j].id for j in ROBOT_JOINTS}
            converted = self._normalize({ids[j]: v for j, v in values.items()})
            return {j: converted[ids[j]] for j in ROBOT_JOINTS}
        return values

    def sync_write(self, register, value, *, normalize=False, num_retry=0):
        self.state[register] = bank((value,) * 6)

    def disable_torque(self, motors=None, *, num_retry=0):
        self.state["Torque_Enable"] = bank((0,) * 6)
        self.state["Lock"] = bank((0,) * 6)


class SimFollower:
    is_calibrated = True

    def __init__(self, bus: SimBus):
        self.bus = bus
        self.calibration = {
            j: SimpleNamespace(id=i, drive_mode=0, range_min=lo, range_max=hi)
            for i, (j, lo, hi) in enumerate(zip(ROBOT_JOINTS, LOWER, UPPER, strict=True), 1)
        }

    def get_observation(self):
        values = self.bus.sync_read("Present_Position")
        return {f"{j}.pos": values[j] for j in ROBOT_JOINTS}

    def send_action(self, action):
        bus = self.bus
        raw = bus._unnormalize({bus.motors[j].id: action[f"{j}.pos"] for j in ROBOT_JOINTS})
        bus.state["Goal_Position"] = bank(raw[bus.motors[j].id] for j in ROBOT_JOINTS)
        if all(bus.state["Torque_Enable"].values()):
            updated = dict(bus.state["Goal_Position"])
            # Simulate proportional-only elbow gravity sag (actual trails goal by elbow_droop_counts).
            updated["elbow_flex"] = min(UPPER[2], updated["elbow_flex"] + bus.elbow_droop_counts)
            # Simulate pawn preventing gripper jaws from closing below pawn_stop_raw.
            if bus.pawn_stop_raw is not None:
                updated["gripper"] = max(bus.pawn_stop_raw, updated["gripper"])
            bus.state["Present_Position"] = updated
        return dict(action)


class FastClock:
    """Thread-safe virtual clock so 20 s holds complete in milliseconds during tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._now = 1000.0

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._now += max(0.0, float(seconds))
        # Yield briefly so caller/worker threads interleave deterministically.
        time.sleep(0.0002)


class CaptureFixture:
    fail_after_samples: int | None = None

    def __init__(self, _root, _gateway, notify):
        self.notify = notify
        self.rows: list[dict] = []
        self.thread = threading.Thread(target=lambda: None)

    def sample(self, stamp, row):
        self.rows.append({"stamp": stamp, "row": row})
        if len(self.rows) == 1:
            self.notify("recording", "3 cameras recording", "fixture-bundle")
        if self.fail_after_samples is not None and len(self.rows) == self.fail_after_samples:
            self.notify("idle", "Camera stream lost", "fixture-bundle")

    def stop(self, _reason=None):
        self.notify("idle", "saved", "fixture-bundle")


def witness_from_bus(bus: SimBus, *, inject_plus1_on_calls: set[int] | None = None):
    calls = {"n": 0}
    inject = inject_plus1_on_calls or set()

    def inspect(_port, _serial, *, candidate_ids, include_configuration):
        calls["n"] += 1
        probes = []
        for servo_id, joint in enumerate(ROBOT_JOINTS, 1):
            config, telemetry, runtime = [0] * 40, [0] * 15, [0] * 10
            config[:2], config[5] = FIRMWARE, servo_id
            pos = bus.state["Present_Position"][joint]
            telemetry[:2] = pos.to_bytes(2, "little")
            telemetry[6], telemetry[7] = 121, 30
            telemetry[11:13] = telemetry[:2]
            if calls["n"] in inject and servo_id == 3:
                telemetry[13:15] = [1, 0]  # real measured transient +1 idle current on ID 3
            runtime[0] = bus.state["Torque_Enable"][joint]
            runtime[2:4] = bus.state["Goal_Position"][joint].to_bytes(2, "little")
            runtime[8:10] = bus.state["Torque_Limit"][joint].to_bytes(2, "little")
            ok = {"complete": True, "communication_result": 0, "device_error": 0}
            probes.append({
                "id": servo_id, "model_number": 777, "communication_result": 0, "device_error": 0,
                "registers": {
                    "torque_enable": {"data": [bus.state["Torque_Enable"][joint]], **ok},
                    "present_telemetry": {"data": telemetry, **ok},
                    "runtime_configuration": {"data": runtime, **ok},
                    "persistent_configuration": {"data": config, **ok},
                },
            })
        return {"probes": probes, "port_closed": True, "register_writes_sent": 0, "motion_commands_sent": 0}

    return inspect, calls


def write_auth(directory, policy: sb.SandboxPolicy, *, now: datetime, window_s: int = 900, **overrides):
    bound = sb.bindings(policy, PROFILE, include_idle_evidence=False)
    auth = {
        "approved": True,
        "scope": policy.scope,
        "operator": "kelly",
        "session_id": "desk-day1",
        "authorized_utc": (now - timedelta(seconds=10)).isoformat(),
        "expires_utc": (now + timedelta(seconds=window_s)).isoformat(),
        "desk_base_and_cameras_secured": True,
        "soft_park_surface_and_board_cleared": True,
        "wrist_cable_routed_outside_fold": True,
        "power_cutoff_or_current_limit_ready": True,
        "bindings": bound,
        **overrides,
    }
    body = json.dumps(auth).encode()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sandbox-authorization.json").write_bytes(body)
    (directory / "sandbox-authorization.sha256").write_text(sha256(body).hexdigest())
    return bound


def build_sandbox(
    tmp_path,
    monkeypatch,
    *,
    policy: sb.SandboxPolicy | None = None,
    pose=PARK,
    goal=PARK,
    now_fn=None,
    capture_cls=CaptureFixture,
    route=None,
    inject_plus1_on_calls=None,
):
    import fcntl

    monkeypatch.setattr(fcntl, "ioctl", lambda *_: None)
    pol = policy or sb.SandboxPolicy(safe_park_raw=SAFE_PARK)
    bus = SimBus(pose=pose, goal=goal)
    follower = SimFollower(bus)
    clock = FastClock()
    now_dt = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    write_auth(tmp_path / "auth", pol, now=now_dt)
    inspect_fn, inspect_calls = witness_from_bus(bus, inject_plus1_on_calls=inject_plus1_on_calls)

    def make_gw():
        return SO101PhysicalGateway(
            GatewayIdentity(DIGITAL_LEADER_PORT, "fake-follower", DIGITAL_LEADER_SHA256, PROFILE),
            device_factory=lambda _: (DigitalLeader(), follower),
            clock=clock,
            sleep=clock.sleep,
            configure_devices=False,
            require_initial_follower_torque_off=True,
            exclusive_bus=True,
            verify_arm_goal_readback=True,
        )

    perm_route = route or SimpleNamespace(check_power_transition=lambda *_: {}, check=lambda *_: {}, check_observation=lambda _p: {})
    sandbox = sb.AgentSandbox(
        tmp_path / "auth",
        tmp_path / "out",
        pol,
        endpoint=lambda: ("fake-follower", PROFILE),
        gateway_factory=make_gw,
        route_factory=lambda _profile: perm_route,
        capture_factory=capture_cls,
        inspect=inspect_fn,
        clock=clock,
        sleep=clock.sleep,
        now=now_fn or (lambda: now_dt),
        root=tmp_path,
        include_idle_evidence_in_bindings=False,
    )
    return sandbox, bus, follower, clock, inspect_calls


# --- Policy & authorization boundary tests ----------------------------------


def test_policy_rejects_unsafe_bounds_and_excessive_stall_thresholds():
    with pytest.raises(PhysicalGatewayError, match="speed limits"):
        sb.SandboxPolicy(max_body_speed_deg_s=99.0)
    with pytest.raises(PhysicalGatewayError, match="stall threshold"):
        sb.SandboxPolicy(gripper_contact_error_pct=6.5)
    with pytest.raises(PhysicalGatewayError, match="tracking envelope"):
        sb.SandboxPolicy(outer_loop_integral_limit_deg=5.5)
    with pytest.raises(PhysicalGatewayError, match="safe_park_raw"):
        sb.SandboxPolicy(safe_park_raw=(100, 1085, 2887, 1205, 3561, 2045))


def test_authority_enforces_pin_checklist_bindings_and_expiry(tmp_path):
    policy = sb.SandboxPolicy()
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    bound = write_auth(tmp_path, policy, now=now, window_s=600)
    auth = sb.read_sandbox_authority(tmp_path, bound, policy, now=now)
    assert auth["operator"] == "kelly" and auth["session_id"] == "desk-day1"

    # Expired session is rejected.
    with pytest.raises(PhysicalGatewayError, match="expired"):
        sb.read_sandbox_authority(tmp_path, bound, policy, now=now + timedelta(seconds=601))

    # Changing policy invalidates prior authorization.
    other = sb.SandboxPolicy(max_body_speed_deg_s=20.0)
    with pytest.raises(PhysicalGatewayError, match="does not bind"):
        sb.read_sandbox_authority(tmp_path, sb.bindings(other, PROFILE, include_idle_evidence=False), other, now=now)

    # Missing bench safety check is rejected.
    write_auth(tmp_path, policy, now=now, wrist_cable_routed_outside_fold=False)
    with pytest.raises(PhysicalGatewayError, match="wrist_cable_routed_outside_fold"):
        sb.read_sandbox_authority(tmp_path, bound, policy, now=now)


# --- Arm, 20 s hold, outer-loop droop trim, move_delta, grip, safe_park -----


def test_arm_20s_hold_move_and_safe_park_with_transient_plus1_idle_current(tmp_path, monkeypatch):
    # Inject a real transient +1 idle-current reading on initial call 1 AND post-release call 3.
    sandbox, bus, _follower, _clock, calls = build_sandbox(
        tmp_path, monkeypatch, inject_plus1_on_calls={1, 3}
    )
    pre = sandbox.observe()
    assert pre["armed"] is False and pre["witness"]["all_six_torque_off"] is True
    assert pre["witness"]["idle_current_plus1_confirmed"]["servo_id"] == 3
    assert calls["n"] == 2

    armed = sandbox.arm()
    assert armed["armed"] is True and armed["anchor_raw"] == list(PARK)

    # Day 1 milestone: 20-second powered hold runs smoothly past the 15 s idle watchdog!
    hold_res = sandbox.hold(20.0)
    assert hold_res["status"] == "completed" and hold_res["ticks"] == 400

    # Smooth relative move inside sandbox box.
    move_res = sandbox.move_delta({"wrist_roll": 5.0, "elbow_flex": -4.0})
    assert move_res["status"] == "completed"

    # Safe-park smoothly returns to SAFE_PARK and verifies independent all-six torque off.
    receipt = sandbox.safe_park()
    assert receipt["passed"] is True and receipt["released_and_verified_off"] is True
    assert not any(bus.state["Torque_Enable"].values()) and not bus.is_connected
    assert receipt["safe_park_motion"]["status"] == "completed"
    assert abs(bus.state["Present_Position"]["elbow_flex"] - SAFE_PARK[2]) <= 1
    assert (tmp_path / "out/telemetry.jsonl").exists()
    assert (tmp_path / "out/session-receipt.json").exists()


def test_outer_loop_integral_trim_eliminates_proportional_only_elbow_droop(tmp_path, monkeypatch):
    sandbox, bus, _follower, _clock, _calls = build_sandbox(tmp_path, monkeypatch)
    # Simulate ~2.0 deg (23 counts) STS3215 proportional-only gravity droop on elbow_flex.
    bus.elbow_droop_counts = 23
    sandbox.arm()
    try:
        res = sandbox.hold(4.0, use_integral_trim=True)
        # Elbow actual should converge close to requested target despite 23-count servo sag!
        final_req = res["final_target_units"][2]
        final_meas = res["final_measured_units"][2]
        assert abs(final_req - final_meas) < 0.35
        assert res["trim_deg"][2] < -1.5  # negative trim lifts elbow against positive-count sag
        assert abs(res["trim_deg"][2]) <= sandbox.policy.outer_loop_integral_limit_deg
    finally:
        sandbox.disarm()


def test_gripper_contact_latches_gently_below_gateway_stall_limit(tmp_path, monkeypatch):
    # Start gripper open at 40% (~2612 raw), rigid wooden pawn sits at ~18% (~2288 raw).
    start_pose = (*PARK[:5], 2612)
    sandbox, bus, _follower, _clock, _calls = build_sandbox(
        tmp_path, monkeypatch, pose=start_pose, goal=start_pose
    )
    bus.pawn_stop_raw = 2288
    sandbox.arm()
    try:
        grip_res = sandbox.grip(0.0)
        assert grip_res["status"] == "completed" and grip_res["contact_detected"] is True
        # Latched target sits gripper_hold_squeeze_pct below measured pawn width (< GRIPPER_STALL_ERROR).
        measured_pct = grip_res["final_measured_units"][5]
        assert grip_res["latched_target_pct"] == pytest.approx(
            measured_pct - sandbox.policy.gripper_hold_squeeze_pct, abs=0.5
        )
        # Holding the grasped pawn for 6 seconds (> STALL_TIMEOUT_SECONDS = 5 s) must NOT fault!
        carry = sandbox.hold(6.0)
        assert carry["status"] == "completed" and sandbox.fault is None
    finally:
        receipt = sandbox.disarm()
    assert receipt["passed"] is True


def test_proactive_route_and_box_refusals_block_unsafe_targets_before_motion(tmp_path, monkeypatch):
    blocked = {"flag": False}

    def check_route(_start, _target, _alive):
        if blocked["flag"]:
            raise ValueError("Sync path enters the tabletop clearance zone.")

    route = SimpleNamespace(check_power_transition=check_route, check=check_route, check_observation=lambda _p: {})
    sandbox, bus, _follower, _clock, _calls = build_sandbox(tmp_path, monkeypatch, route=route)
    sandbox.arm()
    try:
        # Exceeding max_command_step_deg is refused before moving.
        with pytest.raises(PhysicalGatewayError, match="max_command_step_deg"):
            sandbox.move_delta({"shoulder_pan": 50.0})
        # Leaving sandbox joint box is refused before moving.
        with pytest.raises(PhysicalGatewayError, match="sandbox joint box"):
            sandbox.move_delta({"elbow_flex": 20.0})
        # SyncRoute collision rejection stops motion before sending commands.
        blocked["flag"] = True
        with pytest.raises(ValueError, match="tabletop clearance"):
            sandbox.move_delta({"shoulder_pan": 5.0})
    finally:
        receipt = sandbox.disarm()
    assert receipt["passed"] is True


def test_watchdog_idle_timeout_auto_parks_and_releases_torque(tmp_path, monkeypatch):
    policy = sb.SandboxPolicy(watchdog_idle_seconds=1.0, safe_park_raw=SAFE_PARK)
    sandbox, bus, _follower, _clock, _calls = build_sandbox(tmp_path, monkeypatch, policy=policy)
    sandbox.arm()
    # Do not send ping or commands; let the virtual clock run past watchdog_idle_seconds.
    deadline = time.monotonic() + 3.0
    while sandbox.armed and time.monotonic() < deadline:
        time.sleep(0.01)
    receipt = sandbox.disarm()
    assert not sandbox.armed and "watchdog expired" in (sandbox.fault or "").lower()
    assert receipt["released_and_verified_off"] is True
    assert not any(bus.state["Torque_Enable"].values()) and not bus.is_connected
    # Confirm watchdog smoothly moved toward SAFE_PARK before cutting torque.
    assert abs(bus.state["Present_Position"]["elbow_flex"] - SAFE_PARK[2]) <= 2


def test_camera_loss_aborts_session_and_verifies_torque_off(tmp_path, monkeypatch):
    class DroppingCapture(CaptureFixture):
        fail_after_samples = 8

    sandbox, bus, _follower, _clock, _calls = build_sandbox(
        tmp_path, monkeypatch, capture_cls=DroppingCapture
    )
    sandbox.arm()
    with pytest.raises(PhysicalGatewayError, match="Camera recording stopped"):
        sandbox.hold(5.0)
    receipt = sandbox.disarm()
    assert receipt["released_and_verified_off"] is True
    assert not any(bus.state["Torque_Enable"].values()) and not bus.is_connected


def test_json_lines_protocol_drives_full_agent_session(tmp_path, monkeypatch):
    sandbox, bus, _follower, _clock, _calls = build_sandbox(tmp_path, monkeypatch)
    for req in (
        {"op": "observe"},
        {"op": "arm"},
        {"op": "ping"},
        {"op": "move_delta", "deltas": {"wrist_roll": 3.0}},
        {"op": "hold", "duration_s": 0.5},
        {"op": "quit"},
    ):
        resp, should_exit = sb.handle_protocol_message(sandbox, req)
        assert resp["ok"] is True, resp
        if req["op"] == "quit":
            assert should_exit is True and resp["result"]["passed"] is True
        else:
            assert should_exit is False
    assert not any(bus.state["Torque_Enable"].values())


# --- Day 2 & Day 3 calibration and vision helpers (pure offline math/CV) ----


def test_solve_rigid_transform_recovers_exact_se3_and_rejects_collinear_points():
    rng = np.random.default_rng(7)
    src = rng.uniform(-0.2, 0.2, size=(12, 3))
    theta = np.deg2rad(14.5)
    rot_true = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    t_true = np.array([0.042, -0.018, 0.105])  # e.g. 10.5 cm height offset!
    dst = (src @ rot_true.T) + t_true
    fit = sb.solve_rigid_transform(src, dst)
    assert fit["rms_error_mm"] < 1e-9 and fit["max_error_mm"] < 1e-9
    assert np.allclose(fit["rotation"], rot_true, atol=1e-9)
    assert np.allclose(fit["translation_m"], t_true, atol=1e-9)

    collinear = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    with pytest.raises(PhysicalGatewayError, match="collinear"):
        sb.solve_rigid_transform(collinear, collinear)


def test_detect_aruco_tags_finds_synthetic_apriltag_marker():
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, 7, 120)
    canvas = np.full((300, 300, 3), 255, dtype=np.uint8)
    canvas[90:210, 90:210] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    tags = sb.detect_aruco_tags(canvas)
    assert len(tags) == 1 and tags[0]["id"] == 7
    assert tags[0]["center_px"] == pytest.approx([149.5, 149.5], abs=1.5)


def test_visual_servo_step_clamps_large_pixel_errors_and_respects_deadband():
    servo = sb.VisualServoStep(
        joints=("shoulder_pan", "elbow_flex"),
        jacobian_deg_per_px=((0.05, 0.0), (0.0, -0.04)),
        gain=0.5,
        deadband_px=4.0,
        max_step_deg=1.5,
    )
    done = servo.compute((2.0, -1.5))
    assert done["converged"] is True and done["deltas_deg"] == {"shoulder_pan": 0.0, "elbow_flex": 0.0}

    step = servo.compute((100.0, 10.0))
    assert step["converged"] is False and step["clamped"] is True
    assert step["deltas_deg"]["shoulder_pan"] == pytest.approx(1.5)
    assert step["deltas_deg"]["elbow_flex"] == pytest.approx(-0.2)


def test_real_sync_route_permits_safe_opening_and_blocks_folded_contact_before_motion(tmp_path, monkeypatch):
    from sim2claw.sync_route import SyncRoute

    sandbox, bus, _follower, _clock, _calls = build_sandbox(
        tmp_path, monkeypatch, route=SyncRoute(PROFILE)
    )
    sandbox.arm()
    try:
        # Moving elbow open (-5 deg) and lifting shoulder (+5 deg) passes real MuJoCo SyncRoute.
        res = sandbox.move_delta({"shoulder_lift": 5.0, "elbow_flex": -5.0})
        assert res["status"] == "completed"
        # Moving elbow deeply into folded housing contact is refused proactively before queuing.
        with pytest.raises((PhysicalGatewayError, ValueError)):
            sandbox.move_delta({"elbow_flex": 25.0})
    finally:
        receipt = sandbox.safe_park()
    assert receipt["passed"] is True and receipt["released_and_verified_off"] is True


@pytest.mark.parametrize("offset", [0, 89])
def test_group_enable_and_full_excursion_from_natural_rest_stop(tmp_path, monkeypatch, offset):
    # Start resting at natural unpowered stop ID2=935 with a stale retained Goal_Position on ID2.
    rest_pose = (2034, 935, 2954, 1195, 1211, 2494)
    stale_goal = (2034, 935 + offset, 2954, 1195, 1211, 2494)
    policy = sb.SandboxPolicy(
        joint_min_raw=(1200, 925, 1400, 960, 500, 2023),
        joint_max_raw=(2900, 2400, 2980, 3220, 3800, 3450),
        body_excursion_limit_deg=180.0,
        immediate_group_enable_after_goal=True,
        safe_park_raw=rest_pose,
    )
    sandbox, bus, _follower, _clock, _calls = build_sandbox(
        tmp_path, monkeypatch, policy=policy, pose=rest_pose, goal=stale_goal
    )
    if offset:
        with pytest.raises(PhysicalGatewayError, match="six counts"):
            sandbox.arm()
        assert not any(bus.state["Torque_Enable"].values())
        assert list(bus.state["Goal_Position"].values()) == list(stale_goal)
        return
    # Simulate drive output once group activation has occurred.
    orig_read_tx_rx = bus.packet_handler.readTxRx

    def sts3215_read_tx_rx(port, servo_id, addr, length):
        data, res, err = orig_read_tx_rx(port, servo_id, addr, length)
        if servo_id == 2 and addr == 56 and bus.state["Torque_Enable"]["shoulder_lift"] == 1:
            data[4] = 24  # nonzero PWM load once energized
        return data, res, err

    bus.packet_handler.readTxRx = sts3215_read_tx_rx
    info = sandbox.arm()
    assert info["armed"] is True and info["anchor_raw"] == list(rest_pose)
    try:
        # Unfold wrist_flex by +120 deg (>90 deg legacy cap, strictly inside 180 deg policy & 35 deg/step).
        for _ in range(4):
            step = sandbox.move_delta({"wrist_flex": 30.0})
            assert step["status"] == "completed"
    finally:
        receipt = sandbox.safe_park()
    assert receipt["passed"] is True and receipt["released_and_verified_off"] is True
    # Safe park smoothly returned all 6 joints back to the natural rest pose before releasing torque.
    assert abs(bus.state["Present_Position"]["wrist_flex"] - rest_pose[3]) <= 2
    assert abs(bus.state["Present_Position"]["shoulder_lift"] - rest_pose[1]) <= 2

