"""Tests for the LeRobot-native SO-101 control driver and pose/calibration module."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control import (
    DEFAULT_ARM_TORQUE_LIMIT,
    DEFAULT_GRIPPER_TORQUE_LIMIT,
    DEFAULT_MOTION_ACCELERATION,
    DEFAULT_MOTION_VELOCITY,
    JOINTS,
    MAX_SEGMENT_VELOCITY,
    MIN_SEGMENT_VELOCITY,
    MOTOR_IDS,
    READY_POSE,
    REST_RAW,
    ArmState,
    FeetechArmBus,
    MockArmBus,
    SO101Arm,
    joint_limits,
    load_calibration,
    named_poses,
    pose_raw_to_user,
    pose_user_to_raw,
    raw_to_user,
    user_to_raw,
)


def test_calibration_roundtrip_and_clamping(tmp_path: Path) -> None:
    # Missing file path falls back to built-in SO-101 defaults cleanly
    cal = load_calibration(tmp_path / "missing_calibration.json")
    assert set(cal.keys()) == set(JOINTS)
    assert all(cal[j].id == MOTOR_IDS[j] for j in JOINTS)
    assert cal["gripper"].is_gripper is True
    assert all(not cal[j].is_gripper for j in JOINTS if j != "gripper")

    # Exact LeRobot STS3215 (resolution 4095) round-trip for REST_RAW & READY_POSE
    rest_user = pose_raw_to_user(REST_RAW, cal)
    assert pose_user_to_raw(rest_user, cal) == REST_RAW
    ready_raw = pose_user_to_raw(READY_POSE, cal)
    for j in JOINTS:
        assert cal[j].range_min <= ready_raw[j] <= cal[j].range_max
        back_user = raw_to_user(j, ready_raw[j], cal)
        assert back_user == pytest.approx(READY_POSE[j], abs=0.1)

    # Strict EEPROM clamping on out-of-range user inputs
    for j in JOINTS:
        if j == "gripper":
            assert user_to_raw(j, -50.0, cal) == cal[j].range_min
            assert user_to_raw(j, 150.0, cal) == cal[j].range_max
        else:
            assert user_to_raw(j, -999.0, cal) == cal[j].range_min
            assert user_to_raw(j, 999.0, cal) == cal[j].range_max

    # Flipped gripper drive_mode=1 round-trip
    custom_path = tmp_path / "flipped_gripper.json"
    custom_data = {
        j: {
            "id": cal[j].id,
            "drive_mode": 1 if j == "gripper" else 0,
            "homing_offset": cal[j].homing_offset,
            "range_min": cal[j].range_min,
            "range_max": cal[j].range_max,
        }
        for j in JOINTS
    }
    custom_path.write_text(json.dumps(custom_data), encoding="utf-8")
    cal_flip = load_calibration(custom_path)
    assert raw_to_user("gripper", cal_flip["gripper"].range_min, cal_flip) == pytest.approx(100.0)
    assert raw_to_user("gripper", cal_flip["gripper"].range_max, cal_flip) == pytest.approx(0.0)
    assert user_to_raw("gripper", 100.0, cal_flip) == cal_flip["gripper"].range_min
    assert user_to_raw("gripper", 0.0, cal_flip) == cal_flip["gripper"].range_max

    # Limits and named poses
    limits = joint_limits(cal)
    assert limits["gripper"] == {"min": 0.0, "max": 100.0, "unit": "%"}
    assert all(limits[j]["unit"] == "deg" and limits[j]["min"] < limits[j]["max"] for j in JOINTS[:-1])
    poses = named_poses(cal)
    assert set(poses.keys()) == {"rest", "ready"}
    assert poses["ready"] == READY_POSE
    assert pose_user_to_raw(poses["rest"], cal) == REST_RAW


def test_wake_from_rest_slumped_hand_moved_and_nonzero_idle_current(tmp_path: Path) -> None:
    # 1. Normal rest with nonzero idle current=1 (MUST SUCCEED, zero idle-current abort!)
    bus = MockArmBus(idle_current=1)
    # Seed stale Goal_Position far from Present_Position to verify 0-tick jump seeding
    bus.goal_raw["elbow_flex"] = 1800
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json", telemetry_root=tmp_path / "runs")
    state = arm.connect()
    assert state.connected is True
    assert state.awake is False
    assert all(state.current[j] == 1 for j in JOINTS)

    woke = arm.wake(torque_ramp_s=0.02)
    assert woke.awake is True
    assert woke.estop_triggered is False
    assert woke.raw == REST_RAW  # 0-tick jump: did NOT snap to stale goal 1800!
    for j in JOINTS:
        assert bus.torque_enabled[j] == 1
        expected_limit = DEFAULT_GRIPPER_TORQUE_LIMIT if j == "gripper" else DEFAULT_ARM_TORQUE_LIMIT
        assert bus.torque_limit[j] == expected_limit
        assert bus.configured[j]["Operating_Mode"] == 0
        assert bus.configured[j]["P_Coefficient"] == 16
        assert bus.configured[j]["I_Coefficient"] == 0
        assert bus.configured[j]["D_Coefficient"] == 32
    assert bus.configured["gripper"]["Max_Torque_Limit"] == 500
    assert bus.configured["gripper"]["Protection_Current"] == 250
    assert bus.configured["gripper"]["Overload_Torque"] == 25

    # 2. Wake from slumped pose (60-count elbow drift)
    slumped_raw = dict(REST_RAW)
    slumped_raw["elbow_flex"] = REST_RAW["elbow_flex"] - 60
    bus_slumped = MockArmBus(initial_raw=slumped_raw, idle_current=1)
    bus_slumped.goal_raw["elbow_flex"] = REST_RAW["elbow_flex"]
    arm_slumped = SO101Arm(bus=bus_slumped, calibration_path=tmp_path / "missing.json")
    st_slumped = arm_slumped.wake(torque_ramp_s=0.01)
    assert st_slumped.awake is True
    assert st_slumped.raw["elbow_flex"] == REST_RAW["elbow_flex"] - 60  # Held slumped pose with 0-tick jump

    # 3. Wake from hand-moved wrist pose
    hand_raw = dict(REST_RAW)
    hand_raw["wrist_roll"] = REST_RAW["wrist_roll"] + 420
    hand_raw["wrist_flex"] = REST_RAW["wrist_flex"] + 310
    bus_hand = MockArmBus(initial_raw=hand_raw, idle_current=1)
    arm_hand = SO101Arm(bus=bus_hand, calibration_path=tmp_path / "missing.json")
    st_hand = arm_hand.wake(torque_ramp_s=0.01)
    assert st_hand.awake is True
    assert st_hand.raw["wrist_roll"] == hand_raw["wrist_roll"]
    assert st_hand.raw["wrist_flex"] == hand_raw["wrist_flex"]


def test_single_joint_wrist_roll_leaves_other_five_motors_off(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json")
    start_state = arm.connect()
    start_roll = start_state.positions["wrist_roll"]
    other_joints = [j for j in JOINTS if j != "wrist_roll"]

    # Step +20 deg on wrist_roll ONLY
    st_plus = arm.step_joint("wrist_roll", +20.0, duration_s=0.05, single_joint_only=True, hold=True)
    assert st_plus.positions["wrist_roll"] == pytest.approx(start_roll + 20.0, abs=0.15)
    assert bus.torque_enabled["wrist_roll"] == 1
    assert bus.torque_limit["wrist_roll"] == DEFAULT_ARM_TORQUE_LIMIT  # Full 1000, NO 5% cap!
    for j in other_joints:
        assert bus.torque_enabled[j] == 0
        assert j not in bus.configured
        assert bus.positions_raw[j] == REST_RAW[j]

    # Step -20 deg back on wrist_roll ONLY
    st_back = arm.step_joint("wrist_roll", -20.0, duration_s=0.05, single_joint_only=True, hold=True)
    assert st_back.positions["wrist_roll"] == pytest.approx(start_roll, abs=0.15)
    assert bus.torque_enabled["wrist_roll"] == 1
    assert bus.torque_limit["wrist_roll"] == DEFAULT_ARM_TORQUE_LIMIT
    for j in other_joints:
        assert bus.torque_enabled[j] == 0
        assert j not in bus.configured


def test_full_arm_unfold_move_soft_park_gravity_drop_and_rewake(tmp_path: Path) -> None:
    # Simulate 45-count gravity drop on elbow_flex when torque turns off
    bus = MockArmBus(settle_offsets_raw={"elbow_flex": -45})
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json", telemetry_root=tmp_path / "runs")
    arm.connect()
    arm.wake(torque_ramp_s=0.01)

    # Unfold from rest to READY_POSE and hold
    st_ready = arm.unfold(duration_s=0.08)
    assert st_ready.awake is True
    for j in JOINTS:
        assert st_ready.positions[j] == pytest.approx(READY_POSE[j], abs=0.2)
        assert st_ready.torque_enabled[j] == 1

    # Full-arm elbow + shoulder lift + hold
    st_lifted = arm.move_to({"elbow_flex": 30.0, "shoulder_lift": -20.0}, duration_s=0.06, hold=True)
    assert st_lifted.awake is True
    assert st_lifted.positions["elbow_flex"] == pytest.approx(30.0, abs=0.2)
    assert st_lifted.positions["shoulder_lift"] == pytest.approx(-20.0, abs=0.2)

    # Soft Park & Sleep with simulated 45-count gravity drop — MUST NOT fail or lock out!
    bus.torque_limit_history.clear()
    st_parked = arm.park(duration_s=0.08, soft_ramp_s=0.06)
    assert st_parked.awake is False
    assert all(st_parked.torque_enabled[j] == 0 for j in JOINTS)
    # Confirm soft torque ramp occurred (600 -> 350 -> 180 -> 90 -> 40 -> 0 on arm joints)
    arm_ramp = [step["elbow_flex"] for step in bus.torque_limit_history if "elbow_flex" in step]
    assert [600, 350, 180, 90, 40, 0] == arm_ramp[:6]
    # Confirm simulated 45-count gravity drop happened on torque-off
    assert st_parked.raw["elbow_flex"] == REST_RAW["elbow_flex"] - 45

    # Immediately re-Wake from the gravity-dropped pose without error or repositioning!
    st_rewoke = arm.wake(torque_ramp_s=0.01)
    assert st_rewoke.awake is True
    assert st_rewoke.raw["elbow_flex"] == REST_RAW["elbow_flex"] - 45
    assert all(bus.torque_enabled[j] == 1 for j in JOINTS)
    assert bus.torque_limit["elbow_flex"] == DEFAULT_ARM_TORQUE_LIMIT
    assert bus.torque_limit["gripper"] == DEFAULT_GRIPPER_TORQUE_LIMIT

    # Damping fallback when firmware does not support Torque_Enable=2
    bus.damping_supported = False
    st_asleep = arm.sleep(soft_ramp_s=0.02, use_damping=True)
    assert st_asleep.awake is False
    assert all(st_asleep.torque_enabled[j] == 0 for j in JOINTS)


def test_instant_estop_aborts_mid_trajectory(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json", telemetry_root=tmp_path / "runs")
    arm.connect()
    arm.wake(torque_ramp_s=0.0)

    segments = [
        ("phase1", {"shoulder_pan": 40.0, "elbow_flex": 60.0}, 0.5),
        ("phase2", {"shoulder_pan": -40.0, "elbow_flex": 40.0}, 0.5),
        ("phase3", {"shoulder_pan": 0.0, "elbow_flex": 45.0}, 0.5),
    ]
    result_box: dict[str, Any] = {}

    def worker() -> None:
        result_box["res"] = arm.move_trajectory(segments, record=True, hold_end=True, hz=50.0)

    t_start = time.monotonic()
    thread = threading.Thread(target=worker)
    thread.start()

    # Wait until trajectory is actively running
    deadline = time.monotonic() + 1.0
    while not arm.is_busy() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.06)

    estop_state = arm.estop()
    assert estop_state.estop_triggered is True
    assert estop_state.awake is False
    assert all(estop_state.torque_enabled[j] == 0 for j in JOINTS)

    thread.join(timeout=0.5)
    elapsed = time.monotonic() - t_start
    assert not thread.is_alive()
    assert elapsed < 0.5  # Aborted immediately, well short of 1.5s full trajectory!

    res = result_box["res"]
    assert res["ok"] is False
    assert res["aborted"] is True
    assert res["phases_completed"] < 3

    # A queued continuation must not clear a stop between trajectory stages.
    followup = arm.move_trajectory(segments, record=False, hold_end=True)
    assert followup["aborted"] and followup["phases_completed"] == 0
    assert arm.read_state().estop_triggered
    assert all(bus.torque_enabled[j] == 0 for j in JOINTS)

    # A separate explicit wake clears the stop.
    recovered = arm.wake(torque_ramp_s=0.0)
    assert recovered.estop_triggered is False
    assert recovered.awake is True


def test_immutable_jsonl_telemetry_and_state_serialization(tmp_path: Path) -> None:
    arm = SO101Arm(sim=True, calibration_path=tmp_path / "missing.json", telemetry_root=tmp_path / "runs")
    arm.connect()
    arm.wake(torque_ramp_s=0.0)

    segments = [
        ("approach", {"shoulder_pan": 15.0, "elbow_flex": 55.0}, 0.06),
        ("grasp", {"gripper": 60.0}, 0.06),
    ]
    res = arm.move_trajectory(segments, record=True, hold_end=True, hz=50.0)
    assert res["ok"] is True
    assert res["aborted"] is False
    assert res["phases_completed"] == 2
    assert res["telemetry_path"] is not None

    tpath = Path(res["telemetry_path"])
    assert tpath.exists()
    assert tpath.name == "telemetry.jsonl"
    lines = [json.loads(line) for line in tpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 4

    expected_keys = {"step", "t", "encoder_timestamp", "phase", "target_deg", "measured_deg", "raw", "load", "current", "temp"}
    prev_t = -1.0
    for idx, row in enumerate(lines, start=1):
        assert set(row.keys()) == expected_keys
        assert row["step"] == idx
        assert row["t"] >= prev_t
        prev_t = row["t"]
        for field in ("target_deg", "measured_deg", "raw", "load", "current", "temp"):
            assert set(row[field].keys()) == set(JOINTS)

    phases_seen = [row["phase"] for row in lines]
    assert "approach" in phases_seen and "grasp" in phases_seen
    assert phases_seen.index("approach") < phases_seen.index("grasp")

    # ArmState.to_dict() round-trips cleanly as JSON
    state = arm.read_state()
    assert isinstance(state, ArmState)
    payload = json.loads(json.dumps(state.to_dict()))
    assert payload["mode"] == "sim"
    assert payload["connected"] is True
    assert payload["awake"] is True
    assert set(payload["positions"].keys()) == set(JOINTS)


def test_feetech_arm_bus_register_contract_mocked() -> None:
    """Verify FeetechArmBus uses exact LeRobot STS3215 registers with normalize=False (no serial I/O)."""

    class FakeFeetechMotorsBus:
        def __init__(self) -> None:
            self.is_connected = False
            self.writes: list[tuple[str, str, int, bool]] = []
            self.sync_writes: list[tuple[str, dict[str, int], bool]] = []
            self.disconnect_calls: list[bool] = []
            self.reject_damping = False
            self.fail_motor: str | None = None

        def connect(self) -> None:
            self.is_connected = True

        def disconnect(self, disable_torque: bool = True) -> None:
            self.disconnect_calls.append(disable_torque)
            self.is_connected = False

        def sync_read(self, data_name: str, motors: list[str], *, normalize: bool = True, num_retry: int = 0) -> dict[str, int]:
            assert normalize is False
            values = {
                "Present_Position": REST_RAW,
                "Torque_Enable": {j: 1 for j in JOINTS},
                "Present_Load": {j: -250 for j in JOINTS},
                "Present_Current": {j: 12 for j in JOINTS},
                "Present_Temperature": {j: 34 for j in JOINTS},
                "Present_Voltage": {j: 121 for j in JOINTS},
            }[data_name]
            return {m: values[m] for m in motors}

        def sync_write(self, data_name: str, values: dict[str, int], *, normalize: bool = True, num_retry: int = 0) -> None:
            assert normalize is False
            self.sync_writes.append((data_name, dict(values), normalize))

        def write(self, data_name: str, motor: str, value: int, *, normalize: bool = True, num_retry: int = 0) -> None:
            assert normalize is False
            if self.fail_motor == motor:
                raise RuntimeError("comms error")
            if data_name == "Torque_Enable" and value == 2 and self.reject_damping:
                raise RuntimeError("damping unsupported")
            self.writes.append((data_name, motor, int(value), normalize))

    fake = FakeFeetechMotorsBus()
    bus = FeetechArmBus(port="/dev/cu.usbmodemTEST")
    bus._bus = fake
    bus.connect()
    assert bus.is_connected() is True
    assert bus.read_positions_raw() == REST_RAW

    tel = bus.read_telemetry()
    assert tel["elbow_flex"]["load"] == pytest.approx(-25.0)
    assert tel["elbow_flex"]["voltage_v"] == pytest.approx(12.1)
    assert tel["elbow_flex"]["temperature_c"] == pytest.approx(34.0)
    assert tel["elbow_flex"]["current"] == 12

    bus.configure_motor("gripper", torque_limit=150)
    reg_writes = [(r, v) for r, m, v, _ in fake.writes if m == "gripper"]
    assert reg_writes == [
        ("Torque_Enable", 0),
        ("Lock", 0),
        ("Operating_Mode", 0),
        ("P_Coefficient", 16),
        ("I_Coefficient", 0),
        ("D_Coefficient", 32),
        ("Max_Torque_Limit", 500),
        ("Protection_Current", 250),
        ("Overload_Torque", 25),
        ("Lock", 1),
        ("Torque_Limit", 150),
    ]

    # Damping fallback: Torque_Enable=2 rejected -> falls back to 0 cleanly
    fake.writes.clear()
    fake.reject_damping = True
    bus.write_torque_enable({"elbow_flex": 2})
    assert fake.writes == [("Torque_Enable", "elbow_flex", 0, False)]

    # E-STOP off continues disabling remaining motors even if one raises
    fake.writes.clear()
    fake.fail_motor = "shoulder_pan"
    with pytest.raises(RuntimeError):
        bus.write_torque_enable({j: 0 for j in JOINTS})
    disabled_motors = [m for r, m, v, _ in fake.writes if r == "Torque_Enable" and v == 0]
    assert disabled_motors == [j for j in JOINTS if j != "shoulder_pan"]

    # Motion profile sync_write contract and clamping
    fake.sync_writes.clear()
    bus.write_motion_profile(
        acceleration={"elbow_flex": 0, "shoulder_lift": 300, "wrist_flex": 20},
        velocity={"elbow_flex": -10, "shoulder_lift": 5000, "wrist_flex": 280},
    )
    assert fake.sync_writes == [
        ("Acceleration", {"elbow_flex": 1, "shoulder_lift": 254, "wrist_flex": 20}, False),
        ("Goal_Velocity", {"elbow_flex": 0, "shoulder_lift": 3400, "wrist_flex": 280}, False),
    ]

    # Disconnect defaults to disable_torque=False so closing serial never drops an awake arm
    bus.disconnect()
    assert fake.disconnect_calls == [False]


def test_motion_profile_applied_during_wake_and_segment_and_restored(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json")
    arm.connect()

    # Wake seeds gentle positive RAM acceleration and velocity defaults
    arm.wake(torque_ramp_s=0.0)
    assert all(bus.acceleration[j] == DEFAULT_MOTION_ACCELERATION for j in JOINTS)
    assert all(bus.goal_velocity[j] == DEFAULT_MOTION_VELOCITY for j in JOINTS)

    # Move elbow_flex by -30 deg over 2.5s (simulated fast with high hz? No, check math with duration_s=0.1 and 2.5s logic)
    start_elbow = arm.read_state().positions["elbow_flex"]
    target_elbow = start_elbow - 30.0
    start_raw = bus.positions_raw["elbow_flex"]
    goal_raw = user_to_raw("elbow_flex", target_elbow, arm.calibration)
    delta_raw = abs(goal_raw - start_raw)

    bus.acceleration_history.clear()
    bus.goal_velocity_history.clear()
    dur_s = 0.25
    st = arm.move_to({"elbow_flex": target_elbow}, duration_s=dur_s, hz=50.0, hold=True)
    assert st.raw["elbow_flex"] == goal_raw

    # First profile write is the velocity-matched segment profile; second restores default profile
    assert len(bus.acceleration_history) == 2
    assert len(bus.goal_velocity_history) == 2
    seg_acc, restored_acc = bus.acceleration_history
    seg_vel, restored_vel = bus.goal_velocity_history

    assert seg_acc == {"elbow_flex": DEFAULT_MOTION_ACCELERATION}
    assert restored_acc == {"elbow_flex": DEFAULT_MOTION_ACCELERATION}
    assert restored_vel == {"elbow_flex": DEFAULT_MOTION_VELOCITY}

    v_peak = (3.141592653589793 / 2.0) * delta_raw / dur_s
    expected_seg_vel = max(MIN_SEGMENT_VELOCITY, min(MAX_SEGMENT_VELOCITY, int(round(v_peak * 1.80))))
    assert seg_vel == {"elbow_flex": expected_seg_vel}
    assert seg_vel["elbow_flex"] > 0

    # Zero-delta move still uses positive MIN_SEGMENT_VELOCITY (never 0 = unlimited)
    bus.goal_velocity_history.clear()
    arm.move_to({"elbow_flex": st.positions["elbow_flex"]}, duration_s=0.05, hz=50.0, hold=True)
    assert bus.goal_velocity_history[0] == {"elbow_flex": MIN_SEGMENT_VELOCITY}
    assert bus.goal_velocity_history[-1] == {"elbow_flex": DEFAULT_MOTION_VELOCITY}

    # E-STOP abort during move must NOT write extra restore profile registers in finally
    bus.goal_velocity_history.clear()
    orig_write = bus.write_goal_raw
    writes_before_estop = 0

    def _estop_mid_segment(goals: dict[str, int]) -> None:
        nonlocal writes_before_estop
        orig_write(goals)
        writes_before_estop += 1
        if writes_before_estop == 2:
            arm.estop()

    bus.write_goal_raw = _estop_mid_segment  # type: ignore[method-assign]
    aborted_st = arm.move_to({"elbow_flex": start_elbow}, duration_s=0.2, hz=50.0, hold=True)
    assert aborted_st.estop_triggered is True
    assert len(bus.goal_velocity_history) == 1


def test_interpolate_segment_skips_duplicate_raw_writes_and_hits_exact_target(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json")
    arm.connect()
    arm.wake(torque_ramp_s=0.0)

    writes: list[dict[str, int]] = []
    orig_write = bus.write_goal_raw

    def _record_write(goals: dict[str, int]) -> None:
        writes.append(dict(goals))
        orig_write(goals)

    bus.write_goal_raw = _record_write  # type: ignore[method-assign]

    # Small ~1 deg (~11 ticks) move over 100 interpolation steps -> many duplicate rounded ticks must be skipped
    start_elbow = arm.read_state().positions["elbow_flex"]
    target_elbow = start_elbow - 1.0
    expected_raw = user_to_raw("elbow_flex", target_elbow, arm.calibration)
    expected_delta = abs(expected_raw - bus.positions_raw["elbow_flex"])
    assert expected_delta < 20

    st = arm.move_to({"elbow_flex": target_elbow}, duration_s=0.1, hz=1000.0, hold=True)
    assert st.raw["elbow_flex"] == expected_raw
    assert len(writes) <= expected_delta
    assert writes[-1] == {"elbow_flex": expected_raw}
    for prev, curr in zip(writes, writes[1:]):
        assert prev != curr

    # Zero-delta move sends the exact target once on the final step
    writes.clear()
    st_same = arm.move_to({"elbow_flex": st.positions["elbow_flex"]}, duration_s=0.04, hz=50.0, hold=True)
    assert st_same.raw["elbow_flex"] == expected_raw
    assert writes == [{"elbow_flex": expected_raw}]


def test_read_state_uses_live_interpolated_cache_when_busy_without_bus_reads(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json")
    arm.connect()
    arm.wake(torque_ramp_s=0.0)

    start_raw = bus.positions_raw["elbow_flex"]
    start_deg = arm.read_state().positions["elbow_flex"]
    target_deg = start_deg - 30.0
    target_raw = user_to_raw("elbow_flex", target_deg, arm.calibration)

    mid_motion = threading.Event()
    release_motion = threading.Event()
    writes_seen = 0
    orig_write = bus.write_goal_raw

    def _pause_mid_move(goals: dict[str, int]) -> None:
        nonlocal writes_seen
        orig_write(goals)
        writes_seen += 1
        if writes_seen == 5:
            mid_motion.set()
            release_motion.wait(timeout=2.0)

    bus.write_goal_raw = _pause_mid_move  # type: ignore[method-assign]

    worker = threading.Thread(
        target=lambda: arm.move_to({"elbow_flex": target_deg}, duration_s=0.2, hz=50.0, hold=True),
        daemon=True,
    )
    worker.start()
    assert mid_motion.wait(timeout=2.0)

    # Now count bus reads while polling read_state(use_cache_if_busy=True)
    pos_reads = 0
    tel_reads = 0
    orig_read_pos = bus.read_positions_raw
    orig_read_tel = bus.read_telemetry

    def _count_pos() -> dict[str, int]:
        nonlocal pos_reads
        pos_reads += 1
        return orig_read_pos()

    def _count_tel() -> dict[str, dict[str, float | int]]:
        nonlocal tel_reads
        tel_reads += 1
        return orig_read_tel()

    bus.read_positions_raw = _count_pos  # type: ignore[method-assign]
    bus.read_telemetry = _count_tel  # type: ignore[method-assign]

    cached_state = arm.read_state(use_cache_if_busy=True)
    assert pos_reads == 0
    assert tel_reads == 0
    assert cached_state.busy is True
    assert cached_state.active_action == "move"
    assert cached_state.awake is True
    assert cached_state.raw["elbow_flex"] != start_raw
    assert cached_state.raw["elbow_flex"] == bus.goal_raw["elbow_flex"]
    assert cached_state.positions["elbow_flex"] != pytest.approx(start_deg, abs=0.05)

    # Explicit live read (default use_cache_if_busy=False) still reads bus directly
    live_state = arm.read_state()
    assert pos_reads == 1
    assert tel_reads == 1
    assert live_state.busy is True

    release_motion.set()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert bus.positions_raw["elbow_flex"] == target_raw


def test_record_trajectory_samples_telemetry_without_per_step_telemetry_storm(tmp_path: Path) -> None:
    bus = MockArmBus()
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json", telemetry_root=tmp_path / "runs")
    arm.connect()
    arm.wake(torque_ramp_s=0.0)

    tel_reads = 0
    orig_read_tel = bus.read_telemetry

    def _count_tel() -> dict[str, dict[str, float | int]]:
        nonlocal tel_reads
        tel_reads += 1
        return orig_read_tel()

    bus.read_telemetry = _count_tel  # type: ignore[method-assign]

    # 1 segment with 25 steps (0.5s at 50 Hz) -> should NOT call read_telemetry 25 times
    res = arm.move_trajectory([("lift", {"elbow_flex": 40.0}, 0.5)], record=True, hold_end=True, hz=50.0)
    assert res["ok"] is True
    # Only _ensure_awake (1) + segment end (1) + final read_state (1) = 3 telemetry reads total (not 25+)
    assert tel_reads <= 4
    rows = [json.loads(line) for line in Path(res["telemetry_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 5
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))


def test_settle_trim_reduces_gravity_and_pan_lag_without_touching_gripper_or_blocking_estop(tmp_path: Path) -> None:
    # Simulate 12-tick pan/lift lag and 10-tick gripper lag
    bus = MockArmBus(tracking_lag_raw={"shoulder_pan": -12, "shoulder_lift": -12, "gripper": -10})
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing.json", telemetry_root=tmp_path / "runs")
    arm.connect()
    arm.wake(torque_ramp_s=0.0)

    target_pose = {
        "shoulder_pan": -14.7,
        "shoulder_lift": 1.8,
        "elbow_flex": 13.3,
        "wrist_flex": 75.1,
        "wrist_roll": -8.3,
        "gripper": 16.0,
    }
    expected_raw = {j: user_to_raw(j, target_pose[j], arm.calibration) for j in JOINTS}

    # Without trim, pan & lift sit 12 ticks behind target
    arm.move_to(target_pose, duration_s=0.04, hz=50.0, hold=True)
    assert expected_raw["shoulder_pan"] - bus.positions_raw["shoulder_pan"] == 12
    assert expected_raw["shoulder_lift"] - bus.positions_raw["shoulder_lift"] == 12
    gripper_goal_before = bus.goal_raw["gripper"]
    gripper_pos_before = bus.positions_raw["gripper"]

    # Track goal writes during settle trim to verify gripper is NEVER written
    trim_writes: list[dict[str, int]] = []
    orig_write = bus.write_goal_raw

    def _record_trim(goals: dict[str, int]) -> None:
        trim_writes.append(dict(goals))
        orig_write(goals)

    bus.write_goal_raw = _record_trim  # type: ignore[method-assign]
    aborted = arm._settle_trim_arm(target_pose, max_passes=2, tol_ticks=2, max_nudge_ticks=35, settle_s=0.005)
    assert aborted is False
    assert len(trim_writes) == 2
    assert all("gripper" not in w for w in trim_writes)
    assert bus.goal_raw["gripper"] == gripper_goal_before
    assert bus.positions_raw["gripper"] == gripper_pos_before
    assert abs(expected_raw["shoulder_pan"] - bus.positions_raw["shoulder_pan"]) <= 2
    assert abs(expected_raw["shoulder_lift"] - bus.positions_raw["shoulder_lift"]) <= 2

    # End-to-end move_trajectory with trim_phases also converges <= 2 ticks
    bus.write_goal_raw = orig_write  # type: ignore[method-assign]
    res = arm.move_trajectory(
        [("descend_to_grasp", target_pose, 0.04)],
        record=False,
        hold_end=True,
        trim_phases={"descend_to_grasp"},
        trim_settle_s=0.005,
    )
    assert res["ok"] is True
    assert abs(expected_raw["shoulder_pan"] - bus.positions_raw["shoulder_pan"]) <= 2
    assert abs(expected_raw["shoulder_lift"] - bus.positions_raw["shoulder_lift"]) <= 2

    # Instant E-STOP wakes _settle_trim_arm immediately during settle wait
    done_box: dict[str, bool] = {}

    def _run_slow_trim() -> None:
        done_box["aborted"] = arm._settle_trim_arm(target_pose, max_passes=2, settle_s=1.0)

    t0 = time.monotonic()
    th = threading.Thread(target=_run_slow_trim)
    th.start()
    time.sleep(0.03)
    arm.estop()
    th.join(timeout=0.5)
    assert not th.is_alive()
    assert (time.monotonic() - t0) < 0.4
    assert done_box["aborted"] is True

