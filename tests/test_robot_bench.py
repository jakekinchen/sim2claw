"""Offline unit tests for sim2claw.robot_bench (zero physical hardware access)."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pytest

from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, PhysicalGatewayError, ROBOT_JOINTS, SO101PhysicalGateway
from sim2claw.robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    RobotKinematics,
    SysIDv2Feedforward,
    Waypoint,
    compile_trajectory,
    execute_plan,
    preview_plan,
    raw_to_units,
    units_to_raw,
)
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE


SAMPLE_CAL: dict[str, Any] = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 1094, "range_min": 721, "range_max": 3448},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": -703, "range_min": 890, "range_max": 3325},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": -168, "range_min": 875, "range_max": 3090},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": 250, "range_min": 880, "range_max": 3266},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 1015, "range_min": 0, "range_max": 4095},
    "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 97, "range_min": 2023, "range_max": 3497},
}


class _FakeBus:
    def __init__(self, start_raw: list[int], initial_goals_raw: list[int] | None = None) -> None:
        self.calibration = {
            j: type("Cal", (), SAMPLE_CAL[j])() for j in ROBOT_JOINTS
        }
        self.motors = {
            j: type("Mot", (), {"id": SAMPLE_CAL[j]["id"], "model": "sts3215"})()
            for j in ROBOT_JOINTS
        }
        self.raw = {j: int(start_raw[i]) for i, j in enumerate(ROBOT_JOINTS)}
        goals = initial_goals_raw if initial_goals_raw is not None else start_raw
        self.goals = {j: int(goals[i]) for i, j in enumerate(ROBOT_JOINTS)}
        self.torque = {j: 0 for j in ROBOT_JOINTS}
        self.lock = {j: 1 for j in ROBOT_JOINTS}
        self.is_connected = False
        self.grip_floor_raw: int | None = None  # simulates rigid pawn inside jaws
        self.packet_handler = self
        self.port_handler = self
        self.ser = self
        self.transaction = lambda: None

    def fileno(self) -> int:
        return 0

    def connect(self) -> None:
        self.is_connected = True

    def disconnect(self, _disable_torque: bool = True) -> None:
        if _disable_torque:
            self.disable_torque()
        self.is_connected = False

    def disable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
        targets = ROBOT_JOINTS if motors is None else ([motors] if isinstance(motors, str) else list(motors))
        for j in targets:
            self.torque[j] = 0
            self.lock[j] = 0

    def _normalize(self, ids_values: dict[int, int]) -> dict[int, float]:
        id_to_j = {SAMPLE_CAL[j]["id"]: j for j in ROBOT_JOINTS}
        raw_list = [0] * 6
        for mid, val in ids_values.items():
            raw_list[ROBOT_JOINTS.index(id_to_j[mid])] = int(val)
        units = raw_to_units(SAMPLE_CAL, raw_list)
        return {SAMPLE_CAL[j]["id"]: float(units[i]) for i, j in enumerate(ROBOT_JOINTS)}

    def _unnormalize(self, ids_values: dict[int, float]) -> dict[int, int]:
        id_to_j = {SAMPLE_CAL[j]["id"]: j for j in ROBOT_JOINTS}
        u = [0.0] * 6
        for mid, val in ids_values.items():
            u[ROBOT_JOINTS.index(id_to_j[mid])] = float(val)
        r = units_to_raw(SAMPLE_CAL, u)
        return {SAMPLE_CAL[j]["id"]: int(r[i]) for i, j in enumerate(ROBOT_JOINTS)}

    def sync_read(self, register: str, normalize: bool = True, num_retry: int = 0) -> dict[str, Any]:
        self.transaction()
        if register == "Torque_Enable":
            return dict(self.torque)
        if register == "Lock":
            return dict(self.lock)
        if register == "Operating_Mode":
            return {j: 0 for j in ROBOT_JOINTS}
        if register == "Present_Current":
            return {j: 0 for j in ROBOT_JOINTS}
        if register == "Present_Position":
            if not normalize:
                return dict(self.raw)
            units = raw_to_units(SAMPLE_CAL, [self.raw[j] for j in ROBOT_JOINTS])
            return {j: float(units[i]) for i, j in enumerate(ROBOT_JOINTS)}
        if register == "Goal_Position":
            if not normalize:
                return dict(self.goals)
            units = raw_to_units(SAMPLE_CAL, [self.goals[j] for j in ROBOT_JOINTS])
            return {j: float(units[i]) for i, j in enumerate(ROBOT_JOINTS)}
        raise KeyError(register)

    def sync_write(self, register: str, values: Any, normalize: bool = True, num_retry: int = 0) -> None:
        self.transaction()
        if register == "Torque_Enable":
            for j in ROBOT_JOINTS:
                self.torque[j] = int(values[j] if isinstance(values, dict) else values)
        elif register == "Lock":
            for j in ROBOT_JOINTS:
                self.lock[j] = int(values[j] if isinstance(values, dict) else values)
        elif register == "Goal_Position":
            for j, val in values.items():
                if normalize:
                    raw_val = self._unnormalize({SAMPLE_CAL[j]["id"]: float(val)})[SAMPLE_CAL[j]["id"]]
                else:
                    raw_val = int(val)
                self.goals[j] = raw_val
                if self.torque[j] == 1:
                    if j == "gripper" and self.grip_floor_raw is not None:
                        self.raw[j] = max(raw_val, self.grip_floor_raw)
                    else:
                        self.raw[j] = raw_val

    def readTxRx(self, _port: Any, servo_id: int, address: int, length: int):
        self.transaction()
        assert address == 56 and length == 15
        j = ROBOT_JOINTS[servo_id - 1]
        pos = self.raw[j]
        data = [
            pos & 0xFF, (pos >> 8) & 0xFF,
            0, 0,  # vel
            0, 0,  # load
            122, 30,  # V, T
            0, 0, 0,  # pending, status, moving
            pos & 0xFF, (pos >> 8) & 0xFF,  # eff67
            0, 0,  # current
        ]
        return data, 0, 0


class _FakeFollower:
    def __init__(self, bus: _FakeBus) -> None:
        self.bus = bus
        self.is_calibrated = True

    def get_observation(self) -> dict[str, float]:
        pos = self.bus.sync_read("Present_Position", normalize=True)
        return {f"{j}.pos": float(pos[j]) for j in ROBOT_JOINTS}

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        goals = {k.removesuffix(".pos"): float(v) for k, v in action.items()}
        self.bus.sync_write("Goal_Position", goals, normalize=True)
        return dict(action)


class _FakeCapture:
    def __init__(self, root: Path, gateway_meta: dict, notify: Any) -> None:
        self.path = root / "fake_bundle"
        self.notify = notify
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        self.notify("recording", "Fake 3 cameras active")
        self._stop.wait(timeout=10.0)
        self.notify("idle", "Fake recording saved", str(self.path))

    def sample(self, stamp: float, row: dict) -> None:
        self.samples.append({"stamp": stamp, "row": row})

    def stop(self, reason: str | None = None) -> None:
        self._stop.set()


def test_housing_guard_and_same_profile_comparison_are_distinct(tmp_path, monkeypatch):
    from hashlib import sha256
    from sim2claw import robot_bench, sync_route
    from sim2claw.digital_follower import preview_power_transition

    path = tmp_path / "profile.json"
    path.write_text(json.dumps(SAMPLE_CAL))
    profile = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(sync_route, "RECALIBRATED_FOLLOWER_PROFILE", profile)
    raw = [2079, 954, 3051, 980, 1193, 2056]
    passive = dict(raw=raw, retained_goal_raw=raw.copy(), torque=[0]*6, all_six_torque_off=True)
    preview = preview_power_transition(passive, profile, path)
    assert preview["alignment"]["issue"] is None
    assert preview["rest_geometry"] is not None and preview["rest_geometry_issue"] is None
    strict_route = sync_route.SyncRoute(profile, allow_folded_rest_departure=False)
    with pytest.raises(ValueError, match="clearance"):
        strict_route.check_power_transition(
            raw_to_units(SAMPLE_CAL, raw), raw_to_units(SAMPLE_CAL, raw), lambda: None,
        )
    model = preview["housing"]
    assert model["hardware_authority"] is False and model["physical_gap_mm"] is None
    assert model["collision_bodies"] == ["left_upper_arm", "left_wrist"]
    assert model["reference_contact_pair_verified"] is False
    assert model["collision_shape_gap_mm"] == pytest.approx(4.5025, abs=.002)
    assert model["guard_margin_mm"] == pytest.approx(-.9131, abs=.002)
    assert model["same_profile_change_mm"] == pytest.approx(.9083, abs=.002)
    summary = robot_bench._housing_summary(preview)
    assert "passed" in summary and "-0.91 mm" in summary and "unmeasured" in summary
    assert "bracket" in summary
    passive["raw"] = [1982, 926, 3060, 925, 3547, 2029]
    same_pose = preview_power_transition(passive, profile, path)
    assert same_pose["housing"]["same_profile_change_mm"] == pytest.approx(0, abs=.00001)
    passive["torque"][2] = 1
    refused = preview_power_transition(passive, profile, path)
    assert refused["housing"] is None and "unknown" in robot_bench._housing_summary(refused)


def test_housing_report_does_not_change_route_or_power_clearance():
    from sim2claw.sync_route import FOLDED_HOUSING_CONTACT_POSE, MEASURED_FOLLOWER_PROFILE, SyncRoute

    route = SyncRoute(MEASURED_FOLLOWER_PROFILE)
    initial = route.data.qpos.copy()
    bias = route.folded_gap_bias_m
    report = route.housing_clearance_report(FOLDED_HOUSING_CONTACT_POSE)
    assert report["guard_margin_mm"] == pytest.approx(-2.)
    assert report["same_profile_change_mm"] == pytest.approx(0.)
    assert route.folded_gap_bias_m == bias and route._rest_departure_min_gap_m is None
    np.testing.assert_array_equal(initial, route.data.qpos)
    with pytest.raises(ValueError):
        route.housing_clearance_report([float("nan")] * 6)


def test_fk_and_ik_delta_xyz_round_trip() -> None:
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=SAMPLE_CAL)
    hover = np.array([-21.76, -25.72, 34.07, 59.53, -14.95, 25.0])
    fk0 = kin.fk(hover)
    assert fk0["sync_route_ok"]
    assert 60.0 < fk0["jaw_above_board_mm"] < 90.0

    # Solve +15 mm X, -10 mm Y, -20 mm Z relative shift
    sol = kin.solve_delta_xyz(hover, [0.015, -0.010, -0.020])
    assert sol["ok"], f"IK failed: {sol}"
    assert sol["pos_err_mm"] < 1.0
    p0 = np.array(fk0["jaw_xyz_m"])
    p1 = np.array(sol["fk"]["jaw_xyz_m"])
    np.testing.assert_allclose(p1 - p0, [0.015, -0.010, -0.020], atol=1.5e-3)


def test_sysid_v2_feedforward_loads_and_bounds() -> None:
    if not DEFAULT_SYSID_V2_MODEL.exists():
        pytest.skip("world-forge SysID v2 model JSON not present on disk")
    ff = SysIDv2Feedforward.from_json(DEFAULT_SYSID_V2_MODEL)
    q = np.tile(np.array([-22.0, -25.0, 35.0, 60.0, -15.0, 25.0]), (20, 1))
    lo = np.array([-119.0, -106.0, -96.0, -104.0, -179.0, 0.0])
    hi = np.array([119.0, 106.0, 96.0, 104.0, 179.0, 100.0])
    cmd = ff.step(q, 5, 0.05, q[5], lower_limits=lo, upper_limits=hi)
    # Gravity sag compensation should push pitch & elbow negative (matching Dec 10 proof)
    assert cmd[1] < q[5, 1]
    assert cmd[2] < q[5, 2]
    assert np.all(cmd >= lo) and np.all(cmd <= hi)

    # In grip_contact_mode, gripper command must never lead past desired target
    cmd_grip = ff.step(q, 5, 0.05, q[5], lower_limits=lo, upper_limits=hi, grip_contact_mode=True)
    assert cmd_grip[5] == pytest.approx(q[5, 5])


def test_preview_plan_rejects_table_collision_and_accepts_hover() -> None:
    rest = np.array([-0.04, -98.07, 92.09, -95.74, -72.40, 1.90])
    unfold = np.array([0.0, -43.55, 37.55, 8.81, -13.88, 12.69])
    hover = np.array([-21.76, -25.72, 34.07, 59.53, -14.95, 25.22])
    ok_prev = preview_plan(
        rest,
        [Waypoint("unfold", unfold), Waypoint("hover", hover, hold_s=0.3), Waypoint("back", unfold), Waypoint("park", rest)],
        follower_profile=RECALIBRATED_FOLLOWER_PROFILE,
        calibration=SAMPLE_CAL,
    )
    assert ok_prev["ok"], ok_prev["violations"]
    assert ok_prev["min_table_clearance_mm"] >= 2.0

    # Deep downward smash into table must fail offline preview
    bad_prev = preview_plan(
        hover,
        [Waypoint("smash", [-21.76, 85.0, 60.0, 80.0, -15.0, 25.0])],
        follower_profile=RECALIBRATED_FOLLOWER_PROFILE,
        calibration=SAMPLE_CAL,
    )
    assert not bad_prev["ok"]
    assert bad_prev["violations"]


@pytest.mark.parametrize("fault", [None, "stale_goals_refused", "stale_goals_synced", "late_drift", "ended_in_contact"])
def test_execute_plan_with_cameras_and_grip_latch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault) -> None:
    import fcntl
    monkeypatch.setattr(fcntl, "ioctl", lambda *args, **kwargs: 0)
    start_raw = [2084, 992, 3030, 984, 1224, 2051]
    stale = fault in ("stale_goals_refused", "stale_goals_synced")
    bus = _FakeBus(start_raw, initial_goals_raw=[0] * 6 if stale else start_raw)
    # Simulate a chess pawn stopping jaws at raw 2350 (~22.2%)
    bus.grip_floor_raw = 2350

    now_s = [100.0]
    def _clock() -> float:
        return now_s[0]

    def _sleep(dt: float) -> None:
        now_s[0] += max(0.0, dt)

    # Charge the five milliseconds per simulated bus operation. Merely
    # observing the same clock twice must not age a motor sample.
    bus.transaction = lambda: _sleep(.005)

    def _gw_factory() -> SO101PhysicalGateway:
        return SO101PhysicalGateway(
            GatewayIdentity("digital", "/dev/fake", "digital", RECALIBRATED_FOLLOWER_PROFILE),
            device_factory=lambda _id: (DigitalLeader(), _FakeFollower(bus)),
            configure_devices=False,
            require_initial_follower_torque_off=True,
            exclusive_bus=True,
            verify_arm_goal_readback=True,
            clock=_clock,
            sleep=_sleep,
        )

    reads = 0

    def _passive(_port: str) -> dict[str, Any]:
        nonlocal reads
        reads += 1
        if reads == 2 and fault == "late_drift":
            bus.raw["elbow_flex"] += 66
        return {
            "proof_class": "physical_read_only",
            "raw": [bus.raw[j] for j in ROBOT_JOINTS],
            "retained_goal_raw": [bus.goals[j] for j in ROBOT_JOINTS],
            "torque": [bus.torque[j] for j in ROBOT_JOINTS],
            "all_six_torque_off": all(bus.torque[j] == 0 for j in ROBOT_JOINTS),
        }

    @contextmanager
    def _noop_ctx(_root: Path):
        yield

    unfold = [0.0, -43.55, 37.55, 8.81, -13.88, 45.0]
    waypoints = [
        Waypoint("unfold", unfold, duration_s=2.2, max_speed_deg_s=50.0, max_gripper_speed_pct_s=40.0),
        Waypoint("close_on_pawn", {"gripper": 5.0}, duration_s=1.0, hold_s=0.5, max_gripper_speed_pct_s=50.0, grip_contact_latch=True),
    ]
    if fault in (None, "stale_goals_synced"):
        waypoints.append(Waypoint("open", {"gripper": 45.0}, duration_s=1.5,
                                  hold_s=0.5, max_gripper_speed_pct_s=50.0))
    receipt = execute_plan(
        waypoints,
        out_dir=tmp_path / "run",
        use_sysid_v2=DEFAULT_SYSID_V2_MODEL.exists(),
        record_cameras=True,
        sync_stale_goals=(fault != "stale_goals_refused"),
        gateway_factory=_gw_factory,
        endpoint_fn=lambda: ("/dev/fake", RECALIBRATED_FOLLOWER_PROFILE),
        passive_fn=_passive,
        capture_factory=_FakeCapture,
        exclusive_ctx=_noop_ctx,
        calibration=SAMPLE_CAL,
    )
    assert receipt["after_passive"]["all_six_torque_off"] is True
    if fault == "stale_goals_refused":
        assert not receipt["passed"] and receipt["errors"]
        assert receipt["registration"] is None
        assert list(bus.goals.values()) == [0] * 6
        return
    if fault == "stale_goals_synced":
        assert receipt["passed"], receipt["errors"]
        assert receipt["registration"]["retained_goal_reused"] is False
        assert receipt["registration"]["goal_synchronized_to_measured"] is True
        return
    if fault == "late_drift":
        assert not receipt["passed"] and receipt["release_issue"] in receipt["errors"]
        assert receipt["release"]["all_off_sampled"] is True
        return
    if fault == "ended_in_contact":
        assert not receipt["passed"] and receipt["release"]["all_off_sampled"]
        assert "gripper differs" in receipt["release_issue"]
    else:
        assert receipt["passed"], receipt["errors"]
    assert len(receipt["grip_events"]) >= 1
    # Latched squeeze stays safely near the pawn width without tripping stall
    assert 15.0 <= receipt["grip_events"][0]["latched_target_pct"] <= 25.0
    assert (tmp_path / "run" / "telemetry.jsonl").exists()
    assert (tmp_path / "run" / "receipt.json").exists()
    assert receipt["joint_units"]["gripper"] == "percent"
    assert receipt["release_offsets"]["independent_minus_pre_disable_counts"] == [0] * 6
    rows = [json.loads(line) for line in (tmp_path / "run" / "telemetry.jsonl").read_text().splitlines()]
    for row in rows:
        timing = row["observability_timestamps"]
        assert (timing["follower_command_call_started_monotonic_seconds"]
                <= timing["follower_position_read_completed_monotonic_seconds"]
                <= row["host_monotonic_s"])
        assert timing["actuator_application_or_ack_timestamp_available"] is False
        assert type(row["current_telemetry_refreshed_this_sample"]) is bool
        assert type(row["current_telemetry_stale"]) is bool


def test_sample_evidence_never_invents_fresh_current():
    from sim2claw.robot_bench import _sample_evidence

    assert all(value is None for value in _sample_evidence({}).values())
    row = _sample_evidence({"current_telemetry_stale": True,
                            "current_telemetry_refreshed_this_sample": False,
                            "current_telemetry_sample_age_seconds": .12})
    assert row["current_telemetry_stale"] is True
    assert row["current_telemetry_refreshed_this_sample"] is False
    assert row["current_telemetry_sample_age_seconds"] == .12
