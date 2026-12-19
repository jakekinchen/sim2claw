import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sim2claw.physical_gateway import (
    GatewayIdentity,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
    PhysicalGatewayError,
)
from sim2claw.sync_capture import Capture, assigned_cameras
from sim2claw.sync_route import SyncRoute
from sim2claw.sync_session import Session, exclusive_session
from test_physical_gateway import FakeLeader, FakeFollower


def wait_until(check):
    deadline = time.monotonic() + 4
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_same_pose_identifies_absolute_twin_limit():
    pose = np.array([0., 0., 0., -105., 0., 50.])
    with pytest.raises(ValueError, match=r"current follower pose: wrist_flex -105.00°"):
        SyncRoute().check(pose, pose.copy(), lambda: None)


def test_extended_alignment_and_path_refusals():
    route = SyncRoute()
    start = np.array([0, 0, 0, 0, 0, 50.0])
    target = start.copy()
    target[0] = 35
    follower, leader = FakeFollower(start), FakeLeader(target)
    g = SO101PhysicalGateway(
        GatewayIdentity("l", "f", "a", "b"),
        device_factory=lambda _: (leader, follower),
        sleep=lambda _: None,
    )
    try:
        r = g.synchronize_and_arm(route=route, countdown_seconds=0)
        assert r["route"]["samples"] == 141
        assert (
            r["maximum_sync_residual_degrees"] < 0.01
            and r["paired_pose_registration_ready"]
        )
        assert np.max(np.abs(np.diff(follower.command_history, axis=0))) <= 0.251
    finally:
        g.close()
    assert not follower.bus.torque
    # The endpoint exceeds the twin's limits even when both physical calibration bounds admit it.
    with pytest.raises(ValueError, match="joint limits"):
        route.check(start, np.array([112, 0, 0, 0, 0, 50]), lambda: None)
    with pytest.raises(ValueError, match=r"Sync path approaches .+ and left_.+ within 2 mm"):
        route.check(
            start, np.array([9.19, 47.22, 40.23, -5.91, 22.46, 50.0]), lambda: None
        )


def test_failed_path_runs_before_torque_and_leader_change_stops_motion():
    start = np.array([0, 0, 0, 0, 0, 50.0])
    target = start.copy()
    target[0] = 30
    follower, leader = FakeFollower(start), FakeLeader(target)
    g = SO101PhysicalGateway(
        GatewayIdentity("l", "f", "a", "b"),
        device_factory=lambda _: (leader, follower),
        sleep=lambda _: None,
    )

    def blocked(*_):
        raise ValueError("occupied")

    with pytest.raises(ValueError, match="occupied"):
        g.synchronize_and_arm(route=SimpleNamespace(check=blocked))
    assert not follower.bus.torque and not follower.command_history
    g.close()
    route = SimpleNamespace(check=lambda *_: {})

    def moved(_):
        leader.values[1] += 4

    g.sleep = moved
    with pytest.raises(PhysicalGatewayError, match="Leader moved"):
        g.synchronize_and_arm(route=route)
    g.close()
    assert not follower.bus.torque


def test_exclusive_lease_and_lost_parent(tmp_path):
    with exclusive_session(tmp_path):
        with pytest.raises(RuntimeError, match="Another Sync"):
            with exclusive_session(tmp_path):
                pass
    now = [0.0]
    states = []
    closed = []
    gateway = SimpleNamespace(
        read_paired_rest=lambda **_: {"follower": {"outside_own_goal_range": []}},
        synchronize_and_arm=lambda **_: {},
        sample=lambda _: {},
        close=lambda: closed.append(True),
    )
    session = Session(
        states.append,
        root=tmp_path,
        gateway_factory=lambda: gateway,
        route_factory=lambda: None,
        clock=lambda: now[0],
    )
    session.command("start")
    wait_until(lambda: session.state["phase"] == "synced")
    now[0] = 4.0
    wait_until(lambda: session.state["phase"] == "fault")
    session.close()
    assert closed and "heartbeat" in states[-1]["message"]


CAMS = {
    "schema": "so101.sync_camera_assignments.v1",
    "cameras": [
        {"id": "left", "unique_id": "ONE", "name": "Identical display name"},
        {"id": "right", "unique_id": "TWO", "name": "Identical display name"},
    ],
}
DEVICES = [
    {"_name": c["name"], "spcamera_unique-id": c["unique_id"]}
    for c in reversed(CAMS["cameras"])
]


def test_designated_unique_ids():
    selected, absent = assigned_cameras(
        CAMS, DEVICES[1:] + [{"_name": "unassigned", "spcamera_unique-id": "X"}]
    )
    assert [c["id"] for c in selected] == ["left"] and absent[0]["id"] == "right"
    with pytest.raises(ValueError, match="No designated"):
        assigned_cameras(CAMS, [])
    with pytest.raises(ValueError, match="identity changed"):
        assigned_cameras(CAMS, [{"_name": "substituted", "spcamera_unique-id": "ONE"}])


def test_bound_camera_capture_preserves_partial_streams(tmp_path, monkeypatch):
    from sim2claw import sync_capture

    config = tmp_path / sync_capture.CAMERA_CONFIG
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(CAMS))
    calls = []

    class FixtureCamera:
        def __init__(self, helper, assignment, directory):
            self.name = assignment["id"]
            self.last_growth = time.monotonic()
            calls.append(("start", self.name))

        def check(self):
            return True

        def stop(self):
            calls.append(("stop", self.name))

        def finish(self):
            calls.append(("finish", self.name))
            if self.name == "right":
                raise RuntimeError("incomplete index")
            return {"frames": 5, "index": "left/frames.jsonl"}

    monkeypatch.setattr(sync_capture, "Camera", FixtureCamera)
    monkeypatch.setattr(sync_capture, "inventory", lambda: DEVICES)
    receipt = {}
    with pytest.raises(RuntimeError, match="activation fault"):
        with sync_capture.record_bound_cameras(tmp_path, tmp_path, receipt) as check:
            check()
            raise RuntimeError("activation fault")
    assert receipt["cameras"] == {"left": {"frames": 5, "index": "left/frames.jsonl"}}
    assert receipt["camera_errors"] == ["right: incomplete index"]
    assert calls == [
        ("start", "left"), ("start", "right"), ("stop", "left"), ("stop", "right"),
        ("finish", "left"), ("finish", "right"),
    ]


def test_record_finish_preserves_sync_and_fault_retains_partial(tmp_path):
    events = []
    samples = []
    fail_camera = []

    class CameraFixture:
        def __init__(self, helper, assignment, dir):
            self.start = time.monotonic()
            self.id = assignment["id"]

        def check(self):
            if self.id in fail_camera:
                raise RuntimeError("camera disconnected")
            return True

        def stop(self):
            pass

        def finish(self):
            return {
                "first_host_s": self.start,
                "last_host_s": time.monotonic(),
                "frames": 3,
            }

    config = tmp_path / "cameras.json"
    config.write_text(json.dumps(CAMS))

    def capture(root, registration, notify):
        return Capture(
            root,
            registration,
            notify,
            config=config,
            camera_factory=CameraFixture,
            enumerate_devices=lambda: DEVICES,
        )

    def sample(tick):
        samples.append(tick)
        return {
            "leader_target_degrees": [1] * 6,
            "follower_command_degrees": [2] * 6,
            "follower_actual_position_degrees": [3] * 6,
        }

    gateway = SimpleNamespace(
        read_paired_rest=lambda **_: {"follower": {"outside_own_goal_range": []}},
        synchronize_and_arm=lambda **_: {"test_fixture": True},
        sample=sample,
        close=lambda: None,
    )
    session = Session(
        events.append,
        root=tmp_path,
        gateway_factory=lambda: gateway,
        route_factory=lambda: None,
        capture_factory=capture,
    )
    try:
        session.command("start")
        wait_until(lambda: session.state["phase"] == "synced")
        for failure in (False, True):
            session.command("record")
            wait_until(lambda: session.state["recording"] == "recording")
            count = len(samples)
            wait_until(lambda: len(samples) > count + 2)
            if failure:
                fail_camera.append("right")
            else:
                session.command("finish")
            wait_until(lambda: session.state["recording"] == "idle")
            assert session.state["phase"] == "synced"
            bundle = Path(session.state["bundle"])
            manifest = json.loads((bundle / "manifest.json").read_text())
            assert manifest["status"] == ("partial" if failure else "complete")
            assert set(manifest["streams"]) == {"left", "right"}
            assert (
                manifest["common_host_interval_s"][1]
                > manifest["common_host_interval_s"][0]
            )
            assert manifest["telemetry_samples"] == len(
                (bundle / "teleop.jsonl").read_text().splitlines()
            )
    finally:
        session.close()


def test_bus_ownership_refusal_preserves_foreign_torque(monkeypatch):
    import fcntl

    monkeypatch.setattr(fcntl, "ioctl", lambda *_: None)
    zero = np.zeros(6)
    leader, follower = FakeLeader(zero), FakeFollower(zero)
    for dev in [leader, follower]:
        dev.bus.port_handler = SimpleNamespace(ser=SimpleNamespace(fileno=lambda: 3))
    follower.bus.torque = True
    gateway = SO101PhysicalGateway(
        GatewayIdentity("l", "f", "a", "b"),
        device_factory=lambda _: (leader, follower),
        exclusive_bus=True,
    )
    with pytest.raises(PhysicalGatewayError, match="already powered under torque"):
        gateway.synchronize_to_leader()
    assert (
        not follower.command_history
        and follower.bus.disable_calls == leader.bus.disable_calls == 0
    )
    assert not follower.bus.is_connected and not leader.bus.is_connected


def test_calibrated_limit_error_names_offending_joint():
    leader = FakeLeader(np.array([0, -117.3, 0, 0, 0, 50]))
    follower = FakeFollower(np.array([0, -98.2, 0, 0, 0, 50]))
    gateway = SO101PhysicalGateway(
        GatewayIdentity("l", "f", "a", "b"), device_factory=lambda _: (leader, follower)
    )
    gateway.lower_limits[1] = -105.8
    try:
        with pytest.raises(PhysicalGatewayError, match="shoulder_lift.*-117.3.*-105.8"):
            gateway.synchronize_and_arm(route=SyncRoute(), countdown_seconds=0)
        assert not follower.command_history and not follower.bus.torque
    finally:
        gateway.close()


def test_measured_rest_and_below_table_endpoint():
    import mujoco
    from sim2claw.sync_route import MEASURED_FOLLOWER_PROFILE, physical_values_to_sim

    route = SyncRoute(MEASURED_FOLLOWER_PROFILE)
    rest = np.array([-8.835, -105.62637, 95.604, -102.11, 131.912, 0.407])
    target = np.array([-6.418, -105.143, 96.176, -101.670, 132.615, 0.])
    with pytest.raises(ValueError, match="wrist-to-upper-arm clearance"):
        route.check(rest, target, lambda: None)
    with pytest.raises(ValueError, match="joint limits"):
        SyncRoute().check(rest, target, lambda: None)
    below = [121.63, 105.45, -68.44, -4.62, 100.7, 0.34]
    route.data.qpos[route.addresses] = physical_values_to_sim(below, route.limits[-1])
    mujoco.mj_forward(route.model, route.data)
    with pytest.raises(ValueError, match="tabletop"):
        route.check_table_height()


def test_folded_wrist_observation_cannot_be_a_goal():
    from sim2claw.sync_route import MEASURED_FOLLOWER_PROFILE
    route = SyncRoute(MEASURED_FOLLOWER_PROFILE)
    target = np.array([-8.8, -104.4, 91.0, -101.93, 131.82, .41])
    actual = target.copy()
    actual[3] = -102.54945054945055 - 4 * 360 / 4095
    route.check_observation(actual)
    route.check(actual, target, lambda: None)
    with pytest.raises(ValueError, match="joint limits"):
        route.check(target, actual, lambda: None)
    actual[3] -= 360 / 4095
    with pytest.raises(ValueError, match="joint limits"):
        route.check_observation(actual)


def test_housing_contact_blocks_first_goal_and_enable():
    from sim2claw.sync_route import FOLDED_HOUSING_CONTACT_POSE, MEASURED_FOLLOWER_PROFILE

    follower = FakeFollower(np.array(FOLDED_HOUSING_CONTACT_POSE))
    leader = FakeLeader(np.array([-6.33, -105.143, 96.176, -101.670, 132.615, 0.]))
    gateway = SO101PhysicalGateway(
        GatewayIdentity("l", "f", "a", MEASURED_FOLLOWER_PROFILE),
        device_factory=lambda _: (leader, follower),
        sleep=lambda _: None,
    )
    route = SyncRoute(MEASURED_FOLLOWER_PROFILE)
    try:
        with pytest.raises(ValueError, match="Insufficient wrist-to-upper-arm clearance"):
            gateway.synchronize_and_arm(route=route, countdown_seconds=0)
        assert not follower.command_history and not follower.bus.enable_num_retries
    finally:
        gateway.close()


def test_housing_clearance_between_contact_generation_and_guard_distances():
    from sim2claw.sync_route import MEASURED_FOLLOWER_PROFILE

    route = SyncRoute(MEASURED_FOLLOWER_PROFILE)
    # The elbow is open enough here for MuJoCo to omit the housing contacts,
    # but the confirmed contact bias still leaves less than 2 mm of clearance.
    near = np.array([-9., -105., 94.5, -102.45, 131.8, .4])
    clear = near.copy()
    clear[2] -= 4.
    route.check(clear, clear, lambda: None)
    with pytest.raises(ValueError, match="wrist-to-upper-arm clearance"):
        route.check(clear, near, lambda: None)
    with pytest.raises(ValueError, match="wrist-to-upper-arm clearance"):
        route.check_observation(near)


def test_open_elbow_housings_with_disjoint_enclosures():
    from sim2claw.sync_route import MEASURED_FOLLOWER_PROFILE

    route = SyncRoute(MEASURED_FOLLOWER_PROFILE)
    # An interpolated clear pose from the bench preflight. A distant box pair
    # returned zero at this pose despite a 47 mm gap between its enclosures.
    pose = np.array([-8.747252747252746, -105.16043956043956, 86.04249084249085,
                     -101.47106227106227, 135.0241758241758, .05427408412483037])
    route.check_observation(pose)
    assert route._housing_gap_m(route.data) > .020


@pytest.mark.parametrize("matched", [True, False])
def test_sync_handles_outside_goal_range_before_any_power(tmp_path, matched):
    from sim2claw.sync_route import FOLDED_HOUSING_CONTACT_POSE, MEASURED_FOLLOWER_PROFILE

    follower = {"outside_own_goal_range": ["wrist_flex"], "pose": list(FOLDED_HOUSING_CONTACT_POSE),
                "outside_goal_registers": {"wrist_flex": {"present_raw": 925, "minimum_raw": 933, "maximum_raw": 3266}}}
    pair = {"follower": follower, "paired_rest_accepted": matched,
            "rest_registration_mismatches": {} if matched else {"shoulder_pan": {"difference": 23.08, "limit": 12}},
            "calibration_offset_leader_minus_follower": [0 if matched else -23.08, 0, 0, 1.58, 0, 0]}
    events = []
    gateway = SimpleNamespace(
        identity=SimpleNamespace(follower_calibration_sha256=MEASURED_FOLLOWER_PROFILE),
        read_paired_rest=lambda **_: pair,
        synchronize_and_arm=lambda **_: pytest.fail("Passive observation reached a powered path"),
        close=lambda: None,
    )
    session = Session(events.append, root=tmp_path, gateway_factory=lambda: gateway)
    session.command("start")
    session.worker.join(2)
    assert events[-1]["paired_rest_accepted"] == matched
    assert events[-1]["phase"] == ("idle" if matched else "fault")
    assert session.registration is (pair if matched else None)
    message = events[-1]["message"]
    assert "925 counts (powered range 933–3266)" in message and "Wrist readings differ by 1.6°." in message
    assert "measured torque-off rest, 0.70° below the first powered target" in message
    assert "photographed wrist-to-upper-arm contact pose" in message and "Follower torque is off." in message
    assert ("Shoulder pan differs by 23.1°" in message) == (not matched)
    assert not any(event["phase"] == "synced" for event in events)

    from sim2claw.sync_session import describe_passive_rest
    other_profile = describe_passive_rest(pair, "different-profile")
    assert "photographed" not in other_profile and "measured torque-off rest" not in other_profile
    follower["pose"][2] -= 81 * 360 / 4095
    open_rest = describe_passive_rest(pair, MEASURED_FOLLOWER_PROFILE)
    assert "photographed" not in open_rest and "measured torque-off rest" in open_rest
    follower["outside_goal_registers"]["wrist_flex"]["present_raw"] += 1
    assert "measured torque-off rest" not in describe_passive_rest(pair, MEASURED_FOLLOWER_PROFILE)


def test_read_paired_rest_uses_each_calibration_and_checks_all_torque(tmp_path, monkeypatch):
    cal_file = tmp_path / "profile.json"
    cal_file.write_text("{}")
    fingerprint = hashlib.sha256(cal_file.read_bytes()).hexdigest()
    motors = {j: SimpleNamespace(id=i) for i, j in enumerate(ROBOT_JOINTS, 1)}
    devices = []
    for wrist_min in (950, 933):
        calibration = {
            j: SimpleNamespace(id=m.id, range_min=wrist_min if j == "wrist_flex" else 0,
                               range_max=3266, homing_offset=0)
            for j, m in motors.items()
        }
        def normalize(raw, c=calibration):
            return {m.id: (raw[m.id] - (c[j].range_max + c[j].range_min) / 2) * 360 / 4095
                    for j, m in motors.items()}
        devices.append(SimpleNamespace(calibration=calibration, calibration_fpath=cal_file,
                                       bus=SimpleNamespace(motors=motors, is_connected=False, _normalize=normalize)))
    gateway = SO101PhysicalGateway(GatewayIdentity("leader", "follower", fingerprint, fingerprint),
                                   device_factory=lambda _: tuple(devices))
    wrist_raw = {"leader": 928, "follower": 925}
    bad_torque = False
    def inspect(port, serial, *, candidate_ids, include_configuration):
        device = devices[0 if port == "leader" else 1]
        assert serial == port and include_configuration and candidate_ids == tuple(range(1, 7))
        probes = []
        for j, cal in device.calibration.items():
            config = bytearray(40)
            config[5] = cal.id
            config[9:11] = cal.range_min.to_bytes(2, "little")
            config[11:13] = cal.range_max.to_bytes(2, "little")
            telemetry = bytearray(15)
            telemetry[:2] = (wrist_raw[port] if j == "wrist_flex" else 1500).to_bytes(2, "little")
            regs = {"persistent_configuration": config, "present_telemetry": telemetry,
                    "torque_enable": [int(bad_torque and cal.id == 6)], "runtime_configuration": [0] * 10}
            probes.append({"id": cal.id, "model_number": 777, "communication_result": 0, "device_error": 0,
                           "registers": {k: {"data": list(v), "complete": True, "communication_result": 0,
                                             "device_error": 0} for k, v in regs.items()}})
        return {"probes": probes, "port_closed": True, "register_writes_sent": 0, "motion_commands_sent": 0}
    monkeypatch.setattr("sim2claw.physical_gateway.inspect_isolated_servo_read_only", inspect)
    serials = {"leader_serial": "leader", "follower_serial": "follower"}
    report = gateway.read_paired_rest(**serials)
    assert report["paired_rest_accepted"]
    assert report["follower"]["outside_own_goal_range"] == ["wrist_flex"]
    assert report["follower"]["outside_goal_registers"]["wrist_flex"] == {
        "present_raw": 925, "minimum_raw": 933, "maximum_raw": 3266}
    assert report["rest_registration_mismatches"] == {}
    assert report["leader_to_follower_zero_offset_degrees"][3] == pytest.approx(5.5 * 360 / 4095)
    wrist_raw["leader"] += 90
    disagreement = gateway.read_paired_rest(**serials)
    assert not disagreement["paired_rest_accepted"]
    assert set(disagreement["rest_registration_mismatches"]) == {"wrist_flex"}
    assert disagreement["rest_registration_mismatches"]["wrist_flex"]["limit"] == 3.
    bad_torque = True
    with pytest.raises(PhysicalGatewayError, match="torque-off"):
        gateway.read_paired_rest(**serials)
