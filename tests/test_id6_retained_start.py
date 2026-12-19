from collections import deque
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from scservo_sdk import PacketHandler

from sim2claw import id6_retained_start as trial
from sim2claw.physical_gateway import GatewayIdentity, ROBOT_JOINTS, SO101PhysicalGateway


def rig(monkeypatch, tmp_path, fault=None):
    authority = {"review_sha256": "fixture"}
    (tmp_path / "one-shot").mkdir()
    trial.claim(tmp_path / "one-shot" / "session-claim.json", authority)
    monkeypatch.setattr(trial, "DIRECTORY", tmp_path)
    monkeypatch.setattr(trial, "read_authority", lambda: authority)
    leader, follower = Mock(), Mock()
    bus = follower.bus
    follower.calibration = {
        joint: SimpleNamespace(id=i, drive_mode=0, range_min=2023 if i == 6 else 0,
                               range_max=3497 if i == 6 else 4095)
        for i, joint in enumerate(ROBOT_JOINTS, 1)
    }
    bus.motors = follower.calibration
    active = False
    now = 1.0
    sent = []
    events = []

    def clock():
        return now

    def sleep(delay):
        nonlocal now
        now += delay

    def activate(port, packet):
        nonlocal active
        active = True
        sent.append(tuple(packet))
        events.append("enable")
        if fault == "timeout":
            raise TimeoutError("fixture interrupted transport")
        if fault == "ack":
            return [0xff, 0xff, 5, 2, 0, 0xf8], 0, 0
        return [0xff, 0xff, 6, 2, 0, 0xf7], 0, 0

    def write(name, joint, value, **kwargs):
        nonlocal active
        assert (name, joint, value, kwargs) == ("Torque_Enable", "gripper", 0,
                                                {"normalize": False, "num_retry": 0})
        events.append("release")
        if fault == "release" and events.count("release") == 1:
            bus.port_handler.is_using = True
            raise OSError("fixture uncertain first release")
        assert not bus.port_handler.is_using
        active = False

    def bank(name, **_):
        if active:
            events.append(name)
        if name == "Torque_Enable":
            if active and fault == "peer_torque":
                values = (1, *trial.ACTIVE[1:])
            elif active and fault != "no_activation":
                values = trial.ACTIVE
            else:
                values = trial.OFF
        elif name == "Goal_Position":
            values = (*trial.GOALS[:-1], 2050) if fault == "goal" else trial.GOALS
        elif name == "Torque_Limit":
            values = trial.CAPS if fault == "cap" else trial.LIMITED
        else:
            values = trial.OFF
        return dict(zip(ROBOT_JOINTS, values, strict=True))

    def diagnostic(joint):
        idx = ROBOT_JOINTS.index(joint)
        position = trial.ANCHOR[idx]
        if active and idx == 5:
            position = 2054 if fault == "overshoot" else 2047
        if active and idx == 2 and fault == "peer_motion":
            position += 1
        effective = trial.GOALS[idx] if active and idx == 5 else trial.ANCHOR[idx]
        data = [0]*15
        data[11:13] = effective.to_bytes(2, "little")
        if active and fault == "pending":
            data[8] = 1
        return dict(position_raw=position, data=data, load_raw=30 if active and idx == 5 else 0,
                    status=0, current_raw=2 if active and idx == 5 else 0, voltage_volts=12.2,
                    temperature_c=31, velocity_raw=0, moving=0)

    bus.sync_read.side_effect = bank
    leader.bus.sync_read.return_value = dict.fromkeys(ROBOT_JOINTS, 0)
    bus.write.side_effect = write
    bus.packet_handler.txRxPacket.side_effect = activate
    bus.port_handler.is_using = False
    bus.port_handler.getBytesAvailable.return_value = 1 if fault == "queued_input" else 0
    gateway = SO101PhysicalGateway(GatewayIdentity("L", "F", "L"*64, trial.PROFILE),
                                   device_factory=lambda _: (leader, follower), sleep=sleep, clock=clock,
                                   exclusive_bus=True, configure_devices=False, require_initial_follower_torque_off=True)
    gateway.connected = gateway.bus_pair_owned = True
    gateway.read_motor_diagnostic_block = diagnostic
    gateway.close = Mock()

    def cameras():
        lag = .3 if fault == "stale_camera" or (active and fault == "lost_camera") else .001
        return dict.fromkeys(trial.CAMERA_IDS, clock() - lag)

    return gateway, authority, cameras, sent, events


def test_single_enable_bracketed_by_readbacks(monkeypatch, tmp_path):
    g, authority, cameras, sent, events = rig(monkeypatch, tmp_path)
    report = g.probe_reviewed_id6_retained_start(authority=authority, clearance_guard=cameras)
    assert report["errors"] == []
    assert report["enable_attempts"] == 1 and report["position_write_attempts"] == 0
    assert report["samples"][0]["effective_goal_raw"][-1] == 2051
    assert report["immediate_all_off_host_s"] - report["enable_host_s"] >= trial.OBSERVE_SECONDS
    assert report["immediate_all_off_host_s"] - report["enable_host_s"] < trial.ACTIVE_SECONDS
    assert events[:2] == ["enable", "Torque_Enable"] and events[-1] == "release"
    assert sent == [(0xff, 0xff, 6, 4, 3, 40, 1, 0)]
    g.follower.bus.sync_write.assert_not_called()
    g.close.assert_called_once()
    g.goal_write_may_have_armed = False
    repeated = g.probe_reviewed_id6_retained_start(authority=authority, clearance_guard=cameras)
    assert repeated["errors"] and len(sent) == 1


@pytest.mark.parametrize("fault", ["stale_camera", "cap", "goal", "queued_input"])
def test_invalid_preconditions_never_enable(monkeypatch, tmp_path, fault):
    g, authority, cameras, sent, events = rig(monkeypatch, tmp_path, fault)
    report = g.probe_reviewed_id6_retained_start(authority=authority, clearance_guard=cameras)
    assert report["errors"] and not sent and not events
    assert report["enable_attempts"] == 0
    g.close.assert_called_once()


@pytest.mark.parametrize("fault", ["ack", "timeout", "peer_torque", "peer_motion", "overshoot",
                                   "pending", "lost_camera", "no_activation", "release"])
def test_faults_release_without_reenabling(monkeypatch, tmp_path, fault):
    g, authority, cameras, sent, events = rig(monkeypatch, tmp_path, fault)
    report = g.probe_reviewed_id6_retained_start(authority=authority, clearance_guard=cameras)
    assert report["errors"] and len(sent) == 1 and report["enable_attempts"] == 1
    assert events.count("release") == (2 if fault == "release" else 1)
    g.close.assert_called_once()


def test_installed_sdk_emits_the_exact_unicast_packet():
    received = deque([0xff, 0xff, 6, 2, 0, 0xf7])
    port = Mock(is_using=False)
    port.getBytesAvailable.return_value = 0
    port.writePort.side_effect = len
    port.readPort.side_effect = lambda n: [received.popleft() for _ in range(min(n, len(received)))]
    bus = SimpleNamespace(port_handler=port, packet_handler=PacketHandler(0))
    report = {}
    trial._send_enable(bus, report, lambda: 5.0)
    port.writePort.assert_called_once_with([0xff, 0xff, 6, 4, 3, 40, 1, 0xc9])
    port.ser.reset_input_buffer.assert_called_once()
    assert report["enable_ack_shape_valid"]


@pytest.fixture
def runner():
    spec = spec_from_file_location("id6_test_runner", trial.DIRECTORY / "run_id6.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_independent_capture_admission_decodes_complete_saved_reply(runner, monkeypatch):
    reference = json.loads(trial.REFERENCE.read_bytes())
    monkeypatch.setattr(runner, "inspect_isolated_servo_read_only", lambda *args, **kwargs: reference)
    g = SimpleNamespace(identity=GatewayIdentity("L", reference["port"], "L"*64, trial.PROFILE))
    witness = runner.read_stopped(g, initial=True)
    assert witness["raw"] == witness["effective_targets"] == trial.ANCHOR
    assert witness["goals"] == trial.GOALS and witness["caps"] == trial.CAPS
    reference["probes"][0]["registers"]["torque_enable"]["data"] = [1]
    with pytest.raises(RuntimeError, match="stopped healthy"):
        runner.read_stopped(g, initial=True)


@pytest.mark.parametrize("failure", [None, "release_drift", "no_off_read"])
def test_cap_restore_requires_independent_off_even_on_failed_position_outcome(runner, monkeypatch, tmp_path, failure):
    monkeypatch.setattr(trial, "DIRECTORY", tmp_path)
    monkeypatch.setattr(trial, "read_authority", lambda: {"review_sha256": "fixture"})
    monkeypatch.setattr(runner, "exclusive_session", lambda *_: nullcontext())
    gateway = Mock()
    monkeypatch.setattr(runner, "make_gateway", lambda: gateway)
    init = {"raw": trial.ANCHOR, "caps": trial.CAPS, "effective_targets": trial.ANCHOR}
    terminal_raw = (2044, *trial.ANCHOR[1:]) if failure == "release_drift" else (*trial.ANCHOR[:5], 2048)
    terminal = {"raw": terminal_raw, "caps": trial.LIMITED,
                "effective_targets": terminal_raw}
    stops = iter([init, terminal, {**terminal, "caps": trial.CAPS}])

    def stopped(*_, initial=False):
        if not initial and failure == "no_off_read":
            raise RuntimeError("fixture has no independent all-off read")
        return next(stops)

    monkeypatch.setattr(runner, "read_stopped", stopped)
    monkeypatch.setattr(runner, "inventory", lambda: [])
    assigned = [{"id": name} for name in trial.CAMERA_IDS]
    monkeypatch.setattr(runner, "assigned_cameras", lambda *_: (assigned, []))
    monkeypatch.setattr(runner, "camera_stamps", lambda *_: dict.fromkeys(trial.CAMERA_IDS, 5.0))
    camera = Mock()
    camera.finish.return_value = {"first_host_s": 4.8, "last_host_s": 5.7}
    monkeypatch.setattr(runner, "Camera", lambda *_: camera)
    monkeypatch.setattr(trial, "_bank", lambda _, name: {"Torque_Enable": trial.OFF,
                        "Present_Position": terminal_raw, "Goal_Position": trial.GOALS,
                        "Torque_Limit": trial.LIMITED}[name])
    gateway.set_stopped_torque_limit.side_effect = [
        {"previous": 500, "readback": 50, "setting_writes": 1},
        {"previous": 50, "readback": 500, "setting_writes": 1},
    ]
    gateway.probe_reviewed_id6_retained_start.return_value = {
        "enable_attempts": 1, "enable_host_s": 5.0, "immediate_all_off_host_s": 5.3,
        "samples": [True], "position_write_attempts": 0, "gripper_motion": {"peak_outward_delta_counts": 3},
        "errors": [],
    }
    assert runner.run_live() is (failure is None)
    assert gateway.set_stopped_torque_limit.call_count == (1 if failure == "no_off_read" else 2)
    receipt = json.loads((tmp_path / "one-shot" / "receipt.json").read_bytes())
    assert receipt["outcome"] == ("outward_motion_observed" if failure is None
                                  else "unverified_activation_or_cleanup")
    with pytest.raises(RuntimeError, match="already consumed"):
        runner.run_live()
