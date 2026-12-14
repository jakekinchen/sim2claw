"""Exercise direct-control evidence with the offline bus and artificial clock."""

import json
import subprocess
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_digital_follower import CALIBRATION, PARK, ROUTE, all_off, build

from sim2claw import agent_control as control


@pytest.fixture
def rig(monkeypatch, tmp_path):
    gateway, bus, follower, _, clock = build(monkeypatch, goal=PARK)
    monkeypatch.setattr(control, "make_digital_gateway", lambda: gateway)
    monkeypatch.setattr(control, "SyncRoute", lambda profile: ROUTE)
    monkeypatch.setattr(control, "ROOT", tmp_path)
    return gateway, bus, follower, clock


def test_completed_samples_keep_gateway_clocks_and_independent_values(rig, monkeypatch):
    _, bus, follower, clock = rig
    send = follower.send_action
    observe = follower.get_observation

    def send_with_delay(action):
        clock.sleep(0.001)
        return send(action)

    def observe_with_delay():
        if follower.commands:
            clock.sleep(0.002)
        return observe()

    monkeypatch.setattr(follower, "send_action", send_with_delay)
    monkeypatch.setattr(follower, "get_observation", observe_with_delay)
    seen = []

    def callback(elapsed, measured):
        seen.append((elapsed, clock.now, list(measured.values())))
        if len(seen) == 1:
            return {"wrist_roll": measured["wrist_roll"] + 0.15}
        return {} if len(seen) == 2 else None

    trace = {}
    assert control.run_controller(callback, duration_s=0.5, trace=trace) == 2
    rows = trace["samples"]
    assert len(rows) == len(follower.commands) == 2
    assert rows[0]["desired"] == rows[1]["desired"]
    assert rows[0]["command"] != rows[0]["actual"]  # Integer encoder counts.
    for index, row in enumerate(rows):
        elapsed, dispatch, _ = seen[index]
        assert row["t"] == elapsed
        assert row["callback_monotonic_s"] == dispatch
        assert row["requested"] == pytest.approx(row["desired"])
        assert row["command"] == follower.commands[index]
        assert row["actual"] == seen[index + 1][2]
        stamps = row["observability_timestamps"]
        assert stamps[
            "follower_command_call_completed_monotonic_seconds"
        ] == pytest.approx(dispatch + 0.001, abs=1e-10)
        assert stamps[
            "follower_position_read_completed_monotonic_seconds"
        ] == pytest.approx(dispatch + 0.003, abs=1e-10)
        assert not stamps["actuator_application_or_ack_timestamp_available"]
    assert trace["last_callback"]["host_monotonic_s"] == seen[-1][1]
    last = trace["last_completed_sample"]
    assert rows[-1]["observability_timestamps"] == last["observability_timestamps"]
    last["observability_timestamps"].clear()
    last["follower_command_degrees"].clear()
    assert rows[-1]["observability_timestamps"] and rows[-1]["command"]
    assert trace["release"]["all_off_sampled"] and all_off(bus)
    json.dumps(trace, allow_nan=False)


def test_fault_keeps_only_completed_samples_without_inventing_timestamps(
    rig, monkeypatch
):
    gateway, bus, _, _ = rig
    sample = gateway.sample
    trace = {}

    def fail_second(elapsed):
        if trace["samples"]:
            raise RuntimeError("fixture sample fault")
        result = sample(elapsed)
        result.pop("observability_timestamps")
        return result

    monkeypatch.setattr(gateway, "sample", fail_second)
    with pytest.raises(RuntimeError, match="fixture sample fault"):
        control.run_controller(lambda *_: {}, duration_s=0.5, trace=trace)
    assert len(trace["samples"]) == 1
    assert trace["samples"][0]["observability_timestamps"] is None
    assert trace["release"]["all_off_sampled"] and all_off(bus)


def test_activation_readback_fault_closes_before_first_callback(rig, monkeypatch):
    gateway, bus, follower, _ = rig
    read = bus.sync_read
    faults = []

    def corrupt(register, **kwargs):
        if (
            register == "Torque_Enable"
            and any(bus.state[register].values())
            and not faults
        ):
            faults.append(kwargs["num_retry"])
            raise ConnectionError("Incorrect status packet!")
        return read(register, **kwargs)

    monkeypatch.setattr(bus, "sync_read", corrupt)
    trace = {}
    with pytest.raises(
        control.PhysicalGatewayError, match="activation_readback"
    ) as failed:
        control.run_controller(
            lambda *_: pytest.fail("startup failed"), duration_s=1, trace=trace
        )
    assert faults == [0]
    assert "Incorrect status packet" in str(failed.value)
    assert bus.log.count("write Torque_Enable=1") == 1
    assert "release" in bus.log and all_off(bus)
    assert not follower.commands and not trace and not gateway.connected


@pytest.mark.parametrize("field", ["raw", "retained_goal_raw"])
def test_expected_start_blocks_changed_state_before_enable(rig, field):
    gateway, bus, follower, _ = rig
    expected = {
        "raw": list(PARK),
        "retained_goal_raw": list(PARK),
        "torque": [0] * 6,
        "profile_sha256": gateway.identity.follower_calibration_sha256,
        "port": gateway.identity.follower_port,
    }
    expected[field][4] += 1
    with pytest.raises(control.PhysicalGatewayError, match="reviewed start"):
        control.run_controller(lambda *_: None, duration_s=1, expected_start=expected)
    assert "write Torque_Enable=1" not in bus.log
    assert all_off(bus) and not follower.commands


def test_release_drift_cannot_pass_with_torque_off(rig):
    gateway, bus, _, _ = rig
    bus.release_travel[2] = 66
    trace = {}
    with pytest.raises(control.PhysicalGatewayError, match="elbow_flex moved 66"):
        control.run_controller(lambda *_: None, duration_s=1, trace=trace)
    assert (
        trace["release"]["all_off_sampled"] and all_off(bus) and not gateway.connected
    )


def test_delayed_release_drift_even_if_final_position_restored(rig):
    trace = {}
    control.run_controller(lambda *_: None, duration_s=1, trace=trace)
    release = trace["release"]
    release["after"][25]["raw"][2] += 6
    control.verify_release(release)
    release["after"][25]["raw"][2] += 1
    with pytest.raises(control.PhysicalGatewayError, match="moved 7"):
        control.verify_release(release)
    release["after"].pop()
    with pytest.raises(control.PhysicalGatewayError, match="could not be verified"):
        control.verify_release(release)


@pytest.mark.parametrize("fault", [None, "changed_start", "bad_digest", "startup", "camera"])
def test_bound_session_keeps_success_and_failure_receipts(rig, monkeypatch, fault):
    gateway, bus, follower, clock = rig
    root = control.ROOT
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "--allow-empty", "-qm", "Fixture"], cwd=root, check=True,
    )
    camera_config = root / control.sync_capture.CAMERA_CONFIG
    camera_config.parent.mkdir(parents=True)
    camera_config.write_text("{}")
    calibration = root / "calibration.json"
    calibration.write_text(json.dumps(CALIBRATION))
    digest = control.sha256_file(calibration)
    monkeypatch.setattr(control, "_calibration_paths", lambda: {"follower": calibration})
    monkeypatch.setattr(
        gateway, "identity", replace(gateway.identity, follower_calibration_sha256=digest),
    )
    limits = np.deg2rad([[-180, 180]] * 5 + [[0, 100]])
    route = SimpleNamespace(check_power_transition=ROUTE.check_power_transition, check=ROUTE.check, check_observation=ROUTE.check_observation, limits=limits)
    monkeypatch.setattr(control, "SyncRoute", lambda _: route)

    expected = {
        "proof_class": "physical_read_only",
        "all_six_torque_off": True,
        "raw": list(PARK),
        "retained_goal_raw": list(PARK),
        "torque": [0] * 6,
        "profile_sha256": digest,
        "port": gateway.identity.follower_port,
        "joints": list(control.ROBOT_JOINTS),
    }
    passive_calls = []

    def passive():
        passive_calls.append(True)
        if fault == "changed_start":
            return {**expected, "raw": [*PARK[:-1], PARK[-1] + 1]}
        return expected

    monkeypatch.setattr(control, "read_joints", passive)
    monkeypatch.setattr(control, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=clock.sleep))
    original_observe = follower.get_observation

    def observe_with_delay():
        clock.sleep(0.002)
        return original_observe()

    monkeypatch.setattr(follower, "get_observation", observe_with_delay)
    anchor = control.normalize_raw(CALIBRATION, PARK).tolist()
    target = anchor.copy()
    target[4] += 0.15
    plan = root / "plan.json"
    plan.write_text(json.dumps({
        "proof_class": "simulation", "motion_authority": False, "hz": control.CONTROL_HZ,
        "start": expected, "measured": anchor, "targets": [anchor, target, anchor],
        "limits": [0.65, 0.65, 0.65, 0.65, 2.0, 0.6],
        "sha256": {"calibration.json": digest},
    }))

    @contextmanager
    def capture(_root, directory, receipt, *, helper):
        first = clock.now
        clock.sleep(0.01)
        try:
            if fault == "camera":
                raise RuntimeError("Missing assigned cameras")
            yield lambda: None
        finally:
            receipt["camera_errors"] = []
            receipt["cameras"] = {
                "overhead": {"first_host_s": first, "last_host_s": clock.now, "frames": 12}
            }

    monkeypatch.setattr(control.sync_capture, "record_bound_cameras", capture)
    if fault == "startup":
        original_read = bus.sync_read

        def fail_activation(register, **kwargs):
            if register == "Torque_Enable" and any(bus.state[register].values()):
                raise ConnectionError("Incorrect status packet")
            return original_read(register, **kwargs)

        monkeypatch.setattr(bus, "sync_read", fail_activation)

    directory = root / "runs/bound"
    prediction_digest = "0" * 64 if fault == "bad_digest" else control.sha256_file(plan)
    if fault:
        with pytest.raises((RuntimeError, ValueError)):
            control.run_bound_session(plan, directory, prediction_sha256=prediction_digest)
    else:
        control.run_bound_session(plan, directory, prediction_sha256=prediction_digest)

    result = json.loads((directory / "receipt.json").read_text())
    assert result["schema"] == "so101.bound_session.v1"
    assert result["prediction_sha256"] == prediction_digest
    assert all_off(bus)
    if fault:
        assert result["status"] == "failed" and result["fault"]
        assert result["sent_samples"] == 0 and not follower.commands
        assert bus.log.count("write Torque_Enable=1") == int(fault == "startup")
        if fault == "startup":
            assert len(passive_calls) == 2 and result["after"]["all_six_torque_off"]
            assert result["details"]["arm_goal_readback"]["startup_error"]
        if fault in {"bad_digest", "camera"}:
            assert passive_calls == []
    else:
        assert result["status"] == "complete" and result["passed"]
        assert result["sent_samples"] == 2 and len(passive_calls) == 2
        assert result["trace"]["samples"][0]["requested"] == pytest.approx(target)
        assert result["trace"]["samples"][0]["observability_timestamps"]
        assert result["after"] == expected
        assert result["source_sha256"][str(calibration)] == digest
