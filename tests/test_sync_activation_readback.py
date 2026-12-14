from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

from sim2claw.physical_gateway import PhysicalGatewayError, ROBOT_JOINTS, SO101PhysicalGateway

PARK = (2040, 926, 2985, 1203, 3560, 2045)
LOWER = (721, 922, 875, 933, 0, 2023)
UPPER = (3448, 3325, 3070, 3266, 4095, 3497)
CALIBRATION_SHA256 = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"


def bank(values):
    return dict(zip(ROBOT_JOINTS, values, strict=True))


@pytest.fixture
def encoder():
    modes = (MotorNormMode.DEGREES,) * 5 + (MotorNormMode.RANGE_0_100,)
    return FeetechMotorsBus(
        "/dev/offline-raw-echo-fixture",
        {joint: Motor(i, "sts3215", mode)
         for i, (joint, mode) in enumerate(zip(ROBOT_JOINTS, modes, strict=True), 1)},
        {joint: MotorCalibration(i, 0, 0, lo, hi)
         for i, (joint, lo, hi) in enumerate(zip(ROBOT_JOINTS, LOWER, UPPER, strict=True), 1)},
    )


def normalized(encoder, raw):
    return list(encoder._normalize(dict(enumerate(raw, 1))).values())


def setup_gateway(encoder, *, pose=PARK, goal=PARK, torque=(0,) * 6):
    gateway = object.__new__(SO101PhysicalGateway)
    bus = Mock()
    bus.motors = encoder.motors
    bus._normalize = encoder._normalize
    bus._unnormalize = encoder._unnormalize
    state = {
        "Torque_Enable": bank(torque),
        "Goal_Position": bank(goal),
        "Present_Position": bank(pose),
        "Lock": bank((0,) * 6),
    }

    def sync_read(register, *, normalize, num_retry):
        assert num_retry == 0
        if normalize:
            assert register == "Present_Position"
            return bank(normalized(encoder, state[register].values()))
        return dict(state[register])

    bus.sync_read.side_effect = sync_read
    bus.sync_write.side_effect = lambda register, value, **_: state.update(
        {register: bank((value,) * 6)}
    )
    measured = dict(zip(
        (f"{joint}.pos" for joint in ROBOT_JOINTS),
        normalized(encoder, pose),
        strict=True,
    ))
    gateway.follower = SimpleNamespace(bus=bus, get_observation=lambda: measured)
    gateway.leader = SimpleNamespace(get_action=lambda: measured)
    gateway.identity = SimpleNamespace(follower_calibration_sha256=CALIBRATION_SHA256)
    gateway.verify_arm_goal_readback = True
    gateway.clock = lambda: 0.0
    gateway.command_guard = Mock()
    gateway.close = Mock()
    gateway.lower_limits = np.array(normalized(encoder, LOWER))
    gateway.upper_limits = np.array(normalized(encoder, UPPER))
    gateway.read_motor_diagnostic_block = lambda joint: {"status": 0, "load_raw": 0}
    gateway._connect_torque_off = Mock()
    gateway._read_optional = lambda register: state[register]
    gateway._send_follower_action = Mock()
    return gateway, bus, state


@pytest.mark.parametrize("prior,goal_offset,expected", [
    ((0,) * 6, 0, ["Torque_Enable", "Lock"]),
    ((1,) * 6, 0, ["Lock"]),
    ((1, 0, 0, 0, 0, 0), 0, []),
    ((0,) * 6, 4, []),
])
def test_group_hold_readback(encoder, prior, goal_offset, expected):
    gateway, bus, _ = setup_gateway(
        encoder, goal=(PARK[0] + goal_offset, *PARK[1:]), torque=prior,
    )
    hold = np.array(normalized(encoder, PARK))
    if expected:
        gateway._activate_verified_sync_hold(hold, expected_raw_goals=bank(PARK))
    else:
        with pytest.raises(PhysicalGatewayError):
            gateway._activate_verified_sync_hold(hold, expected_raw_goals=bank(PARK))
        gateway.close.assert_called_once()
    assert [call.args[0] for call in bus.sync_write.call_args_list] == expected


def test_retained_goal_requires_all_off_before_group_enable(encoder):
    gateway, bus, _ = setup_gateway(encoder, torque=(1,) * 6)
    hold = np.array(normalized(encoder, PARK))
    with pytest.raises(PhysicalGatewayError, match="before staged group enable"):
        gateway._activate_verified_sync_hold(
            hold, expected_raw_goals=bank(PARK), goal_reused=True,
        )
    bus.sync_write.assert_not_called()
    gateway.close.assert_called_once()


@pytest.mark.parametrize("offset", [-2, -1, 1, 2])
@pytest.mark.parametrize("joint", ROBOT_JOINTS)
def test_inexact_raw_echo_refuses_explicit_enable_even_within_old_tolerance(encoder, offset, joint):
    actual_goal = bank(PARK)
    actual_goal[joint] += offset
    target = np.array(normalized(encoder, PARK))
    assert np.max(np.abs(np.array(normalized(encoder, actual_goal.values())) - target)) < 0.2
    gateway, bus, _ = setup_gateway(encoder, goal=tuple(actual_goal.values()))
    with pytest.raises(PhysicalGatewayError, match="raw goal echo differs") as error:
        gateway._activate_verified_sync_hold(target, expected_raw_goals=bank(PARK))
    assert error.value.details["phases"][0]["goals_raw"] == list(actual_goal.values())
    bus.sync_write.assert_not_called()
    gateway.close.assert_called_once()


def test_echo_drift_after_one_enable_blocks_lock_and_releases(encoder):
    gateway, bus, state = setup_gateway(encoder)
    target = np.array(normalized(encoder, PARK))

    def enable(register, value, **_):
        assert register == "Torque_Enable" and value == 1
        state[register] = bank((1,) * 6)
        state["Goal_Position"]["elbow_flex"] += 1

    bus.sync_write.side_effect = enable
    with pytest.raises(PhysicalGatewayError, match="activation_readback: raw goal echo differs"):
        gateway._activate_verified_sync_hold(target, expected_raw_goals=bank(PARK))
    assert [call.args[0] for call in bus.sync_write.call_args_list] == ["Torque_Enable"]
    gateway.close.assert_called_once()


class EndStartupFixture(Exception):
    """End the software-only fixture before any relative alignment logic."""


def stop_after_startup(_seconds):
    raise EndStartupFixture


def test_stationary_entry_reuses_one_exact_retained_bank(encoder):
    gateway, bus, _ = setup_gateway(encoder)
    gateway.sleep = stop_after_startup
    with pytest.raises(EndStartupFixture):
        gateway.synchronize_to_leader()
    gateway._send_follower_action.assert_not_called()
    assert [call.args[0] for call in bus.sync_write.call_args_list] == ["Torque_Enable", "Lock"]
    assert [phase["goals_raw"] for phase in gateway.arm_goal_readback["phases"]] == [list(PARK)] * 2


def test_stationary_entry_changes_stale_goal_once_and_refuses_wrong_echo(encoder):
    stale = (*PARK[:1], PARK[1] + 1, *PARK[2:])
    gateway, bus, _ = setup_gateway(encoder, goal=stale)
    with pytest.raises(PhysicalGatewayError, match="after_goal: raw goal echo differs"):
        gateway.synchronize_to_leader()
    gateway._send_follower_action.assert_called_once()
    assert gateway._send_follower_action.call_args.args[0]["shoulder_lift.pos"] == normalized(encoder, PARK)[1]
    bus.sync_write.assert_not_called()
    gateway.close.assert_called_once()


def test_stationary_entry_rejects_gripper_present_count_hidden_by_clipping(encoder):
    pose = (*PARK[:-1], LOWER[-1] - 1)
    assert normalized(encoder, pose)[-1] == 0
    gateway, bus, _ = setup_gateway(encoder, pose=pose)
    with pytest.raises(PhysicalGatewayError, match="Raw follower start changed or is not exactly representable"):
        gateway.synchronize_to_leader()
    gateway._send_follower_action.assert_not_called()
    bus.sync_write.assert_not_called()


def test_stationary_entry_refuses_clipped_gripper_goal_even_at_legal_endpoint(encoder):
    pose = (*PARK[:-1], LOWER[-1])
    echoed_goal = (*PARK[:-1], LOWER[-1] - 1)
    assert normalized(encoder, pose)[-1] == normalized(encoder, echoed_goal)[-1] == 0
    gateway, bus, _ = setup_gateway(encoder, pose=pose, goal=echoed_goal)
    with pytest.raises(PhysicalGatewayError, match="after_goal: raw goal echo differs"):
        gateway.synchronize_to_leader()
    gateway._send_follower_action.assert_called_once()
    bus.sync_write.assert_not_called()
    gateway.close.assert_called_once()


def test_folded_wrist_goal_uses_reviewed_legal_count(encoder):
    pose = (2040, 926, 2998, 929, 3560, 2045)
    legal = (*pose[:3], 933, *pose[4:])
    gateway, bus, state = setup_gateway(encoder, pose=pose, goal=pose)
    gateway.sleep = stop_after_startup
    # Exercise the same numeric encoding as the normal writer on a fake bus.
    def set_goal(action):
        raw = encoder._unnormalize(dict(enumerate(action.values(), 1)))
        state["Goal_Position"] = bank(raw.values())
    gateway._send_follower_action.side_effect = set_goal

    with pytest.raises(EndStartupFixture):
        gateway.synchronize_to_leader()
    gateway._send_follower_action.assert_called_once()
    assert [call.args[0] for call in bus.sync_write.call_args_list] == ["Torque_Enable", "Lock"]
    assert gateway.arm_goal_readback["requested_raw"] == list(legal)
    assert [phase["goals_raw"] for phase in gateway.arm_goal_readback["phases"]] == [list(legal)] * 2


@pytest.mark.parametrize("fault", [
    "fresh_partial", "retained_on", "enable_partial", "enable_still_off",
    "missing_mask", "mask_timeout", "position", "shoulder_status", "elbow_timeout", "elbow_drive", "lock",
])
def test_release_is_next_action_after_first_known_fault(encoder, fault):
    gateway, bus, state = setup_gateway(encoder)
    order = []
    original_read = bus.sync_read.side_effect
    original_write = bus.sync_write.side_effect

    def read(register, **kwargs):
        order.append(f"read {register}")
        if register == "Torque_Enable":
            if fault == "fresh_partial":
                return bank((1, 1, 0, 0, 0, 0))
            if fault == "retained_on":
                return bank((1,) * 6)
            if fault == "missing_mask":
                return {"shoulder_pan": 0}
            if fault == "mask_timeout":
                raise ConnectionError("mock bus timeout")
        if register == "Present_Position" and fault == "position":
            result = original_read(register, **kwargs)
            result["elbow_flex"] -= 10
            return result
        if register == "Lock" and fault == "lock":
            return bank((0,) * 6)
        return original_read(register, **kwargs)

    def write(register, value, **kwargs):
        order.append(f"write {register}")
        if register == "Torque_Enable" and fault == "enable_partial":
            state[register] = bank((1, 1, 0, 0, 0, 0))
        elif not (register == "Torque_Enable" and fault == "enable_still_off"):
            original_write(register, value, **kwargs)

    def diagnostic(joint):
        order.append(f"diagnostic {joint}")
        if joint == "elbow_flex" and fault == "elbow_timeout":
            raise ConnectionError("mock bus timeout")
        status = int(joint == "shoulder_lift" and fault == "shoulder_status")
        duty = -50 if joint == "elbow_flex" and fault == "elbow_drive" else 0
        return {"joint": joint, "status": status, "load_raw": duty}

    bus.sync_read.side_effect = read
    bus.sync_write.side_effect = write
    gateway.read_motor_diagnostic_block = diagnostic
    gateway.close.side_effect = lambda: order.append("release")
    with pytest.raises((PhysicalGatewayError, ConnectionError)):
        gateway._activate_verified_sync_hold(
            np.array(normalized(encoder, PARK)), expected_raw_goals=bank(PARK),
            goal_reused=(fault == "retained_on"),
        )
    phase = ["read Torque_Enable", "read Present_Position", "read Goal_Position",
             "diagnostic shoulder_lift", "diagnostic elbow_flex", "diagnostic wrist_flex"]
    expected = {
        "fresh_partial": phase[:1], "retained_on": phase[:1],
        "missing_mask": phase[:1], "mask_timeout": phase[:1],
        "position": phase[:2], "shoulder_status": phase[:4], "elbow_timeout": phase[:5], "elbow_drive": phase[:5],
        "enable_partial": phase + ["write Torque_Enable"] + phase[:1],
        "enable_still_off": phase + ["write Torque_Enable"] + phase[:1],
        "lock": phase + ["write Torque_Enable"] + phase + ["write Lock", "read Lock"],
    }
    assert order == expected[fault] + ["release"]


@pytest.mark.parametrize("mask", [None, {"shoulder_pan": 0}, bank((2,) * 6), bank((0.5,) * 6)])
def test_pre_goal_requires_complete_zero_raw_torque_bank(encoder, mask):
    gateway, bus, _ = setup_gateway(encoder, goal=(*PARK[:3], PARK[3] - 270, *PARK[4:]))
    bus.sync_read.side_effect = lambda register, **_: mask
    with pytest.raises(PhysicalGatewayError):
        gateway.synchronize_to_leader()
    gateway._send_follower_action.assert_not_called()
    bus.sync_write.assert_not_called()
    assert [call.args[0] for call in bus.sync_read.call_args_list] == ["Torque_Enable"]


def test_partial_engagement_and_release_failure_preserved(encoder):
    gateway, bus, _ = setup_gateway(encoder, torque=(1, 1, 0, 0, 0, 0))
    gateway.close.side_effect = ConnectionError("mock disconnect")
    with pytest.raises(PhysicalGatewayError, match="Partial torque engagement.*Shutdown also failed") as exc:
        gateway._activate_verified_sync_hold(np.array(normalized(encoder, PARK)), expected_raw_goals=bank(PARK))
    assert exc.value.details["shutdown_error"] == "mock disconnect"
    assert exc.value.details["phases"][0]["torque"] == [1, 1, 0, 0, 0, 0]
    assert isinstance(exc.value.__cause__, PhysicalGatewayError)
    bus.sync_write.assert_not_called()


@pytest.mark.parametrize("goal_reused", [True, False])
def test_drive_duty_allowed_after_verified_group_activation(encoder, goal_reused):
    gateway, bus, state = setup_gateway(encoder)
    gateway.read_motor_diagnostic_block = lambda joint: {
        "status": 0, "load_raw": 24 * state["Torque_Enable"][joint],
    }
    gateway._activate_verified_sync_hold(
        np.array(normalized(encoder, PARK)), expected_raw_goals=bank(PARK), goal_reused=goal_reused,
    )
    assert [call.args[0] for call in bus.sync_write.call_args_list] == ["Torque_Enable", "Lock"]
    gateway.close.assert_not_called()
