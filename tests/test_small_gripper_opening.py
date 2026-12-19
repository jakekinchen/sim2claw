from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sim2claw.physical_gateway import GatewayIdentity, PhysicalGatewayError, ROBOT_JOINTS, SO101PhysicalGateway

REST = (1985, 926, 2943, 925, 3547, 2030)
TARGET = 2051


def rig(*, peer_power=False, peer_shift=False, tracking=True, cap=50, goal_echo=TARGET):
    follower = Mock()
    bus = follower.bus
    follower.calibration = {"gripper": SimpleNamespace(id=6, drive_mode=0, range_min=2023, range_max=3497)}
    bus.motors = {"gripper": SimpleNamespace(id=6)}
    t = [0.]
    def sleep(s):
        t[0] += s
    g = SO101PhysicalGateway(GatewayIdentity("L","F","l"*64,"f"*64),
                             device_factory=lambda _: (Mock(),follower), sleep=sleep,
                             clock=lambda: t[0], configure_devices=False, exclusive_bus=True)
    g.connected = g.bus_pair_owned = True
    def bank(register, **_):
        bits = dict.fromkeys(ROBOT_JOINTS,0)
        if register == "Torque_Enable" and bus.write.called:
            bits["gripper"] = 1
            bits["shoulder_lift"] = int(peer_power)
        return bits
    def block(joint):
        i=ROBOT_JOINTS.index(joint)
        position=REST[i]
        if bus.write.called:
            if i==5 and tracking: position=TARGET
            if i==3 and peer_shift: position+=2
        return dict(position_raw=position,status=0,current_raw=0,voltage_volts=12.,
                    temperature_c=32,moving=0)
    bus.sync_read.side_effect=bank
    bus.read.side_effect=lambda r,*_,**kw: cap if r=="Torque_Limit" else goal_echo
    g.read_motor_diagnostic_block=block
    g.close=Mock()
    return g,bus


def test_gripper_only_named_goal_settles_and_releases():
    g,bus=rig()
    result=g.execute_small_gripper_opening(REST,TARGET,clearance_guard=Mock())
    assert result["action_verified"] and len(result["samples"])==5
    bus.write.assert_called_once_with("Goal_Position","gripper",TARGET,normalize=False,num_retry=0)
    bus.sync_write.assert_not_called()
    g.close.assert_called_once()


@pytest.mark.parametrize("target", [2020,2034,2053,2100,True,2051.5])
def test_outside_opening_envelope_never_writes(target):
    g,bus=rig()
    with pytest.raises(PhysicalGatewayError):
        g.execute_small_gripper_opening(REST,target,clearance_guard=Mock())
    bus.write.assert_not_called()
    g.close.assert_called_once()


@pytest.mark.parametrize("failure", ["camera","cap","peer_power","peer_shift","echo","timeout","uncertain"])
def test_interruptions_release_without_retry(failure):
    g,bus=rig(peer_power=failure=="peer_power",peer_shift=failure=="peer_shift",
              cap=100 if failure=="cap" else 50, goal_echo=2030 if failure=="echo" else TARGET,
              tracking=failure!="timeout")
    guard=Mock(side_effect=ValueError("lost camera")) if failure=="camera" else Mock()
    if failure=="uncertain":
        bus.write.side_effect=OSError("acknowledgement lost")
    if failure=="timeout":
        assert not g.execute_small_gripper_opening(REST,TARGET,clearance_guard=guard)["action_verified"]
    else:
        with pytest.raises(PhysicalGatewayError):
            g.execute_small_gripper_opening(REST,TARGET,clearance_guard=guard)
    assert bus.write.call_count==(0 if failure in ("camera","cap") else 1)
    g.close.assert_called_once()


@pytest.mark.parametrize("mutation", ["wrong_id", "reverse_drive", "no_exclusive_bus", "stale_anchor"])
def test_opening_binds_session_and_calibrated_gripper(mutation):
    g, bus = rig()
    anchor = REST
    if mutation == "wrong_id":
        bus.motors["gripper"].id = 5
    elif mutation == "reverse_drive":
        g.follower.calibration["gripper"].drive_mode = 1
    elif mutation == "no_exclusive_bus":
        g.bus_pair_owned = False
    else:
        anchor = (*REST[:-1], REST[-1] + 1)
    with pytest.raises(PhysicalGatewayError):
        g.execute_small_gripper_opening(anchor, TARGET, clearance_guard=Mock())
    bus.write.assert_not_called()


def test_health_fault_on_first_powered_sample_releases_with_evidence():
    g, bus = rig()
    original = g.read_motor_diagnostic_block
    def read(joint):
        data = original(joint)
        if bus.write.called and joint == "gripper":
            data["current_raw"] = 51
        return data
    g.read_motor_diagnostic_block = read
    with pytest.raises(PhysicalGatewayError) as failure:
        g.execute_small_gripper_opening(REST, TARGET, clearance_guard=Mock())
    assert failure.value.details["goal_write_attempts"] == 1
    assert failure.value.details["samples"][-1]["feedback"][-1]["current_raw"] == 51
    g.close.assert_called_once()


def test_shutdown_failure_preserves_post_write_evidence():
    g, bus = rig(goal_echo=2000)
    g.close.side_effect = OSError("lost USB")
    with pytest.raises(PhysicalGatewayError) as failure:
        g.execute_small_gripper_opening(REST, TARGET, clearance_guard=Mock())
    receipt = failure.value.details
    assert receipt["goal_write_attempts"] == 1 and len(receipt["samples"]) == 2
    assert receipt["shutdown_error"] == "lost USB"
    assert receipt["execution_error"] == "Gripper goal readback disagrees."
