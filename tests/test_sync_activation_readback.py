from unittest.mock import Mock
import numpy as np
import pytest
from sim2claw.physical_gateway import SO101PhysicalGateway, PhysicalGatewayError, ROBOT_JOINTS

@pytest.mark.parametrize("prior,goal,expected", [(0,0,["Torque_Enable","Lock"]), (1,0,["Lock"]), (2,0,[]), (0,4,[])])
def test_group_hold_readback(prior, goal, expected):
    g = object.__new__(SO101PhysicalGateway)
    g.follower = Mock()
    bus = g.follower.bus
    state = {"Torque_Enable": [prior]*6, "Goal_Position": [goal]*6, "Present_Position": [0]*6, "Lock": [0]*6}
    if prior == 2:
        state["Torque_Enable"] = [1,0,0,0,0,0]
    bus.sync_read.side_effect = lambda name, **kwargs: dict(zip(ROBOT_JOINTS,state[name],strict=True))
    bus.sync_write.side_effect = lambda name,value,**kwargs: state.update({name:[value]*6})
    g.verify_arm_goal_readback = False
    g.clock = lambda: 0.0
    g.close = Mock()
    g.read_motor_diagnostic_block = lambda joint: {"status":0}
    g.lower_limits = np.full(6,-20)
    g.upper_limits = np.full(6,20)
    if expected:
        g._activate_verified_sync_hold(np.zeros(6))
    else:
        with pytest.raises(PhysicalGatewayError):
            g._activate_verified_sync_hold(np.zeros(6))
        g.close.assert_called_once()
    assert [call.args[0] for call in bus.sync_write.call_args_list] == expected

def test_retained_goal_requires_all_off_before_group_enable():
    g = object.__new__(SO101PhysicalGateway)
    g.follower = Mock()
    g.clock = lambda: 0.0
    g.close = Mock()
    g.verify_arm_goal_readback = False
    g.lower_limits, g.upper_limits = np.full(6, -20), np.full(6, 20)
    g.read_motor_diagnostic_block = lambda joint: {"status": 0}
    g.follower.bus.sync_read.side_effect = lambda register, **kwargs: {
        joint: int(register == "Torque_Enable") for joint in ROBOT_JOINTS
    }
    with pytest.raises(PhysicalGatewayError, match="before staged group enable"):
        g._activate_verified_sync_hold(np.zeros(6), goal_reused=True)
    g.follower.bus.sync_write.assert_not_called()
    g.close.assert_called_once()
