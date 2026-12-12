"""Offline motion contract checks. No device access."""
import numpy as np
import pytest

from sim2claw.pendant_studio import PendantKinematicsService, PendantStudioError
from sim2claw.pendant_trajectory import CommandDynamics, compile_move
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.sync_route import FOLDED_HOUSING_CONTACT_POSE


def test_cartesian_intent_survives_joint_revalidation():
    svc = PendantKinematicsService()
    home = svc.bootstrap()["home"]["joints_rad"]
    goal = svc.solve_ik(current_joints_rad=home, delta_xyz_m=[0,0,.22], approach_mode="preserve")
    plan = svc.plan_trajectory(start_joints_rad=home, target_joints_rad=goal["joints_rad"],
                               requested_tcp_xyz_m=goal["requested_tcp_xyz_m"])
    assert plan["ik_residual_mm"] == pytest.approx(72.95, abs=.1)
    assert not plan["ok"] and not plan["reachable"] and not plan["execution_authorized"]
    with pytest.raises(PendantStudioError):
        svc.plan_trajectory(start_joints_rad=home, target_joints_rad=[10]*6)


def test_ready_preserves_roll_and_grasp_and_recovers_mobility():
    svc = PendantKinematicsService()
    start = physical_values_to_sim(np.array(FOLDED_HOUSING_CONTACT_POSE), svc.joint_ranges[-1])
    plan = svc.ready_plan(start)
    assert plan["ok"] and plan["trajectory_validated"] and not plan["execution_authorized"]
    q = plan["target"]["joints_rad"]
    assert plan["posture"]["limited"] and not plan["target_posture"]["limited"]
    assert np.allclose(np.array(plan["trajectory_rad"])[:,4:], start[4:])
    for a in np.arange(24)*np.pi/12:
        response = svc.project_drag(current_joints_rad=q, delta_xyz_m=[.008*np.cos(a),.008*np.sin(a),0])
        assert response["ik_residual_mm"] <= 1


def test_quintic_wrist_does_not_wrap_or_flip():
    trajectory = compile_move([0,0,0,0,-72,0], [0,0,0,0,112,0], 100)
    wrist = trajectory["q_des"][:,4]
    assert np.all(np.diff(wrist) >= -1e-9)
    assert wrist.min() >= -72 and wrist[-1] == pytest.approx(112)
    for order, cap in enumerate([14,80,800], 1):
        assert max(abs(np.diff(wrist, n=order))) * trajectory["control_hz"]**order <= cap


def test_command_dynamics_reversal_envelope():
    for speed in [3.5, 7, 14, 24, 25]:
        dynamics = CommandDynamics(np.zeros(6), np.full(6, speed))
        rows = [np.zeros(6)] * 3
        for goal in [10, -10, 0, 10, -10]:
            rows.extend(dynamics.advance(np.full(6, goal)) for _ in range(15))
        for order, cap in enumerate([speed,80,800], 1):
            assert np.max(abs(np.diff(rows, n=order, axis=0))) * 20**order <= cap + 1e-6
