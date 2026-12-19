"""A delay inside the final route or guard must not age a sample into a write."""

from contextlib import nullcontext

import pytest

import test_digital_follower as fx
from test_goal_first_replay import fixture
from sim2claw import bench_closed_loop, robot_bench
from sim2claw.physical_gateway import PhysicalGatewayError
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute


POSE = (2080, 992, 3029, 984, 1220, 2051)
RETAINED = (2081, 991, 3030, 979, 1214, 2043)
PARK = (-0.22, -98.07, 92.09, -96.09, -73.27, 1.36)


@pytest.mark.parametrize("stage", ["goal", "enable"])
def test_stall_inside_startup_dispatch(monkeypatch, stage):
    gateway, bus, _, clock = fixture(monkeypatch, POSE, RETAINED)
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    original = route.check

    def slow_route(*args):
        result = original(*args)
        if stage == "goal":
            clock.sleep(.25)
        return result

    def slow_guard():
        if stage == "enable" and "goal" in bus.log:
            clock.sleep(.25)

    monkeypatch.setattr(route, "check", slow_route)
    gateway.command_guard = slow_guard
    with pytest.raises(PhysicalGatewayError, match="Stale"):
        gateway.arm_digital_leader(
            route=route, expected_start_raw=POSE, preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    assert bus.log.count("goal") == int(stage == "enable")
    assert "write Torque_Enable=1" not in bus.log
    assert fx.all_off(bus) and not bus.is_connected


@pytest.mark.parametrize("runner", [robot_bench, bench_closed_loop])
def test_stall_after_park_approval_sends_no_correction(monkeypatch, tmp_path, runner):
    gateway, bus, follower, clock = fixture(monkeypatch, POSE, POSE)
    calibration = {
        joint: {"range_min": c.range_min, "range_max": c.range_max}
        for joint, c in follower.calibration.items()
    }

    def passive(_port):
        return dict(
            raw=list(bus.state["Present_Position"].values()),
            retained_goal_raw=list(bus.state["Goal_Position"].values()),
            torque=list(bus.state["Torque_Enable"].values()),
            all_six_torque_off=fx.all_off(bus),
        )

    options = dict(
        out_dir=tmp_path, record_cameras=False, use_sysid_v2=False,
        exclusive_ctx=nullcontext, calibration=calibration,
        gateway_factory=lambda: gateway, passive_fn=passive,
        endpoint_fn=lambda: ("fake-follower", RECALIBRATED_FOLLOWER_PROFILE),
    )
    plan = runner.plan_terminal_goal_alignment
    before = []

    def slow_after_planning(*args, **kwargs):
        decision = plan(*args, **kwargs)
        if decision["eligible"]:
            before.append(len(follower.commands))
            gateway.command_guard = lambda: clock.sleep(.25)
        return decision

    monkeypatch.setattr(runner, "plan_terminal_goal_alignment", slow_after_planning)
    if runner is robot_bench:
        receipt = runner.execute_plan([runner.Waypoint("park_rest", PARK, hold_s=.4)], **options)
        assert not receipt["passed"]
        assert "Stale or invalid observation at follower goal dispatch" in receipt["errors"][0]
    else:
        with pytest.raises(PhysicalGatewayError, match="Stale or invalid observation at follower goal dispatch"):
            with runner.LiveSession(**options) as session:
                session.expected_park = PARK
                session.move_to("park_rest", PARK, hold_s=.4)
                session.align_park_hold(PARK)
    assert before == [len(follower.commands)]
    assert fx.all_off(bus) and not bus.is_connected
