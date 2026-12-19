"""Verified goal-synchronized folded-rest startup and fault-injection tests (offline)."""

from __future__ import annotations

import pytest

import test_digital_follower as fx
from test_goal_first_replay import ALL, FOLD, RETAINED, fixture
from sim2claw.physical_gateway import PhysicalGatewayError, ROBOT_JOINTS
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute


@pytest.mark.parametrize("auto_enable_joints", [ROBOT_JOINTS, ()])
def test_folded_goal_sync_succeeds_across_uniform_auto_enable_modes(monkeypatch, auto_enable_joints):
    gateway, bus, _follower, _ = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = auto_enable_joints
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    try:
        reg = gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
        assert reg["retained_goal_reused"] is False
        assert reg["goal_synchronized_to_measured"] is True
        assert reg["follower_start_raw"] == list(FOLD)
        assert reg["retained_goal_raw_before"] == list(RETAINED)
        assert reg["digital_leader_seed_raw"] == list(FOLD)
        assert len(reg["loaded_settle"]) == 40
        assert bus.state["Goal_Position"] == fx.bank(FOLD)
        assert bus.state["Torque_Enable"] == fx.bank(ALL)
        assert bus.log.count("goal") == 1
        if tuple(auto_enable_joints) == tuple(ROBOT_JOINTS):
            assert "write Torque_Enable=1" not in bus.log
        else:
            assert bus.log.count("write Torque_Enable=1") == 1
    finally:
        gateway.close()
    assert fx.all_off(bus)


@pytest.mark.parametrize(
    "partial_joints",
    [
        ("shoulder_pan", "shoulder_lift"),
        ("gripper",),
        ROBOT_JOINTS[:-1],
    ],
)
def test_partial_torque_engagement_after_goal_sync_aborts(monkeypatch, partial_joints):
    """Any mixed torque mask after the hold-goal write must abort and release, never mask with Torque_Enable=1."""
    gateway, bus, _follower, _ = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = partial_joints
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="Partial torque engagement after hold goal") as exc:
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    assert "write Torque_Enable=1" not in bus.log
    assert exc.value.details["activation_attempted"] is True
    assert exc.value.details["startup_abort_release"]["all_off_verified"] is True
    assert fx.all_off(bus)


@pytest.mark.parametrize("auto_enable_joints", [(), ROBOT_JOINTS])
def test_dropped_goal_echo_aborts_before_explicit_torque_enable(monkeypatch, auto_enable_joints):
    gateway, bus, follower, _ = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = auto_enable_joints
    orig_send = follower.send_action

    def drop_elbow_goal(action):
        result = orig_send(action)
        # Simulate elbow missing the Goal_Position broadcast and retaining stale 2979.
        bus.state["Goal_Position"]["elbow_flex"] = RETAINED[2]
        return result

    monkeypatch.setattr(follower, "send_action", drop_elbow_goal)
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="raw goal echo differs before enable") as exc:
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    # Critical invariant: explicit Torque_Enable=1 must NEVER be sent when any goal echo is stale.
    assert "write Torque_Enable=1" not in bus.log
    assert exc.value.details["activation_attempted"] is True
    assert exc.value.details["startup_abort_release"]["all_off_verified"] is True
    assert fx.all_off(bus)


@pytest.mark.parametrize("where", ["after_goal_sync_entry", "after_goal_sync_read"])
def test_goal_sync_stale_observation_aborts(monkeypatch, where):
    gateway, bus, _follower, clock = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = ()
    orig_sleep = gateway.sleep
    orig_read = bus.sync_read
    delayed = False

    if where == "after_goal_sync_entry":
        def slow_sleep(dt):
            nonlocal delayed
            orig_sleep(dt)
            if not delayed and "goal" in bus.log:
                delayed = True
                clock.sleep(0.15)
        gateway.sleep = slow_sleep
    else:
        def slow_goal_read(register, **kwargs):
            nonlocal delayed
            res = orig_read(register, **kwargs)
            if not delayed and "goal" in bus.log and register == "Goal_Position":
                delayed = True
                clock.sleep(0.15)
            return res
        monkeypatch.setattr(bus, "sync_read", slow_goal_read)

    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="Stale or invalid startup observation during after_goal_sync") as exc:
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    assert "write Torque_Enable=1" not in bus.log
    assert exc.value.details["activation_attempted"] is True
    assert exc.value.details["startup_abort_release"]["all_off_verified"] is True
    assert fx.all_off(bus)


def test_goal_sync_drift_before_explicit_enable_aborts(monkeypatch):
    gateway, bus, _follower, _ = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = ()
    orig_read = bus.sync_read
    drifted = False

    def shift_after_goal(register, **kwargs):
        nonlocal drifted
        if not drifted and "goal" in bus.log and register == "Present_Position":
            drifted = True
            bus.shift([0, 0, 0, 0, 0, 1])
        return orig_read(register, **kwargs)

    monkeypatch.setattr(bus, "sync_read", shift_after_goal)
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="position changed during goal synchronization") as exc:
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    assert "write Torque_Enable=1" not in bus.log
    assert exc.value.details["activation_attempted"] is True
    assert exc.value.details["startup_abort_release"]["all_off_verified"] is True
    assert fx.all_off(bus)


def test_goal_sync_drive_output_while_torque_bit_zero_aborts(monkeypatch):
    gateway, bus, _follower, _ = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = ()
    orig_diag = gateway.read_motor_diagnostic_block
    injected = False

    def load_after_goal(joint):
        nonlocal injected
        block = orig_diag(joint)
        if not injected and "goal" in bus.log and joint == "gripper":
            injected = True
            block = dict(block, load_raw=12)
        return block

    monkeypatch.setattr(gateway, "read_motor_diagnostic_block", load_after_goal)
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="reported drive output after goal sync") as exc:
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    assert "write Torque_Enable=1" not in bus.log
    assert exc.value.details["activation_attempted"] is True
    assert exc.value.details["startup_abort_release"]["all_off_verified"] is True
    assert fx.all_off(bus)


@pytest.mark.parametrize("fault", ["late_partial", "late_all_on", "late_goal", "late_drift", "late_stale"])
def test_late_state_change_after_sync_reads_aborts_before_explicit_enable(monkeypatch, fault):
    """Regression for probe.py: state mutations on/after first Present_Position must abort with zero enables."""
    pose = (2080, 992, 3029, 984, 1220, 2051)
    goals = (2081, 991, 3030, 979, 1214, 2043)
    gateway, bus, _follower, clock = fixture(monkeypatch, pose, goals)
    bus.goal_write_energizes = ()
    orig_read = bus.sync_read
    orig_diag = gateway.read_motor_diagnostic_block
    injected = False

    if fault in ("late_partial", "late_all_on", "late_goal"):
        def mutate_on_pos(register, **kwargs):
            nonlocal injected
            if not injected and "goal" in bus.log and register == "Present_Position":
                injected = True
                if fault == "late_partial":
                    bus.state["Torque_Enable"]["elbow_flex"] = 1
                elif fault == "late_all_on":
                    for j in ROBOT_JOINTS:
                        bus.state["Torque_Enable"][j] = 1
                else:
                    bus.state["Goal_Position"]["gripper"] = 2043
            return orig_read(register, **kwargs)

        monkeypatch.setattr(bus, "sync_read", mutate_on_pos)
    else:
        def mutate_during_diag(joint):
            nonlocal injected
            block = orig_diag(joint)
            if not injected and "goal" in bus.log and joint == "gripper":
                injected = True
                if fault == "late_drift":
                    bus.shift([0, 0, 0, 0, 0, 1])
                else:
                    clock.sleep(0.15)
            return block

        monkeypatch.setattr(gateway, "read_motor_diagnostic_block", mutate_during_diag)

    expected_msg = {
        "late_partial": "Partial torque engagement after hold goal",
        "late_all_on": "Torque changed before staged group enable",
        "late_goal": "raw goal echo differs before enable",
        "late_drift": "position changed during goal synchronization",
        "late_stale": "Stale or invalid startup observation during after_goal_sync",
    }[fault]
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match=expected_msg) as exc:
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=pose,
            preview_retained_raw=goals,
            sync_stale_goals_to_measured=True,
        )
    assert injected
    assert bus.log.count("goal") == 1
    assert "write Torque_Enable=1" not in bus.log
    assert exc.value.details["activation_attempted"] is True
    assert exc.value.details["startup_abort_release"]["all_off_verified"] is True
    assert fx.all_off(bus)
    assert not bus.is_connected


@pytest.mark.parametrize(
    "fault",
    ["goal_write", "after_sync_torque_read", "after_sync_goal_read", "after_sync_pos_read", "explicit_enable"],
)
def test_goal_sync_lost_replies_trigger_verified_release(monkeypatch, fault):
    """Any goal write is treated as possible activation; lost replies must trigger verified torque-off release."""
    gateway, bus, follower, _ = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = () if fault != "goal_write" else ROBOT_JOINTS
    orig_send = follower.send_action
    orig_read = bus.sync_read
    orig_write = bus.sync_write
    tripped = False

    if fault == "goal_write":
        def fail_goal_send(action):
            nonlocal tripped
            tripped = True
            # Simulate packet reaching servos (energizing them) before reply/transport error.
            orig_send(action)
            raise RuntimeError("Lost reply after Goal_Position write")
        monkeypatch.setattr(follower, "send_action", fail_goal_send)
    elif fault == "explicit_enable":
        def fail_enable(register, values, **kwargs):
            nonlocal tripped
            if not tripped and register == "Torque_Enable" and values == 1:
                tripped = True
                orig_write(register, values, **kwargs)
                raise RuntimeError("Lost reply on Torque_Enable=1")
            return orig_write(register, values, **kwargs)
        monkeypatch.setattr(bus, "sync_write", fail_enable)
    else:
        target_reg = {
            "after_sync_torque_read": "Torque_Enable",
            "after_sync_goal_read": "Goal_Position",
            "after_sync_pos_read": "Present_Position",
        }[fault]

        def fail_read(register, **kwargs):
            nonlocal tripped
            if not tripped and "goal" in bus.log and register == target_reg:
                tripped = True
                raise RuntimeError(f"Lost reply reading {register}")
            return orig_read(register, **kwargs)
        monkeypatch.setattr(bus, "sync_read", fail_read)

    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="Lost reply") as exc:
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    assert tripped
    assert exc.value.details["activation_attempted"] is True
    assert exc.value.details["startup_abort_release"]["all_off_verified"] is True
    assert fx.all_off(bus)


def test_folded_settle_pinch_deeper_than_tolerance_aborts(monkeypatch):
    gateway, bus, _, _ = fixture(monkeypatch, FOLD, RETAINED)
    bus.goal_write_energizes = ROBOT_JOINTS
    orig_read = bus.sync_read
    reads = 0

    def sag_into_fold(register, **kwargs):
        nonlocal reads
        if register == "Present_Position" and all(bus.state["Torque_Enable"].values()):
            reads += 1
            if reads == 5:
                # Closing elbow by +15 counts pushes deeper into fold (>1.0 mm gap loss).
                bus.shift([0, 0, 15, 0, 0, 0])
        return orig_read(register, **kwargs)

    monkeypatch.setattr(bus, "sync_read", sag_into_fold)
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="folded rest tolerance"):
        gateway.arm_digital_leader(
            route=route,
            expected_start_raw=FOLD,
            preview_retained_raw=RETAINED,
            sync_stale_goals_to_measured=True,
        )
    assert fx.all_off(bus)


def test_cannot_combine_retained_reuse_and_stale_goal_sync(monkeypatch):
    gateway, bus, _, _ = fixture(monkeypatch, FOLD, RETAINED)
    route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    with pytest.raises(PhysicalGatewayError, match="Cannot combine"):
        gateway.arm_digital_leader(
            route=route,
            reuse_nearby_retained_goal=True,
            sync_stale_goals_to_measured=True,
        )
    assert not bus.log and fx.all_off(bus)
