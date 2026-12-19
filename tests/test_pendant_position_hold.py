"""Supervised jog simulations. No device or camera access."""

import json

import numpy as np
import pytest
from test_pendant_executor import _owned_drag, _until, _wait_terminal

from sim2claw.pendant_executor import PendantExecutorError


def _jog(tmp_path, angle=-5):
    ex, gw, camera, payload, _ = _owned_drag(tmp_path)
    q = payload["preview_start_joints_rad"]
    target = np.array(q)
    target[2] += np.deg2rad(angle)
    plan = ex._get_kinematics().plan_trajectory(
        start_joints_rad=q,
        target_joints_rad=target,
        speed_percent=25,
        position_jog=True,
    )
    assert plan["ok"]
    payload.pop("live_drag_armed")
    payload.update(
        target_joints_rad=target.tolist(),
        speed_percent=25,
        position_jog=True,
        plan_sha256=plan["plan_sha256"],
        motion_sha256=plan["motion_sha256"],
    )
    return ex, gw, camera, payload


def test_jog_scope(tmp_path):
    ex, gw, _, move = _jog(tmp_path, -5.1)
    with pytest.raises(PendantExecutorError, match="position jog"):
        ex.start_move(move)
    ex, gw, _, move = _jog(tmp_path)
    for change in (
        dict(position_jog=1),
        dict(gesture_id=None),
        dict(live_session_id=None),
        dict(use_feedforward=True),
        dict(speed_percent=75),
        dict(requested_tcp_xyz_m=[0, 0, 0]),
    ):
        with pytest.raises(PendantExecutorError, match="position jog"):
            ex.start_move({**move, **change})
    assert not gw.arm_calls


@pytest.mark.parametrize(
    "case", ["lift", "limit", "lag", "lost", "camera", "stop", "drift", "jam", "expiry"]
)
def test_lift_freezes_one_goal_until_explicit_shutdown_or_fault(tmp_path, case):
    ex, gw, camera, move = _jog(tmp_path)
    # A rounded phone preview must never move the five other axes.
    gw.start_phys += np.array([0.00002, -0.00003, 0, 0.00001, -0.00004, 0.00003])
    gw.current_phys = gw.start_phys.copy()
    now, seq, reads = 0.0, 0, []
    lifted = False
    ex.clock = lambda: now
    ex.max_duration_s = 5.0

    def beat():
        nonlocal seq
        seq += 1
        ex.heartbeat(
            ex.session_id,
            move["gesture_id"],
            seq,
            ex.snapshot()["ready_token"],
            jog_intent="hold" if lifted else "move",
        )

    def sleep(dt):
        nonlocal now, lifted
        now += dt
        if not lifted and gw.sample_calls >= 20 and case == "lift":
            lifted = True
        if len(reads) >= 7:
            if case == "camera":
                camera.clear()
                return
            if case == "stop":
                ex.emergency_stop()
                return
            if case == "lost":
                return
            if case != "expiry":
                ex.release()
                return
        beat()

    def sample(t):
        gw.sample_calls += 1
        if case != "jam":
            gw.current_phys = gw.leader.targets[-1].copy()
            if case == "lag":
                gw.current_phys[2] = min(gw.start_phys[2], gw.current_phys[2] + 1.75)
        return dict(
            elapsed_s=t, follower_actual_position_degrees=gw.current_phys.tolist()
        )

    def observe(command, elapsed):
        assert ex.snapshot()["state"] == "holding"
        assert gw.release_calls == 0 and gw.connected
        assert np.array_equal(command, gw.leader.targets[-1])
        reads.append((elapsed, len(gw.leader.targets)))
        if case == "lift" and len(reads) == 1:
            with pytest.raises(PendantExecutorError, match="jog intent"):
                ex.heartbeat(
                    ex.session_id,
                    move["gesture_id"],
                    seq + 1,
                    ex.snapshot()["ready_token"],
                    jog_intent="move",
                )
        if case == "drift":
            gw.current_phys[2] += 0.1
        return gw.current_phys.copy()

    ex.sleep, gw.sample, gw.observe_position_hold = sleep, sample, observe
    ex.start_move(move)
    beat()
    _until(lambda: ex.snapshot()["ready_token"])
    beat()
    final = _wait_terminal(ex)
    assert gw.arm_calls == gw.release_calls == 1 and final["release_verified"]
    assert final["stop_reason"] == {
        "lost": "deadman_heartbeat_timeout",
        "camera": "camera_or_session_lost",
        "stop": "operator_estop",
        "drift": "position_hold_drift",
        "jam": "tracking_error_limit_exceeded",
        "expiry": "session_limit",
    }.get(case, "deadman_released"), final
    assert all(
        np.array_equal(cmd[[0, 1, 3, 4, 5]], gw.start_phys[[0, 1, 3, 4, 5]])
        for cmd in gw.leader.targets
    )
    if case == "jam":
        assert not reads
        return
    assert len(reads) >= (6 if case == "drift" else 7)
    assert len({n for _, n in reads}) == 1
    motion = json.loads((tmp_path / final["receipt_path"]).read_text())
    assert motion["position_jog"] and not final["target_reached"]
    assert (
        0 < max(abs(cmd[2] - gw.start_phys[2]) for cmd in gw.leader.targets) <= 5.0001
    )
    if case == "lift":
        assert gw.sample_calls <= 21 and gw.current_phys[2] > gw.start_phys[2] - 3
    if case == "lag":
        assert gw.current_phys[2] == pytest.approx(gw.start_phys[2] - 3.25)
    if case == "expiry":
        assert now == pytest.approx(5, abs=0.051)


def test_hold_checks_torque_and_goal_without_writes(monkeypatch):
    from test_goal_first_replay import FOLD, fixture

    from sim2claw.physical_gateway import ROBOT_JOINTS, PhysicalGatewayError

    gateway, bus, _, _ = fixture(monkeypatch, FOLD, FOLD)
    gateway.connected = gateway.torque_enabled = True
    command = gateway._normalize_startup_position(bus.state["Present_Position"])
    for joint in ROBOT_JOINTS:
        bus.state["Torque_Enable"][joint] = 1
    assert np.array_equal(gateway.observe_position_hold(command, 0), command)
    for joint in ROBOT_JOINTS:
        bus.state["Torque_Enable"][joint] = 0
        with pytest.raises(PhysicalGatewayError, match="Lost torque"):
            gateway.observe_position_hold(command, 0.1)
        bus.state["Torque_Enable"][joint] = 1
        bus.state["Goal_Position"][joint] -= 1
        with pytest.raises(PhysicalGatewayError, match="goal changed"):
            gateway.observe_position_hold(command, 0.2)
        bus.state["Goal_Position"][joint] += 1
    assert not bus.log


def test_split_jogs_rejected_before_arming_even_with_matching_digest(tmp_path):
    from test_pendant_park import folded_pose

    ex, gw, _, move = _jog(tmp_path)
    for a, b in [(3048, 3049), (3049, 3050), (3050, 3051)]:
        service = ex._get_kinematics()
        start, end = folded_pose(service, a), folded_pose(service, b)
        plan = service.plan_trajectory(
            start_joints_rad=start,
            target_joints_rad=end,
            position_jog=True,
            speed_percent=25,
        )
        assert not plan["ok"] and not plan["controller"]["can_finish"]
        move.update(
            preview_start_joints_rad=start.tolist(),
            target_joints_rad=end.tolist(),
            plan_sha256=plan["plan_sha256"],
            motion_sha256=plan["motion_sha256"],
        )
        with pytest.raises(PendantExecutorError, match="Recheck"):
            ex.start_move(move)
    assert not gw.arm_calls and not gw.leader.targets


@pytest.mark.parametrize("delta, fits", [(-0.05, True), (0.0, False), (0.05, False)])
def test_preview_budget_includes_settling_and_time_already_spent(tmp_path, delta, fits):
    ex, gw, _, move = _jog(tmp_path)
    service = ex._get_kinematics()
    args = {
        "start_joints_rad": move["preview_start_joints_rad"],
        "target_joints_rad": move["target_joints_rad"],
        "speed_percent": 25,
    }
    plan = service.plan_trajectory(**args, position_jog=True)
    duration = plan["duration_s"]
    assert duration == 2.1
    rehearsal = service.plan_trajectory(
        **args, manual_preview=True, elapsed_s=20 - duration + delta
    )
    assert plan["motion_sha256"] == rehearsal["motion_sha256"]
    assert plan["trajectory_rad"] == rehearsal["trajectory_rad"]
    assert rehearsal["controller"]["can_finish"] is fits
    if not fits:
        ex.max_duration_s = duration - delta
        with pytest.raises(PendantExecutorError, match="Recheck"):
            ex.start_move(move)
        assert not gw.arm_calls


@pytest.mark.parametrize("stage", ["startup", "dispatch", "stop"])
def test_slow_start_and_late_dispatch_never_send_a_goal(tmp_path, stage):
    ex, gw, _, move = _jog(tmp_path)
    ex.max_duration_s = 2.15
    now = 0.0
    ex.clock = lambda: now
    arm = gw.arm_digital_leader
    route = ex.route_factory(ex.follower_profile)
    check = route.check
    ex.route_factory = lambda _: route

    def slow_arm(**kwargs):
        nonlocal now
        registration = arm(**kwargs)
        if stage == "startup":
            now += 0.1
        return registration

    def slow_check(*args):
        nonlocal now
        result = check(*args)
        if stage != "startup" and ex.snapshot()["state"] == "moving":
            now = 2.15
            if stage == "stop":
                ex.emergency_stop()
        return result

    def advance(dt):
        nonlocal now
        now += dt

    ex.deadman_timeout_s = 3
    ex.sleep, gw.arm_digital_leader, route.check = advance, slow_arm, slow_check
    ex.start_move(move)
    ex.heartbeat(ex.session_id, move["gesture_id"], 1, jog_intent="move")
    _until(lambda: ex.snapshot()["ready_token"])
    ex.heartbeat(
        ex.session_id,
        move["gesture_id"],
        2,
        ex.snapshot()["ready_token"],
        jog_intent="move",
    )
    final = _wait_terminal(ex)
    assert not gw.leader.targets and not gw.sample_calls
    assert gw.release_calls == 1
    assert final["stop_reason"] == (
        "operator_estop" if stage == "stop" else "max_duration_exceeded"
    )


def test_motor_current_records_only_new_reads_without_polling(monkeypatch):
    from test_goal_first_replay import FOLD, fixture

    gateway, bus, _, _ = fixture(monkeypatch, FOLD, FOLD)
    gateway.current_telemetry = {"elbow_flex": 0.0}
    gateway.current_telemetry_elapsed = 1.0
    assert gateway.fresh_current(1.0) == {"elbow_flex": 0.0}
    assert gateway.fresh_current(1.05) is None
    gateway.current_telemetry_stale = True
    assert gateway.fresh_current(1.0) is None
    assert not bus.log


def test_dispatch_checks_encoder_counts_across_an_outward_stroke(monkeypatch):
    from test_goal_first_replay import fixture

    from sim2claw.pendant_trajectory import compile_sweep
    from sim2claw.physical_gateway import ROBOT_JOINTS
    from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute

    pose = (2087, 944, 3052, 1046, 1195, 2031)
    gateway, bus, _, _ = fixture(monkeypatch, pose, pose)
    gateway.sync_route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
    start = gateway._normalize_startup_position(bus.state["Present_Position"])
    gateway.sync_route_anchor = start
    path = compile_sweep(start, start - [0, 0, 5, 0, 0, 0])["q_des"]

    # The first two fractional targets both encode 3051. The second is
    # a stationary register command even though its float is above 3051.
    def send(row):
        gateway._send_follower_action(
            dict(zip((j + ".pos" for j in ROBOT_JOINTS), row, strict=True))
        )
        raw = bus.state["Goal_Position"]
        gateway.sync_route_anchor = gateway._normalize_startup_position(raw)
        return raw["elbow_flex"]

    assert send(path[1]) == send(path[2]) == 3051
    with pytest.raises(ValueError, match="clearance"):
        send(start)
    assert bus.state["Goal_Position"]["elbow_flex"] == 3051
    goals = [send(q) for q in path[3:]]
    assert np.all(np.diff(goals) <= 0) and goals[-1] < 3000
