"""Sensorless return. All powered tests use a simulated follower."""
import pytest

from sim2claw.digital_follower import FOLDED_OBSERVATIONS as FOLDS
from sim2claw.pendant_park import SensorlessPark, UnloadedElbow, clear_elbow_goals
from sim2claw.robot_bench import load_calibration, measured_park_alignment, raw_to_units
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE, SyncRoute

REST = FOLDS[-1]
# Synthetic motor units only. We have no calibrated unloaded signature on the bench.
MODEL = UnloadedElbow(max_load=4, max_current=2)


def pose(elbow):
    return (*REST[:2], elbow, *REST[3:])


def reading(elbow, effort):
    return dict(position_raw=elbow, current_raw=effort, load_raw=2 * effort,
                moving=0, status=0, async_write_flag=0, velocity_raw=0)


def test_last_clear_goal_and_displaced_wrist():
    cal = load_calibration()
    route = SyncRoute(PROFILE)
    for fold in FOLDS:
        goal = next(clear_elbow_goals(route, cal, fold))
        assert goal[2] == 3048
        route.check(raw_to_units(cal, pose(3016)), raw_to_units(cal, goal), lambda: None)
    changed = [2087, 944, 3052, 914, 1195, 2031]
    report = dict(raw=changed, goal_feedback_raw=changed, torque=[0] * 6,
                  retained_goal_raw=list(pose(2995)), all_six_torque_off=True,
                  register_writes_sent=0, motion_commands_sent=0)
    # The measured pose is a valid wake seed. It cannot certify a return or release.
    assert measured_park_alignment(report, cal).raw == tuple(changed)
    assert not list(clear_elbow_goals(route, cal, changed))


@pytest.mark.parametrize("actual,goal", [(3016, 2995), (3000, 2980)])
@pytest.mark.parametrize("seat", [3050, 3051, 3052])
@pytest.mark.parametrize("fault", ["", "stuck", "still_loaded", "missing", "short", "expired"])
def test_gravity_and_unloading(actual, goal, seat, fault):
    park = SensorlessPark(REST, goal, 3048, MODEL)
    first_goal = goal
    lag = actual - goal
    for index in range(200):
        stop = 3037 if fault == "short" else seat
        if fault != "stuck":
            actual = min(stop, goal + lag)
        effort = 10 if fault == "still_loaded" else (actual - goal) // 2
        data = reading(actual, effort)
        if fault == "missing":
            data.pop("current_raw")
        new = park.update(index * .05, .5 if fault == "expired" else 18 - index * .05,
                          pose(actual), data)
        if park.phase in ("unverified", "settled"):
            break
        assert goal <= new <= min(goal + 1, actual, 3048)
        goal = new
    if fault:
        assert park.phase == "unverified"
        if fault in ("expired", "missing"):
            assert index == 0
    else:
        assert park.phase == "settled" and actual == seat and goal == 3048
        assert index * .05 >= (3048 - first_goal) * .1 + 1


def test_no_stationary_shortcut_or_stale_progress():
    for altered in [pose(3015), pose(3025), (2087, 944, 3016, 914, 1195, 2031)]:
        park = SensorlessPark(REST, 2995, 3048, MODEL)
        assert park.update(0, 15, pose(3016), reading(3016, 10)) == 2995
        assert park.update(.05, 14, altered, reading(altered[2], 10)) == 2995
        assert park.phase == "unverified"
    for t in (.0, .2):
        park = SensorlessPark(REST, 2995, 3048, MODEL)
        park.update(0, 15, pose(3016), reading(3016, 10))
        assert park.update(t, 14, pose(3016), reading(3016, 10)) == 2995
        assert park.phase == "unverified"


def gravity_fixture(monkeypatch, rest, retained, *, stuck=False, loaded=False):
    """Synthetic: 20 counts of gravity lag, then a rigid seat at the measured fold."""
    from test_goal_first_replay import fixture
    from sim2claw.scene import ROBOT_JOINTS

    gateway, bus, follower, clock = fixture(monkeypatch, rest, retained)
    bus.goal_write_energizes = ROBOT_JOINTS
    send = follower.send_action
    block = bus.read_block
    joint = "elbow_flex"

    def follow(action):
        result = send(action)
        goal = bus.state["Goal_Position"][joint]
        ceiling = 3037 if stuck and goal < rest[2] else rest[2]
        bus.state["Present_Position"][joint] = min(ceiling, goal + 20)
        return result

    def diagnostic(port, motor, address, size):
        data, *_ = block(port, motor, address, size)
        if motor != 3 or not bus.state["Torque_Enable"][joint]:
            return data, 0, 0
        effort = abs(bus.state["Present_Position"][joint] - bus.state["Goal_Position"][joint])
        data[4] = 20 if loaded else effort
        data[13] = data[4] // 2
        return data, 0, 0

    follower.send_action = follow
    bus.packet_handler.readTxRx = diagnostic
    return gateway, bus, follower, clock


@pytest.mark.parametrize("case", [
    "park", "loaded", "no_profile", "capture", "slow_capture", "bad_capture",
    "stop", "lost", "drift", "shift", "shift_and_mismatch",
])
def test_pendant_park_session(tmp_path, monkeypatch, case):
    import contextlib
    import json
    import numpy as np
    from test_digital_follower import all_off
    from test_pendant_executor import _until, _wait_terminal
    from sim2claw.pendant_executor import PendantExecutorError, PendantPhysicalExecutor
    from sim2claw.physical_sim_replay import physical_values_to_sim
    from sim2claw.robot_bench import ParkAlignment

    old = pose(2995)
    gateway, bus, follower, clock = gravity_fixture(monkeypatch, REST, old, loaded=case == "loaded")
    faults = {"drift": 35, "shift": 2, "shift_and_mismatch": 4}
    bus.release_travel[2] = faults.get(case, 0)
    capture = case.endswith("capture")
    diagnostics = []
    read = gateway.read_motor_diagnostic_block

    def diagnostic(joint):
        if ex.snapshot()["phase"] in ("checking_hold", "position_hold"):
            diagnostics.append((len(bus.log), len(follower.commands)))
            if case == "slow_capture":
                clock.sleep(.11)
            if case == "bad_capture":
                bus.packet_handler.readTxRx = lambda *_: ([], 1, 0)
        return read(joint)

    gateway.read_motor_diagnostic_block = diagnostic
    ex = PendantPhysicalExecutor(tmp_path, gateway_factory=lambda: gateway,
                                 exclusive_lock_factory=contextlib.nullcontext,
                                 readiness=lambda token: token == "sim", clock=clock,
                                 capture_hold_effort=capture)
    assert ex.snapshot()["capture_hold_effort"] == capture
    if case != "no_profile" and not capture:
        ex.unloaded_elbow = MODEL
    kin = ex._get_kinematics()
    q = physical_values_to_sim(raw_to_units(load_calibration(), REST), kin.joint_ranges[-1])
    target = np.array(q)
    target[2] -= np.deg2rad(5)
    plan = kin.plan_trajectory(start_joints_rad=q, target_joints_rad=target,
                               position_jog=True, speed_percent=25)
    owner = "simulated-supervised-press"
    request = dict(preview_start_joints_rad=list(q), target_joints_rad=target.tolist(),
                   speed_percent=25, position_jog=True, gesture_id=owner, live_session_id="sim",
                   confirm_park_alignment_id="measurement", plan_sha256=plan["plan_sha256"],
                   motion_sha256=plan["motion_sha256"])
    seq = 0
    intent = "move"
    hold_start = None

    def beat():
        nonlocal seq
        seq += 1
        ex.heartbeat(ex.session_id, owner, seq, ex.snapshot()["ready_token"], jog_intent=intent)

    def sleep(dt):
        nonlocal intent, hold_start
        clock.sleep(dt)
        snap = ex.snapshot()
        if snap["state"] == "releasing":
            return
        if snap["step_index"] >= 26 and intent == "move":
            intent = "hold"
        if snap["phase"] == "position_hold" and intent == "hold":
            if case == "capture":
                if hold_start is None:
                    hold_start = clock()
                if clock() - hold_start < 1.5:
                    beat()
                    return
            intent = "park"
            if case in ("no_profile", "capture"):
                assert not snap["park_reference_configured"] and not snap["park_available"]
                with pytest.raises(PendantExecutorError, match="intent"):
                    beat()
                ex.release()
                return
        if snap["park_phase"] == "unverified":
            assert case == "loaded" and not all_off(bus)
            ex.release()
            return
        if snap["park_phase"] == "unloading" and case in ("stop", "lost"):
            if case == "stop":
                ex.emergency_stop()
            return
        beat()

    gateway.sleep = ex.sleep = sleep
    ex.start_move(request, alignment=ParkAlignment(REST, old))
    beat()
    _until(lambda: ex.snapshot()["ready_token"] or not ex.is_active())
    assert ex.snapshot()["ready_token"], ex.snapshot()["error"]
    beat()
    final = _wait_terminal(ex)
    assert all_off(bus)
    assert final["stop_reason"] == {
        "park": "parked", "drift": "release_verification_failed", "shift": "release_verification_failed",
        "capture": "deadman_released", "no_profile": "deadman_released", "loaded": "deadman_released", "stop": "operator_estop",
        "lost": "deadman_heartbeat_timeout", "shift_and_mismatch": "release_verification_failed",
        "bad_capture": "execution_error", "slow_capture": "stale_or_invalid_feedback",
    }[case], final
    assert final["restart_blocked"] == (case in faults)
    receipt = json.loads((tmp_path / final["receipt_path"]).read_text())
    assert receipt["proof_class"] == "fake_gateway_move"
    assert not final["target_reached"]
    if case in ("slow_capture", "bad_capture"):
        assert len(diagnostics) == 1 and not receipt["hold_observations"]
        message = "stale_or_invalid_feedback" if case == "slow_capture" else "diagnostic reply"
        assert message in final["error"]
    if case in ("capture", "no_profile"):
        rows = receipt["hold_observations"]
        assert rows and receipt["park_steps"] == 0 and ex.unloaded_elbow is None
        assert receipt["capture_hold_effort"] == (case == "capture")
        if case == "no_profile":
            assert not diagnostics and all("elbow" not in row for row in rows)
        else:
            assert len(diagnostics) == len(rows) >= 25
            assert len(set(diagnostics)) == 1  # no goal or register writes between samples
            record = json.loads((tmp_path / final["movement_record_path"]).read_text())
            for row, saved in zip(rows, record["actual"]["hold_observations"], strict=True):
                diag = row["elbow"]
                assert row["lifted"] and "park_phase" not in row
                assert row["raw"][2] == diag["position_raw"]
                assert row["read_started_monotonic"] <= diag["started_monotonic"] <= (
                    diag["completed_monotonic"]) <= row["read_completed_monotonic"]
                for key in ("position_raw", "load_raw", "current_raw"):
                    assert type(diag[key]) is int
                    assert saved["motor_diagnostics"]["elbow_flex"][key] == diag[key]
    if case == "park":
        assert final["release_verified"] and final["park_phase"] == "settled"
        assert len(receipt["release_report"]["after"]) == 121
        assert receipt["release_report"]["retained_goal_raw"] == list(pose(3048))
        assert [r["raw"] for r in receipt["release_report"]["after"]] == [list(REST)] * 121
        assert receipt["hold_observations"][0]["actual"][2] < raw_to_units(load_calibration(), REST)[2] - 1


@pytest.mark.parametrize("fault", ["slip", "quiet_arrival", "wrong_position", "status", "moving"])
def test_evidence_must_follow_the_final_position(fault):
    park = SensorlessPark(REST, 2995, 3048, MODEL)
    elbow = 3016
    for i in range(180):
        if fault == "slip" and i >= 122:
            elbow = 3051
        data = reading(elbow, (elbow - park.goal) // 2)
        if elbow >= 3050:
            if fault == "quiet_arrival":
                data.update(current_raw=0, load_raw=0)
            elif fault == "wrong_position":
                data["position_raw"] -= 1
            elif fault == "moving":
                data["moving"] = 1
            elif fault == "status":
                data["status"] = 4
        goal = park.update(i * .05, 18 - i * .05, pose(elbow), data)
        elbow = min(3050, goal + 21)
    assert park.phase == "unverified"


@pytest.mark.parametrize("setting", [None, "0", "on", "1"])
def test_hold_diagnostics_require_explicit_local_opt_in(tmp_path, monkeypatch, setting):
    """No sockets, serial connections or camera services in this wiring test."""
    from unittest.mock import Mock
    from sim2claw import studio_server as studio

    key = "SIM2CLAW_PENDANT_HOLD_DIAGNOSTICS"
    if setting is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, setting)
    monkeypatch.setattr(studio.ThreadingHTTPServer, "__init__", lambda *args: None)
    for service in ("TeleopRecordingManager", "LiveWorkspaceService", "TaskOrchestratorService"):
        monkeypatch.setattr(studio, service, Mock())
    monkeypatch.setattr(studio, "bench_starts", lambda _: [])
    address = ("127.0.0.1", 0)
    assert studio.StudioServer(address, tmp_path).pendant_executor is None
    with pytest.raises(ValueError, match="loopback"):
        studio.StudioServer(address, tmp_path, enable_physical_pendant=True, read_only=True)
    executor = studio.StudioServer(address, tmp_path, enable_physical_pendant=True).pendant_executor
    state = executor.snapshot()
    assert state["capture_hold_effort"] == (setting == "1")
    assert not state["park_reference_configured"] and not state["physical_authority"]
    assert executor.unloaded_elbow is None and not executor.is_active()
