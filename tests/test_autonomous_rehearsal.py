"""Offline regression checks. Never open a physical device."""

import copy

import numpy as np
import pytest

from sim2claw.autonomous_rehearsal import hold_result, prepare
from sim2claw.scene import ROBOT_JOINTS
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE
from tools.benchmark_autonomous import baseline


def test_original_point_and_full_hold_required():
    end = np.zeros((6, 3))
    q = np.zeros(6)
    end[0, 2] = 3
    assert hold_result(end, [0]*3, q, q)["verified"]
    assert not hold_result(end, [0,0,-.01], q, q)["verified"]
    assert not hold_result(end, [0]*3, q, np.array([0,0,1.1,0,0,0]))["verified"]
    assert not hold_result(end, [0]*3, q, np.array([0,0,0,0,0,2.1]))["verified"]
    with pytest.raises(ValueError):
        hold_result(end[1:], [0]*3, q, q)
    end[0, 1] = np.nan
    with pytest.raises(ValueError):
        hold_result(end, [0]*3, q, q)


@pytest.mark.parametrize("bad", [[], [[0]*3]*13, [[np.nan,0,1]], [[0,1]], [[1,2,3,4]]])
def test_reject_invalid_targets_before_model_access(bad):
    with pytest.raises(ValueError):
        prepare(None, [0]*6, bad)


def test_movement_or_goal_change_invalidates_baseline():
    row = dict(proof_class="physical_read_only", profile_sha256=RECALIBRATED_FOLLOWER_PROFILE,
               port="fixture", joints=list(ROBOT_JOINTS), raw=[2000]*6,
               retained_goal_raw=[1999]*6, torque=[0]*6, all_six_torque_off=True,
               register_writes_sent=0, motion_commands_sent=0)
    samples = [[i, copy.deepcopy(row)] for i in range(4)]
    assert baseline(samples) == row
    for key in ["raw", "retained_goal_raw", "torque"]:
        invalid = copy.deepcopy(samples)
        invalid[2][1][key][2] += 1
        with pytest.raises(ValueError):
            baseline(invalid)
    samples[2][0] = 1
    with pytest.raises(ValueError):
        baseline(samples)


@pytest.fixture(scope="module")
def simulation():
    import json
    from sim2claw.pendant_studio import PendantKinematicsService
    from tools.benchmark_autonomous import DEFAULT_SYSID_V2_MODEL, MODEL, sha

    if not DEFAULT_SYSID_V2_MODEL.is_file():
        pytest.skip("Local fitted plant unavailable")
    assert sha(DEFAULT_SYSID_V2_MODEL) == MODEL
    svc = PendantKinematicsService()
    q = [-.48351648, -101.40659341, 93.93406593, -96.08791209, -75.12087912, 2.23880597]
    plan = prepare(svc, q, [[8,0,0], [0,0,0]], depart=True, hold_s=2.15)
    return svc, plan, json.loads(DEFAULT_SYSID_V2_MODEL.read_text())


def test_continuous_sequence_and_return(simulation):
    from sim2claw.autonomous_rehearsal import Scenario, rehearse

    svc, plan, model = simulation
    result = rehearse(svc, plan, model, Scenario("nominal"), settle_gain=.7)
    assert result["passed"] and not result["hardware_authority"] and not result["release_evaluated"]
    assert result["steps"] == len(plan["compiled"]["q_des"]) - 1
    phases = result["phases"]
    assert [p["label"] for p in phases] == ["ready", "target-1", "target-2"]
    assert all(p["verified"] and p["peak_mm"] <= 3 for p in phases)
    np.testing.assert_allclose(phases[0]["requested_mm"], phases[-1]["requested_mm"])


def test_lost_feedback_stops_before_first_command(simulation):
    from sim2claw.autonomous_rehearsal import Scenario, rehearse

    result = rehearse(*simulation, Scenario("stale", feedback_age_ms=101))
    assert not result["passed"] and result["steps"] == 0 and not result["phases"]
    assert result["reason"] == "Stale observation"


def test_failed_waypoint_stops_without_starting_next(simulation):
    from sim2claw.autonomous_rehearsal import Scenario, rehearse

    svc, plan, model = simulation
    changed = copy.deepcopy(plan)
    changed["goals"][1][1] += 12
    result = rehearse(svc, changed, model, Scenario("miss"), settle_gain=.7)
    assert not result["passed"]
    assert result["reason"] == "Unverified hold at target-1"
    assert result["steps"] == plan["compiled"]["phase_spans"][1]["end_idx"]
    assert len(result["phases"]) == 2


def test_unlimited_hold_and_unreachable_target_rejected(simulation):
    svc, plan, _ = simulation
    start = plan["compiled"]["q_des"][0]
    with pytest.raises(ValueError):
        prepare(svc, start, [[0,0,500]], depart=True)
    with pytest.raises(ValueError):
        prepare(svc, start, [[0,0,0]], hold_s=3.01)


def test_return_cycle_verifies_exact_park_under_strict_clearance(simulation):
    from sim2claw.autonomous_rehearsal import Scenario, rehearse
    from tools.benchmark_park_cycle import handoff

    svc, _, model = simulation
    q = np.array([-.21978022, -100.87912088, 87.6043956, -95.64835165, -75.56043956, 2.03527815])
    with pytest.raises(ValueError, match="strict clearance"):
        prepare(svc, q, [[0,0,8]], park_cycle=True, depart=True)
    plan = prepare(svc, q, [[0,0,8]], park_cycle=True, hold_s=2.15)
    assert not plan["depart"]
    np.testing.assert_allclose(plan["compiled"]["q_des"][-1], q, rtol=0, atol=1e-8)
    r = rehearse(svc, plan, model, Scenario("stress", 10, 1.2, encoder_grid=True), settle_gain=.7)
    assert r["passed"] and r["duration_s"] <= 20
    assert not r["release_evaluated"] and not r["hardware_authority"]
    assert [p["label"] for p in r["phases"]] == ["stage", "target-1", "park"]
    end = r["phases"][-1]
    scale = np.array([4095/360]*5 + [14.74])
    assert handoff(end, q, scale)["peak_counts"] <= 6
    end["park_hold"][0][1][2] += 2
    assert handoff(end, q, scale)["peak_counts"] > 6
    end["park_hold"].pop()
    with pytest.raises(ValueError):
        handoff(end, q, scale)


def test_measured_departure_separates_history_and_park(simulation):
    from sim2claw.autonomous_rehearsal import Scenario, rehearse

    svc, previous, model = simulation
    measured = previous["compiled"]["q_des"][0]
    park = np.array([-.21978022, -100.87912088, 87.6043956, -95.64835165, -75.56043956, 2.03527815])
    with pytest.raises(ValueError, match="clearance"):
        prepare(svc, measured, [[0,0,8]], park_cycle=True, depart=True, separate_park=measured)
    plan = prepare(svc, measured, [[0,0,8]], park_cycle=True, depart=True,
                   separate_park=park, hold_s=2.15)
    np.testing.assert_allclose(plan["compiled"]["q_des"][0], measured)
    np.testing.assert_allclose(plan["compiled"]["q_des"][-1], park, atol=1e-8)
    nominal = Scenario("nominal")
    ok = rehearse(svc, plan, model, nominal, initial_command_phys=measured, settle_gain=.7)
    assert ok["passed"] and ok["hold_ms"] == 1000
    assert not ok["hardware_authority"] and not ok["release_evaluated"]
    pending = rehearse(svc, plan, model, nominal, initial_command_phys=park, settle_gain=.7)
    assert not pending["passed"] and pending["steps"] == 0 and not pending["phases"]
    assert pending["hold_peak_mm"] > 3 and pending["hold_ms"] < 1000


def test_retained_start_preserves_separate_position_and_command(simulation):
    from sim2claw.autonomous_rehearsal import Scenario, rehearse
    from sim2claw.teleop_recording import _calibration_paths

    service, _, model = simulation
    path = _calibration_paths()["follower"]
    if not path.exists():
        pytest.skip("Measured calibration unavailable")
    profile = path.read_bytes()
    sample = dict(raw=[2079, 954, 2984, 980, 1182, 2056],
                  retained_goal_raw=[2082, 960, 2979, 985, 1188, 2053],
                  torque=[0]*6, all_six_torque_off=True, profile_sha256=RECALIBRATED_FOLLOWER_PROFILE)
    origin = np.array([-.21978022, -100.87912088, 87.6043956, -95.64835165, -75.56043956, 2.03527815])
    plan = prepare(service, origin, [[0, 0, 8]], park_cycle=True, hold_s=2.15)
    def simulate(row, **kwargs):
        return rehearse(service, plan, model, Scenario("nominal"), settle_gain=.7,
                        retained_start=row, calibration_bytes=profile, **kwargs)
    result = simulate(sample)
    assert result["passed"] and result["hold_ms"] == 1000 and not result["hardware_authority"]
    assert result["measured_start"][2] - result["retained_command"][2] == pytest.approx(5*360/4095)
    with pytest.raises(ValueError, match="no command override"):
        simulate(sample, initial_command_phys=origin)
    with pytest.raises(ValueError, match="72 counts"):
        simulate(dict(sample, raw=[2079,954,3051,980,1193,2056]))
    with pytest.raises(ValueError, match="origin differs"):
        simulate(dict(sample, retained_goal_raw=[2082,960,2980,985,1188,2053]))


def test_observed_release_stress_catches_recovered_slip():
    from tools.benchmark_retained_restart import replay_release

    def row(i):
        return dict(read_completed=i*.03, raw=[2000]*6, torque=[0]*6)
    trace = dict(before=row(0), release_call_started=.001, release_call_completed=.002,
                 after=[row(i) for i in range(1,41)], errors=[], all_off_sampled=True)
    def replay():
        return replay_release(trace, [1800]*6, [1800]*6)
    assert not replay()["drift_over_limit"]
    trace["after"][24]["raw"][2] += 66
    assert replay()["drift_over_limit"] and replay()["alignment_issue"] is None
    trace["after"][-1]["raw"][2] += 66
    assert "66 counts" in replay()["alignment_issue"]
    trace["after"][3]["read_completed"] = .9
    with pytest.raises(ValueError, match="timing"):
        replay()
    trace["after"][3] = row(4)
    trace["after"][12]["torque"][2] = 1
    with pytest.raises(ValueError, match="drive"):
        replay()
