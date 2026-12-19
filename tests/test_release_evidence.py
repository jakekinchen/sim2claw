"""Synthetic release regressions. All observations are generated in memory."""

import pytest
from release_fixture import stationary_release
from test_pendant_executor import _owned_drag, _wait_terminal
from test_pendant_follow import _arm

from sim2claw.release_evidence import release_issue, release_offsets


def test_endpoint_offset_is_separate_from_release_travel():
    report = stationary_release()
    report["retained_goal_raw"][-1] -= 8
    after = dict(raw=[2048] * 6, retained_goal_raw=report["retained_goal_raw"].copy(),
                 torque=[0] * 6, all_six_torque_off=True)
    offsets = release_offsets(report, after)
    assert offsets["pre_disable_minus_retained_counts"] == [0] * 5 + [8]
    assert offsets["independent_minus_pre_disable_counts"] == [0] * 6
    assert "gripper differs" in release_issue(report, after)
    after["raw"][-1] -= 2
    offsets = release_offsets(report, after)
    assert offsets["independent_minus_pre_disable_counts"][-1] == -2
    assert offsets["independent_minus_retained_counts"][-1] == 6
    after["retained_goal_raw"][-1] += 1
    assert release_offsets(report, after) is None
    assert release_offsets(report, None) is None
    assert release_offsets(None, after) is None


def test_stationary_release_can_still_block_restart():
    report = stationary_release()
    report["retained_goal_raw"][2] -= 6
    assert release_issue(report) is None
    check = dict(raw=[2048]*6, torque=[0]*6, all_six_torque_off=True,
                 retained_goal_raw=report["retained_goal_raw"].copy())
    assert release_issue(report, check) is None
    check["raw"][2] += 1
    assert "7 counts" in release_issue(report, check)
    check["retained_goal_raw"][2] += 1
    assert "changed" in release_issue(report, check)
    report["retained_goal_raw"][2] -= 66
    assert "72 counts" in release_issue(report)
    report["retained_goal_raw"][2] = False
    assert "Incomplete" in release_issue(report)
    del report["retained_goal_raw"]
    assert "Incomplete" in release_issue(report)
    assert release_issue(report, historical=True) is None


@pytest.mark.parametrize(
    "fault", ["short", "stale", "gap", "disable_gap", "invalid", "torque", "late_drift"]
)
def test_missing_or_contradictory_release_evidence(fault):
    report = stationary_release()
    assert release_issue(report) is None
    rows = report["after"]
    if fault == "short":
        rows.pop()
    elif fault == "stale":
        rows[100]["read_completed"] = rows[99]["read_completed"]
    elif fault == "gap":
        for row in rows[60:]:
            row["read_completed"] += 0.2
    elif fault == "disable_gap":
        report["before"]["read_completed"] -= 0.25
    elif fault == "invalid":
        rows[5]["raw"][3] = False
    elif fault == "torque":
        rows[50]["torque"][2] = 1
    else:
        rows[110]["raw"][2] += 66
    assert release_issue(report)


def test_historical_review_cannot_qualify_a_new_session():
    report = stationary_release()
    report["after"] = report["after"][:40]
    assert release_issue(report, historical=True)
    del report["expected_samples"]
    assert release_issue(report)
    assert release_issue(report, historical=True) is None
    report["after"][33]["raw"][2] += 66
    assert "elbow_flex moved 66" in release_issue(report, historical=True)


def test_live_drag_rejects_torque_off_with_delayed_shift(tmp_path):
    executor, gateway, _, payload, _ = _owned_drag(tmp_path)

    def release():
        gateway.connected = False
        report = stationary_release()
        report["after"][33]["raw"][2] += 66
        return report

    gateway.release_with_trace = release
    credentials = _arm(executor, payload)
    executor.release(credentials["session_id"])
    final = _wait_terminal(executor)
    assert final["release_verified"] is False
    assert final["state"] == "error"
    assert final["stop_reason"] == "release_verification_failed"
    assert "elbow_flex moved 66" in final["error"]


def test_drag_keeps_ownership_until_release_finishes(tmp_path):
    import threading

    executor, gateway, _, payload, _ = _owned_drag(tmp_path)
    ownership = threading.Lock()
    executor.exclusive_lock_factory = lambda: ownership
    original = gateway.release_with_trace

    def release():
        assert ownership.locked()
        return original()

    gateway.release_with_trace = release
    credentials = _arm(executor, payload)
    executor.release(credentials["session_id"])
    assert _wait_terminal(executor)["release_verified"] is True
    assert not ownership.locked()


def test_shutdown_waits_for_release_and_reports_stuck_worker(tmp_path):
    from sim2claw.pendant_executor import PendantExecutorError
    from sim2claw.release_evidence import MAX_GAP_S, RELEASE_SAMPLES

    class Stuck:
        def is_alive(self):
            return True

        def join(self, timeout):
            assert timeout > MAX_GAP_S * RELEASE_SAMPLES

    executor, *_ = _owned_drag(tmp_path)
    executor.thread = Stuck()
    with pytest.raises(PendantExecutorError, match="Shutdown timed out"):
        executor.shutdown()


@pytest.mark.parametrize("offset,state", [(0,"exact_match"), (-6,"within_tolerance"),
                                          (7,"goal_mismatch"), (72,"goal_mismatch")])
def test_startup_evidence_is_diagnostic_only(offset, state):
    from sim2claw.release_evidence import startup_assessment

    report = dict(raw=[2048]*6, torque=[0]*6, all_six_torque_off=True, retained_goal_raw=[2048]*6)
    report["raw"][2] += offset
    result = startup_assessment(report)
    assert result["state"] == state and result["hardware_authority"] is False
    assert result["measured_minus_goal_counts"]["elbow_flex"] == offset
    assert bool(result["issue"]) == (abs(offset) > 6)
    for bad in (dict(raw=[False]*6), dict(retained_goal_raw=[2048]*5), dict(torque=[False]*6),
                dict(torque=[1]*6), dict(register_writes_sent=1), dict(all_six_torque_off=1)):
        assert startup_assessment({**report, **bad})["issue"]


def test_parked_restart_separates_torque_and_drift_from_stored_target():
    from sim2claw.release_evidence import release_stability_issue, stable_goal_mismatch

    report = stationary_release()
    report["retained_goal_raw"][2] -= 22
    assert release_stability_issue(report) is None
    assert stable_goal_mismatch(report)
    assert "22 counts" in release_issue(report)
    report["after"][40]["raw"][2] += 7
    assert release_stability_issue(report) == release_issue(report)
    assert "moved" in release_issue(report)
    assert not stable_goal_mismatch(report)
    report["after"][40]["torque"][0] = 1
    assert "could not be verified" in release_stability_issue(report)


def test_settling_requires_complete_final_dwell_and_no_prior_excursion():
    from sim2claw.pendant_park import park_settling

    release = stationary_release()
    for row in release["after"][-41:]:
        row["raw"][2] += 1
    state = park_settling(release)
    assert state["quiet_s"] == 1 and state["travel_counts"] == [0, 0, 1, 0, 0, 0]
    assert state["settled_raw"][2] == 2049 and not state["hardware_authority"]
    release["after"][-41]["raw"][3] += 1
    assert release_issue(release) is None
    assert park_settling(release)["settled_raw"] is None
    assert "still changing" in park_settling(release)["issue"]
    release["after"][-41]["raw"][3] -= 1
    release["after"][3]["raw"][2] -= 35
    assert "35 counts" in park_settling(release)["issue"]
    release["after"].pop()
    assert park_settling(release)["settled_raw"] is None
