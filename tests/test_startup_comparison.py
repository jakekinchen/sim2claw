"""Compare reported quantities without changing what the gateway accepts."""

import json
from hashlib import sha256

import numpy as np
import pytest

from sim2claw import digital_follower as follower, robot_bench, sync_route
from sim2claw.release_evidence import startup_assessment
from test_digital_follower import probes
from test_goal_first_replay import FOLD, RETAINED
from test_robot_bench import SAMPLE_CAL


def test_feedback_is_separate_from_command_and_never_grants_alignment():
    data = probes(FOLD, RETAINED, [0] * 6)
    for probe in data["probes"]:
        telemetry = probe["registers"]["present_telemetry"]["data"]
        telemetry[11:13] = telemetry[:2]
    report = follower.read_follower_passive("fixture", inspect=lambda *_a, **_kw: data)
    assert report["raw"] == report["goal_feedback_raw"] == list(FOLD)
    assert report["retained_goal_raw"] == list(RETAINED)
    result = startup_assessment(report)
    assert result["state"] == "goal_mismatch"
    assert result["measured_minus_goal_counts"]["elbow_flex"] == 72
    assert result["hardware_authority"] is False
    # A short legacy capture cannot supply an entire feedback bank.
    del data["probes"][2]["registers"]["present_telemetry"]["data"][11:]
    partial = follower.read_follower_passive("fixture", inspect=lambda *_a, **_kw: data)
    assert partial["goal_feedback_raw"] is None
    assert startup_assessment(partial) == result


@pytest.mark.parametrize("raw, expected", [
    (FOLD, 4.50247745),
    ((2046, 1057, 3068, 1171, 1312, 2140), 3.39887818),
])
def test_box_crosscheck_is_independent_of_distance_query(monkeypatch, raw, expected):
    q = follower.normalize_raw(SAMPLE_CAL, raw)
    route = sync_route.SyncRoute(sync_route.RECALIBRATED_FOLLOWER_PROFILE)
    original = route.data.qpos.copy()
    before = route.housing_clearance_report(q)
    assert before["independent_box_gap_bounds_mm"] == pytest.approx([expected] * 2, abs=1e-6)
    if raw == FOLD:
        assert before["collision_shape_gap_disputed"] is False
        assert before["same_profile_margin_mm"] == pytest.approx(-1.09173233, abs=1e-6)
    # Reproduce a degenerate zero regardless of MuJoCo build.
    monkeypatch.setattr(route, "_housing_gap_m", lambda _: 0.)
    after = route.housing_clearance_report(q)
    assert after["independent_box_gap_bounds_mm"] == before["independent_box_gap_bounds_mm"]
    assert after["collision_shape_gap_disputed"] is True
    assert after["physical_gap_mm"] is None and after["hardware_authority"] is False
    np.testing.assert_array_equal(route.data.qpos, original)
    with pytest.raises(ValueError, match="clearance"):
        route.check_power_transition(q, q, lambda: None)


def test_dashboard_names_both_the_reference_and_the_requirement(tmp_path, monkeypatch):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(SAMPLE_CAL))
    profile = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(sync_route, "RECALIBRATED_FOLLOWER_PROFILE", profile)
    report = dict(raw=list(FOLD), retained_goal_raw=list(RETAINED), torque=[0]*6, all_six_torque_off=True)
    preview = follower.preview_power_transition(report, profile, path)
    assert preview["alignment"]["outside_tolerance"] == ["elbow_flex"]
    message = robot_bench._housing_summary(preview)
    assert "4.502 gap - 3.416 reference - 2.00 minimum" in message
    assert "passed" in message and "unmeasured" in message
