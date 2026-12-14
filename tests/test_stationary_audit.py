"""Pure fixture tests for terminal park and saved camera replay."""
import numpy as np
import pytest
from test_robot_bench import SAMPLE_CAL

from sim2claw.bench_closed_loop import assess_park_hold
from sim2claw.robot_bench import raw_to_units
from tools.audit_stationary_video import displacement, features, index_times


@pytest.mark.parametrize("fault", [
    None, "partial", "too_short", "stale", "duplicate", "reopen", "bad_goal",
    "last_read_slip", "moving", "invalid", "missed", "interrupted",
])
def test_park_window(fault):
    raw = [2079, 954, 2984, 980, 1191, 2056]
    target = raw_to_units(SAMPLE_CAL, raw).tolist()
    release = {"before": {"raw": raw}, "release_call_started": 1.30}
    rows = [dict(phase="park_rest_hold", host_monotonic_s=1+.05*i,
                 desired_deg=target.copy(), measured_deg=target.copy()) for i in range(6)]
    if fault == "partial":
        rows.pop(0)
    elif fault == "too_short":
        rows[0]["host_monotonic_s"] += .01
    elif fault == "stale":
        release["release_call_started"] += 1
    elif fault == "duplicate":
        rows[3]["host_monotonic_s"] = rows[2]["host_monotonic_s"]
    elif fault == "reopen":
        rows[-1]["phase"] = "retry_reopen_a0"
    elif fault == "bad_goal":
        rows[2]["desired_deg"][2] += 1
    elif fault == "last_read_slip":
        raw[2] += 7
    elif fault == "moving":
        rows[0]["measured_deg"][2] += .8
    elif fault == "invalid":
        rows[0]["measured_deg"][1] = float("nan")
    elif fault == "missed":
        target[2] += 1.1
        for row in rows:
            row["desired_deg"] = target.copy()
    elif fault == "interrupted":
        release = None
    result = assess_park_hold(rows, target, release, SAMPLE_CAL)
    assert result["verified"] is (fault is None)
    assert bool(result["issue"]) is (fault is not None)


def test_camera_clock_fallback_and_lag():
    rows = [dict(frame=i, host_monotonic_s=1+.04*i) for i in range(4)]
    assert index_times(rows)[1:] == ("host_only", None)
    rows[0]["source_pts_s"] = .93
    with pytest.raises(ValueError):
        index_times(rows)
    for i, row in enumerate(rows):
        row["source_pts_s"] = .93+.04*i
    times, name, lag = index_times(rows)
    assert name == "source_pts" and times[0] == .93
    np.testing.assert_allclose(lag, .07)
    rows[2]["frame"] = 1
    with pytest.raises(ValueError):
        index_times(rows)


def test_optical_control_detects_translation_and_missing_texture():
    rng = np.random.default_rng(127)
    image = rng.integers(0, 256, size=(612, 1080), dtype=np.uint8)
    box = [125, 40, 55, 55]
    points = features(image, box)
    shift = np.roll(image, (2, -3), axis=(0, 1))
    np.testing.assert_allclose(displacement(image, shift, points), [-3, 2], atol=.15)
    blank = np.zeros_like(image)
    assert displacement(blank, blank, features(blank, box)) is None
