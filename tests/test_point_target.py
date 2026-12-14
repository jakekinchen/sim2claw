"""No device access. Check the point benchmark against synthetic observations."""

import numpy as np
import pytest

from tools.benchmark_point_target import measure, validate


def test_entire_window_must_hit_original_point():
    rows = np.zeros((6, 3))
    rows[1] = [0, 3, 0]
    assert measure(rows, [0, 0, 0])["within_limit"]
    rows[1, 0] = 1
    result = measure(rows, [0, 0, 0])
    assert result["final_mm"] == 0 and not result["within_limit"]


def test_invalid_window_is_not_scored():
    with pytest.raises(ValueError):
        measure(np.zeros((5, 3)), [0, 0, 0])
    with pytest.raises(ValueError):
        measure(np.full((6, 3), np.nan), [0, 0, 0])


def test_preview_cannot_substitute_a_reachable_point_or_stop_early():
    row = dict(name="x", start=[0, 0, 0], target=[8, 0, 0], end=[8, 0, 0], disabled=False,
               request=dict(start_joints_rad=[0]*6, target_tcp_xyz_m=[.008, 0, 0],
                            speed_percent=50, use_feedforward=False),
               plan=dict(execution_authorized=False, ok=True, trajectory_validated=True,
                         start_joints_rad=[0]*6, requested_tcp_xyz_m=[.008, 0, 0]))
    validate(row)
    with pytest.raises(ValueError):
        validate(dict(row, end=[3.8, 0, 0]))
    with pytest.raises(ValueError):
        validate(dict(row, plan=dict(row["plan"], requested_tcp_xyz_m=[.004, 0, 0])))
    row.update(name="outside", disabled=True, end=row["start"])
    with pytest.raises(ValueError):
        validate(row)
    row["plan"]["ok"] = False
    validate(row)


def test_executor_requires_stable_cartesian_hold(tmp_path):
    from test_pendant_executor import _owned_drag
    from sim2claw.pendant_executor import PendantExecutorError

    ex, gateway, _, payload, xyz = _owned_drag(tmp_path)
    goal = gateway.start_phys.copy()
    ex.clock = lambda: 1.0
    ex._last_feedback_s = ex.last_heartbeat_s = 1.0
    ex._live_session = payload["live_session_id"]
    ex._requested = xyz.tolist()
    ex._trace = [dict(t=i*.05, desired=goal.tolist(), actual=goal.tolist()) for i in range(6)]
    ex._verify_endpoint(goal, goal)
    assert ex.snapshot()["hold_peak_mm"] < .01
    ex._trace[1]["actual"][0] += 2
    with pytest.raises(PendantExecutorError, match="endpoint_unverified"):
        ex._verify_endpoint(goal, goal)
    assert ex.snapshot()["hold_peak_mm"] > 3
    assert ex.snapshot()["requested_error_mm"] < .01
    ex._trace.pop(1)
    with pytest.raises(PendantExecutorError, match="endpoint_unverified"):
        ex._verify_endpoint(goal, goal)
