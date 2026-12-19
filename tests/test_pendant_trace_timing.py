"""Deterministic receipt checks with a synthetic clock and in-memory gateway."""

import contextlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_pendant_executor import _FakeGateway

from sim2claw.pendant_executor import PendantPhysicalExecutor


@pytest.mark.parametrize("timestamped", [False, True])
def test_drag_decisions_survive_new_intents_during_io(tmp_path, timestamped):
    now = 10.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    def project_drag(current_joints_rad, target_tcp_xyz_m, **kwargs):
        joints = current_joints_rad.copy()
        joints[0] = target_tcp_xyz_m[0]
        return {
            "blocked": False,
            "joints_rad": joints,
            "tcp_xyz_mm": None,
            "limited": False,
            "constraint": None,
        }

    gw = _FakeGateway(np.array([0, 0, 0, 0, 0, 50.0]))
    route = SimpleNamespace(
        check=lambda *args: None, check_observation=lambda *args: None
    )
    ex = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw,
        route_factory=lambda _: route,
        kinematics_provider=lambda: SimpleNamespace(project_drag=project_drag),
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now,
        sleep=sleep,
    )
    ex._begin({})
    ex.session_id = "fixture"
    ex.last_heartbeat_s = now
    ex.state.update(mode="drag", state="arming")
    targets = [[0.013, 0, 0], [0.06, 0, 0]]
    original = gw.sample
    stamps = []

    def sample(t):
        result = original(t)
        index = gw.sample_calls - 1
        if index < 2:
            ex.update_drag(
                {
                    "session_id": "fixture",
                    "seq": index + 1,
                    "constrain_cartesian": True,
                    "target_tcp_xyz_m": targets[index],
                }
            )
        elif index == 2:
            ex.update_drag({"session_id": "fixture", "seq": 3})  # Heartbeat only.
        if timestamped:
            stamps.append(
                {
                    "follower_command_call_completed_monotonic_seconds": now
                    + 0.000123456,
                    "follower_position_read_completed_monotonic_seconds": now
                    + 0.002345678,
                    "actuator_application_or_ack_timestamp_available": False,
                }
            )
            result["observability_timestamps"] = stamps[-1]
        sleep(0.003)
        return result

    gw.sample = sample
    ex._run_drag_session("fixture", gw.start_phys, 10, False)
    receipt = json.loads((tmp_path / ex.snapshot()["receipt_path"]).read_text())
    assert receipt["stop_reason"] == "deadman_heartbeat_timeout", receipt["error"]
    rows = receipt["trace"]
    assert [row["observability_timestamps"] for row in rows] == (
        stamps if timestamped else [None] * len(rows)
    )
    assert rows[0]["intent_generation"] is None
    assert rows[0]["requested"] is None
    assert rows[1]["requested"] == targets[0]
    assert rows[1]["intent_generation"] == rows[1]["intent_seq"] == 1
    assert rows[1]["intent_accepted_degrees"] == rows[1]["decision_goal_degrees"]
    assert rows[1]["accepted"] != rows[2]["accepted"]
    assert rows[1]["intent_age_ms"] == pytest.approx(50)
    assert rows[2]["intent_stale"] is False
    assert rows[2]["intent_received_monotonic_s"] == rows[1]["decision_monotonic_s"]
    for row in rows[2:]:
        assert row["original_requested_tcp_xyz_m"] == targets[0]
        assert row["requested"] == targets[1]
        assert row["intent_generation"] == row["intent_seq"] == 2
        assert row["intent_accepted_degrees"] == rows[2]["decision_goal_degrees"]
    assert rows[-1]["intent_stale"] is True
    assert rows[-1]["intent_age_ms"] is None
    assert rows[-1]["decision_goal_degrees"] == rows[-2]["command"]
