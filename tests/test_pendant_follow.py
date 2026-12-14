"""Offline timing and failure injection with the in-memory follower."""
import json
import time

import numpy as np
import pytest

from test_pendant_executor import _owned_drag, _until, _wait_terminal
from sim2claw.pendant_executor import PendantExecutorError


def _arm(ex, payload):
    sid = ex.start_drag(payload)["session_id"]
    ex.heartbeat(sid, payload["gesture_id"], 1)
    _until(lambda: ex.snapshot().get("ready_token"))
    token = ex.snapshot()["ready_token"]
    ex.heartbeat(sid, payload["gesture_id"], 2, token)
    _until(lambda: ex.snapshot()["state"] == "dragging")
    return dict(session_id=sid, gesture_id=payload["gesture_id"], ready_token=token)


def test_latency_and_lost_connection(tmp_path):
    ex, gw, _, payload, xyz = _owned_drag(tmp_path)
    t0 = time.monotonic()
    creds = _arm(ex, payload)
    t1 = time.monotonic()
    snap = ex.update_drag({**creds, "seq":3, "target_tcp_xyz_m":(xyz+[.008,0,0]).tolist()})
    assert snap["drag_updates_accepted"] == 1
    _until(lambda: any(np.max(abs(row-gw.start_phys)) > .001 for row in gw.leader.targets))
    t2 = time.monotonic()
    # Stop sending everything and allow the real-time watchdog to expire.
    final = _wait_terminal(ex)
    assert final["stop_reason"] == "deadman_heartbeat_timeout"
    assert final["release_verified"] and gw.release_calls == 1
    trace = json.loads((tmp_path/final["receipt_path"]).read_text())["trace"]
    assert trace[0]["intent_age_ms"] is not None
    assert trace[-1]["intent_age_ms"] is None
    print(json.dumps(dict(fake_ready_ms=(t1-t0)*1000, input_to_observed_command_ms=(t2-t1)*1000,
                          intent_to_sample_start_ms=trace[0]["intent_age_ms"],
                          fake_sample_ms=trace[0]["sample_ms"],
                          last_update_to_stop_observed_ms=(time.monotonic()-t1)*1000)))


@pytest.mark.parametrize("fault", ["late", "repeated", "transport", "altered"])
def test_sample_faults_fail_closed(tmp_path, fault):
    ex, gw, _, payload, xyz = _owned_drag(tmp_path)
    original = gw.sample

    def faulty(t):
        sample = original(t)
        if fault == "late":
            time.sleep(.12)
        if fault == "repeated":
            sample["elapsed_s"] = 0
        if fault == "transport":
            raise ConnectionError("fixture disconnect")
        if fault == "altered":
            sample["follower_command_degrees"] = gw.start_phys + 1
        return sample

    gw.sample = faulty
    creds = _arm(ex, payload)
    ex.update_drag({**creds, "seq":3, "target_tcp_xyz_m":(xyz+[.008,0,0]).tolist()})
    final = _wait_terminal(ex)
    assert final["state"] in {"aborted", "error"} and final["release_verified"]
    assert not final["target_reached"] and gw.sample_calls == 1


def test_stale_ik_result_cannot_restart_release(tmp_path):
    ex, gw, _, payload, xyz = _owned_drag(tmp_path)
    creds = _arm(ex, payload)
    prior = ex._constrain_drag_target

    def delayed(*args):
        result = prior(*args)
        ex.release(creds["session_id"])
        return result

    ex._constrain_drag_target = delayed
    ex.update_drag({**creds, "seq":3, "target_tcp_xyz_m":(xyz+[.008,0,0]).tolist()})
    assert _wait_terminal(ex)["drag_updates_accepted"] == 0
    assert all(np.allclose(row, gw.start_phys) for row in gw.leader.targets)
