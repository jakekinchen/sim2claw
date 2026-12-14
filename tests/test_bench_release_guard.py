"""Offline release regressions using the in-memory follower and clock."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from test_digital_follower import PARK, PROFILE, attempt, authorize, bank, build, run

from sim2claw import digital_follower as df
from sim2claw.bench_closed_loop import LiveSession


@pytest.mark.parametrize(
    "fault", ["travel", "post_drift", "missing_post", "read_error"]
)
def test_digital_attempt_distinguishes_torque_off_from_stability(
    tmp_path, monkeypatch, fault
):
    now = datetime(2026, 12, 5, 12, tzinfo=UTC)
    authorize(
        tmp_path, df.bindings(list(PARK), df.ProgramSpec(), PROFILE), confirmed=now
    )
    call, bus, made = attempt(tmp_path, monkeypatch, now=lambda: now)
    bus.state["Goal_Position"] = bank(PARK)
    if fault == "travel":
        bus.release_travel[2] = 66
    passive = df.read_follower_passive

    def read(*args, **kwargs):
        result = passive(*args, **kwargs)
        if made:
            if fault == "post_drift":
                result["raw"][2] += 66
            if fault == "missing_post":
                return None
            if fault == "read_error":
                raise RuntimeError("fixture post-read error")
        return result

    monkeypatch.setattr(df, "read_follower_passive", read)
    receipt = call()
    assert not receipt["passed"] and receipt["release_issue"]
    assert receipt["run"]["release"]["all_off_sampled"]
    assert receipt["released_and_verified_off"] == (fault in {"travel", "post_drift"})
    if fault == "read_error":
        assert "fixture post-read error" in receipt["post_read_error"]
    if fault == "travel":
        assert receipt["run"]["release_issue"]
        assert receipt["run"]["status"] == "fault"


@pytest.mark.parametrize(
    "fault", ["missing_release", "missing_row", "missing_post", "drift"]
)
def test_closed_loop_keeps_prior_fault_and_rejects_bad_release(
    tmp_path, monkeypatch, fault
):
    gateway, _, _, _, clock = build(monkeypatch, goal=PARK)
    release = run(gateway, clock)["release"]
    after = {"raw": list(PARK), "all_six_torque_off": True, "torque": [0] * 6}
    if fault == "missing_release":
        release = None
    elif fault == "missing_row":
        release["after"].pop()
    elif fault == "missing_post":
        after = None
    else:
        release["after"][-2]["raw"][2] += 66
    session = LiveSession(tmp_path, record_cameras=False, passive_fn=lambda _: after)
    session._gateway = SimpleNamespace(
        connected=True, release_with_trace=lambda: release
    )
    session.port = "fixture"
    session.__exit__(RuntimeError, RuntimeError("prior fault"), None)
    receipt = session.receipt
    assert not receipt["passed"]
    assert receipt["release_issue"] and receipt["release_issue"] in receipt["errors"]
    assert "RuntimeError: prior fault" in receipt["errors"]
