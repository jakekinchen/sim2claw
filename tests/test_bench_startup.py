"""Bench startup regressions with synthetic register banks and cameras only."""

from contextlib import contextmanager, nullcontext
import json
import sys

import pytest
from test_robot_bench import SAMPLE_CAL, _FakeBus, _FakeCapture, _FakeFollower

from sim2claw import bench_closed_loop as closed
from sim2claw import robot_bench as bench
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, PhysicalGatewayError, SO101PhysicalGateway
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE


def passive():
    return {
        "raw": [2084, 992, 3030, 984, 1224, 2051],
        "retained_goal_raw": [2084, 992, 3030, 984, 1224, 2051],
        "all_six_torque_off": True,
        "torque": [0] * 6,
    }


def attempt(tmp_path, live, read, gateway, capture, *, sync_stale_goals=False):
    opts = dict(out_dir=tmp_path, endpoint_fn=lambda: ("/dev/fake", PROFILE),
                passive_fn=read, gateway_factory=gateway, capture_factory=capture,
                exclusive_ctx=nullcontext, calibration=SAMPLE_CAL, use_sysid_v2=False)
    if live:
        with pytest.raises(PhysicalGatewayError):
            with closed.LiveSession(**opts):
                pytest.fail("Unexpected live session")
    else:
        result = bench.execute_plan([], sync_stale_goals=sync_stale_goals, **opts)
        assert not result["passed"]
    return json.loads((tmp_path / "receipt.json").read_text())


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("fault", ["stale", "missing"])
def test_refusal_precedes_camera_and_gateway(tmp_path, monkeypatch, live, fault):
    row = passive()
    if fault == "stale":
        row["retained_goal_raw"][2] -= 72
    else:
        del row["retained_goal_raw"]
    reads = iter([row, passive()])

    def forbidden(*args):
        pytest.fail("Unexpected powered session preparation")

    monkeypatch.setattr(bench, "_ensure_camera_helper_env", forbidden)
    monkeypatch.setattr(closed, "ensure_live_camera_helper_env", forbidden)
    receipt = attempt(tmp_path, live, lambda _: next(reads), forbidden, forbidden)
    assert not receipt["passed"] and receipt["proof_class"] == "physical_read_only"
    assert receipt["before_passive"] == row and receipt["after_passive"] == passive()
    assert receipt["release_issue"] is receipt["release"] is receipt["registration"] is None
    issue = receipt["startup_assessment"]["issue"]
    assert issue and issue in receipt["errors"][0]


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("bank", ["raw", "retained_goal_raw"])
def test_camera_startup_drift_aborts_before_enable(tmp_path, monkeypatch, live, bank):
    import fcntl

    row = passive()
    bus = _FakeBus(row["raw"])
    writes = []
    monkeypatch.setattr(fcntl, "ioctl", lambda *a, **k: 0)
    monkeypatch.setattr(bus, "sync_write", lambda reg, *a, **k: writes.append(reg))
    monkeypatch.setattr(bench, "_ensure_camera_helper_env", lambda: None)
    monkeypatch.setattr(closed, "ensure_live_camera_helper_env", lambda: None)
    monkeypatch.setattr(bench, "preview_plan", lambda *a, **k: {
        "ok": True, "compiled": dict(q_des=[], labels=[], grip_latch=[], phase_spans=[])
    })

    def gateway():
        return SO101PhysicalGateway(
            GatewayIdentity("digital", "/dev/fake", "digital", PROFILE),
            device_factory=lambda _: (DigitalLeader(), _FakeFollower(bus)),
            configure_devices=False, require_initial_follower_torque_off=True,
            exclusive_bus=True, verify_arm_goal_readback=True,
        )

    def capture(*args):
        row[bank][2] += 1
        (bus.raw if bank == "raw" else bus.goals)["elbow_flex"] += 1
        return _FakeCapture(*args)

    receipt = attempt(tmp_path, live, lambda _: row, gateway, capture)
    assert receipt["before_passive"] == passive() and receipt["after_passive"] == row
    assert receipt["startup_assessment"]["issue"] is None
    reason = "exact reviewed start" if bank == "raw" else "differ from the passive preview"
    assert reason in receipt["errors"][0]
    assert receipt["release_issue"] is None
    assert not writes and not bus.is_connected and receipt["registration"] is None


def test_hardware_preview_reports_stale_goal_under_exclusive_lock(tmp_path, monkeypatch, capsys):
    held = []

    @contextmanager
    def lock(_root):
        held.append(True)
        try:
            yield
        finally:
            held.pop()

    def read(_port):
        assert held
        row = passive()
        row["retained_goal_raw"][2] -= 72
        return row

    plan = tmp_path / "plan.json"
    plan.write_text("[]")
    monkeypatch.setattr(sys, "argv", ["bench", "preview", "--plan", str(plan), "--from-hardware"])
    monkeypatch.setattr(bench, "exclusive_session", lock)
    monkeypatch.setattr(bench, "follower_endpoint", lambda: ("fixture", PROFILE))
    monkeypatch.setattr(bench, "read_follower_passive", read)
    monkeypatch.setattr(bench, "load_calibration", lambda: SAMPLE_CAL)
    monkeypatch.setattr(bench, "preview_plan", lambda *a, **k: {"ok": True})
    assert bench._cli() == 2
    res = json.loads(capsys.readouterr().out)
    assert not held and res["trajectory_ok"] and not res["ok"]
    assert res["startup_assessment"]["issue"]
