"""Offline command history regressions using an idealized lag model."""

import numpy as np
import pytest

from sim2claw.autonomous_rehearsal import Scenario
from sim2claw.pendant_motion import STS3215ActuatorPlant
from sim2claw.robot_bench import SYSID_JOINT_ORDER
from tools import benchmark_startup_transient as bench


@pytest.fixture
def model():
    return {"per_joint": {
        joint: dict(delay_s=.020, tau_s=.010, deadband=0., bias=0., vmax=10.)
        for joint in SYSID_JOINT_ORDER
    }}


@pytest.mark.parametrize("invalid", [
    [0] * 5, [0] * 7, [[0] * 6], [0, 0, True, 0, 0, 0], [0, 0, "1", 0, 0, 0],
    [0, 0, np.nan, 0, 0, 0], [0, np.inf, 0, 0, 0, 0], [0] * 5 + [-1], [0] * 5 + [101],
])
def test_invalid_history_rejected(invalid, model):
    with pytest.raises(ValueError):
        STS3215ActuatorPlant(np.zeros(6), initial_command_phys=invalid, model_payload=model)


def test_history_does_not_relocate_or_alias_pose(model):
    start = np.zeros(6)
    old = np.array([0., 0., 1., 0., 0., 1.])
    original = old.copy()
    pending = STS3215ActuatorPlant(start, initial_command_phys=old, model_payload=model)
    fresh = STS3215ActuatorPlant(start, model_payload=model)
    old[:] = 0.
    np.testing.assert_array_equal(pending.position_phys, start)
    np.testing.assert_array_equal(fresh.step(start, .005), start)
    np.testing.assert_allclose(pending.step(start, .005), original / 2)


@pytest.fixture
def simulate(monkeypatch, model):
    monkeypatch.setattr(bench, "tcp_mm", lambda _, q: q[:3].copy())

    def simulate(stale_ms, preloaded=False, delay=0):
        return bench.compare(None, np.zeros(6), [0., 0., 1., 0., 0., 0.], model,
                             Scenario("fixture", delay_ms=delay), stale_ms=stale_ms,
                             retained_preloaded=preloaded)
    return simulate


@pytest.mark.parametrize("duration", [True, -5, 1, 1000, 20.0])
def test_bad_hypothesis_rejected(simulate, duration):
    with pytest.raises(ValueError):
        simulate(duration)


def test_fresh_and_preloaded_histories_diverge_before_settling(simulate):
    assert simulate(0)["peak_mm"] == 0
    fresh = simulate(5)
    pending = simulate(0, preloaded=True)
    assert pending["samples"][0]["tip_error_mm"] == 0
    assert pending["samples"][1]["tip_error_mm"] > 0
    assert fresh["samples"][4]["tip_error_mm"] == 0
    assert fresh["first_peak_ms"] == 25
    assert simulate(5, delay=10)["first_peak_ms"] == 35
    assert pending["peak_mm"] > fresh["peak_mm"] > 0
    assert pending["final_mm"] < 1e-8
    assert fresh["final_mm"] < 1e-8


def test_uncorrected_case_records_whole_interval(simulate):
    r = simulate(None)
    assert r["proof_class"] == "simulation" and r["hardware_authority"] is False
    assert [s["time_ms"] for s in r["samples"]] == list(range(0, 1001, 5))
    assert r["final_mm"] == pytest.approx(1)
    assert r["final_elbow_deg"] == pytest.approx(1)
    assert r["first_peak_ms"] == next(s["time_ms"] for s in r["samples"]
                                     if s["tip_error_mm"] == r["peak_mm"])
