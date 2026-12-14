"""Offline evidence extraction tests. No motors, no model fitting."""

from types import SimpleNamespace

import numpy as np
import pytest

from tools import audit_wrist_reversals as audit


def test_no_initial_or_short_holds():
    u = np.repeat([0.0, 1.0, 2.0, -1.0], [12, 3, 12, 9])
    assert list(audit.plateaus(u, np.arange(len(u)) / 20)) == [(15, 26), (27, 35)]


def test_bias_shifts_both_edges_equally():
    assert audit.settled_limits(0.5, -0.1) == {
        "lower_deg": -0.4,
        "upper_deg": 0.6,
        "reversal_deg": 1.0,
    }


def test_negative_direction_and_partial_return():
    v = np.array([5.0, 3.0, 1.0, 2.0]) * audit.C
    f = audit.features(v, -1)
    np.testing.assert_allclose(
        [f[k] for k in ["peak_counts", "final_counts", "recovered_counts"]],
        [4.0, 3.0, 1.0],
    )


def test_hold_scored_after_write_with_single_seed(monkeypatch):
    u = np.repeat([0.0, 1.0, -1.0], 10)
    tc = np.arange(30) / 20 + 0.04
    y = np.r_[20.0, u - 0.1]
    y[19] = 4
    y[29] = -8
    encode = lambda x: np.repeat(np.deg2rad(x[:, None]), 6, axis=1)
    m = SimpleNamespace(
        command_q=encode(u), actual_q=encode(y), t_cq_s=tc, t_aq_s=np.r_[0, tc + 0.003]
    )
    monkeypatch.setattr(audit.PendantReplay, "rollout", lambda self, *args: encode(y))
    spans = audit.bench_analysis(m, {"fixture": {}})["holds"]
    np.testing.assert_allclose([s["measured"] for s in spans], [0.9, -1.1])
    m.t_aq_s = m.t_aq_s[1:]
    with pytest.raises(ValueError, match="ordered write"):
        audit.bench_analysis(m, {"fixture": {}})


def test_goal_conversion_truncates_toward_lower_raw_count():
    u = (np.array([1190.8, 1191.2]) - 2047.5) * audit.C
    np.testing.assert_allclose(audit.quantized(u) / audit.C + 2047.5, [1190, 1191])
