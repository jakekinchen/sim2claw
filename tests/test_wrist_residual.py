"""Synthetic CPU checks for the offline residual challenge."""

import copy

import numpy as np
import pytest

from tools import benchmark_wrist_residual as w


def fixture(n=40):
    cmd = np.linspace(-2, 1, n)
    base = np.r_[cmd[0], cmd - 0.1]
    return w.features(cmd, base, np.full(n, 0.05)), base


def test_causal_prefix_and_reset():
    x, base = fixture()
    weights = w.fit([(x, np.linspace(0, 0.2, len(x)))])
    first = w.predict(x, base, weights)
    x[20:] += 1
    base[21:] -= 2
    changed = w.predict(x, base, weights)
    for k in w.MODES:
        assert first[k].dtype == np.float32
        np.testing.assert_array_equal(first[k][:20], changed[k][:20])
        np.testing.assert_array_equal(first[k], w.predict(*fixture(), weights)[k])


def test_features_require_finite_ordered_clock():
    with pytest.raises(ValueError, match="Misaligned"):
        w.features(np.ones(3), np.ones(4), np.zeros(3))
    with pytest.raises(ValueError, match="Invalid"):
        w.features(np.ones(3), np.full(4, np.nan), np.ones(3))


def test_frozen_split_rejects_renamed_duplicate():
    split = {
        group + "_motions": [
            {
                "motion_id": f"{group}-{i}",
                "sha256": f"{group}-hash-{i}",
                "relpath": f"{group}-{i}.parquet",
                "split": group,
            }
            for i in range(n)
        ]
        for group, n in (("train", 4), ("test", 2))
    }
    w.validate_split(split)
    split["test_motions"][0]["sha256"] = split["train_motions"][0]["sha256"]
    with pytest.raises(ValueError, match="Duplicate"):
        w.validate_split(split)


def test_metrics_exclude_missing_endpoints_and_nonfinite_values():
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    scores = w.metrics({"fixture": x}, np.array([1.0, 1.0, 2.0]), [0, 2])
    assert scores["fixture"]["hold_mae"] == 0.5
    assert scores["fixture"]["mae"] == pytest.approx(2 / 3)
    x[0] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        w.metrics({"fixture": x}, np.zeros(3), [0, 2])


@pytest.mark.parametrize(
    "field,value",
    [("mae", 0.96), ("p95", 1.001), ("hold_mae", 1.001), ("hold_mae", None)],
)
def test_need_every_metric_against_both_baselines(field, value):
    base = {"mae": 1.0, "p95": 1.0, "hold_mae": 1.0}
    scores = {
        "plant": {k: 2.0 for k in base},
        "lag_ridge": base,
        "echo_state": copy.copy(base),
    }
    scores["echo_state"]["mae"] = 0.95
    assert not w.gate(scores)
    scores["echo_state"][field] = value
    assert field + " vs lag_ridge" in w.gate(scores)
