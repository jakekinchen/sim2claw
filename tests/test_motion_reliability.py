"""Synthetic counts only. No replay, model evaluation or physical evidence."""

import math

import pytest

from sim2claw.motion_reliability import reliability_summary


@pytest.mark.parametrize("successes,trials", [(0, 0), (0, 59), (59, 59)])
def test_no_interim_decision(successes, trials):
    result = reliability_summary(successes=successes, trials=trials, planned_trials=100)
    assert result["status"] == "pending"
    assert result["lower_bound"] is None
    assert result["required_zero_failure_trials"] == 59


@pytest.mark.parametrize("target,minimum", [(0.90, 29), (0.95, 59), (0.99, 299)])
def test_all_pass_thresholds(target, minimum):
    for n, expected in ((minimum - 1, "fail"), (minimum, "pass")):
        result = reliability_summary(
            successes=n, trials=n, planned_trials=n, target=target
        )
        assert result["required_zero_failure_trials"] == minimum
        assert result["lower_bound"] == pytest.approx(0.05 ** (1 / n))
        assert result["status"] == expected


@pytest.mark.parametrize("successes,status", [(99, "pass"), (98, "fail")])
def test_mixed_outcomes_invert_the_binomial_tail(successes, status):
    result = reliability_summary(successes=successes, trials=100, planned_trials=100)
    p = result["lower_bound"]
    tail = sum(
        math.comb(100, k) * p**k * (1 - p) ** (100 - k) for k in range(successes, 101)
    )
    assert tail == pytest.approx(0.05)
    assert result["status"] == status


def test_zero_successes_is_distinct_from_zero_evidence():
    result = reliability_summary(successes=0, trials=5, planned_trials=5)
    assert result["lower_bound"] == 0
    assert result["status"] == "fail"


def test_threshold_is_inclusive_at_custom_confidence():
    result = reliability_summary(
        successes=2, trials=2, planned_trials=2, target=0.5, confidence=0.75
    )
    assert result["lower_bound"] == 0.5
    assert result["required_zero_failure_trials"] == 2
    assert result["status"] == "pass"


@pytest.mark.parametrize(
    "invalid",
    [
        {"successes": True},
        {"trials": 1.0},
        {"planned_trials": False},
        {"successes": -1},
        {"successes": 2},
        {"trials": 2},
        {"planned_trials": 0, "successes": 0, "trials": 0},
        {"target": 0.0},
        {"target": math.nan},
        {"confidence": math.inf},
        {"confidence": 1.0},
        {"confidence": "0.95"},
    ],
)
def test_invalid_design_or_counts_rejected(invalid):
    kwargs = {"successes": 1, "trials": 1, "planned_trials": 1}
    with pytest.raises(ValueError):
        reliability_summary(**(kwargs | invalid))
