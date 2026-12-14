"""Fixed-sample reliability statistics for paired motion outcomes."""

import math

from scipy.special import betainccinv


def reliability_summary(
    *,
    successes: int,
    trials: int,
    planned_trials: int,
    target: float = 0.95,
    confidence: float = 0.95,
) -> dict:
    """Evaluate the one-sided Clopper–Pearson lower bound at a fixed horizon.

    The caller must freeze the design in advance and count independent,
    representative episodes. This statistic cannot establish eligibility,
    independence or hardware authority. An unfinished plan has no verdict.
    """
    if any(type(n) is not int for n in (successes, trials, planned_trials)):
        raise ValueError("Trial counts must be integers")
    if planned_trials < 1 or not 0 <= successes <= trials <= planned_trials:
        raise ValueError(
            "Require 0 <= successes <= trials <= planned_trials and a positive plan"
        )
    for probability in (target, confidence):
        if type(probability) is not float or not 0 < probability < 1:
            raise ValueError(
                "Target and confidence must be probabilities strictly between 0 and 1"
            )

    # With n successes in n trials the lower limit is (1 - confidence) ** (1/n).
    minimum = math.ceil(math.log1p(-confidence) / math.log(target))
    status = "pending"
    lower = None
    if trials == planned_trials:
        lower = 0.0
        if successes:
            # Invert the complemented beta CDF to avoid subtracting confidence from 1.
            lower = float(betainccinv(successes, trials - successes + 1, confidence))
            if not 0 <= lower <= 1:
                raise ArithmeticError("Could not calculate an exact binomial limit")
        status = "pass" if lower >= target else "fail"

    return {
        "status": status,
        "successes": successes,
        "trials": trials,
        "planned_trials": planned_trials,
        "target": target,
        "confidence": confidence,
        "lower_bound": lower,
        "required_zero_failure_trials": minimum,
    }
