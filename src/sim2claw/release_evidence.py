"""Score measured post-disable drift independently of electrical torque state."""

import math

from .scene import ROBOT_JOINTS

RELEASE_SAMPLES = 121
INTERVAL_S = 0.025
MAX_GAP_S = 0.1
RAW_TOLERANCE = 6


def _counts(row, key="raw"):
    if not isinstance(row, dict):
        return None
    raw = row.get(key)
    if (
        isinstance(raw, list)
        and len(raw) == 6
        and all(type(n) is int and 0 <= n <= 4095 for n in raw)
    ):
        return raw
    return None


def _off(bits):
    return (
        isinstance(bits, list)
        and len(bits) == 6
        and all(type(n) is int and n == 0 for n in bits)
    )


def _stamp(t):
    return type(t) in (float, int) and math.isfinite(t)


def alignment_issue(position, goals):
    """Check raw proximity only. This cannot establish clearance or support."""
    if _counts({"raw": position}) is None or _counts({"raw": goals}) is None:
        return "Incomplete position or retained goal evidence."
    gaps = [abs(a - b) for a, b in zip(position, goals, strict=True)]
    if max(gaps) > RAW_TOLERANCE:
        joint = ROBOT_JOINTS[gaps.index(max(gaps))]
        return f"{joint} differs from its retained goal by {max(gaps)} counts. Restart blocked."
    return None


def startup_assessment(report):
    """Classify one passive observation. No indication of support or permission to arm."""
    result = dict(state="invalid_observation", hardware_authority=False,
                  issue="Incomplete or inconsistent passive readback.",
                  tolerance_counts=RAW_TOLERANCE, measured_minus_goal_counts=None,
                  outside_tolerance=[])
    raw, goals = _counts(report), _counts(report, "retained_goal_raw")
    if raw is None or goals is None:
        return result
    if ("joints" in report and report["joints"] != list(ROBOT_JOINTS)) or any(
        type(report[key]) is not int or report[key] != 0
        for key in ("motion_commands_sent", "register_writes_sent") if key in report
    ):
        return result
    gaps = dict(zip(ROBOT_JOINTS, (a - b for a, b in zip(raw, goals, strict=True)), strict=True))
    result.update(measured_minus_goal_counts=gaps,
                  outside_tolerance=[j for j, d in gaps.items() if abs(d) > RAW_TOLERANCE])
    bits = report.get("torque")
    if not _off(bits) or report.get("all_six_torque_off") is not True:
        result.update(state="off_unverified", issue="Follower torque-off state unverified.")
    elif result["outside_tolerance"]:
        result.update(state="goal_mismatch", issue=alignment_issue(raw, goals))
    else:
        result.update(state="within_tolerance" if any(gaps.values()) else "exact_match", issue=None)
    return result


def release_offsets(release, after):
    """Separate endpoint error from signed travel through the independent read.

    The retained bank is sampled late in the trace. Comparing both positions
    to that same bank does not establish the goal at the instant of disable.
    These endpoint deltas cannot replace peak travel or timing checks.
    """
    if not isinstance(release, dict):
        return None
    before = _counts(release.get("before"))
    final = _counts(after)
    goals = _counts(release, "retained_goal_raw")
    if before is None or final is None or goals is None or _counts(after, "retained_goal_raw") != goals:
        return None

    def difference(left, right):
        return [a - b for a, b in zip(left, right, strict=True)]

    return {
        "joints": list(ROBOT_JOINTS),
        "pre_disable_minus_retained_counts": difference(before, goals),
        "independent_minus_pre_disable_counts": difference(final, before),
        "independent_minus_retained_counts": difference(final, goals),
    }


def _release_peaks_or_error(release, after=None, *, historical=False):
    """Return the first failure. Only historical audits may accept the old 40 reads.

    Positions are measured from the last pre-disable read, including excursions
    that subsequently recover. The observation window does not prove later stability.
    """
    unverified = "Follower torque release could not be verified."
    if (
        not isinstance(release, dict)
        or release.get("errors") != []
        or release.get("all_off_sampled") is not True
    ):
        return unverified
    rows = release.get("after")
    count = 40 if historical and "expected_samples" not in release else RELEASE_SAMPLES
    if (
        not isinstance(rows, list)
        or len(rows) != count
        or release.get("expected_samples", count) != count
    ):
        return unverified
    before = release.get("before")
    start = _counts(before)
    if start is None:
        return "Incomplete release position trace."
    timing = [
        before.get("read_completed"),
        release.get("release_call_started"),
        release.get("release_call_completed"),
    ]
    if not all(_stamp(t) for t in timing) or not timing[0] <= timing[1] <= timing[2]:
        return "Invalid release clock."
    if timing[2] - timing[0] > MAX_GAP_S:
        return "Incomplete release observation timing."
    previous = timing[-1]
    peak = [0] * 6
    for index, row in enumerate(rows):
        raw = _counts(row)
        if raw is None or not _off(row.get("torque")):
            return unverified
        t = row.get("read_completed")
        if (
            not _stamp(t)
            or t < previous
            or t - previous > MAX_GAP_S
            or (not index and t - timing[0] > MAX_GAP_S)
            or (index and t == previous)
        ):
            return "Incomplete release observation timing."
        previous = t
        peak = [max(p, abs(a - b)) for p, a, b in zip(peak, raw, start, strict=True)]
    if previous - rows[0]["read_completed"] + 1e-6 < (count - 1) * INTERVAL_S:
        return "Release observation window too short."
    if after is not None:
        raw = _counts(after)
        if (
            raw is None
            or after.get("all_six_torque_off") is not True
            or not _off(after.get("torque"))
        ):
            return "Independent torque-off inspection incomplete."
        peak = [max(p, abs(a - b)) for p, a, b in zip(peak, raw, start, strict=True)]
    return peak


def elbow_only_release_travel(release):
    """Classify a complete all-off trace. Never authorizes a restart."""
    peak = _release_peaks_or_error(release)
    return (
        isinstance(peak, list)
        and peak[2] > RAW_TOLERANCE
        and max(peak[:2] + peak[3:]) <= RAW_TOLERANCE
        and _counts(release, "retained_goal_raw") is not None
    )


def release_stability_issue(release, after=None, *, historical=False):
    """Score the full trajectory independently from a later passive rest check."""
    peak = _release_peaks_or_error(release, after, historical=historical)
    if isinstance(peak, str):
        return peak
    if max(peak) > RAW_TOLERANCE:
        joint = ROBOT_JOINTS[peak.index(max(peak))]
        return (
            f"Torque sampled off but {joint} moved {max(peak)} counts on release. "
            "Stop and review support before another session."
        )
    return None


def stable_goal_mismatch(release):
    """A stale bank is distinct from a missing bank, release drift or a powered joint."""
    if release_stability_issue(release):
        return False
    goals = _counts(release, "retained_goal_raw")
    return goals is not None and alignment_issue(release["after"][-1]["raw"], goals) is not None


def release_issue(release, after=None, *, historical=False):
    """Full verdict for callers that also require a reusable stored goal."""
    issue = release_stability_issue(release, after, historical=historical)
    if issue:
        return issue
    rows = release["after"]
    if historical and "retained_goal_raw" not in release:
        # Earlier traces can only attest drift and torque status.
        return None
    goals = _counts(release, "retained_goal_raw")
    issue = alignment_issue(rows[-1]["raw"], goals)
    if issue or after is None:
        return issue
    if _counts(after, "retained_goal_raw") != goals:
        return "Independent retained goals missing or changed after release."
    return alignment_issue(after["raw"], goals)
