"""Elbow return in encoder counts. No device access or power commands here."""

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

from .digital_follower import FOLDED_OBSERVATIONS, in_observed_rest_range
from .folded_rest import elbow_clearance_candidates
from .release_evidence import MAX_GAP_S, RAW_TOLERANCE

STEP_S = .10
SETTLE_S = 1.
ELBOW_RANGE = range(min(q[2] for q in FOLDED_OBSERVATIONS), max(q[2] for q in FOLDED_OBSERVATIONS) + 1)


def clear_elbow_goals(route, calibration, rest):
    """A loaded return is restricted to the reviewed folded range."""
    if not in_observed_rest_range(rest):
        return
    yield from elbow_clearance_candidates(route, calibration, rest)


@dataclass(frozen=True)
class UnloadedElbow:
    """Upper bounds from independent unloaded measurements. No hardware defaults."""
    max_load: int
    max_current: int

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.max_load, self.max_current)):
            raise ValueError("Invalid elbow effort bounds.")


class SensorlessPark:
    """Advance the trailing goal only as gravity lowers the arm.

    Require observed descent followed by a stationary elbow while the position
    error shrinks and both effort channels fall. This is an unload signature,
    not a way to identify which surface supports the arm.
    """
    def __init__(self, rest: Sequence[int], goal: int, limit: int, unloaded: UnloadedElbow):
        self.rest = tuple(rest)
        self.goal = goal
        self.limit = limit
        self.unloaded = unloaded
        self.phase = "lowering"
        self.previous = self.last_t = self.last_step = self.quiet_since = None
        self.seated_goal: int | None = None

    def needed(self) -> float:
        return (self.limit - self.goal) * STEP_S + SETTLE_S + 2 * MAX_GAP_S

    def update(self, now: float, remaining: float, raw: Sequence[int], feedback: Mapping | None) -> int:
        """Return at most one count per step. A refusal latches until the session ends."""
        if self.phase in ("settled", "unverified"):
            return self.goal
        self.phase = "unverified"
        if (not isfinite(now) or not isfinite(remaining) or remaining <= 0
                or self.last_t is not None and not 0 < now - self.last_t <= MAX_GAP_S
                or len(raw) != 6 or any(type(x) is not int for x in raw)
                or (tuple(raw[:2]) + tuple(raw[3:])) != self.rest[:2] + self.rest[3:]
                or not feedback or any(type(feedback.get(k)) is not int for k in
                    ("position_raw", "load_raw", "current_raw", "velocity_raw", "moving", "status", "async_write_flag"))
                or feedback["status"] or feedback["async_write_flag"]):
            return self.goal
        elbow = raw[2]
        load, current = abs(feedback["load_raw"]), abs(feedback["current_raw"])
        if (feedback["position_raw"] != elbow or elbow < self.goal or elbow > ELBOW_RANGE[-1]
                or self.previous is not None and not 0 <= elbow - self.previous <= 2):
            return self.goal
        if self.last_t is None:
            if (not in_observed_rest_range(self.rest) or self.goal >= self.limit
                    or self.limit >= ELBOW_RANGE.start or elbow >= self.limit
                    or remaining <= self.needed() or load <= self.unloaded.max_load
                    or current <= self.unloaded.max_current):
                return self.goal
            self.last_step = now
        changed = self.previous != elbow
        self.last_t, self.previous = now, elbow
        if elbow in ELBOW_RANGE and changed:
            # Settling one count deeper invalidates evidence from the earlier position.
            # Require a loaded reading here, then unload at this same position.
            if load <= self.unloaded.max_load or current <= self.unloaded.max_current:
                return self.goal
            self.seated_goal = self.goal
            self.quiet_since = None
        if self.goal < self.limit:
            if self.goal == elbow or remaining <= self.needed():
                return self.goal
            if now - self.last_step >= STEP_S - 1e-9:
                self.goal += 1
                self.last_step = now
            self.phase = "lowering" if self.seated_goal is None else "unloading"
            return self.goal
        if (self.seated_goal is None or self.seated_goal >= self.limit
                or not in_observed_rest_range(raw) or elbow - self.goal > RAW_TOLERANCE):
            return self.goal
        if (load > self.unloaded.max_load or current > self.unloaded.max_current
                or feedback["moving"] or feedback["velocity_raw"]):
            if now - self.last_step > SETTLE_S:
                return self.goal
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = now
        self.phase = ("settled" if self.quiet_since is not None and now - self.quiet_since >= SETTLE_S
                      else "settling")
        return self.goal


def park_settling(release):
    """Describe measured rest after torque-off, never a command or wake permission.

    Count the uninterrupted final dwell, including every axis. A small late
    movement restarts this clock. An earlier large excursion still fails even
    when the endpoint happens to match the retained goal.
    """
    from .release_evidence import release_stability_issue

    issue = release_stability_issue(release)
    result = dict(issue=issue, quiet_s=None, settled_raw=None,
                  travel_counts=None, hardware_authority=False)
    if issue:
        return result
    rows = release["after"]
    last = rows[-1]
    since = last["read_completed"]
    for row in reversed(rows[:-1]):
        if row["raw"] != last["raw"]:
            break
        since = row["read_completed"]
    duration = last["read_completed"] - since
    result.update(quiet_s=round(duration, 6), travel_counts=[
        a - b for a, b in zip(last["raw"], release["before"]["raw"], strict=True)
    ])
    if duration + 1e-9 < SETTLE_S:
        result["issue"] = "Position still changing near the end of torque-off observation."
    else:
        result["settled_raw"] = list(last["raw"])
    return result
