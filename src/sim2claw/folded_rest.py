"""Passive SO-101 fold reference and geometry shared by observation, lowering, and Park preview."""

import json
import math
from typing import Mapping

from . import digital_follower
from .physical_gateway import ROBOT_JOINTS
from .release_evidence import RAW_TOLERANCE
from .sync_route import FOLDED_DEPARTURE_TOLERANCE_M, RECALIBRATED_FOLLOWER_PROFILE

BUILT_IN_CLEAR_ELBOW_MAX_OFFSET_COUNTS = 40


def raw_in_calibrated_range(calibration: Mapping[str, Mapping[str, int]], raw) -> bool:
    """Return True when raw is a 6-joint integer vector inside calibrated encoder bounds."""
    if not isinstance(raw, (list, tuple)) or len(raw) != len(ROBOT_JOINTS):
        return False
    if any(type(q) is not int or not 0 <= q <= 4095 for q in raw):
        return False
    return all(
        calibration[joint]["range_min"] <= count <= calibration[joint]["range_max"]
        for joint, count in zip(ROBOT_JOINTS, raw, strict=True)
    )


def nearest_encoder_raw(calibration: Mapping[str, Mapping[str, int]], units) -> list[int]:
    """Decode calibrated physical units to nearest integer encoder counts without float-truncation drift."""
    out: list[int] = []
    for joint, value in zip(ROBOT_JOINTS, units, strict=True):
        cal = calibration[joint]
        lo, hi = float(cal["range_min"]), float(cal["range_max"])
        val = float(value)
        if joint == "gripper":
            bounded = min(max(val, 0.0), 100.0)
            out.append(int(round(bounded / 100.0 * (hi - lo) + lo)))
        else:
            out.append(int(round(val * 4095.0 / 360.0 + 0.5 * (lo + hi))))
    return out


def operator_rest_reference(profile):
    """Local passive reference only. Never expand a motion or clearance envelope."""
    path = digital_follower.ROOT / "runs/sync-button/calibration/follower_rest_v1.json"
    try:
        saved = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    if (not isinstance(saved, dict) or saved.get("schema_version") != "sim2claw.follower_rest.v1"
            or saved.get("profile_sha256") != profile
            or saved.get("adapter_serial_number") != digital_follower.FOLLOWER_ADAPTER_SERIAL
            or saved.get("operator_confirmed") is not True
            or saved.get("hardware_authority") is not False
            or saved.get("proof_class") != "physical_read_only"
            or saved.get("joints") != list(ROBOT_JOINTS)):
        return None
    raw = saved.get("raw")
    if (not isinstance(raw, list) or len(raw) != len(ROBOT_JOINTS)
            or any(type(q) is not int or not 0 <= q <= 4095 for q in raw)):
        return None
    return raw


def is_operator_rest_candidate(raw, profile, *, calibration=None):
    """Return True when raw matches the operator-confirmed built-in rest (±1 jaw count)."""
    saved = operator_rest_reference(profile)
    if saved is None or not isinstance(raw, (list, tuple)) or len(raw) != len(ROBOT_JOINTS):
        return False
    if any(type(q) is not int or not 0 <= q <= 4095 for q in raw):
        return False
    if not (list(raw[:5]) == saved[:5] and abs(raw[5] - saved[5]) <= 1):
        return False
    if calibration is not None:
        return raw_in_calibrated_range(calibration, saved) and raw_in_calibrated_range(calibration, raw)
    return True


def measured_rest_candidates(profile, calibration, *, start_jaw_raw=None):
    """Return ``(saved, candidates)`` combining legacy folds and confirmed built-in rest.

    Each entry in ``candidates`` is ``(raw_tuple, is_built_in_rest)``. Never expands
    legacy per-axis ranges or admits unobserved wrist/arm combinations.
    """
    saved = operator_rest_reference(profile)
    saved_valid = saved is not None and raw_in_calibrated_range(calibration, saved)
    saved_tuple = tuple(saved) if saved_valid else None
    candidates: list[tuple[tuple[int, ...], bool]] = []
    seen: set[tuple[int, ...]] = set()
    for legacy in digital_follower.FOLDED_OBSERVATIONS:
        key = tuple(legacy)
        if key not in seen:
            seen.add(key)
            candidates.append((key, saved_tuple is not None and key == saved_tuple))
    if saved_tuple is not None:
        if saved_tuple not in seen:
            seen.add(saved_tuple)
            candidates.append((saved_tuple, True))
        if (
            type(start_jaw_raw) is int
            and abs(start_jaw_raw - saved_tuple[5]) == 1
            and calibration["gripper"]["range_min"] <= start_jaw_raw <= calibration["gripper"]["range_max"]
        ):
            settled = (*saved_tuple[:5], start_jaw_raw)
            if settled not in seen:
                seen.add(settled)
                candidates.append((settled, True))
    return (saved if saved_valid else None), candidates


def elbow_clearance_candidates(route, calibration, rest, *, allow_built_in_rest: bool = False):
    """Geometry only, closest first. A positive margin does not qualify a live return."""
    from .robot_bench import raw_to_units

    yielded: set[tuple[int, ...]] = set()
    if allow_built_in_rest and raw_in_calibrated_range(calibration, rest):
        goal = list(rest)
        report = route.housing_clearance_report(raw_to_units(calibration, goal))
        if report["collision_shape_gap_mm"] > 1000.0 * FOLDED_DEPARTURE_TOLERANCE_M:
            yielded.add(tuple(goal))
            yield goal
    for offset in range(RAW_TOLERANCE + 1):
        goal = list(rest)
        goal[2] -= offset
        if goal[2] < calibration["elbow_flex"]["range_min"]:
            break
        if tuple(goal) in yielded:
            continue
        if route.housing_clearance_report(raw_to_units(calibration, goal))["guard_margin_mm"] > 0:
            yielded.add(tuple(goal))
            yield goal


def first_clear_elbow_goal(
    route,
    calibration,
    rest,
    *,
    profile=RECALIBRATED_FOLLOWER_PROFILE,
    max_offset_counts: int = BUILT_IN_CLEAR_ELBOW_MAX_OFFSET_COUNTS,
):
    """Find the closest strictly clear elbow pose (< rest[2], guard_margin_mm > 0).

    Uses ``clear_elbow_goals`` for legacy ``FOLDED_OBSERVATIONS`` and searches upward
    along elbow_flex alone for an operator-confirmed built-in rest pose. Returns None
    for shifted-wrist (914) or any unconfirmed/unobserved pose.
    """
    from .pendant_park import clear_elbow_goals
    from .robot_bench import raw_to_units

    if digital_follower.in_observed_rest_range(rest):
        return next(clear_elbow_goals(route, calibration, rest), None)
    if not is_operator_rest_candidate(rest, profile, calibration=calibration):
        return None
    for offset in range(1, max_offset_counts + 1):
        goal = list(rest)
        goal[2] -= offset
        if goal[2] < calibration["elbow_flex"]["range_min"]:
            break
        report = route.housing_clearance_report(raw_to_units(calibration, goal))
        margin = report.get("guard_margin_mm") if isinstance(report, Mapping) else None
        if (
            isinstance(report, Mapping)
            and not isinstance(margin, bool)
            and isinstance(margin, (int, float))
            and math.isfinite(float(margin))
            and float(margin) > 0.0
        ):
            return goal
    return None
