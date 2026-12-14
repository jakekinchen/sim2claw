"""Compare recorded releases without opening devices. Run with python -B tools/audit_release_history.py."""

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("runs/qualification")
BENCH = Path("../action-harness-worktrees/sim2claw/runs/physical_ab_20261211")
SOURCES = {
    "dec11-bench": BENCH / "in_place_benchmark_c2_20261211_1806/live_session/receipt.json",
    **{name: RUNS / "drag_v1" / name / "receipt.json" for name in ("direct-hold-01", "direct-roll-01")},
    **{name: RUNS / "reversal-boundary" / name / "receipt.json"
       for name in ("check-01", "check-02", *(f"trial-{i}" for i in range(1, 10)))},
}
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def counts(values):
    if not isinstance(values, list) or len(values) != 6 or any(type(x) is not int for x in values):
        raise ValueError("expected six raw integer counts")
    return values


def difference(a, b):
    if a is None or b is None:
        return None
    return [x - y for x, y in zip(counts(a), counts(b), strict=True)]


def summarize(receipt):
    trace = receipt.get("trace", receipt)
    release = trace.get("release") or {}
    start = receipt.get("before_passive", receipt.get("before")) or {}
    post = receipt.get("after_passive", receipt.get("after")) or {}
    for observation in (start, post):
        if observation.get("joints", JOINTS) != JOINTS:
            raise ValueError("inconsistent joint order")
    before = release.get("before") or {}
    origin = before.get("raw")
    rows = release.get("after") or []
    result = {
        "proof_class": receipt.get("proof_class"),
        "original_passed": receipt.get("passed"),
        "original_fault": receipt.get("fault"),
        "profile_sha256": trace.get("startup", receipt.get("registration", {})).get("follower_calibration_sha256"),
        "start_read_proof_class": start.get("proof_class"),
        "start_minus_goal_counts": difference(start.get("raw"), start.get("retained_goal_raw")),
        "pre_release_minus_start_counts": difference(origin, start.get("raw")),
        "pre_release_raw": origin,
        "post_read_proof_class": post.get("proof_class"),
        "post_read_raw": post.get("raw"),
        "post_read_torque": post.get("torque"),
        "post_minus_pre_counts": difference(post.get("raw"), origin),
        "post_goal_raw": post.get("retained_goal_raw"),
        "goal_change_since_start_counts": difference(post.get("retained_goal_raw"), start.get("retained_goal_raw")),
        "post_minus_goal_counts": difference(post.get("raw"), post.get("retained_goal_raw")),
        "release_errors": release.get("errors"),
        "sample_count": len(rows),
        "zero_torque_masks": sum(row.get("torque") == [0] * 6 for row in rows),
    }
    if origin is None or not rows or any(row.get("raw") is None for row in rows):
        return dict(result, status="missing_release_observations")
    delta = [difference(row["raw"], origin) for row in rows]
    peaks = [max(map(abs, axis)) for axis in zip(*delta, strict=True)]
    result.update(
        peak_abs_counts=peaks, last_minus_pre_counts=delta[-1],
        exceeded_six_counts=max(peaks) > 6,
    )
    t0 = release.get("release_call_started")
    times = [row.get("read_completed") for row in [before, *rows]]
    if t0 is None or None in times:
        return dict(result, status="missing_clock")
    if (not all(math.isfinite(t) for t in [t0, *times])
            or not times[0] <= t0 < times[1]
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("invalid release chronology")
    ms = [round((t - t0) * 1000, 3) for t in times]
    changes = {}
    for joint, values in zip(JOINTS, zip(*delta, strict=True), strict=True):
        if any(values):
            i = next(i for i, value in enumerate(values) if value)
            changes[joint] = {
                "first_change_bracket_ms": ms[i:i + 2],
                "range_counts": [min(0, *values), max(0, *values)],
                "first_peak_ms": ms[1 + max(range(len(values)), key=lambda j: abs(values[j]))],
            }
    return dict(
        result, status="observed" if len(rows) == 40 else "partial",
        read_window_ms=[ms[1], ms[-1]],
        max_gap_ms=round(max(b - a for a, b in zip(times, times[1:])) * 1000, 3),
        changes=changes,
    )


def audit(root=ROOT):
    sessions = {}
    for name, path in SOURCES.items():
        row = sessions[name] = {"source": str(path)}
        try:
            data = (root / path).read_bytes()
        except FileNotFoundError:
            row["status"] = "missing_receipt"
            continue
        row["sha256"] = hashlib.sha256(data).hexdigest()
        row.update(summarize(json.loads(data)))
    return {
        "proof_class": "offline_review_of_physical_diagnostics",
        "motion_authority": False,
        "joints": JOINTS,
        "scope": "Dec 12 releases with a pre-release baseline plus the preceding Dec 11 bench park. "
                 "No inference of independence or continuous stability. Activation failures are separate.",
        "timing": "Host read completions relative to release call start. First-change brackets span "
                  "the last unchanged and first changed observations. No interpolation. "
                  "The separate passive read is outside the timed series.",
        "sessions": sessions,
    }


if __name__ == "__main__":
    output = ROOT / RUNS / "release-review/history.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit(), indent=2, allow_nan=False) + "\n")
    print(output)
