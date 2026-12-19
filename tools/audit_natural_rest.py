"""Offline check of SO-101 rest observations and distinct release events."""
import argparse
from datetime import datetime, UTC
import hashlib
import json
from pathlib import Path

from sim2claw.digital_follower import NATURAL_REST_RAW, natural_rest_observation
from sim2claw.release_evidence import RAW_TOLERANCE, release_issue
from sim2claw.scene import ROBOT_JOINTS
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE


def passive_window(samples):
    """One sparse stationary window. No claim about unsampled time or release."""
    if len(samples) < 2:
        raise ValueError("Missing passive observations")
    first = samples[0][1]
    last = None
    for stamp, row in samples:
        if (type(stamp) not in (int, float) or not 0 < stamp < float("inf")
                or last is not None and stamp <= last):
            raise ValueError("Incomplete passive chronology")
        last = stamp
        if (not row.get("port") or row["port"] != first["port"]
                or row.get("joints") != list(ROBOT_JOINTS) or row.get("profile_sha256") != PROFILE
                or natural_rest_observation(row, PROFILE) is None):
            raise ValueError("Unverified passive observation")
    return {
        "samples": len(samples), "span_s": last - samples[0][0],
        "max_gap_s": max(b[0]-a[0] for a, b in zip(samples, samples[1:])),
        "exact_pose_matches": sum(row["raw"] == list(NATURAL_REST_RAW) for _, row in samples),
        "peak_range_counts": [max(axis)-min(axis) for axis in zip(*(s["raw"] for _, s in samples), strict=True)],
        "unchanged_goals": all(r["retained_goal_raw"] == first["retained_goal_raw"] for _, r in samples),
        "initial_goals": first["retained_goal_raw"],
    }


def release_record(data):
    """Count a post-release read once. Preserve failed/short releases as evidence."""
    trace = data.get("trace", data)
    startup = trace.get("startup") or trace.get("registration") or {}
    release = trace.get("release")
    if not release:
        return {"status": "no_release"}
    profile = startup.get("follower_calibration_sha256")
    if profile != PROFILE or data.get("profile_sha256", profile) != PROFILE:
        raise ValueError("Unmatched release calibration")
    post = data.get("after_passive") or data.get("after")
    entry = {"samples": len(release.get("after") or []),
             "historical_issue": release_issue(release, post, historical=True),
             "current_issue": release_issue(release, post)}
    comparison = natural_rest_observation(post, profile)
    if comparison is None:
        return dict(entry, status="no_verified_post_read")
    d = comparison["measured_minus_reference_counts"]
    return dict(entry, status="observed", post_minus_rest_counts=d,
                before=release["before"]["raw"],
                exact=not any(d), within_six=max(map(abs, d)) <= RAW_TOLERANCE)


def audit(root, latest):
    inputs = {}

    def read(path, expected=None):
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"Receipt changed at {path}")
        inputs[str(path)] = digest
        return json.loads(payload)

    q = root / "runs/qualification"
    windows = {}
    first_stamp = None
    ports = set()
    for name in ("release-review/passive-1797134881556331000", "autonomous-dec13/passive-1797144000305741000",
                 "rest-reconciliation-dec13/passive-1797144823007351000", "stationary-audit-dec13/passive-1797147184632807000"):
        data = read(q / (name + ".json"))
        if not windows:
            first_stamp = datetime.fromisoformat(data["date"])
        windows[name] = passive_window(data["samples"])
        ports.add(data["samples"][0][1]["port"])
    earlier = q / "transition-dec13/1797182653689850000"
    if latest.resolve() == earlier.resolve():
        raise ValueError("Repeated inspection directory")
    for folder in (earlier, latest):
        rows = [read(folder / f"passive-{i}.json") for i in range(4)]
        windows[folder.name] = passive_window([(r["time_ns"] / 1e9, r) for r in rows])
        ports.add(rows[0]["port"])
        if folder == earlier:
            previous_window_end = rows[-1]["time_ns"]
        elif rows[0]["time_ns"] <= previous_window_end:
            raise ValueError("Reused or out-of-order inspection")
    if len(ports) != 1:
        raise ValueError("Follower changed between windows")
    last_stamp = datetime.fromtimestamp(rows[-1]["time_ns"] / 1e9, UTC)
    paths = {p.resolve(): None for p in (root.parent / "world-forge/outputs/raw_intake/physical_so101_bench").glob(
        "*20261210T*/metadata.json")}
    if not paths:
        raise ValueError("Missing December 10 archive")
    for item in read(q / "adaptive-start-dec13/history.json")["rows"]:
        paths[(root / item["path"]).resolve()] = item["sha256"]
    for item in read(q / "release-review/history.json")["sessions"].values():
        paths[(root / item["source"]).resolve()] = item["sha256"]
    releases = {}
    seen = set()
    for path, digest in sorted(paths.items()):
        data = read(path, digest)
        trace = data.get("trace", data)
        release = trace.get("release")
        if release:
            signature = json.dumps(release, sort_keys=True)
            if signature in seen:
                raise ValueError("Duplicate release trace")
            seen.add(signature)
        releases[str(path)] = release_record(data)
    observed = [row for row in releases.values() if row["status"] == "observed"]
    incident = releases[str((q / "reversal-boundary/trial-9/receipt.json").resolve())]["before"]
    similar = [row for row in observed if all(
        abs(a - b) <= RAW_TOLERANCE for a, b in zip(row["before"], incident, strict=True)
    )]
    summary = {
        "window_samples": sum(w["samples"] for w in windows.values()),
        "reference_matches": sum(w["exact_pose_matches"] for w in windows.values()),
        "same_goals": all(w["unchanged_goals"] and w["initial_goals"] == rows[-1]["retained_goal_raw"]
                          for w in windows.values()),
        "first_window_utc": first_stamp.isoformat(), "last_read_utc": last_stamp.isoformat(),
        "span_hours": (last_stamp-first_stamp).total_seconds()/3600,
        "records": len(paths), "unique_release_traces": len(seen),
        "verified_post_reads": len(observed),
        "exact_post_matches": sum(r["exact"] for r in observed),
        "within_six_post_matches": sum(r["within_six"] for r in observed),
        "within_six_of_trial_9_before_release": len(similar),
        "near_rest_after_similar_release": sum(r["within_six"] for r in similar),
        "current_release_passes": sum(r["current_issue"] is None for r in observed),
    }
    for p in (Path(__file__), *(root/"src/sim2claw"/f"{s}.py" for s in ("digital_follower", "release_evidence", "sync_route"))):
        inputs[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(proof_class="offline_review_of_physical_observations", hardware_authority=False,
                reference=list(NATURAL_REST_RAW), profile_sha256=PROFILE, summary=summary,
                windows=windows, releases=releases, sha256=inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inspection", type=Path, help="Directory with four timestamped passive reads")
    args = parser.parse_args()
    print(json.dumps(audit(Path(__file__).resolve().parents[1], args.inspection), indent=2, allow_nan=False))
