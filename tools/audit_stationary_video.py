"""Offline, relative wrist-image motion around recorded gateway events.

Boxes are selected on a saved view. No device access, pose estimates
or motion authorization. An absent timestamp or track is missing evidence.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def index_times(rows):
    if len(rows) < 2 or any(type(row.get("frame")) is not int or row["frame"] != i
                            for i, row in enumerate(rows)):
        raise ValueError("Missing or reordered frames")
    source = ["source_pts_s" in r for r in rows]
    if any(source) and not all(source):
        raise ValueError("Mixed camera clocks")

    def times(key):
        values = [row[key] for row in rows]
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in values) or min(np.diff(values)) <= 0:
            raise ValueError("Invalid camera times")
        return np.asarray(values, float)

    host = times("host_monotonic_s")
    if not all(source):
        return host, "host_only", None
    pts = times("source_pts_s")
    lag = host - pts
    if lag.min() < 0 or lag.max() > 1:
        raise ValueError("Source and host timelines disagree")
    return pts, "source_pts", lag


def features(image, box):
    # Reference boxes use the 360 by 204 inspection thumbnails.
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > 360 or y+h > 204:
        raise ValueError("ROI outside the inspected frame")
    mask = np.zeros_like(image)
    mask[y*3:(y+h)*3, x*3:(x+w)*3] = 255
    return cv2.goodFeaturesToTrack(image, 60, .015, 5, mask=mask, blockSize=5)


def displacement(ref, frame, points):
    if points is None or len(points) < 6:
        return None
    kw = dict(winSize=(21, 21), maxLevel=3)
    fwd, good, _ = cv2.calcOpticalFlowPyrLK(ref, frame, points, None, **kw)
    rev, back, _ = cv2.calcOpticalFlowPyrLK(frame, ref, fwd, None, **kw)
    valid = ((good & back).ravel() == 1) & (np.linalg.norm((rev-points)[:, 0], axis=1) <= 1)
    delta = (fwd-points)[:, 0][valid]
    needed = max(6, math.ceil(.5*len(points)))
    if len(delta) < needed:
        return None
    # Rigid link rotation can be visible across the patch. Reject conflicting
    # motion of background features rather than averaging the two together.
    fit, inliers = cv2.estimateAffinePartial2D(points[valid], fwd[valid], ransacReprojThreshold=2.)
    if fit is None or not .8 < np.linalg.det(fit[:, :2]) < 1.25:
        return None
    keep = inliers.ravel().astype(bool)
    if keep.sum() < needed:
        return None
    return np.median(delta[keep], axis=0)


def window(cap, times, center, duration, arm_box, static_box, lag, video_pts):
    # The pre-event anchor is separated from the event by at least 150 ms.
    left = int(times.searchsorted(center-.15, side="right") - 1)
    right = int(times.searchsorted(center+duration))
    if left < 0 or right >= len(times) or times[left] > center or times[right] < center:
        raise ValueError("Camera interval incomplete")
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, left-8)):
        raise ValueError("Cannot seek to the reference")
    samples = []
    for i in range(left, right+1):
        # A variable-rate seek can land on an adjacent frame even if the
        # decoder reports the requested index. Match presentation times.
        while True:
            ok, frame = cap.read()
            delta_ms = cap.get(cv2.CAP_PROP_POS_MSEC) - 1000*video_pts[i]
            if not ok or not math.isfinite(delta_ms) or delta_ms > 3:
                raise ValueError(f"Video and index differ at frame {i} by {delta_ms} ms")
            if delta_ms >= -3:
                break
        image = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (1080, 612), interpolation=cv2.INTER_AREA)
        if i == left:
            ref = image
            arm = features(ref, arm_box)
            fixed = features(ref, static_box)
        a = displacement(ref, image, arm)
        b = displacement(ref, image, fixed)
        distance = None if a is None or b is None else float(np.linalg.norm(a-b))
        samples.append(dict(frame=i, pts_residual_ms=float(delta_ms), relative_ms=float((times[i]-center)*1000),
                            relative_motion_px=distance, fixed_px=None if b is None else float(np.linalg.norm(b))))
    valid = [s["relative_motion_px"] for s in samples if s["relative_motion_px"] is not None]
    return dict(samples=samples, missing=len(samples)-len(valid),
                peak_observed_px=max(valid) if len(valid)>1 else None,
                max_interval_ms=float(max(np.diff(times[left:right+1]))*1000),
                median_callback_lag_ms=None if lag is None else float(np.median(lag[left:right+1])*1000))


def inspect(path, start_roi, end_roi, fixed_roi, camera="logitech_overhead"):
    record = json.loads(path.read_text())
    trace = record.get("trace", record)
    reg = record.get("registration") or trace["startup"]
    start = reg["arm_goal_readback"]["phases"][0]["time"]
    release = trace["release"]
    stop = release["release_call_started"]
    folder = Path(record.get("camera_bundle") or path.parent) / camera
    index, video = folder/"frames.jsonl", folder/"video.mov"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    times, clock, lag = index_times(rows)
    video_pts = times-times[0] if clock == "source_pts" else np.array([s["video_pts_s"] for s in rows])
    if not np.all(np.isfinite(video_pts)) or min(np.diff(video_pts)) < .007:
        raise ValueError("Ambiguous video presentation times")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(times):
            raise ValueError("Video length does not match camera index")
        on = window(cap, times, start, .4, start_roi, fixed_roi, lag, video_pts)
        off = window(cap, times, stop, 1.15, end_roi, fixed_roi, lag, video_pts)
    finally:
        cap.release()
    raw = reg["follower_start_raw"]
    goals = reg["retained_goal_raw_before"]
    return dict(receipt=str(path), camera=camera, clock=clock, start_roi=start_roi, end_roi=end_roi, fixed_roi=fixed_roi,
                input_sha256={str(p):digest(p) for p in (path,index,video)},
                elbow_gap_counts=raw[2]-goals[2], first_phase=reg["arm_goal_readback"]["phases"][0]["phase"],
                release_elbow_peak_counts=max(abs(s["raw"][2]-release["before"]["raw"][2])
                                              for s in release["after"]),
                startup=on, release=off)


def audit(manifest, destination):
    cv2.setNumThreads(1)
    records = []
    for row in json.loads(manifest.read_text()):
        result = inspect(Path(row["receipt"]), row["start_roi"], row["end_roi"], row["fixed_roi"],
                         row.get("camera", "logitech_overhead"))
        records.append(result)
        print(len(records), result["elbow_gap_counts"], result["release_elbow_peak_counts"],
              [(round(w["peak_observed_px"],2) if w["peak_observed_px"] is not None else None,
                w["missing"],round(w["max_interval_ms"],1)) for w in (result["startup"],result["release"])],
              flush=True)
    output = dict(proof_class="video_replay", hardware_authority=False,
                  analysis_size=[1080,612], metric="median flow of arm features relative to static board features, px",
                  event="first recorded hold phase, not the goal write or electrical activation",
                  scope="sampled projection only, missing tracks and between-frame movement unknown",
                  source_sha256=digest(Path(__file__)), manifest_sha256=digest(manifest), records=records)
    with destination.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.manifest, args.output)
