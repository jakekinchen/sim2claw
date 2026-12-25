"""Offline adapter for recorded SO-101 bus writes.

Run with python -m sim2claw.control.goal_replay TELEMETRY [TELEMETRY ...].
For a split pickup, pass the telemetry.jsonl paths from the same transfer in
receipt order. Each run retains its own clock. A returned call is evidence of
a host write, never proof of servo motion, grasp or a pre-close prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .poses import JOINTS, JointCalibration, pose_raw_to_user


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def load_goal_replay(telemetry: Path) -> dict:
    """Check one complete paired recording and expose only returned sparse writes."""
    sidecar = telemetry.with_name("goal_events.jsonl")
    if not sidecar.is_file():
        raise ValueError(f"{telemetry.parent.name}: missing goal events, samples alone cannot prove writes")
    events = sidecar.read_bytes()
    samples = telemetry.read_bytes()
    try:
        return _decode(telemetry, events, samples)
    except (TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError(f"{telemetry.parent.name}: invalid goal recording ({exc})") from exc


def _decode(path: Path, events: bytes, samples: bytes) -> dict:
    rows = [json.loads(line) for line in events.splitlines()]
    header, end = rows[0], rows[-1]
    _require(header["kind"] == "start" and header["schema"] == "sim2claw.goal_events.v1", "schema")
    _require(header["run_id"] == path.parent.name and header["telemetry_file"] == path.name, "run binding")
    _require(end["kind"] == "end" and end["outcome"] == "completed", "incomplete run")
    _require(end["telemetry_sha256"] == hashlib.sha256(samples).hexdigest(), "telemetry digest")
    legacy = [json.loads(line) for line in samples.splitlines()]
    _require(_number(header["origin_monotonic_s"]), "clock origin")
    _require(all(r["segment"] == 0 and r["phase"] is None for r in (header, end)), "run boundary")
    calibration = {j: JointCalibration(**header["calibration"][j]) for j in JOINTS}
    for j, c in calibration.items():
        _require(c.name == j and c.is_gripper is (j == "gripper") and
                 all(type(v) is int for v in (c.range_min, c.range_max, c.drive_mode, c.id, c.homing_offset))
                 and c.range_min < c.range_max, "calibration")

    previous = 0.0
    for seq, row in enumerate(rows, 1):
        _require(type(row["seq"]) is int and row["seq"] == seq, "event sequence")
        _require(_number(row["t"]) and row["t"] >= previous and _number(row["timestamp"]), "event clock")
        previous = row["t"]
        if row["kind"] == "goal":
            if row["outcome"] == "coalesced":
                _require(row["end_t"] is row["end_timestamp"] is None, "coalesced timing")
            else:
                _require(row["outcome"] == "returned", "unconfirmed write")
                _require(_number(row["end_t"]) and row["end_t"] >= previous and
                         _number(row["end_timestamp"]), "write interval")
                previous = row["end_t"]
        if row["kind"] in ("goal", "encoder"):
            raw, user = ("goal_raw", "goal_deg") if row["kind"] == "goal" else ("raw", "measured_deg")
            ticks = row[raw]
            _require(isinstance(ticks, dict) and bool(ticks) and
                     all(j in calibration and type(v) is int for j, v in ticks.items()), "joint ticks")
            _require(row[user] == pose_raw_to_user(ticks, calibration), "calibrated values")

    # Consume the actual event grammar. Sequence numbers alone cannot prove
    # that every interpolation step, trim write and sampled encoder is present.
    pos, sampled, skipped = 1, 0, 0
    segments, writes, encoders = [], [], []
    while pos < len(rows) - 1:
        segment = rows[pos]
        phase, number = segment["phase"], len(segments) + 1

        def take(kind, stage=None, index=None, *, number=number, phase=phase):
            nonlocal pos
            row = rows[pos]
            _require(row["kind"] == kind and row["segment"] == number and row["phase"] == phase,
                     f"expected {kind} in segment {number}")
            if stage:
                _require(row["stage"] == stage and row["index"] == index, f"{stage} ordering")
            pos += 1
            return row

        segments.append(take("segment_start"))
        steps, active = segment["steps"], segment["goal_raw"]
        requested = segment["requested_deg"]
        _require(isinstance(phase, str) and phase and isinstance(active, dict) and active
                 and isinstance(requested, dict) and active.keys() <= requested.keys() <= calibration.keys()
                 and all(_number(v) for v in requested.values()), "segment targets")
        _require(type(steps) is int and steps > 0 and _number(segment["duration_s"])
                 and _number(segment["hz"]), "segment timing")
        start = take("encoder", "start", 0)
        _require(start["telemetry_step"] is None, "start sample")
        encoders.append(start)
        last = {j: segment["start_raw"][j] for j in active}
        before = len(writes)
        for i in range(1, steps + 1):
            goal = take("goal", "interpolate", i)
            _require(goal["goal_raw"].keys() == active.keys(), "active joints")
            if goal["outcome"] == "returned":
                writes.append(goal)
                last = goal["goal_raw"]
            else:
                _require(goal["goal_raw"] == last, "coalesced change")
                skipped += 1
            if rows[pos]["kind"] == "encoder":
                encoder = take("encoder", "interpolate", i)
                sample = legacy[sampled]
                sampled += 1
                _require(encoder["telemetry_step"] == sample["step"] == sampled and
                         encoder["timestamp"] == sample["encoder_timestamp"] and
                         _number(sample["t"]) and sample["t"] + 0.00005 >= encoder["t"] and
                         all(encoder[k] == sample[k] for k in ("phase", "raw", "measured_deg")), "encoder link")
                # Legacy targets include idle joints. Only this tick's active
                # joints can be checked against the sparse goal event.
                _require(all(sample["target_deg"][j] == value for j, value in goal["goal_deg"].items()),
                         "sampled target")
                encoders.append(encoder)
            else:
                _require(i not in (1, steps), "missing endpoint sample")
        _require(len(writes) > before and last == active, "segment endpoint")
        if rows[pos]["kind"] == "trim_start":
            take("trim_start")
            attempt = 0
            while rows[pos]["kind"] == "encoder":
                attempt += 1
                encoder = take("encoder", "trim", attempt)
                _require(encoder["telemetry_step"] is None, "trim sample")
                encoders.append(encoder)
                if rows[pos]["kind"] == "goal":
                    trim = take("goal", "trim", attempt)
                    _require(trim["outcome"] == "returned" and "gripper" not in trim["goal_raw"], "trim goal")
                    writes.append(trim)
            _require(take("trim_end")["outcome"] == "completed", "interrupted trim")
        _require(take("segment_end")["outcome"] == "completed", "interrupted segment")
    _require(segments and sampled == len(legacy) and end["returned_writes"] == len(writes), "coverage")
    return {
        "run_id": header["run_id"], "mode": header["mode"], "origin_monotonic_s": header["origin_monotonic_s"],
        "calibration": header["calibration"], "telemetry_sha256": end["telemetry_sha256"],
        "events_sha256": hashlib.sha256(events).hexdigest(), "segments": segments, "writes": writes,
        "encoders": encoders, "coalesced": skipped, "trim_writes": sum(r["stage"] == "trim" for r in writes),
        "preclose_forecast_eligible": False,
    }


def pickup_summary(runs: list[dict]) -> dict | None:
    """Compare one close and lift without splicing relative times across runs."""
    _require(len({r["run_id"] for r in runs}) == len(runs), "duplicate run")
    _require(all(r["mode"] == runs[0]["mode"] and r["calibration"] == runs[0]["calibration"]
                 for r in runs), "incompatible runs")
    parts = [(run, seg) for run in runs for seg in run["segments"]]
    phases = [seg["phase"] for _, seg in parts]
    if "grasp_close" not in phases or "lift" not in phases:
        return None
    close = phases.index("grasp_close")
    _require(phases.count("grasp_close") == phases.count("lift") == 1 and phases.index("lift") == close + 1,
             "ambiguous pickup")

    def gripper(index):
        run, seg = parts[index]
        return [w for w in run["writes"] if w["segment"] == seg["segment"] and "gripper" in w["goal_deg"]]

    def first_write(index):
        run, _ = parts[index]
        w = gripper(index)[0]
        return {"run_id": run["run_id"], "phase": w["phase"], "start_s": w["t"], "returned_s": w["end_t"]}

    onset = close - 1 if close and phases[close - 1] == "grasp_approach" else close
    _require(gripper(close) and gripper(onset), "missing gripper writes")
    closed = gripper(close)[-1]["goal_deg"]["gripper"]
    lift = [w["goal_deg"]["gripper"] for w in gripper(close + 1)]
    # A partial lift with no gripper write does not demonstrate a held aperture.
    return {
        "first_closing_phase_write": first_write(onset), "first_close_write": first_write(close),
        "close_requested_pct": parts[close][1]["requested_deg"]["gripper"],
        "close_returned_pct": closed, "lift_gripper_writes": len(lift),
        "lift_peak_minus_close_pp": max(lift) - closed if lift else None,
        "reopening_commanded": max(lift) > closed if lift else None,
        "preclose_forecast_eligible": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        runs = [load_goal_replay(path) for path in args.telemetry]
        print(json.dumps({"pickup": pickup_summary(runs), "runs": runs}, allow_nan=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
