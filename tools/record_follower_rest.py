"""Bounded stationary SO-101 observation. Only the gateway can open the follower."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from sim2claw import digital_follower as df
from sim2claw.physical_gateway import inspect_isolated_servo_read_only
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE
from sim2claw.sync_session import exclusive_session
from sim2claw.teleop_recording import _calibration_paths


def collect(directory):
    directory.mkdir(parents=True, exist_ok=False)
    with exclusive_session(df.ROOT):
        port, profile = df.follower_endpoint()
        calibration = _calibration_paths()["follower"]
        df.require(profile == PROFILE == sha256(calibration.read_bytes()).hexdigest(),
                   "Follower calibration changed")
        df.require(port.startswith("/dev/cu.usbmodem") and Path(port).name == port[len("/dev/"):],
                   "Expected local USB follower")
        alias = port.replace("/cu.", "/tty.")
        owner = subprocess.run(["/usr/sbin/lsof", "-nP", "-t", port, alias],
                               capture_output=True, text=True, timeout=3)
        df.require(owner.returncode == 1 and not owner.stdout.strip() and not owner.stderr.strip(),
                   "Cannot establish exclusive follower access")
        start = datetime.now(timezone.utc).isoformat()
        report = inspect_isolated_servo_read_only(
            port, df.FOLLOWER_ADAPTER_SERIAL, candidate_ids=(1, 2, 3, 4, 5, 6),
            include_configuration=True, trace_rest=True,
        )
        report.update(started_utc=start, closed_utc=datetime.now(timezone.utc).isoformat(),
                      profile_sha256=profile)
        raw = directory / "inspection.json"
        raw.write_text(json.dumps(report, allow_nan=False) + "\n")
    summary = summarize(report)
    summary["inspection_sha256"] = sha256(raw.read_bytes()).hexdigest()
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def summarize(report):
    """Separate coverage from anomalies, including those that later cleared."""
    trace = report["rest_trace"]
    rows = trace["samples"]
    complete = [r for r in rows if "end" in r]
    issue = trace["issue"]
    obs = None
    try:
        obs = df.read_follower_passive(report["port"], inspect=lambda *a, **kw: report)
        obs.update(profile_sha256=report["profile_sha256"], joints=list(df.ROBOT_JOINTS))
    except df.PhysicalGatewayError as exc:
        issue = issue or str(exc)
    if not obs or not obs["all_six_torque_off"] or len(complete) != trace["expected_samples"]:
        issue = issue or "Incomplete stationary trace"
    summary = dict(
        proof_class="physical_read_only", hardware_authority=False, powered_start_attempted=False,
        release_observed=False, started_utc=report["started_utc"], closed_utc=report["closed_utc"],
        inventory=obs, completed_sweeps=len(complete), expected_sweeps=trace["expected_samples"],
        issue=issue, current_events=trace.get("current_events"),
        last_attempted_read=rows[-1]["reads"][-1] if rows and "end" not in rows[-1] else None,
        ping_packets=sum(p[4] == 1 for p in report["transmitted_packets"]),
        read_packets=sum(p[4] == 2 for p in report["transmitted_packets"]),
        port_closed=report["port_closed"],
    )
    if complete:
        summary.update(
            duration_s=complete[-1]["end"] - complete[0]["start"],
            max_sweep_ms=1000 * max(r["end"] - r["start"] for r in complete),
            initial_goal_feedback_raw=[int.from_bytes(bytes(r["data"][11:13]), "little")
                                       for r in complete[0]["reads"][1::2]],
        )
    if len(complete) >= 2:
        summary["max_same_register_gap_ms"] = 1000 * max(
            y["end"] - x["end"] for a, b in zip(complete, complete[1:])
            for x, y in zip(a["reads"], b["reads"], strict=True)
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-only", action="store_true", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    result = collect(parser.parse_args().directory)
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["issue"] else 0)
