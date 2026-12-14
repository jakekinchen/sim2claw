"""Estimate gripper displacement from raw encoders. Offline geometry only."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sim2claw.digital_follower import normalize_raw
from sim2claw.pendant_studio import PendantKinematicsService
from sim2claw.release_evidence import RAW_TOLERANCE, release_issue
from sim2claw.teleop_recording import _calibration_paths

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_motion_prediction import check, digest, tcp_mm


def inspect(receipt, inspection):
    run = json.loads(receipt.read_text())
    passive = json.loads(inspection.read_text())
    release = run["trace"]["release"]
    calib = _calibration_paths()["follower"]
    check(calib, run["before"]["profile_sha256"])
    samples = passive["samples"]
    if not samples or any(
        s["profile_sha256"] != digest(calib)
        or s["joints"] != run["before"]["joints"]
        or s["port"] != run["before"]["port"]
        or s["torque"] != [0] * 6
        or s["register_writes_sent"]
        or s["motion_commands_sent"]
        or s["proof_class"] != "physical_read_only"
        for _, s in samples
    ):
        raise ValueError("Expected the same passive follower and calibration")
    raw = np.array([s["raw"] for _, s in samples])
    latest = samples[-1][1]
    retained = np.array(latest["retained_goal_raw"])
    gap = raw[-1] - retained
    series = [
        release["before"]["raw"],
        *[row["raw"] for row in release["after"]],
        raw[-1],
        retained,
    ]
    cal = json.loads(calib.read_text())
    positions = np.array([normalize_raw(cal, q) for q in series])
    positions[:, :5] = np.deg2rad(positions[:, :5])
    positions[:, 5] /= 100
    tips = tcp_mm(PendantKinematicsService(), positions)
    return {
        "proof_class": "encoder_derived_forward_kinematics",
        "hardware_authority": False,
        "inputs": {
            str(p): digest(p)
            for p in (
                receipt,
                inspection,
                calib,
                Path(__file__),
                Path("tools/audit_motion_prediction.py"),
            )
        },
        "release_issue": release_issue(release, run["after"], historical=True),
        "passive_reads": len(samples),
        "passive_span_s": samples[-1][0] - samples[0][0],
        "passive_range_counts": np.ptp(raw, axis=0).tolist(),
        "measured_minus_retained_counts": gap.tolist(),
        "outside_start_tolerance": [
            j
            for j, v in zip(latest["joints"], gap, strict=True)
            if abs(v) > RAW_TOLERANCE
        ],
        "release_peak_tcp_mm": float(max(np.linalg.norm(tips[1:-2] - tips[0], axis=1))),
        "release_final_delta_xyz_mm": (tips[-3] - tips[0]).tolist(),
        "latest_vs_retained_tcp_mm": float(np.linalg.norm(tips[-2] - tips[-1])),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receipt", type=Path)
    ap.add_argument("inspection", type=Path)
    args = ap.parse_args()
    print(json.dumps(inspect(args.receipt, args.inspection), indent=2, allow_nan=False))
