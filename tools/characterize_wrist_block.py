"""Freeze or evaluate a wrist-only diagnostic. This tool never controls any hardware."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from sim2claw.digital_follower import normalize_raw, validate_program
from sim2claw.pendant_motion import DEFAULT_SYSID_V2_MODEL, STS3215ActuatorPlant
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from sim2claw.teleop_recording import _calibration_paths

COUNT = 360 / 4095
MODEL = "08aec20fa57a73fa1220c9c344d9b88e948ee523cbab88b0821ebddf6295824f"
SEED = 120126


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def design():
    amps = [-12, -10, -6, 6, 10, 12]
    random.Random(SEED).shuffle(amps)
    offsets = [0.0] * 9
    spans = []
    for amp in amps:
        start = len(offsets) - 1
        # 750 ms smooth approach, 400 ms hold, 750 ms reversal, 750 ms final hold.
        f = np.arange(1, 16) / 15
        rise = amp * f * f * (3 - 2 * f)
        offsets.extend([*rise, *([float(amp)] * 8), *(amp - rise), *([0.0] * 15)])
        spans.append(
            {
                "counts": amp,
                "start": start,
                "top": start + 23,
                "returned": start + 38,
                "end": start + 53,
            }
        )
    return np.array(offsets), spans


def preview(baseline):
    b = json.loads(baseline.read_text())
    cap = _calibration_paths()["follower"]
    if not (
        b["proof_class"] == "physical_read_only"
        and b["all_six_torque_off"]
        and b["torque"] == [0] * 6
        and sha(cap) == b["profile_sha256"] == RECALIBRATED_FOLLOWER_PROFILE
        and sha(DEFAULT_SYSID_V2_MODEL) == MODEL
    ):
        raise ValueError("Inactive calibrated baseline and pinned model required")
    if np.max(np.abs(np.subtract(b["raw"], b["retained_goal_raw"]))) > 6:
        raise ValueError("Starting offset outside direct-controller limits")
    cal = json.loads(cap.read_text())
    q = normalize_raw(cal, b["raw"])
    u = normalize_raw(cal, b["retained_goal_raw"])
    offsets, spans = design()
    targets = np.tile(u, (len(offsets), 1))
    targets[:, 4] += offsets * COUNT
    route = SyncRoute(b["profile_sha256"], allow_folded_rest_departure=False)
    limits = np.rad2deg(route.limits)
    limits[5] = [0, 100]
    route.check(q, u, lambda: None)
    check = validate_program(targets, *limits.T, route)
    plant = STS3215ActuatorPlant(q)
    forecast = [plant.step(u, 0.75).tolist()]
    for j, row in enumerate(targets[1:]):
        plant.step(targets[j], 0.047)
        pos = plant.step(row, 0.003)
        forecast.append(pos.tolist())
        route.check_observation(pos)
        route.check(pos, row, lambda: None)
    route.check(np.array(forecast[-1]), q, lambda: None)
    guard = [0.65, 0.65, 0.65, 0.65, 2.0, 0.6]
    if np.any(abs(np.asarray(forecast) - q) > guard):
        raise ValueError("Predicted excursion past diagnostic limits")
    sources = [Path(__file__), baseline, cap, DEFAULT_SYSID_V2_MODEL] + [
        Path("src/sim2claw") / (s + ".py")
        for s in [
            "physical_gateway",
            "sync_route",
            "digital_follower",
            "agent_control",
            "current_workcell",
            "pendant_motion",
        ]
    ]
    return {
        "proof_class": "simulation",
        "motion_authority": False,
        "seed": SEED,
        "hz": 20,
        "start": b,
        "measured": q.tolist(),
        "limits": guard,
        "wrist_error_stop_deg": 0.75,
        "max_callback_lateness_s": 0.035,
        "spans": spans,
        "targets": targets.tolist(),
        "predicted": forecast,
        "route": check,
        "sha256": {str(p): sha(p) for p in sources},
    }


def metrics(q, span):
    sign = np.sign(span["counts"])
    a, b, c = span["start"], span["top"], span["end"]
    out = sign * (q[b] - q[a]) / COUNT
    back = sign * (q[b] - q[c]) / COUNT
    return {
        "out_counts": float(out),
        "return_counts": float(back),
        "residual_counts": float(out - back),
        "returned_two_counts": bool(
            np.all(sign * (q[b] - q[c - 2 : c + 1]) / COUNT >= 2 - 1e-6)
        ),
    }


def score(plan, rec, binding):
    if (
        rec.get("prediction_sha256") != binding
        or rec.get("fault")
        or rec.get("proof_class") != "physical_wrist_characterization"
    ):
        raise ValueError("Unbound, failed or nonphysical receipt")
    t = rec["trace"]
    samples = t["samples"]
    if not (
        rec["sent_samples"] == len(samples) == len(plan["targets"]) - 1
        and rec["after"]["all_six_torque_off"]
        and t["release"]["all_off_sampled"]
        and not t["release"]["errors"]
        and t["startup"]["follower_start_raw"] == plan["start"]["raw"]
        and t["startup"]["digital_leader_seed_raw"]
        == plan["start"]["retained_goal_raw"]
    ):
        raise ValueError("Partial or unmatched session")
    stamps = np.array(
        [
            [
                s["observability_timestamps"][
                    "follower_" + k + "_completed_monotonic_seconds"
                ]
                for k in ["command_call", "position_read"]
            ]
            for s in samples
        ]
    )
    if not np.isfinite(stamps).all() or np.any(np.diff(stamps.ravel()) <= 0):
        raise ValueError("Clock mismatch")
    actual = np.array(
        [t["startup"]["loaded_settle"][-1]["position"]] + [s["actual"] for s in samples]
    )
    pred = np.array(plan["predicted"])
    commands = np.array([s["command"] for s in samples])
    if not (
        actual.shape == pred.shape
        and np.isfinite(actual).all()
        and np.allclose(commands, plan["targets"][1:], atol=1e-6, rtol=0)
    ):
        raise ValueError("Actual command path diverged from frozen path")
    err = abs(actual[1:, 4] - pred[1:, 4])
    return {
        "proof_class": "single_session_physical_diagnostic",
        "p95_deg": float(np.percentile(err, 95)),
        "max_deg": float(max(err)),
        "mae_deg": float(np.mean(err)),
        "max_write_gap_ms": float(1000 * max(np.diff(stamps[:, 0]))),
        "all_off": True,
        "cycles": [
            {
                "counts": s["counts"],
                "observed": metrics(actual[:, 4], s),
                "forecast": metrics(pred[:, 4], s),
            }
            for s in plan["spans"]
        ],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "file", type=Path, help="Passive baseline, or frozen preview when scoring"
    )
    ap.add_argument("--receipt", type=Path)
    args = ap.parse_args()
    report = (
        score(
            json.loads(args.file.read_text()),
            json.loads(args.receipt.read_text()),
            sha(args.file),
        )
        if args.receipt
        else preview(args.file)
    )
    print(json.dumps(report, indent=2, allow_nan=False))
