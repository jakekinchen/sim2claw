"""Offline roll-axis sensitivity and historical checks. No devices, tuning or motion."""

import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from sim2claw.pendant_motion import STS3215ActuatorPlant

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.audit_motion_prediction import (
    FORGE,
    MODEL_SHA,
    SPLIT_SHA,
    PendantReplay,
    check,
    digest,
)

BENCH = FORGE / "outputs/sysid/so101_physical_bench_v2"
TRIAL = ROOT / "runs/qualification/drag_v1"
C = 360 / 4095
ROLL = 4


def settled_limits(deadband, bias):
    """Signed goal minus measured position within which roll velocity is zero."""
    return {
        "lower_deg": -deadband - bias,
        "upper_deg": deadband - bias,
        "reversal_deg": 2 * deadband,
    }


def summary(errors):
    e = np.abs(errors)
    return {
        "mae": float(np.mean(e)),
        "p95": float(np.percentile(e, 95)),
        "max": float(np.max(e)),
    }


def plateaus(u, t):
    """Constant command spans following an approach. Exclude initial state."""
    starts = np.r_[0, np.flatnonzero(np.abs(np.diff(u)) > 1e-6) + 1, len(u)]
    for left, right in itertools.pairwise(starts[1:]):
        end = right - 1
        if t[end] - t[left] >= 0.35:
            yield int(left), int(end)


def quantized(u):
    """Sensitivity only. Mimic LeRobot DEGREES conversion on floating roll targets."""
    return (np.trunc(u * 4095 / 360 + 2047.5) - 2047.5) * C


def features(trajectory, sign):
    signed = sign * (np.asarray(trajectory) - trajectory[0]) / C
    peak = float(max(signed))
    return {
        "peak_counts": peak,
        "final_counts": float(signed[-1]),
        "recovered_counts": peak - float(signed[-1]),
    }


def simulate(payload, q, rows, wire=False):
    plant = STS3215ActuatorPlant(q, model_payload=payload)
    targets = np.array(rows, dtype=float)
    if wire:
        targets[:, ROLL] = quantized(targets[:, ROLL])
    plant.step(targets[0], 0.75)
    result = [q[ROLL]]
    for prior, cur in itertools.pairwise(targets):
        plant.step(prior, 0.047)
        result.append(plant.step(cur, 0.003)[ROLL])
    return np.array(result)


def trial_analysis(plan, receipt, variants):
    if (
        receipt.get("fault")
        or receipt["sent_samples"] != 60
        or len(receipt["readbacks"]) != 61
        or not receipt["after"]["all_six_torque_off"]
        or not receipt["trace"]["release"]["all_off_sampled"]
    ):
        raise ValueError("Incomplete roll trial")
    q = np.array(receipt["trace"]["startup"]["follower_start_degrees"])
    actual = np.array([row["measured"][ROLL] for row in receipt["readbacks"]])
    if actual[0] != q[ROLL]:
        raise ValueError("Initial state drift")
    targets = np.asarray(plan["targets"])
    original = np.asarray(plan["predicted"])[:, ROLL]
    report = {"observed": features(actual, 1), "variants": {}}
    for name, model in variants.items():
        pred = simulate(model, q, targets, name == "integer_goal")
        if name == "production":
            np.testing.assert_allclose(pred, original, rtol=0, atol=1e-9)
        report["variants"][name] = dict(
            **features(pred, 1), error_deg=summary(actual[1:] - pred[1:])
        )
    wave = (targets[:, ROLL] - targets[0, ROLL]) / (12 * C)
    np.testing.assert_allclose([max(wave), wave[-1]], [1, 0], atol=1e-9)
    sweep = []
    for n in range(-36, 37):
        u = targets.copy()
        u[:, ROLL] = targets[0, ROLL] + wave * n * C
        path = simulate(variants["production"], q, u)
        sweep.append(dict(excursion_counts=n, **features(path, 1 if n >= 0 else -1)))
    report["sweep"] = sweep
    return report


def bench_analysis(motion, variants):
    u = np.rad2deg(motion.command_q[:, ROLL])
    y = np.rad2deg(motion.actual_q[:, ROLL])
    tc, te = motion.t_cq_s, motion.t_aq_s
    if len(tc) + 1 != len(te) or np.any(tc > te[1:]) or np.any(te[:-1] >= tc):
        raise ValueError("Need one ordered write and read per tick")
    pred = {}
    for name, model in variants.items():
        cmd = motion.command_q.copy()
        if name == "integer_goal":
            cmd[:, ROLL] = np.deg2rad(quantized(u))
        pred[name] = np.rad2deg(
            PendantReplay(model).rollout(te, tc, cmd, motion.actual_q[0])[:, ROLL]
        )
    # The first observation seeds the replay. Command j precedes reading j+1.
    y = y[1:]
    pred = {k: v[1:] for k, v in pred.items()}
    spans = []
    for i, j in plateaus(u, tc):
        # Use the final encoder sample at each hold, regardless of whether it settled.
        spans.append(
            {
                "first": i,
                "last": j,
                "hold_s": tc[j] - tc[i],
                "approach": int(np.sign(u[i] - u[i - 1])),
                "command": u[i],
                "measured": y[j],
                "residual": y[j] - u[i],
                "predicted": {k: v[j] for k, v in pred.items()},
            }
        )
    return {
        "samples": len(y),
        "all_after_seed_deg": {k: summary(y - v) for k, v in pred.items()},
        "hold_ends_deg": {
            k: summary(np.array([s["measured"] - s["predicted"][k] for s in spans]))
            for k in pred
        },
        "holds": spans,
    }


def historical_pair(payload, first, second):
    """Earlier, lower-cap test with the wrist alone powered. Different calibration."""
    series = []
    for item in [first, second]:
        rows = item["action"]["samples"]
        if (
            not item["passed"]
            or len(rows) != 201
            or any(
                s["torque"] != [0, 0, 0, 0, 1, 0] or s["caps"][4] != 50 for s in rows
            )
        ):
            raise ValueError("Unmatched old test conditions")
        series.append(np.array([[s["t"], s["goals"][4], s["raw"][4]] for s in rows]))
    a, b = series
    np.testing.assert_array_equal(a[:, :2], b[:, :2])
    if a[0, 2] != b[0, 2]:
        raise ValueError("Different start")
    # Transfer diagnostic only. The current plant has no input for the old drive
    # cap. Center all positions at the measured start since roll is independent.
    q = np.zeros(6)
    plant = STS3215ActuatorPlant(q, model_payload=payload)
    modeled = [0.0]
    for prior, current in itertools.pairwise(a):
        q[ROLL] = (prior[1] - a[0, 2]) * C
        modeled.append(plant.step(q, current[0] - prior[0])[ROLL] / C)
    return {
        "max_between_run_counts": max(abs(a[:, 2] - b[:, 2])),
        "samples": len(a),
        "legs": [
            {
                "start_s": a[i, 0],
                "end_s": a[j, 0],
                "command_counts": a[j, 1] - a[i, 1],
                "observed_counts": [v[j, 2] - v[i, 2] for v in series],
                "current_model_approx_counts": modeled[j] - modeled[i],
                "range_counts": [np.ptp(v[i : j + 1, 2]) for v in series],
            }
            for i, j in zip([0, 70, 140, 180], [70, 140, 180, 200], strict=True)
        ],
    }


def main():
    model = BENCH / "candidate_actuator_model.json"
    split = BENCH / "frozen_split.json"
    check(model, MODEL_SHA)
    check(split, SPLIT_SHA)
    paths = [
        model,
        split,
        Path(__file__),
        ROOT / "tools/audit_motion_prediction.py",
        ROOT / "src/sim2claw/pendant_motion.py",
    ]

    def load(p):
        paths.append(p)
        return json.loads(p.read_text())

    plan = TRIAL / "roll-only-prediction.json"
    receipt = load(TRIAL / "direct-roll-01/receipt.json")
    check(plan, receipt["prediction_sha256"])
    design = load(plan)
    if design["model"] != MODEL_SHA:
        raise ValueError("Unexpected model")
    payload = load(model)["model"]
    params = payload["per_joint"]["wrist_roll"]
    variants = {"production": payload, "integer_goal": payload}
    for key in ("deadband", "bias"):
        v = copy.deepcopy(payload)
        v["per_joint"]["wrist_roll"][key] = 0
        variants["without_" + key] = v
    limits = settled_limits(*np.rad2deg([params["deadband"], params["bias"]]))
    report = {
        "scope": "offline analysis only, unmodified model, separate single-factor sensitivities",
        "count_deg": C,
        "parameters": params,
        "limits": limits,
        "physical_roll_trial_and_simulation": trial_analysis(design, receipt, variants),
    }
    sys.path[:0] = [str(FORGE), str(FORGE / "src")]
    from worlds.so101_anchor_sysid.dataset import load_motion_parquet

    paths.append(FORGE / "worlds/so101_anchor_sysid/dataset.py")
    report["heldout_replays"] = {}
    for item in load(split)["test_motions"]:
        source = (
            FORGE
            / "outputs/raw_intake/physical_so101_bench_parquet_v2"
            / item["relpath"]
        )
        paths.append(source)
        check(source, item["sha256"])
        motion = load_motion_parquet(
            source,
            motion_id=item["motion_id"],
            split="test",
            sha256=item["sha256"],
            require_all_auxiliary=False,
        )
        report["heldout_replays"][item["motion_id"]] = bench_analysis(motion, variants)
    report["older_pose_repetition"] = historical_pair(
        payload,
        *[
            load(ROOT / "runs/sync-button" / sub / "one-shot/receipt.json")
            for sub in [
                "id5-digital-follow-20261205/park-0854",
                "wrist-repeat-YXIz4FWQ",
            ]
        ],
    )
    wide = ROOT / "runs/kinex-wrist19-qyht9X"
    holds = load(wide / "result.json")["holds"]
    start, top, end = [
        holds[k]["median_actual_deg_pct"][ROLL]
        for k in ["initial", "rolled", "returned"]
    ]
    report["older_wide_arc"] = {
        "request_deg": load(wide / "plan.json")["pose_deltas"]["rolled"][ROLL],
        "peak_hold_change_deg": top - start,
        "return_residual_deg": end - start,
        "recovery_fraction": (top - end) / (top - start),
    }
    report["sha256"] = {str(p): digest(p) for p in paths}
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
