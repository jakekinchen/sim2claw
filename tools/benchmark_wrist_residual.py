"""Offline wrist residual experiment. No device access or deployment.

~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/benchmark_wrist_residual.py runs/qualification/wrist-residual/v1
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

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
from tools.audit_wrist_reversals import BENCH, ROLL, TRIAL, plateaus, summary

DATA = FORGE / "outputs/raw_intake/physical_so101_bench_parquet_v2"
MODEL = BENCH / "candidate_actuator_model.json"
SPLIT = BENCH / "frozen_split.json"
PLAN = TRIAL / "roll-only-prediction.json"
ROLL_TRACE = TRIAL / "direct-roll-01/receipt.json"
SEED = 20261212
LAGS = (0, 1, 2, 4, 8)
WIDTH = 48
ALPHA = 10.0
MIN_GAIN = 0.05
MODES = ("plant", "lag_ridge", "echo_state")


def validate_split(split):
    items = split["train_motions"] + split["test_motions"]
    if any(
        len({item[k] for item in items}) != 6
        for k in ("motion_id", "sha256", "relpath")
    ):
        raise ValueError("Duplicate or incomplete recording split")
    for group, n in [("train", 4), ("test", 2)]:
        rows = split[group + "_motions"]
        if len(rows) != n or any(row["split"] != group for row in rows):
            raise ValueError("Unexpected membership")


def design():
    check(MODEL, MODEL_SHA)
    check(SPLIT, SPLIT_SHA)
    split = json.loads(SPLIT.read_text())
    validate_split(split)
    prov = json.loads(MODEL.read_text())["provenance"]
    if any(prov[k] != split[k] for k in ["split_sha256", "revision", "dataset_id"]):
        raise ValueError("Plant and split mismatch")
    check(DATA / "manifest.json", prov["manifest_sha256"])
    paths = [
        MODEL,
        SPLIT,
        PLAN,
        ROLL_TRACE,
        Path(__file__).resolve(),
        ROOT / "uv.lock",
        ROOT / "src/sim2claw/pendant_motion.py",
        ROOT / "tools/audit_motion_prediction.py",
        ROOT / "tools/audit_wrist_reversals.py",
        FORGE / "worlds/so101_anchor_sysid/dataset.py",
    ]
    return {
        "scope": "Offline roll-axis replay. These two held-out recordings have been inspected in earlier work. No deployment or authority.",
        "sha256": {str(p): digest(p) for p in paths},
        "split": split,
        "seed": SEED,
        "width": WIDTH,
        "alpha": ALPHA,
        "lags": LAGS,
        "numpy": np.__version__,
        "runtime": sys.version,
        "baselines": MODES[:2],
        "candidate": MODES[2],
        "decision": f"On EACH test recording improve trajectory MAE at least {MIN_GAIN:.0%} versus both baselines. No regression in p95 or hold-end MAE versus either. Report peak separately.",
        "scoring": "CPU float32 angles in degrees excluding seed. All constant command spans >=350 ms after a change, final read of each span. Dec 12 trial is diagnostic only.",
    }


def features(u, plant, dt):
    """Only commands, replayed wrist and inter-read time available through each sample."""
    if len(plant) != len(u) + 1 or len(dt) != len(u) or not np.all(dt > 0):
        raise ValueError("Misaligned command and read clocks")
    previous = np.r_[plant[0], u[:-1]]
    movement = np.diff(plant)
    distance = previous - plant[1:]
    x = np.column_stack(
        [
            plant[1:] / 90,
            (u - previous) / 3,
            movement / 3,
            distance,
            np.tanh(distance / 0.5),
            np.tanh(movement / 0.1),
            (dt - 0.05) / 0.01,
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return np.clip(x, -4, 4).astype(np.float32)


def reservoir():
    rng = np.random.default_rng(SEED)
    # Orthogonal recurrent weights scaled below unity. No learned initial state.
    recurrent = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))[0] * 0.90
    drive = rng.normal(scale=0.6 / np.sqrt(7), size=(WIDTH, 7))
    return drive.astype(np.float32), recurrent.astype(np.float32)


def contexts(x, drive, recurrent):
    # Zero-pad each recording separately. The nonlinear model adds hidden state
    # to exactly the finite command history available to the linear regression.
    lagged = np.hstack([np.pad(x, ((lag, 0), (0, 0)))[: len(x)] for lag in LAGS])
    state = np.zeros(len(drive), dtype=np.float32)
    hidden = []
    for row in x:
        state = 0.6 * state + 0.4 * np.tanh(drive @ row + recurrent @ state)
        hidden.append(state)
    return {"lag_ridge": lagged, "echo_state": np.column_stack((lagged, hidden))}


def fit(sequences):
    drive, recurrent = reservoir()
    matrices = [contexts(x, drive, recurrent) for x, y in sequences]
    y = np.concatenate([y for x, y in sequences]).astype(np.float64)
    weights = {"drive": drive, "recurrent": recurrent}
    for mode in MODES[1:]:
        X = np.concatenate([m[mode] for m in matrices]).astype(np.float64)
        mean = X.mean(axis=0)
        X -= mean
        w = np.linalg.solve(X.T @ X + ALPHA * np.eye(X.shape[1]), X.T @ (y - y.mean()))
        weights[mode] = np.r_[w, y.mean() - mean @ w].astype(np.float32)
    return weights


def predict(x, plant, weights):
    base = plant[1:].astype(np.float32)
    outputs = {"plant": base}
    for mode, matrix in contexts(x, weights["drive"], weights["recurrent"]).items():
        w = weights[mode]
        outputs[mode] = base + (matrix @ w[:-1] + w[-1])
    return outputs


def metrics(predictions, y, ends):
    scores = {}
    for key, pred in predictions.items():
        if (
            len(y) != len(pred)
            or not np.isfinite(pred).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Incomplete scores")
        e = pred - y.astype(np.float32)
        scores[key] = {
            **summary(e),
            "hold_mae": float(np.abs(e[ends]).mean()) if len(ends) else None,
            "terminal_abs": float(abs(e[-1])),
        }
    return scores


def gate(scores):
    candidate = scores["echo_state"]
    return [
        f"{metric} vs {key}"
        for key in MODES[:2]
        for metric in ("mae", "p95", "hold_mae")
        if candidate[metric] is None
        or scores[key][metric] is None
        or not candidate[metric]
        <= scores[key][metric] * (1 - MIN_GAIN if metric == "mae" else 1)
    ]


def load_record(item, model):
    from worlds.so101_anchor_sysid.dataset import load_motion_parquet

    path = DATA / item["relpath"]
    check(path, item["sha256"])
    m = load_motion_parquet(
        path,
        motion_id=item["motion_id"],
        split=item["split"],
        sha256=item["sha256"],
        require_all_auxiliary=False,
    )
    tc, te = m.t_cq_s, m.t_aq_s
    if len(tc) + 1 != len(te) or np.any(tc >= te[1:]) or np.any(te[:-1] >= tc):
        raise ValueError("Need one write and subsequent read per tick")
    plant = np.rad2deg(
        PendantReplay(model).rollout(te, tc, m.command_q, m.actual_q[0])[:, ROLL]
    )
    u = np.rad2deg(m.command_q[:, ROLL])
    x = features(u, plant, np.diff(te))
    return x, plant, np.rad2deg(m.actual_q[1:, ROLL]), [j for _, j in plateaus(u, tc)]


def diagnostic(weights):
    r = json.loads(ROLL_TRACE.read_text())
    check(PLAN, r["prediction_sha256"])
    p = json.loads(PLAN.read_text())
    if p["model"] != MODEL_SHA or r.get("fault") or r["sent_samples"] != 60:
        raise ValueError("Unexpected wrist trial")
    u = np.asarray(p["targets"])[1:, ROLL]
    y = np.array([v["measured"][ROLL] for v in r["readbacks"]])
    base = np.asarray(p["predicted"])[:, ROLL]
    if base[0] != y[0]:
        raise ValueError("Changed initial state")
    x = features(u, base, np.full(len(u), 0.05))
    predictions = predict(x, base, weights)
    return {
        "scores_deg": metrics(predictions, y[1:], []),
        "recovered_deg": {
            k: float(np.max(v) - v[-1])
            for k, v in {**predictions, "encoder": y[1:]}.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    d = parser.parse_args().output
    sys.path[:0] = [str(FORGE), str(FORGE / "src")]
    spec = design()
    d.mkdir(parents=True, exist_ok=False)
    freeze = d / "design.json"
    freeze.write_text(json.dumps(spec, indent=2) + "\n")
    binding = digest(freeze)
    model = json.loads(MODEL.read_text())["model"]
    train = []
    for item in spec["split"]["train_motions"]:
        x, base, y, _ = load_record(item, model)
        train.append((x, y - base[1:]))
    weights = fit(train)
    ckpt = d / "readouts.npz"
    np.savez(ckpt, **weights)
    report = {
        "design_sha256": binding,
        "checkpoint_sha256": digest(ckpt),
        "training_rows": [len(x) for x, y in train],
        "proof_class": "offline_learned_residual_replay",
        "promotion": False,
        "hardware_authority": False,
        "recordings": {},
    }
    with np.load(ckpt, allow_pickle=False) as saved:
        for item in spec["split"]["test_motions"]:
            x, base, y, ends = load_record(item, model)
            preds = predict(x, base, saved)
            scores = metrics(preds, y, ends)
            name = item["motion_id"]
            trace = d / (name + ".npz")
            np.savez(trace, observed_deg=y, hold_ends=ends, **preds)
            report["recordings"][name] = {
                "scores_deg": scores,
                "n": len(y),
                "holds": len(ends),
                "failed": gate(scores),
                "trace_sha256": digest(trace),
            }
        report["nominal_clock_direct_roll_01"] = diagnostic(saved)
    report["screen_passed"] = all(
        not r["failed"] for r in report["recordings"].values()
    )
    check(freeze, binding)
    check(ckpt, report["checkpoint_sha256"])
    if design() != spec:
        raise ValueError("Experiment inputs changed")
    text = json.dumps(report, indent=2, allow_nan=False)
    (d / "report.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
