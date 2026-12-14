"""Unmodified SO-101 replay vs disabling one joint's deadband at a time."""

import copy
import json
import sys
from pathlib import Path

import numpy as np

from sim2claw.robot_bench import SYSID_JOINT_ORDER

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
from tools.audit_wrist_reversals import BENCH, plateaus, summary


def score(err, ends):
    return {**summary(err), "hold_mae": summary(err[ends])["mae"] if ends else None}


def audit(motion, model):
    te, tc = motion.t_aq_s, motion.t_cq_s
    u, y = motion.command_q, motion.actual_q
    if not (
        len(te) == len(tc) + 1
        and len(tc) > 0
        and u.shape == (len(tc), 6)
        and y.shape == (len(te), 6)
        and np.isfinite(u).all()
        and np.isfinite(y).all()
        and np.isfinite(te).all()
        and np.isfinite(tc).all()
        and np.all(te[:-1] < tc)
        and np.all(tc < te[1:])
    ):
        raise ValueError(
            "Expected a seed then alternating finite command and observation"
        )

    def replay(payload):
        return PendantReplay(payload).rollout(te, tc, u, y[0])[1:]

    prediction = replay(model)
    rows = {}
    for j, name in enumerate(SYSID_JOINT_ORDER):
        alt = copy.deepcopy(model)
        alt["per_joint"][name]["deadband"] = 0
        scale = 100 if name == "jaw" else 180 / np.pi
        target = u[:, j] * scale
        actual = y[1:, j] * scale
        ends = [b for _, b in plateaus(target, tc)]

        params = model["per_joint"][name]
        rows[name] = {
            "unit": "percentage_points" if name == "jaw" else "deg",
            "command_range": [float(min(target)), float(max(target))],
            "observed_span": float(np.ptp(actual)),
            "model_delay_ms": 1000 * params["delay_s"],
            "model_full_band": 2 * params["deadband"] * scale,
            "holds": len(ends),
            "plant": score(prediction[:, j] * scale - actual, ends),
            "without_own_deadband": score(replay(alt)[:, j] * scale - actual, ends),
        }
    return {"samples": len(tc), "joints": rows}


def main():
    model = BENCH / "candidate_actuator_model.json"
    split = BENCH / "frozen_split.json"
    check(model, MODEL_SHA)
    check(split, SPLIT_SHA)
    sys.path[:0] = [str(FORGE), str(FORGE / "src")]
    from worlds.so101_anchor_sysid.dataset import load_motion_parquet

    paths = [
        model,
        split,
        Path(__file__),
        ROOT / "tools/audit_motion_prediction.py",
        ROOT / "tools/audit_wrist_reversals.py",
        ROOT / "src/sim2claw/pendant_motion.py",
        ROOT / "src/sim2claw/robot_bench.py",
        FORGE / "worlds/so101_anchor_sysid/dataset.py",
    ]
    recordings = {}
    for item in json.loads(split.read_text())["test_motions"]:
        source = (
            FORGE
            / "outputs/raw_intake/physical_so101_bench_parquet_v2"
            / item["relpath"]
        )
        check(source, item["sha256"])
        paths.append(source)
        motion = load_motion_parquet(
            source,
            motion_id=item["motion_id"],
            split="test",
            sha256=item["sha256"],
            require_all_auxiliary=False,
        )
        recordings[item["motion_id"]] = audit(
            motion, json.loads(model.read_text())["model"]
        )
    print(
        json.dumps(
            {
                "proof_class": "offline_command_replay",
                "motion_authority": False,
                "scope": "Model full band is a fixed-equilibrium sensitivity, not observed reversal distance.",
                "recordings": recordings,
                "sha256": {str(p): digest(p) for p in paths},
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
