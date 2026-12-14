"""Offline command replay for the December SO-101. No gateway or device access.

From sim2claw with the adjacent World Forge checkout (its loader and rollout):
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/audit_motion_prediction.py
Optionally pass --bench, --harness PATH or --pendant RECEIPT.json. All extra
traces are diagnostics, never independent acceptance trials or motion authority.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from sim2claw.pendant_motion import STS3215ActuatorPlant
from sim2claw.pendant_studio import PendantKinematicsService
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

ROOT = Path(__file__).resolve().parents[1]
FORGE = ROOT.parent / "world-forge"
MODEL_SHA = "08aec20fa57a73fa1220c9c344d9b88e948ee523cbab88b0821ebddf6295824f"
SPLIT_SHA = "f74667c3eeed6d8e0de9b5115753fa0a5b09aa4fc1a19694e234e2f389ff7e3b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Evidence mismatch: {path}")


def units(rows, field):
    q = np.array([r[field] for r in rows], dtype=float)
    if q.shape != (len(rows), 6) or not np.isfinite(q).all():
        raise ValueError(f"Expected six finite values in {field}")
    q[:, :5] = np.deg2rad(q[:, :5])
    q[:, 5] /= 100
    return q


class PendantReplay:
    """Reproduce write/read event order without feeding back the encoder trace."""

    model_id = "pendant_plant"

    def __init__(self, payload):
        self.payload = payload

    def rollout(self, te, tc, commands, q0):
        scale = np.array([180 / np.pi] * 5 + [100])
        plant = STS3215ActuatorPlant(q0 * scale, model_payload=self.payload)
        out = [q0]
        j = 0
        held = q0 * scale
        now = te[0]
        for end in te[1:]:
            while j < len(tc) and tc[j] < end:
                if tc[j] > now:
                    plant.step(held, tc[j] - now)
                    now = tc[j]
                held = commands[j] * scale
                j += 1
            out.append(plant.step(held, end - now) / scale)
            now = end
        return np.array(out)


def tcp_mm(service, q):
    """Use the same gripper frame as the UI, without clipping arm predictions."""
    lo, hi = service.joint_ranges[-1]
    out = np.empty((len(q), 3))
    for i, sample in enumerate(q):
        service.data.qpos[service.qpos_adrs] = sample
        service.data.qpos[service.qpos_adrs[-1]] = lo + np.clip(sample[-1], 0, 1) * (
            hi - lo
        )
        mujoco.mj_fwdPosition(service.model, service.data)
        out[i] = service.data.site_xpos[service.tip_site_id] * 1000
    return out


def stats(values):
    return dict(
        zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]), strict=True)
    )


def score(service, models, te, tc, commands, actual, desired=None, active=None):
    for t, q in ((te, actual), (tc, commands)):
        if (
            len(t) < 2
            or q.shape != (len(t), 6)
            or not np.isfinite(q).all()
            or not np.isfinite(t).all()
            or not np.all(np.diff(t) > 0)
        ):
            raise ValueError("Incomplete or nonmonotonic trace")
    observed = tcp_mm(service, actual)
    result = {
        "samples_after_seed": len(te) - 1,
        "max_read_gap_ms": 1000 * max(np.diff(te)),
    }
    for model in models:
        pred = model.rollout(te, tc, commands, actual[0])
        if pred.shape != actual.shape or not np.isfinite(pred).all():
            raise ValueError("Invalid prediction")
        delta = pred - actual
        error = np.linalg.norm(tcp_mm(service, pred) - observed, axis=1)
        row = {
            "arm_rmse_rad_including_seed": np.sqrt(np.mean(delta[:, :5] ** 2)),
            "jaw_abs_percentage_points": stats(abs(delta[1:, 5]) * 100),
            "prediction_mm": stats(error[1:]),
            "last_sample_mm": error[-1],
            "peak_time_s": te[1 + np.argmax(error[1:])] - te[0],
        }
        if active is not None:
            row["active_prediction_mm"] = stats(error[active])
        result[model.model_id] = row
    if desired is not None:
        tracking = np.linalg.norm(tcp_mm(service, desired) - observed, axis=1)
        result["tracking_mm"] = stats(tracking[1:])
        if active is not None:
            result["active_tracking_mm"] = stats(tracking[active])
    return result


def diagnostic(path, kind, service, models):
    info = {"path": str(path), "sha256": digest(path), "kind": kind}
    if kind == "pendant":
        receipt = json.loads(path.read_text())
        rows = receipt["trace"]
        info.update(
            final_state=receipt["final_state"],
            stop_reason=receipt["stop_reason"],
            proof_class=receipt.get("proof_class"),
        )
        if len(rows) != receipt["samples_completed"]:
            info["count_mismatch"] = True
        keys = ("command", "actual", "desired")
    else:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        keys = ("command_deg", "measured_deg", "desired_deg")
        if kind == "bench":
            meta = json.loads((path.parent / "metadata.json").read_text())
            info["status"] = meta["status"]
            if meta["status"] != "completed":
                return dict(info, unscored="incomplete attempt", samples=len(rows))
    if len(rows) < 3:
        return dict(info, unscored="insufficient samples", samples=len(rows))
    stamps = [r.get("observability_timestamps") for r in rows]
    if kind == "bench" or (kind == "pendant" and any(s is not None for s in stamps)):
        if not all(isinstance(s, dict) for s in stamps):
            raise ValueError("Partial write/read timestamps")
        tc = np.array(
            [s["follower_command_call_completed_monotonic_seconds"] for s in stamps]
        )
        te = np.array(
            [s["follower_position_read_completed_monotonic_seconds"] for s in stamps]
        )
        if np.any(te < tc) or np.any(te[:-1] >= tc[1:]):
            raise ValueError("Unexpected write/read ordering")
        info["clock"] = "host write/read completion"
    else:
        # No separate write and read timestamps. Do not infer alignment from the outcome.
        tc = te = np.array(
            [r["t" if kind == "pendant" else "host_monotonic_s"] for r in rows]
        )
        info["clock"] = "coarse same-tick approximation"
    active = np.array([r.get("active_eval", False) for r in rows], dtype=bool)
    active[0] = False
    desired = units(rows, keys[2]) if keys[2] in rows[0] else None
    return dict(
        info,
        **score(
            service,
            models,
            te - te[0],
            tc - te[0],
            units(rows, keys[0]),
            units(rows, keys[1]),
            desired,
            active if active.any() else None,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--harness", type=Path)
    parser.add_argument("--pendant", type=Path, action="append", default=[])
    args = parser.parse_args()
    sys.path[:0] = [str(FORGE), str(FORGE / "src")]
    from worlds.so101_anchor_sysid.dataset import load_motion_parquet
    from worlds.so101_anchor_sysid.models import (
        PhysicalActuatorModel,
        PreviousCommandModel,
    )

    base = FORGE / "outputs/sysid/so101_physical_bench_v2"
    dataset = FORGE / "outputs/raw_intake/physical_so101_bench_parquet_v2"
    candidate = base / "candidate_actuator_model.json"
    split_file = base / "frozen_split.json"
    check(candidate, MODEL_SHA)
    check(split_file, SPLIT_SHA)
    payload = json.loads(candidate.read_text())
    split = json.loads(split_file.read_text())
    check(dataset / "manifest.json", payload["provenance"]["manifest_sha256"])
    if not (
        payload["provenance"]["revision"]
        == split["revision"]
        == RECALIBRATED_FOLLOWER_PROFILE
    ):
        raise ValueError("Follower calibration mismatch")
    for item in split["train_motions"] + split["test_motions"]:
        check(dataset / item["relpath"], item["sha256"])
    report = json.loads((base / "evaluation_report.json").read_text())
    ref = {m["motion_id"]: m["models"] for m in report["evaluation"]["per_motion"]}
    service = PendantKinematicsService()
    models = [
        PhysicalActuatorModel.from_dict(payload["model"]),
        PreviousCommandModel(),
        PendantReplay(payload),
    ]
    results = []
    for item in split["test_motions"]:
        name = item["motion_id"]
        trace = load_motion_parquet(
            dataset / item["relpath"],
            motion_id=name,
            split="test",
            sha256=item["sha256"],
            require_all_auxiliary=False,
        )
        row = score(
            service, models, trace.t_aq_s, trace.t_cq_s, trace.command_q, trace.actual_q
        )
        for model in models[:2]:
            mid = model.model_id
            if (
                abs(
                    row[mid]["arm_rmse_rad_including_seed"]
                    - ref[name][mid]["arm_5dof_rad"]["rmse"]
                )
                > 1e-10
            ):
                raise ValueError(f"Published RMSE mismatch for {name} {mid}")
        results.append(
            dict(row, kind="frozen replay", motion=name, sha256=item["sha256"])
        )
    if args.bench:
        raw = FORGE / "outputs/raw_intake/physical_so101_bench"
        for pattern in ("stageA_*/telemetry.jsonl", "ab_proof_*/telemetry.jsonl"):
            results.extend(
                diagnostic(p, "bench", service, models)
                for p in sorted(raw.glob(pattern))
            )
    if args.harness:
        results.extend(
            diagnostic(p, "harness", service, models)
            for p in sorted(args.harness.glob("*/live_session/telemetry.jsonl"))
        )
    results.extend(diagnostic(p, "pendant", service, models) for p in args.pendant)
    sources = [
        Path(__file__).resolve(),
        ROOT / "src/sim2claw/pendant_motion.py",
        ROOT / "src/sim2claw/pendant_studio.py",
        ROOT / "src/sim2claw/sync_route.py",
        ROOT / "src/sim2claw/current_workcell.py",
        FORGE / "worlds/so101_anchor_sysid/models.py",
        FORGE / "worlds/so101_anchor_sysid/dataset.py",
        candidate,
        split_file,
        base / "evaluation_report.json",
    ]
    print(
        json.dumps(
            {
                "scope": "offline replay, encoder FK only, no transfer claim",
                "results": results,
                "sha256": {str(p): digest(p) for p in sources},
                "numpy": np.__version__,
                "mujoco": mujoco.__version__,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
