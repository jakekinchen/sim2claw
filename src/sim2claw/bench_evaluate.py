"""Evaluate the frozen December profile on disjoint, hash-bound local evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .bench_evidence import MANIFEST, SURVEY, Evidence, logitech_pads, wrist_landmarks
from .bench_replay import error_metrics, historical_model, rollout
from .bench_scene import NAMES, PROFILE, build_bench
from .bench_visual import BenchView, OldBundle, displacement_metric, pose_scores


def export_trace(path, trace, partition, source_sha, p, board, **predictions):
    """Write a named, unit-explicit exchange episode without resampling clocks."""
    scale = np.asarray(p["scale_rad"])
    offset = np.asarray(p["offset_rad"])
    np.savez_compressed(
        path,
        schema="sim2claw.bench_trajectory.v1",
        partition=partition,
        source_sha256=source_sha,
        profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        joint_names=NAMES,
        command_s=trace.command_s,
        read_s=trace.read_s,
        joint_target_rad=trace.action * scale + offset,
        joint_position_rad=trace.observation * scale + offset,
        action_native=trace.action,
        observation_native=trace.observation,
        board_to_world_m=board,
        **predictions,
    )


def plot_traces(output, cases):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2).ravel()
    for ax, case in zip(axes, cases, strict=True):
        with np.load(output / (case + ".npz")) as z:
            j = int(np.argmax(np.ptp(z["action_native"][:, :5], axis=0)))
            t = z["read_s"]
            initial = z["observation_native"][0, j]
            ax.step(
                z["command_s"],
                z["action_native"][:, j] - initial,
                where="post",
                color=".62",
                label="Command",
            )
            ax.plot(
                t,
                z["stock_prediction_native"][:, j] - initial,
                color="#c67e15",
                lw=1.4,
                label="Stock",
            )
            ax.plot(
                t,
                z["bench_prediction_native"][:, j] - initial,
                color="#16827b",
                lw=1.8,
                label="December",
            )
            ax.plot(
                t,
                z["observation_native"][:, j] - initial,
                color="#222e45",
                lw=1.25,
                label="Encoder",
            )
            ax.set_title(
                case.removeprefix("b1-vision-")
                + " · "
                + NAMES[j].removeprefix("left_").replace("_", " ")
            )
            ax.grid(alpha=0.18)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Change from start (°)")
    axes[0].legend(loc="best", fontsize=8, ncol=2)
    fig.suptitle(
        "Held-out SO-101 replay · joint with largest commanded excursion in each run"
    )
    fig.savefig(output / "joint-replay.png", dpi=150)


def evaluate(root: Path, output: Path, *, export_development=False):
    output.mkdir(parents=True, exist_ok=True)
    e = Evidence(root)
    p = json.loads(PROFILE.read_text())
    m, b = build_bench(p)
    stock, sp = historical_model(e, False)
    timing, tp = historical_model(e, True)
    previous = OldBundle(e, stock)
    current = BenchView(m, b, p)
    models = {
        "stock": (stock, sp, previous),
        "july_timing": (timing, tp, previous),
        "bench": (m, p, current),
    }
    all_errors = {label: [] for label in models}
    report = {
        "schema": "sim2claw.bench_regression.v1",
        "mujoco": mujoco.__version__,
        "profile_sha256": hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        "evidence_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "board_to_world_m": b.tolist(),
        "episodes": {},
        "geometry": {},
        "summary": {},
    }
    for name in e.manifest["held_motion"]:
        t = e.trace(name)
        witness = e.json(name.replace("motion.jsonl", "measured-step.json"))
        case = Path(name).parent.name
        run = {
            "source_sha256": e.manifest["sha256"][name],
            "models": {},
            "read_interval_ms_p05_p50_p95": np.percentile(
                1000 * np.diff(t.read_s), [5, 50, 95]
            ).tolist(),
            "command_to_read_ms_p05_p50_p95": np.percentile(
                1000 * (t.read_s - t.command_s), [5, 50, 95]
            ).tolist(),
        }
        report["episodes"][case] = run
        predictions = {}
        for label, (model, params, view) in models.items():
            pred = rollout(model, params, t)
            predictions[label] = pred
            all_errors[label].append(pred - t.observation)
            result = error_metrics(pred, t.observation)
            result["pad_displacement"] = displacement_metric(t, pred, view, witness)
            run["models"][label] = result
        # Named arrays, one episode per file. Only the first observation enters
        # the forward prediction. Retain clocks separately for method consumers.
        export_trace(
            output / (case + ".npz"),
            t,
            "held_out",
            run["source_sha256"],
            p,
            b,
            predicted_joint_position_rad=predictions["bench"] * np.array(p["scale_rad"])
            + p["offset_rad"],
            **{key + "_prediction_native": value for key, value in predictions.items()},
        )
    if export_development:
        dev_dir = output / "development"
        dev_dir.mkdir(exist_ok=True)
        for name in e.manifest["development_motion"]:
            export_trace(
                dev_dir / (Path(name).parent.name + ".npz"),
                e.trace(name),
                "development",
                e.manifest["sha256"][name],
                p,
                b,
            )
    plot_traces(output, report["episodes"])
    for label, errors in all_errors.items():
        combined = np.vstack(errors)
        totals = error_metrics(combined, np.zeros_like(combined))
        for cam in ("bench_c922", "bench_pi"):
            valid = [
                r["models"][label]["pad_displacement"][cam]
                for r in report["episodes"].values()
            ]
            vals = [v["error_px"] for v in valid if v is not None]
            totals[cam + "_displacement_rms_px"] = (
                float(np.sqrt(np.mean(np.square(vals)))) if vals else None
            )
            totals[cam + "_runs"] = len(vals)
        report["summary"][label] = totals
    report["geometry"] = pose_scores(e, previous, current, output)
    envelope = {}
    for camera in ("bench_wrist", "bench_c922", "bench_pi"):
        envelope[camera] = {}
        for label in ("previous_bundle", "bench"):
            cohort = [
                r[label][camera]
                for r in report["geometry"].values()
                if camera in r[label]
            ]
            if cohort:
                envelope[camera][label] = float(
                    np.sqrt(
                        np.average(
                            [x["rms_px"] ** 2 for x in cohort],
                            weights=[x["points"] for x in cohort],
                        )
                    )
                )
    report["geometry_pooled_rms_px"] = envelope
    report["secondary_survey"] = coupled_survey_diagnostic(e, models)
    (output / "receipt.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def coupled_survey_diagnostic(evidence, models):
    # Geometry contains development poses from this same recording. Evaluate
    # only its previously withheld poses, with a single open-loop reset.
    name = SURVEY + "physical-02/motion.jsonl"
    trace = evidence.trace(name)
    observation = evidence.json(SURVEY + "hand-eye.json")["observations"]
    components = evidence.json(SURVEY + "pad-components.json")
    result = {"source_sha256": evidence.manifest["sha256"][name], "models": {}}
    for label, (model, params, view) in models.items():
        prediction = rollout(model, params, trace)
        scores = error_metrics(prediction, trace.observation)
        scores["held_pose_projections"] = {}
        for pose_name in ("held_a", "held_b", "repeat"):
            receipt = evidence.json(
                SURVEY + "physical-02/" + pose_name + "/receipt.json"
            )
            wrist = next(
                x for x in receipt["cameras"] if x["file"] == "innomaker-312.jpg"
            )
            ix = int(np.argmin(np.abs(trace.wall_time - wrist["captured_at"])))
            gap = abs(trace.wall_time[ix] - wrist["captured_at"])
            entry = observation[pose_name]
            if (
                gap > 0.1
                or trace.phase[ix] != pose_name
                or not np.allclose(trace.observation[ix], entry["q"], atol=1e-8)
            ):
                raise ValueError(f"ambiguous joint/image association: {pose_name}")
            xyz, points = wrist_landmarks(entry)
            uv = view.features(prediction[ix], xyz)
            pads = uv["bench_c922"]
            scores["held_pose_projections"][pose_name] = {
                "source_row": ix,
                "association_gap_s": gap,
                "wrist_rms_px": float(
                    np.sqrt(np.mean(np.sum((uv["bench_wrist"] - points) ** 2, axis=1)))
                ),
                "c922_pad_rms_px": float(
                    np.sqrt(
                        np.mean(
                            np.sum(
                                (
                                    pads[np.argsort(pads[:, 0])]
                                    - logitech_pads(components[pose_name])
                                )
                                ** 2,
                                axis=1,
                            )
                        )
                    )
                ),
            }
        result["models"][label] = scores
    return result


def check_regression(report):
    """Check each frozen case and measured channel; report drift on either side."""
    golden = json.loads(
        MANIFEST.with_name("so101_bench_regression_v1.json").read_text()
    )
    native = golden["abs_tolerance_deg_pct"]
    px = golden["abs_tolerance_px"]
    for k in ["profile_sha256", "evidence_manifest_sha256"]:
        if report[k] != golden[k]:
            raise ValueError(f"regression input mismatch: {k}")
    if (
        report["episodes"].keys() != golden["runs"].keys()
        or report["geometry"].keys() != golden["poses"].keys()
    ):
        raise ValueError("regression case membership changed")
    for name, models in golden["runs"].items():
        current = report["episodes"][name]["models"]
        for label, expected in models.items():
            result = current[label]
            if result["samples"] != expected["samples"] or not np.allclose(
                result["axis_rmse_native"],
                expected["axis_rmse_native"],
                atol=native,
                rtol=0,
            ):
                raise ValueError(f"encoder replay drift: {name}/{label}")
            for cam, score in expected["pad_displacement_error_px"].items():
                value = result["pad_displacement"][cam]
                if score is None and value is None:
                    continue
                if (
                    score is None
                    or value is None
                    or not np.isclose(value["error_px"], score, rtol=0, atol=px)
                ):
                    raise ValueError(f"movement replay drift: {name}/{label}/{cam}")
    for name, models in golden["poses"].items():
        for label, cameras in models.items():
            current = report["geometry"][name][label]
            if current.keys() != cameras.keys():
                raise ValueError(f"pose observation coverage changed: {name}/{label}")
            for cam, expected in cameras.items():
                value = current[cam]
                if value["points"] != expected["points"] or not np.isclose(
                    value["rms_px"], expected["rms_px"], rtol=0, atol=px
                ):
                    raise ValueError(f"pose projection drift: {name}/{label}/{cam}")
