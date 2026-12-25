"""Independent, static comparison of frozen wrist registrations and archival board scale."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .bench_board_scale import board_scale, save_image
from .bench_evidence import B1, SURVEY, Evidence, wrist_landmarks
from .bench_scene import PROFILE, build_bench
from .bench_visual import BenchView
from .bench_wrist_grid import WRIST_PROFILE, WristGrid, survey_wrist_profile
from .paths import REPO_ROOT

CONTRACT = REPO_ROOT / "configs/evaluations/so101_bench_registration_v1.json"


def rms(delta):
    return float(np.sqrt(np.mean(np.sum(np.square(delta), axis=1))))


def static_wrist(e, frozen_profile, output):
    bundle = e.json(SURVEY + "bundle.json")
    observations = e.json(SURVEY + "hand-eye.json")
    development, held = e.manifest["development_poses"], e.manifest["held_poses"]
    if not (
        development == bundle["train"] == observations["train"]
        and set(development).isdisjoint(held)
    ):
        raise ValueError("calibration and reserved pose identities disagree")
    stored = json.loads(WRIST_PROFILE.read_text())
    if stored["source_sha256"] != e.manifest["sha256"][stored["source"]] or any(
        stored[key] != value
        for key, value in survey_wrist_profile(bundle["params"]).items()
    ):
        raise ValueError("retained wrist parameters disagree with original Kinex fit")
    physical_profile = PROFILE.read_bytes()
    if hashlib.sha256(physical_profile).hexdigest() != frozen_profile:
        raise ValueError("challenger profile changed")
    p = json.loads(physical_profile)
    model, board = build_bench(p)
    candidate, retained = BenchView(model, board, p), WristGrid.retained()
    rows = {}
    errors = {}
    for name in held:
        obs = observations["observations"][name]
        d = (
            "physical-04/" + name.removeprefix("unloaded_")
            if name.startswith("unloaded_")
            else "physical-02/" + name
        )
        folder = SURVEY + d + "/"
        meta = next(
            c
            for c in e.json(folder + "receipt.json")["cameras"]
            if c["name"] == "innomaker-312"
        )
        if (meta["size_px"], meta["rotation_degrees"], meta["unique_id"]) != (
            [1280, 720],
            0,
            "0x31200000ffff001",
        ):
            raise ValueError(f"unexpected wrist capture mode at {name}")
        data = e.read(folder + meta["file"])
        if hashlib.sha256(data).hexdigest() != obs["wrist_sha256"]:
            raise ValueError(f"landmarks belong to another image at {name}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError(f"invalid native wrist JPEG at {name}")
        xyz, labels = wrist_landmarks(obs)
        # The archived identities and starting labels are common to both candidates.
        # Redetect every label on the original JPEG. Never seed with a model prediction.
        refined = cv2.cornerSubPix(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            np.float32(labels[:, None]),
            (5, 5),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
        )[:, 0]
        square_xy = np.array(obs["corners_board_mm"])[:, :2] / retained.pitch
        predictions = {
            "kinex": retained.project_grid(obs["q"], square_xy),
            "coupled": candidate.features(obs["q"], xyz)["bench_wrist"],
        }
        row = {
            "points": len(labels),
            "image_sha256": obs["wrist_sha256"],
            "native_label_shift_rms_px": rms(refined - labels),
            "native_label_shift_max_px": float(
                np.linalg.norm(refined - labels, axis=1).max()
            ),
        }
        for source, target in (("archived", labels), ("native", refined)):
            row[source] = {}
            for method, prediction in predictions.items():
                residual = prediction - target
                errors.setdefault((source, method), []).append(residual)
                row[source][method] = rms(residual)
        for m, pts in [("observed", refined), *predictions.items()]:
            for uv in np.rint(pts).astype(int):
                if m == "observed":
                    cv2.drawMarker(
                        image, tuple(uv), (0, 255, 255), cv2.MARKER_CROSS, 12, 2
                    )
                else:
                    cv2.circle(
                        image,
                        tuple(uv),
                        6 if m == "kinex" else 9,
                        (255, 255, 0) if m == "kinex" else (180, 40, 255),
                        2,
                    )
        save_image(output / (name + ".jpg"), image)
        rows[name] = row
    summary = {}
    for (source, method), residuals in errors.items():
        summary.setdefault(source, {})[method] = {
            "pooled_rms_px": rms(np.vstack(residuals)),
            "equal_pose_rms_px": float(
                np.sqrt(np.mean([rms(x) ** 2 for x in residuals]))
            ),
        }
    return {
        "input": "observed static encoder states",
        "training_poses": development,
        "reserved": rows,
        "summary": summary,
        "retained_projector": "kinex",
        "metric_hand_eye_identified": False,
    }


def evaluate(root, output):
    config = json.loads(CONTRACT.read_text())
    e = Evidence(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    @cache
    def read(name):
        data = (e.root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != config["sha256"][name]:
            raise ValueError(f"archival registration source changed: {name}")
        return data

    for name in config["sha256"]:
        read(name)
    report = {
        "schema": "sim2claw.bench_registration_audit.v1",
        "contract_sha256": hashlib.sha256(CONTRACT.read_bytes()).hexdigest(),
        "retained_wrist_sha256": hashlib.sha256(WRIST_PROFILE.read_bytes()).hexdigest(),
        "board_scale": board_scale(
            read, config, e.json(B1 + "board-pose-fit.json"), output
        ),
        "wrist": static_wrist(e, config["december_profile_sha256"], output),
    }
    (output / "receipt.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def check_registration(report):
    """Per-pose and per-edge deterministic regression tolerances."""
    path = CONTRACT.with_name("so101_bench_registration_expected_v1.json")
    expected = json.loads(path.read_text())
    observed = report["wrist"]["reserved"]
    if observed.keys() != expected["reserved"].keys():
        raise ValueError("reserved calibration poses changed")
    for name, wanted in expected["reserved"].items():
        row = observed[name]
        if row["points"] != wanted["points"]:
            raise ValueError(f"reserved corner count changed at {name}")
        for source in ("archived", "native"):
            _check_close(
                [row[source][m] for m in ("kinex", "coupled")],
                wanted[source + "_rms_px"],
                expected["rms_tolerance_px"],
                f"{name} {source} pixels",
            )
    board = report["board_scale"]
    _check_close(
        [r["adjacent_pitch_mm"] for r in board["july_rgbd"]],
        expected["july_adjacent_pitch_mm"],
        expected["length_tolerance_mm"],
        "July pitch",
    )
    rim = board["december_rim"]
    if rim["corner_count"] != expected["december_grid_inliers"]:
        raise ValueError("December grid corner count changed")
    _check_close(
        rim["conditional_pitch_mm"],
        expected["december_rim_conditional_mm"],
        expected["length_tolerance_mm"],
        "December conditional pitch",
    )


def _check_close(actual, expected, tolerance, name):
    if np.shape(actual) != np.shape(expected) or not np.allclose(
        actual, expected, rtol=0, atol=tolerance
    ):
        raise ValueError(f"registration regression changed: {name}")
