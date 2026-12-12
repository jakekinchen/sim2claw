"""Fail-closed Studio projection for the OR26 synchronized visual comparison."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .paths import REPO_ROOT
from .studio_catalog import media_url


CLOSEOUT_PATH = Path(
    "configs/decisions/observable_registration_visible_divergence_video_v1_closeout.json"
)
OUTPUT_ROOT = Path("outputs/observable_registration_visible_divergence_video_v1")
EXPECTED_CLOSEOUT_SCHEMA = (
    "sim2claw.observable_registration_visible_divergence_video_closeout.v1"
)
EXPECTED_RECEIPT_SCHEMA = (
    "sim2claw.observable_registration_visible_divergence_video_receipt.v1"
)
MEASURED_CLOSEOUT_PATH = Path(
    "configs/decisions/"
    "observable_registration_measured_state_visual_twin_v1_closeout.json"
)
EXPECTED_MEASURED_CLOSEOUT_SCHEMA = (
    "sim2claw.observable_registration_measured_state_visual_twin_closeout.v1"
)
EXPECTED_MEASURED_RECEIPT_SCHEMA = (
    "sim2claw.observable_registration_measured_state_visual_twin_receipt.v1"
)
EXPECTED_MEASURED_TRACE_SCHEMA = (
    "sim2claw.observable_registration_measured_state_visual_twin_trace.v1"
)
EXPECTED_MEASURED_CURVES_SCHEMA = (
    "sim2claw.observable_registration_measured_state_visual_twin_curves.v1"
)
DEFAULT_JOINT_ORDER = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class VisibleDivergenceStudioError(ValueError):
    """Raised when the retained comparison cannot be published safely."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise VisibleDivergenceStudioError(f"{path} is not a JSON object")
    return payload


def _verified_file(
    *,
    repo_root: Path,
    output_root: Path,
    relative_name: str,
    expected_sha256: str,
) -> Path:
    path = (output_root / relative_name).resolve()
    if not path.is_relative_to(output_root.resolve()) or not path.is_file():
        raise VisibleDivergenceStudioError(
            f"visible-divergence artifact is unavailable: {relative_name}"
        )
    observed = _sha256(path)
    if observed != expected_sha256:
        raise VisibleDivergenceStudioError(
            f"visible-divergence artifact hash mismatch: {relative_name}"
        )
    if not path.is_relative_to(repo_root.resolve()):
        raise VisibleDivergenceStudioError(
            f"visible-divergence artifact is outside the repository: {relative_name}"
        )
    return path


def _build_verified_diagnostics(
    *,
    repo_root: Path,
    output_root: Path,
    outputs: dict[str, Any],
    trajectory: dict[str, Any],
    result: dict[str, Any],
    pawn_motion: int,
    physical_lift: int,
    expected_frame_count: int,
) -> dict[str, Any]:
    """Hash-verify per-sample trace/curves and project measured joint residuals + FK pawn path."""
    contact_interval = [
        int(v) for v in (result.get("physical_contact_interval_samples") or [228, 232])
    ]
    lift_interval = [
        int(v) for v in (result.get("physical_lift_interval_samples") or [physical_lift, physical_lift])
    ]
    phase_windows = [
        {
            "id": "physical_contact",
            "label": "Physical contact",
            "samples": contact_interval,
            "tone": "contact",
        },
        {
            "id": "causal_split",
            "label": "Sim motion → physical lift",
            "samples": [pawn_motion, physical_lift],
            "tone": "divergence",
        },
        {
            "id": "physical_lift",
            "label": "Physical lift",
            "samples": lift_interval,
            "tone": "lift",
        },
    ]

    trace_rel = str(outputs.get("trace_path") or "")
    trace_sha = str(outputs.get("trace_sha256") or "")
    if not trace_rel or not trace_sha:
        return {
            "available": False,
            "reason": "Receipt does not bind per-sample trace.json",
            "phase_windows": phase_windows,
            "simulation_fk_only": True,
            "physical_mocap": False,
        }

    trace_path = _verified_file(
        repo_root=repo_root,
        output_root=output_root,
        relative_name=trace_rel,
        expected_sha256=trace_sha,
    )
    trace_doc = _json(trace_path)
    if trace_doc.get("schema_version") != EXPECTED_MEASURED_TRACE_SCHEMA:
        raise VisibleDivergenceStudioError("OR34 trace schema does not verify")
    rows = trace_doc.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_frame_count:
        raise VisibleDivergenceStudioError(
            "OR34 trace sample count does not match canonical timeline"
        )

    joint_order_raw = trajectory.get("joint_order")
    joint_names = (
        [str(name) for name in joint_order_raw]
        if isinstance(joint_order_raw, list) and len(joint_order_raw) == 6
        else list(DEFAULT_JOINT_ORDER)
    )
    n_joints = len(joint_names)

    sample_times_s: list[float] = []
    per_joint_residuals: list[list[float]] = [[] for _ in range(n_joints)]
    joint_rms_deg: list[float] = []
    sim_pawn_xyz_mm: list[list[float]] = []
    sim_pawn_tilt_deg: list[float] = []

    sq_sum_all = 0.0
    sq_sum_per_joint = [0.0] * n_joints
    sum_per_joint = [0.0] * n_joints
    max_abs_joint_deg = 0.0

    for row in rows:
        if not isinstance(row, dict):
            raise VisibleDivergenceStudioError("OR34 trace row is malformed")
        measured = row.get("raw_measured_physical")
        identified = row.get("identified_applied_physical")
        pawn_pos = row.get("selected_pawn_position_m")
        if (
            not isinstance(measured, list)
            or not isinstance(identified, list)
            or len(measured) != n_joints
            or len(identified) != n_joints
            or not isinstance(pawn_pos, list)
            or len(pawn_pos) != 3
        ):
            raise VisibleDivergenceStudioError(
                "OR34 trace row is missing verified joint or pawn fields"
            )
        sample_times_s.append(round(float(row.get("source_timestamp_seconds") or 0.0), 4))
        row_sq = 0.0
        for ji in range(n_joints):
            diff = float(identified[ji]) - float(measured[ji])
            per_joint_residuals[ji].append(round(diff, 3))
            sq = diff * diff
            row_sq += sq
            sq_sum_all += sq
            sq_sum_per_joint[ji] += sq
            sum_per_joint[ji] += diff
            if abs(diff) > max_abs_joint_deg:
                max_abs_joint_deg = abs(diff)
        joint_rms_deg.append(round(math.sqrt(row_sq / n_joints), 3))
        sim_pawn_xyz_mm.append(
            [
                round(float(pawn_pos[0]) * 1000.0, 2),
                round(float(pawn_pos[1]) * 1000.0, 2),
                round(float(pawn_pos[2]) * 1000.0, 2),
            ]
        )
        sim_pawn_tilt_deg.append(round(float(row.get("selected_pawn_tilt_degrees") or 0.0), 2))

    count = len(rows)
    clip_joint_rms_deg = math.sqrt(sq_sum_all / (count * n_joints))
    clip_sample_rms_max_deg = max(joint_rms_deg) if joint_rms_deg else 0.0

    motion_energy_residual: list[float | None] | None = None
    motion_energy_threshold: float | None = None
    curves_rel = str(outputs.get("motion_curves_path") or "")
    curves_sha = str(outputs.get("motion_curves_sha256") or "")
    if curves_rel and curves_sha:
        curves_path = _verified_file(
            repo_root=repo_root,
            output_root=output_root,
            relative_name=curves_rel,
            expected_sha256=curves_sha,
        )
        curves_doc = _json(curves_path)
        if curves_doc.get("schema_version") != EXPECTED_MEASURED_CURVES_SCHEMA:
            raise VisibleDivergenceStudioError("OR34 motion curves schema does not verify")
        c_rows = curves_doc.get("rows")
        if not isinstance(c_rows, list) or len(c_rows) != expected_frame_count:
            raise VisibleDivergenceStudioError(
                "OR34 motion curves sample count does not match canonical timeline"
            )
        motion_energy_residual = [
            (
                None
                if r.get("affine_motion_energy_residual") is None
                else round(float(r["affine_motion_energy_residual"]), 5)
            )
            for r in c_rows
        ]
        first_thr = c_rows[0].get("motion_energy_residual_threshold") if c_rows else None
        motion_energy_threshold = float(first_thr) if first_thr is not None else None

    return {
        "available": True,
        "trace_sha256": trace_sha,
        "simulation_fk_only": True,
        "physical_mocap": False,
        "residual_definition": "identified_applied_minus_raw_measured_degrees",
        "joint_names": joint_names,
        "sample_times_s": sample_times_s,
        "signed_joint_residuals_deg": per_joint_residuals,
        "joint_rms_deg": joint_rms_deg,
        "summary": {
            "clip_joint_rms_deg": round(clip_joint_rms_deg, 3),
            "clip_sample_rms_max_deg": round(clip_sample_rms_max_deg, 3),
            "clip_max_abs_joint_deg": round(max_abs_joint_deg, 3),
            "per_joint_clip_rms_deg": [
                round(math.sqrt(sq / count), 3) for sq in sq_sum_per_joint
            ],
            "per_joint_clip_bias_deg": [
                round(s / count, 3) for s in sum_per_joint
            ],
            "end_effector_rms_mm": round(
                float(trajectory.get("identified_minus_measured_end_effector_rms_mm") or 0.0),
                3,
            ),
            "end_effector_p95_mm": round(
                float(trajectory.get("identified_minus_measured_end_effector_p95_mm") or 0.0),
                3,
            ),
        },
        "sim_pawn_xyz_mm": sim_pawn_xyz_mm,
        "sim_pawn_tilt_deg": sim_pawn_tilt_deg,
        "phase_windows": phase_windows,
        "motion_energy_residual": motion_energy_residual,
        "motion_energy_threshold": motion_energy_threshold,
    }


def _with_measured_state_variant(
    *,
    repo_root: Path,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    closeout_path = (repo_root / MEASURED_CLOSEOUT_PATH).resolve()
    closeout = _json(closeout_path)
    if (
        closeout.get("schema_version") != EXPECTED_MEASURED_CLOSEOUT_SCHEMA
        or closeout.get("status")
        != "PASS_MEASURED_STATE_VISUAL_TWIN_DIAGNOSTIC"
    ):
        raise VisibleDivergenceStudioError(
            "OR34 measured-state closeout is not admitted"
        )
    binding = closeout.get("receipt")
    if not isinstance(binding, dict):
        raise VisibleDivergenceStudioError(
            "OR34 measured-state receipt binding is missing"
        )
    receipt_path = (repo_root / str(binding.get("path") or "")).resolve()
    if (
        not receipt_path.is_relative_to(repo_root)
        or not receipt_path.is_file()
        or _sha256(receipt_path) != binding.get("sha256")
    ):
        raise VisibleDivergenceStudioError(
            "OR34 measured-state receipt hash does not verify"
        )
    receipt = _json(receipt_path)
    if (
        receipt.get("schema_version") != EXPECTED_MEASURED_RECEIPT_SCHEMA
        or receipt.get("status")
        != "PASS_MEASURED_STATE_VISUAL_TWIN_DIAGNOSTIC"
        or receipt.get("artifact_sha256") != binding.get("artifact_sha256")
    ):
        raise VisibleDivergenceStudioError(
            "OR34 measured-state receipt identity does not verify"
        )
    output_root = receipt_path.parent.resolve()
    outputs = receipt.get("outputs")
    if not isinstance(outputs, dict):
        raise VisibleDivergenceStudioError(
            "OR34 measured-state output bindings are missing"
        )
    measured_media: dict[str, dict[str, str]] = {}
    for key, (path_key, sha_key) in {
        "physical": ("physical_video_path", "physical_video_sha256"),
        "simulator": ("simulator_video_path", "simulator_video_sha256"),
        "comparison": ("comparison_video_path", "comparison_video_sha256"),
        "poster": ("poster_path", "poster_sha256"),
    }.items():
        relative_name = str(outputs.get(path_key) or "")
        expected_sha256 = str(outputs.get(sha_key) or "")
        path = _verified_file(
            repo_root=repo_root,
            output_root=output_root,
            relative_name=relative_name,
            expected_sha256=expected_sha256,
        )
        measured_media[key] = {
            "url": media_url(path, repo_root),
            "sha256": expected_sha256,
        }
    dynamics = receipt.get("natural_dynamics")
    trajectory = receipt.get("trajectory_comparison")
    visible = receipt.get("visible_comparison")
    timeline = receipt.get("timeline")
    result = closeout.get("result")
    if not all(
        isinstance(value, dict)
        for value in (dynamics, trajectory, visible, timeline, result)
    ):
        raise VisibleDivergenceStudioError(
            "OR34 measured-state diagnostic fields are missing"
        )
    if (
        int(timeline.get("frame_count") or 0) != 531
        or float(timeline.get("output_fps") or 0) != 20
        or receipt.get("observation_conditioned") is not True
        or receipt.get("action_only_transfer") is not False
    ):
        raise VisibleDivergenceStudioError(
            "OR34 measured-state proof boundary does not verify"
        )
    contact = int(dynamics["first_selected_jaw_contact_sample"])
    pawn_motion = int(dynamics["first_motion_over_1mm_sample"])
    physical_lift = int(result["physical_lift_interval_samples"][0])
    measured_endpoints = {
        "initial": {
            "pixel_error": visible["registered_initial_pawn_error_px"],
        },
        "terminal": {
            "pixel_error": visible["registered_terminal_pawn_error_px"],
        },
        "interpretation": result["interpretation"],
    }
    measured_markers = [
        {
            "sample": contact,
            "seconds": contact / 20.0,
            "label": "Raw-state jaw contact",
            "tone": "contact",
        },
        {
            "sample": pawn_motion,
            "seconds": pawn_motion / 20.0,
            "label": "Sim pawn motion > 1 mm",
            "tone": "divergence",
        },
        {
            "sample": physical_lift,
            "seconds": physical_lift / 20.0,
            "label": "Physical lift begins",
            "tone": "contact",
        },
    ]
    diagnostics = _build_verified_diagnostics(
        repo_root=repo_root,
        output_root=output_root,
        outputs=outputs,
        trajectory=trajectory,
        result=result,
        pawn_motion=pawn_motion,
        physical_lift=physical_lift,
        expected_frame_count=531,
    )
    baseline_variant = {
        "id": "identified_plant",
        "label": "Identified plant",
        "subtitle": "Gateway commands → fitted effective plant",
        "proof_badge": "Identified-plant command replay · display-warped diagnostic",
        "artifact_sha256": baseline["artifact_sha256"],
        "simulator": baseline["media"]["simulator"],
        "markers": baseline["markers"],
        "divergence_boundary": baseline["divergence_boundary"],
        "registered_planar_endpoints": baseline[
            "registered_planar_endpoints"
        ],
    }
    measured_variant = {
        "id": "measured_state",
        "label": "Raw measured state",
        "subtitle": "531 follower readings → natural MuJoCo object",
        "proof_badge": "Observation-conditioned FK mirror · display-warped diagnostic",
        "artifact_sha256": receipt["artifact_sha256"],
        "simulator": measured_media["simulator"],
        "markers": measured_markers,
        "divergence_boundary": {
            "sample_interval": [pawn_motion, physical_lift],
            "seconds": [pawn_motion / 20.0, physical_lift / 20.0],
            "interpretation": result["interpretation"],
        },
        "registered_planar_endpoints": measured_endpoints,
    }
    return {
        **baseline,
        "schema_version": "sim2claw.visible_divergence_studio_projection.v2",
        "artifact_sha256": receipt["artifact_sha256"],
        "media": measured_media,
        "markers": measured_markers,
        "divergence_boundary": measured_variant["divergence_boundary"],
        "registered_planar_endpoints": measured_endpoints,
        "default_variant": "measured_state",
        "variants": {
            "measured_state": measured_variant,
            "identified_plant": baseline_variant,
        },
        "trajectory_comparison": trajectory,
        "diagnostics": diagnostics,
        "observation_conditioned": True,
        "action_only_transfer": False,
    }


def load_visible_divergence_studio(
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Return a read-only, hash-verified browser projection of OR26."""

    repo_root = repo_root.resolve()
    closeout_path = (repo_root / CLOSEOUT_PATH).resolve()
    closeout = _json(closeout_path)
    if (
        closeout.get("schema_version") != EXPECTED_CLOSEOUT_SCHEMA
        or closeout.get("status") != "PASS_SYNCHRONIZED_VISIBLE_DIVERGENCE_VIDEO"
    ):
        raise VisibleDivergenceStudioError("OR26 closeout is not admitted")

    receipt_binding = closeout.get("receipt")
    if not isinstance(receipt_binding, dict):
        raise VisibleDivergenceStudioError("OR26 receipt binding is missing")
    receipt_path = (repo_root / str(receipt_binding.get("path") or "")).resolve()
    if (
        not receipt_path.is_relative_to(repo_root)
        or not receipt_path.is_file()
        or _sha256(receipt_path) != receipt_binding.get("sha256")
    ):
        raise VisibleDivergenceStudioError("OR26 receipt hash does not verify")
    receipt = _json(receipt_path)
    if (
        receipt.get("schema_version") != EXPECTED_RECEIPT_SCHEMA
        or receipt.get("status") != "PASS_SYNCHRONIZED_VISIBLE_DIVERGENCE_VIDEO"
        or receipt.get("artifact_sha256") != receipt_binding.get("artifact_sha256")
    ):
        raise VisibleDivergenceStudioError("OR26 receipt identity does not verify")

    output_root = receipt_path.parent.resolve()
    output_bindings = receipt.get("outputs")
    if not isinstance(output_bindings, dict):
        raise VisibleDivergenceStudioError("OR26 output bindings are missing")
    names = {
        "physical": (
            "physical_video_path",
            "physical_video_sha256",
        ),
        "simulator": (
            "simulator_video_path",
            "simulator_video_sha256",
        ),
        "comparison": (
            "comparison_video_path",
            "comparison_video_sha256",
        ),
        "poster": (
            "poster_path",
            "poster_sha256",
        ),
    }
    media: dict[str, dict[str, str]] = {}
    for key, (path_key, sha_key) in names.items():
        relative_name = str(output_bindings.get(path_key) or "")
        expected_sha256 = str(output_bindings.get(sha_key) or "")
        path = _verified_file(
            repo_root=repo_root,
            output_root=output_root,
            relative_name=relative_name,
            expected_sha256=expected_sha256,
        )
        media[key] = {
            "url": media_url(path, repo_root),
            "sha256": expected_sha256,
        }

    timeline = receipt.get("timeline")
    divergence = receipt.get("visible_divergence")
    registration = receipt.get("camera_and_display_registration")
    if not all(
        isinstance(value, dict)
        for value in (timeline, divergence, registration)
    ):
        raise VisibleDivergenceStudioError("OR26 timing or divergence fields are missing")
    boundary = divergence.get("earliest_contact_consequence_divergence_boundary")
    endpoints = divergence.get("registered_planar_endpoints")
    if not isinstance(boundary, dict) or not isinstance(endpoints, dict):
        raise VisibleDivergenceStudioError("OR26 visible boundary does not verify")

    frame_count = int(timeline.get("frame_count") or 0)
    fps = float(timeline.get("output_fps") or 0)
    if frame_count != 531 or fps != 20:
        raise VisibleDivergenceStudioError("OR26 canonical timeline does not verify")

    markers = [
        {
            "sample": int(divergence["simulator_first_unilateral_contact_sample"]),
            "label": "Unilateral contact",
            "tone": "contact",
        },
        {
            "sample": int(divergence["simulator_first_tilt_over_5_degrees_sample"]),
            "label": "Tilt > 5°",
            "tone": "divergence",
        },
        {
            "sample": int(divergence["simulator_first_bilateral_contact_sample"]),
            "label": "Bilateral contact",
            "tone": "contact",
        },
        {
            "sample": int(divergence["simulator_first_sustained_support_loss_sample"]),
            "label": "Support loss",
            "tone": "divergence",
        },
    ]
    for marker in markers:
        marker["seconds"] = marker["sample"] / fps

    baseline = {
        "schema_version": "sim2claw.visible_divergence_studio_projection.v1",
        "available": True,
        "read_only": True,
        "physical_authority": False,
        "global_mapping_approved": False,
        "physics_success_claim": False,
        "task_success_claim": False,
        "transfer_claim": False,
        "artifact_sha256": receipt["artifact_sha256"],
        "timeline": {
            "frame_count": frame_count,
            "fps": fps,
            "duration_seconds": frame_count / fps,
            "missing_physical_frame_count": int(
                timeline.get("missing_physical_frame_count") or 0
            ),
        },
        "media": media,
        "markers": markers,
        "divergence_boundary": {
            "sample_interval": boundary["sample_interval"],
            "seconds": boundary["seconds"],
            "interpretation": boundary["interpretation"],
        },
        "registered_planar_endpoints": endpoints,
        "registration": {
            "post_warp_board_corner_rms_px": registration[
                "post_warp_board_corner_rms_px"
            ],
            "display_homography_is_metric_camera_calibration": registration[
                "display_homography_is_metric_camera_calibration"
            ],
            "global_mapping_approved": registration["global_mapping_approved"],
        },
    }
    return _with_measured_state_variant(
        repo_root=repo_root,
        baseline=baseline,
    )
