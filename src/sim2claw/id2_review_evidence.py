"""Strictly offline data-collection validation and analysis for the three ID2 review gates.

Implements deterministic, fail-closed offline analyzers and dry-run fixtures for the
three reopen requirements recorded in
``runs/sync-button/id2-retained-start-20261205/independent-review.json``
(``decision_id: id2-parked-72c86beffd8b-independent-physical-review``):

1. **Scaled side view of elbow clearance and cable** at park raw 2887.
2. **Torque-off force-gauge load/unload** near park with single-clock six-encoder
   telemetry and synchronized side video through hands-clear rest.
3. **Contained firmware-3.9 bench servo characterization** across retained enable
   (cap 50), commanded disable, and actual supply interruption (including cap reset),
   plus cross-gate impulse-vs-passive comparison.

Authority boundary: strictly offline file analysis and synthetic dry runs only.
Nothing in this module opens a camera, serial port, servo, or physical gateway,
modifies existing approvals, or grants physical execution authority.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


BLOCKING_REVIEW_ID = "id2-parked-72c86beffd8b-independent-physical-review"
BLOCKING_REVIEW_RELPATH = "runs/sync-button/id2-retained-start-20261205/independent-review.json"

PARK_JOINT_ORDER: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
PARK_RAW_COUNTS: tuple[int, ...] = (2043, 1085, 2887, 1205, 3561, 2045)
COUNTS_PER_DEG = 4095.0 / 360.0
DEG_PER_COUNT = 360.0 / 4095.0

# Corrected CAD elbow-zero model from
# runs/sync-button/elbow-release-existing-evidence/holder-cable-map-9WPg0lpb/model-correction.json
ELBOW_ZERO_CORRECTION_DEG = -5.40
ELBOW_ZERO_UNCERTAINTY_DEG = 0.44
ELBOW_PARK_RAW = 2887
ELBOW_PARK_CAD_HOLDER_GAP_MM = 25.34
ELBOW_FOLD_GAP_SLOPE_MM_PER_DEG = 1.623
ELBOW_CAD_CONTACT_RAW = 3066
ELBOW_GATEWAY_REJECT_SHOULDER32_RAW = 3008
ELBOW_GATEWAY_REJECT_FIXED_PEERS_RAW = 3028

# Screened native clearance box from runs/sync-button/id2-retained-start-20261205/geometry/assessment.json
DEFAULT_SCREENED_PITCH_ENVELOPE_COUNTS = 75
DEFAULT_MIN_CABLE_CLEARANCE_MM = 3.0
DEFAULT_MAX_CAMERA_GAP_MS = 150.0
DEFAULT_MAX_ENCODER_GAP_MS = 250.0
DEFAULT_BREAKAWAY_THRESHOLD_COUNTS = 2

SIDE_VIEW_INPUT_SCHEMA = "sim2claw.id2_scaled_side_view_input.v1"
SIDE_VIEW_RECEIPT_SCHEMA = "sim2claw.id2_scaled_side_view_receipt.v1"
FORCE_GAUGE_INPUT_SCHEMA = "sim2claw.id2_force_gauge_trial_input.v1"
FORCE_GAUGE_RECEIPT_SCHEMA = "sim2claw.id2_force_gauge_receipt.v1"
FW39_INPUT_SCHEMA = "sim2claw.id2_fw39_bench_input.v1"
FW39_RECEIPT_SCHEMA = "sim2claw.id2_fw39_bench_receipt.v1"
REOPEN_SYNTHESIS_SCHEMA = "sim2claw.id2_reopen_readiness_synthesis.v1"


class ReviewEvidenceError(ValueError):
    """Raised when offline review evidence inputs are malformed or missing."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_input_path(raw: str | Path, base_dir: Path) -> Path:
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve()


def _require_finite_positive(value: Any, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ReviewEvidenceError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ReviewEvidenceError(f"{name} must be > 0 (got {value!r})")
    return num


def _require_finite_non_negative(value: Any, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ReviewEvidenceError(f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ReviewEvidenceError(f"{name} must be >= 0 (got {value!r})")
    return num


def _point_to_segment_distance(
    p: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[float, np.ndarray]:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.linalg.norm(p - a)), a.copy()
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj)), proj


def _segment_to_segment_distance(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return exact minimum Euclidean distance and witness points between two 2D segments."""

    def cross2(u: np.ndarray, v: np.ndarray) -> float:
        return float(u[0] * v[1] - u[1] * v[0])

    d1 = a1 - a0
    d2 = b1 - b0
    denom = cross2(d1, d2)
    if abs(denom) > 1e-12:
        diff = b0 - a0
        t = cross2(diff, d2) / denom
        u = cross2(diff, d1) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            inter = a0 + t * d1
            return 0.0, inter, inter.copy()

    candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    for p in (a0, a1):
        dist, q = _point_to_segment_distance(p, b0, b1)
        candidates.append((dist, p.copy(), q))
    for q in (b0, b1):
        dist, p = _point_to_segment_distance(q, a0, a1)
        candidates.append((dist, p, q.copy()))
    return min(candidates, key=lambda item: item[0])


def polyline_min_distance(
    poly_a: Sequence[Sequence[float]], poly_b: Sequence[Sequence[float]]
) -> tuple[float, np.ndarray, np.ndarray]:
    """Minimum Euclidean distance in pixels between two polylines (or point sets)."""

    pts_a = np.asarray(poly_a, dtype=np.float64)
    pts_b = np.asarray(poly_b, dtype=np.float64)
    if pts_a.ndim != 2 or pts_a.shape[1] != 2 or len(pts_a) < 1:
        raise ReviewEvidenceError("Polyline A must have shape (N, 2) with N >= 1")
    if pts_b.ndim != 2 or pts_b.shape[1] != 2 or len(pts_b) < 1:
        raise ReviewEvidenceError("Polyline B must have shape (M, 2) with M >= 1")

    segs_a = (
        [(pts_a[i], pts_a[i + 1]) for i in range(len(pts_a) - 1)]
        if len(pts_a) >= 2
        else [(pts_a[0], pts_a[0])]
    )
    segs_b = (
        [(pts_b[j], pts_b[j + 1]) for j in range(len(pts_b) - 1)]
        if len(pts_b) >= 2
        else [(pts_b[0], pts_b[0])]
    )
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for a0, a1 in segs_a:
        for b0, b1 in segs_b:
            cand = _segment_to_segment_distance(a0, a1, b0, b1)
            if best is None or cand[0] < best[0]:
                best = cand
    assert best is not None
    return best


def predicted_cad_holder_gap_mm(elbow_raw: int) -> tuple[float, tuple[float, float]]:
    """Estimate corrected CAD holder-to-upper-arm gap (mm) and ±0.44° zero range."""

    delta_deg = (float(elbow_raw) - float(ELBOW_PARK_RAW)) * DEG_PER_COUNT
    nominal = max(0.0, ELBOW_PARK_CAD_HOLDER_GAP_MM - ELBOW_FOLD_GAP_SLOPE_MM_PER_DEG * delta_deg)
    half_band = ELBOW_FOLD_GAP_SLOPE_MM_PER_DEG * ELBOW_ZERO_UNCERTAINTY_DEG
    return round(nominal, 2), (
        round(max(0.0, nominal - half_band), 2),
        round(nominal + half_band, 2),
    )


def _extract_passive_reads(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized six-encoder read rows from Sim2Claw passive.json or JSONL."""

    if "reads" in payload and isinstance(payload["reads"], list):
        return [row for row in payload["reads"] if isinstance(row, dict)]
    if "samples" in payload and isinstance(payload["samples"], list):
        return [row for row in payload["samples"] if isinstance(row, dict)]
    if "raw" in payload and isinstance(payload["raw"], list):
        return [dict(payload)]
    raise ReviewEvidenceError("Encoder readback file has no recognized reads/samples list")


def _load_encoder_reads(path: Path) -> tuple[str, list[dict[str, Any]]]:
    if not path.is_file():
        raise ReviewEvidenceError(f"Encoder readback file not found: {path}")
    digest = sha256_file(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ReviewEvidenceError(f"Encoder readback file is empty: {path}")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return digest, rows
    payload = json.loads(text)
    if isinstance(payload, list):
        return digest, payload
    if isinstance(payload, dict):
        return digest, _extract_passive_reads(payload)
    raise ReviewEvidenceError(f"Unsupported encoder readback structure in {path}")


def _verify_park_readback(
    path: Path,
    *,
    expected_park_raw: Sequence[int] = PARK_RAW_COUNTS,
    pose_tolerance_counts: int = 2,
) -> dict[str, Any]:
    digest, reads = _load_encoder_reads(path)
    if not reads:
        raise ReviewEvidenceError(f"Park readback has zero samples: {path}")

    all_torque_off = True
    zero_writes = True
    max_pose_err = 0
    first_raw: list[int] | None = None
    for row in reads:
        raw = row.get("raw")
        if not isinstance(raw, list) or len(raw) != 6:
            raise ReviewEvidenceError(f"Park readback row missing 6 raw encoder counts: {row!r}")
        raw_int = [int(v) for v in raw]
        if first_raw is None:
            first_raw = raw_int
        err = max(abs(a - b) for a, b in zip(raw_int, expected_park_raw, strict=True))
        max_pose_err = max(max_pose_err, err)

        torque = row.get("torque")
        if row.get("all_six_torque_off") is not True or torque != [0, 0, 0, 0, 0, 0]:
            all_torque_off = False
        if int(row.get("register_writes_sent", 0)) != 0:
            zero_writes = False

    return {
        "path": str(path),
        "sha256": digest,
        "sample_count": len(reads),
        "first_raw": first_raw,
        "expected_park_raw": list(expected_park_raw),
        "max_pose_error_counts": max_pose_err,
        "pose_matches_park": max_pose_err <= pose_tolerance_counts,
        "all_six_torque_off": all_torque_off,
        "zero_register_writes": zero_writes,
    }


# ---------------------------------------------------------------------------
# Gate 1: Scaled side view of elbow clearance and cable
# ---------------------------------------------------------------------------


def analyze_scaled_side_view(
    input_path: Path,
    output_dir: Path,
    *,
    min_cable_clearance_mm: float = DEFAULT_MIN_CABLE_CLEARANCE_MM,
) -> dict[str, Any]:
    """Validate and measure a saved scaled side view of the elbow gap and harness."""

    resolved_input = Path(input_path).resolve()
    if not resolved_input.is_file():
        raise ReviewEvidenceError(f"Scaled side-view input JSON not found: {resolved_input}")
    spec = json.loads(resolved_input.read_text(encoding="utf-8"))
    if spec.get("schema_version") != SIDE_VIEW_INPUT_SCHEMA:
        raise ReviewEvidenceError(
            f"Expected schema_version {SIDE_VIEW_INPUT_SCHEMA!r}, got {spec.get('schema_version')!r}"
        )

    base_dir = resolved_input.parent
    image_path = _resolve_input_path(spec["image_path"], base_dir)
    if not image_path.is_file():
        raise ReviewEvidenceError(f"Side-view image not found: {image_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise ReviewEvidenceError(f"Could not decode side-view image: {image_path}")
    image_sha = sha256_file(image_path)

    proof_class = str(spec.get("proof_class") or "offline_dry_run_fixture")
    elbow_raw = int(spec.get("elbow_raw", ELBOW_PARK_RAW))
    along_fold_axis = bool(spec.get("along_fold_axis_confirmed", False))
    scale_in_plane = bool(spec.get("scale_target_in_gap_plane", False))

    scale_ref = spec.get("scale_reference")
    if not isinstance(scale_ref, dict):
        raise ReviewEvidenceError("scale_reference object is required")
    p0 = np.asarray(scale_ref["p0_px"], dtype=np.float64)
    p1 = np.asarray(scale_ref["p1_px"], dtype=np.float64)
    if p0.shape != (2,) or p1.shape != (2,):
        raise ReviewEvidenceError("scale_reference p0_px and p1_px must be 2-element pixel pairs")
    known_mm = _require_finite_positive(scale_ref.get("known_length_mm"), "known_length_mm")
    pick_sd_px = _require_finite_non_negative(
        scale_ref.get("pick_uncertainty_px", 2.0), "pick_uncertainty_px"
    )
    scale_span_px = float(np.linalg.norm(p1 - p0))
    if scale_span_px < 20.0:
        raise ReviewEvidenceError(
            f"Scale reference span {scale_span_px:.2f} px is too short (minimum 20 px)"
        )
    mm_per_px = known_mm / scale_span_px
    rel_scale_unc = (math.sqrt(2.0) * pick_sd_px) / scale_span_px

    upper_edge = spec.get("upper_arm_inner_edge_px")
    holder_edge = spec.get("holder_lower_edge_px")
    gap_px, gap_pt_a, gap_pt_b = polyline_min_distance(upper_edge, holder_edge)
    gap_mm = gap_px * mm_per_px
    gap_unc_mm = math.hypot(math.sqrt(2.0) * pick_sd_px * mm_per_px, gap_mm * rel_scale_unc)
    cad_nominal_mm, cad_range_mm = predicted_cad_holder_gap_mm(elbow_raw)
    cad_residual_mm = gap_mm - cad_nominal_mm

    park_readback_check: dict[str, Any] | None = None
    if spec.get("park_readback_path"):
        rb_path = _resolve_input_path(spec["park_readback_path"], base_dir)
        park_readback_check = _verify_park_readback(rb_path)

    cables_raw = spec.get("cables")
    if not isinstance(cables_raw, list) or not cables_raw:
        raise ReviewEvidenceError("At least one cable entry is required in cables[]")

    cable_reports: list[dict[str, Any]] = []
    all_cables_resolved = True
    all_cables_clear = True
    draw = image.copy()

    # Draw scale bar and upper/holder geometry on annotated review image.
    cv2.line(
        draw,
        tuple(np.rint(p0).astype(int)),
        tuple(np.rint(p1).astype(int)),
        (255, 220, 40),
        2,
    )
    cv2.putText(
        draw,
        f"scale {known_mm:.1f} mm ({mm_per_px:.3f} mm/px)",
        tuple(np.rint(p0 + np.array([6, -8])).astype(int)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 220, 40),
        1,
    )
    for poly, color in ((upper_edge, (80, 220, 255)), (holder_edge, (255, 160, 60))):
        pts = np.rint(np.asarray(poly, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(draw, [pts], False, color, 2)
    cv2.line(
        draw,
        tuple(np.rint(gap_pt_a).astype(int)),
        tuple(np.rint(gap_pt_b).astype(int)),
        (48, 240, 120),
        2,
    )
    mid_gap = np.rint(0.5 * (gap_pt_a + gap_pt_b)).astype(int)
    cv2.putText(
        draw,
        f"gap {gap_mm:.1f}+/-{gap_unc_mm:.1f} mm",
        (int(mid_gap[0]) + 6, int(mid_gap[1])),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (48, 240, 120),
        2,
    )

    for cable in cables_raw:
        name = str(cable["name"])
        routing_observed = bool(cable.get("routing_observed_through_gap", False))
        inside_plane = cable.get("inside_closing_plane")
        if inside_plane is not None and type(inside_plane) is not bool:
            raise ReviewEvidenceError(f"Cable {name!r} inside_closing_plane must be bool or null")
        pts = cable.get("points_px") or []
        min_to_upper_mm: float | None = None
        min_to_holder_mm: float | None = None
        min_link_mm: float | None = None
        if pts:
            d_u, _, _ = polyline_min_distance(pts, upper_edge)
            d_h, _, _ = polyline_min_distance(pts, holder_edge)
            min_to_upper_mm = round(d_u * mm_per_px, 2)
            min_to_holder_mm = round(d_h * mm_per_px, 2)
            min_link_mm = round(min(d_u, d_h) * mm_per_px, 2)

        depth_resolved = routing_observed and (inside_plane is not None)
        clear_of_pinch = depth_resolved and (
            (inside_plane is False)
            or (min_link_mm is not None and (min_link_mm - gap_unc_mm) >= min_cable_clearance_mm)
        )
        if not depth_resolved:
            all_cables_resolved = False
        if not clear_of_pinch:
            all_cables_clear = False

        color = (48, 240, 120) if clear_of_pinch else (40, 80, 255)
        if pts:
            c_pts = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(draw, [c_pts], False, color, 2)
            cv2.putText(
                draw,
                name,
                (int(c_pts[0, 0, 0]) + 4, int(c_pts[0, 0, 1]) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        cable_reports.append(
            {
                "name": name,
                "routing_observed_through_gap": routing_observed,
                "inside_closing_plane": inside_plane,
                "depth_resolved": depth_resolved,
                "min_distance_to_upper_arm_mm": min_to_upper_mm,
                "min_distance_to_holder_mm": min_to_holder_mm,
                "min_link_clearance_mm": min_link_mm,
                "clear_of_pinch_zone": clear_of_pinch,
                "hidden_spans": list(cable.get("hidden_spans") or []),
            }
        )

    park_ok = (
        park_readback_check is not None
        and park_readback_check["all_six_torque_off"]
        and park_readback_check["zero_register_writes"]
        and park_readback_check["pose_matches_park"]
    )
    cad_consistent = abs(cad_residual_mm) <= (gap_unc_mm + 2.5)
    checks = {
        "along_fold_axis_confirmed": along_fold_axis,
        "scale_target_in_gap_plane": scale_in_plane,
        "park_readback_verified_torque_off": park_ok,
        "holder_gap_positive_and_bounded": (gap_mm - gap_unc_mm) > 0.0,
        "holder_gap_consistent_with_corrected_cad": cad_consistent,
        "all_cables_depth_resolved": all_cables_resolved,
        "all_cables_clear_of_pinch_zone": all_cables_clear,
    }
    blockers = [key for key, passed in checks.items() if not passed]
    gate_passed = len(blockers) == 0

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    review_img_path = out_path / "review.jpg"
    if not cv2.imwrite(str(review_img_path), draw):
        raise ReviewEvidenceError(f"Could not write side-view review image: {review_img_path}")

    receipt: dict[str, Any] = {
        "schema_version": SIDE_VIEW_RECEIPT_SCHEMA,
        "requirement": "gate_1_scaled_side_view_elbow_clearance_and_cable",
        "blocking_review_id": BLOCKING_REVIEW_ID,
        "proof_class": proof_class,
        "hardware_accessed": False,
        "physical_authority": False,
        "status": "pass" if gate_passed else "incomplete_blocked",
        "gate_passed": gate_passed,
        "blockers": blockers,
        "input_json": str(resolved_input),
        "input_sha256": sha256_file(resolved_input),
        "image_path": str(image_path),
        "image_sha256": image_sha,
        "image_shape": list(image.shape),
        "elbow_raw": elbow_raw,
        "scale": {
            "known_length_mm": known_mm,
            "span_px": round(scale_span_px, 2),
            "mm_per_px": round(mm_per_px, 5),
            "pick_uncertainty_px": pick_sd_px,
            "relative_scale_uncertainty": round(rel_scale_unc, 5),
            "scale_target_in_gap_plane": scale_in_plane,
        },
        "holder_gap": {
            "measured_px": round(gap_px, 2),
            "measured_mm": round(gap_mm, 2),
            "uncertainty_mm": round(gap_unc_mm, 2),
            "lower_bound_mm": round(max(0.0, gap_mm - gap_unc_mm), 2),
            "corrected_cad_nominal_mm": cad_nominal_mm,
            "corrected_cad_zero_uncertainty_range_mm": list(cad_range_mm),
            "measured_minus_cad_mm": round(cad_residual_mm, 2),
            "witness_upper_arm_px": [round(float(gap_pt_a[0]), 2), round(float(gap_pt_a[1]), 2)],
            "witness_holder_px": [round(float(gap_pt_b[0]), 2), round(float(gap_pt_b[1]), 2)],
        },
        "park_readback": park_readback_check,
        "cables": cable_reports,
        "checks": checks,
        "review_image": "review.jpg",
        "completed_at": _utc_now(),
    }
    (out_path / "scaled_side_view_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# Gate 2: Torque-off force-gauge load/unload with synchronized encoders + video
# ---------------------------------------------------------------------------


def _load_camera_frames_index(path: Path) -> tuple[str, list[float]]:
    if not path.is_file():
        raise ReviewEvidenceError(f"Camera frames.jsonl not found: {path}")
    digest = sha256_file(path)
    stamps: list[float] = []
    last_frame = -1
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        frame_idx = int(row["frame"])
        stamp = float(row["host_monotonic_s"])
        if frame_idx != last_frame + 1:
            raise ReviewEvidenceError(
                f"Non-sequential camera frame index {frame_idx} after {last_frame} in {path}"
            )
        if stamps and stamp <= stamps[-1]:
            raise ReviewEvidenceError(f"Non-monotonic camera timestamp {stamp} in {path}")
        stamps.append(stamp)
        last_frame = frame_idx
    if not stamps:
        raise ReviewEvidenceError(f"Camera frames.jsonl is empty: {path}")
    return digest, stamps


def _analyze_single_force_trial(
    trial: Mapping[str, Any],
    base_dir: Path,
    *,
    breakaway_threshold_counts: int,
    max_camera_gap_ms: float,
    max_encoder_gap_ms: float,
    cleared_pitch_envelope_counts: int,
) -> dict[str, Any]:
    trial_id = str(trial["trial_id"])
    direction = str(trial["loading_direction"])
    target_joint = str(trial.get("target_joint", "elbow_flex"))
    if target_joint not in PARK_JOINT_ORDER:
        raise ReviewEvidenceError(f"Unknown target_joint {target_joint!r}")
    target_idx = PARK_JOINT_ORDER.index(target_joint)

    lever_arm_m = _require_finite_positive(trial.get("lever_arm_m"), "lever_arm_m")
    lever_unc_m = _require_finite_non_negative(trial.get("lever_arm_uncertainty_m", 0.002), "lever_arm_uncertainty_m")
    force_unc_n = _require_finite_non_negative(trial.get("force_uncertainty_n", 0.1), "force_uncertainty_n")
    gauge_calibrated = bool(trial.get("force_gauge_calibrated", False))
    travel_limit_counts = int(trial.get("mechanical_travel_limit_counts", cleared_pitch_envelope_counts))

    enc_path = _resolve_input_path(trial["encoder_log_path"], base_dir)
    enc_sha, reads = _load_encoder_reads(enc_path)
    if len(reads) < 2:
        raise ReviewEvidenceError(f"Trial {trial_id!r} requires >= 2 encoder samples")

    cam_path = _resolve_input_path(trial["side_camera_frames_path"], base_dir)
    cam_sha, cam_stamps = _load_camera_frames_index(cam_path)
    cam_gaps_ms = [(cam_stamps[i + 1] - cam_stamps[i]) * 1000.0 for i in range(len(cam_stamps) - 1)]
    max_obs_cam_gap_ms = max(cam_gaps_ms) if cam_gaps_ms else 0.0

    enc_times: list[float] = []
    enc_raw: list[list[int]] = []
    all_torque_off = True
    zero_writes = True
    for row in reads:
        t_s = float(
            row.get(
                "host_monotonic_s",
                row.get("read_completed_s", row.get("read_started_s")),
            )
        )
        raw = [int(v) for v in row["raw"]]
        if len(raw) != 6:
            raise ReviewEvidenceError(f"Trial {trial_id!r} encoder row does not have 6 axes")
        if enc_times and t_s <= enc_times[-1]:
            raise ReviewEvidenceError(f"Non-monotonic encoder timestamp in {enc_path}")
        enc_times.append(t_s)
        enc_raw.append(raw)
        if row.get("all_six_torque_off") is not True or row.get("torque") != [0, 0, 0, 0, 0, 0]:
            all_torque_off = False
        if int(row.get("register_writes_sent", 0)) != 0:
            zero_writes = False

    enc_gaps_ms = [(enc_times[i + 1] - enc_times[i]) * 1000.0 for i in range(len(enc_times) - 1)]
    max_obs_enc_gap_ms = max(enc_gaps_ms) if enc_gaps_ms else 0.0
    camera_brackets_encoders = (
        cam_stamps[0] <= enc_times[0] + 0.05 and cam_stamps[-1] >= enc_times[-1] - 0.05
    )

    start_raw = enc_raw[0]
    start_err = max(abs(a - b) for a, b in zip(start_raw, PARK_RAW_COUNTS, strict=True))
    start_matches_park = start_err <= 2

    raw_arr = np.asarray(enc_raw, dtype=int)
    deltas = raw_arr - raw_arr[0]
    abs_deltas = np.abs(deltas)

    force_samples = trial.get("force_samples") or []
    if not isinstance(force_samples, list) or not force_samples:
        raise ReviewEvidenceError(f"Trial {trial_id!r} requires non-empty force_samples[]")

    f_times = [float(s["host_monotonic_s"]) for s in force_samples]
    f_vals = [float(s["force_n"]) for s in force_samples]
    f_phases = [str(s.get("phase", "")) for s in force_samples]
    if any(f_times[i + 1] < f_times[i] for i in range(len(f_times) - 1)):
        raise ReviewEvidenceError(f"Non-monotonic force_samples timestamps in {trial_id!r}")

    peak_abs_force_n = max(abs(v) for v in f_vals)
    peak_signed_force_n = max(f_vals, key=abs)
    peak_torque_nm = peak_abs_force_n * lever_arm_m
    peak_torque_unc_nm = math.hypot(
        force_unc_n * lever_arm_m, peak_abs_force_n * lever_unc_m
    )

    hands_clear_s = trial.get("hands_clear_host_s")
    if hands_clear_s is not None:
        hands_clear_s = float(hands_clear_s)
    else:
        rest_times = [t for t, ph in zip(f_times, f_phases) if ph == "hands_clear_rest"]
        hands_clear_s = rest_times[0] if rest_times else None

    # Find first breakaway across any joint (>= breakaway_threshold_counts).
    breakaway_idx: int | None = None
    for i in range(len(enc_raw)):
        if int(np.max(abs_deltas[i])) >= breakaway_threshold_counts:
            breakaway_idx = i
            break

    def _interp_force(t_query: float) -> float:
        return float(np.interp(t_query, f_times, f_vals))

    if peak_abs_force_n <= 1e-6:
        outcome = "zero_applied_force_baseline_only"
        breakaway_info: dict[str, Any] = {"observed": False}
    elif breakaway_idx is None:
        outcome = "lower_bound_only_no_motion"
        breakaway_info = {
            "observed": False,
            "static_hold_lower_bound_force_n": round(peak_abs_force_n, 3),
            "static_hold_lower_bound_torque_nm": round(peak_torque_nm, 4),
            "uncertainty_nm": round(peak_torque_unc_nm, 4),
        }
    else:
        outcome = "breakaway_measured"
        t_break = enc_times[breakaway_idx]
        f_break = _interp_force(t_break)
        tau_break = abs(f_break) * lever_arm_m
        tau_break_unc = math.hypot(force_unc_n * lever_arm_m, abs(f_break) * lever_unc_m)
        breakaway_info = {
            "observed": True,
            "host_monotonic_s": round(t_break, 6),
            "force_n": round(f_break, 3),
            "torque_nm": round(tau_break, 4),
            "uncertainty_nm": round(tau_break_unc, 4),
            "delta_counts_at_breakaway": deltas[breakaway_idx].tolist(),
        }

    # Per-joint signed peak excursion, settled delta, rebound, and coast after hands_clear_s.
    peak_signed_delta: dict[str, int] = {}
    peak_abs_delta: dict[str, int] = {}
    peak_abs_deg: dict[str, float] = {}
    settled_delta: dict[str, int] = {}
    rebound_counts: dict[str, int] = {}
    coast_after_hands_clear: dict[str, int] = {}

    rest_indices = (
        [i for i, t in enumerate(enc_times) if t >= hands_clear_s]
        if hands_clear_s is not None
        else []
    )
    hands_clear_covered = bool(rest_indices) and (enc_times[-1] - float(hands_clear_s)) >= 0.5

    for j_idx, j_name in enumerate(PARK_JOINT_ORDER):
        series = deltas[:, j_idx]
        p_idx = int(np.argmax(np.abs(series)))
        p_val = int(series[p_idx])
        s_val = int(series[-1])
        peak_signed_delta[j_name] = p_val
        peak_abs_delta[j_name] = abs(p_val)
        peak_abs_deg[j_name] = round(abs(p_val) * DEG_PER_COUNT, 3)
        settled_delta[j_name] = s_val
        rebound_counts[j_name] = abs(p_val - s_val)
        if rest_indices:
            base_rest = int(series[rest_indices[0]])
            coast = max(abs(int(series[k]) - base_rest) for k in rest_indices)
            coast_after_hands_clear[j_name] = coast
        else:
            coast_after_hands_clear[j_name] = 0

    pitch_max_excursion = max(
        peak_abs_delta[j] for j in ("shoulder_lift", "elbow_flex", "wrist_flex")
    )
    max_elbow_raw = int(np.max(raw_arr[:, 2]))
    stayed_inside_cleared = (
        pitch_max_excursion <= min(cleared_pitch_envelope_counts, travel_limit_counts)
        and max_elbow_raw < ELBOW_GATEWAY_REJECT_SHOULDER32_RAW
    )
    final_rest_settled = (
        len(rest_indices) >= 3
        and int(np.max(np.ptp(raw_arr[rest_indices[-3:]], axis=0))) <= 1
    )

    checks = {
        "force_gauge_calibrated": gauge_calibrated,
        "all_samples_torque_off": all_torque_off,
        "zero_register_writes": zero_writes,
        "starts_at_park": start_matches_park,
        "side_camera_brackets_encoders": camera_brackets_encoders,
        "camera_gaps_within_budget": max_obs_cam_gap_ms <= max_camera_gap_ms,
        "encoder_gaps_within_budget": max_obs_enc_gap_ms <= max_encoder_gap_ms,
        "non_zero_applied_load": peak_abs_force_n > 1e-6,
        "hands_clear_rest_recorded": hands_clear_covered and final_rest_settled,
        "stayed_inside_cleared_envelope": stayed_inside_cleared,
    }
    trial_blockers = [k for k, ok in checks.items() if not ok]
    return {
        "trial_id": trial_id,
        "loading_direction": direction,
        "target_joint": target_joint,
        "outcome": outcome,
        "trial_valid": len(trial_blockers) == 0,
        "blockers": trial_blockers,
        "encoder_log_path": str(enc_path),
        "encoder_log_sha256": enc_sha,
        "encoder_samples": len(reads),
        "encoder_span_s": round(enc_times[-1] - enc_times[0], 4),
        "max_encoder_gap_ms": round(max_obs_enc_gap_ms, 2),
        "side_camera_frames_path": str(cam_path),
        "side_camera_frames_sha256": cam_sha,
        "side_camera_frames": len(cam_stamps),
        "max_camera_gap_ms": round(max_obs_cam_gap_ms, 2),
        "lever_arm_m": lever_arm_m,
        "peak_signed_force_n": round(peak_signed_force_n, 3),
        "peak_torque_nm": round(peak_torque_nm, 4),
        "peak_torque_uncertainty_nm": round(peak_torque_unc_nm, 4),
        "breakaway": breakaway_info,
        "peak_signed_delta_counts": peak_signed_delta,
        "peak_abs_delta_deg": peak_abs_deg,
        "settled_delta_counts": settled_delta,
        "rebound_counts": rebound_counts,
        "coast_after_hands_clear_counts": coast_after_hands_clear,
        "max_elbow_raw_observed": max_elbow_raw,
        "pitch_max_excursion_counts": pitch_max_excursion,
        "checks": checks,
    }


def analyze_torque_off_force_gauge(
    input_path: Path,
    output_dir: Path,
    *,
    breakaway_threshold_counts: int = DEFAULT_BREAKAWAY_THRESHOLD_COUNTS,
    max_camera_gap_ms: float = DEFAULT_MAX_CAMERA_GAP_MS,
    max_encoder_gap_ms: float = DEFAULT_MAX_ENCODER_GAP_MS,
    cleared_pitch_envelope_counts: int = DEFAULT_SCREENED_PITCH_ENVELOPE_COUNTS,
) -> dict[str, Any]:
    """Analyze a torque-off force-gauge trial bundle (single or bidirectional)."""

    resolved_input = Path(input_path).resolve()
    if not resolved_input.is_file():
        raise ReviewEvidenceError(f"Force-gauge input JSON not found: {resolved_input}")
    spec = json.loads(resolved_input.read_text(encoding="utf-8"))
    if spec.get("schema_version") != FORCE_GAUGE_INPUT_SCHEMA:
        raise ReviewEvidenceError(
            f"Expected schema_version {FORCE_GAUGE_INPUT_SCHEMA!r}, got {spec.get('schema_version')!r}"
        )

    trials_raw = spec.get("trials")
    if not isinstance(trials_raw, list) or not trials_raw:
        raise ReviewEvidenceError("trials[] must contain at least one trial")

    required_directions = list(
        spec.get("required_directions") or ["fold_positive", "extend_negative"]
    )
    proof_class = str(spec.get("proof_class") or "offline_dry_run_fixture")
    base_dir = resolved_input.parent

    trial_reports = [
        _analyze_single_force_trial(
            trial,
            base_dir,
            breakaway_threshold_counts=breakaway_threshold_counts,
            max_camera_gap_ms=max_camera_gap_ms,
            max_encoder_gap_ms=max_encoder_gap_ms,
            cleared_pitch_envelope_counts=cleared_pitch_envelope_counts,
        )
        for trial in trials_raw
    ]

    valid_directions = sorted(
        {tr["loading_direction"] for tr in trial_reports if tr["trial_valid"]}
    )
    missing_directions = [d for d in required_directions if d not in valid_directions]

    # Conservative lower bound across all valid trials (min of measured breakaway or tested hold).
    torque_bounds: list[float] = []
    max_peak_coast_counts = 0
    max_pitch_excursion_counts = 0
    for tr in trial_reports:
        if not tr["trial_valid"]:
            continue
        max_pitch_excursion_counts = max(
            max_pitch_excursion_counts, int(tr["pitch_max_excursion_counts"])
        )
        max_peak_coast_counts = max(
            max_peak_coast_counts,
            max(int(v) for v in tr["coast_after_hands_clear_counts"].values()),
        )
        b = tr["breakaway"]
        if b.get("observed"):
            torque_bounds.append(max(0.0, float(b["torque_nm"]) - float(b["uncertainty_nm"])))
        elif "static_hold_lower_bound_torque_nm" in b:
            torque_bounds.append(
                max(
                    0.0,
                    float(b["static_hold_lower_bound_torque_nm"]) - float(b["uncertainty_nm"]),
                )
            )

    conservative_breakaway_lower_bound_nm = (
        round(min(torque_bounds), 4) if torque_bounds else None
    )
    all_trials_valid = all(tr["trial_valid"] for tr in trial_reports)
    bidirectional_covered = len(missing_directions) == 0
    checks = {
        "all_trials_valid_torque_off_and_synchronized": all_trials_valid,
        "bidirectional_directions_covered": bidirectional_covered,
        "conservative_breakaway_bound_established": conservative_breakaway_lower_bound_nm is not None,
    }
    blockers = [k for k, ok in checks.items() if not ok]
    gate_passed = len(blockers) == 0

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "schema_version": FORCE_GAUGE_RECEIPT_SCHEMA,
        "requirement": "gate_2_torque_off_force_gauge_sync_encoders_side_video",
        "blocking_review_id": BLOCKING_REVIEW_ID,
        "proof_class": proof_class,
        "hardware_accessed": False,
        "physical_authority": False,
        "status": "pass" if gate_passed else "incomplete_blocked",
        "gate_passed": gate_passed,
        "blockers": blockers,
        "input_json": str(resolved_input),
        "input_sha256": sha256_file(resolved_input),
        "required_directions": required_directions,
        "valid_directions": valid_directions,
        "missing_directions": missing_directions,
        "summary": {
            "conservative_breakaway_lower_bound_nm": conservative_breakaway_lower_bound_nm,
            "max_pitch_excursion_counts": max_pitch_excursion_counts,
            "max_coast_after_hands_clear_counts": max_peak_coast_counts,
            "cleared_pitch_envelope_counts": cleared_pitch_envelope_counts,
        },
        "checks": checks,
        "trials": trial_reports,
        "completed_at": _utc_now(),
    }
    (out_path / "force_gauge_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# Gate 3: Contained firmware-3.9 bench servo characterization
# ---------------------------------------------------------------------------


def _analyze_fw39_scenario(
    name: str,
    scenario: Mapping[str, Any],
) -> dict[str, Any]:
    samples = scenario.get("samples")
    if not isinstance(samples, list) or len(samples) < 2:
        raise ReviewEvidenceError(f"Scenario {name!r} requires >= 2 time-series samples")

    t = np.asarray([float(s["t_s"]) for s in samples], dtype=np.float64)
    if np.any(np.diff(t) <= 0.0):
        raise ReviewEvidenceError(f"Scenario {name!r} has non-monotonic t_s timestamps")
    pwm = np.asarray([float(s["phase_pwm_duty_frac"]) for s in samples], dtype=np.float64)
    supply_v = np.asarray([float(s["supply_v"]) for s in samples], dtype=np.float64)
    torque_nm = np.asarray([float(s["shaft_torque_nm"]) for s in samples], dtype=np.float64)
    angle_deg = np.asarray([float(s["shaft_angle_deg"]) for s in samples], dtype=np.float64)

    torque_impulse_nms = float(np.trapezoid(np.abs(torque_nm), t))
    peak_abs_torque_nm = float(np.max(np.abs(torque_nm)))
    peak_abs_pwm = float(np.max(np.abs(pwm)))
    angle_excursion_deg = float(np.max(np.abs(angle_deg - angle_deg[0])))
    min_supply_v = float(np.min(supply_v))
    max_supply_v = float(np.max(supply_v))

    cap_before = int(scenario["cap_register_before"])
    cap_after = int(scenario["cap_register_after"])
    goal_writes = int(scenario.get("goal_writes_sent", 0))
    torque_off_verified_after = bool(scenario.get("torque_off_verified_after", False))

    result: dict[str, Any] = {
        "scenario": name,
        "sample_count": len(samples),
        "duration_s": round(float(t[-1] - t[0]), 6),
        "cap_register_before": cap_before,
        "cap_register_after": cap_after,
        "goal_writes_sent": goal_writes,
        "torque_off_verified_after": torque_off_verified_after,
        "peak_abs_phase_pwm_duty_frac": round(peak_abs_pwm, 4),
        "peak_abs_shaft_torque_nm": round(peak_abs_torque_nm, 4),
        "abs_torque_impulse_nms": round(torque_impulse_nms, 6),
        "peak_angle_excursion_deg": round(angle_excursion_deg, 3),
        "supply_v_range": [round(min_supply_v, 3), round(max_supply_v, 3)],
    }

    if name == "actual_supply_interruption":
        # Check that supply voltage genuinely collapsed (< 1.0 V) and record cap reset behavior.
        result["supply_collapse_observed"] = bool(min_supply_v < 1.0 and max_supply_v >= 6.0)
        result["cap_reset_to_eeprom_observed"] = bool(cap_before == 50 and cap_after == 1000)
    elif name == "commanded_disable":
        event_t = scenario.get("command_sent_t_s")
        if event_t is not None:
            event_t = float(event_t)
            after_cmd = [i for i in range(len(t)) if t[i] >= event_t]
            zero_after = [i for i in after_cmd if float(abs(pwm[i])) <= 1e-3]
            result["cutoff_latency_ms"] = (
                round(float((t[zero_after[0]] - event_t) * 1000.0), 3) if zero_after else None
            )
            result["phase_zeroed_after_disable"] = bool(
                bool(zero_after) and float(abs(pwm[-1])) <= 1e-3
            )
        else:
            result["cutoff_latency_ms"] = None
            result["phase_zeroed_after_disable"] = bool(float(abs(pwm[-1])) <= 1e-3)
    elif name == "retained_enable_cap50":
        result["zero_goal_writes"] = bool(goal_writes == 0)
        result["staged_cap50"] = bool(cap_before == 50)

    return result


def analyze_fw39_servo_characterization(
    input_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Analyze contained firmware-3.9 bench servo characterization data."""

    resolved_input = Path(input_path).resolve()
    if not resolved_input.is_file():
        raise ReviewEvidenceError(f"FW 3.9 bench input JSON not found: {resolved_input}")
    spec = json.loads(resolved_input.read_text(encoding="utf-8"))
    if spec.get("schema_version") != FW39_INPUT_SCHEMA:
        raise ReviewEvidenceError(
            f"Expected schema_version {FW39_INPUT_SCHEMA!r}, got {spec.get('schema_version')!r}"
        )

    proof_class = str(spec.get("proof_class") or "offline_dry_run_fixture")
    unit = spec.get("bench_unit") or {}
    model_number = int(unit.get("model_number", -1))
    firmware = unit.get("firmware")
    firmware_ok = firmware == [3, 9]
    isolated_ok = bool(unit.get("isolated_single_unit_verified", False))
    contained_ok = bool(unit.get("mechanical_containment_verified", False))
    phase_connected_loaded = bool(unit.get("motor_phase_connected_under_load", False))

    required_scenarios = (
        "retained_enable_cap50",
        "commanded_disable",
        "actual_supply_interruption",
    )
    scenarios_raw = spec.get("scenarios") or {}
    scenario_reports: dict[str, dict[str, Any]] = {}
    missing_scenarios: list[str] = []
    for name in required_scenarios:
        if name not in scenarios_raw:
            missing_scenarios.append(name)
        else:
            scenario_reports[name] = _analyze_fw39_scenario(name, scenarios_raw[name])

    peak_onset_torque = (
        scenario_reports["retained_enable_cap50"]["peak_abs_shaft_torque_nm"]
        if "retained_enable_cap50" in scenario_reports
        else None
    )
    max_torque_all = (
        max(s["peak_abs_shaft_torque_nm"] for s in scenario_reports.values())
        if scenario_reports
        else None
    )
    max_impulse_all = (
        max(s["abs_torque_impulse_nms"] for s in scenario_reports.values())
        if scenario_reports
        else None
    )

    checks = {
        "same_model_sts3215_777": model_number == 777,
        "firmware_3_9_verified": firmware_ok,
        "isolated_single_unit_verified": isolated_ok,
        "mechanical_containment_verified": contained_ok,
        "motor_phase_connected_under_load": phase_connected_loaded,
        "all_three_scenarios_present": len(missing_scenarios) == 0,
        "retained_enable_zero_goal_writes_cap50": (
            "retained_enable_cap50" in scenario_reports
            and scenario_reports["retained_enable_cap50"].get("zero_goal_writes") is True
            and scenario_reports["retained_enable_cap50"].get("staged_cap50") is True
        ),
        "commanded_disable_phase_zeroed": (
            "commanded_disable" in scenario_reports
            and scenario_reports["commanded_disable"].get("phase_zeroed_after_disable") is True
            and scenario_reports["commanded_disable"].get("torque_off_verified_after") is True
        ),
        "supply_interruption_voltage_collapse_observed": (
            "actual_supply_interruption" in scenario_reports
            and scenario_reports["actual_supply_interruption"].get("supply_collapse_observed")
            is True
        ),
    }
    blockers = [k for k, ok in checks.items() if not ok]
    gate_passed = len(blockers) == 0

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "schema_version": FW39_RECEIPT_SCHEMA,
        "requirement": "gate_3_contained_firmware_3_9_servo_characterization",
        "blocking_review_id": BLOCKING_REVIEW_ID,
        "proof_class": proof_class,
        "hardware_accessed": False,
        "physical_authority": False,
        "status": "pass" if gate_passed else "incomplete_blocked",
        "gate_passed": gate_passed,
        "qualifies_loaded_follower_stimulus_bound": gate_passed,
        "blockers": blockers,
        "input_json": str(resolved_input),
        "input_sha256": sha256_file(resolved_input),
        "bench_unit": {
            "model_number": model_number,
            "firmware": firmware,
            "isolated_single_unit_verified": isolated_ok,
            "mechanical_containment_verified": contained_ok,
            "motor_phase_connected_under_load": phase_connected_loaded,
        },
        "missing_scenarios": missing_scenarios,
        "summary": {
            "retained_enable_peak_torque_nm": peak_onset_torque,
            "max_peak_torque_nm": max_torque_all,
            "max_abs_torque_impulse_nms": max_impulse_all,
            "cap_reset_on_supply_interruption": (
                scenario_reports["actual_supply_interruption"].get(
                    "cap_reset_to_eeprom_observed"
                )
                if "actual_supply_interruption" in scenario_reports
                else None
            ),
        },
        "checks": checks,
        "scenarios": scenario_reports,
        "completed_at": _utc_now(),
    }
    (out_path / "fw39_bench_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# Cross-gate synthesis for independent review handoff (NEVER self-approves)
# ---------------------------------------------------------------------------


def evaluate_reopen_readiness(
    side_view_receipt_path: Path,
    force_gauge_receipt_path: Path,
    fw39_bench_receipt_path: Path,
    output_dir: Path,
    *,
    torque_margin_factor: float = 1.25,
) -> dict[str, Any]:
    """Compare all three gate receipts offline and package an independent-review packet.

    This synthesis NEVER grants physical execution authority or modifies existing
    approvals; it only checks whether all three review prerequisites have complete,
    mutually consistent evidence ready for an independent physical reviewer.
    """

    p1 = Path(side_view_receipt_path).resolve()
    p2 = Path(force_gauge_receipt_path).resolve()
    p3 = Path(fw39_bench_receipt_path).resolve()
    r1 = json.loads(p1.read_text(encoding="utf-8"))
    r2 = json.loads(p2.read_text(encoding="utf-8"))
    r3 = json.loads(p3.read_text(encoding="utf-8"))

    if r1.get("schema_version") != SIDE_VIEW_RECEIPT_SCHEMA:
        raise ReviewEvidenceError("Invalid side-view receipt schema")
    if r2.get("schema_version") != FORCE_GAUGE_RECEIPT_SCHEMA:
        raise ReviewEvidenceError("Invalid force-gauge receipt schema")
    if r3.get("schema_version") != FW39_RECEIPT_SCHEMA:
        raise ReviewEvidenceError("Invalid FW 3.9 bench receipt schema")

    proof_classes = {
        "gate_1": r1.get("proof_class"),
        "gate_2": r2.get("proof_class"),
        "gate_3": r3.get("proof_class"),
    }
    all_physical_evidence = all(
        str(pc).startswith("physical_") for pc in proof_classes.values()
    )

    passive_bound_nm = r2.get("summary", {}).get("conservative_breakaway_lower_bound_nm")
    stimulus_peak_nm = r3.get("summary", {}).get("max_peak_torque_nm")
    stimulus_below_passive = (
        passive_bound_nm is not None
        and stimulus_peak_nm is not None
        and (float(stimulus_peak_nm) * torque_margin_factor) <= float(passive_bound_nm)
    )
    torque_margin_ratio = (
        round(float(passive_bound_nm) / max(float(stimulus_peak_nm), 1e-9), 3)
        if passive_bound_nm is not None and stimulus_peak_nm is not None
        else None
    )

    checks = {
        "gate_1_scaled_side_view_passed": bool(r1.get("gate_passed")),
        "gate_2_torque_off_force_gauge_passed": bool(r2.get("gate_passed")),
        "gate_3_fw39_bench_passed": bool(r3.get("gate_passed")),
        "stimulus_peak_below_passive_bound_with_margin": stimulus_below_passive,
        "all_three_gates_have_physical_proof_class": all_physical_evidence,
    }
    blockers = [k for k, ok in checks.items() if not ok]
    ready_for_independent_review = len(blockers) == 0

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "schema_version": REOPEN_SYNTHESIS_SCHEMA,
        "blocking_review_id": BLOCKING_REVIEW_ID,
        "blocking_review_path": BLOCKING_REVIEW_RELPATH,
        "approved": False,
        "physical_authority": False,
        "hardware_accessed": False,
        "ready_for_independent_physical_review": ready_for_independent_review,
        "status": (
            "ready_for_independent_review"
            if ready_for_independent_review
            else "blocked_missing_physical_evidence_or_margin"
        ),
        "blockers": blockers,
        "proof_classes": proof_classes,
        "inputs": {
            "gate_1_receipt": str(p1),
            "gate_1_sha256": sha256_file(p1),
            "gate_2_receipt": str(p2),
            "gate_2_sha256": sha256_file(p2),
            "gate_3_receipt": str(p3),
            "gate_3_sha256": sha256_file(p3),
        },
        "comparison": {
            "holder_gap_lower_bound_mm": r1.get("holder_gap", {}).get("lower_bound_mm"),
            "passive_breakaway_lower_bound_nm": passive_bound_nm,
            "fw39_max_peak_torque_nm": stimulus_peak_nm,
            "required_torque_margin_factor": torque_margin_factor,
            "observed_torque_margin_ratio": torque_margin_ratio,
            "stimulus_below_passive_with_margin": stimulus_below_passive,
        },
        "checks": checks,
        "completed_at": _utc_now(),
    }
    (out_path / "reopen_readiness_synthesis.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# End-to-end offline dry-run generator (real baselines + synthetic pass/fail)
# ---------------------------------------------------------------------------


def _write_synthetic_side_view_fixture(root: Path) -> Path:
    img = np.full((720, 1280, 3), 215, dtype=np.uint8)
    # Render a clean dark upper-arm block, white gap (~25.3 mm at 0.25 mm/px = 101.2 px),
    # forearm holder block, 50 mm scale bar (200 px), and black cable outside the closing plane.
    cv2.rectangle(img, (260, 180), (460, 520), (85, 90, 95), -1)  # upper arm
    cv2.rectangle(img, (561, 210), (740, 490), (110, 115, 120), -1)  # holder (101 px gap = 25.25 mm)
    cv2.line(img, (320, 120), (520, 120), (20, 20, 20), 4)  # 50 mm = 200 px scale bar
    cv2.polylines(
        img,
        [np.array([[760, 220], [785, 340], [790, 480]], dtype=np.int32).reshape(-1, 1, 2)],
        False,
        (25, 25, 25),
        6,
    )
    img_path = root / "synthetic_side_park_2887.png"
    assert cv2.imwrite(str(img_path), img)

    park_rb = root / "synthetic_park_readback.json"
    park_rb.write_text(
        json.dumps(
            {
                "reads": [
                    {
                        "raw": list(PARK_RAW_COUNTS),
                        "torque": [0, 0, 0, 0, 0, 0],
                        "all_six_torque_off": True,
                        "register_writes_sent": 0,
                        "read_started_s": 100.0,
                        "read_completed_s": 100.08,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    spec_path = root / "side_view_input.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": SIDE_VIEW_INPUT_SCHEMA,
                "proof_class": "offline_dry_run_fixture",
                "elbow_raw": ELBOW_PARK_RAW,
                "image_path": img_path.name,
                "park_readback_path": park_rb.name,
                "along_fold_axis_confirmed": True,
                "scale_target_in_gap_plane": True,
                "scale_reference": {
                    "p0_px": [320.0, 120.0],
                    "p1_px": [520.0, 120.0],
                    "known_length_mm": 50.0,
                    "pick_uncertainty_px": 1.5,
                },
                "upper_arm_inner_edge_px": [[460.0, 210.0], [460.0, 490.0]],
                "holder_lower_edge_px": [[561.0, 210.0], [561.0, 490.0]],
                "cables": [
                    {
                        "name": "lead_A_wrist_camera_usb",
                        "routing_observed_through_gap": True,
                        "inside_closing_plane": False,
                        "points_px": [[760.0, 220.0], [785.0, 340.0], [790.0, 480.0]],
                        "hidden_spans": [],
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return spec_path


def _write_synthetic_force_gauge_fixture(root: Path) -> Path:
    trials: list[dict[str, Any]] = []
    for t_idx, (direction, sign) in enumerate((("fold_positive", 1), ("extend_negative", -1))):
        t0 = 1000.0 + t_idx * 30.0
        enc_rows = []
        force_rows = []
        for k in range(30):
            ts = t0 + k * 0.1
            if k < 5:
                phase, f_val, elbow_delta, sh_delta = "baseline", 0.0, 0, 0
            elif k < 15:
                phase = "loading"
                f_val = sign * (0.35 * (k - 4))
                # Breakaway at k=12 (~2.8 N * 0.12 m = 0.336 N*m)
                elbow_delta = sign * (0 if k < 12 else (k - 11) * 3)
                sh_delta = sign * (0 if k < 13 else 1)
            elif k < 20:
                phase = "unloading"
                f_val = sign * max(0.0, 3.5 - 0.85 * (k - 14))
                elbow_delta = sign * 12
                sh_delta = sign * 1
            else:
                phase = "hands_clear_rest"
                f_val = 0.0
                # Coast 2 counts after hands clear then settle
                elbow_delta = sign * (13 if k == 20 else 14 if k == 21 else 13)
                sh_delta = sign * 1

            raw = list(PARK_RAW_COUNTS)
            raw[1] += sh_delta
            raw[2] += elbow_delta
            enc_rows.append(
                {
                    "host_monotonic_s": round(ts, 4),
                    "raw": raw,
                    "torque": [0, 0, 0, 0, 0, 0],
                    "all_six_torque_off": True,
                    "register_writes_sent": 0,
                }
            )
            force_rows.append(
                {"host_monotonic_s": round(ts, 4), "force_n": round(f_val, 3), "phase": phase}
            )

        enc_path = root / f"encoders_{direction}.jsonl"
        enc_path.write_text("\n".join(json.dumps(r) for r in enc_rows) + "\n", encoding="utf-8")

        cam_path = root / f"side_frames_{direction}.jsonl"
        cam_rows = [
            {
                "frame": f_idx,
                "video_pts_s": round(f_idx / 30.0, 6),
                "host_monotonic_s": round((t0 - 0.2) + f_idx / 30.0, 6),
            }
            for f_idx in range(105)
        ]
        cam_path.write_text("\n".join(json.dumps(r) for r in cam_rows) + "\n", encoding="utf-8")

        trials.append(
            {
                "trial_id": f"dryrun_{direction}",
                "loading_direction": direction,
                "target_joint": "elbow_flex",
                "force_gauge_calibrated": True,
                "lever_arm_m": 0.12,
                "lever_arm_uncertainty_m": 0.002,
                "force_uncertainty_n": 0.05,
                "mechanical_travel_limit_counts": 45,
                "hands_clear_host_s": round(t0 + 2.0, 4),
                "encoder_log_path": enc_path.name,
                "side_camera_frames_path": cam_path.name,
                "force_samples": force_rows,
            }
        )

    spec_path = root / "force_gauge_input.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": FORCE_GAUGE_INPUT_SCHEMA,
                "proof_class": "offline_dry_run_fixture",
                "required_directions": ["fold_positive", "extend_negative"],
                "trials": trials,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return spec_path


def _write_synthetic_fw39_fixture(
    root: Path,
    *,
    phase_connected_under_load: bool = True,
) -> Path:
    spec_path = root / (
        "fw39_bench_input_loaded.json"
        if phase_connected_under_load
        else "fw39_bench_input_open_phase.json"
    )
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": FW39_INPUT_SCHEMA,
                "proof_class": "offline_dry_run_fixture",
                "bench_unit": {
                    "model_number": 777,
                    "firmware": [3, 9],
                    "isolated_single_unit_verified": True,
                    "mechanical_containment_verified": True,
                    "motor_phase_connected_under_load": phase_connected_under_load,
                },
                "scenarios": {
                    "retained_enable_cap50": {
                        "cap_register_before": 50,
                        "cap_register_after": 50,
                        "goal_writes_sent": 0,
                        "torque_off_verified_after": True,
                        "samples": [
                            {"t_s": 0.00, "phase_pwm_duty_frac": 0.00, "supply_v": 12.1, "shaft_torque_nm": 0.00, "shaft_angle_deg": 0.00},
                            {"t_s": 0.01, "phase_pwm_duty_frac": 0.05, "supply_v": 12.0, "shaft_torque_nm": 0.14, "shaft_angle_deg": 0.12},
                            {"t_s": 0.05, "phase_pwm_duty_frac": 0.04, "supply_v": 12.0, "shaft_torque_nm": 0.11, "shaft_angle_deg": 0.18},
                            {"t_s": 0.15, "phase_pwm_duty_frac": 0.03, "supply_v": 12.0, "shaft_torque_nm": 0.08, "shaft_angle_deg": 0.18},
                        ],
                    },
                    "commanded_disable": {
                        "cap_register_before": 50,
                        "cap_register_after": 50,
                        "goal_writes_sent": 0,
                        "command_sent_t_s": 0.02,
                        "torque_off_verified_after": True,
                        "samples": [
                            {"t_s": 0.00, "phase_pwm_duty_frac": 0.04, "supply_v": 12.0, "shaft_torque_nm": 0.09, "shaft_angle_deg": 0.18},
                            {"t_s": 0.02, "phase_pwm_duty_frac": 0.04, "supply_v": 12.0, "shaft_torque_nm": 0.09, "shaft_angle_deg": 0.18},
                            {"t_s": 0.025, "phase_pwm_duty_frac": 0.00, "supply_v": 12.1, "shaft_torque_nm": 0.01, "shaft_angle_deg": 0.16},
                            {"t_s": 0.10, "phase_pwm_duty_frac": 0.00, "supply_v": 12.1, "shaft_torque_nm": 0.00, "shaft_angle_deg": 0.15},
                        ],
                    },
                    "actual_supply_interruption": {
                        "cap_register_before": 50,
                        "cap_register_after": 1000,
                        "goal_writes_sent": 0,
                        "torque_off_verified_after": True,
                        "samples": [
                            {"t_s": 0.00, "phase_pwm_duty_frac": 0.04, "supply_v": 12.0, "shaft_torque_nm": 0.09, "shaft_angle_deg": 0.18},
                            {"t_s": 0.02, "phase_pwm_duty_frac": 0.01, "supply_v": 2.4, "shaft_torque_nm": 0.02, "shaft_angle_deg": 0.14},
                            {"t_s": 0.04, "phase_pwm_duty_frac": 0.00, "supply_v": 0.1, "shaft_torque_nm": 0.00, "shaft_angle_deg": 0.09},
                            {"t_s": 0.15, "phase_pwm_duty_frac": 0.00, "supply_v": 0.0, "shaft_torque_nm": 0.00, "shaft_angle_deg": 0.08},
                        ],
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return spec_path


def run_offline_dry_run(
    output_dir: Path,
    *,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute complete offline dry runs for all three ID2 review requirements.

    Runs BOTH:
    1. **Saved Dec 5 bench baseline checks** (when ``runs_dir`` contains the saved
       ``id2-retained-start-20261205/passive-20261205T233038826980Z`` & Dec 7
       ``holder-cable-map-9WPg0lpb`` records), proving the analyzers fail closed on
       the exact missing physical observations.
    2. **Synthetic fixture end-to-end dry runs** (Gate 1 pass, Gate 2 bidirectional
       pass, Gate 3 open-phase fail-closed + loaded pass, and cross-gate synthesis).
    """

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fixtures_dir = out / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic fixture end-to-end dry runs
    g1_in = _write_synthetic_side_view_fixture(fixtures_dir)
    g1_receipt = analyze_scaled_side_view(g1_in, out / "synthetic-gate1-side-view")

    g2_in = _write_synthetic_force_gauge_fixture(fixtures_dir)
    g2_receipt = analyze_torque_off_force_gauge(g2_in, out / "synthetic-gate2-force-gauge")

    g3_open_in = _write_synthetic_fw39_fixture(fixtures_dir, phase_connected_under_load=False)
    g3_open_receipt = analyze_fw39_servo_characterization(
        g3_open_in, out / "synthetic-gate3-fw39-open-phase-control"
    )

    g3_loaded_in = _write_synthetic_fw39_fixture(fixtures_dir, phase_connected_under_load=True)
    g3_loaded_receipt = analyze_fw39_servo_characterization(
        g3_loaded_in, out / "synthetic-gate3-fw39-loaded"
    )

    synthesis_synthetic = evaluate_reopen_readiness(
        out / "synthetic-gate1-side-view" / "scaled_side_view_receipt.json",
        out / "synthetic-gate2-force-gauge" / "force_gauge_receipt.json",
        out / "synthetic-gate3-fw39-loaded" / "fw39_bench_receipt.json",
        out / "synthetic-cross-gate-synthesis",
    )

    # 2. Optional baseline dry-run against actual saved Dec 5 passive park + Dec 7 cable map
    saved_baseline: dict[str, Any] = {"available": False}
    if runs_dir is not None:
        runs_root = Path(runs_dir).resolve()
        passive_dir = (
            runs_root
            / "sync-button/id2-retained-start-20261205/passive-20261205T233038826980Z"
        )
        passive_json = passive_dir / "passive.json"
        side_frames = passive_dir / "innomaker_833/frames.jsonl"
        side_overlay = (
            runs_root
            / "sync-button/elbow-release-existing-evidence/holder-cable-map-9WPg0lpb/overlays/map-id5park-mid-innomaker_833.jpg"
        )
        if passive_json.is_file() and side_frames.is_file():
            baseline_dir = out / "saved-dec05-baseline-checks"
            baseline_dir.mkdir(parents=True, exist_ok=True)
            passive_data = json.loads(passive_json.read_text(encoding="utf-8"))
            first_t = float(passive_data["reads"][0]["read_started_s"])
            last_t = float(passive_data["reads"][-1]["read_completed_s"])

            # Gate 2 baseline check on real Dec 5 passive.json + innomaker_833/frames.jsonl
            g2_base_in = baseline_dir / "dec05_passive_baseline_input.json"
            g2_base_in.write_text(
                json.dumps(
                    {
                        "schema_version": FORCE_GAUGE_INPUT_SCHEMA,
                        "proof_class": "physical_read_only_baseline_replay",
                        "required_directions": ["fold_positive", "extend_negative"],
                        "trials": [
                            {
                                "trial_id": "dec05_passive_park_no_force",
                                "loading_direction": "baseline_zero_force",
                                "target_joint": "elbow_flex",
                                "force_gauge_calibrated": False,
                                "lever_arm_m": 0.12,
                                "encoder_log_path": str(passive_json),
                                "side_camera_frames_path": str(side_frames),
                                "hands_clear_host_s": first_t,
                                "force_samples": [
                                    {"host_monotonic_s": first_t, "force_n": 0.0, "phase": "hands_clear_rest"},
                                    {"host_monotonic_s": last_t, "force_n": 0.0, "phase": "hands_clear_rest"},
                                ],
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            g2_base_receipt = analyze_torque_off_force_gauge(
                g2_base_in, baseline_dir / "gate2-dec05-baseline"
            )

            saved_baseline = {
                "available": True,
                "gate_2_dec05_passive_baseline": {
                    "status": g2_base_receipt["status"],
                    "gate_passed": g2_base_receipt["gate_passed"],
                    "blockers": g2_base_receipt["blockers"],
                    "encoder_samples": g2_base_receipt["trials"][0]["encoder_samples"],
                    "side_camera_frames": g2_base_receipt["trials"][0]["side_camera_frames"],
                    "camera_brackets_encoders": g2_base_receipt["trials"][0]["checks"][
                        "side_camera_brackets_encoders"
                    ],
                    "all_samples_torque_off": g2_base_receipt["trials"][0]["checks"][
                        "all_samples_torque_off"
                    ],
                    "outcome": g2_base_receipt["trials"][0]["outcome"],
                    "receipt": "saved-dec05-baseline-checks/gate2-dec05-baseline/force_gauge_receipt.json",
                },
            }

            if side_overlay.is_file():
                # Gate 1 baseline check on real Dec 5 side-833 image (reproduces unresolved Lead A pinch depth)
                g1_base_in = baseline_dir / "dec05_side833_baseline_input.json"
                g1_base_in.write_text(
                    json.dumps(
                        {
                            "schema_version": SIDE_VIEW_INPUT_SCHEMA,
                            "proof_class": "physical_read_only_baseline_replay",
                            "elbow_raw": ELBOW_PARK_RAW,
                            "image_path": str(side_overlay),
                            "park_readback_path": str(passive_json),
                            "along_fold_axis_confirmed": False,
                            "scale_target_in_gap_plane": False,
                            "scale_reference": {
                                "p0_px": [100.0, 100.0],
                                "p1_px": [260.0, 100.0],
                                "known_length_mm": 36.9,
                                "pick_uncertainty_px": 5.0,
                            },
                            "upper_arm_inner_edge_px": [[420.0, 260.0], [430.0, 360.0]],
                            "holder_lower_edge_px": [[530.0, 260.0], [540.0, 360.0]],
                            "cables": [
                                {
                                    "name": "lead_A_wrist_camera_usb",
                                    "routing_observed_through_gap": False,
                                    "inside_closing_plane": None,
                                    "points_px": [[470.0, 270.0], [485.0, 315.0]],
                                    "hidden_spans": [
                                        "Enters mouth of open gap at raw 2887; depth across fold axis unresolved in side-833 view"
                                    ],
                                }
                            ],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                g1_base_receipt = analyze_scaled_side_view(
                    g1_base_in, baseline_dir / "gate1-dec05-baseline"
                )
                saved_baseline["gate_1_dec05_side833_baseline"] = {
                    "status": g1_base_receipt["status"],
                    "gate_passed": g1_base_receipt["gate_passed"],
                    "blockers": g1_base_receipt["blockers"],
                    "park_readback_verified": g1_base_receipt["checks"][
                        "park_readback_verified_torque_off"
                    ],
                    "receipt": "saved-dec05-baseline-checks/gate1-dec05-baseline/scaled_side_view_receipt.json",
                }

    dry_run_passed = (
        g1_receipt["gate_passed"] is True
        and g2_receipt["gate_passed"] is True
        and g3_open_receipt["gate_passed"] is False
        and "motor_phase_connected_under_load" in g3_open_receipt["blockers"]
        and g3_loaded_receipt["gate_passed"] is True
        and synthesis_synthetic["ready_for_independent_physical_review"] is False
        and synthesis_synthetic["checks"]["stimulus_peak_below_passive_bound_with_margin"] is True
        and "all_three_gates_have_physical_proof_class" in synthesis_synthetic["blockers"]
    )
    summary: dict[str, Any] = {
        "schema_version": "sim2claw.id2_review_offline_dry_run.v1",
        "status": "pass" if dry_run_passed else "fail",
        "proof_class": "offline_dry_run_verification",
        "blocking_review_id": BLOCKING_REVIEW_ID,
        "hardware_accessed": False,
        "physical_authority": False,
        "approved": False,
        "output_dir": str(out),
        "synthetic_dry_runs": {
            "gate_1_side_view_pass": g1_receipt["gate_passed"],
            "gate_1_measured_gap_mm": g1_receipt["holder_gap"]["measured_mm"],
            "gate_2_force_gauge_pass": g2_receipt["gate_passed"],
            "gate_2_breakaway_lower_bound_nm": g2_receipt["summary"][
                "conservative_breakaway_lower_bound_nm"
            ],
            "gate_3_open_phase_refused_fail_closed": not g3_open_receipt["gate_passed"],
            "gate_3_loaded_pass": g3_loaded_receipt["gate_passed"],
            "gate_3_cap_reset_observed": g3_loaded_receipt["summary"][
                "cap_reset_on_supply_interruption"
            ],
            "cross_gate_margin_ok": synthesis_synthetic["checks"][
                "stimulus_peak_below_passive_bound_with_margin"
            ],
            "cross_gate_refuses_non_physical_reopen": (
                not synthesis_synthetic["ready_for_independent_physical_review"]
            ),
        },
        "saved_baseline_checks": saved_baseline,
        "completed_at": _utc_now(),
    }
    (out / "dry_run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
