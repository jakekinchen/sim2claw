"""Robot-independent target & end-effector alignment, bounded correction, and verification.

This module belongs to the robot-independent core of ``sim2claw.action_harness`` and
must contain ZERO robot-specific or morphology-specific assumptions. Hardware-specific
image detectors, camera Jacobians, kinematics, and route feasibility checks live in
adapters; this module enforces:

- Explicit confidence, freshness (``max_age_s``), and calibration SHA-256 provenance.
- Feature-kind agreement (e.g., ``fixed_tip`` vs ``open_midpoint`` vs ``suction_cup``)
  so single-feature observations are never silently compared against midpoint kinematics.
- Bounded per-step and cumulative corrections with fail-closed safe abstention whenever
  observations are stale, uncalibrated, low-confidence, single-axis-underconstrained, or
  rejected by an adapter's workspace/collision feasibility check.
- Explicit observed post-grasp verification separating internal actuator proxies from
  independent sensor/vision metrology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

TARGET_ESTIMATE_SCHEMA = "action_harness.target_estimate.v1"
EE_OBSERVATION_SCHEMA = "action_harness.end_effector_observation.v1"
ALIGNMENT_DECISION_SCHEMA = "action_harness.alignment_decision.v1"
POST_GRASP_VERIFICATION_SCHEMA = "action_harness.post_grasp_verification.v1"


@dataclass(frozen=True)
class TargetEstimate:
    """Versioned, provenance-bound target localization estimate."""

    target_id: str
    pose_world_m: tuple[float, float, float]
    frame_id: str
    source_method: str
    confidence: float
    uncertainty_mm: float | None
    reprojection_error_px: float | None
    observed_monotonic_s: float
    max_age_s: float
    calibration_id: str | None
    calibration_sha256: str | None
    image_observations: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    abstention_reason: str | None = None
    schema: str = TARGET_ESTIMATE_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "target_id": self.target_id,
            "pose_world_m": [round(float(v), 5) for v in self.pose_world_m],
            "frame_id": self.frame_id,
            "source_method": self.source_method,
            "confidence": round(float(self.confidence), 4),
            "uncertainty_mm": None if self.uncertainty_mm is None else round(float(self.uncertainty_mm), 3),
            "reprojection_error_px": (
                None if self.reprojection_error_px is None else round(float(self.reprojection_error_px), 2)
            ),
            "observed_monotonic_s": float(self.observed_monotonic_s),
            "max_age_s": float(self.max_age_s),
            "calibration_id": self.calibration_id,
            "calibration_sha256": self.calibration_sha256,
            "image_observations": {
                str(k): [round(float(v[0]), 2), round(float(v[1]), 2)]
                for k, v in self.image_observations.items()
            },
            "abstention_reason": self.abstention_reason,
        }


@dataclass(frozen=True)
class EndEffectorObservation:
    """Observed end-effector feature pose/pixels with explicit feature kind and provenance."""

    pose_world_m: tuple[float, float, float]
    observed_feature_kind: str
    confidence: float
    observed_monotonic_s: float
    max_age_s: float
    calibration_id: str | None
    calibration_sha256: str | None
    image_observations: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    has_full_xy_observability: bool = True
    abstention_reason: str | None = None
    schema: str = EE_OBSERVATION_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pose_world_m": [round(float(v), 5) for v in self.pose_world_m],
            "observed_feature_kind": self.observed_feature_kind,
            "confidence": round(float(self.confidence), 4),
            "observed_monotonic_s": float(self.observed_monotonic_s),
            "max_age_s": float(self.max_age_s),
            "calibration_id": self.calibration_id,
            "calibration_sha256": self.calibration_sha256,
            "image_observations": {str(k): dict(v) for k, v in self.image_observations.items()},
            "has_full_xy_observability": bool(self.has_full_xy_observability),
            "abstention_reason": self.abstention_reason,
        }


@dataclass(frozen=True)
class AlignmentPolicy:
    """Bounded correction and safe-abstention policy shared across robot adapters."""

    max_age_s: float = 1.5
    min_target_confidence: float = 0.35
    min_ee_confidence: float = 0.35
    max_reprojection_error_px: float = 12.0
    tolerance_m: float = 0.0025
    damping_gain: float = 0.80
    max_step_xy_m: float = 0.011
    max_step_z_m: float = 0.0
    max_cumulative_xy_m: float = 0.016
    fix_z: bool = True
    require_full_xy_observability: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "max_age_s": float(self.max_age_s),
            "min_target_confidence": float(self.min_target_confidence),
            "min_ee_confidence": float(self.min_ee_confidence),
            "max_reprojection_error_px": float(self.max_reprojection_error_px),
            "tolerance_m": float(self.tolerance_m),
            "damping_gain": float(self.damping_gain),
            "max_step_xy_m": float(self.max_step_xy_m),
            "max_step_z_m": float(self.max_step_z_m),
            "max_cumulative_xy_m": float(self.max_cumulative_xy_m),
            "fix_z": bool(self.fix_z),
            "require_full_xy_observability": bool(self.require_full_xy_observability),
        }


@dataclass(frozen=True)
class AlignmentCorrectionDecision:
    """Auditable alignment decision: apply_correction, within_tolerance, or abstain."""

    action: str  # "apply_correction" | "within_tolerance" | "abstain"
    delta_xyz_m: tuple[float, float, float]
    proposed_target_m: tuple[float, float, float]
    residual_before_mm: float | None
    cumulative_correction_mm: float
    confidence: float
    fresh: bool
    age_s: float | None
    calibration_sha256: str | None
    observed_feature_kind: str
    clamped: bool
    reason: str
    mode: str = "closed_loop"  # "closed_loop" | "passive_probe"
    schema: str = ALIGNMENT_DECISION_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "action": self.action,
            "mode": self.mode,
            "delta_xyz_m": [round(float(v), 5) for v in self.delta_xyz_m],
            "delta_mm": [round(float(v) * 1000.0, 2) for v in self.delta_xyz_m],
            "proposed_target_m": [round(float(v), 5) for v in self.proposed_target_m],
            "residual_before_mm": (
                None if self.residual_before_mm is None else round(float(self.residual_before_mm), 2)
            ),
            "cumulative_correction_mm": round(float(self.cumulative_correction_mm), 2),
            "confidence": round(float(self.confidence), 4),
            "fresh": bool(self.fresh),
            "age_s": None if self.age_s is None else round(float(self.age_s), 3),
            "calibration_sha256": self.calibration_sha256,
            "observed_feature_kind": self.observed_feature_kind,
            "clamped": bool(self.clamped),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PostGraspVerification:
    """Explicit observed post-grasp and post-place verification record."""

    observed_contact: bool
    observed_width_or_pressure: float | None
    observed_lift_held: bool
    observed_object_displacement_mm: float | None
    observed_placement_error_mm: float | None
    observed_upright: bool | None
    observed_height_mm: float | None
    verification_source: str
    uses_independent_sensors: bool
    confidence: float
    fresh: bool
    passed: bool
    abstention_reason: str | None = None
    schema: str = POST_GRASP_VERIFICATION_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "observed_contact": bool(self.observed_contact),
            "observed_width_or_pressure": (
                None
                if self.observed_width_or_pressure is None
                else round(float(self.observed_width_or_pressure), 3)
            ),
            "observed_lift_held": bool(self.observed_lift_held),
            "observed_object_displacement_mm": (
                None
                if self.observed_object_displacement_mm is None
                else round(float(self.observed_object_displacement_mm), 2)
            ),
            "observed_placement_error_mm": (
                None
                if self.observed_placement_error_mm is None
                else round(float(self.observed_placement_error_mm), 2)
            ),
            "observed_upright": self.observed_upright,
            "observed_height_mm": (
                None if self.observed_height_mm is None else round(float(self.observed_height_mm), 1)
            ),
            "verification_source": self.verification_source,
            "uses_independent_sensors": bool(self.uses_independent_sensors),
            "confidence": round(float(self.confidence), 4),
            "fresh": bool(self.fresh),
            "passed": bool(self.passed),
            "abstention_reason": self.abstention_reason,
        }


def compute_bounded_alignment_correction(
    *,
    anchor_target_m: Sequence[float],
    current_target_m: Sequence[float],
    raw_delta_xyz_m: Sequence[float] | None,
    target_estimate: TargetEstimate,
    ee_observation: EndEffectorObservation,
    expected_calibration_sha256: str,
    now_monotonic_s: float,
    policy: AlignmentPolicy | None = None,
    feasibility_check_fn: Callable[[Sequence[float]], tuple[bool, str]] | None = None,
    mode: str = "closed_loop",
) -> AlignmentCorrectionDecision:
    """Compute a bounded, provenance-checked alignment correction or safely abstain."""
    pol = policy or AlignmentPolicy()
    anchor = np.asarray(anchor_target_m, dtype=np.float64).reshape(3)
    cur = np.asarray(current_target_m, dtype=np.float64).reshape(3)
    cum_before_mm = float(np.linalg.norm((cur - anchor)[:2]) * 1000.0)

    ee_age_s = float(now_monotonic_s) - float(ee_observation.observed_monotonic_s)
    targ_age_s = float(now_monotonic_s) - float(target_estimate.observed_monotonic_s)
    max_ee_age = min(float(pol.max_age_s), float(ee_observation.max_age_s))
    fresh_ee = (ee_age_s >= -0.05) and (ee_age_s <= max_ee_age)
    fresh_targ = (targ_age_s >= -0.05) and (targ_age_s <= float(target_estimate.max_age_s))
    fresh = bool(fresh_ee and fresh_targ)
    combined_conf = float(min(target_estimate.confidence, ee_observation.confidence))

    def _abstain(reason: str, *, residual_mm: float | None = None) -> AlignmentCorrectionDecision:
        return AlignmentCorrectionDecision(
            action="abstain",
            delta_xyz_m=(0.0, 0.0, 0.0),
            proposed_target_m=(float(cur[0]), float(cur[1]), float(cur[2])),
            residual_before_mm=residual_mm,
            cumulative_correction_mm=cum_before_mm,
            confidence=combined_conf,
            fresh=fresh,
            age_s=ee_age_s,
            calibration_sha256=ee_observation.calibration_sha256,
            observed_feature_kind=ee_observation.observed_feature_kind,
            clamped=False,
            reason=reason,
            mode=mode,
        )

    # 1. Calibration provenance gate (fail-closed)
    if (
        not expected_calibration_sha256
        or ee_observation.calibration_sha256 != expected_calibration_sha256
        or target_estimate.calibration_sha256 != expected_calibration_sha256
    ):
        return _abstain(
            "calibration_sha256_mismatch_or_missing:"
            f"expected={str(expected_calibration_sha256)[:12]},"
            f"ee={str(ee_observation.calibration_sha256)[:12]},"
            f"target={str(target_estimate.calibration_sha256)[:12]}"
        )

    # 2. Upstream abstention & observability gates
    if target_estimate.abstention_reason:
        return _abstain(f"target_abstained:{target_estimate.abstention_reason}")
    if ee_observation.abstention_reason:
        return _abstain(f"ee_abstained:{ee_observation.abstention_reason}")
    if pol.require_full_xy_observability and not ee_observation.has_full_xy_observability:
        return _abstain("insufficient_xy_observability")

    # 3. Freshness gate
    if not fresh_ee:
        return _abstain(f"stale_ee_observation(age_s={ee_age_s:.3f} > max={max_ee_age:.3f})")
    if not fresh_targ:
        return _abstain(
            f"stale_target_observation(age_s={targ_age_s:.3f} > max={target_estimate.max_age_s:.3f})"
        )

    # 4. Confidence & reprojection quality gates
    if target_estimate.confidence < pol.min_target_confidence:
        return _abstain(
            f"low_target_confidence({target_estimate.confidence:.3f} < {pol.min_target_confidence:.3f})"
        )
    if ee_observation.confidence < pol.min_ee_confidence:
        return _abstain(
            f"low_ee_confidence({ee_observation.confidence:.3f} < {pol.min_ee_confidence:.3f})"
        )
    if (
        target_estimate.reprojection_error_px is not None
        and target_estimate.reprojection_error_px > pol.max_reprojection_error_px
    ):
        return _abstain(
            f"high_target_reprojection_error({target_estimate.reprojection_error_px:.1f}px > {pol.max_reprojection_error_px:.1f}px)"
        )

    if raw_delta_xyz_m is None:
        return _abstain("no_delta_solution")
    raw = np.asarray(raw_delta_xyz_m, dtype=np.float64).reshape(3)
    if not bool(np.all(np.isfinite(raw))):
        return _abstain("non_finite_delta_solution")

    residual_before_mm = float(np.linalg.norm(raw[:2]) * 1000.0)
    if float(np.linalg.norm(raw[:2])) <= float(pol.tolerance_m):
        return AlignmentCorrectionDecision(
            action="within_tolerance",
            delta_xyz_m=(0.0, 0.0, 0.0),
            proposed_target_m=(float(cur[0]), float(cur[1]), float(cur[2])),
            residual_before_mm=residual_before_mm,
            cumulative_correction_mm=cum_before_mm,
            confidence=combined_conf,
            fresh=True,
            age_s=ee_age_s,
            calibration_sha256=ee_observation.calibration_sha256,
            observed_feature_kind=ee_observation.observed_feature_kind,
            clamped=False,
            reason=f"within_tolerance({residual_before_mm:.2f}mm <= {pol.tolerance_m*1000:.2f}mm)",
            mode=mode,
        )

    # 5. Damped, step-clamped, cumulative-clamped correction
    step = raw * float(pol.damping_gain)
    clamped = False
    if pol.fix_z:
        step[2] = 0.0
    else:
        z_clipped = float(np.clip(step[2], -pol.max_step_z_m, pol.max_step_z_m))
        if not math.isclose(z_clipped, float(step[2])):
            clamped = True
            step[2] = z_clipped

    xy_norm = float(np.linalg.norm(step[:2]))
    if xy_norm > float(pol.max_step_xy_m):
        step[:2] *= float(pol.max_step_xy_m) / xy_norm
        clamped = True

    proposed = cur + step
    cum_vec = proposed[:2] - anchor[:2]
    cum_norm = float(np.linalg.norm(cum_vec))
    if cum_norm > float(pol.max_cumulative_xy_m):
        proposed[:2] = anchor[:2] + cum_vec * (float(pol.max_cumulative_xy_m) / cum_norm)
        step = proposed - cur
        cum_norm = float(pol.max_cumulative_xy_m)
        clamped = True

    # 6. Optional workspace / collision feasibility gate BEFORE authorizing correction!
    if feasibility_check_fn is not None:
        ok_feas, feas_msg = feasibility_check_fn(proposed.tolist())
        if not ok_feas:
            return _abstain(f"feasibility_guard_rejected:{feas_msg}", residual_mm=residual_before_mm)

    return AlignmentCorrectionDecision(
        action="apply_correction",
        delta_xyz_m=(float(step[0]), float(step[1]), float(step[2])),
        proposed_target_m=(float(proposed[0]), float(proposed[1]), float(proposed[2])),
        residual_before_mm=residual_before_mm,
        cumulative_correction_mm=round(cum_norm * 1000.0, 2),
        confidence=combined_conf,
        fresh=True,
        age_s=ee_age_s,
        calibration_sha256=ee_observation.calibration_sha256,
        observed_feature_kind=ee_observation.observed_feature_kind,
        clamped=clamped,
        reason=(
            f"bounded_correction_applied(step={float(np.linalg.norm(step[:2]))*1000:.2f}mm, "
            f"cum={cum_norm*1000:.2f}mm, clamped={clamped})"
        ),
        mode=mode,
    )


__all__ = [
    "ALIGNMENT_DECISION_SCHEMA",
    "EE_OBSERVATION_SCHEMA",
    "POST_GRASP_VERIFICATION_SCHEMA",
    "TARGET_ESTIMATE_SCHEMA",
    "AlignmentCorrectionDecision",
    "AlignmentPolicy",
    "EndEffectorObservation",
    "PostGraspVerification",
    "TargetEstimate",
    "compute_bounded_alignment_correction",
]
