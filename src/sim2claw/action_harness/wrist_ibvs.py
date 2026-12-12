"""Robot-independent wrist-camera pixel-space IBVS and pre-contact corridor gate.

Operates strictly in wrist-camera pixel space between the visible gripper tip(s)
and visible target centroid, making fine alignment first-order invariant to
compliant/non-rigid wrist-camera mount drift and immune to overhead arm occlusion.
All 3D motion proposals remain gated by ``AlignmentPolicy``, stationary UVC dwell,
and adapter-supplied feasibility/collision checks (never bypassing gateways).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .alignment import (
    AlignmentCorrectionDecision,
    AlignmentPolicy,
    EndEffectorObservation,
    TargetEstimate,
    compute_bounded_alignment_correction,
)

WRIST_FEATURE_OBSERVATION_SCHEMA = "action_harness.wrist_feature_observation.v1"
WRIST_CORRIDOR_GATE_SCHEMA = "action_harness.wrist_corridor_gate.v1"
WRIST_GRASP_RETENTION_SCHEMA = "action_harness.wrist_grasp_retention.v1"
WRIST_PRE_CLOSE_POCKET_OBSERVATION_SCHEMA = "action_harness.wrist_pre_close_pocket_observation.v1"
WRIST_PRE_CLOSE_POCKET_GATE_SCHEMA = "action_harness.wrist_pre_close_pocket_gate.v1"


@dataclass(frozen=True)
class WristGraspRetentionResult:
    """Read-only post-lift wrist-camera check verifying an object is held between the jaws."""

    camera_id: str
    object_retained: bool
    object_area_px: int
    min_area_px: int
    jaw_visible: bool
    jaw_area_px: int
    confidence: float
    observed_monotonic_s: float
    abstention_reason: str | None = None
    schema: str = WRIST_GRASP_RETENTION_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "camera_id": self.camera_id,
            "object_retained": bool(self.object_retained),
            "object_area_px": int(self.object_area_px),
            "min_area_px": int(self.min_area_px),
            "jaw_visible": bool(self.jaw_visible),
            "jaw_area_px": int(self.jaw_area_px),
            "confidence": round(float(self.confidence), 4),
            "observed_monotonic_s": float(self.observed_monotonic_s),
            "abstention_reason": self.abstention_reason,
        }


@dataclass
class StationaryDwellGate:
    """Rejects motion-blurred or UVC-lagged wrist frames until the robot settles."""

    min_dwell_s: float = 0.25
    camera_latency_offset_s: float = 0.105
    max_joint_delta_deg: float = 0.25
    _settle_start_s: float | None = field(default=None, init=False, repr=False)
    _last_joints: np.ndarray | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        self._settle_start_s = None
        self._last_joints = None

    def update(self, joints_deg: Sequence[float], now_monotonic_s: float) -> tuple[bool, float]:
        """Update dwell timer; return ``(settled, dwell_elapsed_s)``."""
        q = np.asarray(joints_deg, dtype=np.float64)
        if self._last_joints is None or q.shape != self._last_joints.shape:
            self._last_joints = q.copy()
            self._settle_start_s = float(now_monotonic_s)
            return False, 0.0
        if float(np.max(np.abs(q - self._last_joints))) > self.max_joint_delta_deg:
            self._last_joints = q.copy()
            self._settle_start_s = float(now_monotonic_s)
            return False, 0.0
        assert self._settle_start_s is not None
        elapsed = max(0.0, float(now_monotonic_s) - self._settle_start_s)
        required = float(self.min_dwell_s) + float(self.camera_latency_offset_s)
        return elapsed >= required, elapsed

    def frame_is_stationary_fresh(
        self,
        frame_monotonic_s: float,
        settle_start_monotonic_s: float | None = None,
    ) -> bool:
        """True iff frame capture timestamp occurred after settle_start + camera latency."""
        start = self._settle_start_s if settle_start_monotonic_s is None else float(settle_start_monotonic_s)
        if start is None:
            return False
        return float(frame_monotonic_s) >= start + float(self.min_dwell_s) + float(self.camera_latency_offset_s)


@dataclass(frozen=True)
class WristIBVSPolicy:
    """Bounded policy governing wrist-camera visual servoing and pre-head corridor checks."""

    min_dwell_s: float = 0.25
    camera_latency_offset_s: float = 0.105
    min_jaw_area_px: int = 1200
    min_target_area_px: int = 250
    min_confidence: float = 0.40
    hover_tolerance_px: float = 14.0
    corridor_tolerance_u_px: float = 14.0
    corridor_tolerance_v_px: float = 14.0
    corridor_margin_px: float = 10.0
    max_step_xy_m: float = 0.011
    max_cumulative_xy_m: float = 0.016
    damping_gain: float = 0.75
    max_age_s: float = 1.5

    def to_alignment_policy(self, *, tolerance_m: float = 0.0035) -> AlignmentPolicy:
        return AlignmentPolicy(
            min_target_confidence=self.min_confidence,
            min_ee_confidence=self.min_confidence,
            max_age_s=self.max_age_s,
            max_reprojection_error_px=15.0,
            tolerance_m=float(tolerance_m),
            damping_gain=self.damping_gain,
            max_step_xy_m=self.max_step_xy_m,
            max_step_z_m=0.0,
            max_cumulative_xy_m=self.max_cumulative_xy_m,
            require_full_xy_observability=True,
            fix_z=True,
        )


@dataclass(frozen=True)
class WristFeatureObservation:
    """Visible gripper-tip and target centroids detected in one close-up wrist frame."""

    camera_id: str
    jaw_ref_uv: tuple[float, float] | None
    target_uv: tuple[float, float] | None
    jaw_area_px: int
    target_area_px: int
    confidence: float
    observed_monotonic_s: float
    dwell_elapsed_s: float = 0.0
    jaw_fixed_uv: tuple[float, float] | None = None
    jaw_moving_uv: tuple[float, float] | None = None
    abstention_reason: str | None = None
    schema: str = WRIST_FEATURE_OBSERVATION_SCHEMA

    @property
    def rel_uv(self) -> tuple[float, float] | None:
        if self.jaw_ref_uv is None or self.target_uv is None:
            return None
        return (
            float(self.target_uv[0] - self.jaw_ref_uv[0]),
            float(self.target_uv[1] - self.jaw_ref_uv[1]),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "camera_id": self.camera_id,
            "jaw_ref_uv": None if self.jaw_ref_uv is None else [round(v, 1) for v in self.jaw_ref_uv],
            "jaw_fixed_uv": None if self.jaw_fixed_uv is None else [round(v, 1) for v in self.jaw_fixed_uv],
            "jaw_moving_uv": None if self.jaw_moving_uv is None else [round(v, 1) for v in self.jaw_moving_uv],
            "target_uv": None if self.target_uv is None else [round(v, 1) for v in self.target_uv],
            "rel_uv": None if self.rel_uv is None else [round(v, 1) for v in self.rel_uv],
            "jaw_area_px": int(self.jaw_area_px),
            "target_area_px": int(self.target_area_px),
            "confidence": round(float(self.confidence), 4),
            "observed_monotonic_s": float(self.observed_monotonic_s),
            "dwell_elapsed_s": round(float(self.dwell_elapsed_s), 3),
            "abstention_reason": self.abstention_reason,
        }


@dataclass(frozen=True)
class WristCorridorGateResult:
    """Pre-contact verification result before descending onto the object."""

    ok: bool
    status: str  # "clear_in_corridor" | "misaligned_needs_trim" | "abstain"
    pixel_error_uv: tuple[float, float] | None
    pixel_error_norm: float | None
    corridor_margin_px: float | None
    abstention_reason: str | None = None
    schema: str = WRIST_CORRIDOR_GATE_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "ok": bool(self.ok),
            "status": self.status,
            "pixel_error_uv": (
                None if self.pixel_error_uv is None else [round(v, 1) for v in self.pixel_error_uv]
            ),
            "pixel_error_norm": (
                None if self.pixel_error_norm is None else round(float(self.pixel_error_norm), 2)
            ),
            "corridor_margin_px": (
                None if self.corridor_margin_px is None else round(float(self.corridor_margin_px), 2)
            ),
            "abstention_reason": self.abstention_reason,
        }


def evaluate_wrist_corridor_gate(
    obs: WristFeatureObservation,
    expected_rel_uv: tuple[float, float],
    policy: WristIBVSPolicy = WristIBVSPolicy(),
    *,
    require_dwell: bool = True,
) -> WristCorridorGateResult:
    """Verify target alignment inside the open-jaw capture corridor before descending."""
    if obs.abstention_reason is not None:
        return WristCorridorGateResult(
            ok=False,
            status="abstain",
            pixel_error_uv=None,
            pixel_error_norm=None,
            corridor_margin_px=None,
            abstention_reason=obs.abstention_reason,
        )
    if require_dwell and obs.dwell_elapsed_s < (policy.min_dwell_s + policy.camera_latency_offset_s):
        return WristCorridorGateResult(
            ok=False,
            status="abstain",
            pixel_error_uv=None,
            pixel_error_norm=None,
            corridor_margin_px=None,
            abstention_reason=(
                f"insufficient_stationary_dwell({obs.dwell_elapsed_s:.3f}s < "
                f"{policy.min_dwell_s + policy.camera_latency_offset_s:.3f}s)"
            ),
        )
    if obs.jaw_ref_uv is None or obs.jaw_area_px < policy.min_jaw_area_px:
        return WristCorridorGateResult(
            ok=False,
            status="abstain",
            pixel_error_uv=None,
            pixel_error_norm=None,
            corridor_margin_px=None,
            abstention_reason=f"wrist_jaw_not_visible(area={obs.jaw_area_px} < {policy.min_jaw_area_px})",
        )
    if obs.target_uv is None or obs.target_area_px < policy.min_target_area_px:
        return WristCorridorGateResult(
            ok=False,
            status="abstain",
            pixel_error_uv=None,
            pixel_error_norm=None,
            corridor_margin_px=None,
            abstention_reason=f"wrist_target_not_visible(area={obs.target_area_px} < {policy.min_target_area_px})",
        )
    if obs.confidence < policy.min_confidence:
        return WristCorridorGateResult(
            ok=False,
            status="abstain",
            pixel_error_uv=None,
            pixel_error_norm=None,
            corridor_margin_px=None,
            abstention_reason=f"low_wrist_confidence({obs.confidence:.3f} < {policy.min_confidence:.3f})",
        )

    rel = obs.rel_uv
    assert rel is not None
    err_u = float(rel[0] - expected_rel_uv[0])
    err_v = float(rel[1] - expected_rel_uv[1])
    err_norm = float(np.hypot(err_u, err_v))

    # Optional explicit dual-jaw corridor check when both fixed & moving tips are visible
    corridor_margin: float | None = None
    if obs.jaw_fixed_uv is not None and obs.jaw_moving_uv is not None:
        p_fix = np.asarray(obs.jaw_fixed_uv, dtype=np.float64)
        p_mov = np.asarray(obs.jaw_moving_uv, dtype=np.float64)
        p_tgt = np.asarray(obs.target_uv, dtype=np.float64)
        span = p_mov - p_fix
        span_len = float(np.linalg.norm(span))
        if span_len > 10.0:
            axis = span / span_len
            proj = float(np.dot(p_tgt - p_fix, axis))
            corridor_margin = float(min(proj, span_len - proj))
            if corridor_margin < policy.corridor_margin_px:
                return WristCorridorGateResult(
                    ok=False,
                    status="misaligned_needs_trim",
                    pixel_error_uv=(err_u, err_v),
                    pixel_error_norm=err_norm,
                    corridor_margin_px=corridor_margin,
                    abstention_reason=None,
                )

    in_tol = (
        abs(err_u) <= policy.corridor_tolerance_u_px
        and abs(err_v) <= policy.corridor_tolerance_v_px
    )
    return WristCorridorGateResult(
        ok=in_tol,
        status="clear_in_corridor" if in_tol else "misaligned_needs_trim",
        pixel_error_uv=(err_u, err_v),
        pixel_error_norm=err_norm,
        corridor_margin_px=corridor_margin,
        abstention_reason=None,
    )


def compute_wrist_ibvs_decision(
    *,
    anchor_target_m: Sequence[float],
    current_target_m: Sequence[float],
    obs: WristFeatureObservation,
    expected_rel_uv: tuple[float, float],
    jacobian_xy_m_per_px: Sequence[Sequence[float]],
    expected_calibration_sha256: str,
    now_monotonic_s: float,
    policy: WristIBVSPolicy = WristIBVSPolicy(),
    feasibility_check_fn: Callable[[np.ndarray], tuple[bool, str | None]] | None = None,
    mode: str = "closed_loop_wrist_ibvs",
    require_dwell: bool = True,
) -> tuple[WristCorridorGateResult, AlignmentCorrectionDecision]:
    """Compute a bounded, feasibility-checked XY trim from wrist-frame pixel residuals.

    ``jacobian_xy_m_per_px`` is a 2x2 matrix mapping ``[err_u_px, err_v_px]``
    (where ``err = (target_uv - jaw_ref_uv) - expected_rel_uv``) to desired
    world ``[dx_m, dy_m]`` target adjustment.
    """
    gate = evaluate_wrist_corridor_gate(
        obs, expected_rel_uv, policy=policy, require_dwell=require_dwell
    )
    anchor = np.asarray(anchor_target_m, dtype=np.float64)
    current = np.asarray(current_target_m, dtype=np.float64)

    tgt_est = TargetEstimate(
        target_id="wrist_ibvs_target",
        pose_world_m=(float(current[0]), float(current[1]), float(current[2])),
        frame_id="world",
        source_method="wrist_camera_relative_feature",
        confidence=obs.confidence if gate.abstention_reason is None else 0.0,
        uncertainty_mm=2.5,
        reprojection_error_px=0.0,
        observed_monotonic_s=obs.observed_monotonic_s,
        max_age_s=policy.max_age_s,
        calibration_id=obs.camera_id,
        calibration_sha256=expected_calibration_sha256,
        image_observations=(
            {obs.camera_id: obs.target_uv} if obs.target_uv is not None else {}
        ),
        abstention_reason=gate.abstention_reason,
    )
    ee_obs = EndEffectorObservation(
        pose_world_m=(float(current[0]), float(current[1]), float(current[2])),
        observed_feature_kind="wrist_visible_jaw_tip",
        confidence=obs.confidence if gate.abstention_reason is None else 0.0,
        observed_monotonic_s=obs.observed_monotonic_s,
        max_age_s=policy.max_age_s,
        calibration_id=obs.camera_id,
        calibration_sha256=expected_calibration_sha256,
        image_observations=(
            {obs.camera_id: obs.jaw_ref_uv} if obs.jaw_ref_uv is not None else {}
        ),
        has_full_xy_observability=gate.abstention_reason is None,
        abstention_reason=gate.abstention_reason,
    )

    raw_delta: np.ndarray | None = None
    if gate.abstention_reason is None and gate.pixel_error_uv is not None:
        J = np.asarray(jacobian_xy_m_per_px, dtype=np.float64)
        if J.shape != (2, 2) or not np.all(np.isfinite(J)):
            raise ValueError(f"jacobian_xy_m_per_px must be a finite 2x2 matrix, got shape {J.shape}")
        err_px = np.asarray(gate.pixel_error_uv, dtype=np.float64)
        dxy = J @ err_px
        raw_delta = np.array([float(dxy[0]), float(dxy[1]), 0.0], dtype=np.float64)

    # Convert hover pixel tolerance to approximate meters using Jacobian operator norm
    J_mat = np.asarray(jacobian_xy_m_per_px, dtype=np.float64)
    scale_m_per_px = float(np.linalg.norm(J_mat, ord=2)) if J_mat.shape == (2, 2) and np.all(np.isfinite(J_mat)) else 0.00024
    tol_m = max(0.0020, min(0.0060, policy.hover_tolerance_px * scale_m_per_px))
    align_pol = policy.to_alignment_policy(tolerance_m=tol_m)
    decision = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=current,
        raw_delta_xyz_m=raw_delta,
        target_estimate=tgt_est,
        ee_observation=ee_obs,
        expected_calibration_sha256=expected_calibration_sha256,
        now_monotonic_s=now_monotonic_s,
        policy=align_pol,
        feasibility_check_fn=feasibility_check_fn,
        mode=mode,
    )
    return gate, decision


@dataclass(frozen=True)
class WristPreClosePocketPolicy:
    """Bounded policy governing pre-close pocket verification right before gripper closing."""

    min_pinch_fill_fraction: float = 0.40
    min_object_area_px: int = 12000
    tolerance_u_px: float = 40.0
    tolerance_v_px: float = 40.0
    max_retracks: int = 1
    max_step_xy_m: float = 0.011
    max_cumulative_xy_m: float = 0.022
    damping_gain: float = 0.80
    max_age_s: float = 1.5
    min_confidence: float = 0.40

    def to_alignment_policy(self, *, tolerance_m: float = 0.0020) -> AlignmentPolicy:
        return AlignmentPolicy(
            min_target_confidence=self.min_confidence,
            min_ee_confidence=self.min_confidence,
            max_age_s=self.max_age_s,
            max_reprojection_error_px=15.0,
            tolerance_m=float(tolerance_m),
            damping_gain=self.damping_gain,
            max_step_xy_m=self.max_step_xy_m,
            max_step_z_m=0.0,
            max_cumulative_xy_m=self.max_cumulative_xy_m,
            require_full_xy_observability=True,
            fix_z=True,
        )


@dataclass(frozen=True)
class WristPreClosePocketObservation:
    """Close-up wrist-camera observation at grasp depth immediately before gripper close."""

    camera_id: str
    jaw_anchor_uv: tuple[float, float] | None
    target_uv: tuple[float, float] | None
    pinch_fill_fraction: float
    pinch_area_px: int
    object_area_px: int
    confidence: float
    observed_monotonic_s: float
    abstention_reason: str | None = None
    schema: str = WRIST_PRE_CLOSE_POCKET_OBSERVATION_SCHEMA

    @property
    def rel_uv(self) -> tuple[float, float] | None:
        if self.jaw_anchor_uv is None or self.target_uv is None:
            return None
        return (
            float(self.target_uv[0] - self.jaw_anchor_uv[0]),
            float(self.target_uv[1] - self.jaw_anchor_uv[1]),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "camera_id": self.camera_id,
            "jaw_anchor_uv": None if self.jaw_anchor_uv is None else [round(v, 1) for v in self.jaw_anchor_uv],
            "target_uv": None if self.target_uv is None else [round(v, 1) for v in self.target_uv],
            "rel_uv": None if self.rel_uv is None else [round(v, 1) for v in self.rel_uv],
            "pinch_fill_fraction": round(float(self.pinch_fill_fraction), 4),
            "pinch_area_px": int(self.pinch_area_px),
            "object_area_px": int(self.object_area_px),
            "confidence": round(float(self.confidence), 4),
            "observed_monotonic_s": float(self.observed_monotonic_s),
            "abstention_reason": self.abstention_reason,
        }


@dataclass(frozen=True)
class WristPreClosePocketGateResult:
    """Decision whether the object sits squarely inside the closing pocket before grasp."""

    ok: bool
    status: str  # "pocket_aligned_ready_to_close" | "pocket_misaligned_retract" | "abstain"
    pinch_fill_fraction: float
    pixel_error_uv: tuple[float, float] | None
    pixel_error_norm: float | None
    abstention_reason: str | None = None
    schema: str = WRIST_PRE_CLOSE_POCKET_GATE_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "ok": bool(self.ok),
            "status": self.status,
            "pinch_fill_fraction": round(float(self.pinch_fill_fraction), 4),
            "pixel_error_uv": (
                None if self.pixel_error_uv is None else [round(v, 1) for v in self.pixel_error_uv]
            ),
            "pixel_error_norm": (
                None if self.pixel_error_norm is None else round(float(self.pixel_error_norm), 2)
            ),
            "abstention_reason": self.abstention_reason,
        }


def evaluate_pre_close_pocket_gate(
    obs: WristPreClosePocketObservation,
    expected_rel_uv: tuple[float, float],
    policy: WristPreClosePocketPolicy = WristPreClosePocketPolicy(),
) -> WristPreClosePocketGateResult:
    """Verify the target occupies the physical closing pocket before commanding close."""
    if obs.abstention_reason is not None:
        return WristPreClosePocketGateResult(
            ok=False,
            status="abstain",
            pinch_fill_fraction=float(obs.pinch_fill_fraction),
            pixel_error_uv=None,
            pixel_error_norm=None,
            abstention_reason=obs.abstention_reason,
        )
    if obs.jaw_anchor_uv is None:
        return WristPreClosePocketGateResult(
            ok=False,
            status="abstain",
            pinch_fill_fraction=float(obs.pinch_fill_fraction),
            pixel_error_uv=None,
            pixel_error_norm=None,
            abstention_reason="pre_close_jaw_anchor_unavailable",
        )
    if obs.target_uv is None or obs.object_area_px < policy.min_object_area_px:
        return WristPreClosePocketGateResult(
            ok=False,
            status="pocket_misaligned_retract",
            pinch_fill_fraction=float(obs.pinch_fill_fraction),
            pixel_error_uv=None,
            pixel_error_norm=None,
            abstention_reason=(
                f"pre_close_object_not_in_pocket(area={obs.object_area_px} < {policy.min_object_area_px})"
            ),
        )
    if obs.confidence < policy.min_confidence:
        return WristPreClosePocketGateResult(
            ok=False,
            status="abstain",
            pinch_fill_fraction=float(obs.pinch_fill_fraction),
            pixel_error_uv=None,
            pixel_error_norm=None,
            abstention_reason=f"low_pre_close_confidence({obs.confidence:.3f} < {policy.min_confidence:.3f})",
        )

    rel = obs.rel_uv
    assert rel is not None
    err_u = float(rel[0] - expected_rel_uv[0])
    err_v = float(rel[1] - expected_rel_uv[1])
    err_norm = float(np.hypot(err_u, err_v))
    fill_ok = float(obs.pinch_fill_fraction) >= float(policy.min_pinch_fill_fraction)
    pos_ok = abs(err_u) <= float(policy.tolerance_u_px) and abs(err_v) <= float(policy.tolerance_v_px)
    aligned = bool(fill_ok and pos_ok)
    return WristPreClosePocketGateResult(
        ok=aligned,
        status="pocket_aligned_ready_to_close" if aligned else "pocket_misaligned_retract",
        pinch_fill_fraction=float(obs.pinch_fill_fraction),
        pixel_error_uv=(err_u, err_v),
        pixel_error_norm=err_norm,
        abstention_reason=None,
    )


def compute_pre_close_retract_decision(
    *,
    anchor_target_m: Sequence[float],
    current_target_m: Sequence[float],
    obs: WristPreClosePocketObservation,
    expected_rel_uv: tuple[float, float],
    jacobian_xy_m_per_px: Sequence[Sequence[float]],
    expected_calibration_sha256: str,
    now_monotonic_s: float,
    policy: WristPreClosePocketPolicy = WristPreClosePocketPolicy(),
    feasibility_check_fn: Callable[[np.ndarray], tuple[bool, str | None]] | None = None,
    mode: str = "pre_close_pocket_retract",
) -> tuple[WristPreClosePocketGateResult, AlignmentCorrectionDecision]:
    """Evaluate pre-close pocket alignment and compute a bounded post-retract XY trim if off."""
    gate = evaluate_pre_close_pocket_gate(obs, expected_rel_uv, policy=policy)
    anchor = np.asarray(anchor_target_m, dtype=np.float64)
    current = np.asarray(current_target_m, dtype=np.float64)

    has_residual = gate.abstention_reason is None and gate.pixel_error_uv is not None
    tgt_est = TargetEstimate(
        target_id="pre_close_pocket_target",
        pose_world_m=(float(current[0]), float(current[1]), float(current[2])),
        frame_id="world",
        source_method="wrist_pre_close_pocket_check",
        confidence=obs.confidence if has_residual else 0.0,
        uncertainty_mm=2.0,
        reprojection_error_px=0.0,
        observed_monotonic_s=obs.observed_monotonic_s,
        max_age_s=policy.max_age_s,
        calibration_id=obs.camera_id,
        calibration_sha256=expected_calibration_sha256,
        image_observations=({obs.camera_id: obs.target_uv} if obs.target_uv is not None else {}),
        abstention_reason=gate.abstention_reason,
    )
    ee_obs = EndEffectorObservation(
        pose_world_m=(float(current[0]), float(current[1]), float(current[2])),
        observed_feature_kind="wrist_pre_close_jaw_anchor",
        confidence=obs.confidence if has_residual else 0.0,
        observed_monotonic_s=obs.observed_monotonic_s,
        max_age_s=policy.max_age_s,
        calibration_id=obs.camera_id,
        calibration_sha256=expected_calibration_sha256,
        image_observations=({obs.camera_id: obs.jaw_anchor_uv} if obs.jaw_anchor_uv is not None else {}),
        has_full_xy_observability=has_residual,
        abstention_reason=gate.abstention_reason,
    )

    raw_delta: np.ndarray | None = None
    if has_residual:
        J = np.asarray(jacobian_xy_m_per_px, dtype=np.float64)
        if J.shape != (2, 2) or not np.all(np.isfinite(J)):
            raise ValueError(f"jacobian_xy_m_per_px must be a finite 2x2 matrix, got shape {J.shape}")
        if gate.ok:
            raw_delta = np.zeros(3, dtype=np.float64)
        else:
            assert gate.pixel_error_uv is not None
            dxy = J @ np.asarray(gate.pixel_error_uv, dtype=np.float64)
            raw_delta = np.array([float(dxy[0]), float(dxy[1]), 0.0], dtype=np.float64)

    align_pol = policy.to_alignment_policy(tolerance_m=0.0020)
    decision = compute_bounded_alignment_correction(
        anchor_target_m=anchor,
        current_target_m=current,
        raw_delta_xyz_m=raw_delta,
        target_estimate=tgt_est,
        ee_observation=ee_obs,
        expected_calibration_sha256=expected_calibration_sha256,
        now_monotonic_s=now_monotonic_s,
        policy=align_pol,
        feasibility_check_fn=feasibility_check_fn,
        mode=mode,
    )
    return gate, decision
