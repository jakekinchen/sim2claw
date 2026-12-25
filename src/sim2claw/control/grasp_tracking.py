"""Pure, bounded vertical descent tracking helper for SO-101 chess transfers.

Computes a vertical grasp/descent bend command on ``("shoulder_lift", "elbow_flex", "wrist_flex")``
from a settled ``measured_hover`` pose and the preceding ``planned_hover`` target:

    ik_delta[j] = desired_ik[j] - measured_hover[j]
    command[j]  = planned_hover[j] + ik_delta[j]

keeping ``shoulder_pan``, ``wrist_roll``, and ``gripper`` strictly fixed, bounding hover residuals,
IK error, alignment, joint limits, mid-path lateral bow, and dense jaw-tip clearance on both
the expected physical (desired) trajectory and the commanded setpoint trajectory.

No hardware, camera, network, filesystem I/O, hardcoded poses, or model deployment runs here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .board_calibration import BoardCalibration, VALID_SQUARES, load_board_calibration
from .poses import JOINTS, joint_limits, load_calibration

BEND_JOINTS: tuple[str, str, str] = ("shoulder_lift", "elbow_flex", "wrist_flex")
FIXED_JOINTS: tuple[str, str, str] = ("shoulder_pan", "wrist_roll", "gripper")
_FIXED_ARM_JOINTS: tuple[str, str] = ("shoulder_pan", "wrist_roll")

MIN_SAFE_TIP_CLEARANCE_MM = 11.0
MIN_CLEARANCE_SAMPLES = 21
_LIMIT_EPS = 1e-6


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_positive(name: str, value: float, *, minimum: float = 0.0, strict_gt: bool = True) -> float:
    if not _is_finite_real(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    val = float(value)
    if strict_gt:
        if val <= minimum:
            raise ValueError(f"{name} must be > {minimum}, got {val!r}")
    elif val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}")
    return val


@dataclass(frozen=True)
class VerticalDescentConfig:
    """Strict safety and kinematic bounds for vertical descent tracking."""

    min_target_z_m: float = 0.012
    max_target_z_m: float = 0.080
    min_descent_mm: float = 1.0
    max_descent_mm: float = 50.0
    max_square_offset_mm: float = 22.0
    min_gripper_pct: float | None = 22.0
    max_hover_residual_deg: float = 2.0
    max_fixed_joint_residual_deg: float = 2.0
    max_ik_error_mm: float = 0.15
    max_ik_pan_drift_deg: float = 0.25
    max_bend_delta_deg: float = 25.0
    min_tip_clearance_mm: float = MIN_SAFE_TIP_CLEARANCE_MM
    clearance_samples: int = 101
    max_midpath_lateral_bow_mm: float = 2.5
    max_midpath_z_undershoot_mm: float = 1.0
    max_command_z_offset_mm: float = 5.0
    require_alignment: bool = True
    target_jaw_azimuth_deg: float = 0.0
    jaw_yaw_tol_deg: float = 1.0
    max_pitch_tilt_deg: float = 2.5

    def __post_init__(self) -> None:
        min_z = _validate_positive("min_target_z_m", self.min_target_z_m, minimum=0.0, strict_gt=True)
        max_z = _validate_positive("max_target_z_m", self.max_target_z_m, minimum=min_z, strict_gt=True)
        min_d = _validate_positive("min_descent_mm", self.min_descent_mm, minimum=0.0, strict_gt=True)
        _validate_positive("max_descent_mm", self.max_descent_mm, minimum=min_d, strict_gt=True)
        _validate_positive("max_square_offset_mm", self.max_square_offset_mm, minimum=0.0, strict_gt=True)
        if self.min_gripper_pct is not None:
            grip = _validate_positive("min_gripper_pct", self.min_gripper_pct, minimum=0.0, strict_gt=False)
            if grip > 100.0:
                raise ValueError(f"min_gripper_pct must be <= 100.0, got {grip!r}")
        _validate_positive("max_hover_residual_deg", self.max_hover_residual_deg, minimum=0.0, strict_gt=True)
        _validate_positive(
            "max_fixed_joint_residual_deg", self.max_fixed_joint_residual_deg, minimum=0.0, strict_gt=True
        )
        _validate_positive("max_ik_error_mm", self.max_ik_error_mm, minimum=0.0, strict_gt=True)
        _validate_positive("max_ik_pan_drift_deg", self.max_ik_pan_drift_deg, minimum=0.0, strict_gt=True)
        _validate_positive("max_bend_delta_deg", self.max_bend_delta_deg, minimum=0.0, strict_gt=True)
        tip_floor = _validate_positive(
            "min_tip_clearance_mm", self.min_tip_clearance_mm, minimum=MIN_SAFE_TIP_CLEARANCE_MM, strict_gt=False
        )
        if not isinstance(self.clearance_samples, int) or isinstance(self.clearance_samples, bool):
            raise ValueError(f"clearance_samples must be an int, got {self.clearance_samples!r}")
        if self.clearance_samples < MIN_CLEARANCE_SAMPLES:
            raise ValueError(
                f"clearance_samples must be >= {MIN_CLEARANCE_SAMPLES}, got {self.clearance_samples!r}"
            )
        _validate_positive("max_midpath_lateral_bow_mm", self.max_midpath_lateral_bow_mm, minimum=0.0, strict_gt=True)
        _validate_positive(
            "max_midpath_z_undershoot_mm", self.max_midpath_z_undershoot_mm, minimum=0.0, strict_gt=False
        )
        _validate_positive("max_command_z_offset_mm", self.max_command_z_offset_mm, minimum=0.0, strict_gt=True)
        if not isinstance(self.require_alignment, bool):
            raise ValueError(f"require_alignment must be a bool, got {self.require_alignment!r}")
        if not _is_finite_real(self.target_jaw_azimuth_deg):
            raise ValueError(f"target_jaw_azimuth_deg must be finite, got {self.target_jaw_azimuth_deg!r}")
        _validate_positive("jaw_yaw_tol_deg", self.jaw_yaw_tol_deg, minimum=0.0, strict_gt=True)
        _validate_positive("max_pitch_tilt_deg", self.max_pitch_tilt_deg, minimum=0.0, strict_gt=True)
        if max_z * 1000.0 <= tip_floor:
            raise ValueError("max_target_z_m must exceed min_tip_clearance_mm")


@dataclass(frozen=True)
class VerticalDescentPlan:
    """Structured result from :func:`plan_vertical_descent`.

    When ``ok`` is ``True``:
    - ``bend_targets`` holds ONLY the 3 planar bend joints (``shoulder_lift``, ``elbow_flex``,
      ``wrist_flex``) to send to the arm so ``shoulder_pan``, ``wrist_roll``, and ``gripper``
      stay untouched.
    - ``desired_pose`` holds the full 6-joint expected physical target pose (with pan, roll,
      and gripper fixed to ``measured_hover``) for post-descent verification.
    - ``command_pose`` holds the full 6-joint commanded pose (with pan, roll, and gripper
      fixed to ``measured_hover``).
    """

    ok: bool
    reason: str
    square: str
    target_z_mm: float | None = None
    bend_targets: dict[str, float] | None = None
    desired_pose: dict[str, float] | None = None
    command_pose: dict[str, float] | None = None
    hover_pinch_mm: tuple[float, float, float] | None = None
    hover_square_offset_mm: tuple[float, float] | None = None
    desired_pinch_mm: tuple[float, float, float] | None = None
    command_pinch_mm: tuple[float, float, float] | None = None
    hover_residual_deg: dict[str, float] = field(default_factory=dict)
    ik_delta_deg: dict[str, float] = field(default_factory=dict)
    ik_error_mm: float | None = None
    ik_pan_drift_deg: float | None = None
    hover_alignment: dict[str, float | bool] | None = None
    desired_alignment: dict[str, float | bool] | None = None
    command_alignment: dict[str, float | bool] | None = None
    clearance_samples: int = 0
    min_desired_tip_z_mm: float | None = None
    min_command_tip_z_mm: float | None = None
    min_tip_z_mm: float | None = None
    max_desired_lateral_bow_mm: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary suitable for trial receipts."""
        return {
            "ok": self.ok,
            "reason": self.reason,
            "square": self.square,
            "target_z_mm": round(self.target_z_mm, 3) if self.target_z_mm is not None else None,
            "bend_targets": dict(self.bend_targets) if self.bend_targets is not None else None,
            "desired_pose": dict(self.desired_pose) if self.desired_pose is not None else None,
            "command_pose": dict(self.command_pose) if self.command_pose is not None else None,
            "hover_pinch_mm": [round(v, 3) for v in self.hover_pinch_mm] if self.hover_pinch_mm is not None else None,
            "hover_square_offset_mm": (
                [round(v, 3) for v in self.hover_square_offset_mm]
                if self.hover_square_offset_mm is not None
                else None
            ),
            "desired_pinch_mm": (
                [round(v, 3) for v in self.desired_pinch_mm] if self.desired_pinch_mm is not None else None
            ),
            "command_pinch_mm": (
                [round(v, 3) for v in self.command_pinch_mm] if self.command_pinch_mm is not None else None
            ),
            "hover_residual_deg": {k: round(v, 4) for k, v in self.hover_residual_deg.items()},
            "ik_delta_deg": {k: round(v, 4) for k, v in self.ik_delta_deg.items()},
            "ik_error_mm": round(self.ik_error_mm, 4) if self.ik_error_mm is not None else None,
            "ik_pan_drift_deg": round(self.ik_pan_drift_deg, 4) if self.ik_pan_drift_deg is not None else None,
            "hover_alignment": dict(self.hover_alignment) if self.hover_alignment is not None else None,
            "desired_alignment": dict(self.desired_alignment) if self.desired_alignment is not None else None,
            "command_alignment": dict(self.command_alignment) if self.command_alignment is not None else None,
            "clearance_samples": self.clearance_samples,
            "min_desired_tip_z_mm": (
                round(self.min_desired_tip_z_mm, 3) if self.min_desired_tip_z_mm is not None else None
            ),
            "min_command_tip_z_mm": (
                round(self.min_command_tip_z_mm, 3) if self.min_command_tip_z_mm is not None else None
            ),
            "min_tip_z_mm": round(self.min_tip_z_mm, 3) if self.min_tip_z_mm is not None else None,
            "max_desired_lateral_bow_mm": (
                round(self.max_desired_lateral_bow_mm, 3)
                if self.max_desired_lateral_bow_mm is not None
                else None
            ),
            "diagnostics": dict(self.diagnostics),
        }


def _extract_full_pose(pose: Mapping[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(pose, Mapping):
        return None
    out: dict[str, float] = {}
    for joint in JOINTS:
        if joint not in pose or not _is_finite_real(pose[joint]):
            return None
        out[joint] = float(pose[joint])
    return out


def _extract_planned_hover(planned: Mapping[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(planned, Mapping):
        return None
    if not set(planned.keys()).issubset(JOINTS):
        return None
    out: dict[str, float] = {}
    for joint in BEND_JOINTS:
        if joint not in planned or not _is_finite_real(planned[joint]):
            return None
        out[joint] = float(planned[joint])
    for joint in FIXED_JOINTS:
        if joint in planned:
            if not _is_finite_real(planned[joint]):
                return None
            out[joint] = float(planned[joint])
    return out


def _normalize_limits(
    limits: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, tuple[float, float]] | None:
    raw_limits = limits if limits is not None else joint_limits(load_calibration())
    if not isinstance(raw_limits, Mapping):
        return None
    out: dict[str, tuple[float, float]] = {}
    for joint in JOINTS:
        entry = raw_limits.get(joint)
        if not isinstance(entry, Mapping):
            return None
        if "min" not in entry or "max" not in entry:
            return None
        if not (_is_finite_real(entry["min"]) and _is_finite_real(entry["max"])):
            return None
        lo, hi = float(entry["min"]), float(entry["max"])
        if hi <= lo:
            return None
        out[joint] = (lo, hi)
    return out


def _out_of_limit_joints(
    pose: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    joints: tuple[str, ...] = JOINTS,
) -> dict[str, dict[str, float]]:
    violations: dict[str, dict[str, float]] = {}
    for joint in joints:
        val = float(pose[joint])
        lo, hi = bounds[joint]
        if val < lo - _LIMIT_EPS or val > hi + _LIMIT_EPS:
            violations[joint] = {"value": round(val, 4), "min": round(lo, 4), "max": round(hi, 4)}
    return violations


def evaluate_dense_tip_clearance(
    start_pose: Mapping[str, float],
    end_pose: Mapping[str, float],
    *,
    board_cal: BoardCalibration | None = None,
    samples: int = 101,
) -> dict[str, float]:
    """Evaluate dense linear joint-space jaw-tip clearances and pinch-path bounds."""
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < MIN_CLEARANCE_SAMPLES:
        raise ValueError(f"samples must be an int >= {MIN_CLEARANCE_SAMPLES}, got {samples!r}")
    q0 = _extract_full_pose(start_pose)
    q1 = _extract_full_pose(end_pose)
    if q0 is None or q1 is None:
        raise ValueError("start_pose and end_pose must contain finite values for all 6 joints")

    from . import chess_transfer as _ct

    active_board = board_cal if board_cal is not None else load_board_calibration()
    p0 = _ct.pinch_board_mm(q0, active_board)

    min_tip_z = math.inf
    min_fixed_z = math.inf
    min_moving_z = math.inf
    worst_tip_frac = 0.0
    max_lateral_bow = 0.0
    worst_bow_frac = 0.0
    min_pinch_z = math.inf
    max_pinch_z = -math.inf

    for frac in np.linspace(0.0, 1.0, samples):
        f = float(frac)
        sample = {j: q0[j] + f * (q1[j] - q0[j]) for j in JOINTS}
        tips = _ct.jaw_tip_clearances_mm(sample, board_cal=active_board)
        if tips["min_tip_z_mm"] < min_tip_z:
            min_tip_z = float(tips["min_tip_z_mm"])
            worst_tip_frac = f
        if tips["fixed_tip_z_mm"] < min_fixed_z:
            min_fixed_z = float(tips["fixed_tip_z_mm"])
        if tips["moving_tip_z_mm"] < min_moving_z:
            min_moving_z = float(tips["moving_tip_z_mm"])

        pinch = _ct.pinch_board_mm(sample, active_board)
        lat = math.hypot(pinch[0] - p0[0], pinch[1] - p0[1])
        if lat > max_lateral_bow:
            max_lateral_bow = lat
            worst_bow_frac = f
        if pinch[2] < min_pinch_z:
            min_pinch_z = float(pinch[2])
        if pinch[2] > max_pinch_z:
            max_pinch_z = float(pinch[2])

    return {
        "samples": float(samples),
        "min_tip_z_mm": round(min_tip_z, 3),
        "min_fixed_tip_z_mm": round(min_fixed_z, 3),
        "min_moving_tip_z_mm": round(min_moving_z, 3),
        "worst_tip_fraction": round(worst_tip_frac, 4),
        "max_lateral_bow_mm": round(max_lateral_bow, 4),
        "worst_bow_fraction": round(worst_bow_frac, 4),
        "min_pinch_z_mm": round(min_pinch_z, 3),
        "max_pinch_z_mm": round(max_pinch_z, 3),
    }


def plan_vertical_descent(
    square: str,
    target_z_m: float,
    measured_hover: Mapping[str, float],
    planned_hover: Mapping[str, float],
    *,
    board_cal: BoardCalibration | None = None,
    limits: Mapping[str, Mapping[str, float | str]] | None = None,
    config: VerticalDescentConfig | None = None,
) -> VerticalDescentPlan:
    """Plan a bounded, pan/roll-fixed vertical descent from settled hover.

    Uses the measured hover pinch XY directly over ``square`` to solve the measured-to-desired
    vertical IK delta on the 3 planar bend joints, and adds that delta to ``planned_hover`` so
    the static hover tracking residual is carried forward within strict bounds.
    """
    cfg = config if config is not None else VerticalDescentConfig()
    sq_raw = str(square).strip().upper() if isinstance(square, str) else ""
    if sq_raw not in VALID_SQUARES:
        return VerticalDescentPlan(
            ok=False,
            reason="invalid_square",
            square=sq_raw,
            diagnostics={"square": square},
        )

    if not _is_finite_real(target_z_m):
        return VerticalDescentPlan(
            ok=False,
            reason="invalid_target_z",
            square=sq_raw,
            diagnostics={"target_z_m": target_z_m},
        )
    z_m = float(target_z_m)
    target_z_mm = z_m * 1000.0
    if z_m < cfg.min_target_z_m or z_m > cfg.max_target_z_m:
        return VerticalDescentPlan(
            ok=False,
            reason="target_z_out_of_bounds",
            square=sq_raw,
            target_z_mm=target_z_mm,
            diagnostics={
                "target_z_m": z_m,
                "min_target_z_m": cfg.min_target_z_m,
                "max_target_z_m": cfg.max_target_z_m,
            },
        )

    q_meas = _extract_full_pose(measured_hover)
    if q_meas is None:
        return VerticalDescentPlan(
            ok=False,
            reason="invalid_measured_hover",
            square=sq_raw,
            target_z_mm=target_z_mm,
        )

    q_plan = _extract_planned_hover(planned_hover)
    if q_plan is None:
        return VerticalDescentPlan(
            ok=False,
            reason="invalid_planned_hover",
            square=sq_raw,
            target_z_mm=target_z_mm,
        )

    bounds = _normalize_limits(limits)
    if bounds is None:
        return VerticalDescentPlan(
            ok=False,
            reason="invalid_limits",
            square=sq_raw,
            target_z_mm=target_z_mm,
        )

    hover_limit_violations = _out_of_limit_joints(q_meas, bounds, JOINTS)
    if hover_limit_violations:
        return VerticalDescentPlan(
            ok=False,
            reason="hover_out_of_limits",
            square=sq_raw,
            target_z_mm=target_z_mm,
            diagnostics={"violations": hover_limit_violations},
        )

    planned_limit_violations = _out_of_limit_joints(q_plan, bounds, tuple(q_plan.keys()))
    if planned_limit_violations:
        return VerticalDescentPlan(
            ok=False,
            reason="planned_hover_out_of_limits",
            square=sq_raw,
            target_z_mm=target_z_mm,
            diagnostics={"violations": planned_limit_violations},
        )

    if cfg.min_gripper_pct is not None and q_meas["gripper"] < cfg.min_gripper_pct:
        return VerticalDescentPlan(
            ok=False,
            reason="gripper_not_open",
            square=sq_raw,
            target_z_mm=target_z_mm,
            diagnostics={"gripper_pct": q_meas["gripper"], "min_gripper_pct": cfg.min_gripper_pct},
        )

    bend_residual = {j: q_plan[j] - q_meas[j] for j in BEND_JOINTS}
    exceeded_bend_res = {
        j: round(r, 4) for j, r in bend_residual.items() if abs(r) > cfg.max_hover_residual_deg
    }
    if exceeded_bend_res:
        return VerticalDescentPlan(
            ok=False,
            reason="hover_residual_exceeded",
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_residual_deg=bend_residual,
            diagnostics={
                "exceeded_deg": exceeded_bend_res,
                "max_hover_residual_deg": cfg.max_hover_residual_deg,
            },
        )

    exceeded_fixed_res = {
        j: round(q_plan[j] - q_meas[j], 4)
        for j in _FIXED_ARM_JOINTS
        if j in q_plan and abs(q_plan[j] - q_meas[j]) > cfg.max_fixed_joint_residual_deg
    }
    if exceeded_fixed_res:
        return VerticalDescentPlan(
            ok=False,
            reason="hover_fixed_joint_residual_exceeded",
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_residual_deg=bend_residual,
            diagnostics={
                "exceeded_deg": exceeded_fixed_res,
                "max_fixed_joint_residual_deg": cfg.max_fixed_joint_residual_deg,
            },
        )

    from . import chess_transfer as _ct

    active_board = board_cal if board_cal is not None else load_board_calibration()
    hover_pinch = _ct.pinch_board_mm(q_meas, active_board)
    sq_center_f, sq_center_r, _ = active_board.world_to_board_mm(
        active_board.square_center_world(sq_raw),
        anchor_square="center",
    )
    hover_df = hover_pinch[0] - sq_center_f
    hover_dr = hover_pinch[1] - sq_center_r
    hover_offset = (hover_df, hover_dr)
    hover_alignment = _ct.pawn_alignment(
        q_meas,
        active_board,
        target_azimuth_deg=cfg.target_jaw_azimuth_deg,
        yaw_tol_deg=cfg.jaw_yaw_tol_deg,
        max_tilt_deg=cfg.max_pitch_tilt_deg,
    )
    hover_tips = _ct.jaw_tip_clearances_mm(q_meas, board_cal=active_board)

    dz_mm = hover_pinch[2] - target_z_mm
    if dz_mm < cfg.min_descent_mm:
        return VerticalDescentPlan(
            ok=False,
            reason="not_a_descent",
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_pinch_mm=hover_pinch,
            hover_square_offset_mm=hover_offset,
            hover_residual_deg=bend_residual,
            hover_alignment=hover_alignment,
            diagnostics={"descent_dz_mm": round(dz_mm, 3), "min_descent_mm": cfg.min_descent_mm},
        )
    if dz_mm > cfg.max_descent_mm:
        return VerticalDescentPlan(
            ok=False,
            reason="descent_span_exceeded",
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_pinch_mm=hover_pinch,
            hover_square_offset_mm=hover_offset,
            hover_residual_deg=bend_residual,
            hover_alignment=hover_alignment,
            diagnostics={"descent_dz_mm": round(dz_mm, 3), "max_descent_mm": cfg.max_descent_mm},
        )

    offset_radial_mm = math.hypot(hover_df, hover_dr)
    if offset_radial_mm > cfg.max_square_offset_mm:
        return VerticalDescentPlan(
            ok=False,
            reason="hover_off_square",
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_pinch_mm=hover_pinch,
            hover_square_offset_mm=hover_offset,
            hover_residual_deg=bend_residual,
            hover_alignment=hover_alignment,
            diagnostics={
                "offset_radial_mm": round(offset_radial_mm, 3),
                "max_square_offset_mm": cfg.max_square_offset_mm,
            },
        )

    if cfg.require_alignment and not bool(hover_alignment["aligned"]):
        return VerticalDescentPlan(
            ok=False,
            reason="hover_misaligned",
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_pinch_mm=hover_pinch,
            hover_square_offset_mm=hover_offset,
            hover_residual_deg=bend_residual,
            hover_alignment=hover_alignment,
        )

    if hover_tips["min_tip_z_mm"] <= cfg.min_tip_clearance_mm:
        return VerticalDescentPlan(
            ok=False,
            reason="hover_tip_clearance_too_low",
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_pinch_mm=hover_pinch,
            hover_square_offset_mm=hover_offset,
            hover_residual_deg=bend_residual,
            hover_alignment=hover_alignment,
            diagnostics={"hover_tips": hover_tips, "min_tip_clearance_mm": cfg.min_tip_clearance_mm},
        )

    desired_ik = _ct.solve_square_ik(
        sq_raw,
        z_offset_m=z_m,
        seed_deg=q_meas,
        gripper_pct=q_meas["gripper"],
        df_mm=hover_df,
        dr_mm=hover_dr,
        jaw_azimuth_deg=cfg.target_jaw_azimuth_deg,
        board_cal=active_board,
    )
    ik_pan_drift = abs(float(desired_ik["shoulder_pan"]) - q_meas["shoulder_pan"])
    ik_delta = {j: float(desired_ik[j]) - q_meas[j] for j in BEND_JOINTS}
    desired_pose = {
        **q_meas,
        **{j: round(float(desired_ik[j]), 3) for j in BEND_JOINTS},
    }
    bend_targets = {j: round(q_plan[j] + ik_delta[j], 3) for j in BEND_JOINTS}
    command_pose = {**q_meas, **bend_targets}

    ik_err_mm = _ct.square_ik_error_mm(
        sq_raw,
        desired_pose,
        z_offset_m=z_m,
        df_mm=hover_df,
        dr_mm=hover_dr,
        board_cal=active_board,
    )
    desired_pinch = _ct.pinch_board_mm(desired_pose, active_board)
    command_pinch = _ct.pinch_board_mm(command_pose, active_board)
    desired_alignment = _ct.pawn_alignment(
        desired_pose,
        active_board,
        target_azimuth_deg=cfg.target_jaw_azimuth_deg,
        yaw_tol_deg=cfg.jaw_yaw_tol_deg,
        max_tilt_deg=cfg.max_pitch_tilt_deg,
    )
    command_alignment = _ct.pawn_alignment(
        command_pose,
        active_board,
        target_azimuth_deg=cfg.target_jaw_azimuth_deg,
        yaw_tol_deg=cfg.jaw_yaw_tol_deg,
        max_tilt_deg=cfg.max_pitch_tilt_deg,
    )

    def _fail(reason: str, extra: dict[str, Any] | None = None, **kwargs: Any) -> VerticalDescentPlan:
        return VerticalDescentPlan(
            ok=False,
            reason=reason,
            square=sq_raw,
            target_z_mm=target_z_mm,
            hover_pinch_mm=hover_pinch,
            hover_square_offset_mm=hover_offset,
            desired_pinch_mm=desired_pinch,
            command_pinch_mm=command_pinch,
            hover_residual_deg=bend_residual,
            ik_delta_deg=ik_delta,
            ik_error_mm=ik_err_mm,
            ik_pan_drift_deg=ik_pan_drift,
            hover_alignment=hover_alignment,
            desired_alignment=desired_alignment,
            command_alignment=command_alignment,
            diagnostics=extra or {},
            **kwargs,
        )

    if ik_pan_drift > cfg.max_ik_pan_drift_deg:
        return _fail(
            "desired_pan_drift_exceeded",
            {"ik_pan_drift_deg": round(ik_pan_drift, 4), "max_ik_pan_drift_deg": cfg.max_ik_pan_drift_deg},
        )

    if ik_err_mm > cfg.max_ik_error_mm:
        return _fail(
            "ik_error_exceeded",
            {"ik_error_mm": round(ik_err_mm, 4), "max_ik_error_mm": cfg.max_ik_error_mm},
        )

    exceeded_deltas = {
        j: round(d, 4) for j, d in ik_delta.items() if abs(d) > cfg.max_bend_delta_deg
    }
    if exceeded_deltas:
        return _fail(
            "bend_delta_exceeded",
            {"exceeded_deg": exceeded_deltas, "max_bend_delta_deg": cfg.max_bend_delta_deg},
        )

    desired_limit_violations = _out_of_limit_joints(desired_pose, bounds, BEND_JOINTS)
    if desired_limit_violations:
        return _fail("desired_out_of_limits", {"violations": desired_limit_violations})

    command_limit_violations = _out_of_limit_joints(command_pose, bounds, BEND_JOINTS)
    if command_limit_violations:
        return _fail("command_out_of_limits", {"violations": command_limit_violations})

    if cfg.require_alignment and not bool(desired_alignment["aligned"]):
        return _fail("desired_misaligned")

    if cfg.require_alignment and not bool(command_alignment["aligned"]):
        return _fail("command_misaligned")

    command_z_offset = abs(command_pinch[2] - target_z_mm)
    if command_z_offset > cfg.max_command_z_offset_mm:
        return _fail(
            "command_z_offset_exceeded",
            {
                "command_z_mm": round(command_pinch[2], 3),
                "target_z_mm": round(target_z_mm, 3),
                "max_command_z_offset_mm": cfg.max_command_z_offset_mm,
            },
        )

    desired_path = evaluate_dense_tip_clearance(
        q_meas, desired_pose, board_cal=active_board, samples=cfg.clearance_samples
    )
    command_path = evaluate_dense_tip_clearance(
        q_meas, command_pose, board_cal=active_board, samples=cfg.clearance_samples
    )
    min_desired_tip = float(desired_path["min_tip_z_mm"])
    min_command_tip = float(command_path["min_tip_z_mm"])
    overall_min_tip = min(min_desired_tip, min_command_tip)
    max_bow = float(desired_path["max_lateral_bow_mm"])
    path_diag = {"desired_path": desired_path, "command_path": command_path}

    if min_desired_tip <= cfg.min_tip_clearance_mm:
        return _fail(
            "desired_tip_clearance_too_low",
            {**path_diag, "min_tip_clearance_mm": cfg.min_tip_clearance_mm},
            clearance_samples=cfg.clearance_samples,
            min_desired_tip_z_mm=min_desired_tip,
            min_command_tip_z_mm=min_command_tip,
            min_tip_z_mm=overall_min_tip,
            max_desired_lateral_bow_mm=max_bow,
        )

    if min_command_tip <= cfg.min_tip_clearance_mm:
        return _fail(
            "command_tip_clearance_too_low",
            {**path_diag, "min_tip_clearance_mm": cfg.min_tip_clearance_mm},
            clearance_samples=cfg.clearance_samples,
            min_desired_tip_z_mm=min_desired_tip,
            min_command_tip_z_mm=min_command_tip,
            min_tip_z_mm=overall_min_tip,
            max_desired_lateral_bow_mm=max_bow,
        )

    if max_bow > cfg.max_midpath_lateral_bow_mm:
        return _fail(
            "midpath_lateral_bow_exceeded",
            {**path_diag, "max_midpath_lateral_bow_mm": cfg.max_midpath_lateral_bow_mm},
            clearance_samples=cfg.clearance_samples,
            min_desired_tip_z_mm=min_desired_tip,
            min_command_tip_z_mm=min_command_tip,
            min_tip_z_mm=overall_min_tip,
            max_desired_lateral_bow_mm=max_bow,
        )

    if (
        desired_path["min_pinch_z_mm"] < target_z_mm - cfg.max_midpath_z_undershoot_mm
        or desired_path["max_pinch_z_mm"] > hover_pinch[2] + cfg.max_midpath_z_undershoot_mm
    ):
        return _fail(
            "midpath_z_bounds_exceeded",
            {**path_diag, "max_midpath_z_undershoot_mm": cfg.max_midpath_z_undershoot_mm},
            clearance_samples=cfg.clearance_samples,
            min_desired_tip_z_mm=min_desired_tip,
            min_command_tip_z_mm=min_command_tip,
            min_tip_z_mm=overall_min_tip,
            max_desired_lateral_bow_mm=max_bow,
        )

    return VerticalDescentPlan(
        ok=True,
        reason="ok",
        square=sq_raw,
        target_z_mm=target_z_mm,
        bend_targets=bend_targets,
        desired_pose=desired_pose,
        command_pose=command_pose,
        hover_pinch_mm=hover_pinch,
        hover_square_offset_mm=hover_offset,
        desired_pinch_mm=desired_pinch,
        command_pinch_mm=command_pinch,
        hover_residual_deg=bend_residual,
        ik_delta_deg=ik_delta,
        ik_error_mm=ik_err_mm,
        ik_pan_drift_deg=ik_pan_drift,
        hover_alignment=hover_alignment,
        desired_alignment=desired_alignment,
        command_alignment=command_alignment,
        clearance_samples=cfg.clearance_samples,
        min_desired_tip_z_mm=min_desired_tip,
        min_command_tip_z_mm=min_command_tip,
        min_tip_z_mm=overall_min_tip,
        max_desired_lateral_bow_mm=max_bow,
        diagnostics=path_diag,
    )
