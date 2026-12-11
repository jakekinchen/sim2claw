"""Robot-independent In-Place Pick-and-Replace Benchmark (``P -> lift -> replace at P``).

Provides a high-power continuous manipulation accuracy test requiring zero manual
piece resets between successful runs:
1. Observe the target object's exact initial position ``P_before`` on the workspace.
2. Optionally inject a known ``hint_perturbation_xy_m`` into ``pick_pose_hint_m``
   (while keeping ``place_pose_target_m = P_before``) to stress-test closed-loop
   targeting and visual servoing against open-loop baselines.
3. Grasp, lift by ``lift_height_m``, verify independent retention while clear of the
   surface, hold for ``stability_hold_s``, and replace at ``P_before``.
4. Grade honestly using independent before/after surface metrology (never encoder FK
   proxy alone), full-waist grasp aperture classification, uprightness, tracking RMSE,
   and clean gateway finalization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import PickPlaceTaskRequest, ProofClass, sha256_of, utc_now_iso

IN_PLACE_BENCHMARK_CONFIG_SCHEMA = "action_harness.in_place_benchmark_config.v1"
IN_PLACE_BENCHMARK_RESULT_SCHEMA = "action_harness.in_place_benchmark_result.v1"


@dataclass(frozen=True)
class InPlaceBenchmarkConfig:
    """Frozen, hash-addressed configuration for an in-place pick-and-replace trial."""

    benchmark_id: str
    object_id: str
    target_slot_label: str
    nominal_pose_m: tuple[float, float, float]
    hint_perturbation_xy_m: tuple[float, float] = (0.0, 0.0)
    approach_clearance_m: float = 0.044
    lift_height_m: float = 0.086
    stability_hold_s: float = 1.2
    return_tolerance_mm: float = 8.0
    max_grasp_retries: int = 1
    allow_visual_servo: bool = True
    max_visual_servo_iters: int = 3
    require_full_waist_latch: bool = True
    require_wrist_retention: bool = False
    schema: str = IN_PLACE_BENCHMARK_CONFIG_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != IN_PLACE_BENCHMARK_CONFIG_SCHEMA:
            raise ValueError(f"Unexpected schema {self.schema!r}")
        if len(self.nominal_pose_m) != 3:
            raise ValueError("nominal_pose_m must have 3 elements (x, y, z)")
        if len(self.hint_perturbation_xy_m) != 2:
            raise ValueError("hint_perturbation_xy_m must have 2 elements (dx, dy)")
        if float(self.return_tolerance_mm) <= 0.0:
            raise ValueError("return_tolerance_mm must be > 0")
        if float(self.lift_height_m) <= 0.0:
            raise ValueError("lift_height_m must be > 0")

    @property
    def perturbed_pick_hint_m(self) -> tuple[float, float, float]:
        return (
            float(self.nominal_pose_m[0]) + float(self.hint_perturbation_xy_m[0]),
            float(self.nominal_pose_m[1]) + float(self.hint_perturbation_xy_m[1]),
            float(self.nominal_pose_m[2]),
        )

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "benchmark_id": self.benchmark_id,
            "object_id": self.object_id,
            "target_slot_label": self.target_slot_label,
            "nominal_pose_m": [round(float(v), 5) for v in self.nominal_pose_m],
            "hint_perturbation_xy_m": [round(float(v), 5) for v in self.hint_perturbation_xy_m],
            "approach_clearance_m": float(self.approach_clearance_m),
            "lift_height_m": float(self.lift_height_m),
            "stability_hold_s": float(self.stability_hold_s),
            "return_tolerance_mm": float(self.return_tolerance_mm),
            "max_grasp_retries": int(self.max_grasp_retries),
            "allow_visual_servo": bool(self.allow_visual_servo),
            "max_visual_servo_iters": int(self.max_visual_servo_iters),
            "require_full_waist_latch": bool(self.require_full_waist_latch),
            "require_wrist_retention": bool(self.require_wrist_retention),
        }


@dataclass(frozen=True)
class InPlaceBenchmarkResult:
    """Honest, proof-class-tagged evaluation of an in-place pick-and-replace trial."""

    benchmark_id: str
    config_sha256: str
    proof_class: ProofClass
    physical_validated: bool
    passed: bool
    grasp_succeeded: bool
    lift_succeeded: bool
    slip_detected: bool
    grasp_latch_command: float | None
    grasp_aperture_class: str
    wrist_retention_passed: bool | None
    mid_lift_surface_vacated: bool | None
    pre_close_alignment_error_mm: float | None
    corridor_margin_px: float | None
    return_displacement_mm: float | None
    return_delta_xy_mm: tuple[float, float] | None
    return_pixel_shift_px: tuple[float, float] | None
    upright: bool | None
    tracking_primary_rmse: float | None
    cycle_duration_s: float | None
    gateway_clean: bool
    all_actuators_disarmed: bool
    measurement_source: str
    failure_reasons: tuple[str, ...] = ()
    completed_utc: str = field(default_factory=utc_now_iso)
    extra: Mapping[str, Any] = field(default_factory=dict)
    schema: str = IN_PLACE_BENCHMARK_RESULT_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "benchmark_id": self.benchmark_id,
            "config_sha256": self.config_sha256,
            "proof_class": self.proof_class.value,
            "physical_validated": bool(self.physical_validated),
            "passed": bool(self.passed),
            "grasp_succeeded": bool(self.grasp_succeeded),
            "lift_succeeded": bool(self.lift_succeeded),
            "slip_detected": bool(self.slip_detected),
            "grasp_latch_command": (
                None if self.grasp_latch_command is None else round(float(self.grasp_latch_command), 3)
            ),
            "grasp_aperture_class": self.grasp_aperture_class,
            "wrist_retention_passed": self.wrist_retention_passed,
            "mid_lift_surface_vacated": self.mid_lift_surface_vacated,
            "pre_close_alignment_error_mm": (
                None
                if self.pre_close_alignment_error_mm is None
                else round(float(self.pre_close_alignment_error_mm), 3)
            ),
            "corridor_margin_px": (
                None if self.corridor_margin_px is None else round(float(self.corridor_margin_px), 2)
            ),
            "return_displacement_mm": (
                None if self.return_displacement_mm is None else round(float(self.return_displacement_mm), 3)
            ),
            "return_delta_xy_mm": (
                None
                if self.return_delta_xy_mm is None
                else [round(float(self.return_delta_xy_mm[0]), 3), round(float(self.return_delta_xy_mm[1]), 3)]
            ),
            "return_pixel_shift_px": (
                None
                if self.return_pixel_shift_px is None
                else [
                    round(float(self.return_pixel_shift_px[0]), 2),
                    round(float(self.return_pixel_shift_px[1]), 2),
                ]
            ),
            "upright": self.upright,
            "tracking_primary_rmse": (
                None if self.tracking_primary_rmse is None else round(float(self.tracking_primary_rmse), 4)
            ),
            "cycle_duration_s": (
                None if self.cycle_duration_s is None else round(float(self.cycle_duration_s), 3)
            ),
            "gateway_clean": bool(self.gateway_clean),
            "all_actuators_disarmed": bool(self.all_actuators_disarmed),
            "measurement_source": self.measurement_source,
            "failure_reasons": list(self.failure_reasons),
            "completed_utc": self.completed_utc,
            "extra": dict(self.extra),
        }


def build_in_place_task_request(
    config: InPlaceBenchmarkConfig,
    *,
    task_id: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> PickPlaceTaskRequest:
    """Construct a standard ``PickPlaceTaskRequest`` for ``P -> lift -> replace at P``."""
    meta = {
        "benchmark_kind": "in_place_pick_and_replace",
        "benchmark_id": config.benchmark_id,
        "config_sha256": config.sha256,
        "target_slot_label": config.target_slot_label,
        "hint_perturbation_xy_m": list(config.hint_perturbation_xy_m),
    }
    if extra:
        meta.update(dict(extra))
    return PickPlaceTaskRequest(
        task_id=task_id or f"in_place_{config.benchmark_id}_{config.target_slot_label}",
        object_id=config.object_id,
        pick_pose_hint_m=config.perturbed_pick_hint_m,
        place_pose_target_m=config.nominal_pose_m,
        approach_clearance_m=float(config.approach_clearance_m),
        lift_height_m=float(config.lift_height_m),
        place_tolerance_m=float(config.return_tolerance_mm) / 1000.0,
        stability_hold_s=float(config.stability_hold_s),
        max_grasp_retries=int(config.max_grasp_retries),
        allow_visual_servo=bool(config.allow_visual_servo),
        max_visual_servo_iters=int(config.max_visual_servo_iters),
        extra=meta,
    )


def evaluate_in_place_benchmark(
    config: InPlaceBenchmarkConfig,
    *,
    proof_class: ProofClass,
    physical_validated: bool,
    grasp_succeeded: bool,
    lift_succeeded: bool,
    slip_detected: bool,
    grasp_latch_command: float | None,
    grasp_aperture_class: str,
    before_xy_m: Sequence[float] | None,
    after_xy_m: Sequence[float] | None,
    return_pixel_shift_px: Sequence[float] | None = None,
    upright: bool | None = None,
    wrist_retention_passed: bool | None = None,
    mid_lift_surface_vacated: bool | None = None,
    pre_close_alignment_error_mm: float | None = None,
    corridor_margin_px: float | None = None,
    tracking_primary_rmse: float | None = None,
    cycle_duration_s: float | None = None,
    gateway_clean: bool = True,
    all_actuators_disarmed: bool = True,
    measurement_source: str = "independent_before_after_surface_vision",
    extra: Mapping[str, Any] | None = None,
) -> InPlaceBenchmarkResult:
    """Compute canonical fail-closed pass/fail metrics for an in-place pick-and-replace trial."""
    delta_xy_mm: tuple[float, float] | None = None
    disp_mm: float | None = None
    if before_xy_m is not None and after_xy_m is not None:
        dxy = (np.asarray(after_xy_m[:2], dtype=np.float64) - np.asarray(before_xy_m[:2], dtype=np.float64)) * 1000.0
        delta_xy_mm = (float(dxy[0]), float(dxy[1]))
        disp_mm = float(np.linalg.norm(dxy))

    px_shift = (
        None
        if return_pixel_shift_px is None
        else (float(return_pixel_shift_px[0]), float(return_pixel_shift_px[1]))
    )

    reasons: list[str] = []
    if not gateway_clean:
        reasons.append("gateway_not_clean")
    if not all_actuators_disarmed:
        reasons.append("actuators_not_disarmed")
    if not grasp_succeeded:
        reasons.append("grasp_failed")
    if not lift_succeeded or slip_detected:
        reasons.append("lift_or_slip_failed")
    if config.require_full_waist_latch and grasp_aperture_class not in ("full_waist", "suction_engaged"):
        reasons.append(f"grasp_aperture_not_full_waist({grasp_aperture_class})")
    if config.require_wrist_retention and wrist_retention_passed is not True:
        reasons.append(f"wrist_retention_not_verified({wrist_retention_passed})")
    if mid_lift_surface_vacated is False:
        reasons.append("surface_not_vacated_during_lift")
    if upright is not True:
        reasons.append(f"object_not_upright({upright})")
    if disp_mm is None:
        reasons.append("independent_return_displacement_missing")
    elif disp_mm > float(config.return_tolerance_mm):
        reasons.append(
            f"return_displacement_exceeded({disp_mm:.2f}mm > {config.return_tolerance_mm:.2f}mm)"
        )

    return InPlaceBenchmarkResult(
        benchmark_id=config.benchmark_id,
        config_sha256=config.sha256,
        proof_class=proof_class,
        physical_validated=bool(physical_validated),
        passed=len(reasons) == 0,
        grasp_succeeded=bool(grasp_succeeded),
        lift_succeeded=bool(lift_succeeded),
        slip_detected=bool(slip_detected),
        grasp_latch_command=grasp_latch_command,
        grasp_aperture_class=str(grasp_aperture_class),
        wrist_retention_passed=wrist_retention_passed,
        mid_lift_surface_vacated=mid_lift_surface_vacated,
        pre_close_alignment_error_mm=pre_close_alignment_error_mm,
        corridor_margin_px=corridor_margin_px,
        return_displacement_mm=disp_mm,
        return_delta_xy_mm=delta_xy_mm,
        return_pixel_shift_px=px_shift,
        upright=upright,
        tracking_primary_rmse=tracking_primary_rmse,
        cycle_duration_s=cycle_duration_s,
        gateway_clean=bool(gateway_clean),
        all_actuators_disarmed=bool(all_actuators_disarmed),
        measurement_source=str(measurement_source),
        failure_reasons=tuple(reasons),
        extra=dict(extra or {}),
    )
