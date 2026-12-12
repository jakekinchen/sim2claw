"""Auditable physical A/B comparison runner for SO-101 chess pawn pick-and-place.

Executes authorized single trials strictly through:
    ``SO101PhysicalBenchAdapter`` -> ``ActionHarnessRunner`` -> ``LiveSession`` -> ``SO101PhysicalGateway``

Key invariants:
- Never fabricates ``PhysicalExecutionAuthorization`` or ``operator_ready``.
- Verifies all pinned calibration SHA-256 digests, workcell freshness, passive
  all-six-torque-off servo health (voltage >= 11.2 V, temp < 55 C, zero packet/device
  errors), and 3-camera streaming before arming.
- Preserves existing evidence untouched; writes all trial outputs under a dedicated
  timestamped study directory.
- Evaluates independent dual-camera stereo placement metrology (never relying solely
  on encoder FK proxy) and supports recording optional operator ruler metrology.
- Strictly separates newly collected ``physical_robot_bench`` trials from simulation
  or historical replay data.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from ..bench_closed_loop import (
    DEFAULT_BENCH_CAM_CAL,
    BenchCameraCalibration,
    ensure_live_camera_helper_env,
)
from ..physical_gateway import GATEWAY_SCHEMA
from ..robot_bench import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MASS_PROFILE_INNOMAKER,
    DEFAULT_SYSID_V2_MODEL,
    observe_workcell,
)
from .adapters.so101_physical import (
    SO101PhysicalBenchAdapter,
    read_servo_health_readonly,
)
from .benchmark import (
    PHYSICAL_AB_PROTOCOL_SCHEMA,
    build_controlled_physical_ab_protocol,
    summarize_numeric,
    wilson_ci_95,
)
from .contracts import (
    ACTION_HARNESS_VERSION,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    PrerequisiteError,
    ProofClass,
    canonical_json_bytes,
    sha256_file,
    sha256_of,
)
from .in_place_benchmark import (
    InPlaceBenchmarkConfig,
    InPlaceBenchmarkResult,
    build_in_place_task_request,
    evaluate_in_place_benchmark,
)
from .lifecycle import ActionHarnessRunner

PHYSICAL_AB_TRIAL_SCHEMA = "action_harness.physical_ab_trial.v1"
PHYSICAL_AB_SUMMARY_SCHEMA = "action_harness.physical_ab_summary.v1"

# Five real wooden chessboard square-center moves verified at 20 Hz through SyncRoute
# for BOTH Arm A (FF OFF) and Arm B (SysID v2 FF ON) with zero phantom/table clearance violations.
SYNC_VERIFIED_CHESSBOARD_PAIRS: tuple[tuple[str, tuple[float, float], tuple[float, float], str], ...] = (
    (
        "sq0_c1_to_c2",
        (-0.03249, 0.69608),
        (-0.03200, 0.65600),
        "Front-row dark square c1 (3rd from left, phase8 anchor) -> 2nd-row light square c2 (40 mm)",
    ),
    (
        "sq1_c2_to_c1",
        (-0.03200, 0.65600),
        (-0.03249, 0.69608),
        "2nd-row light square c2 -> front-row dark square c1 (40 mm reverse pull-back)",
    ),
    (
        "sq2_a1_to_c1",
        (0.03200, 0.65200),
        (-0.03249, 0.69608),
        "Front-left dark corner square a1 (above AprilTag) -> front-row dark square c1 (78 mm lateral)",
    ),
    (
        "sq3_c1_to_a1",
        (-0.03249, 0.69608),
        (0.03200, 0.65200),
        "Front-row dark square c1 -> front-left dark corner square a1 (78 mm lateral reverse)",
    ),
    (
        "sq4_a1_to_c2",
        (0.03200, 0.65200),
        (-0.03200, 0.65600),
        "Front-left dark corner square a1 -> 2nd-row light square c2 (64 mm cross-board carry)",
    ),
)


def build_sync_verified_physical_ab_protocol(
    *,
    workcell_path: Path,
    cam_cal_path: Path = DEFAULT_BENCH_CAM_CAL,
    sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
    motor_cal_path: Path = DEFAULT_CALIBRATION_PATH,
    mass_profile_path: Path = DEFAULT_MASS_PROFILE_INNOMAKER,
    randomization_seed: int = 20261211,
    grasp_z_m: float = 0.82463,
    n_blocks: int = 2,
) -> dict[str, Any]:
    """Build the SyncRoute-verified 5-square-pair counterbalanced physical A/B protocol."""
    base = build_controlled_physical_ab_protocol(
        randomization_seed=randomization_seed,
        workcell_path=workcell_path,
        sysid_model_path=sysid_model_path,
        cam_cal_path=cam_cal_path,
        motor_cal_path=motor_cal_path,
        mass_profile_path=mass_profile_path,
    )
    rng = np.random.default_rng(int(randomization_seed))
    blocks: list[dict[str, Any]] = []
    trial_idx = 0
    first_block_orders: dict[str, tuple[str, str]] = {}
    for block_idx in range(n_blocks):
        perm = rng.permutation(len(SYNC_VERIFIED_CHESSBOARD_PAIRS)).tolist()
        for sq_i in perm:
            pair_id, pick_xy, place_xy, desc = SYNC_VERIFIED_CHESSBOARD_PAIRS[sq_i]
            if block_idx == 0:
                order = ("A_ff_off", "B_ff_on") if int(rng.integers(0, 2)) == 0 else ("B_ff_on", "A_ff_off")
                first_block_orders[pair_id] = order
            else:
                first = first_block_orders[pair_id]
                order = (first[1], first[0]) if block_idx % 2 == 1 else first
            trials = []
            for arm in order:
                trial_idx += 1
                trials.append(
                    {
                        "trial_index": trial_idx,
                        "arm": arm,
                        "use_sysid_v2": arm == "B_ff_on",
                        "strict_calibrated": True,
                    }
                )
            blocks.append(
                {
                    "block": block_idx,
                    "pair_id": pair_id,
                    "square_description": desc,
                    "pick_xyz_m": [float(pick_xy[0]), float(pick_xy[1]), float(grasp_z_m)],
                    "place_xyz_m": [float(place_xy[0]), float(place_xy[1]), float(grasp_z_m)],
                    "arm_order": list(order),
                    "trials": trials,
                }
            )
    base["randomized_block_schedule"] = blocks
    base["design"]["sample_size"] = {
        "marked_squares": len(SYNC_VERIFIED_CHESSBOARD_PAIRS),
        "paired_blocks_per_square": int(n_blocks),
        "trials_per_arm": len(SYNC_VERIFIED_CHESSBOARD_PAIRS) * int(n_blocks),
        "total_physical_trials": 2 * len(SYNC_VERIFIED_CHESSBOARD_PAIRS) * int(n_blocks),
    }
    base["sync_route_20hz_verified_both_arms"] = True
    base["protocol_sha256"] = sha256_of(
        {k: v for k, v in base.items() if k not in ("generated_utc", "protocol_sha256")}
    )
    return base


def find_scheduled_trial(
    protocol: Mapping[str, Any], trial_index: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    for blk in protocol["randomized_block_schedule"]:
        for tr in blk["trials"]:
            if int(tr["trial_index"]) == int(trial_index):
                return dict(blk), dict(tr)
    raise ValueError(f"trial_index={trial_index} not found in protocol schedule.")


# Minimal self-resetting matched like-for-like A/B corridor along column `c` (`c1 <-> c2`),
# strictly clear of the left alcove wall (x = -32 mm << max_safe_x_m = +20 mm, avoiding column 1
# where the protruding wrist camera contacts the wall). Verified at 100% of 20 Hz SyncRoute ticks
# for BOTH Arm A (FF OFF) and Arm B (SysID v2 FF ON) at 24-26% jaw opening, matching proven phase8.
MINIMAL_MATCHED_CORRIDOR_PAIRS: tuple[tuple[str, tuple[float, float], tuple[float, float], str], ...] = (
    (
        "p0_c1_to_c2",
        (-0.03200, 0.69650),
        (-0.03200, 0.65600),
        "Front-row dark square c1 (-32.0, 696.5 mm, phase8 anchor) -> 2nd-rank light square c2 (-32.0, 656.0 mm), 40.5 mm push",
    ),
    (
        "p1_c2_to_c1",
        (-0.03200, 0.65600),
        (-0.03200, 0.69650),
        "2nd-rank light square c2 (-32.0, 656.0 mm) -> front-row dark square c1 (-32.0, 696.5 mm), 40.5 mm return",
    ),
)


def build_minimal_matched_ab_pilot_protocol(
    *,
    workcell_path: Path,
    cam_cal_path: Path = DEFAULT_BENCH_CAM_CAL,
    sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
    motor_cal_path: Path = DEFAULT_CALIBRATION_PATH,
    mass_profile_path: Path = DEFAULT_MASS_PROFILE_INNOMAKER,
    grasp_z_m: float = 0.82463,
    n_cycles: int = 1,
) -> dict[str, Any]:
    """Build the smallest safe BAAB-counterbalanced self-resetting matched A/B pilot (4*n_cycles trials).

    Starting with one pawn on ``a1_front (+32, 686 mm)``:
      Trial 1: a1_front -> a1       | Arm B (FF ON)  -> pawn lands on a1
      Trial 2: a1       -> a1_front | Arm A (FF OFF) -> pawn returns to a1_front
      Trial 3: a1_front -> a1       | Arm A (FF OFF) -> pawn lands on a1
      Trial 4: a1       -> a1_front | Arm B (FF ON)  -> pawn returns to a1_front

    Yields two exact like-for-like matched pairs (same start, target, direction, route)
    with BAAB order counterbalancing and zero manual resets between successful trials.
    """
    base = build_controlled_physical_ab_protocol(
        randomization_seed=20261211,
        workcell_path=workcell_path,
        sysid_model_path=sysid_model_path,
        cam_cal_path=cam_cal_path,
        motor_cal_path=motor_cal_path,
        mass_profile_path=mass_profile_path,
    )
    pair0 = MINIMAL_MATCHED_CORRIDOR_PAIRS[0]
    pair1 = MINIMAL_MATCHED_CORRIDOR_PAIRS[1]
    blocks: list[dict[str, Any]] = []
    trial_idx = 0
    for cyc in range(int(n_cycles)):
        # Order within each 4-trial BAAB self-resetting cycle:
        #   t+1: pair0 B_ff_on, t+2: pair1 A_ff_off, t+3: pair0 A_ff_off, t+4: pair1 B_ff_on
        t1 = trial_idx + 1
        t2 = trial_idx + 2
        t3 = trial_idx + 3
        t4 = trial_idx + 4
        trial_idx += 4
        blocks.append(
            {
                "block": cyc,
                "pair_id": pair0[0],
                "square_description": pair0[3],
                "pick_xyz_m": [float(pair0[1][0]), float(pair0[1][1]), float(grasp_z_m)],
                "place_xyz_m": [float(pair0[2][0]), float(pair0[2][1]), float(grasp_z_m)],
                "arm_order": ["B_ff_on", "A_ff_off"],
                "trials": [
                    {"trial_index": t1, "arm": "B_ff_on", "use_sysid_v2": True, "strict_calibrated": True},
                    {"trial_index": t3, "arm": "A_ff_off", "use_sysid_v2": False, "strict_calibrated": True},
                ],
            }
        )
        blocks.append(
            {
                "block": cyc,
                "pair_id": pair1[0],
                "square_description": pair1[3],
                "pick_xyz_m": [float(pair1[1][0]), float(pair1[1][1]), float(grasp_z_m)],
                "place_xyz_m": [float(pair1[2][0]), float(pair1[2][1]), float(grasp_z_m)],
                "arm_order": ["A_ff_off", "B_ff_on"],
                "trials": [
                    {"trial_index": t2, "arm": "A_ff_off", "use_sysid_v2": False, "strict_calibrated": True},
                    {"trial_index": t4, "arm": "B_ff_on", "use_sysid_v2": True, "strict_calibrated": True},
                ],
            }
        )
    base["randomized_block_schedule"] = blocks
    base["design"]["pilot_mode"] = "minimal_baab_self_resetting_corridor"
    base["design"]["sample_size"] = {
        "marked_squares": len(MINIMAL_MATCHED_CORRIDOR_PAIRS),
        "paired_blocks_per_square": int(n_cycles),
        "trials_per_arm": len(MINIMAL_MATCHED_CORRIDOR_PAIRS) * int(n_cycles),
        "total_physical_trials": 2 * len(MINIMAL_MATCHED_CORRIDOR_PAIRS) * int(n_cycles),
    }
    base["sync_route_20hz_verified_both_arms"] = True
    base["protocol_sha256"] = sha256_of(
        {k: v for k, v in base.items() if k not in ("generated_utc", "protocol_sha256")}
    )
    return base


def run_single_physical_ab_trial(
    *,
    protocol_path: Path,
    study_dir: Path,
    trial_index: int,
    physical_auth: PhysicalExecutionAuthorization,
    open_grip_pct: float = 26.0,
    allow_visual_servo: bool = False,
    apply_pre_trial_localization: bool | None = None,
    visual_servo_cams: Sequence[str] = ("logitech_overhead", "innomaker_833"),
    enable_retry_retrack: bool = True,
    max_visual_servo_iters: int = 2,
    max_grasp_retries: int = 1,
    place_tolerance_m: float = 0.015,
    stability_hold_s: float = 1.2,
    operator_note: str | None = None,
    human_intervention: bool = False,
    operator_ruler_error_mm: float | None = None,
) -> dict[str, Any]:
    """Execute one authorized physical A/B trial strictly via SO101PhysicalGateway."""
    ensure_live_camera_helper_env()
    proto = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    if proto.get("schema") != PHYSICAL_AB_PROTOCOL_SCHEMA:
        raise PrerequisiteError(f"Unexpected protocol schema: {proto.get('schema')!r}")

    block, trial_spec = find_scheduled_trial(proto, trial_index)
    pins = proto["pinned_calibrations"]
    workcell_path = Path(pins["workcell_path"])
    cam_cal_path = Path(pins["bench_cameras"]["path"])
    motor_cal_path = Path(pins["motor_eeprom"]["path"])
    mass_profile_path = Path(pins["mass_profile"]["path"])
    sysid_model_path = Path(pins["sysid_actuator_model"]["path"])

    expected_shas = {
        "bench_cameras": str(pins["bench_cameras"]["sha256"]),
        "motor_eeprom": str(pins["motor_eeprom"]["sha256"]),
        "mass_profile": str(pins["mass_profile"]["sha256"]),
        "actuator_model_v2": str(pins["sysid_actuator_model"]["sha256"]),
    }

    arm = str(trial_spec["arm"])
    use_sysid_v2 = bool(trial_spec["use_sysid_v2"])
    pair_id = str(block["pair_id"])
    block_idx = int(block["block"])
    trial_dir = Path(study_dir) / f"trial_{trial_index:02d}_b{block_idx}_{pair_id}_{arm}"
    if trial_dir.exists() and (trial_dir / "physical_ab_trial.json").exists():
        raise PrerequisiteError(
            f"Refusing to overwrite existing completed physical trial directory: {trial_dir}"
        )
    trial_dir.mkdir(parents=True, exist_ok=True)

    adapter = SO101PhysicalBenchAdapter(
        out_dir=trial_dir,
        workcell_path=workcell_path,
        use_sysid_v2=use_sysid_v2,
        sysid_model_path=sysid_model_path,
        cam_cal_path=cam_cal_path,
        motor_cal_path=motor_cal_path,
        mass_profile_path=mass_profile_path,
        expected_calibration_sha256s=expected_shas,
        open_grip_pct=float(open_grip_pct),
        visual_servo_cams=tuple(visual_servo_cams),
        apply_pre_trial_localization=apply_pre_trial_localization,
        enable_retry_retrack=bool(enable_retry_retrack),
        controller_id=(
            "so101_closed_loop_pinch_sysid_v2_on"
            if use_sysid_v2
            else "so101_closed_loop_pinch_ff_off"
        ),
    )
    req = PickPlaceTaskRequest(
        task_id=f"phys_ab_t{trial_index:02d}_b{block_idx}_{pair_id}_{arm}",
        object_id="pawn_target",
        pick_pose_hint_m=tuple(float(v) for v in block["pick_xyz_m"]),  # type: ignore[arg-type]
        place_pose_target_m=tuple(float(v) for v in block["place_xyz_m"]),  # type: ignore[arg-type]
        approach_clearance_m=0.044,
        lift_height_m=0.086,
        place_tolerance_m=float(place_tolerance_m),
        stability_hold_s=float(stability_hold_s),
        max_grasp_retries=int(max_grasp_retries),
        allow_visual_servo=bool(allow_visual_servo),
        max_visual_servo_iters=int(max_visual_servo_iters),
        extra={
            "protocol_sha256": proto["protocol_sha256"],
            "block": block_idx,
            "pair_id": pair_id,
            "arm": arm,
            "trial_index": int(trial_index),
            "open_grip_pct": float(open_grip_pct),
            "allow_visual_servo": bool(allow_visual_servo),
            "apply_pre_trial_localization": apply_pre_trial_localization,
        },
    )

    runner = ActionHarnessRunner()
    receipt = runner.run(
        adapter,
        req,
        out_dir=trial_dir,
        strict_calibrated=True,
        physical_auth=physical_auth,
        emit_failure_feedback=True,
    )

    live_rec = (adapter._session.receipt if adapter._session is not None else None) or {}
    metro = adapter._independent_metrology or {}
    post_health = adapter._post_servo_health or {}
    pre_health = adapter._pre_servo_health or {}

    # Honest physical pass definition combining gateway safety + grasp/lift + independent metrology:
    # Encoder FK proxy alone NEVER proves physical placement when independent vision shows miss/tip!
    ind_err_mm = metro.get("placement_error_mm")
    ind_upright = metro.get("upright")
    ind_moved = bool(metro.get("moved_detected", False))
    effective_err_mm = (
        float(operator_ruler_error_mm)
        if operator_ruler_error_mm is not None
        else (None if ind_err_mm is None else float(ind_err_mm))
    )
    effective_source = (
        "operator_ruler_direct"
        if operator_ruler_error_mm is not None
        else (
            "independent_stereo_vision"
            if ind_err_mm is not None
            else "unmeasured_no_moved_pawn_detected"
        )
    )

    all_six_torque_off_verified = bool(
        (live_rec.get("after_passive") or {}).get("all_six_torque_off", False)
        and post_health.get("all_six_torque_off", False)
    )
    gateway_clean = bool(live_rec.get("passed", False)) and not adapter._faulted
    independent_pass = bool(
        gateway_clean
        and all_six_torque_off_verified
        and not human_intervention
        and receipt.metrics.grasp_succeeded
        and receipt.metrics.lift_succeeded
        and not receipt.metrics.slip_detected
        and ind_moved
        and (ind_upright is True)
        and effective_err_mm is not None
        and effective_err_mm <= (float(place_tolerance_m) * 1000.0)
    )

    failure_reasons: list[str] = []
    if not gateway_clean:
        failure_reasons.append(f"gateway_or_session_fault:{live_rec.get('errors')}")
    if not all_six_torque_off_verified:
        failure_reasons.append("post_run_torque_off_not_verified")
    if human_intervention:
        failure_reasons.append("human_intervention")
    if not receipt.metrics.grasp_succeeded:
        failure_reasons.append("grasp_failed")
    elif not receipt.metrics.lift_succeeded or receipt.metrics.slip_detected:
        failure_reasons.append("object_slip_or_lift_failed")
    elif not ind_moved:
        failure_reasons.append("independent_vision_no_pawn_displacement")
    elif ind_upright is not True:
        failure_reasons.append(f"independent_vision_not_upright(height_mm={metro.get('end_height_mm')})")
    elif effective_err_mm is None or effective_err_mm > float(place_tolerance_m) * 1000.0:
        failure_reasons.append(
            f"independent_placement_out_of_tolerance({effective_err_mm} mm > {place_tolerance_m*1000:.1f} mm)"
        )

    trial_record = {
        "schema": PHYSICAL_AB_TRIAL_SCHEMA,
        "proof_class": ProofClass.PHYSICAL_ROBOT_BENCH.value,
        "authority_tier": "physical",
        "physical_validated": True,
        "completed_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": proto["protocol_sha256"],
        "trial_index": int(trial_index),
        "block": block_idx,
        "pair_id": pair_id,
        "square_description": block.get("square_description"),
        "arm": arm,
        "use_sysid_v2_requested": use_sysid_v2,
        "use_sysid_v2_active": bool(live_rec.get("use_sysid_v2_active", False)),
        "sysid_model_sha256": live_rec.get("sysid_model_sha256"),
        "controller_id": live_rec.get("controller_id"),
        "controller_config_sha256": live_rec.get("controller_config_sha256"),
        "workcell_sha256": receipt.provenance.workcell_sha256,
        "gateway_schema_version": receipt.provenance.gateway_schema_version,
        "authorization_id": physical_auth.authorization_id,
        "operator_id": physical_auth.operator_id,
        "pick_target_m": list(req.pick_pose_hint_m),
        "place_target_m": list(req.place_pose_target_m),
        "passed_independent": independent_pass,
        "passed_harness_encoder_proxy": receipt.passed,
        "failure_reasons": failure_reasons,
        "human_intervention": bool(human_intervention),
        "operator_note": operator_note,
        "gateway_clean": gateway_clean,
        "all_six_torque_off_verified": all_six_torque_off_verified,
        "metrics": {
            "grasp_succeeded": receipt.metrics.grasp_succeeded,
            "lift_succeeded": receipt.metrics.lift_succeeded,
            "slip_detected": receipt.metrics.slip_detected,
            "recovery_attempts": receipt.metrics.recovery_attempts,
            "arm5_rmse_deg": receipt.metrics.tracking_primary_rmse,
            "per_joint_rmse_deg": dict(receipt.metrics.per_joint_rmse),
            "per_joint_max_abs_deg": dict(receipt.metrics.per_joint_max_abs),
            "duration_s": receipt.metrics.duration_s,
            "independent_placement_error_mm": effective_err_mm,
            "independent_placement_source": effective_source,
            "independent_stereo_displacement_mm": metro.get("displacement_mm"),
            "independent_stereo_height_mm": metro.get("end_height_mm"),
            "independent_stereo_upright": ind_upright,
            "independent_start_offset_mm": metro.get("start_offset_from_pick_target_mm"),
            "encoder_release_pinch_fk_proxy_mm": receipt.metrics.placement_error_mm,
            "visual_servo_probes": receipt.metrics.visual_servo_attempts,
            "visual_servo_skipped_reasons": list(receipt.metrics.visual_servo_skipped_reasons),
            "overhead_jaw_detected": (
                receipt.metrics.visual_servo_attempts > 0
                and "overhead_jaw_not_detected" not in receipt.metrics.visual_servo_skipped_reasons
            ),
        },
        "servo_health": {
            "before_min_voltage_v": pre_health.get("min_voltage_v"),
            "before_max_temp_c": pre_health.get("max_temp_c"),
            "after_min_voltage_v": post_health.get("min_voltage_v"),
            "after_max_temp_c": post_health.get("max_temp_c"),
            "after_health_ok": post_health.get("health_ok"),
            "after_violations": post_health.get("violations", []),
        },
        "artifacts": {
            "trial_dir": str(trial_dir.resolve()),
            "action_run_receipt": str((trial_dir / "receipt.json").resolve()),
            "live_session_receipt": str((trial_dir / "live_session" / "receipt.json").resolve()),
            "telemetry_jsonl": str((trial_dir / "live_session" / "telemetry.jsonl").resolve()),
            "camera_bundle": live_rec.get("camera_bundle"),
            "timeline_image": live_rec.get("timeline_image"),
            "independent_metrology_json": str((trial_dir / "independent_metrology.json").resolve()),
            "independent_metrology_proof": str((trial_dir / "independent_metrology_proof.jpg").resolve()),
            "alignment_decisions_json": str((trial_dir / "alignment_decisions.json").resolve()),
            "post_grasp_verification_json": str((trial_dir / "post_grasp_verification.json").resolve()),
        },
    }
    (trial_dir / "physical_ab_trial.json").write_text(
        canonical_json_bytes(trial_record).decode("utf-8") + "\n", encoding="utf-8"
    )
    return trial_record


def summarize_physical_ab_study(
    study_dir: Path, *, protocol_path: Path | None = None
) -> dict[str, Any]:
    """Aggregate ONLY newly executed physical_robot_bench trials under study_dir."""
    study_dir = Path(study_dir)
    trial_files = sorted(study_dir.glob("trial_*/physical_ab_trial.json"))
    records: list[dict[str, Any]] = []
    for tf in trial_files:
        rec = json.loads(tf.read_text(encoding="utf-8"))
        if rec.get("proof_class") != ProofClass.PHYSICAL_ROBOT_BENCH.value or not rec.get("physical_validated"):
            raise ValueError(f"Non-physical trial record found inside physical study dir: {tf}")
        records.append(rec)

    arm_a = [r for r in records if r["arm"] == "A_ff_off"]
    arm_b = [r for r in records if r["arm"] == "B_ff_on"]

    def _summarize_arm(items: Sequence[Mapping[str, Any]], arm_id: str) -> dict[str, Any]:
        n = len(items)
        succ = sum(1 for r in items if r["passed_independent"])
        grasp = sum(1 for r in items if r["metrics"]["grasp_succeeded"])
        lift = sum(1 for r in items if r["metrics"]["lift_succeeded"])
        slip = sum(1 for r in items if r["metrics"]["slip_detected"])
        ov_hits = sum(1 for r in items if r["metrics"]["overhead_jaw_detected"])
        rmses = [float(r["metrics"]["arm5_rmse_deg"]) for r in items if r["metrics"]["arm5_rmse_deg"] is not None]
        errs = [
            float(r["metrics"]["independent_placement_error_mm"])
            for r in items
            if r["metrics"]["independent_placement_error_mm"] is not None
        ]
        durs = [float(r["metrics"]["duration_s"]) for r in items if r["metrics"]["duration_s"] is not None]
        return {
            "arm_id": arm_id,
            "n_trials": n,
            "independent_success_wilson_95": wilson_ci_95(succ, n),
            "grasp_rate_wilson_95": wilson_ci_95(grasp, n),
            "lift_rate_wilson_95": wilson_ci_95(lift, n),
            "slip_rate_wilson_95": wilson_ci_95(slip, n),
            "overhead_jaw_detector_recall_wilson_95": wilson_ci_95(ov_hits, n),
            "arm5_rmse_deg": summarize_numeric(rmses),
            "independent_placement_error_mm": summarize_numeric(errs),
            "duration_s": summarize_numeric(durs),
            "all_torque_off_verified": all(bool(r["all_six_torque_off_verified"]) for r in items),
            "gateway_faults": sum(1 for r in items if not r["gateway_clean"]),
            "human_interventions": sum(1 for r in items if r["human_intervention"]),
        }

    # Match completed pairs by (block, pair_id)
    by_key: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for r in records:
        by_key.setdefault((int(r["block"]), str(r["pair_id"])), {})[str(r["arm"])] = r

    paired_rows: list[dict[str, Any]] = []
    rmse_deltas: list[float] = []
    err_deltas: list[float] = []
    both_pass = both_fail = b_only = a_only = 0
    for (blk, pid), pair in sorted(by_key.items()):
        if "A_ff_off" not in pair or "B_ff_on" not in pair:
            continue
        ra, rb = pair["A_ff_off"], pair["B_ff_on"]
        pa, pb = bool(ra["passed_independent"]), bool(rb["passed_independent"])
        if pa and pb:
            both_pass += 1
        elif not pa and not pb:
            both_fail += 1
        elif pb and not pa:
            b_only += 1
        else:
            a_only += 1
        rm_a, rm_b = ra["metrics"]["arm5_rmse_deg"], rb["metrics"]["arm5_rmse_deg"]
        d_rmse = None if (rm_a is None or rm_b is None) else round(float(rm_b) - float(rm_a), 4)
        if d_rmse is not None:
            rmse_deltas.append(d_rmse)
        er_a = ra["metrics"]["independent_placement_error_mm"]
        er_b = rb["metrics"]["independent_placement_error_mm"]
        d_err = None if (er_a is None or er_b is None) else round(float(er_b) - float(er_a), 3)
        if d_err is not None:
            err_deltas.append(d_err)
        paired_rows.append(
            {
                "block": blk,
                "pair_id": pid,
                "trial_a_index": int(ra["trial_index"]),
                "trial_b_index": int(rb["trial_index"]),
                "arm_a_passed": pa,
                "arm_b_passed": pb,
                "arm_a_rmse_deg": rm_a,
                "arm_b_rmse_deg": rm_b,
                "rmse_delta_b_minus_a_deg": d_rmse,
                "arm_a_place_err_mm": er_a,
                "arm_b_place_err_mm": er_b,
                "place_err_delta_b_minus_a_mm": d_err,
            }
        )

    def _paired_tests(deltas: Sequence[float]) -> dict[str, Any]:
        arr = np.asarray(deltas, dtype=np.float64)
        if len(arr) < 2:
            return {"n": int(len(arr)), "paired_t_p": None, "wilcoxon_p": None, "cohens_dz": None}
        sd = float(np.std(arr, ddof=1))
        dz = None if sd <= 1e-12 else round(float(np.mean(arr) / sd), 4)
        t_res = stats.ttest_1samp(arr, 0.0)
        try:
            w_res = stats.wilcoxon(arr) if np.any(np.abs(arr) > 1e-12) else None
            w_p = None if w_res is None else round(float(w_res.pvalue), 6)
        except Exception:
            w_p = None
        return {
            "n": int(len(arr)),
            "paired_t_stat": None if not math.isfinite(float(t_res.statistic)) else round(float(t_res.statistic), 4),
            "paired_t_p": None if not math.isfinite(float(t_res.pvalue)) else round(float(t_res.pvalue), 6),
            "wilcoxon_p": w_p,
            "cohens_dz": dz,
        }

    # Exact two-sided McNemar binomial p-value on discordant pairs (b_only vs a_only)
    n_disc = b_only + a_only
    mcnemar_p = (
        None
        if n_disc == 0
        else round(float(stats.binomtest(b_only, n_disc, 0.5, alternative="two-sided").pvalue), 6)
    )

    proto_sha = None
    planned_total = None
    if protocol_path is not None and Path(protocol_path).is_file():
        p = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
        proto_sha = p.get("protocol_sha256")
        planned_total = int(p["design"]["sample_size"]["total_physical_trials"])

    summary = {
        "schema": PHYSICAL_AB_SUMMARY_SCHEMA,
        "proof_class": ProofClass.PHYSICAL_ROBOT_BENCH.value,
        "authority_tier": "physical",
        "physical_validated": len(records) > 0,
        "generated_utc": datetime.now(UTC).isoformat(),
        "action_harness_version": ACTION_HARNESS_VERSION,
        "protocol_sha256": proto_sha,
        "planned_total_trials": planned_total,
        "completed_total_trials": len(records),
        "completed_pairs": len(paired_rows),
        "arms": {
            "A_ff_off": _summarize_arm(arm_a, "A_ff_off"),
            "B_ff_on": _summarize_arm(arm_b, "B_ff_on"),
        },
        "paired_comparison_b_minus_a": {
            "n_pairs": len(paired_rows),
            "both_pass": both_pass,
            "both_fail": both_fail,
            "arm_b_only_wins": b_only,
            "arm_a_only_wins": a_only,
            "exact_mcnemar_p": mcnemar_p,
            "tracking_rmse_delta_deg": summarize_numeric(rmse_deltas),
            "tracking_rmse_tests": _paired_tests(rmse_deltas),
            "independent_placement_err_delta_mm": summarize_numeric(err_deltas),
            "independent_placement_err_tests": _paired_tests(err_deltas),
            "pairs": paired_rows,
        },
        "epistemic_scope": (
            "Contains ONLY newly collected physical_robot_bench trials executed through "
            "SO101PhysicalGateway (sim2claw.so101_physical_gateway.v2) with independent "
            "dual-camera stereo placement metrology. Zero simulated or prior historical "
            "(Dec 11 phase7/phase8) runs are included."
        ),
    }
    (study_dir / "physical_ab_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_physical_in_place_benchmark(
    *,
    config: InPlaceBenchmarkConfig,
    out_dir: Path,
    workcell_path: Path,
    physical_auth: PhysicalExecutionAuthorization,
    cam_cal_path: Path = DEFAULT_BENCH_CAM_CAL,
    motor_cal_path: Path = DEFAULT_CALIBRATION_PATH,
    mass_profile_path: Path = DEFAULT_MASS_PROFILE_INNOMAKER,
    sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
    use_sysid_v2: bool = True,
    open_grip_pct: float = 18.1,
    align_jaw_to_board_y: bool = True,
    enable_wrist_ibvs: bool = True,
    require_wrist_corridor_clear: bool = True,
    apply_pre_trial_localization: bool | None = None,
    visual_servo_cams: Sequence[str] = ("logitech_overhead",),
    session_factory: Any = None,
) -> InPlaceBenchmarkResult:
    """Execute one authorized physical In-Place Pick-and-Replace Benchmark (``P -> lift -> P``).

    Routes strictly through ``SO101PhysicalBenchAdapter -> ActionHarnessRunner -> LiveSession ->
    SO101PhysicalGateway`` with auto-squared ``wrist_roll``, constant-pitch Cartesian Z,
    twin-derived tight release aperture, active closed-loop wrist IBVS, post-lift wrist retention
    verification, and independent same-square before/mid-lift/after vision metrology.
    """
    ensure_live_camera_helper_env()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if (out_path / "in_place_benchmark_result.json").exists():
        raise PrerequisiteError(
            f"Refusing to overwrite existing completed in-place benchmark directory: {out_path}"
        )

    adapter_kwargs: dict[str, Any] = {
        "out_dir": out_path,
        "workcell_path": Path(workcell_path),
        "use_sysid_v2": bool(use_sysid_v2),
        "sysid_model_path": Path(sysid_model_path),
        "cam_cal_path": Path(cam_cal_path),
        "motor_cal_path": Path(motor_cal_path),
        "mass_profile_path": Path(mass_profile_path),
        "open_grip_pct": float(open_grip_pct),
        "visual_servo_cams": tuple(visual_servo_cams),
        "apply_pre_trial_localization": apply_pre_trial_localization,
        "use_twin_grasp_spec": True,
        "use_constant_pitch_cartesian_z": True,
        "align_jaw_to_board_y": bool(align_jaw_to_board_y),
        "enable_wrist_ibvs": bool(enable_wrist_ibvs),
        "require_wrist_corridor_clear": bool(require_wrist_corridor_clear),
        "controller_id": (
            "so101_targeting_v2_in_place_sysid_v2"
            if use_sysid_v2
            else "so101_targeting_v2_in_place_ff_off"
        ),
    }
    if session_factory is not None:
        adapter_kwargs["session_factory"] = session_factory

    adapter = SO101PhysicalBenchAdapter(**adapter_kwargs)
    req = build_in_place_task_request(config)
    runner = ActionHarnessRunner()
    receipt = runner.run(
        adapter,
        req,
        out_dir=out_path,
        strict_calibrated=True,
        physical_auth=physical_auth,
        emit_failure_feedback=True,
    )

    live_rec = (adapter._session.receipt if adapter._session is not None else None) or {}
    metro = adapter._independent_metrology or {}
    post_health = adapter._post_servo_health or {}
    is_mock = bool(getattr(adapter, "_is_mock_injected", False))
    all_six_torque_off = bool(
        (live_rec.get("after_passive") or {}).get("all_six_torque_off", False)
        and (True if is_mock else post_health.get("all_six_torque_off", False))
    )
    gateway_clean = bool(live_rec.get("passed", False)) and not adapter._faulted

    start_xyz = metro.get("start_xyz_m")
    end_xyz = metro.get("end_xyz_m")
    px_shift = metro.get("return_pixel_shift_px")
    upright = metro.get("upright")
    mid_vac = metro.get("mid_lift_surface_vacated")
    meas_src = str(metro.get("method", "independent_vision_unavailable"))

    # In offline unit tests without live camera frames, allow explicit encoder-proxy fallback
    # while tagging proof_class/physical_validated honestly as non-physical!
    if is_mock and (start_xyz is None or end_xyz is None):
        start_xyz = list(config.nominal_pose_m)
        end_xyz = (
            [float(v) for v in adapter._release_pinch_xyz]
            if adapter._release_pinch_xyz is not None
            else list(config.nominal_pose_m)
        )
        upright = True if (receipt.metrics.grasp_succeeded and receipt.metrics.lift_succeeded) else False
        meas_src = "offline_mock_session_fk_proxy"

    wrist_ret = adapter._last_wrist_retention
    result = evaluate_in_place_benchmark(
        config,
        proof_class=(
            ProofClass.SIMULATION_NOMINAL if is_mock else ProofClass.PHYSICAL_ROBOT_BENCH
        ),
        physical_validated=not is_mock,
        grasp_succeeded=receipt.metrics.grasp_succeeded,
        lift_succeeded=receipt.metrics.lift_succeeded,
        slip_detected=receipt.metrics.slip_detected,
        grasp_latch_command=adapter._last_measured_grip_pct,
        grasp_aperture_class=adapter._last_grasp_aperture_class,
        before_xy_m=None if start_xyz is None else start_xyz[:2],
        after_xy_m=None if end_xyz is None else end_xyz[:2],
        return_pixel_shift_px=px_shift,
        upright=upright,
        wrist_retention_passed=None if wrist_ret is None else bool(wrist_ret.object_retained),
        mid_lift_surface_vacated=mid_vac,
        pre_close_alignment_error_mm=adapter._last_pre_close_wrist_error_mm,
        corridor_margin_px=adapter._last_wrist_corridor_margin_px,
        tracking_primary_rmse=receipt.metrics.tracking_primary_rmse,
        cycle_duration_s=receipt.metrics.duration_s,
        gateway_clean=gateway_clean,
        all_actuators_disarmed=all_six_torque_off,
        measurement_source=meas_src,
        extra={
            "align_jaw_to_board_y": bool(align_jaw_to_board_y),
            "enable_wrist_ibvs": bool(enable_wrist_ibvs),
            "use_sysid_v2": bool(use_sysid_v2),
            "cam_cal_path": str(Path(cam_cal_path).resolve()),
            "workcell_sha256": receipt.provenance.workcell_sha256,
            "gateway_schema_version": receipt.provenance.gateway_schema_version,
            "authorization_id": physical_auth.authorization_id,
            "grasp_aperture_info": adapter._last_grasp_aperture_info,
            "wrist_retention": None if wrist_ret is None else wrist_ret.to_json(),
            "pre_close_pocket_gate": (
                None
                if adapter._last_pre_close_pocket_gate is None
                else adapter._last_pre_close_pocket_gate.to_json()
            ),
            "camera_bundle": live_rec.get("camera_bundle"),
            "timeline_image": live_rec.get("timeline_image"),
        },
    )
    (out_path / "in_place_benchmark_config.json").write_text(
        canonical_json_bytes(config.to_json()).decode("utf-8") + "\n", encoding="utf-8"
    )
    (out_path / "in_place_benchmark_result.json").write_text(
        canonical_json_bytes(result.to_json()).decode("utf-8") + "\n", encoding="utf-8"
    )
    return result


__all__ = [
    "MINIMAL_MATCHED_CORRIDOR_PAIRS",
    "PHYSICAL_AB_SUMMARY_SCHEMA",
    "PHYSICAL_AB_TRIAL_SCHEMA",
    "SYNC_VERIFIED_CHESSBOARD_PAIRS",
    "build_minimal_matched_ab_pilot_protocol",
    "build_sync_verified_physical_ab_protocol",
    "find_scheduled_trial",
    "run_physical_in_place_benchmark",
    "run_single_physical_ab_trial",
    "summarize_physical_ab_study",
]
