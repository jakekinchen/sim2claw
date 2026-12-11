"""Matched, reproducible sim-to-real pawn benchmark and physical A/B protocol.

Strictly segregates all four evaluation lanes so simulation metrics and
historical N=2 replay evidence are never conflated with new physical trials:
1. ``simulation_nominal`` (``ProofClass.SIMULATION_NOMINAL``)
2. ``simulation_calibrated`` (``ProofClass.SIMULATION_CALIBRATED``)
3. ``simulation_blind_plant_ab`` (``ProofClass.SIMULATION_BLIND_PLANT``)
4. ``replay_real_recording`` (``ProofClass.REPLAY_REAL_RECORDING``)

Also builds the controlled, randomized paired-block physical A/B experiment
protocol (``action_harness.physical_ab_protocol.v1``) with predeclared sample
size, power/MDE analysis, safety stop rules, gateway authorization constraints,
and non-executed command templates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from ..bench_closed_loop import DEFAULT_BENCH_CAM_CAL
from ..current_workcell import build_current_workcell_spec
from ..physical_gateway import GATEWAY_SCHEMA
from ..robot_bench import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MASS_PROFILE_INNOMAKER,
    DEFAULT_SYSID_V2_MODEL,
)
from .adapters.real_replay import SO101RealRecordingReplayAdapter
from .adapters.so101_sim import DEFAULT_PARK_POSE_DEG, SO101PawnSimAdapter
from .contracts import (
    ACTION_HARNESS_VERSION,
    AuthorityTier,
    PickPlaceTaskRequest,
    ProofClass,
    sha256_file,
    sha256_of,
    utc_now_iso,
)
from .lifecycle import ActionHarnessRunner

PAWN_BENCHMARK_CONFIG_SCHEMA = "action_harness.pawn_benchmark_config.v1"
PAWN_BENCHMARK_REPORT_SCHEMA = "action_harness.pawn_benchmark_report.v1"
PHYSICAL_AB_PROTOCOL_SCHEMA = "action_harness.physical_ab_protocol.v1"

BOARD_TOP_Z_PHYSICAL_M = 0.8091309518519795
DEFAULT_GRASP_Z_PHYSICAL_M = 0.82463

DEFAULT_PHASE8_RECEIPT = Path(
    "/Users/kelly/Developer/skill-bridge/runs/live-readonly-inspection-20261211/"
    "phase8_freeze_stall_pick_place/receipt.json"
)
DEFAULT_PHASE7_RECEIPT = Path(
    "/Users/kelly/Developer/skill-bridge/runs/live-readonly-inspection-20261211/"
    "phase7_closed_loop_pick_place/receipt.json"
)

# 6 matched pick->place pairs spanning the reachable quadrant
# x in [-0.042, +0.020], y in [0.640, 0.710], anchored on physical phase8!
DEFAULT_WORKSPACE_PAIRS: tuple[dict[str, Any], ...] = (
    {
        "pair_id": "sq0_phase8_anchor",
        "pick_xyz_m": [-0.03249, 0.69608, DEFAULT_GRASP_Z_PHYSICAL_M],
        "place_xyz_m": [-0.03200, 0.65600, DEFAULT_GRASP_Z_PHYSICAL_M],
        "notes": "Exact physical phase8 pick/place coordinates.",
    },
    {
        "pair_id": "sq1_near_left_lateral",
        "pick_xyz_m": [-0.04000, 0.68800, DEFAULT_GRASP_Z_PHYSICAL_M],
        "place_xyz_m": [-0.00800, 0.66000, DEFAULT_GRASP_Z_PHYSICAL_M],
        "notes": "Diagonal lateral transfer inside reachable left quadrant.",
    },
    {
        "pair_id": "sq2_center_forward_back",
        "pick_xyz_m": [-0.01500, 0.70200, DEFAULT_GRASP_Z_PHYSICAL_M],
        "place_xyz_m": [-0.01500, 0.65200, DEFAULT_GRASP_Z_PHYSICAL_M],
        "notes": "Radial pull-back along Y.",
    },
    {
        "pair_id": "sq3_center_push_out",
        "pick_xyz_m": [-0.02000, 0.65000, DEFAULT_GRASP_Z_PHYSICAL_M],
        "place_xyz_m": [0.01200, 0.69500, DEFAULT_GRASP_Z_PHYSICAL_M],
        "notes": "Outbound diagonal reach toward +X/+Y quadrant.",
    },
    {
        "pair_id": "sq4_right_pull_back",
        "pick_xyz_m": [0.01500, 0.70000, DEFAULT_GRASP_Z_PHYSICAL_M],
        "place_xyz_m": [0.01400, 0.65200, DEFAULT_GRASP_Z_PHYSICAL_M],
        "notes": "Right-side reachable column pull-back.",
    },
    {
        "pair_id": "sq5_cross_quadrant",
        "pick_xyz_m": [0.00800, 0.68800, DEFAULT_GRASP_Z_PHYSICAL_M],
        "place_xyz_m": [-0.02800, 0.68800, DEFAULT_GRASP_Z_PHYSICAL_M],
        "notes": "Pure lateral cross-board move matching offline unit benchmark.",
    },
)


def wilson_ci_95(
    successes: int, total: int, z: float = 1.959963984540054
) -> dict[str, Any]:
    """Compute exact Wilson score 95% confidence interval for a binomial proportion."""
    n = int(total)
    k = int(successes)
    if n <= 0:
        return {
            "successes": k,
            "total": n,
            "rate": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    if k < 0 or k > n:
        raise ValueError(f"successes ({k}) must be in [0, {n}]")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "successes": k,
        "total": n,
        "rate": round(p, 4),
        "ci95_low": round(max(0.0, center - half), 4),
        "ci95_high": round(min(1.0, center + half), 4),
    }


def summarize_numeric(values: Sequence[float]) -> dict[str, Any]:
    """Compute mean, SD, median, quartiles, and IQR for a sequence of finite floats."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(clean, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    sd = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(sd, 4),
        "median": round(float(med), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


@dataclass(frozen=True)
class PawnBenchmarkConfig:
    """Frozen, hash-addressed specification for the matched sim-to-real pawn benchmark."""

    benchmark_id: str = "so101_pawn_pick_place_matched_v1"
    board_top_z_m: float = BOARD_TOP_Z_PHYSICAL_M
    park_pose_deg: tuple[float, ...] = DEFAULT_PARK_POSE_DEG
    place_tolerance_m: float = 0.015
    lift_height_m: float = 0.086
    approach_clearance_m: float = 0.044
    stability_hold_s: float = 0.75
    max_grasp_retries: int = 1
    max_visual_servo_iters: int = 2
    visual_servo_tol_m: float = 0.0025
    start_jitter_xy_m: float = 0.002
    start_jitter_deg: float = 0.5
    workspace_pairs: tuple[Mapping[str, Any], ...] = field(
        default_factory=lambda: tuple(dict(p) for p in DEFAULT_WORKSPACE_PAIRS)
    )
    seeds: tuple[int, ...] = (0, 1)
    schema: str = PAWN_BENCHMARK_CONFIG_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != PAWN_BENCHMARK_CONFIG_SCHEMA:
            raise ValueError(
                f"Expected schema {PAWN_BENCHMARK_CONFIG_SCHEMA!r}, got {self.schema!r}"
            )
        object.__setattr__(
            self, "park_pose_deg", tuple(float(v) for v in self.park_pose_deg)
        )
        object.__setattr__(
            self, "workspace_pairs", tuple(dict(p) for p in self.workspace_pairs)
        )
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        if not self.workspace_pairs or not self.seeds:
            raise ValueError("PawnBenchmarkConfig requires non-empty workspace_pairs and seeds.")

    @property
    def n_sim_per_lane(self) -> int:
        return len(self.workspace_pairs) * len(self.seeds)

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "benchmark_id": self.benchmark_id,
            "board_top_z_m": float(self.board_top_z_m),
            "park_pose_deg": [float(v) for v in self.park_pose_deg],
            "place_tolerance_m": float(self.place_tolerance_m),
            "lift_height_m": float(self.lift_height_m),
            "approach_clearance_m": float(self.approach_clearance_m),
            "stability_hold_s": float(self.stability_hold_s),
            "max_grasp_retries": int(self.max_grasp_retries),
            "max_visual_servo_iters": int(self.max_visual_servo_iters),
            "visual_servo_tol_m": float(self.visual_servo_tol_m),
            "start_jitter_xy_m": float(self.start_jitter_xy_m),
            "start_jitter_deg": float(self.start_jitter_deg),
            "workspace_pairs": [dict(p) for p in self.workspace_pairs],
            "seeds": [int(s) for s in self.seeds],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "PawnBenchmarkConfig":
        return cls(
            schema=str(payload.get("schema", "")),
            benchmark_id=str(payload["benchmark_id"]),
            board_top_z_m=float(payload["board_top_z_m"]),
            park_pose_deg=tuple(float(v) for v in payload["park_pose_deg"]),
            place_tolerance_m=float(payload["place_tolerance_m"]),
            lift_height_m=float(payload["lift_height_m"]),
            approach_clearance_m=float(payload["approach_clearance_m"]),
            stability_hold_s=float(payload["stability_hold_s"]),
            max_grasp_retries=int(payload["max_grasp_retries"]),
            max_visual_servo_iters=int(payload["max_visual_servo_iters"]),
            visual_servo_tol_m=float(payload["visual_servo_tol_m"]),
            start_jitter_xy_m=float(payload.get("start_jitter_xy_m", 0.002)),
            start_jitter_deg=float(payload.get("start_jitter_deg", 0.5)),
            workspace_pairs=tuple(dict(p) for p in payload["workspace_pairs"]),
            seeds=tuple(int(s) for s in payload["seeds"]),
        )

    def build_task_requests(self, *, object_id: str = "pawn_target") -> list[tuple[int, PickPlaceTaskRequest]]:
        """Generate deterministic (seed, PickPlaceTaskRequest) schedule for one lane."""
        schedule: list[tuple[int, PickPlaceTaskRequest]] = []
        for seed in self.seeds:
            for pair in self.workspace_pairs:
                pair_id = str(pair["pair_id"])
                req = PickPlaceTaskRequest(
                    task_id=f"{self.benchmark_id}_{pair_id}_s{seed}",
                    object_id=object_id,
                    pick_pose_hint_m=tuple(float(v) for v in pair["pick_xyz_m"]),  # type: ignore[arg-type]
                    place_pose_target_m=tuple(float(v) for v in pair["place_xyz_m"]),  # type: ignore[arg-type]
                    approach_clearance_m=self.approach_clearance_m,
                    lift_height_m=self.lift_height_m,
                    place_tolerance_m=self.place_tolerance_m,
                    stability_hold_s=self.stability_hold_s,
                    max_grasp_retries=self.max_grasp_retries,
                    max_visual_servo_iters=self.max_visual_servo_iters,
                    visual_servo_tol_m=self.visual_servo_tol_m,
                    allow_visual_servo=True,
                    extra={"pair_id": pair_id, "seed": seed},
                )
                schedule.append((seed, req))
        return schedule


def _aggregate_lane(
    *,
    lane_id: str,
    proof_class: ProofClass,
    authority_tier: AuthorityTier,
    receipts: Sequence[Any],
    notes: str = "",
) -> dict[str, Any]:
    n = len(receipts)
    passed = sum(1 for r in receipts if r.passed)
    grasped = sum(1 for r in receipts if r.metrics.grasp_succeeded)
    lifted = sum(1 for r in receipts if r.metrics.lift_succeeded)
    slipped = sum(1 for r in receipts if r.metrics.slip_detected)
    contacts_total = sum(int(r.metrics.disallowed_contacts) for r in receipts)
    servo_attempts = sum(int(r.metrics.visual_servo_attempts) for r in receipts)
    servo_skips = sum(
        sum(1 for reason in r.metrics.visual_servo_skipped_reasons if "overhead" in reason)
        for r in receipts
    )
    failure_counts: dict[str, int] = {}
    for r in receipts:
        if r.failure_code is not None:
            failure_counts[r.failure_code] = failure_counts.get(r.failure_code, 0) + 1

    err_vals = [
        r.metrics.placement_error_mm
        for r in receipts
        if r.metrics.placement_error_mm is not None
    ]
    rmse_vals = [
        r.metrics.tracking_primary_rmse
        for r in receipts
        if r.metrics.tracking_primary_rmse is not None
    ]
    dur_vals = [r.metrics.duration_s for r in receipts]

    return {
        "lane_id": lane_id,
        "proof_class": proof_class.value,
        "authority_tier": authority_tier.value,
        "physical_validated": False,
        "notes": notes,
        "n_trials": n,
        "success_wilson_95": wilson_ci_95(passed, n),
        "grasp_rate_wilson_95": wilson_ci_95(grasped, n),
        "lift_rate_wilson_95": wilson_ci_95(lifted, n),
        "slip_rate_wilson_95": wilson_ci_95(slipped, n),
        "placement_error_mm": summarize_numeric(err_vals),
        "tracking_primary_rmse_deg": summarize_numeric(rmse_vals),
        "duration_s": summarize_numeric(dur_vals),
        "disallowed_contacts_total": contacts_total,
        "visual_servo_attempts_total": servo_attempts,
        "overhead_servo_skip_count": servo_skips,
        "overhead_servo_skip_rate": (
            None if servo_attempts == 0 else round(servo_skips / servo_attempts, 4)
        ),
        "failure_code_counts": dict(sorted(failure_counts.items())),
        "trials": [
            {
                "run_id": r.run_id,
                "task_id": r.provenance.task_id,
                "passed": r.passed,
                "failure_code": r.failure_code,
                "actuator_model_active": r.provenance.actuator_model_active,
                "actuator_model_sha256": r.provenance.actuator_model_sha256,
                "world_bundle_sha256": r.provenance.world_bundle_sha256,
                "workcell_sha256": r.provenance.workcell_sha256,
                "grasp_succeeded": r.metrics.grasp_succeeded,
                "lift_succeeded": r.metrics.lift_succeeded,
                "slip_detected": r.metrics.slip_detected,
                "placement_error_mm": r.metrics.placement_error_mm,
                "tracking_primary_rmse_deg": r.metrics.tracking_primary_rmse,
                "disallowed_contacts": r.metrics.disallowed_contacts,
                "recovery_attempts": r.metrics.recovery_attempts,
                "visual_servo_skipped_reasons": list(r.metrics.visual_servo_skipped_reasons),
            }
            for r in receipts
        ],
    }


def _compile_cached_bundle_model(workcell_path: Path | None) -> mujoco.MjModel:
    if workcell_path is not None and workcell_path.is_file():
        from .workcell_loader import load_and_verify_workcell

        _, binfo, _ = load_and_verify_workcell(workcell_path, strict_calibrated=True)
        return mujoco.MjModel.from_xml_path(str(binfo["entrypoint_path"]))
    return build_current_workcell_spec().compile()


def run_matched_pawn_benchmark(
    config: PawnBenchmarkConfig | None = None,
    *,
    nominal_workcell_path: Path | None = None,
    calibrated_workcell_path: Path | None = None,
    sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
    historical_receipt_paths: Sequence[Path] | None = None,
    out_dir: Path | None = None,
    include_replay_lane: bool = True,
) -> dict[str, Any]:
    """Execute the 4 strictly segregated benchmark lanes and emit a structured report."""
    cfg = config or PawnBenchmarkConfig()
    runner = ActionHarnessRunner()

    use_builtin_nom = nominal_workcell_path is None
    use_builtin_cal = calibrated_workcell_path is None
    nom_model = _compile_cached_bundle_model(nominal_workcell_path)
    cal_model = (
        _compile_cached_bundle_model(calibrated_workcell_path)
        if calibrated_workcell_path is not None
        else nom_model
    )
    schedule = cfg.build_task_requests(
        object_id="pawn_target" if not use_builtin_nom else "brown_pawn_a2"
    )

    # Lane 1: simulation_nominal (SysID FF OFF)
    nom_receipts = []
    for pair_idx, (seed, req) in enumerate(schedule):
        trial_seed = int(seed) * 100 + pair_idx
        ad = SO101PawnSimAdapter(
            workcell_path=nominal_workcell_path,
            plant_mode="nominal",
            use_sysid_v2=False,
            seed=trial_seed,
            start_jitter_xy_m=cfg.start_jitter_xy_m,
            start_jitter_deg=cfg.start_jitter_deg,
            use_builtin_sim2claw_workcell=use_builtin_nom,
            preloaded_model=nom_model,
        )
        nom_receipts.append(runner.run(ad, req, strict_calibrated=True))

    # Lane 2: simulation_calibrated (SysID FF ON)
    cal_receipts = []
    for pair_idx, (seed, req) in enumerate(schedule):
        trial_seed = int(seed) * 100 + pair_idx
        ad = SO101PawnSimAdapter(
            workcell_path=calibrated_workcell_path,
            plant_mode="calibrated",
            use_sysid_v2=True,
            sysid_model_path=sysid_model_path if use_builtin_cal else None,
            seed=trial_seed,
            start_jitter_xy_m=cfg.start_jitter_xy_m,
            start_jitter_deg=cfg.start_jitter_deg,
            use_builtin_sim2claw_workcell=use_builtin_cal,
            preloaded_model=cal_model,
        )
        cal_receipts.append(runner.run(ad, req, strict_calibrated=True))

    # Lane 3: simulation_blind_plant_ab — identical hidden blind physical-proxy plant,
    # comparing Arm A (nominal, FF OFF) vs Arm B (calibrated + SysID v2 FF ON).
    # Each (seed, workspace_pair) receives an independent deterministic trial_seed
    # shared strictly between paired Arm A and Arm B.
    blind_a_receipts = []
    blind_b_receipts = []
    paired_deltas: list[dict[str, Any]] = []
    for pair_idx, (seed, req) in enumerate(schedule):
        trial_seed = int(seed) * 100 + pair_idx
        ad_a = SO101PawnSimAdapter(
            workcell_path=nominal_workcell_path,
            plant_mode="blind_physical_proxy",
            use_sysid_v2=False,
            seed=trial_seed,
            start_jitter_xy_m=cfg.start_jitter_xy_m,
            start_jitter_deg=cfg.start_jitter_deg,
            use_builtin_sim2claw_workcell=use_builtin_nom,
            preloaded_model=nom_model,
        )
        ad_b = SO101PawnSimAdapter(
            workcell_path=nominal_workcell_path,
            plant_mode="blind_physical_proxy",
            use_sysid_v2=True,
            sysid_model_path=sysid_model_path,
            seed=trial_seed,
            start_jitter_xy_m=cfg.start_jitter_xy_m,
            start_jitter_deg=cfg.start_jitter_deg,
            use_builtin_sim2claw_workcell=use_builtin_nom,
            preloaded_model=nom_model,
        )
        ra = runner.run(ad_a, req, strict_calibrated=True)
        rb = runner.run(ad_b, req, strict_calibrated=True)
        blind_a_receipts.append(ra)
        blind_b_receipts.append(rb)
        rmse_a = ra.metrics.tracking_primary_rmse
        rmse_b = rb.metrics.tracking_primary_rmse
        err_a = ra.metrics.placement_error_mm
        err_b = rb.metrics.placement_error_mm
        paired_deltas.append(
            {
                "task_id": req.task_id,
                "seed": seed,
                "trial_seed": trial_seed,
                "arm_a_passed": ra.passed,
                "arm_b_passed": rb.passed,
                "rmse_delta_b_minus_a_deg": (
                    None
                    if (rmse_a is None or rmse_b is None)
                    else round(rmse_b - rmse_a, 4)
                ),
                "placement_err_delta_b_minus_a_mm": (
                    None
                    if (err_a is None or err_b is None)
                    else round(err_b - err_a, 3)
                ),
            }
        )

    # Lane 4: replay_real_recording — historical retained runs (NOT new physical trials!).
    replay_receipts = []
    if include_replay_lane:
        rec_paths = (
            list(historical_receipt_paths)
            if historical_receipt_paths is not None
            else [p for p in (DEFAULT_PHASE8_RECEIPT, DEFAULT_PHASE7_RECEIPT) if p.is_file()]
        )
        anchor_req = schedule[0][1]
        for rp in rec_paths:
            if not Path(rp).is_file():
                continue
            raw_rec = json.loads(Path(rp).read_text(encoding="utf-8"))
            n_attempts = max(1, len(raw_rec.get("attempts") or ()))
            replay_req = PickPlaceTaskRequest(
                task_id=f"{anchor_req.task_id}_replay_{Path(rp).parent.name}",
                object_id=anchor_req.object_id,
                pick_pose_hint_m=tuple(
                    float(v) for v in (raw_rec.get("final_pick_xyz_m") or anchor_req.pick_pose_hint_m)
                ),  # type: ignore[arg-type]
                place_pose_target_m=tuple(
                    float(v) for v in (raw_rec.get("place_xyz_m") or anchor_req.place_pose_target_m)
                ),  # type: ignore[arg-type]
                approach_clearance_m=anchor_req.approach_clearance_m,
                lift_height_m=anchor_req.lift_height_m,
                place_tolerance_m=anchor_req.place_tolerance_m,
                stability_hold_s=anchor_req.stability_hold_s,
                max_grasp_retries=max(anchor_req.max_grasp_retries, n_attempts - 1),
                max_visual_servo_iters=anchor_req.max_visual_servo_iters,
                visual_servo_tol_m=anchor_req.visual_servo_tol_m,
                allow_visual_servo=anchor_req.allow_visual_servo,
                extra={"source_receipt": str(Path(rp).resolve())},
            )
            rad = SO101RealRecordingReplayAdapter(
                receipt_path=Path(rp),
                compute_kinematic_pinch_fk=True,
            )
            replay_receipts.append(runner.run(rad, replay_req, strict_calibrated=True))

    lane_nominal = _aggregate_lane(
        lane_id="simulation_nominal",
        proof_class=ProofClass.SIMULATION_NOMINAL,
        authority_tier=AuthorityTier.SIMULATION,
        receipts=nom_receipts,
        notes="Nominal MuJoCo plant with SysID v2 feedforward OFF.",
    )
    lane_calibrated = _aggregate_lane(
        lane_id="simulation_calibrated",
        proof_class=ProofClass.SIMULATION_CALIBRATED,
        authority_tier=AuthorityTier.SIMULATION,
        receipts=cal_receipts,
        notes="Calibrated MuJoCo plant with SysID v2 feedforward ON.",
    )
    lane_blind_a = _aggregate_lane(
        lane_id="simulation_blind_plant_arm_a_ff_off",
        proof_class=ProofClass.SIMULATION_BLIND_PLANT,
        authority_tier=AuthorityTier.SIMULATION,
        receipts=blind_a_receipts,
        notes="Blind physical-proxy plant Arm A (SysID v2 feedforward OFF).",
    )
    lane_blind_b = _aggregate_lane(
        lane_id="simulation_blind_plant_arm_b_ff_on",
        proof_class=ProofClass.SIMULATION_BLIND_PLANT,
        authority_tier=AuthorityTier.SIMULATION,
        receipts=blind_b_receipts,
        notes="Blind physical-proxy plant Arm B (SysID v2 feedforward ON, pinned candidate_actuator_model.json).",
    )
    lane_replay = _aggregate_lane(
        lane_id="replay_real_recording",
        proof_class=ProofClass.REPLAY_REAL_RECORDING,
        authority_tier=AuthorityTier.SIMULATION,
        receipts=replay_receipts,
        notes=(
            f"Historical N={len(replay_receipts)} retained recording replay evidence only "
            "(NOT new physical trials; placement_error_mm uses encoder release-pinch FK proxy)."
        ),
    )

    b_only_wins = sum(1 for d in paired_deltas if d["arm_b_passed"] and not d["arm_a_passed"])
    a_only_wins = sum(1 for d in paired_deltas if d["arm_a_passed"] and not d["arm_b_passed"])
    both_pass = sum(1 for d in paired_deltas if d["arm_a_passed"] and d["arm_b_passed"])
    both_fail = sum(1 for d in paired_deltas if not d["arm_a_passed"] and not d["arm_b_passed"])

    report = {
        "schema": PAWN_BENCHMARK_REPORT_SCHEMA,
        "action_harness_version": ACTION_HARNESS_VERSION,
        "generated_utc": utc_now_iso(),
        "benchmark_config": cfg.to_json(),
        "benchmark_config_sha256": cfg.sha256,
        "proof_classes_segregated": True,
        "physical_validated": False,
        "epistemic_notice": (
            "All simulation lanes (simulation_nominal, simulation_calibrated, simulation_blind_plant) "
            "and historical replay evidence (replay_real_recording, historical N<=2) are strictly "
            "segregated and carry physical_validated=False. Simulation performance and blind-plant "
            "A/B deltas DO NOT infer or prove physical robot transfer lift; controlled physical "
            "trials executed exclusively through SO101PhysicalGateway are required to measure physical lift."
        ),
        "limitations": [
            "Simulation lanes do not model real wooden pawn surface friction/mass metrology, STS3215 gear backlash hysteresis, or rubber-band wrist camera creep.",
            "Blind physical-proxy plant tests feedforward robustness under hidden parametric perturbations, not real hardware transfer.",
            "Historical replay lane (phase8, phase7) is N=2 retrospective evidence with unpinned historical SysID receipt metadata and encoder release-pinch FK proxy rather than direct post-release object centroid metrology.",
            "Overhead jaw detector dropout ('overhead_jaw_not_detected' observed in phase8) remains an active perception limitation.",
        ],
        "lanes": {
            "simulation_nominal": lane_nominal,
            "simulation_calibrated": lane_calibrated,
            "simulation_blind_plant_ab": {
                "proof_class": ProofClass.SIMULATION_BLIND_PLANT.value,
                "authority_tier": AuthorityTier.SIMULATION.value,
                "physical_validated": False,
                "arm_a_nominal_ff_off": lane_blind_a,
                "arm_b_calibrated_ff_on": lane_blind_b,
                "paired_comparison_b_minus_a": {
                    "n_pairs": len(paired_deltas),
                    "both_pass": both_pass,
                    "both_fail": both_fail,
                    "arm_b_only_wins": b_only_wins,
                    "arm_a_only_wins": a_only_wins,
                    "tracking_rmse_delta_deg": summarize_numeric(
                        [
                            d["rmse_delta_b_minus_a_deg"]
                            for d in paired_deltas
                            if d["rmse_delta_b_minus_a_deg"] is not None
                        ]
                    ),
                    "placement_err_delta_mm": summarize_numeric(
                        [
                            d["placement_err_delta_b_minus_a_mm"]
                            for d in paired_deltas
                            if d["placement_err_delta_b_minus_a_mm"] is not None
                        ]
                    ),
                    "pairs": paired_deltas,
                },
            },
            "replay_real_recording": lane_replay,
        },
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "benchmark_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report


def build_controlled_physical_ab_protocol(
    *,
    config: PawnBenchmarkConfig | None = None,
    workcell_path: Path | None = None,
    workcell_sha256: str | None = None,
    sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
    cam_cal_path: Path = DEFAULT_BENCH_CAM_CAL,
    motor_cal_path: Path = DEFAULT_CALIBRATION_PATH,
    mass_profile_path: Path = DEFAULT_MASS_PROFILE_INNOMAKER,
    randomization_seed: int = 20261211,
) -> dict[str, Any]:
    """Generate the randomized paired-block controlled physical A/B protocol (NOT executed)."""
    cfg = config or PawnBenchmarkConfig()
    rng = np.random.default_rng(int(randomization_seed))

    # 5 marked board squares x 2 paired AB/BA blocks = 10 trials/arm = 20 total physical trials.
    squares = list(cfg.workspace_pairs[:5])
    blocks: list[dict[str, Any]] = []
    trial_num = 0
    for block_idx in range(2):
        order_indices = rng.permutation(len(squares)).tolist()
        for sq_i in order_indices:
            sq = squares[sq_i]
            # Balanced AB vs BA randomization within each square across the 2 blocks.
            first_is_a = bool(rng.integers(0, 2) == 0) if block_idx == 0 else None
            if block_idx == 0:
                seq = ["A_ff_off", "B_ff_on"] if first_is_a else ["B_ff_on", "A_ff_off"]
            else:
                # Counterbalance block 1 relative to block 0 for the same square.
                prev = next(
                    b for b in blocks if b["block"] == 0 and b["pair_id"] == sq["pair_id"]
                )
                seq = list(reversed(prev["arm_order"]))
            pair_trials = []
            for arm_label in seq:
                trial_num += 1
                pair_trials.append(
                    {
                        "trial_index": trial_num,
                        "arm": arm_label,
                        "use_sysid_v2": arm_label == "B_ff_on",
                        "strict_calibrated": True,
                    }
                )
            blocks.append(
                {
                    "block": block_idx,
                    "pair_id": sq["pair_id"],
                    "pick_xyz_m": sq["pick_xyz_m"],
                    "place_xyz_m": sq["place_xyz_m"],
                    "arm_order": seq,
                    "trials": pair_trials,
                }
            )

    def _safe_sha(p: Path) -> str | None:
        return sha256_file(p) if p.is_file() else None

    resolved_workcell_sha = workcell_sha256
    if resolved_workcell_sha is None and workcell_path is not None and Path(workcell_path).is_file():
        wc_json = json.loads(Path(workcell_path).read_text(encoding="utf-8"))
        resolved_workcell_sha = wc_json.get("workcell_sha256")
    resolved_cam_cal = Path(cam_cal_path)
    if not resolved_cam_cal.is_file():
        fallback_cam = Path("/Users/kelly/Developer/sim2claw/runs/sync-button/calibration/bench_cameras_v1.json")
        if fallback_cam.is_file():
            resolved_cam_cal = fallback_cam
    sysid_sha = _safe_sha(sysid_model_path)
    cam_sha = _safe_sha(resolved_cam_cal)
    motor_sha = _safe_sha(motor_cal_path)
    mass_sha = _safe_sha(mass_profile_path)

    protocol = {
        "schema": PHYSICAL_AB_PROTOCOL_SCHEMA,
        "action_harness_version": ACTION_HARNESS_VERSION,
        "generated_utc": utc_now_iso(),
        "status": "protocol_designed_not_executed",
        "executed": False,
        "physical_validated": False,
        "benchmark_config_sha256": cfg.sha256,
        "randomization_seed": int(randomization_seed),
        "design": {
            "study_type": "randomized_counterbalanced_paired_block_ab",
            "primary_comparison": {
                "treatment_a_control": {
                    "arm_id": "A_ff_off",
                    "description": "Closed-loop SO-101 pick-and-place with SysID v2 feedforward disabled (use_sysid_v2=False, strict_calibrated=True).",
                    "use_sysid_v2": False,
                },
                "treatment_b_sysid_v2": {
                    "arm_id": "B_ff_on",
                    "description": "Closed-loop SO-101 pick-and-place with pinned SysID v2 feedforward enabled (use_sysid_v2=True, strict_calibrated=True).",
                    "use_sysid_v2": True,
                    "sysid_model_path": str(sysid_model_path),
                    "sysid_model_sha256": sysid_sha,
                },
            },
            "secondary_comparison": {
                "factor": "overhead_jaw_detector_recall",
                "description": (
                    "Log overhead jaw detector hit/skip rate ('overhead_jaw_not_detected') on every "
                    "trial; optional follow-up paired block compares baseline HSV crimson threshold "
                    "against updated lighting/fiducial detector."
                ),
            },
            "sample_size": {
                "marked_squares": len(squares),
                "paired_blocks_per_square": 2,
                "trials_per_arm": len(squares) * 2,
                "total_physical_trials": len(squares) * 4,
            },
        },
        "pinned_calibrations": {
            "workcell_path": None if workcell_path is None else str(workcell_path),
            "workcell_sha256": resolved_workcell_sha,
            "sysid_actuator_model": {"path": str(sysid_model_path), "sha256": sysid_sha},
            "bench_cameras": {"path": str(resolved_cam_cal), "sha256": cam_sha},
            "motor_eeprom": {"path": str(motor_cal_path), "sha256": motor_sha},
            "mass_profile": {"path": str(mass_profile_path), "sha256": mass_sha},
        },
        "statistical_plan": {
            "alpha_two_sided": 0.05,
            "target_power": 0.80,
            "continuous_endpoints": {
                "metrics": ["arm5_rmse_deg", "post_release_pawn_placement_error_mm"],
                "test": "two_sided_paired_t_test_and_wilcoxon_signed_rank",
                "degrees_of_freedom": len(squares) * 2 - 1,
                "minimum_detectable_effect_cohens_dz": 1.0,
                "interpretation": (
                    "With N=10 paired trials per arm (df=9, alpha=0.05, power=0.80), a paired t-test "
                    "detects standardized paired effect sizes d_z >= 1.00 (e.g. >= 0.50 deg RMSE "
                    "reduction when paired SD <= 0.50 deg, or >= 4.0 mm placement improvement when "
                    "paired SD <= 4.0 mm)."
                ),
            },
            "binary_endpoint": {
                "metric": "pick_and_place_success_within_15mm_upright",
                "test": "exact_mcnemar_test_plus_wilson_95_ci",
                "minimum_detectable_discordant_lift": (
                    "Exact McNemar at N=10 pairs reaches 80% power only for large discordant lift "
                    "(>= 7/0 or ~65-70 percentage-point lift); treat binary success lift as secondary "
                    "unless expanded to N>=25 pairs/arm, and always report exact Wilson 95% CIs."
                ),
            },
        },
        "gateway_and_authorization_requirements": {
            "sole_physical_gateway_schema": GATEWAY_SCHEMA,
            "requires_physical_execution_authorization": True,
            "simulation_certificates_rejected": True,
            "required_checks": [
                "SO101PhysicalGateway exclusive serial lock and pre-run passive torque-off readback.",
                "Valid non-expired PhysicalExecutionAuthorization with operator_ready=True and exact allowed_workcell_sha256.",
                "All 3 cameras verified streaming BEFORE torque enable through post-release torque-off verification.",
                "Strict fail-closed calibration SHA-256 verification (strict_calibrated=True) before arming.",
            ],
        },
        "operator_readiness_checklist": [
            "Independent hardware power cutoff switch within immediate operator reach and tested.",
            "Hands, loose cables, and non-target chess pieces clear of arm sweep and release corridor.",
            "Verify passive read-only inspection reports all 6 servos torque=0 and expected park pose.",
            "Verify overhead (C922), side (833), and wrist (312) cameras are streaming cleanly.",
            "Place target wooden pawn upright on the marked square center template before each trial; measure post-release pawn base offset with ruler/overhead calibration after torque-off.",
        ],
        "safety_stop_rules": [
            "Immediate abort and torque-off on any SO101PhysicalGateway tracking, excursion, stall, or SyncRoute fault.",
            "Immediate abort if any camera stream stops mid-run or post-run passive readback reports any servo torque != 0.",
            "Pause protocol and inspect hardware if any servo temperature >= 55 C, bus voltage < 11.2 V, or 2 consecutive trials fail grasp/slip.",
            "Zero physical retries beyond request.max_grasp_retries=1 per trial; record any human intervention explicitly as human_intervention=True (automatic trial failure).",
        ],
        "randomized_block_schedule": blocks,
        "non_executed_command_templates": {
            "executed": False,
            "warning": "TEMPLATES ONLY — DO NOT RUN WITHOUT OPERATOR AT SUPPLY CUTOFF AND EXPLICIT PHYSICAL AUTHORIZATION.",
            "preflight_readonly": "uv run --locked python -m sim2claw.robot_bench observe --out runs/ab_pilot/preflight_readonly",
            "treatment_a_template": (
                "uv run --locked python -c '"
                "import json; from pathlib import Path; "
                "from sim2claw.action_harness.adapters.so101_physical import SO101PhysicalBenchAdapter; "
                "from sim2claw.action_harness.contracts import PhysicalExecutionAuthorization, PickPlaceTaskRequest; "
                "from sim2claw.action_harness.lifecycle import ActionHarnessRunner; "
                "auth = PhysicalExecutionAuthorization.from_json(json.loads(Path(\"runs/ab_pilot/physical_auth.json\").read_text())); "
                "ad = SO101PhysicalBenchAdapter(out_dir=Path(\"runs/ab_pilot/trial_01_A_ff_off\"), "
                f"workcell_path=Path({str(workcell_path)!r}), "
                f"cam_cal_path=Path({str(resolved_cam_cal)!r}), use_sysid_v2=False); "
                "req = PickPlaceTaskRequest(task_id=\"ab_trial_01_A\", object_id=\"pawn_target\", "
                "pick_pose_hint_m=(-0.03249, 0.69608, 0.82463), place_pose_target_m=(-0.03200, 0.65600, 0.82463)); "
                "ActionHarnessRunner().run(ad, req, strict_calibrated=True, physical_auth=auth)"
                "'"
            ),
            "treatment_b_template": (
                "uv run --locked python -c '"
                "import json; from pathlib import Path; "
                "from sim2claw.action_harness.adapters.so101_physical import SO101PhysicalBenchAdapter; "
                "from sim2claw.action_harness.contracts import PhysicalExecutionAuthorization, PickPlaceTaskRequest; "
                "from sim2claw.action_harness.lifecycle import ActionHarnessRunner; "
                "auth = PhysicalExecutionAuthorization.from_json(json.loads(Path(\"runs/ab_pilot/physical_auth.json\").read_text())); "
                "ad = SO101PhysicalBenchAdapter(out_dir=Path(\"runs/ab_pilot/trial_02_B_ff_on\"), "
                f"workcell_path=Path({str(workcell_path)!r}), "
                f"cam_cal_path=Path({str(resolved_cam_cal)!r}), "
                f"sysid_model_path=Path({str(sysid_model_path)!r}), use_sysid_v2=True); "
                "req = PickPlaceTaskRequest(task_id=\"ab_trial_02_B\", object_id=\"pawn_target\", "
                "pick_pose_hint_m=(-0.03249, 0.69608, 0.82463), place_pose_target_m=(-0.03200, 0.65600, 0.82463)); "
                "ActionHarnessRunner().run(ad, req, strict_calibrated=True, physical_auth=auth)"
                "'"
            ),
        },
    }
    protocol["protocol_sha256"] = sha256_of(
        {k: v for k, v in protocol.items() if k not in ("generated_utc", "protocol_sha256")}
    )
    return protocol
