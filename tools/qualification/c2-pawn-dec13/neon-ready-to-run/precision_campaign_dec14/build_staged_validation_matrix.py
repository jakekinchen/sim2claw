"""Build the staged physical validation matrix and frozen protocol manifest (offline only).

Reads the verified SyncRoute 4-piece-class x 64-square reachability audit plus promoted
daylight calibration FOV projections to construct a concrete, operator-ready staged
validation matrix covering:
- Stage 0: Metrology ruler/offset check + 6 randomized paired pilot blocks (development-only).
- Stage 1: Matched repeatability evaluation (randomized paired baseline vs candidate blocks;
  repeat count sized from Stage 0 pilot variance, strictly separate from coverage).
- Stage 2: Multi-piece & expanded-square coverage (pawn controls, rook, bishop, knight;
  dark & white; inner & outer adaptive-pitch squares; explicit occupied-neighbor staging).
- Stage 3: Frozen held-out routes (SHA-256 bound with frozen scorer; zero learning/tuning).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import serial

serial.Serial.open = lambda *_a, **_k: (_ for _ in ()).throw(
    AssertionError("Offline matrix generation only; serial access forbidden.")
)

import numpy as np

from sim2claw.bench_closed_loop import BenchCameraCalibration
from sim2claw.bench_placement_metrology import (
    DRAWING_ARM_REPEAT_REF_MM,
    METROLOGY_SCHEMA,
    RULER_PAWN_BASE_RADIUS_MM,
    RULER_RECORD_PROVENANCE,
    RULER_SQUARE_PITCH_FILE_MM,
    RULER_SQUARE_PITCH_RANK_MM,
    scorer_sha256,
    size_repeats_from_pilot_variance,
    summarize_camera_frame_latency,
)
from sim2claw.bench_vision_adapt import square_to_xyz_m


def _dual_camera_visible(cal: BenchCameraCalibration, sq: str) -> dict:
    xyz = square_to_xyz_m(sq, cal=cal, height_above_board_m=0.0)
    uv_ov = cal.project("logitech_overhead", xyz)
    uv_83 = cal.project("innomaker_833", xyz)
    ov_ok = bool(60.0 <= uv_ov[0] <= 1860.0 and 50.0 <= uv_ov[1] <= 1020.0)
    s8_ok = bool(360.0 <= uv_83[0] <= 1840.0 and 150.0 <= uv_83[1] <= 980.0)
    return {
        "ov_uv": [round(float(uv_ov[0]), 1), round(float(uv_ov[1]), 1)],
        "s833_uv": [round(float(uv_83[0]), 1), round(float(uv_83[1]), 1)],
        "ov_visible": ov_ok,
        "s833_visible": s8_ok,
        "dual_visible": ov_ok and s8_ok,
    }


def _randomized_paired_blocks(route_id: str, n_pairs: int, *, seed: int) -> list[dict]:
    rng = random.Random(seed)
    blocks = []
    for pair_i in range(n_pairs):
        order = ["baseline", "adaptive_v2"]
        if rng.random() < 0.5:
            order.reverse()
        blocks.append(
            {
                "block_id": f"{route_id}_pair{pair_i + 1:02d}",
                "route_id": route_id,
                "order": order,
                "paired_arms": ["baseline", "adaptive_v2"],
                "notes": "Reset/verify start square alignment before each trial; log lighting block & canonical park pose.",
            }
        )
    return blocks


def main() -> int:
    base_dir = Path("runs/qualification/c2-pawn-dec13/neon-ready-to-run")
    audit_path = base_dir / "precision_audit_dec14/fk_descent_and_reachability_audit.json"
    out_dir = base_dir / "precision_campaign_dec14"
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = BenchCameraCalibration.load(Path("runs/sync-button/calibration/bench_cameras_v1.json"))
    reach_data = json.loads(audit_path.read_text(encoding="utf-8"))
    reach = reach_data["reachability_matrix"]

    # Filter reachable squares by dual-camera FOV visibility AND classify inner vs outer adaptive-pitch
    fov_table: dict[str, dict] = {}
    reachable_and_visible: dict[str, dict[str, list[str]]] = {}
    for ptype, pinfo in reach.items():
        inner_ok, outer_ok, unreachable_or_out_of_fov = [], [], []
        for sq, sinfo in pinfo["squares"].items():
            if sq not in fov_table:
                fov_table[sq] = _dual_camera_visible(cal, sq)
            if sinfo.get("reachable") and fov_table[sq]["dual_visible"]:
                if sinfo.get("outer_adaptive_pitch"):
                    outer_ok.append(sq)
                else:
                    inner_ok.append(sq)
            else:
                unreachable_or_out_of_fov.append(sq)
        reachable_and_visible[ptype] = {
            "grasp_params": pinfo["grasp_params"],
            "inner_nominal_pitch": inner_ok,
            "outer_adaptive_pitch": outer_ok,
            "total_dual_visible_reachable": len(inner_ok) + len(outer_ok),
        }

    # Summarize true camera callback-minus-PTS latency across Runs 11-13
    latency_summary = {}
    for rname in ("live_run11_c1_to_c2", "live_run12_d2_to_d1", "live_run13_b2_to_b1"):
        rec = json.loads((base_dir / rname / "receipt.json").read_text(encoding="utf-8"))
        b = Path(rec["camera_bundle"])
        latency_summary[rname] = {
            "logitech_overhead": summarize_camera_frame_latency(b / "logitech_overhead/frames.jsonl"),
            "innomaker_833": summarize_camera_frame_latency(b / "innomaker_833/frames.jsonl"),
        }

    # Pilot variance sizing table (conditional isotropic Gaussian reference table!)
    sizing_table = [
        size_repeats_from_pilot_variance(sd_val)
        for sd_val in (0.40, 0.48, 0.52, 0.56, 0.60, 0.67, 0.85, 1.20)
    ]

    # Piece geometry provenance table
    piece_geometry_catalog = {
        "pawn": {
            "base_diameter_mm": 19.5,
            "height_mm": 35.0,
            "provenance": RULER_RECORD_PROVENANCE,
            "uncertainty_mm": 0.5,
            "grasp_notes": "Symmetric circular base; proven physically on dark C1/C2/D1/D2/B1/B2.",
        },
        "rook": {
            "base_diameter_mm": 23.0,
            "height_mm": 45.0,
            "provenance": "visually_estimated_pending_ruler_check",
            "uncertainty_mm": 2.0,
            "grasp_notes": "Symmetric crenellated top; wider base/cylinder needs adaptive open_grip_pct ~28% and lift 90 mm.",
        },
        "bishop": {
            "base_diameter_mm": 23.0,
            "height_mm": 56.0,
            "provenance": "visually_estimated_pending_ruler_check",
            "uncertainty_mm": 2.5,
            "grasp_notes": "Tall tapered miter; needs pre_grasp_clearance ~60 mm, lift 101 mm, and vertical initial retreat.",
        },
        "knight": {
            "base_diameter_mm": 24.0,
            "height_mm": 50.0,
            "provenance": "visually_estimated_pending_ruler_check",
            "uncertainty_mm": 2.5,
            "grasp_notes": "Asymmetric horse head! Must record facing orientation (N/E/S/W) and grasp lower neck/body consistently.",
        },
    }

    # Frozen held-out routes (ZERO training, bias updates, or threshold tuning allowed!)
    frozen_held_out_routes = [
        {
            "route_id": "HO_01_dark_pawn_A2_A1",
            "piece_type": "pawn",
            "color": "dark",
            "src": "A2",
            "dst": "A1",
            "occupied_neighbors": ["B1", "C2"],
            "square_tier": "inner_edge_file",
            "split": "held_out",
        },
        {
            "route_id": "HO_02_white_pawn_E2_E1",
            "piece_type": "pawn",
            "color": "light",
            "src": "E2",
            "dst": "E1",
            "occupied_neighbors": ["D1", "C2"],
            "square_tier": "inner_dark_light_contrast",
            "split": "held_out",
        },
        {
            "route_id": "HO_03_white_rook_D2_D3",
            "piece_type": "rook",
            "color": "light",
            "src": "D2",
            "dst": "D3",
            "occupied_neighbors": ["C2", "D1"],
            "square_tier": "mid_rank3",
            "split": "held_out",
        },
        {
            "route_id": "HO_04_dark_bishop_B2_C3",
            "piece_type": "bishop",
            "color": "dark",
            "src": "B2",
            "dst": "C3",
            "occupied_neighbors": ["C2", "B1"],
            "square_tier": "diagonal_tall_piece",
            "split": "held_out",
        },
        {
            "route_id": "HO_05_white_knight_E2_E3",
            "piece_type": "knight",
            "color": "light",
            "orientation": "facing_rank8",
            "src": "E2",
            "dst": "E3",
            "occupied_neighbors": ["D2", "C2"],
            "square_tier": "outer_candidate",
            "split": "held_out",
        },
        {
            "route_id": "HO_06_dark_rook_F2_F1",
            "piece_type": "rook",
            "color": "dark",
            "src": "F2",
            "dst": "F1",
            "occupied_neighbors": ["E1", "D1"],
            "square_tier": "outer_file_F",
            "split": "held_out",
        },
    ]

    staged_matrix = {
        "schema": "sim2claw.staged_physical_validation_matrix.v1",
        "proof_class": "offline_protocol_and_reachability_plan",
        "hardware_authority": False,
        "board_scale_reference": {
            "pitch_file_mm": RULER_SQUARE_PITCH_FILE_MM,
            "pitch_rank_mm": RULER_SQUARE_PITCH_RANK_MM,
            "pawn_base_radius_mm": RULER_PAWN_BASE_RADIUS_MM,
            "provenance": RULER_RECORD_PROVENANCE,
            "ruler_uncertainty_mm_8sq": 1.0,
            "note": "All placements are scored in BOTH dimensionless square fractions and ruler mm.",
        },
        "repeatability_benchmark": {
            "drawing_arm_ref_mm": DRAWING_ARM_REPEAT_REF_MM,
            "drawing_arm_repeat_mean_ref_mm": 0.72,
            "caveat": (
                "Reference within-condition radial RMS variation from Hadrien Cornier's SO-101 drawing-arm "
                "study; distinct from absolute accuracy to square center and NOT an established chess floor. "
                "Point estimates <= 0.67 mm remain exploratory until a valid 95% upper CI bound <= 0.67 mm."
            ),
        },
        "camera_latency_audit_runs_11_13": latency_summary,
        "piece_geometry_catalog": piece_geometry_catalog,
        "reachable_dual_visible_by_piece": reachable_and_visible,
        "pilot_repeat_sizing_table": sizing_table,
        "stages": {
            "stage_0_metrology_and_pilot": {
                "split": "pilot",
                "purpose": (
                    "1) Verify ruler dimensions for rook/bishop/knight and run a known-offset static "
                    "metrology check on dark & light squares. 2) Execute 6 randomized paired blocks "
                    "(baseline vs adaptive_v2) on 2 pawn control routes to measure real pilot variance "
                    "and size Stage 1 repeats (and train optional PlacementBiasEstimator on pilot data only)."
                ),
                "requires_fresh_operator_confirmation": True,
                "canonical_park_target_raw": [2061, 993, 3034, 996, 1239, 2080],
                "routes": [
                    {
                        "route_id": "P0_dark_pawn_C2_C1",
                        "piece_type": "pawn",
                        "color": "dark",
                        "src": "C2",
                        "dst": "C1",
                        "occupied_neighbors": ["D1", "B1"],
                        "paired_blocks": _randomized_paired_blocks("P0_dark_pawn_C2_C1", 6, seed=101),
                    },
                    {
                        "route_id": "P1_dark_pawn_D1_D2",
                        "piece_type": "pawn",
                        "color": "dark",
                        "src": "D1",
                        "dst": "D2",
                        "occupied_neighbors": ["C2", "B1"],
                        "paired_blocks": _randomized_paired_blocks("P1_dark_pawn_D1_D2", 6, seed=102),
                    },
                ],
                "promotion_and_stop_gates": {
                    "min_observation_coverage": 0.90,
                    "min_grasp_success_rate": 0.90,
                    "max_collateral_neighbor_shift_mm": 2.0,
                    "max_park_release_offset_counts": 6,
                    "sizing_rule": (
                        "Compute pilot within-condition radial SD & block-bootstrap 95% CI. If pilot SD >= 0.67 mm, "
                        "do NOT burn 60 repeats trying to prove <= 0.67 mm — diagnose remaining variance source first!"
                    ),
                },
            },
            "stage_1_matched_repeatability": {
                "split": "evaluation_matched_repeats",
                "purpose": (
                    "Matched within-condition repeatability comparison (unchanged baseline vs adaptive_v2 "
                    "stateless vs adaptive_v2 + frozen Stage-0 bias compensator, tested one change at a time) "
                    "on repeated same-condition placements, strictly separate from Stage 2 coverage."
                ),
                "requires_fresh_operator_confirmation": True,
                "sizing_source": "Sized dynamically from Stage 0 pilot radial SD (default 10 paired blocks = 20 trials/cell if pilot SD <= 0.52 mm).",
                "cells": [
                    {"cell_id": "R1_dark_pawn_C2_C1", "piece_type": "pawn", "color": "dark", "src": "C2", "dst": "C1", "occupied_neighbors": ["D1", "B1"]},
                    {"cell_id": "R2_dark_pawn_D2_D1", "piece_type": "pawn", "color": "dark", "src": "D2", "dst": "D1", "occupied_neighbors": ["C2", "B1"]},
                    {"cell_id": "R3_white_rook_B2_B1", "piece_type": "rook", "color": "light", "src": "B2", "dst": "B1", "occupied_neighbors": ["C2", "D1"]},
                ],
            },
            "stage_2_multipeice_and_expanded_square_coverage": {
                "split": "evaluation_coverage",
                "purpose": (
                    "Broaden across piece classes (pawn control, rook, bishop, knight), both colors "
                    "(dark & light), occupied neighbors, and inner + outer adaptive-pitch squares, "
                    "varying piece and square separately before unseen combinations."
                ),
                "requires_fresh_operator_confirmation": True,
                "cells": [
                    {"cell_id": "C01_white_pawn_C2_C1", "piece_type": "pawn", "color": "light", "src": "C2", "dst": "C1", "occupied_neighbors": ["D1", "B1"], "tier": "color_control"},
                    {"cell_id": "C02_dark_rook_C2_C1", "piece_type": "rook", "color": "dark", "src": "C2", "dst": "C1", "occupied_neighbors": ["D1", "B1"], "tier": "piece_swap_same_square"},
                    {"cell_id": "C03_white_rook_C2_C1", "piece_type": "rook", "color": "light", "src": "C2", "dst": "C1", "occupied_neighbors": ["D1", "B1"], "tier": "piece_color_swap"},
                    {"cell_id": "C04_dark_bishop_C2_C1", "piece_type": "bishop", "color": "dark", "src": "C2", "dst": "C1", "occupied_neighbors": ["D1", "B1"], "tier": "tall_tapered_piece"},
                    {"cell_id": "C05_white_bishop_D2_D1", "piece_type": "bishop", "color": "light", "src": "D2", "dst": "D1", "occupied_neighbors": ["C1", "B1"], "tier": "tall_white_alt_file"},
                    {"cell_id": "C06_dark_knight_C2_C1", "piece_type": "knight", "color": "dark", "orientation": "facing_rank8", "src": "C2", "dst": "C1", "occupied_neighbors": ["D1", "B1"], "tier": "asymmetric_piece_N"},
                    {"cell_id": "C07_dark_knight_C2_C1_rot90", "piece_type": "knight", "color": "dark", "orientation": "facing_fileH", "src": "C2", "dst": "C1", "occupied_neighbors": ["D1", "B1"], "tier": "asymmetric_piece_rot90"},
                    {"cell_id": "C08_white_knight_B2_B1", "piece_type": "knight", "color": "light", "orientation": "facing_rank8", "src": "B2", "dst": "B1", "occupied_neighbors": ["C1", "D1"], "tier": "white_knight"},
                    {"cell_id": "C09_dark_pawn_C2_C3", "piece_type": "pawn", "color": "dark", "src": "C2", "dst": "C3", "occupied_neighbors": ["D2", "B2"], "tier": "rank3_expansion"},
                    {"cell_id": "C10_dark_pawn_C3_C4", "piece_type": "pawn", "color": "dark", "src": "C3", "dst": "C4", "occupied_neighbors": ["C2", "B2"], "tier": "outer_rank4_candidate"},
                    {"cell_id": "C11_dark_pawn_E2_E3", "piece_type": "pawn", "color": "dark", "src": "E2", "dst": "E3", "occupied_neighbors": ["D2", "C2"], "tier": "outer_fileE_rank3"},
                    {"cell_id": "C12_dark_pawn_F2_F1", "piece_type": "pawn", "color": "dark", "src": "F2", "dst": "F1", "occupied_neighbors": ["E1", "D1"], "tier": "outer_fileF_candidate"},
                ],
            },
            "stage_3_frozen_held_out": {
                "split": "held_out",
                "purpose": "Final unbiased evaluation on frozen unseen routes; scorer & bias estimator cryptographically frozen.",
                "requires_fresh_operator_confirmation": True,
                "routes": frozen_held_out_routes,
            },
        },
        "tracked_metrics_required_per_cell": [
            "piece_type",
            "piece_color",
            "orientation",
            "src_square",
            "dst_square",
            "controller_mode",
            "session_block_id",
            "calibration_sha256",
            "observation_status_and_coverage_rate",
            "signed_bias_file_rank_squares_and_mm",
            "abs_radial_rmse_median_p95_mm",
            "within_condition_radial_rms_and_sd_mm",
            "within_condition_axis_sd_and_anisotropy_ratio",
            "conditional_chi2_ci95_and_block_bootstrap_ci95_mm",
            "grasp_success_and_retry_count",
            "safety_drift_ik_refusal_count",
            "collateral_neighbor_motion_mm_max_and_per_neighbor",
            "pre_open_fk_lag_and_z_base_mm",
            "camera_host_minus_pts_latency_ms",
            "park_release_offsets_and_scene_drift_px",
        ],
    }

    matrix_path = out_dir / "staged_validation_matrix.json"
    matrix_path.write_text(json.dumps(staged_matrix, indent=2), encoding="utf-8")

    # Cryptographically freeze the held-out routes + independent metrology scorer!
    held_out_canonical = json.dumps(frozen_held_out_routes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    cal_bytes = Path("runs/sync-button/calibration/bench_cameras_v1.json").read_bytes()
    manifest = {
        "schema": "sim2claw.frozen_validation_protocol_manifest.v1",
        "proof_class": "offline_frozen_protocol_manifest",
        "hardware_authority": False,
        "metrology_scorer_path": "src/sim2claw/bench_placement_metrology.py",
        "metrology_scorer_schema": METROLOGY_SCHEMA,
        "metrology_scorer_sha256": scorer_sha256(),
        "frozen_held_out_routes_sha256": hashlib.sha256(held_out_canonical).hexdigest(),
        "frozen_held_out_count": len(frozen_held_out_routes),
        "staged_validation_matrix_sha256": hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
        "active_daylight_calibration_sha256": hashlib.sha256(cal_bytes).hexdigest(),
        "non_negotiable_rules": [
            "Zero bias updates or threshold tuning permitted on split == 'held_out'.",
            "Preserve all misses, refusals, and ambiguous fits; report observation coverage alongside error stats.",
            "Report singleton (n < 2) scatter as unavailable (None).",
            "Distinguish within-condition radial RMS variation from absolute placement accuracy.",
            "Keep RAW_TOLERANCE=6, strict default sync_stale_goals=False, and all SyncRoute/gateway interlocks intact.",
        ],
    }
    manifest_path = out_dir / "frozen_protocol_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Wrote", matrix_path)
    print("Wrote", manifest_path)
    for pt, info in reachable_and_visible.items():
        print(
            f"  {pt:7s}: {info['total_dual_visible_reachable']} dual-visible reachable "
            f"(inner={len(info['inner_nominal_pitch'])}, outer={len(info['outer_adaptive_pitch'])}: {info['outer_adaptive_pitch']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
