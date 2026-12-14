#!/usr/bin/env python3
"""Build separately versioned Stage 0A fixed-jaw pickup study artifacts (OFFLINE ONLY).

Preserves the existing frozen campaign manifest, staged validation matrix, frozen
held-out routes (HO_01..HO_06), and placement metrology scorer completely untouched.
Blocks serial hardware access and live camera capture.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Hard offline barrier: never permit serial access or live camera capture devices!
sys.modules["serial"] = None

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    _orient_camera_frame,
    extract_frame_nearest_host_s,
)
from sim2claw.bench_pickup_stage0a import (
    SCHEMA as STAGE0A_SCHEMA,
    PadSurfaceUncertainty,
    build_descent_paths,
    build_local_board_frame,
    canonical_json_sha256,
    compute_descent_uncertainty_bound,
    evaluate_post_open_correction,
    get_verified_piece_envelope,
    reconcile_camera_vs_model_z,
    resolve_piece_envelope_with_vision,
    select_smallest_supported_fixed_gap,
    sha256_file,
    solve_fixed_pad_aligned_ik,
    verify_swept_descent_envelope,
)
from sim2claw.bench_vision_adapt import (
    detect_dark_pawns_adaptive,
    normalize_illumination,
    square_to_xyz_m,
)
from sim2claw.robot_bench import RobotKinematics

CAMPAIGN_DIR = (
    REPO_ROOT
    / "runs/qualification/c2-pawn-dec13/neon-ready-to-run/precision_campaign_dec14"
)
OUT_DIR = CAMPAIGN_DIR / "stage0a_fixed_jaw"
RUN_ROOT = REPO_ROOT / "runs/qualification/c2-pawn-dec13/neon-ready-to-run"
ASTRA_REVIEW_DIR = (
    REPO_ROOT / "runs/qualification/c2-pawn-dec13/neon-astra-buWJQcu3/fixed-jaw-review"
)
GYROID_WORKSTATION_PATH = Path(
    "/Users/kelly/Developer/Gyroid/configs/physical_workstation_3d_v1.json"
)
REST_START_DEG = (0.0, -90.0, 90.0, 45.0, -45.0, 1.0)


def _find_bundle_dir(receipt: dict[str, Any]) -> Path:
    for k in ("recording_bundle", "bundle_path", "bundle_dir", "recording_bundle_dir"):
        val = receipt.get(k)
        if isinstance(val, str) and val:
            return Path(val)
    for v in receipt.values():
        if isinstance(v, str) and "recordings/" in v:
            return Path(v)
        if isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, str) and "recordings/" in vv:
                    return Path(vv)
    raise RuntimeError("Could not locate recording bundle path in receipt.json")


def _audit_runs_11_13_vision_heights(
    cal: BenchCameraCalibration,
) -> dict[str, Any]:
    """Replay saved Runs 11-13 unfold_high frames to explain underreported pawn heights."""
    pawn_env = get_verified_piece_envelope("pawn")
    v_cut = int(round(float(cal.project("innomaker_833", [-0.03, 0.70, cal.board_top_z_m])[1]))) + 6
    astra_replay = (
        json.loads((ASTRA_REVIEW_DIR / "replay.json").read_text(encoding="utf-8"))
        if (ASTRA_REVIEW_DIR / "replay.json").exists()
        else {}
    )
    astra_by_src = {
        str(r.get("src")): r for r in astra_replay.get("trials", [])
    }

    runs_out: dict[str, Any] = {}
    for run_name, src_sq in (
        ("live_run11_c1_to_c2", "C1"),
        ("live_run12_d2_to_d1", "D2"),
        ("live_run13_b2_to_b1", "B2"),
    ):
        rdir = RUN_ROOT / run_name
        receipt = json.loads((rdir / "receipt.json").read_text(encoding="utf-8"))
        bundle = _find_bundle_dir(receipt)
        telem = [
            json.loads(line)
            for line in (rdir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        unfold_rows = [r for r in telem if str(r["phase"]).startswith("unfold_high")]
        ref = unfold_rows[len(unfold_rows) // 2]
        f_ov, _, _ = extract_frame_nearest_host_s(
            bundle / "logitech_overhead", float(ref["host_monotonic_s"])
        )
        f_83, _, _ = extract_frame_nearest_host_s(
            bundle / "innomaker_833", float(ref["host_monotonic_s"])
        )
        ov = _orient_camera_frame("logitech_overhead", f_ov)
        s8 = _orient_camera_frame("innomaker_833", f_83)
        cands = detect_dark_pawns_adaptive(ov, s8, cal)

        s8_norm, photo_83 = normalize_illumination(s8, "innomaker_833", cal)
        gray_833 = cv2.cvtColor(s8_norm, cv2.COLOR_BGR2GRAY)
        wall_norm = float(photo_83["light_sq_gray"]) * float(np.mean(photo_83["wb_gains_bgr"]))
        s8_thr = float(np.clip(0.32 * wall_norm, 36.0, 52.0))
        side_dark = (gray_833 < s8_thr).astype(np.uint8)
        side_dark_cut = side_dark.copy()
        side_dark_cut[v_cut:, :] = 0

        xyz_b = square_to_xyz_m(src_sq, cal=cal, height_above_board_m=0.0)
        xyz_t = square_to_xyz_m(src_sq, cal=cal, height_above_board_m=0.035)
        uv_b = cal.project("innomaker_833", xyz_b)
        uv_t = cal.project("innomaker_833", xyz_t)
        px_per_mm_z = float(
            np.linalg.norm(
                cal.project("innomaker_833", xyz_b + np.array([0.0, 0.0, 0.01])) - uv_b
            )
            / 10.0
        )
        u0, u1 = max(0, int(uv_b[0] - 45)), min(gray_833.shape[1], int(uv_b[0] + 45))
        v0, v1 = max(0, int(uv_t[1] - 30)), min(gray_833.shape[0], int(uv_b[1] + 25))

        comp_summary: dict[str, list[dict[str, Any]]] = {}
        for tag, mask in (("uncut", side_dark), ("v_board_cut", side_dark_cut)):
            _, lbl, st, cen = cv2.connectedComponentsWithStats(mask)
            rows = []
            for sid in np.unique(lbl[v0:v1, u0:u1]):
                if sid == 0:
                    continue
                sx, sy, sw, sh, sa = [int(x) for x in st[sid]]
                if sa < 100 or sw > 160:
                    continue
                rows.append(
                    {
                        "bbox_xywh": [sx, sy, sw, sh],
                        "area_px": sa,
                        "center_uv": [round(float(cen[sid][0]), 1), round(float(cen[sid][1]), 1)],
                        "height_mm_equiv": round(sh / max(px_per_mm_z, 0.1), 1),
                    }
                )
            comp_summary[tag] = rows

        # Check cross-association on Run 11 (two overhead candidates sharing identical side uv_833_meas)
        uv833_seen = [tuple(c["uv_833_meas"]) for c in cands]
        duplicate_side_match = len(uv833_seen) != len(set(uv833_seen))

        astra_row = astra_by_src.get(src_sq, {})
        reported_h = astra_row.get("vision_height_mm")
        floor_check = resolve_piece_envelope_with_vision(
            pawn_env, vision_est_height_mm=reported_h
        )

        runs_out[run_name] = {
            "source_square": src_sq,
            "ruler_verified_pawn_height_mm": 35.0,
            "astra_reported_vision_height_mm": reported_h,
            "unfold_mid_detected_candidates": [
                {
                    "square": c["square"],
                    "est_width_mm": c["est_width_mm"],
                    "est_height_mm": c["est_height_mm"],
                    "uv_833_meas": c["uv_833_meas"],
                    "dark_px_833": c["dark_px_833"],
                }
                for c in cands
            ],
            "duplicate_side_blob_cross_association": duplicate_side_match,
            "pred_35mm_top_to_bot_v_px": [round(float(uv_t[1]), 1), round(float(uv_b[1]), 1)],
            "v_board_cut_px": v_cut,
            "v_cut_minus_pred_bot_px": round(float(v_cut - uv_b[1]), 1),
            "side_threshold_gray": round(s8_thr, 1),
            "local_px_per_mm_z": round(px_per_mm_z, 3),
            "roi_components_uncut_vs_v_cut": comp_summary,
            "height_floor_enforcement": floor_check,
        }

    return {
        "schema": f"{STAGE0A_SCHEMA}.vision_height_audit",
        "proof_class": "offline_replay_of_physical_recordings",
        "hardware_authority": False,
        "root_causes_identified": [
            "Hardcoded single-XY v_board_cut=653 px (projected at [-30, 700, 822.49] + 6 px) clips the lower body of every Rank 2+ piece (~24 px / 6.7 mm on Rank 2, ~45 px / 15.6 mm on E3, ~72 px / 21.8 mm on C4) and even trims ~13 px / 3.4 mm off C1's uncut base.",
            "No vertical morphological bridging in side_dark combined with single-component selection (side_matches[0]) lets daylight specular glare split B2 into 3 separate vertical fragments (6.3 mm crown cap, 8.2-10.5 mm mid-body, 4.8 mm base), reporting only one fragment.",
            "Specular highlight on the glossy rounded wooden crown clips ~2.5-4.0 mm off the top silhouette on C1 and D2.",
            "Oblique side-view overlap caused Run 11 C1 and D2 overhead candidates to associate with the exact same side-camera blob (uv_833=[723.1, 610.8]), demonstrating a view-dependent occlusion/cross-association hazard.",
        ],
        "runs": runs_out,
    }


def _camera_visibility_check(
    cal: BenchCameraCalibration,
    square: str,
    *,
    ov_shape: tuple[int, int] = (1080, 1920),
    s8_shape: tuple[int, int] = (1080, 1920),
    piece_height_m: float = 0.035,
) -> dict[str, Any]:
    xyz_b = square_to_xyz_m(square, cal=cal, height_above_board_m=0.0)
    xyz_t = square_to_xyz_m(square, cal=cal, height_above_board_m=piece_height_m)
    uv_ov_b = cal.project("logitech_overhead", xyz_b)
    uv_ov_t = cal.project("logitech_overhead", xyz_t)
    uv_83_b = cal.project("innomaker_833", xyz_b)
    uv_83_t = cal.project("innomaker_833", xyz_t)

    def _in_img(uv: np.ndarray, shape: tuple[int, int], margin: int = 20) -> bool:
        return bool(margin <= uv[0] <= shape[1] - margin and margin <= uv[1] <= shape[0] - margin)

    v_cut = int(round(float(cal.project("innomaker_833", [-0.03, 0.70, cal.board_top_z_m])[1]))) + 6
    px_per_mm_z = max(float((uv_83_b[1] - uv_83_t[1]) / (piece_height_m * 1000.0)), 0.1)
    v_cut_clip_px = max(0.0, float(uv_83_b[1] - v_cut))

    ov_ok = _in_img(uv_ov_b, ov_shape) and _in_img(uv_ov_t, ov_shape)
    s8_ok = _in_img(uv_83_b, s8_shape) and _in_img(uv_83_t, s8_shape)
    # Current detect_pink_jaw_adaptive masks x < 340 on side-833!
    s8_outside_pink_roi_mask = bool(uv_83_b[0] < 360.0 or uv_83_t[0] < 360.0)
    return {
        "ov_visible": ov_ok,
        "s833_visible": s8_ok,
        "dual_visible": bool(ov_ok and s8_ok),
        "ov_base_uv": [round(float(uv_ov_b[0]), 1), round(float(uv_ov_b[1]), 1)],
        "s833_base_uv": [round(float(uv_83_b[0]), 1), round(float(uv_83_b[1]), 1)],
        "s833_top_uv": [round(float(uv_83_t[0]), 1), round(float(uv_83_t[1]), 1)],
        "s833_v_board_cut_clip_mm": round(v_cut_clip_px / px_per_mm_z, 2),
        "s833_near_pink_roi_x340_cutoff": s8_outside_pink_roi_mask,
    }


def _screen_source_square(
    kin: RobotKinematics,
    cal: BenchCameraCalibration,
    bf: Any,
    square: str,
    piece_type: str = "pawn",
    *,
    facing: str | None = None,
) -> dict[str, Any]:
    env = get_verified_piece_envelope(piece_type, facing=facing)
    polar = bf.square_base_polar(square, cal)
    vis = _camera_visibility_check(cal, square, piece_height_m=env.height_mm / 1000.0)
    p_base = square_to_xyz_m(square, cal=cal, height_above_board_m=0.0)

    # Pre-qualification conservative rubber & uncertainty parameters (unmeasured today!)
    pad_unmeas = PadSurfaceUncertainty(
        rubber_thickness_nominal_mm=1.5,
        rubber_thickness_min_mm=0.5,
        rubber_thickness_max_mm=3.0,
        rubber_tip_overhang_z_nominal_mm=2.0,
        rubber_tip_overhang_z_max_mm=4.0,
        provenance_status="unmeasured_pending_caliper",
    )
    # Post-qualification illustrative sensitivity parameters (NOT qualified physically!)
    pad_post_sens = PadSurfaceUncertainty(
        rubber_thickness_nominal_mm=1.5,
        rubber_thickness_min_mm=1.2,
        rubber_thickness_max_mm=1.8,
        rubber_tip_overhang_z_nominal_mm=1.5,
        rubber_tip_overhang_z_max_mm=2.0,
        provenance_status="illustrative_post_caliper_sensitivity_only",
    )

    open_pct = 26.0 if piece_type == "pawn" else 30.0
    pinch_ref = 17.8 if piece_type == "pawn" else 21.0

    # Compare all 4 strategies at nominal target_fixed_gap_mm = 4.0 mm (or pinch midpoint for baseline)
    strategies: dict[str, Any] = {}
    configs = [
        ("baseline_midpoint_fixed_roll_joint", "pinch_midpoint", False, "joint"),
        ("cand1_fixed_pad_fixed_roll_joint", "fixed_pad_offset", False, "joint"),
        ("cand2_fixed_pad_row_aligned_joint", "fixed_pad_offset", True, "joint"),
        ("cand3_fixed_pad_row_aligned_cartesian", "fixed_pad_offset", True, "cartesian"),
    ]
    for cname, tmode, align_row, pmode in configs:
        built = build_descent_paths(
            kin,
            p_base,
            env,
            bf,
            targeting_mode=tmode,
            target_fixed_gap_mm=4.5,
            open_grip_pct=open_pct,
            pinch_ref_grip_pct=pinch_ref,
            align_edge_to_row=align_row,
            fixed_wrist_roll_deg=-15.0,
            preferred_pitch_deg=10.0,
            fallback_pitches_deg=(16.0, 22.0, 28.0),
            n_descent_steps=8,
            start_deg=REST_START_DEG,
            pad_uncertainty=pad_post_sens,
            route=kin.route,
            max_row_angle_deg=10.0 if align_row else 90.0,
        )
        if not built["feasible"]:
            strategies[cname] = {
                "feasible": False,
                "refusal_reason": built["refusal_reason"],
            }
            continue
        if pmode == "cartesian" and not built["cartesian_feasible"]:
            strategies[cname] = {
                "feasible": False,
                "refusal_reason": built["cartesian_refusal_reason"],
            }
            continue
        path = built["cartesian_path_deg"] if pmode == "cartesian" else built["joint_path_deg"]
        # Evaluate swept envelope under BOTH current unmeasured uncertainty and post-qualification sensitivity
        swept_cur = verify_swept_descent_envelope(
            kin,
            path,
            p_base,
            env,
            bf,
            pad_uncertainty=pad_unmeas,
            uncertainty_bound_mm=5.0,
            board_z_uncertainty_mm=3.5,
        )
        swept_sens = verify_swept_descent_envelope(
            kin,
            path,
            p_base,
            env,
            bf,
            pad_uncertainty=pad_post_sens,
            uncertainty_bound_mm=2.0,
            board_z_uncertainty_mm=1.0,
        )
        bot_g = built["bottom_solution"]["geometry"]
        strategies[cname] = {
            "feasible": True,
            "pitch_deg": built["chosen_pitch_deg"],
            "wrist_roll_deg": built["bottom_solution"]["wrist_roll_deg"],
            "excursion_deg": built["bottom_solution"]["excursion_deg"],
            "fixed_edge_vs_row_deg": bot_g["fixed_edge_vs_row_deg"],
            "opening_vs_rank_deg": bot_g["opening_vs_rank_deg"],
            "jaw_tilt_from_vertical_deg": bot_g["jaw_tilt_from_vertical_deg"],
            "fixed_side_toward_robot": bot_g["fixed_side_toward_robot"],
            "fixed_xy_span_below_crown_mm": swept_sens["fixed_xy_span_below_crown_mm"],
            "moving_contact_reachable_on_close": built["moving_contact_reachable_on_close"],
            "swept_current_unqualified_passed": swept_cur["passed"],
            "swept_current_unqualified_blockers": swept_cur["blockers"],
            "swept_post_qual_sensitivity_passed": swept_sens["passed"],
            "min_fixed_cont_sep_sens_mm": swept_sens["min_fixed_continuous_sep_mm"],
            "min_moving_cont_sep_sens_mm": swept_sens["min_moving_continuous_sep_mm"],
            "min_board_cont_sep_sens_mm": swept_sens["min_board_continuous_sep_mm"],
            "final_grasp_fixed_gap_sens_mm": swept_sens["final_grasp_fixed_gap_mm"],
        }

    c3 = strategies["cand3_fixed_pad_row_aligned_cartesian"]
    if c3.get("feasible"):
        # Smallest supported fixed-pad gap under BOTH regimes (Cartesian + row aligned)
        gap_cur = select_smallest_supported_fixed_gap(
            kin,
            p_base,
            env,
            bf,
            candidate_gaps_mm=(2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 9.0),
            candidate_open_grips_pct=(26.0, 30.0, 35.0) if piece_type == "pawn" else (30.0, 35.0, 40.0),
            uncertainty_bound_mm=5.0,
            board_z_uncertainty_mm=3.5,
            path_mode="cartesian",
            align_edge_to_row=True,
            pad_uncertainty=pad_unmeas,
            start_deg=REST_START_DEG,
            route=kin.route,
        )
        gap_sens = select_smallest_supported_fixed_gap(
            kin,
            p_base,
            env,
            bf,
            candidate_gaps_mm=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.5, 8.0),
            candidate_open_grips_pct=(24.0, 26.0, 28.0, 32.0) if piece_type == "pawn" else (28.0, 32.0, 36.0),
            uncertainty_bound_mm=2.0,
            board_z_uncertainty_mm=1.0,
            path_mode="cartesian",
            align_edge_to_row=True,
            pad_uncertainty=pad_post_sens,
            start_deg=REST_START_DEG,
            route=kin.route,
        )
    else:
        refusal = f"cand3_infeasible: {c3.get('refusal_reason')}"
        gap_cur = {"feasible": False, "selected": None, "refusal_reason": refusal}
        gap_sens = {"feasible": False, "selected": None, "refusal_reason": refusal}

    supported_kin_and_vis = bool(
        c3.get("feasible") and c3.get("fixed_side_toward_robot") and vis["dual_visible"]
    )
    flags: list[str] = []
    if not vis["dual_visible"]:
        flags.append("not_dual_visible")
    if vis["s833_v_board_cut_clip_mm"] > 5.0:
        flags.append(f"current_833_v_cut_clips_{vis['s833_v_board_cut_clip_mm']:.1f}mm")
    if vis["s833_near_pink_roi_x340_cutoff"]:
        flags.append("near_833_pink_roi_x340_edge")
    if not c3.get("feasible"):
        flags.append(f"cand3_refused: {c3.get('refusal_reason')}")
    if not gap_cur["feasible"]:
        flags.append("refused_under_current_unqualified_uncertainty_bound_5mm")

    return {
        "square": square,
        "piece_type": piece_type,
        "facing": facing,
        **polar,
        "visibility": vis,
        "supported_for_stage0a_non_contact_and_swept_study": supported_kin_and_vis,
        "flags": flags,
        "strategies": strategies,
        "smallest_gap_pre_qualification_5mm_bound": {
            "feasible": gap_cur["feasible"],
            "selected_target_gap_mm": None if not gap_cur["feasible"] else gap_cur["selected"]["target_fixed_gap_mm"],
            "selected_open_grip_pct": None if not gap_cur["feasible"] else gap_cur["selected"]["open_grip_pct"],
            "refusal_reason": gap_cur["refusal_reason"],
        },
        "smallest_gap_post_qual_sensitivity_2mm_bound": {
            "tag": "illustrative_sensitivity_only_not_qualified",
            "feasible": gap_sens["feasible"],
            "selected_target_gap_mm": None if not gap_sens["feasible"] else gap_sens["selected"]["target_fixed_gap_mm"],
            "selected_final_gap_mm": None if not gap_sens["feasible"] else gap_sens["selected"]["final_grasp_fixed_gap_mm"],
            "selected_open_grip_pct": None if not gap_sens["feasible"] else gap_sens["selected"]["open_grip_pct"],
            "refusal_reason": gap_sens["refusal_reason"],
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kin = RobotKinematics()
    cal = BenchCameraCalibration.load()
    bf = build_local_board_frame(kin, cal)

    # 0. Verify existing frozen campaign manifest is completely untouched!
    frozen_manifest_path = CAMPAIGN_DIR / "frozen_protocol_manifest.json"
    matrix_path = CAMPAIGN_DIR / "staged_validation_matrix.json"
    frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    scorer_path = REPO_ROOT / frozen_manifest["metrology_scorer_path"]
    assert sha256_file(scorer_path) == frozen_manifest["metrology_scorer_sha256"], (
        "Existing frozen placement scorer hash mismatch!"
    )
    assert sha256_file(matrix_path) == frozen_manifest["staged_validation_matrix_sha256"], (
        "Existing staged_validation_matrix.json hash mismatch!"
    )

    # 1. Z-reconciliation & Runs 11-13 pawn-height audit
    z_rec = reconcile_camera_vs_model_z(
        kin,
        cal,
        gyroid_workstation_path=GYROID_WORKSTATION_PATH if GYROID_WORKSTATION_PATH.exists() else None,
        run10_c1_v_bot_px=663.0,
    )
    h_audit = _audit_runs_11_13_vision_heights(cal)
    z_and_h_payload = {
        "schema": f"{STAGE0A_SCHEMA}.z_and_height_reconciliation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "proof_class": "offline_replay_and_kinematic_audit",
        "hardware_authority": False,
        "z_reconciliation": z_rec,
        "vision_height_audit_runs_11_13": h_audit,
    }
    z_and_h_path = OUT_DIR / "stage0a_z_and_height_reconciliation.json"
    z_and_h_path.write_text(json.dumps(z_and_h_payload, indent=2) + "\n", encoding="utf-8")

    # 2. Screen all 24 dual-visible reachable pawn squares + D4 + multi-piece samples
    pawn_squares = (
        matrix["reachable_dual_visible_by_piece"]["pawn"]["inner_nominal_pitch"]
        + matrix["reachable_dual_visible_by_piece"]["pawn"]["outer_adaptive_pitch"]
        + ["D4"]
    )
    # Deduplicate preserving order
    seen_sq: set[str] = set()
    ordered_squares = []
    for s in pawn_squares:
        if s not in seen_sq:
            seen_sq.add(s)
            ordered_squares.append(s)

    pawn_screening: dict[str, Any] = {}
    for idx_sq, sq in enumerate(ordered_squares, start=1):
        print(f"  screening pawn {idx_sq}/{len(ordered_squares)}: {sq} ...", flush=True)
        pawn_screening[sq] = _screen_source_square(kin, cal, bf, sq, piece_type="pawn")

    # Multi-piece screening on key sources (central + far)
    multipiece_screening: list[dict[str, Any]] = []
    for sq, ptype, facing in (
        ("C1", "rook", None),
        ("D1", "bishop", None),
        ("C2", "knight", "facing_rank8"),
        ("C2", "knight", "facing_fileH"),
        ("E3", "rook", None),
        ("C4", "rook", None),
        ("B2", "bishop", None),
    ):
        print(f"  screening {ptype} at {sq} (facing={facing}) ...", flush=True)
        multipiece_screening.append(
            _screen_source_square(kin, cal, bf, sq, piece_type=ptype, facing=facing)
        )

    # Demonstrate sparse-trial refusal on the 3 historical Runs 11-13 (n=1 per condition!)
    historical_sparse_bound = compute_descent_uncertainty_bound(
        [{"trial_id": "run11_C1_single", "separation_losses_mm": [1.46, 1.34, 1.10]}],
        unmodeled_geometry_bias_mm=1.5,
        timing_and_interp_budget_mm=0.5,
        min_independent_trials_for_qualification=5,
    )
    post_open_gate_examples = {
        "straddling_refusal_with_8_2mm_vision_bug": evaluate_post_open_correction(
            lowest_pad_z_above_board_mm=24.0,
            envelope=get_verified_piece_envelope("pawn"),
            wrist_delta_xy_mm=[1.2, -0.8],
            independent_delta_xy_mm=[1.1, -0.7],
            wrist_age_ms=45.0,
            independent_age_ms=55.0,
            wrist_confidence=0.90,
            independent_confidence=0.88,
            vision_est_height_mm=8.2,
        ),
        "above_envelope_accepted": evaluate_post_open_correction(
            lowest_pad_z_above_board_mm=48.0,
            envelope=get_verified_piece_envelope("pawn"),
            wrist_delta_xy_mm=[1.4, -0.9],
            independent_delta_xy_mm=[1.1, -0.7],
            wrist_age_ms=45.0,
            independent_age_ms=55.0,
            wrist_confidence=0.90,
            independent_confidence=0.88,
            vision_est_height_mm=26.7,
        ),
    }

    # Explicit base-frame grouping separating reach sweep vs bearing sweep
    base_frame_groups = {
        "central_reference_plus_b2": ["C1", "C2", "D1", "D2", "B2"],
        "increasing_reach_similar_bearing_fileC": ["C1", "C2", "C3", "C4"],
        "increasing_reach_similar_bearing_fileDE": ["D1", "D2", "D3", "E3"],
        "changing_bearing_similar_reach_rank2": ["A2", "B2", "C2", "D2", "E2", "F2"],
        "far_and_lateral_extremes": ["A3", "B3", "A4", "B4", "C4", "E3", "F3", "G2", "H1", "D4"],
    }

    unresolved_measurements = [
        {
            "id": "UNRES_01_rubber_pad_geometry",
            "quantity": "Fixed and moving pink rubber sleeve thickness, inside working-edge width, lowest-corner downward overhang below bare MuJoCo tip1/box3, and pad flex under load",
            "current_status": "unknown (modeled as conservative interval [0.5, 3.0] mm thickness and up to 4.0 mm downward overhang)",
            "required_before": "Any live contact pickup gap tightening below conservative pre-qualification floor",
            "measurement_method": "Digital caliper on both bare and sleeved jaws + multi-aperture (0%, 10%, 18%, 26%, 35%) physical inside-gap check with gauge blocks",
        },
        {
            "id": "UNRES_02_board_thickness_and_3d_plane",
            "quantity": "Physical chessboard thickness (inherited 25.247 mm vs MuJoCo 16.0 mm) and direct multi-corner board top Z plane z(file, rank) in robot-FK frame",
            "current_status": "inherited_from_world_bundle (not caliper-measured); current cal.board_top_z_m=822.49 mm includes +3.26 mm XY-mismatch bias and unmeasured rubber-tip offset",
            "required_before": "Certifying absolute Z clearance to board top during descent or lowering grasp Z",
            "measurement_method": "Caliper/steel-ruler board thickness measurement + non-contact height-gauge touch/hover registration at C1, D2, B2, C4, E3",
        },
        {
            "id": "UNRES_03_piece_band_profiles",
            "quantity": "Pawn neck/collar/crown diameters (height 35.0 mm & base 19.5 mm measured; intermediate bands unmeasured) and ALL rook/bishop/knight heights, widths, profiles, and knight facing envelopes",
            "current_status": "pawn height/base measured; pawn profile bands + rook/bishop/knight visually estimated only",
            "required_before": "Tightening pickup gaps on pawns or executing non-pawn Stage 0A pickup trials",
            "measurement_method": "Digital caliper across base, grasp band, neck, widest section, and crown (plus knight N/E/S/W snout overhang)",
        },
        {
            "id": "UNRES_04_independent_non_contact_targeting_error",
            "quantity": "Empirical one-sided 95% upper bound U_bound on trial-max separation loss over full descent across supported reach & bearing groups (independent of encoder-only trace)",
            "current_status": "unqualified (n=1 historical transfer per square on C1/D2/B2; encoder-only traces omit pad flex, link error, and true piece pose)",
            "required_before": "Transitioning from Stage 0A-1 non-contact accuracy checks to Stage 0A-2 contact pickup gap selection",
            "measurement_method": "Approved supervised Stage 0A-1 non-contact multi-height optical targeting trials (n >= 5 independent descents per group) scored against independently labeled board-relative pad positions",
        },
        {
            "id": "UNRES_05_side_camera_rank2plus_v_cut_and_wrist_cam_sync",
            "quantity": "Rank-aware per-square board-plane clipping in innomaker_833 (replacing fixed v_board_cut=653 px that clips 24-72 px on Ranks 2-4) + wrist camera calibration/timestamp sync for post-open check",
            "current_status": "root cause diagnosed offline; wrist-view extrinsics/latency and per-square side mask update not yet validated on live recordings",
            "required_before": "Enabling post-open visual correction candidate (cand4) on live trials",
            "measurement_method": "Offline fix + replay verification on saved Runs 10-13 recordings, followed by supervised non-contact wrist-cam check",
        },
    ]

    study_payload = {
        "schema": f"{STAGE0A_SCHEMA}.study_report",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "proof_class": "offline_simulation_and_replay_study",
        "hardware_authority": False,
        "local_board_frame": {
            "e_row": [round(x, 6) for x in bf.e_row],
            "e_open_pref": [round(x, 6) for x in bf.e_open_pref],
            "e_normal": [round(x, 6) for x in bf.e_normal],
            "row_to_rank_raw_angle_deg": bf.row_to_rank_raw_angle_deg,
            "robot_pan_anchor_xyz_mm": [round(x * 1000.0, 2) for x in bf.robot_pan_anchor_xyz_m],
            "camera_board_top_z_mm": round(bf.board_top_z_m * 1000.0, 3),
        },
        "base_frame_coverage_groups": base_frame_groups,
        "historical_sparse_uncertainty_check": historical_sparse_bound,
        "post_open_correction_gate_examples": post_open_gate_examples,
        "pawn_source_screening_all_25": pawn_screening,
        "multipiece_source_screening": multipiece_screening,
        "unresolved_physical_measurements": unresolved_measurements,
        "existing_frozen_campaign_preserved": {
            "frozen_protocol_manifest_sha256": sha256_file(frozen_manifest_path),
            "staged_validation_matrix_sha256": sha256_file(matrix_path),
            "metrology_scorer_sha256": sha256_file(scorer_path),
            "verified_untouched": True,
        },
    }
    study_path = OUT_DIR / "stage0a_fixed_jaw_pickup_study.json"
    study_path.write_text(json.dumps(study_payload, indent=2) + "\n", encoding="utf-8")

    # 3. Build Frozen Disjoint Pickup Supplement (zero overlap with HO_01..HO_06!)
    existing_ho = matrix["stages"]["stage_3_frozen_held_out"]["routes"]
    existing_ho_src_dst = {(r["src"], r["dst"]) for r in existing_ho}
    existing_ho_full = {(r["src"], r["dst"], r["piece_type"], r["color"]) for r in existing_ho}

    # Select supported lateral extremes dynamically from our screening results!
    def _is_supported(sq: str) -> bool:
        rec = pawn_screening.get(sq, {})
        return bool(rec.get("supported_for_stage0a_non_contact_and_swept_study"))

    c4_supported = _is_supported("C4")
    e3_supported = _is_supported("E3")
    lateral_candidates = [sq for sq in ("A3", "A2", "F2", "G2", "H1", "F3", "A4", "B4") if _is_supported(sq)]

    # Stage 0A-3 frozen disjoint pickup test-only routes (frozen BEFORE any pickup fitting!)
    # Every route locks placement_policy="baseline" (unchanged) to isolate pickup effects!
    s0a_frozen_test_only: list[dict[str, Any]] = [
        {
            "trial_id": "S0A_HO_01_dark_pawn_C4_C3",
            "piece_type": "pawn",
            "color": "dark",
            "src": "C4",
            "dst": "C3",
            "occupied_neighbors": ["B3", "D3"],
            "source_group": "far_reach_similar_bearing_C4",
            "base_range_mm": pawn_screening["C4"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["C4"]["base_bearing_deg"],
            "modeled_pitch_deg": pawn_screening["C4"]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": c4_supported,
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_02_dark_pawn_E3_E2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "E3",
            "dst": "E2",
            "occupied_neighbors": ["D2", "F2"],
            "source_group": "far_reach_similar_bearing_E3",
            "base_range_mm": pawn_screening["E3"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["E3"]["base_bearing_deg"],
            "modeled_pitch_deg": pawn_screening["E3"]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": e3_supported,
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_03_light_pawn_C1_C2",
            "piece_type": "pawn",
            "color": "light",
            "src": "C1",
            "dst": "C2",
            "occupied_neighbors": ["B1", "D1"],
            "source_group": "central_light_control",
            "base_range_mm": pawn_screening["C1"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["C1"]["base_bearing_deg"],
            "modeled_pitch_deg": pawn_screening["C1"]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": _is_supported("C1"),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_04_dark_pawn_D1_D2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "D1",
            "dst": "D2",
            "occupied_neighbors": ["C1", "E1"],
            "source_group": "central_dark_control",
            "base_range_mm": pawn_screening["D1"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["D1"]["base_bearing_deg"],
            "modeled_pitch_deg": pawn_screening["D1"]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": _is_supported("D1"),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_05_dark_pawn_A3_A2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "A3",
            "dst": "A2",
            "occupied_neighbors": ["B2", "B3"],
            "source_group": "lateral_bearing_extreme_fileA",
            "base_range_mm": pawn_screening["A3"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["A3"]["base_bearing_deg"],
            "modeled_pitch_deg": pawn_screening["A3"]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": _is_supported("A3"),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_06_dark_pawn_G2_F2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "G2",
            "dst": "F2",
            "occupied_neighbors": ["F1", "E2"],
            "source_group": "lateral_bearing_extreme_fileG",
            "base_range_mm": pawn_screening["G2"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["G2"]["base_bearing_deg"],
            "modeled_pitch_deg": pawn_screening["G2"]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": _is_supported("G2"),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_07_dark_rook_C1_C2",
            "piece_type": "rook",
            "color": "dark",
            "src": "C1",
            "dst": "C2",
            "occupied_neighbors": ["B1", "D1"],
            "source_group": "multipiece_turret_overhang",
            "base_range_mm": pawn_screening["C1"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["C1"]["base_bearing_deg"],
            "modeled_pitch_deg": multipiece_screening[0]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": bool(multipiece_screening[0]["supported_for_stage0a_non_contact_and_swept_study"]),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_08_light_bishop_D1_D2",
            "piece_type": "bishop",
            "color": "light",
            "src": "D1",
            "dst": "D2",
            "occupied_neighbors": ["C1", "E1"],
            "source_group": "multipiece_tall_tapered",
            "base_range_mm": pawn_screening["D1"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["D1"]["base_bearing_deg"],
            "modeled_pitch_deg": multipiece_screening[1]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": bool(multipiece_screening[1]["supported_for_stage0a_non_contact_and_swept_study"]),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_09_dark_knight_C2_B2_rank8",
            "piece_type": "knight",
            "color": "dark",
            "orientation": "facing_rank8",
            "src": "C2",
            "dst": "B2",
            "occupied_neighbors": ["D2", "C1"],
            "source_group": "multipiece_asymmetric_facing_rank8",
            "base_range_mm": pawn_screening["C2"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["C2"]["base_bearing_deg"],
            "modeled_pitch_deg": multipiece_screening[2]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": bool(multipiece_screening[2]["supported_for_stage0a_non_contact_and_swept_study"]),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
        {
            "trial_id": "S0A_HO_10_dark_knight_C2_B2_fileH",
            "piece_type": "knight",
            "color": "dark",
            "orientation": "facing_fileH",
            "src": "C2",
            "dst": "B2",
            "occupied_neighbors": ["D2", "C1"],
            "source_group": "multipiece_asymmetric_facing_fileH",
            "base_range_mm": pawn_screening["C2"]["base_range_mm"],
            "base_bearing_deg": pawn_screening["C2"]["base_bearing_deg"],
            "modeled_pitch_deg": multipiece_screening[3]["strategies"]["cand3_fixed_pad_row_aligned_cartesian"].get("pitch_deg"),
            "screened_supported": bool(multipiece_screening[3]["supported_for_stage0a_non_contact_and_swept_study"]),
            "placement_policy_locked": "baseline",
            "split": "stage0a_frozen_test_only",
        },
    ]

    # Assert strict disjointness vs existing frozen HO_01..HO_06!
    overlap_src_dst = [
        r["trial_id"]
        for r in s0a_frozen_test_only
        if (r["src"], r["dst"]) in existing_ho_src_dst
    ]
    overlap_full = [
        r["trial_id"]
        for r in s0a_frozen_test_only
        if (r["src"], r["dst"], r["piece_type"], r["color"]) in existing_ho_full
    ]
    assert not overlap_src_dst, f"Disjointness violation vs HO_01..HO_06 src->dst: {overlap_src_dst}"
    assert not overlap_full, f"Disjointness violation vs HO_01..HO_06 full tuple: {overlap_full}"

    # Also build Stage 0A-2 development cells (strictly disjoint from BOTH HO_01..HO_06 AND S0A_HO_01..10!)
    s0a_ho_src_dst = {(r["src"], r["dst"]) for r in s0a_frozen_test_only}
    s0a_dev_cells = [
        {
            "trial_id": "S0A_DEV_01_dark_pawn_C1_C2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "C1",
            "dst": "C2",
            "occupied_neighbors": ["B1", "D1"],
            "source_group": "central_C1",
            "split": "stage0a_dev",
        },
        {
            "trial_id": "S0A_DEV_02_dark_pawn_C2_C1",
            "piece_type": "pawn",
            "color": "dark",
            "src": "C2",
            "dst": "C1",
            "occupied_neighbors": ["B1", "D1"],
            "source_group": "central_C2",
            "split": "stage0a_dev",
        },
        {
            "trial_id": "S0A_DEV_03_dark_pawn_D2_D1",
            "piece_type": "pawn",
            "color": "dark",
            "src": "D2",
            "dst": "D1",
            "occupied_neighbors": ["C1", "B1"],
            "source_group": "central_D2",
            "split": "stage0a_dev",
        },
        {
            "trial_id": "S0A_DEV_04_dark_pawn_B2_B1",
            "piece_type": "pawn",
            "color": "dark",
            "src": "B2",
            "dst": "B1",
            "occupied_neighbors": ["C1", "D1"],
            "source_group": "comparison_B2_high_baseline_edge_angle",
            "split": "stage0a_dev",
        },
        {
            "trial_id": "S0A_DEV_05_dark_pawn_C3_C2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "C3",
            "dst": "C2",
            "occupied_neighbors": ["B2", "D2"],
            "source_group": "mid_reach_fileC",
            "split": "stage0a_dev",
        },
        {
            "trial_id": "S0A_DEV_06_dark_pawn_D3_D2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "D3",
            "dst": "D2",
            "occupied_neighbors": ["C2", "E2"],
            "source_group": "mid_reach_fileD",
            "split": "stage0a_dev",
        },
        {
            "trial_id": "S0A_DEV_07_dark_pawn_F2_E2",
            "piece_type": "pawn",
            "color": "dark",
            "src": "F2",
            "dst": "E2",
            "occupied_neighbors": ["E1", "D2"],
            "source_group": "mid_bearing_fileF",
            "split": "stage0a_dev",
        },
    ]
    # Note: S0A_DEV_01 (dark pawn C1->C2) differs in color from S0A_HO_03 (light pawn C1->C2);
    # let's make S0A_DEV_01 use C1->B1 instead so even (src, dst) pairs are 100% disjoint from S0A_HO!
    s0a_dev_cells[0]["trial_id"] = "S0A_DEV_01_dark_pawn_C1_B1"
    s0a_dev_cells[0]["dst"] = "B1"
    s0a_dev_cells[0]["occupied_neighbors"] = ["C2", "D1"]

    for dev in s0a_dev_cells:
        assert (dev["src"], dev["dst"]) not in existing_ho_src_dst, (
            f"Dev cell {dev['trial_id']} overlaps HO_01..HO_06!"
        )
        assert (dev["src"], dev["dst"]) not in s0a_ho_src_dst, (
            f"Dev cell {dev['trial_id']} overlaps S0A_HO test-only routes!"
        )

    # Non-contact targeting qualification cells (ZERO pieces in path!)
    nc_squares = ["C1", "C2", "D1", "D2", "B2", "C3", "C4", "E3", "A2", "A3", "F2", "G2"]
    s0a_non_contact_cells = [
        {
            "trial_id": f"S0A_NC_{idx:02d}_{sq}_empty_board",
            "square": sq,
            "square_color": "dark" if ((ord(sq[0]) - ord("A") + int(sq[1])) % 2 == 0) else "light",
            "checkpoints_z_above_board_mm": [50.0, 35.0, 20.0, 8.0],
            "phases_scored": [
                "pre_open_closed_ref",
                "post_open_settled",
                "crown_crossing_35mm",
                "widest_feature_20mm",
                "pre_close_grasp_8mm",
            ],
            "base_range_mm": pawn_screening[sq]["base_range_mm"],
            "base_bearing_deg": pawn_screening[sq]["base_bearing_deg"],
            "min_independent_descents": 5,
            "pieces_in_path": False,
            "screened_supported": _is_supported(sq),
        }
        for idx, sq in enumerate(nc_squares, start=1)
    ]

    supplement_payload = {
        "schema": f"{STAGE0A_SCHEMA}.disjoint_pickup_supplement",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "proof_class": "offline_frozen_pickup_protocol_supplement",
        "hardware_authority": False,
        "linked_existing_campaign": {
            "staged_validation_matrix_sha256": frozen_manifest["staged_validation_matrix_sha256"],
            "frozen_held_out_routes_sha256": frozen_manifest["frozen_held_out_routes_sha256"],
            "frozen_held_out_count": frozen_manifest["frozen_held_out_count"],
        },
        "disjointness_verification": {
            "checked_against_existing_ho_routes": [r["route_id"] for r in existing_ho],
            "s0a_ho_vs_existing_ho_src_dst_overlaps": overlap_src_dst,
            "s0a_ho_vs_existing_ho_full_overlaps": overlap_full,
            "s0a_dev_vs_existing_ho_and_s0a_ho_overlaps": [],
            "disjoint_verified": True,
        },
        "placement_isolation_contract": {
            "pre_place_controller_mode": "baseline",
            "between_run_bias_comp_xy_m": [0.0, 0.0],
            "rule": "Keep placement controller strictly unchanged during Stage 0A pickup comparisons to isolate pickup effects. If jaw targeting improves without settled placement improvement, audit release behavior before tightening pickup gap.",
        },
        "sequential_ablation_order": [
            "arm_0_baseline_midpoint_fixed_roll_joint",
            "arm_1_fixed_pad_targeting_only_joint",
            "arm_2_fixed_pad_plus_row_alignment_joint",
            "arm_3_fixed_pad_row_alignment_cartesian_plus_gated_post_open_vision",
        ],
        "required_logged_fields_per_trial": [
            "trial_id",
            "session_block_id",
            "calibration_sha256",
            "arm_strategy",
            "piece_type",
            "piece_color",
            "facing_orientation",
            "src_square",
            "dst_square",
            "base_range_mm",
            "base_bearing_deg",
            "raw_frame_paths_and_timestamps_ms",
            "association_confidence",
            "desired_and_measured_joints_deg",
            "wrist_roll_deg",
            "pitch_deg",
            "fixed_edge_vs_row_deg",
            "opening_vs_rank_deg",
            "jaw_tilt_from_vertical_deg",
            "fixed_side_toward_robot",
            "signed_board_offsets_tangent_open_z_mm",
            "trial_max_separation_loss_mm",
            "premature_touch_before_close",
            "piece_motion_before_close_mm",
            "min_swept_clearance_mm",
            "grasp_band_fixed_gap_before_close_mm",
            "grasp_tilt_deg",
            "catch_and_drop_outcome",
            "collateral_neighbor_motion_mm",
            "settled_placement_bias_and_within_cell_variation_mm",
            "refusal_flag_and_reason",
        ],
        "supported_lateral_extremes_from_screening": lateral_candidates,
        "stages": {
            "stage_0a_1_non_contact_targeting_accuracy": {
                "requires_fresh_operator_confirmation": True,
                "prerequisite_blockers": [
                    "UNRES_01_rubber_pad_geometry",
                    "UNRES_02_board_thickness_and_3d_plane",
                    "UNRES_05_side_camera_rank2plus_v_cut_and_wrist_cam_sync",
                ],
                "cells": s0a_non_contact_cells,
            },
            "stage_0a_2_isolated_pickup_ablation_dev": {
                "requires_fresh_operator_confirmation": True,
                "gated_on": "Stage 0A-1 qualified one-sided 95% U_bound per reach/bearing group AND caliper-verified piece profiles (UNRES_03)",
                "design": "Randomized matched pairs with identical initial staging; between-run compensation estimated ONLY from eligible stage_0a_2 trials; zero tuning on HO_01..HO_06 or S0A_HO_01..10.",
                "cells": s0a_dev_cells,
            },
            "stage_0a_3_frozen_disjoint_pickup_test_only": {
                "requires_fresh_operator_confirmation": True,
                "split": "stage0a_frozen_test_only",
                "frozen_before_pickup_fitting": True,
                "routes": s0a_frozen_test_only,
            },
        },
    }
    supplement_path = OUT_DIR / "stage0a_disjoint_pickup_supplement.json"
    supplement_path.write_text(
        json.dumps(supplement_payload, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Separately versioned frozen Stage 0A manifest
    s0a_module_path = REPO_ROOT / "src/sim2claw/bench_pickup_stage0a.py"
    manifest_s0a = {
        "schema": "sim2claw.stage0a_frozen_pickup_manifest.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "proof_class": "offline_frozen_pickup_protocol_manifest",
        "hardware_authority": False,
        "stage0a_module_path": "src/sim2claw/bench_pickup_stage0a.py",
        "stage0a_module_schema": STAGE0A_SCHEMA,
        "stage0a_module_sha256": sha256_file(s0a_module_path),
        "stage0a_disjoint_supplement_sha256": sha256_file(supplement_path),
        "stage0a_frozen_test_only_routes_sha256": canonical_json_sha256(s0a_frozen_test_only),
        "stage0a_frozen_test_only_count": len(s0a_frozen_test_only),
        "stage0a_study_report_sha256": sha256_file(study_path),
        "stage0a_z_and_height_reconciliation_sha256": sha256_file(z_and_h_path),
        "preserved_existing_campaign_digests": {
            "frozen_protocol_manifest_sha256": sha256_file(frozen_manifest_path),
            "staged_validation_matrix_sha256": sha256_file(matrix_path),
            "metrology_scorer_sha256": sha256_file(scorer_path),
            "active_daylight_calibration_sha256": frozen_manifest["active_daylight_calibration_sha256"],
        },
        "non_negotiable_gates": [
            "Keep placement policy fixed (baseline, zero between-run bias comp) across Stage 0A pickup comparisons.",
            "Never allow short visual height estimates to shrink verified crown envelopes.",
            "Never use the 0.67 mm drawing-arm repeatability metric as a clearance margin.",
            "Never count frames within one descent as independent trials; compute one-sided 95% upper bound on trial-max separation loss.",
            "Never apply blind lateral visual trim while any pad surface is below the verified obstacle ceiling.",
            "Zero tuning or bias updates on HO_01..HO_06 or S0A_HO_01..10.",
            "Keep RAW_TOLERANCE=6, strict default sync_stale_goals=False, body_excursion_limit_deg=180 deg, and all SyncRoute/gateway interlocks intact.",
        ],
    }
    manifest_s0a_path = OUT_DIR / "stage0a_frozen_pickup_manifest.json"
    manifest_s0a_path.write_text(json.dumps(manifest_s0a, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    print("=== STAGE 0A FIXED-JAW PICKUP STUDY BUILT ===")
    print(f"Output dir: {OUT_DIR}")
    print(
        f"Z reconciliation: camera={z_rec['camera_board_top_z_mm']} mm vs model={z_rec['model_board_top_z_mm']} mm "
        f"(delta={z_rec['total_camera_minus_model_z_mm']:+.2f} mm; Run10 C1 XY-bias={z_rec['components']['estimate_board_top_z_xy_mismatch_bias_mm']['bias_mm']:+.2f} mm)"
    )
    print(f"Screened {len(pawn_screening)} pawn sources + {len(multipiece_screening)} multi-piece sources:")
    for sq in ("C1", "C2", "D1", "D2", "B2", "C3", "C4", "E3", "A2", "A3", "F2", "G2", "H1", "F3", "A4", "B4", "D4"):
        r = pawn_screening[sq]
        b = r["strategies"]["baseline_midpoint_fixed_roll_joint"]
        c = r["strategies"]["cand3_fixed_pad_row_aligned_cartesian"]
        print(
            f"  {sq:2s} range={r['base_range_mm']:5.1f}mm bear={r['base_bearing_deg']:+6.1f}deg | "
            f"base_ang={b.get('fixed_edge_vs_row_deg')}deg(p={b.get('pitch_deg')}) -> "
            f"cand3_ok={c.get('feasible')} ang={c.get('fixed_edge_vs_row_deg')}deg p={c.get('pitch_deg')} "
            f"roll={c.get('wrist_roll_deg')} xy_span={c.get('fixed_xy_span_below_crown_mm')}mm "
            f"gap_cur5={r['smallest_gap_pre_qualification_5mm_bound']['selected_target_gap_mm']} "
            f"gap_sens2={r['smallest_gap_post_qual_sensitivity_2mm_bound']['selected_target_gap_mm']} "
            f"flags={r['flags']}"
        )
    print(f"Disjoint S0A_HO routes: {len(s0a_frozen_test_only)} (0 overlaps with HO_01..HO_06)")
    print(f"Stage 0A manifest SHA-256: {sha256_file(manifest_s0a_path)}")


if __name__ == "__main__":
    main()
