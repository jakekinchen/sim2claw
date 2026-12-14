"""Offline unit tests for Stage 0A fixed-jaw pickup metrology, alignment, and swept verification.

Strict offline scope: serial blocked, zero hardware/camera access, zero mutation of frozen files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sim2claw.bench_closed_loop import BenchCameraCalibration
from sim2claw.bench_pickup_stage0a import (
    FIXED_JAW_BODY_NAME,
    MOVING_JAW_BODY_NAME,
    PadSurfaceUncertainty,
    PieceProfileSection,
    VerifiedPieceEnvelope,
    build_descent_paths,
    build_local_board_frame,
    compute_descent_uncertainty_bound,
    evaluate_post_open_correction,
    get_verified_piece_envelope,
    inspect_jaw_pad_geometry,
    reconcile_camera_vs_model_z,
    resolve_piece_envelope_with_vision,
    select_smallest_supported_fixed_gap,
    sha256_file,
    solve_fixed_pad_aligned_ik,
    verify_swept_descent_envelope,
)
from sim2claw.bench_vision_adapt import square_to_xyz_m
from sim2claw.robot_bench import RobotKinematics


@pytest.fixture(scope="module")
def kin_and_cal() -> tuple[RobotKinematics, BenchCameraCalibration]:
    kin = RobotKinematics()
    cal = BenchCameraCalibration.load()
    return kin, cal


def test_local_board_frame_and_mechanism_identity(kin_and_cal):
    kin, cal = kin_and_cal
    bf = build_local_board_frame(kin, cal)

    # Orthonormal basis checks
    er = np.asarray(bf.e_row)
    eo = np.asarray(bf.e_open_pref)
    en = np.asarray(bf.e_normal)
    assert abs(float(np.linalg.norm(er)) - 1.0) < 1e-9
    assert abs(float(np.linalg.norm(eo)) - 1.0) < 1e-9
    assert abs(float(np.dot(er, eo))) < 1e-9
    assert abs(float(np.dot(er, en))) < 1e-9

    # Base-frame polar coordinates distinguish reach vs bearing
    c1_p = bf.square_base_polar("C1", cal)
    c4_p = bf.square_base_polar("C4", cal)
    b2_p = bf.square_base_polar("B2", cal)
    assert c4_p["base_range_mm"] > c1_p["base_range_mm"] + 100.0
    assert abs(c4_p["base_bearing_deg"] - c1_p["base_bearing_deg"]) < 10.0
    assert abs(b2_p["base_bearing_deg"] - c1_p["base_bearing_deg"]) > 10.0

    # Mechanism-verified fixed vs moving side at C1 grasp
    c1_xyz = square_to_xyz_m("C1", cal=cal, height_above_board_m=0.008)
    sol = solve_fixed_pad_aligned_ik(
        kin,
        c1_xyz,
        bf,
        targeting_mode="pinch_midpoint",
        align_edge_to_row=False,
        fixed_wrist_roll_deg=-15.0,
        gripper_pct=26.0,
        route=kin.route,
    )
    assert sol["feasible"] is True
    g = sol["geometry"]
    assert g["mechanism_verified_fixed_body"] == FIXED_JAW_BODY_NAME
    assert g["mechanism_verified_moving_body"] == MOVING_JAW_BODY_NAME
    assert g["fixed_side_toward_robot"] is True
    assert g["fixed_tip_base_range_mm"] < g["moving_tip_base_range_mm"]
    # Three separate orientation metrics must all exist independently
    assert "fixed_edge_vs_row_deg" in g
    assert "opening_vs_rank_deg" in g
    assert "jaw_tilt_from_vertical_deg" in g
    assert g["fixed_edge_vs_row_deg"] < 6.0


def test_row_parallel_alignment_fixes_b2_angle_and_keeps_fixed_toward_robot(kin_and_cal):
    kin, cal = kin_and_cal
    bf = build_local_board_frame(kin, cal)
    b2_xyz = square_to_xyz_m("B2", cal=cal, height_above_board_m=0.008)

    # Baseline fixed wrist_roll = -15 deg produces ~14 deg edge misalignment on B2
    base = solve_fixed_pad_aligned_ik(
        kin,
        b2_xyz,
        bf,
        targeting_mode="pinch_midpoint",
        align_edge_to_row=False,
        fixed_wrist_roll_deg=-15.0,
        gripper_pct=26.0,
        route=kin.route,
    )
    assert base["feasible"] is True
    assert base["geometry"]["fixed_edge_vs_row_deg"] > 10.0

    # Joint wrist_roll + pitch alignment drives fixed_edge_vs_row_deg near 0 deg
    aligned = solve_fixed_pad_aligned_ik(
        kin,
        b2_xyz,
        bf,
        targeting_mode="fixed_pad_offset",
        target_fixed_gap_mm=4.0,
        piece_grasp_radius_upper_mm=8.5,
        align_edge_to_row=True,
        gripper_pct=26.0,
        route=kin.route,
    )
    assert aligned["feasible"] is True
    assert aligned["geometry"]["fixed_edge_vs_row_deg"] < 1.0
    assert aligned["geometry"]["fixed_side_toward_robot"] is True
    # Fixed pad inside surface should sit near -(8.5 + 4.0) = -12.5 mm along opening_rank_mm
    off = aligned["geometry"]["fixed_inside_upper_offset_from_ref_mm"]
    assert abs(off["opening_rank_mm"] - (-12.5)) < 1.5
    assert abs(off["tangent_row_mm"]) < 1.5


def test_short_vision_height_never_shrinks_verified_crown_envelope():
    pawn = get_verified_piece_envelope("pawn")
    for short_h in (26.7, 27.4, 8.2):
        res = resolve_piece_envelope_with_vision(pawn, vision_est_height_mm=short_h)
        assert res["envelope_shrunk_by_vision"] is False
        assert res["vision_height_underreported"] is True
        assert res["effective_crown_clearance_height_mm"] == pytest.approx(pawn.max_height_upper_mm)

    # Taller visual reading CAN expand envelope conservatively, never shrink
    tall = resolve_piece_envelope_with_vision(pawn, vision_est_height_mm=42.0)
    assert tall["envelope_shrunk_by_vision"] is False
    assert tall["envelope_expanded_by_vision"] is True
    assert tall["effective_crown_clearance_height_mm"] == pytest.approx(42.0)


def test_crown_overhang_limits_minimum_feasible_fixed_gap(kin_and_cal):
    """If a piece's crown overhangs its narrower grasp neck, min feasible fixed gap must respect the crown."""
    kin, cal = kin_and_cal
    bf = build_local_board_frame(kin, cal)
    c2_base = square_to_xyz_m("C2", cal=cal, height_above_board_m=0.0)

    # Construct synthetic mushroom/overhanging piece: narrow grasp neck (6 mm), wide crown (12 mm)!
    overhang_piece = VerifiedPieceEnvelope(
        piece_type="synthetic_mushroom_test",
        height_mm=35.0,
        height_uncertainty_mm=0.5,
        base_radius_mm=9.0,
        radius_uncertainty_mm=0.5,
        grasp_z_min_mm=6.0,
        grasp_z_max_mm=14.0,
        grasp_nominal_z_mm=8.0,
        sections=(
            PieceProfileSection("base", 0.0, 5.0, 9.0),
            PieceProfileSection("narrow_neck", 5.0, 20.0, 6.0),
            PieceProfileSection("wide_overhanging_crown", 20.0, 35.0, 12.0),
        ),
        provenance_status="synthetic_test_fixture",
        height_and_base_measured=True,
        intermediate_bands_measured=True,
    )
    assert overhang_piece.crown_overhang_above_grasp_mm() == pytest.approx(6.0)

    pad_u = PadSurfaceUncertainty(
        rubber_thickness_nominal_mm=1.5,
        rubber_thickness_max_mm=1.5,
        rubber_tip_overhang_z_max_mm=1.5,
        provenance_status="synthetic_test_fixture",
    )
    # Try a tight 2.0 mm grasp gap — must be REJECTED because the fixed pad sweeps through the +6 mm crown overhang!
    built_tight = build_descent_paths(
        kin,
        c2_base,
        overhang_piece,
        bf,
        targeting_mode="fixed_pad_offset",
        target_fixed_gap_mm=2.0,
        open_grip_pct=34.0,
        align_edge_to_row=True,
        pad_uncertainty=pad_u,
        route=kin.route,
    )
    assert built_tight["feasible"] is True
    swept_tight = verify_swept_descent_envelope(
        kin,
        built_tight["cartesian_path_deg"],
        c2_base,
        overhang_piece,
        bf,
        pad_uncertainty=pad_u,
        uncertainty_bound_mm=1.5,
        board_z_uncertainty_mm=1.0,
    )
    assert swept_tight["passed"] is False
    assert any("fixed_pad_swept_clearance_violation" in b for b in swept_tight["blockers"])

    # Selector must refuse tight gaps and pick a gap >= crown overhang + margin!
    sel = select_smallest_supported_fixed_gap(
        kin,
        c2_base,
        overhang_piece,
        bf,
        candidate_gaps_mm=(2.0, 4.0, 6.0, 8.5, 10.0),
        candidate_open_grips_pct=(34.0, 38.0),
        uncertainty_bound_mm=1.5,
        board_z_uncertainty_mm=1.0,
        pad_uncertainty=pad_u,
        route=kin.route,
    )
    assert sel["repeatability_0_67mm_used_as_margin"] is False
    if sel["feasible"]:
        assert sel["selected"]["target_fixed_gap_mm"] >= 8.5


def test_descent_uncertainty_bound_rejects_sparse_and_duplicate_frames():
    # Single trial with 50 frames is STILL n=1 -> must be UNQUALIFIED!
    sparse = compute_descent_uncertainty_bound(
        [{"trial_id": "T01", "separation_losses_mm": [0.5] * 50}],
        min_independent_trials_for_qualification=5,
    )
    assert sparse["qualified"] is False
    assert sparse["n_independent_trials"] == 1
    assert sparse["total_frames_collapsed"] == 50
    assert sparse["repeatability_0_67mm_used_as_margin"] is False
    assert sparse["recommended_uncertainty_bound_mm"] >= 5.0

    # Duplicate trial_id (trying to pass frames as separate trials) must raise ValueError!
    with pytest.raises(ValueError, match="Duplicate trial_id"):
        compute_descent_uncertainty_bound(
            [
                {"trial_id": "T01", "separation_losses_mm": [0.4]},
                {"trial_id": "T01", "separation_losses_mm": [0.6]},
            ]
        )

    # 6 independent trials -> qualified one-sided 95% upper prediction bound >= worst trial max
    trials = [
        {"trial_id": f"T0{i}", "separation_losses_mm": [0.3, 0.8 + 0.1 * i, 0.5]}
        for i in range(1, 7)
    ]
    qual = compute_descent_uncertainty_bound(
        trials,
        unmodeled_geometry_bias_mm=0.4,
        timing_and_interp_budget_mm=0.5,
        min_independent_trials_for_qualification=5,
    )
    assert qual["qualified"] is True
    assert qual["n_independent_trials"] == 6
    assert qual["observed_trial_max_worst_mm"] == pytest.approx(1.4)
    assert qual["recommended_uncertainty_bound_mm"] > 1.4 + 0.9
    assert qual["repeatability_0_67mm_used_as_margin"] is False


def test_post_open_correction_gates_straddling_stale_occluded_and_inconsistent():
    pawn = get_verified_piece_envelope("pawn")

    # 1) Refuses any lateral correction while straddling the piece (below 35.5 + 6 = 41.5 mm)
    straddle = evaluate_post_open_correction(
        lowest_pad_z_above_board_mm=28.0,
        envelope=pawn,
        wrist_delta_xy_mm=[1.0, 0.5],
        independent_delta_xy_mm=[1.1, 0.4],
        wrist_age_ms=40.0,
        independent_age_ms=60.0,
        wrist_confidence=0.9,
        independent_confidence=0.9,
        vision_est_height_mm=8.2,  # Short vision height MUST NOT lower the obstacle ceiling!
    )
    assert straddle["accepted"] is False
    assert "below_obstacle_envelope" in straddle["rejection_reason"]
    assert straddle["obstacle_ceiling_mm"] == pytest.approx(41.5)

    # 2) Refuses stale observation
    stale = evaluate_post_open_correction(
        lowest_pad_z_above_board_mm=48.0,
        envelope=pawn,
        wrist_delta_xy_mm=[1.0, 0.5],
        independent_delta_xy_mm=[1.0, 0.5],
        wrist_age_ms=310.0,
        independent_age_ms=50.0,
        wrist_confidence=0.9,
        independent_confidence=0.9,
    )
    assert stale["accepted"] is False
    assert "stale_observation" in stale["rejection_reason"]

    # 3) Refuses inconsistent wrist vs side/overhead views
    inconsistent = evaluate_post_open_correction(
        lowest_pad_z_above_board_mm=48.0,
        envelope=pawn,
        wrist_delta_xy_mm=[3.0, 0.0],
        independent_delta_xy_mm=[-3.0, 0.0],
        wrist_age_ms=40.0,
        independent_age_ms=50.0,
        wrist_confidence=0.9,
        independent_confidence=0.9,
    )
    assert inconsistent["accepted"] is False
    assert "inconsistent_views" in inconsistent["rejection_reason"]

    # 4) Refuses occluded/missing view
    occluded = evaluate_post_open_correction(
        lowest_pad_z_above_board_mm=48.0,
        envelope=pawn,
        wrist_delta_xy_mm=[1.0, 0.0],
        independent_delta_xy_mm=None,
        wrist_age_ms=40.0,
        independent_age_ms=50.0,
        wrist_confidence=0.9,
        independent_confidence=0.9,
    )
    assert occluded["accepted"] is False
    assert "occluded_or_missing_view" in occluded["rejection_reason"]

    # 5) Accepts clean bounded correction above envelope and mandates full sweep recheck
    good = evaluate_post_open_correction(
        lowest_pad_z_above_board_mm=48.0,
        envelope=pawn,
        wrist_delta_xy_mm=[1.8, -1.2],
        independent_delta_xy_mm=[1.4, -0.8],
        wrist_age_ms=45.0,
        independent_age_ms=65.0,
        wrist_confidence=0.85,
        independent_confidence=0.85,
    )
    assert good["accepted"] is True
    assert good["requires_full_remaining_sweep_recheck"] is True
    assert abs(good["applied_delta_xy_mm"][0] - 1.6) < 0.05
    assert abs(good["applied_delta_xy_mm"][1] - (-1.0)) < 0.05


def test_camera_vs_model_z_reconciliation_and_v_board_cut_audit(kin_and_cal):
    kin, cal = kin_and_cal
    gyroid_path = Path("/Users/kelly/Developer/Gyroid/configs/physical_workstation_3d_v1.json")
    rec = reconcile_camera_vs_model_z(
        kin,
        cal,
        gyroid_workstation_path=gyroid_path if gyroid_path.exists() else None,
        run10_c1_v_bot_px=663.0,
    )
    assert rec["absolute_z_clearance_certified"] is False
    assert abs(rec["total_camera_minus_model_z_mm"] - 22.605) < 0.1
    assert rec["components"]["estimate_board_top_z_xy_mismatch_bias_mm"]["bias_mm"] > 2.5
    # Rank 2+ squares suffer large v_board_cut bottom clipping
    assert rec["v_board_cut_rank_clipping_audit"]["C1"]["bottom_clipped_px"] == 0.0
    assert rec["v_board_cut_rank_clipping_audit"]["C2"]["bottom_clipped_px"] > 20.0
    assert rec["v_board_cut_rank_clipping_audit"]["E3"]["bottom_clipped_px"] > 40.0
    assert rec["v_board_cut_rank_clipping_audit"]["C4"]["bottom_clipped_px"] > 65.0


def test_frozen_campaign_manifest_and_metrology_untouched():
    """Verify Stage 0A additions leave the frozen placement manifest and scorer byte-identical."""
    root = Path(__file__).resolve().parents[1]
    manifest_path = (
        root
        / "runs/qualification/c2-pawn-dec13/neon-ready-to-run/precision_campaign_dec14"
        / "frozen_protocol_manifest.json"
    )
    if not manifest_path.exists():
        pytest.skip("Frozen campaign manifest not present in checkout.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scorer_path = root / manifest["metrology_scorer_path"]
    assert sha256_file(scorer_path) == manifest["metrology_scorer_sha256"]
    matrix_path = manifest_path.parent / "staged_validation_matrix.json"
    assert sha256_file(matrix_path) == manifest["staged_validation_matrix_sha256"]
