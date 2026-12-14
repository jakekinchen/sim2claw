"""Offline unit tests for frozen placement metrology, separated bias learning, and adaptive_v2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from sim2claw.bench_closed_loop import BenchCameraCalibration, fit_camera_projection
from sim2claw.bench_placement_metrology import (
    DRAWING_ARM_REPEAT_REF_MM,
    RULER_PAWN_BASE_RADIUS_MM,
    RULER_SQUARE_PITCH_FILE_MM,
    RULER_SQUARE_PITCH_RANK_MM,
    PlacementBiasEstimator,
    compute_repeatability_and_accuracy_stats,
    measure_collateral_neighbor_shifts,
    measure_settled_piece_ov_independent,
    scorer_sha256,
    size_repeats_from_pilot_variance,
    summarize_camera_frame_latency,
)
from sim2claw.bench_vision_adapt import (
    PrePlaceServoState,
    solve_pre_place_xy_correction,
    solve_pre_place_xy_correction_adaptive,
)


def _synthetic_board_and_homography() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic angled overhead chessboard image with exact known H_board_to_ov."""
    # Map (d_file, d_rank) centered at C2=(0,0) with realistic perspective & ~2.5 x 1.9 px/mm scale
    src_fr = np.array([[-2.0, -1.0], [3.0, -1.0], [3.0, 4.0], [-2.0, 4.0]], dtype=np.float64)
    dst_uv = np.array([[1160.0, 500.0], [640.0, 520.0], [670.0, 140.0], [1130.0, 130.0]], dtype=np.float64)
    H_b2o = cv2.getPerspectiveTransform(src_fr.astype(np.float32), dst_uv.astype(np.float32)).astype(np.float64)
    H_o2b = np.linalg.inv(H_b2o)

    img = np.full((1080, 1920, 3), 130, dtype=np.uint8)
    for df in range(-2, 4):
        for dr in range(-1, 5):
            # Realistic light (~195) and dark (~108) wooden squares
            col = (182, 195, 212) if (df + dr) % 2 == 0 else (98, 108, 128)
            corners = np.array(
                [[[df - 0.5, dr - 0.5]], [[df + 0.5, dr - 0.5]], [[df + 0.5, dr + 0.5]], [[df - 0.5, dr + 0.5]]],
                dtype=np.float64,
            )
            poly = np.round(cv2.perspectiveTransform(corners, H_b2o).reshape(-1, 2)).astype(np.int32)
            cv2.fillConvexPoly(img, poly, col)
    return img, H_b2o, H_o2b


def test_independent_base_rim_scorer_known_offsets_dark_and_light_and_rejections() -> None:
    """Recover known mm & square-fraction offsets on dark & light squares; reject invalid fits."""
    img, H_b2o, H_o2b = _synthetic_board_and_homography()
    assert len(scorer_sha256()) == 64

    # Draw a dark pawn on C2 (light square, df=0, dr=0) shifted by exact (+3.2 mm file, +5.4 mm rank)
    # with realistic tall head leaning north (+rank) by another 9 mm to prove base-rim ignores head lean!
    true_df_mm, true_dr_mm = 3.2, 5.4
    r_base_mm = RULER_PAWN_BASE_RADIUS_MM
    img_dark = img.copy()
    angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    base_fr = np.column_stack(
        [
            (true_df_mm + r_base_mm * np.cos(angles)) / RULER_SQUARE_PITCH_FILE_MM,
            (true_dr_mm + r_base_mm * np.sin(angles)) / RULER_SQUARE_PITCH_RANK_MM,
        ]
    ).reshape(-1, 1, 2)
    base_poly = np.round(cv2.perspectiveTransform(base_fr, H_b2o).reshape(-1, 2)).astype(np.int32)
    cv2.fillPoly(img_dark, [base_poly], (24, 24, 28))
    # Draw tall head projected +9 mm north (+rank) in perspective!
    head_fr = np.array([[[true_df_mm / RULER_SQUARE_PITCH_FILE_MM, (true_dr_mm + 9.0) / RULER_SQUARE_PITCH_RANK_MM]]])
    head_uv = cv2.perspectiveTransform(head_fr, H_b2o)[0, 0]
    cv2.circle(img_dark, (int(round(head_uv[0])), int(round(head_uv[1]))), 14, (24, 24, 28), -1)

    m = measure_settled_piece_ov_independent(
        img_dark,
        "C2",
        H_board_to_ov=H_b2o,
        H_ov_to_board=H_o2b,
        piece_color="dark",
        fixed_base_radius_mm=r_base_mm,
    )
    assert m["status"] == "ok"
    assert abs(m["board_df_dr_mm"][0] - true_df_mm) < 1.0
    assert abs(m["board_df_dr_mm"][1] - true_dr_mm) < 1.0
    assert abs(m["board_df_dr_squares"][0] - true_df_mm / RULER_SQUARE_PITCH_FILE_MM) < 0.025
    assert abs(m["board_df_dr_squares"][1] - true_dr_mm / RULER_SQUARE_PITCH_RANK_MM) < 0.025

    # Empty square -> explicit miss (never fabricated)
    m_empty = measure_settled_piece_ov_independent(img, "D1", H_board_to_ov=H_b2o, H_ov_to_board=H_o2b)
    assert m_empty["status"] == "miss"

    # Ill-conditioned / singular homography -> explicit rejection (NO 1e11 mm garbage!)
    bad_H = np.array([[1e-12, 0.0, 0.0], [0.0, 1e-12, 0.0], [0.0, 0.0, 1.0]])
    m_bad = measure_settled_piece_ov_independent(img_dark, "C2", H_board_to_ov=bad_H, H_ov_to_board=bad_H)
    assert m_bad["status"] == "ambiguous_homography_conditioning"

    # Shared-grid collateral check rejects implausible shifts and keeps clean small shifts
    coll = measure_collateral_neighbor_shifts(
        img_dark, img_dark, [("C2", "dark"), ("D1", "dark")], H_board_to_ov=H_b2o, H_ov_to_board=H_o2b
    )
    assert coll["C2"]["status"] == "ok" and coll["C2"]["shift_radial_mm"] < 0.01
    assert coll["D1"]["status"] == "ambiguous_or_miss"


def test_repeatability_stats_singleton_unavailable_block_bootstrap_and_sizing() -> None:
    """Enforce singleton scatter unavailable, conditional chi2 caveat, block bootstrap, and sizing."""
    # Singleton MUST report unavailable (None), NEVER 0.0!
    s1 = compute_repeatability_and_accuracy_stats([[2.0, -3.0]], n_total_attempts=2)
    assert s1["scatter_status"] == "unavailable_singleton"
    assert s1["within_condition_radial_rms_mm"] is None
    assert s1["within_condition_radial_sd_mm"] is None
    assert s1["coverage_rate"] == 0.5

    # Multi-block sample with session drift + anisotropy
    pts = [
        [0.1, 1.0], [0.3, 1.2], [-0.1, 0.9], [0.2, 1.1],
        [0.4, 2.5], [0.2, 2.7], [0.5, 2.4], [0.3, 2.6],
    ]
    blocks = ["b1", "b1", "b1", "b1", "b2", "b2", "b2", "b2"]
    s8 = compute_repeatability_and_accuracy_stats(pts, block_ids=blocks, seed=0)
    assert s8["scatter_status"] == "ok"
    assert s8["anisotropy_ratio"] > 2.0
    assert s8["block_bootstrap_radial_rms_ci95_mm"] is not None
    assert "conditional_isotropic_gaussian_chi2_ci95_mm" in s8

    # Pilot variance sizing matches exact chi-square bounds from peer cross-check
    sz_52 = size_repeats_from_pilot_variance(0.52, target_upper_ci_mm=DRAWING_ARM_REPEAT_REF_MM)
    assert sz_52["feasible_within_max_n"] is True
    assert 16 <= sz_52["n_to_prove_below_target"] <= 24
    sz_60 = size_repeats_from_pilot_variance(0.60, target_upper_ci_mm=DRAWING_ARM_REPEAT_REF_MM, max_n=60)
    assert sz_60["feasible_within_max_n"] is False
    assert sz_60["n_to_prove_below_target"] is None


def test_camera_latency_summary_from_jsonl(tmp_path: Path) -> None:
    """Summarize host_monotonic_s - source_pts_s latency proxy accurately."""
    f = tmp_path / "frames.jsonl"
    rows = [
        {"frame": i, "source_pts_s": 100.0 + 0.033 * i, "host_monotonic_s": 100.0 + 0.033 * i + 0.055 + 0.002 * (i % 5)}
        for i in range(40)
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    lat = summarize_camera_frame_latency(f)
    assert lat["status"] == "ok" and lat["n"] == 40
    assert 55.0 <= lat["median_ms"] <= 63.0
    assert lat["p95_ms"] >= lat["median_ms"] >= lat["p05_ms"]


def test_placement_bias_estimator_separation_and_held_out_refusal() -> None:
    """Between-run bias estimator refuses held_out, ambiguous observations, and post-freeze updates."""
    est = PlacementBiasEstimator(max_abs_bias_mm=3.5, prior_strength=2.0)
    with pytest.raises(ValueError, match="held-out"):
        est.record_outcome([1.0, -2.0], cell_key="E3", split="held_out")
    with pytest.raises(ValueError, match="non-ok"):
        est.record_outcome([1.0, -2.0], cell_key="C2", split="train", observation_status="ambiguous_base_fit")

    for _ in range(6):
        est.record_outcome([0.5, -5.0], cell_key="C2", split="pilot", observation_status="ok")
    comp = est.estimate_compensation_mm(cell_key="C2")
    assert comp["clamped"] is True
    assert math.hypot(*comp["compensation_xy_mm"]) == pytest.approx(3.5, abs=0.02)
    assert comp["compensation_xy_mm"][1] > 0.0  # compensates negative Y bias positively!

    est.freeze()
    with pytest.raises(ValueError, match="frozen"):
        est.record_outcome([0.0, 0.0], cell_key="C2", split="train")


def test_adaptive_v2_pre_place_confidence_weighting_and_sign_reversal_guard() -> None:
    """Verify cross-view e1 consistency shrinks biased overhead jaw proxy, and sign reversal shrinks/stops."""
    pts_3d = np.array(
        [
            [-0.12, 0.76, 0.8225], [0.12, 0.76, 0.8225], [0.12, 0.50, 0.8225], [-0.12, 0.50, 0.8225],
            [-0.08, 0.72, 0.92], [0.08, 0.72, 0.92], [0.08, 0.54, 0.92], [-0.08, 0.54, 0.92],
        ],
        dtype=np.float64,
    )
    uv_ov = np.column_stack([
        960.0 - (pts_3d[:, 0] + 0.04) * 2400.0 + (pts_3d[:, 1] - 0.66) * 1100.0,
        420.0 + (pts_3d[:, 1] - 0.66) * 1600.0 - (pts_3d[:, 2] - 0.8225) * 1700.0,
    ])
    uv_83 = np.column_stack([
        820.0 - (pts_3d[:, 0] + 0.04) * 2900.0 - (pts_3d[:, 1] - 0.66) * 1800.0,
        660.0 - (pts_3d[:, 2] - 0.8225) * 3400.0,
    ])
    cal = BenchCameraCalibration(
        projections={
            "logitech_overhead": fit_camera_projection(pts_3d, uv_ov)["P"],
            "innomaker_833": fit_camera_projection(pts_3d, uv_83)["P"],
        },
        board_top_z_m=0.8225,
        reproj_rmse_px={"logitech_overhead": 0.4, "innomaker_833": 0.4},
        loo_3d_rmse_mm=0.9,
    )
    target = np.array([-0.04, 0.66, 0.8305])
    held_fk = np.array([-0.04, 0.66, 0.8545])

    # Case 1: 833 says pawn base is dead-center (du=0), while overhead jaw proxy has +14 px south bias!
    uv83_0 = cal.project("innomaker_833", [-0.04, 0.66, 0.8465])
    uvov_bias = cal.project("logitech_overhead", held_fk) + np.array([1.0, 14.0])
    det83 = {"u": float(uv83_0[0]), "v": float(uv83_0[1]), "area": 1800, "bbox": [0, 0, 48, 60]}
    detov = {"u": float(uvov_bias[0]), "v": float(uvov_bias[1]), "total_area": 900, "num_blobs": 1}

    d_base, _ = solve_pre_place_xy_correction(
        cal, held_pinch_fk=held_fk, place_ref_fk=held_fk, place_xyz=target, det_833_base=det83, det_ov_pink=detov
    )
    st = PrePlaceServoState(base_damping=0.72)
    d_v2, diag_v2 = solve_pre_place_xy_correction_adaptive(
        cal, held_pinch_fk=held_fk, place_ref_fk=held_fk, place_xyz=target,
        det_833_base=det83, det_ov_pink=detov, state=st, age_833_ms=55.0, age_ov_ms=66.0,
    )
    assert diag_v2["w_ov"] < 0.50
    assert float(np.linalg.norm(d_v2[:2])) < 0.60 * float(np.linalg.norm(d_base[:2]))

    # Case 2: Sign reversal on e1 shrinks gain 0.5x; second reversal stops axis completely!
    st2 = PrePlaceServoState(base_damping=0.72)
    det83_pos = {"u": float(uv83_0[0] - 12.0), "v": float(uv83_0[1]), "area": 1800, "bbox": [0, 0, 48, 60]}
    det83_neg = {"u": float(uv83_0[0] + 8.0), "v": float(uv83_0[1]), "area": 1800, "bbox": [0, 0, 48, 60]}
    det83_pos2 = {"u": float(uv83_0[0] - 6.0), "v": float(uv83_0[1]), "area": 1800, "bbox": [0, 0, 48, 60]}
    _, g0 = solve_pre_place_xy_correction_adaptive(
        cal, held_pinch_fk=held_fk, place_ref_fk=held_fk, place_xyz=target, det_833_base=det83_pos, det_ov_pink=None, state=st2
    )
    assert st2.gain_e1 == pytest.approx(0.72)
    _, g1 = solve_pre_place_xy_correction_adaptive(
        cal, held_pinch_fk=held_fk, place_ref_fk=held_fk, place_xyz=target, det_833_base=det83_neg, det_ov_pink=None, state=st2
    )
    assert st2.reversals_e1 == 1 and st2.gain_e1 == pytest.approx(0.36)
    assert "e1_sign_reversal_1" in g1["axis_events"]

    # verify_only MUST NOT mutate state or emit motion!
    snap_before = st2.snapshot()
    dv, gv = solve_pre_place_xy_correction_adaptive(
        cal, held_pinch_fk=held_fk, place_ref_fk=held_fk, place_xyz=target,
        det_833_base=det83_pos2, det_ov_pink=None, state=st2, verify_only=True,
    )
    assert float(np.linalg.norm(dv)) == 0.0 and st2.snapshot() == snap_before and gv["verify_only"] is True

    # Real 2nd reversal stops e1 cleanly
    d2, g2 = solve_pre_place_xy_correction_adaptive(
        cal, held_pinch_fk=held_fk, place_ref_fk=held_fk, place_xyz=target, det_833_base=det83_pos2, det_ov_pink=None, state=st2
    )
    assert st2.stopped_e1 is True and float(np.linalg.norm(d2)) == 0.0
