"""Offline unit, negative, real-footage, and MockArmBus regression tests for wrist_lowlight.

Strictly OFFLINE: zero hardware, live controller, live camera, lighting, or network access.
Verifies:
  1. Offline boundary & API contract (`hardware_authority=False`, input/prior validation,
     no error swallowing).
  2. Normal-light pass-through parity with unmodified `wrist_observer.py` (brighter stills,
     gain-amplified clean dim frames, and raw 1x tear dropouts).
  3. Real `P90=62, contrast=53` Attempt 1 5-JPEG stack estimation, honest correlated-frame
     uncertainty floor (never `1 / sqrt(N)`), and bright-vs-dimmed self-consistency.
  4. Exhaustive synthetic negative vetoes (dark, flat contrast, overexposed, blur, color
     cast, occluded/nonuniform finger, missing pad, occluded pawn, displaced jaw, torn
     frame, pose drift, duplicate seq, scene motion, pitch tilt, Z out of cal, gain-probe
     instability, and veto-only independent prior agreement/disagreement).
  5. Real archived negative stills (empty D1, pre-dawn `p90=44` red cast, pitch-dark
     parked, bright closed empty parked).
  6. Offline `MockArmBus` regressions covering stationary shadow fusion, normal-light
     pass-through, raw tear rejection, exposure failure, and non-stationary arm motion.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import chess_transfer as ct
from sim2claw.control import wrist_lowlight as wl
from sim2claw.control import wrist_observer as wo
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.poses import JOINTS

GYROID_OUTPUTS = Path(os.getenv("GYROID_OUTPUTS", Path.home() / "Developer/Gyroid/outputs"))
CODEX_RECORDINGS = Path(os.getenv("CODEX_RECORDINGS", Path.home() / "Documents/Codex"))
ATT01_CTRL = Path(
    GYROID_OUTPUTS / "neon-1221-0743/bench/physical/attempts/01_F1_to_D1/loaded_transfer/controller"
)
ATT01_SEQS = (1395, 1396, 1397, 1399, 1401)

# Fixed geometry for photometric comparisons only. These poses are simulated.
BRIGHT_STILLS = {
    "qm2035_s8370": (
        Path(
            GYROID_OUTPUTS / "qual-1220-2000/M/live_qual_run/attempts/01_F1_to_D1/loaded_transfer/controller/wrist_preclose_s8370.jpg"
        ),
        46.1,
        0.0,
    ),
    "occ1728_s2155": (
        Path(
            CODEX_RECORDINGS / "2026-12-20/Gyroid-Neon-occlusion-1635/live/attempts/01_F1_to_D1/controller/wrist_preclose_s2155.jpg"
        ),
        46.1,
        0.0,
    ),
    "vis1406_s439": (
        Path(
            CODEX_RECORDINGS / "2026-12-20/Gyroid-Neon-vision-1406/attempts/01_F1_to_D1/controller/wrist_preclose_s439.jpg"
        ),
        46.1,
        0.0,
    ),
}

REAL_NEGATIVES = {
    "empty_d1_48": Path(
        CODEX_RECORDINGS / "2026-12-19/Gyroid-Neon-1954/cell/validation6/prospective/live_run/frames/16_16_d1_r1_low_48_wrist_0.jpg"
    ),
    "predawn_dim_44_s3267": Path(
        GYROID_OUTPUTS / "shuffle-live/cal-9ce7c25089844a3d9892dfcd2f6831e7/0/controller/wrist_preclose_light_s3267.jpg"
    ),
    "dark_parked_0043": Path(
        GYROID_OUTPUTS / "neon-twin-1220-2230/motion/next/passive_readiness/wrist_innomaker_312.jpg"
    ),
    "bright_parked_0747": Path(
        GYROID_OUTPUTS / "neon-1221-0743/bench/wrist_innomaker_312.jpg"
    ),
}


def _has_att01() -> bool:
    return all((ATT01_CTRL / f"wrist_preclose_light_s{s}.jpg").is_file() for s in ATT01_SEQS) and (
        ATT01_CTRL / "wrist_F1_D1_frames.jsonl"
    ).is_file()


def _load_att01_stack() -> list[tuple[np.ndarray, wl.PoseContext]]:
    bcal = ct.load_board_calibration()
    rows = {
        int(r["seq"]): r
        for r in map(json.loads, (ATT01_CTRL / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if r
    }
    stack: list[tuple[np.ndarray, wl.PoseContext]] = []
    for s in ATT01_SEQS:
        im = cv2.imread(str(ATT01_CTRL / f"wrist_preclose_light_s{s}.jpg"))
        assert im is not None
        rec = rows[s]
        pos = dict(rec["arm_positions"])
        rel = ct._pinch_rel_square_mm(pos, "F1", bcal)
        yaw = float(ct.pawn_alignment(pos, bcal)["yaw_deg"])
        tilt = float(ct.gripper_pitch_tilt_deg(pos))
        pose = wl.PoseContext(
            fk_z_mm=float(rel[2]),
            jaw_yaw_deg=yaw,
            pitch_tilt_deg=tilt,
            positions_deg=pos,
            frame_seq=s,
            t_exposure_mono=float(rec["t_exposure_mono"]),
            pose_skew_ms=float(rec["arm_skew_ms"]),
        )
        stack.append((im, pose))
    return stack


def _make_torn_720p(base: np.ndarray) -> np.ndarray:
    torn = base.copy()
    torn[320:, :] = np.clip(torn[320:, :].astype(np.int16) + 70, 0, 255).astype(np.uint8)
    torn[:320, :] = np.clip(torn[:320, :].astype(np.int16) - 40, 0, 255).astype(np.uint8)
    return torn


def _make_clean_dim_720p_with_border_edge() -> np.ndarray:
    """Clean 1x frame (p90~114) whose ~2x gain probe trips fixed-1x tear thresholds."""
    img = np.full((720, 1280, 3), 20, dtype=np.uint8)
    img[:, 260:] = (112, 114, 114)
    img[540, 260:] = (106, 108, 108)
    img[541, 260:] = (100, 102, 102)
    img[542, 260:] = (94, 96, 96)
    img[543:, 260:] = (88, 90, 90)
    img[240:340, 350:490] = (92, 62, 112)
    return img


def _synthetically_dim(bgr: np.ndarray, *, target_p90: float = 62.0, noise_sigma: float = 1.74, seed: int = 123) -> np.ndarray:
    gray = cv2.cvtColor(bgr[::3, ::3], cv2.COLOR_BGR2GRAY)
    p90 = float(np.percentile(gray, 90))
    scale = target_p90 / max(p90, 1.0)
    rng = np.random.default_rng(seed)
    scaled = bgr.astype(np.float32) * scale + rng.normal(0.0, noise_sigma, size=bgr.shape).astype(np.float32)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Input validation & offline boundary invariants
# ---------------------------------------------------------------------------


def test_input_and_prior_validation_fail_closed() -> None:
    cal = wo.load_wrist_calibration()
    blank = np.full((720, 1280, 3), 120, dtype=np.uint8)

    # Empty / malformed inputs
    r_empty = wl.estimate_preclose_multiframe([], cal=cal)
    assert not r_empty.ok and r_empty.rejection_reason == "invalid_input" and r_empty.hardware_authority is False

    r_bad_shape = wl.estimate_preclose_frame(np.zeros((100, 100, 3), np.uint8), wl.PoseContext(fk_z_mm=46.0), cal=cal)
    assert not r_bad_shape.ok and r_bad_shape.rejection_reason == "torn_or_invalid_frame"

    # Non-finite pose fields
    for bad_pose in (
        wl.PoseContext(fk_z_mm=float("nan")),
        wl.PoseContext(fk_z_mm=46.0, jaw_yaw_deg=float("inf")),
        wl.PoseContext(fk_z_mm=46.0, pitch_tilt_deg=float("nan")),
        wl.PoseContext(fk_z_mm=46.0, pose_skew_ms=400.0),
        wl.PoseContext(fk_z_mm=46.0, positions_deg={"shoulder_pan": 0.0}),
        wl.PoseContext(fk_z_mm=46.0, frame_seq=-1),
    ):
        r = wl.estimate_preclose_frame(blank, bad_pose, cal=cal)
        assert not r.ok and r.hardware_authority is False
        assert r.rejection_reason in ("invalid_pose_context", "pose_skew_exceeded")

    # Invalid priors
    for bad_prior in (
        wl.PreclosePrior(df_err_mm=float("nan"), dr_err_mm=0.0, uncertainty_mm=1.0, source="test"),
        wl.PreclosePrior(df_err_mm=1.0, dr_err_mm=0.0, uncertainty_mm=0.0, source="test"),
        wl.PreclosePrior(df_err_mm=1.0, dr_err_mm=0.0, uncertainty_mm=1.0, source="   "),
        wl.PreclosePrior(df_err_mm=1.0, dr_err_mm=0.0, uncertainty_mm=1.0, source="test", max_residual_mm=-1.0),
    ):
        r = wl.estimate_preclose_frame(blank, wl.PoseContext(fk_z_mm=46.0), cal=cal, prior=bad_prior)
        assert not r.ok and r.rejection_reason == "invalid_prior"

    # normalize_shadow_preclose_frame must raise ValueError on unverified dark frame (no swallowing)
    with pytest.raises(ValueError):
        wl.normalize_shadow_preclose_frame(np.zeros((720, 1280, 3), np.uint8), cal=cal)


# ---------------------------------------------------------------------------
# 2. Normal-light parity & raw 1x tear protection
# ---------------------------------------------------------------------------


def test_normal_light_gain_amplified_clean_frame_and_raw_tear_rejection(monkeypatch) -> None:
    cal = wo.load_wrist_calibration()
    raw_clean = _make_clean_dim_720p_with_border_edge()
    torn_raw = _make_torn_720p(raw_clean)
    assert wo.is_bgr_frame_clean(raw_clean)
    assert not wo.is_bgr_frame_clean(torn_raw)

    # Confirm probe_107 trips fixed-1x tear check just like Phase 6
    bal = wo._wrist_white_reference(raw_clean, cal, closed=False)
    _, gain, light = wo._wrist_sample(bal, cal, closed=False)
    assert light is None and gain > 1.5
    assert not wo.is_bgr_frame_clean(cv2.convertScaleAbs(bal, alpha=gain * 1.07))

    # Torn raw frame must fail BEFORE any normalization or observer call
    called = []
    monkeypatch.setattr(
        wo,
        "_analyze_preclose_frame_clean",
        lambda bgr, **kw: (
            called.append(1),
            wo.WristAlignmentResult(
                ok=True, pawn_detected=True, score=0.78, df_err_mm=1.5, dr_err_mm=0.25,
                uncertainty_mm=0.14, fk_z_mm=42.0, u_head=535.0, v_head=410.0,
                reason="preclose_pawn_aligned", diagnostics={"strict_jaw_tip": [500, 370]},
            ),
        )[1],
    )
    pose0 = wl.PoseContext(fk_z_mm=42.0, frame_seq=1)
    pose1 = wl.PoseContext(fk_z_mm=42.0, frame_seq=2)

    r_torn = wl.estimate_preclose_frame(torn_raw, pose0, cal=cal)
    assert not r_torn.ok and r_torn.rejection_reason == "torn_or_invalid_frame"
    assert called == [], "Torn frame must be rejected before _analyze_preclose_frame_clean!"

    # Clean normal-light dim frame passes through with 0.94x / 1.07x stability probes intact
    r_ok = wl.estimate_preclose_frame(raw_clean, pose0, cal=cal)
    assert r_ok.ok and r_ok.pawn_detected and r_ok.mode == "normal_light_passthrough"
    assert r_ok.df_err_mm == 1.5 and r_ok.dr_err_mm == 0.25
    assert r_ok.hardware_authority is False

    pose2 = replace(pose1, frame_seq=3)
    prior_clean = [(raw_clean, pose0), (raw_clean, pose1)]
    assert wl.estimate_preclose_multiframe(prior_clean, cal=cal).ok
    late = wl.estimate_preclose_multiframe([*prior_clean, (torn_raw, pose2)], cal=cal)
    assert not late.ok and "last_frame_unconfirmed" in late.rejection_reasons

    # Mixing 1 clean + 1 torn in a 2-frame normal-light stack MUST reject (no 1-frame fallback)
    r_mix = wl.estimate_preclose_multiframe([(raw_clean, pose0), (torn_raw, pose1)], cal=cal)
    assert not r_mix.ok and "torn_or_invalid_frame" in r_mix.rejection_reasons


@pytest.mark.skipif(
    not all(p.is_file() for p, _, _ in BRIGHT_STILLS.values()),
    reason="Archived brighter stills not present",
)
def test_bright_archived_stills_exact_normal_light_passthrough_parity() -> None:
    cal = wo.load_wrist_calibration()
    for name, (path, fk_z, yaw) in BRIGHT_STILLS.items():
        bgr = cv2.imread(str(path))
        assert bgr is not None
        bal = wo._wrist_white_reference(bgr, cal, closed=False)
        sample, gain, light = wo._wrist_sample(bal, cal, closed=False)
        assert light is None, f"{name} unexpectedly rejected by wrist_observer"
        wo_res = wo._analyze_preclose_frame_clean(sample, fk_z_mm=fk_z, cal=cal, jaw_yaw_deg=yaw)
        assert wo_res.ok and wo_res.pawn_detected

        wl_res = wl.estimate_preclose_frame(bgr, wl.PoseContext(fk_z_mm=fk_z, jaw_yaw_deg=yaw), cal=cal)
        assert wl_res.ok and wl_res.pawn_detected, f"{name} failed: {wl_res.rejection_reasons}"
        assert wl_res.mode == "normal_light_passthrough"
        assert wl_res.df_err_mm == wo_res.df_err_mm
        assert wl_res.dr_err_mm == wo_res.dr_err_mm
        assert wl_res.score == wo_res.score
        assert wl_res.hardware_authority is False


# ---------------------------------------------------------------------------
# 3. Real P90=62 shadow sequence & bright-vs-dimmed self-consistency
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_att01(), reason="Real P90=62 Attempt 1 footage not present")
def test_real_p90_62_multiframe_and_single_frame_with_honest_uncertainty() -> None:
    cal = wo.load_wrist_calibration()
    stack = _load_att01_stack()

    # Confirm existing wrist_observer still rejects raw P90=62 frames (we did NOT lower cutoffs!)
    for bgr, _ in stack:
        bal = wo._wrist_white_reference(bgr, cal, closed=False)
        _, _, light = wo._wrist_sample(bal, cal, closed=False)
        assert light is not None and light["raw_luma_p90"] < 90.0

    # Multi-frame shadow fusion on 5 real P90=62 frames succeeds cleanly
    res5 = wl.estimate_preclose_multiframe(stack, cal=cal)
    assert res5.ok and res5.pawn_detected
    assert res5.mode == "shadow_lowlight_fused"
    assert res5.frames_input == 5 and res5.frames_used == 5 and res5.frames_rejected == 0
    assert res5.hardware_authority is False
    assert res5.df_err_mm is not None and res5.dr_err_mm is not None
    assert res5.score >= 0.65
    assert res5.confidence_evidence["geometry"]["edge_head"]["ok"] is True
    assert res5.confidence_evidence["geometry"]["max_gain_probe_shift_mm"] < 0.15

    # Honest uncertainty: correlated consecutive frames MUST NOT shrink systematic error by 1/sqrt(N)
    cal_rmse = math.hypot(cal.pre_rmse_file_mm, cal.pre_rmse_rank_mm)
    sys_floor = wl.LowlightPrecloseConfig().shadow_systematic_floor_mm
    min_floor = math.hypot(cal_rmse, sys_floor)
    assert res5.uncertainty_mm >= round(min_floor, 3) - 1e-3
    assert res5.uncertainty_breakdown["correlated_consecutive_frames"] is True
    assert res5.uncertainty_breakdown["shadow_systematic_floor_mm"] == sys_floor

    # Compare 2-frame vs 5-frame: uncertainty must stay above systematic floor for both
    res2 = wl.estimate_preclose_multiframe(stack[:2], cal=cal)
    assert res2.ok and res2.mode == "shadow_lowlight_fused"
    assert res2.uncertainty_mm >= round(min_floor, 3) - 1e-3
    assert math.hypot(res5.df_err_mm - res2.df_err_mm, res5.dr_err_mm - res2.dr_err_mm) < 0.30

    # Single-frame shadow estimate succeeds with strictly larger honest uncertainty
    r_single = wl.estimate_preclose_frame(stack[0][0], stack[0][1], cal=cal)
    assert r_single.ok and r_single.mode == "shadow_lowlight_single"
    assert r_single.uncertainty_mm > res5.uncertainty_mm
    assert r_single.uncertainty_breakdown["single_frame_shadow_extra_mm"] == 0.20

    # estimate_preclose_multiframe with 1 shadow frame rejects under default min_shadow_frames=2
    r_one_multi = wl.estimate_preclose_multiframe([stack[0]], cal=cal)
    assert not r_one_multi.ok and r_one_multi.rejection_reason == "insufficient_valid_frames"


@pytest.mark.skipif(
    not all(p.is_file() for p, _, _ in BRIGHT_STILLS.values()),
    reason="Archived brighter stills not present",
)
def test_bright_vs_synthetically_dimmed_p90_62_self_consistency() -> None:
    cal = wo.load_wrist_calibration()
    for idx, (name, (path, fk_z, yaw)) in enumerate(BRIGHT_STILLS.items()):
        bgr = cv2.imread(str(path))
        assert bgr is not None
        bright_res = wl.estimate_preclose_frame(bgr, wl.PoseContext(fk_z_mm=fk_z, jaw_yaw_deg=yaw), cal=cal)
        assert bright_res.ok and bright_res.mode == "normal_light_passthrough"

        dim_stack = [
            (
                _synthetically_dim(bgr, target_p90=62.0, noise_sigma=1.74, seed=100 * idx + k),
                wl.PoseContext(fk_z_mm=fk_z, jaw_yaw_deg=yaw, frame_seq=k + 1),
            )
            for k in range(5)
        ]
        dim_res = wl.estimate_preclose_multiframe(dim_stack, cal=cal)
        assert dim_res.ok and dim_res.mode == "shadow_lowlight_fused", f"{name} dim failed: {dim_res.rejection_reasons}"
        diff = math.hypot(dim_res.df_err_mm - bright_res.df_err_mm, dim_res.dr_err_mm - bright_res.dr_err_mm)
        assert diff < 0.25, f"{name} dimmed P90=62 drifted {diff:.3f} mm from bright estimate"


# ---------------------------------------------------------------------------
# 4. Exhaustive synthetic negative vetoes & veto-only prior behavior
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_att01(), reason="Real P90=62 Attempt 1 footage not present")
def test_synthetic_negative_vetoes_on_shadow_frames(monkeypatch) -> None:
    cal = wo.load_wrist_calibration()
    stack = _load_att01_stack()
    base_bgr, base_pose = stack[0]

    # 1. Pitch dark
    dark = cv2.convertScaleAbs(base_bgr, alpha=0.08)
    r = wl.estimate_preclose_frame(dark, base_pose, cal=cal)
    assert not r.ok and "insufficient_signal_dark" in r.rejection_reasons

    # 2. Flat low-contrast shadow (p90~60, p10~52 -> span=8 < 35)
    flat = np.clip(base_bgr.astype(np.float32) * 0.15 + 50.0, 0, 255).astype(np.uint8)
    r = wl.estimate_preclose_frame(flat, base_pose, cal=cal)
    assert not r.ok and "insufficient_signal_contrast" in r.rejection_reasons

    # 3. Overexposed whiteout
    over = np.full((720, 1280, 3), 255, dtype=np.uint8)
    r = wl.estimate_preclose_frame(over, base_pose, cal=cal)
    assert not r.ok and "overexposed_frame" in r.rejection_reasons

    # 4. Heavy blur
    blurred = cv2.GaussianBlur(base_bgr, (0, 0), sigmaX=5.0)
    r = wl.estimate_preclose_frame(blurred, base_pose, cal=cal)
    assert not r.ok and "blurred_frame" in r.rejection_reasons

    # 5. Severe red/amber color cast on finger (resembling pre-dawn s3267)
    red_cast = base_bgr.copy()
    red_cast[:, :, 2] = np.clip(red_cast[:, :, 2].astype(np.float32) * 1.85, 0, 255).astype(np.uint8)
    r = wl.estimate_preclose_frame(red_cast, base_pose, cal=cal)
    assert not r.ok and "finger_color_cast_invalid" in r.rejection_reasons

    # 6. Occluded / darkened local white finger reference
    occ_finger = base_bgr.copy()
    occ_finger[246:290, 254:340] = (12, 12, 12)
    r = wl.estimate_preclose_frame(occ_finger, base_pose, cal=cal)
    assert not r.ok and "finger_reference_too_dark" in r.rejection_reasons

    # 7. Non-uniform / textured occlusion across finger reference
    striped = base_bgr.copy()
    striped[246:290, 254:297] = (35, 35, 35)
    striped[246:290, 297:340] = (95, 95, 95)
    r = wl.estimate_preclose_frame(striped, base_pose, cal=cal)
    assert not r.ok and "finger_reference_nonuniform" in r.rejection_reasons

    # 8. Missing/grayed-out pink jaw pad (zero magenta support)
    no_pad = base_bgr.copy()
    g_pad = cv2.cvtColor(no_pad[230:380, 330:520], cv2.COLOR_BGR2GRAY)
    no_pad[230:380, 330:520] = cv2.cvtColor(g_pad, cv2.COLOR_GRAY2BGR)
    r = wl.estimate_preclose_frame(no_pad, base_pose, cal=cal)
    assert not r.ok and "raw_pad_support_insufficient" in r.rejection_reasons

    # 9. Occluded pawn head (bright uniform block over head search ROI)
    occ_head = base_bgr.copy()
    occ_head[360:470, 495:610] = (55, 55, 55)
    r = wl.estimate_preclose_frame(occ_head, base_pose, cal=cal)
    assert not r.ok and not r.pawn_detected

    # 10. High pitch tilt & Z out of calibration range
    r_tilt = wl.estimate_preclose_frame(
        base_bgr, wl.PoseContext(fk_z_mm=base_pose.fk_z_mm, pitch_tilt_deg=3.5), cal=cal
    )
    assert not r_tilt.ok and "high_pitch_tilt" in r_tilt.rejection_reasons

    r_z = wl.estimate_preclose_frame(base_bgr, wl.PoseContext(fk_z_mm=56.0), cal=cal)
    assert not r_z.ok and "z_out_of_cal" in r_z.rejection_reasons

    # 11. Multi-frame non-stationary arm pose (joint drift > 0.25 deg or Z drift > 0.5 mm)
    moved_pos = dict(stack[1][1].positions_deg or {})
    moved_pos["shoulder_pan"] = float(moved_pos["shoulder_pan"]) + 0.6
    moved_pose = wl.PoseContext(
        fk_z_mm=stack[1][1].fk_z_mm,
        jaw_yaw_deg=stack[1][1].jaw_yaw_deg,
        positions_deg=moved_pos,
        frame_seq=stack[1][1].frame_seq,
    )
    r_drift = wl.estimate_preclose_multiframe([stack[0], (stack[1][0], moved_pose)], cal=cal)
    assert not r_drift.ok and r_drift.rejection_reason == "pose_not_stationary"

    z_drift_pose = wl.PoseContext(fk_z_mm=stack[1][1].fk_z_mm + 0.8, frame_seq=stack[1][1].frame_seq)
    r_zdrift = wl.estimate_preclose_multiframe([stack[0], (stack[1][0], z_drift_pose)], cal=cal)
    assert not r_zdrift.ok and r_zdrift.rejection_reason == "pose_not_stationary"

    # 12. Duplicate frame_seq rejected
    dup_pose = wl.PoseContext(fk_z_mm=base_pose.fk_z_mm, frame_seq=base_pose.frame_seq)
    r_dup = wl.estimate_preclose_multiframe([stack[0], (stack[1][0], dup_pose)], cal=cal)
    assert not r_dup.ok and "duplicate_frame_seq" in r_dup.rejection_reasons

    # 13. Scene motion across frames (shifted frame in stationary stack)
    shifted = np.roll(stack[1][0], shift=30, axis=1)
    r_motion = wl.estimate_preclose_multiframe([stack[0], (shifted, stack[1][1])], cal=cal)
    assert not r_motion.ok and r_motion.rejection_reason == "scene_motion_detected"

    # 14. Torn frame handling in shadow stacks:
    #   (a) 1 torn + 1 clean -> rejected (insufficient_valid_frames + torn_or_invalid_frame)
    torn1 = _make_torn_720p(stack[1][0])
    r_t2 = wl.estimate_preclose_multiframe([stack[0], (torn1, stack[1][1])], cal=cal)
    assert not r_t2.ok and "torn_or_invalid_frame" in r_t2.rejection_reasons
    #   (b) 1 torn + 4 clean -> torn excluded BEFORE median, 4 clean still succeed cleanly
    r_t5 = wl.estimate_preclose_multiframe([stack[0], (torn1, stack[1][1]), stack[2], stack[3], stack[4]], cal=cal)
    assert r_t5.ok and r_t5.frames_used == 4 and r_t5.frames_rejected == 1

    # 15. Independent PreclosePrior is strictly veto-only (never blended!)
    base_res = wl.estimate_preclose_multiframe(stack, cal=cal)
    assert base_res.ok and base_res.df_err_mm is not None and base_res.dr_err_mm is not None
    agree_prior = wl.PreclosePrior(
        df_err_mm=base_res.df_err_mm - 0.8,
        dr_err_mm=base_res.dr_err_mm + 0.4,
        uncertainty_mm=1.2,
        source="independent_overhead_fk",
    )
    r_agree = wl.estimate_preclose_multiframe(stack, cal=cal, prior=agree_prior)
    assert r_agree.ok
    assert r_agree.df_err_mm == base_res.df_err_mm, "Prior MUST NEVER blend into df_err_mm!"
    assert r_agree.dr_err_mm == base_res.dr_err_mm, "Prior MUST NEVER blend into dr_err_mm!"
    assert r_agree.confidence_evidence["prior"]["used_for_blending"] is False

    disagree_prior = wl.PreclosePrior(
        df_err_mm=base_res.df_err_mm - 4.5,
        dr_err_mm=base_res.dr_err_mm,
        uncertainty_mm=0.8,
        source="independent_overhead_fk",
    )
    r_veto = wl.estimate_preclose_multiframe(stack, cal=cal, prior=disagree_prior)
    assert not r_veto.ok and r_veto.rejection_reason == "prior_disagreement_veto"

    # 16. Gain-probe instability veto (injected 1.2 mm shift on 1.12x probe)
    orig_clean = wo._analyze_preclose_frame_clean
    probe_counter = [0]

    def _unstable_probe(bgr, **kw):
        probe_counter[0] += 1
        out = orig_clean(bgr, **kw)
        if probe_counter[0] == 3 and out.ok:
            return wo.WristAlignmentResult(
                ok=True, pawn_detected=True,
                df_err_mm=round(float(out.df_err_mm) + 1.2, 3),
                dr_err_mm=out.dr_err_mm,
                uncertainty_mm=out.uncertainty_mm,
                score=out.score, u_head=out.u_head, v_head=out.v_head,
                fk_z_mm=out.fk_z_mm, reason=out.reason, diagnostics=out.diagnostics,
            )
        return out

    monkeypatch.setattr(wo, "_analyze_preclose_frame_clean", _unstable_probe)
    r_unstable = wl.estimate_preclose_frame(base_bgr, base_pose, cal=cal)
    assert not r_unstable.ok and "gain_probe_unstable" in r_unstable.rejection_reasons

    # 17. Displaced strict_jaw_tip outside rigid mount envelope -> jaw_tip_out_of_bounds
    def _bad_jaw_tip(bgr, **kw):
        out = orig_clean(bgr, **kw)
        diag = dict(out.diagnostics or {})
        diag["strict_jaw_tip"] = [300, 200]
        return wo.WristAlignmentResult(
            ok=out.ok, pawn_detected=out.pawn_detected, df_err_mm=out.df_err_mm, dr_err_mm=out.dr_err_mm,
            uncertainty_mm=out.uncertainty_mm, score=out.score, u_head=out.u_head, v_head=out.v_head,
            fk_z_mm=out.fk_z_mm, reason=out.reason, diagnostics=diag,
        )

    monkeypatch.setattr(wo, "_analyze_preclose_frame_clean", _bad_jaw_tip)
    r_jaw = wl.estimate_preclose_frame(base_bgr, base_pose, cal=cal)
    assert not r_jaw.ok and "jaw_tip_out_of_bounds" in r_jaw.rejection_reasons

    # 18. Unconfirmed edge circle & template/edge center disagreement vetoes
    def _no_edge(bgr, **kw):
        out = orig_clean(bgr, **kw)
        diag = dict(out.diagnostics or {})
        diag["edge_head"] = {"ok": False, "inliers": 5, "span_deg": 40.0, "mad": 4.0}
        return wo.WristAlignmentResult(
            ok=out.ok, pawn_detected=out.pawn_detected, df_err_mm=out.df_err_mm, dr_err_mm=out.dr_err_mm,
            uncertainty_mm=out.uncertainty_mm, score=out.score, u_head=out.u_head, v_head=out.v_head,
            fk_z_mm=out.fk_z_mm, reason=out.reason, diagnostics=diag,
        )

    monkeypatch.setattr(wo, "_analyze_preclose_frame_clean", _no_edge)
    r_no_edge = wl.estimate_preclose_frame(base_bgr, base_pose, cal=cal)
    assert not r_no_edge.ok and "edge_head_unconfirmed" in r_no_edge.rejection_reasons

    def _bad_edge_center(bgr, **kw):
        out = orig_clean(bgr, **kw)
        diag = dict(out.diagnostics or {})
        edge = dict(diag.get("edge_head") or {})
        edge["u"] = float(edge.get("u", 540.0)) + 20.0
        diag["edge_head"] = edge
        return wo.WristAlignmentResult(
            ok=out.ok, pawn_detected=out.pawn_detected, df_err_mm=out.df_err_mm, dr_err_mm=out.dr_err_mm,
            uncertainty_mm=out.uncertainty_mm, score=out.score, u_head=out.u_head, v_head=out.v_head,
            fk_z_mm=out.fk_z_mm, reason=out.reason, diagnostics=diag,
        )

    monkeypatch.setattr(wo, "_analyze_preclose_frame_clean", _bad_edge_center)
    r_edge_res = wl.estimate_preclose_frame(base_bgr, base_pose, cal=cal)
    assert not r_edge_res.ok and "template_edge_disagreement" in r_edge_res.rejection_reasons

    # 19. Cross-frame spread exceedance in multi-frame shadow stack -> frame_spread_exceeded
    spread_calls = [0]

    def _high_spread(bgr, **kw):
        spread_calls[0] += 1
        out = orig_clean(bgr, **kw)
        # Calls 1-3 are fused + 0.88x + 1.12x; inject 2.0 mm divergence in the first individual frame
        if spread_calls[0] == 4 and out.ok:
            return wo.WristAlignmentResult(
                ok=True, pawn_detected=True,
                df_err_mm=round(float(out.df_err_mm) + 2.0, 3),
                dr_err_mm=out.dr_err_mm,
                uncertainty_mm=out.uncertainty_mm,
                score=out.score, u_head=out.u_head, v_head=out.v_head,
                fk_z_mm=out.fk_z_mm, reason=out.reason, diagnostics=out.diagnostics,
            )
        return out

    monkeypatch.setattr(wo, "_analyze_preclose_frame_clean", _high_spread)
    r_spread = wl.estimate_preclose_multiframe(stack[:2], cal=cal)
    assert not r_spread.ok and r_spread.rejection_reason == "frame_spread_exceeded"


# ---------------------------------------------------------------------------
# 5. Real archived negative stills
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("neg_name", list(REAL_NEGATIVES.keys()))
def test_real_archived_negative_stills_rejected(neg_name: str) -> None:
    path = REAL_NEGATIVES[neg_name]
    if not path.is_file():
        pytest.skip(f"Archived negative {neg_name} not present")
    bgr = cv2.imread(str(path))
    assert bgr is not None
    cal = wo.load_wrist_calibration()
    pose = wl.PoseContext(fk_z_mm=46.2, jaw_yaw_deg=0.0)

    r_single = wl.estimate_preclose_frame(bgr, pose, cal=cal)
    assert not r_single.ok and not r_single.pawn_detected, f"Real negative {neg_name} falsely accepted!"
    assert r_single.hardware_authority is False

    # Also test 3-frame stack of the negative with distinct seqs
    r_multi = wl.estimate_preclose_multiframe(
        [(bgr, wl.PoseContext(fk_z_mm=46.2, frame_seq=i + 1)) for i in range(3)],
        cal=cal,
    )
    assert not r_multi.ok and not r_multi.pawn_detected


# ---------------------------------------------------------------------------
# 6. Offline MockArmBus regressions (stationary, moving, normal, tear, exposure)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_att01(), reason="Real P90=62 Attempt 1 footage not present")
def test_mock_arm_bus_offline_pose_context_regressions(tmp_path: Path) -> None:
    """Exercise SO101Arm(bus=MockArmBus()) producing measured PoseContext for offline
    shadow fusion, normal-light pass-through, raw tear rejection, exposure failure, and
    moving-arm non-stationarity rejection (zero hardware).
    """
    bcal = ct.load_board_calibration()
    wcal = wo.load_wrist_calibration()
    att01_stack = _load_att01_stack()

    arm = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path / "telemetry")
    arm.connect()
    try:
        arm.wake()
        # Move MockArmBus cleanly to F1 pre-close hover height (~46.3 mm)
        hover_q = ct.solve_square_ik("F1", z_offset_m=0.0463, gripper_pct=24.0, board_cal=bcal)
        arm.move_to(hover_q, duration_s=0.05)

        def _capture_pose(seq: int) -> wl.PoseContext:
            st = arm.read_state()
            pos = dict(st.positions)
            rel = ct._pinch_rel_square_mm(pos, "F1", bcal)
            yaw = float(ct.pawn_alignment(pos, bcal)["yaw_deg"])
            tilt = float(ct.gripper_pitch_tilt_deg(pos))
            return wl.PoseContext(
                fk_z_mm=float(rel[2]),
                jaw_yaw_deg=yaw,
                pitch_tilt_deg=tilt,
                positions_deg=pos,
                frame_seq=seq,
                t_exposure_mono=1000.0 + seq * 0.033,
                pose_skew_ms=4.0,
            )

        # A. Stationary MockArmBus + real P90=62 5-frame stack -> shadow_lowlight_fused OK
        stationary_shadow = [(att01_stack[i][0], _capture_pose(100 + i)) for i in range(5)]
        r_shadow = wl.estimate_preclose_multiframe(stationary_shadow, cal=wcal)
        assert r_shadow.ok and r_shadow.mode == "shadow_lowlight_fused"
        assert r_shadow.hardware_authority is False

        # B. Stationary MockArmBus + real normal-light brighter still -> normal_light_passthrough OK
        bright_path, _, _ = BRIGHT_STILLS["qm2035_s8370"]
        if bright_path.is_file():
            bright_im = cv2.imread(str(bright_path))
            assert bright_im is not None
            r_norm = wl.estimate_preclose_multiframe(
                [(bright_im, _capture_pose(200)), (bright_im, _capture_pose(201))], cal=wcal
            )
            assert r_norm.ok and r_norm.mode == "normal_light_passthrough"

        # C. Stationary MockArmBus + torn raw frames -> torn_or_invalid_frame
        torn_im = _make_torn_720p(att01_stack[0][0])
        r_torn = wl.estimate_preclose_multiframe(
            [(torn_im, _capture_pose(300)), (torn_im, _capture_pose(301))], cal=wcal
        )
        assert not r_torn.ok and r_torn.rejection_reason == "torn_or_invalid_frame"

        # D. Stationary MockArmBus + pitch-dark & overexposed frames -> rejected
        dark_im = cv2.convertScaleAbs(att01_stack[0][0], alpha=0.08)
        r_dark = wl.estimate_preclose_multiframe(
            [(dark_im, _capture_pose(400)), (dark_im, _capture_pose(401))], cal=wcal
        )
        assert not r_dark.ok and "insufficient_signal_dark" in r_dark.rejection_reasons

        # E. Moving MockArmBus (3 mm XY move between captures) -> pose_not_stationary!
        p_before = _capture_pose(500)
        shifted_q = ct.solve_square_ik("F1", z_offset_m=0.0463, gripper_pct=24.0, board_cal=bcal, df_mm=3.0)
        arm.move_to(shifted_q, duration_s=0.05)
        p_after = _capture_pose(501)
        r_moving = wl.estimate_preclose_multiframe(
            [(att01_stack[0][0], p_before), (att01_stack[1][0], p_after)], cal=wcal
        )
        assert not r_moving.ok and r_moving.rejection_reason == "pose_not_stationary"

        arm.sleep()
    finally:
        arm.disconnect()

def test_no_reuse_across_gaps_or_reordered_frames() -> None:
    raw = _make_clean_dim_720p_with_border_edge()
    first = wl.PoseContext(fk_z_mm=42.0, frame_seq=10, t_exposure_mono=100.0)
    for seq, time, reason in (
        (9, 100.04, "unordered_frame_seq"),
        (11, 99.0, "unordered_exposure"),
        (11, 100.0, "unordered_exposure"),
        (11, 400.0, "exposure_gap"),
    ):
        last = replace(first, frame_seq=seq, t_exposure_mono=time)
        result = wl.estimate_preclose_multiframe([(raw, first), (raw, last)])
        assert not result.ok and reason in result.rejection_reasons
    assert not wl.estimate_preclose_multiframe([(raw,)]).ok
    for n in (0, 1):
        config = wl.LowlightPrecloseConfig(min_shadow_frames=n)
        assert not wl.estimate_preclose_multiframe([(raw, first)], config=config).ok


@pytest.mark.skipif(not _has_att01(), reason="Recorded pickup burst unavailable")
def test_final_frame_must_confirm_alignment() -> None:
    frames = _load_att01_stack()
    assert wl.estimate_preclose_multiframe(frames).ok
    image, pose = frames[-1]
    masked = image.copy()
    masked[360:470, 495:610] = 55
    for frame, ctx in (
        (np.zeros_like(image), pose),
        (_make_torn_720p(image), pose),
        (masked, pose),
        (image, replace(pose, pitch_tilt_deg=4.0)),
        (image, replace(pose, pose_skew_ms=700.0)),
        (image, replace(pose, frame_seq=frames[-2][1].frame_seq)),
    ):
        result = wl.estimate_preclose_multiframe([*frames[:-1], (frame, ctx)])
        assert not result.ok and not result.pawn_detected
        assert result.df_err_mm is None and result.dr_err_mm is None

    # Motion is still observable in the encoders if a middle image is torn.
    changed = replace(frames[1][1], fk_z_mm=pose.fk_z_mm + 1.0)
    frames[1] = (_make_torn_720p(image), changed)
    assert wl.estimate_preclose_multiframe(frames).rejection_reason == "pose_not_stationary"


@pytest.mark.skipif(not _has_att01(), reason="Recorded pickup burst unavailable")
def test_persistent_and_late_half_head_occlusion_and_late_blur_rejected() -> None:
    cal = wo.load_wrist_calibration()
    frames = _load_att01_stack()
    base = wl.estimate_preclose_multiframe(frames, cal=cal)
    assert base.ok and base.u_head is not None and base.v_head is not None
    cx, cy = int(round(base.u_head)), int(round(base.v_head))

    def _half_box(im: np.ndarray, side: str, color: tuple[int, int, int]) -> np.ndarray:
        out = im.copy()
        if side == "right":
            cv2.rectangle(out, (cx, cy - 55), (cx + 60, cy + 55), color, -1)
        elif side == "left":
            cv2.rectangle(out, (cx - 60, cy - 55), (cx, cy + 55), color, -1)
        elif side == "top":
            cv2.rectangle(out, (cx - 55, cy - 60), (cx + 55, cy), color, -1)
        else:
            cv2.rectangle(out, (cx - 55, cy), (cx + 55, cy + 60), color, -1)
        return out

    # Persistent dark half-head occlusion across all 5 frames (all 4 directions) must fail closed.
    for side in ("right", "left", "top", "bottom"):
        occ_stack = [(_half_box(im, side, (8, 8, 8)), pose) for im, pose in frames]
        res = wl.estimate_preclose_multiframe(occ_stack, cal=cal)
        assert not res.ok and not res.pawn_detected, f"Persistent dark {side} half-head occlusion falsely accepted!"

    # Persistent mid/bright right half-head occlusion must also fail closed.
    for color in ((30, 30, 30), (65, 65, 65)):
        occ_stack = [(_half_box(im, "right", color), pose) for im, pose in frames]
        res = wl.estimate_preclose_multiframe(occ_stack, cal=cal)
        assert not res.ok and not res.pawn_detected

    # Late single-frame half-head occlusion and late severe/moderate blur on final frame must fail closed.
    last_im, last_pose = frames[-1]
    for bad_last in (
        _half_box(last_im, "right", (8, 8, 8)),
        cv2.GaussianBlur(last_im, (35, 35), 12.0),
        cv2.GaussianBlur(last_im, (0, 0), sigmaX=5.0),
    ):
        res = wl.estimate_preclose_multiframe([*frames[:-1], (bad_last, last_pose)], cal=cal)
        assert not res.ok and not res.pawn_detected


@pytest.mark.skipif(
    not BRIGHT_STILLS["qm2035_s8370"][0].is_file(),
    reason="Archived brighter still qm2035_s8370 not present",
)
def test_cool_cast_chromatic_adaptation_recovers_pink_pad_without_faking_gray() -> None:
    cal = wo.load_wrist_calibration()
    path, fk_z, yaw = BRIGHT_STILLS["qm2035_s8370"]
    bgr = cv2.imread(str(path))
    assert bgr is not None
    bright_ref = wl.estimate_preclose_frame(bgr, wl.PoseContext(fk_z_mm=fk_z, jaw_yaw_deg=yaw), cal=cal)
    assert bright_ref.ok

    def _dim_cool(im: np.ndarray, seed: int) -> np.ndarray:
        gray = cv2.cvtColor(im[::3, ::3], cv2.COLOR_BGR2GRAY)
        scale = 62.0 / max(float(np.percentile(gray, 90)), 1.0)
        rng = np.random.default_rng(seed)
        cast = np.array([1.15, 1.0, 0.85], dtype=np.float32).reshape(1, 1, 3)
        out = im.astype(np.float32) * scale * cast + rng.normal(0.0, 1.74, size=im.shape).astype(np.float32)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    cool_stack = [
        (
            _dim_cool(bgr, 500 + i),
            wl.PoseContext(fk_z_mm=fk_z, jaw_yaw_deg=yaw, frame_seq=10 + i, t_exposure_mono=100.0 + i * 0.033),
        )
        for i in range(5)
    ]
    res_cool = wl.estimate_preclose_multiframe(cool_stack, cal=cal)
    assert res_cool.ok and res_cool.mode == "shadow_lowlight_fused", f"Cool cast failed: {res_cool.rejection_reasons}"
    assert math.hypot(res_cool.df_err_mm - bright_ref.df_err_mm, res_cool.dr_err_mm - bright_ref.dr_err_mm) < 0.35

    # Neutral grayed-out pad under the SAME cool illuminant MUST STILL be rejected (cannot fake magenta).
    no_pad_stack = []
    for im, pose in cool_stack:
        mod = im.copy()
        g = cv2.cvtColor(mod[230:380, 330:520], cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Apply the same cool illuminant cast to neutral gray pad pixels.
        mod[230:380, 330:520, 0] = np.clip(np.rint(g * 1.15), 0, 255).astype(np.uint8)
        mod[230:380, 330:520, 1] = np.clip(np.rint(g * 1.00), 0, 255).astype(np.uint8)
        mod[230:380, 330:520, 2] = np.clip(np.rint(g * 0.85), 0, 255).astype(np.uint8)
        no_pad_stack.append((mod, pose))
    res_gray = wl.estimate_preclose_multiframe(no_pad_stack, cal=cal)
    assert not res_gray.ok and "raw_pad_support_insufficient" in res_gray.rejection_reasons
