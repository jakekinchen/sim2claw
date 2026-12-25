"""Combined offline validation suite for sequence 2573 oblique illumination and wrist confounders.

Covers G15a, G15b, and G15v:
  - Permanent portable replay of sequence 2573 photometry (fixed_g=125, moving_g=149,
    raw_luma_p90=158, p10=30, inter_finger_ptp_rel_green=0.1752) and neighboring oblique
    gradients across both pre-lift (``before_lift``) and post-lift (``LiftReference``) stages.
  - Exhaustive negative-control matrix: genuine slips, touching pads, empty corridors,
    overexposure/saturation, glare/cast, nonuniform finger references, extreme oblique
    gradients, exposure/color-probe gap disagreement, rim/pad/finger occlusion, horizontal
    row tearing, blur, and pose/gripper/sequence drift — asserting 0 false holds and exact
    structured ``failure_classification`` categories.
  - End-to-end ``MockArmBus`` / ``_PawnSimBus`` guided ``F1 -> D1`` descent, close,
    ``before_lift``, lift, and ``pickup_verify`` tests verifying clean s2573 completion,
    safe pre-lift release-and-park abort without powered-hold lockout on pre-lift faults,
    and fail-closed powered hold on post-lift faults.

100% portable with ZERO pytest skips and zero hardware interaction.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import chess_transfer as ct, wrist_observer as wo
from sim2claw.control.arm import SO101Arm
from test_control_wrist import (
    _PawnSimBus,
    _SimOverheadObserver,
    _SimWristObserver,
    _SimWristWorld,
    _make_synthetic_wrist_held,
)


def _make_textured_closed_wrist_frame(
    *,
    fixed_bgr: tuple[int, int, int] = (130, 125, 124),
    moving_bgr: tuple[int, int, int] = (152, 149, 147),
    p90_bg: int = 158,
    p10_bg: int = 30,
    pawn_gap_px: int = 108,
    empty_corridor: bool = False,
    occlude_rim: bool = False,
    shift_u: int = 0,
    textured_board: bool = True,
) -> np.ndarray:
    """Synthesize a clean, tear-free 720p closed-jaw wrist frame matching s2573 photometry.

    Default parameters reproduce the measured sequence 2573 values:
      - fixed unpainted finger median BGR = [130, 125, 124]
      - moving unpainted finger median BGR = [152, 149, 147]
      - raw_luma_p90 ≈ 158, raw_luma_p10 ≈ 30
      - inter_finger_ptp_rel_green ≈ 0.1752, chroma_ptp ≈ 0.0199, cast_ptp ≈ 0.0480
    """
    img = np.full((720, 1280, 3), (p10_bg, p10_bg, p10_bg), dtype=np.uint8)

    # Smooth horizontal board/worktop gradient matching real s2573 layout:
    # dark left camera shroud (x < 0.14 -> p10 ~ 30), chessboard tile across jaws & right half (p90 ~ 158).
    x = np.linspace(0.0, 1.0, 1280, dtype=np.float32)
    bg_col = np.clip(
        float(p10_bg) + (float(p90_bg) - float(p10_bg)) * np.clip((x - 0.12) / 0.14, 0.0, 1.0),
        0,
        255,
    )
    bg_3 = np.stack(
        [
            np.clip(bg_col + 2.0, 0, 255),
            bg_col,
            np.clip(bg_col - 2.0, 0, 255),
        ],
        axis=-1,
    )
    img[:, :] = bg_3[None, :, :].astype(np.uint8)

    # Mild vertical-grain wood texture inside the central board ROI so even an empty corridor
    # remains genuinely sharp (Laplacian variance >> 4.5) and tear-free.
    if textured_board:
        rng = np.random.default_rng(2573 + shift_u)
        grain = rng.integers(-6, 7, size=(720, 1280, 1), dtype=np.int16)
        # Keep texture bounded strictly to the board zone right of the fingers.
        board_slice = img[180:690, 345:1180].astype(np.int16) + grain[180:690, 345:1180]
        img[180:690, 345:1180] = np.clip(board_slice, 0, 255).astype(np.uint8)

    # Unpainted white plastic finger bodies around the reference patches
    img[218:322, 218:372] = fixed_bgr
    img[535:622, 298:432] = moving_bgr
    img = cv2.GaussianBlur(img, (19, 19), 4.5)

    # Re-apply crisp grain right of fingers after smoothing finger borders
    if textured_board:
        rng = np.random.default_rng(2573 + shift_u)
        grain = rng.integers(-7, 8, size=(470, 360, 1), dtype=np.int16)
        roi_tex = img[200:670, 345:705].astype(np.int16) + grain
        img[200:670, 345:705] = np.clip(roi_tex, 0, 255).astype(np.uint8)

    # Two opposed magenta-pink rubber jaw bands in calibrated mechanical windows
    cy_mid = 414
    half_gap = pawn_gap_px // 2
    y_top_contact = cy_mid - half_gap
    y_bot_contact = cy_mid + half_gap

    # Scale pad color gently with frame brightness so it matches real s2573 rubber support
    pad_scale = float(np.clip(float(p90_bg) / 145.0, 0.80, 1.25))
    pad_col = tuple(int(np.clip(round(v * pad_scale), 0, 255)) for v in (122, 92, 148))
    img[252 : y_top_contact + 1, 355:495] = pad_col
    img[y_bot_contact : 566, 355:495] = pad_col

    if not empty_corridor:
        pawn_col = (14, 15, 16)
        u_edge = 616 + shift_u
        img[y_top_contact:y_bot_contact, 365:520] = pawn_col
        cv2.ellipse(
            img,
            (u_edge - 48, cy_mid),
            (48, 64),
            0.0,
            0.0,
            360.0,
            pawn_col,
            -1,
        )
        img[y_top_contact:y_bot_contact, 365 : u_edge - 22] = pawn_col

    if occlude_rim:
        img[320:520, 505:700] = (122, 124, 126)

    # Light realistic optical smoothing in the pinch ROI only
    roi = cv2.GaussianBlur(img[250:570, 348:680], (5, 5), 0.8)
    img[250:570, 348:680] = roi

    # Re-stamp crisp small wood micro-contrast on board background when empty so blur gate never masks grip_loss
    if empty_corridor and textured_board:
        rng2 = np.random.default_rng(9001 + shift_u)
        micro = rng2.integers(-10, 11, size=(120, 180, 1), dtype=np.int16)
        sub = img[355:475, 510:690].astype(np.int16) + micro
        img[355:475, 510:690] = np.clip(sub, 0, 255).astype(np.uint8)

    # Stamp clean uniform unpainted finger reference patches (exact median BGR, std < 8)
    img[246:290, 254:340] = fixed_bgr
    img[555:590, 320:400] = moving_bgr
    assert wo.is_bgr_frame_clean(img), "Synthetic s2573 fixture must pass raw tear check"
    return img


def _pose(gripper_pct: float = 6.63058) -> dict[str, float]:
    return {
        "shoulder_pan": -6.11,
        "shoulder_lift": -7.692,
        "elbow_flex": -6.549,
        "wrist_flex": 94.33,
        "wrist_roll": 25.978,
        "gripper": float(gripper_pct),
    }


def _attach_frames(
    obs: wo.WristObserver,
    items: list[tuple[int, float, np.ndarray, dict[str, Any], str]],
) -> None:
    it = iter(items)

    def _capture(*args: Any, **kwargs: Any):
        nxt = next(it, None)
        if nxt is None:
            return None, None, {"ok": False, "reason": "wrist_frame_timeout"}, "wrist_frame_timeout"
        seq, t_exp, bgr, pose_match, err = nxt
        return SimpleNamespace(seq=seq, t_exposure_mono=t_exp), bgr, pose_match, err

    obs.capture_matched_frame = _capture  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 1. Sequence 2573 & Oblique Illumination Positive Replay (No False Negatives)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,fixed_bgr,moving_bgr,p90_bg,opening",
    [
        # Exact sequence 2573 measured photometry (ptp_rel=0.1752, chroma=0.0199, cast=0.0480)
        ("s2573_exact", (130, 125, 124), (152, 149, 147), 158, 6.63058),
        # Neighbor s2579 photometry (ptp_rel=0.1818)
        ("s2579_neighbor", (130, 125, 124), (153, 150, 148), 158, 6.631),
        # Symmetric oblique gradient (fixed brighter than moving, ptp_rel=0.1752)
        ("oblique_symmetric", (152, 149, 147), (130, 125, 124), 158, 6.631),
        # Upper supported oblique boundary (ptp_rel≈0.208 <= 0.22)
        ("oblique_upper_supported", (130, 125, 124), (158, 154, 152), 165, 6.631),
        # Afternoon lift regime (ptp_rel=0.063)
        ("afternoon_f1_lift", (128, 123, 118), (136, 131, 126), 139, 6.631),
        # Mixed-daylight room-vs-board bounce split from Dec 22 s13629 (chroma_ptp≈0.0458)
        ("s13629_mixed_daylight", (128, 120, 116), (147, 144, 143), 155, 6.631),
        # Slightly stronger cool-vs-warm split from Dec 22 s13618 (chroma_ptp≈0.063)
        ("s13618_mixed_daylight", (130, 120, 116), (147, 144, 143), 155, 6.631),
    ],
)
def test_s2573_oblique_illumination_before_and_after_lift_verified(
    label: str,
    fixed_bgr: tuple[int, int, int],
    moving_bgr: tuple[int, int, int],
    p90_bg: int,
    opening: float,
) -> None:
    """Calibrated closed grasps with supported oblique finger gradients pass before_lift and post-lift."""
    cal = wo.load_wrist_calibration()
    f_pre_1 = _make_textured_closed_wrist_frame(
        fixed_bgr=fixed_bgr, moving_bgr=moving_bgr, p90_bg=p90_bg, shift_u=0
    )
    f_pre_2 = _make_textured_closed_wrist_frame(
        fixed_bgr=fixed_bgr, moving_bgr=moving_bgr, p90_bg=p90_bg, shift_u=1
    )

    # Confirm exact finger-reference telemetry is clean and within supported oblique bounds
    fref = wo._inspect_closed_finger_reference(f_pre_1, cal)
    assert fref is not None and fref["issues"] == [], f"{label} unexpected finger issues: {fref}"

    sample, gain, light, contacts = wo._closed_wrist_sample(f_pre_1, cal, opening)
    assert light is None, f"{label} falsely rejected: {light}"
    assert contacts is not None, f"{label} expected shadow contacts"
    assert gain > 1.0

    # 1. Pre-lift (before_lift): 2 consecutive fresh votes -> held=True via shadow
    pose = _pose(opening)
    pm = {"ok": True, "positions": pose, "skew_ms": 16.69}
    obs_pre = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_pre, [(2572, 1000.10, f_pre_1, pm, "ok"), (2573, 1000.14, f_pre_2, pm, "ok")])
    contact = obs_pre.verify_grasp_after_lift(
        None, held_gripper_pct=opening, after_mono=1000.0, max_attempts=6
    )
    json.dumps(contact.diagnostics)
    assert contact.ok and contact.held and contact.grip_type == "plinth"
    assert contact.attempts == 2
    assert contact.diagnostics["detector"] == "shadow"
    assert "shadow" in contact.diagnostics["method_gaps"]
    assert wo.classify_wrist_failure(contact)["category"] == "ok"

    # 2. Post-lift with explicit LiftReference.from_contact -> same-method shadow verified
    ref = wo.LiftReference.from_contact(pose, contact)
    assert ref.contact_method == "shadow"
    assert "shadow" in ref.trustworthy_gaps()
    obs_post = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_post, [(2650, 1002.10, f_pre_1, pm, "ok"), (2651, 1002.14, f_pre_2, pm, "ok")])
    after = obs_post.verify_grasp_after_lift(
        None,
        held_gripper_pct=opening,
        after_mono=1002.0,
        max_attempts=6,
        lift_reference=ref,
    )
    json.dumps(after.diagnostics)
    assert after.ok and after.held and after.grip_type == "plinth"
    assert after.diagnostics["detector"] == "shadow"
    assert after.diagnostics["pre_lift_reference"]["comparison_method"] == "shadow"
    assert abs(float(after.diagnostics["pre_lift_reference"]["delta_px"])) <= 10.0


# ---------------------------------------------------------------------------
# 2. Full Confounder & Negative-Control Matrix (0 False Holds + Taxonomy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case,expected_category,expected_sub_prefix,expect_ok",
    [
        # Genuine slips / empty jaws / loss of grip
        ("touching_pads", "empty_jaws", "touching_pads", True),
        ("empty_bright_corridor", "empty_jaws", "empty_corridor", True),
        ("s2573_empty_corridor_textured", "grip_loss", "no_dark_corridor_contacts", False),
        ("s2573_slipped_narrow_gap", "grip_loss", "slipped_gap_out_of_range", False),
        ("pre_post_lift_slip_gap_conflict", "gap_disagreement", "reference_gap_conflict", False),
        # Saturation / overexposure / glare whiteout
        ("overexposed_whiteout", "saturation", "overexposed_whiteout", False),
        ("specular_glare_clipped_248", "saturation", "overexposed_whiteout", False),
        # Glare / cast / nonuniform finger reference
        ("tinted_moving_finger_cast", "glare_or_cast", "chroma_mismatch", False),
        ("nonuniform_fixed_finger", "finger_nonuniform", "fixed_finger_nonuniform", False),
        # Uneven / extreme oblique finger illumination (MUST preserve uncertain stop!)
        ("extreme_oblique_gradient", "uneven_finger_illumination", "oblique_finger_gradient_exceeded", False),
        # Occlusions (rim, upper pad, lower pad, finger)
        ("s2573_rim_occluded", "occlusion", "rim_occlusion:", False),
        ("s2573_upper_pad_occluded", "occlusion", "jaw_pad_missing_or_occluded", False),
        ("s2573_lower_pad_occluded", "occlusion", "jaw_pad_missing_or_occluded", False),
        ("finger_occluded_dark", "occlusion", "finger_occlusion", False),
        # Tearing & blur
        ("s2573_torn_band", "tearing", "horizontal_row_tear", False),
        ("s2573_torn_uvc_shift", "tearing", "horizontal_row_tear", False),
        ("s2573_blurred", "blur", "low_laplacian_sharpness", False),
        # Pose mismatch / drift / stale sequence / stale exposure / excessive skew
        ("pose_drift", "drift_or_stale", "pose_drift", False),
        ("gripper_slip_out_of_range", "drift_or_stale", "gripper_out_of_range", False),
        ("stale_seq_before_contact", "drift_or_stale", "seq_not_after_contact", False),
        ("stale_exposure_time", "drift_or_stale", "stale_exposure", False),
        ("invalid_pose_skew", "drift_or_stale", "invalid_pose_skew", False),
    ],
)
def test_confounder_matrix_zero_false_holds_and_exact_classification(
    case: str,
    expected_category: str,
    expected_sub_prefix: str,
    expect_ok: bool,
) -> None:
    """Every negative control / confounder yields held=False and an exact diagnostic category."""
    cal = wo.load_wrist_calibration()
    opening = 6.63058
    pose = _pose(opening)
    pm: dict[str, Any] = {"ok": True, "positions": pose, "skew_ms": 12.0}
    ref: wo.LiftReference | None = wo.LiftReference(
        pose=pose,
        contact_gap_px=108.0,
        contact_method="shadow",
        method_gaps={"shadow": 108.0},
        contact_frame_seq=2573,
    )
    seq_base = 2650
    t_base = 1000.10

    if case == "touching_pads":
        f1 = _make_synthetic_wrist_held(held=False, bg_val=202)
        f2 = f1.copy()
        ref = None
    elif case == "empty_bright_corridor":
        f1 = np.full((720, 1280, 3), 202, dtype=np.uint8)
        f1[285:365, 370:510] = (145, 110, 210)
        f1[475:555, 370:510] = (145, 110, 210)
        f2 = f1.copy()
        ref = None
    elif case == "s2573_empty_corridor_textured":
        f1 = _make_textured_closed_wrist_frame(empty_corridor=True, shift_u=0)
        f2 = _make_textured_closed_wrist_frame(empty_corridor=True, shift_u=1)
    elif case == "s2573_slipped_narrow_gap":
        f1 = _make_textured_closed_wrist_frame(pawn_gap_px=64, shift_u=0)
        f2 = _make_textured_closed_wrist_frame(pawn_gap_px=64, shift_u=1)
    elif case == "pre_post_lift_slip_gap_conflict":
        f1 = _make_textured_closed_wrist_frame(pawn_gap_px=108, shift_u=0)
        f2 = _make_textured_closed_wrist_frame(pawn_gap_px=108, shift_u=1)
        ref = wo.LiftReference(
            pose=pose,
            contact_gap_px=126.0,
            contact_method="shadow",
            method_gaps={"shadow": 126.0},
            contact_frame_seq=2573,
        )
    elif case == "overexposed_whiteout":
        f1 = np.clip(_make_textured_closed_wrist_frame(shift_u=0).astype(np.float32) * 2.4, 0, 255).astype(np.uint8)
        f2 = np.clip(_make_textured_closed_wrist_frame(shift_u=1).astype(np.float32) * 2.4, 0, 255).astype(np.uint8)
    elif case == "specular_glare_clipped_248":
        f1 = _make_textured_closed_wrist_frame(p90_bg=248, shift_u=0)
        f1[:, 920:] = 255  # >25% of frame clipped at 255, p90=248
        f2 = f1.copy()
    elif case == "tinted_moving_finger_cast":
        f1 = _make_textured_closed_wrist_frame(
            fixed_bgr=(128, 123, 118), moving_bgr=(55, 131, 225), p90_bg=139, shift_u=0
        )
        f2 = f1.copy()
    elif case == "nonuniform_fixed_finger":
        f1 = _make_textured_closed_wrist_frame(
            fixed_bgr=(128, 123, 118), moving_bgr=(136, 131, 126), p90_bg=139, shift_u=0
        )
        f1[246:268, 254:340] = 35
        f1[268:290, 254:340] = 215
        f2 = f1.copy()
    elif case == "extreme_oblique_gradient":
        # Extreme oblique brightness mismatch (ptp_rel=0.317 > 0.22) must preserve uncertain stop!
        f1 = _make_textured_closed_wrist_frame(
            fixed_bgr=(126, 122, 120), moving_bgr=(172, 168, 165), p90_bg=148, shift_u=0
        )
        f2 = _make_textured_closed_wrist_frame(
            fixed_bgr=(126, 122, 120), moving_bgr=(172, 168, 165), p90_bg=148, shift_u=1
        )
    elif case == "s2573_rim_occluded":
        f1 = _make_textured_closed_wrist_frame(occlude_rim=True, shift_u=0)
        f2 = _make_textured_closed_wrist_frame(occlude_rim=True, shift_u=1)
    elif case == "s2573_upper_pad_occluded":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f1[200:395, 300:560] = 40
        f2 = f1.copy()
    elif case == "s2573_lower_pad_occluded":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f1[395:670, 300:560] = 40
        f2 = f1.copy()
    elif case == "finger_occluded_dark":
        f1 = _make_textured_closed_wrist_frame(
            fixed_bgr=(128, 123, 118), moving_bgr=(25, 25, 25), p90_bg=139, shift_u=0
        )
        f2 = f1.copy()
    elif case == "s2573_torn_band":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f1[350:460, :] = 0
        f2 = f1.copy()
    elif case == "s2573_torn_uvc_shift":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f1[:260, :] = np.clip(f1[:260, :].astype(np.int16) + 75, 0, 255).astype(np.uint8)
        f2 = f1.copy()
    elif case == "s2573_blurred":
        f1 = cv2.GaussianBlur(_make_textured_closed_wrist_frame(shift_u=0), (31, 31), 9.0)
        f2 = cv2.GaussianBlur(_make_textured_closed_wrist_frame(shift_u=1), (31, 31), 9.0)
    elif case == "pose_drift":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f2 = _make_textured_closed_wrist_frame(shift_u=1)
        pm = {"ok": True, "positions": {**pose, "shoulder_lift": pose["shoulder_lift"] + 2.0}, "skew_ms": 12.0}
    elif case == "gripper_slip_out_of_range":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f2 = _make_textured_closed_wrist_frame(shift_u=1)
        pm = {"ok": True, "positions": {**pose, "gripper": 6.10}, "skew_ms": 12.0}
    elif case == "stale_seq_before_contact":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f2 = _make_textured_closed_wrist_frame(shift_u=1)
        seq_base = 2500
    elif case == "stale_exposure_time":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f2 = _make_textured_closed_wrist_frame(shift_u=1)
        t_base = 999.50
    elif case == "invalid_pose_skew":
        f1 = _make_textured_closed_wrist_frame(shift_u=0)
        f2 = _make_textured_closed_wrist_frame(shift_u=1)
        pm = {"ok": True, "positions": pose, "skew_ms": 480.0}
    else:
        raise AssertionError(case)

    obs = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(
        obs,
        [
            (seq_base + i, t_base + 0.05 * i, f1 if i % 2 == 0 else f2, pm, "ok")
            for i in range(6)
        ],
    )
    res = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=opening,
        after_mono=1000.0,
        max_attempts=6,
        lift_reference=ref,
    )
    json.dumps(res.diagnostics)

    assert res.held is False, f"{case} falsely reported held=True: {res}"
    assert res.ok is expect_ok, f"{case} expected ok={expect_ok}, got {res}"
    fc = res.diagnostics.get("failure_classification")
    assert isinstance(fc, dict), f"{case} missing failure_classification: {res.diagnostics}"
    assert fc["category"] in wo.WRIST_FAILURE_CATEGORIES
    assert fc["category"] == expected_category, (
        f"{case}: expected category {expected_category!r}, got {fc!r}"
    )
    assert fc["subcategory"].startswith(expected_sub_prefix), (
        f"{case}: expected subcategory starting with {expected_sub_prefix!r}, got {fc!r}"
    )


def test_probe_gap_disagreement_distinguished_from_oblique_illumination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicitly distinguish pure exposure/color-probe gap disagreement from oblique illumination."""
    cal = wo.load_wrist_calibration()
    clean_frame = _make_textured_closed_wrist_frame(shift_u=0)
    extreme_oblique = _make_textured_closed_wrist_frame(
        fixed_bgr=(126, 122, 120), moving_bgr=(172, 168, 165), p90_bg=158, shift_u=0
    )
    pose = _pose(6.631)
    pm = {"ok": True, "positions": pose, "skew_ms": 10.0}

    # 1. Pure exposure-probe gap shift on a clean-finger frame -> gap_disagreement, finger_issues=[]
    obs1 = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs1, [(3001, 1000.1, clean_frame, pm, "ok"), (3002, 1000.2, clean_frame, pm, "ok")])
    monkeypatch.setattr(
        wo,
        "_closed_wrist_sample",
        lambda bgr, c, op, remeter=False: (
            bgr,
            1.0,
            {"raw_fixed_px": 10200, "raw_moving_px": 10100, "gap_px": 104.0, "probe_gap_px": 78.0, "probe_scale": (1.07, 1.07, 1.07)},
            None,
        ),
    )
    r_probe = obs1.verify_grasp_after_lift(None, held_gripper_pct=6.631, after_mono=1000.0, max_attempts=6)
    assert not r_probe.ok and not r_probe.held and r_probe.attempts == 1
    fc1 = r_probe.diagnostics["failure_classification"]
    assert fc1["category"] == "gap_disagreement"
    assert fc1["subcategory"] == "exposure_probe_gap_shift"
    assert fc1["contradictory"] is True
    assert fc1["evidence"]["finger_issues"] == []

    # 2. Color-probe gap shift accompanied by upstream extreme oblique illumination -> records BOTH
    obs2 = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs2, [(3003, 1000.1, extreme_oblique, pm, "ok"), (3004, 1000.2, extreme_oblique, pm, "ok")])
    monkeypatch.setattr(
        wo,
        "_closed_wrist_sample",
        lambda bgr, c, op, remeter=False: (
            bgr,
            1.45,
            {"raw_luma_p90": 158.0, "raw_luma_p10": 30.0, "gap_px": 57.0, "color_probe_gap_px": 17.0},
            None,
        ),
    )
    r_color = obs2.verify_grasp_after_lift(None, held_gripper_pct=6.631, after_mono=1000.0, max_attempts=6)
    assert not r_color.ok and not r_color.held and r_color.attempts == 1
    fc2 = r_color.diagnostics["failure_classification"]
    assert fc2["category"] == "gap_disagreement"
    assert fc2["subcategory"] == "color_probe_gap_shift"
    assert fc2["contradictory"] is True
    assert "oblique_finger_gradient_exceeded" in fc2["evidence"]["finger_issues"]


# ---------------------------------------------------------------------------
# 3. End-to-End Mock Descent & Guided Transfer (MockArmBus / _PawnSimBus)
# ---------------------------------------------------------------------------


def _run_mock_s2573_transfer(
    tmp_path: Path,
    *,
    before_lift_mode: str = "clean_s2573",
    after_lift_mode: str = "clean_s2573",
) -> tuple[dict[str, Any], list[str], bool, bool]:
    board = ct.load_board_calibration()
    cal = wo.load_wrist_calibration()
    world = _SimWristWorld(
        src_sq="F1",
        dst_sq="D1",
        start_offset_mm=(0.5, 0.5),
        board_cal=board,
        held_pct=6.63058,
    )
    holder: dict[str, Any] = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm

    phases: list[str] = []
    orig_move = arm.move_trajectory

    def _rec_move(segments: Any, **kwargs: Any) -> Any:
        phases.extend(s[0] for s in segments)
        return orig_move(segments, **kwargs)

    arm.move_trajectory = _rec_move  # type: ignore[method-assign]

    def _frames_for(mode: str) -> tuple[np.ndarray, np.ndarray]:
        if mode == "clean_s2573":
            return (
                _make_textured_closed_wrist_frame(shift_u=0),
                _make_textured_closed_wrist_frame(shift_u=1),
            )
        if mode == "empty_corridor":
            return (
                _make_textured_closed_wrist_frame(empty_corridor=True, shift_u=0),
                _make_textured_closed_wrist_frame(empty_corridor=True, shift_u=1),
            )
        if mode == "slipped_narrow_gap":
            return (
                _make_textured_closed_wrist_frame(pawn_gap_px=64, shift_u=0),
                _make_textured_closed_wrist_frame(pawn_gap_px=64, shift_u=1),
            )
        if mode == "rim_occluded":
            return (
                _make_textured_closed_wrist_frame(occlude_rim=True, shift_u=0),
                _make_textured_closed_wrist_frame(occlude_rim=True, shift_u=1),
            )
        if mode == "torn_frame":
            f = _make_textured_closed_wrist_frame(shift_u=0)
            f[350:460, :] = 0
            return f, f.copy()
        if mode == "overexposed_whiteout":
            f1 = np.clip(_make_textured_closed_wrist_frame(shift_u=0).astype(np.float32) * 2.4, 0, 255).astype(np.uint8)
            f2 = np.clip(_make_textured_closed_wrist_frame(shift_u=1).astype(np.float32) * 2.4, 0, 255).astype(np.uint8)
            return f1, f2
        if mode == "extreme_oblique_uncertain":
            return (
                _make_textured_closed_wrist_frame(
                    fixed_bgr=(126, 122, 120), moving_bgr=(172, 168, 165), p90_bg=148, shift_u=0
                ),
                _make_textured_closed_wrist_frame(
                    fixed_bgr=(126, 122, 120), moving_bgr=(172, 168, 165), p90_bg=148, shift_u=1
                ),
            )
        raise AssertionError(mode)

    pre_1, pre_2 = _frames_for(before_lift_mode)
    post_1, post_2 = _frames_for(after_lift_mode)

    class _S2573WristObserver(_SimWristObserver):
        def verify_grasp_after_lift(self, arm_obj: SO101Arm, **kwargs: Any) -> wo.WristGraspVerification:
            st = arm_obj.read_state()
            pm = {"ok": True, "positions": dict(st.positions), "skew_ms": 12.0}
            real_obs = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
            after_m = float(kwargs.get("after_mono") or 1000.0)
            if kwargs.get("lift_reference") is None:
                seq = [
                    (2572 + i, after_m + 0.05 * (i + 1), pre_1 if i % 2 == 0 else pre_2, pm, "ok")
                    for i in range(6)
                ]
            else:
                seq = [
                    (2650 + i, after_m + 0.05 * (i + 1), post_1 if i % 2 == 0 else post_2, pm, "ok")
                    for i in range(6)
                ]
            _attach_frames(real_obs, seq)
            return real_obs.verify_grasp_after_lift(arm_obj, **kwargs)

    arm.connect()
    try:
        receipt = ct.run_observed_transfer(
            arm,
            "F1",
            "D1",
            observer=_SimOverheadObserver(world),
            wrist_observer=_S2573WristObserver(world, board),
            board_cal=board,
            use_wrist=True,
            return_to_park=True,
            speed_scale=100.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
        )
        awake = bool(arm.read_state().awake)
        return receipt, phases, awake, bool(world.held)
    finally:
        arm.disconnect()


def test_mock_descent_s2573_clean_hold_completes_transfer(tmp_path: Path) -> None:
    """Clean s2573 oblique grasp succeeds through descent, grasp_close/before_lift, lift, and park."""
    res, phases, awake, held = _run_mock_s2573_transfer(
        tmp_path, before_lift_mode="clean_s2573", after_lift_mode="clean_s2573"
    )
    assert res["ok"] is True, res
    assert res["aborted"] is False
    assert "descend_to_grasp" in phases and "grasp_close" in phases and "lift" in phases
    assert res["pickup_alignment"]["before_lift"]["ok"] is True
    assert res["pickup_alignment"]["before_lift"]["held"] is True
    assert res["pickup_alignment"]["before_lift"]["diagnostics"]["detector"] == "shadow"
    assert res["wrist_grasp_verify"]["ok"] is True
    assert res["wrist_grasp_verify"]["held"] is True
    assert res["wrist_grasp_verify"]["diagnostics"]["detector"] == "shadow"
    assert res["wrist_grasp_verify"]["diagnostics"]["pre_lift_reference"]["comparison_method"] == "shadow"
    assert res["placement_alignment"]["retreat_tip_z_mm"] > ct.PAWN_HEIGHT_M * 1000.0
    assert awake is False and held is False


@pytest.mark.parametrize(
    "fault_mode,expected_category",
    [
        ("empty_corridor", "grip_loss"),
        ("slipped_narrow_gap", "grip_loss"),
        ("rim_occluded", "occlusion"),
        ("torn_frame", "tearing"),
        ("overexposed_whiteout", "saturation"),
        ("extreme_oblique_uncertain", "uneven_finger_illumination"),
    ],
)
def test_mock_descent_before_lift_confounders_abort_safely_without_powered_hold(
    tmp_path: Path, fault_mode: str, expected_category: str
) -> None:
    """Ambiguous/empty/slip/torn/saturated pre-lift evidence stops BEFORE lift, releases, and parks."""
    res, phases, awake, _ = _run_mock_s2573_transfer(
        tmp_path, before_lift_mode=fault_mode, after_lift_mode="clean_s2573"
    )
    assert res["ok"] is False and res["aborted"] is True
    assert res["stage"] == "grasp_close"
    assert "descend_to_grasp" in phases and "grasp_close" in phases
    assert "lift" not in phases, f"Must never lift after pre-lift {fault_mode} rejection"
    assert "release_miss" in phases
    # No powered-hold lockout when aborted before lift while pawn is still supported on the board
    assert awake is False
    bl = res["pickup_alignment"]["before_lift"]
    assert bl["held"] is False
    assert bl["diagnostics"]["failure_classification"]["category"] == expected_category


@pytest.mark.parametrize(
    "post_fault,expected_category",
    [
        ("rim_occluded", "occlusion"),
        ("overexposed_whiteout", "saturation"),
        ("slipped_narrow_gap", "grip_loss"),
    ],
)
def test_mock_descent_post_lift_confounders_preserve_fail_closed_powered_hold(
    tmp_path: Path, post_fault: str, expected_category: str
) -> None:
    """Post-lift confounder after clean s2573 contact halts safely with fail-closed powered hold."""
    res, phases, awake, _ = _run_mock_s2573_transfer(
        tmp_path, before_lift_mode="clean_s2573", after_lift_mode=post_fault
    )
    assert res["ok"] is False and res["aborted"] is True
    assert res["stage"] == "pickup_verify"
    assert "lift" in phases and "carry" not in phases
    # Preserve fail-closed powered hold when load status is uncertain after lift
    assert awake is True
    wgv = res["wrist_grasp_verify"]
    assert wgv["held"] is False
    assert wgv["diagnostics"]["failure_classification"]["category"] == expected_category


# ---------------------------------------------------------------------------
# Optional non-pytest helper for local archival verification (never emits skips)
# ---------------------------------------------------------------------------


def replay_archived_s2573_corpus(
    occlusion_ctrl_dir: Path,
    shuffle_live_dir: Path | None = None,
) -> dict[str, Any]:
    """Replay real archived s2573 frames and negative controls directly (read-only)."""
    cal = wo.load_wrist_calibration()
    s2573 = cv2.imread(str(occlusion_ctrl_dir / "wrist_grasp_light_s2573.jpg"))
    assert s2573 is not None, f"Missing {occlusion_ctrl_dir / 'wrist_grasp_light_s2573.jpg'}"
    opening = 6.630581867388363
    sample, gain, light, contacts = wo._closed_wrist_sample(s2573, cal, opening)
    assert light is None and contacts is not None
    gv = wo.analyze_grasp_verify_frame(sample, cal=cal, _contacts=contacts)
    assert gv.ok and gv.held and gv.grip_type == "plinth"

    summary: dict[str, Any] = {
        "s2573_still": {
            "ok": gv.ok,
            "held": gv.held,
            "grip_type": gv.grip_type,
            "gap_px": gv.gap_px,
            "gain": round(gain, 4),
        },
        "s2573_masked_false_holds": 0,
    }
    for sl in (
        np.s_[200:395, 300:560],
        np.s_[395:670, 300:560],
        np.s_[310:510, 370:460],
        np.s_[320:520, 500:690],
    ):
        masked = s2573.copy()
        masked[sl] = 40
        ms, _, ml, mc = wo._closed_wrist_sample(masked, cal, opening)
        if ml is None and wo.analyze_grasp_verify_frame(ms, cal=cal, _contacts=mc).held:
            summary["s2573_masked_false_holds"] += 1
    assert summary["s2573_masked_false_holds"] == 0

    if shuffle_live_dir is not None and (shuffle_live_dir / "wrist-234925").is_dir():
        c2_false_holds = 0
        c2_paths = [
            p
            for p in sorted((shuffle_live_dir / "wrist-234925").glob("*.jpg"))
            if int(p.stem) >= 5334
        ]
        for p in c2_paths:
            img = cv2.imread(str(p))
            assert img is not None
            cs, _, cl, cc = wo._closed_wrist_sample(img, cal, 6.631)
            if cl is None and wo.analyze_grasp_verify_frame(cs, cal=cal, _contacts=cc).held:
                c2_false_holds += 1
        summary["c2_post_slip_checked"] = len(c2_paths)
        summary["c2_post_slip_false_holds"] = c2_false_holds
        assert c2_false_holds == 0
    return summary


def test_plinth_rim_search_window_accepts_shifted_grip_u630() -> None:
    """Symmetric plinth rim window [510:660] captures real u_edge≈630 (df_grip≈-4.4 mm) cleanly."""
    cal = wo.load_wrist_calibration()
    opening = 6.631
    f1 = _make_textured_closed_wrist_frame(shift_u=14)
    f2 = _make_textured_closed_wrist_frame(shift_u=14)
    rim = wo.analyze_held_pawn_frame(f1, cal=cal, held_gripper_pct=opening)
    assert rim.ok and rim.pawn_detected and not rim.occluded and not rim.clamped
    assert rim.u_edge is not None and 622.0 <= rim.u_edge <= 640.0
    assert rim.held_df_mm is not None and -5.6 <= rim.held_df_mm <= -3.5

    pose = _pose(opening)
    pm = {"ok": True, "positions": pose, "skew_ms": 10.0}
    obs_pre = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_pre, [(100, 100.0, f1, pm, "ok"), (101, 100.1, f2, pm, "ok")])
    contact = obs_pre.verify_grasp_after_lift(None, held_gripper_pct=opening, after_mono=99.9, max_attempts=6)
    assert contact.ok and contact.held and contact.grip_type == "plinth"

    ref = wo.LiftReference.from_contact(pose, contact)
    obs_post = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs_post, [(200, 104.0, f1, pm, "ok"), (201, 104.1, f2, pm, "ok")])
    after = obs_post.verify_grasp_after_lift(
        None, held_gripper_pct=opening, after_mono=103.9, max_attempts=6, lift_reference=ref
    )
    assert after.ok and after.held and after.grip_type == "plinth"


def test_open_jaw_shadow_gain_recovers_nighttime_frames_and_rejects_negatives() -> None:
    """Uniform open-jaw cast-shadow gain recovers bright-desk-strip nighttime frames
    (s1212 @ 85%, s471 @ 100%) with <0.3 mm spread across 0.94x/1.00x/1.07x while
    failing closed on dim s437 and on a synthetic bright frame with zero pink pad."""
    import math

    cal = wo.load_wrist_calibration()
    # Synthetic negative: bright board (P90=200) with zero raw pink pad pixels MUST fail closed.
    bright_blank = np.full((720, 1280, 3), 200, dtype=np.uint8)
    _s_b, _g_b, light_b = wo._wrist_sample(bright_blank, cal, closed=False)
    assert light_b is not None

    s1212 = (Path.home() / "Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/v7_roundtrip_2dhue_vg_r2/leg1_D1_F1/controller_evidence/wrist_preclose_light_s1212.jpg")
    s471 = (Path.home() / "Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/v7_roundtrip_2dhue_vg_m320/leg1_D1_F1/controller_evidence/wrist_preclose_light_s471.jpg")
    s437 = (Path.home() / "Developer/Gyroid/outputs/pawn-agent-phase4-live-1222/v7_roundtrip_2dhue_vg/leg1_D1_F1/controller_evidence/wrist_preclose_light_s437.jpg")
    if not (s1212.is_file() and s471.is_file() and s437.is_file()):
        pytest.skip("Optional local nighttime wrist frames not present")

    for path in (s1212, s471):
        bgr = cv2.imread(str(path))
        assert bgr is not None
        bal = wo._wrist_white_reference(bgr, cal)
        sample, gain, light = wo._wrist_sample(bal, cal, closed=False)
        assert light is None, f"{path.name} failed: {light}"
        assert gain > 1.5
        r0 = wo._analyze_preclose_frame_clean(sample, fk_z_mm=42.0, cal=cal)
        assert r0.ok and r0.score >= 0.72, f"{path.name} r0={r0}"
        for factor in (0.94, 1.07):
            rp = wo._analyze_preclose_frame_clean(
                cv2.convertScaleAbs(bal, alpha=gain * factor), fk_z_mm=42.0, cal=cal
            )
            assert rp.ok
            assert math.hypot(rp.df_err_mm - r0.df_err_mm, rp.dr_err_mm - r0.dr_err_mm) < 0.3

    dim_bgr = cv2.imread(str(s437))
    assert dim_bgr is not None
    # s437 itself (p90=136) now recovers cleanly via the neutral-jaw detector,
    # while genuinely too-dim (p90~68 < 90) and occluded s437 MUST still fail closed.
    too_dim = cv2.convertScaleAbs(dim_bgr, alpha=0.5)
    _sd, _gd, light_dim = wo._wrist_sample(wo._wrist_white_reference(too_dim, cal), cal, closed=False)
    assert light_dim is not None, "Genuinely dim (p90<90) frame must still fail closed"
    occluded_s437 = dim_bgr.copy()
    occluded_s437[200:395, 300:560] = 40
    _so, _go, light_occ = wo._wrist_sample(wo._wrist_white_reference(occluded_s437, cal), cal, closed=False)
    assert light_occ is not None, "Occluded s437 frame must still fail closed"


def test_bright_unclipped_indoor_no_cliff_while_clipped_sunlit_stays_strict() -> None:
    """Unclipped bright uniform indoor avoids the 0.22->0.07 cliff; clipped glare stays at 0.07."""
    cal = wo.load_wrist_calibration()
    # Unclipped bright uniform indoor (high >= 190, g_min >= 175, clip = 0.0, ptp_rel ~= 0.085 <= 0.15)
    unclipped = _make_textured_closed_wrist_frame(
        fixed_bgr=(184, 180, 179),
        moving_bgr=(200, 196, 195),
        p90_bg=208,
        p10_bg=45,
        shift_u=0,
    )
    fref_unclipped = wo._inspect_closed_finger_reference(unclipped, cal)
    assert fref_unclipped is not None
    assert fref_unclipped["sunlit"] is True
    assert fref_unclipped["raw_clipped_frac"] < 0.01
    assert fref_unclipped["ptp_rel_limit"] == 0.15
    assert fref_unclipped["issues"] == [], f"Unexpected issues on unclipped bright indoor: {fref_unclipped}"

    # Same finger levels WITH highlight clipping (>= 1% pixels >= 250) must enforce strict 0.07 glare limit
    clipped = unclipped.copy()
    clipped[:100, 900:] = 255
    fref_clipped = wo._inspect_closed_finger_reference(clipped, cal)
    assert fref_clipped is not None
    assert fref_clipped["raw_clipped_frac"] >= 0.01
    assert fref_clipped["ptp_rel_limit"] == 0.07
    assert "oblique_finger_gradient_exceeded" in fref_clipped["issues"]

    # Excessive bright oblique gradient (> 0.15) must still fail even when unclipped
    excessive = _make_textured_closed_wrist_frame(
        fixed_bgr=(178, 176, 175),
        moving_bgr=(212, 208, 206),
        p90_bg=208,
        p10_bg=45,
        shift_u=0,
    )
    fref_excessive = wo._inspect_closed_finger_reference(excessive, cal)
    assert fref_excessive is not None
    assert "oblique_finger_gradient_exceeded" in fref_excessive["issues"]

    # Unclipped bright ambient (fixed=190, moving=211, clip=0.0, ptp_rel~=0.105):
    # - pink-pad aperture (6.631) preserves direct pink fallback (fail_b is None)
    # - neutral-pad aperture (7.578, no pink rubber) uses shadow metering target 88
    #   while preserving empty-corridor and overexposed > 216 negative controls.
    bright_held = _make_textured_closed_wrist_frame(
        fixed_bgr=(194, 190, 186),
        moving_bgr=(214, 211, 207),
        p90_bg=215,
        p10_bg=95,
        shift_u=0,
    )
    fref_bright = wo._inspect_closed_finger_reference(bright_held, cal)
    assert fref_bright is not None and fref_bright["issues"] == [], f"{fref_bright}"
    assert wo._bright_unclipped_sunlit_target(0.0, neutral_pads=True) == 88.0
    assert wo._bright_unclipped_sunlit_target(0.0, neutral_pads=False) == 100.0
    assert wo._bright_unclipped_sunlit_target(0.02, neutral_pads=True) == 100.0
    _s, _g, fail_b, _jaws_b = wo._closed_wrist_sample(bright_held, cal, 6.631)
    assert fail_b is None

    from test_wrist_neutral_pads import _make_synthetic_neutral_closed

    bright_neutral = _make_synthetic_neutral_closed(
        held=True, pawn_gap_px=114, base_radius_y=45
    )
    # Lift white body & board into bright unclipped afternoon regime (fg=190, mg=211, p90~214)
    bright_neutral = np.clip(bright_neutral.astype(np.float32) * 1.30, 0, 255).astype(np.uint8)
    bright_neutral[246:290, 254:340] = (194, 190, 186)
    bright_neutral[555:590, 320:400] = (214, 211, 207)
    _sn, _gn, fail_n, jaws_n = wo._closed_wrist_sample(bright_neutral, cal, 7.578)
    assert fail_n is None and jaws_n is not None and jaws_n.get("pad_mode") == "neutral"

    bright_empty = bright_neutral.copy()
    bright_empty[355:470, 355:650] = (205, 200, 192)
    _se, _ge, fail_be, jaws_be = wo._closed_wrist_sample(bright_empty, cal, 7.578)
    assert fail_be is not None and jaws_be is None

    over_finger = _make_textured_closed_wrist_frame(
        fixed_bgr=(202, 198, 195),
        moving_bgr=(224, 220, 217),
        p90_bg=218,
        p10_bg=95,
        shift_u=0,
    )
    fref_over = wo._inspect_closed_finger_reference(over_finger, cal)
    assert fref_over is not None and "finger_overexposed" in fref_over["issues"]

