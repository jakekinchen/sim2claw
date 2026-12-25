"""Portable regression tests for ordinary-pink pawn evidence and LiftReference geometry checks.

Covers:
  1. Portable synthetic tests (zero external files required):
     - Ordinary pink path requires calibrated base rim + direct dark-to-light contrast on BOTH
       bright nominal (p90 >= 190) and amplified (90 <= p90 < 190) closed frames.
     - Dark-background empty jaws, base-occluded frames, and flat medium-gray occluders over
       bright-to-dark edges fail closed as uncertain (ok=False, held=False, wrist_exposure_unstable),
       never false holds and never verified empty.
     - Genuine synthetic plinth/waist holds and touching/bright-corridor empty controls preserve
       exact verification semantics and exposure probes.
     - Ordinary post-lift verification with LiftReference.from_contact rejects incompatible
       same-method gap jumps (> 10 px outward or inward) and plinth->waist downgrades while
       never subtracting cross-method (shadow vs pink) gaps.
  2. Optional local archive regression tests (cleanly skipped when absent):
     - cell/gripper_cal_v2/frames (52 parked empty frames + multi-frame windows): 0 false holds.
     - cell/retreat_live/frames/*lift105*innomaker_312.jpg (19 work-pose empty captures + dimmed
       direct pink stress): 0 false holds.
     - Gyroid-Physical-1917/02 clean +14 px outward shift on remeter: fails closed.
     - Gyroid-Physical-1917/empty and C2 post-separation slip frames: 0 false holds.

Offline deterministic CV only. Never contacts live hardware or energizes motors.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_control_wrist import _make_synthetic_wrist_held

from sim2claw.control import wrist_observer as wo


def _resolve_root(env_var: str, fallback_rel: str) -> Path:
    val = os.environ.get(env_var)
    if val:
        return Path(val).expanduser()
    return Path.home() / fallback_rel


ARCHIVE_ROOT = _resolve_root("GYROID_WRIST_ARCHIVE_ROOT", "Documents/Codex/2026-12-19")
CODEX_1917 = ARCHIVE_ROOT / "Gyroid-Physical-1917"
LAB_ROOT = _resolve_root("GYROID_NEON_LAB_ROOT", "Documents/Codex/2026-12-19/Gyroid-Neon-1954")
CAL_V2_DIR = LAB_ROOT / "cell/gripper_cal_v2"
RETREAT_FRAMES_DIR = LAB_ROOT / "cell/retreat_live/frames"
SHUFFLE_C2 = _resolve_root(
    "GYROID_SHUFFLE_LIVE_ROOT",
    "Developer/Gyroid/outputs/shuffle-live/wrist-234925",
)


def _make_empty_dark_corridor(
    *,
    gap_px: int = 86,
    bg_val: int = 36,
    right_margin_val: int = 152,
    right_margin_x: int = 760,
    pad_bgr: tuple[int, int, int] = (145, 110, 210),
) -> np.ndarray:
    """Empty separated pink pads over a dark corridor with brighter region elsewhere (no pawn rim)."""
    img = np.full((720, 1280, 3), bg_val, dtype=np.uint8)
    img[:, right_margin_x:] = right_margin_val
    cy = 420
    f_y1 = cy - gap_px // 2
    m_y0 = cy + gap_px // 2
    img[max(210, f_y1 - 80) : f_y1, 370:510] = pad_bgr
    img[m_y0 : min(650, m_y0 + 80), 370:510] = pad_bgr
    return img


def _make_flat_gray_occluder_over_board_edge() -> np.ndarray:
    """Flat medium-gray occluder (V=85 >= 74) over a bright-to-dark board edge (fools Sobel gx_net alone)."""
    img = np.full((720, 1280, 3), 214, dtype=np.uint8)
    img[:, 580:] = 45
    img[320:520, 500:690] = 85
    img[360:460, 355:500] = 35
    img[280:360, 370:510] = (145, 110, 210)
    img[460:540, 370:510] = (145, 110, 210)
    return img


def _make_synthetic_waist_grip(*, gap_px: float = 60.0, u_edge: float = 583.0, v_base: float = 435.0, bg_val: int = 202) -> np.ndarray:
    """Synthetic waist grip (narrow neck between pads, full-diameter plinth to the right of pads)."""
    img = np.full((720, 1280, 3), bg_val, dtype=np.uint8)
    f_y1 = int(round(v_base - gap_px * 0.5))
    m_y0 = int(round(v_base + gap_px * 0.5))
    img[max(225, f_y1 - 80) : f_y1, 370:510] = (145, 110, 210)
    img[m_y0 : min(650, m_y0 + 80), 370:510] = (145, 110, 210)
    # Narrow waist between the pads (does not overwrite pad inner edges)
    cv2.rectangle(
        img,
        (int(round(u_edge - 250)), f_y1 + 2),
        (int(round(u_edge - 75)), m_y0 - 2),
        (28, 34, 48),
        -1,
    )
    # Full circular base plinth to the right of the pads
    cv2.ellipse(
        img,
        (int(round(u_edge - 42)), int(round(v_base))),
        (42, 74),
        0,
        0,
        360,
        (24, 30, 44),
        -1,
    )
    return img


def _run_two_frame_ordinary(
    monkeypatch: pytest.MonkeyPatch,
    frames: list[tuple[int, float, np.ndarray]],
    *,
    pose: dict[str, float] | None = None,
    opening: float | None = 6.631,
    lift_reference: wo.LiftReference | None = None,
) -> wo.WristGraspVerification:
    obs = wo.WristObserver(sleeper=lambda _: None)
    p = pose if pose is not None else {**dict.fromkeys(wo.JOINTS, 1.0), "gripper": opening or 6.631}
    it = iter(frames)

    def cap(*args, **kw):
        try:
            seq, t_exp, img = next(it)
        except StopIteration:
            return None, None, {}, "wrist_frame_timeout"
        return (
            SimpleNamespace(seq=seq, t_exposure_mono=t_exp),
            img,
            {"positions": p.copy(), "skew_ms": 2.0},
            "ok",
        )

    monkeypatch.setattr(obs, "capture_matched_frame", cap)
    return obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=opening,
        after_mono=frames[0][1] - 0.1,
        max_attempts=len(frames),
        lift_reference=lift_reference,
    )


# ---------------------------------------------------------------------------
# 1. Portable synthetic ordinary-pink pawn-evidence tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case,img",
    [
        ("amplified_parked_empty_p90_152", _make_empty_dark_corridor(gap_px=86, bg_val=36, right_margin_val=152)),
        ("bright_empty_dark_wall_p90_205", _make_empty_dark_corridor(gap_px=100, bg_val=38, right_margin_val=208)),
        ("flat_gray_occluder_negative_gx_bg", _make_flat_gray_occluder_over_board_edge()),
    ],
)
def test_synthetic_ordinary_pink_rejects_empty_dark_and_occluder_as_uncertain(
    monkeypatch: pytest.MonkeyPatch, case: str, img: np.ndarray
) -> None:
    """Ordinary pink path must never false-hold and never turn dark uncertainty into verified empty."""
    cal = wo.load_wrist_calibration()
    # Both no-remeter ordinary vote (opening=6.631 and opening=None) must stop as wrist_exposure_unstable.
    for opening in (6.631, None):
        res = _run_two_frame_ordinary(
            monkeypatch,
            [(10, 10.0, img), (11, 10.1, img)],
            opening=opening,
        )
        assert not res.ok and not res.held, f"{case} (op={opening}) must not verify held or empty: {res}"
        assert res.reason == "wrist_exposure_unstable"
        assert "shadow_rim" in res.diagnostics
        assert res.diagnostics.get("rim_detector") == "pink"
        assert res.attempts == 1  # contradictory rim stops immediately

    # _trustworthy_pink_reference must also refuse these images.
    pk_gap, pk_diag = wo._trustworthy_pink_reference(img, cal)
    assert pk_gap is None, f"{case} falsely passed _trustworthy_pink_reference: {pk_diag}"


def test_synthetic_ordinary_pink_rejects_base_masked_held_pawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Obscuring the pawn base rim on a bright pink image must fail closed as uncertain."""
    held = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=202)
    masked = held.copy()
    masked[320:520, 500:690] = 40

    res = _run_two_frame_ordinary(monkeypatch, [(1, 1.0, masked), (2, 1.1, masked)], opening=6.631)
    assert not res.ok and not res.held
    assert res.reason == "wrist_exposure_unstable"
    assert "shadow_rim" in res.diagnostics

    pk_gap, _ = wo._trustworthy_pink_reference(masked, wo.load_wrist_calibration())
    assert pk_gap is None


def test_synthetic_ordinary_pink_preserves_valid_holds_and_verified_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid bright/dim holds and touching/bright-corridor empties remain intact."""
    held_plinth = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=202)
    res_plinth = _run_two_frame_ordinary(monkeypatch, [(1, 1.0, held_plinth), (2, 1.1, held_plinth)], opening=6.631)
    assert res_plinth.ok and res_plinth.held and res_plinth.grip_type == "plinth"
    assert res_plinth.diagnostics["detector"] == "pink"
    assert "pink" in res_plinth.diagnostics["method_gaps"]

    # Amplified dim held pawn (90 <= p90 < 190) still passes with valid rim & direct contrast.
    dim_held = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=204)
    dim_held[:, :200] = (38, 38, 38)
    dim_held = cv2.convertScaleAbs(dim_held, alpha=0.51)
    res_dim = _run_two_frame_ordinary(monkeypatch, [(3, 2.0, dim_held), (4, 2.1, dim_held)], opening=None)
    assert res_dim.ok and res_dim.held and res_dim.grip_type == "plinth"

    # Touching empty jaws still confirm verified empty (ok=True, held=False).
    empty_touch = _make_synthetic_wrist_held(held=False, bg_val=202)
    res_empty = _run_two_frame_ordinary(monkeypatch, [(5, 3.0, empty_touch), (6, 3.1, empty_touch)], opening=6.631)
    assert res_empty.ok and not res_empty.held and res_empty.grip_type == "none"

    # Separated jaws over a bright empty corridor (p25 > 112) still confirm verified empty.
    bright_empty = _make_empty_dark_corridor(gap_px=110, bg_val=202, right_margin_val=202)
    res_bright_empty = _run_two_frame_ordinary(
        monkeypatch, [(7, 4.0, bright_empty), (8, 4.1, bright_empty)], opening=None
    )
    assert res_bright_empty.ok and not res_bright_empty.held


# ---------------------------------------------------------------------------
# 2. Incompatible geometry authorization with LiftReference.from_contact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "post_gap,expected_ok,expected_conflict",
    [
        (128.0, True, None),
        (120.0, True, None),
        (142.0, False, "reference_gap_conflict"),   # +14 px outward shift
        (114.0, False, "reference_gap_conflict"),   # -14 px inward collapse
        (60.0, False, "reference_grip_type_conflict"),  # plinth -> waist downgrade
    ],
)
def test_synthetic_ordinary_postlift_blocks_incompatible_geometry_via_from_contact(
    monkeypatch: pytest.MonkeyPatch,
    post_gap: float,
    expected_ok: bool,
    expected_conflict: str | None,
) -> None:
    """Ordinary post-lift votes using LiftReference.from_contact must reject >10 px same-method jumps and plinth->waist."""
    pose = {**dict.fromkeys(wo.JOINTS, 1.0), "gripper": 6.631}
    pre_img = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=202)
    contact = _run_two_frame_ordinary(
        monkeypatch, [(10, 10.0, pre_img), (11, 10.1, pre_img)], pose=pose, opening=6.631
    )
    assert contact.ok and contact.held and contact.grip_type == "plinth"
    ref = wo.LiftReference.from_contact(pose, contact)
    assert ref.contact_method == "pink"
    assert ref.contact_frame_seq == 11

    post_img = (
        _make_synthetic_waist_grip(gap_px=post_gap, bg_val=202)
        if post_gap < 80.0
        else _make_synthetic_wrist_held(held=True, gap_px=post_gap, D_base=148.0, bg_val=202)
    )
    after = _run_two_frame_ordinary(
        monkeypatch,
        [(20, 20.0, post_img), (21, 20.1, post_img)],
        pose=pose,
        opening=6.631,
        lift_reference=ref,
    )
    assert after.ok == expected_ok
    assert after.held == expected_ok
    if expected_conflict is not None:
        assert after.reason == "wrist_exposure_unstable"
        assert after.diagnostics.get("incompatible_lift_geometry") is True
        assert after.diagnostics["pre_lift_reference"]["conflict_reason"] == expected_conflict


def test_synthetic_ordinary_postlift_cross_method_shadow_after_pink_contact_requires_matching_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-primary shadow after pink contact never cross-subtracts (103-91), succeeds ONLY with
    valid matched pink-to-pink evidence, and holds unresolved when no matching detector exists."""
    pose = {**dict.fromkeys(wo.JOINTS, 1.0), "gripper": 6.631}
    contact = wo.WristGraspVerification(
        ok=True,
        held=True,
        grip_type="plinth",
        gap_px=91.0,
        frame_seq=10,
        diagnostics={"detector": "pink", "method_gaps": {"pink": 91.0}},
    )
    ref = wo.LiftReference.from_contact(pose, contact)

    # 1. With valid trustworthy pink (93.0 px, +2.0 vs 91.0) alongside shadow (103.0 px):
    #    must NOT cross-subtract 103 - 91 = +12; confirms via matched pink-to-pink.
    obs_ok = wo.WristObserver(sleeper=lambda _: None)
    seq_it_ok = iter([(20, 20.0), (21, 20.1)])

    def cap_ok(*args, **kw):
        seq, t = next(seq_it_ok)
        marker = np.zeros((1, 1, 3), dtype=np.uint8)
        return SimpleNamespace(seq=seq, t_exposure_mono=t), marker, {"positions": pose.copy(), "skew_ms": 1.0}, "ok"

    monkeypatch.setattr(obs_ok, "capture_matched_frame", cap_ok)
    monkeypatch.setattr(wo, "_closed_wrist_sample", lambda img, cal, op, remeter=False: (img, 1.5, None, {"dark_limit": 34.0}))
    monkeypatch.setattr(wo, "analyze_grasp_verify_frame", lambda img, **kw: wo.WristGraspVerification(True, True, "plinth", 103.0))
    monkeypatch.setattr(wo, "_trustworthy_pink_reference", lambda img, cal: (93.0, {"pink_gap_px": 93.0, "p90": 205}))

    after_ok = obs_ok.verify_grasp_after_lift(
        None, held_gripper_pct=6.631, after_mono=19.0, max_attempts=6, lift_reference=ref
    )
    assert after_ok.ok and after_ok.held and after_ok.grip_type == "plinth"
    assert after_ok.diagnostics["detector"] == "shadow"
    assert after_ok.diagnostics["pre_lift_reference"]["comparison_method"] == "pink"
    assert after_ok.diagnostics["pre_lift_reference"]["delta_px"] == 2.0

    # 2. Without any valid trustworthy pink on post-lift (no matching before/after detector):
    #    must hold unresolved instead of bypassing before/after comparison.
    obs_unmatched = wo.WristObserver(sleeper=lambda _: None)
    seq_it_un = iter([(20, 20.0), (21, 20.1)])

    def cap_un(*args, **kw):
        seq, t = next(seq_it_un)
        return SimpleNamespace(seq=seq, t_exposure_mono=t), seq, {"positions": pose.copy(), "skew_ms": 1.0}, "ok"

    monkeypatch.setattr(obs_unmatched, "capture_matched_frame", cap_un)
    monkeypatch.setattr(wo, "_trustworthy_pink_reference", lambda img, cal: (None, {"pink_reference_rejected": "non_image_frame"}))

    after_un = obs_unmatched.verify_grasp_after_lift(
        None, held_gripper_pct=6.631, after_mono=19.0, max_attempts=6, lift_reference=ref
    )
    assert not after_un.ok and not after_un.held
    assert after_un.reason == "wrist_exposure_unstable"
    assert after_un.diagnostics.get("incompatible_lift_geometry") is True
    assert after_un.diagnostics["pre_lift_reference"]["conflict_reason"] == "unmatched_reference_detector"
    assert after_un.diagnostics["failure_classification"]["category"] == "gap_disagreement"
    assert after_un.diagnostics["failure_classification"]["subcategory"] == "unmatched_reference_detector"


def test_synthetic_ordinary_postlift_first_vote_disagreement_on_real_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First ordinary post-lift vote disagreeing (+14 px) while second agrees (+6 px, within 8 px of first) must fail closed."""
    pose = {**dict.fromkeys(wo.JOINTS, 1.0), "gripper": 6.631}
    pre_img = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=202)
    contact = _run_two_frame_ordinary(
        monkeypatch, [(10, 10.0, pre_img), (11, 10.1, pre_img)], pose=pose, opening=6.631
    )
    assert contact.ok and contact.held
    ref = wo.LiftReference.from_contact(pose, contact)

    post1 = _make_synthetic_wrist_held(held=True, gap_px=142.0, bg_val=202)  # +14 px vs pre
    post2 = _make_synthetic_wrist_held(held=True, gap_px=134.0, bg_val=202)  # +6 px vs pre, 8 px from post1
    after = _run_two_frame_ordinary(
        monkeypatch,
        [(20, 20.0, post1), (21, 20.1, post2)],
        pose=pose,
        opening=6.631,
        lift_reference=ref,
    )
    assert not after.ok and not after.held
    assert after.reason == "wrist_exposure_unstable"
    assert after.diagnostics.get("incompatible_lift_geometry") is True
    assert after.diagnostics["pre_lift_reference"]["conflict_reason"] == "reference_gap_conflict"
    assert after.diagnostics["pre_lift_reference"]["comparison_method"] == "pink"
    assert abs(after.diagnostics["pre_lift_reference"]["delta_px"]) > 10.0


@pytest.mark.parametrize(
    "case,contact_diag,post_det,post_gaps,post_pinks,expected_ok,expected_method,expected_delta",
    [
        # 1. First vote alone disagrees (+14 px) while second agrees (+6 px) on trustworthy pink ref (90 -> 104, 96)
        (
            "first_vote_only_trustworthy_pink",
            {"detector": "pink", "method_gaps": {"pink": 90.0}},
            "pink",
            (104.0, 96.0),
            (104.0, 96.0),
            False,
            "pink",
            14.0,
        ),
        # 2. First vote alone disagrees (+14 px) via primary same-detector fallback (no trustworthy pink method_gaps)
        (
            "first_vote_only_primary_fallback",
            {"detector": "pink", "method_gaps": {}},
            "pink",
            (104.0, 96.0),
            (None, None),
            False,
            "pink",
            14.0,
        ),
        # 3. Valid upper boundary: pre=90, post1=100 (+10.0), post2=90 (0.0) -> allowed
        (
            "valid_boundary_plus10",
            {"detector": "pink", "method_gaps": {"pink": 90.0}},
            "pink",
            (100.0, 90.0),
            (100.0, 90.0),
            True,
            "pink",
            0.0,
        ),
        # 4. Valid lower boundary: pre=90, post1=80 (-10.0), post2=90 (0.0) -> allowed
        (
            "valid_boundary_minus10",
            {"detector": "pink", "method_gaps": {"pink": 90.0}},
            "pink",
            (80.0, 90.0),
            (80.0, 90.0),
            True,
            "pink",
            0.0,
        ),
        # 5. Secondary detector disagreement on vote 1: primary shadow agrees (100 -> 102, 101), secondary pink disagrees (90 -> 104, 96)
        (
            "secondary_pink_disagrees_vote1",
            {"detector": "shadow", "method_gaps": {"shadow": 100.0, "pink": 90.0}},
            "shadow",
            (102.0, 101.0),
            (104.0, 96.0),
            False,
            "pink",
            14.0,
        ),
        # 6. Secondary detector disagreement on vote 2: primary shadow agrees (100 -> 101, 102), secondary pink disagrees (90 -> 96, 104)
        (
            "secondary_pink_disagrees_vote2",
            {"detector": "shadow", "method_gaps": {"shadow": 100.0, "pink": 90.0}},
            "shadow",
            (101.0, 102.0),
            (96.0, 104.0),
            False,
            "pink",
            14.0,
        ),
        # 7. Secondary detector inter-vote split (>10 px between votes) where vote 1 also disagrees with pre-lift (90 -> 104, 92)
        (
            "secondary_pink_split_vote1_conflicts_ref",
            {"detector": "shadow", "method_gaps": {"shadow": 100.0, "pink": 90.0}},
            "shadow",
            (101.0, 101.0),
            (104.0, 92.0),
            False,
            "pink",
            14.0,
        ),
        # 8. Both shadow and secondary pink agree on both votes within 10 px -> allowed
        (
            "primary_and_secondary_both_agree",
            {"detector": "shadow", "method_gaps": {"shadow": 100.0, "pink": 90.0}},
            "shadow",
            (105.0, 97.0),
            (98.0, 92.0),
            True,
            "shadow",
            -3.0,
        ),
    ],
)
def test_synthetic_ordinary_postlift_guards_both_votes_and_all_common_detectors(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    contact_diag: dict,
    post_det: str,
    post_gaps: tuple[float, float],
    post_pinks: tuple[float | None, float | None],
    expected_ok: bool,
    expected_method: str,
    expected_delta: float,
) -> None:
    """Guard BOTH ordinary held votes for every common trustworthy detector and primary same-detector fallback."""
    pose = {**dict.fromkeys(wo.JOINTS, 1.0), "gripper": 6.631}
    pre_primary_gap = contact_diag["method_gaps"].get(contact_diag["detector"], 90.0)
    contact = wo.WristGraspVerification(
        ok=True,
        held=True,
        grip_type="plinth",
        gap_px=pre_primary_gap,
        frame_seq=10,
        diagnostics=contact_diag,
    )
    ref = wo.LiftReference.from_contact(pose, contact)
    obs = wo.WristObserver(sleeper=lambda _: None)
    idx_it = iter([0, 1])

    def cap(*args, **kw):
        idx = next(idx_it)
        # Pass a lightweight ndarray so isinstance(bgr, np.ndarray) holds for shadow's pink_aux lookup.
        marker = np.full((1, 1, 3), idx, dtype=np.uint8)
        return (
            SimpleNamespace(seq=20 + idx, t_exposure_mono=20.0 + idx * 0.1),
            marker,
            {"positions": pose.copy(), "skew_ms": 1.0},
            "ok",
        )

    def sample(img, cal, op, *, remeter=False):
        return img, 1.0, None, ({"dark_limit": 34.0} if post_det == "shadow" else None)

    def analyze(img, **kw):
        idx = int(img[0, 0, 0])
        return wo.WristGraspVerification(True, True, "plinth", post_gaps[idx])

    def pink_ref(img, cal):
        idx = int(img[0, 0, 0])
        pv = post_pinks[idx]
        if pv is None:
            return None, {"pink_reference_rejected": "probe_red_0.975_unstable"}
        return pv, {"pink_gap_px": pv, "p90": 205}

    monkeypatch.setattr(obs, "capture_matched_frame", cap)
    monkeypatch.setattr(wo, "_closed_wrist_sample", sample)
    monkeypatch.setattr(wo, "analyze_grasp_verify_frame", analyze)
    monkeypatch.setattr(wo, "_trustworthy_pink_reference", pink_ref)

    after = obs.verify_grasp_after_lift(
        None, held_gripper_pct=6.631, after_mono=19.0, max_attempts=6, lift_reference=ref
    )
    assert after.ok == expected_ok, f"{case}: {after}"
    assert after.held == expected_ok, f"{case}: {after}"
    pre_cmp = after.diagnostics["pre_lift_reference"]
    assert pre_cmp["comparison_method"] == expected_method
    assert pre_cmp["delta_px"] == expected_delta
    if not expected_ok:
        assert after.reason == "wrist_exposure_unstable"
        assert after.diagnostics.get("incompatible_lift_geometry") is True
        assert pre_cmp["conflict_reason"] == "reference_gap_conflict"


# ---------------------------------------------------------------------------
# 3. Optional local archive regressions (skipped cleanly when archives absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CAL_V2_DIR / "frames").is_dir() or not (CAL_V2_DIR / "analysis_frames.csv").is_file(),
    reason="Optional local cell/gripper_cal_v2 frames not present",
)
def test_archive_gripper_cal_v2_zero_ordinary_false_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 52 parked empty wrist frames and multi-frame windows in gripper_cal_v2 produce 0 false holds."""
    cal = wo.load_wrist_calibration()
    csv_open: dict[str, float] = {}
    with (CAL_V2_DIR / "analysis_frames.csv").open() as fh:
        for row in csv.DictReader(fh):
            csv_open[Path(row["frame"]).name] = float(row["opening_pct"])

    wrist_jpgs = [
        p for p in sorted((CAL_V2_DIR / "frames").glob("*.jpg"))
        if "innomaker_833" not in p.name and "logitech_overhead" not in p.name
    ]
    assert len(wrist_jpgs) == 52
    touching_empty = 0
    uncertain_dark = 0
    for p in wrist_jpgs:
        im = cv2.imread(str(p))
        assert im is not None
        rec_op = csv_open.get(p.name, 10.284 if "pre_" in p.name else 0.271)
        for op in {rec_op, 6.631}:
            s, _g, light, contacts = wo._closed_wrist_sample(im, cal, op)
            if light is None:
                gv = wo.analyze_grasp_verify_frame(s, cal=cal, _contacts=contacts)
                assert gv.ok and not gv.held, f"False hold on {p.name} (op={op}): {gv}"
                if op == rec_op:
                    touching_empty += 1
            elif op == rec_op and "shadow_rim" in light:
                uncertain_dark += 1
    assert touching_empty == 2
    assert uncertain_dark >= 45

    # Distinct 6-frame close6 window (ordinary vote path with NO remeter and WITH LiftReference.from_contact)
    close6 = [p for p in wrist_jpgs if "close6" in p.name][:6]
    frames = [(100 + i, 100.0 + i * 0.1, cv2.imread(str(p))) for i, p in enumerate(close6)]
    res_no_ref = _run_two_frame_ordinary(monkeypatch, frames, opening=6.631)
    assert not res_no_ref.ok and not res_no_ref.held and res_no_ref.reason == "wrist_exposure_unstable"


@pytest.mark.skipif(
    not RETREAT_FRAMES_DIR.is_dir(),
    reason="Optional local cell/retreat_live/frames not present",
)
def test_archive_retreat_live_lift105_zero_false_holds_raw_and_dimmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 19 lift105 empty work-pose captures (raw, multi-frame, and 5%-dimmed pink stress) produce 0 false holds."""
    cal = wo.load_wrist_calibration()
    lift105 = sorted(RETREAT_FRAMES_DIR.glob("*lift105*innomaker_312.jpg"))
    assert len(lift105) == 19
    for p in lift105:
        im = cv2.imread(str(p))
        assert im is not None
        op = (
            23.48 if ("open24" in p.name or "reopen24" in p.name)
            else (10.42 if "approach10" in p.name else (6.43 if "close6_r1" in p.name else 6.36))
        )
        for test_op in {op, 6.631, None}:
            s, _g, light, contacts = wo._closed_wrist_sample(im, cal, test_op)
            if light is None:
                gv = wo.analyze_grasp_verify_frame(s, cal=cal, _contacts=contacts)
                assert gv.ok and not gv.held, f"False hold on {p.name} (op={test_op}): {gv}"
        # 5%-dimmed direct ordinary pink stress on close6 frames (previously false-held on r2_d1_b0)
        if "close6" in p.name:
            dim = cv2.convertScaleAbs(im, alpha=0.95)
            s, _g, light, contacts = wo._closed_wrist_sample(dim, cal, None)
            if light is None:
                gv = wo.analyze_grasp_verify_frame(s, cal=cal, _contacts=contacts)
                assert gv.ok and not gv.held, f"Dimmed 0.95x false hold on {p.name}: {gv}"

    # Multi-frame close6_r1 and close6_r2 windows remain stopped uncertain (never verified empty, never held)
    for pat, op in [("16_lift105_close6_r1_*_innomaker_312.jpg", 6.43), ("19_lift105_close6_r2_*_innomaker_312.jpg", 6.36)]:
        paths = sorted(RETREAT_FRAMES_DIR.glob(pat))
        frames = [(200 + i, 200.0 + i * 0.1, cv2.imread(str(p))) for i, p in enumerate(paths)]
        res = _run_two_frame_ordinary(monkeypatch, frames, opening=op)
        assert not res.ok and not res.held and res.reason == "wrist_exposure_unstable"


def test_synthetic_exposure_probes_and_multi_vote_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing nominal exposure limits, brightness probes, and 2-fresh-vote requirement stay intact."""
    cal = wo.load_wrist_calibration()
    # Nominal p90 < 190 still triggers exposure failure when called directly on _wrist_exposure_failure.
    dim_180 = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=180)
    fail_p90 = wo._wrist_exposure_failure(dim_180, cal, closed=True)
    assert fail_p90 is not None and fail_p90["luma_p90"] < 190

    # A single good frame followed by an occluded frame must never authorize a hold (2 fresh votes required).
    good = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=202)
    occ = good.copy()
    occ[320:520, 500:690] = 40
    res = _run_two_frame_ordinary(monkeypatch, [(1, 1.0, good), (2, 1.1, occ)], opening=6.631)
    assert not res.ok and not res.held and res.reason == "wrist_exposure_unstable"


@pytest.mark.skipif(
    not (CODEX_1917 / "02/controller/trial_receipt.json").is_file(),
    reason="Optional local 1917/02 archive not present",
)
def test_archive_1917_02_clean_plus14px_outward_shift_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """SYNTHETIC FIXTURE: a true +14 px outward jaw shift (vacated rows 460:474 cleared) fails closed."""
    ctrl = CODEX_1917 / "02/controller"
    rec = json.loads((ctrl / "trial_receipt.json").read_text())
    pose = dict(rec["state"]["positions"])
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }
    bl_still = cv2.imread(str(ctrl / "wrist_grasp_verify_s5094.jpg"))
    cap = cv2.VideoCapture(str(ctrl / "wrist_F1_D1.mp4"))
    vid = {}
    for s in (5191, 5202, 5203):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta[s]["rec_idx"]))
        ok, im = cap.read()
        assert ok
        vid[s] = im
    cap.release()

    # Clean +14 px outward shift: clear vacated rows 460..474 before shifting the moving pad down
    clean_shift = vid[5203].copy()
    clean_shift[460 : 460 + 14, 300:560] = vid[5203][446:460, 300:560]
    clean_shift[460 + 14 : 660 + 14, 300:560] = vid[5203][460:660, 300:560]

    obs = wo.WristObserver(sleeper=lambda _: None)
    clock = [float(meta[5093]["t_exposure_mono"]) - 0.001]
    monkeypatch.setattr(wo.time, "monotonic", lambda: clock[0])
    pre_it = iter([
        (5093, float(meta[5093]["t_exposure_mono"]), bl_still),
        (5094, float(meta[5094]["t_exposure_mono"]), bl_still),
    ])
    monkeypatch.setattr(
        obs,
        "capture_matched_frame",
        lambda *a, **kw: (lambda x: (SimpleNamespace(seq=x[0], t_exposure_mono=x[1]), x[2], {"positions": pose.copy(), "skew_ms": 5.0}, "ok"))(next(pre_it)),
    )
    contact = obs.verify_grasp_after_lift(None, held_gripper_pct=pose["gripper"], after_mono=clock[0], max_attempts=2)
    assert contact.ok and contact.held
    ref = wo.LiftReference.from_contact(pose, contact)

    clock[0] = float(meta[5200]["t_recv_mono"])
    post_imgs = (
        [(5191, float(meta[5191]["t_exposure_mono"]), vid[5191])]
        + [(s, float(meta[s]["t_exposure_mono"]), cv2.imread(str(ctrl / f"wrist_grasp_light_s{s}.jpg"))) for s in (5193, 5195, 5197, 5199, 5200)]
        + [(5202, float(meta[5202]["t_exposure_mono"]), vid[5202]), (5203, float(meta[5203]["t_exposure_mono"]), clean_shift)]
    )
    post_it = iter(post_imgs)
    monkeypatch.setattr(
        obs,
        "capture_matched_frame",
        lambda *a, **kw: (lambda x: (SimpleNamespace(seq=x[0], t_exposure_mono=x[1]), x[2], {"positions": pose.copy(), "skew_ms": 5.0}, "ok"))(next(post_it)),
    )
    after = obs.verify_grasp_after_lift(
        None, held_gripper_pct=pose["gripper"], after_mono=float(meta[5191]["t_exposure_mono"]) - 0.001, max_attempts=6, lift_reference=ref
    )
    assert not after.ok and not after.held
    assert after.diagnostics["remeter_failure"] == "conflicting_grip"


@pytest.mark.skipif(
    not (CODEX_1917 / "empty").is_dir() or not SHUFFLE_C2.is_dir(),
    reason="Optional local 1917/empty or C2 archive not present",
)
def test_archive_1917_empty_and_c2_slip_zero_false_holds() -> None:
    cal = wo.load_wrist_calibration()
    paths = sorted((CODEX_1917 / "empty").glob("[135]-[012].jpg")) + [
        SHUFFLE_C2 / f"{s:05d}.jpg" for s in (5334, 5342, 5351, 5359, 5361, 5370, 5380, 5389)
    ]
    for p in paths:
        im = cv2.imread(str(p))
        assert im is not None
        for op in (6.631, None):
            s, _g, light, contacts = wo._closed_wrist_sample(im, cal, op)
            if light is None:
                gv = wo.analyze_grasp_verify_frame(s, cal=cal, _contacts=contacts)
                assert not gv.held, f"Negative {p.name} (op={op}) falsely held: {gv}"
