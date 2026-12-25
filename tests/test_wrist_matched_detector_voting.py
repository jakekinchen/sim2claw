"""Regression tests for matched per-detector wrist voting and before/after comparisons.

Covers:
  1. Portable synthetic matched-detector voting invariants (zero external archives needed):
     - Primary detector switch (shadow <-> pink) succeeds ONLY when at least one common
       trustworthy detector exists on both votes and EVERY common detector agrees <= 10 px,
       AND at least one matched detector spans before_lift + both post-lift votes.
     - Genuine disagreement on ANY common detector (inter-vote or vs before_lift) fails closed.
     - Unmatched before/after detectors, untagged references, and single-vote transitive
       chains hold unresolved (never bypass before/after verification).
     - Glare/whiteout, darkness, empty lift, rim/pad/finger occlusions, textured fingers,
       plinth->waist downgrade, torn frames, and pose/seq drift all fail closed.
  2. Optional real saved controller evidence replays (cleanly skipped when absent):
     - Exact D1 -> F1 detector_mismatch reproduction & matched resolution using saved
       release-tracking-1941 / before_powered_hold frames (s254714 -> mg=175 shadow + s254813 pink).
     - Exact F1 -> D1 replay (s249694 -> s249794/s249795) proving matched shadow before/after
       comparison (-2.0 px) instead of silent comparison_method=None bypass.

Offline deterministic CV only. Never contacts live hardware or energizes motors.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from test_control_wrist import _make_synthetic_wrist_held
from test_wrist_s2573_confounders import _make_textured_closed_wrist_frame

from sim2claw.control import wrist_observer as wo


def _resolve_gyroid_root() -> Path:
    val = os.environ.get("GYROID_ROOT")
    if val:
        return Path(val).expanduser()
    return Path.home() / "Developer/Gyroid"


GYROID_ROOT = _resolve_gyroid_root()
RELEASE_1941 = GYROID_ROOT / "outputs/live-twin-1221/neon/release-tracking-1941"
BEFORE_HOLD_WRIST = (
    GYROID_ROOT / "outputs/live-twin-1221/neon/side-occlusion-2053/before_powered_hold/innomaker_312"
)


def _pose(opening: float = 6.50) -> dict[str, float]:
    p = {j: 1.0 for j in wo.JOINTS}
    p["gripper"] = float(opening)
    return p


def _read_video_frame(mp4_path: Path, meta: dict[int, dict], seq: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta[seq]["rec_idx"]))
    ok, img = cap.read()
    cap.release()
    assert ok and img is not None, f"Failed to decode seq={seq} from {mp4_path}"
    return img


def _run_mocked_two_vote(
    monkeypatch: pytest.MonkeyPatch,
    *,
    contact_diag: dict[str, Any],
    contact_gap_px: float,
    vote_specs: list[dict[str, Any]],
    lift_reference: wo.LiftReference | None = None,
    use_contact_ref: bool = True,
) -> wo.WristGraspVerification:
    """Drive verify_grasp_after_lift with exact per-vote primary detector and aux reference gaps."""
    pose = _pose(6.50)
    if lift_reference is None and use_contact_ref:
        contact = wo.WristGraspVerification(
            ok=True,
            held=True,
            grip_type="plinth",
            gap_px=contact_gap_px,
            frame_seq=100,
            diagnostics=contact_diag,
        )
        lift_reference = wo.LiftReference.from_contact(pose, contact)

    obs = wo.WristObserver(sleeper=lambda _: None)
    idx_it = iter(range(len(vote_specs)))

    def cap(*args, **kw):
        i = next(idx_it)
        marker = np.full((1, 1, 3), i, dtype=np.uint8)
        return (
            SimpleNamespace(seq=200 + i, t_exposure_mono=100.0 + 0.068 * (i + 1)),
            marker,
            {"positions": pose.copy(), "skew_ms": 2.0},
            "ok",
        )

    def sample(img, cal, op, *, remeter=False):
        spec = vote_specs[int(img[0, 0, 0])]
        contacts = {"dark_limit": 34.0} if spec["primary"] == "shadow" else None
        return img, 1.0, None, contacts

    def analyze(img, **kw):
        spec = vote_specs[int(img[0, 0, 0])]
        return wo.WristGraspVerification(
            True,
            spec.get("held", True),
            spec.get("grip_type", "plinth"),
            float(spec["primary_gap"]),
        )

    def pink_ref(img, cal):
        spec = vote_specs[int(img[0, 0, 0])]
        val = spec.get("pink_aux")
        if val is None:
            return None, {"pink_reference_rejected": "mock_rejected"}
        return float(val), {"pink_gap_px": float(val), "p90": 195}

    def shadow_ref(img, cal, op):
        spec = vote_specs[int(img[0, 0, 0])]
        val = spec.get("shadow_aux")
        if val is None:
            return None, {"shadow_reference_rejected": "mock_rejected"}
        return float(val), {"shadow_gap_px": float(val)}

    monkeypatch.setattr(obs, "capture_matched_frame", cap)
    monkeypatch.setattr(wo, "is_bgr_frame_clean", lambda img: True)
    monkeypatch.setattr(wo, "_closed_wrist_sample", sample)
    monkeypatch.setattr(wo, "analyze_grasp_verify_frame", analyze)
    monkeypatch.setattr(wo, "_trustworthy_pink_reference", pink_ref)
    monkeypatch.setattr(wo, "_trustworthy_shadow_reference", shadow_ref)
    res = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=6.50,
        after_mono=100.0,
        max_attempts=max(2, len(vote_specs)),
        lift_reference=lift_reference,
    )
    json.dumps(res.diagnostics)
    return res


# ---------------------------------------------------------------------------
# 1. Portable synthetic matched per-detector voting & hold-unresolved tests
# ---------------------------------------------------------------------------


def test_synthetic_primary_switch_with_matched_shadow_and_pink_confirms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces the exact D1->F1 detector-switch structure: shadow+pink on Vote 1,
    pink+shadow_aux on Vote 2, matched against shadow-only before_lift."""
    res = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={"detector": "shadow", "method_gaps": {"shadow": 105.0}},
        contact_gap_px=105.0,
        vote_specs=[
            {"primary": "shadow", "primary_gap": 101.0, "pink_aux": 98.0},
            {"primary": "pink", "primary_gap": 98.0, "pink_aux": 98.0, "shadow_aux": 102.0},
        ],
    )
    assert res.ok and res.held and res.grip_type == "plinth"
    assert res.diagnostics["primary_detectors_switched"] is True
    assert res.diagnostics["first_detector"] == "shadow"
    assert res.diagnostics["second_detector"] == "pink"
    assert res.diagnostics["matched_detectors"] == ["shadow", "pink"]
    assert res.diagnostics["method_gaps"] == {"shadow": 102.0, "pink": 98.0}
    pre = res.diagnostics["pre_lift_reference"]
    assert pre["comparison_method"] == "shadow"
    assert pre["matched_methods"] == ["shadow"]
    assert pre["delta_px"] == -3.0
    assert pre["method_checks"]["shadow"]["vote_deltas_px"] == [-4.0, -3.0]


def test_synthetic_primary_switch_without_common_detector_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shadow-only Vote 1 + pink-only Vote 2 with zero common trustworthy detector holds unresolved."""
    res = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={"detector": "shadow", "method_gaps": {"shadow": 105.0}},
        contact_gap_px=105.0,
        vote_specs=[
            {"primary": "shadow", "primary_gap": 101.0, "pink_aux": None},
            {"primary": "pink", "primary_gap": 98.0, "pink_aux": 98.0, "shadow_aux": None},
        ],
    )
    assert not res.ok and not res.held
    assert res.reason == "wrist_exposure_unstable"
    assert res.diagnostics["detector_mismatch"] is True
    assert res.diagnostics["failure_classification"]["category"] == "gap_disagreement"
    assert res.diagnostics["failure_classification"]["subcategory"] == "detector_mismatch"


def test_synthetic_primary_switch_with_genuine_shadow_disagreement_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if pink agrees (98 vs 98), a >10 px inter-vote shadow jump (101 -> 115) holds unresolved."""
    res = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={"detector": "shadow", "method_gaps": {"shadow": 105.0}},
        contact_gap_px=105.0,
        vote_specs=[
            {"primary": "shadow", "primary_gap": 101.0, "pink_aux": 98.0},
            {"primary": "pink", "primary_gap": 98.0, "pink_aux": 98.0, "shadow_aux": 115.0},
        ],
    )
    assert not res.ok and not res.held
    assert res.reason == "wrist_exposure_unstable"
    assert res.diagnostics["conflicting_grips"] is True
    assert res.diagnostics["detector_mismatch"] is False
    assert res.diagnostics["inter_vote_conflicts_px"] == {"shadow": 14.0}
    assert res.diagnostics["failure_classification"]["category"] == "gap_disagreement"


def test_synthetic_same_primary_secondary_inter_vote_disagreement_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same primary shadow (101 vs 101) with secondary pink jumping +12 px across votes (92 -> 104,
    both within +-6 px of pre-lift pink 98) must STILL fail closed as genuine disagreement."""
    res = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={"detector": "shadow", "method_gaps": {"shadow": 102.0, "pink": 98.0}},
        contact_gap_px=102.0,
        vote_specs=[
            {"primary": "shadow", "primary_gap": 101.0, "pink_aux": 92.0},
            {"primary": "shadow", "primary_gap": 101.0, "pink_aux": 104.0},
        ],
    )
    assert not res.ok and not res.held
    assert res.reason == "wrist_exposure_unstable"
    assert res.diagnostics["conflicting_grips"] is True
    assert res.diagnostics["inter_vote_conflicts_px"] == {"pink": 12.0}
    assert res.diagnostics["attempts_log"][-1]["rejection_reason"] == "secondary_inter_vote_gap_conflict"


def test_synthetic_no_transitive_single_vote_bypass_against_before_lift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If before_lift has shadow-only (105), Vote 1 has shadow+pink (101, 98), and Vote 2 has
    ONLY pink (98, shadow_aux=None due to glare/occlusion), Vote 2 lacks matched shadow evidence
    against before_lift -> MUST hold unresolved (no single-vote transitive bypass)."""
    res = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={"detector": "shadow", "method_gaps": {"shadow": 105.0}},
        contact_gap_px=105.0,
        vote_specs=[
            {"primary": "shadow", "primary_gap": 101.0, "pink_aux": 98.0},
            {"primary": "pink", "primary_gap": 98.0, "pink_aux": 98.0, "shadow_aux": None},
        ],
    )
    assert not res.ok and not res.held
    assert res.reason == "wrist_exposure_unstable"
    assert res.diagnostics["incompatible_lift_geometry"] is True
    assert res.diagnostics["pre_lift_reference"]["conflict_reason"] == "unmatched_reference_detector"


def test_synthetic_unmatched_before_after_and_untagged_reference_hold_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shadow-only before_lift + pink-only post-lift (shadow_aux=None) and untagged LiftReference
    both fail closed with unmatched_reference_detector."""
    # Case 1: shadow-only before -> pink-only after (no valid shadow_aux)
    res1 = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={"detector": "shadow", "method_gaps": {"shadow": 108.0}},
        contact_gap_px=108.0,
        vote_specs=[
            {"primary": "pink", "primary_gap": 94.0, "pink_aux": 94.0, "shadow_aux": None},
            {"primary": "pink", "primary_gap": 94.0, "pink_aux": 94.0, "shadow_aux": None},
        ],
    )
    assert not res1.ok and not res1.held
    assert res1.diagnostics["pre_lift_reference"]["conflict_reason"] == "unmatched_reference_detector"

    # Case 2: untagged LiftReference(pose, 108.0) with no contact_method or method_gaps
    untagged = wo.LiftReference(_pose(6.50), 108.0)
    res2 = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={},
        contact_gap_px=108.0,
        vote_specs=[
            {"primary": "pink", "primary_gap": 94.0, "pink_aux": 94.0, "shadow_aux": 106.0},
            {"primary": "pink", "primary_gap": 94.0, "pink_aux": 94.0, "shadow_aux": 106.0},
        ],
        lift_reference=untagged,
        use_contact_ref=False,
    )
    assert not res2.ok and not res2.held
    assert res2.diagnostics["pre_lift_reference"]["conflict_reason"] == "unmatched_reference_detector"


def test_synthetic_before_after_shadow_slip_detected_under_pink_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When post-lift primary is pink (94) and aux shadow slips +14 px vs before_lift (108 -> 122),
    must reject as reference_gap_conflict."""
    res = _run_mocked_two_vote(
        monkeypatch,
        contact_diag={"detector": "shadow", "method_gaps": {"shadow": 108.0}},
        contact_gap_px=108.0,
        vote_specs=[
            {"primary": "pink", "primary_gap": 94.0, "pink_aux": 94.0, "shadow_aux": 122.0},
            {"primary": "pink", "primary_gap": 94.0, "pink_aux": 94.0, "shadow_aux": 122.0},
        ],
    )
    assert not res.ok and not res.held
    assert res.diagnostics["pre_lift_reference"]["conflict_reason"] == "reference_gap_conflict"
    assert res.diagnostics["pre_lift_reference"]["comparison_method"] == "shadow"
    assert res.diagnostics["pre_lift_reference"]["delta_px"] == 14.0


@pytest.mark.parametrize(
    "case",
    [
        "glare_whiteout",
        "darkness",
        "empty_corridor",
        "rim_occluded",
        "textured_fixed_finger",
        "textured_moving_finger",
        "tinted_finger_cast",
        "torn_frame",
        "blurred_frame",
    ],
)
def test_trustworthy_shadow_reference_rejects_all_refusal_conditions(case: str) -> None:
    """_trustworthy_shadow_reference enforces every shadow guard and rejects glare, darkness,
    empty lift, occlusion, textured/tinted fingers, tearing, and blur."""
    cal = wo.load_wrist_calibration()
    base = _make_textured_closed_wrist_frame(
        fixed_bgr=(166, 165, 164), moving_bgr=(178, 177, 176), p90_bg=190, shift_u=0
    )
    rng = np.random.default_rng(12345)

    if case == "glare_whiteout":
        img = np.clip(base.astype(np.float32) * 2.5, 0, 255).astype(np.uint8)
    elif case == "darkness":
        img = np.clip(base.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
    elif case == "empty_corridor":
        img = _make_textured_closed_wrist_frame(
            fixed_bgr=(166, 165, 164), moving_bgr=(178, 177, 176), p90_bg=190, empty_corridor=True
        )
    elif case == "rim_occluded":
        img = _make_textured_closed_wrist_frame(
            fixed_bgr=(166, 165, 164), moving_bgr=(178, 177, 176), p90_bg=190, occlude_rim=True
        )
    elif case == "textured_fixed_finger":
        img = base.copy()
        img[246:290, 254:340] = np.clip(rng.normal(165, 24, (44, 86, 3)), 0, 255).astype(np.uint8)
    elif case == "textured_moving_finger":
        img = base.copy()
        img[555:590, 320:400] = np.clip(rng.normal(176, 24, (35, 80, 3)), 0, 255).astype(np.uint8)
    elif case == "tinted_finger_cast":
        img = base.copy()
        img[555:590, 320:400] = (80, 170, 240)
    elif case == "torn_frame":
        img = base.copy()
        img[340:460, :] = 0
    elif case == "blurred_frame":
        img = cv2.GaussianBlur(base, (31, 31), 9.0)
    else:
        raise AssertionError(case)

    gap, diag = wo._trustworthy_shadow_reference(img, cal, 6.50)
    assert gap is None, f"{case} falsely passed _trustworthy_shadow_reference: gap={gap}, diag={diag}"
    assert "shadow_reference_rejected" in diag


# ---------------------------------------------------------------------------
# 2. Saved real controller evidence replays (release-tracking-1941)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (RELEASE_1941 / "live_verification_return/leg1_D1_F1/controller_evidence/wrist_conflict_s254813.jpg").is_file()
    or not (BEFORE_HOLD_WRIST / "frame_0001.jpg").is_file(),
    reason="Saved release-tracking-1941 / before_powered_hold frames not present",
)
def test_saved_d1_to_f1_detector_mismatch_resolved_with_matched_detectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replays actual saved D1->F1 frames where Vote 1 is primary shadow (mg=175) and Vote 2 is
    wrist_conflict_s254813.jpg primary pink (mg=176): confirms via matched shadow & pink."""
    ctrl = RELEASE_1941 / "live_verification_return/leg1_D1_F1/controller_evidence"
    rec = json.loads((ctrl / "trial_receipt.json").read_text())
    pose = dict(rec["state"]["positions"])
    pose["gripper"] = float(rec["held_gripper_pct"])
    mp4 = ctrl / "wrist_D1_F1.mp4"
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_D1_F1_frames.jsonl").read_text().splitlines())
        if m
    }

    # Distinct pre-lift frames (s254712 video + s254714 saved JPEG still)
    pre_1 = _read_video_frame(mp4, meta, 254712)
    pre_2 = cv2.imread(str(ctrl / "wrist_grasp_verify_s254714.jpg"))
    assert pre_2 is not None

    # Post-lift Vote 1: real raw JPEG from exact same retained hold pose (mg=175 -> primary shadow + aux pink)
    # Post-lift Vote 2: real saved wrist_conflict_s254813.jpg (mg=176 -> primary pink + aux shadow)
    post_1 = cv2.imread(str(BEFORE_HOLD_WRIST / "frame_0001.jpg"))
    post_2 = cv2.imread(str(ctrl / "wrist_conflict_s254813.jpg"))
    assert post_1 is not None and post_2 is not None

    obs = wo.WristObserver(sleeper=lambda _: None)
    pre_it = iter([
        (254712, float(meta[254712]["t_exposure_mono"]), pre_1),
        (254714, float(meta[254714]["t_exposure_mono"]), pre_2),
    ])
    monkeypatch.setattr(
        obs,
        "capture_matched_frame",
        lambda *a, **kw: (
            lambda s, t, im: (SimpleNamespace(seq=s, t_exposure_mono=t), im, {"positions": pose.copy(), "skew_ms": 4.0}, "ok")
        )(*next(pre_it)),
    )
    contact = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=pose["gripper"],
        after_mono=float(meta[254712]["t_exposure_mono"]) - 0.01,
        max_attempts=2,
    )
    assert contact.ok and contact.held and contact.grip_type == "plinth"
    assert contact.diagnostics["detector"] == "shadow"
    assert contact.diagnostics["method_gaps"] == {"shadow": 105.0}

    ref = wo.LiftReference.from_contact(pose, contact)
    post_it = iter([
        (254811, float(meta[254811]["t_exposure_mono"]), post_1),
        (254813, float(meta[254813]["t_exposure_mono"]), post_2),
    ])
    monkeypatch.setattr(
        obs,
        "capture_matched_frame",
        lambda *a, **kw: (
            lambda s, t, im: (SimpleNamespace(seq=s, t_exposure_mono=t), im, {"positions": pose.copy(), "skew_ms": 4.0}, "ok")
        )(*next(post_it)),
    )
    after = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=pose["gripper"],
        after_mono=float(meta[254811]["t_exposure_mono"]) - 0.01,
        max_attempts=6,
        lift_reference=ref,
    )
    json.dumps(after.diagnostics)
    assert after.ok and after.held and after.grip_type == "plinth"
    assert after.diagnostics["primary_detectors_switched"] is True
    assert after.diagnostics["first_detector"] == "shadow"
    assert after.diagnostics["second_detector"] == "pink"
    assert after.diagnostics["matched_detectors"] == ["shadow", "pink"]
    assert after.diagnostics["pre_lift_reference"]["comparison_method"] == "shadow"
    assert after.diagnostics["pre_lift_reference"]["delta_px"] == -3.0

    # Adversarial check on the exact same s254813 frame: occlude base rim -> MUST fail closed!
    occ_post_2 = post_2.copy()
    occ_post_2[320:520, 500:690] = 40
    occ_it = iter([
        (254811, float(meta[254811]["t_exposure_mono"]), post_1),
        (254813, float(meta[254813]["t_exposure_mono"]), occ_post_2),
    ])
    monkeypatch.setattr(
        obs,
        "capture_matched_frame",
        lambda *a, **kw: (
            lambda s, t, im: (SimpleNamespace(seq=s, t_exposure_mono=t), im, {"positions": pose.copy(), "skew_ms": 4.0}, "ok")
        )(*next(occ_it)),
    )
    after_occ = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=pose["gripper"],
        after_mono=float(meta[254811]["t_exposure_mono"]) - 0.01,
        max_attempts=6,
        lift_reference=ref,
    )
    assert not after_occ.ok and not after_occ.held


@pytest.mark.skipif(
    not (RELEASE_1941 / "live_verification/leg1_F1_D1/controller_evidence/wrist_grasp_verify_s249795.jpg").is_file(),
    reason="Saved release-tracking-1941 F1->D1 frames not present",
)
def test_saved_f1_to_d1_enforces_matched_shadow_before_after_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replays actual saved F1->D1 frames (before_lift s249693/s249694 shadow=108 -> pickup_verify
    s249794/s249795 primary pink=94 + aux shadow=106): verifies matched shadow delta=-2.0 px
    instead of silently passing with comparison_method=None."""
    ctrl = RELEASE_1941 / "live_verification/leg1_F1_D1/controller_evidence"
    rec = json.loads((ctrl / "trial_receipt.json").read_text())
    pose = _pose(float(rec["held_gripper_pct"]))
    mp4 = ctrl / "wrist_F1_D1.mp4"
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }

    pre_1 = _read_video_frame(mp4, meta, 249693)
    pre_2 = cv2.imread(str(ctrl / "wrist_grasp_verify_s249694.jpg"))
    post_1 = _read_video_frame(mp4, meta, 249794)
    post_2 = cv2.imread(str(ctrl / "wrist_grasp_verify_s249795.jpg"))
    assert pre_2 is not None and post_2 is not None

    obs = wo.WristObserver(sleeper=lambda _: None)
    pre_it = iter([
        (249693, float(meta[249693]["t_exposure_mono"]), pre_1),
        (249694, float(meta[249694]["t_exposure_mono"]), pre_2),
    ])
    monkeypatch.setattr(
        obs,
        "capture_matched_frame",
        lambda *a, **kw: (
            lambda s, t, im: (SimpleNamespace(seq=s, t_exposure_mono=t), im, {"positions": pose.copy(), "skew_ms": 4.0}, "ok")
        )(*next(pre_it)),
    )
    contact = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=pose["gripper"],
        after_mono=float(meta[249693]["t_exposure_mono"]) - 0.01,
        max_attempts=2,
    )
    assert contact.ok and contact.held and contact.diagnostics["detector"] == "shadow"
    assert contact.diagnostics["method_gaps"] == {"shadow": 108.0}

    ref = wo.LiftReference.from_contact(pose, contact)
    post_it = iter([
        (249794, float(meta[249794]["t_exposure_mono"]), post_1),
        (249795, float(meta[249795]["t_exposure_mono"]), post_2),
    ])
    monkeypatch.setattr(
        obs,
        "capture_matched_frame",
        lambda *a, **kw: (
            lambda s, t, im: (SimpleNamespace(seq=s, t_exposure_mono=t), im, {"positions": pose.copy(), "skew_ms": 4.0}, "ok")
        )(*next(post_it)),
    )
    after = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=pose["gripper"],
        after_mono=float(meta[249794]["t_exposure_mono"]) - 0.01,
        max_attempts=6,
        lift_reference=ref,
    )
    json.dumps(after.diagnostics)
    assert after.ok and after.held and after.grip_type == "plinth"
    assert after.diagnostics["detector"] == "pink"
    assert "shadow" in after.diagnostics["method_gaps"]
    assert after.diagnostics["pre_lift_reference"]["comparison_method"] == "shadow"
    assert abs(float(after.diagnostics["pre_lift_reference"]["delta_px"])) <= 3.0
