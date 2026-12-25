"""Offline synthetic invariant and distinct-frame archive tests for same-method wrist verification.

Strictly separates:
  - Portable synthetic invariant tests (explicitly prefixed ``test_synthetic_``; may use
    synthetic renders or repeated stills explicitly labeled as synthetic fixtures).
  - Distinct-real-frame archive replays (explicitly prefixed ``test_archive_distinct_``;
    use ONLY distinct real frames with recorded ``seq`` and ``t_exposure_mono``, never
    reusing a still for two votes and never inventing empirical timestamps).
  - Per-frame negative controls (no invented timestamps).

Optional local archive roots are derived from environment variables or ``Path.home()``
and skipped cleanly when absent. Never contacts live hardware or energizes motors.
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
CODEX_1832 = ARCHIVE_ROOT / "Gyroid-Playback-1832"
CAL_V2_DIR = _resolve_root(
    "GYROID_GRIPPER_CAL_V2_DIR",
    "Documents/Codex/2026-12-19/Gyroid-Neon-1954/cell/gripper_cal_v2",
)
SHUFFLE_C2 = _resolve_root(
    "GYROID_SHUFFLE_LIVE_ROOT",
    "Developer/Gyroid/outputs/shuffle-live/wrist-234925",
)


def _read_video_frame(mp4_path: Path, meta: dict[int, dict], seq: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta[seq]["rec_idx"]))
    ok, img = cap.read()
    cap.release()
    assert ok and img is not None, f"Failed to decode seq={seq} from {mp4_path}"
    return img


def _replay_before_and_after(
    monkeypatch: pytest.MonkeyPatch,
    pre_imgs: list[tuple[int, float, np.ndarray]],
    post_imgs: list[tuple[int, float, np.ndarray]],
    pose: dict[str, float],
    remeter_clock: float,
    *,
    post_ordinary_attempts: int = 6,
) -> tuple[wo.WristGraspVerification, wo.WristGraspVerification]:
    """Run real before_lift -> LiftReference.from_contact -> after_lift with explicit provenance."""
    obs = wo.WristObserver(sleeper=lambda _: None)
    clock = [pre_imgs[0][1] - 0.001]
    monkeypatch.setattr(wo.time, "monotonic", lambda: clock[0])

    pre_iter = iter(pre_imgs)

    def cap_pre(*args, **kw):
        seq, t_exp, img = next(pre_iter)
        return (
            SimpleNamespace(seq=seq, t_exposure_mono=t_exp),
            img,
            {"positions": pose.copy(), "skew_ms": 5.0},
            "ok",
        )

    monkeypatch.setattr(obs, "capture_matched_frame", cap_pre)
    contact = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=pose["gripper"],
        after_mono=pre_imgs[0][1] - 0.001,
        max_attempts=len(pre_imgs),
    )
    json.dumps(contact.diagnostics)
    if not (contact.ok and contact.held and contact.grip_type == "plinth"):
        return contact, contact

    ref = wo.LiftReference.from_contact(pose, contact)
    clock[0] = remeter_clock
    post_iter = iter(post_imgs)

    def cap_post(*args, **kw):
        seq, t_exp, img = next(post_iter)
        return (
            SimpleNamespace(seq=seq, t_exposure_mono=t_exp),
            img,
            {"positions": pose.copy(), "skew_ms": 5.0},
            "ok",
        )

    monkeypatch.setattr(obs, "capture_matched_frame", cap_post)
    after = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=pose["gripper"],
        after_mono=post_imgs[0][1] - 0.001,
        max_attempts=post_ordinary_attempts,
        lift_reference=ref,
    )
    json.dumps(after.diagnostics)
    return contact, after


# ---------------------------------------------------------------------------
# Portable synthetic invariant tests (no external archive required)
# ---------------------------------------------------------------------------


def test_synthetic_trustworthy_pink_reference_controls() -> None:
    """Synthetic bright plinth passes all six brightness/red probes; dim, empty, waist, occluded fail."""
    cal = wo.load_wrist_calibration()

    held = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=202)
    gap, diag = wo._trustworthy_pink_reference(held, cal)
    assert gap == pytest.approx(128.0, abs=1.0)
    assert diag["p90"] >= 190
    assert diag["max_probe_delta_px"] <= 10.0

    dim = cv2.convertScaleAbs(held, alpha=0.6)
    gap_dim, diag_dim = wo._trustworthy_pink_reference(dim, cal)
    assert gap_dim is None
    assert diag_dim["pink_reference_rejected"] == "insufficient_raw_pink_signal"

    empty = _make_synthetic_wrist_held(held=False, bg_val=202)
    gap_emp, diag_emp = wo._trustworthy_pink_reference(empty, cal)
    assert gap_emp is None
    assert "not_plinth_held" in diag_emp["pink_reference_rejected"]

    waist = _make_synthetic_wrist_held(held=True, gap_px=52.0, D_base=80.0, bg_val=202)
    gap_w, diag_w = wo._trustworthy_pink_reference(waist, cal)
    assert gap_w is None
    assert "not_plinth_held" in diag_w["pink_reference_rejected"]

    occ = held.copy()
    occ[395:670, 300:560] = 40
    gap_occ, diag_occ = wo._trustworthy_pink_reference(occ, cal)
    assert gap_occ is None
    assert diag_occ["pink_reference_rejected"] == "insufficient_raw_pink_signal"

    gap_bad, diag_bad = wo._trustworthy_pink_reference("not_an_image", cal)
    assert gap_bad is None
    assert diag_bad["pink_reference_rejected"] == "non_image_frame"


@pytest.mark.skipif(
    not (CODEX_1917 / "02/controller/trial_receipt.json").is_file(),
    reason="Optional local 1917 archive not present",
)
def test_synthetic_repeated_s5094_fixture_same_method_and_perturbations(monkeypatch) -> None:
    """SYNTHETIC FIXTURE (reuses s5094.jpg for both pre-lift votes; NOT an empirical recovery).

    Exercises same-method pink confirmation (+2 px) and verifies stale exposure, -12 px inward
    collapse, +14 px outward shift, and rim occlusion all fail closed under explicit provenance.
    """
    ctrl = CODEX_1917 / "02/controller"
    rec = json.loads((ctrl / "trial_receipt.json").read_text())
    pose = dict(rec["state"]["positions"])
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }

    bl_still = cv2.imread(str(ctrl / "wrist_grasp_verify_s5094.jpg"))
    # Explicitly synthetic repeated still to construct a trustworthy two-vote pink reference
    syn_pre = [
        (5093, float(meta[5093]["t_exposure_mono"]), bl_still),
        (5094, float(meta[5094]["t_exposure_mono"]), bl_still),
    ]
    ord_imgs = [(5191, float(meta[5191]["t_exposure_mono"]), _read_video_frame(ctrl / "wrist_F1_D1.mp4", meta, 5191))] + [
        (s, float(meta[s]["t_exposure_mono"]), cv2.imread(str(ctrl / f"wrist_grasp_light_s{s}.jpg")))
        for s in (5193, 5195, 5197, 5199, 5200)
    ]
    rem_5201 = (5201, float(meta[5201]["t_exposure_mono"]), _read_video_frame(ctrl / "wrist_F1_D1.mp4", meta, 5201))
    rem_5202 = (5202, float(meta[5202]["t_exposure_mono"]), _read_video_frame(ctrl / "wrist_F1_D1.mp4", meta, 5202))
    rem_5203 = (5203, float(meta[5203]["t_exposure_mono"]), _read_video_frame(ctrl / "wrist_F1_D1.mp4", meta, 5203))
    gate = float(meta[5200]["t_recv_mono"])

    # 1. Stale exposure (s5201 exposed 25.4 ms before s5200 recv) fails closed.
    _, after_stale = _replay_before_and_after(monkeypatch, syn_pre, ord_imgs + [rem_5201, rem_5202], pose, gate)
    assert not after_stale.ok and not after_stale.held
    assert after_stale.diagnostics["remeter_failure"] == "unconfirmed_lift_pose"
    assert after_stale.diagnostics["remeter_rejection"]["failure"] == "stale_exposure"

    # 2. Fresh s5202/s5203 confirm via explicit same-method pink (+2.0 px) on this synthetic fixture.
    contact, after = _replay_before_and_after(monkeypatch, syn_pre, ord_imgs + [rem_5202, rem_5203], pose, gate)
    assert contact.diagnostics["method_gaps"] == {"pink": 89.0}
    assert after.ok and after.held and after.grip_type == "plinth"
    assert after.diagnostics["remeter"] == "confirmed"
    assert after.diagnostics["comparison_method"] == "pink"
    assert after.diagnostics["reference"]["source"] == "explicit"
    assert [v["delta_px"] for v in after.diagnostics["votes"]] == [2.0, 2.0]

    # 3. Synthetic -12 px inward collapse on second remeter frame fails closed.
    shrunk = rem_5203[2].copy()
    shrunk[460 - 12 : 660 - 12, 300:560] = rem_5203[2][460:660, 300:560]
    _, after_collapse = _replay_before_and_after(
        monkeypatch, syn_pre, ord_imgs + [rem_5202, (5203, rem_5203[1], shrunk)], pose, gate,
    )
    assert not after_collapse.ok and not after_collapse.held

    # 4. Synthetic +14 px outward jaw shift on second remeter frame fails closed.
    shifted = rem_5203[2].copy()
    shifted[460 : 460 + 14, 300:560] = rem_5203[2][430 : 430 + 14, 300:560]
    shifted[460 + 14 : 660 + 14, 300:560] = rem_5203[2][460:660, 300:560]
    _, after_shift = _replay_before_and_after(
        monkeypatch, syn_pre, ord_imgs + [rem_5202, (5203, rem_5203[1], shifted)], pose, gate,
    )
    assert not after_shift.ok and not after_shift.held

    # 5. Synthetic base-rim occlusion fails closed.
    occluded = rem_5203[2].copy()
    occluded[320:520, 500:690] = 40
    _, after_occ = _replay_before_and_after(
        monkeypatch, syn_pre, ord_imgs + [rem_5202, (5203, rem_5203[1], occluded)], pose, gate,
    )
    assert not after_occ.ok and not after_occ.held


# ---------------------------------------------------------------------------
# Distinct-real-frame archive replays (zero reused frames, real recorded seq/time)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CODEX_1917 / "01/controller/trial_receipt.json").is_file(),
    reason="Optional local 1917 archive not present",
)
@pytest.mark.parametrize("second_source", ["still", "video"])
def test_archive_distinct_1917_trial01_recovers_via_temporal_shadow(monkeypatch, second_source: str) -> None:
    """Distinct real frames for 1917/01 (vid 6222 + still/vid 6223) recover via temporal_shadow."""
    ctrl = CODEX_1917 / "01/controller"
    rec = json.loads((ctrl / "trial_receipt.json").read_text())
    pose = dict(rec["state"]["positions"])
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }
    mp4 = ctrl / "wrist_F1_D1.mp4"
    bl1 = _read_video_frame(mp4, meta, 6222)
    bl2 = cv2.imread(str(ctrl / "wrist_grasp_verify_s6223.jpg")) if second_source == "still" else _read_video_frame(mp4, meta, 6223)
    pre_imgs = [
        (6222, float(meta[6222]["t_exposure_mono"]), bl1),
        (6223, float(meta[6223]["t_exposure_mono"]), bl2),
    ]
    post_imgs = [
        (s, float(meta[s]["t_exposure_mono"]), cv2.imread(str(ctrl / f"wrist_grasp_light_s{s}.jpg")))
        for s in (6320, 6321, 6323, 6325, 6327, 6329)
    ] + [
        (6332, float(meta[6332]["t_exposure_mono"]), cv2.imread(str(ctrl / "wrist_remeter_s6332.jpg"))),
        (6333, float(meta[6333]["t_exposure_mono"]), _read_video_frame(mp4, meta, 6333)),
    ]

    contact, after = _replay_before_and_after(monkeypatch, pre_imgs, post_imgs, pose, float(meta[6329]["t_recv_mono"]))
    assert contact.diagnostics["detector"] == "pink"
    assert contact.diagnostics["method_gaps"] == {}
    assert after.ok and after.held and after.grip_type == "plinth"
    assert after.diagnostics["remeter"] == "confirmed"
    assert after.diagnostics["comparison_method"] == "temporal_shadow"
    assert after.diagnostics["reference"]["source"] == "explicit"
    assert len(after.diagnostics["votes"]) == 2
    assert all(v["reference_gap_px"] is None and v["delta_px"] is None for v in after.diagnostics["votes"])
    assert all(v["temporal_detail"]["ncc_zero_shift"] >= 0.90 for v in after.diagnostics["votes"])
    assert all(abs(v["temporal_detail"]["jaw_dv_px"]) <= 3 for v in after.diagnostics["votes"])


@pytest.mark.skipif(
    not (CODEX_1917 / "02/controller/trial_receipt.json").is_file(),
    reason="Optional local 1917 archive not present",
)
@pytest.mark.parametrize("pre_pair", [("vid5093", "still5094"), ("vid5093", "vid5094"), ("vid5092", "still5094")])
def test_archive_distinct_1917_trial02_adjacent_frames_recover_via_temporal_shadow(monkeypatch, pre_pair: tuple[str, str]) -> None:
    """Distinct adjacent real frames for 1917/02 (vid 5092/5093 + still/vid 5094) recover via temporal_shadow."""
    ctrl = CODEX_1917 / "02/controller"
    rec = json.loads((ctrl / "trial_receipt.json").read_text())
    pose = dict(rec["state"]["positions"])
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }
    mp4 = ctrl / "wrist_F1_D1.mp4"
    s1 = int(pre_pair[0].replace("vid", ""))
    img1 = _read_video_frame(mp4, meta, s1)
    img2 = cv2.imread(str(ctrl / "wrist_grasp_verify_s5094.jpg")) if pre_pair[1] == "still5094" else _read_video_frame(mp4, meta, 5094)
    pre_imgs = [
        (s1, float(meta[s1]["t_exposure_mono"]), img1),
        (5094, float(meta[5094]["t_exposure_mono"]), img2),
    ]
    post_imgs = (
        [(5191, float(meta[5191]["t_exposure_mono"]), _read_video_frame(mp4, meta, 5191))]
        + [
            (s, float(meta[s]["t_exposure_mono"]), cv2.imread(str(ctrl / f"wrist_grasp_light_s{s}.jpg")))
            for s in (5193, 5195, 5197, 5199, 5200)
        ]
        + [
            (5202, float(meta[5202]["t_exposure_mono"]), _read_video_frame(mp4, meta, 5202)),
            (5203, float(meta[5203]["t_exposure_mono"]), _read_video_frame(mp4, meta, 5203)),
        ]
    )

    contact, after = _replay_before_and_after(monkeypatch, pre_imgs, post_imgs, pose, float(meta[5200]["t_recv_mono"]))
    assert contact.diagnostics["method_gaps"] == {}
    assert after.ok and after.held and after.grip_type == "plinth"
    assert after.diagnostics["remeter"] == "confirmed"
    assert after.diagnostics["comparison_method"] == "temporal_shadow"
    assert after.diagnostics["reference"]["source"] == "explicit"


@pytest.mark.skipif(
    not (CODEX_1832 / "02/receipt.json").is_file(),
    reason="Optional local 1832 archive not present",
)
@pytest.mark.parametrize("second_source", ["still", "video"])
def test_archive_distinct_1832_trial02_recovers_on_still_and_fails_on_h264_contact(monkeypatch, second_source: str) -> None:
    """Distinct real frames for 1832/02: controller still 102967 recovers via temporal_shadow; H.264 vid 102967 fails at pre-lift contact."""
    ctrl = CODEX_1832 / "02/controller"
    rec = json.loads((CODEX_1832 / "02/receipt.json").read_text())
    pose = dict(rec["arm"]["positions"])
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }
    mp4 = ctrl / "wrist_F1_D1.mp4"
    bl1 = _read_video_frame(mp4, meta, 102966)
    bl2 = cv2.imread(str(ctrl / "wrist_grasp_verify_s102967.jpg")) if second_source == "still" else _read_video_frame(mp4, meta, 102967)
    pre_imgs = [
        (102966, float(meta[102966]["t_exposure_mono"]), bl1),
        (102967, float(meta[102967]["t_exposure_mono"]), bl2),
    ]
    post_imgs = [
        (s, float(meta[s]["t_exposure_mono"]), cv2.imread(str(ctrl / f"wrist_grasp_light_s{s}.jpg")))
        for s in (103064, 103065, 103067, 103068, 103070, 103072)
    ] + [
        (103075, float(meta[103075]["t_exposure_mono"]), _read_video_frame(mp4, meta, 103075)),
        (103076, float(meta[103076]["t_exposure_mono"]), _read_video_frame(mp4, meta, 103076)),
    ]

    contact, after = _replay_before_and_after(monkeypatch, pre_imgs, post_imgs, pose, float(meta[103072]["t_recv_mono"]))
    if second_source == "still":
        assert contact.diagnostics["method_gaps"] == {}
        assert after.ok and after.held and after.grip_type == "plinth"
        assert after.diagnostics["remeter"] == "confirmed"
        assert after.diagnostics["comparison_method"] == "temporal_shadow"
    else:
        assert not after.ok and not after.held
        assert not contact.ok and contact.reason == "wrist_exposure_unstable"


# ---------------------------------------------------------------------------
# Per-frame negative controls (zero invented timestamps)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CODEX_1917 / "empty").is_dir() or not SHUFFLE_C2.is_dir(),
    reason="Optional local negative archives not present",
)
def test_archive_negative_controls_per_frame_empty_and_c2_slip() -> None:
    """Per-frame evaluation of 1917/empty stills and C2 post-separation slip frames: 0 false holds."""
    cal = wo.load_wrist_calibration()
    paths = sorted((CODEX_1917 / "empty").glob("[135]-[012].jpg")) + [
        SHUFFLE_C2 / f"{s:05d}.jpg" for s in (5334, 5342, 5351, 5359, 5361, 5370, 5380, 5389)
    ]
    assert len(paths) == 17
    for p in paths:
        img = cv2.imread(str(p))
        assert img is not None, f"Could not read {p}"
        pk_gap, _ = wo._trustworthy_pink_reference(img, cal)
        assert pk_gap is None, f"Trustworthy pink falsely accepted negative {p.name}"
        for remeter in (False, True):
            sample, _gain, light, contacts = wo._closed_wrist_sample(img, cal, 6.631, remeter=remeter)
            if light is None:
                gv = wo.analyze_grasp_verify_frame(sample, cal=cal, _contacts=contacts)
                assert not gv.held, f"Negative {p.name} (remeter={remeter}) falsely held: {gv}"


@pytest.mark.skipif(
    not (CAL_V2_DIR / "frames").is_dir() or not (CAL_V2_DIR / "analysis_frames.csv").is_file(),
    reason="Optional local cell/gripper_cal_v2 frames not present",
)
def test_archive_negative_controls_gripper_cal_v2_trustworthy_pink_and_remeter_reject() -> None:
    """All unloaded gripper_cal_v2 frames are rejected by _trustworthy_pink_reference and shadow remeter.

    Note: The pre-existing ordinary amplified-pink branch (150 <= p90 < 190, shadow=False) is known
    to falsely report held on parked empty jaws against a dark cabinet (see verifier/recheck.md);
    this test enforces that neither our new trustworthy-pink gate nor shadow remeter ever accepts them.
    """
    cal = wo.load_wrist_calibration()
    rows = {}
    with (CAL_V2_DIR / "analysis_frames.csv").open() as fh:
        for r in csv.DictReader(fh):
            rows[Path(r["frame"]).name] = float(r["opening_pct"])
    jpgs = sorted((CAL_V2_DIR / "frames").glob("*.jpg"))
    assert len(jpgs) >= 50
    for jpg in jpgs:
        img = cv2.imread(str(jpg))
        assert img is not None
        pk_gap, _ = wo._trustworthy_pink_reference(img, cal)
        assert pk_gap is None, f"Unloaded {jpg.name} falsely passed trustworthy pink reference"
        for opening in {rows.get(jpg.name, 6.631), 6.631}:
            rs, _rg, rl, rc = wo._closed_wrist_sample(img, cal, opening, remeter=True)
            if rl is None and rc is not None:
                rv = wo.analyze_grasp_verify_frame(rs, cal=cal, _contacts=rc)
                assert not rv.held, f"Unloaded {jpg.name} (open={opening}) falsely held in remeter"


@pytest.mark.parametrize("samples,accepted", [
    ("DGG", True), ("DDD", False), ("GDG", False), ("GPG", False),
    ("GMG", False), ("GDGG", True),
])
def test_synthetic_preclose_requires_consecutive_votes(monkeypatch, samples, accepted, tmp_path):
    from sim2claw.control import chess_transfer

    obs = wo.WristObserver(sleeper=lambda _: None)
    seen = []

    def capture(arm, *, after_seq, **kwargs):
        assert after_seq == (len(seen) or None)
        kind = samples[len(seen)]
        seen.append(kind)
        img = np.full((720, 1280, 3), 12 if kind == "D" else 200, np.uint8)
        return SimpleNamespace(seq=len(seen)), img, {"positions": {}}, "skew" if kind == "P" else "ok"

    monkeypatch.setattr(obs, "capture_matched_frame", capture)
    monkeypatch.setattr(chess_transfer, "pinch_board_mm", lambda *a: (0, 0, 30))
    monkeypatch.setattr(chess_transfer, "gripper_pitch_tilt_deg", lambda *a, **kw: 0)
    monkeypatch.setattr(wo, "_signed_jaw_yaw_board_deg", lambda *a: 0)
    monkeypatch.setattr(wo, "_wrist_exposure_failure", lambda *a, **kw: None)
    monkeypatch.setattr(wo, "analyze_preclose_frame", lambda *a, **kw: wo.WristAlignmentResult(
        ok=seen[-1] == "G", pawn_detected=seen[-1] == "G", score=1.0,
        df_err_mm=0, dr_err_mm=0, uncertainty_mm=0.1))
    res = obs.check_preclose_alignment(None, max_attempts=len(samples), save_dir=tmp_path)
    assert res.ok is accepted
    if accepted:
        assert res.attempts == len(samples)
    if "D" in samples:
        assert list(tmp_path.glob("wrist_preclose_light_*.jpg"))
