"""Phase 6 regression tests for raw-frame pre-close tear gating vs gain-amplified probes.

Verifies:
  1. Public `analyze_preclose_frame` signature has zero skip switches and still rejects
     malformed / genuinely torn raw frames (`torn_or_invalid_frame`).
  2. `WristObserver.check_preclose_alignment` checks `is_bgr_frame_clean` on the raw 1x
     camera input before white-balance / gain normalization, rejects genuine torn raw
     frames immediately, and never bridges consecutive votes across a torn frame.
  3. Clean raw frames whose ~2x gain-amplified stability probes trip fixed-1x tear
     thresholds pass `check_preclose_alignment` when stable across 0.94x/1.07x, while
     genuinely exposure-unstable geometric shifts (> 0.5 * pre_max_frame_spread_mm) still
     fail closed (`wrist_exposure_unstable`).
  4. Optional archived Part C recheck MP4 window (`s11435..s11455`) passes cleanly while
     pre-dawn dim F1 stills (`p90=44..48`) and empty D1 stills still fail closed.
  5. End-to-end `MockArmBus` guided transfer (`F1 -> D1`) succeeds through gain-amplified
     recheck, grasp/lift verification, `trim_carry` across `release_open`, and trimmed
     open retreat (`retreat_tip_z_mm > PAWN_HEIGHT_M * 1000`).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import chess_transfer as ct
from sim2claw.control import wrist_observer as wo
from sim2claw.control.arm import MockArmBus, SO101Arm

LIVE_CAL_PATH = (Path.home() / "Developer/sim2claw/configs/control/board_calibration.json")
VAL6_ROOT = Path.home() / "Documents/Codex/2026-12-19/Gyroid-Neon-1954/cell/validation6"
PART_C_CTRL = VAL6_ROOT / "controller_qual/live_transfer_f1_d1/controller"
PART_C_RECEIPT = VAL6_ROOT / "controller_qual/live_transfer_f1_d1/last_transfer_receipt.json"
EMPTY_D1_48 = VAL6_ROOT / "prospective/live_run/frames/16_16_d1_r1_low_48_wrist_0.jpg"
SHUFFLE_ROOT = Path.home() / "Developer/Gyroid/outputs/shuffle-live"


def _make_clean_dim_720p_with_border_edge() -> np.ndarray:
    """Create a synthetic clean 720p frame (p90~114, p10~20) that is clean at 1x but trips
    `_has_horizontal_tear` when amplified by ~2x (`gain * 1.07`), matching a real
    horizontal checkerboard row edge at native y=540.
    """
    img = np.full((720, 1280, 3), 20, dtype=np.uint8)
    # Dark outer strip (left 25% of frame) so p10 ~ 20, p90 ~ 114 (p90-p10 = 94 >= 45, gain ~ 1.89x)
    # with no horizontal seam near y=120.
    img[:, 260:] = (112, 114, 114)
    # Horizontal board edge at y=540 spanning 80% of width with 2-row smooth optical ramp:
    # at 1x native steps are ~5-6 px (< 8 px exemption -> clean); at 2.02x steps are ~11-12 px (> 8 -> trips tear!)
    img[540, 260:] = (106, 108, 108)
    img[541, 260:] = (100, 102, 102)
    img[542, 260:] = (94, 96, 96)
    img[543:, 260:] = (88, 90, 90)
    # Add pink fixed jaw pad inside roi[:195] (rows 200..395, cols 300..560) so _wrist_sample passes
    img[240:340, 350:490] = (92, 62, 112)
    return img


def _make_torn_720p(base: np.ndarray) -> np.ndarray:
    torn = base.copy()
    torn[320:, :] = np.clip(torn[320:, :].astype(np.int16) + 70, 0, 255).astype(np.uint8)
    torn[:320, :] = np.clip(torn[:320, :].astype(np.int16) - 40, 0, 255).astype(np.uint8)
    return torn


def test_public_analyze_preclose_frame_signature_unchanged_and_rejects_torn() -> None:
    sig = inspect.signature(wo.analyze_preclose_frame)
    assert list(sig.parameters.keys()) == ["bgr", "fk_z_mm", "cal", "jaw_yaw_deg"]

    cal = wo.load_wrist_calibration()
    assert wo.analyze_preclose_frame(None, cal=cal).reason == "torn_or_invalid_frame"  # type: ignore[arg-type]
    assert wo.analyze_preclose_frame(np.zeros((100, 100, 3), np.uint8), cal=cal).reason == "torn_or_invalid_frame"

    torn = _make_torn_720p(_make_clean_dim_720p_with_border_edge())
    assert not wo.is_bgr_frame_clean(torn)
    res = wo.analyze_preclose_frame(torn, fk_z_mm=42.0, cal=cal)
    assert not res.ok and not res.pawn_detected and res.reason == "torn_or_invalid_frame"


def test_s920_class_partial_width_uvc_tear_rejected_at_stream_and_bgr_boundary() -> None:
    """Native 1-row UVC tear spanning ~33% of frame width must be caught at ingest & BGR check."""
    from sim2claw.control.cameras import is_torn_uvc_frame

    base = _make_clean_dim_720p_with_border_edge()
    ok_base, base_jpg = cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok_base
    assert is_torn_uvc_frame(base_jpg.tobytes()) is False
    assert wo.is_bgr_frame_clean(base) is True

    # Simulate an s920-class UVC tear at row y=247: ~33% of columns jump sharply (~55-80 luma),
    # staying under the legacy q4 35% column threshold while creating an unmistakable native 1-row seam.
    torn = base.copy()
    torn[:248, :425] = np.clip(torn[:248, :425].astype(np.int16) + 75, 0, 255).astype(np.uint8)
    ok_torn, torn_jpg = cv2.imencode(".jpg", torn, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok_torn
    assert is_torn_uvc_frame(torn_jpg.tobytes()) is True
    assert wo.is_bgr_frame_clean(torn) is False


def test_check_preclose_rejects_torn_raw_frame_before_gain_and_never_bridges_votes(monkeypatch) -> None:
    bcal = ct.load_board_calibration(LIVE_CAL_PATH)
    clean_bright = np.full((720, 1280, 3), 205, dtype=np.uint8)
    torn_raw = _make_torn_720p(clean_bright)
    assert wo.is_bgr_frame_clean(clean_bright)
    assert not wo.is_bgr_frame_clean(torn_raw)

    pose = ct.solve_square_ik("F1", z_offset_m=0.048, gripper_pct=24.0, board_cal=bcal)
    obs = wo.WristObserver(sleeper=lambda _: None)

    sample_calls: list[int] = []
    orig_sample = wo._wrist_sample

    def _spy_sample(bgr, cal, **kw):
        sample_calls.append(1)
        return orig_sample(bgr, cal, **kw)

    monkeypatch.setattr(wo, "_wrist_sample", _spy_sample)
    monkeypatch.setattr(wo, "_wrist_exposure_failure", lambda *a, **kw: None)
    monkeypatch.setattr(
        wo,
        "analyze_preclose_frame",
        lambda *a, **kw: wo.WristAlignmentResult(
            ok=True, pawn_detected=True, score=0.8, df_err_mm=1.0, dr_err_mm=0.2, uncertainty_mm=0.2, fk_z_mm=42.0
        ),
    )

    # Case 1: All torn raw frames -> rejected immediately BEFORE _wrist_sample
    seq_frames = iter([(1, torn_raw), (2, torn_raw), (3, torn_raw)])
    obs.capture_matched_frame = lambda *a, **kw: (  # type: ignore[method-assign]
        lambda s, im: (SimpleNamespace(seq=s, t_exposure_mono=10.0 + s), im, {"ok": True, "positions": pose, "skew_ms": 2.0}, "ok")
    )(*next(seq_frames))
    r_torn = obs.check_preclose_alignment(None, board_cal=bcal, after_mono=9.0, max_attempts=3)
    assert not r_torn.ok and r_torn.reason == "torn_or_invalid_frame"
    assert sample_calls == [], "Torn raw frame must be rejected before _wrist_sample!"

    # Case 2: Good -> Torn -> Good (max_attempts=3) -> torn clears good votes, MUST NOT bridge!
    seq_bridge = iter([(10, clean_bright), (11, torn_raw), (12, clean_bright)])
    obs.capture_matched_frame = lambda *a, **kw: (  # type: ignore[method-assign]
        lambda s, im: (SimpleNamespace(seq=s, t_exposure_mono=10.0 + s), im, {"ok": True, "positions": pose, "skew_ms": 2.0}, "ok")
    )(*next(seq_bridge))
    r_bridge = obs.check_preclose_alignment(None, board_cal=bcal, after_mono=9.0, max_attempts=3)
    assert not r_bridge.ok and not r_bridge.pawn_detected
    assert r_bridge.reason == "torn_or_invalid_frame"


def test_check_preclose_gain_amplified_clean_frame_passes_when_stable_and_fails_on_real_shift(monkeypatch) -> None:
    bcal = ct.load_board_calibration(LIVE_CAL_PATH)
    cal = wo.load_wrist_calibration()
    pose = ct.solve_square_ik("F1", z_offset_m=0.042, gripper_pct=24.0, board_cal=bcal)

    raw_clean = _make_clean_dim_720p_with_border_edge()
    assert wo.is_bgr_frame_clean(raw_clean), "Synthetic raw 1x frame must be clean"
    bal = wo._wrist_white_reference(raw_clean, cal, closed=False)
    sample, gain, light = wo._wrist_sample(bal, cal, closed=False)
    assert light is None and gain > 1.5
    probe_107 = cv2.convertScaleAbs(bal, alpha=gain * 1.07)
    assert not wo.is_bgr_frame_clean(probe_107), (
        "Synthetic test requires probe_107 to trip fixed-1x is_bgr_frame_clean (reproducing live s11451)"
    )

    obs = wo.WristObserver(sleeper=lambda _: None)

    # Subcase A: Stable geometry across 0.94x / 1.0x / 1.07x -> PASSES in 2 votes
    monkeypatch.setattr(
        wo,
        "_analyze_preclose_frame_clean",
        lambda bgr, **kw: wo.WristAlignmentResult(
            ok=True, pawn_detected=True, score=0.75, df_err_mm=1.2, dr_err_mm=0.3,
            uncertainty_mm=0.2, fk_z_mm=42.0, reason="preclose_pawn_aligned",
        ),
    )
    seq_ok = iter([(100, raw_clean), (101, raw_clean.copy())])
    obs.capture_matched_frame = lambda *a, **kw: (  # type: ignore[method-assign]
        lambda s, im: (SimpleNamespace(seq=s, t_exposure_mono=50.0 + s), im, {"ok": True, "positions": pose, "skew_ms": 3.0}, "ok")
    )(*next(seq_ok))
    r_ok = obs.check_preclose_alignment(None, board_cal=bcal, after_mono=49.0, max_attempts=5)
    assert r_ok.ok and r_ok.pawn_detected and r_ok.reason == "preclose_verified_2frame"
    assert r_ok.attempts == 2

    # Subcase B: Real exposure-unstable shift (> 0.5 * pre_max_frame_spread_mm = 0.7 mm) on 1.07x -> STILL REJECTED!
    call_idx = [0]

    def _shifting_clean(bgr, **kw):
        call_idx[0] += 1
        # Every 3rd call per attempt is the 1.07x probe -> inject a 1.5 mm shift!
        shift = 1.5 if (call_idx[0] % 3 == 0) else 0.0
        return wo.WristAlignmentResult(
            ok=True, pawn_detected=True, score=0.75, df_err_mm=1.2 + shift, dr_err_mm=0.3,
            uncertainty_mm=0.2, fk_z_mm=42.0, reason="preclose_pawn_aligned",
        )

    monkeypatch.setattr(wo, "_analyze_preclose_frame_clean", _shifting_clean)
    seq_bad = iter([(200 + i, raw_clean.copy()) for i in range(5)])
    obs.capture_matched_frame = lambda *a, **kw: (  # type: ignore[method-assign]
        lambda s, im: (SimpleNamespace(seq=s, t_exposure_mono=50.0 + s), im, {"ok": True, "positions": pose, "skew_ms": 3.0}, "ok")
    )(*next(seq_bad))
    r_bad = obs.check_preclose_alignment(None, board_cal=bcal, after_mono=49.0, max_attempts=5)
    assert not r_bad.ok and r_bad.reason == "wrist_exposure_unstable"
    assert r_bad.diagnostics.get("probe") == 1.07


@pytest.mark.skipif(
    not (PART_C_CTRL / "wrist_F1_D1.mp4").is_file() or not EMPTY_D1_48.is_file(),
    reason="Optional local Phase 6 Part C live recording not present",
)
def test_archive_part_c_recheck_mp4_recovers_and_negatives_stay_rejected() -> None:
    bcal = ct.load_board_calibration(LIVE_CAL_PATH)
    rec = json.loads(PART_C_RECEIPT.read_text())
    tpath = (Path.home() / "Developer/sim2claw") / rec["telemetry_paths"][1]
    trows = [json.loads(l) for l in tpath.read_text().splitlines() if l.strip()]
    pose = dict(trows[-1]["measured_deg"])

    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (PART_C_CTRL / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }
    cap = cv2.VideoCapture(str(PART_C_CTRL / "wrist_F1_D1.mp4"))
    frames = []
    for seq in range(11435, 11456):
        if seq in meta:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta[seq]["rec_idx"]))
            ok, im = cap.read()
            if ok and im is not None:
                frames.append((seq, im))
    cap.release()
    assert len(frames) == 21

    for start in (0, 5, 10, 15):
        obs = wo.WristObserver(sleeper=lambda _: None)
        it = iter(frames[start : start + 5])
        obs.capture_matched_frame = lambda *a, **kw: (  # type: ignore[method-assign]
            lambda s, im: (SimpleNamespace(seq=s, t_exposure_mono=100.0 + s * 0.033), im, {"ok": True, "positions": pose, "skew_ms": 15.0}, "ok")
        )(*next(it))
        res = obs.check_preclose_alignment(None, board_cal=bcal, after_mono=99.0, max_attempts=5)
        assert res.ok and res.pawn_detected and res.reason == "preclose_verified_2frame"
        assert res.attempts == 2

    # Empty D1 z=48mm still rejected (no false pawn)
    empty_im = cv2.imread(str(EMPTY_D1_48))
    assert empty_im is not None
    obs_e = wo.WristObserver(sleeper=lambda _: None)
    it_e = iter([(500, empty_im), (501, empty_im), (502, empty_im)])
    obs_e.capture_matched_frame = lambda *a, **kw: (  # type: ignore[method-assign]
        lambda s, im: (SimpleNamespace(seq=s, t_exposure_mono=100.0 + s * 0.033), im, {"ok": True, "positions": pose, "skew_ms": 15.0}, "ok")
    )(*next(it_e))
    res_e = obs_e.check_preclose_alignment(None, board_cal=bcal, after_mono=99.0, max_attempts=3)
    assert not res_e.ok and not res_e.pawn_detected

    # Pre-dawn dim F1 frame (p90=44) still rejected as wrist_exposure_unstable
    dim_p = SHUFFLE_ROOT / "cal-9ce7c25089844a3d9892dfcd2f6831e7/0/controller/wrist_preclose_light_s3267.jpg"
    if dim_p.is_file():
        dim_im = cv2.imread(str(dim_p))
        assert dim_im is not None
        obs_d = wo.WristObserver(sleeper=lambda _: None)
        it_d = iter([(600 + i, dim_im) for i in range(5)])
        obs_d.capture_matched_frame = lambda *a, **kw: (  # type: ignore[method-assign]
            lambda s, im: (SimpleNamespace(seq=s, t_exposure_mono=100.0 + s * 0.033), im, {"ok": True, "positions": pose, "skew_ms": 15.0}, "ok")
        )(*next(it_d))
        res_d = obs_d.check_preclose_alignment(None, board_cal=bcal, after_mono=99.0, max_attempts=5)
        assert not res_d.ok and res_d.reason == "wrist_exposure_unstable"


def test_mock_arm_bus_guided_transfer_passes_gain_amplified_recheck_and_trimmed_retreat(monkeypatch, tmp_path: Path) -> None:
    """End-to-end MockArmBus guided F1->D1 transfer exercising REAL check_preclose_alignment
    with gain-amplified raw-clean frames, trim_carry across release_open, and trimmed open retreat.
    """
    from test_control_wrist import _SimOverheadObserver, _SimWristWorld
    from test_phase5_wrist_temporal_and_retreat import _LaggingPawnSimBus

    bcal = ct.load_board_calibration(LIVE_CAL_PATH)
    raw_clean = _make_clean_dim_720p_with_border_edge()
    assert wo.is_bgr_frame_clean(raw_clean)

    world = _SimWristWorld(
        src_sq="F1", dst_sq="D1", start_offset_mm=(2.0, 0.2), board_cal=bcal, held_pct=6.63,
    )
    holder: dict[str, Any] = {}
    bus = _LaggingPawnSimBus(world, holder, lag={"shoulder_lift": 25, "elbow_flex": 20})
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "telemetry")
    holder["arm"] = arm
    arm.connect()
    try:
        # Real WristObserver running our fixed check_preclose_alignment on raw_clean (gain>1.5, probe_107 trips 1x tear)
        wobs = wo.WristObserver(sleeper=lambda _: None)
        seq_c = [1000]

        def _cap(arm_arg, **kw):
            seq_c[0] += 1
            pos = arm_arg.read_state().positions
            return (
                SimpleNamespace(seq=seq_c[0], t_exposure_mono=200.0 + seq_c[0] * 0.05),
                raw_clean.copy(),
                {"ok": True, "positions": dict(pos), "skew_ms": 3.0},
                "ok",
            )

        wobs.capture_matched_frame = _cap  # type: ignore[method-assign]
        pre_calls = [0]

        def _fake_clean(bgr, *, fk_z_mm=40.0, cal=None, jaw_yaw_deg=0.0):
            pre_calls[0] += 1
            # 3 calls per attempt (sample, 0.94, 1.07); attempts 1-2 -> 2.0 mm, recheck attempts 3-4 -> 0.4 mm
            err = 2.0 if pre_calls[0] <= 6 else 0.4
            return wo.WristAlignmentResult(
                ok=True, pawn_detected=True, score=0.76, df_err_mm=err, dr_err_mm=0.1,
                uncertainty_mm=0.2, fk_z_mm=float(fk_z_mm), reason="preclose_pawn_aligned",
            )

        monkeypatch.setattr(wo, "_analyze_preclose_frame_clean", _fake_clean)
        monkeypatch.setattr(
            wobs,
            "verify_grasp_after_lift",
            lambda *a, **kw: wo.WristGraspVerification(
                ok=True, held=True, grip_type="plinth", gap_px=100.0, frame_seq=9999, attempts=2, reason="verified_2frame",
            ),
        )
        monkeypatch.setattr(
            wobs,
            "measure_in_hand_offset",
            lambda *a, **kw: wo.WristInHandOffset(
                ok=True, pawn_detected=True, grip_type="plinth", held_df_mm=0.2, held_dr_mm=-0.1,
                place_z_adjust_mm=0.0, uncertainty_mm=0.3, attempts=2, reason="ok",
            ),
        )

        res = ct.run_observed_transfer(
            arm,
            from_sq="F1",
            to_sq="D1",
            observer=_SimOverheadObserver(world),
            wrist_observer=wobs,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=100.0,
            compensate_in_hand=True,
            use_wrist=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
        assert res["ok"] is True, f"Mock guided transfer failed: {res}"
        assert res["stage"] == "completed"
        assert res["pickup_alignment"]["converged"] is True
        assert res["pickup_alignment"]["steps_executed"] == 1
        assert res["placement_alignment"]["retreat_tip_z_mm"] > ct.PAWN_HEIGHT_M * 1000.0
        assert res["state"]["awake"] is False
        assert all(int(v) == 0 for v in res["state"]["torque_enabled"].values())
    finally:
        arm.disconnect()
