"""Portable regression tests for narrow bounded stationary transient-exposure reobservation
in WristObserver.measure_in_hand_offset.

Zero hardcoded machine paths; archival replay is strictly optional via SIM2CLAW_IN_HAND_ARCHIVE_DIR.
Never energizes or connects to real hardware.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import chess_transfer as ct, wrist_observer as wo
from sim2claw.control.arm import SO101Arm
from sim2claw.control.poses import JOINTS
from test_control_wrist import _PawnSimBus, _SimOverheadObserver, _SimWristObserver, _SimWristWorld


def _make_clean_720p_closed_frame(
    *, finger_g: int = 115, p90_bg: int = 140, shift_u: int = 0, moving_offset: int = 24
) -> np.ndarray:
    """Create a portable, tear-free 720p wrist frame with uniform unpainted fingers and clear held pawn."""
    img = np.full((720, 1280, 3), 24, dtype=np.uint8)
    # Smooth horizontal gradient on right half (high contrast, zero horizontal tear seams)
    x = np.linspace(0.0, 1.0, 1280, dtype=np.float32)
    bg_col = np.clip(24.0 + (float(p90_bg) - 24.0) * np.clip((x - 0.35) / 0.25, 0.0, 1.0), 0, 255).astype(np.uint8)
    img[:, :] = bg_col[None, :, None]
    # Soft-edged uniform unpainted white fixed & moving finger patches
    # (default moving_offset=24 exceeds the 14% daylight rescale gradient so transient finger_g=121 skips rescale)
    fg_b = min(255, finger_g + 6)
    fg_r = max(0, finger_g - 4)
    mg_g = min(255, finger_g + moving_offset)
    mg_b = min(255, mg_g + 6)
    mg_r = max(0, mg_g - 4)
    img[230:310, 235:360] = (fg_b, finger_g, fg_r)
    img[540:610, 305:420] = (mg_b, mg_g, mg_r)
    # Softly blur outside the exact measurement patches so synthetic box borders never mimic a tear
    blurred = cv2.GaussianBlur(img, (21, 21), 5.0)
    blurred[246:290, 254:340] = (fg_b, finger_g, fg_r)
    blurred[555:590, 320:400] = (mg_b, mg_g, mg_r)
    # Two strong magenta-pink rubber jaw pads + dark pawn silhouette (vertical extent bounded well below tear width)
    blurred[265:345, 360:485] = (145, 92, 165)
    blurred[480:560, 360:485] = (145, 92, 165)
    blurred[365:465, 365 : 615 + shift_u] = (18, 18, 20)
    assert wo.is_bgr_frame_clean(blurred), "Synthetic test fixture must be tear-free"
    return blurred


def _default_pose(gripper_pct: float = 6.55) -> dict[str, float]:
    return {
        "shoulder_pan": -3.4,
        "shoulder_lift": -19.5,
        "elbow_flex": 0.0,
        "wrist_flex": 94.9,
        "wrist_roll": 2.9,
        "gripper": float(gripper_pct),
    }


def _attach_sequence(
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


def test_measure_in_hand_public_signature_unchanged() -> None:
    sig = inspect.signature(wo.WristObserver.measure_in_hand_offset)
    assert list(sig.parameters.keys()) == [
        "self",
        "arm",
        "board_cal",
        "held_gripper_pct",
        "after_mono",
        "max_attempts",
        "save_dir",
        "view_label",
        "max_comp_mm",
    ]


def test_transient_exposure_reobservation_requires_two_consecutive_valid_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    cal = wo.load_wrist_calibration()
    board_cal = ct.load_board_calibration()
    pose = _default_pose(6.55)
    pm = {"ok": True, "positions": pose, "skew_ms": 12.0}

    f_transient = _make_clean_720p_closed_frame(finger_g=121, p90_bg=140, shift_u=0)
    f_ok_1 = _make_clean_720p_closed_frame(finger_g=115, p90_bg=140, shift_u=0)
    f_ok_2 = _make_clean_720p_closed_frame(finger_g=116, p90_bg=140, shift_u=1)

    # Confirm the exact unmodified _closed_wrist_sample gate rejects finger_g=121 as {"raw_luma_p90", "finger"}
    _, _, light_121, _ = wo._closed_wrist_sample(f_transient, cal, 6.55)
    assert light_121 is not None and set(light_121) == {"raw_luma_p90", "finger"}

    # Stub analyze_held_pawn_frame cleanly only for valid frames (never bypassing _closed_wrist_sample)
    orig_closed = wo._closed_wrist_sample

    def _closed_for_test(bgr: np.ndarray, c: wo.WristCalibration, opening: float | None, **kw: Any):
        sample, gain, light, contacts = orig_closed(bgr, c, opening, **kw)
        if light is None:
            return sample, gain, None, contacts
        # For clean finger_g <= 118 synthetic test frames, simulate valid shadow sample while leaving 121 untouched
        fg = float(np.median(bgr[246:290, 254:340, 1]))
        if fg <= 118.0 and wo.is_bgr_frame_clean(bgr):
            return bgr, 1.5, None, {"ok": True, "gap_px": 104.0, "fixed": {"y1": 360, "cy": 305.0}, "moving": {"y0": 464, "cy": 520.0}, "vv": bgr.max(axis=2)}
        return sample, gain, light, contacts

    def _held_for_test(sample: np.ndarray, **kw: Any) -> wo.WristInHandOffset:
        return wo.WristInHandOffset(
            ok=True,
            pawn_detected=True,
            grip_type="plinth",
            held_df_mm=-3.2,
            held_dr_mm=-3.0,
            place_z_adjust_mm=0.0,
            uncertainty_mm=0.24,
            u_edge=615.0,
            D_base_px=122.0,
            edge_gx=120.0,
            right_bg_v=180.0,
            reason="wrist_held_offset_plinth",
        )

    monkeypatch.setattr(wo, "_closed_wrist_sample", _closed_for_test)
    monkeypatch.setattr(wo, "analyze_held_pawn_frame", _held_for_test)

    # 1. Transient reject on attempt 1 followed by 2 consecutive distinct valid frames -> PASS
    obs = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(
        obs,
        [
            (101, 1000.1, f_transient, pm, "ok"),
            (102, 1000.2, f_ok_1, pm, "ok"),
            (103, 1000.3, f_ok_2, pm, "ok"),
        ],
    )
    res = obs.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert res.ok and res.pawn_detected and res.grip_type == "plinth"
    assert res.attempts == 3 and res.reacquired is True
    assert res.reason == "wrist_in_hand_verified_2frame"
    assert res.diagnostics["transient_exposure_retries"] == 1
    assert len(res.diagnostics["attempts_log"]) == 3

    # 2. Vote-reset no-bridge: valid -> transient reject -> valid MUST FAIL (never bridges across reject!)
    obs_nb = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(
        obs_nb,
        [
            (201, 1000.1, f_ok_1, pm, "ok"),
            (202, 1000.2, f_transient, pm, "ok"),
            (203, 1000.3, f_ok_2, pm, "ok"),
        ],
    )
    res_nb = obs_nb.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not res_nb.ok and res_nb.reason == "wrist_exposure_unstable"
    assert res_nb.attempts == 2
    assert res_nb.diagnostics.get("persistent_exposure_failure") is True

    # 3. Persistent failure: transient -> transient -> valid stops early at attempt 2 (cannot get 2 valid in 3)
    obs_p = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(
        obs_p,
        [
            (301, 1000.1, f_transient, pm, "ok"),
            (302, 1000.2, f_transient, pm, "ok"),
            (303, 1000.3, f_ok_1, pm, "ok"),
        ],
    )
    res_p = obs_p.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not res_p.ok and res_p.reason == "wrist_exposure_unstable"
    assert res_p.attempts == 2
    assert res_p.diagnostics.get("persistent_exposure_failure") is True
    assert res_p.diagnostics["transient_exposure_retries"] == 1


@pytest.mark.parametrize(
    "case_name,bad_kind",
    [
        ("low_light_p90", "low_light"),
        ("low_contrast", "low_contrast"),
        ("dark_finger", "dark_finger"),
        ("nonuniform_occluded_finger", "occluded_finger"),
        ("contradictory_gap", "contradictory_gap"),
        ("obstructed_shadow_rim", "shadow_rim"),
    ],
)
def test_genuine_vetoes_hard_stop_on_attempt_one(
    monkeypatch: pytest.MonkeyPatch, case_name: str, bad_kind: str
) -> None:
    cal = wo.load_wrist_calibration()
    board_cal = ct.load_board_calibration()
    pose = _default_pose(6.55)
    pm = {"ok": True, "positions": pose, "skew_ms": 10.0}

    f_ok_1 = _make_clean_720p_closed_frame(finger_g=115, p90_bg=140, shift_u=0)
    f_ok_2 = _make_clean_720p_closed_frame(finger_g=116, p90_bg=140, shift_u=1)

    if bad_kind == "low_light":
        f_bad = _make_clean_720p_closed_frame(finger_g=40, p90_bg=50)
        bad_light = {"raw_luma_p90": 50.0, "finger": 40.0}
    elif bad_kind == "low_contrast":
        f_bad = np.full((720, 1280, 3), 125, dtype=np.uint8)
        bad_light = {"raw_luma_p90": 125.0, "finger": 125.0}
    elif bad_kind == "dark_finger":
        f_bad = _make_clean_720p_closed_frame(finger_g=45, p90_bg=140)
        bad_light = {"raw_luma_p90": 140.0, "finger": 45.0}
    elif bad_kind == "occluded_finger":
        f_bad = _make_clean_720p_closed_frame(finger_g=121, p90_bg=140)
        f_bad[246:270, 254:340] = 40  # non-uniform/occluded finger patch (std >> 15)
        bad_light = {"raw_luma_p90": 140.0, "finger": 121.0}
    elif bad_kind == "contradictory_gap":
        f_bad = _make_clean_720p_closed_frame(finger_g=115, p90_bg=140)
        bad_light = {"raw_fixed_px": 9000, "raw_moving_px": 9000, "gap_px": 104.0, "probe_gap_px": 80.0}
    else:
        f_bad = _make_clean_720p_closed_frame(finger_g=115, p90_bg=140)
        bad_light = {"raw_fixed_px": 9000, "raw_moving_px": 9000, "shadow_rim": "missing_direct_contrast"}

    calls = {"n": 0}

    def _closed_stub(bgr: np.ndarray, c: wo.WristCalibration, opening: float | None, **kw: Any):
        calls["n"] += 1
        if calls["n"] == 1:
            return bgr, 1.0, bad_light, None
        return bgr, 1.5, None, {"ok": True, "gap_px": 104.0, "fixed": {"y1": 360, "cy": 305.0}, "moving": {"y0": 464, "cy": 520.0}, "vv": bgr.max(axis=2)}

    monkeypatch.setattr(wo, "_closed_wrist_sample", _closed_stub)
    monkeypatch.setattr(
        wo,
        "analyze_held_pawn_frame",
        lambda sample, **kw: wo.WristInHandOffset(
            ok=True, pawn_detected=True, grip_type="plinth", held_df_mm=-3.0, held_dr_mm=-3.0, uncertainty_mm=0.2
        ),
    )

    obs = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(
        obs,
        [
            (401, 1000.1, f_bad, pm, "ok"),
            (402, 1000.2, f_ok_1, pm, "ok"),
            (403, 1000.3, f_ok_2, pm, "ok"),
        ],
    )
    res = obs.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not res.ok, f"{case_name} unexpectedly passed"
    assert res.reason == "wrist_exposure_unstable"
    assert res.attempts == 1, f"{case_name} should hard-stop on attempt 1, got {res.attempts}"
    assert res.diagnostics["transient_exposure_retries"] == 0


def test_pose_gripper_tear_stale_and_duplicate_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    cal = wo.load_wrist_calibration()
    board_cal = ct.load_board_calibration()
    pose = _default_pose(6.55)
    pm = {"ok": True, "positions": pose, "skew_ms": 10.0}

    f_transient = _make_clean_720p_closed_frame(finger_g=121, p90_bg=140)
    f_ok_1 = _make_clean_720p_closed_frame(finger_g=115, p90_bg=140, shift_u=0)
    f_ok_2 = _make_clean_720p_closed_frame(finger_g=116, p90_bg=140, shift_u=1)
    f_torn = f_ok_1.copy()
    f_torn[:260, :] = np.clip(f_torn[:260, :].astype(np.int16) + 75, 0, 255).astype(np.uint8)
    assert not wo.is_bgr_frame_clean(f_torn)

    def _closed_stub(bgr: np.ndarray, c: wo.WristCalibration, opening: float | None, **kw: Any):
        fg = float(np.median(bgr[246:290, 254:340, 1]))
        if fg > 120.0:
            return bgr, 1.0, {"raw_luma_p90": 140.0, "finger": fg}, None
        return bgr, 1.5, None, {"ok": True, "gap_px": 104.0, "fixed": {"y1": 360, "cy": 305.0}, "moving": {"y0": 464, "cy": 520.0}, "vv": bgr.max(axis=2)}

    monkeypatch.setattr(wo, "_closed_wrist_sample", _closed_stub)
    monkeypatch.setattr(
        wo,
        "analyze_held_pawn_frame",
        lambda sample, **kw: wo.WristInHandOffset(
            ok=True, pawn_detected=True, grip_type="plinth", held_df_mm=-3.1, held_dr_mm=-3.0, uncertainty_mm=0.2
        ),
    )

    # Torn frame between two valid frames -> hard fail-closed
    obs_t = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(obs_t, [(1, 1000.1, f_ok_1, pm, "ok"), (2, 1000.2, f_torn, pm, "ok"), (3, 1000.3, f_ok_2, pm, "ok")])
    rt = obs_t.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not rt.ok and rt.reason == "wrist_exposure_unstable" and rt.diagnostics.get("torn_or_invalid_frame") is True

    # Gripper drift during stationary reobservation -> hard fail-closed
    pm_gdrift = {"ok": True, "positions": {**pose, "gripper": 6.80}, "skew_ms": 10.0}
    obs_g = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(obs_g, [(1, 1000.1, f_transient, pm, "ok"), (2, 1000.2, f_ok_1, pm_gdrift, "ok"), (3, 1000.3, f_ok_2, pm_gdrift, "ok")])
    rg = obs_g.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not rg.ok and rg.reason == "wrist_exposure_unstable"
    assert rg.diagnostics["pose_instability"]["failure"] == "gripper_drift"

    # Arm pose drift during stationary reobservation -> hard fail-closed
    pm_adrift = {"ok": True, "positions": {**pose, "shoulder_lift": -18.0}, "skew_ms": 10.0}
    obs_a = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(obs_a, [(1, 1000.1, f_transient, pm, "ok"), (2, 1000.2, f_ok_1, pm_adrift, "ok"), (3, 1000.3, f_ok_2, pm_adrift, "ok")])
    ra = obs_a.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not ra.ok and ra.reason == "wrist_exposure_unstable"
    assert ra.diagnostics["pose_instability"]["failure"] == "pose_drift"

    # Stale pose skew (> 350 ms) -> hard fail-closed
    pm_stale = {"ok": True, "positions": pose, "skew_ms": 420.0}
    obs_s = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(obs_s, [(1, 1000.1, f_transient, pm, "ok"), (2, 1000.2, f_ok_1, pm_stale, "ok"), (3, 1000.3, f_ok_2, pm_stale, "ok")])
    rs = obs_s.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not rs.ok and rs.reason == "wrist_exposure_unstable"
    assert rs.diagnostics["pose_instability"]["failure"] == "invalid_pose_skew"

    # Duplicate pixels across the 2 votes after transient reject -> hard fail-closed
    obs_d = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(obs_d, [(1, 1000.1, f_transient, pm, "ok"), (2, 1000.2, f_ok_1, pm, "ok"), (3, 1000.3, f_ok_1.copy(), pm, "ok")])
    rd = obs_d.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.55, after_mono=999.0, max_attempts=3)
    assert not rd.ok and rd.reason == "wrist_exposure_unstable"
    assert rd.diagnostics.get("duplicate_frame_pixels") is True


@pytest.mark.parametrize("persistent_fail", [False, True])
def test_mock_arm_bus_guided_transfer_d1_to_f1_in_hand_reobservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persistent_fail: bool
) -> None:
    """End-to-end MockArmBus guided D1 -> F1 transfer exercising real measure_in_hand_offset logic."""
    board = ct.load_board_calibration()
    cal = wo.load_wrist_calibration()
    world = _SimWristWorld(src_sq="D1", dst_sq="F1", start_offset_mm=(-0.5, 0.5), board_cal=board, held_pct=6.63)
    holder: dict[str, Any] = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()

    f_transient = _make_clean_720p_closed_frame(finger_g=121, p90_bg=140)
    f_ok_1 = _make_clean_720p_closed_frame(finger_g=115, p90_bg=140, shift_u=0)
    f_ok_2 = _make_clean_720p_closed_frame(finger_g=116, p90_bg=140, shift_u=1)

    def _closed_stub(bgr: np.ndarray, c: wo.WristCalibration, opening: float | None, **kw: Any):
        fg = float(np.median(bgr[246:290, 254:340, 1]))
        if fg > 120.0:
            return bgr, 1.0, {"raw_luma_p90": 140.0, "finger": fg}, None
        return bgr, 1.5, None, {"ok": True, "gap_px": 104.0, "fixed": {"y1": 360, "cy": 305.0}, "moving": {"y0": 464, "cy": 520.0}, "vv": bgr.max(axis=2)}

    monkeypatch.setattr(wo, "_closed_wrist_sample", _closed_stub)
    monkeypatch.setattr(
        wo,
        "analyze_held_pawn_frame",
        lambda sample, **kw: wo.WristInHandOffset(
            ok=True,
            pawn_detected=True,
            grip_type="plinth",
            held_df_mm=round(world.held_offset_mm[0], 3),
            held_dr_mm=round(world.held_offset_mm[1], 3),
            place_z_adjust_mm=0.0,
            uncertainty_mm=0.24,
            u_edge=615.0,
            D_base_px=122.0,
            edge_gx=120.0,
            right_bg_v=180.0,
            reason="wrist_held_offset_plinth",
        ),
    )

    class _HybridWrist(_SimWristObserver):
        def measure_in_hand_offset(self, arm_obj: SO101Arm, **kwargs: Any) -> wo.WristInHandOffset:
            st = arm_obj.read_state()
            pm = {"ok": True, "positions": dict(st.positions), "skew_ms": 8.0}
            real_obs = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
            frames = (
                [(501, 1000.1, f_transient, pm, "ok"), (502, 1000.2, f_transient, pm, "ok"), (503, 1000.3, f_ok_1, pm, "ok")]
                if persistent_fail
                else [(501, 1000.1, f_transient, pm, "ok"), (502, 1000.2, f_ok_1, pm, "ok"), (503, 1000.3, f_ok_2, pm, "ok")]
            )
            _attach_sequence(real_obs, frames)
            return real_obs.measure_in_hand_offset(arm_obj, **kwargs)

    try:
        res = ct.run_observed_transfer(
            arm,
            "D1",
            "F1",
            observer=_SimOverheadObserver(world),
            wrist_observer=_HybridWrist(world, board),
            board_cal=board,
            use_wrist=True,
            return_to_park=True,
            speed_scale=100.0,
            compensate_in_hand=True,
        )
        if persistent_fail:
            assert res["ok"] is False and res["aborted"] is True
            assert res["stage"] == "in_hand_verify"
            assert res["error"] == "wrist_exposure_unstable"
            assert res["wrist_in_hand"]["diagnostics"].get("persistent_exposure_failure") is True
            # Load-preservation contract: pawn stays held and arm remains awake with torque ON
            assert world.held is True
            assert arm.read_state().awake is True
        else:
            assert res["ok"] is True, res
            assert res["wrist_in_hand"]["attempts"] == 3
            assert res["wrist_in_hand"]["reacquired"] is True
            assert res["wrist_in_hand"]["diagnostics"]["transient_exposure_retries"] == 1
            assert res["placement_alignment"]["retreat_tip_z_mm"] > ct.PAWN_HEIGHT_M * 1000.0
            assert arm.read_state().awake is False
    finally:
        arm.disconnect()


def test_optional_archival_in_hand_replay() -> None:
    """Optional portable archive test when SIM2CLAW_IN_HAND_ARCHIVE_DIR is provided."""
    root_env = os.getenv("SIM2CLAW_IN_HAND_ARCHIVE_DIR")
    if not root_env:
        pytest.skip("Set SIM2CLAW_IN_HAND_ARCHIVE_DIR to run optional archival in-hand replay")
    root = Path(root_env)
    s1029 = root / "wrist_in_hand_carry_dst_light_s1029.jpg"
    after = root / "after_wrist.jpg"
    rec_now = root / "wrist_now.jpg"
    if not (s1029.is_file() and after.is_file() and rec_now.is_file()):
        pytest.skip("Required archival stills not present in SIM2CLAW_IN_HAND_ARCHIVE_DIR")

    cal = wo.load_wrist_calibration()
    board_cal = ct.load_board_calibration()
    pose = _default_pose(6.495)
    pm = {"ok": True, "positions": pose, "skew_ms": 15.0}

    obs = wo.WristObserver(calibration=cal, sleeper=lambda _dt: None)
    _attach_sequence(
        obs,
        [
            (1029, 1000.1, cv2.imread(str(s1029)), pm, "ok"),
            (1031, 1000.2, cv2.imread(str(after)), pm, "ok"),
            (1032, 1000.3, cv2.imread(str(rec_now)), pm, "ok"),
        ],
    )
    res = obs.measure_in_hand_offset(None, board_cal=board_cal, held_gripper_pct=6.495, after_mono=999.0, max_attempts=3)
    assert res.ok and res.pawn_detected and res.grip_type == "plinth"
    assert res.attempts == 3 and res.reacquired is True
