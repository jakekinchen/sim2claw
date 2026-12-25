"""Permanent offline regression tests for wrist pickup_verify oblique-daylight
normalization and overexposure gating in ``sim2claw.control.wrist_observer``.

Portable (no hardcoded machine paths); optional archival replay uses
``SIM2CLAW_REPEATABILITY_ARCHIVE_DIR``. Never connects to or energizes hardware.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import chess_transfer as ct, wrist_observer as wo
from sim2claw.control.arm import SO101Arm
from test_control_wrist import _PawnSimBus, _SimOverheadObserver, _SimWristObserver, _SimWristWorld


def _make_daylight_plinth_frame(
    *,
    fixed_g: int = 123,
    moving_g: int = 131,
    p90_bg: int = 139,
    pawn_gap_px: int = 100,
    empty_corridor: bool = False,
    occlude_rim: bool = False,
    shift_u: int = 0,
) -> np.ndarray:
    """Synthesize a clean, tear-free 720p closed-jaw wrist frame with calibrated dark pawn geometry."""
    img = np.full((720, 1280, 3), (28, 30, 32), dtype=np.uint8)
    # Smooth horizontal board/worktop background on right half (realistic p10 ~ 30, no full-row tear)
    x = np.linspace(0.0, 1.0, 1280, dtype=np.float32)
    bg_col = np.clip(30.0 + (float(p90_bg) - 30.0) * np.clip((x - 0.32) / 0.22, 0.0, 1.0), 0, 255).astype(np.uint8)
    img[:, :] = np.stack([
        np.clip(bg_col.astype(np.int16) + 2, 0, 255).astype(np.uint8),
        bg_col,
        np.clip(bg_col.astype(np.int16) - 2, 0, 255).astype(np.uint8),
    ], axis=-1)[None, :, :]

    # Unpainted white plastic fingers (cool daylight cast: B slightly > G slightly > R)
    fg = (min(255, fixed_g + 5), fixed_g, max(0, fixed_g - 5))
    mg = (min(255, moving_g + 5), moving_g, max(0, moving_g - 5))
    img[220:320, 220:370] = fg
    img[535:620, 300:430] = mg

    # Smooth edges around finger blocks before stamping exact uniform patches & pads
    img = cv2.GaussianBlur(img, (21, 21), 5.0)
    img[246:290, 254:340] = fg
    img[555:590, 320:400] = mg

    # Two opposed magenta-pink rubber jaw bands in the calibrated mechanical windows
    # _magenta_support checks: red>=40, red>=1.12*green, blue>green, red-green>=7, red+blue-2*green>=13
    cy_mid = 412
    half_gap = pawn_gap_px // 2
    y_top_contact = cy_mid - half_gap
    y_bot_contact = cy_mid + half_gap

    pad_col = (118, 92, 142)
    img[255 : y_top_contact + 1, 355:495] = pad_col
    img[y_bot_contact : 565, 355:495] = pad_col

    if not empty_corridor:
        # Dark walnut pawn head + shaft + flared plinth rim extending to u_edge ≈ 612
        pawn_col = (14, 15, 16)
        # Head/neck silhouette across columns 365..520 between contacts
        img[y_top_contact:y_bot_contact, 365:520] = pawn_col
        # Flared circular base rim (diameter ≈ 124 px, edge at u ≈ 612 + shift_u)
        u_edge = 612 + shift_u
        cv2.ellipse(
            img,
            (u_edge - 48, cy_mid),
            (48, 62),
            0.0,
            0.0,
            360.0,
            pawn_col,
            -1,
        )
        # Keep head silhouette crisp between contacts
        img[y_top_contact:y_bot_contact, 365 : u_edge - 22] = pawn_col

    if occlude_rim:
        img[320:520, 505:700] = (118, 120, 122)

    # Light local smoothing inside pawn/pad zone only so edges look realistic and tear-free
    roi = cv2.GaussianBlur(img[250:570, 345:680], (5, 5), 0.9)
    img[250:570, 345:680] = roi
    # Keep reference white patches strictly uniform
    img[246:290, 254:340] = fg
    img[555:590, 320:400] = mg
    assert wo.is_bgr_frame_clean(img), "Fixture frame must pass raw tear check"
    return img


def _pose(gripper_pct: float = 6.631) -> dict[str, float]:
    return {
        "shoulder_pan": 19.824,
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


@pytest.mark.parametrize(
    "fixed_g,moving_g,p90_bg",
    [
        (123, 131, 139),  # exact observed afternoon F1 lift regime (ptp=8, ~6.3%)
        (123, 136, 144),  # stronger oblique gradient (ptp=13, ~10.0%)
        (124, 114, 135),  # fixed brighter than moving (symmetric gradient)
        (140, 152, 165),  # brighter indoor daylight
        (115, 132, 156),  # D1 with the fixed reference shaded
    ],
)
def test_oblique_daylight_closed_sampler_and_same_method_lift_verify_pass(
    fixed_g: int, moving_g: int, p90_bg: int
) -> None:
    cal = wo.load_wrist_calibration()
    f1 = _make_daylight_plinth_frame(fixed_g=fixed_g, moving_g=moving_g, p90_bg=p90_bg, shift_u=0)
    f2 = _make_daylight_plinth_frame(fixed_g=fixed_g, moving_g=moving_g, p90_bg=p90_bg, shift_u=1)

    sample, gain, light, contacts = wo._closed_wrist_sample(f1, cal, 6.631)
    assert light is None, f"Unexpected light rejection: {light}"
    assert contacts is not None, "Expected calibrated shadow contacts after daylight rescaling"
    assert gain > 1.0

    # Full verify_grasp_after_lift with same-method shadow LiftReference
    pose = _pose(6.631)
    pm = {"ok": True, "positions": pose, "skew_ms": 12.0}
    ref = wo.LiftReference(
        pose=pose,
        contact_gap_px=100.0,
        contact_method="shadow",
        method_gaps={"shadow": 100.0},
        contact_frame_seq=815,
    )
    obs = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs, [(913, 1000.1, f1, pm, "ok"), (914, 1000.2, f2, pm, "ok")])
    res = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=6.631,
        after_mono=1000.0,
        max_attempts=6,
        lift_reference=ref,
    )
    assert res.ok and res.held and res.grip_type == "plinth"
    assert res.diagnostics["detector"] == "shadow"
    assert res.diagnostics["pre_lift_reference"]["comparison_method"] == "shadow"
    assert abs(float(res.diagnostics["pre_lift_reference"]["delta_px"])) <= 10.0


@pytest.mark.parametrize(
    "case",
    [
        "empty_corridor",
        "weak_occluded_rim",
        "blurred",
        "overexposed_whiteout",
        "torn_band",
        "occluded_moving_finger",
        "nonuniform_fixed_finger",
        "tinted_moving_finger",
        "contradictory_prelift_gap",
        "pose_mismatch",
        "stale_seq_before_contact",
        "waist_gap_too_narrow",
    ],
)
def test_daylight_lift_verify_rejects_all_negative_controls(case: str) -> None:
    cal = wo.load_wrist_calibration()
    pose = _pose(6.631)
    pm = {"ok": True, "positions": pose, "skew_ms": 10.0}
    ref = wo.LiftReference(
        pose=pose,
        contact_gap_px=100.0,
        contact_method="shadow",
        method_gaps={"shadow": 100.0},
        contact_frame_seq=815,
    )
    seq_base = 913

    if case == "empty_corridor":
        f1 = _make_daylight_plinth_frame(empty_corridor=True, shift_u=0)
        f2 = _make_daylight_plinth_frame(empty_corridor=True, shift_u=1)
    elif case == "weak_occluded_rim":
        f1 = _make_daylight_plinth_frame(occlude_rim=True, shift_u=0)
        f2 = _make_daylight_plinth_frame(occlude_rim=True, shift_u=1)
    elif case == "blurred":
        f1 = cv2.GaussianBlur(_make_daylight_plinth_frame(shift_u=0), (31, 31), 9.0)
        f2 = cv2.GaussianBlur(_make_daylight_plinth_frame(shift_u=1), (31, 31), 9.0)
    elif case == "overexposed_whiteout":
        f1 = np.clip(_make_daylight_plinth_frame(shift_u=0).astype(np.float32) * 2.6, 0, 255).astype(np.uint8)
        f2 = np.clip(_make_daylight_plinth_frame(shift_u=1).astype(np.float32) * 2.6, 0, 255).astype(np.uint8)
    elif case == "torn_band":
        f1 = _make_daylight_plinth_frame(shift_u=0)
        f1[350:460, :] = 0
        f2 = f1.copy()
    elif case == "occluded_moving_finger":
        f1 = _make_daylight_plinth_frame(moving_g=25, shift_u=0)
        f2 = _make_daylight_plinth_frame(moving_g=25, shift_u=1)
    elif case == "nonuniform_fixed_finger":
        f1 = _make_daylight_plinth_frame(shift_u=0)
        f1[246:268, 254:340] = 35
        f1[268:290, 254:340] = 215
        f2 = f1.copy()
    elif case == "tinted_moving_finger":
        f1 = _make_daylight_plinth_frame(shift_u=0)
        f1[555:590, 320:400] = (55, 131, 225)
        f2 = f1.copy()
    elif case == "contradictory_prelift_gap":
        f1 = _make_daylight_plinth_frame(pawn_gap_px=100, shift_u=0)
        f2 = _make_daylight_plinth_frame(pawn_gap_px=100, shift_u=1)
        ref = wo.LiftReference(
            pose=pose,
            contact_gap_px=126.0,
            contact_method="shadow",
            method_gaps={"shadow": 126.0},
            contact_frame_seq=815,
        )
    elif case == "pose_mismatch":
        f1 = _make_daylight_plinth_frame(shift_u=0)
        f2 = _make_daylight_plinth_frame(shift_u=1)
        pm = {"ok": True, "positions": {**pose, "shoulder_lift": pose["shoulder_lift"] + 2.5}, "skew_ms": 10.0}
    elif case == "stale_seq_before_contact":
        f1 = _make_daylight_plinth_frame(shift_u=0)
        f2 = _make_daylight_plinth_frame(shift_u=1)
        seq_base = 800
    elif case == "waist_gap_too_narrow":
        f1 = _make_daylight_plinth_frame(pawn_gap_px=64, shift_u=0)
        f2 = _make_daylight_plinth_frame(pawn_gap_px=64, shift_u=1)
    else:
        raise AssertionError(case)

    obs = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    seq_items = [
        (seq_base + i, 1000.1 + 0.05 * i, f1 if i % 2 == 0 else f2, pm, "ok")
        for i in range(6)
    ]
    _attach_frames(obs, seq_items)
    res = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=6.631,
        after_mono=1000.0,
        max_attempts=6,
        lift_reference=ref,
    )
    assert res.held is False, f"Negative control {case} falsely returned held=True: {res}"
    if case == "overexposed_whiteout":
        assert res.ok is False and res.diagnostics.get("overexposed") is True
    elif case in ("pose_mismatch", "stale_seq_before_contact"):
        assert res.ok is False and res.reason == "unconfirmed_lift_pose"
    elif case == "contradictory_prelift_gap":
        assert res.ok is False and res.diagnostics.get("incompatible_lift_geometry") is True


@pytest.mark.parametrize("inject_empty", [False, True])
def test_mock_arm_bus_guided_f1_to_d1_with_real_daylight_lift_verify(
    tmp_path: Path, inject_empty: bool
) -> None:
    """End-to-end MockArmBus F1 -> D1 transfer running the real verify_grasp_after_lift path."""
    board = ct.load_board_calibration()
    cal = wo.load_wrist_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(0.5, 0.5), board_cal=board, held_pct=6.631)
    holder: dict[str, Any] = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()

    f_before_1 = _make_daylight_plinth_frame(fixed_g=99, moving_g=118, p90_bg=131, shift_u=0)
    f_before_2 = _make_daylight_plinth_frame(fixed_g=99, moving_g=118, p90_bg=131, shift_u=1)
    f_lift_1 = _make_daylight_plinth_frame(fixed_g=123, moving_g=131, p90_bg=139, empty_corridor=inject_empty, shift_u=0)
    f_lift_2 = _make_daylight_plinth_frame(fixed_g=123, moving_g=131, p90_bg=139, empty_corridor=inject_empty, shift_u=1)

    class _DaylightLiftWrist(_SimWristObserver):
        def verify_grasp_after_lift(self, arm_obj: SO101Arm, **kwargs: Any) -> wo.WristGraspVerification:
            st = arm_obj.read_state()
            pm = {"ok": True, "positions": dict(st.positions), "skew_ms": 10.0}
            real_obs = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
            after_m = float(kwargs.get("after_mono") or 1000.0)
            if kwargs.get("lift_reference") is None:
                seq = [(813, after_m + 0.05, f_before_1, pm, "ok"), (815, after_m + 0.10, f_before_2, pm, "ok")]
            else:
                seq = [
                    (913 + i, after_m + 0.05 * (i + 1), f_lift_1 if i % 2 == 0 else f_lift_2, pm, "ok")
                    for i in range(6)
                ]
            _attach_frames(real_obs, seq)
            return real_obs.verify_grasp_after_lift(arm_obj, **kwargs)

    try:
        res = ct.run_observed_transfer(
            arm,
            "F1",
            "D1",
            observer=_SimOverheadObserver(world),
            wrist_observer=_DaylightLiftWrist(world, board),
            board_cal=board,
            use_wrist=True,
            return_to_park=True,
            speed_scale=100.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
        )
        if inject_empty:
            assert res["ok"] is False and res["aborted"] is True
            assert res["stage"] == "pickup_verify"
            assert res["wrist_grasp_verify"]["held"] is False
            # Preserves fail-closed powered hold when lift verification fails
            assert arm.read_state().awake is True
        else:
            assert res["ok"] is True, res
            assert res["wrist_grasp_verify"]["held"] is True
            assert res["wrist_grasp_verify"]["diagnostics"]["detector"] == "shadow"
            assert res["wrist_grasp_verify"]["diagnostics"]["pre_lift_reference"]["comparison_method"] == "shadow"
            assert res["placement_alignment"]["retreat_tip_z_mm"] > ct.PAWN_HEIGHT_M * 1000.0
            assert arm.read_state().awake is False
    finally:
        arm.disconnect()


def test_optional_archival_repeatability_f1_lift_replay() -> None:
    """Optional portable archive test when SIM2CLAW_REPEATABILITY_ARCHIVE_DIR is set."""
    root_env = os.getenv("SIM2CLAW_REPEATABILITY_ARCHIVE_DIR")
    if not root_env:
        pytest.skip("Set SIM2CLAW_REPEATABILITY_ARCHIVE_DIR to run optional archival F1 lift replay")
    ctrl = Path(root_env) / "attempts/01_F1_to_D1/controller"
    if not ctrl.is_dir():
        pytest.skip("Archive controller directory not found")
    cal = wo.load_wrist_calibration()
    pose = _pose(6.631)
    pm = {"ok": True, "positions": pose, "skew_ms": 15.0}
    ref = wo.LiftReference(
        pose=pose,
        contact_gap_px=99.0,
        contact_method="shadow",
        method_gaps={"shadow": 99.0},
        contact_frame_seq=815,
    )
    items = []
    for k, seq in enumerate((913, 914, 916, 917, 919, 921)):
        bgr = cv2.imread(str(ctrl / f"wrist_grasp_light_s{seq}.jpg"))
        assert bgr is not None
        items.append((seq, 1000.1 + 0.05 * k, bgr, pm, "ok"))
    obs = wo.WristObserver(calibration=cal, sleeper=lambda _: None)
    _attach_frames(obs, items)
    res = obs.verify_grasp_after_lift(
        None,
        held_gripper_pct=6.631,
        after_mono=1000.0,
        max_attempts=6,
        lift_reference=ref,
    )
    assert res.ok and res.held and res.grip_type == "plinth"
    assert res.diagnostics["detector"] == "shadow"
    assert res.diagnostics["pre_lift_reference"]["comparison_method"] == "shadow"

@pytest.mark.parametrize("fault", ["none", "empty", "occluded", "split_reference", "tint"])
@pytest.mark.parametrize("fixed,moving,background", [(115, 132, 156), (144, 148, 159)])
def test_indoor_reference_at_pickup_and_carry(fault: str, fixed: int, moving: int, background: int) -> None:
    obs = wo.WristObserver(calibration=wo.load_wrist_calibration(), sleeper=lambda _: None)
    pose = {"ok": True, "positions": _pose(6.563), "skew_ms": 12.0}
    frames = []
    for i in range(2):
        bgr = _make_daylight_plinth_frame(
            fixed_g=fixed, moving_g=moving, p90_bg=background, shift_u=i,
            empty_corridor=fault == "empty", occlude_rim=fault == "occluded",
        )
        patch = bgr[246:290, 254:340]
        # Mild oblique shading, at the raw 8-count standard deviation boundary.
        gradient = np.linspace(-14, 14, patch.shape[1]).round().astype(np.int16)
        patch[:] = patch.astype(np.int16) + gradient[None, :, None]
        if fault == "split_reference":
            patch[:22] = 45
            patch[22:] = 185
        if fault == "tint":
            patch[:] = (50, fixed, 200)
        frames.append((900+i, 1000.1+i*.08, bgr, pose, "ok"))
    _attach_frames(obs, frames)
    result = obs.verify_grasp_after_lift(None, held_gripper_pct=6.563, after_mono=1000., max_attempts=2)
    assert (result.ok and result.held) == (fault == "none"), result
    if fault == "none":
        assert result.attempts == 2 and result.diagnostics["detector"] == "shadow"
