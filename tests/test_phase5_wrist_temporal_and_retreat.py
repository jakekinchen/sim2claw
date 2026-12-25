"""Regression tests for temporal_shadow wrist recovery, trim_carry across gripper-only release,
and trimmed open-retreat with verified vertical clearance before lateral exit.

Offline MockArmBus & deterministic CV only. Never touches live hardware.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import cv2
import numpy as np
import pytest
from test_control_lane10_accuracy import _LaggingArmBus
from test_control_wrist import (
    _PawnSimBus,
    _SimOverheadObserver,
    _SimWristObserver,
    _SimWristWorld,
    _make_synthetic_wrist_held,
)
from test_wrist_verifier_same_method import _read_video_frame, _replay_before_and_after

from sim2claw.control import chess_transfer as ct, wrist_observer as wo
from sim2claw.control.arm import SO101Arm
from sim2claw.control.poses import JOINTS, load_calibration, user_to_raw


def _resolve_root(env_var: str, fallback_rel: str) -> Path:
    val = os.environ.get(env_var)
    if val:
        return Path(val).expanduser()
    return Path.home() / fallback_rel


ARCHIVE_ROOT = _resolve_root("GYROID_WRIST_ARCHIVE_ROOT", "Documents/Codex/2026-12-19")
CODEX_1917 = ARCHIVE_ROOT / "Gyroid-Physical-1917"
LAB_ROOT = _resolve_root("GYROID_NEON_LAB_ROOT", "Documents/Codex/2026-12-19/Gyroid-Neon-1954")
MATCHED_DIR = LAB_ROOT / "cell/matched"
SHUFFLE_C2 = _resolve_root(
    "GYROID_SHUFFLE_LIVE_ROOT",
    "Developer/Gyroid/outputs/shuffle-live/wrist-234925",
)


# ---------------------------------------------------------------------------
# 1. Portable synthetic temporal_shadow security invariants
# ---------------------------------------------------------------------------


def _make_textured_scene_with_held_pawn(*, bg_phase: float, jaw_dy: int = 0) -> np.ndarray:
    """Synthetic bright plinth wrist image with a textured outer background (board pattern)."""
    img = _make_synthetic_wrist_held(held=True, gap_px=128.0, bg_val=202)
    # Add realistic textured board checker pattern to OUTER_BG_ROI (x >= 780)
    yy, xx = np.mgrid[0:720, 780:1280]
    pat = (160.0 + 48.0 * np.sin((xx + bg_phase) / 38.0) * np.cos((yy + 0.7 * bg_phase) / 36.0)).astype(np.uint8)
    img[:, 780:, 0] = pat
    img[:, 780:, 1] = pat
    img[:, 780:, 2] = pat
    if jaw_dy != 0:
        shifted = img.copy()
        if jaw_dy < 0:
            d = -jaw_dy
            shifted[460 - d : 660 - d, 300:560] = img[460:660, 300:560]
        else:
            d = jaw_dy
            shifted[460 + d : min(720, 660 + d), 300:560] = img[460 : min(720 - d, 660), 300:560]
        img = shifted
    return img


def test_synthetic_temporal_anchor_rejects_duplicate_static_blank_and_jaw_shifts() -> None:
    cal = wo.load_wrist_calibration()
    contact_img = _make_textured_scene_with_held_pawn(bg_phase=0.0)
    anchor, diag = wo._build_contact_temporal_anchor(contact_img, cal, frame_seq=100, t_exposure_mono=10.0)
    assert anchor is not None
    assert diag["frame_seq"] == 100

    # Genuine lift motion: background shifts, corridor & moving jaw remain rigidly locked -> PASS
    lifted_img = _make_textured_scene_with_held_pawn(bg_phase=95.0)
    ok, d_ok = wo._verify_temporal_lift_continuity(anchor, lifted_img, cal, frame_seq=150, t_exposure_mono=12.0)
    assert ok is True, d_ok

    # 1. Exact duplicate pixels (even with fresh seq & exposure) -> REJECT
    ok_dup, d_dup = wo._verify_temporal_lift_continuity(anchor, contact_img.copy(), cal, frame_seq=151, t_exposure_mono=12.5)
    assert ok_dup is False and d_dup["reason"] == "duplicate_frame_pixels"

    # 2. Static scene (slight uniform exposure drift + sensor noise, no real background lift motion) -> REJECT
    rng = np.random.default_rng(7)
    static_noisy = np.clip(contact_img.astype(np.int16) + 5 + rng.integers(-2, 3, size=contact_img.shape), 0, 255).astype(np.uint8)
    ok_st, d_st = wo._verify_temporal_lift_continuity(anchor, static_noisy, cal, frame_seq=152, t_exposure_mono=13.0)
    assert ok_st is False and d_st["reason"] == "static_background_no_motion"

    # 3. Low-contrast blank outer background -> REJECT
    blank_bg = lifted_img.copy()
    blank_bg[:, 780:] = 190
    ok_bl, d_bl = wo._verify_temporal_lift_continuity(anchor, blank_bg, cal, frame_seq=153, t_exposure_mono=13.5)
    assert ok_bl is False and d_bl["reason"] == "low_background_contrast"

    # 4. Synthetic -12 px inward jaw collapse -> REJECT
    collapsed = _make_textured_scene_with_held_pawn(bg_phase=95.0, jaw_dy=-12)
    ok_col, d_col = wo._verify_temporal_lift_continuity(anchor, collapsed, cal, frame_seq=154, t_exposure_mono=14.0)
    assert ok_col is False and d_col["reason"] == "moving_jaw_geometry_shift"

    # 5. Synthetic +14 px outward jaw shift -> REJECT
    widened = _make_textured_scene_with_held_pawn(bg_phase=95.0, jaw_dy=14)
    ok_wid, d_wid = wo._verify_temporal_lift_continuity(anchor, widened, cal, frame_seq=155, t_exposure_mono=14.5)
    assert ok_wid is False and d_wid["reason"] == "moving_jaw_geometry_shift"

    # 6. Empty corridor (slipped pawn) -> REJECT
    empty_lifted = _make_synthetic_wrist_held(held=False, bg_val=202)
    empty_lifted[:, 780:] = lifted_img[:, 780:]
    ok_emp, d_emp = wo._verify_temporal_lift_continuity(anchor, empty_lifted, cal, frame_seq=156, t_exposure_mono=15.0)
    assert ok_emp is False and d_emp["reason"] == "corridor_darkness_lost"

    # 7. Non-monotonic, missing, bool, NaN, or stale metadata -> ALL REJECT
    ok_seq, d_seq = wo._verify_temporal_lift_continuity(anchor, lifted_img, cal, frame_seq=100, t_exposure_mono=12.0, pose_skew_ms=5.0)
    assert ok_seq is False and d_seq["reason"] == "seq_not_after_contact"
    ok_t, d_t = wo._verify_temporal_lift_continuity(anchor, lifted_img, cal, frame_seq=157, t_exposure_mono=9.5, pose_skew_ms=5.0)
    assert ok_t is False and d_t["reason"] == "exposure_not_after_contact"

    for bad_seq in (None, True, -1, "158"):
        ok_b, d_b = wo._verify_temporal_lift_continuity(anchor, lifted_img, cal, frame_seq=bad_seq, t_exposure_mono=12.0, pose_skew_ms=5.0)  # type: ignore[arg-type]
        assert ok_b is False and d_b["reason"] == "seq_not_after_contact"
    for bad_t in (None, True, 0.0, -5.0, float("nan"), float("inf")):
        ok_bt, d_bt = wo._verify_temporal_lift_continuity(anchor, lifted_img, cal, frame_seq=158, t_exposure_mono=bad_t, pose_skew_ms=5.0)  # type: ignore[arg-type]
        assert ok_bt is False and d_bt["reason"] == "exposure_not_after_contact"
    for bad_skew in (None, True, float("nan"), float("inf"), 400.0, -400.0):
        ok_sk, d_sk = wo._verify_temporal_lift_continuity(anchor, lifted_img, cal, frame_seq=158, t_exposure_mono=12.0, pose_skew_ms=bad_skew)
        assert ok_sk is False and d_sk["reason"] == "invalid_or_stale_pose_skew"

    # Missing/invalid contact metadata cannot create a temporal anchor
    for bad_cseq, bad_ct in ((None, 10.0), (True, 10.0), (100, None), (100, 0.0), (100, float("nan"))):
        bad_a, bad_d = wo._build_contact_temporal_anchor(contact_img, cal, frame_seq=bad_cseq, t_exposure_mono=bad_ct)  # type: ignore[arg-type]
        assert bad_a is None and bad_d["temporal_anchor_rejected"] == "missing_or_invalid_contact_metadata"


# ---------------------------------------------------------------------------
# 2. Real archive adversarial perturbations on temporal_shadow
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CODEX_1917 / "02/controller/trial_receipt.json").is_file(),
    reason="Optional local 1917 archive not present",
)
@pytest.mark.parametrize("attack", [
    "collapse_both",
    "shift_both",
    "duplicate_contact",
    "duplicate_post_lift",
    "rim_occluded",
    "stale",
    "slip_636",
    "missing_skew",
])
def test_archive_1917_02_temporal_shadow_rejects_all_attacks(monkeypatch: pytest.MonkeyPatch, attack: str) -> None:
    """Under distinct real pre-lift frames (vid 5093 + still 5094 -> temporal_shadow),
    ALL attacks including TWO-FRAME -12/+14 px jaw shifts, duplicate contact, duplicate
    post-lift pixels reissued under distinct seq/timestamps, missing skew, rim occlusion,
    stale exposure, and gripper slip fail closed!"""
    ctrl = CODEX_1917 / "02/controller"
    rec = json.loads((ctrl / "trial_receipt.json").read_text())
    pose = dict(rec["state"]["positions"])
    meta = {
        int(m["seq"]): m
        for m in map(json.loads, (ctrl / "wrist_F1_D1_frames.jsonl").read_text().splitlines())
        if m
    }
    mp4 = ctrl / "wrist_F1_D1.mp4"
    im_5093 = _read_video_frame(mp4, meta, 5093)
    im_5094 = cv2.imread(str(ctrl / "wrist_grasp_verify_s5094.jpg"))
    pre_imgs = [
        (5093, float(meta[5093]["t_exposure_mono"]), im_5093),
        (5094, float(meta[5094]["t_exposure_mono"]), im_5094),
    ]
    ord_imgs = [(5191, float(meta[5191]["t_exposure_mono"]), _read_video_frame(mp4, meta, 5191))] + [
        (s, float(meta[s]["t_exposure_mono"]), cv2.imread(str(ctrl / f"wrist_grasp_light_s{s}.jpg")))
        for s in (5193, 5195, 5197, 5199, 5200)
    ]
    im_5201 = _read_video_frame(mp4, meta, 5201)
    im_5202 = _read_video_frame(mp4, meta, 5202)
    im_5203 = _read_video_frame(mp4, meta, 5203)
    gate = float(meta[5200]["t_recv_mono"])

    def _collapse(img: np.ndarray) -> np.ndarray:
        out = img.copy()
        out[460 - 12 : 660 - 12, 300:560] = img[460:660, 300:560]
        return out

    def _shift(img: np.ndarray) -> np.ndarray:
        out = img.copy()
        out[460 : 460 + 14, 300:560] = img[430 : 430 + 14, 300:560]
        out[460 + 14 : 660 + 14, 300:560] = img[460:660, 300:560]
        return out

    if attack == "missing_skew":
        obs = wo.WristObserver(sleeper=lambda _: None)
        clock = [pre_imgs[0][1] - 0.001]
        monkeypatch.setattr(wo.time, "monotonic", lambda: clock[0])
        pre_it = iter(pre_imgs)
        monkeypatch.setattr(
            obs,
            "capture_matched_frame",
            lambda *a, **kw: (
                lambda s, t, im: (SimpleNamespace(seq=s, t_exposure_mono=t), im, {"positions": pose.copy(), "skew_ms": 5.0}, "ok")
            )(*next(pre_it)),
        )
        contact = obs.verify_grasp_after_lift(None, held_gripper_pct=pose["gripper"], after_mono=pre_imgs[0][1] - 0.001, max_attempts=2)
        ref = wo.LiftReference.from_contact(pose, contact)
        clock[0] = gate
        post_it = iter(ord_imgs + [(5202, float(meta[5202]["t_exposure_mono"]), im_5202), (5203, float(meta[5203]["t_exposure_mono"]), im_5203)])
        monkeypatch.setattr(
            obs,
            "capture_matched_frame",
            lambda *a, **kw: (
                lambda s, t, im: (SimpleNamespace(seq=s, t_exposure_mono=t), im, {"positions": pose.copy()}, "ok")
            )(*next(post_it)),
        )
        after = obs.verify_grasp_after_lift(None, held_gripper_pct=pose["gripper"], after_mono=ord_imgs[0][1] - 0.001, max_attempts=6, lift_reference=ref)
        assert not after.ok and not after.held
        assert after.diagnostics["remeter_failure"] == "invalid_or_stale_pose_skew"
        return

    if attack == "collapse_both":
        rem = [(5202, float(meta[5202]["t_exposure_mono"]), _collapse(im_5202)),
               (5203, float(meta[5203]["t_exposure_mono"]), _collapse(im_5203))]
    elif attack == "shift_both":
        rem = [(5202, float(meta[5202]["t_exposure_mono"]), _shift(im_5202)),
               (5203, float(meta[5203]["t_exposure_mono"]), _shift(im_5203))]
    elif attack == "duplicate_contact":
        rem = [(5202, float(meta[5202]["t_exposure_mono"]), im_5094.copy()),
               (5203, float(meta[5203]["t_exposure_mono"]), im_5094.copy())]
    elif attack == "duplicate_post_lift":
        # Exact duplicate post-lift pixels reissued under distinct seq (5202 & 5203) and fresh timestamps!
        rem = [(5202, float(meta[5202]["t_exposure_mono"]), im_5202),
               (5203, float(meta[5203]["t_exposure_mono"]), im_5202.copy())]
    elif attack == "rim_occluded":
        occ = im_5203.copy()
        occ[320:520, 500:690] = 40
        rem = [(5202, float(meta[5202]["t_exposure_mono"]), im_5202),
               (5203, float(meta[5203]["t_exposure_mono"]), occ)]
    elif attack == "stale":
        rem = [(5201, float(meta[5201]["t_exposure_mono"]), im_5201),
               (5202, float(meta[5202]["t_exposure_mono"]), im_5202)]
    else:
        pose["gripper"] = 6.36
        rem = [(5202, float(meta[5202]["t_exposure_mono"]), im_5202),
               (5203, float(meta[5203]["t_exposure_mono"]), im_5203)]

    _, after = _replay_before_and_after(monkeypatch, pre_imgs, ord_imgs + rem, pose, gate)
    assert not after.ok and not after.held, f"Attack {attack} must fail closed: {after}"
    if attack == "duplicate_post_lift":
        assert after.diagnostics["remeter_failure"] == "duplicate_remeter_frame"


@pytest.mark.skipif(
    not (CODEX_1917 / "02/controller/wrist_grasp_verify_s5094.jpg").is_file()
    or not (MATCHED_DIR / "frames").is_dir()
    or not SHUFFLE_C2.is_dir(),
    reason="Optional local matched/C2 negative archives not present",
)
def test_archive_adversarial_temporal_anchor_rejects_phase3_2117_and_c2_slip() -> None:
    """Even given a real 1917/02 verified contact anchor at 6.631%, every real Phase 3 2117-tick
    empty frame and every C2 post-separation slip frame fails BOTH temporal continuity AND shadow remeter."""
    cal = wo.load_wrist_calibration()
    im_5094 = cv2.imread(str(CODEX_1917 / "02/controller/wrist_grasp_verify_s5094.jpg"))
    anchor, _ = wo._build_contact_temporal_anchor(im_5094, cal, frame_seq=5094, t_exposure_mono=100.0)
    assert anchor is not None

    p3_frames = sorted((MATCHED_DIR / "frames").glob("*close*_w*_s*.jpg"))
    assert len(p3_frames) >= 24
    c2_frames = [SHUFFLE_C2 / f"{s:05d}.jpg" for s in (5334, 5342, 5351, 5359, 5361, 5370, 5380, 5389)]
    for idx, path in enumerate(p3_frames + c2_frames, start=1):
        img = cv2.imread(str(path))
        assert img is not None
        t_ok, _ = wo._verify_temporal_lift_continuity(anchor, img, cal, frame_seq=6000 + idx, t_exposure_mono=200.0 + idx)
        assert t_ok is False, f"Negative {path.name} falsely passed temporal continuity!"
        rs, _, rl, rc = wo._closed_wrist_sample(img, cal, 6.631, remeter=True)
        if rl is None and rc is not None:
            rv = wo.analyze_grasp_verify_frame(rs, cal=cal, _contacts=rc)
            assert not rv.held, f"Negative {path.name} falsely held in shadow remeter!"


# ---------------------------------------------------------------------------
# 3. arm.py trim_carry preservation across gripper-only release_relax/release_open
# ---------------------------------------------------------------------------


def test_arm_preserves_trim_carry_across_gripper_only_release_and_no_retreat_dip(tmp_path: Path) -> None:
    """Gripper-only release_relax / release_open must preserve _last_trim_arm_targets,
    _last_trim_bias_raw, and _last_trim_cmd_raw so retreat_clear starts with zero sag dip."""
    jcal = load_calibration()
    board_cal = ct.load_board_calibration()
    lag = {"shoulder_lift": 36, "elbow_flex": 31, "wrist_flex": -9}
    bus = _LaggingArmBus(lag)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.wake(torque_ramp_s=0.0)

    p_app = ct.solve_square_ik("D1", z_offset_m=0.048, gripper_pct=6.5, board_cal=board_cal)
    p_low = ct.solve_square_ik("D1", z_offset_m=0.018, seed_deg=p_app, gripper_pct=6.5, board_cal=board_cal)
    p_ret_clr = ct.solve_square_ik("D1", z_offset_m=0.048, seed_deg=p_low, gripper_pct=24.0, board_cal=board_cal)
    p_ret = ct.solve_square_ik("D1", z_offset_m=0.090, seed_deg=p_ret_clr, gripper_pct=24.0, board_cal=board_cal)

    # 1. Trimmed lower_to_place establishes trim_carry
    res_low = arm.move_trajectory(
        [("align_above_place", p_app, 0.04), ("lower_to_place", p_low, 0.04)],
        record=False,
        hold_end=True,
        trim_phases={"align_above_place", "lower_to_place"},
        trim_settle_s=0.0,
    )
    assert res_low["ok"] is True
    assert arm._last_trim_arm_targets is not None
    assert arm._last_trim_bias_raw is not None
    saved_bias = dict(arm._last_trim_bias_raw)
    saved_cmd = dict(arm._last_trim_cmd_raw)
    low_z_mm = float(ct.pinch_board_mm(arm.read_state().positions, board_cal)[2])
    assert abs(low_z_mm - 18.0) <= 1.2

    # 2. Separate gripper-only trajectory (exact release_relax + release_open pattern in chess_transfer!)
    bus.goal_writes.clear()
    res_open = arm.move_trajectory(
        [("release_relax", {"gripper": 11.0}, 0.04), ("release_open", {"gripper": 24.0}, 0.04)],
        record=False,
        hold_end=True,
    )
    assert res_open["ok"] is True
    assert all(set(w.keys()) == {"gripper"} for w in bus.goal_writes)
    # CRITICAL: trim_carry MUST still be intact after gripper-only release!
    assert arm._last_trim_arm_targets is not None
    assert arm._last_trim_bias_raw == saved_bias
    assert arm._last_trim_cmd_raw == saved_cmd

    # 3. Trimmed retreat_clear + retreat starts from saved_cmd (ZERO initial downward dip!)
    #    and achieves calibrated 90 mm height despite +36/+31 tick gravity lag!
    bus.goal_writes.clear()
    res_ret = arm.move_trajectory(
        [("retreat_clear", p_ret_clr, 0.06), ("retreat", p_ret, 0.06)],
        record=False,
        hold_end=True,
        trim_phases={"retreat_clear", "retreat"},
        trim_settle_s=0.0,
    )
    assert res_ret["ok"] is True
    # First arm write in retreat_clear must not sag backward toward raw untrimmed position
    first_sl = bus.goal_writes[0]["shoulder_lift"]
    assert first_sl <= saved_cmd["shoulder_lift"] + 2
    final_z_mm = float(ct.pinch_board_mm(arm.read_state().positions, board_cal)[2])
    assert abs(final_z_mm - 90.0) <= 2.0, f"Trimmed retreat failed to reach 90 mm: got {final_z_mm:.2f}"
    arm.disconnect()


# ---------------------------------------------------------------------------
# 4. Guided transfer: trimmed retreat, vertical clearance gate, and temporal_shadow recovery
# ---------------------------------------------------------------------------


class _LaggingPawnSimBus(_PawnSimBus):
    """_PawnSimBus with upward gravity lag on shoulder_lift/elbow_flex (and optional stuck retreat fault)."""

    def __init__(self, world: Any, holder: dict[str, Any], *, lag: Mapping[str, int], stuck_below_mm: bool = False) -> None:
        super().__init__(world, holder)
        self._lag = dict(lag)
        self._stuck = stuck_below_mm
        self.in_retreat = False

    def write_goal_raw(self, goals: Mapping[str, int]) -> None:
        if self._stuck and self.in_retreat:
            # Simulate severe stall/sag holding arm joints low during retreat
            only_grip = {k: v for k, v in goals.items() if k == "gripper"}
            if only_grip:
                super().write_goal_raw(only_grip)
            return
        patched = dict(goals)
        for j, off in self._lag.items():
            if j in patched:
                patched[j] = max(0, min(4095, int(patched[j]) + int(off)))
        super().write_goal_raw(patched)


@pytest.mark.parametrize("retreat_fault", ["none", "low_clearance", "nan_telemetry", "missing_joint"])
def test_guided_transfer_temporal_recovery_trimmed_retreat_and_clearance_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retreat_fault: str
) -> None:
    """End-to-end guided transfer verifying:
      - temporal_shadow post-lift recovery with explicit ContactTemporalAnchor,
      - trim_carry preserved across release_open into trimmed retreat_clear & retreat under gravity lag,
      - hard post-retreat vertical clearance gate (> PAWN_HEIGHT_M) refusing lateral unfold_return
        when clearance fails OR when joint telemetry is missing/non-finite (NaN)!
    """
    board = ct.load_board_calibration()
    world = _SimWristWorld(
        src_sq="F1", dst_sq="D1", start_offset_mm=(2.0, 2.0),
        board_cal=board, held_pct=6.63,
    )
    holder: dict[str, Any] = {}
    bus = _LaggingPawnSimBus(
        world,
        holder,
        lag={"shoulder_lift": 30, "elbow_flex": 25},
        stuck_below_mm=(retreat_fault == "low_clearance"),
    )
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    holder["arm"] = arm

    phases: list[str] = []
    trim_seen: list[set[str]] = []
    after_retreat_corrupt = {"armed": False}
    orig_mt = arm.move_trajectory
    orig_read_state = arm.read_state

    def _rec_mt(segments: Any, **kwargs: Any) -> Any:
        seg_names = [s[0] for s in segments]
        phases.extend(seg_names)
        trim_seen.append(set(kwargs.get("trim_phases") or ()))
        if "retreat_clear" in seg_names:
            bus.in_retreat = True
        try:
            res = orig_mt(segments, **kwargs)
            if "retreat_clear" in seg_names and retreat_fault in ("nan_telemetry", "missing_joint"):
                after_retreat_corrupt["armed"] = True
            return res
        finally:
            if "retreat_clear" in seg_names:
                bus.in_retreat = False

    def _rec_read_state() -> Any:
        st = orig_read_state()
        if after_retreat_corrupt["armed"]:
            after_retreat_corrupt["armed"] = False
            bad_pos = dict(st.positions)
            if retreat_fault == "nan_telemetry":
                bad_pos["shoulder_lift"] = float("nan")
            elif retreat_fault == "missing_joint":
                bad_pos.pop("elbow_flex", None)
            return replace(st, positions=bad_pos)
        return st

    monkeypatch.setattr(arm, "move_trajectory", _rec_mt)
    monkeypatch.setattr(arm, "read_state", _rec_read_state)

    cal = wo.load_wrist_calibration()
    syn_contact_img = _make_textured_scene_with_held_pawn(bg_phase=0.0)
    anchor, anchor_diag = wo._build_contact_temporal_anchor(
        syn_contact_img, cal, frame_seq=41, t_exposure_mono=10.0
    )
    assert anchor is not None

    class _TemporalRecoveryWrist(_SimWristObserver):
        def verify_grasp_after_lift(self, arm_arg: Any, **kw: Any) -> wo.WristGraspVerification:
            res = super().verify_grasp_after_lift(arm_arg, **kw)
            if "lift" not in phases:
                out = replace(
                    res,
                    frame_seq=41,
                    diagnostics={"detector": "pink", "method_gaps": {}, "temporal_anchor": anchor_diag},
                )
                setattr(out, "_temporal_anchor", anchor)
                return out
            ref = kw["lift_reference"]
            assert ref.temporal_anchor is anchor
            assert ref.trustworthy_gaps() == {}
            # Verify temporal continuity against synthetic lifted frame
            lifted_img = _make_textured_scene_with_held_pawn(bg_phase=95.0)
            t_ok, t_diag = wo._verify_temporal_lift_continuity(
                ref.temporal_anchor, lifted_img, cal, frame_seq=141, t_exposure_mono=13.0, pose_skew_ms=5.0
            )
            assert t_ok is True
            return replace(
                res,
                diagnostics={
                    "remeter": "confirmed",
                    "comparison_method": "temporal_shadow",
                    "temporal_detail": t_diag,
                },
            )

    wrist = _TemporalRecoveryWrist(world, board)
    name = "pawn-first-rank-1218-v2"
    p_path = tmp_path / "profile.json"
    p_path.write_text(
        json.dumps(
            dict(
                name=name,
                board_id=board.calibration_id,
                wrist_id=wrist.calibration.calibration_id,
                held_gripper_pct=6.5,
                pickup_approach_mm={"F1->D1": [-3.25, -0.9]},
                settled_minus_pinch_mm={"F1->D1": [1.0, 2.0]},
            )
        )
    )
    monkeypatch.setattr(ct, "RELEASE_PROFILE_PATH", p_path)
    arm.connect()
    try:
        receipt = ct.run_observed_transfer(
            arm,
            "F1",
            "D1",
            observer=_SimOverheadObserver(world),
            wrist_observer=wrist,
            board_cal=board,
            use_wrist=True,
            speed_scale=100.0,
            release_profile=name,
        )
        # Confirm JSON-serializable receipt (ContactTemporalAnchor never leaked into asdict!)
        json.dumps(receipt)
        assert receipt["pickup_alignment"]["wrist_recovery"] == "confirmed_stationary"
        assert any("retreat_clear" in ts and "retreat" in ts for ts in trim_seen)
        if retreat_fault == "none":
            assert receipt["ok"] is True, receipt
            assert receipt["placement_alignment"]["retreat_tip_z_mm"] > ct.PAWN_HEIGHT_M * 1000.0
            assert phases.index("release_open") < phases.index("retreat_clear") < phases.index("retreat") < phases.index("unfold_return")
        elif retreat_fault == "low_clearance":
            assert receipt["ok"] is False
            assert receipt["stage"] == "retreat_clearance"
            assert receipt["error"] == "insufficient_retreat_clearance"
            assert receipt["placement_alignment"]["retreat_tip_z_mm"] <= ct.PAWN_HEIGHT_M * 1000.0
            assert "unfold_return" not in phases
        else:
            assert receipt["ok"] is False
            assert receipt["stage"] == "retreat_clearance"
            assert receipt["error"] == "unconfirmed_retreat_pose"
            assert "unfold_return" not in phases
    finally:
        arm.disconnect()
