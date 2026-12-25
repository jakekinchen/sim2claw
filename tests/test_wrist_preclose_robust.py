"""Regression and real-replay robustness tests for pre-close wrist head alignment."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import board_observer as bo, chess_transfer
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.cameras import CameraFrame
from sim2claw.control.wrist_observer import (
    WristCalibration,
    WristObserver,
    analyze_grasp_verify_frame,
    analyze_held_pawn_frame,
    analyze_preclose_frame,
    load_wrist_calibration,
)

GYROID_OUTPUTS = Path(__file__).resolve().parents[2] / "Gyroid/outputs/ros2-continuous-20261218"
STAGED_DIR = GYROID_OUTPUTS / "pick-place-1820" / "staged"
FIRST_HOVER_DIR = GYROID_OUTPUTS / "held-pose-blind-1722" / "first-hover"
TRANSFER4_DIR = GYROID_OUTPUTS / "transfer4"


def _make_synthetic_preclose_with_walnut(
    *,
    u_head: float = 556.0,
    v_head: float = 404.0,
    include_pawn: bool = True,
    include_jaw: bool = True,
    include_walnut_bleed: bool = True,
    occlude_head: bool = False,
) -> np.ndarray:
    """Synthetic Rank-1 wrist frame replicating warm walnut border & C1 tile beside the pink jaw."""
    img = np.full((720, 1280, 3), (182, 184, 190), dtype=np.uint8)
    if include_walnut_bleed:
        # Warm reddish-brown walnut board border + dark C1 square matching real Rank-1 AWB
        img[180:360, 300:620] = (92, 90, 119)
        img[350:420, 415:545] = (112, 106, 133)
    if include_jaw:
        # White plastic jaw arm + vivid pink rubber band ending at (506, 362)
        img[0:350, 0:460] = (205, 206, 210)
        img[245:362, 395:506] = (140, 124, 178)
    # Real optics never produce razor-sharp one-row edges, which the tear detector rejects.
    img = cv2.GaussianBlur(img, (5, 5), 1.0)
    if include_pawn:
        s = 1.08
        cv2.circle(img, (int(round(u_head)), int(round(v_head))), int(round(33 * s)), (26, 30, 44), -1)
        cv2.rectangle(
            img,
            (int(round(u_head + 20 * s)), int(round(v_head - 27 * s))),
            (int(round(u_head + 82 * s)), int(round(v_head + 27 * s))),
            (26, 30, 44),
            -1,
        )
        cv2.ellipse(
            img,
            (int(round(u_head + 106 * s)), int(round(v_head))),
            (int(round(42 * s)), int(round(50 * s))),
            0,
            0,
            360,
            (26, 30, 44),
            -1,
        )
    if occlude_head:
        cv2.rectangle(
            img,
            (int(round(u_head - 45)), int(round(v_head - 55))),
            (int(round(u_head + 165)), int(round(v_head + 55))),
            (200, 200, 205),
            -1,
        )
    return img


def _encode_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr)
    assert ok
    return bytes(buf.tobytes())


def _pose_fk_and_yaw(pos: dict[str, float], bcal: Any) -> tuple[tuple[float, float, float], float]:
    from sim2claw.control.wrist_observer import _signed_jaw_yaw_board_deg

    fk = chess_transfer.pinch_board_mm(pos, bcal)
    yaw = _signed_jaw_yaw_board_deg(pos, bcal)
    return (float(fk[0]), float(fk[1]), float(fk[2])), float(yaw)


def test_synthetic_walnut_bleed_immunity_no_cliff_jump() -> None:
    """Warm walnut wood near the fixed pink jaw must not overwrite the pawn head or cause a jump."""
    cal = load_wrist_calibration()
    fk_z = 47.53
    dz = fk_z - cal.pre_fk_z_ref_mm
    u_exp = cal.pre_u_head_0 + cal.pre_ku_dz_px_per_mm * dz
    v_exp = cal.pre_v_head_0 + cal.pre_kv_dz_px_per_mm * dz

    # Two positions separated by -1.15 mm (-6.66 px), mirroring staged/fine vs staged/center
    u_a = u_exp + 0.85 * cal.pre_ku_df_px_per_mm
    u_b = u_exp - 0.30 * cal.pre_ku_df_px_per_mm
    img_a = _make_synthetic_preclose_with_walnut(u_head=u_a, v_head=v_exp)
    img_b = _make_synthetic_preclose_with_walnut(u_head=u_b, v_head=v_exp)

    res_a = analyze_preclose_frame(img_a, fk_z_mm=fk_z, cal=cal)
    res_b = analyze_preclose_frame(img_b, fk_z_mm=fk_z, cal=cal)
    assert res_a.ok and res_a.pawn_detected and not res_a.occluded
    assert res_b.ok and res_b.pawn_detected and not res_b.occluded
    assert res_a.diagnostics["fixed_jaw_tip"][0] <= 515
    assert res_b.diagnostics["fixed_jaw_tip"][0] <= 515
    assert abs(res_a.df_err_mm - 0.85) < 0.35
    assert abs(res_b.df_err_mm - (-0.30)) < 0.35
    assert abs((res_b.u_head - res_a.u_head) - (u_b - u_a)) < 1.5
    assert res_a.diagnostics.get("edge_head", {}).get("ok") is True
    assert res_b.diagnostics.get("edge_head", {}).get("ok") is True


def test_preclose_preserves_yaw_calibration_and_refusals(tmp_path: Path) -> None:
    """Verify yaw rotation, calibration linearity, refusal modes, and 2-frame spread gate."""
    cal = load_wrist_calibration()
    fk_z = 42.0
    dz = fk_z - cal.pre_fk_z_ref_mm
    u_true = cal.pre_u_head_0 + cal.pre_ku_df_px_per_mm * 2.0 + cal.pre_ku_dz_px_per_mm * dz
    v_true = cal.pre_v_head_0 + cal.pre_kv_dr_px_per_mm * (-1.5) + cal.pre_kv_dz_px_per_mm * dz
    img = _make_synthetic_preclose_with_walnut(u_head=u_true, v_head=v_true)

    # 1. Yaw rotation preserves image head coordinates and rotates (df, dr) cleanly.
    r0 = analyze_preclose_frame(img, fk_z_mm=fk_z, cal=cal, jaw_yaw_deg=0.0)
    r20 = analyze_preclose_frame(img, fk_z_mm=fk_z, cal=cal, jaw_yaw_deg=20.0)
    r90 = analyze_preclose_frame(img, fk_z_mm=fk_z, cal=cal, jaw_yaw_deg=90.0)
    assert r0.ok and r20.ok and r90.ok
    assert r0.u_head == r20.u_head == r90.u_head
    assert r0.v_head == r20.v_head == r90.v_head
    rad = math.radians(20.0)
    exp_df20 = r0.df_err_mm * math.cos(rad) - r0.dr_err_mm * math.sin(rad)
    exp_dr20 = r0.df_err_mm * math.sin(rad) + r0.dr_err_mm * math.cos(rad)
    assert abs(r20.df_err_mm - exp_df20) < 0.01
    assert abs(r20.dr_err_mm - exp_dr20) < 0.01
    assert abs(r90.df_err_mm - (-r0.dr_err_mm)) < 0.01
    assert abs(r90.dr_err_mm - r0.df_err_mm) < 0.01

    # 2. Custom calibration offset is respected identically without hidden overrides.
    cal_shift = WristCalibration(**{**cal.to_dict(), "pre_u_head_0": cal.pre_u_head_0 + cal.pre_ku_df_px_per_mm})
    r_shift = analyze_preclose_frame(img, fk_z_mm=fk_z, cal=cal_shift, jaw_yaw_deg=0.0)
    assert r_shift.ok
    assert abs((r_shift.df_err_mm - r0.df_err_mm) - (-1.0)) < 0.05

    # 3. Refusal cases: missing jaw, empty square with walnut border, occluded head, torn frame, OOB Z.
    no_jaw = analyze_preclose_frame(
        _make_synthetic_preclose_with_walnut(u_head=u_true, v_head=v_true, include_jaw=False),
        fk_z_mm=fk_z,
        cal=cal,
    )
    assert not no_jaw.ok and not no_jaw.pawn_detected and no_jaw.occluded
    assert no_jaw.reason == "fixed_jaw_not_detected"

    empty = analyze_preclose_frame(
        _make_synthetic_preclose_with_walnut(include_pawn=False, include_walnut_bleed=True),
        fk_z_mm=fk_z,
        cal=cal,
    )
    assert not empty.ok and not empty.pawn_detected and empty.occluded
    assert empty.reason.startswith("low_preclose_match_score:")

    occl = analyze_preclose_frame(
        _make_synthetic_preclose_with_walnut(u_head=u_true, v_head=v_true, occlude_head=True),
        fk_z_mm=fk_z,
        cal=cal,
    )
    assert not occl.ok and not occl.pawn_detected and occl.occluded

    torn = img.copy()
    torn[360:, :] = 20
    torn[:360, :] = 230
    r_torn = analyze_preclose_frame(torn, fk_z_mm=fk_z, cal=cal)
    assert not r_torn.ok and r_torn.reason == "torn_or_invalid_frame"

    oob = analyze_preclose_frame(img, fk_z_mm=180.0, cal=cal)
    assert not oob.ok and oob.reason == "search_roi_out_of_bounds"

    # 4. 2-frame spread gate still refuses disagreeing frames.
    bcal = chess_transfer.load_board_calibration()
    pose = chess_transfer.solve_square_ik("D1", z_offset_m=0.048, gripper_pct=24.0, board_cal=bcal)
    arm = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path / "tel")
    arm.connect()
    arm.move_to(pose, duration_s=0.04, hold=True)
    arm.read_state()

    fk_now = chess_transfer.pinch_board_mm(arm.read_state().positions, bcal)
    dz_now = float(fk_now[2]) - cal.pre_fk_z_ref_mm
    u_c = cal.pre_u_head_0 + cal.pre_ku_dz_px_per_mm * dz_now
    v_c = cal.pre_v_head_0 + cal.pre_kv_dz_px_per_mm * dz_now
    jpg1 = _encode_jpeg(_make_synthetic_preclose_with_walnut(u_head=u_c - 15.0, v_head=v_c))
    jpg2 = _encode_jpeg(_make_synthetic_preclose_with_walnut(u_head=u_c + 15.0, v_head=v_c))
    seq = [0]

    def _disagree_provider(_after_mono: float | None) -> CameraFrame:
        seq[0] += 1
        now = time.monotonic()
        return CameraFrame(
            camera_id="innomaker_312",
            seq=seq[0],
            t_recv_mono=now,
            t_exposure_mono=now,
            t_wall=time.time(),
            jpeg=jpg1 if seq[0] % 2 == 1 else jpg2,
            width=1280,
            height=720,
        )

    obs = WristObserver(calibration=cal, frame_provider=_disagree_provider, sleeper=lambda _: None)
    dis = obs.check_preclose_alignment(arm, board_cal=bcal, max_attempts=3)
    assert not dis.ok
    assert dis.reason == "preclose_frame_spread_exceeded"
    arm.disconnect()


@pytest.mark.skipif(not STAGED_DIR.is_dir(), reason="pick-place-1820 staged evidence not present")
def test_replay_staged_hovers_accuracy_monotonicity_and_no_fine_center_jump() -> None:
    """Validate all 8 staged hovers (34 frames) and fine-vs-center tracking against stable edge fit."""
    cal = load_wrist_calibration()
    bcal = chess_transfer.load_board_calibration()
    d1_ctr = bo.square_center_mm("D1", (bcal.pitch_file_mm, bcal.pitch_rank_mm))

    stage_names = ("hover", "check", "trim", "align", "pan", "fine", "center", "settle")
    per_stage: dict[str, dict[str, Any]] = {}

    for name in stage_names:
        imgs = sorted((STAGED_DIR / name).glob("innomaker_312-*.jpg"))
        assert len(imgs) >= 4
        us, vs, dfs, drs, edge_us, edge_vs = [], [], [], [], [], []
        fk_rel = (0.0, 0.0)
        for p in imgs:
            meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            fk, yaw = _pose_fk_and_yaw(meta["before"]["positions"], bcal)
            fk_rel = (fk[0] - d1_ctr[0], fk[1] - d1_ctr[1])
            res = analyze_preclose_frame(cv2.imread(str(p)), fk_z_mm=fk[2], cal=cal, jaw_yaw_deg=yaw)
            assert res.ok and res.pawn_detected and not res.occluded, f"{name}/{p.name}: {res}"
            assert res.score >= 0.65, f"{name}/{p.name} low score: {res.score}"
            assert res.diagnostics["fixed_jaw_tip"][0] < 530, f"Walnut bleed returned on {name}/{p.name}"
            edge = res.diagnostics.get("edge_head")
            assert edge is not None and edge["ok"], f"Edge fit failed on {name}/{p.name}: {edge}"
            assert edge["mad"] < 0.8
            us.append(float(res.u_head))
            vs.append(float(res.v_head))
            dfs.append(float(res.df_err_mm))
            drs.append(float(res.dr_err_mm))
            edge_us.append(float(edge["u"]))
            edge_vs.append(float(edge["v"]))

        # Within-stage stationary spread stays tight (<< pre_max_frame_spread_mm = 1.4 mm).
        assert (max(dfs) - min(dfs)) < 0.35, f"{name} file spread too high: {dfs}"
        assert (max(drs) - min(drs)) < 0.35, f"{name} rank spread too high: {drs}"
        per_stage[name] = {
            "fk_rel": fk_rel,
            "u": float(np.mean(us)),
            "v": float(np.mean(vs)),
            "df": float(np.mean(dfs)),
            "dr": float(np.mean(drs)),
            "edge_u": float(np.mean(edge_us)),
            "edge_v": float(np.mean(edge_vs)),
        }

    # 1. Physical pickup settle pose sits within 0.35 mm of calibrated zero (passes _verified_center).
    settle = per_stage["settle"]
    assert math.hypot(settle["df"], settle["dr"]) < 0.35

    # 2. fine -> center (~-1.15 mm / ~-7 px real shift) must NOT jump 25 px; agrees with edge fit!
    du_tpl = per_stage["center"]["u"] - per_stage["fine"]["u"]
    du_edge = per_stage["center"]["edge_u"] - per_stage["fine"]["edge_u"]
    ddf_meas = per_stage["center"]["df"] - per_stage["fine"]["df"]
    ddf_fk = per_stage["center"]["fk_rel"][0] - per_stage["fine"]["fk_rel"][0]
    assert -9.5 < du_tpl < -4.5, f"fine->center template shift jumped: {du_tpl:.2f} px"
    assert abs(du_tpl - du_edge) < 1.5, f"Template shift {du_tpl:.2f} disagreed with edge fit {du_edge:.2f}"
    assert abs(ddf_meas - ddf_fk) < 0.40, f"Measured df shift {ddf_meas:.3f} vs FK {ddf_fk:.3f}"

    # 3. Cross-pose RMSE across all 8 staged hovers vs physical pickup settle is sub-0.5 mm.
    settle_fk = settle["fk_rel"]
    err_f = [per_stage[n]["df"] - (per_stage[n]["fk_rel"][0] - settle_fk[0]) for n in stage_names]
    err_r = [per_stage[n]["dr"] - (per_stage[n]["fk_rel"][1] - settle_fk[1]) for n in stage_names]
    rmse_f = math.sqrt(sum(e * e for e in err_f) / len(err_f))
    rmse_r = math.sqrt(sum(e * e for e in err_r) / len(err_r))
    assert rmse_f < 0.45, f"Staged file RMSE {rmse_f:.3f} mm too high"
    assert rmse_r < 0.45, f"Staged rank RMSE {rmse_r:.3f} mm too high"

    # 4. Closed-jaw grasp verify & held pawn offset on staged/grip & staged/lift remain intact.
    lift_img = cv2.imread(str(STAGED_DIR / "lift" / "innomaker_312-0.jpg"))
    lift_meta = json.loads((STAGED_DIR / "lift" / "innomaker_312-0.json").read_text(encoding="utf-8"))
    gv = analyze_grasp_verify_frame(lift_img, cal=cal)
    assert gv.ok and gv.held
    ih = analyze_held_pawn_frame(lift_img, cal=cal, held_gripper_pct=lift_meta["before"]["positions"]["gripper"])
    assert ih.ok and ih.pawn_detected


@pytest.mark.skipif(not FIRST_HOVER_DIR.is_dir(), reason="held-pose-blind-1722 evidence not present")
def test_replay_historical_successful_pickup_first_hover(tmp_path: Path) -> None:
    """Historical successful D1 pickup hover (1722) stays verified and centered."""
    cal = load_wrist_calibration()
    bcal = chess_transfer.load_board_calibration()
    imgs = sorted(FIRST_HOVER_DIR.glob("innomaker_312-*.jpg"))
    assert len(imgs) >= 3

    frames: list[tuple[np.ndarray, dict[str, float]]] = []
    dfs, drs = [], []
    for p in imgs:
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        pos = meta["before"]["positions"]
        fk, yaw = _pose_fk_and_yaw(pos, bcal)
        bgr = cv2.imread(str(p))
        res = analyze_preclose_frame(bgr, fk_z_mm=fk[2], cal=cal, jaw_yaw_deg=yaw)
        assert res.ok and res.pawn_detected and not res.occluded
        assert math.hypot(res.df_err_mm, res.dr_err_mm) < 0.85
        assert res.diagnostics["fixed_jaw_tip"][0] < 530
        assert res.diagnostics.get("edge_head", {}).get("ok") is True
        dfs.append(res.df_err_mm)
        drs.append(res.dr_err_mm)
        frames.append((bgr, pos))

    assert (max(dfs) - min(dfs)) < 0.30
    assert (max(drs) - min(drs)) < 0.15

    # Replay through WristObserver.check_preclose_alignment (2-frame verified center).
    arm = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path / "tel")
    arm.connect()
    arm.move_to(frames[0][1], duration_s=0.04, hold=True)
    arm.read_state()
    idx = [0]

    def _provider(_after_mono: float | None) -> CameraFrame:
        bgr = frames[min(idx[0], len(frames) - 1)][0]
        idx[0] += 1
        now = time.monotonic()
        return CameraFrame(
            camera_id="innomaker_312",
            seq=idx[0],
            t_recv_mono=now,
            t_exposure_mono=now,
            t_wall=time.time(),
            jpeg=_encode_jpeg(bgr),
            width=1280,
            height=720,
        )

    obs = WristObserver(calibration=cal, frame_provider=_provider, sleeper=lambda _: None)
    aligned = obs.check_preclose_alignment(arm, board_cal=bcal, max_attempts=3)
    assert aligned.ok and aligned.pawn_detected
    assert aligned.reason == "preclose_verified_2frame"
    assert chess_transfer._verified_center(aligned)
    arm.disconnect()


@pytest.mark.skipif(not TRANSFER4_DIR.is_dir(), reason="transfer4 evidence not present")
def test_replay_transfer4_preclose_stability_and_accuracy(tmp_path: Path) -> None:
    """Transfer4 failed preclose frames no longer jump 31px or report bogus +3.7mm file error."""
    cal = load_wrist_calibration()
    bcal = chess_transfer.load_board_calibration()
    t4_res = json.loads((TRANSFER4_DIR / "result.json").read_text(encoding="utf-8"))

    # 1. Saved JPEGs from transfer4 initial hover (s914) and failed recheck (seq 969).
    info_1 = t4_res["wrist_alignment"]
    info_2 = t4_res["wrist_alignment_recheck"]
    r1 = analyze_preclose_frame(
        cv2.imread(str(TRANSFER4_DIR / "wrist_preclose_s914.jpg")),
        fk_z_mm=float(info_1["fk_z_mm"]),
        cal=cal,
        jaw_yaw_deg=float(info_1["diagnostics"]["jaw_yaw_deg"]),
    )
    r2 = analyze_preclose_frame(
        cv2.imread(str(TRANSFER4_DIR / "wrist_preclose_failed.jpg")),
        fk_z_mm=float(info_2["fk_z_mm"]),
        cal=cal,
        jaw_yaw_deg=float(info_2["diagnostics"]["jaw_yaw_deg"]),
    )
    assert r1.ok and r1.pawn_detected and r2.ok and r2.pawn_detected
    assert r1.diagnostics["fixed_jaw_tip"][0] < 530
    assert r2.diagnostics["fixed_jaw_tip"][0] < 530
    # True arm offsets relative to undisturbed D1 settle=(-1.43,-2.56):
    #   s914: (+1.69, +3.33) mm; failed recheck: (-1.16, +1.87) mm.
    assert abs(r1.df_err_mm - 1.69) < 0.70
    assert abs(r1.dr_err_mm - 3.33) < 0.45
    assert abs(r2.df_err_mm - (-1.16)) < 0.45
    assert abs(r2.dr_err_mm - 1.87) < 0.45

    # 2. Replay MP4 frames seq 960..975 where old code jumped 31px (+3.85mm -> -1.66mm).
    mp4_path = TRANSFER4_DIR / "wrist_D1_D2.mp4"
    jsonl_path = TRANSFER4_DIR / "wrist_D1_D2_frames.jsonl"
    if not (mp4_path.is_file() and jsonl_path.is_file()):
        return

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cap = cv2.VideoCapture(str(mp4_path))
    recheck_frames: list[tuple[np.ndarray, dict[str, float]]] = []
    dfs, drs = [], []
    try:
        for row in rows:
            ret, frame = cap.read()
            if not ret:
                break
            seq = int(row["seq"])
            if 960 <= seq <= 975:
                pos = row["arm_positions"]
                fk, yaw = _pose_fk_and_yaw(pos, bcal)
                res = analyze_preclose_frame(frame, fk_z_mm=fk[2], cal=cal, jaw_yaw_deg=yaw)
                assert res.ok and res.pawn_detected
                dfs.append(res.df_err_mm)
                drs.append(res.dr_err_mm)
                if 964 <= seq <= 968:
                    recheck_frames.append((frame, pos))
    finally:
        cap.release()

    assert len(dfs) == 16
    assert (max(dfs) - min(dfs)) < 0.65, f"transfer4 stationary file jump persisted: {dfs}"
    assert (max(drs) - min(drs)) < 0.35, f"transfer4 stationary rank spread too high: {drs}"

    # 3. WristObserver.check_preclose_alignment succeeds in 2 frames across the old failure boundary (seq 964->965).
    arm = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path / "tel")
    arm.connect()
    arm.move_to(recheck_frames[0][1], duration_s=0.04, hold=True)
    arm.read_state()
    idx = [0]

    def _mp4_provider(_after_mono: float | None) -> CameraFrame:
        bgr = recheck_frames[min(idx[0], len(recheck_frames) - 1)][0]
        idx[0] += 1
        now = time.monotonic()
        return CameraFrame(
            camera_id="innomaker_312",
            seq=964 + idx[0],
            t_recv_mono=now,
            t_exposure_mono=now,
            t_wall=time.time(),
            jpeg=_encode_jpeg(bgr),
            width=1280,
            height=720,
        )

    obs = WristObserver(calibration=cal, frame_provider=_mp4_provider, sleeper=lambda _: None)
    checked = obs.check_preclose_alignment(arm, board_cal=bcal, max_attempts=3)
    assert checked.ok and checked.pawn_detected
    assert checked.reason == "preclose_verified_2frame"
    assert checked.diagnostics["frame_spread_mm"] < 0.5
    arm.disconnect()
