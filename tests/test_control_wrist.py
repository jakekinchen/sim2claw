"""Offline replay, shared-stream, exposure-matching, UI, and closed-loop sim tests for wrist control."""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sim2claw.control import board_calibration, cameras, chess_transfer, server as control_server
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.board_observer import InHandOffsetMeasurement, PawnObservation
from sim2claw.control.cameras import CameraFrame, SharedCameraStream, is_torn_uvc_frame
from sim2claw.control.poses import JOINTS
from sim2claw.control.wrist_observer import (
    WristAlignmentResult,
    WristCalibration,
    WristGraspVerification,
    WristInHandOffset,
    WristObserver,
    analyze_grasp_verify_frame,
    analyze_held_pawn_frame,
    analyze_preclose_frame,
    load_wrist_calibration,
)

REAL_WRIST_CALIB_DIR = (Path.home() / "Developer/sim2claw/runs/local-fixtures/wrist_calib_v2")


def _encode_solid_jpeg(bgr_color: tuple[int, int, int] = (180, 180, 180), w: int = 320, h: int = 180) -> bytes:
    img = np.full((h, w, 3), bgr_color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return bytes(buf.tobytes())


def _make_synthetic_wrist_held(
    *,
    held: bool = True,
    u_edge: float = 583.0,
    v_base: float = 435.0,
    D_base: float = 148.0,
    gap_px: float = 128.0,
    bg_val: int = 185,
) -> np.ndarray:
    """Render a clean synthetic 1280x720 wrist image matching physical jaw & mahogany pawn geometry."""
    img = np.full((720, 1280, 3), bg_val, dtype=np.uint8)
    if not held:
        # Single touching pink rubber pad spanning v=280..440
        img[280:445, 360:510] = (145, 110, 210)
        return img

    f_y1 = int(round(v_base - gap_px * 0.5))
    m_y0 = int(round(v_base + gap_px * 0.5))
    # Fixed pink jaw (top) and moving pink jaw (bottom)
    img[max(225, f_y1 - 80) : f_y1, 370:510] = (145, 110, 210)
    img[m_y0 : min(650, m_y0 + 80), 370:510] = (145, 110, 210)

    # Dark mahogany pawn spanning from head (~u_edge-260) to circular base edge (u_edge)
    r_y = int(round(D_base * 0.5))
    cv2.rectangle(
        img,
        (int(round(u_edge - 250)), int(round(v_base - r_y * 0.55))),
        (int(round(u_edge - 75)), int(round(v_base + r_y * 0.55))),
        (28, 34, 48),
        -1,
    )
    cv2.ellipse(
        img,
        (int(round(u_edge - 42)), int(round(v_base))),
        (42, r_y),
        0,
        0,
        360,
        (24, 30, 44),
        -1,
    )
    return img


def _make_synthetic_wrist_preclose(
    *,
    u_head: float = 528.26,
    v_head: float = 434.03,
    bg_val: int = 175,
) -> np.ndarray:
    """Render a clean synthetic 1280x720 pre-close working-height wrist frame."""
    img = np.full((720, 1280, 3), bg_val, dtype=np.uint8)
    # Fixed pink jaw tip in upper open position
    img[265:375, 385:505] = (145, 110, 210)
    # Standing pawn silhouette: head circle at (u_head, v_head), neck, base ellipse at +114px
    s = 1.08
    cv2.circle(img, (int(round(u_head)), int(round(v_head))), int(round(33 * s)), (24, 28, 42), -1)
    cv2.rectangle(
        img,
        (int(round(u_head + 20 * s)), int(round(v_head - 27 * s))),
        (int(round(u_head + 82 * s)), int(round(v_head + 27 * s))),
        (24, 28, 42),
        -1,
    )
    cv2.ellipse(
        img,
        (int(round(u_head + 106 * s)), int(round(v_head))),
        (int(round(42 * s)), int(round(50 * s))),
        0,
        0,
        360,
        (24, 28, 42),
        -1,
    )
    return img


def test_wrist_calibration_loads_and_matches_schema() -> None:
    cal = load_wrist_calibration()
    assert cal.calibration_id.startswith("wrist_calibration_")
    assert cal.camera_id == "innomaker_312"
    assert cal.pre_ku_df_px_per_mm > 5.0
    assert cal.pre_kv_dr_px_per_mm < -5.0
    assert cal.held_su_px_per_mm > 8.0
    assert cal.held_sv_px_per_mm > 7.0
    assert cal.pre_rmse_file_mm < 1.0


def test_synthetic_wrist_preclose_grasp_verify_and_held_offset() -> None:
    cal = load_wrist_calibration()

    # 1. Pre-close shifted arm (+3.0 mm file, -2.5 mm rank) at fk_z = 42.0 mm
    dz = 42.0 - cal.pre_fk_z_ref_mm
    u_true = cal.pre_u_head_0 + cal.pre_ku_df_px_per_mm * 3.0 + cal.pre_ku_dz_px_per_mm * dz
    v_true = cal.pre_v_head_0 + cal.pre_kv_dr_px_per_mm * (-2.5) + cal.pre_kv_dz_px_per_mm * dz
    pre_img = _make_synthetic_wrist_preclose(u_head=u_true, v_head=v_true)
    pre_res = analyze_preclose_frame(pre_img, fk_z_mm=42.0, cal=cal)
    assert pre_res.ok and pre_res.pawn_detected
    assert abs(pre_res.df_err_mm - 3.0) < 0.4
    assert abs(pre_res.dr_err_mm - (-2.5)) < 0.4

    # 2. Grasp verify empty vs held
    empty_img = _make_synthetic_wrist_held(held=False)
    gv_empty = analyze_grasp_verify_frame(empty_img, cal=cal)
    assert gv_empty.ok and not gv_empty.held

    # 3. Held pawn offset (+2.5 mm file, -1.5 mm rank)
    u_edge = cal.held_u_edge_0_plinth - 2.5 * cal.held_su_px_per_mm
    v_base = cal.held_v_base_0_plinth + (-1.5) * cal.held_sv_px_per_mm
    held_img = _make_synthetic_wrist_held(held=True, u_edge=u_edge, v_base=v_base)
    gv_held = analyze_grasp_verify_frame(held_img, cal=cal)
    assert gv_held.ok and gv_held.held and gv_held.grip_type == "plinth"

    ih = analyze_held_pawn_frame(held_img, cal=cal, held_gripper_pct=7.9)
    assert ih.ok and ih.pawn_detected and not ih.occluded
    assert abs(ih.held_df_mm - 2.5) < 0.35
    assert abs(ih.held_dr_mm - (-1.5)) < 0.35

    # 4. Occluded dark-shadow background behind base rim -> must flag occluded and ok=False
    occ_img = _make_synthetic_wrist_held(held=True, u_edge=u_edge, v_base=v_base, bg_val=45)
    ih_occ = analyze_held_pawn_frame(occ_img, cal=cal, held_gripper_pct=7.9)
    assert ih_occ.occluded and not ih_occ.ok


@pytest.mark.skipif(not REAL_WRIST_CALIB_DIR.is_dir(), reason="Local wrist calibration frames not present")
def test_replay_real_bench_wrist_frames_preclose_grasp_and_held_truth() -> None:
    cal = load_wrist_calibration()

    # 1. Tear detector rejects the 2 captured torn UVC frames and passes clean frames.
    for torn_name in ("H1_E2_to_D2_ins32.jpg", "H2_df_m2p5_lift.jpg"):
        p = REAL_WRIST_CALIB_DIR / torn_name
        if p.is_file():
            assert is_torn_uvc_frame(p.read_bytes()) is True
    for clean_name in ("z48_c0.jpg", "H0_center_ins32.jpg", "G1_G2_to_E2_ins32.jpg", "empty_closed_lift.jpg"):
        p = REAL_WRIST_CALIB_DIR / clean_name
        assert is_torn_uvc_frame(p.read_bytes()) is False

    # 2. Pre-close working-height replay across all 13 real bench frames (6 squares, dark + light).
    pre_cases = [
        ("z48_c0.jpg", 42.07, 0.0, 0.0),
        ("z48_c1.jpg", 41.15, 0.0, 0.0),
        ("z48_df_p5.jpg", 42.07, +4.13, 0.0),
        ("z48_df_m5.jpg", 41.66, -4.15, 0.0),
        ("z48_dr_p5.jpg", 41.70, 0.0, +5.27),
        ("z48_dr_m5.jpg", 41.15, 0.0, -5.98),
        ("H0_center_pre48.jpg", 37.78, 0.0, 0.0),
        ("H1_df_p4_pre48.jpg", 38.08, +4.0, 0.0),
        ("H1_E2_to_D2_pre48.jpg", 38.39, 0.0, 0.0),
        ("H2_F2_to_D2_pre48.jpg", 37.47, 0.0, 0.0),
        ("G1_G2_to_E2_pre48.jpg", 38.54, 0.0, 0.0),
        ("G2_df_m2p5_pre48.jpg", 39.59, -2.5, 0.0),
        ("C1_F1_to_E2_pre48.jpg", 46.40, 0.0, 0.0),
    ]
    # Verify relative linearity on the D2 loop-closed grid (immune to untrimmed static sag offset!)
    c0_res = analyze_preclose_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / "z48_c0.jpg")), fk_z_mm=42.07, cal=cal)
    c1_res = analyze_preclose_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / "z48_c1.jpg")), fk_z_mm=41.15, cal=cal)
    p5_res = analyze_preclose_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / "z48_df_p5.jpg")), fk_z_mm=42.07, cal=cal)
    m5_res = analyze_preclose_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / "z48_df_m5.jpg")), fk_z_mm=41.66, cal=cal)
    rp5_res = analyze_preclose_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / "z48_dr_p5.jpg")), fk_z_mm=41.70, cal=cal)
    rm5_res = analyze_preclose_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / "z48_dr_m5.jpg")), fk_z_mm=41.15, cal=cal)
    assert all(r.ok and r.pawn_detected for r in (c0_res, c1_res, p5_res, m5_res, rp5_res, rm5_res))
    assert abs(c0_res.df_err_mm - c1_res.df_err_mm) < 0.5
    assert abs((p5_res.df_err_mm - c0_res.df_err_mm) - 4.13) < 0.75
    assert abs((m5_res.df_err_mm - c0_res.df_err_mm) - (-4.15)) < 0.75
    assert abs((rp5_res.dr_err_mm - c0_res.dr_err_mm) - 5.27) < 1.2
    assert abs((rm5_res.dr_err_mm - c0_res.dr_err_mm) - (-5.98)) < 1.8

    # Verify all 13 real pre-close frames detect the pawn cleanly across 6 squares (dark + light).
    for fname, fkz, _, _ in pre_cases:
        bgr = cv2.imread(str(REAL_WRIST_CALIB_DIR / fname))
        assert bgr is not None
        res = analyze_preclose_frame(bgr, fk_z_mm=fkz, cal=cal)
        assert res.ok and res.pawn_detected, f"Failed on {fname}: {res}"

    # Verify the previously missed +4mm C2 case is caught accurately relative to centered E2!
    c2_miss = analyze_preclose_frame(
        cv2.imread(str(REAL_WRIST_CALIB_DIR / "H1_df_p4_pre48.jpg")), fk_z_mm=38.08, cal=cal
    )
    e2_ctr = analyze_preclose_frame(
        cv2.imread(str(REAL_WRIST_CALIB_DIR / "H1_E2_to_D2_pre48.jpg")), fk_z_mm=38.39, cal=cal
    )
    assert abs((c2_miss.df_err_mm - e2_ctr.df_err_mm) - 4.5) < 0.8

    # 3. Grasp verification: empty rejected, plinth + waist accepted.
    for empty_fn in ("empty_closed_lift.jpg", "H1_df_p4_lift.jpg"):
        gv = analyze_grasp_verify_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / empty_fn)), cal=cal)
        assert gv.ok and not gv.held

    waist_bgr = cv2.imread(str(REAL_WRIST_CALIB_DIR / "C1_F1_to_E2_lift.jpg"))
    gv_waist = analyze_grasp_verify_frame(waist_bgr, cal=cal)
    assert gv_waist.ok and gv_waist.held and gv_waist.grip_type == "waist"
    ih_waist = analyze_held_pawn_frame(waist_bgr, cal=cal, held_gripper_pct=2.30)
    assert ih_waist.ok and ih_waist.grip_type == "waist" and ih_waist.place_z_adjust_mm > 1.0

    # Also verify real ground-truth waist-grip transfer S1_B1_to_E2 (-6.85mm file, -1.93mm rank) if present!
    s1_frame = REAL_WRIST_CALIB_DIR.parent / "pre_freeze_sanity" / "S1_B1_to_E2" / "wrist_in_hand_carry_dst_s959.jpg"
    if s1_frame.is_file():
        ih_s1 = analyze_held_pawn_frame(cv2.imread(str(s1_frame)), cal=cal, held_gripper_pct=3.248)
        assert ih_s1.ok and ih_s1.grip_type == "waist"
        assert abs(ih_s1.held_df_mm - (-6.85)) < 0.6
        assert abs(ih_s1.held_dr_mm - (-1.93)) < 0.5

    # 4. Held-pawn file offset vs independent overhead ground truth on H0, H1, G1.
    gt_cases = [
        ("H1_E2_to_D2_lift.jpg", 1.50),
        ("H0_center_ins32.jpg", 2.09),
        ("G1_G2_to_E2_ins32.jpg", 3.08),
    ]
    for fn, true_df in gt_cases:
        ih = analyze_held_pawn_frame(cv2.imread(str(REAL_WRIST_CALIB_DIR / fn)), cal=cal, held_gripper_pct=7.92)
        assert ih.ok and ih.pawn_detected and not ih.occluded
        assert abs(ih.held_df_mm - true_df) < 0.35, f"{fn}: est={ih.held_df_mm} vs truth={true_df}"

    # 5. Dark shadow occlusion frame flags occluded=True, while clean lift on same grasp succeeds!
    ih_shadow = analyze_held_pawn_frame(
        cv2.imread(str(REAL_WRIST_CALIB_DIR / "G2_df_m2p5_ins32.jpg")), cal=cal, held_gripper_pct=7.85
    )
    assert ih_shadow.occluded and not ih_shadow.ok
    ih_clean = analyze_held_pawn_frame(
        cv2.imread(str(REAL_WRIST_CALIB_DIR / "G2_df_m2p5_lift.jpg")), cal=cal, held_gripper_pct=7.85
    )
    assert ih_clean.ok and not ih_clean.occluded


def test_arm_pose_at_interpolation_nearest_and_skew_fail_closed(tmp_path: Path) -> None:
    arm = SO101Arm(sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()
    base_pos = {j: 0.0 for j in JOINTS}
    end_pos = {j: 10.0 for j in JOINTS}
    t0 = 1000.0
    t1 = 1000.2
    arm._pose_history.clear()
    arm.record_pose_sample(positions=base_pos, t_mono=t0)
    arm.record_pose_sample(positions=end_pos, t_mono=t1)

    # Exact midpoint linear interpolation
    mid = arm.pose_at(1000.1, max_skew_s=0.25, allow_live_read=False)
    assert mid["ok"] is True
    assert mid["interpolated"] is True
    assert abs(mid["positions"]["shoulder_pan"] - 5.0) < 1e-6

    # Nearest within max_skew_s
    near = arm.pose_at(1000.3, max_skew_s=0.25, allow_live_read=False)
    assert near["ok"] is True
    assert near["interpolated"] is False
    assert abs(near["positions"]["shoulder_pan"] - 10.0) < 1e-6

    # Skew exceeded fails closed when allow_live_read=False
    stale = arm.pose_at(1005.0, max_skew_s=0.25, allow_live_read=False)
    assert stale["ok"] is False
    assert stale["reason"] == "pose_skew_exceeded"
    arm.disconnect()


def test_shared_camera_stream_single_source_for_preview_controller_and_recorder(tmp_path: Path) -> None:
    """Preview HTTP, WristObserver controller, and SharedStreamRecorder all consume identical seq & frames."""
    arm = SO101Arm(sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()
    arm.read_state()

    ov_stream = SharedCameraStream("logitech_overhead", manual_push=True)
    wr_stream = SharedCameraStream("innomaker_312", manual_push=True)
    ov_stream.start()
    wr_stream.start()

    srv = control_server.create_server(
        arm,
        host="127.0.0.1",
        port=0,
        board_calibration_path=tmp_path / "board_cal.json",
        camera_streams={"logitech_overhead": ov_stream, "innomaker_312": wr_stream},
    )
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"

    try:
        # Start recording on BOTH shared streams (exact same frames!)
        ov_rec = ov_stream.start_recording(tmp_path / "overhead.mp4", arm=arm, fps=10.0)
        wr_rec = wr_stream.start_recording(tmp_path / "wrist.mp4", arm=arm, fps=10.0)

        # Push frames into both shared streams
        ov_jpg = _encode_solid_jpeg((120, 140, 160))
        wr_bgr = _make_synthetic_wrist_held(held=True)
        ok_enc, wr_buf = cv2.imencode(".jpg", wr_bgr)
        assert ok_enc
        wr_jpg = bytes(wr_buf.tobytes())

        f_ov = ov_stream.push_frame(ov_jpg)
        f_wr1 = wr_stream.push_frame(wr_jpg)
        f_wr2 = wr_stream.push_frame(wr_jpg)

        # 1. Preview HTTP sees the exact same shared frame seq & bytes!
        with urllib.request.urlopen(f"{base}/api/camera/innomaker_312.jpg", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers["X-Stream-Shared"] == "1"
            assert int(resp.headers["X-Frame-Seq"]) == f_wr2.seq
            assert resp.read() == wr_jpg

        with urllib.request.urlopen(f"{base}/api/camera/logitech_overhead.jpg", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers["X-Stream-Shared"] == "1"
            assert int(resp.headers["X-Frame-Seq"]) == f_ov.seq

        # 2. UI HTML contains side-by-side labeled Overhead & Wrist feeds!
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert 'data-feed="logitech_overhead"' in html
            assert 'data-feed="innomaker_312"' in html
            assert ">Overhead<" in html or "Overhead</span>" in html
            assert ">Wrist<" in html or "Wrist</span>" in html

        # 3. /api/status exposes camera_streams with shared_stream=True and recording=True
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as resp:
            st = json.loads(resp.read())
            assert st["camera_streams"]["innomaker_312"]["shared_stream"] is True
            assert st["camera_streams"]["innomaker_312"]["recording"] is True
            assert st["camera_streams"]["logitech_overhead"]["recording"] is True

        # 4. Controller WristObserver consumes from the EXACT SAME stream!
        wobs = WristObserver(stream=wr_stream, sleeper=lambda _: None)
        f_wr3 = wr_stream.push_frame(wr_jpg)
        matched_frame, matched_bgr, pose_match, err = wobs.capture_matched_frame(arm, after_seq=f_wr2.seq, timeout_s=2.0)
        assert err == "ok" and matched_frame is not None and matched_bgr is not None
        assert matched_frame.seq == f_wr3.seq
        assert pose_match["ok"] is True

        # 5. Stop recorders and verify recorded JSONL contains exact matching seqs & playable MP4!
        ov_sum = ov_rec.stop()
        wr_sum = wr_rec.stop()
        assert ov_sum["ok"] and ov_sum["frame_count"] == 1
        assert wr_sum["ok"] and wr_sum["frame_count"] == 3
        assert wr_sum["first_seq"] == f_wr1.seq and wr_sum["last_seq"] == f_wr3.seq
        assert wr_sum["video_path"] and Path(wr_sum["video_path"]).stat().st_size > 0
        rows = [json.loads(line) for line in Path(wr_sum["frames_path"]).read_text().splitlines() if line.strip()]
        assert [r["seq"] for r in rows] == [f_wr1.seq, f_wr2.seq, f_wr3.seq]
        assert rows[-1]["arm_positions"] is not None
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)
        ov_stream.stop()
        wr_stream.stop()
        arm.disconnect()


class _SimWristWorld:
    """Physics-consistent simulator for overhead + wrist closed-loop transfer tests."""

    def __init__(
        self,
        *,
        src_sq: str,
        dst_sq: str,
        start_offset_mm: tuple[float, float],
        overhead_bias_mm: tuple[float, float] = (0.0, 0.0),
        closure_shift_mm: tuple[float, float] = (0.0, 0.0),
        board_cal: board_calibration.BoardCalibration,
        air_grasp: bool = False,
        drop_after_lift: bool = False,
        occlude_in_hand_views: int = 0,
    ) -> None:
        self.src_sq = src_sq
        self.dst_sq = dst_sq
        self.board_cal = board_cal
        self.true_pawn_sq = src_sq
        self.true_pawn_offset = list(start_offset_mm)
        self.overhead_bias = overhead_bias_mm
        self.closure_shift = closure_shift_mm
        self.air_grasp = air_grasp
        self.drop_after_lift = drop_after_lift
        self.occlude_in_hand_views = occlude_in_hand_views
        self.held = False
        self.held_offset_mm = [0.0, 0.0]
        self.in_hand_calls = 0
        self.preclose_calls = 0
        self.grasp_verify_calls = 0
        self.last_release_sq_offset: tuple[float, float] | None = None

    def on_grasp_close(self, pinch_xy_sq_mm: tuple[float, float]) -> float:
        if self.air_grasp:
            self.held = False
            return 0.4
        # Pawn offset relative to closed gripper = (true_pawn - pinch_xy) + closure_shift
        self.held = True
        self.held_offset_mm = [
            (self.true_pawn_offset[0] - pinch_xy_sq_mm[0]) + self.closure_shift[0],
            (self.true_pawn_offset[1] - pinch_xy_sq_mm[1]) + self.closure_shift[1],
        ]
        return 7.9

    def on_release(self, pinch_xy_dst_mm: tuple[float, float]) -> None:
        if self.held:
            self.true_pawn_sq = self.dst_sq
            self.true_pawn_offset = [
                pinch_xy_dst_mm[0] + self.held_offset_mm[0],
                pinch_xy_dst_mm[1] + self.held_offset_mm[1],
            ]
            self.last_release_sq_offset = (self.true_pawn_offset[0], self.true_pawn_offset[1])
            self.held = False


class _SimOverheadObserver:
    def __init__(self, world: _SimWristWorld) -> None:
        self.w = world

    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]:
        return {"ok": True, "reason": "sim_ref"}

    def observe_pawn_for_transfer(
        self, from_sq: str, to_sq: str, *, max_attempts: int = 3, save_dir: Path | None = None
    ) -> tuple[PawnObservation, PawnObservation]:
        src_obs = PawnObservation(
            ok=True,
            square=from_sq,
            status="occupied",
            reason="sim_occupied",
            df_mm=round(self.w.true_pawn_offset[0] + self.w.overhead_bias[0], 3),
            dr_mm=round(self.w.true_pawn_offset[1] + self.w.overhead_bias[1], 3),
            uncertainty_mm=0.65,
            attempts=1,
            reacquired=False,
            source="sim_overhead",
            grid_rmse_mm=0.5,
            foot_refined=True,
            neighbors_mm={},
        )
        dst_obs = PawnObservation(
            ok=True,
            square=to_sq,
            status="empty",
            reason="sim_empty",
            df_mm=None,
            dr_mm=None,
            uncertainty_mm=0.5,
            attempts=1,
            reacquired=False,
            source="sim_overhead",
            grid_rmse_mm=0.5,
            foot_refined=False,
            neighbors_mm={},
        )
        return src_obs, dst_obs

    def measure_in_hand_offset(self, **kwargs: Any) -> InHandOffsetMeasurement:
        raise AssertionError("Overhead in-hand should not be called when wrist is active")

    def verify_post_release(
        self, from_sq: str, to_sq: str, *, before_neighbors_mm: Any = None, save_dir: Path | None = None
    ) -> dict[str, Any]:
        to_df, to_dr = self.w.true_pawn_offset
        err = math.hypot(to_df, to_dr)
        return {
            "ok": self.w.true_pawn_sq == to_sq,
            "from_empty": self.w.true_pawn_sq != from_sq,
            "to_occupied": self.w.true_pawn_sq == to_sq,
            "to_df_mm": round(to_df, 3),
            "to_dr_mm": round(to_dr, 3),
            "to_error_mm": round(err, 3),
            "to_uncertainty_mm": 0.65,
            "neighbors_undisturbed": True,
        }


class _SimWristObserver:
    def __init__(self, world: _SimWristWorld, board_cal: board_calibration.BoardCalibration) -> None:
        self.w = world
        self.board_cal = board_cal
        self.calibration = load_wrist_calibration()
        self.stream = None

    def _pinch_rel_sq(self, arm: SO101Arm, sq: str) -> tuple[float, float]:
        pos = arm.read_state().positions
        bx, by, _ = chess_transfer.pinch_board_mm(pos, self.board_cal)
        cf = (chess_transfer.BOARD_FILES.index(sq[0]) - 3.5) * self.board_cal.pitch_file_mm
        cr = (chess_transfer.BOARD_RANKS.index(sq[1]) - 3.5) * self.board_cal.pitch_rank_mm
        return bx - cf, by - cr

    def check_preclose_alignment(self, arm: SO101Arm, **kwargs: Any) -> WristAlignmentResult:
        self.w.preclose_calls += 1
        pf, pr = self._pinch_rel_sq(arm, self.w.src_sq)
        arm_err_f = pf - self.w.true_pawn_offset[0]
        arm_err_r = pr - self.w.true_pawn_offset[1]
        app_f = max(-7.0, min(7.0, -arm_err_f))
        app_r = max(-7.0, min(7.0, -arm_err_r))
        return WristAlignmentResult(
            ok=True,
            pawn_detected=True,
            df_err_mm=round(arm_err_f, 3),
            dr_err_mm=round(arm_err_r, 3),
            applied_df_mm=round(app_f, 3),
            applied_dr_mm=round(app_r, 3),
            uncertainty_mm=0.5,
            score=0.72,
            attempts=2,
            reason="sim_preclose_aligned",
        )

    def verify_grasp_after_lift(self, arm: SO101Arm, **kwargs: Any) -> WristGraspVerification:
        self.w.grasp_verify_calls += 1
        return WristGraspVerification(
            ok=True,
            held=self.w.held,
            grip_type="plinth" if self.w.held else "none",
            gap_px=128.0 if self.w.held else 0.0,
            attempts=2,
            reason="pawn_held_plinth" if self.w.held else "jaws_touching_empty",
        )

    def measure_in_hand_offset(self, arm: SO101Arm, **kwargs: Any) -> WristInHandOffset:
        self.w.in_hand_calls += 1
        view = str(kwargs.get("view_label", "carry"))
        if self.w.drop_after_lift:
            self.w.held = False
            return WristInHandOffset(ok=True, pawn_detected=False, view_used=view, reason="jaws_touching_empty")
        if self.w.in_hand_calls <= self.w.occlude_in_hand_views:
            return WristInHandOffset(
                ok=False,
                pawn_detected=True,
                occluded=True,
                view_used=view,
                attempts=2,
                reason="occluded_or_low_contrast_rim",
            )
        return WristInHandOffset(
            ok=True,
            pawn_detected=True,
            grip_type="plinth",
            held_df_mm=round(self.w.held_offset_mm[0], 3),
            held_dr_mm=round(self.w.held_offset_mm[1], 3),
            uncertainty_mm=0.35,
            occluded=False,
            view_used=view,
            attempts=2,
            reason="wrist_in_hand_verified_2frame",
        )


class _PawnSimBus(MockArmBus):
    """MockArmBus hooked to _SimWristWorld so closing/opening jaws updates simulated pawn state."""

    def __init__(self, world: _SimWristWorld, arm_holder: dict[str, Any]) -> None:
        super().__init__()
        self.w = world
        self.arm_holder = arm_holder
        self._was_open = False

    def write_goal_raw(self, goals: Any) -> None:
        super().write_goal_raw(goals)
        arm: SO101Arm | None = self.arm_holder.get("arm")
        if arm is None or "gripper" not in goals:
            return
        from sim2claw.control.poses import pose_raw_to_user, user_to_raw

        pos = pose_raw_to_user(self.positions_raw, arm.calibration)
        g_pct = float(pos["gripper"])
        bx, by, bz = chess_transfer.pinch_board_mm(pos, self.w.board_cal)
        # Detect opening jaws
        if g_pct > 15.0:
            if not self._was_open and self.w.held and bz < 35.0:
                cf = (chess_transfer.BOARD_FILES.index(self.w.dst_sq[0]) - 3.5) * self.w.board_cal.pitch_file_mm
                cr = (chess_transfer.BOARD_RANKS.index(self.w.dst_sq[1]) - 3.5) * self.w.board_cal.pitch_rank_mm
                self.w.on_release((bx - cf, by - cr))
            self._was_open = True
            return
        # Detect closing near grasp height over src_sq
        if self._was_open and g_pct <= 6.1 and bz < 30.0:
            self._was_open = False
            cf = (chess_transfer.BOARD_FILES.index(self.w.src_sq[0]) - 3.5) * self.w.board_cal.pitch_file_mm
            cr = (chess_transfer.BOARD_RANKS.index(self.w.src_sq[1]) - 3.5) * self.w.board_cal.pitch_rank_mm
            held_pct = self.w.on_grasp_close((bx - cf, by - cr))
            self.positions_raw["gripper"] = user_to_raw("gripper", held_pct, arm.calibration)
        elif self.w.held:
            # Physical pawn keeps jaws from closing below 7.9% while held!
            held_raw = user_to_raw("gripper", 7.9, arm.calibration)
            if self.positions_raw["gripper"] < held_raw:
                self.positions_raw["gripper"] = held_raw


@pytest.mark.parametrize(
    "src,dst,offset_mm,ov_bias_mm,shift_mm",
    [
        ("C2", "D1", (-7.0, 0.0), (+3.2, -1.5), (+2.2, -1.0)),   # left (-file) + M4 destination
        ("D2", "C2", (+6.5, 0.0), (-2.8, +1.2), (-2.0, +1.5)),   # right (+file)
        ("D2", "C2", (0.0, +7.0), (+1.5, +2.5), (+1.8, -1.4)),   # forward (+rank, M5)
        ("C2", "D2", (0.0, -7.0), (-1.8, -2.2), (-1.5, +2.0)),   # backward (-rank)
        ("C2", "C3", (-5.5, -5.5), (+2.5, -2.0), (+3.0, -1.8)),  # diagonal to rank 3 (M6)
    ],
)
def test_sim_wrist_preclose_and_in_hand_hits_within_1mm(
    tmp_path: Path,
    src: str,
    dst: str,
    offset_mm: tuple[float, float],
    ov_bias_mm: tuple[float, float],
    shift_mm: tuple[float, float],
) -> None:
    bcal = board_calibration.load_board_calibration()
    world = _SimWristWorld(
        src_sq=src,
        dst_sq=dst,
        start_offset_mm=offset_mm,
        overhead_bias_mm=ov_bias_mm,
        closure_shift_mm=shift_mm,
        board_cal=bcal,
    )
    holder: dict[str, Any] = {}
    bus = _PawnSimBus(world, holder)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "tel")
    arm.connect()
    holder["arm"] = arm

    ov_stream = SharedCameraStream("logitech_overhead", manual_push=True)
    wr_stream = SharedCameraStream("innomaker_312", manual_push=True)
    ov_stream.start()
    wr_stream.start()
    # Push frames in background during transfer so dual synchronized recordings capture valid frames!
    stop_push = threading.Event()
    ov_jpg = _encode_solid_jpeg((110, 120, 130))
    wr_jpg = _encode_solid_jpeg((140, 120, 160))

    def _pusher() -> None:
        while not stop_push.is_set():
            ov_stream.push_frame(ov_jpg)
            wr_stream.push_frame(wr_jpg)
            time.sleep(0.03)

    pth = threading.Thread(target=_pusher, daemon=True)
    pth.start()

    try:
        res = chess_transfer.run_observed_transfer(
            arm,
            from_sq=src,
            to_sq=dst,
            observer=_SimOverheadObserver(world),
            wrist_observer=_SimWristObserver(world, bcal),
            wrist_stream=wr_stream,
            overhead_stream=ov_stream,
            board_cal=bcal,
            speed_scale=25.0,
            evidence_dir=tmp_path / f"ev_{src}_{dst}",
            record_video=True,
        )
    finally:
        stop_push.set()
        pth.join(timeout=2)
        ov_stream.stop()
        wr_stream.stop()
        arm.disconnect()

    assert res["ok"] is True and res["use_wrist"] is True
    assert world.preclose_calls == 1
    assert world.grasp_verify_calls == 1
    assert world.in_hand_calls == 1
    assert res["release_compensation_mm"]["applied"] is True
    assert res["release_compensation_mm"]["source"] == "wrist"
    assert res["post_release_verification"]["to_error_mm"] < 1.0
    assert res["overhead_video_path"] and Path(res["overhead_video_path"]).exists()
    assert res["wrist_video_path"] and Path(res["wrist_video_path"]).exists()
    assert res["overhead_frames_path"] and Path(res["overhead_frames_path"]).exists()
    assert res["wrist_frames_path"] and Path(res["wrist_frames_path"]).exists()


def test_sim_wrist_occlusion_triggers_reacquisition_and_refuses_uncertain(tmp_path: Path) -> None:
    bcal = board_calibration.load_board_calibration()

    # Case A: View 1 occluded -> reacquires View 2 (inspect_dst) and succeeds within 1 mm!
    w1 = _SimWristWorld(
        src_sq="D2", dst_sq="C2", start_offset_mm=(-4.0, 3.0), closure_shift_mm=(3.5, -1.5),
        board_cal=bcal, occlude_in_hand_views=1,
    )
    h1: dict[str, Any] = {}
    arm1 = SO101Arm(bus=_PawnSimBus(w1, h1), telemetry_root=tmp_path / "tel1")
    arm1.connect()
    h1["arm"] = arm1
    r1 = chess_transfer.run_observed_transfer(
        arm1, from_sq="D2", to_sq="C2",
        observer=_SimOverheadObserver(w1), wrist_observer=_SimWristObserver(w1, bcal),
        board_cal=bcal, speed_scale=25.0,
    )
    arm1.disconnect()
    assert r1["ok"] is True
    assert w1.in_hand_calls == 2
    assert r1["wrist_in_hand"]["reacquired"] is True
    assert r1["wrist_in_hand"]["view_used"] == "inspect_dst"
    assert r1["release_compensation_mm"]["applied"] is True
    assert r1["post_release_verification"]["to_error_mm"] < 1.0

    # Case B: All 3 views occluded -> refuses to apply uncertain correction!
    w2 = _SimWristWorld(
        src_sq="D2", dst_sq="C2", start_offset_mm=(0.0, 0.0), closure_shift_mm=(4.0, 0.0),
        board_cal=bcal, occlude_in_hand_views=5,
    )
    h2: dict[str, Any] = {}
    arm2 = SO101Arm(bus=_PawnSimBus(w2, h2), telemetry_root=tmp_path / "tel2")
    arm2.connect()
    h2["arm"] = arm2
    r2 = chess_transfer.run_observed_transfer(
        arm2, from_sq="D2", to_sq="C2",
        observer=_SimOverheadObserver(w2), wrist_observer=_SimWristObserver(w2, bcal),
        board_cal=bcal, speed_scale=25.0,
    )
    arm2.disconnect()
    assert r2["ok"] is True
    assert w2.in_hand_calls == 3
    assert r2["release_compensation_mm"]["applied"] is False
    assert r2["release_compensation_mm"]["df_mm"] == 0.0


def test_sim_wrist_air_grasp_and_in_hand_drop_fail_closed(tmp_path: Path) -> None:
    bcal = board_calibration.load_board_calibration()

    # Air grasp caught by wrist grasp verification
    w_air = _SimWristWorld(src_sq="C2", dst_sq="D2", start_offset_mm=(0.0, 0.0), board_cal=bcal, air_grasp=True)
    h1: dict[str, Any] = {}
    arm1 = SO101Arm(bus=_PawnSimBus(w_air, h1), telemetry_root=tmp_path / "tel_air")
    arm1.connect()
    h1["arm"] = arm1
    r_air = chess_transfer.run_observed_transfer(
        arm1, from_sq="C2", to_sq="D2",
        observer=_SimOverheadObserver(w_air), wrist_observer=_SimWristObserver(w_air, bcal),
        board_cal=bcal, speed_scale=25.0,
    )
    arm1.disconnect()
    assert r_air["ok"] is False and r_air["aborted"] is True
    assert r_air["stage"] == "pickup_verify"
    assert r_air["error"] == "wrist_air_grasp_detected"

    # Dropped in transit caught by wrist in-hand verify
    w_drop = _SimWristWorld(src_sq="C2", dst_sq="D2", start_offset_mm=(0.0, 0.0), board_cal=bcal, drop_after_lift=True)
    h2: dict[str, Any] = {}
    arm2 = SO101Arm(bus=_PawnSimBus(w_drop, h2), telemetry_root=tmp_path / "tel_drop")
    arm2.connect()
    h2["arm"] = arm2
    r_drop = chess_transfer.run_observed_transfer(
        arm2, from_sq="C2", to_sq="D2",
        observer=_SimOverheadObserver(w_drop), wrist_observer=_SimWristObserver(w_drop, bcal),
        board_cal=bcal, speed_scale=25.0,
    )
    arm2.disconnect()
    assert r_drop["ok"] is False and r_drop["aborted"] is True
    assert r_drop["stage"] == "in_hand_verify"
    assert r_drop["error"] == "pawn_dropped_in_hand"


@pytest.mark.parametrize("fault", ["spread", "correction", "tilt", "empty", "none"])
def test_explicit_wrist_guidance(tmp_path, fault):
    bcal = board_calibration.load_board_calibration()
    src, dst = ("E3", "E2") if fault == "tilt" else ("E2", "E3")
    world = _SimWristWorld(src_sq=src, dst_sq=dst, start_offset_mm=(0., 0.),
                           overhead_bias_mm=(2., 0.), board_cal=bcal, air_grasp=fault == "empty")
    holder = {}
    bus = _PawnSimBus(world, holder)
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    holder["arm"] = arm
    phases = []
    move = arm.move_trajectory

    def record(segments, **kwargs):
        phases.extend(segments)
        return move(segments, **kwargs)

    class Observer(_SimWristObserver):
        def check_preclose_alignment(self, *args, **kwargs):
            result = super().check_preclose_alignment(*args, **kwargs)
            if fault == "spread":
                result.ok = False
                result.reason = "preclose_frame_spread_exceeded"
            elif fault == "correction" and self.w.preclose_calls == 2:
                result.df_err_mm = 2.1
            return result

    arm.move_trajectory = record
    try:
        r = chess_transfer.run_observed_transfer(
            arm, from_sq=src, to_sq=dst, observer=_SimOverheadObserver(world),
            wrist_observer=Observer(world, bcal), use_wrist=True, board_cal=bcal, speed_scale=25.,
        )
        names = [p[0] for p in phases]
        assert not r["state"]["awake"]
        if fault in ("spread", "correction", "tilt"):
            assert r["aborted"] and "grasp_close" not in names
            assert r["error"] == {"spread":"unconfirmed_wrist_alignment",
                                  "correction":"unconfirmed_wrist_correction",
                                  "tilt":"planned_jaw_misaligned"}[fault]
        else:
            assert world.preclose_calls == 2
            assert r["pickup_alignment"]["measured"]["aligned"]
            _, cmd, duration = phases[names.index("grasp_close")]
            assert cmd == {"gripper": 6.0} and duration >= 1.8
            if fault == "empty":
                assert r["error"] == "no_retained_opening"
                assert "release_miss" in names and "lift" not in names
            else:
                assert r["ok"] and r["post_release_verification"]["to_error_mm"] < 1
                for _, p, _ in phases[names.index("grasp_close"):names.index("release_open")]:
                    assert p.get("gripper", 6) >= 6
    finally:
        arm.disconnect()


def test_board_yaw_is_independent_of_tilt():
    board = board_calibration.load_board_calibration()
    pose = chess_transfer.solve_square_ik("E2", z_offset_m=0.048, gripper_pct=24, board_cal=board)
    initial = chess_transfer.pawn_alignment(pose, board)
    assert initial["aligned"]
    for delta in (-10, 10):
        changed = dict(pose, wrist_roll=pose["wrist_roll"] + delta)
        result = chess_transfer.pawn_alignment(changed, board)
        assert result["yaw_deg"] == pytest.approx(initial["yaw_deg"] + delta, abs=0.1)
        assert result["tilt_deg"] == pytest.approx(initial["tilt_deg"], abs=0.1)
        assert not result["aligned"]
