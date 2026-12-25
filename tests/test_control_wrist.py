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
        held_pct: float = 7.9,
    ) -> None:
        self.held_pct = held_pct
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
        return self.held_pct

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
            # The grasp and carry must simulate the same contact width.
            held_raw = user_to_raw("gripper", self.w.held_pct, arm.calibration)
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
    events = []
    r_air = chess_transfer.run_observed_transfer(
        arm1, from_sq="C2", to_sq="D2",
        display_grasp=events.append,
        observer=_SimOverheadObserver(w_air), wrist_observer=_SimWristObserver(w_air, bcal),
        board_cal=bcal, speed_scale=25.0,
    )
    arm1.disconnect()
    assert r_air["ok"] is False and r_air["aborted"] is True
    assert r_air["stage"] == "pickup_verify"
    assert r_air["error"] == "wrist_air_grasp_detected"
    assert not any(events)

    # Dropped in transit caught by wrist in-hand verify
    w_drop = _SimWristWorld(src_sq="C2", dst_sq="D2", start_offset_mm=(0.0, 0.0), board_cal=bcal, drop_after_lift=True)
    h2: dict[str, Any] = {}
    arm2 = SO101Arm(bus=_PawnSimBus(w_drop, h2), telemetry_root=tmp_path / "tel_drop")
    arm2.connect()
    h2["arm"] = arm2
    r_drop = chess_transfer.run_observed_transfer(
        arm2, from_sq="C2", to_sq="D2",
        display_grasp=events.append,
        observer=_SimOverheadObserver(w_drop), wrist_observer=_SimWristObserver(w_drop, bcal),
        board_cal=bcal, speed_scale=25.0,
    )
    arm2.disconnect()
    assert r_drop["ok"] is False and r_drop["aborted"] is True
    assert r_drop["stage"] == "in_hand_verify"
    assert r_drop["error"] == "pawn_dropped_in_hand"
    assert [event["stage"] for event in events if event] == ["lift"]
    assert events[-1] is None


@pytest.mark.parametrize("counts, should_lift", [
    ([2114, 2114, 2114], False),
    ([2115, 2115, 2115], False),
    ([2115, 2116, 2115], False),
    ([2115, 2115, 2117], False),
    ([2115, 2116, 2117], True),
])
def test_grasp_boundary_stationary_recheck(tmp_path, counts, should_lift):
    board = board_calibration.load_board_calibration()
    world = _SimWristWorld(src_sq="D1", dst_sq="F1", start_offset_mm=(3.372, .706),
                           overhead_bias_mm=(0., 0.), board_cal=board, held_pct=6.63)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    arm.connect()
    holder["arm"] = arm
    phases, pending = [], []
    overhead = SharedCameraStream("logitech_overhead", manual_push=True)
    wrist = SharedCameraStream("innomaker_312", manual_push=True)
    overhead.start()
    wrist.start()
    jpeg = _encode_solid_jpeg((130, 115, 125))
    move, read = arm.move_trajectory, arm.read_state

    def record(segments, **kwargs):
        overhead.push_frame(jpeg)
        wrist.push_frame(jpeg)
        phases.extend(name for name, *_ in segments)
        result = move(segments, **kwargs)
        if phases[-1] == "grasp_close":
            # The immediate post-command read checks E-stop before settling.
            pending.extend([counts[0], *counts])
        return result

    def sample():
        state = read()
        if pending:
            raw = pending.pop(0)
            state.raw["gripper"] = raw
            state.positions["gripper"] = 100 * (raw - 2019) / 1478
        return state

    arm.move_trajectory, arm.read_state = record, sample
    try:
        r = chess_transfer.run_observed_transfer(
            arm, from_sq="D1", to_sq="F1", release_profile="pawn-first-rank-1218-v2", observer=_SimOverheadObserver(world),
            wrist_observer=_SimWristObserver(world, board), board_cal=board,
            record_video=True, overhead_stream=overhead, wrist_stream=wrist,
            use_wrist=True, speed_scale=25., evidence_dir=tmp_path / "attempt",
        )
        assert phases.count("grasp_close") == 1, (r["stage"], r["error"])
        pickup = r["pickup_alignment"]
        assert pickup["descent"]["approach_bias_mm"] == 0
        assert pickup["descent_target_mm"] == pytest.approx(18.5, abs=.01)
        assert pickup["pinch_height_mm"] >= 17.0
        assert r["pickup_alignment"]["opening_recheck_pct"] == pytest.approx(
            [100 * (n - 2019) / 1478 for n in counts])
        assert ("lift" in phases) == should_lift
        if should_lift:
            assert r["pickup_alignment"]["before_lift"]["held"]
        else:
            assert r["error"] == "no_retained_opening"
            assert "release_miss" in phases
        receipt = json.loads((tmp_path / "attempt" / "trial_receipt.json").read_text())
        for camera in ("overhead", "wrist"):
            video = Path(receipt[camera + "_video_path"])
            assert video.parent == tmp_path / "attempt" and video.stat().st_size > 0
            assert Path(receipt[camera + "_frames_path"]).read_text().strip()
            cap = cv2.VideoCapture(str(video))
            try:
                assert cap.read()[0]
            finally:
                cap.release()
    finally:
        overhead.stop()
        wrist.stop()
        arm.disconnect()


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


@pytest.mark.parametrize("pattern, torn", [
    ("board", False), ("full", True), ("partial", True),
    ("alternating_full", True), ("board_plus_tear", True),
])
def test_wrist_seams_and_projected_checker_edges(pattern, torn):
    from sim2claw.control.wrist_observer import is_bgr_frame_clean

    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    if pattern in {"board", "alternating_full", "board_plus_tear"}:
        for index in range(8 if pattern == "alternating_full" else 4):
            band = slice(index * 160, (index + 1) * 160)
            frame[:480, band] = 48 if index % 2 else 208
            frame[480:, band] = 208 if index % 2 else 48
    if pattern in {"partial", "full", "board_plus_tear"}:
        frame[:160, :640 if pattern == "partial" else 1280] += 42
    ok, jpeg = cv2.imencode(".jpg", frame)
    assert ok
    assert is_torn_uvc_frame(jpeg.tobytes()) is torn
    assert is_bgr_frame_clean(frame) is not torn


@pytest.mark.parametrize("held", [False, True])
def test_dim_wrist_requires_raw_pad_signal_and_consistent_gap(held):
    from sim2claw.control.wrist_observer import _wrist_sample

    cal = load_wrist_calibration()
    frame = _make_synthetic_wrist_held(held=held, bg_val=204)
    frame[:, :200] = (38, 38, 38)
    dim = cv2.convertScaleAbs(frame, alpha=0.51)
    saved = dim.copy()
    sample, gain, failure = _wrist_sample(dim, cal, closed=True)
    assert failure is None and 1.8 < gain < 2.2
    assert np.array_equal(saved, dim)
    grasp = analyze_grasp_verify_frame(sample, cal=cal)
    assert grasp.ok and grasp.held == held
    dim[395:670, 300:560] = (40, 40, 40)
    assert _wrist_sample(dim, cal, closed=True)[2] is not None
    assert _wrist_sample(saved // 2, cal, closed=True)[2] is not None


def test_unconfirmed_single_grip_never_authorizes_lift(monkeypatch):
    from types import SimpleNamespace
    obs = WristObserver(sleeper=lambda _: None)
    frames = iter([_make_synthetic_wrist_held(bg_val=202), np.zeros((720, 1280, 3), np.uint8)])
    def capture(*args, **kwargs):
        seq = (kwargs["after_seq"] or 0) + 1
        return SimpleNamespace(seq=seq), next(frames), {"skew_ms": 1}, "ok"

    monkeypatch.setattr(obs, "capture_matched_frame", capture)
    result = obs.verify_grasp_after_lift(None, max_attempts=2)
    assert not result.ok and not result.held and result.reason == "wrist_exposure_unstable"


def test_shadow_lift_replay(monkeypatch):
    """Use a real grasp, first at the board and then clear of the source."""
    import os
    from pathlib import Path
    from types import SimpleNamespace
    from sim2claw.control.wrist_observer import _closed_wrist_sample

    if not os.getenv("GYROID_WRIST_LIFT_REPLAY"):
        pytest.skip("Set GYROID_WRIST_LIFT_REPLAY to the wrist-214003 recording")
    root = Path(os.environ["GYROID_WRIST_LIFT_REPLAY"])
    obs = WristObserver(sleeper=lambda _: None)
    for pair in ((866, 879), (879, 893), (947, 961)):
        frames = iter(pair)

        def capture(*args, **kwargs):
            seq = next(frames)
            image = cv2.imread(str(root / f"{seq:05d}.jpg"))
            assert image is not None
            return SimpleNamespace(seq=seq), image, {"skew_ms": 1}, "ok"

        monkeypatch.setattr(obs, "capture_matched_frame", capture)
        result = obs.verify_grasp_after_lift(None, max_attempts=2, held_gripper_pct=6.63)
        assert result.ok and result.held and result.grip_type == "plinth"
        assert result.frame_seq == pair[1]
        for lo, hi, x1, x2 in [(200, 395, 300, 560), (395, 670, 300, 560),
                               (320, 520, 500, 690), (310, 510, 370, 460)]:
            image = cv2.imread(str(root / f"{pair[1]:05d}.jpg"))
            image[lo:hi, x1:x2] = 40
            assert _closed_wrist_sample(image, obs.calibration, 6.63)[2] is not None


@pytest.mark.parametrize("obscure_first", [False, True])
def test_amber_carry_replay(monkeypatch, obscure_first):
    """The projected checker boundary behind D1 must not replace the base."""
    import os
    from types import SimpleNamespace
    from sim2claw.control.wrist_observer import is_bgr_frame_clean

    if not os.getenv("GYROID_WRIST_CARRY_REPLAY"):
        pytest.skip("Set GYROID_WRIST_CARRY_REPLAY to the wrist-222509 recording")
    root = Path(os.environ["GYROID_WRIST_CARRY_REPLAY"])
    pose = chess_transfer.solve_square_ik("D1", z_offset_m=.10, gripper_pct=6.56,
                                          board_cal=board_calibration.load_board_calibration())
    obs = WristObserver(sleeper=lambda _: None)
    frames = iter((1100, 1106, 1115))

    def capture(*args, **kwargs):
        seq = next(frames)
        frame = cv2.imread(str(root / f"{seq:05d}.jpg"))
        assert is_bgr_frame_clean(frame)
        torn = frame.copy()
        torn[:240, :800] = cv2.add(torn[:240, :800], (48, 48, 48, 0))
        assert not is_bgr_frame_clean(torn)
        if obscure_first and seq == 1100:
            frame[460:550, 330:510] = 40
        return SimpleNamespace(seq=seq), frame, {"skew_ms": 0, "positions": pose}, "ok"

    monkeypatch.setattr(obs, "capture_matched_frame", capture)
    result = obs.measure_in_hand_offset(None, held_gripper_pct=6.56)
    assert result.ok and result.pawn_detected
    assert result.attempts == (3 if obscure_first else 2)
    assert result.diagnostics["frame_spread_mm"] < 0.5
    assert 115 <= result.D_base_px <= 140


def test_dim_open_pawn_replay():
    import os
    from sim2claw.control.wrist_observer import _wrist_sample, _wrist_white_reference

    if not os.getenv("GYROID_WRIST_OPEN_REPLAY"):
        pytest.skip("Set GYROID_WRIST_OPEN_REPLAY to the wrist-222836 recording")
    root = Path(os.environ["GYROID_WRIST_OPEN_REPLAY"])
    cal = load_wrist_calibration()
    for seq in (404, 413, 422):
        image = cv2.imread(str(root / f"{seq:05d}.jpg"))
        balanced = _wrist_white_reference(image, cal)
        _, gain, failure = _wrist_sample(balanced, cal, closed=False)
        assert failure is None
        for scale in (.94, 1., 1.07):
            result = analyze_preclose_frame(cv2.convertScaleAbs(balanced, alpha=scale * gain),
                                            cal=cal, fk_z_mm=46.12)
            assert result.ok and result.pawn_detected and not result.clamped
            assert 2.5 < result.df_err_mm < 3.5 and 4 < result.dr_err_mm < 5
        image[200:395, 300:560] = 60
        assert _wrist_sample(_wrist_white_reference(image, cal), cal, closed=False)[2] is not None


def test_neutral_finger_replay():
    import os
    from sim2claw.control import wrist_observer as wrist

    if not os.getenv("GYROID_NEUTRAL_REPLAY"):
        pytest.skip("Set GYROID_NEUTRAL_REPLAY to the wrist-223516 recording")
    root = Path(os.environ["GYROID_NEUTRAL_REPLAY"])
    cal = load_wrist_calibration()
    for seq in (518, 527, 546, 553):
        image = cv2.imread(str(root / f"{seq:05d}.jpg"))
        balanced = wrist._wrist_white_reference(image, cal)
        _, gain, failure = wrist._wrist_sample(balanced, cal, closed=False)
        assert failure is None
        for scale in (.94, 1., 1.07):
            result = analyze_preclose_frame(cv2.convertScaleAbs(balanced, alpha=scale * gain),
                                            cal=cal, fk_z_mm=45.)
            assert result.ok and result.pawn_detected and not result.clamped
            assert .5 < result.df_err_mm < 2.


def test_b1_shadow_reference(monkeypatch):
    """Isolate lighting at a nominal aperture, then replay the real wide opening."""
    import os
    from pathlib import Path
    from types import SimpleNamespace

    if not os.getenv("GYROID_B1_CONTACT"):
        pytest.skip("Set GYROID_B1_CONTACT to the wrist-234114 recording")
    observer = WristObserver(sleeper=lambda _: None)

    def check(opening, mask=None):
        seq = iter((3102, 3111))

        def capture(*args, **kwargs):
            n = next(seq)
            frame = cv2.imread(str(Path(os.environ["GYROID_B1_CONTACT"]) / f"{n:05}.jpg"))
            assert frame is not None
            if mask:
                frame[mask] = 40
            return SimpleNamespace(seq=n), frame, {"skew_ms": 1}, "ok"

        monkeypatch.setattr(observer, "capture_matched_frame", capture)
        return observer.verify_grasp_after_lift(None, max_attempts=2, held_gripper_pct=opening)

    assert check(6.631).held
    assert not check(6.834).held
    for mask in (np.s_[200:395, 300:560], np.s_[395:670, 300:560],
                 np.s_[310:510, 370:460], np.s_[320:520, 500:690]):
        assert not check(6.631, mask).held


@pytest.mark.parametrize("key, seq, aperture", [
    ("GYROID_DAY_CONTACT", 43, 6.833558863),
    ("GYROID_DAY_RIM", 62, 6.765899865),
])
def test_daylight_contact_replay(monkeypatch, key, seq, aperture):
    import os
    from types import SimpleNamespace
    root = os.getenv(key)
    if not root:
        pytest.skip(f"Set {key} to the daylight recording")
    obs = WristObserver(sleeper=lambda _: None)

    def verify(mask=None):
        frames = iter([seq, seq + 1])
        def capture(*args, **kwargs):
            i = next(frames)
            bgr = cv2.imread(f"{root}/{i:03}.jpg")
            assert bgr is not None
            if mask is not None:
                bgr[mask] = 40
            return SimpleNamespace(seq=i), bgr, {"skew_ms": 1}, "ok"
        monkeypatch.setattr(obs, "capture_matched_frame", capture)
        return obs.verify_grasp_after_lift(None, max_attempts=2, held_gripper_pct=aperture)
    assert verify().held
    for mask in (np.s_[200:395, 300:560], np.s_[395:670, 300:560],
                 np.s_[310:510, 370:460], np.s_[320:520, 500:690]):
        assert not verify(mask).held


@pytest.mark.parametrize("start, offset", [(None, (4., -1.)), (None, (1.8, 9.4)),
                                          *[(s, (0., 0.)) for s in chess_transfer.D1_STARTS]])
def test_center_d1(tmp_path, start, offset):
    _check_center(tmp_path, "D1", start, offset)


@pytest.mark.parametrize("offset", [(4., -1.), (-4., 1.)])
def test_center_f1(tmp_path, offset):
    _check_center(tmp_path, "F1", None, offset)


def _check_center(tmp_path, square, start, offset):
    board = board_calibration.load_board_calibration()
    world = _SimWristWorld(src_sq=square, dst_sq=square, start_offset_mm=offset,
                           overhead_bias_mm=(0., 0.), board_cal=board, held_pct=6.63)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)

    class SameSquare(_SimOverheadObserver):
        def observe_pawn_for_transfer(self, *args, **kw):
            source, _ = super().observe_pawn_for_transfer(*args, **kw)
            return source, source

        def verify_post_release(self, *args, center_piece=False, **kw):
            assert center_piece
            return super().verify_post_release(*args, **kw)

    arm.connect()
    holder["arm"] = arm
    try:
        opts = dict(from_sq=square, to_sq=square, observer=SameSquare(world),
                    wrist_observer=_SimWristObserver(world, board), board_cal=board, speed_scale=25.)
        with pytest.raises(ValueError):
            chess_transfer.run_observed_transfer(arm, **opts, use_wrist=True)
        with pytest.raises(ValueError):
            chess_transfer.run_observed_transfer(arm, **opts, center_piece=True)
        events = []
        r = chess_transfer.run_observed_transfer(arm, **opts, center_piece=True, use_wrist=True,
                                                 center_start=start, display_grasp=events.append)
        assert r["ok"], (r["stage"], r["error"])
        assert [e["stage"] for e in events if e] == ["contact", "lift", "in_hand"]
        assert events[-1] is None
        assert all(0 < e["opening_pct"] < 12 and e["verified_at"] > 0 for e in events if e)
        assert not r["state"]["awake"]
        bias = -.75 if square == "D1" else 0.
        assert r["pickup_alignment"]["approach_bias_mm"] == ([-.95, -2.43] if square == "D1" else [-3.25, -.9])
        assert math.dist(world.true_pawn_offset, chess_transfer.D1_STARTS.get(start, (0., bias))) < 1
        if not start:
            assert r["pickup_alignment"]["release_rank_bias_mm"] == bias
            assert math.hypot(*world.true_pawn_offset) <= 3
    finally:
        arm.disconnect()


@pytest.mark.parametrize(
    "pad_mode, held_pct, expect_ok",
    [
        ("neutral", 7.58, True),
        ("neutral", 6.63, False),
        (None, 7.58, False),
        (None, 6.63, True),
    ],
)
def test_center_piece_aperture_respects_pad_mode(
    tmp_path: Path, pad_mode: str | None, held_pct: float, expect_ok: bool
) -> None:
    board = board_calibration.load_board_calibration()
    world = _SimWristWorld(
        src_sq="D1", dst_sq="D1", start_offset_mm=(4.0, -1.0),
        overhead_bias_mm=(0.0, 0.0), board_cal=board, held_pct=held_pct,
    )
    holder: dict[str, Any] = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)

    class _SameSquare(_SimOverheadObserver):
        def observe_pawn_for_transfer(self, *args: Any, **kw: Any):
            source, _ = super().observe_pawn_for_transfer(*args, **kw)
            return source, source

        def verify_post_release(self, *args: Any, center_piece: bool = False, **kw: Any):
            assert center_piece
            return super().verify_post_release(*args, **kw)

    class _PadModeWristObserver(_SimWristObserver):
        def verify_grasp_after_lift(self, arm_obj: SO101Arm, **kw: Any) -> WristGraspVerification:
            self.w.grasp_verify_calls += 1
            diag = {"pad_mode": pad_mode} if pad_mode is not None else {}
            return WristGraspVerification(
                ok=True, held=self.w.held, grip_type="plinth",
                gap_px=118.0, attempts=2, reason="pawn_held_plinth", diagnostics=diag,
            )

    arm.connect()
    holder["arm"] = arm
    try:
        res = chess_transfer.run_observed_transfer(
            arm, from_sq="D1", to_sq="D1",
            observer=_SameSquare(world),
            wrist_observer=_PadModeWristObserver(world, board),
            board_cal=board, speed_scale=25.0,
            center_piece=True, use_wrist=True,
        )
        if expect_ok:
            assert res["ok"] is True, (res["stage"], res["error"])
            assert world.in_hand_calls == 1
        else:
            assert res["ok"] is False
            assert res["stage"] == "in_hand_verify"
            assert res["error"] == "unconfirmed_hold"
            assert world.in_hand_calls == 0
    finally:
        arm.disconnect()


def test_carry_dst_rim_occlusion_descends_to_pre_place_inspect(tmp_path: Path) -> None:
    bcal = board_calibration.load_board_calibration()
    clean_rim_occ = {
        "raw_fixed_px": 2117,
        "raw_moving_px": 2094,
        "shadow_rim": "missing_direct_contrast",
        "rim_detector": "shadow",
        "gx": 32.5,
        "bg": 131.0,
        "diameter": 109.55,
        "direct_contrast_p25": -15.5,
    }

    def _run_case(name: str, diag: dict[str, Any], fail_views: int, *, drop: bool = False):
        world = _SimWristWorld(
            src_sq="D2", dst_sq="C2", start_offset_mm=(0.0, 0.0),
            closure_shift_mm=(2.0, -1.0), board_cal=bcal, drop_after_lift=drop,
        )
        holder: dict[str, Any] = {}
        arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path / name)

        class _RimOccWristObserver(_SimWristObserver):
            def measure_in_hand_offset(self, arm_obj: SO101Arm, **kw: Any) -> WristInHandOffset:
                self.w.in_hand_calls += 1
                view = str(kw.get("view_label", "carry"))
                if self.w.drop_after_lift:
                    self.w.held = False
                    return WristInHandOffset(
                        ok=True, pawn_detected=False, view_used=view, reason="jaws_touching_empty",
                    )
                if self.w.in_hand_calls <= fail_views:
                    return WristInHandOffset(
                        ok=False, pawn_detected=False, view_used=view, attempts=2,
                        reason="wrist_exposure_unstable", diagnostics=dict(diag),
                    )
                return WristInHandOffset(
                    ok=True, pawn_detected=True, grip_type="plinth",
                    held_df_mm=round(self.w.held_offset_mm[0], 3),
                    held_dr_mm=round(self.w.held_offset_mm[1], 3),
                    uncertainty_mm=0.35, occluded=False, view_used=view,
                    attempts=2, reason="wrist_in_hand_verified_2frame",
                )

        arm.connect()
        holder["arm"] = arm
        try:
            res = chess_transfer.run_observed_transfer(
                arm, from_sq="D2", to_sq="C2",
                observer=_SimOverheadObserver(world),
                wrist_observer=_RimOccWristObserver(world, bcal),
                board_cal=bcal, speed_scale=25.0, use_wrist=True,
            )
        finally:
            arm.disconnect()
        return res, world

    # Case A: exact D1->D2 s29751 shadow-path missing_direct_contrast descends to pre_place_inspect.
    r_ok, w_ok = _run_case("carry_rim_occ_ok", clean_rim_occ, fail_views=1)
    assert r_ok["ok"] is True, (r_ok["stage"], r_ok["error"])
    assert w_ok.in_hand_calls == 2
    assert r_ok["wrist_in_hand"]["view_used"] == "inspect_dst"
    assert r_ok["wrist_in_hand"]["reacquired"] is True

    # Case A2: exact F1->D1 s1356 shadow-path occluded_or_low_contrast_rim descends to pre_place_inspect.
    s1356_rim_occ = {
        "raw_fixed_px": 1516,
        "raw_moving_px": 1178,
        "neutral_pads_verified": True,
        "shadow_rim": "occluded_or_low_contrast_rim",
        "rim_detector": "shadow",
        "gx": 141.4,
        "bg": 203.0,
        "diameter": 92.94,
    }
    r_ok2, w_ok2 = _run_case("carry_rim_occ_s1356_ok", s1356_rim_occ, fail_views=1)
    assert r_ok2["ok"] is True, (r_ok2["stage"], r_ok2["error"])
    assert w_ok2.in_hand_calls == 2
    assert r_ok2["wrist_in_hand"]["view_used"] == "inspect_dst"
    assert r_ok2["wrist_in_hand"]["reacquired"] is True
    r_both2, w_both2 = _run_case("inspect_rim_occ_s1356_abort", s1356_rim_occ, fail_views=2)
    assert r_both2["ok"] is False and r_both2["stage"] == "in_hand_verify"
    assert r_both2["error"] == "wrist_exposure_unstable" and w_both2.in_hand_calls == 2

    # Case B: same rim failure repeated at inspect_dst stays strictly fail-closed.
    r_both, w_both = _run_case("inspect_rim_occ_abort", clean_rim_occ, fail_views=2)
    assert r_both["ok"] is False
    assert r_both["stage"] == "in_hand_verify"
    assert r_both["error"] == "wrist_exposure_unstable"
    assert w_both.in_hand_calls == 2

    # Case C: real exposure/probe/gap/finger/pink-ref/non-contrast failures abort immediately.
    disqualifiers = [
        ("raw_luma", {**clean_rim_occ, "raw_luma_p90": 72.0}),
        ("finger", {**clean_rim_occ, "finger": 55.0}),
        ("probe_scale", {**clean_rim_occ, "probe_scale": (0.94, 0.94, 0.94)}),
        ("probe_gap", {**clean_rim_occ, "probe_gap_px": 95.0}),
        ("gap_px", {**clean_rim_occ, "gap_px": 72.0}),
        ("contact_cols", {**clean_rim_occ, "contact_columns": 12}),
        ("pink_ref", {**clean_rim_occ, "pink_reference_rejected": "rim_failed:missing_direct_contrast"}),
        ("pink_det", {**clean_rim_occ, "rim_detector": "pink"}),
        ("finger_issues", {**clean_rim_occ, "finger_issues": ["nonuniform_fixed_finger"]}),
        ("jaws_missing", {**clean_rim_occ, "shadow_rim": "jaws_not_detected"}),
    ]
    for label, bad_diag in disqualifiers:
        r_bad, w_bad = _run_case(f"disq_{label}", bad_diag, fail_views=1)
        assert r_bad["ok"] is False, label
        assert r_bad["stage"] == "in_hand_verify", label
        assert r_bad["error"] == "wrist_exposure_unstable", label
        assert w_bad.in_hand_calls == 1, label

    # Case D: real slip/empty gripper at carry_dst aborts immediately with pawn_dropped_in_hand.
    r_drop, w_drop = _run_case("carry_drop", clean_rim_occ, fail_views=1, drop=True)
    assert r_drop["ok"] is False
    assert r_drop["stage"] == "in_hand_verify"
    assert r_drop["error"] == "pawn_dropped_in_hand"
    assert w_drop.in_hand_calls == 1


def test_affine_pickup_approach_field_interpolates_unprofiled_squares(tmp_path: Path) -> None:
    anchors = {
        "B1": [2.4, -2.5],
        "C2": [0.85, -2.85],
        "D1": [-0.95, -2.43],
        "F1": [-3.25, -0.9],
    }
    for sq, expected in anchors.items():
        got = chess_transfer._fit_affine_pickup_approach_mm(anchors, sq)
        assert got is not None
        assert got[1] == "exact_square"
        assert got[0] == expected

    d2 = chess_transfer._fit_affine_pickup_approach_mm(anchors, "D2")
    assert d2 is not None and d2[1] == "affine_board_plane"
    assert math.hypot(*d2[0]) <= chess_transfer.GUIDED_PRECLOSE_MAX_STEP_MM
    assert -1.5 <= d2[0][0] <= 0.0
    assert -3.3 <= d2[0][1] <= -2.0

    for sq in ("E1", "E2"):
        pred = chess_transfer._fit_affine_pickup_approach_mm(anchors, sq)
        assert pred is not None and pred[1] == "affine_board_plane"
        assert math.hypot(*pred[0]) <= chess_transfer.GUIDED_PRECLOSE_MAX_STEP_MM

    # Insufficient or collinear anchors return None cleanly
    assert chess_transfer._fit_affine_pickup_approach_mm({"B1": [2.4, -2.5], "D1": [-0.95, -2.43]}, "D2") is None
    assert chess_transfer._fit_affine_pickup_approach_mm(
        {"B1": [2.4, -2.5], "D1": [-0.95, -2.43], "F1": [-3.25, -0.9]}, "D2"
    ) is None

    # End-to-end unprofiled guided transfer applies affine_board_plane without claiming a release profile
    bcal = board_calibration.load_board_calibration()
    world = _SimWristWorld(
        src_sq="D2", dst_sq="F1", start_offset_mm=(0.0, 0.0),
        closure_shift_mm=(0.0, 0.0), board_cal=bcal,
    )
    holder: dict[str, Any] = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    arm.connect()
    holder["arm"] = arm
    try:
        res = chess_transfer.run_observed_transfer(
            arm, from_sq="D2", to_sq="F1",
            observer=_SimOverheadObserver(world),
            wrist_observer=_SimWristObserver(world, bcal),
            board_cal=bcal, speed_scale=25.0, use_wrist=True,
        )
        assert res["ok"] is True, (res["stage"], res["error"])
        assert res["pickup_alignment"]["approach_bias_source"] == "affine_board_plane"
        assert res["pickup_alignment"]["approach_bias_mm"] == d2[0]
        assert "release_profile" not in res or res.get("release_profile") is None
    finally:
        arm.disconnect()


def test_filter_windup_for_neighbors_suppresses_occupied_d3_and_preserves_empty(tmp_path: Path) -> None:
    """Windup excursion pointing toward occupied D3 (or C2/E3 <= 60 mm) is suppressed; empty neighbors are unchanged."""
    bcal = board_calibration.load_board_calibration()

    # Empty neighbors preserve planned windup excursion unchanged.
    assert chess_transfer._filter_windup_for_neighbors("D2", 0.0, 0.0, -2.5, 2.5, None, bcal) == (-2.5, 2.5, [])
    assert chess_transfer._filter_windup_for_neighbors("D2", 0.0, 0.0, -2.5, 2.5, {}, bcal) == (-2.5, 2.5, [])

    # Occupied D3 (+rank, ~41 mm) suppresses positive rank excursion while preserving file excursion.
    ef, er, sup = chess_transfer._filter_windup_for_neighbors("D2", 0.0, 0.0, -2.5, 2.5, {"D3": [0.0, 0.0]}, bcal)
    assert (ef, er, sup) == (-2.5, 0.0, ["rank"])
    # Exact D2->F1 observed offsets (D2=(-4.8, 2.6), D3=(-4.7, 7.7)) also suppress +rank.
    ef2, er2, sup2 = chess_transfer._filter_windup_for_neighbors(
        "D2", -4.815, 2.632, -2.5, 2.5, {"D3": [-4.716, 7.731]}, bcal
    )
    assert (ef2, er2, sup2) == (-2.5, 0.0, ["rank"])

    # Excursion moving AWAY from D3 (-rank) is preserved unchanged.
    assert chess_transfer._filter_windup_for_neighbors(
        "D2", 0.0, 0.0, -2.5, -2.5, {"D3": [0.0, 0.0]}, bcal
    ) == (-2.5, -2.5, [])

    # Occupied C2 (-file) + D3 (+rank) suppresses both encroaching axes cleanly.
    assert chess_transfer._filter_windup_for_neighbors(
        "D2", 0.0, 0.0, -2.5, 2.5, {"C2": [0.0, 0.0], "D3": [0.0, 0.0]}, bcal
    ) == (0.0, 0.0, ["file", "rank"])

    # Diagonal neighbor E3 (~58.2 mm <= 60 mm) suppresses (+file, +rank) encroachment.
    assert chess_transfer._filter_windup_for_neighbors(
        "D2", 0.0, 0.0, 2.5, 2.5, {"E3": [0.0, 0.0]}, bcal
    ) == (0.0, 0.0, ["file", "rank"])

    # Distant neighbor D4 (82 mm > 60 mm) does not suppress D2 windup.
    assert chess_transfer._filter_windup_for_neighbors(
        "D2", 0.0, 0.0, -2.5, 2.5, {"D4": [0.0, 0.0]}, bcal
    ) == (-2.5, 2.5, [])

    # End-to-end guided transfer on D2 -> F1: windup segments never back into occupied D3 or C2.
    def _run_with_neighbors(tag: str, neighbors: dict[str, list[float]]) -> list[tuple[float, float]]:
        world = _SimWristWorld(
            src_sq="D2", dst_sq="F1", start_offset_mm=(0.0, 0.0),
            overhead_bias_mm=(2.2, -2.0), closure_shift_mm=(0.0, 0.0), board_cal=bcal,
        )
        holder: dict[str, Any] = {}
        arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path / tag)
        arm.connect()
        holder["arm"] = arm
        windup_excursions: list[tuple[float, float]] = []
        orig_move = arm.move_trajectory

        def _spy_move(segments, **kwargs):
            for idx, (pname, pose, _dur) in enumerate(segments):
                if pname == "wrist_preclose_backlash_windup" and idx + 1 < len(segments):
                    _, next_pose, _ = segments[idx + 1]
                    w_full = {**arm.read_state().positions, **pose}
                    a_full = {**arm.read_state().positions, **next_pose}
                    w_df, w_dr, _ = chess_transfer._pinch_rel_square_mm(w_full, "D2", bcal)
                    a_df, a_dr, _ = chess_transfer._pinch_rel_square_mm(a_full, "D2", bcal)
                    windup_excursions.append((w_df - a_df, w_dr - a_dr))
            return orig_move(segments, **kwargs)

        arm.move_trajectory = _spy_move  # type: ignore[method-assign]

        class _NeighborsOverhead(_SimOverheadObserver):
            def observe_pawn_for_transfer(self, src: str, dst: str, **kwargs):
                from dataclasses import replace as _dc_replace

                s_obs, d_obs = super().observe_pawn_for_transfer(src, dst, **kwargs)
                return _dc_replace(s_obs, neighbors_mm=dict(neighbors)), d_obs

        try:
            res = chess_transfer.run_observed_transfer(
                arm, from_sq="D2", to_sq="F1",
                observer=_NeighborsOverhead(world),
                wrist_observer=_SimWristObserver(world, bcal),
                board_cal=bcal, speed_scale=25.0, use_wrist=True,
            )
            assert res["ok"] is True, (tag, res["stage"], res["error"])
        finally:
            arm.disconnect()
        return windup_excursions

    empty_exc = _run_with_neighbors("windup_empty", {})
    assert empty_exc, "Expected pre-close backlash windup with empty neighbors"
    assert any(abs(ef) > 0.5 or abs(er) > 0.5 for ef, er in empty_exc)

    d3_c2_exc = _run_with_neighbors("windup_d3_c2", {"D3": [0.0, 0.0], "C2": [0.0, 0.0]})
    for ef, er in d3_c2_exc:
        assert er <= 0.35, f"Windup backed +rank into occupied D3: exc=({ef:.2f}, {er:.2f})"
        assert ef >= -0.35, f"Windup backed -file into occupied C2: exc=({ef:.2f}, {er:.2f})"


def test_affine_release_residual_field_interpolation_and_guards() -> None:
    """_fit_affine_release_residual_mm supports exact routes, 3+ affine plane, clamping, and safe None fallback."""
    # Exact lookup preserves un-clamped exact route residual (including > 5 mm D1->F1).
    two_route = {
        "D1->F1": [6.294, 1.3935],
        "F1->D1": [-1.7665, 5.0355],
    }
    exact = chess_transfer._fit_affine_release_residual_mm(two_route, "D1", "F1")
    assert exact == ([6.294, 1.3935], "exact_route")
    # Current 2-route config safely returns None for unlisted routes.
    assert chess_transfer._fit_affine_release_residual_mm(two_route, "D2", "E2") is None
    assert chess_transfer._fit_affine_release_residual_mm(two_route, "D2", "F1") is None

    # 3+ non-collinear destination squares recover an affine plane cleanly.
    # Plane: df = -2.0 + 1.0*f + 0.5*r, dr = 3.5 - 0.5*f + 1.0*r
    affine_routes = {
        "F1->D1": [1.0, 2.0],   # dst D1=(3,0)
        "D1->F1": [3.0, 1.0],   # dst F1=(5,0)
        "D1->D2": [1.5, 3.0],   # dst D2=(3,1)
    }
    pred_e2 = chess_transfer._fit_affine_release_residual_mm(affine_routes, "B1", "E2")
    assert pred_e2 is not None and pred_e2[1] == "affine_release_plane"
    assert pred_e2[0] == pytest.approx([2.5, 2.5], abs=1e-3)
    assert math.hypot(*pred_e2[0]) <= chess_transfer.MAX_PROFILE_SHIFT_MM + 1e-6

    # Far-corner extrapolation is clamped to MAX_PROFILE_SHIFT_MM (5.0 mm).
    pred_h8 = chess_transfer._fit_affine_release_residual_mm(affine_routes, "B1", "H8")
    assert pred_h8 is not None and pred_h8[1] == "affine_release_plane"
    assert math.hypot(*pred_h8[0]) == pytest.approx(chess_transfer.MAX_PROFILE_SHIFT_MM, abs=0.01)

    # Collinear destination squares (all rank 1) return None.
    collinear = {
        "A1->B1": [0.0, 1.0],
        "B1->D1": [1.0, 1.5],
        "D1->F1": [2.0, 2.0],
    }
    assert chess_transfer._fit_affine_release_residual_mm(collinear, "C1", "E2") is None

    # Duplicate destination squares (< 3 distinct destinations) return None.
    dup_dst = {
        "A1->D1": [1.0, 2.0],
        "F1->D1": [1.0, 2.0],
        "D1->F1": [3.0, 1.0],
    }
    assert chess_transfer._fit_affine_release_residual_mm(dup_dst, "B1", "E2") is None

    # Noisy non-planar anchors (max_err > 1.5 mm) return None.
    noisy = {
        **affine_routes,
        "B1->E2": [2.5, 6.5],  # 4.0 mm residual error off the plane
    }
    assert chess_transfer._fit_affine_release_residual_mm(noisy, "B1", "F2") is None

    # Same-square query and invalid exact entry return None.
    assert chess_transfer._fit_affine_release_residual_mm(affine_routes, "D1", "D1") is None
    assert chess_transfer._fit_affine_release_residual_mm({**affine_routes, "B1->E2": [float("nan"), 1.0]}, "B1", "E2") is None
