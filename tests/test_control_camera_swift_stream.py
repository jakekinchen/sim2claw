"""Offline mock tests for native AVFoundation 720p30 MJPEG SharedCameraStream backend."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from sim2claw.control import cameras
from sim2claw.control.arm import SO101Arm
from sim2claw.control.cameras import (
    CAMERA_STREAM_PROFILES,
    DEFAULT_SWIFT_STREAM_SOURCE,
    SharedCameraStream,
    _ensure_swift_stream_binary,
    _parse_swift_frame_packets,
    is_torn_uvc_frame,
    pack_swift_frame_packet,
)


def _make_clean_jpeg(w: int = 1280, h: int = 720, bgr: tuple[int, int, int] = (140, 150, 160)) -> bytes:
    img = np.full((h, w, 3), bgr, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return bytes(buf.tobytes())


def _make_torn_jpeg(w: int = 1280, h: int = 720) -> bytes:
    """Create a synthetic frame with a sharp full-width horizontal seam that trips is_torn_uvc_frame."""
    img = np.full((h, w, 3), (30, 30, 30), dtype=np.uint8)
    img[h // 2 :, :, :] = (230, 230, 230)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    raw = bytes(buf.tobytes())
    assert is_torn_uvc_frame(raw) is True
    return raw


def _write_fake_camera_config(path: Path) -> Path:
    cfg = {
        "schema": "so101.sync_camera_assignments.v1",
        "cameras": [
            {"id": "innomaker_312", "unique_id": "0x31200000ffff001", "name": "Innomaker-U20CAM-1080p-S1"},
            {"id": "innomaker_833", "unique_id": "0x83300000ffff002", "name": "Innomaker-U20CAM-1080p-S1"},
            {"id": "logitech_overhead", "unique_id": "0x83100000ffff003", "name": "C922 Pro Stream Webcam"},
        ],
    }
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _write_executable_py(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_innomaker_profiles_use_native_mjpeg_and_preserve_overhead() -> None:
    wr = CAMERA_STREAM_PROFILES["innomaker_312"]
    assert wr["role"] == "Wrist"
    assert wr["backend"] == "avfoundation_swift"
    assert wr["video_size"] == "1280x720"
    assert wr["framerate"] == 30
    assert wr["pixel_format"] == "mjpeg"

    side = CAMERA_STREAM_PROFILES["innomaker_833"]
    assert side["role"] == "Side"
    assert side["backend"] == "avfoundation_swift"
    assert side["video_size"] == "1280x720"
    assert side["framerate"] == 30
    assert side["pixel_format"] == "mjpeg"

    stream = SharedCameraStream("innomaker_833", manual_push=True)
    if sys.platform == "darwin":
        assert stream.backend == "avfoundation_swift"
    cmd = stream._build_swift_cmd(Path("camera"), "0x83300000ffff002")
    assert cmd[cmd.index("--unique-id") + 1] == "0x83300000ffff002"
    assert cmd[cmd.index("--wire-mode") + 1] == "mjpeg"
    assert "--flip-180" not in cmd  # Preserve the raw sensor frame for calibration.

    ov = CAMERA_STREAM_PROFILES["logitech_overhead"]
    assert ov["role"] == "Overhead"
    assert ov["backend"] == "ffmpeg"
    assert ov["video_size"] == "1280x720"
    assert ov["framerate"] == 10
    assert ov["pixel_format"] == "nv12"

    # Explicit override back to uyvy422 still uses ffmpeg cleanly.
    legacy = SharedCameraStream("innomaker_312", pixel_format="uyvy422", manual_push=True)
    assert legacy.backend == "ffmpeg"
    assert legacy.pixel_format == "uyvy422"

    # Default wrist uses Swift on macOS and scales FPS rolling window + recorder queue.
    s_wr = SharedCameraStream("innomaker_312", manual_push=True)
    assert s_wr.fps_nominal == 30
    assert s_wr.pixel_format == "mjpeg"
    assert s_wr._recent_ts.maxlen == 90
    if sys.platform == "darwin":
        assert s_wr.backend == "avfoundation_swift"


def test_swift_packet_packing_partial_reads_and_corruption_rejection() -> None:
    jpg1 = _make_clean_jpeg(160, 120, (50, 100, 150))
    jpg2 = _make_clean_jpeg(160, 120, (150, 100, 50))
    p1 = pack_swift_frame_packet(
        seq=1, pts_s=100.010, host_mono_s=100.065, wall_s=1700000000.0, width=160, height=120, jpeg=jpg1
    )
    p2 = pack_swift_frame_packet(
        seq=2, pts_s=100.043, host_mono_s=100.098, wall_s=1700000000.033, width=160, height=120, jpeg=jpg2
    )

    # Feed in awkward partial chunks spanning two packets
    combined = p1 + p2
    buf = bytearray()
    got = []
    for i in range(0, len(combined), 37):
        buf.extend(combined[i : i + 37])
        got.extend(_parse_swift_frame_packets(buf))
    assert len(buf) == 0
    assert len(got) == 2
    assert got[0][0] == 1 and got[0][4] == 160 and got[0][5] == 120 and got[0][6] == jpg1
    assert got[1][0] == 2 and got[1][6] == jpg2
    assert abs((got[1][1] - got[0][1]) - 0.033) < 1e-9

    # Bad magic fails closed
    bad = bytearray(b"XXXX" + p1[4:])
    with pytest.raises(ValueError, match="swift_frame_bad_header"):
        _parse_swift_frame_packets(bad)

    # Invalid JPEG markers fail closed
    bad_jpg = pack_swift_frame_packet(
        seq=3, pts_s=100.0, host_mono_s=100.05, wall_s=1700000000.0, width=160, height=120, jpeg=b"NOTAJPEG"
    )
    with pytest.raises(ValueError, match="swift_frame_invalid_jpeg_markers"):
        _parse_swift_frame_packets(bytearray(bad_jpg))


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Swift toolchain test")
def test_swift_helper_typechecks_and_compiles_with_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_SWIFT_STREAM_SOURCE.is_file()
    tc = subprocess.run(
        ["/usr/bin/swiftc", "-typecheck", str(DEFAULT_SWIFT_STREAM_SOURCE)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert tc.returncode == 0, tc.stderr

    monkeypatch.setenv("SIM2CLAW_CACHE_DIR", str(tmp_path / "cache"))
    bin1 = _ensure_swift_stream_binary(DEFAULT_SWIFT_STREAM_SOURCE)
    assert bin1.is_file() and os.access(bin1, os.X_OK)
    mtime1 = bin1.stat().st_mtime_ns
    # Second call hits cache without recompiling
    bin2 = _ensure_swift_stream_binary(DEFAULT_SWIFT_STREAM_SOURCE)
    assert bin2 == bin1
    assert bin2.stat().st_mtime_ns == mtime1


def test_swift_backend_mock_stream_timing_dedup_torn_filter_and_recorder(tmp_path: Path) -> None:
    cfg_path = _write_fake_camera_config(tmp_path / "cameras.json")
    clean_jpg = _make_clean_jpeg(1280, 720, (120, 140, 180))
    torn_jpg = _make_torn_jpeg(1280, 720)
    clean_file = tmp_path / "clean.jpg"
    torn_file = tmp_path / "torn.jpg"
    args_file = tmp_path / "invoked_args.json"
    clean_file.write_bytes(clean_jpg)
    torn_file.write_bytes(torn_jpg)

    fake_bin = _write_executable_py(
        tmp_path / "fake_swift_stream.py",
        f"""
import json, struct, sys, time
from pathlib import Path

Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
hdr = struct.Struct("<4sIQdddIII")
clean = Path({str(clean_file)!r}).read_bytes()
torn = Path({str(torn_file)!r}).read_bytes()

ready = {{
    "unique_id": "0x31200000ffff001",
    "localized_name": "Innomaker-U20CAM-1080p-S1",
    "session_preset": "AVCaptureSessionPreset1280x720",
    "wire_mode": "mjpeg",
    "selected_sub": "420v",
    "active_width": 1280,
    "active_height": 720,
    "active_sub": "420v",
    "active_min_frame_duration_s": 1.0 / 30.0,
    "requested_fps": 30,
    "flip_180": False,
}}
sys.stderr.write("READY " + json.dumps(ready) + "\\n")
sys.stderr.flush()

def send(seq, pts, host, wall, payload):
    pkt = hdr.pack(b"S2CF", 1, seq, pts, host, wall, 1280, 720, len(payload)) + payload
    sys.stdout.buffer.write(pkt)
    sys.stdout.buffer.flush()

base_mono = time.monotonic()
base_wall = time.time()
# Buffered, missing, or future timestamps must never be relabeled as fresh.
for invalid in (base_mono - 2.0, float('nan'), base_mono + 60.0):
    send(0, invalid, base_mono, base_wall, clean)
# 1. Clean frame 1 (PTS leads by 55ms)
send(1, base_mono - 0.055, base_mono, base_wall, clean)
# 2. Duplicate PTS frame (must be dropped by Python belt-and-suspenders guard!)
send(2, base_mono - 0.055, base_mono + 0.005, base_wall + 0.005, clean)
# 3. Torn frame with valid new PTS (must be dropped by is_torn_uvc_frame!)
send(3, base_mono - 0.022, base_mono + 0.033, base_wall + 0.033, torn)
# 4..6. Three distinct clean frames at ~33.3ms intervals
for k in range(3):
    time.sleep(0.035)
    now_m = time.monotonic()
    now_w = time.time()
    send(4 + k, now_m - 0.055, now_m, now_w, clean)

# Wait for stdin EOF for clean graceful shutdown
sys.stdin.buffer.read()
sys.stderr.write('STOPPED {{"frames_emitted":6,"avf_drops":0,"duplicate_pts_skipped":0,"pipe_broken":false}}\\n')
sys.stderr.flush()
""",
    )

    arm = SO101Arm(sim=True, telemetry_root=tmp_path / "tel")
    arm.connect()
    arm.read_state()

    stream = SharedCameraStream(
        "innomaker_312",
        backend="avfoundation_swift",
        config_path=cfg_path,
        swift_binary_path=fake_bin,
        reject_torn_frames=True,
    )
    rec = stream.start_recording(tmp_path / "wrist.mp4", arm=arm, encode_mp4=False)
    try:
        assert stream.start(wait_first_s=3.0) is True
        # Wait until all 4 clean frames arrive
        f_last = stream.wait_for_fresh_frame(after_seq=3, timeout_s=3.0)
        assert f_last is not None
        assert f_last.seq == 4
        assert f_last.width == 1280 and f_last.height == 720
        assert f_last.jpeg == clean_jpg
        # Verify exposure timestamp leads recv by ~55ms (from hardware PTS, not clumped)
        lag = f_last.t_recv_mono - f_last.t_exposure_mono
        assert 0.02 <= lag <= 0.15

        st = stream.status()
        assert st["backend"] == "avfoundation_swift"
        assert st["pixel_format"] == "mjpeg"
        assert st["fps_nominal"] == 30
        assert st["torn_dropped"] == 1
        assert st["duplicate_dropped"] == 1
        assert st["invalid_timestamp_dropped"] == 3
        assert st["restart_count"] == 0
        assert st["backend_config"] is not None
        assert st["backend_config"]["active_sub"] == "420v"
        assert st["backend_config"]["active_width"] == 1280
        assert st["backend_config"]["active_height"] == 720
        assert st["error"] is None

        invoked = json.loads(args_file.read_text(encoding="utf-8"))
        assert invoked[:10] == [
            "--unique-id",
            "0x31200000ffff001",
            "--width",
            "1280",
            "--height",
            "720",
            "--fps",
            "30",
            "--wire-mode",
            "mjpeg",
        ]
        assert "--flip-180" not in invoked
        assert rec._q.maxsize == 900
    finally:
        rec_sum = rec.stop()
        stream.stop()
        arm.disconnect()

    assert rec_sum["ok"] is True
    assert rec_sum["frame_count"] == 4
    rows = [json.loads(line) for line in Path(rec_sum["frames_path"]).read_text().splitlines() if line.strip()]
    assert [r["seq"] for r in rows] == [1, 2, 3, 4]
    # Strictly increasing exposure timestamps, zero duplicates
    exps = [r["t_exposure_mono"] for r in rows]
    assert all(b > a for a, b in zip(exps, exps[1:]))


def test_swift_backend_fails_closed_on_fallback_and_resolution_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_fake_camera_config(tmp_path / "cameras.json")
    # Keep test strictly offline — never open real macOS AVFoundation hardware when falling back to ffmpeg.
    monkeypatch.setattr(cameras, "_resolve_avfoundation_input", lambda cam, cams, timeout: None)

    # Case 1: Swift helper exits with AVFoundation fallback error -> immediately falls back to ffmpeg (uyvy422)
    fallback_bin = _write_executable_py(
        tmp_path / "fake_fallback.py",
        """
import sys
sys.stderr.write('ERROR {"reason":"avfoundation_format_fallback:active=1920x1080_yuvs_minDur=0.1"}\\n')
sys.stderr.flush()
sys.exit(1)
""",
    )
    s1 = SharedCameraStream(
        "innomaker_312",
        backend="avfoundation_swift",
        config_path=cfg_path,
        swift_binary_path=fallback_bin,
    )
    try:
        s1.start(wait_first_s=0.0)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = s1.status()
            if st["backend"] == "ffmpeg":
                break
            time.sleep(0.03)
        st = s1.status()
        assert st["seq"] == 0
        assert st["backend"] == "ffmpeg"
        assert st["pixel_format"] == "uyvy422"
        assert st["fps_nominal"] == 10
        assert st["fallback_reason"] is not None and "avfoundation_format_fallback" in st["fallback_reason"]
    finally:
        s1.stop()

    # Case 2: Producer emits wrong resolution (1920x1080 instead of 1280x720) -> rejected fail-closed,
    # and after 2 consecutive Swift failures falls back cleanly to ffmpeg (uyvy422).
    bad_jpg = _make_clean_jpeg(160, 120)
    bad_file = tmp_path / "bad.jpg"
    bad_file.write_bytes(bad_jpg)
    mismatch_bin = _write_executable_py(
        tmp_path / "fake_mismatch.py",
        f"""
import struct, sys, time
from pathlib import Path
hdr = struct.Struct("<4sIQdddIII")
jpg = Path({str(bad_file)!r}).read_bytes()
now_m = time.monotonic()
pkt = hdr.pack(b"S2CF", 1, 1, now_m - 0.05, now_m, time.time(), 1920, 1080, len(jpg)) + jpg
sys.stdout.buffer.write(pkt)
sys.stdout.buffer.flush()
time.sleep(1.0)
""",
    )
    s2 = SharedCameraStream(
        "innomaker_312",
        backend="avfoundation_swift",
        config_path=cfg_path,
        swift_binary_path=mismatch_bin,
    )
    try:
        s2.start(wait_first_s=0.0)
        deadline = time.monotonic() + 4.0
        saw_mismatch = False
        while time.monotonic() < deadline:
            st = s2.status()
            if st["error"] and "resolution_mismatch:1920x1080!=expected:1280x720" in str(st["error"]):
                saw_mismatch = True
            if st["backend"] == "ffmpeg":
                break
            time.sleep(0.02)
        st = s2.status()
        assert st["seq"] == 0
        assert saw_mismatch or (st["fallback_reason"] and "resolution_mismatch:1920x1080!=expected:1280x720" in st["fallback_reason"])
        assert st["backend"] == "ffmpeg"
        assert st["pixel_format"] == "uyvy422"
    finally:
        s2.stop()


def test_swift_format_fallback_and_double_failure_deliver_ffmpeg_uyvy422_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_fake_camera_config(tmp_path / "cameras.json")
    clean_jpg = _make_clean_jpeg(1280, 720, (100, 160, 140))
    clean_file = tmp_path / "clean_ff.jpg"
    clean_file.write_bytes(clean_jpg)

    fake_ffmpeg_py = _write_executable_py(
        tmp_path / "fake_ffmpeg.py",
        f"""
import sys, time
from pathlib import Path
jpg = Path({str(clean_file)!r}).read_bytes()
for _ in range(10):
    try:
        sys.stdout.buffer.write(jpg)
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        break
    time.sleep(0.05)
""",
    )

    real_popen = subprocess.Popen
    ffmpeg_cmds: list[list[str]] = []

    def _intercept_popen(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd and cmd[0] == "ffmpeg":
            ffmpeg_cmds.append(list(cmd))
            return real_popen([str(fake_ffmpeg_py)], *args, **kwargs)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(cameras.subprocess, "Popen", _intercept_popen)
    monkeypatch.setattr(cameras.shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr(cameras, "_resolve_avfoundation_input", lambda cam, cams, timeout: "0:none")

    # 1. avfoundation_format_fallback -> switches on first failure without spinning Swift
    swift_launches_1 = tmp_path / "swift_launches_1.txt"
    fallback_bin = _write_executable_py(
        tmp_path / "fake_swift_fb.py",
        f"""
import sys
from pathlib import Path
p = Path({str(swift_launches_1)!r})
p.write_text(str((int(p.read_text()) if p.exists() else 0) + 1))
sys.stderr.write('ERROR {{"reason":"avfoundation_format_fallback:active=1280x720_yuvs_minDur=0.1"}}\\n')
sys.stderr.flush()
sys.exit(1)
""",
    )
    s1 = SharedCameraStream(
        "innomaker_312",
        backend="avfoundation_swift",
        config_path=cfg_path,
        swift_binary_path=fallback_bin,
    )
    try:
        assert s1.start(wait_first_s=4.0) is True
        f1 = s1.latest_frame()
        assert f1 is not None and f1.jpeg == clean_jpg
        st1 = s1.status()
        assert st1["backend"] == "ffmpeg"
        assert st1["pixel_format"] == "uyvy422"
        assert st1["fps_nominal"] == 10
        assert "avfoundation_format_fallback" in str(st1["fallback_reason"])
        assert int(swift_launches_1.read_text()) == 1
        assert ffmpeg_cmds and "-pixel_format" in ffmpeg_cmds[-1]
        pf_idx = ffmpeg_cmds[-1].index("-pixel_format")
        assert ffmpeg_cmds[-1][pf_idx + 1] == "uyvy422"
    finally:
        s1.stop()

    # 2. Two consecutive generic Swift failures -> switches cleanly to ffmpeg (uyvy422)
    swift_launches_2 = tmp_path / "swift_launches_2.txt"
    crash_bin = _write_executable_py(
        tmp_path / "fake_swift_crash.py",
        f"""
import sys
from pathlib import Path
p = Path({str(swift_launches_2)!r})
p.write_text(str((int(p.read_text()) if p.exists() else 0) + 1))
sys.stderr.write('ERROR {{"reason":"camera_open_failed"}}\\n')
sys.stderr.flush()
sys.exit(1)
""",
    )
    s2 = SharedCameraStream(
        "innomaker_312",
        backend="avfoundation_swift",
        config_path=cfg_path,
        swift_binary_path=crash_bin,
    )
    try:
        assert s2.start(wait_first_s=4.0) is True
        st2 = s2.status()
        assert st2["backend"] == "ffmpeg"
        assert st2["pixel_format"] == "uyvy422"
        assert int(swift_launches_2.read_text()) == 2
        assert st2["fallback_reason"] == "camera_open_failed"
    finally:
        s2.stop()


def test_swift_backend_flip_180_flag_and_stall_watchdog_restart(tmp_path: Path) -> None:
    cfg_path = _write_fake_camera_config(tmp_path / "cameras.json")
    clean_jpg = _make_clean_jpeg(1280, 720)
    clean_file = tmp_path / "clean.jpg"
    clean_file.write_bytes(clean_jpg)
    counter_file = tmp_path / "launches.txt"
    args_file = tmp_path / "args.json"

    stalling_bin = _write_executable_py(
        tmp_path / "fake_stall.py",
        f"""
import json, struct, sys, time
from pathlib import Path

Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
cpath = Path({str(counter_file)!r})
n = int(cpath.read_text()) + 1 if cpath.exists() else 1
cpath.write_text(str(n))
hdr = struct.Struct("<4sIQdddIII")
jpg = Path({str(clean_file)!r}).read_bytes()
now_m = time.monotonic()
sys.stdout.buffer.write(hdr.pack(b"S2CF", 1, 1, now_m - 0.05, now_m, time.time(), 1280, 720, len(jpg)) + jpg)
sys.stdout.buffer.flush()
if n == 1:
    # Stall longer than 1.5s watchdog
    time.sleep(5.0)
else:
    # Keep feeding frames cleanly until stdin EOF
    for seq in range(2, 50):
        time.sleep(0.04)
        nm = time.monotonic()
        try:
            sys.stdout.buffer.write(hdr.pack(b"S2CF", 1, seq, nm - 0.05, nm, time.time(), 1280, 720, len(jpg)) + jpg)
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            break
    sys.stdin.buffer.read()
""",
    )
    s = SharedCameraStream(
        "innomaker_312",
        backend="avfoundation_swift",
        flip_180=True,
        config_path=cfg_path,
        swift_binary_path=stalling_bin,
    )
    try:
        assert s.start(wait_first_s=3.0) is True
        # Wait for stall watchdog (1.5s) to restart and deliver frame >= 3
        f = s.wait_for_fresh_frame(after_seq=2, timeout_s=5.0)
        assert f is not None
        st = s.status()
        assert st["restart_count"] >= 1
        assert "--flip-180" in json.loads(args_file.read_text(encoding="utf-8"))
    finally:
        s.stop()


def test_side_curved_edge_preserves_sharp_seam_veto() -> None:
    y, x = np.indices((720, 1280))
    board = np.where(y > 220 + 12 * ((x - 640) / 640) ** 2, 142, 80).astype(np.uint8)
    optical = cv2.GaussianBlur(board, (0, 0), 2)
    clean = cv2.imencode(".jpg", optical)[1].tobytes()
    assert is_torn_uvc_frame(clean, camera_id="innomaker_312")
    assert not is_torn_uvc_frame(clean, camera_id="innomaker_833")
    for row in (100, 220, 420):
        torn = optical.copy()
        torn[row:, :800] += 64
        jpeg = cv2.imencode(".jpg", torn)[1].tobytes()
        assert is_torn_uvc_frame(jpeg, camera_id="innomaker_833")


def test_tear_detector_distinguishes_optical_and_checkerboard_edges_from_torn_seams() -> None:
    # 1. Clean interior checkerboard rows spanning vertically with quiet outer left/right margins
    # (every horizontal edge has aligned vertical tile edges above and below -> non-torn).
    board = np.full((720, 1280), 95, dtype=np.uint8)
    tile = 96
    for r in range(8):
        for c in range(6):
            y0, y1 = r * tile, min(720, (r + 1) * tile)
            x0, x1 = 352 + c * tile, 352 + (c + 1) * tile
            board[y0:y1, x0:x1] = 195 if (r + c) % 2 == 0 else 55
    clean_board_jpg = cv2.imencode(".jpg", board, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    assert is_torn_uvc_frame(clean_board_jpg) is False
    assert is_torn_uvc_frame(clean_board_jpg, camera_id="innomaker_833") is False

    # 2. Horizontally shifted UVC wrap across a checkerboard row breaks vertical edge alignment -> torn.
    shifted = board.copy()
    shifted[384:, :] = np.roll(shifted[384:, :], 48, axis=1)
    shifted_jpg = cv2.imencode(".jpg", shifted, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    assert is_torn_uvc_frame(shifted_jpg) is True
    assert is_torn_uvc_frame(shifted_jpg, camera_id="innomaker_833") is True

    # 3. Clean smooth optical ramp across a board boundary -> non-torn.
    ramp = np.full((720, 1280), 20, dtype=np.uint8)
    ramp[:, 260:] = 114
    ramp[540, 260:] = 108
    ramp[541, 260:] = 102
    ramp[542, 260:] = 96
    ramp[543:, 260:] = 90
    ramp_jpg = cv2.imencode(".jpg", ramp, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    assert is_torn_uvc_frame(ramp_jpg) is False
    assert is_torn_uvc_frame(ramp_jpg, camera_id="innomaker_833") is False

    # 4. Partial-width (~33%) sharp native 1-row UVC tear -> torn for both default and side view.
    partial_torn = ramp.copy()
    partial_torn[:248, :425] = np.clip(partial_torn[:248, :425].astype(np.int16) + 75, 0, 255).astype(np.uint8)
    partial_torn_jpg = cv2.imencode(".jpg", partial_torn, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    assert is_torn_uvc_frame(partial_torn_jpg) is True
    assert is_torn_uvc_frame(partial_torn_jpg, camera_id="innomaker_833") is True


def test_swift_stream_passes_camera_id_for_side_view_tear_filtering(tmp_path: Path) -> None:
    cfg_path = _write_fake_camera_config(tmp_path / "cameras.json")
    y, x = np.indices((720, 1280))
    board = np.where(y > 220 + 12 * ((x - 640) / 640) ** 2, 142, 80).astype(np.uint8)
    optical = cv2.GaussianBlur(board, (0, 0), 2)
    side_clean = cv2.imencode(".jpg", optical)[1].tobytes()
    side_torn_img = optical.copy()
    side_torn_img[220:, :800] += 64
    side_torn = cv2.imencode(".jpg", side_torn_img)[1].tobytes()

    clean_file = tmp_path / "side_clean.jpg"
    torn_file = tmp_path / "side_torn.jpg"
    clean_file.write_bytes(side_clean)
    torn_file.write_bytes(side_torn)

    fake_bin = _write_executable_py(
        tmp_path / "fake_side_swift.py",
        f"""
import struct, sys, time
from pathlib import Path

hdr = struct.Struct("<4sIQdddIII")
clean = Path({str(clean_file)!r}).read_bytes()
torn = Path({str(torn_file)!r}).read_bytes()
for seq, jpg in ((1, torn), (2, clean), (3, torn), (4, clean)):
    now_m = time.monotonic()
    sys.stdout.buffer.write(hdr.pack(b"S2CF", 1, seq, now_m - 0.02, now_m, time.time(), 1280, 720, len(jpg)) + jpg)
    sys.stdout.buffer.flush()
    time.sleep(0.03)
sys.stdin.buffer.read()
""",
    )
    stream = SharedCameraStream(
        "innomaker_833",
        backend="avfoundation_swift",
        config_path=cfg_path,
        swift_binary_path=fake_bin,
    )
    try:
        assert stream.start(wait_first_s=3.0) is True
        frame = stream.wait_for_fresh_frame(after_seq=1, timeout_s=3.0)
        assert frame is not None
        assert frame.jpeg == side_clean
        st = stream.status()
        assert st["torn_dropped"] >= 1
    finally:
        stream.stop()
