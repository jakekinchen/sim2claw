"""Non-blocking, best-effort USB camera helpers for the SO-101 control stack."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import queue
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_CAMERA_CONFIG = (
    Path(__file__).resolve().parents[3] / "configs" / "studio" / "sync_button_cameras.json"
)
DEFAULT_SWIFT_STREAM_SOURCE = (
    Path(__file__).resolve().parents[3] / "tools" / "macos" / "AVFoundationSharedCameraStream.swift"
)
_SWIFT_FRAME_MAGIC = b"S2CF"
_SWIFT_FRAME_VERSION = 1
_SWIFT_FRAME_HEADER = struct.Struct("<4sIQdddIII")
_SWIFT_MAX_JPEG_BYTES = 16 * 1024 * 1024
_SWIFT_COMPILE_LOCK = threading.Lock()
_INDEX_CACHE_TTL_S = 30.0
_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: dict[str, Any] = {"ts": 0.0, "map": {}}

CAMERA_STREAM_PROFILES: dict[str, dict[str, Any]] = {
    "innomaker_312": {
        "role": "Wrist",
        "backend": "avfoundation_swift",
        "framerate": 30,
        "video_size": "1280x720",
        "pixel_format": "mjpeg",
        "exposure_latency_s": 0.055,
    },
    # The two Innomakers have the same device name. Bind Side by unique ID
    # and request the same compressed USB format as Wrist. Side shares a hub
    # with the overhead camera, where the raw 720p stream can open but stall.
    "innomaker_833": {
        "role": "Side",
        "backend": "avfoundation_swift",
        "framerate": 30,
        "video_size": "1280x720",
        "pixel_format": "mjpeg",
        "exposure_latency_s": 0.075,
    },
    "logitech_overhead": {
        "role": "Overhead",
        "backend": "ffmpeg",
        "framerate": 10,
        "video_size": "1280x720",
        "pixel_format": "nv12",
        "exposure_latency_s": 0.060,
    },
}


def pack_swift_frame_packet(
    *,
    seq: int,
    pts_s: float,
    host_mono_s: float,
    wall_s: float,
    width: int,
    height: int,
    jpeg: bytes,
) -> bytes:
    """Pack one length-prefixed frame packet matching AVFoundationSharedCameraStream.swift."""
    payload = bytes(jpeg)
    header = _SWIFT_FRAME_HEADER.pack(
        _SWIFT_FRAME_MAGIC,
        _SWIFT_FRAME_VERSION,
        int(seq),
        float(pts_s),
        float(host_mono_s),
        float(wall_s),
        int(width),
        int(height),
        len(payload),
    )
    return header + payload


def _parse_swift_frame_packets(
    buf: bytearray,
) -> list[tuple[int, float, float, float, int, int, bytes]]:
    """Consume all complete S2CF binary frame packets from ``buf``; raise ValueError on corruption."""
    packets: list[tuple[int, float, float, float, int, int, bytes]] = []
    hdr_size = _SWIFT_FRAME_HEADER.size
    while len(buf) >= hdr_size:
        magic, version, seq, pts_s, host_mono_s, wall_s, width, height, jpeg_len = (
            _SWIFT_FRAME_HEADER.unpack_from(buf, 0)
        )
        if magic != _SWIFT_FRAME_MAGIC or version != _SWIFT_FRAME_VERSION:
            raise ValueError(f"swift_frame_bad_header:magic={magic!r},version={version}")
        if not (16 <= width <= 7680 and 16 <= height <= 4320):
            raise ValueError(f"swift_frame_bad_dimensions:{width}x{height}")
        if jpeg_len < 4 or jpeg_len > _SWIFT_MAX_JPEG_BYTES:
            raise ValueError(f"swift_frame_bad_jpeg_len:{jpeg_len}")
        total = hdr_size + jpeg_len
        if len(buf) < total:
            break
        jpg = bytes(buf[hdr_size:total])
        del buf[:total]
        if not (jpg.startswith(b"\xff\xd8") and jpg.endswith(b"\xff\xd9")):
            raise ValueError("swift_frame_invalid_jpeg_markers")
        packets.append((int(seq), float(pts_s), float(host_mono_s), float(wall_s), int(width), int(height), jpg))
    return packets


def _default_swift_cache_dir() -> Path:
    env_dir = os.environ.get("SIM2CLAW_CACHE_DIR", "").strip()
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / "Library" / "Caches" / "sim2claw")
    return base / "bin"


def _ensure_swift_stream_binary(
    source_path: Path | str | None = None,
    binary_path: Path | str | None = None,
    *,
    compiler_path: str = "/usr/bin/swiftc",
) -> Path:
    """Return an up-to-date compiled binary for AVFoundationSharedCameraStream.swift."""
    if binary_path is not None:
        explicit = Path(binary_path)
        if explicit.is_file() and os.access(explicit, os.X_OK):
            return explicit
        raise RuntimeError(f"swift_stream_binary_not_executable:{explicit}")

    src = Path(source_path) if source_path is not None else DEFAULT_SWIFT_STREAM_SOURCE
    if not src.is_file():
        raise RuntimeError(f"swift_stream_source_missing:{src}")

    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    cache_dir = _default_swift_cache_dir()
    target = cache_dir / f"avfoundation_shared_camera_stream_{digest}"
    if target.is_file() and os.access(target, os.X_OK):
        return target

    compiler = shutil.which(compiler_path) or (compiler_path if Path(compiler_path).is_file() else None)
    if not compiler:
        raise RuntimeError("swiftc_not_found")

    with _SWIFT_COMPILE_LOCK:
        if target.is_file() and os.access(target, os.X_OK):
            return target
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_out = cache_dir / f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            proc = subprocess.run(
                [str(compiler), "-O", str(src), "-o", str(tmp_out)],
                capture_output=True,
                text=True,
                timeout=60.0,
                check=False,
            )
            if proc.returncode != 0 or not tmp_out.is_file():
                err = (proc.stderr or proc.stdout or "").strip().splitlines()
                tail = err[-1] if err else f"rc={proc.returncode}"
                raise RuntimeError(f"swift_stream_compile_failed:{tail}")
            os.chmod(tmp_out, 0o755)
            os.replace(tmp_out, target)
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass
    return target


def camera_role_label(camera_id: str) -> str:
    """Return human-facing camera role label ('Overhead', 'Wrist', 'Side', or camera_id)."""
    prof = CAMERA_STREAM_PROFILES.get(str(camera_id))
    if prof and prof.get("role"):
        return str(prof["role"])
    return str(camera_id)


def _has_tear_candidate(gray_quarter: np.ndarray) -> bool:
    """Fast 1/4-res screen for near-threshold seams needing native confirmation."""
    diff = np.diff(gray_quarter.astype(np.float32), axis=0)
    magnitude = np.abs(diff)
    rows = magnitude.mean(axis=1)
    threshold = max(12.0, 4.0 * max(float(np.median(rows)), 0.5))
    for y in np.flatnonzero(rows > threshold):
        if (magnitude[y] > 18.0).mean() > 0.25:
            return True
    return False


def _is_checkerboard_row_jump(row_diff: np.ndarray, edge: np.ndarray) -> bool:
    """Return True when a horizontal jump matches an alternating board edge with quiet margins."""
    margin = max(1, len(edge) // 4)
    if min(edge[:margin].mean(), edge[-margin:].mean()) < 0.08:
        width = max(4, len(edge) // 32)
        kernel = np.ones(width, dtype=np.int32)
        up = np.convolve(row_diff > 18, kernel, mode="valid") >= width * 0.8
        down = np.convolve(row_diff < -18, kernel, mode="valid") >= width * 0.8
        signs = up[up | down]
        if np.count_nonzero(signs[1:] != signs[:-1]) >= 3:
            return True
    return False


def _has_native_single_row_tear(
    rows_quarter: np.ndarray,
    mag_quarter: np.ndarray,
    full_gray: np.ndarray,
) -> bool:
    """Confirm sharp native 1-row UVC tears near the 1/4-res column-fraction boundary."""
    cand_thresh = max(12.0, 4.0 * max(float(np.median(rows_quarter)), 0.5))
    cand_ys = [
        int(y)
        for y in np.flatnonzero(rows_quarter > cand_thresh)
        if (mag_quarter[y] > 18.0).mean() > 0.25
    ]
    if not cand_ys:
        return False
    ndiff = np.diff(full_gray.astype(np.int16), axis=0)
    nmag = np.abs(ndiff)
    nrows = nmag.mean(axis=1)
    nmed = max(float(np.median(nrows)), 0.5)
    for q_y in cand_ys:
        y0 = max(0, 4 * q_y - 2)
        y1 = min(len(nrows), 4 * q_y + 8)
        if y1 <= y0:
            continue
        ny = y0 + int(np.argmax(nrows[y0:y1]))
        if nrows[ny] >= 14.0 and (nrows[ny] / nmed) >= 6.0:
            edge = nmag[ny] > 18
            if edge.mean() >= 0.22:
                adj_max = max(
                    float(nrows[ny - 1]) if ny > 0 else 0.0,
                    float(nrows[ny + 1]) if ny + 1 < len(nrows) else 0.0,
                )
                is_single_row_impulse = nrows[ny] >= 3.0 * max(adj_max, 0.5)
                is_checker = _is_checkerboard_row_jump(ndiff[ny], edge)
                if is_single_row_impulse and is_checker:
                    # On a true (even synthetic razor-sharp) checkerboard row, vertical
                    # tile edges stay aligned above and below the row (~1.0); a horizontally
                    # shifted UVC tear breaks vertical edge alignment (~0.14 on s920).
                    a_prof = np.abs(np.diff(full_gray[max(0, ny - 3) : ny].mean(axis=0).astype(np.float64)))
                    b_prof = np.abs(np.diff(full_gray[ny + 1 : min(full_gray.shape[0], ny + 4)].mean(axis=0).astype(np.float64)))
                    if a_prof.std() > 1e-6 and b_prof.std() > 1e-6:
                        corr = float(np.corrcoef(a_prof, b_prof)[0, 1])
                        if corr >= 0.70:
                            continue
                margin = max(1, len(edge) // 4)
                full_width_jump = min(float(edge[:margin].mean()), float(edge[-margin:].mean())) >= 0.08
                if is_single_row_impulse or (full_width_jump and not is_checker):
                    return True
    return False


def _has_horizontal_tear(
    gray_quarter: np.ndarray,
    *,
    full_gray: np.ndarray | None = None,
    side_view: bool = False,
) -> bool:
    """Use the same seam test on JPEG previews and decoded wrist frames."""
    diff = np.diff(gray_quarter.astype(np.float32), axis=0)
    magnitude = np.abs(diff)
    rows = magnitude.mean(axis=1)
    threshold = max(15.0, 4.5 * max(float(np.median(rows)), 0.5))
    for y in np.flatnonzero(rows > threshold):
        edge = magnitude[y] > 18.0
        if edge.mean() <= 0.35:
            continue
        # In close-up the soft lower pad boundary spans the board edge.
        # Exclude a broad optical ramp only when no native row contains
        # a significant jump, including the adjacent JPEG sampling rows.
        if full_gray is not None and 2 <= y < len(rows) - 2:
            band = full_gray[4 * y - 2 : 4 * y + 8].astype(np.int16)
            steps = np.abs(np.diff(band, axis=0))
            if (
                steps.mean(axis=1).max() < 8
                and (steps > 18).mean(axis=1).max() < 0.06
                and (steps > 10).mean(axis=1).max() < 0.25
                and steps.mean(axis=1).max() < 0.42 * rows[y]
            ):
                continue
            # Oblique side view: curved board edges span several scanlines.
            # Require diffuse contrast in native pixels, keeping any sharp
            # seam or adjacent strong jump. The native tear check still runs.
            if side_view and steps.mean(axis=1).max() < 14 and (steps > 18).mean(axis=1).max() < 0.22:
                concentrated = (steps > 18) & (2 * steps > steps.sum(axis=0))
                if concentrated.mean(axis=1).max() < 0.12:
                    continue
        # A board row near horizontal can produce a stronger peak than a
        # real seam. Look for several sustained *opposite* contrast changes
        # and a quiet outer quarter. Keep full-width and one-way jumps.
        margin = max(1, len(edge) // 4)
        if min(edge[:margin].mean(), edge[-margin:].mean()) < 0.08:
            width = max(4, len(edge) // 32)
            kernel = np.ones(width, dtype=np.int32)
            up = np.convolve(diff[y] > 18, kernel, mode="valid") >= width * 0.8
            down = np.convolve(diff[y] < -18, kernel, mode="valid") >= width * 0.8
            signs = up[up | down]
            changes = np.count_nonzero(signs[1:] != signs[:-1])
            if changes >= 3:
                continue
            # A partly covered checker row can leave three alternating
            # runs. Sampling every fourth row makes a smooth optical edge
            # look instantaneous. Confirm at native resolution. One-way
            # jumps, full-width seams and other suspect rows still veto.
            if changes == 2 and full_gray is not None:
                strip = full_gray[4 * y : 4 * y + 5].astype(np.int16)
                steps = np.abs(np.diff(strip, axis=0))
                if steps.mean(axis=1).max() < 9 and (steps > 18).mean(axis=1).max() < 0.2:
                    continue
        return True
    if full_gray is not None and _has_native_single_row_tear(rows, magnitude, full_gray):
        return True
    return False


def is_torn_uvc_frame(jpeg: bytes, *, camera_id: str | None = None) -> bool:
    """Fast (~0.3 ms) detector for vertically wrapped / torn UVC frames.

    Decodes at 1/4 grayscale resolution and flags frames that have a sharp full-width
    horizontal seam (mean row diff > 15, peak/median > 4.5, and > 35% of columns jumping > 18),
    confirming near-threshold candidates against native 1-row discontinuities.
    """
    if not jpeg:
        return False
    try:
        g = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if g is None or g.ndim != 2 or g.shape[0] < 60:
            return False
        if not _has_horizontal_tear(g) and not _has_tear_candidate(g):
            return False
        # A reduced JPEG row averages four native rows. Resolve suspected
        # checkerboard edges and near-threshold seams at native resolution.
        native = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if native is None or native.shape != (4 * g.shape[0], 4 * g.shape[1]):
            return True
        side = camera_id == "innomaker_833"
        return _has_horizontal_tear(g, full_gray=native, side_view=side) or _has_horizontal_tear(
            native[::4, ::4], full_gray=native, side_view=side
        )
    except Exception:
        return False


def _parse_video_size(video_size: str) -> tuple[int, int]:
    parts = str(video_size).lower().split("x")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    return 1280, 720


@dataclass(frozen=True)
class CameraFrame:
    """One timestamped JPEG frame emitted by a :class:`SharedCameraStream`."""

    camera_id: str
    seq: int
    t_recv_mono: float
    t_exposure_mono: float
    t_wall: float
    jpeg: bytes
    width: int = 1280
    height: int = 720

    def decode_bgr(self) -> np.ndarray | None:
        """Decode JPEG payload to an OpenCV BGR image (returns None on invalid data)."""
        if not self.jpeg:
            return None
        try:
            buf = np.frombuffer(self.jpeg, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return None
            return img
        except Exception:
            return None

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "seq": self.seq,
            "t_recv_mono": round(self.t_recv_mono, 6),
            "t_exposure_mono": round(self.t_exposure_mono, 6),
            "t_wall": round(self.t_wall, 6),
            "width": self.width,
            "height": self.height,
            "bytes": len(self.jpeg),
        }


class SharedStreamRecorder:
    """Synchronized MP4 + per-frame JSONL recorder attached to a :class:`SharedCameraStream`.

    Consumes the exact same :class:`CameraFrame` objects seen by live preview and controllers
    without opening a second capture handle on the USB camera.
    """

    def __init__(
        self,
        stream: SharedCameraStream,
        out_mp4: Path | str,
        *,
        frames_jsonl: Path | str | None = None,
        arm: Any | None = None,
        fps: float | None = None,
        encode_mp4: bool = True,
    ) -> None:
        self._stream = stream
        self.camera_id = stream.camera_id
        self.out_mp4 = Path(out_mp4)
        self.frames_jsonl = (
            Path(frames_jsonl)
            if frames_jsonl is not None
            else self.out_mp4.with_name(f"{self.out_mp4.stem}_frames.jsonl")
        )
        self._arm = arm
        self._fps = float(fps if fps is not None else stream.fps_nominal)
        self._encode_mp4 = bool(encode_mp4)
        queue_depth = max(300, int(round(max(1.0, self._fps) * 30.0)))
        self._q: queue.Queue[CameraFrame | None] = queue.Queue(maxsize=queue_depth)
        self._stop_requested = threading.Event()
        self._stopped = False
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._frame_count = 0
        self._dropped_count = 0
        self._first_seq: int | None = None
        self._last_seq: int | None = None
        self._first_t_wall: float | None = None
        self._last_t_wall: float | None = None
        self._encode_error: str | None = None

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_requested.is_set()

    def start(self) -> bool:
        if self._thread is not None:
            return True
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.frames_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if self._encode_mp4 and shutil.which("ffmpeg"):
            fps_str = f"{max(1.0, self._fps):.2f}"
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "mjpeg",
                "-framerate",
                fps_str,
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-y",
                str(self.out_mp4),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as exc:
                self._proc = None
                self._encode_error = str(exc)

        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"rec-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        self._stream._add_recorder(self)
        return True

    def on_frame(self, frame: CameraFrame) -> None:
        if self._stop_requested.is_set():
            return
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            with self._lock:
                self._dropped_count += 1

    def _match_arm_pose(self, t_exposure_mono: float) -> tuple[dict[str, float] | None, float | None]:
        arm = self._arm
        if arm is None:
            return None, None
        try:
            if hasattr(arm, "pose_at") and callable(arm.pose_at):
                res = arm.pose_at(t_exposure_mono, max_skew_s=0.35, allow_live_read=False)
                if isinstance(res, Mapping) and res.get("ok") and isinstance(res.get("positions"), Mapping):
                    pos = {str(k): round(float(v), 3) for k, v in res["positions"].items()}
                    skew = res.get("skew_ms")
                    return pos, float(skew) if skew is not None else None
        except Exception:
            pass
        return None, None

    def _writer_loop(self) -> None:
        rec_idx = 0
        with self.frames_jsonl.open("w", encoding="utf-8") as fh:
            while True:
                item = self._q.get()
                if item is None:
                    break
                arm_pos, arm_skew_ms = self._match_arm_pose(item.t_exposure_mono)
                row = {
                    "rec_idx": rec_idx,
                    "camera_id": item.camera_id,
                    "seq": item.seq,
                    "t_exposure_mono": round(item.t_exposure_mono, 6),
                    "t_recv_mono": round(item.t_recv_mono, 6),
                    "t_wall": round(item.t_wall, 6),
                    "bytes": len(item.jpeg),
                    "arm_positions": arm_pos,
                    "arm_skew_ms": arm_skew_ms,
                }
                fh.write(json.dumps(row) + "\n")
                rec_idx += 1
                with self._lock:
                    self._frame_count = rec_idx
                    if self._first_seq is None:
                        self._first_seq = item.seq
                        self._first_t_wall = item.t_wall
                    self._last_seq = item.seq
                    self._last_t_wall = item.t_wall

                proc = self._proc
                if proc is not None and proc.stdin is not None and proc.poll() is None:
                    try:
                        proc.stdin.write(item.jpeg)
                    except (BrokenPipeError, OSError) as exc:
                        self._encode_error = str(exc)
                        self._proc = None
            fh.flush()

    def stop(self, timeout_s: float = 8.0) -> dict[str, Any]:
        with self._lock:
            if self._stopped:
                return self.summary()
            self._stopped = True
        self._stop_requested.set()
        self._stream._remove_recorder(self)
        try:
            self._q.put(None, timeout=1.0)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(None)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, float(timeout_s)))

        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=max(1.0, float(timeout_s)))
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        mp4_ok = self.out_mp4.exists() and self.out_mp4.stat().st_size > 0
        jsonl_ok = self.frames_jsonl.exists() and self.frames_jsonl.stat().st_size > 0
        with self._lock:
            return {
                "ok": bool(self._frame_count > 0 and (mp4_ok or not self._encode_mp4)),
                "camera_id": self.camera_id,
                "video_path": str(self.out_mp4) if mp4_ok else None,
                "frames_path": str(self.frames_jsonl) if jsonl_ok else None,
                "frame_count": self._frame_count,
                "dropped_count": self._dropped_count,
                "first_seq": self._first_seq,
                "last_seq": self._last_seq,
                "first_t_wall": self._first_t_wall,
                "last_t_wall": self._last_t_wall,
                "encode_error": self._encode_error,
            }

    def __enter__(self) -> SharedStreamRecorder:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()


class SharedCameraStream:
    """Single persistent, low-latency camera stream shared by UI preview, controllers, and recorders.

    Spawns at most ONE ``ffmpeg`` AVFoundation reader per camera_id (using ``stderr=DEVNULL``,
    ``bufsize=0``, raw ``os.read()``, and camera-specific tear-free pixel formats) and fans out
    the identical timestamped :class:`CameraFrame` objects to every consumer.

    Pass ``manual_push=True`` in offline tests to inject frames via :meth:`push_frame` without
    touching hardware or spawning ``ffmpeg``.
    """

    def __init__(
        self,
        camera_id: str,
        *,
        video_size: str | None = None,
        framerate: int | None = None,
        pixel_format: str | None = None,
        exposure_latency_s: float | None = None,
        flip_180: bool = False,
        config_path: Path | str | None = None,
        manual_push: bool = False,
        reject_torn_frames: bool | None = None,
        backend: str | None = None,
        swift_source_path: Path | str | None = None,
        swift_binary_path: Path | str | None = None,
        jpeg_quality: float = 0.85,
    ) -> None:
        self.camera_id = str(camera_id)
        prof = CAMERA_STREAM_PROFILES.get(self.camera_id, {})
        self.role = str(prof.get("role") or self.camera_id)
        self.video_size = str(video_size or prof.get("video_size", "1280x720"))
        self.width, self.height = _parse_video_size(self.video_size)
        self.fps_nominal = int(framerate if framerate is not None else prof.get("framerate", 15))
        self.pixel_format = str(pixel_format or prof.get("pixel_format", "nv12"))
        self.exposure_latency_s = float(
            exposure_latency_s if exposure_latency_s is not None else prof.get("exposure_latency_s", 0.065)
        )
        if backend is not None:
            self.backend = str(backend)
        elif pixel_format is not None and str(pixel_format).lower() != "mjpeg":
            self.backend = "ffmpeg"
        else:
            prof_backend = str(prof.get("backend", "ffmpeg"))
            self.backend = (
                prof_backend
                if (prof_backend != "avfoundation_swift" or sys.platform == "darwin")
                else "ffmpeg"
            )
        self.flip_180 = bool(flip_180)
        self._config_path = config_path
        self._swift_source_path = swift_source_path
        self._swift_binary_path = swift_binary_path
        self._jpeg_quality = max(0.1, min(1.0, float(jpeg_quality)))
        self._manual_push = bool(manual_push)
        self._reject_torn_frames = (
            bool(reject_torn_frames)
            if reject_torn_frames is not None
            else (self.camera_id.startswith("innomaker_") and not self._manual_push)
        )
        self._torn_dropped = 0
        self._duplicate_dropped = 0
        self._invalid_timestamp_dropped = 0
        self._backend_drops = 0
        self._restart_count = 0
        self._backend_config: dict[str, Any] | None = None
        self._backend_error: str | None = None
        self._fallback_reason: str | None = None

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._latest: CameraFrame | None = None
        self._seq = 0
        self._recent_ts: deque[float] = deque(maxlen=max(30, int(self.fps_nominal * 3)))
        self._recorders: list[SharedStreamRecorder] = []
        self._last_error: str | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _add_recorder(self, recorder: SharedStreamRecorder) -> None:
        with self._lock:
            if recorder not in self._recorders:
                self._recorders.append(recorder)

    def _remove_recorder(self, recorder: SharedStreamRecorder) -> None:
        with self._lock:
            if recorder in self._recorders:
                self._recorders.remove(recorder)

    def push_frame(
        self,
        jpeg: bytes,
        *,
        t_recv_mono: float | None = None,
        t_exposure_mono: float | None = None,
        t_wall: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> CameraFrame:
        """Publish one timestamped JPEG frame to all consumers (also used in offline tests)."""
        now_mono = float(t_recv_mono) if t_recv_mono is not None else time.monotonic()
        exp_mono = (
            float(t_exposure_mono)
            if t_exposure_mono is not None
            else (now_mono - self.exposure_latency_s)
        )
        wall = float(t_wall) if t_wall is not None else (time.time() - self.exposure_latency_s)
        with self._cond:
            self._seq += 1
            frame = CameraFrame(
                camera_id=self.camera_id,
                seq=self._seq,
                t_recv_mono=now_mono,
                t_exposure_mono=exp_mono,
                t_wall=wall,
                jpeg=bytes(jpeg),
                width=int(width or self.width),
                height=int(height or self.height),
            )
            self._latest = frame
            self._recent_ts.append(now_mono)
            self._last_error = None
            recorders = list(self._recorders)
            self._cond.notify_all()
        for rec in recorders:
            rec.on_frame(frame)
        return frame

    def start(self, *, wait_first_s: float = 0.0) -> bool:
        """Start the single persistent capture stream (idempotent)."""
        with self._lock:
            if self._running:
                already = True
            else:
                self._stop_event.clear()
                self._running = True
                already = False
                if not self._manual_push:
                    self._thread = threading.Thread(
                        target=self._capture_loop,
                        name=f"cam-stream-{self.camera_id}",
                        daemon=True,
                    )
                    self._thread.start()
        if wait_first_s > 0.0 and not already:
            return self.wait_for_fresh_frame(after_seq=0, timeout_s=wait_first_s) is not None
        return True

    @staticmethod
    def _terminate_proc(
        proc: subprocess.Popen[bytes],
        *,
        graceful: bool,
        close_pipes: bool = True,
    ) -> None:
        if graceful:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                    proc.stdin = None
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
        if close_pipes:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def stop(self) -> None:
        """Stop capture stream and finalize any attached recorders."""
        self._stop_event.set()
        with self._cond:
            self._running = False
            proc = self._proc
            self._proc = None
            backend = self.backend
            recorders = list(self._recorders)
            self._cond.notify_all()
        if proc is not None:
            self._terminate_proc(
                proc,
                graceful=(backend == "avfoundation_swift"),
                close_pipes=False,
            )
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        for rec in recorders:
            try:
                rec.stop()
            except Exception:
                pass

    def _build_ffmpeg_cmd(self, input_spec: str) -> list[str]:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-f",
            "avfoundation",
            "-framerate",
            str(self.fps_nominal),
            "-video_size",
            self.video_size,
            "-pixel_format",
            self.pixel_format,
            "-i",
            input_spec,
            "-fps_mode",
            "passthrough",
        ]
        if self.flip_180:
            cmd.extend(["-vf", "hflip,vflip"])
        cmd.extend(["-f", "mjpeg", "-q:v", "4", "-flush_packets", "1", "pipe:1"])
        return cmd

    def _build_swift_cmd(self, binary_path: Path, unique_id: str) -> list[str]:
        wire_mode = "mjpeg" if self.pixel_format.lower() == "mjpeg" else "any"
        cmd = [
            str(binary_path),
            "--unique-id",
            str(unique_id),
            "--width",
            str(self.width),
            "--height",
            str(self.height),
            "--fps",
            str(self.fps_nominal),
            "--wire-mode",
            wire_mode,
            "--quality",
            f"{self._jpeg_quality:.2f}",
        ]
        if self.flip_180:
            cmd.append("--flip-180")
        return cmd

    def _consume_swift_stderr(self, pipe: Any) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                tag, _, rest = line.partition(" ")
                payload: dict[str, Any] | None = None
                if rest.startswith("{"):
                    try:
                        parsed = json.loads(rest)
                        if isinstance(parsed, dict):
                            payload = parsed
                    except Exception:
                        payload = None
                if tag == "READY" and payload is not None:
                    with self._lock:
                        self._backend_config = dict(payload)
                elif tag == "DROP" and payload is not None:
                    with self._lock:
                        try:
                            self._backend_drops = max(self._backend_drops, int(payload.get("avf_drops", 0)))
                        except Exception:
                            self._backend_drops += 1
                elif tag == "ERROR":
                    reason = str(payload.get("reason") if payload else rest or "swift_backend_error")
                    with self._lock:
                        self._backend_error = reason
                        self._last_error = reason
                elif tag == "STOPPED" and payload is not None:
                    with self._lock:
                        try:
                            self._backend_drops = max(self._backend_drops, int(payload.get("avf_drops", 0)))
                        except Exception:
                            pass
                        if payload.get("fatal_error"):
                            self._backend_error = str(payload["fatal_error"])
        except Exception:
            pass

    def _run_swift_capture_once(
        self,
        cam: Mapping[str, Any],
        *,
        stall_timeout_s: float,
        startup_timeout_s: float,
    ) -> tuple[bool, bool]:
        """Run one AVFoundationSharedCameraStream subprocess lifecycle.

        Returns ``(got_any, fatal_stop)``.
        """
        unique_id = str(cam.get("unique_id", "")).strip()
        if not unique_id:
            with self._lock:
                self._last_error = f"missing_unique_id:{self.camera_id}"
            return False, False

        binary_path = _ensure_swift_stream_binary(
            self._swift_source_path,
            self._swift_binary_path,
        )
        cmd = self._build_swift_cmd(binary_path, unique_id)
        with self._lock:
            self._backend_error = None
            self._backend_config = None
            self._last_error = None

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        with self._lock:
            self._proc = proc

        stderr_thread: threading.Thread | None = None
        if proc.stderr is not None:
            stderr_thread = threading.Thread(
                target=self._consume_swift_stderr,
                args=(proc.stderr,),
                name=f"cam-stderr-{self.camera_id}",
                daemon=True,
            )
            stderr_thread.start()

        got_any = False
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            buf = bytearray()
            last_data_mono = time.monotonic()
            last_pts_s: float | None = None

            while not self._stop_event.is_set():
                try:
                    ready, _, _ = select.select([fd], [], [], 0.5)
                except (OSError, ValueError):
                    break
                if not ready:
                    limit = stall_timeout_s if got_any else startup_timeout_s
                    if time.monotonic() - last_data_mono > limit:
                        with self._lock:
                            self._last_error = "stream_stalled_restarting" if got_any else "stream_startup_timeout"
                        break
                    continue
                try:
                    chunk = os.read(fd, 131072)
                except OSError:
                    break
                if not chunk:
                    break
                last_data_mono = time.monotonic()
                buf.extend(chunk)
                try:
                    packets = _parse_swift_frame_packets(buf)
                except ValueError as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    break

                for _src_seq, pts_s, _host_mono_s, _wall_s, width, height, jpg in packets:
                    if width != self.width or height != self.height:
                        with self._lock:
                            self._last_error = f"resolution_mismatch:{width}x{height}!=expected:{self.width}x{self.height}"
                        return got_any, False
                    # Both clocks use mach_absolute_time. Arrival time cannot
                    # establish freshness for buffered frames after a stall.
                    t_recv = time.monotonic()
                    if not math.isfinite(pts_s) or not 0.0 <= t_recv - pts_s <= 0.5:
                        with self._lock:
                            self._invalid_timestamp_dropped += 1
                        continue
                    if last_pts_s is not None and pts_s <= last_pts_s + 1e-6:
                        with self._lock:
                            self._duplicate_dropped += 1
                        continue
                    last_pts_s = pts_s
                    got_any = True
                    if self._reject_torn_frames and is_torn_uvc_frame(jpg, camera_id=self.camera_id):
                        with self._lock:
                            self._torn_dropped += 1
                        continue
                    t_exp = pts_s
                    t_wall_frame = time.time() - max(0.0, t_recv - t_exp)
                    self.push_frame(
                        jpg,
                        t_recv_mono=t_recv,
                        t_exposure_mono=t_exp,
                        t_wall=t_wall_frame,
                        width=width,
                        height=height,
                    )
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            self._terminate_proc(proc, graceful=True)
            if stderr_thread is not None and stderr_thread.is_alive():
                stderr_thread.join(timeout=1.0)
            if not got_any and not self._stop_event.is_set():
                with self._lock:
                    if self._backend_error:
                        self._last_error = self._backend_error
                    elif not self._last_error:
                        self._last_error = "stream_no_frames"
        return got_any, False

    def _fallback_to_ffmpeg(self, *, reason: str) -> None:
        with self._lock:
            self.backend = "ffmpeg"
            self.pixel_format = "uyvy422"
            if self.camera_id.startswith("innomaker_"):
                if self.fps_nominal > 10:
                    self.fps_nominal = 10
                self.exposure_latency_s = 0.075
            self._fallback_reason = reason
            self._backend_error = reason
            self._last_error = reason

    def _capture_loop(self) -> None:
        backoff = 0.2
        launch_count = 0
        swift_consecutive_failures = 0
        stall_timeout_s = 1.5
        startup_timeout_s = 6.0
        while not self._stop_event.is_set():
            proc: subprocess.Popen[bytes] | None = None
            try:
                cams = list_cameras(self._config_path)
                cam = next((c for c in cams if c["id"] == self.camera_id), None)
                if cam is None:
                    with self._lock:
                        self._last_error = f"unknown_camera:{self.camera_id}"
                    self._stop_event.wait(backoff)
                    backoff = min(2.0, backoff * 1.5)
                    continue

                if self.backend == "avfoundation_swift":
                    if launch_count > 0:
                        with self._lock:
                            self._restart_count += 1
                    launch_count += 1
                    got_any, fatal_stop = self._run_swift_capture_once(
                        cam,
                        stall_timeout_s=stall_timeout_s,
                        startup_timeout_s=startup_timeout_s,
                    )
                    if got_any:
                        backoff = 0.2
                        swift_consecutive_failures = 0
                    elif not self._stop_event.is_set():
                        swift_consecutive_failures += 1
                        with self._lock:
                            err_reason = str(self._backend_error or self._last_error or "")
                        if "avfoundation_format_fallback" in err_reason or swift_consecutive_failures >= 2:
                            self._fallback_to_ffmpeg(reason=err_reason or "swift_backend_failed")
                            backoff = 0.2
                            continue
                    if fatal_stop:
                        break
                else:
                    if not shutil.which("ffmpeg"):
                        with self._lock:
                            self._last_error = "ffmpeg_not_found"
                        break
                    clear_index_cache()
                    input_spec = _resolve_avfoundation_input(cam, cams, 2.0)
                    if input_spec is None:
                        with self._lock:
                            self._last_error = f"camera_not_connected:{self.camera_id}"
                        self._stop_event.wait(backoff)
                        backoff = min(2.0, backoff * 1.5)
                        continue

                    if launch_count > 0:
                        with self._lock:
                            self._restart_count += 1
                    launch_count += 1
                    cmd = self._build_ffmpeg_cmd(input_spec)
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                    )
                    with self._lock:
                        self._proc = proc
                        self._last_error = None

                    assert proc.stdout is not None
                    fd = proc.stdout.fileno()
                    buf = bytearray()
                    got_any = False
                    last_data_mono = time.monotonic()
                    while not self._stop_event.is_set():
                        try:
                            ready, _, _ = select.select([fd], [], [], 0.5)
                        except (OSError, ValueError):
                            break
                        if not ready:
                            limit = stall_timeout_s if got_any else startup_timeout_s
                            if time.monotonic() - last_data_mono > limit:
                                with self._lock:
                                    self._last_error = "stream_stalled_restarting" if got_any else "stream_startup_timeout"
                                break
                            continue
                        try:
                            chunk = os.read(fd, 65536)
                        except OSError:
                            break
                        if not chunk:
                            break
                        last_data_mono = time.monotonic()
                        t_recv = time.monotonic()
                        t_wall = time.time() - self.exposure_latency_s
                        buf.extend(chunk)
                        while True:
                            s = buf.find(b"\xff\xd8")
                            if s < 0:
                                buf.clear()
                                break
                            if s > 0:
                                del buf[:s]
                            e = buf.find(b"\xff\xd9", 2)
                            if e < 0:
                                break
                            jpg = bytes(buf[: e + 2])
                            del buf[: e + 2]
                            got_any = True
                            backoff = 0.2
                            if self._reject_torn_frames and is_torn_uvc_frame(jpg, camera_id=self.camera_id):
                                with self._lock:
                                    self._torn_dropped += 1
                                continue
                            self.push_frame(
                                jpg,
                                t_recv_mono=t_recv,
                                t_exposure_mono=t_recv - self.exposure_latency_s,
                                t_wall=t_wall,
                            )
                    if not got_any and not self._stop_event.is_set():
                        with self._lock:
                            self._last_error = "stream_no_frames"
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                    is_swift = self.backend == "avfoundation_swift"
                if is_swift and not self._stop_event.is_set():
                    swift_consecutive_failures += 1
                    if "avfoundation_format_fallback" in str(exc) or swift_consecutive_failures >= 2:
                        self._fallback_to_ffmpeg(reason=str(exc))
                        backoff = 0.2
                        continue
            finally:
                with self._lock:
                    if self._proc is proc and proc is not None:
                        self._proc = None
                if proc is not None:
                    self._terminate_proc(proc, graceful=False)

            if not self._stop_event.is_set():
                self._stop_event.wait(backoff)
                backoff = min(2.0, backoff * 1.5)

        with self._cond:
            self._running = False
            self._cond.notify_all()

    def latest_frame(self, *, max_age_s: float | None = None) -> CameraFrame | None:
        """Return the latest frame (or None if none yet or older than ``max_age_s``)."""
        with self._lock:
            frame = self._latest
        if frame is None:
            return None
        if max_age_s is not None and (time.monotonic() - frame.t_recv_mono) > float(max_age_s):
            return None
        return frame

    def wait_for_fresh_frame(
        self,
        after_mono: float | None = None,
        *,
        after_seq: int | None = None,
        timeout_s: float = 3.0,
    ) -> CameraFrame | None:
        """Block until a frame arrives with ``t_exposure_mono >= after_mono`` and ``seq > after_seq``."""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._cond:
            while True:
                f = self._latest
                if f is not None:
                    mono_ok = after_mono is None or f.t_exposure_mono >= float(after_mono)
                    seq_ok = after_seq is None or f.seq > int(after_seq)
                    if mono_ok and seq_ok:
                        return f
                rem = deadline - time.monotonic()
                if rem <= 0.0 or (self._stop_event.is_set() and not self._manual_push):
                    return None
                self._cond.wait(timeout=rem)

    def start_recording(
        self,
        out_mp4: Path | str,
        *,
        frames_jsonl: Path | str | None = None,
        arm: Any | None = None,
        fps: float | None = None,
        encode_mp4: bool = True,
    ) -> SharedStreamRecorder:
        """Attach a synchronized recorder to this shared stream (no second camera handle)."""
        rec = SharedStreamRecorder(
            self,
            out_mp4,
            frames_jsonl=frames_jsonl,
            arm=arm,
            fps=fps,
            encode_mp4=encode_mp4,
        )
        rec.start()
        return rec

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            f = self._latest
            ts = list(self._recent_ts)
            rec_count = len(self._recorders)
            running = self._running
            err = self._last_error
            backend = self.backend
            pixel_format = self.pixel_format
            fps_nominal = self.fps_nominal
            exposure_latency_s = self.exposure_latency_s
            torn_dropped = self._torn_dropped
            dup_dropped = self._duplicate_dropped
            bad_timestamp = self._invalid_timestamp_dropped
            backend_drops = self._backend_drops
            restart_count = self._restart_count
            backend_cfg = dict(self._backend_config) if self._backend_config is not None else None
            fallback_reason = self._fallback_reason
        fps = 0.0
        if len(ts) >= 2 and (ts[-1] - ts[0]) > 1e-3:
            fps = round((len(ts) - 1) / (ts[-1] - ts[0]), 2)
        return {
            "camera_id": self.camera_id,
            "role": self.role,
            "backend": backend,
            "pixel_format": pixel_format,
            "running": running,
            "shared_stream": True,
            "seq": f.seq if f is not None else 0,
            "fps": fps,
            "fps_nominal": fps_nominal,
            "width": f.width if f is not None else self.width,
            "height": f.height if f is not None else self.height,
            "exposure_latency_s": exposure_latency_s,
            "last_t_wall": round(f.t_wall, 3) if f is not None else None,
            "last_age_s": round(max(0.0, now - f.t_recv_mono), 3) if f is not None else None,
            "recording": rec_count > 0,
            "recording_count": rec_count,
            "torn_dropped": torn_dropped,
            "duplicate_dropped": dup_dropped,
            "invalid_timestamp_dropped": bad_timestamp,
            "backend_drops": backend_drops,
            "restart_count": restart_count,
            "backend_config": backend_cfg,
            "fallback_reason": fallback_reason,
            "error": err,
        }


def clear_index_cache() -> None:
    """Clear the cached AVFoundation unique_id -> device index map."""
    with _INDEX_LOCK:
        _INDEX_CACHE["ts"] = 0.0
        _INDEX_CACHE["map"] = {}


def list_cameras(config_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return configured USB camera metadata without opening devices or taking locks."""
    path = Path(config_path) if config_path is not None else DEFAULT_CAMERA_CONFIG
    try:
        cams = json.loads(path.read_text(encoding="utf-8")).get("cameras", [])
        if not isinstance(cams, list):
            return []
        return [
            {"id": str(c["id"]), "unique_id": str(c.get("unique_id", "")), "name": str(c.get("name", ""))}
            for c in cams
            if isinstance(c, dict) and "id" in c
        ]
    except Exception:
        return []


def _parse_avf_video_devices(stderr_text: str) -> list[tuple[int, str]]:
    devices: list[tuple[int, str]] = []
    in_video = False
    for line in stderr_text.splitlines():
        if "AVFoundation video devices:" in line:
            in_video = True
        elif "AVFoundation audio devices:" in line:
            break
        elif in_video:
            m = re.search(r"\[(\d+)\]\s+(.+)$", line)
            if m and not m.group(2).strip().startswith("Capture screen"):
                devices.append((int(m.group(1)), m.group(2).strip()))
    return devices


def _enumerate_avfoundation_discovery_devices() -> list[tuple[str, str]]:
    """Query macOS AVCaptureDeviceDiscoverySession in the exact order FFmpeg enumerates devices.

    Returns ``[(unique_id, localized_name), ...]`` without opening any capture device.
    FFmpeg's ``libavdevice/avfoundation.m`` enumerates ``AVMediaTypeVideo`` followed by
    ``AVMediaTypeMuxed`` via ``AVCaptureDeviceDiscoverySession``.
    """
    if sys.platform != "darwin":
        return []
    try:
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        avf = ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    except OSError:
        return []

    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def _msg(obj: int, sel: str, *args: Any, restype: Any = ctypes.c_void_p, argtypes: tuple[Any, ...] = ()) -> Any:
        fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(("objc_msgSend", objc))
        return fn(obj, objc.sel_registerName(sel.encode("ascii")), *args)

    def _nsstr(ns_obj: int | None) -> str:
        if not ns_obj:
            return ""
        raw = _msg(ns_obj, "UTF8String", restype=ctypes.c_char_p)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _const_ptr(symbol: str) -> int | None:
        try:
            return ctypes.c_void_p.in_dll(avf, symbol).value
        except (ValueError, AttributeError):
            return None

    pool = 0
    try:
        pool_cls = objc.objc_getClass(b"NSAutoreleasePool")
        arr_cls = objc.objc_getClass(b"NSMutableArray")
        sess_cls = objc.objc_getClass(b"AVCaptureDeviceDiscoverySession")
        if not (pool_cls and arr_cls and sess_cls):
            return []
        pool = _msg(_msg(pool_cls, "alloc"), "init")

        type_symbols = (
            "AVCaptureDeviceTypeBuiltInWideAngleCamera",
            "AVCaptureDeviceTypeExternal",
            "AVCaptureDeviceTypeExternalUnknown",
            "AVCaptureDeviceTypeContinuityCamera",
            "AVCaptureDeviceTypeDeskViewCamera",
        )
        type_ptrs: list[int] = []
        seen_ptrs: set[int] = set()
        for sym in type_symbols:
            ptr = _const_ptr(sym)
            if ptr and ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                type_ptrs.append(ptr)
        if not type_ptrs:
            return []

        devices_out: list[tuple[str, str]] = []
        seen_uids: set[str] = set()
        for media_sym in ("AVMediaTypeVideo", "AVMediaTypeMuxed"):
            media_ptr = _const_ptr(media_sym)
            if not media_ptr:
                continue
            arr = _msg(arr_cls, "array")
            for ptr in type_ptrs:
                _msg(arr, "addObject:", ptr, argtypes=(ctypes.c_void_p,))
            sess = _msg(
                sess_cls,
                "discoverySessionWithDeviceTypes:mediaType:position:",
                arr,
                media_ptr,
                0,  # AVCaptureDevicePositionUnspecified
                argtypes=(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long),
            )
            if not sess:
                continue
            devs = _msg(sess, "devices")
            if not devs:
                continue
            count = int(_msg(devs, "count", restype=ctypes.c_ulong))
            for i in range(count):
                dev = _msg(devs, "objectAtIndex:", i, argtypes=(ctypes.c_ulong,))
                if not dev:
                    continue
                uid = _nsstr(_msg(dev, "uniqueID")).strip()
                name = _nsstr(_msg(dev, "localizedName")).strip()
                if uid and uid not in seen_uids:
                    seen_uids.add(uid)
                    devices_out.append((uid, name))
        return devices_out
    except Exception:
        return []
    finally:
        if pool:
            try:
                _msg(pool, "drain")
            except Exception:
                pass


def _match_avf_devices(
    disc_devs: Sequence[tuple[str, str]],
    avf_devs: Sequence[tuple[int, str]],
    sp_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, int]:
    """Match AVFoundation device unique_ids to exact FFmpeg avfoundation video indices.

    Prefers ``AVCaptureDeviceDiscoverySession`` ordering cross-verified against
    ``ffmpeg -list_devices`` so identical-name cameras (e.g. dual Innomakers) never swap.
    """
    avf_list = [(int(idx), str(name)) for idx, name in avf_devs]
    disc_list = [(str(uid), str(name)) for uid, name in disc_devs if uid]

    if disc_list and avf_list:
        avf_names = [name for _, name in avf_list]
        disc_names = [name for _, name in disc_list]
        # Case 1: exact 1-to-1 order match (the standard FFmpeg 7/8 DiscoverySession order).
        if disc_names == avf_names:
            return {uid: idx for (uid, _), (idx, _) in zip(disc_list, avf_list, strict=True)}
        # Case 2: exact reversed order match (guards against legacy devicesWithMediaType reversal).
        if list(reversed(disc_names)) == avf_names:
            return {uid: idx for (uid, _), (idx, _) in zip(reversed(disc_list), avf_list, strict=True)}
        # Case 3: partial/extra device mismatch — align by name preserving DiscoverySession order.
        mapping: dict[str, int] = {}
        used: set[int] = set()
        for uid, dname in disc_list:
            for idx, aname in avf_list:
                if idx not in used and aname == dname:
                    mapping[uid] = idx
                    used.add(idx)
                    break
        if mapping:
            return mapping

    # Case 4: no ffmpeg list available, trust DiscoverySession indices directly.
    if disc_list and not avf_list:
        return {uid: i for i, (uid, _) in enumerate(disc_list)}

    # Case 5: fallback to system_profiler rows matched sequentially against ffmpeg list.
    mapping = {}
    used = set()
    for row in sp_rows or ():
        uid = str(row.get("spcamera_unique-id", "")).strip()
        name = str(row.get("_name", "")).strip()
        if not uid:
            continue
        for idx, avf_name in avf_list:
            if idx not in used and avf_name == name:
                mapping[uid] = idx
                used.add(idx)
                break
    return mapping


def _query_system_profiler_cameras(timeout_s: float) -> list[dict[str, Any]]:
    try:
        proc = subprocess.Popen(
            ["system_profiler", "SPCameraDataType", "-json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            prof_out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return []
        rows = json.loads(prof_out.decode("utf-8", errors="replace")).get("SPCameraDataType", [])
        return [r for r in rows if isinstance(r, dict)]
    except Exception:
        return []


def _discover_avfoundation_indices(timeout_s: float) -> dict[str, int]:
    """Map macOS camera unique_ids to AVFoundation video indices (cached, bounded)."""
    if sys.platform != "darwin":
        return {}
    now = time.monotonic()
    with _INDEX_LOCK:
        if _INDEX_CACHE["map"] and (now - _INDEX_CACHE["ts"]) < _INDEX_CACHE_TTL_S:
            return dict(_INDEX_CACHE["map"])

    budget = max(0.25, min(float(timeout_s), 2.0))
    avf_devs: list[tuple[int, str]] = []
    disc_devs: list[tuple[str, str]] = []
    sp_rows: list[dict[str, Any]] = []

    try:
        p_ff: subprocess.Popen[bytes] | None = None
        if shutil.which("ffmpeg"):
            p_ff = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        # Query AVFoundation DiscoverySession in-process while ffmpeg lists devices.
        disc_devs = _enumerate_avfoundation_discovery_devices()
        if p_ff is not None:
            try:
                _, ff_err = p_ff.communicate(timeout=budget)
                avf_devs = _parse_avf_video_devices(ff_err.decode("utf-8", errors="replace"))
            except subprocess.TimeoutExpired:
                p_ff.kill()
                p_ff.wait()
                return {}
        if not disc_devs and avf_devs:
            sp_rows = _query_system_profiler_cameras(budget)
    except Exception:
        return {}

    mapping = _match_avf_devices(disc_devs, avf_devs, sp_rows)
    if mapping:
        with _INDEX_LOCK:
            _INDEX_CACHE["ts"] = time.monotonic()
            _INDEX_CACHE["map"] = dict(mapping)
    return mapping


def _resolve_avfoundation_input(
    cam: Mapping[str, Any],
    all_cams: Sequence[Mapping[str, Any]],
    timeout_s: float,
) -> str | None:
    """Resolve a stable FFmpeg avfoundation video input spec (``"<name>:none"`` or ``"<idx>:none"``).

    On macOS AVFoundation, numeric indices can reorder when another camera is opened.
    When a camera has a unique localized name (e.g. ``C922 Pro Stream Webcam``), pass
    the exact name to FFmpeg so it never swaps with another USB camera, while still
    confirming the device is present via ``_discover_avfoundation_indices``.
    """
    idx = _discover_avfoundation_indices(timeout_s).get(str(cam.get("unique_id", "")))
    if idx is None:
        return None
    name = str(cam.get("name", "")).strip()
    if name and sum(1 for c in all_cams if str(c.get("name", "")).strip() == name) == 1:
        return f"{name}:none"
    return f"{idx}:none"


def capture_jpeg(
    camera_id: str,
    timeout_s: float = 4.5,
    *,
    video_size: str = "1280x720",
    flip_180: bool = False,
    config_path: Path | str | None = None,
) -> bytes | None:
    """Capture one best-effort JPEG frame. Returns None on busy/error; never raises."""
    try:
        cams = list_cameras(config_path)
        cam = next((c for c in cams if c["id"] == str(camera_id)), None)
        if cam is None or not shutil.which("ffmpeg"):
            return None
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        input_spec = _resolve_avfoundation_input(
            cam, cams, min(1.5, max(0.2, deadline - time.monotonic()))
        )
        remaining = deadline - time.monotonic()
        if input_spec is None or remaining <= 0.05:
            return None
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-probesize",
            "1000000",
            "-analyzeduration",
            "500000",
            "-framerate",
            "30",
            "-video_size",
            str(video_size),
            "-pixel_format",
            "nv12",
            "-i",
            input_spec,
            "-frames:v",
            "1",
        ]
        if flip_180:
            cmd.extend(["-vf", "hflip,vflip"])
        cmd.extend(["-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "5", "pipe:1"])
        proc = subprocess.run(cmd, capture_output=True, timeout=remaining)
        return proc.stdout if proc.returncode == 0 and proc.stdout.startswith(b"\xff\xd8") else None
    except Exception:
        return None


def capture_bgr(
    camera_id: str,
    timeout_s: float = 4.5,
    *,
    video_size: str = "1280x720",
    flip_180: bool = False,
    config_path: Path | str | None = None,
) -> np.ndarray | None:
    """Capture one best-effort OpenCV BGR frame. Returns None on busy/error; never raises."""
    raw = capture_jpeg(
        camera_id,
        timeout_s=timeout_s,
        video_size=video_size,
        flip_180=flip_180,
        config_path=config_path,
    )
    if not raw:
        return None
    try:
        buf = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        return img
    except Exception:
        return None


class OverheadVideoRecorder:
    """Context manager / helper for cleanly finalizing AVFoundation MP4 recordings.

    Sends ``q\\n`` to ffmpeg stdin and waits (falling back to SIGINT, then terminate/kill)
    so the MP4 ``moov`` atom is always written cleanly.
    """

    def __init__(
        self,
        out_path: Path | str | None = None,
        *,
        camera_id: str = "logitech_overhead",
        fps: int = 15,
        video_size: str = "1280x720",
        flip_180: bool = False,
        config_path: Path | str | None = None,
    ) -> None:
        self._out_path: Path | None = Path(out_path) if out_path is not None else None
        self._camera_id = str(camera_id)
        self._fps = int(fps)
        self._video_size = str(video_size)
        self._flip_180 = bool(flip_180)
        self._config_path = config_path
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def out_path(self) -> Path | None:
        return self._out_path

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(
        self,
        out_path: Path | str | None = None,
        *,
        camera_id: str | None = None,
        fps: int | None = None,
        video_size: str | None = None,
        flip_180: bool | None = None,
        timeout_s: float = 2.0,
    ) -> bool:
        """Start background ffmpeg recording. Returns False on setup error; never raises."""
        if self.is_running:
            return True
        if out_path is not None:
            self._out_path = Path(out_path)
        if camera_id is not None:
            self._camera_id = str(camera_id)
        if fps is not None:
            self._fps = int(fps)
        if video_size is not None:
            self._video_size = str(video_size)
        if flip_180 is not None:
            self._flip_180 = bool(flip_180)
        if self._out_path is None or not shutil.which("ffmpeg"):
            return False
        try:
            cams = list_cameras(self._config_path)
            cam = next((c for c in cams if c["id"] == self._camera_id), None)
            if cam is None:
                return False
            input_spec = _resolve_avfoundation_input(cam, cams, timeout_s)
            if input_spec is None:
                return False
            self._out_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "avfoundation",
                "-probesize",
                "1000000",
                "-analyzeduration",
                "500000",
                "-framerate",
                "30",
                "-video_size",
                self._video_size,
                "-pixel_format",
                "nv12",
                "-i",
                input_spec,
            ]
            if self._flip_180:
                cmd.extend(["-vf", "hflip,vflip"])
            cmd.extend(
                [
                    "-r",
                    str(max(1, self._fps)),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-y",
                    str(self._out_path),
                ]
            )
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return True
        except Exception:
            self._proc = None
            return False

    def stop(self, timeout_s: float = 5.0) -> Path | None:
        """Stop recording cleanly so the MP4 moov atom finalizes. Returns output path if valid."""
        proc = self._proc
        self._proc = None
        if proc is not None:
            budget = max(0.5, float(timeout_s))
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write(b"q\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=budget)
                except subprocess.TimeoutExpired:
                    try:
                        proc.send_signal(signal.SIGINT)
                        proc.wait(timeout=min(3.0, budget))
                    except Exception:
                        try:
                            proc.terminate()
                            proc.wait(timeout=1.5)
                        except Exception:
                            proc.kill()
                            proc.wait()
            for stream in (proc.stdin, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        if self._out_path is not None and self._out_path.exists() and self._out_path.stat().st_size > 0:
            return self._out_path
        return None

    def __enter__(self) -> OverheadVideoRecorder:
        if self._out_path is not None:
            self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()


def check_squares_optional(from_sq: str, to_sq: str, timeout_s: float = 2.0) -> dict[str, Any] | None:
    """Purely informational overhead snapshot check. Never mandatory, never raises."""
    jpeg = capture_jpeg("logitech_overhead", timeout_s=timeout_s)
    if not jpeg:
        return None
    return {
        "camera_id": "logitech_overhead",
        "from_sq": str(from_sq).strip().upper(),
        "to_sq": str(to_sq).strip().upper(),
        "snapshot_bytes": len(jpeg),
        "advisory": True,
        "blocking": False,
    }


__all__ = [
    "CAMERA_STREAM_PROFILES",
    "CameraFrame",
    "DEFAULT_CAMERA_CONFIG",
    "DEFAULT_SWIFT_STREAM_SOURCE",
    "OverheadVideoRecorder",
    "SharedCameraStream",
    "SharedStreamRecorder",
    "camera_role_label",
    "capture_bgr",
    "capture_jpeg",
    "check_squares_optional",
    "clear_index_cache",
    "is_torn_uvc_frame",
    "list_cameras",
    "pack_swift_frame_packet",
]
