"""Isolated diagnostic-camera recording for teleoperation episodes.

Camera processes are deliberately separate from the arm control loop. Their
outputs are diagnostic evidence only and are not admitted as ACT training data.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .video_timing import VideoTimingError, probe_video_container_timing


OVERHEAD_VIDEO_SCHEMA = "sim2claw.overhead_diagnostic_video.v1"
WRIST_VIDEO_SCHEMA = "sim2claw.wrist_diagnostic_video.v1"
DEFAULT_CAMERA_NAME = "C922 Pro Stream Webcam"
DEFAULT_WRIST_CAMERA_NAME = "Intel(R) RealSense(TM) Depth Camera 405  Depth"
# The C922's current AVFoundation path exposes 720p NV12 at only 10 fps.  The
# 640x480 NV12 mode accepts 30 fps without a fallback, which better preserves
# temporal evidence while the arms share this Mac's USB topology.
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30
DEVICE_PATTERN = re.compile(r"\[(\d+)\]\s+(.+?)\s*$")


class OverheadVideoError(RuntimeError):
    """The required overhead diagnostic video could not be recorded."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _compact_log_tail(path: Path, *, lines: int = 8) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return " | ".join(row.strip() for row in content[-lines:] if row.strip())


def discover_avfoundation_camera(
    camera_name: str = DEFAULT_CAMERA_NAME,
    *,
    ffmpeg_path: str | None = None,
) -> dict[str, Any]:
    """Resolve an AVFoundation video index by camera name, not index order."""

    discovery = list_avfoundation_cameras(ffmpeg_path=ffmpeg_path)
    cameras = discovery["cameras"]
    exact = next((row for row in cameras if row["name"] == camera_name), None)
    selected = exact or next(
        (row for row in cameras if camera_name.lower() in row["name"].lower()),
        None,
    )
    if selected is None:
        found = ", ".join(row["name"] for row in cameras) or "none"
        raise OverheadVideoError(
            f"Required overhead camera '{camera_name}' was not found; detected: {found}."
        )
    return {
        "camera_name": selected["name"],
        "camera_index": selected["index"],
        "ffmpeg_path": discovery["ffmpeg_path"],
        "detected_cameras": cameras,
    }


def list_avfoundation_device_identities() -> list[dict[str, str]]:
    """Query macOS AVFoundation video device identities in AVFoundation order.

    Matches the exact ``[AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo]``
    ordering used by ffmpeg's avfoundation input device so duplicate UVC camera
    names (such as two InnoMaker cameras) bind stably by hardware ``uniqueID``.
    """

    if sys.platform != "darwin":
        return []
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/Foundation.framework/Foundation"
        )
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
        )

        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        msg_ptr_0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_ptr_cstr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
        )(("objc_msgSend", objc))
        msg_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))
        msg_ptr_ulong = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong
        )(("objc_msgSend", objc))
        msg_ulong_0 = ctypes.CFUNCTYPE(
            ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))
        msg_cstr_0 = ctypes.CFUNCTYPE(
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))

        sel = lambda name: objc.sel_registerName(name.encode("ascii"))

        def to_py(ns_str: int | None) -> str:
            if not ns_str:
                return ""
            raw = msg_cstr_0(ns_str, sel("UTF8String"))
            return raw.decode("utf-8", errors="replace") if raw else ""

        pool_cls = objc.objc_getClass(b"NSAutoreleasePool")
        pool = msg_ptr_0(msg_ptr_0(pool_cls, sel("alloc")), sel("init"))
        try:
            ns_string_cls = objc.objc_getClass(b"NSString")
            media_type = msg_ptr_cstr(
                ns_string_cls, sel("stringWithUTF8String:"), b"vide"
            )
            av_device_cls = objc.objc_getClass(b"AVCaptureDevice")
            devices = msg_ptr_ptr(
                av_device_cls, sel("devicesWithMediaType:"), media_type
            )
            count = msg_ulong_0(devices, sel("count")) if devices else 0
            identities: list[dict[str, str]] = []
            for idx in range(count):
                dev = msg_ptr_ulong(devices, sel("objectAtIndex:"), idx)
                if not dev:
                    continue
                identities.append(
                    {
                        "name": to_py(msg_ptr_0(dev, sel("localizedName"))),
                        "unique_id": to_py(msg_ptr_0(dev, sel("uniqueID"))),
                        "model_id": to_py(msg_ptr_0(dev, sel("modelID"))),
                    }
                )
            return identities
        finally:
            if pool:
                msg_ptr_0(pool, sel("drain"))
    except Exception:
        return []


def list_avfoundation_cameras(
    *,
    ffmpeg_path: str | None = None,
) -> dict[str, Any]:
    """Enumerate AVFoundation video inputs without opening a capture stream."""

    ffmpeg = ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg:
        raise OverheadVideoError("ffmpeg is required for overhead camera recording.")
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-f",
                "avfoundation",
                "-list_devices",
                "true",
                "-i",
                "",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=8.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise OverheadVideoError(f"Could not enumerate AVFoundation cameras: {error}") from error

    cameras: list[dict[str, Any]] = []
    in_video_section = False
    for raw_line in result.stderr.splitlines():
        if "AVFoundation video devices:" in raw_line:
            in_video_section = True
            continue
        if "AVFoundation audio devices:" in raw_line:
            in_video_section = False
            continue
        if not in_video_section:
            continue
        match = DEVICE_PATTERN.search(raw_line)
        if match:
            cameras.append({"index": int(match.group(1)), "name": match.group(2)})

    identities = list_avfoundation_device_identities()
    physical = [
        cam
        for cam in cameras
        if not str(cam.get("name") or "").casefold().startswith("capture screen")
    ]
    if identities and len(identities) <= len(physical):
        if all(
            physical[i]["name"] == identities[i]["name"]
            for i in range(len(identities))
        ):
            for i, identity in enumerate(identities):
                if identity["unique_id"]:
                    physical[i]["unique_id"] = identity["unique_id"]
                if identity["model_id"]:
                    physical[i]["model_id"] = identity["model_id"]

    return {
        "ffmpeg_path": ffmpeg,
        "cameras": cameras,
    }


class OverheadVideoRecorder:
    """Own one ffmpeg process and expose nonblocking health checks."""

    schema_version = OVERHEAD_VIDEO_SCHEMA
    camera_label = "C922"
    source_pixel_format = "nv12"
    orientation_rotation_degrees = 180
    video_filter = "hflip,vflip"
    metric_depth = False

    def __init__(
        self,
        output_path: Path,
        *,
        camera_name: str = DEFAULT_CAMERA_NAME,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
        ffmpeg_path: str | None = None,
        ffprobe_path: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        source_startup_grace_seconds: float | None = None,
        source_stall_timeout_seconds: float | None = None,
        shutdown_q_timeout_seconds: float = 8.0,
        shutdown_sigint_timeout_seconds: float | None = None,
        shutdown_terminate_timeout_seconds: float = 2.0,
        shutdown_kill_timeout_seconds: float = 2.0,
    ):
        self.output_path = output_path
        self.log_path = output_path.with_suffix(".ffmpeg.log")
        self.camera_name = camera_name
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.ffmpeg_path = ffmpeg_path
        self.ffprobe_path = ffprobe_path or shutil.which("ffprobe")
        self._clock = clock
        self.source_startup_grace_seconds = source_startup_grace_seconds
        self.source_stall_timeout_seconds = source_stall_timeout_seconds
        self.shutdown_q_timeout_seconds = float(shutdown_q_timeout_seconds)
        self.shutdown_sigint_timeout_seconds = shutdown_sigint_timeout_seconds
        self.shutdown_terminate_timeout_seconds = float(
            shutdown_terminate_timeout_seconds
        )
        self.shutdown_kill_timeout_seconds = float(shutdown_kill_timeout_seconds)
        self.process: subprocess.Popen[bytes] | None = None
        self.log_handle: Any = None
        self.started_at: str | None = None
        self.started_monotonic: float | None = None
        self.discovery: dict[str, Any] | None = None
        self.source_bytes_observed = 0
        self.last_source_growth_monotonic: float | None = None
        self.source_stall_detected = False
        self.source_stall_elapsed_seconds: float | None = None

    def start(self) -> dict[str, Any]:
        if self.process is not None:
            raise OverheadVideoError("Overhead video recorder is already started.")
        ffmpeg = self.ffmpeg_path or shutil.which("ffmpeg")
        if not ffmpeg:
            raise OverheadVideoError("ffmpeg is required for overhead camera recording.")
        # AVFoundation accepts the exact device name in its input specifier.
        # Opening by name avoids a separate enumeration call, which can block
        # during USB camera re-enumeration, and avoids unstable numeric indexes.
        self.discovery = {
            "camera_name": self.camera_name,
            "camera_index": None,
            "ffmpeg_path": ffmpeg,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("wb")
        command = [
            str(self.discovery["ffmpeg_path"]),
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "avfoundation",
            "-pixel_format",
            self.source_pixel_format,
            "-framerate",
            str(self.fps),
            "-video_size",
            f"{self.width}x{self.height}",
            "-i",
            f"{self.discovery['camera_name']}:none",
            "-an",
        ]
        if self.video_filter:
            command.extend(["-vf", self.video_filter])
        command.extend(self._encoder_args())
        command.extend(["-y", str(self.output_path)])
        self.started_at = _utc_now()
        self.started_monotonic = self._clock()
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.log_handle,
                start_new_session=True,
            )
        except OSError as error:
            self._close_log()
            raise OverheadVideoError(f"Could not start overhead video capture: {error}") from error

        startup_deadline = self._clock() + 1.0
        while self._clock() < startup_deadline:
            if self.process.poll() is not None:
                return_code = self.process.returncode
                self._close_log()
                detail = _compact_log_tail(self.log_path)
                if return_code == -6 and not detail:
                    detail = (
                        "capture was aborted by macOS before FFmpeg produced a log; "
                        "when Studio is launched from the native controller, verify "
                        "that sim2claw Demo Control has Camera access"
                    )
                raise OverheadVideoError(
                    f"{self.camera_label} video capture exited during startup"
                    + (f": {detail}" if detail else ".")
                )
            time.sleep(0.05)
        return {
            "schema_version": self.schema_version,
            "status": "recording",
            "camera_name": self.discovery["camera_name"],
            "camera_index": self.discovery["camera_index"],
            "configured_width": self.width,
            "configured_height": self.height,
            "configured_fps": self.fps,
            "configured_pixel_format": self.source_pixel_format,
            "orientation_rotation_degrees": self.orientation_rotation_degrees,
            "metric_depth": self.metric_depth,
            "video_path": self.output_path.name,
            "ffmpeg_log_path": self.log_path.name,
            "video_started_at": self.started_at,
            "diagnostic_only": True,
            "is_training_data": False,
        }

    def ensure_running(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self._observe_source_progress(raise_on_stall=True)
            return
        detail = _compact_log_tail(self.log_path)
        raise OverheadVideoError(
            f"{self.camera_label} video capture stopped before the episode ended"
            + (f": {detail}" if detail else ".")
        )

    def finish(
        self,
        *,
        action_started_monotonic: float | None,
        action_stopped_monotonic: float | None,
        post_roll_seconds: float,
    ) -> dict[str, Any]:
        process = self.process
        start = self.started_monotonic
        if process is None or start is None:
            raise OverheadVideoError("Overhead video recorder was not started.")

        was_running = process.poll() is None
        if was_running and action_stopped_monotonic is not None:
            deadline = action_stopped_monotonic + max(0.0, post_roll_seconds)
            while self._clock() < deadline and process.poll() is None:
                try:
                    self._observe_source_progress(raise_on_stall=True)
                except OverheadVideoError:
                    break
                time.sleep(min(0.05, deadline - self._clock()))
        self._observe_source_progress(raise_on_stall=False)
        capture_stop_requested_monotonic = self._clock()
        (
            shutdown_stages_attempted,
            shutdown_terminal_stage,
            shutdown_errors,
        ) = self._stop_process(process)
        self._close_log()

        completed_at_monotonic = self._clock()
        observed = self._probe_output()
        return_code = process.returncode
        status = (
            "completed"
            if (
                was_running
                and not self.source_stall_detected
                and return_code in {0, 255}
                and self.output_path.is_file()
                and observed is not None
            )
            else "failed"
        )
        if self.source_stall_detected:
            failure_kind = "source_transport_stall"
        elif not was_running or return_code not in {0, 255}:
            failure_kind = "capture_process_exited"
        elif not self.output_path.is_file() or observed is None:
            failure_kind = "capture_output_unreadable"
        else:
            failure_kind = None
        action_start_offset = (
            action_started_monotonic - start
            if action_started_monotonic is not None
            else None
        )
        action_stop_offset = (
            action_stopped_monotonic - start
            if action_stopped_monotonic is not None
            else None
        )
        actual_post_roll = (
            max(0.0, capture_stop_requested_monotonic - action_stopped_monotonic)
            if action_stopped_monotonic is not None
            else None
        )
        last_growth_offset = (
            self.last_source_growth_monotonic - start
            if self.last_source_growth_monotonic is not None
            else None
        )
        if self.source_stall_timeout_seconds is None:
            source_progress_status = "not_monitored"
        elif self.source_stall_detected:
            source_progress_status = "stalled"
        elif self.last_source_growth_monotonic is None:
            source_progress_status = "no_growth_observed"
        else:
            source_progress_status = "progressing"
        return {
            "schema_version": self.schema_version,
            "status": status,
            "camera_name": self.discovery["camera_name"] if self.discovery else self.camera_name,
            "camera_index": self.discovery["camera_index"] if self.discovery else None,
            "configured_width": self.width,
            "configured_height": self.height,
            "configured_fps": self.fps,
            "configured_pixel_format": self.source_pixel_format,
            "orientation_rotation_degrees": self.orientation_rotation_degrees,
            "metric_depth": self.metric_depth,
            "video_path": self.output_path.name,
            "ffmpeg_log_path": self.log_path.name,
            "video_started_at": self.started_at,
            "video_finished_at": _utc_now(),
            "action_start_video_offset_seconds": action_start_offset,
            "action_stop_video_offset_seconds": action_stop_offset,
            "post_roll_seconds_configured": float(post_roll_seconds),
            "post_roll_seconds_observed": actual_post_roll,
            "video_finalization_seconds": max(
                0.0, completed_at_monotonic - capture_stop_requested_monotonic
            ),
            "ffmpeg_return_code": return_code,
            "observed_video": observed,
            "source_progress_status": source_progress_status,
            "source_bytes_observed": self.source_bytes_observed,
            "last_source_growth_offset_seconds": last_growth_offset,
            "source_stall_detected": self.source_stall_detected,
            "source_stall_elapsed_seconds": self.source_stall_elapsed_seconds,
            "shutdown_stages_attempted": shutdown_stages_attempted,
            "shutdown_terminal_stage": shutdown_terminal_stage,
            "shutdown_errors": shutdown_errors,
            "failure_kind": failure_kind,
            "diagnostic_only": True,
            "is_training_data": False,
            "error_log_tail": _compact_log_tail(self.log_path) if status == "failed" else None,
        }

    def _observe_source_progress(self, *, raise_on_stall: bool) -> None:
        """Treat file growth as a transport heartbeat, never an exposure clock."""

        timeout = self.source_stall_timeout_seconds
        grace = self.source_startup_grace_seconds
        start = self.started_monotonic
        if timeout is None or grace is None or start is None:
            return

        now = self._clock()
        try:
            current_size = self.output_path.stat().st_size
        except OSError:
            current_size = 0
        if current_size > self.source_bytes_observed:
            self.source_bytes_observed = current_size
            self.last_source_growth_monotonic = now
            return

        no_growth_since = self.last_source_growth_monotonic
        if no_growth_since is None:
            no_growth_since = start + max(0.0, grace)
        elapsed = now - no_growth_since
        if now < start + max(0.0, grace) or elapsed <= max(0.0, timeout):
            return

        self.source_stall_detected = True
        self.source_stall_elapsed_seconds = elapsed
        if raise_on_stall:
            raise OverheadVideoError(
                f"{self.camera_label} source stopped growing for "
                f"{elapsed:.3f} seconds while FFmpeg remained alive."
            )

    def _stop_process(
        self,
        process: subprocess.Popen[bytes],
    ) -> tuple[list[str], str, list[str]]:
        stages: list[str] = []
        errors: list[str] = []
        if process.poll() is not None:
            return stages, "already_exited", errors

        stages.append("stdin_q")
        try:
            if process.stdin is not None:
                process.stdin.write(b"q\n")
                process.stdin.flush()
                process.stdin.close()
        except (BrokenPipeError, OSError) as error:
            errors.append(f"stdin_q:{type(error).__name__}")
        try:
            process.wait(timeout=self.shutdown_q_timeout_seconds)
            return stages, "stdin_q", errors
        except subprocess.TimeoutExpired:
            pass

        if self.shutdown_sigint_timeout_seconds is not None:
            stages.append("process_group_sigint")
            try:
                os.killpg(process.pid, signal.SIGINT)
            except OSError as error:
                errors.append(f"process_group_sigint:{type(error).__name__}")
            try:
                process.wait(timeout=self.shutdown_sigint_timeout_seconds)
                return stages, "process_group_sigint", errors
            except subprocess.TimeoutExpired:
                pass

        stages.append("terminate")
        try:
            process.terminate()
        except OSError as error:
            errors.append(f"terminate:{type(error).__name__}")
        try:
            process.wait(timeout=self.shutdown_terminate_timeout_seconds)
            return stages, "terminate", errors
        except subprocess.TimeoutExpired:
            pass

        stages.append("kill")
        try:
            process.kill()
        except OSError as error:
            errors.append(f"kill:{type(error).__name__}")
        try:
            process.wait(timeout=self.shutdown_kill_timeout_seconds)
            return stages, "kill", errors
        except subprocess.TimeoutExpired:
            errors.append("kill:TimeoutExpired")
            return stages, "kill_timeout", errors

    def _encoder_args(self) -> list[str]:
        return [
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "4M",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]

    def _probe_output(self) -> dict[str, Any] | None:
        if not self.ffprobe_path or not self.output_path.is_file():
            return None
        try:
            result = subprocess.run(
                [
                    self.ffprobe_path,
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size",
                    "-of",
                    "json",
                    str(self.output_path),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=8.0,
                check=False,
            )
            if result.returncode == 0:
                observed = json.loads(result.stdout)
                try:
                    observed["container_timing"] = probe_video_container_timing(
                        self.output_path,
                        configured_fps=self.fps,
                        ffprobe_path=self.ffprobe_path,
                    )
                except VideoTimingError as error:
                    observed["container_timing"] = {
                        "schema_version": "sim2claw.video_container_timing.v1",
                        "status": "unavailable",
                        "reason": str(error),
                        "semantics": {
                            "camera_exposure_timestamps": False,
                            "device_synchronized": False,
                        },
                    }
                return observed
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
            pass
        return None

    def _close_log(self) -> None:
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None


class WristVideoRecorder(OverheadVideoRecorder):
    """Record the D405 display stream without claiming metric depth."""

    schema_version = WRIST_VIDEO_SCHEMA
    camera_label = "D405 wrist"
    source_pixel_format = "uyvy422"
    orientation_rotation_degrees = 0
    video_filter = ""
    metric_depth = False

    def __init__(
        self,
        output_path: Path,
        *,
        camera_name: str = DEFAULT_WRIST_CAMERA_NAME,
        width: int = 424,
        height: int = 240,
        fps: int = 5,
        ffmpeg_path: str | None = None,
        ffprobe_path: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        source_startup_grace_seconds: float = 3.0,
        source_stall_timeout_seconds: float = 3.0,
        shutdown_q_timeout_seconds: float = 1.0,
        shutdown_sigint_timeout_seconds: float = 3.0,
        shutdown_terminate_timeout_seconds: float = 2.0,
        shutdown_kill_timeout_seconds: float = 2.0,
    ):
        super().__init__(
            output_path,
            camera_name=camera_name,
            width=width,
            height=height,
            fps=fps,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            clock=clock,
            source_startup_grace_seconds=source_startup_grace_seconds,
            source_stall_timeout_seconds=source_stall_timeout_seconds,
            shutdown_q_timeout_seconds=shutdown_q_timeout_seconds,
            shutdown_sigint_timeout_seconds=shutdown_sigint_timeout_seconds,
            shutdown_terminate_timeout_seconds=shutdown_terminate_timeout_seconds,
            shutdown_kill_timeout_seconds=shutdown_kill_timeout_seconds,
        )
        self.browser_output_path = output_path.with_name("wrist_d405.browser.mp4")

    def _encoder_args(self) -> list[str]:
        # A low-rate FFV1 source is intentionally used here. It was the stable
        # D405 path under simultaneous camera-only capture and avoids adding
        # hardware-encoder work to the arm-control interval.
        return ["-c:v", "ffv1", "-level", "3", "-g", "1", "-f", "matroska"]

    def _browser_encoder_args(self) -> list[str]:
        # The browser derivative is produced only after acquisition is complete.
        # Software x264 avoids the resource-dependent VideoToolbox failure seen
        # in the prior HIL packet while leaving the lossless source untouched.
        return [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]

    def finish(
        self,
        *,
        action_started_monotonic: float | None,
        action_stopped_monotonic: float | None,
        post_roll_seconds: float,
    ) -> dict[str, Any]:
        report = super().finish(
            action_started_monotonic=action_started_monotonic,
            action_stopped_monotonic=action_stopped_monotonic,
            post_roll_seconds=post_roll_seconds,
        )
        if report.get("status") != "completed":
            return report
        ffmpeg = self.ffmpeg_path or shutil.which("ffmpeg")
        if not ffmpeg:
            report.update(
                status="failed",
                browser_video_path=None,
                browser_derivative_error="ffmpeg is unavailable for the browser derivative.",
            )
            return report
        try:
            result = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "warning",
                    "-i",
                    str(self.output_path),
                    "-an",
                    *self._browser_encoder_args(),
                    "-y",
                    str(self.browser_output_path),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            report.update(
                status="failed",
                browser_video_path=None,
                browser_derivative_error=str(error),
            )
            return report
        derivative_observed = self._probe_path(self.browser_output_path)
        if (
            result.returncode != 0
            or not self.browser_output_path.is_file()
            or derivative_observed is None
        ):
            report.update(
                status="failed",
                browser_video_path=None,
                browser_derivative_error=(
                    result.stderr.strip() or "Browser derivative validation failed."
                ),
            )
            return report
        report.update(
            browser_video_path=self.browser_output_path.name,
            browser_observed_video=derivative_observed,
            browser_derivative_error=None,
        )
        return report

    def _probe_path(self, path: Path) -> dict[str, Any] | None:
        original = self.output_path
        try:
            self.output_path = path
            return self._probe_output()
        finally:
            self.output_path = original
