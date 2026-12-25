"""Minimal stdlib HTTP control server for the SO-101 robot arm."""

from __future__ import annotations

import json
import select
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import unquote, urlsplit

from .arm import SO101Arm
from .board_calibration import (
    BoardCalibration,
    audit_calibration_consistency,
    baseline_board_calibration,
    load_board_calibration,
    save_board_calibration,
)
from .cameras import CAMERA_STREAM_PROFILES, SharedCameraStream, camera_role_label, capture_jpeg, list_cameras
from .chess_transfer import VALID_SQUARES, clear_ik_cache, release_profile_status, run_observed_transfer, run_transfer
from .piece_profile import (
    PawnOnlyProfileMismatchError,
    normalize_attempt_kind,
    resolve_piece_transfer_spec,
)
from .command_ownership import (
    CommandOwnershipArbiter,
    DEFAULT_CHECK_TTL_S,
    DEFAULT_LEASE_TTL_S,
    DEFAULT_POWERED_HOLD_STATE_PATH,
    PoweredHoldGuard,
    extract_ownership_headers,
    extract_recovery_headers,
)

if TYPE_CHECKING:
    from .servo import SO101ContinuousServo, ServoConfig

UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "index.html"
UI_ROUTES = frozenset({"/", "/pendant.html", "/operator", "/grab"})
CAMERA_LIST_TTL_S = 5.0
CAMERA_IDLE_TIMEOUT_S = 45.0
ESTOP_BODY_MAX_BYTES = 4096
ESTOP_BODY_TIMEOUT_S = 0.5


class ControlServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        arm: SO101Arm,
        *,
        board_calibration_path: Path | str | None = None,
        observer: Any | None = None,
        wrist_observer: Any | None = None,
        camera_streams: dict[str, SharedCameraStream] | None = None,
        start_camera_streams: bool | None = None,
        camera_idle_timeout_s: float = CAMERA_IDLE_TIMEOUT_S,
        servo_config: ServoConfig | None = None,
        gyroidd_url: str | None = None,
        require_explicit_owner: bool = False,
        boot_id: str | None = None,
        clock: Callable[[], float] | None = None,
        default_lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
        powered_hold_check_ttl_s: float = DEFAULT_CHECK_TTL_S,
        powered_hold_state_path: Path | str | None = None,
    ) -> None:
        self.arm = arm
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self.ownership = CommandOwnershipArbiter(
            boot_id=boot_id,
            clock=self._clock,
            require_explicit_owner=require_explicit_owner,
            default_ttl_s=default_lease_ttl_s,
        )
        self.boot_id: str = self.ownership.boot_id
        resolved_hold_path: Path | None = (
            Path(powered_hold_state_path)
            if powered_hold_state_path is not None
            else (DEFAULT_POWERED_HOLD_STATE_PATH if getattr(arm, "mode", "sim") == "live" else None)
        )
        self.powered_hold = PoweredHoldGuard(
            boot_id=self.boot_id,
            clock=self._clock,
            check_ttl_s=powered_hold_check_ttl_s,
            state_path=resolved_hold_path,
        )
        # An arm that was already powered may be holding a piece. Until its state has been
        # read once, that is unknown, so the check stays pending and motion waits for it.
        self.startup_hold_error: str | None = None
        self.reconcile_startup_hold()
        self.board_calibration_path: Path | None = (
            Path(board_calibration_path) if board_calibration_path is not None else None
        )
        self.observer = observer
        self.wrist_observer = wrist_observer
        self.motion_lock = threading.Lock()
        self.calibration_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self._servo_lock_guard = threading.Lock()
        self._servo_init_lock = threading.Lock()
        self._servo_holds_motion_lock = False
        self._servo_config: ServoConfig | None = servo_config
        self._gyroidd_url: str | None = gyroidd_url
        self._servo: SO101ContinuousServo | None = None
        self.wrist_toggle: dict[str, Any] = {
            "state": "rest",
            "rest_deg": None,
            "turned_deg": None,
            "angle_deg": 20.0,
        }
        self.transfer: dict[str, Any] = {"running": False, "from_sq": None, "to_sq": None, "error": None}
        self.last_transfer: dict[str, Any] | None = None
        self._camera_cache: list[dict[str, Any]] | None = None
        self._camera_cache_ts: float = 0.0
        self._streams_lock = threading.Lock()
        self.camera_streams: dict[str, SharedCameraStream] = {}
        self._owned_streams: dict[str, SharedCameraStream] = {}
        self._stream_last_used: dict[str, float] = {}
        self._stream_active_readers: dict[str, int] = {}
        self.camera_idle_timeout_s = max(0.05, float(camera_idle_timeout_s))
        self._closed = False
        self._reaper_stop_event = threading.Event()
        self._reaper_thread: threading.Thread | None = None

        if camera_streams is not None:
            for cid, stream in camera_streams.items():
                self.camera_streams[str(cid)] = stream
            self._lazy_camera_streams_enabled = False
        else:
            self._lazy_camera_streams_enabled = (
                bool(start_camera_streams)
                if start_camera_streams is not None
                else (getattr(arm, "mode", "sim") == "live")
            )

        super().__init__(address, ControlHandler)

    def get_servo(self) -> SO101ContinuousServo:
        """Lazily instantiate and return the continuous servo controller (thread-safe)."""
        if self._servo is None:
            with self._servo_init_lock:
                if self._servo is None:
                    from .servo import SO101ContinuousServo, ServoConfig

                    resolved_cfg = self._servo_config
                    if resolved_cfg is None and self._gyroidd_url is not None:
                        resolved_cfg = ServoConfig(gyroidd_url=self._gyroidd_url)
                    self._servo = SO101ContinuousServo(self.arm, config=resolved_cfg)
        return self._servo

    @property
    def servo(self) -> SO101ContinuousServo:
        return self.get_servo()

    def _disarmed_servo_status(
        self,
        *,
        state: str = "disarmed",
        reason_code: str = "disarmed",
    ) -> dict[str, Any]:
        is_sim = str(getattr(self.arm, "mode", "live")).strip().lower() == "sim"
        cfg = self._servo_config
        return {
            "schema_version": "sim2claw.servo_status.v1",
            "state": state,
            "reason_code": reason_code,
            "running": False,
            "armed": False,
            "sim": is_sim,
            "supervised_enable": False,
            "control_hz": cfg.control_hz if cfg is not None else 30.0,
            "ttl_ms": cfg.ttl_ms if cfg is not None else 120.0,
            "tick_index": 0,
            "buffer_depth": 0,
        }

    @property
    def overhead_stream(self) -> SharedCameraStream | None:
        with self._streams_lock:
            return self.camera_streams.get("logitech_overhead")

    @property
    def wrist_stream(self) -> SharedCameraStream | None:
        with self._streams_lock:
            return self.camera_streams.get("innomaker_312")

    def _is_known_stream_camera(self, cam_id: str) -> bool:
        if cam_id in CAMERA_STREAM_PROFILES:
            return True
        return any(str(c.get("id", "")) == cam_id for c in self._get_cameras())

    def _ensure_reaper_locked(self) -> None:
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        self._reaper_stop_event.clear()
        self._reaper_thread = threading.Thread(
            target=self._reap_idle_streams_loop,
            name="camera-stream-reaper",
            daemon=True,
        )
        self._reaper_thread.start()

    def touch_camera_stream(self, cam_id: str) -> None:
        with self._streams_lock:
            if cam_id in self._owned_streams:
                self._stream_last_used[cam_id] = time.monotonic()

    def _acquire_stream_reader(self, cam_id: str) -> None:
        with self._streams_lock:
            if cam_id in self._owned_streams:
                self._stream_active_readers[cam_id] = self._stream_active_readers.get(cam_id, 0) + 1
                self._stream_last_used[cam_id] = time.monotonic()

    def _release_stream_reader(self, cam_id: str) -> None:
        with self._streams_lock:
            cur = self._stream_active_readers.get(cam_id, 0)
            if cur <= 1:
                self._stream_active_readers.pop(cam_id, None)
            else:
                self._stream_active_readers[cam_id] = cur - 1
            if cam_id in self._owned_streams:
                self._stream_last_used[cam_id] = time.monotonic()

    def get_or_start_camera_stream(self, cam_id: str) -> tuple[SharedCameraStream | None, bool]:
        """Return ``(stream, started_now)``, lazily starting an owned stream when enabled."""
        cid = str(cam_id)
        with self._streams_lock:
            existing = self.camera_streams.get(cid)
            if existing is not None:
                if cid in self._owned_streams:
                    self._stream_last_used[cid] = time.monotonic()
                return existing, False
            if not self._lazy_camera_streams_enabled or self._closed:
                return None, False

        if not self._is_known_stream_camera(cid):
            return None, False

        with self._streams_lock:
            if self._closed:
                return None, False
            existing = self.camera_streams.get(cid)
            if existing is not None:
                if cid in self._owned_streams:
                    self._stream_last_used[cid] = time.monotonic()
                return existing, False
            stream = SharedCameraStream(cid)
            stream.start(wait_first_s=0.0)
            self.camera_streams[cid] = stream
            self._owned_streams[cid] = stream
            self._stream_last_used[cid] = time.monotonic()
            self._ensure_reaper_locked()
            return stream, True

    def _reap_idle_streams_loop(self) -> None:
        check_interval = min(5.0, max(0.05, self.camera_idle_timeout_s / 4.0))
        while not self._reaper_stop_event.wait(timeout=check_interval):
            with self.state_lock:
                transfer_running = bool(self.transfer.get("running"))
            now = time.monotonic()
            to_stop: list[SharedCameraStream] = []
            should_exit = False
            with self._streams_lock:
                for cid, stream in list(self._owned_streams.items()):
                    if transfer_running or self._stream_active_readers.get(cid, 0) > 0:
                        self._stream_last_used[cid] = now
                        continue
                    try:
                        if stream.status().get("recording"):
                            self._stream_last_used[cid] = now
                            continue
                    except Exception:
                        pass
                    last_used = self._stream_last_used.get(cid, now)
                    if (now - last_used) >= self.camera_idle_timeout_s:
                        self._owned_streams.pop(cid, None)
                        self._stream_last_used.pop(cid, None)
                        if self.camera_streams.get(cid) is stream:
                            self.camera_streams.pop(cid, None)
                        to_stop.append(stream)
                if not self._owned_streams:
                    self._reaper_thread = None
                    should_exit = True
            for stream in to_stop:
                try:
                    stream.stop()
                except Exception:
                    pass
            if should_exit:
                return

    def _release_servo_motion_lock(self) -> None:
        with self._servo_lock_guard:
            if self._servo_holds_motion_lock:
                self._servo_holds_motion_lock = False
                try:
                    self.motion_lock.release()
                except RuntimeError:
                    pass

    def server_close(self) -> None:
        servo = self._servo
        try:
            if servo is not None and servo.running:
                servo.stop(reason="server_close")
        except Exception:
            self._release_servo_motion_lock()
        with self._streams_lock:
            self._closed = True
            owned = list(self._owned_streams.values())
            for cid, stream in list(self._owned_streams.items()):
                if self.camera_streams.get(cid) is stream:
                    self.camera_streams.pop(cid, None)
            self._owned_streams.clear()
            self._stream_last_used.clear()
            reaper = self._reaper_thread
            self._reaper_thread = None
        self._reaper_stop_event.set()
        if reaper is not None and reaper.is_alive() and reaper is not threading.current_thread():
            reaper.join(timeout=2.0)
        for stream in owned:
            try:
                stream.stop()
            except Exception:
                pass
        super().server_close()

    def get_board_calibration(self) -> BoardCalibration:
        with self.calibration_lock:
            return load_board_calibration(self.board_calibration_path)

    def reset_wrist_toggle(self) -> None:
        with self.state_lock:
            self.wrist_toggle = {
                "state": "rest",
                "rest_deg": None,
                "turned_deg": None,
                "angle_deg": float(self.wrist_toggle.get("angle_deg", 20.0)),
            }

    def _get_cameras(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self.state_lock:
            if self._camera_cache is not None and (now - self._camera_cache_ts) < CAMERA_LIST_TTL_S:
                return [dict(cam) for cam in self._camera_cache]
        cams = list_cameras()
        with self.state_lock:
            self._camera_cache = [dict(cam) for cam in cams]
            self._camera_cache_ts = time.monotonic()
        return [dict(cam) for cam in cams]

    def _release_profile_status(self) -> dict[str, Any] | None:
        # An optional local file must never break arm status or start a camera.
        try:
            from .wrist_observer import load_wrist_calibration

            wrist = (load_wrist_calibration() if self.wrist_observer is None
                     else self.wrist_observer.calibration)
            return release_profile_status(self.get_board_calibration().calibration_id, wrist.calibration_id)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return None

    def reconcile_startup_hold(self) -> bool:
        """Compare the hold record with the arm once. Return False if the arm could not be read."""
        try:
            arm_bus = getattr(self.arm, "bus", None)
            if getattr(self.arm, "connected", False) or (arm_bus is not None and arm_bus.is_connected()):
                self.powered_hold.reconcile_startup_arm_state(
                    self.arm.read_state(use_cache_if_busy=True).to_dict()
                )
        except Exception as exc:
            self.startup_hold_error = f"{type(exc).__name__}: {exc}"
            return False
        self.startup_hold_error = None
        return True

    def is_motion_busy(self) -> bool:
        with self.state_lock:
            transfer_running = bool(self.transfer.get("running"))
        return bool(self.arm.is_busy() or self.motion_lock.locked() or transfer_running)

    def inject_powered_hold_from_receipt(
        self,
        transfer: dict[str, Any],
        last_transfer: dict[str, Any] | None,
        arm_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Inject a transfer receipt + optional arm state and classify powered-hold status."""
        tr_copy = dict(transfer) if isinstance(transfer, dict) else {}
        lt_copy = dict(last_transfer) if isinstance(last_transfer, dict) else last_transfer
        with self.state_lock:
            self.transfer = tr_copy
            self.last_transfer = lt_copy
        resolved_arm = (
            dict(arm_state)
            if isinstance(arm_state, dict)
            else self.arm.read_state(use_cache_if_busy=True).to_dict()
        )
        return self.powered_hold.evaluate_transfer_receipt(
            tr_copy,
            lt_copy,
            resolved_arm,
            allow_auto_clear=True,
        )

    def snapshot_status(self) -> dict[str, Any]:
        arm_dict = self.arm.read_state(use_cache_if_busy=True).to_dict()
        powered_hold_snap = self.powered_hold.observe_arm_state(arm_dict)
        ownership_snap = self.ownership.snapshot()
        with self._streams_lock:
            active_streams = dict(self.camera_streams)
        cameras = [
            {
                **cam,
                "role": cam.get("role") or camera_role_label(str(cam.get("id", ""))),
                "shared_stream": str(cam.get("id", "")) in active_streams,
            }
            for cam in self._get_cameras()
        ]
        stream_statuses = {cid: st.status() for cid, st in active_streams.items()}
        with self.state_lock:
            wrist = dict(self.wrist_toggle)
            transfer = dict(self.transfer)
            last_transfer = dict(self.last_transfer) if isinstance(self.last_transfer, dict) else self.last_transfer
        servo = self._servo
        return {
            "boot_id": self.boot_id,
            "arm": arm_dict,
            "encoder_sample": self.arm.encoder_sample(),
            "cameras": cameras,
            "camera_streams": stream_statuses,
            "wrist_toggle": wrist,
            "transfer": transfer,
            "last_transfer": last_transfer,
            "release_profile": self._release_profile_status(),
            "busy": bool(self.arm.is_busy() or self.motion_lock.locked()),
            "command_owner": ownership_snap,
            "powered_hold": powered_hold_snap,
            "capabilities": {
                "servo_stream": True,
                "lazy_camera_streams": self._lazy_camera_streams_enabled,
                "timed_trajectory": True,
                "timed_motion_v1": True,
                "shadow_release_xy": True,
                "release_profile_v1": True,
                "integrated_centering_v1": True,
                "command_ownership_v1": True,
                "powered_hold_v1": True,
                "piece_aware_transfer_v1": True,
            },
            "servo": servo.status() if servo is not None else self._disarmed_servo_status(),
        }


class ControlHandler(BaseHTTPRequestHandler):
    server: ControlServer

    def log_message(self, fmt: str, *args: object) -> None:
        if args and str(args[1])[:1] in {"4", "5"}:
            super().log_message(fmt, *args)

    def _send(
        self,
        code: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(str(k), str(v))
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _json(self, code: int, payload: dict[str, Any]) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw.strip():
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _read_estop_details(self) -> dict[str, Any]:
        """Best-effort attribution for a stop that has already happened."""
        previous = self.connection.gettimeout()
        try:
            if int(self.headers.get("Content-Length") or "0") > ESTOP_BODY_MAX_BYTES:
                self.close_connection = True
                return {}
            self.connection.settimeout(ESTOP_BODY_TIMEOUT_S)
            return self._read_json()
        except Exception:
            self.close_connection = True
            return {}
        finally:
            self.connection.settimeout(previous)

    def _reject_if_estop(self) -> bool:
        if self.server.arm.is_estop_active():
            self._json(409, {"error": "E-STOP active — click WAKE to clear", "estop_triggered": True})
            return True
        return False

    def _check_ownership_guard(self) -> bool:
        own_err = self.server.ownership.authorize_motion(self.headers)
        if own_err is not None:
            self._json(409, own_err)
            return False
        return True

    def _check_motion_guards(self, path: str) -> bool:
        if not self._check_ownership_guard():
            return False
        if self.server.startup_hold_error is not None and not self.server.reconcile_startup_hold():
            self._json(409, {
                "ok": False,
                "error_code": "arm_state_unread_since_startup",
                "error": (
                    "The arm's state has not been read since the controller started, so it may be "
                    f"holding a piece ({self.server.startup_hold_error})."
                ),
            })
            return False
        if self.server.powered_hold.is_active:
            arm_dict = self.server.arm.read_state(use_cache_if_busy=True).to_dict()
            hold_err = self.server.powered_hold.authorize_motion(path, self.headers, arm_state=arm_dict)
            if hold_err is not None:
                self._json(409, hold_err)
                return False
        return True

    def _handle_ownership_claim(self, body: dict[str, Any]) -> None:
        hdrs = extract_ownership_headers(self.headers)
        code, payload = self.server.ownership.claim(
            owner_id=body.get("owner_id") if "owner_id" in body else hdrs["owner_id"],
            client_kind=body.get("client_kind") if "client_kind" in body else hdrs["client_kind"],
            session_id=body.get("session_id"),
            ttl_s=body.get("ttl_s"),
            reason=body.get("reason"),
            expected_epoch=body.get("expected_epoch"),
            owner_token=body.get("owner_token") if "owner_token" in body else hdrs["owner_token"],
            boot_id=body.get("boot_id") if "boot_id" in body else hdrs["boot_id"],
        )
        self._json(code, payload)

    def _handle_ownership_release(self, body: dict[str, Any]) -> None:
        hdrs = extract_ownership_headers(self.headers)
        code, payload = self.server.ownership.release(
            owner_id=body.get("owner_id") if "owner_id" in body else hdrs["owner_id"],
            owner_token=body.get("owner_token") if "owner_token" in body else hdrs["owner_token"],
            epoch=body.get("epoch") if "epoch" in body else hdrs["owner_epoch"],
            reason=body.get("reason"),
            boot_id=body.get("boot_id") if "boot_id" in body else hdrs["boot_id"],
        )
        self._json(code, payload)

    def _handle_ownership_handoff(self, body: dict[str, Any]) -> None:
        hdrs = extract_ownership_headers(self.headers)
        code, payload = self.server.ownership.handoff(
            from_owner_id=body.get("from_owner_id"),
            from_token=body.get("from_token"),
            to_owner_id=body.get("to_owner_id"),
            to_client_kind=body.get("to_client_kind"),
            to_session_id=body.get("to_session_id"),
            ttl_s=body.get("ttl_s"),
            reason=body.get("reason"),
            force=body.get("force", False),
            expected_epoch=body.get("expected_epoch"),
            boot_id=body.get("boot_id") if "boot_id" in body else hdrs["boot_id"],
            is_busy=self.server.is_motion_busy(),
        )
        self._json(code, payload)

    def _handle_powered_hold_recovery_begin(self, body: dict[str, Any]) -> None:
        if not self._check_ownership_guard():
            return
        rec_hdrs = extract_recovery_headers(self.headers)
        code, payload = self.server.powered_hold.begin_recovery(
            incident_id=body.get("incident_id") if "incident_id" in body else rec_hdrs["incident_id"],
            operator_id=body.get("operator_id"),
            reason=body.get("reason"),
            ttl_s=body.get("ttl_s"),
            boot_id=body.get("boot_id") if "boot_id" in body else rec_hdrs["boot_id"],
        )
        self._json(code, payload)

    def _handle_powered_hold_clear(self, body: dict[str, Any]) -> None:
        if not self._check_ownership_guard():
            return
        rec_hdrs = extract_recovery_headers(self.headers)
        arm_dict = self.server.arm.read_state(use_cache_if_busy=True).to_dict()
        code, payload = self.server.powered_hold.clear(
            incident_id=body.get("incident_id") if "incident_id" in body else rec_hdrs["incident_id"],
            mode=body.get("mode"),
            operator_id=body.get("operator_id"),
            check_id=body.get("check_id"),
            recovery_token=(
                body.get("recovery_token")
                if "recovery_token" in body
                else rec_hdrs["recovery_token"]
            ),
            boot_id=body.get("boot_id") if "boot_id" in body else rec_hdrs["boot_id"],
            note=body.get("note"),
            arm_state=arm_dict,
        )
        self._json(code, payload)

    def _acquire_motion(self) -> bool:
        return not self.server.arm.is_busy() and self.server.motion_lock.acquire(blocking=False)

    def _run_motion(self, fn: Callable[[], dict[str, Any]], *, reject_if_estop: bool = True) -> None:
        if reject_if_estop and self._reject_if_estop():
            return
        if not self._acquire_motion():
            return self._json(409, {"error": "Arm busy"})
        try:
            payload = fn()
        except (KeyError, TypeError, ValueError) as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            return self._json(500, {"error": str(exc)})
        finally:
            self.server.motion_lock.release()
        self._json(200, payload)

    def _wrist_toggle(self, body: dict[str, Any]) -> dict[str, Any]:
        angle_deg = float(body.get("angle_deg", 20.0))
        duration_s = float(body.get("duration_s", 0.8))
        cur = self.server.arm.read_state().positions["wrist_roll"]
        with self.server.state_lock:
            mode = self.server.wrist_toggle["state"]
            saved_rest = self.server.wrist_toggle["rest_deg"]

        if mode == "rest" or saved_rest is None:
            st = self.server.arm.step_joint(
                "wrist_roll", angle_deg, duration_s=duration_s, single_joint_only=True, hold=True
            )
            wt = {"state": "turned", "rest_deg": cur, "turned_deg": st.positions["wrist_roll"], "angle_deg": angle_deg}
        else:
            st = self.server.arm.step_joint(
                "wrist_roll", float(saved_rest) - cur, duration_s=duration_s, single_joint_only=True, hold=True
            )
            wt = {"state": "rest", "rest_deg": float(saved_rest), "turned_deg": None, "angle_deg": angle_deg}

        with self.server.state_lock:
            self.server.wrist_toggle = wt
        return {"ok": True, "arm": st.to_dict(), "wrist_toggle": dict(wt)}

    def _start_transfer(self, body: dict[str, Any]) -> None:
        from_sq = str(body.get("from_sq", "C1")).strip().upper()
        to_sq = str(body.get("to_sq", "C2")).strip().upper()
        return_to_park = bool(body.get("return_to_park", True))
        speed_scale = float(body.get("speed_scale", 1.0))
        observed = bool(body.get("observed", False))
        compensate_in_hand = bool(body.get("compensate_in_hand", True))
        shadow_xy = body.get("shadow_release_xy", False)
        release_profile = body.get("release_profile")
        if release_profile is not None and (
            not isinstance(release_profile, str) or not release_profile.strip() or shadow_xy
            or body.get("observed") is not True or body.get("use_wrist") is not True
            or body.get("compensate_in_hand", True) is not True
        ):
            return self._json(400, {"error": "release_profile requires guided measurement and no shadow mode"})
        if not isinstance(shadow_xy, bool) or (shadow_xy and (
            body.get("observed") is not True or body.get("use_wrist") is not True
            or body.get("compensate_in_hand", True) is not True
        )):
            return self._json(400, {"error": "shadow_release_xy must be boolean and requires observed, use_wrist and in-hand measurement"})
        record_video = bool(body.get("record_video", False))
        evidence_dir = body.get("evidence_dir")
        use_wrist = bool(body.get("use_wrist", True))
        if from_sq not in VALID_SQUARES or to_sq not in VALID_SQUARES:
            return self._json(400, {"error": f"Invalid square(s): {from_sq!r} -> {to_sq!r}"})
        center = body.get("center_piece", False)
        auto_center = body.get("auto_center", False)
        start = body.get("center_start")
        if type(auto_center) is not bool or (auto_center and (
            center or shadow_xy or release_profile is None
            or body.get("observed") is not True or body.get("use_wrist") is not True
            or body.get("return_to_park", True) is not True
            or body.get("compensate_in_hand", True) is not True
        )):
            return self._json(400, {"error": "auto_center must be boolean and requires guided release_profile transfer with park"})
        if auto_center and to_sq not in (self.server._release_profile_status() or {}).get("center_squares", []):
            return self._json(400, {"error": "Missing CenterPiece calibration for auto_center destination"})
        if start is not None:
            from .chess_transfer import D1_STARTS
            if center is not True or from_sq != "D1" or not isinstance(start, str) or start not in D1_STARTS:
                return self._json(400, {"error": "Invalid D1 benchmark start"})
        if type(center) is not bool or (center and (
            to_sq != from_sq or body.get("observed") is not True
            or body.get("use_wrist") is not True or body.get("return_to_park", True) is not True
            or body.get("compensate_in_hand", True) is not True or shadow_xy or release_profile
            or not 0 < speed_scale <= 0.6
        )):
            return self._json(400, {"error": "CenterPiece requires guided same-square motion, park and speed <= 0.6"})
        if center and from_sq not in (self.server._release_profile_status() or {}).get("center_squares", []):
            return self._json(400, {"error": "Missing CenterPiece calibration"})
        expected = body.get("expected_transfer_start")
        if "expected_transfer_start" in body and (
            not center or type(expected) not in (int, float) or not 0 < expected < float("inf")
        ):
            return self._json(400, {"error": "Invalid preceding transfer"})
        if from_sq == to_sq and not center:
            return self._json(400, {"error": f"Source and destination squares must differ ({from_sq})"})
        if speed_scale <= 0:
            return self._json(400, {"error": "speed_scale must be > 0"})

        # Piece-aware transfer validation (fail-closed BEFORE acquiring motion lock or waking arm).
        piece_family_raw = body.get("piece_family")
        piece_spec_raw = body.get("piece_spec")
        attempt_kind_raw = body.get("attempt_kind")
        adaptation_step_raw = body.get("adaptation_step", 0)
        try:
            resolved_attempt_kind, resolved_adaptation_step = normalize_attempt_kind(
                attempt_kind_raw, adaptation_step_raw
            )
            resolved_piece_spec = resolve_piece_transfer_spec(
                piece_family=piece_family_raw,
                piece_spec=piece_spec_raw,
                release_profile=release_profile,
                attempt_kind=resolved_attempt_kind,
                adaptation_step=resolved_adaptation_step,
            )
        except PawnOnlyProfileMismatchError as exc:
            return self._json(400, {"ok": False, "error_code": exc.code, "error": str(exc)})
        except (TypeError, ValueError) as exc:
            return self._json(400, {"ok": False, "error_code": "invalid_piece_spec", "error": str(exc)})

        if resolved_piece_spec is not None and resolved_piece_spec.is_non_pawn:
            if not observed:
                return self._json(
                    400,
                    {
                        "ok": False,
                        "error_code": "non_pawn_requires_observed_transfer",
                        "error": f"Non-pawn piece_family={resolved_piece_spec.piece_family!r} requires observed=true.",
                    },
                )
            if center or auto_center:
                return self._json(
                    400,
                    {
                        "ok": False,
                        "error_code": "pawn_only_centering_forbidden_for_non_pawn",
                        "error": f"Pawn-only CenterPiece/auto_center is forbidden for piece_family={resolved_piece_spec.piece_family!r}.",
                    },
                )

        if self._reject_if_estop():
            return
        if not self._acquire_motion():
            return self._json(409, {"error": "Arm busy"})

        if expected is not None:
            # The motion lock prevents a new transfer until our worker finishes.
            with self.server.state_lock:
                prior = self.server.transfer
                matches = (prior.get("started_at") == expected and prior.get("to_sq") == from_sq
                           and prior.get("running") is False and prior.get("finished_at") is not None)
            if not matches:
                self.server.motion_lock.release()
                return self._json(409, {"error": "Preceding transfer changed"})

        self.server.reset_wrist_toggle()
        info = {
            "running": True,
            "from_sq": from_sq,
            "to_sq": to_sq,
            "observed": observed,
            "compensate_in_hand": compensate_in_hand,
            "shadow_release_xy": shadow_xy,
            **({"center_piece": True} if center else {}),
            **({"auto_center": True} if auto_center else {}),
            **({"center_start": start} if start else {}),
            **({"release_profile": release_profile} if release_profile is not None else {}),
            "piece_family": resolved_piece_spec.piece_family if resolved_piece_spec is not None else "pawn",
            **({"piece_profile_id": resolved_piece_spec.profile_id} if resolved_piece_spec is not None else {}),
            "attempt_kind": resolved_attempt_kind,
            "adaptation_step": resolved_adaptation_step,
            "record_video": record_video,
            "started_at": time.time(),
            "error": None,
        }
        with self.server.state_lock:
            self.server.transfer = dict(info)

        def display_grasp(sample: dict[str, Any] | None) -> None:
            with self.server.state_lock:
                current = self.server.transfer
                if current.get("running") and current.get("started_at") == info["started_at"]:
                    current["wrist_grasp"] = sample

        def _worker() -> None:
            try:
                board_cal = self.server.get_board_calibration()
                if observed:
                    obs = self.server.observer
                    ov_stream = self.server.overhead_stream
                    if obs is None and ov_stream is None:
                        ov_stream, _ = self.server.get_or_start_camera_stream("logitech_overhead")
                    if obs is None and ov_stream is not None:
                        from .board_observer import GyroidBoardObserver

                        obs = GyroidBoardObserver(
                            board_cal=board_cal,
                            shared_stream=ov_stream,
                        )
                    wr_stream = self.server.wrist_stream
                    if use_wrist and self.server.wrist_observer is None and wr_stream is None:
                        wr_stream, _ = self.server.get_or_start_camera_stream("innomaker_312")
                    extra_kwargs: dict[str, Any] = {}
                    if wr_stream is not None:
                        extra_kwargs["wrist_stream"] = wr_stream
                    if ov_stream is not None:
                        extra_kwargs["overhead_stream"] = ov_stream
                    if self.server.wrist_observer is not None:
                        extra_kwargs["wrist_observer"] = self.server.wrist_observer
                    if "use_wrist" in body or wr_stream is not None or self.server.wrist_observer is not None:
                        extra_kwargs["use_wrist"] = use_wrist
                    if center:
                        extra_kwargs["center_piece"] = True
                        extra_kwargs["center_start"] = start
                    if shadow_xy:
                        extra_kwargs["shadow_release_xy"] = True
                    if release_profile is not None:
                        extra_kwargs["release_profile"] = release_profile
                    if auto_center:
                        extra_kwargs["auto_center"] = True
                    if resolved_piece_spec is not None:
                        extra_kwargs["piece_family"] = resolved_piece_spec.piece_family
                        extra_kwargs["piece_spec"] = resolved_piece_spec
                    elif piece_family_raw is not None:
                        extra_kwargs["piece_family"] = str(piece_family_raw)
                    if attempt_kind_raw is not None or resolved_adaptation_step > 0 or resolved_piece_spec is not None:
                        extra_kwargs["attempt_kind"] = resolved_attempt_kind
                        extra_kwargs["adaptation_step"] = resolved_adaptation_step
                    res = run_observed_transfer(
                        self.server.arm,
                        display_grasp=display_grasp,
                        from_sq=from_sq,
                        to_sq=to_sq,
                        observer=obs,
                        board_cal=board_cal,
                        return_to_park=return_to_park,
                        speed_scale=speed_scale,
                        compensate_in_hand=compensate_in_hand,
                        evidence_dir=evidence_dir,
                        record_video=record_video,
                        **extra_kwargs,
                    )
                else:
                    res = run_transfer(
                        self.server.arm,
                        from_sq=from_sq,
                        to_sq=to_sq,
                        return_to_park=return_to_park,
                        speed_scale=speed_scale,
                        board_cal=board_cal,
                    )
                err = (
                    None
                    if (not isinstance(res, dict) or res.get("ok", True))
                    else str(res.get("error") or "Transfer aborted")
                )
                finished_transfer = {**info, "running": False, "finished_at": time.time(), "error": err}
                with self.server.state_lock:
                    self.server.last_transfer = res
                    self.server.transfer = dict(finished_transfer)
                arm_snap = self.server.arm.read_state(use_cache_if_busy=True).to_dict()
                self.server.powered_hold.evaluate_transfer_receipt(
                    finished_transfer,
                    res if isinstance(res, dict) else None,
                    arm_snap,
                    allow_auto_clear=False,
                )
            except Exception as exc:
                failed_receipt = {"ok": False, "from_sq": from_sq, "to_sq": to_sq, "error": str(exc)}
                finished_transfer = {**info, "running": False, "finished_at": time.time(), "error": str(exc)}
                with self.server.state_lock:
                    self.server.last_transfer = failed_receipt
                    self.server.transfer = dict(finished_transfer)
                arm_snap = self.server.arm.read_state(use_cache_if_busy=True).to_dict()
                self.server.powered_hold.evaluate_transfer_receipt(
                    finished_transfer,
                    failed_receipt,
                    arm_snap,
                    allow_auto_clear=False,
                )
            finally:
                if observed:
                    self.server.touch_camera_stream("logitech_overhead")
                    self.server.touch_camera_stream("innomaker_312")
                self.server.motion_lock.release()

        threading.Thread(target=_worker, name=f"transfer-{from_sq}-{to_sq}", daemon=True).start()
        self._json(202, {"ok": True, "started": True, "transfer": info})

    def _handle_calibration_trim(self, body: dict[str, Any]) -> None:
        try:
            with self.server.calibration_lock:
                if bool(body.get("reset", False)):
                    updated = baseline_board_calibration()
                    save_board_calibration(updated, self.server.board_calibration_path)
                    clear_ik_cache()
                    return self._json(
                        200,
                        {
                            "ok": True,
                            "reset": True,
                            "calibration": updated.to_dict(),
                            "audit": audit_calibration_consistency(updated),
                        },
                    )
                cur = load_board_calibration(self.server.board_calibration_path)
                updated = cur.apply_board_delta(
                    df_mm=float(body.get("df_mm", 0.0)),
                    dr_mm=float(body.get("dr_mm", 0.0)),
                    dz_mm=float(body.get("dz_mm", 0.0)),
                    dyaw_deg=float(body.get("dyaw_deg", 0.0)),
                    reason=str(body.get("reason", "manual_trim")),
                    force=bool(body.get("force", False)),
                )
                save_board_calibration(updated, self.server.board_calibration_path)
                clear_ik_cache()
            self._json(
                200,
                {
                    "ok": True,
                    "calibration": updated.to_dict(),
                    "audit": audit_calibration_consistency(updated),
                },
            )
        except (KeyError, TypeError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _handle_calibration_recalibrate(self, body: dict[str, Any]) -> None:
        try:
            raw_pairs = body.get("pairs")
            if not isinstance(raw_pairs, list) or not raw_pairs:
                raise ValueError("pairs must be a non-empty list")
            parsed_pairs: list[tuple[list[float], list[float]]] = []
            for item in raw_pairs:
                if isinstance(item, dict):
                    exp = item["expected_fr_mm"]
                    obs = item["observed_fr_mm"]
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    exp, obs = item[0], item[1]
                else:
                    raise ValueError(
                        "Each pair must be {'expected_fr_mm': [f, r], 'observed_fr_mm': [f, r]}"
                    )
                parsed_pairs.append(([float(exp[0]), float(exp[1])], [float(obs[0]), float(obs[1])]))

            with self.server.calibration_lock:
                cur = load_board_calibration(self.server.board_calibration_path)
                updated, fit_report = cur.fit_board_delta_from_correspondences(
                    parsed_pairs,
                    allow_rotation=bool(body.get("allow_rotation", True)),
                    max_residual_mm=float(body.get("max_residual_mm", 3.0)),
                    anchor_square=str(body.get("anchor_square", "C2")),
                    reason=str(body.get("reason", "api_recalibrate")),
                    force=bool(body.get("force", False)),
                )
                save_board_calibration(updated, self.server.board_calibration_path)
                clear_ik_cache()
            self._json(
                200,
                {
                    "ok": True,
                    "fit": fit_report,
                    "calibration": updated.to_dict(),
                    "audit": audit_calibration_consistency(updated),
                },
            )
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _build_servo_config(self, body: dict[str, Any]) -> ServoConfig:
        from .servo import ServoConfig

        base = self.server.get_servo().config
        kwargs: dict[str, Any] = {
            "control_hz": base.control_hz,
            "ttl_ms": base.ttl_ms,
            "max_tcp_speed_m_s": base.max_tcp_speed_m_s,
            "max_step_m": base.max_step_m,
            "max_joint_step_deg": base.max_joint_step_deg,
            "max_grip_rate_per_s": base.max_grip_rate_per_s,
            "min_confidence": base.min_confidence,
            "min_grip_confidence": base.min_grip_confidence,
            "max_reach_m": base.max_reach_m,
            "workspace_min_m": base.workspace_min_m,
            "workspace_max_m": base.workspace_max_m,
            "use_collision_bounds": base.use_collision_bounds,
            "gripper_closed_pct": base.gripper_closed_pct,
            "gripper_open_pct": base.gripper_open_pct,
            "min_depth_confidence": base.min_depth_confidence,
            "auto_degrade_rgbd_on_depth_dropout": base.auto_degrade_rgbd_on_depth_dropout,
            "fallback_2d_axis_mask": base.fallback_2d_axis_mask,
            "allowed_source_id": base.allowed_source_id,
            "gyroidd_url": base.gyroidd_url,
            "gyroidd_workcell_id": base.gyroidd_workcell_id,
            "gyroidd_token": base.gyroidd_token,
            "gyroidd_emit_interval_s": base.gyroidd_emit_interval_s,
            "gyroidd_timeout_s": base.gyroidd_timeout_s,
            "gyroidd_actor_id": base.gyroidd_actor_id,
            "gyroidd_interface": base.gyroidd_interface,
        }
        float_fields = (
            "control_hz",
            "ttl_ms",
            "max_tcp_speed_m_s",
            "max_step_m",
            "max_joint_step_deg",
            "max_grip_rate_per_s",
            "min_confidence",
            "min_grip_confidence",
            "max_reach_m",
            "gripper_closed_pct",
            "gripper_open_pct",
            "min_depth_confidence",
            "gyroidd_emit_interval_s",
            "gyroidd_timeout_s",
        )
        for key in float_fields:
            if key in body and body[key] is not None:
                if isinstance(body[key], bool):
                    raise ValueError(f"{key} must be numeric, not bool")
                kwargs[key] = float(body[key])

        for key in ("use_collision_bounds", "auto_degrade_rgbd_on_depth_dropout"):
            if key in body and body[key] is not None:
                if type(body[key]) is not bool:
                    raise ValueError(f"{key} must be a boolean")
                kwargs[key] = body[key]

        for key in ("workspace_min_m", "workspace_max_m"):
            if key in body:
                if body[key] is None:
                    kwargs[key] = None
                else:
                    seq = body[key]
                    if not isinstance(seq, list) or len(seq) != 3 or any(isinstance(v, bool) for v in seq):
                        raise ValueError(f"{key} must be a 3-element numeric list")
                    kwargs[key] = (float(seq[0]), float(seq[1]), float(seq[2]))

        if "fallback_2d_axis_mask" in body and body["fallback_2d_axis_mask"] is not None:
            mask = body["fallback_2d_axis_mask"]
            if not isinstance(mask, list) or len(mask) != 3 or any(type(v) is not bool for v in mask):
                raise ValueError("fallback_2d_axis_mask must be a 3-element boolean list")
            kwargs["fallback_2d_axis_mask"] = (mask[0], mask[1], mask[2])

        for key in ("allowed_source_id", "gyroidd_url", "gyroidd_token", "gyroidd_actor_id", "gyroidd_interface"):
            if key in body:
                kwargs[key] = None if body[key] is None else str(body[key])
        if "gyroidd_workcell_id" in body and body["gyroidd_workcell_id"] is not None:
            kwargs["gyroidd_workcell_id"] = str(body["gyroidd_workcell_id"])

        return ServoConfig(**kwargs)

    def _handle_servo_start(self, body: dict[str, Any]) -> None:
        supervised_enable = body.get("supervised_enable", True)
        if type(supervised_enable) is not bool:
            return self._json(400, {"ok": False, "error": "supervised_enable must be a boolean"})
        run_loop = body.get("run_loop", True)
        if type(run_loop) is not bool:
            return self._json(400, {"ok": False, "error": "run_loop must be a boolean"})
        if self._reject_if_estop():
            return

        servo = self.server.get_servo()
        try:
            cfg = self._build_servo_config(body)
        except (TypeError, ValueError) as exc:
            return self._json(400, {"ok": False, "error": str(exc)})

        if not self._acquire_motion():
            return self._json(409, {"error": "Arm busy", "servo": servo.status()})

        with self.server._servo_lock_guard:
            self.server._servo_holds_motion_lock = True
        try:
            self.server.reset_wrist_toggle()
            snap = servo.start(
                supervised_enable=supervised_enable,
                config=cfg,
                run_loop=run_loop,
                on_stop=self.server._release_servo_motion_lock,
            )
        except (KeyError, TypeError, ValueError) as exc:
            self.server._release_servo_motion_lock()
            return self._json(400, {"ok": False, "error": str(exc)})
        except RuntimeError as exc:
            self.server._release_servo_motion_lock()
            return self._json(409, {"ok": False, "error": str(exc), "servo": servo.status()})
        except Exception as exc:
            self.server._release_servo_motion_lock()
            return self._json(500, {"ok": False, "error": str(exc)})

        self._json(200, {"ok": True, **snap, "servo": snap})

    def _handle_servo_intent(self, body: dict[str, Any]) -> None:
        from .servo import ServoIntentError

        wait_for_tick = body.get("wait_for_tick", True)
        if type(wait_for_tick) is not bool:
            return self._json(400, {"ok": False, "error": "wait_for_tick must be a boolean"})
        intent_payload = body["intent"] if isinstance(body.get("intent"), dict) else body
        servo = self.server.get_servo()
        if not servo.running:
            return self._json(
                409,
                {
                    "ok": False,
                    "error": f"Servo is not active (state={servo.state!r})",
                    "servo": servo.status(),
                },
            )
        tick_before = int(servo.status()["tick_index"])
        try:
            receipt = servo.submit_intent(intent_payload)
        except (ServoIntentError, KeyError, TypeError, ValueError) as exc:
            return self._json(400, {"ok": False, "error": str(exc)})
        except RuntimeError as exc:
            return self._json(409, {"ok": False, "error": str(exc), "servo": servo.status()})

        if receipt.accepted and wait_for_tick:
            if servo._loop_thread is not None:
                timeout_s = max(0.08, 2.5 / servo.config.control_hz)
                snap = servo.wait_for_next_tick(tick_before, timeout_s=timeout_s)
            else:
                snap = servo.step()
        else:
            snap = servo.status()

        self._json(
            200,
            {
                "ok": True,
                "accepted": receipt.accepted,
                "reason": receipt.reason,
                "seq": receipt.seq,
                "overwrote_pending": receipt.overwrote_pending,
                **snap,
                "servo": snap,
            },
        )

    def _handle_servo_stop(self, body: dict[str, Any]) -> None:
        reason = str(body.get("reason") or "stopped")
        snap = self.server.get_servo().stop(reason=reason)
        self._json(200, {"ok": True, **snap, "servo": snap})

    def do_GET(self) -> None:
        try:
            path = urlsplit(self.path).path
            if path in UI_ROUTES:
                return self._send(200, UI_HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/encoder-history":
                return self._json(200, self.server.arm.encoder_history())
            if path == "/api/status":
                return self._json(200, self.server.snapshot_status())
            if path == "/api/ownership":
                snap = self.server.ownership.snapshot()
                return self._json(200, {"ok": True, **snap, "command_owner": snap})
            if path == "/api/powered-hold":
                arm_dict = self.server.arm.read_state(use_cache_if_busy=True).to_dict()
                snap = self.server.powered_hold.observe_arm_state(arm_dict)
                return self._json(200, {"ok": True, **snap, "powered_hold": snap})
            if path == "/api/servo/status":
                snap = self.server.get_servo().status()
                return self._json(200, {"ok": True, **snap, "servo": snap})
            if path == "/api/calibration":
                cal = self.server.get_board_calibration()
                return self._json(
                    200,
                    {
                        "ok": True,
                        "calibration": cal.to_dict(),
                        "audit": audit_calibration_consistency(cal),
                    },
                )
            if path.startswith("/api/camera/") and path.endswith(".jpg"):
                cam_id = unquote(path[len("/api/camera/") : -len(".jpg")])
                if not cam_id or "/" in cam_id or ".." in cam_id:
                    return self._json(400, {"error": "Invalid camera id"})
                stream, started_now = self.server.get_or_start_camera_stream(cam_id)
                if stream is not None:
                    max_age = 6.0
                    frame = stream.latest_frame(max_age_s=max_age)
                    if frame is None and stream.is_running:
                        frame = stream.wait_for_fresh_frame(
                            after_mono=time.monotonic() - max_age,
                            timeout_s=2.5 if started_now else 0.6,
                        )
                    if frame is not None and not 0 <= time.monotonic() - frame.t_exposure_mono <= max_age:
                        frame = None
                    self.server.touch_camera_stream(cam_id)
                    if frame is None:
                        self.send_response(204)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("X-Stream-Shared", "1")
                        self.end_headers()
                        return
                    return self._send(
                        200,
                        frame.jpeg,
                        "image/jpeg",
                        extra_headers={
                            "X-Camera-Id": frame.camera_id,
                            "X-Camera-Role": stream.role,
                            "X-Frame-Seq": str(frame.seq),
                            "X-Frame-Exposure-Mono": f"{frame.t_exposure_mono:.6f}",
                            "X-Frame-Wall": f"{frame.t_wall:.3f}",
                            "X-Stream-Shared": "1",
                        },
                    )
                jpeg = capture_jpeg(cam_id)
                if not jpeg:
                    self.send_response(204)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                return self._send(200, jpeg, "image/jpeg")
            if path.startswith("/api/camera/") and (path.endswith(".mjpg") or path.endswith("/stream")):
                suffix = ".mjpg" if path.endswith(".mjpg") else "/stream"
                cam_id = unquote(path[len("/api/camera/") : -len(suffix)])
                if not cam_id or "/" in cam_id or ".." in cam_id:
                    return self._json(400, {"error": "Invalid camera id"})
                stream, _ = self.server.get_or_start_camera_stream(cam_id)
                if stream is None:
                    return self._json(404, {"error": f"No live shared stream for {cam_id}"})
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Stream-Shared", "1")
                self.end_headers()
                if self.command == "HEAD":
                    return
                self.server._acquire_stream_reader(cam_id)
                try:
                    last_seq = 0
                    while True:
                        frame = stream.wait_for_fresh_frame(after_seq=last_seq, timeout_s=2.0)
                        if frame is None:
                            if not stream.is_running:
                                break
                            continue
                        last_seq = frame.seq
                        self.server.touch_camera_stream(cam_id)
                        part = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(frame.jpeg)}\r\n".encode("ascii")
                            + f"X-Frame-Seq: {frame.seq}\r\n".encode("ascii")
                            + f"X-Frame-Wall: {frame.t_wall:.3f}\r\n\r\n".encode("ascii")
                            + frame.jpeg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                finally:
                    self.server._release_stream_reader(cam_id)
                return
            self._json(404, {"error": "Not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_HEAD = do_GET

    def _follow_trajectory(self, body: dict[str, Any]) -> None:
        from .trajectory import Rejected, follow

        # EOF on this exact connection cancels motion. A buffering HTTP proxy
        # cannot preserve cancellation and strips this hop-by-hop agreement.
        if (self.client_address[0] != "127.0.0.1"
                or self.headers.get("Connection", "").lower() != "close, x-sim2claw-stream"
                or self.headers.get("X-Sim2Claw-Stream") != "1"):
            return self._json(403, {"error": "Expected a local trajectory stream"})
        if self._reject_if_estop():
            return
        if not self._acquire_motion():
            return self._json(409, {"error": "Arm busy"})
        try:
            self.close_connection = True
            self.connection.settimeout(0.5)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()

            def emit(row: dict) -> None:
                self.wfile.write(json.dumps(row, allow_nan=False).encode() + b"\n")

            def cancelled() -> bool:
                # The only permitted client event after a complete request is cancellation (EOF).
                return bool(select.select([self.connection], [], [], 0)[0])

            try:
                trace = follow(self.server.arm, body, emit, cancelled)
            except Rejected as exc:
                emit({"code": exc.code, "reason": str(exc)})
            except Exception as exc:
                emit({"code": -1, "reason": str(exc)})
            else:
                emit({"code": 0, "reason": "Measured goal reached", "trace": trace})
        finally:
            self.server.motion_lock.release()

    def do_POST(self) -> None:
        try:
            path = urlsplit(self.path).path
            arm = self.server.arm
            if path == "/api/estop":
                # Stop first. Nothing the client sends, or fails to send, may delay this,
                # and a servo error must not keep the arm from stopping.
                servo = self.server._servo
                try:
                    servo_snap = (
                        servo.estop()
                        if servo is not None
                        else self.server._disarmed_servo_status(state="stopped", reason_code="estop")
                    )
                finally:
                    st = arm.estop()
                self.server.reset_wrist_toggle()
                hdrs = extract_ownership_headers(self.headers)
                body_info = self._read_estop_details()
                actor_id = (
                    body_info.get("actor_id")
                    or body_info.get("owner_id")
                    or hdrs["owner_id"]
                    or hdrs["client_kind"]
                    or "anonymous"
                )
                estop_reason = body_info.get("reason") or "estop"
                own_snap = self.server.ownership.record_estop(
                    actor_id=actor_id,
                    client_kind=hdrs["client_kind"],
                    reason=estop_reason,
                )
                hold_snap = self.server.powered_hold.on_estop(actor_id=str(actor_id))
                with self.server.state_lock:
                    wt = dict(self.server.wrist_toggle)
                return self._json(
                    200,
                    {
                        "ok": True,
                        "arm": st.to_dict(),
                        "wrist_toggle": wt,
                        "servo": servo_snap,
                        "command_owner": own_snap,
                        "powered_hold": hold_snap,
                    },
                )

            try:
                body = self._read_json()
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                return self._json(400, {"error": f"Invalid JSON: {exc}"})

            if path == "/api/ownership/claim":
                return self._handle_ownership_claim(body)
            if path == "/api/ownership/release":
                return self._handle_ownership_release(body)
            if path == "/api/ownership/handoff":
                return self._handle_ownership_handoff(body)
            if path == "/api/powered-hold/recovery/begin":
                return self._handle_powered_hold_recovery_begin(body)
            if path == "/api/powered-hold/clear":
                return self._handle_powered_hold_clear(body)

            if path == "/api/encoder-timing":
                from .trajectory import probe_encoder_clock

                if self.client_address[0] != "127.0.0.1" or self.headers.get("X-Sim2Claw-Probe") != "1":
                    return self._json(403, {"error": "Local diagnostic only"})
                return self._run_motion(lambda: probe_encoder_clock(arm))
            if path == "/api/trajectory":
                if not self._check_motion_guards(path):
                    return
                return self._follow_trajectory(body)
            if path == "/api/wake":
                if not self._check_motion_guards(path):
                    return
                self._run_motion(
                    lambda: {"ok": True, "arm": arm.wake(
                        joints=body.get("joints"), torque_ramp_s=float(body.get("torque_ramp_s", 0.4))
                    ).to_dict()},
                    reject_if_estop=False,
                )
            elif path == "/api/sleep":
                if not self._check_motion_guards(path):
                    return
                self._run_motion(
                    lambda: (self.server.reset_wrist_toggle(), {"ok": True, "arm": arm.sleep(
                        soft_ramp_s=float(body.get("soft_ramp_s", 1.0)), use_damping=bool(body.get("use_damping", True))
                    ).to_dict()})[1],
                    reject_if_estop=False,
                )
            elif path == "/api/park":
                if not self._check_motion_guards(path):
                    return
                self._run_motion(lambda: (self.server.reset_wrist_toggle(), {"ok": True, "arm": arm.park(
                    duration_s=float(body.get("duration_s", 2.0)), soft_ramp_s=float(body.get("soft_ramp_s", 1.2))
                ).to_dict()})[1])
            elif path == "/api/unfold":
                if not self._check_motion_guards(path):
                    return
                self._run_motion(lambda: (self.server.reset_wrist_toggle(), {"ok": True, "arm": arm.unfold(
                    duration_s=float(body.get("duration_s", 1.8))
                ).to_dict()})[1])
            elif path == "/api/step":
                if not self._check_motion_guards(path):
                    return
                self._run_motion(lambda: {"ok": True, "arm": arm.step_joint(
                    str(body["joint"]), float(body["delta"]),
                    duration_s=float(body.get("duration_s", 0.5)),
                    single_joint_only=bool(body.get("single_joint_only", False)),
                    hold=bool(body.get("hold", True)),
                ).to_dict()})
            elif path == "/api/move":
                if not self._check_motion_guards(path):
                    return
                def _move() -> dict[str, Any]:
                    raw_targets = body["targets"]
                    if not isinstance(raw_targets, dict):
                        raise ValueError("targets must be an object")
                    return {"ok": True, "arm": arm.move_to(
                        {str(k): float(v) for k, v in raw_targets.items()},
                        duration_s=float(body.get("duration_s", 1.0)),
                        joints=body.get("joints"),
                        hold=bool(body.get("hold", True)),
                    ).to_dict()}
                self._run_motion(_move)
            elif path == "/api/wrist_toggle":
                if not self._check_motion_guards(path):
                    return
                self._run_motion(lambda: self._wrist_toggle(body))
            elif path == "/api/transfer":
                if not self._check_motion_guards(path):
                    return
                self._start_transfer(body)
            elif path == "/api/calibration/trim":
                self._handle_calibration_trim(body)
            elif path == "/api/calibration/recalibrate":
                self._handle_calibration_recalibrate(body)
            elif path == "/api/servo/start":
                if not self._check_motion_guards(path):
                    return
                self._handle_servo_start(body)
            elif path == "/api/servo/intent":
                if not self._check_motion_guards(path):
                    return
                self._handle_servo_intent(body)
            elif path == "/api/servo/stop":
                self._handle_servo_stop(body)
            else:
                self._json(404, {"error": "Not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass


def create_server(
    arm: SO101Arm,
    host: str = "127.0.0.1",
    port: int = 4174,
    *,
    board_calibration_path: Path | str | None = None,
    observer: Any | None = None,
    wrist_observer: Any | None = None,
    camera_streams: dict[str, SharedCameraStream] | None = None,
    start_camera_streams: bool | None = None,
    camera_idle_timeout_s: float = CAMERA_IDLE_TIMEOUT_S,
    servo_config: ServoConfig | None = None,
    gyroidd_url: str | None = None,
    require_explicit_owner: bool = False,
    boot_id: str | None = None,
    clock: Callable[[], float] | None = None,
    default_lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
    powered_hold_check_ttl_s: float = DEFAULT_CHECK_TTL_S,
    powered_hold_state_path: Path | str | None = None,
) -> ControlServer:
    return ControlServer(
        (host, int(port)),
        arm,
        board_calibration_path=board_calibration_path,
        observer=observer,
        wrist_observer=wrist_observer,
        camera_streams=camera_streams,
        start_camera_streams=start_camera_streams,
        camera_idle_timeout_s=camera_idle_timeout_s,
        servo_config=servo_config,
        gyroidd_url=gyroidd_url,
        require_explicit_owner=require_explicit_owner,
        boot_id=boot_id,
        clock=clock,
        default_lease_ttl_s=default_lease_ttl_s,
        powered_hold_check_ttl_s=powered_hold_check_ttl_s,
        powered_hold_state_path=powered_hold_state_path,
    )


def run_server(host: str = "127.0.0.1", port: int = 4174, sim: bool = False, serial_port: str | None = None) -> None:
    arm = SO101Arm(port=serial_port, sim=sim)
    arm.connect()
    server = create_server(arm, host=host, port=port)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    print(f"SO-101 control server ({'SIM' if sim else 'LIVE'}): http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        server.server_close()
        arm.disconnect(disable_torque=False)
