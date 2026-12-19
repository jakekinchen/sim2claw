"""Leased, loopback-only live inspection for Studio.

The service owns no task or promotion authority. Camera processes exist only
while a browser consumes their HTTP responses. Physical joint observations use
the reviewed gateway in torque-off mode unless the recorder already owns the
bus, then project those joints through MuJoCo forward kinematics for display.
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from .digital_follower import ROOT as REPO_ROOT, natural_rest_observation, normalize_raw, read_follower_passive
from .folded_rest import is_operator_rest_candidate
from .release_evidence import startup_assessment
from .robot_bench import ParkAlignment, measured_park_alignment, measured_wake_alignment, recovery_poses
from .overhead_video import OverheadVideoError, list_avfoundation_cameras
from .physical_gateway import GatewayIdentity, SO101PhysicalGateway
from .physical_sim_replay import physical_values_to_sim
from .current_workcell import (
    CURRENT_TASK_PIECE_LAYOUT,
    ROBOT_JOINTS,
    build_current_workcell_spec,
    initialize_robot_poses,
)
from .state_trace import build_scene_manifest
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from .sync_session import exclusive_session


LIVE_WORKSPACE_SCHEMA = "sim2claw.live_workspace.v1"
LIVE_ARM_SCHEMA = "sim2claw.live_arm_observation.v1"
LIVE_CAMERA_SCHEMA = "sim2claw.live_camera_inventory.v1"
LIVE_SESSION_TTL_SECONDS = 5.0
CAMERA_DISCOVERY_TTL_SECONDS = 10.0
MJPEG_BOUNDARY = "sim2claw"


class LiveWorkspaceError(RuntimeError):
    """Expected operator-facing live-inspection failure."""


@dataclass(frozen=True)
class LiveCameraSpec:
    id: str
    label: str
    role: str
    name_contains: str
    detail: str
    pixel_format: str
    input_fps: int
    input_size: str
    video_filter: str
    metric_depth: bool = False

    def matches(self, name: str) -> bool:
        return self.name_contains.casefold() in name.casefold()


LIVE_CAMERAS = (
    LiveCameraSpec(
        id="d405-wrist",
        label="D405 wrist",
        role="wrist_gripper_upward",
        name_contains="RealSense(TM) Depth Camera 405  Depth",
        detail="Wrist-mounted AVFoundation display stream",
        pixel_format="uyvy422",
        input_fps=30,
        input_size="640x480",
        video_filter="fps=10,scale=640:-2",
        # This browser preview is a display stream. It does not expose or prove
        # metric depth, intrinsics, or the camera-to-gripper transform.
        metric_depth=False,
    ),
    LiveCameraSpec(
        id="logitech-overhead",
        label="Logitech overhead",
        role="overhead_workspace",
        name_contains="C922 Pro Stream Webcam",
        detail="Board and arm overview · operator-requested orientation",
        pixel_format="nv12",
        input_fps=30,
        input_size="640x480",
        # The prior preview used hflip+vflip. The operator requested another
        # 180-degree turn, so this path now preserves the native orientation.
        video_filter="fps=10,scale=640:-2",
    ),
    LiveCameraSpec(
        id="logitech-workspace",
        label="Logitech workspace",
        role="side_workspace",
        name_contains="USB Camera VID:1133 PID:2075",
        detail="Wide workcell context",
        pixel_format="uyvy422",
        input_fps=30,
        input_size="640x480",
        video_filter="fps=10,scale=640:-2",
    ),
)


KNOWN_UNIQUE_ID_CAMERAS: dict[str, LiveCameraSpec] = {
    "0x83300000ffff002": LiveCameraSpec(
        id="innomaker-833",
        label="InnoMaker side (833)",
        role="side_workspace",
        name_contains="Innomaker-U20CAM-1080p-S1",
        detail="Side workcell view · InnoMaker U20CAM (0x833…)",
        pixel_format="nv12",
        input_fps=30,
        input_size="640x480",
        # Mounted upside down on the chess bench; rotate 180° for upright preview.
        video_filter="fps=10,scale=640:-2,hflip,vflip",
    ),
    "0x31200000ffff001": LiveCameraSpec(
        id="innomaker-312",
        label="InnoMaker wrist (312)",
        role="wrist_gripper",
        name_contains="Innomaker-U20CAM-1080p-S1",
        detail="Wrist-mounted view · InnoMaker U20CAM (0x312…)",
        pixel_format="nv12",
        input_fps=30,
        input_size="640x480",
        video_filter="fps=10,scale=640:-2",
    ),
}


def _dynamic_camera_id(unique_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", unique_id.casefold()).strip("-")
    if not slug:
        slug = "device"
    return f"usb-{slug[:36]}"


def _dynamic_camera_spec(
    camera: dict[str, Any],
    *,
    duplicate_name: bool = False,
) -> LiveCameraSpec | None:
    name = str(camera.get("name") or "").strip()
    unique_id = str(camera.get("unique_id") or "").strip()
    if not name or not unique_id or name.casefold().startswith("capture screen"):
        return None
    known = KNOWN_UNIQUE_ID_CAMERAS.get(unique_id)
    if known is not None:
        return known
    short_uid = unique_id[-6:] if len(unique_id) > 6 else unique_id
    label = f"{name} ({short_uid})" if duplicate_name else name
    return LiveCameraSpec(
        id=_dynamic_camera_id(unique_id),
        label=label,
        role="usb_camera",
        name_contains=name,
        detail=f"USB AVFoundation camera ({unique_id})",
        pixel_format="nv12",
        input_fps=30,
        input_size="640x480",
        video_filter="fps=10,scale=640:-2",
    )


def _spec_for_camera_row(row: dict[str, Any]) -> LiveCameraSpec:
    camera_id = str(row.get("id") or "")
    for spec in LIVE_CAMERAS:
        if spec.id == camera_id:
            return spec
    unique_id = str(row.get("unique_id") or "").strip()
    if unique_id and unique_id in KNOWN_UNIQUE_ID_CAMERAS:
        return KNOWN_UNIQUE_ID_CAMERAS[unique_id]
    for spec in KNOWN_UNIQUE_ID_CAMERAS.values():
        if spec.id == camera_id:
            return spec
    return LiveCameraSpec(
        id=camera_id,
        label=str(row.get("label") or camera_id),
        role=str(row.get("role") or "usb_camera"),
        name_contains=str(row.get("device_name") or ""),
        detail=str(row.get("detail") or "USB AVFoundation camera"),
        pixel_format="nv12",
        input_fps=30,
        input_size="640x480",
        video_filter="fps=10,scale=640:-2",
        metric_depth=bool(row.get("metric_depth", False)),
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _camera_rows(
    detected: list[dict[str, Any]],
    *,
    error: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    claimed_indexes: set[int] = set()
    claimed_ids: set[str] = set()
    for spec in LIVE_CAMERAS:
        selected = next(
            (
                camera
                for camera in detected
                if int(camera["index"]) not in claimed_indexes
                and spec.matches(str(camera.get("name") or ""))
            ),
            None,
        )
        if selected is not None:
            claimed_indexes.add(int(selected["index"]))
        claimed_ids.add(spec.id)
        rows.append(
            {
                "id": spec.id,
                "label": spec.label,
                "role": spec.role,
                "detail": spec.detail,
                "available": selected is not None,
                "device_name": selected.get("name") if selected else None,
                "device_index": int(selected["index"]) if selected else None,
                "unique_id": selected.get("unique_id") if selected else None,
                "model_id": selected.get("model_id") if selected else None,
                "legacy_preset": True,
                "preview_fps": 10,
                "metric_depth": spec.metric_depth,
                "stream_on_demand": True,
                "error": None if selected else error or "Expected camera was not detected.",
            }
        )

    name_counts: dict[str, int] = {}
    for camera in detected:
        idx = int(camera["index"])
        if idx in claimed_indexes:
            continue
        name = str(camera.get("name") or "").strip()
        if name:
            name_counts[name] = name_counts.get(name, 0) + 1

    for camera in detected:
        idx = int(camera["index"])
        if idx in claimed_indexes:
            continue
        name = str(camera.get("name") or "").strip()
        spec = _dynamic_camera_spec(
            camera,
            duplicate_name=name_counts.get(name, 0) > 1,
        )
        if spec is None or spec.id in claimed_ids:
            continue
        claimed_indexes.add(idx)
        claimed_ids.add(spec.id)
        rows.append(
            {
                "id": spec.id,
                "label": spec.label,
                "role": spec.role,
                "detail": spec.detail,
                "available": True,
                "device_name": name,
                "device_index": idx,
                "unique_id": camera.get("unique_id"),
                "model_id": camera.get("model_id"),
                "legacy_preset": False,
                "preview_fps": 10,
                "metric_depth": spec.metric_depth,
                "stream_on_demand": True,
                "error": None,
            }
        )
    return rows


def discover_live_cameras(*, ffmpeg_path: str | None = None) -> dict[str, Any]:
    """Map the three expected physical cameras to current AVFoundation indexes."""

    try:
        discovery = list_avfoundation_cameras(ffmpeg_path=ffmpeg_path)
    except OverheadVideoError as error:
        return {
            "schema_version": LIVE_CAMERA_SCHEMA,
            "checked_at": _utc_now(),
            "ffmpeg_path": ffmpeg_path or shutil.which("ffmpeg"),
            "cameras": _camera_rows([], error=str(error)),
            "error": str(error),
        }
    return {
        "schema_version": LIVE_CAMERA_SCHEMA,
        "checked_at": _utc_now(),
        "ffmpeg_path": discovery["ffmpeg_path"],
        "cameras": _camera_rows(discovery["cameras"]),
        "error": None,
    }


class PhysicalPoseMirror:
    """Project observed follower joints into the current MuJoCo visual scene."""

    def __init__(self) -> None:
        self.model = build_current_workcell_spec().compile()
        self.data = mujoco.MjData(self.model)
        initialize_robot_poses(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.manifest = build_scene_manifest(
            piece_layout=CURRENT_TASK_PIECE_LAYOUT,
            model=self.model,
        )
        self.body_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            or ("world" if body_id == 0 else f"body-{body_id}")
            for body_id in range(self.model.nbody)
        ]
        self.actuator_ids: list[int] = []
        self.qpos_addresses: list[int] = []
        for joint in ROBOT_JOINTS:
            name = f"left_{joint}"
            actuator_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
            )
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if actuator_id < 0 or joint_id < 0:
                raise LiveWorkspaceError(f"Current simulator is missing {name}.")
            self.actuator_ids.append(actuator_id)
            self.qpos_addresses.append(int(self.model.jnt_qposadr[joint_id]))
        self.bounds = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits.copy()
        self.frame_index = -1
        self.started = time.monotonic()

    def snapshot(
        self,
        follower_degrees: list[float],
        *,
        pose_source: str,
    ) -> dict[str, Any]:
        converted = physical_values_to_sim(follower_degrees, self.bounds[-1])
        clipped = np.clip(converted, self.bounds[:, 0], self.bounds[:, 1])
        self.data.qpos[self.qpos_addresses] = clipped
        self.data.ctrl[self.actuator_ids] = clipped
        self.data.time = max(0.0, time.monotonic() - self.started)
        mujoco.mj_forward(self.model, self.data)
        self.frame_index += 1
        revision = self.manifest["revision_sha256"]
        return {
            "active": True,
            "scene_url": (
                f"/api/scene?layout={CURRENT_TASK_PIECE_LAYOUT}&revision={revision}"
            ),
            "manifest_revision_sha256": revision,
            "body_names": self.body_names,
            "frame_index": self.frame_index,
            "frame": {
                "t": round(float(self.data.time), 6),
                "phase": "physical_joint_mirror",
                "p": np.asarray(self.data.xpos, dtype=np.float64)
                .reshape(-1)
                .astype(float)
                .tolist(),
                "q": np.asarray(self.data.xquat, dtype=np.float64)
                .reshape(-1)
                .astype(float)
                .tolist(),
                # Forward kinematics does not establish physical contact state.
                "c": [],
            },
            "joint_projection_clamped": bool(np.any(np.abs(converted - clipped) > 1e-9)),
            "authority": {
                "pose_source": pose_source,
                "projection": "observed_physical_joints_through_mujoco_forward_kinematics",
                "browser_renderer": "inspection_only",
                "physical_contact_state": "not_observed",
                "physical_authority": False,
            },
        }


GatewayFactory = Callable[..., SO101PhysicalGateway]
PopenFactory = Callable[..., subprocess.Popen[bytes]]
RunFactory = Callable[..., subprocess.CompletedProcess[bytes]]
PassiveFollowerReader = Callable[[str, Path], dict[str, Any]]


def _default_passive_follower_read(port: str, calibration_path: Path, *, wake=None) -> dict[str, Any]:
    """Zero-write passive six-servo readback coordinated through exclusive_session."""
    with exclusive_session(REPO_ROOT):
        data = calibration_path.read_bytes()
        calibration = json.loads(data)
        started = time.monotonic()
        report = read_follower_passive(port)
    profile = sha256(data).hexdigest()
    rest = natural_rest_observation(report, profile) or {}
    for name, raw in zip(ROBOT_JOINTS, report["raw"], strict=True):
        low, high = calibration[name]["range_min"], calibration[name]["range_max"]
        if not low <= raw <= high:
            prefix = "Rest pose recognized. " if rest.get("at_operator_rest") else ""
            raise LiveWorkspaceError(
                f"{prefix}{name} encoder outside calibrated range ({raw}, expected {low}–{high}). Motion blocked."
            )
    follower_units = normalize_raw(calibration, report["raw"])
    alignment = measured_park_alignment(report, calibration) if profile == RECALIBRATED_FOLLOWER_PROFILE else None
    wake_alignment = measured_wake_alignment(report, calibration) if profile == RECALIBRATED_FOLLOWER_PROFILE else None
    at_built_in_rest = bool(
        rest.get("jaw_within_one_count_of_operator_rest")
        and is_operator_rest_candidate(report["raw"], profile, calibration=calibration)
    )
    startup = startup_assessment(report)
    if startup["state"] == "goal_mismatch" and report["retained_goal_raw"] == [0] * 6:
        startup["empty_goal_bank"] = True
        startup["issue"] = "All six saved targets read zero. Reuse blocked. A measured wake is required."
    if wake is not None:
        from .measured_wake import MeasuredWake
        if type(wake) is not MeasuredWake or not (bound := wake.alignment(report, calibration, profile)):
            raise LiveWorkspaceError("Rest or stored targets changed. This wake is unavailable.")
        alignment = None if bound.raw == bound.retained else bound
        startup["at_reviewed_wake"] = True
    startup["at_operator_rest"] = rest.get("at_operator_rest", False)
    if report.get("all_six_torque_off") is True:
        startup["measured_raw"] = list(report["raw"])
        startup["retained_raw"] = list(report["retained_goal_raw"])
    if alignment is not None:
        # The retained-only verdict applies to reusing the old target. A
        # supervised position hold can instead synchronize to the measured pose.
        startup["issue"] = None
    elif startup["state"] == "within_tolerance":
        startup["issue"] = "Cannot verify the measured start."
    try:
        recovery_poses(np.asarray(follower_units), calibration)
        at_park = True
    except ValueError:
        at_park = False
    return {
        "schema_version": LIVE_ARM_SCHEMA,
        "observed_monotonic": started,
        "calibration_sha256": profile,
        "in_observed_rest_range": bool(rest.get("in_observed_rest_range")),
        "at_built_in_rest": at_built_in_rest,
        "in_park_envelope": at_park and profile == RECALIBRATED_FOLLOWER_PROFILE,
        "park_alignment": alignment,
        "wake_alignment": wake_alignment,
        "leader_degrees": None,
        "follower_degrees": [round(float(v), 4) for v in follower_units],
        "startup_assessment": startup,
        "physical_follower_torque_enabled": not bool(report["all_six_torque_off"]),
        "torque_bits": [int(v) for v in report["torque"]],
        "all_six_torque_off": bool(report["all_six_torque_off"]),
        "register_writes_sent": 0,
        "physical_motion_commanded": False,
    }


class LiveWorkspaceService:
    """Own leased camera processes and one torque-off telemetry session."""

    def __init__(
        self,
        recorder: Any,
        *,
        camera_discovery: Callable[[], dict[str, Any]] = discover_live_cameras,
        gateway_factory: GatewayFactory | None = None,
        passive_follower_reader: PassiveFollowerReader = _default_passive_follower_read,
        active_arm_provider: Callable[[], tuple[dict[str, Any], str] | None] | None = None,
        popen_factory: PopenFactory = subprocess.Popen,
        run_factory: RunFactory = subprocess.run,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.recorder = recorder
        self.camera_discovery = camera_discovery
        self.gateway_factory = gateway_factory
        self.passive_follower_reader = passive_follower_reader
        self.active_arm_provider = active_arm_provider
        self.popen_factory = popen_factory
        self.run_factory = run_factory
        self.clock = clock
        self.lock = threading.RLock()
        self.leases: dict[str, float] = {}
        self.gateway: SO101PhysicalGateway | None = None
        self.gateway_report: dict[str, Any] | None = None
        self.gateway_error: str | None = None
        self.mirror: PhysicalPoseMirror | None = None
        self.last_arm_sample: dict[str, Any] | None = None
        self.last_arm_sample_monotonic: float | None = None
        self.camera_cache: dict[str, Any] | None = None
        self.camera_cache_monotonic: float | None = None
        self.camera_processes: dict[int, subprocess.Popen[bytes]] = {}
        self.camera_process_ids: dict[int, str] = {}
        self.stream_activity: dict[tuple[str, str], float] = {}
        self.encoder_activity: dict[str, float] = {}
        self.snapshot_camera_ids: set[str] = set()
        self.stop_event = threading.Event()
        self.reaper = threading.Thread(
            target=self._reap_loop,
            name="sim2claw-live-workspace-reaper",
            daemon=True,
        )
        self.reaper.start()

    def pendant_ready(self, token: str) -> bool:
        # No blocking camera or serial operations in the motion watchdog.
        now = self.clock()
        return self.leases.get(token, -1) > now and any(
            0 <= now - ts < 0.4
            for (lease_token, _cam), ts in self.stream_activity.items()
            if lease_token == token
        )

    def pendant_start(self, token: str, alignment_id: str | None = None) -> tuple[float, ParkAlignment | None]:
        """A recent stream alone cannot establish a stationary, restartable arm."""
        with self.lock:
            if not self.pendant_ready(token):
                raise LiveWorkspaceError("Keep a current workcell camera open while holding.")
            observed = self.encoder_activity.get(token)
            if observed is None or observed != self.last_arm_sample_monotonic:
                raise LiveWorkspaceError("Wait for this session's encoder sample.")
            age = self.clock() - observed
            if not 0 <= age < 1:
                raise LiveWorkspaceError("Wait for fresh encoder feedback.")
            sample = self.last_arm_sample or {}
            if (sample.get("calibration_sha256") != RECALIBRATED_FOLLOWER_PROFILE
                    or sample.get("all_six_torque_off") is not True
                    or sample.get("torque_bits") != [0] * 6
                    or sample.get("physical_motion_commanded") is not False
                    or sample.get("register_writes_sent") != 0):
                raise LiveWorkspaceError("Need a calibrated, torque-off reading from the arm.")
            startup = sample.get("startup_assessment") or {}
            if alignment_id is not None:
                alignment = sample.get("park_alignment")
                if (startup.get("state") not in ("goal_mismatch", "within_tolerance")
                        or not isinstance(alignment, ParkAlignment)
                        or not alignment_id or alignment_id != sample.get("park_alignment_id")):
                    raise LiveWorkspaceError("Measured position or stored goal changed. Check the new preview.")
                return age, alignment
            # Even a one-count mismatch needs a fresh, matching two-read pair.
            if sample.get("park_alignment") or startup.get("state") != "exact_match":
                raise LiveWorkspaceError(startup.get("issue") or "Check the arm's stored targets.")
            return age, None

    def bench_start(self, token, alignment_id):
        """Pin even an exact-goal preview to the encoder bank that was displayed."""
        with self.lock:
            _, alignment = self.pendant_start(token, alignment_id)
            if alignment is not None:
                return alignment
            startup = (self.last_arm_sample or {}).get("startup_assessment") or {}
            raw = startup.get("measured_raw")
            if not raw or len(raw) != 6 or raw != startup.get("retained_raw"):
                raise LiveWorkspaceError("Missing exact bench preview.")
            return ParkAlignment(tuple(raw), tuple(raw))

    def wake_start(self, token: str, alignment_id: str) -> tuple[float, ParkAlignment, dict[str, Any]]:
        """Validate a fresh two-read torque-off passive preview for supervised Wake."""
        with self.lock:
            if not self.pendant_ready(token):
                raise LiveWorkspaceError("Keep a current workcell camera open before waking the arm.")
            observed = self.encoder_activity.get(token)
            if observed is None or observed != self.last_arm_sample_monotonic:
                raise LiveWorkspaceError("Wait for this session's fresh encoder sample.")
            age = self.clock() - observed
            if not 0 <= age < 1.0:
                raise LiveWorkspaceError("Wait for fresh encoder feedback.")
            sample = self.last_arm_sample or {}
            if (
                sample.get("calibration_sha256") != RECALIBRATED_FOLLOWER_PROFILE
                or sample.get("all_six_torque_off") is not True
                or sample.get("torque_bits") != [0] * 6
                or sample.get("physical_motion_commanded") is not False
                or sample.get("register_writes_sent") != 0
            ):
                raise LiveWorkspaceError("Need a calibrated, torque-off reading from the arm.")
            wake = sample.get("wake_alignment")
            if (
                not isinstance(wake, ParkAlignment)
                or not alignment_id
                or alignment_id != sample.get("wake_alignment_id")
            ):
                raise LiveWorkspaceError("Measured position or stored goal changed. Wait for a fresh reading.")
            return age, wake, dict(sample)

    def _recorder_state(self) -> dict[str, Any]:
        with self.recorder.lock:
            return json.loads(json.dumps(self.recorder.state))

    @staticmethod
    def _recorder_owns_camera(
        recorder_state: dict[str, Any], camera_id: str
    ) -> bool:
        receipt_field = {
            "logitech-overhead": "overhead_video",
            "d405-wrist": "wrist_video",
        }.get(camera_id)
        return bool(
            receipt_field
            and recorder_state.get(receipt_field, {}).get("status") == "recording"
        )

    def _preflight(self) -> dict[str, Any]:
        return self.recorder.preflight()

    def _camera_inventory(self, *, refresh: bool = False) -> dict[str, Any]:
        now = self.clock()
        cache_ttl = CAMERA_DISCOVERY_TTL_SECONDS
        if self.camera_cache is not None:
            cameras = self.camera_cache.get("cameras") or []
            if self.camera_cache.get("error") or not any(
                bool(camera.get("available")) for camera in cameras
            ):
                cache_ttl = 2.0
        stale = (
            self.camera_cache is None
            or self.camera_cache_monotonic is None
            or now - self.camera_cache_monotonic >= cache_ttl
        )
        if refresh or stale:
            self.camera_cache = self.camera_discovery()
            # Discovery can take several seconds on AVFoundation. Age the
            # inventory from completion, not from before the ffmpeg probe.
            self.camera_cache_monotonic = self.clock()
        return json.loads(json.dumps(self.camera_cache))

    @staticmethod
    def _identity(preflight: dict[str, Any]) -> GatewayIdentity:
        devices = preflight["devices"]
        calibrations = preflight["calibrations"]
        values = (
            devices["leader"].get("port"),
            devices["follower"].get("port"),
            calibrations["leader"].get("sha256"),
            calibrations["follower"].get("sha256"),
        )
        if not all(values):
            raise LiveWorkspaceError("Physical gateway identity is incomplete.")
        return GatewayIdentity(*[str(value) for value in values])

    def _close_gateway(self) -> None:
        gateway = self.gateway
        self.gateway = None
        self.gateway_report = None
        if gateway is None:
            return
        try:
            gateway.close()
        except Exception as error:
            self.gateway_error = f"Telemetry shutdown reported: {error}"

    def _ensure_gateway(self, preflight: dict[str, Any]) -> None:
        # The paired controller's open(enable_motion=False) disables torque
        # on both arms. Never open it for a browser observation. Prefer the
        # allowlisted passive reader even when a paired adapter is present.
        if self.gateway_factory is None or self._follower_passive_config(preflight) is not None:
            return
        if self.active_arm_provider and self.active_arm_provider() is not None:
            return
        if self.gateway is not None:
            return
        if not preflight["modes"]["physical_follower"]["ready"]:
            return
        recorder_state = self._recorder_state()
        if recorder_state.get("status") in {"starting", "recording", "stopping"}:
            return
        gateway: SO101PhysicalGateway | None = None
        try:
            gateway = self.gateway_factory(
                self._identity(preflight),
                configure_devices=False,
            )
            report = gateway.open(enable_motion=False)
        except Exception as error:
            if gateway is not None:
                try:
                    gateway.close()
                except Exception:
                    pass
            self.gateway_error = str(error)
            return
        self.gateway = gateway
        self.gateway_report = report
        self.gateway_error = None

    def _cleanup_expired(self) -> None:
        now = self.clock()
        self.leases = {
            token: expires for token, expires in self.leases.items() if expires > now
        }
        self.encoder_activity = {k:v for k,v in self.encoder_activity.items() if k in self.leases}
        if not self.leases:
            processes = list(self.camera_processes.values())
            self.camera_processes.clear()
            self.camera_process_ids.clear()
            self._close_gateway()
            for process in processes:
                self._stop_process(process)

    def _reap_loop(self) -> None:
        while not self.stop_event.wait(0.5):
            with self.lock:
                self._cleanup_expired()

    def start_session(self) -> dict[str, Any]:
        with self.lock:
            self._cleanup_expired()
            token = secrets.token_urlsafe(24)
            self.leases[token] = self.clock() + LIVE_SESSION_TTL_SECONDS
            preflight = self._preflight()
            self._ensure_gateway(preflight)
            # A cold serial gateway handshake can itself exceed the nominal
            # lease. Begin the browser-facing lease after that handshake.
            self.leases[token] = self.clock() + LIVE_SESSION_TTL_SECONDS
            payload = self._snapshot_locked(token, preflight=preflight, sample=True)
            payload["session_id"] = token
            payload["lease_ttl_seconds"] = LIVE_SESSION_TTL_SECONDS
            return payload

    def _renew(self, token: str) -> None:
        if token not in self.leases:
            raise LiveWorkspaceError("The live workspace lease expired; reopen Live.")
        self.leases[token] = self.clock() + LIVE_SESSION_TTL_SECONDS

    def renew_lease(self, token: str | None) -> None:
        """Keep an active operator's live lease warm during powered session activity."""
        if not token:
            return
        with self.lock:
            if token in self.leases:
                self.leases[token] = self.clock() + LIVE_SESSION_TTL_SECONDS

    def end_session(self, token: str) -> dict[str, Any]:
        with self.lock:
            self.leases.pop(token, None)
            self.encoder_activity.pop(token, None)
            if not self.leases:
                self.release_hardware(clear_sessions=False)
            return {
                "schema_version": LIVE_WORKSPACE_SCHEMA,
                "active": False,
                "physical_authority": False,
            }

    @staticmethod
    def _follower_passive_config(
        preflight: dict[str, Any],
    ) -> tuple[str, Path, str | None] | None:
        follower_dev = (preflight.get("devices") or {}).get("follower") or {}
        follower_cal = (preflight.get("calibrations") or {}).get("follower") or {}
        port = follower_dev.get("port")
        cal_path = follower_cal.get("path")
        if (
            follower_dev.get("connected")
            and port
            and follower_cal.get("present")
            and cal_path
        ):
            return str(port), Path(str(cal_path)), follower_cal.get("sha256")
        return None

    def _sample_arm(
        self,
        recorder_state: dict[str, Any],
        preflight: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        if self.active_arm_provider is not None:
            provided = self.active_arm_provider()
            if provided is not None:
                return provided
        last_sample = recorder_state.get("last_sample") or {}
        active_physical = (
            recorder_state.get("mode") == "physical_follower"
            and recorder_state.get("status") in {"starting", "recording", "stopping"}
        )
        if active_physical:
            if last_sample.get("follower_actual_position_degrees") is None:
                return None, "waiting_for_physical_recorder"
            return (
                {
                    "schema_version": LIVE_ARM_SCHEMA,
                    "leader_degrees": last_sample.get("leader_target_degrees"),
                    "follower_degrees": last_sample["follower_actual_position_degrees"],
                    "physical_follower_torque_enabled": bool(
                        last_sample.get("physical_follower_torque_enabled")
                    ),
                    "physical_motion_commanded": True,
                },
                "physical_recorder_follower_observation",
            )
        if self.gateway is not None:
            try:
                return (
                    self.gateway.sample_read_only(),
                    "physical_gateway_torque_off_joint_observation",
                )
            except Exception as error:
                self.gateway_error = str(error)
                self._close_gateway()
                # Fall through to passive zero-write readback if follower is present
        passive_cfg = self._follower_passive_config(preflight or {})
        if passive_cfg is not None:
            port, cal_path, digest = passive_cfg
            try:
                sample = self.passive_follower_reader(port, cal_path)
                if sample.get("calibration_sha256", digest) != digest:
                    raise LiveWorkspaceError("Follower calibration changed during observation.")
                self.gateway_error = None
                return sample, "physical_follower_passive_zero_write"
            except Exception as error:
                self.gateway_error = str(error)
                return None, "physical_follower_passive_read_failed"
        return None, (
            "physical_gateway_read_failed"
            if self.gateway_error
            else "no_fresh_physical_joint_observation"
        )

    def _snapshot_locked(
        self,
        token: str | None,
        *,
        preflight: dict[str, Any] | None = None,
        sample: bool,
        refresh_cameras: bool = False,
    ) -> dict[str, Any]:
        self._cleanup_expired()
        if token is not None:
            self._renew(token)
        preflight = preflight or self._preflight()
        recorder_state = self._recorder_state()
        # AVFoundation discovery can take seconds. Do it before measuring
        # the arm so it cannot silently age a fresh observation.
        inventory = self._camera_inventory(refresh=refresh_cameras)
        passive_cfg = self._follower_passive_config(preflight)
        paired_ready = bool(preflight["modes"]["physical_follower"]["ready"])
        connected = bool(passive_cfg is not None or (paired_ready and self.gateway_factory is not None))
        pose_source = "no_fresh_physical_joint_observation"
        if token is not None and sample and connected:
            if paired_ready and self.gateway is None:
                self._ensure_gateway(preflight)
            arm_sample, pose_source = self._sample_arm(recorder_state, preflight)
            if arm_sample is None or arm_sample.get("pending"):
                self.last_arm_sample = self.last_arm_sample_monotonic = None
                self.encoder_activity.pop(token, None)
            else:
                observed = arm_sample.get("observed_monotonic", self.clock())
                previous = self.last_arm_sample or {}
                park = arm_sample.get("park_alignment")
                # Two consecutive identical passive readings for this lease.
                # A changed bank, missed sample or new session invalidates consent.
                if (park and pose_source == "physical_follower_passive_zero_write"
                        and park == previous.get("park_alignment")
                        and self.last_arm_sample_monotonic is not None
                        and self.encoder_activity.get(token) == self.last_arm_sample_monotonic
                        and 0 < observed - self.last_arm_sample_monotonic < 1):
                    arm_sample = dict(arm_sample, park_alignment_id=(
                        previous.get("park_alignment_id") or secrets.token_urlsafe(18)))
                wake = arm_sample.get("wake_alignment")
                if (wake and pose_source == "physical_follower_passive_zero_write"
                        and wake == previous.get("wake_alignment")
                        and self.last_arm_sample_monotonic is not None
                        and self.encoder_activity.get(token) == self.last_arm_sample_monotonic
                        and 0 < observed - self.last_arm_sample_monotonic < 1):
                    arm_sample = dict(arm_sample, wake_alignment_id=(
                        previous.get("wake_alignment_id") or secrets.token_urlsafe(18)))
                self.last_arm_sample = arm_sample
                self.last_arm_sample_monotonic = observed
                self.encoder_activity[token] = self.last_arm_sample_monotonic

        age = (
            self.clock() - self.last_arm_sample_monotonic
            if self.last_arm_sample_monotonic is not None
            else None
        )
        fresh = bool(token and self.last_arm_sample is not None and age is not None and 0 <= age < 1.0)
        status = (
            "live"
            if fresh
            else "error"
            if connected and self.gateway_error
            else "connected"
            if connected
            else "offline"
        )
        follower_cal = (preflight.get("calibrations") or {}).get("follower") or {}
        arm = {
            "schema_version": LIVE_ARM_SCHEMA,
            "status": status,
            "connected": connected,
            "follower_only_passive_available": passive_cfg is not None,
            "paired_gateway_ready": paired_ready,
            "fresh": fresh,
            "sample_age_seconds": round(age, 3) if age is not None else None,
            "pose_source": pose_source,
            "joint_names": list(ROBOT_JOINTS),
            "leader_port": preflight["devices"]["leader"].get("port"),
            "follower_port": preflight["devices"]["follower"].get("port"),
            "follower_profile_sha256": follower_cal.get("sha256"),
            "in_park_envelope": bool(fresh and self.last_arm_sample.get("in_park_envelope")),
            "in_observed_rest_range": bool(
                connected and fresh and self.last_arm_sample and self.last_arm_sample.get("in_observed_rest_range")
            ),
            "at_built_in_rest": bool(
                connected and fresh and self.last_arm_sample and self.last_arm_sample.get("at_built_in_rest")
            ),
            "park_alignment_pending": bool(
                connected and fresh and self.last_arm_sample and self.last_arm_sample.get("park_alignment")
                and not self.last_arm_sample.get("park_alignment_id")
            ),
            "park_alignment_id": (
                self.last_arm_sample.get("park_alignment_id")
                if connected and fresh and self.last_arm_sample else None
            ),
            "wake_alignment_pending": bool(
                connected and fresh and self.last_arm_sample and self.last_arm_sample.get("wake_alignment")
                and not self.last_arm_sample.get("wake_alignment_id")
            ),
            "wake_alignment_id": (
                self.last_arm_sample.get("wake_alignment_id")
                if connected and fresh and self.last_arm_sample else None
            ),
            "wake_ready": bool(
                connected and fresh and self.last_arm_sample and self.last_arm_sample.get("wake_alignment_id")
            ),
            "startup_assessment": (
                self.last_arm_sample.get("startup_assessment")
                if connected and fresh and self.last_arm_sample else None
            ),
            "follower_degrees": (
                self.last_arm_sample.get("follower_degrees")
                if fresh and self.last_arm_sample
                else None
            ),
            "leader_degrees": (
                self.last_arm_sample.get("leader_degrees")
                if fresh and self.last_arm_sample
                else None
            ),
            "torque_bits": (
                self.last_arm_sample.get("torque_bits")
                if fresh and self.last_arm_sample
                else None
            ),
            "all_six_torque_off": (
                self.last_arm_sample.get("all_six_torque_off")
                if fresh and self.last_arm_sample
                else None
            ),
            "register_writes_sent": (
                self.last_arm_sample.get("register_writes_sent", 0)
                if fresh and self.last_arm_sample
                else 0
            ),
            "physical_follower_torque_enabled": (
                bool(self.last_arm_sample.get("physical_follower_torque_enabled"))
                if fresh and self.last_arm_sample
                else False
            ),
            "physical_motion_commanded": (
                bool(self.last_arm_sample.get("physical_motion_commanded"))
                if fresh and self.last_arm_sample
                else False
            ),
            "error": self.gateway_error,
        }
        simulator = None
        if fresh and arm["follower_degrees"] is not None:
            if self.mirror is None:
                self.mirror = PhysicalPoseMirror()
            simulator = self.mirror.snapshot(
                arm["follower_degrees"],
                pose_source=pose_source,
            )
        active_counts: dict[str, int] = {}
        for camera_id in self.camera_process_ids.values():
            active_counts[camera_id] = active_counts.get(camera_id, 0) + 1
        for camera in inventory["cameras"]:
            camera["active_streams"] = active_counts.get(camera["id"], 0)
        if token is not None:
            # Gateway reads, first-time MuJoCo compilation, and AVFoundation
            # discovery can together exceed one lease window. Renew from the
            # completed observation so the browser receives a usable token.
            self.leases[token] = self.clock() + LIVE_SESSION_TTL_SECONDS
        return {
            "schema_version": LIVE_WORKSPACE_SCHEMA,
            "checked_at": _utc_now(),
            "active": token is not None,
            # The public status request has no token even while another
            # client holds the workcell. Do not expose any lease credentials.
            "has_live_sessions": bool(self.leases),
            "arm": arm,
            "simulator": simulator,
            "cameras": inventory,
            "recorder": {
                "status": recorder_state.get("status"),
                "mode": recorder_state.get("mode"),
                "owns_c922": (
                    (recorder_state.get("overhead_video") or {}).get("status")
                    == "recording"
                ),
                "owns_d405": (
                    (recorder_state.get("wrist_video") or {}).get("status")
                    == "recording"
                ),
            },
            "authority": {
                "inspection_only": True,
                "physical_motion_endpoint": False,
                "physical_authority": False,
            },
        }

    def snapshot(
        self,
        token: str | None = None,
        *,
        sample: bool = False,
        refresh_cameras: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            return self._snapshot_locked(
                token,
                sample=sample,
                refresh_cameras=refresh_cameras,
            )

    def _camera_spec_and_row(
        self, camera_id: str
    ) -> tuple[LiveCameraSpec, dict[str, Any], dict[str, Any]]:
        # Re-enumerate only when the short cache is stale. A single Live Feed
        # click opens multiple HTTP requests; forcing discovery per request would
        # serialize ffmpeg probes before any preview could appear.
        inventory = self._camera_inventory()
        row = next(
            (item for item in inventory["cameras"] if item["id"] == camera_id),
            None,
        )
        if row is None:
            raise LiveWorkspaceError("Unknown live camera.")
        spec = _spec_for_camera_row(row)
        if not row["available"] or row["device_index"] is None:
            raise LiveWorkspaceError(row["error"] or "The requested camera is unavailable.")
        return spec, row, inventory

    def camera_source_status(self, camera_id: str) -> dict[str, Any]:
        """Return a bounded source preflight without opening a camera stream."""

        with self.lock:
            try:
                _spec, row, _inventory = self._camera_spec_and_row(camera_id)
            except LiveWorkspaceError as error:
                return {
                    "camera_id": camera_id,
                    "ready": False,
                    "available": False,
                    "reason": str(error),
                    "physical_authority": False,
                }
            recorder_state = self._recorder_state()
            recorder_owns_source = self._recorder_owns_camera(
                recorder_state, camera_id
            )
            stream_owns_source = camera_id in self.camera_process_ids.values()
            snapshot_active = camera_id in self.snapshot_camera_ids
            busy = recorder_owns_source or stream_owns_source or snapshot_active
            return {
                "camera_id": camera_id,
                "label": row["label"],
                "role": row["role"],
                "ready": bool(row["available"] and not busy),
                "available": bool(row["available"]),
                "device_name": row.get("device_name"),
                "device_index": row.get("device_index"),
                "busy": busy,
                "busy_owner": (
                    "recorder"
                    if recorder_owns_source
                    else "live_preview"
                    if stream_owns_source
                    else "orchestrator_snapshot"
                    if snapshot_active
                    else None
                ),
                "reason": (
                    "The camera is currently owned by another Studio surface."
                    if busy
                    else row.get("error")
                ),
                "physical_authority": False,
            }

    def orchestrator_inventory(self) -> dict[str, Any]:
        """Expose only the hardware this orchestrator is allowed to consume."""

        with self.lock:
            preflight = self._preflight()
            inventory = self._camera_inventory()
            overhead = next(
                (
                    row
                    for row in inventory.get("cameras", [])
                    if row.get("id") == "logitech-overhead"
                ),
                {
                    "id": "logitech-overhead",
                    "label": "Logitech overhead",
                    "role": "overhead_workspace",
                },
            )
            source = self.camera_source_status("logitech-overhead")
            devices = preflight.get("devices") or {}
            return {
                "schema_version": "sim2claw.orchestrator_workcell_inventory.v1",
                "checked_at": inventory.get("checked_at"),
                "arms": [
                    {
                        "id": "so101-follower",
                        "role": "follower",
                        **dict(devices.get("follower") or {}),
                        "motion_authority": False,
                    },
                ],
                "cameras": [
                    {
                        **overhead,
                        **source,
                        "primary_for_orchestrator": True,
                    }
                ],
                "primary_camera_id": "logitech-overhead",
                "physical_authority": False,
            }

    def capture_camera_snapshot(self, camera_id: str) -> dict[str, Any]:
        """Capture one JPEG through the same stable AVFoundation camera role."""

        with self.lock:
            source = self.camera_source_status(camera_id)
            if not source["ready"]:
                raise LiveWorkspaceError(source.get("reason") or "Camera source is unavailable.")
            spec, row, inventory = self._camera_spec_and_row(camera_id)
            ffmpeg = inventory.get("ffmpeg_path") or shutil.which("ffmpeg")
            if not ffmpeg:
                raise LiveWorkspaceError("ffmpeg is unavailable for overhead snapshots.")
            self.snapshot_camera_ids.add(camera_id)
            command = [
                str(ffmpeg),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "avfoundation",
                "-pixel_format",
                spec.pixel_format,
                "-framerate",
                str(spec.input_fps),
                "-video_size",
                spec.input_size,
                "-i",
                f"{row['device_index']}:none",
                "-an",
                "-frames:v",
                "1",
                "-c:v",
                "mjpeg",
                "-q:v",
                "3",
                "-f",
                "image2pipe",
                "pipe:1",
            ]
        started = self.clock()
        try:
            result = self.run_factory(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise LiveWorkspaceError(f"Overhead snapshot failed: {error}") from error
        finally:
            with self.lock:
                self.snapshot_camera_ids.discard(camera_id)
        if result.returncode != 0 or not result.stdout:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[-500:]
            raise LiveWorkspaceError(
                f"Overhead snapshot process failed{': ' + detail if detail else '.'}"
            )
        return {
            "schema_version": "sim2claw.local_camera_snapshot.v1",
            "camera_id": camera_id,
            "camera_role": spec.role,
            "device_name": row.get("device_name"),
            "device_index": row.get("device_index"),
            "captured_at": _utc_now(),
            "fetch_duration_ms": round((self.clock() - started) * 1000.0, 3),
            "content_type": "image/jpeg",
            "body": bytes(result.stdout),
            "physical_authority": False,
        }

    def open_camera(
        self,
        camera_id: str,
        token: str,
    ) -> subprocess.Popen[bytes]:
        with self.lock:
            self._cleanup_expired()
            self._renew(token)
            if camera_id in self.snapshot_camera_ids:
                raise LiveWorkspaceError(
                    "The orchestrator currently owns this camera for one snapshot."
                )
            recorder_state = self._recorder_state()
            if self._recorder_owns_camera(recorder_state, camera_id):
                raise LiveWorkspaceError(
                    "The recorder currently owns this diagnostic camera capture."
                )
            spec, row, inventory = self._camera_spec_and_row(camera_id)
            ffmpeg = inventory.get("ffmpeg_path") or shutil.which("ffmpeg")
            if not ffmpeg:
                raise LiveWorkspaceError("ffmpeg is unavailable for live preview.")
            command = [
                str(ffmpeg),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "avfoundation",
                "-pixel_format",
                spec.pixel_format,
                "-framerate",
                str(spec.input_fps),
                "-video_size",
                spec.input_size,
                "-i",
                f"{row['device_index']}:none",
                "-an",
                "-vf",
                spec.video_filter,
                "-c:v",
                "mjpeg",
                "-q:v",
                "5",
                "-f",
                "mpjpeg",
                "-boundary_tag",
                MJPEG_BOUNDARY,
                "pipe:1",
            ]
            process = self.popen_factory(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.camera_processes[id(process)] = process
            self.camera_process_ids[id(process)] = camera_id
            self.leases[token] = self.clock() + LIVE_SESSION_TTL_SECONDS
            return process

    def close_camera(self, process: subprocess.Popen[bytes]) -> None:
        with self.lock:
            self.camera_processes.pop(id(process), None)
            self.camera_process_ids.pop(id(process), None)
        self._stop_process(process)

    @staticmethod
    def _stop_process(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1.0)

    def release_serial_gateway(self) -> None:
        """Close only the read-only serial gateway while keeping live cameras open."""
        with self.lock:
            self._close_gateway()

    def release_hardware(self, *, clear_sessions: bool = True) -> None:
        with self.lock:
            processes = list(self.camera_processes.values())
            self.camera_processes.clear()
            self.camera_process_ids.clear()
            self._close_gateway()
            if clear_sessions:
                self.leases.clear()
        for process in processes:
            self._stop_process(process)

    def shutdown(self) -> None:
        self.stop_event.set()
        self.release_hardware(clear_sessions=True)
        if self.reaper.is_alive():
            self.reaper.join(timeout=1.0)
