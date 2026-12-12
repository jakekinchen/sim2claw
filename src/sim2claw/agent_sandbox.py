"""Frozen safety-bounded Agent Sandbox on top of the reviewed SO-101 gateway.

This module separates safety enforcement from agent experimentation:

1. **Frozen safety layer (this module + ``SO101PhysicalGateway`` + ``SyncRoute``):**
   Owns the serial bus under ``exclusive_session``, enforces a pre-verified joint
   workspace box, slow smoothstep trajectories, a steady 20 Hz hold/watchdog loop
   (so an agent can pause to think or inspect camera frames without violating the
   gateway's 0.1 s control-interval limit), bounded outer-loop integral trim for
   STS3215 proportional-only gravity droop, stall-safe gripper contact latching,
   soft-park release, and independent post-release torque-off verification using
   the measured single-axis ``+1`` idle-current confirmation rule.

2. **Agent experimentation surface (Python API or JSON-lines ``--serve``):**
   Agents call ``observe``, ``arm``, ``hold``, ``move_joints``, ``move_delta``,
   ``grip``, ``safe_park``, ``disarm``, and ``ping`` freely inside the authorized
   session window without editing safety code or creating one-shot runners.

Default, ``--plan``, and ``--bindings`` modes open no camera or serial port.
Nothing here creates or edits authorization files.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

from .digital_follower import (
    DigitalLeader,
    FOLLOWER_ADAPTER_SERIAL,
    follower_endpoint,
    make_digital_gateway,
    normalize_raw,
)
from .id5_digital_follow import (
    CAMERA_CONFIG,
    CAMERA_HELPER,
    CAMERA_IDS,
    STOPPED_CURRENT_POLICY,
    read_stopped,
    verify_idle_current_evidence,
)
from .physical_gateway import (
    BODY_COMMAND_RATE_LIMIT_DEG_S,
    BODY_EXCURSION_LIMIT_DEG,
    BODY_TRACKING_ERROR_LIMIT_DEG,
    GRIPPER_COMMAND_RATE_LIMIT_S,
    GRIPPER_EXCURSION_LIMIT,
    GRIPPER_STALL_ERROR,
    POST_HOLD_BODY_TOLERANCE_DEG,
    POST_HOLD_GRIPPER_TOLERANCE,
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
    WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S,
    WRIST_ROLL_EXCURSION_LIMIT_DEG,
    inspect_isolated_servo_read_only,
    shortest_delta_degrees,
)
from .teleop_recording import _atomic_json

ROOT = Path(__file__).resolve().parents[2]
SANDBOX_SCHEMA = "sim2claw.agent_sandbox.v1"
DEFAULT_SCOPE = "so101_agent_sandbox_v1"
MAX_AUTHORIZATION_SECONDS = 3600.0
DEFAULT_CONTROL_HZ = 20.0
REQUIRED_BENCH_CHECKS = (
    "desk_base_and_cameras_secured",
    "soft_park_surface_and_board_cleared",
    "wrist_cable_routed_outside_fold",
    "power_cutoff_or_current_limit_ready",
)


def _require(condition: Any, message: str, *, details: dict[str, Any] | None = None) -> None:
    if not condition:
        raise PhysicalGatewayError(message, details=details)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _raw_to_units(calibration: dict[str, Any], raw: Any) -> np.ndarray:
    """Convert raw encoder counts to LeRobot degrees / gripper 0-100 units."""
    cal_dict = {}
    for joint in ROBOT_JOINTS:
        entry = calibration[joint]
        if isinstance(entry, dict):
            cal_dict[joint] = {"range_min": int(entry["range_min"]), "range_max": int(entry["range_max"])}
        else:
            cal_dict[joint] = {"range_min": int(entry.range_min), "range_max": int(entry.range_max)}
    return normalize_raw(cal_dict, raw)


def _units_to_raw(calibration: dict[str, Any], units: Any) -> list[int]:
    """Inverse of LeRobot degrees / gripper 0-100 normalization for reporting."""
    values = np.asarray(units, dtype=np.float64)
    out: list[int] = []
    for joint, val in zip(ROBOT_JOINTS, values, strict=True):
        entry = calibration[joint]
        low = int(entry["range_min"] if isinstance(entry, dict) else entry.range_min)
        high = int(entry["range_max"] if isinstance(entry, dict) else entry.range_max)
        if joint == "gripper":
            count = low + (float(val) / 100.0) * (high - low)
        else:
            count = (low + high) / 2.0 + float(val) * 4095.0 / 360.0
        out.append(int(round(count)))
    return out


# --- Policy & explicit human authorization ----------------------------------


@dataclass(frozen=True)
class SandboxPolicy:
    """Immutable safety envelope for autonomous agent experimentation."""

    scope: str = DEFAULT_SCOPE
    # Conservative desktop box inside calibrated [721,922,875,933,0,2023]..[3448,3325,3070,3266,4095,3497].
    joint_min_raw: tuple[int, ...] = (1200, 960, 1400, 960, 500, 2023)
    joint_max_raw: tuple[int, ...] = (2900, 2400, 2980, 2600, 3800, 3450)
    max_body_speed_deg_s: float = 15.0
    max_wrist_roll_speed_deg_s: float = 25.0
    max_gripper_speed_pct_s: float = 25.0
    max_command_step_deg: float = 35.0
    max_gripper_step_pct: float = 100.0
    body_excursion_limit_deg: float = BODY_EXCURSION_LIMIT_DEG
    immediate_group_enable_after_goal: bool = False
    control_hz: float = DEFAULT_CONTROL_HZ
    watchdog_idle_seconds: float = 15.0
    max_session_seconds: float = 1800.0
    outer_loop_integral_gain: float = 0.6
    outer_loop_integral_limit_deg: float = 3.5
    outer_loop_deadband_deg: float = 0.25
    outer_loop_slew_deg_s: float = 6.0
    outer_loop_joints: tuple[str, ...] = ("shoulder_lift", "elbow_flex", "wrist_flex")
    gripper_contact_error_pct: float = 4.5
    gripper_hold_squeeze_pct: float = 3.0
    gripper_contact_settle_ticks: int = 6
    gripper_progress_epsilon_pct: float = 0.35
    safe_park_raw: tuple[int, ...] | None = None
    rest_pad_min_pan_deg: float | None = None
    rest_pad_table_allowance_m: float = 0.0
    require_cameras: bool = True
    camera_ids: tuple[str, ...] = tuple(sorted(CAMERA_IDS))
    camera_ready_timeout_seconds: float = 40.0
    body_startup_travel_limit_deg: float = POST_HOLD_BODY_TOLERANCE_DEG
    gripper_startup_travel_limit: float = POST_HOLD_GRIPPER_TOLERANCE

    def __post_init__(self) -> None:
        _require(isinstance(self.scope, str) and bool(self.scope.strip()), "Sandbox scope must be non-empty.")
        _require(
            len(self.joint_min_raw) == 6 and len(self.joint_max_raw) == 6
            and all(type(lo) is int and type(hi) is int and 0 <= lo < hi <= 4095
                    for lo, hi in zip(self.joint_min_raw, self.joint_max_raw, strict=True)),
            "Sandbox joint raw bounds must be six integer intervals inside 0..4095.",
        )
        _require(
            0.0 < self.max_body_speed_deg_s <= BODY_COMMAND_RATE_LIMIT_DEG_S
            and 0.0 < self.max_wrist_roll_speed_deg_s <= WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S
            and 0.0 < self.max_gripper_speed_pct_s <= GRIPPER_COMMAND_RATE_LIMIT_S,
            "Sandbox speed limits must be positive and within gateway rate limits.",
        )
        _require(
            0.0 < self.body_excursion_limit_deg <= 180.0,
            "Sandbox body_excursion_limit_deg must be in (0, 180] degrees.",
        )
        _require(
            0.0 < self.max_command_step_deg <= min(BODY_EXCURSION_LIMIT_DEG, self.body_excursion_limit_deg)
            and 0.0 < self.max_gripper_step_pct <= GRIPPER_EXCURSION_LIMIT,
            "Sandbox step limits must be positive and within gateway excursion limits.",
        )
        _require(10.0 <= self.control_hz <= 40.0, "Sandbox control_hz must be between 10 and 40 Hz.")
        _require(1.0 <= self.watchdog_idle_seconds <= 120.0, "Watchdog idle limit must be between 1 and 120 s.")
        _require(
            60.0 <= self.max_session_seconds <= MAX_AUTHORIZATION_SECONDS,
            f"Max session window must be between 60 and {MAX_AUTHORIZATION_SECONDS:.0f} s.",
        )
        _require(
            0.0 <= self.outer_loop_integral_gain <= 3.0
            and 0.0 <= self.outer_loop_integral_limit_deg <= BODY_TRACKING_ERROR_LIMIT_DEG - 1.5
            and 0.0 <= self.outer_loop_deadband_deg <= 2.0
            and 0.0 < self.outer_loop_slew_deg_s <= BODY_COMMAND_RATE_LIMIT_DEG_S,
            "Outer-loop integral trim settings must stay safely inside the gateway tracking envelope.",
        )
        _require(
            set(self.outer_loop_joints).issubset(set(ROBOT_JOINTS[:5])),
            "Outer-loop trim may only target arm body joints.",
        )
        _require(
            0.5 <= self.gripper_hold_squeeze_pct <= self.gripper_contact_error_pct < GRIPPER_STALL_ERROR
            and self.gripper_contact_settle_ticks >= 2
            and self.gripper_progress_epsilon_pct > 0.0,
            "Gripper contact/squeeze thresholds must stay strictly below the gateway stall threshold.",
        )
        if self.safe_park_raw is not None:
            _require(
                len(self.safe_park_raw) == 6
                and all(type(v) is int and lo <= v <= hi
                        for v, lo, hi in zip(self.safe_park_raw, self.joint_min_raw, self.joint_max_raw, strict=True)),
                "safe_park_raw must be six integers inside the sandbox joint bounds.",
            )
        _require(
            0.0 <= self.rest_pad_table_allowance_m <= 0.025,
            "rest_pad_table_allowance_m must be in [0.0, 0.025] m.",
        )
        _require(
            0.0 < self.body_startup_travel_limit_deg <= POST_HOLD_BODY_TOLERANCE_DEG
            and 0.0 < self.gripper_startup_travel_limit <= POST_HOLD_GRIPPER_TOLERANCE,
            "Startup travel limits may only tighten the reviewed hold tolerance.",
        )

    def rate_vector(self) -> np.ndarray:
        return np.asarray(
            [self.max_body_speed_deg_s] * 4
            + [self.max_wrist_roll_speed_deg_s, self.max_gripper_speed_pct_s],
            dtype=np.float64,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "joint_min_raw": list(self.joint_min_raw),
            "joint_max_raw": list(self.joint_max_raw),
            "max_body_speed_deg_s": self.max_body_speed_deg_s,
            "max_wrist_roll_speed_deg_s": self.max_wrist_roll_speed_deg_s,
            "max_gripper_speed_pct_s": self.max_gripper_speed_pct_s,
            "max_command_step_deg": self.max_command_step_deg,
            "max_gripper_step_pct": self.max_gripper_step_pct,
            "body_excursion_limit_deg": self.body_excursion_limit_deg,
            "immediate_group_enable_after_goal": self.immediate_group_enable_after_goal,
            "control_hz": self.control_hz,
            "watchdog_idle_seconds": self.watchdog_idle_seconds,
            "max_session_seconds": self.max_session_seconds,
            "outer_loop_integral_gain": self.outer_loop_integral_gain,
            "outer_loop_integral_limit_deg": self.outer_loop_integral_limit_deg,
            "outer_loop_deadband_deg": self.outer_loop_deadband_deg,
            "outer_loop_slew_deg_s": self.outer_loop_slew_deg_s,
            "outer_loop_joints": list(self.outer_loop_joints),
            "gripper_contact_error_pct": self.gripper_contact_error_pct,
            "gripper_hold_squeeze_pct": self.gripper_hold_squeeze_pct,
            "gripper_contact_settle_ticks": self.gripper_contact_settle_ticks,
            "gripper_progress_epsilon_pct": self.gripper_progress_epsilon_pct,
            "safe_park_raw": None if self.safe_park_raw is None else list(self.safe_park_raw),
            "rest_pad_min_pan_deg": self.rest_pad_min_pan_deg,
            "rest_pad_table_allowance_m": self.rest_pad_table_allowance_m,
            "require_cameras": self.require_cameras,
            "camera_ids": list(self.camera_ids),
            "camera_ready_timeout_seconds": self.camera_ready_timeout_seconds,
            "body_startup_travel_limit_deg": self.body_startup_travel_limit_deg,
            "gripper_startup_travel_limit": self.gripper_startup_travel_limit,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SandboxPolicy":
        kwargs = dict(raw)
        for key in ("joint_min_raw", "joint_max_raw", "outer_loop_joints", "camera_ids"):
            if key in kwargs and kwargs[key] is not None:
                kwargs[key] = tuple(kwargs[key])
        if "safe_park_raw" in kwargs and kwargs["safe_park_raw"] is not None:
            kwargs["safe_park_raw"] = tuple(kwargs["safe_park_raw"])
        return cls(**kwargs)


def bindings(policy: SandboxPolicy, follower_profile_sha256: str, *, include_idle_evidence: bool = True) -> dict[str, Any]:
    """Exact code, config, policy, and stopped-witness hashes for human authorization."""
    source = ROOT / "src/sim2claw"
    paths = {
        "sandbox": Path(__file__),
        "gateway": source / "physical_gateway.py",
        "gateway_factory": source / "digital_follower.py",
        "route": source / "sync_route.py",
        "workcell": source / "current_workcell.py",
        "camera_runner": source / "sync_capture.py",
        "session": source / "sync_session.py",
        "stopped_witness": source / "id5_digital_follow.py",
        "gravity_lag": source / "gravity_lag.py",
        "camera_config": CAMERA_CONFIG,
        "requirements": ROOT / "uv.lock",
    }
    if CAMERA_HELPER.exists():
        paths["camera_helper"] = CAMERA_HELPER
    result: dict[str, Any] = {
        "schema": SANDBOX_SCHEMA,
        "scope": policy.scope,
        "sha256": {name: _digest(path) for name, path in paths.items()},
        "follower_serial": FOLLOWER_ADAPTER_SERIAL,
        "follower_profile_sha256": follower_profile_sha256,
        "policy": policy.as_dict(),
        "stopped_current_policy": STOPPED_CURRENT_POLICY,
    }
    if include_idle_evidence:
        result["idle_current_evidence"] = verify_idle_current_evidence()
    return result


def read_sandbox_authority(
    directory: Path,
    bound: dict[str, Any],
    policy: SandboxPolicy,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Read human-authored standing sandbox authorization. Never writes files."""
    try:
        pin = (directory / "sandbox-authorization.sha256").read_text().strip()
        auth_bytes = (directory / "sandbox-authorization.json").read_bytes()
        auth = json.loads(auth_bytes)
        authorized_at = datetime.fromisoformat(auth["authorized_utc"])
        expires_at = datetime.fromisoformat(auth["expires_utc"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PhysicalGatewayError(
            f"Human-signed sandbox authorization and SHA-256 pin are required in {directory}: {error}"
        ) from error
    _require(
        pin == sha256(auth_bytes).hexdigest()
        and auth.get("approved") is True
        and auth.get("scope") == policy.scope
        and auth.get("bindings") == bound
        and isinstance(auth.get("operator"), str)
        and bool(auth["operator"].strip())
        and isinstance(auth.get("session_id"), str)
        and bool(auth["session_id"].strip()),
        "Sandbox authorization does not bind this exact code, calibration, and safety policy.",
    )
    current = now or datetime.now(UTC)
    _require(
        authorized_at.utcoffset() is not None
        and expires_at.utcoffset() is not None
        and authorized_at < expires_at,
        "Sandbox authorization timestamps must be timezone-aware with authorized_utc < expires_utc.",
    )
    window_s = (expires_at - authorized_at).total_seconds()
    _require(
        window_s <= policy.max_session_seconds,
        f"Sandbox authorization window ({window_s:.0f} s) exceeds policy max_session_seconds ({policy.max_session_seconds:.0f} s).",
    )
    _require(authorized_at <= current, "Sandbox authorization timestamp is in the future.")
    _require(current <= expires_at, "Sandbox authorization expired. Re-authorize after inspecting the bench.")
    missing_checks = [key for key in REQUIRED_BENCH_CHECKS if auth.get(key) is not True]
    _require(
        not missing_checks,
        f"Bench physical-safety checklist incomplete: {', '.join(missing_checks)}.",
    )
    return {
        "authorization_sha256": pin,
        "operator": auth["operator"].strip(),
        "session_id": auth["session_id"].strip(),
        "authorized_utc": authorized_at.isoformat(),
        "expires_utc": expires_at.isoformat(),
        "expires_at": expires_at,
    }


# --- Outer-loop gravity-droop trim & Day 2-3 vision/calibration math --------


class OuterLoopIntegralTrim:
    """Bounded outer-loop integral trim compensating STS3215 proportional-only sag.

    STS3215 servos run with P=16 and I=0, so gravity-loaded pitch joints settle
    1-3 degrees behind their Goal_Position. This trim gently nudges the commanded
    target within strict deadband, slew, and amplitude limits so actual angles
    converge without ever exceeding gateway tracking or collision limits.
    """

    def __init__(self, policy: SandboxPolicy) -> None:
        self.gain = float(policy.outer_loop_integral_gain)
        self.limit = float(policy.outer_loop_integral_limit_deg)
        self.deadband = float(policy.outer_loop_deadband_deg)
        self.slew = float(policy.outer_loop_slew_deg_s)
        self.mask = np.asarray([joint in policy.outer_loop_joints for joint in ROBOT_JOINTS], dtype=bool)
        self.trim = np.zeros(len(ROBOT_JOINTS), dtype=np.float64)

    def reset(self) -> None:
        self.trim[:] = 0.0

    def step(
        self,
        requested: np.ndarray,
        actual: np.ndarray,
        dt_seconds: float,
        *,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
    ) -> np.ndarray:
        req = np.asarray(requested, dtype=np.float64)
        act = np.asarray(actual, dtype=np.float64)
        if self.gain <= 0.0 or self.limit <= 0.0 or dt_seconds <= 0.0:
            return req.copy()
        error = req - act
        error[4] = shortest_delta_degrees(float(req[4]), float(act[4]))
        active = self.mask & (np.abs(error) > self.deadband)
        delta = np.where(active, self.gain * error * dt_seconds, 0.0)
        max_step = self.slew * dt_seconds
        delta = np.clip(delta, -max_step, max_step)
        candidate_trim = np.clip(self.trim + delta, -self.limit, self.limit)
        candidate_cmd = np.clip(req + candidate_trim, lower_limits, upper_limits)
        # Anti-windup: store only the effective trim that did not saturate joint limits.
        self.trim = np.where(self.mask, candidate_cmd - req, 0.0)
        return candidate_cmd


def solve_rigid_transform(source_points_m: Any, target_points_m: Any) -> dict[str, Any]:
    """Kabsch SVD SE(3) fit mapping ``source_points_m`` onto ``target_points_m``.

    Use on Day 2 to map model forward-kinematics jaw coordinates onto camera/AprilTag
    measured board-frame 3D coordinates (or vice versa), with explicit RMS/max residuals.
    """
    src = np.asarray(source_points_m, dtype=np.float64)
    dst = np.asarray(target_points_m, dtype=np.float64)
    _require(
        src.ndim == 2 and dst.ndim == 2 and src.shape == dst.shape and src.shape[1] == 3 and src.shape[0] >= 3
        and bool(np.all(np.isfinite(src))) and bool(np.all(np.isfinite(dst))),
        "Rigid transform fit requires at least 3 matched finite 3D points.",
    )
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    _require(
        float(np.linalg.matrix_rank(src_c)) >= 2,
        "Calibration points are collinear; visit non-collinear 3D poses above the board.",
    )
    cov = src_c.T @ dst_c
    u, _s, vt = np.linalg.svd(cov)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    translation = dst_mean - rot @ src_mean
    predicted = (src @ rot.T) + translation
    residuals_mm = np.linalg.norm(predicted - dst, axis=1) * 1000.0
    return {
        "points": int(src.shape[0]),
        "rotation": rot.tolist(),
        "translation_m": translation.tolist(),
        "rms_error_mm": float(np.sqrt(np.mean(residuals_mm ** 2))),
        "max_error_mm": float(np.max(residuals_mm)),
        "per_point_error_mm": residuals_mm.tolist(),
    }


def detect_aruco_tags(image_bgr: np.ndarray, *, dictionary_name: str = "DICT_APRILTAG_36h11") -> list[dict[str, Any]]:
    """Detect AprilTag / ArUco markers in an image array. Offline pure-CV helper."""
    import cv2

    dict_id = getattr(cv2.aruco, dictionary_name, None)
    _require(dict_id is not None, f"Unknown OpenCV ArUco dictionary: {dictionary_name}.")
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _rejected = detector.detectMarkers(image_bgr)
    if ids is None or len(ids) == 0:
        return []
    found: list[dict[str, Any]] = []
    for tag_id, quad in zip(ids.flatten().tolist(), corners, strict=True):
        pts = np.asarray(quad, dtype=np.float64).reshape(4, 2)
        center = np.mean(pts, axis=0)
        found.append({
            "id": int(tag_id),
            "corners_px": pts.tolist(),
            "center_px": [float(center[0]), float(center[1])],
        })
    found.sort(key=lambda item: item["id"])
    return found


@dataclass(frozen=True)
class VisualServoStep:
    """Clamped image-plane error -> joint delta step for Day 3 eye-in-hand centering."""

    joints: tuple[str, ...]
    jacobian_deg_per_px: tuple[tuple[float, float], ...]
    gain: float = 0.5
    deadband_px: float = 4.0
    max_step_deg: float = 2.0

    def __post_init__(self) -> None:
        _require(
            len(self.joints) == len(self.jacobian_deg_per_px) and len(self.joints) >= 1
            and set(self.joints).issubset(set(ROBOT_JOINTS[:5])),
            "VisualServoStep requires valid arm joints matching its Jacobian rows.",
        )
        _require(
            0.0 < self.gain <= 1.0 and self.deadband_px >= 0.0 and 0.0 < self.max_step_deg <= 5.0,
            "VisualServoStep gain, deadband, and max_step_deg must be conservatively bounded.",
        )

    def compute(self, pixel_error_xy: tuple[float, float]) -> dict[str, Any]:
        err = np.asarray(pixel_error_xy, dtype=np.float64)
        _require(err.shape == (2,) and bool(np.all(np.isfinite(err))), "pixel_error_xy must be two finite floats.")
        norm_px = float(np.linalg.norm(err))
        if norm_px <= self.deadband_px:
            return {"converged": True, "error_norm_px": norm_px, "deltas_deg": {j: 0.0 for j in self.joints}}
        jac = np.asarray(self.jacobian_deg_per_px, dtype=np.float64)
        raw_delta = self.gain * (jac @ err)
        clamped = np.clip(raw_delta, -self.max_step_deg, self.max_step_deg)
        return {
            "converged": False,
            "error_norm_px": norm_px,
            "clamped": bool(not np.allclose(raw_delta, clamped)),
            "deltas_deg": {joint: float(val) for joint, val in zip(self.joints, clamped, strict=True)},
        }


# --- Smoothstep trajectory builder ------------------------------------------


def _smoothstep_path(start: np.ndarray, target: np.ndarray, steps: int) -> np.ndarray:
    """Minimum-jerk-like cubic smoothstep path of length ``steps`` (excluding start, ending at target)."""
    steps = max(1, int(steps))
    delta = target - start
    delta[4] = shortest_delta_degrees(float(target[4]), float(start[4]))
    fractions = np.linspace(1.0 / steps, 1.0, steps)
    weights = fractions * fractions * (3.0 - 2.0 * fractions)
    return start[None, :] + weights[:, None] * delta[None, :]


# --- Frozen Safety-Bounded Agent Sandbox ------------------------------------


@dataclass
class _MotionJob:
    kind: str  # "move" | "hold" | "grip" | "safe_park"
    waypoints: np.ndarray  # shape (N, 6)
    use_integral_trim: bool
    result_future: queue.Queue[tuple[bool, Any]] = field(default_factory=lambda: queue.Queue(maxsize=1))
    index: int = 0
    contact_stall_ticks: int = 0
    last_gripper_actual: float | None = None
    peak_error: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    started_s: float = 0.0
    grip_contact_detected: bool = False
    grip_latched_target_pct: float | None = None
    grip_peak_current: int = 0


class AgentSandbox:
    """Frozen safety-bounded controller exposing simple autonomous primitives.

    While armed, an internal 20 Hz control loop holds the current target, logs
    telemetry, checks camera liveness, enforces the idle watchdog and session
    expiry, and smoothly executes queued commands from the calling agent.
    """

    def __init__(
        self,
        authority_dir: Path,
        output_dir: Path,
        policy: SandboxPolicy | None = None,
        *,
        endpoint: Callable[[], tuple[str, str]] = follower_endpoint,
        gateway_factory: Callable[[], SO101PhysicalGateway] = make_digital_gateway,
        route_factory: Callable[[str], Any] | None = None,
        capture_factory: Callable[..., Any] | None = None,
        inspect: Callable[..., Any] = inspect_isolated_servo_read_only,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        root: Path = ROOT,
        include_idle_evidence_in_bindings: bool = True,
    ) -> None:
        self.authority_dir = Path(authority_dir)
        self.output_dir = Path(output_dir)
        self.policy = policy or SandboxPolicy()
        self._endpoint = endpoint
        self._gateway_factory = gateway_factory
        self._route_factory = route_factory
        self._capture_factory = capture_factory
        self._inspect = inspect
        self._clock = clock
        self._sleep = sleep
        self._now = now
        self._root = Path(root)
        self._include_idle_evidence = include_idle_evidence_in_bindings

        self._lock = threading.RLock()
        self._armed = False
        self._fault: str | None = None
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._job_queue: queue.Queue[_MotionJob] = queue.Queue()
        self._active_job: _MotionJob | None = None

        self._port: str | None = None
        self._profile: str | None = None
        self._authority: dict[str, Any] | None = None
        self._bound: dict[str, Any] | None = None
        self._gateway: SO101PhysicalGateway | None = None
        self._route: Any = None
        self._capture: Any = None
        self._capture_ready = threading.Event()
        self._capture_ended = threading.Event()
        self._capture_notes: list[str] = []
        self._camera_bundle: str | None = None
        self._session_ctx: Any = None

        self._calibration: dict[str, Any] | None = None
        self._box_lower_units: np.ndarray | None = None
        self._box_upper_units: np.ndarray | None = None
        self._cal_lower_units: np.ndarray | None = None
        self._cal_upper_units: np.ndarray | None = None
        self._anchor_units: np.ndarray | None = None
        self._current_target: np.ndarray | None = None
        self._last_sample: dict[str, Any] | None = None
        self._last_heartbeat_s: float = 0.0
        self._arm_started_s: float = 0.0
        self._trim = OuterLoopIntegralTrim(self.policy)
        self._telemetry_path: Path | None = None
        self._telemetry_samples = 0
        self._watchdog_parking = False
        self._receipt: dict[str, Any] = {}

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed

    @property
    def fault(self) -> str | None:
        with self._lock:
            return self._fault

    def ping(self) -> dict[str, Any]:
        """Refresh the idle watchdog heartbeat."""
        with self._lock:
            self._last_heartbeat_s = self._clock()
            return {
                "ok": self._fault is None,
                "armed": self._armed,
                "fault": self._fault,
                "heartbeat_s": self._last_heartbeat_s,
            }

    def observe(self) -> dict[str, Any]:
        """Return live telemetry when armed, or a zero-write stopped readback when disarmed."""
        with self._lock:
            self._last_heartbeat_s = self._clock()
            if self._armed and self._last_sample is not None:
                return {
                    "armed": True,
                    "fault": self._fault,
                    "elapsed_s": self._clock() - self._arm_started_s,
                    "target_units": self._current_target.tolist() if self._current_target is not None else None,
                    "trim_deg": self._trim.trim.tolist(),
                    "camera_bundle": self._camera_bundle,
                    "sample": dict(self._last_sample),
                }
        port, profile = self._endpoint()
        witness = read_stopped(port, inspect=self._inspect, confirm_idle_current_plus1=True)
        return {
            "armed": False,
            "fault": self._fault,
            "port": port,
            "profile_sha256": profile,
            "witness": witness,
        }

    def arm(self) -> dict[str, Any]:
        """Verify authority, cameras, and stopped state, then arm 6 axes and start the 20 Hz loop."""
        from .sync_session import exclusive_session

        with self._lock:
            _require(not self._armed and self._worker is None, "Sandbox is already armed.")
            self._fault = None
            self._stop_event.clear()
            self._capture_ready.clear()
            self._capture_ended.clear()
            self._capture_notes.clear()
            self._camera_bundle = None
            self._telemetry_samples = 0
            self._watchdog_parking = False
            self._trim.reset()

        port, profile = self._endpoint()
        bound = bindings(self.policy, profile, include_idle_evidence=self._include_idle_evidence)
        authority = read_sandbox_authority(self.authority_dir, bound, self.policy, now=self._now())

        session_ctx = exclusive_session(self._root)
        session_ctx.__enter__()
        capture = None
        gateway = None
        try:
            initial = read_stopped(port, inspect=self._inspect, confirm_idle_current_plus1=True)
            _require(initial["all_six_torque_off"], "Follower torque must be off before arming sandbox.")
            self.output_dir.mkdir(parents=True, exist_ok=True)

            if self._route_factory is None:
                from .sync_route import SyncRoute
                route = SyncRoute(
                    profile,
                    rest_pad_min_pan_deg=self.policy.rest_pad_min_pan_deg,
                    rest_pad_table_allowance_m=self.policy.rest_pad_table_allowance_m,
                )
            else:
                route = self._route_factory(profile)

            if self.policy.require_cameras:
                capture_cls = self._capture_factory
                if capture_cls is None:
                    from .sync_capture import Capture
                    capture_cls = Capture

                def notify(recording: str, message: str, bundle: str | None = None) -> None:
                    self._capture_notes.append(message)
                    if bundle:
                        self._camera_bundle = bundle
                    if recording == "recording":
                        self._capture_ready.set()
                    elif recording == "idle":
                        self._capture_ended.set()

                capture = capture_cls(
                    self._root,
                    {"proof_class": "physical_agent_sandbox_session", "scope": self.policy.scope},
                    notify,
                )
                capture.thread.start()
                deadline = self._clock() + self.policy.camera_ready_timeout_seconds
                while not self._capture_ready.is_set():
                    _require(
                        not self._capture_ended.is_set() and self._clock() < deadline,
                        "Cameras were not recording. No power was applied. " + "; ".join(self._capture_notes),
                    )
                    capture.sample(self._clock(), {"phase": "pre_arm_torque_off"})
                    self._sleep(0.05)

            # Re-verify authority freshness right before arming.
            read_sandbox_authority(self.authority_dir, bound, self.policy, now=self._now())

            gateway = self._gateway_factory()
            gateway.body_excursion_limit_degrees = self.policy.body_excursion_limit_deg
            gateway.immediate_group_enable_after_goal = self.policy.immediate_group_enable_after_goal
            _require(
                gateway.identity.follower_port == port
                and gateway.identity.follower_calibration_sha256 == profile,
                "Gateway follower identity changed before arming.",
            )

            def check_alive() -> None:
                _require(not self._stop_event.is_set(), "Sandbox stop requested.")
                if self.policy.require_cameras:
                    _require(
                        not self._capture_ended.is_set(),
                        "Camera recording stopped. " + "; ".join(self._capture_notes),
                    )
                _require(self._now() <= authority["expires_at"], "Sandbox session authorization expired.")

            registration = gateway.arm_digital_leader(
                route=route,
                check_alive=check_alive,
                expected_start_raw=list(initial["raw"]),
                body_travel_limit_degrees=self.policy.body_startup_travel_limit_deg,
                gripper_travel_limit=self.policy.gripper_startup_travel_limit,
            )

            calibration = gateway.follower.calibration
            cal_lower = np.asarray(registration["follower_calibrated_minimum"], dtype=np.float64)
            cal_upper = np.asarray(registration["follower_calibrated_maximum"], dtype=np.float64)
            box_lower = np.maximum(cal_lower, _raw_to_units(calibration, self.policy.joint_min_raw))
            box_upper = np.minimum(cal_upper, _raw_to_units(calibration, self.policy.joint_max_raw))
            _require(bool(np.all(box_lower < box_upper)), "Sandbox joint box has empty intersection with calibration.")
            anchor = np.asarray(registration["digital_leader_seed_degrees"], dtype=np.float64)
            _require(
                bool(np.all(anchor >= box_lower - 1e-6) and np.all(anchor <= box_upper + 1e-6)),
                "Starting pose is outside the authorized sandbox joint box. Re-home or update policy before arming.",
            )
            if self.policy.safe_park_raw is not None:
                park_units = _raw_to_units(calibration, self.policy.safe_park_raw)
                route.check_observation(park_units)

            now_s = self._clock()
            telemetry_path = self.output_dir / "telemetry.jsonl"
            with self._lock:
                self._port = port
                self._profile = profile
                self._authority = authority
                self._bound = bound
                self._gateway = gateway
                self._route = route
                self._capture = capture
                self._session_ctx = session_ctx
                self._calibration = calibration
                self._cal_lower_units = cal_lower
                self._cal_upper_units = cal_upper
                self._box_lower_units = box_lower
                self._box_upper_units = box_upper
                self._anchor_units = anchor.copy()
                self._current_target = anchor.copy()
                self._arm_started_s = now_s
                self._last_heartbeat_s = now_s
                self._telemetry_path = telemetry_path
                self._armed = True
                self._last_sample = {
                    "t": 0.0,
                    "host_monotonic_s": now_s,
                    "requested": anchor.tolist(),
                    "command": anchor.tolist(),
                    "measured": list(registration["follower_start_degrees"]),
                    "measured_raw": list(registration["follower_start_raw"]),
                    "command_minus_measured": [0.0] * 6,
                    "trim_deg": [0.0] * 6,
                    "current_raw": None,
                }
                self._receipt = {
                    "schema": SANDBOX_SCHEMA,
                    "scope": self.policy.scope,
                    "proof_class": "physical_agent_sandbox_session",
                    "authority": {k: v for k, v in authority.items() if k != "expires_at"},
                    "bindings": bound,
                    "initial": initial,
                    "registration": registration,
                    "errors": [],
                }
                _atomic_json(self.output_dir / "session-receipt.json", self._receipt)

            worker = threading.Thread(target=self._control_loop, name="so101-agent-sandbox", daemon=False)
            self._worker = worker
            worker.start()
            return {
                "armed": True,
                "anchor_raw": list(registration["follower_start_raw"]),
                "anchor_units": anchor.tolist(),
                "box_lower_units": box_lower.tolist(),
                "box_upper_units": box_upper.tolist(),
                "expires_utc": authority["expires_utc"],
                "output_dir": str(self.output_dir),
            }
        except BaseException:
            if gateway is not None:
                try:
                    gateway.release_with_trace()
                except Exception:
                    pass
            if capture is not None:
                try:
                    capture.stop("Pre-arm refusal")
                    capture.thread.join()
                except Exception:
                    pass
            session_ctx.__exit__(None, None, None)
            raise

    def _validate_target(self, target: np.ndarray, *, check_step_from: np.ndarray) -> np.ndarray:
        arr = np.asarray(target, dtype=np.float64).copy()
        _require(arr.shape == (6,) and bool(np.all(np.isfinite(arr))), "Target must be six finite numbers.")
        assert self._box_lower_units is not None and self._box_upper_units is not None
        assert self._anchor_units is not None and self._route is not None
        _require(
            bool(np.all(arr >= self._box_lower_units - 1e-6) and np.all(arr <= self._box_upper_units + 1e-6)),
            "Requested target leaves the authorized sandbox joint box.",
        )
        # Keep strictly inside gateway excursion envelope from arm anchor.
        anchor_delta = arr - self._anchor_units
        anchor_delta[4] = shortest_delta_degrees(float(arr[4]), float(self._anchor_units[4]))
        excursion_limits = np.asarray(
            [self.policy.body_excursion_limit_deg] * 4 + [WRIST_ROLL_EXCURSION_LIMIT_DEG, GRIPPER_EXCURSION_LIMIT],
            dtype=np.float64,
        )
        _require(
            bool(np.all(np.abs(anchor_delta) <= excursion_limits)),
            "Requested target exceeds the gateway excursion envelope from the armed anchor.",
        )
        # Enforce per-command step limit.
        step_delta = arr - check_step_from
        step_delta[4] = shortest_delta_degrees(float(arr[4]), float(check_step_from[4]))
        step_limits = np.asarray([self.policy.max_command_step_deg] * 5 + [self.policy.max_gripper_step_pct])
        _require(
            bool(np.all(np.abs(step_delta) <= step_limits + 1e-9)),
            "Single command exceeds sandbox max_command_step_deg. Break large moves into smaller steps.",
        )
        # Proactively check the workcell collision & clearance guard before queuing any motion.
        self._route.check(check_step_from, arr, lambda: None)
        return np.clip(arr, self._box_lower_units, self._box_upper_units)

    def _submit_job(self, job: _MotionJob) -> dict[str, Any]:
        with self._lock:
            _require(self._armed, f"Sandbox is not armed (fault={self._fault}).")
            self._last_heartbeat_s = self._clock()
            self._job_queue.put(job)
        ok, payload = job.result_future.get()
        if not ok:
            raise payload
        return payload

    def move_joints(
        self,
        target_units: Any,
        *,
        duration_s: float | None = None,
        use_integral_trim: bool = True,
    ) -> dict[str, Any]:
        """Smoothly move all 6 joints inside the pre-verified sandbox box."""
        with self._lock:
            _require(self._armed and self._current_target is not None, "Sandbox is not armed.")
            start = self._current_target.copy()
            target = self._validate_target(np.asarray(target_units, dtype=np.float64), check_step_from=start)
        delta = np.abs(target - start)
        delta[4] = abs(shortest_delta_degrees(float(target[4]), float(start[4])))
        min_duration = float(np.max(delta / self.policy.rate_vector()))
        if duration_s is None:
            actual_duration = max(0.1, min_duration)
        else:
            _require(duration_s > 0.0 and np.isfinite(duration_s), "duration_s must be positive.")
            actual_duration = max(float(duration_s), min_duration)
        steps = max(1, int(np.ceil(actual_duration * self.policy.control_hz)))
        waypoints = _smoothstep_path(start, target, steps)
        return self._submit_job(_MotionJob("move", waypoints, use_integral_trim=use_integral_trim))

    def move_delta(
        self,
        deltas_by_joint: dict[str, float],
        *,
        duration_s: float | None = None,
        use_integral_trim: bool = True,
    ) -> dict[str, Any]:
        """Apply bounded relative deltas (degrees for arm joints, % for gripper)."""
        unknown = sorted(set(deltas_by_joint) - set(ROBOT_JOINTS))
        _require(not unknown, f"Unknown joint names in move_delta: {unknown}.")
        with self._lock:
            _require(self._armed and self._current_target is not None, "Sandbox is not armed.")
            target = self._current_target.copy()
        for joint, delta in deltas_by_joint.items():
            idx = ROBOT_JOINTS.index(joint)
            target[idx] += float(delta)
        return self.move_joints(target, duration_s=duration_s, use_integral_trim=use_integral_trim)

    def hold(self, duration_s: float, *, use_integral_trim: bool = True) -> dict[str, Any]:
        """Hold the current target cleanly for ``duration_s`` seconds."""
        _require(np.isfinite(duration_s) and duration_s > 0.0, "hold duration_s must be positive.")
        with self._lock:
            _require(self._armed and self._current_target is not None, "Sandbox is not armed.")
            target = self._current_target.copy()
        steps = max(1, int(round(duration_s * self.policy.control_hz)))
        waypoints = np.tile(target, (steps, 1))
        return self._submit_job(_MotionJob("hold", waypoints, use_integral_trim=use_integral_trim))

    def grip(self, target_pct: float, *, duration_s: float | None = None) -> dict[str, Any]:
        """Open or close the gripper with stall-safe contact latching below the gateway stall limit."""
        _require(np.isfinite(target_pct) and 0.0 <= float(target_pct) <= 100.0, "Gripper target must be 0..100%.")
        with self._lock:
            _require(self._armed and self._current_target is not None, "Sandbox is not armed.")
            start = self._current_target.copy()
            target = start.copy()
            target[5] = float(target_pct)
            target = self._validate_target(target, check_step_from=start)
        delta = abs(float(target[5] - start[5]))
        min_duration = delta / self.policy.max_gripper_speed_pct_s if delta > 0 else 0.1
        actual_duration = max(0.1, min_duration if duration_s is None else max(float(duration_s), min_duration))
        steps = max(1, int(np.ceil(actual_duration * self.policy.control_hz)))
        waypoints = _smoothstep_path(start, target, steps)
        return self._submit_job(_MotionJob("grip", waypoints, use_integral_trim=False))

    def safe_park(self) -> dict[str, Any]:
        """Smoothly ramp to ``policy.safe_park_raw`` (if configured), then disarm and verify all-off."""
        park_result: dict[str, Any] | None = None
        if self.armed and self.policy.safe_park_raw is not None and self._calibration is not None:
            park_units = _raw_to_units(self._calibration, self.policy.safe_park_raw)
            with self._lock:
                assert self._current_target is not None
                start = self._current_target.copy()
            # Safe-park may span more than one max_command_step_deg; validate route over whole segment.
            assert self._route is not None
            self._route.check(start, park_units, lambda: None)
            delta = np.abs(park_units - start)
            delta[4] = abs(shortest_delta_degrees(float(park_units[4]), float(start[4])))
            duration = max(0.2, float(np.max(delta / self.policy.rate_vector())))
            steps = max(1, int(np.ceil(duration * self.policy.control_hz)))
            waypoints = _smoothstep_path(start, park_units, steps)
            park_result = self._submit_job(_MotionJob("safe_park", waypoints, use_integral_trim=False))
        disarm_result = self.disarm()
        return {"safe_park_motion": park_result, **disarm_result}

    def disarm(self) -> dict[str, Any]:
        """Stop the 20 Hz loop, release torque with trace, and run independent torque-off verification."""
        self._stop_event.set()
        worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join()
        self._worker = None
        return dict(self._receipt)

    def _control_loop(self) -> None:
        assert self._gateway is not None and self._authority is not None
        assert self._current_target is not None and self._cal_lower_units is not None and self._cal_upper_units is not None
        assert self._telemetry_path is not None and self._route is not None
        gateway = self._gateway
        period = 1.0 / self.policy.control_hz
        tick_index = 0
        active_job: _MotionJob | None = None
        failure: str | None = None

        def fail_job(job: _MotionJob | None, error: BaseException) -> None:
            if job is not None:
                try:
                    job.result_future.put_nowait((False, error))
                except queue.Full:
                    pass

        try:
            with self._telemetry_path.open("a", encoding="utf-8") as log_stream:
                while not self._stop_event.is_set():
                    tick_index += 1
                    due = self._arm_started_s + tick_index * period
                    while not self._stop_event.is_set() and (remaining := due - self._clock()) > 0:
                        self._sleep(min(remaining, 0.005))
                    if self._stop_event.is_set():
                        break

                    # Enforce session expiry, camera liveness, and idle watchdog (when between jobs).
                    if self._now() > self._authority["expires_at"]:
                        raise PhysicalGatewayError("Sandbox session authorization expired; releasing torque.")
                    if self.policy.require_cameras and self._capture_ended.is_set():
                        raise PhysicalGatewayError(
                            "Camera recording stopped during sandbox session. " + "; ".join(self._capture_notes)
                        )

                    if active_job is None:
                        try:
                            active_job = self._job_queue.get_nowait()
                            active_job.started_s = self._clock()
                            if active_job.kind == "grip":
                                active_job.last_gripper_actual = None
                        except queue.Empty:
                            pass

                    if active_job is None:
                        with self._lock:
                            idle_s = self._clock() - self._last_heartbeat_s
                        if idle_s > self.policy.watchdog_idle_seconds:
                            if (
                                self.policy.safe_park_raw is not None
                                and self._calibration is not None
                                and not getattr(self, "_watchdog_parking", False)
                            ):
                                self._watchdog_parking = True
                                park_units = _raw_to_units(self._calibration, self.policy.safe_park_raw)
                                start = self._current_target.copy()
                                self._route.check(start, park_units, lambda: None)
                                delta = np.abs(park_units - start)
                                delta[4] = abs(shortest_delta_degrees(float(park_units[4]), float(start[4])))
                                dur = max(0.2, float(np.max(delta / self.policy.rate_vector())))
                                steps = max(1, int(np.ceil(dur * self.policy.control_hz)))
                                active_job = _MotionJob(
                                    "watchdog_park",
                                    _smoothstep_path(start, park_units, steps),
                                    use_integral_trim=False,
                                )
                            else:
                                raise PhysicalGatewayError(
                                    f"Agent watchdog expired after {idle_s:.1f} s without heartbeat or command."
                                )

                    prev_actual = (
                        np.asarray(self._last_sample["measured"], dtype=np.float64)
                        if self._last_sample is not None
                        else self._current_target.copy()
                    )

                    if active_job is not None:
                        desired = active_job.waypoints[active_job.index].copy()
                        use_trim = active_job.use_integral_trim
                        if active_job.kind == "grip":
                            closing = bool(active_job.waypoints[-1, 5] < active_job.waypoints[0, 5])
                            if closing:
                                # Never command further closed than contact_error_pct below measured
                                # so contact settling cannot exceed gateway GRIPPER_STALL_ERROR.
                                floor_pct = float(prev_actual[5] - self.policy.gripper_contact_error_pct)
                                desired[5] = max(float(desired[5]), floor_pct)
                    else:
                        desired = self._current_target.copy()
                        use_trim = True

                    # Apply bounded outer-loop integral trim (if enabled) while keeping
                    # the trimmed command strictly within calibrated limits & SyncRoute.
                    if use_trim:
                        cmd = self._trim.step(
                            desired,
                            prev_actual,
                            period,
                            lower_limits=self._cal_lower_units,
                            upper_limits=self._cal_upper_units,
                        )
                    else:
                        cmd = desired.copy()

                    # Check route on the actual command before writing to the bus.
                    self._route.check_observation(cmd)

                    elapsed = tick_index * period
                    gateway.leader.set_target(cmd)
                    sample = gateway.sample(elapsed)
                    measured = np.asarray(sample["follower_actual_position_degrees"], dtype=np.float64)
                    sent = np.asarray(sample["follower_command_degrees"], dtype=np.float64)
                    err = desired - measured
                    err[4] = shortest_delta_degrees(float(desired[4]), float(measured[4]))

                    # Handle stall-safe gripper contact latching during grip().
                    job_done = False
                    if active_job is not None:
                        active_job.peak_error = np.maximum(active_job.peak_error, np.abs(err))
                        if active_job.kind == "grip":
                            g_err = abs(float(sent[5] - measured[5]))
                            prev_g = active_job.last_gripper_actual
                            closing = bool(active_job.waypoints[-1, 5] < active_job.waypoints[0, 5])
                            if (
                                closing
                                and g_err >= self.policy.gripper_contact_error_pct
                                and prev_g is not None
                                and abs(float(measured[5]) - prev_g) <= self.policy.gripper_progress_epsilon_pct
                            ):
                                active_job.contact_stall_ticks += 1
                            else:
                                active_job.contact_stall_ticks = 0
                            active_job.last_gripper_actual = float(measured[5])
                            if active_job.contact_stall_ticks >= self.policy.gripper_contact_settle_ticks:
                                # Latch gently below gateway GRIPPER_STALL_ERROR so carrying never faults.
                                latched = float(
                                    np.clip(
                                        measured[5] - self.policy.gripper_hold_squeeze_pct,
                                        self._cal_lower_units[5],
                                        self._cal_upper_units[5],
                                    )
                                )
                                desired[5] = latched
                                active_job.grip_contact_detected = True
                                active_job.grip_latched_target_pct = latched
                                job_done = True
                        active_job.index += 1
                        if active_job.index >= len(active_job.waypoints):
                            job_done = True

                    row = {
                        "t": elapsed,
                        "host_monotonic_s": self._clock(),
                        "requested": desired.tolist(),
                        "command": sent.tolist(),
                        "measured": measured.tolist(),
                        "measured_raw": _units_to_raw(self._calibration, measured) if self._calibration else None,
                        "command_minus_measured": sample["leader_follower_error_degrees"],
                        "requested_minus_measured": err.tolist(),
                        "trim_deg": self._trim.trim.tolist(),
                        "current_raw": sample["available_motor_current_raw"],
                    }
                    print(json.dumps(row, allow_nan=False), file=log_stream)
                    self._telemetry_samples += 1
                    if self._telemetry_samples % 20 == 0:
                        log_stream.flush()
                    if self._capture is not None:
                        self._capture.sample(row["host_monotonic_s"], row)

                    with self._lock:
                        self._current_target = desired.copy()
                        self._last_sample = row

                    if active_job is not None and job_done:
                        finished_kind = active_job.kind
                        if finished_kind == "watchdog_park":
                            active_job = None
                            raise PhysicalGatewayError(
                                "Agent watchdog expired; arm safely parked and torque released."
                            )
                        payload: dict[str, Any] = {
                            "kind": finished_kind,
                            "status": "completed",
                            "ticks": active_job.index,
                            "final_target_units": desired.tolist(),
                            "final_measured_units": measured.tolist(),
                            "final_measured_raw": row["measured_raw"],
                            "peak_abs_requested_minus_measured": active_job.peak_error.tolist(),
                            "trim_deg": self._trim.trim.tolist(),
                        }
                        if finished_kind == "grip":
                            payload["contact_detected"] = active_job.grip_contact_detected
                            payload["latched_target_pct"] = active_job.grip_latched_target_pct
                        with self._lock:
                            self._last_heartbeat_s = self._clock()
                        active_job.result_future.put((True, payload))
                        active_job = None
        except BaseException as error:
            failure = f"{type(error).__name__}: {error}"
            with self._lock:
                self._fault = failure
                self._receipt["errors"].append(failure)
            fail_job(active_job, error)
            active_job = None
            while True:
                try:
                    pending = self._job_queue.get_nowait()
                except queue.Empty:
                    break
                fail_job(pending, error)
        finally:
            # Mark disarmed under _lock BEFORE draining pending jobs so concurrent
            # _submit_job() calls cannot enqueue after the drain and deadlock.
            with self._lock:
                self._armed = False
            # Fail any still-queued jobs cleanly if stopped mid-job.
            stop_err = PhysicalGatewayError(failure or "Sandbox disarmed before command completed.")
            fail_job(active_job, stop_err)
            while True:
                try:
                    pending = self._job_queue.get_nowait()
                except queue.Empty:
                    break
                fail_job(pending, stop_err)

            release = gateway.release_with_trace()
            if self._capture is not None:
                try:
                    self._capture.stop(failure)
                    self._capture.thread.join()
                except Exception as cam_err:
                    self._receipt["errors"].append(f"Camera stop: {cam_err}")

            independent_final: dict[str, Any] | None = None
            try:
                assert self._port is not None
                independent_final = read_stopped(
                    self._port, inspect=self._inspect, confirm_idle_current_plus1=True
                )
            except BaseException as err:
                self._receipt["errors"].append(f"Independent final read: {type(err).__name__}: {err}")

            if independent_final is not None and not independent_final["all_six_torque_off"]:
                self._receipt["errors"].append(f"Independent final read torque still on: {independent_final['torque']}")

            with self._lock:
                self._armed = False
                self._receipt["release"] = release
                self._receipt["independent_final"] = independent_final
                self._receipt["telemetry_samples"] = self._telemetry_samples
                self._receipt["camera_bundle"] = self._camera_bundle
                self._receipt["released_and_verified_off"] = bool(
                    independent_final is not None
                    and independent_final["all_six_torque_off"]
                    and release.get("all_off_sampled")
                    and not release.get("errors")
                )
                self._receipt["passed"] = bool(
                    not self._receipt["errors"] and self._receipt["released_and_verified_off"]
                )
                _atomic_json(self.output_dir / "session-receipt.json", self._receipt)
                if self._session_ctx is not None:
                    self._session_ctx.__exit__(None, None, None)
                    self._session_ctx = None


# --- JSON-lines daemon & CLI ------------------------------------------------


def handle_protocol_message(sandbox: AgentSandbox, request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Dispatch one JSON-lines agent command. Returns ``(response, should_exit)``."""
    op = request.get("op")
    try:
        if op == "ping":
            return {"ok": True, "op": op, "result": sandbox.ping()}, False
        if op == "observe":
            return {"ok": True, "op": op, "result": sandbox.observe()}, False
        if op == "arm":
            return {"ok": True, "op": op, "result": sandbox.arm()}, False
        if op == "hold":
            result = sandbox.hold(
                float(request["duration_s"]),
                use_integral_trim=bool(request.get("use_integral_trim", True)),
            )
            return {"ok": True, "op": op, "result": result}, False
        if op == "move_joints":
            result = sandbox.move_joints(
                request["target_units"],
                duration_s=request.get("duration_s"),
                use_integral_trim=bool(request.get("use_integral_trim", True)),
            )
            return {"ok": True, "op": op, "result": result}, False
        if op == "move_delta":
            result = sandbox.move_delta(
                request["deltas"],
                duration_s=request.get("duration_s"),
                use_integral_trim=bool(request.get("use_integral_trim", True)),
            )
            return {"ok": True, "op": op, "result": result}, False
        if op == "grip":
            result = sandbox.grip(
                float(request["target_pct"]),
                duration_s=request.get("duration_s"),
            )
            return {"ok": True, "op": op, "result": result}, False
        if op == "safe_park":
            return {"ok": True, "op": op, "result": sandbox.safe_park()}, False
        if op == "disarm":
            return {"ok": True, "op": op, "result": sandbox.disarm()}, False
        if op == "quit":
            receipt = sandbox.safe_park() if sandbox.armed else sandbox.disarm()
            return {"ok": True, "op": op, "result": receipt}, True
        raise PhysicalGatewayError(f"Unknown sandbox op: {op!r}")
    except Exception as error:
        return {
            "ok": False,
            "op": op,
            "error": f"{type(error).__name__}: {error}",
            "details": getattr(error, "details", None),
        }, False


def _load_policy(path: Path | None) -> SandboxPolicy:
    if path is None:
        return SandboxPolicy()
    return SandboxPolicy.from_dict(json.loads(path.read_text()))


def plan_offline(policy: SandboxPolicy, calibration_path: Path, *, include_idle_evidence: bool = True) -> dict[str, Any]:
    """Offline policy and calibration check. Opens no hardware or camera."""
    from .sync_route import SyncRoute

    cal_bytes = calibration_path.read_bytes()
    profile = sha256(cal_bytes).hexdigest()
    cal = json.loads(cal_bytes)
    cal_min = [int(cal[j]["range_min"]) for j in ROBOT_JOINTS]
    cal_max = [int(cal[j]["range_max"]) for j in ROBOT_JOINTS]
    box_min = [max(a, b) for a, b in zip(cal_min, policy.joint_min_raw, strict=True)]
    box_max = [min(a, b) for a, b in zip(cal_max, policy.joint_max_raw, strict=True)]
    _require(all(lo < hi for lo, hi in zip(box_min, box_max, strict=True)), "Policy box outside calibration.")
    park_check = None
    if policy.safe_park_raw is not None:
        route = SyncRoute(
            profile,
            rest_pad_min_pan_deg=policy.rest_pad_min_pan_deg,
            rest_pad_table_allowance_m=policy.rest_pad_table_allowance_m,
        )
        park_units = _raw_to_units(cal, policy.safe_park_raw)
        park_check = route.check_observation(park_units)
    return {
        "execution": "offline only, zero hardware access",
        "scope": policy.scope,
        "effective_box_raw": {"min": box_min, "max": box_max},
        "effective_box_units": {
            "min": _raw_to_units(cal, box_min).tolist(),
            "max": _raw_to_units(cal, box_max).tolist(),
        },
        "safe_park_route_check": park_check,
        "bindings": bindings(policy, profile, include_idle_evidence=include_idle_evidence),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=None, help="Optional JSON policy file.")
    parser.add_argument("--authority-dir", type=Path, default=ROOT / "runs/sandbox/authority")
    parser.add_argument("--output-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bindings", action="store_true", help="Print exact review/authorization bindings. Offline.")
    mode.add_argument("--plan", action="store_true", help="Validate policy against saved calibration. Offline.")
    mode.add_argument("--read-only", action="store_true", help="Zero-write stopped follower readback.")
    mode.add_argument("--serve", action="store_true", help="Run JSON-lines sandbox server on stdin/stdout.")
    args = parser.parse_args(argv)
    policy = _load_policy(args.policy)

    if args.bindings or args.plan or not (args.read_only or args.serve):
        from .teleop_recording import _calibration_paths

        cal_path = _calibration_paths()["follower"]
        if args.bindings:
            profile = _digest(cal_path)
            print(json.dumps(bindings(policy, profile), indent=2))
        else:
            print(json.dumps(plan_offline(policy, cal_path), indent=2))
        return 0

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs/sandbox/sessions" / stamp)
    sandbox = AgentSandbox(args.authority_dir, out_dir, policy)

    if args.read_only:
        print(json.dumps(sandbox.observe(), indent=2, default=str))
        return 0

    def interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        print(json.dumps({"ready": True, "scope": policy.scope, "output_dir": str(out_dir)}), file=protocol, flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError as err:
                print(json.dumps({"ok": False, "error": f"Invalid JSON: {err}"}), file=protocol, flush=True)
                continue
            resp, should_exit = handle_protocol_message(sandbox, req)
            print(json.dumps(resp, default=str), file=protocol, flush=True)
            if should_exit:
                break
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        if sandbox.armed:
            try:
                sandbox.safe_park()
            except Exception:
                sandbox.disarm()
    return 0 if not sandbox.fault else 1


if __name__ == "__main__":
    raise SystemExit(main())
