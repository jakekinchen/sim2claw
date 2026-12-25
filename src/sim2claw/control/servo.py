"""Bounded 20-50 Hz continuous teleoperation servo controller for the SO-101 arm.

Consumes the unified ``gyroid.teleop_intent.v1`` intent stream (from hand tracking,
RGB-D, head-mounted XR, or gamepad with zero controller changes) and drives an
``SO101Arm`` (either isolated ``sim=True`` or explicitly authorized live hardware)
through real MuJoCo kinematics, calibrated joint limits, spherical/workspace reach
clamping, and optional ``pendant_motion`` collision-aware QP bounds.

Real-time safety invariants:
- Disarmed on startup and restore; never energizes motors until ``start()`` is called.
- Depth-1 overwrite latest-setpoint buffer (zero FIFO backlog queueing).
- Strict monotonic ``seq`` ordering per source (rejects out-of-order / duplicates).
- Hard TTL expiry (default 120 ms): stale packets immediately trigger
  ``holding_stale`` with zero velocity and latched grip.
- Tracking loss / low confidence / mid-clutch hand-ID swap immediately trigger
  ``holding_loss`` with zero velocity, latched grip, and buffer clear.
- Independent deadman clutch (``clutch_engaged``): releasing clutch cleanly pauses
  in ``armed_idle`` without releasing grip; re-engaging re-anchors from the current
  measured TCP pose (0.0 mm jump on resume).
- Anti-windup boundary clamping on workspace, reach, joint, and collision limits:
  immediate smooth reversal with zero snap-back jump.
- Instant ``stop()`` / ``estop()`` preemption clearing all buffered intents.
- Optional non-blocking ``gyroidd`` receipt/telemetry emitter (zero network calls
  unless ``gyroidd_url`` is explicitly configured).
"""

from __future__ import annotations

import functools
import http.client
import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from sim2claw.pendant_motion import (
    MAX_DRAG_STEP_M,
    MAX_LOCAL_JOINT_STEP_DEG,
    MAX_REACH_M,
    _CollisionProbe,
    _effective_trust_bounds,
    _solve_collision_qp_step,
    sim_rad_to_physical_units,
    solve_convex_qp,
)
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

from .arm import DEFAULT_MOTION_ACCELERATION, DEFAULT_MOTION_VELOCITY, SO101Arm
from .poses import JOINTS, pose_raw_to_user, user_to_raw

TELEOP_INTENT_SCHEMA = "gyroid.teleop_intent.v1"
SERVO_STATUS_SCHEMA = "sim2claw.servo_status.v1"
SERVO_RECEIPT_SCHEMA = "sim2claw.servo_receipt.v1"
SERVO_SAMPLE_EVENT_TYPES: frozenset[str] = frozenset(
    {"servo_started", "servo_state_change", "servo_telemetry"}
)
SERVO_TERMINAL_EVENT_TYPES: frozenset[str] = frozenset({"servo_stopped", "servo_estop"})

DEFAULT_CONTROL_HZ = 30.0
MIN_CONTROL_HZ = 20.0
MAX_CONTROL_HZ = 50.0
DEFAULT_TTL_MS = 120.0
MIN_RGBD_DEPTH_CONFIDENCE = 0.70

VALID_MODALITIES: frozenset[str] = frozenset(
    {"rgb_webcam", "rgbd_fixed", "head_mounted_xr", "gamepad"}
)
VALID_SERVO_STATES: frozenset[str] = frozenset(
    {
        "disarmed",
        "armed_idle",
        "following",
        "holding_loss",
        "holding_stale",
        "clamped",
        "stopped",
    }
)


class ServoIntentError(ValueError):
    """Raised when a ``gyroid.teleop_intent.v1`` payload fails validation."""


class ServoAuthorizationError(PermissionError):
    """Legacy export retained for API compatibility; servo start does not enforce a supervision-only gate."""


def is_sim_arm(arm: SO101Arm) -> bool:
    """Return True iff ``arm`` is backed by a simulation bus (never physical hardware)."""
    return str(getattr(arm, "mode", "live")).strip().lower() == "sim"


def _require_finite_vec3(vec: Any, *, name: str) -> tuple[float, float, float]:
    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)) or len(vec) != 3:
        raise ServoIntentError(f"{name} must be a 3-element numeric sequence, got {vec!r}")
    out: list[float] = []
    for item in vec:
        if isinstance(item, bool):
            raise ServoIntentError(f"{name} must contain finite floats, not booleans: {vec!r}")
        val = float(item)
        if not math.isfinite(val):
            raise ServoIntentError(f"{name} must contain finite floats: {vec!r}")
        out.append(val)
    return (out[0], out[1], out[2])


def _require_bool_vec3(mask: Any, *, name: str) -> tuple[bool, bool, bool]:
    if not isinstance(mask, Sequence) or isinstance(mask, (str, bytes)) or len(mask) != 3:
        raise ServoIntentError(f"{name} must be a 3-element boolean sequence, got {mask!r}")
    if any(type(v) is not bool for v in mask):
        raise ServoIntentError(f"{name} must contain strict booleans, got {mask!r}")
    return (mask[0], mask[1], mask[2])


def _require_unit_interval(val: Any, *, name: str) -> float:
    if isinstance(val, bool):
        raise ServoIntentError(f"{name} must be a float in [0.0, 1.0], got {val!r}")
    f = float(val)
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        raise ServoIntentError(f"{name} must lie in [0.0, 1.0], got {val!r}")
    return f


@dataclass(frozen=True)
class TeleopIntentPacket:
    """Validated ``gyroid.teleop_intent.v1`` packet accepted by ``SO101ContinuousServo``."""

    source_id: str
    seq: int
    capture_monotonic_s: float
    valid: bool
    hand_id: str | None
    confidence: float
    clutch_engaged: bool
    axis_mask: tuple[bool, bool, bool]
    rel_pos_m: tuple[float, float, float]
    grip_norm: float
    grip_confidence: float
    modality: str
    reference_frame: str = "world_table_z_up_m"
    depth_valid: bool | None = None
    depth_confidence: float | None = None
    depth_roi: str | None = None
    intent_only: bool = True
    schema_version: str = TELEOP_INTENT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != TELEOP_INTENT_SCHEMA:
            raise ServoIntentError(
                f"Expected schema_version={TELEOP_INTENT_SCHEMA!r}, got {self.schema_version!r}"
            )
        if self.intent_only is not True:
            raise ServoIntentError("TeleopIntent must strictly preserve intent_only=True")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ServoIntentError("source_id must be a non-empty string")
        if type(self.seq) is not int or self.seq < 0:
            raise ServoIntentError(f"seq must be a non-negative int, got {self.seq!r}")
        if isinstance(self.capture_monotonic_s, bool) or not math.isfinite(self.capture_monotonic_s) or self.capture_monotonic_s < 0.0:
            raise ServoIntentError(
                f"capture_monotonic_s must be finite and >= 0, got {self.capture_monotonic_s!r}"
            )
        if type(self.valid) is not bool:
            raise ServoIntentError(f"valid must be a bool, got {self.valid!r}")
        if type(self.clutch_engaged) is not bool:
            raise ServoIntentError(f"clutch_engaged must be a bool, got {self.clutch_engaged!r}")
        _require_unit_interval(self.confidence, name="confidence")
        _require_bool_vec3(self.axis_mask, name="axis_mask")
        _require_finite_vec3(self.rel_pos_m, name="rel_pos_m")
        _require_unit_interval(self.grip_norm, name="grip_norm")
        _require_unit_interval(self.grip_confidence, name="grip_confidence")
        if self.modality not in VALID_MODALITIES:
            raise ServoIntentError(
                f"Unsupported modality {self.modality!r}; expected one of {sorted(VALID_MODALITIES)}"
            )
        if self.modality == "head_mounted_xr" and self.reference_frame == "head_locked":
            raise ServoIntentError("head_mounted_xr refuses head_locked reference_frame")
        if self.depth_valid is not None and type(self.depth_valid) is not bool:
            raise ServoIntentError(f"depth_valid must be bool or None, got {self.depth_valid!r}")
        if self.depth_confidence is not None:
            _require_unit_interval(self.depth_confidence, name="depth_confidence")

    @classmethod
    def from_any(cls, payload: "TeleopIntentPacket | Mapping[str, Any] | Any") -> "TeleopIntentPacket":
        """Normalize a dict, ``TeleopIntentPacket``, or Gyroid ``TeleopIntent`` object."""
        if isinstance(payload, cls):
            return payload
        if hasattr(payload, "to_dict") and callable(payload.to_dict):
            data = payload.to_dict()
        elif isinstance(payload, Mapping):
            data = payload
        else:
            raise ServoIntentError(f"Expected mapping or TeleopIntent object, got {type(payload).__name__}")

        missing = [
            k
            for k in (
                "source_id",
                "seq",
                "capture_monotonic_s",
                "valid",
                "confidence",
                "clutch_engaged",
                "axis_mask",
                "rel_pos_m",
                "grip_norm",
                "grip_confidence",
                "modality",
            )
            if k not in data
        ]
        if missing:
            raise ServoIntentError(f"Missing required teleop intent field(s): {', '.join(missing)}")

        raw_seq = data["seq"]
        if type(raw_seq) is not int:
            raise ServoIntentError(f"seq must be an int, got {raw_seq!r}")

        raw_modality = data["modality"]
        modality_str = str(getattr(raw_modality, "value", raw_modality))

        raw_intent_only = data.get("intent_only", True)
        if type(raw_intent_only) is not bool:
            raise ServoIntentError(f"intent_only must be a bool, got {raw_intent_only!r}")

        raw_capture = data["capture_monotonic_s"]
        if isinstance(raw_capture, bool):
            raise ServoIntentError("capture_monotonic_s must be numeric, not bool")

        raw_depth_conf = data.get("depth_confidence")
        if isinstance(raw_depth_conf, bool):
            raise ServoIntentError("depth_confidence must be numeric or None, not bool")

        return cls(
            schema_version=str(data.get("schema_version", TELEOP_INTENT_SCHEMA)),
            intent_only=raw_intent_only,
            source_id=str(data["source_id"]),
            seq=raw_seq,
            capture_monotonic_s=float(raw_capture),
            valid=data["valid"],
            hand_id=None if data.get("hand_id") is None else str(data["hand_id"]),
            confidence=_require_unit_interval(data["confidence"], name="confidence"),
            clutch_engaged=data["clutch_engaged"],
            axis_mask=_require_bool_vec3(data["axis_mask"], name="axis_mask"),
            rel_pos_m=_require_finite_vec3(data["rel_pos_m"], name="rel_pos_m"),
            grip_norm=_require_unit_interval(data["grip_norm"], name="grip_norm"),
            grip_confidence=_require_unit_interval(data["grip_confidence"], name="grip_confidence"),
            modality=modality_str,
            reference_frame=str(data.get("reference_frame", "world_table_z_up_m")),
            depth_valid=data.get("depth_valid"),
            depth_confidence=None if raw_depth_conf is None else float(raw_depth_conf),
            depth_roi=None if data.get("depth_roi") is None else str(data["depth_roi"]),
        )


@dataclass(frozen=True)
class ServoConfig:
    """Bounded continuous servo loop configuration."""

    control_hz: float = DEFAULT_CONTROL_HZ
    ttl_ms: float = DEFAULT_TTL_MS
    max_tcp_speed_m_s: float = 0.25
    max_step_m: float = MAX_DRAG_STEP_M
    max_joint_step_deg: float = MAX_LOCAL_JOINT_STEP_DEG
    max_grip_rate_per_s: float = 2.0
    min_confidence: float = 0.60
    min_grip_confidence: float = 0.60
    max_reach_m: float = MAX_REACH_M
    workspace_min_m: tuple[float, float, float] | None = None
    workspace_max_m: tuple[float, float, float] | None = None
    use_collision_bounds: bool = True
    gripper_closed_pct: float = 0.0
    gripper_open_pct: float = 100.0
    min_depth_confidence: float = MIN_RGBD_DEPTH_CONFIDENCE
    auto_degrade_rgbd_on_depth_dropout: bool = True
    fallback_2d_axis_mask: tuple[bool, bool, bool] = (True, False, True)
    allowed_source_id: str | None = None
    gyroidd_url: str | None = None
    gyroidd_workcell_id: str = "chess_bench"
    gyroidd_token: str | None = None
    gyroidd_emit_interval_s: float = 0.20
    gyroidd_timeout_s: float = 1.0
    gyroidd_actor_id: str | None = None
    gyroidd_interface: str = "sim2claw_control_servo"

    def __post_init__(self) -> None:
        if (
            isinstance(self.control_hz, bool)
            or not math.isfinite(self.control_hz)
            or not (MIN_CONTROL_HZ <= self.control_hz <= MAX_CONTROL_HZ)
        ):
            raise ValueError(
                f"control_hz must lie in [{MIN_CONTROL_HZ}, {MAX_CONTROL_HZ}] Hz, got {self.control_hz!r}"
            )
        if isinstance(self.ttl_ms, bool) or not math.isfinite(self.ttl_ms) or self.ttl_ms <= 0.0:
            raise ValueError(f"ttl_ms must be finite and > 0, got {self.ttl_ms!r}")
        if not math.isfinite(self.max_tcp_speed_m_s) or self.max_tcp_speed_m_s <= 0.0:
            raise ValueError("max_tcp_speed_m_s must be finite and > 0")
        if not math.isfinite(self.max_step_m) or self.max_step_m <= 0.0:
            raise ValueError("max_step_m must be finite and > 0")
        if not math.isfinite(self.max_joint_step_deg) or not (0.1 <= self.max_joint_step_deg <= MAX_LOCAL_JOINT_STEP_DEG):
            raise ValueError(f"max_joint_step_deg must be in [0.1, {MAX_LOCAL_JOINT_STEP_DEG}]")
        if not math.isfinite(self.max_grip_rate_per_s) or self.max_grip_rate_per_s <= 0.0:
            raise ValueError("max_grip_rate_per_s must be finite and > 0")
        if not math.isfinite(self.max_reach_m) or self.max_reach_m <= 0.05:
            raise ValueError("max_reach_m must be finite and > 0.05 m")
        _require_unit_interval(self.min_confidence, name="min_confidence")
        _require_unit_interval(self.min_grip_confidence, name="min_grip_confidence")
        _require_unit_interval(self.min_depth_confidence, name="min_depth_confidence")
        _require_bool_vec3(self.fallback_2d_axis_mask, name="fallback_2d_axis_mask")
        if self.workspace_min_m is not None:
            _require_finite_vec3(self.workspace_min_m, name="workspace_min_m")
        if self.workspace_max_m is not None:
            _require_finite_vec3(self.workspace_max_m, name="workspace_max_m")
        if self.workspace_min_m is not None and self.workspace_max_m is not None:
            if any(lo >= hi for lo, hi in zip(self.workspace_min_m, self.workspace_max_m, strict=True)):
                raise ValueError("workspace_min_m must be strictly less than workspace_max_m on all axes")
        if self.gripper_open_pct <= self.gripper_closed_pct:
            raise ValueError("gripper_open_pct must be strictly greater than gripper_closed_pct")
        if not math.isfinite(self.gyroidd_emit_interval_s) or self.gyroidd_emit_interval_s < 0.0:
            raise ValueError("gyroidd_emit_interval_s must be finite and >= 0")
        if (
            isinstance(self.gyroidd_timeout_s, bool)
            or not math.isfinite(self.gyroidd_timeout_s)
            or self.gyroidd_timeout_s <= 0.0
        ):
            raise ValueError("gyroidd_timeout_s must be finite and > 0")
        if self.gyroidd_actor_id is not None and not str(self.gyroidd_actor_id).strip():
            raise ValueError("gyroidd_actor_id must be non-empty when set")
        if not isinstance(self.gyroidd_interface, str) or not self.gyroidd_interface.strip():
            raise ValueError("gyroidd_interface must be a non-empty string")
        if self.gyroidd_url is not None:
            parsed = urllib.parse.urlsplit(self.gyroidd_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"Invalid gyroidd_url: {self.gyroidd_url!r}")


@dataclass(frozen=True)
class ServoPushReceipt:
    """Result of submitting a ``gyroid.teleop_intent.v1`` packet to the depth-1 buffer."""

    accepted: bool
    reason: str
    seq: int
    source_id: str
    modality: str
    overwrote_pending: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ServoSnapshot:
    """Complete telemetry snapshot reported on every servo step and status query."""

    schema_version: str
    state: str
    reason_code: str
    running: bool
    armed: bool
    sim: bool
    supervised_enable: bool
    control_hz: float
    ttl_ms: float
    tick_index: int
    timestamp_monotonic_s: float
    timestamp_wall_s: float
    active_source_id: str | None
    modality: str | None
    active_hand_id: str | None
    intent_seq: int | None
    intent_age_ms: float | None
    clutch_engaged: bool
    effective_axis_mask: tuple[bool, bool, bool]
    degraded_to_2d: bool
    reanchored_this_tick: bool
    intended_tcp_m: tuple[float, float, float]
    feasible_tcp_m: tuple[float, float, float]
    measured_tcp_m: tuple[float, float, float]
    intended_grip: float
    feasible_grip: float
    measured_grip: float
    grip_latched: bool
    step_displacement_m: float
    velocity_m_s: tuple[float, float, float]
    clamped: bool
    clamped_reason: str | None
    collision_bounds_enabled: bool
    measured_joints: dict[str, float]
    buffer_depth: int
    stats: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        intended_tcp = [round(v, 6) for v in self.intended_tcp_m]
        feasible_tcp = [round(v, 6) for v in self.feasible_tcp_m]
        measured_tcp = [round(v, 6) for v in self.measured_tcp_m]
        intended_g = round(self.intended_grip, 6)
        feasible_g = round(self.feasible_grip, 6)
        measured_g = round(self.measured_grip, 6)
        return {
            "schema_version": self.schema_version,
            "state": self.state,
            "reason_code": self.reason_code,
            "running": self.running,
            "armed": self.armed,
            "sim": self.sim,
            "supervised_enable": self.supervised_enable,
            "control_hz": self.control_hz,
            "ttl_ms": self.ttl_ms,
            "tick_index": self.tick_index,
            "timestamp_monotonic_s": round(self.timestamp_monotonic_s, 6),
            "timestamp_wall_s": round(self.timestamp_wall_s, 6),
            "active_source_id": self.active_source_id,
            "modality": self.modality,
            "active_hand_id": self.active_hand_id,
            "intent_seq": self.intent_seq,
            "intent_age_ms": None if self.intent_age_ms is None else round(self.intent_age_ms, 3),
            "clutch_engaged": self.clutch_engaged,
            "effective_axis_mask": list(self.effective_axis_mask),
            "degraded_to_2d": self.degraded_to_2d,
            "reanchored_this_tick": self.reanchored_this_tick,
            "intended_tcp_m": intended_tcp,
            "feasible_tcp_m": feasible_tcp,
            "measured_tcp_m": measured_tcp,
            "intended_grip": intended_g,
            "feasible_grip": feasible_g,
            "measured_grip": measured_g,
            "intended": {"tcp_m": intended_tcp, "grip": intended_g},
            "feasible": {"tcp_m": feasible_tcp, "grip": feasible_g},
            "measured": {"tcp_m": measured_tcp, "grip": measured_g},
            "grip_latched": self.grip_latched,
            "step_displacement_m": round(self.step_displacement_m, 6),
            "velocity_m_s": [round(v, 6) for v in self.velocity_m_s],
            "clamped": self.clamped,
            "clamped_reason": self.clamped_reason,
            "collision_bounds_enabled": self.collision_bounds_enabled,
            "measured_joints": {k: round(float(v), 4) for k, v in self.measured_joints.items()},
            "buffer_depth": self.buffer_depth,
            "stats": dict(self.stats),
        }


_KINEMATICS_LOCK = threading.Lock()


@functools.lru_cache(maxsize=1)
def _shared_collision_probe() -> _CollisionProbe:
    """Lazily compile and cache one reusable MuJoCo collision probe for servo kinematics."""
    return _CollisionProbe(RECALIBRATED_FOLLOWER_PROFILE)


def _solve_joint_box_only_step(
    probe: _CollisionProbe,
    q: np.ndarray,
    start: np.ndarray,
    delta: np.ndarray,
    *,
    lo_dq: np.ndarray,
    hi_dq: np.ndarray,
    damping: float,
    axis_scale: np.ndarray,
    n_iters: int = 3,
) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Bounded differential QP using only calibrated joint limits + local trust region."""
    out = q.copy()
    target_pos = start + delta
    radius = math.radians(MAX_LOCAL_JOINT_STEP_DEG)
    C = np.zeros((8, 4), dtype=np.float64)
    d_rhs = np.zeros(8, dtype=np.float64)
    for i in range(4):
        C[2 * i, i] = 1.0
        d_rhs[2 * i] = float(hi_dq[i])
        C[2 * i + 1, i] = -1.0
        d_rhs[2 * i + 1] = float(-lo_dq[i])

    binding_reason: str | None = None
    for it in range(n_iters):
        cur_pos, _rot, jp, _jr = probe.forward(out)
        err = target_pos - cur_pos
        if it > 0 and float(np.linalg.norm(err)) < 2.5e-5:
            break
        offset = out[:4] - q[:4]
        Jp_s = axis_scale[:, None] * jp
        rhs_p = axis_scale * (err + jp @ offset)
        H = Jp_s.T @ Jp_s + (damping * damping) * np.eye(4, dtype=np.float64)
        g = -(Jp_s.T @ rhs_p)
        dq, feasible, mu = solve_convex_qp(H, g, C, d_rhs)
        if not feasible:
            dq = np.zeros(4, dtype=np.float64)
        elif mu.shape[0] >= 8 and float(np.max(mu[:8])) > 1e-5:
            for i in range(4):
                if mu[2 * i] > 1e-5 and float(hi_dq[i]) < radius - 1e-5:
                    binding_reason = f"joint_limit:{JOINTS[i]}"
                    break
                if mu[2 * i + 1] > 1e-5 and float(lo_dq[i]) > -radius + 1e-5:
                    binding_reason = f"joint_limit:{JOINTS[i]}"
                    break
        out[:4] = q[:4] + np.clip(dq, lo_dq, hi_dq)

    pos_final, _, _, _ = probe.forward(out)
    return out, pos_final, binding_reason


def _is_terminal_servo_payload(payload: Mapping[str, Any]) -> bool:
    kind = payload.get("receipt_kind")
    if isinstance(kind, str) and kind.strip():
        return kind.strip().lower() == "terminal"
    event_type = str(payload.get("event_type") or "").strip()
    return event_type in SERVO_TERMINAL_EVENT_TYPES


def _resolve_gyroidd_endpoints(
    url: str, *, workcell_id: str
) -> tuple[str, str, str | None]:
    """Resolve ``(receipt_endpoint, sample_endpoint, workcell_url)`` for a ``gyroidd`` URL.

    - Root base URLs (``http://127.0.0.1:8770``) route high-rate samples to
      ``/v1/workcells/{env}/servo/samples`` and terminal receipts to
      ``/v1/workcells/{env}/receipts/servo``, never to ``/receipts/physical``.
    - Workcell root URLs (``.../v1/workcells/{env}``) behave identically.
    - Explicit custom path URLs are preserved verbatim for mock/webhook compatibility,
      deriving ``workcell_url`` only when the path is under ``/v1/workcells/{env}/...``.
    """
    parsed = urllib.parse.urlsplit(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    raw_path = parsed.path or ""
    parts = [p for p in raw_path.strip("/").split("/") if p]
    quoted_wc = urllib.parse.quote(workcell_id, safe="")

    if not parts:
        wc_url = f"{origin}/v1/workcells/{quoted_wc}"
        return f"{wc_url}/receipts/servo", f"{wc_url}/servo/samples", wc_url
    if len(parts) == 3 and parts[:2] == ["v1", "workcells"]:
        wc_url = f"{origin}/v1/workcells/{parts[2]}"
        return f"{wc_url}/receipts/servo", f"{wc_url}/servo/samples", wc_url

    wc_url = (
        f"{origin}/v1/workcells/{parts[2]}"
        if len(parts) >= 4 and parts[:2] == ["v1", "workcells"]
        else None
    )
    return url, url, wc_url


def _parse_http_error_json(exc: urllib.error.HTTPError) -> tuple[str | None, dict[str, Any]]:
    try:
        raw = exc.read()
    except Exception:
        return None, {}
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return None, {}
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None, {}
    if not isinstance(doc, Mapping):
        return None, {}
    err = doc.get("error")
    if not isinstance(err, Mapping):
        return None, {}
    code = err.get("code")
    details = err.get("details")
    return (
        str(code) if isinstance(code, str) else None,
        dict(details) if isinstance(details, Mapping) else {},
    )


class _AsyncGyroiddEmitter:
    """Strictly non-blocking HTTP JSON emitter separating high-rate samples from terminal receipts.

    - High-rate samples (``servo_started``, ``servo_state_change``, ``servo_telemetry``)
      use a bounded drop-oldest ring and POST to ``/v1/workcells/{env}/servo/samples``.
    - Terminal outcomes (``servo_stopped``, ``servo_estop``) use a separate queue so
      high-rate telemetry never displaces terminal receipts, and POST to
      ``/v1/workcells/{env}/receipts/servo``.
    - Sends all mandatory ``gyroidd`` mutation headers/fields with stable idempotency keys,
      lazy workcell revision sync (gracefully skipped for POST-only mocks), and bounded
      ``409 revision_conflict`` retries reusing the exact same ``idempotency_key``.
    """

    def __init__(
        self,
        url: str,
        *,
        workcell_id: str = "chess_bench",
        token: str | None = None,
        timeout_s: float = 1.0,
        max_queue: int = 32,
        max_revision_retries: int = 3,
    ) -> None:
        self.receipt_endpoint, self.sample_endpoint, self.workcell_url = _resolve_gyroidd_endpoints(
            url, workcell_id=workcell_id
        )
        # Preserve ``self.endpoint`` attribute for compatibility with callers/tests.
        self.endpoint = self.receipt_endpoint
        self.token = token
        self.timeout_s = max(0.05, float(timeout_s))
        self.max_revision_retries = max(0, int(max_revision_retries))
        self._max_sample_queue = max(4, int(max_queue))

        self._sample_queue: deque[dict[str, Any]] = deque()
        self._terminal_queue: deque[dict[str, Any]] = deque()
        self._cv = threading.Condition()
        self._in_flight = 0
        self._closing = False
        self._stop_event = threading.Event()

        self._current_revision: int | None = None
        self._workcell_get_unsupported = False

        self._stats_lock = threading.Lock()
        self.emitted_count = 0
        self.error_count = 0
        self.samples_emitted = 0
        self.sample_errors = 0
        self.samples_dropped = 0
        self.terminal_receipts_emitted = 0
        self.terminal_receipt_errors = 0
        self.revision_conflicts_retried = 0
        self.last_error: str | None = None

        self._thread = threading.Thread(target=self._worker, name="servo-gyroidd-emitter", daemon=True)
        self._thread.start()

    def enqueue(self, payload: dict[str, Any]) -> None:
        if _is_terminal_servo_payload(payload):
            self.enqueue_terminal(payload)
        else:
            self.enqueue_sample(payload)

    def enqueue_sample(self, payload: dict[str, Any]) -> None:
        with self._cv:
            if self._stop_event.is_set():
                return
            if len(self._sample_queue) >= self._max_sample_queue:
                self._sample_queue.popleft()
                with self._stats_lock:
                    self.samples_dropped += 1
            self._sample_queue.append(payload)
            self._cv.notify_all()

    def enqueue_terminal(self, payload: dict[str, Any]) -> None:
        with self._cv:
            if self._stop_event.is_set():
                return
            self._terminal_queue.append(payload)
            self._cv.notify_all()

    def flush(self, timeout_s: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cv:
            while self._sample_queue or self._terminal_queue or self._in_flight > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cv.wait(timeout=rem)
            return True

    def close(self, *, drain_timeout_s: float = 1.0) -> None:
        deadline = time.monotonic() + max(0.0, float(drain_timeout_s))
        with self._cv:
            self._closing = True
            self._cv.notify_all()
            while self._sample_queue or self._terminal_queue or self._in_flight > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cv.wait(timeout=rem)
            if self._sample_queue:
                dropped = len(self._sample_queue)
                self._sample_queue.clear()
                with self._stats_lock:
                    self.samples_dropped += dropped
            self._stop_event.set()
            self._cv.notify_all()
        join_rem = max(0.05, deadline - time.monotonic())
        self._thread.join(timeout=join_rem)

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._sample_queue and not self._terminal_queue:
                    if self._stop_event.is_set():
                        return
                    self._cv.wait(timeout=0.1)
                if self._closing and self._terminal_queue and len(self._sample_queue) > 8:
                    # Prioritize terminal receipt over deep stale telemetry backlog during shutdown.
                    item = self._terminal_queue.popleft()
                elif self._sample_queue:
                    item = self._sample_queue.popleft()
                else:
                    item = self._terminal_queue.popleft()
                self._in_flight += 1
            try:
                self._post(item)
            finally:
                with self._cv:
                    self._in_flight -= 1
                    self._cv.notify_all()

    def stats_snapshot(self) -> dict[str, int]:
        with self._stats_lock:
            return {
                "emitted_count": self.emitted_count,
                "error_count": self.error_count,
                "samples_emitted": self.samples_emitted,
                "sample_errors": self.sample_errors,
                "samples_dropped": self.samples_dropped,
                "terminal_receipts_emitted": self.terminal_receipts_emitted,
                "terminal_receipt_errors": self.terminal_receipt_errors,
                "revision_conflicts_retried": self.revision_conflicts_retried,
            }

    def _record_success(self, *, is_terminal: bool) -> None:
        with self._stats_lock:
            self.emitted_count += 1
            if is_terminal:
                if hasattr(self, "terminal_receipts_emitted"):
                    self.terminal_receipts_emitted += 1
            else:
                if hasattr(self, "samples_emitted"):
                    self.samples_emitted += 1

    def _record_error(self, *, is_terminal: bool, reason: str) -> None:
        with self._stats_lock:
            self.error_count += 1
            if is_terminal:
                if hasattr(self, "terminal_receipt_errors"):
                    self.terminal_receipt_errors += 1
            else:
                if hasattr(self, "sample_errors"):
                    self.sample_errors += 1
            if hasattr(self, "last_error"):
                self.last_error = reason

    def _sync_revision(self) -> tuple[int | None, str]:
        workcell_url = getattr(self, "workcell_url", None)
        if not workcell_url:
            return 0, "unsupported"
        headers: dict[str, str] = {"Accept": "application/json"}
        token = getattr(self, "token", None)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(workcell_url, headers=headers, method="GET")
        timeout_s = max(0.05, float(getattr(self, "timeout_s", 1.0)))
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            if isinstance(raw, (bytes, bytearray)) and raw:
                doc = json.loads(raw.decode("utf-8"))
                if (
                    isinstance(doc, Mapping)
                    and isinstance(doc.get("result"), Mapping)
                    and type(doc["result"].get("revision")) is int
                    and doc["result"]["revision"] >= 0
                ):
                    return doc["result"]["revision"], "ok"
            return 0, "unsupported"
        except urllib.error.HTTPError as exc:
            if exc.code in {404, 405, 501}:
                return 0, "unsupported"
            err_code, _ = _parse_http_error_json(exc)
            return None, f"http_{exc.code}:{err_code}" if err_code else f"http_{exc.code}"
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
            return None, type(exc).__name__

    def _post(self, payload: dict[str, Any]) -> None:
        is_terminal = _is_terminal_servo_payload(payload)
        target_url = (
            getattr(self, "receipt_endpoint", self.endpoint)
            if is_terminal
            else getattr(self, "sample_endpoint", self.endpoint)
        )
        workcell_url = getattr(self, "workcell_url", None)
        cur_rev = getattr(self, "_current_revision", None)
        get_unsupported = bool(getattr(self, "_workcell_get_unsupported", False))
        max_retries = max(0, int(getattr(self, "max_revision_retries", 3)))
        timeout_s = max(0.05, float(getattr(self, "timeout_s", 1.0)))
        token = getattr(self, "token", None)

        if cur_rev is None:
            if workcell_url is not None and not get_unsupported:
                synced_rev, sync_status = _AsyncGyroiddEmitter._sync_revision(self)
                if sync_status == "ok" and synced_rev is not None:
                    cur_rev = synced_rev
                    self._current_revision = synced_rev
                elif sync_status == "unsupported":
                    self._workcell_get_unsupported = True
                    cur_rev = 0
                    self._current_revision = 0
                else:
                    _AsyncGyroiddEmitter._record_error(
                        self, is_terminal=is_terminal, reason=f"sync_{sync_status}"
                    )
                    return
            else:
                cur_rev = 0

        sim_flag = bool(payload.get("sim", True))
        supervised_flag = bool(payload.get("supervised_enable", False))
        event_type = str(payload.get("event_type") or ("servo_stopped" if is_terminal else "servo_telemetry")).strip()
        run_id = str(payload.get("run_id") or "servo-unstarted").strip()
        idempotency_key = str(
            payload.get("idempotency_key")
            or f"{run_id}:{'terminal' if is_terminal else 'sample'}:{event_type}"
        ).strip()
        actor_id = str(
            payload.get("actor_id")
            or ("sim2claw.control.servo.sim" if sim_flag else "sim2claw.control.servo.live")
        ).strip()
        interface = str(payload.get("interface") or "sim2claw_control_servo").strip()
        authority_tier = str(
            payload.get("authority_tier")
            or ("simulation" if sim_flag else ("supervised_live" if supervised_flag else "live_passive"))
        ).strip()

        for attempt in range(max_retries + 1):
            expected_rev = int(cur_rev)
            wire_payload = dict(payload)
            wire_payload["idempotency_key"] = idempotency_key
            wire_payload["expected_revision"] = expected_rev
            wire_payload["actor_id"] = actor_id
            wire_payload["interface"] = interface
            wire_payload["authority_tier"] = authority_tier
            body = json.dumps(wire_payload).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "X-Gyroid-Idempotency-Key": idempotency_key,
                "X-Gyroid-Expected-Revision": str(expected_rev),
                "X-Gyroid-Actor-Id": actor_id,
                "X-Gyroid-Interface": interface,
                "X-Gyroid-Authority-Tier": authority_tier,
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(target_url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw_resp = resp.read()
                if isinstance(raw_resp, (bytes, bytearray)) and raw_resp:
                    try:
                        doc = json.loads(raw_resp.decode("utf-8"))
                        if (
                            isinstance(doc, Mapping)
                            and isinstance(doc.get("result"), Mapping)
                            and type(doc["result"].get("revision")) is int
                            and doc["result"]["revision"] >= 0
                        ):
                            self._current_revision = doc["result"]["revision"]
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                        pass
                _AsyncGyroiddEmitter._record_success(self, is_terminal=is_terminal)
                return
            except urllib.error.HTTPError as exc:
                err_code, err_details = _parse_http_error_json(exc)
                if exc.code == 409 and err_code == "revision_conflict" and attempt < max_retries:
                    next_rev = err_details.get("current_revision")
                    if type(next_rev) is not int or next_rev < 0:
                        next_rev = None
                        if workcell_url is not None and not get_unsupported:
                            synced, sync_st = _AsyncGyroiddEmitter._sync_revision(self)
                            if sync_st == "ok" and synced is not None:
                                next_rev = synced
                    if next_rev is not None:
                        cur_rev = next_rev
                        self._current_revision = next_rev
                        with self._stats_lock:
                            if hasattr(self, "revision_conflicts_retried"):
                                self.revision_conflicts_retried += 1
                        continue
                reason = f"http_{exc.code}:{err_code}" if err_code else f"http_{exc.code}"
                _AsyncGyroiddEmitter._record_error(self, is_terminal=is_terminal, reason=reason)
                return
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
                _AsyncGyroiddEmitter._record_error(
                    self, is_terminal=is_terminal, reason=type(exc).__name__
                )
                return


class SO101ContinuousServo:
    """Bounded 20-50 Hz continuous teleoperation servo controller for ``SO101Arm``."""

    def __init__(
        self,
        arm: SO101Arm,
        *,
        config: ServoConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        receipt_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.arm = arm
        self.config = config or ServoConfig()
        self._clock = clock
        self._wall_clock = wall_clock
        self._receipt_hook = receipt_hook

        self._lock = threading.RLock()
        self._step_lock = threading.Lock()
        self._tick_cv = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._loop_thread: threading.Thread | None = None
        self._on_stop_callback: Callable[[], None] | None = None
        self._emitter: _AsyncGyroiddEmitter | None = None
        self._run_id: str | None = None
        self._last_emit_mono: float = -1e9
        self._last_emitted_state: str | None = None

        # Precompute calibrated physical limits and default workcell geometry
        self._lower_phys = np.array([float(self.arm.limits[j]["min"]) for j in JOINTS], dtype=np.float64)
        self._upper_phys = np.array([float(self.arm.limits[j]["max"]) for j in JOINTS], dtype=np.float64)
        with _KINEMATICS_LOCK:
            probe = _shared_collision_probe()
            self._jnt_ranges = probe.model.jnt_range[probe.joint_ids].copy()
            self._base_xyz_m = probe.data.xpos[probe.base_body_id].copy()
            self._table_top_z_m = float(probe.table_top_z_m)

        # Runtime state — strictly DISARMED on startup/restore!
        self._state: str = "disarmed"
        self._reason_code: str = "disarmed"
        self._running: bool = False
        self._armed: bool = False
        self._supervised_enable: bool = False
        self._tick_index: int = 0
        self._active_source_id: str | None = None
        self._active_modality: str | None = None
        self._active_hand_id: str | None = None

        # Depth-1 overwrite buffer & monotonic seq tracking per source
        self._latest_intent: TeleopIntentPacket | None = None
        self._last_seq_by_source: dict[str, int] = {}
        self._overwritten_count: int = 0
        self._rejected_out_of_order_count: int = 0
        self._source_switches: int = 0
        self._closed_receipts_emitted: int = 0
        self._closed_receipt_errors: int = 0
        self._closed_samples_emitted: int = 0
        self._closed_sample_errors: int = 0
        self._closed_samples_dropped: int = 0
        self._closed_terminal_receipts_emitted: int = 0
        self._closed_terminal_receipt_errors: int = 0
        self._closed_revision_conflicts_retried: int = 0
        self._emit_seq: int = 0
        self._run_started_mono_s: float | None = None
        self._run_sample_count: int = 0
        self._run_states_observed: list[str] = []
        self._run_modalities_observed: list[str] = []
        self._run_sources_observed: list[str] = []
        self._run_following_ticks: int = 0
        self._run_clamped_ticks: int = 0
        self._run_hold_ticks: int = 0

        # Clutch anchor + anti-windup state
        self._anchor_tcp_m: list[float] | None = None
        self._anchor_intent_rel_m: list[float] | None = None
        self._clamped_excess_m: list[float] = [0.0, 0.0, 0.0]
        self._prev_degraded_to_2d: bool = False
        self._prev_eff_mask: tuple[bool, bool, bool] = (False, False, False)

        # Initialize read-only snapshot without opening or writing hardware
        init_pose = self._initial_cached_pose()
        init_tcp = self._fk_pose_user(init_pose)
        init_grip = self._gripper_pct_to_norm(init_pose["gripper"])
        self._last_snapshot = self._make_snapshot(
            state="disarmed",
            reason_code="disarmed",
            now_mono=self._clock(),
            intent_seq=None,
            intent_age_ms=None,
            clutch_engaged=False,
            eff_mask=(False, False, False),
            degraded=False,
            reanchored=False,
            intended_tcp=init_tcp,
            feasible_tcp=init_tcp,
            measured_tcp=init_tcp,
            intended_grip=init_grip,
            feasible_grip=init_grip,
            measured_grip=init_grip,
            grip_latched=True,
            step_disp_m=0.0,
            velocity_m_s=(0.0, 0.0, 0.0),
            clamped=False,
            clamped_reason=None,
            measured_joints=init_pose,
        )

    @property
    def is_sim(self) -> bool:
        return is_sim_arm(self.arm)

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed

    @property
    def buffer_depth(self) -> int:
        with self._lock:
            return 0 if self._latest_intent is None else 1

    def _resolved_workspace_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        lo = self.config.workspace_min_m or (-0.42, 0.40, self._table_top_z_m + 0.015)
        hi = self.config.workspace_max_m or (0.42, 1.05, 1.25)
        return lo, hi

    def _gripper_pct_to_norm(self, gripper_pct: float) -> float:
        span = self.config.gripper_open_pct - self.config.gripper_closed_pct
        norm = (self.config.gripper_open_pct - float(gripper_pct)) / span
        return max(0.0, min(1.0, norm))

    def _grip_norm_to_pct(self, grip_norm: float) -> float:
        clamped = max(0.0, min(1.0, float(grip_norm)))
        span = self.config.gripper_open_pct - self.config.gripper_closed_pct
        return self.config.gripper_open_pct - clamped * span

    def _initial_cached_pose(self) -> dict[str, float]:
        """Read current cached pose without triggering live bus I/O when disarmed."""
        with self.arm._state_lock:
            cached_raw = dict(self.arm._cached_raw) if self.arm._cached_raw is not None else None
            last_state = self.arm._last_state
        if cached_raw is not None:
            return pose_raw_to_user(cached_raw, self.arm.calibration)
        if last_state is not None:
            return dict(last_state.positions)
        if self.is_sim and self.arm.bus.is_connected():
            return pose_raw_to_user(self.arm.read_encoders(), self.arm.calibration)
        from .poses import REST_RAW

        return pose_raw_to_user(REST_RAW, self.arm.calibration)

    def _fk_pose_user(self, pose_user: Mapping[str, float]) -> tuple[float, float, float]:
        phys = np.array([float(pose_user[j]) for j in JOINTS], dtype=np.float64)
        q_rad = physical_values_to_sim(phys, self._jnt_ranges[-1])
        with _KINEMATICS_LOCK:
            probe = _shared_collision_probe()
            pos, _, _, _ = probe.forward(q_rad)
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    def _current_stats_locked(self) -> dict[str, int]:
        em = self._emitter
        snap = em.stats_snapshot() if em is not None else None
        emitted = self._closed_receipts_emitted + (snap["emitted_count"] if snap else 0)
        errors = self._closed_receipt_errors + (snap["error_count"] if snap else 0)
        samples_emitted = self._closed_samples_emitted + (snap["samples_emitted"] if snap else 0)
        sample_errors = self._closed_sample_errors + (snap["sample_errors"] if snap else 0)
        samples_dropped = self._closed_samples_dropped + (snap["samples_dropped"] if snap else 0)
        terminal_emitted = self._closed_terminal_receipts_emitted + (
            snap["terminal_receipts_emitted"] if snap else 0
        )
        terminal_errors = self._closed_terminal_receipt_errors + (
            snap["terminal_receipt_errors"] if snap else 0
        )
        rev_retries = self._closed_revision_conflicts_retried + (
            snap["revision_conflicts_retried"] if snap else 0
        )
        return {
            "ticks": self._tick_index,
            "overwritten_intents": self._overwritten_count,
            "rejected_out_of_order_seq": self._rejected_out_of_order_count,
            "source_switches": self._source_switches,
            "receipts_emitted": emitted,
            "receipt_errors": errors,
            "samples_emitted": samples_emitted,
            "sample_errors": sample_errors,
            "samples_dropped": samples_dropped,
            "terminal_receipts_emitted": terminal_emitted,
            "terminal_receipt_errors": terminal_errors,
            "revision_conflicts_retried": rev_retries,
        }

    def _record_run_snapshot_locked(self, snap: ServoSnapshot) -> None:
        if snap.state not in self._run_states_observed:
            self._run_states_observed.append(snap.state)
        if snap.modality and snap.modality not in self._run_modalities_observed:
            self._run_modalities_observed.append(snap.modality)
        if snap.active_source_id and snap.active_source_id not in self._run_sources_observed:
            self._run_sources_observed.append(snap.active_source_id)
        if snap.state in {"following", "clamped"}:
            self._run_following_ticks += 1
        if snap.clamped or snap.state == "clamped":
            self._run_clamped_ticks += 1
        if snap.state in {"holding_loss", "holding_stale"}:
            self._run_hold_ticks += 1

    def _make_snapshot(
        self,
        *,
        state: str,
        reason_code: str,
        now_mono: float,
        intent_seq: int | None,
        intent_age_ms: float | None,
        clutch_engaged: bool,
        eff_mask: tuple[bool, bool, bool],
        degraded: bool,
        reanchored: bool,
        intended_tcp: tuple[float, float, float],
        feasible_tcp: tuple[float, float, float],
        measured_tcp: tuple[float, float, float],
        intended_grip: float,
        feasible_grip: float,
        measured_grip: float,
        grip_latched: bool,
        step_disp_m: float,
        velocity_m_s: tuple[float, float, float],
        clamped: bool,
        clamped_reason: str | None,
        measured_joints: Mapping[str, float],
    ) -> ServoSnapshot:
        assert state in VALID_SERVO_STATES
        return ServoSnapshot(
            schema_version=SERVO_STATUS_SCHEMA,
            state=state,
            reason_code=reason_code,
            running=self._running,
            armed=self._armed,
            sim=self.is_sim,
            supervised_enable=self._supervised_enable,
            control_hz=self.config.control_hz,
            ttl_ms=self.config.ttl_ms,
            tick_index=self._tick_index,
            timestamp_monotonic_s=now_mono,
            timestamp_wall_s=self._wall_clock(),
            active_source_id=self._active_source_id,
            modality=self._active_modality,
            active_hand_id=self._active_hand_id,
            intent_seq=intent_seq,
            intent_age_ms=intent_age_ms,
            clutch_engaged=clutch_engaged,
            effective_axis_mask=eff_mask,
            degraded_to_2d=degraded,
            reanchored_this_tick=reanchored,
            intended_tcp_m=intended_tcp,
            feasible_tcp_m=feasible_tcp,
            measured_tcp_m=measured_tcp,
            intended_grip=intended_grip,
            feasible_grip=feasible_grip,
            measured_grip=measured_grip,
            grip_latched=grip_latched,
            step_displacement_m=step_disp_m,
            velocity_m_s=velocity_m_s,
            clamped=clamped,
            clamped_reason=clamped_reason,
            collision_bounds_enabled=self.config.use_collision_bounds,
            measured_joints={j: float(measured_joints[j]) for j in JOINTS},
            buffer_depth=0 if self._latest_intent is None else 1,
            stats=self._current_stats_locked(),
        )

    def _emit_receipt(
        self,
        event_type: str,
        snap: ServoSnapshot,
        *,
        force: bool = False,
        emitter_override: _AsyncGyroiddEmitter | None = None,
        supervised_enable_override: bool | None = None,
    ) -> None:
        emitter = emitter_override if emitter_override is not None else getattr(self, "_emitter", None)
        hook = getattr(self, "_receipt_hook", None)
        if emitter is None and hook is None:
            return
        now = float(snap.timestamp_monotonic_s)
        is_terminal = event_type in SERVO_TERMINAL_EVENT_TYPES
        if not force and not is_terminal:
            last_state = getattr(self, "_last_emitted_state", None)
            last_mono = float(getattr(self, "_last_emit_mono", -1e9))
            emit_interval = float(getattr(self.config, "gyroidd_emit_interval_s", 0.20))
            state_changed = snap.state != last_state
            interval_due = (now - last_mono) >= emit_interval
            if not (state_changed or interval_due):
                return
        self._last_emit_mono = now
        self._last_emitted_state = snap.state
        snap_dict = snap.to_dict()

        is_sim = bool(self.is_sim)
        supervised = (
            bool(self._supervised_enable)
            if supervised_enable_override is None
            else bool(supervised_enable_override)
        )
        run_id = str(getattr(self, "_run_id", None) or "servo-unstarted")
        workcell_id = str(getattr(self.config, "gyroidd_workcell_id", "chess_bench"))
        actor_cfg = getattr(self.config, "gyroidd_actor_id", None)
        actor_id = (
            str(actor_cfg).strip()
            if isinstance(actor_cfg, str) and actor_cfg.strip()
            else ("sim2claw.control.servo.sim" if is_sim else "sim2claw.control.servo.live")
        )
        interface = str(getattr(self.config, "gyroidd_interface", "sim2claw_control_servo") or "sim2claw_control_servo").strip()
        authority_tier = (
            "simulation" if is_sim else ("supervised_live" if supervised else "live_passive")
        )
        execution_domain = "simulation" if is_sim else "physical"
        receipt_kind = "terminal" if is_terminal else "sample"

        if is_terminal:
            idempotency_key = f"{run_id}:terminal:{event_type}"
        else:
            emit_seq = int(getattr(self, "_emit_seq", 0)) + 1
            self._emit_seq = emit_seq
            self._run_sample_count = int(getattr(self, "_run_sample_count", 0)) + 1
            idempotency_key = f"{run_id}:sample:{emit_seq}:{event_type}"

        run_started_mono = getattr(self, "_run_started_mono_s", None)
        duration_s = (
            round(max(0.0, now - float(run_started_mono)), 6)
            if isinstance(run_started_mono, (int, float)) and math.isfinite(float(run_started_mono))
            else 0.0
        )
        raw_tick = snap_dict.get("tick_index")
        tick_count = int(raw_tick) if isinstance(raw_tick, int) and not isinstance(raw_tick, bool) and raw_tick >= 0 else 0
        controller_mode = (
            "sim_continuous_servo"
            if is_sim
            else ("live_supervised_continuous_servo" if supervised else "live_continuous_servo")
        )

        payload: dict[str, Any] = {
            "schema_version": SERVO_RECEIPT_SCHEMA,
            "receipt_kind": receipt_kind,
            "event_type": event_type,
            "run_id": run_id,
            "workcell_id": workcell_id,
            "controller_id": "sim2claw.control.servo",
            "controller_mode": controller_mode,
            "execution_domain": execution_domain,
            "sim": is_sim,
            "supervised_enable": supervised,
            "idempotency_key": idempotency_key,
            "actor_id": actor_id,
            "interface": interface,
            "authority_tier": authority_tier,
            "independent_observation_present": False,
            "pickup_inferred": False,
            "score_inferred": False,
            "timestamp_wall_s": snap_dict["timestamp_wall_s"],
            "timestamp_monotonic_s": snap_dict["timestamp_monotonic_s"],
            "snapshot": snap_dict,
            "telemetry_summary": {
                "state": snap_dict["state"],
                "reason_code": snap_dict["reason_code"],
                "ticks": tick_count,
                "row_count": int(getattr(self, "_run_sample_count", 0)),
                "duration_s": duration_s,
                "active_source_id": snap_dict["active_source_id"],
                "modality": snap_dict["modality"],
                "intended_tcp_m": snap_dict["intended_tcp_m"],
                "feasible_tcp_m": snap_dict["feasible_tcp_m"],
                "measured_tcp_m": snap_dict["measured_tcp_m"],
                "intended_grip": snap_dict["intended_grip"],
                "feasible_grip": snap_dict["feasible_grip"],
                "measured_grip": snap_dict["measured_grip"],
                "clamped_reason": snap_dict["clamped_reason"],
            },
        }
        if is_terminal:
            stop_reason = str(
                snap_dict.get("reason_code")
                or ("estop" if event_type == "servo_estop" else "stopped")
            )
            payload["stop_reason"] = stop_reason
            payload["outcome_status"] = "unobserved"
            payload["run_summary"] = {
                "duration_s": duration_s,
                "tick_count": tick_count,
                "sample_count": int(getattr(self, "_run_sample_count", 0)),
                "states_observed": list(getattr(self, "_run_states_observed", [])),
                "modalities_observed": list(getattr(self, "_run_modalities_observed", [])),
                "active_sources": list(getattr(self, "_run_sources_observed", [])),
                "following_ticks": int(getattr(self, "_run_following_ticks", 0)),
                "clamped_ticks": int(getattr(self, "_run_clamped_ticks", 0)),
                "hold_ticks": int(getattr(self, "_run_hold_ticks", 0)),
                "stop_reason": stop_reason,
                "estop": event_type == "servo_estop",
            }
        if emitter is not None:
            if is_terminal and hasattr(emitter, "enqueue_terminal"):
                emitter.enqueue_terminal(payload)
            elif not is_terminal and hasattr(emitter, "enqueue_sample"):
                emitter.enqueue_sample(payload)
            else:
                emitter.enqueue(payload)
        if hook is not None:
            try:
                hook(payload)
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        """Return latest status snapshot without performing hardware bus reads."""
        with self._lock:
            snap = self._last_snapshot
            # Refresh live stats counters (e.g. async emitter counts) without mutating kinematics
            d = snap.to_dict()
            d["stats"] = self._current_stats_locked()
            d["buffer_depth"] = 0 if self._latest_intent is None else 1
            return d

    def start(
        self,
        *,
        supervised_enable: bool = True,
        config: ServoConfig | None = None,
        run_loop: bool = True,
        on_stop: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Arm and start the bounded 20-50 Hz continuous servo loop."""
        with self._lock:
            if self._running:
                raise RuntimeError("Continuous servo is already running")
            if config is not None:
                self.config = config
            self._supervised_enable = bool(supervised_enable)

        # Connect & wake arm cleanly (zero-tick jump seeding)
        if not self.arm.bus.is_connected():
            self.arm.bus.connect()
        self.arm.clear_abort()
        tel = self.arm.bus.read_telemetry()
        if any(int(tel[j]["torque_enabled"]) != 1 for j in JOINTS):
            self.arm.wake(torque_ramp_s=0.0 if self.is_sim else 0.4, reset_estop=False)
        if self.arm._abort_event.is_set():
            raise RuntimeError("Cannot start servo while E-STOP is active")
        self.arm.bus.write_motion_profile(
            acceleration={j: DEFAULT_MOTION_ACCELERATION for j in JOINTS},
            velocity={j: DEFAULT_MOTION_VELOCITY for j in JOINTS},
        )
        raw = self.arm.read_encoders()
        self.arm.record_pose_sample(raw=raw)
        pose_user = pose_raw_to_user(raw, self.arm.calibration)
        tcp = self._fk_pose_user(pose_user)
        grip = self._gripper_pct_to_norm(pose_user["gripper"])

        # Cache latest arm state and mark arm busy for status polling (zero bus contention)
        tel_after = self.arm.bus.read_telemetry()
        self.arm._cache_state(self.arm._build_state(connected=True, raw=raw, tel=tel_after))
        with self.arm._state_lock:
            self.arm._busy = True
            self.arm._active_action = "servo"

        with self._lock:
            self._stop_event.clear()
            self._wake_event.clear()
            self._on_stop_callback = on_stop
            self._latest_intent = None
            self._last_seq_by_source.clear()
            self._anchor_tcp_m = None
            self._anchor_intent_rel_m = None
            self._clamped_excess_m = [0.0, 0.0, 0.0]
            self._prev_degraded_to_2d = False
            self._prev_eff_mask = (False, False, False)
            self._active_source_id = None
            self._active_modality = None
            self._active_hand_id = None
            self._overwritten_count = 0
            self._rejected_out_of_order_count = 0
            self._source_switches = 0
            self._closed_receipts_emitted = 0
            self._closed_receipt_errors = 0
            self._closed_samples_emitted = 0
            self._closed_sample_errors = 0
            self._closed_samples_dropped = 0
            self._closed_terminal_receipts_emitted = 0
            self._closed_terminal_receipt_errors = 0
            self._closed_revision_conflicts_retried = 0
            self._emit_seq = 0
            self._run_started_mono_s = self._clock()
            self._run_sample_count = 0
            self._run_states_observed = ["armed_idle"]
            self._run_modalities_observed = []
            self._run_sources_observed = []
            self._run_following_ticks = 0
            self._run_clamped_ticks = 0
            self._run_hold_ticks = 0
            self._tick_index = 0
            self._state = "armed_idle"
            self._reason_code = "awaiting_intent"
            self._running = True
            self._armed = True
            self._run_id = f"servo-{int(self._wall_clock() * 1000)}-{uuid.uuid4().hex[:8]}"
            self._last_emit_mono = -1e9
            self._last_emitted_state = None

            if self.config.gyroidd_url:
                self._emitter = _AsyncGyroiddEmitter(
                    self.config.gyroidd_url,
                    workcell_id=self.config.gyroidd_workcell_id,
                    token=self.config.gyroidd_token,
                    timeout_s=self.config.gyroidd_timeout_s,
                )
            else:
                self._emitter = None

            snap = self._make_snapshot(
                state="armed_idle",
                reason_code="awaiting_intent",
                now_mono=self._run_started_mono_s,
                intent_seq=None,
                intent_age_ms=None,
                clutch_engaged=False,
                eff_mask=(False, False, False),
                degraded=False,
                reanchored=False,
                intended_tcp=tcp,
                feasible_tcp=tcp,
                measured_tcp=tcp,
                intended_grip=grip,
                feasible_grip=grip,
                measured_grip=grip,
                grip_latched=True,
                step_disp_m=0.0,
                velocity_m_s=(0.0, 0.0, 0.0),
                clamped=False,
                clamped_reason=None,
                measured_joints=pose_user,
            )
            self._last_snapshot = snap
            if run_loop:
                self._loop_thread = threading.Thread(
                    target=self._loop_worker,
                    name="so101-continuous-servo",
                    daemon=True,
                )
                self._loop_thread.start()

        self._emit_receipt("servo_started", snap, force=True)
        return snap.to_dict()

    def submit_intent(
        self,
        intent_payload: TeleopIntentPacket | Mapping[str, Any] | Any,
    ) -> ServoPushReceipt:
        """Validate and overwrite the depth-1 latest-setpoint buffer (zero queueing)."""
        packet = TeleopIntentPacket.from_any(intent_payload)
        with self._lock:
            if not self._running or not self._armed:
                raise RuntimeError(f"Servo is not active (state={self._state!r})")
            if self.config.allowed_source_id is not None and packet.source_id != self.config.allowed_source_id:
                return ServoPushReceipt(
                    accepted=False,
                    reason="source_id_mismatch",
                    seq=packet.seq,
                    source_id=packet.source_id,
                    modality=packet.modality,
                    overwrote_pending=False,
                )
            prev_seq = self._last_seq_by_source.get(packet.source_id, -1)
            if packet.seq <= prev_seq:
                self._rejected_out_of_order_count += 1
                return ServoPushReceipt(
                    accepted=False,
                    reason="out_of_order_seq",
                    seq=packet.seq,
                    source_id=packet.source_id,
                    modality=packet.modality,
                    overwrote_pending=False,
                )
            overwrote = self._latest_intent is not None
            if overwrote:
                self._overwritten_count += 1
            self._latest_intent = packet
            self._last_seq_by_source[packet.source_id] = packet.seq
            self._wake_event.set()
            return ServoPushReceipt(
                accepted=True,
                reason="buffered_latest",
                seq=packet.seq,
                source_id=packet.source_id,
                modality=packet.modality,
                overwrote_pending=overwrote,
            )

    def wait_for_next_tick(self, after_tick: int, *, timeout_s: float = 0.1) -> dict[str, Any]:
        """Wait until ``tick_index > after_tick`` or servo stops, then return latest snapshot."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._tick_cv:
            while self._running and self._tick_index <= after_tick:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._tick_cv.wait(timeout=remaining)
            return self._last_snapshot.to_dict()

    def flush_receipts(self, timeout_s: float = 2.0) -> bool:
        """Wait until all queued non-blocking ``gyroidd`` receipts have been sent."""
        emitter = self._emitter
        if emitter is None:
            return True
        return emitter.flush(timeout_s=timeout_s)

    def _clear_anchor_locked(self) -> None:
        self._anchor_tcp_m = None
        self._anchor_intent_rel_m = None
        self._clamped_excess_m = [0.0, 0.0, 0.0]
        self._active_hand_id = None
        self._prev_degraded_to_2d = False

    def _clamp_workspace_and_reach(
        self,
        target: tuple[float, float, float],
        eff_mask: tuple[bool, bool, bool] = (True, True, True),
    ) -> tuple[tuple[float, float, float], str | None]:
        lo, hi = self._resolved_workspace_bounds()
        out = [target[0], target[1], target[2]]
        clamped_reason: str | None = None
        for idx in range(3):
            if not eff_mask[idx]:
                continue
            if out[idx] < lo[idx]:
                out[idx] = lo[idx]
                clamped_reason = "workspace_limit"
            elif out[idx] > hi[idx]:
                out[idx] = hi[idx]
                clamped_reason = "workspace_limit"

        bx, by, bz = (float(self._base_xyz_m[0]), float(self._base_xyz_m[1]), float(self._base_xyz_m[2]))
        base = (bx, by, bz)
        diffs = [out[i] - base[i] for i in range(3)]
        dist = math.sqrt(sum(v * v for v in diffs))
        if dist > self.config.max_reach_m and dist > 1e-12:
            fixed_sq = sum(diffs[i] * diffs[i] for i in range(3) if not eff_mask[i])
            active_sq = sum(diffs[i] * diffs[i] for i in range(3) if eff_mask[i])
            avail_sq = self.config.max_reach_m * self.config.max_reach_m - fixed_sq
            if avail_sq > 1e-12 and active_sq > 1e-12:
                # Project strictly inside the active subspace so locked planar axes never drift
                scale = math.sqrt(avail_sq / active_sq)
                for i in range(3):
                    if eff_mask[i]:
                        out[i] = base[i] + diffs[i] * scale
            else:
                scale = self.config.max_reach_m / dist
                out = [base[i] + diffs[i] * scale for i in range(3)]
            clamped_reason = "reach_limit"
        return (out[0], out[1], out[2]), clamped_reason

    def _solve_bounded_ik_step(
        self,
        pose_user: Mapping[str, float],
        d_step: np.ndarray,
        eff_mask: tuple[bool, bool, bool],
    ) -> tuple[dict[str, float], tuple[float, float, float], str | None]:
        """Compute bounded joint targets using MuJoCo FK + collision-aware trust-region QP."""
        phys = np.array([float(pose_user[j]) for j in JOINTS], dtype=np.float64)
        q = physical_values_to_sim(phys, self._jnt_ranges[-1])
        d_norm = float(np.linalg.norm(d_step))

        with _KINEMATICS_LOCK:
            probe = _shared_collision_probe()
            start_pos, _rot, jp0, _jr0 = probe.forward(q)
            if d_norm < 5e-5:
                return (
                    {j: float(pose_user[j]) for j in JOINTS[:5]},
                    (float(start_pos[0]), float(start_pos[1]), float(start_pos[2])),
                    None,
                )

            _lo_abs, _hi_abs, lo_dq, hi_dq = _effective_trust_bounds(
                q, self._jnt_ranges, self._lower_phys, self._upper_phys
            )
            step_rad = math.radians(self.config.max_joint_step_deg)
            lo_dq = np.maximum(lo_dq, -step_rad)
            hi_dq = np.minimum(hi_dq, step_rad)

            sigma = float(np.linalg.svd(jp0, compute_uv=False)[-1])
            damping = 0.004 + 0.35 * max(0.0, 0.035 - sigma)

            axis_scale = np.array(
                [1.0 if eff_mask[i] else 4.0 for i in range(3)],
                dtype=np.float64,
            )

            if self.config.use_collision_bounds:
                start_gap_m = 1.0
                if probe.measured_workspace and float(q[2]) > 0.7:
                    start_gap_m, _ = probe.housing_gap_and_grad(q)
                in_folded = bool(probe.measured_workspace and start_gap_m <= probe.housing_floor_m + 1e-6)
                cand, pos_final, lc, obs_binding, bind_reason = _solve_collision_qp_step(
                    probe,
                    q,
                    start_pos,
                    d_step,
                    lo_dq=lo_dq,
                    hi_dq=hi_dq,
                    axis_des=None,
                    align_weight=0.0,
                    damping=damping,
                    start_gap_m=start_gap_m,
                    in_folded_departure=in_folded,
                    n_iters=3,
                )
                if bind_reason is None and obs_binding:
                    bind_reason = lc.primary_reason or "collision_bound"
            else:
                cand, pos_final, bind_reason = _solve_joint_box_only_step(
                    probe,
                    q,
                    start_pos,
                    d_step,
                    lo_dq=lo_dq,
                    hi_dq=hi_dq,
                    damping=damping,
                    axis_scale=axis_scale,
                    n_iters=3,
                )

            # Progress & hard-limit guard: never move backward away from the target
            target_pos = start_pos + d_step
            new_dist = float(np.linalg.norm(pos_final - target_pos))
            start_dist = float(np.linalg.norm(start_pos - target_pos))
            cand_phys = sim_rad_to_physical_units(cand, self._jnt_ranges[-1])
            cand_phys[:5] = np.clip(cand_phys[:5], self._lower_phys[:5], self._upper_phys[:5])

            # Enforce hard reach guard on candidate if moving further past max_reach_m
            cand_reach = float(np.linalg.norm(pos_final - self._base_xyz_m))
            start_reach = float(np.linalg.norm(start_pos - self._base_xyz_m))
            reach_exceeded = cand_reach > max(self.config.max_reach_m + 1e-4, start_reach + 1e-4)

            if reach_exceeded or new_dist >= start_dist - 1e-6 or float(np.dot(pos_final - start_pos, d_step)) <= 0.0:
                reason = "reach_limit" if reach_exceeded else (bind_reason or "collision_bound")
                return (
                    {j: float(pose_user[j]) for j in JOINTS[:5]},
                    (float(start_pos[0]), float(start_pos[1]), float(start_pos[2])),
                    reason,
                )

            # Recompute exact FK after hard physical clamping
            q_clamped = physical_values_to_sim(cand_phys, self._jnt_ranges[-1])
            pos_clamped, _, _, _ = probe.forward(q_clamped)
            residual_m = float(np.linalg.norm(pos_clamped - target_pos))
            ik_reason: str | None = None
            if residual_m > 0.0005 and bind_reason:
                ik_reason = bind_reason
            elif residual_m > 0.0015:
                ik_reason = bind_reason or "kinematic_limit"

            return (
                {j: float(cand_phys[i]) for i, j in enumerate(JOINTS[:5])},
                (float(pos_clamped[0]), float(pos_clamped[1]), float(pos_clamped[2])),
                ik_reason,
            )

    def _enter_hold_locked(
        self,
        *,
        hold_state: str,
        reason_code: str,
        now_mono: float,
        intent_seq: int | None,
        intent_age_ms: float | None,
        measured_tcp: tuple[float, float, float],
        measured_grip: float,
        measured_joints: Mapping[str, float],
        clear_buffer: bool,
    ) -> ServoSnapshot:
        self._state = hold_state
        self._reason_code = reason_code
        self._clear_anchor_locked()
        if clear_buffer:
            self._latest_intent = None
        snap = self._make_snapshot(
            state=hold_state,
            reason_code=reason_code,
            now_mono=now_mono,
            intent_seq=intent_seq,
            intent_age_ms=intent_age_ms,
            clutch_engaged=False,
            eff_mask=(False, False, False),
            degraded=False,
            reanchored=False,
            intended_tcp=measured_tcp,
            feasible_tcp=measured_tcp,
            measured_tcp=measured_tcp,
            intended_grip=measured_grip,
            feasible_grip=measured_grip,
            measured_grip=measured_grip,
            grip_latched=True,
            step_disp_m=0.0,
            velocity_m_s=(0.0, 0.0, 0.0),
            clamped=False,
            clamped_reason=None,
            measured_joints=measured_joints,
        )
        self._last_snapshot = snap
        self._tick_cv.notify_all()
        return snap

    def step(self, now_monotonic_s: float | None = None) -> dict[str, Any]:
        """Execute one deterministic bounded servo control tick."""
        with self._step_lock:
            now = float(self._clock() if now_monotonic_s is None else now_monotonic_s)
            with self._lock:
                if not self._running or not self._armed:
                    return self._last_snapshot.to_dict()

            # Immediate E-STOP preemption check
            if self.arm._abort_event.is_set():
                return self.stop(reason="estop")

            raw = self.arm.read_encoders()
            self.arm.record_pose_sample(raw=raw, t_mono=now)
            with self.arm._state_lock:
                self.arm._cached_raw = dict(raw)
            pose_user = pose_raw_to_user(raw, self.arm.calibration)
            measured_tcp = self._fk_pose_user(pose_user)
            measured_grip = self._gripper_pct_to_norm(pose_user["gripper"])

            with self._lock:
                if not self._running or not self._armed:
                    return self._last_snapshot.to_dict()
                self._tick_index += 1
                intent = self._latest_intent

                if intent is None:
                    # Preserve sticky loss/stale hold state until recovery or clutch event
                    sticky_state = (
                        self._state if self._state in {"holding_loss", "holding_stale"} else "armed_idle"
                    )
                    sticky_reason = (
                        self._reason_code
                        if sticky_state in {"holding_loss", "holding_stale"}
                        else (self._reason_code if self._reason_code == "clutch_released" else "awaiting_intent")
                    )
                    snap = self._enter_hold_locked(
                        hold_state=sticky_state,
                        reason_code=sticky_reason,
                        now_mono=now,
                        intent_seq=None,
                        intent_age_ms=None,
                        measured_tcp=measured_tcp,
                        measured_grip=measured_grip,
                        measured_joints=pose_user,
                        clear_buffer=False,
                    )
                else:
                    age_ms = (now - intent.capture_monotonic_s) * 1000.0
                    if age_ms < -1e-6:
                        snap = self._enter_hold_locked(
                            hold_state="holding_stale",
                            reason_code="future_timestamp_rejected",
                            now_mono=now,
                            intent_seq=intent.seq,
                            intent_age_ms=age_ms,
                            measured_tcp=measured_tcp,
                            measured_grip=measured_grip,
                            measured_joints=pose_user,
                            clear_buffer=True,
                        )
                    elif age_ms > self.config.ttl_ms:
                        snap = self._enter_hold_locked(
                            hold_state="holding_stale",
                            reason_code="ttl_expired",
                            now_mono=now,
                            intent_seq=intent.seq,
                            intent_age_ms=age_ms,
                            measured_tcp=measured_tcp,
                            measured_grip=measured_grip,
                            measured_joints=pose_user,
                            clear_buffer=True,
                        )
                    elif not intent.valid:
                        self._active_source_id = intent.source_id
                        self._active_modality = intent.modality
                        snap = self._enter_hold_locked(
                            hold_state="holding_loss",
                            reason_code="tracking_lost",
                            now_mono=now,
                            intent_seq=intent.seq,
                            intent_age_ms=age_ms,
                            measured_tcp=measured_tcp,
                            measured_grip=measured_grip,
                            measured_joints=pose_user,
                            clear_buffer=True,
                        )
                    elif intent.confidence < self.config.min_confidence:
                        self._active_source_id = intent.source_id
                        self._active_modality = intent.modality
                        snap = self._enter_hold_locked(
                            hold_state="holding_loss",
                            reason_code="low_confidence",
                            now_mono=now,
                            intent_seq=intent.seq,
                            intent_age_ms=age_ms,
                            measured_tcp=measured_tcp,
                            measured_grip=measured_grip,
                            measured_joints=pose_user,
                            clear_buffer=True,
                        )
                    elif not intent.clutch_engaged:
                        self._active_source_id = intent.source_id
                        self._active_modality = intent.modality
                        snap = self._enter_hold_locked(
                            hold_state="armed_idle",
                            reason_code="clutch_released",
                            now_mono=now,
                            intent_seq=intent.seq,
                            intent_age_ms=age_ms,
                            measured_tcp=measured_tcp,
                            measured_grip=measured_grip,
                            measured_joints=pose_user,
                            clear_buffer=True,
                        )
                    else:
                        # Handle clean hot-swap across input modalities/sources (e.g. hand -> gamepad)
                        source_swapped = (
                            self._active_source_id is not None and intent.source_id != self._active_source_id
                        )
                        if source_swapped:
                            self._source_switches += 1
                            self._clear_anchor_locked()
                        self._active_source_id = intent.source_id
                        self._active_modality = intent.modality

                        if (
                            not source_swapped
                            and self._active_hand_id is not None
                            and intent.hand_id != self._active_hand_id
                        ):
                            snap = self._enter_hold_locked(
                                hold_state="holding_loss",
                                reason_code="hand_id_swap",
                                now_mono=now,
                                intent_seq=intent.seq,
                                intent_age_ms=age_ms,
                                measured_tcp=measured_tcp,
                                measured_grip=measured_grip,
                                measured_joints=pose_user,
                                clear_buffer=True,
                            )
                        else:
                            snap = self._execute_following_tick_locked(
                                intent=intent,
                                now_mono=now,
                                age_ms=age_ms,
                                pose_user=pose_user,
                                measured_tcp=measured_tcp,
                                measured_grip=measured_grip,
                            )
                self._record_run_snapshot_locked(snap)

            self._emit_receipt(
                "servo_state_change" if snap.state != self._last_emitted_state else "servo_telemetry",
                snap,
            )
            return snap.to_dict()

    def _execute_following_tick_locked(
        self,
        *,
        intent: TeleopIntentPacket,
        now_mono: float,
        age_ms: float,
        pose_user: dict[str, float],
        measured_tcp: tuple[float, float, float],
        measured_grip: float,
    ) -> ServoSnapshot:
        dt = 1.0 / self.config.control_hz

        # Resolve modality axis mask (including RGB-D depth-dropout auto-degrade to 2D)
        eff_mask = intent.axis_mask
        degraded = False
        if (
            intent.modality == "rgbd_fixed"
            and all(eff_mask)
            and self.config.auto_degrade_rgbd_on_depth_dropout
        ):
            depth_lost = (intent.depth_valid is False) or (
                intent.depth_confidence is not None
                and intent.depth_confidence < self.config.min_depth_confidence
            )
            if depth_lost:
                eff_mask = self.config.fallback_2d_axis_mask
                degraded = True

        # Fresh anchor from CURRENT measured TCP on clutch engage / source swap -> 0.0 mm jump!
        reanchored = False
        if self._anchor_tcp_m is None or self._anchor_intent_rel_m is None:
            self._anchor_tcp_m = [measured_tcp[0], measured_tcp[1], measured_tcp[2]]
            self._anchor_intent_rel_m = [intent.rel_pos_m[0], intent.rel_pos_m[1], intent.rel_pos_m[2]]
            self._clamped_excess_m = [0.0, 0.0, 0.0]
            self._active_hand_id = intent.hand_id
            reanchored = True
        elif degraded != self._prev_degraded_to_2d or eff_mask != self._prev_eff_mask:
            for idx in range(3):
                if (not eff_mask[idx]) or (eff_mask[idx] != self._prev_eff_mask[idx]):
                    self._anchor_tcp_m[idx] = measured_tcp[idx]
                    self._anchor_intent_rel_m[idx] = intent.rel_pos_m[idx]
                    self._clamped_excess_m[idx] = 0.0
        self._prev_degraded_to_2d = degraded
        self._prev_eff_mask = eff_mask

        # Compute working relative target on active axes (masked axes stay strictly anchored)
        working = [self._anchor_tcp_m[0], self._anchor_tcp_m[1], self._anchor_tcp_m[2]]
        for idx in range(3):
            if eff_mask[idx]:
                working[idx] = self._anchor_tcp_m[idx] + (
                    intent.rel_pos_m[idx] - self._anchor_intent_rel_m[idx]
                )

        # Anti-windup reversal check: retracting inward off a clamp immediately clears excess!
        excess_norm = math.sqrt(sum(v * v for v in self._clamped_excess_m))
        if excess_norm > 1e-7:
            move_from_anchor = [working[i] - self._anchor_tcp_m[i] for i in range(3)]
            dot_excess = sum(move_from_anchor[i] * self._clamped_excess_m[i] for i in range(3))
            if dot_excess < -1e-7:
                self._clamped_excess_m = [0.0, 0.0, 0.0]
            else:
                for idx in range(3):
                    if (
                        (self._clamped_excess_m[idx] > 1e-7 and move_from_anchor[idx] < -1e-7)
                        or (self._clamped_excess_m[idx] < -1e-7 and move_from_anchor[idx] > 1e-7)
                    ):
                        self._clamped_excess_m[idx] = 0.0

        intended_list = [
            working[i] + (self._clamped_excess_m[i] if eff_mask[i] else 0.0) for i in range(3)
        ]
        intended_tcp = (intended_list[0], intended_list[1], intended_list[2])

        bounded_tcp, spatial_clamp_reason = self._clamp_workspace_and_reach(intended_tcp, eff_mask)
        if spatial_clamp_reason is not None:
            for idx in range(3):
                if eff_mask[idx] and abs(bounded_tcp[idx] - intended_tcp[idx]) > 1e-7:
                    self._clamped_excess_m[idx] = intended_tcp[idx] - bounded_tcp[idx]
                    self._anchor_tcp_m[idx] = bounded_tcp[idx]
                    self._anchor_intent_rel_m[idx] = intent.rel_pos_m[idx]
        else:
            self._clamped_excess_m = [0.0, 0.0, 0.0]

        # Per-tick Cartesian step & velocity clamp
        raw_d = np.array(
            [
                bounded_tcp[0] - measured_tcp[0],
                bounded_tcp[1] - measured_tcp[1],
                bounded_tcp[2] - measured_tcp[2],
            ],
            dtype=np.float64,
        )
        raw_d_norm = float(np.linalg.norm(raw_d))
        max_step = min(self.config.max_step_m, self.config.max_tcp_speed_m_s * dt)
        if raw_d_norm > max_step and raw_d_norm > 1e-12:
            d_step = raw_d * (max_step / raw_d_norm)
        else:
            d_step = raw_d

        # Solve collision-aware, limit-clamped differential IK
        arm_cmd_deg, feasible_tcp, ik_clamp_reason = self._solve_bounded_ik_step(
            pose_user, d_step, eff_mask
        )

        # Anti-windup against physical joint / collision walls when local step was blocked
        if (
            ik_clamp_reason is not None
            and spatial_clamp_reason is None
            and raw_d_norm <= max_step + 1e-6
        ):
            for idx in range(3):
                if eff_mask[idx] and abs(feasible_tcp[idx] - intended_tcp[idx]) > 0.0008:
                    self._clamped_excess_m[idx] = intended_tcp[idx] - feasible_tcp[idx]
                    self._anchor_tcp_m[idx] = feasible_tcp[idx]
                    self._anchor_intent_rel_m[idx] = intent.rel_pos_m[idx]

        # Gripper command (rate-limited when confident; latched otherwise)
        intended_grip = intent.grip_norm
        if intent.grip_confidence >= self.config.min_grip_confidence:
            max_dgrip = self.config.max_grip_rate_per_s * dt
            dgrip = intended_grip - measured_grip
            if abs(dgrip) > max_dgrip:
                dgrip = math.copysign(max_dgrip, dgrip)
            feasible_grip = max(0.0, min(1.0, measured_grip + dgrip))
            grip_latched = False
        else:
            feasible_grip = measured_grip
            grip_latched = True

        # Convert commanded pose -> strictly clamped STS3215 raw ticks; only write active moved joints
        # so stationary re-anchor ticks have zero jitter or lag kick on untouched axes.
        cmd_raw: dict[str, int] = {}
        if float(np.linalg.norm(d_step)) >= 5e-5:
            for j in JOINTS[:5]:
                cmd_raw[j] = user_to_raw(j, arm_cmd_deg[j], self.arm.calibration)
        if not grip_latched and abs(feasible_grip - measured_grip) > 1e-4:
            cmd_raw["gripper"] = user_to_raw("gripper", self._grip_norm_to_pct(feasible_grip), self.arm.calibration)

        if cmd_raw and not self.arm._abort_event.is_set():
            self.arm.bus.write_goal_raw(cmd_raw)
            post_raw = self.arm.read_encoders()
            self.arm.record_pose_sample(raw=post_raw, t_mono=now_mono)
            with self.arm._state_lock:
                self.arm._cached_raw = dict(post_raw)
            post_pose_user = pose_raw_to_user(post_raw, self.arm.calibration)
            post_measured_tcp = self._fk_pose_user(post_pose_user)
            post_measured_grip = self._gripper_pct_to_norm(post_pose_user["gripper"])
        else:
            post_pose_user = pose_user
            post_measured_tcp = measured_tcp
            post_measured_grip = measured_grip

        step_vec = (
            post_measured_tcp[0] - measured_tcp[0],
            post_measured_tcp[1] - measured_tcp[1],
            post_measured_tcp[2] - measured_tcp[2],
        )
        step_disp = math.sqrt(step_vec[0] ** 2 + step_vec[1] ** 2 + step_vec[2] ** 2)
        vel = (step_vec[0] / dt, step_vec[1] / dt, step_vec[2] / dt)

        clamped_reason = spatial_clamp_reason or ik_clamp_reason
        clamped = clamped_reason is not None
        if clamped:
            state = "clamped"
            reason_code = clamped_reason or "clamped"
        else:
            state = "following"
            if degraded:
                reason_code = "following_degraded_2d"
            elif not all(eff_mask):
                reason_code = "following_planar"
            else:
                reason_code = "following"

        self._state = state
        self._reason_code = reason_code
        snap = self._make_snapshot(
            state=state,
            reason_code=reason_code,
            now_mono=now_mono,
            intent_seq=intent.seq,
            intent_age_ms=age_ms,
            clutch_engaged=True,
            eff_mask=eff_mask,
            degraded=degraded,
            reanchored=reanchored,
            intended_tcp=intended_tcp,
            feasible_tcp=feasible_tcp,
            measured_tcp=post_measured_tcp,
            intended_grip=intended_grip,
            feasible_grip=feasible_grip,
            measured_grip=post_measured_grip,
            grip_latched=grip_latched,
            step_disp_m=step_disp,
            velocity_m_s=vel,
            clamped=clamped,
            clamped_reason=clamped_reason,
            measured_joints=post_pose_user,
        )
        self._last_snapshot = snap
        self._tick_cv.notify_all()
        return snap

    def _loop_worker(self) -> None:
        dt = 1.0 / self.config.control_hz
        last_tick = self._clock() - dt
        while not self._stop_event.is_set():
            now = self._clock()
            wait_s = (last_tick + dt) - now
            if wait_s > 0.0:
                woke = self._wake_event.wait(timeout=wait_s)
                if self._stop_event.is_set():
                    break
                if woke:
                    self._wake_event.clear()
                    # Still enforce max rate <= control_hz
                    rem = (last_tick + dt) - self._clock()
                    if rem > 0.0 and self._stop_event.wait(timeout=rem):
                        break
            else:
                self._wake_event.clear()

            if self._stop_event.is_set():
                break
            last_tick = self._clock()
            try:
                self.step(last_tick)
            except Exception:
                self.stop(reason="loop_error")
                break

    def stop(self, *, reason: str = "stopped") -> dict[str, Any]:
        """Immediately stop the servo loop, clear all buffered intents, and release callbacks."""
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            thread = self._loop_thread
            self._loop_thread = None
            was_running = self._running
            run_supervised_enable = self._supervised_enable
            self._latest_intent = None
            self._clear_anchor_locked()
            self._running = False
            self._armed = False
            self._supervised_enable = False
            on_stop = self._on_stop_callback
            self._on_stop_callback = None

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)

        if was_running:
            with self.arm._state_lock:
                if self.arm._active_action == "servo":
                    self.arm._busy = False
                    self.arm._active_action = None

        # Preserve last measured pose (never drops held object on normal stop!)
        pose_user = self._initial_cached_pose()
        tcp = self._fk_pose_user(pose_user)
        grip = self._gripper_pct_to_norm(pose_user["gripper"])

        with self._lock:
            self._state = "stopped"
            self._reason_code = str(reason)
            snap = self._make_snapshot(
                state="stopped",
                reason_code=str(reason),
                now_mono=self._clock(),
                intent_seq=None,
                intent_age_ms=None,
                clutch_engaged=False,
                eff_mask=(False, False, False),
                degraded=False,
                reanchored=False,
                intended_tcp=tcp,
                feasible_tcp=tcp,
                measured_tcp=tcp,
                intended_grip=grip,
                feasible_grip=grip,
                measured_grip=grip,
                grip_latched=True,
                step_disp_m=0.0,
                velocity_m_s=(0.0, 0.0, 0.0),
                clamped=False,
                clamped_reason=None,
                measured_joints=pose_user,
            )
            self._last_snapshot = snap
            if "stopped" not in self._run_states_observed:
                self._run_states_observed.append("stopped")
            self._tick_cv.notify_all()
            emitter = self._emitter
            self._emitter = None

        if was_running or reason == "estop":
            # Emit terminal receipt before closing emitter
            event_type = "servo_estop" if reason == "estop" else "servo_stopped"
            self._emit_receipt(
                event_type,
                snap,
                force=True,
                emitter_override=emitter,
                supervised_enable_override=run_supervised_enable,
            )

        if emitter is not None:
            emitter.close(drain_timeout_s=min(1.0, max(0.25, self.config.gyroidd_timeout_s)))
            em_stats = emitter.stats_snapshot()
            with self._lock:
                self._closed_receipts_emitted += em_stats["emitted_count"]
                self._closed_receipt_errors += em_stats["error_count"]
                self._closed_samples_emitted += em_stats["samples_emitted"]
                self._closed_sample_errors += em_stats["sample_errors"]
                self._closed_samples_dropped += em_stats["samples_dropped"]
                self._closed_terminal_receipts_emitted += em_stats["terminal_receipts_emitted"]
                self._closed_terminal_receipt_errors += em_stats["terminal_receipt_errors"]
                self._closed_revision_conflicts_retried += em_stats["revision_conflicts_retried"]
                final_dict = snap.to_dict()
                final_dict["stats"] = self._current_stats_locked()
        else:
            final_dict = snap.to_dict()

        if on_stop is not None:
            try:
                on_stop()
            except Exception:
                pass
        return final_dict

    def estop(self) -> dict[str, Any]:
        """Instant E-STOP preemption: clear intents, kill motor torque, and stop servo."""
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            self._latest_intent = None
            self._clear_anchor_locked()
        self.arm.estop()
        return self.stop(reason="estop")

    def restore_disarmed(self) -> dict[str, Any]:
        """Restore servo strictly to ``disarmed`` state (e.g. startup/session restore)."""
        if self._running:
            self.stop(reason="restore_disarmed")
        pose_user = self._initial_cached_pose()
        tcp = self._fk_pose_user(pose_user)
        grip = self._gripper_pct_to_norm(pose_user["gripper"])
        with self._lock:
            self._latest_intent = None
            self._last_seq_by_source.clear()
            self._clear_anchor_locked()
            self._active_source_id = None
            self._active_modality = None
            self._state = "disarmed"
            self._reason_code = "disarmed"
            self._running = False
            self._armed = False
            self._supervised_enable = False
            snap = self._make_snapshot(
                state="disarmed",
                reason_code="disarmed",
                now_mono=self._clock(),
                intent_seq=None,
                intent_age_ms=None,
                clutch_engaged=False,
                eff_mask=(False, False, False),
                degraded=False,
                reanchored=False,
                intended_tcp=tcp,
                feasible_tcp=tcp,
                measured_tcp=tcp,
                intended_grip=grip,
                feasible_grip=grip,
                measured_grip=grip,
                grip_latched=True,
                step_disp_m=0.0,
                velocity_m_s=(0.0, 0.0, 0.0),
                clamped=False,
                clamped_reason=None,
                measured_joints=pose_user,
            )
            self._last_snapshot = snap
            return snap.to_dict()
