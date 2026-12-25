"""LeRobot-native SO-101 arm driver with smooth cosine interpolation, soft sleep, and instant E-STOP."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TextIO
from uuid import uuid4

if TYPE_CHECKING:
    from .trajectory import TimedMotion

from .goal_events import GoalEvents
from .poses import (
    JOINTS,
    MOTOR_IDS,
    READY_POSE,
    REST_RAW,
    JointCalibration,
    discover_follower_port,
    joint_limits,
    load_calibration,
    pose_raw_to_user,
    user_to_raw,
)

DEFAULT_ARM_TORQUE_LIMIT = 1000
DEFAULT_GRIPPER_TORQUE_LIMIT = 500
WAKE_INITIAL_TORQUE_LIMIT = 150
SOFT_SLEEP_TORQUE_STEPS: tuple[int, ...] = (600, 350, 180, 90, 40, 0)
DEFAULT_MOTION_ACCELERATION = 40
DEFAULT_MOTION_VELOCITY = 600
SLOW_SEGMENT_ACCELERATION = 14
SLOW_SEGMENT_VELOCITY_THRESHOLD = 120.0
TRIM_MOTION_ACCELERATION = 12
TRIM_MOTION_VELOCITY = 70
MIN_SEGMENT_VELOCITY = 28
MAX_SEGMENT_VELOCITY = 1400
SEGMENT_VELOCITY_HEADROOM = 1.80
TELEMETRY_SAMPLE_HZ = 10.0


@dataclass
class ArmState:
    timestamp: float
    mode: str
    port: str
    connected: bool
    raw: dict[str, int]
    positions: dict[str, float]
    torque_enabled: dict[str, int]
    load: dict[str, float]
    current: dict[str, int]
    temperature_c: dict[str, float]
    voltage_v: dict[str, float]
    awake: bool
    busy: bool
    active_action: str | None
    estop_triggered: bool
    limits: dict[str, dict[str, float | str]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArmBus(Protocol):
    def connect(self) -> None: ...
    def disconnect(self, *, disable_torque: bool = False) -> None: ...
    def is_connected(self) -> bool: ...
    def read_positions_raw(self) -> dict[str, int]: ...
    def read_telemetry(self) -> dict[str, dict[str, float | int]]: ...
    def configure_motor(self, joint: str, *, torque_limit: int) -> None: ...
    def write_goal_raw(self, goals: Mapping[str, int]) -> None: ...
    def write_motion_profile(
        self,
        *,
        acceleration: Mapping[str, int] | None = None,
        velocity: Mapping[str, int] | None = None,
    ) -> None: ...
    def write_torque_limit(self, limits: Mapping[str, int]) -> None: ...
    def write_torque_enable(self, states: Mapping[str, int]) -> None: ...


class FeetechArmBus:
    """Thread-safe wrapper around lerobot.motors.feetech.FeetechMotorsBus using raw counts."""

    mode = "live"

    def __init__(self, port: str | None = None) -> None:
        self.port = port or ""
        self._lock = threading.RLock()
        self._bus: Any = None

    def _ensure_bus(self) -> Any:
        if self._bus is None:
            resolved = self.port or discover_follower_port()
            if not resolved:
                raise RuntimeError("SO-101 follower arm port not found; pass port=... or sim=True")
            self.port = resolved
            from lerobot.motors import Motor, MotorNormMode
            from lerobot.motors.feetech import FeetechMotorsBus

            motors = {
                j: Motor(MOTOR_IDS[j], "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
                for j in JOINTS
            }
            self._bus = FeetechMotorsBus(port=self.port, motors=motors)
        return self._bus

    def connect(self) -> None:
        with self._lock:
            bus = self._ensure_bus()
            if not bus.is_connected:
                bus.connect()

    def disconnect(self, *, disable_torque: bool = False) -> None:
        with self._lock:
            if self._bus is not None and self._bus.is_connected:
                self._bus.disconnect(disable_torque=disable_torque)

    def is_connected(self) -> bool:
        return bool(self._bus is not None and self._bus.is_connected)

    def read_positions_raw(self) -> dict[str, int]:
        with self._lock:
            vals = self._bus.sync_read("Present_Position", list(JOINTS), normalize=False, num_retry=2)
            return {j: int(vals[j]) for j in JOINTS}

    def read_telemetry(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            te = self._bus.sync_read("Torque_Enable", list(JOINTS), normalize=False, num_retry=1)
            ld = self._bus.sync_read("Present_Load", list(JOINTS), normalize=False, num_retry=1)
            cur = self._bus.sync_read("Present_Current", list(JOINTS), normalize=False, num_retry=1)
            tmp = self._bus.sync_read("Present_Temperature", list(JOINTS), normalize=False, num_retry=1)
            vlt = self._bus.sync_read("Present_Voltage", list(JOINTS), normalize=False, num_retry=1)
        return {
            j: {
                "torque_enabled": int(te[j]),
                "load": round(float(ld[j]) / 10.0, 1),
                "current": int(cur[j]),
                "temperature_c": float(tmp[j]),
                "voltage_v": round(float(vlt[j]) / 10.0, 2),
            }
            for j in JOINTS
        }

    def configure_motor(self, joint: str, *, torque_limit: int) -> None:
        from lerobot.motors.feetech import OperatingMode

        regs: list[tuple[str, int]] = [
            ("Operating_Mode", OperatingMode.POSITION.value),
            ("P_Coefficient", 16),
            ("I_Coefficient", 0),
            ("D_Coefficient", 32),
        ]
        if joint == "gripper":
            regs.extend([("Max_Torque_Limit", 500), ("Protection_Current", 250), ("Overload_Torque", 25)])
        with self._lock:
            self._bus.write("Torque_Enable", joint, 0, normalize=False, num_retry=2)
            self._bus.write("Lock", joint, 0, normalize=False, num_retry=2)
            try:
                for reg, val in regs:
                    self._bus.write(reg, joint, val, normalize=False, num_retry=2)
            finally:
                self._bus.write("Lock", joint, 1, normalize=False, num_retry=2)
            self._bus.write("Torque_Limit", joint, max(0, min(1000, int(torque_limit))), normalize=False, num_retry=2)

    def write_goal_raw(self, goals: Mapping[str, int]) -> None:
        if goals:
            with self._lock:
                self._bus.sync_write("Goal_Position", {j: int(v) for j, v in goals.items()}, normalize=False, num_retry=1)

    def write_motion_profile(
        self,
        *,
        acceleration: Mapping[str, int] | None = None,
        velocity: Mapping[str, int] | None = None,
    ) -> None:
        if not acceleration and not velocity:
            return
        with self._lock:
            if acceleration:
                clamped_acc = {j: max(1, min(254, int(v))) for j, v in acceleration.items()}
                self._bus.sync_write("Acceleration", clamped_acc, normalize=False, num_retry=1)
            if velocity:
                clamped_vel = {j: max(0, min(3400, int(v))) for j, v in velocity.items()}
                self._bus.sync_write("Goal_Velocity", clamped_vel, normalize=False, num_retry=1)

    def write_torque_limit(self, limits: Mapping[str, int]) -> None:
        if limits:
            clamped = {j: max(0, min(1000, int(v))) for j, v in limits.items()}
            with self._lock:
                self._bus.sync_write("Torque_Limit", clamped, normalize=False, num_retry=1)

    def write_torque_enable(self, states: Mapping[str, int]) -> None:
        if not states:
            return
        first_err: Exception | None = None
        with self._lock:
            for joint, state in states.items():
                val = int(state)
                try:
                    self._bus.write("Torque_Enable", joint, val, normalize=False, num_retry=2)
                except Exception as exc:
                    if val == 2:
                        try:
                            self._bus.write("Torque_Enable", joint, 0, normalize=False, num_retry=2)
                        except Exception as fb_exc:
                            first_err = first_err or fb_exc
                    elif val == 0:
                        first_err = first_err or exc
                    else:
                        raise
        if first_err is not None:
            raise first_err


class MockArmBus:
    """In-memory simulated SO-101 bus starting at REST_RAW with optional gravity settling."""

    mode = "sim"

    def __init__(
        self,
        initial_raw: Mapping[str, int] | None = None,
        *,
        settle_offsets_raw: Mapping[str, int] | None = None,
        tracking_lag_raw: Mapping[str, int] | None = None,
        idle_current: int = 0,
        damping_supported: bool = True,
        port: str = "mock://so101",
    ) -> None:
        self.port = port
        self._lock = threading.RLock()
        self._connected = False
        self.positions_raw = {j: int((initial_raw or {}).get(j, REST_RAW[j])) for j in JOINTS}
        self.goal_raw = dict(self.positions_raw)
        self.torque_enabled = {j: 0 for j in JOINTS}
        self.torque_limit = {j: 0 for j in JOINTS}
        self.acceleration = {j: 0 for j in JOINTS}
        self.goal_velocity = {j: 0 for j in JOINTS}
        self.configured: dict[str, dict[str, int]] = {}
        self.torque_limit_history: list[dict[str, int]] = []
        self.torque_enable_history: list[dict[str, int]] = []
        self.acceleration_history: list[dict[str, int]] = []
        self.goal_velocity_history: list[dict[str, int]] = []
        self.settle_offsets_raw = dict(settle_offsets_raw or {})
        self.tracking_lag_raw = {j: int(v) for j, v in (tracking_lag_raw or {}).items()}
        self.idle_current = int(idle_current)
        self.damping_supported = damping_supported

    def connect(self) -> None:
        with self._lock:
            self._connected = True

    def disconnect(self, *, disable_torque: bool = False) -> None:
        with self._lock:
            if disable_torque:
                self.torque_enabled = {j: 0 for j in JOINTS}
            self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def read_positions_raw(self) -> dict[str, int]:
        with self._lock:
            return dict(self.positions_raw)

    def read_telemetry(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            return {
                j: {
                    "torque_enabled": self.torque_enabled[j],
                    "load": 0.0 if self.torque_enabled[j] == 0 else round(2.5 + abs(self.goal_raw[j] - self.positions_raw[j]) * 0.1, 1),
                    "current": self.idle_current if self.torque_enabled[j] == 0 else max(self.idle_current, 15),
                    "temperature_c": 30.0,
                    "voltage_v": 12.0,
                }
                for j in JOINTS
            }

    def configure_motor(self, joint: str, *, torque_limit: int) -> None:
        with self._lock:
            cfg = {"Operating_Mode": 0, "P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 32, "Torque_Limit": int(torque_limit)}
            if joint == "gripper":
                cfg.update({"Max_Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25})
            self.configured[joint] = cfg
            self.torque_limit[joint] = max(0, min(1000, int(torque_limit)))

    def write_goal_raw(self, goals: Mapping[str, int]) -> None:
        with self._lock:
            for j, val in goals.items():
                self.goal_raw[j] = int(val)
                if self.torque_enabled.get(j, 0) == 1 and self.torque_limit.get(j, 0) > 0:
                    lag = self.tracking_lag_raw.get(j, 0)
                    self.positions_raw[j] = max(0, min(4095, int(val) + lag))

    def write_motion_profile(
        self,
        *,
        acceleration: Mapping[str, int] | None = None,
        velocity: Mapping[str, int] | None = None,
    ) -> None:
        with self._lock:
            if acceleration:
                step_acc = {j: max(1, min(254, int(v))) for j, v in acceleration.items()}
                self.acceleration.update(step_acc)
                self.acceleration_history.append(step_acc)
            if velocity:
                step_vel = {j: max(0, min(3400, int(v))) for j, v in velocity.items()}
                self.goal_velocity.update(step_vel)
                self.goal_velocity_history.append(step_vel)

    def write_torque_limit(self, limits: Mapping[str, int]) -> None:
        with self._lock:
            step = {j: max(0, min(1000, int(v))) for j, v in limits.items()}
            self.torque_limit.update(step)
            self.torque_limit_history.append(step)

    def write_torque_enable(self, states: Mapping[str, int]) -> None:
        with self._lock:
            recorded: dict[str, int] = {}
            for j, state in states.items():
                prev = self.torque_enabled.get(j, 0)
                val = 0 if (int(state) == 2 and not self.damping_supported) else int(state)
                self.torque_enabled[j] = val
                recorded[j] = val
                if val == 1 and self.torque_limit.get(j, 0) > 0:
                    self.positions_raw[j] = self.goal_raw[j]
                elif val == 0 and prev != 0 and j in self.settle_offsets_raw:
                    self.positions_raw[j] = max(0, min(4095, self.positions_raw[j] + self.settle_offsets_raw[j]))
            self.torque_enable_history.append(recorded)


class SO101Arm:
    """Clean, LeRobot-native SO-101 arm controller."""

    def __init__(
        self,
        bus: ArmBus | None = None,
        port: str | None = None,
        calibration_path: Path | str | None = None,
        sim: bool = False,
        telemetry_root: Path | str | None = None,
    ) -> None:
        self.calibration: dict[str, JointCalibration] = load_calibration(calibration_path)
        self.limits: dict[str, dict[str, float | str]] = joint_limits(self.calibration)
        self.telemetry_root = Path(telemetry_root) if telemetry_root is not None else Path("runs/control")
        self.bus: ArmBus = bus if bus is not None else (MockArmBus() if sim else FeetechArmBus(port=port))
        self.mode = getattr(self.bus, "mode", "sim" if sim else "live")
        self.port = port or getattr(self.bus, "port", "")
        self._action_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._abort_event = threading.Event()
        self._busy = False
        self._active_action: str | None = None
        self._estop_triggered = False
        self._last_state: ArmState | None = None
        self._cached_raw: dict[str, int] | None = None
        self._encoder_sample: tuple[float, dict[str, int]] | None = None
        self._encoder_session = str(uuid4())
        self._encoder_history: deque[tuple[float, float, dict[str, int]]] = deque(maxlen=128)
        self._pose_history: deque[tuple[float, dict[str, float]]] = deque(maxlen=600)
        self._last_trim_bias_raw: dict[str, int] | None = None
        self._last_trim_arm_targets: dict[str, float] | None = None
        self._last_trim_cmd_raw: dict[str, int] | None = None
        self._last_settle_trim_raw: dict[str, int] = {}
        self._last_gripper_goal_raw: int | None = None

    @staticmethod
    def _validate_joint(joint: str) -> str:
        if joint not in MOTOR_IDS:
            raise ValueError(f"Unknown joint '{joint}'; expected one of {JOINTS}")
        return joint

    @staticmethod
    def _target_torque_limit(joint: str) -> int:
        return DEFAULT_GRIPPER_TORQUE_LIMIT if joint == "gripper" else DEFAULT_ARM_TORQUE_LIMIT

    @contextmanager
    def _action(self, name: str) -> Iterator[None]:
        with self._action_lock:
            with self._state_lock:
                prev_busy, prev_action = self._busy, self._active_action
                self._busy = True
                if prev_action is None:
                    self._active_action = name
            try:
                yield
            finally:
                with self._state_lock:
                    self._busy, self._active_action = prev_busy, prev_action

    @contextmanager
    def _telemetry_writer(
        self, record: bool, t_origin: float,
    ) -> Iterator[tuple[Path | None, TextIO | None, GoalEvents | None]]:
        if not record:
            yield None, None, None
            return
        utc_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        path = self.telemetry_root / utc_ts / "telemetry.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        events = GoalEvents(path, t_origin, self.mode, self.calibration)
        try:
            with path.open("w", encoding="utf-8") as fh:
                yield path, fh, events
        except BaseException:
            events.outcome = "failed"
            raise
        finally:
            events.save()

    def _write_trajectory_goal(
        self, cmd: Mapping[str, int], events: GoalEvents | None, stage: str, index: int,
    ) -> None:
        started = (time.time(), time.monotonic()) if events is not None else None
        outcome = "failed"
        try:
            self.bus.write_goal_raw(cmd)
            outcome = "returned"
        finally:
            if events is not None:
                events.goal(stage, index, cmd, outcome, started)

    def _build_state(
        self,
        *,
        connected: bool,
        raw: Mapping[str, int],
        tel: Mapping[str, Mapping[str, float | int]] | None,
    ) -> ArmState:
        with self._state_lock:
            busy, active_action, estop = self._busy, self._active_action, self._estop_triggered
        raw_copy = {j: int(raw[j]) for j in JOINTS}
        if connected and tel is not None:
            torque_enabled = {j: int(tel[j]["torque_enabled"]) for j in JOINTS}
            load = {j: float(tel[j]["load"]) for j in JOINTS}
            current = {j: int(tel[j]["current"]) for j in JOINTS}
            temp = {j: float(tel[j]["temperature_c"]) for j in JOINTS}
            volt = {j: float(tel[j]["voltage_v"]) for j in JOINTS}
        else:
            torque_enabled = {j: 0 for j in JOINTS}
            load = {j: 0.0 for j in JOINTS}
            current = {j: 0 for j in JOINTS}
            temp = {j: 0.0 for j in JOINTS}
            volt = {j: 0.0 for j in JOINTS}
        return ArmState(
            timestamp=time.time(),
            mode=self.mode,
            port=getattr(self.bus, "port", self.port),
            connected=connected,
            raw=raw_copy,
            positions=pose_raw_to_user(raw_copy, self.calibration),
            torque_enabled=torque_enabled,
            load=load,
            current=current,
            temperature_c=temp,
            voltage_v=volt,
            awake=connected and any(v == 1 for v in torque_enabled.values()),
            busy=busy,
            active_action=active_action,
            estop_triggered=estop,
            limits=self.limits,
        )

    def _cache_state(self, state: ArmState) -> None:
        snapshot = ArmState(
            timestamp=state.timestamp,
            mode=state.mode,
            port=state.port,
            connected=state.connected,
            raw=dict(state.raw),
            positions=dict(state.positions),
            torque_enabled=dict(state.torque_enabled),
            load=dict(state.load),
            current=dict(state.current),
            temperature_c=dict(state.temperature_c),
            voltage_v=dict(state.voltage_v),
            awake=state.awake,
            busy=state.busy,
            active_action=state.active_action,
            estop_triggered=state.estop_triggered,
            limits=self.limits,
        )
        now_mono = time.monotonic()
        with self._state_lock:
            self._last_state = snapshot
            self._cached_raw = dict(state.raw)
            if state.connected:
                self._pose_history.append((now_mono, dict(state.positions)))

    def read_encoders(self, *, timed: TimedMotion | None = None) -> dict[str, int]:
        """Only a completed present-position bus read can update this sample."""
        return self._read_encoder_snapshot(timed=timed)[0]

    def _read_encoder_snapshot(
        self, *, timed: TimedMotion | None = None, events: GoalEvents | None = None,
        stage: str = "start", index: int = 0, telemetry_step: int | None = None,
    ) -> tuple[dict[str, int], float]:
        """Return this read and its acquisition time together, even under concurrent polling."""
        session = self._encoder_session
        raw = self.bus.read_positions_raw()
        stamp, mono = time.time(), time.monotonic()
        with self._state_lock:
            if session == self._encoder_session and (
                not self._encoder_history or mono > self._encoder_history[-1][1]
            ):
                if self._encoder_history:
                    wall, previous, _ = self._encoder_history[-1]
                    if stamp <= wall or abs((stamp - wall) - (mono - previous)) > 0.03:
                        self._reset_encoder_history()
                self._encoder_history.append((stamp, mono, dict(raw)))
            if self._encoder_sample is None or stamp > self._encoder_sample[0]:
                self._encoder_sample = stamp, dict(raw)
        if timed is not None:
            timed.sample(raw, stamp, mono)
        if events is not None:
            events.add("encoder", clock=(stamp, mono), stage=stage, index=index,
                       telemetry_step=telemetry_step, raw=dict(raw))
        return raw, stamp

    def _reset_encoder_history(self) -> None:
        # Caller holds _state_lock. Never span a disconnect or a wall-clock step.
        self._encoder_session = str(uuid4())
        self._encoder_history.clear()

    def encoder_history(self) -> dict[str, Any]:
        """Cached present-position reads only. Camera consumers never poll the motor bus."""
        with self._state_lock:
            session = self._encoder_session
            rows = tuple(self._encoder_history)
        now = time.monotonic()
        return {
            "session": session,
            "samples": [
                {"timestamp": stamp, "monotonic": mono, "positions": pose_raw_to_user(raw, self.calibration)}
                for stamp, mono, raw in rows if 0 <= now - mono <= 1.0
            ],
        }

    def encoder_sample(self) -> dict[str, Any] | None:
        with self._state_lock:
            measured = self._encoder_sample
        if measured is None or not self.bus.is_connected():
            return None
        stamp, raw = measured
        return {"timestamp": stamp, "positions": pose_raw_to_user(raw, self.calibration)}

    def record_pose_sample(
        self,
        *,
        raw: Mapping[str, int] | None = None,
        positions: Mapping[str, float] | None = None,
        t_mono: float | None = None,
    ) -> None:
        """Append a monotonic-timestamped joint pose sample for camera exposure matching."""
        ts = float(t_mono) if t_mono is not None else time.monotonic()
        if positions is not None:
            pos = {j: float(positions[j]) for j in JOINTS if j in positions}
            if len(pos) != len(JOINTS):
                return
        elif raw is not None:
            pos = pose_raw_to_user({j: int(raw[j]) for j in JOINTS}, self.calibration)
        else:
            return
        with self._state_lock:
            self._pose_history.append((ts, pos))

    def pose_at(
        self,
        t_mono: float,
        *,
        max_skew_s: float = 0.25,
        allow_live_read: bool = True,
    ) -> dict[str, Any]:
        """Match a monotonic timestamp (e.g. camera frame exposure) to arm joint positions.

        Uses exact linear interpolation when bracketing pose samples exist around ``t_mono``,
        or the nearest sample within ``max_skew_s``. When idle and the history is older than
        ``max_skew_s``, optionally triggers one fresh ``read_state()`` so stationary frames
        always have a tight exposure match.
        """
        t_q = float(t_mono)
        budget = max(0.0, float(max_skew_s))

        def _lookup() -> tuple[dict[str, float] | None, float | None, float | None, bool, str]:
            with self._state_lock:
                samples = list(self._pose_history)
            if not samples:
                return None, None, None, False, "no_pose_history"

            # Search for tightest bracketing pair (t_lo <= t_q <= t_hi).
            lo_idx: int | None = None
            hi_idx: int | None = None
            for idx, (ts, _) in enumerate(samples):
                if ts <= t_q:
                    lo_idx = idx
                elif hi_idx is None:
                    hi_idx = idx
                    break

            if lo_idx is not None and hi_idx is not None:
                t0, p0 = samples[lo_idx]
                t1, p1 = samples[hi_idx]
                span = t1 - t0
                if span >= 0.0 and span <= max(budget * 2.0, 0.5):
                    alpha = 0.0 if span <= 1e-9 else (t_q - t0) / span
                    interp = {j: float(p0[j]) + alpha * (float(p1[j]) - float(p0[j])) for j in JOINTS}
                    nearest_skew = min(abs(t_q - t0), abs(t1 - t_q))
                    return interp, t_q, round(nearest_skew * 1000.0, 2), True, "interpolated"

            # Nearest single sample.
            best_t, best_p = min(samples, key=lambda item: abs(item[0] - t_q))
            skew_s = abs(t_q - best_t)
            if skew_s <= budget:
                return dict(best_p), best_t, round((t_q - best_t) * 1000.0, 2), False, "nearest"
            return None, best_t, round((t_q - best_t) * 1000.0, 2), False, "pose_skew_exceeded"

        pos, t_match, skew_ms, interp, reason = _lookup()
        if pos is None and allow_live_read and not self.is_busy() and self.bus.is_connected():
            self.read_state()
            pos, t_match, skew_ms, interp, reason = _lookup()

        return {
            "ok": pos is not None,
            "positions": pos,
            "t_query_mono": t_q,
            "t_matched_mono": t_match,
            "skew_ms": skew_ms,
            "interpolated": interp,
            "reason": reason,
        }

    def _ensure_awake(self, check_joints: Sequence[str] = JOINTS, wake_joints: Sequence[str] | None = None) -> None:
        if self._abort_event.is_set():
            return
        if not self.bus.is_connected():
            self.bus.connect()
        tel = self.bus.read_telemetry()
        if any(int(tel[j]["torque_enabled"]) != 1 for j in check_joints):
            self.wake(joints=wake_joints, reset_estop=False)
        else:
            with self._state_lock:
                has_cache = self._last_state is not None
            if not has_cache:
                raw = self.bus.read_positions_raw()
                self._cache_state(self._build_state(connected=True, raw=raw, tel=tel))

    def is_busy(self) -> bool:
        with self._state_lock:
            return self._busy

    def is_estop_active(self) -> bool:
        with self._state_lock:
            return bool(self._estop_triggered or self._abort_event.is_set())

    def clear_abort(self) -> None:
        self._abort_event.clear()
        with self._state_lock:
            self._estop_triggered = False

    def connect(self) -> ArmState:
        self.bus.connect()
        self.port = getattr(self.bus, "port", self.port)
        return self.read_state()

    def _clear_trim_carry(self, *, clear_gripper: bool = True) -> None:
        self._last_trim_bias_raw = None
        self._last_trim_arm_targets = None
        self._last_trim_cmd_raw = None
        if clear_gripper:
            self._last_gripper_goal_raw = None

    def disconnect(self, *, disable_torque: bool = False) -> None:
        self._clear_trim_carry()
        self.bus.disconnect(disable_torque=disable_torque)
        with self._state_lock:
            self._last_state = None
            self._cached_raw = None
            self._encoder_sample = None
            self._reset_encoder_history()

    def read_state(self, *, use_cache_if_busy: bool = False) -> ArmState:
        with self._state_lock:
            busy, active_action, estop = self._busy, self._active_action, self._estop_triggered
            cached = self._last_state
            cached_raw = dict(self._cached_raw) if self._cached_raw is not None else None
        if use_cache_if_busy and busy and cached is not None:
            raw = cached_raw if cached_raw is not None else dict(cached.raw)
            return ArmState(
                timestamp=time.time(),
                mode=cached.mode,
                port=cached.port,
                connected=cached.connected,
                raw=raw,
                positions=pose_raw_to_user(raw, self.calibration),
                torque_enabled=dict(cached.torque_enabled),
                load=dict(cached.load),
                current=dict(cached.current),
                temperature_c=dict(cached.temperature_c),
                voltage_v=dict(cached.voltage_v),
                awake=cached.awake and not estop,
                busy=busy,
                active_action=active_action,
                estop_triggered=estop,
                limits=self.limits,
            )
        connected = self.bus.is_connected()
        if connected:
            raw = self.read_encoders()
            tel = self.bus.read_telemetry()
        else:
            raw = dict(REST_RAW)
            tel = None
        state = self._build_state(connected=connected, raw=raw, tel=tel)
        self._cache_state(state)
        return state

    def wake(
        self, joints: Sequence[str] | None = None, torque_ramp_s: float = 0.4, *, reset_estop: bool = True
    ) -> ArmState:
        """Only an explicit wake may clear a prior stop. Automatic wakes preserve it."""
        target_joints = list(JOINTS) if joints is None else list(dict.fromkeys(self._validate_joint(j) for j in joints))
        with self._action("wake"):
            if reset_estop:
                self.clear_abort()
            elif self._abort_event.is_set():
                return self.read_state()
            if not self.bus.is_connected():
                self.bus.connect()
            raw = self.read_encoders()
            tel = self.bus.read_telemetry()
            with self._state_lock:
                has_cache = self._last_state is not None
            if not has_cache:
                self._cache_state(self._build_state(connected=True, raw=raw, tel=tel))
            cold = [j for j in target_joints if int(tel[j]["torque_enabled"]) != 1]
            warm = [j for j in target_joints if j not in cold]
            if warm:
                self.bus.write_motion_profile(
                    acceleration={j: DEFAULT_MOTION_ACCELERATION for j in warm},
                    velocity={j: DEFAULT_MOTION_VELOCITY for j in warm},
                )
                self.bus.write_torque_limit({j: self._target_torque_limit(j) for j in warm})
            if cold:
                for j in cold:
                    self.bus.configure_motor(j, torque_limit=WAKE_INITIAL_TORQUE_LIMIT)
                raw = self.bus.read_positions_raw()
                if self._abort_event.is_set():
                    return self.read_state()
                self.bus.write_motion_profile(
                    acceleration={j: DEFAULT_MOTION_ACCELERATION for j in cold},
                    velocity={j: DEFAULT_MOTION_VELOCITY for j in cold},
                )
                self.bus.write_goal_raw({j: raw[j] for j in cold})
                if self._abort_event.is_set():
                    return self.read_state()
                self.bus.write_torque_enable({j: 1 for j in cold})
                if self._abort_event.is_set():
                    self.bus.write_torque_enable({j: 0 for j in JOINTS})
                    return self.read_state()
                steps = 6 if torque_ramp_s > 0 else 1
                step_dt = torque_ramp_s / steps if torque_ramp_s > 0 else 0.0
                for step in range(1, steps + 1):
                    if self._abort_event.is_set():
                        break
                    frac = step / steps
                    self.bus.write_torque_limit({
                        j: int(round(WAKE_INITIAL_TORQUE_LIMIT + frac * (self._target_torque_limit(j) - WAKE_INITIAL_TORQUE_LIMIT)))
                        for j in cold
                    })
                    if step_dt > 0 and self._abort_event.wait(step_dt):
                        break
        return self.read_state()

    def sleep(self, soft_ramp_s: float = 1.0, use_damping: bool = True) -> ArmState:
        with self._action("sleep"):
            self._clear_trim_carry()
            if not self.bus.is_connected():
                return self.read_state()
            tel = self.bus.read_telemetry()
            energized = [j for j in JOINTS if int(tel[j]["torque_enabled"]) == 1]
            if energized:
                step_dt = max(0.0, soft_ramp_s) / len(SOFT_SLEEP_TORQUE_STEPS)
                for limit in SOFT_SLEEP_TORQUE_STEPS:
                    if self._abort_event.is_set():
                        break
                    self.bus.write_torque_limit({j: min(limit, self._target_torque_limit(j)) for j in energized})
                    if step_dt > 0 and self._abort_event.wait(step_dt):
                        break
                if use_damping and not self._abort_event.is_set():
                    self.bus.write_torque_limit({j: 60 for j in energized})
                    self.bus.write_torque_enable({j: 2 for j in energized})
                    damp_s = min(0.2, max(0.0, soft_ramp_s * 0.2))
                    if damp_s > 0:
                        self._abort_event.wait(damp_s)
            self.bus.write_torque_enable({j: 0 for j in JOINTS})
        return self.read_state()

    def _interpolate_segment(
        self, targets: Mapping[str, float], duration_s: float, hz: float, phase: str, target_raw_state: dict[str, int],
        *, record_fh: TextIO | None = None, step_start: int = 0, t_origin: float = 0.0,
        initial_cmd_raw: Mapping[str, int] | None = None,
        goal_bias_raw: Mapping[str, int] | None = None,
        timed: TimedMotion | None = None,
        segment_end: float = 0.0,
        cancelled: Callable[[], bool] | None = None,
        events: GoalEvents | None = None,
    ) -> tuple[int, bool]:
        move_joints = [self._validate_joint(j) for j in targets]
        if not move_joints or self._abort_event.is_set():
            return step_start, self._abort_event.is_set()
        actual_start_raw = self._read_encoder_snapshot(events=events)[0]
        self.record_pose_sample(raw=actual_start_raw)
        start_raw = dict(actual_start_raw)
        if initial_cmd_raw:
            for j in move_joints:
                if j in initial_cmd_raw and j != "gripper":
                    cand = int(initial_cmd_raw[j])
                    cal_j = self.calibration[j]
                    if abs(cand - actual_start_raw[j]) <= 45:
                        start_raw[j] = max(cal_j.range_min, min(cal_j.range_max, cand))
        with self._state_lock:
            self._cached_raw = dict(actual_start_raw)
        goal_raw: dict[str, int] = {}
        for j in move_joints:
            raw_g = user_to_raw(j, targets[j], self.calibration)
            if goal_bias_raw and j in goal_bias_raw and j != "gripper":
                bias = max(-40, min(40, int(goal_bias_raw[j])))
                cal_j = self.calibration[j]
                raw_g = max(cal_j.range_min, min(cal_j.range_max, raw_g + bias))
            goal_raw[j] = raw_g
        # Never unclamp a stalled gripper when consecutive segments hold the same gripper goal (e.g. 0.0%
        # held from grasp_close across lift -> carry -> align_above_place -> lower_to_place).
        if (
            "gripper" in move_joints
            and self._last_gripper_goal_raw is not None
            and abs(goal_raw["gripper"] - self._last_gripper_goal_raw) <= 2
        ):
            start_raw["gripper"] = goal_raw["gripper"]
        if timed is not None:
            # A timed hold keeps its requested setpoint even if the encoder lags.
            start_raw.update({j: target_raw_state[j] for j in move_joints})
        steps = max(1, int(round(max(0.0, duration_s) * hz)))
        if events is not None:
            events.current.update(start_raw=dict(start_raw), goal_raw=dict(goal_raw), steps=steps)
        dt = (duration_s / steps) if duration_s > 0 else 0.0

        effective_dur = max(duration_s, 0.05)
        v_peak_raw = {
            j: (math.pi / 2.0) * abs(goal_raw[j] - start_raw[j]) / effective_dur
            for j in move_joints
        }
        seg_accel = {
            j: SLOW_SEGMENT_ACCELERATION
            if 0.0 < v_peak_raw[j] < SLOW_SEGMENT_VELOCITY_THRESHOLD
            else DEFAULT_MOTION_ACCELERATION
            for j in move_joints
        }
        seg_vel = {
            j: max(
                MIN_SEGMENT_VELOCITY,
                min(
                    MAX_SEGMENT_VELOCITY,
                    int(round(v_peak_raw[j] * SEGMENT_VELOCITY_HEADROOM)),
                ),
            )
            for j in move_joints
        }
        self.bus.write_motion_profile(acceleration=seg_accel, velocity=seg_vel)

        cached_tel: dict[str, dict[str, float | int]] | None = None
        if record_fh is not None:
            with self._state_lock:
                last = self._last_state
            if last is not None and last.connected:
                cached_tel = {
                    j: {
                        "torque_enabled": last.torque_enabled[j],
                        "load": last.load[j],
                        "current": last.current[j],
                        "temperature_c": last.temperature_c[j],
                        "voltage_v": last.voltage_v[j],
                    }
                    for j in JOINTS
                }
            else:
                cached_tel = self.bus.read_telemetry()

        sample_stride = max(1, int(round(hz / TELEMETRY_SAMPLE_HZ)))
        last_sent_cmd = {j: start_raw[j] for j in move_joints}
        sent_any = False
        t0, step_num = time.monotonic(), step_start
        if timed is not None:
            dt = max(0.0, timed.origin + segment_end - t0) / steps
        aborted = False
        try:
            for i in range(1, steps + 1):
                if self._abort_event.is_set() or (cancelled and cancelled()):
                    aborted = True
                    return step_num, True
                if timed is not None:
                    self._abort_event.wait(max(0.0, t0 + i * dt - time.monotonic()))
                    if self._abort_event.is_set() or (cancelled and cancelled()):
                        aborted = True
                        return step_num, True
                    cmd = timed.command(min(segment_end, time.monotonic() - timed.origin))
                else:
                    s = 0.5 * (1.0 - math.cos(math.pi * (i / steps)))
                    cmd = {j: int(round(start_raw[j] + s * (goal_raw[j] - start_raw[j]))) for j in move_joints}
                target_raw_state.update(cmd)
                with self._state_lock:
                    if self._cached_raw is None:
                        self._cached_raw = dict(target_raw_state)
                    else:
                        self._cached_raw.update(cmd)
                if cmd != last_sent_cmd or (i == steps and not sent_any) or (timed is not None and not timed.writes):
                    if self._abort_event.is_set() or (cancelled and cancelled()):
                        aborted = True
                        return step_num, True
                    self._write_trajectory_goal(cmd, events, "interpolate", i)
                    if timed is not None:
                        timed.written(cmd)
                    if "gripper" in cmd:
                        self._last_gripper_goal_raw = int(cmd["gripper"])
                    last_sent_cmd = dict(cmd)
                    sent_any = True
                elif events is not None:
                    events.goal("interpolate", i, cmd, "coalesced")
                sample_due = timed is not None or i == 1 or i == steps or i % sample_stride == 0
                if sample_due:
                    raw, encoder_timestamp = self._read_encoder_snapshot(
                        timed=timed, events=events, stage="interpolate", index=i, telemetry_step=step_num + 1,
                    )
                    self.record_pose_sample(raw=raw)
                if record_fh is not None and sample_due:
                    if i == steps and not self._abort_event.is_set():
                        cached_tel = self.bus.read_telemetry()
                        self._cache_state(self._build_state(connected=True, raw=raw, tel=cached_tel))
                    tel = cached_tel
                    assert tel is not None
                    step_num += 1
                    row = {
                        "step": step_num, "t": round(time.monotonic() - t_origin, 4), "phase": phase,
                        "encoder_timestamp": encoder_timestamp,
                        "target_deg": pose_raw_to_user(target_raw_state, self.calibration),
                        "measured_deg": pose_raw_to_user(raw, self.calibration), "raw": raw,
                        "load": {j: float(tel[j]["load"]) for j in JOINTS},
                        "current": {j: int(tel[j]["current"]) for j in JOINTS},
                        "temp": {j: float(tel[j]["temperature_c"]) for j in JOINTS},
                    }
                    record_fh.write(json.dumps(row) + "\n")
                    record_fh.flush()
                elif record_fh is None:
                    step_num += 1
                if dt > 0:
                    remaining = (t0 + i * dt) - time.monotonic()
                    if remaining > 0 and self._abort_event.wait(remaining):
                        aborted = True
                        return step_num, True
            aborted = self._abort_event.is_set()
            return step_num, aborted
        finally:
            if not aborted and not self._abort_event.is_set() and self.bus.is_connected():
                self.bus.write_motion_profile(
                    acceleration={j: DEFAULT_MOTION_ACCELERATION for j in move_joints},
                    velocity={j: DEFAULT_MOTION_VELOCITY for j in move_joints},
                )

    def move_to(
        self, targets: Mapping[str, float], duration_s: float = 1.0, joints: Sequence[str] | None = None,
        hz: float = 50.0, hold: bool = True, phase: str = "move", record: bool = False,
    ) -> ArmState:
        with self._action(phase):
            self._clear_trim_carry(clear_gripper=not hold)
            if not self.bus.is_connected():
                self.bus.connect()
            if not targets:
                return self.read_state()
            active = [self._validate_joint(j) for j in (joints if joints is not None else targets.keys())]
            self._ensure_awake(check_joints=active, wake_joints=active if joints is not None else None)
            if self._abort_event.is_set():
                return self.read_state()
            origin = time.monotonic()
            with self._telemetry_writer(record, origin) as (_, fh, events):
                if events is not None:
                    events.begin(phase, targets, duration_s, hz)
                _, aborted = self._interpolate_segment(
                    targets, duration_s, hz, phase, self.bus.read_positions_raw(), record_fh=fh,
                    t_origin=origin, events=events,
                )
                if events is not None:
                    events.outcome = "aborted" if aborted else "completed"
            if not hold and not aborted:
                self.sleep()
        return self.read_state()

    def step_joint(
        self, joint: str, delta: float, duration_s: float = 0.5, single_joint_only: bool = False, hold: bool = True,
    ) -> ArmState:
        self._validate_joint(joint)
        with self._action(f"step_{joint}"):
            if not self.bus.is_connected():
                self.bus.connect()
            current = self.read_state().positions[joint]
            return self.move_to(
                {joint: current + float(delta)}, duration_s=duration_s,
                joints=[joint] if single_joint_only else None, hold=hold, phase=f"step_{joint}",
            )

    def _settle_trim_arm(
        self,
        targets: Mapping[str, float],
        *,
        max_passes: int = 4,
        tol_ticks: int = 1,
        max_nudge_ticks: int = 40,
        settle_s: float = 0.14,
        initial_cmd_raw: Mapping[str, int] | None = None,
        timed: TimedMotion | None = None,
        events: GoalEvents | None = None,
    ) -> bool:
        """Closed-loop static settle trim on arm joints (JOINTS[:5] only; never touches gripper)."""
        arm_joints = [j for j in JOINTS[:5] if j in targets]
        self._last_settle_trim_raw = {}
        if not arm_joints or max_passes <= 0 or self._abort_event.is_set():
            return self._abort_event.is_set()

        max_nudge = max(0, int(max_nudge_ticks))
        target_raw = {j: user_to_raw(j, targets[j], self.calibration) for j in arm_joints}
        cmd_raw = dict(target_raw)
        if initial_cmd_raw:
            for j in arm_joints:
                if j in initial_cmd_raw:
                    cand = int(initial_cmd_raw[j])
                    cal_j = self.calibration[j]
                    if abs(cand - target_raw[j]) <= max_nudge:
                        cmd_raw[j] = max(cal_j.range_min, min(cal_j.range_max, cand))
        wrote_trim = False
        last_pass_nudged = False
        prev_errors: dict[str, int] = {}
        prev_actual: dict[str, int] = {}
        reversed_joints: set[str] = set()
        near_deadband = max(2, tol_ticks + 1)
        try:
            for attempt in range(1, max_passes + 1):
                if self._abort_event.is_set():
                    self._last_settle_trim_raw = dict(cmd_raw)
                    return True
                if settle_s > 0 and self._abort_event.wait(settle_s):
                    self._last_settle_trim_raw = dict(cmd_raw)
                    return True
                actual = self._read_encoder_snapshot(
                    timed=timed, events=events, stage="trim", index=attempt,
                )[0]
                self.record_pose_sample(raw=actual)
                if timed is not None:
                    if timed.interrupted() or time.monotonic() + settle_s >= timed.deadline:
                        return timed.interrupted()
                errors = {j: target_raw[j] - actual[j] for j in arm_joints}
                if max(abs(e) for e in errors.values()) <= tol_ticks:
                    last_pass_nudged = False
                    break

                nudged: dict[str, int] = {}
                for j in arm_joints:
                    err = errors[j]
                    if abs(err) <= tol_ticks:
                        continue
                    if j in prev_errors and prev_errors[j] * err < 0:
                        reversed_joints.add(j)
                        if abs(err) <= near_deadband:
                            continue
                    if j in prev_actual and actual[j] == prev_actual[j] and abs(err) <= near_deadband:
                        continue
                    gain = 0.40 if j in reversed_joints else 0.75
                    delta = max(-max_nudge, min(max_nudge, int(round(gain * err))))
                    if delta == 0:
                        delta = 1 if err > 0 else -1
                    cal_j = self.calibration[j]
                    lo_cmd = max(cal_j.range_min, target_raw[j] - max_nudge)
                    hi_cmd = min(cal_j.range_max, target_raw[j] + max_nudge)
                    new_cmd = max(lo_cmd, min(hi_cmd, cmd_raw[j] + delta))
                    if new_cmd != cmd_raw[j]:
                        cmd_raw[j] = new_cmd
                        nudged[j] = new_cmd

                if not nudged or self._abort_event.is_set():
                    last_pass_nudged = False
                    break

                for j in nudged:
                    prev_errors[j] = errors[j]
                    prev_actual[j] = actual[j]

                if not wrote_trim:
                    self.bus.write_motion_profile(
                        acceleration={j: TRIM_MOTION_ACCELERATION for j in arm_joints},
                        velocity={j: TRIM_MOTION_VELOCITY for j in arm_joints},
                    )
                    wrote_trim = True
                if self._abort_event.is_set() or (timed is not None and timed.interrupted()):
                    return True
                self._write_trajectory_goal(nudged, events, "trim", attempt)
                if timed is not None:
                    timed.written(nudged)
                with self._state_lock:
                    if self._cached_raw is not None:
                        self._cached_raw.update(nudged)
                last_pass_nudged = True

            if last_pass_nudged and settle_s > 0 and not self._abort_event.is_set():
                if self._abort_event.wait(settle_s):
                    self._last_settle_trim_raw = dict(cmd_raw)
                    return True
            self._last_settle_trim_raw = dict(cmd_raw)
            return self._abort_event.is_set()
        finally:
            if wrote_trim and not self._abort_event.is_set() and self.bus.is_connected():
                self.bus.write_motion_profile(
                    acceleration={j: DEFAULT_MOTION_ACCELERATION for j in arm_joints},
                    velocity={j: DEFAULT_MOTION_VELOCITY for j in arm_joints},
                )

    def move_trajectory(
        self,
        segments: Sequence[tuple[str, Mapping[str, float], float]],
        record: bool = True,
        hold_end: bool = True,
        hz: float = 50.0,
        trim_phases: Collection[str] | None = None,
        trim_settle_s: float = 0.14,
        trim_approach: Mapping[str, Mapping[str, float]] | None = None,
        precise_trim_phases: Collection[str] = (),
    ) -> dict[str, Any]:
        trim_set = set(trim_phases) if trim_phases is not None else set()
        # An approach is an interpolation endpoint only. The physical target
        # for settling and caching stays in segments. Validate before wake.
        approach_bias: dict[str, dict[str, int]] = {}
        if trim_approach:
            for phase, approach in trim_approach.items():
                matches = [targets for name, targets, _ in segments if name == phase]
                if phase not in trim_set or len(matches) != 1:
                    raise ValueError("Approach requires a unique trimmed phase")
                targets = matches[0]
                if not approach or set(approach) != set(targets) or not set(approach) <= set(JOINTS[:5]):
                    raise ValueError("Approach must match an arm-only segment")
                bias = {
                    j: user_to_raw(j, approach[j], self.calibration)
                    - user_to_raw(j, targets[j], self.calibration)
                    for j in targets
                }
                if max(map(abs, bias.values())) > 40:
                    raise ValueError("Approach exceeds trim range")
                approach_bias[phase] = bias
        with self._action("move_trajectory"):
            self._ensure_awake()
            t_origin = time.monotonic()
            phases_completed, step_num = 0, 0
            aborted = self._abort_event.is_set()
            target_raw_state = self.bus.read_positions_raw()
            if self._last_trim_cmd_raw:
                for j, val in self._last_trim_cmd_raw.items():
                    if j in target_raw_state and abs(val - target_raw_state[j]) <= 45:
                        target_raw_state[j] = val
            last_trimmed_arm_targets = (
                dict(self._last_trim_arm_targets) if self._last_trim_arm_targets is not None else None
            )
            last_trim_bias_raw = (
                dict(self._last_trim_bias_raw) if self._last_trim_bias_raw is not None else None
            )
            with self._telemetry_writer(record, t_origin) as (telemetry_path, fh, events):
                for phase_name, targets, duration_s in segments:
                    if self._abort_event.is_set():
                        aborted = True
                        break
                    # Preserve static gravity-sag trim across gripper-only phases (e.g. grasp_close after
                    # descend_to_grasp, release_open after lower_to_place) and carry measured static
                    # gravity bias across local precision moves (<=30 deg) into another trimmed phase.
                    eff_targets: Mapping[str, float] = targets
                    seg_initial_cmd: Mapping[str, int] | None = None
                    seg_goal_bias: Mapping[str, int] | None = None
                    arm_keys = [j for j in JOINTS[:5] if j in targets]
                    if last_trimmed_arm_targets is not None and arm_keys:
                        same_arm = (
                            set(arm_keys) == set(last_trimmed_arm_targets.keys())
                            and all(
                                abs(float(targets[j]) - last_trimmed_arm_targets[j]) <= 1e-4
                                for j in arm_keys
                            )
                        )
                        if same_arm and "gripper" in targets:
                            eff_targets = {"gripper": float(targets["gripper"])}
                        else:
                            seg_initial_cmd = target_raw_state
                            if (
                                phase_name in trim_set
                                and last_trim_bias_raw is not None
                                and set(arm_keys) == set(last_trimmed_arm_targets.keys())
                                and max(
                                    abs(float(targets[j]) - last_trimmed_arm_targets[j])
                                    for j in arm_keys
                                )
                                <= 30.0
                            ):
                                seg_goal_bias = last_trim_bias_raw
                    if phase_name in approach_bias:
                        # The planner already used measured hover error. Never
                        # add a stale static bias to that compensation.
                        seg_goal_bias = approach_bias[phase_name]
                    if events is not None:
                        events.begin(phase_name, targets, duration_s, hz)
                    step_num, aborted = self._interpolate_segment(
                        eff_targets, duration_s, hz, phase_name, target_raw_state,
                        record_fh=fh, step_start=step_num, t_origin=t_origin,
                        initial_cmd_raw=seg_initial_cmd,
                        goal_bias_raw=seg_goal_bias, events=events,
                    )
                    if aborted:
                        break
                    if phase_name in trim_set:
                        if events is not None:
                            events.trimming = True
                            events.add("trim_start", settle_s=trim_settle_s,
                                       tol_ticks=0 if phase_name in precise_trim_phases else 1)
                        aborted = self._settle_trim_arm(
                            targets,
                            settle_s=trim_settle_s,
                            tol_ticks=0 if phase_name in precise_trim_phases else 1,
                            max_passes=6 if phase_name in precise_trim_phases else 4,
                            initial_cmd_raw=target_raw_state if seg_goal_bias is not None else None,
                            events=events,
                        )
                        trimmed_raw = dict(self._last_settle_trim_raw)
                        if aborted:
                            break
                        if trimmed_raw:
                            target_raw_state.update(trimmed_raw)
                            last_trimmed_arm_targets = {
                                j: float(targets[j]) for j in JOINTS[:5] if j in targets
                            }
                            last_trim_bias_raw = {
                                j: max(
                                    -40,
                                    min(40, int(trimmed_raw[j]) - user_to_raw(j, targets[j], self.calibration)),
                                )
                                for j in trimmed_raw
                            }
                        else:
                            last_trimmed_arm_targets = None
                            last_trim_bias_raw = None
                    elif arm_keys and eff_targets is targets:
                        last_trimmed_arm_targets = None
                        last_trim_bias_raw = None
                    if events is not None:
                        events.end_segment("completed")
                    phases_completed += 1
                if events is not None:
                    events.outcome = "aborted" if aborted else "completed"
            if aborted or not hold_end:
                self._clear_trim_carry(clear_gripper=True)
            elif last_trimmed_arm_targets is not None and last_trim_bias_raw is not None:
                self._last_trim_arm_targets = dict(last_trimmed_arm_targets)
                self._last_trim_bias_raw = dict(last_trim_bias_raw)
                self._last_trim_cmd_raw = {j: int(target_raw_state[j]) for j in JOINTS[:5] if j in target_raw_state}
            else:
                self._clear_trim_carry(clear_gripper=False)
            if not aborted and not hold_end:
                self.sleep()
            return {
                "ok": not aborted, "aborted": aborted, "phases_completed": phases_completed,
                "duration_s": round(time.monotonic() - t_origin, 4),
                "telemetry_path": str(telemetry_path) if telemetry_path is not None else None,
                "state": self.read_state().to_dict(),
            }

    def park(self, duration_s: float = 2.0, soft_ramp_s: float = 1.2) -> ArmState:
        with self._action("park"):
            self._ensure_awake()
            if self._abort_event.is_set():
                return self.read_state()
            rest = pose_raw_to_user(REST_RAW, self.calibration)
            stage1 = {j: rest[j] for j in ("shoulder_pan", "shoulder_lift", "wrist_flex", "wrist_roll")}
            self.move_to(stage1, duration_s=duration_s * 0.6, hold=True, phase="park_align")
            if self._abort_event.is_set():
                return self.read_state()
            self.move_to(rest, duration_s=duration_s * 0.4, hold=True, phase="park_fold")
            if self._abort_event.is_set():
                return self.read_state()
            return self.sleep(soft_ramp_s=soft_ramp_s)

    def unfold(self, duration_s: float = 1.8) -> ArmState:
        with self._action("unfold"):
            self._ensure_awake()
            if self._abort_event.is_set():
                return self.read_state()
            pos = self.read_state().positions
            if pos["elbow_flex"] > READY_POSE["elbow_flex"] + 25.0:
                elbow_clear = max(READY_POSE["elbow_flex"], pos["elbow_flex"] - 20.0)
                self.move_to({"elbow_flex": elbow_clear}, duration_s=duration_s * 0.35, hold=True, phase="unfold_clear")
                if self._abort_event.is_set():
                    return self.read_state()
                return self.move_to(READY_POSE, duration_s=duration_s * 0.65, hold=True, phase="unfold_ready")
            return self.move_to(READY_POSE, duration_s=duration_s, hold=True, phase="unfold_ready")

    def estop(self) -> ArmState:
        self._abort_event.set()
        self._clear_trim_carry()
        with self._state_lock:
            self._estop_triggered = True
        if self.bus.is_connected():
            self.bus.write_torque_enable({j: 0 for j in JOINTS})
        return self.read_state()
