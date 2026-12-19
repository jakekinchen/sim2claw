"""Single reviewed SO-101 path for bounded physical teleoperation.

The gateway owns every follower torque transition and fails closed on bus,
calibration, clamp, or shutdown errors. It captures an operator-confirmed
matched physical pose as a paired leader/follower zero, so pressing Start holds
the follower where it is instead of commanding it toward the leader's distinct
calibration coordinates.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import signal
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .gravity_lag import GravityLagCompensator, GravityLagModel
from .scene import ROBOT_JOINTS
from .release_evidence import INTERVAL_S, RAW_TOLERANCE, RELEASE_SAMPLES, startup_assessment


GATEWAY_SCHEMA = "sim2claw.so101_physical_gateway.v2"
SO101_FOLLOWER_ID = "so101_follower"
BODY_EXCURSION_LIMIT_DEG = 90.0
WRIST_ROLL_EXCURSION_LIMIT_DEG = 180.0
GRIPPER_EXCURSION_LIMIT = 100.0
BODY_COMMAND_RATE_LIMIT_DEG_S = 60.0
WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S = 90.0
GRIPPER_COMMAND_RATE_LIMIT_S = 100.0
BODY_TRACKING_ERROR_LIMIT_DEG = 6.0
SHOULDER_LIFT_TRACKING_ERROR_LIMIT_DEG = 8.0
WRIST_ROLL_TRACKING_ERROR_LIMIT_DEG = 8.0
GRIPPER_TRACKING_ERROR_LIMIT = 12.0
BODY_STALL_ERROR_DEG = 3.0
GRIPPER_STALL_ERROR = 6.0
# A command within this margin of its tracking-error limit is pinned there:
# the joint is not following, whatever load a gravity-lag model predicts.
STALL_PINNED_MARGIN_DEG = 0.5
# Bound the optional predictor and experimental command lead. It stays a further margin
# below the pinned band so that a normal lag is never mistaken for a pin.
GRAVITY_LAG_MAXIMUM_LEAD_DEG = (
    BODY_TRACKING_ERROR_LIMIT_DEG - 2.0 * STALL_PINNED_MARGIN_DEG
)
MAX_CONTROL_INTERVAL_SECONDS = 0.1
CURRENT_TELEMETRY_HZ = 5.0
# The Feetech bus can occasionally miss a single group-read response while the
# serial controller is otherwise healthy.  Give motion-critical reads a short,
# bounded recovery window.  A controller reset/disconnect still exhausts this
# window quickly and follows the existing torque-off shutdown path.
BUS_READ_RETRIES = 3
BUS_RETRY_DELAY_SECONDS = 0.01
STALL_TIMEOUT_SECONDS = 5.0
STALL_WARNING_SECONDS = 1.0
MIN_PROGRESS_DEG = 0.5
# Retained in receipts for compatibility; enforcement is time-based so changing
# the recorder sample rate no longer changes the physical fault threshold.
MAX_CONSECUTIVE_STALL_SAMPLES = 100
BODY_REGISTRATION_OFFSET_LIMIT_DEG = 12.0
GRIPPER_REGISTRATION_OFFSET_LIMIT = 10.0
SYNC_BODY_DELTA_LIMIT_DEG = 20.0
SETUP_OBSERVED_POSE_ELBOW_TRACKING_ERROR_LIMIT_DEG = (
    SYNC_BODY_DELTA_LIMIT_DEG
)
SYNC_GRIPPER_DELTA_LIMIT = 20.0
SYNC_DURATION_SECONDS = 2.5
SYNC_COMMAND_HZ = 40.0
SYNC_FINAL_TOLERANCE_DEG = 3.0
SYNC_LEADER_MOTION_TOLERANCE_DEG = 3.0
HOLD_SETTLE_SECONDS = 0.1
POST_HOLD_BODY_TOLERANCE_DEG = 3.0
POST_HOLD_GRIPPER_TOLERANCE = 5.0
# Digital-leader startup watches the loaded settle instead of sleeping through
# it. The travel bound may be tightened by a caller, never widened.
DIGITAL_STARTUP_SETTLE_SAMPLES = 40
DIGITAL_STARTUP_SAMPLE_INTERVAL_SECONDS = 0.01
DIGITAL_RELEASE_OBSERVATION_SAMPLES = RELEASE_SAMPLES
DIGITAL_RELEASE_SAMPLE_INTERVAL_SECONDS = INTERVAL_S
# Only axes that carry no arm weight may be driven while their peers stay off.
SINGLE_AXIS_JOINTS = ("wrist_roll",)
SINGLE_AXIS_MAX_STEP_COUNTS = 2
SINGLE_AXIS_RELEASE_SAMPLES = 20
# The only output limit with assembled wrist-roll evidence.
SINGLE_AXIS_CAP = 50
SINGLE_AXIS_TRACKING_LIMIT_COUNTS = 12
SINGLE_AXIS_RESERVE_SECONDS = 1.0
SINGLE_AXIS_RELEASE_SECONDS = 0.5
SINGLE_AXIS_RECOVER_SECONDS = 0.1


def _announce_release_panic(message: str) -> None:
    import sys

    print("\a" + message, file=sys.stderr, flush=True)


def single_axis_frame_allowed(frame: Any, servo_id: int, goals: set[int], caps: set[int]) -> bool:
    """Transport allowlist for the single-axis follow.

    Reads and pings pass. Any motor may be told torque-off or unlocked. Only
    the one servo may receive an enable, a frozen goal count or a reviewed
    output limit. Broadcast and group writes, staged writes and every other
    register are refused.
    """
    frame = list(frame)
    if len(frame) < 6 or frame[:2] != [255, 255] or len(frame) != frame[3] + 4:
        return False
    target, instruction, params = frame[2], frame[4], frame[5:-1]
    if instruction in (1, 2, 0x82):
        return True
    if instruction != 3 or target == 0xFE or len(params) < 2:
        return False
    address, data = params[0], params[1:]
    value = int.from_bytes(bytes(data), "little")
    if address in (40, 55) and len(data) == 1 and value == 0:
        return True
    if target != servo_id:
        return False
    return ((address == 40 and len(data) == 1 and value == 1)
            or (address == 42 and len(data) == 2 and value in goals)
            or (address == 48 and len(data) == 2 and value in caps))


ELBOW_DAMPING_JOINT = "elbow_flex"
ELBOW_DAMPING_INDEX = ROBOT_JOINTS.index(ELBOW_DAMPING_JOINT)
ELBOW_DAMPING_SERVO_ID = 3
FEETECH_TORQUE_ENABLE_ADDR = 40
FEETECH_TORQUE_OFF = 0
FEETECH_TORQUE_ON = 1
FEETECH_TORQUE_DAMPING = 2
FEETECH_TORQUE_CALIBRATE_CENTER = 128


@dataclass(frozen=True, kw_only=True)
class ElbowDampingLimits:
    """Caller-supplied, separately reviewed bounds and timing for elbow damping."""

    stationary_check_interval_s: float
    observation_duration_s: float
    sample_interval_s: float
    max_read_age_s: float
    release_timeout_s: float
    clean_release_timeout_s: float
    active_deadline_s: float
    max_elbow_travel_counts: int
    max_peer_drift_counts: int
    max_elbow_abs_load_raw: int
    max_elbow_abs_current_raw: int
    max_peer_abs_current_raw: int
    max_elbow_abs_velocity_raw: int
    allow_elbow_moving_flag: bool
    min_voltage_volts: float
    max_voltage_volts: float
    max_voltage_drop_volts: float
    max_temperature_c: int

    def validate(self) -> None:
        nonneg_ints = (
            ("max_elbow_travel_counts", self.max_elbow_travel_counts),
            ("max_peer_drift_counts", self.max_peer_drift_counts),
            ("max_elbow_abs_load_raw", self.max_elbow_abs_load_raw),
            ("max_elbow_abs_current_raw", self.max_elbow_abs_current_raw),
            ("max_peer_abs_current_raw", self.max_peer_abs_current_raw),
            ("max_elbow_abs_velocity_raw", self.max_elbow_abs_velocity_raw),
        )
        for name, value in nonneg_ints:
            if type(value) is not int or value < 0:
                raise PhysicalGatewayError(f"Elbow damping {name} must be a non-negative integer.")
        if type(self.max_temperature_c) is not int or self.max_temperature_c <= 0:
            raise PhysicalGatewayError("Elbow damping max_temperature_c must be a positive integer.")
        if type(self.allow_elbow_moving_flag) is not bool:
            raise PhysicalGatewayError("Elbow damping allow_elbow_moving_flag must be boolean.")
        floats = (
            ("stationary_check_interval_s", self.stationary_check_interval_s),
            ("observation_duration_s", self.observation_duration_s),
            ("sample_interval_s", self.sample_interval_s),
            ("max_read_age_s", self.max_read_age_s),
            ("release_timeout_s", self.release_timeout_s),
            ("clean_release_timeout_s", self.clean_release_timeout_s),
            ("active_deadline_s", self.active_deadline_s),
            ("min_voltage_volts", self.min_voltage_volts),
            ("max_voltage_volts", self.max_voltage_volts),
            ("max_voltage_drop_volts", self.max_voltage_drop_volts),
        )
        for name, value in floats:
            if type(value) not in (int, float) or not np.isfinite(value) or float(value) <= 0.0:
                raise PhysicalGatewayError(f"Elbow damping {name} must be finite and positive.")
        if float(self.max_read_age_s) > MAX_CONTROL_INTERVAL_SECONDS:
            raise PhysicalGatewayError(
                f"Elbow damping max_read_age_s may not exceed {MAX_CONTROL_INTERVAL_SECONDS} s."
            )
        if float(self.sample_interval_s) > min(
            float(self.observation_duration_s), float(self.max_read_age_s)
        ):
            raise PhysicalGatewayError(
                "Elbow damping sample_interval_s must not exceed observation_duration_s or max_read_age_s."
            )
        if float(self.active_deadline_s) <= float(self.observation_duration_s) + float(self.release_timeout_s):
            raise PhysicalGatewayError(
                "Elbow damping active_deadline_s must exceed observation_duration_s + release_timeout_s."
            )
        min_clean_trace_s = (
            DIGITAL_RELEASE_OBSERVATION_SAMPLES * DIGITAL_RELEASE_SAMPLE_INTERVAL_SECONDS
        )
        if float(self.clean_release_timeout_s) <= min_clean_trace_s:
            raise PhysicalGatewayError(
                f"Elbow damping clean_release_timeout_s must exceed {min_clean_trace_s:.3f} s."
            )
        if float(self.min_voltage_volts) >= float(self.max_voltage_volts):
            raise PhysicalGatewayError("Elbow damping min_voltage_volts must be below max_voltage_volts.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stationary_check_interval_s": float(self.stationary_check_interval_s),
            "observation_duration_s": float(self.observation_duration_s),
            "sample_interval_s": float(self.sample_interval_s),
            "max_read_age_s": float(self.max_read_age_s),
            "release_timeout_s": float(self.release_timeout_s),
            "clean_release_timeout_s": float(self.clean_release_timeout_s),
            "active_deadline_s": float(self.active_deadline_s),
            "max_elbow_travel_counts": self.max_elbow_travel_counts,
            "max_peer_drift_counts": self.max_peer_drift_counts,
            "max_elbow_abs_load_raw": self.max_elbow_abs_load_raw,
            "max_elbow_abs_current_raw": self.max_elbow_abs_current_raw,
            "max_peer_abs_current_raw": self.max_peer_abs_current_raw,
            "max_elbow_abs_velocity_raw": self.max_elbow_abs_velocity_raw,
            "allow_elbow_moving_flag": self.allow_elbow_moving_flag,
            "min_voltage_volts": float(self.min_voltage_volts),
            "max_voltage_volts": float(self.max_voltage_volts),
            "max_voltage_drop_volts": float(self.max_voltage_drop_volts),
            "max_temperature_c": self.max_temperature_c,
        }


def elbow_damping_frame_allowed(
    frame: Any,
    *,
    servo_id: int = ELBOW_DAMPING_SERVO_ID,
    allow_damping_write: bool = False,
) -> bool:
    """Transport allowlist for elbow-only damping observation.

    Allows valid-checksum PING/READ/SYNC_READ, unicast Torque_Enable=0 / Lock=0,
    group SYNC_WRITE Torque_Enable=0 only, and—only while allow_damping_write is
    True—unicast Torque_Enable=2 (damping) to the elbow servo. Refuses values 1
    and 128, Goal_Position, Torque_Limit, peer enables, and all other writes.
    """
    if type(servo_id) is not int or not 1 <= servo_id <= 253 or type(allow_damping_write) is not bool:
        return False
    try:
        raw = list(frame)
    except TypeError:
        return False
    if (
        len(raw) < 6
        or any(type(b) is not int or not 0 <= b <= 255 for b in raw)
        or raw[:2] != [255, 255]
        or len(raw) != raw[3] + 4
        or (sum(raw[2:]) & 255) != 255
    ):
        return False
    target, instruction, params = raw[2], raw[4], raw[5:-1]
    if instruction in (1, 2, 0x82):
        return True
    if instruction == 3:
        if target == 0xFE or len(params) != 2:
            return False
        address, value = params[0], params[1]
        if address in (FEETECH_TORQUE_ENABLE_ADDR, 55) and value == FEETECH_TORQUE_OFF:
            return True
        return (
            allow_damping_write
            and target == servo_id
            and address == FEETECH_TORQUE_ENABLE_ADDR
            and value == FEETECH_TORQUE_DAMPING
        )
    if instruction == 0x83 and target == 0xFE:
        if len(params) < 4 or params[0] != FEETECH_TORQUE_ENABLE_ADDR or params[1] != 1:
            return False
        body = params[2:]
        if len(body) % 2 != 0:
            return False
        seen_ids: set[int] = set()
        for idx in range(0, len(body), 2):
            motor_id, value = body[idx], body[idx + 1]
            if not 1 <= motor_id <= 253 or motor_id in seen_ids or value != FEETECH_TORQUE_OFF:
                return False
            seen_ids.add(motor_id)
        return True
    return False


@contextmanager
def _bounded_host_deadline(
    clock: Callable[[], float],
    deadline: float,
    *,
    label: str,
    timer_state: dict[str, Any],
):
    remaining = float(deadline) - float(clock())
    if not np.isfinite(remaining) or remaining <= 0.0:
        raise TimeoutError(f"{label} deadline already passed.")
    use_signal = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    )
    if not use_signal:
        yield
        return

    def _expired(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"{label} host deadline reached.")

    previous = signal.signal(signal.SIGALRM, _expired)
    timer_state["host_signal_timer_used"] = True
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
LIVE_ANCHOR_SETTLE_SAMPLES = 4
LIVE_ANCHOR_SETTLE_INTERVAL_SECONDS = 0.1
LIVE_ANCHOR_MAX_BODY_EXCURSION_DEG = 15.0
SETUP_ONLY_ELBOW_TRACKING_ERROR_LIMIT_DEG = (
    LIVE_ANCHOR_MAX_BODY_EXCURSION_DEG
)
LIVE_ANCHOR_MAX_GRIPPER_EXCURSION = 10.0
LIVE_ANCHOR_FINAL_BODY_DRIFT_DEG = 1.5
LIVE_ANCHOR_FINAL_GRIPPER_DRIFT = 3.0
LIVE_SETUP_ELBOW_ANCHOR_SNAP_LIMIT_DEG = 3.0


class PhysicalGatewayError(RuntimeError):
    """Expected fail-closed gateway error."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = details


def _live_setup_command_anchor(
    observed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    command = np.clip(observed, lower, upper)
    snap = command - observed
    disallowed = np.abs(snap) > 0.0
    disallowed[2] = False
    if np.any(disallowed) or abs(float(snap[2])) > LIVE_SETUP_ELBOW_ANCHOR_SNAP_LIMIT_DEG:
        raise PhysicalGatewayError(
            "Live setup anchor exceeds calibrated limits outside the bounded "
            "3 degree elbow-only analytical snap."
        )
    return command, snap


def action_vector(action: dict[str, float]) -> np.ndarray:
    return np.asarray(
        [float(action[f"{joint}.pos"]) for joint in ROBOT_JOINTS],
        dtype=np.float64,
    )


def _same_float64_bytes(left: np.ndarray, right: np.ndarray) -> bool:
    return np.asarray(left, dtype="<f8").tobytes() == np.asarray(
        right, dtype="<f8"
    ).tobytes()


def shortest_delta_degrees(current: float, start: float) -> float:
    return (current - start + 180.0) % 360.0 - 180.0


def bounded_relative_target(
    leader: np.ndarray,
    leader_start: np.ndarray,
    follower_start: np.ndarray,
    *,
    lower_limits: np.ndarray | None = None,
    upper_limits: np.ndarray | None = None,
    body_excursion_limit_degrees: float = BODY_EXCURSION_LIMIT_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    if (
        leader.shape != (6,)
        or leader_start.shape != (6,)
        or follower_start.shape != (6,)
    ):
        raise PhysicalGatewayError("SO-101 gateway requires exactly six joint values.")
    if not np.isfinite(body_excursion_limit_degrees) or not 0.0 < float(body_excursion_limit_degrees) <= 180.0:
        raise PhysicalGatewayError("Body excursion limit must be in (0, 180] degrees.")
    delta = leader - leader_start
    delta[4] = shortest_delta_degrees(float(leader[4]), float(leader_start[4]))
    delta[:4] = np.clip(
        delta[:4],
        -float(body_excursion_limit_degrees),
        float(body_excursion_limit_degrees),
    )
    delta[4] = np.clip(
        delta[4],
        -WRIST_ROLL_EXCURSION_LIMIT_DEG,
        WRIST_ROLL_EXCURSION_LIMIT_DEG,
    )
    delta[5] = np.clip(
        delta[5],
        -GRIPPER_EXCURSION_LIMIT,
        GRIPPER_EXCURSION_LIMIT,
    )
    target = follower_start + delta
    if lower_limits is not None or upper_limits is not None:
        if lower_limits is None or upper_limits is None:
            raise PhysicalGatewayError(
                "Both calibrated position-limit arrays are required."
            )
        if lower_limits.shape != (6,) or upper_limits.shape != (6,):
            raise PhysicalGatewayError(
                "Calibrated position limits require six joint values."
            )
        target = np.clip(target, lower_limits, upper_limits)
        delta = target - follower_start
    return target, delta


def slew_limited_target(
    requested: np.ndarray,
    previous_command: np.ndarray,
    previous_actual: np.ndarray,
    dt_seconds: float,
    *,
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    elbow_tracking_error_limit_degrees: float = BODY_TRACKING_ERROR_LIMIT_DEG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance toward the full target without building an unsafe error backlog.

    The speed limit is based on elapsed time and the last command, rather than
    repeatedly clipping the target against the measured pose. A separate
    command-to-actual bound leaves enough shoulder-lift error to overcome its
    load while preventing a stalled joint from accumulating an arbitrary jump.
    """

    for values, name in (
        (requested, "requested target"),
        (previous_command, "previous command"),
        (previous_actual, "previous actual position"),
        (lower_limits, "lower limits"),
        (upper_limits, "upper limits"),
    ):
        _finite(values, name)
    if not np.isfinite(dt_seconds) or dt_seconds < 0.0:
        raise PhysicalGatewayError("Control interval must be finite and non-negative.")

    rate_limits = np.asarray(
        [
            BODY_COMMAND_RATE_LIMIT_DEG_S,
            BODY_COMMAND_RATE_LIMIT_DEG_S,
            BODY_COMMAND_RATE_LIMIT_DEG_S,
            BODY_COMMAND_RATE_LIMIT_DEG_S,
            WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S,
            GRIPPER_COMMAND_RATE_LIMIT_S,
        ],
        dtype=np.float64,
    )
    tracking_limits = np.asarray(
        [
            BODY_TRACKING_ERROR_LIMIT_DEG,
            SHOULDER_LIFT_TRACKING_ERROR_LIMIT_DEG,
            elbow_tracking_error_limit_degrees,
            BODY_TRACKING_ERROR_LIMIT_DEG,
            WRIST_ROLL_TRACKING_ERROR_LIMIT_DEG,
            GRIPPER_TRACKING_ERROR_LIMIT,
        ],
        dtype=np.float64,
    )
    bounded_dt = min(dt_seconds, MAX_CONTROL_INTERVAL_SECONDS)
    requested_delta = requested - previous_command
    requested_delta[4] = shortest_delta_degrees(
        float(requested[4]),
        float(previous_command[4]),
    )
    rate_limited_delta = np.clip(
        requested_delta,
        -rate_limits * bounded_dt,
        rate_limits * bounded_dt,
    )
    rate_limited = previous_command + rate_limited_delta

    tracking_delta = rate_limited - previous_actual
    tracking_delta[4] = shortest_delta_degrees(
        float(rate_limited[4]),
        float(previous_actual[4]),
    )
    bounded_tracking_delta = np.clip(
        tracking_delta,
        -tracking_limits,
        tracking_limits,
    )
    command = np.clip(
        previous_actual + bounded_tracking_delta,
        lower_limits,
        upper_limits,
    )
    return command, rate_limits, tracking_limits


def paired_pose_registration_report(
    leader: np.ndarray,
    follower: np.ndarray,
) -> dict[str, Any]:
    _finite(leader, "leader position")
    _finite(follower, "follower position")
    delta = leader - follower
    delta[4] = shortest_delta_degrees(float(leader[4]), float(follower[4]))
    maximum_body = float(np.max(np.abs(delta[:5])))
    gripper_error = float(abs(delta[5]))
    return {
        "paired_pose_registration_ready": (
            maximum_body <= BODY_REGISTRATION_OFFSET_LIMIT_DEG
            and gripper_error <= GRIPPER_REGISTRATION_OFFSET_LIMIT
        ),
        "calibration_offset_leader_minus_follower": delta.tolist(),
        "maximum_body_calibration_offset_degrees": maximum_body,
        "gripper_calibration_offset": gripper_error,
        "body_registration_offset_limit_degrees": BODY_REGISTRATION_OFFSET_LIMIT_DEG,
        "gripper_registration_offset_limit": GRIPPER_REGISTRATION_OFFSET_LIMIT,
    }


def _pose_diagnostics(
    stage: str,
    *,
    leader: np.ndarray | None = None,
    follower: np.ndarray | None = None,
    **extra: Any,
) -> dict[str, Any]:
    details: dict[str, Any] = {"stage": stage, **extra}
    if leader is not None:
        details["leader_degrees"] = leader.tolist()
    if follower is not None:
        details["follower_degrees"] = follower.tolist()
    if leader is not None and follower is not None:
        details.update(paired_pose_registration_report(leader, follower))
    return details


def _position_dict(values: np.ndarray) -> dict[str, float]:
    return {
        f"{joint}.pos": float(value)
        for joint, value in zip(ROBOT_JOINTS, values, strict=True)
    }


def _finite(values: np.ndarray, name: str) -> None:
    if values.shape != (6,) or not np.all(np.isfinite(values)):
        raise PhysicalGatewayError(f"Invalid six-joint {name} from the motor bus.")


@dataclass(frozen=True)
class GatewayIdentity:
    leader_port: str
    follower_port: str
    leader_calibration_sha256: str
    follower_calibration_sha256: str


DeviceFactory = Callable[[GatewayIdentity], tuple[Any, Any]]
SleepFunction = Callable[[float], None]


def _lerobot_devices(identity: GatewayIdentity) -> tuple[Any, Any]:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    leader = SO101Leader(
        SO101LeaderConfig(
            port=identity.leader_port,
            id="so101_leader",
            use_degrees=True,
        )
    )
    follower = SO101Follower(
        SO101FollowerConfig(
            port=identity.follower_port,
            id=SO101_FOLLOWER_ID,
            use_degrees=True,
            # The gateway owns rate and tracking-error bounds. LeRobot's
            # present-position clamp can permanently strand a loaded joint.
            max_relative_target=None,
            disable_torque_on_disconnect=True,
        )
    )
    return leader, follower


@dataclass
class _RetainedStart:
    """Verified hold through the first departure from the program origin."""

    goals: dict[str, int]
    origin_goals: dict[str, int]
    check_loaded: Callable[[np.ndarray, dict], None]
    observed_at: float
    pending: bool = False
    read_started: float | None = None


class SO101PhysicalGateway:
    """Torque-owning gateway for one identified leader/follower pair."""

    def __init__(
        self,
        identity: GatewayIdentity,
        *,
        device_factory: DeviceFactory = _lerobot_devices,
        sleep: SleepFunction = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        configure_devices: bool = True,
        current_telemetry_hz: float = CURRENT_TELEMETRY_HZ,
        require_initial_follower_torque_off: bool = False,
        exclusive_bus: bool = False,
        torque_enable_spacing_seconds: float = 0.0,
        torque_enable_order: tuple[str, ...] | None = None,
        verify_arm_goal_readback: bool = False,
        position_write_mode: str = "sync",
        gravity_lag_model: GravityLagModel | None = None,
        compensate_gravity_lag: bool = False,
        body_excursion_limit_degrees: float = BODY_EXCURSION_LIMIT_DEG,
        immediate_group_enable_after_goal: bool = False,
    ):
        if identity.leader_port == identity.follower_port:
            raise PhysicalGatewayError("Leader and follower must use distinct buses.")
        if compensate_gravity_lag and gravity_lag_model is None:
            raise PhysicalGatewayError(
                "Gravity compensation requires a gravity-lag model."
            )
        if (
            gravity_lag_model is not None
            and gravity_lag_model.maximum_lead_degrees > GRAVITY_LAG_MAXIMUM_LEAD_DEG
        ):
            raise PhysicalGatewayError(
                "Gravity-lag lead cap must not exceed "
                f"{GRAVITY_LAG_MAXIMUM_LEAD_DEG:.1f} degrees, clear of the "
                "tracking-error limit."
            )
        # An injected model reports a counterfactual only; the watchdog
        # always evaluates measured tracking error. The separate, default-off
        # compensation experiment applies only to precompiled targets, never
        # leader targets or zero-displacement holds.
        self.gravity_lag_model = gravity_lag_model
        self.compensate_gravity_lag = bool(compensate_gravity_lag)
        self.gravity_lag_compensator: GravityLagCompensator | None = None
        self.identity = identity
        self.leader, self.follower = device_factory(identity)
        self.sleep = sleep
        self.clock = clock
        self.configure_devices = configure_devices
        self.exclusive_bus = exclusive_bus
        self.bus_pair_owned = False
        self.require_initial_follower_torque_off = (
            require_initial_follower_torque_off
        )
        if (
            not np.isfinite(torque_enable_spacing_seconds)
            or not 0.0 <= torque_enable_spacing_seconds <= 0.5
        ):
            raise PhysicalGatewayError("Torque-enable spacing must be between zero and 0.5 seconds.")
        self.torque_enable_spacing_seconds = float(torque_enable_spacing_seconds)
        self.verify_arm_goal_readback = bool(verify_arm_goal_readback)
        self.immediate_group_enable_after_goal = bool(immediate_group_enable_after_goal)
        if not np.isfinite(body_excursion_limit_degrees) or not 0.0 < float(body_excursion_limit_degrees) <= 180.0:
            raise PhysicalGatewayError("Body excursion limit must be in (0, 180] degrees.")
        self.body_excursion_limit_degrees = float(body_excursion_limit_degrees)
        self.arm_goal_readback: dict[str, Any] | None = None
        if position_write_mode not in {"sync", "acknowledged_unicast"}:
            raise PhysicalGatewayError("Unknown follower position-write mode.")
        self.position_write_mode = position_write_mode
        self.torque_enable_order = (
            tuple(ROBOT_JOINTS) if torque_enable_order is None else tuple(torque_enable_order)
        )
        if (
            len(self.torque_enable_order) != len(ROBOT_JOINTS)
            or set(self.torque_enable_order) != set(ROBOT_JOINTS)
        ):
            raise PhysicalGatewayError("Torque-enable order must contain each follower joint exactly once.")
        if torque_enable_order is not None and self.torque_enable_spacing_seconds == 0.0:
            raise PhysicalGatewayError("A custom activation order requires staggered activation.")
        if current_telemetry_hz < 0.0:
            raise PhysicalGatewayError("Current telemetry rate cannot be negative.")
        self.current_telemetry_hz = float(current_telemetry_hz)
        self.leader_start: np.ndarray | None = None
        self.follower_start: np.ndarray | None = None
        self.lower_limits = np.asarray([-180.0] * 5 + [0.0], dtype=np.float64)
        self.upper_limits = np.asarray([180.0] * 5 + [100.0], dtype=np.float64)
        self.previous_actual: np.ndarray | None = None
        self.previous_command: np.ndarray | None = None
        self.previous_elapsed_seconds = 0.0
        self.previous_time: float | None = None
        self.consecutive_rate_limited = 0
        self.consecutive_stall_samples = np.zeros(6, dtype=np.int64)
        self.stall_started_at = np.full(6, np.nan, dtype=np.float64)
        self.stall_anchor_actual = np.zeros(6, dtype=np.float64)
        self.stall_command_direction = np.zeros(6, dtype=np.float64)
        self.current_telemetry: dict[str, float] | None = None
        self.current_telemetry_elapsed: float | None = None
        self.current_telemetry_read_started_monotonic: float | None = None
        self.current_telemetry_read_completed_monotonic: float | None = None
        self.current_telemetry_missed_samples = 0
        self.current_telemetry_stale = False
        self.bus_read_retries_total = 0
        self.torque_enabled = False
        # Observed STS3215 firmware may enable torque on a Goal_Position write.
        # Keep uncertain/partial activation separate from a fully armed chain.
        self._default_command_guard = lambda: None
        self.command_guard = self._default_command_guard
        self.sync_route = None
        self.sync_route_anchor = None
        self.goal_write_may_have_armed = False
        self._digital_startup_passive = False
        self._retained_start: _RetainedStart | None = None
        self._elbow_damping_attempted = False
        self.connected = False
        self.zero_displacement_arm_target: np.ndarray | None = None
        self.live_anchored_setup_only = False

    def _restart_gravity_compensation(self) -> None:
        """Begin each armed session with no lead; it builds only as joints lift.

        Travel is measured from the command the session starts at.
        """
        self.gravity_lag_compensator = (
            self.gravity_lag_model.compensator(self.previous_command)
            if self.compensate_gravity_lag and self.gravity_lag_model is not None
            else None
        )

    @staticmethod
    def _gravity_lag(evaluate: Callable[[], np.ndarray]) -> np.ndarray:
        """Evaluate the model, turning its failure into a gateway fault."""
        try:
            return evaluate()
        except Exception as error:
            raise PhysicalGatewayError(
                "Gravity-lag model could not evaluate this pose; the caller "
                "must release torque."
            ) from error

    def _gravity_lag_settings(self) -> dict[str, Any]:
        model = self.gravity_lag_model
        return {
            "gravity_lag_stall_allowance": False,
            "gravity_lag_stall_shadow": model is not None,
            "gravity_lag_compensation": self.compensate_gravity_lag,
            "gravity_lag_model_id": None if model is None else model.model_id,
            "gravity_lag_config_sha256": (
                None if model is None else model.config_sha256
            ),
        }

    def _calibrated_position_limits(self) -> tuple[np.ndarray, np.ndarray]:
        calibration = getattr(self.follower, "calibration", None)
        if not calibration:
            return self.lower_limits.copy(), self.upper_limits.copy()
        lower: list[float] = []
        upper: list[float] = []
        for joint in ROBOT_JOINTS:
            if joint == "gripper":
                lower.append(0.0)
                upper.append(100.0)
                continue
            entry = calibration[joint]
            range_min = float(
                entry["range_min"] if isinstance(entry, dict) else entry.range_min
            )
            range_max = float(
                entry["range_max"] if isinstance(entry, dict) else entry.range_max
            )
            midpoint = (range_min + range_max) / 2.0
            lower.append((range_min - midpoint) * 360.0 / 4095.0)
            upper.append((range_max - midpoint) * 360.0 / 4095.0)
        return np.asarray(lower), np.asarray(upper)

    def _enable_follower_torque(self) -> None:
        """Optionally stagger activation, retaining acknowledgements and readback."""
        if self.torque_enable_spacing_seconds == 0.0:
            self.follower.bus.enable_torque(num_retry=BUS_READ_RETRIES)
            return
        try:
            for joint in self.torque_enable_order:
                self.follower.bus.enable_torque(motors=joint, num_retry=BUS_READ_RETRIES)
                self.sleep(self.torque_enable_spacing_seconds)
                torque = self.follower.bus.read(
                    "Torque_Enable", joint, normalize=False, num_retry=BUS_READ_RETRIES
                )
                status = self.follower.bus.read(
                    "Status", joint, normalize=False, num_retry=BUS_READ_RETRIES
                )
                if int(torque) != 1 or int(status) != 0:
                    raise PhysicalGatewayError(
                        f"Staggered activation failed readback for {joint}: "
                        f"torque={torque}, status={status}."
                    )
        except Exception:
            # A partially armed chain must be released before propagating failure.
            try:
                self.close()
            except Exception:
                pass  # caller still performs and records its final shutdown attempt
            raise

    def _send_follower_action(
        self, action: dict[str, float], *, observed_at: float | None = None,
    ) -> dict[str, float]:
        target = None
        if self.sync_route is not None:
            target = self.encoded_goal(action_vector(action))
            self.sync_route.check(self.sync_route_anchor, target, self.command_guard)
        self.command_guard()
        # Route evaluation and the guard can both block. Check the original
        # observation at dispatch, before changing the anchor or sending a goal.
        if observed_at is not None and not (
            0.0 <= self.clock() - observed_at <= MAX_CONTROL_INTERVAL_SECONDS
        ):
            raise PhysicalGatewayError("Stale or invalid observation at follower goal dispatch.")
        hold = self._retained_start
        if hold is not None:
            if not hold.pending or hold.read_started is None:
                raise PhysicalGatewayError("Missing retained hold verification before dispatch.")
            dispatch = self.clock()
            self._check_startup_timing(hold.read_started, dispatch, "retained hold dispatch")
            self._check_startup_timing(hold.observed_at, dispatch, "retained hold interval")
            hold.read_started = None
            self.arm_goal_readback["handoff"]["dispatch"] = dispatch
        if target is not None:
            self.sync_route_anchor = target.copy()
        self.goal_write_may_have_armed = True
        if self.position_write_mode == "sync":
            return self.follower.send_action(action)
        # Diagnostic transport: same absolute targets, acknowledged separately.
        # A failed write aborts the sequence; subsequent joints are not sent.
        for joint in ROBOT_JOINTS:
            self.follower.bus.write(
                "Goal_Position", joint, action[f"{joint}.pos"],
                normalize=True, num_retry=0,
            )
        return dict(action)

    def _connect_torque_off(self, *, passive: bool = False) -> None:
        self._digital_startup_passive = passive
        try:
            if self.exclusive_bus:
                import fcntl
                import termios
                # An in-process digital leader has no serial port to own or read.
                for device in (self.leader, self.follower):
                    device.bus.connect()
                    if not getattr(device.bus, "in_process_command_source", False):
                        fcntl.ioctl(device.bus.port_handler.ser.fileno(), termios.TIOCEXCL)
                for label, device in (("leader", self.leader), ("follower", self.follower)):
                    if not device.is_calibrated:
                        raise PhysicalGatewayError(f"{label.capitalize()} bus does not match its saved calibration.")
                    if getattr(device.bus, "in_process_command_source", False):
                        continue
                    torque = (
                        self._checked_torque_bank({})
                        if passive
                        else device.bus.sync_read("Torque_Enable", normalize=False, num_retry=BUS_READ_RETRIES)
                    )
                    if set(torque) != set(ROBOT_JOINTS) or any(torque.values()):
                        raise PhysicalGatewayError(f"{label.capitalize()} is already powered under torque or its readback is incomplete.")
                self.bus_pair_owned = True
            else:
                self.leader.bus.connect()
                self.leader.bus.disable_torque(num_retry=BUS_READ_RETRIES)
                self.follower.bus.connect()
            if self.require_initial_follower_torque_off and not passive:
                torque = self.follower.bus.sync_read(
                    "Torque_Enable",
                    normalize=False,
                    num_retry=BUS_READ_RETRIES,
                )
                if any(int(value) != 0 for value in torque.values()):
                    raise PhysicalGatewayError(
                        "Follower torque must already be off before excitation preflight."
                    )
            if not passive:
                self.follower.bus.disable_torque(num_retry=BUS_READ_RETRIES)
            self.goal_write_may_have_armed = False
            self.connected = True
            if not self.leader.is_calibrated:
                raise PhysicalGatewayError(
                    "Leader calibration does not match the connected arm."
                )
            if not self.follower.is_calibrated:
                raise PhysicalGatewayError(
                    "Follower calibration does not match the connected arm."
                )
            if self.configure_devices:
                self.leader.configure()
                self.leader.bus.disable_torque(num_retry=BUS_READ_RETRIES)
                self.follower.configure()
                self.follower.bus.disable_torque(num_retry=BUS_READ_RETRIES)
            else:
                operating_modes = (
                    self._checked_startup_raw_bank({}, "Operating_Mode")
                    if passive
                    else self.follower.bus.sync_read(
                        "Operating_Mode", normalize=False, num_retry=BUS_READ_RETRIES
                    )
                )
                if any(int(value) != 0 for value in operating_modes.values()):
                    raise PhysicalGatewayError(
                        "Follower replay requires every motor to remain in position mode."
                    )
            self.lower_limits, self.upper_limits = self._calibrated_position_limits()
        except Exception:
            self.close()
            raise

    def open(
        self,
        *,
        enable_motion: bool,
        paired_pose_confirmed: bool = False,
        setup_command_anchor_degrees: np.ndarray | None = None,
    ) -> dict[str, Any]:
        self._connect_torque_off()
        # Startup pose reads are motion-critical too.  Route them through the
        # same bounded retry path used during sampling instead of allowing one
        # missed status packet to abort an otherwise healthy replay.
        leader = self._motion_read("initial leader position", self.leader.get_action)
        follower = self._motion_read(
            "initial follower position", self.follower.get_observation
        )
        self.leader_start = leader
        self.follower_start = follower
        self.previous_actual = follower.copy()
        self.previous_command = follower.copy()
        self.previous_elapsed_seconds = 0.0
        self.previous_time = self.clock()
        self._restart_gravity_compensation()
        registration = paired_pose_registration_report(leader, follower)

        current = self._read_optional("Present_Current")
        torque = self._read_optional("Torque_Enable")
        if torque is not None and any(float(value) != 0.0 for value in torque.values()):
            raise PhysicalGatewayError("Follower torque was not off during preflight.")

        if enable_motion:
            if not paired_pose_confirmed:
                raise PhysicalGatewayError(
                    "Confirm that the arms share the same physical pose before registration."
                )
            if not registration["paired_pose_registration_ready"]:
                raise PhysicalGatewayError(
                    "Paired-pose registration is outside the calibration-offset guard: "
                    f"maximum body offset is "
                    f"{registration['maximum_body_calibration_offset_degrees']:.1f}° "
                    f"(limit {BODY_REGISTRATION_OFFSET_LIMIT_DEG:.1f}°).",
                    details=_pose_diagnostics(
                        "initial_paired_pose_registration",
                        leader=leader,
                        follower=follower,
                    ),
                )
            hold_target = follower.copy()
            if setup_command_anchor_degrees is not None:
                hold_target = np.asarray(
                    setup_command_anchor_degrees, dtype=np.float64
                )
            if (
                hold_target.shape != (6,)
                or not np.all(np.isfinite(hold_target))
                or not np.all(
                    (hold_target >= self.lower_limits) & (hold_target <= self.upper_limits)
                )
            ):
                if setup_command_anchor_degrees is not None:
                    raise PhysicalGatewayError("Reviewed setup command anchor is invalid or out of range.")
                raise PhysicalGatewayError("Observed follower hold is outside the calibrated powered range.")
            # A goal write itself may activate STS3215 torque. Normal execution
            # therefore starts with the observed follower pose. Explicit
            # setup-recovery execution instead uses its separately reviewed,
            # in-range clipped anchor before torque enable.
            self.zero_displacement_arm_target = hold_target.copy()
            self._send_follower_action(_position_dict(hold_target))
            if self.verify_arm_goal_readback:
                goals = self.follower.bus.sync_read(
                    "Goal_Position", normalize=True, num_retry=BUS_READ_RETRIES
                )
                goal_vector = np.asarray([float(goals[joint]) for joint in ROBOT_JOINTS])
                delta = goal_vector - hold_target
                delta[4] = shortest_delta_degrees(float(goal_vector[4]), float(hold_target[4]))
                self.arm_goal_readback = {
                    "requested": hold_target.tolist(), "readback": goal_vector.tolist(),
                    "residual": delta.tolist(),
                }
                if not np.all(np.isfinite(goal_vector)) or np.any(np.abs(delta) > 0.2):
                    raise PhysicalGatewayError(
                        "Hold goal did not match motor readback before activation.",
                        details=self.arm_goal_readback,
                    )
            self._enable_follower_torque()
            self.torque_enabled = True
            if setup_command_anchor_degrees is not None:
                self._send_follower_action(_position_dict(hold_target))
            self.sleep(
                0.35
                if setup_command_anchor_degrees is not None
                else HOLD_SETTLE_SECONDS
            )
            actual = self._motion_read(
                "post-hold follower position", self.follower.get_observation
            )
            registered_leader = self._motion_read(
                "registered leader position", self.leader.get_action
            )
            registration = paired_pose_registration_report(registered_leader, actual)
            if not registration["paired_pose_registration_ready"]:
                self.follower.bus.disable_torque(num_retry=BUS_READ_RETRIES)
                self.torque_enabled = False
                raise PhysicalGatewayError(
                    "The paired pose changed before registration completed; torque released.",
                    details=_pose_diagnostics(
                        "post_hold_paired_pose_registration",
                        leader=registered_leader,
                        follower=actual,
                    ),
                )
            hold_residual = hold_target - actual
            hold_residual[4] = shortest_delta_degrees(
                float(follower[4]),
                float(actual[4]),
            )
            maximum_hold_residual = float(np.max(np.abs(hold_residual[:5])))
            gripper_hold_residual = float(abs(hold_residual[5]))
            if (
                maximum_hold_residual > POST_HOLD_BODY_TOLERANCE_DEG
                or gripper_hold_residual > POST_HOLD_GRIPPER_TOLERANCE
            ):
                self.follower.bus.disable_torque(num_retry=BUS_READ_RETRIES)
                self.torque_enabled = False
                raise PhysicalGatewayError(
                    "Follower moved while establishing the paired-pose hold; "
                    f"maximum residual {maximum_hold_residual:.1f}°. Torque released.",
                    details=_pose_diagnostics(
                        "post_hold_follower_drift",
                        leader=registered_leader,
                        follower=actual,
                        follower_hold_start_degrees=hold_target.tolist(),
                        follower_hold_residual_degrees=hold_residual.tolist(),
                    ),
                )
            self.leader_start = registered_leader
            self.follower_start = actual
            self.previous_actual = actual.copy()
            self.previous_command = actual.copy()
            self.previous_elapsed_seconds = 0.0
            self.previous_time = self.clock()
            self.stall_anchor_actual = actual.copy()
            self.stall_started_at[:] = np.nan
            self.stall_command_direction[:] = 0.0
            registration_state = {
                "paired_pose_registered_before_recording": True,
                "start_alignment_motion_commanded": False,
                "leader_registration_degrees": registered_leader.tolist(),
                "follower_registration_degrees": actual.tolist(),
                "leader_to_follower_zero_offset_degrees": (
                    actual - registered_leader
                ).tolist(),
                "maximum_post_hold_body_error_degrees": maximum_hold_residual,
                "post_hold_gripper_error": gripper_hold_residual,
            }
        else:
            registration_state = {
                "paired_pose_registered_before_recording": False,
                "start_alignment_motion_commanded": False,
            }

        return {
            "schema_version": GATEWAY_SCHEMA,
            "control_mode": "relative_time_slew_bounded_tracking",
            "leader_port": self.identity.leader_port,
            "follower_port": self.identity.follower_port,
            "leader_calibration_sha256": self.identity.leader_calibration_sha256,
            "follower_calibration_sha256": self.identity.follower_calibration_sha256,
            "leader_start_degrees": leader.tolist(),
            "follower_start_degrees": follower.tolist(),
            "current_raw": current,
            "body_excursion_limit_degrees": BODY_EXCURSION_LIMIT_DEG,
            "wrist_roll_excursion_limit_degrees": WRIST_ROLL_EXCURSION_LIMIT_DEG,
            "gripper_excursion_limit": GRIPPER_EXCURSION_LIMIT,
            "body_command_rate_limit_degrees_s": BODY_COMMAND_RATE_LIMIT_DEG_S,
            "wrist_roll_command_rate_limit_degrees_s": WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S,
            "gripper_command_rate_limit_s": GRIPPER_COMMAND_RATE_LIMIT_S,
            "body_tracking_error_limit_degrees": BODY_TRACKING_ERROR_LIMIT_DEG,
            "shoulder_lift_tracking_error_limit_degrees": (
                SHOULDER_LIFT_TRACKING_ERROR_LIMIT_DEG
            ),
            "wrist_roll_tracking_error_limit_degrees": (
                WRIST_ROLL_TRACKING_ERROR_LIMIT_DEG
            ),
            "gripper_tracking_error_limit": GRIPPER_TRACKING_ERROR_LIMIT,
            "maximum_consecutive_stall_samples": MAX_CONSECUTIVE_STALL_SAMPLES,
            "stall_timeout_seconds": STALL_TIMEOUT_SECONDS,
            "follower_calibrated_minimum": self.lower_limits.tolist(),
            "follower_calibrated_maximum": self.upper_limits.tolist(),
            "physical_follower_torque_enabled": self.torque_enabled,
            "device_configuration_rewritten": self.configure_devices,
            "torque_enable_spacing_seconds": self.torque_enable_spacing_seconds,
            "torque_enable_order": list(self.torque_enable_order),
            "arm_goal_readback": self.arm_goal_readback,
            "position_write_mode": self.position_write_mode,
            **self._gravity_lag_settings(),
            **registration,
            **registration_state,
        }

    def open_live_anchored_setup(self) -> dict[str, Any]:
        """Arm once and rebase setup motion to the settled torque-on pose.

        This is deliberately distinct from paired-pose or exact-replay
        registration.  It accepts a bounded gravity-induced settle, follows
        that settle with zero-displacement goals, and exposes the final live
        pose as the only admissible start for a subsequently previewed
        setup-only trajectory.
        """

        self._connect_torque_off()
        initial = self._motion_read(
            "live-anchor torque-off follower position",
            self.follower.get_observation,
        )
        initial_command_anchor, initial_anchor_snap = _live_setup_command_anchor(
            initial,
            self.lower_limits,
            self.upper_limits,
        )
        torque = self._read_optional("Torque_Enable")
        if torque is not None and any(float(value) != 0.0 for value in torque.values()):
            raise PhysicalGatewayError(
                "Follower torque was not off before live-anchor setup."
            )

        self._send_follower_action(_position_dict(initial_command_anchor))
        self._enable_follower_torque()
        self.torque_enabled = True
        settled_samples: list[np.ndarray] = []
        current_samples: list[dict[str, float] | None] = []
        for index in range(LIVE_ANCHOR_SETTLE_SAMPLES):
            self.sleep(LIVE_ANCHOR_SETTLE_INTERVAL_SECONDS)
            actual = self._motion_read(
                f"live-anchor settle position {index + 1}",
                self.follower.get_observation,
            )
            excursion = actual - initial
            excursion[4] = shortest_delta_degrees(
                float(actual[4]),
                float(initial[4]),
            )
            if (
                float(np.max(np.abs(excursion[:5])))
                > LIVE_ANCHOR_MAX_BODY_EXCURSION_DEG
                or abs(float(excursion[5])) > LIVE_ANCHOR_MAX_GRIPPER_EXCURSION
            ):
                raise PhysicalGatewayError(
                    "Follower exceeded the bounded passive live-anchor settle.",
                    details=_pose_diagnostics(
                        "live_anchor_settle_excursion",
                        follower=actual,
                        torque_off_start_degrees=initial.tolist(),
                        settle_excursion_degrees=excursion.tolist(),
                    ),
                )
            # Follow only the observed settle. No route target exists yet.
            self._send_follower_action(_position_dict(actual))
            settled_samples.append(actual)
            current_samples.append(self._read_optional("Present_Current"))

        settled = settled_samples[-1]
        final_drift = settled - settled_samples[-2]
        final_drift[4] = shortest_delta_degrees(
            float(settled[4]),
            float(settled_samples[-2][4]),
        )
        if (
            float(np.max(np.abs(final_drift[:5])))
            > LIVE_ANCHOR_FINAL_BODY_DRIFT_DEG
            or abs(float(final_drift[5])) > LIVE_ANCHOR_FINAL_GRIPPER_DRIFT
        ):
            raise PhysicalGatewayError(
                "Follower did not settle to a stable live torque-on anchor.",
                details=_pose_diagnostics(
                    "live_anchor_unstable",
                    follower=settled,
                    final_settle_drift_degrees=final_drift.tolist(),
                    settle_samples_degrees=[
                        sample.tolist() for sample in settled_samples
                    ],
                ),
            )

        settled_command_anchor, settled_anchor_snap = _live_setup_command_anchor(
            settled,
            self.lower_limits,
            self.upper_limits,
        )
        self.zero_displacement_arm_target = settled_command_anchor.copy()
        self.leader_start = settled.copy()
        self.follower_start = settled.copy()
        self.previous_actual = settled.copy()
        self.previous_command = settled_command_anchor.copy()
        self.previous_elapsed_seconds = 0.0
        self.previous_time = self.clock()
        self._restart_gravity_compensation()
        self.stall_anchor_actual = settled.copy()
        self.stall_started_at[:] = np.nan
        self.stall_command_direction[:] = 0.0
        self.consecutive_stall_samples[:] = 0
        self.live_anchored_setup_only = True
        settle_excursion = settled - initial
        settle_excursion[4] = shortest_delta_degrees(
            float(settled[4]),
            float(initial[4]),
        )
        return {
            "schema_version": GATEWAY_SCHEMA,
            "control_mode": "live_anchored_setup_only",
            **self._gravity_lag_settings(),
            "follower_port": self.identity.follower_port,
            "follower_calibration_sha256": (
                self.identity.follower_calibration_sha256
            ),
            "follower_calibrated_minimum": self.lower_limits.tolist(),
            "follower_calibrated_maximum": self.upper_limits.tolist(),
            "torque_off_start_degrees": initial.tolist(),
            "settle_samples_degrees": [
                sample.tolist() for sample in settled_samples
            ],
            "settled_torque_on_anchor_degrees": settled.tolist(),
            "setup_command_anchor_degrees": settled_command_anchor.tolist(),
            "setup_anchor_snap_delta_degrees": settled_anchor_snap.tolist(),
            "setup_anchor_snap_limit_degrees": (
                LIVE_SETUP_ELBOW_ANCHOR_SNAP_LIMIT_DEG
            ),
            "torque_off_setup_command_anchor_degrees": (
                initial_command_anchor.tolist()
            ),
            "torque_off_anchor_snap_delta_degrees": (
                initial_anchor_snap.tolist()
            ),
            "settle_excursion_degrees": settle_excursion.tolist(),
            "final_settle_drift_degrees": final_drift.tolist(),
            "available_motor_current_raw": current_samples,
            "settle_sample_count": LIVE_ANCHOR_SETTLE_SAMPLES,
            "settle_interval_seconds": LIVE_ANCHOR_SETTLE_INTERVAL_SECONDS,
            "maximum_body_settle_excursion_degrees": (
                LIVE_ANCHOR_MAX_BODY_EXCURSION_DEG
            ),
            "maximum_gripper_settle_excursion": (
                LIVE_ANCHOR_MAX_GRIPPER_EXCURSION
            ),
            "route_target_known_during_settle": False,
            "physical_motion_commanded_during_settle": False,
            "passive_settle_observed": bool(
                np.max(np.abs(settle_excursion[:5])) > 0.25
                or abs(float(settle_excursion[5])) > 0.5
            ),
            "physical_follower_torque_enabled": True,
            "setup_only": True,
            "evaluator_admission": False,
        }

    def _read_optional(self, register: str) -> dict[str, float] | None:
        try:
            return {
                name: float(value)
                for name, value in self.follower.bus.sync_read(
                    register,
                    num_retry=BUS_READ_RETRIES,
                ).items()
            }
        except (KeyError, NotImplementedError):
            return None

    def read_motor_diagnostic_block(self, joint: str) -> dict[str, Any]:
        """Read STS3215 feedback in one transaction, with no retries or writes.

        This is also allowed after a possibly activating goal write. It makes
        no torque-off claim. Host timestamps bound the transaction, not the
        servo's undocumented ADC sampling time. The caller must close on error.
        Register offsets and sign bits follow Feetech's SMS_STS feedback API.
        """
        if not self.connected or joint not in ROBOT_JOINTS:
            raise PhysicalGatewayError("Motor diagnostics require a connected gateway and known joint.")
        bus = self.follower.bus
        row = {"joint": joint, "servo_id": bus.motors[joint].id,
               "started_monotonic": self.clock()}
        try:
            data, result, error = bus.packet_handler.readTxRx(
                bus.port_handler, row["servo_id"], 56, 15,
            )
        except Exception as exc:
            row.update(completed_monotonic=self.clock(), error=str(exc))
            raise PhysicalGatewayError("Motor diagnostic transaction failed.", details=row) from exc
        row.update(completed_monotonic=self.clock(), data=list(data),
                   communication_result=result, packet_error=error)
        if result != 0 or error != 0 or len(data) != 15 or any(
            type(value) is not int or not 0 <= value <= 255 for value in data
        ):
            raise PhysicalGatewayError("Motor diagnostic reply is missing or invalid.", details=row)

        def signed_word(offset: int, sign_bit: int) -> int:
            value = data[offset] | (data[offset + 1] << 8)
            return -(value & ~(1 << sign_bit)) if value & (1 << sign_bit) else value

        row.update(position_raw=signed_word(0, 15), velocity_raw=signed_word(2, 15),
                   load_raw=signed_word(4, 10), voltage_raw=data[6],
                   voltage_volts=data[6] / 10.0, temperature_c=data[7],
                   async_write_flag=data[8], status=data[9], moving=data[10],
                   goal_feedback_raw=signed_word(11, 15), current_raw=signed_word(13, 15))
        return row

    def set_stopped_acceleration(self, joint: str, value: int) -> dict[str, Any]:
        """Change only a volatile acceleration byte on a verified stopped arm.

        The caller can use the returned previous value for restoration. A failed
        acknowledgement or readback aborts and closes this gateway, without
        retrying the setting write or sending a position target.
        """
        if (
            joint not in ROBOT_JOINTS or not self.connected
            or self.torque_enabled or self.goal_write_may_have_armed
            or type(value) is not int or not 0 <= value <= 254
        ):
            raise PhysicalGatewayError("Acceleration change requires a stopped session and byte 0..254.")
        bus = self.follower.bus
        try:
            for register in ("Torque_Enable", "Status", "Moving", "Operating_Mode"):
                values = bus.sync_read(register, normalize=False, num_retry=0)
                if set(values) != set(ROBOT_JOINTS) or any(v != 0 for v in values.values()):
                    raise PhysicalGatewayError(f"Acceleration change rejected {register} readback.")
            previous = bus.read("Acceleration", joint, normalize=False, num_retry=0)
            if not np.isfinite(previous) or previous != int(previous) or not 0 <= previous <= 254:
                raise PhysicalGatewayError("Invalid previous acceleration value.")
            if previous != value:
                bus.write("Acceleration", joint, value, normalize=False, num_retry=0)
            actual = bus.read("Acceleration", joint, normalize=False, num_retry=0)
            for register in ("Torque_Enable", "Status", "Moving"):
                values = bus.sync_read(register, normalize=False, num_retry=0)
                if set(values) != set(ROBOT_JOINTS) or any(v != 0 for v in values.values()):
                    raise PhysicalGatewayError(f"Acceleration change altered {register}.")
            if actual != value:
                raise PhysicalGatewayError("Acceleration write did not match readback.")
            return {"joint": joint, "previous": int(previous), "requested": value,
                    "readback": int(actual), "setting_writes": int(previous != value),
                    "position_writes": 0, "explicit_torque_enable_writes": 0}
        except Exception:
            self.close()
            raise

    def set_stopped_torque_limit(
        self, joint: str, value: int, *, diagnostic_low_output: bool = False,
    ) -> dict[str, Any]:
        """Set the volatile output limit only while all joints are stopped.

        Values 50..1000 follow Waveshare's ST_TORQUE_MIN/MAX control range.
        A diagnostic-only opt-in additionally permits 0 and 10, within the
        manufacturer's register48 range0..1000, for bounded stationary
        activation comparisons. This does not itself authorize a goal.
        This is an output limit, not a calibrated electrical current limit.
        The caller records the previous value and restores it after shutdown.
        """
        if (
            joint not in ROBOT_JOINTS or not self.connected
            or self.torque_enabled or self.goal_write_may_have_armed
            or type(diagnostic_low_output) is not bool
            or type(value) is not int
            or not (50 <= value <= 1000 or (diagnostic_low_output and value in (0, 10)))
        ):
            raise PhysicalGatewayError("Torque limit change requires a stopped session and value 50..1000.")
        bus = self.follower.bus
        try:
            for register in ("Torque_Enable", "Status", "Moving", "Operating_Mode"):
                values = bus.sync_read(register, normalize=False, num_retry=0)
                if set(values) != set(ROBOT_JOINTS) or any(v != 0 for v in values.values()):
                    raise PhysicalGatewayError(f"Torque limit change rejected {register} readback.")
            previous = bus.read("Torque_Limit", joint, normalize=False, num_retry=0)
            maximum = bus.read("Max_Torque_Limit", joint, normalize=False, num_retry=0)
            if (not np.isfinite(maximum) or maximum != int(maximum) or not 50 <= maximum <= 1000
                or not np.isfinite(previous) or previous != int(previous)
                or not (50 <= previous <= 1000 or (diagnostic_low_output and previous in (0, 10)))):
                raise PhysicalGatewayError("Invalid existing torque limit.")
            if value > maximum:
                raise PhysicalGatewayError("Requested output limit exceeds the persistent maximum.")
            if previous != value:
                bus.write("Torque_Limit", joint, value, normalize=False, num_retry=0)
            actual = bus.read("Torque_Limit", joint, normalize=False, num_retry=0)
            for register in ("Torque_Enable", "Status", "Moving"):
                values = bus.sync_read(register, normalize=False, num_retry=0)
                if set(values) != set(ROBOT_JOINTS) or any(v != 0 for v in values.values()):
                    raise PhysicalGatewayError(f"Torque limit change altered {register}.")
            if actual != value:
                raise PhysicalGatewayError("Torque limit write did not match readback.")
            return {"joint": joint, "previous": int(previous), "persistent_maximum": int(maximum),
                    "requested": value, "readback": int(actual), "setting_writes": int(previous != value),
                    "position_writes": 0, "explicit_torque_enable_writes": 0}
        except Exception:
            self.close()
            raise

    def probe_stationary_joint_goal(
        self, joint: str, *, goal_offset_raw: int = 0, slow_start: bool = False,
    ) -> dict[str, Any]:
        """Write one raw target after verifying the whole follower torque-off.

        The target write may itself activate the selected servo. This diagnostic
        isolates that transaction from explicit torque-enable and other goal
        writes. The caller records feedback and closes the gateway on failure.
        An uncertain write is never retried here.
        The optional six-count offset is confined to output limit50. It permits
        a small position diagnostic without weakening the stationary default.
        Slow start uses the vendor WritePosEx layout: acceleration1, goal,
        time0, speed1 in a single transaction. Its temporary profile is reported
        and not automatically rewritten after stopping.
        """
        if (
            joint not in ROBOT_JOINTS or not self.connected
            or self.torque_enabled or self.goal_write_may_have_armed
            or type(goal_offset_raw) is not int or goal_offset_raw not in (-6, 0, 6)
            or type(slow_start) is not bool or (slow_start and goal_offset_raw == 0)
        ):
            raise PhysicalGatewayError("Stationary goal probe requires a known joint and torque-off session.")
        bus = self.follower.bus
        for register in ("Torque_Enable", "Status", "Moving", "Operating_Mode"):
            values = bus.sync_read(register, normalize=False, num_retry=0)
            if set(values) != set(ROBOT_JOINTS) or any(value != 0 for value in values.values()):
                raise PhysicalGatewayError(f"Stationary goal probe rejected {register} readback.")
        calibration = getattr(self.follower, "calibration", None)
        if not calibration or joint not in calibration:
            raise PhysicalGatewayError("Stationary goal probe requires calibrated raw limits.")
        entry = calibration[joint]
        minimum = entry["range_min"] if isinstance(entry, dict) else entry.range_min
        maximum = entry["range_max"] if isinstance(entry, dict) else entry.range_max
        first = bus.read("Present_Position", joint, normalize=False, num_retry=0)
        self.sleep(0.05)
        anchor = bus.read("Present_Position", joint, normalize=False, num_retry=0)
        if (
            not np.all(np.isfinite([first, anchor, minimum, maximum]))
            or anchor != int(anchor)
            or abs(anchor - first) > 1
            or not 0 <= minimum <= anchor <= maximum <= 4095
        ):
            raise PhysicalGatewayError("Stationary goal probe position is moving, invalid, or out of range.")
        target = int(anchor) + goal_offset_raw
        if not minimum <= target <= maximum:
            raise PhysicalGatewayError("Small goal offset exceeds calibrated limits.")
        if goal_offset_raw and bus.read("Torque_Limit", joint, normalize=False, num_retry=0) != 50:
            raise PhysicalGatewayError("Small goal offset requires verified output limit50.")
        # Recheck the selected joint immediately before the only goal write.
        if bus.read("Torque_Enable", joint, normalize=False, num_retry=0) != 0:
            raise PhysicalGatewayError("Torque changed before stationary goal probe.")
        self.goal_write_may_have_armed = True
        profile = None
        if slow_start:
            payload = [1, target & 255, target >> 8, 0, 0, 1, 0]
            result, error = bus.packet_handler.writeTxRx(
                bus.port_handler, bus.motors[joint].id, 41, len(payload), payload,
            )
            if result != 0 or error != 0:
                raise PhysicalGatewayError("Slow-start goal acknowledgement failed.", details={
                    "communication_result": result, "packet_error": error, "payload": payload})
            profile = {"acceleration_raw": 1, "goal_time_raw": 0, "goal_velocity_raw": 1,
                       "address": 41, "payload": payload}
        else:
            bus.write("Goal_Position", joint, int(target), normalize=False, num_retry=0)
        return {"joint": joint, "anchor_raw": int(anchor), "target_raw": int(target),
                "requested_offset_raw": goal_offset_raw, "goal_writes": 1,
                "slow_start_profile": profile,
                "explicit_torque_enable_writes": 0, "gain_writes": 0,
                "goal_write_may_have_armed": True}

    def probe_reviewed_id5_plus12(
        self, *, authority: dict[str, str], clearance_guard: Callable[[], dict[str, float]],
    ) -> dict[str, Any]:
        """One explicitly reviewed raw ID5 target on the assembled stationary bench."""
        from . import id5_roll12

        return self._reviewed_id5_step(id5_roll12, authority, clearance_guard)

    def probe_reviewed_id5_plus12_repeat(
        self, *, authority: dict[str, str], clearance_guard: Callable[[], dict[str, float]],
    ) -> dict[str, Any]:
        """One separately reviewed repeat from the prior six-count measured displacement."""
        from . import id5_roll12_repeat

        return self._reviewed_id5_step(id5_roll12_repeat, authority, clearance_guard)

    def _reviewed_id5_step(self, trial, authority, clearance_guard):
        import json
        from . import id5_roll12, id5_roll12_repeat

        if trial is not id5_roll12 and trial is not id5_roll12_repeat:
            raise PhysicalGatewayError("Unknown fixed ID5 comparison.")
        baselines = trial.verify_seal(authority)
        if (not self.connected or not self.exclusive_bus or not self.bus_pair_owned
                or not self.require_initial_follower_torque_off or self.configure_devices
                or self.torque_enabled or self.goal_write_may_have_armed or not callable(clearance_guard)):
            raise PhysicalGatewayError("ID5 comparison requires an exclusive stopped gateway.")
        if GatewayIdentity(**trial.references()["identity"]) != self.identity:
            raise PhysicalGatewayError("ID5 comparison gateway identity changed.")
        bus = self.follower.bus
        for servo_id, joint in enumerate(ROBOT_JOINTS, 1):
            entry = self.follower.calibration[joint]
            if entry.id != servo_id or bus.motors[joint].id != servo_id or entry.drive_mode != 0:
                raise PhysicalGatewayError("ID5 comparison requires the reviewed six position servos.")
        entry = self.follower.calibration[trial.JOINT]
        if not 0 <= entry.range_min <= trial.ANCHOR[trial.INDEX] < trial.TARGET <= entry.range_max <= 4095:
            raise PhysicalGatewayError("ID5 comparison anchor or goal is outside its range.")
        camera_ids = {row["id"] for row in json.loads(trial.CAMERA_CONFIG.read_bytes())["cameras"]}
        if len(camera_ids) != 3:
            raise PhysicalGatewayError("ID5 comparison requires three reviewed cameras.")

        def camera_sample():
            stamps = clearance_guard()
            now = time.monotonic()
            if (not isinstance(stamps, dict) or set(stamps) != camera_ids
                    or any(type(stamp) not in (float, int)
                           or not -.03 <= now-stamp <= trial.CAMERA_FRAME_MAX_AGE_SECONDS for stamp in stamps.values())):
                raise PhysicalGatewayError("An ID5 comparison camera has no recent completed frame.")
            return stamps

        caps = list(trial.ORIGINAL_CAPS)
        caps[trial.INDEX] = trial.CAP
        goal_after = list(trial.PREVIOUS_GOALS)
        goal_after[trial.INDEX] = trial.TARGET
        active_torque = [0] * 6
        active_torque[trial.INDEX] = 1
        report: dict[str, Any] = {
            "goal_write_attempts": 0, "target_raw": trial.TARGET, "anchor_raw": trial.ANCHOR[trial.INDEX],
            "samples": [], "settled_three_reads": False, "errors": [], "acknowledged": False,
        }
        if trial is id5_roll12_repeat:
            report.update(trial.plan_evidence())

        def bank(register, *, follower=True):
            selected = bus if follower else self.leader.bus
            values = selected.sync_read(register, normalize=False, num_retry=0)
            if set(values) != set(ROBOT_JOINTS):
                raise PhysicalGatewayError(f"ID5 comparison missing {register} readback.")
            return [values[joint] for joint in ROBOT_JOINTS]

        def sample(*, powered):
            start = time.monotonic()
            torque = bank("Torque_Enable")
            expected_goals = goal_after if powered else list(trial.PREVIOUS_GOALS)
            if (torque not in ([0] * 6, active_torque) or (not powered and any(torque))
                    or bank("Torque_Enable", follower=False) != [0] * 6
                    or bank("Torque_Limit") != caps or bank("Goal_Position") != expected_goals):
                raise PhysicalGatewayError("ID5 comparison torque/goal/cap changed.")
            if not powered:
                for register in ("Operating_Mode", "Acceleration", "Goal_Time", "Goal_Velocity"):
                    if bank(register) != [0] * 6:
                        raise PhysicalGatewayError(f"ID5 comparison {register} changed.")
            motors = [self.read_motor_diagnostic_block(joint) for joint in ROBOT_JOINTS]
            raw = [motor["position_raw"] for motor in motors]
            if (any(type(value) is not int for value in raw)
                    or (not powered and raw != list(trial.ANCHOR))
                    or not trial.CORRIDOR[0] <= raw[trial.INDEX] <= trial.CORRIDOR[1]
                    or any(abs(raw[i] - trial.ANCHOR[i]) > 1 or abs(raw[i] - trial.ABSOLUTE_CENTER[i]) > 1
                           for i in range(6) if i != trial.INDEX)):
                raise PhysicalGatewayError("ID5 comparison pose escaped the independently screened corridor.")
            for index, motor in enumerate(motors):
                voltage = motor["voltage_volts"]
                if (motor["status"] or abs(motor["current_raw"]) > 50 or motor["temperature_c"] >= 50
                        or not 10.5 <= voltage <= 12.6 or not voltage > baselines[index] - .5
                        or (index != trial.INDEX or not powered) and motor["moving"]):
                    raise PhysicalGatewayError(f"ID5 comparison health check failed at motor {index + 1}.")
            return {"host_start_s": start, "host_end_s": time.monotonic(), "torque": torque,
                    "raw": raw, "motor": motors, "goals": expected_goals, "cap": caps}

        try:
            with trial.observation_deadline() as deadline:
                camera_sample()
                report["stopped_samples"] = [sample(powered=False)]
                self.sleep(.05)
                trial.verify_seal(authority)
                trial.claim_transport(authority)
                if trial.read_authority() != authority:
                    raise PhysicalGatewayError("ID5 comparison authorization changed before the final bank check.")
                report["stopped_samples"].append(sample(powered=False))
                report["write_boundary_cameras"] = camera_sample()
                if deadline-time.monotonic() < .23:
                    raise PhysicalGatewayError("ID5 comparison has insufficient time for bounded observation.")
                self.goal_write_may_have_armed = True
                report["goal_write_attempts"] = 1
                report["goal_host_s"] = time.monotonic()
                bus.write("Goal_Position", trial.JOINT, trial.TARGET, normalize=False, num_retry=0)
                report["acknowledged"] = True
                report["goal_ack_host_s"] = time.monotonic()
                previous, streak = None, 0
                while time.monotonic() < deadline-.09:
                    camera = camera_sample()
                    row = sample(powered=True)
                    row["latest_camera_completed_frame_host_s"] = camera
                    report["samples"].append(row)
                    if row["host_end_s"] >= deadline:
                        raise TimeoutError("ID5 powered sample crossed the deadline.")
                    count = row["raw"][trial.INDEX]
                    good = (row["torque"][trial.INDEX] == 1 and abs(count-trial.TARGET) <= 2
                            and count-trial.ANCHOR[trial.INDEX] >= 3 and not row["motor"][trial.INDEX]["moving"])
                    streak = (streak+1 if count == previous else 1) if good else 0
                    previous = count
                    if streak == 3:
                        report["settled_three_reads"] = True
                        break
                    self.sleep(.01)
        except BaseException as exc:
            report["errors"].append(f"Action: {type(exc).__name__}: {exc}")
        finally:
            report["release_started_host_s"] = time.monotonic()
            if report["goal_write_attempts"]:
                try:
                    bus.disable_torque(motors=trial.JOINT, num_retry=0)
                    report["priority_id5_release_returned"] = True
                except BaseException as exc:
                    report["errors"].append(f"ID5 priority release: {exc}")
            try:
                self.close()
            except BaseException as exc:
                report["errors"].append(f"Gateway release: {exc}")
        return report

    def probe_reviewed_id6_retained_start(
        self, *, authority: dict[str, str], clearance_guard: Callable[[], dict[str, float]],
    ) -> dict[str, Any]:
        """Observe one reviewed ID6 activation without a position write."""
        from .id6_retained_start import execute

        return execute(self, authority=authority, clearance_guard=clearance_guard)

    def execute_small_gripper_opening(
        self, expected_raw: tuple[int, ...], target_raw: int, *, clearance_guard: Callable[[], None],
    ) -> dict[str, Any]:
        """Follow one absolute gripper setpoint near closed, then release the bus.

        The caller owns the clearance check and the stopped output-limit round trip.
        No peer receives a goal. A goal may itself enable ID 6. Measure tracking
        and peer state after that one write, including on an uncertain outcome.
        """
        if (not self.exclusive_bus or not self.bus_pair_owned or not self.connected
                or self.configure_devices or self.torque_enabled or self.goal_write_may_have_armed):
            raise PhysicalGatewayError("Opening requires an exclusive, stopped gateway session.")
        joint = "gripper"
        bus = self.follower.bus
        rows = []
        receipt = {"target_raw": target_raw, "goal_write_attempts": 0, "samples": rows,
                   "action_verified": False}
        try:
            cal = self.follower.calibration[joint]
            if (len(expected_raw) != 6 or any(type(v) is not int or not 0 <= v <= 4095 for v in expected_raw)
                    or type(target_raw) is not int or cal.id != 6 or cal.drive_mode != 0
                    or bus.motors[joint].id != 6 or not 0 <= cal.range_min < cal.range_max <= 4095
                    or not cal.range_min <= expected_raw[-1] < target_raw <= cal.range_max
                    or target_raw > cal.range_min + .02 * (cal.range_max - cal.range_min)
                    or not 8 <= target_raw - expected_raw[-1] <= 24):
                raise PhysicalGatewayError("Invalid near-closed gripper opening.")
            for register in ("Operating_Mode", "Moving", "Status"):
                values = bus.sync_read(register, normalize=False, num_retry=0)
                if set(values) != set(ROBOT_JOINTS) or any(values.values()):
                    raise PhysicalGatewayError(f"Opening rejected {register} readback.")
            baseline_volts = []

            def sample(powered):
                torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=0)
                if set(torque) != set(ROBOT_JOINTS):
                    raise PhysicalGatewayError("Incomplete torque bank during gripper opening.")
                bits = [torque[j] for j in ROBOT_JOINTS]
                if bits[:5] != [0] * 5 or bits[5] not in ((0, 1) if powered else (0,)):
                    raise PhysicalGatewayError("Unexpected torque state during gripper opening.")
                feedback = [self.read_motor_diagnostic_block(j) for j in ROBOT_JOINTS]
                positions = [v["position_raw"] for v in feedback]
                rows.append({"time": self.clock(), "torque": bits, "raw": positions, "feedback": feedback})
                for i, v in enumerate(feedback):
                    if (v["status"] or abs(v["current_raw"]) > 50 or v["temperature_c"] >= 50
                            or not 10.5 <= v["voltage_volts"] <= 12.6
                            or (baseline_volts and v["voltage_volts"] <= baseline_volts[i] - .5)):
                        raise PhysicalGatewayError("Servo health changed during gripper opening.")
                    if i < 5 or not powered:
                        if v["moving"] or abs(positions[i] - expected_raw[i]) > 1:
                            raise PhysicalGatewayError("Resting pose changed during gripper opening.")
                if not powered and positions[-1] != expected_raw[-1]:
                    raise PhysicalGatewayError("Gripper opening anchor changed.")
                if powered and not expected_raw[-1] - 1 <= positions[-1] <= target_raw + 2:
                    raise PhysicalGatewayError("Gripper moved outside its opening corridor.")
                if not baseline_volts:
                    baseline_volts.extend(v["voltage_volts"] for v in feedback)
                return bits[-1] == 1 and abs(positions[-1] - target_raw) <= 3 and not feedback[-1]["moving"]

            sample(False)
            self.sleep(.05)
            sample(False)
            clearance_guard()
            if bus.read("Torque_Limit", joint, normalize=False, num_retry=0) != 50:
                raise PhysicalGatewayError("Gripper opening requires verified output limit 50.")
            deadline = self.clock() + .75
            self.goal_write_may_have_armed = True
            receipt["goal_write_attempts"] = 1
            bus.write("Goal_Position", joint, target_raw, normalize=False, num_retry=0)
            if bus.read("Goal_Position", joint, normalize=False, num_retry=0) != target_raw:
                raise PhysicalGatewayError("Gripper goal readback disagrees.")
            streak = 0
            while self.clock() < deadline:
                clearance_guard()
                if bus.read("Torque_Limit", joint, normalize=False, num_retry=0) != 50:
                    raise PhysicalGatewayError("Gripper output cap changed.")
                streak = streak + 1 if sample(True) else 0
                if streak == 3 and self.clock() <= deadline:
                    receipt["action_verified"] = True
                    break
                self.sleep(.01)
        except Exception as exc:
            receipt["execution_error"] = str(exc)
            raise PhysicalGatewayError(str(exc), details=receipt) from exc
        finally:
            try:
                self.close()
            except Exception as exc:
                receipt["shutdown_error"] = str(exc)
                raise PhysicalGatewayError("Gripper opening shutdown failed.", details=receipt) from exc
        return receipt

    def sample_read_only(self) -> dict[str, Any]:
        """Read both calibrated poses while preserving the torque-off contract."""

        if not self.connected or self.torque_enabled or self.goal_write_may_have_armed:
            raise PhysicalGatewayError(
                "Read-only telemetry requires one connected, torque-off gateway session."
            )
        torque = self._read_optional("Torque_Enable")
        if torque is not None and any(float(value) != 0.0 for value in torque.values()):
            raise PhysicalGatewayError(
                "Follower torque changed during read-only telemetry; the session was stopped."
            )
        leader = self._motion_read("read-only leader position", self.leader.get_action)
        follower = self._motion_read(
            "read-only follower position", self.follower.get_observation
        )
        return {
            "schema_version": "sim2claw.so101_read_only_telemetry.v1",
            "leader_degrees": leader.tolist(),
            "follower_degrees": follower.tolist(),
            "available_motor_current_raw": self._read_optional("Present_Current"),
            "physical_follower_torque_enabled": False,
            "physical_motion_commanded": False,
            **paired_pose_registration_report(leader, follower),
        }

    def read_paired_rest(self, *, leader_serial: str, follower_serial: str) -> dict[str, Any]:
        """Register observed joint coordinates without opening a motor-write session."""
        if self.connected or self.torque_enabled or self.goal_write_may_have_armed:
            raise PhysicalGatewayError("Passive registration requires disconnected motion buses.")
        arms = {}
        for role, device, serial, port, expected_hash in (
            ("leader", self.leader, leader_serial, self.identity.leader_port,
             self.identity.leader_calibration_sha256),
            ("follower", self.follower, follower_serial, self.identity.follower_port,
             self.identity.follower_calibration_sha256),
        ):
            if device.bus.is_connected or hashlib.sha256(device.calibration_fpath.read_bytes()).hexdigest() != expected_hash:
                raise PhysicalGatewayError(f"{role} bus ownership or calibration changed.")
            ids = tuple(device.bus.motors[j].id for j in ROBOT_JOINTS)
            readback = inspect_isolated_servo_read_only(port, serial, candidate_ids=ids, include_configuration=True)
            if (not readback["port_closed"] or readback["register_writes_sent"] or readback["motion_commands_sent"]
                or tuple(row["id"] for row in readback["probes"]) != ids):
                raise PhysicalGatewayError(f"Incomplete read-only {role} inspection.")
            raw_by_id = {}
            outside = {}
            for joint, row in zip(ROBOT_JOINTS, readback["probes"], strict=True):
                if row["model_number"] != 777 or row["communication_result"] or row["device_error"]:
                    raise PhysicalGatewayError(f"Invalid {role} {joint} identity reply.")
                registers = row["registers"]
                if any(not r["complete"] or r["communication_result"] or r["device_error"] for r in registers.values()):
                    raise PhysicalGatewayError(f"Incomplete {role} {joint} register reply.")
                cfg = registers["persistent_configuration"]["data"]
                feedback = registers["present_telemetry"]["data"]
                if (registers["torque_enable"]["data"] != [0] or registers["runtime_configuration"]["data"][0] != 0
                    or cfg[33] != 0 or feedback[9] != 0):
                    raise PhysicalGatewayError(f"{role} {joint} did not verify healthy, torque-off position mode.")
                calibration = device.calibration[joint]
                offset = int.from_bytes(bytes(cfg[31:33]), "little")
                offset = -(offset & 2047) if offset & 2048 else offset
                lo = int.from_bytes(bytes(cfg[9:11]), "little")
                hi = int.from_bytes(bytes(cfg[11:13]), "little")
                if (cfg[5], lo, hi, offset) != (calibration.id, calibration.range_min,
                                                 calibration.range_max, calibration.homing_offset):
                    raise PhysicalGatewayError(f"{role} {joint} calibration disagrees with the servo.")
                position = int.from_bytes(bytes(feedback[:2]), "little")
                if not 0 <= position <= 4095 or not 0 <= lo < hi <= 4095:
                    raise PhysicalGatewayError(f"Invalid single-turn {role} {joint} readback.")
                raw_by_id[row["id"]] = position
                if not lo <= position <= hi:
                    outside[joint] = {"present_raw": position, "minimum_raw": lo, "maximum_raw": hi}
            # Use the same degree and gripper conversions as normal teleoperation.
            normalized = device.bus._normalize(raw_by_id)
            arms[role] = {"raw": [raw_by_id[i] for i in ids], "pose": [normalized[i] for i in ids],
                          "torque_enable": [0] * len(ids), "outside_own_goal_range": list(outside),
                          "outside_goal_registers": outside}
        leader, follower = (np.asarray(arms[role]["pose"]) for role in ("leader", "follower"))
        registration = paired_pose_registration_report(leader, follower)
        outside = arms["follower"]["outside_own_goal_range"]
        # The overall registration tolerance includes inter-arm offsets. For a
        # joint outside its goal interval, require normal final-sync agreement.
        mismatches = {}
        for joint, delta in zip(ROBOT_JOINTS, registration["calibration_offset_leader_minus_follower"], strict=True):
            limit = GRIPPER_REGISTRATION_OFFSET_LIMIT if joint == "gripper" else BODY_REGISTRATION_OFFSET_LIMIT_DEG
            if joint in outside:
                final_limit = POST_HOLD_GRIPPER_TOLERANCE if joint == "gripper" else SYNC_FINAL_TOLERANCE_DEG
                limit = min(limit, final_limit)
            if abs(delta) > limit:
                mismatches[joint] = {"difference": abs(delta), "limit": limit}
        accepted = registration["paired_pose_registration_ready"] and not mismatches
        return {
            **registration, **arms, "paired_rest_accepted": accepted,
            "rest_registration_mismatches": mismatches,
            "leader_to_follower_zero_offset_degrees": (
                [-value for value in registration["calibration_offset_leader_minus_follower"]] if accepted else None
            ),
            "physical_motion_commanded": False, "physical_follower_torque_enabled": False,
            "register_writes_sent": 0,
        }

    def rebase_relative_origin(
        self,
        *,
        leader_origin: np.ndarray,
        follower_origin: np.ndarray,
    ) -> dict[str, Any]:
        """Admit a reached replay start as the unchanged excursion origin.

        A guarded replay may begin a few degrees away from its saved first
        command. After the normal rate-limited pre-roll reaches that command,
        rebase the 90-degree envelope to the episode's own start pose. This
        does not widen calibrated limits or excursion bounds.
        """

        if (
            not self.connected
            or not self.torque_enabled
            or self.previous_command is None
            or self.previous_actual is None
        ):
            raise PhysicalGatewayError("Replay-origin rebase requires an armed gateway.")
        _finite(leader_origin, "replay leader origin")
        _finite(follower_origin, "replay follower origin")
        calibrated_origin = np.clip(
            follower_origin,
            self.lower_limits,
            self.upper_limits,
        )
        if np.any(np.abs(calibrated_origin - follower_origin) > 0.5):
            raise PhysicalGatewayError(
                "Replay start pose is outside the follower calibration envelope."
            )
        actual = self._motion_read(
            "replay-origin follower position",
            self.follower.get_observation,
        )
        residual = follower_origin - actual
        residual[4] = shortest_delta_degrees(
            float(follower_origin[4]),
            float(actual[4]),
        )
        maximum_body_residual = float(np.max(np.abs(residual[:4])))
        wrist_roll_residual = abs(float(residual[4]))
        gripper_residual = abs(float(residual[5]))
        if (
            maximum_body_residual > SHOULDER_LIFT_TRACKING_ERROR_LIMIT_DEG
            or wrist_roll_residual > WRIST_ROLL_TRACKING_ERROR_LIMIT_DEG
            or gripper_residual > GRIPPER_TRACKING_ERROR_LIMIT
        ):
            raise PhysicalGatewayError(
                "Follower did not reach the guarded replay start closely enough to "
                "rebase the excursion envelope.",
                details={
                    "stage": "replay_origin_rebase",
                    "requested_follower_origin_degrees": follower_origin.tolist(),
                    "actual_follower_degrees": actual.tolist(),
                    "residual_degrees": residual.tolist(),
                },
            )
        self.leader_start = leader_origin.copy()
        self.follower_start = follower_origin.copy()
        self.previous_actual = actual.copy()
        self.stall_anchor_actual = actual.copy()
        self.stall_started_at[:] = np.nan
        self.stall_command_direction[:] = 0.0
        self.consecutive_stall_samples[:] = 0
        return {
            "schema_version": GATEWAY_SCHEMA,
            "control_mode": "guarded_replay_episode_origin_rebase",
            "leader_origin_degrees": leader_origin.tolist(),
            "follower_origin_degrees": follower_origin.tolist(),
            "actual_follower_degrees": actual.tolist(),
            "origin_residual_degrees": residual.tolist(),
            "body_excursion_limit_degrees": BODY_EXCURSION_LIMIT_DEG,
            "wrist_roll_excursion_limit_degrees": WRIST_ROLL_EXCURSION_LIMIT_DEG,
            "gripper_excursion_limit": GRIPPER_EXCURSION_LIMIT,
            "physical_follower_torque_enabled": True,
        }

    def _runtime_current(
        self, elapsed_seconds: float
    ) -> tuple[dict[str, float] | None, bool, bool]:
        if self.current_telemetry_hz == 0.0:
            return None, True, False
        period = 1.0 / self.current_telemetry_hz
        due = (
            self.current_telemetry_elapsed is None
            or elapsed_seconds - self.current_telemetry_elapsed >= period
        )
        if not due:
            return self.current_telemetry, self.current_telemetry_stale, False
        self.current_telemetry_read_started_monotonic = self.clock()
        try:
            self.current_telemetry = self._read_optional("Present_Current")
            self.current_telemetry_read_completed_monotonic = self.clock()
            self.current_telemetry_elapsed = elapsed_seconds
            self.current_telemetry_missed_samples = 0
            self.current_telemetry_stale = False
            return self.current_telemetry, False, True
        except (ConnectionError, OSError):
            # Current is diagnostic telemetry. Motion-critical position reads
            # still fail closed, but one missing current packet must not end an
            # otherwise healthy recording.
            self.current_telemetry_elapsed = elapsed_seconds
            self.current_telemetry_read_completed_monotonic = self.clock()
            self.current_telemetry_missed_samples += 1
            self.current_telemetry_stale = True
            return self.current_telemetry, True, True

    def _motion_read(
        self,
        name: str,
        operation: Callable[[], dict[str, float]],
    ) -> np.ndarray:
        last_error: ConnectionError | OSError | None = None
        for attempt in range(BUS_READ_RETRIES + 1):
            try:
                values = action_vector(operation())
                _finite(values, name)
                return values
            except (ConnectionError, OSError) as error:
                last_error = error
                if attempt >= BUS_READ_RETRIES:
                    raise PhysicalGatewayError(
                        f"Motor-bus read for {name} failed after "
                        f"{BUS_READ_RETRIES + 1} gateway attempts. The follower "
                        "USB controller may have reset or disconnected; motion was "
                        "stopped and the gateway will release torque.",
                        details={
                            "stage": "motor_bus_read",
                            "read_name": name,
                            "gateway_attempts": BUS_READ_RETRIES + 1,
                            "follower_port": self.identity.follower_port,
                            "underlying_error_type": type(error).__name__,
                            "underlying_error": str(error),
                        },
                    ) from error
                self.bus_read_retries_total += 1
                self.sleep(BUS_RETRY_DELAY_SECONDS)
        assert last_error is not None
        raise last_error

    def fresh_current(self, elapsed: float) -> dict[str, float] | None:
        """Diagnostic only. Exclude absent, cached and failed reads without polling again."""
        if (self.current_telemetry_stale or self.current_telemetry_elapsed != elapsed
                or self.current_telemetry is None):
            return None
        return self.current_telemetry.copy()

    def observe_position_hold(self, command: np.ndarray, elapsed: float) -> np.ndarray:
        """Read all six drives without issuing another setpoint."""
        if not self.connected or not self.torque_enabled:
            raise PhysicalGatewayError("Physical gateway is not armed.")
        self.command_guard()
        phase = {}
        if not all(bit == 1 for bit in self._checked_torque_bank(phase).values()):
            raise PhysicalGatewayError("Lost torque during position hold.")
        goals = self._checked_startup_raw_bank(phase, "Goal_Position")
        if goals != self._sync_hold_goal_counts(command):
            raise PhysicalGatewayError("Servo goal changed during position hold.")
        raw = self._checked_startup_raw_bank(phase, "Present_Position")
        position = self._normalize_startup_position(raw)
        self._runtime_current(elapsed)
        self.command_guard()
        return position

    def observe_armed_follower(self) -> np.ndarray:
        """Fresh read after admission and operator acknowledgement, before motion."""
        if not self.connected or not self.torque_enabled:
            raise PhysicalGatewayError("Physical gateway is not armed.")
        self.command_guard()
        hold = self._retained_start
        if hold is not None:
            # The phone can take longer than one control interval to acknowledge.
            # Keep observing all six drives without sending a hold command.
            phase = {"read_started": self.clock(), "phase": "awaiting operator hold"}
            self.arm_goal_readback.setdefault("awaiting_hold", []).append(phase)
            position = self._read_retained_hold(hold, phase)
            phase["read_completed"] = self.clock()
            self._check_startup_timing(hold.observed_at, phase["read_completed"], phase["phase"])
            hold.observed_at = phase["read_started"]
            hold.pending = False
            return position
        return self._motion_read("armed follower position", self.follower.get_observation)

    def sample(
        self,
        elapsed_seconds: float,
        *,
        park_observed_at: float | None = None,
        zero_displacement_hold: bool = False,
        exact_requested_degrees: np.ndarray | None = None,
        setup_elbow_tracking_error_limit_degrees: float | None = None,
    ) -> dict[str, Any]:
        if zero_displacement_hold and exact_requested_degrees is not None:
            raise PhysicalGatewayError(
                "Choose either the runtime hold target or one precompiled target."
            )
        if (
            not self.connected
            or not self.torque_enabled
            or self.leader_start is None
            or self.follower_start is None
            or self.previous_command is None
            or self.previous_actual is None
        ):
            raise PhysicalGatewayError("Physical gateway is not armed.")
        sample_started_monotonic = self.clock()
        retries_before = self.bus_read_retries_total
        leader = self._motion_read("leader position", self.leader.get_action)
        leader_read_completed_monotonic = self.clock()
        exact_precompiled = exact_requested_degrees is not None
        if setup_elbow_tracking_error_limit_degrees is not None:
            if (
                not self.live_anchored_setup_only
                or not exact_precompiled
                or setup_elbow_tracking_error_limit_degrees
                not in {
                    7.0,
                    BODY_REGISTRATION_OFFSET_LIMIT_DEG,
                    SETUP_ONLY_ELBOW_TRACKING_ERROR_LIMIT_DEG,
                    SETUP_OBSERVED_POSE_ELBOW_TRACKING_ERROR_LIMIT_DEG,
                }
            ):
                raise PhysicalGatewayError(
                    "The 7, 12, 15, or 20 degree elbow tracking envelope is restricted to "
                    "exact live-anchored setup-only samples."
                )
        elbow_tracking_limit = (
            setup_elbow_tracking_error_limit_degrees
            if setup_elbow_tracking_error_limit_degrees is not None
            else BODY_TRACKING_ERROR_LIMIT_DEG
        )
        if zero_displacement_hold or exact_precompiled:
            if self.zero_displacement_arm_target is None:
                raise PhysicalGatewayError(
                    "Exact physical execution lacks a fresh pre-arm follower anchor."
                )
            registration = paired_pose_registration_report(
                leader,
                self.previous_actual,
            )
            if not registration["paired_pose_registration_ready"]:
                raise PhysicalGatewayError(
                    "Paired pose left the existing registration limits during "
                    "exact physical execution."
                )
            if exact_precompiled:
                requested = np.asarray(
                    exact_requested_degrees, dtype=np.float64
                ).copy()
                _finite(requested, "precompiled requested target")
                relative_delta = requested - self.zero_displacement_arm_target
                relative_delta[4] = shortest_delta_degrees(
                    float(requested[4]),
                    float(self.zero_displacement_arm_target[4]),
                )
                limits = np.asarray(
                    [self.body_excursion_limit_degrees] * 4
                    + [WRIST_ROLL_EXCURSION_LIMIT_DEG, GRIPPER_EXCURSION_LIMIT],
                    dtype=np.float64,
                )
                if np.any(np.abs(relative_delta) > limits):
                    raise PhysicalGatewayError(
                        "Precompiled target exceeds the reviewed excursion envelope."
                    )
                if not np.array_equal(
                    np.clip(requested, self.lower_limits, self.upper_limits),
                    requested,
                ):
                    raise PhysicalGatewayError(
                        "Precompiled target exceeds calibrated follower limits."
                    )
            else:
                requested = self.zero_displacement_arm_target.copy()
                relative_delta = np.zeros(len(ROBOT_JOINTS), dtype=np.float64)
        else:
            requested, relative_delta = bounded_relative_target(
                leader,
                self.leader_start,
                self.follower_start,
                lower_limits=self.lower_limits,
                upper_limits=self.upper_limits,
                body_excursion_limit_degrees=self.body_excursion_limit_degrees,
            )
        control_dt = max(0.0, elapsed_seconds - self.previous_elapsed_seconds)
        # The goal is what the servo is asked for. A precompiled target is
        # led by the gravity lag where a joint lifts and compensation is on.
        # With no lead the goal is the requested array itself, byte for byte.
        # The lead is worked out on a copy of the compensator and kept only
        # once its command has been sent.
        goal = requested
        gravity_compensation: np.ndarray | None = None
        gravity_compensation_limited = False
        advanced_compensator: GravityLagCompensator | None = None
        if self.gravity_lag_compensator is not None:
            gravity_compensation = np.zeros(len(ROBOT_JOINTS), dtype=np.float64)
            if exact_precompiled:
                trial = self.gravity_lag_compensator.copy()
                gravity_lead = self._gravity_lag(
                    lambda: trial.step(
                        requested, min(control_dt, MAX_CONTROL_INTERVAL_SECONDS)
                    )
                )
                advanced_compensator = trial
                if np.any(gravity_lead):
                    led = requested + gravity_lead
                    goal = np.clip(led, self.lower_limits, self.upper_limits)
                    gravity_compensation_limited = not np.array_equal(goal, led)
                    gravity_compensation = goal - requested
        command, rate_limits, tracking_limits = slew_limited_target(
            goal,
            self.previous_command,
            self.previous_actual,
            control_dt,
            lower_limits=self.lower_limits,
            upper_limits=self.upper_limits,
            elbow_tracking_error_limit_degrees=elbow_tracking_limit,
        )
        if exact_precompiled and not _same_float64_bytes(command, goal):
            requested_command_delta = goal - self.previous_command
            requested_command_delta[4] = shortest_delta_degrees(
                float(goal[4]), float(self.previous_command[4])
            )
            requested_tracking_delta = goal - self.previous_actual
            requested_tracking_delta[4] = shortest_delta_degrees(
                float(goal[4]), float(self.previous_actual[4])
            )
            exact_target_is_safe = (
                np.all(
                    np.abs(requested_command_delta)
                    <= rate_limits
                    * min(control_dt, MAX_CONTROL_INTERVAL_SECONDS)
                )
                and np.all(np.abs(requested_tracking_delta) <= tracking_limits)
                and np.array_equal(
                    np.clip(goal, self.lower_limits, self.upper_limits),
                    goal,
                )
            )
            if exact_target_is_safe:
                # Reuse the preregistered bytes after independently confirming
                # every rate, tracking, and calibrated-position constraint.
                command = goal.copy()
        if (zero_displacement_hold or exact_precompiled) and not _same_float64_bytes(
            command, goal
        ):
            if zero_displacement_hold:
                subject = "Zero-displacement hold"
            elif goal is requested:
                subject = "Precompiled exact target"
            else:
                subject = "Precompiled exact target with its gravity lead"
            raise PhysicalGatewayError(
                subject
                + " would require rate limiting, clamping, or correction; "
                "the current sample was not sent."
            )
        hold = self._retained_start
        if hold is not None:
            handoff_started = self._verify_retained_start(hold, command)
        command_call_started_monotonic = self.clock()
        sent = action_vector(
            self._send_follower_action(_position_dict(command), observed_at=park_observed_at)
        )
        command_call_completed_monotonic = self.clock()
        if (zero_displacement_hold or exact_precompiled) and not _same_float64_bytes(
            sent, goal
        ):
            raise PhysicalGatewayError(
                "Gateway did not report the exact "
                + ("hold target" if zero_displacement_hold else "precompiled target")
                + " as sent; torque will be released."
            )
        if advanced_compensator is not None:
            self.gravity_lag_compensator = advanced_compensator
        actual = self._motion_read("follower position", self.follower.get_observation)
        if hold is not None:
            handoff = self.arm_goal_readback["handoff"]
            feedback_at = self.clock()
            handoff["feedback_at"] = feedback_at
            handoff["feedback"] = actual.tolist()
            self._check_startup_timing(handoff_started, feedback_at, "retained hold feedback")
            sent_counts = self._sync_hold_goal_counts(sent)
            if sent_counts != self._sync_hold_goal_counts(command):
                raise PhysicalGatewayError("Sent goal differed from the checked handoff target.")
            # The first stationary callback can move the target from the
            # retained bank to the encoder seed. Keep watching that hold.
            continuing_hold = sent_counts == hold.goals or sent_counts == hold.origin_goals
            if continuing_hold:
                after_hold = handoff["after_hold"] = {"phase": "retained hold feedback"}
                hold.check_loaded(actual, after_hold)
                hold.observed_at = feedback_at
        if self.sync_route is not None:
            self.sync_route.check_observation(actual)
            self.sync_route_anchor = actual.copy()
        position_read_completed_monotonic = self.clock()
        if hold is not None:
            self._verify_handoff_result(handoff, handoff_started)
        _finite(sent, "follower command")

        requested_sent_delta = goal - sent
        requested_sent_delta[4] = shortest_delta_degrees(
            float(goal[4]),
            float(sent[4]),
        )
        rate_limited_joints = np.abs(requested_sent_delta) > 1e-6
        rate_limited = bool(np.any(rate_limited_joints))
        self.consecutive_rate_limited = (
            self.consecutive_rate_limited + 1 if rate_limited else 0
        )
        previous = self.previous_actual
        sent_actual_delta = sent - actual
        sent_actual_delta[4] = shortest_delta_degrees(
            float(sent[4]),
            float(actual[4]),
        )
        stall_thresholds = np.asarray(
            [BODY_STALL_ERROR_DEG] * 5 + [GRIPPER_STALL_ERROR],
            dtype=np.float64,
        )
        stall_candidates = np.abs(sent_actual_delta) > stall_thresholds
        # A fitting residual cannot distinguish a sagging joint from one
        # obstructed inside its predicted lag. Keep that interpretation as
        # counterfactual telemetry only. It must not affect the watchdog.
        gravity_lifting_lead: np.ndarray | None = None
        gravity_excess_error: np.ndarray | None = None
        gravity_shadow_excluded: list[str] | None = None
        if self.gravity_lag_model is not None:
            model = self.gravity_lag_model
            gravity_lifting_lead = self._gravity_lag(
                lambda: model.lifting_lead_degrees(actual)
            )
            gravity_excess_error = sent_actual_delta - gravity_lifting_lead
            pinned = np.abs(sent_actual_delta) >= (
                tracking_limits - STALL_PINNED_MARGIN_DEG
            )
            # Instantaneous body-joint candidates the proposed model would
            # suppress, NOT the result of a second time-windowed watchdog.
            shadow_excluded = (
                stall_candidates & (np.abs(gravity_excess_error) <= stall_thresholds)
                & ~pinned
            )
            gravity_shadow_excluded = [
                joint for joint, excluded in zip(
                    ROBOT_JOINTS[:5], shadow_excluded[:5], strict=True,
                ) if excluded
            ]
        # A position-controlled gripper is expected to retain an object at a
        # steady offset from its requested closed position. Treating that
        # contact deflection as a motion stall releases every joint and drops
        # the grasp even while the arm is tracking normally. Keep the
        # deflection observable, but reserve the torque-off stall guard for
        # body joints; bus-read and tracking-error guards still fail closed for
        # the gripper.
        gripper_contact_hold = bool(stall_candidates[5])
        stall_candidates[5] = False
        stall_directions = np.sign(sent_actual_delta)
        stall_durations = np.zeros(6, dtype=np.float64)
        for index, candidate in enumerate(stall_candidates.tolist()):
            if not candidate:
                self.stall_started_at[index] = np.nan
                self.stall_anchor_actual[index] = actual[index]
                self.stall_command_direction[index] = 0.0
                self.consecutive_stall_samples[index] = 0
                continue
            progress = abs(actual[index] - self.stall_anchor_actual[index])
            if index == 4:
                progress = abs(
                    shortest_delta_degrees(
                        float(actual[index]),
                        float(self.stall_anchor_actual[index]),
                    )
                )
            direction_changed = (
                self.stall_command_direction[index] != 0.0
                and stall_directions[index] != self.stall_command_direction[index]
            )
            if (
                np.isnan(self.stall_started_at[index])
                or direction_changed
                or progress >= MIN_PROGRESS_DEG
            ):
                self.stall_started_at[index] = elapsed_seconds
                self.stall_anchor_actual[index] = actual[index]
                self.stall_command_direction[index] = stall_directions[index]
                self.consecutive_stall_samples[index] = 1
            else:
                self.consecutive_stall_samples[index] += 1
            stall_durations[index] = max(
                0.0,
                elapsed_seconds - float(self.stall_started_at[index]),
            )
        stalled_joints = stall_candidates & (stall_durations >= STALL_WARNING_SECONDS)
        stalled = bool(np.any(stalled_joints))
        if np.any(stall_durations >= STALL_TIMEOUT_SECONDS):
            raise PhysicalGatewayError(
                "Follower made no measurable progress toward a commanded joint for "
                f"{STALL_TIMEOUT_SECONDS:.1f} seconds; the caller must release torque."
            )

        now = self.clock()
        dt = max(now - (self.previous_time or now), 1e-6)
        actual_delta = actual - previous
        actual_delta[4] = shortest_delta_degrees(
            float(actual[4]),
            float(previous[4]),
        )
        velocity = actual_delta / dt
        current, current_stale, current_refreshed = self._runtime_current(
            elapsed_seconds
        )
        sample_completed_monotonic = self.clock()
        self.previous_actual = actual.copy()
        self.previous_command = sent.copy()
        self.previous_elapsed_seconds = elapsed_seconds
        self.previous_time = now
        if hold is not None:
            if not continuing_hold:
                self._retained_start = None
            else:
                # Only adopt the new bank after verifying the dispatch.
                hold.goals = sent_counts
                hold.pending = False
        return {
            "elapsed_seconds": elapsed_seconds,
            **({"retained_handoff": handoff} if hold is not None else {}),
            "leader_target_degrees": leader.tolist(),
            "leader_relative_delta": relative_delta.tolist(),
            "follower_requested_degrees": requested.tolist(),
            "follower_command_degrees": sent.tolist(),
            "follower_actual_position_degrees": actual.tolist(),
            "follower_actual_velocity_degrees_s": velocity.tolist(),
            "leader_follower_error_degrees": sent_actual_delta.tolist(),
            "selected_piece_pose_world": None,
            "continuous_target_pose_world": None,
            "pose_inputs_available": False,
            "available_motor_current_raw": current,
            "current_telemetry_hz": self.current_telemetry_hz,
            "current_telemetry_elapsed_seconds": self.current_telemetry_elapsed,
            "current_telemetry_sample_age_seconds": (
                None
                if self.current_telemetry_elapsed is None
                else max(0.0, elapsed_seconds - self.current_telemetry_elapsed)
            ),
            "current_telemetry_stale": current_stale,
            "current_telemetry_refreshed_this_sample": current_refreshed,
            "current_telemetry_missed_samples": self.current_telemetry_missed_samples,
            "observability_timestamps": {
                "clock_source": "python_time_monotonic_same_host_process",
                "sample_started_monotonic_seconds": sample_started_monotonic,
                "leader_read_completed_monotonic_seconds": (
                    leader_read_completed_monotonic
                ),
                "follower_command_call_started_monotonic_seconds": (
                    command_call_started_monotonic
                ),
                "follower_command_call_completed_monotonic_seconds": (
                    command_call_completed_monotonic
                ),
                "follower_position_read_completed_monotonic_seconds": (
                    position_read_completed_monotonic
                ),
                "current_read_started_monotonic_seconds": (
                    self.current_telemetry_read_started_monotonic
                    if current_refreshed
                    else None
                ),
                "current_read_completed_monotonic_seconds": (
                    self.current_telemetry_read_completed_monotonic
                    if current_refreshed
                    else None
                ),
                "sample_completed_monotonic_seconds": sample_completed_monotonic,
                "actuator_application_or_ack_timestamp_available": False,
                "device_clock_synchronized": False,
            },
            "bus_read_retries_this_sample": (
                self.bus_read_retries_total - retries_before
            ),
            "bus_read_retries_total": self.bus_read_retries_total,
            "physical_follower_torque_enabled": True,
            "safety_clamped": rate_limited,
            "rate_limited": rate_limited,
            "consecutive_rate_limited_samples": self.consecutive_rate_limited,
            "command_rate_limits_per_second": rate_limits.tolist(),
            "tracking_error_limits": tracking_limits.tolist(),
            "control_dt_seconds": min(control_dt, MAX_CONTROL_INTERVAL_SECONDS),
            "stalled": stalled,
            "stalled_joints": [
                joint
                for joint, is_stalled in zip(
                    ROBOT_JOINTS,
                    stalled_joints.tolist(),
                    strict=True,
                )
                if is_stalled
            ],
            "consecutive_stall_samples_by_joint": {
                joint: int(count)
                for joint, count in zip(
                    ROBOT_JOINTS,
                    self.consecutive_stall_samples,
                    strict=True,
                )
            },
            "stall_duration_seconds_by_joint": {
                joint: float(duration)
                for joint, duration in zip(
                    ROBOT_JOINTS,
                    stall_durations,
                    strict=True,
                )
            },
            "gripper_contact_hold": gripper_contact_hold,
            "gripper_contact_deflection": float(abs(sent_actual_delta[5])),
            "gravity_shadow_excluded_stall_candidate_joints": gravity_shadow_excluded,
            "gravity_lifting_lead_degrees": (
                None if gravity_lifting_lead is None else gravity_lifting_lead.tolist()
            ),
            "gravity_excess_error_degrees": (
                None if gravity_excess_error is None else gravity_excess_error.tolist()
            ),
            "gravity_compensation_degrees": (
                None if gravity_compensation is None else gravity_compensation.tolist()
            ),
            "gravity_compensation_limited": gravity_compensation_limited,
            "zero_displacement_hold": zero_displacement_hold,
            "precompiled_exact_action": exact_precompiled,
            "zero_displacement_target_source": (
                "fresh_torque_off_follower_read_immediately_before_arming"
                if zero_displacement_hold
                else None
            ),
        }

    def sync_hold_anchor(self, measured: np.ndarray) -> np.ndarray:
        """Use the nearest legal wrist goal for the measured folded-rest take-up."""
        anchor = measured.copy()
        if (self.verify_arm_goal_readback
            and self.identity.follower_calibration_sha256 ==
                "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"
            and measured[1] < -100 and measured[2] > 90
            and self.lower_limits[3] - 4 * 360 / 4095 - 1e-9 <= measured[3] < self.lower_limits[3]):
            anchor[3] = self.lower_limits[3]
        return anchor

    def _verify_retained_start(self, hold: _RetainedStart, command: np.ndarray) -> float:
        """A repeated hold write can mask a dropped drive or a changed command.

        Check the bus after the controller callback and before sending even
        an unchanged target. Leave a failed attempt latched until close.
        """
        started = self.clock()
        phase = self.arm_goal_readback["handoff"] = {
            "read_started": started, "phase": "retained hold handoff",
            "candidate_raw": list(self._sync_hold_goal_counts(command).values()),
        }
        self.sync_route_anchor = self._read_retained_hold(hold, phase)
        hold.read_started = started
        return started

    def _read_retained_hold(self, hold: _RetainedStart, phase: dict[str, Any]) -> np.ndarray:
        if hold.pending:
            raise PhysicalGatewayError("Prior retained hold verification did not complete.")
        hold.pending = True
        self._check_startup_timing(hold.observed_at, phase["read_started"], phase["phase"])
        goals = self._checked_startup_raw_bank(phase, "Goal_Position")
        phase["goals_raw"] = [goals[j] for j in ROBOT_JOINTS]
        if goals != hold.goals:
            raise PhysicalGatewayError("Goal changed during retained hold.", details=phase)
        raw = self._checked_startup_raw_bank(phase, "Present_Position")
        phase["position_raw"] = [raw[j] for j in ROBOT_JOINTS]
        position = self._normalize_startup_position(raw)
        hold.check_loaded(position, phase)
        mask = self._checked_torque_bank(phase)
        phase["torque"] = [mask[j] for j in ROBOT_JOINTS]
        if phase["torque"] != [1] * len(ROBOT_JOINTS):
            raise PhysicalGatewayError("Torque changed during retained hold.", details=phase)
        return position

    def _verify_handoff_result(self, handoff: dict[str, Any], started: float) -> None:
        """Check the effect of the hold or first departure before another write can mask it."""
        phase = handoff["after_dispatch"] = {"read_started": self.clock()}
        self._check_startup_timing(handoff["feedback_at"], phase["read_started"], "handoff feedback")
        self._check_startup_timing(started, phase["read_started"], "handoff readback")
        mask = self._checked_torque_bank(phase)
        phase["torque_at"] = self.clock()
        phase["torque"] = [mask[j] for j in ROBOT_JOINTS]
        if phase["torque"] != [1] * len(ROBOT_JOINTS):
            raise PhysicalGatewayError("Torque changed after handoff command.", details=phase)
        self._check_startup_timing(phase["read_started"], phase["torque_at"], "handoff torque")
        self._check_startup_timing(started, phase["torque_at"], "handoff readback")
        goals = self._checked_startup_raw_bank(phase, "Goal_Position")
        phase["goals_raw"] = [goals[j] for j in ROBOT_JOINTS]
        phase["read_completed"] = self.clock()
        self._check_startup_timing(phase["torque_at"], phase["read_completed"], "handoff goal")
        self._check_startup_timing(started, phase["read_completed"], "handoff readback")
        if phase["goals_raw"] != handoff["candidate_raw"]:
            raise PhysicalGatewayError("Goal echo differs after handoff command.", details=phase)

    def encoded_goal(self, target: np.ndarray) -> np.ndarray:
        """Compare measured encoders with the goal the bus will actually encode.

        Two different floating-point setpoints can map to the same register.
        The conversion is local and performs no I/O.
        """
        _finite(target, "follower goal")
        if np.any(target < self.lower_limits) or np.any(target > self.upper_limits):
            raise PhysicalGatewayError("Goal outside calibrated limits before encoding.")
        return self._normalize_startup_position(self._sync_hold_goal_counts(target))

    def _sync_hold_goal_counts(self, target: np.ndarray) -> dict[str, int]:
        bus = self.follower.bus
        motor_ids = {joint: bus.motors[joint].id for joint in ROBOT_JOINTS}
        encoded = bus._unnormalize({
            motor_ids[joint]: float(value)
            for joint, value in zip(ROBOT_JOINTS, target, strict=True)
        })
        return {joint: encoded[motor_id] for joint, motor_id in motor_ids.items()}

    def _sync_hold_raw_bank(self, register: str) -> dict[str, int]:
        values = self.follower.bus.sync_read(register, normalize=False, num_retry=0)
        if not isinstance(values, dict) or set(values) != set(ROBOT_JOINTS) or any(
            type(value) is not int for value in values.values()
        ):
            raise PhysicalGatewayError(f"Incomplete or invalid raw startup {register} readback.")
        return values

    def _capture_startup_read(self, phase, register, read, *, ids=None):
        from .torque_readback import STARTUP_REGISTER_BYTES, capture_reply, inspect_reply

        bus = self.follower.bus
        port = getattr(bus, "port_handler", None)
        if not hasattr(port, "readPort"):
            # Injected fixtures do not use the serial SDK.
            return read()
        if ids is None:
            ids = [bus.motors[joint].id for joint in ROBOT_JOINTS]
        report = {"register": register, "ids": ids}
        phase.setdefault("register_replies", []).append(report)
        if register == "Torque_Enable" and len(ids) == len(ROBOT_JOINTS):
            phase["torque_reply"] = report
        try:
            with capture_reply(port, self.clock, report):
                return read()
        finally:
            if "rx_hex" in report:
                report.update(inspect_reply(
                    bytes.fromhex(report["rx_hex"]), ids, STARTUP_REGISTER_BYTES[register],
                ))

    def _checked_torque_bank(self, phase):
        """Validate the SDK's reply on the physical transport, even if it discards status."""
        from .torque_readback import decode_torque_bank

        bank = self._capture_startup_read(
            phase, "Torque_Enable", lambda: self._sync_hold_raw_bank("Torque_Enable"),
        )
        reply = phase.get("torque_reply")
        if reply is None:
            return bank
        try:
            bits = decode_torque_bank(bytes.fromhex(reply["rx_hex"]), reply["ids"])
        except ValueError as error:
            raise PhysicalGatewayError(str(error)) from error
        if bits != [bank[j] for j in ROBOT_JOINTS]:
            raise PhysicalGatewayError("Decoded torque status differs from sync read.")
        return bank

    def _checked_startup_raw_bank(self, phase, register):
        """Reject malformed group replies even if the SDK decoded six values."""
        bank = self._capture_startup_read(
            phase, register, lambda: self._sync_hold_raw_bank(register),
        )
        if "register_replies" in phase:
            self._verify_startup_payload(phase["register_replies"][-1], [bank[j] for j in ROBOT_JOINTS])
        return bank

    @staticmethod
    def _verify_startup_payload(reply, expected):
        if reply["issue"] or reply["truncated"]:
            raise PhysicalGatewayError(f"Invalid {reply['register']} wire reply: {reply['issue']}.")
        values = [int.from_bytes(bytes.fromhex(frame["payload_hex"]), "little") for frame in reply["frames"]]
        if values != expected:
            raise PhysicalGatewayError(f"Decoded {reply['register']} differs from wire reply.")

    def _normalize_startup_position(self, raw):
        bus = self.follower.bus
        ids = [bus.motors[joint].id for joint in ROBOT_JOINTS]
        if any(not 0 <= count <= 4095 for count in raw.values()):
            raise PhysicalGatewayError("Startup position is outside the single-turn encoder range.")
        units = bus._normalize(dict(zip(ids, (raw[j] for j in ROBOT_JOINTS), strict=True)))
        position = np.asarray([units[motor_id] for motor_id in ids], dtype=np.float64)
        if not np.isfinite(position).all() or self._sync_hold_goal_counts(position) != raw:
            raise PhysicalGatewayError("Raw follower position is outside calibration or not exactly representable.")
        return position

    @staticmethod
    def _check_startup_timing(started, completed, stage):
        if (not np.isfinite([started, completed]).all()
                or not 0 <= completed - started <= MAX_CONTROL_INTERVAL_SECONDS):
            raise PhysicalGatewayError(f"Stale or invalid startup observation during {stage}.")

    def _verify_individual_torque(self, phase, expected):
        # A group reply can stop after the first ID at engagement. Read each
        # motor directly first. Never recover or retry an incomplete response.
        bus = self.follower.bus
        entries = phase["individual_torque"] = []
        for joint in ROBOT_JOINTS:
            entry = {"joint": joint, "start": self.clock()}
            entries.append(entry)
            value = self._capture_startup_read(
                entry, "Torque_Enable",
                lambda: bus.read("Torque_Enable", joint, normalize=False, num_retry=0),
                ids=[bus.motors[joint].id],
            )
            entry.update(value=value, end=self.clock())
            if type(value) is not int or value != expected:
                raise PhysicalGatewayError(f"Unexpected torque state for {joint}.")
            if "register_replies" in entry:
                self._verify_startup_payload(entry["register_replies"][-1], [value])
            if entry["end"] - entries[0]["start"] > 0.015:
                raise PhysicalGatewayError("Individual torque verification exceeded 15 ms.")

    def check_disarmed_bus(self, samples, count=32):
        """Bounded diagnostic. Only repeat torque OFF and read status. No goals or enables."""
        if (type(count) is not int or not 1 <= count <= 64 or self.connected
                or not self.exclusive_bus or not self.require_initial_follower_torque_off
                or self.configure_devices or not self.verify_arm_goal_readback
                or not getattr(self.leader.bus, "in_process_command_source", False)):
            raise PhysicalGatewayError("Require a fresh, exclusive digital follower.")
        self._connect_torque_off()
        try:
            for i in range(count):
                entry = {"index": i, "before": {}, "after": {}}
                samples.append(entry)
                if any(self._checked_torque_bank(entry["before"]).values()):
                    raise PhysicalGatewayError("Unexpected active drive before OFF test.")
                self.follower.bus.sync_write("Torque_Enable", 0, normalize=False, num_retry=0)
                entry["off_completed"] = self.clock()
                self._verify_individual_torque(entry, 0)
                if any(self._checked_torque_bank(entry["after"]).values()):
                    raise PhysicalGatewayError("Unexpected active drive after OFF test.")
                self.sleep(0.02)
        finally:
            self.close()

    def _activate_verified_sync_hold(
        self,
        target: np.ndarray,
        *,
        expected_raw_goals: dict[str, int],
        goal_reused: bool = False,
        immediate_group_enable: bool = False,
        verify_goal_sync_before_enable: bool = False,
        pre_sync_raw_goals: dict[str, int] | None = None,
        before_enable=None,
        check_activation=None,
        check_loaded_diagnostic=None,
        check_alive=lambda: None,
    ) -> None:
        """Latch verified hold goals and engage the six axes as one group."""
        bus = self.follower.bus
        in_process_digital = (
            getattr(getattr(self.leader, "bus", None), "in_process_command_source", False) is True
        )
        digital_retained = goal_reused and before_enable is not None and in_process_digital
        digital_goal_sync = (
            not goal_reused and verify_goal_sync_before_enable
            and before_enable is not None and in_process_digital
        )
        digital_checked = digital_retained or digital_goal_sync
        if digital_checked and not (callable(check_activation) and callable(check_loaded_diagnostic)):
            raise PhysicalGatewayError("Digital startup requires bank and diagnostic travel checks.")
        trace = self.arm_goal_readback = {
            "requested": target.tolist(),
            "requested_raw": [expected_raw_goals[joint] for joint in ROBOT_JOINTS],
            "goal_reused": goal_reused,
            "goal_synchronized": digital_goal_sync,
            "phases": [],
        }

        def bank(phase, register, normalize=False):
            if digital_checked:
                values = self._checked_startup_raw_bank(phase, register)
                if normalize:
                    phase["position_raw"] = [values[j] for j in ROBOT_JOINTS]
                    return self._normalize_startup_position(values)
                return np.asarray([values[j] for j in ROBOT_JOINTS])
            values = self._capture_startup_read(
                phase, register,
                lambda: bus.sync_read(register, normalize=normalize, num_retry=0),
            )
            if set(values) != set(ROBOT_JOINTS) or not np.isfinite(list(values.values())).all():
                raise PhysicalGatewayError(f"Incomplete startup {register} readback.")
            return np.array([values[j] for j in ROBOT_JOINTS])

        def verify_phase(name):
            phase = {"phase": name, "time": self.clock()}
            trace["phases"].append(phase)
            digital = in_process_digital
            if digital and (goal_reused or verify_goal_sync_before_enable):
                if name == "activation_readback" and hasattr(getattr(bus, "port_handler", None), "readPort"):
                    self._verify_individual_torque(phase, 1)
                mask = self._checked_torque_bank(phase)
            else:
                mask = self._capture_startup_read(
                    phase, "Torque_Enable", lambda: self._sync_hold_raw_bank("Torque_Enable"),
                )
            torque = [mask[joint] for joint in ROBOT_JOINTS]
            phase["torque"] = torque
            # A goal packet can engage a subset of drives. Release on that
            # observation, before any position, goal, or diagnostic transaction.
            all_off, all_on = torque == [0] * 6, torque == [1] * 6
            if name in ("retained_goal", "pre_goal_sync") and not all_off:
                if digital_checked:
                    self._digital_startup_passive = False
                raise PhysicalGatewayError("Torque changed before staged group enable.", details=trace)
            if name == "activation_readback" and not all_on:
                raise PhysicalGatewayError("Group torque engagement failed.", details=trace)
            if not (all_off or all_on):
                raise PhysicalGatewayError("Partial torque engagement after hold goal.", details=trace)
            phase["position_read_started"] = self.clock()
            actual = bank(phase, "Present_Position", True)
            phase["position_read_completed"] = self.clock()
            phase["position"] = actual.tolist()
            if digital_checked and name == "activation_readback":
                self._check_startup_timing(
                    trace["enable_call_started"], phase["position_read_completed"], name,
                )
            residual = actual - target
            residual[4] = shortest_delta_degrees(actual[4], target[4])
            if (np.any(self.sync_hold_anchor(actual) < self.lower_limits) or np.any(actual > self.upper_limits)
                or np.max(np.abs(residual[:5])) > POST_HOLD_BODY_TOLERANCE_DEG
                or abs(residual[5]) > POST_HOLD_GRIPPER_TOLERANCE):
                raise PhysicalGatewayError(f"Startup hold failed during {name}: position outside hold bounds.", details=trace)
            if name == "activation_readback" and check_activation is not None:
                check_activation(actual, phase)
            goals_raw = (
                self._checked_startup_raw_bank(phase, "Goal_Position")
                if digital_checked
                else self._capture_startup_read(
                    phase, "Goal_Position", lambda: self._sync_hold_raw_bank("Goal_Position"),
                )
            )
            phase["goals_raw"] = [goals_raw[joint] for joint in ROBOT_JOINTS]
            phase["loaded_axes"] = []
            expected_phase_goals = (
                pre_sync_raw_goals
                if name == "pre_goal_sync" and pre_sync_raw_goals is not None
                else expected_raw_goals
            )
            if goals_raw != expected_phase_goals:
                raise PhysicalGatewayError(
                    f"Startup hold failed during {name}: raw goal echo differs.", details=trace
                )
            if digital_checked:
                self._check_startup_timing(phase["time"], self.clock(), name)
            ids = [bus.motors[joint].id for joint in ROBOT_JOINTS]
            goals = bus._normalize(dict(zip(ids, phase["goals_raw"], strict=True)))
            phase["goals"] = [goals[motor_id] for motor_id in ids]
            passive_diagnostics = digital_checked and all_off
            diagnostic_joints = ROBOT_JOINTS if passive_diagnostics else ("shoulder_lift", "elbow_flex", "wrist_flex")
            reread_events: list[dict[str, Any]] = []
            if passive_diagnostics and name in ("pre_goal_sync", "retained_goal"):
                phase["pre_enable_current_rereads"] = reread_events
            for joint in diagnostic_joints:
                diagnostic = self.read_motor_diagnostic_block(joint)
                phase["loaded_axes"].append(diagnostic)
                expected_joint_pos = (
                    phase["position_raw"][ROBOT_JOINTS.index(joint)]
                    if "position_raw" in phase
                    else None
                )
                if passive_diagnostics:
                    if diagnostic["status"]:
                        raise PhysicalGatewayError(f"Startup hold failed during {name}: {joint} status fault.", details=trace)
                    if diagnostic["async_write_flag"]:
                        raise PhysicalGatewayError(f"{joint} has a pending registered write.", details=trace)
                    if diagnostic["moving"] or diagnostic["velocity_raw"]:
                        raise PhysicalGatewayError(f"{joint} is moving before enable.", details=trace)
                    if diagnostic["load_raw"]:
                        self._digital_startup_passive = False
                        raise PhysicalGatewayError(f"{joint} reported drive output while disarmed.", details=trace)
                    if diagnostic["current_raw"]:
                        can_bounded_reread = (
                            name in ("pre_goal_sync", "retained_goal")
                            and diagnostic["current_raw"] == IDLE_CURRENT_ADC_NOISE_MAX_RAW
                            and len(reread_events) == 0
                            and expected_joint_pos is not None
                            and diagnostic["position_raw"] == expected_joint_pos
                        )
                        if not can_bounded_reread:
                            self._digital_startup_passive = False
                            raise PhysicalGatewayError(f"{joint} reported drive output while disarmed.", details=trace)
                        self._check_startup_timing(
                            diagnostic["started_monotonic"], diagnostic["completed_monotonic"], name,
                        )
                        self._check_startup_timing(phase["time"], self.clock(), name)
                        reread_entry: dict[str, Any] = {
                            "joint": joint,
                            "phase": name,
                            "initial_current_raw": diagnostic["current_raw"],
                            "initial_position_raw": diagnostic["position_raw"],
                        }
                        recheck_mask = self._checked_torque_bank(reread_entry)
                        reread_entry["torque_recheck"] = [recheck_mask[j] for j in ROBOT_JOINTS]
                        if reread_entry["torque_recheck"] != [0] * len(ROBOT_JOINTS):
                            self._digital_startup_passive = False
                            raise PhysicalGatewayError("Torque changed before staged group enable.", details=trace)
                        confirm = self.read_motor_diagnostic_block(joint)
                        phase["loaded_axes"].append(confirm)
                        reread_entry["confirm"] = confirm
                        reread_events.append(reread_entry)
                        if confirm["status"]:
                            raise PhysicalGatewayError(f"Startup hold failed during {name}: {joint} status fault.", details=trace)
                        if confirm["async_write_flag"]:
                            raise PhysicalGatewayError(f"{joint} has a pending registered write.", details=trace)
                        self._check_startup_timing(
                            confirm["started_monotonic"], confirm["completed_monotonic"], name,
                        )
                        self._check_startup_timing(phase["time"], self.clock(), name)
                        if confirm["moving"] or confirm["velocity_raw"]:
                            raise PhysicalGatewayError(f"{joint} is moving before enable.", details=trace)
                        if confirm["position_raw"] != expected_joint_pos:
                            raise PhysicalGatewayError(f"{joint} position changed during passive diagnostics.", details=trace)
                        if confirm["load_raw"] or confirm["current_raw"]:
                            self._digital_startup_passive = False
                            raise PhysicalGatewayError(f"{joint} reported drive output while disarmed.", details=trace)
                        diagnostic = confirm
                if diagnostic["status"]:
                    raise PhysicalGatewayError(f"Startup hold failed during {name}: {joint} status fault.", details=trace)
                if digital_checked:
                    if diagnostic["async_write_flag"]:
                        raise PhysicalGatewayError(f"{joint} has a pending registered write.", details=trace)
                    self._check_startup_timing(
                        diagnostic["started_monotonic"], diagnostic["completed_monotonic"], name,
                    )
                    self._check_startup_timing(phase["time"], self.clock(), name)
                    if all_on:
                        check_loaded_diagnostic(diagnostic)
                if all_off and diagnostic["load_raw"] != 0:
                    # Torque bits and drive duty are separate bus transactions.
                    # A goal write can start a drive between those observations.
                    raise PhysicalGatewayError(
                        f"Startup hold failed during {name}: {joint} reported drive output "
                        "after the all-off readback.", details=trace
                    )
            return all_off

        def enable_group():
            self.command_guard()
            if before_enable is not None:
                before_enable(trace["phases"][-1])
            trace["enable_call_started"] = self.clock()
            bus.sync_write("Torque_Enable", 1, normalize=False, num_retry=0)
            trace["enable_call_completed"] = self.clock()

        try:
            if digital_goal_sync:
                # Verified measured-pose goal synchronization: confirm the
                # disarmed state and passive diagnostics, write Goal_Position
                # equal to the exact measured Present_Position (treated as
                # potentially energizing via before_enable + goal_write_may_have_armed),
                # wait 20 ms for STS3215 firmware latch, abort immediately on
                # any mixed/partial torque mask, stale timing, or mismatched
                # Goal_Position echo before any explicit Torque_Enable=1, then
                # run full activation_readback.
                verify_phase("pre_goal_sync")
                self.command_guard()
                before_enable(trace["phases"][-1])
                trace["goal_write_started"] = self.clock()
                self._send_follower_action(_position_dict(target), observed_at=trace["phases"][-1]["time"])
                trace["goal_write_completed"] = self.clock()
                self.sleep(0.02)
                sync_phase = {"phase": "after_goal_sync", "time": self.clock()}
                trace["phases"].append(sync_phase)
                self._check_startup_timing(
                    trace["goal_write_started"], sync_phase["time"], "after_goal_sync",
                )
                sync_mask = self._checked_torque_bank(sync_phase)
                sync_phase["torque"] = [sync_mask[joint] for joint in ROBOT_JOINTS]
                all_off_sync = sync_phase["torque"] == [0] * len(ROBOT_JOINTS)
                all_on_sync = sync_phase["torque"] == [1] * len(ROBOT_JOINTS)
                if not (all_off_sync or all_on_sync):
                    raise PhysicalGatewayError(
                        "Partial torque engagement after hold goal.",
                        details=trace,
                    )
                synced_goals = self._checked_startup_raw_bank(sync_phase, "Goal_Position")
                sync_phase["goals_raw"] = [synced_goals[joint] for joint in ROBOT_JOINTS]
                if synced_goals != expected_raw_goals:
                    raise PhysicalGatewayError(
                        "Startup goal sync failed: raw goal echo differs before enable.",
                        details=trace,
                    )
                self._check_startup_timing(
                    trace["goal_write_started"], self.clock(), "after_goal_sync",
                )
                if all_on_sync:
                    trace["enable_call_started"] = trace["goal_write_started"]
                    trace["enable_call_completed"] = trace["goal_write_completed"]
                else:
                    pos_after_sync = self._checked_startup_raw_bank(sync_phase, "Present_Position")
                    sync_phase["position_read_completed"] = self.clock()
                    sync_phase["position_raw"] = [pos_after_sync[joint] for joint in ROBOT_JOINTS]
                    if pos_after_sync != expected_raw_goals:
                        raise PhysicalGatewayError(
                            "Follower position changed during goal synchronization.",
                            details=trace,
                        )
                    sync_phase["loaded_axes"] = []
                    for joint in ROBOT_JOINTS:
                        diagnostic = self.read_motor_diagnostic_block(joint)
                        sync_phase["loaded_axes"].append(diagnostic)
                        if diagnostic["load_raw"] or diagnostic["current_raw"]:
                            raise PhysicalGatewayError(
                                f"{joint} reported drive output after goal sync while disarmed.",
                                details=trace,
                            )
                        if diagnostic["moving"] or diagnostic["velocity_raw"]:
                            raise PhysicalGatewayError(
                                f"{joint} is moving after goal sync before enable.",
                                details=trace,
                            )
                        if diagnostic["status"]:
                            raise PhysicalGatewayError(
                                f"Startup hold failed during after_goal_sync: {joint} status fault.",
                                details=trace,
                            )
                        if diagnostic["async_write_flag"]:
                            raise PhysicalGatewayError(
                                f"{joint} has a pending registered write.",
                                details=trace,
                            )
                        if diagnostic["position_raw"] != expected_raw_goals[joint]:
                            raise PhysicalGatewayError(
                                "Follower position changed during goal synchronization.",
                                details=trace,
                            )
                        self._check_startup_timing(
                            diagnostic["started_monotonic"], diagnostic["completed_monotonic"], "after_goal_sync",
                        )
                    # Final pre-enable barrier immediately after diagnostics:
                    # recheck all-off torque mask, exact synced goals, exact
                    # stationary pose, liveness, and timing right before
                    # issuing explicit Torque_Enable=1.
                    pre_enable_sync_started = self.clock()
                    recheck_mask = self._checked_torque_bank(sync_phase)
                    sync_phase["pre_enable_torque"] = [recheck_mask[joint] for joint in ROBOT_JOINTS]
                    if sync_phase["pre_enable_torque"] != [0] * len(ROBOT_JOINTS):
                        raise PhysicalGatewayError(
                            "Partial torque engagement after hold goal."
                            if any(v == 0 for v in sync_phase["pre_enable_torque"])
                            else "Torque changed before staged group enable.",
                            details=trace,
                        )
                    recheck_goals = self._checked_startup_raw_bank(sync_phase, "Goal_Position")
                    sync_phase["pre_enable_goals_raw"] = [recheck_goals[joint] for joint in ROBOT_JOINTS]
                    if recheck_goals != expected_raw_goals:
                        raise PhysicalGatewayError(
                            "Startup goal sync failed: raw goal echo differs before enable.",
                            details=trace,
                        )
                    recheck_pos = self._checked_startup_raw_bank(sync_phase, "Present_Position")
                    sync_phase["pre_enable_position_raw"] = [recheck_pos[joint] for joint in ROBOT_JOINTS]
                    if recheck_pos != expected_raw_goals:
                        raise PhysicalGatewayError(
                            "Follower position changed during goal synchronization.",
                            details=trace,
                        )
                    check_alive()
                    self.command_guard()
                    dispatch_now = self.clock()
                    self._check_startup_timing(
                        pre_enable_sync_started, dispatch_now, "after_goal_sync",
                    )
                    self._check_startup_timing(
                        trace["goal_write_started"], dispatch_now, "after_goal_sync",
                    )
                    trace["enable_call_started"] = dispatch_now
                    bus.sync_write("Torque_Enable", 1, normalize=False, num_retry=0)
                    trace["enable_call_completed"] = self.clock()
                    self.sleep(0.02)
            elif not goal_reused and immediate_group_enable:
                # Feetech STS3215 servos asynchronously auto-enable PWM drive over a few
                # milliseconds after a Goal_Position write. Engage all six axes together
                # right after the goal write and allow firmware latch settle before
                # running full activation_readback (all_on, status==0, exact goal echo,
                # and <3 deg hold match).
                enable_group()
                self.sleep(0.02)
            elif verify_phase("retained_goal" if goal_reused else "after_goal"):
                enable_group()
            verify_phase("activation_readback")
            bus.sync_write("Lock", 1, normalize=False, num_retry=0)
            lock = trace["lock_readback"] = {}
            if not np.all(bank(lock, "Lock") == 1):
                raise PhysicalGatewayError("Servo lock readback failed.", details=trace)
        except Exception as startup_error:
            if not digital_checked:
                try:
                    self.close()
                except Exception as shutdown_error:
                    trace["shutdown_error"] = str(shutdown_error)
            fault_details = getattr(startup_error, "details", None)
            if fault_details is not None and fault_details is not trace:
                trace["fault_details"] = fault_details
            phase_name = trace["phases"][-1]["phase"] if trace["phases"] else "startup"
            trace["startup_error"] = str(startup_error)
            if "shutdown_error" not in trace and fault_details is trace:
                raise
            message = f"{phase_name}: {startup_error}"
            if "shutdown_error" in trace:
                message += f" Shutdown also failed: {trace['shutdown_error']}"
            raise PhysicalGatewayError(message, details=trace) from startup_error

    def synchronize_to_leader(self, *, route=None, check_alive=lambda: None) -> dict[str, Any]:
        """Ramp a nearby follower to the leader pose while retaining torque ownership."""

        self._connect_torque_off()
        leader = action_vector(self.leader.get_action())
        follower = action_vector(self.follower.get_observation())
        _finite(leader, "leader sync position")
        _finite(follower, "follower sync position")
        delta = leader - follower
        delta[4] = shortest_delta_degrees(float(leader[4]), float(follower[4]))
        maximum_body_delta = float(np.max(np.abs(delta[:5])))
        gripper_delta = float(abs(delta[5]))
        if route is None and (
            maximum_body_delta > SYNC_BODY_DELTA_LIMIT_DEG
            or gripper_delta > SYNC_GRIPPER_DELTA_LIMIT
        ):
            if maximum_body_delta > SYNC_BODY_DELTA_LIMIT_DEG:
                limiting_index = int(np.argmax(np.abs(delta[:5])))
                limiting_joint = ROBOT_JOINTS[limiting_index]
                mismatch = (
                    f"{limiting_joint} delta {abs(float(delta[limiting_index])):.1f}° "
                    f"(limit {SYNC_BODY_DELTA_LIMIT_DEG:.1f}°; "
                    f"leader {leader[limiting_index]:.1f}°, "
                    f"follower {follower[limiting_index]:.1f}°)"
                )
            else:
                limiting_joint = ROBOT_JOINTS[5]
                mismatch = (
                    f"gripper delta {gripper_delta:.1f} "
                    f"(limit {SYNC_GRIPPER_DELTA_LIMIT:.1f}; "
                    f"leader {leader[5]:.1f}, follower {follower[5]:.1f})"
                )
            raise PhysicalGatewayError(
                "Sync requires the arms to already be in roughly the same pose: "
                f"{mismatch}. Keep follower torque off, physically match "
                f"{limiting_joint}, then retry Sync.",
                details=_pose_diagnostics(
                    "sync_initial_pose",
                    leader=leader,
                    follower=follower,
                    limiting_joint=limiting_joint,
                ),
            )
        target = follower + delta
        calibrated_target = np.clip(target, self.lower_limits, self.upper_limits)
        if np.any(np.abs(calibrated_target - target) > 0.5):
            joint = int(np.argmax(np.abs(calibrated_target - target)))
            raise PhysicalGatewayError(
                f"Leader pose is outside the follower's calibrated range: {ROBOT_JOINTS[joint]} "
                f"requests {target[joint]:.1f}, allowed {self.lower_limits[joint]:.1f} to {self.upper_limits[joint]:.1f}. "
                f"Move the leader toward the follower's {follower[joint]:.1f} reading.",
                details=_pose_diagnostics(
                    "sync_calibrated_range",
                    leader=leader,
                    follower=follower,
                    requested_target_degrees=target.tolist(),
                    calibrated_target_degrees=calibrated_target.tolist(),
                ),
            )

        route_report = None
        duration = SYNC_DURATION_SECONDS
        if route is not None:
            if np.any(target < self.lower_limits) or np.any(target > self.upper_limits):
                raise PhysicalGatewayError("Leader target exceeds the follower's calibrated joint range.")
            route_report = route.check(follower, target, check_alive)
            self.sync_route = route
            self.sync_route_anchor = follower.copy()
            # Peak speed of a smoothstep is 1.5 times its average speed.
            duration = max(duration, 1.5 * max(maximum_body_delta, gripper_delta) / 10.0)
            for label, initial, read in (("leader", leader, self.leader.get_action),
                                         ("follower", follower, self.follower.get_observation)):
                current = self._motion_read(f"pre-hold {label}", read)
                shift = current - initial
                shift[4] = shortest_delta_degrees(float(current[4]), float(initial[4]))
                if max(abs(shift[:5])) > 1.0 or abs(shift[5]) > 2.0:
                    raise PhysicalGatewayError(f"The {label} moved while checking the alignment path. Hold it still and retry.")
        check_alive()
        torque = (self._sync_hold_raw_bank("Torque_Enable") if self.verify_arm_goal_readback
                  else self._read_optional("Torque_Enable"))
        if torque is not None and any(float(value) != 0.0 for value in torque.values()):
            raise PhysicalGatewayError("Follower torque was not off before sync.")
        measured_start = follower.copy()
        follower = self.sync_hold_anchor(measured_start)
        if self.verify_arm_goal_readback and (np.any(follower < self.lower_limits) or np.any(follower > self.upper_limits)):
            raise PhysicalGatewayError("Initial hold goal outside the calibrated range.")
        delta = target - follower
        if self.verify_arm_goal_readback:
            # Preserve the raw measured start independently of normalized reads
            # that can clip gripper counts. The separately admitted folded-wrist
            # adjustment belongs to the goal, not to the measured start.
            measured_raw = self._sync_hold_raw_bank("Present_Position")
            if measured_raw != self._sync_hold_goal_counts(measured_start):
                raise PhysicalGatewayError("Raw follower start changed or is not exactly representable.")
            expected_raw_goals = self._sync_hold_goal_counts(follower)
            reuse = self._sync_hold_raw_bank("Goal_Position") == expected_raw_goals
            if not reuse:
                self._send_follower_action(_position_dict(follower))
            self._activate_verified_sync_hold(
                follower, expected_raw_goals=expected_raw_goals, goal_reused=reuse
            )
        else:
            self._send_follower_action(_position_dict(follower))
            self._enable_follower_torque()
        self.torque_enabled = True
        self.sleep(HOLD_SETTLE_SECONDS)
        held = action_vector(self.follower.get_observation())
        _finite(held, "follower position after startup hold")
        hold_residual = follower - held
        hold_residual[4] = shortest_delta_degrees(follower[4], held[4])
        encoder_change = held - measured_start
        encoder_change[4] = shortest_delta_degrees(held[4], measured_start[4])
        hold_readback = {
            "follower_hold_start_degrees": measured_start.tolist(),
            "follower_hold_target_degrees": follower.tolist(),
            "follower_hold_actual_degrees": held.tolist(),
            "follower_hold_residual_degrees": hold_residual.tolist(),
            "follower_encoder_change_degrees": encoder_change.tolist(),
        }
        if self.arm_goal_readback is not None:
            self.arm_goal_readback["settled_hold"] = hold_readback
        body_index = int(np.argmax(np.abs(hold_residual[:5])))
        faults = []
        if abs(hold_residual[body_index]) > POST_HOLD_BODY_TOLERANCE_DEG:
            faults.append(
                f"{ROBOT_JOINTS[body_index]} target minus reading "
                f"{hold_residual[body_index]:+.2f}°, encoder change "
                f"{encoder_change[body_index]:+.2f}° since pre-arm"
            )
        if abs(hold_residual[5]) > POST_HOLD_GRIPPER_TOLERANCE:
            faults.append(
                f"gripper target minus reading {hold_residual[5]:+.2f} percentage points, "
                f"encoder change {encoder_change[5]:+.2f} points since pre-arm"
            )
        if faults:
            raise PhysicalGatewayError(
                "Follower startup hold missed its target. " + ". ".join(faults) + ".",
                details=_pose_diagnostics(
                    "sync_initial_hold", leader=leader, follower=held, **hold_readback
                ),
            )

        steps = max(1, round(duration * SYNC_COMMAND_HZ))
        previous = follower.copy()
        for index in range(1, steps + 1):
            check_alive()
            if route is not None:
                observed_leader = self._motion_read("alignment leader", self.leader.get_action)
                observed_follower = self._motion_read("alignment follower", self.follower.get_observation)
                leader_change = observed_leader - leader
                leader_change[4] = shortest_delta_degrees(float(observed_leader[4]), float(leader[4]))
                lag = observed_follower - previous
                lag[4] = shortest_delta_degrees(float(observed_follower[4]), float(previous[4]))
                if max(abs(leader_change[:5])) > SYNC_LEADER_MOTION_TOLERANCE_DEG or abs(leader_change[5]) > POST_HOLD_GRIPPER_TOLERANCE:
                    raise PhysicalGatewayError("Leader moved during alignment. Hold it still and retry.")
                if max(abs(lag[:5])) > BODY_TRACKING_ERROR_LIMIT_DEG or abs(lag[5]) > GRIPPER_TRACKING_ERROR_LIMIT:
                    raise PhysicalGatewayError("Follower stopped tracking the alignment path.")
            fraction = index / steps
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            command = follower + smooth * delta
            check_alive()
            self._send_follower_action(_position_dict(command))
            previous = command
            self.sleep(1.0 / SYNC_COMMAND_HZ)
        check_alive()
        self._send_follower_action(_position_dict(target))
        self.sleep(0.3)

        actual = action_vector(self.follower.get_observation())
        final_leader = action_vector(self.leader.get_action())
        leader_motion = final_leader - leader
        leader_motion[4] = shortest_delta_degrees(
            float(final_leader[4]),
            float(leader[4]),
        )
        if (
            float(np.max(np.abs(leader_motion[:5]))) > SYNC_LEADER_MOTION_TOLERANCE_DEG
            or abs(float(leader_motion[5])) > POST_HOLD_GRIPPER_TOLERANCE
        ):
            raise PhysicalGatewayError(
                "Leader moved during sync; torque released before accepting the pair.",
                details=_pose_diagnostics(
                    "sync_leader_motion",
                    leader=final_leader,
                    follower=actual,
                    leader_sync_start_degrees=leader.tolist(),
                    leader_motion_degrees=leader_motion.tolist(),
                ),
            )
        residual = target - actual
        residual[4] = shortest_delta_degrees(float(target[4]), float(actual[4]))
        maximum_residual = float(np.max(np.abs(residual[:5])))
        gripper_residual = float(abs(residual[5]))
        if (
            maximum_residual > SYNC_FINAL_TOLERANCE_DEG
            or gripper_residual > POST_HOLD_GRIPPER_TOLERANCE
        ):
            raise PhysicalGatewayError(
                "Follower did not reach the bounded sync target; torque released.",
                details=_pose_diagnostics(
                    "sync_final_residual",
                    leader=final_leader,
                    follower=actual,
                    follower_sync_target_degrees=target.tolist(),
                    follower_sync_residual_degrees=residual.tolist(),
                ),
            )
        registration = paired_pose_registration_report(final_leader, actual)
        return {
            "schema_version": GATEWAY_SCHEMA,
            "control_mode": "bounded_leader_pose_sync",
            "leader_port": self.identity.leader_port,
            "follower_port": self.identity.follower_port,
            "leader_calibration_sha256": self.identity.leader_calibration_sha256,
            "follower_calibration_sha256": self.identity.follower_calibration_sha256,
            "leader_sync_start_degrees": leader.tolist(),
            "leader_sync_final_degrees": final_leader.tolist(),
            "leader_sync_target_degrees": target.tolist(),
            "follower_sync_start_degrees": follower.tolist(),
            "follower_sync_actual_degrees": actual.tolist(),
            "maximum_sync_travel_degrees": maximum_body_delta,
            "maximum_sync_residual_degrees": maximum_residual,
            "sync_duration_seconds": duration,
            **({"route": route_report} if route is not None else {}),
            "sync_motion_commanded": maximum_body_delta > 0.25 or gripper_delta > 0.5,
            "physical_follower_torque_enabled": True,
            **registration,
        }

    def synchronize_and_arm(self, *, countdown_seconds: float = 3.0, route=None, check_alive=lambda: None) -> dict[str, Any]:
        """Sync, hold, count down, and register relative zero in one bus session."""

        if countdown_seconds < 0.0:
            raise PhysicalGatewayError("Countdown duration cannot be negative.")
        sync = self.synchronize_to_leader(route=route, check_alive=check_alive) if route is not None else self.synchronize_to_leader()
        sync_leader = np.asarray(sync["leader_sync_final_degrees"], dtype=np.float64)
        sync_follower = np.asarray(
            sync["follower_sync_actual_degrees"], dtype=np.float64
        )
        hold_target = np.asarray(sync["leader_sync_target_degrees"], dtype=np.float64)

        countdown_checks: list[dict[str, Any]] = []
        remaining = float(countdown_seconds)
        while remaining > 0.0:
            wait_seconds = min(1.0, remaining)
            self.sleep(wait_seconds)
            remaining -= wait_seconds
            check_alive()
            leader = self._motion_read(
                "countdown leader position", self.leader.get_action
            )
            follower = self._motion_read(
                "countdown follower position", self.follower.get_observation
            )
            leader_motion = leader - sync_leader
            leader_motion[4] = shortest_delta_degrees(
                float(leader[4]), float(sync_leader[4])
            )
            follower_drift = sync_follower - follower
            follower_drift[4] = shortest_delta_degrees(
                float(sync_follower[4]), float(follower[4])
            )
            check = {
                "remaining_seconds": remaining,
                "leader_degrees": leader.tolist(),
                "follower_degrees": follower.tolist(),
                "leader_motion_degrees": leader_motion.tolist(),
                "follower_hold_drift_degrees": follower_drift.tolist(),
            }
            countdown_checks.append(check)
            if (
                float(np.max(np.abs(leader_motion[:5])))
                > SYNC_LEADER_MOTION_TOLERANCE_DEG
                or abs(float(leader_motion[5])) > POST_HOLD_GRIPPER_TOLERANCE
            ):
                raise PhysicalGatewayError(
                    "Leader moved during the torque-held countdown; recording was not armed.",
                    details=_pose_diagnostics(
                        "countdown_leader_motion",
                        leader=leader,
                        follower=follower,
                        leader_sync_final_degrees=sync_leader.tolist(),
                        leader_motion_degrees=leader_motion.tolist(),
                        countdown_checks=countdown_checks,
                    ),
                )
            if (
                float(np.max(np.abs(follower_drift[:5])))
                > POST_HOLD_BODY_TOLERANCE_DEG
                or abs(float(follower_drift[5])) > POST_HOLD_GRIPPER_TOLERANCE
            ):
                raise PhysicalGatewayError(
                    "Follower drifted during the torque-held countdown; recording was not armed.",
                    details=_pose_diagnostics(
                        "countdown_follower_drift",
                        leader=leader,
                        follower=follower,
                        follower_sync_final_degrees=sync_follower.tolist(),
                        follower_hold_drift_degrees=follower_drift.tolist(),
                        countdown_checks=countdown_checks,
                    ),
                )
            self._send_follower_action(_position_dict(hold_target))

        registered_leader = self._motion_read(
            "pre-record leader position", self.leader.get_action
        )
        registered_follower = self._motion_read(
            "pre-record follower position", self.follower.get_observation
        )
        registration = paired_pose_registration_report(
            registered_leader, registered_follower
        )
        if not registration["paired_pose_registration_ready"]:
            raise PhysicalGatewayError(
                "Paired-pose registration changed during the torque-held countdown; "
                "recording was not armed.",
                details=_pose_diagnostics(
                    "pre_record_paired_pose_registration",
                    leader=registered_leader,
                    follower=registered_follower,
                    leader_sync_final_degrees=sync_leader.tolist(),
                    follower_sync_final_degrees=sync_follower.tolist(),
                    countdown_checks=countdown_checks,
                ),
            )

        self.leader_start = registered_leader
        self.follower_start = registered_follower
        self.previous_actual = registered_follower.copy()
        self.previous_command = registered_follower.copy()
        self.previous_elapsed_seconds = 0.0
        self.previous_time = self.clock()
        self._restart_gravity_compensation()
        self.stall_anchor_actual = registered_follower.copy()
        self.stall_started_at[:] = np.nan
        self.stall_command_direction[:] = 0.0
        return {
            **sync,
            "control_mode": "continuous_sync_countdown_relative_teleoperation",
            **self._gravity_lag_settings(),
            "server_owned_prestart_sequence": True,
            "single_gateway_session": True,
            "countdown_seconds": float(countdown_seconds),
            "countdown_checks": countdown_checks,
            "leader_registration_degrees": registered_leader.tolist(),
            "follower_registration_degrees": registered_follower.tolist(),
            "leader_to_follower_zero_offset_degrees": (
                registered_follower - registered_leader
            ).tolist(),
            "paired_pose_registered_before_recording": True,
            "physical_follower_torque_enabled": True,
            **registration,
        }

    def follow_single_axis(
        self,
        joint: str,
        targets_raw: list[int],
        *,
        start_raw: list[int],
        retained_goals_raw: list[int],
        original_caps: list[int],
        cap: int,
        corridor_raw: tuple[int, int],
        tracking_limit_counts: int,
        period_seconds: float,
        clearance_guard: Callable[[], dict[str, float]],
        activation_gate: Callable[[], Any] = lambda: None,
        bus_check: Callable[[Any], Any] = lambda _bus: None,
        on_sample: Callable[[dict[str, Any]], None] = lambda _row: None,
        panic: Callable[[str], None] = _announce_release_panic,
    ) -> dict[str, Any]:
        """Drive wrist roll through frozen raw targets; five peers stay off.

        After connection the serial transport passes only reads, torque-off
        and unlock, and this joint's enable, frozen goals and reviewed output
        limit, so no group or peer command can be sent. `clearance_guard`
        returns fresh camera stamps or raises; it runs before the stopped
        checks, at activation, every tick, before each change of direction and
        after release. `activation_gate` runs immediately before the first
        write that can energize. Each tick reads all six torque bits, goals,
        limits, encoders and health. A peer that turns on or moves more than
        one count, or any other fault, ends the run. Release is one unretried
        torque-off write to this joint before any telemetry, inside a host
        deadline; if all-off is not then read back, `panic` tells the operator
        at once. Returns a report and never raises once the bus is owned.
        """
        from .id6_retained_start import host_deadline

        index = ROBOT_JOINTS.index(joint) if joint in SINGLE_AXIS_JOINTS else -1
        targets = list(targets_raw)
        numbers = (*targets, *start_raw, *retained_goals_raw, *original_caps, cap,
                   *corridor_raw, tracking_limit_counts)
        if (index < 0 or not getattr(getattr(self.leader, "bus", None), "in_process_command_source", False)
                or not self.exclusive_bus or not self.require_initial_follower_torque_off
                or self.configure_devices or self.connected or not callable(clearance_guard)
                or any(type(value) is not int for value in numbers)
                or len(start_raw) != 6 or len(retained_goals_raw) != 6 or len(original_caps) != 6
                or len(corridor_raw) != 2 or len(targets) < 2 or targets[0] != start_raw[index]
                or max(abs(b - a) for a, b in zip(targets, targets[1:])) > SINGLE_AXIS_MAX_STEP_COUNTS
                or not corridor_raw[0] <= min(targets) <= max(targets) <= corridor_raw[1]
                or cap != SINGLE_AXIS_CAP or cap > original_caps[index]
                or not 0 < tracking_limit_counts <= SINGLE_AXIS_TRACKING_LIMIT_COUNTS
                or not 0.05 <= period_seconds <= 0.2):
            raise PhysicalGatewayError("Single-axis follow request is outside its reviewed form.")
        active = [0] * 6
        active[index] = 1
        report: dict[str, Any] = {
            "joint": joint, "status": "refused_before_power", "stopped": [], "samples": [],
            "phase_checks": [], "errors": [], "goal_writes": 0, "explicit_enable_writes": 0,
            "rejected_frames": 0, "write_frames": [], "cap": cap,
            "defensive_peer_writes": {
                "on_connect": "Torque_Enable=0 and Lock=0 to all six",
                "on_close": "Torque_Enable=0 and Lock=0 to all six",
                "all_release_after_unexpected_mask": False,
            },
            "release": {"after": [], "all_off_sampled": False, "immediate_all_off": False},
        }
        staged = False
        self._connect_torque_off()
        bus = self.follower.bus
        port = bus.port_handler
        transmit = port.writePort
        servo_id = bus.motors[joint].id
        frozen_goals, reviewed_caps = set(targets), {cap, original_caps[index]}

        def guarded_transmit(packet):
            frame = list(packet)
            if not single_axis_frame_allowed(frame, servo_id, frozen_goals, reviewed_caps):
                report["rejected_frames"] += 1
                raise PhysicalGatewayError("Transport refused a packet outside the frozen single-axis plan.")
            if frame[4] == 3:
                report["write_frames"].append(
                    [frame[2], frame[5], int.from_bytes(bytes(frame[6:-1]), "little")])
            return transmit(packet)

        port.writePort = guarded_transmit

        def recover_port():
            # A refused or timed-out SDK call can leave its busy bit set.
            port.is_using = False
            try:
                with host_deadline(self.clock, self.clock() + SINGLE_AXIS_RECOVER_SECONDS):
                    port.ser.reset_input_buffer()
            except Exception:
                pass
            port.is_using = False

        def bank(register):
            values = self._sync_hold_raw_bank(register)
            return [values[name] for name in ROBOT_JOINTS]

        last_goal = [retained_goals_raw[index]]
        limited = list(original_caps)
        limited[index] = cap

        def observe(target, caps, exact_start=True):
            row: dict[str, Any] = {"host_start_s": self.clock()}
            expected_torque = active if target is not None else [0] * 6
            row["torque"] = bank("Torque_Enable")
            if row["torque"] != expected_torque:
                raise PhysicalGatewayError(
                    f"Unexpected follower torque mask {row['torque']}.",
                    details={**row, "check": "torque_mask", "expected_torque": expected_torque},
                )
            goals = list(retained_goals_raw)
            goals[index] = last_goal[0] if target is None else target
            observed_goals = bank("Goal_Position")
            if observed_goals != goals:
                raise PhysicalGatewayError(
                    "A retained goal or output limit changed.",
                    details={**row, "check": "goal_position",
                             "expected_goals": goals, "observed_goals": observed_goals},
                )
            observed_caps = bank("Torque_Limit")
            if observed_caps != caps:
                raise PhysicalGatewayError(
                    "A retained goal or output limit changed.",
                    details={**row, "check": "torque_limit",
                             "expected_goals": goals, "observed_goals": observed_goals,
                             "expected_caps": list(caps), "observed_caps": observed_caps},
                )
            motors = [self.read_motor_diagnostic_block(name) for name in ROBOT_JOINTS]
            raw = [motor["position_raw"] for motor in motors]
            row.update(raw=raw, load=[m["load_raw"] for m in motors],
                       current=[m["current_raw"] for m in motors],
                       volts=[m["voltage_volts"] for m in motors],
                       speed=[int.from_bytes(bytes(m["data"][2:4]), "little") for m in motors],
                       effective_target=[int.from_bytes(bytes(m["data"][11:13]), "little") for m in motors],
                       host_end_s=self.clock())
            for i, motor in enumerate(motors):
                driven = i == index and target is not None
                if not driven and i != index and abs(raw[i] - start_raw[i]) > 1:
                    raise PhysicalGatewayError(
                        f"Unpowered {ROBOT_JOINTS[i]} moved; stopping.",
                        details={**row, "check": "peer_moved", "failed_joint": ROBOT_JOINTS[i],
                                 "failed_servo_id": motor["servo_id"], "start_raw": list(start_raw),
                                 "goals": observed_goals, "caps": observed_caps, "motors": motors},
                    )
                if (motor["status"] or motor["data"][8] or abs(motor["current_raw"]) > 50
                        or motor["temperature_c"] >= 50 or not 10.5 <= motor["voltage_volts"] <= 12.6
                        or (abs(motor["load_raw"]) > cap if driven else motor["moving"] or motor["load_raw"])):
                    failed_fields = []
                    if motor["status"]:
                        failed_fields.append("status")
                    if motor["data"][8]:
                        failed_fields.append("pending")
                    if abs(motor["current_raw"]) > 50:
                        failed_fields.append("current")
                    if motor["temperature_c"] >= 50:
                        failed_fields.append("temperature")
                    if not 10.5 <= motor["voltage_volts"] <= 12.6:
                        failed_fields.append("voltage")
                    if driven:
                        if abs(motor["load_raw"]) > cap:
                            failed_fields.append("load")
                    else:
                        if motor["moving"]:
                            failed_fields.append("moving")
                        if motor["load_raw"]:
                            failed_fields.append("load")
                    raise PhysicalGatewayError(
                        f"Health, pending-command or drive check failed at {ROBOT_JOINTS[i]}.",
                        details={**row, "check": "health_pending_or_drive", "failed_joint": ROBOT_JOINTS[i],
                                 "failed_servo_id": motor["servo_id"], "failed_fields": failed_fields,
                                 "driven": driven, "cap": cap, "goals": observed_goals,
                                 "caps": observed_caps, "motors": motors},
                    )
            row["goals"], row["caps"] = goals, list(caps)
            if target is None and exact_start and raw[index] != start_raw[index]:
                raise PhysicalGatewayError(
                    f"{joint} is not at its exact reviewed start.",
                    details={**row, "check": "exact_start", "failed_joint": joint,
                             "expected_start_raw": start_raw[index], "observed_raw": raw[index],
                             "motors": motors},
                )
            if not corridor_raw[0] <= raw[index] <= corridor_raw[1]:
                raise PhysicalGatewayError(
                    f"{joint} left its reviewed corridor.",
                    details={**row, "check": "corridor", "failed_joint": joint,
                             "corridor_raw": list(corridor_raw), "observed_raw": raw[index],
                             "motors": motors},
                )
            return row

        def direction_changes(tick):
            if tick == 0 or targets[tick] == targets[tick - 1]:
                return False
            step = targets[tick] - targets[tick - 1]
            earlier = next((targets[k] - targets[k - 1] for k in range(tick - 1, 0, -1)
                            if targets[k] != targets[k - 1]), 0)
            return earlier == 0 or (earlier > 0) != (step > 0)

        try:
            report["cameras_before"] = clearance_guard()
            report["bus"] = {"class": f"{type(bus).__module__}.{type(bus).__qualname__}",
                             "port": getattr(bus, "port", None), "check": bus_check(bus)}
            for expected_id, name in enumerate(ROBOT_JOINTS, 1):
                entry = self.follower.calibration[name]
                if entry.id != expected_id or bus.motors[name].id != expected_id or entry.drive_mode != 0:
                    raise PhysicalGatewayError("Servo IDs 1 to 6 do not match the joint names and calibration.")
            entry = self.follower.calibration[joint]
            if not entry.range_min <= corridor_raw[0] <= corridor_raw[1] <= entry.range_max:
                raise PhysicalGatewayError("Reviewed corridor is outside the calibrated range.")
            for register in ("Operating_Mode", "Acceleration", "Goal_Time", "Goal_Velocity"):
                if bank(register) != [0] * 6:
                    raise PhysicalGatewayError(f"Unexpected follower {register}.")
            report["stopped"].append(observe(None, list(original_caps)))
            staged = True
            report["cap_staging"] = self.set_stopped_torque_limit(joint, cap)
            report["stopped"].append(observe(None, limited))
            with host_deadline(self.clock, self.clock() + SINGLE_AXIS_RESERVE_SECONDS):
                # Camera liveness and operator freshness are judged at the first activating write.
                report["cameras_at_activation"] = clearance_guard()
                report["activation_gate"] = activation_gate()
                self.goal_write_may_have_armed = True
                report["status"] = "following"
                start = self.clock()
            end = start + len(targets) * period_seconds + SINGLE_AXIS_RESERVE_SECONDS
            for tick, target in enumerate(targets):
                due = start + tick * period_seconds
                while (remaining := due - self.clock()) > 0:
                    self.sleep(min(remaining, 0.005))
                if self.clock() - due > period_seconds:
                    raise PhysicalGatewayError("The controller fell behind its schedule.")
                # Serial writes have no timeout of their own: bound each powered tick, cameras
                # and bus together, as well as the whole program.
                with host_deadline(self.clock, min(due + 2 * period_seconds, end)):
                    cameras = clearance_guard()
                    if direction_changes(tick):
                        check = observe(targets[tick - 1], limited)
                        check.update(tick=tick, first_target=target, cameras=cameras)
                        report["phase_checks"].append(check)
                    if tick == 0 or target != targets[tick - 1]:
                        # Immediately before every changed goal: reduced limit, and only this joint on.
                        expected_mask = [0] * 6 if tick == 0 else active
                        observed_mask = bank("Torque_Enable")
                        if observed_mask != expected_mask:
                            raise PhysicalGatewayError(
                                "Torque mask or output limit changed before a goal write.",
                                details={"check": "pre_goal_torque_mask", "tick": tick, "target": target,
                                         "expected_torque": expected_mask, "observed_torque": observed_mask},
                            )
                        observed_limits = bank("Torque_Limit")
                        if observed_limits != limited:
                            raise PhysicalGatewayError(
                                "Torque mask or output limit changed before a goal write.",
                                details={"check": "pre_goal_torque_limit", "tick": tick, "target": target,
                                         "expected_caps": limited, "observed_caps": observed_limits},
                            )
                        report["goal_writes"] += 1
                        if tick == 0:
                            report["first_write_host_s"] = self.clock()
                        last_goal[0] = target
                        bus.write("Goal_Position", joint, target, normalize=False, num_retry=0)
                    if tick == 0:
                        # First goal can auto-enable ID5 between consecutive USB reads.
                        # Allow one firmware update before choosing the enable branch.
                        self.sleep(0.010)
                        clearance_guard()
                    if tick == 0 and bank("Torque_Enable") == [0] * 6:
                        # Some goal packets energize this firmware; enable only if this one did not,
                        # and only with the reduced limit, the staged goal and a healthy stopped bank.
                        report["pre_enable"] = observe(None, limited)
                        report["explicit_enable_writes"] += 1
                        bus.write("Torque_Enable", joint, 1, normalize=False, num_retry=0)
                    row = observe(target, limited)
                    row.update(t=tick * period_seconds, target=target, cameras=cameras)
                    report["samples"].append(row)
                    if abs(row["raw"][index] - target) > tracking_limit_counts:
                        raise PhysicalGatewayError(f"{joint} stopped tracking its target.")
                    on_sample(row)
            report["status"] = "completed"
        except BaseException as error:
            if report["status"] == "following":
                report["status"] = "fault"
            report["errors"].append(f"{type(error).__name__}: {error}")
            details = getattr(error, "details", None)
            if details is not None:
                report["failure_details"] = details
            report["interrupted"] = not isinstance(error, Exception)
        finally:
            release = report["release"]

            def release_once(label):
                # Priority release: one unretried torque-off write to this joint before any read.
                recover_port()
                try:
                    with host_deadline(self.clock, self.clock() + SINGLE_AXIS_RELEASE_SECONDS):
                        release[f"{label}_call_started"] = self.clock()
                        bus.write("Torque_Enable", joint, 0, normalize=False, num_retry=0)
                        release[f"{label}_call_completed"] = self.clock()
                        mask = bank("Torque_Enable")
                        release.setdefault("masks_after_release", []).append(mask)
                        if any(mask):
                            # Includes an unexpected peer: turn every motor off now.
                            report["defensive_peer_writes"]["all_release_after_unexpected_mask"] = True
                            bus.disable_torque(num_retry=0)
                            mask = bank("Torque_Enable")
                            release["masks_after_release"].append(mask)
                        if mask == [0] * 6:
                            release["immediate_all_off_host_s"] = self.clock()
                        return mask == [0] * 6
                except BaseException as error:
                    report["errors"].append(f"release {label}: {type(error).__name__}: {error}")
                    return False

            if self.goal_write_may_have_armed:
                release["immediate_all_off"] = release_once("priority")
                if not release["immediate_all_off"]:
                    # Tell the operator first, whatever the state of the USB link, then try once more.
                    release["panic_announced"] = True
                    try:
                        panic("Wrist-roll release is unverified. Operator: use the independent supply cutoff now.")
                    except Exception as error:
                        report["errors"].append(f"release: panic notice: {error}")
                    release["fallback_all_off"] = release_once("fallback")
                if release["immediate_all_off"] or release.get("fallback_all_off"):
                    recover_port()
                    try:
                        release["cameras_after_release"] = clearance_guard()
                    except Exception as error:
                        report["errors"].append(f"release: cameras: {error}")
            try:
                can_observe = (not self.goal_write_may_have_armed or release["immediate_all_off"]
                               or release.get("fallback_all_off"))
                if bus.is_connected and can_observe:
                    if report["samples"]:
                        release["last_powered_raw"] = report["samples"][-1]["raw"]
                    masks = []
                    for _ in range(SINGLE_AXIS_RELEASE_SAMPLES):
                        row = self._timed_raw_positions()
                        row["torque"] = bank("Torque_Enable")
                        masks.append(row["torque"])
                        release["after"].append(row)
                        if any(row["torque"]):
                            # Torque is on after release: tell the operator once and release again.
                            report["errors"].append(f"release: torque on after release: {row['torque']}")
                            if not release.get("panic_announced"):
                                release["panic_announced"] = True
                                try:
                                    panic("Follower torque is on after release. "
                                          "Operator: use the independent supply cutoff now.")
                                except Exception as error:
                                    report["errors"].append(f"release: panic notice: {error}")
                            release["reappeared_all_off"] = release_once("reappeared")
                            break
                        self.sleep(DIGITAL_RELEASE_SAMPLE_INTERVAL_SECONDS)
                    release["all_off_sampled"] = all(mask == [0] * 6 for mask in masks)
                    travel = [row["raw"] for row in release["after"]]
                    release["trajectory_in_corridor_and_peers_still"] = all(
                        corridor_raw[0] <= raw[index] <= corridor_raw[1]
                        and all(abs(raw[i] - start_raw[i]) <= 1 for i in range(6) if i != index)
                        for raw in travel)
                    if not release["trajectory_in_corridor_and_peers_still"]:
                        report["errors"].append("release: a joint left its reviewed band after torque-off.")
                    if release["all_off_sampled"]:
                        caps_now = limited if "cap_staging" in report else list(original_caps)
                        try:
                            release["stopped_after_release"] = observe(None, caps_now, exact_start=False)
                        except Exception as error:
                            report["errors"].append(f"release: stopped check: {error}")
                            details = getattr(error, "details", None)
                            if details is not None:
                                release["stopped_check_failure_details"] = details
                        if staged:
                            self.goal_write_may_have_armed = False
                            report["cap_restore"] = self.set_stopped_torque_limit(joint, original_caps[index])
                            release["stopped_after_restore"] = observe(
                                None, list(original_caps), exact_start=False)
            except Exception as error:
                recover_port()
                report["errors"].append(f"release: {type(error).__name__}: {error}")
            try:
                self.close()
            except Exception as error:
                report["errors"].append(f"close: {error}")
            port.writePort = transmit
        return report

    def _timed_raw_positions(self) -> dict[str, Any]:
        started = self.clock()
        raw = self._sync_hold_raw_bank("Present_Position")
        return {"read_started": started, "read_completed": self.clock(),
                "raw": [raw[joint] for joint in ROBOT_JOINTS]}

    def _checked_damping_raw_bank(
        self, phase: dict[str, Any], register: str, payload_bytes: int,
    ) -> dict[str, int]:
        """Validate wire replies for raw banks (including Torque_Enable=2 and Torque_Limit)."""
        from .torque_readback import capture_reply, inspect_reply

        bus = self.follower.bus
        port = getattr(bus, "port_handler", None)
        if not hasattr(port, "readPort"):
            return self._sync_hold_raw_bank(register)
        ids = [bus.motors[joint].id for joint in ROBOT_JOINTS]
        wire = {"register": register, "ids": ids}
        phase.setdefault("register_replies", []).append(wire)
        try:
            with capture_reply(port, self.clock, wire):
                bank = self._sync_hold_raw_bank(register)
        finally:
            if "rx_hex" in wire:
                wire.update(inspect_reply(bytes.fromhex(wire["rx_hex"]), ids, payload_bytes))
        self._verify_startup_payload(wire, [bank[joint] for joint in ROBOT_JOINTS])
        return bank

    def observe_elbow_damping(
        self,
        *,
        expected_identity: GatewayIdentity,
        expected_start_raw: tuple[int, ...] | list[int],
        expected_retained_goals_raw: tuple[int, ...] | list[int],
        expected_torque_limits_raw: tuple[int, ...] | list[int],
        limits: ElbowDampingLimits,
        route: Any,
        command_guard: Callable[[], Any] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        on_sample: Callable[[dict[str, Any]], None] = lambda _row: None,
        panic: Callable[[str], None] = _announce_release_panic,
    ) -> dict[str, Any]:
        """Run one bounded elbow-only damping observation from a connected stopped gateway.

        Uses FEETECH STS register 40 value 2 (damping) on elbow_flex (ID 3) only,
        with zero Goal_Position, Torque_Limit, Torque_Enable=1, or Torque_Enable=128
        writes. Fails closed with zero writes on any preflight failure. Never retries
        activation. Clean completion uses release_with_trace() where safe; any fault,
        lost ack, readiness loss, cancel, or timeout performs priority torque-off
        before any reads, verifies all-off, and closes through self.close().
        """
        if self._elbow_damping_attempted:
            raise PhysicalGatewayError(
                "Elbow damping observation allows only one attempt per gateway session."
            )
        if not isinstance(limits, ElbowDampingLimits):
            raise PhysicalGatewayError("Elbow damping requires an ElbowDampingLimits instance.")
        limits.validate()
        if not isinstance(expected_identity, GatewayIdentity) or expected_identity != self.identity:
            raise PhysicalGatewayError("Elbow damping gateway identity mismatch.")
        cal_sha = self.identity.follower_calibration_sha256
        if (
            not isinstance(self.identity.follower_port, str)
            or not self.identity.follower_port.strip()
            or not isinstance(cal_sha, str)
            or len(cal_sha) != 64
            or any(ch not in "0123456789abcdef" for ch in cal_sha.lower())
        ):
            raise PhysicalGatewayError("Elbow damping requires a valid follower identity and SHA-256.")

        bus = getattr(self.follower, "bus", None)
        leader_bus = getattr(self.leader, "bus", None)
        leader_is_digital = bool(getattr(leader_bus, "in_process_command_source", False))
        if (
            not self.connected
            or bus is None
            or not getattr(bus, "is_connected", False)
            or (not leader_is_digital and (leader_bus is None or not getattr(leader_bus, "is_connected", False)))
            or not self.exclusive_bus
            or not self.bus_pair_owned
            or not self.require_initial_follower_torque_off
            or self.configure_devices
            or self.torque_enabled
            or self.goal_write_may_have_armed
            or self._retained_start is not None
            or self.compensate_gravity_lag
            or self.gravity_lag_compensator is not None
            or not getattr(self.follower, "is_calibrated", False)
            or not getattr(self.leader, "is_calibrated", False)
        ):
            raise PhysicalGatewayError(
                "Elbow damping requires an already connected, exclusively owned, "
                "calibrated, fully stopped gateway."
            )
        if route is None or not all(
            callable(getattr(route, name, None))
            for name in ("check_observation", "check_power_transition", "check")
        ):
            raise PhysicalGatewayError("Elbow damping requires a real workcell route guard.")
        if self.sync_route is not None and self.sync_route is not route:
            raise PhysicalGatewayError("Conflicting sync_route is already installed on this gateway.")

        default_guard = getattr(self, "_default_command_guard", None)
        installed_guard = (
            self.command_guard
            if callable(self.command_guard) and self.command_guard is not default_guard
            else None
        )
        if command_guard is not None and (
            not callable(command_guard) or command_guard is default_guard
        ):
            raise PhysicalGatewayError("Elbow damping command_guard must be a real callable guard.")
        guards: list[Callable[[], Any]] = []
        if installed_guard is not None:
            guards.append(installed_guard)
        if command_guard is not None and command_guard is not installed_guard:
            guards.append(command_guard)
        if not guards:
            raise PhysicalGatewayError("Elbow damping requires a real caller-supplied command_guard.")
        if cancel_check is not None and not callable(cancel_check):
            raise PhysicalGatewayError("Elbow damping cancel_check must be callable when provided.")
        if not callable(on_sample) or not callable(panic):
            raise PhysicalGatewayError("Elbow damping callbacks must be callable.")

        def _validate_six_ints(values: Any, name: str, lo: int, hi: int) -> tuple[int, ...]:
            if not isinstance(values, (tuple, list)) or len(values) != 6:
                raise PhysicalGatewayError(f"Elbow damping {name} requires exactly six integers.")
            if any(type(v) is not int or not lo <= v <= hi for v in values):
                raise PhysicalGatewayError(f"Elbow damping {name} values must be integers in {lo}..{hi}.")
            return tuple(values)

        start_raw = _validate_six_ints(expected_start_raw, "expected_start_raw", 0, 4095)
        retained_goals_raw = _validate_six_ints(
            expected_retained_goals_raw, "expected_retained_goals_raw", 0, 4095
        )
        if abs(start_raw[2] - retained_goals_raw[2]) > RAW_TOLERANCE:
            raise PhysicalGatewayError("Retained elbow target is outside the restart tolerance.")
        torque_limits_raw = _validate_six_ints(
            expected_torque_limits_raw, "expected_torque_limits_raw", 0, 1000
        )

        calibration = getattr(self.follower, "calibration", None)
        motors_map = getattr(bus, "motors", None)
        if not isinstance(calibration, dict) or not isinstance(motors_map, dict):
            raise PhysicalGatewayError("Follower calibration and motor map are required.")
        for expected_id, joint in enumerate(ROBOT_JOINTS, 1):
            if joint not in calibration or joint not in motors_map:
                raise PhysicalGatewayError(f"Missing calibration or motor entry for {joint}.")
            entry = calibration[joint]
            if isinstance(entry, dict):
                cal_id = entry.get("id")
                drive_mode = entry.get("drive_mode")
                range_min = entry.get("range_min")
                range_max = entry.get("range_max")
            else:
                cal_id = getattr(entry, "id", None)
                drive_mode = getattr(entry, "drive_mode", None)
                range_min = getattr(entry, "range_min", None)
                range_max = getattr(entry, "range_max", None)
            if (
                cal_id != expected_id
                or getattr(motors_map[joint], "id", None) != expected_id
                or drive_mode != 0
                or type(range_min) is not int
                or type(range_max) is not int
                or not 0 <= range_min < range_max <= 4095
                or not range_min <= start_raw[expected_id - 1] <= range_max
            ):
                raise PhysicalGatewayError(
                    "Follower servo IDs 1..6, drive_mode=0, or calibrated bounds mismatch."
                )

        report: dict[str, Any] = {
            "schema_version": "sim2claw.elbow_damping_observation.v1",
            "joint": ELBOW_DAMPING_JOINT,
            "servo_id": ELBOW_DAMPING_SERVO_ID,
            "torque_mode_requested": FEETECH_TORQUE_DAMPING,
            "status": "refused_before_activation",
            "stop_reason": None,
            "may_have_armed": False,
            "damping_write_attempts": 0,
            "damping_acknowledged": False,
            "all_off_verified": False,
            "release_mode": None,
            "stopped_baseline": [],
            "samples": [],
            "write_frames": [],
            "rejected_frames": 0,
            "errors": [],
            "unresolved_faults": [],
            "panic_announced": False,
            "interrupted": False,
            "closed": False,
            "host_signal_timer_used": False,
            "expected_start_raw": list(start_raw),
            "expected_retained_goals_raw": list(retained_goals_raw),
            "expected_torque_limits_raw": list(torque_limits_raw),
            "limits": limits.to_dict(),
            "release": {},
        }

        guard_stop_kind: list[str | None] = [None]

        def live_guard() -> None:
            if cancel_check is not None:
                try:
                    cancelled = bool(cancel_check())
                except BaseException:
                    guard_stop_kind[0] = "cancelled"
                    raise
                if cancelled:
                    guard_stop_kind[0] = "cancelled"
                    raise PhysicalGatewayError("Elbow damping cancelled by caller.")
            for guard in guards:
                try:
                    guard()
                except BaseException:
                    guard_stop_kind[0] = "readiness_lost"
                    raise

        def guarded_sleep(duration_s: float, *, deadline: float | None = None) -> None:
            if duration_s <= 0.0:
                live_guard()
                return
            target = self.clock() + duration_s
            if deadline is not None:
                target = min(target, deadline)
            while True:
                live_guard()
                now = self.clock()
                if deadline is not None and now >= deadline:
                    raise TimeoutError("Elbow damping deadline reached during wait.")
                remaining = target - now
                if remaining <= 0.0:
                    return
                step = min(remaining, 0.005)
                self.sleep(step)
                after = self.clock()
                if not np.isfinite(after) or after <= now:
                    raise PhysicalGatewayError("Non-monotonic or stalled clock during elbow damping.")

        cal_lower, cal_upper = self._calibrated_position_limits()
        effective_lower = np.maximum(self.lower_limits, cal_lower)
        effective_upper = np.minimum(self.upper_limits, cal_upper)

        def observe_bank(
            *,
            active: bool,
            stage: str,
            baseline_volts: list[float] | None,
            start_pose: np.ndarray | None,
        ) -> dict[str, Any]:
            live_guard()
            started = self.clock()
            phase: dict[str, Any] = {"stage": stage, "read_started_s": started}
            torque_map = (
                self._checked_damping_raw_bank(phase, "Torque_Enable", 1)
                if active
                else self._checked_torque_bank(phase)
            )
            torque = [torque_map[j] for j in ROBOT_JOINTS]
            expected_torque = (
                [0, 0, FEETECH_TORQUE_DAMPING, 0, 0, 0] if active else [0] * 6
            )
            if torque != expected_torque:
                raise PhysicalGatewayError(
                    f"Unexpected follower Torque_Enable mask {torque}; expected {expected_torque}.",
                    details={"stage": stage, "observed_torque": torque, "expected_torque": expected_torque},
                )
            if not leader_is_digital:
                leader_torque = leader_bus.sync_read("Torque_Enable", normalize=False, num_retry=0)
                if (
                    not isinstance(leader_torque, dict)
                    or set(leader_torque) != set(ROBOT_JOINTS)
                    or any(type(v) is not int or v != 0 for v in leader_torque.values())
                ):
                    raise PhysicalGatewayError("Leader bus must remain torque-off during elbow damping.")
            if not active:
                modes = self._checked_damping_raw_bank(phase, "Operating_Mode", 1)
                if [modes[j] for j in ROBOT_JOINTS] != [0] * 6:
                    raise PhysicalGatewayError("All follower motors must remain in Operating_Mode=0.")
            goals_map = self._checked_damping_raw_bank(phase, "Goal_Position", 2)
            goals = [goals_map[j] for j in ROBOT_JOINTS]
            if goals != list(retained_goals_raw):
                raise PhysicalGatewayError(
                    "Follower retained Goal_Position bank changed.",
                    details={"stage": stage, "expected_goals": list(retained_goals_raw), "observed_goals": goals},
                )
            caps_map = self._checked_damping_raw_bank(phase, "Torque_Limit", 2)
            caps = [caps_map[j] for j in ROBOT_JOINTS]
            if caps != list(torque_limits_raw):
                raise PhysicalGatewayError(
                    "Follower Torque_Limit cap bank changed.",
                    details={"stage": stage, "expected_caps": list(torque_limits_raw), "observed_caps": caps},
                )
            pos_map = self._checked_damping_raw_bank(phase, "Present_Position", 2)
            bank_raw = [pos_map[j] for j in ROBOT_JOINTS]
            motors = [self.read_motor_diagnostic_block(j) for j in ROBOT_JOINTS]
            completed = self.clock()
            if (
                not np.isfinite([started, completed]).all()
                or not 0.0 <= completed - started <= limits.max_read_age_s
            ):
                raise PhysicalGatewayError(
                    f"Stale or non-monotonic observation during {stage}.",
                    details={"stage": stage, "read_started_s": started, "read_completed_s": completed},
                )
            diag_raw = [m["position_raw"] for m in motors]
            row: dict[str, Any] = {
                "stage": stage,
                "read_started_s": started,
                "read_completed_s": completed,
                "torque": torque,
                "goals": goals,
                "caps": caps,
                "raw": bank_raw,
                "diag_raw": diag_raw,
                "load": [m["load_raw"] for m in motors],
                "current": [m["current_raw"] for m in motors],
                "velocity": [m["velocity_raw"] for m in motors],
                "voltage": [m["voltage_volts"] for m in motors],
                "temperature_c": [m["temperature_c"] for m in motors],
                "moving": [m["moving"] for m in motors],
                "status": [m["status"] for m in motors],
                "motors": motors,
            }
            if not active:
                if bank_raw != list(start_raw) or diag_raw != list(start_raw):
                    raise PhysicalGatewayError(
                        "Follower raw positions do not match exact reviewed stationary start.",
                        details=row,
                    )
            else:
                for idx in range(6):
                    bound = (
                        limits.max_elbow_travel_counts
                        if idx == ELBOW_DAMPING_INDEX
                        else limits.max_peer_drift_counts
                    )
                    if (
                        abs(bank_raw[idx] - start_raw[idx]) > bound
                        or abs(diag_raw[idx] - start_raw[idx]) > bound
                    ):
                        raise PhysicalGatewayError(
                            f"{ROBOT_JOINTS[idx]} exceeded reviewed raw travel bound ({bound}).",
                            details=row,
                        )
            for idx, motor in enumerate(motors):
                active_elbow = active and idx == ELBOW_DAMPING_INDEX
                failed: list[str] = []
                if motor["status"] != 0:
                    failed.append("status")
                if motor["async_write_flag"] != 0:
                    failed.append("async_write_flag")
                if motor["temperature_c"] > limits.max_temperature_c:
                    failed.append("temperature")
                if not limits.min_voltage_volts <= motor["voltage_volts"] <= limits.max_voltage_volts:
                    failed.append("voltage")
                if (
                    baseline_volts is not None
                    and motor["voltage_volts"] < baseline_volts[idx] - limits.max_voltage_drop_volts
                ):
                    failed.append("voltage_drop")
                if active_elbow:
                    if abs(motor["load_raw"]) > limits.max_elbow_abs_load_raw:
                        failed.append("elbow_load")
                    if abs(motor["current_raw"]) > limits.max_elbow_abs_current_raw:
                        failed.append("elbow_current")
                    if abs(motor["velocity_raw"]) > limits.max_elbow_abs_velocity_raw:
                        failed.append("elbow_velocity")
                    if not limits.allow_elbow_moving_flag and motor["moving"] != 0:
                        failed.append("elbow_moving")
                else:
                    if motor["moving"] != 0:
                        failed.append("moving")
                    if motor["velocity_raw"] != 0:
                        failed.append("velocity")
                    if motor["load_raw"] != 0:
                        failed.append("load")
                    if abs(motor["current_raw"]) > limits.max_peer_abs_current_raw:
                        failed.append("peer_current")
                if failed:
                    raise PhysicalGatewayError(
                        f"Motor check failed at {ROBOT_JOINTS[idx]}: {', '.join(failed)}.",
                        details={**row, "failed_joint": ROBOT_JOINTS[idx], "failed_fields": failed},
                    )
            actual = self._normalize_startup_position(pos_map)
            if np.any(actual < effective_lower) or np.any(actual > effective_upper):
                raise PhysicalGatewayError(
                    "Observed follower pose is outside calibrated limits.", details=row,
                )
            row["position_degrees"] = actual.tolist()
            route.check_observation(actual)
            route.check_power_transition(actual, actual, live_guard)
            anchor_pose = actual if start_pose is None else start_pose
            route.check(anchor_pose, actual, live_guard)
            if active and diag_raw != bank_raw:
                diag_actual = self._normalize_startup_position(
                    dict(zip(ROBOT_JOINTS, diag_raw, strict=True))
                )
                if np.any(diag_actual < effective_lower) or np.any(diag_actual > effective_upper):
                    raise PhysicalGatewayError(
                        "Diagnostic follower pose is outside calibrated limits.", details=row,
                    )
                route.check_observation(diag_actual)
                route.check_power_transition(diag_actual, diag_actual, live_guard)
                route.check(anchor_pose, diag_actual, live_guard)
            live_guard()
            return row

        # Check live readiness before touching the transport or issuing any bus reads.
        try:
            live_guard()
        except Exception as exc:
            report["errors"].append(f"preflight: {type(exc).__name__}: {exc}")
            report["stop_reason"] = guard_stop_kind[0] or "preflight_failed"
            raise PhysicalGatewayError(str(exc), details=report) from exc

        port = getattr(bus, "port_handler", None)
        has_write_port = hasattr(port, "writePort")
        original_write_port = port.writePort if has_write_port else None
        damping_wire_write_armed = [False]

        def guarded_transmit(packet: Any) -> int:
            frame = list(packet)
            if not elbow_damping_frame_allowed(
                frame,
                servo_id=ELBOW_DAMPING_SERVO_ID,
                allow_damping_write=damping_wire_write_armed[0],
            ):
                report["rejected_frames"] += 1
                raise PhysicalGatewayError(
                    "Transport refused a packet outside the elbow-only damping allowlist."
                )
            if frame[4] == 3:
                report["write_frames"].append([frame[2], frame[5], frame[6]])
                if (
                    frame[2] == ELBOW_DAMPING_SERVO_ID
                    and frame[5] == FEETECH_TORQUE_ENABLE_ADDR
                    and frame[6] == FEETECH_TORQUE_DAMPING
                ):
                    damping_wire_write_armed[0] = False
            elif frame[4] == 0x83:
                report["write_frames"].append(["sync_write", frame[5], list(frame[7:-1])])
            assert original_write_port is not None
            return original_write_port(packet)

        if has_write_port:
            port.writePort = guarded_transmit

        def recover_port() -> None:
            if port is None:
                return
            try:
                if hasattr(port, "is_using"):
                    port.is_using = False
                ser = getattr(port, "ser", None)
                if ser is not None and hasattr(ser, "reset_input_buffer"):
                    budget = min(float(limits.release_timeout_s), SINGLE_AXIS_RECOVER_SECONDS)
                    with _bounded_host_deadline(
                        self.clock, self.clock() + budget, label="port recovery", timer_state=report,
                    ):
                        ser.reset_input_buffer()
            except BaseException:
                pass
            try:
                if hasattr(port, "is_using"):
                    port.is_using = False
            except BaseException:
                pass

        def notify_panic(message: str) -> None:
            if report["panic_announced"]:
                return
            report["panic_announced"] = True
            report["release"]["panic_announced"] = True
            try:
                panic(message)
            except BaseException as exc:
                report["errors"].append(f"panic notice: {type(exc).__name__}: {exc}")

        may_have_armed = False
        try:
            # Preflight: read-only, zero writes on any failure.
            try:
                first = observe_bank(
                    active=False,
                    stage="preflight_baseline_1",
                    baseline_volts=None,
                    start_pose=None,
                )
                report["stopped_baseline"].append(first)
                baseline_volts = list(first["voltage"])
                start_pose = np.asarray(first["position_degrees"], dtype=np.float64)
                guarded_sleep(limits.stationary_check_interval_s)
                second = observe_bank(
                    active=False,
                    stage="preflight_baseline_2",
                    baseline_volts=baseline_volts,
                    start_pose=start_pose,
                )
                report["stopped_baseline"].append(second)
                baseline_volts = [
                    min(a, b) for a, b in zip(baseline_volts, second["voltage"], strict=True)
                ]
                live_guard()
                boundary_now = self.clock()
                if (
                    not np.isfinite(boundary_now)
                    or not 0.0 <= boundary_now - second["read_started_s"] <= limits.max_read_age_s
                ):
                    raise PhysicalGatewayError("Preflight baseline became stale before activation.")
            except Exception as exc:
                report["errors"].append(f"preflight: {type(exc).__name__}: {exc}")
                report["stop_reason"] = guard_stop_kind[0] or "preflight_failed"
                details = getattr(exc, "details", None)
                if details is not None:
                    report["failure_details"] = details
                raise PhysicalGatewayError(str(exc), details=report) from exc

            # Single activation boundary: irreversible once entered; never retried.
            self._elbow_damping_attempted = True
            self.goal_write_may_have_armed = True
            self._digital_startup_passive = False
            may_have_armed = True
            report["may_have_armed"] = True
            report["damping_write_attempts"] = 1
            activation_started = self.clock()
            report["activation_started_s"] = activation_started
            report["status"] = "damping_active"
            observation_end = activation_started + limits.observation_duration_s
            hard_observation_deadline = (
                activation_started + limits.active_deadline_s - limits.release_timeout_s
            )

            clean_completion = False
            fault_occurred = False
            try:
                with _bounded_host_deadline(
                    self.clock,
                    hard_observation_deadline,
                    label="elbow damping observation",
                    timer_state=report,
                ):
                    damping_wire_write_armed[0] = True
                    try:
                        bus.write(
                            "Torque_Enable",
                            ELBOW_DAMPING_JOINT,
                            FEETECH_TORQUE_DAMPING,
                            normalize=False,
                            num_retry=0,
                        )
                    finally:
                        damping_wire_write_armed[0] = False
                    ack_time = self.clock()
                    report["damping_acknowledged"] = True
                    report["damping_ack_s"] = ack_time
                    if (
                        not np.isfinite(ack_time)
                        or not 0.0 <= ack_time - activation_started <= limits.max_read_age_s
                    ):
                        raise PhysicalGatewayError(
                            "Damping write acknowledgement exceeded max_read_age_s."
                        )
                    last_sample_end = ack_time
                    while True:
                        now = self.clock()
                        if now >= hard_observation_deadline:
                            raise TimeoutError("Elbow damping active deadline reserve reached.")
                        if (
                            not np.isfinite(now)
                            or not 0.0 <= now - last_sample_end <= limits.max_read_age_s
                        ):
                            raise PhysicalGatewayError(
                                "Stale or non-monotonic interval between active damping samples."
                            )
                        row = observe_bank(
                            active=True,
                            stage="active_damping",
                            baseline_volts=baseline_volts,
                            start_pose=start_pose,
                        )
                        report["samples"].append(row)
                        on_sample(row)
                        last_sample_end = row["read_completed_s"]
                        if last_sample_end >= hard_observation_deadline:
                            raise TimeoutError("Elbow damping sample crossed active deadline reserve.")
                        if last_sample_end >= observation_end:
                            break
                        next_due = min(
                            row["read_started_s"] + limits.sample_interval_s,
                            observation_end,
                        )
                        wait_s = next_due - self.clock()
                        if wait_s > 0.0:
                            guarded_sleep(wait_s, deadline=hard_observation_deadline)
                    if not report["samples"]:
                        raise PhysicalGatewayError("No active damping sample was verified.")
                    clean_completion = True
            except BaseException as exc:
                fault_occurred = True
                report["interrupted"] = not isinstance(exc, Exception)
                report["errors"].append(f"active: {type(exc).__name__}: {exc}")
                details = getattr(exc, "details", None)
                if details is not None:
                    report["failure_details"] = details
                if not report["damping_acknowledged"]:
                    report["stop_reason"] = "damping_write_failed"
                elif guard_stop_kind[0] == "cancelled":
                    report["stop_reason"] = "cancelled"
                elif guard_stop_kind[0] == "readiness_lost":
                    report["stop_reason"] = "readiness_lost"
                elif report["interrupted"]:
                    report["stop_reason"] = "interrupted"
                elif isinstance(exc, TimeoutError):
                    report["stop_reason"] = "deadline_exceeded"
                else:
                    report["stop_reason"] = "fault"
            finally:
                damping_wire_write_armed[0] = False
                release = report["release"]

                def emergency_release_once(label: str) -> bool:
                    recover_port()
                    rel_started = self.clock()
                    rel_deadline = rel_started + float(limits.release_timeout_s)
                    try:
                        with _bounded_host_deadline(
                            self.clock,
                            rel_deadline,
                            label=f"emergency release {label}",
                            timer_state=report,
                        ):
                            release[f"{label}_started_s"] = rel_started
                            # Priority torque-off write BEFORE any reads.
                            try:
                                bus.write(
                                    "Torque_Enable",
                                    ELBOW_DAMPING_JOINT,
                                    FEETECH_TORQUE_OFF,
                                    normalize=False,
                                    num_retry=0,
                                )
                            except BaseException as write_exc:
                                report["errors"].append(
                                    f"release {label} elbow off: {type(write_exc).__name__}: {write_exc}"
                                )
                                if hasattr(bus, "sync_write"):
                                    try:
                                        bus.sync_write(
                                            "Torque_Enable",
                                            FEETECH_TORQUE_OFF,
                                            normalize=False,
                                            num_retry=0,
                                        )
                                    except BaseException as sync_exc:
                                        report["errors"].append(
                                            f"release {label} group off: {type(sync_exc).__name__}: {sync_exc}"
                                        )
                                try:
                                    bus.disable_torque(num_retry=0)
                                except BaseException as bulk_exc:
                                    report["errors"].append(
                                        f"release {label} disable_torque: {type(bulk_exc).__name__}: {bulk_exc}"
                                    )
                            release[f"{label}_write_completed_s"] = self.clock()
                            verify_phase: dict[str, Any] = {}
                            mask_map = self._checked_torque_bank(verify_phase)
                            mask = [mask_map[j] for j in ROBOT_JOINTS]
                            release.setdefault("masks_after_release", []).append(
                                {"label": label, "mask": mask}
                            )
                            if any(mask):
                                release["all_motor_escalation"] = True
                                if hasattr(bus, "sync_write"):
                                    try:
                                        bus.sync_write(
                                            "Torque_Enable",
                                            FEETECH_TORQUE_OFF,
                                            normalize=False,
                                            num_retry=0,
                                        )
                                    except BaseException as sync_exc:
                                        report["errors"].append(
                                            f"release {label} all-off sync_write: {type(sync_exc).__name__}: {sync_exc}"
                                        )
                                try:
                                    bus.disable_torque(num_retry=0)
                                except BaseException as bulk_exc:
                                    report["errors"].append(
                                        f"release {label} all-off disable_torque: {type(bulk_exc).__name__}: {bulk_exc}"
                                    )
                                verify_phase2: dict[str, Any] = {}
                                mask_map = self._checked_torque_bank(verify_phase2)
                                mask = [mask_map[j] for j in ROBOT_JOINTS]
                                release["masks_after_release"].append(
                                    {"label": f"{label}_all_off", "mask": mask}
                                )
                            completed_s = self.clock()
                            if not np.isfinite(completed_s) or completed_s > rel_deadline:
                                raise TimeoutError(f"emergency release {label} exceeded release_timeout_s.")
                            if mask == [0] * 6:
                                release[f"{label}_all_off_host_s"] = completed_s
                                return True
                            return False
                    except BaseException as rel_exc:
                        report["errors"].append(
                            f"release {label}: {type(rel_exc).__name__}: {rel_exc}"
                        )
                        release[f"{label}_error"] = f"{type(rel_exc).__name__}: {rel_exc}"
                        return False

                clean_trace_ok = False
                if (
                    clean_completion
                    and not fault_occurred
                    and report["damping_acknowledged"]
                    and self.connected
                    and bus.is_connected
                ):
                    report["release_mode"] = "release_with_trace"
                    trace: dict[str, Any] | None = None
                    clean_started = self.clock()
                    clean_deadline = clean_started + float(limits.clean_release_timeout_s)
                    clean_timed_out = False
                    try:
                        with _bounded_host_deadline(
                            self.clock,
                            clean_deadline,
                            label="clean release_with_trace",
                            timer_state=report,
                        ):
                            trace = self.release_with_trace()
                            release["trace"] = trace
                        if not np.isfinite(self.clock()) or self.clock() > clean_deadline:
                            clean_timed_out = True
                            report["errors"].append(
                                "clean release_with_trace: exceeded clean_release_timeout_s."
                            )
                    except BaseException as rel_exc:
                        clean_timed_out = isinstance(rel_exc, TimeoutError)
                        report["errors"].append(
                            f"clean release_with_trace: {type(rel_exc).__name__}: {rel_exc}"
                        )
                    clean_trace_ok = (
                        not clean_timed_out
                        and isinstance(trace, dict)
                        and trace.get("all_off_sampled") is True
                        and not trace.get("errors")
                        and not self.connected
                        and not bus.is_connected
                    )
                    if clean_trace_ok:
                        release["all_off_verified"] = True
                        report["all_off_verified"] = True
                        report["closed"] = True
                        report["status"] = "completed"
                        report["stop_reason"] = "completed"
                    else:
                        if isinstance(trace, dict) and trace.get("errors"):
                            report["errors"].extend(
                                f"release_with_trace: {err}" for err in trace["errors"]
                            )
                        if clean_timed_out:
                            report["unresolved_faults"].append("clean_release_timeout_exceeded")
                        report["release_mode"] = "release_with_trace_escalated_to_emergency"

                if not clean_trace_ok:
                    if report["release_mode"] is None:
                        report["release_mode"] = "emergency_release_before_reads"
                    bus_connected_before_emergency = bool(bus.is_connected)
                    priority_ok = False
                    fallback_ok = False
                    if bus_connected_before_emergency:
                        priority_ok = emergency_release_once("priority")
                        release["priority_all_off"] = priority_ok
                        if not priority_ok:
                            notify_panic(
                                "Elbow damping emergency release is unverified. "
                                "Operator: use the independent supply cutoff now."
                            )
                            fallback_ok = emergency_release_once("fallback")
                            release["fallback_all_off"] = fallback_ok
                    bus_connected_before_close = bool(bus.is_connected)
                    shutdown_release: dict[str, Any] = {"all_off_verified": False}
                    release["shutdown_release"] = shutdown_release
                    recover_port()
                    close_deadline = self.clock() + float(limits.release_timeout_s)
                    try:
                        with _bounded_host_deadline(
                            self.clock,
                            close_deadline,
                            label="gateway close",
                            timer_state=report,
                        ):
                            self.close(startup_release=shutdown_release)
                        if not np.isfinite(self.clock()) or self.clock() > close_deadline:
                            raise TimeoutError("gateway close exceeded release_timeout_s.")
                    except BaseException as close_exc:
                        msg = f"close: {type(close_exc).__name__}: {close_exc}"
                        report["errors"].append(msg)
                        report["unresolved_faults"].append(msg)
                    report["closed"] = not self.connected and not bus.is_connected
                    if bus_connected_before_close:
                        verified_off = bool(shutdown_release.get("all_off_verified"))
                    else:
                        verified_off = False
                    release["all_off_verified"] = verified_off
                    report["all_off_verified"] = verified_off
                    if not verified_off:
                        notify_panic(
                            "Elbow damping all-off state is unverified. "
                            "Operator: use the independent supply cutoff now."
                        )
                        report["unresolved_faults"].append("all_off_unverified")
                    if self.connected or bus.is_connected:
                        report["unresolved_faults"].append("gateway_not_closed")
                    if report["unresolved_faults"]:
                        report["status"] = "unresolved_fault"
                    elif report["stop_reason"] in ("cancelled", "readiness_lost", "interrupted"):
                        report["status"] = "stopped"
                    else:
                        report["status"] = "fault"
        finally:
            damping_wire_write_armed[0] = False
            if has_write_port and original_write_port is not None:
                port.writePort = original_write_port
            if not may_have_armed:
                # Defensive guarantee: preflight refusal never flips armed/attempted flags.
                pass
        return report

    def arm_digital_leader(
        self,
        *,
        route,
        check_alive=lambda: None,
        expected_start_raw: list[int] | tuple[int, ...] | None = None,
        expected_start_units: np.ndarray | None = None,
        expected_retained_raw: list[int] | None = None,
        preview_retained_raw: tuple[int, ...] | None = None,
        reuse_nearby_retained_goal: bool = False,
        sync_stale_goals_to_measured: bool = False,
        body_travel_limit_degrees: float = POST_HOLD_BODY_TOLERANCE_DEG,
        gripper_travel_limit: float = POST_HOLD_GRIPPER_TOLERANCE,
        trace_abort_release: bool = False,
    ) -> dict[str, Any]:
        """Hold the measured follower pose for an in-process digital leader.

        By default, engages against the verified retained bank without writing a
        goal (requiring retained goals within six counts of measured encoders).
        When ``sync_stale_goals_to_measured=True`` and retained goals exceed the
        six-count tolerance (or a bound parked preview differs by even one
        count), synchronizes all six Goal_Position registers to the
        exact measured pose and verifies every echo BEFORE any explicit
        Torque_Enable=1. Verify the group hold (raw goal echo, partial-engagement
        abort), then sample the loaded settle against the measured start. Any
        fault releases torque before it propagates.
        """
        seed = getattr(self.leader, "seed", None)
        if not getattr(getattr(self.leader, "bus", None), "in_process_command_source", False) or seed is None:
            raise PhysicalGatewayError("Digital-leader arming requires the in-process digital leader.")
        if sync_stale_goals_to_measured and reuse_nearby_retained_goal:
            raise PhysicalGatewayError("Cannot combine retained-goal reuse with stale-goal synchronization.")
        if (not self.exclusive_bus or not self.verify_arm_goal_readback
                or not self.require_initial_follower_torque_off or self.configure_devices
                or self.compensate_gravity_lag):
            raise PhysicalGatewayError(
                "Digital-leader arming requires exclusive ownership, verified goal readback, "
                "a torque-off start, and unmodified device configuration."
            )
        if route is None:
            raise PhysicalGatewayError("Digital-leader arming requires the workcell route guard.")
        if self.connected:
            raise PhysicalGatewayError("Digital-leader arming requires a fresh gateway session.")
        if (not np.isfinite(body_travel_limit_degrees) or not np.isfinite(gripper_travel_limit)
                or not 0.0 < body_travel_limit_degrees <= POST_HOLD_BODY_TOLERANCE_DEG
                or not 0.0 < gripper_travel_limit <= POST_HOLD_GRIPPER_TOLERANCE):
            raise PhysicalGatewayError("Startup travel limits may only tighten the reviewed hold tolerance.")
        self._connect_torque_off(passive=True)
        settle: list[dict[str, Any]] = []
        pre_enable = {}
        activation_attempted = False

        def read_startup(register, phase=pre_enable):
            return self._checked_startup_raw_bank(phase, register)

        def verify_off(message):
            mask = self._checked_torque_bank(pre_enable)
            if any(mask.values()):
                self._digital_startup_passive = False
                raise PhysicalGatewayError(message)
            return mask

        try:
            check_alive()
            initial_torque = verify_off("Follower torque was not off before digital-leader arming.")
            measured_raw = read_startup("Present_Position")
            measured = self._normalize_startup_position(measured_raw)
            if expected_start_units is not None:
                # Live Mirror reports degrees and jaw percent rounded to four
                # decimals. Allow rounding only, well below one encoder count.
                # verify_passive rechecks this same raw pose before enable.
                preview = np.asarray(expected_start_units, dtype=np.float64)
                if preview.shape != (6,) or not np.allclose(
                    preview, measured, rtol=0, atol=0.000051
                ):
                    raise PhysicalGatewayError(
                        "Follower differs from the pendant preview. Re-plan from fresh feedback."
                    )
            route.check_observation(measured)
            anchor = self.sync_hold_anchor(measured)
            if np.any(anchor < self.lower_limits) or np.any(anchor > self.upper_limits):
                raise PhysicalGatewayError("Measured follower pose is outside the calibrated powered range.")
            seed_raw = self._sync_hold_goal_counts(anchor)
            retained_raw = read_startup("Goal_Position")
            retained_bank = tuple(retained_raw[j] for j in ROBOT_JOINTS)
            assessment = pre_enable["startup_assessment"] = startup_assessment({
                "raw": [measured_raw[j] for j in ROBOT_JOINTS],
                "retained_goal_raw": list(retained_bank),
                "torque": [initial_torque[j] for j in ROBOT_JOINTS],
                "all_six_torque_off": not any(initial_torque.values()),
            })
            if preview_retained_raw is not None and (
                expected_start_raw is None or retained_bank != tuple(preview_retained_raw)
            ):
                raise PhysicalGatewayError("Follower retained goals differ from the passive preview.")
            if expected_retained_raw is not None and (
                not reuse_nearby_retained_goal
                or [retained_raw[j] for j in ROBOT_JOINTS] != list(expected_retained_raw)
            ):
                raise PhysicalGatewayError("The follower retained goals differ from the reviewed start.")
            sync_goals = sync_stale_goals_to_measured and (
                assessment["state"] == "goal_mismatch" or
                (preview_retained_raw is not None and assessment["state"] == "within_tolerance")
            )
            # A pendant preview without an alignment pair was an exact match.
            # Do not inherit a newly stale goal, even inside the reuse tolerance.
            if expected_start_units is not None and not sync_goals and retained_raw != measured_raw:
                raise PhysicalGatewayError("Follower goals changed since the pendant preview.")
            if sync_goals and seed_raw != measured_raw:
                raise PhysicalGatewayError("The hold seed differs from the measured encoders.")
            # Retained-only startup requires stored goals within six raw counts
            # (~0.53 deg) because bare Torque_Enable=1 without a goal write would
            # otherwise jump toward the stale goal. When sync_stale_goals_to_measured
            # is enabled, Goal_Position is synchronized to the exact measured pose
            # and all six echoes are verified before any explicit enable.
            if assessment["state"] == "goal_mismatch" and not sync_goals:
                raise PhysicalGatewayError(
                    "Retained hold exceeds six counts from the measured pose. "
                    + assessment["issue"]
                )
            if assessment["issue"] and not sync_goals:
                raise PhysicalGatewayError(assessment["issue"])
            hold = anchor
            target_raw_goals = seed_raw if sync_goals else retained_raw
            goal_reused = not sync_goals
            if goal_reused and retained_raw != seed_raw:
                bus = self.follower.bus
                ids = [bus.motors[j].id for j in ROBOT_JOINTS]
                units = bus._normalize({i: retained_raw[j] for i, j in zip(ids, ROBOT_JOINTS, strict=True)})
                hold = np.asarray([units[i] for i in ids], dtype=np.float64)
                if (not np.all(np.isfinite(hold)) or np.any(hold < self.lower_limits)
                        or np.any(hold > self.upper_limits)
                        or self._sync_hold_goal_counts(hold) != retained_raw):
                    raise PhysicalGatewayError("Retained hold is outside the calibrated command range.")
                if reuse_nearby_retained_goal:
                    anchor, seed_raw = hold, retained_raw
            limits = np.asarray([body_travel_limit_degrees] * 5 + [gripper_travel_limit])

            def check_travel(position, row, stage):
                travel = position - measured
                travel[4] = shortest_delta_degrees(float(position[4]), float(measured[4]))
                row["travel"] = travel.tolist()
                if np.any(np.abs(travel) > limits):
                    index = int(np.argmax(np.abs(travel) / limits))
                    raise PhysicalGatewayError(
                        f"Outside startup travel limits during {stage}: {ROBOT_JOINTS[index]} "
                        f"travelled {travel[index]:+.2f} from the measured start."
                    )

            def check_loaded(position, row):
                check_travel(position, row, row.get("phase", "loaded startup settle"))
                route.check_power_transition(position, position, check_alive)

            def check_loaded_diagnostic(row):
                # Apply the same travel limit to the extra encoder sample.
                # Its peers were not sampled simultaneously, so do not use
                # this single-axis observation as a pose for a route check.
                raw = dict(measured_raw)
                raw[row["joint"]] = row["position_raw"]
                check_travel(self._normalize_startup_position(raw), row, "activation diagnostic")

            check_travel(hold, pre_enable, "measured hold preview" if sync_goals else "retained hold preview")
            pre_enable["power_transition"] = route.check_power_transition(measured, hold, check_alive)
            seed(anchor)
            self.sync_route = route
            self.sync_route_anchor = measured.copy()
            check_alive()

            def verify_passive():
                started = self.clock()
                if read_startup("Goal_Position") != retained_raw:
                    raise PhysicalGatewayError("Follower retained goals changed before the first goal.")
                verify_off("Follower torque changed before the first goal.")
                final_raw = read_startup("Present_Position")
                pre_enable["last_passive_position_completed"] = self.clock()
                if final_raw != measured_raw or (
                    expected_start_raw is not None
                    and [final_raw[joint] for joint in ROBOT_JOINTS] != list(expected_start_raw)
                ):
                    raise PhysicalGatewayError(
                        "The follower is not at the exact reviewed start. No goal or enable was sent."
                    )
                self._check_startup_timing(started, pre_enable["last_passive_position_completed"], "passive readback")
                return started

            def before_enable(phase):
                nonlocal activation_attempted
                # A later matching bank cannot erase an intermediate excursion.
                if phase["position_raw"] != [measured_raw[j] for j in ROBOT_JOINTS]:
                    raise PhysicalGatewayError("Follower position changed during passive startup.")
                for row in phase["loaded_axes"]:
                    if row["position_raw"] != measured_raw[row["joint"]]:
                        raise PhysicalGatewayError(f"{row['joint']} position changed during passive diagnostics.")
                check_alive()
                started = verify_passive()
                check_alive()
                dispatch = self.clock()
                self._check_startup_timing(started, dispatch, "enable dispatch")
                self._check_startup_timing(phase["time"], dispatch, "passive diagnostics to enable dispatch")
                activation_attempted = True
                self._digital_startup_passive = False

            verify_passive()
            self._activate_verified_sync_hold(
                hold,
                expected_raw_goals=target_raw_goals,
                goal_reused=goal_reused,
                verify_goal_sync_before_enable=sync_goals,
                pre_sync_raw_goals=retained_raw if sync_goals else None,
                before_enable=before_enable,
                check_activation=check_loaded,
                check_loaded_diagnostic=check_loaded_diagnostic,
                check_alive=check_alive,
            )
            self.torque_enabled = True
            last_observed = self.arm_goal_readback["phases"][-1]["position_read_completed"]
            for index in range(DIGITAL_STARTUP_SETTLE_SAMPLES):
                row: dict[str, Any] = {"read_started": self.clock()}
                settle.append(row)
                self._check_startup_timing(last_observed, row["read_started"], "loaded settle")
                if index == DIGITAL_STARTUP_SETTLE_SAMPLES - 1:
                    if read_startup("Goal_Position", row) != target_raw_goals:
                        raise PhysicalGatewayError("Follower retained goals changed during the loaded settle.")
                mask = self._checked_torque_bank(row)
                row["torque"] = [mask[joint] for joint in ROBOT_JOINTS]
                if row["torque"] != [1] * 6:
                    raise PhysicalGatewayError("A follower drive dropped out during the loaded settle.")
                held_raw = read_startup("Present_Position", row)
                row["read_completed"] = self.clock()
                self._check_startup_timing(last_observed, row["read_completed"], "loaded settle")
                row["raw"] = [held_raw[joint] for joint in ROBOT_JOINTS]
                held = self._normalize_startup_position(held_raw)
                row["position"] = held.tolist()
                check_loaded(held, row)
                check_alive()
                last_observed = row["read_completed"]
                self._check_startup_timing(last_observed, self.clock(), "loaded settle acceptance")
                if index < DIGITAL_STARTUP_SETTLE_SAMPLES - 1:
                    self.sleep(DIGITAL_STARTUP_SAMPLE_INTERVAL_SECONDS)
        except BaseException as error:
            details = {"stage": "digital_leader_startup", "settle": settle, "pre_enable": pre_enable,
                       "activation_attempted": activation_attempted,
                       "arm_goal_readback": self.arm_goal_readback}
            try:
                release = None
                if activation_attempted and trace_abort_release and self.connected:
                    # Reuse the most recent already-captured position observation
                    # so ZERO bus reads occur before immediate group torque-off.
                    pre_abort_before: dict[str, Any] | None = None
                    if settle and isinstance(settle[-1].get("raw"), list) and settle[-1].get("read_completed") is not None:
                        pre_abort_before = {
                            "raw": list(settle[-1]["raw"]),
                            "read_completed": settle[-1]["read_completed"],
                        }
                    else:
                        for ph in reversed((self.arm_goal_readback or {}).get("phases") or []):
                            if (
                                isinstance(ph, Mapping)
                                and isinstance(ph.get("position_raw"), list)
                                and len(ph["position_raw"]) == 6
                                and ph.get("position_read_completed") is not None
                            ):
                                pre_abort_before = {
                                    "raw": list(ph["position_raw"]),
                                    "read_completed": ph["position_read_completed"],
                                }
                                break
                        if (
                            pre_abort_before is None
                            and pre_enable.get("last_passive_position_completed") is not None
                            and "measured_raw" in locals()
                        ):
                            pre_abort_before = {
                                "raw": [measured_raw[j] for j in ROBOT_JOINTS],
                                "read_completed": pre_enable["last_passive_position_completed"],
                            }
                    release = details["startup_abort_release"] = {"all_off_verified": False}
                    abort_trace = self._trace_after_immediate_group_off(
                        pre_abort_before=pre_abort_before,
                        startup_release=release,
                    )
                    details["startup_abort_release_trace"] = abort_trace
                else:
                    if not self._digital_startup_passive:
                        release = details["startup_abort_release"] = {"all_off_verified": False}
                    self.close(startup_release=release)
            except Exception as shutdown_error:
                details["shutdown_error"] = str(shutdown_error)
                if self.connected:
                    try:
                        fallback = details.setdefault("startup_abort_release", {"all_off_verified": False})
                        self.close(startup_release=fallback)
                    except Exception as close_error:
                        details["shutdown_error"] += f"; close: {close_error}"
            if not isinstance(error, Exception):
                raise
            raise PhysicalGatewayError(
                str(error) + (f" Shutdown also failed: {details['shutdown_error']}"
                              if "shutdown_error" in details else ""),
                details=details,
            ) from error
        self.leader_start = anchor.copy()
        self.follower_start = anchor.copy()
        self.zero_displacement_arm_target = anchor.copy()
        self.previous_actual = held.copy()
        self.sync_route_anchor = held.copy()
        self.previous_command = hold.copy()
        self.previous_elapsed_seconds = 0.0
        self.previous_time = last_observed
        # Both program origins start on the active hold bank (retained or
        # freshly synchronized to measured encoders). Verify before and after
        # dispatch through the first changed raw target.
        self._retained_start = _RetainedStart(
            dict(target_raw_goals), dict(seed_raw), check_loaded, last_observed,
        )
        self._restart_gravity_compensation()
        self.stall_anchor_actual = held.copy()
        self.stall_started_at[:] = np.nan
        self.stall_command_direction[:] = 0.0
        self.consecutive_stall_samples[:] = 0
        return {
            "schema_version": GATEWAY_SCHEMA,
            "control_mode": "digital_leader_exact_follow",
            "physical_leader_opened": False,
            "follower_port": self.identity.follower_port,
            "follower_calibration_sha256": self.identity.follower_calibration_sha256,
            "follower_start_raw": [measured_raw[joint] for joint in ROBOT_JOINTS],
            "follower_start_degrees": measured.tolist(),
            "retained_goal_raw_before": [retained_raw[joint] for joint in ROBOT_JOINTS],
            "retained_goal_reused": goal_reused,
            "goal_synchronized_to_measured": sync_goals,
            "digital_leader_seed_degrees": anchor.tolist(),
            "digital_leader_seed_raw": [seed_raw[joint] for joint in ROBOT_JOINTS],
            "body_travel_limit_degrees": float(body_travel_limit_degrees),
            "gripper_travel_limit": float(gripper_travel_limit),
            "arm_goal_readback": self.arm_goal_readback,
            "pre_enable": pre_enable,
            "loaded_settle": settle,
            "follower_calibrated_minimum": self.lower_limits.tolist(),
            "follower_calibrated_maximum": self.upper_limits.tolist(),
            "physical_follower_torque_enabled": True,
            **self._gravity_lag_settings(),
        }

    def _trace_after_immediate_group_off(
        self,
        *,
        pre_abort_before: dict[str, Any] | None,
        startup_release: dict[str, Any],
    ) -> dict[str, Any]:
        """Issue immediate single-packet group torque-off with ZERO prior bus reads,
        then verify torque-off and record the 121-sample post-disable release trace.
        """
        trace: dict[str, Any] = {
            "before": dict(pre_abort_before) if isinstance(pre_abort_before, Mapping) else None,
            "after": [],
            "errors": [],
            "all_off_sampled": False,
            "expected_samples": DIGITAL_RELEASE_OBSERVATION_SAMPLES,
            "immediate_group_off_first": True,
        }
        try:
            if self.connected:
                bus = self.follower.bus
                # Very first bus transaction on startup abort: single-packet group off.
                group_off_started = self.clock()
                trace["release_call_started"] = group_off_started
                startup_release["group_off_started"] = group_off_started
                try:
                    bus.sync_write("Torque_Enable", 0, normalize=False, num_retry=0)
                except Exception as error:
                    startup_release["group_off_error"] = str(error)
                    trace["errors"].append(f"group_off: {error}")
                startup_release["group_off_completed"] = self.clock()
                try:
                    bus.disable_torque(num_retry=BUS_READ_RETRIES)
                except Exception as error:
                    trace["errors"].append(f"disable_torque: {error}")
                trace["release_call_completed"] = self.clock()

                try:
                    first_mask = self._checked_torque_bank(startup_release)
                    startup_release["torque"] = [first_mask[j] for j in ROBOT_JOINTS]
                    startup_release["all_off_verified"] = startup_release["torque"] == [0] * 6
                    if not startup_release["all_off_verified"]:
                        raise PhysicalGatewayError(
                            "One or more drives still reported torque after startup abort."
                        )
                except Exception as error:
                    startup_release["verification_error"] = str(error)
                    trace["errors"].append(f"verification: {error}")
                    raise

                masks = []
                for sample in range(DIGITAL_RELEASE_OBSERVATION_SAMPLES):
                    if sample == DIGITAL_RELEASE_OBSERVATION_SAMPLES - 1:
                        goals = self._sync_hold_raw_bank("Goal_Position")
                        trace["retained_goal_raw"] = [goals[joint] for joint in ROBOT_JOINTS]
                    row = self._timed_raw_positions()
                    mask = self._sync_hold_raw_bank("Torque_Enable")
                    row["torque"] = [mask[joint] for joint in ROBOT_JOINTS]
                    masks.append(row["torque"])
                    trace["after"].append(row)
                    if any(row["torque"]):
                        raise PhysicalGatewayError("Torque remained enabled during release.")
                    self.sleep(DIGITAL_RELEASE_SAMPLE_INTERVAL_SECONDS)
                trace["all_off_sampled"] = bool(masks) and all(m == [0] * 6 for m in masks)
        except Exception as error:
            if not any(str(error) in item for item in trace["errors"]):
                trace["errors"].append(f"release trace: {error}")
        finally:
            try:
                self.close()
            except Exception as error:
                trace["errors"].append(f"close: {error}")
        if trace["before"] and trace["after"]:
            start = np.asarray(trace["before"]["raw"])
            rows = np.asarray([row["raw"] for row in trace["after"]])
            trace["peak_release_travel_counts"] = np.max(np.abs(rows - start), axis=0).tolist()
            trace["final_release_travel_counts"] = (rows[-1] - start).tolist()
        return trace

    def release_with_trace(self) -> dict[str, Any]:
        """Release through the normal shutdown, timing encoders around it.

        Records same-clock raw positions before the torque-off call and through
        the following interval, and the sampled torque bits. It always ends in
        close(). Absent or failed reads are reported, never taken as all-off.
        """
        trace: dict[str, Any] = {"before": None, "after": [], "errors": [],
                                 "all_off_sampled": False, "expected_samples": DIGITAL_RELEASE_OBSERVATION_SAMPLES}
        try:
            if self.connected:
                bus = self.follower.bus
                try:
                    trace["before"] = self._timed_raw_positions()
                except Exception as error:
                    trace["errors"].append(f"pre-release read: {error}")
                trace["release_call_started"] = self.clock()
                bus.disable_torque(num_retry=BUS_READ_RETRIES)
                trace["release_call_completed"] = self.clock()
                masks = []
                for sample in range(DIGITAL_RELEASE_OBSERVATION_SAMPLES):
                    if sample == DIGITAL_RELEASE_OBSERVATION_SAMPLES - 1:
                        goals = self._sync_hold_raw_bank("Goal_Position")
                        trace["retained_goal_raw"] = [goals[joint] for joint in ROBOT_JOINTS]
                    row = self._timed_raw_positions()
                    mask = self._sync_hold_raw_bank("Torque_Enable")
                    row["torque"] = [mask[joint] for joint in ROBOT_JOINTS]
                    masks.append(row["torque"])
                    trace["after"].append(row)
                    if any(row["torque"]):
                        raise PhysicalGatewayError("Torque remained enabled during release.")
                    self.sleep(DIGITAL_RELEASE_SAMPLE_INTERVAL_SECONDS)
                trace["all_off_sampled"] = bool(masks) and all(m == [0] * 6 for m in masks)
        except Exception as error:
            trace["errors"].append(f"release trace: {error}")
        finally:
            try:
                self.close()
            except Exception as error:
                trace["errors"].append(f"close: {error}")
        if trace["before"] and trace["after"]:
            start = np.asarray(trace["before"]["raw"])
            rows = np.asarray([row["raw"] for row in trace["after"]])
            trace["peak_release_travel_counts"] = np.max(np.abs(rows - start), axis=0).tolist()
            trace["final_release_travel_counts"] = (rows[-1] - start).tolist()
        return trace

    def close(self, *, startup_release: dict[str, Any] | None = None) -> None:
        self._retained_start = None
        self.sync_route = None
        self.sync_route_anchor = None
        errors: list[Exception] = []
        for device in (self.follower, self.leader):
            bus = getattr(device, "bus", None)
            if bus is None:
                continue
            may_release = (
                bus.is_connected and (not self.exclusive_bus or self.bus_pair_owned)
                and not self._digital_startup_passive
            )
            verify_release = may_release and device is self.follower and startup_release is not None
            if verify_release:
                try:
                    startup_release["group_off_started"] = self.clock()
                    bus.sync_write("Torque_Enable", 0, normalize=False, num_retry=0)
                    startup_release["group_off_completed"] = self.clock()
                except Exception as error:
                    startup_release["group_off_error"] = str(error)
            try:
                if may_release:
                    bus.disable_torque(num_retry=BUS_READ_RETRIES)
            except Exception as error:  # retain all shutdown attempts
                errors.append(error)
                # A per-motor failure in LeRobot's bulk helper stops its loop.
                # Still attempt release on every known motor before closing serial.
                motors = getattr(bus, "motors", {})
                if isinstance(motors, dict):
                    for joint in motors:
                        try:
                            bus.disable_torque(motors=joint, num_retry=BUS_READ_RETRIES)
                        except Exception as motor_error:
                            errors.append(motor_error)
            if verify_release:
                try:
                    mask = self._checked_torque_bank(startup_release)
                    startup_release["torque"] = [mask[j] for j in ROBOT_JOINTS]
                    startup_release["all_off_verified"] = startup_release["torque"] == [0] * 6
                    if not startup_release["all_off_verified"]:
                        raise PhysicalGatewayError("One or more drives still reported torque after startup abort.")
                except Exception as error:
                    errors.append(error)
                    startup_release["verification_error"] = str(error)
            try:
                if bus.is_connected:
                    bus.disconnect(False)
            except TypeError as error:
                try:
                    if self._digital_startup_passive:
                        errors.append(error)
                    elif bus.is_connected:
                        bus.disconnect()
                except Exception as error:
                    errors.append(error)
            except Exception as error:
                errors.append(error)
        self.bus_pair_owned = False
        self.torque_enabled = False
        self.goal_write_may_have_armed = False
        self._digital_startup_passive = False
        self.connected = False
        self.zero_displacement_arm_target = None
        self.live_anchored_setup_only = False
        if errors:
            raise PhysicalGatewayError(
                "Gateway shutdown reported: "
                + "; ".join(str(error) for error in errors)
            )


def inspect_physical_gateway(
    identity: GatewayIdentity,
    *,
    device_factory: DeviceFactory = _lerobot_devices,
) -> dict[str, Any]:
    gateway = SO101PhysicalGateway(
        identity,
        device_factory=device_factory,
        configure_devices=False,
    )
    try:
        report = gateway.open(enable_motion=False)
        report["passed"] = True
        return report
    finally:
        gateway.close()


# Feetech STS3215 Present_Current (registers 69..70) is 6.5 mA/LSB.
# Six 121-sweep torque-off traces (4,356 checksum-verified reads) on the
# stationary SO-101 recorded 8 isolated 0->1->0 LSB ADC quantization ticks
# (0.184% rate) across IDs 2..6 with Torque_Enable=0, Load=0, Speed=0,
# Moving=0, Status=0, and 0 encoder travel. Reject anything above 1 LSB,
# any sign bit, any consecutive sweeps on the same motor, or elevated rates.
IDLE_CURRENT_ADC_NOISE_MAX_RAW = 1
IDLE_CURRENT_MAX_ISOLATED_EVENTS_PER_MOTOR = 3
IDLE_CURRENT_MAX_ISOLATED_EVENTS_TOTAL = 6


def idle_current_anomaly(events: Sequence[Mapping[str, Any]]) -> str | None:
    """Return None if torque-off current events are bounded isolated 1-LSB ADC noise."""
    if not events:
        return None
    if len(events) > IDLE_CURRENT_MAX_ISOLATED_EVENTS_TOTAL:
        return (
            f"{len(events)} idle current events exceed limit "
            f"{IDLE_CURRENT_MAX_ISOLATED_EVENTS_TOTAL}"
        )
    by_motor: dict[int, list[int]] = {}
    for event in events:
        if not isinstance(event, Mapping):
            return "malformed idle current event"
        motor = event.get("id")
        sweep = event.get("sweep")
        raw = event.get("raw")
        if (
            type(motor) is not int
            or type(sweep) is not int
            or sweep < 0
            or type(raw) is not int
        ):
            return "malformed idle current event fields"
        if raw <= 0 or raw > IDLE_CURRENT_ADC_NOISE_MAX_RAW:
            return (
                f"ID {motor} raw current {raw} at sweep {sweep} exceeds "
                f"{IDLE_CURRENT_ADC_NOISE_MAX_RAW}-LSB idle ADC noise bound"
            )
        by_motor.setdefault(motor, []).append(sweep)
    for motor, sweeps in by_motor.items():
        if len(sweeps) > IDLE_CURRENT_MAX_ISOLATED_EVENTS_PER_MOTOR:
            return (
                f"ID {motor} reported {len(sweeps)} idle current events "
                f"(limit {IDLE_CURRENT_MAX_ISOLATED_EVENTS_PER_MOTOR})"
            )
        ordered = sorted(sweeps)
        for prev_sweep, next_sweep in zip(ordered, ordered[1:], strict=False):
            if next_sweep - prev_sweep <= 1:
                return (
                    f"ID {motor} reported consecutive idle current on "
                    f"sweeps {prev_sweep} and {next_sweep}"
                )
    return None


def _trace_stationary_follower(handler, protocol, probes):
    """Time repeated unicast reads under the inspection packet allowlist.

    Keep the first anomalous read. No retries, output commands or changes
    to device state, even on failure. These sequential reads are neither
    a release observation nor a simultaneous sample of the six motors.
    """
    from .torque_readback import capture_reply, inspect_reply

    rows = []
    trace = dict(samples=rows, expected_samples=RELEASE_SAMPLES, issue=None, current_events=[],
                 idle_adc_noise_tolerated=False, hardware_authority=False, release_observed=False)

    def stop(reason):
        trace["issue"] = reason
        trace["idle_adc_noise_tolerated"] = False
        return trace

    def non_idle(data):
        # Speed, load, pending write, status and moving at 56..66.
        return any(data[2:6] + data[8:11])

    for probe in probes:
        motor = probe["id"]
        if (probe["model_number"] != 777 or probe["communication_result"] or probe["device_error"]
                or "registers" not in probe):
            return stop(f"ID {motor} failed identification")
        regs = probe["registers"]
        if any(not r["complete"] or r["device_error"] or r["communication_result"]
               or len(r["data"]) != size for r, size in (
                   (regs["identity_and_limits"], 16), (regs["persistent_configuration"], 40),
                   (regs["runtime_configuration"], 10), (regs["torque_enable"], 1),
                   (regs["present_telemetry"], 15))):
            return stop(f"ID {motor} incomplete inventory")
        cfg = regs["persistent_configuration"]["data"]
        telem = regs["present_telemetry"]["data"]
        inv_current = telem[13] | (telem[14] << 8)
        if (cfg[:16] != regs["identity_and_limits"]["data"] or cfg[5] != motor or cfg[33]
                or regs["torque_enable"]["data"] != [0] or regs["runtime_configuration"]["data"][0]
                or non_idle(telem)
                or inv_current > IDLE_CURRENT_ADC_NOISE_MAX_RAW):
            return stop(f"ID {motor} inconsistent configuration or non-idle inventory")
        if inv_current:
            trace["current_events"].append(dict(id=motor, sweep=0, raw=inv_current))
            anomaly = idle_current_anomaly(trace["current_events"])
            if anomaly is not None:
                return stop(f"ID {motor} sustained or larger current feedback: {anomaly}")

    previous = time.monotonic()
    last_reply = {}
    for index in range(RELEASE_SAMPLES):
        if index:
            time.sleep(INTERVAL_S)
        row = {"start": time.monotonic(), "reads": []}
        rows.append(row)
        for probe in probes:
            motor = probe["id"]
            regs = probe["registers"]
            for register in ("runtime_configuration", "present_telemetry"):
                ref = regs[register]
                address, size = ref["address"], len(ref["data"])
                entry = {"id": motor, "address": address}
                row["reads"].append(entry)
                try:
                    with capture_reply(handler, time.monotonic, entry):
                        data, result, error = protocol.readTxRx(handler, motor, address, size)
                except (OSError, PhysicalGatewayError) as exc:
                    return stop(f"ID {motor} read failed: {exc}")
                entry.update(data=list(data), communication_result=result, device_error=error)
                reply = inspect_reply(bytes.fromhex(entry["rx_hex"]), [motor], size)
                if (result or error or entry["truncated"] or reply["issue"]
                        or bytes(data).hex() != reply["frames"][0]["payload_hex"]):
                    return stop(f"ID {motor} invalid reply at {address}")
                last = last_reply.get((motor, address), previous)
                if (not previous <= row["start"] <= entry["start"] <= entry["end"]
                        or not 0 <= entry["end"] - last <= MAX_CONTROL_INTERVAL_SECONDS
                        or entry["end"] - previous > MAX_CONTROL_INTERVAL_SECONDS):
                    return stop(f"ID {motor} stale sweep")
                last_reply[motor, address] = entry["end"]
                if address == 40 and (data[0] or list(data) != ref["data"]):
                    return stop(f"ID {motor} torque or runtime configuration changed")
                if address == 56:
                    if non_idle(data):
                        return stop(f"ID {motor} non-idle telemetry")
                    if list(data[:2]) != ref["data"][:2] or list(data[11:13]) != ref["data"][11:13]:
                        return stop(f"ID {motor} position or goal feedback changed")
                    current = data[13] | (data[14] << 8)
                    if current:
                        # Record every nonzero current read for observability,
                        # tolerating isolated 1-LSB (6.5 mA) ADC quantization
                        # flicker while failing immediately on sustained,
                        # larger (>= 2 LSB), or elevated-rate current.
                        trace["current_events"].append(dict(id=motor, sweep=index + 1, raw=current))
                        anomaly = idle_current_anomaly(trace["current_events"])
                        if anomaly is not None:
                            return stop(f"ID {motor} sustained or larger current feedback: {anomaly}")
        previous = row["end"] = row["reads"][-1]["end"]
    trace["idle_adc_noise_tolerated"] = bool(trace["current_events"])
    return trace


def inspect_isolated_servo_read_only(
    port: str,
    expected_serial_number: str,
    *,
    candidate_ids: tuple[int, ...] = (1, 3),
    include_configuration: bool = False,
    trace_rest: bool = False,
) -> dict[str, Any]:
    """Identify an operator-isolated replacement without any register writes.

    Requires current operator authority for serial inspection. Uses the existing
    LeRobot dependency's public Feetech SDK only for PING/READ framing. Unlike
    whole-arm preflight, this does not connect either robot, configure devices,
    or change torque, including during cleanup. A transport allowlist rejects
    writes, broadcasts, and reads outside the identity/health register ranges.
    Model 777 identifies the STS3215 family, not its physical voltage variant.
    Optional stationary follower tracing reuses exactly the same allowed reads.
    """
    import scservo_sdk as scs
    from serial.tools import list_ports

    if type(include_configuration) is not bool:
        raise PhysicalGatewayError("Configuration inspection flag must be boolean.")
    if type(trace_rest) is not bool or (trace_rest and (
            candidate_ids != (1, 2, 3, 4, 5, 6) or not include_configuration)):
        raise PhysicalGatewayError("Stationary trace requires a full six-servo inventory.")

    if (
        not candidate_ids
        or len(candidate_ids) > 254
        or len(set(candidate_ids)) != len(candidate_ids)
        or any(type(item) is not int or not 0 <= item <= 253 for item in candidate_ids)
    ):
        raise PhysicalGatewayError("Require distinct unicast servo IDs from 0 to 253.")
    matches = [
        item for item in list_ports.comports()
        if item.device == port
        and item.serial_number == expected_serial_number
        and item.vid == 0x1A86 and item.pid == 0x55D3
    ]
    if not expected_serial_number or len(matches) != 1:
        raise PhysicalGatewayError("Servo adapter USB identity does not match.")

    handler = scs.PortHandler(port)
    protocol = scs.PacketHandler(0)
    sent: list[list[int]] = []
    write_port = handler.writePort
    allowed_reads = {(3, 2), (0, 16), (40, 1), (56, 15)}
    if include_configuration:
        allowed_reads.update({(0, 40), (40, 10)})

    def guarded_transmit(packet: Any) -> int:
        frame = list(packet)
        valid_frame = (
            len(frame) >= 6
            and frame[:2] == [255, 255]
            and frame[2] in candidate_ids
            and len(frame) == frame[3] + 4
            and (sum(frame[2:]) & 255) == 255
        )
        allowed_ping = len(frame) == 6 and frame[4] == 1 and frame[3] == 2
        allowed_read = (
            len(frame) == 8 and frame[4] == 2 and frame[3] == 4
            and tuple(frame[5:7]) in allowed_reads
        )
        if not valid_frame or not (allowed_ping or allowed_read):
            raise PhysicalGatewayError("Read-only servo gateway rejected a packet.")
        sent.append(frame)
        return write_port(packet)

    handler.writePort = guarded_transmit
    report: dict[str, Any] = {
        "schema_version": "sim2claw.isolated_servo_read_only.v1",
        "proof_class": "physical_read_only_servo_identity_and_health",
        "port": port,
        "adapter_serial_number": expected_serial_number,
        "baudrate": 1_000_000,
        "candidate_ids": list(candidate_ids),
        "probes": [],
        "register_writes_sent": 0,
        "motion_commands_sent": 0,
    }
    try:
        if not handler.setBaudRate(1_000_000):
            raise PhysicalGatewayError("Could not open servo adapter at 1 Mbps.")
        for servo_id in candidate_ids:
            model, result, error = protocol.ping(handler, servo_id)
            probe: dict[str, Any] = {
                "id": servo_id, "model_number": model,
                "communication_result": result, "device_error": error,
                "communication_message": protocol.getTxRxResult(result),
                "device_error_message": protocol.getRxPacketError(error),
            }
            report["probes"].append(probe)
            if result != scs.COMM_SUCCESS or model != 777:
                continue
            registers = {}
            read_ranges = (
                ("identity_and_limits", 0, 16),
                ("torque_enable", 40, 1),
                ("present_telemetry", 56, 15),
            )
            if include_configuration:
                read_ranges += (("persistent_configuration", 0, 40), ("runtime_configuration", 40, 10))
            for name, address, length in read_ranges:
                data, result, error = protocol.readTxRx(handler, servo_id, address, length)
                registers[name] = {
                    "address": address, "data": list(data),
                    "communication_result": result, "device_error": error,
                    "complete": result == scs.COMM_SUCCESS and len(data) == length,
                }
            probe["registers"] = registers
        if trace_rest:
            report["rest_trace"] = _trace_stationary_follower(handler, protocol, report["probes"])
    finally:
        if handler.is_open:
            handler.closePort()
    report["transmitted_packets"] = sent
    report["port_closed"] = not handler.is_open
    return report


def probe_isolated_servo_hold(
    port: str,
    expected_serial_number: str,
    *,
    raw_limits: tuple[int, int],
    expected_homing_offset: int,
    camera_guard: Callable[[], None],
    output_limit: int = 50,
    servo_id: int = 3,
    goal_offset_raw: int = 0,
    unloaded_sweep: bool = False,
    observation_seconds: int = 1,
    sleep: SleepFunction = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Probe exactly one connected servo; other arm IDs must be absent."""
    return _probe_bounded_servo_position(
        port, expected_serial_number, raw_limits=raw_limits,
        expected_homing_offset=expected_homing_offset, camera_guard=camera_guard,
        output_limit=output_limit, servo_id=servo_id, goal_offset_raw=goal_offset_raw,
        unloaded_sweep=unloaded_sweep, observation_seconds=observation_seconds,
        sleep=sleep, clock=clock,
    )


def probe_reduced_arm_elbow(
    port: str,
    expected_serial_number: str,
    *,
    raw_limits: tuple[int, int],
    expected_homing_offset: int,
    peer_calibrations: dict[int, tuple[tuple[int, int], int]],
    camera_guard: Callable[[], None],
    goal_offset_raw: int = 0,
    observation_seconds: int = 1,
    upstream_witness: bool = False,
    sleep: SleepFunction = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Probe elbow 3 with passive peers 1/2 and distal assembly 4–6 removed.

    Only elbow 3 may receive writes. Peers must remain torque off, stationary,
    and healthy. The caller confirms reduced mechanical load and clearance
    using the recorded camera view. This does not assert a fully unloaded motor.

    upstream_witness (one-second stationary hold only) additionally reads one
    passive peer's telemetry after every elbow feedback sample, nearest
    upstream neighbour first, and once more per peer right after the first
    torque-off attempt. The peers' own voltage readings then show whether an
    elbow voltage fault is shared by the bus or local to the elbow. Witness
    reads are read-only, never delay the first torque-off, and are servo
    telemetry, not a calibrated external voltage measurement.
    """
    if not isinstance(peer_calibrations, dict) or set(peer_calibrations) != {1, 2}:
        raise PhysicalGatewayError("Reduced arm requires explicit calibration for peers 1 and 2.")
    for peer, calibration in peer_calibrations.items():
        if (type(peer) is not int or not isinstance(calibration, tuple) or len(calibration) != 2
            or not isinstance(calibration[0], tuple) or len(calibration[0]) != 2
            or any(type(v) is not int for v in (*calibration[0], calibration[1]))
            or not 0 <= calibration[0][0] < calibration[0][1] <= 4095
            or not -2047 <= calibration[1] <= 2047):
            raise PhysicalGatewayError("Invalid reduced-arm peer calibration.")
    return _probe_bounded_servo_position(
        port, expected_serial_number, raw_limits=raw_limits,
        expected_homing_offset=expected_homing_offset, camera_guard=camera_guard,
        output_limit=50, servo_id=3, goal_offset_raw=goal_offset_raw,
        passive_peer_calibrations=dict(peer_calibrations),
        observation_seconds=observation_seconds, upstream_witness=upstream_witness,
        sleep=sleep, clock=clock,
    )


def _probe_bounded_servo_position(
    port: str,
    expected_serial_number: str,
    *,
    raw_limits: tuple[int, int],
    expected_homing_offset: int,
    camera_guard: Callable[[], None],
    output_limit: int = 50,
    servo_id: int = 3,
    goal_offset_raw: int = 0,
    unloaded_sweep: bool = False,
    passive_peer_calibrations: dict[int, tuple[tuple[int, int], int]] | None = None,
    observation_seconds: int = 1,
    upstream_witness: bool = False,
    sleep: SleepFunction = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """One bounded position goal with explicit topology and transport scope.

    This diagnostic owns its port and every write. Only the selected ID and
    explicitly declared passive peers may respond among the six known arm IDs.
    It never emulates missing joints, rewrites calibration, or retries an activation. The caller records
    video and supplies a live camera guard. A torque output cap is not a
    calibrated electrical current limiter. Returns failures and raw evidence.
    A nonzero offset normally permits only a six-count diagnostic at output limit 50.
    Explicit unloaded_sweep or the reduced-arm wrapper permits up to 114 counts
    (about 10 degrees), with the same output cap and bounded feedback envelope;
    zero preserves the existing stationary-hold behavior. Completion means
    healthy observation, not that the motor reached the requested position.
    """
    import scservo_sdk as scs
    from serial.tools import list_ports
    from lerobot.motors.feetech.feetech import patch_setPacketTimeout

    peers = passive_peer_calibrations or {}
    bounded_sweep = unloaded_sweep or bool(peers)
    if (
        type(servo_id) is not int or servo_id not in range(1, 7)
        or type(output_limit) is not int or output_limit not in (50, 1000)
        or type(observation_seconds) is not int
        or observation_seconds not in ((1, 3) if bounded_sweep else (1,))
        or type(unloaded_sweep) is not bool
        or type(goal_offset_raw) is not int
        or (abs(goal_offset_raw) > 114 if bounded_sweep else goal_offset_raw not in (-6, 0, 6))
        or (bounded_sweep and output_limit != 50)
        or (goal_offset_raw != 0 and output_limit != 50)
        or len(raw_limits) != 2 or any(type(v) is not int for v in raw_limits)
        or not 0 <= raw_limits[0] < raw_limits[1] <= 4095
        or type(expected_homing_offset) is not int or not -2047 <= expected_homing_offset <= 2047
        or not callable(camera_guard)
        or type(upstream_witness) is not bool
        or (upstream_witness and (not peers or goal_offset_raw != 0 or observation_seconds != 1))
    ):
        raise PhysicalGatewayError("Invalid isolated hold identity, limits, or camera guard.")
    matches = [p for p in list_ports.comports() if p.device == port
               and p.serial_number == expected_serial_number and p.vid == 0x1A86 and p.pid == 0x55D3]
    if not expected_serial_number or len(matches) != 1:
        raise PhysicalGatewayError("Isolated hold USB identity does not match.")
    handler = scs.PortHandler(port)
    handler.setPacketTimeout = patch_setPacketTimeout.__get__(handler, type(handler))
    protocol = scs.PacketHandler(0)
    original_write, original_read = handler.writePort, handler.readPort
    pending_write: tuple[int, tuple[int, ...]] | None = None
    stage = "admission"
    report: dict[str, Any] = {"schema_version": "sim2claw.isolated_stationary_hold.v1",
        "proof_class": "physical_single_servo_stationary_hold_diagnostic", "servo_id": servo_id,
        "output_limit_requested": output_limit, "status": "aborted", "samples": [],
        "serial_trace": [], "goal_writes": 0, "setting_writes": [], "shutdown_attempts": []}
    if goal_offset_raw:
        report.update(schema_version="sim2claw.isolated_position_probe.v1",
                      proof_class=("physical_single_servo_unloaded_position_diagnostic" if unloaded_sweep
                                   else "physical_single_servo_six_count_position_diagnostic"))
    if peers:
        report.update(schema_version="sim2claw.reduced_arm_elbow_probe.v1",
                      proof_class="physical_reduced_load_elbow_diagnostic",
                      expected_connected_ids=[1, 2, 3], passive_peer_samples=[],
                      passive_peers_before={}, passive_peers_after={},
                      upstream_witness=upstream_witness, upstream_witness_samples=[])
    report["requested_offset_raw"] = goal_offset_raw
    report["unloaded_sweep"] = unloaded_sweep
    report["observation_seconds"] = observation_seconds
    allowed_reads = {(3, 2), (0, 40), (40, 10), (40, 1), (48, 2), (56, 15)}
    touched = False
    original_limit = None
    target = None
    anchor = None
    peer_anchors: dict[int, int] = {}
    peer_baselines: dict[int, float] = {}

    def transmit(packet: Any) -> int:
        nonlocal pending_write
        frame = list(packet)
        valid = (len(frame) >= 6 and frame[:2] == [255, 255]
                 and len(frame) == frame[3] + 4 and (sum(frame[2:]) & 255) == 255)
        ping = len(frame) == 6 and frame[2] in range(1, 7) and frame[4] == 1
        read = (len(frame) == 8 and frame[2] in range(1, 7) and frame[4] == 2
                and tuple(frame[5:7]) in allowed_reads
                and (frame[2] == servo_id or frame[2] in peers or tuple(frame[5:7]) == (3, 2)))
        write = (len(frame) in (8, 9) and frame[2] == servo_id and frame[4] == 3
                 and pending_write is not None and (frame[5], tuple(frame[6:-1])) == pending_write)
        if not valid or not (ping or read or write):
            raise PhysicalGatewayError("Isolated hold rejected an unapproved packet.")
        if write:
            pending_write = None
        report["serial_trace"].append({"t": clock(), "stage": stage, "tx": frame})
        return original_write(packet)

    def receive(count: int) -> Any:
        data = original_read(count)
        if data:
            report["serial_trace"].append({"t": clock(), "stage": stage, "rx": list(data)})
        return data

    handler.writePort, handler.readPort = transmit, receive

    def read_bytes(address: int, length: int, selected_id: int = servo_id) -> list[int]:
        started = clock()
        data, result, error = protocol.readTxRx(handler, selected_id, address, length)
        details = {"servo_id": selected_id, "address": address, "data": list(data), "communication_result": result,
                   "packet_error": error, "started_monotonic": started, "completed_monotonic": clock()}
        if result != scs.COMM_SUCCESS or error or len(data) != length:
            raise PhysicalGatewayError("Isolated hold read failed.", details=details)
        return list(data)

    def word(data: list[int], offset: int = 0) -> int:
        return data[offset] | data[offset + 1] << 8

    def signed(value: int, bit: int) -> int:
        return -(value & ~(1 << bit)) if value & (1 << bit) else value

    def write_value(address: int, value: int) -> None:
        nonlocal pending_write, touched
        if address == 40 and value == 0:
            values = (0,)
        elif address == 42 and value == target and report["goal_writes"] == 0:
            values = (value & 255, value >> 8)
            report["goal_writes"] += 1  # Consume before an uncertain transmission.
        elif address == 48 and value in (output_limit, original_limit):
            values = (value & 255, value >> 8)
            report["setting_writes"].append(value)
        else:
            raise PhysicalGatewayError("Isolated hold write is outside its scope.")
        touched = True
        pending_write = (address, values)
        try:
            if len(values) == 1:
                result, error = protocol.write1ByteTxRx(handler, servo_id, address, value)
            else:
                result, error = protocol.write2ByteTxRx(handler, servo_id, address, value)
        finally:
            pending_write = None
        if result != scs.COMM_SUCCESS or error:
            raise PhysicalGatewayError("Isolated hold write acknowledgement failed.", details={
                "address": address, "value": value, "communication_result": result, "packet_error": error})

    def feedback(label: str, baseline_voltage: float | None = None) -> dict[str, Any]:
        started = clock()
        try:
            data = read_bytes(56, 15)
        except PhysicalGatewayError as exc:
            report["samples"].append({"stage": label, "error": str(exc), "details": exc.details})
            raise
        row = {"stage": label, "started_monotonic": started, "completed_monotonic": clock(),
               "data": data, "position_raw": signed(word(data), 15), "voltage_volts": data[6] / 10,
               "current_raw": signed(word(data, 13), 15), "status": data[9], "moving": data[10]}
        report["samples"].append(row)
        if (row["status"] or abs(row["current_raw"]) > 50 or not 10.5 <= row["voltage_volts"] <= 12.6
            or (anchor is not None and (
                not min(anchor, anchor + goal_offset_raw) - 5 <= row["position_raw"] <= max(anchor, anchor + goal_offset_raw) + 5
                if bounded_sweep else abs(row["position_raw"] - anchor) > 11))
            or not raw_limits[0] <= row["position_raw"] <= raw_limits[1]
            or (baseline_voltage is not None and row["voltage_volts"] <= baseline_voltage - 0.5)):
            raise PhysicalGatewayError("Isolated hold feedback guard tripped.", details=row)
        return row

    def check_peer(peer: int, label: str, *, verify_persistent: bool = False) -> dict[str, Any]:
        data = read_bytes(56, 15, peer)
        control = read_bytes(40, 10, peer)
        row = {"servo_id": peer, "stage": label, "t": clock(), "data": data, "control": control,
               "position_raw": signed(word(data), 15), "voltage_volts": data[6] / 10,
               "current_raw": signed(word(data, 13), 15), "status": data[9], "moving": data[10]}
        report["passive_peer_samples"].append(row)
        limits, offset = peers[peer]
        if (control[0] != 0 or word(control, 8) != 1000 or row["status"] or row["moving"]
            or abs(row["current_raw"]) > 50 or not 10.5 <= row["voltage_volts"] <= 12.6
            or not limits[0] <= row["position_raw"] <= limits[1]
            or (peer in peer_anchors and abs(row["position_raw"] - peer_anchors[peer]) > 3)
            or (peer in peer_baselines and row["voltage_volts"] <= peer_baselines[peer] - 0.5)):
            raise PhysicalGatewayError("Passive peer guard tripped.", details=row)
        if verify_persistent:
            configuration = read_bytes(0, 40, peer)
            if (configuration[:2] != [3, 9] or word(configuration, 3) != 777
                or configuration[5] != peer or configuration[33] != 0
                or (word(configuration, 9), word(configuration, 11)) != limits
                or signed(word(configuration, 31), 11) != offset or word(configuration, 16) != 1000):
                raise PhysicalGatewayError("Passive peer identity/calibration/mode mismatch.")
            row["persistent"] = configuration
        return row

    def witness(peer: int, label: str, *, enforce: bool = True) -> dict[str, Any] | None:
        """One read-only peer telemetry sample; every outcome is retained raw."""
        row: dict[str, Any] = {"servo_id": peer, "stage": label, "started_monotonic": clock()}
        report["upstream_witness_samples"].append(row)
        try:
            data = read_bytes(56, 15, peer)
        except PhysicalGatewayError as exc:
            row.update(completed_monotonic=clock(), error=str(exc), details=exc.details)
            if enforce:
                raise
            return None
        row.update(completed_monotonic=clock(), data=data, position_raw=signed(word(data), 15),
                   voltage_volts=data[6] / 10, current_raw=signed(word(data, 13), 15),
                   status=data[9], moving=data[10])
        if enforce and (
            row["status"] or row["moving"] or abs(row["current_raw"]) > 50
            or not 10.5 <= row["voltage_volts"] <= 12.6
            or abs(row["position_raw"] - peer_anchors[peer]) > 3
            or row["voltage_volts"] <= peer_baselines[peer] - 0.5
        ):
            raise PhysicalGatewayError("Upstream witness guard tripped.", details=row)
        return row

    witness_order = sorted(peers, reverse=True)  # Nearest upstream neighbour first.

    try:
        camera_guard()
        if not handler.setBaudRate(1_000_000):
            raise PhysicalGatewayError("Could not open isolated hold adapter.")
        report["pings"] = {}
        for candidate in range(1, 7):
            reply = protocol.ping(handler, candidate)
            report["pings"][candidate] = list(reply)
            expected_present = candidate == servo_id or candidate in peers
            if ((expected_present and reply != (777, scs.COMM_SUCCESS, 0))
                or (not expected_present and reply[1] != scs.COMM_RX_TIMEOUT)):
                raise PhysicalGatewayError("Probe requires exactly the declared connected arm IDs.")
        for peer in peers:
            peer_row = check_peer(peer, "admission", verify_persistent=True)
            report["passive_peers_before"][peer] = peer_row
            peer_anchors[peer] = peer_row["position_raw"]
            peer_baselines[peer] = peer_row["voltage_volts"]
        persistent = read_bytes(0, 40)
        report["persistent_before"] = persistent
        if (persistent[:2] != [3, 9] or word(persistent, 3) != 777 or persistent[5] != servo_id
            or (word(persistent, 9), word(persistent, 11)) != raw_limits
            or signed(word(persistent, 31), 11) != expected_homing_offset or persistent[33] != 0):
            raise PhysicalGatewayError("Isolated hold identity/calibration/mode mismatch.")
        control = read_bytes(40, 10)
        report["control_before"] = control
        original_limit = word(control, 8)
        if control[0] != 0 or original_limit != 1000 or word(persistent, 16) != 1000:
            raise PhysicalGatewayError("Isolated hold requires torque off and original limits 1000.")
        first = feedback("stationary_check")
        sleep(0.05)
        second = feedback("stationary_check")
        if first["moving"] or second["moving"] or abs(second["position_raw"] - first["position_raw"]) > 1:
            raise PhysicalGatewayError("Isolated servo is not stationary.")
        anchor = second["position_raw"]
        target = anchor + goal_offset_raw
        if not raw_limits[0] <= target <= raw_limits[1]:
            raise PhysicalGatewayError("Isolated probe offset would exceed calibration.")
        report["anchor_raw"] = anchor
        report["target_raw"] = target
        stage = "setting"
        if output_limit != original_limit:
            write_value(48, output_limit)
        configured = read_bytes(40, 10)
        expected = control[:8] + [output_limit & 255, output_limit >> 8]
        if configured != expected or read_bytes(0, 40) != persistent:
            raise PhysicalGatewayError("Isolated hold setting verification failed.")
        report["control_configured"] = configured
        stage = "baseline"
        for sample_index in range(100):
            camera_guard()
            row = feedback("baseline")
            if row["moving"] or abs(row["position_raw"] - anchor) > 1:
                raise PhysicalGatewayError("Isolated hold baseline drifted.")
            if sample_index % 10 == 0:
                for peer in peers:
                    check_peer(peer, "baseline")
            sleep(max(0.0, row["started_monotonic"] + 0.002 - clock()))
        baseline_voltage = min(r["voltage_volts"] for r in report["samples"] if r["stage"] == "baseline")
        camera_guard()
        control = read_bytes(40, 10)
        fresh = feedback("pre_goal")
        if control[0] != 0 or word(control, 8) != output_limit or fresh["position_raw"] != anchor or fresh["moving"]:
            raise PhysicalGatewayError("Isolated hold state changed before goal.")
        for peer in peers:
            check_peer(peer, "pre_goal")
        stage = "goal"
        report["goal_started_monotonic"] = clock()
        write_value(42, target)
        report["goal_ack_monotonic"] = clock()
        stage = "hold"
        report["hold_control_checks"] = []
        hold_samples = 0
        while clock() - report["goal_ack_monotonic"] < observation_seconds:
            row = feedback("hold", baseline_voltage)
            hold_samples += 1
            if upstream_witness:
                witness(witness_order[(hold_samples - 1) % len(witness_order)], "hold")
            if hold_samples % 10 == 0:
                camera_guard()
                control = read_bytes(40, 10)
                report["hold_control_checks"].append({"t": clock(), "data": control})
                if control[0] != 1 or word(control, 2) != target or word(control, 8) != output_limit:
                    raise PhysicalGatewayError("Isolated hold torque/goal/limit readback changed.")
                for peer in peers:
                    check_peer(peer, "hold")
            if upstream_witness and hold_samples <= 25:
                continue  # Back-to-back sampling brackets the first milliseconds.
            sleep(max(0.0, row["started_monotonic"] + 0.002 - clock()))
        if hold_samples < 100:
            raise PhysicalGatewayError("Insufficient hold feedback.")
        control = read_bytes(40, 10)
        if control[0] != 1 or word(control, 2) != target or word(control, 8) != output_limit:
            raise PhysicalGatewayError("Final isolated hold state mismatch.")
        report["observed_final_delta_raw"] = row["position_raw"] - anchor
        report["status"] = ("three_second_position_probe_completed" if observation_seconds == 3
                            else "one_second_position_probe_completed" if goal_offset_raw else "one_second_hold_completed")
    except Exception as exc:
        report.update(error=str(exc), error_details=getattr(exc, "details", None), error_monotonic=clock())
    finally:
        stage = "shutdown"
        report["shutdown_started_monotonic"] = clock()
        if handler.is_open and touched:
            witness_seconds = 0.0
            for attempt_index, delay in enumerate((0.0, 0.05, 0.2)):
                # Witness reads spend the existing retry delay; they never add to it.
                sleep(max(0.0, delay - witness_seconds))
                witness_seconds = 0.0
                attempt: dict[str, Any] = {"t": clock()}
                report["shutdown_attempts"].append(attempt)
                try:
                    write_value(40, 0)
                    if read_bytes(40, 1) != [0]:
                        raise PhysicalGatewayError("Isolated shutdown did not verify torque off.")
                    attempt["torque_off_verified"] = True
                except Exception as exc:
                    attempt["error"] = str(exc)
                if upstream_witness and attempt_index == 0:
                    witness_started = clock()
                    for peer in witness_order:
                        witness(peer, "after_first_stop", enforce=False)
                        if clock() - witness_started > 0.005:
                            break  # A slow or silent peer ends witnessing.
                    witness_seconds = clock() - witness_started
                if attempt.get("torque_off_verified"):
                    break
            stage = "restoration"
            sleep(0.5)
            try:
                if read_bytes(40, 1) != [0]:
                    raise PhysicalGatewayError("Restoration requires verified torque off.")
                health = feedback("after_stop")
                if health["moving"]:
                    raise PhysicalGatewayError("Restoration requires stationary servo.")
                before_restore = word(read_bytes(48, 2))
                if before_restore != original_limit:
                    write_value(48, original_limit)
                if word(read_bytes(48, 2)) != original_limit or read_bytes(40, 1) != [0]:
                    raise PhysicalGatewayError("Isolated hold restoration failed.")
                if read_bytes(0, 40) != persistent:
                    raise PhysicalGatewayError("Persistent settings changed during isolated hold.")
                report["restoration"] = {"previous": before_restore, "restored": original_limit,
                                         "write_sent": before_restore != original_limit, "torque_off": True}
            except Exception as exc:
                report["restoration_error"] = str(exc)
            for peer in peers:
                try:
                    peer_row = check_peer(peer, "after_stop", verify_persistent=True)
                    if peer_row["persistent"] != report["passive_peers_before"][peer]["persistent"]:
                        raise PhysicalGatewayError("Passive peer persistent settings changed.")
                    report["passive_peers_after"][peer] = peer_row
                except Exception as exc:
                    report.setdefault("passive_peer_restoration_errors", {})[peer] = {
                        "error": str(exc), "details": getattr(exc, "details", None)}
        if handler.is_open:
            handler.closePort()
        report["port_closed"] = not handler.is_open
    return report


def assign_isolated_servo_id(
    port: str,
    expected_serial_number: str,
    *,
    source_id: int = 1,
    target_id: int = 3,
) -> dict[str, Any]:
    """Assign an explicitly authorized ID with torque already off, without motion.

    The only permitted writes are the requested ID byte and, when needed,
    temporarily unlocking and restoring the EEPROM lock. No baud, calibration,
    torque, or position setting is written. Never retry the ID write after an
    uncertain acknowledgement; determine the outcome through reads instead.
    """
    import scservo_sdk as scs

    if (
        type(source_id) is not int or type(target_id) is not int
        or source_id == target_id
        or not 0 <= source_id <= 253 or not 0 <= target_id <= 253
    ):
        raise PhysicalGatewayError("Require distinct source and target unicast IDs.")
    candidates = tuple(sorted({*range(1, 7), source_id, target_id}))
    before = inspect_isolated_servo_read_only(
        port, expected_serial_number, candidate_ids=candidates,
    )
    responding = [p for p in before["probes"] if p["communication_result"] == 0]
    if len(responding) != 1 or responding[0]["id"] != source_id:
        raise PhysicalGatewayError("Expected only the isolated source motor to respond.")
    source = responding[0]
    registers = source.get("registers", {})
    if (
        source["model_number"] != 777 or source["device_error"] != 0
        or len(registers) != 3
        or any(not r["complete"] or r["device_error"] for r in registers.values())
        or registers["torque_enable"]["data"] != [0]
        or not 60 <= registers["present_telemetry"]["data"][6] <= 126
        or registers["present_telemetry"]["data"][9:11] != [0, 0]
    ):
        raise PhysicalGatewayError("Require a fault-free stationary STS3215 with torque off.")

    handler = scs.PortHandler(port)
    protocol = scs.PacketHandler(0)
    write_port = handler.writePort
    sent: list[list[int]] = []
    pending_write: tuple[int, int, int] | None = None
    allowed_reads = {(3, 2), (5, 1), (40, 1), (55, 1), (62, 2), (65, 2)}

    def guarded_transmit(packet: Any) -> int:
        nonlocal pending_write
        frame = list(packet)
        valid = (
            len(frame) >= 6 and frame[:2] == [255, 255]
            and frame[2] in (source_id, target_id)
            and len(frame) == frame[3] + 4 and sum(frame[2:]) & 255 == 255
        )
        ping = len(frame) == 6 and frame[3:5] == [2, 1]
        read = len(frame) == 8 and frame[3:5] == [4, 2] and tuple(frame[5:7]) in allowed_reads
        write = (
            len(frame) == 8 and frame[3:5] == [4, 3]
            and pending_write is not None
            and (frame[2], frame[5], frame[6]) == pending_write
        )
        if not valid or not (ping or read or write):
            raise PhysicalGatewayError("Servo ID gateway rejected an unapproved packet.")
        if write:
            pending_write = None  # Consume before sending: no implicit write retries.
        sent.append(frame)
        return write_port(packet)

    def read_bytes(servo_id: int, address: int, length: int) -> list[int]:
        data, result, error = protocol.readTxRx(handler, servo_id, address, length)
        if result != scs.COMM_SUCCESS or error or len(data) != length:
            raise PhysicalGatewayError(f"Could not verify register {address} at ID {servo_id}.")
        return list(data)

    def write_byte(servo_id: int, address: int, value: int) -> tuple[int, int]:
        nonlocal pending_write
        if not (
            (servo_id == source_id and address == 5 and value == target_id)
            or (address == 55 and value in (0, 1))
        ):
            raise PhysicalGatewayError("Only the requested ID and EEPROM lock may be written.")
        pending_write = (servo_id, address, value)
        try:
            return protocol.write1ByteTxRx(handler, servo_id, address, value)
        finally:
            pending_write = None

    handler.writePort = guarded_transmit
    report: dict[str, Any] = {
        "schema_version": "sim2claw.isolated_servo_id_assignment.v1",
        "proof_class": "physical_servo_configuration_no_motion",
        "source_id": source_id, "target_id": target_id, "before": before,
        "status": "failed", "motion_commands_sent": 0, "torque_writes_sent": 0,
    }
    original_lock = None
    lock_restore_needed = False
    current_id = source_id
    try:
        if not handler.setBaudRate(1_000_000):
            raise PhysicalGatewayError("Could not open the verified servo adapter.")
        if protocol.ping(handler, source_id) != (777, scs.COMM_SUCCESS, 0):
            raise PhysicalGatewayError("Source identity changed before ID assignment.")
        if protocol.ping(handler, target_id)[1] != scs.COMM_RX_TIMEOUT:
            raise PhysicalGatewayError("Target ID is occupied or could not be checked.")
        if read_bytes(source_id, 40, 1) != [0] or read_bytes(source_id, 65, 2) != [0, 0]:
            raise PhysicalGatewayError("Motor must remain stationary, fault-free, and torque off.")
        if not 60 <= read_bytes(source_id, 62, 2)[0] <= 126:
            raise PhysicalGatewayError("Supply voltage is outside the replacement specification.")
        original_lock = read_bytes(source_id, 55, 1)[0]
        if original_lock not in (0, 1):
            raise PhysicalGatewayError("Unexpected EEPROM lock value.")
        report["original_eeprom_lock"] = original_lock
        if original_lock == 1:
            lock_restore_needed = True
            write_byte(source_id, 55, 0)
            if read_bytes(source_id, 55, 1) != [0]:
                raise PhysicalGatewayError("EEPROM unlock did not verify.")
        report["id_write_acknowledgement"] = list(write_byte(source_id, 5, target_id))
        time.sleep(0.02)
        if protocol.ping(handler, target_id) != (777, scs.COMM_SUCCESS, 0):
            raise PhysicalGatewayError("New ID did not verify; the ID write was not retried.")
        current_id = target_id
        if read_bytes(target_id, 5, 1) != [target_id]:
            raise PhysicalGatewayError("ID register readback did not match.")
        if protocol.ping(handler, source_id)[1] != scs.COMM_RX_TIMEOUT:
            raise PhysicalGatewayError("Old ID still responds or absence could not be verified.")
        if lock_restore_needed:
            write_byte(target_id, 55, original_lock)
            if read_bytes(target_id, 55, 1) != [original_lock]:
                raise PhysicalGatewayError("EEPROM lock restoration did not verify.")
            lock_restore_needed = False
        if read_bytes(target_id, 40, 1) != [0] or read_bytes(target_id, 65, 2) != [0, 0]:
            raise PhysicalGatewayError("Post-change torque/status verification failed.")
        report["status"] = "assigned_and_verified"
        report["verified_id"] = target_id
        report["torque_enable"] = 0
    except Exception as error:
        report["error"] = str(error)
    finally:
        if handler.is_open and lock_restore_needed:
            # Recover only the lock state, never retry an uncertain ID write.
            try:
                if protocol.ping(handler, target_id) == (777, scs.COMM_SUCCESS, 0):
                    current_id = target_id
                write_byte(current_id, 55, original_lock)
                report["cleanup_lock_restored"] = read_bytes(current_id, 55, 1) == [original_lock]
            except Exception as error:
                report["cleanup_error"] = str(error)
        if handler.is_open:
            handler.closePort()
    report["transmitted_packets"] = sent
    report["port_closed"] = not handler.is_open
    return report


def synchronize_physical_gateway(
    identity: GatewayIdentity,
    *,
    device_factory: DeviceFactory = _lerobot_devices,
    sleep: SleepFunction = time.sleep,
) -> dict[str, Any]:
    gateway = SO101PhysicalGateway(
        identity,
        device_factory=device_factory,
        sleep=sleep,
        configure_devices=False,
    )
    report: dict[str, Any] | None = None
    try:
        report = gateway.synchronize_to_leader()
    finally:
        gateway.close()
    report["physical_follower_torque_enabled"] = False
    report["sync_completed_torque_off"] = True
    report["passed"] = True
    return report
