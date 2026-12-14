"""Gated loopback-only physical execution controller for Studio Pendant (Stage 2).

This module bridges the Pendant UI's SyncRoute-checked targets to the physical
SO-101 follower arm strictly through the reviewed gateway stack:

1. Disabled by default; Studio must be started on loopback with
   ``--enable-physical-pendant`` (incompatible with ``--read-only``).
2. Requires explicit operator confirmation (clear workcell + supply cutoff
   within reach) and an exact target match to the previewed plan.
3. Acquires exclusive bus ownership (releasing any read-only Studio serial
   gateway while leaving live camera streams open), arms cold-boot-safely via
   ``SO101PhysicalGateway.arm_digital_leader``, verifies measured start pose
   has not drifted from the previewed start, compiles a smooth 20 Hz trajectory
   from the real measured pose, and validates every sample against calibrated
   limits + ``SyncRoute``.
4. Runs at 20 Hz with optional ``SysIDv2Feedforward`` (coupled-gravity +
   stick-slip compensation) under a strict deadman heartbeat watchdog
   (``DEADMAN_HEARTBEAT_TIMEOUT_S = 0.40 s``). Any deadman release, heartbeat
   lapse, tracking trip, or operator E-STOP immediately halts motion and runs
   verified ``gateway.release_with_trace()`` in ``finally``.
"""

from __future__ import annotations

import contextlib
import json
import math
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .digital_follower import CONTROL_HZ, make_digital_gateway
from .release_evidence import MAX_GAP_S, RELEASE_SAMPLES, release_issue
from .pendant_studio import PendantKinematicsService, _sim_rad_to_physical_units
from .physical_gateway import (
    BODY_COMMAND_RATE_LIMIT_DEG_S,
    GRIPPER_COMMAND_RATE_LIMIT_S,
    PhysicalGatewayError,
    ROBOT_JOINTS,
    WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S,
    SO101PhysicalGateway,
)
from .physical_sim_replay import physical_values_to_sim
from .robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    SysIDv2Feedforward,
 )
from .pendant_trajectory import (
    CommandDynamics, EXCURSION, MAX_SESSION_DURATION_S, MAX_BODY_SPEED_DEG_S,
    MAX_GRIPPER_SPEED_PCT_S, MAX_WRIST_ROLL_SPEED_DEG_S,
    compute_plan_sha256, compile_move, validate_move, motion_sha256,
)
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from .sync_session import exclusive_session


PENDANT_EXECUTE_SCHEMA = "sim2claw.pendant_physical_executor.v1"
PENDANT_RECEIPT_SCHEMA = "sim2claw.pendant_execute_receipt.v1"

DEADMAN_HEARTBEAT_TIMEOUT_S = 0.40
MAX_DRAG_DURATION_S = 45.0
MAX_MEASURED_AGE_S = 1.0
MAX_START_DRIFT_DEG = 6.0
MAX_START_DRIFT_GRIPPER_PCT = 12.0
MAX_DRAG_IK_RESIDUAL_MM = 8.0
MAX_DRAG_TRACKING_ERROR_DEG = 18.0


class PendantExecutorError(RuntimeError):
    """Expected operator-facing validation or safety refusal."""


class PendantExecutorConflict(PendantExecutorError):
    """Raised when a physical execution session is already active."""


def _load_default_feedforward() -> tuple[SysIDv2Feedforward | None, str | None]:
    if DEFAULT_SYSID_V2_MODEL.is_file():
        return (
            SysIDv2Feedforward.from_json(DEFAULT_SYSID_V2_MODEL, max_ff_offset_deg=2.65),
            str(DEFAULT_SYSID_V2_MODEL),
        )
    return None, None


# No user flag or HTTP request can lift the pending hardware review.
PENDANT_HARDWARE_REVIEWED = False


@dataclass
class _Release:
    report: dict[str, Any] | None = None
    issue: str | None = None
    exception: bool = False


class PendantPhysicalExecutor:
    """Deadman-gated 20 Hz physical executor backed by SO101PhysicalGateway + SyncRoute."""

    def __init__(
        self,
        repo_root: Path,
        *,
        gateway_factory: Callable[[], Any] = make_digital_gateway,
        route_factory: Callable[[str], Any] = SyncRoute,
        feedforward_factory: Callable[[], tuple[Any | None, str | None]] = _load_default_feedforward,
        kinematics_provider: Callable[[], Any] | None = None,
        exclusive_lock_factory: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
        readiness: Callable[[str], bool] | None = None,
        before_arm_hook: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        deadman_timeout_s: float = DEADMAN_HEARTBEAT_TIMEOUT_S,
        max_duration_s: float = MAX_SESSION_DURATION_S,
        max_drag_duration_s: float = MAX_DRAG_DURATION_S,
        follower_profile: str = RECALIBRATED_FOLLOWER_PROFILE,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.gateway_factory = gateway_factory
        self.route_factory = route_factory
        self.feedforward_factory = feedforward_factory
        self._kinematics_provider = kinematics_provider
        self._kinematics_cache: Any | None = None
        self.exclusive_lock_factory = exclusive_lock_factory or (
            lambda: exclusive_session(self.repo_root)
        )
        self.readiness = readiness
        self._owner = None
        self._seq = 0
        self._generation = 0
        self._renewed = threading.Event()
        self._last_intent = None
        self._trace = []
        self.before_arm_hook = before_arm_hook
        self.clock = clock
        self.sleep = sleep
        self.deadman_timeout_s = float(deadman_timeout_s)
        self.max_duration_s = float(max_duration_s)
        self.max_drag_duration_s = float(max_drag_duration_s)
        self.follower_profile = follower_profile
        self._gripper_bounds = SyncRoute(follower_profile).limits[-1].copy()

        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.estop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.session_id: str | None = None
        self.last_heartbeat_s: float = 0.0
        self.stop_reason: str | None = None
        self._drag_goal_phys: np.ndarray | None = None
        self._drag_goal_rad: np.ndarray | None = None
        self._drag_desired_phys: np.ndarray | None = None
        self._drag_lower: np.ndarray | None = None
        self._drag_upper: np.ndarray | None = None
        self._last_feedback_s: float | None = None

        self.state: dict[str, Any] = {
            "schema_version": PENDANT_EXECUTE_SCHEMA,
            "enabled": True,
            "physical_authority": False,
            "mode": "idle",
            "state": "idle",
            "session_id": None,
            "plan_sha256": None,
            "deadman_timeout_s": self.deadman_timeout_s,
            "heartbeat_age_s": None,
            "feedback_age_s": None,
            "speed_percent": 75,
            "feedforward_requested": True,
            "feedforward_active": False,
            "feedforward_model": None,
            "measured_degrees": None,
            "desired_degrees": None,
            "commanded_degrees": None,
            "target_degrees": None,
            "drag_target_tcp_mm": None,
            "drag_target_blocked": False,
            "drag_target_clamped": False,
            "drag_block_reason": None,
            "drag_updates_received": 0,
            "drag_updates_accepted": 0,
            "tracking_error_deg": None,
            "max_tracking_error_deg": 0.0,
            "step_index": 0,
            "total_steps": 0,
            "progress": 0.0,
            "phase": None,
            "release_verified": None,
            "stop_reason": None,
            "error": None,
            "started_at": None,
            "completed_at": None,
            "receipt_path": None,
        }

    def _get_kinematics(self) -> Any:
        with self.lock:
            if self._kinematics_cache is None:
                if self._kinematics_provider is not None:
                    self._kinematics_cache = self._kinematics_provider()
                else:
                    self._kinematics_cache = PendantKinematicsService(
                        follower_profile=self.follower_profile
                    )
            return self._kinematics_cache

    def is_active(self) -> bool:
        with self.lock:
            return self.thread is not None and self.thread.is_alive()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            out = json.loads(json.dumps(self.state))
            if self.session_id and self.state["state"] in {"arming", "moving", "holding", "dragging"}:
                out["heartbeat_age_s"] = round(
                    max(0.0, self.clock() - self.last_heartbeat_s), 3
                )
            else:
                out["heartbeat_age_s"] = None
            if self._last_feedback_s is not None and self.state["state"] in {"arming", "moving", "holding", "dragging"}:
                out["feedback_age_s"] = round(
                    max(0.0, self.clock() - self._last_feedback_s), 3
                )
            else:
                out["feedback_age_s"] = None
            return out

    def live_arm_observation(self) -> tuple[dict[str, Any], str] | None:
        """Supply live 20 Hz actual encoder pose to LiveWorkspaceService while armed."""
        with self.lock:
            if self.state["state"] not in {"arming", "moving", "holding", "dragging", "releasing"}:
                return None
            if self._last_feedback_s is None:
                return ({"follower_degrees": None, "pending": True}, "waiting_for_pendant")
            measured = self.state.get("measured_degrees")
            if not isinstance(measured, list) or len(measured) != 6:
                return ({"follower_degrees": None, "pending": True}, "waiting_for_pendant")
            return (
                {
                    "schema_version": "sim2claw.live_arm_observation.v1",
                    "observed_monotonic": self._last_feedback_s,
                    "leader_degrees": self.state.get("commanded_degrees"),
                    "follower_degrees": list(measured),
                    "physical_follower_torque_enabled": self.state["state"] != "releasing",
                    "physical_motion_commanded": self.state["state"] in {"moving", "holding", "dragging"},
                    "register_writes_sent": None,
                },
                "pendant_physical_executor_observation",
            )

    def _validate_six_rad(self, values: Any, label: str) -> np.ndarray:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != 6:
            raise PendantExecutorError(f"{label} must contain 6 joint angles in radians.")
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (6,) or not np.all(np.isfinite(arr)):
            raise PendantExecutorError(f"{label} must contain finite numbers.")
        return arr

    def start_move(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if payload.get("workcell_clear_confirmed") is not True:
            raise PendantExecutorError(
                "Confirm the workcell is clear and the arm is supported before energizing servos."
            )
        if payload.get("supply_cutoff_ready") is not True:
            raise PendantExecutorError(
                "Confirm the physical supply cutoff is within reach before energizing servos."
            )

        preview_start_rad = self._validate_six_rad(
            payload.get("preview_start_joints_rad"), "preview_start_joints_rad"
        )
        target_rad = self._validate_six_rad(
            payload.get("target_joints_rad"), "target_joints_rad"
        )
        preview_start_phys = _sim_rad_to_physical_units(preview_start_rad, self._gripper_bounds)
        target_phys = _sim_rad_to_physical_units(target_rad, self._gripper_bounds)

        declared_digest = payload.get("plan_sha256")
        expected_digest = compute_plan_sha256(
            self.follower_profile, preview_start_phys, target_phys
        )
        if str(declared_digest) != expected_digest:
            raise PendantExecutorError(
                "Submitted target does not match the previewed plan_sha256. Re-plan before executing."
            )

        raw_speed = payload.get("speed_percent", 75)
        try:
            speed_percent = float(raw_speed)
        except (TypeError, ValueError) as exc:
            raise PendantExecutorError("speed_percent must be numeric.") from exc
        if not math.isfinite(speed_percent):
            raise PendantExecutorError("speed_percent must be finite.")
        speed_percent = max(25.0, min(100.0, speed_percent))
        use_feedforward = bool(payload.get("use_feedforward", False))

        if payload.get("gesture_id"):
            plan = self._get_kinematics().plan_trajectory(
                start_joints_rad=preview_start_rad, target_joints_rad=target_rad,
                requested_tcp_xyz_m=payload.get("requested_tcp_xyz_m"),
                speed_percent=speed_percent, use_feedforward=use_feedforward)
            if not plan["ok"] or plan["motion_sha256"] != payload.get("motion_sha256"):
                raise PendantExecutorError("Recheck the requested destination and trajectory.")

        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise PendantExecutorConflict(
                    "A physical Pendant move is already in progress."
                )
            self._begin(payload)
            session_id = secrets.token_urlsafe(16)
            self.session_id = session_id
            self.last_heartbeat_s = self.clock()
            self.stop_reason = None
            self.stop_event.clear()
            self.estop_event.clear()
            self.state.update(
                {
                    "mode": "move",
                    "state": "arming",
                    "session_id": session_id,
                    "plan_sha256": expected_digest,
                    "speed_percent": round(speed_percent, 1),
                    "feedforward_requested": use_feedforward,
                    "feedforward_active": False,
                    "feedforward_model": None,
                    "measured_degrees": None,
                    "desired_degrees": preview_start_phys.round(3).tolist(),
                    "commanded_degrees": preview_start_phys.round(3).tolist(),
                    "target_degrees": target_phys.round(3).tolist(),
                    "drag_target_tcp_mm": None,
                    "drag_target_blocked": False,
                    "drag_target_clamped": False,
                    "drag_block_reason": None,
                    "drag_updates_received": 0,
                    "drag_updates_accepted": 0,
                    "tracking_error_deg": [0.0] * 6,
                    "max_tracking_error_deg": 0.0,
                    "step_index": 0,
                    "total_steps": 0,
                    "progress": 0.0,
                    "phase": "arming",
                    "release_verified": None,
                    "stop_reason": None,
                    "error": None,
                    "started_at": datetime.now(UTC).isoformat(),
                    "completed_at": None,
                    "receipt_path": None,
                }
            )
            worker = threading.Thread(
                target=self._run_session,
                name=f"sim2claw-pendant-exec-{session_id[:8]}",
                args=(
                    session_id,
                    expected_digest,
                    preview_start_phys,
                    target_phys,
                    speed_percent,
                    use_feedforward,
                ),
                daemon=True,
            )
            self.thread = worker
            worker.start()
            return self.snapshot()

    def _begin(self, payload):
        owner = payload.get("gesture_id")
        if self.gateway_factory is make_digital_gateway and (not PENDANT_HARDWARE_REVIEWED or not owner or self.readiness is None):
            raise PendantExecutorError("Hardware readiness review required.")
        if owner and (not isinstance(owner, str) or len(owner) < 16 or len(owner) > 100):
            raise PendantExecutorError("Invalid gesture identity.")
        self._owner = owner
        self._seq = 0
        self._generation = 0
        self._renewed.clear()
        self._last_intent = self._last_feedback_s = None
        self._trace = []
        self._live_session = str(payload.get("live_session_id") or "")
        self._requested = payload.get("requested_tcp_xyz_m")
        self._original_requested = self._requested
        self._trace_intent = dict(
            intent_generation=None, intent_seq=None, intent_received_monotonic_s=None,
            intent_blocked=None, intent_clamped=None, intent_accepted_degrees=None,
        )
        self._motion_id = payload.get("motion_sha256")
        self.state.update(ready_token=None, requested_error_mm=None, hold_peak_mm=None, executed_motion_sha256=None,
                          requested_tcp_xyz_m=self._requested, motion_sha256=self._motion_id,
                          endpoint_error_mm=None, observed_tcp_xyz_m=None, target_reached=False)

    def _renew(self, owner, seq, ready_token):
        if self._check_deadman_or_abort():
            raise PendantExecutorError("Expired or stopped gesture.")
        if self._owner:
            if owner != self._owner or type(seq) is not int or seq <= self._seq:
                raise PendantExecutorError("Stale or foreign gesture update.")
            self._seq = seq
            if self.state.get("ready_token") != ready_token:
                # A request already in flight before arming cannot authorize motion.
                if ready_token is not None or self.state["state"] != "arming":
                    raise PendantExecutorError("Invalid readiness acknowledgement.")
                return
        self.last_heartbeat_s = self.clock()
        self._renewed.set()

    def _alive(self):
        reason = self._check_deadman_or_abort()
        if reason:
            raise PendantExecutorError(reason)

    def _await_hold(self):
        # A delayed start alone cannot initiate arming. The client must still
        # be holding after receiving the server's unpredictable session ID.
        if self._owner:
            while not self._renewed.wait(.01):
                self._alive()
        self._alive()

    def _arm(self, gateway, route):
        self._alive()
        if gateway.identity.follower_calibration_sha256 != self.follower_profile:
            raise PendantExecutorError("Unexpected follower calibration.")
        opts = {}
        if isinstance(gateway, SO101PhysicalGateway):
            if gateway.compensate_gravity_lag or gateway.gravity_lag_compensator is not None:
                raise PendantExecutorError("Unexpected downstream compensation.")
            if not PENDANT_HARDWARE_REVIEWED or not self._owner or self.readiness is None:
                raise PendantExecutorError("Missing supervised readiness checks.")
            gateway.command_guard = self._alive
            opts["check_alive"] = self._alive
        registration = gateway.arm_digital_leader(route=route, reuse_nearby_retained_goal=True, **opts)
        self._alive()
        return registration

    def _confirm_armed(self, gateway, route, start):
        if self._owner:
            with self.lock:
                self._renewed.clear()
                self.state.update(ready_token=secrets.token_urlsafe(16), phase="awaiting_hold")
            self._await_hold()
        if isinstance(gateway, SO101PhysicalGateway):
            before = self.clock()
            actual = gateway.observe_armed_follower()
            self._alive()
            if self.clock() - before > .1 or np.max(abs(actual-start)) > .25:
                raise PendantExecutorError("stale_or_invalid_feedback")
            self._last_feedback_s = before
            route.check_observation(actual)
            return actual
        return start.copy()

    def _trace_decision(self, now, *, stale=None, goal=None):
        # Drag callers hold the goal lock. A newer target may arrive during route checks or I/O.
        return dict(
            self._trace_intent,
            decision_monotonic_s=now,
            original_requested_tcp_xyz_m=self._original_requested,
            requested=self._requested,
            accepted=self.state.get("target_degrees"),
            decision_goal_degrees=None if goal is None else goal.tolist(),
            intent_stale=stale,
            active_intent_monotonic_s=self._last_intent,
        )

    def _sample(self, gateway, route, cmd, measured, elapsed, desired, start, *, decision):
        if (cmd.shape != (6,) or not np.isfinite(cmd).all()
                or np.any(cmd < gateway.lower_limits) or np.any(cmd > gateway.upper_limits)
                or np.any(abs(cmd-start) >= EXCURSION)):
            raise PendantExecutorError("Command outside calibrated motion envelope.")
        route.check(measured, cmd, self._alive)
        self._alive()
        sent_at = self.clock()
        if self._last_feedback_s is not None and sent_at-self._last_feedback_s > .15:
            raise PendantExecutorError("stale_or_invalid_feedback")
        gateway.leader.set_target(cmd.copy())
        if isinstance(gateway, SO101PhysicalGateway):
            sample = gateway.sample(elapsed, exact_requested_degrees=cmd)
        else:
            sample = gateway.sample(elapsed)
        read_at = self.clock()
        actual = np.asarray(sample.get("follower_actual_position_degrees"), dtype=float)
        sent = np.asarray(sample.get("follower_command_degrees", cmd), dtype=float)
        if (actual.shape != (6,) or not np.isfinite(actual).all() or read_at-sent_at > .1
                or sample.get("elapsed_seconds", elapsed) != elapsed
                or sample.get("elapsed_s", elapsed) != elapsed):
            raise PendantExecutorError("stale_or_invalid_feedback")
        stamps = sample.get("observability_timestamps")
        active_intent = decision["active_intent_monotonic_s"]
        self._trace.append(dict(decision, t=elapsed, desired=desired.tolist(), command=sent.tolist(),
                                actual=actual.tolist(),
                                observability_timestamps=dict(stamps) if isinstance(stamps, Mapping) else None,
                                sample_ms=1000*(read_at-sent_at),
                                intent_age_ms=None if active_intent is None else
                                1000*(sent_at-active_intent)))
        if not np.array_equal(sent, cmd):
            raise PendantExecutorError("Gateway command diverged from checked trajectory.")
        if np.max(abs(desired[:5]-actual[:5])) > MAX_DRAG_TRACKING_ERROR_DEG:
            raise PendantExecutorError("tracking_error_limit_exceeded")
        route.check_observation(actual)
        with self.lock:
            self._last_feedback_s = read_at
            self.state["measured_degrees"] = actual.tolist()
        return actual

    def _verify_endpoint(self, measured, goal):
        service = self._get_kinematics()
        def tcp(row):
            pose = physical_values_to_sim(row, self._gripper_bounds)
            with service._lock:
                return np.array(service._eval_fk_unlocked(pose, run_sync_route=False)["tcp_xyz_m"])
        observed = tcp(measured)
        endpoint = tcp(goal)
        error = float(np.linalg.norm(observed-endpoint)*1000)
        requested_error = (float(np.linalg.norm(observed-self._requested)*1000)
                           if self._requested is not None else error)
        # A single good final tick can mask a miss during the commanded hold.
        # Check the original Cartesian request, including any planning residual.
        peak = None
        if self._requested is not None:
            tail = self._trace[-6:]
            gaps = np.diff([s["t"] for s in tail])
            if (len(tail) != 6 or not np.allclose([s["desired"] for s in tail], goal, rtol=0, atol=1e-6)
                    or not np.all((gaps > 0) & (gaps <= .100001))
                    or tail[-1]["t"] - tail[0]["t"] < .249999):
                raise PendantExecutorError("endpoint_unverified")
            distances = [np.linalg.norm(tcp(s["actual"])-self._requested)*1000 for s in tail]
            if not np.isfinite(distances).all():
                raise PendantExecutorError("endpoint_unverified")
            peak = float(max(distances))
        self._alive()
        with self.lock:
            self.state.update(endpoint_error_mm=error, hold_peak_mm=peak, observed_tcp_xyz_m=observed.tolist(),
                              requested_error_mm=requested_error)
        if (self.clock()-self._last_feedback_s > .15 or error > 3 or requested_error > 3
                or (peak is not None and peak > 3)
                or max(abs(measured[:5]-goal[:5])) > 1 or abs(measured[5]-goal[5]) > 2):
            raise PendantExecutorError("endpoint_unverified")

    def heartbeat(self, session_id: str, owner=None, seq=None, ready_token=None) -> dict[str, Any]:
        with self.lock:
            if not session_id or session_id != self.session_id:
                raise PendantExecutorError("Unknown or expired Pendant execution session.")
            if self.state["state"] in {"arming", "moving", "holding", "dragging"}:
                self._renew(owner, seq, ready_token)
            return self.snapshot()

    def start_drag(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Start a held-drag live-follow session (drag gesture acts as the deadman)."""
        if payload.get("workcell_clear_confirmed") is not True:
            raise PendantExecutorError(
                "Confirm the workcell is clear and the arm is supported before live dragging."
            )
        if payload.get("supply_cutoff_ready") is not True:
            raise PendantExecutorError(
                "Confirm the physical supply cutoff is within reach before live dragging."
            )
        if payload.get("live_drag_armed") is not True:
            raise PendantExecutorError(
                "Explicitly arm Live Drag mode before dragging the physical robot."
            )

        sample_age = payload.get("measured_sample_age_s")
        if sample_age is None:
            raise PendantExecutorError("A fresh measured sample is required.")
        if sample_age is not None:
            try:
                age_val = float(sample_age)
            except (TypeError, ValueError) as exc:
                raise PendantExecutorError("measured_sample_age_s must be numeric.") from exc
            if not math.isfinite(age_val) or age_val < 0.0 or age_val > MAX_MEASURED_AGE_S:
                raise PendantExecutorError(
                    f"Measured pose feedback is stale ({age_val:.2f}s > {MAX_MEASURED_AGE_S:.1f}s). "
                    "Wait for fresh live encoder telemetry before live dragging."
                )

        preview_start_rad = self._validate_six_rad(
            payload.get("preview_start_joints_rad"), "preview_start_joints_rad"
        )
        preview_start_phys = _sim_rad_to_physical_units(preview_start_rad, self._gripper_bounds)

        raw_speed = payload.get("speed_percent", 50)
        try:
            speed_percent = float(raw_speed)
        except (TypeError, ValueError) as exc:
            raise PendantExecutorError("speed_percent must be numeric.") from exc
        if not math.isfinite(speed_percent):
            raise PendantExecutorError("speed_percent must be finite.")
        speed_percent = max(25.0, min(100.0, speed_percent))
        use_feedforward = bool(payload.get("use_feedforward", False))

        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise PendantExecutorConflict(
                    "A physical Pendant session is already in progress."
                )
            self._begin(payload)
            session_id = secrets.token_urlsafe(16)
            self.session_id = session_id
            now = self.clock()
            self.last_heartbeat_s = now
            self.stop_reason = None
            self.stop_event.clear()
            self.estop_event.clear()
            self._drag_goal_phys = preview_start_phys.copy()
            self._drag_goal_rad = preview_start_rad.copy()
            self._drag_desired_phys = preview_start_phys.copy()
            self._drag_lower = None
            self._drag_upper = None
            self.state.update(
                {
                    "mode": "drag",
                    "state": "arming",
                    "session_id": session_id,
                    "plan_sha256": None,
                    "speed_percent": round(speed_percent, 1),
                    "feedforward_requested": use_feedforward,
                    "feedforward_active": False,
                    "feedforward_model": None,
                    "measured_degrees": None,
                    "desired_degrees": preview_start_phys.round(3).tolist(),
                    "commanded_degrees": preview_start_phys.round(3).tolist(),
                    "target_degrees": preview_start_phys.round(3).tolist(),
                    "drag_target_tcp_mm": None,
                    "drag_target_blocked": False,
                    "drag_target_clamped": False,
                    "drag_block_reason": None,
                    "drag_updates_received": 0,
                    "drag_updates_accepted": 0,
                    "tracking_error_deg": [0.0] * 6,
                    "max_tracking_error_deg": 0.0,
                    "step_index": 0,
                    "total_steps": 0,
                    "progress": 0.0,
                    "phase": "arming",
                    "release_verified": None,
                    "stop_reason": None,
                    "error": None,
                    "started_at": datetime.now(UTC).isoformat(),
                    "completed_at": None,
                    "receipt_path": None,
                }
            )
            worker = threading.Thread(
                target=self._run_drag_session,
                name=f"sim2claw-pendant-drag-{session_id[:8]}",
                args=(
                    session_id,
                    preview_start_phys,
                    speed_percent,
                    use_feedforward,
                ),
                daemon=True,
            )
            self.thread = worker
            worker.start()
            return self.snapshot()

    def update_drag(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Renew deadman heartbeat and update live-follow drag target (IK + SyncRoute checked)."""
        session_id = str(payload.get("session_id") or "")
        with self.lock:
            if not session_id or session_id != self.session_id:
                raise PendantExecutorError("Unknown or expired Pendant drag session.")
            if self.state.get("mode") != "drag":
                raise PendantExecutorError("Active Pendant session is not a live drag session.")
            active_now = self.state["state"] in {"arming", "dragging"}
            if not active_now:
                return self.snapshot()
            self._renew(payload.get("gesture_id"), payload.get("seq"), payload.get("ready_token"))
            self.state["drag_updates_received"] = int(self.state.get("drag_updates_received", 0)) + 1
            if self.state["state"] != "dragging":
                return self.snapshot()
            if self._owner and payload.get("delta_xyz_m") is not None:
                raise PendantExecutorError("Use an absolute drag target.")
            self._generation += 1
            generation = self._generation
            received = self.clock()
            seed_rad = self._drag_goal_rad.copy()
            if self._owner:
                if self._last_feedback_s is None or received-self._last_feedback_s > .15:
                    raise PendantExecutorError("stale_or_invalid_feedback")
                # Bound outstanding goal relative to feedback, not an old unreachable cursor.
                measured = np.array(self.state["measured_degrees"])
                seed_rad = physical_values_to_sim(measured, self._gripper_bounds)
            lower = None if self._drag_lower is None else self._drag_lower.copy()
            upper = None if self._drag_upper is None else self._drag_upper.copy()

        has_target = any(
            payload.get(k) is not None
            for k in (
                "target_tcp_xyz_m",
                "delta_xyz_m",
                "target_joints_rad",
                "delta_wrist_pitch_rad",
                "delta_wrist_roll_rad",
                "wrist_roll_rad",
                "gripper_rad",
            )
        )
        if not has_target:
            return self.snapshot()

        if seed_rad is None:
            return self.snapshot()

        kinematics = self._get_kinematics()
        blocked = False
        clamped = False
        block_reason: str | None = None
        candidate_rad: np.ndarray | None = None
        tcp_mm: list[float] | None = None

        if self._owner and payload.get("target_joints_rad") is not None:
            raise PendantExecutorError("Use the checked move preview for joint targets.")
        if payload.get("target_joints_rad") is not None:
            cand_arr = self._validate_six_rad(payload["target_joints_rad"], "target_joints_rad")
            fk = kinematics.forward_kinematics(cand_arr)
            candidate_rad = np.asarray(fk["joints_rad"], dtype=np.float64)
            tcp_mm = list(fk["tcp_xyz_mm"])
            if not fk.get("sync_route_ok", True):
                blocked = True
                block_reason = fk.get("sync_route_error") or "Target blocked by SyncRoute."
        elif (self._owner or payload.get("constrain_cartesian") is True) and payload.get("target_tcp_xyz_m") is not None:
            candidate_rad, tcp_mm, clamped, block_reason = self._constrain_drag_target(
                kinematics, seed_rad, payload, lower, upper
            )
            blocked = candidate_rad is None
        else:
            solved = kinematics.solve_ik(
                current_joints_rad=seed_rad,
                target_tcp_xyz_m=payload.get("target_tcp_xyz_m"),
                delta_xyz_m=payload.get("delta_xyz_m"),
                frame=str(payload.get("frame") or "world"),
                approach_mode=str(payload.get("approach_mode") or "preserve"),
                delta_wrist_pitch_rad=float(payload.get("delta_wrist_pitch_rad") or 0.0),
                delta_wrist_roll_rad=float(payload.get("delta_wrist_roll_rad") or 0.0),
                wrist_roll_rad=(
                    float(payload["wrist_roll_rad"])
                    if payload.get("wrist_roll_rad") is not None
                    else None
                ),
                gripper_rad=(
                    float(payload["gripper_rad"])
                    if payload.get("gripper_rad") is not None
                    else None
                ),
            )
            candidate_rad = np.asarray(solved["joints_rad"], dtype=np.float64)
            tcp_mm = list(solved["tcp_xyz_mm"])
            if not solved.get("sync_route_ok", True):
                blocked = True
                block_reason = solved.get("sync_route_error") or "Target blocked by SyncRoute."
            elif solved.get("reach_clamped") or float(solved.get("ik_residual_mm", 0.0)) > MAX_DRAG_IK_RESIDUAL_MM:
                blocked = True
                block_reason = (
                    f"Drag target outside safe reach (IK residual {float(solved.get('ik_residual_mm', 0.0)):.1f} mm)."
                )

        candidate_phys = (
            _sim_rad_to_physical_units(candidate_rad, self._gripper_bounds)
            if candidate_rad is not None else None
        )
        if not blocked and candidate_phys is not None and lower is not None and upper is not None:
            if not bool(np.all(candidate_phys >= lower - 1e-6) and np.all(candidate_phys <= upper + 1e-6)):
                blocked = True
                block_reason = "Drag target leaves calibrated follower joint limits."

        with self.lock:
            if (
                session_id != self.session_id or self.state["state"] != "dragging"
                or self.stop_reason is not None or generation != self._generation
                or self.clock()-received > .15 or self._check_deadman_or_abort()
            ):
                return self.snapshot()
            self._requested = payload.get("target_tcp_xyz_m")
            if self._original_requested is None:
                self._original_requested = self._requested
            # Only a published target gets a generation here. Heartbeats can advance _generation.
            self._trace_intent = dict(
                intent_generation=generation,
                intent_seq=payload.get("seq"),
                intent_received_monotonic_s=received,
                intent_blocked=blocked,
                intent_clamped=clamped,
                intent_accepted_degrees=None if blocked else candidate_phys.tolist(),
            )
            self.state["requested_tcp_xyz_m"] = self._requested
            self._last_intent = None if blocked else received
            self.state["drag_target_clamped"] = clamped
            if blocked:
                self.state["drag_target_blocked"] = True
                self.state["drag_block_reason"] = block_reason
                if clamped:
                    self.state["drag_target_tcp_mm"] = tcp_mm
            else:
                assert candidate_phys is not None
                self._drag_goal_phys = candidate_phys
                self._drag_goal_rad = candidate_rad
                self.state["target_degrees"] = [round(float(v), 3) for v in candidate_phys]
                self.state["drag_target_tcp_mm"] = tcp_mm
                self.state["drag_target_blocked"] = False
                self.state["drag_block_reason"] = block_reason
                self.state["drag_updates_accepted"] = int(self.state.get("drag_updates_accepted", 0)) + 1
            return self.snapshot()

    def _constrain_drag_target(self, kinematics, seed_rad, payload, lower, upper):
        solved = kinematics.project_drag(
            current_joints_rad=seed_rad, target_tcp_xyz_m=payload["target_tcp_xyz_m"],
            approach_mode=str(payload.get("approach_mode") or "preserve"),
            lower=lower, upper=upper,
        )
        candidate = None if solved["blocked"] else np.array(solved["joints_rad"])
        return candidate, solved["tcp_xyz_mm"], solved["limited"], solved["constraint"]

    def release(
        self,
        session_id: str | None = None,
        *,
        reason: str = "deadman_released",
    ) -> dict[str, Any]:
        with self.lock:
            if session_id is not None and self.session_id is not None and session_id != self.session_id:
                return self.snapshot()
            if self.stop_reason is None and self.state["state"] in {"arming", "moving", "holding", "dragging"}:
                self.stop_reason = reason
            self.stop_event.set()
            return self.snapshot()

    def emergency_stop(self) -> dict[str, Any]:
        with self.lock:
            self.stop_reason = "operator_estop"
            self.estop_event.set()
            self.stop_event.set()
            return self.snapshot()

    def shutdown(self) -> None:
        self.emergency_stop()
        with self.lock:
            worker = self.thread
        if worker is not None and worker.is_alive():
            # The worker owns the bus through the entire post-disable observation.
            worker.join(timeout=3.0 + RELEASE_SAMPLES * MAX_GAP_S)
            if worker.is_alive():
                raise PendantExecutorError("Shutdown timed out while awaiting torque release evidence.")

    def _check_deadman_or_abort(self) -> str | None:
        if self.estop_event.is_set():
            return "operator_estop"
        if self.stop_event.is_set():
            with self.lock:
                return self.stop_reason or "deadman_released"
        with self.lock:
            age = self.clock() - self.last_heartbeat_s
        if self.readiness is not None and not self.readiness(self._live_session):
            return "camera_or_session_lost"
        if age > self.deadman_timeout_s:
            return "deadman_heartbeat_timeout"
        return None

    def _sleep_interruptible(self, duration_s: float) -> str | None:
        if duration_s <= 0.0:
            return self._check_deadman_or_abort()
        deadline = self.clock() + duration_s
        while True:
            reason = self._check_deadman_or_abort()
            if reason is not None:
                return reason
            remaining = deadline - self.clock()
            if remaining <= 0.0:
                return None
            self.sleep(min(remaining, 0.015))

    def _write_receipt(self, session_id: str, receipt: dict[str, Any]) -> str | None:
        try:
            out_dir = self.repo_root / "runs" / "pendant-execute"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            path = out_dir / f"{stamp}_{session_id[:10]}.json"
            path.write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return str(path.relative_to(self.repo_root))
        except Exception:
            return None

    def _release_gateway(self, gateway, result: _Release) -> None:
        # ExitStack calls this before yielding exclusive ownership to another client.
        with self.lock:
            self.state["state"] = "releasing"
            self.state["phase"] = "releasing"
        try:
            if gateway.connected:
                result.report = gateway.release_with_trace()
                result.issue = release_issue(result.report)
            else:
                gateway.close()
        except Exception as error:
            result.issue = f"Torque release error ({error}) — verify physical supply cutoff."
            result.exception = True

    def _run_session(
        self,
        session_id: str,
        plan_sha256: str,
        preview_start_phys: np.ndarray,
        target_phys: np.ndarray,
        speed_percent: float,
        use_feedforward: bool,
    ) -> None:
        gateway = None
        release = _Release()
        final_state = "completed"
        final_reason: str | None = None
        final_error: str | None = None
        samples_completed = 0
        max_err_deg = 0.0
        ff_active = False
        ff_model_path: str | None = None
        measured_start_list: list[float] | None = None
        total_steps = 0

        try:
            self._await_hold()
            if self.before_arm_hook is not None:
                self.before_arm_hook()

            with self.exclusive_lock_factory(), contextlib.ExitStack() as shutdown:
                pre_abort = self._check_deadman_or_abort()
                if pre_abort is not None:
                    final_state = "aborted" if pre_abort != "deadman_released" else "stopped"
                    final_reason = pre_abort
                    return

                gateway = self.gateway_factory()
                shutdown.callback(self._release_gateway, gateway, release)
                route = self.route_factory(gateway.identity.follower_calibration_sha256)

                registration = self._arm(gateway, route)
                measured_start = np.array(
                    registration["loaded_settle"][-1]["position"], dtype=np.float64
                )
                measured_start_list = [round(float(v), 3) for v in measured_start]

                with self.lock:
                    self._last_feedback_s = self.clock()
                    self.state["measured_degrees"] = measured_start.tolist()
                # Reject if the physical arm moved away from the operator's previewed pose
                start_delta = np.abs(measured_start - preview_start_phys)
                if (
                    float(np.max(start_delta[:5])) > MAX_START_DRIFT_DEG
                    or float(start_delta[5]) > MAX_START_DRIFT_GRIPPER_PCT
                ):
                    raise PendantExecutorError(
                        f"Physical start pose differs from preview by "
                        f"{float(np.max(start_delta[:5])):.1f}° body / {float(start_delta[5]):.1f}% gripper. "
                        "Enable Live Mirror and re-plan from the arm's actual position."
                    )

                compiled = compile_move(measured_start, target_phys, speed_percent)
                traj = compiled["q_des"]
                labels = compiled["labels"]
                total_steps = len(traj)-1
                lower = np.asarray(gateway.lower_limits)
                upper = np.asarray(gateway.upper_limits)
                validate_move(compiled, route, lower, upper, self._alive, self.max_duration_s)
                self.state["executed_motion_sha256"] = motion_sha256(
                    self.follower_profile, compiled, self._requested, speed_percent, use_feedforward)
                ff = None
                if use_feedforward:
                    ff, ff_model_path = self.feedforward_factory()
                    if ff is not None:
                        ff.reset()
                        ff_active = True
                    elif self._owner:
                        raise PendantExecutorError("Requested feedforward model is unavailable.")

                measured = self._confirm_armed(gateway, route, measured_start)
                with self.lock:
                    self.state.update(
                        {
                            "state": "moving",
                            "phase": "pendant_move",
                            "feedforward_active": ff_active,
                            "feedforward_model": ff_model_path,
                            "measured_degrees": measured.tolist(),
                            "desired_degrees": measured_start_list,
                            "commanded_degrees": measured_start_list,
                            "total_steps": total_steps,
                            "step_index": 0,
                            "progress": 0.0,
                        }
                    )

                start_time = self.clock()
                next_tick = start_time
                dt_s = 1.0 / CONTROL_HZ

                governor = CommandDynamics(measured_start, np.array([MAX_BODY_SPEED_DEG_S]*5+
                                            [MAX_GRIPPER_SPEED_PCT_S])*speed_percent/100)
                for idx in range(1, len(traj)):
                    abort = self._check_deadman_or_abort()
                    if abort is not None:
                        final_state = "stopped" if abort == "deadman_released" else "aborted"
                        final_reason = abort
                        break

                    due = max(start_time + idx * dt_s, next_tick)
                    sleep_abort = self._sleep_interruptible(due - self.clock())
                    if sleep_abort is not None:
                        final_state = "stopped" if sleep_abort == "deadman_released" else "aborted"
                        final_reason = sleep_abort
                        break

                    now = self.clock()
                    next_tick = now + dt_s
                    if now - start_time > self.max_duration_s:
                        final_state = "aborted"
                        final_reason = "max_duration_exceeded"
                        break

                    q_des = traj[idx]
                    if ff is not None:
                        cmd = ff.step(
                            traj,
                            idx,
                            dt_s,
                            measured,
                            lower_limits=lower,
                            upper_limits=upper,
                        )
                    else:
                        cmd = np.clip(q_des, lower, upper)

                    if ff is not None:
                        cmd = governor.advance(cmd)
                    else:
                        governor.position = cmd.copy()
                    measured = self._sample(gateway, route, cmd, measured, now-start_time,
                                            q_des, measured_start, decision=self._trace_decision(now))
                    err = q_des - measured
                    step_max_err = float(np.max(np.abs(err[:5])))
                    max_err_deg = max(max_err_deg, step_max_err)
                    samples_completed += 1
                    phase = labels[idx] if idx < len(labels) else "pendant_move"
                    is_hold = phase.endswith("_hold")

                    with self.lock:
                        self.state.update(
                            {
                                "state": "holding" if is_hold else "moving",
                                "phase": phase,
                                "measured_degrees": [round(float(v), 3) for v in measured],
                                "desired_degrees": [round(float(v), 3) for v in q_des],
                                "commanded_degrees": [round(float(v), 3) for v in cmd],
                                "tracking_error_deg": [round(float(v), 2) for v in err],
                                "max_tracking_error_deg": round(max_err_deg, 2),
                                "step_index": idx,
                                "total_steps": total_steps,
                                "progress": round(min(1.0, idx / total_steps), 4),
                            }
                        )
                else:
                    self._verify_endpoint(measured, target_phys)
                    final_state = "completed"
                    final_reason = "target_reached"

        except (PendantExecutorError, PhysicalGatewayError, ValueError, RuntimeError) as error:
            final_state = "error"
            final_reason = "execution_error"
            final_error = str(error)
            reason = self._check_deadman_or_abort() or str(error)
            if reason in {"stale_or_invalid_feedback", "tracking_error_limit_exceeded",
                          "endpoint_unverified", "deadman_released", "deadman_heartbeat_timeout",
                          "operator_estop", "camera_or_session_lost"}:
                final_state = "stopped" if reason == "deadman_released" else "aborted"
                final_reason = reason
        except Exception as error:
            final_state = "error"
            final_reason = "unexpected_error"
            final_error = f"{type(error).__name__}: {error}"
        finally:
            release_report = release.report
            release_verified = None if release_report is None else release.issue is None
            if measured_start_list is not None and release_report is None and not release.issue:
                release.issue = "Gateway disconnected without a release trace."
            if release.issue:
                release_verified = False
                final_state = "error"
                final_reason = "release_exception" if release.exception else "release_verification_failed"
                final_error = f"{final_error} / {release.issue}" if final_error else release.issue

            completed_at = datetime.now(UTC).isoformat()
            receipt_payload = {
                "schema_version": PENDANT_RECEIPT_SCHEMA,
                "proof_class": ("physical_operator_gated_pendant_move" if isinstance(gateway, SO101PhysicalGateway) else "fake_gateway_move" if gateway else "no_gateway"),
                "session_id": session_id,
                "plan_sha256": plan_sha256,
                "final_state": final_state,
                "stop_reason": final_reason,
                "error": final_error,
                "speed_percent": round(speed_percent, 1),
                "feedforward_active": ff_active,
                "feedforward_model": ff_model_path,
                "preview_start_degrees": [round(float(v), 3) for v in preview_start_phys],
                "measured_start_degrees": measured_start_list,
                "target_degrees": [round(float(v), 3) for v in target_phys],
                "requested_tcp_xyz_m": self._requested,
                "motion_sha256": self._motion_id,
                "executed_motion_sha256": self.state.get("executed_motion_sha256"),
                "observed_tcp_xyz_m": self.state.get("observed_tcp_xyz_m"),
                "endpoint_error_mm": self.state.get("endpoint_error_mm"),
                "requested_error_mm": self.state.get("requested_error_mm"),
                "hold_peak_mm": self.state.get("hold_peak_mm"),
                "trace": self._trace,
                "samples_completed": samples_completed,
                "total_steps": total_steps,
                "max_tracking_error_deg": round(max_err_deg, 2),
                "release_verified": release_verified,
                "release_report": release_report,
                "completed_at": completed_at,
            }
            receipt_rel = self._write_receipt(session_id, receipt_payload)

            with self.lock:
                self.state.update(
                    {
                        "target_reached": final_state == "completed" and release_verified is True,
                        "state": final_state,
                        "phase": final_state,
                        "stop_reason": final_reason,
                        "error": final_error,
                        "release_verified": release_verified,
                        "completed_at": completed_at,
                        "receipt_path": receipt_rel,
                    }
                )

    def _run_drag_session(
        self,
        session_id: str,
        preview_start_phys: np.ndarray,
        speed_percent: float,
        use_feedforward: bool,
    ) -> None:
        gateway = None
        release = _Release()
        final_state = "stopped"
        final_reason: str | None = None
        final_error: str | None = None
        samples_completed = 0
        max_err_deg = 0.0
        ff_active = False
        ff_model_path: str | None = None
        measured_start_list: list[float] | None = None
        final_target_list: list[float] = [round(float(v), 3) for v in preview_start_phys]

        try:
            self._await_hold()
            if self.before_arm_hook is not None:
                self.before_arm_hook()

            with self.exclusive_lock_factory(), contextlib.ExitStack() as shutdown:
                pre_abort = self._check_deadman_or_abort()
                if pre_abort is not None:
                    final_state = "stopped" if pre_abort == "deadman_released" else "aborted"
                    final_reason = pre_abort
                    return

                gateway = self.gateway_factory()
                shutdown.callback(self._release_gateway, gateway, release)
                route = self.route_factory(gateway.identity.follower_calibration_sha256)

                registration = self._arm(gateway, route)
                measured_start = np.array(
                    registration["loaded_settle"][-1]["position"], dtype=np.float64
                )
                measured_start_list = [round(float(v), 3) for v in measured_start]

                with self.lock:
                    self._last_feedback_s = self.clock()
                    self.state["measured_degrees"] = measured_start.tolist()
                # Reject if the physical arm moved away from the operator's live mirrored pose
                start_delta = np.abs(measured_start - preview_start_phys)
                if (
                    float(np.max(start_delta[:5])) > MAX_START_DRIFT_DEG
                    or float(start_delta[5]) > MAX_START_DRIFT_GRIPPER_PCT
                ):
                    raise PendantExecutorError(
                        f"Physical start pose differs from live view by "
                        f"{float(np.max(start_delta[:5])):.1f}° body / {float(start_delta[5]):.1f}% gripper. "
                        "Wait for fresh Live Mirror sync before dragging."
                    )

                lower = np.asarray(gateway.lower_limits, dtype=np.float64)
                upper = np.asarray(gateway.upper_limits, dtype=np.float64)
                route.check_observation(measured_start)
                measured_start_rad = physical_values_to_sim(measured_start, self._gripper_bounds)

                ff = None
                if use_feedforward:
                    ff, ff_model_path = self.feedforward_factory()
                    if ff is not None:
                        ff.reset()
                        ff_active = True
                    elif self._owner:
                        raise PendantExecutorError("Requested feedforward model is unavailable.")

                measured = self._confirm_armed(gateway, route, measured_start)
                with self.lock:
                    self._drag_lower = lower.copy()
                    self._drag_upper = upper.copy()
                    self._drag_desired_phys = measured_start.copy()
                    # Anchor initial drag goal to the actual measured start pose (zero jump)
                    self._drag_goal_phys = measured_start.copy()
                    self._drag_goal_rad = measured_start_rad.copy()
                    self.state.update(
                        {
                            "state": "dragging",
                            "phase": "live_drag",
                            "feedforward_active": ff_active,
                            "feedforward_model": ff_model_path,
                            "measured_degrees": measured.tolist(),
                            "desired_degrees": measured_start_list,
                            "commanded_degrees": measured_start_list,
                            "target_degrees": measured_start_list,
                            "step_index": 0,
                        }
                    )

                dt_s = 1.0 / CONTROL_HZ
                scale = speed_percent / 100.0
                max_step = np.array(
                    [
                        min(MAX_BODY_SPEED_DEG_S * scale, BODY_COMMAND_RATE_LIMIT_DEG_S * 0.85),
                        min(MAX_BODY_SPEED_DEG_S * scale, BODY_COMMAND_RATE_LIMIT_DEG_S * 0.85),
                        min(MAX_BODY_SPEED_DEG_S * scale, BODY_COMMAND_RATE_LIMIT_DEG_S * 0.85),
                        min(MAX_BODY_SPEED_DEG_S * scale, BODY_COMMAND_RATE_LIMIT_DEG_S * 0.85),
                        min(
                            MAX_WRIST_ROLL_SPEED_DEG_S * scale,
                            WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S * 0.85,
                        ),
                        min(
                            MAX_GRIPPER_SPEED_PCT_S * scale,
                            GRIPPER_COMMAND_RATE_LIMIT_S * 0.85,
                        ),
                    ],
                    dtype=np.float64,
                ) * dt_s
                gateway_cmd_slew = np.array(
                    [
                        BODY_COMMAND_RATE_LIMIT_DEG_S,
                        BODY_COMMAND_RATE_LIMIT_DEG_S,
                        BODY_COMMAND_RATE_LIMIT_DEG_S,
                        BODY_COMMAND_RATE_LIMIT_DEG_S,
                        WRIST_ROLL_COMMAND_RATE_LIMIT_DEG_S,
                        GRIPPER_COMMAND_RATE_LIMIT_S,
                    ],
                    dtype=np.float64,
                ) * dt_s * 0.92

                q_prev = measured_start.copy()
                q_des = measured_start.copy()
                prev_cmd = measured_start.copy()
                start_time = self.clock()
                next_tick = start_time
                governor = CommandDynamics(measured_start, max_step/dt_s)
                idx = 0

                while True:
                    idx += 1
                    abort = self._check_deadman_or_abort()
                    if abort is not None:
                        final_state = "stopped" if abort == "deadman_released" else "aborted"
                        final_reason = abort
                        break

                    due = max(start_time + idx * dt_s, next_tick)
                    sleep_abort = self._sleep_interruptible(due - self.clock())
                    if sleep_abort is not None:
                        final_state = "stopped" if sleep_abort == "deadman_released" else "aborted"
                        final_reason = sleep_abort
                        break

                    now = self.clock()
                    next_tick = now + dt_s
                    if now - start_time > self.max_drag_duration_s:
                        final_state = "aborted"
                        final_reason = "max_duration_exceeded"
                        break

                    with self.lock:
                        goal = (
                            self._drag_goal_phys.copy()
                            if self._drag_goal_phys is not None
                            else q_des.copy()
                        )
                        stale = self._last_intent is None or now-self._last_intent > .15
                        if stale:
                            # Brake at the last command instead of pursuing a queued goal.
                            goal = prev_cmd.copy()
                            q_des = prev_cmd.copy()
                            self._last_intent = None
                            self.state["target_degrees"] = goal.tolist()
                        decision = self._trace_decision(now, stale=stale, goal=goal)
                    final_target_list = [round(float(v), 3) for v in goal]

                    delta = goal - q_des
                    step = np.clip(delta, -max_step, max_step)
                    candidate_des = np.clip(q_des + step, lower, upper)

                    step_blocked = False
                    step_block_reason: str | None = None
                    if float(np.max(np.abs(candidate_des - q_des))) > 1e-6:
                        try:
                            route.check(q_des, candidate_des, lambda: None)
                            next_des = candidate_des
                        except Exception as exc:
                            next_des = q_des.copy()
                            step_blocked = True
                            step_block_reason = str(exc)
                    else:
                        next_des = q_des.copy()

                    if ff is not None and not stale:
                        window = np.vstack([q_prev, q_des, next_des])
                        raw_cmd = ff.step(
                            window,
                            2,
                            dt_s,
                            measured,
                            lower_limits=lower,
                            upper_limits=upper,
                        )
                        cmd_delta = raw_cmd - prev_cmd
                        cmd = np.clip(
                            prev_cmd + np.clip(cmd_delta, -gateway_cmd_slew, gateway_cmd_slew),
                            lower,
                            upper,
                        )
                    else:
                        cmd = np.clip(next_des, lower, upper)

                    cmd = governor.advance(cmd)
                    measured = self._sample(gateway, route, cmd, measured, now-start_time,
                                            next_des, measured_start, decision=decision)
                    err = next_des - measured
                    step_max_err = float(np.max(np.abs(err[:5])))
                    max_err_deg = max(max_err_deg, step_max_err)
                    samples_completed += 1

                    q_prev = q_des
                    q_des = next_des
                    prev_cmd = cmd.copy()

                    with self.lock:
                        self._drag_desired_phys = q_des.copy()
                        self.state.update(
                            {
                                "measured_degrees": [round(float(v), 3) for v in measured],
                                "desired_degrees": [round(float(v), 3) for v in q_des],
                                "commanded_degrees": [round(float(v), 3) for v in cmd],
                                "tracking_error_deg": [round(float(v), 2) for v in err],
                                "max_tracking_error_deg": round(max_err_deg, 2),
                                "step_index": samples_completed,
                            }
                        )
                        if step_blocked:
                            self.state["drag_target_blocked"] = True
                            self.state["drag_block_reason"] = step_block_reason

                    if step_max_err > MAX_DRAG_TRACKING_ERROR_DEG:
                        final_state = "aborted"
                        final_reason = "tracking_error_limit_exceeded"
                        final_error = (
                            f"Live drag tracking error reached {step_max_err:.1f}° "
                            f"(limit {MAX_DRAG_TRACKING_ERROR_DEG:.0f}°) — halted and released torque."
                        )
                        break

        except (PendantExecutorError, PhysicalGatewayError, ValueError, RuntimeError) as error:
            final_state = "error"
            final_reason = "execution_error"
            final_error = str(error)
            reason = self._check_deadman_or_abort() or str(error)
            if reason in {"stale_or_invalid_feedback", "tracking_error_limit_exceeded",
                          "endpoint_unverified", "deadman_released", "deadman_heartbeat_timeout",
                          "operator_estop", "camera_or_session_lost"}:
                final_state = "stopped" if reason == "deadman_released" else "aborted"
                final_reason = reason
        except Exception as error:
            final_state = "error"
            final_reason = "unexpected_error"
            final_error = f"{type(error).__name__}: {error}"
        finally:
            release_report = release.report
            release_verified = None if release_report is None else release.issue is None
            if measured_start_list is not None and release_report is None and not release.issue:
                release.issue = "Gateway disconnected without a release trace."
            if release.issue:
                release_verified = False
                final_state = "error"
                final_reason = "release_exception" if release.exception else "release_verification_failed"
                final_error = f"{final_error} / {release.issue}" if final_error else release.issue

            completed_at = datetime.now(UTC).isoformat()
            receipt_payload = {
                "schema_version": PENDANT_RECEIPT_SCHEMA,
                "proof_class": ("physical_operator_gated_pendant_live_drag" if isinstance(gateway, SO101PhysicalGateway) else "fake_gateway_drag" if gateway else "no_gateway"),
                "session_id": session_id,
                "final_state": final_state,
                "stop_reason": final_reason,
                "error": final_error,
                "speed_percent": round(speed_percent, 1),
                "feedforward_active": ff_active,
                "feedforward_model": ff_model_path,
                "preview_start_degrees": [round(float(v), 3) for v in preview_start_phys],
                "measured_start_degrees": measured_start_list,
                "final_target_degrees": final_target_list,
                "requested_tcp_xyz_m": self._requested,
                "motion_sha256": self._motion_id,
                "executed_motion_sha256": self.state.get("executed_motion_sha256"),
                "observed_tcp_xyz_m": self.state.get("observed_tcp_xyz_m"),
                "endpoint_error_mm": self.state.get("endpoint_error_mm"),
                "trace": self._trace,
                "samples_completed": samples_completed,
                "max_tracking_error_deg": round(max_err_deg, 2),
                "release_verified": release_verified,
                "release_report": release_report,
                "completed_at": completed_at,
            }
            receipt_rel = self._write_receipt(f"drag_{session_id}", receipt_payload)

            with self.lock:
                self._drag_lower = None
                self._drag_upper = None
                self.state.update(
                    {
                        "state": final_state,
                        "phase": final_state,
                        "stop_reason": final_reason,
                        "error": final_error,
                        "release_verified": release_verified,
                        "completed_at": completed_at,
                        "receipt_path": receipt_rel,
                    }
                )
