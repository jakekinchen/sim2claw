"""Position-only timed trajectories under the control server's existing motion lock."""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from dataclasses import asdict
import time
from collections.abc import Callable
from typing import Any

from .arm import DEFAULT_MOTION_VELOCITY, SO101Arm
from .poses import JOINTS, STS3215_MAX_RES, pose_raw_to_user, user_to_raw


class Rejected(ValueError):
    def __init__(self, reason: str, code: int = -1):
        super().__init__(reason)
        self.code = code


def number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise Rejected("Expected a finite number")
    return float(value)


def validate(arm: SO101Arm, body: dict, initial: dict[str, float]):
    names = body["joints"]
    if (
        not isinstance(names, list)
        or not names
        or any(j not in JOINTS[:-1] for j in names)
        or len(set(names)) != len(names)
    ):
        raise Rejected("Expected unique revolute joint names", -2)
    points = body["points"]
    if not isinstance(points, list) or not 1 <= len(points) <= 500:
        raise Rejected("Expected 1..500 points")
    prev, last = initial, 0.0
    plan = []
    for i, point in enumerate(points):
        t = number(point["time"])
        if not isinstance(point["degrees"], list) or len(point["degrees"]) != len(
            names
        ):
            raise Rejected("Wrong position count")
        targets = {j: number(v) for j, v in zip(names, point["degrees"], strict=True)}
        dt = t - last
        for j, value in targets.items():
            bounds = arm.limits[j]
            if not float(bounds["min"]) <= value <= float(bounds["max"]):
                raise Rejected(f"{j} outside calibrated range")
        if i == 0 and t == 0:
            if any(abs(targets[j] - initial[j]) > 0.5 for j in names):
                raise Rejected("Zero-time start differs from encoders")
            prev = targets
            continue
        if dt < 0.02 - 1e-9 or t > 60:
            raise Rejected(
                "Points must increase by at least 20 ms and finish within 60 s"
            )
        # Cosine interpolation's peak speed is pi/2 times the mean speed.
        for j in names:
            delta = abs(targets[j] - prev[j]) * STS3215_MAX_RES / 360
            reserve = (
                12.5 * STS3215_MAX_RES / 360
                if body.get("compensation", "off") != "off"
                else 0
            )
            if math.pi / 2 * delta > (DEFAULT_MOTION_VELOCITY - reserve) * dt:
                raise Rejected(f"{j} exceeds nominal profile velocity")
        plan.append((t, targets))
        prev, last = targets, t
    if not plan:
        raise Rejected("Missing timed point")
    return names, plan


class TimedMotion:
    """A fixed cosine reference with independent send and measurement clocks."""

    def __init__(self, arm, state, names, plan, body, emit, cancelled):
        self.arm, self.state, self.names = arm, state, names
        self.emit, self.cancelled = emit, cancelled
        self.times = [0.0] + [t for t, _ in plan]
        start = dict(state.positions)
        if body["points"][0]["time"] == 0:
            start.update(zip(names, body["points"][0]["degrees"], strict=True))
        self.knots = [start] + [start | p for _, p in plan]
        self.held = dict(state.raw)
        self.writes, self.reads = [], []
        self.dispatch = []
        self.model_sha = None
        self.offsets = None
        self.trim = body.get("precision_finish", False)
        policy = body.get("compensation", "off")
        if (
            policy not in ("off", "wrist_feedforward", "arm_feedforward")
            or type(self.trim) is not bool
        ):
            raise Rejected("Invalid motion policy")
        if self.trim and body["grace_s"] < 0.45:
            raise Rejected("Precision finish needs settling time")
        if policy != "off":
            if policy == "wrist_feedforward" and names != ["wrist_roll"]:
                raise Rejected("wrist_feedforward requires wrist roll only")
            self._prepare_feedforward()
        self.origin = time.monotonic()
        self.deadline = self.origin + self.times[-1] + body["grace_s"]

    def reference(self, elapsed):
        i = bisect_right(self.times, elapsed)
        if i == len(self.times):
            return self.knots[-1]
        if not i:
            return self.knots[0]
        phase = (elapsed - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        s = 0.5 * (1 - math.cos(math.pi * phase))
        a, b = self.knots[i - 1], self.knots[i]
        return {j: a[j] + s * (b[j] - a[j]) for j in JOINTS}

    def _prepare_feedforward(self):
        import numpy as np
        from ..actuator_feedforward import DEFAULT_SYSID_V2_MODEL, SysIDv2Feedforward

        # Use the bench inverse model without its integral loop. Only the fixed
        # reference is previewed. Never use future observations or client gains.
        data = DEFAULT_SYSID_V2_MODEL.read_bytes()
        self.model_sha = hashlib.sha256(data).hexdigest()
        ff = SysIDv2Feedforward(json.loads(data), integral_gain=0)
        lo, hi = (
            np.array([self.arm.limits[j][k] for j in JOINTS]) for k in ("min", "max")
        )
        q = np.array(
            [
                [p[j] for j in JOINTS]
                for p in map(
                    self.reference, np.arange(math.ceil(self.times[-1] * 50) + 1) / 50
                )
            ]
        )
        indices = {j: JOINTS.index(j) for j in self.names}
        self.offsets = [dict.fromkeys(self.names, 0.0)]
        for i in range(1, len(q)):
            target = ff.step(
                q,
                i,
                0.02,
                q[i],
                lower_limits=lo,
                upper_limits=hi,
                grip_contact_mode=True,
            )
            offsets = {}
            for j, col in indices.items():
                correction = float(target[col] - q[i, col])
                if not math.isfinite(correction):
                    raise Rejected("Invalid model output")
                prev = self.offsets[-1][j]
                offsets[j] = max(-1.0, prev - 0.25, min(1.0, prev + 0.25, correction))
            self.offsets.append(offsets)

    def command(self, elapsed):
        self.dispatch.append(time.monotonic() - self.origin)
        desired = self.reference(elapsed)
        cmd = {j: desired[j] for j in self.names}
        if self.offsets is not None:
            idx = min(int(elapsed * 50), len(self.offsets) - 2)
            a, b = self.offsets[idx : idx + 2]
            for j in self.names:
                bounds = self.arm.limits[j]
                cmd[j] += a[j] + (b[j] - a[j]) * min(1.0, elapsed * 50 - idx)
                cmd[j] = max(bounds["min"], min(bounds["max"], cmd[j]))
        return {j: user_to_raw(j, v, self.arm.calibration) for j, v in cmd.items()}

    def interrupted(self):
        return self.arm.is_estop_active() or self.cancelled()

    def written(self, cmd):
        t = time.monotonic() - self.origin
        self.held.update(cmd)
        self.writes.append(
            dict(
                t=t,
                raw=dict(cmd),
                desired=self.reference(t),
                command=pose_raw_to_user(self.held, self.arm.calibration),
            )
        )

    def sample(self, raw, stamp, mono):
        elapsed = mono - self.origin
        desired = self.reference(elapsed)
        measured = pose_raw_to_user(raw, self.arm.calibration)
        self.reads.append(
            dict(t=elapsed, timestamp=stamp, raw=raw, actual=measured, desired=desired)
        )
        self.emit(
            dict(
                timestamp=stamp,
                elapsed=elapsed,
                desired=[desired[j] for j in self.names],
                actual=[measured[j] for j in self.names],
            )
        )

    def receipt(self):
        return dict(
            schema="sim2claw.timed_motion.v1",
            mode=self.state.mode,
            port=self.state.port,
            joints=self.names,
            start_raw=self.state.raw,
            start=self.state.positions,
            times=self.times,
            knots=self.knots,
            origin=self.origin,
            calibration={j: asdict(self.arm.calibration[j]) for j in JOINTS},
            start_temperature_c=self.state.temperature_c,
            start_voltage_v=self.state.voltage_v,
            torque=self.state.torque_enabled,
            precision_finish=self.trim,
            feedforward_sha256=self.model_sha,
            dispatch_s=self.dispatch,
            writes=self.writes,
            reads=self.reads,
        )


def follow(
    arm: SO101Arm,
    body: dict,
    emit: Callable[[dict], None],
    cancelled: Callable[[], bool],
) -> dict:
    """Run exactly one approved stream. Never wake, clear an E-stop or take over an idle bus."""
    with arm._action("follow_joint_trajectory"):
        if arm.is_estop_active() or not arm.bus.is_connected():
            raise Rejected("Arm disconnected or E-stop active")
        state = arm.read_state()
        if (
            body["mode"] != state.mode
            or body["port"] != state.port
            or not state.connected
        ):
            raise Rejected("Wrong controller mode or device")
        names, plan = validate(arm, body, state.positions)
        if any(state.torque_enabled[j] != 1 for j in names):
            raise Rejected("Requested joints must already be awake")
        tol = number(body["tolerance_deg"])
        grace = number(body["grace_s"])
        if not 0 < tol <= 5 or not 0 <= grace <= 5:
            raise Rejected("Invalid final tolerance")
        motion = TimedMotion(arm, state, names, plan, body, emit, cancelled)
        arm._clear_trim_carry(clear_gripper=False)
        target_raw = dict(state.raw)
        try:
            for t, targets in plan:
                duration = motion.origin + t - time.monotonic()
                if duration <= 0 or motion.interrupted():
                    raise Rejected("Interrupted or missed waypoint deadline", -4)
                _, stopped = arm._interpolate_segment(
                    targets,
                    duration,
                    50.0,
                    "follow_joint_trajectory",
                    target_raw,
                    timed=motion,
                    segment_end=t,
                    cancelled=cancelled,
                )
                if stopped or motion.interrupted():
                    raise Rejected("Trajectory interrupted", -4)
            if motion.trim and arm._settle_trim_arm(
                targets,
                max_passes=2,
                max_nudge_ticks=11,
                initial_cmd_raw=target_raw,
                timed=motion,
            ):
                raise Rejected("Finish interrupted", -4)
            while not motion.interrupted():
                raw = arm.read_encoders(timed=motion)
                measured = pose_raw_to_user(raw, arm.calibration)
                if all(abs(measured[j] - targets[j]) <= tol for j in names):
                    if not motion.interrupted() and time.monotonic() <= motion.deadline:
                        return motion.receipt()
                if time.monotonic() >= motion.deadline:
                    raise Rejected(
                        "Final measured position outside goal tolerance or late", -5
                    )
                arm._abort_event.wait(0.02)
            raise Rejected("Trajectory interrupted", -4)
        except Exception:
            # Cancel freezes only this trajectory's joints. Hardware E-stop always wins.
            if not arm.is_estop_active() and arm.bus.is_connected():
                measured = pose_raw_to_user(arm.read_encoders(), arm.calibration)
                if not arm.is_estop_active():
                    arm.bus.write_goal_raw(
                        {j: user_to_raw(j, measured[j], arm.calibration) for j in names}
                    )
            raise


def probe_encoder_clock(arm: SO101Arm, samples: int = 150) -> dict:
    """Exercise the owner's actual timer and serial reads without writes."""
    with arm._action("encoder_timing"):
        if arm.is_estop_active() or not arm.bus.is_connected():
            raise Rejected("Owner unavailable")
        state = arm.read_state()
        if any(state.torque_enabled.values()):
            raise Rejected("Encoder timing probe needs an idle sleeping arm")
        origin = time.monotonic()
        events = []
        for i in range(1, samples + 1):
            due = origin + 0.02 * i
            if arm._abort_event.wait(max(0.0, due - time.monotonic())):
                raise Rejected("Probe stopped")
            dispatch = time.monotonic()
            arm.read_encoders()
            end = time.monotonic()
            events.append(
                {
                    "due": due - origin,
                    "dispatch": dispatch - origin,
                    "read": end - origin,
                }
            )
        return {"mode": state.mode, "port": state.port, "samples": events}
