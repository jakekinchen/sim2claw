"""Shared nominal motion contract in calibrated degrees and jaw percent."""
import hashlib
import json
import math

import numpy as np

from .digital_follower import CONTROL_HZ
from .physical_gateway import (
    BODY_EXCURSION_LIMIT_DEG, WRIST_ROLL_EXCURSION_LIMIT_DEG, GRIPPER_EXCURSION_LIMIT,
)
from .robot_bench import Waypoint, compile_trajectory

MAX_SESSION_DURATION_S = 20.0
MAX_HELD_JOG_STEPS = 10
JOG_DEGREES = MAX_HELD_JOG_STEPS * .5
JOG_SPEED_PERCENT = 25
MAX_BODY_SPEED_DEG_S = 14.0
MAX_WRIST_ROLL_SPEED_DEG_S = 24.0
MAX_GRIPPER_SPEED_PCT_S = 25.0
SETTLE_HOLD_S = 0.35
EXCURSION = np.array([BODY_EXCURSION_LIMIT_DEG]*4 +
                     [WRIST_ROLL_EXCURSION_LIMIT_DEG, GRIPPER_EXCURSION_LIMIT])


def compute_plan_sha256(profile_sha256, start_phys, target_phys):
    """Legacy endpoint identity. Never sufficient for HTTP admission."""
    return hashlib.sha256(json.dumps({
        "profile": str(profile_sha256),
        "start": [round(float(x), 3) for x in start_phys],
        "target": [round(float(x), 3) for x in target_phys],
    }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compile_move(start, target, speed_percent):
    scale = float(speed_percent) / 100
    if not .25 <= scale <= 1:
        raise ValueError("Speed must be 25–100 percent.")
    return compile_trajectory(start, [Waypoint(
        "pendant_move", target, hold_s=SETTLE_HOLD_S,
        max_speed_deg_s=MAX_BODY_SPEED_DEG_S * scale,
        max_gripper_speed_pct_s=MAX_GRIPPER_SPEED_PCT_S * scale,
    )], control_hz=CONTROL_HZ)


def within_jog_limit(start_rad, target_rad):
    delta = np.abs(np.subtract(target_rad, start_rad))
    return bool(np.count_nonzero(delta) == 1 and 0 < delta.max() <= math.radians(JOG_DEGREES) + 1e-9)


def session_remaining(elapsed_s, limit_s=MAX_SESSION_DURATION_S):
    if type(elapsed_s) not in (float, int) or not 0 <= elapsed_s < math.inf:
        raise ValueError("Invalid elapsed session time.")
    return max(0., limit_s - elapsed_s)


def fits_session(duration_s, elapsed_s, limit_s=MAX_SESSION_DURATION_S):
    # The last observation must precede expiry. Never schedule a write at expiry.
    # Compare on the same clock. 20 - 17.9 is slightly larger than 2.1.
    return elapsed_s + duration_s < limit_s


def compile_sweep(start, target):
    """A straight stroke with a steady middle and smooth starts and stops."""
    delta = np.asarray(target) - np.asarray(start)
    speed = np.array([MAX_BODY_SPEED_DEG_S]*5 + [MAX_GRIPPER_SPEED_PCT_S]) * (JOG_SPEED_PERCENT / 100)
    ticks = max(1, int(np.ceil(max(abs(delta) / speed) * CONTROL_HZ)))
    # Two moving averages give a triangular acceleration ramp over 0.4 s.
    ramp = np.ones(round(.2 * CONTROL_HZ))
    increments = np.convolve(np.ones(ticks), np.convolve(ramp, ramp))
    fraction = np.r_[0., np.cumsum(increments) / increments.sum()]
    rows = start + fraction[:, None] * delta
    rows[-1] = target
    settle = round(SETTLE_HOLD_S * CONTROL_HZ)
    labels = ["start"] + ["pendant_move"] * (len(rows) - 1) + ["pendant_move_hold"] * settle
    rows = np.vstack((rows, np.tile(target, (settle, 1))))
    return {"q_des": rows, "labels": labels, "control_hz": CONTROL_HZ,
            "duration_s": (len(rows) - 1) / CONTROL_HZ}


def motion_sha256(profile, compiled, requested, speed, feedforward):
    spec = [profile, compiled["control_hz"], requested, float(speed), bool(feedforward)]
    h = hashlib.sha256(json.dumps(spec, allow_nan=False).encode())
    h.update(np.asarray(compiled["q_des"], dtype="<f8").tobytes())
    return h.hexdigest()


def validate_move(compiled, route, lower, upper, check_alive=lambda: None,
                  max_duration=MAX_SESSION_DURATION_S):
    rows = compiled["q_des"]
    if not np.isfinite(rows).all() or not np.all((lower <= rows) & (rows <= upper)):
        raise ValueError("Compiled physical trajectory leaves calibrated joint limits.")
    if np.any(np.abs(rows - rows[0]) >= EXCURSION):
        raise ValueError("Reposition arm for more movement. Session travel limit.")
    if max_duration is not None and not fits_session(compiled["duration_s"], 0, max_duration):
        raise ValueError("Move exceeds the session duration. Choose a closer pose.")
    route.check_observation(rows[0])
    # Check each straight leg as well as the actual command samples.
    samples = 0
    origin = rows[0]
    ends = [span["end_idx"] for span in compiled.get("phase_spans", ())] or [len(rows)-1]
    for index in ends:
        goal = rows[min(index, len(rows)-1)]
        if not np.array_equal(origin, goal):
            samples += route.check(origin, goal, check_alive)["samples"]
        origin = goal
    for a, b in zip(rows[:-1], rows[1:], strict=True):
        check_alive()
        samples += route.check(a, b, check_alive)["samples"]
    return {"samples": samples, "commands": len(rows)-1, "path": "compiled_quintic"}


class CommandDynamics:
    """Discrete command governor. Reserve enough headroom to brake acceleration."""

    def __init__(self, start, speeds):
        self.position = start.copy()
        self.speed = speeds
        self.velocity = np.zeros(6)
        self.acceleration = np.zeros(6)

    def advance(self, goal):
        dt = 1 / CONTROL_HZ
        # At 20 Hz an acceleration of 80 can be reduced to 40, then 0.
        # Reserve that second frame before hitting the speed ceiling.
        want = np.clip((goal-self.position)*6, -self.speed, self.speed)
        dv = want - self.velocity
        acc = np.sign(dv) * np.minimum(abs(dv)/dt, .5*(abs(dv)/dt + 40))
        acc = np.clip(acc, -80, 80)
        self.acceleration += np.clip(acc-self.acceleration, -40, 40)
        self.velocity += self.acceleration * dt
        if np.any(abs(self.velocity) > self.speed + 1e-7):
            raise ValueError("Command velocity envelope exceeded.")
        self.position = self.position + dt*self.velocity
        return self.position.copy()
