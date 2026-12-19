"""A single operator-requested opening and return at a previously verified rest.

No network admission, arbitrary targets, devices, or power management here.
The measured wake owns the bus and always performs shutdown in its finally.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import re
import secrets

import numpy as np

from .pendant_park import STEP_S, park_settling
from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS
from .release_evidence import INTERVAL_S, MAX_GAP_S, release_issue
from .robot_bench import raw_to_units, units_to_raw

JAW_STEP_COUNTS = 5
WAIT_FOR_STEP_S = 5.0


def _valid_provenance(executor, previous):
    from .digital_follower import make_digital_gateway

    return (executor.gateway_factory is make_digital_gateway
            and previous.get("proof_class") == "physical_operator_gated_bench")


@dataclass(frozen=True, kw_only=True)
class JawStep:
    """Pinned by the local host. No effort defaults or browser-supplied bounds."""

    receipt_name: str
    receipt_sha256: str
    max_abs_load: tuple[int, ...]
    max_abs_current: tuple[int, ...]

    def __post_init__(self):
        if (not re.fullmatch(r"[A-Za-z0-9_-]+\.json", self.receipt_name)
                or not re.fullmatch(r"[0-9a-f]{64}", self.receipt_sha256)):
            raise ValueError("Expected a pinned stationary receipt.")
        for bank, maximum in ((self.max_abs_load, 1023), (self.max_abs_current, 32767)):
            if (type(bank) is not tuple or len(bank) != 6
                    or any(type(v) is not int or not 0 <= v <= maximum for v in bank)):
                raise ValueError("Expected six host-reviewed effort limits per bank.")

    def to_dict(self):
        return dict(asdict(self), jaw_step_counts=JAW_STEP_COUNTS, step_s=STEP_S)

    def check_receipt(self, executor, trial, start):
        directory = (executor.repo_root / "runs" / "pendant-execute").resolve()
        path = directory / self.receipt_name
        if path.is_symlink() or path.resolve().parent != directory:
            raise PhysicalGatewayError("Invalid stationary receipt path.")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.receipt_sha256:
            raise PhysicalGatewayError("Stationary receipt changed.")
        previous = json.loads(data)
        observation = previous["observation"]
        trace = observation["release"]["trace"]
        after = observation["delayed_read"]
        raw = list(trial.limits.raw)
        if (not _valid_provenance(executor, previous) or previous.get("trial") != "measured_wake"
                or previous.get("error") or previous.get("jaw_step") is not None
                or previous.get("built_in_rest_raw") != raw or previous["start"]["raw"] != raw
                or any(previous["start"][k] != start[k] for k in ("caps", "port", "profile_sha256"))
                or observation.get("status") != "completed" or observation.get("errors") != []
                or observation.get("all_off_verified") is not True
                or trace["before"]["raw"] != raw or trace["retained_goal_raw"] != raw
                or after["raw"] != raw or after["retained_goal_raw"] != raw
                or after["goal_feedback_raw"] != raw or trace["after"][-1]["raw"] != raw
                or release_issue(trace, after) or park_settling(trace)["issue"]):
            raise PhysicalGatewayError("Need a successful stationary wake at this exact pose and profile.")


def checked_jaw_path(route, calibration, raw, guard):
    """Precheck both directions and every encoder target before power."""
    points = []
    for offset in range(JAW_STEP_COUNTS + 1):
        q = [*raw[:5], raw[5] + offset]
        position = raw_to_units(calibration, q)
        if units_to_raw(calibration, position) != q:
            raise PhysicalGatewayError("Jaw target cannot be represented exactly.")
        if points:
            route.check(points[-1], position, guard)
            route.check(position, points[-1], guard)
        points.append(position)
    return points


def run_jaw_step(trial, executor, gateway, route, calibration, guard, result):
    """Hold until a new intent arrives. Stop at the first fault, never force a return."""
    limits = trial.jaw_step
    raw = list(trial.limits.raw)
    points = trial.jaw_path
    start = executor.clock()
    rows = result["jaw_observations"] = []
    for position in points:
        if units_to_raw(calibration, gateway.encoded_goal(position)) != units_to_raw(calibration, position):
            raise PhysicalGatewayError("Physical jaw encoding disagrees with the reviewed path.")

    def phase(name):
        with executor.lock:
            executor.state.update(phase=name, jaw_step_token=None)

    def check_pose(actual, lo, hi):
        if np.shape(actual) != (6,) or not np.all(np.isfinite(actual)):
            raise PhysicalGatewayError("Missing jaw pose.")
        counts = units_to_raw(calibration, actual)
        if (counts[:5] != raw[:5] or not lo <= counts[5] - raw[5] <= hi
                or not np.allclose(raw_to_units(calibration, counts), actual, rtol=0, atol=1e-8)):
            raise PhysicalGatewayError("Jaw outside reviewed step or another joint moved.")
        return counts

    def read(goal, lo, hi, *, before_first=False):
        guard()
        now = executor.clock()
        if before_first:
            check_pose(gateway.observe_armed_follower(), 0, 0)
        actual = gateway.observe_position_hold(points[goal], now - start)
        route.check_observation(actual)
        counts = check_pose(actual, lo, hi)
        row = dict(start=now, goal=goal, raw=counts, motors=[])
        rows.append(row)
        for i, joint in enumerate(ROBOT_JOINTS):
            guard()
            motor = gateway.read_motor_diagnostic_block(joint)
            row["motors"].append(motor)
            if (motor["status"] or motor["async_write_flag"]
                    or abs(motor["current_raw"]) > limits.max_abs_current[i]
                    or abs(motor["load_raw"]) > limits.max_abs_load[i]
                    or (i < 5 and (motor["position_raw"] != raw[i] or motor["moving"] or motor["velocity_raw"]))
                    or (i == 5 and not lo <= motor["position_raw"] - raw[5] <= hi)):
                raise PhysicalGatewayError(f"Unexpected {joint} effort, motion or status.")
        end = row["end"] = executor.clock()
        if (not 0 <= end - now <= MAX_GAP_S
                or len(rows) > 1 and not 0 < end - rows[-2]["end"] <= MAX_GAP_S):
            raise PhysicalGatewayError("Jaw feedback expired.")
        with executor.lock:
            executor._last_feedback_s = now
            executor.state["measured_degrees"] = actual.tolist()
        guard()
        return actual

    read(0, 0, 0, before_first=True)
    with executor.lock:
        executor.state.update(state="holding", phase="awaiting_jaw_step", jaw_step_token=secrets.token_urlsafe(18))
    until = min(start + WAIT_FOR_STEP_S, executor._move_deadline - 3.)
    while True:
        executor.sleep(INTERVAL_S)
        measured = read(0, 0, 0, before_first=True)
        if executor.clock() >= until:
            raise PhysicalGatewayError("No fresh jaw request in the supervised window.")
        with executor.lock:
            if trial.jaw_requested_at is not None:
                if not 0 <= executor.clock() - trial.jaw_requested_at <= MAX_GAP_S:
                    raise PhysicalGatewayError("Jaw request expired.")
                break

    previous = 0
    for direction, phase_name in ((1, "opening_jaw"), (-1, "returning_jaw")):
        phase(phase_name)
        for _ in range(JAW_STEP_COUNTS):
            goal = previous + direction
            lo, hi = sorted((previous, goal))
            guard()
            now = executor.clock()
            if now - rows[-1]["start"] > MAX_GAP_S:
                raise PhysicalGatewayError("Stale jaw position before command.")
            actual = executor._sample(gateway, route, points[goal], measured, now - start, points[goal],
                                      points[0], decision=executor._trace_decision(now, goal=points[goal]))
            check_pose(actual, lo, hi)
            while True:
                executor.sleep(INTERVAL_S)
                measured = read(goal, lo, hi)
                motor = rows[-1]["motors"][5]
                reached = (rows[-1]["raw"][5] == motor["position_raw"] == raw[5] + goal
                           and not motor["moving"] and not motor["velocity_raw"])
                if executor.clock() - now > 2 * STEP_S:
                    raise PhysicalGatewayError("Jaw did not settle at its requested count.")
                if reached and executor.clock() - now >= STEP_S:
                    break
            previous = goal
    phase("confirming_rest")
    since = executor.clock()
    while executor.clock() - since < 1.0:
        executor.sleep(INTERVAL_S)
        read(0, 0, 0)
        jaw = rows[-1]["motors"][5]
        if jaw["moving"] or jaw["velocity_raw"]:
            raise PhysicalGatewayError("Jaw still moving at rest.")
    result["jaw_returned"] = True
