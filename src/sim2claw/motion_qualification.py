"""Offline comparison for the unloaded XY gesture. Never grants motion or promotion."""

import hashlib
import itertools
import json
import math
from pathlib import Path

from .motion_reliability import reliability_summary
from .release_evidence import release_issue

SPEC = Path("configs/evaluations/pendant_unloaded_xy_v1.json")


def profile(speed):
    """Keep the exploratory speed comparison separate from a fixed 50% candidate."""
    spec = json.loads(SPEC.read_text())
    if speed == 50:
        spec.update(
            speed_percent=50,
            seed=2026121202,
            **{"class": "so101_unloaded_xy_hold_50_v1"},
        )
    elif speed != 75 or spec["speed_percent"] != 75:
        raise ValueError("Unsupported motion profile")
    return spec


def matrix(spec):
    angles = spec["directions_deg"]
    cases = [
        ("renew", True, angles),
        ("renew", False, angles),
        ("stress", True, angles),
        ("hold", True, [0]),
        ("single", True, angles[::6]),
        ("disconnect", True, angles[::6]),
        ("reverse", True, angles[::3]),
    ]
    if spec["speed_percent"] == 75:
        cases.extend(
            [
                ("speed25", True, angles),
                ("speed50", True, angles),
                ("speed100", True, angles),
            ]
        )
    return [list(case) for case in cases]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def vector(v, n=3):
    return isinstance(v, list) and len(v) == n and all(finite(x) for x in v)


def within(a, b, tolerance_mm):
    return vector(a) and vector(b) and math.dist(a, b) * 1000 <= tolerance_mm


def simulated(row, spec):
    """Evaluate the original request. A final hit alone cannot satisfy a dwell."""
    if (
        row["reason"] != "deadman_released"
        or row["error"] is not None
        or row["status"] != "stopped"
        or row["release_verified"] is not True
        or row["active"] is not row["feedforward"]
        or row["samples"] != 41
        or len(row["trace"]) != 41
        or len(row.get("predicted_m", [])) != 41
    ):
        return "execution"
    intents = row["intents"]
    if (
        len(intents) != 20
        or row["accepted"] != 20
        or any(i["blocked"] for i in intents)
    ):
        return "admission"
    if any(t["intent_stale"] is not False for t in row["trace"][1:]):
        return "stale"
    target = row["original_m"]
    if not within(intents[0]["request_m"], target, 1e-6):
        return "wrong_request"
    if (
        math.dist([x * 1000 for x in target], intents[0]["admitted_mm"])
        > spec["max_initial_projection_mm"]
    ):
        return "projection"
    if row["mode"] == "reverse":
        target = row["start_m"]
    count = 1 + spec["settled_ms"] * spec["control_hz"] // 1000
    if not all(
        within(p, target, spec["max_error_mm"]) for p in row["predicted_m"][-count:]
    ):
        return "settling"
    return "pass"


def physical_outcome(receipt, external, prediction, start, spec):
    """Score one independently reviewed episode. Malformed/missing observations never pass."""
    if receipt.get("proof_class") != "physical_operator_gated_pendant_live_drag":
        raise ValueError("Expected physical pendant drag evidence")
    if (
        receipt.get("stop_reason") != "deadman_released"
        or receipt.get("final_state") != "stopped"
        or receipt.get("release_verified") is not True
        or receipt.get("error") is not None
    ):
        return "execution"
    if release_issue(receipt.get("release_report")):
        return "release"
    if (
        receipt.get("feedforward_active") is not True
        or receipt.get("speed_percent") != spec["speed_percent"]
    ):
        return "configuration"
    q = receipt.get("measured_start_degrees")
    if (
        not vector(q, 6)
        or max(abs(a - b) for a, b in zip(q[:5], start[:5]))
        > spec["max_start_joint_error_deg"]
        or abs(q[5] - start[5]) > spec["max_start_jaw_error_pct"]
    ):
        return "start"
    trace = receipt.get("trace")
    if not trace or len(trace) != receipt.get("samples_completed"):
        return "missing_trace"
    target = prediction["original_m"]
    first = None
    previous = None
    generations = {}
    for sample in trace:
        stamps = sample.get("observability_timestamps") or {}
        tx = stamps.get("follower_command_call_completed_monotonic_seconds")
        rx = stamps.get("follower_position_read_completed_monotonic_seconds")
        if (
            not finite(tx)
            or not finite(rx)
            or rx < tx
            or (previous is not None and (tx <= previous or rx - previous > 0.100001))
            or not vector(sample.get("actual"), 6)
            or not vector(sample.get("command"), 6)
        ):
            return "trace_timing"
        previous = rx
        t = sample.get("intent_received_monotonic_s")
        if first is None and t is None:
            continue
        if (
            not finite(t)
            or not 0 <= tx - t <= 0.15
            or sample.get("intent_stale") is not False
            or sample.get("intent_blocked") is not False
        ):
            return "lost_intent"
        if first is None:
            first = t
        if not within(sample.get("original_requested_tcp_xyz_m"), target, 0.01):
            return "wrong_request"
        gen = sample.get("intent_generation")
        if type(gen) is not int or gen < 1:
            return "lost_intent"
        if gen not in generations:
            if generations and gen <= max(generations):
                return "lost_intent"
            if abs((t - first) - len(generations) / spec["intent_hz"]) > 0.025:
                return "intent_timing"
            generations[gen] = t
        # The browser renews the latest admitted target. Check every command,
        # including those issued between two consecutive pointer updates.
        ordinal = len(generations) - 1
        if gen != max(generations) or ordinal >= len(prediction["intents"]):
            return "lost_intent"
        expected = prediction["intents"][ordinal]["request_m"]
        if not within(
            sample.get("requested"), expected, spec["max_initial_projection_mm"]
        ):
            return "wrong_request"
        if generations[gen] != t:
            return "intent_timing"
    if (
        first is None
        or len(generations) != 20
        or (previous - first) * 1000 < spec["end_ms"] - spec["max_external_gap_ms"]
    ):
        return "short_gesture"
    if not 0 <= receipt["release_report"]["before"]["read_completed"] - previous <= 0.1:
        return "release"
    # Observation timestamps must already be registered to the host monotonic clock.
    # The uncertainty budget includes registration, synchronization and tracking error.
    if (
        not external
        or external.get("source") != "independent_3d_tool_tracker"
        or external.get("frame") != "workcell_m"
    ):
        return "missing_external"
    bound = external.get("total_bound_mm")
    if not finite(bound) or bound <= 0:
        return "unknown_uncertainty"
    end = first + spec["end_ms"] / 1000
    begin = end - spec["settled_ms"] / 1000
    samples = external.get("samples", [])
    if not samples or not all(vector(s, 4) for s in samples):
        return "missing_external"
    if any(a[0] >= b[0] for a, b in itertools.pairwise(samples)):
        return "external_clock"
    before = [i for i, s in enumerate(samples) if s[0] <= begin]
    after = [i for i, s in enumerate(samples) if s[0] >= end]
    if not before or not after:
        return "unobserved_window"
    segment = samples[before[-1] : after[0] + 1]
    if any(
        (b[0] - a[0]) * 1000 > spec["max_external_gap_ms"]
        for a, b in itertools.pairwise(segment)
    ):
        return "external_gap"
    if any(not within(p[1:], target, spec["max_error_mm"] - bound) for p in segment):
        return "physical_miss_or_uncertain"
    return "pass"


def evaluate_pairs(manifest, predictions, binding, pairs):
    """Ordered ledger of externally reviewed trials. No substitutions or early pass."""
    spec = manifest["spec"]
    n = spec["session_count"]
    if len(pairs) > n or len(manifest["order"]) != n:
        raise ValueError("Wrong sample size")
    seen = set()
    results = []
    for i, p in enumerate(pairs):
        angle = manifest["order"][i]
        if (
            p["index"] != i + 1
            or p["binding_sha256"] != binding
            or p["direction_deg"] != angle
        ):
            raise ValueError("Wrong prediction binding, order or direction")
        receipt = p["receipt"]
        sid = receipt["session_id"]
        block = p["independent_session"]
        if not all(isinstance(k, str) and k.strip() for k in [sid, block]):
            raise ValueError("Missing session identity")
        if sid in seen or block in seen:
            raise ValueError("Repeated session")
        seen.update([sid, block])
        ext = p.get("external")
        if ext and ext.get("session_id") != sid:
            raise ValueError("Mismatched observation")
        label = physical_outcome(
            receipt,
            ext,
            predictions[angle],
            manifest["coverage"]["start_degrees"][spec["start"]],
            spec,
        )
        results.append(label)
    return {
        "outcomes": results,
        **reliability_summary(
            successes=results.count("pass"),
            trials=len(results),
            planned_trials=n,
            target=spec["target"],
            confidence=spec["confidence"],
        ),
    }
