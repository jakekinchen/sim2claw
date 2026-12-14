"""Freeze independent wrist probes and score completed traces. Offline only."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from sim2claw.agent_control import verify_release

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.characterize_wrist_block import (
    COUNT,
    DEFAULT_SYSID_V2_MODEL,
    MODEL,
    RECALIBRATED_FOLLOWER_PROFILE,
    STS3215ActuatorPlant,
    SyncRoute,
    _calibration_paths,
    normalize_raw,
    score,
    sha,
    validate_program,
)

# Block 0 reproduces the interrupted probe. Slower pairs and order checks
# use a newly measured starting offset. Never pool ticks as trials.
BLOCKS = (
    (-12, 14, -16, 12),
    (10, -10),
    (12, -12),
    (9, -9),
    (11, -11),
    (12, -12),
    (10, -13, 12),
    (-12, 12, -13),
    (10, -14, 11),
    (-14, 11),
    (-15, 11),
)


def design(block):
    path = [0] * 9
    spans = []
    for amp in BLOCKS[block]:
        n = abs(amp)
        ramp = [
            int(np.sign(amp)) * i
            for i in range(1, n + 1)
            for _ in range(2 if block == 0 else 3)
        ]
        start = len(path) - 1
        path.extend(ramp + [amp] * 8)
        top = len(path) - 1
        path.extend([amp - x for x in ramp])
        returned = len(path) - 1
        path.extend([0] * 13)
        spans.append(
            {
                "counts": amp,
                "start": start,
                "top": top,
                "returned": returned,
                "end": len(path) - 1,
            }
        )
    return np.array(path), spans


def freeze(start, block):
    profile = _calibration_paths()["follower"]
    if not (
        start["proof_class"] == "physical_read_only"
        and start["all_six_torque_off"]
        and start["torque"] == [0] * 6
        and 0 <= block < len(BLOCKS)
        and sha(profile) == start["profile_sha256"] == RECALIBRATED_FOLLOWER_PROFILE
        and sha(DEFAULT_SYSID_V2_MODEL) == MODEL
        and max(abs(np.subtract(start["raw"], start["retained_goal_raw"]))) <= 6
    ):
        raise ValueError("Need a verified start and matching model")
    cal = json.loads(profile.read_text())
    q = normalize_raw(cal, start["raw"])
    u = normalize_raw(cal, start["retained_goal_raw"])
    path, spans = design(block)
    goals = np.tile(u, (len(path), 1))
    goals[:, 4] += path * COUNT
    # Avoid float-to-integer truncation off by one on calibrated roll.
    mid = (cal["wrist_roll"]["range_min"] + cal["wrist_roll"]["range_max"]) / 2
    goals[path != 0, 4] += 1e-9
    raw = (goals[:, 4] * 4095 / 360 + mid).astype(int)
    if not np.array_equal(raw, start["retained_goal_raw"][4] + path):
        raise ValueError("Encoded goals mismatch")
    route = SyncRoute(start["profile_sha256"], allow_folded_rest_departure=False)
    limits = np.rad2deg(route.limits)
    limits[5] = [0, 100]
    route.check(q, u, lambda: None)
    check = validate_program(goals, *limits.T, route)
    plant = STS3215ActuatorPlant(q)
    pred = [plant.step(u, 0.75)]
    for prev, cmd in itertools.pairwise(goals):
        plant.step(prev, 0.047)
        actual = plant.step(cmd, 0.003)
        route.check_observation(actual)
        route.check(actual, cmd, lambda: None)
        pred.append(actual)
    pred = np.asarray(pred)
    route.check(pred[-1], q, lambda: None)
    peak = float(max(abs(pred[:, 4] - goals[:, 4])))
    guard = [0.65] * 4 + [2.0, 0.6]
    if peak > 0.75 or np.any(np.abs(pred - q) > guard) or len(path) / 20 > 19:
        raise ValueError(f"Outside characterization bounds {peak}")
    files = [
        Path(__file__),
        ROOT / "tools/characterize_wrist_block.py",
        profile,
        DEFAULT_SYSID_V2_MODEL,
        *[
            ROOT / "src/sim2claw" / (n + ".py")
            for n in [
                "agent_control",
                "release_evidence",
                "physical_gateway",
                "torque_readback",
                "digital_follower",
                "pendant_motion",
                "sync_route",
                "current_workcell",
            ]
        ],
    ]
    return {
        "proof_class": "simulation",
        "motion_authority": False,
        "block": block,
        "start": start,
        "spans": spans,
        "targets": goals.tolist(),
        "predicted": pred.tolist(),
        "measured": q.tolist(),
        "peak_paired_error": peak,
        "limits": guard,
        "hz": 20,
        "route": check,
        "sha256": {str(p): sha(p) for p in files},
    }


def evaluate(plan_path, receipt, *, historical=False):
    plan = json.loads(plan_path.read_text())
    result = score(plan, receipt, sha(plan_path))
    release = receipt["trace"]["release"]
    verify_release(release, historical=historical and "schema" not in receipt)
    after = receipt["after"]
    if (max(abs(np.subtract(after["raw"], release["before"]["raw"]))) > 6
            or max(abs(np.subtract(after["raw"], after["retained_goal_raw"]))) > 6):
        raise ValueError("Post-release read outside the direct startup envelope")
    samples = receipt["trace"]["samples"]
    if (
        receipt["before"] != plan["start"]
        or receipt["after"]["torque"] != [0] * 6
        or receipt["after"]["retained_goal_raw"] != plan["start"]["retained_goal_raw"]
        or any(abs(s["t"] - i / 20) > 0.035 for i, s in enumerate(samples, 1))
    ):
        raise ValueError("Session timing or start/end state mismatch")
    for cycle in result["cycles"]:
        for kind in ("observed", "forecast"):
            event = cycle[kind]
            event["detectable"] = (
                event["out_counts"] >= 2 - 1e-6 and event["returned_two_counts"]
            )
    return result
