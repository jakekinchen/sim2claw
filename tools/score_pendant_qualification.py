"""Verify frozen simulation, review independent pairs, and report evidence separately."""

import argparse
import json
import math
import random
from pathlib import Path

from sim2claw.motion_qualification import (
    digest,
    evaluate_pairs,
    matrix,
    profile,
    simulated,
)


def stop_test(row):
    trace = row["trace"]
    if not row["release_verified"] or not trace or row["accepted"] != 1:
        return {"passed": False}
    sent = row["intents"][0]["t"]
    stale = [i for i, t in enumerate(trace) if t["t"] > sent + 0.15]
    if not stale or not all(
        trace[i]["intent_stale"] is True
        and trace[i]["decision_goal_degrees"] == trace[i - 1]["command"]
        for i in stale
    ):
        return {"passed": False}
    pos = row["predicted_m"]
    passed = (
        row["reason"] == "deadman_heartbeat_timeout"
        and 0.4 <= row["terminal_s"] - sent <= 0.42
        if row["mode"] == "disconnect"
        else row["reason"] == "deadman_released" and len(trace) == 41
    )
    return {
        "passed": passed,
        "terminal_after_intent_ms": round(1000 * (row["terminal_s"] - sent), 2),
        "sampled_braking_displacement_mm": max(
            math.dist(pos[stale[0] - 1], pos[i]) * 1000 for i in stale
        ),
    }


def check_inputs(folder, replay):
    binding = json.loads((folder / "binding.json").read_text())
    if binding != {p: digest(folder / p) for p in ("design.json", "traces.jsonl")}:
        raise ValueError("Changed predictions or design")
    d = json.loads((folder / "design.json").read_text())
    spec = profile(d["spec"]["speed_percent"])
    rng = random.Random(spec["seed"])
    if (
        d["spec"] != spec
        or d["matrix"] != matrix(spec)
        or d["proof_class"] != "simulation"
        or d["hardware_authority"] is not False
        or d["order"]
        != [rng.choice(spec["directions_deg"]) for _ in range(spec["session_count"])]
    ):
        raise ValueError("Simulation design drift")
    for identities in [d["inputs"], replay["sha256"]]:
        for file, expected in identities.items():
            if digest(file) != expected:
                raise ValueError(f"Changed input {file}")
    rows = [json.loads(s) for s in (folder / "traces.jsonl").read_text().splitlines()]
    expected = [(mode, ff, a) for mode, ff, angles in d["matrix"] for a in angles]
    if [(x["mode"], x["feedforward"], x["direction_deg"]) for x in rows] != expected:
        raise ValueError("Missing or replaced cases")
    for row in rows:
        mode = row["mode"]
        speed = int(mode[5:]) if mode.startswith("speed") else spec["speed_percent"]
        if row["speed_percent"] != speed:
            raise ValueError("Unexpected speed")
    return d, rows


def score(folder, replay_path, pairs):
    replay = json.loads(replay_path.read_text())
    d, rows = check_inputs(folder, replay)
    spec = d["spec"]
    binding = digest(folder / "binding.json")
    frozen = {
        r["motion"]: r["pendant_plant"]["prediction_mm"]
        for r in replay["results"]
        if r["kind"] == "frozen replay"
    }
    if set(frozen) != {"sysid_05_board_inspect_test", "sysid_06_coupled_chirp_test"}:
        raise ValueError("Missing baseline")
    regressions = [
        k
        for k, v in frozen.items()
        if not (
            v["p95"] <= spec["replay_p95_mm"] and v["max"] <= spec["replay_peak_mm"]
        )
    ]
    cases = {}
    nominal = {}
    for row in rows:
        mode = row["mode"]
        key = mode + ("_ff" if row["feedforward"] else "_default")
        angle = row["direction_deg"]
        if mode in ("single", "disconnect"):
            verdict = stop_test(row)
        else:
            result = simulated(row, spec)
            verdict = {
                "passed": result == "pass",
                "result": result,
                "max_dwell_mm": row.get("last_250ms_max_mm"),
                "endpoint_mm": row.get("error_2s_mm"),
            }
        cases.setdefault(key, {})[angle] = verdict
        if key == "renew_ff":
            nominal[angle] = row
    if sorted(nominal) != spec["directions_deg"]:
        raise ValueError("Incomplete qualification set")
    summary = {
        k: {
            "passed": sum(1 for v in group.values() if v["passed"]),
            "n": len(group),
            "failed_directions": [i for i, v in group.items() if not v["passed"]],
        }
        for k, group in cases.items()
    }
    blockers = [
        k
        for k, v in summary.items()
        if k != "renew_default" and not k.startswith("speed") and v["failed_directions"]
    ]
    if regressions:
        blockers.append("replay_regression")
    if pairs and blockers:
        raise ValueError(
            "Frozen suite failed. Do not enroll physical qualification trials."
        )
    stats = evaluate_pairs(d, nominal, binding, pairs)
    return {
        "class": spec["class"],
        "binding_sha256": binding,
        "replay_sha256": digest(replay_path),
        "replay_mm": frozen,
        "simulation": summary,
        "simulation_blockers": blockers,
        "physical": stats,
        "hardware_authority": False,
        "promotion": False,
        "decision": "simulation_blocked"
        if blockers
        else "independent_review_required"
        if stats["status"] == "pass"
        else "physical_" + stats["status"],
        "details": cases,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("replay", type=Path)
    ap.add_argument(
        "--reviewed-pairs",
        type=Path,
        help="Externally reviewed JSON array in fixed order",
    )
    args = ap.parse_args()
    pairs = json.loads(args.reviewed_pairs.read_text()) if args.reviewed_pairs else []
    report = score(args.folder, args.replay, pairs)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["decision"] != "independent_review_required":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
