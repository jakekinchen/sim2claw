"""Read-only historical receipt comparison and stick-slip reproduction (serial-blocked).

Proof class: offline_replay / synthetic_model_fit on saved historical physical receipts.
Zero hardware access; serial.Serial.open is blocked before sim2claw imports.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import serial

def _forbid_serial(*_args, **_kwargs):
    raise AssertionError("Physical serial.Serial.open is forbidden in offline analysis.")

serial.Serial.open = _forbid_serial

ROOT = Path("/Users/kelly/Developer/sim2claw")
WF_BENCH = Path("/Users/kelly/Developer/world-forge/outputs/raw_intake/physical_so101_bench")
OUT_DIR = Path(__file__).resolve().parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

GRIP_MIN = 2023
GRIP_MAX = 3497


def grip_pct_to_raw(pct: float) -> int:
    return int(round(GRIP_MIN + (pct / 100.0) * (GRIP_MAX - GRIP_MIN)))


def simulate_stick_slip(cmd_raw_seq: list[int], start_raw: int, *, breakaway: int = 8, arrest: int = 5) -> list[int]:
    """Two-parameter physical PD Coulomb stick-slip model (breakaway vs dynamic arrest).

    Models pure-PD servo behavior (P=16, I=0, Trq_Lim=500):
    - When stationary (stuck), the joint does not move until |cmd - pos| >= breakaway.
    - Once broken free (moving), kinetic motion tracks until |cmd - pos| <= arrest, then re-sticks.
    """
    pos = int(start_raw)
    moving = 0  # -1 closing, +1 opening, 0 stuck
    out: list[int] = []
    for cmd in cmd_raw_seq:
        err = cmd - pos
        if moving == 0:
            if err >= breakaway:
                moving = 1
            elif err <= -breakaway:
                moving = -1
        else:
            if moving == 1 and err <= arrest:
                moving = 0
            elif moving == -1 and err >= -arrest:
                moving = 0
            elif moving == 1 and err <= -breakaway:
                moving = -1
            elif moving == -1 and err >= breakaway:
                moving = 1
        if moving == 1:
            pos = max(pos, cmd - arrest)
        elif moving == -1:
            pos = min(pos, cmd + arrest)
        out.append(pos)
    return out


def decode_eeprom_registers(inspect_path: Path) -> list[dict]:
    data = json.loads(inspect_path.read_text(encoding="utf-8"))
    sts_fields = [
        (9, 2, "Min_Angle"), (11, 2, "Max_Angle"), (16, 2, "Max_Torque"),
        (21, 1, "P_Coeff"), (22, 1, "D_Coeff"), (23, 1, "I_Coeff"),
        (24, 2, "Punch"), (26, 1, "CW_Dead_Zone"), (27, 1, "CCW_Dead_Zone"),
        (28, 2, "Protection_Current"), (31, 2, "Homing_Offset"), (33, 1, "Operating_Mode"),
        (34, 1, "Protective_Torque"), (35, 1, "Protection_Time"), (36, 1, "Overload_Torque"),
    ]
    sram_fields = [
        (40, 1, "Torque_Enable"), (41, 1, "Acceleration"), (42, 2, "Goal_Position"),
        (48, 2, "Torque_Limit"),
    ]
    rows = []
    for probe in data["probes"]:
        regs = probe["registers"]
        eep = regs["persistent_configuration"]["data"]
        sram = regs["runtime_configuration"]["data"]
        row = {"id": probe["id"], "joint": JOINTS[probe["id"] - 1], "model_number": probe["model_number"]}
        for addr, sz, nm in sts_fields:
            row[nm] = eep[addr] if sz == 1 else (eep[addr] | (eep[addr + 1] << 8))
        for addr, sz, nm in sram_fields:
            o = addr - 40
            row[nm] = sram[o] if sz == 1 else (sram[o] | (sram[o + 1] << 8))
        rows.append(row)
    return rows


def summarize_dec10_runs() -> list[dict]:
    results = []
    if not WF_BENCH.exists():
        return results
    for run_dir in sorted(WF_BENCH.iterdir()):
        meta_path = run_dir / "metadata.json"
        if not meta_path.exists():
            continue
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        bp = m.get("before_passive") or {}
        ap = m.get("after_passive") or {}
        st = m.get("startup") or {}
        rel = m.get("release") or {}
        if not bp or not ap:
            continue
        bp_raw, bp_goal = bp.get("raw"), bp.get("retained_goal_raw")
        ap_raw, ap_goal = ap.get("raw"), ap.get("retained_goal_raw")
        if not (bp_raw and bp_goal and ap_raw and ap_goal):
            continue
        t_path = run_dir / "telemetry.jsonl"
        end_grip_cur = None
        if t_path.exists():
            lines = t_path.read_text(encoding="utf-8").splitlines()
            if lines:
                last_t = json.loads(lines[-1])
                end_grip_cur = (last_t.get("current_raw") or {}).get("gripper")
        results.append({
            "run": run_dir.name,
            "status": m.get("status"),
            "mode": m.get("mode") or m.get("kind") or m.get("motion_id"),
            "retained_goal_reused": st.get("retained_goal_reused"),
            "before_raw_minus_goal": [r - g for r, g in zip(bp_raw, bp_goal)],
            "after_raw": ap_raw,
            "after_goal": ap_goal,
            "after_raw_minus_goal": [r - g for r, g in zip(ap_raw, ap_goal)],
            "peak_release_travel_counts": rel.get("peak_release_travel_counts"),
            "end_gripper_current_raw": end_grip_cur,
        })
    return results


def summarize_dec13_run(name: str) -> dict:
    base = ROOT / "runs/qualification/folded-start-fix-dec13" / name
    rec = json.loads((base / "receipt.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (base / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    bp = rec["before_passive"]
    ap = rec["after_passive"]
    reg = rec["registration"]
    rel = rec["release"]
    settle = reg["loaded_settle"]

    # Summarize every hold phase
    holds = []
    spans = []
    for i, row in enumerate(rows):
        ph = row["phase"]
        if not spans or spans[-1][0] != ph:
            spans.append([ph, i, i])
        else:
            spans[-1][2] = i
    for ph, i0, i1 in spans:
        if ph.endswith("_hold"):
            r_end = rows[i1]
            g_cmd = grip_pct_to_raw(r_end["command_deg"][5])
            g_meas = grip_pct_to_raw(r_end["measured_deg"][5])
            g_curs = [float((rows[k].get("current_raw") or {}).get("gripper", 0.0)) for k in range(i0, i1 + 1)]
            holds.append({
                "phase": ph,
                "steps": [i0 + 1, i1 + 1],
                "gripper_cmd_pct": round(float(r_end["command_deg"][5]), 3),
                "gripper_meas_pct": round(float(r_end["measured_deg"][5]), 3),
                "gripper_cmd_raw": g_cmd,
                "gripper_meas_raw": g_meas,
                "gripper_err_counts": g_meas - g_cmd,
                "gripper_current_range": [min(g_curs), max(g_curs)],
            })

    # Reconstruct stick-slip model prediction on the ACTUAL gripper command sequence!
    cmd_seq = [grip_pct_to_raw(r["command_deg"][5]) for r in rows]
    meas_seq = [grip_pct_to_raw(r["measured_deg"][5]) for r in rows]
    pred_seq = simulate_stick_slip(cmd_seq, start_raw=int(bp["raw"][5]), breakaway=8, arrest=5)
    abs_errs = [abs(p - m) for p, m in zip(pred_seq, meas_seq)]
    end_pred_residual = pred_seq[-1] - cmd_seq[-1]
    end_actual_residual = meas_seq[-1] - cmd_seq[-1]

    # Identify stick-slip plateaus during final closing phase (last 90 ticks)
    tail_plateaus = []
    for k in range(max(0, len(rows) - 90), len(rows)):
        gm = meas_seq[k]
        gc = cmd_seq[k]
        if not tail_plateaus or tail_plateaus[-1]["meas_raw"] != gm:
            tail_plateaus.append({
                "step_start": rows[k]["step"],
                "step_end": rows[k]["step"],
                "phase": rows[k]["phase"],
                "meas_raw": gm,
                "cmd_raw_start": gc,
                "cmd_raw_end": gc,
                "err_end": gm - gc,
            })
        else:
            tail_plateaus[-1]["step_end"] = rows[k]["step"]
            tail_plateaus[-1]["cmd_raw_end"] = gc
            tail_plateaus[-1]["err_end"] = gm - gc

    return {
        "name": name,
        "completed_utc": rec["completed_utc"],
        "passed": rec["passed"],
        "use_sysid_v2": rec["use_sysid_v2"],
        "release_issue": rec.get("release_issue"),
        "before_raw": bp["raw"],
        "before_retained_goal_raw": bp["retained_goal_raw"],
        "before_raw_minus_goal": [r - g for r, g in zip(bp["raw"], bp["retained_goal_raw"])],
        "startup_retained_goal_reused": reg["retained_goal_reused"],
        "startup_goal_synchronized": reg.get("goal_synchronized_to_measured", False),
        "loaded_settle_samples": len(settle),
        "loaded_settle_delta_counts": [b - a for a, b in zip(settle[0]["raw"], settle[-1]["raw"])],
        "after_raw": ap["raw"],
        "after_retained_goal_raw": ap["retained_goal_raw"],
        "after_raw_minus_goal": [r - g for r, g in zip(ap["raw"], ap["retained_goal_raw"])],
        "peak_release_travel_counts": rel["peak_release_travel_counts"],
        "release_samples": len(rel["after"]),
        "hold_phases": holds,
        "stick_slip_reproduction": {
            "model": "pure_PD_coulomb_stick_slip(breakaway=8ct, arrest=5ct)",
            "actual_final_raw": meas_seq[-1],
            "actual_final_cmd_raw": cmd_seq[-1],
            "actual_final_residual_counts": end_actual_residual,
            "predicted_final_raw": pred_seq[-1],
            "predicted_final_residual_counts": end_pred_residual,
            "final_error_counts": pred_seq[-1] - meas_seq[-1],
            "hold_end_mae_counts": round(sum(abs_errs[-20:]) / len(abs_errs[-20:]), 2),
            "passes_6_count_rule_actual": abs(end_actual_residual) <= 6,
            "passes_6_count_rule_predicted": abs(end_pred_residual) <= 6,
        },
        "final_90_step_gripper_plateaus": [p for p in tail_plateaus if p["step_end"] - p["step_start"] >= 1],
        "receipt_sha256": hashlib.sha256((base / "receipt.json").read_bytes()).hexdigest(),
        "telemetry_sha256": hashlib.sha256((base / "telemetry.jsonl").read_bytes()).hexdigest(),
    }


def main() -> None:
    inspect_path = ROOT / "runs/qualification/transition-dec13/1797182653689850000/inspect-0.json"
    astra_preflight = json.loads((OUT_DIR.parent / "preflight.json").read_text(encoding="utf-8"))
    dec10 = summarize_dec10_runs()
    stage1 = summarize_dec13_run("stage1_live")
    stage2 = summarize_dec13_run("stage2_live")
    eeprom = decode_eeprom_registers(inspect_path)

    # Count Dec 10 parked runs at 3028..3031 elbow with zero release travel
    dec10_parked = [r for r in dec10 if r["after_raw"][2] in range(3025, 3035)]
    dec10_zero_release = sum(1 for r in dec10_parked if r["peak_release_travel_counts"] == [0] * 6)
    dec10_exceeding_6 = sum(1 for r in dec10_parked if max(abs(x) for x in r["after_raw_minus_goal"]) > 6)

    report = {
        "proof_class": "offline_replay_of_historical_physical_receipts",
        "hardware_authority": False,
        "servo_eeprom_evidence": {
            "source": str(inspect_path.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(inspect_path.read_bytes()).hexdigest(),
            "servos": eeprom,
            "key_finding": (
                "All 6 STS3215 servos run P_Coeff=16 (half factory default 32), I_Coeff=0 (pure PD), "
                "D_Coeff=32, Punch=16, CW/CCW_Dead_Zone=1. ID 6 (gripper) additionally runs "
                "Max_Torque=500, Torque_Limit=500, Overload_Torque=25 (half of arm joints)."
            ),
        },
        "dec10_summary": {
            "total_completed_runs_with_passive_banks": len(dec10),
            "parked_3030_runs": len(dec10_parked),
            "parked_3030_zero_release_travel_count": dec10_zero_release,
            "parked_3030_exceeding_6_count_end_residual": dec10_exceeding_6,
            "why_dec10_worked_physically": (
                "All 12 chained parked runs started with retained_goal_reused=False (wrote measured Goal_Position "
                "before Torque_Enable=1) and had no 6-count release gate, despite ending every run with "
                "wrist_roll +5..+9 counts and gripper +6..+8 counts."
            ),
            "runs": dec10,
        },
        "dec13_last_success_vs_first_failure": {
            "last_success": stage1,
            "first_failure": stage2,
            "isolated_cause": (
                "Measured PD stick-slip band on ID 6 (8-9 count static breakaway vs 4-5 count dynamic arrest, "
                "observed across open-air holds at 30% [-9.2ct], 20% [-6.8ct], 15% [+6.9ct], 3% [+5.8ct], and "
                "1.36% [+8.0ct] with 0-2 raw current) straddles the 6-count software limit. stage1_live closed fast "
                "(-12..-2 ct/tick) and arrested at +5 ct (passing by 1 count); stage2_live crept at -0.4 ct/tick "
                "through 4 stick-slip steps (2073->2067->2062->2056->2051) and stopped at pre-breakaway +8 ct "
                "(failing by 2 counts), without powered terminal Goal_Position reconciliation."
            ),
        },
        "current_resting_snapshot_2245": {
            "source": "neon-astra-buWJQcu3/preflight.json",
            "raw": astra_preflight["passive_1"]["raw"],
            "retained_goal_raw": astra_preflight["passive_1"]["retained_goal_raw"],
            "raw_minus_retained": astra_preflight["raw_minus_retained_goal_raw"]["passive_1"],
            "modeled_guard_margin_mm": astra_preflight["preview_power_transition"]["housing"]["guard_margin_mm"],
            "arm_axes_within_6_counts": all(abs(x) <= 6 for x in astra_preflight["raw_minus_retained_goal_raw"]["passive_1"][:5]),
            "only_exceeding_axis": "gripper (+8 counts; 2051 vs 2043)",
            "razor_edge_axis": "wrist_roll (+6 counts; 1220 vs 1214 — 0 counts spare margin)",
        },
    }

    out_path = OUT_DIR / "history_comparison.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Wrote", out_path)
    print("Dec 10 parked runs:", len(dec10_parked), "zero-release-travel:", dec10_zero_release, "end>6ct:", dec10_exceeding_6)
    print("stage1_live actual vs stick-slip pred:", stage1["stick_slip_reproduction"])
    print("stage2_live actual vs stick-slip pred:", stage2["stick_slip_reproduction"])


if __name__ == "__main__":
    main()
