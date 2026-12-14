"""Retrospective session holdouts for the Dec 12 wrist probes. No device I/O."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_reversal_boundary import evaluate
from tools.characterize_wrist_block import COUNT, sha


def classify(training, feature, value):
    """Abstain between examples or if no single threshold separates the classes."""
    stays = [r[feature] for r in training if not r["returned"]]
    returns = [r[feature] for r in training if r["returned"]]
    if not stays or not returns or max(stays) >= min(returns):
        return None
    if value <= max(stays):
        return False
    if value >= min(returns):
        return True
    return None


def predict(train, row, feature):
    if feature == "plant_event":
        return row[feature]
    if feature == "signed_request_nearest":
        signed = row["signed_counts"]
        same = [r for r in train if r["signed_counts"] * signed > 0]
        if not same:
            return None
        distance = min(abs(r["signed_counts"] - signed) for r in same)
        labels = {r["returned"] for r in same if abs(r["signed_counts"] - signed) == distance}
        return labels.pop() if len(labels) == 1 else None
    return classify(train, feature, row[feature])


def folds(rows):
    results = {}
    for feature in ("plant_event", "signed_request_nearest", "request", "sim_gap", "measured_gap"):
        counts = dict(hit=0, miss=0, false_alarm=0, correct_stay=0, abstain=0)
        outcomes = {}
        for session in sorted({r["session"] for r in rows}):
            train = [r for r in rows if r["session"] != session]
            decisions = []
            for r in rows:
                if r["session"] != session:
                    continue
                result = predict(train, r, feature)
                if result is None:
                    outcome = "abstain"
                elif r["returned"]:
                    outcome = "hit" if result else "miss"
                else:
                    outcome = "false_alarm" if result else "correct_stay"
                counts[outcome] += 1
                decisions.append(outcome)
            outcomes[session] = decisions
        results[feature] = {"counts": counts, "by_session": outcomes}
    return results


def review(folder):
    rows = []
    sources = {str(file): sha(file) for file in (
        Path(__file__), Path("tools/audit_reversal_boundary.py"),
        Path("tools/characterize_wrist_block.py"), Path("src/sim2claw/release_evidence.py"),
    )}
    for n in range(2, 9):
        plan_path = folder / f"plan-{n}.json"
        name = f"trial-{n}"
        receipt_path = folder / name / "receipt.json"
        for file in (plan_path, receipt_path):
            sources[str(file)] = sha(file)
        plan = json.loads(plan_path.read_text())
        receipt = json.loads(receipt_path.read_text())
        scores = evaluate(plan_path, receipt, historical=True)
        samples = receipt["trace"]["samples"]
        for span, cycle in zip(plan["spans"], scores["cycles"], strict=True):
            top = span["top"]
            center = plan["targets"][0][4]
            sign = 1 if span["counts"] > 0 else -1
            gap = sign * (samples[top - 1]["actual"][4] - center) / COUNT
            if abs(gap - round(gap)) > 1e-5:
                raise ValueError("Measured turn is off the calibrated encoder grid")
            rows.append({
                "session": name,
                "signed_counts": span["counts"],
                "request": abs(span["counts"]),
                "measured_gap": round(gap),
                "sim_gap": sign * (plan["predicted"][top][4] - center) / COUNT,
                "plant_event": cycle["forecast"]["detectable"],
                "returned": cycle["observed"]["detectable"],
            })
    return {
        "proof_class": "retrospective_physical_trace_review",
        "hardware_authority": False,
        "scope": "Seven comparable complete sessions. Trial 1 stopped early and trial 9 failed release. "
                 "Features chosen after seeing these recordings. No prospective validation.",
        "inputs": sources,
        "rows": rows,
        "leave_one_session_out": folds(rows),
    }


if __name__ == "__main__":
    print(json.dumps(review(Path("runs/qualification/reversal-boundary")), indent=2, allow_nan=False))
