"""Read archived Feetech gateway receipts and report observable startup order."""

import argparse
import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Transaction:
    stage: str
    sent: float
    request: bytes
    received: float | None
    reply: bytes


def validate_frame(frame: bytes) -> None:
    if (
        len(frame) < 6
        or frame[:2] != b"\xff\xff"
        or len(frame) != frame[3] + 4
        or sum(frame[2:]) & 255 != 255
    ):
        raise ValueError("Invalid Feetech frame length, header, or checksum")


def transactions(events: list[dict[str, Any]]) -> Iterator[Transaction]:
    request = b""
    reply = bytearray()
    received = None
    last_time = -math.inf
    for event in events:
        now = event["t"]
        if not math.isfinite(now) or now < last_time or ("tx" in event) == ("rx" in event):
            raise ValueError("Invalid host trace event or timestamp")
        last_time = now
        if "tx" in event:
            if request:
                yield Transaction(stage, sent, request, received, bytes(reply))
            request = bytes(event["tx"])
            validate_frame(request)
            stage, sent = event["stage"], now
            received, reply = None, bytearray()
        else:
            if not request or event["stage"] != stage:
                raise ValueError("Response lacks its matching request")
            reply.extend(event["rx"])
            received = now
    if request:
        yield Transaction(stage, sent, request, received, bytes(reply))


def payload(transaction: Transaction) -> bytes:
    if transaction.reply:
        validate_frame(transaction.reply)
        if transaction.reply[2] != transaction.request[2] or transaction.reply[4] != 0:
            raise ValueError("Feetech response has wrong ID or status error")
        return transaction.reply[5:-1]
    return b""


def word(data: bytes, offset: int, sign_bit: int = 15) -> int:
    value = int.from_bytes(data[offset : offset + 2], "little")
    sign_mask = 1 << sign_bit
    return -(value ^ sign_mask) if value & sign_mask else value


def diagnostic(data: bytes) -> dict[str, int]:
    return {
        "position_raw": word(data, 0),
        # The archived phase-12 runs show duty sign opposite encoder direction.
        # Keep both the decoded duty sign and actual counts.
        "drive_duty": word(data, 4, 10),
        "effective_goal_raw": word(data, 11),
        "pending": data[8],
        "status": data[9],
    }


def require_identity(receipt: dict[str, Any]) -> None:
    persistent = bytes(receipt["persistent_before"])
    if (
        len(persistent) != 40
        or persistent[:5] != bytes([3, 9, 0, 9, 3])
        or persistent[5] != receipt["servo_id"]
        or persistent[18] != 12
        or persistent[33] != 0
    ):
        raise ValueError("Expected archived STS3215 firmware 3.9, phase 12, position mode")


def audit(receipt: dict[str, Any]) -> dict[str, Any]:
    require_identity(receipt)
    trace = list(transactions(receipt["serial_trace"]))
    if any(item.request[2] == 254 or item.request[4] in (4, 5) for item in trace):
        raise ValueError("Broadcast and deferred writes are outside this unicast audit")
    selected = [item for item in trace if item.request[2] == receipt["servo_id"]]
    goal_writes = [
        item
        for item in selected
        if item.request[4] == 3 and item.request[5] == 42
    ]
    if len(goal_writes) != 1 or len(goal_writes[0].request) != 9:
        raise ValueError("Expected exactly one position-only unicast write")
    goal = goal_writes[0]
    target = word(goal.request, 6)
    if goal.stage != "goal" or target != receipt["target_raw"]:
        raise ValueError("Trace and receipt disagree about goal dispatch")
    if any(
        item.sent < goal.sent and item.request[4:6] == b"\x03\x28"
        for item in selected
    ):
        raise ValueError("Torque switch was written before the goal")

    identity = b""
    control = b""
    baseline = None
    samples = []
    for item in selected:
        if item.request[4:-1] not in (b"\x02\x00\x28", b"\x02\x28\x0a", b"\x02\x38\x0f"):
            continue
        data = payload(item)
        if item.received is None:
            if item.stage == "hold":
                break
            continue
        if len(data) != item.request[6]:
            raise ValueError("Read response payload has unexpected length")
        if item.sent < goal.sent:
            if item.request[5] == 0:
                identity = data
            elif item.request[5] == 40:
                control = data
            else:
                baseline = diagnostic(data)
        elif item.stage == "hold" and item.request[5] == 56:
            samples.append({
                "requested_ms": 1000 * (item.sent - goal.sent),
                "received_ms": 1000 * (item.received - goal.sent),
                **diagnostic(data),
            })

    anchor = receipt["anchor_raw"]
    if identity != bytes(receipt["persistent_before"]):
        raise ValueError("Pre-dispatch persistent bytes disagree with the receipt")
    if (
        not control
        or baseline is None
        or control[0] != 0
        or word(control, 8) != receipt["output_limit_requested"]
        or baseline["position_raw"] != anchor
        or any(baseline[key] for key in ("drive_duty", "pending", "status"))
    ):
        raise ValueError("Missing clean torque-off, current-position startup baseline")
    retained = word(control, 2)
    fresh_error = target - anchor
    retained_error = retained - anchor
    opposed = retained_error * fresh_error < 0
    polling_gap = max(
        (right["received_ms"] - left["received_ms"] for left, right in zip(samples, samples[1:])),
        default=None,
    )
    first_duty_index = next((index for index, item in enumerate(samples) if item["drive_duty"]), None)
    first_duty = samples[first_duty_index] if first_duty_index is not None else None
    previous_zero_duty = samples[first_duty_index - 1] if first_duty_index else None
    first_motion = next((item for item in samples if item["position_raw"] != anchor), None)
    first_feedback_change = next(
        (item for item in samples if item["effective_goal_raw"] != baseline["effective_goal_raw"]),
        None,
    )
    first_final_target = next((item for item in samples if item["effective_goal_raw"] == target), None)
    opposite_motion = next(
        (item for item in samples if (item["position_raw"] - anchor) * fresh_error < 0), None
    )
    if not opposed:
        finding = "retained_and_fresh_directions_not_distinguishable"
    elif not samples:
        finding = "no_valid_post_dispatch_feedback"
    elif any(item["status"] or item["pending"] for item in samples):
        finding = "fault_or_pending_write_observed"
    elif opposite_motion or (first_duty and first_duty["drive_duty"] * fresh_error > 0):
        finding = "opposite_response_observed"
    elif first_duty and first_motion:
        finding = "first_sampled_drive_and_motion_followed_fresh_goal"
    else:
        finding = "incomplete_direction_observation"
    if goal.reply and payload(goal):
        raise ValueError("Unicast write ACK unexpectedly contained data")

    return {
        "finding": finding,
        "receipt_status": receipt["status"],
        "servo_id": receipt["servo_id"],
        "anchor_raw": anchor,
        "retained_goal_42_raw": retained,
        "baseline_feedback_goal_67_raw": baseline["effective_goal_raw"],
        "fresh_goal_42_raw": target,
        "retained_error_raw": retained_error,
        "fresh_error_raw": fresh_error,
        "write_ack_ms": None if goal.received is None else 1000 * (goal.received - goal.sent),
        "feedback_samples": len(samples),
        "maximum_feedback_receipt_gap_ms": polling_gap,
        "first_feedback": samples[0] if samples else None,
        "last_feedback_ms": samples[-1]["received_ms"] if samples else None,
        "last_zero_duty_before_first_nonzero": previous_zero_duty,
        "first_nonzero_duty": first_duty,
        "first_changed_position": first_motion,
        "first_feedback_goal_change": first_feedback_change,
        "first_feedback_goal_equals_fresh_target": first_final_target,
        "first_opposite_position": opposite_motion,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    rows = []
    for path in args.receipts:
        source = path.read_bytes()
        try:
            result = audit(json.loads(source))
        except (KeyError, TypeError, ValueError) as error:
            result = {"finding": "trace_not_auditable", "error": str(error)}
        rows.append({"receipt": str(path), "sha256": hashlib.sha256(source).hexdigest(), **result})
    print(json.dumps({
        "proof_class": "offline_audit_of_archived_physical_gateway_receipts",
        "timing_basis": "host before-send through host read completion; device events unobserved",
        "transport": "position-only acknowledged unicast",
        "qualifies_target_before_drive": False,
        "qualifies_interrupted_or_group_application": False,
        "qualifies_loaded_engagement_or_release": False,
        "results": rows,
    }, indent=2))
    return int(any(row["finding"] == "trace_not_auditable" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
