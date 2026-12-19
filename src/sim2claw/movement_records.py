"""Unified ``world_forge.movement_record.v1`` emitter and converter for Sim2Claw.

Every robot movement (Pendant move/drag, RobotBench waypoint execution, or
historical recorded trace) emits the same five continuous-calibration observables
that WorldForge ingests directly without glue code:

1. ``start`` — measured initial pose, raw counts, posture tag, load tag.
2. ``commands`` — timestamped commands sent to the servos, desired target, feedforward state.
3. ``prediction`` — strictly causal WorldForge calibrated motor prediction from ``start`` + ``commands``.
4. ``actual`` — measured encoder positions, clock provenance, current telemetry, torque-release summary.
5. ``error`` — per-joint and per-unit-group error vs prediction, vs command, and vs zero-motion.

Strictly offline analysis / recording only (``physical_authority: False``). Never
opens serial ports, cameras, or servo torque, and never mutates raw inputs.
"""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

from .pendant_motion import (
    load_calibrated_motor_model,
    make_actuator_plant,
)
from .physical_gateway import ROBOT_JOINTS

MOVEMENT_RECORD_SCHEMA = "world_forge.movement_record.v1"
SO101_JOINT_UNITS: tuple[str, ...] = ("deg", "deg", "deg", "deg", "deg", "percent")
_COUNTS_TO_DEG = 360.0 / 4095.0

PHYSICAL_EVIDENCE_PROOF_CLASSES: frozenset[str] = frozenset({
    "physical_robot_bench",
    "physical_operator_gated_pendant_move",
    "physical_operator_gated_pendant_live_drag",
    "physical_measured_bench",
    "physical_teleop_recorded",
})
SIMULATED_EVIDENCE_PROOF_CLASSES: frozenset[str] = frozenset({
    "fake_gateway_move",
    "fake_gateway_drag",
    "simulation",
    "synthetic",
    "offline_recording_audit",
    "no_gateway",
})


def _is_fake_or_simulated_port(port: Any) -> bool:
    if port is None:
        return False
    p = str(port).strip().lower()
    if not p:
        return False
    return any(tok in p for tok in ("fake", "mock", "sim", "in-process", "offline"))


def classify_evidence_domain(proof_class: str | None) -> str:
    """Classify ``proof_class`` into a strict evidence domain so simulated data never leaks into physical calibration."""
    pc = str(proof_class or "").strip()
    if pc in PHYSICAL_EVIDENCE_PROOF_CLASSES:
        return "physical_measured"
    pc_low = pc.lower()
    if (
        pc in SIMULATED_EVIDENCE_PROOF_CLASSES
        or pc_low.startswith(("fake_", "sim", "synth", "mock_", "fixture_"))
    ):
        return "simulated_or_synthetic"
    return "unverified"


def is_physical_calibration_eligible(record: Mapping[str, Any]) -> bool:
    """Return True strictly when a movement record carries physical-measured proof."""
    domain = classify_evidence_domain(record.get("proof_class"))
    if domain != "physical_measured":
        return False
    declared_domain = record.get("evidence_domain")
    if declared_domain is not None and str(declared_domain) != "physical_measured":
        return False
    declared_flag = record.get("physical_training_eligible")
    if declared_flag is not None and declared_flag is not True:
        return False
    return True


def _opt_int(mapping: Mapping[str, Any], key: str) -> int | None:
    """Extract an exact integer measurement, preserving 0 and keeping missing/bool as None."""
    if key not in mapping:
        return None
    val = mapping[key]
    if type(val) is int:
        return val
    return None


def _opt_float(mapping: Mapping[str, Any], key: str) -> float | None:
    """Extract a finite float measurement, preserving 0.0 and keeping missing/bool/non-finite as None."""
    if key not in mapping:
        return None
    val = mapping[key]
    if type(val) in (int, float) and math.isfinite(float(val)):
        return float(val)
    return None


def _extract_motor_diagnostic_block(block: Mapping[str, Any], default_joint: str) -> dict[str, Any]:
    """Normalize one servo diagnostic telemetry block while preserving 0 vs None exactly."""
    joint = str(block.get("joint") or default_joint)
    return {
        "joint": joint,
        "servo_id": _opt_int(block, "servo_id"),
        "position_raw": _opt_int(block, "position_raw"),
        "velocity_raw": _opt_int(block, "velocity_raw"),
        "load_raw": _opt_int(block, "load_raw"),
        "current_raw": _opt_int(block, "current_raw"),
        "voltage_raw": _opt_int(block, "voltage_raw"),
        "voltage_volts": _opt_float(block, "voltage_volts"),
        "temperature_c": _opt_int(block, "temperature_c"),
        "moving": _opt_int(block, "moving"),
        "status": _opt_int(block, "status"),
        "async_write_flag": _opt_int(block, "async_write_flag"),
        "goal_feedback_raw": _opt_int(block, "goal_feedback_raw"),
        "communication_result": _opt_int(block, "communication_result"),
        "packet_error": _opt_int(block, "packet_error"),
        "started_monotonic_s": _opt_float(block, "started_monotonic"),
        "completed_monotonic_s": _opt_float(block, "completed_monotonic"),
    }


def extract_release_trace(
    release_report: Mapping[str, Any] | None,
    *,
    release_verified: bool | None = None,
    time_origin_monotonic_s: float | None = None,
) -> dict[str, Any] | None:
    """Preserve complete timestamped torque-off settling trace and per-axis torque states."""
    if not isinstance(release_report, Mapping):
        return None
    before = release_report.get("before")
    before_block: dict[str, Any] | None = None
    before_completed: float | None = None
    if isinstance(before, Mapping):
        raw_b = before.get("raw")
        before_completed = _opt_float(before, "read_completed")
        before_block = {
            "raw": [int(v) for v in raw_b] if isinstance(raw_b, list) and len(raw_b) == 6 else None,
            "read_started_monotonic_s": _opt_float(before, "read_started"),
            "read_completed_monotonic_s": before_completed,
            "t_s": (
                round(before_completed - time_origin_monotonic_s, 6)
                if before_completed is not None and time_origin_monotonic_s is not None
                else None
            ),
        }

    after_rows_out: list[dict[str, Any]] = []
    for row in release_report.get("after") or []:
        if not isinstance(row, Mapping):
            continue
        raw_a = row.get("raw")
        torque_a = row.get("torque")
        rc = _opt_float(row, "read_completed")
        after_rows_out.append({
            "raw": [int(v) for v in raw_a] if isinstance(raw_a, list) and len(raw_a) == 6 else None,
            "torque": [int(v) for v in torque_a] if isinstance(torque_a, list) and len(torque_a) == 6 else None,
            "read_started_monotonic_s": _opt_float(row, "read_started"),
            "read_completed_monotonic_s": rc,
            "t_since_before_s": (
                round(rc - before_completed, 6)
                if rc is not None and before_completed is not None
                else None
            ),
            "t_s": (
                round(rc - time_origin_monotonic_s, 6)
                if rc is not None and time_origin_monotonic_s is not None
                else None
            ),
        })

    retained = release_report.get("retained_goal_raw")
    peak_tr = release_report.get("peak_release_travel_counts")
    final_tr = release_report.get("final_release_travel_counts")
    errs = release_report.get("errors")
    return {
        "release_verified": release_verified,
        "all_off_sampled": release_report.get("all_off_sampled"),
        "expected_samples": _opt_int(release_report, "expected_samples"),
        "errors": list(errs) if isinstance(errs, list) else [],
        "retained_goal_raw": (
            [int(v) for v in retained] if isinstance(retained, list) and len(retained) == 6 else None
        ),
        "peak_release_travel_counts": (
            [int(v) for v in peak_tr] if isinstance(peak_tr, list) and len(peak_tr) == 6 else None
        ),
        "final_release_travel_counts": (
            [int(v) for v in final_tr] if isinstance(final_tr, list) and len(final_tr) == 6 else None
        ),
        "release_call_started_monotonic_s": _opt_float(release_report, "release_call_started"),
        "release_call_completed_monotonic_s": _opt_float(release_report, "release_call_completed"),
        "before": before_block,
        "after": after_rows_out,
    }


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_record_sha256(record: Mapping[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return hashlib.sha256(_canonical_json_bytes(body)).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _error_stats(err: np.ndarray) -> dict[str, float]:
    flat = np.asarray(err, dtype=np.float64).ravel()
    abs_e = np.abs(flat)
    return {
        "rmse": float(np.sqrt(np.mean(flat * flat))),
        "mae": float(np.mean(abs_e)),
        "p95_abs": float(np.percentile(abs_e, 95)),
        "max_abs": float(np.max(abs_e)),
        "bias": float(np.mean(flat)),
    }


def classify_posture_tag(q_phys: Sequence[float]) -> str:
    """Classify an SO-101 joint pose (deg / %) into a coarse operating-posture regime."""
    pitch = float(q_phys[1])
    elbow = float(q_phys[2])
    if elbow >= 70.0 and pitch <= -75.0:
        return "folded_park"
    if elbow >= 45.0:
        return "semi_folded"
    if elbow <= 20.0:
        return "extended_workspace"
    return "mid_workspace"


def summarize_release_settling(
    release_report: Mapping[str, Any] | None,
    *,
    release_verified: bool | None = None,
) -> dict[str, Any] | None:
    """Summarize powered-to-unpowered settling from a gateway release trace."""
    if not isinstance(release_report, Mapping):
        return None
    before = release_report.get("before")
    after_rows = release_report.get("after") or []
    before_raw = before.get("raw") if isinstance(before, Mapping) else None
    after_first_raw = (
        after_rows[0].get("raw")
        if after_rows and isinstance(after_rows[0], Mapping)
        else None
    )
    after_last_raw = (
        after_rows[-1].get("raw")
        if after_rows and isinstance(after_rows[-1], Mapping)
        else None
    )
    delta_counts: list[int] | None = None
    delta_arm_deg: list[float] | None = None
    max_arm_settle_deg: float | None = None
    if (
        isinstance(before_raw, list)
        and len(before_raw) == 6
        and isinstance(after_last_raw, list)
        and len(after_last_raw) == 6
    ):
        delta_counts = [int(a) - int(b) for a, b in zip(after_last_raw, before_raw, strict=True)]
        delta_arm_deg = [round(c * _COUNTS_TO_DEG, 4) for c in delta_counts[:5]]
        max_arm_settle_deg = round(max(abs(v) for v in delta_arm_deg), 4)
    duration_s: float | None = None
    if after_rows and isinstance(after_rows[0], Mapping) and isinstance(after_rows[-1], Mapping):
        t_first = _opt_float(after_rows[0], "read_completed")
        t_last = _opt_float(after_rows[-1], "read_completed")
        if t_first is not None and t_last is not None:
            duration_s = round(t_last - t_first, 4)
    all_torque_off_verified: bool | None = None
    if after_rows:
        torque_lists = [
            row.get("torque") for row in after_rows if isinstance(row, Mapping) and isinstance(row.get("torque"), list)
        ]
        if len(torque_lists) == len(after_rows):
            all_torque_off_verified = all(t == [0, 0, 0, 0, 0, 0] for t in torque_lists)
    retained = release_report.get("retained_goal_raw")
    peak_tr = release_report.get("peak_release_travel_counts")
    final_tr = release_report.get("final_release_travel_counts")
    return {
        "release_verified": release_verified,
        "all_off_sampled": release_report.get("all_off_sampled"),
        "all_torque_off_verified": all_torque_off_verified,
        "before_raw": list(before_raw) if isinstance(before_raw, list) else None,
        "after_first_raw": list(after_first_raw) if isinstance(after_first_raw, list) else None,
        "after_last_raw": list(after_last_raw) if isinstance(after_last_raw, list) else None,
        "retained_goal_raw": (
            [int(v) for v in retained] if isinstance(retained, list) and len(retained) == 6 else None
        ),
        "peak_release_travel_counts": (
            [int(v) for v in peak_tr] if isinstance(peak_tr, list) and len(peak_tr) == 6 else None
        ),
        "final_release_travel_counts": (
            [int(v) for v in final_tr] if isinstance(final_tr, list) and len(final_tr) == 6 else None
        ),
        "delta_counts_after_minus_before": delta_counts,
        "delta_arm_deg_after_minus_before": delta_arm_deg,
        "max_arm_settle_deg": max_arm_settle_deg,
        "after_sample_count": len(after_rows),
        "release_duration_s": duration_s,
    }


def _causal_rollout_on_timestamps(
    start_phys: np.ndarray,
    t_cmd_s: np.ndarray,
    command_q: np.ndarray,
    t_actual_s: np.ndarray,
    *,
    model_payload: Mapping[str, Any],
    prefer_v2: bool = True,
) -> np.ndarray:
    """Strictly causal open-loop rollout on exact command/read timestamps."""
    plant = make_actuator_plant(start_phys, model_payload=model_payload, prefer_v2=prefer_v2)
    t_origin = min(float(t_cmd_s[0]), float(t_actual_s[0]))
    tc = t_cmd_s - t_origin
    ta = t_actual_s - t_origin
    now = 0.0
    held = start_phys.copy()
    c_idx = 0
    n_cmd = len(tc)
    preds = np.empty((len(ta), 6), dtype=np.float64)
    for i, t_read in enumerate(ta):
        while c_idx < n_cmd and tc[c_idx] <= t_read + 1e-12:
            if tc[c_idx] > now:
                plant.step(held, float(tc[c_idx] - now))
                now = float(tc[c_idx])
            held = command_q[c_idx]
            c_idx += 1
        dt_rem = max(0.0, float(t_read - now))
        preds[i] = plant.step(held, dt_rem)
        now = max(now, float(t_read))
    return preds


def _compute_error_block(
    start_q: np.ndarray,
    command_q: np.ndarray,
    predicted_q: np.ndarray,
    actual_q: np.ndarray,
    *,
    t_cmd_s: np.ndarray,
    t_actual_s: np.ndarray,
) -> dict[str, Any]:
    if len(command_q) == len(actual_q):
        cmd_aligned = command_q
    else:
        idx = np.searchsorted(t_cmd_s, t_actual_s, side="right") - 1
        cmd_aligned = np.where(
            idx[:, None] >= 0,
            command_q[np.clip(idx, 0, len(t_cmd_s) - 1)],
            start_q[None, :],
        )
    err_cmd = cmd_aligned - actual_q
    err_zero = start_q[None, :] - actual_q
    err_pred = predicted_q - actual_q

    per_joint: dict[str, Any] = {}
    for j, (jname, junit) in enumerate(zip(ROBOT_JOINTS, SO101_JOINT_UNITS, strict=True)):
        c_stats = _error_stats(err_cmd[:, j])
        z_stats = _error_stats(err_zero[:, j])
        p_stats = _error_stats(err_pred[:, j])
        per_joint[jname] = {
            "unit": junit,
            "command_travel": float(cmd_aligned[-1, j] - start_q[j]),
            "predicted_travel": float(predicted_q[-1, j] - start_q[j]),
            "actual_travel": float(actual_q[-1, j] - start_q[j]),
            "command_span": float(np.ptp(cmd_aligned[:, j])),
            "actual_span": float(np.ptp(actual_q[:, j])),
            "assume_command": c_stats,
            "assume_stationary": z_stats,
            "prediction": p_stats,
            "endpoint_error": float(predicted_q[-1, j] - actual_q[-1, j]),
            "endpoint_abs_error": float(abs(predicted_q[-1, j] - actual_q[-1, j])),
            "improvement_vs_command_mae_pct": (
                float((1.0 - p_stats["mae"] / c_stats["mae"]) * 100.0)
                if c_stats["mae"] > 1e-12
                else None
            ),
        }

    by_unit_group: dict[str, Any] = {}
    for unit, idxs in (("deg", (0, 1, 2, 3, 4)), ("percent", (5,))):
        idx_arr = np.asarray(idxs, dtype=np.int64)
        c_g = _error_stats(err_cmd[:, idx_arr])
        z_g = _error_stats(err_zero[:, idx_arr])
        p_g = _error_stats(err_pred[:, idx_arr])
        by_unit_group[unit] = {
            "unit": unit,
            "joint_names": [ROBOT_JOINTS[i] for i in idxs],
            "assume_command": c_g,
            "assume_stationary": z_g,
            "prediction": p_g,
            "endpoint_max_abs": float(np.max(np.abs(err_pred[-1, idx_arr]))),
            "improvement_vs_command_mae_pct": (
                float((1.0 - p_g["mae"] / c_g["mae"]) * 100.0)
                if c_g["mae"] > 1e-12
                else None
            ),
        }

    return {
        "sample_count": int(len(actual_q)),
        "per_joint": per_joint,
        "by_unit_group": by_unit_group,
        "residual_pred_minus_actual": np.round(err_pred, 6).tolist(),
    }


def build_sim2claw_movement_record(
    *,
    record_id: str,
    source_kind: str,
    proof_class: str,
    start_q: Sequence[float],
    t_cmd_s: Sequence[float],
    command_q: Sequence[Sequence[float]],
    t_actual_s: Sequence[float],
    actual_q: Sequence[Sequence[float]],
    desired_q: Sequence[Sequence[float]] | None = None,
    feedforward_active: bool = False,
    feedforward_model_sha256: str | None = None,
    robot_profile_sha256: str | None = None,
    source_artifact_path: Path | str | None = None,
    source_artifact_sha256: str | None = None,
    clock_source: str = "host_monotonic_s",
    write_read_ordered: bool | None = None,
    start_raw: Sequence[int] | None = None,
    posture_tag: str | None = None,
    load_tag: str | None = None,
    command_phases: Sequence[str | None] | None = None,
    current_raw: Sequence[Any] | None = None,
    hold_observations: Sequence[Mapping[str, Any]] | None = None,
    effort_history: Sequence[Mapping[str, Any]] | None = None,
    release_summary: Mapping[str, Any] | None = None,
    release_trace: Mapping[str, Any] | None = None,
    restart_evidence: Mapping[str, Any] | None = None,
    time_origin_monotonic_s: float | None = None,
    time_origin_elapsed_s: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    model_payload: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    prefer_v2: bool = True,
) -> dict[str, Any]:
    """Build a complete ``world_forge.movement_record.v1`` record with causal prediction."""
    q0 = np.asarray(start_q, dtype=np.float64).reshape(6)
    tc = np.asarray(t_cmd_s, dtype=np.float64).reshape(-1)
    cq = np.asarray(command_q, dtype=np.float64).reshape(-1, 6)
    ta = np.asarray(t_actual_s, dtype=np.float64).reshape(-1)
    aq = np.asarray(actual_q, dtype=np.float64).reshape(-1, 6)
    if len(tc) == 0 or len(ta) == 0 or len(tc) != len(cq) or len(ta) != len(aq):
        raise ValueError("Invalid command or actual trajectory shape")
    if not (np.isfinite(q0).all() and np.isfinite(tc).all() and np.isfinite(cq).all()
            and np.isfinite(ta).all() and np.isfinite(aq).all()):
        raise ValueError("Non-finite values in movement record inputs")
    if len(ta) > 1 and not np.all(np.diff(ta) > 0.0):
        raise ValueError("t_actual_s must be strictly increasing")
    if len(tc) > 1 and not np.all(np.diff(tc) > 0.0):
        raise ValueError("t_cmd_s must be strictly increasing")

    if model_payload is None:
        payload, resolved_info = load_calibrated_motor_model(prefer_v2=prefer_v2)
    else:
        payload = model_payload
        resolved_info = (
            dict(model_info)
            if model_info is not None
            else {
                "model_id": str(
                    (payload.get("physical_actuator_model_v2") or payload.get("model") or payload).get(
                        "model_id", "custom_sts3215_model"
                    )
                ),
                "model_schema": str(payload.get("schema", "custom")),
                "model_sha256": hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
                "model_path": None,
            }
        )

    pred_q = _causal_rollout_on_timestamps(
        q0, tc, cq, ta, model_payload=payload, prefer_v2=prefer_v2
    )
    if write_read_ordered is None:
        if len(tc) == len(ta):
            write_read_ordered = bool(
                np.all(ta >= tc - 1e-12)
                and (len(ta) < 2 or np.all(ta[:-1] < tc[1:] + 1e-12))
            )
        else:
            write_read_ordered = bool(tc[0] <= ta[-1])

    err = _compute_error_block(q0, cq, pred_q, aq, t_cmd_s=tc, t_actual_s=ta)

    dq_list: list[list[float]] | None = None
    if desired_q is not None:
        dq_arr = np.asarray(desired_q, dtype=np.float64).reshape(-1, 6)
        if len(dq_arr) == len(tc) and np.isfinite(dq_arr).all():
            dq_list = dq_arr.tolist()

    evidence_domain = classify_evidence_domain(proof_class)
    physical_training_eligible = evidence_domain == "physical_measured"

    cmd_phases_list: list[str | None] | None = None
    if command_phases is not None:
        if len(command_phases) != len(tc):
            raise ValueError("command_phases length must match t_cmd_s length")
        cmd_phases_list = [None if p is None else str(p) for p in command_phases]

    if current_raw is not None and len(current_raw) != len(ta):
        raise ValueError("current_raw length must match t_actual_s length")

    record: dict[str, Any] = {
        "schema": MOVEMENT_RECORD_SCHEMA,
        "record_id": str(record_id),
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "authority_tier": "simulation",
        "physical_authority": False,
        "source_project": "sim2claw",
        "source_kind": str(source_kind),
        "proof_class": str(proof_class),
        "evidence_domain": evidence_domain,
        "physical_training_eligible": physical_training_eligible,
        "robot_profile_sha256": robot_profile_sha256,
        "source_artifact_path": str(source_artifact_path) if source_artifact_path is not None else None,
        "source_artifact_sha256": source_artifact_sha256,
        "joint_names": list(ROBOT_JOINTS),
        "joint_units": list(SO101_JOINT_UNITS),
        "start": {
            "q": q0.tolist(),
            "raw_counts": [int(v) for v in start_raw] if start_raw is not None else None,
            "posture_tag": posture_tag or classify_posture_tag(q0),
            "load_tag": load_tag or "unloaded",
        },
        "commands": {
            "t_s": tc.tolist(),
            "q": cq.tolist(),
            "desired_q": dq_list,
            "phases": cmd_phases_list,
            "feedforward_active": bool(feedforward_active),
            "feedforward_model_sha256": feedforward_model_sha256,
        },
        "prediction": {
            "available": True,
            "model_id": resolved_info.get("model_id"),
            "model_schema": resolved_info.get("model_schema"),
            "model_sha256": resolved_info.get("model_sha256"),
            "model_path": resolved_info.get("model_path"),
            "causal_only": True,
            "t_s": ta.tolist(),
            "q": pred_q.tolist(),
        },
        "actual": {
            "t_s": ta.tolist(),
            "q": aq.tolist(),
            "clock_source": str(clock_source),
            "write_read_ordered": bool(write_read_ordered),
            "time_origin_monotonic_s": (
                None if time_origin_monotonic_s is None else float(time_origin_monotonic_s)
            ),
            "time_origin_elapsed_s": (
                None if time_origin_elapsed_s is None else float(time_origin_elapsed_s)
            ),
            "current_raw": list(current_raw) if current_raw is not None else None,
            "hold_observations": (
                [dict(row) for row in hold_observations] if hold_observations is not None else None
            ),
            "effort_history": (
                [dict(row) for row in effort_history] if effort_history is not None else None
            ),
            "release_summary": dict(release_summary) if release_summary is not None else None,
            "release_trace": dict(release_trace) if release_trace is not None else None,
            "restart_evidence": dict(restart_evidence) if restart_evidence is not None else None,
        },
        "error": err,
        "metadata": dict(metadata) if metadata is not None else {},
    }
    record["record_sha256"] = compute_record_sha256(record)
    return record


def movement_record_from_pendant_receipt(
    receipt: Mapping[str, Any],
    *,
    receipt_path: Path | str | None = None,
    model_payload: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    prefer_v2: bool = True,
) -> dict[str, Any] | None:
    """Convert a ``sim2claw.pendant_execute_receipt.v1`` payload into ``world_forge.movement_record.v1``.

    Returns ``None`` when the receipt has zero recorded trace samples or no measured start.
    """
    trace = receipt.get("trace") or []
    start = receipt.get("measured_start_degrees")
    if not trace or not isinstance(start, list) or len(start) != 6:
        return None

    stamps = [r.get("observability_timestamps") for r in trace]
    has_obs_stamps = all(
        isinstance(s, Mapping)
        and isinstance(s.get("follower_command_call_completed_monotonic_seconds"), (int, float))
        and isinstance(s.get("follower_position_read_completed_monotonic_seconds"), (int, float))
        for s in stamps
    )
    raw_t_trace = [float(r["t"]) for r in trace]
    t0_elapsed = raw_t_trace[0]
    time_origin_monotonic_s: float | None = None
    if has_obs_stamps:
        t0 = float(stamps[0]["follower_command_call_completed_monotonic_seconds"])
        time_origin_monotonic_s = t0
        t_cmd = [float(s["follower_command_call_completed_monotonic_seconds"]) - t0 for s in stamps]
        t_act = [float(s["follower_position_read_completed_monotonic_seconds"]) - t0 for s in stamps]
        clock_source = "host_write_read_completion_monotonic_s"
    else:
        t_cmd = [t - t0_elapsed for t in raw_t_trace]
        t_act = [t - t0_elapsed for t in raw_t_trace]
        clock_source = "pendant_sample_elapsed_s"

    # Guard against degenerate duplicate timestamps in synthetic fake-gateway unit tests
    if len(t_act) > 1 and not all(b > a for a, b in zip(t_act, t_act[1:])):
        return None
    if len(t_cmd) > 1 and not all(b > a for a, b in zip(t_cmd, t_cmd[1:])):
        return None

    cmds = [r["command"] for r in trace]
    acts = [r["actual"] for r in trace]
    des = [r["desired"] for r in trace] if all("desired" in r for r in trace) else None
    cmd_phases_raw = [
        None if r.get("park_phase") is None else str(r.get("park_phase")) for r in trace
    ]
    cmd_phases = cmd_phases_raw if any(p is not None for p in cmd_phases_raw) else None

    # Preserve ALL hold_observations (holding, lowering, unloading, settling) and
    # complete motor effort telemetry (current, load, velocity, moving, status, voltage, torque)
    # with exact original timing and strict missing (None) vs zero (0) semantics.
    raw_hold_obs = receipt.get("hold_observations")
    hold_obs_out: list[dict[str, Any]] | None = None
    effort_history_out: list[dict[str, Any]] = []
    # Index hold effort blocks by original receipt elapsed timestamp so paired park steps
    # in trace[] receive their exact measured joint current (with None for unmeasured joints).
    paired_hold_current_by_raw_t: dict[float, dict[str, int | float | None]] = {}

    # 1. Include any trace-level current telemetry in chronological effort_history
    for tr_idx, row in enumerate(trace):
        tr_cur = row.get("available_motor_current_raw")
        if tr_cur is not None:
            effort_history_out.append({
                "source": "trace",
                "t_s": float(t_act[tr_idx]),
                "raw_t_s": float(raw_t_trace[tr_idx]),
                "started_monotonic_s": (
                    _opt_float(row["observability_timestamps"], "current_read_started_monotonic_seconds")
                    if isinstance(row.get("observability_timestamps"), Mapping)
                    else None
                ),
                "completed_monotonic_s": (
                    _opt_float(row["observability_timestamps"], "current_read_completed_monotonic_seconds")
                    if isinstance(row.get("observability_timestamps"), Mapping)
                    else None
                ),
                "joint": None,
                "park_phase": None if row.get("park_phase") is None else str(row.get("park_phase")),
                "goal_raw": None,
                "position_raw": None,
                "current_raw": dict(tr_cur) if isinstance(tr_cur, Mapping) else tr_cur,
                "load_raw": None,
                "velocity_raw": None,
                "moving": None,
                "status": None,
                "async_write_flag": None,
                "voltage_volts": None,
                "temperature_c": None,
                "torque_enabled": True,
            })

    # 2. Extract every hold_observation row and its diagnostic effort blocks
    if isinstance(raw_hold_obs, list) and raw_hold_obs:
        hold_obs_out = []
        for hrow in raw_hold_obs:
            if not isinstance(hrow, Mapping):
                continue
            ht_raw = _opt_float(hrow, "t")
            ht_rel = (ht_raw - t0_elapsed) if ht_raw is not None else None
            act_row = hrow.get("actual")
            actual_q_row = (
                [float(v) for v in act_row]
                if isinstance(act_row, list) and len(act_row) == 6
                and all(type(v) in (int, float) and math.isfinite(float(v)) for v in act_row)
                else None
            )
            park_phase = None if hrow.get("park_phase") is None else str(hrow.get("park_phase"))
            goal_raw = _opt_int(hrow, "goal_raw")
            lifted = hrow.get("lifted") if isinstance(hrow.get("lifted"), bool) else None
            avail_cur = hrow.get("available_motor_current_raw")

            motor_diags: dict[str, dict[str, Any]] = {}
            if isinstance(hrow.get("elbow"), Mapping):
                diag = _extract_motor_diagnostic_block(hrow["elbow"], "elbow_flex")
                motor_diags[diag["joint"]] = diag
            # Also capture any future per-joint diagnostic dict placed directly on hold rows
            for jname in ROBOT_JOINTS:
                if jname not in motor_diags and isinstance(hrow.get(jname), Mapping):
                    cand = hrow[jname]
                    if any(k in cand for k in ("position_raw", "current_raw", "load_raw")):
                        diag = _extract_motor_diagnostic_block(cand, jname)
                        motor_diags[diag["joint"]] = diag

            hold_obs_out.append({
                "t_s": ht_rel,
                "raw_t_s": ht_raw,
                "actual_q": actual_q_row,
                "lifted": lifted,
                "park_phase": park_phase,
                "goal_raw": goal_raw,
                "torque_enabled": True,
                "available_motor_current_raw": (
                    dict(avail_cur) if isinstance(avail_cur, Mapping) else avail_cur
                ),
                "motor_diagnostics": motor_diags if motor_diags else None,
            })

            if motor_diags:
                per_joint_cur: dict[str, int | float | None] = {j: None for j in ROBOT_JOINTS}
                any_diag_cur = False
                for jname, diag in motor_diags.items():
                    if diag["current_raw"] is not None:
                        per_joint_cur[jname] = diag["current_raw"]
                        any_diag_cur = True
                    effort_history_out.append({
                        "source": "hold_observation",
                        "t_s": ht_rel,
                        "raw_t_s": ht_raw,
                        "started_monotonic_s": diag["started_monotonic_s"],
                        "completed_monotonic_s": diag["completed_monotonic_s"],
                        "joint": jname,
                        "park_phase": park_phase,
                        "goal_raw": goal_raw,
                        "position_raw": diag["position_raw"],
                        "current_raw": diag["current_raw"],
                        "load_raw": diag["load_raw"],
                        "velocity_raw": diag["velocity_raw"],
                        "moving": diag["moving"],
                        "status": diag["status"],
                        "async_write_flag": diag["async_write_flag"],
                        "voltage_volts": diag["voltage_volts"],
                        "temperature_c": diag["temperature_c"],
                        "torque_enabled": True,
                    })
                if any_diag_cur and ht_raw is not None:
                    paired_hold_current_by_raw_t[ht_raw] = per_joint_cur
            elif avail_cur is not None:
                effort_history_out.append({
                    "source": "hold_observation",
                    "t_s": ht_rel,
                    "raw_t_s": ht_raw,
                    "started_monotonic_s": None,
                    "completed_monotonic_s": None,
                    "joint": None,
                    "park_phase": park_phase,
                    "goal_raw": goal_raw,
                    "position_raw": None,
                    "current_raw": dict(avail_cur) if isinstance(avail_cur, Mapping) else avail_cur,
                    "load_raw": None,
                    "velocity_raw": None,
                    "moving": None,
                    "status": None,
                    "async_write_flag": None,
                    "voltage_volts": None,
                    "temperature_c": None,
                    "torque_enabled": True,
                })

    if effort_history_out:
        effort_history_out.sort(
            key=lambda e: (
                float("inf") if e["t_s"] is None else float(e["t_s"]),
                0 if e["source"] == "trace" else 1,
            )
        )

    # Align per-trace current_raw cleanly without fabricating missing measurements.
    # On park steps, PendantPhysicalExecutor logs the elbow diagnostic at the exact same
    # elapsed timestamp `now - start` just prior to sending the 1-count step command.
    currents: list[Any] | None = []
    paired_ts = sorted(paired_hold_current_by_raw_t.keys())
    for tr_idx, row in enumerate(trace):
        tr_cur = row.get("available_motor_current_raw")
        if tr_cur is not None:
            currents.append(dict(tr_cur) if isinstance(tr_cur, Mapping) else tr_cur)
        elif paired_ts and row.get("park_phase") is not None:
            tr_t = raw_t_trace[tr_idx]
            matched_cur = paired_hold_current_by_raw_t.get(tr_t)
            if matched_cur is None:
                # Tiny float tolerance for exact same tick (<= 1e-6 s)
                for cand_t in paired_ts:
                    if abs(cand_t - tr_t) <= 1e-6:
                        matched_cur = paired_hold_current_by_raw_t[cand_t]
                        break
            currents.append(dict(matched_cur) if matched_cur is not None else None)
        else:
            currents.append(None)
    if all(c is None for c in currents):
        currents = None

    rp = Path(receipt_path).resolve() if receipt_path is not None else None
    src_sha = _sha256_file(rp) if (rp is not None and rp.is_file()) else None
    ff_model = receipt.get("feedforward_model")
    ff_sha = _sha256_file(Path(ff_model)) if (ff_model and Path(ff_model).is_file()) else None

    is_drag = "final_target_degrees" in receipt and "target_degrees" not in receipt
    source_kind = "pendant_drag" if is_drag else (
        "pendant_position_jog" if receipt.get("position_jog") else "pendant_move"
    )
    session_id = str(receipt.get("session_id") or "unknown")
    record_id = rp.stem if rp is not None else f"pendant_{session_id}"

    rel_report = receipt.get("release_report")
    rel_verified = receipt.get("release_verified")
    release_summary = summarize_release_settling(rel_report, release_verified=rel_verified)
    release_trace = extract_release_trace(
        rel_report,
        release_verified=rel_verified,
        time_origin_monotonic_s=time_origin_monotonic_s,
    )
    restart_evidence = {
        "park_alignment_verified": receipt.get("park_alignment_verified"),
        "park_start_raw": list(receipt["park_start_raw"]) if isinstance(receipt.get("park_start_raw"), list) else None,
        "retained_raw_before": (
            list(receipt["retained_raw_before"]) if isinstance(receipt.get("retained_raw_before"), list) else None
        ),
        "retained_goal_after_release_raw": (
            release_trace.get("retained_goal_raw") if release_trace is not None else None
        ),
        "retained_goal_mismatch": receipt.get("retained_goal_mismatch"),
        "final_park_phase": receipt.get("park_phase"),
        "park_settling": receipt.get("park_settling"),
        "park_steps": _opt_int(receipt, "park_steps"),
        "release_verified": rel_verified,
        "final_state": receipt.get("final_state"),
        "stop_reason": receipt.get("stop_reason"),
        "error": receipt.get("error"),
    }

    return build_sim2claw_movement_record(
        record_id=record_id,
        source_kind=source_kind,
        proof_class=str(receipt.get("proof_class") or "unknown"),
        start_q=start,
        t_cmd_s=t_cmd,
        command_q=cmds,
        t_actual_s=t_act,
        actual_q=acts,
        desired_q=des,
        feedforward_active=bool(receipt.get("feedforward_active", False)),
        feedforward_model_sha256=ff_sha,
        robot_profile_sha256=receipt.get("follower_profile"),
        source_artifact_path=rp,
        source_artifact_sha256=src_sha,
        clock_source=clock_source,
        start_raw=receipt.get("park_start_raw"),
        load_tag="unloaded",
        command_phases=cmd_phases,
        current_raw=currents,
        hold_observations=hold_obs_out,
        effort_history=effort_history_out if effort_history_out else None,
        release_summary=release_summary,
        release_trace=release_trace,
        restart_evidence=restart_evidence,
        time_origin_monotonic_s=time_origin_monotonic_s,
        time_origin_elapsed_s=t0_elapsed,
        metadata={
            "session_id": session_id,
            "final_state": receipt.get("final_state"),
            "stop_reason": receipt.get("stop_reason"),
            "speed_percent": receipt.get("speed_percent"),
            "position_jog": receipt.get("position_jog"),
            "measure_jog": receipt.get("measure_jog"),
            "park_phase": receipt.get("park_phase"),
            "park_steps": _opt_int(receipt, "park_steps"),
            "hold_observation_count": len(hold_obs_out) if hold_obs_out is not None else 0,
            "effort_observation_count": len(effort_history_out),
            "plan_sha256": receipt.get("plan_sha256"),
            "motion_sha256": receipt.get("motion_sha256"),
        },
        model_payload=model_payload,
        model_info=model_info,
        prefer_v2=prefer_v2,
    )


def movement_record_from_bench_run(
    run_dir: Path | str,
    *,
    model_payload: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    prefer_v2: bool = True,
) -> dict[str, Any] | None:
    """Convert a RobotBench / physical_so101_bench run directory into ``world_forge.movement_record.v1``.

    Accepts directories containing ``telemetry.jsonl`` plus either ``receipt.json``
    (``robot_bench.execute_plan``) or ``metadata.json`` (Dec 10 ``physical_so101_bench``).
    Never mutates any source file.
    """
    folder = Path(run_dir).resolve()
    telem_path = folder / "telemetry.jsonl"
    if not telem_path.is_file():
        return None
    raw_lines = [ln for ln in telem_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(raw_lines) < 2:
        return None
    rows = [json.loads(ln) for ln in raw_lines]

    receipt_path = folder / "receipt.json"
    meta_path = folder / "metadata.json"
    meta: dict[str, Any] = {}
    if receipt_path.is_file():
        meta = json.loads(receipt_path.read_text(encoding="utf-8"))
        source_kind = "robot_bench"
    elif meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        source_kind = "physical_so101_bench"
    else:
        source_kind = "telemetry_jsonl"

    stamps = [r.get("observability_timestamps") for r in rows]
    has_obs_stamps = all(
        isinstance(s, Mapping)
        and isinstance(s.get("follower_command_call_completed_monotonic_seconds"), (int, float))
        and isinstance(s.get("follower_position_read_completed_monotonic_seconds"), (int, float))
        for s in stamps
    )
    time_origin_monotonic_s: float | None = None
    if has_obs_stamps:
        t0 = float(stamps[0]["follower_command_call_completed_monotonic_seconds"])
        time_origin_monotonic_s = t0
        t_cmd = [float(s["follower_command_call_completed_monotonic_seconds"]) - t0 for s in stamps]
        t_act = [float(s["follower_position_read_completed_monotonic_seconds"]) - t0 for s in stamps]
        clock_source = "host_write_read_completion_monotonic_s"
    elif all(isinstance(r.get("host_monotonic_s"), (int, float)) for r in rows):
        t0 = float(rows[0]["host_monotonic_s"])
        time_origin_monotonic_s = t0
        t_cmd = [float(r["host_monotonic_s"]) - t0 for r in rows]
        t_act = list(t_cmd)
        clock_source = "host_monotonic_s"
    elif all(isinstance(r.get("t"), (int, float)) for r in rows):
        t0 = float(rows[0]["t"])
        t_cmd = [float(r["t"]) - t0 for r in rows]
        t_act = list(t_cmd)
        clock_source = "elapsed_s"
    else:
        return None

    if len(t_act) > 1 and not all(b > a for a, b in zip(t_act, t_act[1:])):
        return None
    if len(t_cmd) > 1 and not all(b > a for a, b in zip(t_cmd, t_cmd[1:])):
        return None

    cmds = [r["command_deg"] for r in rows]
    acts = [r["measured_deg"] for r in rows]
    des = [r["desired_deg"] for r in rows] if all("desired_deg" in r for r in rows) else None
    cmd_phases_raw = [None if r.get("phase") is None else str(r.get("phase")) for r in rows]
    cmd_phases = cmd_phases_raw if any(p is not None for p in cmd_phases_raw) else None
    currents = [r.get("current_raw") for r in rows]
    if all(c is None for c in currents):
        currents = None
    effort_history_out: list[dict[str, Any]] = []
    if currents is not None:
        for idx_r, (row, cur) in enumerate(zip(rows, currents, strict=True)):
            if cur is None:
                continue
            effort_history_out.append({
                "source": "telemetry",
                "t_s": float(t_act[idx_r]),
                "raw_t_s": _opt_float(row, "t"),
                "started_monotonic_s": None,
                "completed_monotonic_s": _opt_float(row, "host_monotonic_s"),
                "joint": None,
                "park_phase": None if row.get("phase") is None else str(row.get("phase")),
                "goal_raw": None,
                "position_raw": None,
                "current_raw": dict(cur) if isinstance(cur, Mapping) else cur,
                "load_raw": None,
                "velocity_raw": None,
                "moving": None,
                "status": None,
                "async_write_flag": None,
                "voltage_volts": None,
                "temperature_c": None,
                "torque_enabled": True,
                "current_stale": row.get("current_telemetry_stale"),
                "current_sample_age_s": _opt_float(row, "current_telemetry_sample_age_seconds"),
            })

    reg = meta.get("registration") or {}
    follower_port = reg.get("follower_port") if isinstance(reg, Mapping) else None
    if follower_port is None:
        follower_port = meta.get("follower_port")
    raw_proof_class = str(meta.get("proof_class") or "physical_robot_bench")
    if _is_fake_or_simulated_port(follower_port):
        # Legacy dry-runs sometimes stamped proof_class="physical_robot_bench" on /dev/fake
        # or offline-fake-follower; fail closed so simulated runs can never pass as physical.
        effective_proof_class = "fake_gateway_bench"
    else:
        effective_proof_class = raw_proof_class

    start_q: Sequence[float] | None = None
    loaded_settle = reg.get("loaded_settle")
    if isinstance(loaded_settle, list) and loaded_settle and isinstance(loaded_settle[-1], Mapping):
        pos = loaded_settle[-1].get("position")
        if isinstance(pos, list) and len(pos) == 6:
            start_q = pos
    if start_q is None:
        start_q = acts[0]

    before_passive = meta.get("before_passive") or {}
    start_raw = before_passive.get("raw") if isinstance(before_passive, Mapping) else None

    has_grip_latch = bool(
        meta.get("grip_events")
        or any(r.get("latched_grip_pct") is not None for r in rows)
    )
    load_tag = "gripper_contact" if has_grip_latch else "unloaded"

    release_obj = meta.get("release")
    release_verified = (meta.get("release_issue") is None) if isinstance(release_obj, Mapping) else None
    release_trace = extract_release_trace(
        release_obj,
        release_verified=release_verified,
        time_origin_monotonic_s=time_origin_monotonic_s,
    )
    restart_evidence = {
        "park_start_raw": list(start_raw) if isinstance(start_raw, list) else None,
        "retained_raw_before": (
            list(before_passive["retained_goal_raw"])
            if isinstance(before_passive, Mapping) and isinstance(before_passive.get("retained_goal_raw"), list)
            else None
        ),
        "retained_goal_after_release_raw": (
            release_trace.get("retained_goal_raw") if release_trace is not None else None
        ),
        "release_verified": release_verified,
        "status": meta.get("status"),
        "passed": meta.get("passed"),
    }

    return build_sim2claw_movement_record(
        record_id=folder.name,
        source_kind=source_kind,
        proof_class=effective_proof_class,
        start_q=start_q,
        t_cmd_s=t_cmd,
        command_q=cmds,
        t_actual_s=t_act,
        actual_q=acts,
        desired_q=des,
        feedforward_active=bool(meta.get("use_sysid_v2", False)),
        robot_profile_sha256=reg.get("follower_calibration_sha256"),
        source_artifact_path=telem_path,
        source_artifact_sha256=_sha256_file(telem_path),
        clock_source=clock_source,
        start_raw=start_raw,
        load_tag=load_tag,
        command_phases=cmd_phases,
        current_raw=currents,
        effort_history=effort_history_out if effort_history_out else None,
        release_summary=summarize_release_settling(release_obj, release_verified=release_verified),
        release_trace=release_trace,
        restart_evidence=restart_evidence,
        time_origin_monotonic_s=time_origin_monotonic_s,
        metadata={
            "run_dir": str(folder),
            "passed": meta.get("passed"),
            "status": meta.get("status"),
            "phases": sorted({str(r.get("phase")) for r in rows if r.get("phase") is not None}),
            "grip_event_count": len(meta.get("grip_events") or []),
            "effort_observation_count": len(effort_history_out),
        },
        model_payload=model_payload,
        model_info=model_info,
        prefer_v2=prefer_v2,
    )


def summarize_movement_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Compact summary embedded in live state snapshots without mutating immutable raw receipts."""
    err = record["error"]
    deg_group = err["by_unit_group"].get("deg", {})
    pred_block = record["prediction"]
    actual_block = record["actual"]
    effort_hist = actual_block.get("effort_history") or []
    hold_obs = actual_block.get("hold_observations") or []
    phases_seen = sorted({
        str(p)
        for p in (
            *(record["commands"].get("phases") or ()),
            *(h.get("park_phase") for h in hold_obs if isinstance(h, Mapping)),
        )
        if p is not None
    })
    rel_sum = actual_block.get("release_summary")
    return {
        "schema": record["schema"],
        "record_id": record["record_id"],
        "record_sha256": record["record_sha256"],
        "source_artifact_sha256": record.get("source_artifact_sha256"),
        "proof_class": record.get("proof_class"),
        "evidence_domain": record.get("evidence_domain") or classify_evidence_domain(record.get("proof_class")),
        "physical_training_eligible": is_physical_calibration_eligible(record),
        "sample_count": err["sample_count"],
        "hold_observation_count": len(hold_obs),
        "effort_observation_count": len(effort_hist),
        "park_phases_observed": phases_seen,
        "release_verified": rel_sum.get("release_verified") if isinstance(rel_sum, Mapping) else None,
        "model_id": pred_block.get("model_id"),
        "model_sha256": pred_block.get("model_sha256"),
        "arm_mae_deg": round(float(deg_group["prediction"]["mae"]), 4) if deg_group.get("prediction") else None,
        "arm_rmse_deg": round(float(deg_group["prediction"]["rmse"]), 4) if deg_group.get("prediction") else None,
        "arm_command_mae_deg": round(float(deg_group["assume_command"]["mae"]), 4) if deg_group.get("assume_command") else None,
        "improvement_vs_command_mae_pct": (
            round(float(deg_group["improvement_vs_command_mae_pct"]), 2)
            if deg_group.get("improvement_vs_command_mae_pct") is not None
            else None
        ),
        "endpoint_max_abs_deg": round(float(deg_group["endpoint_max_abs"]), 4) if deg_group.get("endpoint_max_abs") is not None else None,
        "posture_tag": record["start"].get("posture_tag"),
        "load_tag": record["start"].get("load_tag"),
    }


def verify_movement_record_integrity(
    record_or_path: Mapping[str, Any] | Path | str,
    *,
    verify_source_file: bool = True,
) -> dict[str, Any]:
    """Verify record SHA-256, proof-class consistency, and immutable source_artifact_sha256 match."""
    issues: list[str] = []
    record_path: Path | None = None
    if isinstance(record_or_path, (Path, str)):
        record_path = Path(record_or_path)
        record = json.loads(record_path.read_text(encoding="utf-8"))
    else:
        record = record_or_path

    declared_rec_sha = record.get("record_sha256")
    computed_rec_sha = compute_record_sha256(record)
    record_sha_matches = bool(declared_rec_sha is not None and str(declared_rec_sha) == computed_rec_sha)
    if not record_sha_matches:
        issues.append("record_sha256_mismatch")

    proof_class = str(record.get("proof_class") or "")
    expected_domain = classify_evidence_domain(proof_class)
    domain_ok = True
    if record.get("evidence_domain") is not None and str(record["evidence_domain"]) != expected_domain:
        domain_ok = False
        issues.append("evidence_domain_mismatch")
    if (
        record.get("physical_training_eligible") is not None
        and bool(record["physical_training_eligible"]) is not (expected_domain == "physical_measured")
    ):
        domain_ok = False
        issues.append("physical_training_eligible_mismatch")

    src_path_raw = record.get("source_artifact_path")
    declared_src_sha = record.get("source_artifact_sha256")
    disk_src_sha: str | None = None
    source_exists = False
    source_sha_matches: bool | None = None
    legacy_rewrite_detected = False

    if verify_source_file and src_path_raw:
        src_path = Path(str(src_path_raw))
        source_exists = src_path.is_file()
        if not source_exists:
            source_sha_matches = False
            issues.append(f"source_artifact_missing: {src_path}")
        else:
            disk_src_sha = _sha256_file(src_path)
            if declared_src_sha is None:
                source_sha_matches = False
                issues.append("source_artifact_sha256_missing")
            elif str(declared_src_sha) == disk_src_sha:
                source_sha_matches = True
            else:
                source_sha_matches = False
                issues.append(
                    f"source_artifact_sha256_mismatch: declared={declared_src_sha}, disk={disk_src_sha}"
                )
                try:
                    src_obj = json.loads(src_path.read_text(encoding="utf-8"))
                    if isinstance(src_obj, Mapping) and (
                        "movement_record_path" in src_obj or "movement_record_summary" in src_obj
                    ):
                        stripped = {
                            k: v
                            for k, v in src_obj.items()
                            if k not in ("movement_record_path", "movement_record_summary")
                        }
                        stripped_bytes = (
                            json.dumps(stripped, indent=2, sort_keys=True) + "\n"
                        ).encode("utf-8")
                        if hashlib.sha256(stripped_bytes).hexdigest() == str(declared_src_sha):
                            legacy_rewrite_detected = True
                except Exception:
                    pass

    return {
        "ok": bool(record_sha_matches and domain_ok and (source_sha_matches is not False)),
        "record_path": str(record_path) if record_path is not None else None,
        "record_id": record.get("record_id"),
        "proof_class": proof_class,
        "evidence_domain": expected_domain,
        "physical_training_eligible": expected_domain == "physical_measured",
        "record_sha_matches": record_sha_matches,
        "domain_consistent": domain_ok,
        "source_artifact_path": src_path_raw,
        "source_exists": source_exists,
        "declared_source_sha256": declared_src_sha,
        "disk_source_sha256": disk_src_sha,
        "source_sha_matches": source_sha_matches,
        "legacy_circular_rewrite_detected": legacy_rewrite_detected,
        "issues": issues,
    }


def write_movement_record(path: Path | str, record: Mapping[str, Any]) -> tuple[Path, str]:
    """Atomically write a ``world_forge.movement_record.v1`` file and return ``(path, sha256)``."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    tmp = dest.with_suffix(dest.suffix + f".tmp.{uuid.uuid4().hex[:8]}")
    tmp.write_bytes(raw)
    tmp.replace(dest)
    return dest, hashlib.sha256(raw).hexdigest()


__all__ = [
    "MOVEMENT_RECORD_SCHEMA",
    "PHYSICAL_EVIDENCE_PROOF_CLASSES",
    "SIMULATED_EVIDENCE_PROOF_CLASSES",
    "SO101_JOINT_UNITS",
    "build_sim2claw_movement_record",
    "classify_evidence_domain",
    "classify_posture_tag",
    "compute_record_sha256",
    "extract_release_trace",
    "is_physical_calibration_eligible",
    "movement_record_from_bench_run",
    "movement_record_from_pendant_receipt",
    "summarize_movement_record",
    "summarize_release_settling",
    "verify_movement_record_integrity",
    "write_movement_record",
]
