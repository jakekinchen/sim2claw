"""Tests for unified world_forge.movement_record.v1 emission across Sim2Claw."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from sim2claw.movement_records import (
    MOVEMENT_RECORD_SCHEMA,
    build_sim2claw_movement_record,
    classify_evidence_domain,
    compute_record_sha256,
    is_physical_calibration_eligible,
    movement_record_from_bench_run,
    movement_record_from_pendant_receipt,
    summarize_movement_record,
    verify_movement_record_integrity,
    write_movement_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WORLD_FORGE_ROOT = REPO_ROOT.parent / "world-forge"


def test_pendant_executor_emits_companion_world_forge_movement_record(tmp_path: Path) -> None:
    # The retired pendant executor fixture is absent on the control-only branch.
    if not Path(__file__).with_name("test_pendant_executor.py").is_file():
        pytest.skip("Legacy pendant executor fixture removed in 6b55265f")
    from test_pendant_executor import _owned_drag, _until, _wait_terminal

    ex, gw, _camera, payload, _ = _owned_drag(tmp_path)
    q = payload["preview_start_joints_rad"]
    target = np.array(q)
    target[2] -= np.deg2rad(3.0)
    plan = ex._get_kinematics().plan_trajectory(
        start_joints_rad=q,
        target_joints_rad=target,
        speed_percent=25,
        position_jog=True,
    )
    assert plan["ok"]
    payload.pop("live_drag_armed")
    payload.update(
        target_joints_rad=target.tolist(),
        speed_percent=25,
        position_jog=True,
        plan_sha256=plan["plan_sha256"],
        motion_sha256=plan["motion_sha256"],
    )

    now, seq = 0.0, 0
    ex.clock = lambda: now
    ex.max_duration_s = 6.0

    def beat(intent: str = "move") -> None:
        nonlocal seq
        seq += 1
        ex.heartbeat(
            ex.session_id,
            payload["gesture_id"],
            seq,
            ex.snapshot()["ready_token"],
            jog_intent=intent,
        )

    def sleep(dt: float) -> None:
        nonlocal now
        now += dt
        if gw.sample_calls >= 15:
            ex.release()
            return
        beat()

    def sample(t: float) -> dict:
        gw.sample_calls += 1
        gw.current_phys = gw.leader.targets[-1].copy()
        return {"elapsed_s": t, "follower_actual_position_degrees": gw.current_phys.tolist()}

    ex.sleep = sleep
    gw.sample = sample
    ex.start_move(payload)
    beat()
    _until(lambda: ex.snapshot()["ready_token"])
    beat()
    final = _wait_terminal(ex)

    assert final["receipt_path"] is not None
    assert final["movement_record_path"] is not None
    mr_file = tmp_path / final["movement_record_path"]
    assert mr_file.is_file()

    record = json.loads(mr_file.read_text(encoding="utf-8"))
    assert record["schema"] == MOVEMENT_RECORD_SCHEMA
    assert record["physical_authority"] is False
    assert record["source_project"] == "sim2claw"
    assert record["record_sha256"] == compute_record_sha256(record)
    assert record["prediction"]["available"] is True
    assert record["prediction"]["causal_only"] is True
    assert record["error"]["sample_count"] == len(record["actual"]["q"])
    assert final["movement_record_summary"]["record_sha256"] == record["record_sha256"]

    # Cross-repo direct WorldForge validation if adjacent checkout exists
    if (WORLD_FORGE_ROOT / "src" / "world_forge" / "sysid" / "movement_record.py").is_file():
        sys.path.insert(0, str(WORLD_FORGE_ROOT / "src"))
        from world_forge.sysid.movement_record import (
            movement_record_to_trajectory,
            validate_movement_record,
        )

        validate_movement_record(record)
        traj = movement_record_to_trajectory(
            record,
            target_units={
                "shoulder_pan": "rad",
                "shoulder_lift": "rad",
                "elbow_flex": "rad",
                "wrist_flex": "rad",
                "wrist_roll": "rad",
                "gripper": "normalized_0_1",
            },
        )
        assert traj.n_aq == len(record["actual"]["q"]) + 1


def test_real_dec16_pendant_receipts_convert_to_world_forge_records(tmp_path: Path) -> None:
    receipts = sorted((REPO_ROOT / "runs" / "pendant-execute").glob("20261216*.json"))
    if not receipts:
        pytest.skip("No Dec 16 physical pendant receipts present locally")

    converted = []
    for rp in receipts:
        if rp.name.endswith(".movement_record.json"):
            continue
        data = json.loads(rp.read_text(encoding="utf-8"))
        rec = movement_record_from_pendant_receipt(data, receipt_path=rp)
        if rec is None:
            continue
        assert rec["schema"] == MOVEMENT_RECORD_SCHEMA
        assert rec["start"]["posture_tag"] == "folded_park"
        assert rec["actual"]["write_read_ordered"] is True
        assert rec["error"]["per_joint"]["elbow_flex"]["prediction"]["mae"] < 0.35
        out_path, sha = write_movement_record(tmp_path / f"{rp.stem}.movement_record.json", rec)
        assert out_path.is_file() and len(sha) == 64
        converted.append(rec)

    assert len(converted) == 4
    # Confirm unpowered release settling captured for the two substantial cantilevered releases
    settling_vals = [
        r["actual"]["release_summary"]["max_arm_settle_deg"]
        for r in converted
        if r["actual"]["release_summary"] is not None
    ]
    assert max(settling_vals) > 3.0


def test_real_dec10_bench_run_converts_to_world_forge_record() -> None:
    bench_dir = (
        WORLD_FORGE_ROOT
        / "outputs"
        / "raw_intake"
        / "physical_so101_bench"
        / "sysid_05_board_inspect_test_20261210T175322Z"
    )
    if not bench_dir.is_dir():
        pytest.skip("Dec 10 physical bench archive not present locally")
    rec = movement_record_from_bench_run(bench_dir)
    assert rec is not None
    assert rec["schema"] == MOVEMENT_RECORD_SCHEMA
    summary = summarize_movement_record(rec)
    assert summary["sample_count"] == 616
    assert summary["arm_mae_deg"] < 0.25
    assert summary["improvement_vs_command_mae_pct"] > 80.0
    assert summary["evidence_domain"] == "physical_measured"
    assert summary["physical_training_eligible"] is True


def test_gyroid_sleep_1439_parked_and_restart_preserve_full_parking_telemetry(tmp_path: Path) -> None:
    base = (Path.home() / "Documents/Codex/2026-12-16/Gyroid-Sleep-1439")
    if not (base / "parked" / "receipt.json").is_file():
        pytest.skip("Gyroid-Sleep-1439 paired recordings not present locally")

    expected = {
        "parked": (76, 47, 148, 115, 121),
        "restart": (77, 48, 150, 117, 121),
    }
    for tag, (n_trace, n_park_steps, n_hold, n_effort, n_rel_after) in expected.items():
        rp = base / tag / "receipt.json"
        raw = json.loads(rp.read_text(encoding="utf-8"))
        rec = movement_record_from_pendant_receipt(raw, receipt_path=rp)
        assert rec is not None
        assert rec["proof_class"] == "fake_gateway_move"
        assert rec["evidence_domain"] == "simulated_or_synthetic"
        assert rec["physical_training_eligible"] is False
        assert is_physical_calibration_eligible(rec) is False

        # Paired current_raw on park steps; strictly None on unmeasured outbound steps and unmeasured joints
        cur = rec["actual"]["current_raw"]
        assert isinstance(cur, list) and len(cur) == n_trace
        non_null = [c for c in cur if c is not None]
        assert len(non_null) == n_park_steps
        assert all(c["elbow_flex"] is not None for c in non_null)
        assert all(c["shoulder_pan"] is None and c["wrist_flex"] is None for c in non_null)

        # Complete hold_observations, effort_history, release_trace, and restart_evidence
        assert len(rec["actual"]["hold_observations"]) == n_hold
        eff = rec["actual"]["effort_history"]
        assert len(eff) == n_effort
        assert eff[0]["park_phase"] == "lowering"
        assert eff[-1]["park_phase"] == "settled"
        assert eff[-1]["velocity_raw"] == 0 and eff[-1]["moving"] == 0
        assert eff[-1]["current_raw"] in (1, 2) and eff[-1]["load_raw"] in (3, 4)

        rel_tr = rec["actual"]["release_trace"]
        assert rel_tr is not None and len(rel_tr["after"]) == n_rel_after
        assert all(row["torque"] == [0, 0, 0, 0, 0, 0] for row in rel_tr["after"])
        assert rec["actual"]["restart_evidence"]["stop_reason"] == "parked"
        assert rec["actual"]["restart_evidence"]["final_park_phase"] == "settled"

        out_p, _ = write_movement_record(tmp_path / f"{tag}.movement_record.json", rec)
        v = verify_movement_record_integrity(out_p, verify_source_file=True)
        assert v["ok"] is True and v["source_sha_matches"] is True


def test_missing_vs_zero_telemetry_and_fake_port_downgrade_and_integrity(tmp_path: Path) -> None:
    # 1. Missing vs genuine zero distinction in hold/effort telemetry
    synthetic_receipt = {
        "schema_version": "sim2claw.pendant_execute_receipt.v1",
        "proof_class": "fake_gateway_move",
        "session_id": "zero_vs_missing",
        "measured_start_degrees": [0.0, -100.0, 93.0, -90.0, -75.0, 0.5],
        "position_jog": True,
        "park_phase": "settled",
        "park_steps": 1,
        "final_state": "completed",
        "stop_reason": "parked",
        "trace": [
            {"t": 0.05, "command": [0.0, -100.0, 92.0, -90.0, -75.0, 0.5], "actual": [0.0, -100.0, 92.5, -90.0, -75.0, 0.5], "available_motor_current_raw": None},
            {"t": 0.15, "park_phase": "unloading", "command": [0.0, -100.0, 92.1, -90.0, -75.0, 0.5], "actual": [0.0, -100.0, 92.6, -90.0, -75.0, 0.5], "available_motor_current_raw": None},
        ],
        "hold_observations": [
            {"t": 0.10, "actual": [0.0, -100.0, 92.5, -90.0, -75.0, 0.5], "lifted": True, "available_motor_current_raw": None},
            {
                "t": 0.15,
                "actual": [0.0, -100.0, 92.6, -90.0, -75.0, 0.5],
                "lifted": True,
                "park_phase": "unloading",
                "goal_raw": 3048,
                "elbow": {
                    "joint": "elbow_flex",
                    "position_raw": 3051,
                    "current_raw": 0,  # genuine zero!
                    "load_raw": 0,  # genuine zero!
                    "velocity_raw": 0,  # genuine zero!
                    "moving": 0,
                    "status": 0,
                    "async_write_flag": 0,
                    # temperature_c intentionally omitted -> must stay None!
                },
            },
        ],
    }
    rp = tmp_path / "immutable_receipt.json"
    rp.write_text(json.dumps(synthetic_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rec = movement_record_from_pendant_receipt(synthetic_receipt, receipt_path=rp)
    assert rec is not None
    assert rec["actual"]["current_raw"][0] is None
    assert rec["actual"]["current_raw"][1]["elbow_flex"] == 0
    assert rec["actual"]["current_raw"][1]["shoulder_pan"] is None
    assert rec["actual"]["effort_history"][0]["current_raw"] == 0
    assert rec["actual"]["effort_history"][0]["load_raw"] == 0
    assert rec["actual"]["effort_history"][0]["temperature_c"] is None

    mr_path, _ = write_movement_record(tmp_path / "immutable_receipt.movement_record.json", rec)
    ok_check = verify_movement_record_integrity(mr_path, verify_source_file=True)
    assert ok_check["ok"] is True and ok_check["source_sha_matches"] is True

    # Simulate legacy post-hash circular rewrite -> detected without mutating anything
    rewritten = dict(synthetic_receipt, movement_record_path=str(mr_path), movement_record_summary={"a": 1})
    rp.write_text(json.dumps(rewritten, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bad_check = verify_movement_record_integrity(mr_path, verify_source_file=True)
    assert bad_check["ok"] is False
    assert bad_check["source_sha_matches"] is False
    assert bad_check["legacy_circular_rewrite_detected"] is True

    # 2. Fake port bench run stamped physical_robot_bench is downgraded to simulated
    fake_bench = tmp_path / "dryrun_fake_port"
    fake_bench.mkdir()
    (fake_bench / "receipt.json").write_text(
        json.dumps({
            "proof_class": "physical_robot_bench",
            "registration": {"follower_port": "/dev/fake"},
        }),
        encoding="utf-8",
    )
    rows = [
        {"host_monotonic_s": i * 0.05, "command_deg": [0.0] * 6, "measured_deg": [0.0] * 6}
        for i in range(4)
    ]
    (fake_bench / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    fake_rec = movement_record_from_bench_run(fake_bench)
    assert fake_rec is not None
    assert fake_rec["proof_class"] == "fake_gateway_bench"
    assert fake_rec["evidence_domain"] == "simulated_or_synthetic"
    assert fake_rec["physical_training_eligible"] is False
    assert classify_evidence_domain(fake_rec["proof_class"]) == "simulated_or_synthetic"
