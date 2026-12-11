"""Tests for matched sim-to-real pawn benchmark and controlled physical A/B protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim2claw.action_harness import ProofClass, is_valid_sha256
from sim2claw.action_harness.benchmark import (
    DEFAULT_PHASE8_RECEIPT,
    DEFAULT_WORKSPACE_PAIRS,
    PAWN_BENCHMARK_CONFIG_SCHEMA,
    PAWN_BENCHMARK_REPORT_SCHEMA,
    PHYSICAL_AB_PROTOCOL_SCHEMA,
    PawnBenchmarkConfig,
    build_controlled_physical_ab_protocol,
    run_matched_pawn_benchmark,
    summarize_numeric,
    wilson_ci_95,
)
from sim2claw.physical_gateway import GATEWAY_SCHEMA
from sim2claw.robot_bench import DEFAULT_SYSID_V2_MODEL


def test_pawn_benchmark_config_determinism_and_roundtrip() -> None:
    cfg1 = PawnBenchmarkConfig()
    cfg2 = PawnBenchmarkConfig.from_json(cfg1.to_json())
    assert cfg1.schema == PAWN_BENCHMARK_CONFIG_SCHEMA
    assert cfg1.sha256 == cfg2.sha256
    assert is_valid_sha256(cfg1.sha256)
    assert cfg1.n_sim_per_lane == 12
    sched = cfg1.build_task_requests()
    assert len(sched) == 12
    # Anchored on phase8 coordinates
    assert sched[0][1].pick_pose_hint_m[:2] == pytest.approx((-0.03249, 0.69608))
    assert sched[0][1].place_pose_target_m[:2] == pytest.approx((-0.03200, 0.65600))


def test_wilson_ci_and_numeric_summary() -> None:
    empty = wilson_ci_95(0, 0)
    assert empty["rate"] is None and empty["ci95_low"] is None

    half = wilson_ci_95(6, 12)
    assert half["rate"] == pytest.approx(0.5, abs=1e-4)
    assert 0.20 < half["ci95_low"] < 0.30
    assert 0.70 < half["ci95_high"] < 0.80

    perfect = wilson_ci_95(10, 10)
    assert perfect["rate"] == 1.0
    assert 0.70 < perfect["ci95_low"] < 0.75
    assert perfect["ci95_high"] == 1.0

    stats = summarize_numeric([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["n"] == 5
    assert stats["mean"] == 3.0
    assert stats["median"] == 3.0
    assert stats["iqr"] == 2.0


def test_run_matched_pawn_benchmark_segregates_proof_classes(tmp_path: Path) -> None:
    if not DEFAULT_SYSID_V2_MODEL.is_file():
        pytest.skip("candidate_actuator_model.json not present on disk")

    compact_cfg = PawnBenchmarkConfig(
        benchmark_id="compact_unit_bench_v1",
        workspace_pairs=(DEFAULT_WORKSPACE_PAIRS[0],),
        seeds=(0,),
        max_grasp_retries=0,
    )
    report = run_matched_pawn_benchmark(
        compact_cfg,
        out_dir=tmp_path / "bench_out",
        include_replay_lane=DEFAULT_PHASE8_RECEIPT.is_file(),
    )
    assert report["schema"] == PAWN_BENCHMARK_REPORT_SCHEMA
    assert report["proof_classes_segregated"] is True
    assert report["physical_validated"] is False
    assert "DO NOT infer or prove physical robot transfer" in report["epistemic_notice"]
    assert len(report["limitations"]) >= 3

    lanes = report["lanes"]
    assert lanes["simulation_nominal"]["proof_class"] == ProofClass.SIMULATION_NOMINAL.value
    assert lanes["simulation_calibrated"]["proof_class"] == ProofClass.SIMULATION_CALIBRATED.value
    assert lanes["simulation_blind_plant_ab"]["proof_class"] == ProofClass.SIMULATION_BLIND_PLANT.value
    assert lanes["replay_real_recording"]["proof_class"] == ProofClass.REPLAY_REAL_RECORDING.value

    # No lane may ever claim physical validation.
    assert lanes["simulation_nominal"]["physical_validated"] is False
    assert lanes["simulation_calibrated"]["physical_validated"] is False
    assert lanes["simulation_blind_plant_ab"]["physical_validated"] is False
    assert lanes["replay_real_recording"]["physical_validated"] is False

    # Blind plant Arm B (SysID FF ON) improves tracking RMSE over Arm A (FF OFF) on same seed.
    paired = lanes["simulation_blind_plant_ab"]["paired_comparison_b_minus_a"]
    assert paired["n_pairs"] == 1
    assert paired["tracking_rmse_delta_deg"]["mean"] < 0.0

    # Artifact persisted on disk.
    saved = tmp_path / "bench_out" / "benchmark_report.json"
    assert saved.is_file()
    parsed = json.loads(saved.read_text(encoding="utf-8"))
    assert parsed["benchmark_config_sha256"] == compact_cfg.sha256


def test_controlled_physical_ab_protocol_schema_and_balance() -> None:
    p1 = build_controlled_physical_ab_protocol(randomization_seed=20261211)
    p2 = build_controlled_physical_ab_protocol(randomization_seed=20261211)

    assert p1["schema"] == PHYSICAL_AB_PROTOCOL_SCHEMA
    assert p1["protocol_sha256"] == p2["protocol_sha256"]
    assert is_valid_sha256(p1["protocol_sha256"])
    assert p1["executed"] is False
    assert p1["physical_validated"] is False
    assert p1["non_executed_command_templates"]["executed"] is False

    sample = p1["design"]["sample_size"]
    assert sample["marked_squares"] == 5
    assert sample["trials_per_arm"] == 10
    assert sample["total_physical_trials"] == 20

    # Verify exact AB/BA counterbalancing across the 2 blocks for every marked square.
    blocks = p1["randomized_block_schedule"]
    assert len(blocks) == 10
    a_count = sum(1 for b in blocks for t in b["trials"] if t["arm"] == "A_ff_off")
    b_count = sum(1 for b in blocks for t in b["trials"] if t["arm"] == "B_ff_on")
    assert a_count == 10 and b_count == 10
    for sq_id in {b["pair_id"] for b in blocks}:
        b0 = next(b for b in blocks if b["block"] == 0 and b["pair_id"] == sq_id)
        b1 = next(b for b in blocks if b["block"] == 1 and b["pair_id"] == sq_id)
        assert b0["arm_order"] == list(reversed(b1["arm_order"]))

    gw_req = p1["gateway_and_authorization_requirements"]
    assert gw_req["sole_physical_gateway_schema"] == GATEWAY_SCHEMA
    assert gw_req["simulation_certificates_rejected"] is True
    assert len(p1["safety_stop_rules"]) >= 3
    assert len(p1["operator_readiness_checklist"]) >= 4

    # Command templates route through SO101PhysicalBenchAdapter + ActionHarnessRunner + PhysicalExecutionAuthorization
    tpl = p1["non_executed_command_templates"]
    for key in ("treatment_a_template", "treatment_b_template"):
        assert "SO101PhysicalBenchAdapter" in tpl[key]
        assert "ActionHarnessRunner" in tpl[key]
        assert "PhysicalExecutionAuthorization" in tpl[key]

    # When calibrated workcell_path is supplied, workcell_sha256 is automatically populated (never null).
    wf_cal_wc = (
        Path(__file__).resolve().parents[2]
        / "world-forge"
        / "outputs"
        / "bundles"
        / "so101_pawn_bench_calibrated"
        / "workcell_description.json"
    )
    if wf_cal_wc.is_file():
        p_wc = build_controlled_physical_ab_protocol(
            randomization_seed=20261211, workcell_path=wf_cal_wc
        )
        assert is_valid_sha256(p_wc["pinned_calibrations"]["workcell_sha256"])
