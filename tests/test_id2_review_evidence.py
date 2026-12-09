"""Offline tests for the three ID2 independent-review evidence gates and dry runs."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from sim2claw import cli
from sim2claw.id2_review_evidence import (
    BLOCKING_REVIEW_ID,
    ELBOW_PARK_RAW,
    FORCE_GAUGE_INPUT_SCHEMA,
    FW39_INPUT_SCHEMA,
    PARK_RAW_COUNTS,
    SIDE_VIEW_INPUT_SCHEMA,
    _write_synthetic_force_gauge_fixture,
    _write_synthetic_fw39_fixture,
    _write_synthetic_side_view_fixture,
    analyze_fw39_servo_characterization,
    analyze_scaled_side_view,
    analyze_torque_off_force_gauge,
    evaluate_reopen_readiness,
    predicted_cad_holder_gap_mm,
    run_offline_dry_run,
)


class ID2ReviewEvidenceTests(unittest.TestCase):
    def test_gate1_scaled_side_view_passes_and_fails_closed_on_unresolved_cable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = _write_synthetic_side_view_fixture(root)
            receipt = analyze_scaled_side_view(spec_path, root / "out-pass")

            self.assertTrue(receipt["gate_passed"])
            self.assertEqual(receipt["status"], "pass")
            self.assertFalse(receipt["hardware_accessed"])
            self.assertFalse(receipt["physical_authority"])
            self.assertEqual(receipt["blocking_review_id"], BLOCKING_REVIEW_ID)
            self.assertAlmostEqual(receipt["holder_gap"]["measured_mm"], 25.25, places=2)
            self.assertTrue((root / "out-pass" / "review.jpg").is_file())
            self.assertTrue((root / "out-pass" / "scaled_side_view_receipt.json").is_file())

            # Mutate cable to unresolved pinch depth (reproducing Dec 5 side-833 gap).
            bad = json.loads(spec_path.read_text(encoding="utf-8"))
            bad["cables"][0]["routing_observed_through_gap"] = False
            bad["cables"][0]["inside_closing_plane"] = None
            bad_spec = root / "bad_side_view.json"
            bad_spec.write_text(json.dumps(bad), encoding="utf-8")

            bad_receipt = analyze_scaled_side_view(bad_spec, root / "out-fail")
            self.assertFalse(bad_receipt["gate_passed"])
            self.assertEqual(bad_receipt["status"], "incomplete_blocked")
            self.assertIn("all_cables_depth_resolved", bad_receipt["blockers"])
            self.assertIn("all_cables_clear_of_pinch_zone", bad_receipt["blockers"])

    def test_gate2_force_gauge_enforces_bidirectional_torque_off_and_no_motion_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = _write_synthetic_force_gauge_fixture(root)
            receipt = analyze_torque_off_force_gauge(spec_path, root / "out-pass")

            self.assertTrue(receipt["gate_passed"])
            self.assertEqual(receipt["status"], "pass")
            self.assertEqual(receipt["valid_directions"], ["extend_negative", "fold_positive"])
            self.assertGreater(receipt["summary"]["conservative_breakaway_lower_bound_nm"], 0.25)
            for trial in receipt["trials"]:
                self.assertEqual(trial["outcome"], "breakaway_measured")
                self.assertTrue(trial["checks"]["all_samples_torque_off"])
                self.assertTrue(trial["checks"]["side_camera_brackets_encoders"])
                self.assertEqual(trial["coast_after_hands_clear_counts"]["elbow_flex"], 1)

            # Single-direction bundle must fail closed.
            one_dir = json.loads(spec_path.read_text(encoding="utf-8"))
            one_dir["trials"] = one_dir["trials"][:1]
            one_dir_path = root / "one_dir.json"
            one_dir_path.write_text(json.dumps(one_dir), encoding="utf-8")
            one_receipt = analyze_torque_off_force_gauge(one_dir_path, root / "out-one")
            self.assertFalse(one_receipt["gate_passed"])
            self.assertIn("bidirectional_directions_covered", one_receipt["blockers"])
            self.assertEqual(one_receipt["missing_directions"], ["extend_negative"])

            # Powered sample (torque bit = 1) must fail closed.
            enc_file = root / "encoders_fold_positive.jsonl"
            rows = [json.loads(line) for line in enc_file.read_text().splitlines() if line.strip()]
            rows[3]["torque"] = [0, 1, 0, 0, 0, 0]
            rows[3]["all_six_torque_off"] = False
            enc_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            powered_receipt = analyze_torque_off_force_gauge(spec_path, root / "out-powered")
            self.assertFalse(powered_receipt["gate_passed"])
            self.assertIn("all_samples_torque_off", powered_receipt["trials"][0]["blockers"])

            # Stationary non-zero force trace must be classified lower_bound_only_no_motion.
            enc_nomotion = root / "encoders_nomotion.jsonl"
            nm_rows = [
                {
                    "host_monotonic_s": round(1000.0 + k * 0.1, 4),
                    "raw": list(PARK_RAW_COUNTS),
                    "torque": [0, 0, 0, 0, 0, 0],
                    "all_six_torque_off": True,
                    "register_writes_sent": 0,
                }
                for k in range(30)
            ]
            enc_nomotion.write_text("\n".join(json.dumps(r) for r in nm_rows) + "\n", encoding="utf-8")
            nm_spec = json.loads(spec_path.read_text(encoding="utf-8"))
            nm_spec["trials"][0]["encoder_log_path"] = enc_nomotion.name
            nm_spec["trials"] = nm_spec["trials"][:1]
            nm_spec["required_directions"] = ["fold_positive"]
            nm_path = root / "nomotion.json"
            nm_path.write_text(json.dumps(nm_spec), encoding="utf-8")
            nm_receipt = analyze_torque_off_force_gauge(nm_path, root / "out-nm")
            self.assertEqual(nm_receipt["trials"][0]["outcome"], "lower_bound_only_no_motion")
            self.assertFalse(nm_receipt["trials"][0]["breakaway"]["observed"])
            self.assertGreater(
                nm_receipt["trials"][0]["breakaway"]["static_hold_lower_bound_torque_nm"], 0.3
            )

    def test_gate3_fw39_rejects_open_phase_and_passes_loaded_and_synthesis_never_approves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g1 = _write_synthetic_side_view_fixture(root)
            g2 = _write_synthetic_force_gauge_fixture(root)
            g3_open = _write_synthetic_fw39_fixture(root, phase_connected_under_load=False)
            g3_loaded = _write_synthetic_fw39_fixture(root, phase_connected_under_load=True)

            r_open = analyze_fw39_servo_characterization(g3_open, root / "g3-open")
            self.assertFalse(r_open["gate_passed"])
            self.assertIn("motor_phase_connected_under_load", r_open["blockers"])

            r_loaded = analyze_fw39_servo_characterization(g3_loaded, root / "g3-loaded")
            self.assertTrue(r_loaded["gate_passed"])
            self.assertTrue(r_loaded["summary"]["cap_reset_on_supply_interruption"])
            self.assertLess(r_loaded["summary"]["max_peak_torque_nm"], 0.2)

            r1 = analyze_scaled_side_view(g1, root / "g1")
            r2 = analyze_torque_off_force_gauge(g2, root / "g2")
            self.assertTrue(r1["gate_passed"] and r2["gate_passed"])

            # Cross-gate synthesis on fixtures must NOT mark ready_for_independent_physical_review.
            syn = evaluate_reopen_readiness(
                root / "g1/scaled_side_view_receipt.json",
                root / "g2/force_gauge_receipt.json",
                root / "g3-loaded/fw39_bench_receipt.json",
                root / "syn-fixture",
            )
            self.assertFalse(syn["approved"])
            self.assertFalse(syn["physical_authority"])
            self.assertFalse(syn["ready_for_independent_physical_review"])
            self.assertTrue(syn["checks"]["stimulus_peak_below_passive_bound_with_margin"])
            self.assertEqual(syn["blockers"], ["all_three_gates_have_physical_proof_class"])

            # When all three receipts carry physical_* proof_class and margin holds, packet is ready
            # for independent review (still approved=False, physical_authority=False!).
            for rel, pclass in (
                ("g1/scaled_side_view_receipt.json", "physical_read_only_camera_geometry"),
                ("g2/force_gauge_receipt.json", "physical_torque_off_force_gauge"),
                ("g3-loaded/fw39_bench_receipt.json", "physical_isolated_bench_characterization"),
            ):
                p = root / rel
                data = json.loads(p.read_text(encoding="utf-8"))
                data["proof_class"] = pclass
                p.write_text(json.dumps(data), encoding="utf-8")

            syn_phys = evaluate_reopen_readiness(
                root / "g1/scaled_side_view_receipt.json",
                root / "g2/force_gauge_receipt.json",
                root / "g3-loaded/fw39_bench_receipt.json",
                root / "syn-phys",
            )
            self.assertTrue(syn_phys["ready_for_independent_physical_review"])
            self.assertFalse(syn_phys["approved"])
            self.assertFalse(syn_phys["physical_authority"])

    def test_cli_dry_run_end_to_end_and_cad_gap_helper(self) -> None:
        nom, (lo, hi) = predicted_cad_holder_gap_mm(ELBOW_PARK_RAW)
        self.assertAlmostEqual(nom, 25.34, places=2)
        self.assertLess(lo, nom)
        self.assertGreater(hi, nom)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dryrun"
            stdout_buf = io.StringIO()
            with mock.patch("sys.stdout", stdout_buf):
                rc = cli.main(["id2-review", "dry-run", "--output", str(out_dir)])
            self.assertEqual(rc, 0)
            summary = json.loads(stdout_buf.getvalue())
            self.assertEqual(summary["status"], "pass")
            self.assertFalse(summary["hardware_accessed"])
            self.assertFalse(summary["physical_authority"])
            self.assertFalse(summary["approved"])
            self.assertTrue(summary["synthetic_dry_runs"]["gate_1_side_view_pass"])
            self.assertTrue(summary["synthetic_dry_runs"]["gate_2_force_gauge_pass"])
            self.assertTrue(summary["synthetic_dry_runs"]["gate_3_open_phase_refused_fail_closed"])
            self.assertTrue(summary["synthetic_dry_runs"]["gate_3_loaded_pass"])
            self.assertTrue(summary["synthetic_dry_runs"]["cross_gate_refuses_non_physical_reopen"])
            self.assertTrue((out_dir / "dry_run_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
