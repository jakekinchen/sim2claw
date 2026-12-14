"""Synthetic releases only. No devices, historical files or model dependencies."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.audit_release_history import RUNS, audit, summarize


def fixture():
    def sample(i, elbow):
        return {"read_completed": 10 + i / 32, "raw": [2, 9, elbow, 7, 4, 2], "torque": [0] * 6}

    return {
        "proof_class": "fixture",
        "passed": True,
        "trace": {"release": {
            "before": sample(-1, 2984),
            "release_call_started": 10,
            "after": [sample(i, 2984 if i <= 25 else 3050) for i in range(1, 41)],
            "errors": [],
        }},
        "after": {
            "proof_class": "fixture_post", "raw": [2, 9, 3050, 7, 4, 2],
            "retained_goal_raw": [2, 9, 2979, 7, 4, 2],
        },
    }


class ReleaseHistoryTests(unittest.TestCase):
    def test_delayed_change_despite_original_pass(self):
        result = summarize(fixture())
        self.assertTrue(result["original_passed"])
        self.assertEqual(result["zero_torque_masks"], 40)
        self.assertEqual(result["changes"]["elbow_flex"]["first_change_bracket_ms"], [781.25, 812.5])
        self.assertEqual(result["read_window_ms"], [31.25, 1250])
        self.assertEqual(result["max_gap_ms"], 62.5)  # includes the pre-release baseline
        self.assertEqual(result["peak_abs_counts"][2], 66)
        self.assertEqual(result["post_minus_goal_counts"][2], 71)
        self.assertIsNone(result["goal_change_since_start_counts"])

    def test_bench_transient_and_missing_post(self):
        release = fixture()["trace"]["release"]
        release["after"] = release["after"][:4]
        release["after"][0]["raw"][2] -= 9
        del release["after"][1]["torque"]
        result = summarize({"release": release, "proof_class": "bench_fixture"})
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["zero_torque_masks"], 3)
        self.assertEqual(result["peak_abs_counts"][2], 9)
        self.assertEqual(result["changes"]["elbow_flex"]["range_counts"], [-9, 0])
        self.assertTrue(result["exceeded_six_counts"])
        self.assertEqual(result["last_minus_pre_counts"][2], 0)
        self.assertIsNone(result["post_minus_goal_counts"])
        self.assertEqual(result["changes"]["elbow_flex"]["first_change_bracket_ms"], [-31.25, 31.25])

    def test_missing_and_invalid_clocks(self):
        data = fixture()
        rows = data["trace"]["release"]["after"]
        del rows[3]["read_completed"]
        self.assertEqual(summarize(data)["status"], "missing_clock")
        rows[3]["read_completed"] = rows[2]["read_completed"]
        with self.assertRaisesRegex(ValueError, "chronology"):
            summarize(data)

    def test_missing_observation_is_not_zero_travel(self):
        data = fixture()
        del data["trace"]["release"]["after"][15]["raw"]
        result = summarize(data)
        self.assertEqual(result["status"], "missing_release_observations")
        self.assertNotIn("peak_abs_counts", result)

    def test_missing_sources_stay_missing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            path = root / RUNS / "reversal-boundary/trial-9/receipt.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(fixture()))
            sessions = audit(root)["sessions"]
            self.assertEqual(len(sessions), 14)
            self.assertEqual(sessions["dec11-bench"]["status"], "missing_receipt")
            self.assertEqual(sessions["trial-9"]["proof_class"], "fixture")
            self.assertEqual(sessions["trial-9"]["post_read_proof_class"], "fixture_post")
