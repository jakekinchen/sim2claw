"""Targeted offline regressions for tools/pinch_score.py.

Covers:
- Rate denominators (zero-denominator null safety, unpaired/missing/light-valid/wrist-rejected separation)
- True opposite proposed correction vs inside-deadband opposite vector (no proposed correction) vs false/missed decisions
- Rejection accounting across mixed valid/rejected/light-invalid/missing triplets
- Withheld D2 holdout enforcement and axis isolation
- Uncertainty intervals (per-observation error_interval_mm, per-trial and median dim_minus_bright_interval_mm)
- Example placeholder plan (docs/operations/pinch-trial.example.json) offline with no frames -> missing, not 0% error

Strictly offline: sockets and cameras are forbidden.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import socket
from pathlib import Path

import cv2
import numpy as np
import pytest

wc = pytest.importorskip("gyroid.vision.wrist_capture", reason="requires sibling Gyroid/src on PYTHONPATH")
from tools import pinch_capture as cap
from tools import pinch_score as ps


def _load_sibling_test_helpers():
    helper_path = Path(__file__).with_name("test_pinch_trial.py")
    spec = importlib.util.spec_from_file_location("_pinch_trial_helpers", helper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tpt = _load_sibling_test_helpers()


EXAMPLE_PLAN = Path(__file__).resolve().parents[1] / "docs" / "operations" / "pinch-trial.example.json"


@pytest.fixture(autouse=True)
def _forbid_sockets_and_cameras(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked_net(*args, **kwargs):
        raise AssertionError(f"Offline test forbade socket/network call: {args!r}")

    def _blocked_cam(*args, **kwargs):
        raise AssertionError("Offline test forbade camera access")

    monkeypatch.setattr(socket, "socket", _blocked_net)
    monkeypatch.setattr(socket, "create_connection", _blocked_net)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked_net)
    monkeypatch.setattr(cv2, "VideoCapture", _blocked_cam)


# ---------------------------------------------------------------------------
# 1. Rate denominators & zero-denominator null safety
# ---------------------------------------------------------------------------


def test_rate_and_empty_error_rates_and_empty_summarize_return_null_not_zero() -> None:
    assert ps.rate(0, 0) == {"count": 0, "total": 0, "fraction": None}
    assert ps.rate(2, 5) == {"count": 2, "total": 5, "fraction": pytest.approx(0.4)}

    empty_rates = ps.error_rates([])
    assert empty_rates == {
        "wrong_decision": {"count": 0, "total": 0, "fraction": None},
        "wrong_direction": {"count": 0, "total": 0, "fraction": None},
        "wrong_correction_direction": {"count": 0, "total": 0, "fraction": None},
        "direction_unresolved": 0,
        "correction_direction_unresolved": 0,
    }

    empty_summary = ps.summarize([])
    assert empty_summary["planned"] == 0
    assert empty_summary["paired"] == 0
    assert empty_summary["unpaired"] == {"count": 0, "total": 0, "fraction": None}
    assert empty_summary["missing"] == {"count": 0, "total": 0, "fraction": None}
    assert empty_summary["rejections"] == {}
    assert "median_dim_minus_bright_error_mm" not in empty_summary
    assert "median_dim_minus_bright_interval_mm" not in empty_summary
    for phase in cap.PHASES:
        assert empty_summary[phase]["captured"] == 0
        assert empty_summary[phase]["light_valid"] == 0
        assert empty_summary[phase]["wrist_rejected"] == {"count": 0, "total": 0, "fraction": None}
        for method in ("wrist", "fk_minus_pawn", "fk_minus_overhead"):
            assert empty_summary[phase][method]["n"] == 0
            assert empty_summary[phase][method]["median_p90_mm"] is None
            assert empty_summary[phase][method]["rates"]["wrong_decision"]["fraction"] is None
            assert empty_summary[phase][method]["rates"]["wrong_direction"]["fraction"] is None
            assert empty_summary[phase][method]["rates"]["wrong_correction_direction"]["fraction"] is None


# ---------------------------------------------------------------------------
# 2. True opposite proposed correction vs no proposed correction
# ---------------------------------------------------------------------------


def test_error_rates_separates_true_opposite_correction_from_inside_deadband_and_false_or_missed() -> None:
    # A. Inside-deadband opposite vector: resolved opposite direction, but NO proposed correction.
    inside_opp = ps.compare([0.6, 0.0], [-0.6, 0.0], 0.2)
    assert inside_opp["decision"] == "inside"
    assert inside_opp["reference_decision"] == "inside"
    assert inside_opp["direction"] == "opposite"
    r_inside = ps.error_rates([inside_opp])
    assert r_inside["wrong_decision"] == {"count": 0, "total": 1, "fraction": 0.0}
    assert r_inside["wrong_direction"] == {"count": 1, "total": 1, "fraction": 1.0}
    assert r_inside["wrong_correction_direction"] == {"count": 0, "total": 0, "fraction": None}
    assert r_inside["direction_unresolved"] == 0
    assert r_inside["correction_direction_unresolved"] == 0

    # B. True opposite proposed correction: BOTH estimate and reference outside 1.5 mm and opposite.
    true_opp = ps.compare([2.5, 0.0], [-2.5, 0.0], 0.4)
    assert true_opp["decision"] == "outside"
    assert true_opp["reference_decision"] == "outside"
    assert true_opp["direction"] == "opposite"
    r_true_opp = ps.error_rates([true_opp])
    assert r_true_opp["wrong_decision"] == {"count": 0, "total": 1, "fraction": 0.0}
    assert r_true_opp["wrong_direction"] == {"count": 1, "total": 1, "fraction": 1.0}
    assert r_true_opp["wrong_correction_direction"] == {"count": 1, "total": 1, "fraction": 1.0}

    # C. Good proposed correction: both outside and same half-plane.
    good_corr = ps.compare([2.4, 0.2], [2.6, 0.1], 0.4)
    assert good_corr["decision"] == "outside"
    assert good_corr["reference_decision"] == "outside"
    assert good_corr["direction"] == "same_half_plane"

    # D. False proposed correction (estimate outside, reference inside, opposite vector):
    #    counted in wrong_decision & wrong_direction, NOT in wrong_correction_direction (reference is inside).
    false_corr = ps.compare([2.2, 0.0], [-0.8, 0.0], 0.4)
    assert false_corr["decision"] == "outside"
    assert false_corr["reference_decision"] == "inside"
    assert false_corr["direction"] == "opposite"

    # E. Missed correction (estimate inside, reference outside, same direction):
    missed_corr = ps.compare([0.5, 0.0], [2.5, 0.0], 0.4)
    assert missed_corr["decision"] == "inside"
    assert missed_corr["reference_decision"] == "outside"
    assert missed_corr["direction"] == "same_half_plane"

    # F. Both outside deadband, but orthogonal / unresolved direction within reference bound:
    unresolved_outside = ps.compare([2.5, 0.0], [0.1, 2.5], 0.4)
    assert unresolved_outside["decision"] == "outside"
    assert unresolved_outside["reference_decision"] == "outside"
    assert unresolved_outside["direction"] == "uncertain"

    # G. Reference straddling 1.5 mm -> reference_decision == "uncertain" (excluded from resolved decisions/outside).
    ambig_ref = ps.compare([2.5, 0.0], [1.5, 0.0], 0.4)
    assert ambig_ref["reference_decision"] == "uncertain"
    assert ambig_ref["direction"] == "same_half_plane"

    combined = ps.error_rates([
        inside_opp,
        true_opp,
        good_corr,
        false_corr,
        missed_corr,
        unresolved_outside,
        ambig_ref,
    ])
    # Resolved decisions: 6 (all except ambig_ref); wrong decisions: 2 (false_corr, missed_corr)
    assert combined["wrong_decision"] == {"count": 2, "total": 6, "fraction": pytest.approx(2 / 6)}
    # Resolved directions: 6 (all except unresolved_outside); opposite: 3 (inside_opp, true_opp, false_corr)
    assert combined["wrong_direction"] == {"count": 3, "total": 6, "fraction": pytest.approx(3 / 6)}
    # Both outside: 3 (true_opp, good_corr, unresolved_outside); with resolved direction: 2 (true_opp, good_corr); opposite: 1 (true_opp)
    assert combined["wrong_correction_direction"] == {"count": 1, "total": 2, "fraction": pytest.approx(0.5)}
    assert combined["direction_unresolved"] == 1
    assert combined["correction_direction_unresolved"] == 1


# ---------------------------------------------------------------------------
# 3. Rejection denominators, withheld D2, and uncertainty intervals end-to-end
# ---------------------------------------------------------------------------


def test_rejection_denominators_and_uncertainty_intervals_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig, truth = tpt._make_rig(tmp_path, ("F1", "D2"), jaw_bound=0.4, pawn_bound=0.3)
    combined_bound = rig["jaw_bound_mm"] + rig["pawn_bound_mm"]  # 0.7 mm

    trials = [
        {"id": "f1_ok_1", "session": "s1", "square": "F1", "approach": "forward"},
        {"id": "f1_ok_2", "session": "s1", "square": "F1", "approach": "forward"},
        {"id": "f1_wrist_rej", "session": "s1", "square": "F1", "approach": "forward"},
        {"id": "f1_bad_light", "session": "s1", "square": "F1", "approach": "forward"},
        {"id": "d2_missing", "session": "s1", "square": "D2", "approach": "forward"},
    ]
    plan_path, plan_sha = tpt._write_plan(
        tmp_path,
        trials,
        rig,
        holdout={"session": ["later"], "square": ["D2"], "approach": ["reverse"]},
    )

    # Write 4 captures (leave d2_missing absent on disk -> "missing evidence")
    tpt._write_trial_capture(
        tmp_path, trials[0], rig, truth, plan_sha256=plan_sha, marker_start=500, jaw_rel_mm=(2.5, 0.0, 48.0), t0=1000.0
    )
    tpt._write_trial_capture(
        tmp_path, trials[1], rig, truth, plan_sha256=plan_sha, marker_start=600, jaw_rel_mm=(2.5, 0.0, 48.0), t0=2000.0
    )
    tpt._write_trial_capture(
        tmp_path, trials[2], rig, truth, plan_sha256=plan_sha, marker_start=700, jaw_rel_mm=(2.5, 0.0, 48.0), t0=3000.0
    )
    tpt._write_trial_capture(
        tmp_path,
        trials[3],
        rig,
        truth,
        plan_sha256=plan_sha,
        marker_start=800,
        phase_lumas={"bright1": 150, "dim": 150, "bright2": 150},
        jaw_rel_mm=(2.5, 0.0, 48.0),
        t0=4000.0,
    )

    # Phase call sequence across the 4 captured trials (3 phases each = 12 calls):
    # - f1_ok_1 (calls 1..3): bright1 err=0.3, dim err=0.9, bright2 err=0.3 -> delta = +0.6 mm
    # - f1_ok_2 (calls 4..6): bright1 err=0.2, dim err=1.2, bright2 err=0.2 -> delta = +1.0 mm
    # - f1_wrist_rej (calls 7..9): dim (call 8) rejected with ["low_head_cnr"], bright1/bright2 valid
    # - f1_bad_light (calls 10..12): dim fails light_ok (luma=150), bright1/bright2 valid
    call = [0]

    def _est(poses, cal=None):
        call[0] += 1
        idx = call[0]
        if idx in (1, 3):
            return tpt._make_est(df=2.8, dr=0.0, uncertainty_mm=0.5)  # radial err = 0.3
        if idx == 2:
            return tpt._make_est(df=3.4, dr=0.0, uncertainty_mm=0.5)  # radial err = 0.9
        if idx in (4, 6):
            return tpt._make_est(df=2.7, dr=0.0, uncertainty_mm=0.5)  # radial err = 0.2
        if idx == 5:
            return tpt._make_est(df=3.7, dr=0.0, uncertainty_mm=0.5)  # radial err = 1.2
        if idx == 8:
            return tpt._make_est(ok=False, pawn_detected=False, reasons=["low_head_cnr"])
        return tpt._make_est(df=2.5, dr=0.0, uncertainty_mm=0.5)

    tpt._patch_scoring_deps(monkeypatch, truth, est_fn=_est)
    result = ps.score(plan_path)
    json.dumps(result, allow_nan=False)

    # Coverage & rejection denominators
    ov = result["overall"]
    assert ov["planned"] == 5
    assert ov["paired"] == 2
    assert ov["unpaired"] == {"count": 3, "total": 5, "fraction": pytest.approx(0.6)}
    assert ov["missing"] == {"count": 1, "total": 5, "fraction": pytest.approx(0.2)}
    assert ov["rejections"] == {"wrist rejected": 1, "wrong lighting": 1, "missing evidence": 1}

    # Dim phase: 4 captured (d2_missing excluded), 3 light-valid (f1_bad_light excluded),
    # 1 wrist rejected out of 3 light-valid (includes f1_wrist_rej!) -> 1/3.
    dim_stats = ov["dim"]
    assert dim_stats["captured"] == 4
    assert dim_stats["light_valid"] == 3
    assert dim_stats["wrist_available"] == 2
    assert dim_stats["wrist_rejected"] == {"count": 1, "total": 3, "fraction": pytest.approx(1 / 3)}
    assert dim_stats["wrist_rejections"] == {"low_head_cnr": 1}
    assert dim_stats["wrist"]["n"] == 2  # only paired trials contribute to accuracy

    # Bright1 phase: 4 captured, 4 light-valid, 0 wrist rejected -> 0/4.
    assert ov["bright1"]["light_valid"] == 4
    assert ov["bright1"]["wrist_rejected"] == {"count": 0, "total": 4, "fraction": 0.0}

    # Per-observation uncertainty interval (lower clamped at 0 when radial < bound)
    t0_b1 = result["trials"][0]["phases"]["bright1"]["wrist"]
    assert t0_b1["radial_error_mm"] == pytest.approx(0.3)
    assert t0_b1["error_interval_mm"] == pytest.approx([0.0, 0.3 + combined_bound])

    t0_dim = result["trials"][0]["phases"]["dim"]["wrist"]
    assert t0_dim["radial_error_mm"] == pytest.approx(0.9)
    assert t0_dim["error_interval_mm"] == pytest.approx([0.9 - combined_bound, 0.9 + combined_bound])

    # Per-trial and median dim_minus_bright uncertainty intervals (± 2 * combined_bound)
    assert result["trials"][0]["dim_minus_bright_error_mm"] == pytest.approx(0.6)
    assert result["trials"][0]["dim_minus_bright_interval_mm"] == pytest.approx(
        [0.6 - 2 * combined_bound, 0.6 + 2 * combined_bound]
    )
    assert result["trials"][1]["dim_minus_bright_error_mm"] == pytest.approx(1.0)
    assert result["trials"][1]["dim_minus_bright_interval_mm"] == pytest.approx(
        [1.0 - 2 * combined_bound, 1.0 + 2 * combined_bound]
    )
    assert ov["median_dim_minus_bright_error_mm"] == pytest.approx(0.8)
    assert ov["median_dim_minus_bright_interval_mm"] == pytest.approx(
        [0.8 - 2 * combined_bound, 0.8 + 2 * combined_bound]
    )

    # Withheld D2 isolation: development has ONLY F1 trials; held_out & by_axis.square.D2 carry d2_missing
    assert result["development"]["planned"] == 4
    assert result["development"]["paired"] == 2
    assert result["development"]["missing"] == {"count": 0, "total": 4, "fraction": 0.0}

    d2 = result["by_axis"]["square"]["D2"]
    assert d2["planned"] == 1
    assert d2["paired"] == 0
    assert d2["unpaired"] == {"count": 1, "total": 1, "fraction": 1.0}
    assert d2["missing"] == {"count": 1, "total": 1, "fraction": 1.0}
    assert "median_dim_minus_bright_error_mm" not in d2
    assert d2["dim"]["wrist"]["n"] == 0
    assert d2["dim"]["wrist"]["rates"]["wrong_decision"]["fraction"] is None
    assert d2["dim"]["wrist"]["rates"]["wrong_direction"]["fraction"] is None
    assert d2["dim"]["wrist"]["rates"]["wrong_correction_direction"]["fraction"] is None


def test_withheld_d2_reserved_even_when_zero_d2_trials_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig, truth = tpt._make_rig(tmp_path, ("F1",))
    trials = [{"id": "f1_only", "session": "s1", "square": "F1", "approach": "forward"}]

    # Omitting D2 from holdout.square MUST raise
    bad_plan, _ = tpt._write_plan(
        tmp_path, trials, rig, holdout={"session": [], "square": [], "approach": []}
    )
    with pytest.raises(ValueError, match="reserve D2"):
        ps.score(bad_plan)

    # Including D2 in holdout.square with 0 D2 trials still reports an explicit empty D2 bucket
    plan_path, plan_sha = tpt._write_plan(
        tmp_path, trials, rig, holdout={"session": ["later"], "square": ["D2"], "approach": ["reverse"]}
    )
    tpt._write_trial_capture(tmp_path, trials[0], rig, truth, plan_sha256=plan_sha, marker_start=500)
    tpt._patch_scoring_deps(monkeypatch, truth)

    res = ps.score(plan_path)
    assert res["development"]["paired"] == 1
    assert res["held_out"]["planned"] == 0
    assert res["by_axis"]["square"]["D2"]["planned"] == 0
    assert res["by_axis"]["square"]["D2"]["paired"] == 0
    assert res["by_axis"]["square"]["D2"]["unpaired"] == {"count": 0, "total": 0, "fraction": None}
    assert res["by_axis"]["square"]["D2"]["missing"] == {"count": 0, "total": 0, "fraction": None}


# ---------------------------------------------------------------------------
# 4. Example placeholder plan offline with no frames -> missing, not 0% error
# ---------------------------------------------------------------------------


def test_example_placeholder_plan_offline_reports_missing_not_zero_percent_error() -> None:
    assert EXAMPLE_PLAN.is_file()
    sha_before = hashlib.sha256(EXAMPLE_PLAN.read_bytes()).hexdigest()

    report = ps.score(EXAMPLE_PLAN)
    json.dumps(report, allow_nan=False)

    assert report["hardware_authority"] is False
    assert report["optical_latency_verified"] is False
    assert report["plan_sha256"] == sha_before

    ov = report["overall"]
    assert ov["planned"] == 6
    assert ov["paired"] == 0
    assert ov["unpaired"] == {"count": 6, "total": 6, "fraction": 1.0}
    assert ov["missing"] == {"count": 6, "total": 6, "fraction": 1.0}
    assert ov["rejections"] == {"missing evidence": 6}
    assert "median_dim_minus_bright_error_mm" not in ov
    assert "median_dim_minus_bright_interval_mm" not in ov

    assert report["development"]["planned"] == 1
    assert report["development"]["missing"] == {"count": 1, "total": 1, "fraction": 1.0}
    assert report["held_out"]["planned"] == 5
    assert report["held_out"]["missing"] == {"count": 5, "total": 5, "fraction": 1.0}
    assert report["by_axis"]["square"]["D2"]["planned"] == 3
    assert report["by_axis"]["square"]["D2"]["missing"] == {"count": 3, "total": 3, "fraction": 1.0}

    for bucket in (ov, report["development"], report["held_out"], report["by_axis"]["square"]["D2"]):
        for phase in cap.PHASES:
            assert bucket[phase]["captured"] == 0
            assert bucket[phase]["light_valid"] == 0
            assert bucket[phase]["wrist_rejected"] == {"count": 0, "total": 0, "fraction": None}
            for method in ("wrist", "fk_minus_pawn", "fk_minus_overhead"):
                m = bucket[phase][method]
                assert m["n"] == 0
                assert m["median_p90_mm"] is None
                assert m["mean_signed_mm"] is None
                # Must report null (unresolved/missing), NEVER 0.0 (0% error)!
                assert m["rates"]["wrong_decision"]["fraction"] is None
                assert m["rates"]["wrong_direction"]["fraction"] is None
                assert m["rates"]["wrong_correction_direction"]["fraction"] is None

    assert hashlib.sha256(EXAMPLE_PLAN.read_bytes()).hexdigest() == sha_before
