"""Offline post-processor for Run 2 (10-point calibration sweep): fit & validate C2 vision.

Usage (after Run 2 finishes):
    ~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B \
      runs/qualification/c2-pawn-dec13/neon-ready-to-run/fit_and_check_cal.py \
      --run-dir runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_run2_cal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import serial

serial.Serial.open = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Offline post-processing only."))

import numpy as np

from sim2claw.bench_closed_loop import (
    _orient_camera_frame,
    detect_dark_pawns_epipolar,
    extract_frame_nearest_host_s,
    fit_bench_calibration_from_run,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit fresh BenchCameraCalibration from Run 2 and check C2 detection.")
    parser.add_argument("--run-dir", required=True, help="Completed Run 2 directory containing receipt.json & telemetry.jsonl")
    parser.add_argument("--promote-to", default=None, help="Optional destination path to save promoted calibration JSON")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cand_path = run_dir / "bench_cameras_v2_candidate.json"
    cal = fit_bench_calibration_from_run(run_dir, save_path=cand_path)

    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    bundle = Path(receipt["camera_bundle"])
    telem = [json.loads(line) for line in (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    unfold_rows = [r for r in telem if str(r["phase"]).startswith("unfold_high")]
    ref_row = unfold_rows[len(unfold_rows) // 2] if unfold_rows else telem[0]
    hs = float(ref_row["host_monotonic_s"])

    ov_raw, _, _ = extract_frame_nearest_host_s(bundle / "logitech_overhead", hs)
    s833_raw, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_833", hs)
    pawns = []
    diagnostics = []
    if ov_raw is not None and s833_raw is not None:
        ov = _orient_camera_frame("logitech_overhead", ov_raw)
        s833 = _orient_camera_frame("innomaker_833", s833_raw)
        pawns = detect_dark_pawns_epipolar(ov, s833, cal, diagnostics=diagnostics)

    gates = {
        "num_points_ok": cal.num_points >= 8,
        "loo_3d_rmse_ok": cal.loo_3d_rmse_mm < 2.5,
        "reproj_ov_ok": cal.reproj_rmse_px.get("logitech_overhead", 999.0) < 2.5,
        "reproj_833_ok": cal.reproj_rmse_px.get("innomaker_833", 999.0) < 2.5,
        "pawns_detected": len(pawns) >= 1,
    }
    report = {
        "proof_class": "offline_calibration_fit_from_recorded_sweep",
        "candidate_path": str(cand_path),
        "num_points": cal.num_points,
        "loo_3d_rmse_mm": round(cal.loo_3d_rmse_mm, 3),
        "reproj_rmse_px": {k: round(float(v), 3) for k, v in cal.reproj_rmse_px.items()},
        "board_top_z_m": round(cal.board_top_z_m, 5),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "detected_pawns": pawns,
        "detector_diagnostics": diagnostics,
    }
    out_report = run_dir / "calibration_check.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.promote_to and report["all_gates_passed"]:
        cal.save(Path(args.promote_to))
        print("Promoted calibration to", args.promote_to)
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
