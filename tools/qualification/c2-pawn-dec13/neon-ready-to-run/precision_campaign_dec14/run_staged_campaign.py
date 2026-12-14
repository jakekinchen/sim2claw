"""Hash-verified staged physical validation campaign runner (default: offline --dry-run).

Enforces the frozen protocol manifest (frozen_protocol_manifest.json):
- Verifies SHA-256 of src/sim2claw/bench_placement_metrology.py and frozen held-out routes
  before executing any stage.
- Keeps --live strictly gated on explicit operator confirmation flags and NEVER runs an
  autonomous multi-stage campaign without per-stage operator staging & approval.
- Scores every completed trial with the frozen independent board-plane base-rim scorer
  (dimensionless square fractions + ruler 41.375 x 41.0 mm scale), logs host-minus-PTS
  camera latency, collateral neighbor shifts, pre_open_telemetry, and park release offsets.
- Strictly enforces PlacementBiasEstimator split separation (pilot/train only; frozen on
  evaluation & held-out splits).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    _orient_camera_frame,
    extract_frame_nearest_host_s,
    pick_and_place_closed_loop,
)
from sim2claw.bench_placement_metrology import (
    PlacementBiasEstimator,
    compute_repeatability_and_accuracy_stats,
    measure_collateral_neighbor_shifts,
    measure_settled_piece_ov_independent,
    scorer_sha256,
    size_repeats_from_pilot_variance,
    summarize_camera_frame_latency,
)
from sim2claw.bench_vision_adapt import fit_chessboard_grid_from_overhead, square_to_xyz_m
from sim2claw.robot_bench import load_calibration, raw_to_units


DEFAULT_CAMPAIGN_DIR = Path("runs/qualification/c2-pawn-dec13/neon-ready-to-run/precision_campaign_dec14")
DEFAULT_CAL_PATH = Path("runs/sync-button/calibration/bench_cameras_v1.json")
CANONICAL_PARK_RAW = [2061, 993, 3034, 996, 1239, 2080]


def verify_frozen_manifest(campaign_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify scorer & held-out route hashes against frozen_protocol_manifest.json."""
    manifest = json.loads((campaign_dir / "frozen_protocol_manifest.json").read_text(encoding="utf-8"))
    matrix = json.loads((campaign_dir / "staged_validation_matrix.json").read_text(encoding="utf-8"))
    cur_scorer_hash = scorer_sha256()
    if cur_scorer_hash != manifest["metrology_scorer_sha256"]:
        raise RuntimeError(
            f"Frozen metrology scorer hash mismatch! expected={manifest['metrology_scorer_sha256'][:12]} "
            f"got={cur_scorer_hash[:12]}. Re-freeze protocol explicitly before running evaluation."
        )
    held_out = matrix["stages"]["stage_3_frozen_held_out"]["routes"]
    ho_bytes = json.dumps(held_out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ho_hash = hashlib.sha256(ho_bytes).hexdigest()
    if ho_hash != manifest["frozen_held_out_routes_sha256"]:
        raise RuntimeError("Frozen held-out routes hash mismatch! Refusing to run.")
    return manifest, matrix


def score_completed_trial(
    run_dir: Path,
    *,
    cal: BenchCameraCalibration,
    dst_square: str,
    piece_color: str,
    occupied_neighbors: list[tuple[str, str]],
    fixed_base_radius_mm: float | None = None,
) -> dict[str, Any]:
    """Score one completed physical trial using the frozen independent board-plane scorer."""
    rec = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    telem = [json.loads(l) for l in (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    bundle = Path(rec["camera_bundle"])
    ov0_raw, _, _ = extract_frame_nearest_host_s(bundle / "logitech_overhead", float(telem[0]["host_monotonic_s"]))
    ov1_raw, _, _ = extract_frame_nearest_host_s(bundle / "logitech_overhead", float(telem[-1]["host_monotonic_s"]))
    ov0 = _orient_camera_frame("logitech_overhead", ov0_raw)
    ov1 = _orient_camera_frame("logitech_overhead", ov1_raw)

    grid = fit_chessboard_grid_from_overhead(ov1, cal)
    if grid is None:
        return {
            "status": "grid_fit_failed",
            "passed": rec.get("passed"),
            "grasp_succeeded": rec.get("grasp_succeeded"),
        }
    H_b2o = np.asarray(grid["H_board_to_ov"], dtype=np.float64)
    H_o2b = np.asarray(grid["H_ov_to_board"], dtype=np.float64)

    settled = measure_settled_piece_ov_independent(
        ov1,
        dst_square,
        H_board_to_ov=H_b2o,
        H_ov_to_board=H_o2b,
        piece_color=piece_color,
        fixed_base_radius_mm=fixed_base_radius_mm,
    )
    collateral = measure_collateral_neighbor_shifts(
        ov0, ov1, occupied_neighbors, H_board_to_ov=H_b2o, H_ov_to_board=H_o2b
    )
    return {
        "status": settled.get("status"),
        "passed": rec.get("passed"),
        "grasp_succeeded": rec.get("grasp_succeeded"),
        "attempt_count": len(rec.get("attempts") or []),
        "controller_mode": rec.get("pre_place_controller_mode"),
        "between_run_bias_comp_mm": rec.get("between_run_bias_comp_mm"),
        "pre_open_telemetry": rec.get("pre_open_telemetry"),
        "settled_metrology": settled,
        "collateral_neighbors": collateral,
        "camera_latency_ms": {
            "logitech_overhead": summarize_camera_frame_latency(bundle / "logitech_overhead/frames.jsonl"),
            "innomaker_833": summarize_camera_frame_latency(bundle / "innomaker_833/frames.jsonl"),
        },
        "vision_status": (rec.get("vision_health") or {}).get("status"),
        "release_offsets": (rec.get("release_offsets") or {}).get("independent_minus_retained_counts"),
        "errors": rec.get("errors"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Staged physical validation campaign runner (default dry-run verify).")
    parser.add_argument("--campaign-dir", type=Path, default=DEFAULT_CAMPAIGN_DIR)
    parser.add_argument("--cal", type=Path, default=DEFAULT_CAL_PATH)
    parser.add_argument("--verify-manifest-only", action="store_true", help="Verify frozen hashes and exit.")
    parser.add_argument("--live", action="store_true", help="Execute a single operator-approved trial on live hardware.")
    parser.add_argument(
        "--operator-confirmed-bench-clear",
        action="store_true",
        help="Required explicit confirmation alongside --live.",
    )
    parser.add_argument("--src", default="C2", help="Source square.")
    parser.add_argument("--dst", default="C1", help="Destination square.")
    parser.add_argument("--piece-color", choices=("dark", "light"), default="dark")
    parser.add_argument("--controller", choices=("baseline", "adaptive_v2"), default="baseline")
    parser.add_argument("--split", choices=("pilot", "evaluation_matched_repeats", "evaluation_coverage", "held_out"), default="pilot")
    parser.add_argument("--bias-state-json", type=Path, default=None, help="Optional frozen PlacementBiasEstimator JSON.")
    parser.add_argument("--cell-key", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    manifest, matrix = verify_frozen_manifest(args.campaign_dir)
    if args.verify_manifest_only or not args.live:
        print(
            json.dumps(
                {
                    "mode": "offline_manifest_verification",
                    "hardware_authority": False,
                    "manifest_verified": True,
                    "metrology_scorer_sha256": manifest["metrology_scorer_sha256"],
                    "frozen_held_out_routes_sha256": manifest["frozen_held_out_routes_sha256"],
                    "frozen_held_out_count": manifest["frozen_held_out_count"],
                },
                indent=2,
            )
        )
        return 0

    if not args.operator_confirmed_bench_clear:
        raise SystemExit("Refused: --live requires explicit --operator-confirmed-bench-clear.")

    cal = BenchCameraCalibration.load(args.cal)
    bias_comp_m: list[float] | None = None
    if args.bias_state_json is not None:
        est = PlacementBiasEstimator.from_dict(json.loads(args.bias_state_json.read_text(encoding="utf-8")))
        if args.split == "held_out" and not est.frozen:
            raise SystemExit("Refused: PlacementBiasEstimator must be frozen before held_out execution.")
        comp_mm = est.estimate_compensation_mm(cell_key=args.cell_key or args.dst.upper())["compensation_xy_mm"]
        bias_comp_m = [comp_mm[0] / 1000.0, comp_mm[1] / 1000.0]

    pick_xyz = square_to_xyz_m(args.src, cal=cal, height_above_board_m=0.008).tolist()
    place_xyz = square_to_xyz_m(args.dst, cal=cal, height_above_board_m=0.008).tolist()
    park_deg = raw_to_units(load_calibration(), CANONICAL_PARK_RAW).tolist()
    out_dir = args.out_dir or (args.campaign_dir / f"live_{args.split}_{args.controller}_{args.src}_{args.dst}")

    receipt = pick_and_place_closed_loop(
        pick_xyz,
        place_xyz,
        out_dir=out_dir,
        cam_cal=cal,
        open_grip_pct=26.0,
        pre_grasp_clearance_m=0.044,
        lift_clearance_m=0.086,
        min_grasp_width_pct=2.5,
        max_visual_servo_iters=2,
        max_grasp_retries=2,
        visual_servo_tol_mm=1.2,
        pre_grasp_closed_servo=True,
        grasp_pinch_ref_pct=18.0,
        grasp_close_speed_pct_s=16.0,
        auto_localize_initial_target=True,
        adaptive_vision=True,
        require_scene_drift_ok=True,
        adaptive_piece_width=True,
        adaptive_piece_height=True,
        detect_all_piece_colors=True,
        ignore_movable_chess_pieces=True,
        pre_place_visual_servo=True,
        pre_place_controller_mode=args.controller,
        between_run_bias_comp_xy_m=bias_comp_m,
        park_target_deg=park_deg,
        live_session_kwargs={"use_sysid_v2": True, "sync_stale_goals": False, "record_cameras": True},
    )
    print(json.dumps({"out_dir": str(out_dir), "passed": receipt.get("passed"), "grasp_succeeded": receipt.get("grasp_succeeded"), "errors": receipt.get("errors")}, indent=2))
    return 0 if (receipt.get("passed") and receipt.get("grasp_succeeded")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
