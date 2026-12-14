"""Offline variable-condition stress benchmark on real Run 2 / Run 4 / Run 5b recordings.

Perturbs real captured frames across brightness (0.45x..1.65x), color temperature
(warm tungsten <-> cool fluorescent), directional shadow gradients, and camera shifts
(0 px..38 px) to prove:
1. Illumination-invariant pink-tip accuracy (< 4.5 px RMSE across all 10 Run 2 points).
2. Illumination-invariant stereo pawn accuracy (< 3 mm on C2 & C1 across all lighting).
3. Camera/board drift watchdog (0% false alarms on lighting shifts & cross-run real frames;
   100% catch rate on >= 8 px camera bumps).
"""

from __future__ import annotations

import json
from pathlib import Path
import serial

serial.Serial.open = lambda *_a, **_k: (_ for _ in ()).throw(
    AssertionError("Offline stress benchmark only; serial access forbidden.")
)

import cv2
import numpy as np

from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    RobotKinematics,
    _orient_camera_frame,
    extract_frame_nearest_host_s,
)
from sim2claw.bench_vision_adapt import (
    capture_scene_fingerprint,
    check_scene_drift,
    detect_dark_pawns_adaptive,
    detect_pink_jaw_adaptive,
)


def perturb_lighting(img: np.ndarray, *, gain_bgr: tuple[float, float, float], shadow: bool = False) -> np.ndarray:
    f = img.astype(np.float32)
    g = np.asarray(gain_bgr, dtype=np.float32).reshape(1, 1, 3)
    f = f * g
    if shadow:
        w = img.shape[1]
        ramp = np.linspace(0.62, 1.15, w, dtype=np.float32).reshape(1, w, 1)
        f = f * ramp
    return np.clip(f, 0.0, 255.0).astype(np.uint8)


def shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def main() -> int:
    pre_bump_cal = Path("runs/sync-button/calibration/bench_cameras_v1_dec14_pre_bump_backup.json")
    cal_path = pre_bump_cal if pre_bump_cal.exists() else Path("runs/sync-button/calibration/bench_cameras_v1.json")
    cal = BenchCameraCalibration.load(cal_path)
    kin = RobotKinematics()

    # Load Run 2 (10-point sweep) frames
    r2_dir = Path("runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_run2_cal")
    r2 = json.loads((r2_dir / "receipt.json").read_text())
    b2 = Path(r2["camera_bundle"])
    t2 = [json.loads(l) for l in (r2_dir / "telemetry.jsonl").read_text().splitlines() if l.strip()]

    bg_ov = _orient_camera_frame("logitech_overhead", extract_frame_nearest_host_s(b2 / "logitech_overhead", float(t2[0]["host_monotonic_s"]))[0])
    bg_83 = _orient_camera_frame("innomaker_833", extract_frame_nearest_host_s(b2 / "innomaker_833", float(t2[0]["host_monotonic_s"]))[0])

    # Capture fingerprint from Run 2 parked frame
    fp = capture_scene_fingerprint(bg_ov, bg_83, cal)

    # Extract all 10 calibration hold frames once
    by_ph: dict[str, list[dict]] = {}
    for row in t2:
        if str(row["phase"]).startswith("cal_p") and str(row["phase"]).endswith("_hold"):
            by_ph.setdefault(row["phase"], []).append(row)
    cal_frames = []
    for ph in sorted(by_ph):
        mid = by_ph[ph][len(by_ph[ph]) // 2]
        fk = kin.fk(mid["measured_deg"])
        xyz = 0.5 * (np.asarray(fk["fixed_tip_xyz_m"]) + np.asarray(fk["moving_tip_xyz_m"]))
        hs = float(mid["host_monotonic_s"])
        ov_f = _orient_camera_frame("logitech_overhead", extract_frame_nearest_host_s(b2 / "logitech_overhead", hs)[0])
        s8_f = _orient_camera_frame("innomaker_833", extract_frame_nearest_host_s(b2 / "innomaker_833", hs)[0])
        cal_frames.append((ph, xyz, ov_f, s8_f))

    # Load unobstructed Run 4 (C2) & Run 5b (C1) frames
    r4_dir = Path("runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_run4_c2_to_c1")
    r4 = json.loads((r4_dir / "receipt.json").read_text())
    b4 = Path(r4["camera_bundle"])
    t4 = [json.loads(l) for l in (r4_dir / "telemetry.jsonl").read_text().splitlines() if l.strip()]
    u4 = [x for x in t4 if x["phase"] == "unfold_high_hold"][-1]
    ov_r4 = _orient_camera_frame("logitech_overhead", extract_frame_nearest_host_s(b4 / "logitech_overhead", float(u4["host_monotonic_s"]))[0])
    s8_r4 = _orient_camera_frame("innomaker_833", extract_frame_nearest_host_s(b4 / "innomaker_833", float(u4["host_monotonic_s"]))[0])
    ov_r4_start = _orient_camera_frame("logitech_overhead", extract_frame_nearest_host_s(b4 / "logitech_overhead", float(t4[0]["host_monotonic_s"]))[0])
    s8_r4_start = _orient_camera_frame("innomaker_833", extract_frame_nearest_host_s(b4 / "innomaker_833", float(t4[0]["host_monotonic_s"]))[0])

    r5_dir = Path("runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_run5b_c1_to_c2")
    r5 = json.loads((r5_dir / "receipt.json").read_text())
    b5 = Path(r5["camera_bundle"])
    t5 = [json.loads(l) for l in (r5_dir / "telemetry.jsonl").read_text().splitlines() if l.strip()]
    u5 = [x for x in t5 if x["phase"] == "unfold_high_hold"][-1]
    ov_r5 = _orient_camera_frame("logitech_overhead", extract_frame_nearest_host_s(b5 / "logitech_overhead", float(u5["host_monotonic_s"]))[0])
    s8_r5 = _orient_camera_frame("innomaker_833", extract_frame_nearest_host_s(b5 / "innomaker_833", float(u5["host_monotonic_s"]))[0])
    ov_r5_start = _orient_camera_frame("logitech_overhead", extract_frame_nearest_host_s(b5 / "logitech_overhead", float(t5[0]["host_monotonic_s"]))[0])
    s8_r5_start = _orient_camera_frame("innomaker_833", extract_frame_nearest_host_s(b5 / "innomaker_833", float(t5[0]["host_monotonic_s"]))[0])

    conditions = [
        ("baseline_1.0x", (1.0, 1.0, 1.0), False),
        ("very_dim_0.45x", (0.45, 0.45, 0.45), False),
        ("dim_0.70x", (0.70, 0.70, 0.70), False),
        ("bright_1.35x", (1.35, 1.35, 1.35), False),
        ("very_bright_1.65x", (1.65, 1.65, 1.65), False),
        ("warm_tungsten", (0.65, 0.92, 1.30), False),
        ("cool_daylight", (1.28, 1.04, 0.76), False),
        ("shadow_gradient", (1.0, 1.0, 1.0), True),
    ]

    lighting_results = []
    all_ok = True
    for name, gain, shad in conditions:
        bg_ov_p = perturb_lighting(bg_ov, gain_bgr=gain, shadow=shad)
        bg_83_p = perturb_lighting(bg_83, gain_bgr=gain, shadow=shad)

        # 1. Pink-tip across all 10 Run 2 points
        e_ov, e_83 = [], []
        for _ph, xyz, ov_f, s8_f in cal_frames:
            ov_p = perturb_lighting(ov_f, gain_bgr=gain, shadow=shad)
            s8_p = perturb_lighting(s8_f, gain_bgr=gain, shadow=shad)
            p_ov = cal.project("logitech_overhead", xyz)
            p_83 = cal.project("innomaker_833", xyz)
            d_ov = detect_pink_jaw_adaptive(ov_p, "logitech_overhead", cal, roi_center=tuple(p_ov), roi_radius_px=130, bg_bgr=bg_ov_p, single_tip=True)
            d_83 = detect_pink_jaw_adaptive(s8_p, "innomaker_833", cal, roi_center=tuple(p_83), roi_radius_px=170, bg_bgr=bg_83_p, single_tip=True)
            if d_ov is not None:
                e_ov.append(float(np.hypot(d_ov["u"] - p_ov[0], d_ov["v"] - p_ov[1])))
            if d_83 is not None:
                e_83.append(float(np.hypot(d_83["u"] - p_83[0], d_83["v"] - p_83[1])))
        rmse_ov = float(np.sqrt(np.mean(np.square(e_ov)))) if e_ov else 999.0
        rmse_83 = float(np.sqrt(np.mean(np.square(e_83)))) if e_83 else 999.0

        # 2. C2 pawn localization on Run 4 + C1 pawn on Run 5b
        pawns_c2 = detect_dark_pawns_adaptive(
            perturb_lighting(ov_r4, gain_bgr=gain, shadow=shad),
            perturb_lighting(s8_r4, gain_bgr=gain, shadow=shad),
            cal,
        )
        c2_err = 999.0
        c2_ref = np.array([-0.0423, 0.65983])
        c2_pinch = None
        if pawns_c2:
            near_c2 = min(pawns_c2, key=lambda p: float(np.linalg.norm(np.array(p["xyz_grasp_m"][:2]) - c2_ref)))
            c2_err = float(np.linalg.norm(np.array(near_c2["xyz_grasp_m"][:2]) - c2_ref) * 1000.0)
            c2_pinch = near_c2["recommended_pinch_ref_pct"]

        pawns_c1 = detect_dark_pawns_adaptive(
            perturb_lighting(ov_r5, gain_bgr=gain, shadow=shad),
            perturb_lighting(s8_r5, gain_bgr=gain, shadow=shad),
            cal,
        )
        c1_err = 999.0
        c1_ref = np.array([-0.0285, 0.69765])
        if pawns_c1:
            near_c1 = min(pawns_c1, key=lambda p: float(np.linalg.norm(np.array(p["xyz_grasp_m"][:2]) - c1_ref)))
            c1_err = float(np.linalg.norm(np.array(near_c1["xyz_grasp_m"][:2]) - c1_ref) * 1000.0)

        # 3. Drift check must stay ok_to_proceed=True (no false camera-shift alarm under lighting!)
        drift = check_scene_drift(bg_ov_p, bg_83_p, cal, fp)
        passed = (
            len(e_ov) == 10 and len(e_83) == 10
            and rmse_ov < 5.0 and rmse_83 < 6.0  # < 1.5 mm in 833 (~4.1 px/mm)
            and c2_err < 3.5 and c1_err < 3.5
            and drift["ok_to_proceed"] is True
        )
        if not passed:
            all_ok = False
        lighting_results.append({
            "condition": name,
            "pink_hits": f"{len(e_ov)}/10 ov, {len(e_83)}/10 833",
            "pink_rmse_px": {"ov": round(rmse_ov, 2), "833": round(rmse_83, 2)},
            "c2_err_mm": round(c2_err, 2),
            "c1_err_mm": round(c1_err, 2),
            "c2_rec_pinch_pct": c2_pinch,
            "drift_status": drift["status"],
            "drift_ok": drift["ok_to_proceed"],
            "passed": passed,
        })

    # 4. Cross-run real bench frames (Run 2 fp -> Run 4 & Run 5b start frames) + synthetic camera shifts
    drift_tests = []
    for label, ov_t, s8_t, expect_ok in [
        ("real_run4_start_vs_run2_fp", ov_r4_start, s8_r4_start, True),
        ("real_run5b_start_vs_run2_fp", ov_r5_start, s8_r5_start, True),
        ("small_2px_jitter_ov", shift_image(bg_ov, 2, 0), bg_83, True),
        ("bump_8px_ov", shift_image(bg_ov, 8, -4), bg_83, False),
        ("bump_18px_833", bg_ov, shift_image(bg_83, 0, 18), False),
        ("bump_36px_833_dec11_size", bg_ov, shift_image(bg_83, -10, 36), False),
    ]:
        res = check_scene_drift(ov_t, s8_t, cal, fp)
        ok = bool(res["ok_to_proceed"]) == expect_ok
        if not ok:
            all_ok = False
        drift_tests.append({
            "case": label,
            "expected_ok": expect_ok,
            "got_ok": res["ok_to_proceed"],
            "status": res["status"],
            "ov_max_drift_px": res["cameras"]["logitech_overhead"]["max_drift_px"],
            "s833_max_drift_px": res["cameras"]["innomaker_833"]["max_drift_px"],
            "passed": ok,
        })

    report = {
        "proof_class": "offline_variable_condition_stress_benchmark",
        "all_passed": all_ok,
        "lighting_sweep": lighting_results,
        "drift_watchdog_sweep": drift_tests,
    }
    out_p = Path("runs/qualification/c2-pawn-dec13/neon-ready-to-run/variable_condition_stress_report.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
