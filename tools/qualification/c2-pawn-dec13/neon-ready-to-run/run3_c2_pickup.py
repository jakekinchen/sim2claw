"""Run 3: Closed-loop C2 pawn pickup -> C1 (or D1) with fresh Dec 14 calibration.

Default mode is ``--dry-run`` (100% serial-blocked offline rehearsal on a simulated
gateway with realistic stick-slip and synthetic live cameras). Pass ``--live`` ONLY
after explicit operator bench confirmation.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    pick_and_place_closed_loop,
    project_points,
)
from sim2claw.bench_vision_adapt import square_to_xyz_m
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, SO101PhysicalGateway
from sim2claw.robot_bench import RobotKinematics, load_calibration, raw_to_units
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

DEFAULT_CAL_PATH = Path("runs/sync-button/calibration/bench_cameras_v1.json")
# Fresh Dec 14 verified board square coordinates (board_top_z_m = 0.82295 m, grasp Z = board + 8 mm = 0.83095 m)
SQUARE_TARGETS_M = {
    "C2": [-0.04166, 0.65816, 0.83095],
    "C1": [-0.02858, 0.69567, 0.83095],
    "D1": [0.00894, 0.68259, 0.83095],
}
C2_PICK_XYZ_M = SQUARE_TARGETS_M["C2"]
PLACE_TARGETS_M = SQUARE_TARGETS_M
POST_RUN2_REST_RAW = [2073, 992, 3029, 986, 1226, 2078]


def _run_offline_dry_run(
    cal: BenchCameraCalibration,
    pick_xyz_m: list[float],
    place_xyz_m: list[float],
    out_dir: Path,
    *,
    use_sysid_v2: bool,
) -> dict[str, Any]:
    import fcntl
    import serial
    import sys

    serial.Serial.open = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("Offline dry-run only; serial access is forbidden.")
    )
    orig_ioctl = fcntl.ioctl
    fcntl.ioctl = lambda *_a, **_k: 0

    tests_dir = str(Path(__file__).resolve().parents[4] / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_robot_bench import _FakeBus, _FakeFollower  # type: ignore[import-not-found]

    real_cal = load_calibration()
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=real_cal)
    bus = _FakeBus(POST_RUN2_REST_RAW, initial_goals_raw=POST_RUN2_REST_RAW)
    # Inject realistic +4 mm X / -4 mm Y FK bias to prove closed-jaw visual servo cancels it!
    fk_bias_m = np.array([0.004, -0.004, 0.0], dtype=np.float64)

    # Simulate physical wooden pawn catch (~13% grip = ~2176 raw) when jaws close after opening
    orig_sync_write = bus.sync_write
    state = {"was_open": False, "caught_once": False}

    def _dynamic_sync_write(register: str, values: Any, normalize: bool = True, num_retry: int = 0) -> None:
        if register == "Goal_Position" and isinstance(values, dict) and "gripper" in values:
            g_val = float(values["gripper"])
            if g_val > 20.0:
                state["was_open"] = True
                bus.grip_floor_raw = None
            elif g_val < 10.0 and state["was_open"] and not state["caught_once"]:
                state["caught_once"] = True
                state["was_open"] = False
                # Real C2 pawn width stalls jaw around ~13% grip
                jaw_lo = float(real_cal["gripper"]["range_min"])
                jaw_hi = float(real_cal["gripper"]["range_max"])
                bus.grip_floor_raw = int(round(jaw_lo + 0.13 * (jaw_hi - jaw_lo)))
        orig_sync_write(register, values, normalize=normalize, num_retry=num_retry)

    bus.sync_write = _dynamic_sync_write  # type: ignore[method-assign]
    now_s = [time.monotonic()]
    orig_sync_read = bus.sync_read

    def _timed_sync_read(*args: Any, **kwargs: Any) -> Any:
        now_s[0] += 0.001
        return orig_sync_read(*args, **kwargs)

    bus.sync_read = _timed_sync_read  # type: ignore[method-assign]

    def _clock() -> float:
        return now_s[0]

    def _sleep(dt: float) -> None:
        now_s[0] += max(0.0, dt)

    class _FakeLiveCapture:
        def __init__(self, _root: Path, _gw: Any, notify: Any) -> None:
            self.path = out_dir / "fake_live_bundle"
            self.notify = notify
            self.stop_event = threading.Event()
            for cam in ("logitech_overhead", "innomaker_833", "innomaker_312"):
                (self.path / cam).mkdir(parents=True, exist_ok=True)
            self.thread = threading.Thread(target=self._run, daemon=True)

        def _render_live(self, _host_s: float, *, include_jaw: bool = True, include_held_pawn: bool = False) -> None:
            q_meas = raw_to_units(
                real_cal,
                [bus.raw[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")],
            )
            fk = kin.fk(q_meas)
            mid = 0.5 * (np.asarray(fk["fixed_tip_xyz_m"]) + np.asarray(fk["moving_tip_xyz_m"])) + fk_bias_m
            fk_ref = kin.fk(q_meas[:5].tolist() + [18.0])
            ref_mid = 0.5 * (np.asarray(fk_ref["fixed_tip_xyz_m"]) + np.asarray(fk_ref["moving_tip_xyz_m"])) + fk_bias_m
            # Inject an extra -5 mm X / -3 mm Y in-jaw pawn slip during carry/pre-place!
            pawn_slip_m = np.array([-0.005, -0.003, -0.009], dtype=np.float64)
            stamp = time.monotonic() + 1.0
            for cam in ("logitech_overhead", "innomaker_833"):
                img = np.full((1080, 1920, 3), 25, dtype=np.uint8)
                # Static reddish distractor in 833 to prove bg_bgr subtraction filters it out
                if cam == "innomaker_833":
                    cv2.circle(img, (1919 - 1205, 1079 - 634), 16, (40, 45, 95), -1)
                if include_jaw:
                    uv = project_points(cal.projections[cam], mid)
                    bgr = (120, 45, 220)
                    if cam == "innomaker_833":
                        pt = (int(round(1919 - uv[0])), int(round(1079 - (uv[1] - 12))))
                    else:
                        pt = (int(round(uv[0])), int(round(uv[1] - 12)))
                    if 20 <= pt[0] < 1900 and 20 <= pt[1] < 1060:
                        cv2.circle(img, pt, 12, bgr, -1)
                if include_held_pawn and cam == "innomaker_833":
                    # Draw dark hanging pawn silhouette whose bottom rim sits at pawn_base_xyz!
                    pawn_base_xyz = np.array([ref_mid[0], ref_mid[1], mid[2]], dtype=np.float64) + pawn_slip_m
                    uv_base = project_points(cal.projections[cam], pawn_base_xyz)
                    # Oriented frame has u_orient = 1919 - u_raw, v_orient = 1079 - v_raw ->
                    # bottom of pawn in oriented frame (v_bot = uv_base[1]) corresponds to top in raw frame!
                    u_raw = int(round(1919 - uv_base[0]))
                    v_raw_bot = int(round(1079 - uv_base[1]))
                    if 40 <= u_raw < 1880 and 40 <= v_raw_bot < 1040:
                        # Rectangle spanning v_orient in [uv_base[1]-50, uv_base[1]] -> v_raw in [v_raw_bot, v_raw_bot+50]
                        cv2.rectangle(img, (u_raw - 16, v_raw_bot), (u_raw + 16, min(1070, v_raw_bot + 50)), (6, 6, 8), -1)
                cv2.imwrite(str(self.path / cam / "latest.jpg"), img)
                (self.path / cam / "latest.json").write_text(
                    json.dumps({"frame": 10, "host_monotonic_s": stamp}), encoding="utf-8"
                )

        def _run(self) -> None:
            self._render_live(time.monotonic(), include_jaw=False)
            self.notify("recording", "fake recording", str(self.path))
            while not self.stop_event.is_set():
                time.sleep(0.01)
            self.notify("idle", "done", str(self.path))

        def sample(self, host_s: float, row: Any) -> None:
            ph = str(row.get("phase", "")) if isinstance(row, dict) else ""
            if "pre_place" in ph:
                self._render_live(host_s, include_jaw=True, include_held_pawn=True)
            elif "servo_settle" in ph or "pre_grasp" in ph:
                self._render_live(host_s, include_jaw=True, include_held_pawn=False)

        def stop(self, _reason: str | None = None) -> None:
            self.stop_event.set()

    def _make_gw() -> SO101PhysicalGateway:
        return SO101PhysicalGateway(
            GatewayIdentity("digital", "/dev/fake", "digital", RECALIBRATED_FOLLOWER_PROFILE),
            device_factory=lambda _id: (DigitalLeader(), _FakeFollower(bus)),
            configure_devices=False,
            require_initial_follower_torque_off=True,
            exclusive_bus=True,
            verify_arm_goal_readback=True,
            clock=_clock,
            sleep=_sleep,
        )

    def _passive(_port: str) -> dict[str, Any]:
        return {
            "retained_goal_raw": list(bus.goals.values()),
            "raw": [bus.raw[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")],
            "torque": [bus.torque[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")],
            "all_six_torque_off": all(v == 0 for v in bus.torque.values()),
        }

    @contextmanager
    def _fake_excl(_root: Path):
        yield

    try:
        return pick_and_place_closed_loop(
            pick_xyz_m,
            place_xyz_m,
            out_dir=out_dir,
            cam_cal=cal,
            target_uv_by_cam=None,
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
            adaptive_vision=True,
            require_scene_drift_ok=False,
            adaptive_piece_width=True,
            adaptive_piece_height=True,
            detect_all_piece_colors=True,
            ignore_movable_chess_pieces=True,
            pre_place_visual_servo=True,
            live_session_kwargs={
                "use_sysid_v2": use_sysid_v2,
                "sync_stale_goals": False,
                "record_cameras": True,
                "gateway_factory": _make_gw,
                "endpoint_fn": lambda: ("/dev/fake", RECALIBRATED_FOLLOWER_PROFILE),
                "passive_fn": _passive,
                "capture_factory": _FakeLiveCapture,
                "exclusive_ctx": _fake_excl,
                "calibration": real_cal,
            },
        )
    finally:
        fcntl.ioctl = orig_ioctl


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 3: Closed-loop C2 pawn pickup -> C1/D1.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Offline serial-blocked rehearsal (default).")
    mode.add_argument("--live", action="store_true", help="Execute live on real SO-101 hardware.")
    parser.add_argument("--pick", default="C2", help="Source chess square A1..H8 (default: C2).")
    parser.add_argument("--place", default="C1", help="Destination chess square A1..H8 (default: C1).")
    parser.add_argument("--cal", type=Path, default=DEFAULT_CAL_PATH)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-sysid-v2", action="store_true", help="Disable SysIDv2 gravity feedforward.")
    parser.add_argument("--no-drift-gate", action="store_true", help="Warn instead of blocking on camera drift.")
    parser.add_argument(
        "--controller",
        choices=("baseline", "adaptive_v2"),
        default="baseline",
        help="Pre-place controller mode (default: unchanged baseline).",
    )
    parser.add_argument(
        "--canonical-park",
        action="store_true",
        help="Anchor park_rest to canonical towel-rest pose to prevent multi-run creep.",
    )
    parser.add_argument(
        "--bias-comp-mm",
        type=float,
        nargs=2,
        default=None,
        metavar=("DX_MM", "DY_MM"),
        help="Optional external frozen between-run bias compensation (dx_mm, dy_mm), clamped <= 4 mm.",
    )
    parser.add_argument(
        "--sync-stale-goals",
        action="store_true",
        help="Explicit one-shot volatile goal sync after manual refold to rest.",
    )
    args = parser.parse_args()

    cal = BenchCameraCalibration.load(args.cal)
    pick_xyz = square_to_xyz_m(args.pick, board_top_z_m=cal.board_top_z_m, cal=cal).tolist()
    place_xyz = square_to_xyz_m(args.place, board_top_z_m=cal.board_top_z_m, cal=cal).tolist()
    use_sysid_v2 = not args.no_sysid_v2

    if args.live:
        out_dir = args.out_dir or Path(
            f"runs/qualification/c2-pawn-dec13/neon-ready-to-run/live_{args.pick.lower()}_to_{args.place.lower()}"
        )
        bias_comp_m = (
            [float(args.bias_comp_mm[0]) / 1000.0, float(args.bias_comp_mm[1]) / 1000.0]
            if args.bias_comp_mm is not None
            else None
        )
        park_deg = (
            raw_to_units(load_calibration(), [2061, 993, 3034, 996, 1239, 2080]).tolist()
            if args.canonical_park
            else None
        )
        receipt = pick_and_place_closed_loop(
            pick_xyz,
            place_xyz,
            out_dir=out_dir,
            cam_cal=cal,
            target_uv_by_cam=None,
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
            require_scene_drift_ok=not args.no_drift_gate,
            adaptive_piece_width=True,
            adaptive_piece_height=True,
            detect_all_piece_colors=True,
            ignore_movable_chess_pieces=True,
            pre_place_visual_servo=True,
            pre_place_controller_mode=str(args.controller),
            between_run_bias_comp_xy_m=bias_comp_m,
            park_target_deg=park_deg,
            live_session_kwargs={
                "use_sysid_v2": use_sysid_v2,
                "sync_stale_goals": bool(args.sync_stale_goals),
                "record_cameras": True,
            },
        )
    else:
        out_dir = args.out_dir or Path(
            f"runs/qualification/c2-pawn-dec13/neon-ready-to-run/dryrun_{args.pick.lower()}_to_{args.place.lower()}"
        )
        receipt = _run_offline_dry_run(cal, pick_xyz, place_xyz, out_dir, use_sysid_v2=use_sysid_v2)

    summary = {
        "mode": "live" if args.live else "offline_dry_run",
        "out_dir": str(out_dir),
        "pick": args.pick.upper(),
        "place": args.place.upper(),
        "vision_health": receipt.get("vision_health"),
        "use_sysid_v2": receipt.get("use_sysid_v2"),
        "passed": receipt.get("passed"),
        "grasp_succeeded": receipt.get("grasp_succeeded"),
        "attempts": receipt.get("attempts"),
        "servo_events": receipt.get("servo_events"),
        "park_hold": receipt.get("park_hold"),
        "park_goal_alignment": receipt.get("park_goal_alignment"),
        "release_issue": receipt.get("release_issue"),
        "release_offsets": receipt.get("release_offsets"),
        "errors": receipt.get("errors"),
        "tracking_summary": receipt.get("tracking_summary"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if (receipt.get("passed") and receipt.get("grasp_succeeded")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
