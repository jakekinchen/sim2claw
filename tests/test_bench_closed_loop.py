"""Offline unit tests for calibrated 3-camera geometry, live visual servoing & in-run retry."""

from __future__ import annotations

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
    build_calibration_sweep_waypoints,
    fit_camera_projection,
    intersect_ray_with_z_plane,
    pick_and_place_closed_loop,
    project_points,
    triangulate_two_views,
)
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, SO101PhysicalGateway
from sim2claw.robot_bench import RobotKinematics, preview_plan, raw_to_units
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

from test_robot_bench import SAMPLE_CAL, _FakeBus, _FakeFollower


def _make_synthetic_camera_matrix(cam_pos: np.ndarray, look_at: np.ndarray, fx: float = 1100.0) -> np.ndarray:
    z_axis = look_at - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(z_axis, up))) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    t = -R @ cam_pos
    K = np.array([[fx, 0.0, 960.0], [0.0, fx, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K @ np.hstack([R, t.reshape(3, 1)])


def test_camera_projection_fit_triangulation_and_jacobian_round_trip(tmp_path: Path) -> None:
    P_ov = _make_synthetic_camera_matrix(
        np.array([0.02, 0.95, 1.40]), np.array([0.0, 0.68, 0.82]), fx=1150.0
    )
    P_83 = _make_synthetic_camera_matrix(
        np.array([-0.38, 0.55, 0.87]), np.array([0.0, 0.68, 0.84]), fx=1200.0
    )
    rng = np.random.default_rng(7)
    pts_3d = np.column_stack(
        [
            rng.uniform(-0.06, 0.05, size=12),
            rng.uniform(0.61, 0.73, size=12),
            rng.uniform(0.82, 0.93, size=12),
        ]
    )
    uv_ov = project_points(P_ov, pts_3d) + rng.normal(0.0, 0.6, size=(12, 2))
    uv_83 = project_points(P_83, pts_3d) + rng.normal(0.0, 0.6, size=(12, 2))

    fit_ov = fit_camera_projection(pts_3d, uv_ov)
    fit_83 = fit_camera_projection(pts_3d, uv_83)
    assert fit_ov["reproj_rmse_px"] < 1.5
    assert fit_83["reproj_rmse_px"] < 1.5

    cal = BenchCameraCalibration(
        projections={"logitech_overhead": fit_ov["P"], "innomaker_833": fit_83["P"]},
        board_top_z_m=0.815,
        reproj_rmse_px={"logitech_overhead": fit_ov["reproj_rmse_px"], "innomaker_833": fit_83["reproj_rmse_px"]},
        loo_3d_rmse_mm=0.35,
    )
    saved = cal.save(tmp_path / "bench_cameras_v1.json")
    loaded = BenchCameraCalibration.load(saved)

    test_pt = np.array([0.012, 0.684, 0.823])
    tri, rms_px = loaded.triangulate(project_points(P_ov, test_pt), project_points(P_83, test_pt))
    assert np.linalg.norm(tri - test_pt) * 1000.0 < 1.0
    assert rms_px < 1.5

    plane_pt = intersect_ray_with_z_plane(loaded.projections["logitech_overhead"], project_points(P_ov, test_pt), test_pt[2])
    assert np.linalg.norm(plane_pt - test_pt) * 1000.0 < 1.0

    # Residual Jacobian check: move +5 mm X, -4 mm Y
    true_delta = np.array([0.005, -0.004, 0.0])
    res_map = {
        "logitech_overhead": loaded.project("logitech_overhead", test_pt + true_delta) - loaded.project("logitech_overhead", test_pt),
        "innomaker_833": loaded.project("innomaker_833", test_pt + true_delta) - loaded.project("innomaker_833", test_pt),
    }
    est_delta = loaded.solve_3d_delta_from_uv_residuals(test_pt, res_map, fix_z=True)
    assert np.linalg.norm(est_delta - true_delta) * 1000.0 < 0.25


def test_calibration_sweep_waypoints_pass_offline_sync_route() -> None:
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=SAMPLE_CAL)
    q_rest = raw_to_units(SAMPLE_CAL, [2085, 960, 3040, 920, 1200, 2052]).tolist()
    waypoints, meta = build_calibration_sweep_waypoints(kin, q_rest)
    assert len(meta) == 10
    prev = preview_plan(q_rest, waypoints, calibration=SAMPLE_CAL)
    assert prev["ok"], prev["violations"]
    assert max(prev["max_excursion_deg"][:5]) < 176.0
    assert prev["min_table_clearance_mm"] > 20.0


def test_closed_loop_pick_and_place_visual_servo_and_miss_retry(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify mid-run visual trim cancels +7 mm bias AND empty-air miss triggers in-run retry."""
    import fcntl
    monkeypatch.setattr(fcntl, "ioctl", lambda *args, **kwargs: 0)
    kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE, calibration=SAMPLE_CAL)
    P_ov = _make_synthetic_camera_matrix(
        np.array([0.02, 0.96, 1.38]), np.array([0.0, 0.68, 0.82]), fx=1150.0
    )
    P_83 = _make_synthetic_camera_matrix(
        np.array([-0.40, 0.56, 0.87]), np.array([0.0, 0.68, 0.84]), fx=1200.0
    )
    cal = BenchCameraCalibration(
        projections={"logitech_overhead": P_ov, "innomaker_833": P_83},
        board_top_z_m=0.816,
        reproj_rmse_px={"logitech_overhead": 0.4, "innomaker_833": 0.4},
        loo_3d_rmse_mm=0.3,
    )

    # True pawn is at [0.008, 0.688, 0.824], while arm FK has an unmodeled +7 mm X / -5 mm Y shift!
    fk_bias_m = np.array([0.007, -0.005, 0.0])
    start_raw = [2085, 960, 3040, 920, 1200, 2052]
    bus = _FakeBus(start_raw)
    # Simulate empty-air miss on the first close (grip closes to 0%), then rigid pawn catch (~6.5%) on retry!
    close_calls = {"count": 0, "was_open": False}
    orig_sync_write = bus.sync_write

    def _dynamic_sync_write(register: str, values: Any, normalize: bool = True, num_retry: int = 0) -> None:
        if register == "Goal_Position" and isinstance(values, dict) and "gripper" in values:
            g_val = float(values["gripper"])
            if g_val > 20.0:
                close_calls["was_open"] = True
            elif g_val < 12.0 and close_calls["was_open"]:
                close_calls["count"] += 1
                close_calls["was_open"] = False
            # Attempt 1 misses (no floor), attempt 2 catches at ~6.5% (raw ~2119)
            bus.grip_floor_raw = 2119 if close_calls["count"] >= 2 else None
        orig_sync_write(register, values, normalize=normalize, num_retry=num_retry)

    bus.sync_write = _dynamic_sync_write  # type: ignore[method-assign]

    now_s = [time.monotonic()]
    def _clock() -> float:
        now_s[0] += 0.005
        return now_s[0]

    def _sleep(dt: float) -> None:
        now_s[0] += max(0.0, dt)

    class _FakeLiveCapture:
        def __init__(self, _root: Path, _gw: Any, notify: Any) -> None:
            self.path = tmp_path / "fake_live_bundle"
            self.notify = notify
            self.stop_event = threading.Event()
            self._lock = threading.Lock()
            for cam in ("logitech_overhead", "innomaker_833", "innomaker_312"):
                (self.path / cam).mkdir(parents=True, exist_ok=True)
            self.thread = threading.Thread(target=self._run, daemon=True)

        def _render_live(self, _host_s: float) -> None:
            with self._lock:
                q_meas = raw_to_units(
                    SAMPLE_CAL,
                    [bus.raw[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")],
                )
                fk = kin.fk(q_meas)
                fk_c2 = kin.fk(list(q_meas[:5]) + [2.0])
                fixed_cal_ref = (
                    0.5 * (np.asarray(fk_c2["fixed_tip_xyz_m"]) + np.asarray(fk_c2["moving_tip_xyz_m"]))
                    + fk_bias_m
                )
                open_mid = 0.5 * (np.asarray(fk["fixed_tip_xyz_m"]) + np.asarray(fk["moving_tip_xyz_m"])) + fk_bias_m
                stamp = time.monotonic() + 1.0
                for cam, P in (("logitech_overhead", P_ov), ("innomaker_833", P_83)):
                    img = np.full((1080, 1920, 3), 25, dtype=np.uint8)
                    # Model the real hardware observation geometry: overhead sees the single
                    # visible fixed jaw tip (at closed_2pct reference) while 833 sees open_mid.
                    uv = project_points(P, fixed_cal_ref if cam == "logitech_overhead" else open_mid)
                    bgr = (120, 45, 220)
                    if cam == "innomaker_833":
                        # Draw hanging tip whose bottom edge (after 180 deg rotation) lands at exact uv!
                        pt = (int(round(1919 - uv[0])), int(round(1079 - (uv[1] - 12))))
                    else:
                        pt = (int(round(uv[0])), int(round(uv[1] - 12)))
                    if 20 <= pt[0] < 1900 and 20 <= pt[1] < 1060:
                        cv2.circle(img, pt, 12, bgr, -1)
                    cv2.imwrite(str(self.path / cam / "latest.jpg"), img)
                    (self.path / cam / "latest.json").write_text(
                        json.dumps({"frame": 10, "host_monotonic_s": stamp}), encoding="utf-8"
                    )

        def _run(self) -> None:
            self._render_live(time.monotonic())
            self.notify("recording", "fake recording", str(self.path))
            while not self.stop_event.is_set():
                time.sleep(0.01)
            self.notify("idle", "done", str(self.path))

        def sample(self, host_s: float, row: Any) -> None:
            # Render live snapshots during servo_settle / pre_grasp phases (keeps test fast!)
            ph = str(row.get("phase", "")) if isinstance(row, dict) else ""
            if "servo_settle" in ph or "pre_grasp" in ph:
                self._render_live(host_s)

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
            "raw": [bus.raw[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")],
            "torque": [bus.torque[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")],
            "all_six_torque_off": all(v == 0 for v in bus.torque.values()),
        }

    @contextmanager
    def _fake_excl(_root: Path):
        yield

    out_dir = tmp_path / "closed_loop_run"
    receipt = pick_and_place_closed_loop(
        pick_xyz_m=[0.008, 0.688, 0.824],
        place_xyz_m=[-0.028, 0.688, 0.824],
        out_dir=out_dir,
        cam_cal=cal,
        max_visual_servo_iters=2,
        max_grasp_retries=2,
        live_session_kwargs={
            "use_sysid_v2": False,
            "record_cameras": True,
            "gateway_factory": _make_gw,
            "endpoint_fn": lambda: ("/dev/fake", RECALIBRATED_FOLLOWER_PROFILE),
            "passive_fn": _passive,
            "capture_factory": _FakeLiveCapture,
            "exclusive_ctx": _fake_excl,
            "calibration": SAMPLE_CAL,
        },
    )
    assert receipt["passed"], receipt["errors"]
    assert receipt["after_passive"]["all_six_torque_off"] is True
    # 1. Verify mid-action visual servo cancelled the injected +7mm X / -5mm Y bias!
    assert len(receipt["servo_events"]) >= 1
    expected_pick = np.array([0.008, 0.688, 0.824]) - fk_bias_m
    final_pick = np.asarray(receipt["final_pick_xyz_m"])
    assert np.linalg.norm((final_pick - expected_pick)[:2]) * 1000.0 < 2.2
    # 2. Verify empty-air miss on attempt 0 triggered automatic in-run retry & caught on attempt 1!
    assert receipt["grasp_succeeded"] is True
    assert len(receipt["attempts"]) == 2
    assert receipt["attempts"][0]["caught"] is False
    assert receipt["attempts"][1]["caught"] is True
