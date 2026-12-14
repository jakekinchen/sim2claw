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
import pytest

from sim2claw.bench_closed_loop import (
    BenchCameraCalibration,
    build_calibration_sweep_waypoints,
    detect_dark_pawns_epipolar,
    fit_camera_projection,
    intersect_ray_with_z_plane,
    pick_and_place_closed_loop,
    project_points,
    solve_pinch_ik,
    triangulate_two_views,
)
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, PhysicalGatewayError, SO101PhysicalGateway
from sim2claw.robot_bench import RobotKinematics, preview_plan, raw_to_units
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE

from test_robot_bench import SAMPLE_CAL, _FakeBus, _FakeFollower


class _BoundaryView:
    """Synthetic cameras with a workspace boundary through a pawn silhouette."""

    board_top_z_m = 0.8
    stereo_x = -0.05

    def project(self, cam, points):
        if cam == "logitech_overhead":
            return points[:, :2] * 1000 + [155, -520]
        return np.array([120., 160. - (points[2] - self.board_top_z_m) * 2000])

    def intersect_board(self, cam, uv, *, height_above_board_m):
        return np.array([*(uv - [155, -520]) / 1000, self.board_top_z_m + height_above_board_m])

    def triangulate(self, uv, side):
        return np.array([self.stereo_x, .64, .816]), 2.


def test_pawn_center_uses_full_components_and_ignores_horizontal_board_edge():
    overhead = np.full((240, 300, 3), 220, np.uint8)
    side = overhead.copy()
    overhead[80:161, 85:126] = 15
    side[90:161, 138:179] = 15  # center in search band, right edge outside
    side[165:174, :] = 15
    view = _BoundaryView()
    result, = detect_dark_pawns_epipolar(overhead, side, view)
    assert result["uv_overhead"] == [105., 120.]
    assert result["uv_833_meas"][0] == 158.
    assert result["area_ov"] > result["area_ov_in_workspace"] >= 450
    diag = []
    view.stereo_x = -.057
    assert not detect_dark_pawns_epipolar(overhead, side, view, diagnostics=diag)
    assert diag[0]["status"] == "outside_workspace"
    view.stereo_x = -.05
    side[90:161, 90:115] = 15  # ambiguous second pawn
    assert not detect_dark_pawns_epipolar(overhead, side, view)
    side[90:161, 90:115] = 220
    overhead[:, :] = 220
    overhead[80:161, 75:116] = 15  # partial support, center outside the workspace
    assert not detect_dark_pawns_epipolar(overhead, side, view)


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


def test_pinch_ik_refuses_unconverged_or_nonfinite_midpoint():
    class StalledSolver:
        def solve_ik(self, target, **kwargs):
            return {"ok": True, "q_deg": [0.] * 6}

        def fk(self, q):
            tip = [0., 0., self.height]
            return {"fixed_tip_xyz_m": tip, "moving_tip_xyz_m": tip}

    solver = StalledSolver()
    seed = [0.] * 6
    solver.height = 0.001
    assert solve_pinch_ik(solver, [0., 0., 0.], seed_deg=seed)[5] == 26.
    solver.height = 0.232806
    with pytest.raises(PhysicalGatewayError, match="missed") as exc:
        solve_pinch_ik(solver, [0., 0., 0.], seed_deg=seed)
    assert exc.value.details["pinch_error_mm"] == pytest.approx(232.806)
    solver.height = float("nan")
    with pytest.raises(PhysicalGatewayError, match="Non-finite"):
        solve_pinch_ik(solver, [0., 0., 0.], seed_deg=seed)
    with pytest.raises(ValueError, match="finite"):
        solve_pinch_ik(solver, [0., 0., float("inf")], seed_deg=seed)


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
    bus = _FakeBus(start_raw, initial_goals_raw=start_raw)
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
            # Only the second closure catches a pawn. Once opened at placement
            # the jaws are empty again, including the final closure at park.
            holding = close_calls["count"] == 2 and not close_calls["was_open"]
            bus.grip_floor_raw = 2119 if holding else None
        orig_sync_write(register, values, normalize=normalize, num_retry=num_retry)

    bus.sync_write = _dynamic_sync_write  # type: ignore[method-assign]

    # Charge time to simulated reads and sleeps. Reading a timestamp must
    # not inflate latency when the gateway records more diagnostics.
    now_s = [time.monotonic()]
    orig_sync_read = bus.sync_read

    def _timed_sync_read(*args, **kwargs):
        now_s[0] += 0.001
        return orig_sync_read(*args, **kwargs)

    monkeypatch.setattr(bus, "sync_read", _timed_sync_read)

    def _clock() -> float:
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
                open_mid = 0.5 * (np.asarray(fk["fixed_tip_xyz_m"]) + np.asarray(fk["moving_tip_xyz_m"])) + fk_bias_m
                stamp = time.monotonic() + 1.0
                for cam, P in (("logitech_overhead", P_ov), ("innomaker_833", P_83)):
                    img = np.full((1080, 1920, 3), 25, dtype=np.uint8)
                    uv = project_points(P, open_mid)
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
            "retained_goal_raw": list(bus.goals.values()),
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
    assert receipt["park_hold"]["verified"] and receipt["park_hold"]["samples"] >= 6
    assert receipt["use_sysid_v2"] is False
    assert receipt["release_offsets"]["independent_minus_retained_counts"] == [0] * 6
    first = json.loads((out_dir / "telemetry.jsonl").read_text().splitlines()[0])
    assert first["observability_timestamps"]["device_clock_synchronized"] is False
    assert type(first["current_telemetry_refreshed_this_sample"]) is bool
    assert bus.grip_floor_raw is None and bus.raw["gripper"] == bus.goals["gripper"]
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
