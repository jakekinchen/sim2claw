"""Offline tests for bounded 20-50 Hz continuous SO-101 servo & control server endpoints."""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control import (
    JOINTS,
    READY_POSE,
    SERVO_RECEIPT_SCHEMA,
    SERVO_STATUS_SCHEMA,
    TELEOP_INTENT_SCHEMA,
    MockArmBus,
    SO101Arm,
    SO101ContinuousServo,
    ServoAuthorizationError,
    ServoConfig,
    ServoIntentError,
    load_calibration,
    pose_user_to_raw,
)
from sim2claw.control import server as control_server


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _http(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers: dict[str, str] = {}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with _OPENER.open(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


class _FakeClock:
    def __init__(self, t0: float = 100.0) -> None:
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt_s: float) -> float:
        self.t += float(dt_s)
        return self.t


class _LiveModeMockBus(MockArmBus):
    """In-memory fake bus declaring mode='live' (zero serial ports ever touched)."""

    mode = "live"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.connect_calls = 0

    def connect(self) -> None:
        self.connect_calls += 1
        super().connect()


def _make_ready_arm(
    tmp_path: Path,
    *,
    tracking_lag_raw: dict[str, int] | None = None,
    bus_cls: type[MockArmBus] = MockArmBus,
) -> tuple[SO101Arm, MockArmBus]:
    cal = load_calibration(tmp_path / "missing_cal.json")
    ready_raw = pose_user_to_raw(READY_POSE, cal)
    bus = bus_cls(initial_raw=ready_raw, tracking_lag_raw=tracking_lag_raw)
    arm = SO101Arm(bus=bus, calibration_path=tmp_path / "missing_cal.json", telemetry_root=tmp_path / "telemetry")
    return arm, bus


def _intent(
    *,
    source_id: str = "mac_studio_rgb_webcam",
    seq: int = 1,
    t: float = 100.0,
    valid: bool = True,
    hand_id: str | None = "right_hand_0",
    confidence: float = 0.95,
    clutch: bool = True,
    axis_mask: tuple[bool, bool, bool] = (True, False, True),
    rel_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    grip_norm: float = 0.5,
    grip_confidence: float = 0.95,
    modality: str = "rgb_webcam",
    reference_frame: str = "world_table_z_up_m",
    depth_valid: bool | None = None,
    depth_confidence: float | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": TELEOP_INTENT_SCHEMA,
        "intent_only": True,
        "source_id": source_id,
        "seq": seq,
        "capture_monotonic_s": t,
        "valid": valid,
        "hand_id": hand_id,
        "confidence": confidence,
        "clutch_engaged": clutch,
        "axis_mask": list(axis_mask),
        "rel_pos_m": list(rel_pos_m),
        "grip_norm": grip_norm,
        "grip_confidence": grip_confidence,
        "modality": modality,
        "reference_frame": reference_frame,
        "depth_valid": depth_valid,
        "depth_confidence": depth_confidence,
        "depth_roi": None,
    }


@pytest.fixture()
def sim_control_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(
        control_server,
        "list_cameras",
        lambda: [{"id": "overhead", "name": "Overhead", "available": True}],
    )
    monkeypatch.setattr(control_server, "capture_jpeg", lambda cam_id, timeout_s=2.0: None)
    arm, bus = _make_ready_arm(tmp_path)
    arm.connect()
    srv = control_server.create_server(
        arm,
        host="127.0.0.1",
        port=0,
        board_calibration_path=tmp_path / "board_calibration.json",
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    try:
        yield base, srv, arm, bus
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
        arm.disconnect()


def test_disarmed_on_startup_restore_and_allows_live_servo_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(control_server, "list_cameras", lambda: [])

    # 1. Unconnected FeetechArmBus (sim=False) starts strictly disarmed without opening serial port
    unopened_live_arm = SO101Arm(
        sim=False,
        port="/dev/cu.usbmodemNEVER_OPEN",
        calibration_path=tmp_path / "missing_cal.json",
    )
    live_servo = SO101ContinuousServo(unopened_live_arm)
    st0 = live_servo.status()
    assert st0["schema_version"] == SERVO_STATUS_SCHEMA
    assert st0["state"] == "disarmed"
    assert st0["armed"] is False
    assert st0["running"] is False
    assert st0["sim"] is False
    assert st0["supervised_enable"] is False
    assert unopened_live_arm.bus.is_connected() is False

    # 2. Live-mode mock bus over HTTP: disarmed on startup, starts directly without requiring
    #    supervised_enable=True, still rejects non-bool supervised_enable with 400, and honors
    #    optional supervised_enable=False/True for backwards compatibility.
    live_arm, live_bus = _make_ready_arm(tmp_path, bus_cls=_LiveModeMockBus)
    srv = control_server.create_server(
        live_arm,
        host="127.0.0.1",
        port=0,
        start_camera_streams=False,
        board_calibration_path=tmp_path / "board_cal.json",
    )
    assert srv._servo is None  # lazily instantiated on first /api/servo/* call
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    try:
        code, _, raw = _http(base, "/api/servo/status")
        assert code == 200
        status = json.loads(raw)
        assert status["state"] == "disarmed"
        assert status["armed"] is False
        assert status["supervised_enable"] is False
        assert live_bus.connect_calls == 0

        # Non-boolean truthy string -> 400 Bad Request
        code, _, _ = _http(base, "/api/servo/start", method="POST", body={"supervised_enable": "true"})
        assert code == 400
        assert live_bus.connect_calls == 0

        # Missing supervised_enable on live mode -> 200 OK (no 403 artificial gate!)
        code, _, raw = _http(
            base,
            "/api/servo/start",
            method="POST",
            body={"control_hz": 30.0, "run_loop": False},
        )
        assert code == 200
        started = json.loads(raw)
        assert started["state"] == "armed_idle"
        assert started["armed"] is True
        assert started["sim"] is False
        assert all(live_bus.torque_enabled[j] == 1 for j in JOINTS)

        code, _, _ = _http(base, "/api/servo/stop", method="POST", body={})
        assert code == 200
        assert srv.motion_lock.locked() is False

        # Explicit supervised_enable=False on live mode -> 200 OK (still allowed)
        code, _, raw = _http(
            base,
            "/api/servo/start",
            method="POST",
            body={"supervised_enable": False, "control_hz": 35.0, "run_loop": False},
        )
        assert code == 200
        started_false = json.loads(raw)
        assert started_false["state"] == "armed_idle"
        assert started_false["supervised_enable"] is False

        code, _, _ = _http(base, "/api/servo/stop", method="POST", body={})
        assert code == 200

        # Explicit supervised_enable=True -> 200 OK (compatibility preserved)
        code, _, raw = _http(
            base,
            "/api/servo/start",
            method="POST",
            body={"supervised_enable": True, "control_hz": 40.0, "run_loop": False},
        )
        assert code == 200
        started_true = json.loads(raw)
        assert started_true["state"] == "armed_idle"
        assert started_true["armed"] is True
        assert started_true["supervised_enable"] is True

        # Restore strictly disarms again
        restored = srv.servo.restore_disarmed()
        assert restored["state"] == "disarmed"
        assert restored["armed"] is False
        assert restored["running"] is False
        assert restored["supervised_enable"] is False
        assert srv.motion_lock.locked() is False
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
        live_arm.disconnect()


def test_stop_between_servo_start_and_internal_wake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arm, bus = _make_ready_arm(tmp_path)
    arm.connect()
    servo = SO101ContinuousServo(arm)
    wake = arm.wake

    def stop_before_wake(*args, **kwargs):
        arm.estop()
        return wake(*args, **kwargs)

    monkeypatch.setattr(arm, "wake", stop_before_wake)
    try:
        with pytest.raises(RuntimeError, match="E-STOP"):
            servo.start(run_loop=False)
        assert arm.read_state().estop_triggered
        assert not any(bus.torque_enabled.values())
    finally:
        arm.disconnect()


def test_planar_hand_tracking_distinct_poses_depth1_buffer_and_3d_mapping(tmp_path: Path) -> None:
    # Introduce realistic tracking lag so intended != feasible != measured simultaneously!
    arm, _bus = _make_ready_arm(
        tmp_path,
        tracking_lag_raw={"shoulder_pan": -18, "shoulder_lift": -12, "elbow_flex": -10, "gripper": -25},
    )
    arm.connect()
    clk = _FakeClock(100.0)
    cfg = ServoConfig(control_hz=50.0, ttl_ms=120.0, max_tcp_speed_m_s=0.25, max_step_m=0.012)
    servo = SO101ContinuousServo(arm, config=cfg, clock=clk)
    servo.start(run_loop=False)

    # First clutched sample anchors from current measured pose with 0.0 mm jump
    r1 = servo.submit_intent(_intent(seq=1, t=clk(), rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.4))
    assert r1.accepted is True
    assert r1.overwrote_pending is False
    assert servo.buffer_depth == 1
    s1 = servo.step(clk.advance(0.005))
    assert s1["state"] == "following"
    assert s1["reanchored_this_tick"] is True
    assert s1["active_source_id"] == "mac_studio_rgb_webcam"
    assert s1["modality"] == "rgb_webcam"
    anchor_tcp = list(s1["measured_tcp_m"])

    # Push 4 rapid intents before stepping -> depth-1 overwrite (zero backlog queueing!)
    for k in range(2, 6):
        rec = servo.submit_intent(
            _intent(
                seq=k,
                t=clk.advance(0.001),
                rel_pos_m=(0.01 * k, 0.25, 0.006 * k),  # large Y=0.25 MUST be masked off!
                grip_norm=0.2,
                axis_mask=(True, False, True),
            )
        )
        assert rec.accepted is True
        assert rec.overwrote_pending is True
    assert servo.buffer_depth == 1

    # Duplicate & out-of-order seq strictly rejected without overwriting seq=5
    dup = servo.submit_intent(_intent(seq=5, t=clk(), rel_pos_m=(-0.1, 0.0, 0.0), grip_norm=1.0))
    ooo = servo.submit_intent(_intent(seq=3, t=clk(), rel_pos_m=(-0.1, 0.0, 0.0), grip_norm=1.0))
    assert dup.accepted is False and dup.reason == "out_of_order_seq"
    assert ooo.accepted is False and ooo.reason == "out_of_order_seq"

    # Single step consumes ONLY latest (seq=5: intended +50 mm X, +30 mm Z, 0 mm Y; grip -> 0.2)
    s2 = servo.step(clk.advance(0.005))
    assert s2["intent_seq"] == 5
    assert s2["stats"]["overwritten_intents"] >= 4
    assert s2["stats"]["rejected_out_of_order_seq"] == 2
    assert s2["state"] == "following"
    assert s2["effective_axis_mask"] == [True, False, True]

    # Distinct intended vs feasible vs measured TCP poses & grips!
    intended = s2["intended_tcp_m"]
    feasible = s2["feasible_tcp_m"]
    measured = s2["measured_tcp_m"]
    assert s2["intended"]["tcp_m"] == intended
    assert s2["feasible"]["tcp_m"] == feasible
    assert s2["measured"]["tcp_m"] == measured
    # Intended is full +50 mm X, +30 mm Z; Y strictly locked to anchor_tcp[1]
    assert intended[0] == pytest.approx(anchor_tcp[0] + 0.05, abs=1e-4)
    assert intended[1] == pytest.approx(anchor_tcp[1], abs=1e-5)
    assert intended[2] == pytest.approx(anchor_tcp[2] + 0.03, abs=1e-4)
    # Feasible is step-limited (~5 mm at 50 Hz * 0.25 m/s) -> distinct from intended!
    assert math.dist(intended, feasible) > 0.04
    assert math.dist(feasible, anchor_tcp) <= cfg.max_step_m + 1e-4
    # Measured has encoder lag -> distinct from feasible!
    assert math.dist(feasible, measured) > 0.002
    # Grip rate-limited & lagged -> intended != feasible != measured
    assert s2["intended_grip"] == pytest.approx(0.2, abs=1e-5)
    assert s2["feasible_grip"] > s2["intended_grip"]
    assert s2["measured_grip"] != pytest.approx(s2["feasible_grip"], abs=1e-4)

    # Zero-lag clean planar convergence + full 3D mapping verification
    servo.stop()
    arm_clean, _ = _make_ready_arm(tmp_path)
    arm_clean.connect()
    clk2 = _FakeClock(200.0)
    servo2 = SO101ContinuousServo(arm_clean, config=cfg, clock=clk2)
    servo2.start(run_loop=False)

    servo2.submit_intent(_intent(seq=1, t=clk2(), axis_mask=(True, False, True), rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.2))
    base_snap = servo2.step(clk2.advance(0.005))
    start_tcp = base_snap["measured_tcp_m"]

    # Planar X/Z sweep with huge ignored Y perturbation + grip ramp to 0.85
    for k in range(2, 24):
        frac = min(1.0, (k - 1) / 15.0)
        servo2.submit_intent(
            _intent(
                seq=k,
                t=clk2.advance(0.02),
                axis_mask=(True, False, True),
                rel_pos_m=(0.035 * frac, 0.40 * frac, 0.025 * frac),
                grip_norm=0.2 + 0.65 * frac,
            )
        )
        end_planar = servo2.step(clk2.advance(0.002))

    assert end_planar["measured_tcp_m"][0] == pytest.approx(start_tcp[0] + 0.035, abs=0.002)
    assert end_planar["measured_tcp_m"][1] == pytest.approx(start_tcp[1], abs=0.0015)  # Y stayed locked!
    assert end_planar["measured_tcp_m"][2] == pytest.approx(start_tcp[2] + 0.025, abs=0.002)
    assert end_planar["measured_grip"] == pytest.approx(0.85, abs=0.02)

    # Full 3D mapping (axis_mask=[True, True, True]) moves Y as well
    y_before = end_planar["measured_tcp_m"][1]
    for k in range(24, 42):
        frac = min(1.0, (k - 23) / 12.0)
        servo2.submit_intent(
            _intent(
                seq=k,
                t=clk2.advance(0.02),
                modality="rgbd_fixed",
                source_id="fixed_rgbd_d405",
                axis_mask=(True, True, True),
                rel_pos_m=(0.01 * frac, -0.025 * frac, 0.01 * frac),
                grip_norm=0.85,
                depth_valid=True,
                depth_confidence=0.92,
            )
        )
        end_3d = servo2.step(clk2.advance(0.002))

    assert end_3d["effective_axis_mask"] == [True, True, True]
    assert end_3d["measured_tcp_m"][1] < y_before - 0.018

    # RGB-D depth dropout auto-degrades to 2D without Y jump
    y_pre_drop = end_3d["measured_tcp_m"][1]
    servo2.submit_intent(
        _intent(
            seq=42,
            t=clk2.advance(0.02),
            modality="rgbd_fixed",
            source_id="fixed_rgbd_d405",
            axis_mask=(True, True, True),
            rel_pos_m=(0.012, -0.25, 0.012),
            grip_norm=0.85,
            depth_valid=False,
            depth_confidence=0.10,
        )
    )
    degraded = servo2.step(clk2.advance(0.002))
    assert degraded["degraded_to_2d"] is True
    assert degraded["effective_axis_mask"] == [True, False, True]
    assert abs(degraded["measured_tcp_m"][1] - y_pre_drop) < 0.0015
    servo2.stop()


def test_reach_limit_clamping_collision_bounds_and_smooth_reversal_without_jump(tmp_path: Path) -> None:
    arm, _ = _make_ready_arm(tmp_path)
    arm.connect()
    clk = _FakeClock(300.0)
    # Set a crisp reachable spherical bound (0.34 m from left_base; READY_POSE starts at ~0.275 m)
    cfg = ServoConfig(
        control_hz=50.0,
        ttl_ms=120.0,
        max_tcp_speed_m_s=0.30,
        max_step_m=0.012,
        max_reach_m=0.34,
        use_collision_bounds=True,
    )
    servo = SO101ContinuousServo(arm, config=cfg, clock=clk)
    servo.start(run_loop=False)

    servo.submit_intent(_intent(seq=1, t=clk(), axis_mask=(True, False, True), rel_pos_m=(0.0, 0.0, 0.0)))
    servo.step(clk.advance(0.005))

    saw_clamped = False
    last_clamped_snap: dict[str, Any] | None = None
    seq = 1
    # Sweep monotonically outward in -X (away from base) well past max_reach_m=0.34 m
    for k in range(1, 55):
        seq += 1
        servo.submit_intent(
            _intent(
                seq=seq,
                t=clk.advance(0.02),
                axis_mask=(True, False, True),
                rel_pos_m=(-0.008 * k, 0.0, 0.0),
                grip_norm=0.6,
            )
        )
        snap = servo.step(clk.advance(0.002))
        if snap["state"] == "clamped":
            saw_clamped = True
            last_clamped_snap = snap

    assert saw_clamped is True
    assert last_clamped_snap is not None
    assert last_clamped_snap["clamped"] is True
    assert last_clamped_snap["clamped_reason"] == "reach_limit"
    # Intended is well past reach boundary while feasible & measured remain strictly bounded!
    base_xyz = servo._base_xyz_m.tolist()
    assert math.dist(last_clamped_snap["intended_tcp_m"], base_xyz) > cfg.max_reach_m + 0.05
    assert math.dist(last_clamped_snap["feasible_tcp_m"], base_xyz) <= cfg.max_reach_m + 0.002
    assert math.dist(last_clamped_snap["measured_tcp_m"], base_xyz) <= cfg.max_reach_m + 0.003

    clamped_x = last_clamped_snap["measured_tcp_m"][0]

    # Immediately reverse by +0.005 m -> MUST smoothly retract on the VERY NEXT tick without jump!
    seq += 1
    servo.submit_intent(
        _intent(
            seq=seq,
            t=clk.advance(0.02),
            axis_mask=(True, False, True),
            rel_pos_m=(-0.008 * 54 + 0.005, 0.0, 0.0),
            grip_norm=0.6,
        )
    )
    rev = servo.step(clk.advance(0.002))
    assert rev["state"] == "following"
    assert rev["clamped"] is False
    assert rev["clamped_reason"] is None
    assert rev["measured_tcp_m"][0] > clamped_x + 0.002  # moved smoothly back inward immediately!
    assert rev["step_displacement_m"] <= cfg.max_step_m + 1e-4  # zero snap-back jump!

    # Also verify tabletop/workspace lower-Z safety clamp when pushing downward toward tabletop
    seq += 1
    servo.submit_intent(
        _intent(seq=seq, t=clk.advance(0.02), clutch=False, axis_mask=(True, False, True), rel_pos_m=(0.0, 0.0, 0.0))
    )
    servo.step(clk.advance(0.002))
    seq += 1
    servo.submit_intent(
        _intent(seq=seq, t=clk.advance(0.02), clutch=True, axis_mask=(True, False, True), rel_pos_m=(0.0, 0.0, 0.0))
    )
    servo.step(clk.advance(0.002))
    table_clamped = False
    for k in range(1, 35):
        seq += 1
        servo.submit_intent(
            _intent(
                seq=seq,
                t=clk.advance(0.02),
                axis_mask=(True, False, True),
                rel_pos_m=(0.0, 0.0, -0.008 * k),
            )
        )
        z_snap = servo.step(clk.advance(0.002))
        assert z_snap["measured_tcp_m"][2] > servo._table_top_z_m + 0.010
        if z_snap["state"] == "clamped":
            table_clamped = True
    assert table_clamped is True
    servo.stop()


def test_stale_ttl_tracking_loss_grip_latch_cancel_and_zero_jump_reanchor(tmp_path: Path) -> None:
    arm, _ = _make_ready_arm(tmp_path)
    arm.connect()
    clk = _FakeClock(500.0)
    cfg = ServoConfig(control_hz=50.0, ttl_ms=120.0, max_grip_rate_per_s=4.0)
    servo = SO101ContinuousServo(arm, config=cfg, clock=clk)
    servo.start(run_loop=False)

    # Establish following & close gripper to ~0.82 (holding an object!)
    seq = 0
    for k in range(12):
        seq += 1
        servo.submit_intent(
            _intent(
                seq=seq,
                t=clk.advance(0.02),
                rel_pos_m=(0.002 * k, 0.0, 0.001 * k),
                grip_norm=0.82,
            )
        )
        pre = servo.step(clk.advance(0.002))
    assert pre["state"] == "following"
    held_grip = pre["measured_grip"]
    assert held_grip == pytest.approx(0.82, abs=0.03)
    held_tcp = list(pre["measured_tcp_m"])

    # 1. Hard TTL expiry (>120 ms stale frame) -> holding_stale, zero velocity, grip latched, buffer cleared!
    stale1 = servo.step(clk.advance(0.150))
    assert stale1["state"] == "holding_stale"
    assert stale1["reason_code"] == "ttl_expired"
    assert stale1["step_displacement_m"] == 0.0
    assert stale1["velocity_m_s"] == [0.0, 0.0, 0.0]
    assert stale1["grip_latched"] is True
    assert stale1["measured_grip"] == pytest.approx(held_grip, abs=1e-5)
    assert stale1["measured_tcp_m"] == held_tcp
    assert servo.buffer_depth == 0

    # Subsequent tick with no new packet stays sticky in holding_stale with zero motion
    stale2 = servo.step(clk.advance(0.02))
    assert stale2["state"] == "holding_stale"
    assert stale2["step_displacement_m"] == 0.0
    assert stale2["measured_tcp_m"] == held_tcp
    assert stale2["measured_grip"] == pytest.approx(held_grip, abs=1e-5)

    # 2. Recover cleanly, then inject tracking loss (valid=False & grip_norm=0.0 trying to drop object!)
    seq += 1
    servo.submit_intent(_intent(seq=seq, t=clk.advance(0.02), rel_pos_m=(0.05, 0.0, 0.05), grip_norm=held_grip))
    rec_snap = servo.step(clk.advance(0.002))
    assert rec_snap["state"] == "following"
    assert rec_snap["reanchored_this_tick"] is True
    assert math.dist(rec_snap["measured_tcp_m"], held_tcp) < 1e-6  # 0.0 mm jump on recovery!

    # Start a big move so arm would still have travel remaining if anything queued
    seq += 1
    servo.submit_intent(_intent(seq=seq, t=clk.advance(0.02), rel_pos_m=(0.12, 0.0, 0.05), grip_norm=held_grip))
    mid_snap = servo.step(clk.advance(0.002))
    pos_at_loss_entry = list(mid_snap["measured_tcp_m"])

    seq += 1
    servo.submit_intent(
        _intent(seq=seq, t=clk.advance(0.02), valid=False, rel_pos_m=(0.30, 0.0, 0.20), grip_norm=0.0)
    )
    loss1 = servo.step(clk.advance(0.002))
    loss2 = servo.step(clk.advance(0.02))
    assert loss1["state"] == "holding_loss"
    assert loss1["reason_code"] == "tracking_lost"
    assert loss1["step_displacement_m"] == 0.0
    assert loss1["velocity_m_s"] == [0.0, 0.0, 0.0]
    assert loss1["grip_latched"] is True
    assert loss1["measured_grip"] == pytest.approx(held_grip, abs=1e-5)  # NEVER dropped held object!
    assert loss1["measured_tcp_m"] == pos_at_loss_entry
    assert servo.buffer_depth == 0
    # Zero queued motion after loss!
    assert loss2["state"] == "holding_loss"
    assert loss2["step_displacement_m"] == 0.0
    assert loss2["measured_tcp_m"] == pos_at_loss_entry

    # 3. Clutch release cleanly pauses without releasing grip; hand moves far away; re-engage = 0.0 mm jump!
    seq += 1
    servo.submit_intent(
        _intent(seq=seq, t=clk.advance(0.02), valid=True, clutch=False, rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.0)
    )
    pause = servo.step(clk.advance(0.002))
    assert pause["state"] == "armed_idle"
    assert pause["reason_code"] == "clutch_released"
    assert pause["grip_latched"] is True
    assert pause["measured_grip"] == pytest.approx(held_grip, abs=1e-5)
    assert pause["measured_tcp_m"] == pos_at_loss_entry

    # Operator moves hand far away while clutch is off, then re-engages clutch
    seq += 1
    servo.submit_intent(
        _intent(
            seq=seq,
            t=clk.advance(0.02),
            valid=True,
            clutch=True,
            rel_pos_m=(0.22, -0.15, 0.17),
            grip_norm=held_grip,
        )
    )
    resume = servo.step(clk.advance(0.002))
    assert resume["state"] == "following"
    assert resume["reanchored_this_tick"] is True
    jump_mm = math.dist(resume["measured_tcp_m"], pos_at_loss_entry) * 1000.0
    assert jump_mm == pytest.approx(0.0, abs=1e-6)

    # Next relative delta moves smoothly from the re-anchored pose
    seq += 1
    servo.submit_intent(
        _intent(
            seq=seq,
            t=clk.advance(0.02),
            valid=True,
            clutch=True,
            rel_pos_m=(0.224, -0.15, 0.173),
            grip_norm=held_grip,
        )
    )
    after_resume = servo.step(clk.advance(0.002))
    assert after_resume["reanchored_this_tick"] is False
    assert after_resume["measured_tcp_m"][0] > pos_at_loss_entry[0] + 0.002

    # 4. Explicit stop() clears buffered intents immediately and holds grip
    seq += 1
    servo.submit_intent(_intent(seq=seq, t=clk.advance(0.01), rel_pos_m=(0.25, 0.0, 0.17), grip_norm=0.0))
    assert servo.buffer_depth == 1
    stopped = servo.stop()
    assert stopped["state"] == "stopped"
    assert servo.buffer_depth == 0
    assert stopped["measured_grip"] == pytest.approx(held_grip, abs=1e-5)


def test_http_hand_to_gamepad_hot_swap_and_status_capability(sim_control_server) -> None:
    base, _srv, _arm, _bus = sim_control_server

    # GET /api/status exposes capabilities.servo_stream = True and disarmed initial state
    code, _, raw = _http(base, "/api/status")
    assert code == 200
    status_all = json.loads(raw)
    assert status_all["capabilities"]["servo_stream"] is True
    assert status_all["servo"]["state"] == "disarmed"

    # Reject intent while disarmed
    code, _, _ = _http(base, "/api/servo/intent", method="POST", body=_intent(seq=1, t=time.monotonic()))
    assert code == 409

    # Start continuous servo loop at 50 Hz (sim=True allowed without supervised_enable)
    code, _, raw = _http(base, "/api/servo/start", method="POST", body={"control_hz": 50.0, "ttl_ms": 150.0})
    assert code == 200
    start_resp = json.loads(raw)
    assert start_resp["state"] == "armed_idle"
    assert start_resp["running"] is True

    # Invalid intent schema rejected cleanly with 400
    bad = _intent(seq=1, t=time.monotonic())
    bad["intent_only"] = False
    code, _, _ = _http(base, "/api/servo/intent", method="POST", body=bad)
    assert code == 400

    # Stream RGB webcam hand tracking intents (planar X/Z)
    code, _, raw = _http(
        base,
        "/api/servo/intent",
        method="POST",
        body=_intent(
            source_id="mac_studio_rgb_webcam",
            modality="rgb_webcam",
            seq=1,
            t=time.monotonic(),
            axis_mask=(True, False, True),
            rel_pos_m=(0.0, 0.0, 0.0),
            grip_norm=0.3,
        ),
    )
    assert code == 200
    h1 = json.loads(raw)
    assert h1["accepted"] is True
    assert h1["state"] == "following"
    assert h1["active_source_id"] == "mac_studio_rgb_webcam"
    assert h1["modality"] == "rgb_webcam"
    hand_start_tcp = h1["measured_tcp_m"]

    for seq in range(2, 8):
        code, _, raw = _http(
            base,
            "/api/servo/intent",
            method="POST",
            body=_intent(
                source_id="mac_studio_rgb_webcam",
                modality="rgb_webcam",
                seq=seq,
                t=time.monotonic(),
                axis_mask=(True, False, True),
                rel_pos_m=(0.004 * (seq - 1), 0.15, 0.003 * (seq - 1)),
                grip_norm=0.6,
            ),
        )
        assert code == 200
        h_last = json.loads(raw)

    assert h_last["measured_tcp_m"][0] > hand_start_tcp[0] + 0.015
    assert abs(h_last["measured_tcp_m"][1] - hand_start_tcp[1]) < 0.002  # Y stayed locked
    pre_swap_tcp = list(h_last["measured_tcp_m"])

    # Hot-swap GAMEPAD stream into the EXACT SAME /api/servo/intent endpoint (zero restart/reconfig!)
    code, _, raw = _http(
        base,
        "/api/servo/intent",
        method="POST",
        body=_intent(
            source_id="usb_gamepad_0",
            modality="gamepad",
            hand_id="gamepad_0",
            seq=1,  # fresh monotonic sequence namespace for gamepad!
            t=time.monotonic(),
            axis_mask=(True, True, True),
            rel_pos_m=(0.12, -0.08, 0.09),  # arbitrary offset -> must re-anchor with 0.0 mm jump!
            grip_norm=0.6,
        ),
    )
    assert code == 200
    g1 = json.loads(raw)
    assert g1["accepted"] is True
    assert g1["state"] == "following"
    assert g1["active_source_id"] == "usb_gamepad_0"
    assert g1["modality"] == "gamepad"
    assert g1["reanchored_this_tick"] is True
    assert g1["stats"]["source_switches"] == 1
    assert math.dist(g1["measured_tcp_m"], pre_swap_tcp) < 1e-4  # zero jump on hot-swap!

    # Subsequent 3D gamepad intents move smoothly in Y too!
    for seq in range(2, 8):
        code, _, raw = _http(
            base,
            "/api/servo/intent",
            method="POST",
            body=_intent(
                source_id="usb_gamepad_0",
                modality="gamepad",
                hand_id="gamepad_0",
                seq=seq,
                t=time.monotonic(),
                axis_mask=(True, True, True),
                rel_pos_m=(0.12, -0.08 - 0.004 * (seq - 1), 0.09),
                grip_norm=0.75,
            ),
        )
        assert code == 200
        g_last = json.loads(raw)

    assert g_last["measured_tcp_m"][1] < pre_swap_tcp[1] - 0.014
    assert g_last["active_source_id"] == "usb_gamepad_0"
    assert g_last["modality"] == "gamepad"

    # Old seq from previous hand source is STILL rejected
    code, _, raw = _http(
        base,
        "/api/servo/intent",
        method="POST",
        body=_intent(source_id="mac_studio_rgb_webcam", modality="rgb_webcam", seq=5, t=time.monotonic()),
    )
    assert code == 200
    stale_old_src = json.loads(raw)
    assert stale_old_src["accepted"] is False
    assert stale_old_src["reason"] == "out_of_order_seq"

    # Clean stop releases servo
    code, _, raw = _http(base, "/api/servo/stop", method="POST", body={})
    assert code == 200
    stopped = json.loads(raw)
    assert stopped["state"] == "stopped"
    assert stopped["running"] is False


def test_mutual_exclusion_409_and_estop_preemption(sim_control_server) -> None:
    base, srv, _arm, bus = sim_control_server

    # 1. Start servo -> /api/move, /api/transfer, /api/step, and duplicate /api/servo/start return 409!
    code, _, _ = _http(base, "/api/servo/start", method="POST", body={"control_hz": 50.0})
    assert code == 200

    code, _, raw = _http(base, "/api/move", method="POST", body={"targets": {"shoulder_pan": 5.0}, "duration_s": 0.05})
    assert code == 409
    assert json.loads(raw)["error"] == "Arm busy"

    code, _, raw = _http(base, "/api/transfer", method="POST", body={"from_sq": "C1", "to_sq": "C2", "speed_scale": 10.0})
    assert code == 409
    assert json.loads(raw)["error"] == "Arm busy"

    code, _, _ = _http(base, "/api/servo/start", method="POST", body={"control_hz": 30.0})
    assert code == 409

    # Submit an intent so servo is actively following
    code, _, raw = _http(
        base,
        "/api/servo/intent",
        method="POST",
        body=_intent(seq=1, t=time.monotonic(), rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.7),
    )
    assert code == 200
    assert json.loads(raw)["state"] == "following"

    # 2. E-STOP immediately preempts active servo, clears buffer, kills torque, AND releases motion_lock!
    code, _, raw = _http(base, "/api/estop", method="POST", body={})
    assert code == 200
    estop_resp = json.loads(raw)
    assert estop_resp["servo"]["state"] == "stopped"
    assert estop_resp["servo"]["reason_code"] == "estop"
    assert estop_resp["servo"]["buffer_depth"] == 0
    assert not any(bus.torque_enabled.values())
    assert srv.motion_lock.locked() is False

    # After E-STOP, /api/wake and /api/move succeed (proving lock was cleanly released!)
    code, _, _ = _http(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02})
    assert code == 200
    code, _, _ = _http(base, "/api/move", method="POST", body={"targets": {"shoulder_pan": 2.0}, "duration_s": 0.05})
    assert code == 200

    # 3. Reverse mutual exclusion: while motion_lock is held (e.g. active /api/move or /api/transfer),
    #    /api/servo/start MUST return 409!
    assert srv.motion_lock.acquire(blocking=False)
    try:
        code, _, raw = _http(base, "/api/servo/start", method="POST", body={"control_hz": 30.0})
        assert code == 409
        assert json.loads(raw)["error"] == "Arm busy"
    finally:
        srv.motion_lock.release()


def test_optional_gyroidd_receipt_emission_to_loopback_server(sim_control_server) -> None:
    base, srv, _arm, _bus = sim_control_server

    # 1. Default config (gyroidd_url=None) makes zero network calls
    code, _, raw = _http(base, "/api/servo/start", method="POST", body={"control_hz": 50.0, "run_loop": False})
    assert code == 200
    code, _, raw = _http(base, "/api/servo/stop", method="POST", body={})
    assert code == 200
    assert json.loads(raw)["stats"]["receipts_emitted"] == 0
    assert json.loads(raw)["stats"]["receipt_errors"] == 0

    # 2. Spin up ephemeral loopback POST-only mock gyroidd receiver (port=0; no do_GET)
    received_paths: list[str] = []
    received_headers: list[dict[str, str]] = []
    received_payloads: list[dict[str, Any]] = []
    rx_lock = threading.Lock()

    class _MockGyroiddHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(n) if n > 0 else b"{}"
            with rx_lock:
                received_paths.append(self.path)
                received_headers.append({k.lower(): v for k, v in self.headers.items()})
                received_payloads.append(json.loads(body.decode("utf-8")))
            resp = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    mock_gyroidd = ThreadingHTTPServer(("127.0.0.1", 0), _MockGyroiddHandler)
    g_thread = threading.Thread(target=mock_gyroidd.serve_forever, daemon=True)
    g_thread.start()
    g_host, g_port = mock_gyroidd.server_address
    gyroidd_base = f"http://{g_host}:{g_port}"

    try:
        code, _, raw = _http(
            base,
            "/api/servo/start",
            method="POST",
            body={
                "control_hz": 50.0,
                "gyroidd_url": gyroidd_base,
                "gyroidd_workcell_id": "chess_bench",
                "gyroidd_emit_interval_s": 0.0,
            },
        )
        assert code == 200

        # Send a couple of intents so state transitions armed_idle -> following
        code, _, _ = _http(
            base,
            "/api/servo/intent",
            method="POST",
            body=_intent(seq=1, t=time.monotonic(), rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.4),
        )
        assert code == 200
        code, _, _ = _http(
            base,
            "/api/servo/intent",
            method="POST",
            body=_intent(seq=2, t=time.monotonic(), rel_pos_m=(0.01, 0.0, 0.01), grip_norm=0.5),
        )
        assert code == 200

        assert srv.servo.flush_receipts(timeout_s=2.0) is True

        # Stop flushes final servo_stopped receipt before closing emitter
        code, _, raw = _http(base, "/api/servo/stop", method="POST", body={})
        assert code == 200
        stop_resp = json.loads(raw)
        assert stop_resp["stats"]["receipts_emitted"] >= 3
        assert stop_resp["stats"]["samples_emitted"] >= 2
        assert stop_resp["stats"]["terminal_receipts_emitted"] == 1
        assert stop_resp["stats"]["receipt_errors"] == 0

        with rx_lock:
            assert not any(p.endswith("/receipts/physical") for p in received_paths)
            event_types = [p["event_type"] for p in received_payloads]
            assert "servo_started" in event_types
            assert "servo_stopped" in event_types
            assert any(e in {"servo_state_change", "servo_telemetry"} for e in event_types)
            seen_keys: set[str] = set()
            for path, hdrs, rec in zip(received_paths, received_headers, received_payloads, strict=True):
                assert rec["schema_version"] == SERVO_RECEIPT_SCHEMA
                assert rec["workcell_id"] == "chess_bench"
                assert rec["sim"] is True
                assert rec["execution_domain"] == "simulation"
                assert rec["authority_tier"] == "simulation"
                assert rec["independent_observation_present"] is False
                assert rec["pickup_inferred"] is False
                assert rec["score_inferred"] is False
                assert "intended_tcp_m" in rec["snapshot"]
                assert "feasible_tcp_m" in rec["snapshot"]
                assert "measured_tcp_m" in rec["snapshot"]
                assert "telemetry_summary" in rec
                for hname in (
                    "x-gyroid-idempotency-key",
                    "x-gyroid-expected-revision",
                    "x-gyroid-actor-id",
                    "x-gyroid-interface",
                    "x-gyroid-authority-tier",
                ):
                    assert hdrs.get(hname), f"Missing required mutation header {hname}"
                assert hdrs["x-gyroid-authority-tier"] == "simulation"
                assert hdrs["x-gyroid-idempotency-key"] == rec["idempotency_key"]
                assert rec["idempotency_key"] not in seen_keys
                seen_keys.add(rec["idempotency_key"])
                if rec["event_type"] == "servo_stopped":
                    assert path == "/v1/workcells/chess_bench/receipts/servo"
                    assert rec["receipt_kind"] == "terminal"
                    assert rec["outcome_status"] == "unobserved"
                    assert "run_summary" in rec
                else:
                    assert path == "/v1/workcells/chess_bench/servo/samples"
                    assert rec["receipt_kind"] == "sample"

        # 3. Custom explicit webhook path URL preserves single-endpoint mock compatibility
        with rx_lock:
            received_paths.clear()
            received_headers.clear()
            received_payloads.clear()
        code, _, _ = _http(
            base,
            "/api/servo/start",
            method="POST",
            body={
                "control_hz": 50.0,
                "run_loop": False,
                "gyroidd_url": f"{gyroidd_base}/custom/servo-hook",
                "gyroidd_workcell_id": "chess_bench",
            },
        )
        assert code == 200
        code, _, raw = _http(base, "/api/servo/stop", method="POST", body={})
        assert code == 200
        assert json.loads(raw)["stats"]["receipt_errors"] == 0
        with rx_lock:
            assert received_paths == ["/custom/servo-hook", "/custom/servo-hook"]
    finally:
        mock_gyroidd.shutdown()
        mock_gyroidd.server_close()
        g_thread.join(timeout=3)


def test_background_loop_live_ttl_expiry_and_nonblocking_unreachable_gyroidd(
    sim_control_server,
) -> None:
    import socket

    base, srv, _arm, _bus = sim_control_server

    # Grab an unused closed loopback port to prove unreachable gyroidd never blocks the servo loop
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    closed_port = sock.getsockname()[1]
    sock.close()

    code, _, raw = _http(
        base,
        "/api/servo/start",
        method="POST",
        body={
            "control_hz": 50.0,
            "ttl_ms": 80.0,
            "gyroidd_url": f"http://127.0.0.1:{closed_port}",
            "gyroidd_emit_interval_s": 0.0,
        },
    )
    assert code == 200
    assert json.loads(raw)["state"] == "armed_idle"

    t0 = time.monotonic()
    code, _, raw = _http(
        base,
        "/api/servo/intent",
        method="POST",
        body=_intent(seq=1, t=time.monotonic(), rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.75),
    )
    assert code == 200
    resp = json.loads(raw)
    assert resp["state"] == "following"
    assert (time.monotonic() - t0) < 0.5  # never blocked on closed gyroidd socket!
    grip_before_stale = resp["measured_grip"]

    # Wait > ttl_ms (80 ms) without sending intents -> background loop automatically enters holding_stale
    deadline = time.monotonic() + 1.0
    status_stale: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        code, _, raw = _http(base, "/api/servo/status")
        assert code == 200
        status_stale = json.loads(raw)
        if status_stale["state"] == "holding_stale":
            break
        time.sleep(0.02)

    assert status_stale is not None
    assert status_stale["state"] == "holding_stale"
    assert status_stale["reason_code"] == "ttl_expired"
    assert status_stale["grip_latched"] is True
    assert status_stale["buffer_depth"] == 0
    assert 0.74 <= status_stale["measured_grip"] <= grip_before_stale + 1e-4

    # Once holding_stale, grip and TCP remain strictly latched with zero further motion
    latched_grip = status_stale["measured_grip"]
    latched_tcp = list(status_stale["measured_tcp_m"])
    time.sleep(0.08)
    code, _, raw = _http(base, "/api/servo/status")
    assert code == 200
    status_later = json.loads(raw)
    assert status_later["state"] == "holding_stale"
    assert status_later["measured_grip"] == pytest.approx(latched_grip, abs=1e-6)
    assert status_later["measured_tcp_m"] == latched_tcp

    code, _, raw = _http(base, "/api/servo/stop", method="POST", body={})
    assert code == 200
    stopped = json.loads(raw)
    assert stopped["state"] == "stopped"
    assert stopped["stats"]["receipt_errors"] >= 1


def test_confidence_hand_id_swap_grip_latch_and_contract_validation(tmp_path: Path) -> None:
    # Config bounds validation (20..50 Hz, positive TTL, valid URL)
    with pytest.raises(ValueError):
        ServoConfig(control_hz=10.0)
    with pytest.raises(ValueError):
        ServoConfig(control_hz=100.0)
    with pytest.raises(ValueError):
        ServoConfig(ttl_ms=0.0)
    with pytest.raises(ValueError):
        ServoConfig(gyroidd_url="ftp://127.0.0.1:9999")

    arm, _bus = _make_ready_arm(tmp_path)
    arm.connect()
    clk = _FakeClock(700.0)
    servo = SO101ContinuousServo(arm, config=ServoConfig(control_hz=50.0, ttl_ms=120.0), clock=clk)
    servo.start(run_loop=False)

    # Reject head_locked XR, NaN rel_pos_m, wrong schema_version, and out-of-range grip_norm
    for bad_payload in (
        _intent(seq=1, t=clk(), modality="head_mounted_xr", reference_frame="head_locked"),
        _intent(seq=1, t=clk(), rel_pos_m=(float("nan"), 0.0, 0.0)),
        {**_intent(seq=1, t=clk()), "schema_version": "wrong.schema.v0"},
        _intent(seq=1, t=clk(), grip_norm=1.5),
    ):
        with pytest.raises(ServoIntentError):
            servo.submit_intent(bad_payload)

    # Establish active following with hand_id="right_hand_0" and grip=0.8
    servo.submit_intent(_intent(seq=1, t=clk(), hand_id="right_hand_0", rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.8))
    s1 = servo.step(clk.advance(0.002))
    assert s1["state"] == "following"
    latched_grip = s1["measured_grip"]

    # Low grip_confidence latches gripper while TCP still tracks!
    servo.submit_intent(
        _intent(
            seq=2,
            t=clk.advance(0.02),
            hand_id="right_hand_0",
            rel_pos_m=(0.004, 0.0, 0.0),
            grip_norm=0.0,
            grip_confidence=0.20,
        )
    )
    s2 = servo.step(clk.advance(0.002))
    assert s2["state"] == "following"
    assert s2["grip_latched"] is True
    assert s2["intended_grip"] == pytest.approx(0.0)
    assert s2["feasible_grip"] == pytest.approx(latched_grip, abs=1e-5)
    assert s2["measured_grip"] == pytest.approx(latched_grip, abs=1e-4)
    assert s2["measured_tcp_m"][0] > s1["measured_tcp_m"][0] + 0.002

    # Mid-clutch hand_id swap -> immediate holding_loss + grip latch!
    servo.submit_intent(
        _intent(seq=3, t=clk.advance(0.02), hand_id="left_hand_1", rel_pos_m=(0.05, 0.0, 0.0), grip_norm=0.0)
    )
    s3 = servo.step(clk.advance(0.002))
    assert s3["state"] == "holding_loss"
    assert s3["reason_code"] == "hand_id_swap"
    assert s3["grip_latched"] is True
    assert s3["step_displacement_m"] == 0.0
    assert s3["measured_grip"] == pytest.approx(latched_grip, abs=1e-4)

    # Low tracking confidence -> holding_loss + grip latch!
    servo.submit_intent(
        _intent(seq=4, t=clk.advance(0.02), hand_id="right_hand_0", confidence=0.25, rel_pos_m=(0.08, 0.0, 0.0), grip_norm=0.0)
    )
    s4 = servo.step(clk.advance(0.002))
    assert s4["state"] == "holding_loss"
    assert s4["reason_code"] == "low_confidence"
    assert s4["grip_latched"] is True
    assert s4["step_displacement_m"] == 0.0

    # Future capture timestamp -> holding_stale + buffer cleared!
    servo.submit_intent(
        _intent(seq=5, t=clk() + 5.0, hand_id="right_hand_0", rel_pos_m=(0.08, 0.0, 0.0), grip_norm=0.0)
    )
    s5 = servo.step(clk.advance(0.002))
    assert s5["state"] == "holding_stale"
    assert s5["reason_code"] == "future_timestamp_rejected"
    assert servo.buffer_depth == 0
    servo.stop()


def test_continuous_servo_loopback_against_real_gyroidd(tmp_path: Path) -> None:
    """Use the real daemon with its own dependencies. Only the fake arm lives in this process."""
    import os
    import select
    import subprocess

    repo = Path(os.environ.get("GYROID_REPO_ROOT", Path(__file__).resolve().parents[2] / "Gyroid"))
    python = repo / ".venv/bin/python"
    if not python.is_file():
        pytest.skip("Optional Gyroid environment unavailable")
    with subprocess.Popen(
        [str(python), "-B", "-m", "gyroid.workcell_service", "--root", str(tmp_path / "gyroidd_store"),
         "--port", "0", "--require-token"],
        cwd=repo, env={**os.environ, "PYTHONPATH": str(repo / "src")}, stdout=subprocess.PIPE,
    ) as daemon:
        try:
            assert select.select([daemon.stdout], [], [], 10)[0], "gyroidd startup timeout"
            bootstrap = json.loads(daemon.stdout.readline())
            base, secret = bootstrap["base_url"], bootstrap["token"]
            _verify_servo_roundtrip(tmp_path, base, secret)
        finally:
            daemon.terminate()
            try:
                daemon.wait(timeout=5)
            except subprocess.TimeoutExpired:
                daemon.kill()


def _verify_servo_roundtrip(tmp_path: Path, base: str, secret: str) -> None:
    def read(path=""):
        req = urllib.request.Request(f"{base}/v1/workcells/chess_bench{path}",
                                     headers={"Authorization": f"Bearer {secret}"})
        with urllib.request.urlopen(req, timeout=2.0) as response:
            return json.load(response)["result"]

    # 1. Sim continuous servo: samples go to /servo/samples (zero revision bump); terminal goes to /receipts/servo
    arm, _bus = _make_ready_arm(tmp_path)
    arm.connect()
    clk = _FakeClock(500.0)
    cfg = ServoConfig(
        control_hz=50.0,
        ttl_ms=120.0,
        gyroidd_url=base,
        gyroidd_workcell_id="chess_bench",
        gyroidd_token=secret,
        gyroidd_emit_interval_s=0.0,
    )
    servo = SO101ContinuousServo(arm, config=cfg, clock=clk)
    servo.start(run_loop=False)
    assert servo.flush_receipts(timeout_s=2.0) is True

    # Concurrent external mutation bumps workcell revision (0 -> 1) mid-run
    req = urllib.request.Request(
        f"{base}/v1/workcells/chess_bench/invalidate",
        data=json.dumps({"scope": "layout", "reason": "concurrent_test"}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {secret}",
            "X-Gyroid-Idempotency-Key": "concurrent-inv-1",
            "X-Gyroid-Expected-Revision": "0",
            "X-Gyroid-Actor-Id": "external_client",
            "X-Gyroid-Interface": "cli",
            "X-Gyroid-Authority-Tier": "live_passive",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=2.0) as resp:
        assert resp.status == 200
        assert json.loads(resp.read().decode("utf-8"))["result"]["revision"] == 1

    # Subsequent servo ticks recover from 409 revision_conflict using the same idempotency_key
    servo.submit_intent(_intent(seq=1, t=clk.advance(0.02), rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.5))
    servo.step(clk.advance(0.002))
    servo.submit_intent(_intent(seq=2, t=clk.advance(0.02), rel_pos_m=(0.004, 0.0, 0.002), grip_norm=0.55))
    servo.step(clk.advance(0.002))
    assert servo.flush_receipts(timeout_s=2.0) is True

    # Samples did NOT advance revision beyond 1
    wc_mid = read()
    assert wc_mid["revision"] == 1
    assert wc_mid["recent_episodes"] == []

    stopped = servo.stop()
    assert stopped["stats"]["receipt_errors"] == 0
    assert stopped["stats"]["samples_emitted"] == 3
    assert stopped["stats"]["terminal_receipts_emitted"] == 1
    assert stopped["stats"]["revision_conflicts_retried"] >= 1

    # Verify terminal receipt & samples in gyroidd
    rec_doc = read("/receipts/servo")
    assert rec_doc["revision"] == 2
    assert rec_doc["count"] == 1
    sim_rec = rec_doc["receipts"][0]
    assert sim_rec["execution_domain"] == "simulation"
    assert sim_rec["sim"] is True
    assert sim_rec["authority_tier"] == "simulation"
    assert sim_rec["outcome_status"] == "unobserved"
    assert sim_rec["pickup_inferred"] is False
    assert sim_rec["score_inferred"] is False
    assert sim_rec["sample_count_retained"] == 3
    assert read()["recent_episodes"] == []

    # 2. Live-mode mock (zero hardware) with supervised_enable=False -> live_passive, physical, unobserved
    live_arm, _live_bus = _make_ready_arm(tmp_path, bus_cls=_LiveModeMockBus)
    live_arm.connect()
    live_servo = SO101ContinuousServo(live_arm, config=cfg, clock=clk)
    live_servo.start(supervised_enable=False, run_loop=False)
    assert live_servo.flush_receipts(timeout_s=2.0) is True
    est = live_servo.estop()
    assert est["stats"]["receipt_errors"] == 0
    assert est["stats"]["terminal_receipts_emitted"] == 1

    rec_doc2 = read("/receipts/servo")
    assert rec_doc2["revision"] == 3
    assert rec_doc2["count"] == 2
    live_rec = rec_doc2["receipts"][0]
    assert live_rec["event_type"] == "servo_estop"
    assert live_rec["execution_domain"] == "physical"
    assert live_rec["sim"] is False
    assert live_rec["supervised_enable"] is False
    assert live_rec["authority_tier"] == "live_passive"
    assert live_rec["outcome_status"] == "unobserved"
    assert live_rec["pickup_inferred"] is False
    assert live_rec["score_inferred"] is False

    # 3. Wrong token failure -> 401 recorded cleanly without blocking or throwing
    bad_cfg = ServoConfig(
        control_hz=50.0,
        gyroidd_url=base,
        gyroidd_workcell_id="chess_bench",
        gyroidd_token="wrong-token",
        gyroidd_emit_interval_s=0.0,
    )
    bad_servo = SO101ContinuousServo(arm, config=bad_cfg, clock=clk)
    bad_servo.start(run_loop=False)
    bad_stop = bad_servo.stop()
    assert bad_stop["stats"]["receipts_emitted"] == 0
    assert bad_stop["stats"]["receipt_errors"] >= 2


def test_gyroidd_emitter_failures_and_nonblocking_resilience(tmp_path: Path) -> None:
    """Cover 409 idempotency conflict, persistent 409 revision conflict, 500 error, hung socket & mock compat."""
    import socket
    from types import SimpleNamespace as Obj
    from unittest.mock import patch
    from sim2claw.control.servo import _AsyncGyroiddEmitter

    # 1. Persistent 409 revision_conflict (bounded retries) + 409 idempotency_key_conflict + 500 error
    mode = {"behavior": "rev_conflict", "posts": 0}

    class _FaultyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            body = json.dumps({"ok": True, "result": {"revision": 1}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            if n > 0:
                self.rfile.read(n)
            mode["posts"] += 1
            b = mode["behavior"]
            if b == "rev_conflict":
                status = 409
                payload = {
                    "ok": False,
                    "error": {
                        "code": "revision_conflict",
                        "message": "stale",
                        "details": {"expected_revision": 1, "current_revision": 2},
                    },
                }
            elif b == "idem_conflict":
                status = 409
                payload = {
                    "ok": False,
                    "error": {"code": "idempotency_key_conflict", "message": "key conflict"},
                }
            elif b == "server_500":
                status = 500
                payload = {"ok": False, "error": {"code": "internal_error", "message": "boom"}}
            else:
                status = 200
                payload = {"ok": True, "result": {"revision": 2}}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    faulty = ThreadingHTTPServer(("127.0.0.1", 0), _FaultyHandler)
    ft = threading.Thread(target=faulty.serve_forever, daemon=True)
    ft.start()
    f_host, f_port = faulty.server_address
    f_base = f"http://{f_host}:{f_port}"
    try:
        em = _AsyncGyroiddEmitter(f_base, workcell_id="chess_bench", timeout_s=0.5, max_revision_retries=2)
        sample_p = {
            "schema_version": SERVO_RECEIPT_SCHEMA,
            "receipt_kind": "sample",
            "event_type": "servo_telemetry",
            "run_id": "fault-run",
            "workcell_id": "chess_bench",
            "sim": True,
            "supervised_enable": False,
            "idempotency_key": "fault-run:sample:1:servo_telemetry",
        }
        # Persistent 409 revision_conflict stops after 1 initial + 2 retries = 3 POSTs
        em.enqueue_sample(sample_p)
        assert em.flush(timeout_s=2.0) is True
        assert mode["posts"] == 3
        assert em.revision_conflicts_retried == 2
        assert em.sample_errors == 1
        assert em.last_error == "http_409:revision_conflict"

        # 409 idempotency_key_conflict is NOT retried
        mode["behavior"] = "idem_conflict"
        mode["posts"] = 0
        em.enqueue_sample(dict(sample_p, idempotency_key="fault-run:sample:2:servo_telemetry"))
        assert em.flush(timeout_s=2.0) is True
        assert mode["posts"] == 1
        assert em.sample_errors == 2
        assert em.last_error == "http_409:idempotency_key_conflict"

        # 500 internal_error is recorded cleanly and emitter remains healthy for subsequent terminal receipt
        mode["behavior"] = "server_500"
        mode["posts"] = 0
        em.enqueue_sample(dict(sample_p, idempotency_key="fault-run:sample:3:servo_telemetry"))
        assert em.flush(timeout_s=2.0) is True
        assert em.sample_errors == 3

        mode["behavior"] = "ok"
        em.enqueue_terminal(
            {
                "schema_version": SERVO_RECEIPT_SCHEMA,
                "receipt_kind": "terminal",
                "event_type": "servo_stopped",
                "run_id": "fault-run",
                "workcell_id": "chess_bench",
                "sim": True,
                "supervised_enable": False,
                "idempotency_key": "fault-run:terminal:servo_stopped",
            }
        )
        assert em.flush(timeout_s=2.0) is True
        assert em.terminal_receipts_emitted == 1
        assert em.terminal_receipt_errors == 0
        em.close(drain_timeout_s=0.5)
    finally:
        faulty.shutdown()
        faulty.server_close()
        ft.join(timeout=3)

    # 2. Blackholed/hung socket: servo steps stay strictly non-blocking and sample overflow drops oldest without losing terminal lane
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    blackhole_port = listener.getsockname()[1]
    accepted_conns: list[socket.socket] = []
    stop_accept = threading.Event()

    def _accept_and_hang() -> None:
        listener.settimeout(0.05)
        while not stop_accept.is_set():
            try:
                conn, _ = listener.accept()
                accepted_conns.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break

    at = threading.Thread(target=_accept_and_hang, daemon=True)
    at.start()
    try:
        arm, _bus = _make_ready_arm(tmp_path)
        arm.connect()
        clk = _FakeClock(900.0)
        servo = SO101ContinuousServo(
            arm,
            config=ServoConfig(
                control_hz=50.0,
                gyroidd_url=f"http://127.0.0.1:{blackhole_port}",
                gyroidd_emit_interval_s=0.0,
                gyroidd_timeout_s=0.15,
            ),
            clock=clk,
        )
        t0 = time.monotonic()
        servo.start(run_loop=False)
        for seq in range(1, 45):
            servo.submit_intent(_intent(seq=seq, t=clk.advance(0.02), rel_pos_m=(0.0, 0.0, 0.0), grip_norm=0.5))
            servo.step(clk.advance(0.002))
        loop_elapsed = time.monotonic() - t0
        assert loop_elapsed < 1.0  # 44 servo ticks never stalled on hung socket!

        t_stop = time.monotonic()
        stopped = servo.stop()
        assert (time.monotonic() - t_stop) < 0.75  # bounded stop drain even on hung socket
        assert stopped["stats"]["samples_dropped"] >= 1
    finally:
        stop_accept.set()
        for c in accepted_conns:
            try:
                c.close()
            except OSError:
                pass
        listener.close()
        at.join(timeout=2)

    # 3. Minimal SimpleNamespace mock compatibility for unbound _emit_receipt and _AsyncGyroiddEmitter._post
    received: list[dict[str, Any]] = []
    fake = Obj(
        _emitter=None,
        _receipt_hook=received.append,
        _run_id="offline-check",
        config=Obj(gyroidd_workcell_id="chess_bench"),
        is_sim=True,
        _supervised_enable=False,
    )
    snap = Obj(
        state="idle",
        timestamp_monotonic_s=0.0,
        to_dict=lambda: dict.fromkeys(
            "timestamp_wall_s timestamp_monotonic_s state reason_code tick_index active_source_id "
            "modality intended_tcp_m feasible_tcp_m measured_tcp_m intended_grip feasible_grip "
            "measured_grip clamped_reason".split()
        ),
    )
    SO101ContinuousServo._emit_receipt(fake, "servo_stopped", snap, force=True)
    em_mock = Obj(
        endpoint="http://127.0.0.1/v1/workcells/chess_bench/receipts/servo",
        token=None,
        timeout_s=1,
        _stats_lock=threading.Lock(),
        error_count=0,
        emitted_count=0,
    )
    with patch("urllib.request.urlopen") as transport:
        _AsyncGyroiddEmitter._post(em_mock, received[0])
        req = transport.call_args.args[0]
        hdrs_ci = {k.lower(): v for k, v in req.headers.items()}
        assert hdrs_ci["x-gyroid-idempotency-key"] == "offline-check:terminal:servo_stopped"
        assert hdrs_ci["x-gyroid-expected-revision"] == "0"
        assert hdrs_ci["x-gyroid-actor-id"] == "sim2claw.control.servo.sim"
        assert hdrs_ci["x-gyroid-interface"] == "sim2claw_control_servo"
        assert hdrs_ci["x-gyroid-authority-tier"] == "simulation"
        body_obj = json.loads(req.data.decode("utf-8"))
        assert body_obj["execution_domain"] == "simulation"
        assert body_obj["pickup_inferred"] is False
        assert body_obj["score_inferred"] is False
        assert em_mock.emitted_count == 1
        assert em_mock.error_count == 0

