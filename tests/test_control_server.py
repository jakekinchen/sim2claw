"""Tests for the SO-101 control server, CLI, and rewritten Tailscale gateway."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control import server as control_server
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.cli import run_arm_command
from sim2claw.control.poses import JOINTS

GATEWAY_PATH = Path(__file__).resolve().parents[1] / "tools" / "private_twin" / "gateway.py"


def _load_gateway_module() -> Any:
    spec = importlib.util.spec_from_file_location("sim2claw_private_twin_gateway", GATEWAY_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _http(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    elif isinstance(body, bytes):
        data = body
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=req_headers, method=method)
    try:
        with _OPENER.open(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _extract_positions(arm_dict: dict[str, Any]) -> dict[str, float]:
    return arm_dict.get("positions") or arm_dict.get("user_positions") or {}


def _extract_torque(arm_dict: dict[str, Any]) -> dict[str, bool]:
    raw = arm_dict.get("torque_enabled") or arm_dict.get("torque") or {}
    return {k: bool(v) for k, v in raw.items()}


@pytest.fixture()
def live_control_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(
        control_server,
        "list_cameras",
        lambda: [{"id": "overhead", "name": "Overhead", "available": True}],
    )
    monkeypatch.setattr(
        control_server,
        "capture_jpeg",
        lambda cam_id, timeout_s=2.0: b"\xff\xd8\xff\xd9" if cam_id == "overhead" else None,
    )
    arm = SO101Arm(sim=True, telemetry_root=tmp_path / "telemetry")
    arm.connect()
    srv = control_server.create_server(
        arm, host="127.0.0.1", port=0, board_calibration_path=tmp_path / "board_calibration.json"
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    try:
        yield base, srv, arm
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
        arm.disconnect()


def test_ui_routes_and_status(live_control_server) -> None:
    base, _, _ = live_control_server
    for route in ("/", "/pendant.html", "/operator", "/grab"):
        code, headers, raw = _http(base, route)
        assert code == 200
        assert "text/html" in headers["content-type"]
        text = raw.decode("utf-8")
        assert "SO-101 Control" in text
        assert "E-STOP" in text

    code, _, raw = _http(base, "/api/status")
    assert code == 200
    payload = json.loads(raw)
    assert "arm" in payload
    assert "cameras" in payload and payload["cameras"][0]["id"] == "overhead"
    assert payload["wrist_toggle"]["state"] == "rest"


def test_camera_endpoint_jpeg_and_204(live_control_server) -> None:
    base, _, _ = live_control_server
    code, headers, raw = _http(base, "/api/camera/overhead.jpg")
    assert code == 200
    assert headers["content-type"] == "image/jpeg"
    assert raw == b"\xff\xd8\xff\xd9"

    code2, _, raw2 = _http(base, "/api/camera/busy_cam.jpg")
    assert code2 == 204
    assert raw2 == b""


def test_wake_step_move_unfold_park_sleep(live_control_server) -> None:
    base, _, _ = live_control_server

    code, _, raw = _http(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.05})
    assert code == 200
    data = json.loads(raw)
    assert all(_extract_torque(data["arm"]).values())

    before = _extract_positions(data["arm"])["shoulder_pan"]
    code, _, raw = _http(
        base,
        "/api/step",
        method="POST",
        body={"joint": "shoulder_pan", "delta": 10.0, "duration_s": 0.08},
    )
    assert code == 200
    after = _extract_positions(json.loads(raw)["arm"])["shoulder_pan"]
    assert abs((after - before) - 10.0) < 1.0

    code, _, raw = _http(
        base,
        "/api/move",
        method="POST",
        body={"targets": {"shoulder_pan": 0.0, "gripper": 50.0}, "duration_s": 0.08},
    )
    assert code == 200
    pos = _extract_positions(json.loads(raw)["arm"])
    assert abs(pos["shoulder_pan"]) < 1.0
    assert abs(pos["gripper"] - 50.0) < 1.5

    code, _, raw = _http(base, "/api/unfold", method="POST", body={"duration_s": 0.08})
    assert code == 200
    assert all(_extract_torque(json.loads(raw)["arm"]).values())

    code, _, raw = _http(base, "/api/park", method="POST", body={"duration_s": 0.08, "soft_ramp_s": 0.05})
    assert code == 200
    assert not any(_extract_torque(json.loads(raw)["arm"]).values())

    code, _, _ = _http(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.05})
    assert code == 200
    code, _, raw = _http(base, "/api/sleep", method="POST", body={"soft_ramp_s": 0.05})
    assert code == 200
    assert not any(_extract_torque(json.loads(raw)["arm"]).values())


def test_wrist_toggle_out_and_back_single_joint_only(live_control_server) -> None:
    base, _, _ = live_control_server
    # Start fully asleep
    _http(base, "/api/sleep", method="POST", body={"soft_ramp_s": 0.02})
    start_status = json.loads(_http(base, "/api/status")[2])
    rest_deg = _extract_positions(start_status["arm"])["wrist_roll"]

    # Turn +20 deg with single_joint_only=True
    code, _, raw = _http(base, "/api/wrist_toggle", method="POST", body={"angle_deg": 20.0, "duration_s": 0.08})
    assert code == 200
    out_data = json.loads(raw)
    assert out_data["wrist_toggle"]["state"] == "turned"
    turned_deg = _extract_positions(out_data["arm"])["wrist_roll"]
    assert abs((turned_deg - rest_deg) - 20.0) < 1.0
    torque = _extract_torque(out_data["arm"])
    assert torque["wrist_roll"] is True
    for j in JOINTS:
        if j != "wrist_roll":
            assert torque[j] is False

    # Toggle back to exact rest angle
    code, _, raw = _http(base, "/api/wrist_toggle", method="POST", body={"angle_deg": 20.0, "duration_s": 0.08})
    assert code == 200
    back_data = json.loads(raw)
    assert back_data["wrist_toggle"]["state"] == "rest"
    returned_deg = _extract_positions(back_data["arm"])["wrist_roll"]
    assert abs(returned_deg - rest_deg) < 1.0
    torque_back = _extract_torque(back_data["arm"])
    for j in JOINTS:
        if j != "wrist_roll":
            assert torque_back[j] is False


def test_busy_returns_409_and_estop_bypasses_lock(live_control_server) -> None:
    base, srv, _ = live_control_server
    _http(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02})

    # Hold motion lock to simulate active motion
    assert srv.motion_lock.acquire(blocking=False)
    try:
        code, _, raw = _http(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 5.0, "duration_s": 0.05},
        )
        assert code == 409
        assert json.loads(raw)["error"] == "Arm busy"

        # E-STOP MUST bypass lock and succeed immediately
        code, _, raw = _http(base, "/api/estop", method="POST", body={})
        assert code == 200
        assert not any(_extract_torque(json.loads(raw)["arm"]).values())
    finally:
        srv.motion_lock.release()


def test_async_transfer_and_invalid_square(live_control_server) -> None:
    base, _, _ = live_control_server

    code, _, _ = _http(base, "/api/transfer", method="POST", body={"from_sq": "Z9", "to_sq": "C2"})
    assert code == 400

    code, _, raw = _http(
        base,
        "/api/transfer",
        method="POST",
        body={"from_sq": "C1", "to_sq": "C2", "return_to_park": True, "speed_scale": 15.0},
    )
    assert code == 202
    assert json.loads(raw)["started"] is True

    deadline = time.monotonic() + 10.0
    last_status = None
    while time.monotonic() < deadline:
        last_status = json.loads(_http(base, "/api/status")[2])
        if not last_status["transfer"]["running"] and last_status["last_transfer"] is not None:
            break
        time.sleep(0.05)

    assert last_status is not None
    assert last_status["transfer"]["running"] is False
    assert last_status["transfer"]["error"] is None
    assert last_status["last_transfer"] is not None
    assert last_status["last_transfer"].get("ok", True) is True


def test_async_observed_transfer_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from test_control_observed_transfer import PawnSimArmBus, SimulatedBoardObserver
    from sim2claw.control.board_calibration import load_board_calibration, save_board_calibration

    monkeypatch.setattr(
        control_server,
        "list_cameras",
        lambda: [{"id": "overhead", "name": "Overhead", "available": True}],
    )
    bcal = load_board_calibration()
    cal_path = tmp_path / "board_calibration.json"
    save_board_calibration(bcal, cal_path)

    bus = PawnSimArmBus(bcal, {"C1": (7.0, -4.0)}, closure_shift_mm=(10.5, -2.0))
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "telemetry")
    arm.connect()
    obs = SimulatedBoardObserver(bus)
    srv = control_server.create_server(
        arm,
        host="127.0.0.1",
        port=0,
        board_calibration_path=cal_path,
        observer=obs,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    try:
        code, _, raw = _http(
            base,
            "/api/transfer",
            method="POST",
            body={
                "from_sq": "C1",
                "to_sq": "C2",
                "observed": True,
                "compensate_in_hand": True,
                "return_to_park": True,
                "speed_scale": 100.0,
            },
        )
        assert code == 202
        start_payload = json.loads(raw)
        assert start_payload["started"] is True
        assert start_payload["transfer"]["observed"] is True

        deadline = time.monotonic() + 10.0
        last_status = None
        while time.monotonic() < deadline:
            last_status = json.loads(_http(base, "/api/status")[2])
            if not last_status["transfer"]["running"] and last_status["last_transfer"] is not None:
                break
            time.sleep(0.05)

        assert last_status is not None
        assert last_status["transfer"]["running"] is False
        assert last_status["transfer"]["error"] is None
        receipt = last_status["last_transfer"]
        assert receipt["ok"] is True
        assert receipt["planner"] == "observed_board_ik"
        assert receipt["stage"] == "completed"
        assert receipt["release_compensation_mm"]["applied"] is True
        assert receipt["post_release_verification"]["radial_err_mm"] < 0.5
        assert obs.in_hand_calls == 1
        assert obs.verify_calls == 1
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
        arm.disconnect()


def test_gateway_auth_cookie_and_full_proxy(live_control_server) -> None:
    base, _, _ = live_control_server
    parsed = urllib.parse.urlsplit(base)
    gw_mod = _load_gateway_module()
    gw = gw_mod.create_gateway_server(
        host="127.0.0.1",
        port=0,
        password="turkey",
        upstream_host=parsed.hostname,
        upstream_port=parsed.port,
    )
    t = threading.Thread(target=gw.serve_forever, daemon=True)
    t.start()
    gw_host, gw_port = gw.server_address
    gw_base = f"http://{gw_host}:{gw_port}"

    try:
        # Unauthenticated browser page -> 302 redirect to /login
        code, headers, _ = _http(gw_base, "/")
        assert code == 302
        assert headers["location"].startswith("/login")

        # Unauthenticated API -> 401 JSON
        code, _, raw = _http(gw_base, "/api/status")
        assert code == 401
        assert "error" in json.loads(raw)

        # GET /login renders form
        code, _, raw = _http(gw_base, "/login")
        assert code == 200
        assert b"SO-101 Control" in raw

        # Wrong password rejected
        bad_form = urllib.parse.urlencode({"password": "wrong", "next": "/"}).encode("utf-8")
        code, headers, _ = _http(
            gw_base,
            "/login",
            method="POST",
            body=bad_form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert code == 401
        assert "set-cookie" not in headers

        # Correct password ("turkey") mints signed HttpOnly SameSite=Lax cookie
        ok_form = urllib.parse.urlencode({"password": "turkey", "next": "/"}).encode("utf-8")
        code, headers, _ = _http(
            gw_base,
            "/login",
            method="POST",
            body=ok_form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert code == 302
        assert headers["location"] == "/"
        set_cookie = headers["set-cookie"]
        assert "HttpOnly" in set_cookie
        assert "SameSite=Lax" in set_cookie
        cookie_pair = set_cookie.split(";", 1)[0]
        auth_hdr = {"Cookie": cookie_pair}

        # Tampered cookie rejected
        code, _, _ = _http(gw_base, "/api/status", headers={"Cookie": f"{gw_mod.COOKIE_NAME}=9999999999.deadbeef"})
        assert code == 401

        # Authenticated requests proxy straight through (GET UI, GET status, POST wake, POST estop)
        code, _, raw = _http(gw_base, "/", headers=auth_hdr)
        assert code == 200
        assert b"SO-101 Control" in raw

        code, _, raw = _http(gw_base, "/api/status", headers=auth_hdr)
        assert code == 200
        assert "arm" in json.loads(raw)

        code, _, raw = _http(gw_base, "/api/wake", method="POST", body={"torque_ramp_s": 0.03}, headers=auth_hdr)
        assert code == 200
        assert all(_extract_torque(json.loads(raw)["arm"]).values())

        code, _, raw = _http(gw_base, "/api/estop", method="POST", body={}, headers=auth_hdr)
        assert code == 200
        assert not any(_extract_torque(json.loads(raw)["arm"]).values())

        # Logout clears cookie
        code, headers, _ = _http(gw_base, "/logout", headers=auth_hdr)
        assert code == 302
        assert "Max-Age=0" in headers["set-cookie"]
    finally:
        gw.shutdown()
        gw.server_close()
        t.join(timeout=3)


def test_cli_arm_sim_commands(capsys: pytest.CaptureFixture[str]) -> None:
    rc = run_arm_command(["--sim", "status", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert "wrist_roll" in _extract_positions(data)

    rc = run_arm_command(["step", "wrist_roll", "10", "--single", "--duration", "0.05", "--sim", "--json"])
    assert rc == 0
    stepped = json.loads(capsys.readouterr().out)
    assert _extract_torque(stepped)["wrist_roll"] is True


def test_elbow_30_and_return_button_and_sequence(live_control_server) -> None:
    base, _, _ = live_control_server
    code, _, raw = _http(base, "/")
    assert code == 200
    html = raw.decode("utf-8")
    assert 'id="btn-elbow-30"' in html
    assert "Elbow 30° &amp; Return" in html
    assert "runElbow30AndReturn" in html

    start_status = json.loads(_http(base, "/api/status")[2])
    start_pos = _extract_positions(start_status["arm"])
    start_elbow = start_pos["elbow_flex"]
    raised_elbow = start_elbow - 30.0

    code, _, raw = _http(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.04})
    assert code == 200
    assert all(_extract_torque(json.loads(raw)["arm"]).values())

    code, _, raw = _http(
        base,
        "/api/move",
        method="POST",
        body={"targets": {"elbow_flex": raised_elbow}, "duration_s": 0.08, "hold": True},
    )
    assert code == 200
    raised_pos = _extract_positions(json.loads(raw)["arm"])
    assert abs(raised_pos["elbow_flex"] - raised_elbow) < 1.0
    for joint in JOINTS:
        if joint != "elbow_flex":
            assert abs(raised_pos[joint] - start_pos[joint]) < 0.5

    code, _, raw = _http(
        base,
        "/api/move",
        method="POST",
        body={"targets": {"elbow_flex": start_elbow}, "duration_s": 0.08, "hold": True},
    )
    assert code == 200
    returned_pos = _extract_positions(json.loads(raw)["arm"])
    assert abs(returned_pos["elbow_flex"] - start_elbow) < 1.0

    code, _, raw = _http(
        base,
        "/api/sleep",
        method="POST",
        body={"soft_ramp_s": 0.04, "use_damping": True},
    )
    assert code == 200
    assert not any(_extract_torque(json.loads(raw)["arm"]).values())


def test_status_poll_skips_bus_reads_while_busy_and_caches_cameras(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cam_calls = 0

    def _counted_cams() -> list[dict[str, Any]]:
        nonlocal cam_calls
        cam_calls += 1
        return [{"id": "overhead", "name": "Overhead", "available": True}]

    monkeypatch.setattr(control_server, "list_cameras", _counted_cams)
    arm = SO101Arm(sim=True, telemetry_root=tmp_path / "telemetry")
    arm.connect()
    arm.wake(torque_ramp_s=0.0)
    srv = control_server.create_server(arm, host="127.0.0.1", port=0)

    try:
        # Camera list cached across repeated status snapshots within TTL
        st1 = srv.snapshot_status()
        st2 = srv.snapshot_status()
        assert st1["cameras"] == st2["cameras"]
        assert cam_calls == 1

        start_deg = arm.read_state().positions["elbow_flex"]
        target_deg = start_deg - 25.0
        mid_move = threading.Event()
        release_move = threading.Event()
        writes_seen = 0
        orig_write = arm.bus.write_goal_raw

        def _pause_mid_move(goals: dict[str, int]) -> None:
            nonlocal writes_seen
            orig_write(goals)
            writes_seen += 1
            if writes_seen == 4:
                mid_move.set()
                release_move.wait(timeout=2.0)

        arm.bus.write_goal_raw = _pause_mid_move  # type: ignore[method-assign]
        worker = threading.Thread(
            target=lambda: arm.move_to({"elbow_flex": target_deg}, duration_s=0.2, hz=50.0, hold=True),
            daemon=True,
        )
        worker.start()
        assert mid_move.wait(timeout=2.0)

        bus_reads = 0
        orig_pos = arm.bus.read_positions_raw
        orig_tel = arm.bus.read_telemetry

        def _count_pos() -> dict[str, int]:
            nonlocal bus_reads
            bus_reads += 1
            return orig_pos()

        def _count_tel() -> dict[str, dict[str, float | int]]:
            nonlocal bus_reads
            bus_reads += 1
            return orig_tel()

        arm.bus.read_positions_raw = _count_pos  # type: ignore[method-assign]
        arm.bus.read_telemetry = _count_tel  # type: ignore[method-assign]

        snap = srv.snapshot_status()
        assert bus_reads == 0
        assert snap["busy"] is True
        assert snap["arm"]["busy"] is True
        assert snap["arm"]["positions"]["elbow_flex"] != pytest.approx(start_deg, abs=0.05)

        release_move.set()
        worker.join(timeout=2.0)
        assert not worker.is_alive()
    finally:
        srv.server_close()
        arm.disconnect()


def test_calibration_get_trim_recalibrate_and_reset_endpoints(live_control_server) -> None:
    base, srv, _ = live_control_server
    cal_path = srv.board_calibration_path
    assert cal_path is not None

    # GET /api/calibration returns baseline schema + passing audit + stale Polycam discrepancy
    code, _, raw = _http(base, "/api/calibration")
    assert code == 200
    initial = json.loads(raw)
    assert initial["ok"] is True
    assert initial["calibration"]["schema"] == "sim2claw.board_calibration.v1"
    assert initial["audit"]["ok"] is True
    assert initial["audit"]["stale_polycam_discrepancy"]["c1"]["xy_mm"] > 90.0
    orig_c2 = list(initial["calibration"]["board"]["origin_c2_world_m"])
    orig_yaw = float(initial["calibration"]["robot_in_board_frame"]["left_base_yaw_rel_rank_deg"])

    # POST /api/calibration/trim within bounds succeeds, updates robot_in_board_frame, and persists to disk
    code, _, raw = _http(
        base,
        "/api/calibration/trim",
        method="POST",
        body={"df_mm": 4.0, "dr_mm": -3.0, "dz_mm": 1.5, "dyaw_deg": 2.0, "reason": "http_trim"},
    )
    assert code == 200
    trimmed = json.loads(raw)
    assert trimmed["ok"] is True
    assert trimmed["audit"]["ok"] is True
    assert trimmed["calibration"]["board"]["origin_c2_world_m"] != orig_c2
    assert trimmed["calibration"]["robot_in_board_frame"]["left_base_yaw_rel_rank_deg"] == pytest.approx(
        orig_yaw - 2.0, abs=1e-3
    )
    assert cal_path.exists()
    persisted_before_bad = cal_path.read_text(encoding="utf-8")

    # Out-of-bounds trim fails closed with 400 and does NOT mutate persisted file
    code, _, raw = _http(
        base,
        "/api/calibration/trim",
        method="POST",
        body={"df_mm": 50.0, "dr_mm": 0.0, "reason": "too_big"},
    )
    assert code == 400
    assert "error" in json.loads(raw)
    assert cal_path.read_text(encoding="utf-8") == persisted_before_bad

    # POST /api/calibration/trim with reset=true restores baseline
    code, _, raw = _http(base, "/api/calibration/trim", method="POST", body={"reset": True})
    assert code == 200
    reset_resp = json.loads(raw)
    assert reset_resp["ok"] is True
    assert reset_resp["reset"] is True
    assert reset_resp["calibration"]["board"]["origin_c2_world_m"] == pytest.approx(orig_c2, abs=1e-9)

    # POST /api/calibration/recalibrate fits rigid 2D correspondence shift
    from sim2claw.control.board_calibration import baseline_board_calibration

    bcal = baseline_board_calibration()
    synth = bcal.apply_board_delta(df_mm=6.0, dr_mm=-4.0, dyaw_deg=3.0)
    pairs_payload = [
        {
            "expected_fr_mm": list(bcal.world_to_board_mm(bcal.square_center_world(sq))[:2]),
            "observed_fr_mm": list(bcal.world_to_board_mm(synth.square_center_world(sq))[:2]),
        }
        for sq in ("A1", "H1", "C2", "F6")
    ]
    code, _, raw = _http(
        base,
        "/api/calibration/recalibrate",
        method="POST",
        body={"pairs": pairs_payload, "allow_rotation": True},
    )
    assert code == 200
    rec = json.loads(raw)
    assert rec["ok"] is True
    assert rec["fit"]["df_mm"] == pytest.approx(6.0, abs=0.05)
    assert rec["fit"]["dr_mm"] == pytest.approx(-4.0, abs=0.05)
    assert rec["fit"]["dyaw_deg"] == pytest.approx(3.0, abs=0.05)
    assert rec["fit"]["max_residual_mm"] < 0.1

    # Outlier correspondence rejected with 400 without mutating persisted calibration
    persisted_ok = cal_path.read_text(encoding="utf-8")
    bad_pairs = [dict(p) for p in pairs_payload]
    bad_pairs[0]["observed_fr_mm"] = [bad_pairs[0]["observed_fr_mm"][0] + 20.0, bad_pairs[0]["observed_fr_mm"][1]]
    code, _, raw = _http(
        base,
        "/api/calibration/recalibrate",
        method="POST",
        body={"pairs": bad_pairs, "allow_rotation": True},
    )
    assert code == 400
    assert "error" in json.loads(raw)
    assert cal_path.read_text(encoding="utf-8") == persisted_ok


class _LiveModeMockBus(MockArmBus):
    """Offline MockArmBus reporting mode='live' without touching any serial device."""

    mode = "live"


def test_live_transfer_defaults_unobserved_and_honors_explicit_observed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(control_server, "list_cameras", lambda: [])
    called_direct: list[tuple[str, str]] = []
    called_observed: list[tuple[str, str]] = []

    def _fake_run_transfer(arm, *, from_sq, to_sq, **kwargs):
        called_direct.append((from_sq, to_sq))
        return {"ok": True, "planner": "direct_ik", "from_sq": from_sq, "to_sq": to_sq}

    def _fake_run_observed_transfer(arm, *, from_sq, to_sq, **kwargs):
        called_observed.append((from_sq, to_sq))
        return {"ok": True, "planner": "observed_board_ik", "from_sq": from_sq, "to_sq": to_sq}

    monkeypatch.setattr(control_server, "run_transfer", _fake_run_transfer)
    monkeypatch.setattr(control_server, "run_observed_transfer", _fake_run_observed_transfer)

    bus = _LiveModeMockBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path / "tel")
    arm.connect()
    srv = control_server.create_server(
        arm,
        host="127.0.0.1",
        port=0,
        start_camera_streams=False,
        board_calibration_path=tmp_path / "board_cal.json",
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    try:
        # 1. Default POST /api/transfer on mode="live" MUST default to observed=False
        code, _, raw = _http(base, "/api/transfer", method="POST", body={"from_sq": "C1", "to_sq": "C2"})
        assert code == 202
        start1 = json.loads(raw)
        assert start1["transfer"]["observed"] is False

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = json.loads(_http(base, "/api/status")[2])
            if not st["transfer"]["running"] and st["last_transfer"] is not None:
                break
            time.sleep(0.02)
        assert called_direct == [("C1", "C2")]
        assert called_observed == []
        assert srv.camera_streams == {}

        # 2. Explicit observed=True is still honored
        code, _, raw = _http(
            base,
            "/api/transfer",
            method="POST",
            body={"from_sq": "C2", "to_sq": "C1", "observed": True},
        )
        assert code == 202
        start2 = json.loads(raw)
        assert start2["transfer"]["observed"] is True

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = json.loads(_http(base, "/api/status")[2])
            if not st["transfer"]["running"] and st["last_transfer"]["from_sq"] == "C2":
                break
            time.sleep(0.02)
        assert called_observed == [("C2", "C1")]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
        arm.disconnect()


def test_estop_returns_409_on_motion_endpoints_until_wake_clears_it(live_control_server) -> None:
    base, srv, arm = live_control_server

    # Trigger E-STOP
    code, _, raw = _http(base, "/api/estop", method="POST", body={})
    assert code == 200
    assert json.loads(raw)["arm"]["estop_triggered"] is True
    assert arm.is_estop_active() is True

    # Every motion endpoint MUST reject with HTTP 409 and estop_triggered=True
    motion_requests = [
        ("/api/step", {"joint": "shoulder_pan", "delta": 5.0, "duration_s": 0.05}),
        ("/api/move", {"targets": {"shoulder_pan": 0.0}, "duration_s": 0.05}),
        ("/api/unfold", {"duration_s": 0.05}),
        ("/api/park", {"duration_s": 0.05, "soft_ramp_s": 0.02}),
        ("/api/wrist_toggle", {"angle_deg": 20.0, "duration_s": 0.05}),
        ("/api/transfer", {"from_sq": "C1", "to_sq": "C2", "speed_scale": 10.0}),
        ("/api/servo/start", {"control_hz": 30.0, "run_loop": False}),
    ]
    for path, body in motion_requests:
        code, _, raw = _http(base, path, method="POST", body=body)
        assert code == 409, f"{path} returned {code} instead of 409"
        err = json.loads(raw)
        assert err["estop_triggered"] is True
        assert "WAKE" in err["error"]

    # /api/servo/start rejected BEFORE instantiating SO101ContinuousServo
    assert srv._servo is None

    # /api/sleep and /api/estop continue to work normally while E-STOP is latched
    code, _, _ = _http(base, "/api/sleep", method="POST", body={"soft_ramp_s": 0.02})
    assert code == 200
    code, _, _ = _http(base, "/api/estop", method="POST", body={})
    assert code == 200

    # /api/wake clears E-STOP and restores normal motion
    code, _, raw = _http(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02})
    assert code == 200
    assert json.loads(raw)["arm"]["estop_triggered"] is False
    assert arm.is_estop_active() is False

    code, _, _ = _http(
        base,
        "/api/step",
        method="POST",
        body={"joint": "shoulder_pan", "delta": 5.0, "duration_s": 0.05},
    )
    assert code == 200


def test_server_lazy_servo_and_lazy_camera_streams_with_idle_reaper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from sim2claw.control.cameras import CameraFrame

    created_streams: list[Any] = []

    class _FakeLazyStream:
        def __init__(self, camera_id: str) -> None:
            self.camera_id = camera_id
            self.role = "Overhead" if camera_id == "logitech_overhead" else "Wrist"
            self.is_running = False
            self.start_calls = 0
            self.stop_calls = 0
            self._frame = CameraFrame(
                camera_id=camera_id,
                seq=1,
                t_recv_mono=time.monotonic(),
                t_exposure_mono=time.monotonic() - 0.05,
                t_wall=time.time(),
                jpeg=b"\xff\xd8\xff\xd9",
            )
            created_streams.append(self)

        def start(self, *, wait_first_s: float = 0.0) -> bool:
            self.start_calls += 1
            self.is_running = True
            return True

        def stop(self) -> None:
            self.stop_calls += 1
            self.is_running = False

        def latest_frame(self, *, max_age_s: float | None = None) -> CameraFrame | None:
            return self._frame if self.is_running else None

        def wait_for_fresh_frame(self, *args: Any, **kwargs: Any) -> CameraFrame | None:
            return self._frame if self.is_running else None

        def status(self) -> dict[str, Any]:
            return {
                "camera_id": self.camera_id,
                "role": self.role,
                "running": self.is_running,
                "shared_stream": True,
                "recording": False,
                "fps": 10.0,
            }

    monkeypatch.setattr(control_server, "SharedCameraStream", _FakeLazyStream)
    monkeypatch.setattr(
        control_server,
        "list_cameras",
        lambda: [
            {"id": "logitech_overhead", "name": "Overhead"},
            {"id": "innomaker_312", "name": "Wrist"},
        ],
    )

    arm = SO101Arm(bus=_LiveModeMockBus(), telemetry_root=tmp_path / "tel")
    arm.connect()
    srv = control_server.create_server(
        arm,
        host="127.0.0.1",
        port=0,
        camera_idle_timeout_s=0.18,
        board_calibration_path=tmp_path / "board_cal.json",
    )
    # Neither camera streams nor SO101ContinuousServo are eagerly instantiated on __init__
    assert srv._servo is None
    assert srv.camera_streams == {}
    assert created_streams == []

    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    try:
        # GET /api/status does NOT trigger lazy servo or camera stream creation
        code, _, raw = _http(base, "/api/status")
        assert code == 200
        st = json.loads(raw)
        assert st["servo"]["state"] == "disarmed"
        assert st["camera_streams"] == {}
        assert srv._servo is None
        assert created_streams == []

        # Requesting /api/camera/<id>.jpg lazily starts that camera stream
        code, headers, raw = _http(base, "/api/camera/logitech_overhead.jpg")
        assert code == 200
        assert raw == b"\xff\xd8\xff\xd9"
        assert headers["x-stream-shared"] == "1"
        assert len(created_streams) == 1
        assert created_streams[0].camera_id == "logitech_overhead"
        assert created_streams[0].start_calls == 1

        # Requesting /api/camera/<id>/stream (HEAD) lazily starts that stream too
        code, headers, _ = _http(base, "/api/camera/innomaker_312/stream", method="HEAD")
        assert code == 200
        assert "multipart/x-mixed-replace" in headers["content-type"]
        assert len(created_streams) == 2
        assert created_streams[1].camera_id == "innomaker_312"

        # Idle timeout automatically stops both streams so idle CPU stays ~0%
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not srv.camera_streams and all(s.stop_calls >= 1 for s in created_streams):
                break
            time.sleep(0.03)
        assert srv.camera_streams == {}
        assert all(s.stop_calls == 1 and not s.is_running for s in created_streams)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
        arm.disconnect()


def test_ui_vision_assist_estop_pill_and_no_auto_feed_polling(live_control_server) -> None:
    base, _, _ = live_control_server
    code, _, raw = _http(base, "/")
    assert code == 200
    html = raw.decode("utf-8")

    # Vision Assist toggle defaults OFF and wires observed: visionAssist
    assert 'id="btn-vision-assist"' in html
    assert 'aria-pressed="false">Vision Assist: OFF</button>' in html
    assert "observed: visionAssist" in html

    # E-STOP pill indicator renders critical E-STOP badge
    assert "arm.estop_triggered" in html
    assert '"E-STOP"' in html

    # Live Feeds default OFF and no top-level auto-start polling loop
    assert 'id="btn-feeds-toggle"' in html
    assert 'aria-pressed="false">Live Feeds: OFF</button>' in html
    assert "let feedsActive = false" in html
    assert "for (const f of PRIMARY_FEEDS) runFeedLoop(f);" not in html




def test_shadow_release_xy_requires_observed_wrist_and_preserves_measurement(live_control_server, monkeypatch):
    base, srv, _ = live_control_server
    seen = []
    def collect(arm, **kwargs):
        seen.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(control_server, "run_observed_transfer", collect)
    monkeypatch.setattr(srv, "get_or_start_camera_stream", lambda *args: (None, None))
    request = dict(from_sq="C1", to_sq="C2", observed=True, use_wrist=True, shadow_release_xy=True)
    for invalid in (dict(observed=False), dict(use_wrist=False), dict(compensate_in_hand=False),
                    dict(shadow_release_xy="false")):
        assert _http(base, "/api/transfer", method="POST", body={**request, **invalid})[0] == 400
    assert not seen
    code, _, raw = _http(base, "/api/transfer", method="POST", body=request)
    assert code == 202 and json.loads(raw)["transfer"]["shadow_release_xy"]
    deadline = time.monotonic() + 3.0
    while not seen and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(seen) == 1
    assert seen[0]["shadow_release_xy"] and seen[0]["use_wrist"] and seen[0]["compensate_in_hand"]


def test_camera_snapshot_never_reuses_expired_frame(live_control_server, monkeypatch):
    from sim2claw.control.cameras import SharedCameraStream

    base, srv, _ = live_control_server
    stream = SharedCameraStream("innomaker_833", manual_push=True)
    stream.start()
    monkeypatch.setattr(srv, "get_or_start_camera_stream", lambda _: (stream, False))
    path = "/api/camera/innomaker_833.jpg"
    try:
        # Expired by receive time: fallback wait must not return the stale cached frame.
        stream.push_frame(b"stale", t_recv_mono=time.monotonic() - 60)
        assert _http(base, path)[0] == 204
        # Recently received but buffered with an expired exposure timestamp -> 204.
        stream.push_frame(b"buffered", t_exposure_mono=time.monotonic() - 60)
        assert _http(base, path)[0] == 204
        # Invalid future exposure timestamp (negative age) -> 204.
        stream.push_frame(b"future", t_exposure_mono=time.monotonic() + 5.0)
        assert _http(base, path)[0] == 204
        # Valid fresh frame -> 200 with exact bytes.
        stream.push_frame(b"fresh")
        code, headers, body = _http(base, path)
        assert code == 200
        assert body == b"fresh"
        assert headers["x-camera-id"] == "innomaker_833"
    finally:
        stream.stop()
