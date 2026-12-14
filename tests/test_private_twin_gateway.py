"""Security and authority-split tests for tools/private_twin/gateway.py.

Verifies:
- Loopback-only binding.
- Default viewer mode stays strictly read-only (`/` hides execution UI;
  `/operator` and all execute endpoints return 403).
- Distinct operator password is required (`operator_password != viewer_password`).
- Viewer password alone NEVER grants motion or unlocks operator mode.
- Rate-limited operator unlock + sliding session TTL.
- Allowlisted Pendant execute endpoints route strictly through local Studio's
  `PendantPhysicalExecutor` -> `SO101PhysicalGateway`, with NO general proxy to
  Studio (`/api/catalog`, `/api/orchestrator`, `/api/recorder/*` stay 403).
- Locking operator revokes the token and immediately forwards E-STOP upstream.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sim2claw.pendant_executor import PendantPhysicalExecutor
from sim2claw.pendant_studio import PendantKinematicsService, _sim_rad_to_physical_units
from sim2claw.studio_server import StudioServer
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute


REPO_ROOT = Path(__file__).resolve().parents[1]
GATEWAY_PATH = REPO_ROOT / "tools" / "private_twin" / "gateway.py"


def _load_gateway_module() -> Any:
    spec = importlib.util.spec_from_file_location("sim2claw_private_twin_gateway", GATEWAY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CaptureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _viewer_cookie(url: str, password: str) -> str:
    sign_in_url = urllib.parse.urljoin(url, "/viewer/sign-in")
    form = urllib.parse.urlencode({"password": password}).encode()
    opener = urllib.request.build_opener(CaptureRedirect())
    with pytest.raises(urllib.error.HTTPError) as response:
        opener.open(urllib.request.Request(sign_in_url, data=form), timeout=5)
    assert response.value.code == 303
    return response.value.headers["Set-Cookie"].split(";", 1)[0]


def _http_call(
    url: str,
    *,
    method: str = "GET",
    password: str | None = None,
    viewer_cookie: str | None = None,
    operator_token: str | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[int, bytes]:
    headers: dict[str, str] = {}
    if viewer_cookie is not None:
        headers["Cookie"] = viewer_cookie
    elif password is not None:
        headers["Cookie"] = _viewer_cookie(url, password)
    if operator_token is not None:
        headers["X-Sim2Claw-Operator-Token"] = operator_token
    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


@dataclass
class _FakeIdentity:
    follower_calibration_sha256: str = RECALIBRATED_FOLLOWER_PROFILE


class _FakeLeader:
    def __init__(self) -> None:
        self.targets: list[np.ndarray] = []

    def set_target(self, target: np.ndarray) -> None:
        self.targets.append(np.asarray(target, dtype=np.float64).copy())


class _FakeGateway:
    def __init__(self, start_phys: np.ndarray) -> None:
        self.identity = _FakeIdentity()
        self.leader = _FakeLeader()
        self.connected = False
        self.current_phys = np.asarray(start_phys, dtype=np.float64).copy()
        limits_rad = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits
        self.lower_limits = np.rad2deg(limits_rad[:, 0])
        self.upper_limits = np.rad2deg(limits_rad[:, 1])
        self.lower_limits[5] = 0.0
        self.upper_limits[5] = 100.0
        self.release_calls = 0

    def arm_digital_leader(self, *, route: Any, reuse_nearby_retained_goal: bool = True) -> dict[str, Any]:
        del route, reuse_nearby_retained_goal
        self.connected = True
        return {"loaded_settle": [{"position": self.current_phys.tolist()}]}

    def sample(self, elapsed_s: float) -> dict[str, Any]:
        if self.leader.targets:
            cmd = self.leader.targets[-1]
            self.current_phys = self.current_phys + 0.85 * (cmd - self.current_phys)
        return {
            "elapsed_s": elapsed_s,
            "follower_actual_position_degrees": self.current_phys.tolist(),
        }

    def release_with_trace(self) -> dict[str, Any]:
        self.release_calls += 1
        self.connected = False
        from release_fixture import stationary_release
        return stationary_release()

    def close(self) -> None:
        self.connected = False


def test_private_gateway_enforces_loopback_and_distinct_operator_password() -> None:
    gw_mod = _load_gateway_module()

    with pytest.raises(ValueError, match="loopback"):
        gw_mod.create_gateway_server(host="0.0.0.0", port=0, viewer_password="viewer-secret")

    with pytest.raises(ValueError, match="SIM2CLAW_OPERATOR_PASSWORD"):
        gw_mod.create_gateway_server(
            host="127.0.0.1",
            port=0,
            viewer_password="viewer-secret",
            enable_operator_mode=True,
            operator_password="",
        )

    with pytest.raises(ValueError, match="distinct"):
        gw_mod.create_gateway_server(
            host="127.0.0.1",
            port=0,
            viewer_password="same-password",
            enable_operator_mode=True,
            operator_password="same-password",
        )


def test_private_gateway_viewer_mode_blocks_motion_and_general_studio_proxy(
    tmp_path: Path,
) -> None:
    gw_mod = _load_gateway_module()
    studio = StudioServer(("127.0.0.1", 0), repo_root=tmp_path, enable_physical_pendant=True)
    studio_thread = threading.Thread(target=studio.serve_forever, daemon=True)
    studio_thread.start()

    gateway = gw_mod.create_gateway_server(
        host="127.0.0.1",
        port=0,
        viewer_password="viewer-pass-123",
        upstream_host="127.0.0.1",
        upstream_port=studio.server_address[1],
        enable_operator_mode=False,
    )
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()
    try:
        base = f"http://127.0.0.1:{gateway.server_address[1]}"

        # Browser entry renders a form even when HTTP auth prompts are suppressed.
        code, body = _http_call(f"{base}/")
        assert code == 200
        assert b'Viewer password' in body
        assert b'name="username"' not in body
        assert b'private-viewer' not in body

        opener = urllib.request.build_opener(CaptureRedirect())
        for password, expected_status in (("wrong", 401), ("viewer-pass-123", 303)):
            form = urllib.parse.urlencode({"password": password, "entry": "viewer"}).encode()
            with pytest.raises(urllib.error.HTTPError) as error:
                opener.open(urllib.request.Request(f"{base}/viewer/sign-in", data=form), timeout=5)
            assert error.value.code == expected_status
            if expected_status == 401:
                assert not error.value.headers.get("Set-Cookie")
                assert b'Incorrect password' in error.value.read()

        cookie = error.value.headers["Set-Cookie"]
        assert error.value.headers["Location"] == "/"
        assert "HttpOnly; Secure; SameSite=Lax" in cookie
        viewer_cookie = {"Cookie": cookie.split(";", 1)[0]}
        with opener.open(urllib.request.Request(f"{base}/", headers=viewer_cookie), timeout=5) as response:
            assert b'private-viewer' in response.read()
        with pytest.raises(urllib.error.HTTPError) as blocked:
            opener.open(urllib.request.Request(
                f"{base}/api/pendant/execute/drag/start", data=b"{}", headers=viewer_cookie
            ), timeout=5)
        assert blocked.value.code == 403

        # Viewer password opens read-only twin HTML hiding execution controls
        code, body = _http_call(f"{base}/", password="viewer-pass-123")
        assert code == 200
        html = body.decode("utf-8")
        assert 'content="private-viewer"' in html
        assert "#exec-mode-bar, #live-exec-drawer, #estop-btn { display: none !important; }" in html
        assert "Physical cameras" in html
        assert "Solid arm · measured pose" in html

        # /operator is closed when operator mode is disabled
        code, _ = _http_call(f"{base}/operator", password="viewer-pass-123")
        assert code == 403

        # Execute status always reports disabled in viewer mode
        code, body = _http_call(f"{base}/api/pendant/execute/status", password="viewer-pass-123")
        assert code == 200
        status = json.loads(body.decode("utf-8"))
        assert status["enabled"] is False
        assert status["operator_mode_configured"] is False
        assert status["operator_unlocked"] is False

        # All execute POST paths and operator unlock return 403
        for path in (
            "/api/pendant/execute/start",
            "/api/pendant/execute/drag/start",
            "/api/pendant/execute/drag/update",
            "/api/pendant/execute/estop",
            "/api/operator/unlock",
        ):
            code, _ = _http_call(
                f"{base}{path}",
                method="POST",
                password="viewer-pass-123",
                payload={"operator_password": "viewer-pass-123"},
            )
            assert code == 403, f"Expected 403 for {path}, got {code}"

        # No general proxy to Studio endpoints
        for blocked_path in ("/api/catalog", "/api/orchestrator", "/api/project-map", "/index.html"):
            code, _ = _http_call(f"{base}{blocked_path}", password="viewer-pass-123")
            assert code == 403, f"Expected 403 for non-allowlisted {blocked_path}, got {code}"
    finally:
        gateway.shutdown()
        gateway.server_close()
        studio.shutdown()
        studio.server_close()


def test_private_gateway_distinct_operator_mode_unlock_live_drag_and_lock_estop(
    tmp_path: Path, monkeypatch,
) -> None:
    gw_mod = _load_gateway_module()
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    home_rad = boot["home"]["joints_rad"]
    home_tcp = boot["home"]["tcp_xyz_m"]
    home_phys = _sim_rad_to_physical_units(
        np.asarray(home_rad, dtype=np.float64),
        SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits[-1],
    )

    fake_gateways: list[_FakeGateway] = []
    studio = StudioServer(("127.0.0.1", 0), repo_root=tmp_path, enable_physical_pendant=True)
    monkeypatch.setattr("sim2claw.studio_server.PENDANT_HARDWARE_REVIEWED", True)
    live = studio.live_workspace
    live.leases["fixture"] = live.clock() + 30
    # Replace the real hardware factory on Studio's executor with a pure fake gateway
    studio.pendant_executor = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: fake_gateways.append(_FakeGateway(home_phys)) or fake_gateways[-1],
        feedforward_factory=lambda: (None, None),
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
    )
    studio_thread = threading.Thread(target=studio.serve_forever, daemon=True)
    studio_thread.start()

    now = [100.0]
    gateway = gw_mod.create_gateway_server(
        host="127.0.0.1",
        port=0,
        viewer_password="viewer-only-pw",
        upstream_host="127.0.0.1",
        upstream_port=studio.server_address[1],
        enable_operator_mode=True,
        operator_password="distinct-operator-pw",
        operator_ttl_seconds=60.0,
        clock=lambda: now[0],
    )
    gw_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gw_thread.start()
    try:
        base = f"http://127.0.0.1:{gateway.server_address[1]}"

        # Default viewer `/` still hides execution UI even when operator mode is configured
        code, viewer_html = _http_call(f"{base}/", password="viewer-only-pw")
        assert code == 200
        assert 'content="private-viewer"' in viewer_html.decode("utf-8")
        assert "#exec-mode-bar, #live-exec-drawer, #estop-btn { display: none !important; }" in viewer_html.decode("utf-8")

        # Distinct `/operator` entry exposes operator controls (still locked & disarmed)
        code, op_html = _http_call(f"{base}/operator", password="viewer-only-pw")
        assert code == 200
        op_text = op_html.decode("utf-8")
        assert 'content="private-operator"' in op_text
        assert "#exec-mode-bar, #live-exec-drawer, #estop-btn { display: none !important; }" not in op_text

        # Viewer password alone sees disabled status and 403 on drag/start
        code, status_raw = _http_call(f"{base}/api/pendant/execute/status", password="viewer-only-pw")
        assert code == 200
        st = json.loads(status_raw.decode("utf-8"))
        assert st["enabled"] is False
        assert st["operator_auth_required"] is True
        assert st["operator_mode_configured"] is True
        assert st["operator_unlocked"] is False

        code, _ = _http_call(
            f"{base}/api/pendant/execute/drag/start",
            method="POST",
            password="viewer-only-pw",
            payload={"workcell_clear_confirmed": True, "supply_cutoff_ready": True, "live_drag_armed": True, "preview_start_joints_rad": home_rad},
        )
        assert code == 403

        # Viewer password submitted to /api/operator/unlock is explicitly rejected; 5 failures trigger 429 lockout
        for attempt in range(5):
            code, err_raw = _http_call(
                f"{base}/api/operator/unlock",
                method="POST",
                password="viewer-only-pw",
                payload={"operator_password": "viewer-only-pw"},
            )
            assert code == 403, f"Attempt {attempt} expected 403"
        code, _ = _http_call(
            f"{base}/api/operator/unlock",
            method="POST",
            password="viewer-only-pw",
            payload={"operator_password": "distinct-operator-pw"},
        )
        assert code == 429

        # Advance clock past lockout window, then unlock with distinct operator password
        now[0] += 65.0
        code, unlock_raw = _http_call(
            f"{base}/api/operator/unlock",
            method="POST",
            password="viewer-only-pw",
            payload={"operator_password": "distinct-operator-pw"},
        )
        assert code == 200
        unlock = json.loads(unlock_raw.decode("utf-8"))
        assert unlock["ok"] is True
        op_token = unlock["operator_token"]
        assert isinstance(op_token, str) and len(op_token) >= 20

        # General Studio endpoints remain 403 even when operator is unlocked
        for blocked in ("/api/catalog", "/api/orchestrator", "/api/recorder/preflight"):
            code, _ = _http_call(f"{base}{blocked}", password="viewer-only-pw", operator_token=op_token)
            assert code == 403

        # Unlocked operator sees upstream execute enabled=True
        code, st_raw = _http_call(
            f"{base}/api/pendant/execute/status",
            password="viewer-only-pw",
            operator_token=op_token,
        )
        assert code == 200
        st_open = json.loads(st_raw.decode("utf-8"))
        assert st_open["enabled"] is True
        assert st_open["operator_unlocked"] is True

        # A browser signs in once. Reauthenticating on each heartbeat adds
        # unrelated password verification latency to the 400 ms deadline.
        viewer_cookie = _viewer_cookie(base, "viewer-only-pw")
        live.encoder_activity["fixture"] = live.clock()
        live.stream_activity["fixture", "logitech-overhead"] = live.clock()
        # Start live drag through private gateway -> local Studio fake executor
        code, drag_raw = _http_call(
            f"{base}/api/pendant/execute/drag/start",
            method="POST",
            viewer_cookie=viewer_cookie,
            operator_token=op_token,
            payload={
                "workcell_clear_confirmed": True,
                "supply_cutoff_ready": True,
                "live_drag_armed": True,
                "gesture_id": "fake-operator-gesture",
                "live_session_id": "fixture",
                "measured_sample_age_s": 0.05,
                "preview_start_joints_rad": home_rad,
                "speed_percent": 75,
                "use_feedforward": False,
            },
        )
        assert code == 200
        drag_start = json.loads(drag_raw.decode("utf-8"))
        assert drag_start["ok"] is True
        sid = drag_start["execute"]["session_id"]

        upd = drag_start["execute"]
        # Wait briefly for worker thread to finish arming and reach dragging state
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            code, upd_raw = _http_call(
                f"{base}/api/pendant/execute/drag/update",
                method="POST",
                viewer_cookie=viewer_cookie,
                operator_token=op_token,
                payload={
                    "session_id": sid,
                    "gesture_id": "fake-operator-gesture",
                    "seq": time.monotonic_ns(),
                    "ready_token": upd.get("ready_token"),
                    "target_tcp_xyz_m": [home_tcp[0] + 0.015, home_tcp[1], home_tcp[2] + 0.015],
                },
            )
            assert code == 200
            upd = json.loads(upd_raw.decode("utf-8"))["execute"]
            if upd["state"] == "dragging" and upd["drag_updates_accepted"] >= 1:
                break
            time.sleep(0.03)
        assert upd["state"] == "dragging"
        assert upd["drag_updates_accepted"] >= 1

        # Plain viewer WITHOUT operator token cannot lock/revoke the active operator
        code, _ = _http_call(f"{base}/api/operator/lock", method="POST", viewer_cookie=viewer_cookie)
        assert code == 403

        # Operator lock revokes token AND immediately forwards E-STOP upstream (halting live drag!)
        code, lock_raw = _http_call(
            f"{base}/api/operator/lock",
            method="POST",
            viewer_cookie=viewer_cookie,
            operator_token=op_token,
        )
        assert code == 200
        lock_res = json.loads(lock_raw.decode("utf-8"))
        assert lock_res["operator_unlocked"] is False
        assert lock_res["estop_forwarded"] is True

        # Wait for executor to finish releasing torque on fake gateway
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and studio.pendant_executor.is_active():
            time.sleep(0.02)
        final_snap = studio.pendant_executor.snapshot()
        assert final_snap["state"] == "aborted"
        assert final_snap["stop_reason"] == "operator_estop"
        assert final_snap["release_verified"] is True
        assert fake_gateways[-1].release_calls == 1

        # Revoked token is immediately rejected
        code, _ = _http_call(
            f"{base}/api/pendant/execute/estop",
            method="POST",
            password="viewer-only-pw",
            operator_token=op_token,
        )
        assert code == 403

        # Verify TTL expiry auto-revokes operator token
        code, unlock2_raw = _http_call(
            f"{base}/api/operator/unlock",
            method="POST",
            password="viewer-only-pw",
            payload={"operator_password": "distinct-operator-pw"},
        )
        assert code == 200
        token2 = json.loads(unlock2_raw.decode("utf-8"))["operator_token"]
        now[0] += 61.0
        code, _ = _http_call(
            f"{base}/api/pendant/execute/drag/start",
            method="POST",
            password="viewer-only-pw",
            operator_token=token2,
            payload={},
        )
        assert code == 403
    finally:
        studio.pendant_executor.shutdown()
        gateway.shutdown()
        gateway.server_close()
        studio.shutdown()
        studio.server_close()
