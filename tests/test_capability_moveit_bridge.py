"""The MoveIt bridge's HTTP surface, exercised with a fake backend (no ROS).

``ros2/moveit_bridge_http.py`` is stdlib only; ``sim2claw_moveit_bridge.py``
plugs its rclpy backend into the same server. These tests check that a web
page cannot reach the bridge (Host / Origin / Content-Type checks), that
bodies are bounded, that ``/scene`` cannot be wiped by an empty request and
that client-controlled time and effort values are clamped.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import threading
from pathlib import Path

import pytest

BRIDGE_HTTP = Path(__file__).resolve().parents[1] / "ros2" / "moveit_bridge_http.py"


def _load():
    spec = importlib.util.spec_from_file_location("moveit_bridge_http", BRIDGE_HTTP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge_http = _load()


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def health(self):
        return {"ok": True, "arm": "left", "move_group_ready": True}

    def _record(self, name, payload):
        self.calls.append((name, payload))
        return {"success": True, "echo": payload}

    def scene(self, payload):
        return self._record("scene", payload)

    def plan(self, payload):
        if payload.get("raise") == "bridge":
            raise bridge_http.BridgeError(503, "move_group service /plan_kinematic_path is not available")
        return self._record("plan", payload)

    def cartesian(self, payload):
        return self._record("cartesian", payload)

    def ik(self, payload):
        return self._record("ik", payload)


@pytest.fixture()
def bridge():
    backend = FakeBackend()
    server = bridge_http.make_server(backend, 0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield server.server_address[1], backend
    server.shutdown()
    server.server_close()


def _request(port, method, path, body=None, headers=None, host=None, length=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    conn.putheader("Host", host if host is not None else f"127.0.0.1:{port}")
    data = b"" if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    headers = dict(headers or {})
    if method == "POST":
        headers.setdefault("Content-Type", "application/json")
        if length != "omit":
            headers.setdefault("Content-Length", str(len(data) if length is None else length))
    for key, value in headers.items():
        conn.putheader(key, value)
    conn.endheaders()
    if data and length is None:
        conn.send(data)
    response = conn.getresponse()
    status, payload = response.status, json.loads(response.read() or b"{}")
    conn.close()
    return status, payload


def test_health_and_a_well_formed_plan(bridge):
    port, backend = bridge
    assert _request(port, "GET", "/health") == (200, {"ok": True, "arm": "left", "move_group_ready": True})
    status, _ = _request(port, "GET", "/health", host=f"localhost:{port}")
    assert status == 200
    status, payload = _request(port, "POST", "/plan", {"start": [0] * 5, "goal": {"joints": [0] * 5}})
    assert status == 200 and payload["success"]
    assert backend.calls == [("plan", {"start": [0] * 5, "goal": {"joints": [0] * 5}})]
    assert _request(port, "GET", "/nope")[0] == 404
    assert _request(port, "POST", "/nope", {})[0] == 404


@pytest.mark.parametrize(
    "host",
    ["evil.example:{port}", "127.0.0.1", "127.0.0.1:1", "localhost", "[::1]:{port}", ""],
)
def test_foreign_host_headers_are_refused(bridge, host):
    """DNS rebinding: a page on evil.example resolving to 127.0.0.1 keeps its Host."""

    port, backend = bridge
    host = host.format(port=port)
    assert _request(port, "GET", "/health", host=host)[0] == 403
    assert _request(port, "POST", "/scene", {"objects": []}, host=host)[0] == 403
    assert backend.calls == []


def test_browser_origin_is_refused(bridge):
    """A no-cors cross-origin POST from a web page carries an Origin header."""

    port, backend = bridge
    for origin in ("https://evil.example", "null", f"http://127.0.0.1:{port}"):
        status, payload = _request(port, "POST", "/scene", {"objects": []}, headers={"Origin": origin})
        assert status == 403 and not payload["success"]
        assert _request(port, "GET", "/health", headers={"Origin": origin})[0] == 403
    assert backend.calls == []


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data"])
def test_simple_request_content_types_are_refused(bridge, content_type):
    port, backend = bridge
    status, _ = _request(port, "POST", "/scene", {"objects": []}, headers={"Content-Type": content_type})
    assert status == 415 and backend.calls == []
    ok, _ = _request(
        port, "POST", "/scene", {"objects": []}, headers={"Content-Type": "application/json; charset=utf-8"}
    )
    assert ok == 200


def test_body_length_is_required_bounded_and_non_negative(bridge):
    port, backend = bridge
    assert _request(port, "POST", "/scene", length="omit")[0] == 411
    assert _request(port, "POST", "/scene", length=-1)[0] == 400
    assert _request(port, "POST", "/scene", length="abc")[0] == 400
    too_big = bridge_http.MAX_BODY_BYTES + 1
    assert _request(port, "POST", "/scene", length=too_big)[0] == 413
    assert _request(port, "POST", "/scene", b"[1, 2]")[0] == 400  # not an object
    assert _request(port, "POST", "/scene", b"{not json")[0] == 400
    assert backend.calls == []


def test_empty_scene_request_does_not_wipe_the_scene(bridge):
    port, backend = bridge
    status, payload = _request(port, "POST", "/scene", {})
    assert status == 400 and "objects" in payload["error"]
    assert _request(port, "POST", "/scene", {"objects": "all"})[0] == 400
    for path, body in (("/plan", {"start": [0] * 5}), ("/cartesian", {"start": [0] * 5}), ("/ik", {"seed": []})):
        assert _request(port, "POST", path, body)[0] == 400
    assert backend.calls == []
    # an explicit empty list is a deliberate request and is passed through
    assert _request(port, "POST", "/scene", {"objects": []})[0] == 200
    assert backend.calls == [("scene", {"objects": []})]


def test_time_and_effort_values_are_clamped(bridge):
    port, backend = bridge
    body = {
        "start": [0] * 5,
        "goal": {"joints": [0] * 5},
        "planning_time_s": 1e6,
        "attempts": 10_000,
        "timeout_s": -5,
    }
    assert _request(port, "POST", "/plan", body)[0] == 200
    _, sent = backend.calls[-1]
    assert sent["planning_time_s"] == bridge_http.CLAMPS["planning_time_s"][1]
    assert sent["attempts"] == bridge_http.CLAMPS["attempts"][1] and isinstance(sent["attempts"], int)
    assert sent["timeout_s"] == bridge_http.CLAMPS["timeout_s"][0]
    assert _request(port, "POST", "/ik", {"seed": [0] * 5, "position": [0, 0, 1], "ik_timeout_s": 600})[0] == 200
    assert backend.calls[-1][1]["ik_timeout_s"] == bridge_http.CLAMPS["ik_timeout_s"][1]
    for bad in ("soon", None, True, float("nan")):
        assert _request(port, "POST", "/plan", {**body, "timeout_s": bad})[0] == 400


def test_backend_errors_map_to_their_status(bridge):
    port, _ = bridge
    status, payload = _request(port, "POST", "/plan", {"start": [0] * 5, "goal": {}, "raise": "bridge"})
    assert status == 503 and "not available" in payload["error"]


def test_handler_has_a_socket_timeout():
    handler = bridge_http.make_handler(FakeBackend())
    assert handler.timeout == bridge_http.HANDLER_TIMEOUT_S <= 30
