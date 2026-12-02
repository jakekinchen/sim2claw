"""Hardened loopback HTTP layer of the sim2claw MoveIt bridge (stdlib only).

``sim2claw_moveit_bridge.py`` plugs its ROS backend into :func:`make_server`;
the tests plug in a fake backend, so everything here runs without ROS.

The bridge only ever listens on 127.0.0.1, but a web page in the user's
browser can still reach a loopback port (a "simple" cross-origin POST, or DNS
rebinding). Clearing the planning scene or granting allowed collisions that
way would make later plans pass through obstacles, so every request must
satisfy all of:

* ``Host`` is ``127.0.0.1:<port>`` or ``localhost:<port>`` (403 otherwise:
  defeats DNS rebinding);
* no ``Origin`` header (403: browsers add one to cross-origin requests);
* ``POST`` bodies are ``Content-Type: application/json`` (415), carry a
  ``Content-Length`` (411) that is a non-negative integer (400) of at most
  :data:`MAX_BODY_BYTES` (413), and decode to a JSON object (400);
* each endpoint's required fields are present (400; ``/scene`` without
  ``objects`` never wipes the scene);
* client-controlled time and effort values are clamped to
  :data:`CLAMPS`.

The socket has a :data:`HANDLER_TIMEOUT_S` read/write timeout.
"""

from __future__ import annotations

import json
import math
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Protocol

HOST = "127.0.0.1"
MAX_BODY_BYTES = 1 << 20
HANDLER_TIMEOUT_S = 10.0
# name -> (lowest, highest) accepted value; out-of-range values are clamped.
CLAMPS: dict[str, tuple[float, float]] = {
    "planning_time_s": (0.1, 30.0),
    "attempts": (1, 10),
    "timeout_s": (0.5, 60.0),
    "ik_timeout_s": (0.01, 5.0),
}
REQUIRED: dict[str, tuple[str, ...]] = {
    "/scene": ("objects",),
    "/plan": ("start", "goal"),
    "/cartesian": ("start", "waypoints"),
    "/ik": ("seed", "position"),
}


class BridgeError(Exception):
    """An error with the HTTP status the bridge should answer with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class Backend(Protocol):
    def health(self) -> dict[str, Any]: ...

    def scene(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def plan(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def cartesian(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def ik(self, payload: dict[str, Any]) -> dict[str, Any]: ...


def sanitize(path: str, payload: Any) -> dict[str, Any]:
    """Check required fields and clamp :data:`CLAMPS` values (returns a copy)."""

    if not isinstance(payload, dict):
        raise BridgeError(400, "body must be a JSON object")
    missing = [key for key in REQUIRED.get(path, ()) if key not in payload]
    if missing:
        raise BridgeError(400, f"{path} requires {missing}")
    if path == "/scene" and not isinstance(payload["objects"], list):
        raise BridgeError(400, "/scene 'objects' must be a list")
    out = dict(payload)
    for key, (low, high) in CLAMPS.items():
        if key not in out:
            continue
        value = out[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise BridgeError(400, f"{key} must be a finite number")
        clamped = min(max(value, low), high)
        out[key] = int(clamped) if isinstance(low, int) else float(clamped)
    return out


def _host_allowed(host: str | None, port: int) -> bool:
    return host in {f"{HOST}:{port}", f"localhost:{port}"}


def make_handler(backend: Backend) -> type[BaseHTTPRequestHandler]:
    routes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "/scene": backend.scene,
        "/plan": backend.plan,
        "/cartesian": backend.cartesian,
        "/ik": backend.ik,
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "sim2claw-moveit-bridge/2"
        timeout = HANDLER_TIMEOUT_S

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _refused(self) -> bool:
            """Answer 403 (and return True) for a request that may come from a browser."""

            port = int(self.server.server_address[1])
            if not _host_allowed(self.headers.get("Host"), port):
                self._send(403, {"success": False, "error": "Host must be the loopback bridge"})
                return True
            if self.headers.get("Origin") is not None:
                self._send(403, {"success": False, "error": "cross-origin requests are refused"})
                return True
            return False

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if self._refused():
                return
            if self.path != "/health":
                self._send(404, {"success": False, "error": f"unknown endpoint {self.path}"})
                return
            try:
                self._send(200, backend.health())
            except Exception as exc:  # report, keep serving
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            if self._refused():
                return
            route = routes.get(self.path)
            if route is None:
                self._send(404, {"success": False, "error": f"unknown endpoint {self.path}"})
                return
            content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if content_type != "application/json":
                self._send(415, {"success": False, "error": "Content-Type must be application/json"})
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._send(411, {"success": False, "error": "Content-Length is required"})
                return
            try:
                length = int(raw_length)
            except ValueError:
                length = -1
            if length < 0:
                self._send(400, {"success": False, "error": "Content-Length must be a non-negative integer"})
                return
            if length > MAX_BODY_BYTES:
                self._send(413, {"success": False, "error": f"body exceeds {MAX_BODY_BYTES} bytes"})
                return
            try:
                payload = sanitize(self.path, json.loads(self.rfile.read(length) or b"null"))
                self._send(200, route(payload))
            except BridgeError as exc:
                self._send(exc.status, {"success": False, "error": str(exc)})
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                self._send(400, {"success": False, "error": f"bad request: {exc!r}"})
            except Exception as exc:  # report, keep serving
                self._send(500, {"success": False, "error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stderr.write(f"[bridge] {self.address_string()} {format % args}\n")

    return Handler


def make_server(backend: Backend, port: int) -> ThreadingHTTPServer:
    """A threading HTTP server for ``backend`` bound to 127.0.0.1:``port``."""

    server = ThreadingHTTPServer((HOST, port), make_handler(backend))
    server.daemon_threads = True
    return server
