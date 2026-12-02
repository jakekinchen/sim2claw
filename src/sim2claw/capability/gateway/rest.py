"""Loopback REST mirror of the MCP tools."""

from __future__ import annotations

import ipaddress
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote

from .service import CapabilityGatewayService, InvalidArgumentsError, UnknownToolError, UnsupportedSchemaError

CLIENT_HEADER = "X-Sim2claw-Client"
MAX_BODY_BYTES = 1 << 20


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _V6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def make_server(service: CapabilityGatewayService, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    if not _is_loopback(host):
        raise ValueError(f"the gateway REST server binds loopback only, not {host!r}")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _client(self) -> str:
            return self.headers.get(CLIENT_HEADER) or "local"

        def _send(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _guard(self, *, post: bool) -> bool:
            """Reject browser-originated and rebound requests. True when allowed."""

            if self.headers.get("Origin") is not None:
                self._send(403, {"error": "requests with an Origin header are refused"})
                return False
            port = server.server_address[1]
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
            if (self.headers.get("Host") or "").lower() not in allowed:
                self._send(403, {"error": "Host header must be a loopback name with the server port"})
                return False
            if post:
                media = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if media != "application/json":
                    self._send(415, {"error": "Content-Type must be application/json"})
                    return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._guard(post=False):
                return
            if self.path.rstrip("/") == "/v1/tools":
                self._send(200, {"tools": service.list_tools(self._client())})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._guard(post=True):
                return
            prefix = "/v1/tools/"
            if not self.path.startswith(prefix):
                self._send(404, {"error": "not found"})
                return
            tool_name = unquote(self.path[len(prefix):].split("?", 1)[0])
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self._send(400, {"error": "invalid Content-Length"})
                return
            raw = self.rfile.read(length) if length else b""
            try:
                arguments = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                self._send(400, {"error": "body is not valid JSON"})
                return
            try:
                result = service.call(self._client(), tool_name, arguments)
            except UnsupportedSchemaError as exc:
                self._send(404, {"error": str(exc)})
            except UnknownToolError:
                self._send(404, {"error": f"unknown tool: {tool_name}"})
            except InvalidArgumentsError as exc:
                self._send(400, {"error": f"invalid arguments: {exc}"})
            else:
                self._send(403 if result.kind == "refused" else 200, result.outcome.to_json())

    server: ThreadingHTTPServer
    server_class = _V6Server if ":" in host else ThreadingHTTPServer
    server = server_class((host, port), Handler)
    server.daemon_threads = True
    return server
