#!/usr/bin/env python3
"""Tailnet-only, password-gated private twin viewer & opt-in operator gateway.

Bind only to loopback; expose through Tailscale Serve, never Funnel.

Authority split:
- Default viewer (`/` and `/pendant.html`): protected by `SIM2CLAW_TWIN_PASSWORD`
  and strictly read-only (simulation + live cameras + live measured pose mirror).
  The viewer password alone NEVER grants physical motion.
- Distinct operator entry (`/operator`): closed by default. Requires BOTH
  `--enable-operator-mode` (or `SIM2CLAW_ENABLE_OPERATOR_MODE=1`) AND a distinct
  `SIM2CLAW_OPERATOR_PASSWORD` (`!= SIM2CLAW_TWIN_PASSWORD`), plus explicit
  unlock via `POST /api/operator/unlock` to mint an in-memory operator token
  (`X-Sim2Claw-Operator-Token`). Only the six allowlisted Pendant execute
  endpoints are forwarded to local Studio (`127.0.0.1:4174`), which routes all
  motion through `SO101PhysicalGateway`. No direct serial access and no general
  proxy to Studio exist here.
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import ipaddress
import json
import os
import secrets
import threading
import time
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlsplit


GET_EXACT = {
    "/",
    "/operator",
    "/pendant.html",
    "/pendant.css",
    "/pendant.js",
    "/pendant3d.js",
    "/scene_adapter.js",
    "/api/pendant/bootstrap",
    "/api/scene",
    "/api/live/status",
    "/api/live/state",
}
GET_PREFIXES = ("/vendor/three/", "/scene-assets/", "/assets/branding/")
CAMERAS = {"logitech-overhead", "logitech-workspace", "d405-wrist"}
POST_EXACT = {"/api/pendant/fk", "/api/pendant/ik", "/api/pendant/plan", "/api/live/session"}
OPERATOR_POST_EXACT = {
    "/api/pendant/execute/start",
    "/api/pendant/execute/heartbeat",
    "/api/pendant/execute/release",
    "/api/pendant/execute/estop",
    "/api/pendant/execute/drag/start",
    "/api/pendant/execute/drag/update",
}

OPERATOR_TOKEN_HEADER = "X-Sim2Claw-Operator-Token"
OPERATOR_SESSION_TTL_SECONDS = 900.0
OPERATOR_MAX_FAILED_ATTEMPTS = 5
OPERATOR_LOCKOUT_SECONDS = 60.0
VIEWER_ENTRY_PATHS = {"/", "/pendant.html", "/operator"}
VIEWER_COOKIE = "__Host-sim2claw-viewer"
VIEWER_TTL_SECONDS = 8 * 60 * 60


class PrivateTwinGatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        *,
        viewer_password: str,
        upstream_host: str = "127.0.0.1",
        upstream_port: int = 4174,
        enable_operator_mode: bool = False,
        operator_password: str = "",
        operator_ttl_seconds: float = OPERATOR_SESSION_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        try:
            is_loopback = ipaddress.ip_address(address[0]).is_loopback
        except ValueError:
            is_loopback = address[0] == "localhost"
        if not is_loopback:
            raise ValueError("Private twin gateway must bind only to a loopback address.")
        if not viewer_password:
            raise ValueError("SIM2CLAW_TWIN_PASSWORD is required")
        if enable_operator_mode:
            if not operator_password:
                raise ValueError(
                    "SIM2CLAW_OPERATOR_PASSWORD is required when operator mode is enabled."
                )
            if hmac.compare_digest(operator_password.encode(), viewer_password.encode()):
                raise ValueError(
                    "SIM2CLAW_OPERATOR_PASSWORD must be distinct from SIM2CLAW_TWIN_PASSWORD."
                )
        self.viewer_password = viewer_password
        self.viewer_session_key = secrets.token_bytes(32)
        self.upstream_host = upstream_host
        self.upstream_port = int(upstream_port)
        self.operator_mode_enabled = bool(enable_operator_mode and operator_password)
        self.operator_password = operator_password if self.operator_mode_enabled else ""
        self.operator_ttl_seconds = float(operator_ttl_seconds)
        self.clock = clock

        self._op_lock = threading.Lock()
        self._operator_token: str | None = None
        self._operator_expires_at: float = 0.0
        self._failed_attempts: list[float] = []
        self._locked_until: float = 0.0

        super().__init__(address, Handler)

    def unlock_operator(self, supplied_password: str) -> tuple[bool, dict]:
        if not self.operator_mode_enabled:
            return False, {
                "ok": False,
                "operator_unlocked": False,
                "error": "Operator mode is disabled on this private gateway.",
            }
        now = self.clock()
        with self._op_lock:
            if now < self._locked_until:
                retry_s = int(max(1.0, self._locked_until - now))
                return False, {
                    "ok": False,
                    "operator_unlocked": False,
                    "status_code": 429,
                    "error": f"Too many failed operator unlock attempts. Retry in {retry_s}s.",
                }
            # Explicitly reject the viewer password even as defense-in-depth
            matches_viewer = hmac.compare_digest(
                supplied_password.encode(), self.viewer_password.encode()
            )
            matches_operator = hmac.compare_digest(
                supplied_password.encode(), self.operator_password.encode()
            )
            if not supplied_password or matches_viewer or not matches_operator:
                self._failed_attempts = [t for t in self._failed_attempts if now - t <= OPERATOR_LOCKOUT_SECONDS]
                self._failed_attempts.append(now)
                if len(self._failed_attempts) >= OPERATOR_MAX_FAILED_ATTEMPTS:
                    self._locked_until = now + OPERATOR_LOCKOUT_SECONDS
                    self._failed_attempts.clear()
                return False, {
                    "ok": False,
                    "operator_unlocked": False,
                    "status_code": 403,
                    "error": "Invalid operator password. The viewer password does not grant motion.",
                }
            self._failed_attempts.clear()
            token = secrets.token_urlsafe(32)
            self._operator_token = token
            self._operator_expires_at = now + self.operator_ttl_seconds
            return True, {
                "ok": True,
                "operator_unlocked": True,
                "operator_token": token,
                "ttl_seconds": int(self.operator_ttl_seconds),
            }

    def validate_operator_token(self, token: str | None) -> bool:
        if not self.operator_mode_enabled or not token:
            return False
        now = self.clock()
        with self._op_lock:
            if not self._operator_token or now >= self._operator_expires_at:
                self._operator_token = None
                self._operator_expires_at = 0.0
                return False
            if not hmac.compare_digest(token.encode(), self._operator_token.encode()):
                return False
            self._operator_expires_at = now + self.operator_ttl_seconds
            return True

    def lock_operator(self) -> None:
        with self._op_lock:
            self._operator_token = None
            self._operator_expires_at = 0.0


class Handler(BaseHTTPRequestHandler):
    server: PrivateTwinGatewayServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass  # Camera URLs and headers contain sensitive session tokens.

    def _forward_upstream_json(self, method: str, path: str, body: bytes | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(
            self.server.upstream_host, self.server.upstream_port, timeout=10
        )
        try:
            headers = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed = {"ok": False, "error": "Invalid upstream JSON response"}
            return resp.status, parsed
        finally:
            conn.close()

    def _viewer_signature(self, expires: str) -> str:
        return hmac.digest(self.server.viewer_session_key, expires.encode(), "sha256").hex()

    def _viewer_authenticated(self) -> bool:
        try:
            cookies = SimpleCookie(self.headers.get("Cookie", ""))
            session = cookies.get(VIEWER_COOKIE)
            if session:
                expires, signature = session.value.split(".", 1)
                if int(expires) > self.server.clock() and hmac.compare_digest(
                    signature.encode(), self._viewer_signature(expires).encode()
                ):
                    return True
        except (CookieError, ValueError):
            pass
        return False

    def _show_sign_in(self, *, operator: bool, wrong_password: bool = False) -> None:
        entry = "operator" if operator else "viewer"
        error = '<p role="alert">Incorrect password. Try again.</p>' if wrong_password else ""
        html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Open the private Sim2Claw twin</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; min-height: 100vh; display: grid; place-items: center;
  padding: 24px; background: #f2f4f2; color: #171a1f; font: 16px system-ui, sans-serif; }}
main {{ width: min(100%, 390px); padding: 28px; border: 1px solid #d8ddd8;
  border-radius: 16px; background: #fff; }}
h1 {{ margin: 0 0 12px; font-size: 24px; }}
p {{ margin: 0 0 20px; line-height: 1.45; }}
label {{ display: block; margin-bottom: 6px; font-weight: 600; }}
input, button {{ width: 100%; min-height: 44px; padding: 8px 12px;
  border: 1px solid #818b84; border-radius: 8px; font: inherit; }}
button {{ margin-top: 12px; background: #192a21; color: white; cursor: pointer; }}
[role=alert] {{ color: #a62028; }}
</style></head><body><main>
<h1>Sim2Claw private twin</h1><p>Enter the viewer password to open Studio.</p>
{error}<form method="post" action="/viewer/sign-in">
<input type="hidden" name="entry" value="{entry}">
<label for="password">Viewer password</label>
<input id="password" name="password" type="password" autocomplete="current-password" required>
<button type="submit">Open twin</button>
</form></main></body></html>""".encode()
        self.send_response(401 if wrong_password else 200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(html)

    def _sign_in_viewer(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096 or self.headers.get_content_type() != "application/x-www-form-urlencoded":
                raise ValueError()
            form = parse_qs(self.rfile.read(length).decode(), max_num_fields=2)
        except ValueError:
            self.close_connection = True
            self.reply_json({"error": "Invalid sign-in request"}, 400)
            return
        operator = form.get("entry") == ["operator"]
        password = form.get("password", [""])[0]
        if not hmac.compare_digest(password.encode(), self.server.viewer_password.encode()):
            self._show_sign_in(operator=operator, wrong_password=True)
            return
        expires = str(int(self.server.clock() + VIEWER_TTL_SECONDS))
        session = f"{expires}.{self._viewer_signature(expires)}"
        self.send_response(303)
        self.send_header("Location", "/operator" if operator else "/")
        self.send_header("Set-Cookie", f"{VIEWER_COOKIE}={session}; Path=/; Max-Age={VIEWER_TTL_SECONDS}; HttpOnly; Secure; SameSite=Lax")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def handle_request(self):
        path = urlsplit(self.path).path
        if path == "/viewer/sign-in" and self.command == "POST":
            self._sign_in_viewer()
            return
        if not self._viewer_authenticated():
            if self.command == "GET" and path in VIEWER_ENTRY_PATHS:
                self._show_sign_in(operator=path == "/operator")
            else:
                self.close_connection = True
                self.reply_json({"error": "Viewer sign-in required"}, 401)
            return
        op_token = self.headers.get(OPERATOR_TOKEN_HEADER, "").strip()
        op_authorized = self.server.validate_operator_token(op_token)

        # Operator unlock / lock endpoints (handled locally; never forwarded as raw proxy)
        if path == "/api/operator/unlock" and self.command == "POST":
            if self.headers.get_content_type() != "application/json":
                self.reply_json({"ok": False, "error": "JSON required"}, 415)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > 4096:
                self.reply_json({"ok": False, "error": "Request too large"}, 413)
                return
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError()
                supplied_op = str(payload.get("operator_password") or "")
            except (ValueError, TypeError):
                self.reply_json({"ok": False, "error": "Invalid unlock request"}, 400)
                return
            ok, result = self.server.unlock_operator(supplied_op)
            status = 200 if ok else int(result.pop("status_code", 403))
            self.reply_json(result, status)
            return

        if path == "/api/operator/lock" and self.command == "POST":
            if not op_authorized:
                self.reply_json(
                    {
                        "ok": False,
                        "operator_unlocked": False,
                        "error": "Operator session is not unlocked.",
                    },
                    403,
                )
                return
            self.server.lock_operator()
            estop_forwarded = False
            if self.server.operator_mode_enabled:
                try:
                    self._forward_upstream_json("POST", "/api/pendant/execute/estop")
                    estop_forwarded = True
                except (OSError, http.client.HTTPException):
                    pass
            self.reply_json(
                {
                    "ok": True,
                    "operator_unlocked": False,
                    "estop_forwarded": estop_forwarded,
                }
            )
            return

        # Execute status: viewer password alone ALWAYS sees disabled; unlocked operator sees upstream status
        if path == "/api/pendant/execute/status" and self.command == "GET":
            if not op_authorized:
                self.reply_json(
                    {
                        "ok": True,
                        "enabled": False,
                        "physical_authority": False,
                        "state": "disabled",
                        "operator_auth_required": True,
                        "operator_unlocked": False,
                        "operator_mode_configured": self.server.operator_mode_enabled,
                    }
                )
                return
            try:
                status, upstream = self._forward_upstream_json("GET", "/api/pendant/execute/status")
                upstream["operator_auth_required"] = True
                upstream["operator_unlocked"] = True
                upstream["operator_mode_configured"] = True
                self.reply_json(upstream, status)
            except (OSError, http.client.HTTPException):
                self.reply_json(
                    {"ok": False, "error": "Local Studio upstream unavailable"}, 502
                )
            return

        # Allowlisted physical motion endpoints: require distinct unlocked operator token
        if path in OPERATOR_POST_EXACT and self.command == "POST":
            if not self.server.operator_mode_enabled or not op_authorized:
                self.reply_json(
                    {
                        "ok": False,
                        "enabled": False,
                        "physical_authority": False,
                        "error": (
                            "Distinct operator unlock is required for physical motion. "
                            "The viewer password alone does not grant motion."
                        ),
                    },
                    403,
                )
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > 65536:
                self.reply_json({"ok": False, "error": "Request too large"}, 413)
                return
            if path != "/api/pendant/execute/estop" and self.headers.get_content_type() != "application/json":
                self.reply_json({"ok": False, "error": "JSON required"}, 415)
                return
            body = self.rfile.read(length) if length else None
            try:
                status, upstream = self._forward_upstream_json("POST", path, body=body)
                self.reply_json(upstream, status)
            except (OSError, http.client.HTTPException):
                self.reply_json(
                    {"ok": False, "error": "Local Studio upstream unavailable"}, 502
                )
            return

        if path == "/operator" and self.command == "GET" and not self.server.operator_mode_enabled:
            self.reply_json(
                {"error": "Operator mode is disabled on this private gateway."}, 403
            )
            return

        # Standard observation & simulation allowlist (strictly NO general proxy to Studio)
        camera = path.removeprefix("/api/live/cameras/").removesuffix(".mjpeg")
        camera_ok = path == f"/api/live/cameras/{camera}.mjpeg" and camera in CAMERAS
        get_ok = (
            path in GET_EXACT
            or any(
                path.startswith(p) and ".." not in path and "%" not in path
                for p in GET_PREFIXES
            )
            or camera_ok
        )
        if not ((self.command == "GET" and get_ok) or (self.command == "POST" and path in POST_EXACT)):
            self.reply_json({"error": "Endpoint unavailable"}, 403)
            return
        if self.command == "POST" and self.headers.get_content_type() != "application/json":
            self.reply_json({"error": "JSON required"}, 415)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > 65536:
            self.reply_json({"error": "Request too large"}, 413)
            return
        body = self.rfile.read(length) if length else None
        if path == "/api/live/session":
            try:
                payload = json.loads(body or b"{}")
                if (
                    not isinstance(payload, dict)
                    or payload.get("action") not in ("start", "stop")
                    or set(payload) - {"action", "session_id"}
                ):
                    raise ValueError()
            except (ValueError, TypeError):
                self.reply_json({"error": "Invalid session request"}, 400)
                return

        conn = http.client.HTTPConnection(
            self.server.upstream_host, self.server.upstream_port, timeout=10
        )
        try:
            is_operator_entry = path == "/operator"
            target = "/pendant.html" if path in ("/", "/operator") else self.path
            conn.request(
                self.command,
                target,
                body=body,
                headers={"Content-Type": "application/json"} if body else {},
            )
            resp = conn.getresponse()
            html = None
            if path in ("/", "/operator", "/pendant.html") and resp.status == 200:
                raw_html = resp.read()
                if is_operator_entry and self.server.operator_mode_enabled:
                    # Distinct private operator surface: expose operator unlock drawer (still disarmed by default)
                    html = raw_html.replace(
                        b"</head>",
                        b'<meta name="sim2claw-gateway-entry" content="private-operator"></head>',
                    )
                else:
                    # Default private viewer surface: hide all physical execution & E-STOP controls
                    html = raw_html.replace(
                        b"</head>",
                        b'<meta name="sim2claw-gateway-entry" content="private-viewer">'
                        b"<style>#exec-mode-bar, #live-exec-drawer, #estop-btn { display: none !important; }</style></head>",
                    )
            self.send_response(resp.status)
            for key in ("Content-Type", "Content-Length"):
                if key == "Content-Length" and html is not None:
                    self.send_header(key, str(len(html)))
                elif resp.getheader(key):
                    self.send_header(key, resp.getheader(key))
            if html is None and resp.getheader("Content-Length") is None:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            if html is not None:
                self.wfile.write(html)
                return
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except (OSError, http.client.HTTPException):
            self.close_connection = True
        finally:
            conn.close()

    def reply_json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    do_GET = handle_request
    do_POST = handle_request


def create_gateway_server(
    host: str = "127.0.0.1",
    port: int = 4180,
    *,
    viewer_password: str,
    upstream_host: str = "127.0.0.1",
    upstream_port: int = 4174,
    enable_operator_mode: bool = False,
    operator_password: str = "",
    operator_ttl_seconds: float = OPERATOR_SESSION_TTL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> PrivateTwinGatewayServer:
    return PrivateTwinGatewayServer(
        (host, port),
        viewer_password=viewer_password,
        upstream_host=upstream_host,
        upstream_port=upstream_port,
        enable_operator_mode=enable_operator_mode,
        operator_password=operator_password,
        operator_ttl_seconds=operator_ttl_seconds,
        clock=clock,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tailnet-only private twin viewer and opt-in operator gateway (loopback only)."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4180)
    parser.add_argument("--upstream-host", default="127.0.0.1")
    parser.add_argument("--upstream-port", type=int, default=4174)
    parser.add_argument(
        "--enable-operator-mode",
        action="store_true",
        default=os.environ.get("SIM2CLAW_ENABLE_OPERATOR_MODE", "") == "1",
        help="Explicitly expose the distinct /operator unlock surface (requires distinct SIM2CLAW_OPERATOR_PASSWORD).",
    )
    args = parser.parse_args()

    viewer_password = os.environ.get("SIM2CLAW_TWIN_PASSWORD", "")
    if not viewer_password:
        raise SystemExit("SIM2CLAW_TWIN_PASSWORD is required")
    operator_password = os.environ.get("SIM2CLAW_OPERATOR_PASSWORD", "")
    try:
        server = create_gateway_server(
            host=args.host,
            port=args.port,
            viewer_password=viewer_password,
            upstream_host=args.upstream_host,
            upstream_port=args.upstream_port,
            enable_operator_mode=args.enable_operator_mode,
            operator_password=operator_password,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        f"sim2claw private twin gateway: http://{args.host}:{args.port} "
        f"(viewer read-only; operator mode {'enabled at /operator' if server.operator_mode_enabled else 'disabled'})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
