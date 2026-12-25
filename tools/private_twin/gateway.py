#!/usr/bin/env python3
"""Single-password Tailscale reverse proxy for SO-101 control (Python 3.9+ stdlib)."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import html
import http.client
import ipaddress
import json
import os
import sys
import time
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlsplit

COOKIE_NAME = "sim2claw_session"
SESSION_TTL = 30 * 24 * 3600
FAILED_LOGIN_DELAY_S = 1.0
MAX_LOGIN_BODY = 8 * 1024
MAX_PROXY_BODY = 4 * 1024 * 1024
# Digest of the fallback password that older versions of this file published.
PUBLISHED_PASSWORD_SHA256 = "8d7d5397f8842b4181d38bc57b85b9ff1860456f92872c43f991a904c45062d5"
HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length",
})

LOGIN_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SO-101 Control Login</title><style>
*{box-sizing:border-box}body{margin:0;min-height:100dvh;display:grid;place-items:center;padding:20px;background:#09090b;color:#fafafa;font:16px/1.4 -apple-system,BlinkMacSystemFont,sans-serif}
form{width:100%;max-width:340px;padding:24px;border-radius:14px;background:#18181b;border:1px solid #27272a;display:grid;gap:14px}
h1{margin:0;font-size:18px;font-weight:600}input{width:100%;padding:12px 14px;border-radius:10px;border:1px solid #3f3f46;background:#09090b;color:#fafafa;font-size:16px;outline:none}
input:focus{border-color:#38bdf8}button{padding:12px;border:0;border-radius:10px;background:#fafafa;color:#09090b;font-size:15px;font-weight:600;cursor:pointer}
.err{margin:0;color:#f87171;font-size:14px}
</style></head><body><form method="post" action="/login"><h1>SO-101 Control</h1>
<input type="hidden" name="next" value="__NEXT_URL__">
<input type="password" name="password" placeholder="Password" autocomplete="current-password" autofocus required>
__ERROR_HTML__<button type="submit">Sign In</button></form></body></html>"""


def _safe_next(path: str) -> str:
    return path if path.startswith("/") and not path.startswith("//") and not path.startswith("/login") else "/"


class BodyError(ValueError):
    """The request body is malformed or too large to read."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], *, password: str, upstream_host: str = "127.0.0.1", upstream_port: int = 4174) -> None:
        try:
            is_loopback = ipaddress.ip_address(address[0]).is_loopback
        except ValueError:
            is_loopback = address[0] == "localhost"
        if not is_loopback:
            raise ValueError("Gateway must bind only to a loopback address.")
        if not password:
            raise ValueError("Gateway password must not be empty.")
        self.password = password
        self.signing_key = hashlib.sha256(f"sim2claw-gateway-v1:{password}".encode()).digest()
        self.upstream_host, self.upstream_port = upstream_host, int(upstream_port)
        super().__init__(address, GatewayHandler)

    def make_token(self, now: float | None = None) -> str:
        exp = int(time.time() if now is None else now) + SESSION_TTL
        sig = hmac.new(self.signing_key, str(exp).encode(), hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def valid_token(self, token: str, now: float | None = None) -> bool:
        try:
            exp_s, sig = token.split(".", 1)
            exp = int(exp_s)
        except ValueError:
            return False
        if exp <= int(time.time() if now is None else now):
            return False
        expected = hmac.new(self.signing_key, exp_s.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)


class GatewayHandler(BaseHTTPRequestHandler):
    server: GatewayServer
    timeout = 30  # a stalled client must not hold a thread forever

    def log_message(self, fmt: str, *args: object) -> None:
        if args and str(args[1])[:1] in {"4", "5"}:
            super().log_message(fmt, *args)

    def _authed(self) -> bool:
        raw = self.headers.get("Cookie", "")
        jar = SimpleCookie()
        try:
            if raw:
                jar.load(raw)
        except CookieError:
            return False
        morsel = jar.get(COOKIE_NAME)
        return bool(morsel and self.server.valid_token(morsel.value))

    def _cookie(self, value: str, max_age: int) -> str:
        parts = [f"{COOKIE_NAME}={value}", "Path=/", "HttpOnly", "SameSite=Lax", f"Max-Age={max_age}"]
        if self.headers.get("X-Forwarded-Proto", "").lower() == "https":
            parts.append("Secure")
        return "; ".join(parts)

    def _send(self, code: int, body: bytes, ctype: str, headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD" and code not in (204, 304) and body:
            self.wfile.write(body)

    def _read_body(self, limit: int) -> bytes:
        length = self.headers.get("Content-Length") or "0"
        if not (length.isascii() and length.isdigit()):
            raise BodyError(400, "Invalid Content-Length")
        n = int(length)
        if n > limit:
            raise BodyError(413, "Request body too large")
        return self.rfile.read(n) if n > 0 else b""

    def _login_page(self, next_url: str, error: str = "", status: int = 200) -> None:
        err = f'<p class="err">{html.escape(error)}</p>' if error else ""
        page = LOGIN_HTML.replace("__NEXT_URL__", html.escape(_safe_next(next_url))).replace("__ERROR_HTML__", err)
        self._send(status, page.encode("utf-8"), "text/html; charset=utf-8")

    def _handle_login(self) -> None:
        raw = self._read_body(MAX_LOGIN_BODY)
        ctype = (self.headers.get("Content-Type") or "").lower()
        as_json = "application/json" in ctype or "application/json" in (self.headers.get("Accept") or "").lower()
        if "application/json" in ctype:
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                return self._send(400, b'{"error":"Invalid JSON"}', "application/json")
            pw, next_url = str(data.get("password", "")), _safe_next(str(data.get("next", "/")))
        else:
            form = parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
            pw, next_url = (form.get("password") or [""])[0], _safe_next((form.get("next") or ["/"])[0])

        if not hmac.compare_digest(pw.encode("utf-8"), self.server.password.encode("utf-8")):
            # Slow guessing down. The right password is never delayed or locked out.
            time.sleep(FAILED_LOGIN_DELAY_S)
            if as_json:
                return self._send(401, b'{"error":"Invalid password"}', "application/json")
            return self._login_page(next_url, "Wrong password", 401)

        cookie = self._cookie(self.server.make_token(), SESSION_TTL)
        if as_json:
            return self._send(200, b'{"ok":true}', "application/json", {"Set-Cookie": cookie})
        self._send(302, b"", "text/plain; charset=utf-8", {"Set-Cookie": cookie, "Location": next_url})

    def _proxy(self) -> None:
        body = self._read_body(MAX_PROXY_BODY)
        fwd = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP and k.lower() != "host"}
        fwd["Host"] = f"{self.server.upstream_host}:{self.server.upstream_port}"
        if body:
            fwd["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(self.server.upstream_host, self.server.upstream_port, timeout=30)
        try:
            conn.request(self.command, self.path, body=body or None, headers=fwd)
            resp = conn.getresponse()
            data = resp.read()
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP:
                    self.send_header(k, v)
            if resp.status not in (204, 304):
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD" and resp.status not in (204, 304) and data:
                self.wfile.write(data)
        except OSError as exc:
            self._send(502, json.dumps({"error": f"Upstream unreachable: {exc}"}).encode("utf-8"), "application/json")
        finally:
            conn.close()

    def handle_request(self) -> None:
        try:
            parts = urlsplit(self.path)
            if parts.path == "/login":
                if self.command == "POST":
                    return self._handle_login()
                return self._login_page((parse_qs(parts.query).get("next") or ["/"])[0])
            if parts.path == "/logout":
                return self._send(302, b"", "text/plain", {"Set-Cookie": self._cookie("", 0), "Location": "/login"})
            if not self._authed():
                if parts.path.startswith("/api/"):
                    return self._send(401, b'{"error":"Authentication required"}', "application/json")
                return self._send(302, b"", "text/plain", {"Location": "/login?next=" + quote(self.path, safe="/?=&")})
            self._proxy()
        except BodyError as exc:
            self.close_connection = True
            self._send(exc.status, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = handle_request


def create_gateway_server(
    host: str = "127.0.0.1",
    port: int = 4180,
    *,
    password: str | None = None,
    viewer_password: str | None = None,
    upstream_host: str = "127.0.0.1",
    upstream_port: int = 4174,
) -> GatewayServer:
    pw = password if password is not None else viewer_password
    if pw is None:
        pw = os.environ.get("SIM2CLAW_TWIN_PASSWORD")
    if not pw:
        raise ValueError("Set SIM2CLAW_TWIN_PASSWORD to a private password before starting the gateway.")
    if hmac.compare_digest(hashlib.sha256(pw.encode("utf-8")).hexdigest(), PUBLISHED_PASSWORD_SHA256):
        # Warn instead of refusing, so a restart never cuts off remote access.
        print(
            "WARNING: the gateway password is the old published default. "
            "Set SIM2CLAW_TWIN_PASSWORD to a private password and restart the gateway.",
            file=sys.stderr, flush=True,
        )
    return GatewayServer((host, port), password=pw, upstream_host=upstream_host, upstream_port=upstream_port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Password-gated loopback reverse proxy for SO-101 control.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("SIM2CLAW_GATEWAY_PORT", "4180")))
    parser.add_argument("--upstream", default=os.environ.get("SIM2CLAW_UPSTREAM", ""))
    parser.add_argument("--upstream-host", default=os.environ.get("SIM2CLAW_UPSTREAM_HOST", "127.0.0.1"))
    parser.add_argument("--upstream-port", type=int, default=int(os.environ.get("SIM2CLAW_UPSTREAM_PORT", "4174")))
    args = parser.parse_args(argv)
    if args.upstream:
        p = urlsplit(args.upstream if "://" in args.upstream else f"http://{args.upstream}")
        up_host, up_port = p.hostname or args.upstream_host, int(p.port or args.upstream_port)
    else:
        up_host, up_port = args.upstream_host, args.upstream_port
    try:
        server = create_gateway_server(host=args.host, port=args.port, upstream_host=up_host, upstream_port=up_port)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"sim2claw gateway: http://{args.host}:{args.port} -> http://{up_host}:{up_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
