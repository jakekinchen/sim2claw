"""Serve the bundled simulation replay without loading the robotics runtime."""

from __future__ import annotations

import argparse
import re
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from typing import Sequence
from urllib.parse import unquote


HOST = "127.0.0.1"
PACKAGE_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PACKAGE_ROOT / "studio_web"
GALLERY = "publication/pawn_bg_ranked_grasp_v1"
WEB_FILES = frozenset(
    {
        "demo.html",
        "demo.css",
        "demo.js",
        "studio3d.js",
        "scene_adapter.js",
        "assets/branding/logo-lockup.svg",
        "assets/branding/logo-mark.svg",
        "assets/workcell/studio-overview.png",
        "assets/fonts/barlow-semi-condensed-latin-400-normal.woff2",
        "assets/fonts/barlow-semi-condensed-latin-600-normal.woff2",
        "assets/fonts/ibm-plex-mono-latin-400-normal.woff2",
        "assets/fonts/ibm-plex-mono-latin-600-normal.woff2",
        "vendor/three/three.core.min.js",
        "vendor/three/three.module.min.js",
        "vendor/three/addons/controls/OrbitControls.js",
        "vendor/three/addons/loaders/STLLoader.js",
        f"{GALLERY}/gallery_manifest.json",
        f"{GALLERY}/scene_manifest.json",
    }
)
TRACE_FILE = re.compile(rf"{GALLERY}/episodes/rank-\d{{2}}-\d{{8}}T\d{{6}}Z-[a-f0-9]+\.json")
MESH_FILE = re.compile(r"scene-assets/([a-zA-Z0-9_-]+\.stl)")
CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".png": "image/png",
    ".stl": "model/stl",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}


def _mesh_root() -> Path:
    installed = PACKAGE_ROOT / "demo_assets" / "robotstudio_so101" / "assets"
    if installed.is_dir():
        return installed
    return (
        PACKAGE_ROOT.parent.parent
        / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "assets"
    )


def _asset_path(request_target: str) -> Path | None:
    path = unquote(request_target.partition("?")[0])
    if not path.startswith("/"):
        return None
    web_file = path[1:] or "demo.html"
    mesh = MESH_FILE.fullmatch(web_file)
    if mesh:
        root, relative = _mesh_root(), mesh[1]
    elif web_file in WEB_FILES or TRACE_FILE.fullmatch(web_file):
        root, relative = WEB_ROOT, web_file
    else:
        return None
    root = root.resolve()
    asset = root / relative
    return asset if asset.resolve().is_relative_to(root) else None


class DemoRequestHandler(BaseHTTPRequestHandler):
    def _send_asset(self, *, include_body: bool) -> None:
        asset = _asset_path(self.path)
        if asset is None or not asset.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        with asset.open("rb") as stream:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", CONTENT_TYPES[asset.suffix])
            self.send_header("Content-Length", str(asset.stat().st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; object-src 'none'; base-uri 'none'; "
                "frame-ancestors 'none'",
            )
            self.end_headers()
            if include_body:
                try:
                    copyfileobj(stream, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    def do_GET(self) -> None:
        self._send_asset(include_body=True)

    def do_HEAD(self) -> None:
        self._send_asset(include_body=False)

    def log_message(self, format: str, *args: object) -> None:
        pass


def create_server(port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((HOST, port), DemoRequestHandler)


def _port(value: str) -> int:
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 0 and 65535")
    return port


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--port", type=_port, default=0, help="port to listen on (default: an available port)"
    )
    parser.add_argument(
        "--no-open", action="store_true", help="print the local URL without opening a browser"
    )


def run_demo(args: argparse.Namespace) -> int:
    try:
        server = create_server(args.port)
    except OSError as error:
        print(f"Could not start the Sim2Claw demo: {error}", file=sys.stderr)
        return 1

    with server:
        url = f"http://{HOST}:{server.server_address[1]}/"
        print(f"Sim2Claw demo: {url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            if not args.no_open:
                try:
                    opened = webbrowser.open(url)
                except webbrowser.Error:
                    opened = False
                if not opened:
                    print("Open the URL above in your browser.", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explore a recorded Sim2Claw simulation replay.")
    add_arguments(parser)
    return run_demo(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
