"""A local, offline harness with one API for the workbench and command line."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .demo import CONTENT_TYPES, HOST, WEB_ROOT, DemoRequestHandler
from .harness_input import (
    InputError,
    evaluate_input,
    load_workcell,
    recording_asset,
    recording_telemetry,
)


API = "/api/v1"
RUNS = f"{API}/runs"
RUN_ID = re.compile(r"[0-9a-f]{32}")
BYTE_RANGE = re.compile(r"bytes=(\d*)-(\d*)")
WORKBENCH_FILES = {
    "/": "harness.html",
    "/harness.html": "harness.html",
    "/harness.css": "harness.css",
    "/harness.js": "harness.js",
}
MAX_REQUEST_BYTES = 4096


class RunStore:
    def __init__(self, state_dir: Path):
        self.directory = state_dir / "runs"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def save(self, input_id: str, evaluation: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": uuid.uuid4().hex,
            "input_id": input_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "state": "completed",
            "evaluation": evaluation,
        }
        encoded = json.dumps(record, allow_nan=False, sort_keys=True).encode("utf-8")
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                temporary.write(encoded)
                temporary.close()
                temporary_path.replace(self.directory / f"{record['id']}.json")
            finally:
                temporary_path.unlink(missing_ok=True)
        return record

    def get(self, run_id: str) -> dict[str, Any]:
        if not RUN_ID.fullmatch(run_id):
            raise FileNotFoundError(run_id)
        path = self.directory / f"{run_id}.json"
        if path.is_symlink():
            raise FileNotFoundError(run_id)
        record = json.loads(path.read_bytes())
        if not isinstance(record, dict) or record.get("id") != run_id:
            raise ValueError("Invalid saved run")
        return record

    def list(self) -> list[dict[str, Any]]:
        records = (
            self.get(path.stem)
            for path in self.directory.glob("*.json")
            if RUN_ID.fullmatch(path.stem) and not path.is_symlink()
        )
        return sorted(records, key=lambda record: (record["created_at"], record["id"]), reverse=True)


class HarnessServer(ThreadingHTTPServer):
    def __init__(self, port: int, state_dir: Path, recording_dir: Path | None):
        self.store = RunStore(state_dir)
        self.recording_dir = recording_dir
        self.input_ids = frozenset(item["id"] for item in self.workcell["inputs"])
        super().__init__((HOST, port), HarnessHandler)
        self.address = f"{HOST}:{self.server_port}"
        self.origin = f"http://{self.address}"

    @property
    def workcell(self) -> dict[str, Any]:
        return load_workcell(self.recording_dir)


class HarnessHandler(DemoRequestHandler):
    server: HarnessServer
    timeout = 10

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def _local_request(self) -> bool:
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        site = self.headers.get("Sec-Fetch-Site")
        if hosts != [self.server.address] or origins not in ([], [self.server.origin]):
            self._error(HTTPStatus.FORBIDDEN, "Open the workbench on its local URL.")
            return False
        if site not in (None, "same-origin", "none"):
            self._error(HTTPStatus.FORBIDDEN, "Open the workbench directly to access this run.")
            return False
        return True

    def _json(self, response: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(response, allow_nan=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def do_GET(self) -> None:
        self._get(include_body=True)

    def do_HEAD(self) -> None:
        self._get(include_body=False)

    def _get(self, *, include_body: bool) -> None:
        if not self._local_request():
            return
        path = self.path.partition("?")[0]
        try:
            if path == f"{API}/workcell":
                self._json(self.server.workcell)
            elif path == f"{API}/telemetry":
                self._json(recording_telemetry(self.server.recording_dir))
            elif path == RUNS:
                self._json({"runs": self.server.store.list()})
            elif path.startswith(f"{RUNS}/"):
                self._json(self.server.store.get(path.removeprefix(f"{RUNS}/")))
            elif path.startswith("/api/"):
                self._error(HTTPStatus.NOT_FOUND, "This API route is unavailable.")
            elif path in WORKBENCH_FILES:
                file = WEB_ROOT / WORKBENCH_FILES[path]
                self._serve_file(file, CONTENT_TYPES[file.suffix], include_body=include_body)
            elif path == "/recording/overhead.mp4":
                file = recording_asset(self.server.recording_dir, path)
                if file is None:
                    self._error(HTTPStatus.NOT_FOUND, "The overhead recording is unavailable.")
                    return
                self._serve_file(file, "video/mp4", include_body=include_body, allow_range=True)
            else:
                super()._send_asset(include_body=include_body)
        except FileNotFoundError:
            self._error(HTTPStatus.NOT_FOUND, "The requested run or file is unavailable.")
        except InputError as error:
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY, str(error))
        except (OSError, ValueError, KeyError):
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "The local harness could not read this resource.")

    def _serve_file(
        self, file: Path, content_type: str, *, include_body: bool, allow_range: bool = False
    ) -> None:
        with file.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            requested_range = self.headers.get("Range") if allow_range else None
            if requested_range is None:
                start, stop = 0, size
                status = HTTPStatus.OK
            else:
                try:
                    start, stop = _range_offsets(requested_range, size)
                except ValueError:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(stop - start))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            )
            if allow_range:
                self.send_header("Accept-Ranges", "bytes")
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
            self.end_headers()
            if include_body:
                stream.seek(start)
                remaining = stop - start
                try:
                    while remaining:
                        chunk = stream.read(min(remaining, 65536))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    def do_POST(self) -> None:
        if not self._local_request():
            return
        if self.path.partition("?")[0] != RUNS:
            self._error(HTTPStatus.NOT_FOUND, "This API route is unavailable.")
            return
        types = self.headers.get_all("Content-Type", [])
        if len(types) != 1 or self.headers.get_content_type() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send an application/json request.")
            return
        lengths = self.headers.get_all("Content-Length", [])
        try:
            length = int(lengths[0]) if len(lengths) == 1 else 0
        except ValueError:
            length = 0
        if not 0 < length <= MAX_REQUEST_BYTES or self.headers.get("Transfer-Encoding"):
            self._error(HTTPStatus.BAD_REQUEST, "Send a JSON body of at most 4 KB.")
            return
        try:
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict) or set(request) != {"input_id"}:
                raise ValueError("Invalid request")
            input_id = request["input_id"]
            if not isinstance(input_id, str):
                raise ValueError("Invalid input ID")
        except (ValueError, TimeoutError):
            self._error(HTTPStatus.BAD_REQUEST, "Provide an input_id from the workcell.")
            return
        if input_id not in self.server.input_ids:
            self._error(HTTPStatus.NOT_FOUND, "This input is unavailable in the workcell.")
            return
        try:
            evaluation = evaluate_input(input_id, self.server.recording_dir)
            record = self.server.store.save(input_id, evaluation)
        except InputError as error:
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY, str(error))
            return
        except (OSError, ValueError):
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "The harness could not save this run.")
            return
        self._json(record, HTTPStatus.CREATED)


def _range_offsets(header: str, size: int) -> tuple[int, int]:
    match = BYTE_RANGE.fullmatch(header)
    if match is None or size == 0:
        raise ValueError("Invalid byte range")
    first, last = match.groups()
    if not first and not last:
        raise ValueError("Empty byte range")
    if not first:
        start, stop = max(0, size - int(last)), size
    else:
        start = int(first)
        stop = min(size, int(last) + 1) if last else size
    if start >= stop:
        raise ValueError("Unsatisfiable byte range")
    return start, stop


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def api_request(url: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    origin = urlsplit(url)
    if (
        origin.scheme != "http"
        or origin.hostname != HOST
        or not origin.port
        or origin.netloc != f"{HOST}:{origin.port}"
        or origin.path not in ("", "/")
        or origin.query
        or origin.fragment
    ):
        raise ValueError("Use the harness URL printed by serve, for example http://127.0.0.1:4173/.")
    request = Request(origin.geturl().rstrip("/") + path)
    if payload is not None:
        request.data = json.dumps(payload).encode("utf-8")
        request.add_header("Content-Type", "application/json")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=10) as response:
        return json.load(response)


def _serve(args: argparse.Namespace) -> int:
    recording_dir = args.recording_dir
    if recording_dir is None:
        environment_path = os.environ.get("SIM2CLAW_RECORDING_DIR")
        recording_dir = Path(environment_path) if environment_path else None
    if recording_dir is not None:
        recording_dir = recording_dir.expanduser().resolve()
    with HarnessServer(args.port, args.state_dir.expanduser(), recording_dir) as server:
        print(f"{server.origin}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Sim2Claw workbench harness.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="start the local workbench API")
    serve.add_argument("--port", type=int, default=0, help="port (0 selects an available port)")
    serve.add_argument("--state-dir", type=Path, required=True, help="directory for saved runs")
    serve.add_argument("--recording-dir", type=Path, help="optional directory with a retained recording")
    for command, help_text in (
        ("inputs", "show workcell inputs"),
        ("run", "evaluate and save an input"),
        ("list", "list saved runs"),
        ("status", "inspect a saved run"),
    ):
        client = commands.add_parser(command, help=help_text)
        client.add_argument("--url", required=True, help="local URL printed by serve")
        if command == "run":
            client.add_argument("--input-id", required=True)
        if command == "status":
            client.add_argument("run_id")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            if not 0 <= args.port <= 65535:
                raise ValueError("The port must be between 0 and 65535.")
            return _serve(args)
        if args.command == "run":
            result = api_request(args.url, RUNS, {"input_id": args.input_id})
        elif args.command == "status":
            if not RUN_ID.fullmatch(args.run_id):
                raise ValueError("Use a run ID from the list command.")
            result = api_request(args.url, f"{RUNS}/{args.run_id}")
        else:
            path = RUNS if args.command == "list" else f"{API}/workcell"
            result = api_request(args.url, path)
        print(json.dumps(result, indent=2, sort_keys=True))
    except HTTPError as error:
        try:
            message = json.load(error)["error"]
        except (KeyError, ValueError, TypeError):
            message = f"Local harness returned HTTP {error.code}."
        finally:
            error.close()
        print(message, file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
