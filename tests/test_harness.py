from __future__ import annotations

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sim2claw import harness


@contextmanager
def running_server(state: Path, recording: Path | None = None):
    with harness.HarnessServer(0, state, recording) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class HarnessTests(unittest.TestCase):
    def test_clients_share_deterministic_evaluation_and_reopen_saved_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            with running_server(state) as server:
                workcell = harness.api_request(server.origin, "/api/v1/workcell")
                input_id = workcell["inputs"][0]["id"]
                request = Request(
                    f"{server.origin}/api/v1/runs",
                    data=json.dumps({"input_id": input_id}).encode(),
                    headers={"Content-Type": "application/json", "Origin": server.origin},
                )
                with urlopen(request) as response:
                    self.assertEqual(response.status, 201)
                    app_run = json.load(response)
                cli_run = harness.api_request(server.origin, harness.RUNS, {"input_id": input_id})
                self.assertNotEqual(app_run["id"], cli_run["id"])
                self.assertEqual(app_run["evaluation"], cli_run["evaluation"])
            with running_server(state) as restarted:
                self.assertEqual(
                    harness.api_request(restarted.origin, f"{harness.RUNS}/{app_run['id']}"),
                    app_run,
                )
                self.assertEqual(
                    harness.api_request(restarted.origin, harness.RUNS)["runs"],
                    [cli_run, app_run],
                )

    def test_only_local_json_requests_can_create_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, running_server(Path(directory)) as server:
            url = f"{server.origin}{harness.RUNS}"
            for headers, status in (
                ({"Content-Type": "application/json", "Origin": "http://example.com"}, 403),
                ({"Content-Type": "application/json", "Host": "example.com"}, 403),
                ({"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"}, 403),
                ({"Content-Type": "text/plain"}, 415),
                ({"Content-Type": "application/json"}, 404),
            ):
                with self.subTest(headers=headers), self.assertRaises(HTTPError) as caught:
                    urlopen(Request(url, data=b'{"input_id":"unknown"}', headers=headers))
                self.assertEqual(caught.exception.code, status)
                caught.exception.close()
            self.assertEqual(harness.api_request(server.origin, harness.RUNS), {"runs": []})

    def test_simultaneous_runs_have_independent_complete_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory, running_server(Path(directory)) as server:
            input_id = server.workcell["inputs"][0]["id"]

            def run():
                return harness.api_request(server.origin, harness.RUNS, {"input_id": input_id})

            with ThreadPoolExecutor(max_workers=4) as pool:
                records = list(pool.map(lambda _: run(), range(4)))
            self.assertEqual(len({record["id"] for record in records}), 4)
            self.assertTrue(all(record["evaluation"] == records[0]["evaluation"] for record in records))
            self.assertEqual(len(harness.api_request(server.origin, harness.RUNS)["runs"]), 4)

    def test_video_ranges_are_exact_and_unsatisfiable_ranges_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            clip = state / "overhead.mp4"
            clip.write_bytes(b"0123456789")
            with running_server(state) as server, patch.object(harness, "recording_asset", return_value=clip):
                url = f"{server.origin}/recording/overhead.mp4"
                for byte_range, content_range, body in (
                    ("bytes=0-1", "bytes 0-1/10", b"01"),
                    ("bytes=3-", "bytes 3-9/10", b"3456789"),
                    ("bytes=-2", "bytes 8-9/10", b"89"),
                ):
                    with self.subTest(byte_range=byte_range), urlopen(
                        Request(url, headers={"Range": byte_range})
                    ) as response:
                        self.assertEqual(response.status, 206)
                        self.assertEqual(response.headers["Content-Range"], content_range)
                        self.assertEqual(response.headers["Accept-Ranges"], "bytes")
                        self.assertEqual(response.read(), body)
                with self.assertRaises(HTTPError) as caught:
                    urlopen(Request(url, headers={"Range": "bytes=10-12"}))
                self.assertEqual(caught.exception.code, 416)
                self.assertEqual(caught.exception.headers["Content-Range"], "bytes */10")
                caught.exception.close()

    def test_standalone_client_rejects_nonlocal_urls(self) -> None:
        for url in ("https://127.0.0.1:8000/", "http://example.com/", "http://127.0.0.1:8000/other"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                harness.api_request(url, harness.RUNS)


if __name__ == "__main__":
    unittest.main()
