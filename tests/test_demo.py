import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sim2claw import demo


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        server = demo.create_server()
        host, port = server.server_address
        cls.url = f"http://{host}:{port}"
        cls.addClassCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def test_source_launcher_works_without_installed_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as outside_checkout:
            result = subprocess.run(
                [sys.executable, "-I", "-S", str(Path(demo.__file__).resolve()), "--help"],
                cwd=outside_checkout,
                capture_output=True,
                check=True,
                text=True,
                timeout=10,
            )
        self.assertIn("--no-open", result.stdout)

    def test_published_replay_and_mesh_keep_their_original_bytes(self) -> None:
        prefix = f"{self.url}/{demo.GALLERY}"
        with urlopen(f"{prefix}/gallery_manifest.json", timeout=5) as response:
            gallery = json.load(response)
        first_trace = gallery["episodes"][0]["state_trace"]
        trace_url = first_trace["state_trace_path"].removeprefix("src/sim2claw/studio_web")
        with urlopen(f"{self.url}{trace_url}", timeout=5) as response:
            self.assertEqual(
                hashlib.sha256(response.read()).hexdigest(), first_trace["state_trace_sha256"]
            )

        with urlopen(f"{prefix}/scene_manifest.json", timeout=5) as response:
            payload = response.read()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), first_trace["scene_manifest_sha256"])
        mesh = json.loads(payload)["meshes"][0]
        with urlopen(f"{self.url}{mesh['asset_url']}", timeout=5) as response:
            self.assertEqual(hashlib.sha256(response.read()).hexdigest(), mesh["asset_sha256"])

    def test_demo_does_not_serve_studio_api_or_unlisted_files(self) -> None:
        self.assertTrue(self.url.startswith("http://127.0.0.1:"))
        for path in ("/api/catalog", "/index.html", "/publication/", "/scene-assets/%2e%2e/LICENSE"):
            with self.subTest(path=path), self.assertRaises(HTTPError) as error:
                urlopen(f"{self.url}{path}", timeout=5)
            self.assertEqual(error.exception.code, 404)

    def test_both_page_routes_serve_html(self) -> None:
        for path in ("/", "/demo.html"):
            with self.subTest(path=path):
                with urlopen(Request(f"{self.url}{path}", method="HEAD"), timeout=5) as response:
                    self.assertEqual(response.headers.get_content_type(), "text/html")
                    self.assertGreater(int(response.headers["Content-Length"]), 0)
                    self.assertEqual(response.read(), b"")
