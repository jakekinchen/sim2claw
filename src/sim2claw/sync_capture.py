"""Record one interval of an already running gateway session; never opens a motor bus."""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .teleop_recording import _atomic_json
from .scene import ROBOT_JOINTS


CAMERA_CONFIG = Path("configs/studio/sync_button_cameras.json")
INSTALLED_CAMERA_HELPER = Path(
    "/Applications/SO101SyncButton.app/Contents/Resources/so101-camera-recorder"
)


def assigned_cameras(config, devices):
    ids, names = set(), set()
    selected, missing = [], []
    if config["schema"] != "so101.sync_camera_assignments.v1":
        raise ValueError("Unsupported project camera assignments")
    attached = {
        row["spcamera_unique-id"]: row["_name"]
        for row in devices
        if "spcamera_unique-id" in row
    }
    for camera in config["cameras"]:
        uid, label = camera["unique_id"], camera["id"]
        if (
            not re.fullmatch(r"[a-z0-9_]+", label)
            or not uid
            or uid in ids
            or label in names
        ):
            raise ValueError(
                "Camera assignments require unique device IDs and unique labels"
            )
        ids.add(uid)
        names.add(label)
        if uid in attached and attached[uid] != camera["name"]:
            raise ValueError(f"Device identity changed for {label}")
        (selected if uid in attached else missing).append(camera)
    if not selected:
        raise ValueError("No designated project cameras are connected")
    return selected, missing


class Camera:
    def __init__(self, helper, assigned, directory):
        self.directory = directory
        directory.mkdir()
        self.index = directory / "frames.jsonl"
        self.log = directory / "camera.log"
        with self.log.open("xb") as stderr:
            self.process = subprocess.Popen(
                [str(helper), assigned["unique_id"], str(directory)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
            )
        self.size = 0
        self.last_growth = time.monotonic()
        self.closed = False

    def check(self):
        if self.process.poll() is not None:
            raise RuntimeError(
                self.log.read_text()[-500:] or f"Camera {self.directory.name} exited"
            )
        size = self.index.stat().st_size if self.index.exists() else 0
        if size > self.size:
            self.last_growth, self.size = time.monotonic(), size
        if self.size and time.monotonic() - self.last_growth > 3:
            raise RuntimeError(f"Frames stopped arriving from {self.directory.name}")
        return size > 0

    def stop(self):
        if not self.closed:
            self.closed = True
            self.process.stdin.close()

    def finish(self):
        try:
            rc = self.process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise RuntimeError(f"Finalizing {self.directory.name} timed out")
        if rc:
            raise RuntimeError(
                self.log.read_text()[-500:] or f"{self.directory.name} failed"
            )
        count, first, last = 0, None, None
        with self.index.open() as stream:
            for line in stream:
                row = json.loads(line)
                stamp = row["host_monotonic_s"]
                if row["frame"] != count or (last is not None and stamp <= last):
                    raise RuntimeError("Non-monotonic camera frame index")
                first = stamp if first is None else first
                count, last = count + 1, stamp
        if not count or not (self.directory / "video.mov").stat().st_size:
            raise RuntimeError("No recorded video")
        return {
            "frames": count,
            "first_host_s": first,
            "last_host_s": last,
            "movie": f"{self.directory.name}/video.mov",
            "index": f"{self.directory.name}/frames.jsonl",
        }


def inventory():
    output = subprocess.check_output(
        ["/usr/sbin/system_profiler", "SPCameraDataType", "-json"], timeout=8
    )
    return json.loads(output)["SPCameraDataType"]


@contextmanager
def record_bound_cameras(root, directory, receipt, *, helper=None):
    """Require the assigned cameras and retain each stream that can be finalized."""
    cameras = {}
    streams = receipt["cameras"] = {}
    errors = receipt["camera_errors"] = []

    def check():
        for name, camera in cameras.items():
            if not camera.check() or time.monotonic() - camera.last_growth > 0.25:
                raise RuntimeError(f"Stale frames from {name}")

    try:
        configured = json.loads((root / CAMERA_CONFIG).read_text(encoding="utf-8"))
        selected, missing = assigned_cameras(configured, inventory())
        if missing:
            raise RuntimeError("Missing assigned cameras: " + ", ".join(cam["id"] for cam in missing))
        helper = helper or os.environ.get("SO101_CAMERA_HELPER") or INSTALLED_CAMERA_HELPER
        for spec in selected:
            name = spec["id"]
            cameras[name] = Camera(helper, spec, directory / name)
        deadline = time.monotonic() + 6
        while not all([camera.check() for camera in cameras.values()]):
            if time.monotonic() >= deadline:
                raise TimeoutError("Waiting for assigned camera frames timed out")
            time.sleep(0.025)
        check()
        yield check
    finally:
        for name, camera in cameras.items():
            try:
                camera.stop()
            except Exception as error:
                errors.append(f"{name}: {error}")
        for name, camera in cameras.items():
            try:
                streams[name] = camera.finish()
            except Exception as error:
                errors.append(f"{name}: {error}")


class Capture:
    def __init__(
        self,
        root,
        gateway,
        notify,
        *,
        camera_factory=Camera,
        enumerate_devices=inventory,
        config=None,
        helper=None,
    ):
        self.started = time.monotonic()
        self.path = (
            root
            / "runs/sync-button/recordings"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:10])
        )
        self.config = config or root / CAMERA_CONFIG
        self.selected_camera_ids = {}
        self.helper = helper or os.environ.get("SO101_CAMERA_HELPER", "")
        self.gateway = gateway
        self.notify = notify
        self.factory, self.enumerate = camera_factory, enumerate_devices
        self.rows = queue.Queue(maxsize=1000)
        self.stop_event = threading.Event()
        self.reason = None
        self.ended = None
        self.thread = threading.Thread(
            target=self._run, name="teleop-recording", daemon=False
        )

    def sample(self, stamp, raw):
        if self.stop_event.is_set():
            return
        try:
            self.rows.put_nowait({"host_monotonic_s": stamp, "sample": raw})
        except queue.Full:
            self.stop("Telemetry writer fell behind")

    def stop(self, reason=None):
        if self.ended is None:
            self.ended = time.monotonic()
        if reason and not self.reason:
            self.reason = reason
        self.stop_event.set()

    def _run(self):
        cameras, errors = {}, []
        manifest = {
            "schema": "so101.teleop_bundle.v1",
            "status": "incomplete",
            "start_host_s": self.started,
            "proof_class": self.gateway.get("proof_class", "fixture"),
            "clock": "macOS host monotonic seconds",
            "joints": list(ROBOT_JOINTS),
            "units": "first five joints in degrees, gripper in normalized 0–100 units",
            "gateway": self.gateway,
            "streams": {},
            "telemetry": "teleop.jsonl",
        }
        samples, first, last = 0, None, None
        try:
            self.path.mkdir(parents=True, exist_ok=False)
            _atomic_json(self.path / "manifest.json", manifest)
            selected, missing = assigned_cameras(
                json.loads(self.config.read_text()), self.enumerate()
            )
            manifest.update(selected=selected, disconnected=missing)
            self.selected_camera_ids = {cam["id"]: cam["unique_id"] for cam in selected}
            for cam in selected:
                if self.stop_event.is_set():
                    break
                cameras[cam["id"]] = self.factory(
                    self.helper, cam, self.path / cam["id"]
                )
            ready_deadline = time.monotonic() + 55
            ready = False
            with (self.path / "teleop.jsonl").open("x") as out:
                while not self.stop_event.is_set() or not self.rows.empty():
                    try:
                        row = self.rows.get(timeout=0.1)
                        print(json.dumps(row, allow_nan=False), file=out)
                        first = row["host_monotonic_s"] if first is None else first
                        last = row["host_monotonic_s"]
                        samples += 1
                        if samples % 20 == 0:
                            out.flush()
                    except queue.Empty:
                        pass
                    if not self.stop_event.is_set():
                        health = [camera.check() for camera in cameras.values()]
                        if not ready and all(health) and samples:
                            ready = True
                            self.notify(
                                "recording",
                                f"Recording {len(cameras)} cameras and both arms",
                            )
                        if not ready and time.monotonic() > ready_deadline:
                            raise RuntimeError(
                                "Waiting for assigned camera frames timed out"
                            )
        except Exception as exc:
            errors.append(str(exc))
        finally:
            self.stop()
            for camera in cameras.values():
                try:
                    camera.stop()
                except Exception as exc:
                    errors.append(str(exc))
            for name, camera in cameras.items():
                try:
                    manifest["streams"][name] = camera.finish()
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
            if self.reason:
                errors.append(self.reason)
            if not samples or not manifest["streams"]:
                errors.append(
                    "Recording lacks a complete camera and telemetry interval"
                )
            if first is not None and manifest["streams"]:
                begin = max(
                    first,
                    self.started,
                    *(s["first_host_s"] for s in manifest["streams"].values()),
                )
                end = min(
                    last,
                    self.ended,
                    *(s["last_host_s"] for s in manifest["streams"].values()),
                )
                if begin >= end:
                    errors.append("The camera and telemetry timelines did not overlap")
                else:
                    manifest["common_host_interval_s"] = [begin, end]
            manifest.update(
                status="partial" if errors else "complete",
                errors=errors,
                telemetry_samples=samples,
                stop_host_s=self.ended,
            )
            try:
                _atomic_json(self.path / "manifest.json", manifest)
            except Exception as exc:
                errors.append(f"Could not save manifest: {exc}")
            self.notify(
                "idle",
                ("Partial recording: " + "; ".join(errors))
                if errors
                else "Recording saved",
                str(self.path),
            )
