"""Record hand-guided follower motion and four camera views on one Mac timeline."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import threading
import time
from datetime import UTC, datetime
from hashlib import sha256
from uuid import uuid4

from .digital_follower import follower_endpoint, normalize_raw, read_follower_passive
from .paths import REPO_ROOT
from .scene import ROBOT_JOINTS
from .sync_capture import Camera, assigned_cameras, inventory
from .teleop_recording import _atomic_json, _calibration_paths

CAMERA_CONFIG = REPO_ROOT / "configs/studio/sync_button_cameras.json"
PI_HOST = "vexy@vexy.local"
PI_FPS = 15
JOINT_HZ = 20


class PiCamera(Camera):
    """Receive complete JPEG frames and index them by local arrival time."""

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir()
        self.index = directory / "frames.jsonl"
        self.log = directory / "camera.log"
        self.raw = directory / "source.mjpeg"
        self.size = 0
        self.last_growth = time.monotonic()
        self.closed = False
        self.error = None
        command = [
            "/usr/bin/ssh", "-F", "/dev/null", "-T", "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes", "-oHostKeyAlias=192.168.1.117",
            "-oConnectTimeout=4", "-oServerAliveInterval=3", "-oServerAliveCountMax=2",
            PI_HOST, "exec rpicam-vid --nopreview --timeout 155sec --width 960 --height 540 "
            f"--framerate {PI_FPS} --codec mjpeg --quality 70 --flush --hflip --vflip "
            "--autofocus-mode manual --lens-position 4.0 --output -",
        ]
        with self.log.open("xb") as stderr:
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr)
        self.reader = threading.Thread(target=self._receive, name="pi-camera-reader")
        self.reader.start()

    def _receive(self):
        frame = 0
        pending = bytearray()
        try:
            with self.process.stdout as pipe, self.raw.open("xb") as raw, self.index.open("x", buffering=1) as index:
                for block in iter(lambda: pipe.read1(65536), b""):
                    pending.extend(block)
                    while (end := pending.find(b"\xff\xd9")) >= 0:
                        end += 2
                        if not pending.startswith(b"\xff\xd8"):
                            raise RuntimeError("Pi stream lost JPEG framing")
                        stamp = time.monotonic()
                        raw.write(pending[:end])
                        del pending[:end]
                        print(json.dumps({"frame": frame, "host_monotonic_s": stamp}), file=index)
                        frame += 1
                    if len(pending) > 2_000_000:
                        raise RuntimeError("Pi stream stopped delivering complete JPEGs")
        except Exception as error:
            self.error = error

    def check(self):
        if self.error:
            raise self.error
        return super().check()

    def stop(self):
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()

    def finish(self):
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=5)
        if self.reader.is_alive() or self.error:
            raise RuntimeError(f"Pi frame reader failed: {self.error or 'shutdown timed out'}")
        if not self.index.stat().st_size:
            raise RuntimeError(self.log.read_text()[-500:] or "No complete Pi frames arrived")
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "mjpeg", "-framerate", str(PI_FPS),
            "-i", str(self.raw), "-an", "-c:v", "copy", str(self.directory / "video.mov"),
        ], check=True, timeout=20)
        # The SSH client is normally terminated by stop(), so validate the file and index directly.
        return camera_interval(self.directory)


def camera_interval(directory):
    index = directory / "frames.jsonl"
    movie = directory / "video.mov"
    count, first, last = 0, None, None
    with index.open() as stream:
        for line in stream:
            row = json.loads(line)
            stamp = row["host_monotonic_s"]
            if row["frame"] != count or (last is not None and stamp <= last):
                raise RuntimeError("Camera frame index is out of order")
            first = stamp if first is None else first
            count, last = count + 1, stamp
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=nb_read_packets,width,height", "-of", "json", str(movie),
    ], text=True, timeout=15)
    video = json.loads(probe)["streams"][0]
    if count < 2 or int(video["nb_read_packets"]) != count:
        raise RuntimeError("Movie frame count disagrees with its timestamp index")
    return {
        "frames": count, "first_host_s": first, "last_host_s": last,
        "width": video["width"], "height": video["height"],
        "movie": f"{directory.name}/{movie.name}", "index": f"{directory.name}/{index.name}",
        "timestamp_basis": "mac_receive" if directory.name == "raspberry_pi" else "mac_capture_callback",
    }


def capture(helper, duration, stop):
    port, digest = follower_endpoint()
    calibration_bytes = _calibration_paths()["follower"].read_bytes()
    if sha256(calibration_bytes).hexdigest() != digest:
        raise RuntimeError("Follower calibration changed during preflight")
    calibration = json.loads(calibration_bytes)
    selected, missing = assigned_cameras(json.loads(CAMERA_CONFIG.read_text()), inventory())
    if missing:
        raise RuntimeError("Missing required USB camera: " + ", ".join(camera["id"] for camera in missing))

    def sample():
        started = time.monotonic()
        report = read_follower_passive(port)
        completed = time.monotonic()
        if not report["all_six_torque_off"]:
            raise RuntimeError(f"Follower torque is active on this sample: {report['torque']}")
        return {
            "host_monotonic_s": (started + completed) / 2,
            "read_start_host_s": started, "read_end_host_s": completed,
            "position_raw": report["raw"], "torque": report["torque"],
            "position_calibrated": normalize_raw(calibration, report["raw"]).tolist(),
        }

    sample()
    output = REPO_ROOT / "runs/hand-guided" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
    output.mkdir()
    manifest = {
        "schema": "sim2claw.hand_guided_recording.v1", "status": "recording",
        "proof_class": "physical_read_only", "follower_calibration_sha256": digest,
        "register_writes_sent": 0, "motion_commands_sent": 0, "physical_leader_opened": False,
        "clock": "Mac monotonic seconds, camera delivery/arrival and bracketed joint reads",
        "exposure_synchronized": False, "joints": list(ROBOT_JOINTS),
        "units": ["degrees"] * 5 + ["normalized_0_to_100"], "joint_log": "joints.jsonl",
        "target_joint_hz": JOINT_HZ, "camera_assignments": selected, "pi_host": PI_HOST,
        "streams": {}, "errors": [],
    }
    _atomic_json(output / "manifest.json", manifest)
    print(f"STARTING {output}", flush=True)
    cameras = {}
    samples = 0
    ready_at = None
    first = last = None
    delta_min, delta_max = [], []
    try:
        for camera in selected:
            cameras[camera["id"]] = Camera(helper, camera, output / camera["id"])
        cameras["raspberry_pi"] = PiCamera(output / "raspberry_pi")
        start_deadline = time.monotonic() + 22
        with (output / "joints.jsonl").open("x", buffering=1) as log:
            while not stop.is_set():
                started = time.monotonic()
                row = sample()
                health = [camera.check() for camera in cameras.values()]
                if ready_at is None and all(health):
                    ready_at = time.monotonic()
                    print(f"READY Four cameras and follower joints are recording. {duration:g} seconds remaining.", flush=True)
                if ready_at is None and time.monotonic() > start_deadline:
                    raise RuntimeError("Waiting for camera frames timed out: " + ", ".join(
                        name for name, ready in zip(cameras, health, strict=True) if not ready
                    ))
                print(json.dumps(row, allow_nan=False), file=log)
                samples += 1
                first = row["host_monotonic_s"] if first is None else first
                last = row["host_monotonic_s"]
                if ready_at is not None:
                    raw = row["position_raw"]
                    delta_min = [min(a, b) for a, b in zip(delta_min, raw, strict=True)] if delta_min else raw
                    delta_max = [max(a, b) for a, b in zip(delta_max, raw, strict=True)] if delta_max else raw
                    if last >= ready_at + duration:
                        break
                stop.wait(max(0.0, 1 / JOINT_HZ - (time.monotonic() - started)))
    except Exception as error:
        manifest["errors"].append(str(error))
    finally:
        for camera in cameras.values():
            try:
                camera.stop()
            except Exception as error:
                manifest["errors"].append(f"{camera.directory.name}: {error}")
        for name, camera in cameras.items():
            try:
                if isinstance(camera, PiCamera):
                    report = camera.finish()
                else:
                    camera.finish()
                    report = camera_interval(camera.directory)
                manifest["streams"][name] = report
            except Exception as error:
                manifest["errors"].append(f"{name}: {error}")
        streams = list(manifest["streams"].values())
        if ready_at is not None and len(streams) == 4 and first is not None:
            begin = max(first, ready_at, *(item["first_host_s"] for item in streams))
            end = min(last, *(item["last_host_s"] for item in streams))
            if begin < end:
                manifest["common_host_interval_s"] = [begin, end]
        if "common_host_interval_s" not in manifest:
            manifest["errors"].append("No complete interval shared by all four cameras and the joint log")
        manifest.update(status="partial" if manifest["errors"] else "complete", joint_samples=samples,
                        joint_raw_ranges_after_ready=list(zip(delta_min, delta_max, strict=True)))
        _atomic_json(output / "manifest.json", manifest)
        print(json.dumps({"directory": str(output), **manifest}, indent=2), flush=True)
    return 1 if manifest["errors"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-helper", required=True)
    parser.add_argument("--seconds", type=float, default=90, help="Record for this long after all sources are ready")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120:
        parser.error("--seconds must be between 1 and 120")
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    return capture(args.camera_helper, args.seconds, stop)


if __name__ == "__main__":
    raise SystemExit(main())
