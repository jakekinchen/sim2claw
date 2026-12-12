"""Resolve and audit the offline input for the SO-101 chess workcell."""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from .demo import GALLERY, WEB_ROOT, _asset_path


INPUT_ID = "c2-to-c1"
RECORDING_ID = "20260719T031324Z-bf91502b"
SOURCE_RECEIPT_SHA256 = "00d1a6b0375232be753f771b37f28117aa6d370778d16bb9b14ad2892c6a4c2f"
GALLERY_SHA256 = "bb1c0c146b34cd881cca264a81a6aadc36f6bf814b3afb5b5ffca826161f9442"
SCENE_URL = f"/{GALLERY}/scene_manifest.json"
TRACE_URL = f"/{GALLERY}/episodes/rank-01-{RECORDING_ID}.json"
VIDEO_URL = "/recording/overhead.mp4"
TELEMETRY_URL = "/api/v1/telemetry"
JOINTS = ("Shoulder pan", "Shoulder lift", "Elbow flex", "Wrist flex", "Wrist roll", "Gripper")
RECORDING_FILES = ("recording_receipt.json", "samples.jsonl", "overhead_c922.mp4")


class InputError(ValueError):
    """An input is unavailable or differs from its recorded manifest."""


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise InputError(f"Could not read {path.name}.") from error


def _json(raw: bytes, name: str) -> dict:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, ValueError) as error:
        raise InputError(f"{name} is not readable JSON.") from error
    if not isinstance(value, dict):
        raise InputError(f"{name} must contain a JSON object.")
    return value


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise InputError(f"Could not read {path.name}.") from error


def _verify(actual: str, expected: str, filename: str) -> None:
    if actual != expected:
        raise InputError(f"{filename} does not match the recorded checksum.")


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _joint_values(row: dict, key: str, name: str) -> list[float]:
    values = row.get(key)
    if not isinstance(values, list) or len(values) != len(JOINTS) or not all(map(_finite, values)):
        raise InputError(f"{name} has an invalid {key} row.")
    return values


def _decode_telemetry(raw: bytes) -> list[dict]:
    rows = []
    for index, line in enumerate(raw.splitlines()):
        name = f"samples.jsonl line {index + 1}"
        row = _json(line, name)
        if (
            row.get("schema_version") != "sim2claw.physical_teleoperation_sample.v1"
            or row.get("recording_id") != RECORDING_ID
            or type(row.get("sample_index")) is not int
            or row["sample_index"] != index
        ):
            raise InputError(f"{name} does not match the workcell recording or sample order.")
        timestamp = row.get("timestamp_monotonic_seconds")
        video_time = row.get("overhead_video_time_seconds")
        if (
            not _finite(timestamp)
            or not _finite(video_time)
            or timestamp < 0
            or video_time < 0
            or (rows and (timestamp <= rows[-1]["t"] or video_time <= rows[-1]["video_t"]))
        ):
            raise InputError(f"{name} has an invalid or out-of-order timestamp.")
        rows.append({
            "t": timestamp,
            "video_t": video_time,
            "measured": _joint_values(row, "follower_actual_position_degrees", name),
            "sent": _joint_values(row, "follower_command_degrees", name),
        })
    return rows


@lru_cache(maxsize=4)
def _read_recording(
    folder: Path,
    identities: tuple[tuple[int, int, int, int, int], ...],
) -> dict:
    receipt_bytes = _read(folder / "recording_receipt.json")
    receipt_hash = _sha256(receipt_bytes)
    if receipt_hash != SOURCE_RECEIPT_SHA256:
        raise InputError(f"Choose the retained recording folder for {RECORDING_ID}. Its receipt differs.")
    receipt = _json(receipt_bytes, "recording_receipt.json")
    if (
        receipt.get("schema_version") != "sim2claw.manipulation_source_recording_receipt.v1"
        or receipt.get("recording_id") != RECORDING_ID
        or receipt.get("mode") != "physical_follower"
        or receipt.get("samples_path") != "samples.jsonl"
    ):
        raise InputError(f"Choose the finalized C2 → C1 recording folder for {RECORDING_ID}.")
    video_receipt = receipt.get("overhead_video")
    if (
        not isinstance(video_receipt, dict)
        or video_receipt.get("video_path") != "overhead_c922.mp4"
        or video_receipt.get("status") != "completed"
    ):
        raise InputError("The recording receipt has no completed overhead video.")

    samples_bytes = _read(folder / "samples.jsonl")
    samples_hash = _sha256(samples_bytes)
    video_hash = _file_sha256(folder / "overhead_c922.mp4")
    _verify(samples_hash, receipt.get("samples_sha256"), "samples.jsonl")
    _verify(video_hash, video_receipt.get("video_sha256"), "overhead_c922.mp4")
    rows = _decode_telemetry(samples_bytes)
    if type(receipt.get("sample_count")) is not int or len(rows) < 2 or len(rows) != receipt["sample_count"]:
        raise InputError("The telemetry sample count does not match the recording receipt.")
    return {
        "rows": rows,
        "rotation_degrees": video_receipt.get("orientation_rotation_degrees", 0),
        "receipt_sha256": receipt_hash,
        "samples_sha256": samples_hash,
        "video_sha256": video_hash,
    }


def _recording(folder: Path) -> dict:
    file_stats = []
    for filename in RECORDING_FILES:
        try:
            path = folder / filename
            if path.is_symlink() or not path.is_file():
                raise OSError
            info = path.stat()
        except OSError as error:
            raise InputError(f"The recording folder needs {filename}.") from error
        file_stats.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return _read_recording(folder, tuple(file_stats))


def load_workcell(recording_dir: Path | None) -> dict:
    """Describe the installed workcell and the availability of its inputs."""
    problem = None
    recording = None
    if recording_dir is not None:
        try:
            recording = _recording(recording_dir)
        except InputError as error:
            problem = str(error)
    else:
        problem = "Build with the retained C2 → C1 recording to view this stream."
    streams = [
        {
            "id": "simulation",
            "title": "MuJoCo replay",
            "kind": "simulation",
            "state": "ready",
            "detail": "Published simulator poses on the simulation clock.",
        },
        {
            "id": "overhead",
            "title": "Overhead camera",
            "kind": "video",
            "state": "ready" if recording else "unavailable",
            "detail": problem or "Saved C922 video of the source recording.",
        },
        {
            "id": "joint_telemetry",
            "title": "Joint telemetry",
            "kind": "telemetry",
            "state": "ready" if recording else "unavailable",
            "detail": problem or "Measured joints and gateway-sent targets from the source recording.",
        },
    ]
    if recording:
        streams[1].update(url=VIDEO_URL, rotation_degrees=recording["rotation_degrees"])
        streams[2]["url"] = TELEMETRY_URL
    return {
        "id": "so101-chess-bench",
        "title": "SO-101 Chess Bench",
        "inputs": [{
            "id": INPUT_ID,
            "title": "C2 → C1",
            "inspection": {"scene_url": SCENE_URL, "trace_url": TRACE_URL},
            "streams": streams,
        }],
    }


def recording_asset(recording_dir: Path | None, route: str) -> Path | None:
    if recording_dir is None or route != VIDEO_URL:
        return None
    _recording(recording_dir)
    return recording_dir / "overhead_c922.mp4"


def recording_telemetry(recording_dir: Path | None) -> dict:
    if recording_dir is None:
        raise InputError("The retained C2 → C1 recording is unavailable.")
    return {
        "joints": list(JOINTS),
        "samples": _recording(recording_dir)["rows"],
        "time_basis": (
            "Host monotonic seconds from recording start. The video offset is a "
            "diagnostic association. The simulator has its own clock."
        ),
    }


def _replay() -> tuple[dict, dict, dict, int]:
    gallery_bytes = _read(WEB_ROOT / GALLERY / "gallery_manifest.json")
    _verify(_sha256(gallery_bytes), GALLERY_SHA256, "gallery_manifest.json")
    gallery = _json(gallery_bytes, "gallery_manifest.json")
    episode = next(entry for entry in gallery["episodes"] if entry["recording_id"] == RECORDING_ID)
    scene_bytes = _read(WEB_ROOT / SCENE_URL.lstrip("/"))
    trace_bytes = _read(WEB_ROOT / TRACE_URL.lstrip("/"))
    state_trace = episode["state_trace"]
    _verify(_sha256(scene_bytes), state_trace["scene_manifest_sha256"], "scene_manifest.json")
    _verify(_sha256(trace_bytes), state_trace["state_trace_sha256"], "C2 → C1 state trace")
    scene = _json(scene_bytes, "scene_manifest.json")
    trace = _json(trace_bytes, "C2 → C1 state trace")
    if trace["scene"]["manifest_revision_sha256"] != scene["revision_sha256"]:
        raise InputError("The replay trace belongs to a different scene revision.")
    frames = trace["frames"]
    if len(frames) != state_trace["frame_count"] or len(frames) < 2:
        raise InputError("The replay has an unexpected frame count.")
    times = [frame["t"] for frame in frames]
    if not all(map(_finite, times)) or times[0] < 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise InputError("The replay frame times are invalid.")
    assets = {mesh["asset_url"]: mesh["asset_sha256"] for mesh in scene["meshes"]}
    for url, expected in assets.items():
        asset = _asset_path(url)
        if asset is None:
            raise InputError("The scene points to an unsupported mesh.")
        _verify(_file_sha256(asset), expected, asset.name)
    return episode, trace, scene, len(assets)


def evaluate_input(input_id: str, recording_dir: Path | None) -> dict:
    """Audit the available assets and measure their recorded time coverage."""
    if input_id != INPUT_ID:
        raise InputError(f"Unknown workcell input {input_id!r}.")
    episode, trace, scene, mesh_count = _replay()
    frames = trace["frames"]
    height_index = 3 * trace["body_names"].index("brown_pawn_c2") + 2
    initial_height = frames[0]["p"][height_index]
    sampled_lift_mm = (max(frame["p"][height_index] for frame in frames) - initial_height) * 1000
    checks = [
        {
            "label": "3D replay frames",
            "passed": True,
            "value": len(frames),
            "unit": "frames",
            "description": "Matched the published trace checksum and verified increasing frame times.",
        },
        {
            "label": "Workcell meshes",
            "passed": True,
            "value": mesh_count,
            "unit": "meshes",
            "description": "Matched the mesh checksums and linked the trace to its scene revision.",
        },
    ]
    summary = None
    if recording_dir is not None:
        recording = _recording(recording_dir)
        rows = recording["rows"]
        summary = {
            "sample_count": len(rows),
            "max_gap_ms": round(max(b["t"] - a["t"] for a, b in zip(rows, rows[1:])) * 1000, 3),
            "receipt_sha256": recording["receipt_sha256"],
            "samples_sha256": recording["samples_sha256"],
            "video_sha256": recording["video_sha256"],
        }
        checks.append({
            "label": "Recorded joint samples",
            "passed": True,
            "value": len(rows),
            "unit": "samples",
            "description": "Matched source video and telemetry checksums and verified sample order.",
        })

    metrics = episode["metrics"]
    return {
        "schema_version": "sim2claw.replay_audit.v1",
        "proof_class": "offline_replay_audit",
        "recording_id": RECORDING_ID,
        "checks": checks,
        "result": {
            "passed": episode["task_consequence_success"],
            "peak_lift_mm": metrics["maximum_piece_rise_m"] * 1000,
            "final_distance_mm": metrics["final_target_distance_m"] * 1000,
            "collateral_displacement_mm": metrics["maximum_other_piece_displacement_m"] * 1000,
            "proof_class": "retained_action_frozen_simulation_replay",
        },
        "sampled_replay": {
            "peak_lift_mm": round(sampled_lift_mm, 3),
            "frame_count": len(frames),
        },
        "recording": summary,
        "source": {
            "gallery_sha256": GALLERY_SHA256,
            "scene_revision_sha256": scene["revision_sha256"],
            "trace_sha256": episode["state_trace"]["state_trace_sha256"],
            "original_episode_probe_receipt_sha256": episode["episode_probe_receipt_sha256"],
        },
    }
