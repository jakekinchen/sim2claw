"""Read retained local bench artifacts without invoking acquisition scripts."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import REPO_ROOT

SURVEY = "runs/kinex-board-calibration-dec01/"
B1 = "runs/kinex-physical-b1-bdz_jfzu/"
MANIFEST = REPO_ROOT / "configs/evaluations/so101_bench_replay_v1.json"


class Evidence:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads(MANIFEST.read_text())

    def read(self, name):
        data = (self.root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.manifest["sha256"][name]:
            raise ValueError(f"source identity changed: {name}")
        return data

    def json(self, name):
        return json.loads(self.read(name))

    def trace(self, name):
        rows = [json.loads(line) for line in self.read(name).splitlines()]

        def column(key):
            return np.asarray([r[key] for r in rows])

        def clock(key):
            return np.asarray([r["observability_timestamps"][key] for r in rows])

        command = clock("follower_command_call_completed_monotonic_seconds")
        read = clock("follower_position_read_completed_monotonic_seconds")
        u, q = (
            column("follower_command_degrees"),
            column("follower_actual_position_degrees"),
        )
        if (
            len(q) < 2
            or q.shape != (len(rows), 6)
            or q.shape != u.shape
            or not all(np.isfinite(x).all() for x in (u, q, read, command))
            or np.any(np.diff(command) <= 0)
            or np.any(np.diff(read) <= 0)
            or np.any(read < command)
        ):
            raise ValueError(f"invalid telemetry or observation clocks: {name}")
        return Trace(
            command - command[0],
            read - command[0],
            u,
            q,
            column("wall_time"),
            column("phase"),
        )


@dataclass
class Trace:
    command_s: np.ndarray
    read_s: np.ndarray
    action: np.ndarray
    observation: np.ndarray
    wall_time: np.ndarray
    phase: np.ndarray


def wrist_landmarks(entry):
    # Undo the survey's original ideal-pinhole preprocessing, exactly as bundle.py.
    uv = (np.asarray(entry["corners_undistorted_px"]) - [640.0, 360.0]) / 875.58
    native = [640.0, 360.0] + 875.58 * uv * (
        1 - 0.292 * np.sum(uv**2, axis=1, keepdims=True)
    )
    return np.asarray(entry["corners_board_mm"]) * (0.0405 / 44.45), native


def logitech_pads(components):
    pair = sorted([x[0] for x in components["logitech"] if x[0][1] > 185])
    if len(pair) != 2:
        raise ValueError("C922 two-pad correspondence unavailable")
    return np.asarray(pair)
