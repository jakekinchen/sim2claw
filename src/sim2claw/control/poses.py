"""Calibration loading, LeRobot STS3215 unit conversions, named poses, and port discovery."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

JOINTS: tuple[str, ...] = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
MOTOR_IDS: dict[str, int] = {joint: idx for idx, joint in enumerate(JOINTS, start=1)}

DEFAULT_CALIBRATION_PATH = (
    Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
)
DEFAULT_FOLLOWER_SERIAL = "EXAMPLE002"
STS3215_MAX_RES = 4095.0

REST_RAW: dict[str, int] = {
    "shoulder_pan": 2023,
    "shoulder_lift": 944,
    "elbow_flex": 3063,
    "wrist_flex": 910,
    "wrist_roll": 1097,
    "gripper": 2019,
}

READY_POSE: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -35.0,
    "elbow_flex": 45.0,
    "wrist_flex": 45.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}

_FALLBACK_CALIBRATION: dict[str, dict[str, int]] = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 1094, "range_min": 721, "range_max": 3448},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": -703, "range_min": 890, "range_max": 3325},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": -168, "range_min": 875, "range_max": 3090},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": 250, "range_min": 880, "range_max": 3266},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 1015, "range_min": 0, "range_max": 4095},
    "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 97, "range_min": 2019, "range_max": 3497},
}


@dataclass(frozen=True)
class JointCalibration:
    name: str
    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int
    is_gripper: bool


def load_calibration(path: Path | str | None = None) -> dict[str, JointCalibration]:
    """Load SO-101 calibration JSON, falling back to default SO-101 limits if missing."""
    cal_path = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else _FALLBACK_CALIBRATION
    result: dict[str, JointCalibration] = {}
    for joint in JOINTS:
        entry = data.get(joint, _FALLBACK_CALIBRATION[joint])
        rmin, rmax = int(entry["range_min"]), int(entry["range_max"])
        if rmax <= rmin:
            raise ValueError(f"Invalid calibration range for '{joint}': {rmin}..{rmax}")
        result[joint] = JointCalibration(
            name=joint,
            id=int(entry.get("id", MOTOR_IDS[joint])),
            drive_mode=int(entry.get("drive_mode", 0)),
            homing_offset=int(entry.get("homing_offset", 0)),
            range_min=rmin,
            range_max=rmax,
            is_gripper=(joint == "gripper"),
        )
    return result


def raw_to_user(joint: str, raw: int, cal: Mapping[str, JointCalibration]) -> float:
    """Convert raw STS3215 encoder tick to LeRobot degrees (joints 1-5) or % (gripper)."""
    c = cal[joint]
    if c.is_gripper:
        clamped = min(c.range_max, max(c.range_min, int(raw)))
        pct = ((clamped - c.range_min) / (c.range_max - c.range_min)) * 100.0
        return 100.0 - pct if c.drive_mode else pct
    mid = (c.range_min + c.range_max) / 2.0
    return (int(raw) - mid) * 360.0 / STS3215_MAX_RES


def user_to_raw(joint: str, value: float, cal: Mapping[str, JointCalibration]) -> int:
    """Convert degrees (joints 1-5) or % (gripper) to raw tick, strictly clamped to EEPROM limits."""
    c = cal[joint]
    val = float(value)
    if c.is_gripper:
        pct = 100.0 - val if c.drive_mode else val
        bounded = min(100.0, max(0.0, pct))
        raw = round((bounded / 100.0) * (c.range_max - c.range_min) + c.range_min)
    else:
        mid = (c.range_min + c.range_max) / 2.0
        raw = round((val * STS3215_MAX_RES / 360.0) + mid)
    return max(c.range_min, min(c.range_max, int(raw)))


def pose_raw_to_user(raw: Mapping[str, int], cal: Mapping[str, JointCalibration]) -> dict[str, float]:
    """Convert joint -> raw ticks to joint -> user units."""
    return {joint: raw_to_user(joint, val, cal) for joint, val in raw.items()}


def pose_user_to_raw(user: Mapping[str, float], cal: Mapping[str, JointCalibration]) -> dict[str, int]:
    """Convert joint -> user units to strictly clamped raw ticks."""
    return {joint: user_to_raw(joint, val, cal) for joint, val in user.items()}


def joint_limits(cal: Mapping[str, JointCalibration]) -> dict[str, dict[str, float | str]]:
    """Return user-unit min/max limits and unit ('%' or 'deg') per joint."""
    return {
        j: (
            {"min": 0.0, "max": 100.0, "unit": "%"}
            if cal[j].is_gripper
            else {"min": raw_to_user(j, cal[j].range_min, cal), "max": raw_to_user(j, cal[j].range_max, cal), "unit": "deg"}
        )
        for j in JOINTS
    }


def named_poses(cal: Mapping[str, JointCalibration]) -> dict[str, dict[str, float]]:
    """Return standard named poses ('rest' and 'ready') in user units."""
    return {"rest": pose_raw_to_user(REST_RAW, cal), "ready": dict(READY_POSE)}


def discover_follower_port(serial: str = DEFAULT_FOLLOWER_SERIAL) -> str | None:
    """Locate the SO-101 follower serial port matching the given USB serial number."""
    for dev in sorted(Path("/dev").glob("cu.usbmodem*")):
        if serial in dev.name:
            return str(dev)
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    for port in list_ports.comports():
        if (port.serial_number and serial in port.serial_number) or (port.device and serial in port.device):
            return str(port.device)
    return None
