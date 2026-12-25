"""Re-evaluate the saved stills of a stopped pre-close exposure burst offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from sim2claw.control import chess_transfer, wrist_observer
from sim2claw.control.poses import JOINTS


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _capture_rows(index: Path, sequences: list[int], camera_id: str) -> list[dict]:
    """Join by camera sequence, never by nominal FPS or array index."""
    wanted = set(sequences)
    rows = []
    with index.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Malformed wrist frame index")
            if row.get("seq") not in wanted:
                continue
            if type(row["seq"]) is not int or row.get("camera_id") != camera_id:
                raise ValueError("Wrong camera or sequence")
            mono = row.get("t_exposure_mono")
            if not _finite(mono) or mono <= 0 or (rows and mono <= rows[-1]["t_exposure_mono"]):
                raise ValueError("Missing or unordered exposure times")
            skew = row.get("arm_skew_ms")
            if not _finite(skew) or abs(skew) > wrist_observer.MAX_POSE_SKEW_S * 1000:
                raise ValueError("Missing or stale recorded pose")
            pose = row.get("arm_positions")
            if not isinstance(pose, dict) or not all(_finite(pose.get(j)) for j in JOINTS):
                raise ValueError("Incomplete recorded joint positions")
            rows.append(row)
    if [r["seq"] for r in rows] != sequences:
        raise ValueError("Missing, duplicate or unordered sequence in wrist index")
    return rows


def load_burst(root: Path):
    receipt = json.loads((root / "trial_receipt.json").read_text())
    if not isinstance(receipt, dict):
        raise ValueError("Invalid receipt")
    alignment = receipt.get("wrist_alignment")
    pickup = receipt.get("pickup_alignment")
    if not isinstance(alignment, dict) or not isinstance(pickup, dict):
        raise ValueError("Expected wrist and pickup alignment records")
    steps = pickup.get("steps_executed")
    if (receipt.get("stage") != "wrist_preclose_align"
            or alignment.get("reason") != "wrist_exposure_unstable"
            or type(steps) is not int or steps != 0):
        raise ValueError("Expected a stopped initial pre-close exposure check")
    cal = wrist_observer.load_wrist_calibration()
    board = chess_transfer.load_board_calibration()
    if (receipt.get("wrist_calibration_id") != cal.calibration_id
            or receipt.get("calibration_id") != board.calibration_id):
        raise ValueError("Recording and local calibration IDs differ")

    files = sorted((int(p.stem.rsplit("_s", 1)[1]), p)
                   for p in root.glob("wrist_preclose_light_s*.jpg"))
    if (not files or len(set(seq for seq, _ in files)) != len(files)
            or type(alignment.get("attempts")) is not int or type(alignment.get("frame_seq")) is not int
            or len(files) != alignment.get("attempts")
            or files[-1][0] != alignment.get("frame_seq")):
        raise ValueError("Incomplete or mixed exposure burst")
    paths = list(root.glob("wrist_*_frames.jsonl"))
    if len(paths) != 1:
        raise ValueError("Expected a single wrist frame index")
    if receipt.get("from_sq") and receipt.get("to_sq"):
        expected = f"wrist_{receipt['from_sq']}_{receipt['to_sq']}_frames.jsonl"
        if paths[0].name != expected:
            raise ValueError("Wrist frame index belongs to a different transfer")
    recording = receipt.get("wrist_recording")
    if recording is not None and (
        not isinstance(recording, dict) or recording.get("ok") is not True
        or recording.get("camera_id") != cal.camera_id
        or Path(recording.get("frames_path", "")).name != paths[0].name
        or not (recording["first_seq"] <= files[0][0] <= files[-1][0] <= recording["last_seq"])
    ):
        raise ValueError("Mismatched wrist recording metadata")
    rows = _capture_rows(paths[0], [seq for seq, _ in files], cal.camera_id)
    samples = []
    for (_, path), row in zip(files, rows, strict=True):
        data = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (720, 1280, 3):
            raise ValueError(f"Missing or malformed wrist frame {path.name}")
        samples.append((row, image, hashlib.sha256(data).hexdigest()))
    return cal, board, samples, receipt


def _compare_overhead(receipt, board, joints, result) -> dict | None:
    """The earlier overhead observation is contextual and has no vote in perception."""
    source = receipt.get("source_observation")
    square = receipt.get("from_sq")
    if not (result.ok and square and isinstance(source, dict) and source.get("ok") is True
            and source.get("square") == square and source.get("status") == "occupied"
            and source.get("source") == "gyroid_overhead_direct"
            and all(_finite(source.get(k)) for k in ("df_mm", "dr_mm"))):
        return None
    f, r, _ = chess_transfer._pinch_rel_square_mm(joints, square, board)
    other = (f - source["df_mm"], r - source["dr_mm"])
    difference = math.dist(other, (result.df_err_mm, result.dr_err_mm))
    return {
        "description": "Final encoder FK minus earlier overhead observation, not synchronized ground truth",
        "fk_minus_overhead_mm": [round(x, 3) for x in other],
        "disagreement_mm": round(difference, 3),
    }


def replay(root: Path) -> dict:
    """Report estimates separately from the recorded rejection. Never issue a command."""
    from sim2claw.control import wrist_lowlight

    cal, board, samples, receipt = load_burst(root)
    frames, sources = [], []
    for row, image, digest in samples:
        joints = row["arm_positions"]
        alignment = chess_transfer.pawn_alignment(joints, board)
        pose = wrist_lowlight.PoseContext(
            fk_z_mm=float(chess_transfer.pinch_board_mm(joints, board)[2]),
            jaw_yaw_deg=float(alignment["yaw_deg"]),
            pitch_tilt_deg=float(alignment["tilt_deg"]),
            positions_deg=joints,
            frame_seq=row["seq"],
            t_exposure_mono=row["t_exposure_mono"],
            pose_skew_ms=row["arm_skew_ms"],
        )
        frames.append((image, pose))
        sources.append({"seq": pose.frame_seq, "sha256": digest, "fk_z_mm": pose.fk_z_mm,
                        "t_exposure_mono": pose.t_exposure_mono, "pose_skew_ms": pose.pose_skew_ms,
                        "jaw_yaw_deg": pose.jaw_yaw_deg, "pitch_tilt_deg": pose.pitch_tilt_deg})
    result = wrist_lowlight.estimate_preclose_multiframe(frames, cal=cal)
    return {
        "source_sha256": {
            Path(mod.__file__).name: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
            for mod in (wrist_lowlight, wrist_observer, chess_transfer)
        },
        "hardware_authority": False,
        "live_correction_allowed": False,
        "recorded_rejection": "wrist_exposure_unstable",
        "pose_source": "nearest recorded sample only, no two-sided exposure brackets",
        "board_calibration": board.calibration_id,
        "wrist_calibration": cal.calibration_id,
        "sources": sources,
        "offset_convention": "arm relative to pawn in board file and rank axes, mm",
        "overhead_context": _compare_overhead(receipt, board, samples[-1][0]["arm_positions"], result),
        "estimate": result.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="controller directory containing trial_receipt.json")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.recording), allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
