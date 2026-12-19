"""Decode SO101 recorder frames in presentation order and verify their timestamps."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def indexed_frames(
    directory: Path, indices: list[int]
) -> Iterator[tuple[dict, np.ndarray]]:
    """Yield requested frames once, in movie order, with their recorder rows."""
    wanted = set(indices)
    if not wanted or any(type(i) is not int or i < 0 for i in wanted):
        raise ValueError("Expected one or more nonnegative frame indices")
    cap = cv2.VideoCapture(str(directory / "video.mov"), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open the recorded movie")
        previous_pts = -math.inf
        with (directory / "frames.jsonl").open() as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                pts = row["video_pts_s"]
                if (
                    row["frame"] != index
                    or not math.isfinite(pts)
                    or pts <= previous_pts
                ):
                    raise ValueError(f"Invalid recorder timestamp or index at {index}")
                previous_pts = pts
                if not cap.grab():
                    raise ValueError(f"Movie ended before recorder frame {index}")
                if index not in wanted:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index}")
                # AVFoundation's MOV timescale and OpenCV's timestamp rounding
                # can differ by ~1 ms. A seek error in these 24–30 Hz recordings
                # is at least one frame interval.
                decoded = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isclose(pts, decoded, abs_tol=0.003, rel_tol=0):
                    raise ValueError(
                        f"Movie and recorder timestamps disagree at {index}"
                    )
                yield row, frame
                wanted.remove(index)
                if not wanted:
                    return
        raise ValueError(f"Frame indices absent from recorder: {sorted(wanted)}")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=False)
    for row, frame in indexed_frames(args.camera_directory, args.indices):
        path = args.output_directory / f"frame-{row['frame']:06d}.png"
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"Cannot write {path}")
        print(json.dumps({**row, "image": str(path)}))
