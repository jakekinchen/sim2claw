"""Observe dark pawns on a saved 1280x720 C922 still using verified SkillBridge geometry.

Offline saved-image entry point wrapping :mod:`sim2claw.neon_board_pawn`.
Connects explicitly to a compatible ``skill_bridge.perception`` implementation via:
- ``--skill-bridge-src <path-to-skill-bridge>``,
- ``SIM2CLAW_SKILL_BRIDGE_SRC=<path-to-skill-bridge>``, or
- an installed ``skill_bridge`` package in the active Python environment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from sim2claw.neon_board_pawn import (
    DEFAULT_MAX_HELD_OUT_ERROR_PX,
    DEFAULT_MIN_MATCH,
    NeonBoardPawnError,
    observe_saved_frame,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, help="Saved 1280x720 C922 still to inspect")
    parser.add_argument("output", type=Path, help="Directory for observation.json and review.jpg")
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs",
        help="Runs root containing the pinned reference image and board pose fit",
    )
    parser.add_argument(
        "--reference-image",
        type=Path,
        default=None,
        help="Optional explicit path to the pinned C922 reference image",
    )
    parser.add_argument(
        "--board-pose-fit",
        type=Path,
        default=None,
        help="Optional explicit path to the pinned board-pose-fit.json file",
    )
    parser.add_argument(
        "--skill-bridge-src",
        type=Path,
        default=None,
        help="Explicit path to a compatible SkillBridge checkout or src/ directory",
    )
    parser.add_argument(
        "--expected-skill-bridge-sha256",
        default=None,
        help="Optional expected SHA-256 of skill_bridge/perception.py",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_MIN_MATCH,
        help="Minimum normalized cross-correlation threshold",
    )
    parser.add_argument(
        "--max-held-out-error-px",
        type=float,
        default=DEFAULT_MAX_HELD_OUT_ERROR_PX,
        help="Maximum allowed held-out grid crossing projection error in pixels",
    )
    args = parser.parse_args(argv)
    try:
        receipt = observe_saved_frame(
            args.frame,
            args.output,
            runs_dir=args.runs,
            reference_image=args.reference_image,
            board_pose_fit=args.board_pose_fit,
            skill_bridge_src=args.skill_bridge_src,
            expected_skill_bridge_sha256=args.expected_skill_bridge_sha256,
            min_match=args.threshold,
            max_held_out_error_px=args.max_held_out_error_px,
        )
    except NeonBoardPawnError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        receipt["status"],
        receipt.get("reason", ""),
        [
            (square, item["status"], item.get("correlation"))
            for square, item in receipt.get("squares", {}).items()
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
