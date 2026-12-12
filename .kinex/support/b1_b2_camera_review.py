"""Create a camera review sheet and crown matches for the registered B1/B2 patch."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from b1_alignment import REFERENCE, REFERENCE_DIGESTS, VIEWS, fixed_view_images, match, register_board
from calibrated_pawn_route import DECEMBER_SURVEY_SQUARE_PITCH_MM, crown_position, project_board_point


WORKCELL = Path("runs/kinex-physical-b1-bdz_jfzu/board-pose-fit.json")
MATCH_THRESHOLD = .84
MINIMUM_SCORE_LEAD = .12


def measure_view(name, capture, captures, reference_receipt, calibration, crown_board_mm):
    path, image, reference = fixed_view_images(name, capture, captures, reference_receipt)
    frame, offset, anchors = register_board(name, reference, image)
    expected_origin = project_board_point(calibration, name, crown_board_mm)
    config = VIEWS[name]
    center = np.array(config["crown"])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    marks = {}
    for index, square in enumerate(("B1", "B2")):
        position = crown_board_mm + [0., index * DECEMBER_SURVEY_SQUARE_PITCH_MM, 0.]
        displacement = project_board_point(calibration, name, position) - expected_origin
        anchor = offset + np.rint(displacement).astype(int)
        found, score = match(ref_gray, gray, config["crown_box"], 10, anchor)
        if not np.isfinite(score):
            raise ValueError("Crown template score is unavailable.")
        marks[square] = {
            "search_center_px": (anchor + center).tolist(),
            "best_match_px": (found + center).tolist(),
            "score": float(score),
        }
    a, b = (marks[square]["score"] for square in ("B1", "B2"))
    if a >= MATCH_THRESHOLD and a - b >= MINIMUM_SCORE_LEAD:
        preference = "B1"
    elif b >= MATCH_THRESHOLD and b - a >= MINIMUM_SCORE_LEAD:
        preference = "B2"
    else:
        preference = None

    for square, color in (("B1", (70, 225, 255)), ("B2", (90, 250, 130))):
        x, y = marks[square]["search_center_px"]
        cv2.circle(frame, (x, y), 13, color, 2, cv2.LINE_AA)
        cv2.putText(frame, square, (x + 14, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    .58, color, 2, cv2.LINE_AA)
        if preference == square:
            cv2.drawMarker(frame, tuple(marks[square]["best_match_px"]), color,
                           cv2.MARKER_CROSS, 13, 2)
    points = np.array([v["search_center_px"] for v in marks.values()])
    lo = np.maximum(points.min(0) - [105, 72], 0)
    hi = np.minimum(points.max(0) + [105, 90], [frame.shape[1], frame.shape[0]])
    patch = frame[lo[1]:hi[1], lo[0]:hi[0]]
    evidence = {
        "frame": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "board_shift_px": offset.tolist(),
        "board_anchor_scores": [float(score) for score in anchors],
        "crown_template_matches": marks,
        "preferred_square": preference,
    }
    return evidence, patch


def run(capture):
    receipt = capture / "receipt.json"
    captures = json.loads(receipt.read_text())
    calibration = json.loads(WORKCELL.read_text())
    reference_receipt = json.loads((REFERENCE / "receipt.json").read_text())
    crown = crown_position(calibration, {name: {"crown_px": value["crown"]} for name, value in VIEWS.items()})
    report = {
        "proof_class": "stationary_camera_review",
        "capture_receipt": str(receipt.resolve()),
        "fixed_camera_fit_sha256": hashlib.sha256(WORKCELL.read_bytes()).hexdigest(),
        "reference_images_sha256": REFERENCE_DIGESTS,
        "views": {},
        "placement_verified": False,
    }
    for name in VIEWS:
        try:
            evidence, patch = measure_view(name, capture, captures, reference_receipt, calibration, crown)
            image_path = capture / f"{name}-b1-b2-review.jpg"
            if not cv2.imwrite(str(image_path), patch):
                raise OSError(f"Unable to save {image_path.name}.")
            report["views"][name] = {**evidence, "review_image": str(image_path.resolve())}
        except (KeyError, StopIteration, ValueError, OSError, cv2.error) as error:
            report["views"][name] = {"unavailable": str(error) or "Camera missing from capture."}

    preferences = {view.get("preferred_square") for view in report["views"].values()}
    report["matching_crown_square"] = next(iter(preferences)) if len(preferences) == 1 else None
    report["review_needed"] = [
        "Compare registered before and after frames.",
        "Confirm the same pawn is upright and released on B2, B1 is empty, and neighbors are undisturbed.",
    ]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.capture), indent=2, allow_nan=False))
