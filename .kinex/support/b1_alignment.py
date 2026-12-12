"""Measure stationary jaw-to-B1 image offsets on the December 1 workcell."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

REFERENCE = Path("runs/kinex-uvc-Y0AORN")
REFERENCE_DIGESTS = {
    "logitech": "5952e12e93165750771ac5342b98bc673ac05bb56f6da333be62a1c7e73f0198",
    "pi-board": "5c9a75163fe39bb39f12149719a1f38602007ee97082705b4873bfdaa42e8a6c",
}
# Pixel observations on the reference stills. The far Pi pawn overlaps D1.
# Only its upper-right crown silhouette is distinctive and visible.
VIEWS = {
    "logitech": dict(size=(1280, 720), crown=(599, 371), crown_box=(586, 355, 612, 387),
                     anchors=[(448, 434, 497, 474), (425, 144, 480, 189)],
                     pad_box=(515, 112, 710, 357)),
    "pi-board": dict(size=(864, 1536), crown=(549, 776), crown_box=(539, 758, 571, 791),
                     anchors=[(9, 1045, 220, 1150), (669, 938, 790, 998)],
                     pad_box=(525, 430, 680, 749)),
}


def crop(im, box):
    x, y, right, bottom = box
    return im[y:bottom, x:right]


def match(reference, frame, box, radius, offset=(0, 0)):
    template = crop(reference, box)
    x, y, right, bottom = box
    dx, dy = offset
    height, width = frame.shape[:2]
    search = (max(0, x+dx-radius), max(0, y+dy-radius),
              min(width, right+dx+radius), min(height, bottom+dy+radius))
    scores = cv2.matchTemplate(crop(frame, search), template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    return np.array([search[0]+u-x, search[1]+v-y]), score


def pads(frame, box, side):
    hue, saturation, value = cv2.split(cv2.cvtColor(crop(frame, box), cv2.COLOR_BGR2HSV))
    mask = ((hue <= 4) | (hue >= 162)) & (saturation >= 55) & (value >= 85)
    mask = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    components = [p+box[:2] for (_, _, w, h, area), p in zip(stats[1:], centers[1:])
                  if 160 <= area <= 1250 and 13 <= w <= 65 and 15 <= h <= 52]
    if side:
        if len(components) == 1:
            return components
    else:
        pairs = [(a, b) for a in components for b in components
                 if 37 <= b[0]-a[0] <= 78 and abs(b[1]-a[1]) <= 13]
        if len(pairs) == 1:
            return list(pairs[0])
    raise ValueError("jaw pads missing or ambiguous in the measured approach region")


ROLLED_REFERENCE = Path("runs/kinex-physical-b1-bdz_jfzu/b1-jaw-roll-correspondence/reference")
ROLLED_PADS = {
    "pi-board": ("pi.jpg", "4e89ee907ec530defd8ed3168dcc265afbba676e24a44d504522fc9b16bd743e",
                 [(554, 663), (591, 640)]),
    "logitech": ("logitech.jpg", "09c7c63de6f706d6718a6188278e91a86a027b33354340143626910df348058c",
                 [(568, 278), (621, 252)]),
}


def identified_pads(name, frame):
    filename, digest, centers = ROLLED_PADS[name]
    path = ROLLED_REFERENCE/filename
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        return None
    ref = cv2.imread(str(path))
    points = []
    for x, y in centers:
        shift, score = match(ref, frame, (x-20, y-22, x+21, y+23), 34)
        if score < .85 or np.max(abs(shift)) >= 32:
            return None
        points.append(np.array([x, y])+shift)
    # These identities were established by opening only the gripper at a
    # stationary, rolled viewpoint. Both reference silhouettes must persist.
    dx, dy = points[1]-points[0]
    if not (25 <= dx <= 80 and -48 <= dy <= -13):
        return None
    return points


def register_board(name, ref, image):
    cfg = VIEWS[name]
    width, height = cfg["size"]
    if abs(image.shape[1]/image.shape[0]-width/height) > .001:
        raise ValueError("unexpected camera aspect ratio")
    frame = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    matches = [match(ref, frame, box, 18) for box in cfg["anchors"]]
    shifts, scores = zip(*matches)
    if min(scores) < .78 or np.linalg.norm(shifts[0]-shifts[1]) > 5:
        raise ValueError("fixed board landmarks did not register")
    offset = np.rint(np.mean(shifts, axis=0)).astype(int)
    return frame, offset, scores


def fixed_view_images(name, capture, source, reference_receipt):
    camera = next(c for c in source["cameras"] if c["name"] == name)
    reference = next(c for c in reference_receipt["cameras"] if c["name"] == name)
    for key in ("model_id", "unique_id", "host", "rotation_degrees", "size_px"):
        if camera.get(key) != reference.get(key):
            raise ValueError("camera identity or capture geometry changed")
    photo = capture / camera["file"]
    ref_path = REFERENCE / reference["file"]
    if hashlib.sha256(ref_path.read_bytes()).hexdigest() != REFERENCE_DIGESTS[name]:
        raise ValueError("reference frame differs from the annotated original")
    frame, ref = cv2.imread(str(photo)), cv2.imread(str(ref_path))
    if frame is None or ref is None:
        raise ValueError("capture or reference image unavailable")
    return photo, frame, ref


def measure(name, ref, image):
    cfg = VIEWS[name]
    width, height = cfg["size"]
    frame, offset, scores = register_board(name, ref, image)
    shift, score = match(ref, frame, cfg["crown_box"], 5, offset)
    if score < .84 or np.linalg.norm(shift-offset) > 5:
        raise ValueError("B1 crown silhouette did not match its board location")
    crown = np.array(cfg["crown"]) + shift
    box = np.array(cfg["pad_box"]) + np.tile(offset, 2)
    identified = identified_pads(name, frame)
    points = identified if identified is not None else pads(frame, box, name == "pi-board")
    center = np.mean(points, axis=0)
    return dict(pad_centers_px=np.round(points, 1).tolist(), crown_px=crown.tolist(),
                feature_kind="two_distinct_pads" if len(points) == 2 else "overlapping_pad_silhouette",
                identified_fingers_px=None if identified is None else {
                    "fixed": identified[0].tolist(), "moving": identified[1].tolist()},
                projected_midpoint_px=center.round(1).tolist() if len(points) == 2 else None,
                pad_center_minus_crown_px=(center-crown).round(1).tolist(),
                crown_match=round(score, 3), board_matches=np.round(scores, 3).tolist(),
                measurement_size_px=[width, height])


WRIST_REFERENCE = Path("runs/kinex-physical-b1-bdz_jfzu/b1-wrist-pi-registration/innomaker-312.jpg")
WRIST_SHA256 = "044876638162dba8bfc9065161e95ca89c7d0861ea6cd5fa55914645acd0b6df"


def measure_unrolled_wrist(frame):
    """Track B1 separately from A2 within the registered wrist viewpoint."""
    if frame is None or frame.shape[:2] != (720, 1280):
        raise ValueError("unexpected wrist image geometry")
    if hashlib.sha256(WRIST_REFERENCE.read_bytes()).hexdigest() != WRIST_SHA256:
        raise ValueError("wrist registration reference changed")
    ref = cv2.imread(str(WRIST_REFERENCE))
    # Local A/B grid crossings and the rank-four board seam. Their shifts
    # bound where the pawn templates may match as the wrist viewpoint changes.
    boxes = [(166, 450, 217, 495), (311, 503, 350, 537), (539, 449, 579, 500)]
    shifts, scores = zip(*(match(ref, frame, box, 72) for box in boxes))
    if min(scores) < .88 or np.max(np.ptp(shifts, axis=0)) > 24:
        raise ValueError("wrist viewpoint outside the registered B1 and A2 patch")
    near_shift = shifts[0]
    labels = [
        ("b1_neck", (119, 527), (86, 491, 156, 555)),
        ("a2_base", (283, 409), (251, 383, 309, 442)),
    ]
    found = {}
    for label, location, box in labels:
        shift, score = match(ref, frame, box, 16, near_shift)
        if score < .88 or np.max(np.abs(shift-near_shift)) >= 15:
            raise ValueError(f"{label} unavailable in its registered square")
        found[label] = np.array(location) + shift
    tips = []
    for x, y in [(406, 339), (414, 572)]:
        shift, score = match(ref, frame, (x-17, y-17, x+18, y+18), 9)
        if score < .90 or np.max(np.abs(shift)) >= 8:
            raise ValueError("wrist finger geometry changed")
        tips.append(np.array([x, y])+shift)
    return {
        "b1_neck_px": found["b1_neck"].tolist(),
        "a2_base_px": found["a2_base"].tolist(),
        "inward_pad_marks_px": np.array(tips).tolist(),
        "pad_midpoint_minus_b1_neck_px": (np.mean(tips, axis=0)-found["b1_neck"]).tolist(),
        "grid_patch_scores": np.round(scores, 3).tolist(),
        "reference": str(WRIST_REFERENCE),
        "proof_class": "wrist_image_alignment_only",
    }


def measure_wrist(frame):
    try:
        return measure_unrolled_wrist(frame)
    except ValueError as original:
        if frame is None or frame.shape[:2] != (720, 1280):
            raise
        path = ROLLED_REFERENCE/"innomaker-312.jpg"
        digest = "b8737cfc2a25c5a6af9824aff5ce98eae6e4f6e267e2063724db9dfa515428f3"
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise original
        ref = cv2.imread(str(path))
        boxes = [(128,470,176,515), (430,435,480,479), (526,480,566,519)]
        shifts, scores = zip(*(match(ref, frame, box, 72) for box in boxes))
        if min(scores) < .90 or np.max(np.ptp(shifts, axis=0)) > 16:
            raise original
    shift, score = match(ref, frame, (91,311,196,414), 20, shifts[0])
    if score < .88 or np.max(abs(shift-shifts[0])) >= 16:
        raise ValueError("B1 crown unavailable in the rolled wrist view")
    crown = np.array([160,374])+shift
    fixed, fixed_score = match(ref, frame, (389,322,424,357), 9)
    moving, moving_score = match(ref, frame, (396,555,433,591), 104)
    if (fixed_score < .90 or np.max(abs(fixed)) >= 8 or moving_score < .80 or
            abs(moving[0]) > 16 or not -10 <= moving[1] <= 72):
        raise ValueError("both identified fingers are required in the rolled wrist view")
    pads_xy = np.array([[406,339]+fixed, [414,572]+moving])
    return {
        "b1_crown_px": crown.tolist(),
        "identified_fingers_px": {"fixed": pads_xy[0].tolist(), "moving": pads_xy[1].tolist()},
        "inward_pad_marks_px": pads_xy.tolist(),
        "pad_midpoint_minus_b1_crown_px": (pads_xy.mean(axis=0)-crown).tolist(),
        "reference": str(path),
        "proof_class": "wrist_image_alignment_only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    source = json.loads((args.capture/"receipt.json").read_text())
    reference_receipt = json.loads((REFERENCE/"receipt.json").read_text())
    result = dict(proof_class="physical_camera_image_offsets", target="B1 visible crown",
                  reference=str(REFERENCE), capture_receipt=str(args.capture/"receipt.json"),
                  views={}, motor_commands=0)
    for name in VIEWS:
        try:
            photo, frame, ref = fixed_view_images(name, args.capture, source, reference_receipt)
            observation = measure(name, ref, frame)
            observation["sha256"] = hashlib.sha256(photo.read_bytes()).hexdigest()
            result["views"][name] = observation
        except (KeyError, StopIteration, ValueError, OSError) as exc:
            result["views"][name] = {"unavailable": str(exc) or "missing camera"}
    result["both_views_measured"] = all("crown_px" in v for v in result["views"].values())
    try:
        wrist = next(c for c in source["cameras"] if c["name"] == "innomaker-312")
        if wrist.get("unique_id") != "0x31200000c456366" or wrist.get("rotation_degrees") != 0:
            raise ValueError("wrist camera identity or orientation changed")
        result["wrist"] = measure_wrist(cv2.imread(str(args.capture/wrist["file"])))
    except (KeyError, StopIteration, ValueError, OSError) as exc:
        result["wrist"] = {"unavailable": str(exc) or "missing wrist camera"}
    wrist_visible = any(key in result["wrist"] for key in ("b1_neck_px", "b1_crown_px"))
    result["wrist_and_pi_measured"] = wrist_visible and "crown_px" in result["views"]["pi-board"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
