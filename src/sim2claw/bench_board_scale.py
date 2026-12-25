"""Recover local pitch from archived RGB-D and the dimensionless December board rim."""

import json
from io import BytesIO
from itertools import product

import cv2
import numpy as np


def _intrinsics(spec):
    k = np.eye(3)
    k[0, 0], k[1, 1] = spec["focal_length_px"]
    k[:2, 2] = spec["principal_point_px"]
    return k, np.asarray(spec["distortion_coefficients"])


def _tile_plane(z, calibration, rows):
    kd, dd = _intrinsics(calibration["intrinsics"]["depth"])
    kc, dc = _intrinsics(calibration["intrinsics"]["color"])
    if np.any(dd) or z.shape != (480, 848):
        raise ValueError("expected rectified 848 × 480 D405 metric depth")
    y, x = np.nonzero(np.isfinite(z) & (z > 0))
    rays = np.c_[(x - kd[0, 2]) / kd[0, 0], (y - kd[1, 2]) / kd[1, 1], np.ones(len(x))]
    pts = rays * z[y, x, None]
    transform = calibration["extrinsics"]["enumerated_depth_to_color"]
    pts = (
        pts @ np.array(transform["rotation_matrix_row_major"]).T
        + transform["translation_m"]
    )
    uv = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), kc, dc)[0][:, 0]
    cloud = pts[
        (uv[:, 0] > 135)
        & (uv[:, 0] < 775)
        & (uv[:, 1] >= rows[0])
        & (uv[:, 1] <= rows[1])
    ]
    if len(cloud) < 1000:
        raise ValueError("insufficient tile depth in the selected image strip")
    keep = cloud
    for _ in range(5):
        center = keep.mean(axis=0)
        normal = np.linalg.svd(keep - center, full_matrices=False)[2][-1]
        residual = (cloud - center) @ normal
        centered = residual - np.median(residual)
        keep = cloud[
            np.abs(centered) <= max(0.0004, 3 * 1.4826 * np.median(np.abs(centered)))
        ]
    center = keep.mean(axis=0)
    normal = np.linalg.svd(keep - center, full_matrices=False)[2][-1]
    p95 = np.percentile(abs((cloud - center) @ normal), 95) * 1000
    if p95 > 2:
        raise ValueError(
            "the selected tile strip does not support one plane within 2 mm"
        )
    return kc, dc, normal, center @ normal, float(p95)


def rgbd_pitch(color_image, depth_m, calibration, rows, windows):
    """Measure perpendicular spacing of four visually identified adjacent tile seams."""
    k, dist, normal, offset, p95 = _tile_plane(depth_m, calibration, rows)
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0.9).astype(float)
    gradient = (gray[:, 2:] - gray[:, :-2]) / 2
    y = np.arange(rows[0], rows[1] + 1, 2)
    seams = []
    overlay = color_image.copy()
    for left, right, sign in windows:
        signed = sign * gradient
        x = np.argmax(signed[y, left - 1 : right - 1], axis=1) + left
        low, peak, high = signed[y, x - 2], signed[y, x - 1], signed[y, x]
        curve = low - 2 * peak + high
        if (
            min(peak) < 8
            or np.any(curve >= 0)
            or np.any((x == left) | (x == right - 1))
        ):
            raise ValueError("tile seam is ambiguous within its archived search window")
        xy = np.c_[x + 0.5 * (low - high) / curve, y]
        for pixel in np.rint(xy).astype(int):
            cv2.circle(overlay, tuple(pixel), 1, (0, 250, 250), -1)
        rays = cv2.undistortPoints(xy[:, None], k, dist)[:, 0]
        rays = np.c_[rays, np.ones(len(rays))]
        seams.append(rays * (offset / (rays @ normal))[:, None])
    centers = np.array([s.mean(axis=0) for s in seams])
    direction = np.linalg.svd(
        np.vstack(np.asarray(seams) - centers[:, None]), full_matrices=False
    )[2][0]
    across = np.cross(direction, normal)
    across /= np.linalg.norm(across)
    pitch = abs(np.diff(centers @ across)) * 1000
    return {
        "adjacent_pitch_mm": pitch.tolist(),
        "mean_pitch_mm": float(pitch.mean()),
        "tile_plane_p95_mm": p95,
        "rows_px": rows,
    }, overlay


def _map(h, xy):
    return cv2.perspectiveTransform(np.asarray(xy, dtype=float).reshape(1, -1, 2), h)[0]


def rim_pitch(image, kinex, outer, radius, outside):
    """Fit this frame's grid using the Kinex survey only to name and seed corners."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    seed = cv2.findHomography(np.array(kinex["grid"]), np.array(kinex["pixels"]), 0)[0]
    board, pixels = [], []
    quadrants = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * 0.15
    for xy in product(range(1, 8), repeat=2):
        uv = _map(seed, [xy])[0]
        corner = cv2.cornerSubPix(
            gray,
            np.float32([[uv]]),
            (6, 6),
            (-1, -1),
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 0.01),
        )[0, 0]
        offset = corner - uv
        q = np.rint(_map(seed, xy + quadrants) + offset).astype(int)
        values = np.array([np.median(gray[y - 1 : y + 2, x - 1 : x + 2]) for x, y in q])
        a, b = values[[0, 3]], values[[1, 2]]
        if (
            np.linalg.norm(offset) <= 5
            and max(a.min() - b.max(), b.min() - a.max()) >= 30
        ):
            board.append(xy)
            pixels.append(corner)
    if len(board) < 10:
        raise ValueError("insufficient visible checker corners")
    board, pixels = np.array(board, dtype=float), np.array(pixels)
    h, inliers = cv2.findHomography(board, pixels, cv2.RANSAC, 1.6)
    if h is None or inliers.sum() < 10:
        raise ValueError("unable to register the home grid")
    used = inliers.ravel().astype(bool)
    inverse = np.linalg.inv(h)
    outer = np.array(outer, dtype=float)
    grid_corners = _map(inverse, outer)
    spans = np.linalg.norm(grid_corners - np.roll(grid_corners, -1, axis=0), axis=1)
    # Absolute mm require continuity with the July ruler measurement.
    length = outside["value_m"] * 1000
    delta = outside["uncertainty_m"] * 1000
    shifts = np.array(list(product([-radius, radius], repeat=2)))
    sensitivity = []
    for a, b in zip(outer, np.roll(outer, -1, axis=0), strict=True):
        lengths = np.linalg.norm(
            _map(inverse, a + shifts)[:, None] - _map(inverse, b + shifts), axis=2
        )
        sensitivity.append(
            [(length - delta) / lengths.max(), (length + delta) / lengths.min()]
        )
    overlay = image.copy()
    for uv in pixels[used]:
        cv2.drawMarker(
            overlay,
            tuple(np.rint(uv).astype(int)),
            (0, 240, 255),
            cv2.MARKER_CROSS,
            10,
            1,
        )
    cv2.polylines(overlay, [outer.astype(np.int32)], True, (240, 180, 0), 2)
    return {
        "corner_count": int(used.sum()),
        "grid_rms_px": float(
            np.sqrt(np.mean(np.sum((_map(h, board[used]) - pixels[used]) ** 2, axis=1)))
        ),
        "edges": ["near", "right", "far", "left"],
        "outside_span_in_squares": spans.tolist(),
        "conditional_pitch_mm": (length / spans).tolist(),
        "conditional_manual_reading_sensitivity_mm": np.asarray(sensitivity).tolist(),
    }, overlay


def board_scale(read, config, fixed, output):
    calibration = json.loads(read(config["rgbd_calibration_receipt"]))["calibration"]

    def color(name):
        image = cv2.imdecode(np.frombuffer(read(name), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"unreadable archived image: {name}")
        return image

    results = []
    for i, frame in enumerate(config["rgbd_frames"]):
        z = np.loadtxt(BytesIO(read(frame["depth"])), delimiter=",")
        report, overlay = rgbd_pitch(
            color(frame["color"]),
            z,
            calibration,
            frame["rows"],
            config["seam_search_windows_x_px"],
        )
        report["image"] = frame["color"]
        results.append(report)
        save_image(output / f"july-seams-{i + 1}.jpg", overlay)
    outside = json.loads(read(config["home_ruler_receipt"]))["board"][
        "outside_side_primary"
    ]
    rim, overlay = rim_pitch(
        color(config["december_home_c922"]),
        fixed["logitech"],
        config["outer_corners_px_a1_h1_h8_a8"],
        config["outer_corner_reading_sensitivity_px"],
        outside,
    )
    save_image(output / "december-rim.jpg", overlay)
    return {
        "july_rgbd": results,
        "december_rim": rim,
        "december_working_pitch_mm_if_same_board": round(
            float(np.median([r["mean_pitch_mm"] for r in results])), 1
        ),
        "december_independently_measured_pitch_mm": None,
    }


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"unable to save {path}")
