"""Project the observed SO-101 twin into fixed bench cameras using only board corners for registration.

The image anchors identify grid crossings in each view. The arm is never used
to fit the camera, so its projected locations can be compared independently.
This offline diagnostic sends no hardware commands.
"""

import argparse
import hashlib
import itertools
import json
from datetime import datetime
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np
from scipy.optimize import least_squares

from sim2claw.current_workcell import current_square_center
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.sync_route import MEASURED_FOLLOWER_PROFILE, SyncRoute


def warp(h, points):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), h)[:, 0]


def crossings(image, anchors):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    a = np.asarray(anchors, dtype=float)
    if a.ndim != 2 or a.shape[1] != 4 or len(a) < 4 or not np.isfinite(a).all():
        raise ValueError("Need at least four finite labeled board crossings")
    homography, _ = cv.findHomography(a[:, :2], a[:, 2:])
    if homography is None:
        raise ValueError("Board anchors do not define a plane")
    grid, pixels = [], []
    for x in range(1, 8):
        for y in range(1, 8):
            grid_point = np.array([x, y])
            seed = warp(homography, [grid_point])[0]
            if np.any(seed < 18) or np.any(seed > np.array(gray.shape[::-1]) - 18):
                continue
            # The two diagonals must have opposite square colors. Reject a pawn
            # or a board rim masquerading as a crossing.
            corners = cv.cornerSubPix(
                gray,
                seed.reshape(1, 1, 2).copy(),
                (5, 5),
                (-1, -1),
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 40, 0.015),
            )
            corner = corners[0, 0]
            if np.linalg.norm(seed - corner) > 6:
                continue
            quadrants = []
            for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                offsets = [
                    [dx * s, dy * t]
                    for s in (0.10, 0.15, 0.20)
                    for t in (0.10, 0.15, 0.20)
                ]
                pts = np.rint(
                    warp(homography, grid_point + np.array(offsets)) + (corner - seed)
                ).astype(int)
                if np.any(pts < 0) or np.any(pts >= gray.shape[::-1]):
                    break
                quadrants.append(np.median(gray[pts[:, 1], pts[:, 0]]))
            if len(quadrants) != 4:
                continue
            tl, tr, bl, br = quadrants
            contrast = (
                min(tr, bl) - max(tl, br)
                if (x + y) % 2 == 0
                else min(tl, br) - max(tr, bl)
            )
            if contrast >= 22:
                grid.append([x, y])
                pixels.append(corner)
    return np.array(grid, dtype=float), np.array(pixels, dtype=float)


def project(camera, pts, size):
    w, h = size
    focal = camera[-1]
    k = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=float)
    return cv.projectPoints(
        np.asarray(pts, dtype=float), camera[:3], camera[3:6], k, None
    )[0][:, 0]


def fit_camera(image, anchors, pitch):
    if image is None or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError(
            "Camera fitting needs a decoded image and a positive board pitch"
        )
    size = image.shape[1::-1]
    grid, px = crossings(image, anchors)
    seed_ids = {tuple(a[:2]) for a in anchors}
    check = np.array([(x + 2 * y) % 4 == 0 and (x, y) not in seed_ids for x, y in grid])
    if check.sum() < 3 or (~check).sum() < 8:
        raise ValueError(
            f"Insufficient checker coverage ({len(grid)} crossings, {check.sum()} withheld)"
        )
    xyz = np.column_stack((grid * pitch, np.zeros(len(grid))))
    focal = float(size[0])
    k = np.array(
        [[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]], dtype=float
    )
    ok, r, t = cv.solvePnP(xyz[~check], px[~check], k, None)
    if not ok:
        raise ValueError("Could not initialize board pose")
    start = np.r_[r.ravel(), t.ravel(), focal]

    def residual(params):
        return (project(params, xyz[~check], size) - px[~check]).ravel()

    lower = [-np.inf] * 6 + [0.3 * size[0]]
    upper = [np.inf] * 6 + [3.0 * size[0]]
    fit = least_squares(
        residual, start, bounds=(lower, upper), loss="soft_l1", x_scale="jac"
    )
    depths = (xyz @ cv.Rodrigues(fit.x[:3])[0].T + fit.x[3:6])[:, 2]
    if not fit.success or np.min(depths) <= 0:
        raise ValueError("Invalid camera pose")
    err = np.linalg.norm(project(fit.x, xyz, size) - px, axis=1)
    return fit.x, grid, px, check, err


def twin_in_board(pose):
    route = SyncRoute(MEASURED_FOLLOWER_PROFILE)
    route.data.qpos[route.addresses] = physical_values_to_sim(pose, route.limits[-1])
    mujoco.mj_forward(route.model, route.data)
    names = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )
    world = {
        name: route.data.xanchor[route.model.joint("left_" + name).id].copy()
        for name in names
    }
    for finger in ("fixed", "moving"):
        world[finger + "_tip"] = np.mean(
            [route.data.geom(f"left_{finger}_jaw_sph_tip{k}").xpos for k in (1, 2, 3)],
            axis=0,
        )
    a1, b1, a2 = (
        np.asarray(current_square_center(name)) for name in ("a1", "b1", "a2")
    )
    du, dv = b1 - a1, a2 - a1
    origin = a1 - 0.5 * (du + dv)
    axes = np.stack(
        (du / np.linalg.norm(du), dv / np.linalg.norm(dv), np.array([0, 0, 1]))
    )
    return {n: axes @ (p - origin) for n, p in world.items()}, float(np.linalg.norm(du))


def bound_rest(seeds, identity_path):
    root = identity_path.parent
    attestation = json.loads(identity_path.read_text())
    identity = attestation["identity"]
    if identity["follower_calibration_sha256"] != MEASURED_FOLLOWER_PROFILE:
        raise ValueError("Follower calibration differs from the model profile")
    files = attestation["input_sha256"]

    def checked_bytes(path):
        key = str(path.relative_to(root))
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != files[key]:
            raise ValueError(f"Capture input changed: {key}")
        return data

    config = json.loads(checked_bytes(seeds))
    scans = json.loads(checked_bytes(root / "observations.json"))
    pi = json.loads(checked_bytes(root / "pi-bracket.json"))
    receipt = json.loads(checked_bytes(root / "camera-receipt.json"))
    if set(config["sources"]) != {"logitech", "pi"} or len(scans) < 2:
        raise ValueError("Both fixed views and bracketing gateway scans are required")
    pairs = [s["pair"] for s in scans] + [
        pi["before"],
        pi["after"],
        attestation["pair"],
    ]
    follower = pairs[0]["follower"]
    for pair in pairs:
        if (
            pair["register_writes_sent"] != 0
            or pair["physical_motion_commanded"]
            or any(
                pair[side]["torque_enable"] != [0] * 6
                for side in ("leader", "follower")
            )
            or pair["follower"]["raw"] != follower["raw"]
            or pair["follower"]["pose"] != follower["pose"]
        ):
            raise ValueError("Views do not share a stationary, passive follower pose")
    for name, spec in config["sources"].items():
        path = seeds.parent / spec["file"]
        checked_bytes(path)
        if name == "logitech":
            entry = next(c for c in receipt["cameras"] if c["name"] == name)
            when = datetime.fromisoformat(entry["captured_at"]).timestamp()
            if (
                path.name != entry["file"]
                or entry["unique_id"] != "0x83100000ffff003"
                or when < scans[0]["from_unix"]
                or when + 1 > scans[-1]["to_unix"]
            ):
                raise ValueError(
                    "USB still is outside the observed interval or from another camera"
                )
        elif name == "pi":
            if (
                not pi["stream"]["seq"].isdigit()
                or not pi["stream"]["when"]
                or path.name != "pi-stream.jpg"
            ):
                raise ValueError("Missing Pi sequence or receipt")
        else:
            raise ValueError(f"Unknown fixed view: {name}")
    return follower, len(scans), config, attestation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=Path)
    parser.add_argument(
        "identity", type=Path, help="Passive identity and capture-file hash receipt"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state, n_scans, config, identity = bound_rest(args.seeds, args.identity)
    world, twin_pitch = twin_in_board(np.array(state["pose"]))
    report = {
        "proof_class": "offline_camera_registration_with_physical_stills",
        "scope": "Single-plane pinhole fit, centered principal point, no distortion terms. Off-plane points are predictions.",
        "physical_pitch_assumed_m": config["pitch_m"],
        "model_pitch_m": twin_pitch,
        "model_points_in_model_board_m": {n: w.tolist() for n, w in world.items()},
        "raw": state["raw"],
        "usb_stationary_reads": n_scans,
        "views": {},
        "profile_identity_at_recheck": identity["identity"],
        "input_sha256": identity["input_sha256"],
        "full_arm_parity_verified": False,
        "physical_motion_commanded": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, spec in config["sources"].items():
        path = args.seeds.parent / spec["file"]
        image = cv.imread(str(path))
        camera, grid, pixels, check, err = fit_camera(
            image, spec["anchors"], config["pitch_m"]
        )
        arm = project(camera, list(world.values()), image.shape[1::-1])
        camera_from_board = cv.Rodrigues(camera[:3])[0]
        depths = (np.stack(list(world.values())) @ camera_from_board.T + camera[3:6])[
            :, 2
        ]
        if np.min(depths) <= 0:
            raise ValueError("Projected arm point is behind the camera")
        predictions = dict(zip(world, arm.tolist(), strict=True))
        out = image.copy()
        for pt, withheld in zip(pixels, check, strict=True):
            cv.circle(
                out,
                np.rint(pt).astype(int),
                3,
                (255, 210, 40) if withheld else (64, 210, 64),
                -1,
            )
        for a, b in itertools.pairwise(arm):
            cv.line(
                out,
                np.rint(a).astype(int),
                np.rint(b).astype(int),
                (255, 90, 225),
                2,
                cv.LINE_AA,
            )
        for label, uv in predictions.items():
            xy = np.rint(uv).astype(int)
            cv.circle(out, xy, 5, (255, 80, 220), 2)
            cv.putText(
                out,
                label,
                tuple(xy + [4, -4]),
                cv.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 90, 225),
                1,
                cv.LINE_AA,
            )
        if name == "logitech" and "visible_pad_roi" in spec:
            x1, y1, x2, y2 = spec["visible_pad_roi"]
            cv.rectangle(out, (x1, y1), (x2, y2), (30, 230, 255), 2)
        caption = spec.get("caption")
        if caption:
            cv.rectangle(out, (0, 0), (out.shape[1], 32), (28, 28, 28), -1)
            cv.putText(
                out,
                caption,
                (12, 22),
                cv.FONT_HERSHEY_SIMPLEX,
                0.51,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
        if not cv.imwrite(str(args.output / (name + "-projection.jpg")), out):
            raise OSError("Could not write the camera overlay")
        report["views"][name] = {
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "camera_params": camera.tolist(),
            "size_px": list(image.shape[1::-1]),
            "training_count": int((~check).sum()),
            "heldout_count": int(check.sum()),
            "heldout_rms_px": float(np.sqrt(np.mean(err[check] ** 2))),
            "heldout_max_px": float(np.max(err[check])),
            "min_predicted_camera_depth_m": float(depths.min()),
            "arm_predictions_px": predictions,
            "visible_pad_roi_px": spec.get("visible_pad_roi"),
            "pads_in_image": {
                label: bool(0 <= xy[0] < out.shape[1] and 0 <= xy[1] < out.shape[0])
                for label, xy in predictions.items()
                if label.endswith("_tip")
            },
            "checker_measurements": [
                {
                    "grid": g.tolist(),
                    "pixel": p.tolist(),
                    "withheld": bool(c),
                    "residual_px": float(e),
                }
                for g, p, c, e in zip(grid, pixels, check, err, strict=True)
            ],
        }
    (args.output / "board-registration.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for n, v in report["views"].items():
        print(
            n,
            v["training_count"],
            v["heldout_count"],
            round(v["heldout_rms_px"], 2),
            "px rms; predicted fixed pad",
            np.round(v["arm_predictions_px"]["fixed_tip"], 1),
        )


if __name__ == "__main__":
    main()
