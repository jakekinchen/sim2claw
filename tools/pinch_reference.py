"""Independent, offline side-view metrology. No robot model or wrist pixels."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def positive(value: float) -> float:
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "invalid uncertainty or limit")
    return value


def coordinates(data, shape: tuple) -> np.ndarray:
    x = np.asarray(data)
    require(x.shape == shape and x.dtype.kind in "iuf" and np.isfinite(x).all(), "invalid survey coordinates")
    return x.astype(np.float64)


def detect(image: np.ndarray) -> dict[int, np.ndarray]:
    """Use the coded corner order. No inferred locations for hidden marks."""
    require(image.dtype == np.uint8, "expected 8-bit image")
    ar = cv2.aruco
    params = ar.DetectorParameters()
    params.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
    detector = ar.ArucoDetector(ar.getPredefinedDictionary(ar.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(image)
    require(ids is not None and len(set(ids.ravel())) == len(ids), "missing or ambiguous reference tags")
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners, strict=True)}


def _pose(layout: dict, seen: dict, k: np.ndarray, dist: np.ndarray, limit: float):
    xyz, uv = [], []
    for tag, points in layout.items():
        require(int(tag) in seen, f"hidden reference tag {tag}")
        xyz.extend(coordinates(points, (4, 3)))
        uv.extend(seen[int(tag)])
    xyz, uv = np.array(xyz), np.array(uv, dtype=float)
    require(len(xyz) >= 8 and np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) == 3,
            "need surveyed noncoplanar tags")
    ok, r, t = cv2.solvePnP(xyz, uv, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    require(ok, "reference pose unsolved")
    rot = cv2.Rodrigues(r)[0]
    # The iterative solver's DLT seed sometimes flips small 3D markers
    # behind the lens. Retry a noisy fit with a different initialization.
    if np.min((xyz @ rot.T + t.ravel())[:, 2]) <= 0:
        projected = cv2.projectPoints(xyz, r, t, k, dist)[0].reshape(-1, 2)
        require(not np.allclose(projected, uv, rtol=0, atol=1e-6), "reference behind lens")
        ok, r, t = cv2.solvePnP(xyz, uv, k, dist, flags=cv2.SOLVEPNP_SQPNP)
        require(ok, "reference pose unsolved")
        r, t = cv2.solvePnPRefineLM(xyz, uv, k, dist, r, t)
        rot = cv2.Rodrigues(r)[0]
    require(np.min((xyz @ rot.T + t.ravel())[:, 2]) > 0, "reference behind lens")
    projected = cv2.projectPoints(xyz, r, t, k, dist)[0].reshape(-1, 2)
    error = float(np.linalg.norm(projected - uv, axis=1).max())
    require(error <= limit, f"reference corner error {error:.3f} px")
    return rot, t.ravel(), error


def _camera(rig: dict):
    k = coordinates(rig["K"], (3, 3))
    dist = coordinates(rig["dist"], (5,))
    require(k[0, 0] > 0 and k[1, 1] > 0 and k[0, 1] == k[1, 0] == 0
            and np.array_equal(k[2], [0, 0, 1]), "invalid intrinsics")
    tags = [int(i) for body in ("board", "jaw", "pawn") for i in rig[body]]
    require(len(tags) == len(set(tags)) and all(0 <= i < 50 for i in tags), "reused tag or invalid ID")
    return k, dist


def measure(image: np.ndarray, rig: dict) -> dict:
    """Each local origin is physically surveyed at its respective point of interest."""
    require(isinstance(image, np.ndarray) and image.shape == (720, 1280, 3), "unexpected side resolution")
    seen = detect(image)
    k, dist = _camera(rig)
    poses = {body: _pose(rig[body], seen, k, dist, positive(rig["max_corner_px"]))
             for body in ("board", "jaw", "pawn")}
    rb, tb, _ = poses["board"]
    result = {body: (rb.T @ (poses[body][1] - tb)).tolist() for body in ("jaw", "pawn")}
    result["max_corner_px"] = max(p[2] for p in poses.values())
    return result


def validate(rig: dict, root: Path, square: str, seen: set[str]) -> dict:
    """Check frozen geometry on independent gauge images at the same working height."""
    require(all(isinstance(rig.get(k), str) and rig[k].strip() for k in ("survey_id", "camera_uid")),
            "missing survey identity")
    if "stereo" in rig and "camera_uid" in rig["stereo"]:
        uid = rig["stereo"]["camera_uid"]
        require(isinstance(uid, str) and uid.strip() and uid == rig.get("overhead_uid"),
                "wrong stereo camera")
    used = seen.copy()
    errors = []
    bounds = {body: positive(rig[body + "_bound_mm"]) for body in ("jaw", "pawn")}
    for light in ("bright", "dim"):
        offsets = []
        for row in rig["checks"]:
            if row["square"] != square or row["light"] != light:
                continue
            data = (root / row["image"]).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            require(digest == row["sha256"] and digest not in used, "changed or reused gauge image")
            used.add(digest)
            side = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            require(side is not None, "invalid gauge image")
            if "stereo" in rig:
                other = (root / row["overhead"]).read_bytes()
                key = hashlib.sha256(other).hexdigest()
                require(key == row["overhead_sha256"] and key not in used, "changed or reused overhead gauge")
                used.add(key)
                image = cv2.imdecode(np.frombuffer(other, np.uint8), cv2.IMREAD_COLOR)
                require(image is not None, "invalid overhead gauge")
                m = stereo(side, image, rig)
            else:
                m = measure(side, rig)
            known = {b: coordinates(row[b], (3,)) for b in bounds}
            offsets.append((known["jaw"] - known["pawn"])[:2])
            error = {b: math.dist(m[b], known[b]) for b in bounds}
            for b in bounds:
                require(error[b] + positive(row["gauge_bound_mm"]) <= bounds[b],
                        f"{light} {b} gauge exceeds declared bound")
            errors.append(dict(light=light, sha256=digest, error_mm=error))
        require(len(offsets) >= 3 and np.linalg.matrix_rank(np.diff(offsets, axis=0)) == 2,
                f"missing independent two-axis {light} gauge checks at {square}")
    seen.update(used)
    return {"survey_id": rig["survey_id"], "checks": errors, "bounds_mm": bounds}


def stereo(side: np.ndarray, overhead: np.ndarray, rig: dict) -> dict:
    """Fit each rigid body jointly in two surveyed views, independently of the overhead pawn detector."""
    from scipy.optimize import least_squares

    limit = positive(rig["max_corner_px"])
    views = []
    panel_ids = {}
    worst = 0.
    for image, config in ((side, rig), (overhead, rig["stereo"])):
        require(isinstance(image, np.ndarray) and image.shape == (720, 1280, 3), "unexpected reference resolution")
        k, dist = _camera(config)
        seen = detect(image)
        for body in ("board", "jaw", "pawn"):
            for tag, xyz in config[body].items():
                name, points = panel_ids.setdefault(int(tag), (body, xyz))
                require(name == body and np.array_equal(points, xyz), "inconsistent tag layout")
                require(int(tag) in seen, f"hidden {body} tag {tag}")
        rot, trans, err = _pose(config["board"], seen, k, dist, limit)
        views.append((config, seen, k, dist, rot, trans))
        worst = max(worst, err)

    result = {}
    for body in ("jaw", "pawn"):
        cfg, detected, k, dist, rb, tb = views[0]
        rot, trans, _ = _pose(cfg[body], detected, k, dist, limit)
        init = np.r_[cv2.Rodrigues(rb.T @ rot)[0].ravel(), rb.T @ (trans - tb)]
        observations = []
        for cfg, detected, k, dist, rb, tb in views:
            require(cfg[body], "missing stereo layout")
            xyz = np.vstack([coordinates(x, (4, 3)) for x in cfg[body].values()])
            uv = np.vstack([detected[int(tag)] for tag in cfg[body]])
            observations.append((xyz, uv, k, dist, rb, tb))

        def residual(p):
            delta = []
            for xyz, uv, k, dist, rb, tb in observations:
                pts = (xyz @ cv2.Rodrigues(p[:3])[0].T + p[3:]) @ rb.T + tb
                require(np.min(pts[:, 2]) > 0, "stereo target behind lens")
                projected = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), k, dist)[0]
                delta.extend(projected.reshape(-1, 2) - uv)
            return np.ravel(delta)

        fit = least_squares(residual, init, x_scale="jac")
        rays = [fit.x[3:] + rb.T @ tb for *_, rb, tb in observations]
        sine = np.linalg.norm(np.cross(*rays)) / np.prod([np.linalg.norm(v) for v in rays])
        require(fit.success and sine >= positive(rig["min_ray_sine"]), "weak stereo geometry")
        worst = max(worst, float(np.linalg.norm(fit.fun.reshape(-1, 2), axis=1).max()))
        require(worst <= limit, "stereo reprojection error")
        result[body] = fit.x[3:].tolist()
    result["max_corner_px"] = worst
    return result
