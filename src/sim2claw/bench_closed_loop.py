"""Calibrated 3-camera geometry, live mid-action visual servoing, and retry-capable execution.

Builds directly on ``sim2claw.robot_bench`` and ``SO101PhysicalGateway`` without relaxing
any safety invariant:
- Every dynamically replanned segment is validated offline against ``SyncRoute``, calibrated
  limits, and ``body_excursion_limit_deg`` before a single motor command is emitted.
- All 3 cameras record continuously via ``Capture`` (with atomic ``latest.jpg`` snapshots
  from ``so101-live-camera-recorder`` when available) from pre-arming through post-release
  independent zero-write torque-off verification.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from .digital_follower import (
    CONTROL_HZ,
    ROOT,
    follower_endpoint,
    make_digital_gateway,
    read_follower_passive,
)
from .physical_gateway import (
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
    shortest_delta_degrees,
)
from .release_evidence import MAX_GAP_S, RAW_TOLERANCE, release_issue, release_offsets, startup_assessment
from .robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    DESIGNATED_PARK_HOLD_PHASES,
    PARK_ALIGN_ARM_TOL_DEG,
    PARK_ALIGN_HOLD_S,
    PARK_ALIGN_JAW_TOL_PCT,
    PARK_ALIGN_MIN_HOLD_SAMPLES,
    PARK_ALIGN_MIN_HOLD_SPAN_S,
    PARK_ALIGN_RAMP_MAX_STEP,
    RobotKinematics,
    SysIDv2Feedforward,
    Waypoint,
    _activation_refused,
    _ensure_camera_helper_env,
    _orient_camera_frame,
    _sample_evidence,
    build_timeline_contact_sheet,
    compile_trajectory,
    evaluate_runner_startup,
    execute_plan,
    extract_frame_nearest_host_s,
    load_calibration,
    plan_terminal_goal_alignment,
    preview_plan,
    raw_to_units,
    units_to_raw,
)
from .sync_capture import Capture
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from .sync_session import exclusive_session

LIVE_CAMERA_HELPER = ROOT / "runs/bin/so101-live-camera-recorder"
DEFAULT_BENCH_CAM_CAL = ROOT / "runs/sync-button/calibration/bench_cameras_v1.json"


def ensure_live_camera_helper_env() -> str:
    """Prefer the compiled live-snapshot helper when present; otherwise use default helper."""
    env_val = os.environ.get("SO101_CAMERA_HELPER", "").strip()
    if env_val and Path(env_val).exists():
        return env_val
    if LIVE_CAMERA_HELPER.exists():
        os.environ["SO101_CAMERA_HELPER"] = str(LIVE_CAMERA_HELPER)
        return str(LIVE_CAMERA_HELPER)
    return _ensure_camera_helper_env()


# --- Camera projection fitting (normalized DLT + Gauss-Newton) & triangulation ---


def _normalize_points_nd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic normalization for N×D points; returns (norm_pts, T_(D+1)x(D+1))."""
    pts = np.asarray(pts, dtype=np.float64)
    d = pts.shape[1]
    mean = pts.mean(axis=0)
    shifted = pts - mean
    rms = float(np.sqrt(np.mean(np.sum(shifted ** 2, axis=1))))
    scale = math.sqrt(d) / max(rms, 1e-9)
    T = np.eye(d + 1, dtype=np.float64)
    T[:d, :d] *= scale
    T[:d, d] = -scale * mean
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    pts_n = (T @ pts_h.T).T[:, :d]
    return pts_n, T


def project_points(P: np.ndarray, xyz_m: np.ndarray) -> np.ndarray:
    """Project N×3 (or 3,) robot-base 3D points (m) through 3×4 matrix P -> pixels."""
    arr = np.asarray(xyz_m, dtype=np.float64)
    single = arr.ndim == 1
    pts = arr.reshape(1, 3) if single else arr.reshape(-1, 3)
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    proj = (P @ pts_h.T).T
    uv = proj[:, :2] / np.where(np.abs(proj[:, 2:3]) > 1e-12, proj[:, 2:3], 1e-12)
    return uv[0] if single else uv


def fit_camera_projection(
    xyz_m: np.ndarray,
    uv_px: np.ndarray,
    *,
    huber_px: float = 8.0,
    max_iters: int = 25,
) -> dict[str, Any]:
    """Fit exact 3×4 camera projection matrix P via normalized DLT + Huber Gauss-Newton."""
    X = np.asarray(xyz_m, dtype=np.float64).reshape(-1, 3)
    U = np.asarray(uv_px, dtype=np.float64).reshape(-1, 2)
    if len(X) < 6:
        raise ValueError(f"Need at least 6 3D-2D correspondences for DLT, got {len(X)}")

    Xn, T3 = _normalize_points_nd(X)
    Un, T2 = _normalize_points_nd(U)
    A_rows = []
    for (x, y, z), (u, v) in zip(Xn, Un):
        A_rows.append([x, y, z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u * z, -u])
        A_rows.append([0.0, 0.0, 0.0, 0.0, x, y, z, 1.0, -v * x, -v * y, -v * z, -v])
    _, _, vt = np.linalg.svd(np.asarray(A_rows, dtype=np.float64))
    P_norm = vt[-1].reshape(3, 4)
    P = np.linalg.inv(T2) @ P_norm @ T3
    P /= max(float(np.linalg.norm(P[2, :3])), 1e-12)
    # Orient so points have positive depth w > 0
    X_h = np.hstack([X, np.ones((len(X), 1), dtype=np.float64)])
    if float(np.median((P[2, :] @ X_h.T))) < 0.0:
        P = -P

    # Nonlinear Huber-IRLS Gauss-Newton refinement in pixel space (11 free params, P[2,3] fixed or normalized)
    p_vec = P.reshape(12).copy()
    p_vec /= max(abs(p_vec[11]), 1e-9)
    lam = 1e-4
    for _ in range(max_iters):
        Pm = p_vec.reshape(3, 4)
        pred = project_points(Pm, X)
        res = (pred - U).reshape(-1)
        per_pt = np.linalg.norm(pred - U, axis=1)
        w_pt = np.where(per_pt <= huber_px, 1.0, huber_px / np.maximum(per_pt, 1e-9))
        w = np.repeat(np.sqrt(w_pt), 2)

        # Analytical Jacobian of (u, v) wrt first 11 entries of P
        J = np.zeros((2 * len(X), 11), dtype=np.float64)
        for i in range(len(X)):
            xh = X_h[i]
            px = float(Pm[0] @ xh)
            py = float(Pm[1] @ xh)
            pz = float(Pm[2] @ xh)
            inv_z = 1.0 / (pz if abs(pz) > 1e-12 else 1e-12)
            u_i, v_i = px * inv_z, py * inv_z
            J[2 * i, 0:4] = xh * inv_z
            J[2 * i, 8:11] = -u_i * xh[:3] * inv_z
            J[2 * i + 1, 4:8] = xh * inv_z
            J[2 * i + 1, 8:11] = -v_i * xh[:3] * inv_z

        Jw = J * w[:, None]
        rw = res * w
        H = Jw.T @ Jw + lam * np.eye(11)
        g = Jw.T @ rw
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        cand = p_vec.copy()
        cand[:11] += step
        cand_res = (project_points(cand.reshape(3, 4), X) - U).reshape(-1)
        if float(np.sum((cand_res * w) ** 2)) < float(np.sum(rw ** 2)):
            p_vec = cand
            lam = max(lam * 0.5, 1e-8)
            if float(np.linalg.norm(step)) < 1e-9:
                break
        else:
            lam *= 5.0

    P_fit = p_vec.reshape(3, 4)
    P_fit /= max(float(np.linalg.norm(P_fit[2, :3])), 1e-12)
    if float(np.median((P_fit[2, :] @ X_h.T))) < 0.0:
        P_fit = -P_fit
    errs = np.linalg.norm(project_points(P_fit, X) - U, axis=1)
    return {
        "P": P_fit,
        "reproj_rmse_px": float(np.sqrt(np.mean(errs ** 2))),
        "reproj_max_px": float(np.max(errs)),
        "per_point_err_px": [round(float(e), 2) for e in errs],
    }


def triangulate_two_views(
    P1: np.ndarray,
    uv1: Sequence[float],
    P2: np.ndarray,
    uv2: Sequence[float],
    *,
    refine_iters: int = 8,
) -> tuple[np.ndarray, float]:
    """Triangulate 3D robot-base point (m) from two calibrated cameras; returns (xyz_m, rms_reproj_px)."""
    u1, v1 = float(uv1[0]), float(uv1[1])
    u2, v2 = float(uv2[0]), float(uv2[1])
    A = np.vstack(
        [
            u1 * P1[2] - P1[0],
            v1 * P1[2] - P1[1],
            u2 * P2[2] - P2[0],
            v2 * P2[2] - P2[1],
        ]
    )
    _, _, vt = np.linalg.svd(A)
    Xh = vt[-1]
    xyz = Xh[:3] / (Xh[3] if abs(Xh[3]) > 1e-12 else 1e-12)

    # Nonlinear reprojection polish
    obs = np.array([u1, v1, u2, v2], dtype=np.float64)
    Ps = (P1, P2)
    for _ in range(refine_iters):
        pred = np.concatenate([project_points(P1, xyz), project_points(P2, xyz)])
        res = pred - obs
        J = np.vstack([projection_jacobian_xyz(P, xyz) for P in Ps])
        H = J.T @ J + 1e-9 * np.eye(3)
        try:
            step = -np.linalg.solve(H, J.T @ res)
        except np.linalg.LinAlgError:
            break
        xyz = xyz + step
        if float(np.linalg.norm(step)) < 1e-7:
            break
    pred = np.concatenate([project_points(P1, xyz), project_points(P2, xyz)])
    e1 = float(np.linalg.norm(pred[:2] - obs[:2]))
    e2 = float(np.linalg.norm(pred[2:] - obs[2:]))
    rms_px = math.sqrt(0.5 * (e1 * e1 + e2 * e2))
    return xyz, rms_px


def projection_jacobian_xyz(P: np.ndarray, xyz_m: Sequence[float]) -> np.ndarray:
    """Exact 2×3 pixel Jacobian d(u, v) / d(x, y, z) in px/meter at xyz_m."""
    xh = np.array([float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2]), 1.0], dtype=np.float64)
    px = float(P[0] @ xh)
    py = float(P[1] @ xh)
    pz = float(P[2] @ xh)
    inv_z = 1.0 / (pz if abs(pz) > 1e-12 else 1e-12)
    u = px * inv_z
    v = py * inv_z
    J = np.zeros((2, 3), dtype=np.float64)
    J[0, :] = (P[0, :3] - u * P[2, :3]) * inv_z
    J[1, :] = (P[1, :3] - v * P[2, :3]) * inv_z
    return J


def intersect_ray_with_z_plane(P: np.ndarray, uv: Sequence[float], z_m: float) -> np.ndarray:
    """Intersect pixel ray (u, v) from camera P with horizontal plane Z = z_m -> [x, y, z_m]."""
    u, v = float(uv[0]), float(uv[1])
    # (P0 - u P2) @ [x, y, z, 1] = 0
    r0 = P[0] - u * P[2]
    r1 = P[1] - v * P[2]
    M = np.array([[r0[0], r0[1]], [r1[0], r1[1]]], dtype=np.float64)
    rhs = np.array([-(r0[2] * z_m + r0[3]), -(r1[2] * z_m + r1[3])], dtype=np.float64)
    xy = np.linalg.solve(M, rhs)
    return np.array([float(xy[0]), float(xy[1]), float(z_m)], dtype=np.float64)


@dataclass
class BenchCameraCalibration:
    """Persisted multi-camera calibration for the physical SO-101 workcell."""

    projections: dict[str, np.ndarray]
    board_top_z_m: float
    reproj_rmse_px: dict[str, float]
    loo_3d_rmse_mm: float
    calibrated_utc: str = ""
    bundle_path: str | None = None
    num_points: int = 0
    notes: str = ""
    scene_fingerprint: dict[str, Any] | None = None
    board_grid: dict[str, Any] | None = None

    def project(self, cam: str, xyz_m: Sequence[float]) -> np.ndarray:
        return project_points(self.projections[cam], np.asarray(xyz_m, dtype=np.float64))

    def jacobian_px_per_m(self, cam: str, xyz_m: Sequence[float]) -> np.ndarray:
        return projection_jacobian_xyz(self.projections[cam], xyz_m)

    def triangulate(
        self,
        uv_overhead: Sequence[float],
        uv_833: Sequence[float],
    ) -> tuple[np.ndarray, float]:
        return triangulate_two_views(
            self.projections["logitech_overhead"],
            uv_overhead,
            self.projections["innomaker_833"],
            uv_833,
        )

    def intersect_board(
        self,
        cam: str,
        uv: Sequence[float],
        *,
        height_above_board_m: float = 0.0,
    ) -> np.ndarray:
        return intersect_ray_with_z_plane(
            self.projections[cam], uv, self.board_top_z_m + float(height_above_board_m)
        )

    def solve_3d_delta_from_uv_residuals(
        self,
        xyz_m: Sequence[float],
        residuals_by_cam: Mapping[str, Sequence[float]],
        *,
        fix_z: bool = False,
        max_xy_m: float = 0.012,
        max_z_m: float = 0.010,
    ) -> np.ndarray:
        """Compute bounded 3D correction dX (m) that reduces pixel errors (target_uv - jaw_uv).

        When ``fix_z=True``, any camera row whose sensitivity is predominantly vertical Z
        (e.g., ``innomaker_833``'s ``dv`` row, where ``|dv/dz| > 2 * ||dv/dxy||``) is dropped
        so a 3 mm vertical offset can never blow up horizontal ``(dx, dy)`` motion.
        """
        J_rows, r_rows = [], []
        for cam, duv in residuals_by_cam.items():
            if cam not in self.projections:
                continue
            J = self.jacobian_px_per_m(cam, xyz_m)
            for row_i in range(2):
                xy_sens = float(np.linalg.norm(J[row_i, :2]))
                z_sens = abs(float(J[row_i, 2]))
                if fix_z and z_sens > 2.0 * max(xy_sens, 1e-6):
                    continue
                scale = max(xy_sens if fix_z else float(np.linalg.norm(J[row_i])), 1e-6)
                J_rows.append(J[row_i] / scale)
                r_rows.append(float(duv[row_i]) / scale)
        if not J_rows:
            return np.zeros(3, dtype=np.float64)
        A = np.asarray(J_rows, dtype=np.float64)
        b = np.asarray(r_rows, dtype=np.float64)
        if fix_z:
            A_xy = A[:, :2]
            # Need rank-2 horizontal observability (at least 2 independent XY equations)
            svals = np.linalg.svd(A_xy, compute_uv=False)
            if len(svals) < 2 or svals[1] < 0.15 * max(svals[0], 1e-9):
                return np.zeros(3, dtype=np.float64)
            H = A_xy.T @ A_xy + 1e-4 * np.eye(2)
            dxy = np.linalg.solve(H, A_xy.T @ b)
            dx = np.array([dxy[0], dxy[1], 0.0], dtype=np.float64)
        else:
            H = A.T @ A + 1e-4 * np.eye(3)
            dx = np.linalg.solve(H, A.T @ b)
        xy_norm = float(np.linalg.norm(dx[:2]))
        if xy_norm > max_xy_m:
            dx[:2] *= max_xy_m / xy_norm
        dx[2] = float(np.clip(dx[2], -max_z_m, max_z_m))
        return dx

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "sim2claw.bench_cameras.v1",
            "calibrated_utc": self.calibrated_utc,
            "bundle_path": self.bundle_path,
            "num_points": self.num_points,
            "board_top_z_m": float(self.board_top_z_m),
            "loo_3d_rmse_mm": float(self.loo_3d_rmse_mm),
            "reproj_rmse_px": {k: float(v) for k, v in self.reproj_rmse_px.items()},
            "projections": {k: v.tolist() for k, v in self.projections.items()},
            "notes": self.notes,
        }
        if self.scene_fingerprint is not None:
            payload["scene_fingerprint"] = self.scene_fingerprint
        if self.board_grid is not None:
            payload["board_grid"] = self.board_grid
        return payload

    def save(self, path: Path = DEFAULT_BENCH_CAM_CAL) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_BENCH_CAM_CAL) -> "BenchCameraCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            projections={k: np.asarray(v, dtype=np.float64) for k, v in data["projections"].items()},
            board_top_z_m=float(data["board_top_z_m"]),
            reproj_rmse_px={k: float(v) for k, v in data["reproj_rmse_px"].items()},
            loo_3d_rmse_mm=float(data["loo_3d_rmse_mm"]),
            calibrated_utc=str(data.get("calibrated_utc", "")),
            bundle_path=data.get("bundle_path"),
            num_points=int(data.get("num_points", 0)),
            notes=str(data.get("notes", "")),
            scene_fingerprint=data.get("scene_fingerprint"),
            board_grid=data.get("board_grid"),
        )


# --- Visual landmark detectors (pink jaw tips + epipolar-matched board pawns) ---


def detect_pink_jaw_centroid(
    img_bgr: np.ndarray,
    cam: str,
    *,
    roi_center: tuple[float, float] | None = None,
    roi_radius_px: int = 240,
    min_area: int = 60,
    bg_bgr: np.ndarray | None = None,
    single_tip: bool = False,
) -> dict[str, Any] | None:
    """Detect the pink rubber jaw-tip landmark in an oriented camera frame.

    Works for both closed jaws (single compact pink tip during calibration or
    closed-jaw pre-grasp servoing with ``single_tip=True``) and open jaws
    (midpoint of the two pink tips when ``single_tip=False``).
    """
    h, w = img_bgr.shape[:2]
    b = img_bgr[:, :, 0].astype(np.float32)
    g = img_bgr[:, :, 1].astype(np.float32)
    r = img_bgr[:, :, 2].astype(np.float32)

    if cam == "innomaker_833":
        # Neutral cool lighting on 833 -> pink rubber stands out cleanly via R-G and R-B
        mask = ((r - g > 14.0) & (r - b > 3.0) & (r > 52.0)).astype(np.uint8) * 255
        if bg_bgr is not None and bg_bgr.shape == img_bgr.shape:
            diff = np.max(np.abs(img_bgr.astype(np.int16) - bg_bgr.astype(np.int16)), axis=2)
            mask = cv2.bitwise_and(mask, (diff > 18).astype(np.uint8) * 255)
        # Exclude far-left robot base rubber block (u < 340) and bottom desk (v > 720)
        mask[:, :340] = 0
        mask[720:, :] = 0
        mask[:140, :] = 0
    elif cam == "logitech_overhead":
        # Pink/crimson rubber sleeve under warm or neutral desk lighting (also passes synthetic pink in tests):
        # strong R/G dominance (> 1.75), R - G > 35, and magenta tint (B >= G - 6, excluding warm brown/orange wood).
        mask = (
            (r > 70.0) & (r - g > 35.0) & (r > 1.75 * (g + 1.0)) & (b >= g - 6.0)
        ).astype(np.uint8) * 255
        if bg_bgr is not None and bg_bgr.shape == img_bgr.shape:
            diff = np.max(np.abs(img_bgr.astype(np.int16) - bg_bgr.astype(np.int16)), axis=2)
            mask = cv2.bitwise_and(mask, (diff > 18).astype(np.uint8) * 255)
        if roi_center is None:
            mask[:, :580] = 0
            mask[:, 1060:] = 0
            mask[:120, :] = 0
            mask[500:, :] = 0
    else:
        mask = ((r - g > 16.0) & (r - b > 4.0) & (r > 55.0)).astype(np.uint8) * 255

    if roi_center is not None:
        cx, cy = int(round(roi_center[0])), int(round(roi_center[1]))
        roi_mask = np.zeros_like(mask)
        cv2.circle(roi_mask, (cx, cy), int(roi_radius_px), 255, -1)
        mask = cv2.bitwise_and(mask, roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    blobs: list[dict[str, Any]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > 25000:
            continue
        ys, xs = np.where(labels == i)
        # Tip point: lowest pixels in both 833 and overhead (bottom of hanging rubber tip)
        tip_v = float(ys.max())
        tip_u = float(xs[ys >= ys.max() - 4].mean())
        blobs.append(
            {
                "area": area,
                "cx": float(centroids[i][0]),
                "cy": float(centroids[i][1]),
                "tip_u": tip_u,
                "tip_v": tip_v,
                "bbox": [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])],
            }
        )
    if not blobs:
        return None

    # Drop tiny noise specks relative to the dominant pink jaw blob
    max_area = max(d["area"] for d in blobs)
    blobs = [d for d in blobs if d["area"] >= max_area * 0.20]

    def _dist_to_roi(d: dict[str, Any]) -> float:
        assert roi_center is not None
        if cam in ("innomaker_833", "logitech_overhead"):
            return math.hypot(d["tip_u"] - roi_center[0], d["tip_v"] - roi_center[1])
        return math.hypot(d["cx"] - roi_center[0], d["cy"] - roi_center[1])

    if single_tip:
        if cam == "logitech_overhead":
            # White jaw housing can split one closed pink sleeve vertically; pick lowest tip!
            primary = max(blobs, key=lambda d: d["tip_v"])
        elif roi_center is not None:
            primary = min(blobs, key=_dist_to_roi)
        else:
            primary = max(blobs, key=lambda d: d["area"])
        pair = [primary]
    elif roi_center is not None:
        blobs.sort(key=_dist_to_roi)
        # Keep top 2 nearby substantial blobs (in case jaws are open -> 2 pink tips within 185 px)
        primary = blobs[0]
        pair = [primary]
        for b2 in blobs[1:]:
            if (
                b2["area"] >= primary["area"] * 0.25
                and math.hypot(b2["cx"] - primary["cx"], b2["cy"] - primary["cy"]) <= 185.0
            ):
                pair.append(b2)
                break
    else:
        blobs.sort(key=lambda d: -d["area"])
        primary = blobs[0]
        pair = [primary]
        for b2 in blobs[1:]:
            if b2["area"] >= primary["area"] * 0.25 and math.hypot(
                b2["cx"] - primary["cx"], b2["cy"] - primary["cy"]
            ) <= 185.0:
                pair.append(b2)
                break

    if cam in ("innomaker_833", "logitech_overhead"):
        u_mid = float(np.mean([d["tip_u"] for d in pair]))
        v_mid = float(np.mean([d["tip_v"] for d in pair]))
    else:
        u_mid = float(np.mean([d["cx"] for d in pair]))
        v_mid = float(np.mean([d["cy"] for d in pair]))

    return {
        "u": u_mid,
        "v": v_mid,
        "num_blobs": len(pair),
        "total_area": int(sum(d["area"] for d in pair)),
        "blobs": pair,
    }


def detect_dark_pawns_epipolar(
    img_overhead: np.ndarray,
    img_833_upright: np.ndarray,
    cal: BenchCameraCalibration,
    *,
    pawn_height_m: float = 0.034,
    grasp_height_above_board_m: float = 0.008,
    x_bounds_m: tuple[float, float] = (-0.055, 0.085),
    y_bounds_m: tuple[float, float] = (0.560, 0.745),
    diagnostics: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Locate standing dark pawns. Optional diagnostics include rejected observations."""
    # Step 1: Find dark compact pawn candidates on the chessboard in logitech_overhead
    gray_ov = cv2.cvtColor(img_overhead, cv2.COLOR_BGR2GRAY)
    hsv_ov = cv2.cvtColor(img_overhead, cv2.COLOR_BGR2HSV)
    # Dark brown/black wooden pawns have very low V relative to light & dark board squares
    dark = ((gray_ov < 48) & (hsv_ov[:, :, 2] < 65)).astype(np.uint8) * 255
    # Use the board-plane polygon for support only. Cutting a tall pawn at
    # the polygon boundary before labeling can leave just its lower skirt.
    x_lo, x_hi = float(x_bounds_m[0]), float(x_bounds_m[1])
    y_lo, y_hi = float(y_bounds_m[0]), float(y_bounds_m[1])
    corners_3d = np.array(
        [
            [x_lo, y_hi, cal.board_top_z_m],
            [x_hi, y_hi, cal.board_top_z_m],
            [x_hi, y_lo, cal.board_top_z_m],
            [x_lo, y_lo, cal.board_top_z_m],
        ]
    )
    poly_ov = np.round(cal.project("logitech_overhead", corners_3d)).astype(np.int32)
    ws_mask = np.zeros_like(dark)
    cv2.fillConvexPoly(ws_mask, poly_ov, 255)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(dark)
    gray_833 = cv2.cvtColor(img_833_upright, cv2.COLOR_BGR2GRAY)
    _, side_labels, side_stats, side_centers = cv2.connectedComponentsWithStats(
        (gray_833 < 52).astype(np.uint8)
    )
    low, high = corners_3d[:, :2].min(axis=0), corners_3d[:, :2].max(axis=0)

    def in_workspace(xyz):
        xy = np.asarray(xyz)[:2]
        return bool(np.all(low <= xy) and np.all(xy <= high))

    candidates: list[dict[str, Any]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h, _ = stats[i]
        if area < 450 or area > 9000 or w > 120 or h > 140:
            continue
        if x == 0 or y == 0 or x + w >= dark.shape[1] or y + h >= dark.shape[0]:
            continue
        support = (labels[y:y + h, x:x + w] == i) & (ws_mask[y:y + h, x:x + w] != 0)
        area_in_workspace = int(np.count_nonzero(support))
        if area_in_workspace < 450:
            continue
        uv_ov_body = np.array([float(centroids[i][0]), float(centroids[i][1])], dtype=np.float64)
        xyz_init = cal.intersect_board(
            "logitech_overhead", uv_ov_body, height_above_board_m=grasp_height_above_board_m + 0.008
        )
        info = None
        if diagnostics is not None:
            info = {"uv_overhead": uv_ov_body.tolist(), "area_ov": area,
                    "area_ov_in_workspace": area_in_workspace, "overhead_body_m": xyz_init.tolist(),
                    "status": "outside_workspace"}
            diagnostics.append(info)
        if not in_workspace(xyz_init):
            continue
        if info is not None:
            info["status"] = "no_unique_side_match"
        # Project expected 833 silhouette column around xyz_init (head top to base)
        uv833_top = cal.project("innomaker_833", [xyz_init[0], xyz_init[1], cal.board_top_z_m + pawn_height_m])
        uv833_bot = cal.project("innomaker_833", [xyz_init[0], xyz_init[1], cal.board_top_z_m])
        u_pred = float(0.5 * (uv833_top[0] + uv833_bot[0]))
        v_top_pred = float(min(uv833_top[1], uv833_bot[1]))
        v_bot_pred = float(max(uv833_top[1], uv833_bot[1]))

        # Verify dark pawn silhouette exists in 833 inside ±45 px horizontal search band!
        u0 = max(0, int(u_pred - 45))
        u1 = min(gray_833.shape[1], int(u_pred + 45))
        v0 = max(0, int(v_top_pred - 25))
        v1 = min(gray_833.shape[0], int(v_bot_pred + 15))
        if u1 <= u0 or v1 <= v0:
            continue
        # The search band can include the board edge or a neighbor. Require
        # support for one upright component and measure its entire silhouette.
        ids, counts = np.unique(side_labels[v0:v1, u0:u1], return_counts=True)
        matches = []
        for idx, count in zip(ids, counts, strict=True):
            if idx == 0 or count < 400:
                continue
            sx, sy, sw, sh, _ = side_stats[idx]
            cx, cy = side_centers[idx]
            if (sh > sw and u0 <= cx < u1 and v0 <= cy < v1
                    and sx > 0 and sy > 0 and sx + sw < gray_833.shape[1]
                    and sy + sh < gray_833.shape[0]):
                matches.append((idx, int(count)))
        if len(matches) != 1:
            continue
        idx, dark_px = matches[0]

        # Refine 833 body center u and actual top/bottom v
        sx, sy, sw, sh, _ = side_stats[idx]
        ys8, xs8 = np.where(side_labels[sy:sy + sh, sx:sx + sw] == idx)
        v_top_meas = float(sy)
        v_bot_meas = float(sy + sh - 1)
        # Sample body u in middle band of silhouette
        mid_band = (ys8 >= ys8.min() + 18) & (ys8 <= ys8.max() - 10)
        u_833_meas = float((xs8[mid_band].mean() if np.any(mid_band) else xs8.mean()) + sx)
        v_833_body = float(v_bot_meas - 0.30 * (v_bot_meas - v_top_meas))

        # Triangulate refined 3D body center using BOTH overhead and 833!
        xyz_tri, reproj_px = cal.triangulate(uv_ov_body, [u_833_meas, v_833_body])
        if info is not None:
            info.update(status="invalid_stereo", uv_833=[float(u_833_meas), v_833_body])
        if not np.isfinite(reproj_px) or not np.isfinite(xyz_tri).all():
            continue
        if info is not None:
            info.update(status="outside_workspace", stereo_body_m=xyz_tri.tolist(),
                        reproj_px=float(reproj_px))
        # Anchor grasp Z strictly relative to calibrated board_top_z_m for reliable clearance!
        xyz_grasp = np.array(
            [xyz_tri[0], xyz_tri[1], cal.board_top_z_m + grasp_height_above_board_m],
            dtype=np.float64,
        )
        # Keep the existing board-plane fallback distinct from a stereo match.
        if reproj_px > 14.0:
            xyz_grasp = np.array(
                [xyz_init[0], xyz_init[1], cal.board_top_z_m + grasp_height_above_board_m],
                dtype=np.float64,
            )
            source = "overhead_board_plane"
        else:
            source = "stereo_triangulated"

        if not in_workspace(xyz_grasp):
            continue
        if info is not None:
            info["status"] = source
        candidates.append(
            {
                "uv_overhead": [round(float(uv_ov_body[0]), 1), round(float(uv_ov_body[1]), 1)],
                "uv_833_pred": [round(u_pred, 1), round(v_bot_pred - 0.30 * (v_bot_pred - v_top_pred), 1)],
                "uv_833_meas": [round(u_833_meas, 1), round(v_833_body, 1)],
                "xyz_grasp_m": [round(float(v), 5) for v in xyz_grasp],
                "xyz_tri_m": [round(float(v), 5) for v in xyz_tri],
                "reproj_px": round(float(reproj_px), 2),
                "source": source,
                "area_ov": area,
                "area_ov_in_workspace": area_in_workspace,
                "dark_px_833": dark_px,
            }
        )

    # Sort nearest to robot base first (+Y descending, then X ascending)
    candidates.sort(key=lambda c: (-c["xyz_grasp_m"][1], c["xyz_grasp_m"][0]))
    return candidates


# --- IK helper for closed-pinch-center positioning ---------------------------


def solve_pinch_ik(
    kin: RobotKinematics,
    target_pinch_m: Sequence[float],
    *,
    gripper_pct: float = 26.0,
    seed_deg: Sequence[float],
    pitch_deg: float = 12.0,
    wrist_roll_deg: float = -15.0,
    pinch_ref_grip_pct: float = 6.0,
) -> list[float]:
    """Solve IK so the closed-jaw pinch midpoint (at pinch_ref_grip_pct) hits target_pinch_m."""
    target = np.asarray(target_pinch_m, dtype=np.float64).reshape(3)
    if not np.isfinite(target).all():
        raise ValueError("Pinch target must contain three finite coordinates.")
    rad = math.radians(pitch_deg)
    axis = np.array([0.02, -math.sin(rad), -math.cos(rad)], dtype=np.float64)
    axis /= np.linalg.norm(axis)

    jaw_t = target.copy()
    q_cur = list(seed_deg)
    for _ in range(6):
        sol = kin.solve_ik(
            jaw_t,
            approach_axis=axis,
            seed_deg=q_cur,
            wrist_roll_deg=wrist_roll_deg,
            gripper_pct=gripper_pct,
        )
        q_sol = list(sol["q_deg"])
        fk_pinch = kin.fk(q_sol[:5] + [pinch_ref_grip_pct])
        pinch_mid = 0.5 * (
            np.asarray(fk_pinch["fixed_tip_xyz_m"], dtype=np.float64)
            + np.asarray(fk_pinch["moving_tip_xyz_m"], dtype=np.float64)
        )
        err = target - pinch_mid
        residual_mm = float(np.linalg.norm(err)) * 1000.0
        if not math.isfinite(residual_mm) or not np.isfinite(q_sol).all():
            raise PhysicalGatewayError("Non-finite pinch IK solution.")
        jaw_t = jaw_t + err
        q_cur = q_sol[:5] + [float(gripper_pct)]
        if residual_mm < 0.1:
            break
    # Match RobotKinematics.solve_ik's 3 mm tolerance at the actual pinch
    # reference. An exhausted correction loop can leave a joint-limit pose.
    if residual_mm > 3.0:
        raise PhysicalGatewayError(
            f"Pinch IK missed the requested midpoint by {residual_mm:.2f} mm.",
            details={"pinch_error_mm": residual_mm, "tolerance_mm": 3.0},
        )
    return q_cur


def solve_pinch_ik_adaptive_pitch(
    kin: RobotKinematics,
    pinch_target_xyz_m: Sequence[float],
    *,
    gripper_pct: float = 12.0,
    seed_deg: Sequence[float] = (-22.0, -18.0, 26.0, 68.0, -15.0, 12.0),
    preferred_pitch_deg: float = 10.0,
    fallback_pitches_deg: Sequence[float] = (16.0, 22.0, 28.0),
    wrist_roll_deg: float = -15.0,
    pinch_ref_grip_pct: float = 6.0,
    route: SyncRoute | None = None,
    start_deg: Sequence[float] | None = None,
    max_excursion_deg: float = 175.0,
) -> tuple[list[float], float]:
    """Solve pinch IK at ``preferred_pitch_deg``, falling back to flatter safe pitches on far squares."""
    pitches = [float(preferred_pitch_deg)] + [
        float(p) for p in fallback_pitches_deg if abs(float(p) - float(preferred_pitch_deg)) > 0.5
    ]
    start_arr = np.asarray(start_deg, dtype=np.float64)[:5] if start_deg is not None else None
    last_exc: Exception | None = None
    for pitch in pitches:
        try:
            q = solve_pinch_ik(
                kin,
                pinch_target_xyz_m,
                gripper_pct=gripper_pct,
                seed_deg=seed_deg,
                pitch_deg=pitch,
                wrist_roll_deg=wrist_roll_deg,
                pinch_ref_grip_pct=pinch_ref_grip_pct,
            )
            if start_arr is not None:
                exc = np.abs(np.asarray(q[:5], dtype=np.float64) - start_arr)
                exc[4] = abs(shortest_delta_degrees(float(q[4]), float(start_arr[4])))
                exc_deg = float(np.max(exc))
                if exc_deg > float(max_excursion_deg):
                    raise PhysicalGatewayError(
                        f"Pinch IK pitch={pitch:.1f} deg exceeds excursion safety margin ({exc_deg:.1f} > {max_excursion_deg:.1f} deg)"
                    )
            if route is not None:
                route.check_observation(np.asarray(q, dtype=np.float64))
            return q, pitch
        except Exception as exc:
            last_exc = exc
            continue
    assert last_exc is not None
    raise last_exc


# --- One-time 10-point 3D camera calibration sweep ---------------------------


def build_calibration_sweep_waypoints(
    kin: RobotKinematics,
    q_rest: Sequence[float],
) -> tuple[list[Waypoint], list[dict[str, Any]]]:
    """Build an open-air 10-point 3D calibration sweep (grip=2% closed pink tip, >=30 mm clear)."""
    q_seed = [-24.0, -24.0, 26.0, 62.0, -15.0, 2.0]
    q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, 2.0]

    # 10 well-conditioned 3D points spanning X, Y, Z across the chessboard (all >= 856 mm Z!)
    targets_mm = [
        ("cal_p01", [-36.0, 692.0, 868.0], 20.0),
        ("cal_p02", [  0.0, 696.0, 865.0], 20.0),
        ("cal_p03", [ 28.0, 692.0, 868.0], 20.0),
        ("cal_p04", [ 26.0, 645.0, 868.0], 20.0),
        ("cal_p05", [ -5.0, 638.0, 862.0], 20.0),
        ("cal_p06", [-40.0, 645.0, 872.0], 22.0),
        ("cal_p07", [-34.0, 650.0, 912.0], 30.0),
        ("cal_p08", [  2.0, 686.0, 914.0], 30.0),
        ("cal_p09", [ 28.0, 680.0, 912.0], 30.0),
        ("cal_p10", [ 14.0, 632.0, 908.0], 30.0),
    ]

    waypoints: list[Waypoint] = [
        Waypoint(label="unfold_high", target_deg=q_unfold, max_speed_deg_s=24.0, hold_s=0.35)
    ]
    meta: list[dict[str, Any]] = []
    prev_q = q_seed
    for label, xyz_mm, pitch in targets_mm:
        q = solve_pinch_ik(
            kin,
            np.asarray(xyz_mm, dtype=np.float64) / 1000.0,
            gripper_pct=2.0,
            seed_deg=prev_q,
            pitch_deg=pitch,
            pinch_ref_grip_pct=2.0,
        )
        waypoints.append(Waypoint(label=label, target_deg=q, max_speed_deg_s=22.0, hold_s=0.65))
        meta.append({"label": label, "target_xyz_mm": xyz_mm, "q_deg": q})
        prev_q = q

    waypoints.append(Waypoint(label="unfold_return", target_deg=q_unfold, max_speed_deg_s=24.0, hold_s=0.30))
    waypoints.append(
        Waypoint(label="park_rest", target_deg=list(q_rest[:5]) + [2.0], max_speed_deg_s=22.0, hold_s=0.40)
    )
    return waypoints, meta


def fit_bench_calibration_from_run(
    run_dir: Path,
    *,
    save_path: Path | None = DEFAULT_BENCH_CAM_CAL,
    kin: RobotKinematics | None = None,
) -> BenchCameraCalibration:
    """Fit BenchCameraCalibration from a completed calibration sweep run directory."""
    run_dir = Path(run_dir)
    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    bundle = Path(receipt["camera_bundle"])
    telem = [
        json.loads(line)
        for line in (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kin = kin or RobotKinematics()

    # Collect midpoint sample for every cal_pXX_hold phase
    by_phase: dict[str, list[dict[str, Any]]] = {}
    for row in telem:
        if str(row["phase"]).startswith("cal_p") and str(row["phase"]).endswith("_hold"):
            by_phase.setdefault(str(row["phase"]), []).append(row)

    pts_3d_by_cam: dict[str, list[np.ndarray]] = {"logitech_overhead": [], "innomaker_833": []}
    pts_2d_by_cam: dict[str, list[np.ndarray]] = {"logitech_overhead": [], "innomaker_833": []}
    shared_3d, shared_ov, shared_833 = [], [], []
    diag_dir = run_dir / "cal_diagnostics"
    diag_dir.mkdir(exist_ok=True)

    from .bench_vision_adapt import (
        capture_scene_fingerprint,
        detect_pink_jaw_adaptive,
        estimate_board_photometry,
        fit_chessboard_grid_from_overhead,
    )

    bg_by_cam: dict[str, np.ndarray] = {}
    bg_photo: dict[str, dict[str, Any]] = {}
    if telem:
        # Prefer the settled terminal parked frame (auto-exposure 100% locked & board unobstructed!)
        t_bg_hs = float(telem[-1]["host_monotonic_s"])
        for cam in ("logitech_overhead", "innomaker_833"):
            bg_raw, _, _ = extract_frame_nearest_host_s(bundle / cam, t_bg_hs)
            if bg_raw is None:
                bg_raw, _, _ = extract_frame_nearest_host_s(bundle / cam, float(telem[0]["host_monotonic_s"]))
            if bg_raw is not None:
                bg_by_cam[cam] = _orient_camera_frame(cam, bg_raw)
                bg_photo[cam] = estimate_board_photometry(bg_by_cam[cam], cam)

    # Extract calibration frames + candidate pink blobs for every cal_pXX_hold phase
    phase_names = sorted(by_phase)
    phase_xyz: list[np.ndarray] = []
    phase_frames: dict[str, list[np.ndarray | None]] = {"logitech_overhead": [], "innomaker_833": []}
    phase_cands: dict[str, list[list[tuple[float, float, int]]]] = {"logitech_overhead": [], "innomaker_833": []}

    for phase_name in phase_names:
        rows = by_phase[phase_name]
        mid = rows[len(rows) // 2]
        fk = kin.fk(mid["measured_deg"])
        pinch_xyz = 0.5 * (
            np.asarray(fk["fixed_tip_xyz_m"], dtype=np.float64)
            + np.asarray(fk["moving_tip_xyz_m"], dtype=np.float64)
        )
        phase_xyz.append(pinch_xyz)
        hs = float(mid["host_monotonic_s"])
        for cam in ("logitech_overhead", "innomaker_833"):
            frame, _, _ = extract_frame_nearest_host_s(bundle / cam, hs)
            if frame is None:
                phase_frames[cam].append(None)
                phase_cands[cam].append([])
                continue
            frame = _orient_camera_frame(cam, frame)
            phase_frames[cam].append(frame)
            det = detect_pink_jaw_adaptive(
                frame,
                cam,
                min_area=45,
                bg_bgr=bg_by_cam.get(cam),
                single_tip=True,
                photometry=bg_photo.get(cam),
            )
            if det is None:
                phase_cands[cam].append([])
            else:
                blobs_raw = det.get("all_blobs") or det.get("blobs") or []
                cands = [
                    (float(b["tip_u"]), float(b["tip_v"]), int(b["area"]))
                    for b in blobs_raw
                    if int(b["area"]) <= 12000
                ]
                if not cands:
                    cands = [(float(det["u"]), float(det["v"]), int(det["total_area"]))]
                phase_cands[cam].append(cands)

    # 2-pass correspondence solver per camera:
    #   Pass 1: deterministic 6-point RANSAC over top candidate blobs (zero prior assumption!)
    #   Pass 2: local ROI (45 px) re-detection around Pass-1 projected tips across ALL points!
    X_all = np.asarray(phase_xyz, dtype=np.float64)
    projections: dict[str, np.ndarray] = {}
    reproj_rmse: dict[str, float] = {}
    final_uv_by_cam: dict[str, dict[int, np.ndarray]] = {"logitech_overhead": {}, "innomaker_833": {}}

    for cam in ("logitech_overhead", "innomaker_833"):
        cands_list = phase_cands[cam]
        valid_idx = [i for i in range(len(phase_names)) if cands_list[i]]
        if len(valid_idx) < 6:
            raise ValueError(f"Insufficient pink tip detections in {cam}: {len(valid_idx)} < 6")
        rng = np.random.default_rng(0)
        med_max_area = float(np.median([max(b[2] for b in cands_list[i]) for i in valid_idx]))
        best_count, best_err, best_choice = -1, 1e12, None
        n_trials = 2200 if any(len(cands_list[i]) > 1 for i in valid_idx) else 25
        for _ in range(n_trials):
            samp = rng.choice(valid_idx, size=6, replace=False)
            Xs = X_all[samp]
            Us = np.array(
                [cands_list[i][int(rng.integers(0, min(3, len(cands_list[i]))))][:2] for i in samp],
                dtype=np.float64,
            )
            try:
                P_cand = fit_camera_projection(Xs, Us, max_iters=6)["P"]
            except Exception:
                continue
            # Physical upright camera sanity check: higher Z must project higher in image (dv/dz < 0)
            J_mid = projection_jacobian_xyz(P_cand, np.mean(X_all, axis=0))
            if float(J_mid[1, 2]) > -400.0:
                continue
            choice: dict[int, tuple[float, float, int]] = {}
            tot_err = 0.0
            for i in valid_idx:
                pred = project_points(P_cand, X_all[i])
                b_near = min(cands_list[i], key=lambda b: math.hypot(b[0] - pred[0], b[1] - pred[1]))
                e = math.hypot(b_near[0] - pred[0], b_near[1] - pred[1])
                if e < 14.0:
                    choice[i] = b_near
                    tot_err += e * e
            if len(choice) >= 6:
                med_choice_area = float(np.median([b[2] for b in choice.values()]))
                if med_choice_area < 0.40 * med_max_area:
                    continue
            if len(choice) > best_count or (len(choice) == best_count and tot_err < best_err):
                best_count, best_err, best_choice = len(choice), tot_err, choice
        if not best_choice or len(best_choice) < 6:
            idxs = valid_idx
            P_pass1 = fit_camera_projection(
                X_all[idxs],
                np.array([cands_list[i][0][:2] for i in idxs], dtype=np.float64),
            )["P"]
        else:
            idxs = sorted(best_choice)
            P_pass1 = fit_camera_projection(
                X_all[idxs],
                np.array([best_choice[i][:2] for i in idxs], dtype=np.float64),
            )["P"]

        # Pass 2: local ROI re-detection around P_pass1 projection across ALL calibration points
        cand2_uv: dict[int, np.ndarray] = {}
        for i, phase_name in enumerate(phase_names):
            frame = phase_frames[cam][i]
            if frame is None:
                continue
            pred_uv = project_points(P_pass1, X_all[i])
            det = detect_pink_jaw_adaptive(
                frame,
                cam,
                roi_center=(float(pred_uv[0]), float(pred_uv[1])),
                roi_radius_px=55,
                min_area=35,
                bg_bgr=bg_by_cam.get(cam),
                single_tip=True,
                photometry=bg_photo.get(cam),
            )
            if det is None and best_choice and i in best_choice:
                u_f, v_f = best_choice[i][0], best_choice[i][1]
            elif det is not None:
                u_f, v_f = float(det["u"]), float(det["v"])
            else:
                continue
            if math.hypot(u_f - float(pred_uv[0]), v_f - float(pred_uv[1])) <= 28.0:
                cand2_uv[i] = np.array([u_f, v_f], dtype=np.float64)

        idxs2 = sorted(cand2_uv)
        fit2 = fit_camera_projection(
            np.asarray([X_all[i] for i in idxs2]),
            np.asarray([cand2_uv[i] for i in idxs2]),
        )
        # Drop any single bad outlier (> 10 px after Pass-2 fit) if >= 7 clean points remain
        clean_idxs = [
            i for i in idxs2
            if float(np.linalg.norm(project_points(fit2["P"], X_all[i]) - cand2_uv[i])) <= 10.0
        ]
        if len(clean_idxs) < 6:
            clean_idxs = idxs2

        pts_3d_cam: list[np.ndarray] = []
        pts_2d_cam: list[np.ndarray] = []
        for i in clean_idxs:
            phase_name = phase_names[i]
            frame = phase_frames[cam][i]
            uv_arr = cand2_uv[i]
            u_f, v_f = float(uv_arr[0]), float(uv_arr[1])
            final_uv_by_cam[cam][i] = uv_arr
            pts_3d_cam.append(X_all[i])
            pts_2d_cam.append(uv_arr)
            if frame is not None:
                vis = frame.copy()
                cv2.circle(vis, (int(round(u_f)), int(round(v_f))), 10, (0, 255, 0), 2)
                cv2.putText(
                    vis,
                    f"{phase_name} ({u_f:.0f},{v_f:.0f}) xyz={np.round(X_all[i]*1000,1)}",
                    (20, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                )
                cv2.imwrite(str(diag_dir / f"{phase_name}_{cam}.jpg"), vis)

        fit = fit_camera_projection(np.asarray(pts_3d_cam), np.asarray(pts_2d_cam))
        projections[cam] = fit["P"]
        reproj_rmse[cam] = fit["reproj_rmse_px"]

    shared_idxs = sorted(set(final_uv_by_cam["logitech_overhead"]) & set(final_uv_by_cam["innomaker_833"]))
    shared_3d = [X_all[i] for i in shared_idxs]
    shared_ov = [final_uv_by_cam["logitech_overhead"][i] for i in shared_idxs]
    shared_833 = [final_uv_by_cam["innomaker_833"][i] for i in shared_idxs]

    # Leave-one-out 3D triangulation RMSE across all shared points
    loo_errs_mm: list[float] = []
    X_sh = np.asarray(shared_3d, dtype=np.float64)
    U_ov = np.asarray(shared_ov, dtype=np.float64)
    U_833 = np.asarray(shared_833, dtype=np.float64)
    if len(X_sh) >= 7:
        for i in range(len(X_sh)):
            mask = np.arange(len(X_sh)) != i
            p_ov_i = fit_camera_projection(X_sh[mask], U_ov[mask])["P"]
            p_83_i = fit_camera_projection(X_sh[mask], U_833[mask])["P"]
            tri_i, _ = triangulate_two_views(p_ov_i, U_ov[i], p_83_i, U_833[i])
            loo_errs_mm.append(float(np.linalg.norm(tri_i - X_sh[i]) * 1000.0))
    loo_rmse_mm = float(np.sqrt(np.mean(np.square(loo_errs_mm)))) if loo_errs_mm else 999.0

    # Measure real physical chessboard top Z from the unobstructed 833 frame at unfold_high!
    board_top_z_m = _estimate_board_top_z_m(bundle, telem, projections["innomaker_833"])

    cal = BenchCameraCalibration(
        projections=projections,
        board_top_z_m=board_top_z_m,
        reproj_rmse_px=reproj_rmse,
        loo_3d_rmse_mm=loo_rmse_mm,
        calibrated_utc=datetime.now(UTC).isoformat(),
        bundle_path=str(bundle),
        num_points=len(X_sh),
        notes=f"LOO 3D RMSE={loo_rmse_mm:.2f} mm across {len(X_sh)} shared 3D points",
    )
    if "logitech_overhead" in bg_by_cam and "innomaker_833" in bg_by_cam:
        cal.scene_fingerprint = capture_scene_fingerprint(
            bg_by_cam["logitech_overhead"], bg_by_cam["innomaker_833"], cal
        )
    if "logitech_overhead" in bg_by_cam:
        try:
            cal.board_grid = fit_chessboard_grid_from_overhead(bg_by_cam["logitech_overhead"], cal)
        except Exception:
            cal.board_grid = None
    if save_path is not None:
        cal.save(save_path)
    return cal


def _estimate_board_top_z_m(
    bundle: Path,
    telem: Sequence[Mapping[str, Any]],
    P_833: np.ndarray,
) -> float:
    """Estimate physical chessboard surface Z (m) from pawn bases in an unobstructed 833 frame."""
    from .bench_vision_adapt import normalize_illumination

    unfold_rows = [r for r in telem if str(r["phase"]).startswith("unfold_high")]
    ref_row = unfold_rows[len(unfold_rows) // 2] if unfold_rows else telem[-1]
    frame, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_833", float(ref_row["host_monotonic_s"]))
    if frame is None:
        return 0.82295
    img = _orient_camera_frame("innomaker_833", frame)
    norm_img, photo = normalize_illumination(img, "innomaker_833")
    gray = cv2.cvtColor(norm_img, cv2.COLOR_BGR2GRAY)
    # Locate pawn base band dynamically via P_833 so shifted cameras work automatically!
    uv_ref = project_points(P_833, np.array([-0.02, 0.67, 0.82295]))
    u0 = max(0, int(round(float(uv_ref[0]) - 120)))
    u1 = min(gray.shape[1], int(round(float(uv_ref[0]) + 120)))
    v0 = max(0, int(round(float(uv_ref[1]) - 120)))
    v1 = min(gray.shape[0], int(round(float(uv_ref[1]) + 10)))
    if u1 <= u0 + 20 or v1 <= v0 + 20:
        return 0.82295
    roi = gray[v0:v1, u0:u1]
    wall_norm = float(photo["light_sq_gray"]) * float(np.mean(photo["wb_gains_bgr"]))
    thr = 44.0 if photo["synthetic_flat"] else float(np.clip(0.30 * wall_norm, 36.0, 50.0))
    pm = (roi < thr).astype(np.uint8)
    # Keep only standing pawn silhouettes (exclude the wide horizontal wooden board front rail!)
    num_c, lbls, st, _ = cv2.connectedComponentsWithStats(pm)
    pawn_ys: list[np.ndarray] = []
    for ci in range(1, num_c):
        cw, ch, ca = int(st[ci, cv2.CC_STAT_WIDTH]), int(st[ci, cv2.CC_STAT_HEIGHT]), int(st[ci, cv2.CC_STAT_AREA])
        if ca >= 250 and cw <= 95 and ch >= 30:
            ys_c, _ = np.where(lbls == ci)
            pawn_ys.append(ys_c)
    if not pawn_ys:
        return 0.82295
    ys = np.concatenate(pawn_ys)
    v_board = float(np.percentile(ys, 98.5) + v0)
    # Solve P_833 projection at nominal board XY (-0.02, 0.67) for Z such that proj_v == v_board
    z_est = 0.820
    for _ in range(8):
        uv = project_points(P_833, np.array([-0.02, 0.67, z_est]))
        J = projection_jacobian_xyz(P_833, [-0.02, 0.67, z_est])
        dv_dz = float(J[1, 2])
        if abs(dv_dz) < 1e-6:
            break
        z_est += (v_board - float(uv[1])) / dv_dz
    return float(np.clip(z_est, 0.790, 0.835))


# --- Dynamic closed-loop session with live snapshots & automatic retries -----


def assess_park_hold(rows, target, release, calibration):
    """Score the terminal hold after shutdown. Never extend or delay torque release."""
    result = dict(verified=False, issue="Incomplete terminal park hold.", samples=0)
    try:
        stop = release["release_call_started"]
        before = release["before"]["raw"]
        if (type(stop) not in (int, float) or not math.isfinite(stop)
                or len(before) != 6 or any(type(v) is not int or not 0 <= v <= 4095 for v in before)
                or not rows):
            return result
        target_arr = np.asarray(target, float)
        if target_arr.shape != (6,) or not np.isfinite(target_arr).all():
            return result
        jaw = calibration["gripper"]
        scale = np.array([4095/360]*5 + [(jaw["range_max"]-jaw["range_min"])/100])
        last_phase = rows[-1]["phase"]
        if last_phase == "park_goal_align_hold":
            idx = len(rows) - 1
            prev_t = stop
            align_times, align_poses = [], []
            q_aligned = None
            while idx >= 0 and rows[idx]["phase"] == "park_goal_align_hold":
                row = rows[idx]
                stamp = row["host_monotonic_s"]
                gap = prev_t - stamp
                if type(stamp) not in (int, float) or not 0 < gap <= MAX_GAP_S:
                    return result
                des = np.asarray(row["desired_deg"], float)
                cmd = np.asarray(row["command_deg"], float)
                meas = np.asarray(row["measured_deg"], float)
                if (des.shape != (6,) or cmd.shape != (6,) or meas.shape != (6,)
                        or not (np.isfinite(des).all() and np.isfinite(cmd).all() and np.isfinite(meas).all())):
                    return result
                if q_aligned is None:
                    q_aligned = des.copy()
                elif not np.allclose(des, q_aligned, rtol=0, atol=1e-7):
                    return result
                if not np.allclose(cmd, q_aligned, rtol=0, atol=1e-4):
                    return result
                align_times.append(stamp)
                align_poses.append(meas)
                prev_t = stamp
                idx -= 1
            result["samples"] = len(align_times)
            if (q_aligned is None or len(align_times) < PARK_ALIGN_MIN_HOLD_SAMPLES
                    or align_times[0] - align_times[-1] < PARK_ALIGN_MIN_HOLD_SPAN_S - 1e-6):
                return result
            ramp_poses = []
            while idx >= 0 and rows[idx]["phase"] == "park_goal_align_ramp":
                row = rows[idx]
                stamp = row["host_monotonic_s"]
                gap = prev_t - stamp
                if type(stamp) not in (int, float) or not 0 < gap <= MAX_GAP_S:
                    return result
                meas = np.asarray(row["measured_deg"], float)
                if meas.shape != (6,) or not np.isfinite(meas).all():
                    return result
                ramp_poses.append(meas)
                prev_t = stamp
                idx -= 1
            park_times, park_poses = [], []
            prior_phase = rows[idx]["phase"] if idx >= 0 else None
            if prior_phase not in DESIGNATED_PARK_HOLD_PHASES:
                return result
            while idx >= 0 and rows[idx]["phase"] == prior_phase:
                row = rows[idx]
                stamp = row["host_monotonic_s"]
                gap = prev_t - stamp
                if type(stamp) not in (int, float) or not 0 < gap <= MAX_GAP_S:
                    return result
                q = np.asarray([target_arr, row["desired_deg"], row["measured_deg"]], float)
                if (q.shape != (3, 6) or not np.isfinite(q).all()
                        or not np.allclose(q[0], q[1], rtol=0, atol=1e-7)):
                    return result
                park_times.append(stamp)
                park_poses.append(q[2])
                prev_t = stamp
                idx -= 1
                if (len(park_times) >= PARK_ALIGN_MIN_HOLD_SAMPLES
                        and park_times[0] - stamp >= PARK_ALIGN_MIN_HOLD_SPAN_S - 1e-6):
                    break
            if (len(park_times) < PARK_ALIGN_MIN_HOLD_SAMPLES
                    or park_times[0] - park_times[-1] < PARK_ALIGN_MIN_HOLD_SPAN_S - 1e-6):
                return result
            before_units = raw_to_units(calibration, before)
            poses = align_poses + ramp_poses + park_poses + [before_units]
            spread = np.ptp(poses, axis=0) * scale
            error = np.max(np.abs(np.asarray(poses) - target_arr), axis=0)
            aligned_err = np.abs(q_aligned - target_arr)
            aligned_raw = units_to_raw(calibration, q_aligned)
            before_vs_aligned = [abs(b - a) for b, a in zip(before, aligned_raw, strict=True)]
            result.update(
                span_s=align_times[0] - align_times[-1],
                spread_counts=spread.tolist(),
                peak_arm_error_deg=float(max(error[:5])),
                peak_jaw_error_pct=float(error[5]),
                aligned_goal_hold=True,
                aligned_target_deg=q_aligned.tolist(),
            )
            if np.any(spread > RAW_TOLERANCE + 1e-6) or max(before_vs_aligned) > RAW_TOLERANCE:
                result["issue"] = "Arm or jaw moved during the terminal park hold."
            elif (max(error[:5]) > PARK_ALIGN_ARM_TOL_DEG or error[5] > PARK_ALIGN_JAW_TOL_PCT
                  or max(aligned_err[:5]) > PARK_ALIGN_ARM_TOL_DEG or aligned_err[5] > PARK_ALIGN_JAW_TOL_PCT):
                result["issue"] = "Terminal hold missed the planned park pose."
            else:
                result.update(verified=True, issue=None)
            return result

        if last_phase not in DESIGNATED_PARK_HOLD_PHASES:
            return result
        times, poses = [], []
        for row in reversed(rows):
            if row["phase"] != last_phase:
                break
            stamp = row["host_monotonic_s"]
            gap = (times[-1] if times else stop) - stamp
            if type(stamp) not in (int, float) or not 0 < gap <= MAX_GAP_S:
                return result
            q = np.asarray([target_arr, row["desired_deg"], row["measured_deg"]], float)
            if (q.shape != (3, 6) or not np.isfinite(q).all()
                    or not np.allclose(q[0], q[1], rtol=0, atol=1e-7)):
                return result
            times.append(stamp)
            poses.append(q[2])
            result["samples"] = len(times)
            if len(times) >= 6 and times[0] - stamp >= .25 - 1e-6:
                break
        if len(times) < 6 or times[0]-times[-1] < .25 - 1e-6:
            return result
        poses.append(raw_to_units(calibration, before))
        spread = np.ptp(poses, axis=0)*scale
        error = np.max(np.abs(np.asarray(poses) - target_arr), axis=0)
        result.update(span_s=times[0]-times[-1], spread_counts=spread.tolist(),
                      peak_arm_error_deg=float(max(error[:5])), peak_jaw_error_pct=float(error[5]),
                      aligned_goal_hold=False)
        if np.any(spread > RAW_TOLERANCE + 1e-6):
            result["issue"] = "Arm or jaw moved during the terminal park hold."
        elif max(error[:5]) > 1 or error[5] > 2:
            result["issue"] = "Terminal hold missed the planned park pose."
        else:
            result.update(verified=True, issue=None)
    except (KeyError, TypeError, ValueError, OverflowError):
        return result
    return result


class LiveSession:
    """Active SO-101 physical session supporting mid-action replanning, live snapshots & retries.

    Preserves 100% of ``execute_plan``'s safety guarantees:
    - Exclusive bus lock + passive torque-off check before start.
    - All 3 cameras verified streaming BEFORE torque enable.
    - Every dynamic segment checked offline via ``SyncRoute`` + calibrated limits + excursion cap.
    - Continuous 20 Hz ``SysIDv2Feedforward`` + stall-safe ``grip_contact_latch``.
    - Guaranteed ``release_with_trace()`` + independent post-run torque-off check in ``__exit__``.
    """

    def __init__(
        self,
        out_dir: Path,
        *,
        use_sysid_v2: bool = True,
        sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
        record_cameras: bool = True,
        camera_ready_timeout_s: float = 35.0,
        control_hz: float = CONTROL_HZ,
        body_excursion_limit_deg: float = 180.0,
        grip_contact_error_pct: float = 3.8,
        grip_hold_squeeze_pct: float = 2.2,
        grip_contact_settle_ticks: int = 2,
        grip_progress_epsilon_pct: float = 0.38,
        grip_contact_current_threshold: float = 14.0,
        sysid_max_ff_offset_deg: float = 2.65,
        sync_stale_goals: bool = False,
        pre_arm_drift_cal: BenchCameraCalibration | None = None,
        require_scene_drift_ok: bool = False,
        ignore_movable_chess_pieces: bool = False,
        gateway_factory: Callable[[], SO101PhysicalGateway] = make_digital_gateway,
        endpoint_fn: Callable[[], tuple[str, str]] = follower_endpoint,
        passive_fn: Callable[[str], dict[str, Any]] = read_follower_passive,
        capture_factory: Callable[..., Any] = Capture,
        exclusive_ctx: Callable[[Path], Any] = exclusive_session,
        calibration: Mapping[str, Any] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.use_sysid_v2 = use_sysid_v2
        self.sysid_model_path = Path(sysid_model_path)
        self.record_cameras = record_cameras
        self.camera_ready_timeout_s = camera_ready_timeout_s
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.body_excursion_limit_deg = float(body_excursion_limit_deg)
        self.grip_contact_error_pct = float(grip_contact_error_pct)
        self.grip_hold_squeeze_pct = float(grip_hold_squeeze_pct)
        self.grip_contact_settle_ticks = int(grip_contact_settle_ticks)
        self.grip_progress_epsilon_pct = float(grip_progress_epsilon_pct)
        self.grip_contact_current_threshold = float(grip_contact_current_threshold)
        self.sysid_max_ff_offset_deg = float(sysid_max_ff_offset_deg)
        self.sync_stale_goals = bool(sync_stale_goals)
        self.pre_arm_drift_cal = pre_arm_drift_cal
        self.require_scene_drift_ok = bool(require_scene_drift_ok)
        self.ignore_movable_chess_pieces = bool(ignore_movable_chess_pieces)
        self.vision_health: dict[str, Any] | None = None
        self.gateway_factory = gateway_factory
        self.endpoint_fn = endpoint_fn
        self.passive_fn = passive_fn
        self.capture_factory = capture_factory
        self.exclusive_ctx = exclusive_ctx
        self._cal_override = calibration

        self.telemetry_rows: list[dict[str, Any]] = []
        self.phase_spans: list[dict[str, Any]] = []
        self.grip_events: list[dict[str, Any]] = []
        self.servo_events: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.camera_bundle_path: str | None = None
        self.before_passive: dict[str, Any] | None = None
        self.startup_assessment: dict[str, Any] | None = None
        self.startup_policy: dict[str, Any] | None = None
        self.park_goal_alignment: dict[str, Any] | None = None
        self.after_passive: dict[str, Any] | None = None
        self.registration: dict[str, Any] | None = None
        self.expected_park: tuple[float, ...] | None = None
        self.release: dict[str, Any] | None = None
        self.receipt: dict[str, Any] | None = None

        self._excl_cm = None
        self._capture = None
        self._capture_ready = threading.Event()
        self._capture_ended = threading.Event()
        self._capture_notes: list[str] = []
        self._gateway: SO101PhysicalGateway | None = None
        self._route: SyncRoute | None = None
        self._ff: SysIDv2Feedforward | None = None
        self._telem_f = None
        self._step_k = 0
        self._t_start = 0.0
        self._start_deg = np.zeros(6, dtype=np.float64)
        self._cur_desired = np.zeros(6, dtype=np.float64)
        self._last_sent_cmd = np.zeros(6, dtype=np.float64)
        self._measured = np.zeros(6, dtype=np.float64)
        self._lower = np.zeros(6, dtype=np.float64)
        self._upper = np.zeros(6, dtype=np.float64)
        self._latched_grip_pct: float | None = None
        self._prev_grip_meas: float | None = None
        self._stall_ticks = 0
        self._was_grip_latch = False
        self.kin: RobotKinematics | None = None
        self.port = ""
        self.profile = RECALIBRATED_FOLLOWER_PROFILE
        self.pre_arm_snapshots: dict[str, dict[str, Any]] = {}

    @property
    def start_deg(self) -> np.ndarray:
        return self._start_deg.copy()

    @property
    def measured_deg(self) -> np.ndarray:
        return self._measured.copy()

    @property
    def latched_grip_pct(self) -> float | None:
        return self._latched_grip_pct

    def _check_alive(self) -> None:
        if self.record_cameras and self._capture_ended.is_set():
            raise PhysicalGatewayError(
                "Camera recording stopped mid-run: " + "; ".join(self._capture_notes)
            )

    def __enter__(self) -> "LiveSession":
        self._excl_cm = self.exclusive_ctx(ROOT)
        self._excl_cm.__enter__()
        try:
            self.port, self.profile = self.endpoint_fn()
            self.before_passive = deepcopy(self.passive_fn(self.port))
            self.startup_policy = evaluate_runner_startup(
                self.before_passive, sync_stale_goals=self.sync_stale_goals,
            )
            self.startup_assessment = self.startup_policy["startup_assessment"]
            if not isinstance(self.before_passive, dict) or not self.before_passive.get("all_six_torque_off", False):
                raise PhysicalGatewayError("Follower torque must be off before LiveSession.")
            if not self.startup_policy["admitted"]:
                raise PhysicalGatewayError(
                    self.startup_policy["refusal"], details=self.startup_policy,
                )
            expected_start = tuple(self.before_passive["raw"])
            expected_goals = tuple(self.before_passive["retained_goal_raw"])
            if self.record_cameras:
                ensure_live_camera_helper_env()
            self._ff = (
                SysIDv2Feedforward.from_json(
                    self.sysid_model_path,
                    max_ff_offset_deg=self.sysid_max_ff_offset_deg,
                )
                if (self.use_sysid_v2 and self.sysid_model_path.exists())
                else None
            )
            cal = dict(self._cal_override) if self._cal_override is not None else load_calibration()
            self._start_deg = raw_to_units(cal, self.before_passive["raw"])
            self.kin = RobotKinematics(self.profile, calibration=cal)
            self._route = SyncRoute(
                self.profile,
                ignore_movable_chess_pieces=self.ignore_movable_chess_pieces,
            )
            self._route.check_observation(self._start_deg)
            hold_deg = (
                self._start_deg
                if self.startup_policy["will_sync_goals"]
                else raw_to_units(cal, expected_goals)
            )
            self._route.check_power_transition(
                self._start_deg, hold_deg, self._check_alive,
            )
            self._gateway = self.gateway_factory()
            self._gateway.body_excursion_limit_degrees = self.body_excursion_limit_deg

            if self.record_cameras:
                def _notify(state: str, note: str, path: str | None = None) -> None:
                    self._capture_notes.append(f"{state}: {note}")
                    if state == "recording":
                        self._capture_ready.set()
                    if state == "idle":
                        if path:
                            self.camera_bundle_path = path
                        self._capture_ended.set()

                self._capture = self.capture_factory(
                    ROOT,
                    {"proof_class": "physical_robot_bench", "scope": "closed_loop_v1"},
                    _notify,
                )
                self.camera_bundle_path = str(self._capture.path)
                self._capture.thread.start()
                deadline = time.monotonic() + self.camera_ready_timeout_s
                while not self._capture_ready.is_set() and not self._capture_ended.is_set():
                    if time.monotonic() > deadline:
                        self._capture.stop("Camera startup timed out before arming")
                        self._capture.thread.join()
                        raise PhysicalGatewayError(
                            "Cameras failed to start before arming: " + "; ".join(self._capture_notes)
                        )
                    self._capture.sample(time.monotonic(), {"phase": "pre_arm_torque_off"})
                    time.sleep(0.05)
                if self._capture_ended.is_set():
                    self._capture.thread.join()
                    raise PhysicalGatewayError(
                        "Camera capture ended before arming: " + "; ".join(self._capture_notes)
                    )
                # Capture unobstructed parked background frames BEFORE arming so
                # the post-arm retained-hold handoff starts immediately (< MAX_GAP_S).
                self.pre_arm_snapshots = self.snapshot_live(
                    cams=("logitech_overhead", "innomaker_833"), wait_timeout_s=0.45
                )
                if self.pre_arm_drift_cal is not None and self.pre_arm_snapshots:
                    from .bench_vision_adapt import check_scene_drift

                    ov_snap = self.pre_arm_snapshots.get("logitech_overhead")
                    s8_snap = self.pre_arm_snapshots.get("innomaker_833")
                    self.vision_health = check_scene_drift(
                        ov_snap["image"] if ov_snap else None,
                        s8_snap["image"] if s8_snap else None,
                        self.pre_arm_drift_cal,
                    )
                    if self.require_scene_drift_ok and not self.vision_health.get("ok_to_proceed", True):
                        raise PhysicalGatewayError(
                            f"Pre-arm vision drift check blocked motion ({self.vision_health['status']}): "
                            f"{self.vision_health.get('recommended_action', '')}",
                            details=self.vision_health,
                        )

            self.registration = self._gateway.arm_digital_leader(
                route=self._route, check_alive=self._check_alive,
                expected_start_raw=expected_start, preview_retained_raw=expected_goals,
                sync_stale_goals_to_measured=self.sync_stale_goals,
            )
            if self._ff is not None:
                self._ff.reset()
            self._measured = np.asarray(
                self.registration["loaded_settle"][-1]["position"], dtype=np.float64
            )
            self._cur_desired = self._measured.copy()
            self._last_sent_cmd = self._measured.copy()
            self._lower = np.asarray(self._gateway.lower_limits, dtype=np.float64)
            self._upper = np.asarray(self._gateway.upper_limits, dtype=np.float64)
            self._telem_f = (self.out_dir / "telemetry.jsonl").open("w", encoding="utf-8")
            self._t_start = self._gateway.clock()
            return self
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def _validate_segment(self, q_seg: np.ndarray, label: str) -> None:
        assert self._route is not None
        for idx, q in enumerate(q_seg):
            if np.any(q < self._lower - 1e-6) or np.any(q > self._upper + 1e-6):
                raise PhysicalGatewayError(f"Segment {label}[{idx}] exceeds calibrated limits: {q.tolist()}")
            self._route.check_observation(q)
            exc = np.abs(q[:5] - self._start_deg[:5])
            exc[4] = abs(shortest_delta_degrees(float(q[4]), float(self._start_deg[4])))
            if float(np.max(exc)) > self.body_excursion_limit_deg - 1.0:
                raise PhysicalGatewayError(
                    f"Segment {label}[{idx}] exceeds excursion margin ({float(np.max(exc)):.1f} deg)"
                )

    def move_to(
        self,
        label: str,
        target_deg: Sequence[float] | Mapping[str, float] | None = None,
        *,
        duration_s: float | None = None,
        hold_s: float = 0.0,
        max_speed_deg_s: float = 18.0,
        max_gripper_speed_pct_s: float = 24.0,
        grip_contact_latch: bool = False,
        fade_out_ff: bool = False,
    ) -> dict[str, Any]:
        """Validate and execute one smoothstep segment + optional hold at 20 Hz."""
        assert self._gateway is not None and self._route is not None and self.kin is not None
        wp = Waypoint(
            label=label,
            target_deg=target_deg,
            duration_s=duration_s,
            hold_s=hold_s,
            max_speed_deg_s=max_speed_deg_s,
            max_gripper_speed_pct_s=max_gripper_speed_pct_s,
            grip_contact_latch=grip_contact_latch,
        )
        compiled = compile_trajectory(self._cur_desired, [wp], control_hz=self.control_hz)
        q_des = compiled["q_des"]
        labels = compiled["labels"]
        self._validate_segment(q_des[1:], label)

        span_start = len(self.telemetry_rows)
        seg_grip_event: dict[str, Any] | None = None
        # Re-anchor monotonic clock after any mid-action visual processing / IK pause
        # so dynamically appended segments always pace smoothly at 20 Hz without bursting.
        # Keep the initial pre-handoff anchor (_step_k == 0) intact so the very first
        # sample fires within MAX_CONTROL_INTERVAL_SECONDS (100 ms) of arming.
        now_clk = self._gateway.clock()
        if self._step_k > 0 and now_clk > self._t_start + self._step_k * self.dt:
            self._t_start = now_clk - self._step_k * self.dt

        for local_k in range(1, len(q_des)):
            self._step_k += 1
            due = self._t_start + self._step_k * self.dt
            while (rem := due - self._gateway.clock()) > 0.0:
                self._gateway.sleep(min(rem, 0.004))
            self._check_alive()

            in_latch = bool(grip_contact_latch)
            if in_latch and not self._was_grip_latch:
                self._latched_grip_pct = None
                self._prev_grip_meas = float(self._measured[5])
                self._stall_ticks = 0
            elif not in_latch:
                self._latched_grip_pct = None
                self._stall_ticks = 0
            self._was_grip_latch = in_latch

            desired = q_des[local_k].copy()
            if in_latch:
                if self._latched_grip_pct is not None:
                    desired[5] = self._latched_grip_pct
                else:
                    floor_pct = float(self._measured[5] - self.grip_contact_error_pct)
                    desired[5] = max(float(desired[5]), floor_pct)

            if self._ff is not None:
                cmd_ff = self._ff.step(
                    q_des,
                    local_k,
                    self.dt,
                    self._measured,
                    lower_limits=self._lower,
                    upper_limits=self._upper,
                    grip_contact_mode=in_latch,
                )
                ramp = min(1.0, (self._step_k * self.dt) / 0.5)
                if fade_out_ff:
                    # Smoothly fade feedforward to 0 across the motion segment (reaching 0 before terminal hold)
                    move_steps = max(1, sum(1 for lbl in labels[1:] if not str(lbl).endswith("_hold")))
                    fade = max(0.0, 1.0 - local_k / float(move_steps))
                    ramp *= fade
                cmd = desired + ramp * (cmd_ff - desired)
                if in_latch:
                    cmd[5] = desired[5]
            else:
                cmd = desired.copy()

            cmd = np.clip(cmd, self._lower, self._upper)
            self._route.check_observation(cmd)

            elapsed = self._step_k * self.dt
            self._gateway.leader.set_target(cmd)
            sample = self._gateway.sample(elapsed)
            self._measured = np.asarray(
                sample["follower_actual_position_degrees"], dtype=np.float64
            )
            sent = np.asarray(sample["follower_command_degrees"], dtype=np.float64)
            self._last_sent_cmd = sent.copy()
            host_now = self._gateway.clock()

            if in_latch and self._latched_grip_pct is None:
                # Freeze-on-Contact-Stall compliant grasp:
                # Trigger A (kinematic stall): closing error builds while jaw progress stalls
                #   (<= grip_progress_epsilon_pct per 50 ms tick for grip_contact_settle_ticks).
                # Trigger B (instant torque/current guard): gripper current spikes above free-air
                #   baseline (0-3 raw) while stalled -> freeze on that exact tick before over-squeeze
                #   can pop a tapered/fragile object out of the jaws!
                g_err = float(self._measured[5] - sent[5])  # positive while closing past measured
                g_prog = (
                    abs(float(self._measured[5]) - self._prev_grip_meas)
                    if self._prev_grip_meas is not None
                    else 999.0
                )
                cur_map = sample.get("available_motor_current_raw") or {}
                g_cur = float(cur_map.get("gripper") or 0.0)
                stalled_now = g_prog <= self.grip_progress_epsilon_pct

                if g_err >= self.grip_contact_error_pct * 0.72 and stalled_now:
                    self._stall_ticks += 1
                else:
                    self._stall_ticks = 0
                self._prev_grip_meas = float(self._measured[5])

                current_freeze = (
                    g_cur >= self.grip_contact_current_threshold
                    and g_err >= 1.5
                    and stalled_now
                )
                if self._stall_ticks >= self.grip_contact_settle_ticks or current_freeze:
                    self._latched_grip_pct = float(
                        np.clip(
                            self._measured[5] - self.grip_hold_squeeze_pct,
                            self._lower[5],
                            self._upper[5],
                        )
                    )
                    seg_grip_event = {
                        "step": self._step_k,
                        "t": elapsed,
                        "phase": labels[local_k],
                        "trigger": "current_guard" if current_freeze else "kinematic_stall",
                        "measured_grip_pct": float(self._measured[5]),
                        "latched_target_pct": self._latched_grip_pct,
                        "grip_err_pct": round(g_err, 2),
                        "grip_progress_pct": round(g_prog, 3),
                        "current_raw": sample.get("available_motor_current_raw"),
                    }
                    self.grip_events.append(seg_grip_event)

            fk_now = self.kin.fk(self._measured)
            row = {
                "step": self._step_k,
                "t": elapsed,
                "host_monotonic_s": host_now,
                "phase": labels[local_k],
                "desired_deg": desired.tolist(),
                "command_deg": sent.tolist(),
                "measured_deg": self._measured.tolist(),
                "desired_minus_measured_deg": (desired - self._measured).tolist(),
                "jaw_xyz_m": fk_now["jaw_xyz_m"],
                "jaw_above_board_mm": fk_now["jaw_above_board_mm"],
                "current_raw": sample.get("available_motor_current_raw"),
                **_sample_evidence(sample),
                "latched_grip_pct": self._latched_grip_pct,
            }
            self.telemetry_rows.append(row)
            if self._telem_f is not None:
                self._telem_f.write(json.dumps(row) + "\n")
                if self._step_k % 20 == 0:
                    self._telem_f.flush()
            if self._capture is not None:
                self._capture.sample(host_now, row)

            self._cur_desired = desired.copy()

        span_end = max(span_start, len(self.telemetry_rows) - 1)
        self.phase_spans.append(
            {
                "label": label,
                "start_idx": span_start,
                "end_idx": span_end,
                "target_deg": self._cur_desired.tolist(),
                "grip_contact_latch": bool(grip_contact_latch),
            }
        )
        return {
            "label": label,
            "measured_deg": self._measured.tolist(),
            "desired_deg": self._cur_desired.tolist(),
            "latched_grip_pct": self._latched_grip_pct,
            "grip_event": seg_grip_event,
        }

    def align_park_hold(
        self,
        expected_target: Sequence[float],
        *,
        hold_s: float = PARK_ALIGN_HOLD_S,
    ) -> dict[str, Any]:
        """Reconcile volatile Goal_Position to the settled park pose while already powered.

        Runs only after normal completion of a stationary terminal hold (never
        in ``__exit__`` or on fault shutdown). Uses the exact same eligibility
        and drift guards as ``robot_bench.execute_plan``.
        """
        assert self._gateway is not None and self._route is not None and self.kin is not None
        cal = self.kin.calibration
        expected_arr = np.asarray(expected_target, dtype=np.float64).reshape(6)
        if (self.expected_park is not None
                and not np.allclose(expected_arr, np.asarray(self.expected_park, dtype=np.float64), rtol=0.0, atol=1e-7)):
            decision = {
                "eligible": False,
                "attempted": False,
                "reason": "expected_park_target_mismatch",
                "target_deg": None,
                "target_raw": None,
                "before_command_raw": None,
                "residual_counts_before": None,
                "residual_counts_after": None,
                "ramp_samples": 0,
                "hold_samples": 0,
                "verified": False,
            }
            self.park_goal_alignment = decision
            return decision
        decision = plan_terminal_goal_alignment(
            self.telemetry_rows,
            expected_arr,
            cal,
            lower=self._lower,
            upper=self._upper,
            route=self._route,
            last_cmd=self._last_sent_cmd,
            in_latch=bool(self._was_grip_latch or self._latched_grip_pct is not None),
            now_monotonic_s=self._gateway.clock(),
            allowed_phases=DESIGNATED_PARK_HOLD_PHASES,
        )
        self.park_goal_alignment = decision
        if not decision["eligible"]:
            return decision

        q_align = np.asarray(decision["target_deg"], dtype=np.float64)
        target_raw = list(decision["target_raw"])
        start_cmd = self._last_sent_cmd.copy()
        delta = q_align - start_cmd
        delta[4] = shortest_delta_degrees(float(q_align[4]), float(start_cmd[4]))
        max_delta = float(np.max(np.abs(delta)))
        ramp_ticks = (
            min(10, max(1, int(math.ceil(max_delta / PARK_ALIGN_RAMP_MAX_STEP))))
            if max_delta > PARK_ALIGN_RAMP_MAX_STEP
            else 0
        )
        hold_ticks = max(PARK_ALIGN_MIN_HOLD_SAMPLES, int(round(hold_s * self.control_hz)))
        decision["attempted"] = True
        decision["ramp_samples"] = ramp_ticks
        decision["hold_samples"] = hold_ticks

        hold_span_start: int | None = None
        prev_obs_s = float(self.telemetry_rows[-1]["host_monotonic_s"])
        for sub_idx in range(ramp_ticks + hold_ticks):
            self._step_k += 1
            due = prev_obs_s + self.dt
            while (rem := due - self._gateway.clock()) > 0.0:
                self._gateway.sleep(min(rem, 0.004))
            self._check_alive()
            dispatch_now = self._gateway.clock()
            if not 0.0 <= dispatch_now - prev_obs_s <= MAX_GAP_S:
                raise PhysicalGatewayError(
                    f"Stale observation before terminal park goal alignment ({dispatch_now - prev_obs_s:.3f}s)."
                )
            if sub_idx < ramp_ticks:
                alpha = (sub_idx + 1) / float(ramp_ticks)
                cmd = start_cmd + alpha * delta
                phase_name = "park_goal_align_ramp"
            else:
                if hold_span_start is None:
                    hold_span_start = len(self.telemetry_rows)
                cmd = q_align.copy()
                phase_name = "park_goal_align_hold"
            cmd = np.clip(cmd, self._lower, self._upper)
            self._route.check_observation(cmd)
            elapsed = self._step_k * self.dt
            self._gateway.leader.set_target(cmd)
            sample = self._gateway.sample(elapsed, park_observed_at=prev_obs_s)
            self._measured = np.asarray(sample["follower_actual_position_degrees"], dtype=np.float64)
            sent = np.asarray(sample["follower_command_degrees"], dtype=np.float64)
            self._last_sent_cmd = sent.copy()
            self._cur_desired = cmd.copy()
            host_now = self._gateway.clock()
            if not 0.0 < host_now - prev_obs_s <= MAX_GAP_S:
                raise PhysicalGatewayError(
                    f"Stale or non-monotonic sample during terminal park goal alignment ({host_now - prev_obs_s:.3f}s)."
                )
            prev_obs_s = host_now
            fk_now = self.kin.fk(self._measured)
            row = {
                "step": self._step_k,
                "t": elapsed,
                "host_monotonic_s": host_now,
                "phase": phase_name,
                "desired_deg": cmd.tolist(),
                "command_deg": sent.tolist(),
                "measured_deg": self._measured.tolist(),
                "desired_minus_measured_deg": (cmd - self._measured).tolist(),
                "jaw_xyz_m": fk_now["jaw_xyz_m"],
                "jaw_above_board_mm": fk_now["jaw_above_board_mm"],
                "current_raw": sample.get("available_motor_current_raw"),
                **_sample_evidence(sample),
                "latched_grip_pct": None,
            }
            self.telemetry_rows.append(row)
            if self._telem_f is not None:
                self._telem_f.write(json.dumps(row) + "\n")
            if self._capture is not None:
                self._capture.sample(host_now, row)
            meas_raw = units_to_raw(cal, self._measured)
            drift = [abs(m - s) for m, s in zip(meas_raw, target_raw, strict=True)]
            err_plan = self._measured - expected_arr
            err_plan[4] = shortest_delta_degrees(float(self._measured[4]), float(expected_arr[4]))
            if (max(drift) > RAW_TOLERANCE
                    or float(np.max(np.abs(err_plan[:5]))) > PARK_ALIGN_ARM_TOL_DEG
                    or abs(float(err_plan[5])) > PARK_ALIGN_JAW_TOL_PCT):
                raise PhysicalGatewayError(
                    f"Joint drifted during terminal park goal alignment: drift_counts={drift}"
                )

        if self._telem_f is not None:
            self._telem_f.flush()
        if hold_span_start is not None:
            self.phase_spans.append(
                {
                    "label": "park_goal_align_hold",
                    "start_idx": hold_span_start,
                    "end_idx": len(self.telemetry_rows) - 1,
                    "target_deg": q_align.tolist(),
                    "grip_contact_latch": False,
                }
            )
        final_raw = units_to_raw(cal, self._measured)
        final_cmd_raw = units_to_raw(cal, self._last_sent_cmd)
        after_res = [m - c for m, c in zip(final_raw, final_cmd_raw, strict=True)]
        decision["residual_counts_after"] = after_res
        decision["verified"] = (
            final_cmd_raw == target_raw
            and max(abs(x) for x in after_res) <= RAW_TOLERANCE
        )
        return decision

    def snapshot_live(
        self,
        *,
        cams: Sequence[str] = ("logitech_overhead", "innomaker_833", "innomaker_312"),
        min_host_s: float | None = None,
        wait_timeout_s: float = 0.65,
    ) -> dict[str, dict[str, Any]]:
        """Read atomic ``latest.jpg`` frames mid-run without interrupting ``Capture`` recordings."""
        if not self.camera_bundle_path:
            return {}
        bundle = Path(self.camera_bundle_path)
        ref_t = time.monotonic() if min_host_s is None else float(min_host_s)
        deadline = time.monotonic() + wait_timeout_s
        out: dict[str, dict[str, Any]] = {}
        while True:
            for cam in cams:
                if cam in out:
                    continue
                meta_p = bundle / cam / "latest.json"
                jpg_p = bundle / cam / "latest.jpg"
                if not meta_p.exists() or not jpg_p.exists():
                    continue
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    stamp = float(meta["host_monotonic_s"])
                    if stamp < ref_t and time.monotonic() < deadline:
                        continue
                    img = cv2.imread(str(jpg_p))
                    if img is None:
                        continue
                    out[cam] = {
                        "image": _orient_camera_frame(cam, img),
                        "frame": int(meta["frame"]),
                        "host_monotonic_s": stamp,
                        "age_ms": round((time.monotonic() - stamp) * 1000.0, 1),
                    }
                except Exception:
                    continue
            if len(out) == len(cams) or time.monotonic() >= deadline:
                break
            # Pump current pose hold tick so gateway stays synced while waiting ~50 ms!
            time.sleep(0.03)
        return out

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_val is not None:
            self.errors.append(f"{type(exc_val).__name__}: {exc_val}")
        try:
            if self._telem_f is not None:
                self._telem_f.flush()
                self._telem_f.close()
        except Exception:
            pass
        try:
            if self._gateway is not None:
                if self._gateway.connected:
                    self.release = self._gateway.release_with_trace()
                else:
                    self._gateway.close()
        except BaseException as rel_exc:
            self.errors.append(f"Release error: {type(rel_exc).__name__}: {rel_exc}")
        if self._capture is not None:
            try:
                self._capture.stop("; ".join(self.errors) if self.errors else None)
                self._capture.thread.join()
            except Exception as cam_exc:
                self.errors.append(f"Camera stop error: {cam_exc}")
        try:
            if self.port:
                self.after_passive = self.passive_fn(self.port)
                if not self.after_passive.get("all_six_torque_off", False):
                    self.errors.append(
                        f"Post-run torque not all off: {self.after_passive.get('torque')}"
                    )
        except BaseException as post_exc:
            self.errors.append(f"Post-run read error: {type(post_exc).__name__}: {post_exc}")
        finally:
            if self._excl_cm is not None:
                self._excl_cm.__exit__(None, None, None)

        passive_only = self._gateway is None and exc_val is not None
        refused = self.registration is None and _activation_refused(exc_val)
        issue = (None if (passive_only or refused) and self.release is None
                 else release_issue(self.release, self.after_passive or {}))
        if issue:
            self.errors.append(issue)

        park = None
        if self.expected_park is not None:
            park = assess_park_hold(self.telemetry_rows, self.expected_park, self.release,
                                    self.kin.calibration)
            if park["issue"]:
                self.errors.append(park["issue"])

        timeline_path = None
        if self.camera_bundle_path and self.telemetry_rows and Path(self.camera_bundle_path).exists():
            try:
                tl = build_timeline_contact_sheet(
                    Path(self.camera_bundle_path),
                    self.telemetry_rows,
                    self.phase_spans,
                    self.out_dir / "timeline.jpg",
                    max_rows=14,
                )
                timeline_path = str(tl) if tl is not None else None
            except Exception as exc:
                self.errors.append(f"Timeline render note: {exc}")

        tracking_summary: dict[str, Any] = {}
        if self.telemetry_rows:
            errs = np.array([r["desired_minus_measured_deg"] for r in self.telemetry_rows])
            tracking_summary = {
                "samples": len(self.telemetry_rows),
                "duration_s": float(self.telemetry_rows[-1]["t"]),
                "arm5_rmse_deg": float(np.sqrt(np.mean(errs[:, :5] ** 2))),
                "per_joint_rmse_deg": [round(float(x), 3) for x in np.sqrt(np.mean(errs ** 2, axis=0))],
                "per_joint_max_abs_deg": [round(float(x), 3) for x in np.max(np.abs(errs), axis=0)],
            }

        self.receipt = {
            "schema": "sim2claw.closed_loop_run.v1",
            "proof_class": "physical_read_only" if passive_only else "physical_robot_bench",
            "completed_utc": datetime.now(UTC).isoformat(),
            "passed": not self.errors,
            "release_issue": issue,
            "release_offsets": release_offsets(self.release, self.after_passive),
            "joint_units": dict(zip(ROBOT_JOINTS, ["deg"] * 5 + ["percent"], strict=True)),
            "use_sysid_v2": self._ff is not None,
            "park_hold": park,
            "park_goal_alignment": self.park_goal_alignment,
            "errors": self.errors,
            "before_passive": self.before_passive,
            "startup_assessment": self.startup_assessment,
            "startup_policy": self.startup_policy,
            "after_passive": self.after_passive,
            "tracking_summary": tracking_summary,
            "grip_events": self.grip_events,
            "servo_events": self.servo_events,
            "vision_health": self.vision_health,
            "camera_bundle": self.camera_bundle_path,
            "timeline_image": timeline_path,
            "telemetry_path": None if passive_only else str(self.out_dir / "telemetry.jsonl"),
            "registration": self.registration,
            "release": self.release,
        }
        (self.out_dir / "receipt.json").write_text(json.dumps(self.receipt, indent=2), encoding="utf-8")


# --- Closed-loop Pick-and-Place with mid-action pre-grasp servo & retry ------


def pick_and_place_closed_loop(
    pick_xyz_m: Sequence[float],
    place_xyz_m: Sequence[float],
    *,
    out_dir: Path,
    cam_cal: BenchCameraCalibration | None = None,
    target_uv_by_cam: Mapping[str, Sequence[float]] | None = None,
    open_grip_pct: float = 26.0,
    pre_grasp_clearance_m: float = 0.044,
    lift_clearance_m: float = 0.086,
    min_grasp_width_pct: float = 2.5,
    max_visual_servo_iters: int = 2,
    max_grasp_retries: int = 2,
    visual_servo_tol_mm: float = 2.5,
    pre_grasp_closed_servo: bool = False,
    grasp_pinch_ref_pct: float = 6.0,
    grasp_close_speed_pct_s: float = 16.0,
    auto_localize_initial_target: bool = False,
    adaptive_vision: bool = False,
    require_scene_drift_ok: bool = False,
    adaptive_piece_width: bool = False,
    adaptive_piece_height: bool = False,
    detect_all_piece_colors: bool = False,
    ignore_movable_chess_pieces: bool = False,
    pre_place_visual_servo: bool = False,
    pre_place_clearance_m: float = 0.024,
    max_pre_place_servo_iters: int = 2,
    pre_place_servo_tol_mm: float = 1.5,
    pre_place_controller_mode: str = "baseline",
    between_run_bias_comp_xy_m: Sequence[float] | None = None,
    park_target_deg: Sequence[float] | None = None,
    live_session_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute closed-loop pick-and-place with live mid-action visual refinement and miss retries.

    Flow inside ONE continuous powered & 3-camera-recorded session:
    1. Unfold -> Pre-grasp above ``pick_xyz_m`` (open ``open_grip_pct``, or closed ``4%`` when
       ``pre_grasp_closed_servo=True`` so visual servoing tracks the exact calibrated closed pink tip).
    2. Mid-action pre-grasp visual servo loop (up to ``max_visual_servo_iters``):
       - Snap live ``latest.jpg`` from ``innomaker_833`` + ``logitech_overhead`` mid-flight.
       - Measure actual pink jaw tip vs projected/measured target pixel.
       - Apply bounded ``(dx, dy)`` trim via calibrated camera Jacobian and re-center in-place!
    3. (If ``pre_grasp_closed_servo``) Open jaws in-place at ``pre_grasp`` -> Descend smoothly ->
       contact-latched grasp close.
    4. Immediate encoder/latch grasp verification (``measured_grip_pct >= min_grasp_width_pct``):
       - If grasped -> lift ``lift_clearance_m`` straight up, hold cleanly, carry to ``place_xyz_m``,
         gently lower, release upright, retreat, unfold, and park!
       - If missed (empty air) -> reopen in-place, return to ``pre_grasp``, snap fresh live frames,
         apply visual re-centering trim, and retry up to ``max_grasp_retries`` times!
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(live_session_kwargs or {})
    if adaptive_vision and cam_cal is not None:
        kwargs.setdefault("pre_arm_drift_cal", cam_cal)
        kwargs.setdefault("require_scene_drift_ok", bool(require_scene_drift_ok))
    if ignore_movable_chess_pieces:
        kwargs.setdefault("ignore_movable_chess_pieces", True)
    active_pinch_ref_pct = float(grasp_pinch_ref_pct)
    active_open_grip_pct = float(open_grip_pct)
    active_pre_grasp_clearance_m = float(pre_grasp_clearance_m)
    active_lift_clearance_m = float(lift_clearance_m)
    active_piece_color = "auto" if detect_all_piece_colors else "dark"
    mode_key = str(pre_place_controller_mode).strip().lower()
    if mode_key not in {"baseline", "adaptive_v2"}:
        raise ValueError(f"Unsupported pre_place_controller_mode {pre_place_controller_mode!r}; expected 'baseline' or 'adaptive_v2'.")
    is_adaptive_v2 = mode_key == "adaptive_v2"
    if adaptive_vision:
        from .bench_vision_adapt import (
            PrePlaceServoState,
            detect_chess_pieces_adaptive,
            detect_dark_pawns_adaptive,
            detect_held_pawn_base_adaptive,
            detect_pink_jaw_adaptive,
            solve_pre_place_xy_correction,
            solve_pre_place_xy_correction_adaptive,
        )
    else:
        detect_chess_pieces_adaptive = None  # type: ignore[assignment]
        detect_dark_pawns_adaptive = None  # type: ignore[assignment]
        detect_pink_jaw_adaptive = None  # type: ignore[assignment]
        from .bench_vision_adapt import (
            PrePlaceServoState,
            detect_held_pawn_base_adaptive,
            solve_pre_place_xy_correction,
            solve_pre_place_xy_correction_adaptive,
        )

    tracked_target = np.asarray(pick_xyz_m, dtype=np.float64).reshape(3).copy()
    cur_pick = tracked_target.copy()
    place_xyz = np.asarray(place_xyz_m, dtype=np.float64).reshape(3).copy()
    # Strictly separated between-run feed-forward bias compensation (external read-only input,
    # bounded <= 4.0 mm; never mutated inside pick_and_place_closed_loop).
    bias_comp_xy = np.zeros(2, dtype=np.float64)
    if between_run_bias_comp_xy_m is not None:
        raw_bc = np.asarray(between_run_bias_comp_xy_m, dtype=np.float64).reshape(2)
        if np.isfinite(raw_bc).all():
            bc_norm = float(np.linalg.norm(raw_bc))
            if bc_norm > 0.004:
                raw_bc = raw_bc * (0.004 / bc_norm)
            bias_comp_xy = raw_bc
    effective_place_target = place_xyz.copy()
    effective_place_target[:2] += bias_comp_xy
    cur_place = effective_place_target.copy()
    pre_open_telemetry: dict[str, Any] | None = None
    servo_grip_pct = 4.0 if pre_grasp_closed_servo else float(open_grip_pct)
    q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, servo_grip_pct]
    q_seed = [-25.0, -16.0, 22.0, 70.0, -15.0, servo_grip_pct]

    grasp_succeeded = False
    attempts_log: list[dict[str, Any]] = []

    with LiveSession(out_dir, **kwargs) as sess:
        assert sess.kin is not None
        kin = sess.kin
        q_park = (
            [float(x) for x in park_target_deg]
            if park_target_deg is not None
            else (sess.start_deg[:5].tolist() + [4.0])
        )
        sess.expected_park = tuple(q_park)

        # Use unobstructed static backgrounds captured before arming (zero post-arm delay!)
        bg_by_cam = {cam: snap["image"] for cam, snap in sess.pre_arm_snapshots.items()}

        sess.move_to("unfold_high", q_unfold, max_speed_deg_s=24.0, hold_s=0.35)

        # After startup handoff completes, check whether the starting manual rest pose was
        # tightly folded (< 7.0 mm modeled wrist-housing gap); if so, park into the proven
        # 8.5 mm zero-rebound cradle instead so terminal park_rest clears SyncRoute cleanly.
        if park_target_deg is None and kin.fk(q_park)["housing_gap_mm"] < 7.0:
            q_safe = [-1.0, -98.0, 92.0, -95.5, -72.0, 4.0]
            if kin.fk(q_safe)["sync_route_ok"]:
                q_park = q_safe
                sess.expected_park = tuple(q_park)

        if auto_localize_initial_target and cam_cal is not None:
            t_loc = time.monotonic()
            loc_snaps = sess.snapshot_live(
                cams=("logitech_overhead", "innomaker_833"),
                min_host_s=t_loc,
                wait_timeout_s=0.55,
            )
            if "logitech_overhead" in loc_snaps and "innomaker_833" in loc_snaps:
                if adaptive_vision and detect_all_piece_colors:
                    pawn_fn = detect_chess_pieces_adaptive
                elif adaptive_vision:
                    pawn_fn = detect_dark_pawns_adaptive
                else:
                    pawn_fn = detect_dark_pawns_epipolar
                live_pawns = pawn_fn(
                    loc_snaps["logitech_overhead"]["image"],
                    loc_snaps["innomaker_833"]["image"],
                    cam_cal,
                    grasp_height_above_board_m=max(
                        0.008, float(tracked_target[2] - cam_cal.board_top_z_m)
                    ),
                    x_bounds_m=(
                        min(-0.085, float(tracked_target[0]) - 0.050),
                        max(0.085, float(tracked_target[0]) + 0.050),
                    ),
                    y_bounds_m=(
                        min(0.560, float(tracked_target[1]) - 0.055),
                        max(0.745, float(tracked_target[1]) + 0.055),
                    ),
                )
                if live_pawns:
                    nearest = min(
                        live_pawns,
                        key=lambda p: float(
                            np.linalg.norm((np.asarray(p["xyz_grasp_m"]) - tracked_target)[:2])
                        ),
                    )
                    shift_mm = float(
                        np.linalg.norm((np.asarray(nearest["xyz_grasp_m"]) - tracked_target)[:2])
                        * 1000.0
                    )
                    if shift_mm <= 28.0:
                        new_t = np.asarray(nearest["xyz_grasp_m"], dtype=np.float64)
                        new_t[2] = tracked_target[2]
                        if adaptive_piece_width and "recommended_pinch_ref_pct" in nearest:
                            active_pinch_ref_pct = float(nearest["recommended_pinch_ref_pct"])
                        if adaptive_piece_width and "recommended_open_grip_pct" in nearest:
                            active_open_grip_pct = max(
                                float(open_grip_pct), float(nearest["recommended_open_grip_pct"])
                            )
                        if adaptive_piece_height:
                            if "recommended_grasp_height_m" in nearest:
                                rec_gh = float(nearest["recommended_grasp_height_m"])
                                new_t[2] = cam_cal.board_top_z_m + rec_gh
                                place_xyz[2] = cam_cal.board_top_z_m + rec_gh
                                effective_place_target[2] = place_xyz[2]
                                cur_place[2] = place_xyz[2]
                            if "recommended_pre_grasp_clearance_m" in nearest:
                                active_pre_grasp_clearance_m = max(
                                    float(pre_grasp_clearance_m),
                                    float(nearest["recommended_pre_grasp_clearance_m"]),
                                )
                            if "recommended_lift_clearance_m" in nearest:
                                active_lift_clearance_m = max(
                                    float(lift_clearance_m),
                                    float(nearest["recommended_lift_clearance_m"]),
                                )
                        if "color" in nearest:
                            active_piece_color = str(nearest["color"])
                        tracked_target = new_t
                        cur_pick = tracked_target.copy()
                        sess.servo_events.append(
                            {
                                "initial_live_localize": True,
                                "shift_mm": round(shift_mm, 2),
                                "piece_color": active_piece_color,
                                "est_width_mm": nearest.get("est_width_mm"),
                                "est_height_mm": nearest.get("est_height_mm"),
                                "new_target_mm": np.round(tracked_target * 1000.0, 2).tolist(),
                                "active_pinch_ref_pct": active_pinch_ref_pct,
                                "active_open_grip_pct": active_open_grip_pct,
                                "active_pre_grasp_clearance_m": active_pre_grasp_clearance_m,
                                "active_lift_clearance_m": active_lift_clearance_m,
                            }
                        )

        def _pre_grasp_pose(
            xyz: np.ndarray,
            seed: Sequence[float],
            *,
            grip_pct: float = servo_grip_pct,
            pinch_ref_grip_pct: float = 6.0,
        ) -> list[float]:
            p = xyz.copy()
            p[2] = xyz[2] + active_pre_grasp_clearance_m
            q_sol, _ = solve_pinch_ik_adaptive_pitch(
                kin,
                p,
                gripper_pct=grip_pct,
                seed_deg=seed,
                preferred_pitch_deg=21.0,
                fallback_pitches_deg=(26.0, 32.0, 16.0),
                pinch_ref_grip_pct=pinch_ref_grip_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )
            return q_sol

        def _visual_trim_at_pregrasp(attempt_i: int, iter_i: int, xyz: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            """Use live latest.jpg frames during pre_grasp hold to trim residual XY error."""
            if cam_cal is None:
                return xyz, {"skipped": "no_cam_cal"}
            t_settle = time.monotonic()
            # Keep 20 Hz hold active briefly so cameras deliver a crisp zero-blur frame!
            sess.move_to(f"servo_settle_a{attempt_i}_i{iter_i}", None, hold_s=0.25)
            snaps = sess.snapshot_live(
                cams=("logitech_overhead", "innomaker_833", "innomaker_312"),
                min_host_s=t_settle,
                wait_timeout_s=0.55,
            )
            if not snaps:
                return xyz, {"skipped": "no_live_snapshots"}

            fk_now = kin.fk(sess.measured_deg)
            open_mid_fk = 0.5 * (
                np.asarray(fk_now["fixed_tip_xyz_m"], dtype=np.float64)
                + np.asarray(fk_now["moving_tip_xyz_m"], dtype=np.float64)
            )
            fk_closed = kin.fk(sess.measured_deg[:5].tolist() + [6.0])
            closed_pinch_fk = 0.5 * (
                np.asarray(fk_closed["fixed_tip_xyz_m"], dtype=np.float64)
                + np.asarray(fk_closed["moving_tip_xyz_m"], dtype=np.float64)
            )
            ref_fk = open_mid_fk
            # Kinematically exact closed-loop visual residual against the FIXED live world target:
            #   - Closed-jaw servo: compare detected closed pink tip directly to desired closed UV!
            #   - Open-jaw servo: offset desired closed UV by (proj(open_mid_fk) - proj(closed_pinch_fk)).
            residuals: dict[str, list[float]] = {}
            diag: dict[str, Any] = {
                "attempt": attempt_i,
                "iter": iter_i,
                "closed_servo": bool(pre_grasp_closed_servo),
                "open_mid_fk_mm": np.round(open_mid_fk * 1000.0, 1).tolist(),
                "closed_pinch_fk_mm": np.round(closed_pinch_fk * 1000.0, 1).tolist(),
                "cams": {},
            }
            fixed_target_above = np.array(
                [tracked_target[0], tracked_target[1], closed_pinch_fk[2]], dtype=np.float64
            )
            for cam in ("innomaker_833", "logitech_overhead"):
                if cam not in snaps or cam not in cam_cal.projections:
                    continue
                img = snaps[cam]["image"]
                pred_ref_uv = cam_cal.project(cam, ref_fk)
                if adaptive_vision:
                    det_jaw = detect_pink_jaw_adaptive(
                        img,
                        cam,
                        cam_cal,
                        roi_center=(float(pred_ref_uv[0]), float(pred_ref_uv[1])),
                        roi_radius_px=130 if cam == "logitech_overhead" else 170,
                        bg_bgr=bg_by_cam.get(cam),
                        single_tip=bool(pre_grasp_closed_servo),
                    )
                else:
                    det_jaw = detect_pink_jaw_centroid(
                        img,
                        cam,
                        roi_center=(float(pred_ref_uv[0]), float(pred_ref_uv[1])),
                        roi_radius_px=130 if cam == "logitech_overhead" else 170,
                        bg_bgr=bg_by_cam.get(cam),
                        single_tip=bool(pre_grasp_closed_servo),
                    )
                pred_closed_uv = cam_cal.project(cam, closed_pinch_fk)
                if target_uv_by_cam and cam in target_uv_by_cam and attempt_i == 0:
                    uv_targ_grasp = np.asarray(target_uv_by_cam[cam], dtype=np.float64)
                    uv_shift_z = cam_cal.project(cam, fixed_target_above) - cam_cal.project(cam, tracked_target)
                    des_closed_uv = uv_targ_grasp + uv_shift_z
                else:
                    des_closed_uv = cam_cal.project(cam, fixed_target_above)

                des_uv = des_closed_uv if pre_grasp_closed_servo else (des_closed_uv + (pred_ref_uv - pred_closed_uv))
                if det_jaw is not None:
                    jaw_uv = np.array([det_jaw["u"], det_jaw["v"]], dtype=np.float64)
                    duv = des_uv - jaw_uv
                    residuals[cam] = [float(duv[0]), float(duv[1])]
                    diag["cams"][cam] = {
                        "age_ms": snaps[cam]["age_ms"],
                        "jaw_uv": [round(float(jaw_uv[0]), 1), round(float(jaw_uv[1]), 1)],
                        "des_open_uv": [round(float(des_uv[0]), 1), round(float(des_uv[1]), 1)],
                        "duv_px": [round(float(duv[0]), 1), round(float(duv[1]), 1)],
                        "num_blobs": int(det_jaw["num_blobs"]),
                    }
                    vis = img.copy()
                    cv2.circle(vis, (int(round(jaw_uv[0])), int(round(jaw_uv[1]))), 10, (0, 0, 255), 2)
                    cv2.circle(vis, (int(round(des_uv[0])), int(round(des_uv[1]))), 10, (0, 255, 0), 2)
                    cv2.line(
                        vis,
                        (int(round(jaw_uv[0])), int(round(jaw_uv[1]))),
                        (int(round(des_uv[0])), int(round(des_uv[1]))),
                        (0, 255, 255),
                        2,
                    )
                    cv2.imwrite(str(out_dir / f"servo_a{attempt_i}_i{iter_i}_{cam}.jpg"), vis)

            # Never compute 2D horizontal trim without overhead view (a lone side camera only constrains 1D u!)
            if "logitech_overhead" not in residuals:
                diag["skipped"] = "overhead_jaw_not_detected"
                sess.servo_events.append(diag)
                return xyz, diag

            # Solve well-conditioned, damped XY correction (keeping board-calibrated Z fixed!)
            dxyz = 0.80 * cam_cal.solve_3d_delta_from_uv_residuals(
                closed_pinch_fk, residuals, fix_z=True, max_xy_m=0.011
            )
            step_mm = float(np.linalg.norm(dxyz[:2]) * 1000.0)
            diag["step_mm"] = round(step_mm, 2)
            diag["dxyz_mm"] = np.round(dxyz * 1000.0, 2).tolist()
            # Guardrail: cap cumulative XY drift from live tracked_target to <= 15 mm
            cand_xyz = xyz + dxyz
            cum_mm = float(np.linalg.norm((cand_xyz - tracked_target)[:2]) * 1000.0)
            if cum_mm > 15.0:
                diag["clamped_cumulative_mm"] = round(cum_mm, 1)
                scale = 15.0 / cum_mm
                cand_xyz[:2] = tracked_target[:2] + (cand_xyz[:2] - tracked_target[:2]) * scale
            sess.servo_events.append(diag)
            return cand_xyz, diag

        q_pre = _pre_grasp_pose(cur_pick, q_seed)
        for attempt in range(max_grasp_retries + 1):
            sess.move_to(
                f"pre_grasp_a{attempt}",
                q_pre,
                max_speed_deg_s=20.0 if attempt == 0 else 16.0,
                hold_s=0.35,
            )

            # Mid-action visual servoing at pre_grasp height!
            for v_iter in range(max_visual_servo_iters):
                new_pick, diag = _visual_trim_at_pregrasp(attempt, v_iter, cur_pick)
                step_mm = float(diag.get("step_mm", 0.0))
                if diag.get("skipped") or step_mm < visual_servo_tol_mm:
                    break
                cur_pick = new_pick
                q_pre = _pre_grasp_pose(cur_pick, sess.measured_deg)
                sess.move_to(
                    f"pre_grasp_trim_a{attempt}_i{v_iter}",
                    q_pre,
                    max_speed_deg_s=12.0,
                    hold_s=0.25,
                )

            if pre_grasp_closed_servo:
                q_pre_open = _pre_grasp_pose(
                    cur_pick,
                    q_pre,
                    grip_pct=active_open_grip_pct,
                    pinch_ref_grip_pct=active_pinch_ref_pct,
                )
                sess.move_to(
                    f"pre_grasp_open_a{attempt}",
                    q_pre_open,
                    max_speed_deg_s=14.0,
                    max_gripper_speed_pct_s=24.0,
                    hold_s=0.25,
                )
            else:
                q_pre_open = q_pre[:5] + [float(active_open_grip_pct)]

            # Descend smoothly & close gently with contact latch (centered on active_pinch_ref_pct
            # so the asymmetric fixed jaw clears the piece cleanly on descent!)
            q_desc, _ = solve_pinch_ik_adaptive_pitch(
                kin,
                cur_pick,
                gripper_pct=active_open_grip_pct,
                seed_deg=q_pre_open,
                preferred_pitch_deg=10.0,
                fallback_pitches_deg=(16.0, 22.0, 28.0),
                pinch_ref_grip_pct=active_pinch_ref_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )
            q_close = q_desc[:5] + [0.0]
            sess.move_to(f"descend_a{attempt}", q_desc, max_speed_deg_s=11.0, hold_s=0.30)
            res_close = sess.move_to(
                f"grasp_close_a{attempt}",
                q_close,
                max_speed_deg_s=12.0,
                max_gripper_speed_pct_s=grasp_close_speed_pct_s,
                hold_s=0.75,
                grip_contact_latch=True,
            )

            meas_g = float(res_close["measured_deg"][5])
            latched = res_close["latched_grip_pct"]
            caught = bool(latched is not None and meas_g >= min_grasp_width_pct)
            attempts_log.append(
                {
                    "attempt": attempt,
                    "pick_xyz_mm": np.round(cur_pick * 1000.0, 2).tolist(),
                    "tracked_target_mm": np.round(tracked_target * 1000.0, 2).tolist(),
                    "measured_grip_pct": round(meas_g, 2),
                    "latched_grip_pct": None if latched is None else round(float(latched), 2),
                    "caught": caught,
                }
            )
            if caught:
                grasp_succeeded = True
                break

            # Missed! Reopen gently in-place
            sess.move_to(
                f"retry_reopen_a{attempt}",
                q_desc,
                max_speed_deg_s=14.0,
                max_gripper_speed_pct_s=20.0,
                hold_s=0.25,
                grip_contact_latch=False,
            )
            if attempt < max_grasp_retries:
                # Lift straight up to pre_grasp first (never sweep horizontally across adjacent pieces!),
                # then raise to unfold_high so cameras get an unobstructed look to re-track the pawn!
                sess.move_to(f"retry_ascend_a{attempt}", q_pre_open, max_speed_deg_s=16.0, hold_s=0.15)
                sess.move_to(f"retry_clear_a{attempt}", q_unfold, max_speed_deg_s=22.0, hold_s=0.35)
                if cam_cal is not None:
                    t_retrack = time.monotonic()
                    re_snaps = sess.snapshot_live(
                        cams=("logitech_overhead", "innomaker_833"),
                        min_host_s=t_retrack,
                        wait_timeout_s=0.55,
                    )
                    retracked = False
                    if "logitech_overhead" in re_snaps and "innomaker_833" in re_snaps:
                        if adaptive_vision and detect_all_piece_colors:
                            pawn_fn = detect_chess_pieces_adaptive
                        elif adaptive_vision:
                            pawn_fn = detect_dark_pawns_adaptive
                        else:
                            pawn_fn = detect_dark_pawns_epipolar
                        live_pawns = pawn_fn(
                            re_snaps["logitech_overhead"]["image"],
                            re_snaps["innomaker_833"]["image"],
                            cam_cal,
                            grasp_height_above_board_m=max(
                                0.008, float(tracked_target[2] - cam_cal.board_top_z_m)
                            ),
                            x_bounds_m=(
                                min(-0.085, float(tracked_target[0]) - 0.050),
                                max(0.085, float(tracked_target[0]) + 0.050),
                            ),
                            y_bounds_m=(
                                min(0.560, float(tracked_target[1]) - 0.055),
                                max(0.745, float(tracked_target[1]) + 0.055),
                            ),
                        )
                        if live_pawns:
                            nearest = min(
                                live_pawns,
                                key=lambda p: float(
                                    np.linalg.norm(
                                        (np.asarray(p["xyz_grasp_m"]) - tracked_target)[:2]
                                    )
                                ),
                            )
                            shift_mm = float(
                                np.linalg.norm((np.asarray(nearest["xyz_grasp_m"]) - tracked_target)[:2])
                                * 1000.0
                            )
                            if shift_mm <= 28.0:
                                new_t = np.asarray(nearest["xyz_grasp_m"], dtype=np.float64)
                                # Keep safe Z while tracking any live XY displacement of the pawn!
                                new_t[2] = tracked_target[2]
                                tracked_target = new_t
                                cur_pick = tracked_target.copy()
                                retracked = True
                                sess.servo_events.append(
                                    {
                                        "retry_retrack_attempt": attempt + 1,
                                        "shift_mm": round(shift_mm, 2),
                                        "new_target_mm": np.round(tracked_target * 1000.0, 2).tolist(),
                                    }
                                )
                    # If the pawn barely moved, step 2 mm deeper onto the wider base skirt (never raise Z!)
                    if not retracked or shift_mm < 3.0:
                        min_z = (
                            min(float(cur_pick[2]), cam_cal.board_top_z_m + 0.006)
                            if cam_cal is not None
                            else 0.821
                        )
                        cur_pick[2] = max(min_z, cur_pick[2] - 0.002)
                q_pre = _pre_grasp_pose(cur_pick, q_seed)
            else:
                sess.move_to("abort_retreat", q_pre_open, max_speed_deg_s=18.0, hold_s=0.25)

        if grasp_succeeded:
            # Empirically verified on Runs 4/5b/6: the fixed jaw's rubber sleeve + pawn taper
            # keep the held pawn's hanging centerline near active_pinch_ref_pct (~moving_tip),
            # while pre_place_visual_servo directly measures & cancels any real in-jaw slip/tilt!
            place_pinch_ref_pct = float(active_pinch_ref_pct)

            # Lift straight up +active_lift_clearance_m, hold cleanly, carry to place_xyz, pause & servo at
            # pre_place (matching lower_to_place pitch for zero drop swing!), then set down!
            p_lift = cur_pick.copy()
            p_lift[2] = cur_pick[2] + active_lift_clearance_m
            q_lift, _ = solve_pinch_ik_adaptive_pitch(
                kin,
                p_lift,
                gripper_pct=0.0,
                seed_deg=q_pre_open,
                preferred_pitch_deg=33.0,
                fallback_pitches_deg=(28.0, 38.0, 22.0),
                pinch_ref_grip_pct=place_pinch_ref_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )
            sess.move_to("lift_high", q_lift, max_speed_deg_s=13.0, hold_s=1.80, grip_contact_latch=True)

            p_place_hi = cur_place.copy()
            p_place_hi[2] = max(cur_place[2] + active_lift_clearance_m, p_lift[2])
            q_place_hi, _ = solve_pinch_ik_adaptive_pitch(
                kin,
                p_place_hi,
                gripper_pct=0.0,
                seed_deg=q_lift,
                preferred_pitch_deg=33.0,
                fallback_pitches_deg=(28.0, 38.0, 22.0),
                pinch_ref_grip_pct=place_pinch_ref_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )
            sess.move_to(
                "carry_to_place", q_place_hi, max_speed_deg_s=13.0, hold_s=0.45, grip_contact_latch=True
            )

            # Pick ONE consistent safe placement pitch so pre_place and lower_to_place share exact pitch!
            p_place_dn_probe = cur_place.copy()
            p_place_dn_probe[2] = cur_place[2] + 0.003
            p_place_pre_probe = cur_place.copy()
            p_place_pre_probe[2] = cur_place[2] + pre_place_clearance_m
            _, pitch_dn_ok = solve_pinch_ik_adaptive_pitch(
                kin,
                p_place_dn_probe,
                gripper_pct=0.0,
                seed_deg=q_place_hi,
                preferred_pitch_deg=12.0,
                fallback_pitches_deg=(16.0, 22.0, 28.0),
                pinch_ref_grip_pct=place_pinch_ref_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )
            _, place_pitch_deg = solve_pinch_ik_adaptive_pitch(
                kin,
                p_place_pre_probe,
                gripper_pct=0.0,
                seed_deg=q_place_hi,
                preferred_pitch_deg=pitch_dn_ok,
                fallback_pitches_deg=(16.0, 22.0, 28.0),
                pinch_ref_grip_pct=place_pinch_ref_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )

            q_place_seed = q_place_hi
            if pre_place_visual_servo and cam_cal is not None:
                def _pre_place_pose(xyz: np.ndarray, seed: Sequence[float]) -> list[float]:
                    p = xyz.copy()
                    p[2] = xyz[2] + pre_place_clearance_m
                    q_pp, _ = solve_pinch_ik_adaptive_pitch(
                        kin,
                        p,
                        gripper_pct=0.0,
                        seed_deg=seed,
                        preferred_pitch_deg=place_pitch_deg,
                        fallback_pitches_deg=(16.0, 22.0, 28.0),
                        pinch_ref_grip_pct=place_pinch_ref_pct,
                        route=sess._route,
                        start_deg=sess.start_deg,
                        max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
                    )
                    return q_pp

                def _observe_pre_place(phase_tag: str, settle_s: float) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any] | None, dict[str, Any] | None]:
                    t_settle = time.monotonic()
                    sess.move_to(
                        phase_tag,
                        None,
                        hold_s=settle_s,
                        grip_contact_latch=True,
                    )
                    snaps = sess.snapshot_live(
                        cams=("innomaker_833", "logitech_overhead"),
                        min_host_s=t_settle,
                        wait_timeout_s=0.55,
                    )
                    fk_held = kin.fk(sess.measured_deg)
                    held_pinch_fk = 0.5 * (
                        np.asarray(fk_held["fixed_tip_xyz_m"], dtype=np.float64)
                        + np.asarray(fk_held["moving_tip_xyz_m"], dtype=np.float64)
                    )
                    fk_ref = kin.fk(sess.measured_deg[:5].tolist() + [place_pinch_ref_pct])
                    place_ref_fk = 0.5 * (
                        np.asarray(fk_ref["fixed_tip_xyz_m"], dtype=np.float64)
                        + np.asarray(fk_ref["moving_tip_xyz_m"], dtype=np.float64)
                    )
                    det_833_base: dict[str, Any] | None = None
                    if "innomaker_833" in snaps:
                        est_base_drop = max(0.008, float(place_xyz[2] - cam_cal.board_top_z_m))
                        pred_833_uv = cam_cal.project(
                            "innomaker_833",
                            [place_ref_fk[0], place_ref_fk[1], held_pinch_fk[2] - est_base_drop],
                        )
                        det_833_base = detect_held_pawn_base_adaptive(
                            snaps["innomaker_833"]["image"],
                            "innomaker_833",
                            cam_cal,
                            roi_center=(float(pred_833_uv[0]), float(pred_833_uv[1])),
                            bg_bgr=bg_by_cam.get("innomaker_833"),
                            roi_radius_px=125,
                            piece_color=active_piece_color,
                        )
                    det_ov_pink: dict[str, Any] | None = None
                    if "logitech_overhead" in snaps and "logitech_overhead" in cam_cal.projections:
                        pred_ov_uv = cam_cal.project("logitech_overhead", held_pinch_fk)
                        if adaptive_vision:
                            det_ov_pink = detect_pink_jaw_adaptive(
                                snaps["logitech_overhead"]["image"],
                                "logitech_overhead",
                                cam_cal,
                                roi_center=(float(pred_ov_uv[0]), float(pred_ov_uv[1])),
                                roi_radius_px=50,
                                min_area=80,
                                bg_bgr=bg_by_cam.get("logitech_overhead"),
                                single_tip=True,
                            )
                        else:
                            det_ov_pink = detect_pink_jaw_centroid(
                                snaps["logitech_overhead"]["image"],
                                "logitech_overhead",
                                roi_center=(float(pred_ov_uv[0]), float(pred_ov_uv[1])),
                                roi_radius_px=50,
                                min_area=80,
                                bg_bgr=bg_by_cam.get("logitech_overhead"),
                                single_tip=True,
                            )
                    return snaps, held_pinch_fk, place_ref_fk, det_833_base, det_ov_pink

                q_pre_place = _pre_place_pose(cur_place, q_place_hi)
                sess.move_to(
                    "pre_place",
                    q_pre_place,
                    max_speed_deg_s=10.0 if is_adaptive_v2 else 12.0,
                    hold_s=0.40 if is_adaptive_v2 else 0.30,
                    grip_contact_latch=True,
                )
                q_place_seed = q_pre_place

                pp_state = PrePlaceServoState(base_damping=0.72) if is_adaptive_v2 else None
                eff_max_iters = max(max_pre_place_servo_iters, 3) if is_adaptive_v2 else max_pre_place_servo_iters
                eff_tol_mm = min(pre_place_servo_tol_mm, 0.55) if is_adaptive_v2 else pre_place_servo_tol_mm
                last_trim_applied = False

                for v_iter in range(eff_max_iters):
                    snaps, held_pinch_fk, place_ref_fk, det_833_base, det_ov_pink = _observe_pre_place(
                        f"pre_place_settle_i{v_iter}",
                        settle_s=0.35 if is_adaptive_v2 else 0.25,
                    )
                    if "innomaker_833" not in snaps:
                        sess.servo_events.append(
                            {
                                "mode": "pre_place_held_pawn_adaptive_v2" if is_adaptive_v2 else "pre_place_held_pawn",
                                "iter": v_iter,
                                "skipped": "no_833_snapshot",
                                "applied": False,
                            }
                        )
                        break

                    if is_adaptive_v2:
                        assert pp_state is not None
                        dxyz, diag = solve_pre_place_xy_correction_adaptive(
                            cam_cal,
                            held_pinch_fk=held_pinch_fk,
                            place_ref_fk=place_ref_fk,
                            place_xyz=effective_place_target,
                            det_833_base=det_833_base,
                            det_ov_pink=det_ov_pink,
                            state=pp_state,
                            age_833_ms=snaps["innomaker_833"].get("age_ms"),
                            age_ov_ms=snaps.get("logitech_overhead", {}).get("age_ms"),
                        )
                    else:
                        dxyz, diag = solve_pre_place_xy_correction(
                            cam_cal,
                            held_pinch_fk=held_pinch_fk,
                            place_ref_fk=place_ref_fk,
                            place_xyz=effective_place_target,
                            det_833_base=det_833_base,
                            det_ov_pink=det_ov_pink,
                        )
                    diag["iter"] = v_iter
                    # Save visual diagnostics for post-run audit
                    if det_833_base is not None:
                        vis83 = snaps["innomaker_833"]["image"].copy()
                        cv2.circle(
                            vis83,
                            (int(round(det_833_base["u"])), int(round(det_833_base["v"]))),
                            9,
                            (0, 0, 255),
                            2,
                        )
                        des83 = diag.get("cams", {}).get("innomaker_833", {}).get("des_base_uv")
                        if des83 is not None:
                            cv2.circle(
                                vis83,
                                (int(round(des83[0])), int(round(des83[1]))),
                                9,
                                (0, 255, 0),
                                2,
                            )
                        cv2.imwrite(str(out_dir / f"preplace_i{v_iter}_innomaker_833.jpg"), vis83)
                    if "logitech_overhead" in snaps and det_ov_pink is not None:
                        visov = snaps["logitech_overhead"]["image"].copy()
                        cv2.circle(
                            visov,
                            (int(round(det_ov_pink["u"])), int(round(det_ov_pink["v"]))),
                            9,
                            (0, 0, 255),
                            2,
                        )
                        desov = diag.get("cams", {}).get("logitech_overhead", {}).get("des_uv")
                        if desov is not None:
                            cv2.circle(
                                visov,
                                (int(round(desov[0])), int(round(desov[1]))),
                                9,
                                (0, 255, 0),
                                2,
                            )
                        cv2.imwrite(str(out_dir / f"preplace_i{v_iter}_logitech_overhead.jpg"), visov)

                    if diag.get("skipped"):
                        diag["applied"] = False
                        diag["requested_dxyz_mm"] = [0.0, 0.0, 0.0]
                        diag["applied_dxyz_mm"] = [0.0, 0.0, 0.0]
                        sess.servo_events.append(diag)
                        break

                    step_mm = float(diag.get("step_mm", 0.0))
                    cand_place = cur_place + dxyz
                    cum_mm = float(np.linalg.norm((cand_place - effective_place_target)[:2]) * 1000.0)
                    max_cum_mm = 16.0 if is_adaptive_v2 else 18.0
                    if cum_mm > max_cum_mm:
                        diag["clamped_cumulative_mm"] = round(cum_mm, 1)
                        scale = max_cum_mm / cum_mm
                        cand_place[:2] = effective_place_target[:2] + (cand_place[:2] - effective_place_target[:2]) * scale
                    eff_dxyz = cand_place - cur_place
                    diag["requested_dxyz_mm"] = np.round(eff_dxyz * 1000.0, 2).tolist()
                    if step_mm < eff_tol_mm:
                        diag["applied"] = False
                        diag["applied_dxyz_mm"] = [0.0, 0.0, 0.0]
                        diag["stop_reason"] = f"step_below_tol_{eff_tol_mm}mm"
                        sess.servo_events.append(diag)
                        break
                    diag["applied"] = True
                    diag["applied_dxyz_mm"] = np.round(eff_dxyz * 1000.0, 2).tolist()
                    sess.servo_events.append(diag)
                    cur_place = cand_place
                    q_pre_place = _pre_place_pose(cur_place, sess.measured_deg)
                    sess.move_to(
                        f"pre_place_trim_i{v_iter}",
                        q_pre_place,
                        max_speed_deg_s=8.0 if is_adaptive_v2 else 10.0,
                        hold_s=0.35 if is_adaptive_v2 else 0.25,
                        grip_contact_latch=True,
                    )
                    q_place_seed = q_pre_place
                    last_trim_applied = True
                    if is_adaptive_v2 and pp_state is not None and pp_state.stopped_e1 and pp_state.stopped_e2:
                        break

                # Adaptive v2: ALWAYS verify piece position after the last applied trim!
                if is_adaptive_v2 and last_trim_applied and pp_state is not None:
                    v_snaps, v_held, v_ref, v_833, v_ov = _observe_pre_place(
                        "pre_place_verify_final",
                        settle_s=0.35,
                    )
                    _, v_diag = solve_pre_place_xy_correction_adaptive(
                        cam_cal,
                        held_pinch_fk=v_held,
                        place_ref_fk=v_ref,
                        place_xyz=effective_place_target,
                        det_833_base=v_833,
                        det_ov_pink=v_ov,
                        state=pp_state,
                        age_833_ms=v_snaps.get("innomaker_833", {}).get("age_ms"),
                        age_ov_ms=v_snaps.get("logitech_overhead", {}).get("age_ms"),
                        verify_only=True,
                    )
                    v_diag["post_last_trim_verify"] = True
                    v_diag["applied"] = False
                    sess.servo_events.append(v_diag)

            p_place_dn = cur_place.copy()
            p_place_dn[2] = cur_place[2] + (0.002 if is_adaptive_v2 else 0.003)
            q_place_dn, _ = solve_pinch_ik_adaptive_pitch(
                kin,
                p_place_dn,
                gripper_pct=0.0,
                seed_deg=q_place_seed,
                preferred_pitch_deg=place_pitch_deg,
                fallback_pitches_deg=(16.0, 22.0, 28.0),
                pinch_ref_grip_pct=place_pinch_ref_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )
            sess.move_to(
                "lower_to_place",
                q_place_dn,
                max_speed_deg_s=7.0 if is_adaptive_v2 else 11.0,
                hold_s=0.65 if is_adaptive_v2 else 0.35,
                grip_contact_latch=True,
            )

            # Log pre-open joint/FK/visual state (side tilt, support height, wrist cam) directly
            # before jaw opening so descent vs release effects stay cleanly separable!
            fk_pre_open = kin.fk(sess.measured_deg[:5].tolist() + [place_pinch_ref_pct])
            fk_pre_open_des = kin.fk(q_place_dn[:5] + [place_pinch_ref_pct])
            mid_po = 0.5 * (np.asarray(fk_pre_open["fixed_tip_xyz_m"]) + np.asarray(fk_pre_open["moving_tip_xyz_m"]))
            mid_po_des = 0.5 * (np.asarray(fk_pre_open_des["fixed_tip_xyz_m"]) + np.asarray(fk_pre_open_des["moving_tip_xyz_m"]))
            pre_open_telemetry = {
                "grip_pct": round(float(sess.measured_deg[5]), 2),
                "fk_lag_xyz_mm": np.round((mid_po - mid_po_des) * 1000.0, 2).tolist(),
                "pitch_des_deg": round(float(q_place_dn[1] + q_place_dn[2] + q_place_dn[3]), 2),
                "pitch_meas_deg": round(float(sess.measured_deg[1] + sess.measured_deg[2] + sess.measured_deg[3]), 2),
                "visible_833_base": False,
                "pre_open_833_tilt_deg": None,
                "pre_open_z_base_above_board_mm": None,
                "wrist_cam_captured": False,
            }
            if cam_cal is not None and sess.record_cameras:
                po_snaps = sess.snapshot_live(
                    cams=("innomaker_833", "innomaker_312"),
                    min_host_s=time.monotonic() - 0.15,
                    wait_timeout_s=0.15,
                )
                if "innomaker_312" in po_snaps:
                    cv2.imwrite(str(out_dir / "pre_open_innomaker_312.jpg"), po_snaps["innomaker_312"]["image"])
                    pre_open_telemetry["wrist_cam_captured"] = True
                    pre_open_telemetry["wrist_cam_age_ms"] = po_snaps["innomaker_312"].get("age_ms")
                if "innomaker_833" in po_snaps and "innomaker_833" in cam_cal.projections:
                    cv2.imwrite(str(out_dir / "pre_open_innomaker_833.jpg"), po_snaps["innomaker_833"]["image"])
                    pred_po_uv = cam_cal.project("innomaker_833", [mid_po[0], mid_po[1], cam_cal.board_top_z_m + 0.004])
                    det_po = detect_held_pawn_base_adaptive(
                        po_snaps["innomaker_833"]["image"],
                        "innomaker_833",
                        cam_cal,
                        roi_center=(float(pred_po_uv[0]), float(pred_po_uv[1])),
                        bg_bgr=bg_by_cam.get("innomaker_833"),
                        roi_radius_px=125,
                        piece_color=active_piece_color,
                    )
                    if det_po is not None:
                        zb = float(cam_cal.board_top_z_m + 0.004)
                        for _ in range(5):
                            uvz = cam_cal.project("innomaker_833", [mid_po[0], mid_po[1], zb])
                            Jz = cam_cal.jacobian_px_per_m("innomaker_833", [mid_po[0], mid_po[1], zb])
                            if abs(float(Jz[1, 2])) < 1e-6:
                                break
                            zb += (float(det_po["v"]) - float(uvz[1])) / float(Jz[1, 2])
                        pre_open_telemetry["visible_833_base"] = True
                        pre_open_telemetry["pre_open_833_base_uv"] = [round(float(det_po["u"]), 1), round(float(det_po["v"]), 1)]
                        pre_open_telemetry["pre_open_833_tilt_deg"] = det_po.get("tilt_deg")
                        pre_open_telemetry["pre_open_z_base_above_board_mm"] = round((zb - cam_cal.board_top_z_m) * 1000.0, 2)
                        pre_open_telemetry["side_cam_age_ms"] = po_snaps["innomaker_833"].get("age_ms")

            q_rel = q_place_dn[:5] + [max(active_open_grip_pct, 26.0)]
            sess.move_to(
                "release_open",
                q_rel,
                max_speed_deg_s=10.0 if is_adaptive_v2 else 14.0,
                max_gripper_speed_pct_s=10.0 if is_adaptive_v2 else 18.0,
                hold_s=0.45 if is_adaptive_v2 else 0.40,
                grip_contact_latch=False,
            )

            if is_adaptive_v2:
                # Pitch-matched vertical initial lift (+30 mm at place_pitch_deg) clears tall
                # pieces (rooks/knights/bishops) straight up before tilting wrist for retreat!
                p_retreat_vert = cur_place.copy()
                p_retreat_vert[2] = cur_place[2] + max(0.032, active_pre_grasp_clearance_m * 0.72)
                q_retreat_vert, _ = solve_pinch_ik_adaptive_pitch(
                    kin,
                    p_retreat_vert,
                    gripper_pct=max(active_open_grip_pct, 26.0),
                    seed_deg=q_rel,
                    preferred_pitch_deg=place_pitch_deg,
                    fallback_pitches_deg=(16.0, 22.0, 28.0),
                    pinch_ref_grip_pct=place_pinch_ref_pct,
                    route=sess._route,
                    start_deg=sess.start_deg,
                    max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
                )
                sess.move_to("retreat_vertical", q_retreat_vert, max_speed_deg_s=12.0, hold_s=0.15)

            p_retreat = cur_place.copy()
            p_retreat[2] = cur_place[2] + max(0.070, active_pre_grasp_clearance_m + 0.025)
            q_retreat, _ = solve_pinch_ik_adaptive_pitch(
                kin,
                p_retreat,
                gripper_pct=max(active_open_grip_pct, 26.0),
                seed_deg=q_place_hi,
                preferred_pitch_deg=26.0,
                fallback_pitches_deg=(32.0, 20.0),
                pinch_ref_grip_pct=place_pinch_ref_pct,
                route=sess._route,
                start_deg=sess.start_deg,
                max_excursion_deg=sess.body_excursion_limit_deg - 4.0,
            )
            sess.move_to("retreat_up", q_retreat, max_speed_deg_s=18.0, hold_s=0.30)

        sess.move_to("unfold_return", q_unfold, max_speed_deg_s=24.0, hold_s=0.30)
        sess.move_to("park_rest", q_park, max_speed_deg_s=22.0, hold_s=0.50, fade_out_ff=True)
        sess.align_park_hold(q_park, hold_s=PARK_ALIGN_HOLD_S)

    receipt = dict(sess.receipt or {})
    receipt["grasp_succeeded"] = grasp_succeeded
    receipt["attempts"] = attempts_log
    receipt["pre_place_controller_mode"] = mode_key
    receipt["between_run_bias_comp_mm"] = np.round(bias_comp_xy * 1000.0, 3).tolist()
    receipt["pre_open_telemetry"] = pre_open_telemetry
    receipt["final_pick_xyz_m"] = cur_pick.tolist()
    receipt["place_xyz_m"] = place_xyz.tolist()
    receipt["effective_place_target_m"] = effective_place_target.tolist()
    receipt["final_place_xyz_m"] = cur_place.tolist()
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
