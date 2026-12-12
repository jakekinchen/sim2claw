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

from .action_harness.contracts import sha256_file, sha256_of
from .action_harness.workcell_loader import (
    load_and_verify_workcell,
    verify_world_bundle_dir,
)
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
from .robot_bench import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MASS_PROFILE_INNOMAKER,
    DEFAULT_SYSID_V2_MODEL,
    RobotKinematics,
    SysIDv2Feedforward,
    Waypoint,
    _ensure_camera_helper_env,
    _orient_camera_frame,
    build_timeline_contact_sheet,
    compile_trajectory,
    execute_plan,
    extract_frame_nearest_host_s,
    load_calibration,
    preview_plan,
    raw_to_units,
)
from .sync_capture import Capture
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from .sync_session import exclusive_session

LIVE_CAMERA_HELPER = ROOT / "runs/bin/so101-live-camera-recorder"
MAIN_REPO_CAMERA_HELPER = Path("/Users/kelly/Developer/sim2claw/runs/bin/so101-live-camera-recorder")
DEFAULT_BENCH_CAM_CAL = ROOT / "runs/sync-button/calibration/bench_cameras_v1.json"


def ensure_live_camera_helper_env() -> str:
    """Prefer the compiled live-snapshot helper when present; otherwise use default helper."""
    env_val = os.environ.get("SO101_CAMERA_HELPER", "").strip()
    if env_val and Path(env_val).exists():
        return env_val
    for cand in (LIVE_CAMERA_HELPER, MAIN_REPO_CAMERA_HELPER):
        if cand.exists():
            os.environ["SO101_CAMERA_HELPER"] = str(cand)
            return str(cand)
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


def intersect_ray_with_plane(
    P: np.ndarray,
    uv: Sequence[float],
    plane_abc: Sequence[float],
    *,
    height_above_plane_m: float = 0.0,
) -> np.ndarray:
    """Intersect pixel ray (u, v) from camera P with 3D plane z = a*x + b*y + c + h."""
    u, v = float(uv[0]), float(uv[1])
    a, b, c = float(plane_abc[0]), float(plane_abc[1]), float(plane_abc[2]) + float(height_above_plane_m)
    r0 = P[0] - u * P[2]
    r1 = P[1] - v * P[2]
    A = np.array(
        [
            [r0[0], r0[1], r0[2]],
            [r1[0], r1[1], r1[2]],
            [a, b, -1.0],
        ],
        dtype=np.float64,
    )
    rhs = np.array([-r0[3], -r1[3], -c], dtype=np.float64)
    return np.linalg.solve(A, rhs).astype(np.float64)


def project_points_pinhole(
    K: np.ndarray,
    dist_coeffs: Sequence[float] | np.ndarray,
    rvec: Sequence[float] | np.ndarray,
    tvec: Sequence[float] | np.ndarray,
    xyz_m: np.ndarray,
) -> np.ndarray:
    """Project N×3 (or 3,) world points using zero-skew Brown-Conrady pinhole parameters."""
    arr = np.asarray(xyz_m, dtype=np.float64)
    single = arr.ndim == 1
    pts = arr.reshape(1, 3) if single else arr.reshape(-1, 3)
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_arr = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
    rv = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tv = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    uv, _ = cv2.projectPoints(pts, rv, tv, K_arr, dist_arr)
    uv = uv.reshape(-1, 2)
    return uv[0] if single else uv


def intersect_pinhole_ray_with_plane(
    K: np.ndarray,
    dist_coeffs: Sequence[float] | np.ndarray,
    rvec: Sequence[float] | np.ndarray,
    tvec: Sequence[float] | np.ndarray,
    uv: Sequence[float],
    plane_abc: Sequence[float],
    *,
    height_above_plane_m: float = 0.0,
) -> np.ndarray:
    """Intersect undistorted pinhole ray (u, v) with 3D plane z = a*x + b*y + c + h."""
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_arr = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    tv = np.asarray(tvec, dtype=np.float64).reshape(3)
    pt_n = cv2.undistortPoints(
        np.array([[[float(uv[0]), float(uv[1])]]], dtype=np.float64), K_arr, dist_arr
    ).reshape(2)
    ray_cam = np.array([float(pt_n[0]), float(pt_n[1]), 1.0], dtype=np.float64)
    cam_c = -(R.T @ tv)
    ray_w = R.T @ ray_cam
    a, b, c = float(plane_abc[0]), float(plane_abc[1]), float(plane_abc[2]) + float(height_above_plane_m)
    denom = float(ray_w[2] - a * ray_w[0] - b * ray_w[1])
    if abs(denom) < 1e-12:
        raise ValueError("Camera ray is parallel to board plane.")
    s = (a * float(cam_c[0]) + b * float(cam_c[1]) + c - float(cam_c[2])) / denom
    return (cam_c + s * ray_w).astype(np.float64)


def fit_zero_skew_pinhole_projection(
    xyz_m: np.ndarray,
    uv_px: np.ndarray,
    *,
    image_size: tuple[int, int] = (1920, 1080),
    f_prior: float = 1380.0,
    use_radial_distortion: bool = True,
    huber_px: float = 3.0,
    reg_f: float = 0.002,
    reg_pp: float = 0.05,
    reg_k1: float = 5.0,
    reg_k2: float = 10.0,
) -> dict[str, Any]:
    """Fit a physically constrained zero-skew (K[0,1] == 0, fx == fy) Brown-Conrady pinhole camera.

    Eliminates the ill-conditioned skew/principal-point overfitting produced by unconstrained
    11-DOF linear DLT on small elevated calibration boxes.
    """
    from scipy.optimize import least_squares

    X = np.asarray(xyz_m, dtype=np.float64).reshape(-1, 3)
    U = np.asarray(uv_px, dtype=np.float64).reshape(-1, 2)
    if len(X) < 6:
        raise ValueError(f"Need at least 6 3D-2D correspondences for zero-skew pinhole fit, got {len(X)}")
    w_img, h_img = float(image_size[0]), float(image_size[1])
    K0 = np.array([[f_prior, 0.0, 0.5 * w_img], [0.0, f_prior, 0.5 * h_img], [0.0, 0.0, 1.0]], dtype=np.float64)
    ok, rvec0, tvec0 = cv2.solvePnP(X, U, K0, np.zeros(5, dtype=np.float64), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("Initial solvePnP failed for zero-skew pinhole fit.")

    if use_radial_distortion:
        p0 = np.array([f_prior, 0.5 * w_img, 0.5 * h_img, 0.0, 0.0, *rvec0.reshape(3), *tvec0.reshape(3)], dtype=np.float64)
        lb = np.array([950.0, 0.5 * w_img - 110.0, 0.5 * h_img - 110.0, -0.5, -0.5, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
        ub = np.array([1900.0, 0.5 * w_img + 110.0, 0.5 * h_img + 110.0, 0.5, 0.5, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])
    else:
        p0 = np.array([f_prior, 0.5 * w_img, 0.5 * h_img, *rvec0.reshape(3), *tvec0.reshape(3)], dtype=np.float64)
        lb = np.array([950.0, 0.5 * w_img - 110.0, 0.5 * h_img - 110.0, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
        ub = np.array([1900.0, 0.5 * w_img + 110.0, 0.5 * h_img + 110.0, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])

    def _unpack(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f, cx, cy = float(p[0]), float(p[1]), float(p[2])
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        if use_radial_distortion:
            dist = np.array([float(p[3]), float(p[4]), 0.0, 0.0, 0.0], dtype=np.float64)
            rv = p[5:8].copy()
            tv = p[8:11].copy()
        else:
            dist = np.zeros(5, dtype=np.float64)
            rv = p[3:6].copy()
            tv = p[6:9].copy()
        return K, dist, rv, tv

    def _residuals(p: np.ndarray) -> np.ndarray:
        K, dist, rv, tv = _unpack(p)
        pred = project_points_pinhole(K, dist, rv, tv, X)
        r_px = (pred - U).reshape(-1)
        reg = [
            reg_f * (float(p[0]) - f_prior),
            reg_pp * (float(p[1]) - 0.5 * w_img),
            reg_pp * (float(p[2]) - 0.5 * h_img),
        ]
        if use_radial_distortion:
            reg.extend([reg_k1 * float(p[3]), reg_k2 * float(p[4])])
        return np.concatenate([r_px, np.asarray(reg, dtype=np.float64)])

    sol = least_squares(_residuals, p0, bounds=(lb, ub), loss="soft_l1", f_scale=float(huber_px))
    K_fit, dist_fit, rvec_fit, tvec_fit = _unpack(sol.x)
    R_fit, _ = cv2.Rodrigues(rvec_fit.reshape(3, 1))
    P_lin = K_fit @ np.hstack([R_fit, tvec_fit.reshape(3, 1)])
    cam_c = -(R_fit.T @ tvec_fit)
    errs = np.linalg.norm(project_points_pinhole(K_fit, dist_fit, rvec_fit, tvec_fit, X) - U, axis=1)
    return {
        "model": "zero_skew_brown_conrady_pinhole",
        "K": K_fit,
        "dist_coeffs": dist_fit,
        "rvec": rvec_fit,
        "tvec": tvec_fit,
        "P_linear": P_lin,
        "skew": float(K_fit[0, 1]),
        "camera_center_m": cam_c,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "reproj_rmse_px": float(np.sqrt(np.mean(errs ** 2))),
        "reproj_max_px": float(np.max(errs)),
        "per_point_err_px": [round(float(e), 2) for e in errs],
    }


def fit_board_plane_abc(xyz_board_m: np.ndarray) -> tuple[float, float, float]:
    """Fit 3D board plane z = a*x + b*y + c from >=3 board-surface 3D points."""
    pts = np.asarray(xyz_board_m, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        raise ValueError(f"Need at least 3 points to fit board plane, got {len(pts)}")
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    return (float(coef[0]), float(coef[1]), float(coef[2]))


@dataclass
class BenchCameraCalibration:
    """Persisted multi-camera calibration for the physical SO-101 workcell.

    Supports both legacy ``sim2claw.bench_cameras.v1`` (linear ``P_3x4``) and upgraded
    ``sim2claw.bench_cameras.v2`` (zero-skew Brown-Conrady pinhole ``K, dist_coeffs, rvec, tvec``
    plus optional 3D tilted ``board_plane_abc = (a, b, c)`` and held-out board-plane error).
    """

    projections: dict[str, np.ndarray]
    board_top_z_m: float
    reproj_rmse_px: dict[str, float]
    loo_3d_rmse_mm: float
    calibrated_utc: str = ""
    bundle_path: str | None = None
    num_points: int = 0
    notes: str = ""
    source_path: str | None = None
    pinhole_models: dict[str, dict[str, Any]] = field(default_factory=dict)
    board_plane_abc: tuple[float, float, float] | None = None
    held_out_board_rmse_mm: float | None = None
    source_calibration_sha256: str | None = None
    schema: str = "sim2claw.bench_cameras.v1"

    def board_z_at_xy(self, x_m: float, y_m: float) -> float:
        if self.board_plane_abc is not None:
            a, b, c = self.board_plane_abc
            return float(a * float(x_m) + b * float(y_m) + c)
        return float(self.board_top_z_m)

    def has_zero_skew_pinhole(self, cam: str) -> bool:
        m = self.pinhole_models.get(cam)
        if not m:
            return False
        K = np.asarray(m["K"], dtype=np.float64).reshape(3, 3)
        return abs(float(K[0, 1])) < 1e-9

    def project(self, cam: str, xyz_m: Sequence[float]) -> np.ndarray:
        m = self.pinhole_models.get(cam)
        if m is not None:
            return project_points_pinhole(
                np.asarray(m["K"], dtype=np.float64),
                np.asarray(m["dist_coeffs"], dtype=np.float64),
                np.asarray(m["rvec"], dtype=np.float64),
                np.asarray(m["tvec"], dtype=np.float64),
                np.asarray(xyz_m, dtype=np.float64),
            )
        return project_points(self.projections[cam], np.asarray(xyz_m, dtype=np.float64))

    def jacobian_px_per_m(self, cam: str, xyz_m: Sequence[float]) -> np.ndarray:
        if cam in self.pinhole_models:
            x0 = np.asarray(xyz_m, dtype=np.float64).reshape(3)
            eps = 1e-4
            J = np.zeros((2, 3), dtype=np.float64)
            for axis in range(3):
                dp = np.zeros(3, dtype=np.float64)
                dp[axis] = eps
                J[:, axis] = (self.project(cam, x0 + dp) - self.project(cam, x0 - dp)) / (2.0 * eps)
            return J
        return projection_jacobian_xyz(self.projections[cam], xyz_m)

    def triangulate(
        self,
        uv_overhead: Sequence[float],
        uv_833: Sequence[float],
    ) -> tuple[np.ndarray, float]:
        xyz, rms_px = triangulate_two_views(
            self.projections["logitech_overhead"],
            uv_overhead,
            self.projections["innomaker_833"],
            uv_833,
        )
        if "logitech_overhead" in self.pinhole_models or "innomaker_833" in self.pinhole_models:
            obs = np.array(
                [float(uv_overhead[0]), float(uv_overhead[1]), float(uv_833[0]), float(uv_833[1])],
                dtype=np.float64,
            )
            for _ in range(8):
                pred = np.concatenate(
                    [self.project("logitech_overhead", xyz), self.project("innomaker_833", xyz)]
                )
                res = pred - obs
                J = np.vstack(
                    [
                        self.jacobian_px_per_m("logitech_overhead", xyz),
                        self.jacobian_px_per_m("innomaker_833", xyz),
                    ]
                )
                H = J.T @ J + 1e-9 * np.eye(3)
                try:
                    step = -np.linalg.solve(H, J.T @ res)
                except np.linalg.LinAlgError:
                    break
                xyz = xyz + step
                if float(np.linalg.norm(step)) < 1e-7:
                    break
            pred = np.concatenate(
                [self.project("logitech_overhead", xyz), self.project("innomaker_833", xyz)]
            )
            e1 = float(np.linalg.norm(pred[:2] - obs[:2]))
            e2 = float(np.linalg.norm(pred[2:] - obs[2:]))
            rms_px = math.sqrt(0.5 * (e1 * e1 + e2 * e2))
        return xyz, rms_px

    def intersect_board(
        self,
        cam: str,
        uv: Sequence[float],
        *,
        height_above_board_m: float = 0.0,
    ) -> np.ndarray:
        plane_abc = self.board_plane_abc or (0.0, 0.0, float(self.board_top_z_m))
        m = self.pinhole_models.get(cam)
        if m is not None:
            return intersect_pinhole_ray_with_plane(
                np.asarray(m["K"], dtype=np.float64),
                np.asarray(m["dist_coeffs"], dtype=np.float64),
                np.asarray(m["rvec"], dtype=np.float64),
                np.asarray(m["tvec"], dtype=np.float64),
                uv,
                plane_abc,
                height_above_plane_m=float(height_above_board_m),
            )
        if self.board_plane_abc is not None:
            return intersect_ray_with_plane(
                self.projections[cam],
                uv,
                plane_abc,
                height_above_plane_m=float(height_above_board_m),
            )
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
            "schema": "sim2claw.bench_cameras.v2" if (self.pinhole_models or self.board_plane_abc is not None) else self.schema,
            "calibrated_utc": self.calibrated_utc,
            "bundle_path": self.bundle_path,
            "num_points": self.num_points,
            "board_top_z_m": float(self.board_top_z_m),
            "loo_3d_rmse_mm": float(self.loo_3d_rmse_mm),
            "reproj_rmse_px": {k: float(v) for k, v in self.reproj_rmse_px.items()},
            "projections": {k: v.tolist() for k, v in self.projections.items()},
            "notes": self.notes,
        }
        if self.pinhole_models:
            pm_out: dict[str, Any] = {}
            for cam, m in self.pinhole_models.items():
                K = np.asarray(m["K"], dtype=np.float64).reshape(3, 3)
                pm_out[cam] = {
                    "model": str(m.get("model", "zero_skew_brown_conrady_pinhole")),
                    "K": K.tolist(),
                    "skew": float(K[0, 1]),
                    "dist_coeffs": [float(v) for v in np.asarray(m["dist_coeffs"]).reshape(-1)],
                    "rvec": [float(v) for v in np.asarray(m["rvec"]).reshape(3)],
                    "tvec": [float(v) for v in np.asarray(m["tvec"]).reshape(3)],
                    "reproj_rmse_px": None if m.get("reproj_rmse_px") is None else float(m["reproj_rmse_px"]),
                    "image_size": list(m.get("image_size", [1920, 1080])),
                }
            payload["pinhole_models"] = pm_out
        if self.board_plane_abc is not None:
            payload["board_plane_abc"] = [float(v) for v in self.board_plane_abc]
        if self.held_out_board_rmse_mm is not None:
            payload["held_out_board_rmse_mm"] = float(self.held_out_board_rmse_mm)
        if self.source_calibration_sha256 is not None:
            payload["source_calibration_sha256"] = str(self.source_calibration_sha256)
        return payload

    def save(self, path: Path = DEFAULT_BENCH_CAM_CAL) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_BENCH_CAM_CAL) -> "BenchCameraCalibration":
        resolved = Path(path).resolve()
        data = json.loads(resolved.read_text(encoding="utf-8"))
        pm_raw = data.get("pinhole_models") or {}
        pinhole_models: dict[str, dict[str, Any]] = {}
        for cam, m in pm_raw.items():
            K = np.asarray(m["K"], dtype=np.float64).reshape(3, 3)
            if abs(float(K[0, 1])) > 1e-9:
                raise ValueError(
                    f"Camera {cam!r} pinhole model violates zero-skew invariant: K[0,1]={K[0,1]}"
                )
            pinhole_models[str(cam)] = {
                "model": str(m.get("model", "zero_skew_brown_conrady_pinhole")),
                "K": K,
                "dist_coeffs": np.asarray(m["dist_coeffs"], dtype=np.float64).reshape(-1),
                "rvec": np.asarray(m["rvec"], dtype=np.float64).reshape(3),
                "tvec": np.asarray(m["tvec"], dtype=np.float64).reshape(3),
                "reproj_rmse_px": m.get("reproj_rmse_px"),
                "image_size": list(m.get("image_size", [1920, 1080])),
            }
        plane_raw = data.get("board_plane_abc")
        board_plane_abc = (
            (float(plane_raw[0]), float(plane_raw[1]), float(plane_raw[2]))
            if plane_raw is not None
            else None
        )
        return cls(
            projections={k: np.asarray(v, dtype=np.float64) for k, v in data["projections"].items()},
            board_top_z_m=float(data["board_top_z_m"]),
            reproj_rmse_px={k: float(v) for k, v in data["reproj_rmse_px"].items()},
            loo_3d_rmse_mm=float(data["loo_3d_rmse_mm"]),
            calibrated_utc=str(data.get("calibrated_utc", "")),
            bundle_path=data.get("bundle_path"),
            num_points=int(data.get("num_points", 0)),
            notes=str(data.get("notes", "")),
            source_path=str(resolved),
            pinhole_models=pinhole_models,
            board_plane_abc=board_plane_abc,
            held_out_board_rmse_mm=(
                None if data.get("held_out_board_rmse_mm") is None else float(data["held_out_board_rmse_mm"])
            ),
            source_calibration_sha256=data.get("source_calibration_sha256"),
            schema=str(data.get("schema", "sim2claw.bench_cameras.v1")),
        )


def build_board_grounded_zero_skew_calibration(
    base_cal: BenchCameraCalibration,
    *,
    cam: str = "logitech_overhead",
    train_xyz_m: np.ndarray,
    train_uv_px: np.ndarray,
    held_out_xyz_m: np.ndarray | None = None,
    held_out_uv_px: np.ndarray | None = None,
    board_plane_abc: tuple[float, float, float] | None = None,
    image_size: tuple[int, int] = (1920, 1080),
    f_prior: float = 1380.0,
    use_radial_distortion: bool = True,
    save_path: Path | None = None,
) -> BenchCameraCalibration:
    """Create a new zero-skew Brown-Conrady calibration grounded to board-level correspondences.

    Never mutates ``base_cal`` or its on-disk source file; binds ``source_calibration_sha256``
    and computes empirical out-of-sample ``held_out_board_rmse_mm`` when held-out correspondences
    are supplied.
    """
    fit = fit_zero_skew_pinhole_projection(
        train_xyz_m,
        train_uv_px,
        image_size=image_size,
        f_prior=f_prior,
        use_radial_distortion=use_radial_distortion,
    )
    if abs(float(fit["skew"])) > 1e-9:
        raise ValueError(f"Zero-skew invariant violated: skew={fit['skew']}")
    new_projs = {k: np.asarray(v, dtype=np.float64).copy() for k, v in base_cal.projections.items()}
    new_projs[cam] = np.asarray(fit["P_linear"], dtype=np.float64).copy()
    new_reproj = dict(base_cal.reproj_rmse_px)
    new_reproj[cam] = float(fit["reproj_rmse_px"])
    new_pm = {k: dict(v) for k, v in base_cal.pinhole_models.items()}
    new_pm[cam] = {
        "model": fit["model"],
        "K": fit["K"],
        "dist_coeffs": fit["dist_coeffs"],
        "rvec": fit["rvec"],
        "tvec": fit["tvec"],
        "reproj_rmse_px": fit["reproj_rmse_px"],
        "image_size": list(fit["image_size"]),
    }

    src_sha = (
        sha256_file(Path(base_cal.source_path))
        if base_cal.source_path and Path(base_cal.source_path).is_file()
        else sha256_of(base_cal.to_dict())
    )
    plane = board_plane_abc if board_plane_abc is not None else base_cal.board_plane_abc

    held_rmse_mm: float | None = None
    if held_out_xyz_m is not None and held_out_uv_px is not None and len(held_out_xyz_m) > 0:
        Xh = np.asarray(held_out_xyz_m, dtype=np.float64).reshape(-1, 3)
        Uh = np.asarray(held_out_uv_px, dtype=np.float64).reshape(-1, 2)
        errs_mm: list[float] = []
        for xyz_i, uv_i in zip(Xh, Uh, strict=True):
            est = intersect_pinhole_ray_with_plane(
                fit["K"],
                fit["dist_coeffs"],
                fit["rvec"],
                fit["tvec"],
                uv_i,
                (0.0, 0.0, float(xyz_i[2])),
                height_above_plane_m=0.0,
            )
            errs_mm.append(float(np.linalg.norm(est[:2] - xyz_i[:2]) * 1000.0))
        held_rmse_mm = float(math.sqrt(float(np.mean(np.square(errs_mm)))))

    cal_v2 = BenchCameraCalibration(
        projections=new_projs,
        board_top_z_m=float(base_cal.board_top_z_m if plane is None else plane[2]),
        reproj_rmse_px=new_reproj,
        loo_3d_rmse_mm=float(held_rmse_mm if held_rmse_mm is not None else base_cal.loo_3d_rmse_mm),
        calibrated_utc=datetime.now(UTC).isoformat(),
        bundle_path=base_cal.bundle_path,
        num_points=int(len(train_xyz_m)),
        notes=(
            f"Zero-skew Brown-Conrady pinhole ({cam}, skew=0.0, n_train={len(train_xyz_m)}, "
            f"reproj_rmse={fit['reproj_rmse_px']:.2f}px, held_out_board_rmse_mm={held_rmse_mm})"
        ),
        source_path=None if save_path is None else str(Path(save_path).resolve()),
        pinhole_models=new_pm,
        board_plane_abc=plane,
        held_out_board_rmse_mm=held_rmse_mm,
        source_calibration_sha256=src_sha,
        schema="sim2claw.bench_cameras.v2",
    )
    if save_path is not None:
        cal_v2.save(save_path)
    return cal_v2


# --- Visual landmark detectors (pink jaw tips + epipolar-matched board pawns) ---


def detect_pink_jaw_centroid(
    img_bgr: np.ndarray,
    cam: str,
    *,
    roi_center: tuple[float, float] | None = None,
    roi_radius_px: int = 240,
    min_area: int = 60,
    bg_bgr: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Detect the pink rubber jaw-tip landmark in an oriented camera frame.

    Supports both warm tungsten desk lighting and cool natural daylight on
    ``logitech_overhead``, optional background subtraction on both views, and
    returns an explicit ``observed_feature_kind`` (``fixed_tip`` when overhead
    sees only the fixed jaw tip with open jaws vs ``open_midpoint`` when both
    tips are observed).
    """
    b = img_bgr[:, :, 0].astype(np.float32)
    g = img_bgr[:, :, 1].astype(np.float32)
    r = img_bgr[:, :, 2].astype(np.float32)

    bg_fg_mask: np.ndarray | None = None
    if bg_bgr is not None and bg_bgr.shape == img_bgr.shape:
        diff = np.max(np.abs(img_bgr.astype(np.int16) - bg_bgr.astype(np.int16)), axis=2)
        bg_fg_mask = (diff > 18).astype(np.uint8) * 255

    roi_circle_mask: np.ndarray | None = None
    if roi_center is not None:
        cx, cy = int(round(roi_center[0])), int(round(roi_center[1]))
        roi_circle_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
        cv2.circle(roi_circle_mask, (cx, cy), int(roi_radius_px), 255, -1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _extract_blobs(raw_mask: np.ndarray, *, max_area: int) -> list[dict[str, Any]]:
        mask = raw_mask
        if bg_fg_mask is not None:
            mask = cv2.bitwise_and(mask, bg_fg_mask)
        if roi_circle_mask is not None:
            mask = cv2.bitwise_and(mask, roi_circle_mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        found: list[dict[str, Any]] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            ys, xs = np.where(labels == i)
            tip_v = float(ys.max())
            tip_u = float(xs[ys >= ys.max() - 4].mean())
            found.append(
                {
                    "area": area,
                    "cx": float(centroids[i][0]),
                    "cy": float(centroids[i][1]),
                    "tip_u": tip_u,
                    "tip_v": tip_v,
                    "bbox": [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])],
                }
            )
        return found

    lighting_branch = "generic"
    if cam == "innomaker_833":
        lighting_branch = "neutral_833"
        mask = ((r - g > 14.0) & (r - b > 3.0) & (r > 52.0)).astype(np.uint8) * 255
        # Exclude far-left robot base rubber block (u < 650) and bottom desk (v > 720)
        mask[:, :650] = 0
        mask[720:, :] = 0
        mask[:140, :] = 0
        blobs = _extract_blobs(mask, max_area=25000)
    elif cam == "logitech_overhead":
        # Branch 1 (warm tungsten desk lamp / synthetic markers): crisp crimson rubber sleeve,
        # zero false positives on warm-lit arm housing.
        warm_mask = (
            (r > 84.0) & (g < 52.0) & (r > 3.0 * (g + 3.0)) & (b >= g - 18.0)
        ).astype(np.uint8) * 255
        if roi_center is None:
            warm_mask[:, :580] = 0
            warm_mask[:, 1060:] = 0
            warm_mask[:120, :] = 0
            warm_mask[500:, :] = 0
        # Compact area cap (<= 3500 px) prevents huge warm/daylight arm-housing reflections.
        blobs = _extract_blobs(warm_mask, max_area=3500)
        lighting_branch = "warm_crimson"
        if not blobs:
            # Branch 2 (cool/bright natural daylight): pink rubber sleeve shifts to higher G/B
            # (~140, 74, 66-72) while maintaining strong R-G (> 36), R-B (> 24), and B >= G - 16
            # (rejecting warm orange wood squares where B << G and neutral gray scale).
            day_mask = (
                (r > 95.0)
                & ((r - g) > 36.0)
                & (r > 1.50 * (g + 4.0))
                & (b >= g - 16.0)
                & ((r - b) > 24.0)
                & (g < 120.0)
            ).astype(np.uint8) * 255
            if roi_center is None:
                day_mask[:, :580] = 0
                day_mask[:, 1060:] = 0
                day_mask[:120, :] = 0
                day_mask[500:, :] = 0
            blobs = _extract_blobs(day_mask, max_area=3500)
            lighting_branch = "daylight_pink"
    else:
        mask = ((r - g > 16.0) & (r - b > 4.0) & (r > 55.0)).astype(np.uint8) * 255
        blobs = _extract_blobs(mask, max_area=25000)

    if not blobs:
        return None

    # Sort by closeness to roi_center if provided, else largest area
    if roi_center is not None:
        blobs.sort(key=lambda d: math.hypot(d["cx"] - roi_center[0], d["cy"] - roi_center[1]))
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
            if (
                b2["area"] >= primary["area"] * 0.25
                and math.hypot(b2["cx"] - primary["cx"], b2["cy"] - primary["cy"]) <= 185.0
            ):
                pair.append(b2)
                break

    if cam in ("innomaker_833", "logitech_overhead"):
        u_mid = float(np.mean([d["tip_u"] for d in pair]))
        v_mid = float(np.mean([d["tip_v"] for d in pair]))
    else:
        u_mid = float(np.mean([d["cx"] for d in pair]))
        v_mid = float(np.mean([d["cy"] for d in pair]))

    total_area = int(sum(d["area"] for d in pair))
    if len(pair) >= 2:
        feature_kind = "open_midpoint"
    elif cam == "logitech_overhead":
        feature_kind = "fixed_tip"
    else:
        feature_kind = "single_tip"
    # Overhead sees a single compact pink tip (~220-750 px); side-833 sees two larger tips (~900-4500 px).
    area_norm = 450.0 if cam == "logitech_overhead" else 900.0
    confidence = round(float(min(1.0, total_area / area_norm)), 4)

    return {
        "u": u_mid,
        "v": v_mid,
        "num_blobs": len(pair),
        "total_area": total_area,
        "observed_feature_kind": feature_kind,
        "confidence": confidence,
        "lighting_branch": lighting_branch,
        "blobs": pair,
    }


def detect_dark_pawns_epipolar(
    img_overhead: np.ndarray,
    img_833_upright: np.ndarray,
    cal: BenchCameraCalibration,
    *,
    pawn_height_m: float = 0.034,
    grasp_height_above_board_m: float = 0.008,
) -> list[dict[str, Any]]:
    """Detect standing dark wooden chess pawns on the board and localize them in 3D via epipolar stereo."""
    # Step 1: Find dark compact pawn candidates on the chessboard in logitech_overhead
    gray_ov = cv2.cvtColor(img_overhead, cv2.COLOR_BGR2GRAY)
    hsv_ov = cv2.cvtColor(img_overhead, cv2.COLOR_BGR2HSV)
    # Dark brown/black wooden pawns have very low V relative to light & dark board squares
    dark = ((gray_ov < 48) & (hsv_ov[:, :, 2] < 65)).astype(np.uint8) * 255
    # Restrict to reachable chessboard workspace x in [-0.065, 0.085], y in [0.560, 0.745]
    corners_3d = np.array(
        [
            [-0.065, 0.745, cal.board_top_z_m],
            [0.085, 0.745, cal.board_top_z_m],
            [0.085, 0.560, cal.board_top_z_m],
            [-0.065, 0.560, cal.board_top_z_m],
        ]
    )
    poly_ov = np.round(cal.project("logitech_overhead", corners_3d)).astype(np.int32)
    ws_mask = np.zeros_like(dark)
    cv2.fillConvexPoly(ws_mask, poly_ov, 255)
    dark = cv2.bitwise_and(dark, ws_mask)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # Taller vertical close bridges glossy daylight specular highlights across the pawn neck.
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 17)))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(dark)
    gray_833 = cv2.cvtColor(img_833_upright, cv2.COLOR_BGR2GRAY)

    candidates: list[dict[str, Any]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h, _ = stats[i]
        if area < 450 or area > 9000 or w > 120 or h > 145 or h < 30:
            continue
        ys, xs = np.where(labels == i)
        v_bot = float(ys.max())
        u_bot = float(xs[ys >= v_bot - 6].mean())
        uv_ov_base = np.array([u_bot, v_bot], dtype=np.float64)
        # Zero-parallax vertical pawn axis intersection: blob centroid (cx, cy) corresponds to
        # pawn mid-height (~0.5 * pawn_height_m above board_top_z_m); projecting the resulting
        # vertical axis at grasp_height_above_board_m eliminates overhead Z-ray parallax bias.
        uv_ov_cent = np.array([float(centroids[i][0]), float(centroids[i][1])], dtype=np.float64)
        xyz_mid = cal.intersect_board(
            "logitech_overhead", uv_ov_cent, height_above_board_m=0.5 * float(pawn_height_m)
        )
        xyz_waist = np.array(
            [xyz_mid[0], xyz_mid[1], cal.board_top_z_m + grasp_height_above_board_m],
            dtype=np.float64,
        )
        uv_ov_waist = cal.project("logitech_overhead", xyz_waist)

        # Project expected 833 silhouette column around xyz_waist (head top to base)
        uv833_top = cal.project("innomaker_833", [xyz_waist[0], xyz_waist[1], cal.board_top_z_m + pawn_height_m])
        uv833_bot = cal.project("innomaker_833", [xyz_waist[0], xyz_waist[1], cal.board_top_z_m])
        u_pred = float(0.5 * (uv833_top[0] + uv833_bot[0]))
        v_top_pred = float(min(uv833_top[1], uv833_bot[1]))
        v_bot_pred = float(max(uv833_top[1], uv833_bot[1]))

        # Verify standing dark pawn silhouette exists in 833 inside ±45 px horizontal search band
        u0 = max(0, int(u_pred - 45))
        u1 = min(gray_833.shape[1], int(u_pred + 45))
        v0 = max(0, int(v_top_pred - 25))
        v1 = min(gray_833.shape[0], int(v_bot_pred + 15))
        patch = gray_833[v0:v1, u0:u1]
        if patch.size == 0:
            continue
        dark833 = (patch < 52).astype(np.uint8)
        dark_px = int(np.sum(dark833))
        if dark_px < 400:
            continue

        # Refine 833 body center u and require standing vertical height (>= 45 px; rejects flat buttons/shadows)
        ys8, xs8 = np.where(dark833 > 0)
        v_top_meas = float(ys8.min() + v0)
        v_bot_meas = float(ys8.max() + v0)
        h_833 = float(v_bot_meas - v_top_meas)
        if h_833 < 45.0:
            continue
        mid_band = (ys8 >= ys8.min() + 18) & (ys8 <= ys8.max() - 10)
        u_833_meas = float((xs8[mid_band].mean() if np.any(mid_band) else xs8.mean()) + u0)
        v_833_waist = float(v_bot_meas - 0.30 * h_833)

        # Triangulate refined 3D waist center using BOTH overhead waist and 833 waist
        xyz_tri, reproj_px = cal.triangulate(uv_ov_waist, [u_833_meas, v_833_waist])
        # Anchor grasp Z strictly relative to calibrated board_top_z_m for reliable clearance.
        # When side-833 has overlapping pawn silhouettes or high reprojection error (> 10 px),
        # fall back to calibrated overhead base-to-waist projection (eliminates multi-mm stereo pull).
        if reproj_px > 10.0:
            xyz_grasp = np.array(
                [xyz_waist[0], xyz_waist[1], cal.board_top_z_m + grasp_height_above_board_m],
                dtype=np.float64,
            )
            source = "overhead_base_to_waist"
            confidence = round(float(np.clip(0.82 - max(0.0, reproj_px - 10.0) * 0.01, 0.55, 0.85)), 4)
        else:
            xyz_grasp = np.array(
                [xyz_tri[0], xyz_tri[1], cal.board_top_z_m + grasp_height_above_board_m],
                dtype=np.float64,
            )
            source = "stereo_triangulated"
            confidence = round(float(np.clip(1.0 - reproj_px / 20.0, 0.45, 0.98)), 4)

        candidates.append(
            {
                "uv_overhead": [round(float(uv_ov_waist[0]), 1), round(float(uv_ov_waist[1]), 1)],
                "uv_overhead_base": [round(float(uv_ov_base[0]), 1), round(float(uv_ov_base[1]), 1)],
                "uv_overhead_waist": [round(float(uv_ov_waist[0]), 1), round(float(uv_ov_waist[1]), 1)],
                "uv_833_pred": [round(u_pred, 1), round(v_833_waist, 1)],
                "uv_833_meas": [round(u_833_meas, 1), round(v_833_waist, 1)],
                "xyz_grasp_m": [round(float(v), 5) for v in xyz_grasp],
                "xyz_waist_m": [round(float(v), 5) for v in xyz_waist],
                "xyz_tri_m": [round(float(v), 5) for v in xyz_tri],
                "reproj_px": round(float(reproj_px), 2),
                "source": source,
                "confidence": confidence,
                "area_ov": area,
                "height_px_ov": int(h),
                "height_px_833": round(h_833, 1),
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
    align_jaw_to_board_y: bool = False,
) -> list[float]:
    """Solve IK so the closed-jaw pinch midpoint (at pinch_ref_grip_pct) hits target_pinch_m.

    When ``align_jaw_to_board_y=True``, ``wrist_roll_deg`` is solved automatically so the
    jaw opening axis ``jaw_open_axis`` lies squarely along board ``-Y`` (0.0 deg XY twist),
    eliminating diagonal lateral-wedge grasp disturbances caused by a fixed wrist roll across
    different ``shoulder_pan`` angles.
    """
    target = np.asarray(target_pinch_m, dtype=np.float64).reshape(3)
    rad = math.radians(pitch_deg)
    axis = np.array([0.02, -math.sin(rad), -math.cos(rad)], dtype=np.float64)
    axis /= np.linalg.norm(axis)

    jaw_t = target.copy()
    q_cur = list(seed_deg)
    roll_cur = (
        float(np.clip(seed_deg[4], -45.0, 45.0))
        if align_jaw_to_board_y
        else float(wrist_roll_deg)
    )
    max_iters = 8 if align_jaw_to_board_y else 6
    for _ in range(max_iters):
        sol = kin.solve_ik(
            jaw_t,
            approach_axis=axis,
            seed_deg=q_cur,
            wrist_roll_deg=roll_cur,
            gripper_pct=gripper_pct,
        )
        q_sol = list(sol["q_deg"])
        fk_pinch = kin.fk(q_sol[:5] + [pinch_ref_grip_pct])
        pinch_mid = 0.5 * (
            np.asarray(fk_pinch["fixed_tip_xyz_m"], dtype=np.float64)
            + np.asarray(fk_pinch["moving_tip_xyz_m"], dtype=np.float64)
        )
        err = target - pinch_mid
        twist_deg = 0.0
        if align_jaw_to_board_y:
            op_xy = np.asarray(fk_pinch["jaw_open_axis"][:2], dtype=np.float64)
            if float(np.linalg.norm(op_xy)) > 1e-6:
                twist_deg = math.degrees(math.atan2(float(op_xy[0]), -float(op_xy[1])))
                roll_cur = float(np.clip(roll_cur - twist_deg, -45.0, 45.0))
        jaw_t = jaw_t + err
        q_cur = q_sol[:5] + [float(gripper_pct)]
        if float(np.linalg.norm(err)) < 1e-4 and (not align_jaw_to_board_y or abs(twist_deg) < 0.25):
            break
    return q_cur


# Calibrated jaw-frame wrist-camera Jacobian d([d_perp_m, d_open_m]) / d([err_u_px, err_v_px])
# empirically cross-validated against phase7 pure-XY servo holds ([[+0.1325, -0.0295], [+0.0155, +0.1106]] mm/px)
# and Run2 4-pawn single-frame planar geometry ([[+0.1082, +0.0078], [-0.0224, +0.1583]] mm/px).
DEFAULT_WRIST_JAW_JACOBIAN_M_PER_PX = np.array(
    [[0.000122, -0.000010], [-0.000004, 0.000125]], dtype=np.float64
)

# Physically anchored innomaker_312 pixel geometry (never derived through biased overhead SoM==FK):
# - Physical jaw closing gap center directly measured between touching/latched pink pads on T1 (9.02%)
#   and Phase8 (8.96%): rel = (+6.2, +180.4) and (+3.2, +185.0) -> (+5.0, +183.0) px.
# - Dead-center close-up pawn waist pocket at descend_hold (0 mm, jet-black gray < 26 core relative to
#   unoccluded pre_grasp fixed jaw): T1 (+84.9, +140.0), Phase8 (+41.5, +137.7) -> (+55.0, +145.0) px.
# - Measured constant-80-deg-pitch 42-43 mm descent pixel shift (V2-Run1 (-216.1, +90.1),
#   18:06 a1 (-212.5, +87.8)) -> (-214.3, +89.0) px.
# - Implied constant-pitch +44 mm hover setpoint: (+46.3, +164.2) - (-214.3, +89.0) = (+260.6, +75.2) px,
#   independently cross-checked to 0.02 mm against overhead metrology on 18:06 a1 (+12.11 vs +12.09 mm).
DEFAULT_WRIST_PHYSICAL_PINCH_GAP_REL_UV: tuple[float, float] = (5.0, 183.0)
DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV: tuple[float, float] = (55.0, 145.0)
DEFAULT_WRIST_CONSTANT_PITCH_DESCENT_SHIFT_UV: tuple[float, float] = (-214.3, 89.0)
DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV: tuple[float, float] = (260.6, 75.2)


def compute_jaw_frame_wrist_jacobian(
    jaw_open_axis_xy: Sequence[float],
    j_jaw_m_per_px: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    """Rotate the jaw-frame wrist IBVS Jacobian into world XY for the current jaw orientation.

    In the jaw frame, ``e_open = unit(jaw_open_axis_xy)`` points along the moving-jaw opening
    direction (``[0, -1]`` when squared to board Y) and ``e_perp = [-e_open_y, e_open_x]`` points
    perpendicular to the jaws (``[+1, 0]`` when squared). Because the wrist camera rotates rigidly
    with ``wrist_roll``, rotating ``J_jaw`` by ``[e_perp, e_open]`` keeps pixel-to-world trims
    accurate at any ``wrist_roll`` or ``shoulder_pan`` angle.
    """
    op = np.asarray(jaw_open_axis_xy, dtype=np.float64).reshape(2)
    op_norm = float(np.linalg.norm(op))
    if op_norm < 1e-6:
        e_op = np.array([0.0, -1.0], dtype=np.float64)
    else:
        e_op = op / op_norm
    e_perp = np.array([-e_op[1], e_op[0]], dtype=np.float64)
    R_jaw_to_world = np.column_stack([e_perp, e_op])
    J_jaw = (
        DEFAULT_WRIST_JAW_JACOBIAN_M_PER_PX
        if j_jaw_m_per_px is None
        else np.asarray(j_jaw_m_per_px, dtype=np.float64).reshape(2, 2)
    )
    return R_jaw_to_world @ J_jaw


def compile_cartesian_z_waypoints(
    kin: RobotKinematics,
    p_start_m: Sequence[float],
    p_end_m: Sequence[float],
    *,
    gripper_pct: float,
    seed_deg: Sequence[float],
    pitch_deg: float = 10.0,
    wrist_roll_deg: float = -15.0,
    pinch_ref_grip_pct: float = 6.0,
    align_jaw_to_board_y: bool = False,
    n_steps: int = 8,
    max_speed_deg_s: float = 11.0,
    hold_s: float = 0.0,
    label: str = "cartesian_z",
) -> list[Waypoint]:
    """Solve a straight constant-pitch Cartesian Z path to eliminate joint-space XY bow."""
    p0 = np.asarray(p_start_m, dtype=np.float64).reshape(3)
    p1 = np.asarray(p_end_m, dtype=np.float64).reshape(3)
    steps = max(2, int(n_steps))
    wps: list[Waypoint] = []
    q_prev = list(seed_deg)
    for idx in range(1, steps + 1):
        alpha = idx / float(steps)
        p_i = (1.0 - alpha) * p0 + alpha * p1
        q_i = solve_pinch_ik(
            kin,
            p_i,
            gripper_pct=float(gripper_pct),
            seed_deg=q_prev,
            pitch_deg=float(pitch_deg),
            wrist_roll_deg=float(wrist_roll_deg),
            pinch_ref_grip_pct=float(pinch_ref_grip_pct),
            align_jaw_to_board_y=bool(align_jaw_to_board_y),
        )
        wps.append(
            Waypoint(
                label=label if idx == steps else f"{label}_s{idx}",
                target_deg=q_i,
                max_speed_deg_s=float(max_speed_deg_s),
                hold_s=float(hold_s) if idx == steps else 0.0,
            )
        )
        q_prev = q_i
    return wps


def detect_wrist_jaw_and_target(
    img_bgr: np.ndarray,
    *,
    camera_id: str = "innomaker_312",
    observed_monotonic_s: float = 0.0,
    dwell_elapsed_s: float = 0.0,
    min_jaw_area_px: int = 1500,
    min_target_area_px: int = 8000,
    max_target_area_px: int = 155000,
    expected_rel_uv: tuple[float, float] | None = None,
) -> "WristFeatureObservation":
    """Detect visible pink jaw tip(s) and dark target centroid directly in wrist-cam pixels.

    When both fixed and moving pink jaw tips are visible (e.g., ``open ≈ 18%`` at constant
    ``10°`` hover), the search ROI spans the full open dual-claw corridor
    ``v ∈ [fixed_v - 180, moving_v + 40]`` so centered targets inside the corridor are never
    clipped, while wide border/apron strips are rejected and the compact target closest to the
    capture pocket is selected.
    """
    from .action_harness.wrist_ibvs import WristFeatureObservation

    h_img, w_img = img_bgr.shape[:2]
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)

    pink = ((r > 65) & (r - g > 20) & (r - b > 6) & (b >= g - 22)).astype(np.uint8) * 255
    pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    pink = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n_p, _, st_p, c_p = cv2.connectedComponentsWithStats(pink)

    fixed_cands: list[tuple[int, float, float]] = []
    moving_cands: list[tuple[int, float, float]] = []
    for i in range(1, n_p):
        area = int(st_p[i, cv2.CC_STAT_AREA])
        if area < int(min_jaw_area_px):
            continue
        cu, cv_ = float(c_p[i][0]), float(c_p[i][1])
        if cv_ < 0.78 * h_img:
            fixed_cands.append((area, cu, cv_))
        elif cv_ <= 0.975 * h_img:
            moving_cands.append((area, cu, cv_))
    fixed_cands.sort(key=lambda item: -item[0])

    if not fixed_cands:
        return WristFeatureObservation(
            camera_id=camera_id,
            jaw_ref_uv=None,
            target_uv=None,
            jaw_area_px=0,
            target_area_px=0,
            confidence=0.0,
            observed_monotonic_s=float(observed_monotonic_s),
            dwell_elapsed_s=float(dwell_elapsed_s),
            abstention_reason="wrist_fixed_jaw_not_detected",
        )

    jaw_area, ju, jv = fixed_cands[0]
    jaw_fixed_uv = (ju, jv)
    # Moving jaw always sits in the vertical column beneath fixed jaw (|u - ju| <= 140 px);
    # allow a slightly dimmer shadow pink mask ONLY inside that narrow lower-jaw column so
    # evening/warm-lamp shading never drops the moving jaw or matches unrelated wood squares.
    moving_cands = [m for m in moving_cands if abs(m[1] - ju) <= 140.0]
    moving_cands.sort(key=lambda item: -item[0])
    if not moving_cands:
        u0_m = max(0, int(round(ju - 120.0)))
        u1_m = min(w_img, int(round(ju + 140.0)))
        v0_m = int(0.78 * h_img)
        if u1_m > u0_m and h_img > v0_m:
            sub = (
                (r[v0_m:, u0_m:u1_m] > 52)
                & ((r[v0_m:, u0_m:u1_m] - g[v0_m:, u0_m:u1_m]) > 12)
                & ((r[v0_m:, u0_m:u1_m] - b[v0_m:, u0_m:u1_m]) > 4)
                & (b[v0_m:, u0_m:u1_m] >= g[v0_m:, u0_m:u1_m] - 22)
            ).astype(np.uint8) * 255
            sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            pink_low = np.zeros_like(pink)
            pink_low[v0_m:, u0_m:u1_m] = sub
            n_m, _, st_m, c_m = cv2.connectedComponentsWithStats(pink_low)
            for i in range(1, n_m):
                area = int(st_m[i, cv2.CC_STAT_AREA])
                cu, cv_ = float(c_m[i][0]), float(c_m[i][1])
                if area >= 1200 and cv_ <= 0.975 * h_img:
                    moving_cands.append((area, cu, cv_))
            moving_cands.sort(key=lambda item: -item[0])
            if moving_cands:
                pink = np.maximum(pink, pink_low)

    jaw_moving_uv = (moving_cands[0][1], moving_cands[0][2]) if moving_cands else None

    # Jet-dark object core separates dark wooden pawns (gray < 34) from dark wood squares (~55-75).
    # Use a gentle (5,5) close rather than (11,11) so neighboring rank pawns do not bridge.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray < 34).astype(np.uint8) * 255
    dark[:, : int(0.18 * w_img)] = 0
    dark = cv2.bitwise_and(dark, cv2.bitwise_not(cv2.dilate(pink, np.ones((11, 11), np.uint8))))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # Widen search vertically across the full dual-claw corridor when both claws are visible;
    # keep lower-frame exclusion when only the fixed claw is visible (e.g., wide-open 21 deg hover
    # where the silver scale can occupy lower pixels).
    roi_mask = np.zeros_like(dark)
    u_lo = max(0, int(round(ju + 80.0)))
    if jaw_moving_uv is not None:
        u_hi = min(w_img, int(round(ju + 520.0)))
        v_lo = max(0, int(round(jv - 180.0)))
        v_hi = min(h_img, int(round(jaw_moving_uv[1] + 40.0)))
        pocket_rel = expected_rel_uv if expected_rel_uv is not None else (310.0, 20.0)
        max_dim_px = 430
    else:
        u_hi = min(w_img, int(round(ju + 480.0)))
        v_lo = max(0, int(round(jv - 260.0)))
        v_hi = min(h_img, int(round(jv + 65.0)))
        pocket_rel = expected_rel_uv if expected_rel_uv is not None else (275.0, -70.0)
        max_dim_px = 480
    roi_mask[v_lo:v_hi, u_lo:u_hi] = dark[v_lo:v_hi, u_lo:u_hi]

    ref_u = ju + float(pocket_rel[0])
    ref_v = jv + float(pocket_rel[1])

    n_d, labels_d, st_d, c_d = cv2.connectedComponentsWithStats(roi_mask)
    best_tgt: tuple[float, int, float, float] | None = None
    for i in range(1, n_d):
        area = int(st_d[i, cv2.CC_STAT_AREA])
        bx = int(st_d[i, cv2.CC_STAT_LEFT])
        by = int(st_d[i, cv2.CC_STAT_TOP])
        bw = int(st_d[i, cv2.CC_STAT_WIDTH])
        bh = int(st_d[i, cv2.CC_STAT_HEIGHT])
        if area < int(min_target_area_px) or area > int(max_target_area_px):
            continue
        # Progressive distance-transform core split separates adjacent rank pawns bridged by
        # narrow dark-square shadows BEFORE applying single-object width filters.
        comp_mask = (labels_d == i).astype(np.uint8) * 255
        valid_cores: list[tuple[int, float, float]] = []
        if bw > 310 or area > 55000:
            dt = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
            dt_max = float(dt.max())
            for frac in (0.55, 0.62, 0.68):
                thr = max(24.0, frac * dt_max)
                cores = (dt >= thr).astype(np.uint8) * 255
                nc, _, cst, cc = cv2.connectedComponentsWithStats(cores)
                vc = [
                    (int(cst[k, cv2.CC_STAT_AREA]), float(cc[k][0]), float(cc[k][1]))
                    for k in range(1, nc)
                    if int(cst[k, cv2.CC_STAT_AREA]) >= 350
                ]
                vc.sort(key=lambda item: -item[0])
                kept: list[tuple[int, float, float]] = []
                for item in vc:
                    if all(np.hypot(item[1] - k[1], item[2] - k[2]) >= 110.0 for k in kept):
                        kept.append(item)
                if len(kept) >= 2:
                    valid_cores = kept
                    break

        if len(valid_cores) >= 2:
            ys, xs = np.where(comp_mask > 0)
            dists = np.stack(
                [(xs - cu_c) ** 2 + (ys - cv_c) ** 2 for _, cu_c, cv_c in valid_cores], axis=0
            )
            owner = np.argmin(dists, axis=0)
            for k in range(len(valid_cores)):
                m_k = owner == k
                ak = int(np.sum(m_k))
                if ak < int(min_target_area_px):
                    continue
                cu, cv_ = float(xs[m_k].mean()), float(ys[m_k].mean())
                dist = float(np.hypot(cu - ref_u, cv_ - ref_v))
                if best_tgt is None or dist < best_tgt[0]:
                    best_tgt = (dist, ak, cu, cv_)
            continue

        # Reject wide dark board-border strips hugging the top edge of the ROI
        if bw > max_dim_px or bh > max_dim_px:
            continue
        if jaw_moving_uv is not None and by <= v_lo + 2 and bw >= 400 and bh <= 235:
            continue
        cu, cv_ = float(c_d[i][0]), float(c_d[i][1])
        dist = float(np.hypot(cu - ref_u, cv_ - ref_v))
        if best_tgt is None or dist < best_tgt[0]:
            best_tgt = (dist, area, cu, cv_)

    if best_tgt is None:
        return WristFeatureObservation(
            camera_id=camera_id,
            jaw_ref_uv=jaw_fixed_uv,
            jaw_fixed_uv=jaw_fixed_uv,
            jaw_moving_uv=jaw_moving_uv,
            target_uv=None,
            jaw_area_px=jaw_area,
            target_area_px=0,
            confidence=0.0,
            observed_monotonic_s=float(observed_monotonic_s),
            dwell_elapsed_s=float(dwell_elapsed_s),
            abstention_reason="wrist_target_not_detected",
        )

    _, tgt_area, tu, tv = best_tgt
    jaw_conf = min(1.0, jaw_area / 8000.0)
    tgt_conf = min(1.0, tgt_area / 12000.0)
    return WristFeatureObservation(
        camera_id=camera_id,
        jaw_ref_uv=jaw_fixed_uv,
        jaw_fixed_uv=jaw_fixed_uv,
        jaw_moving_uv=jaw_moving_uv,
        target_uv=(tu, tv),
        jaw_area_px=jaw_area,
        target_area_px=tgt_area,
        confidence=float(min(jaw_conf, tgt_conf)),
        observed_monotonic_s=float(observed_monotonic_s),
        dwell_elapsed_s=float(dwell_elapsed_s),
        abstention_reason=None,
    )


def detect_wrist_grasp_retention(
    img_bgr: np.ndarray,
    *,
    camera_id: str = "innomaker_312",
    observed_monotonic_s: float = 0.0,
    min_jaw_area_px: int = 1500,
    min_object_area_px: int = 16000,
) -> "WristGraspRetentionResult":
    """Check whether a dark grasped object is visibly retained directly between the closed jaws.

    Operates strictly on the close-up inter-jaw pinch pocket ``u ∈ [fixed_u - 150, fixed_u + 110]``,
    ``v ∈ [fixed_v + 15, moving_v - 10]`` (or ``fixed_v + 270`` if the held object occludes the
    moving pink tip), separating a genuinely held pawn from an empty jaw hovering above the board.
    """
    from .action_harness.wrist_ibvs import WristGraspRetentionResult

    h_img, w_img = img_bgr.shape[:2]
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)

    pink = ((r > 65) & (r - g > 20) & (r - b > 6) & (b >= g - 22)).astype(np.uint8) * 255
    pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    pink = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n_p, _, st_p, c_p = cv2.connectedComponentsWithStats(pink)

    fixed_cands: list[tuple[int, float, float]] = []
    moving_cands: list[tuple[int, float, float]] = []
    for i in range(1, n_p):
        area = int(st_p[i, cv2.CC_STAT_AREA])
        if area < int(min_jaw_area_px):
            continue
        cu, cv_ = float(c_p[i][0]), float(c_p[i][1])
        if cv_ < 0.78 * h_img:
            fixed_cands.append((area, cu, cv_))
        else:
            moving_cands.append((area, cu, cv_))
    fixed_cands.sort(key=lambda item: -item[0])
    moving_cands.sort(key=lambda item: -item[0])

    if not fixed_cands:
        return WristGraspRetentionResult(
            camera_id=camera_id,
            object_retained=False,
            object_area_px=0,
            min_area_px=int(min_object_area_px),
            jaw_visible=False,
            jaw_area_px=0,
            confidence=0.0,
            observed_monotonic_s=float(observed_monotonic_s),
            abstention_reason="wrist_fixed_jaw_not_detected",
        )

    jaw_area, ju, jv = fixed_cands[0]
    mv_v = moving_cands[0][2] if moving_cands else None

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray < 38).astype(np.uint8) * 255
    dark = cv2.bitwise_and(dark, cv2.bitwise_not(cv2.dilate(pink, np.ones((9, 9), np.uint8))))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    u0 = max(0, int(round(ju - 150.0)))
    u1 = min(w_img, int(round(ju + 110.0)))
    v0 = max(0, int(round(jv + 15.0)))
    v1 = min(h_img, int(round(mv_v - 10.0))) if mv_v is not None else min(h_img, int(round(jv + 270.0)))
    if u1 <= u0 or v1 <= v0:
        dark_px = 0
    else:
        dark_px = int(np.sum(dark[v0:v1, u0:u1] > 0))
    retained = bool(dark_px >= int(min_object_area_px))
    conf = min(1.0, dark_px / float(max(1, min_object_area_px * 2))) if retained else min(
        1.0, max(0.5, 1.0 - dark_px / float(max(1, min_object_area_px)))
    )
    return WristGraspRetentionResult(
        camera_id=camera_id,
        object_retained=retained,
        object_area_px=dark_px,
        min_area_px=int(min_object_area_px),
        jaw_visible=True,
        jaw_area_px=jaw_area,
        confidence=float(conf),
        observed_monotonic_s=float(observed_monotonic_s),
        abstention_reason=None,
    )


def detect_wrist_pre_close_pocket(
    img_bgr: np.ndarray,
    *,
    jaw_anchor_uv: tuple[float, float] | None = None,
    moving_jaw_anchor_uv: tuple[float, float] | None = None,
    expected_rel_uv: tuple[float, float] = DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV,
    camera_id: str = "innomaker_312",
    observed_monotonic_s: float = 0.0,
    min_jaw_area_px: int = 1500,
    min_object_area_px: int = 12000,
) -> "WristPreClosePocketObservation":
    """Verify object placement inside the close-up jaw closing pocket immediately before close.

    Reuses the unoccluded ``jaw_anchor_uv`` captured at ``pre_grasp`` (when supplied) because at
    grasp depth (``dz = 0 mm``) the target can shadow the right edge of the fixed pink pad and
    shift a fresh pink centroid by ~35-40 px. Uses a tight jet-black core threshold (``gray < 26``)
    so dark wooden chessboard squares do not bleed into the pawn silhouette, and measures both:
      1. Direct physical pinch-zone occupancy in ``u ∈ [fu - 90, fu + 90]``, ``v ∈ [fv + 125, fv + 255]``
         (centered on the measured jaw closing gap ``(+5, +183)``).
      2. Compact target centroid in ``u ∈ [fu - 160, fu + 340]``, ``v ∈ [fv - 20, min(mv - 110, fv + 360)]``
         to compute an exact post-retract XY corrective trim when misaligned.
    """
    from .action_harness.wrist_ibvs import WristPreClosePocketObservation

    h_img, w_img = img_bgr.shape[:2]
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)

    pink = ((r > 65) & (r - g > 20) & (r - b > 6) & (b >= g - 22)).astype(np.uint8) * 255
    pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    pink = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    if jaw_anchor_uv is not None:
        fu, fv = float(jaw_anchor_uv[0]), float(jaw_anchor_uv[1])
    else:
        n_p, _, st_p, c_p = cv2.connectedComponentsWithStats(pink)
        fixed_cands: list[tuple[int, float, float]] = []
        for i in range(1, n_p):
            area = int(st_p[i, cv2.CC_STAT_AREA])
            if area < int(min_jaw_area_px):
                continue
            cu, cv_ = float(c_p[i][0]), float(c_p[i][1])
            if cv_ < 0.78 * h_img:
                fixed_cands.append((area, cu, cv_))
        fixed_cands.sort(key=lambda item: -item[0])
        if not fixed_cands:
            return WristPreClosePocketObservation(
                camera_id=camera_id,
                jaw_anchor_uv=None,
                target_uv=None,
                pinch_fill_fraction=0.0,
                pinch_area_px=0,
                object_area_px=0,
                confidence=0.0,
                observed_monotonic_s=float(observed_monotonic_s),
                abstention_reason="pre_close_fixed_jaw_not_detected",
            )
        _, fu, fv = fixed_cands[0]

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray < 26).astype(np.uint8) * 255
    dark[:, : int(0.18 * w_img)] = 0
    dark = cv2.bitwise_and(dark, cv2.bitwise_not(cv2.dilate(pink, np.ones((11, 11), np.uint8))))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    pu0 = max(0, int(round(fu - 90.0)))
    pu1 = min(w_img, int(round(fu + 90.0)))
    pv0 = max(0, int(round(fv + 125.0)))
    pv1 = min(h_img, int(round(fv + 255.0)))
    pinch_patch = dark[pv0:pv1, pu0:pu1]
    pinch_area = int(np.sum(pinch_patch > 0)) if pinch_patch.size else 0
    pinch_fill = float(pinch_area / float(pinch_patch.size)) if pinch_patch.size else 0.0

    u0 = max(0, int(round(fu - 160.0)))
    u1 = min(w_img, int(round(fu + 340.0)))
    v0 = max(0, int(round(fv - 20.0)))
    v_cap = (float(moving_jaw_anchor_uv[1]) - 110.0) if moving_jaw_anchor_uv is not None else (fv + 360.0)
    v1 = min(h_img, int(round(min(v_cap, fv + 360.0))))

    roi = np.zeros_like(dark)
    if u1 > u0 and v1 > v0:
        roi[v0:v1, u0:u1] = dark[v0:v1, u0:u1]

    ref_u = fu + float(expected_rel_uv[0])
    ref_v = fv + float(expected_rel_uv[1])
    n_d, _, st_d, c_d = cv2.connectedComponentsWithStats(roi)
    best: tuple[float, int, float, float] | None = None
    for i in range(1, n_d):
        area = int(st_d[i, cv2.CC_STAT_AREA])
        if area < int(min_object_area_px):
            continue
        cu, cv_ = float(c_d[i][0]), float(c_d[i][1])
        dist = float(np.hypot(cu - ref_u, cv_ - ref_v))
        if best is None or dist < best[0]:
            best = (dist, area, cu, cv_)

    if best is None:
        return WristPreClosePocketObservation(
            camera_id=camera_id,
            jaw_anchor_uv=(fu, fv),
            target_uv=None,
            pinch_fill_fraction=pinch_fill,
            pinch_area_px=pinch_area,
            object_area_px=0,
            confidence=0.85,
            observed_monotonic_s=float(observed_monotonic_s),
            abstention_reason=None,
        )

    _, obj_area, tu, tv = best
    conf = min(1.0, obj_area / 30000.0)
    return WristPreClosePocketObservation(
        camera_id=camera_id,
        jaw_anchor_uv=(fu, fv),
        target_uv=(tu, tv),
        pinch_fill_fraction=pinch_fill,
        pinch_area_px=pinch_area,
        object_area_px=obj_area,
        confidence=float(conf),
        observed_monotonic_s=float(observed_monotonic_s),
        abstention_reason=None,
    )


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

    for phase_name in sorted(by_phase):
        rows = by_phase[phase_name]
        mid = rows[len(rows) // 2]
        fk = kin.fk(mid["measured_deg"])
        pinch_xyz = 0.5 * (
            np.asarray(fk["fixed_tip_xyz_m"], dtype=np.float64)
            + np.asarray(fk["moving_tip_xyz_m"], dtype=np.float64)
        )
        hs = float(mid["host_monotonic_s"])
        det_cam: dict[str, dict[str, Any]] = {}
        for cam in ("logitech_overhead", "innomaker_833"):
            frame, _, _ = extract_frame_nearest_host_s(bundle / cam, hs)
            if frame is None:
                continue
            frame = _orient_camera_frame(cam, frame)
            det = detect_pink_jaw_centroid(frame, cam)
            if det is not None:
                det_cam[cam] = det
                pts_3d_by_cam[cam].append(pinch_xyz)
                pts_2d_by_cam[cam].append(np.array([det["u"], det["v"]], dtype=np.float64))
                # Draw verification dot
                vis = frame.copy()
                cv2.circle(vis, (int(round(det["u"])), int(round(det["v"]))), 10, (0, 255, 0), 2)
                cv2.putText(
                    vis,
                    f"{phase_name} ({det['u']:.0f},{det['v']:.0f}) xyz={np.round(pinch_xyz*1000,1)}",
                    (20, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                )
                cv2.imwrite(str(diag_dir / f"{phase_name}_{cam}.jpg"), vis)
        if "logitech_overhead" in det_cam and "innomaker_833" in det_cam:
            shared_3d.append(pinch_xyz)
            shared_ov.append(np.array([det_cam["logitech_overhead"]["u"], det_cam["logitech_overhead"]["v"]]))
            shared_833.append(np.array([det_cam["innomaker_833"]["u"], det_cam["innomaker_833"]["v"]]))

    projections: dict[str, np.ndarray] = {}
    reproj_rmse: dict[str, float] = {}
    for cam in ("logitech_overhead", "innomaker_833"):
        fit = fit_camera_projection(np.asarray(pts_3d_by_cam[cam]), np.asarray(pts_2d_by_cam[cam]))
        projections[cam] = fit["P"]
        reproj_rmse[cam] = fit["reproj_rmse_px"]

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
    if save_path is not None:
        cal.save(save_path)
    return cal


def _estimate_board_top_z_m(
    bundle: Path,
    telem: Sequence[Mapping[str, Any]],
    P_833: np.ndarray,
) -> float:
    """Estimate physical chessboard surface Z (m) from pawn bases in an unobstructed 833 frame."""
    unfold_rows = [r for r in telem if str(r["phase"]).startswith("unfold_high")]
    ref_row = unfold_rows[len(unfold_rows) // 2] if unfold_rows else telem[0]
    frame, _, _ = extract_frame_nearest_host_s(bundle / "innomaker_833", float(ref_row["host_monotonic_s"]))
    if frame is None:
        return 0.816
    img = _orient_camera_frame("innomaker_833", frame)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Pawn bases rest cleanly on board top inside u=[1040:1240], v=[575:712]
    roi = gray[575:712, 1040:1240]
    pm = (roi < 44).astype(np.uint8)
    ys, xs = np.where(pm > 0)
    if len(ys) < 500:
        return 0.816
    v_board = float(np.percentile(ys, 98.5) + 575.0)
    # Solve P_833 projection at nominal board XY (0.005, 0.680) for Z such that proj_v == v_board
    z_est = 0.815
    for _ in range(8):
        uv = project_points(P_833, np.array([0.005, 0.680, z_est]))
        J = projection_jacobian_xyz(P_833, [0.005, 0.680, z_est])
        dv_dz = float(J[1, 2])
        if abs(dv_dz) < 1e-6:
            break
        z_est += (v_board - float(uv[1])) / dv_dz
    return float(np.clip(z_est, 0.790, 0.835))


# --- Dynamic closed-loop session with live snapshots & automatic retries -----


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
        strict_calibrated: bool = True,
        cam_cal_path: Path | None = None,
        workcell_path: Path | None = None,
        world_bundle_dir: Path | None = None,
        controller_id: str = "so101_closed_loop_pinch_v1",
        record_cameras: bool = True,
        camera_ready_timeout_s: float = 35.0,
        control_hz: float = CONTROL_HZ,
        body_excursion_limit_deg: float = 180.0,
        grip_contact_error_pct: float = 3.8,
        grip_hold_squeeze_pct: float = 2.2,
        grip_contact_settle_ticks: int = 2,
        grip_progress_epsilon_pct: float = 0.38,
        grip_contact_current_threshold: float = 14.0,
        gateway_factory: Callable[[], SO101PhysicalGateway] = make_digital_gateway,
        endpoint_fn: Callable[[], tuple[str, str]] = follower_endpoint,
        passive_fn: Callable[[str], dict[str, Any]] = read_follower_passive,
        capture_factory: Callable[..., Any] = Capture,
        exclusive_ctx: Callable[[Path], Any] = exclusive_session,
        calibration: Mapping[str, Any] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.use_sysid_v2 = bool(use_sysid_v2)
        self.sysid_model_path = Path(sysid_model_path)
        self.strict_calibrated = bool(strict_calibrated)
        self.cam_cal_path = None if cam_cal_path is None else Path(cam_cal_path)
        self.workcell_path = None if workcell_path is None else Path(workcell_path)
        self.world_bundle_dir = None if world_bundle_dir is None else Path(world_bundle_dir)
        self.controller_id = str(controller_id)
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
        self.after_passive: dict[str, Any] | None = None
        self.registration: dict[str, Any] | None = None
        self.release: dict[str, Any] | None = None
        self.receipt: dict[str, Any] | None = None
        self._sysid_model_sha256: str | None = None
        self._sysid_fallback_reason: str | None = None
        self._calibrations_provenance: dict[str, dict[str, Any]] = {}
        self._workcell_info: dict[str, Any] | None = None
        self._world_bundle_info: dict[str, Any] | None = None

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
        # Fail-closed prerequisite checks BEFORE opening any exclusive lock, camera, or serial port.
        self._ff = None
        self._sysid_model_sha256 = None
        self._sysid_fallback_reason = None
        if self.use_sysid_v2:
            if not self.sysid_model_path.is_file():
                if self.strict_calibrated:
                    raise FileNotFoundError(
                        f"SysID v2 actuator model required (use_sysid_v2=True, strict_calibrated=True) "
                        f"but missing at: {self.sysid_model_path}"
                    )
                self._sysid_fallback_reason = f"missing_model_file:{self.sysid_model_path}"
            else:
                try:
                    self._ff = SysIDv2Feedforward.from_json(self.sysid_model_path)
                    self._sysid_model_sha256 = sha256_file(self.sysid_model_path)
                except Exception as exc:
                    if self.strict_calibrated:
                        raise ValueError(
                            f"Failed to load SysID v2 actuator model at {self.sysid_model_path}: {exc}"
                        ) from exc
                    self._ff = None
                    self._sysid_fallback_reason = f"load_error:{type(exc).__name__}:{exc}"

        # Verify optional workcell description & world bundle freshness fail-closed.
        self._workcell_info = None
        self._world_bundle_info = None
        if self.workcell_path is not None:
            wc_payload, bundle_info, _ = load_and_verify_workcell(
                self.workcell_path,
                bundle_dir_override=self.world_bundle_dir,
                strict_calibrated=self.strict_calibrated,
            )
            self._workcell_info = {
                "workcell_id": str(wc_payload["workcell_id"]),
                "workcell_sha256": str(wc_payload["workcell_sha256"]),
                "path": str(self.workcell_path.resolve()),
            }
            self._world_bundle_info = {
                "world_id": str(bundle_info["world_id"]),
                "bundle_sha256": str(bundle_info["bundle_sha256"]),
                "compiled_mjb_sha256": bundle_info.get("compiled_mjb_sha256"),
                "is_stale": bool(bundle_info["is_stale"]),
            }
        elif self.world_bundle_dir is not None:
            bundle_info = verify_world_bundle_dir(self.world_bundle_dir)
            self._world_bundle_info = {
                "world_id": str(bundle_info["world_id"]),
                "bundle_sha256": str(bundle_info["bundle_sha256"]),
                "compiled_mjb_sha256": bundle_info.get("compiled_mjb_sha256"),
                "is_stale": bool(bundle_info["is_stale"]),
            }

        # Hash bench camera calibration if bound; fail closed when missing under strict_calibrated.
        if self.cam_cal_path is not None:
            if not self.cam_cal_path.is_file():
                if self.strict_calibrated:
                    raise FileNotFoundError(
                        f"Bench camera calibration file missing at: {self.cam_cal_path}"
                    )
                bench_cam_cal_info = {
                    "path": str(self.cam_cal_path),
                    "sha256": None,
                    "status": "missing",
                }
            else:
                bench_cam_cal_info = {
                    "path": str(self.cam_cal_path.resolve()),
                    "sha256": sha256_file(self.cam_cal_path),
                    "status": "verified",
                }
        else:
            bench_cam_cal_info = {
                "path": None,
                "sha256": None,
                "status": "not_bound",
            }

        if self._cal_override is not None:
            motor_cal_info = {
                "path": None,
                "sha256": sha256_of(dict(self._cal_override)),
                "status": "injected_override",
            }
        elif DEFAULT_CALIBRATION_PATH.is_file():
            motor_cal_info = {
                "path": str(DEFAULT_CALIBRATION_PATH),
                "sha256": sha256_file(DEFAULT_CALIBRATION_PATH),
                "status": "verified",
            }
        else:
            if self.strict_calibrated:
                raise FileNotFoundError(
                    f"Follower motor calibration missing at: {DEFAULT_CALIBRATION_PATH}"
                )
            motor_cal_info = {
                "path": str(DEFAULT_CALIBRATION_PATH),
                "sha256": None,
                "status": "missing",
            }

        mass_profile_info = {
            "path": str(DEFAULT_MASS_PROFILE_INNOMAKER),
            "sha256": (
                sha256_file(DEFAULT_MASS_PROFILE_INNOMAKER)
                if DEFAULT_MASS_PROFILE_INNOMAKER.is_file()
                else None
            ),
            "status": "verified" if DEFAULT_MASS_PROFILE_INNOMAKER.is_file() else "missing",
        }
        self._calibrations_provenance = {
            "motor_eeprom": motor_cal_info,
            "bench_cameras": bench_cam_cal_info,
            "mass_profile": mass_profile_info,
        }

        if self.record_cameras:
            ensure_live_camera_helper_env()
        self._excl_cm = self.exclusive_ctx(ROOT)
        self._excl_cm.__enter__()
        try:
            self.port, self.profile = self.endpoint_fn()
            self.before_passive = self.passive_fn(self.port)
            if not self.before_passive.get("all_six_torque_off", False):
                raise PhysicalGatewayError("Follower torque must be off before LiveSession.")
            cal = dict(self._cal_override) if self._cal_override is not None else load_calibration()
            self._start_deg = raw_to_units(cal, self.before_passive["raw"])
            self.kin = RobotKinematics(self.profile, calibration=cal)
            self._route = SyncRoute(self.profile)
            self._gateway = self.gateway_factory()
            self._gateway.immediate_group_enable_after_goal = True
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

            self.registration = self._gateway.arm_digital_leader(
                route=self._route, check_alive=self._check_alive
            )
            if self._ff is not None:
                self._ff.reset()
            self._measured = np.asarray(
                self.registration["loaded_settle"][-1]["position"], dtype=np.float64
            )
            self._cur_desired = self._measured.copy()
            self._lower = np.asarray(self._gateway.lower_limits, dtype=np.float64)
            self._upper = np.asarray(self._gateway.upper_limits, dtype=np.float64)
            self._telem_f = (self.out_dir / "telemetry.jsonl").open("w", encoding="utf-8")
            self._t_start = self._gateway.clock()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _validate_segment(self, q_seg: np.ndarray, label: str) -> None:
        assert self._route is not None
        # Lookahead pre-validation must verify the entire planned segment monotonically
        # without permanently ratcheting the live folded-rest departure floor before the
        # robot has physically moved off its starting pose.
        saved_min_gap = getattr(self._route, "_rest_departure_min_gap_m", None)
        try:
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
        finally:
            if hasattr(self._route, "_rest_departure_min_gap_m"):
                self._route._rest_departure_min_gap_m = saved_min_gap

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
    ) -> dict[str, Any]:
        """Validate and execute one smoothstep segment + optional hold at 20 Hz."""
        wp = Waypoint(
            label=label,
            target_deg=target_deg,
            duration_s=duration_s,
            hold_s=hold_s,
            max_speed_deg_s=max_speed_deg_s,
            max_gripper_speed_pct_s=max_gripper_speed_pct_s,
            grip_contact_latch=grip_contact_latch,
        )
        return self.move_waypoints(label, [wp], grip_contact_latch=grip_contact_latch)

    def move_waypoints(
        self,
        label: str,
        waypoints: Sequence[Waypoint],
        *,
        grip_contact_latch: bool = False,
    ) -> dict[str, Any]:
        """Validate and execute one or more chained waypoints continuously at 20 Hz."""
        assert self._gateway is not None and self._route is not None and self.kin is not None
        compiled = compile_trajectory(self._cur_desired, list(waypoints), control_hz=self.control_hz)
        q_des = compiled["q_des"]
        labels = compiled["labels"]
        self._validate_segment(q_des[1:], label)

        span_start = len(self.telemetry_rows)
        seg_grip_event: dict[str, Any] | None = None
        # Re-anchor monotonic clock after any mid-action visual processing / IK pause
        # so dynamically appended segments always pace smoothly at 20 Hz without bursting.
        now_clk = self._gateway.clock()
        if now_clk > self._t_start + self._step_k * self.dt:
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
                cmd = desired + ramp * (cmd_ff - desired)
                if in_latch:
                    cmd[5] = desired[5]
            else:
                cmd = desired.copy()

            cmd = np.clip(cmd, self._lower, self._upper)
            # Validate candidate command against the current observed folded-rest floor
            # without letting an unexecuted command prematurely ratchet _rest_departure_min_gap_m
            # ahead of the physical servos (e.g. during initial deadband breakaway).
            saved_cmd_gap = getattr(self._route, "_rest_departure_min_gap_m", None)
            try:
                try:
                    self._route.check_observation(cmd)
                except ValueError:
                    # If uncompensated desired pose is strictly SyncRoute-safe (e.g. entering folded
                    # park_rest where feedforward/lead would overshoot into housing clearance), cleanly
                    # attenuate ONLY the feedforward offset to the largest safe alpha in [0, 1] without
                    # ever relaxing SyncRoute clearance. If desired itself is unsafe, re-raise fail-closed.
                    if self._ff is None:
                        raise
                    if hasattr(self._route, "_rest_departure_min_gap_m"):
                        self._route._rest_departure_min_gap_m = saved_cmd_gap
                    self._route.check_observation(desired)
                    lo_a, hi_a = 0.0, 1.0
                    safe_cmd = desired.copy()
                    delta_ff = cmd - desired
                    for _ in range(10):
                        mid_a = 0.5 * (lo_a + hi_a)
                        cand = np.clip(desired + mid_a * delta_ff, self._lower, self._upper)
                        if hasattr(self._route, "_rest_departure_min_gap_m"):
                            self._route._rest_departure_min_gap_m = saved_cmd_gap
                        try:
                            self._route.check_observation(cand)
                            safe_cmd = cand
                            lo_a = mid_a
                        except ValueError:
                            hi_a = mid_a
                    cmd = safe_cmd
                    self.ff_route_attenuated_steps = getattr(self, "ff_route_attenuated_steps", 0) + 1
            finally:
                if hasattr(self._route, "_rest_departure_min_gap_m"):
                    self._route._rest_departure_min_gap_m = saved_cmd_gap

            elapsed = self._step_k * self.dt
            self._gateway.leader.set_target(cmd)
            sample = self._gateway.sample(elapsed)
            self._measured = np.asarray(
                sample["follower_actual_position_degrees"], dtype=np.float64
            )
            sent = np.asarray(sample["follower_command_degrees"], dtype=np.float64)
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
            ff_offset_deg = (cmd - desired).tolist() if self._ff is not None else [0.0] * 6
            row = {
                "step": self._step_k,
                "t": elapsed,
                "host_monotonic_s": host_now,
                "phase": labels[local_k],
                "desired_deg": desired.tolist(),
                "command_deg": sent.tolist(),
                "measured_deg": self._measured.tolist(),
                "desired_minus_measured_deg": (desired - self._measured).tolist(),
                "sysid_active": bool(self._ff is not None),
                "ff_offset_deg": ff_offset_deg,
                "jaw_xyz_m": fk_now["jaw_xyz_m"],
                "jaw_above_board_mm": fk_now["jaw_above_board_mm"],
                "current_raw": sample.get("available_motor_current_raw"),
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

        controller_settings: dict[str, Any] = {
            "control_hz": float(self.control_hz),
            "body_excursion_limit_deg": float(self.body_excursion_limit_deg),
            "grip_contact_error_pct": float(self.grip_contact_error_pct),
            "grip_hold_squeeze_pct": float(self.grip_hold_squeeze_pct),
            "grip_contact_settle_ticks": int(self.grip_contact_settle_ticks),
            "grip_progress_epsilon_pct": float(self.grip_progress_epsilon_pct),
            "grip_contact_current_threshold": float(self.grip_contact_current_threshold),
            "use_sysid_v2_requested": bool(self.use_sysid_v2),
            "strict_calibrated": bool(self.strict_calibrated),
        }
        if self._ff is not None:
            controller_settings["sysid_ff"] = {
                "deadband_gain": self._ff.deadband_gain,
                "vel_lead_gain": self._ff.vel_lead_gain,
                "integral_gain": self._ff.integral_gain,
                "integral_limit_deg": self._ff.integral_limit_deg,
                "integral_deadband_deg": self._ff.integral_deadband_deg,
                "max_ff_offset_deg": self._ff.max_ff_offset_deg,
            }
        controller_config_sha256 = sha256_of(
            {
                "controller_id": self.controller_id,
                "controller_settings": controller_settings,
            }
        )
        sysid_path_out = str(self.sysid_model_path) if self.use_sysid_v2 else None
        provenance_block: dict[str, Any] = {
            "use_sysid_v2_requested": bool(self.use_sysid_v2),
            "use_sysid_v2_active": bool(self._ff is not None),
            "sysid_model_path": sysid_path_out,
            "sysid_model_sha256": self._sysid_model_sha256,
            "sysid_fallback_reason": self._sysid_fallback_reason,
            "controller_id": self.controller_id,
            "controller_settings": controller_settings,
            "controller_config_sha256": controller_config_sha256,
            "calibrations": dict(self._calibrations_provenance),
            "world_bundle": self._world_bundle_info,
            "workcell": self._workcell_info,
            "gateway_schema_version": (
                None if self.registration is None else self.registration.get("schema_version")
            ),
            "gateway_shadow_gravity_lag_compensation": (
                None
                if self.registration is None
                else self.registration.get("gravity_lag_compensation")
            ),
        }

        self.receipt = {
            "schema": "sim2claw.closed_loop_run.v1",
            "proof_class": "physical_robot_bench",
            "completed_utc": datetime.now(UTC).isoformat(),
            "passed": bool(
                not self.errors
                and self.after_passive is not None
                and self.after_passive.get("all_six_torque_off", False)
                and (self.release is None or self.release.get("all_off_sampled", False))
            ),
            "errors": self.errors,
            "use_sysid_v2_requested": bool(self.use_sysid_v2),
            "use_sysid_v2_active": bool(self._ff is not None),
            "sysid_model_path": sysid_path_out,
            "sysid_model_sha256": self._sysid_model_sha256,
            "sysid_fallback_reason": self._sysid_fallback_reason,
            "controller_id": self.controller_id,
            "controller_settings": controller_settings,
            "controller_config_sha256": controller_config_sha256,
            "calibrations": dict(self._calibrations_provenance),
            "world_bundle": self._world_bundle_info,
            "workcell": self._workcell_info,
            "provenance": provenance_block,
            "before_passive": self.before_passive,
            "after_passive": self.after_passive,
            "tracking_summary": tracking_summary,
            "grip_events": self.grip_events,
            "servo_events": self.servo_events,
            "camera_bundle": self.camera_bundle_path,
            "timeline_image": timeline_path,
            "telemetry_path": str(self.out_dir / "telemetry.jsonl"),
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
    cam_cal_path: Path | None = None,
    workcell_path: Path | None = None,
    world_bundle_dir: Path | None = None,
    strict_calibrated: bool = True,
    target_uv_by_cam: Mapping[str, Sequence[float]] | None = None,
    open_grip_pct: float = 26.0,
    pre_grasp_clearance_m: float = 0.044,
    lift_clearance_m: float = 0.086,
    min_grasp_width_pct: float = 2.5,
    max_visual_servo_iters: int = 2,
    max_grasp_retries: int = 2,
    visual_servo_tol_mm: float = 2.5,
    live_session_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute closed-loop pick-and-place with live mid-action visual refinement and miss retries.

    Flow inside ONE continuous powered & 3-camera-recorded session:
    1. Unfold -> Pre-grasp above ``pick_xyz_m`` (open ``open_grip_pct``).
    2. Mid-action pre-grasp visual servo loop (up to ``max_visual_servo_iters``):
       - Snap live ``latest.jpg`` from ``innomaker_833`` + ``logitech_overhead`` mid-flight.
       - Measure actual pink jaw midpoint vs projected/measured target pixel.
       - Apply bounded ``(dx, dy)`` trim via calibrated camera Jacobian and re-center in-place!
    3. Descend smoothly -> contact-latched grasp close.
    4. Immediate encoder/latch grasp verification (``measured_grip_pct >= min_grasp_width_pct``):
       - If grasped -> lift ``lift_clearance_m`` straight up, hold cleanly, carry to ``place_xyz_m``,
         gently lower, release upright, retreat, unfold, and park!
       - If missed (empty air) -> reopen in-place, return to ``pre_grasp``, snap fresh live frames,
         apply visual re-centering trim, and retry up to ``max_grasp_retries`` times!
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(live_session_kwargs or {})

    effective_cam_cal_path: Path | None = (
        Path(cam_cal_path)
        if cam_cal_path is not None
        else (
            Path(kwargs["cam_cal_path"])
            if kwargs.get("cam_cal_path") is not None
            else (
                Path(cam_cal.source_path)
                if (cam_cal is not None and cam_cal.source_path is not None)
                else None
            )
        )
    )
    if cam_cal is None and effective_cam_cal_path is not None:
        cam_cal = BenchCameraCalibration.load(effective_cam_cal_path)
    if effective_cam_cal_path is not None:
        kwargs["cam_cal_path"] = effective_cam_cal_path
    if workcell_path is not None:
        kwargs["workcell_path"] = Path(workcell_path)
    if world_bundle_dir is not None:
        kwargs["world_bundle_dir"] = Path(world_bundle_dir)
    kwargs.setdefault("strict_calibrated", bool(strict_calibrated))

    tracked_target = np.asarray(pick_xyz_m, dtype=np.float64).reshape(3).copy()
    cur_pick = tracked_target.copy()
    place_xyz = np.asarray(place_xyz_m, dtype=np.float64).reshape(3).copy()
    q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, open_grip_pct]
    q_seed = [-25.0, -16.0, 22.0, 70.0, -15.0, open_grip_pct]

    grasp_succeeded = False
    attempts_log: list[dict[str, Any]] = []

    with LiveSession(out_dir, **kwargs) as sess:
        assert sess.kin is not None
        kin = sess.kin
        q_park = sess.start_deg[:5].tolist() + [2.0]

        # Capture unobstructed static background frames BEFORE unfolding (arm still parked!)
        bg_snaps = sess.snapshot_live(
            cams=("logitech_overhead", "innomaker_833"), wait_timeout_s=0.45
        )
        bg_by_cam = {
            c: bg_snaps[c]["image"]
            for c in ("logitech_overhead", "innomaker_833")
            if c in bg_snaps
        }

        sess.move_to("unfold_high", q_unfold, max_speed_deg_s=24.0, hold_s=0.35)

        def _pre_grasp_pose(xyz: np.ndarray, seed: Sequence[float]) -> list[float]:
            p = xyz.copy()
            p[2] = xyz[2] + pre_grasp_clearance_m
            return solve_pinch_ik(kin, p, gripper_pct=open_grip_pct, seed_deg=seed, pitch_deg=21.0)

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
            # Calibration reference point (2% closed pinch matches the fixed jaw's pink tip pixel
            # in overhead when jaws open, because the fixed jaw does not move relative to the wrist).
            fk_cal_ref = kin.fk(sess.measured_deg[:5].tolist() + [2.0])
            fixed_cal_ref_fk = 0.5 * (
                np.asarray(fk_cal_ref["fixed_tip_xyz_m"], dtype=np.float64)
                + np.asarray(fk_cal_ref["moving_tip_xyz_m"], dtype=np.float64)
            )
            fk_closed = kin.fk(sess.measured_deg[:5].tolist() + [6.0])
            closed_pinch_fk = 0.5 * (
                np.asarray(fk_closed["fixed_tip_xyz_m"], dtype=np.float64)
                + np.asarray(fk_closed["moving_tip_xyz_m"], dtype=np.float64)
            )
            # Kinematically exact closed-loop visual residual against the FIXED live world target:
            #   desired_ref_uv = desired_closed_uv(tracked_target) + (proj(ref_fk) - proj(closed_pinch_fk))
            # where ref_fk matches the actual observed feature kind (fixed_cal_ref_fk for 1-blob
            # overhead fixed jaw tip; open_mid_fk for 2-blob open midpoint).
            residuals: dict[str, list[float]] = {}
            diag: dict[str, Any] = {
                "attempt": attempt_i,
                "iter": iter_i,
                "open_mid_fk_mm": np.round(open_mid_fk * 1000.0, 1).tolist(),
                "fixed_cal_ref_fk_mm": np.round(fixed_cal_ref_fk * 1000.0, 1).tolist(),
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
                pred_open_uv = cam_cal.project(cam, open_mid_fk)
                pred_fixed_cal_uv = cam_cal.project(cam, fixed_cal_ref_fk)
                roi_uv = pred_fixed_cal_uv if cam == "logitech_overhead" else pred_open_uv
                det_jaw = detect_pink_jaw_centroid(
                    img,
                    cam,
                    roi_center=(float(roi_uv[0]), float(roi_uv[1])),
                    roi_radius_px=130 if cam == "logitech_overhead" else 170,
                    bg_bgr=bg_by_cam.get(cam),
                )
                pred_closed_uv = cam_cal.project(cam, closed_pinch_fk)
                if target_uv_by_cam and cam in target_uv_by_cam and attempt_i == 0:
                    uv_targ_grasp = np.asarray(target_uv_by_cam[cam], dtype=np.float64)
                    uv_shift_z = cam_cal.project(cam, fixed_target_above) - cam_cal.project(cam, tracked_target)
                    des_closed_uv = uv_targ_grasp + uv_shift_z
                else:
                    des_closed_uv = cam_cal.project(cam, fixed_target_above)

                if det_jaw is not None:
                    feat_kind = str(det_jaw.get("observed_feature_kind", "open_midpoint"))
                    pred_ref_uv = (
                        pred_fixed_cal_uv
                        if (cam == "logitech_overhead" and feat_kind == "fixed_tip")
                        else pred_open_uv
                    )
                    des_ref_uv = des_closed_uv + (pred_ref_uv - pred_closed_uv)
                    jaw_uv = np.array([det_jaw["u"], det_jaw["v"]], dtype=np.float64)
                    duv = des_ref_uv - jaw_uv
                    residuals[cam] = [float(duv[0]), float(duv[1])]
                    diag["cams"][cam] = {
                        "age_ms": snaps[cam]["age_ms"],
                        "observed_feature_kind": feat_kind,
                        "lighting_branch": det_jaw.get("lighting_branch"),
                        "confidence": det_jaw.get("confidence"),
                        "jaw_uv": [round(float(jaw_uv[0]), 1), round(float(jaw_uv[1]), 1)],
                        "des_ref_uv": [round(float(des_ref_uv[0]), 1), round(float(des_ref_uv[1]), 1)],
                        "des_open_uv": [round(float(des_ref_uv[0]), 1), round(float(des_ref_uv[1]), 1)],
                        "duv_px": [round(float(duv[0]), 1), round(float(duv[1]), 1)],
                    }
                    vis = img.copy()
                    cv2.circle(vis, (int(round(jaw_uv[0])), int(round(jaw_uv[1]))), 10, (0, 0, 255), 2)
                    cv2.circle(vis, (int(round(des_ref_uv[0])), int(round(des_ref_uv[1]))), 10, (0, 255, 0), 2)
                    cv2.line(
                        vis,
                        (int(round(jaw_uv[0])), int(round(jaw_uv[1]))),
                        (int(round(des_ref_uv[0])), int(round(des_ref_uv[1]))),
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

            # Descend smoothly & close gently with contact latch (slow close avoids popping tapered wood!)
            q_desc = solve_pinch_ik(
                kin, cur_pick, gripper_pct=open_grip_pct, seed_deg=q_pre, pitch_deg=10.0
            )
            q_close = q_desc[:5] + [0.0]
            sess.move_to(f"descend_a{attempt}", q_desc, max_speed_deg_s=11.0, hold_s=0.30)
            res_close = sess.move_to(
                f"grasp_close_a{attempt}",
                q_close,
                max_speed_deg_s=12.0,
                max_gripper_speed_pct_s=10.0,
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
                sess.move_to(f"retry_ascend_a{attempt}", q_pre, max_speed_deg_s=16.0, hold_s=0.15)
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
                        live_pawns = detect_dark_pawns_epipolar(
                            re_snaps["logitech_overhead"]["image"],
                            re_snaps["innomaker_833"]["image"],
                            cam_cal,
                            grasp_height_above_board_m=max(
                                0.008, float(tracked_target[2] - cam_cal.board_top_z_m)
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
                    # If the pawn barely moved, step 2 mm deeper onto the wider base skirt (bounded >= board+12 mm)
                    if not retracked or shift_mm < 3.0:
                        min_z = (cam_cal.board_top_z_m + 0.012) if cam_cal is not None else 0.821
                        cur_pick[2] = max(min_z, cur_pick[2] - 0.002)
                q_pre = _pre_grasp_pose(cur_pick, q_seed)
            else:
                sess.move_to("abort_retreat", q_pre, max_speed_deg_s=18.0, hold_s=0.25)

        if grasp_succeeded:
            # Lift straight up +86 mm, hold cleanly, carry to place_xyz, set down upright, release!
            p_lift = cur_pick.copy()
            p_lift[2] = cur_pick[2] + lift_clearance_m
            q_lift = solve_pinch_ik(kin, p_lift, gripper_pct=0.0, seed_deg=q_pre, pitch_deg=33.0)
            sess.move_to("lift_high", q_lift, max_speed_deg_s=13.0, hold_s=1.80, grip_contact_latch=True)

            p_place_hi = place_xyz.copy()
            p_place_hi[2] = max(place_xyz[2] + lift_clearance_m, p_lift[2])
            q_place_hi = solve_pinch_ik(
                kin, p_place_hi, gripper_pct=0.0, seed_deg=q_lift, pitch_deg=33.0
            )
            sess.move_to(
                "carry_to_place", q_place_hi, max_speed_deg_s=13.0, hold_s=0.45, grip_contact_latch=True
            )

            p_place_dn = place_xyz.copy()
            p_place_dn[2] = place_xyz[2] + 0.003  # gentle 3 mm cushion for upright set-down
            q_place_dn = solve_pinch_ik(
                kin, p_place_dn, gripper_pct=0.0, seed_deg=q_place_hi, pitch_deg=12.0
            )
            sess.move_to(
                "lower_to_place", q_place_dn, max_speed_deg_s=11.0, hold_s=0.35, grip_contact_latch=True
            )

            q_rel = q_place_dn[:5] + [max(open_grip_pct, 26.0)]
            sess.move_to(
                "release_open",
                q_rel,
                max_speed_deg_s=14.0,
                max_gripper_speed_pct_s=18.0,
                hold_s=0.40,
                grip_contact_latch=False,
            )

            p_retreat = place_xyz.copy()
            p_retreat[2] = place_xyz[2] + 0.070
            q_retreat = solve_pinch_ik(
                kin, p_retreat, gripper_pct=max(open_grip_pct, 26.0), seed_deg=q_place_hi, pitch_deg=26.0
            )
            sess.move_to("retreat_up", q_retreat, max_speed_deg_s=18.0, hold_s=0.30)

        sess.move_to("unfold_return", q_unfold, max_speed_deg_s=24.0, hold_s=0.30)
        sess.move_to("park_rest", q_park, max_speed_deg_s=22.0, hold_s=0.40)

    receipt = dict(sess.receipt or {})
    receipt["grasp_succeeded"] = grasp_succeeded
    receipt["attempts"] = attempts_log
    receipt["final_pick_xyz_m"] = cur_pick.tolist()
    receipt["place_xyz_m"] = place_xyz.tolist()
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
