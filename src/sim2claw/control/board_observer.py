"""Calibrated Gyroid-backed chess board observer for closed-loop SO-101 pawn transfers.

Directly reuses Gyroid's calibrated multi-pawn overhead square observer
(``gyroid.square_observation.observe_overhead_squares``) and camera registration
(``gyroid.scene_calibration.Registration``), adding:

1. Per-frame 7x7 painted inner-corner ``solvePnP`` + LM refinement (~0.55 mm RMSE,
   invariant to tripod motion) using calibrated Logitech C922 intrinsics.
2. Shadow-free dark-core ``z = 0`` pawn base rim fitting (R = 9.1 mm) on BOTH
   light and dark wooden squares with graceful fallback to Gyroid's estimate.
3. Explicit ambiguity detection, multi-frame reacquisition (>= 2 consistent
   frames within 2.5 mm), and fail-closed reporting.
4. Exact 3D ``Z = z_base_mm`` plane rectification for post-pickup in-hand pawn
   base offset measurement relative to FK pinch midpoint.
5. Optional read-only ``scene.sqlite`` WorldState fast-path when fresh, located,
   single-pawn, and non-conflicted.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from . import cameras
from .piece_profile import PieceTransferSpec

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GYROID_OPTICS_PATH = (
    Path.home() / "Library" / "Application Support" / "Gyroid" / "WorldState" / "chess-bench-optics.json"
)
DEFAULT_GYROID_WORLD_STATE_DB = (
    Path.home() / "Library" / "Application Support" / "Gyroid" / "WorldState" / "scene.sqlite"
)

BOARD_FILES = "ABCDEFGH"
BOARD_RANKS = "12345678"
DEFAULT_PITCH_MM: tuple[float, float] = (41.375, 41.0)
PAWN_BASE_RADIUS_MM = 9.1  # caliper-measured base radius (18.2 mm diameter)

# Calibrated Logitech C922 overhead intrinsics at 1920x1080 (board_calibration_v3.json)
_C922_REF_W = 1920.0
_C922_REF_H = 1080.0
_C922_FOCAL_PX = 1483.928
_C922_CX_PX = 957.355
_C922_CY_PX = 511.077
_C922_K1 = 0.0126676

# Observation quality and fail-closed thresholds
MAX_GRID_RMSE_MM = 3.5
MAX_UNCERTAINTY_MM = 5.0
MAX_OFFCENTER_UNCERTAINTY_MM = 4.0
MAX_FROM_OFFSET_HYPOT_MM = 19.0
MAX_OFFCENTER_AXIS_MM = 17.5
MAX_RIM_SHIFT_FROM_GYROID_MM = 10.0
REACQUIRE_AGREEMENT_MM = 2.5
# A valid but noisy grid can move the rim fit several mm on a stationary pawn.
# When retries are available, confirm such a first reading with another frame.
SINGLE_FRAME_GRID_RMSE_MM = 1.0
MAX_IN_HAND_OFFSET_MM = 16.0
Z_HEIGHT_UNCERTAINTY_MM = 1.5
NEIGHBOR_UNDISTURBED_MAX_SHIFT_MM = 3.0
POST_RELEASE_MAX_GRID_RMSE_MM = 1.0
POST_RELEASE_MAX_GRID_HOLDOUT_MM = 1.5
POST_RELEASE_CONSENSUS_FRAMES = 3
POST_RELEASE_REG_MAX_ATTEMPTS = 5
INSUFFICIENT_EXPOSURE = "insufficient_overhead_light_or_contrast"


def _registration_quality_issue(frame_res: Mapping[str, Any]) -> str | None:
    """Return a concise rejection reason when a valid frame has noisy board registration."""
    grid_rmse = frame_res.get("grid_rmse_mm")
    if isinstance(grid_rmse, (int, float)) and math.isfinite(float(grid_rmse)):
        if float(grid_rmse) > POST_RELEASE_MAX_GRID_RMSE_MM:
            return f"grid_rmse_mm={float(grid_rmse):.3f}>{POST_RELEASE_MAX_GRID_RMSE_MM:.3f}"
    reg_info = frame_res.get("reg_info")
    if isinstance(reg_info, Mapping):
        holdout = reg_info.get("grid_holdout_max_mm")
        if isinstance(holdout, (int, float)) and math.isfinite(float(holdout)):
            if float(holdout) > POST_RELEASE_MAX_GRID_HOLDOUT_MM:
                return f"grid_holdout_max_mm={float(holdout):.3f}>{POST_RELEASE_MAX_GRID_HOLDOUT_MM:.3f}"
    return None


@dataclass(frozen=True)
class PawnObservation:
    ok: bool
    square: str
    status: str  # "occupied" | "empty" | "ambiguous" | "occluded" | "error"
    reason: str
    df_mm: float | None  # offset from square center (+file = right)
    dr_mm: float | None  # offset from square center (+rank = away)
    uncertainty_mm: float  # 1-sigma combined uncertainty (grid + rim)
    attempts: int
    reacquired: bool
    source: str  # "gyroid_world_state" | "gyroid_overhead_direct"
    grid_rmse_mm: float | None
    foot_refined: bool
    neighbors_mm: dict[str, tuple[float, float]]  # occupied neighbor sq -> (df_mm, dr_mm)
    frame_path: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InHandOffsetMeasurement:
    ok: bool
    reason: str
    held_df_mm: float  # pawn base offset relative to target square / FK pinch (+file)
    held_dr_mm: float  # pawn base offset relative to target square / FK pinch (+rank)
    uncertainty_mm: float
    pawn_detected: bool
    clamped: bool
    frame_path: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class BoardObserver(Protocol):
    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]: ...

    def observe_pawn_for_transfer(
        self, from_sq: str, to_sq: str, *, max_attempts: int = 3, save_dir: Path | None = None
    ) -> tuple[PawnObservation, PawnObservation]: ...

    def measure_in_hand_offset(
        self,
        *,
        target_sq: str,
        fk_pinch_board_mm: tuple[float, float, float],
        z_base_mm: float,
        reference: dict[str, Any] | None = None,
        save_dir: Path | None = None,
    ) -> InHandOffsetMeasurement: ...

    def verify_post_release(
        self,
        from_sq: str,
        to_sq: str,
        *,
        center_piece: bool = False,
        before_neighbors_mm: Mapping[str, tuple[float, float]] | None = None,
        save_dir: Path | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> dict[str, Any]: ...


def ensure_gyroid_importable() -> None:
    """Add Gyroid's ``src`` directory to ``sys.path`` if not already importable."""
    try:
        import gyroid  # noqa: F401
        return
    except ImportError:
        pass
    candidates: list[Path] = []
    env_src = os.environ.get("GYROID_SRC_PATH", "").strip()
    if env_src:
        candidates.append(Path(env_src).expanduser())
    candidates.append(REPO_ROOT.parent / "Gyroid" / "src")
    candidates.append(Path.home() / "Developer" / "Gyroid" / "src")
    for cand in candidates:
        if cand.is_dir() and (cand / "gyroid").is_dir():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return


def normalize_square(square: str) -> str:
    sq = str(square).strip().upper()
    if len(sq) != 2 or sq[0] not in BOARD_FILES or sq[1] not in BOARD_RANKS:
        raise ValueError(f"Invalid chess square {square!r}; expected A1..H8")
    return sq


def square_center_mm(
    square: str,
    pitch_mm: tuple[float, float] = DEFAULT_PITCH_MM,
) -> tuple[float, float]:
    sq = normalize_square(square)
    f_idx = BOARD_FILES.index(sq[0])
    r_idx = BOARD_RANKS.index(sq[1])
    return (f_idx - 3.5) * float(pitch_mm[0]), (r_idx - 3.5) * float(pitch_mm[1])


def square_from_board_mm(
    x_mm: float,
    y_mm: float,
    pitch_mm: tuple[float, float] = DEFAULT_PITCH_MM,
) -> str | None:
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
        return None
    f_idx = math.floor(float(x_mm) / float(pitch_mm[0]) + 4.0)
    r_idx = math.floor(float(y_mm) / float(pitch_mm[1]) + 4.0)
    if 0 <= f_idx < 8 and 0 <= r_idx < 8:
        return f"{BOARD_FILES[f_idx]}{BOARD_RANKS[r_idx]}"
    return None


def adjacent_squares(square: str) -> list[str]:
    """Return all valid 8-connected neighbors of ``square`` in deterministic order."""
    sq = normalize_square(square)
    f_idx = BOARD_FILES.index(sq[0])
    r_idx = BOARD_RANKS.index(sq[1])
    out: list[str] = []
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            nf, nr = f_idx + df, r_idx + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                out.append(f"{BOARD_FILES[nf]}{BOARD_RANKS[nr]}")
    return out


def overhead_camera_intrinsics(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated Logitech C922 ``(K, dist)`` scaled cleanly to ``(width, height)``."""
    w, h = float(width), float(height)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"Invalid image dimensions {(width, height)!r}")
    if abs(w / h - 4.0 / 3.0) < 0.02:
        # 4:3 frames (e.g. 640x480) are center-cropped horizontally from 16:9.
        s = h / _C922_REF_H
        full_w = _C922_REF_W * s
        crop_left = 0.5 * (full_w - w)
        fx = _C922_FOCAL_PX * s
        fy = _C922_FOCAL_PX * s
        cx = (_C922_CX_PX + 0.5) * s - 0.5 - crop_left
        cy = (_C922_CY_PX + 0.5) * s - 0.5
    else:
        sx = w / _C922_REF_W
        sy = h / _C922_REF_H
        fx = _C922_FOCAL_PX * sx
        fy = _C922_FOCAL_PX * sy
        cx = (_C922_CX_PX + 0.5) * sx - 0.5
        cy = (_C922_CY_PX + 0.5) * sy - 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([_C922_K1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return K, dist


def plane_homography_from_pnp(
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    z_m: float = 0.0,
) -> np.ndarray:
    """Return exact undistorted board-plane (at height ``z_m``) to pixel homography ``H``."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    H = np.asarray(K, dtype=np.float64) @ np.column_stack([R[:, 0], R[:, 1], R[:, 2] * float(z_m) + t])
    if abs(float(H[2, 2])) > 1e-12:
        H = H / float(H[2, 2])
    return H


def _project_h(H: np.ndarray, pts_2d: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_2d, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    proj = hom @ np.asarray(H, dtype=np.float64).T
    w = proj[:, 2]
    safe = np.where(np.abs(w) > 1e-12, w, 1.0)
    return proj[:, :2] / safe[:, None]


def fit_board_pnp_from_frame(
    bgr: np.ndarray,
    H_px_to_board: np.ndarray,
    *,
    pitch_mm: tuple[float, float] = DEFAULT_PITCH_MM,
    K: np.ndarray | None = None,
    dist: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Refine the 7x7 painted inner corners via ``cornerSubPix`` + ``solvePnP`` + ``solvePnPRefineLM``.

    Returns dict with ``rvec``, ``tvec``, ``R``, ``cam_pos_m``, ``K``, ``dist``,
    ``H_board_to_px``, ``H_px_to_board``, ``grid_rmse_mm``, ``grid_rmse_px``, and ``n_corners``,
    or ``None`` if insufficient unambiguous corners are visible.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return None
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    if h < 64 or w < 64:
        return None
    try:
        H_seed = np.asarray(H_px_to_board, dtype=np.float64)
        if H_seed.shape != (3, 3) or not np.isfinite(H_seed).all():
            return None
        H_inv = np.linalg.inv(H_seed)
    except np.linalg.LinAlgError:
        return None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    pf_m, pr_m = float(pitch_mm[0]) / 1000.0, float(pitch_mm[1]) / 1000.0
    grid = np.mgrid[-3:4, -3:4].reshape(2, -1).T  # 49 interior corners
    xy_m = grid * np.array([pf_m, pr_m], dtype=np.float64)
    uv = _project_h(H_inv, xy_m)

    win = max(5, int(round(h / 150.0)))
    margin = win + 2
    inside = (
        np.isfinite(uv).all(axis=1)
        & (uv[:, 0] > margin)
        & (uv[:, 0] < float(w - margin - 1))
        & (uv[:, 1] > margin)
        & (uv[:, 1] < float(h - margin - 1))
    )
    if int(np.count_nonzero(inside)) < 12:
        return None

    grid_i = grid[inside]
    xy_i = xy_m[inside]
    uv_i = uv[inside]
    obs = uv_i.astype(np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(
        gray,
        obs,
        (win, win),
        (-1, -1),
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.001),
    )
    obs_f = obs[:, 0, :].astype(np.float64)
    shift_px = np.linalg.norm(obs_f - uv_i, axis=1)
    max_shift_px = max(5.0, 0.008 * float(w))

    # Check opposite light/dark checkerboard diagonal polarity & reject corners occluded by dark pawns.
    before_m = _project_h(H_seed, obs_f)
    offsets_m = np.array([[-0.007, -0.007], [0.007, -0.007], [-0.007, 0.007], [0.007, 0.007]], dtype=np.float64)
    samples_m = (before_m[:, None, :] + offsets_m[None, :, :]).reshape(-1, 2)
    s_uv = _project_h(H_inv, samples_m).reshape(-1, 4, 2)
    s_in = (
        np.isfinite(s_uv).all(axis=(1, 2))
        & (
            (s_uv[:, :, 0] >= 0.0)
            & (s_uv[:, :, 0] < float(w - 1))
            & (s_uv[:, :, 1] >= 0.0)
            & (s_uv[:, :, 1] < float(h - 1))
        ).all(axis=1)
    )
    s_uv_clip = np.clip(s_uv, 0.0, np.array([w - 1.001, h - 1.001], dtype=np.float64)).astype(np.float32)
    vals = cv2.remap(gray, s_uv_clip, None, cv2.INTER_LINEAR).astype(np.float64)
    even = (grid_i.sum(axis=1) % 2) == 0
    light = np.where(even[:, None], vals[:, [1, 2]], vals[:, [0, 3]])
    dark = np.where(even[:, None], vals[:, [0, 3]], vals[:, [1, 2]])
    visible = (
        s_in
        & ((light.min(axis=1) - dark.max(axis=1)) > 18.0)
        & (dark.min(axis=1) > 35.0)
        & (shift_px < max_shift_px)
    )
    if int(np.count_nonzero(visible)) < 10:
        return None
    kept_grid = grid_i[visible]
    if np.ptp(kept_grid, axis=0).min() < 2:
        return None

    obj_pts = np.column_stack([xy_i[visible], np.zeros(int(np.count_nonzero(visible)), dtype=np.float64)])
    img_pts = obs_f[visible]
    if K is None or dist is None:
        K_use, dist_use = overhead_camera_intrinsics(w, h)
    else:
        K_use = np.asarray(K, dtype=np.float64).reshape(3, 3)
        dist_use = np.asarray(dist, dtype=np.float64).ravel()

    try:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K_use, dist_use, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K_use, dist_use, rvec, tvec)
    except cv2.error:
        return None

    # One robust outlier rejection round for corners partially clipped by pawn heads/shadows.
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K_use, dist_use)
    err_px = np.linalg.norm(proj[:, 0, :] - img_pts, axis=1)
    med_err = float(np.median(err_px))
    keep = err_px <= max(2.0, 2.5 * med_err + 0.5)
    if int(np.count_nonzero(keep)) >= 12 and int(np.count_nonzero(keep)) < len(obj_pts):
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_pts[keep], img_pts[keep], K_use, dist_use, rvec, tvec)
            obj_pts = obj_pts[keep]
            img_pts = img_pts[keep]
            proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K_use, dist_use)
            err_px = np.linalg.norm(proj[:, 0, :] - img_pts, axis=1)
        except cv2.error:
            pass

    R, _ = cv2.Rodrigues(rvec)
    t_vec = tvec.reshape(3)
    cam_pos_m = -(R.T @ t_vec)
    if not np.isfinite(cam_pos_m).all() or float(cam_pos_m[2]) <= 0.05:
        return None

    # Exact metric board-plane RMSE via undistorted camera rays intersecting z = 0.
    undist_norm = cv2.undistortPoints(img_pts.reshape(-1, 1, 2), K_use, dist_use)[:, 0, :]
    rays_b = (R.T @ np.column_stack([undist_norm, np.ones(len(undist_norm), dtype=np.float64)]).T).T
    if np.any(np.abs(rays_b[:, 2]) < 1e-6):
        return None
    lam = -float(cam_pos_m[2]) / rays_b[:, 2]
    hit_xy_m = cam_pos_m[:2] + lam[:, None] * rays_b[:, :2]
    err_mm = np.linalg.norm(hit_xy_m - obj_pts[:, :2], axis=1) * 1000.0

    H_board_to_px = plane_homography_from_pnp(K_use, rvec, tvec, z_m=0.0)
    try:
        H_px_to_board_refined = np.linalg.inv(H_board_to_px)
    except np.linalg.LinAlgError:
        return None

    return {
        "rvec": rvec.astype(np.float64),
        "tvec": tvec.astype(np.float64),
        "R": R.astype(np.float64),
        "cam_pos_m": cam_pos_m.astype(np.float64),
        "K": K_use.astype(np.float64),
        "dist": dist_use.astype(np.float64),
        "H_board_to_px": H_board_to_px.astype(np.float64),
        "H_px_to_board": H_px_to_board_refined.astype(np.float64),
        "grid_rmse_mm": float(np.sqrt(np.mean(err_mm * err_mm))),
        "grid_rmse_px": float(np.sqrt(np.mean(err_px * err_px))),
        "grid_max_mm": float(np.max(err_mm)),
        "n_corners": int(len(obj_pts)),
    }


def _rectify_board_plane_map(
    pnp: Mapping[str, Any],
    cx_mm: float,
    cy_mm: float,
    z_mm: float,
    *,
    half_mm: float,
    step_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact distortion-compensated pixel sampling map for board plane ``Z = z_mm``."""
    xs = np.arange(cx_mm - half_mm, cx_mm + half_mm + 1e-9, step_mm, dtype=np.float64)
    ys = np.arange(cy_mm + half_mm, cy_mm - half_mm - 1e-9, -step_mm, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    pts3d = np.column_stack(
        [gx.ravel() / 1000.0, gy.ravel() / 1000.0, np.full(gx.size, float(z_mm) / 1000.0, dtype=np.float64)]
    )
    uv, _ = cv2.projectPoints(pts3d, pnp["rvec"], pnp["tvec"], pnp["K"], pnp["dist"])
    uv_map = uv[:, 0, :].reshape(gx.shape[0], gx.shape[1], 2).astype(np.float32)
    return uv_map, xs, ys


def refine_pawn_base_on_board(
    bgr: np.ndarray,
    pnp: Mapping[str, Any],
    seed_xy_mm: tuple[float, float],
    *,
    radius_mm: float = PAWN_BASE_RADIUS_MM,
    max_shift_mm: float = MAX_RIM_SHIFT_FROM_GYROID_MM,
    adaptive_contrast: bool = False,
) -> dict[str, Any] | None:
    """Refine a dark wooden pawn's ``z = 0`` circular base center on light or dark squares.

    Samples a distortion-free ``0.1 mm/px`` top-down metric patch around ``seed_xy_mm``,
    recenters onto the pitch-black pawn base core (immune to unrefined dark-square seeds
    and walnut-to-maple square borders), and runs an iterative fixed-radius (``R = 9.1 mm``)
    Huber IRLS rim fit along the camera-facing exposed base arc on ``V = max(R, G, B)``.
    """
    seed = np.array([float(seed_xy_mm[0]), float(seed_xy_mm[1])], dtype=np.float64)
    if not np.isfinite(seed).all():
        return None
    cam_pos_mm = np.asarray(pnp["cam_pos_m"], dtype=np.float64)[:2] * 1000.0
    dx_cam = float(cam_pos_mm[0] - seed[0])
    dy_cam = float(cam_pos_mm[1] - seed[1])
    top_down = math.hypot(dx_cam, dy_cam) < 18.0
    phi_cam = math.atan2(dy_cam, dx_cam) if not top_down else -0.5 * math.pi

    step_mm = 0.1
    half_mm = 26.0
    uv_map, xs, ys = _rectify_board_plane_map(
        pnp, float(seed[0]), float(seed[1]), 0.0, half_mm=half_mm, step_mm=step_mm
    )
    h_img, w_img = int(bgr.shape[0]), int(bgr.shape[1])
    if (
        float(np.min(uv_map[:, :, 0])) < 1.0
        or float(np.max(uv_map[:, :, 0])) >= float(w_img - 2)
        or float(np.min(uv_map[:, :, 1])) < 1.0
        or float(np.max(uv_map[:, :, 1])) >= float(h_img - 2)
    ):
        return None

    patch = cv2.remap(bgr, uv_map[:, :, 0], uv_map[:, :, 1], cv2.INTER_LINEAR)
    # Use HSV V = max(R, G, B) first (separates dark espresso pawns from walnut & maple with
    # zero shadow bleed). If warm AWB / reddish wood lift pushes R (= V) past 48 while true
    # luminance Y remains dark, retry the identical rim & interior checks on grayscale Y
    # with strict RGB dark-wood interior guards (V <= 72, R - B >= -6, V contrast > 15).
    v_ch = patch.max(axis=2).astype(np.float32)
    y_ch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_ch = patch[:, :, 0].astype(np.float32)
    r_ch = patch[:, :, 2].astype(np.float32)
    h_p, w_p = v_ch.shape
    x0, y0 = float(xs[0]), float(ys[0])

    def _fit_on_channel(
        ch: np.ndarray,
        channel_name: str,
        *,
        require_rgb_dark_wood: bool,
    ) -> dict[str, Any] | None:
        # Stage 0: Recenter onto the dark pawn core nearest the seed using camera-facing rim geometry.
        center = seed.copy()
        v_s = cv2.resize(ch, (0, 0), fx=0.2, fy=0.2, interpolation=cv2.INTER_AREA)  # 0.5 mm/px
        s_step = step_mm * 5.0
        sh, sw = v_s.shape
        gy_s, gx_s = np.mgrid[0:sh, 0:sw]
        bx_s = x0 + (gx_s.astype(np.float64) + 0.5) * s_step
        by_s = y0 - (gy_s.astype(np.float64) + 0.5) * s_step
        dist_seed_s = np.hypot(bx_s - float(seed[0]), by_s - float(seed[1]))
        near_v = v_s[dist_seed_s <= 14.0]
        edge_limit = 52.0
        if near_v.size > 20:
            core_level, board_level = np.percentile(near_v, [8, 85])
            # A glossy rim on a bright square can exceed 52. The fixed mask
            # then picks an internal ring, even with a good circle residual.
            # Only widen the search when a dark core and high contrast coexist.
            contrast = 0.0
            if adaptive_contrast and core_level <= 44.0:
                contrast = float(np.clip((board_level - core_level - 70.0) / 45.0, 0.0, 1.0))
            edge_limit += contrast * 24.0
            dark_thr = min(44.0 + contrast * 21.0, max(28.0, core_level + 22.0 + contrast * 10.0))
            black = ((v_s < dark_thr) & (dist_seed_s <= 18.0)).astype(np.uint8)
            black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(black)
            best_cc = 0
            best_cc_dist = 1e9
            for cid in range(1, n_cc):
                area_mm2 = float(cc_stats[cid, cv2.CC_STAT_AREA]) * (s_step * s_step)
                if area_mm2 < 65.0:
                    continue
                ys_c, xs_c = np.where(cc_labels == cid)
                # Prefer component closest to seed (or containing seed).
                d_c = float(np.min(np.hypot(bx_s[ys_c, xs_c] - seed[0], by_s[ys_c, xs_c] - seed[1])))
                if d_c < best_cc_dist:
                    best_cc_dist = d_c
                    best_cc = cid
            if best_cc > 0:
                ys_c, xs_c = np.where(cc_labels == best_cc)
                px_c = bx_s[ys_c, xs_c]
                py_c = by_s[ys_c, xs_c]
                u_cam = np.array([math.cos(phi_cam), math.sin(phi_cam)], dtype=np.float64)
                u_perp = np.array([-u_cam[1], u_cam[0]], dtype=np.float64)
                pts_c = np.column_stack([px_c, py_c])
                proj_cam = pts_c @ u_cam
                proj_perp = pts_c @ u_perp
                if top_down:
                    est_c = np.array([float(np.median(px_c)), float(np.median(py_c))], dtype=np.float64)
                else:
                    # Camera-facing extreme of black base sits at R = radius_mm ahead of true base center along u_cam.
                    front_cam = float(np.percentile(proj_cam, 98.5))
                    base_band = proj_cam >= (front_cam - 1.35 * float(radius_mm))
                    mid_perp = 0.5 * (
                        float(np.percentile(proj_perp[base_band], 5.0))
                        + float(np.percentile(proj_perp[base_band], 95.0))
                    )
                    est_c = (front_cam - float(radius_mm)) * u_cam + mid_perp * u_perp
                if float(np.linalg.norm(est_c - seed)) <= float(max_shift_mm):
                    center = est_c

        if top_down:
            thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        else:
            thetas = phi_cam + np.deg2rad(np.linspace(-95.0, 95.0, 61))
        dirs = np.column_stack([np.cos(thetas), np.sin(thetas)])
        offsets = np.linspace(-4.0, 4.0, 81)  # 0.1 mm resolution
        off_mid = offsets[4:-4]

        pts = np.empty((0, 2), dtype=np.float64)
        use = np.zeros(len(thetas), dtype=bool)
        last_px = last_py = None

        for _ in range(5):
            probes = center[None, None, :] + dirs[:, None, :] * (float(radius_mm) + offsets)[None, :, None]
            px = ((probes[:, :, 0] - x0) / step_mm).astype(np.float32)
            py = ((y0 - probes[:, :, 1]) / step_mm).astype(np.float32)
            if px.min() < 1.0 or px.max() >= float(w_p - 2) or py.min() < 1.0 or py.max() >= float(h_p - 2):
                return None
            last_px, last_py = px, py
            vals = cv2.remap(ch, px, py, cv2.INTER_LINEAR).astype(np.float64)
            smooth = cv2.GaussianBlur(vals, (11, 1), 2.0)
            grad = smooth[:, 8:] - smooth[:, :-8]
            # The inner side must be dark. Keep the separate interior validation below.
            local_in_dark = smooth[:, :-8] < edge_limit
            masked_grad = np.where(local_in_dark, grad, -1e6)
            peak = np.argmax(masked_grad, axis=1)
            gmax = masked_grad[np.arange(len(thetas)), peak]
            in_mean = vals[:, :10].mean(axis=1)
            out_mean = vals[:, -12:].mean(axis=1)
            use = (
                (gmax > 6.0)
                & (in_mean < edge_limit)
                & ((out_mean - in_mean) > 15.0)
                & (peak >= 4)
                & (peak < grad.shape[1] - 4)
            )
            if int(np.count_nonzero(use)) < 20:
                return None
            idx_grid = np.arange(grad.shape[1])[None, :]
            w_grad = np.maximum(np.where(local_in_dark, grad, 0.0), 0.0) * (np.abs(idx_grid - peak[:, None]) <= 6)
            r_off = (w_grad[use] @ off_mid) / np.maximum(w_grad[use].sum(axis=1), 1e-9)
            pts = center + dirs[use] * (float(radius_mm) + r_off[:, None])
            for _step in range(6):
                delta = pts - center
                length = np.linalg.norm(delta, axis=1)
                if float(length.min()) < 1.0:
                    return None
                err = length - float(radius_mm)
                w_r = np.sqrt(1.0 / (1.0 + (err / 0.45) ** 2))
                step_c = np.linalg.lstsq((delta / length[:, None]) * w_r[:, None], err * w_r, rcond=None)[0]
                center = center + step_c
            if float(np.linalg.norm(center - seed)) > float(max_shift_mm):
                return None

        # Verify the fitted circle interior actually contains dark pawn body (not empty wood/border).
        gx_i, gy_i = np.meshgrid(
            np.linspace(-float(radius_mm) + 1.5, float(radius_mm) - 1.5, 19),
            np.linspace(-float(radius_mm) + 1.5, float(radius_mm) - 1.5, 19),
        )
        in_r = np.hypot(gx_i, gy_i) <= (float(radius_mm) - 1.5)
        ix = ((center[0] + gx_i[in_r] - x0) / step_mm).astype(np.float32)
        iy = ((y0 - (center[1] + gy_i[in_r])) / step_mm).astype(np.float32)
        if ix.min() < 0 or ix.max() >= float(w_p - 1) or iy.min() < 0 or iy.max() >= float(h_p - 1):
            return None
        inner_ch = cv2.remap(ch, ix[:, None], iy[:, None], cv2.INTER_LINEAR).reshape(-1)
        if float(np.median(inner_ch)) > 48.0 or float(np.mean(inner_ch < 58.0)) < 0.65:
            return None
        if require_rgb_dark_wood:
            inner_v_raw = cv2.remap(v_ch, ix[:, None], iy[:, None], cv2.INTER_LINEAR).reshape(-1)
            inner_r = cv2.remap(r_ch, ix[:, None], iy[:, None], cv2.INTER_LINEAR).reshape(-1)
            inner_b = cv2.remap(b_ch, ix[:, None], iy[:, None], cv2.INTER_LINEAR).reshape(-1)
            if float(np.median(inner_v_raw)) > 72.0:
                return None
            if float(np.median(inner_r - inner_b)) < -6.0:
                return None
            if last_px is not None and last_py is not None:
                v_rays = cv2.remap(v_ch, last_px, last_py, cv2.INTER_LINEAR).astype(np.float64)
                v_contrast = v_rays[use, -12:].mean(axis=1) - v_rays[use, :10].mean(axis=1)
                if float(np.median(v_contrast)) <= 15.0:
                    return None

        resid = np.linalg.norm(pts - center, axis=1) - float(radius_mm)
        inliers = np.abs(resid) <= 0.85
        n_inliers = int(np.count_nonzero(inliers))
        if n_inliers < 20:
            return None
        # Require broad angular support across the exposed camera-facing rim (all 3 sectors >= 4,
        # or >= 2 sectors with strong support and >= 105 deg span when a neighbor occludes one edge).
        inlier_thetas = thetas[use][inliers]
        sectors = np.histogram(inlier_thetas, bins=np.linspace(float(thetas[0]), float(thetas[-1]), 4))[0]
        span_deg = float(np.rad2deg(float(inlier_thetas.max() - inlier_thetas.min()))) if len(inlier_thetas) >= 2 else 0.0
        if int(sectors.min()) < 4 and not (
            int(np.count_nonzero(sectors >= 4)) >= 2 and n_inliers >= 28 and span_deg >= 105.0
        ):
            return None

        rim_rmse_mm = float(np.sqrt(np.mean(resid[inliers] ** 2)))
        return {
            "x_mm": float(center[0]),
            "y_mm": float(center[1]),
            "rim_rmse_mm": rim_rmse_mm,
            "n_inliers": n_inliers,
            "shift_from_seed_mm": float(np.linalg.norm(center - seed)),
            "rim_channel": channel_name,
        }

    fit_v = _fit_on_channel(v_ch, "v", require_rgb_dark_wood=False)
    if fit_v is not None:
        return fit_v
    return _fit_on_channel(y_ch, "y", require_rgb_dark_wood=True)


def refine_piece_base_on_board(
    bgr: np.ndarray,
    pnp: Mapping[str, Any],
    seed_xy_mm: tuple[float, float],
    *,
    piece_spec: PieceTransferSpec | None = None,
    radius_mm: float | None = None,
    max_shift_mm: float = MAX_RIM_SHIFT_FROM_GYROID_MM,
    adaptive_contrast: bool = True,
) -> dict[str, Any] | None:
    """Refine any chess piece's ``z = 0`` circular base rim on the calibrated PnP board plane."""
    eff_r = (
        float(radius_mm)
        if radius_mm is not None
        else (float(piece_spec.base_radius_mm) if piece_spec is not None else PAWN_BASE_RADIUS_MM)
    )
    res = refine_pawn_base_on_board(
        bgr,
        pnp,
        seed_xy_mm,
        radius_mm=eff_r,
        max_shift_mm=max_shift_mm,
        adaptive_contrast=adaptive_contrast,
    )
    if res is not None and piece_spec is not None:
        res = {**res, "piece_family": piece_spec.piece_family, "base_radius_mm": round(eff_r, 3)}
    return res


def measure_in_hand_from_frames(
    inspect_bgr: np.ndarray,
    before_bgr: np.ndarray,
    pnp: Mapping[str, Any],
    *,
    target_sq: str,
    fk_pinch_board_mm: tuple[float, float, float],
    z_base_mm: float,
    pitch_mm: tuple[float, float] = DEFAULT_PITCH_MM,
    radius_mm: float = PAWN_BASE_RADIUS_MM,
    clamp_mm: float = MAX_IN_HAND_OFFSET_MM,
) -> InHandOffsetMeasurement:
    """Measure a held dark pawn's base offset on the ``Z = z_base_mm`` plane relative to FK pinch.

    Segments foreground dark pawn pixels vs red gripper bands and white robot arm in native
    image space against ``before_bgr``, projects masks onto the exact 3D ``Z = z_base_mm``
    plane via PnP, runs a matched circular disk + exposed lower-arc score, and refines the
    circle center via fixed-radius (``R = 9.1 mm``) regularized Huber IRLS.
    """
    sq = normalize_square(target_sq)
    if (
        inspect_bgr is None
        or before_bgr is None
        or inspect_bgr.shape != before_bgr.shape
        or inspect_bgr.ndim != 3
        or inspect_bgr.shape[2] != 3
    ):
        return InHandOffsetMeasurement(
            ok=False,
            reason="invalid_or_mismatched_frames",
            held_df_mm=0.0,
            held_dr_mm=0.0,
            uncertainty_mm=99.0,
            pawn_detected=False,
            clamped=False,
        )

    fk_x, fk_y, fk_z = float(fk_pinch_board_mm[0]), float(fk_pinch_board_mm[1]), float(fk_pinch_board_mm[2])
    z_b = float(z_base_mm)
    if not all(math.isfinite(v) for v in (fk_x, fk_y, fk_z, z_b)):
        return InHandOffsetMeasurement(
            ok=False,
            reason="non_finite_kinematics",
            held_df_mm=0.0,
            held_dr_mm=0.0,
            uncertainty_mm=99.0,
            pawn_detected=False,
            clamped=False,
        )

    # 1. Native image-space foreground segmentation against clear-board before_bgr.
    diff = cv2.absdiff(inspect_bgr, before_bgr)
    diff_max = diff.max(axis=2)
    bgr_f = inspect_bgr.astype(np.float32)
    ref_f = before_bgr.astype(np.float32)
    b, g, r = bgr_f[:, :, 0], bgr_f[:, :, 1], bgr_f[:, :, 2]

    hsv = cv2.cvtColor(inspect_bgr, cv2.COLOR_BGR2HSV)
    hsv_ref = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    s_f = s_ch.astype(np.float32)
    s_ref = hsv_ref[:, :, 1].astype(np.float32)
    v_f = v_ch.astype(np.float32)
    v_ref = ref_f.max(axis=2)
    gray = cv2.cvtColor(inspect_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_ref = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    changed = diff_max > 22
    # Red rubber bands on SO-101 jaw tips (crimson/magenta hue H<=3 or H>=164, high saturation;
    # excludes orange-brown walnut wood which sits around H=6..12).
    red_raw = (
        changed
        & ((h_ch <= 3) | (h_ch >= 164))
        & (s_ch >= 120)
        & (v_ch >= 45)
        & (r > 1.42 * g)
        & (r > 1.42 * b)
    ).astype(np.uint8) * 255
    k3_img = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    red_clean = cv2.morphologyEx(red_raw, cv2.MORPH_OPEN, k3_img)
    is_red_jaw = red_clean > 0

    # Distinguish soft arm shadows on warm wood (warm yellow-brown with boosted saturation)
    # from the white/gray plastic robot arm body.
    is_shadow_wood = (v_f < v_ref - 10.0) & (v_f >= 55.0) & ((g - b) >= 10.0) & (s_f > 1.12 * s_ref)
    is_white_arm = changed & (~is_red_jaw) & (~is_shadow_wood) & (v_f >= 65.0)

    # Shadow-free dark pawn core: very dark (V < 52, or glossy mahogany V < 66 outside warm arm shadows),
    # NOT red jaw, and genuinely darker than before_bgr (handles both maple and dark walnut squares).
    dark_fg = (
        ((v_f < 52.0) | ((v_f < 66.0) & ((r - b) < 28.0) & (~is_shadow_wood)))
        & (~is_red_jaw)
        & ((v_ref - v_f) > 14.0)
        & ((gray_ref - gray) > 12.0)
    )

    # 2. Project masks onto the exact horizontal plane Z = z_base_mm around FK pinch.
    step_mm = 0.2
    half_mm = 35.0
    uv_map, xs, ys = _rectify_board_plane_map(pnp, fk_x, fk_y, z_b, half_mm=half_mm, step_mm=step_mm)
    h_img, w_img = int(inspect_bgr.shape[0]), int(inspect_bgr.shape[1])
    valid_uv = (
        (uv_map[:, :, 0] >= 0.0)
        & (uv_map[:, :, 0] < float(w_img - 1))
        & (uv_map[:, :, 1] >= 0.0)
        & (uv_map[:, :, 1] < float(h_img - 1))
    )
    if float(np.mean(valid_uv)) < 0.5:
        return InHandOffsetMeasurement(
            ok=False,
            reason="roi_out_of_frame",
            held_df_mm=0.0,
            held_dr_mm=0.0,
            uncertainty_mm=99.0,
            pawn_detected=False,
            clamped=False,
        )

    rect_dark = (
        cv2.remap(dark_fg.astype(np.uint8) * 255, uv_map[:, :, 0], uv_map[:, :, 1], cv2.INTER_NEAREST) > 127
    ).astype(np.uint8) * 255
    rect_red = (
        cv2.remap(red_clean, uv_map[:, :, 0], uv_map[:, :, 1], cv2.INTER_NEAREST) > 127
    ).astype(np.uint8) * 255
    rect_white = (
        cv2.remap(is_white_arm.astype(np.uint8) * 255, uv_map[:, :, 0], uv_map[:, :, 1], cv2.INTER_NEAREST) > 127
    ).astype(np.uint8) * 255

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rect_dark = cv2.morphologyEx(rect_dark, cv2.MORPH_CLOSE, k5)
    rect_dark = cv2.morphologyEx(rect_dark, cv2.MORPH_OPEN, k5)
    rect_white = cv2.morphologyEx(rect_white, cv2.MORPH_CLOSE, k5)

    gx, gy = np.meshgrid(xs, ys)
    ddx = gx - fk_x
    ddy = gy - fk_y
    dist_fk = np.hypot(ddx, ddy)
    in_roi = dist_fk <= 30.0

    fg = (rect_dark > 0) & in_roi & valid_uv
    occ_jaw = (rect_red > 0) | (rect_white > 0)
    bg_clear = (~fg) & (~occ_jaw) & valid_uv

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_bg_edge = (
        fg
        & (cv2.dilate(bg_clear.astype(np.uint8), k3) > 0)
        & (~(cv2.dilate(occ_jaw.astype(np.uint8), k3) > 0))
    )

    cam_pos_m = np.asarray(pnp["cam_pos_m"], dtype=np.float64)
    dx_cam = float(cam_pos_m[0] * 1000.0 - fk_x)
    dy_cam = float(cam_pos_m[1] * 1000.0 - fk_y)
    top_down = math.hypot(dx_cam, dy_cam) < 18.0
    phi_cam = math.atan2(dy_cam, dx_cam) if not top_down else -0.5 * math.pi

    # 3. Matched-filter score for an R = 9.1 mm circular pawn base with exposed lower rim.
    r_mm = float(radius_mm)
    kr = int(round(13.0 / step_mm))
    ky, kx = np.mgrid[-kr : kr + 1, -kr : kr + 1]
    dx_k = kx * step_mm
    dy_k = -ky * step_mm
    rr_k = np.hypot(dx_k, dy_k)
    ang_k = np.arctan2(dy_k, dx_k)
    d_ang_k = np.arctan2(np.sin(ang_k - phi_cam), np.cos(ang_k - phi_cam))
    arc_half_deg = 180.0 if top_down else 155.0

    k_in = (rr_k <= r_mm - 0.5).astype(np.float32)
    k_in /= max(float(k_in.sum()), 1.0)
    k_arc_raw = ((np.abs(rr_k - r_mm) <= 1.0) & (np.abs(d_ang_k) <= math.radians(arc_half_deg))).astype(np.float32)
    arc_len_px = (2.0 * arc_half_deg / 360.0) * 2.0 * math.pi * r_mm / step_mm
    k_arc = k_arc_raw / max(arc_len_px, 1.0)
    k_out = (
        (rr_k >= r_mm + 0.8) & (rr_k <= r_mm + 3.0) & (np.abs(d_ang_k) <= math.radians(arc_half_deg))
    ).astype(np.float32)
    k_out /= max(float(k_out.sum()), 1.0)

    fg_f = fg.astype(np.float32)
    bg_f = bg_clear.astype(np.float32)
    edge_f = fg_bg_edge.astype(np.float32)

    fg_in = cv2.filter2D(fg_f, cv2.CV_32F, k_in, borderType=cv2.BORDER_CONSTANT)
    bg_in = cv2.filter2D(bg_f, cv2.CV_32F, k_in, borderType=cv2.BORDER_CONSTANT)
    white_in = cv2.filter2D((rect_white > 0).astype(np.float32), cv2.CV_32F, k_in, borderType=cv2.BORDER_CONSTANT)
    arc_cov = cv2.filter2D(edge_f, cv2.CV_32F, k_arc, borderType=cv2.BORDER_CONSTANT)
    bg_out = cv2.filter2D(bg_f, cv2.CV_32F, k_out, borderType=cv2.BORDER_CONSTANT)
    fg_out = cv2.filter2D(fg_f, cv2.CV_32F, k_out, borderType=cv2.BORDER_CONSTANT)

    # Allow full sideways (+/-21 mm) file search for cam-out while bounding rank (+/-8.0 mm)
    # to the physical jaw closure envelope so overhead USB cables passing behind/ahead of the
    # fixed/moving jaws can never hijack the in-hand base fit.
    in_search = (np.abs(ddx) <= 21.0) & (np.abs(ddy) <= 8.0) & (dist_fk <= 21.0)
    red_jaw_near = (rect_red > 0) & (dist_fk <= 16.0)
    if int(np.count_nonzero(red_jaw_near)) >= 40:
        dist_to_red_mm = cv2.distanceTransform((~red_jaw_near).astype(np.uint8), cv2.DIST_L2, 5) * step_mm
        in_search = in_search & (dist_to_red_mm <= (r_mm + 6.5))
    score = (
        2.6 * fg_in
        - 4.5 * bg_in
        - 2.4 * white_in
        + 4.5 * arc_cov
        + 1.2 * bg_out
        - 2.2 * fg_out
        - 0.015 * dist_fk.astype(np.float32)
    )
    valid_c = (
        in_search
        & (fg_in >= 0.14)
        & (bg_in <= 0.16)
        & (white_in <= 0.62)
        & (arc_cov >= 0.15)
        & (score >= 0.0)
    )
    if not bool(np.any(valid_c)):
        return InHandOffsetMeasurement(
            ok=False,
            reason="pawn_not_detected_in_hand",
            held_df_mm=0.0,
            held_dr_mm=0.0,
            uncertainty_mm=99.0,
            pawn_detected=False,
            clamped=False,
            diagnostics={
                "max_fg_in": round(float(fg_in[in_search].max()) if np.any(in_search) else 0.0, 3),
                "max_arc_cov": round(float(arc_cov[in_search].max()) if np.any(in_search) else 0.0, 3),
                "z_base_mm": round(z_b, 2),
            },
        )

    score_masked = np.where(valid_c, score, -1e9)
    best_idx = np.unravel_index(int(np.argmax(score_masked)), score_masked.shape)
    bx_mm = float(xs[best_idx[1]])
    by_mm = float(ys[best_idx[0]])
    best_score = float(score_masked[best_idx])

    # 4. Fixed-radius regularized Huber IRLS refinement on exposed pawn-to-board arc pixels.
    ey, ex = np.nonzero(fg_bg_edge)
    epts = np.column_stack([xs[ex], ys[ey]])
    center = np.array([bx_mm, by_mm], dtype=np.float64)
    rim_rmse_mm = 0.8
    n_arc_pts = 0
    for it in range(8):
        if len(epts) < 15:
            break
        delta = epts - center
        dist_e = np.linalg.norm(delta, axis=1)
        ang_e = np.arctan2(delta[:, 1], delta[:, 0])
        d_ang_e = np.abs(np.arctan2(np.sin(ang_e - phi_cam), np.cos(ang_e - phi_cam)))
        tol = 2.0 if it < 2 else 1.2
        near = (np.abs(dist_e - r_mm) <= tol) & (d_ang_e <= math.radians(arc_half_deg))
        if int(np.count_nonzero(near)) < 15:
            break
        pts = epts[near]
        d_sub = pts - center
        l_sub = np.linalg.norm(d_sub, axis=1)
        if float(l_sub.min()) < 1.0:
            break
        err = l_sub - r_mm
        w_r = np.sqrt(1.0 / (1.0 + (err / 0.45) ** 2))
        J = (d_sub / l_sub[:, None]) * w_r[:, None]
        rhs = err * w_r
        # Light Tikhonov damping prevents slip along chord when arc span is partial.
        step_c = np.linalg.solve(J.T @ J + 1.5 * np.eye(2, dtype=np.float64), J.T @ rhs)
        cand_c = center + step_c
        if float(np.linalg.norm(cand_c - np.array([bx_mm, by_mm]))) <= 3.0:
            center = cand_c
            n_arc_pts = int(np.count_nonzero(near))
            rim_rmse_mm = float(np.sqrt(np.mean(err * err)))

    pawn_x_mm, pawn_y_mm = float(center[0]), float(center[1])
    raw_df = pawn_x_mm - fk_x
    raw_dr = pawn_y_mm - fk_y
    lim = float(abs(clamp_mm))
    held_df = max(-lim, min(lim, raw_df))
    held_dr = max(-lim, min(lim, raw_dr))
    clamped = (abs(held_df - raw_df) > 1e-9) or (abs(held_dr - raw_dr) > 1e-9)

    grid_rmse = float(pnp.get("grid_rmse_mm", 0.8))
    horiz_dist_m = math.hypot(float(cam_pos_m[0]) - pawn_x_mm / 1000.0, float(cam_pos_m[1]) - pawn_y_mm / 1000.0)
    cam_dz_m = max(0.10, float(cam_pos_m[2]) - z_b / 1000.0)
    z_parallax_mm = Z_HEIGHT_UNCERTAINTY_MM * (horiz_dist_m / cam_dz_m)
    uncertainty_mm = float(math.hypot(grid_rmse, rim_rmse_mm + 0.35, z_parallax_mm))

    sq_cx, sq_cy = square_center_mm(sq, pitch_mm)
    return InHandOffsetMeasurement(
        ok=True,
        reason="pawn_in_hand_clamped" if clamped else "pawn_in_hand_measured",
        held_df_mm=round(held_df, 3),
        held_dr_mm=round(held_dr, 3),
        uncertainty_mm=round(uncertainty_mm, 3),
        pawn_detected=True,
        clamped=clamped,
        diagnostics={
            "target_sq": sq,
            "pawn_board_xy_mm": [round(pawn_x_mm, 3), round(pawn_y_mm, 3)],
            "rel_target_sq_mm": [round(pawn_x_mm - sq_cx, 3), round(pawn_y_mm - sq_cy, 3)],
            "coarse_rel_fk_mm": [round(bx_mm - fk_x, 3), round(by_mm - fk_y, 3)],
            "raw_held_df_mm": round(raw_df, 3),
            "raw_held_dr_mm": round(raw_dr, 3),
            "score": round(best_score, 3),
            "fg_in": round(float(fg_in[best_idx]), 3),
            "bg_in": round(float(bg_in[best_idx]), 3),
            "arc_cov": round(float(arc_cov[best_idx]), 3),
            "n_arc_pts": n_arc_pts,
            "rim_rmse_mm": round(rim_rmse_mm, 3),
            "grid_rmse_mm": round(grid_rmse, 3),
            "z_parallax_mm": round(z_parallax_mm, 3),
            "z_base_mm": round(z_b, 2),
        },
    )


def read_world_state_fast_path(
    from_sq: str,
    *,
    db_path: Path | str | None = None,
    env: str = "chess_bench",
    now: float | None = None,
    pitch_mm: tuple[float, float] = DEFAULT_PITCH_MM,
    max_uncertainty_mm: float = MAX_UNCERTAINTY_MM,
) -> PawnObservation | None:
    """Read-only optional fast-path from Gyroid's ``scene.sqlite``.

    Returns a ``PawnObservation`` ONLY when the database contains a fresh, non-conflicted,
    single-pawn ``status == "located"`` estimate on ``from_sq`` within ``max_uncertainty_mm``.
    Returns ``None`` on stale, multi-pawn, conflicted, missing, or error states so the caller
    falls through immediately to direct ``observe_overhead_squares()``.
    """
    sq = normalize_square(from_sq)
    path = Path(db_path) if db_path is not None else DEFAULT_GYROID_WORLD_STATE_DB
    if not path.is_file():
        return None
    ensure_gyroid_importable()
    try:
        from gyroid.world_state import _estimate
    except ImportError:
        return None

    now_s = time.time() if now is None else float(now)
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=0.5)
        row = con.execute("SELECT state FROM scenes WHERE env=?", (str(env),)).fetchone()
        if not row:
            return None
        state = json.loads(row[0])
    except Exception:
        return None
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass

    entities = state.get("entities")
    if not isinstance(entities, Mapping) or len(entities) != 1:
        return None

    entity_id, target = next(iter(entities.items()))
    if not isinstance(target, Mapping):
        return None
    samples = target.get("samples")
    if isinstance(samples, Mapping):
        for s in samples.values():
            if isinstance(s, Mapping) and (
                s.get("status") in {"ambiguous", "occluded"} or s.get("visibility_reason") == "identity"
            ):
                return None

    est = _estimate(dict(target), now_s)
    if est.get("status") != "located":
        return None
    expires = est.get("expires")
    if expires is None or now_s > float(expires):
        return None
    xyz = est.get("xyz_m")
    sigma_m = est.get("sigma_m")
    if not (isinstance(xyz, Sequence) and len(xyz) >= 2 and sigma_m is not None):
        return None

    x_mm, y_mm = float(xyz[0]) * 1000.0, float(xyz[1]) * 1000.0
    obs_sq = square_from_board_mm(x_mm, y_mm, pitch_mm)
    if obs_sq != sq:
        return None
    uncertainty_mm = float(sigma_m) * 1000.0
    if not math.isfinite(uncertainty_mm) or uncertainty_mm > float(max_uncertainty_mm):
        return None

    cx_mm, cy_mm = square_center_mm(sq, pitch_mm)
    df_mm = x_mm - cx_mm
    dr_mm = y_mm - cy_mm
    if math.hypot(df_mm, dr_mm) > MAX_FROM_OFFSET_HYPOT_MM:
        return None
    if max(abs(df_mm), abs(dr_mm)) > 10.0 and uncertainty_mm > MAX_OFFCENTER_UNCERTAINTY_MM:
        return None

    return PawnObservation(
        ok=True,
        square=sq,
        status="occupied",
        reason="world_state_located",
        df_mm=round(df_mm, 3),
        dr_mm=round(dr_mm, 3),
        uncertainty_mm=round(uncertainty_mm, 3),
        attempts=1,
        reacquired=False,
        source="gyroid_world_state",
        grid_rmse_mm=None,
        foot_refined=False,
        neighbors_mm={},
        frame_path=None,
        diagnostics={
            "entity": str(entity_id),
            "observed_at": est.get("observed_at"),
            "expires": expires,
            "sources": list(est.get("sources", [])),
        },
    )


def _map_gyroid_square_status(sq_info: Mapping[str, Any]) -> tuple[str, str]:
    status = str(sq_info.get("status", "unknown"))
    reason = str(sq_info.get("reason", "unknown"))
    if status == "occupied":
        return "occupied", reason
    if status == "empty":
        return "empty", reason
    r_low = reason.lower()
    if "occlu" in r_low or "obstruct" in r_low:
        return "occluded", reason
    if r_low in {"multiple_candidates", "ambiguous_candidate", "adjacent_pawn_encroachment"}:
        return "ambiguous", reason
    if r_low in {"missing_registration", "bad_registration_coverage", "bad_coverage", "missing_image", "invalid_image"}:
        return "error", reason
    return "ambiguous", reason


def _find_consistent_cluster(
    candidates: Sequence[tuple[PawnObservation, PawnObservation]],
    *,
    tol_mm: float = REACQUIRE_AGREEMENT_MM,
) -> list[tuple[PawnObservation, PawnObservation]]:
    """Return the largest cluster of observations whose ``(df_mm, dr_mm)`` agree within ``tol_mm``."""
    best: list[tuple[PawnObservation, PawnObservation]] = []
    for i, (obs_i, _) in enumerate(candidates):
        if obs_i.df_mm is None or obs_i.dr_mm is None:
            continue
        cluster = [
            pair
            for pair in candidates
            if pair[0].df_mm is not None
            and pair[0].dr_mm is not None
            and math.hypot(pair[0].df_mm - obs_i.df_mm, pair[0].dr_mm - obs_i.dr_mm) <= float(tol_mm)
        ]
        if len(cluster) > len(best):
            best = cluster
    return best


class GyroidBoardObserver:
    """Calibrated Gyroid-backed implementation of :class:`BoardObserver`."""

    def __init__(
        self,
        *,
        board_cal: Any | None = None,
        optics_path: Path | str | None = None,
        world_state_db_path: Path | str | None = None,
        camera_id: str = "logitech_overhead",
        camera_config_path: Path | str | None = None,
        video_size: str = "1280x720",
        retry_video_size: str = "1920x1080",
        retry_delay_s: float = 0.25,
        use_world_state_fast_path: bool = True,
        frame_provider: Callable[[str], np.ndarray | None] | None = None,
        shared_stream: Any | None = None,
        homography_override: np.ndarray | None = None,
        camera_intrinsics: tuple[np.ndarray, np.ndarray] | None = None,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.optics_path = (
            Path(optics_path).expanduser()
            if optics_path is not None
            else Path(os.environ.get("GYROID_OPTICS_PATH", str(DEFAULT_GYROID_OPTICS_PATH))).expanduser()
        )
        self.world_state_db_path = (
            Path(world_state_db_path).expanduser()
            if world_state_db_path is not None
            else DEFAULT_GYROID_WORLD_STATE_DB
        )
        self.camera_id = str(camera_id)
        self.camera_config_path = camera_config_path
        self.video_size = str(video_size)
        self.retry_video_size = str(retry_video_size)
        self.retry_delay_s = max(0.0, float(retry_delay_s))
        self.use_world_state_fast_path = bool(use_world_state_fast_path)
        self._frame_provider = frame_provider
        self._shared_stream = shared_stream
        self._homography_override = (
            np.asarray(homography_override, dtype=np.float64) if homography_override is not None else None
        )
        self._camera_intrinsics = camera_intrinsics
        self._clock = clock
        self._sleep = sleeper

        self.board_cal = board_cal
        self._profile_cfg: dict[str, Any] | None = None
        self._profile_sha: str = ""
        self._registration: Any = None
        self._pitch_mm: tuple[float, float] = (
            (float(board_cal.pitch_file_mm), float(board_cal.pitch_rank_mm))
            if board_cal is not None and hasattr(board_cal, "pitch_file_mm") and hasattr(board_cal, "pitch_rank_mm")
            else DEFAULT_PITCH_MM
        )
        self._last_reference: dict[str, Any] | None = None
        self._reference_needs_direct_observation = False

    def _ensure_gyroid_profile(self) -> tuple[dict[str, Any] | None, Any]:
        ensure_gyroid_importable()
        if self._profile_cfg is not None:
            return self._profile_cfg, self._registration
        if not self.optics_path.is_file():
            return None, None
        from gyroid.live_twin import measured_profile
        from gyroid.scene_calibration import Registration

        raw_bytes = self.optics_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_cfg = json.loads(raw_bytes.decode("utf-8"))
        cfg = measured_profile(raw_cfg, sha)
        pitch = cfg.get("proof", {}).get("pitch_mm", DEFAULT_PITCH_MM)
        self._pitch_mm = (float(pitch[0]), float(pitch[1]))
        self._profile_cfg = cfg
        self._profile_sha = sha
        self._registration = Registration(cfg)
        return self._profile_cfg, self._registration

    def _capture_frame(self, *, video_size: str | None = None) -> np.ndarray | None:
        size = str(video_size or self.video_size)
        if self._frame_provider is not None:
            return self._frame_provider(size)
        if self._shared_stream is not None:
            try:
                now_m = time.monotonic()
                frame = self._shared_stream.wait_for_fresh_frame(after_mono=now_m - 0.05, timeout_s=2.5)
                if frame is None:
                    frame = self._shared_stream.latest_frame(max_age_s=1.0)
                if frame is not None:
                    bgr = frame.decode_bgr()
                    if bgr is not None:
                        return bgr
            except Exception:
                pass
        return cameras.capture_bgr(
            self.camera_id,
            timeout_s=4.5,
            video_size=size,
            config_path=self.camera_config_path,
        )

    def _save_frame(self, bgr: np.ndarray, save_dir: Path | None, filename: str) -> str | None:
        if save_dir is None:
            return None
        try:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / filename
            if cv2.imwrite(str(out_path), bgr):
                return str(out_path)
        except Exception:
            pass
        return None

    def _prepare_overhead(self, bgr: np.ndarray) -> tuple[np.ndarray | None, float | None]:
        """Match Gyroid inventory exposure on the full surveyed field before any crop or grid fit."""
        if self.camera_id != "logitech_overhead" or bgr.shape[:2] != (720, 1280):
            return bgr, 1.0
        ensure_gyroid_importable()
        from gyroid.pawn_exposure import normalize_bench_rgb

        try:
            raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb, gain = normalize_bench_rgb(raw)
        except ValueError:
            return None, None
        return (bgr if rgb is raw else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), gain

    def _register_and_fit_pnp(self, bgr: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any] | None, str]:
        """Compute Gyroid's seed homography + refined 7x7 corner PnP for a single BGR frame."""
        ensure_gyroid_importable()
        from gyroid.board_precision import check_grid, register_overhead
        from gyroid.scene_calibration import OVERHEAD

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h_seed: np.ndarray | None = None
        if self._homography_override is not None:
            h_seed = self._homography_override.copy()
        else:
            cfg, reg = self._ensure_gyroid_profile()
            if reg is None:
                return None, None, "missing_gyroid_optics_profile"
            try:
                pose, transform = register_overhead(gray, reg, OVERHEAD)
            except (ValueError, cv2.error, np.linalg.LinAlgError):
                pose = None
                transform = None
            if pose is None or transform is None:
                return None, None, "missing_registration"
            h_seed = np.asarray(pose["H"], dtype=np.float64) @ transform

        try:
            h_checked, _ = check_grid(gray, h_seed, self._pitch_mm)
            h_seed = h_checked
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            pass

        K_use, dist_use = self._camera_intrinsics if self._camera_intrinsics is not None else (None, None)
        pnp = fit_board_pnp_from_frame(bgr, h_seed, pitch_mm=self._pitch_mm, K=K_use, dist=dist_use)
        return h_seed, pnp, "ok"

    def _observe_single_frame(
        self,
        bgr: np.ndarray,
        squares: Sequence[str],
        *,
        from_sq: str | None = None,
        to_sq: str | None = None,
        frame_path: str | None = None,
        include_bgr: bool = False,
        piece_spec: PieceTransferSpec | None = None,
    ) -> dict[str, Any]:
        """Run Gyroid's ``observe_overhead_squares`` + PnP + dark-core rim refinement on one frame."""
        ensure_gyroid_importable()
        from gyroid.square_observation import observe_overhead_squares

        raw_bgr = bgr
        bgr, gain = self._prepare_overhead(bgr)
        if bgr is None:
            return {
                "reg_valid": False,
                "reg_reason": INSUFFICIENT_EXPOSURE,
                "grid_rmse_mm": None,
                "pnp": None,
                "squares": {},
                "board_pawn_count": None,
                "frame_path": frame_path,
                "exposure_gain": None,
            }
        cfg, reg = self._ensure_gyroid_profile()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        req_squares = tuple(dict.fromkeys(normalize_square(s) for s in squares))
        gyroid_res = observe_overhead_squares(
            config=cfg,
            registration=reg,
            rgb=rgb,
            squares=req_squares,
            require_fresh=False,
            profile_proof=self._profile_sha,
            homography_override=self._homography_override,
        )

        reg_info = gyroid_res.get("registration", {})
        reg_valid = bool(reg_info.get("valid", False))
        pnp: dict[str, Any] | None = None
        if reg_valid:
            registered_h, pnp, _ = self._register_and_fit_pnp(bgr)

        grid_rmse_mm: float | None = None
        if pnp is not None:
            grid_rmse_mm = float(pnp["grid_rmse_mm"])
        elif reg_info.get("grid_max_mm") is not None:
            grid_rmse_mm = float(reg_info["grid_max_mm"])

        refined_squares: dict[str, dict[str, Any]] = {}
        raw_squares = gyroid_res.get("squares", {})
        for sq in req_squares:
            sq_info = raw_squares.get(sq, {})
            mapped_status, reason = _map_gyroid_square_status(sq_info)
            cand_count = int(sq_info.get("candidate_count", 0))
            df_mm: float | None = None
            dr_mm: float | None = None
            foot_refined = bool(sq_info.get("foot_refined", False))
            sigma_m = sq_info.get("sigma_m")
            uncertainty_mm = float(sigma_m) * 1000.0 if sigma_m is not None else 99.0
            rim_diag: dict[str, Any] = {}

            # D1 daylight can fragment the dark core. A single strong wooden
            # template may seed a direct base fit, never count as occupancy alone.
            surface = sq_info.get("surface") or {}
            # Bright varnish can clip after white balance. Retry segmentation
            # at half correction, retaining the registered geometry. Only use
            # this evidence to seed the independent template AND rim path.
            seed_reason, seed_count = reason, cand_count
            if (from_sq == to_sq == sq == "D1" and pnp is not None
                    and reason == "partial_occlusion" and cand_count == 1
                    and surface.get("occluder_fraction", 1) < .01
                    and surface.get("adjacent_pawn_overlap_fraction", 1) == 0):
                mixed = cv2.addWeighted(rgb, .5, cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), .5, 0)
                retry = observe_overhead_squares(config=cfg, rgb=mixed, squares=[sq],
                    require_fresh=False, homography_override=registered_h)
                if retry["registration"]["valid"]:
                    alt = retry["squares"][sq]
                    _, seed_reason = _map_gyroid_square_status(alt)
                    seed_count = alt["candidate_count"]
                    surface = alt.get("surface") or {}
            if (from_sq == to_sq == sq == "D1" and pnp is not None and reg_valid
                    and grid_rmse_mm <= SINGLE_FRAME_GRID_RMSE_MM
                    and ((seed_reason == "ambiguous_candidate" and seed_count == 0
                          and (surface.get("corner_contrast_passed", 0) >= 2
                               or (surface.get("corner_contrast_passed") == 1
                                   and surface.get("occluder_fraction") == 0
                                   and grid_rmse_mm <= .75)))
                         or (mapped_status == "occupied" and cand_count == 1))
                    and surface.get("occluder_fraction", 1) < .03
                    and surface.get("adjacent_pawn_overlap_fraction", 1) == 0):
                from gyroid.pawn_inventory import geometry, detect_projected, templates
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                try:
                    projection = geometry(gray, cfg)
                    refs = templates()
                    matches, _ = detect_projected(gray, projection, refs, display_rgb=rgb, min_score=.66)
                    max_shift = 4.
                    if sq not in matches:
                        # Off-axis bases score lower. Require closer agreement
                        # with the rim when using a weaker template.
                        matches, _ = detect_projected(gray, projection, refs, display_rgb=rgb, min_score=.62)
                        max_shift = 2.
                    if sq not in matches and grid_rmse_mm <= .75 and surface.get("occluder_fraction") == 0:
                        # Near the square edge the grid cuts through the
                        # template. Require an independent close rim fit.
                        matches, _ = detect_projected(gray, projection, refs, display_rgb=rgb, min_score=.56)
                        max_shift = 1.5
                        if sq in matches and not 7 <= math.hypot(*matches[sq][1]) <= 10:
                            matches = {}
                except ValueError:
                    matches = {}
                if sq in matches and matches[sq][0] == "dark":
                    seed = matches[sq][1]
                    cx, cy = square_center_mm(sq, self._pitch_mm)
                    rim = refine_pawn_base_on_board(cv2.convertScaleAbs(bgr, alpha=.8), pnp, (cx+seed[0], cy+seed[1]),
                                                    radius_mm=PAWN_BASE_RADIUS_MM,
                                                    adaptive_contrast=True, max_shift_mm=max_shift)
                    if rim and rim["rim_rmse_mm"] <= .85:
                        mapped_status, reason, cand_count = "occupied", "template_and_rim", 1
                        df_mm, dr_mm = rim["x_mm"]-cx, rim["y_mm"]-cy
                        foot_refined = True
                        uncertainty_mm = math.hypot(grid_rmse_mm, rim["rim_rmse_mm"]+.35)
                        rim_diag = dict(rim_inliers=int(rim["n_inliers"]), template_seed=seed.tolist(),
                                        rim_rmse_mm=round(float(rim["rim_rmse_mm"]), 3))

            # Destination post-release verification: glossy dark-pawn highlights
            # can cause a sub-3% specular/border contact in occ_dilated with zero
            # adjacent-pawn overlap. Require BOTH a strong wooden template match
            # AND a tight shadow-aware rim fit before accepting occupancy.
            if (from_sq is not None and to_sq is not None and sq == to_sq
                    and mapped_status == "occluded" and reason == "partial_occlusion"
                    and cand_count == 1
                    and pnp is not None and reg_valid
                    and grid_rmse_mm is not None and grid_rmse_mm <= SINGLE_FRAME_GRID_RMSE_MM
                    and surface.get("occluder_fraction", 1.0) < 0.03
                    and surface.get("foreign_fraction", 1.0) < 0.03
                    and surface.get("adjacent_pawn_overlap_fraction", 1.0) == 0):
                from gyroid.pawn_inventory import geometry, detect_projected, templates
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                try:
                    projection = geometry(gray, cfg)
                    refs = templates()
                    matches, _ = detect_projected(gray, projection, refs, display_rgb=rgb, min_score=0.66)
                except ValueError:
                    matches = {}
                if sq in matches and matches[sq][0] == "dark":
                    seed = matches[sq][1]
                    cx, cy = square_center_mm(sq, self._pitch_mm)
                    rim = refine_pawn_base_on_board(
                        cv2.convertScaleAbs(bgr, alpha=0.8),
                        pnp,
                        (cx + seed[0], cy + seed[1]),
                        radius_mm=PAWN_BASE_RADIUS_MM,
                        adaptive_contrast=True,
                        max_shift_mm=4.0,
                    )
                    if rim and rim["rim_rmse_mm"] <= 0.65 and int(rim["n_inliers"]) >= 35:
                        mapped_status, reason, cand_count = "occupied", "template_and_rim", 1
                        df_mm, dr_mm = rim["x_mm"] - cx, rim["y_mm"] - cy
                        foot_refined = True
                        uncertainty_mm = math.hypot(grid_rmse_mm, rim["rim_rmse_mm"] + 0.35)
                        rim_diag = dict(
                            rim_inliers=int(rim["n_inliers"]),
                            template_seed=seed.tolist(),
                            rim_rmse_mm=round(float(rim["rim_rmse_mm"]), 3),
                        )

            if (
                piece_spec is not None
                and piece_spec.is_non_pawn
                and pnp is not None
                and reg_valid
                and sq in {from_sq, to_sq}
                and mapped_status != "empty"
                and surface.get("foreign_fraction", 0.0) < 0.12
                and surface.get("occluder_fraction", 0.0) < 0.12
            ):
                cx_mm, cy_mm = square_center_mm(sq, self._pitch_mm)
                if sq == from_sq and piece_spec.measured_source_offset_mm is not None:
                    seed_df, seed_dr = piece_spec.measured_source_offset_mm
                elif sq_info.get("offset_from_center_mm") is not None:
                    gy_off_p = sq_info["offset_from_center_mm"]
                    seed_df, seed_dr = float(gy_off_p[0]), float(gy_off_p[1])
                else:
                    seed_df, seed_dr = 0.0, 0.0
                rim_p = refine_piece_base_on_board(
                    bgr,
                    pnp,
                    (cx_mm + seed_df, cy_mm + seed_dr),
                    piece_spec=piece_spec,
                    adaptive_contrast=True,
                    max_shift_mm=max(MAX_RIM_SHIFT_FROM_GYROID_MM, 12.0),
                )
                if rim_p is not None and float(rim_p["rim_rmse_mm"]) <= 1.15 and int(rim_p["n_inliers"]) >= 20:
                    mapped_status = "occupied"
                    reason = f"piece_base_rim_verified:{piece_spec.piece_family}"
                    cand_count = 1
                    df_mm = float(rim_p["x_mm"]) - cx_mm
                    dr_mm = float(rim_p["y_mm"]) - cy_mm
                    foot_refined = True
                    uncertainty_mm = float(
                        math.hypot(float(pnp["grid_rmse_mm"]), float(rim_p["rim_rmse_mm"]) + 0.40)
                    )
                    rim_diag = {
                        "piece_family": piece_spec.piece_family,
                        "base_radius_mm": round(piece_spec.base_radius_mm, 3),
                        "rim_rmse_mm": round(float(rim_p["rim_rmse_mm"]), 3),
                        "rim_inliers": int(rim_p["n_inliers"]),
                        "rim_shift_from_seed_mm": round(float(rim_p["shift_from_seed_mm"]), 3),
                        "rim_channel": rim_p.get("rim_channel", "v"),
                    }

            if mapped_status == "occupied" and not rim_diag and sq_info.get("offset_from_center_mm") is not None:
                gy_off = sq_info["offset_from_center_mm"]
                df_mm = float(gy_off[0])
                dr_mm = float(gy_off[1])
                cx_mm, cy_mm = square_center_mm(sq, self._pitch_mm)
                if pnp is not None:
                    eff_radius = PAWN_BASE_RADIUS_MM
                    if piece_spec is not None and piece_spec.is_non_pawn:
                        eff_radius = piece_spec.neighbor_radius_map().get(sq, PAWN_BASE_RADIUS_MM)
                    rim = refine_pawn_base_on_board(
                        bgr,
                        pnp,
                        (cx_mm + df_mm, cy_mm + dr_mm),
                        radius_mm=eff_radius,
                        # Track bystanders with the same shadow-aware rim fit
                        # before and after a transfer. Leave the grasp seed alone.
                        adaptive_contrast=(
                            from_sq is not None and to_sq is not None
                            and (from_sq == to_sq or sq not in {from_sq, to_sq})
                        ),
                        max_shift_mm=MAX_RIM_SHIFT_FROM_GYROID_MM,
                    )
                    if rim is not None:
                        df_mm = float(rim["x_mm"]) - cx_mm
                        dr_mm = float(rim["y_mm"]) - cy_mm
                        foot_refined = True
                        uncertainty_mm = float(math.hypot(float(pnp["grid_rmse_mm"]), float(rim["rim_rmse_mm"]) + 0.35))
                        rim_diag = {
                            "rim_rmse_mm": round(float(rim["rim_rmse_mm"]), 3),
                            "rim_inliers": int(rim["n_inliers"]),
                            "rim_shift_from_gyroid_mm": round(float(rim["shift_from_seed_mm"]), 3),
                            "rim_channel": rim.get("rim_channel", "v"),
                            "gyroid_offset_mm": [round(float(gy_off[0]), 3), round(float(gy_off[1]), 3)],
                        }
                    else:
                        rim_diag = {
                            "rim_fallback": True,
                            "gyroid_offset_mm": [round(float(gy_off[0]), 3), round(float(gy_off[1]), 3)],
                        }

            refined_squares[sq] = {
                "square": sq,
                "status": mapped_status,
                "reason": reason,
                "candidate_count": cand_count,
                "df_mm": round(df_mm, 3) if df_mm is not None else None,
                "dr_mm": round(dr_mm, 3) if dr_mm is not None else None,
                "uncertainty_mm": round(uncertainty_mm, 3),
                "foot_refined": foot_refined,
                "grid_rmse_mm": round(grid_rmse_mm, 3) if grid_rmse_mm is not None else None,
                "surface": dict(sq_info.get("surface", {})),
                "rim": rim_diag,
                **(
                    {"candidate_diagnostics": dict(sq_info["candidate_diagnostics"])}
                    if isinstance(sq_info.get("candidate_diagnostics"), Mapping)
                    else {}
                ),
            }

        return {
            "reg_valid": reg_valid,
            "reg_reason": str(reg_info.get("reason", "unknown")),
            "reg_info": dict(reg_info) if isinstance(reg_info, Mapping) else {},
            "grid_rmse_mm": round(grid_rmse_mm, 3) if grid_rmse_mm is not None else None,
            "pnp": pnp,
            "squares": refined_squares,
            "board_pawn_count": int(gyroid_res.get("evidence", {}).get("board_pawn_count", 0)),
            "frame_path": frame_path,
            "exposure_gain": gain,
            # Only internal consumers need pixels for differencing or a second rim fit.
            **({"bgr": bgr} if include_bgr else {}),
        }

    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]:
        """Capture and register a clear-board reference frame for in-hand diffing."""
        self._last_reference = None
        self._reference_needs_direct_observation = False
        bgr = self._capture_frame(video_size=self.video_size)
        if bgr is None:
            # Brief retry handles camera warm-up right after OverheadVideoRecorder starts.
            self._sleep(0.35)
            bgr = self._capture_frame(video_size=self.video_size)
        ts = float(self._clock())
        if bgr is None:
            return {
                "ok": False,
                "reason": "camera_capture_failed",
                "bgr": None,
                "pnp": None,
                "frame_path": None,
                "timestamp": ts,
                "image_size_wh": None,
            }
        frame_path = self._save_frame(bgr, save_dir, "reference_before.jpg")
        size_wh = (int(bgr.shape[1]), int(bgr.shape[0]))
        bgr, gain = self._prepare_overhead(bgr)
        # A single-pawn WorldState estimate cannot confirm the current dim scene.
        self._reference_needs_direct_observation = gain != 1.0
        if bgr is None:
            return {
                "ok": False,
                "reason": INSUFFICIENT_EXPOSURE,
                "bgr": None,
                "pnp": None,
                "frame_path": frame_path,
                "timestamp": ts,
                "image_size_wh": size_wh,
                "exposure_gain": None,
            }
        _, pnp, reg_reason = self._register_and_fit_pnp(bgr)
        if pnp is None:
            return {
                "ok": False,
                "reason": f"pnp_registration_failed:{reg_reason}",
                "bgr": bgr,
                "pnp": None,
                "frame_path": frame_path,
                "timestamp": ts,
                "image_size_wh": size_wh,
                "exposure_gain": gain,
            }
        ref = {
            "ok": True,
            "reason": "reference_captured",
            "bgr": bgr,
            "pnp": pnp,
            "frame_path": frame_path,
            "timestamp": ts,
            "image_size_wh": size_wh,
            "exposure_gain": gain,
            "grid_rmse_mm": round(float(pnp["grid_rmse_mm"]), 3),
            "n_corners": int(pnp["n_corners"]),
        }
        self._last_reference = ref
        return ref

    def _build_pair_observations(
        self,
        frame_result: Mapping[str, Any],
        from_sq: str,
        to_sq: str,
        *,
        attempts: int,
        reacquired: bool,
    ) -> tuple[PawnObservation, PawnObservation]:
        squares = frame_result["squares"]
        reg_valid = bool(frame_result["reg_valid"])
        grid_rmse = frame_result["grid_rmse_mm"]
        frame_path = frame_result.get("frame_path")
        exclude = {from_sq, to_sq}

        def _neighbors_for(sq: str) -> dict[str, tuple[float, float]]:
            out: dict[str, tuple[float, float]] = {}
            for nsq in adjacent_squares(sq):
                if nsq in exclude:
                    continue
                ninfo = squares.get(nsq)
                if (
                    ninfo is not None
                    and ninfo["status"] == "occupied"
                    and ninfo["df_mm"] is not None
                    and ninfo["dr_mm"] is not None
                ):
                    out[nsq] = (float(ninfo["df_mm"]), float(ninfo["dr_mm"]))
            return out

        def _make_from_obs() -> PawnObservation:
            info = squares.get(from_sq)
            if not reg_valid or info is None:
                return PawnObservation(
                    ok=False,
                    square=from_sq,
                    status="error",
                    reason=f"registration_failed:{frame_result['reg_reason']}",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=99.0,
                    attempts=attempts,
                    reacquired=reacquired,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=grid_rmse,
                    foot_refined=False,
                    neighbors_mm={},
                    frame_path=frame_path,
                )

            st = str(info["status"])
            reason = str(info["reason"])
            cand = int(info["candidate_count"])
            df_mm = info["df_mm"]
            dr_mm = info["dr_mm"]
            unc = float(info["uncertainty_mm"])
            n_map = _neighbors_for(from_sq)
            diag = {
                "exposure_gain": frame_result.get("exposure_gain"),
                "candidate_count": cand,
                "surface": info.get("surface", {}),
                "rim": info.get("rim", {}),
                "board_pawn_count": frame_result.get("board_pawn_count"),
            }

            if st != "occupied":
                return PawnObservation(
                    ok=False,
                    square=from_sq,
                    status=st,
                    reason=reason,
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=unc,
                    attempts=attempts,
                    reacquired=reacquired,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=grid_rmse,
                    foot_refined=False,
                    neighbors_mm=n_map,
                    frame_path=frame_path,
                    diagnostics=diag,
                )

            if cand != 1 or df_mm is None or dr_mm is None:
                return PawnObservation(
                    ok=False,
                    square=from_sq,
                    status="ambiguous",
                    reason=f"unexpected_candidate_count:{cand}",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=unc,
                    attempts=attempts,
                    reacquired=reacquired,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=grid_rmse,
                    foot_refined=False,
                    neighbors_mm=n_map,
                    frame_path=frame_path,
                    diagnostics=diag,
                )

            # Quality / ambiguity gates for from_sq.
            if grid_rmse is not None and float(grid_rmse) > MAX_GRID_RMSE_MM:
                return PawnObservation(
                    ok=False,
                    square=from_sq,
                    status="ambiguous",
                    reason=f"grid_rmse_exceeded:{grid_rmse:.2f}mm",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=unc,
                    attempts=attempts,
                    reacquired=reacquired,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=grid_rmse,
                    foot_refined=bool(info["foot_refined"]),
                    neighbors_mm=n_map,
                    frame_path=frame_path,
                    diagnostics=diag,
                )

            offset_hypot = math.hypot(float(df_mm), float(dr_mm))
            if offset_hypot > MAX_FROM_OFFSET_HYPOT_MM:
                return PawnObservation(
                    ok=False,
                    square=from_sq,
                    status="ambiguous",
                    reason=f"offset_out_of_bounds:{offset_hypot:.2f}mm",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=unc,
                    attempts=attempts,
                    reacquired=reacquired,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=grid_rmse,
                    foot_refined=bool(info["foot_refined"]),
                    neighbors_mm=n_map,
                    frame_path=frame_path,
                    diagnostics=diag,
                )

            # Accept off-center pawns up to +/-17.5 mm when single-candidate and uncertainty <= 4.0 mm.
            max_unc = (
                MAX_OFFCENTER_UNCERTAINTY_MM
                if max(abs(float(df_mm)), abs(float(dr_mm))) > 10.0
                else MAX_UNCERTAINTY_MM
            )
            if unc > max_unc:
                return PawnObservation(
                    ok=False,
                    square=from_sq,
                    status="ambiguous",
                    reason=f"uncertainty_exceeded:{unc:.2f}mm",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=unc,
                    attempts=attempts,
                    reacquired=reacquired,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=grid_rmse,
                    foot_refined=bool(info["foot_refined"]),
                    neighbors_mm=n_map,
                    frame_path=frame_path,
                    diagnostics=diag,
                )

            return PawnObservation(
                ok=True,
                square=from_sq,
                status="occupied",
                reason="pawn_detected_refined" if info["foot_refined"] else reason,
                df_mm=round(float(df_mm), 3),
                dr_mm=round(float(dr_mm), 3),
                uncertainty_mm=round(unc, 3),
                attempts=attempts,
                reacquired=reacquired,
                source="gyroid_overhead_direct",
                grid_rmse_mm=grid_rmse,
                foot_refined=bool(info["foot_refined"]),
                neighbors_mm=n_map,
                frame_path=frame_path,
                diagnostics=diag,
            )

        def _make_to_obs() -> PawnObservation:
            info = squares.get(to_sq)
            if not reg_valid or info is None:
                return PawnObservation(
                    ok=False,
                    square=to_sq,
                    status="error",
                    reason=f"registration_failed:{frame_result['reg_reason']}",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=99.0,
                    attempts=attempts,
                    reacquired=reacquired,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=grid_rmse,
                    foot_refined=False,
                    neighbors_mm={},
                    frame_path=frame_path,
                )
            st = str(info["status"])
            reason = str(info["reason"])
            n_map = _neighbors_for(to_sq)
            ok = st in {"empty", "occupied"}
            unc = (
                float(grid_rmse)
                if (st == "empty" and grid_rmse is not None)
                else float(info["uncertainty_mm"])
            )
            return PawnObservation(
                ok=ok,
                square=to_sq,
                status=st,
                reason=reason,
                df_mm=info["df_mm"],
                dr_mm=info["dr_mm"],
                uncertainty_mm=round(unc, 3),
                attempts=attempts,
                reacquired=reacquired,
                source="gyroid_overhead_direct",
                grid_rmse_mm=grid_rmse,
                foot_refined=bool(info["foot_refined"]),
                neighbors_mm=n_map,
                frame_path=frame_path,
                diagnostics={
                    "exposure_gain": frame_result.get("exposure_gain"),
                    "candidate_count": int(info["candidate_count"]),
                    "surface": info.get("surface", {}),
                    "rim": info.get("rim", {}),
                },
            )

        return _make_from_obs(), _make_to_obs()

    def observe_pawn_for_transfer(
        self,
        from_sq: str,
        to_sq: str,
        *,
        max_attempts: int = 3,
        save_dir: Path | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> tuple[PawnObservation, PawnObservation]:
        """Observe ``from_sq``, ``to_sq``, and 8-neighbors with ambiguity detection and reacquisition."""
        src = normalize_square(from_sq)
        dst = normalize_square(to_sq)
        attempts_budget = max(1, int(max_attempts))

        # Optional WorldState read-only fast-path (single-pawn, fresh, non-conflicted, live mode only).
        if (
            (piece_spec is None or not piece_spec.is_non_pawn)
            and src != dst and self.use_world_state_fast_path
            and self._frame_provider is None
            and not self._reference_needs_direct_observation
        ):
            ws_obs = read_world_state_fast_path(
                src,
                db_path=self.world_state_db_path,
                now=float(self._clock()),
                pitch_mm=self._pitch_mm,
            )
            if ws_obs is not None:
                to_ws = PawnObservation(
                    ok=True,
                    square=dst,
                    status="empty",
                    reason="world_state_single_pawn_clear",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=ws_obs.uncertainty_mm,
                    attempts=1,
                    reacquired=False,
                    source="gyroid_world_state",
                    grid_rmse_mm=None,
                    foot_refined=False,
                    neighbors_mm={},
                    frame_path=None,
                )
                return ws_obs, to_ws

        scope_squares = list(dict.fromkeys([src, dst, *adjacent_squares(src), *adjacent_squares(dst)]))
        clean_candidates: list[tuple[PawnObservation, PawnObservation]] = []
        last_pair: tuple[PawnObservation, PawnObservation] | None = None
        had_initial_ambiguity = False

        for attempt in range(1, attempts_budget + 1):
            if attempt > 1 and self.retry_delay_s > 0.0:
                self._sleep(self.retry_delay_s)
            req_size = self.video_size if (attempt % 2 == 1) else self.retry_video_size
            bgr = self._capture_frame(video_size=req_size)
            if bgr is None:
                had_initial_ambiguity = True
                err_from = PawnObservation(
                    ok=False,
                    square=src,
                    status="error",
                    reason="camera_capture_failed",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=99.0,
                    attempts=attempt,
                    reacquired=False,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=None,
                    foot_refined=False,
                    neighbors_mm={},
                )
                err_to = PawnObservation(
                    ok=False,
                    square=dst,
                    status="error",
                    reason="camera_capture_failed",
                    df_mm=None,
                    dr_mm=None,
                    uncertainty_mm=99.0,
                    attempts=attempt,
                    reacquired=False,
                    source="gyroid_overhead_direct",
                    grid_rmse_mm=None,
                    foot_refined=False,
                    neighbors_mm={},
                )
                last_pair = (err_from, err_to)
                continue

            fpath = self._save_frame(bgr, save_dir, f"observe_{src}_{dst}_a{attempt}.jpg")
            obs_kw: dict[str, Any] = {
                "from_sq": src,
                "to_sq": dst,
                "frame_path": fpath,
                "include_bgr": True,
            }
            if piece_spec is not None:
                obs_kw["piece_spec"] = piece_spec
            frame_res = self._observe_single_frame(bgr, scope_squares, **obs_kw)
            from_obs, to_obs = self._build_pair_observations(
                frame_res, src, dst, attempts=attempt, reacquired=False
            )
            last_pair = (from_obs, to_obs)

            if src == dst:
                had_initial_ambiguity = True  # Require two agreeing base fits.
                if not (from_obs.diagnostics or {}).get("rim", {}).get("rim_inliers"):
                    continue
            if from_obs.ok and to_obs.status != "error":
                if frame_res.get("pnp") is not None:
                    # Always refresh cached clear-board reference with the latest clean frame.
                    self._last_reference = {
                        "ok": True,
                        "reason": "cached_from_observe",
                        "bgr": frame_res["bgr"],
                        "exposure_gain": frame_res["exposure_gain"],
                        "pnp": frame_res["pnp"],
                        "frame_path": fpath,
                        "timestamp": float(self._clock()),
                        "image_size_wh": (int(bgr.shape[1]), int(bgr.shape[0])),
                    }
                confirm_grid = (
                    attempts_budget > 1 and from_obs.grid_rmse_mm is not None
                    and from_obs.grid_rmse_mm > SINGLE_FRAME_GRID_RMSE_MM
                )
                if attempt == 1 and not had_initial_ambiguity and not confirm_grid:
                    return from_obs, to_obs

                clean_candidates.append((from_obs, to_obs))
                cluster = _find_consistent_cluster(clean_candidates, tol_mm=REACQUIRE_AGREEMENT_MM)
                if len(cluster) >= 2:
                    dfs = [float(p[0].df_mm) for p in cluster if p[0].df_mm is not None]
                    drs = [float(p[0].dr_mm) for p in cluster if p[0].dr_mm is not None]
                    uncs = [float(p[0].uncertainty_mm) for p in cluster]
                    rmses = [float(p[0].grid_rmse_mm) for p in cluster if p[0].grid_rmse_mm is not None]
                    latest_from, latest_to = cluster[-1]
                    spread_mm = float(
                        max(
                            math.hypot(a - float(np.median(dfs)), b - float(np.median(drs)))
                            for a, b in zip(dfs, drs, strict=True)
                        )
                    )
                    med_from = PawnObservation(
                        ok=True,
                        square=src,
                        status="occupied",
                        reason="reacquired_consistent",
                        df_mm=round(float(np.median(dfs)), 3),
                        dr_mm=round(float(np.median(drs)), 3),
                        uncertainty_mm=round(float(np.median(uncs)), 3),
                        attempts=attempt,
                        reacquired=True,
                        source="gyroid_overhead_direct",
                        grid_rmse_mm=round(float(np.median(rmses)), 3) if rmses else None,
                        foot_refined=any(p[0].foot_refined for p in cluster),
                        neighbors_mm=dict(latest_from.neighbors_mm),
                        frame_path=latest_from.frame_path,
                        diagnostics={
                            **latest_from.diagnostics,
                            "reacquire_consistent_frames": len(cluster),
                            "reacquire_spread_mm": round(spread_mm, 3),
                        },
                    )
                    med_to = PawnObservation(
                        ok=latest_to.ok,
                        square=dst,
                        status=latest_to.status,
                        reason=latest_to.reason,
                        df_mm=latest_to.df_mm,
                        dr_mm=latest_to.dr_mm,
                        uncertainty_mm=latest_to.uncertainty_mm,
                        attempts=attempt,
                        reacquired=True,
                        source="gyroid_overhead_direct",
                        grid_rmse_mm=med_from.grid_rmse_mm,
                        foot_refined=latest_to.foot_refined,
                        neighbors_mm=dict(latest_to.neighbors_mm),
                        frame_path=latest_to.frame_path,
                        diagnostics=dict(latest_to.diagnostics),
                    )
                    return med_from, med_to
            else:
                had_initial_ambiguity = True

        # Fail-closed after exhausting attempts without >= 2 consistent frames.
        assert last_pair is not None
        last_from, last_to = last_pair
        if clean_candidates or src == dst:
            fail_reason = (
                "reacquisition_inconsistent"
                if len(clean_candidates) >= 2
                else "reacquisition_insufficient_consistent_frames"
            )
            fail_from = PawnObservation(
                ok=False,
                square=src,
                status="ambiguous",
                reason=fail_reason,
                df_mm=None,
                dr_mm=None,
                uncertainty_mm=99.0,
                attempts=attempts_budget,
                reacquired=False,
                source="gyroid_overhead_direct",
                grid_rmse_mm=last_from.grid_rmse_mm,
                foot_refined=False,
                neighbors_mm=dict(last_from.neighbors_mm),
                frame_path=last_from.frame_path,
                diagnostics={
                    "clean_candidates": len(clean_candidates),
                    "candidate_offsets_mm": [[p[0].df_mm, p[0].dr_mm] for p in clean_candidates],
                },
            )
            return fail_from, last_to
        return last_from, last_to

    def measure_in_hand_offset(
        self,
        *,
        target_sq: str,
        fk_pinch_board_mm: tuple[float, float, float],
        z_base_mm: float,
        reference: dict[str, Any] | None = None,
        save_dir: Path | None = None,
    ) -> InHandOffsetMeasurement:
        """Measure held pawn base offset on ``Z = z_base_mm`` relative to ``fk_pinch_board_mm``."""
        sq = normalize_square(target_sq)
        has_valid_arg = (
            isinstance(reference, Mapping)
            and reference.get("bgr") is not None
            and reference.get("pnp") is not None
        )
        ref = reference if has_valid_arg else self._last_reference
        if not isinstance(ref, Mapping) or ref.get("bgr") is None or ref.get("pnp") is None:
            return InHandOffsetMeasurement(
                ok=False,
                reason="missing_reference",
                held_df_mm=0.0,
                held_dr_mm=0.0,
                uncertainty_mm=99.0,
                pawn_detected=False,
                clamped=False,
            )

        before_bgr = ref["bgr"]
        pnp = ref["pnp"]
        ref_size = f"{int(before_bgr.shape[1])}x{int(before_bgr.shape[0])}"
        inspect_bgr = self._capture_frame(video_size=ref_size)
        if inspect_bgr is None:
            self._sleep(0.25)
            inspect_bgr = self._capture_frame(video_size=ref_size)
        if inspect_bgr is None:
            return InHandOffsetMeasurement(
                ok=False,
                reason="camera_capture_failed",
                held_df_mm=0.0,
                held_dr_mm=0.0,
                uncertainty_mm=99.0,
                pawn_detected=False,
                clamped=False,
            )

        frame_path = self._save_frame(inspect_bgr, save_dir, f"in_hand_{sq}.jpg")
        inspect_bgr, gain = self._prepare_overhead(inspect_bgr)
        if inspect_bgr is None:
            return InHandOffsetMeasurement(
                ok=False,
                reason=INSUFFICIENT_EXPOSURE,
                held_df_mm=0.0,
                held_dr_mm=0.0,
                uncertainty_mm=99.0,
                pawn_detected=False,
                clamped=False,
                frame_path=frame_path,
            )
        meas = measure_in_hand_from_frames(
            inspect_bgr,
            before_bgr,
            pnp,
            target_sq=sq,
            fk_pinch_board_mm=fk_pinch_board_mm,
            z_base_mm=z_base_mm,
            pitch_mm=self._pitch_mm,
            radius_mm=PAWN_BASE_RADIUS_MM,
            clamp_mm=MAX_IN_HAND_OFFSET_MM,
        )
        return InHandOffsetMeasurement(
            ok=meas.ok,
            reason=meas.reason,
            held_df_mm=meas.held_df_mm,
            held_dr_mm=meas.held_dr_mm,
            uncertainty_mm=meas.uncertainty_mm,
            pawn_detected=meas.pawn_detected,
            clamped=meas.clamped,
            frame_path=frame_path,
            diagnostics={
                **meas.diagnostics,
                "exposure_gain": gain,
                "reference_exposure_gain": ref.get("exposure_gain"),
            },
        )

    def verify_post_release(
        self,
        from_sq: str,
        to_sq: str,
        *,
        center_piece: bool = False,
        before_neighbors_mm: Mapping[str, tuple[float, float]] | None = None,
        save_dir: Path | None = None,
        piece_spec: PieceTransferSpec | None = None,
    ) -> dict[str, Any]:
        """Verify clear-board post-release state: ``from_sq`` empty, ``to_sq`` occupied, bystanders undisturbed."""
        src = normalize_square(from_sq)
        dst = normalize_square(to_sq)
        bystander_req: list[str] = []
        if before_neighbors_mm is not None:
            for k in before_neighbors_mm:
                nk = normalize_square(k)
                if nk not in {src, dst}:
                    bystander_req.append(nk)
        scope = list(
            dict.fromkeys([src, dst, *bystander_req, *adjacent_squares(src), *adjacent_squares(dst)])
        )

        def _frame_reg_meta(fr: Mapping[str, Any], attempt_idx: int, path_s: str | None) -> dict[str, Any]:
            ri = fr.get("reg_info") if isinstance(fr.get("reg_info"), Mapping) else {}
            holdout = ri.get("grid_holdout_max_mm")
            return {
                "attempt": int(attempt_idx),
                "grid_rmse_mm": fr.get("grid_rmse_mm"),
                "grid_holdout_max_mm": round(float(holdout), 4) if isinstance(holdout, (int, float)) and math.isfinite(float(holdout)) else None,
                "markers": list(ri.get("markers", [])) if isinstance(ri.get("markers"), (list, tuple)) else [],
                "frame_path": path_s,
            }

        registration_rejects: list[dict[str, Any]] = []
        best_valid_fallback: tuple[tuple[float, float], np.ndarray, str | None, dict[str, Any], int] | None = None
        bgr: np.ndarray | None = None
        fpath: str | None = None
        frame_res: dict[str, Any] | None = None
        accepted_attempt = 0
        accepted_clean_reg = False
        max_acq_attempts = 16 if center_piece else POST_RELEASE_REG_MAX_ATTEMPTS
        for attempt in range(1, max_acq_attempts + 1):
            if attempt > 1:
                self._sleep(0.30)
            cand_bgr = self._capture_frame(video_size=self.video_size)
            if cand_bgr is None:
                continue
            cand_path = self._save_frame(cand_bgr, save_dir, f"post_release_{src}_{dst}.jpg")
            cand_kw: dict[str, Any] = {
                "from_sq": src,
                "to_sq": dst,
                "frame_path": cand_path,
                "include_bgr": True,
            }
            if piece_spec is not None:
                cand_kw["piece_spec"] = piece_spec
            cand_res = self._observe_single_frame(cand_bgr, scope, **cand_kw)
            if not cand_res["reg_valid"]:
                meta = _frame_reg_meta(cand_res, attempt, cand_path)
                meta["reason"] = f"registration_invalid:{cand_res['reg_reason']}"
                registration_rejects.append(meta)
                bgr, fpath, frame_res, accepted_attempt = cand_bgr, cand_path, cand_res, attempt
                continue
            if center_piece and not cand_res["squares"][src]["rim"].get("rim_inliers"):
                bgr, fpath, frame_res, accepted_attempt = cand_bgr, cand_path, cand_res, attempt
                continue
            qual_issue = _registration_quality_issue(cand_res)
            ri = cand_res.get("reg_info") if isinstance(cand_res.get("reg_info"), Mapping) else {}
            rmse_val = float(cand_res["grid_rmse_mm"]) if isinstance(cand_res.get("grid_rmse_mm"), (int, float)) else 0.0
            hold_val = float(ri["grid_holdout_max_mm"]) if isinstance(ri.get("grid_holdout_max_mm"), (int, float)) else 0.0
            score = (rmse_val, hold_val)
            if best_valid_fallback is None or score < best_valid_fallback[0]:
                best_valid_fallback = (score, cand_bgr, cand_path, cand_res, attempt)
            if qual_issue is not None:
                meta = _frame_reg_meta(cand_res, attempt, cand_path)
                meta["reason"] = qual_issue
                registration_rejects.append(meta)
                continue
            bgr, fpath, frame_res, accepted_attempt = cand_bgr, cand_path, cand_res, attempt
            accepted_clean_reg = True
            break

        if not accepted_clean_reg and best_valid_fallback is not None:
            _, bgr, fpath, frame_res, accepted_attempt = best_valid_fallback

        if bgr is None or frame_res is None:
            return {
                "ok": False,
                "reason": "camera_capture_failed",
                "failure_category": "camera_failure",
                "from_sq": src,
                "to_sq": dst,
                "from_empty": False,
                "to_occupied": False,
                "from_status": "error",
                "to_status": "error",
                "to_df_mm": None,
                "to_dr_mm": None,
                "to_error_mm": None,
                "to_uncertainty_mm": 99.0,
                "grid_rmse_mm": None,
                "foot_refined": False,
                "neighbors_mm": {},
                "neighbor_shifts_mm": {},
                "median_neighbor_shifts_mm": {},
                "max_neighbor_shift_mm": None,
                "neighbors_undisturbed": False,
                "confirmed_disturbed_neighbors": [],
                "unobserved_neighbors": [],
                "neighbor_diagnostics": {},
                "registration_rejects": registration_rejects,
                "consensus_frames": [],
                "frame_path": None,
            }

        if not frame_res["reg_valid"]:
            return {
                "ok": False,
                "reason": f"registration_failed:{frame_res['reg_reason']}",
                "failure_category": "registration_failure",
                "from_sq": src,
                "to_sq": dst,
                "from_empty": False,
                "to_occupied": False,
                "from_status": "error",
                "to_status": "error",
                "to_df_mm": None,
                "to_dr_mm": None,
                "to_error_mm": None,
                "to_uncertainty_mm": 99.0,
                "grid_rmse_mm": frame_res["grid_rmse_mm"],
                "foot_refined": False,
                "neighbors_mm": {},
                "neighbor_shifts_mm": {},
                "median_neighbor_shifts_mm": {},
                "max_neighbor_shift_mm": None,
                "neighbors_undisturbed": False,
                "confirmed_disturbed_neighbors": [],
                "unobserved_neighbors": [],
                "neighbor_diagnostics": {},
                "registration_diagnostics": dict(frame_res.get("reg_info", {})),
                "registration_rejects": registration_rejects,
                "consensus_frames": [],
                "frame_path": fpath,
            }

        def _evaluate_neighbors(fr: dict[str, Any]) -> dict[str, Any]:
            sqs = fr["squares"]
            nb_after: dict[str, tuple[float, float]] = {}
            for sq, info in sqs.items():
                if sq in {src, dst}:
                    continue
                if info["status"] == "occupied" and info["df_mm"] is not None and info["dr_mm"] is not None:
                    nb_after[sq] = (float(info["df_mm"]), float(info["dr_mm"]))
            nb_shifts: dict[str, float | None] = {}
            conf_dist: list[str] = []
            unobs: list[str] = []
            nb_diag: dict[str, dict[str, Any]] = {}
            pnp_after = fr.get("pnp")
            if before_neighbors_mm is not None:
                for raw_nsq, before_xy in before_neighbors_mm.items():
                    nsq = normalize_square(raw_nsq)
                    if nsq in {src, dst}:
                        continue
                    after_xy = nb_after.get(nsq)
                    sq_after = sqs.get(nsq, {})
                    # If Gyroid marked a pre-existing crowded bystander as 'ambiguous' OR fell back
                    # to an unrefined ~5mm-jitter seed on a bystander, verify its base rim directly
                    # at before_xy on the PnP plane for an apples-to-apples shift check.
                    # Never bypass an 'occluded' or 'empty' observation via a prior position.
                    needs_direct_rim = (
                        pnp_after is not None
                        and (
                            (after_xy is None and sq_after.get("status") == "ambiguous")
                            or (after_xy is not None and bool(sq_after.get("rim", {}).get("rim_fallback")))
                        )
                    )
                    direct_rim_used = False
                    if needs_direct_rim:
                        ncx, ncy = square_center_mm(nsq, self._pitch_mm)
                        nb_r = (
                            piece_spec.neighbor_radius_map().get(nsq, PAWN_BASE_RADIUS_MM)
                            if piece_spec is not None and piece_spec.is_non_pawn
                            else PAWN_BASE_RADIUS_MM
                        )
                        rim_nb = refine_pawn_base_on_board(
                            fr["bgr"],
                            pnp_after,
                            (ncx + float(before_xy[0]), ncy + float(before_xy[1])),
                            radius_mm=nb_r,
                            adaptive_contrast=True,
                            max_shift_mm=5.0,
                        )
                        if rim_nb is not None:
                            after_xy = (float(rim_nb["x_mm"]) - ncx, float(rim_nb["y_mm"]) - ncy)
                            nb_after[nsq] = (round(after_xy[0], 3), round(after_xy[1], 3))
                            direct_rim_used = True
                    nb_status = str(sq_after.get("status", "unknown"))
                    nb_reason = str(sq_after.get("reason", "unknown"))
                    if after_xy is None:
                        nb_shifts[nsq] = None
                        if nb_status == "empty":
                            # Positively observed clear empty board tile where a bystander stood.
                            outcome = "disturbed_absent"
                            conf_dist.append(f"{nsq}:absent")
                        else:
                            # Failure to observe (occluded/ambiguous/error) — fail-closed, NOT confirmed disturbance.
                            outcome = "unobserved"
                            unobs.append(f"{nsq}:{nb_status}:{nb_reason}")
                    else:
                        shift = float(math.hypot(after_xy[0] - float(before_xy[0]), after_xy[1] - float(before_xy[1])))
                        nb_shifts[nsq] = round(shift, 3)
                        if shift > NEIGHBOR_UNDISTURBED_MAX_SHIFT_MM:
                            outcome = "disturbed_shifted"
                            conf_dist.append(f"{nsq}:shifted_{shift:.1f}mm")
                        else:
                            outcome = "undisturbed"
                    nb_diag[nsq] = {
                        "outcome": outcome,
                        "status": nb_status,
                        "reason": nb_reason,
                        "candidate_count": int(sq_after.get("candidate_count", 0)),
                        "shift_mm": nb_shifts[nsq],
                        "direct_rim_recheck": direct_rim_used,
                        "surface": dict(sq_after.get("surface", {})),
                        "rim": dict(sq_after.get("rim", {})),
                        **(
                            {"candidate_diagnostics": dict(sq_after["candidate_diagnostics"])}
                            if isinstance(sq_after.get("candidate_diagnostics"), Mapping)
                            else {}
                        ),
                    }
            return {
                "frame_res": fr,
                "neighbors_after": nb_after,
                "neighbor_shifts": nb_shifts,
                "confirmed_disturbed": conf_dist,
                "unobserved_neighbors": unobs,
                "neighbor_diagnostics": nb_diag,
            }

        init_eval = _evaluate_neighbors(frame_res)
        init_meta = _frame_reg_meta(frame_res, accepted_attempt, fpath)
        init_meta["neighbor_shifts_mm"] = dict(init_eval["neighbor_shifts"])
        init_meta["clean_registration"] = bool(accepted_clean_reg)
        consensus_evals: list[dict[str, Any]] = [init_eval]
        consensus_frames_meta: list[dict[str, Any]] = [init_meta]

        # When any neighbor appears disturbed, require multi-frame median consensus (2-3 fresh frames)
        # so a single noisy/shifted registration frame cannot trigger a false neighbors_disturbed abort.
        if before_neighbors_mm is not None and init_eval["confirmed_disturbed"]:
            needed_extra = POST_RELEASE_CONSENSUS_FRAMES - 1
            extra_budget = needed_extra + 3
            extra_collected = 0
            for extra_i in range(1, extra_budget + 1):
                if extra_collected >= needed_extra:
                    break
                self._sleep(0.25)
                ex_bgr = self._capture_frame(video_size=self.video_size)
                if ex_bgr is None:
                    continue
                ex_attempt = accepted_attempt + extra_i
                ex_path = self._save_frame(ex_bgr, save_dir, f"post_release_{src}_{dst}_c{extra_collected + 1}.jpg")
                ex_kw: dict[str, Any] = {
                    "from_sq": src,
                    "to_sq": dst,
                    "frame_path": ex_path,
                    "include_bgr": True,
                }
                if piece_spec is not None:
                    ex_kw["piece_spec"] = piece_spec
                ex_res = self._observe_single_frame(ex_bgr, scope, **ex_kw)
                if not ex_res["reg_valid"]:
                    meta = _frame_reg_meta(ex_res, ex_attempt, ex_path)
                    meta["reason"] = f"consensus_registration_invalid:{ex_res['reg_reason']}"
                    registration_rejects.append(meta)
                    continue
                ex_qual = _registration_quality_issue(ex_res)
                if ex_qual is not None:
                    meta = _frame_reg_meta(ex_res, ex_attempt, ex_path)
                    meta["reason"] = f"consensus_{ex_qual}"
                    registration_rejects.append(meta)
                    continue
                ex_eval = _evaluate_neighbors(ex_res)
                ex_meta = _frame_reg_meta(ex_res, ex_attempt, ex_path)
                ex_meta["neighbor_shifts_mm"] = dict(ex_eval["neighbor_shifts"])
                ex_meta["clean_registration"] = True
                consensus_evals.append(ex_eval)
                consensus_frames_meta.append(ex_meta)
                extra_collected += 1

        # Prefer clean-registration consensus frames if at least 2 were gathered.
        clean_indices = [i for i, m in enumerate(consensus_frames_meta) if m.get("clean_registration")]
        active_evals = (
            [consensus_evals[i] for i in clean_indices]
            if len(clean_indices) >= 2
            else consensus_evals
        )
        rep_eval = active_evals[-1]
        frame_res = rep_eval["frame_res"]
        fpath = frame_res.get("frame_path") or fpath
        squares = frame_res["squares"]
        from_info = squares[src]
        to_info = squares[dst]
        from_empty = from_info["status"] == "empty"
        to_occupied = (
            to_info["status"] == "occupied"
            and int(to_info["candidate_count"]) == 1
            and to_info["df_mm"] is not None
            and to_info["dr_mm"] is not None
        )
        to_df = float(to_info["df_mm"]) if to_occupied else None
        to_dr = float(to_info["dr_mm"]) if to_occupied else None
        to_err = round(math.hypot(to_df, to_dr), 3) if (to_df is not None and to_dr is not None) else None

        neighbors_after = dict(rep_eval["neighbors_after"])
        neighbor_shifts: dict[str, float | None] = {}
        median_neighbor_shifts: dict[str, float | None] = {}
        confirmed_disturbed: list[str] = []
        unobserved_neighbors: list[str] = []
        neighbor_diagnostics = {k: dict(v) for k, v in rep_eval["neighbor_diagnostics"].items()}

        if before_neighbors_mm is not None:
            majority_needed = (len(active_evals) + 1) // 2
            for raw_nsq in before_neighbors_mm:
                nsq = normalize_square(raw_nsq)
                if nsq in {src, dst}:
                    continue
                vals = [
                    ev["neighbor_shifts"].get(nsq)
                    for ev in active_evals
                    if isinstance(ev["neighbor_shifts"].get(nsq), (int, float))
                ]
                outcomes = [
                    ev["neighbor_diagnostics"].get(nsq, {}).get("outcome")
                    for ev in active_evals
                ]
                absent_cnt = sum(1 for oc in outcomes if oc == "disturbed_absent")
                if absent_cnt >= majority_needed:
                    median_neighbor_shifts[nsq] = None
                    neighbor_shifts[nsq] = None
                    confirmed_disturbed.append(f"{nsq}:absent")
                    if nsq in neighbor_diagnostics:
                        neighbor_diagnostics[nsq]["outcome"] = "disturbed_absent"
                        neighbor_diagnostics[nsq]["shift_mm"] = None
                elif vals:
                    med_shift = round(float(np.median([float(v) for v in vals])), 3)
                    median_neighbor_shifts[nsq] = med_shift
                    neighbor_shifts[nsq] = med_shift
                    if med_shift > NEIGHBOR_UNDISTURBED_MAX_SHIFT_MM:
                        confirmed_disturbed.append(f"{nsq}:shifted_{med_shift:.1f}mm")
                        if nsq in neighbor_diagnostics:
                            neighbor_diagnostics[nsq]["outcome"] = "disturbed_shifted"
                            neighbor_diagnostics[nsq]["shift_mm"] = med_shift
                    else:
                        if nsq in neighbor_diagnostics:
                            neighbor_diagnostics[nsq]["outcome"] = "undisturbed"
                            neighbor_diagnostics[nsq]["shift_mm"] = med_shift
                else:
                    median_neighbor_shifts[nsq] = None
                    neighbor_shifts[nsq] = None
                    nb_status = str(squares.get(nsq, {}).get("status", "unknown"))
                    nb_reason = str(squares.get(nsq, {}).get("reason", "unknown"))
                    unobserved_neighbors.append(f"{nsq}:{nb_status}:{nb_reason}")
                    if nsq in neighbor_diagnostics:
                        neighbor_diagnostics[nsq]["outcome"] = "unobserved"
                        neighbor_diagnostics[nsq]["shift_mm"] = None

        numeric_shifts = [v for v in neighbor_shifts.values() if v is not None]
        max_shift = round(max(numeric_shifts), 3) if numeric_shifts else (0.0 if before_neighbors_mm is not None else None)
        neighbors_undisturbed = len(confirmed_disturbed) == 0 and len(unobserved_neighbors) == 0

        if center_piece:
            # Verify re-placement only. Accuracy needs settled readbacks.
            ok = bool(src == dst and to_info["rim"].get("rim_inliers") and to_occupied and neighbors_undisturbed
                      and max_shift is not None and max_shift <= 2)
        else:
            ok = bool(from_empty and to_occupied and neighbors_undisturbed)
        if ok:
            reason = "replaced" if center_piece else "transfer_verified"
            failure_category = "verified"
        elif center_piece:
            if not neighbors_undisturbed:
                if confirmed_disturbed and unobserved_neighbors:
                    reason = (
                        f"neighbors_disturbed:{','.join(confirmed_disturbed)};"
                        f"neighbors_unobserved:{','.join(unobserved_neighbors)}"
                    )
                    failure_category = "neighbor_disturbance"
                elif confirmed_disturbed:
                    reason = f"neighbors_disturbed:{','.join(confirmed_disturbed)}"
                    failure_category = "neighbor_disturbance"
                else:
                    reason = f"neighbors_unobserved:{','.join(unobserved_neighbors)}"
                    failure_category = "neighbor_observation_failure"
            else:
                reason = "unverified_replacement"
                failure_category = "centering_unverified"
        elif not from_empty:
            reason = f"from_sq_not_empty:{from_info['status']}:{from_info['reason']}"
            failure_category = "release_failure" if from_info["status"] == "occupied" else "observation_failure"
        elif not to_occupied:
            reason = f"to_sq_not_occupied:{to_info['status']}:{to_info['reason']}"
            failure_category = "release_failure" if to_info["status"] == "empty" else "observation_failure"
        else:
            if confirmed_disturbed and unobserved_neighbors:
                reason = (
                    f"neighbors_disturbed:{','.join(confirmed_disturbed)};"
                    f"neighbors_unobserved:{','.join(unobserved_neighbors)}"
                )
                failure_category = "neighbor_disturbance"
            elif confirmed_disturbed:
                reason = f"neighbors_disturbed:{','.join(confirmed_disturbed)}"
                failure_category = "neighbor_disturbance"
            else:
                reason = f"neighbors_unobserved:{','.join(unobserved_neighbors)}"
                failure_category = "neighbor_observation_failure"

        return {
            "ok": ok,
            "reason": reason,
            "failure_category": failure_category,
            **({"piece_family": piece_spec.piece_family, "piece_profile_id": piece_spec.profile_id, "base_radius_mm": round(piece_spec.base_radius_mm, 3)} if piece_spec is not None and piece_spec.is_non_pawn else {}),
            "from_sq": src,
            "to_sq": dst,
            "from_empty": from_empty,
            "to_occupied": to_occupied,
            "from_status": from_info["status"],
            "to_status": to_info["status"],
            "to_df_mm": round(to_df, 3) if to_df is not None else None,
            "to_dr_mm": round(to_dr, 3) if to_dr is not None else None,
            "to_error_mm": to_err,
            "to_uncertainty_mm": float(to_info["uncertainty_mm"]),
            "exposure_gain": frame_res["exposure_gain"],
            "grid_rmse_mm": frame_res["grid_rmse_mm"],
            "foot_refined": bool(to_info["foot_refined"]),
            "neighbors_mm": neighbors_after,
            "neighbor_shifts_mm": neighbor_shifts,
            "median_neighbor_shifts_mm": median_neighbor_shifts,
            "max_neighbor_shift_mm": max_shift,
            "neighbors_undisturbed": neighbors_undisturbed,
            "confirmed_disturbed_neighbors": confirmed_disturbed,
            "unobserved_neighbors": unobserved_neighbors,
            "neighbor_diagnostics": neighbor_diagnostics,
            "registration_rejects": registration_rejects,
            "consensus_frames": consensus_frames_meta,
            "from_diagnostics": {
                "status": from_info["status"],
                "reason": from_info["reason"],
                "candidate_count": int(from_info["candidate_count"]),
                "surface": dict(from_info.get("surface", {})),
                **(
                    {"candidate_diagnostics": dict(from_info["candidate_diagnostics"])}
                    if isinstance(from_info.get("candidate_diagnostics"), Mapping)
                    else {}
                ),
            },
            "to_diagnostics": {
                "status": to_info["status"],
                "reason": to_info["reason"],
                "candidate_count": int(to_info["candidate_count"]),
                "surface": dict(to_info.get("surface", {})),
                "rim": dict(to_info.get("rim", {})),
                **(
                    {"candidate_diagnostics": dict(to_info["candidate_diagnostics"])}
                    if isinstance(to_info.get("candidate_diagnostics"), Mapping)
                    else {}
                ),
            },
            "registration_diagnostics": dict(frame_res.get("reg_info", {})),
            "frame_path": fpath,
        }


__all__ = [
    "BoardObserver",
    "DEFAULT_GYROID_OPTICS_PATH",
    "DEFAULT_GYROID_WORLD_STATE_DB",
    "DEFAULT_PITCH_MM",
    "GyroidBoardObserver",
    "InHandOffsetMeasurement",
    "MAX_IN_HAND_OFFSET_MM",
    "PAWN_BASE_RADIUS_MM",
    "PawnObservation",
    "adjacent_squares",
    "ensure_gyroid_importable",
    "fit_board_pnp_from_frame",
    "measure_in_hand_from_frames",
    "normalize_square",
    "overhead_camera_intrinsics",
    "plane_homography_from_pnp",
    "read_world_state_fast_path",
    "refine_pawn_base_on_board",
    "square_center_mm",
    "square_from_board_mm",
]
