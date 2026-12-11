"""Dynamic AprilTag & fiducial camera self-calibration for non-rigid mounts and drift resilience.

Robot-independent core module designed so compliant camera mounts (such as elastic/rubber-band
wrist cameras) and fixed workcell cameras remain metrically accurate online without requiring
rigid mechanical remounting:

- **Multi-pass robust ``DICT_APRILTAG_36h11`` detection**: combines raw native AprilTag quad
  detection, CLAHE + unsharp-masked passes, subpixel corner refinement, and optional 2x upscale
  so small or low-contrast workspace tags are recovered reliably.
- **Physical-instance disambiguation**: never assumes integer ``tag_id`` is globally unique
  (handling duplicated physical IDs such as ``ID 0`` on desk paper vs. robot link) by filtering
  on ``role == "static_workspace"``, apparent scale consistency, workspace bounds, and geometric
  pose consensus.
- **Single-tag IPPE-Square + multi-tag SQPnP + multi-frame SE(3) hand-eye fusion**: recovers
  live ``T_world_cam`` and live hand-eye ``T_parent_cam = inv(T_world_parent) @ T_world_cam``
  under large mount shifts (e.g., +/-20 mm, +/-15 deg), then propagates ``T_world_cam(q)`` cleanly
  to downstream poses even when tags leave the close-up field of view.
- **Fixed-camera drift audit & dynamic re-anchoring**: detects bumps on overhead/side cameras
  against static workspace anchors and updates ``P_3x4`` or fails closed.
- **Zero hardware I/O**: operates purely on supplied image arrays, kinematics transforms, and
  hash-bound ``WorkspaceFiducialMap.v1`` manifests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

from .contracts import sha256_of

WORKSPACE_FIDUCIAL_MAP_SCHEMA = "action_harness.workspace_fiducial_map.v1"
DYNAMIC_CAMERA_EXTRINSICS_SCHEMA = "action_harness.dynamic_camera_extrinsics.v1"
FIXED_CAMERA_DRIFT_REPORT_SCHEMA = "action_harness.fixed_camera_drift_report.v1"


# ---------------------------------------------------------------------------
# SE(3) & projection helpers
# ---------------------------------------------------------------------------


def _rodrigues_to_rot(rvec: Sequence[float]) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return np.asarray(R, dtype=np.float64).reshape(3, 3)


def _rot_to_rodrigues(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64).reshape(3, 3))
    return np.asarray(rvec, dtype=np.float64).reshape(3)


def make_se3(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    T_arr = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T_arr[:3, :3]
    t = T_arr[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ t)
    return T_inv


def se3_delta_metrics(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """Return ``(translation_mm, rotation_deg)`` between two 4x4 SE(3) transforms."""
    Ta = np.asarray(T_a, dtype=np.float64).reshape(4, 4)
    Tb = np.asarray(T_b, dtype=np.float64).reshape(4, 4)
    trans_mm = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1000.0)
    R_rel = Ta[:3, :3].T @ Tb[:3, :3]
    tr = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = math.degrees(math.acos(tr))
    return trans_mm, rot_deg


def projection_matrix_from_k_and_se3(K: np.ndarray, T_cam_world: np.ndarray) -> np.ndarray:
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    Tc = np.asarray(T_cam_world, dtype=np.float64).reshape(4, 4)
    return K_arr @ Tc[:3, :]


def project_world_points_cv(
    K: np.ndarray,
    dist_coeffs: Sequence[float] | np.ndarray,
    T_cam_world: np.ndarray,
    xyz_world_m: np.ndarray,
) -> np.ndarray:
    """Project N×3 world points (m) into image pixels using OpenCV pinhole + distortion."""
    pts = np.asarray(xyz_world_m, dtype=np.float64).reshape(-1, 3)
    Tc = np.asarray(T_cam_world, dtype=np.float64).reshape(4, 4)
    rvec = _rot_to_rodrigues(Tc[:3, :3]).reshape(3, 1)
    tvec = Tc[:3, 3].reshape(3, 1)
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
    uv, _ = cv2.projectPoints(pts, rvec, tvec, np.asarray(K, dtype=np.float64).reshape(3, 3), dist)
    return uv.reshape(-1, 2)


def default_pinhole_intrinsics(width: int = 1920, height: int = 1080, hfov_deg: float = 82.0) -> tuple[np.ndarray, np.ndarray]:
    """Conservative nominal pinhole intrinsics for a 1080p RGB camera when lab intrinsics are absent."""
    fx = (0.5 * float(width)) / math.tan(math.radians(float(hfov_deg)) * 0.5)
    fy = fx
    K = np.array(
        [
            [fx, 0.0, 0.5 * float(width)],
            [0.0, fy, 0.5 * float(height)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64)
    return K, dist


def square_tag_corners_world(
    center_world_m: Sequence[float],
    size_m: float,
    *,
    normal_axis: Sequence[float] = (0.0, 0.0, 1.0),
    x_axis_hint: Sequence[float] = (1.0, 0.0, 0.0),
) -> tuple[tuple[float, float, float], ...]:
    """Construct canonical 4 square corners [TL, TR, BR, BL] in world coordinates for a planar tag."""
    c = np.asarray(center_world_m, dtype=np.float64).reshape(3)
    z_ax = np.asarray(normal_axis, dtype=np.float64).reshape(3)
    z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-12)
    x_hint = np.asarray(x_axis_hint, dtype=np.float64).reshape(3)
    x_ax = x_hint - float(np.dot(x_hint, z_ax)) * z_ax
    if float(np.linalg.norm(x_ax)) < 1e-6:
        x_ax = np.cross(np.array([0.0, 1.0, 0.0]), z_ax)
    x_ax = x_ax / max(float(np.linalg.norm(x_ax)), 1e-12)
    y_ax = np.cross(z_ax, x_ax)
    h = 0.5 * float(size_m)
    # Standard OpenCV ArUco/AprilTag order (clockwise looking down -Z onto tag):
    # TL=(-h,+h), TR=(+h,+h), BR=(+h,-h), BL=(-h,-h)
    local = [(-h, h), (h, h), (h, -h), (-h, -h)]
    corners = []
    for lx, ly in local:
        pt = c + lx * x_ax + ly * y_ax
        corners.append((float(pt[0]), float(pt[1]), float(pt[2])))
    return tuple(corners)


# ---------------------------------------------------------------------------
# Versioned provenance-bound data contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticFiducialAnchor:
    """One physically distinct fiducial instance anchored in ``bench_world`` coordinates."""

    anchor_id: str
    kind: str  # "apriltag_36h11" | "chessboard_grid_corner"
    tag_id: int | None
    role: str  # "static_workspace" | "robot_link"
    size_m: float
    corners_world_m: tuple[tuple[float, float, float], ...]
    status: str = "measured"
    expected_side_m_range: tuple[float, float] | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.anchor_id:
            raise ValueError("StaticFiducialAnchor requires non-empty anchor_id")
        if self.role not in ("static_workspace", "robot_link"):
            raise ValueError(f"Unsupported anchor role {self.role!r}")
        if self.kind == "apriltag_36h11" and len(self.corners_world_m) != 4:
            raise ValueError(f"AprilTag anchor {self.anchor_id!r} requires exactly 4 world corners")
        if not math.isfinite(float(self.size_m)) or float(self.size_m) <= 0.0:
            raise ValueError(f"Anchor {self.anchor_id!r} size_m must be > 0")

    @property
    def center_world_m(self) -> np.ndarray:
        return np.asarray(self.corners_world_m, dtype=np.float64).mean(axis=0)

    def to_json(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "kind": self.kind,
            "tag_id": self.tag_id,
            "role": self.role,
            "size_m": float(self.size_m),
            "corners_world_m": [[round(float(v), 6) for v in pt] for pt in self.corners_world_m],
            "status": self.status,
            "expected_side_m_range": (
                None
                if self.expected_side_m_range is None
                else [float(self.expected_side_m_range[0]), float(self.expected_side_m_range[1])]
            ),
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "StaticFiducialAnchor":
        rng = payload.get("expected_side_m_range")
        return cls(
            anchor_id=str(payload["anchor_id"]),
            kind=str(payload["kind"]),
            tag_id=None if payload.get("tag_id") is None else int(payload["tag_id"]),
            role=str(payload["role"]),
            size_m=float(payload["size_m"]),
            corners_world_m=tuple(
                (float(pt[0]), float(pt[1]), float(pt[2])) for pt in payload["corners_world_m"]
            ),
            status=str(payload.get("status", "measured")),
            expected_side_m_range=None if rng is None else (float(rng[0]), float(rng[1])),
            notes=str(payload.get("notes", "")),
        )


@dataclass(frozen=True)
class WorkspaceFiducialMap:
    """Hash-bound registry of static workspace AprilTags & board fiducials in world frame."""

    map_id: str
    frame_id: str
    anchors: tuple[StaticFiducialAnchor, ...]
    dictionary: str = "DICT_APRILTAG_36h11"
    source_calibration_sha256: str | None = None
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    schema: str = WORKSPACE_FIDUCIAL_MAP_SCHEMA
    notes: str = ""

    @property
    def static_apriltag_anchors(self) -> tuple[StaticFiducialAnchor, ...]:
        return tuple(
            a for a in self.anchors if a.role == "static_workspace" and a.kind == "apriltag_36h11"
        )

    @property
    def map_sha256(self) -> str:
        body = {
            "schema": self.schema,
            "map_id": self.map_id,
            "frame_id": self.frame_id,
            "dictionary": self.dictionary,
            "source_calibration_sha256": self.source_calibration_sha256,
            "anchors": [a.to_json() for a in self.anchors],
        }
        return sha256_of(body)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "map_id": self.map_id,
            "frame_id": self.frame_id,
            "dictionary": self.dictionary,
            "source_calibration_sha256": self.source_calibration_sha256,
            "created_utc": self.created_utc,
            "map_sha256": self.map_sha256,
            "anchors": [a.to_json() for a in self.anchors],
            "notes": self.notes,
        }

    def save(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "WorkspaceFiducialMap":
        if payload.get("schema") != WORKSPACE_FIDUCIAL_MAP_SCHEMA:
            raise ValueError(f"Unexpected WorkspaceFiducialMap schema: {payload.get('schema')!r}")
        obj = cls(
            map_id=str(payload["map_id"]),
            frame_id=str(payload["frame_id"]),
            anchors=tuple(StaticFiducialAnchor.from_json(a) for a in payload.get("anchors", ())),
            dictionary=str(payload.get("dictionary", "DICT_APRILTAG_36h11")),
            source_calibration_sha256=payload.get("source_calibration_sha256"),
            created_utc=str(payload.get("created_utc", "")),
            notes=str(payload.get("notes", "")),
        )
        expected = payload.get("map_sha256")
        if expected is not None and str(expected) != obj.map_sha256:
            raise ValueError(
                f"WorkspaceFiducialMap digest mismatch: declared={expected}, computed={obj.map_sha256}"
            )
        return obj

    @classmethod
    def load(cls, path: Path) -> "WorkspaceFiducialMap":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class DetectedAprilTag:
    """One subpixel-refined AprilTag detection in image coordinates."""

    tag_id: int
    corners_px: tuple[tuple[float, float], ...]  # 4 corners [TL, TR, BR, BL]
    center_px: tuple[float, float]
    edge_lengths_px: tuple[float, ...]
    mean_edge_px: float
    pass_name: str
    confidence: float

    def corners_array(self) -> np.ndarray:
        return np.asarray(self.corners_px, dtype=np.float64).reshape(4, 2)

    def to_json(self) -> dict[str, Any]:
        return {
            "tag_id": int(self.tag_id),
            "corners_px": [[round(float(x), 3), round(float(y), 3)] for x, y in self.corners_px],
            "center_px": [round(float(self.center_px[0]), 2), round(float(self.center_px[1]), 2)],
            "edge_lengths_px": [round(float(e), 2) for e in self.edge_lengths_px],
            "mean_edge_px": round(float(self.mean_edge_px), 2),
            "pass_name": self.pass_name,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(frozen=True)
class DynamicCameraExtrinsics:
    """Live dynamically-recalibrated camera extrinsics (and hand-eye transform for wrist cameras)."""

    camera_id: str
    frame_id: str
    parent_link_frame: str | None
    valid: bool
    T_world_cam_4x4: tuple[tuple[float, ...], ...] | None
    T_cam_world_4x4: tuple[tuple[float, ...], ...] | None
    T_parent_cam_4x4: tuple[tuple[float, ...], ...] | None
    K_3x3: tuple[tuple[float, ...], ...]
    dist_coeffs: tuple[float, ...]
    P_3x4: tuple[tuple[float, ...], ...] | None
    reproj_rmse_px: float | None
    reproj_max_px: float | None
    anchors_used: tuple[str, ...]
    num_correspondences: int
    drift_translation_mm: float | None
    drift_rotation_deg: float | None
    observed_monotonic_s: float
    max_age_s: float
    fiducial_map_sha256: str
    method: str
    abstention_reason: str | None = None
    schema: str = DYNAMIC_CAMERA_EXTRINSICS_SCHEMA

    def project(self, xyz_world_m: Sequence[float]) -> np.ndarray:
        if not self.valid or self.T_cam_world_4x4 is None:
            raise ValueError(f"Cannot project through invalid DynamicCameraExtrinsics: {self.abstention_reason}")
        K = np.asarray(self.K_3x3, dtype=np.float64)
        dist = np.asarray(self.dist_coeffs, dtype=np.float64)
        Tc = np.asarray(self.T_cam_world_4x4, dtype=np.float64)
        pts = np.asarray(xyz_world_m, dtype=np.float64)
        single = pts.ndim == 1
        uv = project_world_points_cv(K, dist, Tc, pts.reshape(1, 3) if single else pts.reshape(-1, 3))
        return uv[0] if single else uv

    def predict_at_parent_pose(self, T_world_parent_4x4: np.ndarray) -> "DynamicCameraExtrinsics":
        """Propagate live hand-eye ``T_parent_cam`` to any new robot pose ``T_world_parent``."""
        if not self.valid or self.T_parent_cam_4x4 is None:
            raise ValueError("Cannot propagate without a valid live hand-eye T_parent_cam_4x4.")
        Twp = np.asarray(T_world_parent_4x4, dtype=np.float64).reshape(4, 4)
        Tpc = np.asarray(self.T_parent_cam_4x4, dtype=np.float64).reshape(4, 4)
        Twc = Twp @ Tpc
        Tcw = invert_se3(Twc)
        K = np.asarray(self.K_3x3, dtype=np.float64)
        P = projection_matrix_from_k_and_se3(K, Tcw)
        return DynamicCameraExtrinsics(
            camera_id=self.camera_id,
            frame_id=self.frame_id,
            parent_link_frame=self.parent_link_frame,
            valid=True,
            T_world_cam_4x4=tuple(tuple(float(v) for v in row) for row in Twc),
            T_cam_world_4x4=tuple(tuple(float(v) for v in row) for row in Tcw),
            T_parent_cam_4x4=self.T_parent_cam_4x4,
            K_3x3=self.K_3x3,
            dist_coeffs=self.dist_coeffs,
            P_3x4=tuple(tuple(float(v) for v in row) for row in P),
            reproj_rmse_px=self.reproj_rmse_px,
            reproj_max_px=self.reproj_max_px,
            anchors_used=self.anchors_used,
            num_correspondences=self.num_correspondences,
            drift_translation_mm=self.drift_translation_mm,
            drift_rotation_deg=self.drift_rotation_deg,
            observed_monotonic_s=self.observed_monotonic_s,
            max_age_s=self.max_age_s,
            fiducial_map_sha256=self.fiducial_map_sha256,
            method=f"{self.method}+fk_propagated",
            abstention_reason=None,
        )

    def intersect_z_plane(self, uv_px: Sequence[float], z_m: float) -> np.ndarray:
        """Intersect an undistorted image ray with horizontal plane Z = z_m -> [x, y, z_m]."""
        if not self.valid or self.T_world_cam_4x4 is None:
            raise ValueError(f"Cannot intersect ray with invalid extrinsics: {self.abstention_reason}")
        K = np.asarray(self.K_3x3, dtype=np.float64)
        dist = np.asarray(self.dist_coeffs, dtype=np.float64)
        Twc = np.asarray(self.T_world_cam_4x4, dtype=np.float64)
        uv_arr = np.asarray([[float(uv_px[0]), float(uv_px[1])]], dtype=np.float64).reshape(1, 1, 2)
        undist = cv2.undistortPoints(uv_arr, K, dist).reshape(2)
        ray_cam = np.array([undist[0], undist[1], 1.0], dtype=np.float64)
        ray_world = Twc[:3, :3] @ ray_cam
        cam_pos = Twc[:3, 3]
        if abs(float(ray_world[2])) < 1e-9:
            raise ValueError("Camera ray is parallel to target Z plane.")
        lam = (float(z_m) - float(cam_pos[2])) / float(ray_world[2])
        if lam <= 0.0:
            raise ValueError("Target Z plane lies behind the camera.")
        pt = cam_pos + lam * ray_world
        return np.array([float(pt[0]), float(pt[1]), float(z_m)], dtype=np.float64)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "camera_id": self.camera_id,
            "frame_id": self.frame_id,
            "parent_link_frame": self.parent_link_frame,
            "valid": bool(self.valid),
            "T_world_cam_4x4": None if self.T_world_cam_4x4 is None else [[round(v, 6) for v in r] for r in self.T_world_cam_4x4],
            "T_cam_world_4x4": None if self.T_cam_world_4x4 is None else [[round(v, 6) for v in r] for r in self.T_cam_world_4x4],
            "T_parent_cam_4x4": None if self.T_parent_cam_4x4 is None else [[round(v, 6) for v in r] for r in self.T_parent_cam_4x4],
            "K_3x3": [[round(v, 4) for v in r] for r in self.K_3x3],
            "dist_coeffs": [round(v, 6) for v in self.dist_coeffs],
            "P_3x4": None if self.P_3x4 is None else [[round(v, 6) for v in r] for r in self.P_3x4],
            "reproj_rmse_px": None if self.reproj_rmse_px is None else round(float(self.reproj_rmse_px), 3),
            "reproj_max_px": None if self.reproj_max_px is None else round(float(self.reproj_max_px), 3),
            "anchors_used": list(self.anchors_used),
            "num_correspondences": int(self.num_correspondences),
            "drift_translation_mm": None if self.drift_translation_mm is None else round(float(self.drift_translation_mm), 3),
            "drift_rotation_deg": None if self.drift_rotation_deg is None else round(float(self.drift_rotation_deg), 3),
            "observed_monotonic_s": float(self.observed_monotonic_s),
            "max_age_s": float(self.max_age_s),
            "fiducial_map_sha256": self.fiducial_map_sha256,
            "method": self.method,
            "abstention_reason": self.abstention_reason,
        }


# ---------------------------------------------------------------------------
# Multi-pass robust AprilTag & chessboard-grid detection
# ---------------------------------------------------------------------------


def detect_apriltags_robust(
    img_bgr: np.ndarray,
    *,
    dictionary_id: int = cv2.aruco.DICT_APRILTAG_36h11,
    enable_upscale_pass: bool = False,
    min_edge_px: float = 12.0,
) -> list[DetectedAprilTag]:
    """Detect ``DICT_APRILTAG_36h11`` markers robustly across lighting/contrast/scale regimes."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    sharp = cv2.addWeighted(clahe, 1.45, cv2.GaussianBlur(clahe, (0, 0), 1.3), -0.45, 0)
    aruco_dict = cv2.aruco.getPredefinedDictionary(int(dictionary_id))

    passes: list[tuple[str, np.ndarray, float, int]] = [
        ("apriltag_raw", gray, 1.0, cv2.aruco.CORNER_REFINE_APRILTAG),
        ("apriltag_clahe", clahe, 1.0, cv2.aruco.CORNER_REFINE_APRILTAG),
        ("subpix_sharp", sharp, 1.0, cv2.aruco.CORNER_REFINE_SUBPIX),
    ]
    if enable_upscale_pass:
        up2 = cv2.resize(sharp, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        passes.append(("apriltag_up2", up2, 2.0, cv2.aruco.CORNER_REFINE_APRILTAG))

    subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.01)
    accepted: list[DetectedAprilTag] = []

    for pass_name, g_in, scale, refine_method in passes:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = refine_method
        params.aprilTagQuadDecimate = 1.0
        params.aprilTagMinClusterPixels = 5
        params.aprilTagMinWhiteBlackDiff = 4
        params.minMarkerPerimeterRate = 0.005
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 53
        params.adaptiveThreshWinSizeStep = 4
        params.errorCorrectionRate = 0.0
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners_list, ids, _ = detector.detectMarkers(g_in)
        if ids is None:
            continue
        for raw_c, raw_id in zip(corners_list, ids.reshape(-1), strict=True):
            tid = int(raw_id)
            pts = np.asarray(raw_c, dtype=np.float64).reshape(4, 2) / float(scale)
            edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
            mean_edge = float(np.mean(edges))
            if mean_edge < float(min_edge_px):
                continue
            # Subpixel polish on original full-res grayscale image for non-AprilTag-line passes
            margin = 6
            h_img, w_img = gray.shape[:2]
            if (
                refine_method != cv2.aruco.CORNER_REFINE_APRILTAG
                and np.all(pts[:, 0] >= margin)
                and np.all(pts[:, 0] <= w_img - 1 - margin)
                and np.all(pts[:, 1] >= margin)
                and np.all(pts[:, 1] <= h_img - 1 - margin)
            ):
                pts_f32 = pts.astype(np.float32).reshape(-1, 1, 2)
                refined = cv2.cornerSubPix(gray, pts_f32, (3, 3), (-1, -1), subpix_criteria)
                pts = refined.reshape(4, 2).astype(np.float64)
                edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
                mean_edge = float(np.mean(edges))

            center = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
            # Deduplicate detections of the same physical tag across passes
            if any(
                d.tag_id == tid
                and math.hypot(d.center_px[0] - center[0], d.center_px[1] - center[1]) < max(15.0, 0.35 * d.mean_edge_px)
                for d in accepted
            ):
                continue
            aspect_ratio = float(np.min(edges) / max(float(np.max(edges)), 1e-6))
            conf = float(np.clip(0.55 + 0.35 * min(1.0, mean_edge / 80.0) + 0.10 * aspect_ratio, 0.0, 0.99))
            accepted.append(
                DetectedAprilTag(
                    tag_id=tid,
                    corners_px=tuple((float(p[0]), float(p[1])) for p in pts),
                    center_px=center,
                    edge_lengths_px=tuple(float(e) for e in edges),
                    mean_edge_px=mean_edge,
                    pass_name=pass_name,
                    confidence=conf,
                )
            )
    return accepted


def detect_chessboard_grid_anchors(
    img_bgr: np.ndarray,
    *,
    pattern_sizes: Sequence[tuple[int, int]] = ((5, 5), (5, 4), (4, 4), (4, 3), (3, 3)),
) -> dict[str, Any] | None:
    """Detect high-contrast inner wooden chessboard corners as secondary static fiducials."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    for cols, rows in pattern_sizes:
        ok, corners = cv2.findChessboardCornersSB(
            gray,
            (int(cols), int(rows)),
            flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if ok and corners is not None:
            pts = corners.reshape(-1, 2).astype(np.float64)
            return {
                "pattern_cols_rows": [int(cols), int(rows)],
                "num_corners": int(len(pts)),
                "corners_px": pts,
            }
    return None


# ---------------------------------------------------------------------------
# Dynamic wrist-camera & multi-pose SE(3) hand-eye self-calibration
# ---------------------------------------------------------------------------


def _solve_single_tag_ippe(
    anchor: StaticFiducialAnchor,
    det: DetectedAprilTag,
    K: np.ndarray,
    dist: np.ndarray,
    *,
    T_world_cam_prior: np.ndarray | None = None,
    min_cam_z_m: float = 0.70,
) -> tuple[np.ndarray, float] | None:
    """Solve camera pose T_cam_world from a single planar AprilTag using IPPE-Square disambiguation."""
    world_pts = np.asarray(anchor.corners_world_m, dtype=np.float64).reshape(4, 3)
    img_pts = det.corners_array().reshape(4, 2)
    # Build canonical tag-local frame so IPPE_SQUARE receives exact planar square corners
    c_w = world_pts.mean(axis=0)
    x_ax = (world_pts[1] - world_pts[0]) + (world_pts[2] - world_pts[3])
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
    y_ax = (world_pts[0] - world_pts[3]) + (world_pts[1] - world_pts[2])
    y_ax = y_ax - float(np.dot(y_ax, x_ax)) * x_ax
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-12)
    z_ax = np.cross(x_ax, y_ax)
    z_ax /= max(float(np.linalg.norm(z_ax)), 1e-12)
    R_world_tag = np.column_stack([x_ax, y_ax, z_ax])
    T_world_tag = make_se3(R_world_tag, c_w)
    T_tag_world = invert_se3(T_world_tag)

    half = 0.5 * float(anchor.size_m)
    obj_local = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    ok, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
        obj_local, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok or not rvecs:
        return None

    best_Tcw: np.ndarray | None = None
    best_score = float("inf")
    for rv, tv, rerr in zip(rvecs, tvecs, reproj_errs.reshape(-1), strict=True):
        R_ct = _rodrigues_to_rot(rv.reshape(3))
        t_ct = np.asarray(tv, dtype=np.float64).reshape(3)
        if float(t_ct[2]) <= 0.02:
            continue
        T_cam_tag = make_se3(R_ct, t_ct)
        T_cam_world = T_cam_tag @ T_tag_world
        T_world_cam = invert_se3(T_cam_world)
        cam_z = float(T_world_cam[2, 3])
        # Reject physically inverted mirror solutions under the table
        if cam_z < float(min_cam_z_m):
            continue
        if T_world_cam_prior is not None:
            dt_mm, dr_deg = se3_delta_metrics(T_world_cam, T_world_cam_prior)
            score = float(rerr) + 0.05 * dt_mm + 0.25 * dr_deg
        else:
            # Prefer camera viewing tag from positive normal side (camera optical +Z opposes tag +Z)
            cam_fwd_w = T_world_cam[:3, 2]
            facing_penalty = 0.0 if float(np.dot(cam_fwd_w, z_ax)) < 0.0 else 100.0
            score = float(rerr) + facing_penalty
        if score < best_score:
            best_score = score
            best_Tcw = T_cam_world

    if best_Tcw is None:
        return None

    # Polish directly against world corners via Levenberg-Marquardt
    rv0 = _rot_to_rodrigues(best_Tcw[:3, :3]).reshape(3, 1)
    tv0 = best_Tcw[:3, 3].reshape(3, 1)
    rv_ref, tv_ref = cv2.solvePnPRefineLM(world_pts, img_pts, K, dist, rv0, tv0)
    T_cw_ref = make_se3(_rodrigues_to_rot(rv_ref.reshape(3)), tv_ref.reshape(3))
    pred = project_world_points_cv(K, dist, T_cw_ref, world_pts)
    rmse = float(np.sqrt(np.mean(np.sum((pred - img_pts) ** 2, axis=1))))
    return T_cw_ref, rmse


def match_detections_to_static_anchors(
    detections: Sequence[DetectedAprilTag],
    fiducial_map: WorkspaceFiducialMap,
    *,
    K: np.ndarray,
    dist_coeffs: Sequence[float] | np.ndarray,
    T_world_cam_prior: np.ndarray | None = None,
    max_prior_px: float = 280.0,
    min_cam_z_m: float = 0.70,
) -> list[tuple[StaticFiducialAnchor, DetectedAprilTag]]:
    """Associate image AprilTag detections to unique static workspace anchors safely.

    Explicitly handles physically duplicated integer tag IDs (e.g., ``ID 0`` on desk paper vs.
    ``ID 0`` on a robot link) by:
    1. Only considering ``role == "static_workspace"`` anchors.
    2. Using nominal prior projection + apparent scale consistency when ``T_world_cam_prior`` is
       available (bounded generously for +/-20 mm / +/-15 deg rubber-band shifts).
    3. Verifying single-tag IPPE physical camera height & distance sanity to reject link tags.
    """
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    anchors = fiducial_map.static_apriltag_anchors
    by_id: dict[int, list[StaticFiducialAnchor]] = {}
    for a in anchors:
        if a.tag_id is not None:
            by_id.setdefault(int(a.tag_id), []).append(a)

    matched: list[tuple[StaticFiducialAnchor, DetectedAprilTag]] = []
    used_anchors: set[str] = set()

    for det in detections:
        cands = [a for a in by_id.get(det.tag_id, ()) if a.anchor_id not in used_anchors]
        if not cands:
            continue

        best_anchor: StaticFiducialAnchor | None = None
        best_cost = float("inf")
        for cand in cands:
            # Verify apparent pixel size consistency if prior pose is known
            if T_world_cam_prior is not None:
                T_cw_prior = invert_se3(T_world_cam_prior)
                w_pts = np.asarray(cand.corners_world_m, dtype=np.float64)
                cam_z_pts = (T_cw_prior[:3, :3] @ w_pts.T + T_cw_prior[:3, 3:4])[2, :]
                if np.any(cam_z_pts <= 0.02):
                    continue
                pred_uv = project_world_points_cv(K_arr, dist, T_cw_prior, w_pts)
                pred_center = pred_uv.mean(axis=0)
                pred_edges = np.linalg.norm(np.roll(pred_uv, -1, axis=0) - pred_uv, axis=1)
                pred_side = float(np.mean(pred_edges))
                center_dist = math.hypot(det.center_px[0] - pred_center[0], det.center_px[1] - pred_center[1])
                scale_ratio = det.mean_edge_px / max(pred_side, 1e-6)
                if center_dist > float(max_prior_px) or not (0.45 <= scale_ratio <= 2.2):
                    continue
                cost = center_dist + 40.0 * abs(math.log(max(scale_ratio, 1e-6)))
            else:
                # Cold-start: require physically plausible IPPE pose above the workspace table
                ippe = _solve_single_tag_ippe(cand, det, K_arr, dist, min_cam_z_m=min_cam_z_m)
                if ippe is None:
                    continue
                T_cw_cand, r_err = ippe
                T_wc_cand = invert_se3(T_cw_cand)
                # Reject impossible distances (> 1.5 m from tag on a desktop bench)
                dist_m = float(np.linalg.norm(T_wc_cand[:3, 3] - cand.center_world_m))
                if dist_m > 1.5 or r_err > 12.0:
                    continue
                cost = r_err + 2.0 * dist_m

            if cost < best_cost:
                best_cost = cost
                best_anchor = cand

        if best_anchor is not None:
            matched.append((best_anchor, det))
            used_anchors.add(best_anchor.anchor_id)

    return matched


def calibrate_wrist_camera_from_apriltags(
    img_bgr: np.ndarray,
    *,
    camera_id: str = "wrist_camera",
    parent_link_frame: str = "ee_link",
    T_world_parent_4x4: np.ndarray,
    fiducial_map: WorkspaceFiducialMap,
    K: np.ndarray,
    dist_coeffs: Sequence[float] | np.ndarray,
    T_parent_cam_prior: np.ndarray | None = None,
    observed_monotonic_s: float = 0.0,
    max_age_s: float = 60.0,
    max_reproj_rmse_px: float = 4.0,
    max_drift_translation_mm: float = 40.0,
    max_drift_rotation_deg: float = 25.0,
    min_cam_z_m: float = 0.70,
    enable_upscale_pass: bool = False,
) -> DynamicCameraExtrinsics:
    """Dynamically calibrate live wrist camera pose & hand-eye transform from static AprilTags.

    Absorbs rubber-band mount creep/shift automatically on every call without modifying the mount,
    returning a fail-closed ``DynamicCameraExtrinsics`` record with explicit reprojection error
    and drift telemetry.
    """
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_arr = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    Twp = np.asarray(T_world_parent_4x4, dtype=np.float64).reshape(4, 4)
    Twc_prior = None if T_parent_cam_prior is None else Twp @ np.asarray(T_parent_cam_prior, dtype=np.float64).reshape(4, 4)

    def _abstain(reason: str, *, method: str = "apriltag_pnp") -> DynamicCameraExtrinsics:
        return DynamicCameraExtrinsics(
            camera_id=camera_id,
            frame_id=fiducial_map.frame_id,
            parent_link_frame=parent_link_frame,
            valid=False,
            T_world_cam_4x4=None,
            T_cam_world_4x4=None,
            T_parent_cam_4x4=None,
            K_3x3=tuple(tuple(float(v) for v in r) for r in K_arr),
            dist_coeffs=tuple(float(v) for v in dist_arr),
            P_3x4=None,
            reproj_rmse_px=None,
            reproj_max_px=None,
            anchors_used=(),
            num_correspondences=0,
            drift_translation_mm=None,
            drift_rotation_deg=None,
            observed_monotonic_s=float(observed_monotonic_s),
            max_age_s=float(max_age_s),
            fiducial_map_sha256=fiducial_map.map_sha256,
            method=method,
            abstention_reason=reason,
        )

    detections = detect_apriltags_robust(img_bgr, enable_upscale_pass=enable_upscale_pass)
    if not detections:
        return _abstain("no_apriltags_detected")

    matched = match_detections_to_static_anchors(
        detections,
        fiducial_map,
        K=K_arr,
        dist_coeffs=dist_arr,
        T_world_cam_prior=Twc_prior,
        min_cam_z_m=min_cam_z_m,
    )
    if not matched:
        return _abstain("no_detections_matched_static_workspace_anchors")

    world_pts = np.vstack([np.asarray(a.corners_world_m, dtype=np.float64) for a, _ in matched])
    img_pts = np.vstack([d.corners_array() for _, d in matched])
    anchors_used = tuple(a.anchor_id for a, _ in matched)

    T_cw: np.ndarray | None = None
    method = "apriltag_sqpnp_lm"
    if len(matched) == 1:
        method = "apriltag_ippe_square_lm"
        res = _solve_single_tag_ippe(
            matched[0][0],
            matched[0][1],
            K_arr,
            dist_arr,
            T_world_cam_prior=Twc_prior,
            min_cam_z_m=min_cam_z_m,
        )
        if res is None:
            return _abstain("ippe_square_no_physically_valid_solution", method=method)
        T_cw, _ = res
    else:
        ok, rvec, tvec = cv2.solvePnP(world_pts, img_pts, K_arr, dist_arr, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return _abstain("sqpnp_failed", method=method)
        rvec_ref, tvec_ref = cv2.solvePnPRefineLM(world_pts, img_pts, K_arr, dist_arr, rvec, tvec)
        T_cw = make_se3(_rodrigues_to_rot(rvec_ref.reshape(3)), tvec_ref.reshape(3))

    T_wc = invert_se3(T_cw)
    if float(T_wc[2, 3]) < float(min_cam_z_m):
        return _abstain(f"unphysical_camera_height_z={T_wc[2, 3]:.3f}m", method=method)

    pred_uv = project_world_points_cv(K_arr, dist_arr, T_cw, world_pts)
    errs = np.linalg.norm(pred_uv - img_pts, axis=1)
    reproj_rmse = float(np.sqrt(np.mean(errs ** 2)))
    reproj_max = float(np.max(errs))
    if reproj_rmse > float(max_reproj_rmse_px):
        return _abstain(
            f"reproj_rmse_exceeded({reproj_rmse:.2f}px > {max_reproj_rmse_px:.2f}px)",
            method=method,
        )

    T_parent_cam = invert_se3(Twp) @ T_wc
    drift_mm: float | None = None
    drift_deg: float | None = None
    if T_parent_cam_prior is not None:
        drift_mm, drift_deg = se3_delta_metrics(T_parent_cam, np.asarray(T_parent_cam_prior, dtype=np.float64))
        if drift_mm > float(max_drift_translation_mm) or drift_deg > float(max_drift_rotation_deg):
            return _abstain(
                f"implausible_mount_drift(trans={drift_mm:.1f}mm>{max_drift_translation_mm:.1f}mm or "
                f"rot={drift_deg:.1f}deg>{max_drift_rotation_deg:.1f}deg)",
                method=method,
            )

    P = projection_matrix_from_k_and_se3(K_arr, T_cw)
    return DynamicCameraExtrinsics(
        camera_id=camera_id,
        frame_id=fiducial_map.frame_id,
        parent_link_frame=parent_link_frame,
        valid=True,
        T_world_cam_4x4=tuple(tuple(float(v) for v in r) for r in T_wc),
        T_cam_world_4x4=tuple(tuple(float(v) for v in r) for r in T_cw),
        T_parent_cam_4x4=tuple(tuple(float(v) for v in r) for r in T_parent_cam),
        K_3x3=tuple(tuple(float(v) for v in r) for r in K_arr),
        dist_coeffs=tuple(float(v) for v in dist_arr),
        P_3x4=tuple(tuple(float(v) for v in r) for r in P),
        reproj_rmse_px=reproj_rmse,
        reproj_max_px=reproj_max,
        anchors_used=anchors_used,
        num_correspondences=int(len(world_pts)),
        drift_translation_mm=drift_mm,
        drift_rotation_deg=drift_deg,
        observed_monotonic_s=float(observed_monotonic_s),
        max_age_s=float(max_age_s),
        fiducial_map_sha256=fiducial_map.map_sha256,
        method=method,
        abstention_reason=None,
    )


def fuse_wrist_hand_eye_observations(
    observations: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    camera_id: str = "wrist_camera",
    parent_link_frame: str = "ee_link",
    fiducial_map: WorkspaceFiducialMap,
    K: np.ndarray,
    dist_coeffs: Sequence[float] | np.ndarray,
    T_parent_cam_prior: np.ndarray | None = None,
    observed_monotonic_s: float = 0.0,
    max_age_s: float = 60.0,
    max_reproj_rmse_px: float = 4.0,
    max_drift_translation_mm: float = 40.0,
    max_drift_rotation_deg: float = 25.0,
    min_cam_z_m: float = 0.70,
    enable_upscale_pass: bool = False,
) -> DynamicCameraExtrinsics:
    """Jointly solve 6-DOF hand-eye ``T_parent_cam`` across multiple wrist frames & arm poses.

    Each element of ``observations`` is ``(img_bgr, T_world_parent_4x4)``. Uses single-frame PnP
    to initialize ``T_parent_cam``, then runs Huber-robust nonlinear least squares minimizing
    joint pixel reprojection residuals across all matched static AprilTags in all frames.
    """
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_arr = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    frame_corrs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    anchors_seen: set[str] = set()
    init_T_pc: np.ndarray | None = None
    best_single_err = float("inf")

    for img_bgr, Twp_raw in observations:
        Twp = np.asarray(Twp_raw, dtype=np.float64).reshape(4, 4)
        single = calibrate_wrist_camera_from_apriltags(
            img_bgr,
            camera_id=camera_id,
            parent_link_frame=parent_link_frame,
            T_world_parent_4x4=Twp,
            fiducial_map=fiducial_map,
            K=K_arr,
            dist_coeffs=dist_arr,
            T_parent_cam_prior=T_parent_cam_prior,
            observed_monotonic_s=observed_monotonic_s,
            max_age_s=max_age_s,
            max_reproj_rmse_px=max(max_reproj_rmse_px * 2.0, 10.0),
            max_drift_translation_mm=max_drift_translation_mm,
            max_drift_rotation_deg=max_drift_rotation_deg,
            min_cam_z_m=min_cam_z_m,
            enable_upscale_pass=enable_upscale_pass,
        )
        dets = detect_apriltags_robust(img_bgr, enable_upscale_pass=enable_upscale_pass)
        Twc_prior = None if T_parent_cam_prior is None else Twp @ np.asarray(T_parent_cam_prior, dtype=np.float64)
        matched = match_detections_to_static_anchors(
            dets, fiducial_map, K=K_arr, dist_coeffs=dist_arr, T_world_cam_prior=Twc_prior, min_cam_z_m=min_cam_z_m
        )
        if not matched:
            continue
        w_pts = np.vstack([np.asarray(a.corners_world_m, dtype=np.float64) for a, _ in matched])
        i_pts = np.vstack([d.corners_array() for _, d in matched])
        frame_corrs.append((Twp, w_pts, i_pts))
        for a, _ in matched:
            anchors_seen.add(a.anchor_id)
        if single.valid and single.T_parent_cam_4x4 is not None and (single.reproj_rmse_px or 999.0) < best_single_err:
            best_single_err = float(single.reproj_rmse_px or 999.0)
            init_T_pc = np.asarray(single.T_parent_cam_4x4, dtype=np.float64)

    if not frame_corrs or init_T_pc is None:
        return DynamicCameraExtrinsics(
            camera_id=camera_id,
            frame_id=fiducial_map.frame_id,
            parent_link_frame=parent_link_frame,
            valid=False,
            T_world_cam_4x4=None,
            T_cam_world_4x4=None,
            T_parent_cam_4x4=None,
            K_3x3=tuple(tuple(float(v) for v in r) for r in K_arr),
            dist_coeffs=tuple(float(v) for v in dist_arr),
            P_3x4=None,
            reproj_rmse_px=None,
            reproj_max_px=None,
            anchors_used=(),
            num_correspondences=0,
            drift_translation_mm=None,
            drift_rotation_deg=None,
            observed_monotonic_s=float(observed_monotonic_s),
            max_age_s=float(max_age_s),
            fiducial_map_sha256=fiducial_map.map_sha256,
            method="apriltag_multiframe_hand_eye_fusion",
            abstention_reason="no_valid_apriltag_observations_across_frames",
        )

    x0 = np.concatenate([_rot_to_rodrigues(init_T_pc[:3, :3]), init_T_pc[:3, 3]])

    def _residuals(x: np.ndarray) -> np.ndarray:
        T_pc = make_se3(_rodrigues_to_rot(x[:3]), x[3:6])
        all_res: list[np.ndarray] = []
        for Twp, w_pts, i_pts in frame_corrs:
            T_cw = invert_se3(Twp @ T_pc)
            pred = project_world_points_cv(K_arr, dist_arr, T_cw, w_pts)
            all_res.append((pred - i_pts).reshape(-1))
        return np.concatenate(all_res)

    opt = least_squares(_residuals, x0, loss="soft_l1", f_scale=2.0, max_nfev=120)
    T_pc_opt = make_se3(_rodrigues_to_rot(opt.x[:3]), opt.x[3:6])
    last_Twp = frame_corrs[-1][0]
    T_wc_last = last_Twp @ T_pc_opt
    T_cw_last = invert_se3(T_wc_last)

    all_pt_errs: list[float] = []
    for Twp, w_pts, i_pts in frame_corrs:
        pred = project_world_points_cv(K_arr, dist_arr, invert_se3(Twp @ T_pc_opt), w_pts)
        all_pt_errs.extend(np.linalg.norm(pred - i_pts, axis=1).tolist())
    reproj_rmse = float(np.sqrt(np.mean(np.square(all_pt_errs))))
    reproj_max = float(np.max(all_pt_errs))

    drift_mm: float | None = None
    drift_deg: float | None = None
    if T_parent_cam_prior is not None:
        drift_mm, drift_deg = se3_delta_metrics(T_pc_opt, np.asarray(T_parent_cam_prior, dtype=np.float64))

    if reproj_rmse > float(max_reproj_rmse_px):
        reason = f"multiframe_reproj_exceeded({reproj_rmse:.2f}px > {max_reproj_rmse_px:.2f}px)"
        valid = False
    elif drift_mm is not None and (
        drift_mm > float(max_drift_translation_mm) or (drift_deg or 0.0) > float(max_drift_rotation_deg)
    ):
        reason = (
            f"multiframe_implausible_drift(trans={drift_mm:.1f}mm, rot={drift_deg:.1f}deg)"
        )
        valid = False
    else:
        reason = None
        valid = True

    P_last = projection_matrix_from_k_and_se3(K_arr, T_cw_last)
    return DynamicCameraExtrinsics(
        camera_id=camera_id,
        frame_id=fiducial_map.frame_id,
        parent_link_frame=parent_link_frame,
        valid=valid,
        T_world_cam_4x4=tuple(tuple(float(v) for v in r) for r in T_wc_last) if valid else None,
        T_cam_world_4x4=tuple(tuple(float(v) for v in r) for r in T_cw_last) if valid else None,
        T_parent_cam_4x4=tuple(tuple(float(v) for v in r) for r in T_pc_opt) if valid else None,
        K_3x3=tuple(tuple(float(v) for v in r) for r in K_arr),
        dist_coeffs=tuple(float(v) for v in dist_arr),
        P_3x4=tuple(tuple(float(v) for v in r) for r in P_last) if valid else None,
        reproj_rmse_px=reproj_rmse,
        reproj_max_px=reproj_max,
        anchors_used=tuple(sorted(anchors_seen)),
        num_correspondences=int(len(all_pt_errs)),
        drift_translation_mm=drift_mm,
        drift_rotation_deg=drift_deg,
        observed_monotonic_s=float(observed_monotonic_s),
        max_age_s=float(max_age_s),
        fiducial_map_sha256=fiducial_map.map_sha256,
        method="apriltag_multiframe_hand_eye_fusion",
        abstention_reason=reason,
    )


# ---------------------------------------------------------------------------
# Automatic bootstrapping & fixed-camera drift audit / re-anchoring
# ---------------------------------------------------------------------------


def bootstrap_workspace_fiducial_map_from_plane(
    img_bgr: np.ndarray,
    *,
    cam_id: str,
    P_3x4: np.ndarray,
    plane_z_m: float,
    map_id: str = "workspace_apriltags_v1",
    source_calibration_sha256: str | None = None,
    enable_upscale_pass: bool = True,
    exclude_tag_ids: Sequence[int] = (),
) -> WorkspaceFiducialMap:
    """Bootstrap static 3D AprilTag corner anchors by intersecting calibrated rays with ``Z = plane_z_m``."""
    P = np.asarray(P_3x4, dtype=np.float64).reshape(3, 4)
    dets = detect_apriltags_robust(img_bgr, enable_upscale_pass=enable_upscale_pass)
    anchors: list[StaticFiducialAnchor] = []
    idx_by_id: dict[int, int] = {}

    for det in dets:
        if det.tag_id in exclude_tag_ids:
            continue
        corners_w: list[tuple[float, float, float]] = []
        for u, v in det.corners_px:
            r0 = P[0] - float(u) * P[2]
            r1 = P[1] - float(v) * P[2]
            M = np.array([[r0[0], r0[1]], [r1[0], r1[1]]], dtype=np.float64)
            rhs = np.array([-(r0[2] * plane_z_m + r0[3]), -(r1[2] * plane_z_m + r1[3])], dtype=np.float64)
            xy = np.linalg.solve(M, rhs)
            corners_w.append((float(xy[0]), float(xy[1]), float(plane_z_m)))
        pts_w = np.asarray(corners_w, dtype=np.float64)
        edges_m = np.linalg.norm(np.roll(pts_w, -1, axis=0) - pts_w, axis=1)
        size_m = float(np.mean(edges_m))
        occ = idx_by_id.get(det.tag_id, 0)
        idx_by_id[det.tag_id] = occ + 1
        anchors.append(
            StaticFiducialAnchor(
                anchor_id=f"{cam_id}_tag36h11_{det.tag_id}_inst{occ}",
                kind="apriltag_36h11",
                tag_id=det.tag_id,
                role="static_workspace",
                size_m=size_m,
                corners_world_m=tuple(corners_w),
                status="board_plane_bootstrapped",
                expected_side_m_range=(round(size_m * 0.75, 5), round(size_m * 1.25, 5)),
                notes=f"Ray-plane intersected at z={plane_z_m:.6f} m from {cam_id} ({det.pass_name}).",
            )
        )

    return WorkspaceFiducialMap(
        map_id=map_id,
        frame_id="bench_world",
        anchors=tuple(anchors),
        source_calibration_sha256=source_calibration_sha256,
        notes=f"Bootstrapped {len(anchors)} static AprilTag anchor(s) from {cam_id} at z={plane_z_m:.6f} m.",
    )


def check_and_recalibrate_fixed_camera(
    img_bgr: np.ndarray,
    *,
    camera_id: str,
    P_current_3x4: np.ndarray,
    K: np.ndarray,
    dist_coeffs: Sequence[float] | np.ndarray,
    fiducial_map: WorkspaceFiducialMap,
    drift_tolerance_px: float = 4.0,
    max_reproj_rmse_px: float = 4.0,
    min_cam_z_m: float = 0.70,
    enable_upscale_pass: bool = False,
) -> dict[str, Any]:
    """Audit a fixed bench camera for bump/drift against static workspace AprilTags and re-anchor if needed."""
    P_cur = np.asarray(P_current_3x4, dtype=np.float64).reshape(3, 4)
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_arr = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    dets = detect_apriltags_robust(img_bgr, enable_upscale_pass=enable_upscale_pass)

    # Project static anchors through P_current to measure drift & associate instances
    anchors = fiducial_map.static_apriltag_anchors
    by_id: dict[int, list[StaticFiducialAnchor]] = {}
    for a in anchors:
        if a.tag_id is not None:
            by_id.setdefault(int(a.tag_id), []).append(a)

    matched: list[tuple[StaticFiducialAnchor, DetectedAprilTag, float]] = []
    used: set[str] = set()
    for det in dets:
        cands = [a for a in by_id.get(det.tag_id, ()) if a.anchor_id not in used]
        if not cands:
            continue
        best: tuple[StaticFiducialAnchor, float] | None = None
        for cand in cands:
            w_pts = np.asarray(cand.corners_world_m, dtype=np.float64)
            w_h = np.hstack([w_pts, np.ones((len(w_pts), 1))])
            proj = (P_cur @ w_h.T).T
            if np.any(np.abs(proj[:, 2]) < 1e-9):
                continue
            pred_uv = proj[:, :2] / proj[:, 2:3]
            err_px = float(np.sqrt(np.mean(np.sum((pred_uv - det.corners_array()) ** 2, axis=1))))
            if best is None or err_px < best[1]:
                best = (cand, err_px)
        if best is not None and best[1] <= 350.0:
            matched.append((best[0], det, best[1]))
            used.add(best[0].anchor_id)

    if not matched:
        return {
            "schema": FIXED_CAMERA_DRIFT_REPORT_SCHEMA,
            "camera_id": camera_id,
            "status": "abstained_no_static_tags",
            "valid": False,
            "drift_detected": False,
            "median_drift_px": None,
            "max_drift_px": None,
            "anchors_observed": [],
            "P_updated_3x4": None,
            "reproj_rmse_px": None,
        }

    drifts = [m[2] for m in matched]
    med_drift = float(np.median(drifts))
    max_drift = float(np.max(drifts))
    anchor_ids = [m[0].anchor_id for m in matched]

    if med_drift <= float(drift_tolerance_px):
        return {
            "schema": FIXED_CAMERA_DRIFT_REPORT_SCHEMA,
            "camera_id": camera_id,
            "status": "nominal_no_drift",
            "valid": True,
            "drift_detected": False,
            "median_drift_px": round(med_drift, 3),
            "max_drift_px": round(max_drift, 3),
            "anchors_observed": anchor_ids,
            "P_updated_3x4": P_cur.tolist(),
            "reproj_rmse_px": round(med_drift, 3),
        }

    # Camera drifted -> dynamically re-anchor via PnP (IPPE for 1 tag, SQPnP+LM for >=2 tags)
    world_pts = np.vstack([np.asarray(a.corners_world_m, dtype=np.float64) for a, _, _ in matched])
    img_pts = np.vstack([d.corners_array() for _, d, _ in matched])
    T_cw: np.ndarray | None = None
    if len(matched) == 1:
        res = _solve_single_tag_ippe(matched[0][0], matched[0][1], K_arr, dist_arr, min_cam_z_m=min_cam_z_m)
        if res is not None:
            T_cw, _ = res
    else:
        ok, rv, tv = cv2.solvePnP(world_pts, img_pts, K_arr, dist_arr, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            rv_r, tv_r = cv2.solvePnPRefineLM(world_pts, img_pts, K_arr, dist_arr, rv, tv)
            T_cw = make_se3(_rodrigues_to_rot(rv_r.reshape(3)), tv_r.reshape(3))

    if T_cw is None:
        return {
            "schema": FIXED_CAMERA_DRIFT_REPORT_SCHEMA,
            "camera_id": camera_id,
            "status": "drift_recalibration_failed",
            "valid": False,
            "drift_detected": True,
            "median_drift_px": round(med_drift, 3),
            "max_drift_px": round(max_drift, 3),
            "anchors_observed": anchor_ids,
            "P_updated_3x4": None,
            "reproj_rmse_px": None,
        }

    pred_uv = project_world_points_cv(K_arr, dist_arr, T_cw, world_pts)
    reproj_rmse = float(np.sqrt(np.mean(np.sum((pred_uv - img_pts) ** 2, axis=1))))
    if reproj_rmse > float(max_reproj_rmse_px):
        return {
            "schema": FIXED_CAMERA_DRIFT_REPORT_SCHEMA,
            "camera_id": camera_id,
            "status": "drift_recalibration_reproj_exceeded",
            "valid": False,
            "drift_detected": True,
            "median_drift_px": round(med_drift, 3),
            "max_drift_px": round(max_drift, 3),
            "anchors_observed": anchor_ids,
            "P_updated_3x4": None,
            "reproj_rmse_px": round(reproj_rmse, 3),
        }

    P_new = projection_matrix_from_k_and_se3(K_arr, T_cw)
    return {
        "schema": FIXED_CAMERA_DRIFT_REPORT_SCHEMA,
        "camera_id": camera_id,
        "status": "recalibrated",
        "valid": True,
        "drift_detected": True,
        "median_drift_px": round(med_drift, 3),
        "max_drift_px": round(max_drift, 3),
        "anchors_observed": anchor_ids,
        "P_updated_3x4": P_new.tolist(),
        "T_world_cam_4x4": invert_se3(T_cw).tolist(),
        "reproj_rmse_px": round(reproj_rmse, 3),
    }


__all__ = [
    "DYNAMIC_CAMERA_EXTRINSICS_SCHEMA",
    "FIXED_CAMERA_DRIFT_REPORT_SCHEMA",
    "WORKSPACE_FIDUCIAL_MAP_SCHEMA",
    "DetectedAprilTag",
    "DynamicCameraExtrinsics",
    "StaticFiducialAnchor",
    "WorkspaceFiducialMap",
    "bootstrap_workspace_fiducial_map_from_plane",
    "calibrate_wrist_camera_from_apriltags",
    "check_and_recalibrate_fixed_camera",
    "default_pinhole_intrinsics",
    "detect_apriltags_robust",
    "detect_chessboard_grid_anchors",
    "fuse_wrist_hand_eye_observations",
    "invert_se3",
    "make_se3",
    "match_detections_to_static_anchors",
    "project_world_points_cv",
    "projection_matrix_from_k_and_se3",
    "se3_delta_metrics",
    "square_tag_corners_world",
]
