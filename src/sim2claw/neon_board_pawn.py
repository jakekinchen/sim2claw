"""Offline saved-image pawn localization on the fixed C922 chess bench.

Uses an explicit, contract-verified ``skill_bridge.perception`` plane-geometry
implementation (``project_world_to_pixel`` and ``ray_plane_intersection``) to
localize dark pawns on squares A1..C4 from saved 1280x720 C922 stills and verify
abstention on shifted registration controls.

Authority boundary: strictly offline saved-image analysis only. Nothing in this
module opens a camera, serial port, servo, or physical gateway, issues actuator
commands, or grants physical execution authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import cv2
import numpy as np

from .paths import REPO_ROOT


OBSERVATION_SCHEMA = "sim2claw.neon_board_pawn_observation.v1"
VERIFICATION_SCHEMA = "sim2claw.neon_board_pawn_verification.v1"
SKILL_BRIDGE_SRC_ENV = "SIM2CLAW_SKILL_BRIDGE_SRC"

SURVEY_IMAGE_SHAPE = (720, 1280, 3)
# Survey of visible interior grid crossings in the December 8 C922 pilot.
# Each row runs from the A/B to the C/D boundary, starting at rank 1/2.
SEEDS = np.float32(
    [
        [(520, 299), (593, 294), (662, 288)],
        [(512, 250), (580, 245), (647, 241)],
        [(503, 205), (569, 201), (633, 198)],
        [(496, 164), (559, 161), (621, 158)],
        [(489, 126), (550, 124), (610, 122)],
        [(483, 91), (542, 90), (599, 88)],
    ]
)
GRID = np.array([(i, j) for j in range(1, 7) for i in range(1, 4)], dtype=float)
CHECK = np.array([2, 3, 7, 11, 12, 16], dtype=int)  # Reserved from pose fitting.
PITCH = 0.04445  # Scale convention from the archived fit. Only square units are reported.

DEFAULT_REFERENCE_RELPATH = Path("kinex-uvc-umPmag/logitech.jpg")
DEFAULT_REFERENCE_SHA256 = (
    "e1511874a6f6e4904151e51996b99e4fa9f07dfa85061b029049ef8f448c0b2b"
)
DEFAULT_FIT_RELPATH = Path("kinex-physical-b1-bdz_jfzu/board-pose-fit.json")
DEFAULT_FIT_SHA256 = (
    "a839cad556287ef2b079cc3d1d8212e81d19b3eb066e91c8ca5d77685805af1d"
)

# Archived B1 pawn red-channel crop (y0:y1, x0:x1) and base landmark offset inside crop.
TEMPLATE_SLICE = (363, 423, 581, 617)
TEMPLATE_FOOT_XY = np.array([18.0, 44.0], dtype=np.float64)
SCALES = (0.82, 0.90, 0.96, 1.0, 1.05, 1.12, 1.18)
DEFAULT_MIN_MATCH = 0.80
DEFAULT_MAX_HELD_OUT_ERROR_PX = 3.0
CONTRACT_PROBE_MAX_ROUNDTRIP_M = 1e-9

OBSERVED_SQUARES: tuple[str, ...] = tuple(
    f"{chr(65 + file_idx)}{rank_idx + 1}"
    for rank_idx in range(4)
    for file_idx in range(3)
)
DEFAULT_EXPECTED_PAWNS: tuple[str, ...] = ("A2", "B1", "C2")
DEFAULT_CAPTURES: tuple[str, ...] = (
    "capture-1.jpg",
    "capture-2.jpg",
    "capture-3.jpg",
)
DEFAULT_SHIFTED_CONTROL = "registration-shift.png"


class NeonBoardPawnError(RuntimeError):
    """Raised when offline Neon board-pawn localization prerequisites fail."""


class SkillBridgeIntegrationError(NeonBoardPawnError):
    """Raised when a compatible SkillBridge perception module cannot be verified."""


@dataclass(frozen=True)
class SkillBridgePerceptionBinding:
    """Verified runtime handle and provenance for ``skill_bridge.perception``."""

    module: Any
    resolution: str
    perception_file: Path
    perception_sha256: str
    contract_probe_max_roundtrip_error_m: float
    package_version: str | None = None
    git_commit: str | None = None
    git_perception_dirty: bool | None = None
    repo_relative_path: str | None = None

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "resolution": self.resolution,
            "perception_file": str(self.perception_file),
            "perception_sha256": self.perception_sha256,
            "package_version": self.package_version,
            "git_commit": self.git_commit,
            "git_perception_dirty": self.git_perception_dirty,
            "repo_relative_path": self.repo_relative_path,
            "required_symbols": [
                "project_world_to_pixel",
                "ray_plane_intersection",
            ],
            "contract_verified": True,
            "contract_probe_max_roundtrip_error_m": round(
                self.contract_probe_max_roundtrip_error_m, 15
            ),
        }


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_skill_bridge_src_root(raw_path: Path | str) -> tuple[Path, Path]:
    """Resolve an explicit SkillBridge path to ``(src_root, perception_file)``.

    Accepts a SkillBridge repository root (containing ``src/skill_bridge/perception.py``),
    a ``src`` directory (containing ``skill_bridge/perception.py``), a ``skill_bridge``
    package directory (containing ``perception.py``), or a direct path to
    ``skill_bridge/perception.py``. Fails closed otherwise.
    """

    candidate = Path(raw_path).expanduser().resolve()
    if not candidate.exists():
        raise SkillBridgeIntegrationError(
            f"SkillBridge source path does not exist: {candidate}"
        )

    candidates = [
        (candidate / "src", candidate / "src" / "skill_bridge" / "perception.py"),
        (candidate, candidate / "skill_bridge" / "perception.py"),
    ]
    if candidate.is_dir() and candidate.name == "skill_bridge":
        candidates.append((candidate.parent, candidate / "perception.py"))
    if (
        candidate.is_file()
        and candidate.name == "perception.py"
        and candidate.parent.name == "skill_bridge"
    ):
        candidates.append((candidate.parent.parent, candidate))

    for src_root, perception_file in candidates:
        if perception_file.is_file():
            return src_root.resolve(), perception_file.resolve()

    raise SkillBridgeIntegrationError(
        "SkillBridge source path does not contain skill_bridge/perception.py: "
        f"{candidate}"
    )


def _git_provenance(perception_file: Path) -> tuple[str | None, bool | None, str | None]:
    """Read-only git commit/dirty provenance for a SkillBridge checkout, if any."""

    parent = perception_file.parent
    try:
        top = subprocess.run(
            ["git", "-C", str(parent), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "-C", top, "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        rel = perception_file.resolve().relative_to(Path(top).resolve()).as_posix()
        status = subprocess.run(
            ["git", "-C", top, "status", "--porcelain", "--", rel],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None, None
    return commit or None, bool(status), rel


def _installed_skill_bridge_version() -> str | None:
    try:
        return importlib.metadata.version("skill-bridge")
    except importlib.metadata.PackageNotFoundError:
        return None


def _check_min_positional_params(func: Any, name: str, required: int) -> None:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        raise SkillBridgeIntegrationError(
            f"SkillBridge symbol {name!r} has an uninspectable signature: {exc}"
        ) from exc

    positional = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    if not has_varargs and positional < required:
        raise SkillBridgeIntegrationError(
            f"SkillBridge symbol {name!r} accepts {positional} positional args; "
            f"expected at least {required}"
        )


def _probe_geometry_contract(module: Any) -> float:
    """Run an offline analytical round-trip and fail-closed probe on ``module``."""

    project_fn = getattr(module, "project_world_to_pixel", None)
    intersect_fn = getattr(module, "ray_plane_intersection", None)
    if not callable(project_fn) or not callable(intersect_fn):
        raise SkillBridgeIntegrationError(
            "SkillBridge perception module must expose callable "
            "project_world_to_pixel and ray_plane_intersection"
        )

    _check_min_positional_params(project_fn, "project_world_to_pixel", 3)
    _check_min_positional_params(intersect_fn, "ray_plane_intersection", 6)

    K = np.array(
        [[980.0, 0.0, 640.0], [0.0, 980.0, 360.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    cam_pos = np.array([0.05, -0.35, 0.55], dtype=np.float64)
    look_at = np.array([0.05, 0.05, 0.0], dtype=np.float64)
    z_cam = look_at - cam_pos
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_cam
    T[:3, 1] = y_cam
    T[:3, 2] = z_cam
    T[:3, 3] = cam_pos

    plane_point = np.zeros(3, dtype=np.float64)
    plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    probe_points = (
        np.array([0.05, 0.05, 0.0], dtype=np.float64),
        np.array([0.14, 0.09, 0.0], dtype=np.float64),
        np.array([-0.02, 0.13, 0.0], dtype=np.float64),
    )

    max_err = 0.0
    for pt in probe_points:
        try:
            uv, depth = project_fn(K, T, pt)
        except Exception as exc:
            raise SkillBridgeIntegrationError(
                f"SkillBridge project_world_to_pixel contract probe failed: {exc}"
            ) from exc
        uv_arr = np.asarray(uv, dtype=np.float64)
        if uv_arr.shape != (2,) or not np.isfinite(uv_arr).all() or float(depth) <= 0.1:
            raise SkillBridgeIntegrationError(
                f"SkillBridge project_world_to_pixel returned invalid projection: "
                f"uv={uv_arr!r}, depth={depth!r}"
            )
        try:
            pos, std_xyz = intersect_fn(K, T, uv_arr, plane_point, plane_normal, 2.0)
        except Exception as exc:
            raise SkillBridgeIntegrationError(
                f"SkillBridge ray_plane_intersection contract probe failed: {exc}"
            ) from exc
        pos_arr = np.asarray(pos, dtype=np.float64)
        std_arr = np.asarray(std_xyz, dtype=np.float64)
        if (
            pos_arr.shape != (3,)
            or std_arr.shape != (3,)
            or not np.isfinite(pos_arr).all()
            or not np.isfinite(std_arr).all()
            or not np.all(std_arr > 0.0)
        ):
            raise SkillBridgeIntegrationError(
                "SkillBridge ray_plane_intersection returned invalid point or std"
            )
        err = float(np.linalg.norm(pos_arr - pt))
        max_err = max(max_err, err)

    if max_err > CONTRACT_PROBE_MAX_ROUNDTRIP_M:
        raise SkillBridgeIntegrationError(
            f"SkillBridge geometry round-trip error {max_err:.3e} m exceeds "
            f"{CONTRACT_PROBE_MAX_ROUNDTRIP_M:.1e} m"
        )

    # Behind-camera point must fail closed with non-positive depth and NaN pixel.
    behind_pt = cam_pos - 0.5 * z_cam
    uv_behind, depth_behind = project_fn(K, T, behind_pt)
    if float(depth_behind) > 0.0 or not np.isnan(np.asarray(uv_behind, dtype=np.float64)).all():
        raise SkillBridgeIntegrationError(
            "SkillBridge project_world_to_pixel did not fail closed for a point behind the camera"
        )

    # A ray parallel to the support plane must raise ValueError rather than return garbage.
    T_parallel = np.eye(4, dtype=np.float64)
    T_parallel[:3, 0] = np.array([1.0, 0.0, 0.0])
    T_parallel[:3, 1] = np.array([0.0, 0.0, -1.0])
    T_parallel[:3, 2] = np.array([0.0, 1.0, 0.0])
    T_parallel[:3, 3] = np.array([0.0, 0.0, 0.30])
    try:
        intersect_fn(
            K,
            T_parallel,
            np.array([640.0, 360.0], dtype=np.float64),
            plane_point,
            plane_normal,
            2.0,
        )
    except ValueError:
        pass
    else:
        raise SkillBridgeIntegrationError(
            "SkillBridge ray_plane_intersection did not reject a plane-parallel ray"
        )

    return max_err


def verify_skill_bridge_perception(
    module: Any,
    *,
    resolution: str,
    expected_sha256: str | None = None,
) -> SkillBridgePerceptionBinding:
    """Verify runtime geometry contract and hash provenance of ``skill_bridge.perception``."""

    raw_file = getattr(module, "__file__", None)
    if not raw_file:
        raise SkillBridgeIntegrationError(
            "Loaded skill_bridge.perception module has no __file__ path for verification"
        )
    perception_file = Path(raw_file).resolve()
    if not perception_file.is_file():
        raise SkillBridgeIntegrationError(
            f"Loaded skill_bridge.perception file does not exist: {perception_file}"
        )

    digest = sha256_file(perception_file)
    if expected_sha256 is not None:
        normalized_expected = expected_sha256.strip().lower()
        if digest != normalized_expected:
            raise SkillBridgeIntegrationError(
                f"SkillBridge perception SHA-256 mismatch: expected {normalized_expected}, "
                f"observed {digest} ({perception_file})"
            )

    max_err = _probe_geometry_contract(module)
    git_commit, git_dirty, repo_rel = _git_provenance(perception_file)
    package_version = (
        _installed_skill_bridge_version() if resolution == "installed_package" else None
    )
    return SkillBridgePerceptionBinding(
        module=module,
        resolution=resolution,
        perception_file=perception_file,
        perception_sha256=digest,
        contract_probe_max_roundtrip_error_m=max_err,
        package_version=package_version,
        git_commit=git_commit,
        git_perception_dirty=git_dirty,
        repo_relative_path=repo_rel,
    )


def _import_perception_from_src_root(src_root: Path, perception_file: Path) -> Any:
    existing = sys.modules.get("skill_bridge.perception")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file and Path(existing_file).resolve() == perception_file:
            return existing

    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "skill_bridge" or name.startswith("skill_bridge.")
    }
    for name in saved_modules:
        sys.modules.pop(name, None)

    src_str = str(src_root)
    sys.path.insert(0, src_str)
    try:
        importlib.invalidate_caches()
        module = importlib.import_module("skill_bridge.perception")
    except Exception as exc:
        for name in list(sys.modules):
            if name == "skill_bridge" or name.startswith("skill_bridge."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        raise SkillBridgeIntegrationError(
            f"Failed to import skill_bridge.perception from {src_root}: {exc}"
        ) from exc
    finally:
        try:
            sys.path.remove(src_str)
        except ValueError:
            pass

    loaded_file = getattr(module, "__file__", None)
    if not loaded_file or Path(loaded_file).resolve() != perception_file:
        raise SkillBridgeIntegrationError(
            f"Imported skill_bridge.perception resolved to {loaded_file!r}, "
            f"expected {perception_file}"
        )
    return module


def load_skill_bridge_perception(
    *,
    skill_bridge_src: Path | str | None = None,
    expected_sha256: str | None = None,
) -> SkillBridgePerceptionBinding:
    """Resolve and verify a compatible ``skill_bridge.perception`` module.

    Resolution order (no hardcoded developer-worktree paths):
    1. Explicit ``skill_bridge_src`` argument (``--skill-bridge-src``).
    2. Explicit ``SIM2CLAW_SKILL_BRIDGE_SRC`` environment variable.
    3. Installed/importable ``skill_bridge.perception`` package in the active Python env.
    """

    explicit_raw: Path | str | None = skill_bridge_src
    if explicit_raw is not None:
        resolution = "arg:--skill-bridge-src"
    else:
        env_value = os.environ.get(SKILL_BRIDGE_SRC_ENV, "").strip()
        if env_value:
            explicit_raw = env_value
            resolution = f"env:{SKILL_BRIDGE_SRC_ENV}"
        else:
            resolution = "installed_package"

    if explicit_raw is not None:
        src_root, perception_file = resolve_skill_bridge_src_root(explicit_raw)
        module = _import_perception_from_src_root(src_root, perception_file)
    else:
        try:
            module = importlib.import_module("skill_bridge.perception")
        except Exception as exc:
            raise SkillBridgeIntegrationError(
                "Compatible SkillBridge package (`skill_bridge.perception`) is not "
                "importable in this Python environment. Provide `--skill-bridge-src "
                "<path-to-skill-bridge>`, set `SIM2CLAW_SKILL_BRIDGE_SRC`, or install "
                f"`skill-bridge` in the active environment. Original error: {exc}"
            ) from exc

    return verify_skill_bridge_perception(
        module,
        resolution=resolution,
        expected_sha256=expected_sha256,
    )


def fit_board_pose(
    image: np.ndarray,
    focal: float,
    perception: Any,
    *,
    max_held_out_error_px: float = DEFAULT_MAX_HELD_OUT_ERROR_PX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit board plane pose on interior grid crossings and check held-out crossings."""

    if image.shape != SURVEY_IMAGE_SHAPE:
        raise ValueError("C922 capture mode differs from survey")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points = cv2.cornerSubPix(
        gray,
        SEEDS.copy().reshape(-1, 1, 2),
        (6, 6),
        (-1, -1),
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01),
    )[:, 0]
    height, width = gray.shape
    for (i, j), (u, v) in zip(GRID, points):
        x, y = np.rint([u, v]).astype(int)
        if x - 10 < 0 or x + 11 > width or y - 7 < 0 or y + 8 > height:
            raise ValueError(f"grid contrast or orientation failed at {i:g},{j:g}")

        def patch(dx: int, dy: int) -> float:
            return float(np.median(gray[y + dy - 1 : y + dy + 2, x + dx - 1 : x + dx + 2]))

        difference = min(patch(-9, -6), patch(9, 6)) - max(patch(9, -6), patch(-9, 6))
        opposite = min(patch(9, -6), patch(-9, 6)) - max(patch(-9, -6), patch(9, 6))
        if (difference if (i + j) % 2 == 0 else opposite) < 22:
            raise ValueError(f"grid contrast or orientation failed at {i:g},{j:g}")

    world = np.column_stack((GRID * PITCH, np.zeros(len(GRID))))
    fit = np.ones(len(GRID), dtype=bool)
    fit[CHECK] = False
    K = np.array([[focal, 0.0, 640.0], [0.0, focal, 360.0], [0.0, 0.0, 1.0]])
    ok, rvec, tvec = cv2.solvePnP(world[fit], points[fit], K, None)
    if not ok:
        raise ValueError("no board pose")
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0].T
    T[:3, 3] = -T[:3, :3] @ tvec.ravel()
    projected = np.array(
        [perception.project_world_to_pixel(K, T, q)[0] for q in world[CHECK]]
    )
    errors = np.linalg.norm(projected - points[CHECK], axis=1)
    if not np.isfinite(errors).all() or float(np.max(errors)) > max_held_out_error_px:
        raise ValueError(f"held-out grid projection error {errors.round(2)} px")
    return K, T, errors


def match_square(
    channel: np.ndarray,
    template: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    file_idx: int,
    rank_idx: int,
    perception: Any,
    *,
    min_match: float = DEFAULT_MIN_MATCH,
) -> dict[str, Any]:
    """Match the archived dark-pawn template inside one board square."""

    center = np.array([file_idx + 0.5, rank_idx + 0.5, 0.0]) * PITCH
    uv, _ = perception.project_world_to_pixel(K, T, center)
    if not np.isfinite(uv).all():
        return {"status": "abstain", "reason": "off_image"}

    best: tuple[float, np.ndarray, np.ndarray, tuple[int, int]] | None = None
    for scale in SCALES:
        patch = cv2.resize(template, None, fx=scale, fy=scale)
        h, w = patch.shape
        foot = TEMPLATE_FOOT_XY * scale
        left, top = np.floor(uv - foot - [18, 13]).astype(int)
        right, bottom = np.ceil(uv - foot + [18 + w, 13 + h]).astype(int)
        if left < 0 or top < 0 or bottom > channel.shape[0] or right > channel.shape[1]:
            continue
        corr = cv2.matchTemplate(
            channel[top:bottom, left:right], patch, cv2.TM_CCOEFF_NORMED
        )
        _, score, _, offset = cv2.minMaxLoc(corr)
        if best is None or score > best[0]:
            origin = np.array([left, top]) + offset
            best = (float(score), origin + foot, origin, (w, h))

    if best is None:
        return {"status": "abstain", "reason": "off_image"}
    score, foot, origin, wh = best
    result: dict[str, Any] = {
        "correlation": round(score, 4),
        "status": "abstain",
        "reason": "appearance",
    }
    if score < min_match:
        return result
    try:
        pos, _ = perception.ray_plane_intersection(
            K,
            T,
            foot,
            np.zeros(3),
            np.array([0.0, 0.0, 1.0]),
            2.0,
        )
    except ValueError:
        return {**result, "reason": "ray_plane_failed"}
    xy = pos[:2] / PITCH
    # Refuse contacts near a square boundary, including a result on the neighbor.
    frac = xy - np.array([file_idx, rank_idx], dtype=float)
    if not np.isfinite(xy).all() or float(np.min(frac)) < 0.10 or float(np.max(frac)) > 0.90:
        return {**result, "reason": "square_boundary"}
    return {
        "status": "located",
        "correlation": round(score, 4),
        "base_px": foot.round(2).tolist(),
        "board_xy_squares": xy.round(3).tolist(),
        "box_xywh": [int(origin[0]), int(origin[1]), int(wh[0]), int(wh[1])],
    }


def _load_reference_and_fit(
    *,
    runs_dir: Path | None = None,
    reference_image: Path | None = None,
    board_pose_fit: Path | None = None,
    expected_reference_sha256: str | None = DEFAULT_REFERENCE_SHA256,
    expected_fit_sha256: str | None = DEFAULT_FIT_SHA256,
) -> tuple[Path, str, np.ndarray, Path, str, float]:
    base_runs = (runs_dir if runs_dir is not None else REPO_ROOT / "runs").resolve()
    ref_path = (
        reference_image.resolve()
        if reference_image is not None
        else (base_runs / DEFAULT_REFERENCE_RELPATH).resolve()
    )
    fit_path = (
        board_pose_fit.resolve()
        if board_pose_fit is not None
        else (base_runs / DEFAULT_FIT_RELPATH).resolve()
    )

    if not ref_path.is_file():
        raise NeonBoardPawnError(f"Reference image not found: {ref_path}")
    if not fit_path.is_file():
        raise NeonBoardPawnError(f"Board pose fit JSON not found: {fit_path}")

    ref_sha = sha256_file(ref_path)
    if expected_reference_sha256 is not None and ref_sha != expected_reference_sha256.strip().lower():
        raise NeonBoardPawnError(
            f"Reference image hash mismatch: expected {expected_reference_sha256}, "
            f"observed {ref_sha} ({ref_path})"
        )

    fit_sha = sha256_file(fit_path)
    if expected_fit_sha256 is not None and fit_sha != expected_fit_sha256.strip().lower():
        raise NeonBoardPawnError(
            f"Board pose fit hash mismatch: expected {expected_fit_sha256}, "
            f"observed {fit_sha} ({fit_path})"
        )

    ref_image = cv2.imread(str(ref_path))
    if ref_image is None:
        raise NeonBoardPawnError(f"Unreadable reference image: {ref_path}")
    y0, y1, x0, x1 = TEMPLATE_SLICE
    if ref_image.shape[0] < y1 or ref_image.shape[1] < x1:
        raise NeonBoardPawnError(
            f"Reference image shape {ref_image.shape} cannot satisfy crop {TEMPLATE_SLICE}"
        )
    template = ref_image[y0:y1, x0:x1, 2].copy()

    try:
        fit_payload = json.loads(fit_path.read_text(encoding="utf-8"))
        focal = float(fit_payload["logitech"]["camera_params"][-1])
    except (OSError, ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise NeonBoardPawnError(
            f"Invalid board pose fit JSON at {fit_path}: {exc}"
        ) from exc
    if not np.isfinite(focal) or focal <= 0.0:
        raise NeonBoardPawnError(f"Invalid focal length in {fit_path}: {focal!r}")

    return ref_path, ref_sha, template, fit_path, fit_sha, focal


def observe_saved_frame(
    frame_path: Path,
    output_dir: Path | None = None,
    *,
    runs_dir: Path | None = None,
    reference_image: Path | None = None,
    board_pose_fit: Path | None = None,
    expected_reference_sha256: str | None = DEFAULT_REFERENCE_SHA256,
    expected_fit_sha256: str | None = DEFAULT_FIT_SHA256,
    skill_bridge_src: Path | str | None = None,
    expected_skill_bridge_sha256: str | None = None,
    min_match: float = DEFAULT_MIN_MATCH,
    max_held_out_error_px: float = DEFAULT_MAX_HELD_OUT_ERROR_PX,
    proof_class: str = "physical_read_only_camera_analysis",
    binding: SkillBridgePerceptionBinding | None = None,
) -> dict[str, Any]:
    """Localize dark pawns on A1..C4 in one saved 1280x720 C922 still."""

    resolved_frame = Path(frame_path).resolve()
    if not resolved_frame.is_file():
        raise NeonBoardPawnError(f"Frame not found: {resolved_frame}")

    active_binding = (
        binding
        if binding is not None
        else load_skill_bridge_perception(
            skill_bridge_src=skill_bridge_src,
            expected_sha256=expected_skill_bridge_sha256,
        )
    )
    ref_path, ref_sha, template, fit_path, fit_sha, focal = _load_reference_and_fit(
        runs_dir=runs_dir,
        reference_image=reference_image,
        board_pose_fit=board_pose_fit,
        expected_reference_sha256=expected_reference_sha256,
        expected_fit_sha256=expected_fit_sha256,
    )

    image = cv2.imread(str(resolved_frame))
    if image is None:
        raise NeonBoardPawnError(f"Unreadable frame: {resolved_frame}")

    module_sha = sha256_file(Path(__file__).resolve())
    receipt: dict[str, Any] = {
        "schema_version": OBSERVATION_SCHEMA,
        "proof_class": proof_class,
        "hardware_accessed": False,
        "camera_accessed": False,
        "physical_authority": False,
        "frame": str(resolved_frame),
        "sha256": sha256_file(resolved_frame),
        "reference_image": str(ref_path),
        "reference_sha256": ref_sha,
        "board_pose_fit": str(fit_path),
        "fit_sha256": fit_sha,
        "module_sha256": module_sha,
        "neon_source": str(active_binding.perception_file),
        "neon_sha256": active_binding.perception_sha256,
        "skill_bridge": active_binding.to_provenance_dict(),
        "threshold": min_match,
        "max_held_out_error_px": max_held_out_error_px,
    }

    draw = image.copy()
    try:
        K, T, errors = fit_board_pose(
            image,
            focal,
            active_binding.module,
            max_held_out_error_px=max_held_out_error_px,
        )
    except ValueError as exc:
        receipt.update(status="abstain", reason=str(exc))
    else:
        squares: dict[str, dict[str, Any]] = {}
        for rank_idx in range(4):
            for file_idx in range(3):
                name = f"{chr(65 + file_idx)}{rank_idx + 1}"
                result = match_square(
                    image[:, :, 2],
                    template,
                    K,
                    T,
                    file_idx,
                    rank_idx,
                    active_binding.module,
                    min_match=min_match,
                )
                squares[name] = result
                if result["status"] == "located":
                    x, y, w, h = result["box_xywh"]
                    p = tuple(np.rint(result["base_px"]).astype(int))
                    cv2.rectangle(draw, (x, y), (x + w, y + h), (48, 240, 120), 2)
                    cv2.drawMarker(draw, p, (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
                    cv2.putText(draw, name, (x, y - 5), 0, 0.6, (48, 240, 120), 2)
        receipt.update(
            status="observed",
            squares=squares,
            detected=sorted(
                sq for sq, item in squares.items() if item.get("status") == "located"
            ),
            held_out_error_px=errors.round(3).tolist(),
        )

    if output_dir is not None:
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "observation.json").write_text(
            json.dumps(receipt, indent=2) + "\n",
            encoding="utf-8",
        )
        if not cv2.imwrite(str(out_path / "review.jpg"), draw):
            raise NeonBoardPawnError(f"Could not save review image under {out_path}")

    return receipt


def _archived_capture_hashes(input_dir: Path) -> tuple[str | None, dict[str, str]]:
    archived_path = input_dir / "verification.json"
    if not archived_path.is_file():
        return None, {}
    try:
        payload = json.loads(archived_path.read_text(encoding="utf-8"))
        mapping = {
            str(entry["frame"]): str(entry["raw_sha256"])
            for entry in payload.get("captures", [])
            if isinstance(entry, dict) and "frame" in entry and "raw_sha256" in entry
        }
    except (OSError, ValueError, json.JSONDecodeError):
        return None, {}
    return sha256_file(archived_path), mapping


def verify_saved_bundle(
    input_dir: Path,
    output_dir: Path,
    *,
    runs_dir: Path | None = None,
    reference_image: Path | None = None,
    board_pose_fit: Path | None = None,
    expected_pawns: Sequence[str] = DEFAULT_EXPECTED_PAWNS,
    captures: Sequence[str] = DEFAULT_CAPTURES,
    shifted_control: str = DEFAULT_SHIFTED_CONTROL,
    expected_reference_sha256: str | None = DEFAULT_REFERENCE_SHA256,
    expected_fit_sha256: str | None = DEFAULT_FIT_SHA256,
    skill_bridge_src: Path | str | None = None,
    expected_skill_bridge_sha256: str | None = None,
    min_match: float = DEFAULT_MIN_MATCH,
    max_held_out_error_px: float = DEFAULT_MAX_HELD_OUT_ERROR_PX,
) -> dict[str, Any]:
    """Run strictly offline verification across saved captures and shifted control."""

    resolved_input = Path(input_dir).resolve()
    resolved_output = Path(output_dir).resolve()
    if not resolved_input.is_dir():
        raise NeonBoardPawnError(f"Input bundle directory not found: {resolved_input}")
    if resolved_input == resolved_output:
        raise NeonBoardPawnError(
            "output_dir must be distinct from input_dir to preserve original run evidence"
        )

    expected_set = {sq.strip().upper() for sq in expected_pawns}
    observed_square_set = set(OBSERVED_SQUARES)
    unknown = sorted(expected_set - observed_square_set)
    if unknown:
        raise NeonBoardPawnError(
            f"Expected pawn squares outside observed A1..C4 grid: {unknown}"
        )

    effective_runs = runs_dir if runs_dir is not None else resolved_input.parent
    binding = load_skill_bridge_perception(
        skill_bridge_src=skill_bridge_src,
        expected_sha256=expected_skill_bridge_sha256,
    )

    archived_verification_sha, archived_hashes = _archived_capture_hashes(resolved_input)
    protocol_path = resolved_input / "protocol.json"
    archived_protocol_sha = (
        sha256_file(protocol_path) if protocol_path.is_file() else None
    )

    resolved_output.mkdir(parents=True, exist_ok=True)
    capture_records: list[dict[str, Any]] = []
    for frame_name in captures:
        frame_path = resolved_input / frame_name
        case_dir = resolved_output / Path(frame_name).stem
        obs = observe_saved_frame(
            frame_path,
            case_dir,
            runs_dir=effective_runs,
            reference_image=reference_image,
            board_pose_fit=board_pose_fit,
            expected_reference_sha256=expected_reference_sha256,
            expected_fit_sha256=expected_fit_sha256,
            min_match=min_match,
            max_held_out_error_px=max_held_out_error_px,
            proof_class="physical_read_only_camera_analysis",
            binding=binding,
        )
        squares = obs.get("squares", {})
        detected = sorted(
            sq for sq, item in squares.items() if item.get("status") == "located"
        )
        held_out_errors = obs.get("held_out_error_px")
        max_err = (
            max(float(e) for e in held_out_errors)
            if isinstance(held_out_errors, list) and held_out_errors
            else None
        )
        match_layout = (
            obs.get("status") == "observed"
            and set(detected) == expected_set
            and set(squares.keys()) == observed_square_set
            and max_err is not None
            and max_err <= max_held_out_error_px
        )
        archived_match = (
            obs["sha256"] == archived_hashes[frame_name]
            if frame_name in archived_hashes
            else None
        )
        capture_records.append(
            {
                "frame": frame_name,
                "source_frame": str(frame_path.resolve()),
                "raw_sha256": obs["sha256"],
                "matches_archived_capture_sha256": archived_match,
                "status": obs["status"],
                "detected": detected,
                "expected_pawns": sorted(expected_set),
                "match_layout": match_layout,
                "held_out_error_px": held_out_errors,
                "max_held_out_error_px": round(max_err, 3) if max_err is not None else None,
                "observation": f"{Path(frame_name).stem}/observation.json",
                "review_image": f"{Path(frame_name).stem}/review.jpg",
            }
        )

    control_path = resolved_input / shifted_control
    control_stem = Path(shifted_control).stem
    control_obs = observe_saved_frame(
        control_path,
        resolved_output / control_stem,
        runs_dir=effective_runs,
        reference_image=reference_image,
        board_pose_fit=board_pose_fit,
        expected_reference_sha256=expected_reference_sha256,
        expected_fit_sha256=expected_fit_sha256,
        min_match=min_match,
        max_held_out_error_px=max_held_out_error_px,
        proof_class="digital_perturbation",
        binding=binding,
    )

    checks = {
        "skill_bridge_contract_verified": True,
        "all_captures_observed": all(r["status"] == "observed" for r in capture_records),
        "all_captures_match_expected_pawns": all(r["match_layout"] for r in capture_records),
        "all_captures_distinct_sha256": len({r["raw_sha256"] for r in capture_records})
        == len(capture_records),
        "all_held_out_errors_within_limit": all(
            r["max_held_out_error_px"] is not None
            and r["max_held_out_error_px"] <= max_held_out_error_px
            for r in capture_records
        ),
        "shifted_control_abstained": control_obs.get("status") == "abstain",
        "archived_capture_hashes_matched": (
            all(r["matches_archived_capture_sha256"] is True for r in capture_records)
            if archived_hashes
            else None
        ),
    }
    passed = all(
        checks[key]
        for key in (
            "skill_bridge_contract_verified",
            "all_captures_observed",
            "all_captures_match_expected_pawns",
            "all_captures_distinct_sha256",
            "all_held_out_errors_within_limit",
            "shifted_control_abstained",
        )
    ) and (checks["archived_capture_hashes_matched"] is not False)

    receipt: dict[str, Any] = {
        "schema_version": VERIFICATION_SCHEMA,
        "status": "pass" if passed else "fail",
        "proof_class": "offline_saved_image_verification",
        "hardware_accessed": False,
        "camera_accessed": False,
        "physical_authority": False,
        "claim_limits": (
            "Offline replay of saved C922 stills and shifted control only; "
            "localized square and image base landmark only; no camera, serial, "
            "servo, or physical pickup authority."
        ),
        "input_dir": str(resolved_input),
        "output_dir": str(resolved_output),
        "archived_protocol_sha256": archived_protocol_sha,
        "archived_verification_sha256": archived_verification_sha,
        "module_sha256": sha256_file(Path(__file__).resolve()),
        "reference_sha256": control_obs["reference_sha256"],
        "fit_sha256": control_obs["fit_sha256"],
        "skill_bridge": binding.to_provenance_dict(),
        "expected_pawns": sorted(expected_set),
        "expected_empty": sorted(observed_square_set - expected_set),
        "threshold": min_match,
        "max_held_out_error_px": max_held_out_error_px,
        "checks": checks,
        "captures": capture_records,
        "shifted_image_control": {
            "frame": shifted_control,
            "source_frame": str(control_path.resolve()),
            "raw_sha256": control_obs["sha256"],
            "proof_class": "digital_perturbation",
            "status": control_obs["status"],
            "reason": control_obs.get("reason"),
            "observation": f"{control_stem}/observation.json",
            "review_image": f"{control_stem}/review.jpg",
        },
        "completed_at": _utc_now(),
    }

    (resolved_output / "verification.json").write_text(
        json.dumps(receipt, indent=2) + "\n",
        encoding="utf-8",
    )
    return receipt
