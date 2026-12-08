"""Offline tests for verifiable SkillBridge integration and Neon board-pawn localization."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from sim2claw import cli
from sim2claw.neon_board_pawn import (
    CHECK,
    GRID,
    PITCH,
    SEEDS,
    SKILL_BRIDGE_SRC_ENV,
    TEMPLATE_FOOT_XY,
    TEMPLATE_SLICE,
    NeonBoardPawnError,
    SkillBridgeIntegrationError,
    load_skill_bridge_perception,
    observe_saved_frame,
    resolve_skill_bridge_src_root,
    sha256_file,
    verify_saved_bundle,
)


COMPATIBLE_PERCEPTION_SOURCE = '''"""Minimal compatible SkillBridge geometry fixture for offline unit tests."""
from __future__ import annotations
import math
import numpy as np


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


def project_world_to_pixel(K: np.ndarray, T_world_from_cam: np.ndarray, point_world: np.ndarray):
    R_wc = T_world_from_cam[:3, :3]
    t_wc = T_world_from_cam[:3, 3]
    p_cam = R_wc.T @ (np.asarray(point_world, dtype=np.float64) - t_wc)
    depth = float(p_cam[2])
    if depth <= 1e-6:
        return np.array([math.nan, math.nan], dtype=np.float64), depth
    uvw = K @ (p_cam / depth)
    return uvw[:2].copy(), depth


def pixel_to_world_ray(K: np.ndarray, T_world_from_cam: np.ndarray, uv: np.ndarray):
    K_inv = np.linalg.inv(K)
    d_cam = K_inv @ np.array([float(uv[0]), float(uv[1]), 1.0], dtype=np.float64)
    d_world = _unit_vec(T_world_from_cam[:3, :3] @ d_cam)
    return T_world_from_cam[:3, 3].copy(), d_world


def ray_plane_intersection(
    K: np.ndarray,
    T_world_from_cam: np.ndarray,
    uv: np.ndarray,
    plane_point: np.ndarray,
    plane_normal: np.ndarray,
    sigma_px: float,
):
    origin, direction = pixel_to_world_ray(K, T_world_from_cam, uv)
    n = _unit_vec(plane_normal)
    denom = float(direction @ n)
    if abs(denom) < 1e-5:
        raise ValueError("camera ray nearly parallel to support plane")
    t = float((np.asarray(plane_point, dtype=np.float64) - origin) @ n) / denom
    if t <= 0.02 or t > 3.0:
        raise ValueError(f"invalid ray-plane depth {t:.3f} m")
    p_world = origin + t * direction
    fx = float(K[0, 0])
    in_plane_std = float(sigma_px) * (t / fx) / max(abs(denom), 0.35)
    normal_prior_std = 0.0022
    cov = (in_plane_std**2) * (np.eye(3) - np.outer(n, n)) + (normal_prior_std**2) * np.outer(n, n)
    std_xyz = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    return p_world, std_xyz
'''


def _write_fake_skill_bridge(root: Path, source: str = COMPATIBLE_PERCEPTION_SOURCE) -> Path:
    pkg = root / "src" / "skill_bridge"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    perception = pkg / "perception.py"
    perception.write_text(source, encoding="utf-8")
    return perception


def _build_synthetic_bench_assets(
    root: Path,
    pawns: tuple[str, ...] = ("A2", "B1", "C2"),
) -> tuple[Path, Path, np.ndarray, np.ndarray, np.ndarray]:
    """Render a deterministic 1280x720 checkerboard + textured dark pawns at exact C922 geometry."""

    focal = 981.0074266159413
    K = np.array([[focal, 0.0, 640.0], [0.0, focal, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    world = np.column_stack((GRID * PITCH, np.zeros(len(GRID))))
    seed_pts = SEEDS.reshape(-1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(world, seed_pts, K, None)
    assert ok
    R_cw, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_cw.T
    T[:3, 3] = -T[:3, :3] @ tvec.ravel()

    # Compute pixel-to-board homography H_board_from_px via the fitted camera pose.
    H_px_from_board = K @ np.column_stack((R_cw[:, 0] * PITCH, R_cw[:, 1] * PITCH, tvec.ravel()))
    H_board_from_px = np.linalg.inv(H_px_from_board)

    ys, xs = np.mgrid[0:720, 0:1280]
    homog = np.stack([xs, ys, np.ones_like(xs)], axis=-1).astype(np.float64)
    board = homog @ H_board_from_px.T
    bx = board[:, :, 0] / board[:, :, 2]
    by = board[:, :, 1] / board[:, :, 2]

    in_board = (bx >= 0.0) & (bx <= 8.0) & (by >= 0.0) & (by <= 8.0)
    # Match polarity required by fit_board_pose: for (i + j) % 2 == 0,
    # (-9,-6) [smaller x, larger y in board space] and (+9,+6) [larger x, smaller y]
    # must be brighter than (+9,-6) and (-9,+6).
    parity = (np.floor(bx).astype(int) + np.floor(by).astype(int)) % 2
    base_val = np.where(in_board, np.where(parity == 0, 45, 215), 110).astype(np.uint8)
    board_img = np.stack([base_val, base_val, base_val], axis=-1)

    # Create a distinctive textured dark-pawn patch (60x36) matching TEMPLATE_SLICE.
    y0, y1, x0, x1 = TEMPLATE_SLICE
    th, tw = y1 - y0, x1 - x0
    yy, xx = np.mgrid[0:th, 0:tw]
    pawn_patch = np.full((th, tw), 175, dtype=np.uint8)
    head = ((xx - 18.0) ** 2 + (yy - 14.0) ** 2) <= 9.5**2
    neck = (np.abs(xx - 18.0) <= 7.0) & (yy >= 18) & (yy <= 28)
    body = (np.abs(xx - 18.0) <= (7.5 + 0.35 * np.maximum(0, yy - 24))) & (yy >= 24) & (yy <= 53)
    pawn_mask = head | neck | body
    pawn_patch[pawn_mask] = 24
    # Add interior specular highlight so TM_CCOEFF_NORMED strongly distinguishes pawns from flat squares.
    highlight = ((xx - 15.0) ** 2 + (yy - 11.5) ** 2) <= 2.8**2
    pawn_patch[highlight] = 140
    collar = (np.abs(xx - 18.0) <= 6.5) & (yy >= 22) & (yy <= 25)
    pawn_patch[collar] = 95

    # Paint pawns on a board copy first, then extract the reference crop from B1 so
    # background contrast matches real C922 square crops while preserving exact grid crossings.
    frame_img = board_img.copy()
    b1_crop: np.ndarray | None = None
    for square in pawns:
        file_idx = ord(square[0]) - 65
        rank_idx = int(square[1]) - 1
        center = np.array([file_idx + 0.5, rank_idx + 0.5, 0.0]) * PITCH
        p_cam = T[:3, :3].T @ (center - T[:3, 3])
        uv = (K @ (p_cam / p_cam[2]))[:2]
        origin = np.rint(uv - TEMPLATE_FOOT_XY).astype(int)
        ox, oy = int(origin[0]), int(origin[1])
        for ch in range(3):
            roi = frame_img[oy : oy + th, ox : ox + tw, ch]
            roi[pawn_mask] = pawn_patch[pawn_mask]
        if square == "B1":
            b1_crop = frame_img[oy : oy + th, ox : ox + tw].copy()

    ref_img = np.full((720, 1280, 3), 120, dtype=np.uint8)
    if b1_crop is not None:
        ref_img[y0:y1, x0:x1] = b1_crop
    else:
        for ch in range(3):
            ref_img[y0:y1, x0:x1, ch] = pawn_patch
    ref_path = root / "ref-logitech.png"
    assert cv2.imwrite(str(ref_path), ref_img)

    fit_path = root / "board-pose-fit.json"
    fit_path.write_text(
        json.dumps({"logitech": {"camera_params": [0, 0, 0, 0, 0, 0, focal]}}),
        encoding="utf-8",
    )

    return ref_path, fit_path, frame_img, K, T


class SkillBridgeIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_modules = {
            name: mod
            for name, mod in list(sys.modules.items())
            if name == "skill_bridge" or name.startswith("skill_bridge.")
        }
        self._saved_env = os.environ.get(SKILL_BRIDGE_SRC_ENV)

    def tearDown(self) -> None:
        for name in list(sys.modules):
            if name == "skill_bridge" or name.startswith("skill_bridge."):
                sys.modules.pop(name, None)
        sys.modules.update(self._saved_modules)
        if self._saved_env is None:
            os.environ.pop(SKILL_BRIDGE_SRC_ENV, None)
        else:
            os.environ[SKILL_BRIDGE_SRC_ENV] = self._saved_env

    def test_no_hardcoded_developer_worktree_paths_in_source_or_script(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for rel in ("src/sim2claw/neon_board_pawn.py", "scripts/localize_neon_board_pawn.py"):
            content = (repo_root / rel).read_text(encoding="utf-8")
            self.assertNotIn("/Users/", content)
            self.assertNotIn("skill-bridge-neon-", content)

    def test_resolve_and_verify_explicit_src_and_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perception = _write_fake_skill_bridge(root)
            expected_sha = sha256_file(perception)

            for variant in (root, root / "src", root / "src" / "skill_bridge", perception):
                src_root, resolved_file = resolve_skill_bridge_src_root(variant)
                self.assertEqual(src_root, (root / "src").resolve())
                self.assertEqual(resolved_file, perception.resolve())

            binding = load_skill_bridge_perception(
                skill_bridge_src=root,
                expected_sha256=expected_sha,
            )
            self.assertEqual(binding.resolution, "arg:--skill-bridge-src")
            self.assertEqual(binding.perception_sha256, expected_sha)
            self.assertLess(binding.contract_probe_max_roundtrip_error_m, 1e-9)

            os.environ[SKILL_BRIDGE_SRC_ENV] = str(root)
            env_binding = load_skill_bridge_perception(expected_sha256=expected_sha)
            self.assertEqual(env_binding.resolution, f"env:{SKILL_BRIDGE_SRC_ENV}")
            self.assertEqual(env_binding.perception_sha256, expected_sha)

    def test_missing_or_mismatched_or_incompatible_skill_bridge_fails_closed(self) -> None:
        os.environ.pop(SKILL_BRIDGE_SRC_ENV, None)
        for name in list(sys.modules):
            if name == "skill_bridge" or name.startswith("skill_bridge."):
                sys.modules.pop(name, None)

        with mock.patch("importlib.import_module", side_effect=ModuleNotFoundError("skill_bridge")):
            with self.assertRaises(SkillBridgeIntegrationError):
                load_skill_bridge_perception()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fake_skill_bridge(root)
            with self.assertRaises(SkillBridgeIntegrationError):
                load_skill_bridge_perception(
                    skill_bridge_src=root,
                    expected_sha256="0" * 64,
                )

            bad_root = root / "bad"
            _write_fake_skill_bridge(
                bad_root,
                source=(
                    "import numpy as np\n"
                    "def project_world_to_pixel(K, T, pt):\n"
                    "    return np.array([0.0, 0.0]), 1.0\n"
                    "def ray_plane_intersection(K, T, uv, p0, n, s):\n"
                    "    return np.array([9.0, 9.0, 0.0]), np.array([0.01, 0.01, 0.01])\n"
                ),
            )
            with self.assertRaises(SkillBridgeIntegrationError):
                load_skill_bridge_perception(skill_bridge_src=bad_root)

            missing_path = root / "does-not-exist"
            with self.assertRaises(SkillBridgeIntegrationError):
                load_skill_bridge_perception(skill_bridge_src=missing_path)


class NeonBoardPawnWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_modules = {
            name: mod
            for name, mod in list(sys.modules.items())
            if name == "skill_bridge" or name.startswith("skill_bridge.")
        }

    def tearDown(self) -> None:
        for name in list(sys.modules):
            if name == "skill_bridge" or name.startswith("skill_bridge."):
                sys.modules.pop(name, None)
        sys.modules.update(self._saved_modules)

    def test_synthetic_end_to_end_verify_bundle_and_abstention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sb_root = root / "skill-bridge"
            perception = _write_fake_skill_bridge(sb_root)
            sb_sha = sha256_file(perception)

            ref_path, fit_path, base_frame, _, _ = _build_synthetic_bench_assets(
                root, pawns=("A2", "B1", "C2")
            )
            ref_sha = sha256_file(ref_path)
            fit_sha = sha256_file(fit_path)

            bundle = root / "bundle"
            bundle.mkdir()
            # Three distinct frames (differing only in one unused border pixel) + shifted control.
            for idx in range(1, 4):
                frame = base_frame.copy()
                frame[0, idx, 0] = idx * 17
                assert cv2.imwrite(str(bundle / f"capture-{idx}.png"), frame)
            shifted = cv2.warpAffine(
                base_frame, np.float32([[1, 0, 24], [0, 1, 22]]), (1280, 720)
            )
            assert cv2.imwrite(str(bundle / "registration-shift.png"), shifted)

            out_dir = root / "verified-out"
            receipt = verify_saved_bundle(
                bundle,
                out_dir,
                reference_image=ref_path,
                board_pose_fit=fit_path,
                expected_reference_sha256=ref_sha,
                expected_fit_sha256=fit_sha,
                captures=("capture-1.png", "capture-2.png", "capture-3.png"),
                shifted_control="registration-shift.png",
                skill_bridge_src=sb_root,
                expected_skill_bridge_sha256=sb_sha,
            )

            self.assertEqual(receipt["status"], "pass")
            self.assertEqual(receipt["proof_class"], "offline_saved_image_verification")
            self.assertFalse(receipt["hardware_accessed"])
            self.assertFalse(receipt["camera_accessed"])
            self.assertFalse(receipt["physical_authority"])
            self.assertEqual(receipt["skill_bridge"]["perception_sha256"], sb_sha)
            self.assertTrue(receipt["skill_bridge"]["contract_verified"])
            self.assertEqual(len(receipt["captures"]), 3)
            for cap in receipt["captures"]:
                self.assertEqual(cap["status"], "observed")
                self.assertEqual(cap["detected"], ["A2", "B1", "C2"])
                self.assertTrue(cap["match_layout"])
                self.assertLessEqual(cap["max_held_out_error_px"], 3.0)
                self.assertTrue((out_dir / cap["observation"]).is_file())
                self.assertTrue((out_dir / cap["review_image"]).is_file())

            control = receipt["shifted_image_control"]
            self.assertEqual(control["proof_class"], "digital_perturbation")
            self.assertEqual(control["status"], "abstain")
            self.assertIn("grid contrast or orientation failed", control["reason"])
            self.assertTrue((out_dir / "verification.json").is_file())

            # Refusing in-place overwrite protects original evidence.
            with self.assertRaises(NeonBoardPawnError):
                verify_saved_bundle(
                    bundle,
                    bundle,
                    reference_image=ref_path,
                    board_pose_fit=fit_path,
                    expected_reference_sha256=ref_sha,
                    expected_fit_sha256=fit_sha,
                    skill_bridge_src=sb_root,
                )

            # Reference hash mismatch fails closed.
            with self.assertRaises(NeonBoardPawnError):
                observe_saved_frame(
                    bundle / "capture-1.png",
                    root / "bad-ref-out",
                    reference_image=ref_path,
                    board_pose_fit=fit_path,
                    expected_reference_sha256="f" * 64,
                    expected_fit_sha256=fit_sha,
                    skill_bridge_src=sb_root,
                )

    def test_cli_entry_point_and_script_wrapper_fail_closed_and_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sb_root = root / "skill-bridge"
            _write_fake_skill_bridge(sb_root)
            ref_path, fit_path, base_frame, _, _ = _build_synthetic_bench_assets(
                root, pawns=("A2", "B1", "C2")
            )
            frame_path = root / "capture-1.png"
            assert cv2.imwrite(str(frame_path), base_frame)

            # CLI fails cleanly when pinned hashes do not match synthetic reference.
            stderr_buf = io.StringIO()
            with mock.patch("sys.stderr", stderr_buf):
                rc = cli.main(
                    [
                        "neon-board-pawn",
                        "observe",
                        str(frame_path),
                        str(root / "cli-out"),
                        "--reference-image",
                        str(ref_path),
                        "--board-pose-fit",
                        str(fit_path),
                        "--skill-bridge-src",
                        str(sb_root),
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("hash mismatch", stderr_buf.getvalue().lower())

            # CLI observe succeeds when expected asset hashes are provided explicitly.
            stdout_buf = io.StringIO()
            with mock.patch("sys.stdout", stdout_buf):
                rc = cli.main(
                    [
                        "neon-board-pawn",
                        "observe",
                        str(frame_path),
                        str(root / "cli-ok"),
                        "--reference-image",
                        str(ref_path),
                        "--board-pose-fit",
                        str(fit_path),
                        "--expected-reference-sha256",
                        sha256_file(ref_path),
                        "--expected-fit-sha256",
                        sha256_file(fit_path),
                        "--skill-bridge-src",
                        str(sb_root),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["status"], "observed")
            self.assertEqual(payload["detected"], ["A2", "B1", "C2"])

            # Compatibility script wrapper refuses missing SkillBridge cleanly.
            repo_root = Path(__file__).resolve().parents[1]
            script = repo_root / "scripts" / "localize_neon_board_pawn.py"
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {SKILL_BRIDGE_SRC_ENV, "PYTHONPATH"}
            }
            env["PYTHONPATH"] = str(repo_root / "src")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(frame_path),
                    str(root / "script-fail"),
                    "--reference-image",
                    str(ref_path),
                    "--board-pose-fit",
                    str(fit_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("skill_bridge", proc.stderr)


if __name__ == "__main__":
    unittest.main()
