"""Offline synthetic tests for tools.pinch_reference.stereo() and stereo validate()."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools import pinch_reference as ref

FRAME_SHAPE = (720, 1280, 3)


def _unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    return arr / np.linalg.norm(arr)


def _look_at(cam_pos, target, up_hint) -> tuple[np.ndarray, np.ndarray]:
    """Return (R_cam_board, t_cam_board) with OpenCV +X right, +Y down, +Z forward."""
    cam = np.asarray(cam_pos, dtype=np.float64)
    z_c = _unit(np.asarray(target, dtype=np.float64) - cam)
    x_c = _unit(np.cross(z_c, np.asarray(up_hint, dtype=np.float64)))
    y_c = np.cross(z_c, x_c)
    rot = np.vstack([x_c, y_c, z_c])
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-9)
    return rot, -rot @ cam


def _square_tag(center, normal, up_ref, size_mm: float) -> list[list[float]]:
    """Build 4 coplanar ArUco-ordered corners (TL, TR, BR, BL) in local coordinates."""
    c = np.asarray(center, dtype=np.float64)
    n = _unit(normal)
    u = _unit(np.cross(np.asarray(up_ref, dtype=np.float64), n))
    v = np.cross(n, u)
    h = 0.5 * size_mm
    corners = [c - h * u - h * v, c + h * u - h * v, c + h * u + h * v, c - h * u + h * v]
    return [pt.tolist() for pt in corners]


def _default_cameras() -> dict[str, dict]:
    r_side, t_side = _look_at([-20.0, -420.0, 220.0], [15.0, -10.0, 20.0], [0.0, 0.0, 1.0])
    r_over, t_over = _look_at([10.0, 25.0, 560.0], [10.0, -5.0, 0.0], [0.0, 1.0, 0.0])
    return {
        "side": {
            "K": [[1040.0, 0.0, 640.0], [0.0, 1040.0, 360.0], [0.0, 0.0, 1.0]],
            "dist": [-0.04, 0.015, 0.0005, -0.0004, 0.0],
            "R": r_side,
            "t": t_side,
        },
        "overhead": {
            "K": [[989.29, 0.0, 638.07], [0.0, 989.29, 340.55], [0.0, 0.0, 1.0]],
            "dist": [0.0127, -0.008, 0.0002, 0.0001, 0.0],
            "R": r_over,
            "t": t_over,
        },
    }


def _default_layouts(shared_tags: bool = False) -> tuple[dict, dict]:
    """Surveyed 3D tag layouts with independent nonzero origin offsets per body."""
    board_side = {
        "0": _square_tag([-110.0, -90.0, 0.0], [0.0, -0.35, 0.94], [0.0, 1.0, 0.0], 28.0),
        "1": _square_tag([115.0, -85.0, 24.0], [0.0, -0.35, 0.94], [0.0, 1.0, 0.0], 28.0),
        "2": _square_tag([-105.0, 95.0, 18.0], [0.1, -0.5, 0.86], [0.0, 1.0, 0.0], 28.0),
        "3": _square_tag([120.0, 90.0, 36.0], [-0.1, -0.5, 0.86], [0.0, 1.0, 0.0], 28.0),
    }
    board_over = {
        "0": board_side["0"],
        "1": board_side["1"],
        "4": _square_tag([-100.0, 105.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 28.0),
        "5": _square_tag([110.0, 100.0, 32.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 28.0),
    }
    # Jaw local origin (0,0,0) = fingertip pinch point; tags sit on a bracket offset ~(+22, -16, +44) mm.
    jaw_side = {
        "10": _square_tag([14.0, -18.0, 36.0], [-0.25, -0.82, 0.51], [0.0, 0.0, 1.0], 16.0),
        "11": _square_tag([30.0, -14.0, 52.0], [0.25, -0.78, 0.57], [0.0, 0.0, 1.0], 16.0),
    }
    jaw_over = (
        {"11": jaw_side["11"]}
        if shared_tags
        else {"12": _square_tag([22.0, -16.0, 62.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 16.0)}
    )
    # Pawn local origin (0,0,0) = pawn base center; tags sit on a cap offset ~(-11, +14, +35) mm.
    pawn_side = {
        "20": _square_tag([-15.0, 10.0, 28.0], [-0.30, -0.80, 0.52], [0.0, 0.0, 1.0], 12.0),
        "21": _square_tag([-7.0, 18.0, 42.0], [0.30, -0.78, 0.55], [0.0, 0.0, 1.0], 12.0),
    }
    pawn_over = (
        {"21": pawn_side["21"]}
        if shared_tags
        else {"22": _square_tag([-11.0, 14.0, 50.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 12.0)}
    )
    side_layout = {"board": board_side, "jaw": jaw_side, "pawn": pawn_side}
    over_layout = {"board": board_over, "jaw": jaw_over, "pawn": pawn_over}
    return side_layout, over_layout


def _make_rig(
    cameras: dict | None = None,
    *,
    shared_tags: bool = False,
    max_corner_px: float = 1.5,
    min_ray_sine: float = 0.25,
) -> dict:
    cams = _default_cameras() if cameras is None else cameras
    side_layout, over_layout = _default_layouts(shared_tags=shared_tags)
    return {
        "survey_id": "synthetic-stereo-v1",
        "camera_uid": "offline-side-cam",
        "overhead_uid": "offline-over-cam",
        "K": cams["side"]["K"],
        "dist": cams["side"]["dist"],
        "max_corner_px": max_corner_px,
        "min_ray_sine": min_ray_sine,
        "jaw_bound_mm": 1.2,
        "pawn_bound_mm": 1.2,
        "board": side_layout["board"],
        "jaw": side_layout["jaw"],
        "pawn": side_layout["pawn"],
        "stereo": {
            "camera_uid": "offline-over-cam",
            "K": cams["overhead"]["K"],
            "dist": cams["overhead"]["dist"],
            "board": over_layout["board"],
            "jaw": over_layout["jaw"],
            "pawn": over_layout["pawn"],
        },
        "checks": [],
    }


def _default_poses() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Known non-identity body poses in board coordinates near square E4."""
    r_jaw = cv2.Rodrigues(np.deg2rad([7.0, -5.0, 18.0]))[0]
    t_jaw = np.array([22.1, -19.2, 30.0], dtype=np.float64)
    r_pawn = cv2.Rodrigues(np.deg2rad([4.0, 3.0, -32.0]))[0]
    t_pawn = np.array([20.7, -20.5, 0.0], dtype=np.float64)
    return {
        "board": (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
        "jaw": (r_jaw, t_jaw),
        "pawn": (r_pawn, t_pawn),
    }


def _project_view(
    cam: dict,
    layout: dict,
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    noise_px: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[int, np.ndarray]:
    """Project known 3D local tag corners into camera pixels via cv2.projectPoints."""
    k = np.asarray(cam["K"], dtype=np.float64)
    dist = np.asarray(cam["dist"], dtype=np.float64)
    r_cb = np.asarray(cam["R"], dtype=np.float64)
    t_cb = np.asarray(cam["t"], dtype=np.float64)
    rvec = cv2.Rodrigues(r_cb)[0]
    seen: dict[int, np.ndarray] = {}
    for body in ("board", "jaw", "pawn"):
        r_body, t_body = poses[body]
        for tag, local_xyz in layout[body].items():
            pts_board = np.asarray(local_xyz, dtype=np.float64) @ r_body.T + t_body
            pts_cam = pts_board @ r_cb.T + t_cb
            assert np.all(pts_cam[:, 2] > 50.0), f"{body} tag {tag} too close or behind lens"
            uv = cv2.projectPoints(pts_board, rvec, t_cb, k, dist)[0].reshape(4, 2)
            assert np.all((uv[:, 0] >= 0.0) & (uv[:, 0] < 1280.0))
            assert np.all((uv[:, 1] >= 0.0) & (uv[:, 1] < 720.0))
            if noise_px > 0.0:
                assert rng is not None
                uv = uv + rng.normal(0.0, noise_px, size=uv.shape)
            seen[int(tag)] = uv
    return seen


def _tagged_frame(frame_id: int, view_id: int) -> np.ndarray:
    img = np.zeros(FRAME_SHAPE, dtype=np.uint8)
    img[0, 0] = [frame_id, view_id, 77]
    return img


def _write_png(path: Path, frame_id: int, view_id: int) -> str:
    ok, buf = cv2.imencode(".png", _tagged_frame(frame_id, view_id))
    assert ok
    raw = buf.tobytes()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _install_mock_detect(monkeypatch: pytest.MonkeyPatch, table: dict[tuple[int, int], dict[int, np.ndarray]]) -> None:
    def fake_detect(image: np.ndarray) -> dict[int, np.ndarray]:
        key = (int(image[0, 0, 0]), int(image[0, 0, 1]))
        return {tid: pts.copy() for tid, pts in table[key].items()}

    monkeypatch.setattr(ref, "detect", fake_detect)


@pytest.fixture(autouse=True)
def _forbid_camera_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):
        raise AssertionError("camera access is forbidden in offline tests")

    monkeypatch.setattr(cv2, "VideoCapture", _blocked)


@pytest.mark.parametrize("shared_tags", [False, True])
def test_stereo_exact_noiseless_nonzero_origin_offsets(monkeypatch: pytest.MonkeyPatch, shared_tags: bool) -> None:
    cams = _default_cameras()
    rig = _make_rig(cams, shared_tags=shared_tags)
    poses = _default_poses()

    # Confirm nonzero local origin offsets (tag centroids far from local (0,0,0)).
    for body in ("board", "jaw", "pawn"):
        centroid = np.vstack([np.asarray(v) for v in rig[body].values()]).mean(axis=0)
        assert np.linalg.norm(centroid) > 15.0

    side_obs = _project_view(cams["side"], rig, poses)
    over_obs = _project_view(cams["overhead"], rig["stereo"], poses)
    _install_mock_detect(monkeypatch, {(0, 0): side_obs, (0, 1): over_obs})

    side_img, over_img = _tagged_frame(0, 0), _tagged_frame(0, 1)
    out_stereo = ref.stereo(side_img, over_img, rig)
    out_single = ref.measure(side_img, rig)

    for body in ("jaw", "pawn"):
        truth = poses[body][1]
        assert np.allclose(out_stereo[body], truth, atol=1e-6)
        assert np.allclose(out_single[body], truth, atol=1e-5)
    assert out_stereo["max_corner_px"] < 1e-6


def test_stereo_realistic_pixel_noise_improves_over_single_view(monkeypatch: pytest.MonkeyPatch) -> None:
    cams = _default_cameras()
    rig = _make_rig(cams, max_corner_px=2.0)
    poses = _default_poses()
    rng = np.random.default_rng(20261221)

    single_3d, stereo_3d = [], []
    single_rank, stereo_rank = [], []
    side_img, over_img = _tagged_frame(1, 0), _tagged_frame(1, 1)

    for _ in range(30):
        side_obs = _project_view(cams["side"], rig, poses, noise_px=0.25, rng=rng)
        over_obs = _project_view(cams["overhead"], rig["stereo"], poses, noise_px=0.25, rng=rng)
        _install_mock_detect(monkeypatch, {(1, 0): side_obs, (1, 1): over_obs})

        m_single = ref.measure(side_img, rig)
        m_stereo = ref.stereo(side_img, over_img, rig)
        assert m_stereo["max_corner_px"] <= rig["max_corner_px"]

        err_s = np.asarray(m_single["jaw"]) - poses["jaw"][1]
        err_st = np.asarray(m_stereo["jaw"]) - poses["jaw"][1]
        single_3d.append(float(np.linalg.norm(err_s)))
        stereo_3d.append(float(np.linalg.norm(err_st)))
        single_rank.append(abs(float(err_s[1])))
        stereo_rank.append(abs(float(err_st[1])))

    # A second view improves depth here. Error does not scale by a fixed factor.
    assert np.median(stereo_3d) == pytest.approx(0.5123, abs=0.01)
    assert np.median(stereo_3d) < np.median(single_3d)
    assert np.percentile(stereo_3d, 90) < np.percentile(single_3d, 90)
    assert np.median(stereo_rank) < np.median(single_rank)


def test_stereo_rejects_weak_baseline_and_honors_min_ray_sine(monkeypatch: pytest.MonkeyPatch) -> None:
    # Weak baseline: second camera displaced only 30 mm from oblique side camera (~4 deg triangulation).
    cams_weak = _default_cameras()
    r_near, t_near = _look_at([10.0, -420.0, 225.0], [15.0, -10.0, 20.0], [0.0, 0.0, 1.0])
    cams_weak["overhead"]["R"] = r_near
    cams_weak["overhead"]["t"] = t_near
    rig_weak = _make_rig(cams_weak, shared_tags=True, min_ray_sine=0.25)
    poses = _default_poses()

    side_obs = _project_view(cams_weak["side"], rig_weak, poses)
    over_obs = _project_view(cams_weak["overhead"], rig_weak["stereo"], poses)
    _install_mock_detect(monkeypatch, {(2, 0): side_obs, (2, 1): over_obs})

    with pytest.raises(ValueError, match="weak stereo geometry"):
        ref.stereo(_tagged_frame(2, 0), _tagged_frame(2, 1), rig_weak)

    # Boundary check on normal oblique + overhead geometry (true ray sine ~ 0.92).
    cams_ok = _default_cameras()
    rig_ok = _make_rig(cams_ok, min_ray_sine=0.90)
    _install_mock_detect(
        monkeypatch,
        {
            (3, 0): _project_view(cams_ok["side"], rig_ok, poses),
            (3, 1): _project_view(cams_ok["overhead"], rig_ok["stereo"], poses),
        },
    )
    ref.stereo(_tagged_frame(3, 0), _tagged_frame(3, 1), rig_ok)
    rig_ok["min_ray_sine"] = 0.99
    with pytest.raises(ValueError, match="weak stereo geometry"):
        ref.stereo(_tagged_frame(3, 0), _tagged_frame(3, 1), rig_ok)


@pytest.mark.parametrize("mode", ["shift_mm", "rotate_deg"])
def test_stereo_rejects_wrong_overhead_extrinsic(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Wrong overhead board survey yields 0 px board PnP error but fails joint stereo reprojection."""
    cams = _default_cameras()
    rig_true = _make_rig(cams, max_corner_px=1.5)
    poses = _default_poses()

    side_obs = _project_view(cams["side"], rig_true, poses)
    over_obs = _project_view(cams["overhead"], rig_true["stereo"], poses)
    _install_mock_detect(monkeypatch, {(4, 0): side_obs, (4, 1): over_obs})

    rig_bad = copy.deepcopy(rig_true)
    # Use disjoint overhead board tags so panel_ids check passes, then corrupt the overhead board frame.
    rig_bad["stereo"]["board"] = {
        "4": _square_tag([-100.0, -90.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 28.0),
        "5": _square_tag([110.0, -85.0, 28.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 28.0),
        "6": _square_tag([-100.0, 105.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 28.0),
        "7": _square_tag([110.0, 100.0, 32.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 28.0),
    }
    over_obs_disjoint = _project_view(cams["overhead"], rig_bad["stereo"], poses)
    _install_mock_detect(monkeypatch, {(4, 0): side_obs, (4, 1): over_obs_disjoint})

    if mode == "shift_mm":
        shift = np.array([5.0, -3.0, 0.0])
        for tid, pts in rig_bad["stereo"]["board"].items():
            rig_bad["stereo"]["board"][tid] = (np.asarray(pts) + shift).tolist()
    else:
        rot = cv2.Rodrigues(np.deg2rad([0.0, 0.0, 2.5]))[0]
        for tid, pts in rig_bad["stereo"]["board"].items():
            rig_bad["stereo"]["board"][tid] = (np.asarray(pts) @ rot.T).tolist()

    with pytest.raises(ValueError, match="stereo reprojection error"):
        ref.stereo(_tagged_frame(4, 0), _tagged_frame(4, 1), rig_bad)


@pytest.mark.parametrize(
    ("corruption", "expected_msg"),
    [
        ("overhead_jaw_corner", "stereo reprojection error"),
        ("overhead_pawn_order", "stereo reprojection error"),
        ("side_jaw_corner", "reference corner error"),
        ("overhead_board_corner", "reference corner error"),
        ("missing_overhead_tag", "hidden jaw tag 12"),
    ],
)
def test_stereo_rejects_corrupted_or_missing_marker(
    monkeypatch: pytest.MonkeyPatch, corruption: str, expected_msg: str
) -> None:
    cams = _default_cameras()
    rig = _make_rig(cams, max_corner_px=1.5)
    poses = _default_poses()

    side_obs = _project_view(cams["side"], rig, poses)
    over_obs = _project_view(cams["overhead"], rig["stereo"], poses)

    if corruption == "overhead_jaw_corner":
        over_obs[12][0] += np.array([4.0, -3.0])
    elif corruption == "overhead_pawn_order":
        over_obs[22] = over_obs[22][[1, 0, 2, 3]]
    elif corruption == "side_jaw_corner":
        side_obs[10][2] += np.array([5.0, 0.0])
    elif corruption == "overhead_board_corner":
        over_obs[4][1] += np.array([0.0, 5.0])
    elif corruption == "missing_overhead_tag":
        del over_obs[12]

    _install_mock_detect(monkeypatch, {(5, 0): side_obs, (5, 1): over_obs})
    with pytest.raises(ValueError, match=expected_msg):
        ref.stereo(_tagged_frame(5, 0), _tagged_frame(5, 1), rig)


def test_stereo_rejects_invalid_inputs_and_inconsistent_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    cams = _default_cameras()
    rig = _make_rig(cams)
    poses = _default_poses()
    _install_mock_detect(
        monkeypatch,
        {
            (6, 0): _project_view(cams["side"], rig, poses),
            (6, 1): _project_view(cams["overhead"], rig["stereo"], poses),
        },
    )
    side_img, over_img = _tagged_frame(6, 0), _tagged_frame(6, 1)

    with pytest.raises(ValueError, match="unexpected reference resolution"):
        ref.stereo(side_img, np.zeros((480, 640, 3), dtype=np.uint8), rig)

    bad_k = copy.deepcopy(rig)
    bad_k["stereo"]["K"][0][0] = -100.0
    with pytest.raises(ValueError, match="invalid intrinsics"):
        ref.stereo(side_img, over_img, bad_k)

    bad_skew = copy.deepcopy(rig)
    bad_skew["stereo"]["K"][0][1] = 0.5
    with pytest.raises(ValueError, match="invalid intrinsics"):
        ref.stereo(side_img, over_img, bad_skew)

    bad_tag_id = copy.deepcopy(rig)
    bad_tag_id["stereo"]["pawn"]["50"] = bad_tag_id["stereo"]["pawn"].pop("22")
    with pytest.raises(ValueError, match="reused tag or invalid ID"):
        ref.stereo(side_img, over_img, bad_tag_id)

    bad_reuse = copy.deepcopy(rig)
    bad_reuse["stereo"]["pawn"]["10"] = bad_reuse["jaw"]["10"]
    with pytest.raises(ValueError, match="inconsistent tag layout"):
        ref.stereo(side_img, over_img, bad_reuse)

    bad_mismatch = copy.deepcopy(rig)
    bad_mismatch["stereo"]["board"]["0"] = (np.asarray(bad_mismatch["board"]["0"]) + [1.0, 0.0, 0.0]).tolist()
    with pytest.raises(ValueError, match="inconsistent tag layout"):
        ref.stereo(side_img, over_img, bad_mismatch)

    # Shared tag stored as numpy arrays in both views must compare cleanly via np.array_equal.
    np_rig = copy.deepcopy(rig)
    np_rig["board"]["0"] = np.asarray(np_rig["board"]["0"], dtype=np.float64)
    np_rig["stereo"]["board"]["0"] = np.asarray(np_rig["stereo"]["board"]["0"], dtype=np.float64)
    np_out = ref.stereo(side_img, over_img, np_rig)
    assert np.allclose(np_out["jaw"], poses["jaw"][1], atol=1e-6)

    bad_empty = copy.deepcopy(rig)
    bad_empty["stereo"]["pawn"] = {}
    with pytest.raises(ValueError, match="missing stereo layout"):
        ref.stereo(side_img, over_img, bad_empty)

    bad_sine = copy.deepcopy(rig)
    bad_sine["min_ray_sine"] = True  # bool must be rejected by positive()
    with pytest.raises(ValueError, match="invalid uncertainty or limit"):
        ref.stereo(side_img, over_img, bad_sine)


def _build_validate_fixture(
    tmp_path: Path,
    *,
    noise_px: float = 0.0,
    seed: int = 101,
) -> tuple[dict, dict[tuple[int, int], dict[int, np.ndarray]]]:
    cams = _default_cameras()
    rig = _make_rig(cams, max_corner_px=2.0)
    rig["jaw_bound_mm"] = 1.0
    rig["pawn_bound_mm"] = 1.0
    rng = np.random.default_rng(seed)

    base_poses = _default_poses()
    # Three non-collinear 2D (jaw - pawn) offsets per lighting condition at square E4.
    offsets_xy = [(0.0, 0.0), (2.2, 0.4), (0.3, 2.4)]
    table: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    checks = []
    frame_id = 10

    for light in ("bright", "dim"):
        for dx, dy in offsets_xy:
            poses = {
                "board": base_poses["board"],
                "pawn": (base_poses["pawn"][0], base_poses["pawn"][1].copy()),
                "jaw": (
                    base_poses["jaw"][0],
                    base_poses["pawn"][1] + np.array([dx, dy, 30.0]),
                ),
            }
            side_name = f"{light}_{frame_id}_side.png"
            over_name = f"{light}_{frame_id}_over.png"
            side_sha = _write_png(tmp_path / side_name, frame_id, 0)
            over_sha = _write_png(tmp_path / over_name, frame_id, 1)
            table[(frame_id, 0)] = _project_view(cams["side"], rig, poses, noise_px=noise_px, rng=rng)
            table[(frame_id, 1)] = _project_view(cams["overhead"], rig["stereo"], poses, noise_px=noise_px, rng=rng)
            checks.append(
                {
                    "square": "E4",
                    "light": light,
                    "image": side_name,
                    "sha256": side_sha,
                    "overhead": over_name,
                    "overhead_sha256": over_sha,
                    "jaw": poses["jaw"][1].tolist(),
                    "pawn": poses["pawn"][1].tolist(),
                    "gauge_bound_mm": 0.25,
                }
            )
            frame_id += 1

    # Add an entry on a different square to confirm validate() filters strictly by square.
    checks.append(
        {
            "square": "D2",
            "light": "bright",
            "image": "nonexistent_side.png",
            "sha256": "0" * 64,
            "overhead": "nonexistent_over.png",
            "overhead_sha256": "1" * 64,
            "jaw": [0.0, 0.0, 30.0],
            "pawn": [0.0, 0.0, 0.0],
            "gauge_bound_mm": 0.25,
        }
    )
    rig["checks"] = checks
    return rig, table


def test_subpixel_jitter_can_exceed_pawn_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rig, table = _build_validate_fixture(tmp_path, noise_px=0.15)
    _install_mock_detect(monkeypatch, table)
    with pytest.raises(ValueError, match="dim pawn gauge exceeds declared bound"):
        ref.validate(rig, tmp_path, "E4", set())


def test_validate_stereo_happy_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rig, table = _build_validate_fixture(tmp_path, noise_px=0.0)
    _install_mock_detect(monkeypatch, table)

    seen: set[str] = set()
    res = ref.validate(rig, tmp_path, "E4", seen)

    assert res["survey_id"] == "synthetic-stereo-v1"
    assert res["bounds_mm"] == {"jaw": 1.0, "pawn": 1.0}
    assert len(res["checks"]) == 6
    assert [c["light"] for c in res["checks"]].count("bright") == 3
    assert [c["light"] for c in res["checks"]].count("dim") == 3
    assert all(c["error_mm"]["jaw"] + 0.25 <= 1.0 and c["error_mm"]["pawn"] + 0.25 <= 1.0 for c in res["checks"])
    # 6 side + 6 overhead unique image digests recorded in seen.
    assert len(seen) == 12


@pytest.mark.parametrize(
    ("fault", "expected_msg"),
    [
        ("tampered_overhead_hash", "changed or reused overhead gauge"),
        ("reused_overhead_across_rows", "changed or reused overhead gauge"),
        ("overhead_equals_side", "changed or reused overhead gauge"),
        ("overhead_already_seen", "changed or reused overhead gauge"),
        ("corrupt_overhead_bytes", "invalid overhead gauge"),
        ("jaw_bound_exceeded", "bright jaw gauge exceeds declared bound"),
        ("collinear_dim_offsets", "missing independent two-axis dim gauge checks at E4"),
        ("too_few_bright_checks", "missing independent two-axis bright gauge checks at E4"),
        ("corrupted_overhead_marker", "stereo reprojection error"),
        ("missing_survey_id", "missing survey identity"),
        ("wrong_stereo_camera_uid", "wrong stereo camera"),
    ],
)
def test_validate_stereo_fail_closed_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str, expected_msg: str
) -> None:
    rig, table = _build_validate_fixture(tmp_path, noise_px=0.0)
    seen: set[str] = set()

    if fault == "tampered_overhead_hash":
        (tmp_path / rig["checks"][0]["overhead"]).write_bytes(b"tampered")
    elif fault == "reused_overhead_across_rows":
        rig["checks"][1]["overhead"] = rig["checks"][0]["overhead"]
        rig["checks"][1]["overhead_sha256"] = rig["checks"][0]["overhead_sha256"]
    elif fault == "overhead_equals_side":
        rig["checks"][0]["overhead"] = rig["checks"][0]["image"]
        rig["checks"][0]["overhead_sha256"] = rig["checks"][0]["sha256"]
    elif fault == "overhead_already_seen":
        seen.add(rig["checks"][0]["overhead_sha256"])
    elif fault == "corrupt_overhead_bytes":
        bad = b"not-a-valid-png"
        (tmp_path / rig["checks"][0]["overhead"]).write_bytes(bad)
        rig["checks"][0]["overhead_sha256"] = hashlib.sha256(bad).hexdigest()
    elif fault == "jaw_bound_exceeded":
        rig["checks"][0]["jaw"][0] += 0.90  # 0.90 + 0.25 > 1.0
    elif fault == "collinear_dim_offsets":
        # Make all 3 dim offsets lie along the file axis (rank 1).
        for i, row in enumerate(r for r in rig["checks"] if r["square"] == "E4" and r["light"] == "dim"):
            row["jaw"] = [row["pawn"][0] + float(i), row["pawn"][1], 30.0]
            fid = int(row["image"].split("_")[1])
            cams = _default_cameras()
            base_poses = _default_poses()
            poses = {
                "board": base_poses["board"],
                "pawn": (base_poses["pawn"][0], np.asarray(row["pawn"], dtype=np.float64)),
                "jaw": (base_poses["jaw"][0], np.asarray(row["jaw"], dtype=np.float64)),
            }
            table[(fid, 0)] = _project_view(cams["side"], rig, poses)
            table[(fid, 1)] = _project_view(cams["overhead"], rig["stereo"], poses)
    elif fault == "too_few_bright_checks":
        rig["checks"].pop(0)
    elif fault == "corrupted_overhead_marker":
        table[(10, 1)][12][0] += np.array([5.0, 0.0])
    elif fault == "missing_survey_id":
        rig["survey_id"] = "   "
    elif fault == "wrong_stereo_camera_uid":
        rig["stereo"]["camera_uid"] = "mismatched-overhead-uid"

    seen_before = seen.copy()
    _install_mock_detect(monkeypatch, table)
    with pytest.raises(ValueError, match=expected_msg):
        ref.validate(rig, tmp_path, "E4", seen)
    # validate() must leave caller's seen set unmodified on failure.
    assert seen == seen_before
