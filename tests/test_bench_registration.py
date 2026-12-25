import json
import os
from pathlib import Path

import numpy as np
import pytest

from sim2claw.bench_board_scale import rgbd_pitch
from sim2claw.bench_registration import check_registration, evaluate
from sim2claw.bench_wrist_grid import WristGrid


def test_rgbd_perpendicular_spacing_uses_metric_depth():
    # A frontoparallel tile strip 100 mm away, 400 px focal, 160 px per tile.
    intrinsics = {
        "focal_length_px": [400, 400],
        "principal_point_px": [424, 240],
        "distortion_coefficients": [0] * 5,
    }
    calibration = {
        "intrinsics": dict.fromkeys(("depth", "color"), intrinsics),
        "extrinsics": {
            "enumerated_depth_to_color": {
                "rotation_matrix_row_major": np.eye(3),
                "translation_m": [0, 0, 0],
            }
        },
    }
    z = np.full((480, 848), 0.1)
    image = np.zeros((480, 848, 3), np.uint8)
    image[:, 160:320] = image[:, 480:640] = 200
    windows = [
        [x - 10, x + 10, sign] for x, sign in [(160, 1), (320, -1), (480, 1), (640, -1)]
    ]
    report, _ = rgbd_pitch(image, z, calibration, [40, 100], windows)
    np.testing.assert_allclose(report["adjacent_pitch_mm"], [40] * 3, atol=1e-8)


def test_retained_projector_native_pixels_and_units():
    camera = WristGrid.retained()
    q = [-23.516, -74.066, 97.407, -19.780, -91.209, 14.858]
    # Includes both a grid intersection and the B1 square centre.
    np.testing.assert_allclose(
        camera.project_grid(q, [[1, 1], [1.5, 0.5]]),
        [[179.870, 422.334], [92.170, 474.718]],
        atol=0.005,
    )
    for grid in ([], [[np.nan, 1]], [[9, 0]], [[2, 3, 4]]):
        with pytest.raises(ValueError, match="coordinate"):
            camera.project_grid(q, grid)
    with pytest.raises(ValueError, match="angles"):
        camera.project_grid(q[:5], [[1, 1]])


def test_archival_registration_without_motion_traces(tmp_path, monkeypatch):
    root = os.environ.get("SIM2CLAW_BENCH_EVIDENCE")
    if not root:
        pytest.skip("set SIM2CLAW_BENCH_EVIDENCE to the retained archive")
    from sim2claw.bench_evidence import Evidence

    def no_motion(self, name):
        pytest.fail(f"static audit requested a motion trace: {name}")

    monkeypatch.setattr(Evidence, "trace", no_motion)
    report = evaluate(Path(root), tmp_path)
    check_registration(report)
    assert json.loads((tmp_path / "receipt.json").read_text()) == report
    for p in report["wrist"]["reserved"].values():
        assert p["native"]["kinex"] < p["native"]["coupled"]
    report["wrist"]["reserved"]["held_a"]["native"]["kinex"] += 0.2
    with pytest.raises(ValueError, match="held_a native pixels"):
        check_registration(report)
