import unittest
from unittest.mock import patch

import numpy as np

from tools import evaluate_twin_camera_parity as parity


class TwinCameraParityTests(unittest.TestCase):
    def test_withheld_pixels_cannot_pull_the_camera_toward_them(self):
        grid = np.asarray(
            [(x, y) for x in range(1, 8) for y in range(1, 8)], dtype=float
        )
        pitch = 0.04125
        world = np.column_stack((grid * pitch, np.zeros(len(grid))))
        params = np.array([0.55, -0.18, 0.09, -0.14, -0.11, 0.72, 890])
        pixels = parity.project(params, world, (1280, 720))
        seed_ids = [0, 6, 42, 48]
        anchors = np.column_stack((grid[seed_ids], pixels[seed_ids]))
        held = (grid[:, 0] + 2 * grid[:, 1]) % 4 == 0
        held[seed_ids] = False
        pixels[held] += [3, 4]
        with patch.object(parity, "crossings", return_value=(grid, pixels)):
            result, _, _, actual_held, errors = parity.fit_camera(
                np.zeros((720, 1280, 3), dtype=np.uint8), anchors, pitch
            )
        np.testing.assert_array_equal(actual_held, held)
        np.testing.assert_allclose(result, params, atol=1e-5)
        np.testing.assert_allclose(errors[held], 5, atol=1e-6)

    def test_obscured_board_refuses_a_pose(self):
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        anchors = [[1, 1, 40, 40], [7, 1, 280, 40], [1, 7, 40, 200], [7, 7, 280, 200]]
        with self.assertRaisesRegex(ValueError, "Insufficient checker coverage"):
            parity.fit_camera(blank, anchors, 0.04125)
