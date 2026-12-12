import unittest

import cv2
import numpy as np

from tools import track_link_rotation as tracker

SIZE = (240, 420)  # rows, columns
UPPER = [(30, 130), (330, 130), (330, 200), (30, 200)]
FOREARM = [(30, 40), (330, 40), (330, 110), (30, 110)]
UPPER_TAG = ("tag", (280, 145, 40, 40))
FOREARM_TAG = ("tag", (40, 55, 40, 40))


def scene(forearm_deg=0.0, upper_deg=0.0, seed=7, forearm_tag_seed=3, surface_seed=1):
    """Two textured bars on a plain wall, each rotated about its left end.

    `seed` changes only the sensor noise; `surface_seed` changes the printed surfaces.
    """
    rng = np.random.default_rng(surface_seed)
    wall = np.full(SIZE, 150, np.float32)
    out = wall.copy()
    for polygon, angle, tag, tag_seed in (
        (UPPER, upper_deg, UPPER_TAG, 5),
        (FOREARM, forearm_deg, FOREARM_TAG, forearm_tag_seed),
    ):
        layer = np.zeros(SIZE, np.float32)
        mask = np.zeros(SIZE, np.uint8)
        cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 255)
        texture = cv2.GaussianBlur(rng.normal(0, 60, SIZE).astype(np.float32), (0, 0), 3)
        layer[mask > 0] = 110 + 4 * texture[mask > 0]
        x, y, w, h = tag[1]
        cells = np.random.default_rng(tag_seed).integers(0, 2, (6, 6)).astype(np.float32)
        layer[y : y + h, x : x + w] = cv2.resize(cells * 180 + 20, (w, h), interpolation=cv2.INTER_NEAREST)
        pivot = (float(polygon[0][0]), float((polygon[0][1] + polygon[3][1]) / 2))
        # Positive image angle is clockwise on screen because y points down.
        turn = cv2.getRotationMatrix2D(pivot, -angle, 1.0)
        layer = cv2.warpAffine(layer, turn, SIZE[::-1], flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(mask, turn, SIZE[::-1], flags=cv2.INTER_NEAREST)
        out[mask > 0] = layer[mask > 0]
    noise = np.random.default_rng(seed + 100).normal(0, 1.5, SIZE)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


class LinkRotationTrackerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = tracker.TrackerSettings()
        reference = scene()
        cls.upper = tracker.build_reference("upper", reference, UPPER, [UPPER_TAG], cls.settings)
        cls.forearm = tracker.build_reference("forearm", reference, FOREARM, [FOREARM_TAG], cls.settings)

    def measure(self, image):
        return tracker.measure_relative(self.upper, self.forearm, image, self.settings)

    def test_recovers_known_relative_rotation(self):
        for forearm, upper in ((0, 0), (4, 0), (-5, 0), (6, 1.5), (0, -2)):
            with self.subTest(forearm=forearm, upper=upper):
                out = self.measure(scene(forearm, upper, seed=11))
                self.assertIsNotNone(out["relative_image_angle_deg"], out)
                self.assertAlmostEqual(out["relative_image_angle_deg"], forearm - upper, delta=0.15)
                self.assertLess(out["relative_angle_sigma_deg"], 0.2)

    def test_shadow_gain_and_offset_do_not_drop_or_bias_the_angle(self):
        image = scene(5, 0, seed=11).astype(np.float32)
        ramp = np.linspace(0.45, 0.8, SIZE[1], dtype=np.float32)[None, :]
        shaded = np.clip(image * ramp - 8, 0, 255).astype(np.uint8)
        out = self.measure(shaded)
        self.assertIsNotNone(out["relative_image_angle_deg"], out)
        self.assertAlmostEqual(out["relative_image_angle_deg"], 5, delta=0.2)

    def test_partial_cover_keeps_angle_but_covered_link_is_rejected(self):
        image = scene(4, 0, seed=11)
        partial = image.copy()
        cv2.rectangle(partial, (150, 20), (215, 125), 60, -1)  # a finger across the forearm
        out = self.measure(partial)
        self.assertIsNotNone(out["relative_image_angle_deg"], out)
        self.assertAlmostEqual(out["relative_image_angle_deg"], 4, delta=0.2)
        self.assertLess(out["forearm"]["visible_fraction"], 0.9)
        half = image.copy()
        cv2.rectangle(half, (20, 10), (190, 128), 60, -1)  # only a stub of the forearm shows
        out = self.measure(half)
        self.assertIsNone(out["relative_image_angle_deg"])
        self.assertEqual(out["forearm"]["reason"], "agreeing blocks cover too little of the link")
        covered = image.copy()
        cv2.rectangle(covered, (20, 10), (300, 128), 60, -1)  # the forearm is hidden
        out = self.measure(covered)
        self.assertIsNone(out["relative_image_angle_deg"])
        self.assertFalse(out["forearm"]["accepted"])
        self.assertTrue(out["upper"]["accepted"])

    def test_hidden_identity_patch_rejects_an_otherwise_good_fit(self):
        image = scene(3, 0, seed=11)
        cv2.circle(image, (63, 78), 34, 70, -1)  # covers only the forearm tag
        out = self.measure(image)
        self.assertIsNone(out["relative_image_angle_deg"])
        self.assertEqual(out["forearm"]["reason"], "link identity not verified")
        self.assertAlmostEqual(out["forearm"]["candidate_angle_deg"], 3, delta=0.3)

    def test_different_tag_on_matching_body_is_not_accepted_as_the_link(self):
        out = self.measure(scene(0, 0, seed=7, forearm_tag_seed=99))
        self.assertIsNone(out["relative_image_angle_deg"])
        self.assertEqual(out["forearm"]["reason"], "link identity not verified")

    def test_unrelated_frame_and_bad_inputs(self):
        out = self.measure(scene(surface_seed=1234, forearm_tag_seed=8))
        self.assertIsNone(out["relative_image_angle_deg"])
        with self.assertRaises(ValueError):
            self.measure(np.zeros((10, 10), np.uint8))
        with self.assertRaises(ValueError):
            tracker.build_reference("upper", scene(), UPPER, [], self.settings)
        with self.assertRaises(ValueError):
            tracker.build_reference("upper", scene(), UPPER, [("tag", (400, 10, 40, 40))], self.settings)

    def test_smooth_surface_with_one_textured_end_is_not_measured(self):
        # A bar with a tag at one end and only gentle shading elsewhere cannot fix its angle.
        plain = np.full(SIZE, 150, np.float32)
        plain[40:110, 30:330] = 110 + np.linspace(0, 12, 300, dtype=np.float32)[None, :]
        x, y, w, h = FOREARM_TAG[1]
        cells = np.random.default_rng(3).integers(0, 2, (6, 6)).astype(np.float32)
        plain[y : y + h, x : x + w] = cv2.resize(cells * 180 + 20, (w, h), interpolation=cv2.INTER_NEAREST)
        noisy = lambda seed: np.clip(plain + np.random.default_rng(seed).normal(0, 1.5, SIZE), 0, 255).astype(np.uint8)  # noqa: E731
        link = tracker.build_reference("forearm", noisy(1), FOREARM, [FOREARM_TAG], self.settings)
        out = tracker.measure_link(link, noisy(2), self.settings)
        self.assertFalse(out["accepted"])
        self.assertNotIn("angle_deg", out)
        self.assertNotEqual(out["reason"], "link identity not verified")  # rejected on geometry, tag intact

    def test_each_frame_is_measured_without_memory_of_earlier_frames(self):
        moved = scene(5, 0, seed=11)
        first = self.measure(moved)
        self.measure(scene(-5, 2, seed=12))
        self.assertEqual(first, self.measure(moved))


if __name__ == "__main__":
    unittest.main()
