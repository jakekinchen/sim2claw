import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2claw.current_workcell import ROBOT_JOINTS
from tools import read_sync_frames, replay_registered_so101


class RegisteredReplayTests(unittest.TestCase):
    def test_unwrapped_signed_rotation_and_gripper_units(self):
        pose = [12, -31, 50, -20, 175, 75]
        recipe = {"signs": [1, -1, 1, 1, 1], "offsets_deg": [0, 5, 0, 0, 30]}
        angles = np.r_[np.deg2rad([12, 36, 50, -20, 205]), 0.5]
        replay_registered_so101.verify_mapping(recipe, pose, [-1, 1], angles)
        angles[-1] = 75
        with self.assertRaisesRegex(ValueError, "axis mapping"):
            replay_registered_so101.verify_mapping(recipe, pose, [-1, 1], angles)

    def test_reflection_cannot_change_board_handedness(self):
        with self.assertRaisesRegex(ValueError, "proper rotation"):
            replay_registered_so101.rigid(np.diag([-1, 1, 1, 1]))

    def test_angles_bound_to_observation_profile_and_axes(self):
        observation = {
            "pair": {"follower": {"raw": list(range(6))}},
            "identity": {"follower_calibration_sha256": "profile"},
        }
        angles = [0.1] * 6
        sample = {
            "observation_sha256": "obs",
            "follower_calibration_sha256": "profile",
            "raw": list(range(6)),
            "joint_names": list(ROBOT_JOINTS),
            "model_angles_rad": angles,
        }
        np.testing.assert_equal(
            replay_registered_so101.sample_angles(sample, observation, "obs"), angles
        )
        for key, wrong in (
            ("observation_sha256", "stale"),
            ("follower_calibration_sha256", "stale"),
            ("raw", [0] * 6),
            ("joint_names", list(reversed(ROBOT_JOINTS))),
            ("model_angles_rad", [float("nan")] * 6),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay_registered_so101.sample_angles(
                    {**sample, key: wrong}, observation, "obs"
                )

    @patch.object(read_sync_frames.cv2, "VideoCapture")
    def test_decodes_in_order_and_rejects_mislabeled_pts(self, open_movie):
        cap = open_movie.return_value
        cap.retrieve.return_value = (True, np.zeros((2, 2, 3), dtype=np.uint8))
        cap.get.side_effect = [80.0, 160.0, 40.0]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rows = [{"frame": i, "video_pts_s": i * 0.04} for i in range(5)]
            (directory / "frames.jsonl").write_text("\n".join(map(json.dumps, rows)))
            decoded = list(read_sync_frames.indexed_frames(directory, [4, 2, 2]))
            self.assertEqual([r["frame"] for r, _ in decoded], [2, 4])
            self.assertEqual(cap.grab.call_count, 5)
            cap.set.assert_not_called()
            with self.assertRaisesRegex(ValueError, "timestamps disagree"):
                list(read_sync_frames.indexed_frames(directory, [2]))
            self.assertEqual(cap.release.call_count, 2)
