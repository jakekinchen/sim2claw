"""December wrist observation in native pixels, with square indices as input."""

import json

import cv2
import mujoco
import numpy as np

from .bench_replay import addresses
from .bench_scene import pose, rotvec_pose
from .home_workcell import build_home_workcell_spec
from .paths import REPO_ROOT

WRIST_PROFILE = REPO_ROOT / "configs/scenes/so101_wrist_grid_dec01_v1.json"


class WristGrid:
    def __init__(self, model, params):
        self.data = mujoco.MjData(model)
        self.qadr = addresses(model)[0]
        self.board_from_sim = rotvec_pose(params["sim_to_board_rotvec_translation_mm"])
        self.camera_from_tool = rotvec_pose(params["tool_to_cv_rotvec_translation_mm"])
        self.zero_deg = np.array(params["lift_elbow_flex_zero_deg"])
        f = params["focal_px"]
        u, v = params["center_px"]
        self.k = np.array([[f, 0, u], [0, f, v], [0, 0, 1.0]])
        self.dist = np.r_[params["radial"], 0.0, 0.0, 0.0]
        self.pitch = params["effective_grid_pitch_mm"]

    @classmethod
    def retained(cls):
        """Use the FK and optical parameters of the validated image bundle together."""
        return cls(
            build_home_workcell_spec().compile(), json.loads(WRIST_PROFILE.read_text())
        )

    def camera_from_board(self, observation):
        q = np.array(observation, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError(
                "expected five observed angles in degrees and a jaw percentage"
            )
        q[1:4] += self.zero_deg
        self.data.qpos[self.qadr] = (
            q * np.r_[np.full(5, np.pi / 180), 0.0191986] + np.r_[np.zeros(5), -0.17453]
        )
        mujoco.mj_kinematics(self.data.model, self.data)
        tool = self.data.body("left_gripper")
        tool_board = self.board_from_sim @ pose(
            tool.xmat.reshape(3, 3), 1000 * tool.xpos
        )
        return self.camera_from_tool @ np.linalg.inv(tool_board)

    def project_grid(self, observation, file_rank):
        """A1 outside playing corner is (0,0). B1 centre is (1.5,0.5)."""
        xy = np.asarray(file_rank, dtype=float)
        if (
            xy.ndim != 2
            or xy.shape[1] != 2
            or not len(xy)
            or not np.isfinite(xy).all()
            or np.any((xy < 0) | (xy > 8))
        ):
            raise ValueError("expected one or more board coordinate pairs in [0, 8]")
        xyz = np.column_stack((self.pitch * xy, np.zeros(len(xy))))
        return self.project_points(self.camera_from_board(observation), xyz)

    def project_points(self, camera_from_board, xyz):
        pts = xyz @ camera_from_board[:3, :3].T + camera_from_board[:3, 3]
        if np.any(pts[:, 2] <= 0):
            raise ValueError("board point lies behind the wrist camera")
        return cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.k, self.dist)[0][
            :, 0
        ]


def survey_wrist_profile(values):
    """Name the wrist subset of Kinex bundle.py's original parameter vector."""
    return {
        "sim_to_board_rotvec_translation_mm": values[:6],
        "tool_to_cv_rotvec_translation_mm": values[6:12],
        "focal_px": values[12],
        "center_px": [640.0, 360.0],
        "radial": values[13:15],
        "lift_elbow_flex_zero_deg": values[17:20],
        "effective_grid_pitch_mm": 44.45,
    }
