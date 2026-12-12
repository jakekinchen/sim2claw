"""MuJoCo-backed kinematics, SyncRoute planner, and calibration service for Studio Pendant.

This service powers `/pendant.html` inside sim2claw Studio. It computes exact
MuJoCo forward kinematics, damped-least-squares Jacobian inverse kinematics
(world or tool frame, with optional approach-axis alignment), recalibrated
SO-101 follower EEPROM bounds, true MuJoCo collision-geom clearances, and dense
``SyncRoute`` path verification over the canonical workcell.

All endpoints remain simulation-preview only (`physical_authority: False`) and
never open a serial bus, camera stream, or hardware motion command. Live physical
joint mirroring (passive / torque-off read-only) stays owned by
``LiveWorkspaceService``.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Sequence

import mujoco
import numpy as np
from .pendant_motion import project_drag as _project_drag

from .current_workcell import (
    BOARD_FILES,
    BOARD_RANKS,
    CURRENT_TASK_PIECE_LAYOUT,
    CURRENT_WORKCELL_ID,
    ROBOT_JOINTS,
    build_current_workcell_spec,
    current_square_center,
    initialize_robot_poses,
)
from .pendant_trajectory import compile_move, compute_plan_sha256, motion_sha256, validate_move
from .physical_sim_replay import physical_values_to_sim
from .state_trace import build_scene_manifest
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute


PENDANT_BOOTSTRAP_SCHEMA = "sim2claw.pendant_bootstrap.v1"
PENDANT_FK_SCHEMA = "sim2claw.pendant_fk.v1"
PENDANT_IK_SCHEMA = "sim2claw.pendant_ik.v1"
PENDANT_PLAN_SCHEMA = "sim2claw.pendant_plan.v1"

LEFT_ARM_BODIES: tuple[str, ...] = (
    "left_edge_clamp",
    "left_base",
    "left_shoulder",
    "left_upper_arm",
    "left_lower_arm",
    "left_wrist",
    "left_gripper",
    "left_camera_mount",
    "left_moving_jaw_so101_v1",
)

JOINT_LABELS: dict[str, str] = {
    "shoulder_pan": "Base Pan",
    "shoulder_lift": "Shoulder Lift",
    "elbow_flex": "Elbow Flex",
    "wrist_flex": "Wrist Pitch",
    "wrist_roll": "Wrist Roll",
    "gripper": "Gripper Jaw",
}

AUTHORITY_LIMITS: dict[str, Any] = {
    "mode": "simulation_preview",
    "physical_authority": False,
    "robot_motion": False,
    "camera_opened": False,
    "calibration_proof_claimed": False,
    "note": (
        "Interactive MuJoCo simulation & SyncRoute planner. Guided poses and "
        "planned targets never send servo commands or emit a physical calibration certificate."
    ),
}


@dataclass(frozen=True)
class CalibrationWaypointSpec:
    id: str
    title: str
    detail: str
    azimuth_deg: float
    elevation_deg: float
    radius_m: float
    wrist_roll_rad: float
    gripper_rad: float


# Six evenly distributed viewpoints around the calibration dome above the board
# (reachable by the left SO-101 arm with <1 mm IK error and SyncRoute clearance).
CALIBRATION_WAYPOINT_SPECS: tuple[CalibrationWaypointSpec, ...] = (
    CalibrationWaypointSpec(
        id="cal_pose_1",
        title="High center overhead",
        detail="Centered above ChArUco target for nominal focal scale",
        azimuth_deg=0.0,
        elevation_deg=76.0,
        radius_m=0.175,
        wrist_roll_rad=1.57,
        gripper_rad=0.35,
    ),
    CalibrationWaypointSpec(
        id="cal_pose_2",
        title="Front-left oblique",
        detail="Left flank tilt to constrain horizontal skew and focal length",
        azimuth_deg=-52.0,
        elevation_deg=48.0,
        radius_m=0.145,
        wrist_roll_rad=1.15,
        gripper_rad=0.35,
    ),
    CalibrationWaypointSpec(
        id="cal_pose_3",
        title="Front-right oblique",
        detail="Right flank opposite roll for balanced lens distortion",
        azimuth_deg=52.0,
        elevation_deg=48.0,
        radius_m=0.145,
        wrist_roll_rad=1.98,
        gripper_rad=0.35,
    ),
    CalibrationWaypointSpec(
        id="cal_pose_4",
        title="Far-left elevated",
        detail="Extended left dome sector with rotated wrist frame",
        azimuth_deg=-118.0,
        elevation_deg=54.0,
        radius_m=0.135,
        wrist_roll_rad=0.88,
        gripper_rad=0.35,
    ),
    CalibrationWaypointSpec(
        id="cal_pose_5",
        title="Low-center close inspection",
        detail="Close approach over target center for depth parallax",
        azimuth_deg=180.0,
        elevation_deg=46.0,
        radius_m=0.130,
        wrist_roll_rad=1.57,
        gripper_rad=0.35,
    ),
    CalibrationWaypointSpec(
        id="cal_pose_6",
        title="Far-right elevated",
        detail="Extended right dome sector completing 360° viewpoint coverage",
        azimuth_deg=118.0,
        elevation_deg=54.0,
        radius_m=0.135,
        wrist_roll_rad=2.24,
        gripper_rad=0.35,
    ),
)


class PendantStudioError(ValueError):
    """Raised when a pendant FK/IK/plan request violates joint or workspace bounds."""


def _sim_rad_to_physical_units(
    q_rad: np.ndarray,
    gripper_bounds: np.ndarray,
) -> np.ndarray:
    """Convert sim radians (6,) into physical follower units (5 deg, 1 gripper %)."""
    out = np.empty(6, dtype=np.float64)
    out[:5] = np.rad2deg(q_rad[:5])
    low, high = float(gripper_bounds[0]), float(gripper_bounds[1])
    span = max(high - low, 1e-9)
    out[5] = float(np.clip((float(q_rad[5]) - low) / span * 100.0, 0.0, 100.0))
    return out


class PendantKinematicsService:
    """Thread-safe MuJoCo FK/IK, SyncRoute planner & calibration provider."""

    def __init__(self, *, follower_profile: str = RECALIBRATED_FOLLOWER_PROFILE) -> None:
        self._lock = threading.RLock()
        self.follower_profile = follower_profile
        self.route = SyncRoute(follower_profile)

        spec = build_current_workcell_spec()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        initialize_robot_poses(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.manifest = build_scene_manifest(piece_layout=CURRENT_TASK_PIECE_LAYOUT)
        self.joint_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"left_{name}"))
            for name in ROBOT_JOINTS
        ]
        self.qpos_adrs = [int(self.model.jnt_qposadr[jid]) for jid in self.joint_ids]
        self.dof_adrs = [int(self.model.jnt_dofadr[jid]) for jid in self.joint_ids]

        # Match SyncRoute's recalibrated EEPROM bounds so live mirroring near
        # folded rest is never silently clamped to narrower base XML ranges.
        self.joint_ranges = self.route.limits.copy()
        for idx, jid in enumerate(self.joint_ids):
            self.model.jnt_range[jid, 0] = self.joint_ranges[idx, 0]
            self.model.jnt_range[jid, 1] = self.joint_ranges[idx, 1]

        raw_home = np.asarray(
            [float(self.data.qpos[adr]) for adr in self.qpos_adrs], dtype=np.float64
        )
        self.tip_site_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_gripperframe")
        )
        self.base_body_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_base")
        )
        self.arm_body_ids = {
            name: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            for name in LEFT_ARM_BODIES
        }
        self._table_geom_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
        )
        self._jaw_body_ids = {
            self.arm_body_ids["left_gripper"],
            self.arm_body_ids["left_moving_jaw_so101_v1"],
        }

        # Real tabletop surface vs. canonical chessboard surface
        if self._table_geom_id >= 0:
            self.table_top_z_m = float(
                self.data.geom_xpos[self._table_geom_id, 2]
                + self.model.geom_size[self._table_geom_id, 2]
            )
        else:
            self.table_top_z_m = 0.785

        d4 = np.asarray(current_square_center("d4"), dtype=np.float64)
        e5 = np.asarray(current_square_center("e5"), dtype=np.float64)
        self.board_center_m = 0.5 * (d4 + e5)
        self.board_top_z_m = float(self.board_center_m[2])
        self.dome_radius_m = 0.135

        # Ensure the default Pendant home pose clears all pawns and passes SyncRoute
        home_ok, _ = self._check_sync_route_pose(raw_home)
        if home_ok:
            self.home_joints_rad = raw_home
        else:
            raw_tcp = self.data.site_xpos[self.tip_site_id].copy()
            lifted, _ = self._solve_ik_unlocked(
                seed_joints_rad=raw_home,
                target_tcp_xyz_m=raw_tcp + np.array([0.0, 0.0, 0.048], dtype=np.float64),
                max_iters=100,
                damping=0.008,
            )
            self.home_joints_rad = lifted

        # Precompute all 64 canonical board square centers in world meters
        self._board_squares: dict[str, list[float]] = {}
        for f_ch in BOARD_FILES:
            for r_ch in BOARD_RANKS:
                sq = f"{f_ch}{r_ch}"
                cx, cy, cz = current_square_center(sq)
                self._board_squares[sq] = [round(cx, 5), round(cy, 5), round(cz, 5)]

        # Place the optional ChArUco calibration dome along arm-to-board line
        self.base_xyz_m = self.data.xpos[self.base_body_id].copy()
        base_xy = self.base_xyz_m[:2].copy()
        board_xy = self.board_center_m[:2].copy()
        to_board = board_xy - base_xy
        dist = float(np.linalg.norm(to_board))
        dir_xy = to_board / max(dist, 1e-6)
        target_dist = min(dist, 0.305)
        dome_xy = base_xy + dir_xy * target_dist
        self.dome_center_m = np.array(
            [float(dome_xy[0]), float(dome_xy[1]), self.board_top_z_m],
            dtype=np.float64,
        )
        self._dome_forward_xy = dir_xy
        self._dome_right_xy = np.array([dir_xy[1], -dir_xy[0]], dtype=np.float64)

        self._kinematic_tree = self._extract_kinematic_tree()
        self._calibration_poses = self._build_calibration_poses()
        self._named_presets = self._build_named_presets()
        self._bootstrap_cache: dict[str, Any] | None = None

    def _extract_kinematic_tree(self) -> dict[str, Any]:
        """Export exact MuJoCo body hierarchy and joint frames for 120 FPS client FK."""
        nodes: list[dict[str, Any]] = []
        for name in LEFT_ARM_BODIES:
            bid = self.arm_body_ids[name]
            parent_id = int(self.model.body_parentid[bid])
            parent_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, parent_id
            ) or "world"
            jnum = int(self.model.body_jntnum[bid])
            joint_index: int | None = None
            joint_name: str | None = None
            joint_axis = [0.0, 0.0, 1.0]
            joint_pos = [0.0, 0.0, 0.0]
            if jnum > 0:
                jid = int(self.model.body_jntadr[bid])
                if jid in self.joint_ids:
                    joint_index = self.joint_ids.index(jid)
                    joint_name = ROBOT_JOINTS[joint_index]
                    joint_axis = [float(v) for v in self.model.jnt_axis[jid]]
                    joint_pos = [float(v) for v in self.model.jnt_pos[jid]]
            nodes.append(
                {
                    "name": name,
                    "parent": parent_name if parent_name in self.arm_body_ids else "world",
                    "pos": [float(v) for v in self.model.body_pos[bid]],
                    "quat_wxyz": [float(v) for v in self.model.body_quat[bid]],
                    "joint_index": joint_index,
                    "joint_name": joint_name,
                    "joint_axis": joint_axis,
                    "joint_pos": joint_pos,
                }
            )
        tip_parent = mujoco.mj_id2name(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            int(self.model.site_bodyid[self.tip_site_id]),
        ) or "left_gripper"
        return {
            "nodes": nodes,
            "tcp_site": {
                "name": "left_gripperframe",
                "parent": tip_parent,
                "pos": [float(v) for v in self.model.site_pos[self.tip_site_id]],
                "quat_wxyz": [float(v) for v in self.model.site_quat[self.tip_site_id]],
            },
        }

    def _validate_joints(
        self, joints_rad: Sequence[float], *, clip: bool = True
    ) -> np.ndarray:
        if isinstance(joints_rad, (str, bytes)) or len(joints_rad) != len(ROBOT_JOINTS):
            raise PendantStudioError(
                f"Expected {len(ROBOT_JOINTS)} joint angles in radians."
            )
        arr = np.asarray(joints_rad, dtype=np.float64)
        if arr.shape != (6,) or not np.all(np.isfinite(arr)):
            raise PendantStudioError("Joint angles must be finite numbers.")
        if clip:
            return np.clip(arr, self.joint_ranges[:, 0], self.joint_ranges[:, 1])
        return arr.copy()

    def _strict_pose(self, values):
        q = self._validate_joints(values, clip=False)
        if np.any(q < self.joint_ranges[:, 0]) or np.any(q > self.joint_ranges[:, 1]):
            raise PendantStudioError("Pose exceeds the follower joint limits.")
        return q

    def _geom_clearances_m(self) -> tuple[float, float, float]:
        """Compute true lowest moving-geom tabletop clearance, jaw clearance, and housing gap."""
        min_all = float("inf")
        min_jaw = float("inf")
        for g in self.route.collision_geoms:
            h = float(self.data.geom_xpos[g, 2])
            if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(self.model.geom_dataid[g])
                first = int(self.model.mesh_vertadr[mid])
                verts = self.model.mesh_vert[first : first + int(self.model.mesh_vertnum[mid])]
                h += float(np.min(verts @ self.data.geom_xmat[g].reshape(3, 3)[2]))
            else:
                h -= float(self.model.geom_rbound[g])
            clear = h - self.table_top_z_m
            min_all = min(min_all, clear)
            if int(self.model.geom_bodyid[g]) in self._jaw_body_ids:
                min_jaw = min(min_jaw, clear)
        housing_gap = float(self.route._housing_gap_m(self.data))
        return min_all, min_jaw, housing_gap

    def _check_sync_route_pose(self, q_rad: np.ndarray) -> tuple[bool, str | None]:
        """Run SyncRoute single-pose observation check (limits + tabletop + contacts + housing)."""
        phys = _sim_rad_to_physical_units(q_rad, self.joint_ranges[-1])
        checker = SyncRoute(self.follower_profile)
        try:
            checker.check_observation(phys)
            return True, None
        except Exception as exc:
            return False, str(exc)

    def _check_sync_route_path(
        self, start_rad: np.ndarray, target_rad: np.ndarray
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        """Run dense SyncRoute path check between start and target joint configurations."""
        start_phys = _sim_rad_to_physical_units(start_rad, self.joint_ranges[-1])
        target_phys = _sim_rad_to_physical_units(target_rad, self.joint_ranges[-1])
        checker = SyncRoute(self.follower_profile)
        try:
            checker.check_observation(start_phys)
            receipt = checker.check(start_phys, target_phys, lambda: None)
            return True, None, receipt
        except Exception as exc:
            return False, str(exc), None

    def _eval_fk_unlocked(
        self, q_rad: np.ndarray, *, run_sync_route: bool = True
    ) -> dict[str, Any]:
        for adr, val in zip(self.qpos_adrs, q_rad, strict=True):
            self.data.qpos[adr] = float(val)
        mujoco.mj_forward(self.model, self.data)

        tcp_xyz = self.data.site_xpos[self.tip_site_id].copy()
        tcp_mat = self.data.site_xmat[self.tip_site_id].reshape(3, 3)
        tcp_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(tcp_quat, tcp_mat.reshape(-1))

        body_poses: dict[str, dict[str, list[float]]] = {}
        for name, bid in self.arm_body_ids.items():
            pos = self.data.xpos[bid]
            quat = self.data.xquat[bid]
            body_poses[name] = {
                "pos": [round(float(v), 6) for v in pos],
                "quat_wxyz": [round(float(v), 6) for v in quat],
            }

        min_clear_m, jaw_clear_m, housing_gap_m = self._geom_clearances_m()
        phys_units = _sim_rad_to_physical_units(q_rad, self.joint_ranges[-1])
        sync_ok, sync_err = (
            self._check_sync_route_pose(q_rad) if run_sync_route else (True, None)
        )
        return {
            "joints_rad": [round(float(v), 6) for v in q_rad],
            "joints_deg": [round(float(math.degrees(v)), 2) for v in q_rad],
            "physical_units": [round(float(v), 2) for v in phys_units],
            "tcp_xyz_m": [round(float(v), 6) for v in tcp_xyz],
            "tcp_xyz_mm": [round(float(v * 1000.0), 2) for v in tcp_xyz],
            "tcp_quat_wxyz": [round(float(v), 6) for v in tcp_quat],
            "jaw_point_axis": [round(float(v), 5) for v in tcp_mat[:, 0]],
            "table_clearance_mm": round(float(min_clear_m * 1000.0), 2),
            "jaw_clearance_mm": round(float(jaw_clear_m * 1000.0), 2),
            "tcp_above_board_mm": round(float((tcp_xyz[2] - self.board_top_z_m) * 1000.0), 2),
            "housing_gap_mm": round(float(housing_gap_m * 1000.0), 2),
            "sync_route_ok": sync_ok,
            "sync_route_error": sync_err,
            "body_poses": body_poses,
        }

    def _solve_ik_unlocked(
        self,
        *,
        seed_joints_rad: np.ndarray,
        target_tcp_xyz_m: np.ndarray,
        wrist_roll_rad: float | None = None,
        gripper_rad: float | None = None,
        approach_axis: np.ndarray | None = None,
        align_weight: float = 0.0,
        look_at_target_m: np.ndarray | None = None,
        max_iters: int = 80,
        damping: float = 0.03,
    ) -> tuple[np.ndarray, float]:
        """Damped-least-squares MuJoCo Jacobian IK over the 4 positioning DOFs."""
        # Keep an inward epsilon inside SyncRoute limits so 6-decimal rounding never trips bounds
        eps = 2e-4
        lo = self.joint_ranges[:, 0] + eps
        hi = self.joint_ranges[:, 1] - eps
        q = np.clip(seed_joints_rad.copy(), lo, hi)
        if wrist_roll_rad is not None:
            q[4] = float(np.clip(wrist_roll_rad, lo[4], hi[4]))
        if gripper_rad is not None:
            q[5] = float(np.clip(gripper_rad, lo[5], hi[5]))

        target = np.asarray(target_tcp_xyz_m, dtype=np.float64).copy()
        # Hard physical floor slightly above the tabletop; SyncRoute checks exact geom clearance
        target[2] = max(target[2], self.table_top_z_m + 0.015)

        axis_des = None
        if approach_axis is not None and align_weight > 0.0:
            a = np.asarray(approach_axis, dtype=np.float64).reshape(3)
            n = float(np.linalg.norm(a))
            if n > 1e-9:
                axis_des = a / n

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        arm_dofs = self.dof_adrs[:4]

        for _ in range(max_iters):
            for adr, val in zip(self.qpos_adrs, q, strict=True):
                self.data.qpos[adr] = float(val)
            mujoco.mj_forward(self.model, self.data)

            cur_pos = self.data.site_xpos[self.tip_site_id]
            pos_err = target - cur_pos
            err_norm = float(np.linalg.norm(pos_err))

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tip_site_id)
            Jp = jacp[:, arm_dofs]  # 3x4

            if axis_des is not None:
                R = self.data.site_xmat[self.tip_site_id].reshape(3, 3)
                e_rot = np.cross(R[:, 0], axis_des)
                Jr = jacr[:, arm_dofs]
                J = np.vstack([Jp, align_weight * Jr])
                e = np.concatenate([pos_err, align_weight * e_rot])
                A = J.T @ J + (damping * damping) * np.eye(len(arm_dofs))
                rhs = J.T @ e
                if err_norm < 1e-4 and float(np.linalg.norm(e_rot)) < 0.025:
                    break
            else:
                A = Jp.T @ Jp + (damping * damping) * np.eye(len(arm_dofs))
                rhs = Jp.T @ pos_err
                if look_at_target_m is not None:
                    q_posture = np.array([q[0], 0.28, -0.32, 0.95], dtype=np.float64)
                    A += 0.0004 * np.eye(len(arm_dofs))
                    rhs += 0.0004 * (q_posture - q[:4])
                if err_norm < 5e-5:
                    break

            dq = np.linalg.solve(A, rhs)
            dq = np.clip(dq, -0.22, 0.22)
            q[:4] = np.clip(q[:4] + dq, lo[:4], hi[:4])

        for adr, val in zip(self.qpos_adrs, q, strict=True):
            self.data.qpos[adr] = float(val)
        mujoco.mj_forward(self.model, self.data)
        final_err_mm = float(
            np.linalg.norm(target - self.data.site_xpos[self.tip_site_id]) * 1000.0
        )
        return q, final_err_mm

    def _build_calibration_poses(self) -> list[dict[str, Any]]:
        poses: list[dict[str, Any]] = []
        for idx, spec in enumerate(CALIBRATION_WAYPOINT_SPECS, start=1):
            az = math.radians(spec.azimuth_deg)
            el = math.radians(spec.elevation_deg)
            horiz = spec.radius_m * math.cos(el)
            offset_xy = (
                -math.cos(az) * horiz * self._dome_forward_xy
                + math.sin(az) * horiz * self._dome_right_xy
            )
            target_xyz = np.array(
                [
                    float(self.dome_center_m[0] + offset_xy[0]),
                    float(self.dome_center_m[1] + offset_xy[1]),
                    float(self.dome_center_m[2] + spec.radius_m * math.sin(el)),
                ],
                dtype=np.float64,
            )
            q_sol, err_mm = self._solve_ik_unlocked(
                seed_joints_rad=self.home_joints_rad,
                target_tcp_xyz_m=target_xyz,
                wrist_roll_rad=spec.wrist_roll_rad,
                gripper_rad=spec.gripper_rad,
                look_at_target_m=self.dome_center_m,
                max_iters=120,
                damping=0.02,
            )
            fk = self._eval_fk_unlocked(q_sol)
            tcp = np.asarray(fk["tcp_xyz_m"], dtype=np.float64)
            dome_vec = tcp - self.dome_center_m
            dome_norm = float(np.linalg.norm(dome_vec))
            dome_dir = (
                dome_vec / dome_norm
                if dome_norm > 1e-6
                else np.array([0.0, 0.0, 1.0])
            )
            poses.append(
                {
                    "id": spec.id,
                    "index": idx,
                    "total": len(CALIBRATION_WAYPOINT_SPECS),
                    "title": spec.title,
                    "detail": spec.detail,
                    "joints_rad": fk["joints_rad"],
                    "joints_deg": fk["joints_deg"],
                    "tcp_xyz_m": fk["tcp_xyz_m"],
                    "tcp_xyz_mm": fk["tcp_xyz_mm"],
                    "tcp_quat_wxyz": fk["tcp_quat_wxyz"],
                    "ik_residual_mm": round(float(err_mm), 2),
                    "table_clearance_mm": fk["table_clearance_mm"],
                    "sync_route_ok": fk["sync_route_ok"],
                    "sync_route_error": fk["sync_route_error"],
                    "dome_direction": [round(float(v), 4) for v in dome_dir],
                }
            )
        return poses

    def _build_named_presets(self) -> list[dict[str, Any]]:
        """Build reachable canonical workcell target presets for quick targeting."""
        presets: list[dict[str, Any]] = []
        home_fk = self._eval_fk_unlocked(self.home_joints_rad)
        presets.append(
            {
                "id": "home",
                "label": "Workcell Home",
                "tcp_xyz_m": home_fk["tcp_xyz_m"],
                "joints_rad": home_fk["joints_rad"],
                "sync_route_ok": home_fk["sync_route_ok"],
            }
        )
        hover_specs = [
            ("board_center", "Board Center (+105 mm)", self.board_center_m + np.array([0.0, 0.0, 0.105])),
            ("square_c2", "Above c2 (+75 mm)", np.asarray(self._board_squares["c2"]) + np.array([0.0, 0.0, 0.075])),
            ("square_c1", "Above c1 (+75 mm)", np.asarray(self._board_squares["c1"]) + np.array([0.0, 0.0, 0.075])),
            ("square_d3", "Above d3 (+75 mm)", np.asarray(self._board_squares["d3"]) + np.array([0.0, 0.0, 0.075])),
            ("square_e4", "Above e4 (+75 mm)", np.asarray(self._board_squares["e4"]) + np.array([0.0, 0.0, 0.075])),
        ]
        for pid, label, xyz in hover_specs:
            q_sol, err_mm = self._solve_ik_unlocked(
                seed_joints_rad=self.home_joints_rad,
                target_tcp_xyz_m=xyz,
                approach_axis=np.array([0.0, 0.0, -1.0]),
                align_weight=0.012,
                max_iters=120,
                damping=0.008,
            )
            fk = self._eval_fk_unlocked(q_sol)
            presets.append(
                {
                    "id": pid,
                    "label": label,
                    "tcp_xyz_m": fk["tcp_xyz_m"],
                    "joints_rad": fk["joints_rad"],
                    "ik_residual_mm": round(float(err_mm), 2),
                    "sync_route_ok": fk["sync_route_ok"],
                }
            )
        return presets

    def bootstrap(self) -> dict[str, Any]:
        with self._lock:
            if self._bootstrap_cache is not None:
                return self._bootstrap_cache
            home_fk = self._eval_fk_unlocked(self.home_joints_rad)
            revision = self.manifest["revision_sha256"]
            joints_meta = [
                {
                    "index": i,
                    "name": name,
                    "label": JOINT_LABELS.get(name, name),
                    "min_rad": float(self.joint_ranges[i, 0]),
                    "max_rad": float(self.joint_ranges[i, 1]),
                    "min_deg": round(float(math.degrees(self.joint_ranges[i, 0])), 1),
                    "max_deg": round(float(math.degrees(self.joint_ranges[i, 1])), 1),
                    "home_rad": home_fk["joints_rad"][i],
                    "home_deg": home_fk["joints_deg"][i],
                }
                for i, name in enumerate(ROBOT_JOINTS)
            ]
            self._bootstrap_cache = {
                "schema_version": PENDANT_BOOTSTRAP_SCHEMA,
                "ok": True,
                "workcell_id": CURRENT_WORKCELL_ID,
                "follower_profile_sha256": self.follower_profile,
                "robot_name": "SO-101 Follower",
                "dof": len(ROBOT_JOINTS),
                "scene_url": (
                    f"/api/scene?layout={CURRENT_TASK_PIECE_LAYOUT}&revision={revision}"
                ),
                "manifest_revision_sha256": revision,
                "arm_bodies": list(LEFT_ARM_BODIES),
                "kinematic_tree": self._kinematic_tree,
                "joints": joints_meta,
                "home": {
                    "joints_rad": home_fk["joints_rad"],
                    "joints_deg": home_fk["joints_deg"],
                    "physical_units": home_fk["physical_units"],
                    "tcp_xyz_m": home_fk["tcp_xyz_m"],
                    "tcp_xyz_mm": home_fk["tcp_xyz_mm"],
                    "tcp_quat_wxyz": home_fk["tcp_quat_wxyz"],
                    "table_clearance_mm": home_fk["table_clearance_mm"],
                    "housing_gap_mm": home_fk["housing_gap_mm"],
                    "sync_route_ok": home_fk["sync_route_ok"],
                },
                "workcell": {
                    "table_top_z_m": round(self.table_top_z_m, 5),
                    "board_top_z_m": round(self.board_top_z_m, 5),
                    "board_center_m": [round(float(v), 5) for v in self.board_center_m],
                    "base_xyz_m": [round(float(v), 5) for v in self.base_xyz_m],
                    "max_reach_m": 0.44,
                    "board_squares": self._board_squares,
                    "presets": self._named_presets,
                },
                "calibration_dome": {
                    "center_m": [round(float(v), 5) for v in self.dome_center_m],
                    "radius_m": self.dome_radius_m,
                    "table_z_m": round(self.board_top_z_m, 5),
                    "board_size_m": 0.135,
                    "forward_xy": [round(float(v), 5) for v in self._dome_forward_xy],
                },
                "calibration_poses": self._calibration_poses,
                "authority": dict(AUTHORITY_LIMITS),
            }
            return self._bootstrap_cache

    def forward_kinematics(self, joints_rad: Sequence[float]) -> dict[str, Any]:
        with self._lock:
            q = self._validate_joints(joints_rad)
            fk = self._eval_fk_unlocked(q)
            return {
                "schema_version": PENDANT_FK_SCHEMA,
                "ok": True,
                **fk,
                "authority": dict(AUTHORITY_LIMITS),
            }

    def _resolve_approach_axis(
        self, approach_mode: str | None, cur_fk: dict[str, Any]
    ) -> tuple[np.ndarray | None, float]:
        mode = (approach_mode or "free").strip().lower()
        if mode == "downward":
            return np.array([0.0, 0.0, -1.0], dtype=np.float64), 0.012
        if mode == "preserve":
            return np.asarray(cur_fk["jaw_point_axis"], dtype=np.float64), 0.008
        return None, 0.0

    def solve_ik(
        self,
        *,
        current_joints_rad: Sequence[float],
        target_tcp_xyz_m: Sequence[float] | None = None,
        delta_xyz_m: Sequence[float] | None = None,
        frame: str = "world",
        approach_mode: str = "free",
        delta_wrist_pitch_rad: float = 0.0,
        delta_wrist_roll_rad: float = 0.0,
        wrist_roll_rad: float | None = None,
        gripper_rad: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            q_seed = self._validate_joints(current_joints_rad)
            cur_fk = self._eval_fk_unlocked(q_seed, run_sync_route=False)
            cur_xyz = np.asarray(cur_fk["tcp_xyz_m"], dtype=np.float64)
            cur_rot = self.data.site_xmat[self.tip_site_id].reshape(3, 3).copy()

            if target_tcp_xyz_m is not None:
                if len(target_tcp_xyz_m) != 3:
                    raise PendantStudioError("target_tcp_xyz_m must have 3 coordinates.")
                target = np.asarray(target_tcp_xyz_m, dtype=np.float64)
            elif delta_xyz_m is not None:
                if len(delta_xyz_m) != 3:
                    raise PendantStudioError("delta_xyz_m must have 3 coordinates.")
                delta = np.asarray(delta_xyz_m, dtype=np.float64)
                if not np.all(np.isfinite(delta)):
                    raise PendantStudioError("delta_xyz_m must contain finite numbers.")
                if str(frame).strip().lower() == "tool":
                    delta = cur_rot @ delta
                target = cur_xyz + delta
            else:
                target = cur_xyz.copy()

            if not np.all(np.isfinite(target)):
                raise PendantStudioError("Target TCP coordinates must be finite.")

            requested_target = target.copy()
            # Keep Cartesian reach within a safe envelope around the left arm base
            base_xyz = self.data.xpos[self.base_body_id].copy()
            rel = target - base_xyz
            dist = float(np.linalg.norm(rel))
            clamped_reach = False
            if dist > 0.44:
                target = base_xyz + rel * (0.44 / dist)
                clamped_reach = True

            next_roll = (
                float(wrist_roll_rad)
                if wrist_roll_rad is not None
                else float(q_seed[4]) + float(delta_wrist_roll_rad)
            )
            next_grip = float(q_seed[5]) if gripper_rad is None else float(gripper_rad)

            approach_axis, align_weight = self._resolve_approach_axis(approach_mode, cur_fk)

            has_pos_move = target_tcp_xyz_m is not None or (
                delta_xyz_m is not None and float(np.linalg.norm(delta_xyz_m)) > 1e-9
            )
            if has_pos_move:
                q_sol, _ = self._solve_ik_unlocked(
                    seed_joints_rad=q_seed,
                    target_tcp_xyz_m=target,
                    wrist_roll_rad=next_roll,
                    gripper_rad=next_grip,
                    approach_axis=approach_axis,
                    align_weight=align_weight,
                    look_at_target_m=None,
                    max_iters=96,
                    damping=0.008,
                )
            else:
                q_sol = q_seed.copy()
                q_sol[3] = float(
                    np.clip(
                        q_sol[3] + float(delta_wrist_pitch_rad),
                        self.joint_ranges[3, 0],
                        self.joint_ranges[3, 1],
                    )
                )
                q_sol[4] = float(
                    np.clip(next_roll, self.joint_ranges[4, 0], self.joint_ranges[4, 1])
                )
                q_sol[5] = float(
                    np.clip(next_grip, self.joint_ranges[5, 0], self.joint_ranges[5, 1])
                )

            if abs(float(delta_wrist_pitch_rad)) > 1e-9 and has_pos_move:
                q_sol[3] = float(
                    np.clip(
                        q_sol[3] + float(delta_wrist_pitch_rad),
                        self.joint_ranges[3, 0],
                        self.joint_ranges[3, 1],
                    )
                )

            fk = self._eval_fk_unlocked(q_sol)
            err_mm = float(
                np.linalg.norm(requested_target - np.asarray(fk["tcp_xyz_m"])) * 1000.0
            ) if has_pos_move else 0.0
            return {
                "schema_version": PENDANT_IK_SCHEMA,
                "ok": True,
                "ik_residual_mm": round(float(err_mm), 2),
                "reach_clamped": clamped_reach,
                "requested_tcp_xyz_m": [round(float(v), 6) for v in requested_target],
                **fk,
                "authority": dict(AUTHORITY_LIMITS),
            }

    def _jacobian(self, q):
        self.data.qpos[self.qpos_adrs] = q
        mujoco.mj_forward(self.model, self.data)
        jp, jr = np.zeros((2, 3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.tip_site_id)
        return jp[:, self.dof_adrs[:4]], jr[:, self.dof_adrs[:4]]

    def posture(self, joints_rad):
        """Local, first-order mobility. This is not a collision certificate."""
        with self._lock:
            q = self._strict_pose(joints_rad)
            j, _ = self._jacobian(q)
            sigma = np.linalg.svd(j, compute_uv=False)[-1]
            margin = np.min(abs(q[:4, None] - self.joint_ranges[:4]))
            inverse = np.linalg.pinv(j, rcond=1e-6)
            # Travel needed for one 8 mm jog in each principal direction.
            travel = np.max(abs(inverse), axis=0) * .008
            speeds = np.deg2rad(14) * .008 / np.maximum(travel, 1e-9)
            return {"sigma_min_m_rad": round(float(sigma), 5),
                    "joint_margin_deg": round(float(np.rad2deg(margin)), 2),
                    "travel_deg_xyz": np.rad2deg(travel).round(2).tolist(),
                    "local_mm_s_xyz": (1000*speeds).round(1).tolist(),
                    "limited": bool(sigma < .035 or margin < .105 or max(travel) > .13)}

    def ready_plan(self, start_joints_rad, speed_percent=75, use_feedforward=False):
        """Rank local staging poses and board hovers. Never issue a command."""
        with self._lock:
            q = self._strict_pose(start_joints_rad)
            current = self.posture(q)
            choices = []
            for preset in self._named_presets:
                desired = np.array(preset["joints_rad"])
                desired[4:] = q[4:]  # No incidental roll or grasp change.
                for fraction in (1, .65, .45, .3):
                    candidate = q + fraction*(desired-q)
                    metrics = self.posture(candidate)
                    gain = metrics["sigma_min_m_rad"] - current["sigma_min_m_rad"]
                    if metrics["limited"] or gain < .005:
                        continue
                    score = gain - .018*np.max(abs(candidate-q))
                    choices.append((score, preset["label"], fraction, candidate))
            for _, label, fraction, candidate in sorted(choices, key=lambda c: -c[0]):
                plan = self.plan_trajectory(start_joints_rad=q, target_joints_rad=candidate,
                                            speed_percent=speed_percent, use_feedforward=use_feedforward)
                if plan["ok"]:
                    return {**plan, "ready_pose": label, "fraction": fraction}
            raise PendantStudioError("No checked approach from this pose. Reposition with supervision.")

    def project_drag(self, *, current_joints_rad, target_tcp_xyz_m=None, delta_xyz_m=None,
                     frame="world", approach_mode="preserve", lower=None, upper=None):
        # A stationary result must also have a valid anchor.
        with self._lock:
            q = self._strict_pose(current_joints_rad)
            self.check_drag_transition(q, q)
            return _project_drag(self, current_joints_rad=q,
                             target_tcp_xyz_m=target_tcp_xyz_m, delta_xyz_m=delta_xyz_m,
                             frame=frame, approach_mode=approach_mode, lower=lower, upper=upper)

    def check_drag_transition(self, start_rad: np.ndarray, target_rad: np.ndarray) -> None:
        """Check a short live-drag segment with the same dense planner as a full move."""
        with self._lock:
            start_phys = _sim_rad_to_physical_units(start_rad, self.joint_ranges[-1])
            target_phys = _sim_rad_to_physical_units(target_rad, self.joint_ranges[-1])
            self.route.check(start_phys, target_phys, lambda: None)

    def plan_trajectory(
        self,
        *,
        start_joints_rad: Sequence[float],
        target_joints_rad: Sequence[float] | None = None,
        target_tcp_xyz_m: Sequence[float] | None = None,
        approach_mode: str = "preserve",
        wrist_roll_rad: float | None = None,
        gripper_rad: float | None = None,
        path_samples: int = 24,
        requested_tcp_xyz_m: Sequence[float] | None = None,
        speed_percent: float = 75,
        use_feedforward: bool = False,
    ) -> dict[str, Any]:
        """Solve target (if Cartesian) and validate the full interpolated path via SyncRoute."""
        with self._lock:
            q_start = self._strict_pose(start_joints_rad)
            if target_tcp_xyz_m is not None and target_joints_rad is not None:
                raise PendantStudioError("Supply only one target representation.")
            ik_residual_mm = 0.0
            reach_clamped = False
            if target_tcp_xyz_m is not None:
                solved = self.solve_ik(
                    current_joints_rad=q_start,
                    target_tcp_xyz_m=target_tcp_xyz_m,
                    approach_mode=approach_mode,
                    wrist_roll_rad=wrist_roll_rad,
                    gripper_rad=gripper_rad,
                )
                q_target = np.asarray(solved["joints_rad"], dtype=np.float64)
                ik_residual_mm = float(solved["ik_residual_mm"])
                reach_clamped = bool(solved["reach_clamped"])
            elif target_joints_rad is not None:
                q_target = self._strict_pose(target_joints_rad)
            else:
                raise PendantStudioError(
                    "plan_trajectory requires target_joints_rad or target_tcp_xyz_m."
                )

            start_phys = _sim_rad_to_physical_units(q_start, self.joint_ranges[-1])
            target_phys = _sim_rad_to_physical_units(q_target, self.joint_ranges[-1])
            compiled = compile_move(start_phys, target_phys, speed_percent)
            rows = compiled["q_des"]
            bounds = np.rad2deg(self.joint_ranges)
            bounds[5] = [0, 100]
            sync_ok, sync_err, receipt = True, None, None
            try:
                # Reset only observation history between independent previews.
                self.route._rest_departure_min_gap_m = None
                receipt = validate_move(compiled, self.route, *bounds.T)
            except ValueError as error:
                sync_ok, sync_err = False, str(error)
            count = min(len(rows), max(4, min(64, int(path_samples))))
            waypoints_xyz_m: list[list[float]] = []
            min_table_clear_m = float("inf")
            min_housing_gap_m = float("inf")
            for idx in np.linspace(0, len(rows)-1, count, dtype=int):
                q_mid = physical_values_to_sim(rows[idx], self.joint_ranges[-1])
                for adr, val in zip(self.qpos_adrs, q_mid, strict=True):
                    self.data.qpos[adr] = float(val)
                mujoco.mj_forward(self.model, self.data)
                tcp = self.data.site_xpos[self.tip_site_id]
                waypoints_xyz_m.append([round(float(v), 5) for v in tcp])
                c_all, _c_jaw, h_gap = self._geom_clearances_m()
                min_table_clear_m = min(min_table_clear_m, c_all)
                min_housing_gap_m = min(min_housing_gap_m, h_gap)

            target_fk = self._eval_fk_unlocked(q_target, run_sync_route=False)
            target_fk["joints_rad"] = q_target.tolist()
            target_fk["sync_route_ok"] = sync_ok
            target_fk["sync_route_error"] = sync_err

            requested = target_tcp_xyz_m if target_tcp_xyz_m is not None else requested_tcp_xyz_m
            if requested is not None:
                xyz = np.asarray(requested, dtype=float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    raise PendantStudioError("Expected three finite requested coordinates.")
                requested = xyz.tolist()
                ik_residual_mm = float(np.linalg.norm(xyz - target_fk["tcp_xyz_m"]) * 1000)
                reach_clamped |= bool(np.linalg.norm(xyz - self.base_xyz_m) > .44)
            reachable = ik_residual_mm <= 6.0 and not reach_clamped
            plan_ok = bool(sync_ok and reachable)
            reason = sync_err
            if reason is None and not reachable:
                reason = (
                    f"Target TCP is outside accurate arm reach (IK residual {ik_residual_mm:.1f} mm)."
                )

            plan_digest = compute_plan_sha256(self.follower_profile, start_phys, target_phys)
            return {
                "schema_version": PENDANT_PLAN_SCHEMA,
                "plan_sha256": plan_digest,
                "motion_sha256": motion_sha256(self.follower_profile, compiled, requested,
                                               speed_percent, use_feedforward),
                "start_joints_rad": q_start.tolist(),
                "posture": self.posture(q_start),
                "target_posture": self.posture(q_target),
                "requested_tcp_xyz_m": requested,
                "accepted_tcp_xyz_m": target_fk["tcp_xyz_m"] if sync_ok else None,
                "trajectory_validated": sync_ok,
                "execution_authorized": False,
                "duration_s": compiled["duration_s"],
                "control_hz": compiled["control_hz"],
                "trajectory_rad": [physical_values_to_sim(row, self.joint_ranges[-1]).tolist()
                                   for row in rows] if sync_ok else [],
                "feedforward_runtime_checks_required": bool(use_feedforward),
                "ok": plan_ok,
                "sync_route_ok": sync_ok,
                "sync_route_error": sync_err,
                "reason": reason,
                "reachable": reachable,
                "reach_clamped": reach_clamped,
                "ik_residual_mm": round(ik_residual_mm, 2),
                "min_table_clearance_mm": round(float(min_table_clear_m * 1000.0), 2),
                "min_housing_gap_mm": round(float(min_housing_gap_m * 1000.0), 2),
                "sync_route_receipt": receipt,
                "waypoints_xyz_m": waypoints_xyz_m,
                "target": target_fk,
                "authority": dict(AUTHORITY_LIMITS),
            }
