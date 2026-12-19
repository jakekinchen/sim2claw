"""Calibrated board-frame SO-101 chess pawn transfer planner, runner, and skill retargeter."""

from __future__ import annotations

import functools
import json
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from sim2claw.current_workcell import build_current_workcell_spec

from .board_calibration import (
    BOARD_FILES,
    BOARD_RANKS,
    VALID_SQUARES,
    BoardCalibration,
    load_board_calibration,
)
from .poses import JOINTS, JointCalibration, joint_limits, load_calibration, named_poses

# Measured workstation geometry (Gyroid physical_workstation_3d_v2.json)
BOARD_THICKNESS_M = 0.024
PAWN_HEIGHT_M = 0.034
PAWN_BASE_DIAMETER_M = 0.0182

# Calibrated pinch-midpoint heights above board top + gripper/posture defaults
IK_PRE_GRASP_Z_M = 0.085
IK_APPROACH_Z_M = 0.048
IK_GRASP_Z_M = 0.0175
IK_LIFT_CARRY_Z_M = 0.105
IK_INSPECT_Z_M = 0.032
IK_PLACE_Z_M = 0.018
IK_RETREAT_Z_M = 0.090
DEFAULT_WRIST_ROLL_DEG = -8.0
OPEN_GRIPPER_PCT = 24.0
CLOSED_GRIPPER_PCT = 0.0
TRAVEL_GRIPPER_PCT = 4.0
ELBOW_FOLDED_THRESHOLD_DEG = 80.0
ELBOW_CLEARANCE_STEP_DEG = 20.0

# Observed-transfer safety & compensation bounds
MIN_HELD_GRIPPER_PCT = 1.5
MAX_IN_HAND_COMP_MM = 16.0
MAX_KINEMATIC_FALLBACK_COMP_MM = 5.0
MAX_SOURCE_OFFSET_MM = 18.0
SAFE_NEIGHBOR_CLEARANCE_MM = 18.0
MIN_NEIGHBOR_COLLISION_MM = 15.0
_LEGACY_BASELINE_PLACE_Z_MM = 15.8

# Guided preclose convergence thresholds and bounds (1.5 mm center tolerance is never relaxed)
GUIDED_PRECLOSE_TOL_MM = 1.5
GUIDED_PRECLOSE_YAW_TOL_DEG = 1.0
GUIDED_PRECLOSE_MAX_STEPS = 5
GUIDED_PRECLOSE_MAX_STEPS_LIMIT = 12
GUIDED_PRECLOSE_STEP_GAIN = 0.6
GUIDED_PRECLOSE_MAX_STEP_MM = 3.5
GUIDED_PRECLOSE_MIN_PROGRESS_MM = 0.25
GUIDED_PRECLOSE_DIVERGENCE_MM = 0.05
GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM = 2.5
GUIDED_PRECLOSE_MAX_BACKLASH_TAKEUP_MM = 3.5
GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM = 5.0
GUIDED_PRECLOSE_BACKLASH_Z_LIFT_MM = 4.0
GUIDED_PRECLOSE_MIN_DIRECT_STEP_MM = 1.8
GUIDED_PRECLOSE_YAW_BACKLASH_TAKEUP_DEG = 1.5
GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM = 20.0
GUIDED_PRECLOSE_SETTLE_S = 0.25
GUIDED_PRECLOSE_MAX_REACQUIRE = 2

_INCONSISTENT_PRECLOSE_REASONS: tuple[str, ...] = (
    "preclose_frame_spread_exceeded",
    "torn_or_invalid_frame",
    "all_wrist_frames_torn",
    "pose_skew_exceeded",
    "wrist_frame_timeout",
    "wrist_preclose_unavailable",
    "low_preclose_match_score",
    "fixed_jaw_not_detected",
    "search_roi_out_of_bounds",
)

PRECISION_TRIM_PHASES: frozenset[str] = frozenset(
    {"pre_grasp_open", "descend_to_grasp", "carry", "lower_to_place"}
)
_ROBOT_POSTURE_PHASES: frozenset[str] = frozenset(
    {"elbow_clearance_lift", "unfold", "park_to_unfold", "unfold_return", "park_rest"}
)


def _pose(vals: tuple[float, float, float, float, float, float]) -> dict[str, float]:
    return {j: float(v) for j, v in zip(JOINTS, vals, strict=True)}


_UNFOLD_POSE = _pose((-10.0, -52.0, 50.0, -15.0, -35.0, TRAVEL_GRIPPER_PCT))
_TRIAL06_PARK_POSE = _pose((-4.615, -98.066, 93.319, -91.077, -68.615, 3.935))

# Legacy reference keyframes from live_trial_06_c1_to_c2 (kept only for comparison/retargeting;
# active transfers always use calibrated board-frame pinch-midpoint IK).
TRIAL06_C1_C2_KEYFRAMES: list[tuple[str, dict[str, float], float]] = [
    ("park_to_unfold", dict(_UNFOLD_POSE), 2.5),
    ("unfold_to_pre_grasp_closed", _pose((-10.659, -20.773, 18.276, 76.783, -15.0, 4.0)), 2.8),
    ("pre_grasp_open", _pose((-11.923, -19.200, 16.141, 83.248, -15.0, 16.0)), 0.8),
    ("descend_to_grasp", _pose((-11.923, -7.574, 24.832, 69.890, -15.0, 16.0)), 1.4),
    ("grasp_close", _pose((-11.092, -3.428, 19.838, 70.759, -15.0, 0.0)), 1.0),
    ("lift_high_w0", _pose((-11.092, -11.028, 11.469, 82.760, -15.0, 0.0)), 1.0),
    ("lift_high_w1", _pose((-11.095, -35.265, 25.392, 74.188, -15.0, 0.0)), 1.4),
    ("carry_to_pre_place_w0", _pose((-12.794, -13.695, 7.298, 70.606, -15.0, 0.0)), 1.4),
    ("carry_to_pre_place_w1", _pose((-12.793, 4.344, -5.263, 79.084, -15.0, 0.0)), 1.2),
    ("lower_to_place", _pose((-12.793, 5.975, 8.966, 63.224, -15.0, 0.0)), 1.4),
    ("release_open", _pose((-13.469, 2.082, 14.824, 61.233, -15.0, 16.0)), 0.9),
    ("retreat_vertical", _pose((-13.469, 0.191, -3.914, 81.862, -15.0, 16.0)), 1.2),
    ("retreat_up", _pose((-13.471, -15.789, 15.067, 66.891, -15.0, 16.0)), 1.0),
    ("retreat_close", _pose((-13.471, -15.789, 15.067, 66.891, -15.0, 4.0)), 0.6),
    ("unfold_return", dict(_UNFOLD_POSE), 2.4),
    ("park_rest", dict(_TRIAL06_PARK_POSE), 2.5),
]

_T06 = {name: pose for name, pose, _ in TRIAL06_C1_C2_KEYFRAMES}

TRIAL06_C2_C1_KEYFRAMES: list[tuple[str, dict[str, float], float]] = [
    ("park_to_unfold", dict(_UNFOLD_POSE), 2.5),
    ("unfold_to_pre_grasp_closed", dict(_T06["retreat_close"]), 2.8),
    ("pre_grasp_open", dict(_T06["retreat_vertical"]), 1.2),
    ("descend_to_grasp", dict(_T06["release_open"]), 1.4),
    ("grasp_close", dict(_T06["lower_to_place"]), 1.0),
    ("lift_high_w0", dict(_T06["carry_to_pre_place_w1"]), 1.2),
    ("lift_high_w1", dict(_T06["carry_to_pre_place_w0"]), 1.4),
    ("carry_to_pre_place_w0", dict(_T06["lift_high_w1"]), 1.4),
    ("carry_to_pre_place_w1", dict(_T06["lift_high_w0"]), 1.2),
    ("lower_to_place", dict(_T06["grasp_close"]), 1.4),
    ("release_open", dict(_T06["descend_to_grasp"]), 0.9),
    ("retreat_vertical", dict(_T06["pre_grasp_open"]), 1.2),
    ("retreat_close", dict(_T06["unfold_to_pre_grasp_closed"]), 0.8),
    ("unfold_return", dict(_UNFOLD_POSE), 2.4),
    ("park_rest", dict(_TRIAL06_PARK_POSE), 2.5),
]

_IK_LOCK = threading.Lock()
_DEFAULT_IK_SEED_RAD = np.array(
    [0.0, 0.20, -0.20, 1.20, math.radians(DEFAULT_WRIST_ROLL_DEG), 0.0],
    dtype=np.float64,
)
_ADAPTIVE_PITCH_FALLBACKS_DEG: tuple[float, ...] = (10.0, 18.0, 26.0)


def _validate_square(square: str) -> str:
    sq = str(square).strip().upper()
    if sq not in VALID_SQUARES:
        raise ValueError(f"Invalid chess square {square!r}; expected A1..H8")
    return sq


@functools.lru_cache(maxsize=1)
def _ik_context() -> dict[str, Any]:
    model = build_current_workcell_spec(include_visual_props=False).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    jids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_{j}")) for j in JOINTS]
    cal_lims = joint_limits(load_calibration())
    lo = model.jnt_range[jids, 0].astype(np.float64).copy()
    hi = model.jnt_range[jids, 1].astype(np.float64).copy()
    for i, j in enumerate(JOINTS[:5]):
        lo[i] = max(lo[i], math.radians(float(cal_lims[j]["min"]))) + 1e-3
        hi[i] = min(hi[i], math.radians(float(cal_lims[j]["max"]))) - 1e-3
    fixed_tip_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip1"))
    moving_tip_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_moving_jaw_sph_tip1"))
    left_base_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_base"))
    jaw_jid = jids[5]
    return {
        "model": model,
        "data": data,
        "jids": jids,
        "qadrs": [int(model.jnt_qposadr[j]) for j in jids],
        "dadrs": [int(model.jnt_dofadr[j]) for j in jids],
        "site_id": int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_gripperframe")),
        "wrist_roll_joint_id": jids[4],
        "jaw_joint_id": jaw_jid,
        "fixed_tip_geom_id": fixed_tip_id,
        "moving_tip_geom_id": moving_tip_id,
        "gripper_jnt_range": (float(model.jnt_range[jaw_jid, 0]), float(model.jnt_range[jaw_jid, 1])),
        "left_base_pos": data.xpos[left_base_id].copy(),
        "lo": lo,
        "hi": hi,
    }


def clear_ik_cache() -> None:
    """Clear the cached MuJoCo IK context."""
    with _IK_LOCK:
        _ik_context.cache_clear()


def _model_pct_to_gripper_rad(model_pct: float, jnt_range: tuple[float, float]) -> float:
    g_lo, g_hi = jnt_range
    frac = max(0.0, min(100.0, float(model_pct))) / 100.0
    return g_lo + frac * (g_hi - g_lo)


def _pinch_midpoint_locked(ctx: dict[str, Any]) -> np.ndarray:
    data = ctx["data"]
    return 0.5 * (data.geom_xpos[ctx["fixed_tip_geom_id"]] + data.geom_xpos[ctx["moving_tip_geom_id"]])


def _align_wrist_roll_to_file_locked(
    ctx: dict[str, Any], q: np.ndarray, file_axis_world: np.ndarray
) -> None:
    model, data = ctx["model"], ctx["data"]
    roll_axis = data.xaxis[ctx["wrist_roll_joint_id"]].copy()
    jaw_axis = data.xaxis[ctx["jaw_joint_id"]].copy()
    j_perp = jaw_axis - float(np.dot(jaw_axis, roll_axis)) * roll_axis
    f_perp = file_axis_world - float(np.dot(file_axis_world, roll_axis)) * roll_axis
    jn = float(np.linalg.norm(j_perp))
    fn = float(np.linalg.norm(f_perp))
    if jn <= 1e-6 or fn <= 1e-6:
        return
    j_perp /= jn
    f_perp /= fn
    sin_a = float(np.dot(roll_axis, np.cross(j_perp, f_perp)))
    cos_a = float(np.dot(j_perp, f_perp))
    droll = math.atan2(sin_a, cos_a)
    q[4] = float(np.clip(q[4] + droll, ctx["lo"][4], ctx["hi"][4]))
    data.qpos[ctx["qadrs"][4]] = q[4]
    mujoco.mj_forward(model, data)


def _axis_des_for_pitch(ctx: dict[str, Any], target: np.ndarray, pitch_deg: float) -> np.ndarray:
    if abs(pitch_deg) <= 1e-9:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    radial = target[:2] - ctx["left_base_pos"][:2]
    rn = float(np.linalg.norm(radial))
    unit = radial / rn if rn > 1e-9 else np.array([0.0, -1.0], dtype=np.float64)
    p_rad = math.radians(float(pitch_deg))
    return np.array([math.sin(p_rad) * unit[0], math.sin(p_rad) * unit[1], -math.cos(p_rad)], dtype=np.float64)


def _run_dls_ik(
    ctx: dict[str, Any],
    target: np.ndarray,
    q_init: np.ndarray,
    *,
    axis_des: np.ndarray,
    file_axis_world: np.ndarray | None = None,
    align_jaw_to_row: bool = True,
    max_iters: int = 60,
) -> tuple[np.ndarray, float]:
    model, data = ctx["model"], ctx["data"]
    qadrs, arm_dofs, site_id = ctx["qadrs"], ctx["dadrs"][:4], ctx["site_id"]
    fixed_tip_id, moving_tip_id = ctx["fixed_tip_geom_id"], ctx["moving_tip_geom_id"]
    lo, hi = ctx["lo"], ctx["hi"]
    q = np.clip(q_init.astype(np.float64).copy(), lo, hi)
    q[5] = float(q_init[5])

    jacp_f = np.zeros((3, model.nv), dtype=np.float64)
    jacp_m = np.zeros((3, model.nv), dtype=np.float64)
    jacp_s = np.zeros((3, model.nv), dtype=np.float64)
    jacr_s = np.zeros((3, model.nv), dtype=np.float64)
    eye3, eye4 = np.eye(3, dtype=np.float64), np.eye(4, dtype=np.float64)

    for _ in range(max_iters):
        for adr, val in zip(qadrs, q, strict=True):
            data.qpos[adr] = float(val)
        mujoco.mj_forward(model, data)

        if align_jaw_to_row and file_axis_world is not None:
            _align_wrist_roll_to_file_locked(ctx, q, file_axis_world)

        pos_err = target - _pinch_midpoint_locked(ctx)
        err = float(np.linalg.norm(pos_err))
        R_s = data.site_xmat[site_id].reshape(3, 3)
        e_rot = np.cross(R_s[:, 0], axis_des)
        if err < 1e-4 and float(np.linalg.norm(e_rot)) < 0.004:
            break

        mujoco.mj_jacGeom(model, data, jacp_f, None, fixed_tip_id)
        mujoco.mj_jacGeom(model, data, jacp_m, None, moving_tip_id)
        mujoco.mj_jacSite(model, data, jacp_s, jacr_s, site_id)
        Jp = 0.5 * (jacp_f[:, arm_dofs] + jacp_m[:, arm_dofs])
        Jr = jacr_s[:, arm_dofs]
        Jp_pinv = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-4 * eye3, eye3)
        q_pos = np.clip(q[:4] + np.clip(Jp_pinv @ pos_err, -0.35, 0.35), lo[:4], hi[:4])
        dq_null = np.clip((eye4 - Jp_pinv @ Jp) @ (0.5 * (Jr.T @ e_rot)), -0.25, 0.25)

        alpha = 1.0
        for i in range(4):
            if dq_null[i] > 1e-9:
                alpha = min(alpha, max(0.0, (hi[i] - q_pos[i]) / dq_null[i]))
            elif dq_null[i] < -1e-9:
                alpha = min(alpha, max(0.0, (lo[i] - q_pos[i]) / dq_null[i]))

        q_next = np.clip(q_pos + alpha * dq_null, lo[:4], hi[:4])
        step = float(np.linalg.norm(q_next - q[:4]))
        q[:4] = q_next
        if err < 1.5e-4 and step < 1.5e-4:
            break

    for adr, val in zip(qadrs, q, strict=True):
        data.qpos[adr] = float(val)
    mujoco.mj_forward(model, data)
    if align_jaw_to_row and file_axis_world is not None:
        _align_wrist_roll_to_file_locked(ctx, q, file_axis_world)
    return q, float(np.linalg.norm(target - _pinch_midpoint_locked(ctx)) * 1000.0)


def _solve_target_locked(
    ctx: dict[str, Any],
    target: np.ndarray,
    board_cal: BoardCalibration,
    *,
    seed_deg: Mapping[str, float] | None = None,
    align_jaw_to_row: bool = True,
    axis_des: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    pinch_rad = _model_pct_to_gripper_rad(
        board_cal.gripper_model["pinch_ref_model_pct"], ctx["gripper_jnt_range"]
    )
    default_seed = _DEFAULT_IK_SEED_RAD.copy()
    default_seed[5] = pinch_rad

    if seed_deg is not None:
        q_seed = np.array(
            [
                math.radians(float(seed_deg.get(j, math.degrees(default_seed[i]))))
                for i, j in enumerate(JOINTS[:5])
            ]
            + [pinch_rad],
            dtype=np.float64,
        )
    else:
        q_seed = default_seed

    file_axis = board_cal.file_axis_world
    primary_axis = axis_des if axis_des is not None else _axis_des_for_pitch(ctx, target, 0.0)
    q_best, best_err = _run_dls_ik(
        ctx,
        target,
        q_seed,
        axis_des=primary_axis,
        file_axis_world=file_axis,
        align_jaw_to_row=align_jaw_to_row,
    )

    if best_err > 2.0 and seed_deg is not None:
        fallback = default_seed.copy()
        fallback[4] = q_seed[4]
        q_alt, err_alt = _run_dls_ik(
            ctx,
            target,
            fallback,
            axis_des=primary_axis,
            file_axis_world=file_axis,
            align_jaw_to_row=align_jaw_to_row,
        )
        if err_alt < best_err:
            q_best, best_err = q_alt, err_alt

    # Adaptive gentle pitch fallback ONLY if vertical reach residual > 2.0 mm (e.g. far ranks 6-8)
    if best_err > 2.0 and axis_des is None:
        for pitch_deg in _ADAPTIVE_PITCH_FALLBACKS_DEG:
            alt_axis = _axis_des_for_pitch(ctx, target, pitch_deg)
            for candidate_seed in (q_seed, default_seed):
                q_alt, err_alt = _run_dls_ik(
                    ctx,
                    target,
                    candidate_seed,
                    axis_des=alt_axis,
                    file_axis_world=file_axis,
                    align_jaw_to_row=align_jaw_to_row,
                )
                if err_alt < best_err:
                    q_best, best_err = q_alt, err_alt
            if best_err <= 2.0:
                break

    return q_best, best_err


def solve_square_ik(
    square: str,
    z_offset_m: float = 0.0,
    seed_deg: Mapping[str, float] | None = None,
    gripper_pct: float = 0.0,
    *,
    df_mm: float = 0.0,
    dr_mm: float = 0.0,
    align_jaw_to_row: bool = True,
    board_cal: BoardCalibration | None = None,
) -> dict[str, float]:
    """Solve coupled 5-DOF pinch-midpoint, row-aligned MuJoCo IK in calibrated board frame."""
    sq = _validate_square(square)
    active_board = board_cal if board_cal is not None else load_board_calibration()
    target = active_board.square_center_world(sq, df_mm=df_mm, dr_mm=dr_mm, z_above_board_m=float(z_offset_m))
    grip = max(0.0, min(100.0, float(gripper_pct)))

    ctx = _ik_context()
    with _IK_LOCK:
        q_sol, _ = _solve_target_locked(
            ctx,
            target,
            active_board,
            seed_deg=seed_deg,
            align_jaw_to_row=align_jaw_to_row,
        )

    return {
        **{j: round(math.degrees(float(q_sol[i])), 3) for i, j in enumerate(JOINTS[:5])},
        "gripper": round(grip, 3),
    }


def _forward_pose_locked(
    ctx: dict[str, Any],
    pose: Mapping[str, float],
    board_cal: BoardCalibration,
    *,
    model_pct: float | None = None,
) -> None:
    if model_pct is None:
        grip_cmd = float(pose.get("gripper", 0.0))
        eff_model_pct = (
            board_cal.gripper_model["pinch_ref_model_pct"]
            if grip_cmd <= 0.5
            else board_cal.cmd_pct_to_model_pct(grip_cmd)
        )
    else:
        eff_model_pct = float(model_pct)
    for i, j in enumerate(JOINTS[:5]):
        ctx["data"].qpos[ctx["qadrs"][i]] = math.radians(float(pose[j]))
    ctx["data"].qpos[ctx["qadrs"][5]] = _model_pct_to_gripper_rad(eff_model_pct, ctx["gripper_jnt_range"])
    mujoco.mj_forward(ctx["model"], ctx["data"])


def square_ik_error_mm(
    square: str,
    pose: Mapping[str, float],
    z_offset_m: float = 0.0,
    *,
    df_mm: float = 0.0,
    dr_mm: float = 0.0,
    board_cal: BoardCalibration | None = None,
) -> float:
    """Return Euclidean error (mm) of closed-jaw pinch midpoint vs calibrated square center + z."""
    sq = _validate_square(square)
    active_board = board_cal if board_cal is not None else load_board_calibration()
    target = active_board.square_center_world(sq, df_mm=df_mm, dr_mm=dr_mm, z_above_board_m=float(z_offset_m))
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(
            ctx,
            pose,
            active_board,
            model_pct=active_board.gripper_model["pinch_ref_model_pct"],
        )
        return float(np.linalg.norm(target - _pinch_midpoint_locked(ctx)) * 1000.0)


def jaw_alignment_error_deg(
    pose: Mapping[str, float],
    *,
    board_cal: BoardCalibration | None = None,
) -> float:
    """Return horizontal angle (deg) between the jaw hinge axis and the board +file (row) axis."""
    active_board = board_cal if board_cal is not None else load_board_calibration()
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(
            ctx,
            pose,
            active_board,
            model_pct=active_board.gripper_model["pinch_ref_model_pct"],
        )
        jaw_xy = ctx["data"].xaxis[ctx["jaw_joint_id"]][:2].copy()
    file_xy = active_board.file_axis_world[:2].copy()
    jn = float(np.linalg.norm(jaw_xy))
    fn = float(np.linalg.norm(file_xy))
    if jn <= 1e-9 or fn <= 1e-9:
        return 0.0
    cos_a = max(-1.0, min(1.0, float(np.dot(jaw_xy / jn, file_xy / fn))))
    return math.degrees(math.acos(cos_a))


def gripper_pitch_tilt_deg(
    pose: Mapping[str, float],
    *,
    board_cal: BoardCalibration | None = None,
) -> float:
    """Return tilt angle (deg) of the gripper approach axis from pure vertical down [0, 0, -1]."""
    active_board = board_cal if board_cal is not None else load_board_calibration()
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(
            ctx,
            pose,
            active_board,
            model_pct=active_board.gripper_model["pinch_ref_model_pct"],
        )
        R_s = ctx["data"].site_xmat[ctx["site_id"]].reshape(3, 3).copy()
    cos_a = max(-1.0, min(1.0, float(np.dot(R_s[:, 0], np.array([0.0, 0.0, -1.0])))))
    return math.degrees(math.acos(cos_a))


def pinch_board_mm(
    pose_deg: Mapping[str, float],
    board_cal: BoardCalibration | None = None,
) -> tuple[float, float, float]:
    """Return closed-jaw pinch midpoint (x_board_mm, y_board_mm, z_pinch_mm) in painted-board-center frame."""
    active_board = board_cal if board_cal is not None else load_board_calibration()
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(
            ctx,
            pose_deg,
            active_board,
            model_pct=active_board.gripper_model["pinch_ref_model_pct"],
        )
        mid = _pinch_midpoint_locked(ctx).copy()
    return active_board.world_to_board_mm(mid, anchor_square="center")


def kinematic_held_pinch_shift_mm(
    pose_deg: Mapping[str, float],
    held_gripper_pct: float,
    board_cal: BoardCalibration | None = None,
) -> tuple[float, float, float]:
    """Return board-frame shift (df_mm, dr_mm, dz_mm) of held pinch midpoint vs nominal pinch_ref_model_pct."""
    active_board = board_cal if board_cal is not None else load_board_calibration()
    ref_mpct = float(active_board.gripper_model["pinch_ref_model_pct"])
    held_mpct = float(active_board.cmd_pct_to_model_pct(float(held_gripper_pct)))
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(ctx, pose_deg, active_board, model_pct=ref_mpct)
        pm_ref = _pinch_midpoint_locked(ctx).copy()
        _forward_pose_locked(ctx, pose_deg, active_board, model_pct=held_mpct)
        pm_held = _pinch_midpoint_locked(ctx).copy()
    delta_w = pm_held - pm_ref
    return (
        float(np.dot(delta_w, active_board.file_axis_world)) * 1000.0,
        float(np.dot(delta_w, active_board.rank_axis_world)) * 1000.0,
        float(delta_w[2]) * 1000.0,
    )


def jaw_tip_clearances_mm(
    pose: Mapping[str, float],
    *,
    board_cal: BoardCalibration | None = None,
    model_pct: float | None = None,
) -> dict[str, float]:
    """Return fixed/moving jaw spherical tip heights (mm) above calibrated board_top_z_m."""
    active_board = board_cal if board_cal is not None else load_board_calibration()
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(ctx, pose, active_board, model_pct=model_pct)
        ft_z = float(ctx["data"].geom_xpos[ctx["fixed_tip_geom_id"], 2])
        mt_z = float(ctx["data"].geom_xpos[ctx["moving_tip_geom_id"], 2])
    ft_mm = (ft_z - active_board.board_top_z_m) * 1000.0
    mt_mm = (mt_z - active_board.board_top_z_m) * 1000.0
    return {
        "fixed_tip_z_mm": round(ft_mm, 3),
        "moving_tip_z_mm": round(mt_mm, 3),
        "min_tip_z_mm": round(min(ft_mm, mt_mm), 3),
    }


def retarget_joint_skill(
    keyframes: Sequence[tuple[str, Mapping[str, float], float]],
    source_cal: BoardCalibration,
    target_cal: BoardCalibration,
    *,
    cal: Mapping[str, JointCalibration] | None = None,
    align_jaw_to_row: bool = True,
) -> list[tuple[str, dict[str, float], float]]:
    """Automatically retarget a joint-space skill from ``source_cal`` to ``target_cal``.

    Preserves board-relative pinch-midpoint coordinates and rotates approach axes with the
    board frame, leaving robot-base posture phases (unfold/park) untouched.
    """
    active_joint_cal = cal if cal is not None else load_calibration()
    limits = joint_limits(active_joint_cal)
    ctx = _ik_context()
    retargeted: list[tuple[str, dict[str, float], float]] = []

    R_src_T = source_cal.R_matrix.T
    R_tgt = target_cal.R_matrix
    R_delta = R_tgt @ R_src_T

    with _IK_LOCK:
        for phase, pose, dur_s in keyframes:
            if phase in _ROBOT_POSTURE_PHASES:
                retargeted.append((phase, _clamp_pose(pose, limits), float(dur_s)))
                continue

            _forward_pose_locked(
                ctx,
                pose,
                source_cal,
                model_pct=source_cal.gripper_model["pinch_ref_model_pct"],
            )
            pm_src = _pinch_midpoint_locked(ctx).copy()
            axis_src = ctx["data"].site_xmat[ctx["site_id"]].reshape(3, 3)[:, 0].copy()

            p_board_m = R_src_T @ (pm_src - source_cal.origin_c2_vec)
            pm_tgt = target_cal.origin_c2_vec + R_tgt @ p_board_m
            axis_tgt = R_delta @ axis_src
            axis_norm = float(np.linalg.norm(axis_tgt))
            if axis_norm > 1e-9:
                axis_tgt /= axis_norm

            q_sol, _ = _solve_target_locked(
                ctx,
                pm_tgt,
                target_cal,
                seed_deg=pose,
                align_jaw_to_row=align_jaw_to_row,
                axis_des=axis_tgt,
            )
            new_pose = {
                **{j: round(math.degrees(float(q_sol[i])), 3) for i, j in enumerate(JOINTS[:5])},
                "gripper": round(float(pose["gripper"]), 3),
            }
            retargeted.append((phase, _clamp_pose(new_pose, limits), float(dur_s)))

    return retargeted


def _clamp_pose(pose: Mapping[str, float], limits: Mapping[str, Mapping[str, float | str]]) -> dict[str, float]:
    return {j: round(max(float(limits[j]["min"]), min(float(limits[j]["max"]), float(pose[j]))), 3) for j in JOINTS}


def _resolve_place_z_m(board_cal: BoardCalibration) -> float:
    raw = board_cal.gripper_model.get("place_z_mm")
    if raw is None or math.isclose(float(raw), _LEGACY_BASELINE_PLACE_Z_MM, abs_tol=1e-6):
        return IK_PLACE_Z_M
    return float(raw) / 1000.0


def _validate_offset_mm(offset_mm: Sequence[float], label: str) -> tuple[float, float]:
    if len(offset_mm) != 2:
        raise ValueError(f"{label} must be a 2-tuple (df_mm, dr_mm), got {offset_mm!r}")
    df, dr = float(offset_mm[0]), float(offset_mm[1])
    if not (math.isfinite(df) and math.isfinite(dr)):
        raise ValueError(f"{label} values must be finite, got {offset_mm!r}")
    return df, dr


def _plan_ik_transfer(
    from_sq: str,
    to_sq: str,
    rest_pose: dict[str, float],
    return_to_park: bool,
    board_cal: BoardCalibration,
    *,
    src_offset_mm: tuple[float, float] = (0.0, 0.0),
    dst_offset_mm: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[str, dict[str, float], float]]:
    open_pct = float(board_cal.gripper_model.get("open_cmd_pct", OPEN_GRIPPER_PCT))
    grasp_z_m = float(board_cal.gripper_model.get("grasp_z_mm", IK_GRASP_Z_M * 1000.0)) / 1000.0
    place_z_m = _resolve_place_z_m(board_cal)
    src_df, src_dr = _validate_offset_mm(src_offset_mm, "src_offset_mm")
    dst_df, dst_dr = _validate_offset_mm(dst_offset_mm, "dst_offset_mm")

    pre_grasp = solve_square_ik(
        from_sq,
        z_offset_m=IK_PRE_GRASP_Z_M,
        gripper_pct=open_pct,
        df_mm=src_df,
        dr_mm=src_dr,
        board_cal=board_cal,
    )
    descend = solve_square_ik(
        from_sq,
        z_offset_m=grasp_z_m,
        seed_deg=pre_grasp,
        gripper_pct=open_pct,
        df_mm=src_df,
        dr_mm=src_dr,
        board_cal=board_cal,
    )
    grasp = {**descend, "gripper": CLOSED_GRIPPER_PCT}
    lift = solve_square_ik(
        from_sq,
        z_offset_m=IK_LIFT_CARRY_Z_M,
        seed_deg=grasp,
        gripper_pct=CLOSED_GRIPPER_PCT,
        df_mm=src_df,
        dr_mm=src_dr,
        board_cal=board_cal,
    )
    carry = solve_square_ik(
        to_sq,
        z_offset_m=IK_LIFT_CARRY_Z_M,
        seed_deg=lift,
        gripper_pct=CLOSED_GRIPPER_PCT,
        df_mm=dst_df,
        dr_mm=dst_dr,
        board_cal=board_cal,
    )
    lower = solve_square_ik(
        to_sq,
        z_offset_m=place_z_m,
        seed_deg=carry,
        gripper_pct=CLOSED_GRIPPER_PCT,
        df_mm=dst_df,
        dr_mm=dst_dr,
        board_cal=board_cal,
    )
    release = {**lower, "gripper": open_pct}
    retreat = solve_square_ik(
        to_sq,
        z_offset_m=IK_RETREAT_Z_M,
        seed_deg=release,
        gripper_pct=open_pct,
        df_mm=dst_df,
        dr_mm=dst_dr,
        board_cal=board_cal,
    )

    segments: list[tuple[str, dict[str, float], float]] = [
        ("unfold", dict(_UNFOLD_POSE), 2.0),
        ("pre_grasp_open", pre_grasp, 2.2),
        ("descend_to_grasp", descend, 1.8),
        ("grasp_close", grasp, 1.1),
        ("lift", lift, 1.5),
        ("carry", carry, 1.8),
        ("lower_to_place", lower, 1.8),
        ("release_open", release, 1.0),
        ("retreat", retreat, 1.3),
        ("unfold_return", dict(_UNFOLD_POSE), 2.0),
    ]
    if return_to_park:
        segments.append(("park_rest", dict(rest_pose), 2.4))
    return segments


def plan_transfer(
    from_sq: str,
    to_sq: str,
    current_pose: Mapping[str, float],
    cal: Mapping[str, JointCalibration] | None = None,
    return_to_park: bool = True,
    speed_scale: float = 1.0,
    *,
    board_cal: BoardCalibration | None = None,
    src_offset_mm: tuple[float, float] = (0.0, 0.0),
    dst_offset_mm: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[str, dict[str, float], float]]:
    """Plan a smooth, limit-clamped calibrated board-frame chess transfer for any square pair."""
    src, dst = _validate_square(from_sq), _validate_square(to_sq)
    if src == dst:
        raise ValueError(f"Source and destination squares must differ ({src!r})")
    scale = float(speed_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"speed_scale must be finite and > 0, got {speed_scale!r}")

    active_cal = cal if cal is not None else load_calibration()
    active_board = board_cal if board_cal is not None else load_board_calibration()
    limits = joint_limits(active_cal)
    rest_pose = named_poses(active_cal)["rest"]
    cur = _clamp_pose({j: float(current_pose.get(j, rest_pose[j])) for j in JOINTS}, limits)

    base = _plan_ik_transfer(
        src,
        dst,
        rest_pose,
        return_to_park,
        active_board,
        src_offset_mm=src_offset_mm,
        dst_offset_mm=dst_offset_mm,
    )

    segments: list[tuple[str, dict[str, float], float]] = []
    start_pose = cur
    if cur["elbow_flex"] > ELBOW_FOLDED_THRESHOLD_DEG:
        cleared = _clamp_pose({**cur, "elbow_flex": cur["elbow_flex"] - ELBOW_CLEARANCE_STEP_DEG}, limits)
        segments.append(("elbow_clearance_lift", cleared, round(max(0.02, 0.9 / scale), 3)))
        start_pose = cleared

    for idx, (phase, pose, dur_s) in enumerate(base):
        clamped = _clamp_pose(pose, limits)
        eff_dur = max(dur_s, max(abs(clamped[j] - start_pose[j]) for j in JOINTS) / 45.0) if idx == 0 else dur_s
        segments.append((phase, clamped, round(max(0.02, eff_dur / scale), 3)))
    return segments


def _extract_pose(state: Any) -> dict[str, float]:
    data = state.to_dict() if hasattr(state, "to_dict") else dict(state)
    for key in ("positions", "user_positions"):
        mapping = data.get(key)
        if isinstance(mapping, Mapping):
            return {j: float(mapping[j]) for j in JOINTS if j in mapping}
    return {j: float(data[j]) for j in JOINTS if j in data}


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    return repr(value)


def _serialize_obs(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(asdict(obj))
    if isinstance(obj, Mapping):
        return _json_safe(dict(obj))
    return {"value": repr(obj)}


def _move_ok(result: Any) -> bool:
    if isinstance(result, Mapping):
        return bool(result.get("ok", True)) and not bool(result.get("aborted", False))
    return True


def _is_estop_active(state: Any) -> bool:
    if hasattr(state, "estop_triggered"):
        return bool(state.estop_triggered)
    if isinstance(state, Mapping):
        return bool(state.get("estop_triggered", False))
    return False


def _is_arm_awake(state: Any) -> bool:
    if hasattr(state, "awake"):
        return bool(state.awake)
    if isinstance(state, Mapping) and "awake" in state:
        return bool(state["awake"])
    return False


def _pose_is_complete(pose: Mapping[str, float]) -> bool:
    return all(j in pose and math.isfinite(float(pose[j])) for j in JOINTS)


def _is_arm_over_board(pose_deg: Mapping[str, float], board_cal: BoardCalibration) -> bool:
    if float(pose_deg.get("elbow_flex", 90.0)) >= 60.0:
        return False
    bx, by, _ = pinch_board_mm(pose_deg, board_cal)
    return (-195.0 <= bx <= 195.0) and (-195.0 <= by <= 195.0)


def _evaluate_neighbor_clearance(
    src_sq: str,
    src_df_mm: float,
    src_dr_mm: float,
    neighbors_mm: Mapping[str, Sequence[float]] | None,
    board_cal: BoardCalibration,
) -> dict[str, Any]:
    """Compute center-to-center lateral/2D clearance from observed source pawn to nearby pawns."""
    if not neighbors_mm:
        return {
            "min_mm": None,
            "same_rank_min_file_mm": None,
            "safe_threshold_mm": SAFE_NEIGHBOR_CLEARANCE_MM,
            "collision_threshold_mm": MIN_NEIGHBOR_COLLISION_MM,
            "safe_margin": True,
            "collision_risk": False,
            "per_square_mm": {},
        }

    src_f_idx = BOARD_FILES.index(src_sq[0])
    src_r_idx = BOARD_RANKS.index(src_sq[1])
    per_sq: dict[str, float] = {}
    same_rank_file_seps: list[float] = []
    all_seps: list[float] = []

    for raw_sq, coords in neighbors_mm.items():
        nb_sq = str(raw_sq).strip().upper()
        if nb_sq not in VALID_SQUARES or nb_sq == src_sq:
            continue
        if not isinstance(coords, Sequence) or len(coords) < 2:
            continue
        nf, nr = float(coords[0]), float(coords[1])
        if not (math.isfinite(nf) and math.isfinite(nr)):
            continue

        nb_f_idx = BOARD_FILES.index(nb_sq[0])
        nb_r_idx = BOARD_RANKS.index(nb_sq[1])
        nb_c_f = (nb_f_idx - 3.5) * board_cal.pitch_file_mm
        nb_c_r = (nb_r_idx - 3.5) * board_cal.pitch_rank_mm
        if math.hypot(nf, nr) > 28.0 and math.hypot(nf - nb_c_f, nr - nb_c_r) < 25.0:
            nb_df, nb_dr = nf - nb_c_f, nr - nb_c_r
        else:
            nb_df, nb_dr = nf, nr

        rel_f = (nb_f_idx - src_f_idx) * board_cal.pitch_file_mm + nb_df
        rel_r = (nb_r_idx - src_r_idx) * board_cal.pitch_rank_mm + nb_dr
        sep_f = abs(rel_f - src_df_mm)
        sep_r = abs(rel_r - src_dr_mm)
        sep_2d = math.hypot(sep_f, sep_r)

        if nb_r_idx == src_r_idx:
            eff_sep = sep_f if sep_r <= 26.0 else sep_2d
            same_rank_file_seps.append(eff_sep)
        else:
            eff_sep = sep_2d

        per_sq[nb_sq] = round(eff_sep, 3)
        all_seps.append(eff_sep)

    if not all_seps:
        return {
            "min_mm": None,
            "same_rank_min_file_mm": None,
            "safe_threshold_mm": SAFE_NEIGHBOR_CLEARANCE_MM,
            "collision_threshold_mm": MIN_NEIGHBOR_COLLISION_MM,
            "safe_margin": True,
            "collision_risk": False,
            "per_square_mm": {},
        }

    min_mm = min(all_seps)
    same_rank_min = min(same_rank_file_seps) if same_rank_file_seps else None
    return {
        "min_mm": round(min_mm, 3),
        "same_rank_min_file_mm": round(same_rank_min, 3) if same_rank_min is not None else None,
        "safe_threshold_mm": SAFE_NEIGHBOR_CLEARANCE_MM,
        "collision_threshold_mm": MIN_NEIGHBOR_COLLISION_MM,
        "safe_margin": bool(min_mm >= SAFE_NEIGHBOR_CLEARANCE_MM),
        "collision_risk": bool(min_mm < MIN_NEIGHBOR_COLLISION_MM),
        "per_square_mm": per_sq,
    }


def _scale_segments(
    raw_segments: Sequence[tuple[str, Mapping[str, float], float]],
    start_pose: Mapping[str, float],
    limits: Mapping[str, Mapping[str, float | str]],
    scale: float,
    *,
    include_elbow_clearance: bool = False,
) -> list[tuple[str, dict[str, float], float]]:
    segments: list[tuple[str, dict[str, float], float]] = []
    cur = _clamp_pose(start_pose, limits)
    if include_elbow_clearance and cur["elbow_flex"] > ELBOW_FOLDED_THRESHOLD_DEG:
        cleared = _clamp_pose({**cur, "elbow_flex": cur["elbow_flex"] - ELBOW_CLEARANCE_STEP_DEG}, limits)
        segments.append(("elbow_clearance_lift", cleared, round(max(0.02, 0.9 / scale), 3)))
        cur = cleared
    for idx, (phase, pose, dur_s) in enumerate(raw_segments):
        clamped = _clamp_pose(pose, limits)
        eff_dur = max(dur_s, max(abs(clamped[j] - cur[j]) for j in JOINTS) / 45.0) if idx == 0 else dur_s
        segments.append((phase, clamped, round(max(0.02, eff_dur / scale), 3)))
    return segments


def _maybe_start_video_recorder(
    record_video: bool,
    ev_dir: Path | None,
    src: str,
    dst: str,
    observer: Any,
    arm: Any,
    *,
    overhead_stream: Any | None = None,
    wrist_stream: Any | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "overhead_handle": None,
        "overhead_path": None,
        "overhead_shared": False,
        "wrist_handle": None,
        "wrist_path": None,
        "wrist_shared": False,
    }
    if not record_video:
        return out
    out_dir = ev_dir if ev_dir is not None else Path(getattr(arm, "telemetry_root", "runs/control"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Overhead recorder: prefer shared stream (no second camera handle), else legacy fallback.
    ov_stream = overhead_stream if overhead_stream is not None else getattr(observer, "_shared_stream", None)
    ov_target = out_dir / (f"overhead_{src}_{dst}.mp4" if (ov_stream is not None or wrist_stream is not None) else f"transfer_{src}_{dst}.mp4")
    try:
        if ov_stream is not None and hasattr(ov_stream, "start_recording"):
            out["overhead_handle"] = ov_stream.start_recording(ov_target, arm=arm)
            out["overhead_path"] = str(ov_target)
            out["overhead_shared"] = True
        elif hasattr(observer, "start_video_recording") and callable(observer.start_video_recording):
            out["overhead_handle"] = observer.start_video_recording(ov_target)
            out["overhead_path"] = str(ov_target)
        else:
            from . import cameras

            if hasattr(cameras, "OverheadVideoRecorder"):
                handle = cameras.OverheadVideoRecorder()
                if handle.start(ov_target):
                    out["overhead_handle"] = handle
                    out["overhead_path"] = str(ov_target)
    except Exception:
        pass

    # 2. Wrist recorder: always consumes the ONE shared wrist stream (same timestamped frames).
    if wrist_stream is not None and hasattr(wrist_stream, "start_recording"):
        wr_target = out_dir / f"wrist_{src}_{dst}.mp4"
        try:
            out["wrist_handle"] = wrist_stream.start_recording(wr_target, arm=arm)
            out["wrist_path"] = str(wr_target)
            out["wrist_shared"] = True
        except Exception:
            pass
    return out


def _stop_video_recorder(handle: Any | None, default_path: str | None) -> tuple[str | None, dict[str, Any] | None]:
    if handle is None:
        return None, None
    try:
        for method in ("stop", "finish", "close"):
            fn = getattr(handle, method, None)
            if callable(fn):
                res = fn()
                if isinstance(res, (str, Path)):
                    return str(res), None
                if isinstance(res, Mapping):
                    vpath = res.get("video_path") or res.get("path")
                    return (str(vpath) if vpath else None), dict(res)
                return (default_path if default_path and Path(default_path).exists() else default_path), None
    except Exception:
        return None, None
    return default_path, None


def _sleep_if_supported(arm: Any, *, soft_ramp_s: float = 1.2) -> None:
    if hasattr(arm, "sleep"):
        arm.sleep(soft_ramp_s=soft_ramp_s)
    elif hasattr(arm, "park"):
        arm.park()


def _safe_retract_to_park(
    arm: Any,
    rest_pose: Mapping[str, float],
    limits: Mapping[str, Mapping[str, float | str]],
    scale: float,
    return_to_park: bool,
    telemetry_paths: list[str],
    *,
    lift_pose: Mapping[str, float] | None = None,
) -> bool:
    cur_state = arm.read_state()
    if _is_estop_active(cur_state) or not _is_arm_awake(cur_state):
        return False
    cur = _extract_pose(cur_state)
    if not _pose_is_complete(cur) or float(cur["elbow_flex"]) > ELBOW_FOLDED_THRESHOLD_DEG:
        return False
    raw_abort: list[tuple[str, Mapping[str, float], float]] = []
    if lift_pose is not None:
        raw_abort.append(("abort_lift", lift_pose, 1.3))
    raw_abort.append(("unfold_return", dict(_UNFOLD_POSE), 2.0))
    if return_to_park:
        raw_abort.append(("park_rest", dict(rest_pose), 2.4))
    segs = _scale_segments(raw_abort, cur, limits, scale, include_elbow_clearance=False)
    res = arm.move_trajectory(segs, record=True, hold_end=True)
    if isinstance(res, Mapping) and res.get("telemetry_path"):
        telemetry_paths.append(str(res["telemetry_path"]))
    ok = _move_ok(res)
    if ok and return_to_park and not _is_estop_active(arm.read_state()):
        _sleep_if_supported(arm, soft_ramp_s=1.2)
    return ok


def pawn_alignment(pose: Mapping[str, float], board: BoardCalibration) -> dict[str, float | bool]:
    """Encoder-based hinge and approach errors in the board frame, before closing."""
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(ctx, pose, board, model_pct=board.gripper_model["pinch_ref_model_pct"])
        hinge = ctx["data"].xaxis[ctx["jaw_joint_id"]].copy()
        approach = ctx["data"].site_xmat[ctx["site_id"]].reshape(3, 3)[:, 0].copy()
    yaw = math.degrees(math.atan2(float(hinge @ board.rank_axis_world), float(hinge @ board.file_axis_world)))
    tilt = math.degrees(math.acos(float(np.clip(-approach @ board.up_axis_world, -1, 1))))
    return {"yaw_deg": yaw, "tilt_deg": tilt, "aligned": abs(yaw) <= 1.0 and tilt <= 2.5}


def align_pose_yaw(
    pose: Mapping[str, float],
    board: BoardCalibration,
    limits: Mapping[str, Mapping[str, float | str]] | None = None,
    *,
    max_iters: int = 3,
) -> dict[str, float]:
    """Refine ``wrist_roll`` so board-frame jaw hinge yaw is aligned to the +file axis."""
    if not _pose_is_complete(pose):
        raise ValueError("Pose must contain finite values for all joints")
    out = {j: float(pose[j]) for j in JOINTS}
    if limits is not None and "wrist_roll" in limits:
        roll_lo = float(limits["wrist_roll"]["min"])
        roll_hi = float(limits["wrist_roll"]["max"])
    else:
        ctx = _ik_context()
        roll_lo = math.degrees(float(ctx["lo"][4]))
        roll_hi = math.degrees(float(ctx["hi"][4]))
    for _ in range(max(1, int(max_iters))):
        yaw = float(pawn_alignment(out, board)["yaw_deg"])
        if not math.isfinite(yaw):
            raise ValueError(f"Non-finite jaw yaw computed: {yaw!r}")
        if abs(yaw) <= 0.02:
            break
        out["wrist_roll"] = round(max(roll_lo, min(roll_hi, out["wrist_roll"] - yaw)), 3)
    return out


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _pinch_rel_square_mm(
    pose_deg: Mapping[str, float],
    square: str,
    board_cal: BoardCalibration,
) -> tuple[float, float, float]:
    bx, by, bz = pinch_board_mm(pose_deg, board_cal)
    sq = _validate_square(square)
    cf = (BOARD_FILES.index(sq[0]) - 3.5) * board_cal.pitch_file_mm
    cr = (BOARD_RANKS.index(sq[1]) - 3.5) * board_cal.pitch_rank_mm
    return bx - cf, by - cr, bz


def _validate_preclose_observation(
    obs: Any,
    *,
    last_frame_seq: int | None = None,
) -> tuple[bool, str]:
    """Validate structure, finiteness, freshness, calibration gates, and sign consistency."""
    if obs is None:
        return False, "missing_observation"
    seq = getattr(obs, "frame_seq", None)
    if seq is not None:
        if isinstance(seq, bool) or not isinstance(seq, (int, np.integer)) or int(seq) < 0:
            return False, "invalid_frame_seq"
        if last_frame_seq is not None and int(seq) <= int(last_frame_seq):
            return False, "stale_frame_seq"
    if not getattr(obs, "ok", False):
        return False, str(getattr(obs, "reason", "") or "observation_not_ok")
    if not getattr(obs, "pawn_detected", False):
        return True, "pawn_missing"
    df_raw = getattr(obs, "df_err_mm", None)
    dr_raw = getattr(obs, "dr_err_mm", None)
    if not (_is_finite_number(df_raw) and _is_finite_number(dr_raw)):
        return False, "non_finite_error"
    df_err = float(df_raw)
    dr_err = float(dr_raw)
    app_df_raw = getattr(obs, "applied_df_mm", 0.0)
    app_dr_raw = getattr(obs, "applied_dr_mm", 0.0)
    if app_df_raw is not None and not _is_finite_number(app_df_raw):
        return False, "non_finite_correction"
    if app_dr_raw is not None and not _is_finite_number(app_dr_raw):
        return False, "non_finite_correction"
    unc_raw = getattr(obs, "uncertainty_mm", None)
    if unc_raw is not None and (not _is_finite_number(unc_raw) or float(unc_raw) < 0.0):
        return False, "invalid_uncertainty"
    if getattr(obs, "occluded", False):
        return False, "occluded_observation"
    if getattr(obs, "clamped", False) or "_gate:" in str(getattr(obs, "reason", "")):
        return False, "outside_calibration"
    app_df = float(app_df_raw) if app_df_raw is not None else 0.0
    app_dr = float(app_dr_raw) if app_dr_raw is not None else 0.0
    if abs(app_df) > 0.05 and abs(df_err) > 0.05 and (app_df * (-df_err)) < 0.0:
        return False, "contradictory_correction_sign"
    if abs(app_dr) > 0.05 and abs(dr_err) > 0.05 and (app_dr * (-dr_err)) < 0.0:
        return False, "contradictory_correction_sign"
    return True, "valid"


def _is_inconsistent_preclose_obs(
    obs: Any,
    *,
    last_frame_seq: int | None = None,
) -> tuple[bool, str]:
    """Return (True, reason) if a preclose observation warrants fresh frame reacquisition."""
    if obs is None:
        return False, "missing_observation"
    seq = getattr(obs, "frame_seq", None)
    if (
        seq is not None
        and not isinstance(seq, bool)
        and isinstance(seq, (int, np.integer))
        and last_frame_seq is not None
        and int(seq) <= int(last_frame_seq)
    ):
        return True, "stale_frame_seq"
    if getattr(obs, "ok", False):
        return False, ""
    reason = str(getattr(obs, "reason", "") or "")
    if getattr(obs, "occluded", False):
        return True, reason or "occluded"
    for prefix in _INCONSISTENT_PRECLOSE_REASONS:
        if reason == prefix or reason.startswith(f"{prefix}:"):
            return True, reason
    return False, reason


def _verified_center(obs: Any) -> bool:
    if obs is None:
        return False
    df_raw = getattr(obs, "df_err_mm", None)
    dr_raw = getattr(obs, "dr_err_mm", None)
    if not (_is_finite_number(df_raw) and _is_finite_number(dr_raw)):
        return False
    return bool(
        getattr(obs, "ok", False)
        and getattr(obs, "pawn_detected", False)
        and not getattr(obs, "occluded", False)
        and not getattr(obs, "clamped", False)
        and "_gate:" not in str(getattr(obs, "reason", ""))
        and math.hypot(float(df_raw), float(dr_raw)) <= GUIDED_PRECLOSE_TOL_MM
    )


def run_observed_transfer(
    arm: Any,
    from_sq: str = "C1",
    to_sq: str = "C2",
    *,
    observer: Any | None = None,
    wrist_observer: Any | None = None,
    wrist_stream: Any | None = None,
    overhead_stream: Any | None = None,
    use_wrist: bool | None = None,
    board_cal: BoardCalibration | None = None,
    return_to_park: bool = True,
    speed_scale: float = 1.0,
    compensate_in_hand: bool = True,
    shadow_release_xy: bool = False,
    kinematic_gripper_fallback: bool = False,
    max_reacquire_attempts: int = 3,
    max_preclose_steps: int = GUIDED_PRECLOSE_MAX_STEPS,
    evidence_dir: Path | str | None = None,
    record_video: bool = False,
) -> dict[str, Any]:
    """Fail-closed observed-position transfer with optional wrist closed-loop alignment & offset."""
    src, dst = _validate_square(from_sq), _validate_square(to_sq)
    if src == dst:
        raise ValueError(f"Source and destination squares must differ ({src!r})")
    scale = float(speed_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"speed_scale must be finite and > 0, got {speed_scale!r}")
    if isinstance(max_reacquire_attempts, bool) or not isinstance(max_reacquire_attempts, int) or max_reacquire_attempts < 1:
        raise ValueError(f"max_reacquire_attempts must be an int >= 1, got {max_reacquire_attempts!r}")
    if (
        isinstance(max_preclose_steps, bool)
        or not isinstance(max_preclose_steps, int)
        or max_preclose_steps < 1
        or max_preclose_steps > GUIDED_PRECLOSE_MAX_STEPS_LIMIT
    ):
        raise ValueError(
            f"max_preclose_steps must be an int in [1, {GUIDED_PRECLOSE_MAX_STEPS_LIMIT}], got {max_preclose_steps!r}"
        )
    attempts_limit = int(max_reacquire_attempts)

    active_board = board_cal if board_cal is not None else load_board_calibration()
    cal = getattr(arm, "cal", None) or getattr(arm, "calibration", None) or load_calibration()
    limits = joint_limits(cal)
    rest_pose = named_poses(cal)["rest"]
    ev_dir = Path(evidence_dir) if evidence_dir is not None else None
    if ev_dir is not None:
        ev_dir.mkdir(parents=True, exist_ok=True)

    if observer is None:
        from .board_observer import GyroidBoardObserver

        observer = GyroidBoardObserver(board_cal=active_board, shared_stream=overhead_stream)

    eff_wrist_stream = wrist_stream if wrist_stream is not None else getattr(wrist_observer, "stream", None)
    wrist_active = (
        bool(use_wrist)
        if use_wrist is not None
        else (wrist_observer is not None or eff_wrist_stream is not None)
    )
    if wrist_active and wrist_observer is None:
        from .wrist_observer import WristObserver

        wrist_observer = WristObserver(stream=eff_wrist_stream)

    # A requested wrist-guided pickup requires a verified center. The
    # overhead-only path and optional observer diagnostics remain independent.
    guided = use_wrist is True
    if not isinstance(shadow_release_xy, bool) or (shadow_release_xy and not (guided and compensate_in_hand)):
        raise ValueError("shadow_release_xy requires a guided transfer with in-hand measurement")
    # The staged wooden-pawn pickup held at 6.7% with a 6% command.
    # Driving through that contact to 1% expelled the pawn sideways.
    grip_goal = 6.0 if guided else CLOSED_GRIPPER_PCT
    wrist_recheck = None
    pickup_alignment = {}
    placement_alignment: dict[str, Any] = {}
    t_start = time.monotonic()
    telemetry_paths: list[str] = []
    src_obs: Any | None = None
    dst_obs: Any | None = None
    wrist_align_obs: Any | None = None
    wrist_grasp_obs: Any | None = None
    wrist_in_hand_obs: Any | None = None
    in_hand_obs: Any | None = None
    post_verify: Any | None = None
    held_gripper_pct: float | None = None
    neighbor_clearance: dict[str, Any] = _evaluate_neighbor_clearance(src, 0.0, 0.0, None, active_board)
    comp_df_mm = 0.0
    comp_dr_mm = 0.0
    place_z_adjust_mm = 0.0
    grip_conflict = False
    compensation_applied = False
    compensation_clamped = False
    compensation_source = "wrist" if wrist_active else "overhead"
    compensation_reason = "disabled" if not compensate_in_hand else "not_measured"
    kin_df_mm = 0.0
    kin_dr_mm = 0.0
    kin_applied = False
    kin_clamped = False
    woke_for_clear = False
    arm_state_known = False
    grasp_state = "empty"
    safe_retract_lift_pose: dict[str, float] | None = None

    rec_handles = _maybe_start_video_recorder(
        record_video,
        ev_dir,
        src,
        dst,
        observer,
        arm,
        overhead_stream=overhead_stream,
        wrist_stream=eff_wrist_stream,
    )
    video_stopped = False
    resolved_ov_video: str | None = None
    resolved_ov_meta: dict[str, Any] | None = None
    resolved_wr_video: str | None = None
    resolved_wr_meta: dict[str, Any] | None = None

    def _stop_video_once() -> None:
        nonlocal video_stopped, resolved_ov_video, resolved_ov_meta, resolved_wr_video, resolved_wr_meta
        if not video_stopped:
            video_stopped = True
            resolved_ov_video, resolved_ov_meta = _stop_video_recorder(
                rec_handles["overhead_handle"], rec_handles["overhead_path"]
            )
            resolved_wr_video, resolved_wr_meta = _stop_video_recorder(
                rec_handles["wrist_handle"], rec_handles["wrist_path"]
            )

    def _finalize(
        *,
        ok: bool,
        aborted: bool,
        stage: str,
        error: str | None = None,
    ) -> dict[str, Any]:
        _stop_video_once()
        try:
            final_state = arm.read_state()
        except Exception:
            final_state = None
        wr_cal = getattr(wrist_observer, "calibration", None) if wrist_observer is not None else None
        receipt: dict[str, Any] = {
            "ok": bool(ok),
            "aborted": bool(aborted),
            "stage": stage,
            "error": error,
            "planner": "observed_board_ik_wrist" if wrist_active else "observed_board_ik",
            "from_sq": src,
            "to_sq": dst,
            "calibration_id": active_board.calibration_id,
            "wrist_calibration_id": getattr(wr_cal, "calibration_id", None) if wr_cal is not None else None,
            "use_wrist": bool(wrist_active),
            "source_observation": _serialize_obs(src_obs),
            "destination_observation": _serialize_obs(dst_obs),
            "neighbor_clearance_mm": neighbor_clearance.get("min_mm"),
            "neighbor_clearance": _json_safe(neighbor_clearance),
            "wrist_alignment": _serialize_obs(wrist_align_obs),
            "wrist_alignment_recheck": _serialize_obs(wrist_recheck),
            "pickup_alignment": _json_safe(pickup_alignment),
            "placement_alignment": placement_alignment,
            "grip_goal_pct": grip_goal,
            "wrist_grasp_verify": _serialize_obs(wrist_grasp_obs),
            "wrist_in_hand": _serialize_obs(wrist_in_hand_obs),
            "in_hand_measurement": _serialize_obs(in_hand_obs),
            "release_compensation_mm": {
                "df_mm": round(comp_df_mm, 3),
                "dr_mm": round(comp_dr_mm, 3),
                "place_z_adjust_mm": round(place_z_adjust_mm, 3),
                "applied": bool(compensation_applied),
                "clamped": bool(compensation_clamped),
                "enabled": bool(compensate_in_hand),
                "source": compensation_source,
                "reason": compensation_reason,
                "xy_withheld_grip_conflict": grip_conflict,
                "shadow_release_xy": shadow_release_xy,
            },
            "kinematic_gripper_centering_mm": {
                "df_mm": round(kin_df_mm, 3),
                "dr_mm": round(kin_dr_mm, 3),
                "applied": bool(kin_applied),
                "clamped": bool(kin_clamped),
                "enabled": bool(kinematic_gripper_fallback),
            },
            "post_release_verification": _json_safe(post_verify) if post_verify is not None else None,
            "held_gripper_pct": round(held_gripper_pct, 3) if held_gripper_pct is not None else None,
            "telemetry_paths": list(telemetry_paths),
            "telemetry_path": telemetry_paths[-1] if telemetry_paths else None,
            "video_path": resolved_ov_video,
            "overhead_video_path": resolved_ov_video,
            "overhead_frames_path": resolved_ov_meta.get("frames_path") if isinstance(resolved_ov_meta, Mapping) else None,
            "overhead_recording": _json_safe(resolved_ov_meta) if resolved_ov_meta is not None else None,
            "wrist_video_path": resolved_wr_video,
            "wrist_frames_path": resolved_wr_meta.get("frames_path") if isinstance(resolved_wr_meta, Mapping) else None,
            "wrist_recording": _json_safe(resolved_wr_meta) if resolved_wr_meta is not None else None,
            "duration_s": round(time.monotonic() - t_start, 3),
            "state": final_state.to_dict() if hasattr(final_state, "to_dict") else _json_safe(final_state),
        }
        if ev_dir is not None:
            receipt_path = ev_dir / "trial_receipt.json"
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    try:
        # Stage 0: Ensure arm is clear of the board before observing (no motion if already parked/clear).
        cur_state = arm.read_state()
        cur_pose = _extract_pose(cur_state)
        if _is_arm_over_board(cur_pose, active_board):
            woke_for_clear = True
            arm_state_known = False
            safe_retract_lift_pose = None
            arm.wake(reset_estop=False)
            clear_segs = _scale_segments(
                [("unfold_clear", dict(_UNFOLD_POSE), 1.6), ("park_clear", dict(rest_pose), 2.0)],
                cur_pose,
                limits,
                scale,
                include_elbow_clearance=False,
            )
            clear_res = arm.move_trajectory(clear_segs, record=True, hold_end=True)
            if isinstance(clear_res, Mapping) and clear_res.get("telemetry_path"):
                telemetry_paths.append(str(clear_res["telemetry_path"]))
            if not _move_ok(clear_res):
                return _finalize(ok=False, aborted=True, stage="clear_board", error="aborted_during_clear")
            cur_pose = _extract_pose(arm.read_state())
            arm_state_known = True
            grasp_state = "empty"

        def _abort_pre_grasp(stage: str, error: str) -> dict[str, Any]:
            if woke_for_clear and return_to_park and not _is_estop_active(arm.read_state()):
                _sleep_if_supported(arm, soft_ramp_s=1.2)
            return _finalize(ok=False, aborted=True, stage=stage, error=error)

        # Stage 0b: Clear-board observation & fail-closed validation (NEVER energize arm on failure).
        ref = observer.capture_reference(save_dir=ev_dir)
        src_obs, dst_obs = observer.observe_pawn_for_transfer(
            src,
            dst,
            max_attempts=attempts_limit,
            save_dir=ev_dir,
        )

        if (
            not getattr(src_obs, "ok", False)
            or getattr(src_obs, "status", None) != "occupied"
            or getattr(src_obs, "df_mm", None) is None
            or getattr(src_obs, "dr_mm", None) is None
        ):
            err = str(getattr(src_obs, "reason", "") or f"source_{getattr(src_obs, 'status', 'error')}")
            return _abort_pre_grasp("observe_source", err)

        src_df = float(src_obs.df_mm)
        src_dr = float(src_obs.dr_mm)
        if not (math.isfinite(src_df) and math.isfinite(src_dr)) or math.hypot(src_df, src_dr) > MAX_SOURCE_OFFSET_MM:
            return _abort_pre_grasp("observe_source", "source_offset_out_of_bounds")

        dst_status = getattr(dst_obs, "status", None)
        if dst_status == "occupied":
            return _abort_pre_grasp("observe_destination", "destination_occupied")
        if dst_status in {"ambiguous", "occluded", "error"}:
            err = str(getattr(dst_obs, "reason", "") or f"destination_{dst_status}")
            return _abort_pre_grasp("observe_destination", err)

        if dst_status != "empty" or not getattr(dst_obs, "ok", False):
            return _abort_pre_grasp("observe_destination", "destination_unconfirmed")
        bystanders = {
            sq: coords
            for obs in (src_obs, dst_obs)
            for sq, coords in (getattr(obs, "neighbors_mm", None) or {}).items()
            if sq not in {src, dst}
        }
        if guided and _evaluate_neighbor_clearance(dst, 0, 0, bystanders, active_board)["collision_risk"]:
            return _abort_pre_grasp("neighbor_clearance", "destination_neighbor_collision_risk")

        neighbor_clearance = _evaluate_neighbor_clearance(
            src,
            src_df,
            src_dr,
            getattr(src_obs, "neighbors_mm", None),
            active_board,
        )
        if neighbor_clearance["collision_risk"]:
            return _abort_pre_grasp("neighbor_clearance", "neighbor_clearance_collision_risk")

        # Stage 1: Grasp from observed pawn center, with optional wrist pre-close alignment check.
        open_pct = float(active_board.gripper_model.get("open_cmd_pct", OPEN_GRIPPER_PCT))
        grasp_z_m = float(active_board.gripper_model.get("grasp_z_mm", IK_GRASP_Z_M * 1000.0)) / 1000.0
        if guided:
            grasp_z_m = max(0.0185, grasp_z_m)
        place_z_m = _resolve_place_z_m(active_board)
        settle_s = max(0.001, 0.14 / scale)

        eff_src_df = src_df
        eff_src_dr = src_dr

        pre_grasp = solve_square_ik(
            src,
            z_offset_m=IK_PRE_GRASP_Z_M,
            gripper_pct=open_pct,
            df_mm=eff_src_df,
            dr_mm=eff_src_dr,
            board_cal=active_board,
        )
        # With the current 40 ± 9 mm wrist calibration, a 52 mm
        # reacquisition can never be verified. Leave room for a 2 mm lift.
        approach_z_m = 0.046 if guided else IK_APPROACH_Z_M
        descend_approach = solve_square_ik(
            src,
            z_offset_m=approach_z_m,
            seed_deg=pre_grasp,
            gripper_pct=open_pct,
            df_mm=eff_src_df,
            dr_mm=eff_src_dr,
            board_cal=active_board,
        )
        if guided:
            descend_approach = align_pose_yaw(descend_approach, active_board, limits)

        if wrist_active and wrist_observer is not None:
            def abort_open(reason: str) -> dict[str, Any]:
                nonlocal arm_state_known, safe_retract_lift_pose
                arm_state_known = False
                safe_retract_lift_pose = None
                lift_pose = solve_square_ik(
                    src,
                    z_offset_m=IK_PRE_GRASP_Z_M,
                    seed_deg=descend_approach,
                    gripper_pct=open_pct,
                    df_mm=eff_src_df,
                    dr_mm=eff_src_dr,
                    board_cal=active_board,
                )
                retreat_ok = _safe_retract_to_park(
                    arm, rest_pose, limits, scale, return_to_park, telemetry_paths, lift_pose=lift_pose
                )
                pickup_alignment["safe_retreat_ok"] = bool(retreat_ok)
                return _finalize(ok=False, aborted=True, stage="wrist_preclose_align", error=reason)

            # Stage 1a: Move to pre-close working height, verify/refine jaw alignment via wrist camera.
            approach_segments = _scale_segments(
                [
                    ("unfold", dict(_UNFOLD_POSE), 2.0),
                    ("pre_grasp_open", pre_grasp, 2.2),
                    ("descend_approach", descend_approach, 1.0),
                ],
                cur_pose,
                limits,
                scale,
                include_elbow_clearance=True,
            )
            woke_for_clear = False
            arm_state_known = False
            safe_retract_lift_pose = None
            arm.wake(reset_estop=False)
            approach_res = arm.move_trajectory(
                approach_segments,
                record=True,
                hold_end=True,
                trim_phases={"pre_grasp_open", "descend_approach"},
                trim_settle_s=settle_s,
            )
            if isinstance(approach_res, Mapping) and approach_res.get("telemetry_path"):
                telemetry_paths.append(str(approach_res["telemetry_path"]))
            if not _move_ok(approach_res) or _is_estop_active(arm.read_state()):
                return _finalize(ok=False, aborted=True, stage="stage1a_approach", error="aborted_during_approach")
            arm_state_known = True
            grasp_state = "empty"
            safe_retract_lift_pose = pre_grasp

            if guided:
                guided_settle_s = max(0.001, GUIDED_PRECLOSE_SETTLE_S / scale)
                max_reacq = min(GUIDED_PRECLOSE_MAX_REACQUIRE, attempts_limit)
                total_reacquire_count = 0

                def _acquire_fresh_preclose(
                    *,
                    last_seq: int | None,
                    allow_z_reacquire: bool,
                ) -> tuple[Any, dict[str, Any], bool]:
                    nonlocal arm_state_known, total_reacquire_count, descend_approach
                    reacq_meta: dict[str, Any] = {
                        "attempted": False,
                        "attempts": 0,
                        "succeeded": False,
                        "reasons": [],
                        "used_z_lift": False,
                    }
                    time.sleep(guided_settle_s)
                    if _is_estop_active(arm.read_state()):
                        return None, reacq_meta, True
                    obs = wrist_observer.check_preclose_alignment(
                        arm,
                        board_cal=active_board,
                        after_mono=time.monotonic(),
                        max_attempts=attempts_limit,
                        save_dir=ev_dir,
                    )
                    if _is_estop_active(arm.read_state()):
                        return obs, reacq_meta, True

                    reacq_idx = 0
                    while reacq_idx < max_reacq:
                        inconsistent, inc_reason = _is_inconsistent_preclose_obs(obs, last_frame_seq=last_seq)
                        if not inconsistent:
                            break
                        reacq_idx += 1
                        total_reacquire_count += 1
                        reacq_meta["attempted"] = True
                        reacq_meta["attempts"] = reacq_idx
                        reacq_meta["reasons"].append(inc_reason or "inconsistent_frame")

                        if (
                            reacq_idx >= 2
                            and allow_z_reacquire
                            and getattr(obs, "occluded", False)
                            and attempts_limit > 1
                        ):
                            reacq_pose = align_pose_yaw(
                                solve_square_ik(
                                    src,
                                    z_offset_m=IK_APPROACH_Z_M,
                                    seed_deg=descend_approach,
                                    gripper_pct=open_pct,
                                    df_mm=eff_src_df,
                                    dr_mm=eff_src_dr,
                                    board_cal=active_board,
                                ),
                                active_board,
                                limits,
                            )
                            if (
                                jaw_tip_clearances_mm(reacq_pose, board_cal=active_board)["min_tip_z_mm"]
                                >= GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM
                            ):
                                reacq_segs = _scale_segments(
                                    [("wrist_preclose_reacquire", reacq_pose, 0.65)],
                                    _extract_pose(arm.read_state()),
                                    limits,
                                    scale,
                                    include_elbow_clearance=False,
                                )
                                arm_state_known = False
                                r_res = arm.move_trajectory(
                                    reacq_segs,
                                    record=True,
                                    hold_end=True,
                                    trim_phases={"wrist_preclose_reacquire"},
                                    trim_settle_s=settle_s,
                                )
                                if isinstance(r_res, Mapping) and r_res.get("telemetry_path"):
                                    telemetry_paths.append(str(r_res["telemetry_path"]))
                                if not _move_ok(r_res) or _is_estop_active(arm.read_state()):
                                    return obs, reacq_meta, True
                                arm_state_known = True
                                descend_approach = reacq_pose
                                reacq_meta["used_z_lift"] = True

                        time.sleep(guided_settle_s)
                        if _is_estop_active(arm.read_state()):
                            return obs, reacq_meta, True
                        obs = wrist_observer.check_preclose_alignment(
                            arm,
                            board_cal=active_board,
                            after_mono=time.monotonic(),
                            max_attempts=max(attempts_limit, 4),
                            save_dir=ev_dir,
                        )
                        if _is_estop_active(arm.read_state()):
                            return obs, reacq_meta, True
                        if getattr(obs, "ok", False) and hasattr(obs, "reacquired"):
                            obs.reacquired = True

                    if reacq_meta["attempted"]:
                        inc_after, _ = _is_inconsistent_preclose_obs(obs, last_frame_seq=last_seq)
                        reacq_meta["succeeded"] = bool(getattr(obs, "ok", False) and not inc_after)
                    return obs, reacq_meta, False

                init_pose = _extract_pose(arm.read_state())
                if not _pose_is_complete(init_pose):
                    pickup_alignment["stop_reason"] = "invalid_arm_state"
                    return abort_open("invalid_wrist_alignment_observation")

                p_unfold = pinch_board_mm(_UNFOLD_POSE, active_board)
                p_arr = pinch_board_mm(init_pose, active_board)
                approach_sign_f = 1.0 if (p_arr[0] - p_unfold[0]) >= 0.0 else -1.0
                approach_sign_r = 1.0 if (p_arr[1] - p_unfold[1]) >= 0.0 else -1.0
                approach_sign_yaw = 1.0 if (init_pose["wrist_roll"] - _UNFOLD_POSE["wrist_roll"]) >= 0.0 else -1.0

                yaw_cur = pawn_alignment(init_pose, active_board)
                obs_cur, init_reacq, interrupted = _acquire_fresh_preclose(last_seq=None, allow_z_reacquire=True)
                wrist_align_obs = obs_cur
                pickup_alignment.update(
                    {
                        "tolerance_mm": GUIDED_PRECLOSE_TOL_MM,
                        "yaw_tolerance_deg": GUIDED_PRECLOSE_YAW_TOL_DEG,
                        "max_steps": max_preclose_steps,
                        "approach_signs": {
                            "file": int(approach_sign_f),
                            "rank": int(approach_sign_r),
                            "yaw": int(approach_sign_yaw),
                        },
                        "initial_yaw_deg": round(float(yaw_cur["yaw_deg"]), 3),
                        "initial_reacquire": init_reacq,
                        "steps": [],
                        "steps_executed": 0,
                        "reacquire_count": total_reacquire_count,
                        "converged": False,
                    }
                )
                if interrupted:
                    pickup_alignment["stop_reason"] = "interrupted"
                    return _finalize(
                        ok=False, aborted=True, stage="stage1a_preclose_reacquire", error="aborted_during_reacquire"
                    )
                if obs_cur is None:
                    pickup_alignment["stop_reason"] = "invalid_observation:missing_observation"
                    return abort_open("invalid_wrist_alignment_observation")
                if not getattr(obs_cur, "ok", False):
                    pickup_alignment["stop_reason"] = "initial_unverified"
                    return abort_open("unconfirmed_wrist_alignment")

                v_ok, v_reason = _validate_preclose_observation(obs_cur, last_frame_seq=None)
                if v_reason == "pawn_missing":
                    pickup_alignment["stop_reason"] = "pawn_missing"
                    return abort_open("preclose_pawn_missing")
                if v_reason == "outside_calibration":
                    pickup_alignment["stop_reason"] = "outside_calibration"
                    return abort_open("wrist_observation_outside_calibration")
                if not v_ok:
                    pickup_alignment["stop_reason"] = f"invalid_observation:{v_reason}"
                    return abort_open("invalid_wrist_alignment_observation")

                last_frame_seq: int | None = (
                    int(obs_cur.frame_seq) if getattr(obs_cur, "frame_seq", None) is not None else None
                )
                initial_err_mm = math.hypot(float(obs_cur.df_err_mm), float(obs_cur.dr_err_mm))
                err_cur = initial_err_mm
                xy_ok = _verified_center(obs_cur)
                yaw_ok = abs(float(yaw_cur["yaw_deg"])) <= GUIDED_PRECLOSE_YAW_TOL_DEG

                pickup_alignment["proposed_mm"] = [
                    round(-float(obs_cur.df_err_mm), 3),
                    round(-float(obs_cur.dr_err_mm), 3),
                ]
                pickup_alignment["initial_error_mm"] = round(initial_err_mm, 3)
                pickup_alignment["initial_df_err_mm"] = round(float(obs_cur.df_err_mm), 3)
                pickup_alignment["initial_dr_err_mm"] = round(float(obs_cur.dr_err_mm), 3)

                if xy_ok and yaw_ok:
                    pickup_alignment["converged"] = True
                    pickup_alignment["stop_reason"] = "already_aligned"
                else:
                    prev_stalled_f = False
                    prev_stalled_r = False
                    prev_stalled_yaw = False
                    stall_retries = 0

                    for step_idx in range(1, max_preclose_steps + 1):
                        need_xy = not xy_ok
                        need_yaw = not yaw_ok
                        pose_before = _extract_pose(arm.read_state())
                        if not _pose_is_complete(pose_before):
                            pickup_alignment["stop_reason"] = "invalid_arm_state"
                            return abort_open("invalid_wrist_alignment_observation")
                        enc_before = _pinch_rel_square_mm(pose_before, src, active_board)
                        yaw_before = float(pawn_alignment(pose_before, active_board)["yaw_deg"])

                        if need_xy:
                            raw_corr_df = -float(obs_cur.df_err_mm)
                            raw_corr_dr = -float(obs_cur.dr_err_mm)
                            step_df = GUIDED_PRECLOSE_STEP_GAIN * raw_corr_df
                            step_dr = GUIDED_PRECLOSE_STEP_GAIN * raw_corr_dr
                            step_mag = math.hypot(step_df, step_dr)
                            if step_mag > GUIDED_PRECLOSE_MAX_STEP_MM:
                                cap_scale = GUIDED_PRECLOSE_MAX_STEP_MM / step_mag
                                step_df *= cap_scale
                                step_dr *= cap_scale
                                step_mag = GUIDED_PRECLOSE_MAX_STEP_MM
                            if step_idx == 1 and hasattr(wrist_align_obs, "applied_df_mm"):
                                wrist_align_obs.applied_df_mm = round(step_df, 3)
                                wrist_align_obs.applied_dr_mm = round(step_dr, 3)
                        else:
                            step_df = 0.0
                            step_dr = 0.0
                            step_mag = 0.0

                        cand_df = eff_src_df + step_df
                        cand_dr = eff_src_dr + step_dr
                        cand_clear = _evaluate_neighbor_clearance(
                            src, cand_df, cand_dr, getattr(src_obs, "neighbors_mm", None), active_board
                        )
                        if (
                            cand_clear["collision_risk"]
                            or math.hypot(cand_df, cand_dr) > MAX_SOURCE_OFFSET_MM + 4.0
                        ):
                            pickup_alignment["stop_reason"] = "out_of_bounds"
                            if hasattr(wrist_align_obs, "applied_df_mm"):
                                wrist_align_obs.applied_df_mm = 0.0
                                wrist_align_obs.applied_dr_mm = 0.0
                                wrist_align_obs.reason = "preclose_correction_blocked_by_neighbor_or_bounds"
                            return abort_open("preclose_correction_out_of_bounds")

                        aligned_approach = align_pose_yaw(
                            solve_square_ik(
                                src,
                                z_offset_m=approach_z_m,
                                seed_deg=descend_approach,
                                gripper_pct=open_pct,
                                df_mm=cand_df,
                                dr_mm=cand_dr,
                                board_cal=active_board,
                            ),
                            active_board,
                            limits,
                        )
                        ik_err = square_ik_error_mm(
                            src,
                            aligned_approach,
                            z_offset_m=approach_z_m,
                            df_mm=cand_df,
                            dr_mm=cand_dr,
                            board_cal=active_board,
                        )
                        tips_target = jaw_tip_clearances_mm(aligned_approach, board_cal=active_board)
                        if ik_err > 2.0 or tips_target["min_tip_z_mm"] < GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM:
                            pickup_alignment["stop_reason"] = "unsafe_or_unreachable_pose"
                            return abort_open("preclose_correction_out_of_bounds")

                        # Correct backlash handling: on direction reversal, small deadband-scale steps,
                        # yaw lag, or prior stall, execute a bounded windup segment (untrimmed so stale
                        # opposite-sign trim bias clears) followed by a consistent-flank trimmed approach.
                        reverse_f = abs(step_df) >= 0.05 and (step_df * approach_sign_f < 0.0)
                        small_f = 0.05 <= abs(step_df) < GUIDED_PRECLOSE_MIN_DIRECT_STEP_MM
                        reverse_r = abs(step_dr) >= 0.05 and (step_dr * approach_sign_r < 0.0)
                        small_r = 0.05 <= abs(step_dr) < GUIDED_PRECLOSE_MIN_DIRECT_STEP_MM
                        need_windup_f = reverse_f or small_f or prev_stalled_f
                        need_windup_r = reverse_r or small_r or prev_stalled_r
                        need_windup_yaw = need_yaw or prev_stalled_yaw
                        base_takeup_mm = (
                            GUIDED_PRECLOSE_MAX_BACKLASH_TAKEUP_MM
                            if (prev_stalled_f or prev_stalled_r)
                            else GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM
                        )

                        raw_align_segs: list[tuple[str, Mapping[str, float], float]] = []
                        used_windup = False
                        windup_axes: list[str] = []
                        eff_takeup_mm = 0.0
                        wind_z_m = approach_z_m

                        if need_windup_f or need_windup_r or need_windup_yaw:
                            wind_df = cand_df
                            wind_dr = cand_dr
                            chosen_takeup = 0.0
                            for cand_takeup in (base_takeup_mm, 0.5 * base_takeup_mm, 0.0):
                                test_df = cand_df
                                test_dr = cand_dr
                                if need_windup_f and cand_takeup > 0.0:
                                    anchor_f = min(cand_df, enc_before[0]) if approach_sign_f > 0 else max(cand_df, enc_before[0])
                                    raw_wf = anchor_f - approach_sign_f * cand_takeup
                                    exc_f = max(
                                        -GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM,
                                        min(GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM, raw_wf - cand_df),
                                    )
                                    test_df = cand_df + exc_f
                                if need_windup_r and cand_takeup > 0.0:
                                    anchor_r = min(cand_dr, enc_before[1]) if approach_sign_r > 0 else max(cand_dr, enc_before[1])
                                    raw_wr = anchor_r - approach_sign_r * cand_takeup
                                    exc_r = max(
                                        -GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM,
                                        min(GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM, raw_wr - cand_dr),
                                    )
                                    test_dr = cand_dr + exc_r
                                test_clear = _evaluate_neighbor_clearance(
                                    src, test_df, test_dr, getattr(src_obs, "neighbors_mm", None), active_board
                                )
                                if (
                                    not test_clear["collision_risk"]
                                    and math.hypot(test_df, test_dr) <= MAX_SOURCE_OFFSET_MM + 4.0
                                ):
                                    wind_df, wind_dr, chosen_takeup = test_df, test_dr, cand_takeup
                                    break

                            wind_z_m = approach_z_m + (
                                GUIDED_PRECLOSE_BACKLASH_Z_LIFT_MM / 1000.0
                                if (need_windup_f or need_windup_r)
                                else 0.0
                            )
                            wind_pose = align_pose_yaw(
                                solve_square_ik(
                                    src,
                                    z_offset_m=wind_z_m,
                                    seed_deg=aligned_approach,
                                    gripper_pct=open_pct,
                                    df_mm=wind_df,
                                    dr_mm=wind_dr,
                                    board_cal=active_board,
                                ),
                                active_board,
                                limits,
                            )
                            if need_windup_yaw:
                                roll_lo = float(limits["wrist_roll"]["min"])
                                roll_hi = float(limits["wrist_roll"]["max"])
                                yaw_takeup_deg = (
                                    2.5 if prev_stalled_yaw else GUIDED_PRECLOSE_YAW_BACKLASH_TAKEUP_DEG
                                )
                                anchor_roll = (
                                    min(aligned_approach["wrist_roll"], pose_before["wrist_roll"])
                                    if approach_sign_yaw > 0
                                    else max(aligned_approach["wrist_roll"], pose_before["wrist_roll"])
                                )
                                wind_pose["wrist_roll"] = round(
                                    max(
                                        roll_lo,
                                        min(
                                            roll_hi,
                                            anchor_roll - approach_sign_yaw * yaw_takeup_deg,
                                        ),
                                    ),
                                    3,
                                )
                            wind_ik_err = square_ik_error_mm(
                                src,
                                wind_pose,
                                z_offset_m=wind_z_m,
                                df_mm=wind_df,
                                dr_mm=wind_dr,
                                board_cal=active_board,
                            )
                            wind_tips = jaw_tip_clearances_mm(wind_pose, board_cal=active_board)
                            if (
                                wind_ik_err <= 2.5
                                and wind_tips["min_tip_z_mm"] >= GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM
                                and (
                                    chosen_takeup > 0.0
                                    or wind_z_m > approach_z_m
                                    or need_windup_yaw
                                )
                            ):
                                raw_align_segs.append(("wrist_preclose_backlash_windup", wind_pose, 0.45))
                                used_windup = True
                                eff_takeup_mm = chosen_takeup
                                if need_windup_f and chosen_takeup > 0.0:
                                    windup_axes.append("file")
                                if need_windup_r and chosen_takeup > 0.0:
                                    windup_axes.append("rank")
                                if wind_z_m > approach_z_m:
                                    windup_axes.append("z")
                                if need_windup_yaw:
                                    windup_axes.append("yaw")

                        raw_align_segs.append(("wrist_preclose_align", aligned_approach, 0.55))
                        align_segs = _scale_segments(
                            raw_align_segs,
                            pose_before,
                            limits,
                            scale,
                            include_elbow_clearance=False,
                        )
                        arm_state_known = False
                        al_res = arm.move_trajectory(
                            align_segs,
                            record=True,
                            hold_end=True,
                            trim_phases={"wrist_preclose_align"},
                            trim_settle_s=settle_s,
                        )
                        if isinstance(al_res, Mapping) and al_res.get("telemetry_path"):
                            telemetry_paths.append(str(al_res["telemetry_path"]))
                        if not _move_ok(al_res) or _is_estop_active(arm.read_state()):
                            pickup_alignment["stop_reason"] = "interrupted"
                            return _finalize(
                                ok=False, aborted=True, stage="wrist_preclose_align", error="aborted_during_align"
                            )
                        arm_state_known = True
                        eff_src_df = cand_df
                        eff_src_dr = cand_dr
                        neighbor_clearance = cand_clear
                        descend_approach = aligned_approach

                        pose_after = _extract_pose(arm.read_state())
                        if not _pose_is_complete(pose_after):
                            pickup_alignment["stop_reason"] = "invalid_arm_state"
                            return abort_open("invalid_wrist_alignment_observation")
                        enc_after = _pinch_rel_square_mm(pose_after, src, active_board)
                        enc_delta_f = enc_after[0] - enc_before[0]
                        enc_delta_r = enc_after[1] - enc_before[1]
                        enc_move_mm = math.hypot(enc_delta_f, enc_delta_r)
                        yaw_after_info = pawn_alignment(pose_after, active_board)
                        yaw_after = float(yaw_after_info["yaw_deg"])

                        obs_after, step_reacq, step_interrupted = _acquire_fresh_preclose(
                            last_seq=last_frame_seq,
                            allow_z_reacquire=True,
                        )
                        wrist_recheck = obs_after
                        pickup_alignment["reacquire_count"] = total_reacquire_count
                        if step_interrupted:
                            pickup_alignment["stop_reason"] = "interrupted"
                            return _finalize(
                                ok=False, aborted=True, stage="wrist_preclose_align", error="aborted_during_align"
                            )
                        if obs_after is None:
                            pickup_alignment["stop_reason"] = "invalid_observation:missing_observation"
                            return abort_open("invalid_wrist_alignment_observation")
                        if not getattr(obs_after, "ok", False):
                            pickup_alignment["steps"].append(
                                {
                                    "step": step_idx,
                                    "mode": "xy_and_yaw" if need_xy else "yaw_only",
                                    "commanded_step_mm": [round(step_df, 3), round(step_dr, 3)],
                                    "target_offset_mm": [round(cand_df, 3), round(cand_dr, 3)],
                                    "backlash_windup": {
                                        "used": bool(used_windup),
                                        "axes": list(windup_axes),
                                        "takeup_mm": round(eff_takeup_mm, 3) if used_windup else 0.0,
                                        "z_lift_mm": round((wind_z_m - approach_z_m) * 1000.0, 3)
                                        if used_windup
                                        else 0.0,
                                    },
                                    "encoder_delta_mm": [round(enc_delta_f, 3), round(enc_delta_r, 3)],
                                    "encoder_move_mm": round(enc_move_mm, 3),
                                    "error_before_mm": round(err_cur, 3),
                                    "error_after_mm": None,
                                    "progress_mm": None,
                                    "yaw_before_deg": round(yaw_before, 3),
                                    "yaw_after_deg": round(yaw_after, 3),
                                    "reacquire": step_reacq,
                                    "frame_seq": getattr(obs_after, "frame_seq", None),
                                    "converged": False,
                                }
                            )
                            pickup_alignment["steps_executed"] = len(pickup_alignment["steps"])
                            pickup_alignment["stop_reason"] = "recheck_unverified"
                            return abort_open("unconfirmed_wrist_correction")

                        va_ok, va_reason = _validate_preclose_observation(obs_after, last_frame_seq=last_frame_seq)
                        if va_reason == "pawn_missing":
                            pickup_alignment["stop_reason"] = "pawn_missing"
                            return abort_open("preclose_pawn_missing")
                        if va_reason == "outside_calibration":
                            pickup_alignment["stop_reason"] = "outside_calibration"
                            return abort_open("wrist_observation_outside_calibration")
                        if not va_ok:
                            pickup_alignment["stop_reason"] = f"invalid_observation:{va_reason}"
                            return abort_open("invalid_wrist_alignment_observation")

                        if getattr(obs_after, "frame_seq", None) is not None:
                            last_frame_seq = int(obs_after.frame_seq)

                        err_after = math.hypot(float(obs_after.df_err_mm), float(obs_after.dr_err_mm))
                        progress_mm = err_cur - err_after
                        yaw_progress_deg = abs(yaw_before) - abs(yaw_after)
                        xy_after_ok = _verified_center(obs_after)
                        yaw_after_ok = abs(yaw_after) <= GUIDED_PRECLOSE_YAW_TOL_DEG

                        step_rec = {
                            "step": step_idx,
                            "mode": "xy_and_yaw" if need_xy else "yaw_only",
                            "commanded_step_mm": [round(step_df, 3), round(step_dr, 3)],
                            "target_offset_mm": [round(cand_df, 3), round(cand_dr, 3)],
                            "backlash_windup": {
                                "used": bool(used_windup),
                                "axes": list(windup_axes),
                                "takeup_mm": round(eff_takeup_mm, 3) if used_windup else 0.0,
                                "z_lift_mm": round((wind_z_m - approach_z_m) * 1000.0, 3) if used_windup else 0.0,
                            },
                            "encoder_delta_mm": [round(enc_delta_f, 3), round(enc_delta_r, 3)],
                            "encoder_move_mm": round(enc_move_mm, 3),
                            "error_before_mm": round(err_cur, 3),
                            "error_after_mm": round(err_after, 3),
                            "progress_mm": round(progress_mm, 3),
                            "visual_before_mm": [round(float(obs_cur.df_err_mm), 3), round(float(obs_cur.dr_err_mm), 3)],
                            "visual_after_mm": [round(float(obs_after.df_err_mm), 3), round(float(obs_after.dr_err_mm), 3)],
                            "yaw_before_deg": round(yaw_before, 3),
                            "yaw_after_deg": round(yaw_after, 3),
                            "reacquire": step_reacq,
                            "frame_seq": getattr(obs_after, "frame_seq", None),
                            "converged": bool(xy_after_ok and yaw_after_ok),
                        }
                        pickup_alignment["steps"].append(step_rec)
                        pickup_alignment["steps_executed"] = len(pickup_alignment["steps"])

                        if xy_after_ok and yaw_after_ok:
                            obs_cur = obs_after
                            err_cur = err_after
                            xy_ok = True
                            yaw_ok = True
                            yaw_cur = yaw_after_info
                            pickup_alignment["converged"] = True
                            pickup_alignment["stop_reason"] = "converged"
                            break

                        # Stop immediately on measured divergence.
                        if need_xy and err_after > err_cur + GUIDED_PRECLOSE_DIVERGENCE_MM:
                            pickup_alignment["final_error_mm"] = round(err_after, 3)
                            pickup_alignment["final_yaw_deg"] = round(yaw_after, 3)
                            pickup_alignment["total_progress_mm"] = round(initial_err_mm - err_after, 3)
                            pickup_alignment["stop_reason"] = "diverged"
                            return abort_open("unconfirmed_wrist_correction")
                        if (not need_xy) and (
                            err_after > GUIDED_PRECLOSE_TOL_MM or abs(yaw_after) > abs(yaw_before) + 0.1
                        ):
                            pickup_alignment["final_error_mm"] = round(err_after, 3)
                            pickup_alignment["final_yaw_deg"] = round(yaw_after, 3)
                            pickup_alignment["total_progress_mm"] = round(initial_err_mm - err_after, 3)
                            pickup_alignment["stop_reason"] = "yaw_diverged"
                            return abort_open(
                                "preclose_yaw_misaligned"
                                if abs(yaw_after) > GUIDED_PRECLOSE_YAW_TOL_DEG
                                else "unconfirmed_wrist_correction"
                            )

                        # Require measured progress; allow at most one bounded backlash-escalation retry
                        # only when encoder feedback proves servo deadband/stiction stalled the step.
                        if need_xy and not xy_after_ok:
                            if progress_mm < GUIDED_PRECLOSE_MIN_PROGRESS_MM:
                                enc_stalled = step_mag >= 0.4 and enc_move_mm < 0.35 * step_mag
                                if enc_stalled and stall_retries < 1 and step_idx < max_preclose_steps:
                                    stall_retries += 1
                                    prev_stalled_f = abs(step_df) >= 0.2 and abs(enc_delta_f) < 0.35 * abs(step_df)
                                    prev_stalled_r = abs(step_dr) >= 0.2 and abs(enc_delta_r) < 0.35 * abs(step_dr)
                                    if not (prev_stalled_f or prev_stalled_r):
                                        prev_stalled_f = abs(step_df) >= 0.2
                                        prev_stalled_r = abs(step_dr) >= 0.2
                                else:
                                    pickup_alignment["final_error_mm"] = round(err_after, 3)
                                    pickup_alignment["final_yaw_deg"] = round(yaw_after, 3)
                                    pickup_alignment["total_progress_mm"] = round(initial_err_mm - err_after, 3)
                                    pickup_alignment["stop_reason"] = "no_measured_progress"
                                    return abort_open("unconfirmed_wrist_correction")
                            else:
                                prev_stalled_f = False
                                prev_stalled_r = False

                        if need_yaw and not yaw_after_ok and not need_xy:
                            if yaw_progress_deg < 0.2:
                                if not prev_stalled_yaw and step_idx < max_preclose_steps:
                                    prev_stalled_yaw = True
                                else:
                                    pickup_alignment["final_error_mm"] = round(err_after, 3)
                                    pickup_alignment["final_yaw_deg"] = round(yaw_after, 3)
                                    pickup_alignment["total_progress_mm"] = round(initial_err_mm - err_after, 3)
                                    pickup_alignment["stop_reason"] = "yaw_no_progress"
                                    return abort_open("preclose_yaw_misaligned")
                            else:
                                prev_stalled_yaw = False

                        obs_cur = obs_after
                        err_cur = err_after
                        xy_ok = xy_after_ok
                        yaw_ok = yaw_after_ok
                        yaw_cur = yaw_after_info

                pickup_alignment["steps_executed"] = len(pickup_alignment["steps"])
                pickup_alignment["final_error_mm"] = round(err_cur, 3)
                pickup_alignment["final_df_err_mm"] = round(float(obs_cur.df_err_mm), 3)
                pickup_alignment["final_dr_err_mm"] = round(float(obs_cur.dr_err_mm), 3)
                pickup_alignment["final_yaw_deg"] = round(float(yaw_cur["yaw_deg"]), 3)
                pickup_alignment["total_progress_mm"] = round(initial_err_mm - err_cur, 3)
                pickup_alignment["reacquire_count"] = total_reacquire_count

                if not (xy_ok and yaw_ok):
                    pickup_alignment["converged"] = False
                    pickup_alignment["stop_reason"] = "max_steps_exhausted"
                    if not xy_ok:
                        return abort_open("unconfirmed_wrist_correction")
                    return abort_open("preclose_yaw_misaligned")
            else:
                # Non-guided optional wrist path preserved independently.
                wrist_align_obs = wrist_observer.check_preclose_alignment(
                    arm,
                    board_cal=active_board,
                    after_mono=time.monotonic(),
                    max_attempts=attempts_limit,
                    save_dir=ev_dir,
                )
                if (
                    not getattr(wrist_align_obs, "ok", False)
                    and getattr(wrist_align_obs, "occluded", False)
                    and attempts_limit > 1
                    and not _is_estop_active(arm.read_state())
                ):
                    reacq_pose = solve_square_ik(
                        src,
                        z_offset_m=IK_APPROACH_Z_M + 0.004,
                        seed_deg=descend_approach,
                        gripper_pct=open_pct,
                        df_mm=eff_src_df,
                        dr_mm=eff_src_dr,
                        board_cal=active_board,
                    )
                    reacq_segs = _scale_segments(
                        [("wrist_preclose_reacquire", reacq_pose, 0.65)],
                        _extract_pose(arm.read_state()),
                        limits,
                        scale,
                        include_elbow_clearance=False,
                    )
                    arm_state_known = False
                    r_res = arm.move_trajectory(
                        reacq_segs,
                        record=True,
                        hold_end=True,
                        trim_phases={"wrist_preclose_reacquire"},
                        trim_settle_s=settle_s,
                    )
                    if isinstance(r_res, Mapping) and r_res.get("telemetry_path"):
                        telemetry_paths.append(str(r_res["telemetry_path"]))
                    if not _move_ok(r_res) or _is_estop_active(arm.read_state()):
                        return _finalize(
                            ok=False, aborted=True, stage="stage1a_preclose_reacquire", error="aborted_during_reacquire"
                        )
                    arm_state_known = True
                    wrist_align_obs = wrist_observer.check_preclose_alignment(
                        arm,
                        board_cal=active_board,
                        after_mono=time.monotonic(),
                        max_attempts=attempts_limit,
                        save_dir=ev_dir,
                    )
                    if hasattr(wrist_align_obs, "reacquired"):
                        wrist_align_obs.reacquired = True

                if getattr(wrist_align_obs, "ok", False) and not getattr(wrist_align_obs, "pawn_detected", True):
                    arm_state_known = False
                    safe_retract_lift_pose = None
                    _safe_retract_to_park(
                        arm, rest_pose, limits, scale, return_to_park, telemetry_paths, lift_pose=pre_grasp
                    )
                    return _finalize(
                        ok=False,
                        aborted=True,
                        stage="wrist_preclose_align",
                        error="preclose_pawn_missing",
                    )

                if getattr(wrist_align_obs, "ok", False) and getattr(wrist_align_obs, "pawn_detected", False):
                    corr_df = float(getattr(wrist_align_obs, "applied_df_mm", 0.0))
                    corr_dr = float(getattr(wrist_align_obs, "applied_dr_mm", 0.0))
                    if math.isfinite(corr_df) and math.isfinite(corr_dr) and math.hypot(corr_df, corr_dr) >= 0.01:
                        cand_df = eff_src_df + corr_df
                        cand_dr = eff_src_dr + corr_dr
                        cand_clear = _evaluate_neighbor_clearance(
                            src, cand_df, cand_dr, getattr(src_obs, "neighbors_mm", None), active_board
                        )
                        if not cand_clear["collision_risk"] and math.hypot(cand_df, cand_dr) <= MAX_SOURCE_OFFSET_MM + 4.0:
                            eff_src_df = cand_df
                            eff_src_dr = cand_dr
                            neighbor_clearance = cand_clear
                            aligned_approach = solve_square_ik(
                                src,
                                z_offset_m=IK_APPROACH_Z_M,
                                seed_deg=descend_approach,
                                gripper_pct=open_pct,
                                df_mm=eff_src_df,
                                dr_mm=eff_src_dr,
                                board_cal=active_board,
                            )
                            align_segs = _scale_segments(
                                [("wrist_preclose_align", aligned_approach, 0.55)],
                                _extract_pose(arm.read_state()),
                                limits,
                                scale,
                                include_elbow_clearance=False,
                            )
                            arm_state_known = False
                            al_res = arm.move_trajectory(
                                align_segs,
                                record=True,
                                hold_end=True,
                                trim_phases={"wrist_preclose_align"},
                                trim_settle_s=settle_s,
                            )
                            if isinstance(al_res, Mapping) and al_res.get("telemetry_path"):
                                telemetry_paths.append(str(al_res["telemetry_path"]))
                            if not _move_ok(al_res) or _is_estop_active(arm.read_state()):
                                return _finalize(
                                    ok=False, aborted=True, stage="wrist_preclose_align", error="aborted_during_align"
                                )
                            arm_state_known = True
                            descend_approach = aligned_approach
                        elif hasattr(wrist_align_obs, "applied_df_mm"):
                            wrist_align_obs.applied_df_mm = 0.0
                            wrist_align_obs.applied_dr_mm = 0.0
                            wrist_align_obs.reason = "preclose_correction_blocked_by_neighbor_or_bounds"
            descend = solve_square_ik(
                src,
                z_offset_m=grasp_z_m,
                seed_deg=descend_approach,
                gripper_pct=open_pct,
                df_mm=eff_src_df,
                dr_mm=eff_src_dr,
                board_cal=active_board,
            )
            if guided:
                descend = align_pose_yaw(descend, active_board, limits)
            grasp = {**descend, "gripper": grip_goal}
            lift = solve_square_ik(
                src,
                z_offset_m=IK_LIFT_CARRY_Z_M,
                seed_deg=grasp,
                gripper_pct=grip_goal,
                df_mm=eff_src_df,
                dr_mm=eff_src_dr,
                board_cal=active_board,
            )
            if guided:
                pickup_alignment["planned"] = pawn_alignment(descend, active_board)
                if not pickup_alignment["planned"]["aligned"]:
                    return abort_open("planned_jaw_misaligned")
                from .grasp_tracking import plan_vertical_descent

                hover = _extract_pose(arm.read_state())
                # Encoder readback after the open-jaw descent was 1.74–2.17 mm
                # low on F1 and D2. Approach from above the desired contact
                # height and still verify against the original physical target.
                approach_bias_m = 0.0015
                vertical = plan_vertical_descent(
                    src, grasp_z_m + approach_bias_m, hover, descend_approach,
                    board_cal=active_board, limits=limits,
                )
                pickup_alignment["descent"] = {
                    "reason": vertical.reason, "min_tip_z_mm": vertical.min_tip_z_mm,
                    "hover_residual_deg": vertical.hover_residual_deg,
                    "max_lateral_bow_mm": vertical.max_desired_lateral_bow_mm,
                }
                if not vertical.ok:
                    return abort_open("vertical_descent:" + vertical.reason)
                # The trajectory runner trims to measured destinations. A
                # feed-forward setpoint here would compensate a second time.
                descend = vertical.desired_pose
                bend = {j: descend[j] for j in vertical.bend_targets}
                arm_state_known = False
                down = arm.move_trajectory(
                    [("descend_to_grasp", bend, 1.55 / min(1.0, scale))],
                    record=True, hold_end=True, trim_phases={"descend_to_grasp"}, trim_settle_s=settle_s,
                )
                if down.get("telemetry_path"):
                    telemetry_paths.append(str(down["telemetry_path"]))
                if not _move_ok(down) or _is_estop_active(arm.read_state()):
                    return _finalize(ok=False, aborted=True, stage="descend", error="interrupted")
                arm_state_known = True
                settled = _extract_pose(arm.read_state())
                pickup_alignment["measured"] = pawn_alignment(settled, active_board)
                measured_center = pinch_board_mm(settled, active_board)
                intended_center = pinch_board_mm(descend, active_board)
                xy_error = math.dist(measured_center[:2], intended_center[:2])
                pickup_alignment["target_contact_height_mm"] = grasp_z_m * 1000.0
                pickup_alignment["descent_target_mm"] = intended_center[2]
                z_error = measured_center[2] - grasp_z_m * 1000.0
                pickup_alignment.update(center_error_mm=xy_error, height_error_mm=z_error)
                pickup_alignment["pinch_height_mm"] = measured_center[2]
                if not (xy_error <= 1.5 and abs(z_error) <= 2.5 and measured_center[2] >= 17.0):
                    return abort_open("unconfirmed_pinch_center")
                if not pickup_alignment["measured"]["aligned"]:
                    return abort_open("measured_jaw_misaligned")
                # Preserve the settled arm pose. Slow down before the observed
                # contact range and keep a nonzero aperture throughout carry.
                arm_state_known = False
                grasp_state = "unknown"
                close = arm.move_trajectory(
                    [("grasp_approach", {"gripper": min(10.0, open_pct)}, 1.1 / min(1, scale)),
                     ("grasp_close", {"gripper": grip_goal}, 1.8 / min(1, scale))],
                    record=True, hold_end=True,
                )
                if close.get("telemetry_path"):
                    telemetry_paths.append(str(close["telemetry_path"]))
                if not _move_ok(close) or _is_estop_active(arm.read_state()):
                    return _finalize(ok=False, aborted=True, stage="grasp_close", error="interrupted")
                time.sleep(settle_s)
                closed = arm.read_state()
                if _is_estop_active(closed):
                    return _finalize(ok=False, aborted=True, stage="grasp_close", error="interrupted")
                pickup_alignment["opening_pct"] = _extract_pose(closed)["gripper"]
                gap = pickup_alignment["opening_pct"]
                # Motor lag alone can leave an apparent gap. Require visual
                # evidence of a pawn in the pinch before any upward motion.
                contact = None
                if gap >= grip_goal + 0.5:
                    contact = wrist_observer.verify_grasp_after_lift(
                        arm, board_cal=active_board, held_gripper_pct=gap,
                        after_mono=time.monotonic(), max_attempts=attempts_limit, save_dir=ev_dir,
                    )
                    pickup_alignment["before_lift"] = _serialize_obs(contact)
                    if _is_estop_active(arm.read_state()):
                        return _finalize(ok=False, aborted=True, stage="grasp_close", error="interrupted")
                if contact is None or not (contact.ok and contact.held):
                    opened = arm.move_trajectory([("release_miss", {"gripper": open_pct}, 1.1 / scale)],
                                                 record=True, hold_end=True)
                    if opened.get("telemetry_path"):
                        telemetry_paths.append(str(opened["telemetry_path"]))
                    if _move_ok(opened) and not _is_estop_active(arm.read_state()):
                        _safe_retract_to_park(arm, rest_pose, limits, scale, return_to_park,
                                              telemetry_paths, lift_pose=pre_grasp)
                    return _finalize(ok=False, aborted=True, stage="grasp_close",
                                     error="no_retained_opening" if contact is None else "unconfirmed_contact")
                pickup = [("lift", lift, 1.5)]
            else:
                pickup = [("descend_to_grasp", descend, 1.3), ("grasp_close", grasp, 1.1), ("lift", lift, 1.5)]
            grasp_segments = _scale_segments(pickup, _extract_pose(arm.read_state()), limits, scale)
            arm_state_known = False
            grasp_state = "unknown"
            safe_retract_lift_pose = None
            pick_res = arm.move_trajectory(
                grasp_segments, record=True, hold_end=True,
                trim_phases={"descend_to_grasp"}, trim_settle_s=settle_s,
            )
        else:
            descend = solve_square_ik(
                src,
                z_offset_m=grasp_z_m,
                seed_deg=descend_approach,
                gripper_pct=open_pct,
                df_mm=eff_src_df,
                dr_mm=eff_src_dr,
                board_cal=active_board,
            )
            grasp = {**descend, "gripper": grip_goal}
            lift = solve_square_ik(
                src,
                z_offset_m=IK_LIFT_CARRY_Z_M,
                seed_deg=grasp,
                gripper_pct=grip_goal,
                df_mm=eff_src_df,
                dr_mm=eff_src_dr,
                board_cal=active_board,
            )
            pick_segments = _scale_segments(
                [
                    ("unfold", dict(_UNFOLD_POSE), 2.0),
                    ("pre_grasp_open", pre_grasp, 2.2),
                    ("descend_approach", descend_approach, 0.9),
                    ("descend_to_grasp", descend, 1.3),
                    ("grasp_close", grasp, 1.1),
                    ("lift", lift, 1.5),
                ],
                cur_pose,
                limits,
                scale,
                include_elbow_clearance=True,
            )
            woke_for_clear = False
            arm_state_known = False
            grasp_state = "unknown"
            safe_retract_lift_pose = None
            arm.wake(reset_estop=False)
            pick_res = arm.move_trajectory(
                pick_segments,
                record=True,
                hold_end=True,
                trim_phases={"pre_grasp_open", "descend_approach", "descend_to_grasp"},
                trim_settle_s=settle_s,
            )

        if isinstance(pick_res, Mapping) and pick_res.get("telemetry_path"):
            telemetry_paths.append(str(pick_res["telemetry_path"]))
        if not _move_ok(pick_res) or _is_estop_active(arm.read_state()):
            return _finalize(ok=False, aborted=True, stage="stage1_pick", error="aborted_during_pick")
        arm_state_known = True
        grasp_state = "unknown"
        safe_retract_lift_pose = None

        # Stage 2: Post-lift grasp verification (gripper telemetry + wrist visual verify) & in-hand offset.
        after_lift_state = arm.read_state()
        after_lift_pose = _extract_pose(after_lift_state)
        held_gripper_pct = float(after_lift_pose["gripper"])
        if wrist_active and wrist_observer is not None:
            wrist_grasp_obs = wrist_observer.verify_grasp_after_lift(
                arm,
                board_cal=active_board,
                held_gripper_pct=held_gripper_pct,
                after_mono=time.monotonic(),
                max_attempts=attempts_limit,
                save_dir=ev_dir,
            )
            wrist_says_empty = bool(getattr(wrist_grasp_obs, "ok", False) and not getattr(wrist_grasp_obs, "held", False))
            wrist_confirms_held = bool(getattr(wrist_grasp_obs, "ok", False) and getattr(wrist_grasp_obs, "held", False))
            if guided and wrist_says_empty and held_gripper_pct >= MIN_HELD_GRIPPER_PCT:
                # A blocked jaw contradicts the visual empty call. Do not fold with a possible load.
                return _finalize(ok=False, aborted=True, stage="pickup_verify", error="conflicting_hold_evidence")
            if wrist_says_empty or (held_gripper_pct < MIN_HELD_GRIPPER_PCT and not (wrist_confirms_held and held_gripper_pct >= 1.0)):
                _safe_retract_to_park(
                    arm, rest_pose, limits, scale, return_to_park, telemetry_paths
                )
                return _finalize(
                    ok=False,
                    aborted=True,
                    stage="pickup_verify",
                    error="wrist_air_grasp_detected" if wrist_says_empty else "air_grasp_detected",
                )
        elif held_gripper_pct < MIN_HELD_GRIPPER_PCT:
            _safe_retract_to_park(
                arm, rest_pose, limits, scale, return_to_park, telemetry_paths
            )
            return _finalize(
                ok=False,
                aborted=True,
                stage="pickup_verify",
                error="air_grasp_detected",
            )

        if guided:
            pickup_alignment["lift_tip_z_mm"] = jaw_tip_clearances_mm(
                after_lift_pose, board_cal=active_board
            )["min_tip_z_mm"]
            if not wrist_confirms_held:
                return _finalize(ok=False, aborted=True, stage="pickup_verify", error="unconfirmed_hold")
            if not pickup_alignment["lift_tip_z_mm"] > 2 * PAWN_HEIGHT_M * 1000:
                return _finalize(ok=False, aborted=True, stage="pickup_verify", error="insufficient_lift")
        grasp_state = "held"
        carry = solve_square_ik(
            dst,
            z_offset_m=IK_LIFT_CARRY_Z_M,
            seed_deg=lift,
            gripper_pct=grip_goal,
            board_cal=active_board,
        )
        pre_place_inspect = solve_square_ik(
            dst,
            z_offset_m=IK_INSPECT_Z_M,
            seed_deg=carry,
            gripper_pct=grip_goal,
            board_cal=active_board,
        )

        if wrist_active and wrist_observer is not None:
            # Stage 2b (Wrist path): carry cleanly over guaranteed-empty dst square, measure wrist in-hand offset,
            # and reacquire at inspect / shifted-carry views if occluded or uncertain before applying any correction.
            carry_segs = _scale_segments(
                [("carry", carry, 1.8)],
                after_lift_pose,
                limits,
                scale,
                include_elbow_clearance=False,
            )
            carry_res = arm.move_trajectory(
                carry_segs,
                record=True,
                hold_end=True,
                trim_phases={"carry"},
                trim_settle_s=settle_s,
            )
            if isinstance(carry_res, Mapping) and carry_res.get("telemetry_path"):
                telemetry_paths.append(str(carry_res["telemetry_path"]))
            if not _move_ok(carry_res) or _is_estop_active(arm.read_state()):
                return _finalize(ok=False, aborted=True, stage="stage2_carry", error="aborted_during_carry")

            measured_inspect_pose = _extract_pose(arm.read_state())
            place_seed_pose = carry

            if compensate_in_hand:
                wrist_in_hand_obs = wrist_observer.measure_in_hand_offset(
                    arm,
                    board_cal=active_board,
                    held_gripper_pct=held_gripper_pct,
                    after_mono=time.monotonic(),
                    max_attempts=attempts_limit,
                    save_dir=ev_dir,
                    view_label="carry_dst",
                    max_comp_mm=MAX_IN_HAND_COMP_MM,
                )
                if _is_estop_active(arm.read_state()):
                    return _finalize(ok=False, aborted=True, stage="stage2_wrist_in_hand", error="aborted_during_inspect")

                if getattr(wrist_in_hand_obs, "ok", False) and not getattr(wrist_in_hand_obs, "pawn_detected", True):
                    _safe_retract_to_park(
                        arm, rest_pose, limits, scale, return_to_park, telemetry_paths, lift_pose=carry
                    )
                    return _finalize(
                        ok=False,
                        aborted=True,
                        stage="in_hand_verify",
                        error="pawn_dropped_in_hand",
                    )

                # Reacquisition View 2: descend to clean empty-square inspect height (z=32mm) if View 1 was occluded/uncertain.
                if not getattr(wrist_in_hand_obs, "ok", False) or getattr(wrist_in_hand_obs, "occluded", False):
                    insp_segs = _scale_segments(
                        [("pre_place_inspect", pre_place_inspect, 1.3)],
                        _extract_pose(arm.read_state()),
                        limits,
                        scale,
                        include_elbow_clearance=False,
                    )
                    insp_res = arm.move_trajectory(
                        insp_segs,
                        record=True,
                        hold_end=True,
                        trim_phases={"pre_place_inspect"},
                        trim_settle_s=settle_s,
                    )
                    if isinstance(insp_res, Mapping) and insp_res.get("telemetry_path"):
                        telemetry_paths.append(str(insp_res["telemetry_path"]))
                    if not _move_ok(insp_res) or _is_estop_active(arm.read_state()):
                        return _finalize(ok=False, aborted=True, stage="stage2_inspect", error="aborted_during_inspect")
                    measured_inspect_pose = _extract_pose(arm.read_state())
                    place_seed_pose = pre_place_inspect

                    wrist_in_hand_obs = wrist_observer.measure_in_hand_offset(
                        arm,
                        board_cal=active_board,
                        held_gripper_pct=held_gripper_pct,
                        after_mono=time.monotonic(),
                        max_attempts=attempts_limit,
                        save_dir=ev_dir,
                        view_label="inspect_dst",
                        max_comp_mm=MAX_IN_HAND_COMP_MM,
                    )
                    if hasattr(wrist_in_hand_obs, "reacquired"):
                        wrist_in_hand_obs.reacquired = True
                    if getattr(wrist_in_hand_obs, "ok", False) and not getattr(wrist_in_hand_obs, "pawn_detected", True):
                        _safe_retract_to_park(
                            arm, rest_pose, limits, scale, return_to_park, telemetry_paths, lift_pose=carry
                        )
                        return _finalize(
                            ok=False,
                            aborted=True,
                            stage="in_hand_verify",
                            error="pawn_dropped_in_hand",
                        )

                # Reacquisition View 3: shifted high-carry over contrasting background if View 2 was still occluded.
                if (
                    (not getattr(wrist_in_hand_obs, "ok", False) or getattr(wrist_in_hand_obs, "occluded", False))
                    and attempts_limit >= 2
                    and not _is_estop_active(arm.read_state())
                ):
                    shift_dr = 20.0 if dst[1] != "8" else -20.0
                    reacq_carry = solve_square_ik(
                        dst,
                        z_offset_m=IK_LIFT_CARRY_Z_M,
                        seed_deg=carry,
                        gripper_pct=grip_goal,
                        df_mm=0.0,
                        dr_mm=shift_dr,
                        board_cal=active_board,
                    )
                    reacq_segs = _scale_segments(
                        [("wrist_in_hand_reacquire", reacq_carry, 1.1)],
                        _extract_pose(arm.read_state()),
                        limits,
                        scale,
                        include_elbow_clearance=False,
                    )
                    rq_res = arm.move_trajectory(
                        reacq_segs,
                        record=True,
                        hold_end=True,
                        trim_phases={"wrist_in_hand_reacquire"},
                        trim_settle_s=settle_s,
                    )
                    if isinstance(rq_res, Mapping) and rq_res.get("telemetry_path"):
                        telemetry_paths.append(str(rq_res["telemetry_path"]))
                    if not _move_ok(rq_res) or _is_estop_active(arm.read_state()):
                        return _finalize(ok=False, aborted=True, stage="stage2_reacquire", error="aborted_during_reacquire")
                    measured_inspect_pose = _extract_pose(arm.read_state())
                    place_seed_pose = carry

                    wrist_in_hand_obs = wrist_observer.measure_in_hand_offset(
                        arm,
                        board_cal=active_board,
                        held_gripper_pct=held_gripper_pct,
                        after_mono=time.monotonic(),
                        max_attempts=attempts_limit,
                        save_dir=ev_dir,
                        view_label="reacquire_shifted_carry",
                        max_comp_mm=MAX_IN_HAND_COMP_MM,
                    )
                    if hasattr(wrist_in_hand_obs, "reacquired"):
                        wrist_in_hand_obs.reacquired = True

                in_hand_obs = wrist_in_hand_obs
                wih_ok = bool(
                    getattr(wrist_in_hand_obs, "ok", False)
                    and getattr(wrist_in_hand_obs, "pawn_detected", False)
                    and not getattr(wrist_in_hand_obs, "occluded", False)
                )
                if wih_ok:
                    raw_comp_df = -float(wrist_in_hand_obs.held_df_mm)
                    raw_comp_dr = -float(wrist_in_hand_obs.held_dr_mm)
                    raw_pz = float(getattr(wrist_in_hand_obs, "place_z_adjust_mm", 0.0))
                    if math.isfinite(raw_comp_df) and math.isfinite(raw_comp_dr):
                        comp_df_mm = max(-MAX_IN_HAND_COMP_MM, min(MAX_IN_HAND_COMP_MM, raw_comp_df))
                        comp_dr_mm = max(-MAX_IN_HAND_COMP_MM, min(MAX_IN_HAND_COMP_MM, raw_comp_dr))
                        place_z_adjust_mm = max(0.0, min(4.5, raw_pz)) if math.isfinite(raw_pz) else 0.0
                        compensation_clamped = bool(
                            abs(raw_comp_df) > MAX_IN_HAND_COMP_MM
                            or abs(raw_comp_dr) > MAX_IN_HAND_COMP_MM
                            or getattr(wrist_in_hand_obs, "clamped", False)
                        )
                        compensation_applied = True
                        compensation_reason = str(getattr(wrist_in_hand_obs, "reason", "") or "wrist_ok")
                        if guided:
                            # A different background can change the apparent jaw gap.
                            # Preserve the height allowance for a hanging pawn, but
                            # conflicting grip models cannot justify a lateral shift.
                            models = {
                                getattr(obs, "grip_type", None)
                                for obs in (contact, wrist_grasp_obs, wrist_in_hand_obs)
                            }
                            grip_conflict = {"plinth", "waist"}.issubset(models)
                            # In shadow mode retain the signed measurement in wrist_in_hand
                            # and the same Z policy. Change only the release XY command.
                            if grip_conflict or shadow_release_xy:
                                comp_df_mm = comp_dr_mm = 0.0
                                compensation_applied = place_z_adjust_mm > 0.0
                                compensation_clamped = False
                                compensation_reason = (
                                    "lateral_correction_withheld_grip_conflict"
                                    if grip_conflict else "shadow_release_xy"
                                )
                    else:
                        compensation_applied = False
                        compensation_reason = "non_finite_wrist_in_hand_offset"
                elif getattr(wrist_in_hand_obs, "ok", False) and not getattr(wrist_in_hand_obs, "pawn_detected", True):
                    _safe_retract_to_park(
                        arm, rest_pose, limits, scale, return_to_park, telemetry_paths, lift_pose=carry
                    )
                    return _finalize(
                        ok=False,
                        aborted=True,
                        stage="in_hand_verify",
                        error="pawn_dropped_in_hand",
                    )
                else:
                    compensation_applied = False
                    compensation_reason = str(getattr(wrist_in_hand_obs, "reason", "") or "wrist_measurement_uncertain")
        else:
            inspect_segments = _scale_segments(
                [
                    ("carry", carry, 1.8),
                    ("pre_place_inspect", pre_place_inspect, 1.4),
                ],
                after_lift_pose,
                limits,
                scale,
                include_elbow_clearance=False,
            )
            inspect_res = arm.move_trajectory(
                inspect_segments,
                record=True,
                hold_end=True,
                trim_phases={"carry", "pre_place_inspect"},
                trim_settle_s=settle_s,
            )
            if isinstance(inspect_res, Mapping) and inspect_res.get("telemetry_path"):
                telemetry_paths.append(str(inspect_res["telemetry_path"]))
            if not _move_ok(inspect_res) or _is_estop_active(arm.read_state()):
                return _finalize(ok=False, aborted=True, stage="stage2_inspect", error="aborted_during_inspect")

            measured_inspect_state = arm.read_state()
            measured_inspect_pose = _extract_pose(measured_inspect_state)
            place_seed_pose = pre_place_inspect
            fk_pinch_mm = pinch_board_mm(measured_inspect_pose, active_board)
            nominal_grasp_z_mm = float(active_board.gripper_model["grasp_z_mm"])
            if held_gripper_pct <= 5.2:
                effective_grasp_z_mm = nominal_grasp_z_mm
            else:
                frac = min(1.0, (held_gripper_pct - 5.2) / 2.8)
                effective_grasp_z_mm = max(7.5, nominal_grasp_z_mm + frac * (7.5 - nominal_grasp_z_mm))
            z_base_mm = max(2.0, fk_pinch_mm[2] - effective_grasp_z_mm)

            if compensate_in_hand:
                in_hand_obs = observer.measure_in_hand_offset(
                    target_sq=dst,
                    fk_pinch_board_mm=fk_pinch_mm,
                    z_base_mm=z_base_mm,
                    reference=ref,
                    save_dir=ev_dir,
                )
                if _is_estop_active(arm.read_state()):
                    return _finalize(ok=False, aborted=True, stage="stage2_inspect", error="aborted_during_inspect")
                ih_ok = bool(getattr(in_hand_obs, "ok", False))
                ih_detected = bool(getattr(in_hand_obs, "pawn_detected", False))
                if ih_ok and ih_detected:
                    raw_comp_df = -float(in_hand_obs.held_df_mm)
                    raw_comp_dr = -float(in_hand_obs.held_dr_mm)
                    if math.isfinite(raw_comp_df) and math.isfinite(raw_comp_dr):
                        comp_df_mm = max(-MAX_IN_HAND_COMP_MM, min(MAX_IN_HAND_COMP_MM, raw_comp_df))
                        comp_dr_mm = max(-MAX_IN_HAND_COMP_MM, min(MAX_IN_HAND_COMP_MM, raw_comp_dr))
                        compensation_clamped = bool(
                            abs(raw_comp_df) > MAX_IN_HAND_COMP_MM or abs(raw_comp_dr) > MAX_IN_HAND_COMP_MM
                        )
                        compensation_applied = True
                        compensation_reason = str(getattr(in_hand_obs, "reason", "") or "ok")
                    else:
                        compensation_applied = False
                        compensation_reason = "non_finite_in_hand_offset"
                elif ih_ok and not ih_detected:
                    _safe_retract_to_park(
                        arm, rest_pose, limits, scale, return_to_park, telemetry_paths, lift_pose=carry
                    )
                    return _finalize(
                        ok=False,
                        aborted=True,
                        stage="in_hand_verify",
                        error="pawn_dropped_in_hand",
                    )
                else:
                    compensation_applied = False
                    compensation_reason = str(getattr(in_hand_obs, "reason", "") or "measurement_unavailable")

        # Optional observable kinematic pinch-midpoint fallback when visual in-hand offset was unavailable.
        # Keeps release_compensation_mm strictly dedicated to visual compensation while compensating the
        # asymmetric single-moving-jaw pinch shift from held_gripper_pct alone when enabled.
        place_df_mm = comp_df_mm
        place_dr_mm = comp_dr_mm
        if (
            kinematic_gripper_fallback
            and compensate_in_hand
            and not compensation_applied
            and not grip_conflict
            and not shadow_release_xy
            and held_gripper_pct is not None
            and math.isfinite(held_gripper_pct)
            and held_gripper_pct >= MIN_HELD_GRIPPER_PCT
        ):
            nom_lower = solve_square_ik(
                dst,
                z_offset_m=place_z_m,
                seed_deg=place_seed_pose,
                gripper_pct=grip_goal,
                board_cal=active_board,
            )
            k_df, k_dr, _ = kinematic_held_pinch_shift_mm(
                nom_lower, held_gripper_pct, board_cal=active_board
            )
            if math.isfinite(k_df) and math.isfinite(k_dr) and math.hypot(k_df, k_dr) >= 0.2:
                raw_k_df = -k_df
                raw_k_dr = -k_dr
                kin_df_mm = max(-MAX_KINEMATIC_FALLBACK_COMP_MM, min(MAX_KINEMATIC_FALLBACK_COMP_MM, raw_k_df))
                kin_dr_mm = max(-MAX_KINEMATIC_FALLBACK_COMP_MM, min(MAX_KINEMATIC_FALLBACK_COMP_MM, raw_k_dr))
                kin_clamped = bool(
                    abs(raw_k_df) > MAX_KINEMATIC_FALLBACK_COMP_MM
                    or abs(raw_k_dr) > MAX_KINEMATIC_FALLBACK_COMP_MM
                )
                kin_applied = True
                place_df_mm = kin_df_mm
                place_dr_mm = kin_dr_mm

        # Stage 3: Compensated release & park.
        eff_place_z_m = place_z_m + (place_z_adjust_mm / 1000.0)
        align_z_m = IK_APPROACH_Z_M if place_seed_pose is carry else IK_INSPECT_Z_M
        pre_lower = solve_square_ik(
            dst,
            z_offset_m=align_z_m,
            seed_deg=place_seed_pose,
            gripper_pct=grip_goal,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            board_cal=active_board,
        )
        lower = solve_square_ik(
            dst,
            z_offset_m=eff_place_z_m,
            seed_deg=pre_lower,
            gripper_pct=grip_goal,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            board_cal=active_board,
        )
        release = {**lower, "gripper": open_pct}
        retreat_clear = solve_square_ik(
            dst,
            z_offset_m=IK_APPROACH_Z_M,
            seed_deg=release,
            gripper_pct=open_pct,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            board_cal=active_board,
        )
        retreat = solve_square_ik(
            dst,
            z_offset_m=IK_RETREAT_Z_M,
            seed_deg=retreat_clear,
            gripper_pct=open_pct,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            board_cal=active_board,
        )

        raw_place: list[tuple[str, Mapping[str, float], float]] = []
        needs_align_above = (
            place_seed_pose is carry
            or abs(place_df_mm) > 0.5
            or abs(place_dr_mm) > 0.5
        )
        if needs_align_above:
            raw_place.append(("align_above_place", pre_lower, 1.0 if place_seed_pose is carry else 0.8))
        raw_place.extend(
            [
                ("lower_to_place", lower, 1.4),
                ("release_open", release, 1.0),
                ("retreat_clear", retreat_clear, 0.8),
                ("retreat", retreat, 1.0),
                ("unfold_return", dict(_UNFOLD_POSE), 2.0),
            ]
        )
        if return_to_park:
            raw_place.append(("park_rest", dict(rest_pose), 2.4))

        place_segments = _scale_segments(
            raw_place,
            measured_inspect_pose,
            limits,
            scale,
            include_elbow_clearance=False,
        )
        arm_state_known = False
        safe_retract_lift_pose = None
        if guided:
            # Keep the fingers closed until the settled encoder pose agrees
            # with the release target. A failed check leaves the object held.
            release_index = next(i for i, seg in enumerate(place_segments) if seg[0] == "release_open")
            near = _evaluate_neighbor_clearance(dst, place_df_mm, place_dr_mm, bystanders, active_board)
            placement_alignment["neighbor_clearance_mm"] = near["min_mm"]
            planned = pawn_alignment(lower, active_board)
            placement_alignment["planned"] = planned
            if near["collision_risk"]:
                return _finalize(ok=False, aborted=True, stage="before_place", error="invalid_release_target")
            lowering = arm.move_trajectory(
                place_segments[:release_index], record=True, hold_end=True,
                trim_phases={"align_above_place", "lower_to_place"}, trim_settle_s=settle_s,
            )
            if lowering.get("telemetry_path"):
                telemetry_paths.append(str(lowering["telemetry_path"]))
            settled_state = arm.read_state()
            if not _move_ok(lowering) or _is_estop_active(settled_state):
                return _finalize(ok=False, aborted=True, stage="lower_to_place", error="interrupted")
            actual = _extract_pose(settled_state)
            observed = pinch_board_mm(actual, active_board)
            expected = pinch_board_mm(lower, active_board)
            xy_error = math.dist(observed[:2], expected[:2])
            z_error = observed[2] - expected[2]
            alignment = pawn_alignment(actual, active_board)
            placement_alignment.update(
                measured=alignment, center_error_mm=xy_error, height_error_mm=z_error,
                opening_pct=actual["gripper"], expected_mm=expected, measured_mm=observed,
            )
            if not (
                abs(alignment["yaw_deg"] - planned["yaw_deg"]) <= 1.0
                and abs(alignment["tilt_deg"] - planned["tilt_deg"]) <= 2.5
                and xy_error <= 1.5 and abs(z_error) <= 2.5
                and actual["gripper"] >= MIN_HELD_GRIPPER_PCT
            ):
                return _finalize(ok=False, aborted=True, stage="lower_to_place", error="unconfirmed_release_pose")
            # Preserve the settled arm targets throughout both opening steps.
            opening = arm.move_trajectory(
                [
                    ("release_relax", {"gripper": min(11.0, open_pct)}, 1.2 / scale),
                    ("release_open", {"gripper": open_pct}, 1.5 / scale),
                ],
                record=True, hold_end=True,
            )
            if opening.get("telemetry_path"):
                telemetry_paths.append(str(opening["telemetry_path"]))
            released = arm.read_state()
            if not _move_ok(opening) or _is_estop_active(released):
                return _finalize(ok=False, aborted=True, stage="release_open", error="interrupted")
            gap = _extract_pose(released)["gripper"]
            placement_alignment["released_opening_pct"] = gap
            if not gap >= max(open_pct - 2.0, actual["gripper"] + 3.0):
                return _finalize(ok=False, aborted=True, stage="release_open", error="unconfirmed_opening")
            place_segments = place_segments[release_index + 1:]
        grasp_state = "unknown"
        place_res = arm.move_trajectory(
            place_segments,
            record=True,
            hold_end=True,
            trim_phases={"align_above_place", "lower_to_place"},
            trim_settle_s=settle_s,
        )
        if isinstance(place_res, Mapping) and place_res.get("telemetry_path"):
            telemetry_paths.append(str(place_res["telemetry_path"]))
        if not _move_ok(place_res) or _is_estop_active(arm.read_state()):
            return _finalize(ok=False, aborted=True, stage="stage3_place", error="aborted_during_place")

        arm_state_known = True
        grasp_state = "empty"
        safe_retract_lift_pose = None
        if return_to_park:
            _sleep_if_supported(arm, soft_ramp_s=1.2)

        # Stage 4: Independent calibrated overhead post-release verification & structured trial receipt.
        post_verify = observer.verify_post_release(
            src,
            dst,
            before_neighbors_mm=bystanders,
            save_dir=ev_dir,
        )
        if not isinstance(post_verify, Mapping) or not post_verify.get("ok") or (
            guided and not all(post_verify.get(k) is True for k in (
                "from_empty", "to_occupied", "neighbors_undisturbed",
            ))
        ):
            return _finalize(
                ok=False, aborted=False, stage="post_release_verification", error="unverified_transfer"
            )
        return _finalize(ok=True, aborted=False, stage="completed", error=None)
    except Exception as exc:
        retracted = False
        if arm_state_known and grasp_state == "empty":
            try:
                cur_state = arm.read_state()
                cur_pose = _extract_pose(cur_state)
                if (
                    not _is_estop_active(cur_state)
                    and _is_arm_awake(cur_state)
                    and _pose_is_complete(cur_pose)
                ):
                    if (
                        safe_retract_lift_pose is not None
                        and _is_arm_over_board(cur_pose, active_board)
                        and float(cur_pose["elbow_flex"]) <= ELBOW_FOLDED_THRESHOLD_DEG
                    ):
                        retracted = _safe_retract_to_park(
                            arm,
                            rest_pose,
                            limits,
                            scale,
                            return_to_park,
                            telemetry_paths,
                            lift_pose=safe_retract_lift_pose,
                        )
                    elif (
                        woke_for_clear
                        and return_to_park
                        and not _is_arm_over_board(cur_pose, active_board)
                        and float(cur_pose["elbow_flex"]) > ELBOW_FOLDED_THRESHOLD_DEG
                    ):
                        _sleep_if_supported(arm, soft_ramp_s=1.2)
            except Exception:
                retracted = False
        return _finalize(
            ok=False,
            aborted=True,
            stage="exception_safe_retract" if retracted else "exception_fail_closed",
            error=f"{type(exc).__name__}:{exc}",
        )
    finally:
        _stop_video_once()


def run_transfer(
    arm: Any,
    from_sq: str = "C1",
    to_sq: str = "C2",
    return_to_park: bool = True,
    speed_scale: float = 1.0,
    *,
    board_cal: BoardCalibration | None = None,
) -> dict[str, Any]:
    """Plan and execute a calibrated board-frame pawn transfer with static settle trim."""
    src, dst = _validate_square(from_sq), _validate_square(to_sq)
    active_board = board_cal if board_cal is not None else load_board_calibration()
    cur_pose = _extract_pose(arm.read_state())
    cal = getattr(arm, "cal", None) or getattr(arm, "calibration", None) or load_calibration()
    segments = plan_transfer(
        src,
        dst,
        cur_pose,
        cal=cal,
        return_to_park=return_to_park,
        speed_scale=speed_scale,
        board_cal=active_board,
    )

    arm.wake(reset_estop=False)
    settle_s = max(0.001, 0.14 / max(1e-6, float(speed_scale)))
    result = arm.move_trajectory(
        segments,
        record=True,
        hold_end=not return_to_park,
        trim_phases=PRECISION_TRIM_PHASES,
        trim_settle_s=settle_s,
    )
    ok = bool(result.get("ok", True)) and not bool(result.get("aborted", False)) if isinstance(result, Mapping) else True

    if ok and return_to_park:
        if hasattr(arm, "sleep"):
            arm.sleep(soft_ramp_s=1.2)
        elif hasattr(arm, "park"):
            arm.park()

    final_state = arm.read_state()
    return {
        "ok": ok,
        "from_sq": src,
        "to_sq": dst,
        "planner": "calibrated_board_ik",
        "calibration_id": active_board.calibration_id,
        "used_trial06": False,
        "phases": len(segments),
        "duration_s": round(sum(dur for _, _, dur in segments), 3),
        "telemetry_path": result.get("telemetry_path") if isinstance(result, Mapping) else None,
        "state": final_state.to_dict() if hasattr(final_state, "to_dict") else final_state,
    }
