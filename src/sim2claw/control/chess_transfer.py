"""Calibrated board-frame SO-101 chess pawn transfer planner, runner, and skill retargeter."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from sim2claw.current_workcell import build_current_workcell_spec

from .board_calibration import (
    BOARD_FILES,
    BOARD_RANKS,
    DEFAULT_BOARD_CALIBRATION_PATH,
    VALID_SQUARES,
    BoardCalibration,
    load_board_calibration,
)
from .piece_profile import (
    PawnOnlyProfileMismatchError,
    PieceTransferSpec,
    evaluate_oriented_jaw_neighbor_clearance,
    fold_azimuth_deg,
    normalize_attempt_kind,
    resolve_piece_transfer_spec,
)
from .poses import JOINTS, JointCalibration, joint_limits, load_calibration, named_poses, user_to_raw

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
MAX_PROFILE_SHIFT_MM = 5.0
MAX_PROFILE_WRIST_DELTA_MM = 2.5
MAX_COMBINED_PROFILE_SHIFT_MM = 8.0
AUTO_CENTER_TOL_MM = 3.0
AUTO_CENTER_MAX_RADIUS_MM = 9.0
AUTO_CENTER_MAX_ATTEMPTS = 2
AUTO_CENTER_MIN_PROGRESS_MM = 0.7
RELEASE_PROFILE_PATH = DEFAULT_BOARD_CALIBRATION_PATH.with_name("release_profile.json")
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
GUIDED_PRECLOSE_MAX_STEP_GAIN = 0.80
GUIDED_PRECLOSE_BOOSTED_STEP_CAP_MM = 2.90
GUIDED_PRECLOSE_MAX_STEP_MM = 3.5
GUIDED_PRECLOSE_MIN_PROGRESS_MM = 0.25
GUIDED_PRECLOSE_DIVERGENCE_MM = 0.05
GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM = 2.5
GUIDED_PRECLOSE_MAX_BACKLASH_TAKEUP_MM = 3.5
GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM = 5.0
GUIDED_PRECLOSE_BACKLASH_Z_LIFT_MM = 4.0
GUIDED_PRECLOSE_GRAVITY_WINDUP_DEG = 0.72
GUIDED_PRECLOSE_MAX_PAN_WINDUP_DEG = 2.0
GUIDED_PRECLOSE_MIN_DIRECT_STEP_MM = 1.8
GUIDED_PRECLOSE_YAW_BACKLASH_TAKEUP_DEG = 1.5
GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM = 20.0
GUIDED_PRECLOSE_SETTLE_S = 0.25
GUIDED_PRECLOSE_MAX_REACQUIRE = 2

# Conservative per-joint tick caps for directional pre-close trim_approach
# (strictly inside arm.move_trajectory's +-40 tick range and below static breakaway).
_PRECLOSE_TRIM_APPROACH_CAPS_RAW: dict[str, tuple[int, int]] = {
    "shoulder_pan": (-6, 6),
    "shoulder_lift": (-15, 0),
    "elbow_flex": (-12, 12),
    "wrist_flex": (-7, 7),
    "wrist_roll": (-5, 5),
}

# Bounded per-joint tick caps for directly measured active-motion kinetic lag
# (still strictly inside arm.move_trajectory's +-40 tick range and validated by all
# post-bias tilt, yaw, excursion, Z, neighbor, and dense jaw-tip clearance gates).
_PRECLOSE_KINETIC_TRIM_CAPS_RAW: dict[str, tuple[int, int]] = {
    "shoulder_pan": (-10, 10),
    "shoulder_lift": (-15, 0),
    "elbow_flex": (-12, 12),
    "wrist_flex": (-12, 12),
    "wrist_roll": (-8, 8),
}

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
    {"pre_grasp_open", "descend_to_grasp", "carry", "lower_to_place", "retreat_clear", "retreat"}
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


def _hinge_axis_for_azimuth(board_cal: BoardCalibration, jaw_azimuth_deg: float) -> np.ndarray:
    """Return board-frame unit jaw hinge axis rotated by ``jaw_azimuth_deg`` from +file."""
    if abs(float(jaw_azimuth_deg)) <= 1e-9:
        return board_cal.file_axis_world
    rad = math.radians(float(jaw_azimuth_deg))
    axis = math.cos(rad) * board_cal.file_axis_world + math.sin(rad) * board_cal.rank_axis_world
    n = float(np.linalg.norm(axis))
    return axis / n if n > 1e-9 else board_cal.file_axis_world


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
    lo_r, hi_r = float(ctx["lo"][4]), float(ctx["hi"][4])
    cand = float(q[4] + droll)
    if cand > hi_r and (cand - 2.0 * math.pi) >= lo_r:
        cand -= 2.0 * math.pi
    elif cand < lo_r and (cand + 2.0 * math.pi) <= hi_r:
        cand += 2.0 * math.pi
    q[4] = float(np.clip(cand, lo_r, hi_r))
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
    jaw_azimuth_deg: float = 0.0,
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

    file_axis = _hinge_axis_for_azimuth(board_cal, jaw_azimuth_deg)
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
    jaw_azimuth_deg: float = 0.0,
    board_cal: BoardCalibration | None = None,
) -> dict[str, float]:
    """Solve coupled 5-DOF pinch-midpoint, azimuth-aligned MuJoCo IK in calibrated board frame."""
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
            jaw_azimuth_deg=jaw_azimuth_deg,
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


WINDUP_NEIGHBOR_GUARD_RADIUS_MM = 60.0


def _filter_windup_for_neighbors(
    src_sq: str,
    target_df_mm: float,
    target_dr_mm: float,
    exc_df_mm: float,
    exc_dr_mm: float,
    neighbors_mm: Mapping[str, Sequence[float]] | None,
    board_cal: BoardCalibration,
    *,
    guard_radius_mm: float = WINDUP_NEIGHBOR_GUARD_RADIUS_MM,
) -> tuple[float, float, list[str]]:
    """Suppress pre-close windup excursion axes that point toward occupied neighbors within ``guard_radius_mm``."""
    out_f = float(exc_df_mm)
    out_r = float(exc_dr_mm)
    if not neighbors_mm or (abs(out_f) <= 1e-9 and abs(out_r) <= 1e-9):
        return out_f, out_r, []

    src = _validate_square(src_sq)
    src_f_idx = BOARD_FILES.index(src[0])
    src_r_idx = BOARD_RANKS.index(src[1])
    nb_dirs: list[tuple[float, float]] = []

    for raw_sq in sorted(neighbors_mm.keys(), key=lambda x: str(x)):
        coords = neighbors_mm[raw_sq]
        nb_sq = str(raw_sq).strip().upper()
        if nb_sq not in VALID_SQUARES or nb_sq == src:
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
        vec_f = (nb_f_idx - src_f_idx) * board_cal.pitch_file_mm + nb_df - float(target_df_mm)
        vec_r = (nb_r_idx - src_r_idx) * board_cal.pitch_rank_mm + nb_dr - float(target_dr_mm)
        dist = math.hypot(vec_f, vec_r)
        if 1e-6 < dist <= float(guard_radius_mm):
            nb_dirs.append((vec_f / dist, vec_r / dist))

    if not nb_dirs:
        return out_f, out_r, []

    suppressed: set[str] = set()
    # Up to two passes guarantees order-independence when multiple neighbors are present.
    for _ in range(2):
        changed = False
        for u_f, u_r in nb_dirs:
            proj = u_f * out_f + u_r * out_r
            if proj <= 1e-6:
                continue
            if abs(u_f) >= 0.35 and out_f * u_f > 0.0:
                out_f = 0.0
                suppressed.add("file")
                changed = True
            if abs(u_r) >= 0.35 and out_r * u_r > 0.0:
                out_r = 0.0
                suppressed.add("rank")
                changed = True
        if not changed:
            break

    return out_f, out_r, sorted(suppressed)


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


def pawn_alignment(
    pose: Mapping[str, float],
    board: BoardCalibration,
    *,
    target_azimuth_deg: float = 0.0,
    yaw_tol_deg: float = 1.0,
    max_tilt_deg: float = 2.5,
) -> dict[str, float | bool]:
    """Encoder-based hinge and approach errors in the board frame, before closing."""
    ctx = _ik_context()
    with _IK_LOCK:
        _forward_pose_locked(ctx, pose, board, model_pct=board.gripper_model["pinch_ref_model_pct"])
        hinge = ctx["data"].xaxis[ctx["jaw_joint_id"]].copy()
        approach = ctx["data"].site_xmat[ctx["site_id"]].reshape(3, 3)[:, 0].copy()
    raw_yaw = math.degrees(math.atan2(float(hinge @ board.rank_axis_world), float(hinge @ board.file_axis_world)))
    yaw = fold_azimuth_deg(raw_yaw - float(target_azimuth_deg)) if abs(float(target_azimuth_deg)) > 1e-9 else raw_yaw
    tilt = math.degrees(math.acos(float(np.clip(-approach @ board.up_axis_world, -1, 1))))
    out: dict[str, float | bool] = {
        "yaw_deg": yaw,
        "tilt_deg": tilt,
        "aligned": abs(yaw) <= float(yaw_tol_deg) and tilt <= float(max_tilt_deg),
    }
    if abs(float(target_azimuth_deg)) > 1e-9:
        out["raw_yaw_deg"] = raw_yaw
        out["target_azimuth_deg"] = float(target_azimuth_deg)
    return out


def align_pose_yaw(
    pose: Mapping[str, float],
    board: BoardCalibration,
    limits: Mapping[str, Mapping[str, float | str]] | None = None,
    *,
    max_iters: int = 3,
    target_azimuth_deg: float = 0.0,
) -> dict[str, float]:
    """Refine ``wrist_roll`` so board-frame jaw hinge yaw matches ``target_azimuth_deg``."""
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
        yaw = float(pawn_alignment(out, board, target_azimuth_deg=target_azimuth_deg)["yaw_deg"])
        if not math.isfinite(yaw):
            raise ValueError(f"Non-finite jaw yaw computed: {yaw!r}")
        if abs(yaw) <= 0.02:
            break
        cand = out["wrist_roll"] - yaw
        if cand > roll_hi and (cand - 360.0) >= roll_lo:
            cand -= 360.0
        elif cand < roll_lo and (cand + 360.0) <= roll_hi:
            cand += 360.0
        out["wrist_roll"] = round(max(roll_lo, min(roll_hi, cand)), 3)
    return out


def _call_with_optional_piece_spec(fn: Callable[..., Any], *args: Any, piece_spec: PieceTransferSpec | None = None, **kwargs: Any) -> Any:
    """Pass ``piece_spec`` only when ``fn`` accepts it (preserves test-mock compatibility)."""
    if piece_spec is not None:
        try:
            sig = inspect.signature(fn)
            if "piece_spec" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                kwargs["piece_spec"] = piece_spec
        except (TypeError, ValueError):
            pass
    return fn(*args, **kwargs)


def select_piece_jaw_azimuth(
    square: str,
    df_mm: float,
    dr_mm: float,
    neighbors_mm: Mapping[str, Sequence[float]] | None,
    board_cal: BoardCalibration,
    piece_spec: PieceTransferSpec,
    limits: Mapping[str, Mapping[str, float | str]],
) -> tuple[float, dict[str, Any]]:
    """Validate or auto-select an IK-reachable, neighbor-clearing jaw hinge azimuth."""
    nb_h = piece_spec.neighbor_height_map()
    nb_r = piece_spec.neighbor_radius_map()
    pos_unc = float(piece_spec.measured_source_uncertainty_mm or 1.5)
    candidates = (
        (piece_spec.jaw_azimuth_deg,)
        if not piece_spec.auto_select_jaw_azimuth
        else tuple(dict.fromkeys((piece_spec.jaw_azimuth_deg, 90.0, -90.0, 0.0, 45.0, -45.0, 30.0, -30.0, 60.0, -60.0)))
    )

    best_az = float(piece_spec.jaw_azimuth_deg)
    best_clear = evaluate_oriented_jaw_neighbor_clearance(
        square,
        df_mm,
        dr_mm,
        neighbors_mm,
        board_cal,
        jaw_azimuth_deg=best_az,
        open_cmd_pct=piece_spec.open_cmd_pct,
        grasp_z_mm=piece_spec.grasp_z_mm,
        target_pos_uncertainty_mm=pos_unc,
        neighbor_radii_mm=nb_r,
        neighbor_heights_mm=nb_h,
    )
    if not piece_spec.auto_select_jaw_azimuth:
        return best_az, best_clear

    best_score = -1e9
    for az in candidates:
        clear = evaluate_oriented_jaw_neighbor_clearance(
            square,
            df_mm,
            dr_mm,
            neighbors_mm,
            board_cal,
            jaw_azimuth_deg=az,
            open_cmd_pct=piece_spec.open_cmd_pct,
            grasp_z_mm=piece_spec.grasp_z_mm,
            target_pos_uncertainty_mm=pos_unc,
            neighbor_radii_mm=nb_r,
            neighbor_heights_mm=nb_h,
        )
        pose_g = solve_square_ik(
            square,
            z_offset_m=piece_spec.grasp_z_mm / 1000.0,
            gripper_pct=piece_spec.open_cmd_pct,
            df_mm=df_mm,
            dr_mm=dr_mm,
            jaw_azimuth_deg=az,
            board_cal=board_cal,
        )
        ik_err = square_ik_error_mm(
            square,
            pose_g,
            z_offset_m=piece_spec.grasp_z_mm / 1000.0,
            df_mm=df_mm,
            dr_mm=dr_mm,
            board_cal=board_cal,
        )
        al = pawn_alignment(
            pose_g,
            board_cal,
            target_azimuth_deg=az,
            yaw_tol_deg=piece_spec.jaw_yaw_tol_deg,
            max_tilt_deg=piece_spec.max_pitch_tilt_deg,
        )
        tips = jaw_tip_clearances_mm(pose_g, board_cal=board_cal)
        in_limits = all(
            float(limits[j]["min"]) <= float(pose_g[j]) <= float(limits[j]["max"]) for j in JOINTS
        )
        tip_level_diff = abs(float(tips["fixed_tip_z_mm"]) - float(tips["moving_tip_z_mm"]))
        reachable = bool(in_limits and ik_err <= 2.0 and al["aligned"] and tips["min_tip_z_mm"] >= 11.0)
        eff_c = clear["min_effective_clearance_mm"]
        eff_val = 40.0 if eff_c is None else float(eff_c)
        # Prefer reachable + collision-free + high clearance + level jaw tips + small twist
        score = (
            (1000.0 if reachable else -1000.0)
            + (500.0 if not clear["collision_risk"] else -500.0)
            + min(eff_val, 35.0) * 5.0
            - 0.8 * tip_level_diff
            - 0.05 * abs(float(pose_g["wrist_roll"]))
        )
        if score > best_score:
            best_score = score
            best_az = float(az)
            best_clear = {
                **clear,
                "ik_reachable": reachable,
                "ik_error_mm": round(ik_err, 3),
                "tip_level_delta_mm": round(tip_level_diff, 2),
                "wrist_roll_deg": round(float(pose_g["wrist_roll"]), 2),
            }
    return best_az, best_clear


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


def _bad_wrist_light(observation: Any) -> bool:
    return getattr(observation, "reason", "") == "wrist_exposure_unstable"


_CARRY_RIM_OCCLUSION_DISQUALIFIERS = frozenset({
    "raw_luma_p90",
    "finger",
    "probe",
    "probe_scale",
    "probe_gap_px",
    "gap_px",
    "contact_columns",
    "pink_reference_rejected",
})


def _is_carry_bg_rim_occlusion(observation: Any) -> bool:
    """True only when a carry_dst shadow-contact frame lost direct rim contrast behind the pawn.

    Requires verified shadow contact with no exposure, probe, gap, or finger-reference
    failure flags so real slip, empty-gripper, and light failures stay strictly fail-closed.
    """
    if observation is None or getattr(observation, "ok", False):
        return False
    if not _bad_wrist_light(observation):
        return False
    diag = getattr(observation, "diagnostics", None)
    if not isinstance(diag, Mapping):
        return False
    if diag.get("shadow_rim") not in ("missing_direct_contrast", "occluded_or_low_contrast_rim"):
        return False
    if diag.get("rim_detector") != "shadow":
        return False
    if diag.get("finger_issues"):
        return False
    if any(key in diag for key in _CARRY_RIM_OCCLUSION_DISQUALIFIERS):
        return False
    return True


def _fit_affine_pickup_approach_mm(
    pickup_by_square_mm: Mapping[str, Any],
    square: str,
) -> tuple[list[float], str] | None:
    """Return exact or affine board-plane pickup approach bias in mm, clamped to GUIDED_PRECLOSE_MAX_STEP_MM."""
    if not isinstance(pickup_by_square_mm, Mapping):
        return None
    sq = _validate_square(square)

    def _valid_pair(val: Any) -> tuple[float, float] | None:
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            return None
        df, dr = val[0], val[1]
        if type(df) not in (int, float) or type(dr) not in (int, float):
            return None
        df_f, dr_f = float(df), float(dr)
        if not (math.isfinite(df_f) and math.isfinite(dr_f)):
            return None
        if math.hypot(df_f, dr_f) > GUIDED_PRECLOSE_MAX_STEP_MM:
            return None
        return df_f, dr_f

    exact = _valid_pair(pickup_by_square_mm.get(sq))
    if exact is not None:
        return [exact[0], exact[1]], "exact_square"

    anchors: list[tuple[float, float, float, float]] = []
    for raw_k, raw_v in pickup_by_square_mm.items():
        if not isinstance(raw_k, str):
            continue
        k = raw_k.strip().upper()
        if k not in VALID_SQUARES:
            continue
        pair = _valid_pair(raw_v)
        if pair is None:
            continue
        anchors.append((float(BOARD_FILES.index(k[0])), float(BOARD_RANKS.index(k[1])), pair[0], pair[1]))

    if len(anchors) < 3:
        return None
    A = np.array([[1.0, f, r] for f, r, _, _ in anchors], dtype=float)
    if int(np.linalg.matrix_rank(A)) < 3:
        return None
    y_df = np.array([df for _, _, df, _ in anchors], dtype=float)
    y_dr = np.array([dr for _, _, _, dr in anchors], dtype=float)
    coef_df, *_ = np.linalg.lstsq(A, y_df, rcond=None)
    coef_dr, *_ = np.linalg.lstsq(A, y_dr, rcond=None)
    max_err = max(
        math.hypot(float(A[i] @ coef_df - y_df[i]), float(A[i] @ coef_dr - y_dr[i]))
        for i in range(len(anchors))
    )
    if max_err > 1.5:
        return None
    q = np.array([1.0, float(BOARD_FILES.index(sq[0])), float(BOARD_RANKS.index(sq[1]))], dtype=float)
    df_pred = float(q @ coef_df)
    dr_pred = float(q @ coef_dr)
    if not (math.isfinite(df_pred) and math.isfinite(dr_pred)):
        return None
    mag = math.hypot(df_pred, dr_pred)
    if mag > GUIDED_PRECLOSE_MAX_STEP_MM:
        scale = GUIDED_PRECLOSE_MAX_STEP_MM / mag
        df_pred *= scale
        dr_pred *= scale
    return [round(df_pred, 3), round(dr_pred, 3)], "affine_board_plane"


def _fit_affine_release_residual_mm(
    settled_minus_pinch_mm: Mapping[str, Any],
    from_sq: str,
    to_sq: str,
) -> tuple[list[float], str] | None:
    """Return exact or affine board-plane release residual (settled - pinch) in mm.

    Exact route matches return ``(residual, "exact_route")`` unchanged (validated within
    ``MAX_IN_HAND_COMP_MM``). Unlisted routes with ``from_sq != to_sq`` fit an affine plane
    across valid route residuals indexed by destination square ``(file_idx, rank_idx)``
    requiring at least 3 non-collinear destination anchors and ``max_err <= 1.5 mm``,
    clamping predicted magnitude to ``MAX_PROFILE_SHIFT_MM``.
    """
    if not isinstance(settled_minus_pinch_mm, Mapping):
        return None
    src = _validate_square(from_sq)
    dst = _validate_square(to_sq)
    if src == dst:
        return None

    def _valid_pair(val: Any) -> tuple[float, float] | None:
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            return None
        df, dr = val[0], val[1]
        if type(df) not in (int, float) or type(dr) not in (int, float):
            return None
        df_f, dr_f = float(df), float(dr)
        if not (math.isfinite(df_f) and math.isfinite(dr_f)):
            return None
        if math.hypot(df_f, dr_f) > MAX_IN_HAND_COMP_MM:
            return None
        return df_f, dr_f

    route = f"{src}->{dst}"
    if route in settled_minus_pinch_mm:
        exact = _valid_pair(settled_minus_pinch_mm.get(route))
        if exact is None:
            return None
        return [exact[0], exact[1]], "exact_route"

    anchors: list[tuple[float, float, float, float]] = []
    for raw_k, raw_v in settled_minus_pinch_mm.items():
        if not isinstance(raw_k, str) or "->" not in raw_k:
            continue
        parts = raw_k.split("->")
        if len(parts) != 2:
            continue
        r_src = parts[0].strip().upper()
        r_dst = parts[1].strip().upper()
        if r_src not in VALID_SQUARES or r_dst not in VALID_SQUARES or r_src == r_dst:
            continue
        pair = _valid_pair(raw_v)
        if pair is None:
            continue
        anchors.append(
            (float(BOARD_FILES.index(r_dst[0])), float(BOARD_RANKS.index(r_dst[1])), pair[0], pair[1])
        )

    if len(anchors) < 3:
        return None
    A = np.array([[1.0, f, r] for f, r, _, _ in anchors], dtype=float)
    if int(np.linalg.matrix_rank(A)) < 3:
        return None
    y_df = np.array([df for _, _, df, _ in anchors], dtype=float)
    y_dr = np.array([dr for _, _, _, dr in anchors], dtype=float)
    coef_df, *_ = np.linalg.lstsq(A, y_df, rcond=None)
    coef_dr, *_ = np.linalg.lstsq(A, y_dr, rcond=None)
    max_err = max(
        math.hypot(float(A[i] @ coef_df - y_df[i]), float(A[i] @ coef_dr - y_dr[i]))
        for i in range(len(anchors))
    )
    if max_err > 1.5:
        return None
    q = np.array([1.0, float(BOARD_FILES.index(dst[0])), float(BOARD_RANKS.index(dst[1]))], dtype=float)
    df_pred = float(q @ coef_df)
    dr_pred = float(q @ coef_dr)
    if not (math.isfinite(df_pred) and math.isfinite(dr_pred)):
        return None
    mag = math.hypot(df_pred, dr_pred)
    if mag > MAX_PROFILE_SHIFT_MM:
        scale = MAX_PROFILE_SHIFT_MM / mag
        df_pred *= scale
        dr_pred *= scale
    return [round(df_pred, 3), round(dr_pred, 3)], "affine_release_plane"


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


def _plan_preclose_windup_pose(
    src: str,
    aligned_approach: Mapping[str, float],
    pose_before: Mapping[str, float],
    *,
    approach_z_m: float,
    approach_sign_f: float,
    approach_sign_yaw: float,
    need_windup_f: bool,
    need_windup_r: bool,
    need_windup_yaw: bool,
    base_takeup_mm: float,
    prev_stalled_yaw: bool,
    neighbors_mm: Mapping[str, Sequence[float]] | None,
    board_cal: BoardCalibration,
    limits: Mapping[str, Mapping[str, float | str]],
) -> tuple[dict[str, float] | None, list[str], float, float]:
    """Plan a joint-space gravity-consistent pre-close windup pose.

    Positions shoulder_lift and elbow_flex strictly above both pose_before and
    aligned_approach (smaller raw angles = higher Z) while compensating wrist_flex
    to maintain verticality, so wrist_preclose_align always approaches downward
    with gravity instead of climbing against gravity breakaway lag. Also winds
    shoulder_pan and wrist_roll onto their consistent approach flanks.

    Returns (wind_pose_or_None, windup_axes, effective_takeup_mm, wind_z_m).
    """
    need_gravity_reversal = (
        float(aligned_approach["shoulder_lift"]) < float(pose_before["shoulder_lift"]) - 0.15
        or float(aligned_approach["elbow_flex"]) < float(pose_before["elbow_flex"]) - 0.15
    )
    need_planar = bool(need_windup_f or need_windup_r or need_gravity_reversal)
    if not (need_planar or need_windup_yaw):
        return None, [], 0.0, approach_z_m

    # Measure local board-frame file sensitivity to shoulder_pan at aligned_approach.
    pan_lo = float(limits["shoulder_pan"]["min"])
    pan_hi = float(limits["shoulder_pan"]["max"])
    lift_lo = float(limits["shoulder_lift"]["min"])
    lift_hi = float(limits["shoulder_lift"]["max"])
    elbow_lo = float(limits["elbow_flex"]["min"])
    elbow_hi = float(limits["elbow_flex"]["max"])
    wrist_lo = float(limits["wrist_flex"]["min"])
    wrist_hi = float(limits["wrist_flex"]["max"])
    roll_lo = float(limits["wrist_roll"]["min"])
    roll_hi = float(limits["wrist_roll"]["max"])

    df_per_deg = 3.2
    df_sign = 1.0
    if need_windup_f:
        dp = 0.5
        p_plus = dict(aligned_approach, shoulder_pan=min(pan_hi, float(aligned_approach["shoulder_pan"]) + dp))
        p_minus = dict(aligned_approach, shoulder_pan=max(pan_lo, float(aligned_approach["shoulder_pan"]) - dp))
        span = float(p_plus["shoulder_pan"]) - float(p_minus["shoulder_pan"])
        if span > 1e-4:
            f_plus = _pinch_rel_square_mm(p_plus, src, board_cal)[0]
            f_minus = _pinch_rel_square_mm(p_minus, src, board_cal)[0]
            signed_sens = (f_plus - f_minus) / span
            if math.isfinite(signed_sens) and abs(signed_sens) >= 0.5:
                df_per_deg = abs(signed_sens)
                df_sign = 1.0 if signed_sens >= 0.0 else -1.0

    # Measure local vertical Z lift sensitivity to equal upward lift on (shoulder_lift, elbow_flex)
    # with compensating +2*dp on wrist_flex so windup Z stays calibrated to GUIDED_PRECLOSE_BACKLASH_Z_LIFT_MM
    # and strictly inside GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM (5.0 mm).
    dz_per_deg = GUIDED_PRECLOSE_BACKLASH_Z_LIFT_MM / GUIDED_PRECLOSE_GRAVITY_WINDUP_DEG
    if need_planar:
        dp_z = 0.5
        z0 = _pinch_rel_square_mm(aligned_approach, src, board_cal)[2]
        p_up = dict(
            aligned_approach,
            shoulder_lift=max(lift_lo, float(aligned_approach["shoulder_lift"]) - dp_z),
            elbow_flex=max(elbow_lo, float(aligned_approach["elbow_flex"]) - dp_z),
            wrist_flex=min(wrist_hi, float(aligned_approach["wrist_flex"]) + 2.0 * dp_z),
        )
        dl_probe = float(aligned_approach["shoulder_lift"]) - float(p_up["shoulder_lift"])
        de_probe = float(aligned_approach["elbow_flex"]) - float(p_up["elbow_flex"])
        span_z = 0.5 * (dl_probe + de_probe)
        if span_z > 1e-4:
            z_up = _pinch_rel_square_mm(p_up, src, board_cal)[2]
            sens_z = (z_up - z0) / span_z
            if math.isfinite(sens_z) and sens_z >= 1.0:
                dz_per_deg = sens_z

    yaw_takeup_deg = 2.5 if prev_stalled_yaw else GUIDED_PRECLOSE_YAW_BACKLASH_TAKEUP_DEG
    approach_z_mm = approach_z_m * 1000.0
    align_df, align_dr, _ = _pinch_rel_square_mm(aligned_approach, src, board_cal)
    before_df = _pinch_rel_square_mm(pose_before, src, board_cal)[0]
    takeup_ratio = max(1.0, float(base_takeup_mm) / GUIDED_PRECLOSE_BACKLASH_TAKEUP_MM)
    # Scale Z lift moderately with takeup_ratio (nominal 2.5 mm -> ~4.0 mm; stall 3.5 mm -> ~4.7 mm <= 5.0 mm;
    # oversize takeups scale down or reject cleanly against the 5.0 mm Z excursion cap).
    z_ratio = 1.0 + 0.45 * (takeup_ratio - 1.0)

    for scale_frac in (1.0, 0.75, 0.5, 0.25, 0.0):
        cand_takeup = float(base_takeup_mm) * scale_frac if need_planar else 0.0
        if scale_frac == 0.0 and not need_windup_yaw:
            break
        cand = {j: float(aligned_approach[j]) for j in JOINTS}
        used_gravity = False
        used_file = False
        file_suppressed = False

        if need_planar and scale_frac > 0.0:
            target_z_lift_mm = GUIDED_PRECLOSE_BACKLASH_Z_LIFT_MM * z_ratio * scale_frac
            lift_deg = target_z_lift_mm / dz_per_deg
            w_lift = max(lift_lo, min(lift_hi, float(aligned_approach["shoulder_lift"]) - lift_deg))
            w_elbow = max(elbow_lo, min(elbow_hi, float(aligned_approach["elbow_flex"]) - lift_deg))
            dl_actual = float(aligned_approach["shoulder_lift"]) - w_lift
            de_actual = float(aligned_approach["elbow_flex"]) - w_elbow
            w_wrist = max(
                wrist_lo,
                min(wrist_hi, float(aligned_approach["wrist_flex"]) + dl_actual + de_actual),
            )
            cand["shoulder_lift"] = round(w_lift, 3)
            cand["elbow_flex"] = round(w_elbow, 3)
            cand["wrist_flex"] = round(w_wrist, 3)
            used_gravity = dl_actual > 0.2 and de_actual > 0.2

            if need_windup_f and cand_takeup > 0.0:
                # Account for the radial file shift already introduced by gravity lift so
                # combined file excursion stays strictly within GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM.
                mid_df = _pinch_rel_square_mm(cand, src, board_cal)[0]
                anchor_f = min(align_df, before_df) if approach_sign_f > 0 else max(align_df, before_df)
                raw_wf = anchor_f - approach_sign_f * cand_takeup
                exc_f = max(
                    -GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM,
                    min(GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM, raw_wf - align_df),
                )
                exc_f, _, suppressed_f = _filter_windup_for_neighbors(
                    src, align_df, align_dr, exc_f, 0.0, neighbors_mm, board_cal
                )
                file_suppressed = "file" in suppressed_f
                if not file_suppressed:
                    desired_wf = align_df + exc_f
                    pan_delta_deg = (desired_wf - mid_df) / (df_sign * df_per_deg)
                    # Keep shoulder_pan moving onto the consistent -approach_sign_f flank when room permits.
                    min_pan_step = 0.35 * scale_frac
                    pan_flank_sign = -approach_sign_f * df_sign
                    if pan_delta_deg * pan_flank_sign < min_pan_step:
                        cand_pan_delta = pan_flank_sign * min_pan_step
                        if abs((mid_df + cand_pan_delta * df_sign * df_per_deg) - align_df) <= GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM:
                            pan_delta_deg = cand_pan_delta
                    pan_delta_deg = max(
                        -GUIDED_PRECLOSE_MAX_PAN_WINDUP_DEG,
                        min(GUIDED_PRECLOSE_MAX_PAN_WINDUP_DEG, pan_delta_deg),
                    )
                    cand["shoulder_pan"] = round(
                        max(pan_lo, min(pan_hi, float(aligned_approach["shoulder_pan"]) + pan_delta_deg)),
                        3,
                    )
                    used_file = abs(cand["shoulder_pan"] - float(aligned_approach["shoulder_pan"])) > 0.05

            cand = align_pose_yaw(cand, board_cal, limits)

        if need_windup_yaw:
            anchor_roll = (
                min(float(aligned_approach["wrist_roll"]), float(pose_before["wrist_roll"]))
                if approach_sign_yaw > 0
                else max(float(aligned_approach["wrist_roll"]), float(pose_before["wrist_roll"]))
            )
            cand["wrist_roll"] = round(
                max(roll_lo, min(roll_hi, anchor_roll - approach_sign_yaw * yaw_takeup_deg)),
                3,
            )

        w_df, w_dr, w_z_mm = _pinch_rel_square_mm(cand, src, board_cal)
        # Suppress any planar windup excursion pointing toward an occupied adjacent neighbor
        # (<= WINDUP_NEIGHBOR_GUARD_RADIUS_MM) by re-solving IK on the safe axes while preserving Z lift.
        filt_df, filt_dr, suppressed_axes = _filter_windup_for_neighbors(
            src, align_df, align_dr, w_df - align_df, w_dr - align_dr, neighbors_mm, board_cal
        )
        if suppressed_axes and (
            abs((w_df - align_df) - filt_df) > 0.25 or abs((w_dr - align_dr) - filt_dr) > 0.25
        ):
            safe_z_m = max(approach_z_m, w_z_mm / 1000.0)
            re_cand = align_pose_yaw(
                solve_square_ik(
                    src,
                    z_offset_m=safe_z_m,
                    seed_deg=cand,
                    gripper_pct=float(aligned_approach["gripper"]),
                    df_mm=align_df + filt_df,
                    dr_mm=align_dr + filt_dr,
                    board_cal=board_cal,
                ),
                board_cal,
                limits,
            )
            if need_windup_yaw:
                re_cand["wrist_roll"] = cand["wrist_roll"]
            re_err = square_ik_error_mm(
                src,
                re_cand,
                z_offset_m=safe_z_m,
                df_mm=align_df + filt_df,
                dr_mm=align_dr + filt_dr,
                board_cal=board_cal,
            )
            if re_err > 2.5:
                continue
            cand = re_cand
            w_df, w_dr, w_z_mm = _pinch_rel_square_mm(cand, src, board_cal)
            if "file" in suppressed_axes:
                file_suppressed = True
                used_file = False
            chk_df, chk_dr, _ = _filter_windup_for_neighbors(
                src, align_df, align_dr, w_df - align_df, w_dr - align_dr, neighbors_mm, board_cal
            )
            if abs((w_df - align_df) - chk_df) > 0.25 or abs((w_dr - align_dr) - chk_dr) > 0.25:
                continue

        # Strictly enforce GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM (5.0 mm) across file, rank, AND Z
        # relative to the intended aligned target for every combined candidate.
        if (
            abs(w_df - align_df) > GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
            or abs(w_dr - align_dr) > GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
            or (w_z_mm - approach_z_mm) > GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
        ):
            continue
        w_clear = _evaluate_neighbor_clearance(src, w_df, w_dr, neighbors_mm, board_cal)
        w_tips = jaw_tip_clearances_mm(cand, board_cal=board_cal)
        if w_clear["collision_risk"]:
            continue
        if math.hypot(w_df, w_dr) > MAX_SOURCE_OFFSET_MM + 4.0:
            continue
        if w_tips["min_tip_z_mm"] < GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM:
            continue
        if used_gravity and w_z_mm < approach_z_mm + 1.0:
            continue
        if not (used_gravity or used_file or need_windup_yaw):
            continue

        axes: list[str] = []
        if (used_file and not file_suppressed) or (
            need_windup_f and not file_suppressed and abs(w_df - align_df) >= 0.5
        ):
            axes.append("file")
        if used_gravity and "rank" not in suppressed_axes and (need_windup_r or abs(w_dr - align_dr) >= 0.5):
            axes.append("rank")
        if w_z_mm > approach_z_mm + 0.5:
            axes.append("z")
        if need_windup_yaw:
            axes.append("yaw")
        return cand, axes, cand_takeup, w_z_mm / 1000.0

    return None, [], 0.0, approach_z_m


def _snapshot_fresh_hover_trim_bias(
    arm: Any,
    expected_pose: Mapping[str, float],
    cal: Mapping[str, JointCalibration],
) -> dict[str, int] | None:
    """Capture validated fresh downward hover trim bias for JOINTS[:5], rejecting stale or upward-climb bias."""
    trim_targets = getattr(arm, "_last_trim_arm_targets", None)
    trim_bias = getattr(arm, "_last_trim_bias_raw", None)
    trim_cmd = getattr(arm, "_last_trim_cmd_raw", None)
    if not isinstance(trim_targets, Mapping) or not isinstance(trim_bias, Mapping):
        return None
    if set(trim_targets.keys()) != set(JOINTS[:5]):
        return None
    out: dict[str, int] = {}
    for j in JOINTS[:5]:
        if not (
            _is_finite_number(trim_targets.get(j))
            and _is_finite_number(expected_pose.get(j))
            and _is_finite_number(trim_bias.get(j))
        ):
            return None
        if abs(float(trim_targets[j]) - float(expected_pose[j])) > 0.05:
            return None
        b_ticks = int(round(float(trim_bias[j])))
        if isinstance(trim_cmd, Mapping) and j in trim_cmd:
            if not _is_finite_number(trim_cmd[j]):
                return None
            expected_cmd = user_to_raw(j, float(expected_pose[j]), cal) + b_ticks
            if abs(int(round(float(trim_cmd[j]))) - expected_cmd) > 2:
                return None
        out[j] = b_ticks
    # Reject upward-climb shoulder_lift bias (e.g. from upward windup or Z-lift reacquire).
    if out["shoulder_lift"] < -18:
        return None
    # On closer ranks (e.g. rank 2+), descend_approach can fold elbow_flex upward while
    # descending shoulder_lift downward; zero upward-climb elbow bias instead of discarding
    # valid downward shoulder_lift and friction hover biases.
    if out["elbow_flex"] < -18:
        out["elbow_flex"] = 0
    return out


def _build_preclose_trim_approach(
    src: str,
    phase_name: str,
    start_pose: Mapping[str, float],
    target_pose: Mapping[str, float],
    hover_bias: Mapping[str, int] | None,
    *,
    approach_z_m: float,
    align_df_mm: float,
    align_dr_mm: float,
    neighbors_mm: Mapping[str, Sequence[float]] | None,
    cal: Mapping[str, JointCalibration],
    board_cal: BoardCalibration,
    limits: Mapping[str, Mapping[str, float | str]],
    allow_yaw_offset: bool = False,
    caps_raw: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Build a direction-consistent, post-bias path-validated 5-joint trim_approach for pre-close moves.

    Always returns a valid 5-joint dict for `arm.move_trajectory(..., trim_approach=...)`.
    Falling back to the neutral `target_pose` (0 tick bias) still prevents `arm.py` from carrying
    stale or opposite-flank windup trim bias into `wrist_preclose_align`.
    """
    from .grasp_tracking import evaluate_dense_tip_clearance

    neutral = {j: float(target_pose[j]) for j in JOINTS[:5]}
    zero_bias = {j: 0 for j in JOINTS[:5]}
    meta: dict[str, Any] = {
        "phase": phase_name,
        "applied": False,
        "reason": "no_fresh_hover_bias",
        "bias_ticks": dict(zero_bias),
    }
    if not isinstance(hover_bias, Mapping) or not all(_is_finite_number(hover_bias.get(j)) for j in JOINTS[:5]):
        return neutral, meta

    active_caps = caps_raw if caps_raw is not None else _PRECLOSE_TRIM_APPROACH_CAPS_RAW
    b_ticks: dict[str, int] = {}
    for j in JOINTS[:5]:
        raw_b = int(round(float(hover_bias[j])))
        cap_lo, cap_hi = active_caps[j]
        delta_deg = float(target_pose[j]) - float(start_pose[j])
        if j == "shoulder_lift":
            # Upward-only protective gravity hold (never downward, never upward-climb -39).
            b_ticks[j] = max(cap_lo, min(cap_hi, raw_b))
        elif j == "elbow_flex":
            if delta_deg > 0.05:
                b_ticks[j] = max(cap_lo, min(cap_hi, raw_b))
            else:
                b_ticks[j] = max(cap_lo, min(0, raw_b))
        else:
            # Friction-dominated joints (shoulder_pan, wrist_flex, wrist_roll):
            # carry bias capped strictly below static breakaway (pan:6, wrist:7, roll:5)
            # ONLY when travel direction matches hover_bias sign; on reversal or zero travel,
            # always reset to 0 so opposite-flank bias never carries.
            if abs(delta_deg) >= 0.05 and (raw_b * delta_deg) > 0.0:
                mag = min(cap_hi, abs(raw_b))
                b_ticks[j] = mag if raw_b > 0 else -mag
            else:
                b_ticks[j] = 0

    meta["bias_ticks"] = dict(b_ticks)
    if all(v == 0 for v in b_ticks.values()):
        meta["reason"] = "zero_effective_bias"
        return neutral, meta

    deg_per_tick = 360.0 / 4095.0
    biased = {j: round(float(target_pose[j]) + b_ticks[j] * deg_per_tick, 3) for j in JOINTS[:5]}
    grip_ref = float(target_pose.get("gripper", OPEN_GRIPPER_PCT))
    start_full = {
        **{j: float(start_pose[j]) for j in JOINTS[:5]},
        "gripper": float(start_pose.get("gripper", grip_ref)),
    }
    target_full = {**neutral, "gripper": grip_ref}
    biased_full = {**biased, "gripper": grip_ref}

    # 1. Tick range check strictly inside arm.move_trajectory's +-40 tick cap.
    for j in JOINTS[:5]:
        tick_delta = abs(user_to_raw(j, biased[j], cal) - user_to_raw(j, neutral[j], cal))
        if tick_delta > 35:
            meta["reason"] = f"tick_limit_exceeded:{j}"
            return neutral, meta

    # 2. Joint limits check on biased command pose.
    for j in JOINTS[:5]:
        lo = float(limits[j]["min"])
        hi = float(limits[j]["max"])
        if biased[j] < lo - 1e-6 or biased[j] > hi + 1e-6:
            meta["reason"] = f"joint_limit_exceeded:{j}"
            return neutral, meta

    # 3. Post-bias jaw alignment check (tilt and yaw).
    t_al = pawn_alignment(target_full, board_cal)
    b_al = pawn_alignment(biased_full, board_cal)
    t_tilt, b_tilt = float(t_al["tilt_deg"]), float(b_al["tilt_deg"])
    t_yaw, b_yaw = float(t_al["yaw_deg"]), float(b_al["yaw_deg"])
    if abs(b_tilt - t_tilt) > 2.5 + 1e-6:
        meta["reason"] = "post_bias_tilt_delta_exceeded"
        return neutral, meta
    if bool(t_al["aligned"]):
        if b_tilt > 2.5 + 1e-6:
            meta["reason"] = "post_bias_tilt_exceeded"
            return neutral, meta
        if (not allow_yaw_offset) and abs(b_yaw) > GUIDED_PRECLOSE_YAW_TOL_DEG + 1e-6:
            meta["reason"] = "post_bias_yaw_exceeded"
            return neutral, meta
    if abs(b_yaw - t_yaw) > GUIDED_PRECLOSE_YAW_TOL_DEG + 1e-6:
        meta["reason"] = "post_bias_yaw_delta_exceeded"
        return neutral, meta

    # 4. Post-bias board-plane 5 mm excursion, source bound, and Z command bounds.
    _, _, t_z_mm = _pinch_rel_square_mm(target_full, src, board_cal)
    b_df, b_dr, b_z_mm = _pinch_rel_square_mm(biased_full, src, board_cal)
    approach_z_mm = float(approach_z_m) * 1000.0
    if (
        abs(b_df - align_df_mm) > GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
        or abs(b_dr - align_dr_mm) > GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    ):
        meta["reason"] = "post_bias_board_excursion_exceeded"
        return neutral, meta
    if math.hypot(b_df, b_dr) > MAX_SOURCE_OFFSET_MM + 4.0:
        meta["reason"] = "post_bias_source_offset_exceeded"
        return neutral, meta
    if abs(b_z_mm - t_z_mm) > GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6 or b_z_mm < approach_z_mm - 2.0:
        meta["reason"] = "post_bias_z_bound_exceeded"
        return neutral, meta

    # 5. Post-bias endpoint and midpoint neighbor clearance checks.
    if _evaluate_neighbor_clearance(src, b_df, b_dr, neighbors_mm, board_cal)["collision_risk"]:
        meta["reason"] = "post_bias_neighbor_collision_risk"
        return neutral, meta
    mid_full = {j: 0.5 * (start_full[j] + biased_full[j]) for j in JOINTS}
    m_df, m_dr, _ = _pinch_rel_square_mm(mid_full, src, board_cal)
    if _evaluate_neighbor_clearance(src, m_df, m_dr, neighbors_mm, board_cal)["collision_risk"]:
        meta["reason"] = "post_bias_midpath_neighbor_collision_risk"
        return neutral, meta

    # 6. Dense swept path jaw-tip clearance check from start_pose to biased command pose.
    path = evaluate_dense_tip_clearance(start_full, biased_full, board_cal=board_cal, samples=21)
    min_tip_z = float(path["min_tip_z_mm"])
    if min_tip_z < GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM:
        meta["reason"] = "post_bias_tip_clearance_too_low"
        meta["min_tip_z_mm"] = min_tip_z
        return neutral, meta

    meta.update(
        {
            "applied": True,
            "reason": "validated",
            "min_tip_z_mm": round(min_tip_z, 3),
            "post_bias_z_delta_mm": round(b_z_mm - t_z_mm, 3),
            "post_bias_tilt_deg": round(b_tilt, 3),
            "post_bias_yaw_deg": round(b_yaw, 3),
        }
    )
    return biased, meta


_REDUCIBLE_PRECLOSE_BIAS_REASONS: frozenset[str] = frozenset(
    {
        "post_bias_tilt_exceeded",
        "post_bias_tilt_delta_exceeded",
        "post_bias_yaw_exceeded",
        "post_bias_yaw_delta_exceeded",
        "post_bias_z_bound_exceeded",
        "post_bias_board_excursion_exceeded",
    }
)


def _plan_preclose_xy_step(
    df_err_mm: float,
    dr_err_mm: float,
    *,
    uncertainty_mm: float | None = None,
) -> tuple[float, float, float, float]:
    """Compute a bounded, uncertainty-tapered damped pre-close XY correction step.

    Retains GUIDED_PRECLOSE_STEP_GAIN (0.60) as the conservative floor when visual
    uncertainty is absent or large, and increases up to GUIDED_PRECLOSE_MAX_STEP_GAIN
    (0.80, strictly damped < 1.0) only when measured error cleanly exceeds uncertainty.
    The boosted step magnitude is capped at GUIDED_PRECLOSE_BOOSTED_STEP_CAP_MM (2.90 mm)
    so large >4.5 mm errors still take an intermediate visual verification step, and the
    overall step stays strictly capped to GUIDED_PRECLOSE_MAX_STEP_MM (3.5 mm).

    Returns (step_df_mm, step_dr_mm, step_mag_mm, effective_gain).
    """
    err_mag = math.hypot(float(df_err_mm), float(dr_err_mm))
    if not math.isfinite(err_mag) or err_mag <= 1e-9:
        return 0.0, 0.0, 0.0, GUIDED_PRECLOSE_STEP_GAIN
    if _is_finite_number(uncertainty_mm) and float(uncertainty_mm) >= 0.0:
        measurable_frac = max(0.0, 1.0 - float(uncertainty_mm) / err_mag)
        eff_gain = min(
            GUIDED_PRECLOSE_MAX_STEP_GAIN,
            max(GUIDED_PRECLOSE_STEP_GAIN, 0.85 * measurable_frac),
        )
    else:
        eff_gain = GUIDED_PRECLOSE_STEP_GAIN
    base_mag = GUIDED_PRECLOSE_STEP_GAIN * err_mag
    boosted_mag = min(eff_gain * err_mag, GUIDED_PRECLOSE_BOOSTED_STEP_CAP_MM)
    step_mag = min(GUIDED_PRECLOSE_MAX_STEP_MM, max(base_mag, boosted_mag))
    applied_gain = step_mag / err_mag
    step_df = applied_gain * (-float(df_err_mm))
    step_dr = applied_gain * (-float(dr_err_mm))
    return step_df, step_dr, step_mag, applied_gain


def _extract_settled_directional_trim_bias(
    telemetry_path: str | Path | None,
    cal: Mapping[str, JointCalibration],
    *,
    min_travel_ticks: int = 4,
) -> dict[tuple[str, int], int]:
    """Extract direction-keyed kinetic lag `(joint, dir_sign) -> lag_ticks` from goal_events.jsonl.

    Measures `interp_cmd_raw - interp_enc_raw` at the end of active interpolation for each
    completed segment where the joint actually traveled >= `min_travel_ticks`. This recovers
    true directional kinetic friction (e.g. from `pre_grasp_open` before 0-tick vertical
    `descend_approach` overwrites it) and true downward gravity droop without picking up
    stalled-trim runaway or jammed-motor commands.
    """
    if not telemetry_path:
        return {}
    # A partial write or a sibling from another take must not influence motion.
    # Discard only the optional correction. Keep the usual measured-pose logic.
    path = Path(telemetry_path)
    try:
        with path.with_name("goal_events.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) < 2 or any(not isinstance(row, dict) or row.get("seq") != n
                                for n, row in enumerate(rows, 1)):
            return {}
        start, end = rows[0], rows[-1]
        if (start.get("kind") != "start" or start.get("schema") != "sim2claw.goal_events.v1"
                or start.get("run_id") != path.parent.name or start.get("telemetry_file") != path.name
                or start.get("calibration") != {j: asdict(c) for j, c in cal.items()}
                or end.get("kind") != "end" or end.get("outcome") != "completed"):
            return {}
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != end.get("telemetry_sha256"):
                return {}
    except (OSError, ValueError):
        return {}

    out: dict[tuple[str, int], int] = {}
    seg_active = False
    seg_start_raw: dict[str, int] = {}
    seg_enc_start_raw: dict[str, int] = {}
    seg_interp_cmd: dict[str, int] = {}
    seg_interp_enc: dict[str, int] = {}

    def _flush_segment() -> None:
        if not seg_active:
            return
        start_basis = seg_enc_start_raw if seg_enc_start_raw else seg_start_raw
        for j in JOINTS[:5]:
            if j not in start_basis or j not in seg_interp_cmd or j not in seg_interp_enc:
                continue
            travel = seg_interp_enc[j] - start_basis[j]
            if abs(travel) < min_travel_ticks:
                continue
            direction = 1 if travel > 0 else -1
            lag = max(-40, min(40, seg_interp_cmd[j] - seg_interp_enc[j]))
            if j in ("shoulder_lift", "elbow_flex"):
                # Only record downward (+1) gravity/friction lag, never upward-climb breakaway (<-18).
                if direction < 0 or lag < -18:
                    continue
            else:
                # Friction-dominated joints must have non-opposing lag sign in travel direction.
                if (lag * direction) < 0:
                    continue
            out[(j, direction)] = lag

    for row in rows[1:-1]:
        kind = row.get("kind")
        if any(k in row and not isinstance(row[k], dict)
               for k in ("start_raw", "requested_deg", "goal_raw", "raw")):
            return {}
        if kind == "segment_start":
            seg_active = True
            seg_start_raw = {}
            seg_enc_start_raw = {}
            seg_interp_cmd = {}
            seg_interp_enc = {}
            s_raw = row.get("start_raw") or {}
            req = row.get("requested_deg") or {}
            for j in JOINTS[:5]:
                if _is_finite_number(s_raw.get(j)) and _is_finite_number(req.get(j)):
                    seg_start_raw[j] = int(round(float(s_raw[j])))
        elif kind == "encoder" and seg_active and row.get("stage") == "start":
            e_raw = row.get("raw") or {}
            for j, val in e_raw.items():
                if j in seg_start_raw and _is_finite_number(val):
                    seg_enc_start_raw[j] = int(round(float(val)))
        elif kind == "goal" and seg_active and row.get("stage") == "interpolate" and row.get("outcome") == "returned":
            g_raw = row.get("goal_raw") or {}
            for j, val in g_raw.items():
                if j in seg_start_raw and _is_finite_number(val):
                    seg_interp_cmd[j] = int(round(float(val)))
        elif kind == "encoder" and seg_active and row.get("stage") == "interpolate":
            e_raw = row.get("raw") or {}
            for j, val in e_raw.items():
                if j in seg_start_raw and _is_finite_number(val):
                    seg_interp_enc[j] = int(round(float(val)))
        elif kind == "segment_end" and seg_active:
            if row.get("outcome") == "completed":
                _flush_segment()
            seg_active = False
    return out


def _compose_phase_hover_bias(
    start_pose: Mapping[str, float],
    target_pose: Mapping[str, float],
    fresh_hover_bias: Mapping[str, int] | None,
    directional_bias_cache: Mapping[tuple[str, int], int] | None,
) -> tuple[dict[str, int] | None, dict[str, tuple[int, int]]]:
    """Compose direction-aware 5-joint hover bias and per-joint tick caps for one pre-close phase.

    Requires a valid `fresh_hover_bias` snapshot (returning `(None, default_caps)` immediately on
    invalidation). Overlays matching-direction measured kinetic lag from `directional_bias_cache`
    (allowing bounded `_PRECLOSE_KINETIC_TRIM_CAPS_RAW` only for joints with directly measured
    kinetic lag; all other joints retain `_PRECLOSE_TRIM_APPROACH_CAPS_RAW`). On downward
    `elbow_flex` motion when downward elbow droop was unmeasured (`0` and absent from cache)
    while `shoulder_lift` proves active downward gravity droop (`<= -4`), applies a bounded
    upward-protective hold `max(-5, -(abs(lift_b) // 3))`.
    """
    caps = dict(_PRECLOSE_TRIM_APPROACH_CAPS_RAW)
    if not isinstance(fresh_hover_bias, Mapping) or not all(
        _is_finite_number(fresh_hover_bias.get(j)) for j in JOINTS[:5]
    ):
        return None, caps
    out = {j: int(round(float(fresh_hover_bias[j]))) for j in JOINTS[:5]}
    cache = directional_bias_cache or {}
    for j in JOINTS[:5]:
        delta_deg = float(target_pose[j]) - float(start_pose[j])
        if abs(delta_deg) < 0.05:
            continue
        direction = 1 if delta_deg > 0.0 else -1
        cached = cache.get((j, direction))
        if cached is not None and _is_finite_number(cached):
            c_val = int(round(float(cached)))
            if j in ("shoulder_lift", "elbow_flex"):
                if direction > 0 and -18 <= c_val <= 12:
                    out[j] = c_val
                    caps[j] = _PRECLOSE_KINETIC_TRIM_CAPS_RAW[j]
            elif (c_val * direction) >= 0:
                out[j] = c_val
                caps[j] = _PRECLOSE_KINETIC_TRIM_CAPS_RAW[j]
    elbow_delta = float(target_pose["elbow_flex"]) - float(start_pose["elbow_flex"])
    if (
        elbow_delta > 0.05
        and out["elbow_flex"] == 0
        and ("elbow_flex", 1) not in cache
        and out["shoulder_lift"] <= -4
    ):
        out["elbow_flex"] = max(-5, -max(1, abs(out["shoulder_lift"]) // 3))
    return out, caps


def _build_bounded_preclose_trim_approach(
    src: str,
    phase_name: str,
    start_pose: Mapping[str, float],
    target_pose: Mapping[str, float],
    hover_bias: Mapping[str, int] | None,
    *,
    approach_z_m: float,
    align_df_mm: float,
    align_dr_mm: float,
    neighbors_mm: Mapping[str, Sequence[float]] | None,
    cal: Mapping[str, JointCalibration],
    board_cal: BoardCalibration,
    limits: Mapping[str, Mapping[str, float | str]],
    allow_yaw_offset: bool = False,
    caps_raw: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Build a strictly validated pre-close trim_approach, scaling down gracefully on tight tilt/Z bounds.

    Delegates every check to `_build_preclose_trim_approach` without weakening any bound. If full
    measured bias exceeds a reducible post-bias tilt, yaw, Z, or excursion limit, tries strictly
    scaled magnitudes (0.75, 0.5, 0.25) before falling back to neutral.
    """
    app, meta = _build_preclose_trim_approach(
        src,
        phase_name,
        start_pose,
        target_pose,
        hover_bias,
        approach_z_m=approach_z_m,
        align_df_mm=align_df_mm,
        align_dr_mm=align_dr_mm,
        neighbors_mm=neighbors_mm,
        cal=cal,
        board_cal=board_cal,
        limits=limits,
        allow_yaw_offset=allow_yaw_offset,
        caps_raw=caps_raw,
    )
    if (
        meta.get("applied")
        or not isinstance(hover_bias, Mapping)
        or meta.get("reason") not in _REDUCIBLE_PRECLOSE_BIAS_REASONS
    ):
        return app, meta
    for scale_frac in (0.75, 0.5, 0.25):
        scaled_bias = {j: int(round(float(hover_bias[j]) * scale_frac)) for j in JOINTS[:5]}
        s_app, s_meta = _build_preclose_trim_approach(
            src,
            phase_name,
            start_pose,
            target_pose,
            scaled_bias,
            approach_z_m=approach_z_m,
            align_df_mm=align_df_mm,
            align_dr_mm=align_dr_mm,
            neighbors_mm=neighbors_mm,
            cal=cal,
            board_cal=board_cal,
            limits=limits,
            allow_yaw_offset=allow_yaw_offset,
            caps_raw=caps_raw,
        )
        if s_meta.get("applied"):
            s_meta["bias_scale"] = scale_frac
            s_meta["initial_rejection"] = meta.get("reason")
            return s_app, s_meta
    return app, meta


def _carry_hover_trim_into_descent(
    src: str,
    target_z_m: float,
    hover: Mapping[str, float],
    descend_approach: Mapping[str, float],
    baseline_vertical: Any,
    arm: Any,
    cal: Mapping[str, JointCalibration],
    board_cal: BoardCalibration,
    limits: Mapping[str, Mapping[str, float | str]],
    *,
    vertical_config: Any | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Validate bounded fresh hover gravity trim through canonical plan_vertical_descent.

    Ties trim strictly to the exact fresh 5-joint hover targets (`descend_approach`),
    avoids stacking beyond protective caps, validates the actual biased command path
    with canonical `plan_vertical_descent` (residual, alignment, command Z, joint limits,
    and 101-sample dense path clearance), and falls back to `baseline_vertical.bend_targets`
    whenever any check fails.
    """
    from .grasp_tracking import BEND_JOINTS, plan_vertical_descent

    fallback = {j: float(baseline_vertical.bend_targets[j]) for j in baseline_vertical.bend_targets}
    meta: dict[str, Any] = {
        "hover_trim_carried": False,
        "hover_trim_reason": "unavailable",
        "min_tip_z_mm": float(baseline_vertical.min_tip_z_mm),
    }

    trim_targets = getattr(arm, "_last_trim_arm_targets", None)
    trim_bias = getattr(arm, "_last_trim_bias_raw", None)
    trim_cmd = getattr(arm, "_last_trim_cmd_raw", None)
    if not isinstance(trim_targets, Mapping) or not isinstance(trim_bias, Mapping):
        return fallback, meta

    # Require exact match to all 5 arm joints of the fresh hover target (reject stale/partial trim).
    if set(trim_targets.keys()) != set(JOINTS[:5]):
        meta["hover_trim_reason"] = "stale_or_partial_trim_targets"
        return fallback, meta
    for j in JOINTS[:5]:
        if not (_is_finite_number(trim_targets.get(j)) and _is_finite_number(descend_approach.get(j))):
            meta["hover_trim_reason"] = "non_finite_trim_targets"
            return fallback, meta
        if abs(float(trim_targets[j]) - float(descend_approach[j])) > 0.05:
            meta["hover_trim_reason"] = f"stale_trim_target_mismatch:{j}"
            return fallback, meta

    deg_per_tick = 360.0 / 4095.0
    trimmed_hover_plan = {j: float(descend_approach[j]) for j in descend_approach}
    any_nonzero = False

    for j in BEND_JOINTS:
        raw_b = trim_bias.get(j)
        if not _is_finite_number(raw_b):
            meta["hover_trim_reason"] = f"non_finite_trim_bias:{j}"
            return fallback, meta
        b_ticks = int(round(float(raw_b)))
        # Cross-check cached command consistency when _last_trim_cmd_raw is present.
        if isinstance(trim_cmd, Mapping) and j in trim_cmd:
            if not _is_finite_number(trim_cmd[j]):
                meta["hover_trim_reason"] = f"non_finite_trim_cmd:{j}"
                return fallback, meta
            expected_cmd = user_to_raw(j, float(descend_approach[j]), cal) + b_ticks
            if abs(int(round(float(trim_cmd[j]))) - expected_cmd) > 2:
                meta["hover_trim_reason"] = f"inconsistent_trim_cmd:{j}"
                return fallback, meta

        base_res_deg = float(descend_approach[j]) - float(hover[j])
        if j in ("shoulder_lift", "elbow_flex"):
            # Upward-only protective bias; cap total (residual + bias) to <= 15 ticks so trim never stacks.
            b_ticks = max(-15, min(0, b_ticks))
            if b_ticks == 0:
                continue
            max_up_deg = 15.0 * deg_per_tick
            if base_res_deg <= -max_up_deg:
                add_deg = 0.0
            else:
                desired_total_deg = max(-max_up_deg, base_res_deg + b_ticks * deg_per_tick)
                add_deg = desired_total_deg - base_res_deg
        else:
            b_ticks = max(-12, min(12, b_ticks))
            if b_ticks == 0:
                continue
            max_w_deg = 12.0 * deg_per_tick
            if abs(base_res_deg) >= max_w_deg:
                add_deg = 0.0
            else:
                desired_total_deg = max(-max_w_deg, min(max_w_deg, base_res_deg + b_ticks * deg_per_tick))
                add_deg = desired_total_deg - base_res_deg

        if abs(add_deg) > 1e-4:
            trimmed_hover_plan[j] = round(float(descend_approach[j]) + add_deg, 3)
            any_nonzero = True

    if not any_nonzero:
        meta["hover_trim_reason"] = "zero_effective_bias"
        return fallback, meta

    # Validate the actual biased command path with canonical plan_vertical_descent safeguards.
    checked = plan_vertical_descent(
        src,
        target_z_m,
        hover,
        trimmed_hover_plan,
        board_cal=board_cal,
        limits=limits,
        config=vertical_config,
    )
    if not checked.ok:
        meta["hover_trim_reason"] = f"rejected_by_planner:{checked.reason}"
        return fallback, meta

    # Preserve exact baseline desired physical pose and ensure no degradation of dense command tip clearance.
    if any(
        abs(float(checked.desired_pose[j]) - float(baseline_vertical.desired_pose[j])) > 1e-4
        for j in BEND_JOINTS
    ):
        meta["hover_trim_reason"] = "desired_pose_changed"
        return fallback, meta
    if float(checked.min_command_tip_z_mm) < float(baseline_vertical.min_command_tip_z_mm) - 0.5:
        meta["hover_trim_reason"] = "command_tip_clearance_degraded"
        return fallback, meta

    # Stay strictly inside arm.move_trajectory's +-40 tick trim_approach range.
    for j in BEND_JOINTS:
        tick_delta = abs(
            user_to_raw(j, float(checked.bend_targets[j]), cal)
            - user_to_raw(j, float(baseline_vertical.desired_pose[j]), cal)
        )
        if tick_delta > 35:
            meta["hover_trim_reason"] = f"trim_approach_tick_limit:{j}"
            return fallback, meta

    meta["hover_trim_carried"] = True
    meta["hover_trim_reason"] = "validated_by_planner"
    meta["min_tip_z_mm"] = min(float(baseline_vertical.min_tip_z_mm), float(checked.min_tip_z_mm))
    return {j: float(checked.bend_targets[j]) for j in checked.bend_targets}, meta


def _preclose_target(
    previous: tuple[float, float], measured: tuple[float, float], step: tuple[float, float],
) -> tuple[float, float]:
    """Retain static trim unless the old setpoint would reverse a visual correction."""
    if not all(math.isfinite(x) for x in (*previous, *measured, *step)):
        raise ValueError("Non-finite preclose target")
    delta = []
    for goal, actual, change in zip(previous, measured, step, strict=True):
        travel = goal + change - actual
        # The visual delta is relative to the current pinch, not the last
        # goal. A lag larger than the step can put that goal on the wrong side.
        delta.append(change if travel * change <= 0 else travel)
    distance = math.hypot(*delta)
    scale = min(1.0, GUIDED_PRECLOSE_MAX_STEP_MM / distance) if distance else 1.0
    return measured[0] + scale * delta[0], measured[1] + scale * delta[1]


def _release_profile_for_route(
    name: str, src: str, dst: str, board_id: str, wrist_id: str | None,
) -> dict[str, Any]:
    """Read a local profile. Never accept a client-provided path or motion vector."""
    data = json.loads(RELEASE_PROFILE_PATH.read_text())
    return _profile_shift(data, name, src, dst, board_id, wrist_id)


def release_profile_status(board_id: str, wrist_id: str | None) -> dict[str, Any]:
    """Describe only locally calibrated routes using the same validation as execution."""
    return _validated_profile(json.loads(RELEASE_PROFILE_PATH.read_text()), board_id, wrist_id)


def _validated_profile(data: dict[str, Any], board_id: str, wrist_id: str | None) -> dict[str, Any]:
    name = data["name"]
    routes = []
    for route in sorted(data["settled_minus_pinch_mm"]):
        src, dst = route.split("->")
        if src not in VALID_SQUARES or dst not in VALID_SQUARES or src == dst:
            raise ValueError("Invalid route")
        _profile_shift(data, name, src, dst, board_id, wrist_id)
        routes.append({"from_sq": src, "to_sq": dst})
    if not routes:
        raise ValueError("Empty release profile")
    status = dict(name=name, board_id=board_id, wrist_id=wrist_id, routes=routes,
                  max_shift_mm=MAX_PROFILE_SHIFT_MM)
    if name == "pawn-first-rank-1218-v2":
        # Pickup-only trials cannot qualify a square for same-square release.
        # Require a checked return path plus a measured local approach.
        pairs = {(r["from_sq"], r["to_sq"]) for r in routes}
        status["center_squares"] = sorted(
            sq for sq in CENTER_RANK_BIAS_MM
            if sq in data.get("pickup_by_square_mm", {})
            and any(a == sq and (b, a) in pairs for a, b in pairs)
            and _pickup_approach(data, sq, sq) == data["pickup_by_square_mm"][sq]
        )
    return status


def _profile_shift(
    data: dict[str, Any], name: str, src: str, dst: str, board_id: str, wrist_id: str | None,
) -> dict[str, Any]:
    if (
        not isinstance(name, str) or not name.strip() or not wrist_id or not board_id
        or data.get("name") != name or data.get("board_id") != board_id
        or data.get("wrist_id") != wrist_id
    ):
        raise ValueError("Release profile or calibration does not match")
    route = f"{src}->{dst}"
    residual = data["settled_minus_pinch_mm"].get(route)
    if not isinstance(residual, list) or len(residual) != 2 or not all(
        type(x) in (float, int) and math.isfinite(x) for x in residual
    ):
        raise ValueError("Missing or invalid route residual")
    distance = math.hypot(*residual)
    if distance > MAX_IN_HAND_COMP_MM:
        raise ValueError("Release residual outside observable range")
    width = data.get("held_gripper_pct")
    if type(width) not in (float, int) or not MIN_HELD_GRIPPER_PCT <= width <= 100:
        raise ValueError("Invalid profile grip")
    neutral_width = data.get("neutral_held_gripper_pct")
    if neutral_width is not None and (
        type(neutral_width) not in (float, int) or not MIN_HELD_GRIPPER_PCT <= neutral_width <= 100
    ):
        raise ValueError("Invalid neutral profile grip")
    gain = MAX_PROFILE_SHIFT_MM / distance if distance > MAX_PROFILE_SHIFT_MM else 1.0
    approach = _pickup_approach(data, src, dst)
    nominal_table = data.get("nominal_held_mm")
    nominal_held = None
    if nominal_table is not None:
        if not isinstance(nominal_table, dict):
            raise ValueError("Invalid nominal_held_mm table")
        raw_nom = nominal_table.get(route)
        if raw_nom is not None:
            if (
                not isinstance(raw_nom, list)
                or len(raw_nom) != 2
                or not all(type(x) in (float, int) and math.isfinite(x) for x in raw_nom)
                or math.hypot(*raw_nom) > MAX_IN_HAND_COMP_MM
            ):
                raise ValueError("Invalid nominal_held_mm vector")
            nominal_held = [float(raw_nom[0]), float(raw_nom[1])]
    result = dict(name=name, route=route, pickup_approach_mm=approach,
                  settled_minus_pinch_mm=residual, held_gripper_pct=width,
                  shift_mm=[-x * gain for x in residual], clamped=gain < 1.0)
    if neutral_width is not None:
        result["neutral_held_gripper_pct"] = float(neutral_width)
    if nominal_held is not None:
        result["nominal_held_mm"] = nominal_held
    return result


def _pickup_approach(data, src, dst):
    approaches = data.get("pickup_approach_mm", {})
    sources = data.get("pickup_by_square_mm", {})
    if not isinstance(approaches, dict) or not isinstance(sources, dict):
        raise ValueError("Invalid pickup approach table")
    approach = approaches.get(f"{src}->{dst}", sources.get(src, [0.0, 0.0]))
    if (not isinstance(approach, list) or len(approach) != 2
            or not all(type(x) in (int, float) and math.isfinite(x) for x in approach)
            or math.hypot(*approach) > GUIDED_PRECLOSE_MAX_STEP_MM):
        raise ValueError("Invalid pickup approach offset")
    return approach


# Only D1 has measured same-square release drift. F1 relies on the measured
# contact translation alone, never the residual from an incoming route.
CENTER_RANK_BIAS_MM = {"D1": -0.75, "F1": 0.0}
D1_STARTS = {"east": (5., 0.), "west": (-5., 0.), "north": (0., 5.), "south": (0., -5.)}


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
    center_piece: bool = False,
    center_start: str | None = None,
    auto_center: bool = False,
    shadow_release_xy: bool = False,
    release_profile: str | None = None,
    kinematic_gripper_fallback: bool = False,
    max_reacquire_attempts: int = 3,
    max_preclose_steps: int = GUIDED_PRECLOSE_MAX_STEPS,
    evidence_dir: Path | str | None = None,
    record_video: bool = False,
    display_grasp: Callable[[dict[str, Any] | None], None] | None = None,
    piece_family: str = "pawn",
    piece_spec: PieceTransferSpec | Mapping[str, Any] | None = None,
    attempt_kind: str = "first_attempt",
    adaptation_step: int = 0,
) -> dict[str, Any]:
    """Fail-closed observed-position transfer with optional wrist closed-loop alignment & offset."""
    def report_grasp(stage=None, opening=None, height=None):
        # Publish existing wrist evidence only. Display failure must not interrupt motion.
        if display_grasp is not None:
            try:
                display_grasp(None if stage is None else dict(
                    stage=stage, verified_at=time.time(), opening_pct=float(opening),
                    contact_mm=float(height) * 1000))
            except Exception:
                pass

    resolved_attempt_kind, resolved_adaptation_step = normalize_attempt_kind(attempt_kind, adaptation_step)
    active_piece_spec = resolve_piece_transfer_spec(
        piece_family=piece_family,
        piece_spec=piece_spec,
        release_profile=release_profile,
        attempt_kind=resolved_attempt_kind,
        adaptation_step=resolved_adaptation_step,
    )
    is_piece_aware = bool(active_piece_spec is not None and active_piece_spec.is_non_pawn)
    resolved_piece_family = active_piece_spec.piece_family if active_piece_spec is not None else "pawn"
    if is_piece_aware and (center_piece or auto_center):
        raise PawnOnlyProfileMismatchError(
            f"Pawn-only CenterPiece/auto_center flow is forbidden for piece_family={resolved_piece_family!r}.",
            code="pawn_only_centering_forbidden_for_non_pawn",
        )

    src, dst = _validate_square(from_sq), _validate_square(to_sq)
    if center_start is not None and (not center_piece or src != "D1" or not isinstance(center_start, str)
                                     or center_start not in D1_STARTS):
        raise ValueError("Invalid D1 benchmark start")
    if type(center_piece) is not bool or (center_piece and (
        src not in CENTER_RANK_BIAS_MM or dst != src or use_wrist is not True or return_to_park is not True
        or compensate_in_hand is not True or shadow_release_xy or release_profile is not None
        or kinematic_gripper_fallback
    )):
        raise ValueError("Invalid CenterPiece request")
    if src == dst and not center_piece:
        raise ValueError(f"Source and destination squares must differ ({src!r})")
    if type(auto_center) is not bool or (auto_center and (
        center_piece or shadow_release_xy or use_wrist is not True
        or compensate_in_hand is not True or release_profile is None
        or return_to_park is not True or kinematic_gripper_fallback
        or dst not in CENTER_RANK_BIAS_MM
    )):
        raise ValueError("Invalid auto_center request")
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
    profile = None
    if release_profile is not None:
        if not guided or compensate_in_hand is not True or shadow_release_xy or kinematic_gripper_fallback:
            raise ValueError("Release profile requires guided measurement and a single XY policy")
        profile = _release_profile_for_route(
            release_profile, src, dst, active_board.calibration_id,
            getattr(getattr(wrist_observer, "calibration", None), "calibration_id", None),
        )
    # A calibration pass can use a measured source before the destination
    # residual is known. Never advertise that as a verified release route.
    approach_bias = profile["pickup_approach_mm"] if profile else [0., 0.]
    approach_bias_source = "release_profile" if profile else "zero"
    bench_profile = release_profile
    if center_piece:
        local = json.loads(RELEASE_PROFILE_PATH.read_text())
        status = _validated_profile(local, active_board.calibration_id,
                                    getattr(getattr(wrist_observer, "calibration", None), "calibration_id", None))
        if src not in status.get("center_squares", []):
            raise ValueError("Missing CenterPiece calibration")
        approach_bias = _pickup_approach(local, src, dst)
        approach_bias_source = "center_piece_profile"
        bench_profile = local["name"]
    elif auto_center:
        local = json.loads(RELEASE_PROFILE_PATH.read_text())
        status = _validated_profile(local, active_board.calibration_id,
                                    getattr(getattr(wrist_observer, "calibration", None), "calibration_id", None))
        if dst not in status.get("center_squares", []):
            raise ValueError("Missing CenterPiece calibration for auto_center destination")
    elif shadow_release_xy and RELEASE_PROFILE_PATH.is_file():
        local = json.loads(RELEASE_PROFILE_PATH.read_text())
        if (local.get("board_id") == active_board.calibration_id
                and local.get("wrist_id")
                and local["wrist_id"] == getattr(getattr(wrist_observer, "calibration", None), "calibration_id", None)
                and src in local.get("pickup_by_square_mm", {})):
            approach_bias = _pickup_approach(local, src, dst)
            approach_bias_source = "shadow_profile"
            bench_profile = local["name"]
    elif guided and profile is None and RELEASE_PROFILE_PATH.is_file():
        try:
            local = json.loads(RELEASE_PROFILE_PATH.read_text())
            if (local.get("board_id") == active_board.calibration_id
                    and local.get("wrist_id")
                    and local["wrist_id"] == getattr(getattr(wrist_observer, "calibration", None), "calibration_id", None)):
                fit = _fit_affine_pickup_approach_mm(local.get("pickup_by_square_mm") or {}, src)
                if fit is not None:
                    approach_bias, approach_bias_source = fit
        except (OSError, ValueError, TypeError, KeyError):
            pass
    # Each grip confirmation requires two independent exposures. Allow
    # up to three pairs at the stationary pose on this bench, without
    # increasing the number of corrections, approaches or grip commands.
    grip_frames = (min(6, 2 * attempts_limit) if bench_profile == "pawn-first-rank-1218-v2"
                   else attempts_limit)
    # The staged wooden-pawn pickup held at 6.7% with a 6% command.
    # Driving through that contact to 1% expelled the pawn sideways.
    # Piece-aware transfers derive grip_goal strictly from measured piece width.
    grip_goal = (
        float(active_piece_spec.grip_goal_pct)
        if is_piece_aware and active_piece_spec is not None
        else (6.0 if guided else CLOSED_GRIPPER_PCT)
    )
    eff_jaw_azimuth_deg = float(active_piece_spec.jaw_azimuth_deg) if active_piece_spec is not None else 0.0
    eff_place_jaw_azimuth_deg = (
        float(active_piece_spec.effective_place_jaw_azimuth_deg)
        if active_piece_spec is not None
        else eff_jaw_azimuth_deg
    )
    eff_jaw_yaw_tol_deg = float(active_piece_spec.jaw_yaw_tol_deg) if active_piece_spec is not None else GUIDED_PRECLOSE_YAW_TOL_DEG
    eff_max_pitch_tilt_deg = float(active_piece_spec.max_pitch_tilt_deg) if active_piece_spec is not None else 2.5
    oriented_src_clearance: dict[str, Any] | None = None
    oriented_dst_clearance: dict[str, Any] | None = None
    wrist_recheck = None
    pickup_alignment = {
        "approach_bias_source": approach_bias_source,
        "approach_bias_mm": [float(approach_bias[0]), float(approach_bias[1])],
    }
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
    # in_hand_measurement stores the held offset. The proposal is its bounded
    # inverse, before any shadow, grip, profile or CenterPiece policy. A missing
    # measurement must stay distinct from a proposed correction of (0, 0).
    proposed_xy: tuple[float, float] | None = None
    comp_df_mm = 0.0
    comp_dr_mm = 0.0
    place_z_adjust_mm = 0.0
    grip_conflict = False
    compensation_applied = False
    compensation_clamped = False
    compensation_source = "wrist" if wrist_active else "overhead"
    compensation_reason = "disabled" if not compensate_in_hand else "not_measured"
    profile_in_hand_delta_mm: list[float] | None = None
    profile_base_shift_mm: list[float] | None = None
    centering_summary: dict[str, Any] | None = None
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
        report_grasp()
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
            "planner": (
                ("piece_aware_observed_ik_wrist" if wrist_active else "piece_aware_observed_ik")
                if is_piece_aware
                else ("observed_board_ik_wrist" if wrist_active else "observed_board_ik")
            ),
            "piece_family": resolved_piece_family,
            "piece_profile_id": (
                active_piece_spec.profile_id
                if active_piece_spec is not None
                else (release_profile or "legacy_pawn_default")
            ),
            "piece_spec": active_piece_spec.to_dict() if active_piece_spec is not None else None,
            "attempt_kind": resolved_attempt_kind,
            "adaptation_step": resolved_adaptation_step,
            "jaw_azimuth_deg": round(eff_jaw_azimuth_deg, 2),
            "place_jaw_azimuth_deg": round(eff_place_jaw_azimuth_deg, 2),
            "from_sq": src,
            "to_sq": dst,
            "calibration_id": active_board.calibration_id,
            "wrist_calibration_id": getattr(wr_cal, "calibration_id", None) if wr_cal is not None else None,
            "use_wrist": bool(wrist_active),
            "source_observation": _serialize_obs(src_obs),
            "destination_observation": _serialize_obs(dst_obs),
            "neighbor_clearance_mm": neighbor_clearance.get("min_mm"),
            "neighbor_clearance": _json_safe(neighbor_clearance),
            **({"oriented_neighbor_clearance": _json_safe(oriented_src_clearance)} if oriented_src_clearance is not None else {}),
            **({"oriented_destination_clearance": _json_safe(oriented_dst_clearance)} if oriented_dst_clearance is not None else {}),
            "wrist_alignment": _serialize_obs(wrist_align_obs),
            "wrist_alignment_recheck": _serialize_obs(wrist_recheck),
            "pickup_alignment": _json_safe(pickup_alignment),
            "placement_alignment": placement_alignment,
            "grip_goal_pct": grip_goal,
            "wrist_grasp_verify": _serialize_obs(wrist_grasp_obs),
            "wrist_in_hand": _serialize_obs(wrist_in_hand_obs),
            "in_hand_measurement": _serialize_obs(in_hand_obs),
            "release_compensation_mm": {
                "proposed_df_mm": round(proposed_xy[0], 3) if proposed_xy is not None else None,
                "proposed_dr_mm": round(proposed_xy[1], 3) if proposed_xy is not None else None,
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
                **({"release_profile": profile} if profile is not None else {}),
                **({"base_shift_mm": profile_base_shift_mm} if profile_base_shift_mm is not None else {}),
                **({"in_hand_delta_mm": profile_in_hand_delta_mm} if profile_in_hand_delta_mm is not None else {}),
            },
            **({"centering": _json_safe(centering_summary)} if centering_summary is not None else {}),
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
        src_obs, dst_obs = _call_with_optional_piece_spec(
            observer.observe_pawn_for_transfer,
            src,
            dst,
            piece_spec=active_piece_spec,
            # More stationary observations on the measured bench only.
            max_attempts=12 if center_piece else grip_frames,
            save_dir=ev_dir,
        )

        # Piece-aware source localization: allow calibrated multi-view measured base offset ONLY
        # when live overhead confirms the board is registered and the source square is non-empty,
        # while strictly checking cross-view agreement when overhead also localizes the base.
        src_obs_ok = bool(
            getattr(src_obs, "ok", False)
            and getattr(src_obs, "status", None) == "occupied"
            and getattr(src_obs, "df_mm", None) is not None
            and getattr(src_obs, "dr_mm", None) is not None
        )
        if active_piece_spec is not None and active_piece_spec.measured_source_offset_mm is not None:
            m_df, m_dr = active_piece_spec.measured_source_offset_mm
            m_unc = float(
                active_piece_spec.measured_source_uncertainty_mm
                if active_piece_spec.measured_source_uncertainty_mm is not None
                else 2.0
            )
            if m_unc > 4.0:
                return _abort_pre_grasp("observe_source", "measured_source_uncertainty_exceeded")
            if src_obs_ok:
                ov_df, ov_dr = float(src_obs.df_mm), float(src_obs.dr_mm)
                max_agree_mm = 20.0 if active_piece_spec.is_non_pawn else 8.0
                if math.hypot(ov_df - m_df, ov_dr - m_dr) > max_agree_mm:
                    return _abort_pre_grasp("observe_source", "measured_vs_overhead_source_disagreement")
                if active_piece_spec.is_non_pawn or (
                    active_piece_spec.attempt_kind == "adapted_attempt"
                    and int(active_piece_spec.adaptation_step) >= 1
                ):
                    src_df, src_dr = float(m_df), float(m_dr)
                    pickup_alignment["source_localization_mode"] = (
                        "calibrated_multiview_measured_offset"
                        if active_piece_spec.is_non_pawn
                        else "adapted_measured_offset"
                    )
                    pickup_alignment["measured_source_uncertainty_mm"] = round(m_unc, 3)
                else:
                    src_df, src_dr = ov_df, ov_dr
            else:
                ov_status = getattr(src_obs, "status", None)
                edge_non_pawn_with_wrist = (
                    ov_status == "empty"
                    and active_piece_spec.is_non_pawn
                    and math.hypot(m_df, m_dr) >= 12.0
                    and wrist_active
                )
                if ov_status in {"empty", "error"} and not edge_non_pawn_with_wrist:
                    err = str(getattr(src_obs, "reason", "") or f"source_{ov_status}")
                    return _abort_pre_grasp("observe_source", err)
                src_df, src_dr = float(m_df), float(m_dr)
                pickup_alignment["source_localization_mode"] = "calibrated_multiview_measured_offset"
                pickup_alignment["measured_source_uncertainty_mm"] = round(m_unc, 3)
        else:
            if not src_obs_ok:
                err = str(getattr(src_obs, "reason", "") or f"source_{getattr(src_obs, 'status', 'error')}")
                return _abort_pre_grasp("observe_source", err)
            src_df = float(src_obs.df_mm)
            src_dr = float(src_obs.dr_mm)
        if not (math.isfinite(src_df) and math.isfinite(src_dr)) or math.hypot(src_df, src_dr) > MAX_SOURCE_OFFSET_MM:
            return _abort_pre_grasp("observe_source", "source_offset_out_of_bounds")

        dst_status = getattr(dst_obs, "status", None)
        if dst_status == "occupied" and not center_piece:
            return _abort_pre_grasp("observe_destination", "destination_occupied")
        if dst_status in {"ambiguous", "occluded", "error"}:
            err = str(getattr(dst_obs, "reason", "") or f"destination_{dst_status}")
            return _abort_pre_grasp("observe_destination", err)

        if dst_status != ("occupied" if center_piece else "empty") or not getattr(dst_obs, "ok", False):
            return _abort_pre_grasp("observe_destination", "destination_unconfirmed")
        radius = math.hypot(src_df, src_dr)
        if center_piece and not (radius <= 3 if center_start else 3 < radius <= 10):
            return _abort_pre_grasp("observe_source", "center_outside_correction_band")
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

        # Stage 1: Grasp from observed piece center, with optional wrist pre-close alignment check.
        if is_piece_aware and active_piece_spec is not None:
            open_pct = float(active_piece_spec.open_cmd_pct)
            release_open_pct = float(active_piece_spec.release_open_cmd_pct)
            grasp_z_m = float(active_piece_spec.grasp_z_mm) / 1000.0
            place_z_m = float(active_piece_spec.place_z_mm) / 1000.0
            pre_grasp_z_m = float(active_piece_spec.pre_grasp_z_mm) / 1000.0
            approach_z_m = float(active_piece_spec.approach_z_mm) / 1000.0
            lift_carry_z_m = float(active_piece_spec.lift_carry_z_mm) / 1000.0
            retreat_clear_z_m = float(active_piece_spec.retreat_clear_z_mm) / 1000.0
            retreat_z_m = float(active_piece_spec.retreat_z_mm) / 1000.0
            inspect_z_m = max(IK_INSPECT_Z_M, (float(active_piece_spec.piece_height_mm) + 16.0) / 1000.0)
            min_pinch_height_mm = float(active_piece_spec.min_pinch_height_mm)
            min_lift_tip_z_mm = float(active_piece_spec.min_lift_tip_z_mm)
            min_retreat_tip_z_mm = float(active_piece_spec.min_retreat_tip_z_mm)
            eff_jaw_azimuth_deg, oriented_src_clearance = select_piece_jaw_azimuth(
                src,
                src_df,
                src_dr,
                bystanders,
                active_board,
                active_piece_spec,
                limits,
            )
            eff_place_jaw_azimuth_deg = (
                float(active_piece_spec.place_jaw_azimuth_deg)
                if active_piece_spec.place_jaw_azimuth_deg is not None
                else eff_jaw_azimuth_deg
            )
            pickup_alignment["jaw_azimuth_deg"] = round(eff_jaw_azimuth_deg, 2)
            placement_alignment["place_jaw_azimuth_deg"] = round(eff_place_jaw_azimuth_deg, 2)
            if oriented_src_clearance["collision_risk"]:
                return _abort_pre_grasp("neighbor_clearance", "oriented_jaw_neighbor_collision_risk")
            oriented_dst_clearance = evaluate_oriented_jaw_neighbor_clearance(
                dst,
                0.0,
                0.0,
                bystanders,
                active_board,
                jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
                open_cmd_pct=release_open_pct,
                grasp_z_mm=active_piece_spec.place_z_mm,
                target_pos_uncertainty_mm=float(active_piece_spec.measured_source_uncertainty_mm or 1.5),
                neighbor_radii_mm=active_piece_spec.neighbor_radius_map(),
                neighbor_heights_mm=active_piece_spec.neighbor_height_map(),
            )
            if oriented_dst_clearance["collision_risk"]:
                return _abort_pre_grasp("neighbor_clearance", "destination_oriented_jaw_collision_risk")
        else:
            open_pct = float(active_board.gripper_model.get("open_cmd_pct", OPEN_GRIPPER_PCT))
            release_open_pct = open_pct
            grasp_z_m = float(active_board.gripper_model.get("grasp_z_mm", IK_GRASP_Z_M * 1000.0)) / 1000.0
            if guided:
                grasp_z_m = max(0.0185, grasp_z_m)
            place_z_m = _resolve_place_z_m(active_board)
            pre_grasp_z_m = IK_PRE_GRASP_Z_M
            # With the current 40 ± 9 mm wrist calibration, a 52 mm
            # reacquisition can never be verified. Leave room for a 2 mm lift.
            approach_z_m = 0.046 if guided else IK_APPROACH_Z_M
            lift_carry_z_m = IK_LIFT_CARRY_Z_M
            retreat_clear_z_m = IK_APPROACH_Z_M
            retreat_z_m = IK_RETREAT_Z_M
            if active_piece_spec is not None:
                lift_carry_z_m = max(lift_carry_z_m, float(active_piece_spec.lift_carry_z_mm) / 1000.0)
                retreat_z_m = max(retreat_z_m, float(active_piece_spec.retreat_z_mm) / 1000.0)
            inspect_z_m = IK_INSPECT_Z_M
            min_pinch_height_mm = 17.0
            min_lift_tip_z_mm = 2.0 * PAWN_HEIGHT_M * 1000.0
            min_retreat_tip_z_mm = PAWN_HEIGHT_M * 1000.0
        settle_s = max(0.001, 0.14 / scale)

        eff_src_df = src_df
        eff_src_dr = src_dr
        # Apply the measured first-step bias at the open observation pose.
        # The actual piece coordinates and all wrist convergence limits stay unchanged.
        if any(approach_bias):
            eff_src_df += approach_bias[0]
            eff_src_dr += approach_bias[1]
            clearance = _evaluate_neighbor_clearance(src, eff_src_df, eff_src_dr, bystanders, active_board)
            eff_src_limit = MAX_SOURCE_OFFSET_MM + 4.0 if active_piece_spec is not None else MAX_SOURCE_OFFSET_MM
            if clearance["collision_risk"] or math.hypot(eff_src_df, eff_src_dr) > eff_src_limit:
                return _abort_pre_grasp("neighbor_clearance", "pickup_approach_out_of_bounds")
            pickup_alignment["approach_bias_mm"] = approach_bias

        pre_grasp = solve_square_ik(
            src,
            z_offset_m=pre_grasp_z_m,
            gripper_pct=open_pct,
            df_mm=eff_src_df,
            dr_mm=eff_src_dr,
            jaw_azimuth_deg=eff_jaw_azimuth_deg,
            board_cal=active_board,
        )
        descend_approach = solve_square_ik(
            src,
            z_offset_m=approach_z_m,
            seed_deg=pre_grasp,
            gripper_pct=open_pct,
            df_mm=eff_src_df,
            dr_mm=eff_src_dr,
            jaw_azimuth_deg=eff_jaw_azimuth_deg,
            board_cal=active_board,
        )
        if is_piece_aware and active_piece_spec is not None:
            descend_approach = align_pose_yaw(
                descend_approach, active_board, limits, target_azimuth_deg=eff_jaw_azimuth_deg
            )
            # Pre-motion IK reachability, EEPROM joint limits, and crown-tip clearance gate
            # across source approach/grasp/lift and destination carry/lower/retreat!
            plan_check_poses = [
                ("pre_grasp", src, pre_grasp_z_m, eff_src_df, eff_src_dr, pre_grasp, active_piece_spec.piece_height_mm + 20.0),
                ("approach", src, approach_z_m, eff_src_df, eff_src_dr, descend_approach, active_piece_spec.piece_height_mm + 12.0),
                (
                    "grasp",
                    src,
                    grasp_z_m,
                    eff_src_df,
                    eff_src_dr,
                    align_pose_yaw(
                        solve_square_ik(
                            src,
                            z_offset_m=grasp_z_m,
                            seed_deg=descend_approach,
                            gripper_pct=open_pct,
                            df_mm=eff_src_df,
                            dr_mm=eff_src_dr,
                            jaw_azimuth_deg=eff_jaw_azimuth_deg,
                            board_cal=active_board,
                        ),
                        active_board,
                        limits,
                        target_azimuth_deg=eff_jaw_azimuth_deg,
                    ),
                    11.0,
                ),
                (
                    "lift",
                    src,
                    lift_carry_z_m,
                    eff_src_df,
                    eff_src_dr,
                    solve_square_ik(
                        src,
                        z_offset_m=lift_carry_z_m,
                        seed_deg=pre_grasp,
                        gripper_pct=grip_goal,
                        df_mm=eff_src_df,
                        dr_mm=eff_src_dr,
                        jaw_azimuth_deg=eff_jaw_azimuth_deg,
                        board_cal=active_board,
                    ),
                    min_lift_tip_z_mm,
                ),
                (
                    "lower",
                    dst,
                    place_z_m,
                    0.0,
                    0.0,
                    align_pose_yaw(
                        solve_square_ik(
                            dst,
                            z_offset_m=place_z_m,
                            gripper_pct=grip_goal,
                            jaw_azimuth_deg=eff_jaw_azimuth_deg,
                            board_cal=active_board,
                        ),
                        active_board,
                        limits,
                        target_azimuth_deg=eff_jaw_azimuth_deg,
                    ),
                    11.0,
                ),
                (
                    "retreat_clear",
                    dst,
                    retreat_clear_z_m,
                    0.0,
                    0.0,
                    solve_square_ik(
                        dst,
                        z_offset_m=retreat_clear_z_m,
                        gripper_pct=release_open_pct,
                        jaw_azimuth_deg=eff_jaw_azimuth_deg,
                        board_cal=active_board,
                    ),
                    min_retreat_tip_z_mm,
                ),
            ]
            for p_name, p_sq, p_z, p_df, p_dr, p_pose, p_tip_floor in plan_check_poses:
                ik_e = square_ik_error_mm(p_sq, p_pose, z_offset_m=p_z, df_mm=p_df, dr_mm=p_dr, board_cal=active_board)
                in_lim = all(
                    float(limits[j]["min"]) - 1e-6 <= float(p_pose[j]) <= float(limits[j]["max"]) + 1e-6
                    for j in JOINTS
                )
                tips_p = jaw_tip_clearances_mm(p_pose, board_cal=active_board)
                if not in_lim or ik_e > 2.0 or tips_p["min_tip_z_mm"] < p_tip_floor:
                    pickup_alignment["plan_validation_failed"] = {
                        "phase": p_name,
                        "square": p_sq,
                        "ik_error_mm": round(ik_e, 3),
                        "in_limits": in_lim,
                        "min_tip_z_mm": tips_p["min_tip_z_mm"],
                        "required_tip_z_mm": round(p_tip_floor, 2),
                    }
                    return _abort_pre_grasp("plan_validation", f"unsafe_or_unreachable_pose:{p_name}")
        elif guided:
            descend_approach = align_pose_yaw(descend_approach, active_board, limits)
            if any(approach_bias):
                error_mm = square_ik_error_mm(
                    src, descend_approach, z_offset_m=approach_z_m,
                    df_mm=eff_src_df, dr_mm=eff_src_dr, board_cal=active_board,
                )
                tips = jaw_tip_clearances_mm(descend_approach, board_cal=active_board)
                if not (error_mm <= 2.0 and tips["min_tip_z_mm"] >= GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM):
                    return _abort_pre_grasp("approach", "unsafe_or_unreachable_pose")

        if wrist_active and wrist_observer is not None:
            def abort_open(reason: str) -> dict[str, Any]:
                nonlocal arm_state_known, safe_retract_lift_pose
                arm_state_known = False
                safe_retract_lift_pose = None
                lift_pose = solve_square_ik(
                    src,
                    z_offset_m=pre_grasp_z_m,
                    seed_deg=descend_approach,
                    gripper_pct=open_pct,
                    df_mm=eff_src_df,
                    dr_mm=eff_src_dr,
                    jaw_azimuth_deg=eff_jaw_azimuth_deg,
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
                precise_trim_phases={"descend_approach"} if active_piece_spec is not None else (),
                trim_settle_s=settle_s,
            )
            if isinstance(approach_res, Mapping) and approach_res.get("telemetry_path"):
                telemetry_paths.append(str(approach_res["telemetry_path"]))
            if not _move_ok(approach_res) or _is_estop_active(arm.read_state()):
                return _finalize(ok=False, aborted=True, stage="stage1a_approach", error="aborted_during_approach")
            arm_state_known = True
            grasp_state = "empty"
            safe_retract_lift_pose = pre_grasp
            fresh_hover_bias = _snapshot_fresh_hover_trim_bias(arm, descend_approach, cal)
            directional_bias_cache: dict[tuple[str, int], int] = (
                _extract_settled_directional_trim_bias(
                    approach_res.get("telemetry_path") if isinstance(approach_res, Mapping) else None,
                    cal,
                )
                if fresh_hover_bias is not None
                else {}
            )

            if guided:
                guided_settle_s = max(0.001, GUIDED_PRECLOSE_SETTLE_S / scale)
                max_reacq = min(GUIDED_PRECLOSE_MAX_REACQUIRE, attempts_limit)
                total_reacquire_count = 0

                def _acquire_fresh_preclose(
                    *,
                    last_seq: int | None,
                    allow_z_reacquire: bool,
                ) -> tuple[Any, dict[str, Any], bool]:
                    nonlocal arm_state_known, total_reacquire_count, descend_approach, fresh_hover_bias, directional_bias_cache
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
                    obs = _call_with_optional_piece_spec(
                        wrist_observer.check_preclose_alignment,
                        arm,
                        piece_spec=active_piece_spec,
                        board_cal=active_board,
                        after_mono=time.monotonic(),
                        max_attempts=grip_frames,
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
                                    z_offset_m=approach_z_m + (0.002 if not is_piece_aware else 0.004),
                                    seed_deg=descend_approach,
                                    gripper_pct=open_pct,
                                    df_mm=eff_src_df,
                                    dr_mm=eff_src_dr,
                                    jaw_azimuth_deg=eff_jaw_azimuth_deg,
                                    board_cal=active_board,
                                ),
                                active_board,
                                limits,
                                target_azimuth_deg=eff_jaw_azimuth_deg,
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
                                fresh_hover_bias = _snapshot_fresh_hover_trim_bias(arm, reacq_pose, cal)
                                if fresh_hover_bias is None:
                                    directional_bias_cache.clear()
                                else:
                                    directional_bias_cache.update(
                                        _extract_settled_directional_trim_bias(
                                            r_res.get("telemetry_path") if isinstance(r_res, Mapping) else None,
                                            cal,
                                        )
                                    )
                                reacq_meta["used_z_lift"] = True

                        time.sleep(guided_settle_s)
                        if _is_estop_active(arm.read_state()):
                            return obs, reacq_meta, True
                        obs = _call_with_optional_piece_spec(
                            wrist_observer.check_preclose_alignment,
                            arm,
                            piece_spec=active_piece_spec,
                            board_cal=active_board,
                            after_mono=time.monotonic(),
                            max_attempts=max(grip_frames, 4),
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

                yaw_cur = pawn_alignment(
                    init_pose,
                    active_board,
                    target_azimuth_deg=eff_jaw_azimuth_deg,
                    yaw_tol_deg=eff_jaw_yaw_tol_deg,
                    max_tilt_deg=eff_max_pitch_tilt_deg,
                )
                obs_cur, init_reacq, interrupted = _acquire_fresh_preclose(last_seq=None, allow_z_reacquire=True)
                wrist_align_obs = obs_cur
                pickup_alignment.update(
                    {
                        "tolerance_mm": GUIDED_PRECLOSE_TOL_MM,
                        "yaw_tolerance_deg": eff_jaw_yaw_tol_deg,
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
                    if _bad_wrist_light(obs_cur):
                        pickup_alignment["stop_reason"] = obs_cur.reason
                        return abort_open(obs_cur.reason)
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
                yaw_ok = abs(float(yaw_cur["yaw_deg"])) <= eff_jaw_yaw_tol_deg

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
                    overshoot_retries = 0

                    for step_idx in range(1, max_preclose_steps + 1):
                        need_xy = not xy_ok
                        need_yaw = not yaw_ok
                        pose_before = _extract_pose(arm.read_state())
                        if not _pose_is_complete(pose_before):
                            pickup_alignment["stop_reason"] = "invalid_arm_state"
                            return abort_open("invalid_wrist_alignment_observation")
                        enc_before = _pinch_rel_square_mm(pose_before, src, active_board)
                        yaw_before = float(
                            pawn_alignment(
                                pose_before,
                                active_board,
                                target_azimuth_deg=eff_jaw_azimuth_deg,
                                yaw_tol_deg=eff_jaw_yaw_tol_deg,
                                max_tilt_deg=eff_max_pitch_tilt_deg,
                            )["yaw_deg"]
                        )

                        if need_xy:
                            step_df, step_dr, step_mag, step_gain = _plan_preclose_xy_step(
                                float(obs_cur.df_err_mm),
                                float(obs_cur.dr_err_mm),
                                uncertainty_mm=getattr(obs_cur, "uncertainty_mm", None),
                            )
                            if step_idx == 1 and hasattr(wrist_align_obs, "applied_df_mm"):
                                wrist_align_obs.applied_df_mm = round(step_df, 3)
                                wrist_align_obs.applied_dr_mm = round(step_dr, 3)
                        else:
                            step_df = 0.0
                            step_dr = 0.0
                            step_mag = 0.0
                            step_gain = GUIDED_PRECLOSE_STEP_GAIN

                        old_target = (eff_src_df, eff_src_dr)
                        measured_xy = (enc_before[0], enc_before[1])
                        # Because descend_approach and wrist_preclose_align are settle-trimmed, any
                        # (old_target - measured_xy) delta is non-repeatable quantization/trim residual,
                        # not untrimmed static lag. Plan the next trimmed target directly from measured_xy
                        # so neither overshoot truncation nor residual double-counting distorts the step.
                        if need_xy:
                            cand_df, cand_dr = _preclose_target(
                                measured_xy, measured_xy, (step_df, step_dr)
                            )
                        else:
                            cand_df, cand_dr = measured_xy
                        basis = {
                            "previous_target_mm": [round(x, 3) for x in old_target],
                            "measured_before_mm": [round(x, 3) for x in enc_before[:2]],
                            "planned_travel_mm": [round(cand_df - enc_before[0], 3),
                                                  round(cand_dr - enc_before[1], 3)],
                            "start_basis": "measured_encoder_trimmed",
                        }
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
                                jaw_azimuth_deg=eff_jaw_azimuth_deg,
                                board_cal=active_board,
                            ),
                            active_board,
                            limits,
                            target_azimuth_deg=eff_jaw_azimuth_deg,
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
                        # upward gravity reversal on shoulder/elbow, yaw lag, or prior stall, execute a
                        # trimmed joint-space gravity-consistent windup so wrist_preclose_align descends
                        # cleanly with gravity onto every joint's consistent flank under precise trim.
                        reverse_f = abs(step_df) >= 0.05 and (step_df * approach_sign_f < 0.0)
                        small_f = 0.05 <= abs(step_df) <= GUIDED_PRECLOSE_MAX_STEP_MM + 1e-6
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
                        wind_pose, windup_axes, eff_takeup_mm, wind_z_m = _plan_preclose_windup_pose(
                            src,
                            aligned_approach,
                            pose_before,
                            approach_z_m=approach_z_m,
                            approach_sign_f=approach_sign_f,
                            approach_sign_yaw=approach_sign_yaw,
                            need_windup_f=need_windup_f,
                            need_windup_r=need_windup_r,
                            need_windup_yaw=need_windup_yaw,
                            base_takeup_mm=base_takeup_mm,
                            prev_stalled_yaw=prev_stalled_yaw,
                            neighbors_mm=getattr(src_obs, "neighbors_mm", None),
                            board_cal=active_board,
                            limits=limits,
                        )
                        used_windup = wind_pose is not None
                        if wind_pose is not None:
                            raw_align_segs.append(("wrist_preclose_backlash_windup", wind_pose, 0.55))

                        raw_align_segs.append(("wrist_preclose_align", aligned_approach, 0.65))
                        align_segs_full = _scale_segments(
                            raw_align_segs,
                            pose_before,
                            limits,
                            scale,
                            include_elbow_clearance=False,
                        )
                        # Use arm-only 5-joint segments (leaving open gripper undisturbed at open_pct)
                        # with direction-filtered, post-bias path-validated trim_approach so windup's
                        # upward/opposite-flank trim bias never carries into downward wrist_preclose_align,
                        # and stop at standard tol_ticks=1 to avoid sub-breakaway stick-slip snapping.
                        align_segs = [
                            (phase_name, {j: float(seg_pose[j]) for j in JOINTS[:5]}, dur_s)
                            for phase_name, seg_pose, dur_s in align_segs_full
                        ]
                        align_trim_phases = {"wrist_preclose_align"}
                        align_trim_approach: dict[str, dict[str, float]] = {}
                        step_trim_approach_meta: dict[str, Any] = {}
                        align_df_tgt, align_dr_tgt, _ = _pinch_rel_square_mm(aligned_approach, src, active_board)
                        align_start_pose: Mapping[str, float] = pose_before
                        if used_windup and wind_pose is not None:
                            align_trim_phases.add("wrist_preclose_backlash_windup")
                            wind_clamped = align_segs_full[0][1]
                            wind_hover_bias, wind_caps = _compose_phase_hover_bias(
                                pose_before,
                                wind_clamped,
                                fresh_hover_bias,
                                directional_bias_cache,
                            )
                            wind_app, wind_app_meta = _build_bounded_preclose_trim_approach(
                                src,
                                "wrist_preclose_backlash_windup",
                                pose_before,
                                wind_clamped,
                                wind_hover_bias,
                                approach_z_m=approach_z_m,
                                align_df_mm=align_df_tgt,
                                align_dr_mm=align_dr_tgt,
                                neighbors_mm=getattr(src_obs, "neighbors_mm", None),
                                cal=cal,
                                board_cal=active_board,
                                limits=limits,
                                allow_yaw_offset=bool(need_windup_yaw),
                                caps_raw=wind_caps,
                            )
                            align_trim_approach["wrist_preclose_backlash_windup"] = wind_app
                            step_trim_approach_meta["windup"] = wind_app_meta
                            align_start_pose = wind_clamped

                        align_clamped = align_segs_full[-1][1]
                        align_hover_bias, align_caps = _compose_phase_hover_bias(
                            align_start_pose,
                            align_clamped,
                            fresh_hover_bias,
                            directional_bias_cache,
                        )
                        align_app, align_app_meta = _build_bounded_preclose_trim_approach(
                            src,
                            "wrist_preclose_align",
                            align_start_pose,
                            align_clamped,
                            align_hover_bias,
                            approach_z_m=approach_z_m,
                            align_df_mm=align_df_tgt,
                            align_dr_mm=align_dr_tgt,
                            neighbors_mm=getattr(src_obs, "neighbors_mm", None),
                            cal=cal,
                            board_cal=active_board,
                            limits=limits,
                            allow_yaw_offset=False,
                            caps_raw=align_caps,
                        )
                        align_trim_approach["wrist_preclose_align"] = align_app
                        step_trim_approach_meta["align"] = align_app_meta

                        arm_state_known = False
                        al_res = arm.move_trajectory(
                            align_segs,
                            record=True,
                            hold_end=True,
                            trim_phases=align_trim_phases,
                            trim_approach=align_trim_approach,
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
                        # Always refresh or invalidate hover bias after each alignment move;
                        # if the fresh validated snapshot returns None, never reuse stale bias.
                        fresh_hover_bias = _snapshot_fresh_hover_trim_bias(arm, align_clamped, cal)
                        if fresh_hover_bias is None:
                            directional_bias_cache.clear()
                        else:
                            directional_bias_cache.update(
                                _extract_settled_directional_trim_bias(
                                    al_res.get("telemetry_path") if isinstance(al_res, Mapping) else None,
                                    cal,
                                )
                            )

                        pose_after = _extract_pose(arm.read_state())
                        if not _pose_is_complete(pose_after):
                            pickup_alignment["stop_reason"] = "invalid_arm_state"
                            return abort_open("invalid_wrist_alignment_observation")
                        enc_after = _pinch_rel_square_mm(pose_after, src, active_board)
                        enc_delta_f = enc_after[0] - enc_before[0]
                        enc_delta_r = enc_after[1] - enc_before[1]
                        enc_move_mm = math.hypot(enc_delta_f, enc_delta_r)
                        yaw_after_info = pawn_alignment(
                            pose_after,
                            active_board,
                            target_azimuth_deg=eff_jaw_azimuth_deg,
                            yaw_tol_deg=eff_jaw_yaw_tol_deg,
                            max_tilt_deg=eff_max_pitch_tilt_deg,
                        )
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
                                    "step_gain": round(step_gain, 3),
                                    "commanded_step_mm": [round(step_df, 3), round(step_dr, 3)],
                                    "target_offset_mm": [round(cand_df, 3), round(cand_dr, 3)],
                                    **basis,
                                    "backlash_windup": {
                                        "used": bool(used_windup),
                                        "axes": list(windup_axes),
                                        "takeup_mm": round(eff_takeup_mm, 3) if used_windup else 0.0,
                                        "z_lift_mm": round((wind_z_m - approach_z_m) * 1000.0, 3)
                                        if used_windup
                                        else 0.0,
                                    },
                                    "trim_approach": step_trim_approach_meta,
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
                            if _bad_wrist_light(obs_after):
                                pickup_alignment["stop_reason"] = obs_after.reason
                                return abort_open(obs_after.reason)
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
                        yaw_after_ok = abs(yaw_after) <= eff_jaw_yaw_tol_deg

                        step_rec = {
                            "step": step_idx,
                            "mode": "xy_and_yaw" if need_xy else "yaw_only",
                            "step_gain": round(step_gain, 3),
                            "commanded_step_mm": [round(step_df, 3), round(step_dr, 3)],
                            "target_offset_mm": [round(cand_df, 3), round(cand_dr, 3)],
                            **basis,
                            "backlash_windup": {
                                "used": bool(used_windup),
                                "axes": list(windup_axes),
                                "takeup_mm": round(eff_takeup_mm, 3) if used_windup else 0.0,
                                "z_lift_mm": round((wind_z_m - approach_z_m) * 1000.0, 3) if used_windup else 0.0,
                            },
                            "trim_approach": step_trim_approach_meta,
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
                                crossed_zero = (
                                    (float(obs_cur.df_err_mm) * float(obs_after.df_err_mm) < 0.0)
                                    or (float(obs_cur.dr_err_mm) * float(obs_after.dr_err_mm) < 0.0)
                                )
                                if enc_stalled and stall_retries < 1 and step_idx < max_preclose_steps:
                                    stall_retries += 1
                                    prev_stalled_f = abs(step_df) >= 0.2 and abs(enc_delta_f) < 0.35 * abs(step_df)
                                    prev_stalled_r = abs(step_dr) >= 0.2 and abs(enc_delta_r) < 0.35 * abs(step_dr)
                                    if not (prev_stalled_f or prev_stalled_r):
                                        prev_stalled_f = abs(step_df) >= 0.2
                                        prev_stalled_r = abs(step_dr) >= 0.2
                                elif (
                                    active_piece_spec is not None
                                    and crossed_zero
                                    and err_after <= 2.2
                                    and overshoot_retries < 1
                                    and step_idx < max_preclose_steps
                                ):
                                    overshoot_retries += 1
                                    prev_stalled_f = False
                                    prev_stalled_r = False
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
                jaw_azimuth_deg=eff_jaw_azimuth_deg,
                board_cal=active_board,
            )
            if guided:
                descend = align_pose_yaw(
                    descend, active_board, limits, target_azimuth_deg=eff_jaw_azimuth_deg
                )
            grasp = {**descend, "gripper": grip_goal}
            lift = solve_square_ik(
                src,
                z_offset_m=lift_carry_z_m,
                seed_deg=grasp,
                gripper_pct=grip_goal,
                df_mm=eff_src_df,
                dr_mm=eff_src_dr,
                jaw_azimuth_deg=eff_jaw_azimuth_deg,
                board_cal=active_board,
            )
            if guided:
                pickup_alignment["planned"] = pawn_alignment(
                    descend,
                    active_board,
                    target_azimuth_deg=eff_jaw_azimuth_deg,
                    yaw_tol_deg=eff_jaw_yaw_tol_deg,
                    max_tilt_deg=eff_max_pitch_tilt_deg,
                )
                if not pickup_alignment["planned"]["aligned"]:
                    return abort_open("planned_jaw_misaligned")
                from .grasp_tracking import VerticalDescentConfig, plan_vertical_descent

                hover = _extract_pose(arm.read_state())
                # Encoder readback after the open-jaw descent was 1.74–2.17 mm
                # low on F1 and D2. Approach from above the desired contact
                # height and still verify against the original physical target.
                approach_bias_m = 0.0015
                if bench_profile == "pawn-first-rank-1218-v2" and src == "D1":
                    # Use the calibrated CenterPiece height on D1. With the
                    # extra 0.5 mm the Dec 21 closes settled at 18.87/18.88 mm
                    # and 2115/2114 counts. Keep the 17 mm measured floor.
                    approach_bias_m = 0.0
                vertical_cfg = (
                    VerticalDescentConfig(
                        max_descent_mm=65.0,
                        max_bend_delta_deg=45.0,
                        min_gripper_pct=max(22.0, open_pct - 4.0),
                        target_jaw_azimuth_deg=eff_jaw_azimuth_deg,
                        jaw_yaw_tol_deg=eff_jaw_yaw_tol_deg,
                        max_pitch_tilt_deg=eff_max_pitch_tilt_deg,
                        max_ik_error_mm=0.6 if active_piece_spec.is_non_pawn else 0.15,
                        max_command_z_offset_mm=9.0 if active_piece_spec.is_non_pawn else 5.0,
                    )
                    if active_piece_spec is not None
                    else None
                )
                vertical = plan_vertical_descent(
                    src, grasp_z_m + approach_bias_m, hover, descend_approach,
                    board_cal=active_board, limits=limits, config=vertical_cfg,
                )
                pickup_alignment["descent"] = {
                    "approach_bias_mm": approach_bias_m * 1000,
                    "reason": vertical.reason, "min_tip_z_mm": vertical.min_tip_z_mm,
                    "hover_residual_deg": vertical.hover_residual_deg,
                    "max_lateral_bow_mm": vertical.max_desired_lateral_bow_mm,
                }
                if not vertical.ok:
                    return abort_open("vertical_descent:" + vertical.reason)
                # Use the checked bend command while moving. Settle and verify
                # against the original desired pose, never the biased command.
                descend = vertical.desired_pose
                bend = {j: descend[j] for j in vertical.bend_targets}
                if center_piece:
                    approach_bend = {j: float(vertical.bend_targets[j]) for j in vertical.bend_targets}
                else:
                    approach_bend, trim_carry_meta = _carry_hover_trim_into_descent(
                        src,
                        grasp_z_m + approach_bias_m,
                        hover,
                        descend_approach,
                        vertical,
                        arm,
                        cal,
                        active_board,
                        limits,
                        vertical_config=vertical_cfg,
                    )
                    pickup_alignment["descent"]["hover_trim_carried"] = trim_carry_meta["hover_trim_carried"]
                    pickup_alignment["descent"]["hover_trim_reason"] = trim_carry_meta["hover_trim_reason"]
                    pickup_alignment["descent"]["min_tip_z_mm"] = trim_carry_meta["min_tip_z_mm"]
                pickup_alignment["descent"]["approach_bias_deg"] = {
                    j: round(approach_bend[j] - bend[j], 4) for j in bend
                }
                arm_state_known = False
                down = arm.move_trajectory(
                    [("descend_to_grasp", bend, 1.55 / min(1.0, scale))],
                    record=True, hold_end=True, trim_phases={"descend_to_grasp"}, trim_settle_s=settle_s,
                    precise_trim_phases={"descend_to_grasp"} if active_piece_spec is not None else (),
                    trim_approach={"descend_to_grasp": approach_bend},
                )
                if down.get("telemetry_path"):
                    telemetry_paths.append(str(down["telemetry_path"]))
                if not _move_ok(down) or _is_estop_active(arm.read_state()):
                    return _finalize(ok=False, aborted=True, stage="descend", error="interrupted")
                arm_state_known = True
                settled = _extract_pose(arm.read_state())
                pickup_alignment["measured"] = pawn_alignment(
                    settled,
                    active_board,
                    target_azimuth_deg=eff_jaw_azimuth_deg,
                    yaw_tol_deg=eff_jaw_yaw_tol_deg,
                    max_tilt_deg=eff_max_pitch_tilt_deg,
                )
                measured_center = pinch_board_mm(settled, active_board)
                intended_center = pinch_board_mm(descend, active_board)
                xy_error = math.dist(measured_center[:2], intended_center[:2])
                pickup_alignment["target_contact_height_mm"] = grasp_z_m * 1000.0
                pickup_alignment["descent_target_mm"] = intended_center[2]
                z_error = measured_center[2] - grasp_z_m * 1000.0
                pickup_alignment.update(center_error_mm=xy_error, height_error_mm=z_error)
                pickup_alignment["pinch_height_mm"] = measured_center[2]
                if not (xy_error <= 1.5 and abs(z_error) <= 2.5 and measured_center[2] >= min_pinch_height_mm):
                    return abort_open("unconfirmed_pinch_center")
                if not pickup_alignment["measured"]["aligned"]:
                    return abort_open("measured_jaw_misaligned")
                # Preserve the settled arm pose. Slow down before the observed
                # contact range and keep a nonzero aperture throughout carry.
                arm_state_known = False
                grasp_state = "unknown"
                pre_close_grip = (
                    min(open_pct, max(10.0, grip_goal + 5.0))
                    if is_piece_aware
                    else min(10.0, open_pct)
                )
                close = arm.move_trajectory(
                    [("grasp_approach", {"gripper": pre_close_grip}, 1.1 / min(1, scale)),
                     ("grasp_close", {"gripper": grip_goal}, 1.8 / min(1, scale))],
                    record=True, hold_end=True,
                )
                if close.get("telemetry_path"):
                    telemetry_paths.append(str(close["telemetry_path"]))
                if not _move_ok(close) or _is_estop_active(arm.read_state()):
                    return _finalize(ok=False, aborted=True, stage="grasp_close", error="interrupted")
                # Allow UVC auto-exposure and jaw mechanics to settle after closing onto the piece.
                pre_lift_settle_s = (
                    max(settle_s, 0.35 / scale)
                    if (bench_profile == "pawn-first-rank-1218-v2" or active_piece_spec is not None)
                    else settle_s
                )
                time.sleep(pre_lift_settle_s)
                closed = arm.read_state()
                if _is_estop_active(closed):
                    return _finalize(ok=False, aborted=True, stage="grasp_close", error="interrupted")
                if center_piece:
                    center_xy = active_board.world_to_board_mm(
                        active_board.square_center_world(src), anchor_square="center")
                    pinch = pinch_board_mm(_extract_pose(closed), active_board)
                    # Same grasp and board location. Cancel local kinematic bias by
                    # translating the measured pinch by the negative pawn error.
                    residual = (pinch[0]-center_xy[0]-src_df, pinch[1]-center_xy[1]-src_dr)
                    pickup_alignment["center_residual_mm"] = residual
                pickup_alignment["opening_pct"] = _extract_pose(closed)["gripper"]
                gap = pickup_alignment["opening_pct"]
                # Motor lag alone can leave an apparent gap. Require visual
                # evidence of a piece in the pinch before any upward motion.
                contact = None
                if is_piece_aware and active_piece_spec is not None:
                    required_gap = max(
                        float(active_piece_spec.held_aperture_min_pct),
                        grip_goal + float(active_piece_spec.min_retained_gap_margin_pct),
                    )
                    max_allowed_gap = float(active_piece_spec.held_aperture_max_pct)
                else:
                    required_gap = 6.63 if center_piece else grip_goal + 0.5
                    max_allowed_gap = 100.0
                # At the two nearest rejected counts, distinguish a transient
                # reading from a sustained narrow grasp while the piece is still
                # supported. Do not squeeze again or round a slipping grip up.
                jaw_cal = cal["gripper"]
                tick_pct = 100.0 / (jaw_cal.range_max - jaw_cal.range_min)
                if not center_piece and required_gap - 2 * tick_pct <= gap < required_gap:
                    samples = [gap]
                    pickup_alignment["opening_recheck_pct"] = samples
                    for _ in range(2):
                        time.sleep(settle_s)
                        sample = arm.read_state()
                        if _is_estop_active(sample):
                            return _finalize(ok=False, aborted=True, stage="grasp_close", error="interrupted")
                        samples.append(_extract_pose(sample)["gripper"])
                    # Require both independent reads to clear the margin. A
                    # single noisy high reading must not turn into a lift.
                    if all(required_gap <= v <= max_allowed_gap for v in samples[1:]):
                        gap = samples[-1]
                        pickup_alignment["opening_pct"] = gap
                if required_gap <= gap <= max_allowed_gap:
                    contact = _call_with_optional_piece_spec(
                        wrist_observer.verify_grasp_after_lift,
                        arm,
                        piece_spec=active_piece_spec,
                        board_cal=active_board,
                        held_gripper_pct=gap,
                        after_mono=time.monotonic(),
                        max_attempts=grip_frames,
                        save_dir=ev_dir,
                    )
                    pickup_alignment["before_lift"] = _serialize_obs(contact)
                    if _is_estop_active(arm.read_state()):
                        return _finalize(ok=False, aborted=True, stage="grasp_close", error="interrupted")
                if contact is None or not (contact.ok and contact.held):
                    opened = arm.move_trajectory([("release_miss", {"gripper": release_open_pct}, 1.1 / scale)],
                                                 record=True, hold_end=True)
                    if opened.get("telemetry_path"):
                        telemetry_paths.append(str(opened["telemetry_path"]))
                    if _move_ok(opened) and not _is_estop_active(arm.read_state()):
                        _safe_retract_to_park(arm, rest_pose, limits, scale, return_to_park,
                                              telemetry_paths, lift_pose=pre_grasp)
                    error = (
                        "aperture_above_piece_max"
                        if (contact is None and gap > max_allowed_gap)
                        else ("no_retained_opening" if contact is None else "unconfirmed_contact")
                    )
                    if _bad_wrist_light(contact):
                        error = contact.reason
                    return _finalize(ok=False, aborted=True, stage="grasp_close", error=error)
                report_grasp("contact", gap, grasp_z_m)
                pickup = [("lift", lift, 1.5)]
            else:
                pickup = [("descend_to_grasp", descend, 1.3), ("grasp_close", grasp, 1.1), ("lift", lift, 1.5)]
            grasp_segments = _scale_segments(pickup, _extract_pose(arm.read_state()), limits, scale)
            arm_state_known = False
            grasp_state = "unknown"
            safe_retract_lift_pose = None
            pick_res = arm.move_trajectory(
                grasp_segments, record=True, hold_end=True,
                trim_phases={"descend_to_grasp", "lift"} if active_piece_spec is not None else {"descend_to_grasp"},
                precise_trim_phases={"lift"} if active_piece_spec is not None else (),
                trim_settle_s=settle_s,
            )
        else:
            descend = solve_square_ik(
                src,
                z_offset_m=grasp_z_m,
                seed_deg=descend_approach,
                gripper_pct=open_pct,
                df_mm=eff_src_df,
                dr_mm=eff_src_dr,
                jaw_azimuth_deg=eff_jaw_azimuth_deg,
                board_cal=active_board,
            )
            grasp = {**descend, "gripper": grip_goal}
            lift = solve_square_ik(
                src,
                z_offset_m=lift_carry_z_m,
                seed_deg=grasp,
                gripper_pct=grip_goal,
                df_mm=eff_src_df,
                dr_mm=eff_src_dr,
                jaw_azimuth_deg=eff_jaw_azimuth_deg,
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
        if guided and bench_profile == "pawn-first-rank-1218-v2":
            # The last lift sample is still tracking the goal. Allow the
            # wrist and auto exposure to settle before reading the aperture
            # and starting the fresh-frame window. No carry during settling.
            time.sleep(0.6)
        after_lift_state = arm.read_state()
        if _is_estop_active(after_lift_state):
            return _finalize(ok=False, aborted=True, stage="pickup_verify", error="interrupted")
        after_lift_pose = _extract_pose(after_lift_state)
        held_gripper_pct = float(after_lift_pose["gripper"])
        if wrist_active and wrist_observer is not None:
            # Re-meter only a stationary, loaded post-lift check on the
            # calibrated bench. No extra grip commands or motion retries.
            reference = None
            if guided and is_piece_aware and active_piece_spec is not None and contact is not None and contact.ok and contact.held:
                from .wrist_observer import LiftReference

                wr_cal_live = getattr(wrist_observer, "calibration", None)
                contact_pose_ref = {**after_lift_pose, "gripper": float(pickup_alignment["opening_pct"])}
                reference = LiftReference.from_contact(
                    contact_pose_ref, contact, cal=wr_cal_live, piece_spec=active_piece_spec
                )
            elif guided and bench_profile == "pawn-first-rank-1218-v2" and contact is not None:
                contact_diag = getattr(contact, "diagnostics", None) or {}
                wr_cal_live = getattr(wrist_observer, "calibration", None)
                neutral_ref_ok = (
                    contact_diag.get("pad_mode") == "neutral"
                    and wr_cal_live is not None
                    and wr_cal_live.neutral_lift_ref_min_pct <= held_gripper_pct <= wr_cal_live.neutral_lift_ref_max_pct
                )
                if ((6.5 <= held_gripper_pct <= 6.8 or neutral_ref_ok)
                        and abs(pickup_alignment["opening_pct"] - held_gripper_pct) <= .1
                        and contact.ok and contact.held and contact.grip_type == "plinth"):
                    from .wrist_observer import LiftReference
                    reference = LiftReference.from_contact(after_lift_pose, contact, cal=wr_cal_live)
            wrist_grasp_obs = _call_with_optional_piece_spec(
                wrist_observer.verify_grasp_after_lift,
                arm,
                piece_spec=active_piece_spec,
                board_cal=active_board,
                held_gripper_pct=held_gripper_pct,
                after_mono=time.monotonic(),
                max_attempts=grip_frames,
                save_dir=ev_dir,
                **({"lift_reference": reference} if reference else {}),
            )
            if guided:
                state = arm.read_state()
                if _is_estop_active(state):
                    return _finalize(ok=False, aborted=True, stage="pickup_verify", error="interrupted")
                verification = getattr(wrist_grasp_obs, "diagnostics", {}) or {}
                if verification.get("remeter") == "confirmed":
                    current = _extract_pose(state)
                    if reference is None or not _is_arm_awake(state) or not reference.matches(current):
                        pickup_alignment["wrist_recovery"] = "pose_changed"
                        return _finalize(ok=False, aborted=True, stage="pickup_verify", error="unconfirmed_hold")
                    after_lift_pose = current
                    held_gripper_pct = current["gripper"]
                    pickup_alignment["wrist_recovery"] = "confirmed_stationary"
                elif _bad_wrist_light(wrist_grasp_obs):
                    pickup_alignment["wrist_recovery"] = "unresolved_possible_load"
            wrist_says_empty = bool(getattr(wrist_grasp_obs, "ok", False) and not getattr(wrist_grasp_obs, "held", False))
            wrist_confirms_held = bool(getattr(wrist_grasp_obs, "ok", False) and getattr(wrist_grasp_obs, "held", False))
            if guided and getattr(wrist_grasp_obs, "reason", "") == "piece_slipped_in_grasp":
                return _finalize(ok=False, aborted=True, stage="pickup_verify", error="piece_slipped_in_grasp")
            if guided and _bad_wrist_light(wrist_grasp_obs):
                return _finalize(ok=False, aborted=True, stage="pickup_verify", error=wrist_grasp_obs.reason)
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
            if not pickup_alignment["lift_tip_z_mm"] > min_lift_tip_z_mm:
                return _finalize(ok=False, aborted=True, stage="pickup_verify", error="insufficient_lift")
        grasp_state = "held"
        if wrist_active and wrist_observer is not None and wrist_confirms_held:
            report_grasp("lift", held_gripper_pct, grasp_z_m)
        carry = solve_square_ik(
            dst,
            z_offset_m=lift_carry_z_m,
            seed_deg=lift,
            gripper_pct=grip_goal,
            jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
            board_cal=active_board,
        )
        pre_place_inspect = solve_square_ik(
            dst,
            z_offset_m=inspect_z_m,
            seed_deg=carry,
            gripper_pct=grip_goal,
            jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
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
                if center_piece:
                    # D1 spans a dark board and bright worktop. Start a new
                    # exposure window after settling, retaining all light gates.
                    time.sleep(0.65)
                    check = arm.read_state()
                    is_neutral_pad = any(
                        (getattr(obs, "diagnostics", None) or {}).get("pad_mode") == "neutral"
                        for obs in (contact, wrist_grasp_obs)
                    )
                    wr_cal_live = getattr(wrist_observer, "calibration", None)
                    if active_piece_spec is not None:
                        ap_min = float(active_piece_spec.held_aperture_min_pct)
                        ap_max = float(active_piece_spec.held_aperture_max_pct)
                    elif is_neutral_pad and wr_cal_live is not None:
                        ap_min = float(wr_cal_live.neutral_lift_ref_min_pct)
                        ap_max = float(wr_cal_live.neutral_lift_ref_max_pct)
                    else:
                        ap_min, ap_max = 6.5, 6.8
                    if _is_estop_active(check) or not ap_min <= _extract_pose(check)["gripper"] <= ap_max:
                        return _finalize(ok=False, aborted=True, stage="in_hand_verify", error="unconfirmed_hold")
                _in_hand_fn = (
                    wrist_observer.measure_in_hand_offset_for_piece
                    if (
                        active_piece_spec is not None
                        and hasattr(wrist_observer, "measure_in_hand_offset_for_piece")
                    )
                    else wrist_observer.measure_in_hand_offset
                )
                wrist_in_hand_obs = _call_with_optional_piece_spec(
                    _in_hand_fn,
                    arm,
                    piece_spec=active_piece_spec,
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

                # Loss of light can mimic an empty gripper or a different grip.
                # Never use that evidence to fold, descend, or select a fallback.
                # Exception: when shadow-path carry_dst passes clean-frame, finger,
                # bilateral-contact, and perturbation checks and only loses direct
                # contrast behind the rim (e.g. background neighbor at z=105 mm),
                # descend once to pre_place_inspect (z=32 mm) over the empty dst.
                if guided and _bad_wrist_light(wrist_in_hand_obs) and not _is_carry_bg_rim_occlusion(wrist_in_hand_obs):
                    return _finalize(ok=False, aborted=True, stage="in_hand_verify", error=wrist_in_hand_obs.reason)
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

                    wrist_in_hand_obs = _call_with_optional_piece_spec(
                        _in_hand_fn,
                        arm,
                        piece_spec=active_piece_spec,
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
                    if guided and _bad_wrist_light(wrist_in_hand_obs):
                        return _finalize(ok=False, aborted=True, stage="in_hand_verify", error=wrist_in_hand_obs.reason)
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
                        z_offset_m=lift_carry_z_m,
                        seed_deg=carry,
                        gripper_pct=grip_goal,
                        df_mm=0.0,
                        dr_mm=shift_dr,
                        jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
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

                    wrist_in_hand_obs = _call_with_optional_piece_spec(
                        _in_hand_fn,
                        arm,
                        piece_spec=active_piece_spec,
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
                if guided and _bad_wrist_light(wrist_in_hand_obs):
                    return _finalize(ok=False, aborted=True, stage="in_hand_verify", error=wrist_in_hand_obs.reason)
                wih_ok = bool(
                    getattr(wrist_in_hand_obs, "ok", False)
                    and getattr(wrist_in_hand_obs, "pawn_detected", False)
                    and not getattr(wrist_in_hand_obs, "occluded", False)
                )
                if wih_ok:
                    report_grasp("in_hand", held_gripper_pct, grasp_z_m)
                    raw_comp_df = -float(wrist_in_hand_obs.held_df_mm)
                    raw_comp_dr = -float(wrist_in_hand_obs.held_dr_mm)
                    raw_pz = float(getattr(wrist_in_hand_obs, "place_z_adjust_mm", 0.0))
                    if math.isfinite(raw_comp_df) and math.isfinite(raw_comp_dr):
                        comp_df_mm = max(-MAX_IN_HAND_COMP_MM, min(MAX_IN_HAND_COMP_MM, raw_comp_df))
                        comp_dr_mm = max(-MAX_IN_HAND_COMP_MM, min(MAX_IN_HAND_COMP_MM, raw_comp_dr))
                        # Preserve the bounded candidate even if the release policy withholds XY.
                        proposed_xy = (comp_df_mm, comp_dr_mm)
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
                            elif profile is not None:
                                # Replace lateral wrist inference only for a matching grasp.
                                # Preserve the wrist height allowance and raw observation.
                                is_neutral_pad = any(
                                    (getattr(obs, "diagnostics", None) or {}).get("pad_mode") == "neutral"
                                    for obs in (contact, wrist_grasp_obs)
                                )
                                expected_grip_pct = (
                                    float(profile["neutral_held_gripper_pct"])
                                    if is_neutral_pad and profile.get("neutral_held_gripper_pct") is not None
                                    else float(profile["held_gripper_pct"])
                                )
                                if (models in ({"plinth"}, {"waist"}) and held_gripper_pct is not None
                                        and abs(held_gripper_pct - expected_grip_pct) <= 0.3):
                                    base_df, base_dr = profile["shift_mm"]
                                    profile_base_shift_mm = [round(base_df, 3), round(base_dr, 3)]
                                    nominal_held = profile.get("nominal_held_mm")
                                    if (
                                        nominal_held is not None
                                        and math.isfinite(float(wrist_in_hand_obs.held_df_mm))
                                        and math.isfinite(float(wrist_in_hand_obs.held_dr_mm))
                                    ):
                                        delta_df = max(
                                            -MAX_PROFILE_WRIST_DELTA_MM,
                                            min(MAX_PROFILE_WRIST_DELTA_MM, float(nominal_held[0]) - float(wrist_in_hand_obs.held_df_mm)),
                                        )
                                        delta_dr = max(
                                            -MAX_PROFILE_WRIST_DELTA_MM,
                                            min(MAX_PROFILE_WRIST_DELTA_MM, float(nominal_held[1]) - float(wrist_in_hand_obs.held_dr_mm)),
                                        )
                                        comb_df = base_df + delta_df
                                        comb_dr = base_dr + delta_dr
                                        comb_dist = math.hypot(comb_df, comb_dr)
                                        comb_clamped = False
                                        if comb_dist > MAX_COMBINED_PROFILE_SHIFT_MM:
                                            gain = MAX_COMBINED_PROFILE_SHIFT_MM / comb_dist
                                            comb_df *= gain
                                            comb_dr *= gain
                                            comb_clamped = True
                                        comp_df_mm, comp_dr_mm = comb_df, comb_dr
                                        profile_in_hand_delta_mm = [round(delta_df, 3), round(delta_dr, 3)]
                                        compensation_clamped = bool(profile["clamped"] or comb_clamped)
                                        compensation_source = "release_profile"
                                        compensation_reason = "route_residual_plus_wrist"
                                    else:
                                        comp_df_mm, comp_dr_mm = base_df, base_dr
                                        compensation_clamped = profile["clamped"]
                                        compensation_source = "release_profile"
                                        compensation_reason = "route_residual"
                                else:
                                    comp_df_mm = comp_dr_mm = 0.0
                                    compensation_applied = place_z_adjust_mm > 0.0
                                    compensation_clamped = False
                                    compensation_reason = "release_profile_grip_mismatch"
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
                        # Preserve the bounded candidate even if the release policy withholds XY.
                        proposed_xy = (comp_df_mm, comp_dr_mm)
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

        if center_piece:
            # Preserve the measured height policy and withhold uncertain XY.
            comp_df_mm = comp_dr_mm = 0.
            compensation_reason = "center_nominal"
            compensation_clamped = False
            if center_start:
                pickup_alignment["center_start"] = center_start
                residual = tuple(a+b for a,b in zip(residual, D1_STARTS[center_start]))
            else:
                # D1 releases landed +1.20, +1.94 and +3.21 mm along
                # rank. Remove 0.75 mm within the same clearance envelope.
                pickup_alignment["release_rank_bias_mm"] = CENTER_RANK_BIAS_MM[src]
                residual = (residual[0], residual[1] + CENTER_RANK_BIAS_MM[src])
            length = math.hypot(*residual)
            if 6 < length <= 9:
                residual = tuple(v*6/length for v in residual)
                compensation_clamped = True
            if (not grip_conflict and math.hypot(*residual) <= 6.000001
                    and not _evaluate_neighbor_clearance(dst, *residual, bystanders, active_board)["collision_risk"]):
                comp_df_mm, comp_dr_mm = residual
                compensation_reason = "center_relative_to_contact"
            place_df_mm, place_dr_mm = comp_df_mm, comp_dr_mm
            compensation_applied = bool(place_df_mm or place_dr_mm or place_z_adjust_mm)
        # Stage 3: Compensated release & park.
        eff_place_z_m = place_z_m + (place_z_adjust_mm / 1000.0)
        align_z_m = approach_z_m if place_seed_pose is carry else inspect_z_m
        pre_lower = solve_square_ik(
            dst,
            z_offset_m=align_z_m,
            seed_deg=place_seed_pose,
            gripper_pct=grip_goal,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
            board_cal=active_board,
        )
        lower = solve_square_ik(
            dst,
            z_offset_m=eff_place_z_m,
            seed_deg=pre_lower,
            gripper_pct=grip_goal,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
            board_cal=active_board,
        )
        release = {**lower, "gripper": release_open_pct}
        retreat_clear = solve_square_ik(
            dst,
            z_offset_m=retreat_clear_z_m,
            seed_deg=release,
            gripper_pct=release_open_pct,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
            board_cal=active_board,
        )
        retreat = solve_square_ik(
            dst,
            z_offset_m=retreat_z_m,
            seed_deg=retreat_clear,
            gripper_pct=release_open_pct,
            df_mm=place_df_mm,
            dr_mm=place_dr_mm,
            jaw_azimuth_deg=eff_place_jaw_azimuth_deg,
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
            planned = pawn_alignment(
                lower,
                active_board,
                target_azimuth_deg=eff_place_jaw_azimuth_deg,
                yaw_tol_deg=eff_jaw_yaw_tol_deg,
                max_tilt_deg=eff_max_pitch_tilt_deg,
            )
            placement_alignment["planned"] = planned
            if near["collision_risk"]:
                return _finalize(ok=False, aborted=True, stage="before_place", error="invalid_release_target")
            lowering = arm.move_trajectory(
                place_segments[:release_index], record=True, hold_end=True,
                trim_phases={"align_above_place", "lower_to_place"},
                precise_trim_phases={"lower_to_place"} if active_piece_spec is not None else (),
                trim_settle_s=settle_s,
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
            alignment = pawn_alignment(
                actual,
                active_board,
                target_azimuth_deg=eff_place_jaw_azimuth_deg,
                yaw_tol_deg=eff_jaw_yaw_tol_deg,
                max_tilt_deg=eff_max_pitch_tilt_deg,
            )
            placement_alignment.update(
                measured=alignment, center_error_mm=xy_error, height_error_mm=z_error,
                opening_pct=actual["gripper"], expected_mm=expected, measured_mm=observed,
            )
            if not (
                abs(alignment["yaw_deg"] - planned["yaw_deg"]) <= eff_jaw_yaw_tol_deg
                and abs(alignment["tilt_deg"] - planned["tilt_deg"]) <= 2.5
                and xy_error <= 1.5 and abs(z_error) <= 2.5
                and actual["gripper"] >= MIN_HELD_GRIPPER_PCT
            ):
                return _finalize(ok=False, aborted=True, stage="lower_to_place", error="unconfirmed_release_pose")
            # Preserve the settled arm targets throughout both opening steps.
            report_grasp()
            relax_grip = (
                min(release_open_pct, max(11.0, actual["gripper"] + 5.0))
                if is_piece_aware
                else min(11.0, release_open_pct)
            )
            opening = arm.move_trajectory(
                [
                    ("release_relax", {"gripper": relax_grip}, 1.2 / scale),
                    ("release_open", {"gripper": release_open_pct}, 1.5 / scale),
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
            if not gap >= max(release_open_pct - 2.0, actual["gripper"] + 3.0):
                return _finalize(ok=False, aborted=True, stage="release_open", error="unconfirmed_opening")
            place_segments = place_segments[release_index + 1:]
        grasp_state = "unknown"
        if guided:
            unfold_idx = next(
                (i for i, seg in enumerate(place_segments) if seg[0] == "unfold_return"),
                len(place_segments),
            )
            retreat_segments = place_segments[:unfold_idx]
            exit_segments = place_segments[unfold_idx:]
            if retreat_segments:
                retreat_res = arm.move_trajectory(
                    retreat_segments,
                    record=True,
                    hold_end=True,
                    trim_phases={"retreat_clear", "retreat"},
                    trim_settle_s=settle_s,
                )
                if isinstance(retreat_res, Mapping) and retreat_res.get("telemetry_path"):
                    telemetry_paths.append(str(retreat_res["telemetry_path"]))
                retreat_state = arm.read_state()
                if not _move_ok(retreat_res) or _is_estop_active(retreat_state):
                    return _finalize(ok=False, aborted=True, stage="retreat_clearance", error="aborted_during_retreat")
                retreat_pose = _extract_pose(retreat_state)
                if not (
                    _pose_is_complete(retreat_pose)
                    and all(
                        type(retreat_pose[j]) is not bool
                        and isinstance(retreat_pose[j], (int, float))
                        and math.isfinite(float(retreat_pose[j]))
                        for j in JOINTS
                    )
                ):
                    return _finalize(
                        ok=False,
                        aborted=True,
                        stage="retreat_clearance",
                        error="unconfirmed_retreat_pose",
                    )
                retreat_pinch = pinch_board_mm(retreat_pose, active_board)
                retreat_tip_z = float(
                    jaw_tip_clearances_mm(retreat_pose, board_cal=active_board)["min_tip_z_mm"]
                )
                retreat_opening = float(retreat_pose["gripper"])
                if not (
                    all(math.isfinite(float(v)) for v in retreat_pinch)
                    and math.isfinite(retreat_tip_z)
                    and math.isfinite(retreat_opening)
                ):
                    return _finalize(
                        ok=False,
                        aborted=True,
                        stage="retreat_clearance",
                        error="unconfirmed_retreat_pose",
                    )
                placement_alignment["retreat_pinch_z_mm"] = round(float(retreat_pinch[2]), 3)
                placement_alignment["retreat_tip_z_mm"] = round(retreat_tip_z, 3)
                placement_alignment["retreat_opening_pct"] = round(retreat_opening, 3)
                # Empty open jaws retreating over the placed piece must clear the piece crown height.
                if not (
                    retreat_tip_z > min_retreat_tip_z_mm
                    and retreat_opening >= max(release_open_pct - 2.0, MIN_HELD_GRIPPER_PCT + 3.0)
                ):
                    return _finalize(
                        ok=False,
                        aborted=True,
                        stage="retreat_clearance",
                        error="insufficient_retreat_clearance",
                    )
            place_res = (
                arm.move_trajectory(
                    exit_segments,
                    record=True,
                    hold_end=True,
                    trim_phases=set(),
                    trim_settle_s=settle_s,
                )
                if exit_segments
                else {"ok": True, "aborted": False}
            )
        else:
            place_res = arm.move_trajectory(
                place_segments,
                record=True,
                hold_end=True,
                trim_phases={"align_above_place", "lower_to_place", "retreat_clear", "retreat"},
                trim_settle_s=settle_s,
            )
        if isinstance(place_res, Mapping) and place_res.get("telemetry_path"):
            telemetry_paths.append(str(place_res["telemetry_path"]))
        if not _move_ok(place_res) or _is_estop_active(arm.read_state()):
            return _finalize(ok=False, aborted=True, stage="stage3_place", error="aborted_during_place")

        arm_state_known = True
        grasp_state = "empty"
        report_grasp()
        safe_retract_lift_pose = None
        if return_to_park:
            _sleep_if_supported(arm, soft_ramp_s=1.2)

        # Stage 4: Independent calibrated overhead post-release verification & structured trial receipt.
        post_verify = _call_with_optional_piece_spec(
            observer.verify_post_release,
            src,
            dst,
            piece_spec=active_piece_spec,
            before_neighbors_mm=bystanders,
            **({"center_piece": True} if center_piece else {}),
            save_dir=ev_dir,
        )
        required = ("to_occupied", "neighbors_undisturbed")
        if not center_piece:
            required += ("from_empty",)
        if not isinstance(post_verify, Mapping) or not post_verify.get("ok") or (
            guided and not all(post_verify.get(k) is True for k in required)
        ):
            return _finalize(
                ok=False, aborted=False, stage="post_release_verification", error="unverified_transfer"
            )
        if auto_center:
            def _post_err_mm(pv: Mapping[str, Any]) -> float | None:
                raw = pv.get("to_error_mm")
                if type(raw) in (int, float) and math.isfinite(raw):
                    return float(raw)
                df, dr = pv.get("to_df_mm"), pv.get("to_dr_mm")
                if (
                    type(df) in (int, float) and math.isfinite(df)
                    and type(dr) in (int, float) and math.isfinite(dr)
                ):
                    return math.hypot(float(df), float(dr))
                return None

            init_err = _post_err_mm(post_verify)
            passes: list[dict[str, Any]] = []
            if init_err is None:
                centering_summary = {
                    "enabled": True,
                    "status": "unmeasured",
                    "attempts": 0,
                    "initial_error_mm": None,
                    "final_error_mm": None,
                    "passes": passes,
                }
            elif init_err <= AUTO_CENTER_TOL_MM:
                centering_summary = {
                    "enabled": True,
                    "status": "inside",
                    "attempts": 0,
                    "initial_error_mm": round(init_err, 3),
                    "final_error_mm": round(init_err, 3),
                    "passes": passes,
                }
            elif init_err > AUTO_CENTER_MAX_RADIUS_MM:
                centering_summary = {
                    "enabled": True,
                    "status": "outside_band",
                    "attempts": 0,
                    "initial_error_mm": round(init_err, 3),
                    "final_error_mm": round(init_err, 3),
                    "passes": passes,
                }
            else:
                cur_err = init_err
                status_label = "uncentered"
                for attempt in range(1, AUTO_CENTER_MAX_ATTEMPTS + 1):
                    if _is_estop_active(arm.read_state()):
                        centering_summary = {
                            "enabled": True,
                            "status": "estop_triggered",
                            "attempts": len(passes),
                            "initial_error_mm": round(init_err, 3),
                            "final_error_mm": round(cur_err, 3),
                            "passes": passes,
                        }
                        return _finalize(ok=False, aborted=True, stage="auto_center", error="estop_triggered")
                    sub_ev_dir = (ev_dir / f"auto_center_{attempt}") if ev_dir is not None else None
                    sub = run_observed_transfer(
                        arm,
                        dst,
                        dst,
                        observer=observer,
                        wrist_observer=wrist_observer,
                        wrist_stream=eff_wrist_stream,
                        overhead_stream=overhead_stream,
                        use_wrist=True,
                        board_cal=active_board,
                        return_to_park=True,
                        speed_scale=min(scale, 0.6),
                        compensate_in_hand=True,
                        center_piece=True,
                        auto_center=False,
                        max_reacquire_attempts=attempts_limit,
                        max_preclose_steps=max_preclose_steps,
                        evidence_dir=sub_ev_dir,
                        record_video=False,
                        display_grasp=display_grasp,
                    )
                    sub_src = sub.get("source_observation") if isinstance(sub.get("source_observation"), Mapping) else {}
                    if (
                        not sub.get("ok")
                        and sub.get("stage") == "observe_source"
                        and sub.get("error") == "center_outside_correction_band"
                        and sub_src.get("ok") is True
                        and not sub.get("pickup_alignment")
                        and type(sub_src.get("df_mm")) in (int, float)
                        and type(sub_src.get("dr_mm")) in (int, float)
                        and math.hypot(float(sub_src["df_mm"]), float(sub_src["dr_mm"])) <= AUTO_CENTER_TOL_MM
                    ):
                        obs_r = math.hypot(float(sub_src["df_mm"]), float(sub_src["dr_mm"]))
                        passes.append({
                            "attempt": attempt,
                            "ok": True,
                            "skipped": True,
                            "stage": "observe_source",
                            "error": None,
                            "before_error_mm": round(cur_err, 3),
                            "after_error_mm": round(obs_r, 3),
                            "delta_mm": round(cur_err - obs_r, 3),
                            "neighbors_undisturbed": True,
                        })
                        cur_err = obs_r
                        status_label = "inside"
                        break
                    if not sub.get("ok") or sub.get("aborted"):
                        passes.append({
                            "attempt": attempt,
                            "ok": False,
                            "stage": sub.get("stage"),
                            "error": sub.get("error"),
                            "before_error_mm": round(cur_err, 3),
                            "after_error_mm": None,
                            "delta_mm": None,
                            "neighbors_undisturbed": None,
                        })
                        centering_summary = {
                            "enabled": True,
                            "status": "failed",
                            "attempts": len(passes),
                            "initial_error_mm": round(init_err, 3),
                            "final_error_mm": round(cur_err, 3),
                            "passes": passes,
                        }
                        if isinstance(sub.get("pickup_alignment"), Mapping) and sub["pickup_alignment"]:
                            pickup_alignment = dict(sub["pickup_alignment"])
                        if sub.get("held_gripper_pct") is not None:
                            held_gripper_pct = float(sub["held_gripper_pct"])
                        failed_receipt = _finalize(
                            ok=False,
                            aborted=bool(sub.get("aborted", True)),
                            stage="auto_center",
                            error=str(sub.get("error") or "auto_center_failed"),
                        )
                        if "wrist_recovery" in sub:
                            failed_receipt["wrist_recovery"] = sub["wrist_recovery"]
                        if sub.get("before_lift") is not None:
                            failed_receipt["before_lift"] = sub["before_lift"]
                        return failed_receipt

                    recheck = observer.verify_post_release(
                        src,
                        dst,
                        before_neighbors_mm=bystanders,
                        save_dir=ev_dir,
                    )
                    recheck_ok = (
                        isinstance(recheck, Mapping)
                        and recheck.get("ok") is True
                        and all(recheck.get(k) is True for k in ("from_empty", "to_occupied", "neighbors_undisturbed"))
                    )
                    after_err = _post_err_mm(recheck) if isinstance(recheck, Mapping) else None
                    passes.append({
                        "attempt": attempt,
                        "ok": bool(recheck_ok),
                        "stage": "completed" if recheck_ok else "auto_center_verify",
                        "error": None if recheck_ok else "auto_center_post_verify_failed",
                        "before_error_mm": round(cur_err, 3),
                        "after_error_mm": round(after_err, 3) if after_err is not None else None,
                        "delta_mm": round(cur_err - after_err, 3) if after_err is not None else None,
                        "neighbors_undisturbed": recheck.get("neighbors_undisturbed") if isinstance(recheck, Mapping) else None,
                    })
                    post_verify = recheck
                    if not recheck_ok:
                        centering_summary = {
                            "enabled": True,
                            "status": "verify_failed",
                            "attempts": len(passes),
                            "initial_error_mm": round(init_err, 3),
                            "final_error_mm": round(after_err, 3) if after_err is not None else None,
                            "passes": passes,
                        }
                        return _finalize(
                            ok=False,
                            aborted=False,
                            stage="auto_center_verify",
                            error="auto_center_post_verify_failed",
                        )
                    if after_err is None:
                        status_label = "unmeasured"
                        break
                    progress = cur_err - after_err
                    cur_err = after_err
                    if cur_err <= AUTO_CENTER_TOL_MM:
                        status_label = "corrected"
                        break
                    if progress <= AUTO_CENTER_MIN_PROGRESS_MM:
                        status_label = "outside_no_progress"
                        break
                centering_summary = {
                    "enabled": True,
                    "status": status_label,
                    "attempts": len(passes),
                    "initial_error_mm": round(init_err, 3),
                    "final_error_mm": round(cur_err, 3),
                    "passes": passes,
                }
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
