"""High-level observation, IK/preview, SysID-v2 feedforward, and recorded execution for SO-101.

Built directly on top of ``SO101PhysicalGateway``, ``SyncRoute``, ``Capture``,
and ``exclusive_session`` so an agent can:

1. ``observe_workcell(out_dir)`` — zero-write readback of all 6 servos, MuJoCo
   FK / clearance diagnostics, live 3-camera capture (overhead, upright side,
   wrist), and a single annotated 3-up ``dashboard.jpg`` image.
2. ``RobotKinematics`` — MuJoCo FK + damped-least-squares Jacobian IK (both
   absolute world XYZ and eye-in-hand ``solve_delta_xyz``) validated against
   ``SyncRoute``.
3. ``SysIDv2Feedforward`` — pure-NumPy causal coupled-gravity + stick-slip
   feedforward inversion loaded from ``world-forge``'s
   ``candidate_actuator_model.json`` (bounded closed-loop integral trim on arm
   joints; stall-safe contact latching on gripper).
4. ``preview_plan(...)`` — 100% offline trajectory compilation + dense 20 Hz
   ``SyncRoute`` + calibrated-limit validation before touching hardware.
5. ``execute_plan(...)`` — verified startup through ``SO101PhysicalGateway``
   with all 3 cameras verified recording BEFORE torque enable through post-
   release independent zero-write verification, auto-generating
   ``telemetry.jsonl``, ``timeline.jpg``, and ``tracking_plot.png``.
"""

from __future__ import annotations

import argparse
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import mujoco
import numpy as np

from .actuator_feedforward import (
    DEFAULT_SYSID_V2_MODEL,
    SYSID_JOINT_ORDER as SYSID_JOINT_ORDER,
    SysIDv2Feedforward,
)
from .digital_follower import (
    CONTROL_HZ,
    ROOT,
    follower_endpoint,
    make_digital_gateway,
    preview_power_transition,
    read_follower_passive,
)
from .physical_gateway import (
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
    shortest_delta_degrees,
)
from .physical_sim_replay import physical_values_to_sim
from .lift_tracking import LiftTracking
from .release_evidence import (
    MAX_GAP_S,
    RAW_TOLERANCE,
    release_issue,
    release_offsets,
    startup_assessment,
)
from .sync_capture import Camera, Capture, assigned_cameras, inventory
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from .sync_session import exclusive_session

DEFAULT_LIVE_CAMERA_HELPER = ROOT / "runs/bin/so101-live-camera-recorder"
DEFAULT_CAMERA_HELPER = Path(
    "/Applications/SO101SyncButton.app/Contents/Resources/so101-camera-recorder"
)
DEFAULT_CALIBRATION_PATH = Path.home() / (
    ".cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
)


def _ensure_camera_helper_env() -> str:
    helper = os.environ.get("SO101_CAMERA_HELPER", "").strip()
    if helper and Path(helper).exists():
        return helper
    if DEFAULT_LIVE_CAMERA_HELPER.exists():
        os.environ["SO101_CAMERA_HELPER"] = str(DEFAULT_LIVE_CAMERA_HELPER)
        return str(DEFAULT_LIVE_CAMERA_HELPER)
    if DEFAULT_CAMERA_HELPER.exists():
        os.environ["SO101_CAMERA_HELPER"] = str(DEFAULT_CAMERA_HELPER)
        return str(DEFAULT_CAMERA_HELPER)
    raise RuntimeError(
        "SO101_CAMERA_HELPER is not set and default helper was not found at "
        f"{DEFAULT_CAMERA_HELPER}."
    )


def load_calibration(path: Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def raw_to_units(calibration: Mapping[str, Any], raw: Sequence[int]) -> np.ndarray:
    """Convert raw 12-bit STS3215 counts to calibrated degrees (arm) / % (gripper)."""
    out = np.zeros(6, dtype=np.float64)
    for i, joint in enumerate(ROBOT_JOINTS):
        c = calibration[joint]
        lo, hi = float(c["range_min"]), float(c["range_max"])
        val = float(raw[i])
        if joint == "gripper":
            out[i] = float(np.clip((val - lo) / (hi - lo) * 100.0, 0.0, 100.0))
        else:
            mid = 0.5 * (lo + hi)
            out[i] = (val - mid) * 360.0 / 4095.0
    return out


UNLOADED_PARK_RAW = (2015, 994, 3032, 1048, 1279, 2081)


def recovery_poses(origin: np.ndarray, cal: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Shared folded-start envelope and unloaded park for this calibrated bench."""
    via = raw_to_units(cal, [2015, 1015, 3005, 1048, 1279, 2081])
    if not (np.all(np.abs(origin - via) <= [8., 7., 5., 1., 8., 4.]) and
            origin[2] >= via[2] and origin[5] <= via[5]):
        raise ValueError("Outside the short unloaded return envelope.")
    return via, raw_to_units(cal, UNLOADED_PARK_RAW)


def units_to_raw(calibration: Mapping[str, Any], units: Sequence[float]) -> list[int]:
    """Convert calibrated degrees (arm) / % (gripper) to raw 12-bit STS3215 counts."""
    raw: list[int] = []
    for i, joint in enumerate(ROBOT_JOINTS):
        c = calibration[joint]
        lo, hi = float(c["range_min"]), float(c["range_max"])
        val = float(units[i])
        if joint == "gripper":
            bounded = float(np.clip(val, 0.0, 100.0))
            raw.append(int(bounded / 100.0 * (hi - lo) + lo))
        else:
            mid = 0.5 * (lo + hi)
            raw.append(int(val * 4095.0 / 360.0 + mid))
    return raw


def calibrated_bounds_units(calibration: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lower_units, upper_units)`` matching LeRobot's calibrated range."""
    lo = np.zeros(6, dtype=np.float64)
    hi = np.zeros(6, dtype=np.float64)
    for i, joint in enumerate(ROBOT_JOINTS):
        c = calibration[joint]
        rmin, rmax = float(c["range_min"]), float(c["range_max"])
        if joint == "gripper":
            lo[i], hi[i] = 0.0, 100.0
        else:
            half = 0.5 * (rmax - rmin) * 360.0 / 4095.0
            lo[i], hi[i] = -half, half
    return lo, hi


def _sim_to_physical(sim_q: np.ndarray, gripper_bounds: np.ndarray) -> np.ndarray:
    out = np.empty(6, dtype=np.float64)
    out[:5] = np.rad2deg(sim_q[:5])
    low, high = float(gripper_bounds[0]), float(gripper_bounds[1])
    out[5] = float(np.clip((sim_q[5] - low) / (high - low) * 100.0, 0.0, 100.0))
    return out


# --- MuJoCo FK / IK + SyncRoute helper ---------------------------------------


class RobotKinematics:
    """Deterministic MuJoCo FK, Jacobian IK, and SyncRoute guard wrapper."""

    def __init__(
        self,
        follower_profile: str = RECALIBRATED_FOLLOWER_PROFILE,
        *,
        calibration: Mapping[str, Any] | None = None,
    ) -> None:
        self.profile = follower_profile
        self.route = SyncRoute(follower_profile)
        # FK reports describe a single pose. Keep their observation state
        # separate from the control route and compile only before activation.
        self._fk_guard = SyncRoute(follower_profile)
        self.model = self.route.model
        self.data = self.route.data
        self.addresses = self.route.addresses
        self.limits = self.route.limits
        self.calibration = dict(calibration) if calibration is not None else (
            load_calibration() if DEFAULT_CALIBRATION_PATH.exists() else None
        )
        self.jaw_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "left_gripperframe"
        )
        self.table_id = self.model.geom("tabletop").id
        self.table_top_z_m = float(
            self.data.geom_xpos[self.table_id, 2] + self.model.geom_size[self.table_id, 2]
        )
        board_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "board_collision")
        self.board_top_z_m = (
            float(self.data.geom_xpos[board_id, 2] + self.model.geom_size[board_id, 2])
            if board_id >= 0
            else self.table_top_z_m + 0.017
        )
        self._fixed_tip_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_fixed_jaw_sph_tip1"
        )
        self._moving_tip_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_moving_jaw_sph_tip1"
        )
        self._jaw_bodies = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("left_gripper", "left_moving_jaw_so101_v1")
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        }
        self._dof_indices = np.array(
            [
                self.model.jnt_dofadr[self.model.joint("left_" + name).id]
                for name in ROBOT_JOINTS
            ],
            dtype=int,
        )

    def _set_pose(self, q_deg: Sequence[float]) -> np.ndarray:
        q_sim = physical_values_to_sim(np.asarray(q_deg, dtype=np.float64), self.limits[-1])
        self.data.qpos[self.addresses] = q_sim
        mujoco.mj_forward(self.model, self.data)
        return q_sim

    def _min_table_clearance_m(self) -> tuple[float, float]:
        min_all = float("inf")
        min_jaw = float("inf")
        for g in self.route.collision_geoms:
            h = float(self.data.geom_xpos[g, 2])
            if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(self.model.geom_dataid[g])
                f = int(self.model.mesh_vertadr[mid])
                v = self.model.mesh_vert[f : f + int(self.model.mesh_vertnum[mid])]
                h += float(np.min(v @ self.data.geom_xmat[g].reshape(3, 3)[2]))
            else:
                h -= float(self.model.geom_rbound[g])
            clear = h - self.table_top_z_m
            min_all = min(min_all, clear)
            if int(self.model.geom_bodyid[g]) in self._jaw_bodies:
                min_jaw = min(min_jaw, clear)
        return min_all, min_jaw

    def fk(self, q_deg: Sequence[float]) -> dict[str, Any]:
        """Compute forward kinematics, jaw tips, clearances, and SyncRoute status."""
        q_arr = np.asarray(q_deg, dtype=np.float64)
        self._set_pose(q_arr)
        jaw_xyz = self.data.site_xpos[self.jaw_site_id].copy()
        jaw_R = self.data.site_xmat[self.jaw_site_id].reshape(3, 3).copy()
        min_clear, jaw_clear = self._min_table_clearance_m()
        gap_m = float(self.route._housing_gap_m(self.data))
        fixed_tip = (
            self.data.geom_xpos[self._fixed_tip_id].copy()
            if self._fixed_tip_id >= 0
            else jaw_xyz.copy()
        )
        moving_tip = (
            self.data.geom_xpos[self._moving_tip_id].copy()
            if self._moving_tip_id >= 0
            else jaw_xyz.copy()
        )
        # Share this instance's scratch MjData, but keep each observation's
        # folded-departure history local to that query.
        route_check = copy(self._fk_guard)
        sync_ok, sync_err = True, None
        try:
            route_check.check_observation(q_arr)
        except Exception as exc:
            sync_ok, sync_err = False, str(exc)
        return {
            "jaw_xyz_m": jaw_xyz.tolist(),
            "jaw_point_axis": jaw_R[:, 0].tolist(),
            "jaw_open_axis": jaw_R[:, 2].tolist(),
            "fixed_tip_xyz_m": fixed_tip.tolist(),
            "moving_tip_xyz_m": moving_tip.tolist(),
            "jaw_aperture_mm": float(np.linalg.norm(moving_tip - fixed_tip) * 1000.0),
            "table_top_z_m": self.table_top_z_m,
            "board_top_z_m": self.board_top_z_m,
            "jaw_above_table_mm": float((jaw_xyz[2] - self.table_top_z_m) * 1000.0),
            "jaw_above_board_mm": float((jaw_xyz[2] - self.board_top_z_m) * 1000.0),
            "lowest_jaw_above_table_mm": float(jaw_clear * 1000.0),
            "min_table_clearance_mm": float(min_clear * 1000.0),
            "housing_gap_mm": float(gap_m * 1000.0),
            "sync_route_ok": sync_ok,
            "sync_route_error": sync_err,
        }

    def solve_ik(
        self,
        target_jaw_xyz_m: Sequence[float],
        *,
        seed_deg: Sequence[float],
        approach_axis: Sequence[float] | None = (0.0, 0.0, -1.0),
        align_weight: float = 0.08,
        wrist_roll_deg: float | None = None,
        gripper_pct: float | None = None,
        max_iters: int = 120,
        damping: float = 1e-3,
        pos_tol_m: float = 5e-4,
        require_sync_route: bool = True,
    ) -> dict[str, Any]:
        """Damped-least-squares Jacobian IK for ``left_gripperframe`` in workcell coordinates.

        Solves joints 0..3 (or 0..4 when ``wrist_roll_deg`` is None) to place
        ``left_gripperframe`` at ``target_jaw_xyz_m`` while optionally aligning
        the jaw pointing axis (local +X) with ``approach_axis``.
        """
        target = np.asarray(target_jaw_xyz_m, dtype=np.float64).reshape(3)
        seed = np.asarray(seed_deg, dtype=np.float64).reshape(6).copy()
        if wrist_roll_deg is not None:
            seed[4] = float(wrist_roll_deg)
        if gripper_pct is not None:
            seed[5] = float(gripper_pct)

        q_sim = physical_values_to_sim(seed, self.limits[-1])
        active_idx = [0, 1, 2, 3] if wrist_roll_deg is not None else [0, 1, 2, 3, 4]
        active_dofs = self._dof_indices[active_idx]

        # Enforce inner calibrated bounds (with small 0.5 deg safety margin)
        lo_sim = self.limits[:, 0].copy()
        hi_sim = self.limits[:, 1].copy()
        if self.calibration is not None:
            c_lo, c_hi = calibrated_bounds_units(self.calibration)
            lo_sim[:5] = np.maximum(lo_sim[:5], np.deg2rad(c_lo[:5] + 0.5))
            hi_sim[:5] = np.minimum(hi_sim[:5], np.deg2rad(c_hi[:5] - 0.5))

        axis_des = None
        if approach_axis is not None:
            a = np.asarray(approach_axis, dtype=np.float64).reshape(3)
            axis_des = a / np.linalg.norm(a)

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        for _ in range(max_iters):
            self.data.qpos[self.addresses] = q_sim
            mujoco.mj_forward(self.model, self.data)
            p_cur = self.data.site_xpos[self.jaw_site_id]
            e_pos = target - p_cur
            pos_err = float(np.linalg.norm(e_pos))

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.jaw_site_id)
            Jp = jacp[:, active_dofs]

            if axis_des is not None and align_weight > 0.0:
                R = self.data.site_xmat[self.jaw_site_id].reshape(3, 3)
                x_cur = R[:, 0]
                # Cross product rotates x_cur toward axis_des; scale by align_weight
                e_rot = np.cross(x_cur, axis_des)
                Jr = jacr[:, active_dofs]
                J = np.vstack([Jp, align_weight * Jr])
                e = np.concatenate([e_pos, align_weight * e_rot])
                if pos_err < pos_tol_m and float(np.linalg.norm(e_rot)) < 0.02:
                    break
            else:
                J = Jp
                e = e_pos
                if pos_err < pos_tol_m:
                    break

            jjt = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(jjt, e)
            dq = np.clip(dq, -0.15, 0.15)
            q_sim[active_idx] = np.clip(
                q_sim[active_idx] + dq, lo_sim[active_idx], hi_sim[active_idx]
            )

        q_deg = _sim_to_physical(q_sim, self.limits[-1])
        if wrist_roll_deg is not None:
            q_deg[4] = float(wrist_roll_deg)
        if gripper_pct is not None:
            q_deg[5] = float(gripper_pct)

        fk_info = self.fk(q_deg)
        pos_err_mm = float(
            np.linalg.norm(np.asarray(fk_info["jaw_xyz_m"]) - target) * 1000.0
        )
        axis_err_deg = None
        if axis_des is not None:
            dot = float(np.clip(np.dot(fk_info["jaw_point_axis"], axis_des), -1.0, 1.0))
            axis_err_deg = float(np.rad2deg(math.acos(dot)))
        ok = pos_err_mm <= 3.0 and (not require_sync_route or fk_info["sync_route_ok"])
        return {
            "ok": ok,
            "q_deg": q_deg.tolist(),
            "pos_err_mm": pos_err_mm,
            "axis_err_deg": axis_err_deg,
            "fk": fk_info,
        }

    def solve_delta_xyz(
        self,
        base_deg: Sequence[float],
        delta_xyz_m: Sequence[float],
        *,
        approach_axis: Sequence[float] | None = None,
        preserve_current_axis: bool = True,
        align_weight: float = 0.08,
        wrist_roll_deg: float | None = None,
        gripper_pct: float | None = None,
        require_sync_route: bool = True,
    ) -> dict[str, Any]:
        """Shift ``left_gripperframe`` by ``delta_xyz_m`` relative to ``base_deg``."""
        base = np.asarray(base_deg, dtype=np.float64).reshape(6)
        base_fk = self.fk(base)
        target = np.asarray(base_fk["jaw_xyz_m"], dtype=np.float64) + np.asarray(
            delta_xyz_m, dtype=np.float64
        ).reshape(3)
        axis = approach_axis
        if axis is None and preserve_current_axis:
            axis = base_fk["jaw_point_axis"]
        return self.solve_ik(
            target,
            seed_deg=base,
            approach_axis=axis,
            align_weight=align_weight,
            wrist_roll_deg=float(base[4]) if wrist_roll_deg is None else float(wrist_roll_deg),
            gripper_pct=float(base[5]) if gripper_pct is None else float(gripper_pct),
            require_sync_route=require_sync_route,
        )


# --- Declarative trajectory builder ------------------------------------------


@dataclass(frozen=True)
class Waypoint:
    """One named motion or hold phase in calibrated joint units (deg / %)."""

    label: str
    target_deg: Sequence[float] | Mapping[str, float] | None = None
    duration_s: float | None = None
    hold_s: float = 0.0
    max_speed_deg_s: float = 16.0
    max_gripper_speed_pct_s: float = 28.0
    grip_contact_latch: bool = False
    # Optional original Cartesian request, separate from the IK solution.
    requested_tcp_xyz_m: Sequence[float] | None = None


def _smoothstep_segment(start: np.ndarray, target: np.ndarray, steps: int) -> np.ndarray:
    steps = max(1, int(steps))
    delta = target - start
    s = np.linspace(1.0 / steps, 1.0, steps)
    # All axes are bounded. Zero endpoint velocity and acceleration, including roll.
    w = s**3 * (10 + s * (-15 + 6*s))
    rows = start[None, :] + w[:, None] * delta[None, :]
    rows[-1] = target
    return rows


def compile_trajectory(
    start_deg: Sequence[float],
    waypoints: Sequence[Waypoint],
    *,
    control_hz: float = CONTROL_HZ,
) -> dict[str, Any]:
    """Compile named ``Waypoint``s into a dense 20 Hz trajectory + phase metadata."""
    cur = np.asarray(start_deg, dtype=np.float64).reshape(6).copy()
    traj_rows: list[np.ndarray] = [cur.copy()]
    labels: list[str] = ["start"]
    grip_latch: list[bool] = [False]
    phase_spans: list[dict[str, Any]] = []

    for wp in waypoints:
        if wp.target_deg is None:
            nxt = cur.copy()
        elif isinstance(wp.target_deg, Mapping):
            nxt = cur.copy()
            for joint, val in wp.target_deg.items():
                nxt[ROBOT_JOINTS.index(joint)] = float(val)
        else:
            nxt = np.asarray(wp.target_deg, dtype=np.float64).reshape(6).copy()

        start_idx = len(traj_rows)
        delta = np.abs(nxt - cur)
        max_body = float(np.max(delta[:5]))
        max_grip = float(delta[5])

        if max_body > 1e-6 or max_grip > 1e-6:
            min_dur = max(
                # Quintic maxima are 1.875, 10/sqrt(3) and 60. Conservative
                # engineering ceilings in deg (jaw %) per s² and per s³.
                1.875 * max_body / max(wp.max_speed_deg_s, 1.0),
                math.sqrt(5.774 * max(max_body, max_grip) / 80),
                (60 * max(max_body, max_grip) / 800) ** (1 / 3),
                1.875 * max_grip / max(wp.max_gripper_speed_pct_s, 1.0),
                0.15,
            )
            dur = min_dur if wp.duration_s is None else max(float(wp.duration_s), min_dur)
            steps = max(1, int(math.ceil(dur * control_hz)))
            seg = _smoothstep_segment(cur, nxt, steps)
            for row in seg:
                traj_rows.append(row)
                labels.append(wp.label)
                grip_latch.append(bool(wp.grip_contact_latch))
            cur = nxt.copy()

        if wp.hold_s > 0.0:
            hold_steps = max(1, int(round(wp.hold_s * control_hz)))
            for _ in range(hold_steps):
                traj_rows.append(cur.copy())
                labels.append(f"{wp.label}_hold")
                grip_latch.append(bool(wp.grip_contact_latch))

        end_idx = len(traj_rows) - 1
        phase_spans.append(
            {
                "label": wp.label,
                "start_idx": start_idx,
                "end_idx": max(start_idx, end_idx),
                "target_deg": cur.tolist(),
                "grip_contact_latch": bool(wp.grip_contact_latch),
            }
        )

    q_des = np.asarray(traj_rows, dtype=np.float64)
    t_s = np.arange(len(q_des), dtype=np.float64) / control_hz
    return {
        "control_hz": float(control_hz),
        "t_s": t_s,
        "q_des": q_des,
        "labels": labels,
        "grip_latch": grip_latch,
        "phase_spans": phase_spans,
        "duration_s": float(t_s[-1]),
    }


def preview_plan(
    start_deg: Sequence[float],
    waypoints: Sequence[Waypoint],
    *,
    follower_profile: str = RECALIBRATED_FOLLOWER_PROFILE,
    calibration: Mapping[str, Any] | None = None,
    control_hz: float = CONTROL_HZ,
) -> dict[str, Any]:
    """100% offline verification of every 20 Hz trajectory point against SyncRoute & limits."""
    compiled = compile_trajectory(start_deg, waypoints, control_hz=control_hz)
    kin = RobotKinematics(follower_profile, calibration=calibration)
    q_des = compiled["q_des"]
    cal = kin.calibration
    lo, hi = (
        calibrated_bounds_units(cal)
        if cal is not None
        else (np.rad2deg(kin.limits[:, 0]), np.rad2deg(kin.limits[:, 1]))
    )
    if cal is None:
        lo[5], hi[5] = 0.0, 100.0

    route = SyncRoute(follower_profile)
    route.check_observation(q_des[0])
    min_table_clear_mm = float("inf")
    min_housing_gap_mm = float("inf")
    max_excursion_deg = np.zeros(6, dtype=np.float64)
    violations: list[str] = []

    for i in range(len(q_des)):
        q = q_des[i]
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            violations.append(
                f"step {i} ({compiled['labels'][i]}): outside calibrated limits"
            )
            break
        delta0 = np.abs(q - q_des[0])
        max_excursion_deg = np.maximum(max_excursion_deg, delta0)
        if i > 0:
            try:
                route.check(q_des[i - 1], q, lambda: None)
            except Exception as exc:
                violations.append(f"step {i} ({compiled['labels'][i]}): {exc}")
                break
        if i % 5 == 0 or i == len(q_des) - 1:
            fk = kin.fk(q)
            min_table_clear_mm = min(min_table_clear_mm, fk["min_table_clearance_mm"])
            min_housing_gap_mm = min(min_housing_gap_mm, fk["housing_gap_mm"])

    phase_fks = [
        {"label": sp["label"], "fk": kin.fk(sp["target_deg"])}
        for sp in compiled["phase_spans"]
    ]
    for wp, phase in zip(waypoints, phase_fks, strict=True):
        if wp.requested_tcp_xyz_m is None:
            continue
        xyz = np.asarray(wp.requested_tcp_xyz_m, dtype=float)
        if (xyz.shape != (3,) or not np.isfinite(xyz).all()
                or np.linalg.norm(xyz - phase["fk"]["jaw_xyz_m"]) > 0.003):
            violations.append(f"{wp.label}: missing or inconsistent Cartesian target")
        if wp.grip_contact_latch or wp.hold_s < 0.35 or control_hz != 20:
            violations.append(f"{wp.label}: position scoring needs a free hold of at least 0.35 s at 20 Hz")
    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "samples": int(len(q_des)),
        "duration_s": compiled["duration_s"],
        "min_table_clearance_mm": float(min_table_clear_mm),
        "min_housing_gap_mm": float(min_housing_gap_mm),
        "max_excursion_deg": [round(float(x), 2) for x in max_excursion_deg],
        "phase_fks": phase_fks,
        "compiled": compiled,
    }


# --- Visual dashboard & timeline contact-sheet rendering ---------------------


def _orient_camera_frame(cam_id: str, frame_bgr: np.ndarray) -> np.ndarray:
    """Auto-rotate innomaker_833 (mounted upside down) so all views are upright."""
    if cam_id == "innomaker_833":
        return cv2.rotate(frame_bgr, cv2.ROTATE_180)
    return frame_bgr


def _draw_label_bar(
    img: np.ndarray, title: str, subtitle: str = "", *, height: int = 44
) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], height), (18, 20, 26), -1)
    cv2.putText(
        out, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 160), 1, cv2.LINE_AA
    )
    if subtitle:
        cv2.putText(
            out, subtitle, (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 225, 235), 1, cv2.LINE_AA
        )
    return out


def build_three_cam_dashboard(
    frames_by_cam: Mapping[str, np.ndarray],
    *,
    header_lines: Sequence[str],
    out_path: Path,
    tile_width: int = 640,
    draw_wrist_crosshair: bool = True,
) -> Path:
    """Save a crisp 3-camera annotated dashboard image for instant LLM visual inspection."""
    order = ("logitech_overhead", "innomaker_833", "innomaker_312")
    titles = {
        "logitech_overhead": "OVERHEAD (C922)",
        "innomaker_833": "SIDE UPRIGHT (833)",
        "innomaker_312": "WRIST CAM (312)",
    }
    tiles: list[np.ndarray] = []
    tile_h = int(round(tile_width * 9 / 16))
    for cam in order:
        if cam in frames_by_cam and frames_by_cam[cam] is not None:
            f = _orient_camera_frame(cam, frames_by_cam[cam])
            f = cv2.resize(f, (tile_width, tile_h), interpolation=cv2.INTER_AREA)
            if draw_wrist_crosshair and cam == "innomaker_312":
                cx, cy = tile_width // 2, tile_h // 2
                cv2.line(f, (cx - 24, cy), (cx + 24, cy), (0, 255, 255), 1, cv2.LINE_AA)
                cv2.line(f, (cx, cy - 24), (cx, cy + 24), (0, 255, 255), 1, cv2.LINE_AA)
            f = _draw_label_bar(f, titles[cam], height=30)
        else:
            f = np.full((tile_h, tile_width, 3), 24, dtype=np.uint8)
            f = _draw_label_bar(f, f"{titles[cam]} (unavailable)", height=30)
        tiles.append(f)

    strip = np.hstack(tiles)
    banner_h = 24 + 22 * len(header_lines)
    banner = np.full((banner_h, strip.shape[1], 3), (15, 17, 22), dtype=np.uint8)
    for i, line in enumerate(header_lines):
        cv2.putText(
            banner,
            line,
            (14, 24 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 242, 250) if i == 0 else (180, 220, 255),
            1,
            cv2.LINE_AA,
        )
    canvas = np.vstack([banner, strip])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def extract_frame_nearest_host_s(
    cam_dir: Path, target_host_s: float
) -> tuple[np.ndarray | None, float | None, int | None]:
    """Decode the single frame from ``cam_dir/video.mov`` closest to ``target_host_s``."""
    index_path = cam_dir / "frames.jsonl"
    video_path = cam_dir / "video.mov"
    if not index_path.exists() or not video_path.exists():
        return None, None, None
    best_idx, best_dt, best_stamp = None, float("inf"), None
    with index_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            dt = abs(float(row["host_monotonic_s"]) - target_host_s)
            if dt < best_dt:
                best_dt = dt
                best_idx = int(row["frame"])
                best_stamp = float(row["host_monotonic_s"])
    if best_idx is None:
        return None, None, None
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, best_idx)
    ok, frame = cap.read()
    cap.release()
    return (frame if ok else None), best_stamp, best_idx


def build_timeline_contact_sheet(
    bundle_dir: Path,
    telemetry_rows: Sequence[Mapping[str, Any]],
    phase_spans: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    tile_width: int = 480,
    max_rows: int = 12,
) -> Path | None:
    """Build a multi-row (phase × 3 cameras) annotated contact sheet from a recorded run."""
    if not telemetry_rows:
        return None
    # Pick representative telemetry indices: start + midpoint/end of each phase
    picks: list[tuple[str, int]] = [("start", 0)]
    for sp in phase_spans:
        idx = min(int(sp["end_idx"]), len(telemetry_rows) - 1)
        if idx >= 0 and (not picks or picks[-1][1] != idx or picks[-1][0] != sp["label"]):
            picks.append((str(sp["label"]), idx))
    # Cap rows to max_rows evenly spaced phases (keeping all phases for <=12-step plans)
    if len(picks) > max_rows:
        sel = np.linspace(0, len(picks) - 1, max_rows).round().astype(int).tolist()
        picks = [picks[i] for i in dict.fromkeys(sel)]

    order = ("logitech_overhead", "innomaker_833", "innomaker_312")
    tile_h = int(round(tile_width * 9 / 16))
    rows_img: list[np.ndarray] = []
    for label, idx in picks:
        row = telemetry_rows[idx]
        hs = float(row["host_monotonic_s"])
        t_rel = float(row["t"])
        meas = row.get("measured_deg", [])
        jaw = row.get("jaw_xyz_m", [])
        subtitle = (
            f"t={t_rel:.2f}s | q={[round(x, 1) for x in meas]} | "
            f"jaw={[round(x * 1000, 1) for x in jaw]}mm"
        )
        tiles: list[np.ndarray] = []
        for cam in order:
            frame, _, _ = extract_frame_nearest_host_s(bundle_dir / cam, hs)
            if frame is not None:
                frame = _orient_camera_frame(cam, frame)
                tile = cv2.resize(frame, (tile_width, tile_h), interpolation=cv2.INTER_AREA)
            else:
                tile = np.full((tile_h, tile_width, 3), 24, dtype=np.uint8)
            tile = _draw_label_bar(
                tile,
                f"{label} [{cam}]",
                subtitle if cam == "logitech_overhead" else "",
                height=38,
            )
            tiles.append(tile)
        rows_img.append(np.hstack(tiles))

    if not rows_img:
        return None
    canvas = np.vstack(rows_img)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_path


# --- 100% Read-only workcell observation -------------------------------------


def _housing_summary(preview):
    housing = preview["housing"]
    if not housing:
        return "Housing clearance unknown | No verified model comparison"
    rest = "passed" if preview["rest_geometry"] and not preview["rest_geometry_issue"] else "blocked"
    recognition = (preview.get("natural_rest") or {}).get("exact_pose_match")
    prefix = "Parked pose matches reference | " if recognition else ""
    warning = "Box distance disputed | " if housing.get("collision_shape_gap_disputed") else ""
    return (
        f"{prefix}Static power geometry {rest} | {warning}Modeled wrist margin "
        f"{housing['collision_shape_gap_mm']:.3f} gap - {housing['guard_bias_mm']:.3f} reference "
        f"- {housing['required_clearance_mm']:.2f} minimum = {housing['guard_margin_mm']:+.2f} mm "
        "| Wrist and bracket gaps unmeasured"
    )


def observe_workcell(
    out_dir: Path,
    *,
    capture_cameras: bool = True,
    capture_seconds: float = 1.1,
) -> dict[str, Any]:
    """Zero-write observation of servos, MuJoCo FK, and all 3 cameras."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with exclusive_session(ROOT):
        port, profile = follower_endpoint()
        passive = read_follower_passive(port)

    assessment = startup_assessment(passive)
    if assessment["state"] == "invalid_observation":
        raise PhysicalGatewayError(assessment["issue"], details=assessment)
    transition = preview_power_transition(passive, profile, DEFAULT_CALIBRATION_PATH)
    cal = load_calibration()
    raw = list(passive["raw"])
    q_deg = raw_to_units(cal, raw)
    kin = RobotKinematics(profile, calibration=cal)
    fk = kin.fk(q_deg)

    camera_files: dict[str, str] = {}
    frames_by_cam: dict[str, np.ndarray] = {}
    if capture_cameras:
        helper = _ensure_camera_helper_env()
        cfg = json.loads((ROOT / "configs/studio/sync_button_cameras.json").read_text())
        selected, _missing = assigned_cameras(cfg, inventory())
        snap_dir = out_dir / "camera_snap"
        snap_dir.mkdir(parents=True, exist_ok=True)
        cams = {c["id"]: Camera(helper, c, snap_dir / c["id"]) for c in selected}
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < max(2.2, capture_seconds + 1.0):
                if all(cam.check() for cam in cams.values()) and (
                    time.monotonic() - t0 >= capture_seconds
                ):
                    break
                time.sleep(0.05)
        finally:
            for cam in cams.values():
                cam.stop()
        for cid, cam in cams.items():
            info = cam.finish()
            cap = cv2.VideoCapture(str(snap_dir / info["movie"]))
            last = None
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                last = f
            cap.release()
            if last is not None:
                frames_by_cam[cid] = last
                jpg = out_dir / f"{cid}.jpg"
                cv2.imwrite(str(jpg), _orient_camera_frame(cid, last))
                camera_files[cid] = str(jpg)

    dashboard_path = None
    if frames_by_cam:
        header = [
            f"SO-101 Workcell Observation | {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')} | alignment={assessment['state']} | torque={passive['torque']}",
            _housing_summary(transition),
            f"Encoder (56) {raw} | Stored command (42) {passive['retained_goal_raw']} "
            f"| Goal feedback (67) {passive.get('goal_feedback_raw') or 'unknown'}",
            f"q_deg={[round(float(x), 2) for x in q_deg]}",
            f"jaw_xyz_mm={[round(x * 1000, 1) for x in fk['jaw_xyz_m']]} | above_board={fk['jaw_above_board_mm']:.1f}mm | jaw_clear={fk['lowest_jaw_above_table_mm']:.1f}mm",
        ]
        dashboard_path = str(
            build_three_cam_dashboard(
                frames_by_cam, header_lines=header, out_path=out_dir / "dashboard.jpg"
            )
        )

    state = {
        "proof_class": "physical_read_only",
        "observed_utc": datetime.now(UTC).isoformat(),
        "port": port,
        "profile_sha256": profile,
        "passive": passive,
        "startup_assessment": assessment,
        "power_transition": transition,
        "q_deg": q_deg.tolist(),
        "fk": fk,
        "camera_files": camera_files,
        "dashboard": dashboard_path,
    }
    (out_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


# --- Live camera-recorded execution through SO101PhysicalGateway -------------


def _sample_evidence(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Keep gateway timing and current provenance with each recorded row.

    host_monotonic_s timestamps the returned sample, after the command and
    position read. Preserve missing fields as unknown on older gateways.
    """
    return {name: sample.get(name) for name in (
        "observability_timestamps",
        "current_telemetry_hz",
        "current_telemetry_elapsed_seconds",
        "current_telemetry_sample_age_seconds",
        "current_telemetry_stale",
        "current_telemetry_refreshed_this_sample",
        "current_telemetry_missed_samples",
        "bus_read_retries_this_sample",
        "rate_limited",
    )}


def _activation_refused(exc: BaseException | None) -> bool:
    """Missing startup evidence must never exempt a session from release checks."""
    return (
        isinstance(exc, PhysicalGatewayError) and isinstance(exc.details, dict)
        and exc.details.get("stage") == "digital_leader_startup"
        and exc.details.get("activation_attempted") is False
    )


PARK_ALIGN_MIN_HOLD_SAMPLES = 6
PARK_ALIGN_MIN_HOLD_SPAN_S = 0.25
PARK_ALIGN_ARM_TOL_DEG = 1.0
PARK_ALIGN_JAW_TOL_PCT = 2.0
PARK_ALIGN_HOLD_S = 0.50
PARK_ALIGN_RAMP_MAX_STEP = 0.5
DESIGNATED_PARK_LABELS = frozenset({"park_rest", "park_3030", "park"})
DESIGNATED_PARK_HOLD_PHASES = frozenset(f"{label}_hold" for label in DESIGNATED_PARK_LABELS)


def evaluate_runner_startup(
    passive: Mapping[str, Any],
    *,
    sync_stale_goals: bool = False,
) -> dict[str, Any]:
    """Single startup policy shared by waypoint and closed-loop runners.

    The default (``sync_stale_goals=False``) enforces retained-goal alignment
    within ``RAW_TOLERANCE`` (6 counts) with zero pre-enable goal writes.
    Explicit recovery (``sync_stale_goals=True``) admits only a verified
    all-off ``goal_mismatch`` state and delegates measured-pose goal
    synchronization to ``SO101PhysicalGateway.arm_digital_leader``, which
    treats the goal write as potentially energizing.
    """
    assessment = startup_assessment(passive)
    will_sync = bool(sync_stale_goals and assessment["state"] == "goal_mismatch")
    admitted = assessment["issue"] is None or will_sync
    return {
        "policy": "explicit_goal_sync_recovery" if sync_stale_goals else "retained_goal_only",
        "sync_stale_goals": bool(sync_stale_goals),
        "will_sync_goals": will_sync,
        "admitted": admitted,
        "refusal": None if admitted else assessment["issue"],
        "startup_assessment": assessment,
    }


@dataclass(frozen=True)
class ParkAlignment:
    """An exact measured/retained pair. The historical name does not imply support."""
    raw: tuple[int, ...]
    retained: tuple[int, ...]


def measured_park_alignment(
    report: Mapping[str, Any], calibration: Mapping[str, Any]
) -> ParkAlignment | None:
    """Bind a pendant wake to the encoders, independently of the recovery waypoint.

    This evidence describes the first hold only. The gateway must still confirm
    both banks, check the power transition and verify every goal echo. It does
    not establish support, a return path or permission to disable torque.
    """
    if startup_assessment(report)["state"] not in ("goal_mismatch", "within_tolerance"):
        return None
    if (report.get("goal_feedback_raw") != report["raw"]
            or report.get("register_writes_sent") != 0 or report.get("motion_commands_sent") != 0):
        return None
    for joint, measured, stored in zip(ROBOT_JOINTS, report["raw"], report["retained_goal_raw"], strict=True):
        c = calibration[joint]
        if not c["range_min"] <= min(measured, stored) <= max(measured, stored) <= c["range_max"]:
            return None
    return ParkAlignment(tuple(report["raw"]), tuple(report["retained_goal_raw"]))


def measured_wake_alignment(
    report: Mapping[str, Any], calibration: Mapping[str, Any]
) -> ParkAlignment | None:
    """Bind a supervised powered session wake to verified torque-off encoders.

    Accepts three safe retained-goal states (and rejects partial zero resets or
    out-of-range garbage):
    1. Exact match (retained == raw, e.g. immediately after a clean Sleep).
    2. Complete post-boot volatile RAM reset (retained == [0]*6); the gateway
       synchronizes Goal_Position to the measured encoders and verifies every
       raw echo before enabling torque.
    3. All six retained targets within calibrated joint limits.
    """
    if (
        report.get("all_six_torque_off") is not True
        or report.get("torque") != [0] * 6
        or report.get("goal_feedback_raw") != report.get("raw")
        or report.get("register_writes_sent") != 0
        or report.get("motion_commands_sent") != 0
    ):
        return None
    raw = report.get("raw")
    retained = report.get("retained_goal_raw")
    if (
        not isinstance(raw, list)
        or not isinstance(retained, list)
        or len(raw) != 6
        or len(retained) != 6
        or any(type(v) is not int or not 0 <= v <= 4095 for v in raw)
        or any(type(v) is not int or not 0 <= v <= 4095 for v in retained)
    ):
        return None
    for joint, measured in zip(ROBOT_JOINTS, raw, strict=True):
        c = calibration[joint]
        if not c["range_min"] <= measured <= c["range_max"]:
            return None
    if units_to_raw(calibration, raw_to_units(calibration, raw)) != list(raw):
        return None
    if retained != raw and retained != [0] * 6:
        for joint, stored in zip(ROBOT_JOINTS, retained, strict=True):
            c = calibration[joint]
            if not c["range_min"] <= stored <= c["range_max"]:
                return None
    return ParkAlignment(tuple(raw), tuple(retained))


def plan_terminal_goal_alignment(
    telemetry_rows: Sequence[Mapping[str, Any]],
    expected_target: Sequence[float],
    calibration: Mapping[str, Any],
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    route: SyncRoute,
    last_cmd: Sequence[float],
    in_latch: bool = False,
    now_monotonic_s: float | None = None,
    allowed_phases: Sequence[str] | frozenset[str] = DESIGNATED_PARK_HOLD_PHASES,
) -> dict[str, Any]:
    """Decide whether a completed, stationary designated park hold may align Goal_Position to encoders.

    Runs only after normal trajectory completion on a designated final park
    phase (never on arbitrary holds, fault shutdown, stale observations, or
    while a grasp latch is active). Rejects any pose outside the bounded
    planned-park tolerance (1 deg arm / 2% jaw), non-stationary holds, or
    poses that fail calibrated limits or SyncRoute clearance.
    """
    decision: dict[str, Any] = {
        "eligible": False,
        "attempted": False,
        "reason": "no_telemetry",
        "target_deg": None,
        "target_raw": None,
        "before_command_raw": None,
        "residual_counts_before": None,
        "residual_counts_after": None,
        "ramp_samples": 0,
        "hold_samples": 0,
        "verified": False,
    }
    if not telemetry_rows:
        return decision
    if in_latch or telemetry_rows[-1].get("latched_grip_pct") is not None:
        decision["reason"] = "latched_grasp_active"
        return decision
    last_phase = str(telemetry_rows[-1].get("phase", ""))
    if last_phase not in allowed_phases:
        decision["reason"] = "not_designated_park_hold"
        return decision
    target = np.asarray(expected_target, dtype=np.float64).reshape(6)
    cmd_arr = np.asarray(last_cmd, dtype=np.float64).reshape(6)
    if not (np.isfinite(target).all() and np.isfinite(cmd_arr).all()):
        decision["reason"] = "nonfinite_target"
        return decision

    times: list[float] = []
    poses: list[np.ndarray] = []
    for row in reversed(telemetry_rows):
        if str(row.get("phase", "")) != last_phase:
            break
        stamp = row.get("host_monotonic_s")
        if type(stamp) not in (int, float) or not math.isfinite(float(stamp)):
            decision["reason"] = "invalid_hold_timestamp"
            return decision
        stamp_f = float(stamp)
        if times:
            gap = times[-1] - stamp_f
            if not 0.0 < gap <= MAX_GAP_S:
                decision["reason"] = "discontinuous_terminal_hold"
                return decision
        desired = np.asarray(row.get("desired_deg", []), dtype=np.float64)
        measured = np.asarray(row.get("measured_deg", []), dtype=np.float64)
        if (desired.shape != (6,) or measured.shape != (6,)
                or not (np.isfinite(desired).all() and np.isfinite(measured).all())
                or not np.allclose(desired, target, rtol=0.0, atol=1e-7)):
            decision["reason"] = "terminal_hold_target_mismatch"
            return decision
        times.append(stamp_f)
        poses.append(measured)
        if len(times) >= PARK_ALIGN_MIN_HOLD_SAMPLES and times[0] - stamp_f >= PARK_ALIGN_MIN_HOLD_SPAN_S - 1e-6:
            break
    if len(times) < PARK_ALIGN_MIN_HOLD_SAMPLES or times[0] - times[-1] < PARK_ALIGN_MIN_HOLD_SPAN_S - 1e-6:
        decision["reason"] = "incomplete_terminal_hold"
        return decision
    if now_monotonic_s is not None:
        if type(now_monotonic_s) not in (int, float) or not math.isfinite(float(now_monotonic_s)):
            decision["reason"] = "invalid_alignment_clock"
            return decision
        age_s = float(now_monotonic_s) - times[0]
        if not 0.0 <= age_s <= MAX_GAP_S:
            decision["reason"] = "stale_terminal_hold"
            return decision

    jaw = calibration["gripper"]
    scale = np.array([4095.0 / 360.0] * 5 + [(float(jaw["range_max"]) - float(jaw["range_min"])) / 100.0])
    spread = np.ptp(np.asarray(poses, dtype=np.float64), axis=0) * scale
    if np.any(spread > RAW_TOLERANCE + 1e-6):
        decision["reason"] = "terminal_hold_not_stationary"
        return decision

    settled_deg = poses[0]
    plan_delta = settled_deg - target
    plan_delta[4] = shortest_delta_degrees(float(settled_deg[4]), float(target[4]))
    if (float(np.max(np.abs(plan_delta[:5]))) > PARK_ALIGN_ARM_TOL_DEG
            or abs(float(plan_delta[5])) > PARK_ALIGN_JAW_TOL_PCT):
        decision["reason"] = "outside_park_tolerance"
        return decision

    settled_raw = units_to_raw(calibration, settled_deg)
    last_cmd_raw = units_to_raw(calibration, cmd_arr)
    residual = [s - c for s, c in zip(settled_raw, last_cmd_raw, strict=True)]
    decision["before_command_raw"] = last_cmd_raw
    decision["residual_counts_before"] = residual
    if settled_raw == last_cmd_raw:
        decision["reason"] = "already_aligned"
        decision["target_raw"] = settled_raw
        decision["target_deg"] = raw_to_units(calibration, settled_raw).tolist()
        decision["residual_counts_after"] = [0] * 6
        decision["verified"] = True
        return decision

    q_align = raw_to_units(calibration, settled_raw)
    if np.any(q_align < lower - 1e-9) or np.any(q_align > upper + 1e-9):
        decision["reason"] = "outside_calibrated_limits"
        return decision
    try:
        route.check(cmd_arr, q_align, lambda: None)
        route.check_observation(q_align)
    except ValueError as exc:
        decision["reason"] = f"route_rejected: {exc}"
        return decision

    decision.update(
        eligible=True,
        reason="reconcile_terminal_hold",
        target_deg=q_align.tolist(),
        target_raw=settled_raw,
    )
    return decision


def score_bench_targets(waypoints, preview, telemetry_rows):
    """Score declared targets after release using encoder FK, independent of run completion."""
    if not any(wp.requested_tcp_xyz_m is not None for wp in waypoints):
        return []
    results = []
    spans = preview["compiled"]["phase_spans"]
    for wp, span, phase in zip(waypoints, spans[:len(waypoints)], preview["phase_fks"], strict=True):
        if wp.requested_tcp_xyz_m is None:
            continue
        target = np.asarray(wp.requested_tcp_xyz_m, dtype=float)
        result = dict(label=wp.label, source="encoder_fk", requested_tcp_xyz_m=target.tolist(),
                      passed=False, reason="incomplete_hold")
        results.append(result)
        # Step one is telemetry row zero. Never count the return or a later hold.
        end = span["end_idx"]
        tail = []
        for row in reversed(telemetry_rows[:end]):
            if (row["step"] != end - len(tail) or row["phase"] != f"{wp.label}_hold"
                    or not np.allclose(row["desired_deg"], span["target_deg"], atol=1e-6, rtol=0)):
                break
            tail.append(row)
            if len(tail) >= 6 and tail[0]["host_monotonic_s"] - row["host_monotonic_s"] >= 0.249999:
                break
        times = np.array([row["host_monotonic_s"] for row in reversed(tail)])
        if (len(tail) < 6 or not np.isfinite(times).all() or times[-1] - times[0] < 0.249999
                or np.any(np.diff(times) <= 0) or np.any(np.diff(times) > MAX_GAP_S)):
            continue
        xyz = np.array([row["jaw_xyz_m"] for row in tail])
        delta = np.abs(np.array(tail[0]["measured_deg"]) - span["target_deg"])
        if not np.isfinite(xyz).all() or not np.isfinite(delta).all():
            continue
        peak = float(np.linalg.norm(xyz - target, axis=1).max() * 1000)
        ik_error = float(np.linalg.norm(xyz[0] - phase["fk"]["jaw_xyz_m"]) * 1000)
        ok = peak <= 3 and ik_error <= 3 and max(delta[:5]) <= 1 and delta[5] <= 2
        result.update(passed=bool(ok), reason="within_tolerance" if ok else "target_missed",
                      hold_peak_mm=peak, endpoint_error_mm=ik_error, samples=len(tail),
                      observed_tcp_xyz_m=xyz[0].tolist(), joint_error_abs=delta.tolist())
    return results


def execute_plan(
    waypoints: Sequence[Waypoint],
    *,
    out_dir: Path,
    use_sysid_v2: bool = True,
    correct_unloaded_lift: bool = False,
    sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
    record_cameras: bool = True,
    camera_ready_timeout_s: float = 35.0,
    control_hz: float = CONTROL_HZ,
    body_excursion_limit_deg: float = 180.0,
    grip_contact_error_pct: float = 3.8,
    grip_hold_squeeze_pct: float = 2.2,
    grip_contact_settle_ticks: int = 2,
    grip_progress_epsilon_pct: float = 0.38,
    grip_contact_current_threshold: float = 14.0,
    sync_stale_goals: bool = False,
    align_terminal_hold: bool = True,
    park_align_hold_s: float = PARK_ALIGN_HOLD_S,
    gateway_factory: Callable[[], SO101PhysicalGateway] = make_digital_gateway,
    endpoint_fn: Callable[[], tuple[str, str]] = follower_endpoint,
    passive_fn: Callable[[str], dict[str, Any]] = read_follower_passive,
    capture_factory: Callable[..., Any] = Capture,
    exclusive_ctx: Callable[[Path], Any] = exclusive_session,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a pre-verified waypoint plan with continuous 3-camera recording.

    Guarantees:
    1. Offline ``preview_plan`` passes 100% of samples before any motor write.
    2. All 3 assigned cameras are streaming frames BEFORE arming (when ``record_cameras``).
    3. The gateway rechecks the passive pose and retained goals before arming.
    4. Every commanded tick passes ``SyncRoute`` and calibrated joint limits.
    5. ``release_with_trace()`` + independent zero-write torque-off readback in ``finally``.
    """
    vertical_park = bool(correct_unloaded_lift and waypoints and waypoints[-1].label == "park")
    if correct_unloaded_lift and (
        use_sysid_v2 or sync_stale_goals or align_terminal_hold != vertical_park or not record_cameras
        or not 0 < body_excursion_limit_deg <= (21.5 if vertical_park else 5.25)
    ):
        raise ValueError("Lift correction requires camera recording, a bounded command "
                         "envelope and no other compensation or goal alignment")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    capture = None
    capture_ready = threading.Event()
    capture_ended = threading.Event()
    capture_notes: list[str] = []
    camera_bundle_path: str | None = None
    registration: dict[str, Any] | None = None
    refused_before_activation = False
    release: dict[str, Any] | None = None
    after_passive: dict[str, Any] | None = None
    grip_events: list[dict[str, Any]] = []
    park_goal_alignment: dict[str, Any] | None = None

    with exclusive_ctx(ROOT):
        port, profile = endpoint_fn()
        before_passive = deepcopy(passive_fn(port))
        startup_policy = evaluate_runner_startup(before_passive, sync_stale_goals=sync_stale_goals)
        assessment = startup_policy["startup_assessment"]
        will_sync_goals = startup_policy["will_sync_goals"]
        if not startup_policy["admitted"]:
            errors.append(startup_policy["refusal"])
            try:
                after_passive = passive_fn(port)
                if not after_passive.get("all_six_torque_off", False):
                    errors.append(f"Post-check torque not all off: {after_passive.get('torque')}")
            except Exception as exc:
                errors.append(f"Post-check read error: {type(exc).__name__}: {exc}")
            receipt = {
                "schema": "sim2claw.robot_bench_run.v1",
                "proof_class": "physical_read_only",
                "completed_utc": datetime.now(UTC).isoformat(),
                "passed": False, "errors": errors, "startup_assessment": assessment,
                "startup_policy": startup_policy, "park_goal_alignment": None,
                "before_passive": before_passive, "after_passive": after_passive,
                "registration": None, "release": None, "release_issue": None,
                "use_sysid_v2": False, "preview": None, "tracking_summary": {},
                "grip_events": [], "camera_bundle": None, "timeline_image": None, "telemetry_path": None,
            }
            (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            if not isinstance(before_passive, dict) or not before_passive.get("all_six_torque_off", False):
                raise PhysicalGatewayError("Follower torque must be off before execute_plan.", details=receipt)
            return receipt
        expected_start = tuple(before_passive["raw"])
        expected_goals = tuple(before_passive["retained_goal_raw"])
        if record_cameras:
            _ensure_camera_helper_env()
        ff = (
            SysIDv2Feedforward.from_json(sysid_model_path)
            if (use_sysid_v2 and Path(sysid_model_path).exists())
            else None
        )
        cal = dict(calibration) if calibration is not None else load_calibration()
        start_deg = raw_to_units(cal, before_passive["raw"])

        # Step 1: 100% offline preview BEFORE starting cameras or motors
        preview = preview_plan(
            start_deg,
            waypoints,
            follower_profile=profile,
            calibration=cal,
            control_hz=control_hz,
        )
        if not preview["ok"]:
            raise PhysicalGatewayError(
                "Offline SyncRoute preview failed before arming: "
                + "; ".join(preview["violations"]),
                details={k: v for k, v in preview.items() if k != "compiled"},
            )
        compiled = preview["compiled"]
        lift = (LiftTracking(preview, waypoints, vertical_park=vertical_park)
                if correct_unloaded_lift else None)
        q_des = compiled["q_des"]
        labels = compiled["labels"]
        grip_latch_flags = compiled["grip_latch"]
        phase_spans = compiled["phase_spans"]

        kin = RobotKinematics(profile, calibration=cal)
        route = SyncRoute(profile)
        route.check_observation(start_deg)
        hold_deg = start_deg if will_sync_goals else raw_to_units(cal, expected_goals)
        route.check_power_transition(start_deg, hold_deg, lambda: None)
        if lift is not None:
            if lift.cap.max() > body_excursion_limit_deg:
                raise PhysicalGatewayError("Lift exceeds configured command travel")
            edge = start_deg + lift.DIRECTION * lift.cap
            route.check(start_deg, edge, lambda: None)
            route.check(edge, start_deg, lambda: None)
        gateway = gateway_factory()
        gateway.body_excursion_limit_degrees = float(body_excursion_limit_deg)

        # Step 2: Start all 3 cameras BEFORE arming!
        if record_cameras:
            def _notify(state: str, note: str, path: str | None = None) -> None:
                nonlocal camera_bundle_path
                capture_notes.append(f"{state}: {note}")
                if state == "recording":
                    capture_ready.set()
                if state == "idle":
                    if path:
                        camera_bundle_path = path
                    capture_ended.set()

            capture = capture_factory(
                ROOT,
                {"proof_class": "physical_robot_bench", "scope": "robot_bench_v1"},
                _notify,
            )
            camera_bundle_path = str(capture.path)
            capture.thread.start()
            deadline = time.monotonic() + camera_ready_timeout_s
            while not capture_ready.is_set() and not capture_ended.is_set():
                if time.monotonic() > deadline:
                    capture.stop("Camera startup timed out before arming")
                    capture.thread.join()
                    raise PhysicalGatewayError(
                        "Cameras failed to start before arming: " + "; ".join(capture_notes)
                    )
                capture.sample(time.monotonic(), {"phase": "pre_arm_torque_off"})
                time.sleep(0.05)
            if capture_ended.is_set():
                capture.thread.join()
                raise PhysicalGatewayError(
                    "Camera capture ended before arming: " + "; ".join(capture_notes)
                )

        def _check_alive() -> None:
            if record_cameras and capture_ended.is_set():
                raise PhysicalGatewayError(
                    "Camera recording stopped mid-run: " + "; ".join(capture_notes)
                )

        dt = 1.0 / control_hz
        telem_path = out_dir / "telemetry.jsonl"
        try:
            registration = gateway.arm_digital_leader(
                route=route, check_alive=_check_alive,
                expected_start_raw=expected_start, preview_retained_raw=expected_goals,
                sync_stale_goals_to_measured=sync_stale_goals,
            )
            if ff is not None:
                ff.reset()
            measured = np.asarray(registration["loaded_settle"][-1]["position"], dtype=np.float64)
            lower = np.asarray(gateway.lower_limits, dtype=np.float64)
            upper = np.asarray(gateway.upper_limits, dtype=np.float64)

            t_start = gateway.clock()
            observed_at = t_start
            last_dispatch = t_start
            previous_cmd = start_deg
            latched_grip_pct: float | None = None
            prev_grip_meas: float | None = None
            stall_ticks = 0
            was_grip_latch = False

            with telem_path.open("w", encoding="utf-8") as log_f:
                for k in range(1, len(q_des)):
                    due = t_start + k * dt
                    if lift is not None:
                        # No catch-up burst after a slow observation.
                        due = max(due, last_dispatch + dt)
                    while (rem := due - gateway.clock()) > 0.0:
                        gateway.sleep(min(rem, 0.004))
                    _check_alive()

                    in_latch = bool(grip_latch_flags[k])
                    if in_latch and not was_grip_latch:
                        latched_grip_pct = None
                        prev_grip_meas = float(measured[5])
                        stall_ticks = 0
                    elif not in_latch:
                        latched_grip_pct = None
                        stall_ticks = 0
                    was_grip_latch = in_latch

                    desired = q_des[k].copy()
                    if in_latch:
                        if latched_grip_pct is not None:
                            desired[5] = latched_grip_pct
                        else:
                            # Never command more than grip_contact_error_pct below measured
                            floor_pct = float(measured[5] - grip_contact_error_pct)
                            desired[5] = max(float(desired[5]), floor_pct)

                    if lift is not None:
                        cmd = lift.step(k, measured)
                        if np.any(cmd < lower) or np.any(cmd > upper):
                            raise PhysicalGatewayError("Lift command outside calibrated limits")
                        route.check(previous_cmd, cmd, _check_alive)
                        if gateway.clock() - observed_at > MAX_GAP_S:
                            raise PhysicalGatewayError("Stale lift feedback")
                    elif ff is not None:
                        q_traj_for_ff = q_des
                        cmd_ff = ff.step(
                            q_traj_for_ff,
                            k,
                            dt,
                            measured,
                            lower_limits=lower,
                            upper_limits=upper,
                            grip_contact_mode=in_latch,
                        )
                        # Smooth 0.5 s ramp-in on feedforward offset at session start
                        ramp = min(1.0, (k * dt) / 0.5)
                        cmd = desired + ramp * (cmd_ff - desired)
                        if in_latch:
                            cmd[5] = desired[5]
                    else:
                        cmd = desired.copy()

                    cmd = np.clip(cmd, lower, upper)
                    route.check_observation(cmd)

                    elapsed = k * dt
                    if lift is not None:
                        last_dispatch = gateway.clock()
                    gateway.leader.set_target(cmd)
                    sample = gateway.sample(elapsed)
                    measured = np.asarray(
                        sample["follower_actual_position_degrees"], dtype=np.float64
                    )
                    sent = np.asarray(sample["follower_command_degrees"], dtype=np.float64)
                    host_now = gateway.clock()
                    if lift is not None:
                        lift.observe(measured)
                        if (not np.allclose(sent, cmd, atol=1e-7, rtol=0)
                                or sample.get("current_telemetry_stale")
                                or not 0 < host_now - observed_at <= MAX_GAP_S):
                            raise PhysicalGatewayError("Altered lift command or late feedback")
                        observed_at, previous_cmd = host_now, sent

                    # Freeze-on-Contact-Stall compliant grasp during grip_contact_latch phase
                    if in_latch and latched_grip_pct is None:
                        g_err = float(measured[5] - sent[5])
                        g_prog = (
                            abs(float(measured[5]) - prev_grip_meas)
                            if prev_grip_meas is not None
                            else 999.0
                        )
                        cur_map = sample.get("available_motor_current_raw") or {}
                        g_cur = float(cur_map.get("gripper") or 0.0)
                        stalled_now = g_prog <= grip_progress_epsilon_pct
                        if g_err >= grip_contact_error_pct * 0.72 and stalled_now:
                            stall_ticks += 1
                        else:
                            stall_ticks = 0
                        prev_grip_meas = float(measured[5])
                        current_freeze = (
                            g_cur >= grip_contact_current_threshold
                            and g_err >= 1.5
                            and stalled_now
                        )
                        if stall_ticks >= grip_contact_settle_ticks or current_freeze:
                            latched_grip_pct = float(
                                np.clip(
                                    measured[5] - grip_hold_squeeze_pct,
                                    lower[5],
                                    upper[5],
                                )
                            )
                            grip_events.append(
                                {
                                    "step": k,
                                    "t": elapsed,
                                    "phase": labels[k],
                                    "trigger": "current_guard" if current_freeze else "kinematic_stall",
                                    "measured_grip_pct": float(measured[5]),
                                    "latched_target_pct": latched_grip_pct,
                                    "grip_err_pct": round(g_err, 2),
                                    "grip_progress_pct": round(g_prog, 3),
                                    "current_raw": sample.get("available_motor_current_raw"),
                                }
                            )

                    fk_now = kin.fk(measured)
                    row = {
                        "step": k,
                        "t": elapsed,
                        "host_monotonic_s": host_now,
                        "phase": labels[k],
                        "desired_deg": desired.tolist(),
                        "command_deg": sent.tolist(),
                        "measured_deg": measured.tolist(),
                        "desired_minus_measured_deg": (desired - measured).tolist(),
                        "jaw_xyz_m": fk_now["jaw_xyz_m"],
                        "jaw_above_board_mm": fk_now["jaw_above_board_mm"],
                        "current_raw": sample.get("available_motor_current_raw"),
                        **_sample_evidence(sample),
                        "latched_grip_pct": latched_grip_pct,
                    }
                    telemetry_rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=log_f)
                    if k % 20 == 0:
                        log_f.flush()
                    if capture is not None:
                        capture.sample(host_now, row)

                if align_terminal_hold and telemetry_rows and len(q_des) > 1:
                    if lift is not None and not all(
                        item["passed"] for item in score_bench_targets(waypoints, preview, telemetry_rows)
                    ):
                        raise PhysicalGatewayError("Unverified target. No park alignment.")
                    expected_end = q_des[-1].copy()
                    park_goal_alignment = plan_terminal_goal_alignment(
                        telemetry_rows,
                        expected_end,
                        cal,
                        lower=lower,
                        upper=upper,
                        route=route,
                        last_cmd=sent,
                        in_latch=bool(grip_latch_flags[-1]),
                        now_monotonic_s=gateway.clock(),
                        allowed_phases=DESIGNATED_PARK_HOLD_PHASES,
                    )
                    if park_goal_alignment["eligible"]:
                        q_align = np.asarray(park_goal_alignment["target_deg"], dtype=np.float64)
                        target_raw = list(park_goal_alignment["target_raw"])
                        delta = q_align - sent
                        delta[4] = shortest_delta_degrees(float(q_align[4]), float(sent[4]))
                        max_delta = float(np.max(np.abs(delta)))
                        if lift is not None and np.any(abs(delta[[0, 4, 5]]) > 1e-7):
                            raise PhysicalGatewayError("Stationary axis changed at park")
                        ramp_step = lift.STEP if lift is not None else PARK_ALIGN_RAMP_MAX_STEP
                        ramp_ticks = (
                            min(10, max(1, int(math.ceil(max_delta / ramp_step))))
                            if max_delta > ramp_step
                            else 0
                        )
                        hold_ticks = max(PARK_ALIGN_MIN_HOLD_SAMPLES, int(round(park_align_hold_s * control_hz)))
                        park_goal_alignment["attempted"] = True
                        park_goal_alignment["ramp_samples"] = ramp_ticks
                        park_goal_alignment["hold_samples"] = hold_ticks
                        start_cmd = sent.copy()
                        step_idx = len(q_des) - 1
                        hold_span_start: int | None = None
                        prev_obs_s = float(telemetry_rows[-1]["host_monotonic_s"])
                        for sub_idx in range(ramp_ticks + hold_ticks):
                            step_idx += 1
                            due = prev_obs_s + dt
                            while (rem := due - gateway.clock()) > 0.0:
                                gateway.sleep(min(rem, 0.004))
                            _check_alive()
                            dispatch_now = gateway.clock()
                            if not 0.0 <= dispatch_now - prev_obs_s <= MAX_GAP_S:
                                raise PhysicalGatewayError(
                                    f"Stale observation before terminal park goal alignment ({dispatch_now - prev_obs_s:.3f}s)."
                                )
                            if sub_idx < ramp_ticks:
                                alpha = (sub_idx + 1) / float(ramp_ticks)
                                cmd = start_cmd + alpha * delta
                                phase_name = "park_goal_align_ramp"
                            else:
                                if hold_span_start is None:
                                    hold_span_start = len(telemetry_rows)
                                cmd = q_align.copy()
                                phase_name = "park_goal_align_hold"
                            cmd = np.clip(cmd, lower, upper)
                            route.check_observation(cmd)
                            elapsed = step_idx * dt
                            gateway.leader.set_target(cmd)
                            sample = gateway.sample(elapsed, park_observed_at=prev_obs_s)
                            measured = np.asarray(sample["follower_actual_position_degrees"], dtype=np.float64)
                            sent = np.asarray(sample["follower_command_degrees"], dtype=np.float64)
                            host_now = gateway.clock()
                            if not 0.0 < host_now - prev_obs_s <= MAX_GAP_S:
                                raise PhysicalGatewayError(
                                    f"Stale or non-monotonic sample during terminal park goal alignment ({host_now - prev_obs_s:.3f}s)."
                                )
                            prev_obs_s = host_now
                            fk_now = kin.fk(measured)
                            if lift is not None:
                                lift.observe(measured)
                                offset = np.array(fk_now["jaw_xyz_m"]) - waypoints[-1].requested_tcp_xyz_m
                                if (np.linalg.norm(offset) > .003
                                        or not np.allclose(sent, cmd, rtol=0, atol=1e-7)
                                        or sample.get("current_telemetry_stale")):
                                    raise PhysicalGatewayError("Park tracking or feedback failed")
                            row = {
                                "step": step_idx,
                                "t": elapsed,
                                "host_monotonic_s": host_now,
                                "phase": phase_name,
                                "desired_deg": cmd.tolist(),
                                "command_deg": sent.tolist(),
                                "measured_deg": measured.tolist(),
                                "desired_minus_measured_deg": (cmd - measured).tolist(),
                                "jaw_xyz_m": fk_now["jaw_xyz_m"],
                                "jaw_above_board_mm": fk_now["jaw_above_board_mm"],
                                "current_raw": sample.get("available_motor_current_raw"),
                                **_sample_evidence(sample),
                                "latched_grip_pct": None,
                            }
                            telemetry_rows.append(row)
                            print(json.dumps(row, allow_nan=False), file=log_f)
                            if capture is not None:
                                capture.sample(host_now, row)
                            meas_raw = units_to_raw(cal, measured)
                            drift = [abs(m - s) for m, s in zip(meas_raw, target_raw, strict=True)]
                            err_plan = measured - expected_end
                            err_plan[4] = shortest_delta_degrees(float(measured[4]), float(expected_end[4]))
                            if (max(drift) > RAW_TOLERANCE
                                    or float(np.max(np.abs(err_plan[:5]))) > PARK_ALIGN_ARM_TOL_DEG
                                    or abs(float(err_plan[5])) > PARK_ALIGN_JAW_TOL_PCT):
                                raise PhysicalGatewayError(
                                    f"Joint drifted during terminal park goal alignment: drift_counts={drift}"
                                )
                        log_f.flush()
                        if hold_span_start is not None:
                            phase_spans.append(
                                {
                                    "label": "park_goal_align_hold",
                                    "start_idx": hold_span_start,
                                    "end_idx": len(telemetry_rows) - 1,
                                    "target_deg": q_align.tolist(),
                                    "grip_contact_latch": False,
                                }
                            )
                        final_raw = units_to_raw(cal, measured)
                        final_cmd_raw = units_to_raw(cal, sent)
                        after_res = [m - c for m, c in zip(final_raw, final_cmd_raw, strict=True)]
                        park_goal_alignment["residual_counts_after"] = after_res
                        park_goal_alignment["verified"] = (
                            final_cmd_raw == target_raw
                            and max(abs(x) for x in after_res) <= RAW_TOLERANCE
                        )
        except BaseException as exc:
            refused_before_activation = registration is None and _activation_refused(exc)
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                if gateway.connected:
                    release = gateway.release_with_trace()
                else:
                    gateway.close()
            except BaseException as rel_exc:
                errors.append(f"Release error: {type(rel_exc).__name__}: {rel_exc}")
            if capture is not None:
                try:
                    capture.stop("; ".join(errors) if errors else None)
                    capture.thread.join()
                except Exception as cam_exc:
                    errors.append(f"Camera stop error: {cam_exc}")
            try:
                after_passive = passive_fn(port)
                if not after_passive.get("all_six_torque_off", False):
                    errors.append(
                        f"Post-run torque not all off: {after_passive.get('torque')}"
                    )
            except BaseException as post_exc:
                errors.append(f"Post-run read error: {type(post_exc).__name__}: {post_exc}")

    issue = None if refused_before_activation and release is None else release_issue(release, after_passive or {})
    if issue:
        errors.append(issue)

    targets = score_bench_targets(waypoints, preview, telemetry_rows)
    for result in targets:
        if not result["passed"]:
            errors.append(f"{result['label']}: {result['reason']}")

    # Step 3: Render annotated 3-camera timeline contact sheet for easy visual verification
    timeline_path = None
    if camera_bundle_path and telemetry_rows and Path(camera_bundle_path).exists():
        try:
            tl = build_timeline_contact_sheet(
                Path(camera_bundle_path),
                telemetry_rows,
                phase_spans,
                out_dir / "timeline.jpg",
            )
            timeline_path = str(tl) if tl is not None else None
        except Exception as exc:
            errors.append(f"Timeline render note: {exc}")

    # Compute concise tracking stats
    tracking_summary: dict[str, Any] = {}
    if telemetry_rows:
        errs = np.array([r["desired_minus_measured_deg"] for r in telemetry_rows])
        tracking_summary = {
            "samples": len(telemetry_rows),
            "duration_s": float(telemetry_rows[-1]["t"]),
            "arm5_rmse_deg": float(np.sqrt(np.mean(errs[:, :5] ** 2))),
            "per_joint_rmse_deg": [round(float(x), 3) for x in np.sqrt(np.mean(errs ** 2, axis=0))],
            "per_joint_max_abs_deg": [round(float(x), 3) for x in np.max(np.abs(errs), axis=0)],
        }

    receipt = {
        "schema": "sim2claw.robot_bench_run.v1",
        "proof_class": "physical_robot_bench",
        "completed_utc": datetime.now(UTC).isoformat(),
        "passed": not errors,
        "release_issue": issue,
        "release_offsets": release_offsets(release, after_passive),
        "joint_units": dict(zip(ROBOT_JOINTS, ["deg"] * 5 + ["percent"], strict=True)),
        "errors": errors,
        "use_sysid_v2": bool(ff is not None),
        "correct_unloaded_lift": correct_unloaded_lift,
        "startup_assessment": assessment,
        "startup_policy": startup_policy,
        "park_goal_alignment": park_goal_alignment,
        "before_passive": before_passive,
        "after_passive": after_passive,
        "preview": {k: v for k, v in preview.items() if k != "compiled"},
        "tracking_summary": tracking_summary,
        "target_checks": targets,
        "grip_events": grip_events,
        "camera_bundle": camera_bundle_path,
        "timeline_image": timeline_path,
        "telemetry_path": str(telem_path),
        "registration": registration,
        "release": release,
        "movement_record_path": None,
        "movement_record_summary": None,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if telemetry_rows:
        try:
            from .movement_records import (
                movement_record_from_bench_run,
                summarize_movement_record,
                write_movement_record,
            )

            record = movement_record_from_bench_run(out_dir)
            if record is not None:
                mr_path = out_dir / "movement_record.json"
                write_movement_record(mr_path, record)
                receipt["movement_record_path"] = str(mr_path)
                receipt["movement_record_summary"] = summarize_movement_record(record)
                (out_dir / "receipt.json").write_text(
                    json.dumps(receipt, indent=2), encoding="utf-8"
                )
        except Exception:
            pass
    return receipt


def load_waypoint_plan(plan_path: Path) -> tuple[list[Waypoint], dict[str, Any]]:
    """Load a declarative JSON plan (list of waypoints + optional execution options)."""
    raw = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items, opts = raw, {}
    else:
        items = raw["waypoints"]
        opts = {k: v for k, v in raw.items() if k != "waypoints"}
    waypoints = [
        Waypoint(
            label=str(item["label"]),
            target_deg=item.get("target_deg"),
            duration_s=item.get("duration_s"),
            hold_s=float(item.get("hold_s", 0.0)),
            max_speed_deg_s=float(item.get("max_speed_deg_s", 16.0)),
            max_gripper_speed_pct_s=float(item.get("max_gripper_speed_pct_s", 28.0)),
            grip_contact_latch=bool(item.get("grip_contact_latch", False)),
            requested_tcp_xyz_m=item.get("requested_tcp_xyz_m"),
        )
        for item in items
    ]
    return waypoints, opts


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="SO-101 Robot Bench Observation, Offline Preview & Recorded Execution CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    obs = sub.add_parser("observe", help="Zero-write servo + FK + 3-camera dashboard capture")
    obs.add_argument("--out", required=True, help="Output directory")
    obs.add_argument("--no-cameras", action="store_true")

    prev = sub.add_parser("preview", help="100% offline SyncRoute + FK trajectory check for a JSON plan")
    prev.add_argument("--plan", required=True, help="Path to waypoint plan JSON")
    prev.add_argument("--from-hardware", action="store_true", help="Read current passive start pose from follower")
    prev.add_argument("--sync-stale-goals", action="store_true",
                      help="Explicit supervised recovery: admit stale (>6 count) retained goals for measured-pose sync.")

    run_p = sub.add_parser("run-plan", help="Execute a JSON waypoint plan with continuous 3-camera recording")
    run_p.add_argument("--plan", required=True, help="Path to waypoint plan JSON")
    run_p.add_argument("--out", required=True, help="Output directory for receipt, telemetry & timeline")
    run_p.add_argument("--no-sysid-v2", action="store_true")
    run_p.add_argument("--sync-stale-goals", action="store_true",
                       help="Explicit supervised recovery: synchronize stale (>6 count) retained goals to measured encoders before enable.")

    args = parser.parse_args()
    if args.cmd == "observe":
        state = observe_workcell(Path(args.out), capture_cameras=not args.no_cameras)
        print(json.dumps({k: v for k, v in state.items() if k != "passive"}, indent=2))
    elif args.cmd == "preview":
        waypoints, opts = load_waypoint_plan(Path(args.plan))
        if args.from_hardware:
            with exclusive_session(ROOT):
                port, profile = follower_endpoint()
                passive = read_follower_passive(port)
            policy = evaluate_runner_startup(passive, sync_stale_goals=args.sync_stale_goals)
            assessment = policy["startup_assessment"]
            if assessment["state"] == "invalid_observation":
                print(json.dumps({"ok": False, "trajectory_ok": None, "startup_assessment": assessment, "startup_policy": policy}, indent=2))
                return 2
            start_deg = raw_to_units(load_calibration(), passive["raw"]).tolist()
        else:
            profile = RECALIBRATED_FOLLOWER_PROFILE
            start_deg = opts.get("start_deg", [0.0, -99.0, 92.5, -98.0, -73.0, 2.0])
        res = preview_plan(start_deg, waypoints, follower_profile=profile)
        if args.from_hardware:
            res["startup_assessment"] = assessment
            res["startup_policy"] = policy
            res["trajectory_ok"] = res["ok"]
            res["ok"] = res["trajectory_ok"] and policy["admitted"]
        print(json.dumps({k: v for k, v in res.items() if k != "compiled"}, indent=2))
        return 0 if res["ok"] else 2
    elif args.cmd == "run-plan":
        waypoints, opts = load_waypoint_plan(Path(args.plan))
        receipt = execute_plan(
            waypoints,
            out_dir=Path(args.out),
            use_sysid_v2=not args.no_sysid_v2,
            record_cameras=True,
            sync_stale_goals=args.sync_stale_goals,
            body_excursion_limit_deg=float(opts.get("body_excursion_limit_deg", 180.0)),
            grip_contact_error_pct=float(opts.get("grip_contact_error_pct", 5.0)),
            grip_hold_squeeze_pct=float(opts.get("grip_hold_squeeze_pct", 3.5)),
            grip_contact_settle_ticks=int(opts.get("grip_contact_settle_ticks", 5)),
        )
        print(
            json.dumps(
                {
                    "passed": receipt["passed"],
                    "errors": receipt["errors"],
                    "startup_assessment": receipt["startup_assessment"],
                    "tracking_summary": receipt["tracking_summary"],
                    "target_checks": receipt.get("target_checks", []),
                    "grip_events": receipt["grip_events"],
                    "camera_bundle": receipt["camera_bundle"],
                    "timeline_image": receipt["timeline_image"],
                    "after_passive_torque_off": (receipt["after_passive"] or {}).get("all_six_torque_off"),
                },
                indent=2,
            )
        )
        return 0 if receipt["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
