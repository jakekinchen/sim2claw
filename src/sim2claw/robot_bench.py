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
5. ``execute_plan(...)`` — cold-boot-safe arming through ``SO101PhysicalGateway``
   with all 3 cameras verified recording BEFORE torque enable through post-
   release independent zero-write verification, auto-generating
   ``telemetry.jsonl``, ``timeline.jpg``, and ``tracking_plot.png``.
"""

from __future__ import annotations

import argparse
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

from .action_harness.contracts import sha256_file, sha256_of
from .digital_follower import (
    CONTROL_HZ,
    ROOT,
    follower_endpoint,
    make_digital_gateway,
    read_follower_passive,
)
from .physical_gateway import (
    PhysicalGatewayError,
    ROBOT_JOINTS,
    SO101PhysicalGateway,
    shortest_delta_degrees,
)
from .physical_sim_replay import physical_values_to_sim
from .sync_capture import Camera, Capture, assigned_cameras, inventory
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from .sync_session import exclusive_session

DEFAULT_LIVE_CAMERA_HELPER = ROOT / "runs/bin/so101-live-camera-recorder"
DEFAULT_CAMERA_HELPER = Path(
    "/Applications/SO101SyncButton.app/Contents/Resources/so101-camera-recorder"
)
DEFAULT_SYSID_V2_MODEL = Path(
    "/Users/kelly/Developer/world-forge/outputs/sysid/so101_physical_bench_v2/candidate_actuator_model.json"
)
DEFAULT_CALIBRATION_PATH = Path.home() / (
    ".cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json"
)
DEFAULT_MASS_PROFILE_INNOMAKER = (
    ROOT / "calibration/so101/follower_mass_profile_innomaker_v1.json"
)
SYSID_JOINT_ORDER: tuple[str, ...] = (
    "rotation",
    "pitch",
    "elbow",
    "wrist_pitch",
    "wrist_roll",
    "jaw",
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
        route_check = SyncRoute(self.profile)
        sync_ok, sync_err = True, None
        try:
            route_check.check_observation(q_arr)
        except Exception as exc:
            sync_ok, sync_err = False, str(exc)
        return {
            "jaw_xyz_m": jaw_xyz.tolist(),
            "jaw_xmat_3x3": jaw_R.tolist(),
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


# --- SysID v2 coupled-gravity + stick-slip feedforward controller ------------


class SysIDv2Feedforward:
    """Strictly causal inverse of ``world-forge``'s ``PhysicalActuatorModel``.

    Converts a smooth planned trajectory ``q_des[k]`` (degrees / %) into
    feedforward commands ``u_cmd`` that pre-compensate transport delay, coupled
    planar gravity sag, first-order lag, and Coulomb stick-slip deadband, plus
    a tightly bounded outer-loop integral trim (disabled on gripper contact).
    """

    def __init__(
        self,
        model_payload: Mapping[str, Any],
        *,
        deadband_gain: float = 0.65,
        vel_lead_gain: float = 0.75,
        integral_gain: float = 0.5,
        integral_limit_deg: float = 2.5,
        integral_deadband_deg: float = 0.25,
        max_ff_offset_deg: float = 5.5,
        gravity_assist_lead_scale: float = 0.35,
    ) -> None:
        m = model_payload["model"] if "model" in model_payload else model_payload
        pj = m["per_joint"]
        self.delay_s = np.array([float(pj[n]["delay_s"]) for n in SYSID_JOINT_ORDER])
        self.tau_s = np.array([float(pj[n]["tau_s"]) for n in SYSID_JOINT_ORDER])
        self.deadband = np.array([float(pj[n]["deadband"]) for n in SYSID_JOINT_ORDER])
        self.bias = np.array([float(pj[n]["bias"]) for n in SYSID_JOINT_ORDER])

        cg = m.get("coupled_planar_gravity", {})
        self.grav_enabled = bool(cg.get("enabled", False))
        self.sign_elbow = float(cg.get("sign_elbow", -1.0))
        self.sign_wrist = float(cg.get("sign_wrist", 1.0))
        self.gp = np.array(cg.get("pitch_coefs_sin_cos_th1_th12_th123", [0.0] * 6), dtype=float)
        self.ge = np.array(cg.get("elbow_coefs_sin_cos_th12_th123", [0.0] * 4), dtype=float)
        self.gw = np.array(cg.get("wrist_pitch_coefs_sin_cos_th123", [0.0] * 2), dtype=float)

        self.deadband_gain = float(deadband_gain)
        self.vel_lead_gain = float(vel_lead_gain)
        self.integral_gain = float(integral_gain)
        self.integral_limit_deg = float(integral_limit_deg)
        self.integral_deadband_deg = float(integral_deadband_deg)
        self.max_ff_offset_deg = float(max_ff_offset_deg)
        self.gravity_assist_lead_scale = float(np.clip(gravity_assist_lead_scale, 0.0, 1.0))
        self.trim_deg = np.zeros(6, dtype=np.float64)

    @classmethod
    def from_json(cls, path: Path = DEFAULT_SYSID_V2_MODEL, **kwargs: Any) -> "SysIDv2Feedforward":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), **kwargs)

    def reset(self) -> None:
        self.trim_deg[:] = 0.0

    def _to_model_units(self, q_deg: np.ndarray) -> np.ndarray:
        q = np.asarray(q_deg, dtype=np.float64).copy()
        q[:5] = np.deg2rad(q[:5])
        q[5] /= 100.0
        return q

    def _from_model_units(self, q_mod: np.ndarray) -> np.ndarray:
        out = np.asarray(q_mod, dtype=np.float64).copy()
        out[:5] = np.rad2deg(out[:5])
        out[5] *= 100.0
        return out

    def _gravity_sag_model_units(self, q_mod: np.ndarray) -> np.ndarray:
        g = np.zeros(6, dtype=np.float64)
        if not self.grav_enabled:
            return g
        th1 = float(q_mod[1])
        th12 = th1 + self.sign_elbow * float(q_mod[2])
        th123 = th12 + self.sign_wrist * float(q_mod[3])
        s1, c1 = math.sin(th1), math.cos(th1)
        s12, c12 = math.sin(th12), math.cos(th12)
        s123, c123 = math.sin(th123), math.cos(th123)
        g[1] = (
            self.gp[0] * s1 + self.gp[1] * c1
            + self.gp[2] * s12 + self.gp[3] * c12
            + self.gp[4] * s123 + self.gp[5] * c123
        )
        g[2] = self.ge[0] * s12 + self.ge[1] * c12 + self.ge[2] * s123 + self.ge[3] * c123
        g[3] = self.gw[0] * s123 + self.gw[1] * c123
        return g

    def step(
        self,
        q_des_traj: np.ndarray,
        idx: int,
        dt_s: float,
        q_meas_deg: np.ndarray,
        *,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        grip_contact_mode: bool = False,
    ) -> np.ndarray:
        """Compute bounded feedforward command for sample ``idx``."""
        n = len(q_des_traj)
        q_now = q_des_traj[min(idx, n - 1)]
        q_lead = np.empty(6, dtype=np.float64)
        qdot_lead = np.empty(6, dtype=np.float64)

        for j in range(6):
            shift = self.delay_s[j] / max(dt_s, 1e-6)
            pos = min(float(idx) + shift, float(n - 1))
            i0 = int(math.floor(pos))
            i1 = min(i0 + 1, n - 1)
            frac = pos - i0
            q_lead[j] = (1.0 - frac) * q_des_traj[i0, j] + frac * q_des_traj[i1, j]
            i_prev = max(i0 - 1, 0)
            i_next = min(i0 + 1, n - 1)
            span = max((i_next - i_prev) * dt_s, dt_s)
            qdot_lead[j] = (q_des_traj[i_next, j] - q_des_traj[i_prev, j]) / span

        q_lead_mod = self._to_model_units(q_lead)
        qdot_mod = self._to_model_units(qdot_lead)
        grav_mod = self._gravity_sag_model_units(q_lead_mod)
        eq_mod = self.bias + grav_mod

        # Residual error drives smooth stick-slip direction + tiny bounded trim
        err_deg = q_now - q_meas_deg
        err_deg[4] = shortest_delta_degrees(float(q_now[4]), float(q_meas_deg[4]))
        err_mod = self._to_model_units(err_deg)

        # Effective velocity + residual error determines Coulomb deadband breakaway direction
        drive_signal = qdot_mod + 2.0 * err_mod
        db_comp_mod = self.deadband_gain * self.deadband * np.tanh(drive_signal / 0.04)
        vel_comp_mod = self.vel_lead_gain * self.tau_s * qdot_mod

        # When static equilibrium compensation (-eq_mod) already drives a planar joint in
        # the same direction as desired velocity qdot_mod, static torque already assists
        # Coulomb breakaway; damp velocity & deadband lead so FF does not double-count
        # breakaway and overshoot (e.g. elbow unfolding downward at deep reach).
        for j in (1, 2, 3):
            if (-eq_mod[j]) * qdot_mod[j] > 1e-6:
                vel_comp_mod[j] *= self.gravity_assist_lead_scale
                db_comp_mod[j] *= self.gravity_assist_lead_scale

        ff_offset_deg = self._from_model_units(-eq_mod + vel_comp_mod + db_comp_mod)
        # Bound pure feedforward offset symmetrically so model extrapolation can never jump
        ff_offset_deg[:5] = np.clip(
            ff_offset_deg[:5], -self.max_ff_offset_deg, self.max_ff_offset_deg
        )
        ff_offset_deg[5] = float(np.clip(ff_offset_deg[5], -4.0, 4.0))

        # Bounded outer-loop integral trim (arm joints only; zero on gripper contact)
        for j in range(5):
            if abs(err_deg[j]) > self.integral_deadband_deg:
                step_i = np.clip(self.integral_gain * err_deg[j] * dt_s, -0.35, 0.35)
                self.trim_deg[j] = float(
                    np.clip(
                        self.trim_deg[j] + step_i,
                        -self.integral_limit_deg,
                        self.integral_limit_deg,
                    )
                )
        if grip_contact_mode:
            self.trim_deg[5] = 0.0
            ff_offset_deg[5] = 0.0
        else:
            if abs(err_deg[5]) > 0.5:
                step_g = np.clip(0.4 * err_deg[5] * dt_s, -0.5, 0.5)
                self.trim_deg[5] = float(np.clip(self.trim_deg[5] + step_g, -2.5, 2.5))

        cmd = q_lead + ff_offset_deg + self.trim_deg
        # Keep gripper strictly monotonic during contact close (never lead past target)
        if grip_contact_mode:
            cmd[5] = q_now[5]
        return np.clip(cmd, lower_limits, upper_limits)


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


def _smoothstep_segment(start: np.ndarray, target: np.ndarray, steps: int) -> np.ndarray:
    steps = max(1, int(steps))
    delta = target - start
    delta[4] = shortest_delta_degrees(float(target[4]), float(start[4]))
    s = np.linspace(1.0 / steps, 1.0, steps)
    w = s * s * (3.0 - 2.0 * s)
    return start[None, :] + w[:, None] * delta[None, :]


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
        delta[4] = abs(shortest_delta_degrees(float(nxt[4]), float(cur[4])))
        max_body = float(np.max(delta[:5]))
        max_grip = float(delta[5])

        if max_body > 1e-6 or max_grip > 1e-6:
            # Cubic smoothstep w(s) = 3s^2 - 2s^3 has peak derivative w'(0.5) = 1.5.
            # Scale arm-body duration by 1.5 so actual peak arm joint velocity never exceeds
            # max_speed_deg_s (preventing saturation against SO101PhysicalGateway's per-tick arm cap),
            # while preserving nominal gripper closing speed relative to contact-stall thresholds.
            smoothstep_peak_factor = 1.5
            min_dur = max(
                smoothstep_peak_factor * max_body / max(wp.max_speed_deg_s, 1.0),
                max_grip / max(wp.max_gripper_speed_pct_s, 1.0),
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
        delta0[4] = abs(shortest_delta_degrees(float(q[4]), float(q_des[0, 4])))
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


def extract_frames_by_indices(
    video_path: Path, frame_indices: Sequence[int]
) -> dict[int, np.ndarray]:
    """Sequentially decode exact 0-based frames from a (potentially VFR) video file.

    AVFoundation ``.mov`` captures use variable frame rates (VFR), where OpenCV random-access
    ``CAP_PROP_POS_FRAMES`` seeks by nominal FPS and drifts by tens to hundreds of frames.
    Walking sequentially with ``cap.grab()`` and calling ``cap.retrieve()`` only on requested
    indices is bit-exact for VFR videos while avoiding unnecessary color conversions.
    """
    targets = {int(i) for i in frame_indices if int(i) >= 0}
    if not targets or not video_path.exists():
        return {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {}
    out: dict[int, np.ndarray] = {}
    max_idx = max(targets)
    try:
        for idx in range(max_idx + 1):
            if not cap.grab():
                break
            if idx in targets:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    out[idx] = frame
    finally:
        cap.release()
    return out


def extract_frame_nearest_host_s(
    cam_dir: Path, target_host_s: float
) -> tuple[np.ndarray | None, float | None, int | None]:
    """Decode the single frame from ``cam_dir/video.mov`` closest to ``target_host_s`` (VFR-safe)."""
    index_path = cam_dir / "frames.jsonl"
    video_path = cam_dir / "video.mov"
    if not index_path.exists() or not video_path.exists():
        return None, None, None
    best_idx, best_dt, best_stamp = None, float("inf"), None
    with index_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            dt = abs(float(row["host_monotonic_s"]) - target_host_s)
            if dt < best_dt:
                best_dt = dt
                best_idx = int(row["frame"])
                best_stamp = float(row["host_monotonic_s"])
    if best_idx is None:
        return None, None, None
    frames = extract_frames_by_indices(video_path, [best_idx])
    return frames.get(best_idx), best_stamp, best_idx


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
    # Batch VFR-safe sequential decoding once per camera across all picked timestamps
    cam_frames_by_pick: dict[str, list[np.ndarray | None]] = {}
    for cam in order:
        cam_dir = bundle_dir / cam
        index_path = cam_dir / "frames.jsonl"
        video_path = cam_dir / "video.mov"
        if not index_path.exists() or not video_path.exists():
            cam_frames_by_pick[cam] = [None] * len(picks)
            continue
        frame_rows = [
            json.loads(ln)
            for ln in index_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not frame_rows:
            cam_frames_by_pick[cam] = [None] * len(picks)
            continue
        ts_arr = np.array([float(r["host_monotonic_s"]) for r in frame_rows], dtype=np.float64)
        idx_arr = [int(r["frame"]) for r in frame_rows]
        chosen_indices = [
            idx_arr[int(np.argmin(np.abs(ts_arr - float(telemetry_rows[t_idx]["host_monotonic_s"]))))]
            for _, t_idx in picks
        ]
        decoded = extract_frames_by_indices(video_path, chosen_indices)
        cam_frames_by_pick[cam] = [decoded.get(fi) for fi in chosen_indices]

    tile_h = int(round(tile_width * 9 / 16))
    rows_img: list[np.ndarray] = []
    for pick_pos, (label, idx) in enumerate(picks):
        row = telemetry_rows[idx]
        t_rel = float(row["t"])
        meas = row.get("measured_deg", [])
        jaw = row.get("jaw_xyz_m", [])
        subtitle = (
            f"t={t_rel:.2f}s | q={[round(x, 1) for x in meas]} | "
            f"jaw={[round(x * 1000, 1) for x in jaw]}mm"
        )
        tiles: list[np.ndarray] = []
        for cam in order:
            frame = cam_frames_by_pick[cam][pick_pos]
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
            f"SO-101 Workcell Observation | {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')} | torque={passive['torque']} | sync_route_ok={fk['sync_route_ok']}",
            f"q_deg={[round(float(x), 2) for x in q_deg]} | raw={raw} | retained_goals={passive['retained_goal_raw']}",
            f"jaw_xyz_mm={[round(x * 1000, 1) for x in fk['jaw_xyz_m']]} | above_board={fk['jaw_above_board_mm']:.1f}mm | jaw_clear={fk['lowest_jaw_above_table_mm']:.1f}mm | gap={fk['housing_gap_mm']:.1f}mm",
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
        "q_deg": q_deg.tolist(),
        "fk": fk,
        "camera_files": camera_files,
        "dashboard": dashboard_path,
    }
    (out_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


# --- Live camera-recorded execution through SO101PhysicalGateway -------------


def execute_plan(
    waypoints: Sequence[Waypoint],
    *,
    out_dir: Path,
    use_sysid_v2: bool = True,
    sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
    strict_calibrated: bool = True,
    controller_id: str = "so101_robot_bench_plan_v1",
    record_cameras: bool = True,
    camera_ready_timeout_s: float = 35.0,
    control_hz: float = CONTROL_HZ,
    body_excursion_limit_deg: float = 180.0,
    grip_contact_error_pct: float = 3.8,
    grip_hold_squeeze_pct: float = 2.2,
    grip_contact_settle_ticks: int = 2,
    grip_progress_epsilon_pct: float = 0.38,
    grip_contact_current_threshold: float = 14.0,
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
    3. Cold-boot-safe arming via ``immediate_group_enable_after_goal=True``.
    4. Every commanded tick passes ``SyncRoute`` and calibrated joint limits.
    5. ``release_with_trace()`` + independent zero-write torque-off readback in ``finally``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if record_cameras:
        _ensure_camera_helper_env()

    model_path = Path(sysid_model_path)
    ff: SysIDv2Feedforward | None = None
    sysid_model_sha256: str | None = None
    sysid_fallback_reason: str | None = None
    if use_sysid_v2:
        if not model_path.is_file():
            if strict_calibrated:
                raise FileNotFoundError(
                    f"SysID v2 actuator model required (use_sysid_v2=True, strict_calibrated=True) "
                    f"but missing at: {model_path}"
                )
            sysid_fallback_reason = f"missing_model_file:{model_path}"
        else:
            try:
                ff = SysIDv2Feedforward.from_json(model_path)
                sysid_model_sha256 = sha256_file(model_path)
            except Exception as exc:
                if strict_calibrated:
                    raise ValueError(
                        f"Failed to load SysID v2 actuator model at {model_path}: {exc}"
                    ) from exc
                ff = None
                sysid_fallback_reason = f"load_error:{type(exc).__name__}:{exc}"

    telemetry_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    capture = None
    capture_ready = threading.Event()
    capture_ended = threading.Event()
    capture_notes: list[str] = []
    camera_bundle_path: str | None = None
    registration: dict[str, Any] | None = None
    release: dict[str, Any] | None = None
    after_passive: dict[str, Any] | None = None
    grip_events: list[dict[str, Any]] = []

    with exclusive_ctx(ROOT):
        port, profile = endpoint_fn()
        before_passive = passive_fn(port)
        if not before_passive.get("all_six_torque_off", False):
            raise PhysicalGatewayError("Follower torque must be off before execute_plan.")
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
        q_des = compiled["q_des"]
        labels = compiled["labels"]
        grip_latch_flags = compiled["grip_latch"]
        phase_spans = compiled["phase_spans"]

        kin = RobotKinematics(profile, calibration=cal)
        gateway = gateway_factory()
        gateway.immediate_group_enable_after_goal = True
        gateway.body_excursion_limit_degrees = float(body_excursion_limit_deg)
        route = SyncRoute(profile)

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
            registration = gateway.arm_digital_leader(route=route, check_alive=_check_alive)
            if ff is not None:
                ff.reset()
            measured = np.asarray(registration["loaded_settle"][-1]["position"], dtype=np.float64)
            lower = np.asarray(gateway.lower_limits, dtype=np.float64)
            upper = np.asarray(gateway.upper_limits, dtype=np.float64)

            t_start = gateway.clock()
            latched_grip_pct: float | None = None
            prev_grip_meas: float | None = None
            stall_ticks = 0
            was_grip_latch = False

            with telem_path.open("w", encoding="utf-8") as log_f:
                for k in range(1, len(q_des)):
                    due = t_start + k * dt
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

                    if ff is not None:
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
                    gateway.leader.set_target(cmd)
                    sample = gateway.sample(elapsed)
                    measured = np.asarray(
                        sample["follower_actual_position_degrees"], dtype=np.float64
                    )
                    sent = np.asarray(sample["follower_command_degrees"], dtype=np.float64)
                    host_now = gateway.clock()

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
                    ff_offset_deg = (cmd - desired).tolist() if ff is not None else [0.0] * 6
                    row = {
                        "step": k,
                        "t": elapsed,
                        "host_monotonic_s": host_now,
                        "phase": labels[k],
                        "desired_deg": desired.tolist(),
                        "command_deg": sent.tolist(),
                        "measured_deg": measured.tolist(),
                        "desired_minus_measured_deg": (desired - measured).tolist(),
                        "sysid_active": bool(ff is not None),
                        "ff_offset_deg": ff_offset_deg,
                        "jaw_xyz_m": fk_now["jaw_xyz_m"],
                        "jaw_above_board_mm": fk_now["jaw_above_board_mm"],
                        "current_raw": sample.get("available_motor_current_raw"),
                        "latched_grip_pct": latched_grip_pct,
                    }
                    telemetry_rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=log_f)
                    if k % 20 == 0:
                        log_f.flush()
                    if capture is not None:
                        capture.sample(host_now, row)
        except BaseException as exc:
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

    controller_settings: dict[str, Any] = {
        "control_hz": float(control_hz),
        "body_excursion_limit_deg": float(body_excursion_limit_deg),
        "grip_contact_error_pct": float(grip_contact_error_pct),
        "grip_hold_squeeze_pct": float(grip_hold_squeeze_pct),
        "grip_contact_settle_ticks": int(grip_contact_settle_ticks),
        "grip_progress_epsilon_pct": float(grip_progress_epsilon_pct),
        "grip_contact_current_threshold": float(grip_contact_current_threshold),
        "use_sysid_v2_requested": bool(use_sysid_v2),
        "strict_calibrated": bool(strict_calibrated),
    }
    if ff is not None:
        controller_settings["sysid_ff"] = {
            "deadband_gain": ff.deadband_gain,
            "vel_lead_gain": ff.vel_lead_gain,
            "integral_gain": ff.integral_gain,
            "integral_limit_deg": ff.integral_limit_deg,
            "integral_deadband_deg": ff.integral_deadband_deg,
            "max_ff_offset_deg": ff.max_ff_offset_deg,
        }
    controller_config_sha256 = sha256_of(
        {"controller_id": controller_id, "controller_settings": controller_settings}
    )
    motor_cal_info = (
        {
            "path": None,
            "sha256": sha256_of(dict(calibration)),
            "status": "injected_override",
        }
        if calibration is not None
        else {
            "path": str(DEFAULT_CALIBRATION_PATH),
            "sha256": sha256_file(DEFAULT_CALIBRATION_PATH)
            if DEFAULT_CALIBRATION_PATH.is_file()
            else None,
            "status": "verified" if DEFAULT_CALIBRATION_PATH.is_file() else "missing",
        }
    )
    mass_profile_info = {
        "path": str(DEFAULT_MASS_PROFILE_INNOMAKER),
        "sha256": (
            sha256_file(DEFAULT_MASS_PROFILE_INNOMAKER)
            if DEFAULT_MASS_PROFILE_INNOMAKER.is_file()
            else None
        ),
        "status": "verified" if DEFAULT_MASS_PROFILE_INNOMAKER.is_file() else "missing",
    }
    calibrations_prov = {
        "motor_eeprom": motor_cal_info,
        "mass_profile": mass_profile_info,
    }
    provenance_block = {
        "use_sysid_v2_requested": bool(use_sysid_v2),
        "use_sysid_v2_active": bool(ff is not None),
        "sysid_model_path": str(model_path) if use_sysid_v2 else None,
        "sysid_model_sha256": sysid_model_sha256,
        "sysid_fallback_reason": sysid_fallback_reason,
        "controller_id": controller_id,
        "controller_settings": controller_settings,
        "controller_config_sha256": controller_config_sha256,
        "calibrations": calibrations_prov,
        "gateway_schema_version": (
            None if registration is None else registration.get("schema_version")
        ),
    }

    receipt = {
        "schema": "sim2claw.robot_bench_run.v1",
        "proof_class": "physical_robot_bench",
        "completed_utc": datetime.now(UTC).isoformat(),
        "passed": bool(
            not errors
            and after_passive is not None
            and after_passive.get("all_six_torque_off", False)
            and (release is None or release.get("all_off_sampled", False))
        ),
        "errors": errors,
        "use_sysid_v2": bool(ff is not None),
        "use_sysid_v2_requested": bool(use_sysid_v2),
        "use_sysid_v2_active": bool(ff is not None),
        "sysid_model_path": str(model_path) if use_sysid_v2 else None,
        "sysid_model_sha256": sysid_model_sha256,
        "sysid_fallback_reason": sysid_fallback_reason,
        "controller_id": controller_id,
        "controller_settings": controller_settings,
        "controller_config_sha256": controller_config_sha256,
        "calibrations": calibrations_prov,
        "provenance": provenance_block,
        "before_passive": before_passive,
        "after_passive": after_passive,
        "preview": {k: v for k, v in preview.items() if k != "compiled"},
        "tracking_summary": tracking_summary,
        "grip_events": grip_events,
        "camera_bundle": camera_bundle_path,
        "timeline_image": timeline_path,
        "telemetry_path": str(telem_path),
        "registration": registration,
        "release": release,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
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

    run_p = sub.add_parser("run-plan", help="Execute a JSON waypoint plan with continuous 3-camera recording")
    run_p.add_argument("--plan", required=True, help="Path to waypoint plan JSON")
    run_p.add_argument("--out", required=True, help="Output directory for receipt, telemetry & timeline")
    run_p.add_argument("--no-sysid-v2", action="store_true")

    args = parser.parse_args()
    if args.cmd == "observe":
        state = observe_workcell(Path(args.out), capture_cameras=not args.no_cameras)
        print(json.dumps({k: v for k, v in state.items() if k != "passive"}, indent=2))
    elif args.cmd == "preview":
        waypoints, opts = load_waypoint_plan(Path(args.plan))
        if args.from_hardware:
            port, profile = follower_endpoint()
            passive = read_follower_passive(port)
            start_deg = raw_to_units(load_calibration(), passive["raw"]).tolist()
        else:
            profile = RECALIBRATED_FOLLOWER_PROFILE
            start_deg = opts.get("start_deg", [0.0, -99.0, 92.5, -98.0, -73.0, 2.0])
        res = preview_plan(start_deg, waypoints, follower_profile=profile)
        print(json.dumps({k: v for k, v in res.items() if k != "compiled"}, indent=2))
        return 0 if res["ok"] else 2
    elif args.cmd == "run-plan":
        waypoints, opts = load_waypoint_plan(Path(args.plan))
        receipt = execute_plan(
            waypoints,
            out_dir=Path(args.out),
            use_sysid_v2=not args.no_sysid_v2,
            record_cameras=True,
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
                    "tracking_summary": receipt["tracking_summary"],
                    "grip_events": receipt["grip_events"],
                    "camera_bundle": receipt["camera_bundle"],
                    "timeline_image": receipt["timeline_image"],
                    "after_passive_torque_off": receipt["after_passive"]["all_six_torque_off"],
                },
                indent=2,
            )
        )
        return 0 if receipt["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
