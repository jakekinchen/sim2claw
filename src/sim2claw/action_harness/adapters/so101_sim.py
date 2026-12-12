"""SO-101 MuJoCo simulation adapter for the reusable action harness.

Loads a verified ``WorldBundle.v1`` + ``WorkcellDescription.v1`` (or optional
built-in canonical sim2claw workcell for isolated tests) and executes the same
pinch-center IK, optional ``SysIDv2Feedforward``, freeze-on-contact-stall grasp
latch, lift slip check, and upright placement logic used on the physical bench.

Strictly simulation-tier (``AuthorityTier.SIMULATION``, ``physical_validated=False``).
Supports three segregated plant regimes:
- ``nominal`` (``ProofClass.SIMULATION_NOMINAL``)
- ``calibrated`` (``ProofClass.SIMULATION_CALIBRATED``)
- ``blind_physical_proxy`` (``ProofClass.SIMULATION_BLIND_PLANT``)
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from ...bench_closed_loop import solve_pinch_ik
from ...current_workcell import build_current_workcell_spec, initialize_robot_poses
from ...physical_gateway import ROBOT_JOINTS, shortest_delta_degrees
from ...physical_sim_replay import physical_values_to_sim
from ...robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    SYSID_JOINT_ORDER,
    SysIDv2Feedforward,
    Waypoint,
    compile_trajectory,
)
from ...sync_route import RECALIBRATED_FOLLOWER_PROFILE
from ..contracts import (
    ACTION_HARNESS_VERSION,
    AdapterActionPlan,
    AuthorityTier,
    BackendDifferences,
    CalibrationRecord,
    LifecyclePhase,
    ObservationContract,
    PhaseOutcome,
    PhysicalExecutionAuthorization,
    PickPlaceTaskRequest,
    PrerequisiteError,
    ProofClass,
    RunProvenance,
    TrialMetrics,
    sha256_file,
    sha256_of,
)
from ..workcell_loader import load_and_verify_workcell, verify_world_bundle_dir

# Physical phase8 park pose (deg / %)
DEFAULT_PARK_POSE_DEG: tuple[float, ...] = (0.04, -102.99, 93.32, -102.15, -75.82, 2.24)
REFERENCE_PHYSICAL_BOARD_Z_M = 0.8091309518519795

# Default physical bench STS3215 actuator baseline used ONLY to seed the hidden
# blind_physical_proxy plant (perturbed per seed and invisible to the controller).
_BLIND_PROXY_BASE_PER_JOINT: dict[str, dict[str, float]] = {
    "rotation": {"bias": -0.0005, "deadband": 0.0072, "delay_s": 0.038, "tau_s": 0.046, "vmax": 2.0},
    "pitch": {"bias": 0.0078, "deadband": 0.0171, "delay_s": 0.036, "tau_s": 0.030, "vmax": 2.0},
    "elbow": {"bias": 0.0332, "deadband": 0.0218, "delay_s": 0.062, "tau_s": 0.006, "vmax": 2.0},
    "wrist_pitch": {"bias": 0.0013, "deadband": 0.0112, "delay_s": 0.045, "tau_s": 0.042, "vmax": 2.0},
    "wrist_roll": {"bias": -0.0009, "deadband": 0.0086, "delay_s": 0.038, "tau_s": 0.048, "vmax": 2.0},
    "jaw": {"bias": -0.0009, "deadband": 0.0045, "delay_s": 0.036, "tau_s": 0.046, "vmax": 2.0},
}
_BLIND_PROXY_BASE_GRAV = {
    "sign_elbow": -1.0,
    "sign_wrist": 1.0,
    "pitch": [0.01105, 0.02329, 0.00852, 0.00261, -0.00836, 0.00284],
    "elbow": [0.01025, 0.00724, -0.00790, 0.00039],
    "wrist_pitch": [-0.00737, 0.00329],
}


def _sim_to_physical_units(sim_q: np.ndarray, grip_limits: np.ndarray) -> np.ndarray:
    out = np.empty(6, dtype=np.float64)
    out[:5] = np.rad2deg(sim_q[:5])
    lo, hi = float(grip_limits[0]), float(grip_limits[1])
    out[5] = float(np.clip((sim_q[5] - lo) / max(hi - lo, 1e-6) * 100.0, 0.0, 100.0))
    return out


class _ModelKinematicsAdapter:
    """Lightweight MuJoCo FK / damped-least-squares IK directly on any loaded SO-101 MjModel."""

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_ids: Sequence[int],
        jaw_site_id: int,
        fixed_tip_id: int,
        moving_tip_id: int,
        board_top_z_m: float,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.joint_ids = list(joint_ids)
        self.addresses = np.array([int(model.jnt_qposadr[j]) for j in joint_ids], dtype=int)
        self.dof_indices = np.array([int(model.jnt_dofadr[j]) for j in joint_ids], dtype=int)
        self.limits = np.array(model.jnt_range[self.joint_ids], dtype=np.float64)
        self.jaw_site_id = int(jaw_site_id)
        self.fixed_tip_id = int(fixed_tip_id)
        self.moving_tip_id = int(moving_tip_id)
        self.board_top_z_m = float(board_top_z_m)

    def fk(self, q_deg: Sequence[float]) -> dict[str, Any]:
        q_sim = physical_values_to_sim(np.asarray(q_deg, dtype=np.float64), self.limits[-1])
        self.data.qpos[self.addresses] = q_sim
        mujoco.mj_forward(self.model, self.data)
        jaw_xyz = self.data.site_xpos[self.jaw_site_id].copy()
        jaw_R = self.data.site_xmat[self.jaw_site_id].reshape(3, 3).copy()
        fixed_tip = (
            self.data.geom_xpos[self.fixed_tip_id].copy()
            if self.fixed_tip_id >= 0
            else jaw_xyz.copy()
        )
        moving_tip = (
            self.data.geom_xpos[self.moving_tip_id].copy()
            if self.moving_tip_id >= 0
            else jaw_xyz.copy()
        )
        return {
            "jaw_xyz_m": jaw_xyz.tolist(),
            "jaw_point_axis": jaw_R[:, 0].tolist(),
            "fixed_tip_xyz_m": fixed_tip.tolist(),
            "moving_tip_xyz_m": moving_tip.tolist(),
            "jaw_above_board_mm": float((jaw_xyz[2] - self.board_top_z_m) * 1000.0),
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
        max_iters: int = 100,
        damping: float = 1e-3,
        pos_tol_m: float = 4e-4,
    ) -> dict[str, Any]:
        target = np.asarray(target_jaw_xyz_m, dtype=np.float64).reshape(3)
        seed = np.asarray(seed_deg, dtype=np.float64).reshape(6).copy()
        if wrist_roll_deg is not None:
            seed[4] = float(wrist_roll_deg)
        if gripper_pct is not None:
            seed[5] = float(gripper_pct)

        q_sim = physical_values_to_sim(seed, self.limits[-1])
        active_idx = [0, 1, 2, 3] if wrist_roll_deg is not None else [0, 1, 2, 3, 4]
        active_dofs = self.dof_indices[active_idx]
        lo_sim = self.limits[:, 0].copy()
        hi_sim = self.limits[:, 1].copy()

        axis_des = None
        if approach_axis is not None:
            a = np.asarray(approach_axis, dtype=np.float64).reshape(3)
            axis_des = a / max(float(np.linalg.norm(a)), 1e-9)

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
                e_rot = np.cross(R[:, 0], axis_des)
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
            dq = np.clip(J.T @ np.linalg.solve(jjt, e), -0.15, 0.15)
            q_sim[active_idx] = np.clip(
                q_sim[active_idx] + dq, lo_sim[active_idx], hi_sim[active_idx]
            )

        q_deg = _sim_to_physical_units(q_sim, self.limits[-1])
        if wrist_roll_deg is not None:
            q_deg[4] = float(wrist_roll_deg)
        if gripper_pct is not None:
            q_deg[5] = float(gripper_pct)
        fk_info = self.fk(q_deg)
        return {
            "ok": float(np.linalg.norm(np.asarray(fk_info["jaw_xyz_m"]) - target)) <= 0.005,
            "q_deg": q_deg.tolist(),
            "fk": fk_info,
        }


class _CausalActuatorPlant:
    """Forward causal STS3215-like actuator plant (delay + gravity sag + stick-slip + backlash).

    Supports two operating modes:
    - ``residual_only=False`` (full plant, used for uncompiled XML or ``blind_physical_proxy``):
      models transport delay, coupled planar gravity droop, Coulomb stick-slip deadband,
      first-order lag, and bidirectional gear-train backlash play hysteresis.
    - ``residual_only=True`` (used in ``calibrated`` mode when ``WorldBundle.v1`` already compiled
      Track B ``kp``/``damping``/``frictionloss`` into MuJoCo XML): applies ONLY the dynamic
      terms absent from static MJCF — causal ZOH bus delay, Stribeck/Coulomb breakaway hysteresis,
      and optional gear-train backlash — without double-counting XML gravity/stiffness.
    """

    def __init__(
        self,
        *,
        delay_s: np.ndarray,
        tau_s: np.ndarray,
        deadband: np.ndarray,
        bias: np.ndarray,
        vmax: np.ndarray,
        grav_enabled: bool,
        sign_elbow: float,
        sign_wrist: float,
        gp: np.ndarray,
        ge: np.ndarray,
        gw: np.ndarray,
        backlash_half: np.ndarray | None = None,
        residual_only: bool = False,
    ) -> None:
        self.delay_s = np.asarray(delay_s, dtype=np.float64)
        self.tau_s = np.asarray(tau_s, dtype=np.float64)
        self.deadband = np.asarray(deadband, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)
        self.vmax = np.asarray(vmax, dtype=np.float64)
        self.grav_enabled = bool(grav_enabled)
        self.sign_elbow = float(sign_elbow)
        self.sign_wrist = float(sign_wrist)
        self.gp = np.asarray(gp, dtype=np.float64)
        self.ge = np.asarray(ge, dtype=np.float64)
        self.gw = np.asarray(gw, dtype=np.float64)
        self.backlash_half = (
            np.zeros(6, dtype=np.float64)
            if backlash_half is None
            else np.maximum(0.0, np.asarray(backlash_half, dtype=np.float64).reshape(6))
        )
        self.residual_only = bool(residual_only)
        self._cmd_hist: list[np.ndarray] = []
        self._q_mod = np.zeros(6, dtype=np.float64)
        self._q_out_mod = np.zeros(6, dtype=np.float64)

    @classmethod
    def from_model_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        residual_only: bool = False,
        backlash_half_deg: Sequence[float] | None = None,
    ) -> "_CausalActuatorPlant":
        m = payload["model"] if "model" in payload else payload
        pj = m["per_joint"]
        cg = m.get("coupled_planar_gravity", {})
        bl_mod = None
        if backlash_half_deg is not None:
            bl_arr = np.asarray(backlash_half_deg, dtype=np.float64).reshape(6).copy()
            bl_arr[:5] = np.deg2rad(bl_arr[:5])
            bl_arr[5] /= 100.0
            bl_mod = bl_arr
        return cls(
            delay_s=np.array([float(pj[n]["delay_s"]) for n in SYSID_JOINT_ORDER]),
            tau_s=np.array([float(pj[n]["tau_s"]) for n in SYSID_JOINT_ORDER]),
            deadband=np.array([float(pj[n]["deadband"]) for n in SYSID_JOINT_ORDER]),
            bias=np.array([float(pj[n]["bias"]) for n in SYSID_JOINT_ORDER]),
            vmax=np.array([float(pj[n].get("vmax", 2.0)) for n in SYSID_JOINT_ORDER]),
            grav_enabled=bool(cg.get("enabled", False)),
            sign_elbow=float(cg.get("sign_elbow", -1.0)),
            sign_wrist=float(cg.get("sign_wrist", 1.0)),
            gp=np.array(cg.get("pitch_coefs_sin_cos_th1_th12_th123", [0.0] * 6)),
            ge=np.array(cg.get("elbow_coefs_sin_cos_th12_th123", [0.0] * 4)),
            gw=np.array(cg.get("wrist_pitch_coefs_sin_cos_th123", [0.0] * 2)),
            backlash_half=bl_mod,
            residual_only=residual_only,
        )

    @classmethod
    def blind_proxy_from_seed(cls, seed: int) -> "_CausalActuatorPlant":
        rng = np.random.default_rng(int(seed) + 104729)
        delay_s = np.array(
            [
                _BLIND_PROXY_BASE_PER_JOINT[n]["delay_s"] * rng.uniform(0.90, 1.25)
                for n in SYSID_JOINT_ORDER
            ]
        )
        tau_s = np.array(
            [
                max(0.005, _BLIND_PROXY_BASE_PER_JOINT[n]["tau_s"] * rng.uniform(0.88, 1.22))
                for n in SYSID_JOINT_ORDER
            ]
        )
        deadband = np.array(
            [
                _BLIND_PROXY_BASE_PER_JOINT[n]["deadband"] * rng.uniform(0.85, 1.25)
                for n in SYSID_JOINT_ORDER
            ]
        )
        bias = np.array(
            [
                _BLIND_PROXY_BASE_PER_JOINT[n]["bias"] * rng.uniform(0.90, 1.15)
                + rng.normal(0.0, 0.0015)
                for n in SYSID_JOINT_ORDER
            ]
        )
        vmax = np.array([2.0] * 6)
        grav_scale = float(rng.uniform(0.92, 1.16))
        # Nominal STS3215 output-horn gear backlash (+/-0.15 to +/-0.45 deg on arm joints)
        bl_deg = np.array([rng.uniform(0.15, 0.45) for _ in range(5)] + [rng.uniform(0.10, 0.35)])
        bl_mod = bl_deg.copy()
        bl_mod[:5] = np.deg2rad(bl_mod[:5])
        bl_mod[5] /= 100.0
        return cls(
            delay_s=delay_s,
            tau_s=tau_s,
            deadband=deadband,
            bias=bias,
            vmax=vmax,
            grav_enabled=True,
            sign_elbow=float(_BLIND_PROXY_BASE_GRAV["sign_elbow"]),
            sign_wrist=float(_BLIND_PROXY_BASE_GRAV["sign_wrist"]),
            gp=np.asarray(_BLIND_PROXY_BASE_GRAV["pitch"]) * grav_scale,
            ge=np.asarray(_BLIND_PROXY_BASE_GRAV["elbow"]) * grav_scale,
            gw=np.asarray(_BLIND_PROXY_BASE_GRAV["wrist_pitch"]) * grav_scale,
            backlash_half=bl_mod,
            residual_only=False,
        )

    @staticmethod
    def _to_mod(q_deg: np.ndarray) -> np.ndarray:
        q = np.asarray(q_deg, dtype=np.float64).copy()
        q[:5] = np.deg2rad(q[:5])
        q[5] /= 100.0
        return q

    @staticmethod
    def _from_mod(q_mod: np.ndarray) -> np.ndarray:
        out = np.asarray(q_mod, dtype=np.float64).copy()
        out[:5] = np.rad2deg(out[:5])
        out[5] *= 100.0
        return out

    def reset(self, q_deg: np.ndarray) -> None:
        self._q_mod = self._to_mod(q_deg)
        self._q_out_mod = self._q_mod.copy()
        self._cmd_hist = [self._q_mod.copy() for _ in range(8)]

    def _apply_play_hysteresis(self, q_motor: np.ndarray) -> np.ndarray:
        """Exact classical play operator: output moves only when motor exceeds +/-backlash_half."""
        if not np.any(self.backlash_half > 0.0):
            self._q_out_mod = q_motor.copy()
            return self._q_out_mod
        lo = q_motor - self.backlash_half
        hi = q_motor + self.backlash_half
        self._q_out_mod = np.clip(self._q_out_mod, lo, hi)
        return self._q_out_mod

    def _grav(self, q_mod: np.ndarray) -> np.ndarray:
        g = np.zeros(6, dtype=np.float64)
        if not self.grav_enabled:
            return g
        th1 = float(q_mod[1])
        th12 = th1 + self.sign_elbow * float(q_mod[2])
        th123 = th12 + self.sign_wrist * float(q_mod[3])
        g[1] = (
            self.gp[0] * math.sin(th1) + self.gp[1] * math.cos(th1)
            + self.gp[2] * math.sin(th12) + self.gp[3] * math.cos(th12)
            + self.gp[4] * math.sin(th123) + self.gp[5] * math.cos(th123)
        )
        g[2] = (
            self.ge[0] * math.sin(th12) + self.ge[1] * math.cos(th12)
            + self.ge[2] * math.sin(th123) + self.ge[3] * math.cos(th123)
        )
        g[3] = self.gw[0] * math.sin(th123) + self.gw[1] * math.cos(th123)
        return g

    def step(self, cmd_deg: np.ndarray, dt_s: float) -> np.ndarray:
        u_mod = self._to_mod(cmd_deg)
        self._cmd_hist.append(u_mod.copy())
        if len(self._cmd_hist) > 16:
            self._cmd_hist.pop(0)
        n = len(self._cmd_hist)
        u_del = np.empty(6, dtype=np.float64)
        for j in range(6):
            lag_steps = self.delay_s[j] / max(dt_s, 1e-6)
            pos = max(0.0, (n - 1) - lag_steps)
            i0 = int(math.floor(pos))
            i1 = min(i0 + 1, n - 1)
            frac = pos - i0
            u_del[j] = (1.0 - frac) * self._cmd_hist[i0][j] + frac * self._cmd_hist[i1][j]

        if self.residual_only:
            # XML already integrates inertial/gravity/PD/frictionloss dynamics inside mj_step;
            # apply strictly the unmodeled causal ZOH bus delay + optional gear backlash play.
            self._q_mod = u_del.copy()
            q_out = self._apply_play_hysteresis(self._q_mod)
            return self._from_mod(q_out)

        substeps = max(1, int(math.ceil(dt_s / 0.005)))
        sub_dt = dt_s / substeps
        q = self._q_mod.copy()
        for _ in range(substeps):
            eq = u_del + self.bias + self._grav(q)
            err = eq - q
            # Coulomb stick-slip deadband
            eff_err = np.sign(err) * np.maximum(0.0, np.abs(err) - self.deadband)
            vel = np.clip(eff_err / np.maximum(self.tau_s, 0.004), -self.vmax, self.vmax)
            q = q + vel * sub_dt
        self._q_mod = q
        q_out = self._apply_play_hysteresis(q)
        return self._from_mod(q_out)


class SO101PawnSimAdapter:
    """SO-101 MuJoCo pick-and-place adapter sharing physical controller semantics."""

    adapter_id: str = "so101_pawn_sim"
    adapter_version: str = "1.0.0"
    robot_id: str = "so101_follower"
    morphology_family: str = "so101_6dof_hinge_jaw"
    authority_tier: AuthorityTier = AuthorityTier.SIMULATION

    def __init__(
        self,
        *,
        workcell_path: Path | None = None,
        world_bundle_dir: Path | None = None,
        plant_mode: str = "nominal",
        use_sysid_v2: bool | None = None,
        sysid_model_path: Path | None = None,
        seed: int = 0,
        control_hz: float = 20.0,
        open_grip_pct: float = 28.0,
        min_grasp_width_pct: float = 2.5,
        grip_contact_error_pct: float = 3.8,
        grip_hold_squeeze_pct: float = 2.2,
        grip_contact_settle_ticks: int = 3,
        grip_progress_epsilon_pct: float = 0.35,
        pinch_ref_grip_pct: float = 11.0,
        simulate_initial_miss_offset_m: tuple[float, float] = (0.0, 0.0),
        start_jitter_xy_m: float = 0.0,
        start_jitter_deg: float = 0.0,
        overhead_detector_dropout_prob: float | None = None,
        use_builtin_sim2claw_workcell: bool = False,
        controller_id: str = "so101_closed_loop_pinch_v1",
        preloaded_model: mujoco.MjModel | None = None,
    ) -> None:
        if plant_mode not in ("nominal", "calibrated", "blind_physical_proxy"):
            raise ValueError(
                f"plant_mode must be 'nominal', 'calibrated', or 'blind_physical_proxy', got {plant_mode!r}"
            )
        self.workcell_path = None if workcell_path is None else Path(workcell_path)
        self.world_bundle_dir = None if world_bundle_dir is None else Path(world_bundle_dir)
        self.plant_mode = plant_mode
        if use_sysid_v2 is None:
            self.use_sysid_v2 = plant_mode == "calibrated"
        else:
            self.use_sysid_v2 = bool(use_sysid_v2)
        self.sysid_model_path = None if sysid_model_path is None else Path(sysid_model_path)
        self.seed = int(seed)
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.open_grip_pct = float(open_grip_pct)
        self.min_grasp_width_pct = float(min_grasp_width_pct)
        self.grip_contact_error_pct = float(grip_contact_error_pct)
        self.grip_hold_squeeze_pct = float(grip_hold_squeeze_pct)
        self.grip_contact_settle_ticks = int(grip_contact_settle_ticks)
        self.grip_progress_epsilon_pct = float(grip_progress_epsilon_pct)
        self.pinch_ref_grip_pct = float(pinch_ref_grip_pct)
        self.simulate_initial_miss_offset_m = (
            float(simulate_initial_miss_offset_m[0]),
            float(simulate_initial_miss_offset_m[1]),
        )
        self.start_jitter_xy_m = max(0.0, float(start_jitter_xy_m))
        self.start_jitter_deg = max(0.0, float(start_jitter_deg))
        if overhead_detector_dropout_prob is None:
            self.overhead_detector_dropout_prob = (
                0.5 if plant_mode == "blind_physical_proxy" else 0.0
            )
        else:
            self.overhead_detector_dropout_prob = float(overhead_detector_dropout_prob)
        self.use_builtin_sim2claw_workcell = bool(use_builtin_sim2claw_workcell)
        self.controller_id = str(controller_id)
        self._preloaded_model = preloaded_model

        self.proof_class = {
            "nominal": ProofClass.SIMULATION_NOMINAL,
            "calibrated": ProofClass.SIMULATION_CALIBRATED,
            "blind_physical_proxy": ProofClass.SIMULATION_BLIND_PLANT,
        }[plant_mode]
        self.backend_differences = BackendDifferences(
            sensing=(
                "Direct MuJoCo rigid-body state with synthetic Gaussian pose noise "
                "and optional overhead jaw-detector dropout; no real USB camera optics."
            ),
            timing=(
                "Deterministic 20 Hz discrete control ticks over fixed MuJoCo physics substeps; "
                "no macOS USB serial or AVFoundation frame-delivery jitter."
            ),
            actuation=(
                "MuJoCo position actuators"
                if plant_mode == "nominal"
                else (
                    "MuJoCo actuators wrapped with identified STS3215 delay/gravity/stick-slip model"
                    if plant_mode == "calibrated"
                    else "MuJoCo actuators wrapped with hidden seed-keyed physical-proxy droop, delay, friction, and deadband perturbations"
                )
            ),
            uncertainty=(
                "Exact simulation ground-truth object pose available for verification; "
                "simulation results never prove physical robot transfer."
            ),
        )

        # Runtime state populated in validate_prerequisites / execution
        self._rng = np.random.default_rng(self.seed)
        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._kin: _ModelKinematicsAdapter | None = None
        self._ff: SysIDv2Feedforward | None = None
        self._plant: _CausalActuatorPlant | None = None
        self._joint_ids: list[int] = []
        self._act_ids: list[int] = []
        self._qpos_adr: np.ndarray = np.zeros(6, dtype=int)
        self._limits: np.ndarray = np.zeros((6, 2), dtype=np.float64)
        self._lower_deg: np.ndarray = np.zeros(6, dtype=np.float64)
        self._upper_deg: np.ndarray = np.zeros(6, dtype=np.float64)
        self._board_top_z_m: float = 0.800
        self._table_geom_ids: set[int] = set()
        self._arm_non_jaw_geom_ids: set[int] = set()
        self._jaw_geom_ids: set[int] = set()
        self._pawn_body_id: int = -1
        self._pawn_qpos_adr: int = -1
        self._pawn_geom_ids: set[int] = set()
        self._cur_desired_deg = np.asarray(DEFAULT_PARK_POSE_DEG, dtype=np.float64).copy()
        self._cur_pick_xyz = np.zeros(3, dtype=np.float64)
        self._tracked_target_xyz = np.zeros(3, dtype=np.float64)
        self._initial_pawn_xyz = np.zeros(3, dtype=np.float64)
        self._request: PickPlaceTaskRequest | None = None
        self._step_k: int = 0
        self._latched_grip_pct: float | None = None
        self._prev_grip_meas: float | None = None
        self._stall_ticks: int = 0
        self._was_grip_latch: bool = False
        self._tracking_errors: list[np.ndarray] = []
        self._disallowed_contacts_log: list[str] = []
        self._visual_servo_attempts: int = 0
        self._visual_servo_skipped: list[str] = []
        self._grasp_succeeded: bool = False
        self._lift_succeeded: bool = False
        self._slip_detected: bool = False
        self._peak_lift_z_m: float = 0.0
        self._workcell: dict[str, Any] | None = None
        self._bundle_info: dict[str, Any] | None = None
        self._perception_offset_xy = np.zeros(2, dtype=np.float64)
        self._orig_geom_friction: np.ndarray | None = None
        self._orig_body_mass: np.ndarray | None = None

    def _resolve_sysid_path(
        self, cal_records: Sequence[CalibrationRecord]
    ) -> Path | None:
        if self.sysid_model_path is not None:
            return self.sysid_model_path
        if self._workcell is not None:
            dyn = self._workcell.get("dynamics_and_contact") or {}
            act_cal_id = dyn.get("actuator_model_calibration_id")
            for rec in cal_records:
                if act_cal_id and rec.calibration_id == act_cal_id and rec.path:
                    return Path(rec.path)
            for rec in cal_records:
                if ("actuator" in rec.kind.lower() or "sysid" in rec.kind.lower()) and rec.path:
                    return Path(rec.path)
        if self._bundle_info is not None:
            bdir = Path(self._bundle_info["bundle_dir"])
            for rel in (
                "actuator_model_v2.json",
                "runtimes/mujoco/actuator_model_v2.json",
                "candidate_actuator_model.json",
            ):
                cand = bdir / rel
                if cand.is_file():
                    return cand
        if DEFAULT_SYSID_V2_MODEL.is_file():
            return DEFAULT_SYSID_V2_MODEL
        return None

    def validate_prerequisites(
        self,
        *,
        strict_calibrated: bool = True,
        physical_auth: PhysicalExecutionAuthorization | None = None,
    ) -> RunProvenance:
        del physical_auth  # Simulation adapter never accepts physical authority.
        cal_records: list[CalibrationRecord] = []
        world_id: str | None = None
        bundle_sha: str | None = None
        mjb_sha: str | None = None
        bundle_stale: bool | None = None
        workcell_id: str | None = None
        workcell_sha: str | None = None
        entrypoint_path: Path | None = None

        if self.workcell_path is not None:
            wc, binfo, recs = load_and_verify_workcell(
                self.workcell_path,
                bundle_dir_override=self.world_bundle_dir,
                strict_calibrated=strict_calibrated,
            )
            self._workcell = wc
            self._bundle_info = binfo
            cal_records.extend(recs)
            workcell_id = str(wc["workcell_id"])
            workcell_sha = str(wc["workcell_sha256"])
            world_id = str(binfo["world_id"])
            bundle_sha = str(binfo["bundle_sha256"])
            mjb_sha = binfo.get("compiled_mjb_sha256")
            bundle_stale = bool(binfo["is_stale"])
            entrypoint_path = Path(binfo["entrypoint_path"])
        elif self.world_bundle_dir is not None:
            binfo = verify_world_bundle_dir(self.world_bundle_dir)
            self._bundle_info = binfo
            world_id = str(binfo["world_id"])
            bundle_sha = str(binfo["bundle_sha256"])
            mjb_sha = binfo.get("compiled_mjb_sha256")
            bundle_stale = bool(binfo["is_stale"])
            entrypoint_path = Path(binfo["entrypoint_path"])
        elif not self.use_builtin_sim2claw_workcell and self._preloaded_model is None:
            raise PrerequisiteError(
                "SO101PawnSimAdapter requires workcell_path or world_bundle_dir "
                "(or explicit use_builtin_sim2claw_workcell=True)."
            )
        else:
            world_id = "sim2claw_canonical_workcell_builtin"

        # Fail-closed SysID v2 actuator model loading when requested.
        act_model_path: Path | None = None
        act_model_sha: str | None = None
        act_model_id: str | None = None
        act_payload: dict[str, Any] | None = None
        self._ff = None
        if self.use_sysid_v2:
            act_model_path = self._resolve_sysid_path(cal_records)
            if act_model_path is None or not act_model_path.is_file():
                raise PrerequisiteError(
                    f"SysID v2 actuator model requested (use_sysid_v2=True) but missing: {act_model_path}"
                )
            try:
                import json

                act_payload = json.loads(act_model_path.read_text(encoding="utf-8"))
                self._ff = SysIDv2Feedforward(act_payload)
                act_model_sha = sha256_file(act_model_path)
                act_model_id = str(
                    (act_payload.get("model") or {}).get("model_id", "physical_sts3215_actuator")
                )
            except Exception as exc:
                raise PrerequisiteError(
                    f"Failed to load SysID v2 actuator model from {act_model_path}: {exc}"
                ) from exc
            if not any(r.path == str(act_model_path.resolve()) for r in cal_records):
                cal_records.append(
                    CalibrationRecord(
                        calibration_id="actuator_model_v2",
                        kind="actuator_sysid",
                        path=str(act_model_path.resolve()),
                        sha256=act_model_sha,
                        calibrated_utc=act_payload.get("created_at"),
                        status="verified",
                        required=True,
                        fresh=True,
                    )
                )

        # Compile / attach MuJoCo model.
        if self._preloaded_model is not None:
            model = self._preloaded_model
        elif entrypoint_path is not None:
            model = mujoco.MjModel.from_xml_path(str(entrypoint_path))
        else:
            model = build_current_workcell_spec().compile()
        self._bind_model(model, act_payload=act_payload)

        controller_settings = {
            "plant_mode": self.plant_mode,
            "seed": self.seed,
            "control_hz": self.control_hz,
            "use_sysid_v2": self.use_sysid_v2,
            "open_grip_pct": self.open_grip_pct,
            "min_grasp_width_pct": self.min_grasp_width_pct,
            "grip_contact_error_pct": self.grip_contact_error_pct,
            "grip_hold_squeeze_pct": self.grip_hold_squeeze_pct,
            "grip_contact_settle_ticks": self.grip_contact_settle_ticks,
            "start_jitter_xy_m": self.start_jitter_xy_m,
            "start_jitter_deg": self.start_jitter_deg,
            "overhead_detector_dropout_prob": self.overhead_detector_dropout_prob,
        }
        controller_config_for_hash = {
            k: v for k, v in controller_settings.items() if k != "seed"
        }
        return RunProvenance(
            world_id=world_id,
            world_bundle_sha256=bundle_sha,
            compiled_mjb_sha256=mjb_sha,
            world_bundle_stale=bundle_stale,
            workcell_id=workcell_id,
            workcell_sha256=workcell_sha,
            action_harness_version=ACTION_HARNESS_VERSION,
            task_id="pending",
            task_config_sha256=sha256_of({"pending": True}),
            action_plan_sha256=None,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            robot_id=self.robot_id,
            morphology_family=self.morphology_family,
            controller_id=self.controller_id,
            controller_config_sha256=sha256_of(
                {"controller_id": self.controller_id, "controller_settings": controller_config_for_hash}
            ),
            controller_settings=controller_settings,
            actuator_model_requested=self.use_sysid_v2,
            actuator_model_active=self._ff is not None,
            actuator_model_id=act_model_id,
            actuator_model_path=None if act_model_path is None else str(act_model_path.resolve()),
            actuator_model_sha256=act_model_sha,
            calibrations=tuple(cal_records),
            proof_class=self.proof_class,
            authority_tier=self.authority_tier,
            physical_authorized=False,
            physical_validated=False,
            gateway_schema_version=None,
            backend_differences=self.backend_differences,
        )

    def _bind_model(
        self,
        model: mujoco.MjModel,
        *,
        act_payload: Mapping[str, Any] | None,
    ) -> None:
        self._model = model
        # Only when running on sim2claw's built-in Polycam workcell (not an external
        # WorldBundle.v1), align board_collision to the Dec 11 physical bench surface
        # and configure realistic compliant rubber-sleeve jaw contact physics.
        if self.use_builtin_sim2claw_workcell and self._bundle_info is None:
            b_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "board_collision")
            if b_gid >= 0:
                b_bid = int(model.geom_bodyid[b_gid])
                model.body_pos[b_bid] = [0.0, 0.66, REFERENCE_PHYSICAL_BOARD_Z_M - 0.008]
                model.body_quat[b_bid] = [1.0, 0.0, 0.0, 0.0]
                model.geom_pos[b_gid] = [0.0, 0.0, 0.0]
                model.geom_quat[b_gid] = [1.0, 0.0, 0.0, 0.0]
                model.geom_size[b_gid] = [0.22, 0.22, 0.008]
            grip_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_gripper")
            if grip_aid >= 0:
                model.actuator_forcerange[grip_aid] = [-0.45, 0.45]
                model.actuator_gainprm[grip_aid, 0] = 55.0
                model.actuator_biasprm[grip_aid, 1] = -55.0
                model.actuator_biasprm[grip_aid, 2] = -2.0
            for g in range(model.ngeom):
                nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if "left_fixed_jaw" in nm or "left_moving_jaw" in nm:
                    model.geom_friction[g] = [1.8, 0.02, 0.002]

        self._data = mujoco.MjData(model)
        if self._orig_geom_friction is None:
            self._orig_geom_friction = model.geom_friction.copy()
            self._orig_body_mass = model.body_mass.copy()
        else:
            model.geom_friction[:] = self._orig_geom_friction
            model.body_mass[:] = self._orig_body_mass

        try:
            initialize_robot_poses(model, self._data)
        except Exception:
            mujoco.mj_resetData(model, self._data)

        # Discover joint prefix ("left_" or "")
        prefix = (
            "left_"
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_shoulder_pan") >= 0
            else ""
        )
        self._joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
            for name in ROBOT_JOINTS
        ]
        if any(jid < 0 for jid in self._joint_ids):
            raise PrerequisiteError(
                f"Loaded MuJoCo model missing required SO-101 joints with prefix {prefix!r}."
            )
        self._act_ids = []
        for idx, name in enumerate(ROBOT_JOINTS):
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + name)
            if aid < 0:
                # Match actuator targeting this joint
                for cand in range(model.nu):
                    if int(model.actuator_trnid[cand, 0]) == self._joint_ids[idx]:
                        aid = cand
                        break
            if aid < 0:
                raise PrerequisiteError(f"Missing actuator for joint {prefix + name!r}.")
            self._act_ids.append(aid)

        self._qpos_adr = np.array([int(model.jnt_qposadr[j]) for j in self._joint_ids], dtype=int)
        self._limits = np.array(model.jnt_range[self._joint_ids], dtype=np.float64)
        self._lower_deg = np.rad2deg(self._limits[:, 0])
        self._upper_deg = np.rad2deg(self._limits[:, 1])
        self._lower_deg[5], self._upper_deg[5] = 0.0, 100.0

        jaw_site_id = -1
        for sname in (prefix + "gripperframe", "gripperframe", "pinch_site", "tcp"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
            if sid >= 0:
                jaw_site_id = sid
                break
        if jaw_site_id < 0:
            raise PrerequisiteError("Loaded SO-101 MuJoCo model missing gripper site.")

        fixed_tip_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, prefix + "fixed_jaw_sph_tip1"
        )
        moving_tip_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, prefix + "moving_jaw_sph_tip1"
        )

        mujoco.mj_forward(model, self._data)
        board_id = -1
        for bname in ("board_collision", "chessboard_surface"):
            cand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, bname)
            if cand >= 0:
                board_id = cand
                break
        table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
        if board_id >= 0:
            self._board_top_z_m = float(
                self._data.geom_xpos[board_id, 2] + model.geom_size[board_id, 2]
            )
        elif table_id >= 0:
            self._board_top_z_m = float(
                self._data.geom_xpos[table_id, 2] + model.geom_size[table_id, 2]
            )
        else:
            self._board_top_z_m = 0.800

        self._table_geom_ids = {gid for gid in (table_id, board_id) if gid >= 0}
        jaw_body_names = {
            prefix + "gripper",
            prefix + "moving_jaw_so101_v1",
            "gripper",
            "moving_jaw_so101_v1",
        }
        arm_body_names = {
            prefix + "shoulder",
            prefix + "upper_arm",
            prefix + "lower_arm",
            prefix + "wrist",
            "shoulder",
            "upper_arm",
            "lower_arm",
            "wrist",
        }
        self._jaw_geom_ids = {
            g
            for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or "")
            in jaw_body_names
        }
        self._arm_non_jaw_geom_ids = {
            g
            for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or "")
            in arm_body_names
        }

        self._kin = _ModelKinematicsAdapter(
            model=model,
            joint_ids=self._joint_ids,
            jaw_site_id=jaw_site_id,
            fixed_tip_id=fixed_tip_id,
            moving_tip_id=moving_tip_id,
            board_top_z_m=self._board_top_z_m,
        )

        # Initialize start park pose inside model limits (with optional seeded start jitter).
        self._rng = np.random.default_rng(self.seed)
        park_raw = np.asarray(DEFAULT_PARK_POSE_DEG, dtype=np.float64).copy()
        if self.start_jitter_deg > 0.0:
            park_raw[:5] += self._rng.uniform(-self.start_jitter_deg, self.start_jitter_deg, size=5)
        park = np.clip(
            park_raw,
            self._lower_deg + 1.0,
            self._upper_deg - 1.0,
        )
        self._cur_desired_deg = park.copy()
        q_sim_start = physical_values_to_sim(park, self._limits[-1])
        self._data.qpos[self._qpos_adr] = q_sim_start
        self._data.ctrl[self._act_ids] = q_sim_start
        self._data.qvel[:] = 0.0
        mujoco.mj_forward(model, self._data)

        # Build plant dynamics according to plant_mode.
        # Note: if an external WorldBundle.v1 already compiled Track B SysID dynamics into
        # its MuJoCo XML (metadata.sysid_compiled == True), avoid double-counting gravity/lag
        # in calibrated mode!
        bundle_sysid_compiled = bool(
            self._bundle_info is not None
            and (self._bundle_info.get("bundle_spec") or {})
            .get("metadata", {})
            .get("sysid_compiled", False)
        )
        if self.plant_mode == "nominal":
            self._plant = None
            self._perception_offset_xy = np.zeros(2, dtype=np.float64)
        elif self.plant_mode == "calibrated":
            if bundle_sysid_compiled:
                # XML already carries compiled Track B kp/damping/frictionloss; add strictly
                # the residual causal ZOH bus delay (+ optional backlash) absent from static XML.
                if act_payload is not None:
                    self._plant = _CausalActuatorPlant.from_model_payload(
                        act_payload, residual_only=True
                    )
                    self._plant.reset(park)
                else:
                    self._plant = None
            elif act_payload is not None:
                self._plant = _CausalActuatorPlant.from_model_payload(act_payload)
                self._plant.reset(park)
            else:
                self._plant = _CausalActuatorPlant.blind_proxy_from_seed(0)
                self._plant.reset(park)
            self._perception_offset_xy = np.zeros(2, dtype=np.float64)
        else:
            # Blind physical-proxy plant (hidden parameters unseen by controller).
            self._plant = _CausalActuatorPlant.blind_proxy_from_seed(self.seed)
            self._plant.reset(park)
            self._perception_offset_xy = self._rng.normal(0.0, 0.0022, size=2)
            self._perception_offset_xy = np.clip(self._perception_offset_xy, -0.005, 0.005)

        self._step_k = 0
        self._tracking_errors = []
        self._disallowed_contacts_log = []
        self._visual_servo_attempts = 0
        self._visual_servo_skipped = []
        self._grasp_succeeded = False
        self._lift_succeeded = False
        self._slip_detected = False
        self._peak_lift_z_m = 0.0

    def _find_and_stage_pawn(self, request: PickPlaceTaskRequest) -> None:
        assert self._model is not None and self._data is not None
        model, data = self._model, self._data
        target_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, request.object_id)
        if target_bid < 0:
            for b in range(1, model.nbody):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                if "pawn" in name.lower():
                    target_bid = b
                    break
        if target_bid < 0:
            raise PrerequisiteError(
                f"No manipulable pawn body found in MuJoCo model for object_id={request.object_id!r}."
            )
        self._pawn_body_id = target_bid
        jadr = int(model.body_jntadr[target_bid])
        if jadr < 0 or model.jnt_type[jadr] != mujoco.mjtJoint.mjJNT_FREE:
            raise PrerequisiteError(
                f"Pawn body {request.object_id!r} does not have a free joint."
            )
        self._pawn_qpos_adr = int(model.jnt_qposadr[jadr])
        self._pawn_geom_ids = {
            g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == target_bid
        }

        # Park any other non-target free pawns safely on a non-overlapping off-board grid.
        off_idx = 0
        for b in range(1, model.nbody):
            if b == target_bid:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if "pawn" not in name.lower():
                continue
            bj = int(model.body_jntadr[b])
            if bj >= 0 and model.jnt_type[bj] == mujoco.mjtJoint.mjJNT_FREE:
                qadr = int(model.jnt_qposadr[bj])
                data.qpos[qadr : qadr + 3] = [
                    0.35 + 0.05 * (off_idx % 4),
                    0.25 + 0.05 * (off_idx // 4),
                    0.786,
                ]
                data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                off_idx += 1

        # Stage target pawn upright at requested pick XY on board top (plus optional seeded XY jitter).
        pawn_z0 = self._board_top_z_m + 0.0005
        jitter_xy = (
            self._rng.uniform(-self.start_jitter_xy_m, self.start_jitter_xy_m, size=2)
            if self.start_jitter_xy_m > 0.0
            else np.zeros(2, dtype=np.float64)
        )
        data.qpos[self._pawn_qpos_adr : self._pawn_qpos_adr + 3] = [
            float(request.pick_pose_hint_m[0]) + float(jitter_xy[0]),
            float(request.pick_pose_hint_m[1]) + float(jitter_xy[1]),
            pawn_z0,
        ]
        data.qpos[self._pawn_qpos_adr + 3 : self._pawn_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]

        # Apply seed-keyed pawn mass & friction perturbations in blind_physical_proxy mode.
        if self.plant_mode == "blind_physical_proxy":
            mass_scale = float(self._rng.uniform(0.85, 1.20))
            fric_scale = float(self._rng.uniform(0.80, 1.15))
            model.body_mass[target_bid] = float(self._orig_body_mass[target_bid]) * mass_scale
            for g in self._pawn_geom_ids:
                model.geom_friction[g, 0] = float(self._orig_geom_friction[g, 0]) * fric_scale

        # Settle pawn gently for 20 steps.
        data.qvel[:] = 0.0
        for _ in range(20):
            mujoco.mj_step(model, data)
        self._initial_pawn_xyz = data.xpos[target_bid].copy()

        # Compute grasp target height anchored cleanly to pawn waist above board_top_z_m.
        if "grasp_height_above_board_m" in request.extra:
            grasp_h = float(request.extra["grasp_height_above_board_m"])
        elif self.use_builtin_sim2claw_workcell and self._bundle_info is None:
            grasp_h = 0.021
        else:
            # For external WorldBundle.v1 (e.g. so101_pawn_bench_*), anchor grasp height to the
            # pawn waist geom while preserving pinch_ref_grip_pct clearance for the fixed jaw tip
            # over the pawn head during vertical descent.
            waist_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pawn_target_waist")
            if waist_gid >= 0:
                grasp_h = float(model.geom_pos[waist_gid, 2])
            else:
                raw_h = float(request.pick_pose_hint_m[2]) - self._board_top_z_m
                grasp_h = raw_h if 0.010 <= raw_h <= 0.024 else 0.017
        self._tracked_target_xyz = np.array(
            [
                self._initial_pawn_xyz[0]
                + self._perception_offset_xy[0]
                + self.simulate_initial_miss_offset_m[0],
                self._initial_pawn_xyz[1]
                + self._perception_offset_xy[1]
                + self.simulate_initial_miss_offset_m[1],
                self._board_top_z_m + grasp_h,
            ],
            dtype=np.float64,
        )
        self._cur_pick_xyz = self._tracked_target_xyz.copy()

    def _measured_deg(self) -> np.ndarray:
        assert self._data is not None
        return _sim_to_physical_units(
            self._data.qpos[self._qpos_adr], self._limits[-1]
        )

    def _pawn_xyz(self) -> np.ndarray:
        assert self._data is not None
        return self._data.xpos[self._pawn_body_id].copy()

    def _check_disallowed_contacts(self) -> list[str]:
        assert self._model is not None and self._data is not None
        hits: list[str] = []
        for idx in range(self._data.ncon):
            c = self._data.contact[idx]
            if float(c.dist) > -0.0015:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            pair = {g1, g2}
            if (pair & self._arm_non_jaw_geom_ids) and (pair & self._table_geom_ids):
                n1 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom{g1}"
                n2 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom{g2}"
                hits.append(f"{n1}<->{n2}")
        return hits

    def _move_segment(
        self,
        label: str,
        target_deg: Sequence[float] | None,
        *,
        hold_s: float = 0.0,
        max_speed_deg_s: float = 20.0,
        max_gripper_speed_pct_s: float = 24.0,
        grip_contact_latch: bool = False,
    ) -> dict[str, Any]:
        assert self._model is not None and self._data is not None
        wp = Waypoint(
            label=label,
            target_deg=target_deg,
            hold_s=hold_s,
            max_speed_deg_s=max_speed_deg_s,
            max_gripper_speed_pct_s=max_gripper_speed_pct_s,
            grip_contact_latch=grip_contact_latch,
        )
        compiled = compile_trajectory(self._cur_desired_deg, [wp], control_hz=self.control_hz)
        q_des = compiled["q_des"]
        substeps = max(1, int(round(self.dt / float(self._model.opt.timestep))))
        seg_contacts: list[str] = []
        grip_event: dict[str, Any] | None = None

        for local_k in range(1, len(q_des)):
            self._step_k += 1
            meas = self._measured_deg()

            in_latch = bool(grip_contact_latch)
            if in_latch and not self._was_grip_latch:
                self._latched_grip_pct = None
                self._prev_grip_meas = float(meas[5])
                self._stall_ticks = 0
            elif not in_latch:
                self._latched_grip_pct = None
                self._stall_ticks = 0
            self._was_grip_latch = in_latch

            desired = q_des[local_k].copy()
            if in_latch:
                if self._latched_grip_pct is not None:
                    desired[5] = self._latched_grip_pct
                else:
                    desired[5] = max(
                        float(desired[5]), float(meas[5] - self.grip_contact_error_pct)
                    )

            if self._ff is not None:
                cmd_ff = self._ff.step(
                    q_des,
                    local_k,
                    self.dt,
                    meas,
                    lower_limits=self._lower_deg,
                    upper_limits=self._upper_deg,
                    grip_contact_mode=in_latch,
                )
                ramp = min(1.0, (self._step_k * self.dt) / 0.5)
                cmd = desired + ramp * (cmd_ff - desired)
                if in_latch:
                    cmd[5] = desired[5]
            else:
                cmd = desired.copy()
            cmd = np.clip(cmd, self._lower_deg, self._upper_deg)

            # Plant dynamics (nominal vs calibrated/blind STS3215 causal plant)
            if self._plant is not None:
                eff_deg = self._plant.step(cmd, self.dt)
                eff_deg = np.clip(eff_deg, self._lower_deg, self._upper_deg)
            else:
                eff_deg = cmd

            self._data.ctrl[self._act_ids] = physical_values_to_sim(
                eff_deg, self._limits[-1]
            )
            for _ in range(substeps):
                mujoco.mj_step(self._model, self._data)

            meas_after = self._measured_deg()
            err = desired - meas_after
            err[4] = shortest_delta_degrees(float(desired[4]), float(meas_after[4]))
            self._tracking_errors.append(err)

            # Check jaw-pawn contact stall latching (same rule as LiveSession!)
            if in_latch and self._latched_grip_pct is None:
                g_err = float(meas_after[5] - cmd[5])
                g_prog = (
                    abs(float(meas_after[5]) - self._prev_grip_meas)
                    if self._prev_grip_meas is not None
                    else 999.0
                )
                stalled_now = g_prog <= self.grip_progress_epsilon_pct
                if g_err >= self.grip_contact_error_pct * 0.72 and stalled_now:
                    self._stall_ticks += 1
                else:
                    self._stall_ticks = 0
                self._prev_grip_meas = float(meas_after[5])
                if self._stall_ticks >= self.grip_contact_settle_ticks:
                    self._latched_grip_pct = float(
                        np.clip(
                            meas_after[5] - self.grip_hold_squeeze_pct,
                            self._lower_deg[5],
                            self._upper_deg[5],
                        )
                    )
                    grip_event = {
                        "step": self._step_k,
                        "phase": label,
                        "measured_grip_pct": round(float(meas_after[5]), 2),
                        "latched_target_pct": round(float(self._latched_grip_pct), 2),
                    }

            hits = self._check_disallowed_contacts()
            if hits:
                seg_contacts.extend(hits)
                self._disallowed_contacts_log.extend(hits)

            self._cur_desired_deg = desired.copy()

        return {
            "measured_deg": self._measured_deg().tolist(),
            "latched_grip_pct": self._latched_grip_pct,
            "grip_event": grip_event,
            "disallowed_contacts": sorted(set(seg_contacts)),
        }

    def observe(self, phase_hint: str = "observe") -> ObservationContract:
        assert self._kin is not None and self._data is not None
        q_meas = self._measured_deg()
        fk = self._kin.fk(q_meas)
        targets: dict[str, dict[str, Any]] = {}
        if self._pawn_body_id >= 0 and self._request is not None:
            p_xyz = self._pawn_xyz()
            targets[self._request.object_id] = {
                "xyz_m": [round(float(v), 5) for v in p_xyz],
                "uncertainty_m": 0.0022 if self.plant_mode == "blind_physical_proxy" else 0.0005,
                "detector_status": "sim_ground_truth" if self.plant_mode != "blind_physical_proxy" else "synthetic_noisy",
                "skipped_reason": None,
            }
        return ObservationContract(
            timestamp_s=float(self._data.time),
            clock_domain="mujoco_sim_time_s",
            joint_names=tuple(ROBOT_JOINTS),
            joint_positions=tuple(float(v) for v in q_meas),
            joint_velocities=tuple(
                float(self._data.qvel[int(self._model.jnt_dofadr[j])])
                for j in self._joint_ids
            )
            if self._model is not None
            else None,
            joint_efforts=None,
            joint_units=("deg", "deg", "deg", "deg", "deg", "pct"),
            end_effector_pose_m=tuple(float(v) for v in fk["jaw_xyz_m"]),
            end_effector_axis=tuple(float(v) for v in fk["jaw_point_axis"]),
            gripper_state={
                "kind": "hinge_jaw",
                "latched": self._latched_grip_pct is not None,
                "engaged": self._latched_grip_pct is not None,
                "width_or_pressure": float(q_meas[5]),
                "units": "pct",
                "contact_detected": self._latched_grip_pct is not None,
            },
            target_estimates=targets,
            sensor_health={"mode": self.plant_mode, "phase_hint": phase_hint, "ok": True},
            safety_state={
                "disallowed_contacts": len(self._disallowed_contacts_log),
                "torque_enabled": True,
                "limits_ok": True,
                "emergency_stop": False,
            },
        )

    def plan(
        self, obs: ObservationContract, request: PickPlaceTaskRequest
    ) -> AdapterActionPlan:
        del obs
        self._request = request
        self._find_and_stage_pawn(request)
        if self._ff is not None:
            self._ff.reset()
        plan_phases = (
            {"stage": "unfold_high", "clearance_m": request.approach_clearance_m},
            {"stage": "pre_grasp", "target_xyz_m": [round(float(v), 5) for v in self._cur_pick_xyz]},
            {"stage": "grasp_close", "grip_contact_latch": True},
            {"stage": "lift_high", "lift_height_m": request.lift_height_m, "hold_s": request.stability_hold_s},
            {"stage": "place", "target_xyz_m": [round(float(v), 5) for v in request.place_pose_target_m]},
            {"stage": "park_rest"},
        )
        return AdapterActionPlan(
            plan_id=f"so101_sim_plan_{request.task_id}_s{self.seed}",
            adapter_id=self.adapter_id,
            robot_id=self.robot_id,
            task_sha256=request.sha256,
            phases=plan_phases,
            expected_duration_s=18.0,
            metadata={
                "plant_mode": self.plant_mode,
                "use_sysid_v2": self.use_sysid_v2,
                "board_top_z_m": self._board_top_z_m,
            },
        )

    def _solve_pinch(
        self,
        xyz_m: Sequence[float],
        *,
        gripper_pct: float,
        seed_deg: Sequence[float],
        pitch_deg: float = 12.0,
    ) -> list[float]:
        assert self._kin is not None
        return solve_pinch_ik(
            self._kin,  # type: ignore[arg-type]
            xyz_m,
            gripper_pct=gripper_pct,
            seed_deg=seed_deg,
            pitch_deg=pitch_deg,
            pinch_ref_grip_pct=self.pinch_ref_grip_pct,
        )

    def approach(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        assert self._request is not None and self._kin is not None
        t0 = time.monotonic()
        req = self._request
        q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
        q_seed = [-25.0, -16.0, 22.0, 70.0, -15.0, self.open_grip_pct]
        contacts: list[str] = []
        events: list[dict[str, Any]] = []

        if attempt == 0:
            res_u = self._move_segment("unfold_high", q_unfold, max_speed_deg_s=36.0, hold_s=0.15)
            contacts.extend(res_u["disallowed_contacts"])

        p_pre = self._cur_pick_xyz.copy()
        p_pre[2] = self._cur_pick_xyz[2] + req.approach_clearance_m
        q_pre = self._solve_pinch(p_pre, gripper_pct=self.open_grip_pct, seed_deg=q_seed, pitch_deg=21.0)
        res_pre = self._move_segment(f"pre_grasp_a{attempt}", q_pre, max_speed_deg_s=30.0, hold_s=0.35)
        contacts.extend(res_pre["disallowed_contacts"])

        # Optional pre-grasp visual servo trim (models overhead jaw detector dropout honestly!)
        if req.allow_visual_servo and req.max_visual_servo_iters > 0:
            for v_iter in range(req.max_visual_servo_iters):
                self._visual_servo_attempts += 1
                if float(self._rng.random()) < self.overhead_detector_dropout_prob:
                    self._visual_servo_skipped.append("overhead_jaw_not_detected")
                    events.append(
                        {"attempt": attempt, "iter": v_iter, "skipped": "overhead_jaw_not_detected"}
                    )
                    break
                # Settle briefly at pre_grasp before reading residual (matches bench servo_settle)
                self._move_segment(f"servo_settle_a{attempt}_i{v_iter}", None, hold_s=0.20)
                # Measure pinch FK error vs tracked target XY (at consistent pinch_ref_grip_pct!)
                fk_c = self._kin.fk(
                    self._measured_deg()[:5].tolist() + [self.pinch_ref_grip_pct]
                )
                pinch_xy = 0.5 * (
                    np.asarray(fk_c["fixed_tip_xyz_m"][:2])
                    + np.asarray(fk_c["moving_tip_xyz_m"][:2])
                )
                dxy = self._tracked_target_xyz[:2] - pinch_xy
                err_m = float(np.linalg.norm(dxy))
                events.append(
                    {"attempt": attempt, "iter": v_iter, "residual_mm": round(err_m * 1000.0, 2)}
                )
                if err_m < req.visual_servo_tol_m:
                    break
                step = dxy * 0.8
                norm = float(np.linalg.norm(step))
                if norm > 0.011:
                    step *= 0.011 / norm
                self._cur_pick_xyz[:2] += step
                p_pre = self._cur_pick_xyz.copy()
                p_pre[2] = self._cur_pick_xyz[2] + req.approach_clearance_m
                q_pre = self._solve_pinch(
                    p_pre, gripper_pct=self.open_grip_pct, seed_deg=self._measured_deg(), pitch_deg=21.0
                )
                res_t = self._move_segment(
                    f"pre_grasp_trim_a{attempt}_i{v_iter}", q_pre, max_speed_deg_s=16.0, hold_s=0.20
                )
                contacts.extend(res_t["disallowed_contacts"])

        # 2-segment Cartesian vertical descent reduces revolute joint-space inward bow (~1.7 mm -> ~0.4 mm)
        # so the fixed jaw tip clears the pawn head cleanly on both nominal and calibrated workcells.
        p_mid = self._cur_pick_xyz.copy()
        p_mid[2] = self._cur_pick_xyz[2] + 0.5 * req.approach_clearance_m
        q_mid = self._solve_pinch(
            p_mid, gripper_pct=self.open_grip_pct, seed_deg=q_pre, pitch_deg=15.5
        )
        res_mid = self._move_segment(
            f"descend_mid_a{attempt}", q_mid, max_speed_deg_s=14.0, hold_s=0.0
        )
        contacts.extend(res_mid["disallowed_contacts"])

        q_desc = self._solve_pinch(
            self._cur_pick_xyz, gripper_pct=self.open_grip_pct, seed_deg=q_mid, pitch_deg=10.0
        )
        res_desc = self._move_segment(
            f"descend_a{attempt}", q_desc, max_speed_deg_s=14.0, hold_s=0.25
        )
        contacts.extend(res_desc["disallowed_contacts"])
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.APPROACH,
            ok=True,
            status="approached",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Approached and descended for attempt {attempt}.",
            events=tuple(events),
            disallowed_contacts=tuple(sorted(set(contacts))),
        )

    def grasp(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        assert self._kin is not None
        t0 = time.monotonic()
        # Reset per-attempt lift/slip flags so an earlier attempt cannot leak across retries.
        self._lift_succeeded = False
        self._slip_detected = False
        q_cur = self._cur_desired_deg.copy()
        q_close = q_cur[:5].tolist() + [0.0]
        res = self._move_segment(
            f"grasp_close_a{attempt}",
            q_close,
            max_speed_deg_s=14.0,
            max_gripper_speed_pct_s=10.0,
            hold_s=0.45,
            grip_contact_latch=True,
        )
        meas_g = float(res["measured_deg"][5])
        latched = res["latched_grip_pct"]
        # Verify jaw actually engaged the pawn (jaw-pawn contact OR pinch proximity + stalled width)
        fk_now = self._kin.fk(res["measured_deg"])
        pinch_xyz = 0.5 * (
            np.asarray(fk_now["fixed_tip_xyz_m"]) + np.asarray(fk_now["moving_tip_xyz_m"])
        )
        pawn_dist_xy = float(np.linalg.norm((self._pawn_xyz() - pinch_xyz)[:2]))
        in_jaw_contact = False
        assert self._data is not None
        for idx in range(self._data.ncon):
            c = self._data.contact[idx]
            pair = {int(c.geom1), int(c.geom2)}
            if (pair & self._jaw_geom_ids) and (pair & self._pawn_geom_ids):
                in_jaw_contact = True
                break
        caught = bool(
            (latched is not None and meas_g >= self.min_grasp_width_pct)
            and (in_jaw_contact or pawn_dist_xy <= 0.022)
        )
        self._grasp_succeeded = caught
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.GRASP,
            ok=caught,
            status="grasp_latched" if caught else "grasp_missed",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=(
                f"Grasp latched at {meas_g:.2f}% (dist={pawn_dist_xy*1000:.1f} mm)."
                if caught
                else f"Grasp missed (meas_grip={meas_g:.2f}%, latched={latched}, dist={pawn_dist_xy*1000:.1f} mm)."
            ),
            failure_code=None if caught else "grasp_failed",
            metrics={
                "measured_grip_pct": round(meas_g, 2),
                "latched_grip_pct": None if latched is None else round(float(latched), 2),
                "pawn_pinch_xy_mm": round(pawn_dist_xy * 1000.0, 2),
                "in_jaw_contact": in_jaw_contact,
            },
            events=() if res["grip_event"] is None else (res["grip_event"],),
            disallowed_contacts=tuple(res["disallowed_contacts"]),
        )

    def lift(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None
        t0 = time.monotonic()
        req = self._request
        p_lift = self._cur_pick_xyz.copy()
        p_lift[2] = self._cur_pick_xyz[2] + req.lift_height_m
        q_lift = self._solve_pinch(
            p_lift, gripper_pct=0.0, seed_deg=self._measured_deg(), pitch_deg=33.0
        )
        res = self._move_segment(
            "lift_high",
            q_lift,
            max_speed_deg_s=18.0,
            hold_s=min(float(req.stability_hold_s), 0.75),
            grip_contact_latch=True,
        )
        pawn_z = float(self._pawn_xyz()[2])
        lift_gain_m = pawn_z - float(self._initial_pawn_xyz[2])
        self._peak_lift_z_m = max(self._peak_lift_z_m, lift_gain_m)
        lifted = lift_gain_m >= 0.45 * float(req.lift_height_m)
        slipped = not lifted
        self._lift_succeeded = lifted
        self._slip_detected = slipped
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.LIFT,
            ok=lifted and not slipped,
            status="lifted" if lifted else "object_slip",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=(
                f"Lifted pawn +{lift_gain_m*1000.0:.1f} mm cleanly."
                if lifted
                else f"Pawn slipped or failed to lift (gain={lift_gain_m*1000.0:.1f} mm)."
            ),
            failure_code=None if lifted else "object_slip",
            metrics={
                "lift_gain_m": round(lift_gain_m, 4),
                "slip_detected": slipped,
            },
            disallowed_contacts=tuple(res["disallowed_contacts"]),
        )

    def place(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None and self._model is not None and self._data is not None
        t0 = time.monotonic()
        req = self._request
        contacts: list[str] = []
        place_xyz = np.array(
            [
                float(req.place_pose_target_m[0]),
                float(req.place_pose_target_m[1]),
                float(self._cur_pick_xyz[2]),
            ],
            dtype=np.float64,
        )

        p_hi = place_xyz.copy()
        p_hi[2] = place_xyz[2] + req.lift_height_m
        q_hi = self._solve_pinch(p_hi, gripper_pct=0.0, seed_deg=self._measured_deg(), pitch_deg=33.0)
        res_carry = self._move_segment(
            "carry_to_place", q_hi, max_speed_deg_s=18.0, hold_s=0.20, grip_contact_latch=True
        )
        contacts.extend(res_carry["disallowed_contacts"])

        # Check if pawn slipped during carry
        if float(self._pawn_xyz()[2]) - float(self._initial_pawn_xyz[2]) < 0.020:
            self._slip_detected = True

        p_dn = place_xyz.copy()
        p_dn[2] = place_xyz[2] + 0.001
        q_dn = self._solve_pinch(p_dn, gripper_pct=0.0, seed_deg=q_hi, pitch_deg=10.0)
        res_dn = self._move_segment(
            "lower_to_place", q_dn, max_speed_deg_s=14.0, hold_s=0.25, grip_contact_latch=True
        )
        contacts.extend(res_dn["disallowed_contacts"])

        q_rel = q_dn[:5] + [max(self.open_grip_pct, 28.0)]
        res_rel = self._move_segment(
            "release_open",
            q_rel,
            max_speed_deg_s=16.0,
            max_gripper_speed_pct_s=14.0,
            hold_s=0.35,
            grip_contact_latch=False,
        )
        contacts.extend(res_rel["disallowed_contacts"])

        p_ret = place_xyz.copy()
        p_ret[2] = place_xyz[2] + 0.070
        q_ret = self._solve_pinch(
            p_ret, gripper_pct=max(self.open_grip_pct, 26.0), seed_deg=q_hi, pitch_deg=26.0
        )
        res_ret = self._move_segment("retreat_up", q_ret, max_speed_deg_s=24.0, hold_s=0.25)
        contacts.extend(res_ret["disallowed_contacts"])

        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.PLACE,
            ok=not self._slip_detected,
            status="placed" if not self._slip_detected else "slipped_during_carry",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message="Carried, lowered, released, and retreated.",
            failure_code=None if not self._slip_detected else "object_slip",
            disallowed_contacts=tuple(sorted(set(contacts))),
        )

    def recover(
        self, plan: AdapterActionPlan, failure: PhaseOutcome, attempt: int
    ) -> PhaseOutcome:
        del plan
        assert self._request is not None
        t0 = time.monotonic()
        # Reopen jaws, ascend vertically clear of the pawn (matching physical retry_ascend),
        # then return to unfold and re-acquire exact pawn position for retry!
        q_open = self._cur_desired_deg[:5].tolist() + [self.open_grip_pct]
        self._move_segment(
            f"retry_reopen_a{attempt}",
            q_open,
            max_speed_deg_s=20.0,
            max_gripper_speed_pct_s=28.0,
            hold_s=0.15,
            grip_contact_latch=False,
        )
        p_asc = self._cur_pick_xyz.copy()
        p_asc[2] = self._cur_pick_xyz[2] + max(0.055, float(self._request.approach_clearance_m) + 0.015)
        q_asc = self._solve_pinch(
            p_asc,
            gripper_pct=self.open_grip_pct,
            seed_deg=self._measured_deg(),
            pitch_deg=24.0,
        )
        self._move_segment(f"retry_ascend_a{attempt}", q_asc, max_speed_deg_s=24.0, hold_s=0.15)
        q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
        self._move_segment(f"retry_clear_a{attempt}", q_unfold, max_speed_deg_s=30.0, hold_s=0.20)
        # Re-localize pawn from live sim state (cancels intentional initial miss offset!)
        live_pawn = self._pawn_xyz()
        self._tracked_target_xyz[0] = float(live_pawn[0])
        self._tracked_target_xyz[1] = float(live_pawn[1])
        self._cur_pick_xyz[0] = float(live_pawn[0])
        self._cur_pick_xyz[1] = float(live_pawn[1])
        self._grasp_succeeded = False
        self._lift_succeeded = False
        self._slip_detected = False
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.RECOVERY,
            ok=True,
            status="recovered_retargeted",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Recovered from {failure.failure_code}; re-targeted pawn for next attempt.",
            metrics={"retargeted_xy_mm": [round(float(live_pawn[0]) * 1000.0, 2), round(float(live_pawn[1]) * 1000.0, 2)]},
        )

    def verify(
        self,
        plan: AdapterActionPlan,
        initial_obs: ObservationContract,
        final_obs: ObservationContract,
    ) -> PhaseOutcome:
        del plan, initial_obs, final_obs
        assert self._request is not None and self._data is not None
        t0 = time.monotonic()
        final_pawn = self._pawn_xyz()
        target_xy = np.asarray(self._request.place_pose_target_m[:2], dtype=np.float64)
        err_m = float(np.linalg.norm(final_pawn[:2] - target_xy))
        disp_m = float(np.linalg.norm(final_pawn[:2] - self._initial_pawn_xyz[:2]))
        # Check uprightness from pawn body rotation matrix Z-axis
        rot_z = float(self._data.xmat[self._pawn_body_id].reshape(3, 3)[2, 2])
        upright = rot_z >= 0.70
        ok = (
            self._grasp_succeeded
            and self._lift_succeeded
            and not self._slip_detected
            and err_m <= self._request.place_tolerance_m
            and upright
        )
        placed_and_measured = bool(self._grasp_succeeded and self._lift_succeeded)
        reported_err_m = err_m if placed_and_measured else None
        if ok:
            v_fail_code = None
        elif not self._grasp_succeeded:
            v_fail_code = "grasp_failed"
        elif self._slip_detected or not self._lift_succeeded:
            v_fail_code = "object_slip"
        elif not upright:
            v_fail_code = "object_not_upright"
        else:
            v_fail_code = "placement_out_of_tolerance"
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.VERIFY,
            ok=ok,
            status="verified" if ok else "verification_failed",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=(
                f"Final pawn error={err_m*1000.0:.2f} mm, displacement={disp_m*1000.0:.1f} mm, upright={upright}."
            ),
            failure_code=v_fail_code,
            metrics={
                "placement_error_m": reported_err_m,
                "placement_error_mm": None if reported_err_m is None else round(reported_err_m * 1000.0, 3),
                "raw_final_distance_mm": round(err_m * 1000.0, 3),
                "target_displacement_m": disp_m,
                "pawn_upright": upright,
                "pawn_z_axis_cos": round(rot_z, 4),
            },
        )

    def safe_finalize(self) -> PhaseOutcome:
        t0 = time.monotonic()
        if self._model is not None and self._data is not None:
            q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
            q_park = np.clip(
                np.asarray(DEFAULT_PARK_POSE_DEG, dtype=np.float64),
                self._lower_deg + 1.0,
                self._upper_deg - 1.0,
            )
            self._move_segment("unfold_return", q_unfold, max_speed_deg_s=36.0, hold_s=0.10)
            self._move_segment("park_rest", q_park.tolist(), max_speed_deg_s=36.0, hold_s=0.10)
            # Restore original model physics parameters so a shared preloaded MjModel stays clean.
            if self._orig_geom_friction is not None:
                self._model.geom_friction[:] = self._orig_geom_friction
            if self._orig_body_mass is not None:
                self._model.body_mass[:] = self._orig_body_mass
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.COMPLETE,
            ok=True,
            status="safe_finalized_parked",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message="Returned arm cleanly to parked rest pose in simulation.",
        )

    def collect_metrics(
        self, phases: Sequence[PhaseOutcome], verify_outcome: PhaseOutcome
    ) -> TrialMetrics:
        err_m = verify_outcome.metrics.get("placement_error_m")
        err_mm = None if err_m is None else round(float(err_m) * 1000.0, 3)
        disp_m = verify_outcome.metrics.get("target_displacement_m")

        per_joint_rmse: dict[str, float] = {}
        per_joint_max: dict[str, float] = {}
        arm5_rmse: float | None = None
        if self._tracking_errors:
            arr = np.asarray(self._tracking_errors, dtype=np.float64)
            arm5_rmse = float(np.sqrt(np.mean(arr[:, :5] ** 2)))
            for idx, jname in enumerate(ROBOT_JOINTS):
                per_joint_rmse[jname] = round(float(np.sqrt(np.mean(arr[:, idx] ** 2))), 4)
                per_joint_max[jname] = round(float(np.max(np.abs(arr[:, idx]))), 4)

        phase_durs: dict[str, float] = {}
        recovery_count = 0
        estops = 0
        for p in phases:
            phase_durs[p.phase.value] = round(
                phase_durs.get(p.phase.value, 0.0) + float(p.duration_s), 5
            )
            if p.phase == LifecyclePhase.RECOVERY:
                recovery_count += 1
            if p.emergency_stop:
                estops += 1

        sim_duration = float(self._step_k * self.dt)
        return TrialMetrics(
            grasp_succeeded=self._grasp_succeeded,
            lift_succeeded=self._lift_succeeded,
            slip_detected=self._slip_detected,
            placement_error_m=None if err_m is None else float(err_m),
            placement_error_mm=err_mm,
            target_displacement_m=None if disp_m is None else float(disp_m),
            disallowed_contacts=len(self._disallowed_contacts_log),
            emergency_stops=estops,
            human_intervention=False,
            tracking_primary_rmse=arm5_rmse,
            tracking_primary_units="deg",
            per_joint_rmse=per_joint_rmse,
            per_joint_max_abs=per_joint_max,
            visual_servo_attempts=self._visual_servo_attempts,
            visual_servo_skipped_reasons=tuple(self._visual_servo_skipped),
            uncertainty_mm=2.2 if self.plant_mode == "blind_physical_proxy" else 0.5,
            duration_s=sim_duration,
            phase_durations_s=phase_durs,
            recovery_attempts=recovery_count,
        )
