"""Shared inverse actuator model. No hardware or simulation runtime imports."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

DEFAULT_SYSID_V2_MODEL = (Path.home() / "Developer/world-forge/outputs/sysid/so101_physical_bench_v2/candidate_actuator_model.json")
SYSID_JOINT_ORDER: tuple[str, ...] = (
    "rotation",
    "pitch",
    "elbow",
    "wrist_pitch",
    "wrist_roll",
    "jaw",
)


# --- SysID v2 coupled-gravity + stick-slip feedforward controller ------------


class SysIDv2Feedforward:
    """Strictly causal inverse of ``world-forge``'s ``PhysicalActuatorModel`` (v1 & v2).

    Converts a smooth planned trajectory ``q_des[k]`` (degrees / %) into
    feedforward commands ``u_cmd`` that pre-compensate transport delay, coupled
    planar gravity sag, first-order lag, and (pose-dependent in v2) Coulomb
    stick-slip deadband, plus a tightly bounded outer-loop integral trim
    (disabled on gripper contact).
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
    ) -> None:
        v2 = self._extract_v2(model_payload)
        self._is_v2 = v2 is not None
        if v2 is not None:
            mech = v2["mechanisms"]
            cg = v2.get("coupled_planar_gravity", {})
            pj = v2["per_joint"]
            self.model_id = str(v2.get("model_id", "physical_sts3215_actuator_v2"))
            self.delay_s = np.array([float(pj[n]["delay_s"]) for n in SYSID_JOINT_ORDER], dtype=float)
            self.tau_s = np.array([float(pj[n]["tau_s"]) for n in SYSID_JOINT_ORDER], dtype=float)
            self.deadband = np.array(
                [float(pj[n].get("base_deadband", pj[n].get("deadband", 0.0))) for n in SYSID_JOINT_ORDER],
                dtype=float,
            )
            self.bias = np.array([float(pj[n]["bias"]) for n in SYSID_JOINT_ORDER], dtype=float)
            self.grav_enabled = bool(mech.get("coupled_planar_gravity", cg.get("enabled", True)))
            self.sign_elbow = float(cg.get("sign_elbow", -1.0))
            self.sign_wrist = float(cg.get("sign_wrist", 1.0))
            self._v2_center = np.array([float(x) for x in v2["center"]], dtype=float)
            self._v2_enable_linear_slope = bool(mech.get("equilibrium_linear_slope", True))
            self._v2_load_friction_mode = str(mech.get("load_friction_mode", "planar_trig"))
            P = np.array([[float(x) for x in pj[n]["raw_params"]] for n in SYSID_JOINT_ORDER], dtype=float)
            self._v2_log_db0 = np.clip(P[:, 3], -9.5, -1.8)
            self._v2_w_eq = P[:, 8:18].copy()
            self._v2_c_fr = P[:, 18:25].copy()
            c1 = float(self._v2_center[1])
            c12 = c1 + self.sign_elbow * float(self._v2_center[2])
            c123 = c12 + self.sign_wrist * float(self._v2_center[3])
            self._v2_refs = (
                math.sin(c1), math.cos(c1),
                math.sin(c12), math.cos(c12),
                math.sin(c123), math.cos(c123),
            )
            self.gp = np.zeros(6, dtype=float)
            self.ge = np.zeros(4, dtype=float)
            self.gw = np.zeros(2, dtype=float)
        else:
            m = model_payload["model"] if "model" in model_payload else model_payload
            pj = m["per_joint"]
            self.model_id = str(m.get("model_id", "physical_sts3215_actuator"))
            self.delay_s = np.array([float(pj[n]["delay_s"]) for n in SYSID_JOINT_ORDER], dtype=float)
            self.tau_s = np.array([float(pj[n]["tau_s"]) for n in SYSID_JOINT_ORDER], dtype=float)
            self.deadband = np.array([float(pj[n]["deadband"]) for n in SYSID_JOINT_ORDER], dtype=float)
            self.bias = np.array([float(pj[n]["bias"]) for n in SYSID_JOINT_ORDER], dtype=float)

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
        self.trim_deg = np.zeros(6, dtype=np.float64)

    @staticmethod
    def _extract_v2(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
        if not isinstance(payload, Mapping):
            return None
        for key in ("physical_actuator_model_v2", "model"):
            inner = payload.get(key)
            if isinstance(inner, Mapping) and "mechanisms" in inner and "center" in inner:
                return inner
        if "mechanisms" in payload and "center" in payload and "per_joint" in payload:
            return payload
        return None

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

    def _v2_eq_and_deadband_model_units(self, q_mod: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th1 = float(q_mod[1])
        th12 = th1 + self.sign_elbow * float(q_mod[2])
        th123 = th12 + self.sign_wrist * float(q_mod[3])
        s1_0, c1_0, s12_0, c12_0, s123_0, c123_0 = self._v2_refs
        ds1, dc1 = math.sin(th1) - s1_0, math.cos(th1) - c1_0
        ds12, dc12 = math.sin(th12) - s12_0, math.cos(th12) - c12_0
        ds123, dc123 = math.sin(th123) - s123_0, math.cos(th123) - c123_0
        eq = np.zeros(6, dtype=np.float64)
        db = np.zeros(6, dtype=np.float64)
        for j in range(6):
            wj = self._v2_w_eq[j]
            dq_c = float(q_mod[j]) - float(self._v2_center[j])
            g_val = float(wj[0]) + (float(wj[1]) * dq_c if self._v2_enable_linear_slope else 0.0)
            g_grav = 0.0
            if self.grav_enabled:
                if j in (1, 2, 3):
                    g_grav = (
                        float(wj[4]) * ds1 + float(wj[5]) * dc1
                        + float(wj[6]) * ds12 + float(wj[7]) * dc12
                        + float(wj[8]) * ds123 + float(wj[9]) * dc123
                    )
                    g_val += g_grav
                elif j in (0, 4):
                    g_val += float(wj[2]) * math.sin(dq_c) + float(wj[3]) * (math.cos(dq_c) - 1.0)
            eq[j] = g_val

            lh = float(self._v2_log_db0[j])
            if self._v2_load_friction_mode != "none" and j in (1, 2, 3):
                cfj = self._v2_c_fr[j]
                g_load = float(wj[0]) + g_grav
                g_mag = math.sqrt(g_load * g_load + 1e-4) - 0.01
                lh += float(cfj[0]) * g_mag
                if self._v2_load_friction_mode == "planar_trig":
                    lh += (
                        float(cfj[1]) * ds1 + float(cfj[2]) * dc1
                        + float(cfj[3]) * ds12 + float(cfj[4]) * dc12
                        + float(cfj[5]) * ds123 + float(cfj[6]) * dc123
                    )
                lh = max(-9.5, min(-1.8, lh))
            db[j] = math.exp(lh)
        return eq, db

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
        if self._is_v2:
            eq_mod, deadband_mod = self._v2_eq_and_deadband_model_units(q_lead_mod)
        else:
            eq_mod = self.bias + self._gravity_sag_model_units(q_lead_mod)
            deadband_mod = self.deadband

        # Residual error drives smooth stick-slip direction + tiny bounded trim
        err_deg = q_now - q_meas_deg
        err_mod = self._to_model_units(err_deg)

        # Effective velocity + residual error determines Coulomb deadband breakaway direction
        drive_signal = qdot_mod + 2.0 * err_mod
        db_comp_mod = self.deadband_gain * deadband_mod * np.tanh(drive_signal / 0.04)
        vel_comp_mod = self.vel_lead_gain * self.tau_s * qdot_mod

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
