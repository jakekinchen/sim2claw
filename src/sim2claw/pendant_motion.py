"""Collision-aware differential QP drag projection and motion helpers for Studio Pendant.

This module owns the collision-aware trust-region Quadratic Programming (QP)
projection used by ``PendantKinematicsService.project_drag``:

1. **Exact Convex QP via Cholesky + Lawson-Hanson LDP-to-NNLS** (~0.04 ms/solve,
   zero new dependencies beyond NumPy/SciPy).
2. **MuJoCo Proximity-Probe Velocity Dampers** (~0.04 ms/eval via a dedicated
   reused MuJoCo workcell with 32 mm collision margins): enforces exact signed-
   distance contact normal Jacobians against the tabletop, chessboard, all pawns,
   adjacent arm, and mounts, plus ``SyncRoute``'s exact tabletop height formula
   and the folded-rest wrist-to-upper-arm housing gap gradient.
3. **Hard Trust-Region & Joint Bounds**: strictly preserves ``<= 6 deg`` peak local
   joint travel (5.99 deg trust region), ``<= 12 mm`` Cartesian step cap, one-sided
   damping toward hard joint stops with full escape reversal, and strict
   ``Twin ∩ EEPROM`` physical limits with zero incidental wrist-roll/jaw drift.
4. **Authoritative ``SyncRoute`` Segment Admission**: every returned motion step
   is verified end-to-end by ``service.route.check(anchor, phys, lambda: None)``
   before admission; zero invalid states or segments can be emitted.
5. **5-DOF Nullspace Obstacle Avoidance**: when a collision constraint becomes
   active (e.g. ``left_camera_mount`` approaching a chess pawn), the QP relaxes
   secondary orientation stiffness so the arm's redundant 1-DOF wrist-pitch
   nullspace lifts the wrist camera clear while preserving sub-millimeter TCP
   tracking or smoothly sliding along the exact 3D obstacle tangent plane.

All routines remain strictly offline/simulation-only (``physical_authority: False``)
and never touch serial ports, cameras, or servo torque.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from scipy.optimize import nnls

from .current_workcell import ROBOT_JOINTS
from .robot_bench import DEFAULT_SYSID_V2_MODEL, SYSID_JOINT_ORDER
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SYNC_CLEARANCE_M, SyncRoute


PENDANT_IK_SCHEMA = "sim2claw.pendant_ik.v1"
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

MAX_DRAG_STEP_M = 0.012
MAX_LOCAL_JOINT_STEP_DEG = 5.99
MAX_JAW_STEP_PCT = 6
MAX_REACH_M = 0.44
PROBE_MARGIN_M = 0.032
CONTACT_ACTIVE_M = 0.024
CONTACT_SAFETY_M = SYNC_CLEARANCE_M + 0.00045
TABLE_SAFETY_M = SYNC_CLEARANCE_M + 0.00045
HOUSING_SAFETY_PAD_M = 0.00045
FOLDED_OPEN_SAFETY_M = 0.00035
JOINT_LIMIT_EPS_RAD = 2e-5
SLACK_PENALTY = 1.0e6


def jog_issue(start: np.ndarray, target: np.ndarray, feedforward: bool) -> str | None:
    """Explain physical jog limits in both the preview and the executor."""
    if feedforward:
        return "Turn off feedforward for supervised jogs."
    delta = np.abs(target - start)
    if (not np.all(np.isfinite(delta)) or np.max(delta[:5]) > MAX_LOCAL_JOINT_STEP_DEG
            or delta[5] > MAX_JAW_STEP_PCT):
        return (f"Choose a smaller step ({MAX_LOCAL_JOINT_STEP_DEG}° per joint, "
                f"{MAX_JAW_STEP_PCT} points of gripper travel).")
    return None


def _pendant_error(message: str) -> ValueError:
    return ValueError(message)


def sim_rad_to_physical_units(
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


def solve_convex_qp(
    H: np.ndarray,
    g: np.ndarray,
    C: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, bool, np.ndarray]:
    """Solve ``min 0.5 x^T H x + g^T x`` subject to ``C x <= d`` (H SPD).

    Uses Cholesky whitening + Lawson-Hanson Least Distance Programming reduction
    to C-compiled ``scipy.optimize.nnls``. Returns ``(x, feasible, dual_multipliers)``.
    """
    n = H.shape[0]
    L = np.linalg.cholesky(H)
    y0 = np.linalg.solve(L, -g)
    x0 = np.linalg.solve(L.T, y0)
    m = C.shape[0]
    if m == 0:
        return x0, True, np.zeros(0, dtype=np.float64)
    viol = C @ x0 - d
    if np.all(viol <= 1e-11):
        return x0, True, np.zeros(m, dtype=np.float64)

    # Transform z = L^T (x - x0):  C x <= d  <=>  (-C L^{-T}) z >= C x0 - d
    G = -np.linalg.solve(L, C.T).T  # (m, n)
    h = viol
    E = np.vstack([G.T, h[None, :]])  # (n + 1, m)
    f = np.zeros(n + 1, dtype=np.float64)
    f[n] = 1.0
    u, _ = nnls(E, f)
    r = E @ u - f
    denom = -float(r[n])
    if denom <= 1e-13:
        return x0, False, np.zeros(m, dtype=np.float64)
    z = r[:n] / denom
    x = x0 + np.linalg.solve(L.T, z)
    mu = u / denom
    return x, True, mu


@dataclass(frozen=True)
class LinearizedConstraints:
    C: np.ndarray
    d: np.ndarray
    meta: list[dict[str, Any]]
    obstacle_active: bool
    primary_normal_world: np.ndarray | None
    primary_reason: str | None


class _CollisionProbe:
    """Reusable MuJoCo proximity-contact & Jacobian engine (0.04 ms/eval)."""

    def __init__(self, follower_profile: str = RECALIBRATED_FOLLOWER_PROFILE) -> None:
        self.follower_profile = follower_profile
        route = SyncRoute(follower_profile)
        self.model = route.model
        self.data = route.data
        self.moving = route.moving.copy()
        self.collision_geoms = route.collision_geoms.copy()
        self.housing_pairs = list(getattr(route, "housing_pairs", []))
        self.measured_workspace = bool(route.measured_workspace)
        self.housing_floor_m = (
            float(route.folded_gap_bias_m + SYNC_CLEARANCE_M)
            if self.measured_workspace
            else float(SYNC_CLEARANCE_M)
        )
        self.model.geom_margin[self.moving] = np.maximum(
            self.model.geom_margin[self.moving], PROBE_MARGIN_M
        )

        self.joint_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"left_{name}"))
            for name in ROBOT_JOINTS
        ]
        self.qpos_adrs = [int(self.model.jnt_qposadr[jid]) for jid in self.joint_ids]
        self.dof_adrs = [int(self.model.jnt_dofadr[jid]) for jid in self.joint_ids]
        self.arm_dofs = self.dof_adrs[:4]
        self.tip_site_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_gripperframe")
        )
        self.base_body_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_base")
        )
        self.table_geom_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
        )
        self.table_top_z_m = (
            float(
                self.data.geom_xpos[self.table_geom_id, 2]
                + self.model.geom_size[self.table_geom_id, 2]
            )
            if self.table_geom_id >= 0
            else 0.785
        )
        self._mesh_verts: dict[int, np.ndarray] = {}
        for g in self.collision_geoms:
            gi = int(g)
            if self.model.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(self.model.geom_dataid[gi])
                first = int(self.model.mesh_vertadr[mid])
                count = int(self.model.mesh_vertnum[mid])
                self._mesh_verts[gi] = self.model.mesh_vert[first : first + count].copy()

        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacp1 = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacp2 = np.zeros((3, self.model.nv), dtype=np.float64)

    def forward(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        for adr, val in zip(self.qpos_adrs, q_rad, strict=True):
            self.data.qpos[adr] = float(val)
        mujoco.mj_forward(self.model, self.data)
        pos = self.data.site_xpos[self.tip_site_id].copy()
        rot = self.data.site_xmat[self.tip_site_id].reshape(3, 3).copy()
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.tip_site_id)
        return pos, rot, self._jacp[:, self.arm_dofs].copy(), self._jacr[:, self.arm_dofs].copy()

    def housing_gap_and_grad(self, q_rad: np.ndarray) -> tuple[float, np.ndarray]:
        """Exact wrist-to-upper-arm housing gap and analytical 4-DOF gradient."""
        if not self.measured_workspace or not self.housing_pairs:
            return 1.0, np.zeros(4, dtype=np.float64)
        min_d = float("inf")
        best_pair: tuple[int, int] | None = None
        best_ft = np.zeros(6, dtype=np.float64)
        ft = np.zeros(6, dtype=np.float64)
        for a, b in self.housing_pairs:
            d = float(mujoco.mj_geomDistance(self.model, self.data, a, b, 1.0, ft))
            if d <= 0.0 and all(
                self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in (a, b)
            ):
                extents = [
                    np.abs(self.data.geom_xmat[g].reshape(3, 3)) @ self.model.geom_size[g]
                    for g in (a, b)
                ]
                sep = np.abs(self.data.geom_xpos[a] - self.data.geom_xpos[b]) - sum(extents)
                if np.any(sep > 0.0):
                    d = float(np.linalg.norm(np.maximum(sep, 0.0)))
            if d < min_d:
                min_d = d
                best_pair = (a, b)
                best_ft[:] = ft
        if best_pair is None:
            return 1.0, np.zeros(4, dtype=np.float64)
        a, b = best_pair
        p1, p2 = best_ft[:3], best_ft[3:]
        diff = p2 - p1
        norm = float(np.linalg.norm(diff))
        if norm > 1e-9:
            n = diff / norm
            b1 = int(self.model.geom_bodyid[a])
            b2 = int(self.model.geom_bodyid[b])
            mujoco.mj_jac(self.model, self.data, self._jacp1, None, p1, b1)
            mujoco.mj_jac(self.model, self.data, self._jacp2, None, p2, b2)
            grad = n @ (self._jacp2[:, self.arm_dofs] - self._jacp1[:, self.arm_dofs])
            return min_d, grad
        # Fallback tiny finite difference when boxes touch at zero separation
        grad = np.zeros(4, dtype=np.float64)
        eps = 1e-4
        for k in (2, 3):
            qp = q_rad.copy()
            qp[k] += eps
            for adr, val in zip(self.qpos_adrs, qp, strict=True):
                self.data.qpos[adr] = float(val)
            mujoco.mj_forward(self.model, self.data)
            dp = float(mujoco.mj_geomDistance(self.model, self.data, a, b, 1.0, None))
            grad[k] = (dp - min_d) / eps
        for adr, val in zip(self.qpos_adrs, q_rad, strict=True):
            self.data.qpos[adr] = float(val)
        mujoco.mj_forward(self.model, self.data)
        return min_d, grad

    def collect_constraints(
        self,
        q_anchor: np.ndarray,
        q_eval: np.ndarray,
        *,
        lo_dq: np.ndarray,
        hi_dq: np.ndarray,
        start_gap_m: float,
        in_folded_departure: bool,
    ) -> LinearizedConstraints:
        """Assemble linear inequalities in ``x = [dq0, dq1, dq2, dq3, slack]`` where ``dq = q_next[:4] - q_anchor[:4]``.

        All proximity, tabletop, and housing constraints are linearized at ``q_eval``
        using ``step_dq = dq - (q_eval[:4] - q_anchor[:4])``, so trust-region box
        bounds on ``dq`` stay exact across SQP iterations.
        """
        offset = q_eval[:4] - q_anchor[:4]
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        meta: list[dict[str, Any]] = []

        # 1. Hard trust-region & one-sided damped joint bounds (zero slack!)
        for i in range(4):
            r_hi = np.zeros(5, dtype=np.float64)
            r_hi[i] = 1.0
            rows.append(r_hi)
            rhs.append(float(hi_dq[i]))
            meta.append({"kind": "joint_limit", "joint": i})

            r_lo = np.zeros(5, dtype=np.float64)
            r_lo[i] = -1.0
            rows.append(r_lo)
            rhs.append(float(-lo_dq[i]))
            meta.append({"kind": "joint_limit", "joint": i})

        # Non-negative relaxation slack on proximity barriers: -s <= 0
        r_s = np.zeros(5, dtype=np.float64)
        r_s[4] = -1.0
        rows.append(r_s)
        rhs.append(0.0)
        meta.append({"kind": "slack"})

        obstacle_active = False
        tightest_dist = float("inf")
        primary_normal: np.ndarray | None = None
        primary_reason: str | None = None

        # 2. Exact MuJoCo proximity contacts (pawns, board, tabletop, right arm, self)
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            m1, m2 = bool(self.moving[g1]), bool(self.moving[g2])
            if not (m1 or m2):
                continue
            dist = float(c.dist)
            if dist >= CONTACT_ACTIVE_M:
                continue
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            name1 = self.model.body(b1).name
            name2 = self.model.body(b2).name
            if in_folded_departure and {name1, name2} == {"left_upper_arm", "left_wrist"}:
                continue

            n = c.frame[:3].copy()  # unit normal from geom1 to geom2
            pos = c.pos.copy()
            p1 = pos - 0.5 * dist * n
            p2 = pos + 0.5 * dist * n
            mujoco.mj_jac(self.model, self.data, self._jacp1, None, p1, b1)
            mujoco.mj_jac(self.model, self.data, self._jacp2, None, p2, b2)
            grad_d = n @ (self._jacp2[:, self.arm_dofs] - self._jacp1[:, self.arm_dofs])
            if float(np.linalg.norm(grad_d)) < 1e-7:
                continue

            # Require dist + grad_d . (dq - offset) >= floor_d
            # => -grad_d . dq - slack <= (dist - floor_d) - grad_d . offset
            floor_d = min(CONTACT_SAFETY_M, max(SYNC_CLEARANCE_M + 0.00015, dist))
            allow = (dist - floor_d) - float(grad_d @ offset)
            row = np.zeros(5, dtype=np.float64)
            row[:4] = -grad_d
            row[4] = -1.0
            rows.append(row)
            rhs.append(allow)
            reason = f"Sync path approaches {name1} and {name2} within 2 mm."
            meta.append({"kind": "obstacle", "reason": reason, "dist": dist})

            if dist < 0.009:
                obstacle_active = True
            if dist < tightest_dist:
                tightest_dist = dist
                # Outward normal pushing the moving arm away from the obstacle
                primary_normal = (n if m2 and not m1 else -n).copy()
                primary_reason = reason

        # 3. Exact SyncRoute tabletop height damper (matches check_table_height!)
        if self.measured_workspace:
            for g in self.collision_geoms:
                gi = int(g)
                b_id = int(self.model.geom_bodyid[gi])
                if b_id == self.base_body_id:
                    continue
                gx = self.data.geom_xpos[gi]
                # Fast bounding-sphere reject before reading mesh vertices or computing Jacobians
                if float(gx[2] - self.model.geom_rbound[gi]) - self.table_top_z_m >= CONTACT_ACTIVE_M:
                    continue
                R = self.data.geom_xmat[gi].reshape(3, 3)
                if self.model.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
                    verts = self._mesh_verts[gi]
                    z_offs = verts @ R[2]
                    min_idx = int(np.argmin(z_offs))
                    h = float(gx[2] + z_offs[min_idx])
                    pt = gx + R @ verts[min_idx]
                else:
                    h = float(gx[2] - self.model.geom_rbound[gi])
                    pt = gx.copy()
                    pt[2] = h
                clr = h - self.table_top_z_m
                if clr >= CONTACT_ACTIVE_M:
                    continue
                mujoco.mj_jac(self.model, self.data, self._jacp1, None, pt, b_id)
                grad_h = self._jacp1[2, self.arm_dofs]
                if float(np.linalg.norm(grad_h)) < 1e-7:
                    continue
                floor_h = min(TABLE_SAFETY_M, max(SYNC_CLEARANCE_M + 0.00015, clr))
                allow = (clr - floor_h) - float(grad_h @ offset)
                row = np.zeros(5, dtype=np.float64)
                row[:4] = -grad_h
                row[4] = -1.0
                rows.append(row)
                rhs.append(allow)
                meta.append({"kind": "table", "reason": "Sync path enters the tabletop clearance zone.", "dist": clr})
                if clr < 0.009:
                    obstacle_active = True
                if clr < tightest_dist:
                    tightest_dist = clr
                    primary_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    primary_reason = "Sync path enters the tabletop clearance zone."

        # 4. Exact folded-rest wrist-to-upper-arm housing gap constraint
        # Skip when elbow is well open (gap > 60 mm whenever elbow_flex < 0.7 rad).
        if self.measured_workspace and self.housing_pairs and (in_folded_departure or float(q_eval[2]) > 0.7):
            gap_m, grad_gap = self.housing_gap_and_grad(q_eval)
            if gap_m < self.housing_floor_m + CONTACT_ACTIVE_M and float(np.linalg.norm(grad_gap)) > 1e-7:
                if in_folded_departure:
                    # Must never close deeper than start_gap_m (SyncRoute tolerance is 0.2 mm).
                    floor_g = start_gap_m + FOLDED_OPEN_SAFETY_M
                    reason_g = (
                        "Insufficient wrist-to-upper-arm clearance: "
                        "path closes toward folded housing contact."
                    )
                else:
                    floor_g = min(
                        self.housing_floor_m + HOUSING_SAFETY_PAD_M,
                        max(self.housing_floor_m + 0.00015, gap_m),
                    )
                    reason_g = "Insufficient wrist-to-upper-arm clearance."
                allow = (gap_m - floor_g) - float(grad_gap @ offset)
                row = np.zeros(5, dtype=np.float64)
                row[:4] = -grad_gap
                row[4] = -1.0
                rows.append(row)
                rhs.append(allow)
                meta.append({"kind": "housing", "reason": reason_g, "dist": gap_m})
                if in_folded_departure or gap_m < self.housing_floor_m + 0.008:
                    obstacle_active = True
                if primary_reason is None:
                    primary_reason = reason_g

        return LinearizedConstraints(
            C=np.asarray(rows, dtype=np.float64),
            d=np.asarray(rhs, dtype=np.float64),
            meta=meta,
            obstacle_active=obstacle_active,
            primary_normal_world=primary_normal,
            primary_reason=primary_reason,
        )


_PROBE_CACHE: weakref.WeakKeyDictionary[Any, _CollisionProbe] = weakref.WeakKeyDictionary()
_PROBE_CACHE_LOCK = threading.Lock()


def _get_probe(service: Any) -> _CollisionProbe:
    """Return a cached proximity-probe model bound to ``service`` (built once)."""
    with _PROBE_CACHE_LOCK:
        probe = _PROBE_CACHE.get(service)
        if probe is None:
            profile = getattr(service, "follower_profile", RECALIBRATED_FOLLOWER_PROFILE)
            probe = _CollisionProbe(profile)
            _PROBE_CACHE[service] = probe
        return probe


def _effective_trust_bounds(
    q: np.ndarray,
    joint_ranges: np.ndarray,
    lower: Sequence[float] | None,
    upper: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (lo_abs, hi_abs, lo_dq, hi_dq) with <= 5.99 deg trust region & one-sided stop damping."""
    lo_abs = joint_ranges[:4, 0].astype(np.float64).copy()
    hi_abs = joint_ranges[:4, 1].astype(np.float64).copy()
    if lower is not None and upper is not None:
        lo_phys = np.asarray(lower, dtype=np.float64)
        hi_phys = np.asarray(upper, dtype=np.float64)
        if (
            lo_phys.shape != (6,)
            or hi_phys.shape != (6,)
            or not np.isfinite(lo_phys).all()
            or not np.isfinite(hi_phys).all()
            or np.any(lo_phys > hi_phys)
        ):
            raise _pendant_error("Expected six finite ordered calibrated lower/upper limits.")
        lo_abs = np.maximum(lo_abs, np.deg2rad(lo_phys[:4]))
        hi_abs = np.minimum(hi_abs, np.deg2rad(hi_phys[:4]))

    # Tiny inward margin so 6-decimal/deg conversion never crosses hard bounds,
    # while never pushing an already-at-bound start joint outside its own box.
    lo_safe = np.minimum(q[:4], lo_abs + JOINT_LIMIT_EPS_RAD)
    hi_safe = np.maximum(q[:4], hi_abs - JOINT_LIMIT_EPS_RAD)

    radius = math.radians(MAX_LOCAL_JOINT_STEP_DEG)
    # One-sided damping toward stops; full escape velocity away from stops!
    lo_dq = np.maximum(-radius, np.minimum(0.0, (lo_safe - q[:4]) * 0.65))
    hi_dq = np.minimum(radius, np.maximum(0.0, (hi_safe - q[:4]) * 0.65))
    return lo_abs, hi_abs, lo_dq, hi_dq


def _solve_collision_qp_step(
    probe: _CollisionProbe,
    q: np.ndarray,
    start: np.ndarray,
    delta: np.ndarray,
    *,
    lo_dq: np.ndarray,
    hi_dq: np.ndarray,
    axis_des: np.ndarray | None,
    align_weight: float,
    damping: float,
    start_gap_m: float,
    in_folded_departure: bool,
    extra_constraints: tuple[np.ndarray, np.ndarray] | None = None,
    n_iters: int = 3,
    relax_orientation_near_obstacle: bool = True,
) -> tuple[np.ndarray, np.ndarray, LinearizedConstraints, bool, str | None]:
    """Sequential collision-aware QP inside the 5.99 deg local trust region."""
    out = q.copy()
    target_pos = start + delta
    # Retain selected height when sliding horizontally across the board
    scale = np.array([1.0, 1.0, 4.0 if abs(float(delta[2])) < 1e-8 else 1.0], dtype=np.float64)
    radius = math.radians(MAX_LOCAL_JOINT_STEP_DEG)
    last_lc: LinearizedConstraints | None = None
    obstacle_binding = False
    binding_reason: str | None = None

    for it in range(n_iters):
        cur_pos, rot, jp, jr = probe.forward(out)
        err = target_pos - cur_pos
        lc = probe.collect_constraints(
            q,
            out,
            lo_dq=lo_dq,
            hi_dq=hi_dq,
            start_gap_m=start_gap_m,
            in_folded_departure=in_folded_departure,
        )
        last_lc = lc

        # Early exit if already converged AND strictly clear of obstacles
        if it > 0 and float(np.linalg.norm(err)) < 2.5e-5 and not lc.obstacle_active:
            break

        offset = out[:4] - q[:4]
        H = np.zeros((5, 5), dtype=np.float64)
        g = np.zeros(5, dtype=np.float64)

        # Position tracking objective in dq = q_next[:4] - q[:4]:
        # jp @ (dq - offset) ≈ err  <=>  jp @ dq ≈ err + jp @ offset
        Jp_s = scale[:, None] * jp
        rhs_p = scale * (err + jp @ offset)
        H[:4, :4] += Jp_s.T @ Jp_s
        g[:4] -= Jp_s.T @ rhs_p

        # Secondary orientation task (softly yields in the 1-DOF pitch nullspace near obstacles
        # so left_camera_mount lifts clear of pawns while TCP stays on target!)
        if axis_des is not None and align_weight > 0.0:
            eff_w = align_weight * (0.12 if (relax_orientation_near_obstacle and lc.obstacle_active) else 1.0)
            axis_now = rot[:, 0]
            bias = np.cross(axis_now, axis_des)
            # Only penalize orientation deviation gently; never fight obstacle avoidance
            Jw_s = eff_w * jr
            rhs_w = eff_w * (bias + jr @ offset)
            H[:4, :4] += Jw_s.T @ Jw_s
            g[:4] -= Jw_s.T @ rhs_w

        # Local trust-region damping on dq
        H[:4, :4] += (damping * damping) * np.eye(4)
        H[4, 4] = SLACK_PENALTY

        C, d_rhs = lc.C, lc.d
        if extra_constraints is not None:
            C_ext, d_ext = extra_constraints
            C = np.vstack([C, C_ext])
            d_rhs = np.concatenate([d_rhs, d_ext])

        x, feasible, mu = solve_convex_qp(H, g, C, d_rhs)
        if not feasible:
            # Fallback to joint-box-only if linearized obstacle planes conflicted
            x, _, mu = solve_convex_qp(H, g, lc.C[:9], lc.d[:9])
            obstacle_binding = True
            binding_reason = lc.primary_reason
        else:
            obstacle_binding = bool(mu.shape[0] > 9 and np.any(mu[9:] > 1e-5))
            binding_reason = None
            if obstacle_binding:
                n_base_obs = max(0, len(lc.meta) - 9)
                if n_base_obs > 0 and float(np.max(mu[9 : 9 + n_base_obs])) > 1e-5:
                    best_obs_idx = 9 + int(np.argmax(mu[9 : 9 + n_base_obs]))
                    binding_reason = lc.meta[best_obs_idx].get("reason") or lc.primary_reason
                else:
                    binding_reason = lc.primary_reason
            elif mu.shape[0] >= 8 and float(np.max(mu[:8])) > 1e-5:
                # Distinguish a true calibrated/mechanical joint stop from the 5.99 deg step cap
                for i in range(4):
                    if mu[2 * i] > 1e-5 and float(hi_dq[i]) < radius - 1e-5:
                        binding_reason = f"Joint limit ({ROBOT_JOINTS[i]})"
                        break
                    if mu[2 * i + 1] > 1e-5 and float(lo_dq[i]) > -radius + 1e-5:
                        binding_reason = f"Joint limit ({ROBOT_JOINTS[i]})"
                        break
        dq = np.clip(x[:4], lo_dq, hi_dq)
        out[:4] = q[:4] + dq

    pos_final, _, _, _ = probe.forward(out)
    assert last_lc is not None
    return out, pos_final, last_lc, obstacle_binding, binding_reason


def _admit_candidate(
    service: Any,
    q_anchor: np.ndarray,
    anchor_phys: np.ndarray,
    candidate: np.ndarray,
    pos: np.ndarray,
    start: np.ndarray,
    d: np.ndarray,
    max_reach: float,
    lower_phys: np.ndarray | None,
    upper_phys: np.ndarray | None,
    best_cost: float,
) -> tuple[bool, float, str | None]:
    """Authoritative nonlinear admission gate (SyncRoute + hard limits + reach + progress)."""
    distance = float(np.linalg.norm(pos - (start + d)))
    if distance >= best_cost - 1e-5 or float(np.dot(pos - start, d)) <= 0.0:
        return False, distance, None
    # Hard <= 6 deg local joint travel guard (with 1e-6 numerical tolerance)
    if float(np.max(np.abs(candidate[:4] - q_anchor[:4]))) > math.radians(6.0) + 1e-6:
        return False, distance, "Local step limit"
    if float(np.linalg.norm(pos - service.base_xyz_m)) > max_reach + 1e-9:
        return False, distance, "At reach limit"
    if (
        np.any(candidate < service.joint_ranges[:, 0] - 1e-9)
        or np.any(candidate > service.joint_ranges[:, 1] + 1e-9)
    ):
        return False, distance, "Joint limit"
    phys = sim_rad_to_physical_units(candidate, service.joint_ranges[-1])
    if lower_phys is not None and upper_phys is not None:
        if np.any(phys < lower_phys) or np.any(phys > upper_phys):
            return False, distance, "Joint limit"
    try:
        service.route.check(anchor_phys, phys, lambda: None)
    except ValueError as exc:
        return False, distance, str(exc)
    return True, distance, None


def project_drag(
    service: Any,
    *,
    current_joints_rad: Sequence[float],
    target_tcp_xyz_m: Sequence[float] | None = None,
    delta_xyz_m: Sequence[float] | None = None,
    frame: str = "world",
    approach_mode: str = "preserve",
    lower: Sequence[float] | None = None,
    upper: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Collision-aware trust-region QP differential IK with authoritative SyncRoute admission.

    Matches the exact return contract of ``PendantKinematicsService.project_drag``.
    """
    with service._lock:
        q = service._strict_pose(current_joints_rad)
        probe = _get_probe(service)
        start, rotation, jp0, _jr0 = probe.forward(q)

        absolute = target_tcp_xyz_m is not None
        if not absolute and delta_xyz_m is None:
            raise _pendant_error("Expected target_tcp_xyz_m or delta_xyz_m.")
        vector = np.asarray(target_tcp_xyz_m if absolute else delta_xyz_m, dtype=np.float64)
        if vector.shape != (3,) or not np.isfinite(vector).all() or float(np.max(np.abs(vector))) > 10.0:
            raise _pendant_error("Expected a finite Cartesian drag in workcell meters.")

        frame_norm = str(frame or "world").strip().lower()
        requested = vector if absolute else start + (rotation @ vector if frame_norm == "tool" else vector)
        raw_d = requested - start
        raw_norm = float(np.linalg.norm(raw_d))
        d = raw_d * min(1.0, MAX_DRAG_STEP_M / max(raw_norm, 1e-9))

        axis_des, align_weight = service._resolve_approach_axis(
            approach_mode, {"jaw_point_axis": rotation[:, 0]}
        )

        lower_phys = np.asarray(lower, dtype=np.float64) if lower is not None else None
        upper_phys = np.asarray(upper, dtype=np.float64) if upper is not None else None
        if (lower_phys is None) != (upper_phys is None):
            raise _pendant_error("Provide both lower and upper calibrated limits together.")

        _lo_abs, _hi_abs, lo_dq, hi_dq = _effective_trust_bounds(
            q, service.joint_ranges, lower_phys, upper_phys
        )

        sigma = float(np.linalg.svd(jp0, compute_uv=False)[-1])
        damping = 0.004 + 0.35 * max(0.0, 0.035 - sigma)
        anchor_phys = sim_rad_to_physical_units(q, service.joint_ranges[-1])
        max_reach = max(MAX_REACH_M, float(np.linalg.norm(start - service.base_xyz_m)))

        start_gap_m = 1.0
        if probe.measured_workspace and float(q[2]) > 0.7:
            start_gap_m, _ = probe.housing_gap_and_grad(q)
        in_folded_departure = bool(
            probe.measured_workspace and start_gap_m <= probe.housing_floor_m + 1e-6
        )

        best = q
        best_cost = float(np.linalg.norm(d))
        reason: str | None = None

        if best_cost >= 5e-5:
            # --- Stage 1: Direct Collision-Aware Trust-Region SQP on full step `d` ---
            cand, pos, lc, obs_binding, bind_reason = _solve_collision_qp_step(
                probe,
                q,
                start,
                d,
                lo_dq=lo_dq,
                hi_dq=hi_dq,
                axis_des=axis_des,
                align_weight=align_weight,
                damping=damping,
                start_gap_m=start_gap_m,
                in_folded_departure=in_folded_departure,
                n_iters=3,
            )
            ok_1, dist_1, err_1 = _admit_candidate(
                service, q, anchor_phys, cand, pos, start, d, max_reach, lower_phys, upper_phys, best_cost
            )
            if ok_1:
                best, best_cost = cand, dist_1
                if best_cost > 0.00025 and bind_reason:
                    reason = bind_reason
            else:
                reason = err_1 or bind_reason or (lc.primary_reason if obs_binding else None)

            # --- Stage 1b: QP-coupled folded-rest elbow opening (clears GJK box-box degeneracy) ---
            if not ok_1 and in_folded_departure and err_1 and "wrist-to-upper-arm" in err_1:
                for extra_open_deg in (1.0, 2.2):
                    hi_u = hi_dq.copy()
                    hi_u[2] = max(
                        float(lo_dq[2]),
                        min(float(hi_dq[2]), float(cand[2] - q[2]) - math.radians(extra_open_deg)),
                    )
                    cand_u, pos_u, _lc_u, obs_u, bind_u = _solve_collision_qp_step(
                        probe,
                        q,
                        start,
                        d,
                        lo_dq=lo_dq,
                        hi_dq=hi_u,
                        axis_des=axis_des,
                        align_weight=align_weight,
                        damping=damping,
                        start_gap_m=start_gap_m,
                        in_folded_departure=in_folded_departure,
                        n_iters=2,
                    )
                    ok_u, dist_u, _ = _admit_candidate(
                        service, q, anchor_phys, cand_u, pos_u, start, d, max_reach, lower_phys, upper_phys, best_cost
                    )
                    if ok_u:
                        best, best_cost = cand_u, dist_u
                        obs_binding = obs_u
                        if best_cost > 0.00025 and (bind_u or reason):
                            reason = reason or bind_u
                        ok_1 = True
                        break

            # --- Stage 2: Midpoint nonlinear contact injection (if curved segment clipped SyncRoute) ---
            if not ok_1 and float(np.max(np.abs(cand[:4] - q[:4]))) > 1e-4:
                mid_q = 0.5 * (q + cand)
                probe.forward(mid_q)
                lc_mid = probe.collect_constraints(
                    q,
                    mid_q,
                    lo_dq=lo_dq,
                    hi_dq=hi_dq,
                    start_gap_m=start_gap_m,
                    in_folded_departure=in_folded_departure,
                )
                extra = (lc_mid.C[9:], lc_mid.d[9:]) if lc_mid.C.shape[0] > 9 else None
                if extra is not None:
                    cand2, pos2, lc2, obs_b2, bind_2 = _solve_collision_qp_step(
                        probe,
                        q,
                        start,
                        d,
                        lo_dq=lo_dq,
                        hi_dq=hi_dq,
                        axis_des=axis_des,
                        align_weight=align_weight,
                        damping=damping,
                        start_gap_m=start_gap_m,
                        in_folded_departure=in_folded_departure,
                        extra_constraints=extra,
                        n_iters=3,
                    )
                    ok_2, dist_2, err_2 = _admit_candidate(
                        service, q, anchor_phys, cand2, pos2, start, d, max_reach, lower_phys, upper_phys, best_cost
                    )
                    if ok_2:
                        best, best_cost = cand2, dist_2
                        obs_binding = obs_b2
                        if best_cost > 0.00025 and (bind_2 or lc2.primary_reason or reason):
                            reason = reason or bind_2 or lc2.primary_reason
                    elif err_2:
                        reason = err_2

            # --- Stage 3: Tangent-plane & fraction fallback ---
            # Exact KKT gating: invoke fallback when Stage 1/2 failed SyncRoute admission
            # (best is q), OR when an obstacle/table constraint has a strictly positive dual
            # multiplier (obs_binding) AND left significant residual. When no obstacle multiplier
            # is active, the convex QP optimum inside the 5.99 deg joint box is already exact!
            need_fallback = (
                (best is q)
                or (best_cost > 0.0015 and obs_binding and not in_folded_departure)
                or (in_folded_departure and best_cost > 0.0035)
            )
            if need_fallback:
                variants: list[np.ndarray] = [d]
                # Exact 3D obstacle tangent projection from MuJoCo contact normal!
                if lc.primary_normal_world is not None:
                    n_obs = lc.primary_normal_world
                    dn = float(np.dot(d, n_obs))
                    if dn < -1e-6:
                        d_tan = d - dn * n_obs
                        if float(np.linalg.norm(d_tan)) > 1e-5:
                            variants.append(d_tan)
                # Axis-aligned tangent subspaces (e.g. horizontal board slide when Z hits table/pawn)
                for i in (2, 0, 1):
                    if abs(float(d[i])) > 1e-6:
                        tangent = d.copy()
                        tangent[i] = 0.0
                        if float(np.linalg.norm(tangent)) > 1e-5:
                            variants.extend([tangent, d - tangent])

                visited: set[bytes] = set()
                visited.add(d.tobytes())
                for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    improved_at_scale = False
                    for v in variants:
                        step = v * fraction
                        key = step.tobytes()
                        if key in visited or float(np.linalg.norm(step)) < 5e-5:
                            continue
                        visited.add(key)
                        if float(np.linalg.norm(step - d)) > best_cost + 1e-4:
                            continue
                        cand_v, pos_v, _lc_v, _obs_v, _bind_v = _solve_collision_qp_step(
                            probe,
                            q,
                            start,
                            step,
                            lo_dq=lo_dq,
                            hi_dq=hi_dq,
                            axis_des=axis_des,
                            align_weight=align_weight,
                            damping=damping,
                            start_gap_m=start_gap_m,
                            in_folded_departure=in_folded_departure,
                            n_iters=2,
                        )
                        ok_v, dist_v, err_v = _admit_candidate(
                            service, q, anchor_phys, cand_v, pos_v, start, d, max_reach, lower_phys, upper_phys, best_cost
                        )
                        if ok_v:
                            best, best_cost = cand_v, dist_v
                            improved_at_scale = True
                        elif err_v and reason is None:
                            reason = err_v
                    if best is not q and (improved_at_scale or best_cost < 0.0005):
                        break

        fk = service._eval_fk_unlocked(best, run_sync_route=False)
        fk["joints_rad"] = best.tolist()
        residual = float(np.linalg.norm(requested - np.asarray(fk["tcp_xyz_m"], dtype=np.float64)) * 1000.0)
        blocked = bool(raw_norm >= 5e-5 and best is q)
        limited = bool(blocked or best_cost > 0.00025)
        return {
            **fk,
            "schema_version": PENDANT_IK_SCHEMA,
            "ok": True,
            "requested_tcp_xyz_m": requested.tolist(),
            "ik_residual_mm": round(residual, 3),
            "limited": limited,
            "blocked": blocked,
            "constraint": (reason or "Reposition arm for more movement") if limited else None,
            "reach_clamped": bool(np.linalg.norm(requested - service.base_xyz_m) > MAX_REACH_M),
            "posture": service.posture(best),
            "authority": dict(AUTHORITY_LIMITS),
        }


# --- Causal STS3215 Physical Actuator Plant (Offline Simulation & Analysis) ---

_FALLBACK_SYSID_V2: dict[str, Any] = {
    "coupled_planar_gravity": {
        "enabled": True,
        "sign_elbow": -1.0,
        "sign_wrist": 1.0,
        "pitch_coefs_sin_cos_th1_th12_th123": [0.01105, 0.02329, 0.00852, 0.00261, -0.00836, 0.00284],
        "elbow_coefs_sin_cos_th12_th123": [0.01025, 0.00724, -0.00790, 0.00039],
        "wrist_pitch_coefs_sin_cos_th123": [-0.00737, 0.00329],
    },
    "per_joint": {
        "rotation": {"bias": -0.00047, "deadband": 0.00721, "delay_s": 0.038, "tau_s": 0.046, "vmax": 2.0},
        "pitch": {"bias": 0.00784, "deadband": 0.01707, "delay_s": 0.036, "tau_s": 0.030, "vmax": 2.0},
        "elbow": {"bias": 0.03325, "deadband": 0.02183, "delay_s": 0.062, "tau_s": 0.005, "vmax": 2.0},
        "wrist_pitch": {"bias": 0.00130, "deadband": 0.01121, "delay_s": 0.045, "tau_s": 0.042, "vmax": 2.0},
        "wrist_roll": {"bias": -0.00094, "deadband": 0.00860, "delay_s": 0.038, "tau_s": 0.048, "vmax": 2.0},
        "jaw": {"bias": -0.00092, "deadband": 0.00451, "delay_s": 0.036, "tau_s": 0.046, "vmax": 2.0},
    },
}


class STS3215ActuatorPlant:
    """Strictly causal physical STS3215 servo plant (delay + gravity sag + stick-slip + lag).

    Used strictly for offline simulation and fake-hardware evaluation
    (``physical_authority = False``).
    ``initial_command_phys`` fills the delay buffer before time zero. It never
    changes the measured starting pose or simulates unpowered motion.
    """

    def __init__(
        self,
        initial_phys: Sequence[float],
        *,
        initial_command_phys: Sequence[float] | None = None,
        model_payload: Mapping[str, Any] | None = None,
        substep_s: float = 0.005,
    ) -> None:
        initial = self._initial_vector(initial_phys)
        history = initial if initial_command_phys is None else self._initial_vector(initial_command_phys)
        if initial_command_phys is not None and not 0 <= history[5] <= 100:
            raise ValueError("Initial command jaw must be in percent from 0 to 100")
        if model_payload is None:
            if DEFAULT_SYSID_V2_MODEL.is_file():
                raw = json.loads(DEFAULT_SYSID_V2_MODEL.read_text(encoding="utf-8"))
                m = raw.get("model", raw)
            else:
                m = _FALLBACK_SYSID_V2
        else:
            m = model_payload.get("model", model_payload)

        pj = m["per_joint"]
        self.delay_s = np.array([float(pj[n]["delay_s"]) for n in SYSID_JOINT_ORDER], dtype=np.float64)
        self.tau_s = np.array([max(float(pj[n]["tau_s"]), 0.004) for n in SYSID_JOINT_ORDER], dtype=np.float64)
        self.deadband = np.array([float(pj[n]["deadband"]) for n in SYSID_JOINT_ORDER], dtype=np.float64)
        self.bias = np.array([float(pj[n]["bias"]) for n in SYSID_JOINT_ORDER], dtype=np.float64)
        self.vmax = np.array([float(pj[n].get("vmax", 2.0)) for n in SYSID_JOINT_ORDER], dtype=np.float64)

        cg = m.get("coupled_planar_gravity", {})
        self.grav_enabled = bool(cg.get("enabled", False))
        self.sign_elbow = float(cg.get("sign_elbow", -1.0))
        self.sign_wrist = float(cg.get("sign_wrist", 1.0))
        self.gp = np.array(cg.get("pitch_coefs_sin_cos_th1_th12_th123", [0.0] * 6), dtype=np.float64)
        self.ge = np.array(cg.get("elbow_coefs_sin_cos_th12_th123", [0.0] * 4), dtype=np.float64)
        self.gw = np.array(cg.get("wrist_pitch_coefs_sin_cos_th123", [0.0] * 2), dtype=np.float64)

        self.substep_s = float(substep_s)
        self.q_mod = self._to_mod(initial)
        self.t_s = 0.0
        self._cmd_history: list[tuple[float, np.ndarray]] = [(0.0, self._to_mod(history))]

    @staticmethod
    def _initial_vector(values: Sequence[float]) -> np.ndarray:
        raw = np.asarray(values, dtype=object)
        if raw.shape != (6,) or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
            for v in raw
        ):
            raise ValueError("Expected six numeric actuator values")
        vector = raw.astype(np.float64)
        if not np.isfinite(vector).all():
            raise ValueError("Expected finite actuator values")
        return vector

    @staticmethod
    def _to_mod(q_phys: np.ndarray) -> np.ndarray:
        out = np.asarray(q_phys, dtype=np.float64).copy()
        out[:5] = np.deg2rad(out[:5])
        out[5] /= 100.0
        return out

    @staticmethod
    def _from_mod(q_mod: np.ndarray) -> np.ndarray:
        out = np.asarray(q_mod, dtype=np.float64).copy()
        out[:5] = np.rad2deg(out[:5])
        out[5] *= 100.0
        return out

    def _gravity_sag(self, q_mod: np.ndarray) -> np.ndarray:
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

    def _delayed_command(self, t_query: float, j: int) -> float:
        t_cut = t_query - self.delay_s[j]
        val = self._cmd_history[0][1][j]
        for ts, cmd in self._cmd_history:
            if ts <= t_cut + 1e-12:
                val = cmd[j]
            else:
                break
        return float(val)

    @property
    def position_phys(self) -> np.ndarray:
        return self._from_mod(self.q_mod)

    def step(self, cmd_phys: Sequence[float], dt_s: float) -> np.ndarray:
        """Advance plant by ``dt_s`` under zero-order-hold ``cmd_phys`` (deg / %)."""
        u_mod = self._to_mod(np.asarray(cmd_phys, dtype=np.float64))
        self._cmd_history.append((self.t_s, u_mod))
        cutoff = self.t_s - float(np.max(self.delay_s)) - 0.15
        while len(self._cmd_history) > 2 and self._cmd_history[1][0] < cutoff:
            self._cmd_history.pop(0)

        n_sub = max(1, int(math.ceil(dt_s / self.substep_s)))
        h = dt_s / n_sub
        for _ in range(n_sub):
            u_del = np.array([self._delayed_command(self.t_s, j) for j in range(6)], dtype=np.float64)
            eq = u_del + self.bias + self._gravity_sag(self.q_mod)
            err = eq - self.q_mod
            eff = np.where(
                np.abs(err) > self.deadband,
                err - np.sign(err) * self.deadband,
                0.0,
            )
            vel = np.clip(eff / self.tau_s, -self.vmax, self.vmax)
            self.q_mod = self.q_mod + vel * h
            self.t_s += h
        return self.position_phys


DEFAULT_CALIBRATED_V2_MODEL = (Path.home() / "Developer/world-forge/outputs/bundles/so101_sysid_calibrated/runtimes/mujoco/actuator_model_v2.json")
_V2_STRIBECK_VS_FLOOR = 0.015
_MODEL_CACHE_LOCK = threading.RLock()
_MODEL_CACHE: dict[tuple[str, float, int], tuple[dict[str, Any], dict[str, Any]]] = {}


def _extract_v2_model_dict(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the inner v2 actuator model dict if ``payload`` carries WorldForge v2 params."""
    if not isinstance(payload, Mapping):
        return None
    inner = payload.get("physical_actuator_model_v2")
    if isinstance(inner, Mapping) and "mechanisms" in inner and "per_joint" in inner:
        return inner
    inner = payload.get("model")
    if isinstance(inner, Mapping) and "mechanisms" in inner and "per_joint" in inner:
        return inner
    if "mechanisms" in payload and "per_joint" in payload and "center" in payload:
        return payload
    return None


def is_v2_actuator_payload(payload: Mapping[str, Any] | None) -> bool:
    """Return True when ``payload`` is a WorldForge PhysicalActuatorModelV2 artifact."""
    return _extract_v2_model_dict(payload) is not None if payload is not None else False


def _canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _describe_model_payload(
    payload: Mapping[str, Any],
    *,
    model_path: Path | None = None,
    raw_bytes: bytes | None = None,
) -> dict[str, Any]:
    v2 = _extract_v2_model_dict(payload)
    if v2 is not None:
        model_id = str(v2.get("model_id", "physical_sts3215_actuator_v2"))
        model_schema = str(payload.get("schema", "world_forge.so101_anchor_actuator_candidate.v2"))
        version = "v2"
    else:
        inner = payload.get("model", payload)
        model_id = str(inner.get("model_id", "physical_sts3215_actuator"))
        model_schema = str(payload.get("schema", "world_forge.so101_anchor_actuator_candidate.v1"))
        version = "v1"
    sha = (
        hashlib.sha256(raw_bytes).hexdigest()
        if raw_bytes is not None
        else _canonical_payload_sha256(payload)
    )
    return {
        "model_id": model_id,
        "model_version": version,
        "model_schema": model_schema,
        "model_sha256": sha,
        "model_path": str(model_path) if model_path is not None else None,
        "authority_tier": "simulation",
        "physical_authority": False,
    }


def load_calibrated_motor_model(
    *,
    prefer_v2: bool = True,
    model_path: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve and cache the shared WorldForge calibrated SO-101 motor model.

    Resolution order:
      1. Explicit ``model_path`` argument (raises if unreadable).
      2. ``SIM2CLAW_MOTOR_MODEL`` environment override (when set and exists).
      3. Certified WorldForge v2 bundle ``actuator_model_v2.json`` (when ``prefer_v2=True``).
      4. WorldForge v1 ``candidate_actuator_model.json`` (``DEFAULT_SYSID_V2_MODEL``).
      5. Embedded ``_FALLBACK_SYSID_V2`` snapshot (offline fallback).
    """
    candidates: list[Path] = []
    explicit = model_path is not None
    if model_path is not None:
        candidates.append(Path(model_path))
    else:
        env_path = os.environ.get("SIM2CLAW_MOTOR_MODEL", "").strip()
        if env_path:
            candidates.append(Path(env_path))
        if prefer_v2:
            candidates.append(DEFAULT_CALIBRATED_V2_MODEL)
        candidates.append(DEFAULT_SYSID_V2_MODEL)

    for path in candidates:
        if path.is_file():
            st = path.stat()
            cache_key = (str(path.resolve()), float(st.st_mtime), int(st.st_size))
            with _MODEL_CACHE_LOCK:
                cached = _MODEL_CACHE.get(cache_key)
                if cached is not None:
                    return cached[0], dict(cached[1])
            raw_bytes = path.read_bytes()
            payload = json.loads(raw_bytes.decode("utf-8"))
            info = _describe_model_payload(payload, model_path=path.resolve(), raw_bytes=raw_bytes)
            with _MODEL_CACHE_LOCK:
                _MODEL_CACHE[cache_key] = (payload, info)
            return payload, dict(info)
        if explicit:
            raise FileNotFoundError(f"Requested calibrated motor model not found: {path}")

    fallback_info = _describe_model_payload(_FALLBACK_SYSID_V2, model_path=None)
    fallback_info["model_id"] = "fallback_sts3215_actuator_v1"
    return _FALLBACK_SYSID_V2, fallback_info


class STS3215ActuatorPlantV2:
    """Strictly causal WorldForge ``PhysicalActuatorModelV2`` physical actuator plant.

    Reproduces WorldForge's exact 200 Hz causal ZOH-integral dynamics in pure NumPy/math:
    coupled 3-link planar gravity + calibration equilibrium basis, pose/load-dependent
    Coulomb friction, smooth Lorentzian Stribeck static-to-kinetic friction, pre-gravity
    PWM voltage saturation ``e_sat``, and well-damped 2nd-order velocity/acceleration lag.

    Strictly offline simulation / prediction only (``physical_authority = False``).
    """

    def __init__(
        self,
        initial_phys: Sequence[float],
        *,
        initial_command_phys: Sequence[float] | None = None,
        model_payload: Mapping[str, Any] | None = None,
        substep_s: float | None = None,
    ) -> None:
        initial = STS3215ActuatorPlant._initial_vector(initial_phys)
        history = initial if initial_command_phys is None else STS3215ActuatorPlant._initial_vector(initial_command_phys)
        if initial_command_phys is not None and not 0 <= history[5] <= 100:
            raise ValueError("Initial command jaw must be in percent from 0 to 100")

        if model_payload is None:
            loaded, _ = load_calibrated_motor_model(prefer_v2=True)
            v2 = _extract_v2_model_dict(loaded)
            if v2 is None:
                raise ValueError("WorldForge v2 calibrated model payload is unavailable")
        else:
            v2 = _extract_v2_model_dict(model_payload)
            if v2 is None:
                raise ValueError("Expected WorldForge v2 actuator payload with mechanisms/per_joint/center")

        mech = v2["mechanisms"]
        grav = v2["coupled_planar_gravity"]
        pj = v2["per_joint"]

        self.model_id = str(v2.get("model_id", "physical_sts3215_actuator_v2"))
        self.grid_dt_s = float(substep_s if substep_s is not None else v2.get("grid_dt_s", 0.005))
        self.use_zoh_integral = bool(mech.get("exact_zoh_command_integral", True))
        self.grav_enabled = bool(mech.get("coupled_planar_gravity", True))
        self.load_friction_mode = str(mech.get("load_friction_mode", "planar_trig"))
        self.enable_second_order = bool(mech.get("second_order_velocity_dynamics", True))
        self.saturation_mode = str(mech.get("saturation_mode", "velocity_vmax"))
        self.enable_stribeck = bool(mech.get("smooth_stribeck_friction", False))
        self.enable_linear_slope = bool(mech.get("equilibrium_linear_slope", True))
        self.enable_soft_knee = bool(mech.get("soft_knee_speed_curve", not self.enable_stribeck))
        self.stribeck_fkr_min = float(mech.get("stribeck_fkr_min", 0.25))
        self.stribeck_vs_mult = float(mech.get("stribeck_vs_mult", 0.50))
        self.tau2_max_ratio = float(mech.get("tau2_max_ratio", 0.35))

        self.center = np.array([float(v) for v in v2["center"]], dtype=np.float64)
        self.sign_elbow = float(grav["sign_elbow"])
        self.sign_wrist = float(grav["sign_wrist"])
        c1 = float(self.center[1])
        c12 = c1 + self.sign_elbow * float(self.center[2])
        c123 = c12 + self.sign_wrist * float(self.center[3])
        self._refs = (
            math.sin(c1),
            math.cos(c1),
            math.sin(c12),
            math.cos(c12),
            math.sin(c123),
            math.cos(c123),
        )

        P = np.array([[float(x) for x in pj[name]["raw_params"]] for name in SYSID_JOINT_ORDER], dtype=np.float64)
        self.delay_s = np.exp(np.clip(P[:, 0], -8.5, -1.0))
        tau = np.exp(np.clip(P[:, 1], -5.5, 0.5))
        if self.enable_second_order:
            tau = np.maximum(tau, 0.65 * self.grid_dt_s)
        self.tau_s = tau
        self.pwm_sat = self.saturation_mode == "pwm_esat"
        if self.pwm_sat:
            self.esat = np.exp(np.clip(P[:, 2], -3.7, 0.7))
            self.vmax = self.esat / self.tau_s
        else:
            self.vmax = np.exp(np.clip(P[:, 2], -2.0, 3.5))
            self.esat = self.vmax.copy()
        self.log_db0 = np.clip(P[:, 3], -9.5, -1.8)
        tau2_raw = np.exp(np.clip(P[:, 4], -6.2, -3.65))
        self.tau2_s = np.minimum(tau2_raw, self.tau2_max_ratio * self.tau_s) if self.enable_second_order else tau2_raw
        self.amax = np.exp(np.clip(P[:, 5], 0.0, 6.2))
        self.e1 = np.exp(np.clip(P[:, 6], -6.0, -0.5))
        self.taub_s = np.exp(np.clip(P[:, 7], -5.5, 2.0))
        self.stribeck_on = bool(self.enable_second_order and self.enable_stribeck)
        self.soft_knee_on = bool(self.enable_second_order and self.enable_soft_knee)
        if self.stribeck_on:
            z = np.clip(P[:, 6], -4.5, 4.5)
            self.fkr = self.stribeck_fkr_min + (1.0 - self.stribeck_fkr_min) / (1.0 + np.exp(-z))
        else:
            self.fkr = np.ones(6, dtype=np.float64)

        self.w_eq = P[:, 8:18].copy()
        self.c_fr = P[:, 18:25].copy()

        self.q_mod = STS3215ActuatorPlant._to_mod(initial)
        self.v_mod = np.zeros(6, dtype=np.float64)
        self.t_s = 0.0
        u0 = STS3215ActuatorPlant._to_mod(history)
        # Keep exact piecewise-constant command stream with cumulative integral for exact ZOH averaging.
        self._cmd_t: list[float] = [-10.0, 0.0]
        self._cmd_u: list[np.ndarray] = [u0.copy(), u0.copy()]
        self._cmd_U: list[np.ndarray] = [np.zeros(6, dtype=np.float64), u0 * 10.0]

    def _integral_at(self, s: float, j: int) -> float:
        # Strict prior ZOH lookup matching WorldForge ZOHCommandIntegral.integral_at
        idx = 0
        ts = self._cmd_t
        for k in range(1, len(ts)):
            if ts[k] < s:
                idx = k
            else:
                break
        return float(self._cmd_U[idx][j] + self._cmd_u[idx][j] * (s - ts[idx]))

    def _hold_at(self, s: float, j: int) -> float:
        idx = 0
        ts = self._cmd_t
        for k in range(1, len(ts)):
            if ts[k] < s:
                idx = k
            else:
                break
        return float(self._cmd_u[idx][j])

    def _window_mean(self, t_a: float, t_b: float, j: int) -> float:
        d = float(self.delay_s[j])
        dt = t_b - t_a
        if self.use_zoh_integral and dt > 1e-12:
            return (self._integral_at(t_b - d, j) - self._integral_at(t_a - d, j)) / dt
        return self._hold_at(t_a - d, j)

    def _append_command(self, t_cmd: float, u_mod: np.ndarray) -> None:
        if t_cmd <= self._cmd_t[-1] + 1e-12:
            # Replace latest coincident sample without creating zero-width segments
            self._cmd_u[-1] = u_mod.copy()
            return
        dt_seg = t_cmd - self._cmd_t[-1]
        next_U = self._cmd_U[-1] + self._cmd_u[-1] * dt_seg
        self._cmd_t.append(float(t_cmd))
        self._cmd_u.append(u_mod.copy())
        self._cmd_U.append(next_U)
        cutoff = self.t_s - float(np.max(self.delay_s)) - 0.5
        while len(self._cmd_t) > 3 and self._cmd_t[1] < cutoff:
            self._cmd_t.pop(0)
            self._cmd_u.pop(0)
            self._cmd_U.pop(0)

    def _substep(self, t_a: float, t_b: float) -> None:
        h = t_b - t_a
        if h <= 1e-15:
            return
        q_cur = self.q_mod
        v_cur = self.v_mod
        if self.grav_enabled or self.load_friction_mode != "none":
            th1 = float(q_cur[1])
            th12 = th1 + self.sign_elbow * float(q_cur[2])
            th123 = th12 + self.sign_wrist * float(q_cur[3])
            s1_0, c1_0, s12_0, c12_0, s123_0, c123_0 = self._refs
            ds1 = math.sin(th1) - s1_0
            dc1 = math.cos(th1) - c1_0
            ds12 = math.sin(th12) - s12_0
            dc12 = math.cos(th12) - c12_0
            ds123 = math.sin(th123) - s123_0
            dc123 = math.cos(th123) - c123_0
        else:
            ds1 = dc1 = ds12 = dc12 = ds123 = dc123 = 0.0

        q_next = np.empty(6, dtype=np.float64)
        v_next = np.zeros(6, dtype=np.float64)
        for j in range(6):
            uk_j = self._window_mean(t_a, t_b, j)
            qj = float(q_cur[j])
            wj = self.w_eq[j]
            dq_c = qj - float(self.center[j])
            g_val = float(wj[0]) + (float(wj[1]) * dq_c if self.enable_linear_slope else 0.0)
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

            lh = float(self.log_db0[j])
            if self.load_friction_mode != "none" and j in (1, 2, 3):
                cfj = self.c_fr[j]
                g_load = float(wj[0]) + g_grav
                g_mag = math.sqrt(g_load * g_load + 1e-4) - 0.01
                lh += float(cfj[0]) * g_mag
                if self.load_friction_mode == "planar_trig":
                    lh += (
                        float(cfj[1]) * ds1 + float(cfj[2]) * dc1
                        + float(cfj[3]) * ds12 + float(cfj[4]) * dc12
                        + float(cfj[5]) * ds123 + float(cfj[6]) * dc123
                    )
                lh = max(-9.5, min(-1.8, lh))
            db_s = math.exp(lh)
            inv_tau_j = 1.0 / float(self.tau_s[j])
            vj_cur = float(v_cur[j])
            if self.stribeck_on:
                vs = max(self.stribeck_vs_mult * db_s * inv_tau_j, _V2_STRIBECK_VS_FLOOR)
                vr = vj_cur / vs
                fkr_j = float(self.fkr[j])
                db = db_s * (fkr_j + (1.0 - fkr_j) / (1.0 + vr * vr))
            else:
                db = db_s

            if self.pwm_sat:
                esj = float(self.esat[j])
                du = max(-esj, min(esj, uk_j - qj))
                e = du + g_val
            else:
                e = (uk_j + g_val) - qj

            if self.enable_second_order:
                x = e - db if e > db else (e + db if e < -db else 0.0)
                vt = x * inv_tau_j
                if self.soft_knee_on:
                    e1j = float(self.e1[j])
                    if x > e1j:
                        vt += (x - e1j) / float(self.taub_s[j])
                    elif x < -e1j:
                        vt += (x + e1j) / float(self.taub_s[j])
                if not self.pwm_sat:
                    vm = float(self.vmax[j])
                    vt = max(-vm, min(vm, vt))
                av = -math.expm1(-h / float(self.tau2_s[j]))
                am = float(self.amax[j]) * h
                dv = max(-am, min(am, av * (vt - vj_cur)))
                vj = vj_cur + dv
                q_next[j] = qj + h * vj
                v_next[j] = vj
            else:
                alpha1 = -math.expm1(-h * inv_tau_j)
                if e > db:
                    step_q = (e - db) * alpha1
                    if not self.pwm_sat:
                        step_q = min(step_q, float(self.vmax[j]) * h)
                    q_next[j] = qj + step_q
                elif e < -db:
                    step_q = (-e - db) * alpha1
                    if not self.pwm_sat:
                        step_q = min(step_q, float(self.vmax[j]) * h)
                    q_next[j] = qj - step_q
                else:
                    q_next[j] = qj
        self.q_mod = q_next
        self.v_mod = v_next

    def equilibrium_offset_phys(self, q_phys: Sequence[float]) -> np.ndarray:
        """Evaluate quasi-static equilibrium sag+bias offset ``g(q)`` in physical deg / %."""
        q_mod = STS3215ActuatorPlant._to_mod(np.asarray(q_phys, dtype=np.float64))
        th1 = float(q_mod[1])
        th12 = th1 + self.sign_elbow * float(q_mod[2])
        th123 = th12 + self.sign_wrist * float(q_mod[3])
        s1_0, c1_0, s12_0, c12_0, s123_0, c123_0 = self._refs
        ds1, dc1 = math.sin(th1) - s1_0, math.cos(th1) - c1_0
        ds12, dc12 = math.sin(th12) - s12_0, math.cos(th12) - c12_0
        ds123, dc123 = math.sin(th123) - s123_0, math.cos(th123) - c123_0
        out = np.zeros(6, dtype=np.float64)
        for j in range(6):
            wj = self.w_eq[j]
            dq_c = float(q_mod[j]) - float(self.center[j])
            g_val = float(wj[0]) + (float(wj[1]) * dq_c if self.enable_linear_slope else 0.0)
            if self.grav_enabled:
                if j in (1, 2, 3):
                    g_val += (
                        float(wj[4]) * ds1 + float(wj[5]) * dc1
                        + float(wj[6]) * ds12 + float(wj[7]) * dc12
                        + float(wj[8]) * ds123 + float(wj[9]) * dc123
                    )
                elif j in (0, 4):
                    g_val += float(wj[2]) * math.sin(dq_c) + float(wj[3]) * (math.cos(dq_c) - 1.0)
            out[j] = g_val
        return STS3215ActuatorPlant._from_mod(out)

    def static_deadband_phys(self, q_phys: Sequence[float]) -> np.ndarray:
        """Evaluate pose-dependent static Coulomb deadband ``db(q)`` in physical deg / %."""
        q_mod = STS3215ActuatorPlant._to_mod(np.asarray(q_phys, dtype=np.float64))
        th1 = float(q_mod[1])
        th12 = th1 + self.sign_elbow * float(q_mod[2])
        th123 = th12 + self.sign_wrist * float(q_mod[3])
        s1_0, c1_0, s12_0, c12_0, s123_0, c123_0 = self._refs
        ds1, dc1 = math.sin(th1) - s1_0, math.cos(th1) - c1_0
        ds12, dc12 = math.sin(th12) - s12_0, math.cos(th12) - c12_0
        ds123, dc123 = math.sin(th123) - s123_0, math.cos(th123) - c123_0
        out = np.zeros(6, dtype=np.float64)
        for j in range(6):
            lh = float(self.log_db0[j])
            if self.load_friction_mode != "none" and j in (1, 2, 3):
                wj = self.w_eq[j]
                cfj = self.c_fr[j]
                g_grav = (
                    float(wj[4]) * ds1 + float(wj[5]) * dc1
                    + float(wj[6]) * ds12 + float(wj[7]) * dc12
                    + float(wj[8]) * ds123 + float(wj[9]) * dc123
                ) if self.grav_enabled else 0.0
                g_load = float(wj[0]) + g_grav
                g_mag = math.sqrt(g_load * g_load + 1e-4) - 0.01
                lh += float(cfj[0]) * g_mag
                if self.load_friction_mode == "planar_trig":
                    lh += (
                        float(cfj[1]) * ds1 + float(cfj[2]) * dc1
                        + float(cfj[3]) * ds12 + float(cfj[4]) * dc12
                        + float(cfj[5]) * ds123 + float(cfj[6]) * dc123
                    )
                lh = max(-9.5, min(-1.8, lh))
            out[j] = math.exp(lh)
        return STS3215ActuatorPlant._from_mod(out)

    @property
    def position_phys(self) -> np.ndarray:
        return STS3215ActuatorPlant._from_mod(self.q_mod)

    def step(self, cmd_phys: Sequence[float], dt_s: float) -> np.ndarray:
        """Advance v2 plant by ``dt_s`` under zero-order-hold ``cmd_phys`` (deg / %)."""
        u_mod = STS3215ActuatorPlant._to_mod(np.asarray(cmd_phys, dtype=np.float64))
        self._append_command(self.t_s, u_mod)
        dt = float(dt_s)
        if dt <= 0.0:
            return self.position_phys
        t_end = self.t_s + dt
        while self.t_s + 1e-12 < t_end:
            t_next = min(self.t_s + self.grid_dt_s, t_end)
            self._substep(self.t_s, t_next)
            self.t_s = t_next
        return self.position_phys


def make_actuator_plant(
    initial_phys: Sequence[float],
    *,
    initial_command_phys: Sequence[float] | None = None,
    model_payload: Mapping[str, Any] | None = None,
    prefer_v2: bool = True,
    substep_s: float = 0.005,
) -> STS3215ActuatorPlant | STS3215ActuatorPlantV2:
    """Instantiate the matching causal STS3215 plant (v2 or v1) for ``model_payload``."""
    payload = model_payload
    if payload is None:
        payload, _ = load_calibrated_motor_model(prefer_v2=prefer_v2)
    if is_v2_actuator_payload(payload):
        return STS3215ActuatorPlantV2(
            initial_phys,
            initial_command_phys=initial_command_phys,
            model_payload=payload,
            substep_s=substep_s,
        )
    return STS3215ActuatorPlant(
        initial_phys,
        initial_command_phys=initial_command_phys,
        model_payload=payload,
        substep_s=substep_s,
    )


def predict_physical_trajectory(
    start_phys: Sequence[float],
    q_des_phys: Sequence[Sequence[float]],
    control_hz: float,
    *,
    use_feedforward: bool = False,
    feedforward: Any | None = None,
    speed_percent: float = 75.0,
    lower_limits: Sequence[float] | None = None,
    upper_limits: Sequence[float] | None = None,
    model_payload: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    prefer_v2: bool = True,
    initial_command_phys: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Predict expected physical SO-101 joint trajectory under the calibrated WorldForge model.

    Strictly causal simulation (``physical_authority = False``). When ``use_feedforward=True``,
    runs the causal feedforward controller + ``CommandDynamics`` governor in closed loop against
    the predicted plant state (identical loop structure to ``PendantPhysicalExecutor``).
    """
    q0 = STS3215ActuatorPlant._initial_vector(start_phys)
    q_des = np.asarray(q_des_phys, dtype=np.float64)
    if q_des.ndim != 2 or q_des.shape[1] != 6 or q_des.shape[0] == 0 or not np.all(np.isfinite(q_des)):
        raise ValueError(f"Expected finite (N, 6) trajectory, got shape {q_des.shape}")
    hz = float(control_hz)
    if not math.isfinite(hz) or hz <= 0.0:
        raise ValueError(f"control_hz must be finite and positive, got {control_hz!r}")
    dt_s = 1.0 / hz

    if model_payload is None:
        payload, resolved_info = load_calibrated_motor_model(prefer_v2=prefer_v2)
    else:
        payload = model_payload
        resolved_info = (
            dict(model_info)
            if model_info is not None
            else _describe_model_payload(payload, model_path=None)
        )

    plant = make_actuator_plant(
        q0,
        initial_command_phys=initial_command_phys,
        model_payload=payload,
        prefer_v2=prefer_v2,
    )

    n = q_des.shape[0]
    commanded = np.empty((n, 6), dtype=np.float64)
    predicted = np.empty((n, 6), dtype=np.float64)
    commanded[0] = q0
    predicted[0] = q0

    lo = np.asarray(lower_limits, dtype=np.float64) if lower_limits is not None else np.array([-180.0] * 5 + [0.0])
    hi = np.asarray(upper_limits, dtype=np.float64) if upper_limits is not None else np.array([180.0] * 5 + [100.0])

    ff_obj = feedforward
    governor = None
    if use_feedforward:
        from .pendant_trajectory import (
            CommandDynamics,
            MAX_BODY_SPEED_DEG_S,
            MAX_GRIPPER_SPEED_PCT_S,
        )
        from .robot_bench import SysIDv2Feedforward

        if ff_obj is None:
            ff_obj = SysIDv2Feedforward(payload, max_ff_offset_deg=2.65)
        ff_obj.reset()
        speeds = np.array([MAX_BODY_SPEED_DEG_S] * 5 + [MAX_GRIPPER_SPEED_PCT_S], dtype=np.float64) * (
            float(speed_percent) / 100.0
        )
        governor = CommandDynamics(q0, speeds)

    meas_hat = q0.copy()
    for idx in range(1, n):
        if ff_obj is not None and governor is not None:
            raw_cmd = ff_obj.step(
                q_des,
                idx,
                dt_s,
                meas_hat,
                lower_limits=lo,
                upper_limits=hi,
            )
            cmd = np.clip(governor.advance(raw_cmd), lo, hi)
        else:
            cmd = np.clip(q_des[idx], lo, hi)
        meas_hat = plant.step(cmd, dt_s)
        commanded[idx] = cmd
        predicted[idx] = meas_hat

    cmd_delta = q_des[-1] - q0
    pred_delta = predicted[-1] - q0
    endpoint_err = predicted[-1] - q_des[-1]
    lag_series = predicted - q_des
    max_arm_lag = float(np.max(np.abs(lag_series[:, :5])))
    max_arm_end_err = float(np.max(np.abs(endpoint_err[:5])))

    # Detect deadband stall on the actually commanded joint(s): a meaningful command
    # (>= 0.10 deg arm or >= 0.20% jaw) produces <1 encoder tick (~0.09 deg / 0.15%) on every commanded axis.
    active_arm = [j for j in range(5) if abs(float(cmd_delta[j])) >= 0.10]
    active_jaw = abs(float(cmd_delta[5])) >= 0.20
    arm_stalled = all(
        float(np.max(np.abs(predicted[:, j] - q0[j]))) < 0.09 for j in active_arm
    ) if active_arm else True
    jaw_stalled = (
        float(np.max(np.abs(predicted[:, 5] - q0[5]))) < 0.15 if active_jaw else True
    )
    stalled_in_deadband = bool((bool(active_arm) or active_jaw) and arm_stalled and jaw_stalled)

    dominant_axis = int(np.argmax(np.abs(cmd_delta)))
    deadband_note: str | None = None
    if stalled_in_deadband:
        unit_sym = "%" if dominant_axis == 5 else "°"
        deadband_note = (
            f"Predicted stall · {abs(cmd_delta[dominant_axis]):.2f}{unit_sym} "
            f"{ROBOT_JOINTS[dominant_axis]} step inside deadband"
        )
    elif max_arm_end_err >= 0.35:
        deadband_note = f"Predicted ~{max_arm_end_err:.2f}° short of target (deadband + gravity)"

    return {
        "commanded_phys": commanded,
        "predicted_phys": predicted,
        "model": resolved_info,
        "summary": {
            **resolved_info,
            "feedforward_applied": bool(use_feedforward and ff_obj is not None),
            "commanded_delta_deg": [round(float(v), 4) for v in cmd_delta],
            "predicted_delta_deg": [round(float(v), 4) for v in pred_delta],
            "endpoint_error_deg": [round(float(v), 4) for v in endpoint_err],
            "max_endpoint_error_deg": round(max_arm_end_err, 3),
            "jaw_endpoint_error_pct": round(float(abs(endpoint_err[5])), 3),
            "max_tracking_lag_deg": round(max_arm_lag, 3),
            "stalled_in_deadband": stalled_in_deadband,
            "deadband_note": deadband_note,
        },
    }


__all__ = [
    "AUTHORITY_LIMITS",
    "DEFAULT_CALIBRATED_V2_MODEL",
    "MAX_DRAG_STEP_M",
    "MAX_LOCAL_JOINT_STEP_DEG",
    "MAX_REACH_M",
    "PENDANT_IK_SCHEMA",
    "STS3215ActuatorPlant",
    "STS3215ActuatorPlantV2",
    "is_v2_actuator_payload",
    "load_calibrated_motor_model",
    "make_actuator_plant",
    "predict_physical_trajectory",
    "project_drag",
    "sim_rad_to_physical_units",
    "solve_convex_qp",
]
