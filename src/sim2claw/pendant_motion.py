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

import json
import math
import threading
import weakref
from dataclasses import dataclass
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
MAX_REACH_M = 0.44
PROBE_MARGIN_M = 0.032
CONTACT_ACTIVE_M = 0.024
CONTACT_SAFETY_M = SYNC_CLEARANCE_M + 0.00045
TABLE_SAFETY_M = SYNC_CLEARANCE_M + 0.00045
HOUSING_SAFETY_PAD_M = 0.00045
FOLDED_OPEN_SAFETY_M = 0.00035
JOINT_LIMIT_EPS_RAD = 2e-5
SLACK_PENALTY = 1.0e6


def _pendant_error(message: str) -> ValueError:
    """Raise PendantStudioError without creating a module-import cycle."""
    try:
        from .pendant_studio import PendantStudioError

        return PendantStudioError(message)
    except Exception:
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


__all__ = [
    "AUTHORITY_LIMITS",
    "MAX_DRAG_STEP_M",
    "MAX_LOCAL_JOINT_STEP_DEG",
    "MAX_REACH_M",
    "PENDANT_IK_SCHEMA",
    "STS3215ActuatorPlant",
    "project_drag",
    "sim_rad_to_physical_units",
    "solve_convex_qp",
]
