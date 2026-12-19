"""Preflight the desktop Sync button's direct joint-space approach in the workcell."""

from __future__ import annotations

import numpy as np
import mujoco

from .current_workcell import (
    CURRENT_WORKCELL_ID,
    ROBOT_JOINTS,
    build_current_workcell_spec,
    initialize_robot_poses,
)
from .physical_sim_replay import physical_values_to_sim


# Exact six-servo profile verified on the bench, including the December rest capture.
MEASURED_FOLLOWER_PROFILE = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"
# Recalibrated December follower EEPROM profile enclosing the measured unpowered rear rest
# (shoulder_lift 890..3325, elbow_flex 875..3090, wrist_flex 880..3266).
PREVIOUS_RECALIBRATED_FOLLOWER_PROFILE = "f9bcd248f93c859fac2fe51e672b514b1b87e1fc0049bebd0a77f68f8f3c3f50"
# Only gripper ID 6 changed, from 2023..3497 to 2019..3497. Keep old
# measurements bound to their original digest. Only the arm limits are shared.
RECALIBRATED_FOLLOWER_PROFILE = "93759bd53235d6c83d1ae5ca70c7b74ee444ca3123713dc02cad6f7ca3cb8427"
# Operator-reported passive contact in the MEASURED_FOLLOWER_PROFILE frame.
# The existing exclusion floor uses this fixed reference, even after the
# range changes. See housing_clearance_report for the common-frame comparison.
FOLDED_HOUSING_CONTACT_POSE = (-9.010989, -105.274725, 95.604396, -103.252747, 131.824176, 0.407056)
SYNC_CLEARANCE_M = 0.002
FOLDED_DEPARTURE_TOLERANCE_M = 0.001
# Six encoder counts on the 4095-count arm axes (~0.5275 deg), matching RAW_TOLERANCE.
FOLDED_REST_PEER_TOLERANCE_DEG = 6 * 360.0 / 4095.0


class SyncRoute:
    def __init__(
        self,
        follower_profile=None,
        *,
        rest_pad_min_pan_deg: float | None = None,
        rest_pad_table_allowance_m: float = 0.0,
        allow_folded_rest_departure: bool | None = None,
        ignore_movable_chess_pieces: bool = False,
        folded_rest_pose=None,
    ):
        self.ignore_movable_chess_pieces = bool(ignore_movable_chess_pieces)
        self.rest_pad_min_pan_deg = None if rest_pad_min_pan_deg is None else float(rest_pad_min_pan_deg)
        self.rest_pad_table_allowance_m = float(rest_pad_table_allowance_m)
        if not np.isfinite(self.rest_pad_table_allowance_m) or not 0.0 <= self.rest_pad_table_allowance_m <= 0.025:
            raise ValueError("rest_pad_table_allowance_m must be in [0.0, 0.025] m.")
        self.model = build_current_workcell_spec().compile()
        self.data = mujoco.MjData(self.model)
        initialize_robot_poses(self.model, self.data)
        joint_ids = [self.model.joint("left_" + name).id for name in ROBOT_JOINTS]
        self.addresses = self.model.jnt_qposadr[joint_ids]
        self.limits = self.model.jnt_range[joint_ids]
        self.recalibrated_workspace = follower_profile in (
            RECALIBRATED_FOLLOWER_PROFILE, PREVIOUS_RECALIBRATED_FOLLOWER_PROFILE,
        )
        self.measured_workspace = (
            follower_profile == MEASURED_FOLLOWER_PROFILE or self.recalibrated_workspace
        )
        self.allow_folded_rest_departure = (
            self.recalibrated_workspace if allow_folded_rest_departure is None else bool(allow_folded_rest_departure)
        )
        self._rest_departure_min_gap_m: float | None = None
        self._folded_rest_pose: np.ndarray | None = None
        self._folded_rest_gap_m: float | None = None
        if self.recalibrated_workspace:
            # Match verified EEPROM bounds for shoulder_lift (890..3325 -> +-107.03 deg),
            # elbow_flex (875..3090 -> +-97.36 deg), and wrist_flex (880..3266 -> +-104.88 deg).
            for joint, counts in (
                ("shoulder_lift", (890, 3325)),
                ("elbow_flex", (875, 3090)),
                ("wrist_flex", (880, 3266)),
            ):
                index = list(ROBOT_JOINTS).index(joint)
                half_span = np.deg2rad((counts[1] - counts[0]) * 180 / 4095)
                self.limits[index, 0] = -half_span
                self.limits[index, 1] = half_span
                self.model.jnt_range[joint_ids[index], 0] = -half_span
                self.model.jnt_range[joint_ids[index], 1] = half_span
        elif self.measured_workspace:
            # Match both calibrated hinge bounds for shoulder_lift (922..3325 -> +-105.63 deg)
            # and the folded bound for wrist_flex (933..3266 -> -102.55 deg).
            for joint, counts in (("shoulder_lift", (922, 3325)), ("wrist_flex", (933, 3266))):
                index = list(ROBOT_JOINTS).index(joint)
                half_span = np.deg2rad((counts[1] - counts[0]) * 180 / 4095)
                self.limits[index, 0] = -half_span
                self.model.jnt_range[joint_ids[index], 0] = -half_span
                if joint == "shoulder_lift":
                    self.limits[index, 1] = half_span
                    self.model.jnt_range[joint_ids[index], 1] = half_span
        # Only moving links matter here. Fixed mount/table contacts are expected.
        moving = set(self.model.jnt_bodyid[joint_ids].tolist())
        for body in range(1, self.model.nbody):
            if int(self.model.body_parentid[body]) in moving:
                moving.add(body)
        self.moving = np.isin(self.model.geom_bodyid, list(moving))
        self.model.geom_margin[self.moving] = np.maximum(
            self.model.geom_margin[self.moving], SYNC_CLEARANCE_M
        )

        self.table_id = self.model.geom("tabletop").id
        self.collision_geoms = np.flatnonzero(
            self.moving & ((self.model.geom_contype | self.model.geom_conaffinity) != 0)
        )
        if self.measured_workspace:
            body_ids = self.model.geom_bodyid[self.collision_geoms]
            upper_arm = self.collision_geoms[body_ids == self.model.body("left_upper_arm").id]
            wrist = self.collision_geoms[body_ids == self.model.body("left_wrist").id]
            if not len(upper_arm) or not len(wrist):
                raise ValueError("Missing collision geometry for the folded wrist contact.")
            self.housing_pairs = [(a, b) for a in upper_arm for b in wrist]
            reference = mujoco.MjData(self.model)
            reference.qpos[:] = self.data.qpos
            reference.qpos[self.addresses] = physical_values_to_sim(
                np.asarray(FOLDED_HOUSING_CONTACT_POSE), self.limits[-1]
            )
            mujoco.mj_forward(self.model, reference)
            # Historical contact was reported at the fold. The exact pair is
            # unresolved (see 2026-12-13-rest-gap.md). Retain the exclusion
            # floor without treating that report as calibrated separation.
            self.folded_gap_bias_m = max(0.0, self._housing_gap_m(reference))
        if folded_rest_pose is not None:
            self.set_folded_rest_pose(folded_rest_pose)

    def set_folded_rest_pose(self, pose) -> float | None:
        """Register or clear the session's verified built-in mechanical resting pose.

        The SO-101 rests on integrated mechanical resting stops where the proxy
        upper-arm/wrist collision boxes sit below the historical Dec 3 exclusion
        floor. Registering that verified rest pose permits pure elbow return
        down to the resting stop's own modeled gap while keeping deeper-than-rest
        pinching, non-elbow motion inside the fold, tabletop clearance, joint
        limits, and all other collisions strictly blocked.
        """
        if pose is None:
            self._folded_rest_pose = None
            self._folded_rest_gap_m = None
            return None
        if not (self.measured_workspace and self.allow_folded_rest_departure):
            raise ValueError("Folded rest return requires a recalibrated workspace.")
        values = np.asarray(pose, dtype=np.float64)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected six finite joint positions for folded_rest_pose.")
        sim_pose = physical_values_to_sim(values, self.limits[-1])
        if (
            not 0 <= values[-1] <= 100
            or np.any(sim_pose < self.limits[:, 0] - 1e-8)
            or np.any(sim_pose > self.limits[:, 1] + 1e-8)
        ):
            raise ValueError("Folded rest pose exceeds joint limits.")
        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.data.qpos
        probe.qpos[self.addresses] = sim_pose
        mujoco.mj_forward(self.model, probe)
        saved_data = self.data
        self.data = probe
        try:
            self.check_table_height(pan_deg=float(values[0]))
        finally:
            self.data = saved_data
        gap_m = float(self._housing_gap_m(probe))
        if gap_m <= FOLDED_DEPARTURE_TOLERANCE_M:
            raise ValueError("Folded rest pose fails the minimum housing gap floor.")
        self._folded_rest_pose = values.copy()
        self._folded_rest_gap_m = gap_m
        return gap_m

    def _on_folded_rest_corridor(self, values: np.ndarray, *, allow_rest_slack: bool = False) -> bool:
        if self._folded_rest_pose is None or not self.allow_folded_rest_departure:
            return False
        rest = self._folded_rest_pose
        peer_delta = np.abs(values[[0, 1, 3, 4]] - rest[[0, 1, 3, 4]])
        if np.any(peer_delta > FOLDED_REST_PEER_TOLERANCE_DEG + 1e-6):
            return False
        elbow_slack = FOLDED_REST_PEER_TOLERANCE_DEG if allow_rest_slack else 1e-4
        return bool(values[2] <= rest[2] + elbow_slack)

    def _oriented_box_lower_bound_m(self, data, a: int, b: int) -> float | None:
        """Exact Euclidean lower bound between two disjoint oriented boxes (meters)."""
        from scipy.optimize import lsq_linear

        left = data.geom_xmat[a].reshape(3, 3)
        right = data.geom_xmat[b].reshape(3, 3)
        axes = np.column_stack((left, -right))
        half = self.model.geom_size[[a, b]].ravel()
        delta = data.geom_xpos[b] - data.geom_xpos[a]
        try:
            result = lsq_linear(axes, delta, bounds=(-half, half), method="bvls", tol=1e-12)
        except np.linalg.LinAlgError:
            return None
        if not result.success or not np.isfinite(result.x).all():
            return None
        residual = delta - axes @ np.clip(result.x, -half, half)
        dist = float(np.linalg.norm(residual))
        if dist <= 1e-12:
            return 0.0
        direction = residual / dist
        separation = float(direction @ delta - np.abs(direction @ axes) @ half)
        return max(0.0, min(separation, dist))

    def _housing_gap_m(self, data):
        # mjData.contact can omit this pair outside its contact-generation
        # margins. Query the collision shapes directly for the clearance check.
        distances = []
        for a, b in self.housing_pairs:
            distance = mujoco.mj_geomDistance(self.model, data, a, b, 1.0, None)
            if distance <= 0 and all(
                self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in (a, b)
            ):
                # MuJoCo GJK can return zero for two demonstrably disjoint boxes
                # at certain rigid-body orientations. Verify with the exact
                # oriented-box separating-plane lower bound (0 when overlapping),
                # falling back to world-aligned enclosures if needed.
                exact_lower = self._oriented_box_lower_bound_m(data, a, b)
                if exact_lower is not None and exact_lower > 0.0:
                    distance = exact_lower
                else:
                    extents = [
                        np.abs(data.geom_xmat[g].reshape(3, 3)) @ self.model.geom_size[g]
                        for g in (a, b)
                    ]
                    separation = np.abs(data.geom_xpos[a] - data.geom_xpos[b]) - sum(extents)
                    if np.any(separation > 0):
                        distance = np.linalg.norm(np.maximum(separation, 0))
            distances.append(distance)
        return min(distances)

    def _box_gap_bounds_mm(self, data):
        """Cross-check the modeled boxes in the passive report only.

        Any feasible pair of points bounds distance from above. Projecting
        both boxes onto the line between them gives a lower bound. Neither
        bound is a measurement of the printed parts.
        """
        from scipy.optimize import lsq_linear

        lower = upper = np.inf
        for a, b in self.housing_pairs:
            if any(self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX for g in (a, b)):
                return None
            left, right = (data.geom_xmat[g].reshape(3, 3) for g in (a, b))
            axes = np.column_stack((left, -right))
            half = 1000 * self.model.geom_size[[a, b]].ravel()
            delta = 1000 * (data.geom_xpos[b] - data.geom_xpos[a])
            try:
                result = lsq_linear(axes, delta, bounds=(-half, half), method="bvls", tol=1e-12)
            except np.linalg.LinAlgError:
                return None
            if not result.success or not np.isfinite(result.x).all():
                return None
            residual = delta - axes @ np.clip(result.x, -half, half)
            distance = np.linalg.norm(residual)
            separation = 0.
            if distance > 1e-9:
                direction = residual / distance
                separation = max(0., direction @ delta - np.abs(direction @ axes) @ half)
            lower = min(lower, separation)
            upper = min(upper, distance)
        return [float(min(lower, upper)), float(upper)]

    def contact_relative_gap_mm(self, pose, shape_gap_m):
        """Signed separation relative to seated contact for the same elbow sweep.

        The two collision boxes are proxies. Keep their original distances for
        every collision guard. Never reuse the datum after changing a peer
        joint, clearing the reference or switching to a different motion.
        """
        rest = self._folded_rest_pose
        if rest is None or self._folded_rest_gap_m is None:
            return None
        q = np.asarray(pose, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or not np.isfinite(shape_gap_m):
            return None
        if not np.allclose(q[[0, 1, 3, 4]], rest[[0, 1, 3, 4]], rtol=0, atol=1e-7):
            return None
        if abs(q[2] - rest[2]) > 4 * 360.0 / 4095 + 1e-7:
            return None
        delta = 1000.0 * (float(shape_gap_m) - self._folded_rest_gap_m)
        return 0.0 if abs(delta) < 1e-9 else delta

    def housing_clearance_report(self, measured):
        """Describe the static model at one pose without changing any guard state."""
        if not self.measured_workspace:
            raise ValueError("Housing clearance needs a measured follower profile.")
        values = np.asarray(measured, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Expected six finite joint positions.")
        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.data.qpos

        def gap(pose):
            probe.qpos[self.addresses] = physical_values_to_sim(pose, self.limits[-1])
            mujoco.mj_forward(self.model, probe)
            return float(self._housing_gap_m(probe))

        current = gap(values)
        bounds = self._box_gap_bounds_mm(probe)
        disputed = None if bounds is None else not (
            bounds[0] - 1e-6 <= 1000 * max(0., current) <= bounds[1] + 1e-6
        )
        reference = np.array(FOLDED_HOUSING_CONTACT_POSE)
        if self.recalibrated_workspace:
            # These profiles have identical homing offsets. Convert the
            # old contact into the active frame with (old midpoint - new midpoint).
            # This diagnostic does not replace the gateway's exclusion floor.
            reference[1:4] += np.array([16.0, -10.0, 26.5]) * (360.0 / 4095.0)
        same_frame = gap(reference)
        return {
            "proof_class": "simulation",
            "hardware_authority": False,
            "collision_bodies": ["left_upper_arm", "left_wrist"],
            "reference_contact_pair_verified": False,
            "physical_gap_mm": None,
            "contact_relative_gap_mm": self.contact_relative_gap_mm(values, current),
            "collision_shape_gap_mm": 1000 * current,
            "independent_box_gap_bounds_mm": bounds,
            "collision_shape_gap_disputed": disputed,
            "guard_bias_mm": 1000 * self.folded_gap_bias_m,
            "required_clearance_mm": 1000 * SYNC_CLEARANCE_M,
            "guard_margin_mm": 1000 * (current - self.folded_gap_bias_m - SYNC_CLEARANCE_M),
            "same_profile_reference_gap_mm": 1000 * same_frame,
            "same_profile_change_mm": 1000 * (current - same_frame),
            "same_profile_margin_mm": 1000 * (current - same_frame - SYNC_CLEARANCE_M),
        }

    def _exact_box_pair_bounds_mm(self, data, geoms_a, geoms_b):
        """Exact oriented-box separation bounds in mm for arbitrary box geom sets."""
        from scipy.optimize import lsq_linear

        boxes_a = [int(g) for g in geoms_a if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        boxes_b = [int(g) for g in geoms_b if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        if not boxes_a or not boxes_b:
            return None
        lower = upper = np.inf
        for a in boxes_a:
            for b in boxes_b:
                left, right = (data.geom_xmat[g].reshape(3, 3) for g in (a, b))
                axes = np.column_stack((left, -right))
                half = 1000 * self.model.geom_size[[a, b]].ravel()
                delta = 1000 * (data.geom_xpos[b] - data.geom_xpos[a])
                try:
                    result = lsq_linear(axes, delta, bounds=(-half, half), method="bvls", tol=1e-12)
                except np.linalg.LinAlgError:
                    return None
                if not result.success or not np.isfinite(result.x).all():
                    return None
                residual = delta - axes @ np.clip(result.x, -half, half)
                distance = np.linalg.norm(residual)
                separation = 0.0
                if distance > 1e-9:
                    direction = residual / distance
                    separation = max(0.0, direction @ delta - np.abs(direction @ axes) @ half)
                lower = min(lower, separation)
                upper = min(upper, distance)
        return [float(min(lower, upper)), float(upper)]

    def folded_contact_pair_audit(self, measured):
        """Audit all key non-adjacent arm body pairs (collision boxes vs visual CAD meshes).

        Strictly read-only simulation diagnostic: never mutates guard state, never
        weakens clearance limits, and never substitutes visual CAD meshes for
        physical metrology. Surfaces collision-identity discrepancies such as
        unmodeled shoulder-to-lower-arm housing seams and missing base boxes.
        """
        if not self.measured_workspace:
            raise ValueError("Folded contact pair audit needs a measured follower profile.")
        values = np.asarray(measured, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Expected six finite joint positions.")

        housing = self.housing_clearance_report(values)
        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.data.qpos
        probe.qpos[self.addresses] = physical_values_to_sim(values, self.limits[-1])
        mujoco.mj_forward(self.model, probe)

        audited_pairs = (
            ("left_upper_arm", "left_wrist"),
            ("left_shoulder", "left_lower_arm"),
            ("left_shoulder", "left_wrist"),
            ("left_base", "left_upper_arm"),
            ("left_lower_arm", "left_gripper"),
        )
        pairs_report = []
        closest_box_pair = None
        closest_box_mm = np.inf
        closest_mesh_pair = None
        closest_mesh_mm = np.inf

        for name_a, name_b in audited_pairs:
            body_a = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name_a)
            body_b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name_b)
            if body_a < 0 or body_b < 0:
                continue
            coll_a = [
                g for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) == body_a
                and (int(self.model.geom_contype[g]) | int(self.model.geom_conaffinity[g])) != 0
            ]
            coll_b = [
                g for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) == body_b
                and (int(self.model.geom_contype[g]) | int(self.model.geom_conaffinity[g])) != 0
            ]
            mesh_a = [
                g for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) == body_a
                and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            ]
            mesh_b = [
                g for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) == body_b
                and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            ]
            box_bounds = self._exact_box_pair_bounds_mm(probe, coll_a, coll_b)
            box_gap_mm = (
                housing["collision_shape_gap_mm"]
                if (name_a, name_b) == ("left_upper_arm", "left_wrist")
                else (box_bounds[0] if box_bounds is not None else None)
            )
            mesh_gap_mm = None
            closest_meshes = None
            if mesh_a and mesh_b:
                best_mesh = np.inf
                for ga in mesh_a:
                    for gb in mesh_b:
                        dist = float(mujoco.mj_geomDistance(self.model, probe, ga, gb, 1.0, None))
                        if dist < best_mesh:
                            best_mesh = dist
                            closest_meshes = [
                                self.model.mesh(int(self.model.geom_dataid[ga])).name,
                                self.model.mesh(int(self.model.geom_dataid[gb])).name,
                            ]
                if np.isfinite(best_mesh):
                    mesh_gap_mm = 1000.0 * best_mesh

            if box_gap_mm is not None and box_gap_mm < closest_box_mm:
                closest_box_mm = box_gap_mm
                closest_box_pair = [name_a, name_b]
            if mesh_gap_mm is not None and mesh_gap_mm < closest_mesh_mm:
                closest_mesh_mm = mesh_gap_mm
                closest_mesh_pair = [name_a, name_b]

            discrepancy_mm = (
                round(float(mesh_gap_mm - box_gap_mm), 4)
                if (mesh_gap_mm is not None and box_gap_mm is not None)
                else None
            )
            pairs_report.append({
                "bodies": [name_a, name_b],
                "guarded_by_sync_route": (name_a, name_b) == ("left_upper_arm", "left_wrist"),
                "collision_geom_counts": [len(coll_a), len(coll_b)],
                "collision_box_gap_mm": round(float(box_gap_mm), 4) if box_gap_mm is not None else None,
                "collision_box_bounds_mm": (
                    [round(float(box_bounds[0]), 4), round(float(box_bounds[1]), 4)]
                    if box_bounds is not None
                    else None
                ),
                "visual_mesh_hull_gap_mm": round(float(mesh_gap_mm), 4) if mesh_gap_mm is not None else None,
                "closest_visual_meshes": closest_meshes,
                "mesh_minus_box_mm": discrepancy_mm,
            })

        guarded_pair = ["left_upper_arm", "left_wrist"]
        unguarded_closer_mesh = any(
            not row["guarded_by_sync_route"]
            and row["visual_mesh_hull_gap_mm"] is not None
            and (
                row["visual_mesh_hull_gap_mm"] <= 0.0
                or (
                    closest_mesh_pair != guarded_pair
                    and row["bodies"] == closest_mesh_pair
                )
            )
            for row in pairs_report
        )
        ref_drift_mm = round(
            float(housing["same_profile_reference_gap_mm"] - housing["guard_bias_mm"]), 6
        )
        return {
            "proof_class": "simulation",
            "hardware_authority": False,
            "physical_authority": False,
            "guard_modified": False,
            "guarded_pair": guarded_pair,
            "reference_contact_pair_verified": False,
            "closest_collision_box_pair": closest_box_pair,
            "closest_collision_box_gap_mm": (
                round(float(closest_box_mm), 4) if np.isfinite(closest_box_mm) else None
            ),
            "closest_visual_mesh_pair": closest_mesh_pair,
            "closest_visual_mesh_hull_gap_mm": (
                round(float(closest_mesh_mm), 4) if np.isfinite(closest_mesh_mm) else None
            ),
            "collision_identity_discrepancy": bool(
                (closest_mesh_pair is not None and closest_mesh_pair != guarded_pair)
                or unguarded_closer_mesh
            ),
            "reference_frame_drift_mm": ref_drift_mm,
            "common_frame_stricter_than_guard_bias": bool(ref_drift_mm > 0.0),
            "housing_report": housing,
            "pairs": pairs_report,
        }

    def check_table_height(self, pan_deg: float | None = None):
        # Treat the tabletop as an infinite plane, including beyond its edge.
        # Only over the designated off-board soft towel rest pad (pan >= rest_pad_min_pan_deg)
        # allow the bounded model-height offset for gentle liftoff / laydown.
        allowance_m = 0.0
        if (
            self.rest_pad_min_pan_deg is not None
            and pan_deg is not None
            and float(pan_deg) >= self.rest_pad_min_pan_deg
        ):
            allowance_m = self.rest_pad_table_allowance_m
        table_top = self.data.geom_xpos[self.table_id, 2] + self.model.geom_size[self.table_id, 2]
        for geom in self.collision_geoms:
            height = self.data.geom_xpos[geom, 2]
            if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = self.model.geom_dataid[geom]
                first = self.model.mesh_vertadr[mesh]
                vertices = self.model.mesh_vert[first:first + self.model.mesh_vertnum[mesh]]
                height += np.min(vertices @ self.data.geom_xmat[geom].reshape(3, 3)[2])
            else:
                height -= self.model.geom_rbound[geom]
            if height - table_top <= SYNC_CLEARANCE_M - allowance_m:
                raise ValueError("Sync path enters the tabletop clearance zone.")

    def check(self, start, target, check_alive):
        return self._check(start, target, check_alive, observation=False)

    def check_observation(self, actual):
        return self._check(actual, actual, lambda: None, observation=True)

    def check_power_transition(self, measured, hold, check_alive):
        """Check power transition geometry.

        Strict routes (allow_folded_rest_departure=False) require full margin
        above housing_floor_m. Recalibrated routes that permit folded-rest
        departure allow a stationary or monotonically outward-opening power
        transition from natural folded rest while enforcing strict joint
        limits, tabletop clearance, all other link clearances, a positive
        folded-rest box-gap floor, and monotonic anti-pinch checks.
        """
        return self._check(measured, hold, check_alive, observation=False, powering=True)

    def _check(self, start, target, check_alive, *, observation, powering=False):
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(target)):
            raise ValueError("Nonfinite joint observation or target")
        distance = max(abs(target - start))
        steps = max(1, int(np.ceil(distance / 0.25)))
        housing_floor_m = (
            self.folded_gap_bias_m + SYNC_CLEARANCE_M if self.measured_workspace else None
        )
        previous_gap_nm: int | None = None
        start_gap_m: float | None = None
        for index in range(steps + 1):
            check_alive()
            values = start + (target - start) * (index / steps)
            pose = physical_values_to_sim(values, self.limits[-1])
            self.data.qpos[self.addresses] = pose
            mujoco.mj_forward(self.model, self.data)
            in_folded_departure = False
            if self.measured_workspace:
                self.check_table_height(pan_deg=float(values[0]))
                gap_m = self._housing_gap_m(self.data)
                if start_gap_m is None:
                    start_gap_m = gap_m
                gap_nm = round(gap_m * 1e9)
                assert housing_floor_m is not None
                if gap_m <= housing_floor_m:
                    if not self.allow_folded_rest_departure:
                        raise ValueError(
                            "Insufficient wrist-to-upper-arm clearance for powered sync. "
                            "The modeled gap fails the required clearance margin."
                        )
                    if powering and gap_m <= FOLDED_DEPARTURE_TOLERANCE_M:
                        raise ValueError(
                            "Insufficient wrist-to-upper-arm clearance for powered sync. "
                            "The modeled gap fails the folded-rest minimum floor."
                        )
                    in_folded_departure = True
                    if observation:
                        # Allow observations while departing/returning/settling at folded rest,
                        # but never permit pinching deeper than initial rest tolerance.
                        if self._on_folded_rest_corridor(values, allow_rest_slack=True):
                            assert self._folded_rest_gap_m is not None
                            min_allowed = max(
                                FOLDED_DEPARTURE_TOLERANCE_M,
                                self._folded_rest_gap_m - FOLDED_DEPARTURE_TOLERANCE_M,
                            )
                            if gap_m < min_allowed:
                                raise ValueError(
                                    "Wrist-to-upper-arm gap closed deeper than folded rest tolerance."
                                )
                            if self._rest_departure_min_gap_m is None:
                                self._rest_departure_min_gap_m = min(gap_m, self._folded_rest_gap_m)
                        elif self._rest_departure_min_gap_m is None:
                            self._rest_departure_min_gap_m = gap_m
                        elif gap_m < self._rest_departure_min_gap_m - FOLDED_DEPARTURE_TOLERANCE_M:
                            raise ValueError(
                                "Wrist-to-upper-arm gap closed deeper than folded rest tolerance."
                            )
                    else:
                        # A fixed grid ignores floating-point noise without giving
                        # each new request another allowance to close the gap.
                        returning_to_rest = (
                            self._folded_rest_pose is not None
                            and self._folded_rest_gap_m is not None
                            and self._on_folded_rest_corridor(start, allow_rest_slack=True)
                            and self._on_folded_rest_corridor(target)
                            and self._on_folded_rest_corridor(values, allow_rest_slack=(index < steps))
                            and gap_m >= max(
                                FOLDED_DEPARTURE_TOLERANCE_M,
                                self._folded_rest_gap_m - FOLDED_DEPARTURE_TOLERANCE_M,
                            )
                        )
                        if (
                            not returning_to_rest
                            and previous_gap_nm is not None
                            and gap_nm < previous_gap_nm
                        ):
                            raise ValueError(
                                "Insufficient wrist-to-upper-arm clearance: path closes toward folded housing contact."
                            )
                        if (
                            powering
                            and not returning_to_rest
                            and self._rest_departure_min_gap_m is not None
                            and gap_m < self._rest_departure_min_gap_m - FOLDED_DEPARTURE_TOLERANCE_M
                        ):
                            raise ValueError(
                                "Wrist-to-upper-arm gap closed deeper than folded rest tolerance."
                            )
                elif observation and self.allow_folded_rest_departure:
                    # Once unfolded clear of folded rest, track higher floor monotonically up to normal clearance,
                    # unless returning along a verified built-in folded-rest elbow corridor.
                    if self._on_folded_rest_corridor(values, allow_rest_slack=True) and self._folded_rest_gap_m is not None:
                        self._rest_departure_min_gap_m = min(
                            self._folded_rest_gap_m,
                            self._rest_departure_min_gap_m if self._rest_departure_min_gap_m is not None else self._folded_rest_gap_m,
                        )
                    else:
                        self._rest_departure_min_gap_m = min(
                            housing_floor_m,
                            max(self._rest_departure_min_gap_m or 0.0, gap_m - FOLDED_DEPARTURE_TOLERANCE_M),
                        )
                previous_gap_nm = gap_nm
            limits = self.limits
            if (not powering and self.measured_workspace and values[1] < -100 and values[2] > 90
                    and (observation or index < steps)):
                # Twelve stationary, torque-off reads at folded rest returned 929
                # with a 933-count minimum goal. Only measured poses or the
                # inbound segment may use those four counts; never its goal.
                limits = limits.copy()
                limits[3, 0] -= np.deg2rad(4 * 360 / 4095)
            if (
                not 0 <= values[-1] <= 100
                or np.any(pose < limits[:, 0] - 1e-8)
                or np.any(pose > self.limits[:, 1] + 1e-8)
            ):
                bounds = np.rad2deg(limits)
                bounds[-1] = (0, 100)
                violations = []
                for joint, value, angle, (low, high), (sim_low, sim_high) in zip(
                    ROBOT_JOINTS, values, pose, bounds, limits, strict=True
                ):
                    gripper = joint == ROBOT_JOINTS[-1]
                    outside = (not low <= value <= high if gripper else
                               angle < sim_low - 1e-8 or angle > sim_high + 1e-8)
                    if outside:
                        unit = "%" if gripper else "°"
                        violations.append(f"{joint} {value:.2f}{unit} (twin {low:.2f} to {high:.2f}{unit})")
                location = "current follower pose" if index == 0 else "alignment path"
                raise ValueError(
                    f"Sync path exceeds the SO101 twin's joint limits at the {location}: "
                    + ", ".join(violations)
                    + ". Check the physical-to-twin calibration for these joints."
                )
            for contact in self.data.contact:
                a, b = contact.geom1, contact.geom2
                if (self.moving[a] or self.moving[b]) and contact.dist <= SYNC_CLEARANCE_M:
                    names = [
                        self.model.body(int(self.model.geom_bodyid[g])).name
                        for g in (a, b)
                    ]
                    if in_folded_departure and set(names) == {"left_upper_arm", "left_wrist"}:
                        continue
                    if self.ignore_movable_chess_pieces:
                        jaw_bodies = {"left_gripper", "left_moving_jaw_so101_v1"}
                        is_piece = [n.startswith(("brown_pawn_", "tan_pawn_")) for n in names]
                        is_jaw = [n in jaw_bodies for n in names]
                        if (is_piece[0] and is_jaw[1]) or (is_piece[1] and is_jaw[0]):
                            continue
                    raise ValueError(
                        f"Sync path approaches {names[0]} and {names[1]} within 2 mm. Reposition before syncing."
                    )
        return {
            "workcell": CURRENT_WORKCELL_ID,
            "samples": steps + 1,
            "spacing_joint_units": 0.25,
            "clearance_m": SYNC_CLEARANCE_M,
            "path": "direct_joint_interpolation",
        }
