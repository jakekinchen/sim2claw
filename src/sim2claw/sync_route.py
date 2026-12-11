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
RECALIBRATED_FOLLOWER_PROFILE = "f9bcd248f93c859fac2fe51e672b514b1b87e1fc0049bebd0a77f68f8f3c3f50"
# Passive housing contact confirmed on the bench. Body joints are in degrees
# and the gripper is in percent, in this follower profile's LeRobot frame.
FOLDED_HOUSING_CONTACT_POSE = (-9.010989, -105.274725, 95.604396, -103.252747, 131.824176, 0.407056)
SYNC_CLEARANCE_M = 0.002
FOLDED_DEPARTURE_TOLERANCE_M = 0.001


class SyncRoute:
    def __init__(
        self,
        follower_profile=None,
        *,
        rest_pad_min_pan_deg: float | None = None,
        rest_pad_table_allowance_m: float = 0.0,
        allow_folded_rest_departure: bool | None = None,
    ):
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
        self.recalibrated_workspace = follower_profile == RECALIBRATED_FOLLOWER_PROFILE
        self.measured_workspace = (
            follower_profile == MEASURED_FOLLOWER_PROFILE or self.recalibrated_workspace
        )
        self.allow_folded_rest_departure = (
            self.recalibrated_workspace if allow_folded_rest_departure is None else bool(allow_folded_rest_departure)
        )
        self._rest_departure_min_gap_m: float | None = None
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
            # A positive model gap here is known to overstate bench clearance.
            # Use it only to expand the exclusion zone for these two housings.
            self.folded_gap_bias_m = max(0.0, self._housing_gap_m(reference))

    def _housing_gap_m(self, data):
        # mjData.contact can omit this pair outside its contact-generation
        # margins. Query the collision shapes directly for the clearance check.
        distances = []
        for a, b in self.housing_pairs:
            distance = mujoco.mj_geomDistance(self.model, data, a, b, 1.0, None)
            if distance <= 0 and all(
                self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in (a, b)
            ):
                # MuJoCo can return zero or a negated distance for two demonstrably
                # disjoint oriented boxes. Any unit separating axis gives a
                # mathematically exact lower bound on Euclidean separation; overlapping
                # boxes yield <= 0 on all 15 SAT axes and leave contact in force.
                c1 = data.geom_xpos[a]
                c2 = data.geom_xpos[b]
                r1 = data.geom_xmat[a].reshape(3, 3)
                r2 = data.geom_xmat[b].reshape(3, 3)
                s1 = self.model.geom_size[a]
                s2 = self.model.geom_size[b]
                delta = c1 - c2
                best_sep = 0.0
                axes = [r1[:, 0], r1[:, 1], r1[:, 2], r2[:, 0], r2[:, 1], r2[:, 2]]
                for i in range(3):
                    for j in range(3):
                        axes.append(np.cross(r1[:, i], r2[:, j]))
                for ax in axes:
                    norm = float(np.linalg.norm(ax))
                    if norm < 1e-12:
                        continue
                    u = ax / norm
                    margin = float(
                        abs(delta @ u)
                        - np.sum(np.abs(r1.T @ u) * s1)
                        - np.sum(np.abs(r2.T @ u) * s2)
                    )
                    if margin > best_sep:
                        best_sep = margin
                extents = [np.abs(r1) @ s1, np.abs(r2) @ s2]
                separation = np.abs(delta) - (extents[0] + extents[1])
                if np.any(separation > 0):
                    aabb_sep = float(np.linalg.norm(np.maximum(separation, 0)))
                    if aabb_sep > best_sep:
                        best_sep = aabb_sep
                if best_sep > 0.0:
                    distance = best_sep
            distances.append(distance)
        return min(distances)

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

    def _check(self, start, target, check_alive, *, observation):
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(target)):
            raise ValueError("Nonfinite joint observation or target")
        distance = max(abs(target - start))
        steps = max(1, int(np.ceil(distance / 0.25)))
        housing_floor_m = (
            self.folded_gap_bias_m + SYNC_CLEARANCE_M if self.measured_workspace else None
        )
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
                if index == 0:
                    start_gap_m = gap_m
                assert housing_floor_m is not None
                if gap_m <= housing_floor_m:
                    if not self.allow_folded_rest_departure:
                        raise ValueError(
                            "Insufficient wrist-to-upper-arm clearance for powered sync. "
                            "The housings touch at the follower's folded rest."
                        )
                    in_folded_departure = True
                    if observation:
                        # Allow observations while departing/settling at folded rest,
                        # but never permit pinching deeper than initial rest tolerance.
                        if self._rest_departure_min_gap_m is None:
                            self._rest_departure_min_gap_m = gap_m
                        elif gap_m < self._rest_departure_min_gap_m - FOLDED_DEPARTURE_TOLERANCE_M:
                            raise ValueError(
                                "Wrist-to-upper-arm gap closed deeper than folded rest tolerance."
                            )
                    else:
                        # Commanded segment from folded rest may only move monotonically outward
                        # (opening elbow_flex) or hold without closing deeper into housing contact.
                        assert start_gap_m is not None
                        if gap_m < start_gap_m - 0.0002:
                            raise ValueError(
                                "Insufficient wrist-to-upper-arm clearance: path closes toward folded housing contact."
                            )
                elif observation and self.allow_folded_rest_departure:
                    # Once unfolded clear of folded rest, track higher floor monotonically up to normal clearance.
                    self._rest_departure_min_gap_m = min(
                        housing_floor_m,
                        max(self._rest_departure_min_gap_m or 0.0, gap_m - FOLDED_DEPARTURE_TOLERANCE_M),
                    )
            limits = self.limits
            if self.measured_workspace and values[1] < -100 and values[2] > 90 and (observation or index < steps):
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
