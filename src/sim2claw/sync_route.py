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
# Passive housing contact confirmed on the bench. Body joints are in degrees
# and the gripper is in percent, in this follower profile's LeRobot frame.
FOLDED_HOUSING_CONTACT_POSE = (-9.010989, -105.274725, 95.604396, -103.252747, 131.824176, 0.407056)
SYNC_CLEARANCE_M = 0.002


class SyncRoute:
    def __init__(self, follower_profile=None):
        self.model = build_current_workcell_spec().compile()
        self.data = mujoco.MjData(self.model)
        initialize_robot_poses(self.model, self.data)
        joint_ids = [self.model.joint("left_" + name).id for name in ROBOT_JOINTS]
        self.addresses = self.model.jnt_qposadr[joint_ids]
        self.limits = self.model.jnt_range[joint_ids]
        self.measured_workspace = follower_profile == MEASURED_FOLLOWER_PROFILE
        if self.measured_workspace:
            # Extend only the folded side of the two affected hinges, in their
            # native LeRobot degree frame. Keep the opposite task limits.
            for joint, counts in (("shoulder_lift", (922, 3325)), ("wrist_flex", (933, 3266))):
                index = list(ROBOT_JOINTS).index(joint)
                minimum = np.deg2rad(-(counts[1] - counts[0]) * 180 / 4095)
                self.limits[index, 0] = minimum
                self.model.jnt_range[joint_ids[index], 0] = minimum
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
                # MuJoCo can return zero for two demonstrably disjoint boxes.
                # Distance between their enclosing world-aligned boxes is a
                # lower bound. Overlapping enclosures leave contact in force.
                extents = [
                    np.abs(data.geom_xmat[g].reshape(3, 3)) @ self.model.geom_size[g]
                    for g in (a, b)
                ]
                separation = np.abs(data.geom_xpos[a] - data.geom_xpos[b]) - sum(extents)
                if np.any(separation > 0):
                    distance = np.linalg.norm(np.maximum(separation, 0))
            distances.append(distance)
        return min(distances)

    def check_table_height(self):
        # Treat the tabletop as an infinite plane, including beyond its edge.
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
            if height - table_top <= SYNC_CLEARANCE_M:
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
        for index in range(steps + 1):
            check_alive()
            values = start + (target - start) * (index / steps)
            pose = physical_values_to_sim(values, self.limits[-1])
            self.data.qpos[self.addresses] = pose
            mujoco.mj_forward(self.model, self.data)
            if self.measured_workspace:
                self.check_table_height()
                if self._housing_gap_m(self.data) <= self.folded_gap_bias_m + SYNC_CLEARANCE_M:
                    raise ValueError(
                        "Insufficient wrist-to-upper-arm clearance for powered sync. "
                        "The housings touch at the follower's folded rest."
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
