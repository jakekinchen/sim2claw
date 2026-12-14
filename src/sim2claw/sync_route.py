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
# Operator-reported passive contact in the MEASURED_FOLLOWER_PROFILE frame.
# The existing exclusion floor uses this fixed reference, even after the
# range changes. See housing_clearance_report for the common-frame comparison.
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
        ignore_movable_chess_pieces: bool = False,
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
            # Historical contact was reported at the fold. The exact pair is
            # unresolved (see 2026-12-13-rest-gap.md). Retain the exclusion
            # floor without treating that report as calibrated separation.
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
            # The two known profiles have identical homing offsets. Convert the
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
                            "The modeled gap fails the required clearance margin."
                        )
                    if powering and gap_m <= FOLDED_DEPARTURE_TOLERANCE_M:
                        raise ValueError(
                            "Insufficient wrist-to-upper-arm clearance for powered sync. "
                            "The modeled gap fails the folded-rest minimum floor."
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
                        # Commanded segment or power transition from folded rest may only
                        # move monotonically outward (opening elbow_flex) or hold without
                        # closing deeper into housing contact.
                        assert start_gap_m is not None
                        if gap_m < start_gap_m - 0.0002:
                            raise ValueError(
                                "Insufficient wrist-to-upper-arm clearance: path closes toward folded housing contact."
                            )
                        if (
                            powering
                            and self._rest_departure_min_gap_m is not None
                            and gap_m < self._rest_departure_min_gap_m - FOLDED_DEPARTURE_TOLERANCE_M
                        ):
                            raise ValueError(
                                "Wrist-to-upper-arm gap closed deeper than folded rest tolerance."
                            )
                elif observation and self.allow_folded_rest_departure:
                    # Once unfolded clear of folded rest, track higher floor monotonically up to normal clearance.
                    self._rest_departure_min_gap_m = min(
                        housing_floor_m,
                        max(self._rest_departure_min_gap_m or 0.0, gap_m - FOLDED_DEPARTURE_TOLERANCE_M),
                    )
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
