"""Bounded encoder correction for a supervised, unloaded bench lift and return.

The nominal IK solution remains the scoring target. Only the three pitch
commands may lead the target. This module has no device or activation path.
"""

import numpy as np


class LiftTracking:
    # Test-specific command bounds, independent of the measured pose envelope.
    SMALL_CAP = np.array([0.0, 3.30, 5.18, 2.85, 0.0, 0.0])
    DIRECTION = np.array([0., 1., -1., 1., 0., 0.])
    STEP = 0.15  # degrees per 20 Hz sample
    TOL = 0.55

    def __init__(self, preview, waypoints, *, vertical_park=False):
        track = preview["compiled"]
        spans = track["phase_spans"]
        finish = "park" if vertical_park else "return"
        if (not preview["ok"] or track["control_hz"] != 20
                or [s["label"] for s in spans] != ["initial", "lift", finish]
                or any(track["grip_latch"]) or len(waypoints) != 3
                or any(wp.requested_tcp_xyz_m is None for wp in waypoints[1:])
                or waypoints[0].hold_s < .5 or min(wp.hold_s for wp in waypoints[1:]) < 1.5
                or track["duration_s"] > (34 if vertical_park else 15)):
            raise ValueError("Expected a checked, unloaded three-phase lift with scored holds")
        self.path = np.array(track["q_des"], dtype=float, copy=True)
        self.start = self.path[0].copy()
        self.first = spans[0]["end_idx"]
        self.last = spans[1]["end_idx"]
        self.goal = self.path[self.last].copy()
        travel = self.goal - self.start
        self.cap = self.SMALL_CAP
        nominal_limit = [0, 2, 3.25, 2, 0, 0]
        if vertical_park:
            xyz = np.array([phase["fk"]["jaw_xyz_m"] for phase in preview["phase_fks"]])
            if (np.linalg.norm(xyz[1] - xyz[0] - [0., 0., .040]) > .0001
                    or np.linalg.norm(xyz[2] - xyz[0]) > 1e-7):
                raise ValueError("Expected a 40 mm vertical lift and the original park")
            nominal_limit = [0, 10.5, 19., 8.7, 0, 0]
            self.cap = abs(travel) + [0., 2.05, 2.4, 1.2, 0., 0.]
        if (not np.isfinite(self.path).all()
                or np.any(self.path[:self.first+1] != self.start)
                or np.any(self.path[:, [0, 4, 5]] != self.start[[0, 4, 5]])
                or not np.array_equal(self.path[-1], self.start)
                or not np.all((travel * self.DIRECTION)[1:4] >= 0.5)
                or np.any(abs(travel) > nominal_limit)):
            raise ValueError("Unsupported lift geometry or stationary axis change")
        self.progress = (self.path[:, 2] - self.start[2]) / travel[2]
        if (np.max(abs(np.diff(self.progress))) * self.cap.max() > self.STEP
                or np.any(np.diff(self.progress[:self.last+1]) < 0)
                or np.any(np.diff(self.progress[self.last:]) > 0)):
            raise ValueError("Lift requires a slower monotonic trajectory")
        self.command = self.start.copy()
        self.integral = np.zeros(6)
        self.next_index = 1

    def observe(self, measured):
        q = np.asarray(measured, dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.any(q < np.minimum(self.start, self.goal) - self.TOL)
                or np.any(q > np.maximum(self.start, self.goal) + self.TOL)):
            raise ValueError("Measured pose outside the lift envelope")

    def step(self, index, measured):
        if index != self.next_index or index >= len(self.path):
            raise ValueError("Missing or repeated lift sample")
        self.observe(measured)
        if index <= self.first:
            cmd = self.start.copy()
        elif index <= self.last:
            desired = self.path[index]
            error = desired - measured
            # Ignore one-count chatter. Limit accumulated error independently
            # of both the speed and absolute position limits.
            self.integral = np.clip(
                self.integral + 0.1 * np.where(abs(error) > .09, error, 0.), -2.65, 2.65
            )
            lead = desired - self.start + .45 * error + self.integral
            travel = np.clip(self.DIRECTION * lead, 0., self.cap)
            cmd = self.start + self.DIRECTION * travel
        else:
            # Reverse from the command actually reached. Integral action on
            # reversal can keep driving past the original folded pose.
            cmd = self.start + self.progress[index] * (self.turn - self.start)
        self.command = np.clip(cmd, self.command - self.STEP, self.command + self.STEP)
        if np.max(abs(self.command - measured)) > 3.25:
            raise ValueError("Lift command too far ahead of encoder feedback")
        if index == self.last:
            self.turn = self.command.copy()
        self.next_index += 1
        return self.command.copy()
