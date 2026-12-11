"""Cartesian 3-axis gantry + rotary wrist yaw + vacuum suction cup adapters.

Provides a second, genuinely distinct robot morphology (prismatic XYZ in meters
+ revolute wrist yaw in radians + binary vacuum valve & pressure sensor in kPa)
to prove the action harness core has zero single-robot assumptions.

Includes:
- ``CartesianGantryMuJoCoAdapter`` (``ProofClass.SIMULATION_NOMINAL``, real MuJoCo
  physics using either a verified ``cartesian_gantry_cell`` WorldBundle.v1 +
  WorkcellDescription.v1 or an isolated built-in MJCF fallback).
- ``CartesianGantryMockHardwareAdapter`` (``ProofClass.MOCK_HARDWARE_CONFORMANCE``,
  ``AuthorityTier.MOCK_HARDWARE``, ``physical_validated=False`` — simulates
  fieldbus latency, encoder quantization, vacuum seal threshold, and injectable
  first-attempt seal loss for recovery conformance testing).
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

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

GANTRY_JOINTS: tuple[str, ...] = (
    "gantry_x",
    "gantry_y",
    "gantry_z",
    "gantry_wrist_yaw",
)
GANTRY_JOINT_UNITS: tuple[str, ...] = ("m", "m", "m", "rad")

_BUILTIN_GANTRY_MJCF = """\
<mujoco model="cartesian_gantry_cell_builtin">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 1.8" dir="0 0 -1"/>
    <geom name="worktable" type="box" pos="0 0 0.74" size="0.45 0.35 0.02"
          rgba="0.72 0.74 0.78 1" contype="1" conaffinity="1" friction="0.9 0.01 0.001"/>
    <body name="gantry_carriage" pos="0 0 0.96">
      <joint name="gantry_x" type="slide" axis="1 0 0" range="-0.30 0.30" damping="12"/>
      <joint name="gantry_y" type="slide" axis="0 1 0" range="-0.25 0.25" damping="12"/>
      <joint name="gantry_z" type="slide" axis="0 0 1" range="-0.20 0.20" damping="18"/>
      <geom name="gantry_head" type="box" size="0.032 0.032 0.025" rgba="0.2 0.35 0.65 1"
            mass="1.2" contype="1" conaffinity="1"/>
      <body name="suction_wrist" pos="0 0 -0.045">
        <joint name="gantry_wrist_yaw" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="1.5"/>
        <geom name="suction_cup" type="cylinder" size="0.014 0.012" rgba="0.15 0.15 0.18 1"
              mass="0.15" contype="1" conaffinity="1"/>
        <site name="suction_tip" pos="0 0 -0.012" size="0.004" rgba="0.9 0.2 0.2 1"/>
      </body>
    </body>
    <body name="workpiece_puck" pos="-0.10 0.02 0.775">
      <freejoint name="workpiece_puck_free"/>
      <geom name="workpiece_puck_geom" type="cylinder" size="0.022 0.015"
            rgba="0.88 0.42 0.14 1" mass="0.08" contype="1" conaffinity="1"
            friction="0.9 0.01 0.001"/>
    </body>
  </worldbody>
  <equality>
    <weld name="suction_weld" body1="suction_wrist" body2="workpiece_puck"
          relpose="0 0 -0.027 1 0 0 0" active="false"/>
  </equality>
  <actuator>
    <position name="act_gantry_x" joint="gantry_x" kp="400" kv="35" forcerange="-80 80"/>
    <position name="act_gantry_y" joint="gantry_y" kp="400" kv="35" forcerange="-80 80"/>
    <position name="act_gantry_z" joint="gantry_z" kp="600" kv="45" forcerange="-120 120"/>
    <position name="act_gantry_wrist_yaw" joint="gantry_wrist_yaw" kp="40" kv="4" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""


class CartesianGantryMuJoCoAdapter:
    """3-axis prismatic XYZ + rotary wrist yaw + vacuum suction MuJoCo adapter."""

    adapter_id: str = "cartesian_gantry_mujoco"
    adapter_version: str = "1.0.0"
    robot_id: str = "cartesian_gantry_4dof"
    morphology_family: str = "cartesian_gantry_4dof_vacuum"
    proof_class: ProofClass = ProofClass.SIMULATION_NOMINAL
    authority_tier: AuthorityTier = AuthorityTier.SIMULATION

    def __init__(
        self,
        *,
        workcell_path: Path | None = None,
        world_bundle_dir: Path | None = None,
        allow_builtin_scene_fallback: bool = True,
        control_hz: float = 25.0,
        seal_threshold_kpa: float = -55.0,
        nominal_vacuum_kpa: float = -72.0,
        simulate_first_attempt_seal_loss: bool = False,
        controller_id: str = "cartesian_gantry_vacuum_v1",
    ) -> None:
        self.workcell_path = None if workcell_path is None else Path(workcell_path)
        self.world_bundle_dir = None if world_bundle_dir is None else Path(world_bundle_dir)
        self.allow_builtin_scene_fallback = bool(allow_builtin_scene_fallback)
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.seal_threshold_kpa = float(seal_threshold_kpa)
        self.nominal_vacuum_kpa = float(nominal_vacuum_kpa)
        self.simulate_first_attempt_seal_loss = bool(simulate_first_attempt_seal_loss)
        self.controller_id = str(controller_id)

        self.backend_differences = BackendDifferences(
            sensing=(
                "Direct MuJoCo prismatic/rotary joint coordinates and synthetic vacuum pressure "
                "derived from suction-cup contact clearance; no real PLC pressure transducer noise."
            ),
            timing=(
                "Deterministic 25 Hz fixed-step MuJoCo simulation without PLC fieldbus jitter."
            ),
            actuation=(
                "Ideal MuJoCo prismatic position servos with binary weld constraint modeling "
                "vacuum suction engagement."
            ),
            uncertainty=(
                "Exact simulation workpiece coordinates; simulation conformance never validates physical hardware."
            ),
        )

        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._joint_ids: list[int] = []
        self._act_ids: list[int] = []
        self._qpos_adr: np.ndarray = np.zeros(4, dtype=int)
        self._tip_site_id: int = -1
        self._weld_eq_id: int = -1
        self._puck_body_id: int = -1
        self._puck_qpos_adr: int = -1
        self._table_z_m: float = 0.76
        self._puck_half_h_m: float = 0.015
        self._base_tip_offset_m = np.array([0.0, 0.0, 0.903], dtype=np.float64)
        self._suction_valve: int = 0
        self._vacuum_kpa: float = 0.0
        self._grasp_succeeded: bool = False
        self._lift_succeeded: bool = False
        self._slip_detected: bool = False
        self._request: PickPlaceTaskRequest | None = None
        self._initial_puck_xyz = np.zeros(3, dtype=np.float64)
        self._tracking_errors: list[np.ndarray] = []
        self._disallowed_contacts: list[str] = []
        self._step_k: int = 0
        self._sim_seal_fault_fired: bool = False

    def validate_prerequisites(
        self,
        *,
        strict_calibrated: bool = True,
        physical_auth: PhysicalExecutionAuthorization | None = None,
    ) -> RunProvenance:
        del physical_auth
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
            world_id = str(binfo["world_id"])
            bundle_sha = str(binfo["bundle_sha256"])
            mjb_sha = binfo.get("compiled_mjb_sha256")
            bundle_stale = bool(binfo["is_stale"])
            entrypoint_path = Path(binfo["entrypoint_path"])
        elif not self.allow_builtin_scene_fallback:
            raise PrerequisiteError(
                "CartesianGantryMuJoCoAdapter requires verified workcell_path or world_bundle_dir."
            )
        else:
            world_id = "cartesian_gantry_cell_builtin"

        model = (
            mujoco.MjModel.from_xml_path(str(entrypoint_path))
            if entrypoint_path is not None
            else mujoco.MjModel.from_xml_string(_BUILTIN_GANTRY_MJCF)
        )
        self._bind_model(model)

        settings = {
            "control_hz": self.control_hz,
            "seal_threshold_kpa": self.seal_threshold_kpa,
            "nominal_vacuum_kpa": self.nominal_vacuum_kpa,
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
                {"controller_id": self.controller_id, "controller_settings": settings}
            ),
            controller_settings=settings,
            actuator_model_requested=False,
            actuator_model_active=False,
            actuator_model_id=None,
            actuator_model_path=None,
            actuator_model_sha256=None,
            calibrations=tuple(cal_records),
            proof_class=self.proof_class,
            authority_tier=self.authority_tier,
            physical_authorized=False,
            physical_validated=False,
            gateway_schema_version=None,
            backend_differences=self.backend_differences,
        )

    def _bind_model(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        mujoco.mj_resetData(model, self._data)
        self._joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in GANTRY_JOINTS
        ]
        if any(j < 0 for j in self._joint_ids):
            raise PrerequisiteError(
                f"Cartesian gantry model missing required joints {GANTRY_JOINTS}."
            )
        self._qpos_adr = np.array([int(model.jnt_qposadr[j]) for j in self._joint_ids], dtype=int)
        self._act_ids = []
        for idx, jid in enumerate(self._joint_ids):
            aid = -1
            for cand in range(model.nu):
                if int(model.actuator_trnid[cand, 0]) == jid:
                    aid = cand
                    break
            if aid < 0:
                raise PrerequisiteError(f"Missing actuator for gantry joint {GANTRY_JOINTS[idx]!r}.")
            self._act_ids.append(aid)

        self._tip_site_id = -1
        for sname in ("suction_cup", "suction_tip", "tool_site", "gantry_tip"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
            if sid >= 0:
                self._tip_site_id = sid
                break
        if self._tip_site_id < 0:
            raise PrerequisiteError("Cartesian gantry model missing suction tip site.")

        self._suction_act_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "suction_valve"
        )
        self._weld_eq_id = -1
        for eq_i in range(model.neq):
            if model.eq_type[eq_i] == mujoco.mjtEq.mjEQ_WELD:
                self._weld_eq_id = eq_i
                break

        # Find workpiece body (free joint)
        self._puck_body_id = -1
        for b in range(1, model.nbody):
            jadr = int(model.body_jntadr[b])
            if jadr >= 0 and model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
                self._puck_body_id = b
                self._puck_qpos_adr = int(model.jnt_qposadr[jadr])
                for g in range(model.ngeom):
                    if int(model.geom_bodyid[g]) == b:
                        self._puck_half_h_m = float(
                            model.geom_size[g, 1]
                            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER
                            else model.geom_size[g, 2]
                        )
                        break
                break
        if self._puck_body_id < 0:
            raise PrerequisiteError("Cartesian gantry model missing manipulable free body.")

        mujoco.mj_forward(model, self._data)
        self._table_z_m = 0.0
        for tname in ("worktable", "tabletop"):
            table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tname)
            if table_id >= 0:
                self._table_z_m = float(
                    self._data.geom_xpos[table_id, 2] + model.geom_size[table_id, 2]
                )
                break

        self._base_tip_offset_m = self._data.site_xpos[self._tip_site_id].copy() - np.array(
            [
                float(self._data.qpos[self._qpos_adr[0]]),
                float(self._data.qpos[self._qpos_adr[1]]),
                float(self._data.qpos[self._qpos_adr[2]]),
            ]
        )
        self._suction_valve = 0
        self._vacuum_kpa = 0.0
        self._grasp_succeeded = False
        self._lift_succeeded = False
        self._slip_detected = False
        self._tracking_errors = []
        self._disallowed_contacts = []
        self._step_k = 0
        self._sim_seal_fault_fired = False

    def _set_weld(self, active: bool) -> None:
        assert self._data is not None and self._model is not None
        if self._suction_act_id >= 0:
            self._data.ctrl[self._suction_act_id] = 1.0 if active else 0.0
        if self._weld_eq_id >= 0:
            if active:
                # Re-sync relative pose when sealing so weld holds at contact without snapping.
                b1 = int(self._model.eq_obj1id[self._weld_eq_id])
                b2 = int(self._model.eq_obj2id[self._weld_eq_id])
                p1 = self._data.xpos[b1]
                r1 = self._data.xmat[b1].reshape(3, 3)
                p2 = self._data.xpos[b2]
                rel_pos = r1.T @ (p2 - p1)
                self._model.eq_data[self._weld_eq_id, 3:6] = rel_pos
                self._data.eq_active[self._weld_eq_id] = 1
            else:
                self._data.eq_active[self._weld_eq_id] = 0

    def _move_to_tip_xyz(
        self,
        target_tip_xyz: Sequence[float],
        *,
        yaw_rad: float = 0.0,
        duration_s: float = 0.45,
        hold_s: float = 0.10,
    ) -> None:
        assert self._model is not None and self._data is not None
        q_start = self._data.qpos[self._qpos_adr].copy()
        q_target = np.array(
            [
                float(target_tip_xyz[0]) - float(self._base_tip_offset_m[0]),
                float(target_tip_xyz[1]) - float(self._base_tip_offset_m[1]),
                float(target_tip_xyz[2]) - float(self._base_tip_offset_m[2]),
                float(yaw_rad),
            ],
            dtype=np.float64,
        )
        for i, jid in enumerate(self._joint_ids):
            lo, hi = float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1])
            q_target[i] = float(np.clip(q_target[i], lo, hi))

        move_steps = max(1, int(round(duration_s * self.control_hz)))
        hold_steps = max(0, int(round(hold_s * self.control_hz)))
        substeps = max(1, int(round(self.dt / float(self._model.opt.timestep))))

        for k in range(1, move_steps + hold_steps + 1):
            self._step_k += 1
            if k <= move_steps:
                s = k / move_steps
                w = s * s * (3.0 - 2.0 * s)
                q_des = q_start + w * (q_target - q_start)
            else:
                q_des = q_target.copy()
            self._data.ctrl[self._act_ids] = q_des
            for _ in range(substeps):
                mujoco.mj_step(self._model, self._data)
            q_meas = self._data.qpos[self._qpos_adr].copy()
            self._tracking_errors.append(q_des - q_meas)

    def observe(self, phase_hint: str = "observe") -> ObservationContract:
        assert self._data is not None
        q = self._data.qpos[self._qpos_adr]
        tip = self._data.site_xpos[self._tip_site_id]
        targets: dict[str, dict[str, Any]] = {}
        if self._request is not None and self._puck_body_id >= 0:
            p = self._data.xpos[self._puck_body_id]
            targets[self._request.object_id] = {
                "xyz_m": [round(float(v), 5) for v in p],
                "uncertainty_m": 0.0005,
                "detector_status": "sim_ground_truth",
                "skipped_reason": None,
            }
        return ObservationContract(
            timestamp_s=float(self._data.time),
            clock_domain="mujoco_sim_time_s",
            joint_names=GANTRY_JOINTS,
            joint_positions=tuple(float(v) for v in q),
            joint_velocities=None,
            joint_efforts=None,
            joint_units=GANTRY_JOINT_UNITS,
            end_effector_pose_m=tuple(float(v) for v in tip),
            end_effector_axis=(0.0, 0.0, -1.0),
            gripper_state={
                "kind": "suction",
                "suction_valve": self._suction_valve,
                "engaged": self._vacuum_kpa <= self.seal_threshold_kpa,
                "latched": self._vacuum_kpa <= self.seal_threshold_kpa,
                "width_or_pressure": float(self._vacuum_kpa),
                "units": "kPa",
                "contact_detected": self._vacuum_kpa <= self.seal_threshold_kpa,
            },
            target_estimates=targets,
            sensor_health={"phase_hint": phase_hint, "vacuum_sensor_ok": True},
            safety_state={
                "disallowed_contacts": len(self._disallowed_contacts),
                "torque_enabled": True,
                "limits_ok": True,
                "emergency_stop": False,
            },
        )

    def plan(
        self, obs: ObservationContract, request: PickPlaceTaskRequest
    ) -> AdapterActionPlan:
        del obs
        assert self._model is not None and self._data is not None
        self._request = request
        # Stage workpiece puck at requested pick XY on worktable.
        self._set_weld(False)
        puck_z0 = self._table_z_m + self._puck_half_h_m + 0.0005
        self._data.qpos[self._puck_qpos_adr : self._puck_qpos_adr + 3] = [
            float(request.pick_pose_hint_m[0]),
            float(request.pick_pose_hint_m[1]),
            puck_z0,
        ]
        self._data.qpos[self._puck_qpos_adr + 3 : self._puck_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self._data.qvel[:] = 0.0
        for _ in range(15):
            mujoco.mj_step(self._model, self._data)
        self._initial_puck_xyz = self._data.xpos[self._puck_body_id].copy()

        phases = (
            {"stage": "approach_above_puck", "clearance_m": request.approach_clearance_m},
            {"stage": "suction_seal", "valve": 1, "seal_threshold_kpa": self.seal_threshold_kpa},
            {"stage": "lift_puck", "lift_height_m": request.lift_height_m},
            {"stage": "carry_and_release", "target_xyz_m": list(request.place_pose_target_m)},
        )
        return AdapterActionPlan(
            plan_id=f"gantry_mujoco_plan_{request.task_id}",
            adapter_id=self.adapter_id,
            robot_id=self.robot_id,
            task_sha256=request.sha256,
            phases=phases,
            expected_duration_s=3.5,
            metadata={"table_z_m": self._table_z_m},
        )

    def approach(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        assert self._request is not None and self._data is not None
        t0 = time.monotonic()
        puck = self._data.xpos[self._puck_body_id].copy()
        top_z = float(puck[2] + self._puck_half_h_m)
        above = [float(puck[0]), float(puck[1]), top_z + float(self._request.approach_clearance_m)]
        contact_z = [float(puck[0]), float(puck[1]), top_z + 0.001]
        self._move_to_tip_xyz(above, duration_s=0.60, hold_s=0.15)
        self._move_to_tip_xyz(contact_z, duration_s=0.50, hold_s=0.20)
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.APPROACH,
            ok=True,
            status="approached",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Positioned suction cup over workpiece (attempt {attempt}).",
        )

    def grasp(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        assert self._data is not None
        t0 = time.monotonic()
        self._suction_valve = 1
        tip = self._data.site_xpos[self._tip_site_id]
        puck = self._data.xpos[self._puck_body_id]
        xy_dist = float(np.linalg.norm((tip - puck)[:2]))
        z_gap = float(tip[2] - (puck[2] + self._puck_half_h_m))
        if self.simulate_first_attempt_seal_loss and attempt == 0 and not self._sim_seal_fault_fired:
            self._sim_seal_fault_fired = True
            self._vacuum_kpa = -18.0
            self._set_weld(False)
            sealed = False
        elif xy_dist <= 0.015 and -0.008 <= z_gap <= 0.012:
            self._vacuum_kpa = self.nominal_vacuum_kpa
            self._set_weld(True)
            sealed = self._vacuum_kpa <= self.seal_threshold_kpa
        else:
            self._vacuum_kpa = -10.0
            self._set_weld(False)
            sealed = False
        self._grasp_succeeded = sealed
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.GRASP,
            ok=sealed,
            status="vacuum_sealed" if sealed else "vacuum_seal_failed",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=(
                f"Vacuum sealed at {self._vacuum_kpa:.1f} kPa."
                if sealed
                else f"Vacuum seal failed ({self._vacuum_kpa:.1f} kPa > {self.seal_threshold_kpa:.1f} kPa)."
            ),
            failure_code=None if sealed else "grasp_failed",
            metrics={"vacuum_pressure_kpa": self._vacuum_kpa, "suction_valve": self._suction_valve},
        )

    def lift(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None and self._data is not None
        t0 = time.monotonic()
        tip = self._data.site_xpos[self._tip_site_id].copy()
        lift_target = [float(tip[0]), float(tip[1]), float(tip[2] + self._request.lift_height_m)]
        self._move_to_tip_xyz(lift_target, duration_s=0.50, hold_s=0.20)
        gain_m = float(self._data.xpos[self._puck_body_id, 2] - self._initial_puck_xyz[2])
        lifted = gain_m >= 0.5 * float(self._request.lift_height_m)
        self._lift_succeeded = lifted
        self._slip_detected = not lifted
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.LIFT,
            ok=lifted,
            status="lifted" if lifted else "object_slip",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Lifted workpiece +{gain_m*1000.0:.1f} mm.",
            failure_code=None if lifted else "object_slip",
            metrics={"lift_gain_m": round(gain_m, 4), "slip_detected": self._slip_detected},
        )

    def place(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None and self._data is not None
        t0 = time.monotonic()
        req = self._request
        top_place_z = self._table_z_m + 2.0 * self._puck_half_h_m + 0.002
        above_place = [
            float(req.place_pose_target_m[0]),
            float(req.place_pose_target_m[1]),
            top_place_z + float(req.lift_height_m),
        ]
        at_place = [
            float(req.place_pose_target_m[0]),
            float(req.place_pose_target_m[1]),
            top_place_z,
        ]
        self._move_to_tip_xyz(above_place, duration_s=0.65, hold_s=0.15)
        self._move_to_tip_xyz(at_place, duration_s=0.50, hold_s=0.20)
        # Vent vacuum valve -> detach weld & retreat
        self._suction_valve = 0
        self._vacuum_kpa = 0.0
        self._set_weld(False)
        self._move_to_tip_xyz(above_place, duration_s=0.45, hold_s=0.20)
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.PLACE,
            ok=True,
            status="placed_and_vented",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message="Placed workpiece and vented vacuum valve.",
        )

    def recover(
        self, plan: AdapterActionPlan, failure: PhaseOutcome, attempt: int
    ) -> PhaseOutcome:
        del plan
        assert self._data is not None
        t0 = time.monotonic()
        self._suction_valve = 0
        self._vacuum_kpa = 0.0
        self._set_weld(False)
        tip = self._data.site_xpos[self._tip_site_id].copy()
        self._move_to_tip_xyz([float(tip[0]), float(tip[1]), float(tip[2] + 0.05)], duration_s=0.25, hold_s=0.08)
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.RECOVERY,
            ok=True,
            status="vacuum_vented_and_retracted",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Recovered from {failure.failure_code} on attempt {attempt}: vented vacuum and retracted.",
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
        final_p = self._data.xpos[self._puck_body_id].copy()
        target_xy = np.asarray(self._request.place_pose_target_m[:2], dtype=np.float64)
        err_m = float(np.linalg.norm(final_p[:2] - target_xy))
        disp_m = float(np.linalg.norm(final_p[:2] - self._initial_puck_xyz[:2]))
        ok = (
            self._grasp_succeeded
            and self._lift_succeeded
            and not self._slip_detected
            and err_m <= self._request.place_tolerance_m
        )
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.VERIFY,
            ok=ok,
            status="verified" if ok else "verification_failed",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Final workpiece error={err_m*1000.0:.2f} mm.",
            failure_code=None if ok else "placement_out_of_tolerance",
            metrics={
                "placement_error_m": err_m,
                "placement_error_mm": round(err_m * 1000.0, 3),
                "target_displacement_m": disp_m,
            },
        )

    def safe_finalize(self) -> PhaseOutcome:
        t0 = time.monotonic()
        if self._model is not None and self._data is not None:
            self._suction_valve = 0
            self._vacuum_kpa = 0.0
            self._set_weld(False)
            self._move_to_tip_xyz([0.0, 0.0, float(self._base_tip_offset_m[2])], duration_s=0.30, hold_s=0.05)
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.COMPLETE,
            ok=True,
            status="safe_finalized_home",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message="Vented suction valve and returned gantry to safe home pose.",
        )

    def collect_metrics(
        self, phases: Sequence[PhaseOutcome], verify_outcome: PhaseOutcome
    ) -> TrialMetrics:
        err_m = verify_outcome.metrics.get("placement_error_m")
        err_mm = None if err_m is None else round(float(err_m) * 1000.0, 3)
        disp_m = verify_outcome.metrics.get("target_displacement_m")
        per_j_rmse: dict[str, float] = {}
        per_j_max: dict[str, float] = {}
        xyz_rmse_mm: float | None = None
        if self._tracking_errors:
            arr = np.asarray(self._tracking_errors, dtype=np.float64)
            xyz_rmse_mm = float(np.sqrt(np.mean(arr[:, :3] ** 2)) * 1000.0)
            for i, jn in enumerate(GANTRY_JOINTS):
                per_j_rmse[jn] = round(float(np.sqrt(np.mean(arr[:, i] ** 2))), 6)
                per_j_max[jn] = round(float(np.max(np.abs(arr[:, i]))), 6)
        phase_durs: dict[str, float] = {}
        recovery_count = 0
        for p in phases:
            phase_durs[p.phase.value] = round(
                phase_durs.get(p.phase.value, 0.0) + float(p.duration_s), 5
            )
            if p.phase == LifecyclePhase.RECOVERY:
                recovery_count += 1
        return TrialMetrics(
            grasp_succeeded=self._grasp_succeeded,
            lift_succeeded=self._lift_succeeded,
            slip_detected=self._slip_detected,
            placement_error_m=None if err_m is None else float(err_m),
            placement_error_mm=err_mm,
            target_displacement_m=None if disp_m is None else float(disp_m),
            disallowed_contacts=len(self._disallowed_contacts),
            emergency_stops=0,
            human_intervention=False,
            tracking_primary_rmse=xyz_rmse_mm,
            tracking_primary_units="mm",
            per_joint_rmse=per_j_rmse,
            per_joint_max_abs=per_j_max,
            visual_servo_attempts=0,
            visual_servo_skipped_reasons=(),
            uncertainty_mm=0.5,
            duration_s=float(self._step_k * self.dt),
            phase_durations_s=phase_durs,
            recovery_attempts=recovery_count,
        )


class CartesianGantryMockHardwareAdapter:
    """Mock hardware adapter for 4-DOF Cartesian gantry + vacuum suction.

    Models fieldbus latency, encoder quantization, vacuum pressure seal threshold,
    and injectable first-attempt seal-loss recovery with ``AuthorityTier.MOCK_HARDWARE``,
    ``ProofClass.MOCK_HARDWARE_CONFORMANCE``, and ``physical_validated=False``.
    """

    adapter_id: str = "cartesian_gantry_mock_hw"
    adapter_version: str = "1.0.0"
    robot_id: str = "cartesian_gantry_4dof_mock"
    morphology_family: str = "cartesian_gantry_4dof_vacuum"
    proof_class: ProofClass = ProofClass.MOCK_HARDWARE_CONFORMANCE
    authority_tier: AuthorityTier = AuthorityTier.MOCK_HARDWARE

    def __init__(
        self,
        *,
        calibration_path: Path | None = None,
        expected_calibration_sha256: str | None = None,
        stale_calibration: bool = False,
        bus_latency_ms: float = 12.0,
        encoder_step_m: float = 0.0001,
        yaw_step_rad: float = 0.001,
        seal_threshold_kpa: float = -55.0,
        nominal_vacuum_kpa: float = -74.0,
        inject_first_attempt_seal_loss: bool = False,
        controller_id: str = "cartesian_gantry_mock_plc_v1",
    ) -> None:
        self.calibration_path = None if calibration_path is None else Path(calibration_path)
        self.expected_calibration_sha256 = expected_calibration_sha256
        self.stale_calibration = bool(stale_calibration)
        self.bus_latency_ms = float(bus_latency_ms)
        self.encoder_step_m = float(encoder_step_m)
        self.yaw_step_rad = float(yaw_step_rad)
        self.seal_threshold_kpa = float(seal_threshold_kpa)
        self.nominal_vacuum_kpa = float(nominal_vacuum_kpa)
        self.inject_first_attempt_seal_loss = bool(inject_first_attempt_seal_loss)
        self.controller_id = str(controller_id)

        self.backend_differences = BackendDifferences(
            sensing=(
                f"Quantized mock encoders ({self.encoder_step_m*1000:.2f} mm, {self.yaw_step_rad:.3f} rad) "
                "and synthetic vacuum pressure transducer; no physical sensors or cameras."
            ),
            timing=(
                f"Simulated {self.bus_latency_ms:.1f} ms fieldbus latency without real PLC clock or OS scheduling."
            ),
            actuation=(
                "In-memory mock servo/vacuum valve state machine; zero electrical current, inertia, or real contact."
            ),
            uncertainty=(
                "Mock hardware conformance tests interface and recovery logic only; physical_validated is strictly False."
            ),
        )

        self._q = np.array([0.0, 0.0, 0.90, 0.0], dtype=np.float64)
        self._object_xyz = np.array([0.0, 0.0, 0.775], dtype=np.float64)
        self._initial_object_xyz = self._object_xyz.copy()
        self._held: bool = False
        self._suction_valve: int = 0
        self._vacuum_kpa: float = 0.0
        self._grasp_succeeded: bool = False
        self._lift_succeeded: bool = False
        self._slip_detected: bool = False
        self._seal_fault_injected: bool = False
        self._tracking_errors: list[np.ndarray] = []
        self._request: PickPlaceTaskRequest | None = None
        self._sim_time_s: float = 0.0

    def _quantize(self, q: np.ndarray) -> np.ndarray:
        out = q.copy()
        out[:3] = np.round(out[:3] / self.encoder_step_m) * self.encoder_step_m
        out[3] = round(float(out[3]) / self.yaw_step_rad) * self.yaw_step_rad
        return out

    def validate_prerequisites(
        self,
        *,
        strict_calibrated: bool = True,
        physical_auth: PhysicalExecutionAuthorization | None = None,
    ) -> RunProvenance:
        del physical_auth
        if self.stale_calibration and strict_calibrated:
            raise PrerequisiteError(
                "Mock gantry calibration marked stale; refusing execution under strict_calibrated=True."
            )
        cal_records: list[CalibrationRecord] = []
        if self.calibration_path is not None:
            if not self.calibration_path.is_file():
                raise PrerequisiteError(
                    f"Mock gantry calibration missing on disk: {self.calibration_path}"
                )
            live_sha = sha256_file(self.calibration_path)
            if (
                self.expected_calibration_sha256 is not None
                and live_sha != self.expected_calibration_sha256
            ):
                raise PrerequisiteError(
                    f"Mock gantry calibration SHA-256 mismatch: expected {self.expected_calibration_sha256}, got {live_sha}"
                )
            cal_records.append(
                CalibrationRecord(
                    calibration_id="gantry_homing_table",
                    kind="homing_and_vacuum_cal",
                    path=str(self.calibration_path.resolve()),
                    sha256=live_sha,
                    calibrated_utc=None,
                    status="verified",
                    required=True,
                    fresh=True,
                )
            )
        else:
            synth = {
                "encoder_step_m": self.encoder_step_m,
                "yaw_step_rad": self.yaw_step_rad,
                "seal_threshold_kpa": self.seal_threshold_kpa,
            }
            cal_records.append(
                CalibrationRecord(
                    calibration_id="gantry_mock_inline_cal",
                    kind="homing_and_vacuum_cal",
                    path=None,
                    sha256=sha256_of(synth),
                    calibrated_utc=None,
                    status="verified_inline_mock",
                    required=True,
                    fresh=not self.stale_calibration,
                )
            )

        settings = {
            "bus_latency_ms": self.bus_latency_ms,
            "encoder_step_m": self.encoder_step_m,
            "yaw_step_rad": self.yaw_step_rad,
            "seal_threshold_kpa": self.seal_threshold_kpa,
            "inject_first_attempt_seal_loss": self.inject_first_attempt_seal_loss,
        }
        return RunProvenance(
            world_id="cartesian_gantry_mock_cell",
            world_bundle_sha256=None,
            compiled_mjb_sha256=None,
            world_bundle_stale=None,
            workcell_id="cartesian_gantry_mock_workcell",
            workcell_sha256=sha256_of({"mock_workcell": settings}),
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
                {"controller_id": self.controller_id, "controller_settings": settings}
            ),
            controller_settings=settings,
            actuator_model_requested=False,
            actuator_model_active=False,
            actuator_model_id=None,
            actuator_model_path=None,
            actuator_model_sha256=None,
            calibrations=tuple(cal_records),
            proof_class=self.proof_class,
            authority_tier=self.authority_tier,
            physical_authorized=False,
            physical_validated=False,
            gateway_schema_version=None,
            backend_differences=self.backend_differences,
        )

    def _move_mock(self, target_xyz: Sequence[float], yaw_rad: float = 0.0, duration_s: float = 0.25) -> None:
        target = np.array(
            [float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]), float(yaw_rad)],
            dtype=np.float64,
        )
        # Simulate encoder quantization & slight bus-lag settling residual (~0.3 mm).
        quantized = self._quantize(target + np.array([0.0002, -0.0002, 0.0001, 0.0]))
        self._tracking_errors.append(target - quantized)
        self._q = quantized
        if self._held:
            self._object_xyz = self._q[:3].copy()
        self._sim_time_s += duration_s + (self.bus_latency_ms / 1000.0)

    def observe(self, phase_hint: str = "observe") -> ObservationContract:
        targets: dict[str, dict[str, Any]] = {}
        if self._request is not None:
            targets[self._request.object_id] = {
                "xyz_m": [round(float(v), 5) for v in self._object_xyz],
                "uncertainty_m": self.encoder_step_m * 3.0,
                "detector_status": "mock_fixture_sensor",
                "skipped_reason": None,
            }
        return ObservationContract(
            timestamp_s=self._sim_time_s,
            clock_domain="mock_plc_clock_s",
            joint_names=GANTRY_JOINTS,
            joint_positions=tuple(float(v) for v in self._q),
            joint_velocities=(0.0, 0.0, 0.0, 0.0),
            joint_efforts=None,
            joint_units=GANTRY_JOINT_UNITS,
            end_effector_pose_m=tuple(float(v) for v in self._q[:3]),
            end_effector_axis=(0.0, 0.0, -1.0),
            gripper_state={
                "kind": "suction",
                "suction_valve": self._suction_valve,
                "engaged": self._vacuum_kpa <= self.seal_threshold_kpa,
                "latched": self._held,
                "width_or_pressure": float(self._vacuum_kpa),
                "units": "kPa",
                "contact_detected": self._vacuum_kpa <= self.seal_threshold_kpa,
            },
            target_estimates=targets,
            sensor_health={"phase_hint": phase_hint, "bus_latency_ms": self.bus_latency_ms},
            safety_state={
                "disallowed_contacts": 0,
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
        self._object_xyz = np.asarray(request.pick_pose_hint_m, dtype=np.float64).copy()
        self._initial_object_xyz = self._object_xyz.copy()
        self._held = False
        self._grasp_succeeded = False
        self._lift_succeeded = False
        self._slip_detected = False
        self._seal_fault_injected = False
        self._tracking_errors = []
        self._sim_time_s = 0.0
        return AdapterActionPlan(
            plan_id=f"gantry_mock_plan_{request.task_id}",
            adapter_id=self.adapter_id,
            robot_id=self.robot_id,
            task_sha256=request.sha256,
            phases=(
                {"stage": "approach", "target_xyz_m": list(request.pick_pose_hint_m)},
                {"stage": "vacuum_grasp", "seal_threshold_kpa": self.seal_threshold_kpa},
                {"stage": "lift", "lift_height_m": request.lift_height_m},
                {"stage": "place", "target_xyz_m": list(request.place_pose_target_m)},
            ),
            expected_duration_s=1.8,
        )

    def approach(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        assert self._request is not None
        p = self._object_xyz
        self._move_mock([p[0], p[1], p[2] + self._request.approach_clearance_m], duration_s=0.20)
        self._move_mock([p[0], p[1], p[2]], duration_s=0.15)
        return PhaseOutcome(
            phase=LifecyclePhase.APPROACH,
            ok=True,
            status="approached",
            started_s=0.0,
            ended_s=0.35,
            duration_s=0.35,
            message=f"Mock gantry descended to workpiece on attempt {attempt}.",
        )

    def grasp(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        self._suction_valve = 1
        self._sim_time_s += 0.12 + (self.bus_latency_ms / 1000.0)
        if self.inject_first_attempt_seal_loss and attempt == 0 and not self._seal_fault_injected:
            self._seal_fault_injected = True
            self._vacuum_kpa = -22.0
            self._held = False
            self._grasp_succeeded = False
            return PhaseOutcome(
                phase=LifecyclePhase.GRASP,
                ok=False,
                status="vacuum_seal_lost",
                started_s=0.0,
                ended_s=0.12,
                duration_s=0.12,
                message="Injected first-attempt vacuum seal loss (-22.0 kPa > -55.0 kPa threshold).",
                failure_code="grasp_failed",
                metrics={"vacuum_pressure_kpa": self._vacuum_kpa},
            )
        self._vacuum_kpa = self.nominal_vacuum_kpa
        self._held = True
        self._grasp_succeeded = True
        return PhaseOutcome(
            phase=LifecyclePhase.GRASP,
            ok=True,
            status="vacuum_sealed",
            started_s=0.0,
            ended_s=0.12,
            duration_s=0.12,
            message=f"Mock vacuum sealed at {self._vacuum_kpa:.1f} kPa.",
            metrics={"vacuum_pressure_kpa": self._vacuum_kpa},
        )

    def lift(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None
        target = [self._q[0], self._q[1], self._q[2] + self._request.lift_height_m]
        self._move_mock(target, duration_s=0.25)
        self._lift_succeeded = self._held and (self._vacuum_kpa <= self.seal_threshold_kpa)
        self._slip_detected = not self._lift_succeeded
        return PhaseOutcome(
            phase=LifecyclePhase.LIFT,
            ok=self._lift_succeeded,
            status="lifted" if self._lift_succeeded else "object_slip",
            started_s=0.0,
            ended_s=0.25,
            duration_s=0.25,
            message="Mock gantry lifted workpiece with stable vacuum.",
            metrics={"slip_detected": self._slip_detected, "vacuum_pressure_kpa": self._vacuum_kpa},
        )

    def place(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None
        p = self._request.place_pose_target_m
        self._move_mock([p[0], p[1], p[2] + self._request.lift_height_m], duration_s=0.30)
        self._move_mock([p[0], p[1], p[2]], duration_s=0.20)
        self._suction_valve = 0
        self._vacuum_kpa = 0.0
        self._held = False
        self._move_mock([p[0], p[1], p[2] + self._request.approach_clearance_m], duration_s=0.20)
        return PhaseOutcome(
            phase=LifecyclePhase.PLACE,
            ok=True,
            status="placed_and_vented",
            started_s=0.0,
            ended_s=0.70,
            duration_s=0.70,
            message="Mock gantry placed workpiece and vented vacuum.",
        )

    def recover(
        self, plan: AdapterActionPlan, failure: PhaseOutcome, attempt: int
    ) -> PhaseOutcome:
        del plan
        self._suction_valve = 0
        self._vacuum_kpa = 0.0
        self._held = False
        self._move_mock([self._q[0], self._q[1], self._q[2] + 0.05], duration_s=0.20)
        return PhaseOutcome(
            phase=LifecyclePhase.RECOVERY,
            ok=True,
            status="vacuum_vented_and_reseated",
            started_s=0.0,
            ended_s=0.20,
            duration_s=0.20,
            message=f"Recovered from {failure.failure_code} (attempt {attempt}); ready for retry.",
        )

    def verify(
        self,
        plan: AdapterActionPlan,
        initial_obs: ObservationContract,
        final_obs: ObservationContract,
    ) -> PhaseOutcome:
        del plan, initial_obs, final_obs
        assert self._request is not None
        target_xy = np.asarray(self._request.place_pose_target_m[:2], dtype=np.float64)
        err_m = float(np.linalg.norm(self._object_xyz[:2] - target_xy))
        disp_m = float(np.linalg.norm(self._object_xyz[:2] - self._initial_object_xyz[:2]))
        ok = self._grasp_succeeded and self._lift_succeeded and err_m <= self._request.place_tolerance_m
        return PhaseOutcome(
            phase=LifecyclePhase.VERIFY,
            ok=ok,
            status="verified" if ok else "verification_failed",
            started_s=0.0,
            ended_s=0.01,
            duration_s=0.01,
            message=f"Mock placement error={err_m*1000.0:.2f} mm.",
            failure_code=None if ok else "placement_out_of_tolerance",
            metrics={
                "placement_error_m": err_m,
                "placement_error_mm": round(err_m * 1000.0, 3),
                "target_displacement_m": disp_m,
            },
        )

    def safe_finalize(self) -> PhaseOutcome:
        self._suction_valve = 0
        self._vacuum_kpa = 0.0
        self._held = False
        self._move_mock([0.0, 0.0, 0.90], duration_s=0.15)
        return PhaseOutcome(
            phase=LifecyclePhase.COMPLETE,
            ok=True,
            status="safe_finalized_disarmed",
            started_s=0.0,
            ended_s=0.15,
            duration_s=0.15,
            message="Mock gantry vented vacuum and returned to safe home.",
        )

    def collect_metrics(
        self, phases: Sequence[PhaseOutcome], verify_outcome: PhaseOutcome
    ) -> TrialMetrics:
        err_m = verify_outcome.metrics.get("placement_error_m")
        err_mm = None if err_m is None else round(float(err_m) * 1000.0, 3)
        disp_m = verify_outcome.metrics.get("target_displacement_m")
        per_j_rmse: dict[str, float] = {}
        per_j_max: dict[str, float] = {}
        xyz_rmse_mm: float | None = None
        if self._tracking_errors:
            arr = np.asarray(self._tracking_errors, dtype=np.float64)
            xyz_rmse_mm = float(np.sqrt(np.mean(arr[:, :3] ** 2)) * 1000.0)
            for i, jn in enumerate(GANTRY_JOINTS):
                per_j_rmse[jn] = round(float(np.sqrt(np.mean(arr[:, i] ** 2))), 6)
                per_j_max[jn] = round(float(np.max(np.abs(arr[:, i]))), 6)
        phase_durs: dict[str, float] = {}
        recovery_count = 0
        for p in phases:
            phase_durs[p.phase.value] = round(
                phase_durs.get(p.phase.value, 0.0) + float(p.duration_s), 5
            )
            if p.phase == LifecyclePhase.RECOVERY:
                recovery_count += 1
        return TrialMetrics(
            grasp_succeeded=self._grasp_succeeded,
            lift_succeeded=self._lift_succeeded,
            slip_detected=self._slip_detected,
            placement_error_m=None if err_m is None else float(err_m),
            placement_error_mm=err_mm,
            target_displacement_m=None if disp_m is None else float(disp_m),
            disallowed_contacts=0,
            emergency_stops=0,
            human_intervention=False,
            tracking_primary_rmse=xyz_rmse_mm,
            tracking_primary_units="mm",
            per_joint_rmse=per_j_rmse,
            per_joint_max_abs=per_j_max,
            visual_servo_attempts=0,
            visual_servo_skipped_reasons=(),
            uncertainty_mm=round(self.encoder_step_m * 3000.0, 3),
            duration_s=round(self._sim_time_s, 4),
            phase_durations_s=phase_durs,
            recovery_attempts=recovery_count,
        )
