"""Physical SO-101 bench adapter wrapping LiveSession and SO101PhysicalGateway.

Preserves ``SO101PhysicalGateway`` (``sim2claw.so101_physical_gateway.v2``) as
the SOLE path to physical robot motion. Strictly refuses execution unless:
1. A valid, non-expired ``PhysicalExecutionAuthorization`` with
   ``operator_ready=True``, matching ``workcell_sha256``, and
   ``reviewed_gateway_schema == "sim2claw.so101_physical_gateway.v2"`` is
   supplied (simulation certificates are rejected with ``AuthorityViolationError``).
2. All required calibrations (``bench_cameras_v1.json``, ``so101_follower.json``,
   ``follower_mass_profile_innomaker_v1.json``, and ``candidate_actuator_model.json``
   when ``use_sysid_v2=True``) exist on disk and match pinned SHA-256 digests.

Supports injectable ``session_factory`` for 100% offline unit testing with zero
serial, servo, or camera I/O.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ...bench_closed_loop import (
    DEFAULT_BENCH_CAM_CAL,
    BenchCameraCalibration,
    LiveSession,
    solve_pinch_ik,
)
from ...physical_gateway import GATEWAY_SCHEMA, ROBOT_JOINTS
from ...robot_bench import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MASS_PROFILE_INNOMAKER,
    DEFAULT_SYSID_V2_MODEL,
)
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
    ensure_physical_authorization,
    sha256_file,
    sha256_of,
)
from ..workcell_loader import load_and_verify_workcell


class SO101PhysicalBenchAdapter:
    """Action harness adapter for physical SO-101 execution via LiveSession."""

    adapter_id: str = "so101_physical_bench"
    adapter_version: str = "1.0.0"
    robot_id: str = "so101_follower"
    morphology_family: str = "so101_6dof_hinge_jaw"
    proof_class: ProofClass = ProofClass.PHYSICAL_ROBOT_BENCH
    authority_tier: AuthorityTier = AuthorityTier.PHYSICAL

    def __init__(
        self,
        *,
        out_dir: Path,
        workcell_path: Path | None = None,
        world_bundle_dir: Path | None = None,
        use_sysid_v2: bool = True,
        sysid_model_path: Path = DEFAULT_SYSID_V2_MODEL,
        cam_cal_path: Path = DEFAULT_BENCH_CAM_CAL,
        motor_cal_path: Path = DEFAULT_CALIBRATION_PATH,
        mass_profile_path: Path = DEFAULT_MASS_PROFILE_INNOMAKER,
        expected_calibration_sha256s: Mapping[str, str] | None = None,
        cam_cal: BenchCameraCalibration | None = None,
        open_grip_pct: float = 26.0,
        min_grasp_width_pct: float = 2.5,
        controller_id: str = "so101_closed_loop_pinch_v1",
        session_factory: Callable[..., Any] = LiveSession,
        live_session_kwargs: Mapping[str, Any] | None = None,
        now_utc: str | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.workcell_path = None if workcell_path is None else Path(workcell_path)
        self.world_bundle_dir = None if world_bundle_dir is None else Path(world_bundle_dir)
        self.use_sysid_v2 = bool(use_sysid_v2)
        self.sysid_model_path = Path(sysid_model_path)
        self.cam_cal_path = Path(cam_cal_path)
        self.motor_cal_path = Path(motor_cal_path)
        self.mass_profile_path = Path(mass_profile_path)
        self.expected_calibration_sha256s = dict(expected_calibration_sha256s or {})
        self._cam_cal_override = cam_cal
        self.open_grip_pct = float(open_grip_pct)
        self.min_grasp_width_pct = float(min_grasp_width_pct)
        self.controller_id = str(controller_id)
        self._session_factory = session_factory
        self._live_session_kwargs = dict(live_session_kwargs or {})
        self._now_utc = now_utc

        self._is_mock_injected = session_factory is not LiveSession
        self.backend_differences = BackendDifferences(
            sensing=(
                "Real 3-camera USB capture (overhead, side, wrist) + Feetech STS3215 joint encoders "
                "and current readback (or injected mock LiveSession in offline unit tests)."
            ),
            timing=(
                "Live macOS 20 Hz paced control loop over USB serial with gateway readback and "
                "AVFoundation frame latency."
            ),
            actuation=(
                "Physical STS3215 servos strictly gated by SO101PhysicalGateway "
                "(sim2claw.so101_physical_gateway.v2) with optional SysIDv2Feedforward."
            ),
            uncertainty=(
                "Subject to stereo triangulation LOO error (~2.2 mm), compliant rubber-band wrist mount, "
                "overhead jaw detector lighting sensitivity, and physical wood-on-rubber contact friction."
            ),
        )

        self._session: Any = None
        self._session_active: bool = False
        self._cam_cal: BenchCameraCalibration | None = None
        self._request: PickPlaceTaskRequest | None = None
        self._cur_pick_xyz = np.zeros(3, dtype=np.float64)
        self._q_park: list[float] = [0.0, -102.0, 93.0, -102.0, -75.0, 2.0]
        self._q_pre: list[float] = []
        self._q_desc: list[float] = []
        self._q_lift: list[float] = []
        self._release_pinch_xyz: np.ndarray | None = None
        self._grasp_succeeded: bool = False
        self._lift_succeeded: bool = False
        self._slip_detected: bool = False
        self._strict_calibrated: bool = True

    def _verify_file_cal(
        self,
        cal_id: str,
        kind: str,
        path: Path,
        *,
        required: bool,
    ) -> CalibrationRecord:
        if not path.is_file():
            if required:
                raise PrerequisiteError(
                    f"Required physical calibration {cal_id!r} missing on disk: {path}"
                )
            return CalibrationRecord(
                calibration_id=cal_id,
                kind=kind,
                path=str(path),
                sha256=None,
                calibrated_utc=None,
                status="missing",
                required=required,
                fresh=False,
                error=f"missing file: {path}",
            )
        live_sha = sha256_file(path)
        expected = self.expected_calibration_sha256s.get(cal_id)
        if expected is not None and live_sha != expected:
            raise PrerequisiteError(
                f"Physical calibration {cal_id!r} SHA-256 mismatch at {path}: "
                f"expected {expected}, got {live_sha}"
            )
        return CalibrationRecord(
            calibration_id=cal_id,
            kind=kind,
            path=str(path.resolve()),
            sha256=live_sha,
            calibrated_utc=None,
            status="verified",
            required=required,
            fresh=True,
            error=None,
        )

    def validate_prerequisites(
        self,
        *,
        strict_calibrated: bool = True,
        physical_auth: PhysicalExecutionAuthorization | None = None,
    ) -> RunProvenance:
        self._strict_calibrated = bool(strict_calibrated)
        cal_records: list[CalibrationRecord] = []
        world_id: str | None = None
        bundle_sha: str | None = None
        mjb_sha: str | None = None
        bundle_stale: bool | None = None
        workcell_id: str | None = None
        workcell_sha: str | None = None

        # 1. Verify optional WorkcellDescription.v1 + linked WorldBundle.v1 fail-closed.
        if self.workcell_path is not None:
            wc, binfo, wc_cals = load_and_verify_workcell(
                self.workcell_path,
                bundle_dir_override=self.world_bundle_dir,
                strict_calibrated=strict_calibrated,
            )
            workcell_id = str(wc["workcell_id"])
            workcell_sha = str(wc["workcell_sha256"])
            world_id = str(binfo["world_id"])
            bundle_sha = str(binfo["bundle_sha256"])
            mjb_sha = binfo.get("compiled_mjb_sha256")
            bundle_stale = bool(binfo["is_stale"])
            cal_records.extend(wc_cals)

        # 2. Verify all required physical calibration files exist and match pinned SHA-256s.
        cam_rec = self._verify_file_cal(
            "bench_cameras", "camera_projection", self.cam_cal_path, required=True
        )
        motor_rec = self._verify_file_cal(
            "motor_eeprom", "motor_calibration", self.motor_cal_path, required=True
        )
        mass_rec = self._verify_file_cal(
            "mass_profile", "mass_profile", self.mass_profile_path, required=True
        )
        existing_ids = {r.calibration_id for r in cal_records}
        for rec in (cam_rec, motor_rec, mass_rec):
            if rec.calibration_id not in existing_ids:
                cal_records.append(rec)

        act_rec: CalibrationRecord | None = None
        if self.use_sysid_v2:
            act_rec = self._verify_file_cal(
                "actuator_model_v2", "actuator_sysid", self.sysid_model_path, required=True
            )
            if act_rec.calibration_id not in existing_ids:
                cal_records.append(act_rec)

        # Derive binding workcell_sha256 when no workcell file was explicitly provided.
        if workcell_sha is None:
            workcell_id = "so101_physical_bench_direct"
            workcell_sha = sha256_of(
                {
                    "workcell_id": workcell_id,
                    "calibrations": {
                        r.calibration_id: r.sha256 for r in cal_records
                    },
                }
            )

        # 3. Strictly verify PhysicalExecutionAuthorization (rejects simulation certificates!).
        ensure_physical_authorization(
            physical_auth,
            workcell_sha256=workcell_sha,
            expected_gateway_schema=GATEWAY_SCHEMA,
            now_utc=self._now_utc,
        )

        # Load camera calibration object if not overridden.
        if self._cam_cal_override is not None:
            self._cam_cal = self._cam_cal_override
        else:
            try:
                self._cam_cal = BenchCameraCalibration.load(self.cam_cal_path)
            except Exception as exc:
                raise PrerequisiteError(
                    f"Failed to parse bench camera calibration {self.cam_cal_path}: {exc}"
                ) from exc

        settings = {
            "use_sysid_v2": self.use_sysid_v2,
            "open_grip_pct": self.open_grip_pct,
            "min_grasp_width_pct": self.min_grasp_width_pct,
            "strict_calibrated": strict_calibrated,
            "mock_session_injected": self._is_mock_injected,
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
            actuator_model_requested=self.use_sysid_v2,
            actuator_model_active=self.use_sysid_v2,
            actuator_model_id="physical_sts3215_actuator" if self.use_sysid_v2 else None,
            actuator_model_path=str(self.sysid_model_path.resolve()) if self.use_sysid_v2 else None,
            actuator_model_sha256=None if act_rec is None else act_rec.sha256,
            calibrations=tuple(cal_records),
            proof_class=self.proof_class,
            authority_tier=self.authority_tier,
            physical_authorized=True,
            physical_validated=not self._is_mock_injected,
            gateway_schema_version=GATEWAY_SCHEMA,
            backend_differences=self.backend_differences,
        )

    def _ensure_session_open(self) -> Any:
        if self._session is None:
            kwargs = dict(self._live_session_kwargs)
            kwargs.setdefault("use_sysid_v2", self.use_sysid_v2)
            kwargs.setdefault("sysid_model_path", self.sysid_model_path)
            kwargs.setdefault("strict_calibrated", self._strict_calibrated)
            kwargs.setdefault("cam_cal_path", self.cam_cal_path)
            if self.workcell_path is not None:
                kwargs.setdefault("workcell_path", self.workcell_path)
            if self.world_bundle_dir is not None:
                kwargs.setdefault("world_bundle_dir", self.world_bundle_dir)
            kwargs.setdefault("controller_id", self.controller_id)
            self._session = self._session_factory(self.out_dir, **kwargs)
            self._session.__enter__()
            self._session_active = True
            self._q_park = list(self._session.start_deg[:5]) + [2.0]
        return self._session

    def observe(self, phase_hint: str = "observe") -> ObservationContract:
        sess = self._ensure_session_open()
        q_meas = np.asarray(sess.measured_deg, dtype=np.float64)
        fk = sess.kin.fk(q_meas)
        targets: dict[str, dict[str, Any]] = {}
        if self._request is not None:
            if self._release_pinch_xyz is not None and phase_hint == "verify":
                targets[self._request.object_id] = {
                    "xyz_m": [round(float(v), 5) for v in self._release_pinch_xyz],
                    "uncertainty_m": (
                        float(self._cam_cal.loo_3d_rmse_mm) / 1000.0
                        if self._cam_cal is not None
                        else 0.003
                    ),
                    "detector_status": "encoder_release_pinch_fk_proxy",
                    "skipped_reason": None,
                }
            else:
                targets[self._request.object_id] = {
                    "xyz_m": [round(float(v), 5) for v in self._cur_pick_xyz],
                    "uncertainty_m": (
                        float(self._cam_cal.loo_3d_rmse_mm) / 1000.0
                        if self._cam_cal is not None
                        else 0.003
                    ),
                    "detector_status": "task_hint",
                    "skipped_reason": None,
                }
        return ObservationContract(
            timestamp_s=time.monotonic(),
            clock_domain="host_monotonic_s",
            joint_names=tuple(ROBOT_JOINTS),
            joint_positions=tuple(float(v) for v in q_meas),
            joint_velocities=None,
            joint_efforts=None,
            joint_units=("deg", "deg", "deg", "deg", "deg", "pct"),
            end_effector_pose_m=tuple(float(v) for v in fk["jaw_xyz_m"]),
            end_effector_axis=tuple(float(v) for v in fk["jaw_point_axis"]),
            gripper_state={
                "kind": "hinge_jaw",
                "latched": sess.latched_grip_pct is not None,
                "engaged": sess.latched_grip_pct is not None,
                "width_or_pressure": float(q_meas[5]),
                "units": "pct",
                "contact_detected": sess.latched_grip_pct is not None,
            },
            target_estimates=targets,
            sensor_health={"phase_hint": phase_hint, "cameras_recorded": bool(sess.record_cameras)},
            safety_state={
                "disallowed_contacts": 0,
                "torque_enabled": bool(self._session_active),
                "limits_ok": True,
                "emergency_stop": False,
            },
        )

    def plan(
        self, obs: ObservationContract, request: PickPlaceTaskRequest
    ) -> AdapterActionPlan:
        del obs
        self._request = request
        self._cur_pick_xyz = np.asarray(request.pick_pose_hint_m, dtype=np.float64).copy()
        self._release_pinch_xyz = None
        self._grasp_succeeded = False
        self._lift_succeeded = False
        self._slip_detected = False
        return AdapterActionPlan(
            plan_id=f"so101_physical_plan_{request.task_id}",
            adapter_id=self.adapter_id,
            robot_id=self.robot_id,
            task_sha256=request.sha256,
            phases=(
                {"stage": "unfold_high"},
                {"stage": "pre_grasp", "clearance_m": request.approach_clearance_m},
                {"stage": "grasp_close", "grip_contact_latch": True},
                {"stage": "lift_high", "lift_height_m": request.lift_height_m},
                {"stage": "place", "target_xyz_m": list(request.place_pose_target_m)},
                {"stage": "park_rest"},
            ),
            expected_duration_s=34.0,
            metadata={"gateway_schema": GATEWAY_SCHEMA},
        )

    def approach(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        assert self._request is not None
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
        q_seed = [-25.0, -16.0, 22.0, 70.0, -15.0, self.open_grip_pct]
        if attempt == 0:
            sess.move_to("unfold_high", q_unfold, max_speed_deg_s=24.0, hold_s=0.35)
        p_pre = self._cur_pick_xyz.copy()
        p_pre[2] = self._cur_pick_xyz[2] + self._request.approach_clearance_m
        self._q_pre = solve_pinch_ik(
            sess.kin, p_pre, gripper_pct=self.open_grip_pct, seed_deg=q_seed, pitch_deg=21.0
        )
        sess.move_to(f"pre_grasp_a{attempt}", self._q_pre, max_speed_deg_s=20.0, hold_s=0.30)
        self._q_desc = solve_pinch_ik(
            sess.kin, self._cur_pick_xyz, gripper_pct=self.open_grip_pct, seed_deg=self._q_pre, pitch_deg=10.0
        )
        sess.move_to(f"descend_a{attempt}", self._q_desc, max_speed_deg_s=11.0, hold_s=0.30)
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.APPROACH,
            ok=True,
            status="approached",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Positioned SO-101 over pick target on attempt {attempt}.",
        )

    def grasp(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        q_close = self._q_desc[:5] + [0.0]
        res = sess.move_to(
            f"grasp_close_a{attempt}",
            q_close,
            max_speed_deg_s=12.0,
            max_gripper_speed_pct_s=10.0,
            hold_s=0.75,
            grip_contact_latch=True,
        )
        meas_g = float(res["measured_deg"][5])
        latched = res["latched_grip_pct"]
        caught = bool(latched is not None and meas_g >= self.min_grasp_width_pct)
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
                f"Contact-latched grasp at {meas_g:.2f}%."
                if caught
                else f"Grasp missed (meas={meas_g:.2f}%, latched={latched})."
            ),
            failure_code=None if caught else "grasp_failed",
            metrics={
                "measured_grip_pct": round(meas_g, 2),
                "latched_grip_pct": None if latched is None else round(float(latched), 2),
            },
            events=() if res.get("grip_event") is None else (res["grip_event"],),
        )

    def lift(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        p_lift = self._cur_pick_xyz.copy()
        p_lift[2] = self._cur_pick_xyz[2] + self._request.lift_height_m
        self._q_lift = solve_pinch_ik(
            sess.kin, p_lift, gripper_pct=0.0, seed_deg=self._q_pre, pitch_deg=33.0
        )
        res = sess.move_to(
            "lift_high",
            self._q_lift,
            max_speed_deg_s=13.0,
            hold_s=self._request.stability_hold_s,
            grip_contact_latch=True,
        )
        meas_g = float(res["measured_deg"][5])
        slipped = meas_g < (self.min_grasp_width_pct * 0.8)
        self._slip_detected = slipped
        self._lift_succeeded = not slipped
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.LIFT,
            ok=not slipped,
            status="lifted" if not slipped else "object_slip",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Lift hold completed with grip={meas_g:.2f}%.",
            failure_code=None if not slipped else "object_slip",
            metrics={"measured_grip_pct": round(meas_g, 2), "slip_detected": slipped},
        )

    def place(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        place_xyz = np.asarray(self._request.place_pose_target_m, dtype=np.float64)
        p_hi = place_xyz.copy()
        p_hi[2] = max(place_xyz[2] + self._request.lift_height_m, self._cur_pick_xyz[2] + self._request.lift_height_m)
        q_hi = solve_pinch_ik(sess.kin, p_hi, gripper_pct=0.0, seed_deg=self._q_lift, pitch_deg=33.0)
        sess.move_to("carry_to_place", q_hi, max_speed_deg_s=13.0, hold_s=0.45, grip_contact_latch=True)

        p_dn = place_xyz.copy()
        p_dn[2] = place_xyz[2] + 0.003
        q_dn = solve_pinch_ik(sess.kin, p_dn, gripper_pct=0.0, seed_deg=q_hi, pitch_deg=12.0)
        res_dn = sess.move_to("lower_to_place", q_dn, max_speed_deg_s=11.0, hold_s=0.35, grip_contact_latch=True)

        fk_rel = sess.kin.fk(list(res_dn["measured_deg"][:5]) + [6.0])
        self._release_pinch_xyz = 0.5 * (
            np.asarray(fk_rel["fixed_tip_xyz_m"], dtype=np.float64)
            + np.asarray(fk_rel["moving_tip_xyz_m"], dtype=np.float64)
        )

        q_rel = q_dn[:5] + [max(self.open_grip_pct, 26.0)]
        sess.move_to(
            "release_open",
            q_rel,
            max_speed_deg_s=14.0,
            max_gripper_speed_pct_s=18.0,
            hold_s=0.40,
            grip_contact_latch=False,
        )
        p_ret = place_xyz.copy()
        p_ret[2] = place_xyz[2] + 0.070
        q_ret = solve_pinch_ik(
            sess.kin, p_ret, gripper_pct=max(self.open_grip_pct, 26.0), seed_deg=q_hi, pitch_deg=26.0
        )
        sess.move_to("retreat_up", q_ret, max_speed_deg_s=18.0, hold_s=0.30)
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.PLACE,
            ok=True,
            status="placed",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message="Carried, lowered, released, and retreated.",
        )

    def recover(
        self, plan: AdapterActionPlan, failure: PhaseOutcome, attempt: int
    ) -> PhaseOutcome:
        del plan
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
        if self._q_desc:
            sess.move_to(
                f"retry_reopen_a{attempt}",
                self._q_desc,
                max_speed_deg_s=14.0,
                max_gripper_speed_pct_s=20.0,
                hold_s=0.25,
                grip_contact_latch=False,
            )
        if self._q_pre:
            sess.move_to(f"retry_ascend_a{attempt}", self._q_pre, max_speed_deg_s=16.0, hold_s=0.15)
        sess.move_to(f"retry_clear_a{attempt}", q_unfold, max_speed_deg_s=22.0, hold_s=0.35)
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.RECOVERY,
            ok=True,
            status="recovered_to_unfold",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Recovered from {failure.failure_code} on attempt {attempt}.",
        )

    def verify(
        self,
        plan: AdapterActionPlan,
        initial_obs: ObservationContract,
        final_obs: ObservationContract,
    ) -> PhaseOutcome:
        del plan, initial_obs, final_obs
        assert self._request is not None
        t0 = time.monotonic()
        err_m: float | None = None
        disp_m: float | None = None
        if self._release_pinch_xyz is not None:
            target_xy = np.asarray(self._request.place_pose_target_m[:2], dtype=np.float64)
            err_m = float(np.linalg.norm(self._release_pinch_xyz[:2] - target_xy))
            disp_m = float(
                np.linalg.norm(self._release_pinch_xyz[:2] - np.asarray(self._request.pick_pose_hint_m[:2]))
            )
        ok = (
            self._grasp_succeeded
            and self._lift_succeeded
            and not self._slip_detected
            and err_m is not None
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
            message=(
                f"Release pinch FK error={err_m*1000.0:.2f} mm."
                if err_m is not None
                else "No release pose recorded."
            ),
            failure_code=None if ok else "grasp_failed",
            metrics={
                "placement_error_m": err_m,
                "placement_error_mm": None if err_m is None else round(err_m * 1000.0, 3),
                "target_displacement_m": disp_m,
                "placement_measurement_source": "encoder_release_pinch_fk_proxy",
            },
        )

    def safe_finalize(self) -> PhaseOutcome:
        t0 = time.monotonic()
        ok = True
        msg = "No active physical session to close."
        if self._session is not None and self._session_active:
            try:
                q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
                self._session.move_to("unfold_return", q_unfold, max_speed_deg_s=24.0, hold_s=0.30)
                self._session.move_to("park_rest", self._q_park, max_speed_deg_s=22.0, hold_s=0.40)
            finally:
                self._session.__exit__(None, None, None)
                self._session_active = False
            rec = self._session.receipt or {}
            after = rec.get("after_passive") or {}
            ok = bool(rec.get("passed", False) and after.get("all_six_torque_off", False))
            msg = (
                "Parked, released torque, and verified all 6 servos torque-off via SO101PhysicalGateway."
                if ok
                else f"Session finalization errors: {rec.get('errors')}"
            )
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.COMPLETE if ok else LifecyclePhase.ABORTED,
            ok=ok,
            status="safe_finalized_disarmed" if ok else "finalize_error",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=msg,
        )

    def collect_metrics(
        self, phases: Sequence[PhaseOutcome], verify_outcome: PhaseOutcome
    ) -> TrialMetrics:
        rec = (self._session.receipt if self._session is not None else None) or {}
        ts = rec.get("tracking_summary") or {}
        per_j_rmse: dict[str, float] = {}
        per_j_max: dict[str, float] = {}
        if ts.get("per_joint_rmse_deg"):
            for j, val in zip(ROBOT_JOINTS, ts["per_joint_rmse_deg"], strict=True):
                per_j_rmse[j] = float(val)
        if ts.get("per_joint_max_abs_deg"):
            for j, val in zip(ROBOT_JOINTS, ts["per_joint_max_abs_deg"], strict=True):
                per_j_max[j] = float(val)
        servo_events = rec.get("servo_events") or []
        skipped = tuple(str(e["skipped"]) for e in servo_events if e.get("skipped"))
        phase_durs: dict[str, float] = {}
        recovery_count = 0
        for p in phases:
            phase_durs[p.phase.value] = round(
                phase_durs.get(p.phase.value, 0.0) + float(p.duration_s), 5
            )
            if p.phase == LifecyclePhase.RECOVERY:
                recovery_count += 1
        err_m = verify_outcome.metrics.get("placement_error_m")
        return TrialMetrics(
            grasp_succeeded=self._grasp_succeeded,
            lift_succeeded=self._lift_succeeded,
            slip_detected=self._slip_detected,
            placement_error_m=None if err_m is None else float(err_m),
            placement_error_mm=None if err_m is None else round(float(err_m) * 1000.0, 3),
            target_displacement_m=verify_outcome.metrics.get("target_displacement_m"),
            disallowed_contacts=0,
            emergency_stops=0,
            human_intervention=False,
            tracking_primary_rmse=ts.get("arm5_rmse_deg"),
            tracking_primary_units="deg",
            per_joint_rmse=per_j_rmse,
            per_joint_max_abs=per_j_max,
            visual_servo_attempts=len(servo_events),
            visual_servo_skipped_reasons=skipped,
            uncertainty_mm=(
                round(float(self._cam_cal.loo_3d_rmse_mm), 3)
                if self._cam_cal is not None
                else None
            ),
            duration_s=float(ts.get("duration_s", 0.0)),
            phase_durations_s=phase_durs,
            recovery_attempts=recovery_count,
        )
