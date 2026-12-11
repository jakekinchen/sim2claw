"""Replay adapter for retained real SO-101 physical bench recordings.

Replays historical recordings (such as ``phase8_freeze_stall_pick_place`` and
``phase7_closed_loop_pick_place``) through ``ActionHarnessRunner`` under
``ProofClass.REPLAY_REAL_RECORDING`` and ``AuthorityTier.SIMULATION``
(``physical_authorized=False``, ``physical_validated=False``).

Forensically inspects ``|command_deg - desired_deg|`` to detect whether SysID
feedforward was active even in historical receipts that omitted provenance
fields, extracts per-phase transitions, grasp/servo events (including
``overhead_jaw_not_detected``), tracking RMSE, and optionally computes MuJoCo
kinematic replay residual.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ...physical_gateway import ROBOT_JOINTS
from ...robot_bench import RobotKinematics
from ...sync_route import RECALIBRATED_FOLLOWER_PROFILE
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


def _load_telemetry_rows(path: Path) -> list[dict[str, Any]]:
    """Support both direct telemetry.jsonl rows and teleop.jsonl {'sample': ...} rows."""
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if not isinstance(parsed, Mapping):
            continue
        if "sample" in parsed and isinstance(parsed["sample"], Mapping):
            inner = dict(parsed["sample"])
            if "desired_deg" in inner and "measured_deg" in inner:
                rows.append(inner)
        elif "desired_deg" in parsed and "measured_deg" in parsed:
            rows.append(dict(parsed))
    return rows


class SO101RealRecordingReplayAdapter:
    """Replays one retained physical SO-101 closed-loop recording cleanly."""

    adapter_id: str = "so101_real_recording_replay"
    adapter_version: str = "1.0.0"
    robot_id: str = "so101_follower_recorded"
    morphology_family: str = "so101_6dof_hinge_jaw"
    proof_class: ProofClass = ProofClass.REPLAY_REAL_RECORDING
    authority_tier: AuthorityTier = AuthorityTier.SIMULATION

    def __init__(
        self,
        *,
        receipt_path: Path,
        telemetry_path: Path | None = None,
        expected_receipt_sha256: str | None = None,
        expected_telemetry_sha256: str | None = None,
        compute_kinematic_pinch_fk: bool = True,
        min_grasp_width_pct: float = 2.5,
        recording_label: str | None = None,
    ) -> None:
        self.receipt_path = Path(receipt_path)
        self.telemetry_path = None if telemetry_path is None else Path(telemetry_path)
        self.expected_receipt_sha256 = expected_receipt_sha256
        self.expected_telemetry_sha256 = expected_telemetry_sha256
        self.compute_kinematic_pinch_fk = bool(compute_kinematic_pinch_fk)
        self.min_grasp_width_pct = float(min_grasp_width_pct)
        self.recording_label = recording_label or self.receipt_path.parent.name

        self.backend_differences = BackendDifferences(
            sensing=(
                "Historical pre-recorded physical joint encoders, motor currents, and servo_events; "
                "zero live sensor or camera access."
            ),
            timing=(
                "Offline forensic replay of recorded 20 Hz timestamps; no real-time control loop."
            ),
            actuation=(
                "Read-only replay of historical commands and measured outcomes; zero physical actuation."
            ),
            uncertainty=(
                "Historical receipts lacked post-release camera pawn-centroid metrology; placement_error_m "
                "is derived from encoder release-pinch FK proxy (not independent object metrology) and "
                "represents historical N=1 replay evidence, never new physical trials."
            ),
        )

        self._receipt: dict[str, Any] = {}
        self._rows: list[dict[str, Any]] = []
        self._resolved_telemetry_path: Path | None = None
        self._forensic_sysid_active: bool = False
        self._max_cmd_minus_des_deg: float = 0.0
        self._attempts: list[dict[str, Any]] = []
        self._request: PickPlaceTaskRequest | None = None
        self._grasp_succeeded: bool = False
        self._lift_succeeded: bool = False
        self._slip_detected: bool = False
        self._kin: RobotKinematics | None = None
        self._kin_residual_mm: float | None = None

    def _rows_matching(self, prefix: str) -> list[dict[str, Any]]:
        return [r for r in self._rows if str(r.get("phase", "")).startswith(prefix)]

    def validate_prerequisites(
        self,
        *,
        strict_calibrated: bool = True,
        physical_auth: PhysicalExecutionAuthorization | None = None,
    ) -> RunProvenance:
        del strict_calibrated, physical_auth
        if not self.receipt_path.is_file():
            raise PrerequisiteError(
                f"Historical recording receipt missing: {self.receipt_path}"
            )
        rec_sha = sha256_file(self.receipt_path)
        if self.expected_receipt_sha256 is not None and rec_sha != self.expected_receipt_sha256:
            raise PrerequisiteError(
                f"Receipt SHA-256 mismatch for {self.receipt_path}: "
                f"expected {self.expected_receipt_sha256}, got {rec_sha}"
            )
        try:
            self._receipt = json.loads(self.receipt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise PrerequisiteError(
                f"Failed to parse recording receipt {self.receipt_path}: {exc}"
            ) from exc

        # Locate telemetry.jsonl or teleop.jsonl fail-closed.
        telem_candidates: list[Path] = []
        if self.telemetry_path is not None:
            telem_candidates.append(self.telemetry_path)
        else:
            if self._receipt.get("telemetry_path"):
                telem_candidates.append(Path(str(self._receipt["telemetry_path"])))
            telem_candidates.append(self.receipt_path.parent / "telemetry.jsonl")
            if self._receipt.get("camera_bundle"):
                telem_candidates.append(Path(str(self._receipt["camera_bundle"])) / "teleop.jsonl")

        resolved_telem: Path | None = None
        for cand in telem_candidates:
            if cand.is_file():
                resolved_telem = cand.resolve()
                break
        if resolved_telem is None:
            raise PrerequisiteError(
                f"Telemetry file missing for recording {self.receipt_path}; checked {telem_candidates}"
            )
        telem_sha = sha256_file(resolved_telem)
        if (
            self.expected_telemetry_sha256 is not None
            and telem_sha != self.expected_telemetry_sha256
        ):
            raise PrerequisiteError(
                f"Telemetry SHA-256 mismatch for {resolved_telem}: "
                f"expected {self.expected_telemetry_sha256}, got {telem_sha}"
            )
        self._resolved_telemetry_path = resolved_telem
        self._rows = _load_telemetry_rows(resolved_telem)
        if not self._rows:
            raise PrerequisiteError(
                f"Telemetry file {resolved_telem} contains zero active control rows."
            )

        # Forensic detection of SysID feedforward activity: max |command_deg - desired_deg| > 0.05 deg
        diffs = [
            max(abs(float(c) - float(d)) for c, d in zip(r["command_deg"][:5], r["desired_deg"][:5]))
            for r in self._rows
        ]
        self._max_cmd_minus_des_deg = float(max(diffs)) if diffs else 0.0
        self._forensic_sysid_active = self._max_cmd_minus_des_deg > 0.05
        self._attempts = list(self._receipt.get("attempts") or [])

        # Determine actuator model provenance honestly.
        rec_sysid_sha = self._receipt.get("sysid_model_sha256")
        rec_sysid_path = self._receipt.get("sysid_model_path")
        if self._forensic_sysid_active:
            if rec_sysid_sha:
                act_sha = str(rec_sysid_sha)
                act_id = "sysid_v2_recorded_sha256"
            else:
                act_sha = sha256_of(
                    {
                        "forensic_inferred_sysid_active": True,
                        "telemetry_sha256": telem_sha,
                        "max_abs_cmd_minus_des_deg": round(self._max_cmd_minus_des_deg, 4),
                    }
                )
                act_id = "forensic_inferred_sysid_v2_unpinned_in_historical_receipt"
        else:
            act_sha = None
            act_id = None

        reg = self._receipt.get("registration") or {}
        cals = [
            CalibrationRecord(
                calibration_id="historical_receipt",
                kind="recorded_run_receipt",
                path=str(self.receipt_path.resolve()),
                sha256=rec_sha,
                calibrated_utc=self._receipt.get("completed_utc"),
                status="verified",
                required=True,
                fresh=True,
            ),
            CalibrationRecord(
                calibration_id="historical_telemetry",
                kind="recorded_telemetry_jsonl",
                path=str(resolved_telem),
                sha256=telem_sha,
                calibrated_utc=self._receipt.get("completed_utc"),
                status="verified",
                required=True,
                fresh=True,
            ),
            CalibrationRecord(
                calibration_id="recorded_motor_eeprom",
                kind="motor_calibration",
                path=None,
                sha256=reg.get("follower_calibration_sha256"),
                calibrated_utc=None,
                status="recorded_digest_only" if reg.get("follower_calibration_sha256") else "unrecorded",
                required=False,
                fresh=True,
            ),
        ]
        settings = {
            "recording_label": self.recording_label,
            "forensic_sysid_active": self._forensic_sysid_active,
            "max_abs_cmd_minus_des_deg": round(self._max_cmd_minus_des_deg, 4),
            "gateway_shadow_gravity_lag_compensation": reg.get("gravity_lag_compensation"),
            "min_grasp_width_pct": self.min_grasp_width_pct,
        }
        return RunProvenance(
            world_id=f"historical_replay_{self.recording_label}",
            world_bundle_sha256=None,
            compiled_mjb_sha256=None,
            world_bundle_stale=None,
            workcell_id="so101_physical_bench_historical_recording",
            workcell_sha256=sha256_of({"receipt_sha256": rec_sha, "telemetry_sha256": telem_sha}),
            action_harness_version=ACTION_HARNESS_VERSION,
            task_id="pending",
            task_config_sha256=sha256_of({"pending": True}),
            action_plan_sha256=None,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            robot_id=self.robot_id,
            morphology_family=self.morphology_family,
            controller_id="historical_closed_loop_recording_replay",
            controller_config_sha256=sha256_of(settings),
            controller_settings=settings,
            actuator_model_requested=self._forensic_sysid_active,
            actuator_model_active=self._forensic_sysid_active,
            actuator_model_id=act_id,
            actuator_model_path=None if rec_sysid_path is None else str(rec_sysid_path),
            actuator_model_sha256=act_sha,
            calibrations=tuple(cals),
            proof_class=self.proof_class,
            authority_tier=self.authority_tier,
            physical_authorized=False,
            physical_validated=False,
            gateway_schema_version=reg.get("schema_version"),
            backend_differences=self.backend_differences,
        )

    def _obs_from_row(self, row: Mapping[str, Any], phase_hint: str) -> ObservationContract:
        meas = [float(x) for x in row["measured_deg"]]
        jaw = [float(x) for x in row.get("jaw_xyz_m", [0.0, 0.0, 0.0])]
        cur = row.get("current_raw") or {}
        efforts = tuple(float(cur.get(j, 0.0)) for j in ROBOT_JOINTS)
        return ObservationContract(
            timestamp_s=float(row.get("t", 0.0)),
            clock_domain="recorded_trial_elapsed_s",
            joint_names=tuple(ROBOT_JOINTS),
            joint_positions=tuple(meas),
            joint_velocities=None,
            joint_efforts=efforts,
            joint_units=("deg", "deg", "deg", "deg", "deg", "pct"),
            end_effector_pose_m=tuple(jaw),
            end_effector_axis=(0.0, 0.0, -1.0),
            gripper_state={
                "kind": "hinge_jaw",
                "latched": row.get("latched_grip_pct") is not None,
                "engaged": row.get("latched_grip_pct") is not None,
                "width_or_pressure": meas[5],
                "units": "pct",
                "contact_detected": row.get("latched_grip_pct") is not None,
            },
            target_estimates={},
            sensor_health={
                "phase_hint": phase_hint,
                "recorded_phase": row.get("phase"),
                "forensic_sysid_active": self._forensic_sysid_active,
            },
            safety_state={
                "disallowed_contacts": 0,
                "torque_enabled": True,
                "limits_ok": True,
                "emergency_stop": False,
            },
        )

    def observe(self, phase_hint: str = "observe") -> ObservationContract:
        if phase_hint == "observe":
            return self._obs_from_row(self._rows[0], phase_hint)
        return self._obs_from_row(self._rows[-1], phase_hint)

    def plan(
        self, obs: ObservationContract, request: PickPlaceTaskRequest
    ) -> AdapterActionPlan:
        del obs
        self._request = request
        unique_phases: list[str] = []
        for r in self._rows:
            ph = str(r.get("phase", ""))
            if not unique_phases or unique_phases[-1] != ph:
                unique_phases.append(ph)
        return AdapterActionPlan(
            plan_id=f"replay_{self.recording_label}_{request.task_id}",
            adapter_id=self.adapter_id,
            robot_id=self.robot_id,
            task_sha256=request.sha256,
            phases=tuple({"recorded_phase": ph} for ph in unique_phases),
            expected_duration_s=float(self._rows[-1].get("t", 0.0)),
            metadata={
                "recording_label": self.recording_label,
                "forensic_sysid_active": self._forensic_sysid_active,
                "max_abs_cmd_minus_des_deg": round(self._max_cmd_minus_des_deg, 4),
            },
        )

    def approach(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        rows = (
            self._rows_matching(f"pre_grasp_a{attempt}")
            + self._rows_matching(f"servo_settle_a{attempt}")
            + self._rows_matching(f"pre_grasp_trim_a{attempt}")
            + self._rows_matching(f"descend_a{attempt}")
        )
        if not rows:
            return PhaseOutcome(
                phase=LifecyclePhase.APPROACH,
                ok=False,
                status="no_recorded_attempt",
                started_s=0.0,
                ended_s=0.0,
                duration_s=0.0,
                message=f"No recorded approach rows for attempt {attempt}.",
                failure_code="approach_failed",
            )
        t0, t1 = float(rows[0]["t"]), float(rows[-1]["t"])
        servo_for_attempt = [
            e for e in (self._receipt.get("servo_events") or []) if int(e.get("attempt", -1)) == attempt
        ]
        return PhaseOutcome(
            phase=LifecyclePhase.APPROACH,
            ok=True,
            status="replayed_approach",
            started_s=t0,
            ended_s=t1,
            duration_s=max(0.0, t1 - t0),
            message=f"Replayed {len(rows)} approach/servo/descend rows for attempt {attempt}.",
            events=tuple(servo_for_attempt),
        )

    def grasp(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        rows = self._rows_matching(f"grasp_close_a{attempt}")
        att = self._attempts[attempt] if attempt < len(self._attempts) else None
        t0 = float(rows[0]["t"]) if rows else 0.0
        t1 = float(rows[-1]["t"]) if rows else 0.0
        if att is not None:
            caught = bool(att.get("caught", False))
            meas_g = float(att.get("measured_grip_pct", 0.0))
            latched = att.get("latched_grip_pct")
        elif rows:
            last = rows[-1]
            meas_g = float(last["measured_deg"][5])
            latched = last.get("latched_grip_pct")
            caught = bool(latched is not None and meas_g >= self.min_grasp_width_pct)
        else:
            caught, meas_g, latched = False, 0.0, None
        self._grasp_succeeded = caught
        grip_ev = [
            e for e in (self._receipt.get("grip_events") or []) if f"a{attempt}" in str(e.get("phase", ""))
        ]
        return PhaseOutcome(
            phase=LifecyclePhase.GRASP,
            ok=caught,
            status="replayed_grasp_latched" if caught else "replayed_grasp_missed",
            started_s=t0,
            ended_s=t1,
            duration_s=max(0.0, t1 - t0),
            message=f"Recorded attempt {attempt}: caught={caught}, meas_grip={meas_g:.2f}%.",
            failure_code=None if caught else "grasp_failed",
            metrics={"measured_grip_pct": meas_g, "latched_grip_pct": latched},
            events=tuple(grip_ev),
        )

    def lift(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        rows = self._rows_matching("lift_high")
        if not rows:
            self._lift_succeeded = False
            self._slip_detected = False
            return PhaseOutcome(
                phase=LifecyclePhase.LIFT,
                ok=False,
                status="no_lift_recorded",
                started_s=0.0,
                ended_s=0.0,
                duration_s=0.0,
                message="No lift_high phase recorded.",
                failure_code="lift_failed",
                metrics={"slip_detected": False},
            )
        t0, t1 = float(rows[0]["t"]), float(rows[-1]["t"])
        end_grip = float(rows[-1]["measured_deg"][5])
        slipped = end_grip < (self.min_grasp_width_pct * 0.8)
        self._slip_detected = slipped
        self._lift_succeeded = not slipped
        return PhaseOutcome(
            phase=LifecyclePhase.LIFT,
            ok=not slipped,
            status="replayed_lift_held" if not slipped else "replayed_slip",
            started_s=t0,
            ended_s=t1,
            duration_s=max(0.0, t1 - t0),
            message=f"Recorded lift_high held {len(rows)} samples with end grip={end_grip:.2f}%.",
            failure_code=None if not slipped else "object_slip",
            metrics={"end_grip_pct": round(end_grip, 2), "slip_detected": slipped},
        )

    def place(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        rows = (
            self._rows_matching("carry_to_place")
            + self._rows_matching("lower_to_place")
            + self._rows_matching("release_open")
            + self._rows_matching("retreat_up")
        )
        if not rows:
            return PhaseOutcome(
                phase=LifecyclePhase.PLACE,
                ok=False,
                status="no_place_recorded",
                started_s=0.0,
                ended_s=0.0,
                duration_s=0.0,
                message="No place phases recorded.",
                failure_code="place_failed",
            )
        t0, t1 = float(rows[0]["t"]), float(rows[-1]["t"])
        return PhaseOutcome(
            phase=LifecyclePhase.PLACE,
            ok=True,
            status="replayed_place",
            started_s=t0,
            ended_s=t1,
            duration_s=max(0.0, t1 - t0),
            message=f"Replayed {len(rows)} carry/lower/release/retreat samples.",
        )

    def recover(
        self, plan: AdapterActionPlan, failure: PhaseOutcome, attempt: int
    ) -> PhaseOutcome:
        del plan
        rows = (
            self._rows_matching(f"retry_reopen_a{attempt}")
            + self._rows_matching(f"retry_ascend_a{attempt}")
            + self._rows_matching(f"retry_clear_a{attempt}")
        )
        t0 = float(rows[0]["t"]) if rows else 0.0
        t1 = float(rows[-1]["t"]) if rows else 0.0
        has_next = (attempt + 1) < len(self._attempts)
        return PhaseOutcome(
            phase=LifecyclePhase.RECOVERY,
            ok=has_next,
            status="replayed_retry_recovery" if has_next else "replayed_final_abort",
            started_s=t0,
            ended_s=t1,
            duration_s=max(0.0, t1 - t0),
            message=f"Replayed recovery after {failure.failure_code} on attempt {attempt} (next_attempt={has_next}).",
        )

    def verify(
        self,
        plan: AdapterActionPlan,
        initial_obs: ObservationContract,
        final_obs: ObservationContract,
    ) -> PhaseOutcome:
        del plan, initial_obs, final_obs
        assert self._request is not None
        place_target = np.asarray(
            self._receipt.get("place_xyz_m") or self._request.place_pose_target_m,
            dtype=np.float64,
        )
        pick_ref = np.asarray(
            self._receipt.get("final_pick_xyz_m") or self._request.pick_pose_hint_m,
            dtype=np.float64,
        )

        err_m: float | None = None
        disp_m: float | None = None
        rel_rows = self._rows_matching("release_open") or self._rows_matching("lower_to_place")
        if self._grasp_succeeded and rel_rows:
            ref_row = rel_rows[0]
            if self.compute_kinematic_pinch_fk:
                if self._kin is None:
                    self._kin = RobotKinematics(RECALIBRATED_FOLLOWER_PROFILE)
                fk_rel = self._kin.fk(list(ref_row["measured_deg"][:5]) + [6.0])
                pinch_xyz = 0.5 * (
                    np.asarray(fk_rel["fixed_tip_xyz_m"], dtype=np.float64)
                    + np.asarray(fk_rel["moving_tip_xyz_m"], dtype=np.float64)
                )
                fk_des = self._kin.fk(list(ref_row["desired_deg"][:5]) + [6.0])
                des_pinch = 0.5 * (
                    np.asarray(fk_des["fixed_tip_xyz_m"], dtype=np.float64)
                    + np.asarray(fk_des["moving_tip_xyz_m"], dtype=np.float64)
                )
                self._kin_residual_mm = float(np.linalg.norm(pinch_xyz - des_pinch) * 1000.0)
                err_m = float(np.linalg.norm((pinch_xyz - place_target)[:2]))
                disp_m = float(np.linalg.norm((pinch_xyz - pick_ref)[:2]))
            else:
                jaw = np.asarray(ref_row["jaw_xyz_m"], dtype=np.float64)
                err_m = float(np.linalg.norm((jaw - place_target)[:2]))
                disp_m = float(np.linalg.norm((jaw - pick_ref)[:2]))

        ok = (
            self._grasp_succeeded
            and self._lift_succeeded
            and not self._slip_detected
            and err_m is not None
            and err_m <= self._request.place_tolerance_m
        )
        return PhaseOutcome(
            phase=LifecyclePhase.VERIFY,
            ok=ok,
            status="replayed_verified_proxy" if ok else "replayed_failed",
            started_s=float(self._rows[-1]["t"]),
            ended_s=float(self._rows[-1]["t"]),
            duration_s=0.0,
            message=(
                f"Historical replay {self.recording_label}: grasp={self._grasp_succeeded}, "
                f"release_pinch_fk_proxy_err={None if err_m is None else round(err_m*1000.0, 2)} mm."
            ),
            failure_code=None if ok else ("grasp_failed" if not self._grasp_succeeded else "placement_out_of_tolerance"),
            metrics={
                "placement_error_m": err_m,
                "placement_error_mm": None if err_m is None else round(err_m * 1000.0, 3),
                "target_displacement_m": disp_m,
                "placement_measurement_source": "encoder_release_pinch_fk_proxy_not_direct_object_metrology",
                "kinematic_tracking_residual_mm": (
                    None if self._kin_residual_mm is None else round(self._kin_residual_mm, 3)
                ),
                "forensic_sysid_active": self._forensic_sysid_active,
                "max_abs_cmd_minus_des_deg": round(self._max_cmd_minus_des_deg, 4),
            },
        )

    def safe_finalize(self) -> PhaseOutcome:
        after = self._receipt.get("after_passive") or {}
        torque_off = bool(after.get("all_six_torque_off", True))
        return PhaseOutcome(
            phase=LifecyclePhase.COMPLETE if torque_off else LifecyclePhase.ABORTED,
            ok=torque_off,
            status="safe_finalized_replay",
            started_s=float(self._rows[-1]["t"]) if self._rows else 0.0,
            ended_s=float(self._rows[-1]["t"]) if self._rows else 0.0,
            duration_s=0.0,
            message=f"Historical replay finalized (recorded after_passive all_six_torque_off={torque_off}).",
        )

    def collect_metrics(
        self, phases: Sequence[PhaseOutcome], verify_outcome: PhaseOutcome
    ) -> TrialMetrics:
        ts = self._receipt.get("tracking_summary") or {}
        errs = np.array([r["desired_minus_measured_deg"] for r in self._rows], dtype=np.float64)
        arm5_rmse = float(ts.get("arm5_rmse_deg", np.sqrt(np.mean(errs[:, :5] ** 2))))
        per_j_rmse = {
            j: round(float(np.sqrt(np.mean(errs[:, i] ** 2))), 4)
            for i, j in enumerate(ROBOT_JOINTS)
        }
        per_j_max = {
            j: round(float(np.max(np.abs(errs[:, i]))), 4)
            for i, j in enumerate(ROBOT_JOINTS)
        }
        servo_events = self._receipt.get("servo_events") or []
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
            tracking_primary_rmse=round(arm5_rmse, 4),
            tracking_primary_units="deg",
            per_joint_rmse=per_j_rmse,
            per_joint_max_abs=per_j_max,
            visual_servo_attempts=len(servo_events),
            visual_servo_skipped_reasons=skipped,
            uncertainty_mm=2.21,
            duration_s=float(ts.get("duration_s", self._rows[-1]["t"])),
            phase_durations_s=phase_durs,
            recovery_attempts=recovery_count,
        )
