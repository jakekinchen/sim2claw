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
import json
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from ...bench_closed_loop import (
    DEFAULT_BENCH_CAM_CAL,
    BenchCameraCalibration,
    LiveSession,
    detect_pink_jaw_centroid,
    solve_pinch_ik,
)
from ...digital_follower import FOLLOWER_ADAPTER_SERIAL, follower_endpoint
from ...physical_gateway import (
    GATEWAY_SCHEMA,
    ROBOT_JOINTS,
    inspect_isolated_servo_read_only,
)
from ...robot_bench import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MASS_PROFILE_INNOMAKER,
    DEFAULT_SYSID_V2_MODEL,
    _orient_camera_frame,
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


def _board_roi_mask(
    cam: str, shape: tuple[int, ...], cal: BenchCameraCalibration
) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    if cam == "logitech_overhead":
        corners = np.array(
            [
                [-0.085, 0.740, cal.board_top_z_m + 0.015],
                [0.080, 0.740, cal.board_top_z_m + 0.015],
                [0.080, 0.580, cal.board_top_z_m + 0.015],
                [-0.085, 0.580, cal.board_top_z_m + 0.015],
            ],
            dtype=np.float64,
        )
        poly = np.round(cal.project(cam, corners)).astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
    else:
        mask[500:735, 860:1440] = 255
    return mask


def _find_diff_pawn_blob(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    cam: str,
    cal: BenchCameraCalibration,
    *,
    mode: str,
) -> dict[str, Any] | None:
    """Detect removed (start) or added (end) dark wooden pawn blob from unobstructed frames."""
    g0 = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    roi_u8 = _board_roi_mask(cam, before_bgr.shape, cal)
    roi = roi_u8 > 0
    if not np.any(roi):
        return None
    med_shift = float(np.median(g1[roi] - g0[roi]))
    g1_adj = g1 - med_shift
    if mode == "removed":
        raw = ((g1_adj - g0 > 22.0) & (g0 < 110.0)).astype(np.uint8) * 255
    else:
        raw = ((g0 - g1_adj > 22.0) & (g1_adj < 110.0)).astype(np.uint8) * 255
    raw = cv2.bitwise_and(raw, roi_u8)
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    num, _labels, stats, cents = cv2.connectedComponentsWithStats(raw)
    best: dict[str, Any] | None = None
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 280 or area > 14000:
            continue
        if best is None or area > best["area"]:
            x, y, bw, bh, _ = stats[i]
            cx, cy = float(cents[i][0]), float(cents[i][1])
            best = {
                "area": area,
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "top_uv": [round(cx, 2), float(y)],
                "bot_uv": [round(cx, 2), float(y + bh)],
            }
    return best


def measure_independent_pawn_placement(
    *,
    before_frames: Mapping[str, np.ndarray],
    after_frames: Mapping[str, np.ndarray],
    cal: BenchCameraCalibration,
    pick_target_m: Sequence[float],
    place_target_m: Sequence[float],
    out_proof_path: Path | None = None,
) -> dict[str, Any]:
    """Independent dual-camera stereo metrology from unobstructed before/after frames.

    Does not use robot joint encoders. Uses illumination-normalized pixel differencing
    on ``logitech_overhead`` and ``innomaker_833`` plus calibrated DLT stereo triangulation
    to measure start/end pawn position, displacement, placement error, and upright height.
    """
    result: dict[str, Any] = {
        "schema": "action_harness.independent_stereo_metrology.v1",
        "method": "before_after_stereo_difference_dlt",
        "uses_robot_encoders": False,
        "available": False,
        "moved_detected": False,
        "start_xyz_m": None,
        "end_xyz_m": None,
        "displacement_mm": None,
        "placement_error_mm": None,
        "start_offset_from_pick_target_mm": None,
        "end_height_mm": None,
        "upright": None,
        "stereo_reproj_px": {},
        "blobs": {},
        "notes": "",
    }
    if (
        "logitech_overhead" not in before_frames
        or "logitech_overhead" not in after_frames
        or "innomaker_833" not in before_frames
        or "innomaker_833" not in after_frames
    ):
        result["notes"] = "Missing unobstructed overhead or side-833 before/after frame."
        return result

    b_ov_rem = _find_diff_pawn_blob(
        before_frames["logitech_overhead"],
        after_frames["logitech_overhead"],
        "logitech_overhead",
        cal,
        mode="removed",
    )
    b_833_rem = _find_diff_pawn_blob(
        before_frames["innomaker_833"],
        after_frames["innomaker_833"],
        "innomaker_833",
        cal,
        mode="removed",
    )
    b_ov_add = _find_diff_pawn_blob(
        before_frames["logitech_overhead"],
        after_frames["logitech_overhead"],
        "logitech_overhead",
        cal,
        mode="added",
    )
    b_833_add = _find_diff_pawn_blob(
        before_frames["innomaker_833"],
        after_frames["innomaker_833"],
        "innomaker_833",
        cal,
        mode="added",
    )
    result["available"] = True
    result["blobs"] = {
        "removed_overhead": b_ov_rem,
        "removed_833": b_833_rem,
        "added_overhead": b_ov_add,
        "added_833": b_833_add,
    }

    pick_xy = np.asarray(pick_target_m[:2], dtype=np.float64)
    place_xy = np.asarray(place_target_m[:2], dtype=np.float64)

    start_bot: np.ndarray | None = None
    end_bot: np.ndarray | None = None
    if b_ov_rem is not None and b_833_rem is not None:
        start_bot, rp_s = cal.triangulate(b_ov_rem["bot_uv"], b_833_rem["bot_uv"])
        result["start_xyz_m"] = [round(float(v), 5) for v in start_bot]
        result["stereo_reproj_px"]["start_bot"] = round(float(rp_s), 2)
        result["start_offset_from_pick_target_mm"] = round(
            float(np.linalg.norm(start_bot[:2] - pick_xy) * 1000.0), 2
        )

    if b_ov_add is not None and b_833_add is not None:
        end_bot, rp_eb = cal.triangulate(b_ov_add["bot_uv"], b_833_add["bot_uv"])
        end_top, rp_et = cal.triangulate(b_ov_add["top_uv"], b_833_add["top_uv"])
        h_mm = float((end_top[2] - end_bot[2]) * 1000.0)
        err_mm = float(np.linalg.norm(end_bot[:2] - place_xy) * 1000.0)
        result["moved_detected"] = True
        result["end_xyz_m"] = [round(float(v), 5) for v in end_bot]
        result["placement_error_mm"] = round(err_mm, 2)
        result["end_height_mm"] = round(h_mm, 1)
        # Standing wooden pawn measures ~34-44 mm tall in stereo; fallen pawn <= ~22 mm.
        result["upright"] = bool(h_mm >= 26.0 and b_833_add["bbox"][3] >= b_833_add["bbox"][2] * 1.15)
        result["stereo_reproj_px"]["end_bot"] = round(float(rp_eb), 2)
        result["stereo_reproj_px"]["end_top"] = round(float(rp_et), 2)
        if start_bot is not None:
            result["displacement_mm"] = round(
                float(np.linalg.norm(end_bot[:2] - start_bot[:2]) * 1000.0), 2
            )
        result["notes"] = (
            f"Stereo pawn move detected: end_err={err_mm:.1f} mm, height={h_mm:.1f} mm, "
            f"upright={result['upright']}."
        )
    else:
        result["moved_detected"] = False
        result["notes"] = "No significant pawn displacement detected between before and after frames."

    if out_proof_path is not None:
        ov_b = before_frames["logitech_overhead"].copy()
        ov_a = after_frames["logitech_overhead"].copy()
        s8_b = before_frames["innomaker_833"].copy()
        s8_a = after_frames["innomaker_833"].copy()
        # Overlay targets & detected blobs
        pk_pt = [float(pick_target_m[0]), float(pick_target_m[1]), cal.board_top_z_m + 0.005]
        pl_pt = [float(place_target_m[0]), float(place_target_m[1]), cal.board_top_z_m + 0.005]
        for img, cam in ((ov_b, "logitech_overhead"), (ov_a, "logitech_overhead"), (s8_b, "innomaker_833"), (s8_a, "innomaker_833")):
            u_pk = tuple(int(round(v)) for v in cal.project(cam, pk_pt))
            u_pl = tuple(int(round(v)) for v in cal.project(cam, pl_pt))
            cv2.circle(img, u_pk, 10, (0, 255, 0), 2)
            cv2.circle(img, u_pl, 10, (255, 255, 0), 2)
        if b_ov_rem is not None:
            x, y, bw, bh = b_ov_rem["bbox"]
            cv2.rectangle(ov_b, (x, y), (x + bw, y + bh), (0, 165, 255), 2)
        if b_ov_add is not None:
            x, y, bw, bh = b_ov_add["bbox"]
            cv2.rectangle(ov_a, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
        if b_833_rem is not None:
            x, y, bw, bh = b_833_rem["bbox"]
            cv2.rectangle(s8_b, (x, y), (x + bw, y + bh), (0, 165, 255), 2)
        if b_833_add is not None:
            x, y, bw, bh = b_833_add["bbox"]
            cv2.rectangle(s8_a, (x, y), (x + bw, y + bh), (0, 0, 255), 2)

        def _tile(img: np.ndarray, title: str) -> np.ndarray:
            t = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (640, 32), (18, 18, 18), -1)
            cv2.putText(t, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            return t

        top_row = np.hstack([_tile(ov_b, "BEFORE overhead (green=pick, cyan=place)"), _tile(s8_b, "BEFORE side-833")])
        bot_row = np.hstack([
            _tile(ov_a, f"AFTER overhead | err={result['placement_error_mm']}mm upright={result['upright']}"),
            _tile(s8_a, f"AFTER side-833 | h={result['end_height_mm']}mm disp={result['displacement_mm']}mm"),
        ])
        canvas = np.vstack([top_row, bot_row])
        out_proof_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_proof_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    return result


def read_servo_health_readonly(
    port: str | None = None,
    *,
    min_voltage_v: float = 11.2,
    max_temp_c: float = 55.0,
) -> dict[str, Any]:
    """Zero-write passive servo health check (voltage, temp, current, torque, packet errors)."""
    if port is None:
        port, _ = follower_endpoint()
    report = inspect_isolated_servo_read_only(
        port, FOLLOWER_ADAPTER_SERIAL, candidate_ids=(1, 2, 3, 4, 5, 6), include_configuration=True
    )
    if report["register_writes_sent"] != 0 or report["motion_commands_sent"] != 0:
        raise PrerequisiteError("Passive servo check reported non-zero writes!")
    servos: list[dict[str, Any]] = []
    violations: list[str] = []
    for row, jname in zip(report["probes"], ROBOT_JOINTS, strict=True):
        regs = row.get("registers") or {}
        t_en = int(regs["torque_enable"]["data"][0])
        pt = regs["present_telemetry"]["data"]
        pos = int(pt[0] | (pt[1] << 8))
        volt = float(pt[6]) / 10.0
        temp = int(pt[7])
        status = int(pt[8])
        cur = int(pt[13] | (pt[14] << 8))
        comm = int(row["communication_result"])
        derr = int(row["device_error"])
        servos.append(
            {
                "id": int(row["id"]),
                "joint": jname,
                "model_number": int(row["model_number"]),
                "torque": t_en,
                "position_raw": pos,
                "voltage_v": volt,
                "temperature_c": temp,
                "current_raw": cur,
                "status": status,
                "communication_result": comm,
                "device_error": derr,
            }
        )
        if t_en != 0:
            violations.append(f"{jname} torque={t_en} (expected 0)")
        if comm != 0 or derr != 0 or status != 0:
            violations.append(f"{jname} comm={comm} dev_err={derr} status={status}")
        if volt < min_voltage_v:
            violations.append(f"{jname} voltage={volt:.1f}V < {min_voltage_v:.1f}V")
        if temp >= max_temp_c:
            violations.append(f"{jname} temp={temp}C >= {max_temp_c:.1f}C")
    return {
        "proof_class": "physical_read_only",
        "port": port,
        "register_writes_sent": 0,
        "motion_commands_sent": 0,
        "all_six_torque_off": all(s["torque"] == 0 for s in servos),
        "min_voltage_v": min(s["voltage_v"] for s in servos),
        "max_temp_c": max(s["temperature_c"] for s in servos),
        "health_ok": len(violations) == 0,
        "violations": violations,
        "servos": servos,
    }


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
        self._faulted: bool = False
        self._at_board_level: bool = False
        self._before_frames: dict[str, np.ndarray] = {}
        self._after_frames: dict[str, np.ndarray] = {}
        self._independent_metrology: dict[str, Any] | None = None
        self._pre_servo_health: dict[str, Any] | None = None
        self._post_servo_health: dict[str, Any] | None = None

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
            if not self._is_mock_injected:
                health = read_servo_health_readonly()
                self._pre_servo_health = health
                if not health["health_ok"]:
                    raise PrerequisiteError(
                        f"Pre-run passive servo health gate failed: {'; '.join(health['violations'])}"
                    )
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
            live_dir = self.out_dir / "live_session"
            live_dir.mkdir(parents=True, exist_ok=True)
            self._session = self._session_factory(live_dir, **kwargs)
            self._session.__enter__()
            self._session_active = True
            self._q_park = list(self._session.start_deg[:5]) + [2.0]
            # Capture unobstructed pre-trial snapshots while arm is still parked at rest!
            if hasattr(self._session, "snapshot_live") and bool(getattr(self._session, "record_cameras", False)):
                snaps = self._session.snapshot_live(
                    cams=("logitech_overhead", "innomaker_833", "innomaker_312"),
                    wait_timeout_s=0.80,
                )
                for cam_name, entry in snaps.items():
                    img = entry.get("image")
                    if img is not None:
                        self._before_frames[cam_name] = img
                        cv2.imwrite(str(self.out_dir / f"before_{cam_name}.jpg"), img)
        return self._session

    def _safe_move(self, label: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        sess = self._ensure_session_open()
        try:
            return sess.move_to(label, *args, **kwargs)
        except BaseException:
            self._faulted = True
            raise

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
            self._safe_move("unfold_high", q_unfold, max_speed_deg_s=24.0, hold_s=0.35)
        p_pre = self._cur_pick_xyz.copy()
        p_pre[2] = self._cur_pick_xyz[2] + self._request.approach_clearance_m
        self._q_pre = solve_pinch_ik(
            sess.kin, p_pre, gripper_pct=self.open_grip_pct, seed_deg=q_seed, pitch_deg=21.0
        )
        self._safe_move(f"pre_grasp_a{attempt}", self._q_pre, max_speed_deg_s=20.0, hold_s=0.30)

        # Passive pre-grasp jaw-detector recall probe (logs hit vs overhead_jaw_not_detected
        # without perturbing Arm A vs Arm B trajectory when allow_visual_servo=False).
        events: list[dict[str, Any]] = []
        if (
            self._cam_cal is not None
            and hasattr(sess, "snapshot_live")
            and bool(getattr(sess, "record_cameras", False))
        ):
            t_probe = time.monotonic()
            self._safe_move(f"servo_probe_a{attempt}", None, hold_s=0.20)
            snaps = sess.snapshot_live(
                cams=("logitech_overhead", "innomaker_833"),
                min_host_s=t_probe,
                wait_timeout_s=0.55,
            )
            fk_now = sess.kin.fk(sess.measured_deg)
            open_mid = 0.5 * (
                np.asarray(fk_now["fixed_tip_xyz_m"], dtype=np.float64)
                + np.asarray(fk_now["moving_tip_xyz_m"], dtype=np.float64)
            )
            diag: dict[str, Any] = {
                "attempt": attempt,
                "mode": "passive_probe",
                "cams": {},
            }
            for cam in ("logitech_overhead", "innomaker_833"):
                if cam not in snaps or cam not in self._cam_cal.projections:
                    continue
                pred_uv = self._cam_cal.project(cam, open_mid)
                det = detect_pink_jaw_centroid(
                    snaps[cam]["image"],
                    cam,
                    roi_center=(float(pred_uv[0]), float(pred_uv[1])),
                    roi_radius_px=130 if cam == "logitech_overhead" else 170,
                    bg_bgr=self._before_frames.get(cam) if cam == "logitech_overhead" else None,
                )
                if det is not None:
                    diag["cams"][cam] = {
                        "jaw_uv": [round(float(det["u"]), 1), round(float(det["v"]), 1)],
                        "pred_uv": [round(float(pred_uv[0]), 1), round(float(pred_uv[1]), 1)],
                    }
            if "logitech_overhead" not in diag["cams"]:
                diag["skipped"] = "overhead_jaw_not_detected"
            if hasattr(sess, "servo_events"):
                sess.servo_events.append(diag)
            events.append(diag)

        self._q_desc = solve_pinch_ik(
            sess.kin, self._cur_pick_xyz, gripper_pct=self.open_grip_pct, seed_deg=self._q_pre, pitch_deg=10.0
        )
        self._safe_move(f"descend_a{attempt}", self._q_desc, max_speed_deg_s=11.0, hold_s=0.30)
        self._at_board_level = True
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.APPROACH,
            ok=True,
            status="approached",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Positioned SO-101 over pick target on attempt {attempt}.",
            events=tuple(events),
        )

    def grasp(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        q_close = self._q_desc[:5] + [0.0]
        self._lift_succeeded = False
        self._slip_detected = False
        res = self._safe_move(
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
        res = self._safe_move(
            "lift_high",
            self._q_lift,
            max_speed_deg_s=13.0,
            hold_s=self._request.stability_hold_s,
            grip_contact_latch=True,
        )
        self._at_board_level = False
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
        self._safe_move("carry_to_place", q_hi, max_speed_deg_s=13.0, hold_s=0.45, grip_contact_latch=True)

        p_dn = place_xyz.copy()
        p_dn[2] = place_xyz[2] + 0.003
        q_dn = solve_pinch_ik(sess.kin, p_dn, gripper_pct=0.0, seed_deg=q_hi, pitch_deg=12.0)
        res_dn = self._safe_move("lower_to_place", q_dn, max_speed_deg_s=11.0, hold_s=0.35, grip_contact_latch=True)
        self._at_board_level = True

        fk_rel = sess.kin.fk(list(res_dn["measured_deg"][:5]) + [6.0])
        self._release_pinch_xyz = 0.5 * (
            np.asarray(fk_rel["fixed_tip_xyz_m"], dtype=np.float64)
            + np.asarray(fk_rel["moving_tip_xyz_m"], dtype=np.float64)
        )

        q_rel = q_dn[:5] + [max(self.open_grip_pct, 26.0)]
        self._safe_move(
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
        self._safe_move("retreat_up", q_ret, max_speed_deg_s=18.0, hold_s=0.30)
        self._at_board_level = False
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
            self._safe_move(
                f"retry_reopen_a{attempt}",
                self._q_desc,
                max_speed_deg_s=14.0,
                max_gripper_speed_pct_s=20.0,
                hold_s=0.25,
                grip_contact_latch=False,
            )
        if self._q_pre:
            self._safe_move(f"retry_ascend_a{attempt}", self._q_pre, max_speed_deg_s=16.0, hold_s=0.15)
            self._at_board_level = False
        self._safe_move(f"retry_clear_a{attempt}", q_unfold, max_speed_deg_s=22.0, hold_s=0.35)
        self._grasp_succeeded = False
        self._lift_succeeded = False
        self._slip_detected = False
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
                if not self._faulted:
                    # If still down at board level (e.g. final grasp attempt missed), reopen & lift
                    # vertically clear before unfolding so we never sweep horizontally across the board.
                    if self._at_board_level and self._q_desc:
                        self._session.move_to(
                            "abort_reopen",
                            self._q_desc,
                            max_speed_deg_s=14.0,
                            max_gripper_speed_pct_s=20.0,
                            hold_s=0.20,
                            grip_contact_latch=False,
                        )
                    if self._at_board_level and self._q_pre:
                        self._session.move_to(
                            "abort_retreat", self._q_pre, max_speed_deg_s=16.0, hold_s=0.20
                        )
                        self._at_board_level = False
                    q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
                    self._session.move_to("unfold_return", q_unfold, max_speed_deg_s=24.0, hold_s=0.30)
                    self._session.move_to("park_rest", self._q_park, max_speed_deg_s=22.0, hold_s=0.45)
            except BaseException as exc:
                self._faulted = True
                msg = f"Finalize motion aborted safely: {type(exc).__name__}: {exc}"
            finally:
                self._session.__exit__(None, None, None)
                self._session_active = False

            rec = self._session.receipt or {}
            # Extract unobstructed post-park frames directly from the finalized camera videos
            # (zero powered holding at the folded park pose!).
            cam_bundle = rec.get("camera_bundle")
            if cam_bundle and Path(str(cam_bundle)).is_dir():
                bpath = Path(str(cam_bundle))
                for cam_name in ("logitech_overhead", "innomaker_833", "innomaker_312"):
                    mov = bpath / cam_name / "video.mov"
                    if not mov.is_file():
                        continue
                    cap = cv2.VideoCapture(str(mov))
                    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if n_fr > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n_fr - 2))
                        ok_fr, raw_fr = cap.read()
                        if ok_fr and raw_fr is not None:
                            oriented = _orient_camera_frame(cam_name, raw_fr)
                            self._after_frames[cam_name] = oriented
                            cv2.imwrite(str(self.out_dir / f"after_{cam_name}.jpg"), oriented)
                    cap.release()
            after = rec.get("after_passive") or {}
            if not self._is_mock_injected:
                try:
                    self._post_servo_health = read_servo_health_readonly(
                        port=getattr(self._session, "port", None) or None
                    )
                except Exception as exc:
                    self._post_servo_health = {"health_ok": False, "violations": [str(exc)]}
            # Compute independent stereo placement metrology if unobstructed before/after frames exist!
            if (
                self._cam_cal is not None
                and self._request is not None
                and self._before_frames
                and self._after_frames
            ):
                self._independent_metrology = measure_independent_pawn_placement(
                    before_frames=self._before_frames,
                    after_frames=self._after_frames,
                    cal=self._cam_cal,
                    pick_target_m=self._request.pick_pose_hint_m,
                    place_target_m=self._request.place_pose_target_m,
                    out_proof_path=self.out_dir / "independent_metrology_proof.jpg",
                )
                (self.out_dir / "independent_metrology.json").write_text(
                    json.dumps(self._independent_metrology, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            if self._pre_servo_health is not None or self._post_servo_health is not None:
                (self.out_dir / "servo_health.json").write_text(
                    json.dumps(
                        {
                            "before": self._pre_servo_health,
                            "after": self._post_servo_health,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            post_ok = (
                True
                if self._post_servo_health is None
                else bool(self._post_servo_health.get("all_six_torque_off", False))
            )
            ok = bool(
                not self._faulted
                and rec.get("passed", False)
                and after.get("all_six_torque_off", False)
                and post_ok
            )
            msg = (
                "Parked, captured unobstructed post-trial stereo frames, released torque, and verified all 6 servos torque-off via SO101PhysicalGateway."
                if ok
                else f"Session finalization errors: {rec.get('errors') or msg}"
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
