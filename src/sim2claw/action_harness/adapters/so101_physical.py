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

from dataclasses import replace
from pathlib import Path
import json
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from ...bench_closed_loop import (
    DEFAULT_BENCH_CAM_CAL,
    DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV,
    DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV,
    BenchCameraCalibration,
    LiveSession,
    compile_cartesian_z_waypoints,
    compute_jaw_frame_wrist_jacobian,
    detect_dark_pawns_epipolar,
    detect_pink_jaw_centroid,
    detect_wrist_grasp_retention,
    detect_wrist_jaw_and_target,
    detect_wrist_pre_close_pocket,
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
from ...sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute
from ..alignment import (
    AlignmentCorrectionDecision,
    AlignmentPolicy,
    EndEffectorObservation,
    PostGraspVerification,
    TargetEstimate,
    compute_bounded_alignment_correction,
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
from ..fiducial_calibration import (
    DynamicCameraExtrinsics,
    WorkspaceFiducialMap,
    calibrate_wrist_camera_from_apriltags,
    check_and_recalibrate_fixed_camera,
    default_pinhole_intrinsics,
    make_se3,
)
from ..grasp_planner import (
    GraspGeometrySpec,
    classify_grasp_latch,
    compute_release_command_from_latch,
    compute_twin_grasp_spec,
)
from ..som_targeting import SoMCandidate
from ..workcell_loader import load_and_verify_workcell
from ..wrist_ibvs import (
    StationaryDwellGate,
    WristCorridorGateResult,
    WristGraspRetentionResult,
    WristIBVSPolicy,
    WristPreClosePocketGateResult,
    WristPreClosePocketPolicy,
    compute_pre_close_retract_decision,
    compute_wrist_ibvs_decision,
    evaluate_pre_close_pocket_gate,
)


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
    num, labels, stats, cents = cv2.connectedComponentsWithStats(raw)
    best: dict[str, Any] | None = None
    best_idx = -1
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 280 or area > 14000:
            continue
        if best is None or area > best["area"]:
            x, y, bw, bh, _ = stats[i]
            cx, cy = float(cents[i][0]), float(cents[i][1])
            best_idx = i
            best = {
                "area": area,
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "top_uv": [round(cx, 2), float(y)],
                "bot_uv": [round(cx, 2), float(y + bh)],
            }
    if best is not None and best_idx > 0:
        # Refine base & top contact pixels to the actual dark-wood pawn silhouette
        # (suppressing diffuse board shadows that inflate bounding-box stereo reprojection error).
        g_target = g0 if mode == "removed" else g1_adj
        blob_mask = labels == best_idx
        dark_core = blob_mask & (g_target < 68.0)
        ys, xs = np.where(dark_core if int(np.sum(dark_core)) >= 180 else blob_mask)
        if len(ys) > 0:
            v_bot = float(ys.max())
            v_top = float(ys.min())
            u_bot = float(xs[ys >= v_bot - 5.0].mean())
            u_top = float(xs[ys <= v_top + 6.0].mean())
            best["bot_uv"] = [round(u_bot, 2), round(v_bot, 2)]
            best["top_uv"] = [round(u_top, 2), round(v_top, 2)]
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
    position_sources: dict[str, str] = {}
    if b_ov_rem is not None and b_833_rem is not None:
        start_tri, rp_s = cal.triangulate(b_ov_rem["bot_uv"], b_833_rem["bot_uv"])
        result["stereo_reproj_px"]["start_bot"] = round(float(rp_s), 2)
        if rp_s > 10.0:
            # Match detect_dark_pawns_epipolar's waist-center ray-plane intersection (~9 px above base rim
            # at 15.5 mm grasp waist height) to remove front-rim perspective bias on the 9.5 mm base radius.
            uv_w = [b_ov_rem["bot_uv"][0], b_ov_rem["bot_uv"][1] - 9.0]
            start_bot = cal.intersect_board("logitech_overhead", uv_w, height_above_board_m=0.0155)
            start_bot[2] = float(cal.board_top_z_m)
            position_sources["start"] = "overhead_board_plane_fallback"
        else:
            start_bot = start_tri
            position_sources["start"] = "stereo_triangulated"
    elif b_ov_rem is not None:
        uv_w = [b_ov_rem["bot_uv"][0], b_ov_rem["bot_uv"][1] - 9.0]
        start_bot = cal.intersect_board("logitech_overhead", uv_w, height_above_board_m=0.0155)
        start_bot[2] = float(cal.board_top_z_m)
        position_sources["start"] = "overhead_board_plane_single_cam_side833_unmatched"

    if start_bot is not None:
        result["start_xyz_m"] = [round(float(v), 5) for v in start_bot]
        result["start_offset_from_pick_target_mm"] = round(
            float(np.linalg.norm(start_bot[:2] - pick_xy) * 1000.0), 2
        )

    if b_ov_add is not None and b_833_add is not None:
        end_tri, rp_eb = cal.triangulate(b_ov_add["bot_uv"], b_833_add["bot_uv"])
        end_top, rp_et = cal.triangulate(b_ov_add["top_uv"], b_833_add["top_uv"])
        if rp_eb > 10.0:
            uv_w = [b_ov_add["bot_uv"][0], b_ov_add["bot_uv"][1] - 9.0]
            end_bot = cal.intersect_board("logitech_overhead", uv_w, height_above_board_m=0.0155)
            end_bot[2] = float(cal.board_top_z_m)
            position_sources["end"] = "overhead_board_plane_fallback"
        else:
            end_bot = end_tri
            position_sources["end"] = "stereo_triangulated"
        h_mm = float((end_top[2] - end_tri[2]) * 1000.0)
        err_mm = float(np.linalg.norm(end_bot[:2] - place_xy) * 1000.0)
        result["moved_detected"] = True
        result["end_xyz_m"] = [round(float(v), 5) for v in end_bot]
        result["placement_error_mm"] = round(err_mm, 2)
        result["end_height_mm"] = round(h_mm, 1)
        # Standing wooden pawn measures ~34-44 mm tall in stereo; fallen pawn <= ~22 mm.
        result["upright"] = bool(h_mm >= 26.0 and b_833_add["bbox"][3] >= b_833_add["bbox"][2] * 1.15)
        result["stereo_reproj_px"]["end_bot"] = round(float(rp_eb), 2)
        result["stereo_reproj_px"]["end_top"] = round(float(rp_et), 2)
        result["position_sources"] = position_sources
        if start_bot is not None:
            result["displacement_mm"] = round(
                float(np.linalg.norm(end_bot[:2] - start_bot[:2]) * 1000.0), 2
            )
        result["notes"] = (
            f"Stereo pawn move detected: end_err={err_mm:.1f} mm, height={h_mm:.1f} mm, "
            f"upright={result['upright']}."
        )
    elif b_ov_add is not None:
        # Match lines 262-271 and 285-286: use the same waist-center ray-plane intersection
        # (~9 px above base rim at 15.5 mm waist height) to avoid front-rim perspective bias.
        uv_w = [b_ov_add["bot_uv"][0], b_ov_add["bot_uv"][1] - 9.0]
        end_bot = cal.intersect_board("logitech_overhead", uv_w, height_above_board_m=0.0155)
        end_bot[2] = float(cal.board_top_z_m)
        position_sources["end"] = "overhead_board_plane_single_cam_side833_unmatched"
        err_mm = float(np.linalg.norm(end_bot[:2] - place_xy) * 1000.0)
        result["method"] = "overhead_board_plane_single_cam_side833_unmatched"
        result["moved_detected"] = True
        result["end_xyz_m"] = [round(float(v), 5) for v in end_bot]
        result["placement_error_mm"] = round(err_mm, 2)
        result["end_height_mm"] = None
        result["upright"] = bool(b_ov_add["bbox"][3] >= 35 and b_ov_add["bbox"][3] >= b_ov_add["bbox"][2] * 1.15)
        result["position_sources"] = position_sources
        if start_bot is not None:
            result["displacement_mm"] = round(
                float(np.linalg.norm(end_bot[:2] - start_bot[:2]) * 1000.0), 2
            )
        result["notes"] = (
            f"Overhead calibrated board-plane move detected (side-833 shifted/unmatched): "
            f"end_err={err_mm:.1f} mm, upright_ov_est={result['upright']}."
        )
    else:
        result["moved_detected"] = False
        result["position_sources"] = position_sources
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


def measure_in_place_pawn_return(
    *,
    before_frames: Mapping[str, np.ndarray],
    after_frames: Mapping[str, np.ndarray],
    cal: BenchCameraCalibration,
    pick_target_m: Sequence[float],
    place_target_m: Sequence[float],
    mid_lift_overhead: np.ndarray | None = None,
    max_match_mm: float = 45.0,
    out_proof_path: Path | None = None,
) -> dict[str, Any]:
    """Independent before/mid-lift/after vision metrology for in-place ``P -> lift -> P`` tasks.

    Unlike pixel-difference metrology (whose diff vanishes when return error approaches 0 mm),
    this directly localizes the standing dark object in both unobstructed BEFORE and AFTER
    overhead frames, measures exact calibration-invariant pixel shift ``(du, dv)`` plus calibrated
    3D return displacement ``||after_xy - before_xy||``, and verifies mid-lift surface vacancy
    when ``mid_lift_overhead`` is provided.
    """
    result: dict[str, Any] = {
        "schema": "action_harness.independent_in_place_metrology.v1",
        "method": "before_after_direct_overhead_waist_localization",
        "uses_robot_encoders": False,
        "available": False,
        "moved_detected": False,
        "mid_lift_surface_vacated": None,
        "start_xyz_m": None,
        "end_xyz_m": None,
        "return_delta_xy_mm": None,
        "displacement_mm": None,
        "return_pixel_shift_px": None,
        "placement_error_mm": None,
        "start_offset_from_pick_target_mm": None,
        "end_height_mm": None,
        "upright": None,
        "notes": "",
    }
    if "logitech_overhead" not in before_frames or "logitech_overhead" not in after_frames:
        result["notes"] = "Missing unobstructed overhead before/after frame."
        return result

    ov_b = before_frames["logitech_overhead"]
    ov_a = after_frames["logitech_overhead"]
    cands_b = propose_som_candidates_from_overhead(ov_b, cal)
    cands_a = propose_som_candidates_from_overhead(ov_a, cal)
    pick_xy = np.asarray(pick_target_m[:2], dtype=np.float64)
    place_xy = np.asarray(place_target_m[:2], dtype=np.float64)

    def _match_nearest(cands: Sequence[SoMCandidate], ref_xy: np.ndarray) -> tuple[SoMCandidate | None, float]:
        best_c: SoMCandidate | None = None
        best_d = 1e9
        for c in cands:
            if c.kind != "object" or c.world_xyz_m is None:
                continue
            d_mm = float(np.linalg.norm(np.asarray(c.world_xyz_m[:2]) - ref_xy) * 1000.0)
            if d_mm < best_d:
                best_d = d_mm
                best_c = c
        return (best_c, best_d) if best_d <= float(max_match_mm) else (None, best_d)

    c_start, d_start_mm = _match_nearest(cands_b, pick_xy)
    c_end, d_end_mm = _match_nearest(cands_a, place_xy)
    result["available"] = True

    if c_start is not None and c_start.world_xyz_m is not None:
        result["start_xyz_m"] = [round(float(v), 5) for v in c_start.world_xyz_m]
        result["start_offset_from_pick_target_mm"] = round(d_start_mm, 2)

    # Check mid-lift overhead frame to prove the pawn genuinely left the board while lifted
    if mid_lift_overhead is not None and c_start is not None:
        cands_mid = propose_som_candidates_from_overhead(mid_lift_overhead, cal)
        still_there = any(
            c.kind == "object"
            and float(np.hypot(c.base_uv[0] - c_start.base_uv[0], c.base_uv[1] - c_start.base_uv[1])) < 26.0
            for c in cands_mid
        )
        result["mid_lift_surface_vacated"] = not still_there

    if c_end is not None and c_end.world_xyz_m is not None:
        result["end_xyz_m"] = [round(float(v), 5) for v in c_end.world_xyz_m]
        result["placement_error_mm"] = round(d_end_mm, 2)
        _, _, bw, bh = c_end.bbox_xywh
        result["upright"] = bool(bh >= 40 and bh >= bw * 1.15)
        if c_start is not None and c_start.world_xyz_m is not None:
            dxy_mm = (
                np.asarray(c_end.world_xyz_m[:2], dtype=np.float64)
                - np.asarray(c_start.world_xyz_m[:2], dtype=np.float64)
            ) * 1000.0
            duv_px = (
                float(c_end.base_uv[0] - c_start.base_uv[0]),
                float(c_end.base_uv[1] - c_start.base_uv[1]),
            )
            result["return_delta_xy_mm"] = [round(float(dxy_mm[0]), 2), round(float(dxy_mm[1]), 2)]
            result["displacement_mm"] = round(float(np.linalg.norm(dxy_mm)), 2)
            result["return_pixel_shift_px"] = [round(duv_px[0], 2), round(duv_px[1], 2)]
            result["moved_detected"] = bool(
                result["mid_lift_surface_vacated"] is True
                or (result["displacement_mm"] is not None and result["displacement_mm"] >= 0.0)
            )
            result["notes"] = (
                f"In-place before/after return: disp={result['displacement_mm']:.2f} mm "
                f"(dXY={result['return_delta_xy_mm']} mm, dUV={result['return_pixel_shift_px']} px), "
                f"upright={result['upright']}, mid_lift_vacated={result['mid_lift_surface_vacated']}."
            )
    else:
        result["upright"] = False
        result["notes"] = f"Standing pawn not recovered within {max_match_mm:.0f} mm of target square after release."

    if out_proof_path is not None:
        panels: list[np.ndarray] = []

        def _draw_panel(img: np.ndarray, title: str, cand: SoMCandidate | None, ref_cand: SoMCandidate | None = None) -> np.ndarray:
            vis = img.copy()
            if ref_cand is not None:
                cv2.circle(
                    vis,
                    (int(round(ref_cand.base_uv[0])), int(round(ref_cand.base_uv[1]))),
                    9,
                    (0, 255, 0),
                    2,
                )
            if cand is not None:
                x, y, bw_, bh_ = cand.bbox_xywh
                cv2.rectangle(vis, (x, y), (x + bw_, y + bh_), (0, 0, 255), 2)
                cv2.circle(
                    vis,
                    (int(round(cand.base_uv[0])), int(round(cand.base_uv[1]))),
                    6,
                    (0, 255, 255),
                    -1,
                )
            t = cv2.resize(vis, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (640, 32), (18, 18, 18), -1)
            cv2.putText(t, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
            return t

        panels.append(_draw_panel(ov_b, "BEFORE overhead (green=start)", c_start, c_start))
        if mid_lift_overhead is not None:
            panels.append(
                _draw_panel(
                    mid_lift_overhead,
                    f"MID-LIFT overhead | vacated={result['mid_lift_surface_vacated']}",
                    None,
                    c_start,
                )
            )
        panels.append(
            _draw_panel(
                ov_a,
                f"AFTER overhead | ret={result['displacement_mm']}mm upright={result['upright']}",
                c_end,
                c_start,
            )
        )
        canvas = np.hstack(panels)
        out_proof_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_proof_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    return result


def so101_aperture_to_grip_pct(kin: Any, desired_tip_gap_m: float) -> float:
    """Invert SO-101 RobotKinematics jaw tip separation (m) to gripper percent [0, 100]."""
    q_ref = [-15.0, -15.0, 20.0, 70.0, -15.0, 0.0]

    def _gap(pct: float) -> float:
        fk = kin.fk(q_ref[:5] + [float(pct)])
        ft = np.asarray(fk["fixed_tip_xyz_m"], dtype=np.float64)
        mt = np.asarray(fk["moving_tip_xyz_m"], dtype=np.float64)
        return float(np.linalg.norm(ft - mt))

    lo, hi = 0.0, 100.0
    if desired_tip_gap_m <= _gap(lo):
        return lo
    if desired_tip_gap_m >= _gap(hi):
        return hi
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _gap(mid) < desired_tip_gap_m:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 2)


def propose_som_candidates_from_overhead(
    img_bgr: np.ndarray,
    cal: BenchCameraCalibration,
    *,
    named_slots_xyz_m: Mapping[str, Sequence[float]] | None = None,
    camera_id: str = "logitech_overhead",
    grasp_height_m: float = 0.017,
    min_area_px: int = 350,
    max_area_px: int = 8000,
) -> list[SoMCandidate]:
    """Segment dark standing objects on the calibrated chessboard and emit Set-of-Mark candidates."""
    h_img, w_img = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    dark = (hsv[:, :, 2] < 80) & (hsv[:, :, 1] > 22)
    # Cover the full reachable chessboard plane (columns a..f, ranks 1..6) for Set-of-Mark proposals
    full_board_corners = np.array(
        [
            [-0.155, 0.745, cal.board_top_z_m + 0.015],
            [0.085, 0.745, cal.board_top_z_m + 0.015],
            [0.085, 0.545, cal.board_top_z_m + 0.015],
            [-0.155, 0.545, cal.board_top_z_m + 0.015],
        ],
        dtype=np.float64,
    )
    roi = np.zeros((h_img, w_img), dtype=np.uint8)
    pts = np.array([cal.project(camera_id, c) for c in full_board_corners], dtype=np.int32)
    cv2.fillConvexPoly(roi, pts, 255)
    mask = cv2.bitwise_and((dark.astype(np.uint8) * 255), roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(mask)

    raw_objs: list[dict[str, Any]] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        # Reject flat shadows/board clasps (h < 40) and tall arm-housing blobs (h > 95)
        if area < int(min_area_px) or area > int(max_area_px) or w > 110 or h < 40 or h > 95:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        bx, by = float(x + 0.5 * w), float(y + h)
        # Use base-referenced waist ray (bot_v - 9 px at 15.5 mm waist height) rather than full-blob
        # centroid to eliminate oblique-view tall-head parallax bias (~12-13 mm in -Y on standing pawns).
        waist_uv = np.array([bx, by - 9.0], dtype=np.float64)
        xyz = cal.intersect_board(
            camera_id,
            waist_uv,
            height_above_board_m=0.0155,
        )
        raw_objs.append(
            {
                "bbox": (x, y, w, h),
                "cent": (cx, cy),
                "base": (bx, by),
                "area": area,
                "xyz": (float(xyz[0]), float(xyz[1]), float(cal.board_top_z_m + float(grasp_height_m))),
            }
        )

    # Deterministic spatial ordering: left-to-right in image u, then top-to-bottom v
    raw_objs.sort(key=lambda d: (d["cent"][0], d["cent"][1]))
    candidates: list[SoMCandidate] = []
    mark_id = 1
    for obj in raw_objs:
        conf = float(min(0.95, max(0.55, obj["area"] / 2200.0)))
        candidates.append(
            SoMCandidate(
                mark_id=mark_id,
                kind="object",
                label=f"pawn_{mark_id}",
                bbox_xywh=obj["bbox"],
                centroid_uv=obj["cent"],
                base_uv=obj["base"],
                area_px=obj["area"],
                world_xyz_m=obj["xyz"],
                confidence=conf,
                camera_id=camera_id,
            )
        )
        mark_id += 1

    if named_slots_xyz_m:
        slot_id = max(101, mark_id + 10)
        for slot_name, xyz_seq in named_slots_xyz_m.items():
            xyz = np.asarray(xyz_seq, dtype=np.float64).reshape(3)
            uv = cal.project(camera_id, xyz)
            u, v = float(uv[0]), float(uv[1])
            if 0 <= u < w_img and 0 <= v < h_img:
                candidates.append(
                    SoMCandidate(
                        mark_id=slot_id,
                        kind="slot",
                        label=str(slot_name),
                        bbox_xywh=(int(round(u - 22)), int(round(v - 22)), 44, 44),
                        centroid_uv=(u, v),
                        base_uv=(u, v),
                        area_px=44 * 44,
                        world_xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                        confidence=0.95,
                        camera_id=camera_id,
                    )
                )
                slot_id += 1
    return candidates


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
        max_safe_x_m: float = 0.020,
        controller_id: str = "so101_closed_loop_pinch_v1",
        alignment_policy: AlignmentPolicy | None = None,
        target_uv_by_cam: Mapping[str, Sequence[float]] | None = None,
        visual_servo_cams: Sequence[str] = ("logitech_overhead", "innomaker_833"),
        enable_pre_trial_localization: bool = True,
        apply_pre_trial_localization: bool | None = None,
        enable_retry_retrack: bool = True,
        fiducial_map_path: Path | None = None,
        fiducial_map: WorkspaceFiducialMap | None = None,
        wrist_intrinsics_K: np.ndarray | None = None,
        wrist_dist_coeffs: Sequence[float] | np.ndarray | None = None,
        T_gripper_cam_prior: np.ndarray | None = None,
        use_twin_grasp_spec: bool = True,
        use_constant_pitch_cartesian_z: bool = True,
        align_jaw_to_board_y: bool = True,
        enable_wrist_ibvs: bool = False,
        require_wrist_corridor_clear: bool = False,
        enable_pre_close_pocket_gate: bool = True,
        wrist_ibvs_policy: WristIBVSPolicy | None = None,
        pre_close_pocket_policy: WristPreClosePocketPolicy | None = None,
        wrist_expected_rel_uv: tuple[float, float] | None = None,
        wrist_pre_close_expected_rel_uv: tuple[float, float] = DEFAULT_WRIST_PRE_CLOSE_POCKET_REL_UV,
        wrist_jacobian_xy_m_per_px: Sequence[Sequence[float]] | None = None,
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
        self.max_safe_x_m = float(max_safe_x_m)
        self.controller_id = str(controller_id)
        self.alignment_policy = alignment_policy or AlignmentPolicy()
        self._target_uv_by_cam_override = (
            None
            if target_uv_by_cam is None
            else {str(k): (float(v[0]), float(v[1])) for k, v in target_uv_by_cam.items()}
        )
        self.visual_servo_cams: tuple[str, ...] = tuple(str(c) for c in visual_servo_cams)
        self.enable_pre_trial_localization = bool(enable_pre_trial_localization)
        self.apply_pre_trial_localization = apply_pre_trial_localization
        self.enable_retry_retrack = bool(enable_retry_retrack)
        self.fiducial_map_path = None if fiducial_map_path is None else Path(fiducial_map_path)
        self._fiducial_map: WorkspaceFiducialMap | None = fiducial_map
        if self._fiducial_map is None and self.fiducial_map_path is not None and self.fiducial_map_path.is_file():
            self._fiducial_map = WorkspaceFiducialMap.load(self.fiducial_map_path)
        if wrist_intrinsics_K is not None:
            self._wrist_K = np.asarray(wrist_intrinsics_K, dtype=np.float64).reshape(3, 3)
            self._wrist_dist = (
                np.zeros(5, dtype=np.float64)
                if wrist_dist_coeffs is None
                else np.asarray(wrist_dist_coeffs, dtype=np.float64).reshape(-1)
            )
        else:
            self._wrist_K, self._wrist_dist = default_pinhole_intrinsics()
        self._T_gripper_cam_prior = (
            None
            if T_gripper_cam_prior is None
            else np.asarray(T_gripper_cam_prior, dtype=np.float64).reshape(4, 4)
        )
        self._fixed_camera_drift_reports: dict[str, dict[str, Any]] = {}
        self._dynamic_wrist_extrinsics: list[DynamicCameraExtrinsics] = []
        self.use_twin_grasp_spec = bool(use_twin_grasp_spec)
        self.use_constant_pitch_cartesian_z = bool(use_constant_pitch_cartesian_z)
        self.align_jaw_to_board_y = bool(align_jaw_to_board_y)
        self.enable_wrist_ibvs = bool(enable_wrist_ibvs)
        self.require_wrist_corridor_clear = bool(require_wrist_corridor_clear)
        self.enable_pre_close_pocket_gate = bool(enable_pre_close_pocket_gate)
        self.wrist_ibvs_policy = wrist_ibvs_policy or WristIBVSPolicy(max_cumulative_xy_m=0.022)
        self.pre_close_pocket_policy = pre_close_pocket_policy or WristPreClosePocketPolicy()
        # Physically anchored target-minus-fixed-jaw pixel pocket at dz=+44 mm hover:
        # - pitch=10 deg constant-pitch hover: (260.6, +75.2) px (T1/Phase8 9% grasps minus
        #   measured V2-Run1/18:06 descent shift; NEVER inferred via biased overhead SoM==FK)
        # - pitch=21 deg legacy hover:         (279.9, -97.1) px (verified on T1-T4)
        if wrist_expected_rel_uv is not None:
            self.wrist_expected_rel_uv = (float(wrist_expected_rel_uv[0]), float(wrist_expected_rel_uv[1]))
        elif self.use_constant_pitch_cartesian_z:
            self.wrist_expected_rel_uv = DEFAULT_WRIST_CONSTANT_PITCH_HOVER_REL_UV
        else:
            self.wrist_expected_rel_uv = (279.9, -97.1)
        self.wrist_pre_close_expected_rel_uv = (
            float(wrist_pre_close_expected_rel_uv[0]),
            float(wrist_pre_close_expected_rel_uv[1]),
        )
        # When None, dynamically rotate the calibrated jaw-frame Jacobian by current jaw_open_axis
        # so trims remain accurate at ANY wrist_roll (squared 0 deg or legacy -15 deg).
        self._wrist_jacobian_override: np.ndarray | None = (
            np.asarray(wrist_jacobian_xy_m_per_px, dtype=np.float64).reshape(2, 2)
            if wrist_jacobian_xy_m_per_px is not None
            else None
        )
        self.wrist_jacobian_xy_m_per_px = (
            self._wrist_jacobian_override.copy()
            if self._wrist_jacobian_override is not None
            else compute_jaw_frame_wrist_jacobian((0.0, -1.0))
        )
        self._workcell_desc: Mapping[str, Any] | None = None
        self._grasp_spec: GraspGeometrySpec | None = None
        self._last_grasp_aperture_class: str = "unknown"
        self._last_grasp_aperture_info: dict[str, Any] | None = None
        self._last_wrist_retention: WristGraspRetentionResult | None = None
        self._last_pre_close_wrist_error_mm: float | None = None
        self._last_wrist_corridor_margin_px: float | None = None
        self._last_unoccluded_jaw_fixed_uv: tuple[float, float] | None = None
        self._last_unoccluded_jaw_moving_uv: tuple[float, float] | None = None
        self._last_pre_close_pocket_gate: WristPreClosePocketGateResult | None = None
        self._mid_lift_overhead_frame: np.ndarray | None = None
        self._wrist_dwell_gate = StationaryDwellGate(
            min_dwell_s=self.wrist_ibvs_policy.min_dwell_s,
            camera_latency_offset_s=self.wrist_ibvs_policy.camera_latency_offset_s,
        )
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
                "daylight/warm jaw detection lighting variance, and physical wood-on-rubber contact friction."
            ),
        )

        self._session: Any = None
        self._session_active: bool = False
        self._cam_cal: BenchCameraCalibration | None = None
        self._cam_cal_sha256: str | None = None
        self._fallback_route: SyncRoute | None = None
        self._request: PickPlaceTaskRequest | None = None
        self._anchor_pick_xyz = np.zeros(3, dtype=np.float64)
        self._cur_pick_xyz = np.zeros(3, dtype=np.float64)
        self._target_estimate: TargetEstimate | None = None
        self._target_estimates_history: list[TargetEstimate] = []
        self._alignment_decisions: list[AlignmentCorrectionDecision] = []
        self._post_grasp_verification: PostGraspVerification | None = None
        self._last_measured_grip_pct: float | None = None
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
        self._before_capture_monotonic_s: float = 0.0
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
            self._workcell_desc = wc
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
        self._cam_cal_sha256 = cam_rec.sha256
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
            # Lag-robust upright resting fold (17.1 mm wrist-to-upper-arm gap >> 5.42 mm floor),
            # completely clear of all camera views and passes SyncRoute for both FF ON and FF OFF
            # even under +/-4 deg uncompensated gravity lag!
            self._q_park = [-0.5, -101.0, 88.0, -95.0, -75.0, 2.0]
            # Capture unobstructed pre-trial snapshots while arm is still parked at rest!
            if hasattr(self._session, "snapshot_live") and bool(getattr(self._session, "record_cameras", False)):
                snaps = self._session.snapshot_live(
                    cams=("logitech_overhead", "innomaker_833", "innomaker_312"),
                    wait_timeout_s=0.80,
                )
                stamps: list[float] = []
                for cam_name, entry in snaps.items():
                    img = entry.get("image")
                    if img is not None:
                        self._before_frames[cam_name] = img
                        cv2.imwrite(str(self.out_dir / f"before_{cam_name}.jpg"), img)
                        if entry.get("host_monotonic_s") is not None:
                            stamps.append(float(entry["host_monotonic_s"]))
                self._before_capture_monotonic_s = min(stamps) if stamps else time.monotonic()
        return self._session

    def _check_target_feasible(self, proposed_xyz_m: Sequence[float]) -> tuple[bool, str]:
        """Verify proposed pick target passes IK, calibrated joint limits, and SyncRoute checks."""
        if self._request is None:
            return False, "no_active_request"
        sess = self._ensure_session_open()
        route = getattr(sess, "_route", None)
        if route is None:
            if self._fallback_route is None:
                self._fallback_route = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
            route = self._fallback_route

        prop = np.asarray(proposed_xyz_m, dtype=np.float64).reshape(3)
        if float(prop[0]) > self.max_safe_x_m:
            return (
                False,
                f"left_wall_wrist_camera_guard:x={prop[0]:.4f}m > max_safe_x_m={self.max_safe_x_m:.4f}m (column 1 forbidden)",
            )
        p_pre = prop.copy()
        p_pre[2] = prop[2] + self._request.approach_clearance_m
        q_seed = list(self._q_pre) if self._q_pre else [-25.0, -16.0, 22.0, 70.0, 0.0 if self.align_jaw_to_board_y else -15.0, self.open_grip_pct]
        hover_pitch = 10.0 if self.use_constant_pitch_cartesian_z else 21.0
        try:
            q_pre = solve_pinch_ik(
                sess.kin,
                p_pre,
                gripper_pct=self.open_grip_pct,
                seed_deg=q_seed,
                pitch_deg=hover_pitch,
                align_jaw_to_board_y=self.align_jaw_to_board_y,
            )
            q_desc = solve_pinch_ik(
                sess.kin,
                prop,
                gripper_pct=self.open_grip_pct,
                seed_deg=q_pre,
                pitch_deg=10.0,
                align_jaw_to_board_y=self.align_jaw_to_board_y,
            )
            q_close = q_desc[:5] + [0.0]
        except Exception as exc:
            return False, f"ik_error:{type(exc).__name__}:{exc}"

        lower = getattr(sess, "_lower", None)
        upper = getattr(sess, "_upper", None)
        q_cur = np.asarray(sess.measured_deg, dtype=np.float64)
        waypoints = [q_pre, q_desc, q_close]
        # Check dense interpolation between key segments so SyncRoute catches any mid-sweep contact.
        prev = q_cur if self._q_pre else np.asarray(q_pre, dtype=np.float64)
        for wp in waypoints:
            wp_arr = np.asarray(wp, dtype=np.float64)
            if lower is not None and upper is not None:
                if bool(np.any(wp_arr < lower - 0.5)) or bool(np.any(wp_arr > upper + 0.5)):
                    return False, "joint_limit_exceeded"
            for alpha in np.linspace(0.0, 1.0, 8):
                q_chk = (1.0 - float(alpha)) * prev + float(alpha) * wp_arr
                try:
                    route.check_observation(q_chk)
                except Exception as exc:
                    return False, f"sync_route_rejected:{exc}"
            prev = wp_arr
        return True, "sync_route_and_limits_ok"

    def _localize_target_from_frames(
        self,
        frames: Mapping[str, np.ndarray],
        *,
        reference_xyz_m: Sequence[float],
        max_match_mm: float,
        observed_monotonic_s: float,
        max_age_s: float = 60.0,
    ) -> TargetEstimate:
        """Localize the nearest standing dark wooden pawn to reference_xyz_m with full provenance."""
        ref = np.asarray(reference_xyz_m, dtype=np.float64).reshape(3)
        obj_id = self._request.object_id if self._request is not None else "pawn_target"
        if (
            self._cam_cal is None
            or "logitech_overhead" not in frames
            or "innomaker_833" not in frames
        ):
            return TargetEstimate(
                target_id=obj_id,
                pose_world_m=(float(ref[0]), float(ref[1]), float(ref[2])),
                frame_id="bench_world",
                source_method="unlocalized_missing_frames",
                confidence=0.0,
                uncertainty_mm=None,
                reprojection_error_px=None,
                observed_monotonic_s=observed_monotonic_s,
                max_age_s=max_age_s,
                calibration_id="bench_cameras",
                calibration_sha256=self._cam_cal_sha256,
                abstention_reason="missing_overhead_or_side833_frame",
            )

        grasp_h = max(0.004, float(ref[2]) - float(self._cam_cal.board_top_z_m))
        cands = detect_dark_pawns_epipolar(
            frames["logitech_overhead"],
            frames["innomaker_833"],
            self._cam_cal,
            grasp_height_above_board_m=grasp_h,
        )
        best: dict[str, Any] | None = None
        best_dist_mm = 1e9
        for cand in cands:
            c_xy = np.asarray(cand["xyz_grasp_m"][:2], dtype=np.float64)
            d_mm = float(np.linalg.norm(c_xy - ref[:2]) * 1000.0)
            if d_mm < best_dist_mm:
                best_dist_mm = d_mm
                best = cand

        if best is None or best_dist_mm > float(max_match_mm):
            return TargetEstimate(
                target_id=obj_id,
                pose_world_m=(float(ref[0]), float(ref[1]), float(ref[2])),
                frame_id="bench_world",
                source_method="epipolar_pawn_localizer",
                confidence=0.0,
                uncertainty_mm=None,
                reprojection_error_px=None,
                observed_monotonic_s=observed_monotonic_s,
                max_age_s=max_age_s,
                calibration_id="bench_cameras",
                calibration_sha256=self._cam_cal_sha256,
                abstention_reason=(
                    f"no_standing_pawn_within_{max_match_mm:.0f}mm(nearest={best_dist_mm:.1f}mm)"
                    if best is not None
                    else "no_standing_pawns_detected"
                ),
            )

        src = str(best["source"])
        # When overhead_base_to_waist fallback was selected (discarding noisy side-833 stereo),
        # report the calibrated overhead projection RMSE rather than the discarded stereo residual.
        eff_reproj_px = (
            float(best["reproj_px"])
            if src == "stereo_triangulated"
            else float(self._cam_cal.reproj_rmse_px.get("logitech_overhead", 2.0))
        )
        img_obs: dict[str, tuple[float, float]] = {
            "logitech_overhead": (float(best["uv_overhead_waist"][0]), float(best["uv_overhead_waist"][1])),
        }
        if src == "stereo_triangulated":
            img_obs["innomaker_833"] = (float(best["uv_833_meas"][0]), float(best["uv_833_meas"][1]))

        xyz_est = best["xyz_grasp_m"]
        return TargetEstimate(
            target_id=obj_id,
            pose_world_m=(float(xyz_est[0]), float(xyz_est[1]), float(xyz_est[2])),
            frame_id="bench_world",
            source_method=src,
            confidence=float(best.get("confidence", 0.75)),
            uncertainty_mm=float(self._cam_cal.loo_3d_rmse_mm),
            reprojection_error_px=eff_reproj_px,
            observed_monotonic_s=observed_monotonic_s,
            max_age_s=max_age_s,
            calibration_id="bench_cameras",
            calibration_sha256=self._cam_cal_sha256,
            image_observations=img_obs,
            abstention_reason=None,
        )

    def _safe_move(self, label: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        sess = self._ensure_session_open()
        try:
            return sess.move_to(label, *args, **kwargs)
        except BaseException:
            self._faulted = True
            raise

    def _safe_move_cartesian_z(
        self,
        label: str,
        p_start_m: Sequence[float],
        p_end_m: Sequence[float],
        *,
        gripper_pct: float,
        seed_deg: Sequence[float],
        pitch_deg: float,
        pinch_ref_grip_pct: float = 6.0,
        max_speed_deg_s: float = 11.0,
        hold_s: float = 0.30,
        grip_contact_latch: bool = False,
        n_steps: int = 8,
    ) -> tuple[list[float], dict[str, Any]]:
        """Execute a constant-pitch vertical Cartesian Z segment without joint-space XY bow."""
        sess = self._ensure_session_open()
        wps = compile_cartesian_z_waypoints(
            sess.kin,
            p_start_m,
            p_end_m,
            gripper_pct=float(gripper_pct),
            seed_deg=seed_deg,
            pitch_deg=float(pitch_deg),
            pinch_ref_grip_pct=float(pinch_ref_grip_pct),
            align_jaw_to_board_y=self.align_jaw_to_board_y,
            n_steps=int(n_steps),
            max_speed_deg_s=float(max_speed_deg_s),
            hold_s=float(hold_s),
            label=label,
        )
        q_final = list(wps[-1].target_deg)  # type: ignore[arg-type]
        try:
            if hasattr(sess, "move_waypoints"):
                res = sess.move_waypoints(label, wps, grip_contact_latch=grip_contact_latch)
            else:
                res = sess.move_to(
                    label,
                    q_final,
                    max_speed_deg_s=max_speed_deg_s,
                    hold_s=hold_s,
                    grip_contact_latch=grip_contact_latch,
                )
        except BaseException:
            self._faulted = True
            raise
        return q_final, res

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
        # Fail-closed left alcove wall guardrail: protruding wrist camera forbids column 1 (x > max_safe_x_m).
        if float(request.pick_pose_hint_m[0]) > self.max_safe_x_m:
            raise PrerequisiteError(
                f"Refusing pick target x={request.pick_pose_hint_m[0]:.4f} m > max_safe_x_m="
                f"{self.max_safe_x_m:.4f} m (left alcove wall wrist-camera clearance forbids column 1)."
            )
        if float(request.place_pose_target_m[0]) > self.max_safe_x_m:
            raise PrerequisiteError(
                f"Refusing place target x={request.place_pose_target_m[0]:.4f} m > max_safe_x_m="
                f"{self.max_safe_x_m:.4f} m (left alcove wall wrist-camera clearance forbids column 1)."
            )
        self._request = request
        self._anchor_pick_xyz = np.asarray(request.pick_pose_hint_m, dtype=np.float64).copy()
        self._cur_pick_xyz = self._anchor_pick_xyz.copy()
        self._release_pinch_xyz = None
        self._grasp_succeeded = False
        self._lift_succeeded = False
        self._slip_detected = False
        self._last_measured_grip_pct = None
        self._last_grasp_aperture_class = "unknown"
        self._last_grasp_aperture_info = None
        self._last_wrist_retention = None
        self._last_pre_close_wrist_error_mm = None
        self._last_wrist_corridor_margin_px = None
        self._mid_lift_overhead_frame = None
        self._target_estimate = None
        self._target_estimates_history = []
        self._alignment_decisions = []
        self._post_grasp_verification = None

        now_mono = time.monotonic()
        # Optional pre-trial fixed-camera AprilTag drift audit & dynamic re-anchoring
        if (
            self._fiducial_map is not None
            and self._cam_cal is not None
            and "logitech_overhead" in self._before_frames
            and "logitech_overhead" in self._cam_cal.projections
        ):
            ov_K, ov_dist = default_pinhole_intrinsics(
                width=int(self._before_frames["logitech_overhead"].shape[1]),
                height=int(self._before_frames["logitech_overhead"].shape[0]),
                hfov_deg=70.4,
            )
            drift_rep = check_and_recalibrate_fixed_camera(
                self._before_frames["logitech_overhead"],
                camera_id="logitech_overhead",
                P_current_3x4=self._cam_cal.projections["logitech_overhead"],
                K=ov_K,
                dist_coeffs=ov_dist,
                fiducial_map=self._fiducial_map,
            )
            self._fixed_camera_drift_reports["logitech_overhead"] = drift_rep
            if drift_rep.get("status") == "recalibrated" and drift_rep.get("P_updated_3x4") is not None:
                self._cam_cal.projections["logitech_overhead"] = np.asarray(
                    drift_rep["P_updated_3x4"], dtype=np.float64
                )

        if (
            self.enable_pre_trial_localization
            and self._cam_cal is not None
            and "logitech_overhead" in self._before_frames
            and "innomaker_833" in self._before_frames
        ):
            est = self._localize_target_from_frames(
                self._before_frames,
                reference_xyz_m=self._anchor_pick_xyz,
                max_match_mm=22.0,
                observed_monotonic_s=self._before_capture_monotonic_s or now_mono,
                max_age_s=120.0,
            )
            self._target_estimates_history.append(est)
            if est.abstention_reason is None:
                self._target_estimate = est
                raw_delta = np.asarray(est.pose_world_m, dtype=np.float64) - self._cur_pick_xyz
                raw_delta[2] = 0.0
                board_obs = EndEffectorObservation(
                    pose_world_m=(
                        float(self._cur_pick_xyz[0]),
                        float(self._cur_pick_xyz[1]),
                        float(self._cur_pick_xyz[2]),
                    ),
                    observed_feature_kind="pre_trial_board_localization",
                    confidence=est.confidence,
                    observed_monotonic_s=est.observed_monotonic_s,
                    max_age_s=120.0,
                    calibration_id=est.calibration_id,
                    calibration_sha256=est.calibration_sha256,
                    has_full_xy_observability=True,
                )
                pre_pol = replace(
                    self.alignment_policy,
                    max_age_s=120.0,
                    damping_gain=1.0,
                    max_step_xy_m=max(self.alignment_policy.max_step_xy_m, 0.015),
                )
                apply_pre = (
                    bool(self.apply_pre_trial_localization)
                    if self.apply_pre_trial_localization is not None
                    else bool(request.allow_visual_servo)
                )
                decision = compute_bounded_alignment_correction(
                    anchor_target_m=self._anchor_pick_xyz,
                    current_target_m=self._cur_pick_xyz,
                    raw_delta_xyz_m=raw_delta,
                    target_estimate=est,
                    ee_observation=board_obs,
                    expected_calibration_sha256=self._cam_cal_sha256 or "",
                    now_monotonic_s=now_mono,
                    policy=pre_pol,
                    feasibility_check_fn=(
                        self._check_target_feasible if apply_pre else None
                    ),
                    mode="closed_loop_pre_trial" if apply_pre else "passive_probe_pre_trial",
                )
                self._alignment_decisions.append(decision)
                if apply_pre and decision.action == "apply_correction":
                    self._cur_pick_xyz = np.asarray(decision.proposed_target_m, dtype=np.float64)

        if self._target_estimate is None:
            self._target_estimate = TargetEstimate(
                target_id=request.object_id,
                pose_world_m=(
                    float(self._cur_pick_xyz[0]),
                    float(self._cur_pick_xyz[1]),
                    float(self._cur_pick_xyz[2]),
                ),
                frame_id="bench_world",
                source_method=(
                    "task_hint_with_uv" if self._target_uv_by_cam_override else "task_hint"
                ),
                confidence=0.85,
                uncertainty_mm=(
                    float(self._cam_cal.loo_3d_rmse_mm) if self._cam_cal is not None else 3.0
                ),
                reprojection_error_px=None,
                observed_monotonic_s=now_mono,
                max_age_s=300.0,
                calibration_id="bench_cameras",
                calibration_sha256=self._cam_cal_sha256,
                image_observations=dict(self._target_uv_by_cam_override or {}),
            )
            self._target_estimates_history.append(self._target_estimate)
        elif self._target_uv_by_cam_override:
            merged_uv = dict(self._target_estimate.image_observations)
            merged_uv.update(self._target_uv_by_cam_override)
            self._target_estimate = replace(self._target_estimate, image_observations=merged_uv)

        # Compute digital-twin-derived grasp/release aperture spec when WorkcellDescription.v1 is loaded
        self._grasp_spec = None
        if self.use_twin_grasp_spec and self._workcell_desc is not None:
            sess_for_kin = self._ensure_session_open()
            try:
                self._grasp_spec = compute_twin_grasp_spec(
                    self._workcell_desc,
                    request.object_id,
                    aperture_to_command_fn=lambda w_m: so101_aperture_to_grip_pct(sess_for_kin.kin, w_m),
                    command_units_override="pct",
                )
            except Exception:
                self._grasp_spec = None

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
            metadata={
                "gateway_schema": GATEWAY_SCHEMA,
                "initial_target_source": self._target_estimate.source_method,
                "initial_pick_xyz_m": [round(float(v), 5) for v in self._cur_pick_xyz],
                "grasp_geometry_spec": (
                    None if self._grasp_spec is None else self._grasp_spec.to_json()
                ),
            },
        )

    def approach(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs
        assert self._request is not None
        assert self._target_estimate is not None
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        q_unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, self.open_grip_pct]
        q_seed = [-25.0, -16.0, 22.0, 70.0, 0.0 if self.align_jaw_to_board_y else -15.0, self.open_grip_pct]
        if attempt == 0:
            # If starting deeply folded (elbow_flex > 89 deg), depart monotonically outward along
            # elbow (-15 deg) + wrist (+15 deg) first so SyncRoute housing gap strictly opens!
            q_now = np.asarray(sess.measured_deg, dtype=np.float64)
            if float(q_now[2]) > 89.0:
                q_depart = [
                    float(q_now[0]),
                    float(q_now[1]),
                    float(q_now[2]) - 15.0,
                    float(q_now[3]) + 15.0,
                    float(q_now[4]),
                    float(q_now[5]),
                ]
                self._safe_move("unfold_depart", q_depart, max_speed_deg_s=20.0, hold_s=0.15)
            self._safe_move("unfold_high", q_unfold, max_speed_deg_s=24.0, hold_s=0.35)
        p_pre = self._cur_pick_xyz.copy()
        p_pre[2] = self._cur_pick_xyz[2] + self._request.approach_clearance_m
        hover_pitch = 10.0 if self.use_constant_pitch_cartesian_z else 21.0
        self._q_pre = solve_pinch_ik(
            sess.kin,
            p_pre,
            gripper_pct=self.open_grip_pct,
            seed_deg=q_seed,
            pitch_deg=hover_pitch,
            align_jaw_to_board_y=self.align_jaw_to_board_y,
        )
        self._safe_move(f"pre_grasp_a{attempt}", self._q_pre, max_speed_deg_s=20.0, hold_s=0.30)

        # Reusable robot-independent pre-grasp alignment gate:
        # - When allow_visual_servo=False: 1 passive probe (records diagnostics without moving).
        # - When allow_visual_servo=True: up to max_visual_servo_iters bounded, SyncRoute-checked
        #   visual trims using feature-matched FK reference (fixed_tip -> closed_2pct_fk;
        #   open_midpoint -> open_mid_fk).
        events: list[dict[str, Any]] = []
        if (
            self._cam_cal is not None
            and hasattr(sess, "snapshot_live")
            and bool(getattr(sess, "record_cameras", False))
        ):
            mode = "closed_loop" if self._request.allow_visual_servo else "passive_probe"
            n_iters = max(1, int(self._request.max_visual_servo_iters)) if self._request.allow_visual_servo else 1
            for iter_i in range(n_iters):
                t_probe = time.monotonic()
                hold_lbl = (
                    f"servo_probe_a{attempt}"
                    if mode == "passive_probe"
                    else f"servo_settle_a{attempt}_i{iter_i}"
                )
                self._safe_move(hold_lbl, None, hold_s=0.20)
                snap_cams = (
                    tuple(dict.fromkeys((*self.visual_servo_cams, "innomaker_312")))
                    if self._fiducial_map is not None
                    else self.visual_servo_cams
                )
                snaps = sess.snapshot_live(
                    cams=snap_cams,
                    min_host_s=t_probe,
                    wait_timeout_s=0.55,
                )
                now_mono = time.monotonic()
                fk_now = sess.kin.fk(sess.measured_deg)
                # Online dynamic AprilTag hand-eye recalibration for rubber-band wrist camera
                if (
                    self._fiducial_map is not None
                    and "innomaker_312" in snaps
                    and snaps["innomaker_312"].get("image") is not None
                    and "jaw_xmat_3x3" in fk_now
                ):
                    T_wg = make_se3(
                        np.asarray(fk_now["jaw_xmat_3x3"], dtype=np.float64),
                        np.asarray(fk_now["jaw_xyz_m"], dtype=np.float64),
                    )
                    dyn_wrist = calibrate_wrist_camera_from_apriltags(
                        snaps["innomaker_312"]["image"],
                        camera_id="innomaker_312",
                        parent_link_frame="left_gripper",
                        T_world_parent_4x4=T_wg,
                        fiducial_map=self._fiducial_map,
                        K=self._wrist_K,
                        dist_coeffs=self._wrist_dist,
                        T_parent_cam_prior=self._T_gripper_cam_prior,
                        observed_monotonic_s=float(snaps["innomaker_312"].get("host_monotonic_s") or now_mono),
                    )
                    self._dynamic_wrist_extrinsics.append(dyn_wrist)
                    if dyn_wrist.valid and dyn_wrist.T_parent_cam_4x4 is not None:
                        self._T_gripper_cam_prior = np.asarray(dyn_wrist.T_parent_cam_4x4, dtype=np.float64)
                open_mid_fk = 0.5 * (
                    np.asarray(fk_now["fixed_tip_xyz_m"], dtype=np.float64)
                    + np.asarray(fk_now["moving_tip_xyz_m"], dtype=np.float64)
                )
                fk_cal_ref = sess.kin.fk(list(sess.measured_deg[:5]) + [2.0])
                fixed_cal_ref_fk = 0.5 * (
                    np.asarray(fk_cal_ref["fixed_tip_xyz_m"], dtype=np.float64)
                    + np.asarray(fk_cal_ref["moving_tip_xyz_m"], dtype=np.float64)
                )
                fk_closed = sess.kin.fk(list(sess.measured_deg[:5]) + [6.0])
                closed_pinch_fk = 0.5 * (
                    np.asarray(fk_closed["fixed_tip_xyz_m"], dtype=np.float64)
                    + np.asarray(fk_closed["moving_tip_xyz_m"], dtype=np.float64)
                )
                est_xyz = np.asarray(self._target_estimate.pose_world_m, dtype=np.float64)
                target_above = np.array(
                    [est_xyz[0], est_xyz[1], closed_pinch_fk[2]], dtype=np.float64
                )

                residuals: dict[str, list[float]] = {}
                cam_diag: dict[str, dict[str, Any]] = {}
                ov_det: dict[str, Any] | None = None
                ov_stamp: float | None = None
                for cam in self.visual_servo_cams:
                    if cam not in snaps or cam not in self._cam_cal.projections:
                        continue
                    pred_open_uv = self._cam_cal.project(cam, open_mid_fk)
                    pred_fixed_cal_uv = self._cam_cal.project(cam, fixed_cal_ref_fk)
                    pred_closed_uv = self._cam_cal.project(cam, closed_pinch_fk)
                    roi_uv = pred_fixed_cal_uv if cam == "logitech_overhead" else pred_open_uv
                    det = detect_pink_jaw_centroid(
                        snaps[cam]["image"],
                        cam,
                        roi_center=(float(roi_uv[0]), float(roi_uv[1])),
                        roi_radius_px=130 if cam == "logitech_overhead" else 170,
                        bg_bgr=self._before_frames.get(cam),
                    )
                    if det is None:
                        continue
                    feat_kind = str(det.get("observed_feature_kind", "open_midpoint"))
                    pred_ref_uv = (
                        pred_fixed_cal_uv
                        if (cam == "logitech_overhead" and feat_kind == "fixed_tip")
                        else pred_open_uv
                    )
                    if cam in self._target_estimate.image_observations:
                        uv_targ = np.asarray(
                            self._target_estimate.image_observations[cam], dtype=np.float64
                        )
                        uv_shift_z = (
                            self._cam_cal.project(cam, target_above)
                            - self._cam_cal.project(cam, est_xyz)
                        )
                        des_closed_uv = uv_targ + uv_shift_z
                    else:
                        des_closed_uv = self._cam_cal.project(cam, target_above)
                    des_ref_uv = des_closed_uv + (pred_ref_uv - pred_closed_uv)
                    jaw_uv = np.array([det["u"], det["v"]], dtype=np.float64)
                    duv = des_ref_uv - jaw_uv
                    residuals[cam] = [float(duv[0]), float(duv[1])]
                    cam_diag[cam] = {
                        "jaw_uv": [round(float(jaw_uv[0]), 1), round(float(jaw_uv[1]), 1)],
                        "pred_uv": [round(float(pred_ref_uv[0]), 1), round(float(pred_ref_uv[1]), 1)],
                        "des_ref_uv": [round(float(des_ref_uv[0]), 1), round(float(des_ref_uv[1]), 1)],
                        "duv_px": [round(float(duv[0]), 1), round(float(duv[1]), 1)],
                        "observed_feature_kind": feat_kind,
                        "lighting_branch": det.get("lighting_branch"),
                        "confidence": det.get("confidence"),
                        "age_ms": snaps[cam].get("age_ms"),
                    }
                    if cam == "logitech_overhead":
                        ov_det = det
                        if snaps[cam].get("host_monotonic_s") is not None:
                            ov_stamp = float(snaps[cam]["host_monotonic_s"])
                    # Save lightweight visual alignment overlay for auditability
                    vis = snaps[cam]["image"].copy()
                    cv2.circle(vis, (int(round(jaw_uv[0])), int(round(jaw_uv[1]))), 10, (0, 0, 255), 2)
                    cv2.circle(vis, (int(round(des_ref_uv[0])), int(round(des_ref_uv[1]))), 10, (0, 255, 0), 2)
                    cv2.line(
                        vis,
                        (int(round(jaw_uv[0])), int(round(jaw_uv[1]))),
                        (int(round(des_ref_uv[0])), int(round(des_ref_uv[1]))),
                        (0, 255, 255),
                        2,
                    )
                    self.out_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(self.out_dir / f"servo_a{attempt}_i{iter_i}_{cam}.jpg"), vis)

                has_xy = "logitech_overhead" in residuals
                ee_obs = EndEffectorObservation(
                    pose_world_m=(
                        float(closed_pinch_fk[0]),
                        float(closed_pinch_fk[1]),
                        float(closed_pinch_fk[2]),
                    ),
                    observed_feature_kind=(
                        str(ov_det.get("observed_feature_kind", "fixed_tip"))
                        if ov_det is not None
                        else "none"
                    ),
                    confidence=float(ov_det.get("confidence", 0.0)) if ov_det is not None else 0.0,
                    observed_monotonic_s=ov_stamp if ov_stamp is not None else now_mono,
                    max_age_s=self.alignment_policy.max_age_s,
                    calibration_id="bench_cameras",
                    calibration_sha256=self._cam_cal_sha256,
                    image_observations=cam_diag,
                    has_full_xy_observability=has_xy,
                    abstention_reason=None if has_xy else "overhead_jaw_not_detected",
                )
                raw_delta: np.ndarray | None = None
                if has_xy:
                    raw_delta = self._cam_cal.solve_3d_delta_from_uv_residuals(
                        closed_pinch_fk, residuals, fix_z=True, max_xy_m=0.030
                    )

                decision = compute_bounded_alignment_correction(
                    anchor_target_m=self._anchor_pick_xyz,
                    current_target_m=self._cur_pick_xyz,
                    raw_delta_xyz_m=raw_delta,
                    target_estimate=self._target_estimate,
                    ee_observation=ee_obs,
                    expected_calibration_sha256=self._cam_cal_sha256 or "",
                    now_monotonic_s=now_mono,
                    policy=self.alignment_policy,
                    feasibility_check_fn=(
                        self._check_target_feasible if mode == "closed_loop" else None
                    ),
                    mode=mode,
                )
                self._alignment_decisions.append(decision)
                diag: dict[str, Any] = {
                    "attempt": attempt,
                    "iter": iter_i,
                    "mode": mode,
                    "cams": cam_diag,
                    "decision": decision.to_json(),
                }
                if not has_xy:
                    diag["skipped"] = "overhead_jaw_not_detected"
                elif decision.action == "abstain":
                    diag["skipped"] = decision.reason
                if hasattr(sess, "servo_events"):
                    sess.servo_events.append(diag)
                events.append(diag)

                if mode == "closed_loop" and decision.action == "apply_correction":
                    self._cur_pick_xyz = np.asarray(decision.proposed_target_m, dtype=np.float64)
                    p_pre_trim = self._cur_pick_xyz.copy()
                    p_pre_trim[2] = self._cur_pick_xyz[2] + self._request.approach_clearance_m
                    self._q_pre = solve_pinch_ik(
                        sess.kin,
                        p_pre_trim,
                        gripper_pct=self.open_grip_pct,
                        seed_deg=self._q_pre,
                        pitch_deg=hover_pitch,
                        align_jaw_to_board_y=self.align_jaw_to_board_y,
                    )
                    self._safe_move(
                        f"servo_trim_a{attempt}_i{iter_i}",
                        self._q_pre,
                        max_speed_deg_s=14.0,
                        hold_s=0.25,
                    )
                else:
                    break

        # Optional wrist-camera pixel-space IBVS + pre-head corridor gate (invariant to wrist mount drift)
        last_wrist_gate: WristCorridorGateResult | None = None
        if (
            self.enable_wrist_ibvs
            and hasattr(sess, "snapshot_live")
            and bool(getattr(sess, "record_cameras", False))
        ):
            dwell_s = self.wrist_ibvs_policy.min_dwell_s + self.wrist_ibvs_policy.camera_latency_offset_s
            n_wrist_iters = max(1, int(self._request.max_visual_servo_iters)) if self._request.allow_visual_servo else 1
            for w_i in range(n_wrist_iters):
                t_w = time.monotonic()
                self._safe_move(f"wrist_ibvs_dwell_a{attempt}_i{w_i}", None, hold_s=dwell_s)
                wsnaps = sess.snapshot_live(cams=("innomaker_312",), min_host_s=t_w + 0.10, wait_timeout_s=0.65)
                w_entry = wsnaps.get("innomaker_312") if isinstance(wsnaps, Mapping) else None
                if not w_entry or w_entry.get("image") is None:
                    break
                w_now = time.monotonic()
                w_obs = detect_wrist_jaw_and_target(
                    w_entry["image"],
                    camera_id="innomaker_312",
                    observed_monotonic_s=float(w_entry.get("host_monotonic_s") or w_now),
                    dwell_elapsed_s=max(dwell_s, w_now - t_w),
                    expected_rel_uv=self.wrist_expected_rel_uv,
                )
                fk_w = sess.kin.fk(sess.measured_deg)
                j_world = (
                    self._wrist_jacobian_override
                    if self._wrist_jacobian_override is not None
                    else compute_jaw_frame_wrist_jacobian(fk_w["jaw_open_axis"][:2])
                )
                self.wrist_jacobian_xy_m_per_px = j_world
                gate, w_dec = compute_wrist_ibvs_decision(
                    anchor_target_m=self._anchor_pick_xyz,
                    current_target_m=self._cur_pick_xyz,
                    obs=w_obs,
                    expected_rel_uv=self.wrist_expected_rel_uv,
                    jacobian_xy_m_per_px=j_world,
                    expected_calibration_sha256=self._cam_cal_sha256 or "",
                    now_monotonic_s=w_now,
                    policy=self.wrist_ibvs_policy,
                    feasibility_check_fn=(
                        self._check_target_feasible if self._request.allow_visual_servo else None
                    ),
                    mode="closed_loop_wrist_ibvs" if self._request.allow_visual_servo else "passive_wrist_ibvs",
                )
                last_wrist_gate = gate
                self._last_wrist_corridor_margin_px = gate.corridor_margin_px
                if w_obs.jaw_fixed_uv is not None:
                    self._last_unoccluded_jaw_fixed_uv = w_obs.jaw_fixed_uv
                if w_obs.jaw_moving_uv is not None:
                    self._last_unoccluded_jaw_moving_uv = w_obs.jaw_moving_uv
                self._last_pre_close_wrist_error_mm = (
                    None
                    if gate.pixel_error_uv is None
                    else float(np.linalg.norm(j_world @ np.asarray(gate.pixel_error_uv, dtype=np.float64)) * 1000.0)
                )
                self._alignment_decisions.append(w_dec)
                # Save wrist-cam IBVS audit overlay
                vis_w = w_entry["image"].copy()
                if w_obs.jaw_fixed_uv is not None:
                    fu, fv = int(round(w_obs.jaw_fixed_uv[0])), int(round(w_obs.jaw_fixed_uv[1]))
                    cv2.circle(vis_w, (fu, fv), 12, (255, 0, 255), 3)
                    eu = int(round(w_obs.jaw_fixed_uv[0] + self.wrist_expected_rel_uv[0]))
                    ev = int(round(w_obs.jaw_fixed_uv[1] + self.wrist_expected_rel_uv[1]))
                    cv2.circle(vis_w, (eu, ev), 14, (0, 255, 0), 3)
                    if w_obs.target_uv is not None:
                        tu, tv = int(round(w_obs.target_uv[0])), int(round(w_obs.target_uv[1]))
                        cv2.circle(vis_w, (tu, tv), 14, (0, 0, 255), 3)
                        cv2.line(vis_w, (tu, tv), (eu, ev), (0, 255, 255), 3)
                if w_obs.jaw_moving_uv is not None:
                    mu, mv = int(round(w_obs.jaw_moving_uv[0])), int(round(w_obs.jaw_moving_uv[1]))
                    cv2.circle(vis_w, (mu, mv), 12, (255, 255, 0), 3)
                self.out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.out_dir / f"wrist_ibvs_a{attempt}_i{w_i}.jpg"), vis_w)

                w_diag = {
                    "attempt": attempt,
                    "iter": w_i,
                    "mode": w_dec.mode,
                    "wrist_obs": w_obs.to_json(),
                    "corridor_gate": gate.to_json(),
                    "pre_close_wrist_error_mm": (
                        None if self._last_pre_close_wrist_error_mm is None else round(self._last_pre_close_wrist_error_mm, 2)
                    ),
                    "decision": w_dec.to_json(),
                }
                if hasattr(sess, "servo_events"):
                    sess.servo_events.append(w_diag)
                events.append(w_diag)
                if self._request.allow_visual_servo and w_dec.action == "apply_correction":
                    self._cur_pick_xyz = np.asarray(w_dec.proposed_target_m, dtype=np.float64)
                    p_pre_w = self._cur_pick_xyz.copy()
                    p_pre_w[2] = self._cur_pick_xyz[2] + self._request.approach_clearance_m
                    self._q_pre = solve_pinch_ik(
                        sess.kin,
                        p_pre_w,
                        gripper_pct=self.open_grip_pct,
                        seed_deg=self._q_pre,
                        pitch_deg=hover_pitch,
                        align_jaw_to_board_y=self.align_jaw_to_board_y,
                    )
                    self._safe_move(
                        f"wrist_ibvs_trim_a{attempt}_i{w_i}",
                        self._q_pre,
                        max_speed_deg_s=14.0,
                        hold_s=0.20,
                    )
                else:
                    break

            if (
                self.require_wrist_corridor_clear
                and self._request.allow_visual_servo
                and last_wrist_gate is not None
                and last_wrist_gate.corridor_margin_px is not None
                and float(last_wrist_gate.corridor_margin_px) < 0.0
            ):
                t1 = time.monotonic()
                return PhaseOutcome(
                    phase=LifecyclePhase.APPROACH,
                    ok=False,
                    status="wrist_corridor_abstain",
                    started_s=0.0,
                    ended_s=t1 - t0,
                    duration_s=t1 - t0,
                    message=(
                        f"Abstained before descent: target remained outside dual-claw corridor "
                        f"(margin={last_wrist_gate.corridor_margin_px:.1f} px < 0)."
                    ),
                    failure_code="wrist_corridor_misaligned",
                    metrics={
                        "corridor_margin_px": round(float(last_wrist_gate.corridor_margin_px), 2),
                        "pre_close_wrist_error_mm": (
                            None
                            if self._last_pre_close_wrist_error_mm is None
                            else round(self._last_pre_close_wrist_error_mm, 2)
                        ),
                    },
                    events=tuple(events),
                )

        max_pc_retracks = (
            max(0, int(self.pre_close_pocket_policy.max_retracks))
            if (self.enable_pre_close_pocket_gate and self.enable_wrist_ibvs and self._request.allow_visual_servo)
            else 0
        )
        for pc_iter in range(max_pc_retracks + 1):
            p_desc_start = self._cur_pick_xyz.copy()
            p_desc_start[2] = self._cur_pick_xyz[2] + self._request.approach_clearance_m
            desc_label = f"descend_a{attempt}" if pc_iter == 0 else f"descend_a{attempt}_pc{pc_iter}"
            if self.use_constant_pitch_cartesian_z:
                self._q_desc, _ = self._safe_move_cartesian_z(
                    desc_label,
                    p_desc_start,
                    self._cur_pick_xyz,
                    gripper_pct=self.open_grip_pct,
                    seed_deg=self._q_pre,
                    pitch_deg=10.0,
                    max_speed_deg_s=11.0,
                    hold_s=0.30,
                    n_steps=8,
                )
            else:
                self._q_desc = solve_pinch_ik(
                    sess.kin,
                    self._cur_pick_xyz,
                    gripper_pct=self.open_grip_pct,
                    seed_deg=self._q_pre,
                    pitch_deg=10.0,
                    align_jaw_to_board_y=self.align_jaw_to_board_y,
                )
                self._safe_move(desc_label, self._q_desc, max_speed_deg_s=11.0, hold_s=0.30)
            self._at_board_level = True

            if not (
                self.enable_pre_close_pocket_gate
                and self.enable_wrist_ibvs
                and hasattr(sess, "snapshot_live")
                and bool(getattr(sess, "record_cameras", False))
            ):
                break

            t_pc = time.monotonic()
            self._safe_move(f"pre_close_dwell_a{attempt}_c{pc_iter}", None, hold_s=0.20)
            pc_snaps = sess.snapshot_live(cams=("innomaker_312",), min_host_s=t_pc + 0.05, wait_timeout_s=0.65)
            pc_entry = pc_snaps.get("innomaker_312") if isinstance(pc_snaps, Mapping) else None
            if not pc_entry or pc_entry.get("image") is None:
                break

            pc_now = time.monotonic()
            pc_obs = detect_wrist_pre_close_pocket(
                pc_entry["image"],
                jaw_anchor_uv=self._last_unoccluded_jaw_fixed_uv,
                moving_jaw_anchor_uv=self._last_unoccluded_jaw_moving_uv,
                expected_rel_uv=self.wrist_pre_close_expected_rel_uv,
                camera_id="innomaker_312",
                observed_monotonic_s=float(pc_entry.get("host_monotonic_s") or pc_now),
                min_object_area_px=self.pre_close_pocket_policy.min_object_area_px,
            )
            fk_pc = sess.kin.fk(sess.measured_deg)
            j_pc = (
                self._wrist_jacobian_override
                if self._wrist_jacobian_override is not None
                else compute_jaw_frame_wrist_jacobian(fk_pc["jaw_open_axis"][:2])
            )
            pc_gate = evaluate_pre_close_pocket_gate(
                pc_obs,
                self.wrist_pre_close_expected_rel_uv,
                policy=self.pre_close_pocket_policy,
            )
            self._last_pre_close_pocket_gate = pc_gate
            if pc_gate.pixel_error_uv is not None:
                self._last_pre_close_wrist_error_mm = float(
                    np.linalg.norm(j_pc @ np.asarray(pc_gate.pixel_error_uv, dtype=np.float64)) * 1000.0
                )

            # Save annotated pre-close pocket audit overlay
            vis_pc = pc_entry["image"].copy()
            if pc_obs.jaw_anchor_uv is not None:
                fu, fv = int(round(pc_obs.jaw_anchor_uv[0])), int(round(pc_obs.jaw_anchor_uv[1]))
                cv2.line(vis_pc, (fu, 0), (fu, vis_pc.shape[0]), (255, 0, 255), 2)
                cv2.line(vis_pc, (0, fv), (vis_pc.shape[1], fv), (255, 0, 255), 2)
                cv2.rectangle(vis_pc, (fu - 90, fv + 125), (fu + 90, fv + 255), (255, 255, 0), 2)
                eu = int(round(pc_obs.jaw_anchor_uv[0] + self.wrist_pre_close_expected_rel_uv[0]))
                ev = int(round(pc_obs.jaw_anchor_uv[1] + self.wrist_pre_close_expected_rel_uv[1]))
                cv2.circle(vis_pc, (eu, ev), 14, (0, 255, 0), 3)
                if pc_obs.target_uv is not None:
                    tu, tv = int(round(pc_obs.target_uv[0])), int(round(pc_obs.target_uv[1]))
                    cv2.circle(vis_pc, (tu, tv), 14, (0, 0, 255), 3)
                    cv2.line(vis_pc, (tu, tv), (eu, ev), (0, 255, 255), 3)
            banner_col = (80, 255, 80) if pc_gate.ok else (80, 80, 255)
            cv2.rectangle(vis_pc, (0, 0), (vis_pc.shape[1], 36), (0, 0, 0), -1)
            cv2.putText(
                vis_pc,
                f"pre_close a{attempt} c{pc_iter} | {pc_gate.status} | fill={pc_gate.pinch_fill_fraction:.1%} | err={pc_gate.pixel_error_uv}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                banner_col,
                2,
                cv2.LINE_AA,
            )
            self.out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.out_dir / f"pre_close_pocket_a{attempt}_c{pc_iter}.jpg"), vis_pc)

            if pc_gate.ok or not self._request.allow_visual_servo:
                _, pc_dec = compute_pre_close_retract_decision(
                    anchor_target_m=self._anchor_pick_xyz,
                    current_target_m=self._cur_pick_xyz,
                    obs=pc_obs,
                    expected_rel_uv=self.wrist_pre_close_expected_rel_uv,
                    jacobian_xy_m_per_px=j_pc,
                    expected_calibration_sha256=self._cam_cal_sha256 or "",
                    now_monotonic_s=pc_now,
                    policy=self.pre_close_pocket_policy,
                    feasibility_check_fn=None,
                    mode="pre_close_pocket_verified" if pc_gate.ok else "passive_pre_close_pocket",
                )
                self._alignment_decisions.append(pc_dec)
                pc_diag = {
                    "attempt": attempt,
                    "pre_close_iter": pc_iter,
                    "mode": pc_dec.mode,
                    "pre_close_obs": pc_obs.to_json(),
                    "pre_close_gate": pc_gate.to_json(),
                    "decision": pc_dec.to_json(),
                }
                if hasattr(sess, "servo_events"):
                    sess.servo_events.append(pc_diag)
                events.append(pc_diag)
                break

            # Never close blindly on empty air: retract vertically to safe +44 mm hover FIRST,
            # so SyncRoute feasibility checks the actual hover-to-trimmed-hover motion (not board-level drag)!
            if self.use_constant_pitch_cartesian_z:
                self._q_pre, _ = self._safe_move_cartesian_z(
                    f"pre_close_retract_a{attempt}_c{pc_iter}",
                    self._cur_pick_xyz,
                    p_desc_start,
                    gripper_pct=self.open_grip_pct,
                    seed_deg=self._q_desc,
                    pitch_deg=10.0,
                    max_speed_deg_s=13.0,
                    hold_s=0.15,
                    n_steps=6,
                )
            else:
                self._safe_move(
                    f"pre_close_retract_a{attempt}_c{pc_iter}",
                    self._q_pre,
                    max_speed_deg_s=13.0,
                    hold_s=0.15,
                )
            self._at_board_level = False

            pc_gate, pc_dec = compute_pre_close_retract_decision(
                anchor_target_m=self._anchor_pick_xyz,
                current_target_m=self._cur_pick_xyz,
                obs=pc_obs,
                expected_rel_uv=self.wrist_pre_close_expected_rel_uv,
                jacobian_xy_m_per_px=j_pc,
                expected_calibration_sha256=self._cam_cal_sha256 or "",
                now_monotonic_s=pc_now,
                policy=self.pre_close_pocket_policy,
                feasibility_check_fn=self._check_target_feasible,
                mode="pre_close_pocket_retract",
            )
            self._alignment_decisions.append(pc_dec)
            pc_diag = {
                "attempt": attempt,
                "pre_close_iter": pc_iter,
                "mode": pc_dec.mode,
                "pre_close_obs": pc_obs.to_json(),
                "pre_close_gate": pc_gate.to_json(),
                "decision": pc_dec.to_json(),
            }
            if hasattr(sess, "servo_events"):
                sess.servo_events.append(pc_diag)
            events.append(pc_diag)

            if pc_iter < max_pc_retracks and pc_dec.action == "apply_correction":
                self._cur_pick_xyz = np.asarray(pc_dec.proposed_target_m, dtype=np.float64)
                p_pre_pc = self._cur_pick_xyz.copy()
                p_pre_pc[2] = self._cur_pick_xyz[2] + self._request.approach_clearance_m
                self._q_pre = solve_pinch_ik(
                    sess.kin,
                    p_pre_pc,
                    gripper_pct=self.open_grip_pct,
                    seed_deg=self._q_pre,
                    pitch_deg=hover_pitch,
                    align_jaw_to_board_y=self.align_jaw_to_board_y,
                )
                self._safe_move(
                    f"pre_close_trim_a{attempt}_c{pc_iter}",
                    self._q_pre,
                    max_speed_deg_s=14.0,
                    hold_s=0.20,
                )
                continue

            t1 = time.monotonic()
            return PhaseOutcome(
                phase=LifecyclePhase.APPROACH,
                ok=False,
                status="pre_close_pocket_abstain",
                started_s=0.0,
                ended_s=t1 - t0,
                duration_s=t1 - t0,
                message=(
                    f"Abstained before closing jaws: pre-close pocket check failed "
                    f"(status={pc_gate.status}, fill={pc_gate.pinch_fill_fraction:.1%}, "
                    f"err_uv={pc_gate.pixel_error_uv}, reason={pc_gate.abstention_reason})."
                ),
                failure_code="pre_close_pocket_misaligned",
                metrics={
                    "pre_close_pinch_fill": round(float(pc_gate.pinch_fill_fraction), 4),
                    "pre_close_error_norm_px": (
                        None if pc_gate.pixel_error_norm is None else round(float(pc_gate.pixel_error_norm), 2)
                    ),
                },
                events=tuple(events),
            )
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
        self._last_measured_grip_pct = meas_g
        latched = res["latched_grip_pct"]
        caught = bool(latched is not None and meas_g >= self.min_grasp_width_pct)
        self._grasp_succeeded = caught
        if self._grasp_spec is not None:
            ap_info = classify_grasp_latch(self._grasp_spec, meas_g)
        else:
            ap_cls = (
                "empty_air"
                if meas_g < self.min_grasp_width_pct
                else ("edge_pinch" if meas_g < 6.0 else ("full_waist" if meas_g <= 14.5 else "oversized_jam"))
            )
            ap_info = {
                "classification": ap_cls,
                "measured_command": round(meas_g, 4),
                "within_full_waist_band": ap_cls == "full_waist",
            }
        self._last_grasp_aperture_class = str(ap_info["classification"])
        self._last_grasp_aperture_info = ap_info
        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.GRASP,
            ok=caught,
            status="grasp_latched" if caught else "grasp_missed",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=(
                f"Contact-latched grasp at {meas_g:.2f}% ({self._last_grasp_aperture_class})."
                if caught
                else f"Grasp missed (meas={meas_g:.2f}%, latched={latched}, class={self._last_grasp_aperture_class})."
            ),
            failure_code=None if caught else "grasp_failed",
            metrics={
                "measured_grip_pct": round(meas_g, 2),
                "latched_grip_pct": None if latched is None else round(float(latched), 2),
                "grasp_aperture_class": self._last_grasp_aperture_class,
                "within_full_waist_band": bool(ap_info.get("within_full_waist_band", False)),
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
            sess.kin,
            p_lift,
            gripper_pct=0.0,
            seed_deg=self._q_pre,
            pitch_deg=33.0,
            align_jaw_to_board_y=self.align_jaw_to_board_y,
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
        self._last_measured_grip_pct = meas_g
        slipped = meas_g < (self.min_grasp_width_pct * 0.8)
        self._slip_detected = slipped
        self._lift_succeeded = not slipped

        # Read-only post-lift wrist-camera retention check & mid-lift overhead board-vacancy capture (N4)
        self._last_wrist_retention = None
        if hasattr(sess, "snapshot_live") and bool(getattr(sess, "record_cameras", False)):
            snaps_lift = sess.snapshot_live(
                cams=("innomaker_312", "logitech_overhead"),
                wait_timeout_s=0.45,
            )
            w_lift = snaps_lift.get("innomaker_312") if isinstance(snaps_lift, Mapping) else None
            if w_lift and w_lift.get("image") is not None:
                self._last_wrist_retention = detect_wrist_grasp_retention(
                    w_lift["image"],
                    camera_id="innomaker_312",
                    observed_monotonic_s=float(w_lift.get("host_monotonic_s") or time.monotonic()),
                )
                self.out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.out_dir / "lift_wrist_retention.jpg"), w_lift["image"])
            ov_lift = snaps_lift.get("logitech_overhead") if isinstance(snaps_lift, Mapping) else None
            if ov_lift and ov_lift.get("image") is not None:
                self._mid_lift_overhead_frame = ov_lift["image"]
                self.out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.out_dir / "mid_lift_logitech_overhead.jpg"), ov_lift["image"])

        t1 = time.monotonic()
        lift_metrics: dict[str, Any] = {"measured_grip_pct": round(meas_g, 2), "slip_detected": slipped}
        if self._last_wrist_retention is not None:
            lift_metrics["wrist_retention"] = self._last_wrist_retention.to_json()
        return PhaseOutcome(
            phase=LifecyclePhase.LIFT,
            ok=not slipped,
            status="lifted" if not slipped else "object_slip",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Lift hold completed with grip={meas_g:.2f}%.",
            failure_code=None if not slipped else "object_slip",
            metrics=lift_metrics,
        )

    def place(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        del plan, obs, attempt
        assert self._request is not None
        sess = self._ensure_session_open()
        t0 = time.monotonic()
        place_xyz = np.asarray(self._request.place_pose_target_m, dtype=np.float64)
        # For in-place pick-and-replace benchmarks (P -> lift -> P), once closed-loop wrist IBVS
        # has visually centered the jaws on the physical object at self._cur_pick_xyz, return it to
        # that exact visually-aligned FK coordinate rather than an uncompensated initial hint.
        is_in_place = str((self._request.extra or {}).get("benchmark_kind", "")) == "in_place_pick_and_replace"
        has_wrist_align = any(
            d.mode == "closed_loop_wrist_ibvs" and d.action in ("apply_correction", "within_tolerance")
            for d in self._alignment_decisions
        )
        if is_in_place and has_wrist_align:
            place_xyz = self._cur_pick_xyz.copy()
        p_hi = place_xyz.copy()
        p_hi[2] = max(place_xyz[2] + self._request.lift_height_m, self._cur_pick_xyz[2] + self._request.lift_height_m)
        q_hi = solve_pinch_ik(
            sess.kin,
            p_hi,
            gripper_pct=0.0,
            seed_deg=self._q_lift,
            pitch_deg=33.0,
            align_jaw_to_board_y=self.align_jaw_to_board_y,
        )
        self._safe_move("carry_to_place", q_hi, max_speed_deg_s=13.0, hold_s=0.45, grip_contact_latch=True)

        p_dn = place_xyz.copy()
        p_dn[2] = place_xyz[2] + 0.003
        # Reference place IK to actual latched grasp width (eliminating asymmetric 6%-vs-latched jaw offset)
        place_pinch_ref_pct = (
            float(np.clip(self._last_measured_grip_pct, 4.0, 20.0))
            if (self.use_twin_grasp_spec and self._last_measured_grip_pct is not None and self._last_measured_grip_pct >= self.min_grasp_width_pct)
            else 6.0
        )
        q_dn = solve_pinch_ik(
            sess.kin,
            p_dn,
            gripper_pct=0.0,
            seed_deg=q_hi,
            pitch_deg=12.0,
            pinch_ref_grip_pct=place_pinch_ref_pct,
            align_jaw_to_board_y=self.align_jaw_to_board_y,
        )
        res_dn = self._safe_move("lower_to_place", q_dn, max_speed_deg_s=11.0, hold_s=0.35, grip_contact_latch=True)
        self._at_board_level = True

        fk_rel = sess.kin.fk(list(res_dn["measured_deg"][:5]) + [place_pinch_ref_pct])
        self._release_pinch_xyz = 0.5 * (
            np.asarray(fk_rel["fixed_tip_xyz_m"], dtype=np.float64)
            + np.asarray(fk_rel["moving_tip_xyz_m"], dtype=np.float64)
        )

        # Twin-derived tight release opening (avoids 3.4x wide sweep & asymmetric release kick)
        if self.use_twin_grasp_spec and self._grasp_spec is not None:
            release_grip_pct = compute_release_command_from_latch(
                self._grasp_spec,
                latched_command=self._last_measured_grip_pct,
                min_delta_past_latch=4.5,
                max_command=min(max(self.open_grip_pct, 18.0), 20.0),
            )
            retreat_clear_m = float(self._grasp_spec.vertical_retreat_clear_m)
        else:
            release_grip_pct = max(self.open_grip_pct, 26.0)
            retreat_clear_m = 0.045

        q_rel = q_dn[:5] + [float(release_grip_pct)]
        self._safe_move(
            "release_open",
            q_rel,
            max_speed_deg_s=14.0,
            max_gripper_speed_pct_s=18.0,
            hold_s=0.40,
            grip_contact_latch=False,
        )
        if self.use_constant_pitch_cartesian_z:
            # Retreat vertically at constant 12 deg pitch until clear above object head BEFORE pitching up
            p_clear = p_dn.copy()
            p_clear[2] = p_dn[2] + retreat_clear_m
            q_clear, _ = self._safe_move_cartesian_z(
                "retreat_vertical_clear",
                p_dn,
                p_clear,
                gripper_pct=float(release_grip_pct),
                seed_deg=q_rel,
                pitch_deg=12.0,
                pinch_ref_grip_pct=place_pinch_ref_pct,
                max_speed_deg_s=15.0,
                hold_s=0.10,
                n_steps=6,
            )
            p_ret = place_xyz.copy()
            p_ret[2] = place_xyz[2] + 0.070
            q_ret = solve_pinch_ik(
                sess.kin,
                p_ret,
                gripper_pct=float(release_grip_pct),
                seed_deg=q_clear,
                pitch_deg=26.0,
                align_jaw_to_board_y=self.align_jaw_to_board_y,
            )
            self._safe_move("retreat_up", q_ret, max_speed_deg_s=18.0, hold_s=0.30)
        else:
            p_ret = place_xyz.copy()
            p_ret[2] = place_xyz[2] + 0.070
            q_ret = solve_pinch_ik(
                sess.kin,
                p_ret,
                gripper_pct=float(release_grip_pct),
                seed_deg=q_hi,
                pitch_deg=26.0,
                align_jaw_to_board_y=self.align_jaw_to_board_y,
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

        events: list[dict[str, Any]] = []
        # Unobstructed retry re-localization (bounded + SyncRoute-checked): catches pawns nudged
        # during a missed grasp instead of blindly retrying empty air, and safely abstains if
        # nudged outside SyncRoute clearance!
        if (
            self.enable_retry_retrack
            and self._request is not None
            and self._request.allow_visual_servo
            and self._cam_cal is not None
            and hasattr(sess, "snapshot_live")
            and bool(getattr(sess, "record_cameras", False))
        ):
            t_snap = time.monotonic()
            snaps = sess.snapshot_live(
                cams=("logitech_overhead", "innomaker_833"),
                min_host_s=t_snap - 0.15,
                wait_timeout_s=0.55,
            )
            frames = {c: snaps[c]["image"] for c in ("logitech_overhead", "innomaker_833") if c in snaps}
            now_mono = time.monotonic()
            obs_ts = min(
                (
                    float(snaps[c]["host_monotonic_s"])
                    for c in frames
                    if snaps[c].get("host_monotonic_s") is not None
                ),
                default=now_mono,
            )
            est = self._localize_target_from_frames(
                frames,
                reference_xyz_m=self._anchor_pick_xyz,
                max_match_mm=35.0,
                observed_monotonic_s=obs_ts,
                max_age_s=30.0,
            )
            self._target_estimates_history.append(est)
            raw_delta = (
                np.asarray(est.pose_world_m, dtype=np.float64) - self._cur_pick_xyz
                if est.abstention_reason is None
                else None
            )
            if raw_delta is not None:
                raw_delta[2] = 0.0
            retrack_obs = EndEffectorObservation(
                pose_world_m=(
                    float(self._cur_pick_xyz[0]),
                    float(self._cur_pick_xyz[1]),
                    float(self._cur_pick_xyz[2]),
                ),
                observed_feature_kind="retry_board_retrack",
                confidence=est.confidence,
                observed_monotonic_s=obs_ts,
                max_age_s=5.0,
                calibration_id="bench_cameras",
                calibration_sha256=self._cam_cal_sha256,
                has_full_xy_observability=est.abstention_reason is None,
                abstention_reason=est.abstention_reason,
            )
            retrack_pol = replace(
                self.alignment_policy,
                max_age_s=5.0,
                damping_gain=1.0,
                max_step_xy_m=0.025,
                max_cumulative_xy_m=0.030,
            )
            decision = compute_bounded_alignment_correction(
                anchor_target_m=self._anchor_pick_xyz,
                current_target_m=self._cur_pick_xyz,
                raw_delta_xyz_m=raw_delta,
                target_estimate=est,
                ee_observation=retrack_obs,
                expected_calibration_sha256=self._cam_cal_sha256 or "",
                now_monotonic_s=now_mono,
                policy=retrack_pol,
                feasibility_check_fn=self._check_target_feasible,
                mode="retry_retrack",
            )
            self._alignment_decisions.append(decision)
            if decision.action == "apply_correction":
                self._cur_pick_xyz = np.asarray(decision.proposed_target_m, dtype=np.float64)
                self._target_estimate = est
            events.append({"retry_retrack": decision.to_json(), "target_estimate": est.to_json()})

        t1 = time.monotonic()
        return PhaseOutcome(
            phase=LifecyclePhase.RECOVERY,
            ok=True,
            status="recovered_to_unfold",
            started_s=0.0,
            ended_s=t1 - t0,
            duration_s=t1 - t0,
            message=f"Recovered from {failure.failure_code} on attempt {attempt}.",
            events=tuple(events),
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
            # Compute independent placement metrology if unobstructed before/after frames exist!
            if (
                self._cam_cal is not None
                and self._request is not None
                and self._before_frames
                and self._after_frames
            ):
                same_square = (
                    float(
                        np.linalg.norm(
                            np.asarray(self._request.place_pose_target_m[:2], dtype=np.float64)
                            - np.asarray(self._request.pick_pose_hint_m[:2], dtype=np.float64)
                        )
                    )
                    < 0.015
                    or str((self._request.extra or {}).get("benchmark_kind", "")) == "in_place_pick_and_replace"
                )
                if same_square:
                    self._independent_metrology = measure_in_place_pawn_return(
                        before_frames=self._before_frames,
                        after_frames=self._after_frames,
                        cal=self._cam_cal,
                        pick_target_m=self._request.pick_pose_hint_m,
                        place_target_m=self._request.place_pose_target_m,
                        mid_lift_overhead=self._mid_lift_overhead_frame,
                        out_proof_path=self.out_dir / "independent_metrology_proof.jpg",
                    )
                else:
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
            # Write auditable target localization & bounded alignment decisions
            if self._target_estimates_history or self._alignment_decisions:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                (self.out_dir / "alignment_decisions.json").write_text(
                    json.dumps(
                        {
                            "policy": self.alignment_policy.to_json(),
                            "calibration_sha256": self._cam_cal_sha256,
                            "anchor_pick_xyz_m": [round(float(v), 5) for v in self._anchor_pick_xyz],
                            "final_pick_xyz_m": [round(float(v), 5) for v in self._cur_pick_xyz],
                            "target_estimates": [t.to_json() for t in self._target_estimates_history],
                            "decisions": [d.to_json() for d in self._alignment_decisions],
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )

            # Construct and persist explicit PostGraspVerification (separating internal contact latch
            # from independent stereo metrology so encoder proxies are never mistaken for vision).
            if self._request is not None:
                metro = self._independent_metrology
                uses_indep = bool(metro is not None and metro.get("available"))
                if uses_indep and metro is not None:
                    err_mm = metro.get("placement_error_mm")
                    upright = metro.get("upright")
                    ver_passed = bool(
                        self._grasp_succeeded
                        and self._lift_succeeded
                        and not self._slip_detected
                        and metro.get("moved_detected", False)
                        and upright is True
                        and err_mm is not None
                        and float(err_mm) <= self._request.place_tolerance_m * 1000.0
                    )
                    abst_reason = None
                    if not ver_passed:
                        if not self._grasp_succeeded:
                            abst_reason = "grasp_contact_not_latched"
                        elif not metro.get("moved_detected", False):
                            abst_reason = "independent_vision_no_object_displacement"
                        elif upright is not True:
                            abst_reason = "independent_vision_object_not_upright"
                        elif err_mm is None or float(err_mm) > self._request.place_tolerance_m * 1000.0:
                            abst_reason = "independent_vision_placement_tolerance_exceeded"
                    self._post_grasp_verification = PostGraspVerification(
                        observed_contact=self._grasp_succeeded,
                        observed_width_or_pressure=self._last_measured_grip_pct,
                        observed_lift_held=self._lift_succeeded and not self._slip_detected,
                        observed_object_displacement_mm=metro.get("displacement_mm"),
                        observed_placement_error_mm=err_mm,
                        observed_upright=upright,
                        observed_height_mm=metro.get("end_height_mm"),
                        verification_source="independent_stereo_metrology_and_contact_latch",
                        uses_independent_sensors=True,
                        confidence=0.90 if metro.get("moved_detected") else 0.75,
                        fresh=True,
                        passed=ver_passed,
                        abstention_reason=abst_reason,
                    )
                else:
                    self._post_grasp_verification = PostGraspVerification(
                        observed_contact=self._grasp_succeeded,
                        observed_width_or_pressure=self._last_measured_grip_pct,
                        observed_lift_held=self._lift_succeeded and not self._slip_detected,
                        observed_object_displacement_mm=None,
                        observed_placement_error_mm=None,
                        observed_upright=None,
                        observed_height_mm=None,
                        verification_source="encoder_contact_latch_only",
                        uses_independent_sensors=False,
                        confidence=0.50 if self._grasp_succeeded else 0.0,
                        fresh=True,
                        passed=bool(
                            self._grasp_succeeded and self._lift_succeeded and not self._slip_detected
                        ),
                        abstention_reason="independent_stereo_metrology_unavailable",
                    )
                self.out_dir.mkdir(parents=True, exist_ok=True)
                (self.out_dir / "post_grasp_verification.json").write_text(
                    json.dumps(self._post_grasp_verification.to_json(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )

            if self._fixed_camera_drift_reports or self._dynamic_wrist_extrinsics:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                (self.out_dir / "dynamic_camera_calibration.json").write_text(
                    json.dumps(
                        {
                            "fiducial_map_sha256": (
                                None if self._fiducial_map is None else self._fiducial_map.map_sha256
                            ),
                            "fixed_camera_drift_reports": self._fixed_camera_drift_reports,
                            "wrist_camera_recalibrations": [
                                ext.to_json() for ext in self._dynamic_wrist_extrinsics
                            ],
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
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
