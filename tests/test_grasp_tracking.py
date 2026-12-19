"""Offline replay and adversarial tests for sim2claw.control.grasp_tracking."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.board_calibration import load_board_calibration
from sim2claw.control.chess_transfer import (
    IK_APPROACH_Z_M,
    IK_GRASP_Z_M,
    IK_PLACE_Z_M,
    jaw_tip_clearances_mm,
    pawn_alignment,
    pinch_board_mm,
    solve_square_ik,
)
from sim2claw.control.grasp_tracking import (
    BEND_JOINTS,
    FIXED_JOINTS,
    VerticalDescentConfig,
    evaluate_dense_tip_clearance,
    plan_vertical_descent,
)
from sim2claw.control.poses import JOINTS, joint_limits, load_calibration

OUTPUTS_ROOT = Path(__file__).resolve().parents[2] / "Gyroid" / "outputs" / "ros2-continuous-20261218"
STAGED_ROOT = OUTPUTS_ROOT / "pick-place-1820" / "staged"
HELD_POSE_BLIND_ROOT = OUTPUTS_ROOT / "held-pose-blind-1722"


def _load_json(path: Path) -> dict:
    assert path.exists(), f"Missing recorded evidence file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _make_hover_pair(
    square: str = "D2",
    *,
    hover_z_m: float = IK_APPROACH_Z_M,
    df_mm: float = 0.0,
    dr_mm: float = 0.0,
    gripper_pct: float = 23.545,
    residual_deg: dict[str, float] | None = None,
    board_cal=None,
) -> tuple[dict[str, float], dict[str, float]]:
    bcal = board_cal if board_cal is not None else load_board_calibration()
    planned = solve_square_ik(
        square,
        z_offset_m=hover_z_m,
        gripper_pct=gripper_pct,
        df_mm=df_mm,
        dr_mm=dr_mm,
        board_cal=bcal,
    )
    res = residual_deg or {
        "shoulder_pan": 0.35,
        "shoulder_lift": -0.22,
        "elbow_flex": -0.25,
        "wrist_flex": -0.60,
        "wrist_roll": 0.30,
    }
    measured = {j: planned[j] - float(res.get(j, 0.0)) for j in JOINTS}
    # Align wrist roll close to board file axis as at physical hover.
    measured["wrist_roll"] -= pawn_alignment(measured, bcal)["yaw_deg"] * 0.95
    planned["wrist_roll"] = measured["wrist_roll"] + float(res.get("wrist_roll", 0.0))
    return measured, planned


class TestActualPhysicalReplay:
    """Replay actual physical D1 hover->inspect records with zero hardware access."""

    def test_replay_pick_place_1820_staged_inspect_exact_match(self) -> None:
        bcal = load_board_calibration()
        align_rec = _load_json(STAGED_ROOT / "align" / "record.json")
        settle_rec = _load_json(STAGED_ROOT / "settle" / "record.json")
        inspect_rec = _load_json(STAGED_ROOT / "inspect" / "record.json")

        assert inspect_rec["board"] == bcal.calibration_id
        measured_hover = inspect_rec["initial"]["positions"]
        assert measured_hover == settle_rec["measured"]["positions"]
        limits = inspect_rec["initial"]["limits"]

        # Planned hover bend targets came from `align` (subsequent steps only adjusted shoulder_pan).
        planned_from_align = dict(align_rec["request"]["targets"])
        planned_merged = {**planned_from_align, **settle_rec["request"]["targets"]}
        planned_bend_only = {j: planned_from_align[j] for j in BEND_JOINTS}

        expected_targets = inspect_rec["request"]["targets"]
        for planned_hover in (planned_from_align, planned_merged, planned_bend_only):
            plan = plan_vertical_descent(
                "D1",
                0.0185,
                measured_hover,
                planned_hover,
                board_cal=bcal,
                limits=limits,
            )
            assert plan.ok, f"Unexpected failure: {plan.reason} {plan.diagnostics}"
            assert plan.reason == "ok"
            assert plan.bend_targets is not None
            assert tuple(plan.bend_targets.keys()) == BEND_JOINTS
            for joint in BEND_JOINTS:
                assert plan.bend_targets[joint] == pytest.approx(expected_targets[joint], abs=1e-3)
            for joint in FIXED_JOINTS:
                assert joint not in plan.bend_targets
                assert plan.desired_pose[joint] == measured_hover[joint]
                assert plan.command_pose[joint] == measured_hover[joint]

            # Commanded target geometry matches recorded estimated_target.
            est_target = inspect_rec["estimated_target"]
            assert plan.command_pinch_mm == pytest.approx(est_target["nominal_pinch_mm"], abs=1e-3)
            assert plan.min_command_tip_z_mm == pytest.approx(est_target["tips"]["min_tip_z_mm"], abs=1e-3)
            assert plan.min_tip_z_mm is not None and plan.min_tip_z_mm > 18.0
            assert plan.clearance_samples == 101
            assert plan.ik_error_mm is not None and plan.ik_error_mm < 0.01
            assert plan.ik_pan_drift_deg is not None and plan.ik_pan_drift_deg < 0.01

            # Actual physical settled pose passes chess_transfer's verification against desired_pose.
            settled = inspect_rec["measured"]["positions"]
            settled_pinch = pinch_board_mm(settled, bcal)
            intended_pinch = pinch_board_mm(plan.desired_pose, bcal)
            xy_err = math.dist(settled_pinch[:2], intended_pinch[:2])
            z_err = settled_pinch[2] - intended_pinch[2]
            assert xy_err <= 1.5
            assert abs(z_err) <= 2.5
            assert pawn_alignment(settled, bcal)["aligned"] is True

            # Receipt serialization must be strictly finite JSON.
            encoded = json.dumps(plan.to_dict(), allow_nan=False)
            assert '"ok": true' in encoded

    def test_replay_held_pose_blind_1722_inspect_exact_match(self) -> None:
        bcal = load_board_calibration()
        hover_rec = _load_json(HELD_POSE_BLIND_ROOT / "first-hover" / "record.json")
        inspect_rec = _load_json(HELD_POSE_BLIND_ROOT / "inspect" / "record.json")
        inspect_ctx = _load_json(HELD_POSE_BLIND_ROOT / "inspect" / "context.json")

        assert inspect_rec["board"] == bcal.calibration_id
        measured_hover = inspect_rec["initial"]["positions"]
        assert measured_hover == hover_rec["measured"]["positions"]
        planned_hover = hover_rec["request"]["targets"]
        limits = inspect_rec["initial"]["limits"]

        plan = plan_vertical_descent(
            "D1",
            0.0185,
            measured_hover,
            planned_hover,
            board_cal=bcal,
            limits=limits,
        )
        assert plan.ok, f"Unexpected failure: {plan.reason} {plan.diagnostics}"
        assert plan.bend_targets is not None
        assert set(plan.bend_targets.keys()) == set(BEND_JOINTS)

        # Exact match to recorded physical inspect command.
        expected_targets = inspect_rec["request"]["targets"]
        for joint in BEND_JOINTS:
            assert plan.bend_targets[joint] == pytest.approx(expected_targets[joint], abs=1e-3)
            assert plan.desired_pose[joint] == pytest.approx(
                inspect_ctx["intent"]["ik"]["target"][joint], abs=1e-3
            )
        for joint in FIXED_JOINTS:
            assert plan.desired_pose[joint] == measured_hover[joint]
            assert plan.command_pose[joint] == measured_hover[joint]

        # Commanded geometry and dense tip clearance match recorded inspect metadata.
        est_target = inspect_rec["estimated_target"]
        assert plan.command_pinch_mm == pytest.approx(est_target["nominal_pinch_mm"], abs=1e-3)
        assert plan.min_command_tip_z_mm == pytest.approx(est_target["tips"]["min_tip_z_mm"], abs=1e-3)
        assert plan.min_tip_z_mm is not None and plan.min_tip_z_mm > 18.5
        assert plan.max_desired_lateral_bow_mm is not None and plan.max_desired_lateral_bow_mm < 1.5

        # Actual physical settled pose passes chess_transfer's post-descent verification.
        settled = inspect_rec["measured"]["positions"]
        settled_pinch = pinch_board_mm(settled, bcal)
        intended_pinch = pinch_board_mm(plan.desired_pose, bcal)
        assert math.dist(settled_pinch[:2], intended_pinch[:2]) <= 1.5
        assert abs(settled_pinch[2] - intended_pinch[2]) <= 2.5
        assert pawn_alignment(settled, bcal)["aligned"] is True

    def test_replay_staged_above_lag_anomaly_fails_closed(self) -> None:
        """The recorded `above` pose had -2.685 deg elbow lag, 2.84 deg tilt, and closed gripper."""
        bcal = load_board_calibration()
        above_rec = _load_json(STAGED_ROOT / "above" / "record.json")
        measured_above = above_rec["measured"]["positions"]
        planned_above = above_rec["request"]["targets"]
        limits = above_rec["measured"]["limits"]

        # Default grasp config rejects closed gripper immediately.
        plan_default = plan_vertical_descent(
            "D2",
            0.0185,
            measured_above,
            planned_above,
            board_cal=bcal,
            limits=limits,
        )
        assert not plan_default.ok
        assert plan_default.reason == "gripper_not_open"
        assert plan_default.bend_targets is None

        # Even allowing held-gripper placement, excessive -2.685 deg elbow residual is rejected.
        plan_place = plan_vertical_descent(
            "D2",
            0.0185,
            measured_above,
            planned_above,
            board_cal=bcal,
            limits=limits,
            config=VerticalDescentConfig(min_gripper_pct=None),
        )
        assert not plan_place.ok
        assert plan_place.reason == "hover_residual_exceeded"
        assert plan_place.bend_targets is None


class TestMultiSquareAndMockArmIntegration:
    """Verify general square coverage (D2<->D1 and others) and offline MockArmBus execution."""

    @pytest.mark.parametrize(
        ("square", "target_z_m", "df_mm", "dr_mm"),
        [
            ("D2", IK_GRASP_Z_M, 0.0, 0.0),
            ("D2", 0.0185, -2.5, 3.0),
            ("D1", IK_GRASP_Z_M, 0.5, 0.9),
            ("D1", 0.0185, -4.0, -6.0),
            ("C2", IK_GRASP_Z_M, 1.5, -2.0),
            ("E2", IK_GRASP_Z_M, -1.5, 2.0),
        ],
    )
    def test_general_square_grasp_descent_and_purity(
        self, square: str, target_z_m: float, df_mm: float, dr_mm: float
    ) -> None:
        bcal = load_board_calibration()
        measured, planned = _make_hover_pair(square, df_mm=df_mm, dr_mm=dr_mm, board_cal=bcal)
        measured_snap = copy.deepcopy(measured)
        planned_snap = copy.deepcopy(planned)

        plan_a = plan_vertical_descent(square, target_z_m, measured, planned, board_cal=bcal)
        plan_b = plan_vertical_descent(square, target_z_m, measured, planned, board_cal=bcal)

        assert measured == measured_snap
        assert planned == planned_snap
        assert plan_a == plan_b
        assert plan_a.ok, f"{square} failed: {plan_a.reason} {plan_a.diagnostics}"
        assert tuple(plan_a.bend_targets.keys()) == BEND_JOINTS
        assert plan_a.min_tip_z_mm > 11.0
        assert plan_a.ik_error_mm < 0.02
        assert plan_a.ik_pan_drift_deg < 0.02
        assert plan_a.desired_alignment["aligned"] is True
        assert plan_a.command_alignment["aligned"] is True

        # Zero-residual hover makes command_pose bend joints equal desired_pose bend joints.
        plan_zero = plan_vertical_descent(square, target_z_m, measured, measured, board_cal=bcal)
        assert plan_zero.ok
        for j in BEND_JOINTS:
            assert plan_zero.hover_residual_deg[j] == pytest.approx(0.0, abs=1e-9)
            assert plan_zero.bend_targets[j] == pytest.approx(plan_zero.desired_pose[j], abs=1e-3)

    def test_held_gripper_vertical_placement_on_d2_and_d1(self) -> None:
        bcal = load_board_calibration()
        place_cfg = VerticalDescentConfig(min_gripper_pct=None)
        for sq in ("D2", "D1"):
            measured, planned = _make_hover_pair(sq, gripper_pct=6.5, board_cal=bcal)
            plan = plan_vertical_descent(sq, IK_PLACE_Z_M, measured, planned, board_cal=bcal, config=place_cfg)
            assert plan.ok, f"{sq} place descent failed: {plan.reason}"
            assert plan.min_tip_z_mm > 11.0
            assert plan.desired_pose["gripper"] == measured["gripper"]

    def test_mock_arm_bus_keeps_pan_roll_gripper_zero_tick_change(self, tmp_path: Path) -> None:
        bcal = load_board_calibration()
        cal = load_calibration()
        lims = joint_limits(cal)
        measured, planned = _make_hover_pair("D2", df_mm=-1.0, dr_mm=1.5, board_cal=bcal)

        # Seed MockArmBus exactly at the hover pose, then read quantized measured_hover.
        from sim2claw.control.poses import pose_user_to_raw

        bus = MockArmBus(initial_raw=pose_user_to_raw(measured, cal))
        arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
        arm.connect()
        arm.wake()
        hover_state = arm.read_state()
        q_meas = hover_state.positions
        raw_before = dict(hover_state.raw)

        plan = plan_vertical_descent("D2", IK_GRASP_Z_M, q_meas, planned, board_cal=bcal, limits=lims)
        assert plan.ok and plan.bend_targets is not None

        res = arm.move_trajectory(
            [("descend_to_grasp", plan.bend_targets, 0.04)],
            record=False,
            hold_end=True,
        )
        assert res["ok"] is True
        after_state = arm.read_state()
        for fixed_joint in FIXED_JOINTS:
            assert after_state.raw[fixed_joint] == raw_before[fixed_joint]
        for bend_joint in BEND_JOINTS:
            assert after_state.positions[bend_joint] == pytest.approx(plan.bend_targets[bend_joint], abs=0.15)

    def test_mock_arm_bus_after_trimmed_hover_keeps_fixed_joints_untouched(self, tmp_path: Path) -> None:
        """Simulate chess_transfer Stage 1a trimmed hover followed by bend-only vertical descent."""
        bcal = load_board_calibration()
        cal = load_calibration()
        lims = joint_limits(cal)
        hover_pose = solve_square_ik("D2", z_offset_m=IK_APPROACH_Z_M, gripper_pct=24.0, board_cal=bcal)
        from sim2claw.control.poses import pose_user_to_raw

        bus = MockArmBus(initial_raw=pose_user_to_raw(hover_pose, cal))
        arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
        arm.connect()
        arm.wake()

        # Run a trimmed hover segment just like chess_transfer Stage 1a.
        approach_res = arm.move_trajectory(
            [("descend_approach", hover_pose, 0.04)],
            record=False,
            hold_end=True,
            trim_phases={"descend_approach"},
            trim_settle_s=0.005,
        )
        assert approach_res["ok"] is True
        hover_state = arm.read_state()
        raw_before = dict(hover_state.raw)

        plan = plan_vertical_descent(
            "D2",
            IK_GRASP_Z_M,
            measured_hover=hover_state.positions,
            planned_hover=hover_pose,
            board_cal=bcal,
            limits=lims,
        )
        assert plan.ok and plan.bend_targets is not None and plan.desired_pose is not None

        down_res = arm.move_trajectory(
            [("descend_to_grasp", plan.bend_targets, 0.04)],
            record=False,
            hold_end=True,
        )
        assert down_res["ok"] is True
        settled_state = arm.read_state()
        for fixed_joint in FIXED_JOINTS:
            assert settled_state.raw[fixed_joint] == raw_before[fixed_joint]

        settled_pinch = pinch_board_mm(settled_state.positions, bcal)
        intended_pinch = pinch_board_mm(plan.desired_pose, bcal)
        assert math.dist(settled_pinch[:2], intended_pinch[:2]) <= 1.5
        assert abs(settled_pinch[2] - intended_pinch[2]) <= 2.5
        assert pawn_alignment(settled_state.positions, bcal)["aligned"] is True


class TestAdversarialInputsAndBounds:
    """Ensure every malformed, unsafe, out-of-bound, or relaxed input fails closed."""

    @pytest.mark.parametrize("bad_square", ["", "Z9", "D0", "I1", "D10", None, 42])
    def test_rejects_invalid_square(self, bad_square) -> None:
        measured, planned = _make_hover_pair("D1")
        plan = plan_vertical_descent(bad_square, IK_GRASP_Z_M, measured, planned)
        assert not plan.ok
        assert plan.reason == "invalid_square"
        assert plan.bend_targets is None

    @pytest.mark.parametrize(
        ("bad_z", "expected_reason"),
        [
            (float("nan"), "invalid_target_z"),
            (float("inf"), "invalid_target_z"),
            (float("-inf"), "invalid_target_z"),
            (True, "invalid_target_z"),
            ("0.018", "invalid_target_z"),
            (-0.01, "target_z_out_of_bounds"),
            (0.0, "target_z_out_of_bounds"),
            (0.008, "target_z_out_of_bounds"),
            (0.120, "target_z_out_of_bounds"),
        ],
    )
    def test_rejects_bad_target_z(self, bad_z, expected_reason: str) -> None:
        measured, planned = _make_hover_pair("D1")
        plan = plan_vertical_descent("D1", bad_z, measured, planned)
        assert not plan.ok
        assert plan.reason == expected_reason
        assert plan.bend_targets is None

    def test_rejects_malformed_measured_and_planned_poses(self) -> None:
        measured, planned = _make_hover_pair("D2")

        missing_meas = {k: v for k, v in measured.items() if k != "wrist_roll"}
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, missing_meas, planned).reason == "invalid_measured_hover"

        nan_meas = {**measured, "elbow_flex": float("nan")}
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, nan_meas, planned).reason == "invalid_measured_hover"

        bool_meas = {**measured, "shoulder_pan": True}
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, bool_meas, planned).reason == "invalid_measured_hover"

        missing_plan = {k: v for k, v in planned.items() if k != "wrist_flex"}
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, measured, missing_plan).reason == "invalid_planned_hover"

        inf_plan = {**planned, "shoulder_lift": float("inf")}
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, measured, inf_plan).reason == "invalid_planned_hover"

        typo_plan = {**planned, "shoulder_pann": -3.0}
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, measured, typo_plan).reason == "invalid_planned_hover"

        bad_fixed_plan = {**planned, "gripper": float("nan")}
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, measured, bad_fixed_plan).reason == "invalid_planned_hover"

    def test_rejects_invalid_and_violated_limits_without_clamping(self) -> None:
        bcal = load_board_calibration()
        lims = joint_limits(load_calibration())
        measured, planned = _make_hover_pair("D2", board_cal=bcal)

        # Malformed limits.
        bad_lims = copy.deepcopy(lims)
        bad_lims["elbow_flex"]["min"] = 10.0
        bad_lims["elbow_flex"]["max"] = 10.0
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned, board_cal=bcal, limits=bad_lims).reason == "invalid_limits"

        # Hover outside limits.
        tight_hover_lims = copy.deepcopy(lims)
        tight_hover_lims["shoulder_pan"]["max"] = measured["shoulder_pan"] - 1.0
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned, board_cal=bcal, limits=tight_hover_lims).reason == "hover_out_of_limits"

        # Planned hover outside limits.
        tight_plan_lims = copy.deepcopy(lims)
        planned_hi = {**planned, "wrist_flex": measured["wrist_flex"] + 0.5}
        tight_plan_lims["wrist_flex"]["max"] = measured["wrist_flex"] + 0.25
        assert plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned_hi, board_cal=bcal, limits=tight_plan_lims).reason == "planned_hover_out_of_limits"

        # Command pushed past limit: must FAIL CLOSED, never silently clamp!
        baseline = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned, board_cal=bcal, limits=lims)
        assert baseline.ok and baseline.bend_targets is not None
        tight_cmd_lims = copy.deepcopy(lims)
        # Allow desired_pose["elbow_flex"]? Or bracket strictly between desired and command when residual pushes outward:
        pos_res_planned = {**measured, "elbow_flex": measured["elbow_flex"] + 0.8}
        plan_pos = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, pos_res_planned, board_cal=bcal, limits=lims)
        assert plan_pos.ok
        tight_cmd_lims["elbow_flex"]["max"] = plan_pos.desired_pose["elbow_flex"] + 0.2
        rejected = plan_vertical_descent(
            "D2", IK_GRASP_Z_M, measured, pos_res_planned, board_cal=bcal, limits=tight_cmd_lims
        )
        assert not rejected.ok
        assert rejected.reason == "command_out_of_limits"
        assert rejected.bend_targets is None

    def test_rejects_closed_gripper_for_grasp_descent(self) -> None:
        measured, planned = _make_hover_pair("D2", gripper_pct=6.0)
        plan = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned)
        assert not plan.ok
        assert plan.reason == "gripper_not_open"

    def test_rejects_excessive_bend_and_fixed_joint_residuals(self) -> None:
        measured, planned = _make_hover_pair("D2")

        stale_bend = {**planned, "wrist_flex": measured["wrist_flex"] - 2.5}
        p1 = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, stale_bend)
        assert not p1.ok and p1.reason == "hover_residual_exceeded"

        stale_pan = {**planned, "shoulder_pan": measured["shoulder_pan"] + 3.0}
        p2 = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, stale_pan)
        assert not p2.ok and p2.reason == "hover_fixed_joint_residual_exceeded"

        stale_roll = {**planned, "wrist_roll": measured["wrist_roll"] - 3.0}
        p3 = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, stale_roll)
        assert not p3.ok and p3.reason == "hover_fixed_joint_residual_exceeded"

    def test_rejects_upward_move_excessive_span_and_wrong_square(self) -> None:
        bcal = load_board_calibration()
        measured, planned = _make_hover_pair("D2", hover_z_m=0.048, board_cal=bcal)

        # Target equal to or above hover -> not a descent.
        assert plan_vertical_descent("D2", 0.055, measured, planned, board_cal=bcal).reason == "not_a_descent"
        assert plan_vertical_descent("D2", 0.048, measured, planned, board_cal=bcal).reason == "not_a_descent"

        # Hover over D2 but asked to descend on D1 -> wrong square (> 22 mm offset).
        assert plan_vertical_descent("D1", IK_GRASP_Z_M, measured, planned, board_cal=bcal).reason == "hover_off_square"

        # Direct descent from 105 mm high pose -> excessive vertical span (> 50 mm).
        high_meas, high_plan = _make_hover_pair("D1", hover_z_m=0.105, board_cal=bcal)
        plan_high = plan_vertical_descent("D1", IK_GRASP_Z_M, high_meas, high_plan, board_cal=bcal)
        assert not plan_high.ok
        assert plan_high.reason == "descent_span_exceeded"

    def test_rejects_misaligned_hover_and_misaligned_command(self) -> None:
        bcal = load_board_calibration()
        measured, planned = _make_hover_pair("D2", board_cal=bcal)

        # Yaw misaligned (> 1.0 deg).
        yaw_bad = {**measured, "wrist_roll": measured["wrist_roll"] + 3.0}
        p_yaw = plan_vertical_descent("D2", IK_GRASP_Z_M, yaw_bad, yaw_bad, board_cal=bcal)
        assert not p_yaw.ok and p_yaw.reason == "hover_misaligned"

        # Tilt misaligned (> 2.5 deg).
        tilt_bad = {**measured, "wrist_flex": measured["wrist_flex"] + 3.5}
        p_tilt = plan_vertical_descent("D2", IK_GRASP_Z_M, tilt_bad, tilt_bad, board_cal=bcal)
        assert not p_tilt.ok and p_tilt.reason == "hover_misaligned"

        # Hover aligned, each bend residual <= 2.0 deg, but combined residual tilts command > 2.5 deg!
        combo_plan = {
            **measured,
            "shoulder_lift": measured["shoulder_lift"] + 1.2,
            "elbow_flex": measured["elbow_flex"] + 1.2,
            "wrist_flex": measured["wrist_flex"] + 1.2,
        }
        p_cmd_tilt = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, combo_plan, board_cal=bcal)
        assert not p_cmd_tilt.ok and p_cmd_tilt.reason == "command_misaligned"

    def test_rejects_dense_tip_clearance_and_lateral_bow_violations(self) -> None:
        bcal = load_board_calibration()
        measured, planned = _make_hover_pair("D2", board_cal=bcal)

        # Tighten clearance floor above 18.2 mm target tip height -> fails dense clearance check.
        strict_tip = VerticalDescentConfig(min_tip_clearance_mm=20.0)
        p_tip = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned, board_cal=bcal, config=strict_tip)
        assert not p_tip.ok
        assert p_tip.reason in {"desired_tip_clearance_too_low", "command_tip_clearance_too_low"}
        assert p_tip.clearance_samples == 101

        # Command residual pushes command tip below floor while desired tip stays above floor.
        baseline = plan_vertical_descent("D2", 0.015, measured, measured, board_cal=bcal)
        assert baseline.ok and baseline.min_desired_tip_z_mm is not None
        push_down_plan = {
            **measured,
            "elbow_flex": measured["elbow_flex"] + 1.0,
            "wrist_flex": measured["wrist_flex"] - 1.0,
        }
        probe = plan_vertical_descent("D2", 0.015, measured, push_down_plan, board_cal=bcal)
        assert probe.ok
        assert probe.min_command_tip_z_mm < probe.min_desired_tip_z_mm
        bracket_floor = 0.5 * (probe.min_command_tip_z_mm + probe.min_desired_tip_z_mm)
        p_cmd_tip = plan_vertical_descent(
            "D2",
            0.015,
            measured,
            push_down_plan,
            board_cal=bcal,
            config=VerticalDescentConfig(min_tip_clearance_mm=bracket_floor),
        )
        assert not p_cmd_tip.ok
        assert p_cmd_tip.reason == "command_tip_clearance_too_low"

        # Tight mid-path lateral bow bound catches natural joint-space arc (~0.79 mm on D2).
        strict_bow = VerticalDescentConfig(max_midpath_lateral_bow_mm=0.25)
        p_bow = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned, board_cal=bcal, config=strict_bow)
        assert not p_bow.ok
        assert p_bow.reason == "midpath_lateral_bow_exceeded"

        # Tight bend delta bound catches large joint motion.
        strict_delta = VerticalDescentConfig(max_bend_delta_deg=5.0)
        p_delta = plan_vertical_descent("D2", IK_GRASP_Z_M, measured, planned, board_cal=bcal, config=strict_delta)
        assert not p_delta.ok
        assert p_delta.reason == "bend_delta_exceeded"

    def test_config_and_dense_clearance_reject_relaxed_or_invalid_parameters(self) -> None:
        with pytest.raises(ValueError):
            VerticalDescentConfig(min_tip_clearance_mm=5.0)  # Below 11.0 mm safety floor
        with pytest.raises(ValueError):
            VerticalDescentConfig(clearance_samples=5)  # Too sparse
        with pytest.raises(ValueError):
            VerticalDescentConfig(max_hover_residual_deg=0.0)
        with pytest.raises(ValueError):
            VerticalDescentConfig(max_ik_error_mm=float("nan"))
        with pytest.raises(ValueError):
            VerticalDescentConfig(min_gripper_pct=150.0)
        with pytest.raises(ValueError):
            VerticalDescentConfig(require_alignment="yes")  # type: ignore[arg-type]

        measured, _ = _make_hover_pair("D2")
        with pytest.raises(ValueError):
            evaluate_dense_tip_clearance(measured, measured, samples=5)
        with pytest.raises(ValueError):
            evaluate_dense_tip_clearance({**measured, "gripper": float("nan")}, measured, samples=51)
