"""Offline guided transfer checks, using the existing simulated pawn and arm."""

import pytest
from test_control_wrist import _PawnSimBus, _SimOverheadObserver, _SimWristObserver, _SimWristWorld
from sim2claw.control import chess_transfer as ct
from sim2claw.control.arm import SO101Arm


@pytest.mark.parametrize("fault", ["none", "unknown_destination", "shifted", "neighbor", "missing", "estop", "jam", "conflict", "occluded_contact", "different_grip", "different_grip_no_z", "shadow", "shadow_drop"])
def test_guided_release_receipt(tmp_path, fault):
    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="D2", dst_sq="D1", start_offset_mm=(-1., -.5), board_cal=board)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()
    phases = []
    run = arm.move_trajectory

    class Wrist(_SimWristObserver):
        def measure_in_hand_offset(self, *args, **kwargs):
            from dataclasses import replace
            r = super().measure_in_hand_offset(*args, **kwargs)
            if fault == "shadow":
                return replace(r, grip_type="plinth", held_df_mm=-2.55, held_dr_mm=-2.39)
            if fault == "shadow_drop":
                return replace(r, ok=True, pawn_detected=False, occluded=False)
            if fault.startswith("different_grip"):
                # D1 to F1 switched from plinth at pickup to waist at inspection.
                return replace(r, grip_type="waist", held_df_mm=-4.407, held_dr_mm=-1.849,
                               place_z_adjust_mm=2.756 if fault == "different_grip" else 0.)
            return r

        def verify_grasp_after_lift(self, *args, **kwargs):
            from dataclasses import replace
            r = super().verify_grasp_after_lift(*args, **kwargs)
            if fault == "occluded_contact" and "lift" not in phases:
                return replace(r, ok=False, held=False)
            return replace(r, held=False) if fault == "conflict" and "lift" in phases else r

    class Overhead(_SimOverheadObserver):
        def observe_pawn_for_transfer(self, *args, **kwargs):
            from dataclasses import replace
            src, dst = super().observe_pawn_for_transfer(*args, **kwargs)
            if fault == "unknown_destination":
                dst = replace(dst, ok=False)
            return src, replace(dst, neighbors_mm={"C1": (0., 0.)})

        def verify_post_release(self, *args, **kwargs):
            assert "C1" in kwargs["before_neighbors_mm"]
            r = super().verify_post_release(*args, **kwargs)
            if fault == "neighbor":
                r.update(ok=False, neighbors_undisturbed=False)
            if fault == "missing":
                del r["to_occupied"]
            return r

    def move(segments, **kwargs):
        phases.extend(name for name, _, _ in segments)
        if fault == "shifted" and segments[-1][0] == "lower_to_place":
            name, goal, t = segments[-1]
            segments = [*segments[:-1], (name, dict(goal, shoulder_pan=goal["shoulder_pan"] + 2), t)]
        if fault == "jam" and segments[-1][0] == "release_open":
            segments = [(name, {"gripper": 8.}, t) for name, _, t in segments]
        out = run(segments, **kwargs)
        if fault == "estop" and segments[-1][0] == "lower_to_place":
            arm.estop()
        return out

    arm.move_trajectory = move
    try:
        result = ct.run_observed_transfer(
            arm, "D2", "D1", observer=Overhead(world),
            wrist_observer=Wrist(world, board), board_cal=board,
            use_wrist=True, speed_scale=100., compensate_in_hand=True,
            kinematic_gripper_fallback=fault.startswith(("different_grip", "shadow")),
            shadow_release_xy=fault.startswith("shadow"),
        )
        assert result["ok"] == (fault in {"none", "shadow"} or fault.startswith("different_grip")), result["error"]
        comp = result["release_compensation_mm"]
        if fault.startswith("different_grip"):
            assert comp["xy_withheld_grip_conflict"]
            assert comp["df_mm"] == comp["dr_mm"] == 0.
            assert not result["kinematic_gripper_centering_mm"]["applied"]
            assert comp["place_z_adjust_mm"] == (2.756 if fault == "different_grip" else 0.)
            assert result["wrist_in_hand"]["held_df_mm"] == -4.407
            assert result["post_release_verification"]["ok"]
        elif fault == "none":
            assert comp["applied"] and not comp["xy_withheld_grip_conflict"]
        if fault == "shadow":
            assert comp["shadow_release_xy"] and comp["reason"] == "shadow_release_xy"
            assert comp["df_mm"] == comp["dr_mm"] == 0.
            assert not comp["applied"] and not result["kinematic_gripper_centering_mm"]["applied"]
            assert result["wrist_in_hand"]["held_df_mm"] == -2.55
        if fault == "shadow_drop":
            assert result["error"] == "pawn_dropped_in_hand"
            assert "lower_to_place" not in phases and "release_open" not in phases
        elif fault == "unknown_destination":
            assert "grasp_close" not in phases and result["stage"] == "observe_destination"
        elif fault == "occluded_contact":
            assert result["error"] == "unconfirmed_contact"
            assert "release_miss" in phases and "lift" not in phases
        elif fault in {"jam", "conflict"}:
            assert result["error"] == ("unconfirmed_opening" if fault == "jam" else "conflicting_hold_evidence")
            assert "retreat" not in phases and "park_rest" not in phases
            assert ("release_open" in phases) == (fault == "jam")
        elif fault in {"shifted", "estop"}:
            assert result["stage"] == "lower_to_place", result["error"]
            assert "release_open" not in phases and "unfold_return" not in phases
        else:
            pickup = result["pickup_alignment"]
            assert pickup["descent_target_mm"] == pytest.approx(20., abs=.15)
            assert pickup["height_error_mm"] == pytest.approx(pickup["pinch_height_mm"] - 18.5)
            assert phases.index("lower_to_place") < phases.index("release_relax") < phases.index("release_open")
            assert not any(arm.read_state().torque_enabled.values())
            assert result["stage"] == ("completed" if result["ok"] else "post_release_verification")
    finally:
        arm.disconnect()


def test_recorded_sample_keeps_acquisition_time(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from sim2claw.control.arm import MockArmBus

    arm = SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path)
    arm.connect()
    captured = {}
    read = arm._read_encoder_snapshot

    def track(**kwargs):
        raw, stamp = read(**kwargs)
        captured[stamp] = dict(raw)
        return raw, stamp

    monkeypatch.setattr(arm, "_read_encoder_snapshot", track)
    try:
        result = arm.move_trajectory([("open", {"gripper": 20.0}, .22)], record=True, hold_end=True)
        rows = [json.loads(line) for line in Path(result["telemetry_path"]).read_text().splitlines()]
        stamps = [row["encoder_timestamp"] for row in rows]
        assert len(stamps) >= 2 and stamps == sorted(set(stamps))
        for row in rows:
            assert captured[row["encoder_timestamp"]] == row["raw"]
    finally:
        arm.disconnect()
