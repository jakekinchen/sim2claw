"""Offline guided transfer checks, using the existing simulated pawn and arm."""

import pytest
from test_control_wrist import _PawnSimBus, _SimOverheadObserver, _SimWristObserver, _SimWristWorld
from sim2claw.control import chess_transfer as ct
from sim2claw.control.arm import SO101Arm


@pytest.mark.parametrize("fault", ["none", "unknown_destination", "shifted", "neighbor", "missing", "estop", "jam", "conflict", "occluded_contact", "different_grip", "different_grip_no_z", "shadow", "shadow_bounded", "shadow_drop"])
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
            if fault == "shadow_bounded":
                return replace(r, grip_type="plinth", held_df_mm=-20., held_dr_mm=19.,
                               place_z_adjust_mm=1.5)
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
        assert result["ok"] == (fault in {"none", "shadow", "shadow_bounded"} or fault.startswith("different_grip")), result["error"]
        comp = result["release_compensation_mm"]
        if fault.startswith("different_grip"):
            assert comp["xy_withheld_grip_conflict"]
            assert (comp["proposed_df_mm"], comp["proposed_dr_mm"]) == (4.407, 1.849)
            assert comp["df_mm"] == comp["dr_mm"] == 0.
            assert not result["kinematic_gripper_centering_mm"]["applied"]
            assert comp["place_z_adjust_mm"] == (2.756 if fault == "different_grip" else 0.)
            assert result["wrist_in_hand"]["held_df_mm"] == -4.407
            assert result["post_release_verification"]["ok"]
        elif fault == "none":
            assert comp["applied"] and not comp["xy_withheld_grip_conflict"]
            assert (comp["proposed_df_mm"], comp["proposed_dr_mm"]) == (comp["df_mm"], comp["dr_mm"])
        if fault == "shadow":
            assert (comp["proposed_df_mm"], comp["proposed_dr_mm"]) == (2.55, 2.39)
            assert comp["shadow_release_xy"] and comp["reason"] == "shadow_release_xy"
            assert comp["df_mm"] == comp["dr_mm"] == 0.
            assert not comp["applied"] and not result["kinematic_gripper_centering_mm"]["applied"]
            assert result["wrist_in_hand"]["held_df_mm"] == -2.55
        if fault == "shadow_bounded":
            raw = result["in_hand_measurement"]
            assert (raw["held_df_mm"], raw["held_dr_mm"]) == (-20., 19.)
            assert (comp["proposed_df_mm"], comp["proposed_dr_mm"]) == (
                ct.MAX_IN_HAND_COMP_MM, -ct.MAX_IN_HAND_COMP_MM)
            assert comp["df_mm"] == comp["dr_mm"] == 0.
            # Applied can be true for height alone.
            assert comp["applied"] and comp["place_z_adjust_mm"] == 1.5
            assert comp["reason"] == "shadow_release_xy"
            assert not result["kinematic_gripper_centering_mm"]["applied"]
        if fault == "shadow_drop":
            assert comp["proposed_df_mm"] is None and comp["proposed_dr_mm"] is None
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


@pytest.mark.parametrize("fault", ["ok", "stale", "route", "width", "conflict", "nan", "shadow", "approach", "oversized"])
def test_calibrated_release_profile(tmp_path, monkeypatch, fault):
    import json
    import math
    from dataclasses import replace

    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(6., 2.), board_cal=board)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()

    class Wrist(_SimWristObserver):
        def measure_in_hand_offset(self, *args, **kwargs):
            obs = super().measure_in_hand_offset(*args, **kwargs)
            return replace(obs, grip_type="waist" if fault == "conflict" else "plinth",
                           held_df_mm=-3., held_dr_mm=-2., place_z_adjust_mm=1.5)

    wrist = Wrist(world, board)
    path = tmp_path / "profile.json"
    monkeypatch.setattr(ct, "RELEASE_PROFILE_PATH", path)
    path.write_text(json.dumps(dict(
        name="test", board_id=board.calibration_id,
        wrist_id="old" if fault == "stale" else wrist.calibration.calibration_id,
        held_gripper_pct=6.5 if fault == "width" else 7.9,
        pickup_approach_mm={"F1->D1": [-4. if fault == "oversized" else -2.7, 0.]}
        if fault in ("approach", "oversized") else {},
        settled_minus_pinch_mm={"F1->D2" if fault == "route" else "F1->D1":
                                [6., math.nan if fault == "nan" else 8.]},
    )))

    def run():
        return ct.run_observed_transfer(
            arm, "F1", "D1", observer=_SimOverheadObserver(world), wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100., release_profile="test",
            shadow_release_xy=fault == "shadow",
        )

    try:
        if fault in {"stale", "route", "shadow", "nan", "oversized"}:
            with pytest.raises(ValueError):
                run()
            assert not any(arm.read_state().torque_enabled.values())
            return
        result = run()
        c = result["release_compensation_mm"]
        assert result["ok"], result["error"]
        assert c["place_z_adjust_mm"] == 1.5
        assert result["wrist_in_hand"]["held_df_mm"] == -3.
        assert (c["proposed_df_mm"], c["proposed_dr_mm"]) == (3., 2.)
        assert not any(arm.read_state().torque_enabled.values())
        if fault == "approach":
            assert result["pickup_alignment"]["approach_bias_mm"] == [-2.7, 0.]
            assert result["pickup_alignment"]["converged"]
        if fault in ("ok", "approach"):
            assert c["clamped"] and c["source"] == "release_profile"
            assert (c["df_mm"], c["dr_mm"]) == (-3., -4.)
        else:
            assert c["df_mm"] == c["dr_mm"] == 0
            assert c["xy_withheld_grip_conflict"] == (fault == "conflict")
    finally:
        arm.disconnect()


@pytest.mark.parametrize("previous,measured,step,expected", [
    ((0.747, 5.234), (-0.014, 4.453), (-0.551, -1.81), (-0.565, 3.424)),
    ((0.196, 3.424), (0.288, 2.091), (-0.740, -0.567), (-0.544, 1.524)),
    ((1, 0), (1.1, 0.2), (1, 0), (2, 0.2)),
    ((-1, -1), (0, 0), (1, 1), (1, 1)),
])
def test_preclose_travel_keeps_direction(previous, measured, step, expected):
    assert ct._preclose_target(previous, measured, step) == pytest.approx(expected)


def test_preclose_bound_is_from_encoder_position():
    import math
    target = ct._preclose_target((2., 3.), (1., 1.), (2., 2.))
    assert math.dist(target, (1., 1.)) == pytest.approx(ct.GUIDED_PRECLOSE_MAX_STEP_MM)
    with pytest.raises(ValueError, match="Non-finite"):
        ct._preclose_target((0., 0.), (math.nan, 0.), (1., 1.))


@pytest.mark.parametrize("src,dst,approach,bias", [
    ("D1", "F1", [-.95, -2.43], 0.),  # was .5; the Dec 21 closes then settled too high
    ("F1", "D1", [-3.25, -.9], 1.5),
])
def test_first_rank_pickup_height(tmp_path, monkeypatch, src, dst, approach, bias):
    """The D1 height change must not change F1 or the minimum retained opening."""
    import json

    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq=src, dst_sq=dst, start_offset_mm=(2.5, 2.5), board_cal=board)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    wrist = _SimWristObserver(world, board)
    name = "pawn-first-rank-1218-v2"
    route = f"{src}->{dst}"
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(dict(
        name=name, board_id=board.calibration_id, wrist_id=wrist.calibration.calibration_id,
        held_gripper_pct=6.5, pickup_approach_mm={route: approach},
        settled_minus_pinch_mm={route: [1., 2.]},
    )))
    monkeypatch.setattr(ct, "RELEASE_PROFILE_PATH", path)
    arm.connect()
    try:
        result = ct.run_observed_transfer(
            arm, src, dst, observer=_SimOverheadObserver(world), wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100., release_profile=name,
        )
        assert result["ok"], result["error"]
        pickup = result["pickup_alignment"]
        assert pickup["descent"]["approach_bias_mm"] == pytest.approx(bias)
        assert pickup["target_contact_height_mm"] == pytest.approx(18.5)
        assert pickup["opening_pct"] >= result["grip_goal_pct"] + .5
        assert not any(arm.read_state().torque_enabled.values())
    finally:
        arm.disconnect()
