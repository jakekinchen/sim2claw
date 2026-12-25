"""Offline unit tests for unified first-shot centering and integrated auto_center."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import time

import pytest
from test_control_server import _http, live_control_server  # noqa: F401
from test_control_wrist import _PawnSimBus, _SimOverheadObserver, _SimWristObserver, _SimWristWorld

from sim2claw.control import chess_transfer as ct
from sim2claw.control import server as control_server
from sim2claw.control.arm import SO101Arm


def _write_test_profile(tmp_path, monkeypatch, board_cal, wrist_id, **overrides):
    data = {
        "name": "pawn-first-rank-1218-v2",
        "board_id": board_cal.calibration_id,
        "wrist_id": wrist_id,
        "held_gripper_pct": 7.9,
        "pickup_by_square_mm": {"D1": [-0.95, -2.43], "F1": [-3.25, -0.9]},
        "pickup_approach_mm": {"D1->F1": [-0.95, -2.43], "F1->D1": [-3.25, -0.9]},
        "settled_minus_pinch_mm": {"F1->D1": [1.35, 4.45], "D1->F1": [6.294, 1.3935]},
        "nominal_held_mm": {"F1->D1": [-2.724, -2.872], "D1->F1": [-2.543, -2.939]},
    }
    data.update(overrides)
    path = tmp_path / "release_profile.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(ct, "RELEASE_PROFILE_PATH", path)
    return path


def test_release_profile_fuses_bounded_wrist_delta(tmp_path, monkeypatch):
    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(2.5, 2.5), board_cal=board)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()

    seen_trim = []
    seen_precise = []
    orig_move = arm.move_trajectory

    def spy_move(segments, **kwargs):
        if any(name == "lower_to_place" for name, _, _ in segments):
            seen_trim.append(set(kwargs.get("trim_phases") or ()))
            seen_precise.append(set(kwargs.get("precise_trim_phases") or ()))
        return orig_move(segments, **kwargs)

    arm.move_trajectory = spy_move

    class Wrist(_SimWristObserver):
        def measure_in_hand_offset(self, *args, **kwargs):
            obs = super().measure_in_hand_offset(*args, **kwargs)
            # +0.893 mm shift from nominal -2.724 -> delta_df = -0.893 mm
            # +4.0 mm shift on rank -> clamped to -2.5 mm
            return replace(obs, grip_type="plinth", held_df_mm=-1.831, held_dr_mm=1.128, place_z_adjust_mm=0.0)

    wrist = Wrist(world, board)
    _write_test_profile(tmp_path, monkeypatch, board, wrist.calibration.calibration_id)
    try:
        res = ct.run_observed_transfer(
            arm, "F1", "D1", observer=_SimOverheadObserver(world), wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100.0,
            release_profile="pawn-first-rank-1218-v2",
        )
        assert res["ok"], res["error"]
        comp = res["release_compensation_mm"]
        assert comp["source"] == "release_profile"
        assert comp["reason"] == "route_residual_plus_wrist"
        assert comp["base_shift_mm"] == pytest.approx([-1.35, -4.45], abs=1e-3)
        assert comp["in_hand_delta_mm"] == pytest.approx([-0.893, -2.5], abs=1e-3)
        assert comp["df_mm"] == pytest.approx(-2.243, abs=1e-3)
        assert comp["dr_mm"] == pytest.approx(-6.95, abs=1e-3)
        assert seen_trim and all("lower_to_place" in s for s in seen_trim)
        assert seen_precise and all("lower_to_place" not in s for s in seen_precise)
        assert not any(arm.read_state().torque_enabled.values())
    finally:
        arm.disconnect()


def test_release_profile_rejects_malformed_nominal_held_mm(tmp_path, monkeypatch):
    board = ct.load_board_calibration()
    _write_test_profile(
        tmp_path, monkeypatch, board, "wrist_test",
        nominal_held_mm={"F1->D1": [100.0, 0.0]},
    )
    with pytest.raises(ValueError, match="nominal_held_mm"):
        ct._release_profile_for_route("pawn-first-rank-1218-v2", "F1", "D1", board.calibration_id, "wrist_test")


def test_auto_center_inside_skips_extra_pass(tmp_path, monkeypatch):
    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(2.5, 2.5), board_cal=board)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()
    wrist = _SimWristObserver(world, board)
    _write_test_profile(tmp_path, monkeypatch, board, wrist.calibration.calibration_id)

    class Overhead(_SimOverheadObserver):
        calls = 0

        def verify_post_release(self, src, dst, **kwargs):
            self.calls += 1
            r = super().verify_post_release(src, dst, **kwargs)
            r.update(ok=True, from_empty=True, to_occupied=True, neighbors_undisturbed=True, to_error_mm=1.15)
            return r

    obs = Overhead(world)
    try:
        res = ct.run_observed_transfer(
            arm, "F1", "D1", observer=obs, wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100.0,
            release_profile="pawn-first-rank-1218-v2", auto_center=True,
        )
        assert res["ok"], res["error"]
        assert obs.calls == 1
        assert res["centering"]["enabled"] is True
        assert res["centering"]["status"] == "inside"
        assert res["centering"]["attempts"] == 0
        assert res["centering"]["initial_error_mm"] == pytest.approx(1.15)
        assert res["centering"]["final_error_mm"] == pytest.approx(1.15)
    finally:
        arm.disconnect()


def test_auto_center_runs_bounded_correction_and_rechecks_origin(tmp_path, monkeypatch):
    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(2.5, 2.5), board_cal=board, held_pct=6.63)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()
    wrist = _SimWristObserver(world, board)
    _write_test_profile(tmp_path, monkeypatch, board, wrist.calibration.calibration_id, held_gripper_pct=6.63)

    verify_calls = []

    class Overhead(_SimOverheadObserver):
        def observe_pawn_for_transfer(self, src, dst, **kwargs):
            if src == dst:
                world.src_sq = src
                world.dst_sq = dst
                world.true_pawn_sq = src
                world.true_pawn_offset = [3.8, 0.0]
            s_obs, d_obs = super().observe_pawn_for_transfer(src, dst, **kwargs)
            if src == dst:
                s_obs = replace(s_obs, ok=True, status="occupied", df_mm=3.8, dr_mm=0.0, neighbors_mm={"C2": (0.0, 0.0)})
                d_obs = replace(d_obs, ok=True, status="occupied", df_mm=3.8, dr_mm=0.0, neighbors_mm={"C2": (0.0, 0.0)})
            else:
                s_obs = replace(s_obs, neighbors_mm={"C2": (0.0, 0.0)})
                d_obs = replace(d_obs, neighbors_mm={"C2": (0.0, 0.0)})
            return s_obs, d_obs

        def verify_post_release(self, src, dst, **kwargs):
            is_cp = kwargs.pop("center_piece", False)
            verify_calls.append((src, dst, is_cp, dict(kwargs.get("before_neighbors_mm") or {})))
            r = super().verify_post_release(src, dst, **kwargs)
            if len(verify_calls) == 1:
                r.update(ok=True, from_sq="F1", to_sq="D1", from_empty=True, to_occupied=True,
                         neighbors_undisturbed=True, to_error_mm=3.8)
            else:
                r.update(ok=True, from_sq=src, to_sq=dst, from_empty=True, to_occupied=True,
                         neighbors_undisturbed=True, to_error_mm=0.65)
            return r

    obs = Overhead(world)
    try:
        res = ct.run_observed_transfer(
            arm, "F1", "D1", observer=obs, wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100.0,
            release_profile="pawn-first-rank-1218-v2", auto_center=True,
        )
        assert res["ok"], res["error"]
        assert res["centering"]["status"] == "corrected"
        assert res["centering"]["attempts"] == 1
        assert res["centering"]["initial_error_mm"] == pytest.approx(3.8)
        assert res["centering"]["final_error_mm"] == pytest.approx(0.65)
        # Final post_release_verification must be against original (F1, D1) and initial C2 neighbor!
        pv = res["post_release_verification"]
        assert pv["from_sq"] == "F1" and pv["to_sq"] == "D1"
        assert pv["from_empty"] is True and pv["to_occupied"] is True and pv["neighbors_undisturbed"] is True
        assert verify_calls[-1][0] == "F1" and verify_calls[-1][1] == "D1"
        assert "C2" in verify_calls[-1][3]
    finally:
        arm.disconnect()


def test_auto_center_propagates_subpass_failure(tmp_path, monkeypatch):
    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(2.5, 2.5), board_cal=board)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()
    wrist = _SimWristObserver(world, board)
    _write_test_profile(tmp_path, monkeypatch, board, wrist.calibration.calibration_id)

    orig_run = ct.run_observed_transfer

    class Overhead(_SimOverheadObserver):
        def verify_post_release(self, src, dst, **kwargs):
            r = super().verify_post_release(src, dst, **kwargs)
            r.update(ok=True, from_empty=True, to_occupied=True, neighbors_undisturbed=True, to_error_mm=4.1)
            return r

    def fake_run(arm_arg, from_sq="C1", to_sq="C2", **kwargs):
        if kwargs.get("center_piece"):
            return {
                "ok": False,
                "aborted": True,
                "stage": "pickup_verify",
                "error": "wrist_exposure_unstable",
                "held_gripper_pct": 6.63,
                "wrist_recovery": "unresolved_possible_load",
            }
        return orig_run(arm_arg, from_sq, to_sq, **kwargs)

    monkeypatch.setattr(ct, "run_observed_transfer", fake_run)
    try:
        res = ct.run_observed_transfer(
            arm, "F1", "D1", observer=Overhead(world), wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100.0,
            release_profile="pawn-first-rank-1218-v2", auto_center=True,
        )
        assert res["ok"] is False and res["aborted"] is True
        assert res["stage"] == "auto_center"
        assert res["error"] == "wrist_exposure_unstable"
        assert res["wrist_recovery"] == "unresolved_possible_load"
        assert res["held_gripper_pct"] == pytest.approx(6.63)
        assert res["centering"]["status"] == "failed"
    finally:
        arm.disconnect()


def test_auto_center_aborts_on_estop(tmp_path, monkeypatch):
    board = ct.load_board_calibration()
    world = _SimWristWorld(src_sq="F1", dst_sq="D1", start_offset_mm=(2.5, 2.5), board_cal=board)
    holder = {}
    arm = SO101Arm(bus=_PawnSimBus(world, holder), telemetry_root=tmp_path)
    holder["arm"] = arm
    arm.connect()
    wrist = _SimWristObserver(world, board)
    _write_test_profile(tmp_path, monkeypatch, board, wrist.calibration.calibration_id)

    class Overhead(_SimOverheadObserver):
        def verify_post_release(self, src, dst, **kwargs):
            arm.estop()
            r = super().verify_post_release(src, dst, **kwargs)
            r.update(ok=True, from_empty=True, to_occupied=True, neighbors_undisturbed=True, to_error_mm=4.2)
            return r

    try:
        res = ct.run_observed_transfer(
            arm, "F1", "D1", observer=Overhead(world), wrist_observer=wrist,
            board_cal=board, use_wrist=True, speed_scale=100.0,
            release_profile="pawn-first-rank-1218-v2", auto_center=True,
        )
        assert res["ok"] is False and res["aborted"] is True
        assert res["stage"] == "auto_center"
        assert res["error"] == "estop_triggered"
        assert res["centering"]["status"] == "estop_triggered"
    finally:
        arm.disconnect()


def test_server_advertises_and_forwards_auto_center(live_control_server, monkeypatch):  # noqa: F811
    base, srv, _ = live_control_server
    monkeypatch.setattr(srv, "get_board_calibration", ct.load_board_calibration)
    status = json.loads(_http(base, "/api/status")[2])
    assert status["capabilities"]["integrated_centering_v1"] is True

    seen = []

    def collect(arm, **kwargs):
        seen.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(control_server, "run_observed_transfer", collect)
    monkeypatch.setattr(srv, "get_or_start_camera_stream", lambda *args: (None, None))
    base_req = dict(
        from_sq="F1", to_sq="D1", observed=True, use_wrist=True,
        release_profile="pawn-first-rank-1218-v2", auto_center=True,
    )
    for invalid in (
        dict(auto_center=1),
        dict(release_profile=None),
        dict(shadow_release_xy=True),
        dict(return_to_park=False),
        dict(use_wrist=False),
        dict(to_sq="C1"),
    ):
        assert _http(base, "/api/transfer", method="POST", body={**base_req, **invalid})[0] == 400
    assert not seen

    code, _, raw = _http(base, "/api/transfer", method="POST", body=base_req)
    assert code == 202
    assert json.loads(raw)["transfer"]["auto_center"] is True
    deadline = time.monotonic() + 3.0
    while not seen and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(seen) == 1 and seen[0]["auto_center"] is True


def test_slow_segment_uses_gentle_acceleration_profile(tmp_path):
    from test_control_arm import MockArmBus
    from sim2claw.control.arm import (
        DEFAULT_MOTION_ACCELERATION,
        DEFAULT_MOTION_VELOCITY,
        SLOW_SEGMENT_ACCELERATION,
    )
    from sim2claw.control.poses import user_to_raw

    bus = MockArmBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    try:
        arm.wake(torque_ramp_s=0.0)
        start_deg = arm.read_state().positions["wrist_roll"]
        # Small move over 1.0 s -> low peak velocity (< 120 ticks/s)
        target_deg = start_deg + 2.0
        assert user_to_raw("wrist_roll", target_deg, arm.calibration) != bus.positions_raw["wrist_roll"]
        bus.acceleration_history.clear()
        bus.goal_velocity_history.clear()
        arm.move_to({"wrist_roll": target_deg}, duration_s=0.4, hz=50.0, hold=True)
        assert bus.acceleration_history[0] == {"wrist_roll": SLOW_SEGMENT_ACCELERATION}
        assert bus.acceleration_history[-1] == {"wrist_roll": DEFAULT_MOTION_ACCELERATION}
        assert bus.goal_velocity_history[-1] == {"wrist_roll": DEFAULT_MOTION_VELOCITY}
    finally:
        arm.disconnect()


def test_settle_trim_uses_gentle_profile_and_arrests_reversal_and_stiction(tmp_path):
    from test_control_arm import MockArmBus
    from sim2claw.control.arm import (
        DEFAULT_MOTION_ACCELERATION,
        DEFAULT_MOTION_VELOCITY,
        TRIM_MOTION_ACCELERATION,
        TRIM_MOTION_VELOCITY,
    )
    from sim2claw.control.poses import user_to_raw

    target_pose = {"wrist_roll": 0.0, "wrist_flex": 0.0}
    target_raw = {j: user_to_raw(j, 0.0, SO101Arm(bus=MockArmBus(), telemetry_root=tmp_path).calibration) for j in target_pose}

    class _OscAndStuckBus(MockArmBus):
        def __init__(self) -> None:
            super().__init__()
            self.writes: list[dict[str, int]] = []
            self.reads = 0

        def write_goal_raw(self, goals) -> None:
            self.writes.append({k: int(v) for k, v in goals.items()})
            super().write_goal_raw(goals)
            with self._lock:
                # wrist_roll flips sign across target (+2 -> -2 -> +2) on writes
                if "wrist_roll" in goals:
                    self.positions_raw["wrist_roll"] = (
                        target_raw["wrist_roll"] + 2 if len([w for w in self.writes if "wrist_roll" in w]) % 2 == 1
                        else target_raw["wrist_roll"] - 2
                    )
                # wrist_flex stays stuck at -2 ticks (near deadband) despite nudges

    bus = _OscAndStuckBus()
    arm = SO101Arm(bus=bus, telemetry_root=tmp_path)
    arm.connect()
    try:
        arm.wake(torque_ramp_s=0.0)
        with bus._lock:
            bus.positions_raw["wrist_roll"] = target_raw["wrist_roll"] - 2
            bus.positions_raw["wrist_flex"] = target_raw["wrist_flex"] - 2
        bus.writes.clear()
        bus.acceleration_history.clear()
        bus.goal_velocity_history.clear()

        aborted = arm._settle_trim_arm(target_pose, max_passes=6, tol_ticks=1, settle_s=0.0)
        assert aborted is False
        # Gentle trim profile written once and restored to defaults at end
        assert bus.acceleration_history == [
            {"wrist_roll": TRIM_MOTION_ACCELERATION, "wrist_flex": TRIM_MOTION_ACCELERATION},
            {"wrist_roll": DEFAULT_MOTION_ACCELERATION, "wrist_flex": DEFAULT_MOTION_ACCELERATION},
        ]
        assert bus.goal_velocity_history == [
            {"wrist_roll": TRIM_MOTION_VELOCITY, "wrist_flex": TRIM_MOTION_VELOCITY},
            {"wrist_roll": DEFAULT_MOTION_VELOCITY, "wrist_flex": DEFAULT_MOTION_VELOCITY},
        ]
        # Reversal (wrist_roll) and near-deadband stall (wrist_flex) both arrest after pass 2 (no 6-pass hammering)
        roll_writes = [w for w in bus.writes if "wrist_roll" in w]
        flex_writes = [w for w in bus.writes if "wrist_flex" in w]
        assert len(roll_writes) == 1
        assert len(flex_writes) == 1
    finally:
        arm.disconnect()
