"""Offline matched-start accuracy and direction-aware pre-close correction regression tests.

Uses MockArmBus and offline fallback joint calibration only (never touches hardware,
live services, media, network, or ~/.cache active calibration files).
"""

from __future__ import annotations

import json
from sim2claw.control.goal_events import GoalEvents
import math
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control import board_calibration, chess_transfer as ct, poses, wrist_observer
from sim2claw.control.arm import MockArmBus, SO101Arm


class _ParametricFrictionGravityBus(MockArmBus):
    """MockArmBus with independently scalable stick-slip friction and asymmetric gravity droop."""

    def __init__(
        self,
        cal: dict[str, poses.JointCalibration],
        *,
        friction_scale: float = 1.0,
        gravity_scale: float = 1.0,
        lift_down_droop_override: int | None = None,
        elbow_down_droop_override: int | None = None,
    ) -> None:
        super().__init__()
        self.calibration = cal
        f = max(0.0, float(friction_scale))
        g = max(0.0, float(gravity_scale))
        self.frozen = False
        self.kinetic_pos = {
            "shoulder_pan": int(round(6 * f)),
            "wrist_flex": int(round(7 * f)),
            "wrist_roll": int(round(5 * f)),
        }
        self.kinetic_neg = {
            "shoulder_pan": int(round(5 * f)),
            "shoulder_lift": int(round(34 * g + 5 * f)),
            "elbow_flex": int(round(25 * g + 4 * f)),
            "wrist_flex": int(round(7 * f)),
            "wrist_roll": int(round(4 * f)),
        }
        self.breakaway_pos = {
            "shoulder_pan": int(round(9 * f)),
            "wrist_flex": int(round(11 * f)),
            "wrist_roll": int(round(8 * f)),
        }
        self.breakaway_neg = {
            "shoulder_pan": int(round(9 * f)),
            "shoulder_lift": int(round(34 * g + 7 * f)),
            "elbow_flex": int(round(25 * g + 7 * f)),
            "wrist_flex": int(round(11 * f)),
            "wrist_roll": int(round(8 * f)),
        }
        self.down_fric_kin = {"shoulder_lift": int(round(5 * f)), "elbow_flex": int(round(4 * f))}
        self.down_fric_brk = {"shoulder_lift": int(round(7 * f)), "elbow_flex": int(round(7 * f))}
        self.lift_down_droop = (
            int(lift_down_droop_override) if lift_down_droop_override is not None else int(round(7 * g))
        )
        self.elbow_down_droop = (
            int(elbow_down_droop_override) if elbow_down_droop_override is not None else int(round(2 * g))
        )
        self.moving_dir: dict[str, int] = {j: 0 for j in poses.JOINTS[:5]}

    def read_positions_raw(self) -> dict[str, int]:
        with self._lock:
            for j in self.moving_dir:
                self.moving_dir[j] = 0
        return super().read_positions_raw()

    def write_goal_raw(self, raw_targets: dict[str, int]) -> None:
        with self._lock:
            for j, raw_val in raw_targets.items():
                cal = self.calibration[j]
                cmd = max(cal.range_min, min(cal.range_max, int(raw_val)))
                self.goal_raw[j] = cmd
                if self.torque_enabled.get(j, 0) != 1 or self.torque_limit.get(j, 0) <= 0:
                    continue
                if j == "gripper":
                    pawn_stop_raw = poses.user_to_raw("gripper", 6.63, self.calibration)
                    if cmd < pawn_stop_raw and self.positions_raw[j] >= pawn_stop_raw:
                        self.positions_raw[j] = pawn_stop_raw
                    else:
                        self.positions_raw[j] = cmd
                    continue
                if self.frozen:
                    continue
                cur = int(self.positions_raw[j])
                if j in ("shoulder_lift", "elbow_flex"):
                    up_brk = self.breakaway_neg[j]
                    up_kin = self.kinetic_neg[j]
                    droop = self.lift_down_droop if j == "shoulder_lift" else self.elbow_down_droop
                    up_thresh = up_kin if self.moving_dir[j] == -1 else up_brk
                    if up_thresh == 0 and droop == 0 and self.down_fric_brk[j] == 0:
                        new_pos = cmd
                        self.moving_dir[j] = 1 if cmd > cur else (-1 if cmd < cur else 0)
                    elif droop > 0:
                        if cmd <= cur - up_thresh:
                            new_pos = cmd + up_kin
                            self.moving_dir[j] = -1
                        elif cmd + droop > cur:
                            new_pos = cmd + droop
                            self.moving_dir[j] = 1
                        else:
                            new_pos = cur
                            self.moving_dir[j] = 0
                    else:
                        dn_brk = self.down_fric_brk[j]
                        dn_kin = self.down_fric_kin[j]
                        dn_thresh = dn_kin if self.moving_dir[j] == 1 else dn_brk
                        if cmd >= cur + dn_thresh:
                            new_pos = cmd - dn_kin
                            self.moving_dir[j] = 1
                        elif cmd <= cur - up_thresh:
                            new_pos = cmd + up_kin
                            self.moving_dir[j] = -1
                        else:
                            new_pos = cur
                            self.moving_dir[j] = 0
                else:
                    p_brk, n_brk = self.breakaway_pos[j], self.breakaway_neg[j]
                    p_kin, n_kin = self.kinetic_pos[j], self.kinetic_neg[j]
                    if p_brk == 0 and n_brk == 0:
                        new_pos = cmd
                        self.moving_dir[j] = 1 if cmd > cur else (-1 if cmd < cur else 0)
                    else:
                        p_thresh = p_kin if self.moving_dir[j] == 1 else p_brk
                        n_thresh = n_kin if self.moving_dir[j] == -1 else n_brk
                        if cmd >= cur + p_thresh:
                            new_pos = cmd - p_kin
                            self.moving_dir[j] = 1
                        elif cmd <= cur - n_thresh:
                            new_pos = cmd + n_kin
                            self.moving_dir[j] = -1
                        else:
                            new_pos = cur
                            self.moving_dir[j] = 0
                self.positions_raw[j] = max(cal.range_min, min(cal.range_max, int(new_pos)))


class _Obs:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class _StubOverhead:
    def __init__(self, src_mm: tuple[float, float]) -> None:
        self.src_mm = src_mm

    def capture_reference(self, save_dir: Path | None = None) -> dict[str, Any]:
        return {"ok": True}

    def observe_pawn_for_transfer(self, src: str, dst: str, max_attempts: int = 3, save_dir: Path | None = None):
        return (
            _Obs(
                ok=True, square=src, status="occupied", reason="sim_pawn",
                df_mm=self.src_mm[0], dr_mm=self.src_mm[1], uncertainty_mm=0.45,
                attempts=1, reacquired=False, neighbors_mm={},
            ),
            _Obs(
                ok=True, square=dst, status="empty", reason="sim_empty",
                df_mm=None, dr_mm=None, uncertainty_mm=0.45,
                attempts=1, reacquired=False, neighbors_mm={},
            ),
        )

    def verify_post_release(self, src: str, dst: str, **kw: Any) -> dict[str, Any]:
        return {"ok": True, "from_empty": True, "to_occupied": True, "neighbors_undisturbed": True, "to_error_mm": 0.4}


class _MatchedStartWrist:
    """Anchors pawn_true_mm to actual settled post-descend measured pose for exact initial equality."""

    def __init__(
        self,
        src_sq: str,
        board_cal: board_calibration.BoardCalibration,
        init_vis_err_mm: tuple[float, float],
        *,
        visual_scale: float = 1.0,
        diverge_on_step: int | None = None,
        hold_err_mm: tuple[float, float] | None = None,
    ) -> None:
        self.src_sq = src_sq
        self.board_cal = board_cal
        self.init_vis_err_mm = init_vis_err_mm
        self.visual_scale = float(visual_scale)
        self.diverge_on_step = diverge_on_step
        self.hold_err_mm = hold_err_mm
        self.seq = 100
        self.calls = 0
        self.calibration = wrist_observer.load_wrist_calibration()
        self.stream = None
        self.pawn_true_mm: tuple[float, float] | None = None
        self.initial_raw: dict[str, int] | None = None
        self.initial_pinch_mm: tuple[float, float, float] | None = None
        self.initial_vis_err_mm_recorded: tuple[float, float] | None = None

    def check_preclose_alignment(self, arm: Any, board_cal: Any = None, **kw: Any) -> Any:
        self.calls += 1
        self.seq += 10
        st = arm.read_state()
        bx, by, bz = ct._pinch_rel_square_mm(st.positions, self.src_sq, self.board_cal)
        if self.calls == 1:
            self.initial_raw = {j: int(st.raw[j]) for j in poses.JOINTS}
            self.initial_pinch_mm = (bx, by, bz)
            if self.hold_err_mm is None:
                self.pawn_true_mm = (
                    bx - self.init_vis_err_mm[0] / self.visual_scale,
                    by - self.init_vis_err_mm[1] / self.visual_scale,
                )
        if self.hold_err_mm is not None:
            df_err, dr_err = self.hold_err_mm
        else:
            assert self.pawn_true_mm is not None
            df_err = (bx - self.pawn_true_mm[0]) * self.visual_scale
            dr_err = (by - self.pawn_true_mm[1]) * self.visual_scale
            if self.diverge_on_step is not None and self.calls >= self.diverge_on_step:
                df_err += 3.5
                dr_err += 3.5
        if self.calls == 1:
            self.initial_vis_err_mm_recorded = (round(df_err, 3), round(dr_err, 3))
        return _Obs(
            ok=True, pawn_detected=True,
            df_err_mm=round(df_err, 3), dr_err_mm=round(dr_err, 3),
            applied_df_mm=round(-df_err, 3), applied_dr_mm=round(-dr_err, 3),
            uncertainty_mm=0.14, score=0.75, fk_z_mm=round(bz, 2),
            pose_skew_ms=3.0, frame_seq=self.seq, attempts=2,
            reacquired=False, occluded=False, clamped=False,
            reason="preclose_verified_2frame",
        )

    def verify_grasp_after_lift(self, arm: Any, **kw: Any) -> Any:
        self.seq += 10
        return wrist_observer.WristGraspVerification(
            ok=True, held=True, grip_type="plinth", gap_px=42.0,
            pose_skew_ms=3.0, frame_seq=self.seq, attempts=2, reason="sim_held",
        )

    def measure_in_hand_offset(self, arm: Any, **kw: Any) -> Any:
        self.seq += 10
        return wrist_observer.WristInHandOffset(
            ok=True, pawn_detected=True, grip_type="plinth",
            held_df_mm=0.1, held_dr_mm=-0.2, place_z_adjust_mm=0.0,
            uncertainty_mm=0.2, frame_seq=self.seq, attempts=2, reason="sim_in_hand",
        )


def _offline_cal(tmp_path: Path) -> tuple[Path, dict[str, poses.JointCalibration]]:
    missing = tmp_path / "offline_fallback_cal.json"
    return missing, poses.load_calibration(missing)


def test_plan_preclose_xy_step_bounded_uncertainty_tapered_and_sign_symmetric() -> None:
    """Step law stays in [0.60, 0.80], tapers on high/missing uncertainty, caps at 3.5 mm, and is sign-symmetric."""
    # Missing uncertainty -> exact conservative floor 0.60.
    s_df, s_dr, s_mag, gain = ct._plan_preclose_xy_step(1.996, 0.320, uncertainty_mm=None)
    assert gain == pytest.approx(ct.GUIDED_PRECLOSE_STEP_GAIN)
    assert s_df == pytest.approx(-0.6 * 1.996)
    assert s_dr == pytest.approx(-0.6 * 0.320)

    # High uncertainty (0.8 mm on 2.021 mm) -> tapers back to conservative 0.60 floor.
    _, _, _, gain_noisy = ct._plan_preclose_xy_step(1.996, 0.320, uncertainty_mm=0.80)
    assert gain_noisy == pytest.approx(ct.GUIDED_PRECLOSE_STEP_GAIN)

    # Cleanly measurable error (+1.996, +0.320, unc=0.14) -> strictly damped inside (0.60, 0.80].
    df_p, dr_p, mag_p, gain_p = ct._plan_preclose_xy_step(1.996, 0.320, uncertainty_mm=0.14)
    assert ct.GUIDED_PRECLOSE_STEP_GAIN < gain_p <= ct.GUIDED_PRECLOSE_MAX_STEP_GAIN
    assert mag_p <= ct.GUIDED_PRECLOSE_MAX_STEP_MM

    # Opposite sign -> exact negated vector and identical gain/magnitude.
    df_n, dr_n, mag_n, gain_n = ct._plan_preclose_xy_step(-1.996, -0.320, uncertainty_mm=0.14)
    assert df_n == pytest.approx(-df_p)
    assert dr_n == pytest.approx(-dr_p)
    assert mag_n == pytest.approx(mag_p)
    assert gain_n == pytest.approx(gain_p)

    # Large error (5.012 mm) keeps multi-step visual verification (0.6 * 5.012 = 3.007 mm < 3.5 mm).
    _, _, mag_5mm, gain_5mm = ct._plan_preclose_xy_step(3.75, 3.325, uncertainty_mm=0.14)
    assert gain_5mm == pytest.approx(ct.GUIDED_PRECLOSE_STEP_GAIN)
    assert mag_5mm == pytest.approx(ct.GUIDED_PRECLOSE_STEP_GAIN * math.hypot(3.75, 3.325))
    assert math.hypot(3.75, 3.325) - mag_5mm > ct.GUIDED_PRECLOSE_TOL_MM

    # Very large error (6.5 mm) -> strictly capped at GUIDED_PRECLOSE_MAX_STEP_MM (3.5 mm).
    _, _, mag_big, gain_big = ct._plan_preclose_xy_step(6.5, 0.0, uncertainty_mm=0.14)
    assert gain_big <= ct.GUIDED_PRECLOSE_MAX_STEP_GAIN
    assert mag_big == pytest.approx(ct.GUIDED_PRECLOSE_MAX_STEP_MM)

    # Zero error -> zero step.
    assert ct._plan_preclose_xy_step(0.0, 0.0, uncertainty_mm=0.14)[:3] == (0.0, 0.0, 0.0)


def test_extract_settled_directional_trim_bias_and_compose_hover_bias_invariants(tmp_path: Path) -> None:
    """Directional lag extraction ignores 0-tick jitter, upward gravity climbs, and respects invalidation."""
    _, cal = _offline_cal(tmp_path)
    tel_path = tmp_path / "telemetry.jsonl"
    ge_path = tmp_path / "goal_events.jsonl"
    rows = [
        # Segment 1: pre_grasp_open moves pan +50 ticks with +6 kinetic lag; wrist_roll +40 ticks with +5 lag.
        {
            "kind": "segment_start",
            "phase": "pre_grasp_open",
            "start_raw": {"shoulder_pan": 2000, "shoulder_lift": 1500, "elbow_flex": 2500, "wrist_flex": 2000, "wrist_roll": 2000},
            "requested_deg": {j: 0.0 for j in poses.JOINTS[:5]},
        },
        {
            "kind": "goal",
            "stage": "interpolate",
            "outcome": "returned",
            "goal_raw": {"shoulder_pan": 2056, "shoulder_lift": 1520, "elbow_flex": 2470, "wrist_flex": 2087, "wrist_roll": 2045},
        },
        {
            "kind": "encoder",
            "stage": "interpolate",
            "raw": {"shoulder_pan": 2050, "shoulder_lift": 1527, "elbow_flex": 2499, "wrist_flex": 2080, "wrist_roll": 2040},
        },
        {"kind": "segment_end", "outcome": "completed"},
        # Segment 2: descend_approach barely moves pan (-1 tick), keeps wrist_flex stationary at 2080
        # despite biased segment_start["start_raw"]=2087 (must use stage=="start" encoder 2080, not 2087!),
        # and folds elbow_flex upward (-20 ticks, lag=-29) -> must NOT store upward gravity breakaway!
        {
            "kind": "segment_start",
            "phase": "descend_approach",
            "start_raw": {"shoulder_pan": 2050, "shoulder_lift": 1527, "elbow_flex": 2499, "wrist_flex": 2087, "wrist_roll": 2040},
            "requested_deg": {j: 0.0 for j in poses.JOINTS[:5]},
        },
        {
            "kind": "encoder",
            "stage": "start",
            "raw": {"shoulder_pan": 2050, "shoulder_lift": 1527, "elbow_flex": 2499, "wrist_flex": 2080, "wrist_roll": 2040},
        },
        {
            "kind": "goal",
            "stage": "interpolate",
            "outcome": "returned",
            "goal_raw": {"shoulder_pan": 2047, "shoulder_lift": 1550, "elbow_flex": 2450, "wrist_flex": 2080, "wrist_roll": 2040},
        },
        {
            "kind": "encoder",
            "stage": "interpolate",
            "raw": {"shoulder_pan": 2049, "shoulder_lift": 1558, "elbow_flex": 2479, "wrist_flex": 2080, "wrist_roll": 2040},
        },
        {"kind": "segment_end", "outcome": "completed"},
    ]
    tel_path.write_text("{}\n", encoding="utf-8")
    tape = GoalEvents(tel_path, 0., "mock", cal)
    for entry in rows:
        tape.add(entry["kind"]).update(entry)
    tape.outcome = "completed"
    tape.save()

    cache = ct._extract_settled_directional_trim_bias(tel_path, cal)
    assert cache[("shoulder_pan", 1)] == 6
    assert cache[("wrist_roll", 1)] == 5
    assert cache[("wrist_flex", 1)] == 7
    assert ("wrist_flex", -1) not in cache  # Stationary wrist_flex must NOT fake -7 travel from biased start_raw!
    assert cache[("shoulder_lift", 1)] == -8
    assert ("elbow_flex", -1) not in cache
    assert ("elbow_flex", 1) not in cache

    # Reject truncated, mismatched and malformed recordings, including a valid
    # sibling next to a missing or substituted telemetry file.
    original = ge_path.read_bytes()
    for invalid in (original.splitlines(keepends=True)[0], b"[]\n", b"not json\n",
                    original.replace(b'"seq":2,', b'"seq":6,', 1)):
        ge_path.write_bytes(invalid)
        assert ct._extract_settled_directional_trim_bias(tel_path, cal) == {}
    ge_path.write_bytes(original)
    assert ct._extract_settled_directional_trim_bias(tmp_path / "absent.jsonl", cal) == {}
    tel_path.write_bytes(b"changed")
    assert ct._extract_settled_directional_trim_bias(tel_path, cal) == {}

    # Missing telemetry directory -> clean empty dict.
    assert ct._extract_settled_directional_trim_bias(tmp_path / "missing_dir" / "absent.jsonl", cal) == {}
    assert ct._extract_settled_directional_trim_bias(None, cal) == {}

    # Composing hover bias returns (None, default_caps) immediately if fresh_hover_bias was invalidated.
    start = {"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 1.0, "wrist_roll": 0.0}
    target = {"shoulder_pan": 1.0, "shoulder_lift": 1.0, "elbow_flex": 1.0, "wrist_flex": 0.0, "wrist_roll": 1.0}
    inv_bias, inv_caps = ct._compose_phase_hover_bias(start, target, None, cache)
    assert inv_bias is None
    assert inv_caps == ct._PRECLOSE_TRIM_APPROACH_CAPS_RAW

    # Valid fresh_hover_bias overlays matching-direction pan=+6 and adds protective downward elbow hold (-2 for lift=-8).
    fresh = {"shoulder_pan": -2, "shoulder_lift": -8, "elbow_flex": 0, "wrist_flex": -7, "wrist_roll": 4}
    composed, caps = ct._compose_phase_hover_bias(start, target, fresh, cache)
    assert composed is not None
    assert composed["shoulder_pan"] == 6
    assert composed["shoulder_lift"] == -8
    assert composed["elbow_flex"] == -2
    assert composed["wrist_flex"] == -7  # Opposite of cached ("wrist_flex", +1), so retains fresh -7
    assert composed["wrist_roll"] == 5
    # Directly measured kinetic lag unlocks bounded kinetic cap; unmeasured wrist_flex stays at conservative cap.
    assert caps["shoulder_pan"] == ct._PRECLOSE_KINETIC_TRIM_CAPS_RAW["shoulder_pan"]
    assert caps["wrist_flex"] == ct._PRECLOSE_TRIM_APPROACH_CAPS_RAW["wrist_flex"]

    # Zero-gravity fresh bias (shoulder_lift=0) MUST NOT invent protective downward elbow hold.
    fresh_g0 = {"shoulder_pan": 0, "shoulder_lift": 0, "elbow_flex": 0, "wrist_flex": 0, "wrist_roll": 0}
    composed_g0, _ = ct._compose_phase_hover_bias(start, target, fresh_g0, {})
    assert composed_g0 is not None
    assert composed_g0["elbow_flex"] == 0

    # If downward elbow droop was genuinely measured as 0 in cache, keep 0.
    composed_meas0, _ = ct._compose_phase_hover_bias(start, target, fresh, {**cache, ("elbow_flex", 1): 0})
    assert composed_meas0 is not None
    assert composed_meas0["elbow_flex"] == 0


def test_build_bounded_preclose_trim_approach_scales_tilt_z_but_never_bypasses_hard_safety(tmp_path: Path) -> None:
    """Bounded builder scales reducible tilt/Z limits through strict checks, never bypassing neighbor/tip/limit gates."""
    _, cal = _offline_cal(tmp_path)
    limits = poses.joint_limits(cal)
    bcal = board_calibration.load_board_calibration()

    target = ct.align_pose_yaw(
        ct.solve_square_ik("F1", z_offset_m=0.046, gripper_pct=24.0, df_mm=-2.0, dr_mm=0.5, board_cal=bcal),
        bcal,
        limits,
    )
    a_df, a_dr, _ = ct._pinch_rel_square_mm(target, "F1", bcal)
    start_wrist_pos = dict(
        target,
        shoulder_pan=target["shoulder_pan"] - 1.0,
        shoulder_lift=target["shoulder_lift"] - 0.8,
        elbow_flex=target["elbow_flex"] - 0.8,
        wrist_flex=target["wrist_flex"] - 1.6,
        wrist_roll=target["wrist_roll"] - 1.0,
    )
    # Z-bound excess (-15 lift, -12 elbow, +7 wrist) fails at 1.0x, scales cleanly inside <=5 mm Z at 0.5x/0.75x.
    z_bias = {"shoulder_pan": 0, "shoulder_lift": -15, "elbow_flex": -12, "wrist_flex": 7, "wrist_roll": 0}
    _, strict_meta = ct._build_preclose_trim_approach(
        "F1", "wrist_preclose_align", start_wrist_pos, target, z_bias,
        approach_z_m=0.046, align_df_mm=a_df, align_dr_mm=a_dr,
        neighbors_mm=None, cal=cal, board_cal=bcal, limits=limits,
    )
    assert strict_meta["applied"] is False and strict_meta["reason"] == "post_bias_z_bound_exceeded"

    _, bounded_meta = ct._build_bounded_preclose_trim_approach(
        "F1", "wrist_preclose_align", start_wrist_pos, target, z_bias,
        approach_z_m=0.046, align_df_mm=a_df, align_dr_mm=a_dr,
        neighbors_mm=None, cal=cal, board_cal=bcal, limits=limits,
    )
    assert bounded_meta["applied"] is True
    assert bounded_meta["bias_scale"] in (0.75, 0.5, 0.25)
    assert abs(bounded_meta["post_bias_z_delta_mm"]) <= ct.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM
    assert bounded_meta["min_tip_z_mm"] >= ct.GUIDED_PRECLOSE_MIN_TIP_CLEARANCE_MM

    # Hard safety refusal (neighbor collision risk) MUST stay neutral and NEVER scale around it.
    nb_g1_df = round(a_df + 15.5 - bcal.pitch_file_mm, 3)
    pan_only_bias = {"shoulder_pan": 6, "shoulder_lift": 0, "elbow_flex": 0, "wrist_flex": 0, "wrist_roll": 0}
    neutral = {j: float(target[j]) for j in poses.JOINTS[:5]}
    app_nb, meta_nb = ct._build_bounded_preclose_trim_approach(
        "F1", "wrist_preclose_align", start_wrist_pos, target, pan_only_bias,
        approach_z_m=0.046, align_df_mm=a_df, align_dr_mm=a_dr,
        neighbors_mm={"G1": [nb_g1_df, a_dr]}, cal=cal, board_cal=bcal, limits=limits,
    )
    assert app_nb == pytest.approx(neutral)
    assert meta_nb["applied"] is False
    assert "neighbor_collision_risk" in meta_nb["reason"]


@pytest.mark.parametrize(
    "src,dst,src_obs_mm,init_err_mm,profile,fric,grav,lift_dr,elbow_dr,max_final_mm",
    [
        # Actual Q/M F1 error (+1.996, +0.320) and exact opposite sign
        ("F1", "D1", (3.407, 3.268), (1.996, 0.320), "pawn-first-rank-1218-v2", 1.0, 1.0, None, None, 0.70),
        ("F1", "D1", (3.407, 3.268), (-1.996, -0.320), "pawn-first-rank-1218-v2", 1.0, 1.0, None, None, 0.70),
        # D1 and D2 (including former 1.487 / 1.460 mm tight-margin cases)
        ("D1", "F1", (1.500, 1.500), (2.200, -1.800), "pawn-first-rank-1218-v2", 1.0, 1.0, None, None, 0.85),
        ("D2", "D1", (1.500, 1.500), (2.200, -1.900), None, 1.0, 1.0, None, None, 0.85),
        # Unseen squares across both approach signs and rank 2 (B2 + tight-tilt F2)
        ("C1", "D1", (0.500, 0.500), (-2.600, 1.800), None, 1.0, 1.0, None, None, 0.90),
        # A 0.1 mm change of start moves this case by up to 0.5 mm of friction rounding, so its
        # accuracy is held by test_b2_accuracy_across_nearby_starts and only bounded here.
        ("B2", "C2", (-0.500, 0.400), (-2.300, 1.600), None, 1.0, 1.0, None, None, 1.10),
        ("F2", "E2", (0.400, -0.400), (2.100, -2.000), None, 1.0, 1.0, None, None, 1.45),
        # Separate friction and gravity regimes (including former baseline failures!)
        ("F1", "D1", (3.407, 3.268), (1.996, 0.320), "pawn-first-rank-1218-v2", 0.0, 0.0, None, None, 0.55),
        ("F1", "D1", (3.407, 3.268), (1.996, 0.320), "pawn-first-rank-1218-v2", 1.0, 0.0, None, None, 0.70),
        ("F1", "D1", (3.407, 3.268), (1.996, 0.320), "pawn-first-rank-1218-v2", 1.4, 1.0, None, None, 0.70),
        ("F1", "D1", (3.407, 3.268), (1.996, 0.320), "pawn-first-rank-1218-v2", 1.5, 0.0, None, None, 0.70),
        ("D2", "D1", (1.500, 1.500), (2.200, -1.900), None, 1.4, 1.0, None, None, 0.85),
        ("D2", "D1", (1.500, 1.500), (2.200, -1.900), None, 0.0, 1.25, 11, 3, 0.75),
    ],
)
def test_matched_start_fixtures_reduce_residuals_across_squares_signs_friction_and_gravity(
    tmp_path: Path,
    src: str,
    dst: str,
    src_obs_mm: tuple[float, float],
    init_err_mm: tuple[float, float],
    profile: str | None,
    fric: float,
    grav: float,
    lift_dr: int | None,
    elbow_dr: int | None,
    max_final_mm: float,
) -> None:
    """Matched-start positive regression fixtures converge with tighter residuals and bounded windup."""
    cal_path, cal = _offline_cal(tmp_path)
    bcal = board_calibration.load_board_calibration()
    bus = _ParametricFrictionGravityBus(
        cal,
        friction_scale=fric,
        gravity_scale=grav,
        lift_down_droop_override=lift_dr,
        elbow_down_droop_override=elbow_dr,
    )
    arm = SO101Arm(bus=bus, calibration_path=cal_path, telemetry_root=tmp_path)
    arm.connect()
    wobs = _MatchedStartWrist(src, bcal, init_err_mm)
    try:
        receipt = ct.run_observed_transfer(
            arm,
            from_sq=src,
            to_sq=dst,
            observer=_StubOverhead(src_obs_mm),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile=profile,
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True, f"Failed: {receipt.get('error')} / {receipt.get('pickup_alignment')}"
    assert receipt["stage"] == "completed"
    pa = receipt["pickup_alignment"]
    assert wobs.initial_vis_err_mm_recorded == (round(init_err_mm[0], 3), round(init_err_mm[1], 3))
    assert pa["converged"] is True
    assert pa["final_error_mm"] <= max_final_mm
    assert pa["final_error_mm"] <= ct.GUIDED_PRECLOSE_TOL_MM
    for step in pa["steps"]:
        assert step["start_basis"] == "measured_encoder_trimmed"
        assert ct.GUIDED_PRECLOSE_STEP_GAIN <= step["step_gain"] <= ct.GUIDED_PRECLOSE_MAX_STEP_GAIN
        if step["backlash_windup"]["used"]:
            assert step["backlash_windup"]["z_lift_mm"] <= ct.GUIDED_PRECLOSE_MAX_WINDUP_EXCURSION_MM + 1e-6
    assert receipt["state"]["awake"] is False
    assert all(int(v) == 0 for v in receipt["state"]["torque_enabled"].values())


def test_b2_accuracy_across_nearby_starts(tmp_path: Path) -> None:
    """Average several starts: one start mostly measures where friction happens to round."""
    errors = []
    for n, init_err_mm in enumerate([(-2.5, 1.6), (-2.3, 1.4), (-2.3, 1.6), (-2.1, 1.6), (-1.9, 1.6)]):
        root = tmp_path / str(n)
        root.mkdir()
        cal_path, cal = _offline_cal(root)
        bcal = board_calibration.load_board_calibration()
        arm = SO101Arm(
            bus=_ParametricFrictionGravityBus(cal, friction_scale=1.0, gravity_scale=1.0),
            calibration_path=cal_path,
            telemetry_root=root,
        )
        arm.connect()
        try:
            receipt = ct.run_observed_transfer(
                arm,
                from_sq="B2",
                to_sq="C2",
                observer=_StubOverhead((-0.500, 0.400)),
                wrist_observer=_MatchedStartWrist("B2", bcal, init_err_mm),
                use_wrist=True,
                board_cal=bcal,
                return_to_park=True,
                speed_scale=40.0,
                compensate_in_hand=True,
                evidence_dir=root / "ev",
            )
        finally:
            arm.disconnect()
        assert receipt["ok"] is True and receipt["pickup_alignment"]["converged"] is True
        errors.append(receipt["pickup_alignment"]["final_error_mm"])
    assert sum(errors) / len(errors) <= 0.70, errors


@pytest.mark.parametrize(
    "src,dst,src_obs_mm,init_err_mm,profile",
    [
        ("F1", "D1", (3.407, 3.268), (1.996, 0.320), "pawn-first-rank-1218-v2"),
        ("D2", "D1", (1.500, 1.500), (2.200, -1.900), None),
    ],
)
def test_paired_matched_start_equality_and_residual_reduction_vs_integrated_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    src: str,
    dst: str,
    src_obs_mm: tuple[float, float],
    init_err_mm: tuple[float, float],
    profile: str | None,
) -> None:
    """From identical measured raw ticks and visual error, candidate strictly reduces residual vs 2253457b policy."""
    cal_path, cal = _offline_cal(tmp_path)
    bcal = board_calibration.load_board_calibration()

    def _run_one(sub: str) -> tuple[dict[str, Any], _MatchedStartWrist]:
        bus = _ParametricFrictionGravityBus(cal, friction_scale=1.0, gravity_scale=1.0)
        arm = SO101Arm(bus=bus, calibration_path=cal_path, telemetry_root=tmp_path / sub)
        arm.connect()
        wobs = _MatchedStartWrist(src, bcal, init_err_mm)
        try:
            receipt = ct.run_observed_transfer(
                arm,
                from_sq=src,
                to_sq=dst,
                observer=_StubOverhead(src_obs_mm),
                wrist_observer=wobs,
                use_wrist=True,
                board_cal=bcal,
                return_to_park=True,
                speed_scale=40.0,
                compensate_in_hand=True,
                release_profile=profile,
                evidence_dir=tmp_path / sub / "ev",
            )
        finally:
            arm.disconnect()
        return receipt, wobs

    cand_receipt, cand_wobs = _run_one("cand")

    # Emulate 2253457b baseline policy locally without mutating production code.
    monkeypatch.setattr(ct, "GUIDED_PRECLOSE_MAX_STEP_GAIN", ct.GUIDED_PRECLOSE_STEP_GAIN)
    monkeypatch.setattr(ct, "_extract_settled_directional_trim_bias", lambda *a, **k: {})
    monkeypatch.setattr(
        ct,
        "_compose_phase_hover_bias",
        lambda _s, _t, fresh, _c: (dict(fresh) if isinstance(fresh, dict) else fresh, dict(ct._PRECLOSE_TRIM_APPROACH_CAPS_RAW)),
    )
    monkeypatch.setattr(ct, "_build_bounded_preclose_trim_approach", ct._build_preclose_trim_approach)
    base_receipt, base_wobs = _run_one("base")

    # Exact matched-start equality on raw ticks, board-frame pinch mm, and initial visual error.
    assert base_wobs.initial_raw == cand_wobs.initial_raw
    assert base_wobs.initial_pinch_mm == pytest.approx(cand_wobs.initial_pinch_mm, abs=1e-6)
    assert base_wobs.initial_vis_err_mm_recorded == cand_wobs.initial_vis_err_mm_recorded
    assert base_receipt["pickup_alignment"]["initial_error_mm"] == cand_receipt["pickup_alignment"]["initial_error_mm"]

    # Both succeed, and candidate achieves a strictly smaller final alignment residual.
    assert base_receipt["ok"] is True and cand_receipt["ok"] is True
    assert cand_receipt["pickup_alignment"]["final_error_mm"] < base_receipt["pickup_alignment"]["final_error_mm"] - 0.25


@pytest.mark.parametrize("visual_scale", [0.80, 1.20])
def test_damped_gain_remains_stable_under_visual_scale_mismatch(tmp_path: Path, visual_scale: float) -> None:
    """Even under +/-20% visual calibration scale error, bounded damped step converges cleanly."""
    cal_path, cal = _offline_cal(tmp_path)
    bcal = board_calibration.load_board_calibration()
    bus = _ParametricFrictionGravityBus(cal, friction_scale=1.0, gravity_scale=1.0)
    arm = SO101Arm(bus=bus, calibration_path=cal_path, telemetry_root=tmp_path)
    arm.connect()
    wobs = _MatchedStartWrist("F1", bcal, (1.996, 0.320), visual_scale=visual_scale)
    try:
        receipt = ct.run_observed_transfer(
            arm,
            from_sq="F1",
            to_sq="D1",
            observer=_StubOverhead((3.407, 3.268)),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is True
    assert receipt["pickup_alignment"]["converged"] is True
    assert receipt["pickup_alignment"]["final_error_mm"] <= ct.GUIDED_PRECLOSE_TOL_MM
    assert receipt["state"]["awake"] is False


@pytest.mark.parametrize(
    "mode,expected_stop",
    [
        ("jam", "no_measured_progress"),
        ("diverge", "diverged"),
        ("outside_1p52", "no_measured_progress"),
    ],
)
def test_matched_start_negative_controls_fail_closed_with_zero_false_successes(
    tmp_path: Path, mode: str, expected_stop: str
) -> None:
    """Jam, visual divergence, and persistent 1.52 mm error abort cleanly with safe torque-off retreat."""
    cal_path, cal = _offline_cal(tmp_path)
    bcal = board_calibration.load_board_calibration()
    bus = _ParametricFrictionGravityBus(cal, friction_scale=1.0, gravity_scale=1.0)
    arm = SO101Arm(bus=bus, calibration_path=cal_path, telemetry_root=tmp_path)
    arm.connect()
    orig_move = arm.move_trajectory

    def _maybe_jam(segments: Any, **kwargs: Any) -> dict[str, Any]:
        names = [n for n, _, _ in segments]
        if mode == "jam" and "wrist_preclose_align" in names:
            bus.frozen = True
        res = orig_move(segments, **kwargs)
        if mode == "jam" and "wrist_preclose_align" in names:
            bus.frozen = False
        return res

    arm.move_trajectory = _maybe_jam  # type: ignore[method-assign]
    wobs = _MatchedStartWrist(
        "F1",
        bcal,
        (1.996, 0.320) if mode != "outside_1p52" else (1.520, 0.0),
        diverge_on_step=2 if mode == "diverge" else None,
        hold_err_mm=(1.520, 0.0) if mode == "outside_1p52" else None,
    )
    try:
        receipt = ct.run_observed_transfer(
            arm,
            from_sq="F1",
            to_sq="D1",
            observer=_StubOverhead((3.407, 3.268)),
            wrist_observer=wobs,
            use_wrist=True,
            board_cal=bcal,
            return_to_park=True,
            speed_scale=40.0,
            compensate_in_hand=True,
            release_profile="pawn-first-rank-1218-v2",
            evidence_dir=tmp_path / "ev",
        )
    finally:
        arm.disconnect()

    assert receipt["ok"] is False
    assert receipt["aborted"] is True
    assert receipt["stage"] == "wrist_preclose_align"
    assert receipt["error"] == "unconfirmed_wrist_correction"
    pa = receipt["pickup_alignment"]
    assert pa["converged"] is False
    assert pa["stop_reason"] == expected_stop
    assert pa["safe_retreat_ok"] is True
    assert receipt["state"]["awake"] is False
    assert all(int(v) == 0 for v in receipt["state"]["torque_enabled"].values())
