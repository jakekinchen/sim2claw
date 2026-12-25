"""Controller aperture limits against jaw openings recorded on the bench on 2026-12-23. Offline."""

from __future__ import annotations

import pytest

from sim2claw.control import wrist_observer
from sim2claw.control.piece_profile import build_piece_transfer_spec

# Wrist images show the pawn seated in every one of these.
HELD_G2_PAWN_PCT = (8.051, 8.119, 8.322)
HELD_KNIGHT_PCT = (10.149, 10.758, 11.028)
HELD_ROOK_PCT = (10.758, 10.825)
# Goal and final opening of every knight closure that ended in no_retained_opening.
EMPTY_KNIGHT_GOAL_AND_PCT = ((6.4, 6.901), (5.65, 6.089), (4.6, 4.939), (2.8, 3.18), (2.5, 2.909))


def test_pawn_holds_fit_both_pawn_checks_and_other_pieces_do_not() -> None:
    spec = build_piece_transfer_spec("pawn")
    cal = wrist_observer.load_wrist_calibration()
    for opening in HELD_G2_PAWN_PCT:
        assert spec.held_aperture_min_pct <= opening <= spec.held_aperture_max_pct
        # Outside this range the pink-pad fallback runs on black pads and aborts, as in trial a12.
        assert cal.neutral_plinth_aperture_min_pct <= opening <= cal.neutral_plinth_aperture_max_pct
        assert cal.neutral_lift_ref_min_pct <= opening <= cal.neutral_lift_ref_max_pct
    for limit in (spec.held_aperture_max_pct, cal.neutral_plinth_aperture_max_pct, cal.neutral_lift_ref_max_pct):
        assert limit < min(HELD_KNIGHT_PCT + HELD_ROOK_PCT)


@pytest.mark.parametrize("width_mm", [None, 13.44, 14.45, 15.0, 15.99, 16.0, 17.5])
def test_knight_defaults_reject_empty_jaws_and_keep_recorded_holds(width_mm: float | None) -> None:
    spec = build_piece_transfer_spec("knight", expected_grip_width_mm=width_mm)
    assert spec.grip_goal_pct >= 6.4
    assert max(pct for _, pct in EMPTY_KNIGHT_GOAL_AND_PCT) < spec.held_aperture_min_pct
    assert spec.held_aperture_min_pct < min(HELD_KNIGHT_PCT)
    assert max(HELD_KNIGHT_PCT) <= spec.held_aperture_max_pct


@pytest.mark.parametrize("goal,empty_pct", EMPTY_KNIGHT_GOAL_AND_PCT)
def test_requested_goal_sets_the_empty_jaw_limit(goal: float, empty_pct: float) -> None:
    """Jaws closing on air stop up to 0.5 above the goal, so the limit must follow the goal in use."""
    # Goals this low are only accepted for a narrow knight.
    spec = build_piece_transfer_spec("knight", expected_grip_width_mm=14.45, grip_goal_pct=goal)
    assert empty_pct < spec.held_aperture_min_pct
    # A higher goal than the default has to raise the limit too.
    raised = build_piece_transfer_spec("knight", expected_grip_width_mm=14.45, grip_goal_pct=goal + 4.0)
    assert raised.held_aperture_min_pct >= goal + 4.65


def test_rook_holds_fit_the_rook_range() -> None:
    spec = build_piece_transfer_spec("rook", expected_grip_width_mm=16.5)
    assert all(spec.held_aperture_min_pct <= pct <= spec.held_aperture_max_pct for pct in HELD_ROOK_PCT)
