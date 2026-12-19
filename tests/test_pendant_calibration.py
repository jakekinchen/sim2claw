"""Command travel is evidence about response, never a substitute for measured motion."""
import numpy as np
import pytest

from sim2claw.pendant_calibration import first_travel, estimate_steps


@pytest.mark.parametrize('joint', range(6))
@pytest.mark.parametrize('sign', [-1, 1])
def test_first_sustained_travel(joint, sign):
    start = np.arange(6, dtype=float) * 5
    actual = np.tile(start, (14, 1))
    commands = actual.copy()
    commands[4:, joint] += sign * np.arange(1, 11) / 4
    actual[6, joint] += sign * .18  # one spike
    actual[8, joint] += sign * .10  # only one count
    actual[9:, joint] += sign * .18
    observations = first_travel(start, commands, actual, .07)
    assert observations == [(joint, sign, 9, 1.5)]
    assert not first_travel(start, commands, actual[:]*0+start, .07)
    assert not first_travel(start, commands, 2*start-actual, .07)
    assert not first_travel(start, commands[:11], actual[:11], .07)


def test_reversal_and_nonfinite_records_do_not_count():
    start = np.zeros(6)
    cmd = np.zeros((15, 6))
    measured = cmd.copy()
    cmd[5:, 1] = -.5
    cmd[7:, 1] = 1.5
    measured[10:, 1] = 1
    assert not first_travel(start, cmd, measured, .07)
    cmd[6, 1] = np.nan
    with pytest.raises(ValueError):
        first_travel(start, cmd, measured, .07)


def test_single_direction_estimate_needs_independent_runs_and_a_bounded_step():
    runs = [[(2, -1, 10, x), (4, 1, 9, 5.1)] for x in [2.32, 2.65, 2.8, 4.8]]
    runs[0].append((2, 1, 9, .7))
    results = estimate_steps(runs, 1.1)
    assert results['elbow_flex']['minus']['test_deg'] == 3
    assert results['elbow_flex']['plus']['test_deg'] is None
    assert results['wrist_roll']['plus']['test_deg'] is None
    assert results['gripper']['minus']['count'] == 0


def test_fast_response_stall_and_missing_feedback_are_different():
    from sim2claw.pendant_calibration import jog_response

    q = np.zeros(6)
    cmd = q.copy()
    cmd[2] = -.5
    rows = [dict(command=cmd, actual=q) for _ in range(7)]
    assert jog_response(q, [], .07) is None
    stall = jog_response(q, rows, .07)
    assert stall['command_at_first_response'] is None and stall['peak_travel'] == 0
    for row in rows[2:]:
        row['actual'] = cmd
    assert jog_response(q, rows, .07)['command_at_first_response'] == -.5


def test_measurement_cannot_repeat_or_change_size_or_direction(tmp_path):
    from sim2claw.pendant_executor import PendantExecutorError
    from test_pendant_executor import _half_degree_jog

    ex, gateway, _, move, _ = _half_degree_jog(tmp_path)
    ex.jog_calibration = {"shoulder_pan": {"plus": {"test_deg": .5}}}
    with pytest.raises(PendantExecutorError, match="calibrated"):
        ex.start_move(dict(move, measure_jog=True))
    for name, size in [('minus', .5), ('plus', 1.)]:
        ex.jog_calibration = {"shoulder_pan": {name: {"test_deg": size}}}
        with pytest.raises(PendantExecutorError, match="calibrated"):
            ex.start_move(dict(move, measure_jog=True, repeat_jog=False))
    assert not gateway.leader.targets and ex.snapshot()["state"] == "idle"
