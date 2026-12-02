import numpy as np
import pytest

from sim2claw.capability.twin import (
    ManualClock,
    ReplaySource,
    SyntheticSource,
    TwinSynchronizer,
)
from sim2claw.capability.types import JointState, JointTrajectory, TrajectoryPoint
from sim2claw.current_workcell import build_current_workcell_spec

ARM = "left"
NAMES = tuple(
    f"{ARM}_{s}"
    for s in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
)


@pytest.fixture(scope="module")
def model():
    return build_current_workcell_spec().compile()


def synth(clock, **kw):
    args = dict(amplitude=0.2, frequency_hz=0.3, noise_rad=0.0, seed=1)
    args.update(kw)
    return SyntheticSource(NAMES, now=clock.now, **args)


def test_kinematic_tracking_stays_in_sync(model):
    clock = ManualClock()
    twin = TwinSynchronizer(model, ARM)
    samples = twin.run(synth(clock, noise_rad=0.002), 3.0, clock)
    assert all(s.in_sync for s in samples[3:])
    assert max(s.joint_residual_rad for s in samples[3:]) < twin.max_joint_residual_rad
    assert twin.health(clock.now())["in_sync"]


def test_no_data_is_not_in_sync(model):
    twin = TwinSynchronizer(model, ARM)
    assert twin.health(0.0)["in_sync"] is False
    s = twin.tick(0.0)
    assert not s.in_sync and s.reason == "no data"


def test_dropout_goes_stale_within_bound(model):
    clock = ManualClock()
    twin = TwinSynchronizer(model, ARM)
    samples = twin.run(synth(clock, dropout_after_s=1.0), 3.0, clock)
    last_obs = max(
        s.time_s for s in samples if s.observation_age_s is not None and s.observation_age_s < 1e-9
    )
    assert last_obs <= 1.0 + 1e-9
    first_bad = next(s for s in samples if s.time_s > last_obs and not s.in_sync)
    assert first_bad.time_s - last_obs <= twin.max_age_s + 1 / twin.rate_hz + 1e-9
    assert "stale" in first_bad.reason
    assert not samples[-1].in_sync


def test_extrapolation_reduces_error_vs_true_signal(model):
    # constant-velocity signal observed at 10 Hz, ticked at 60 Hz
    v = np.array([0.4, -0.3, 0.2, 0.1, -0.2, 0.0])
    q0 = np.array([0.1, 0.2, -0.1, 0.0, 0.3, 0.0])

    def err(max_extrap):
        twin = TwinSynchronizer(model, ARM, max_extrapolation_s=max_extrap, max_age_s=1.0)
        worst = 0.0
        for k in range(120):
            t = k / 60.0
            if k % 6 == 0:
                twin.ingest(JointState(NAMES, tuple(q0 + v * t), stamp_s=t), arrival_s=t)
            twin.tick(t)
            if k >= 12:
                truth = q0 + v * t
                worst = max(worst, float(np.max(np.abs(twin.twin_positions()[:5] - truth[:5]))))
        return worst

    assert err(0.05) < 0.5 * err(0.0)


def _dynamic_twin(model):
    return TwinSynchronizer(
        model, ARM, mode="dynamic", max_joint_residual_rad=0.15, max_tool_residual_m=0.05
    )


def _step_to(twin, q, t_start, seconds):
    t = t_start
    for _ in range(int(seconds * twin.rate_hz)):
        twin.ingest(JointState(NAMES, tuple(q), stamp_s=t), arrival_s=t)
        s = twin.tick(t)
        t += 1 / twin.rate_hz
    return s


def test_dynamic_mode_tracks_within_looser_bound(model):
    twin = _dynamic_twin(model)
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    _step_to(twin, q, 0.0, 0.2)
    s = _step_to(twin, np.array([0.3, -0.2, 0.2, 0.1, 0.2, 0.0]), 0.2, 2.0)
    assert s.in_sync, s.reason
    assert s.joint_residual_rad < 0.15


def test_dynamic_twin_flags_observation_it_cannot_follow(model):
    # Kinematic mode copies observations and cannot detect an offset; the
    # dynamic twin must physically follow, so a step beyond what it can reach
    # within one tick is flagged, while a reachable step is not (control).
    def after_step(delta):
        twin = _dynamic_twin(model)
        _step_to(twin, np.zeros(6), 0.0, 0.2)
        q = np.zeros(6)
        q[0] = delta
        t = 0.2
        twin.ingest(JointState(NAMES, tuple(q), stamp_s=t), arrival_s=t)
        return twin.tick(t)

    assert after_step(0.02).in_sync
    s = after_step(1.5)
    assert not s.in_sync and "joint residual" in s.reason
    assert s.joint_residual_rad > 0.15


def test_kinematic_twin_cannot_detect_offset_by_construction(model):
    twin = TwinSynchronizer(model, ARM)
    q = np.zeros(6)
    twin.ingest(JointState(NAMES, tuple(q), stamp_s=0.0), arrival_s=0.0)
    twin.tick(0.0)
    q[0] = 1.5
    twin.ingest(JointState(NAMES, tuple(q), stamp_s=0.0166), arrival_s=0.0166)
    assert twin.tick(0.0166).joint_residual_rad < 0.05


def test_gripper_only_observation_is_not_in_sync(model):
    twin = TwinSynchronizer(model, ARM)
    twin.ingest(JointState((NAMES[5],), (0.1,), stamp_s=0.0), arrival_s=0.0)
    s = twin.tick(0.0)
    assert not s.in_sync and "incomplete" in s.reason
    assert not twin.health(0.0)["in_sync"]
    ok, msg = twin.gate(_traj(_ready_twin(model), 0.0), 0.0)
    assert not ok and "incomplete" in msg


def test_partial_arm_observation_is_not_in_sync(model):
    twin = TwinSynchronizer(model, ARM)
    twin.ingest(JointState(NAMES[:3], (0.1, 0.1, 0.1), stamp_s=0.0), arrival_s=0.0)
    s = twin.tick(0.0)
    assert not s.in_sync and "incomplete" in s.reason
    # completing the arm over later messages brings it into sync
    twin.ingest(JointState(NAMES[3:5], (0.1, 0.1), stamp_s=0.01), arrival_s=0.01)
    assert twin.tick(0.01).in_sync


def _ready_twin(model):
    clock = ManualClock()
    twin = TwinSynchronizer(model, ARM)
    twin.run(synth(clock), 1.0, clock)
    return twin


def _traj(twin, delta):
    start = twin.twin_positions(NAMES[:5]) + delta
    return JointTrajectory(
        NAMES[:5],
        (TrajectoryPoint(tuple(start), 0.0), TrajectoryPoint(tuple(start + 0.1), 1.0)),
    )


def test_gate_allows_trajectory_from_twin_state(model):
    twin = _ready_twin(model)
    ok, msg = twin.gate(_traj(twin, 0.0), twin.last_sample.time_s)
    assert ok, msg


def test_gate_refuses_when_out_of_sync(model):
    twin = _ready_twin(model)
    twin.tick(twin.last_sample.time_s + 1.0)  # observations go stale
    ok, msg = twin.gate(_traj(twin, 0.0), twin.last_sample.time_s)
    assert not ok and "not in sync" in msg


def test_gate_and_health_refuse_when_ticks_stop(model):
    twin = _ready_twin(model)
    t = twin.last_sample.time_s
    assert twin.health(t)["in_sync"]  # cached sample is in sync
    traj = _traj(twin, 0.0)
    ok, _ = twin.gate(traj, t)
    assert ok
    # the tick loop stalls; no tick is made, only the clock moves on
    assert not twin.health(t + 1.0)["in_sync"]
    ok, msg = twin.gate(traj, t + 1.0)
    assert not ok and "stale" in msg


def test_gate_refuses_trajectory_away_from_twin(model):
    twin = _ready_twin(model)
    ok, msg = twin.gate(_traj(twin, 0.2), twin.last_sample.time_s)
    assert not ok and "trajectory start" in msg


def test_gate_refuses_before_any_data(model):
    twin = TwinSynchronizer(model, ARM)
    ok, _ = twin.gate(_traj(_ready_twin(model), 0.0), 0.0)
    assert not ok


def test_observation_without_gripper_and_replay_source(model):
    clock = ManualClock()
    states = [
        JointState(NAMES[:5], (0.1,) * 5, stamp_s=t / 30) for t in range(0, 30)
    ]
    twin = TwinSynchronizer(model, ARM)
    samples = twin.run(ReplaySource(states, clock.now), 0.8, clock)
    assert samples[-1].in_sync
    assert twin.twin_positions(NAMES[:5]) == pytest.approx(np.full(5, 0.1), abs=1e-6)
