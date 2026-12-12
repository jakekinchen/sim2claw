"""Fixture-only checks. The published replay also checks the original joint scores."""

import numpy as np
import pytest

from tools import audit_motion_prediction as audit


def test_native_units_keep_jaw_separate():
    row = {"measured": [90, -90, 0, 0, 0, 25]}
    q = audit.units([row], "measured")
    np.testing.assert_allclose(q[0], [np.pi / 2, -np.pi / 2, 0, 0, 0, 0.25])
    with pytest.raises(ValueError):
        audit.units([{"bad": [0] * 5 + [np.nan]}], "bad")


def test_replay_orders_events_without_future_commands(monkeypatch):
    class LinearPlant:
        def __init__(self, initial, model_payload):
            self.q = initial.copy()

        def step(self, command, dt):
            self.q += command * dt
            return self.q.copy()

    monkeypatch.setattr(audit, "STS3215ActuatorPlant", LinearPlant)
    # Two changes between samples, one exactly at a read, one after the last read.
    pred = audit.PendantReplay({}).rollout(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.25, 0.5, 1.0, 3.0]),
        np.repeat(np.array([[1.0], [2.0], [4.0], [99.0]]), 6, axis=1),
        np.zeros(6),
    )
    np.testing.assert_allclose(pred, np.repeat([[0.0], [1.25], [5.25]], 6, axis=1))


def test_seed_is_not_scored_as_a_perfect_prediction(monkeypatch):
    class Constant:
        model_id = "fixture"

        def rollout(self, te, tc, commands, q0):
            return np.tile(q0, (len(te), 1))

    monkeypatch.setattr(audit, "tcp_mm", lambda service, q: q[:, :3])
    trace = np.zeros((3, 6))
    trace[:, 0] = [0, 1, 3]
    t = np.arange(3)
    report = audit.score(None, [Constant()], t, t, trace, trace, desired=trace)
    assert report["fixture"]["prediction_mm"]["median"] == 2
    assert report["tracking_mm"]["max"] == 0
    with pytest.raises(ValueError):
        audit.score(None, [Constant()], t, np.array([0, 1, 1]), trace, trace)


def test_tcp_matches_pendant_fk():
    service = audit.PendantKinematicsService()
    q = np.asarray(service.bootstrap()["home"]["joints_rad"])
    nominal = service.forward_kinematics(q)["tcp_xyz_m"]
    low, high = service.joint_ranges[-1]
    q[-1] = (q[-1] - low) / (high - low)
    np.testing.assert_allclose(
        audit.tcp_mm(service, [q])[0], np.array(nominal) * 1000, atol=0.001
    )
