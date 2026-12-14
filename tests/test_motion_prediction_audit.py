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


def test_pendant_replay_never_blends_clock_sources(monkeypatch, tmp_path):
    import json

    path = tmp_path / "receipt.json"
    rows = [{"command": [0] * 6, "actual": [0] * 6, "t": i} for i in range(3)]

    def run():
        path.write_text(
            json.dumps(
                {
                    "trace": rows,
                    "final_state": "stopped",
                    "stop_reason": "test",
                    "samples_completed": 3,
                    "proof_class": "fake_gateway_drag",
                }
            )
        )
        return audit.diagnostic(path, "pendant", None, [])

    monkeypatch.setattr(
        audit, "score", lambda svc, models, te, tc, *args: {"te": te, "tc": tc}
    )
    coarse = run()
    assert coarse["clock"] == "coarse same-tick approximation"
    for i, row in enumerate(rows):
        row["observability_timestamps"] = {
            "follower_command_call_completed_monotonic_seconds": 10 + i * 0.05,
            "follower_position_read_completed_monotonic_seconds": 10.003 + i * 0.05,
        }
    result = run()
    assert result["proof_class"] == "fake_gateway_drag"
    np.testing.assert_allclose(result["te"], [0, 0.05, 0.1])
    np.testing.assert_allclose(result["tc"], [-0.003, 0.047, 0.097])
    rows[1]["observability_timestamps"][
        "follower_position_read_completed_monotonic_seconds"
    ] = 10.2
    with pytest.raises(ValueError, match="ordering"):
        run()
    rows[1].pop("observability_timestamps")
    with pytest.raises(ValueError, match="Partial"):
        run()
