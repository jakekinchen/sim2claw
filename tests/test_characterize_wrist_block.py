"""Offline fixtures only. No calibration, devices or recording files required."""

from types import SimpleNamespace

import numpy as np
import pytest

from tools import audit_joint_deadbands as axes
from tools import characterize_wrist_block as block


def test_design_frozen_and_contiguous():
    u, spans = block.design()
    assert [s["counts"] for s in spans] == [12, -12, 10, 6, -10, -6]
    assert len(u) == 327 and max(abs(u)) * block.COUNT < 1.1
    for s in spans:
        assert u[s["top"]] == s["counts"]
        assert u[s["start"]] == u[s["returned"]] == u[s["end"]] == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_return_must_persist_in_three_samples(sign):
    span = {"counts": sign * 12, "start": 0, "top": 1, "end": 4}
    q = sign * block.COUNT * np.array([0.0, 5, 4, 3, 3])
    assert not block.metrics(q, span)["returned_two_counts"]
    q[2] = q[3]
    m = block.metrics(q, span)
    assert m["returned_two_counts"]
    assert m["residual_counts"] == pytest.approx(3)


@pytest.fixture
def example():
    offsets, spans = block.design()
    rows = np.zeros((len(offsets), 6))
    rows[:, 4] = offsets * block.COUNT
    start = [1] * 6
    plan = {
        "start": {"raw": start, "retained_goal_raw": start},
        "predicted": rows.tolist(),
        "targets": rows.tolist(),
        "spans": spans,
    }
    samples = [
        {
            "command": row.tolist(),
            "actual": row.tolist(),
            "observability_timestamps": {
                "follower_command_call_completed_monotonic_seconds": j / 20,
                "follower_position_read_completed_monotonic_seconds": j / 20 + 0.003,
            },
        }
        for j, row in enumerate(rows[1:], 1)
    ]
    trace = {
        "startup": {
            "follower_start_raw": start,
            "digital_leader_seed_raw": start,
            "loaded_settle": [{"position": rows[0].tolist()}],
        },
        "release": {"all_off_sampled": True, "errors": []},
        "samples": samples,
    }
    receipt = {
        "proof_class": "physical_wrist_characterization",
        "sent_samples": len(samples),
        "prediction_sha256": "fixture",
        "after": {"all_six_torque_off": True},
        "trace": trace,
    }
    return plan, receipt


def test_aligned_score_excludes_seed(example):
    plan, rec = example
    rec["trace"]["samples"][0]["actual"][4] += 0.5
    result = block.score(plan, rec, "fixture")
    assert result["mae_deg"] == pytest.approx(0.5 / 326)
    assert result["max_deg"] == 0.5
    assert len(result["cycles"]) == 6


@pytest.mark.parametrize(
    "fault", ["startup", "binding", "partial", "command", "duplicate", "release"]
)
def test_bad_session_rejected(example, fault):
    plan, rec = example
    s = rec["trace"]["samples"]
    if fault == "startup":
        rec.update(fault="activation_readback", trace={})
    elif fault == "binding":
        rec["prediction_sha256"] = "other"
    elif fault == "partial":
        s.pop()
    elif fault == "command":
        s[20]["command"][4] += 0.1
    elif fault == "duplicate":
        s[1]["observability_timestamps"] = s[0]["observability_timestamps"]
    else:
        rec["trace"]["release"]["errors"].append("failed")
    with pytest.raises(ValueError):
        block.score(plan, rec, "fixture")


def test_axis_replay_ablates_only_selected_joint_and_matches_hold_end(monkeypatch):
    model = {
        "per_joint": {
            name: {"delay_s": 0.04, "deadband": 0.01} for name in axes.SYSID_JOINT_ORDER
        }
    }
    u = np.repeat([0.0, 0.1], 10)[:, None] * np.ones((1, 6))
    y = np.vstack([np.ones(6), u])
    tc = np.arange(20) * 0.05 + 0.04
    m = SimpleNamespace(command_q=u, actual_q=y, t_cq_s=tc, t_aq_s=np.r_[0, tc + 0.003])

    def rollout(self, te, tc, cmd, q0):
        out = y.copy()
        out[-1] += [
            0 if p["deadband"] else 0.01 for p in self.payload["per_joint"].values()
        ]
        return out

    monkeypatch.setattr(axes.PendantReplay, "rollout", rollout)
    result = axes.audit(m, model)["joints"]
    assert all(v["plant"]["mae"] == 0 and v["holds"] == 1 for v in result.values())
    assert result["jaw"]["without_own_deadband"]["hold_mae"] == pytest.approx(1)
    assert result["pitch"]["without_own_deadband"]["mae"] == pytest.approx(
        np.rad2deg(0.01) / 20
    )
    assert all(p["deadband"] == 0.01 for p in model["per_joint"].values())
    m.t_cq_s[1] = m.t_aq_s[1]
    with pytest.raises(ValueError):
        axes.audit(m, model)
