from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from sim2claw.capability.registry import CapabilityRegistry, RegistryError
from sim2claw.capability.spec import (
    ActionPrimitive,
    CapabilityProgram,
    CapabilitySpec,
    Certificate,
    ElementModel,
    EvaluatorManifest,
    FunctionalEffect,
    FunctionalModel,
    InterfaceCandidate,
    Publication,
    TrialResult,
    heldout_and_development_seeds,
    wilson_lower_bound,
)
from sim2claw.capability.types import JointState, JointTrajectory, TrajectoryPoint


def _spec(**overrides) -> CapabilitySpec:
    base = CapabilitySpec(
        capability_id="panel.lamp_b.turn_on",
        title="Turn on lamp B",
        description="Make lamp B read on.",
        goal={"kind": "observable_equals", "channel": "lamp_b", "value": True},
        workcell_id="capability_lab_v1",
    )
    return replace(base, **overrides)


def _chain(spec: CapabilitySpec, successes: int = 20, trials: int = 20):
    dev, held = heldout_and_development_seeds(100, 5, trials)
    evaluator = EvaluatorManifest(
        evaluator_id="panel_lamp_eval_v1",
        capability_id=spec.capability_id,
        spec_sha256=spec.sha256,
        success_predicate=dict(spec.goal),
        development_seeds=dev,
        heldout_seeds=held,
        perturbations={"panel_xy_m": 0.004},
        min_success_lower_bound=0.8,
    )
    program = CapabilityProgram(spec.capability_id, "classical", {"steps": [{"op": "press", "element": "button_2"}]})
    results = tuple(
        TrialResult(seed=s, success=i < successes, duration_s=1.0) for i, s in enumerate(held)
    )
    certificate = Certificate(
        capability_id=spec.capability_id,
        spec_sha256=spec.sha256,
        evaluator_sha256=evaluator.sha256,
        program_sha256=program.sha256,
        backend_id="classical",
        trials=results,
        min_success_lower_bound=evaluator.min_success_lower_bound,
    )
    return evaluator, certificate, program


def test_joint_messages_round_trip_and_validate():
    state = JointState(("a", "b"), (0.1, 0.2), (0.0, 0.0))
    assert JointState.from_json(json.loads(json.dumps(state.to_json()))) == state
    assert state.positions(("b", "a")).tolist() == [0.2, 0.1]
    with pytest.raises(ValueError):
        JointState(("a",), (float("nan"),))
    traj = JointTrajectory(("a",), (TrajectoryPoint((0.0,), 0.0), TrajectoryPoint((1.0,), 2.0)))
    assert traj.sample(1.0) == pytest.approx(np.array([0.5]))
    assert JointTrajectory.from_json(traj.to_json()) == traj
    joined = traj.then(traj)
    assert joined.duration_s == pytest.approx(4.0)
    with pytest.raises(ValueError):
        JointTrajectory(("a",), (TrajectoryPoint((0.0,), 1.0), TrajectoryPoint((1.0,), 1.0)))


def test_wilson_lower_bound_values():
    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(20, 20) == pytest.approx(0.8389, abs=1e-3)
    assert wilson_lower_bound(10, 20) < 0.5


def test_records_round_trip_with_stable_hashes():
    spec = _spec()
    evaluator, certificate, program = _chain(spec)
    for record, cls in (
        (spec, CapabilitySpec),
        (evaluator, EvaluatorManifest),
        (certificate, Certificate),
        (program, CapabilityProgram),
    ):
        again = cls.from_json(json.loads(json.dumps(record.to_json())))
        assert again.sha256 == record.sha256
    model = FunctionalModel(
        model_id="m1",
        workcell_id="capability_lab_v1",
        observable_channels=("lamp_a", "lamp_b"),
        elements=(
            ElementModel(
                candidate=InterfaceCandidate("button_2", (0.1, 0.2, 0.8), (0, 0, 1), 0.02),
                action=ActionPrimitive("press", (0, 0, -1), depth_m=0.006),
                effects=(FunctionalEffect("lamp_b", "toggle", 0.95, 4),),
            ),
        ),
    )
    again = FunctionalModel.from_json(json.loads(json.dumps(model.to_json())))
    assert again.sha256 == model.sha256
    assert [e.candidate.element_id for e, _ in again.effects_on("lamp_b")] == ["button_2"]


def test_evaluator_rejects_overlapping_seeds():
    spec = _spec()
    with pytest.raises(ValueError):
        EvaluatorManifest("e", spec.capability_id, spec.sha256, {}, (1, 2), (2, 3), {}, 0.8)


def test_registry_publish_resolve_revoke(tmp_path):
    registry = CapabilityRegistry(tmp_path)
    spec = _spec()
    evaluator, certificate, program = _chain(spec)
    publication = registry.publish(spec, evaluator, certificate, program)
    assert publication.version == "1.0.0"
    assert publication.tool_name == "panel_lamp_b_turn_on_v1"
    entry = registry.resolve(spec.capability_id)
    assert entry.certificate.passed and entry.program == program
    # Same spec, new certificate -> minor bump; changed spec -> major bump.
    assert registry.publish(spec, evaluator, certificate, program).version == "1.1.0"
    spec2 = _spec(description="Make lamp B read on, verified twice.")
    ev2, cert2, prog2 = _chain(spec2)
    assert registry.publish(spec2, ev2, cert2, prog2).version == "2.0.0"
    registry.revoke(spec.capability_id, "2.0.0")
    assert registry.resolve(spec.capability_id).publication.version == "1.1.0"
    with pytest.raises(RegistryError):
        registry.publish(spec, evaluator, certificate, program, version="1.0.0")
    assert [e.spec.capability_id for e in registry.active_entries()] == [spec.capability_id]


def test_registry_refuses_failed_or_broken_chains(tmp_path):
    registry = CapabilityRegistry(tmp_path)
    spec = _spec()
    evaluator, failing, program = _chain(spec, successes=10)
    with pytest.raises(RegistryError, match="did not pass"):
        registry.publish(spec, evaluator, failing, program)
    evaluator, certificate, program = _chain(spec)
    tampered = CapabilityProgram(spec.capability_id, "classical", {"steps": []})
    with pytest.raises(RegistryError, match="program"):
        registry.publish(spec, evaluator, certificate, tampered)
    dev_trial = replace(certificate, trials=(TrialResult(seed=evaluator.development_seeds[0], success=True, duration_s=1.0),) * 30)
    with pytest.raises(RegistryError, match="held-out"):
        registry.publish(spec, evaluator, dev_trial, program)


def test_registry_detects_tampering_on_load(tmp_path):
    registry = CapabilityRegistry(tmp_path)
    spec = _spec()
    evaluator, certificate, program = _chain(spec)
    registry.publish(spec, evaluator, certificate, program)
    path = tmp_path / spec.capability_id / "1.0.0" / "program.json"
    payload = json.loads(path.read_text())
    payload["body"]["steps"] = []
    path.write_text(json.dumps(payload))
    with pytest.raises(RegistryError):
        registry.resolve(spec.capability_id)


def test_publication_rejects_bad_ids():
    with pytest.raises(ValueError):
        Publication("Bad-Id", "1.0.0", "a", "b", "c")
    with pytest.raises(ValueError):
        Publication("ok.id", "1.0", "a", "b", "c")
