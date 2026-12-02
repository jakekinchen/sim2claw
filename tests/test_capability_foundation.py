from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from sim2claw.capability.identity import sha256_of
from sim2claw.capability.ledger import append_row, read_rows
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
    PHYSICAL_REFUSAL,
    Publication,
    TrialResult,
    heldout_and_development_seeds,
    wilson_lower_bound,
)
from sim2claw.capability.types import AuthorityTier, JointState, JointTrajectory, TrajectoryPoint


def _spec(**overrides) -> CapabilitySpec:
    base = CapabilitySpec(
        capability_id="panel.lamp_b.turn_on",
        title="Turn on lamp B",
        description="Make lamp B read on.",
        goal={"kind": "observable_equals", "channel": "lamp_b", "value": True},
        workcell_id="capability_lab_v1",
    )
    return replace(base, **overrides)


def _chain(
    spec: CapabilitySpec,
    successes: int = 20,
    trials: int = 20,
    heldout_start: int = 10100,
    min_success_lower_bound: float = 0.8,
):
    dev, held = heldout_and_development_seeds(100, 5, trials)
    held = tuple(range(heldout_start, heldout_start + trials))
    evaluator = EvaluatorManifest(
        evaluator_id="panel_lamp_eval_v1",
        capability_id=spec.capability_id,
        spec_sha256=spec.sha256,
        success_predicate=dict(spec.goal),
        development_seeds=dev,
        heldout_seeds=held,
        perturbations={"panel_xy_m": 0.004},
        min_success_lower_bound=min_success_lower_bound,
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


def _record(registry: CapabilityRegistry, evaluator, certificate, program) -> None:
    """Write the intent and result rows certify() writes, in the registry's ledger."""

    registry.root.mkdir(parents=True, exist_ok=True)
    base = {
        "capability_id": evaluator.capability_id,
        "spec_sha256": evaluator.spec_sha256,
        "evaluation_key": sha256_of({"evaluator": evaluator.sha256, "program": program.sha256}),
        "evaluator_sha256": evaluator.sha256,
        "program_sha256": program.sha256,
        "backend_id": program.backend_id,
        "heldout_seeds": list(evaluator.heldout_seeds),
    }
    append_row(registry.ledger_path, {**base, "kind": "intent", "started_at": certificate.issued_at})
    append_row(
        registry.ledger_path,
        {**base, "kind": "result", "certificate_sha256": certificate.sha256, "successes": certificate.successes,
         "trials": len(certificate.trials), "issued_at": certificate.issued_at},
    )


def _certified(
    registry: CapabilityRegistry,
    spec: CapabilitySpec,
    successes: int | None = None,
    trials: int = 20,
    min_success_lower_bound: float = 0.8,
):
    """A chain whose certification the registry's ledger records, on held-out
    seeds never consumed for the capability (every trial succeeds unless
    ``successes`` says otherwise)."""

    successes = trials if successes is None else successes

    used = {
        int(seed) for row in read_rows(registry.ledger_path)
        if row.get("capability_id") == spec.capability_id for seed in row.get("heldout_seeds") or ()
    }
    start = 10100
    while used & set(range(start, start + trials)):
        start += 10_000
    evaluator, certificate, program = _chain(
        spec, successes, trials, heldout_start=start, min_success_lower_bound=min_success_lower_bound
    )
    _record(registry, evaluator, certificate, program)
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


def test_evaluator_rejects_repeated_seeds():
    spec = _spec()
    evaluator, _, _ = _chain(spec)
    with pytest.raises(ValueError, match="held-out seeds must be unique"):
        replace(evaluator, heldout_seeds=(101000,) * 6)
    with pytest.raises(ValueError, match="development seeds must be unique"):
        replace(evaluator, development_seeds=(100, 100, 101))
    with pytest.raises(ValueError, match="unique"):
        EvaluatorManifest.from_json({**evaluator.to_json(), "heldout_seeds": [10100, 10101, 10100]})


def test_registry_publish_resolve_revoke(tmp_path):
    registry = CapabilityRegistry(tmp_path)
    spec = _spec()
    evaluator, certificate, program = _certified(registry, spec)
    publication = registry.publish(spec, evaluator, certificate, program)
    assert publication.version == "1.0.0"
    assert publication.tool_name == "panel_lamp_b_turn_on_v1"
    entry = registry.resolve(spec.capability_id)
    assert entry.certificate.passed and entry.program == program
    # Same spec, new certificate (on fresh held-out seeds) -> minor bump; changed spec -> major bump.
    ev1b, cert1b, prog1b = _certified(registry, spec)
    assert ev1b.heldout_seeds[0] == 20100
    assert registry.publish(spec, ev1b, cert1b, prog1b).version == "1.1.0"
    spec2 = _spec(description="Make lamp B read on, verified twice.")
    ev2, cert2, prog2 = _certified(registry, spec2)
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
    # One held-out seed counted many times does not make a certificate.
    repeated = replace(
        certificate,
        trials=(TrialResult(seed=evaluator.heldout_seeds[0], success=True, duration_s=1.0),) * len(evaluator.heldout_seeds),
    )
    with pytest.raises(RegistryError, match="exactly once"):
        registry.publish(spec, evaluator, repeated, program)


def test_registry_publishes_only_certifications_its_own_ledger_records(tmp_path):
    registry = CapabilityRegistry(tmp_path / "registry")
    spec = _spec()
    evaluator, certificate, program = _chain(spec)
    with pytest.raises(RegistryError, match="not recorded"):  # no ledger row at all
        registry.publish(spec, evaluator, certificate, program)
    _record(CapabilityRegistry(tmp_path / "elsewhere"), evaluator, certificate, program)
    with pytest.raises(RegistryError, match="not recorded"):  # recorded in another ledger only
        registry.publish(spec, evaluator, certificate, program)
    # A first certification consumes 10100..10119 here; a second one on the same
    # seeds (rows appended afterwards) cannot be published, though recorded.
    first = _certified(registry, spec, successes=10)
    assert first[0].heldout_seeds[0] == 10100
    second = _chain(replace(spec), heldout_start=10100)
    second = (replace(second[0], evaluator_id="renamed_eval"), *second[1:])
    second_cert = replace(second[1], evaluator_sha256=second[0].sha256)
    _record(registry, second[0], second_cert, second[2])
    with pytest.raises(RegistryError, match="consumed by an earlier certification"):
        registry.publish(spec, second[0], second_cert, second[2])
    assert registry.versions(spec.capability_id) == []


def test_registry_refuses_physical_tier_specs(tmp_path):
    """A simulation certificate never backs a physical-tier publication."""

    registry = CapabilityRegistry(tmp_path)
    spec = _spec(required_tier=AuthorityTier.PHYSICAL)
    with pytest.raises(RegistryError) as refused:
        registry.publish(spec, *_certified(registry, spec))
    assert str(refused.value) == PHYSICAL_REFUSAL
    assert registry.versions(spec.capability_id) == []


def test_registry_refuses_a_weaker_bar_within_a_major(tmp_path):
    registry = CapabilityRegistry(tmp_path)
    spec = _spec()
    assert registry.bar_problem(spec, 1, 0.1) is None  # nothing published yet
    assert registry.publish(spec, *_certified(registry, spec)).version == "1.0.0"
    # The same bar re-certifies: a minor bump.
    assert registry.publish(spec, *_certified(registry, spec)).version == "1.1.0"
    # Fewer held-out trials, a lower minimum bound, or both, cannot replace it,
    # though each of these certificates passed its own (weaker) bar.
    for trials, bound, why in (
        (19, 0.8, "19 held-out trials < 20"),
        (20, 0.6, "minimum Wilson lower bound 0.600 < 0.800"),
        (10, 0.7, "10 held-out trials < 20; minimum Wilson lower bound 0.700 < 0.800"),
    ):
        chain = _certified(registry, spec, trials=trials, min_success_lower_bound=bound)
        assert chain[1].passed
        with pytest.raises(RegistryError, match="weaker certification bar") as refused:
            registry.publish(spec, *chain)
        assert why in str(refused.value)
        with pytest.raises(RegistryError, match="weaker"):
            registry.publish(spec, *chain, version="1.7.0")  # an explicit version in the major too
    assert registry.versions(spec.capability_id) == ["1.0.0", "1.1.0"]
    assert registry.resolve(spec.capability_id).publication.version == "1.1.0"
    # A higher bar publishes, and then becomes the bar.
    higher = _certified(registry, spec, trials=30, min_success_lower_bound=0.85)
    assert registry.publish(spec, *higher).version == "1.2.0"
    assert "30 held-out trials" in registry.bar_problem(spec, 20, 0.8)
    # Revoked versions do not count: the latest active one (1.1.0) sets the bar.
    registry.revoke(spec.capability_id, "1.2.0")
    assert registry.publish(spec, *_certified(registry, spec)).version == "1.3.0"
    # A changed spec starts a new major (a new tool name), with its own bar.
    spec2 = _spec(description="Make lamp B read on, a new contract.")
    lower = _certified(registry, spec2, trials=10, min_success_lower_bound=0.7)
    assert registry.publish(spec2, *lower).version == "2.0.0"


def test_registry_refuses_tool_name_collisions(tmp_path):
    registry = CapabilityRegistry(tmp_path)
    first = _spec(capability_id="panel.lamp_b_turn_on")
    assert registry.publish(first, *_certified(registry, first)).tool_name == "panel_lamp_b_turn_on_v1"
    second = _spec()  # panel.lamp_b.turn_on: the same tool name
    with pytest.raises(RegistryError, match="share its tool name"):
        registry.publish(second, *_certified(registry, second))
    assert registry.capability_ids() == ["panel.lamp_b_turn_on"]
    assert registry.tool_name_collision("panel_lamp.b_turn_on") is not None
    assert registry.tool_name_collision("panel.lamp_b_turn_on") is None  # its own id
    assert registry.publish(first, *_certified(registry, first)).version == "1.1.0"


def test_registry_detects_tampering_on_load(tmp_path):
    registry = CapabilityRegistry(tmp_path)
    spec = _spec()
    evaluator, certificate, program = _certified(registry, spec)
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
