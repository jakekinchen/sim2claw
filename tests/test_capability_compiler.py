"""Capability compiler, evaluator and executor (simulation only)."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import pytest

from sim2claw.capability.backends import (
    AGENT_BUILTINS,
    AgentProgramBackend,
    AgentProgramError,
    ClassicalBackend,
    GoalResolutionError,
    LearnedPolicyBackend,
    RLBackend,
    RunResult,
    backend_for_program,
    default_ladder,
    resolve_goal,
    synthesize_agent_source,
    validate_agent_source,
)
from sim2claw.capability.compiler import CapabilityCompiler, execute_once, make_executor
from sim2claw.capability.evaluator import (
    DEFAULT_PERTURBATIONS,
    CertificationRefused,
    HELDOUT_SEED_FLOOR,
    certify,
    evaluation_key,
    evaluator_code_identity,
    freeze_evaluator,
    goal_satisfied,
    read_ledger,
    run_isolated,
    run_trial,
    run_trials,
    trial_worker,
    trial_workers_for,
)
from sim2claw.capability.functional import ALL_CHANNELS, press_action, slide_action
from sim2claw.capability.gateway import CapabilityGatewayService, GatewayPolicy
from sim2claw.capability.gateway.mcp_stdio import serve
from sim2claw.capability.lab import CAPABILITY_LAB_ID, LAMPS, CapabilityLab
from sim2claw.capability.planning import ArmKinematics, MujocoPlanner
from sim2claw.capability.registry import CapabilityRegistry, RegistryError
from sim2claw.capability.sim_device import SimArmDevice
from sim2claw.capability.spec import (
    PROOF_CLASS_SIMULATION,
    ActionPrimitive,
    CapabilitySpec,
    ElementModel,
    FunctionalEffect,
    FunctionalModel,
    InterfaceCandidate,
    wilson_lower_bound,
)

FIXED_TIME = "2026-12-02T00:00:00Z"
SMALL = {"development": 2, "heldout": 6, "min_success_lower_bound": 0.5}


def _effect(channel: str, kind: str, confidence: float = 1.0, trials: int = 3) -> FunctionalEffect:
    return FunctionalEffect(channel, kind, confidence, trials)


def _spec(capability_id: str, channel: str, value: bool | None = None, **extra) -> CapabilitySpec:
    goal = (
        {"kind": "observable_pulse", "channel": channel}
        if value is None
        else {"kind": "observable_equals", "channel": channel, "value": value}
    )
    return CapabilitySpec(
        capability_id=capability_id,
        title=capability_id,
        description=f"Simulation capability {capability_id}.",
        goal=goal,
        workcell_id=CAPABILITY_LAB_ID,
        **extra,
    )


def lab_model(*, overrides: dict[str, tuple[FunctionalEffect, ...]] | None = None) -> FunctionalModel:
    """The functional model discovery finds for the lab, built directly from the
    nominal lab's candidates (task 6 verified discovery recovers exactly this)."""

    lab = CapabilityLab()
    candidates = {c.element_id: c for c in lab.interface_candidates()}
    long_axis = np.asarray(lab.tangent_axes()[0])
    effects = {
        "element_1": (_effect("lamp_a", "momentary"),),
        "element_2": (_effect("lamp_b", "toggle"),),
        "element_3": (_effect(ALL_CHANNELS, "none"),),
        "element_4+": (_effect("lamp_c", "set", trials=2),),
        "element_4-": (_effect("lamp_c", "reset", trials=2),),
    }
    effects.update(overrides or {})
    elements = [
        ElementModel(candidates[e], press_action(candidates[e]), effects[e])
        for e in ("element_1", "element_2", "element_3")
    ]
    elements += [
        ElementModel(candidates["element_4"], slide_action(candidates["element_4"], sign * long_axis), effects[key])
        for sign, key in ((1, "element_4+"), (-1, "element_4-"))
    ]
    return FunctionalModel(
        model_id="functional_test_lab",
        workcell_id=CAPABILITY_LAB_ID,
        observable_channels=LAMPS,
        elements=tuple(elements),
        created_at=FIXED_TIME,
    )


def _toy_model(*entries: tuple[str, str, str, float]) -> FunctionalModel:
    """Elements ``(element_id, channel, effect kind, confidence)`` on a flat panel."""

    elements = []
    for index, (element_id, channel, kind, confidence) in enumerate(entries):
        candidate = InterfaceCandidate(element_id, (0.1 * index, 0.8, 0.8), (0.0, 0.0, 1.0), 0.009)
        elements.append(
            ElementModel(
                candidate,
                ActionPrimitive("press", (0.0, 0.0, -1.0), depth_m=0.0036),
                (_effect(channel, kind, confidence),),
            )
        )
    return FunctionalModel("toy", CAPABILITY_LAB_ID, ("lamp_x", "lamp_y"), tuple(elements), created_at=FIXED_TIME)


# ------------------------------------------------------------------ resolve_goal


def test_resolve_goal_true_prefers_set_then_toggle():
    model = _toy_model(("t", "lamp_x", "toggle", 1.0), ("s", "lamp_x", "set", 1.0))
    actuate, verify = resolve_goal({"kind": "observable_equals", "channel": "lamp_x", "value": True}, model)
    assert actuate["op"] == "actuate" and actuate["element_id"] == "s" and actuate["when"] is None
    assert actuate["effect"]["kind"] == "set"
    assert actuate["action"]["kind"] == "press" and actuate["candidate"]["element_id"] == "s"
    assert verify == {"op": "verify", "kind": "observable_equals", "channel": "lamp_x", "equals": True}
    json.dumps([actuate, verify])

    toggle_only = _toy_model(("t", "lamp_x", "toggle", 1.0))
    actuate, _ = resolve_goal({"kind": "observable_equals", "channel": "lamp_x", "value": True}, toggle_only)
    assert actuate["element_id"] == "t" and actuate["when"] == {"channel": "lamp_x", "equals": False}


def test_resolve_goal_false_prefers_reset_then_toggle():
    model = _toy_model(("t", "lamp_x", "toggle", 1.0), ("r", "lamp_x", "reset", 1.0))
    actuate, verify = resolve_goal({"kind": "observable_equals", "channel": "lamp_x", "value": False}, model)
    assert actuate["element_id"] == "r" and actuate["when"] is None
    assert verify["equals"] is False
    actuate, _ = resolve_goal(
        {"kind": "observable_equals", "channel": "lamp_x", "value": False},
        _toy_model(("t", "lamp_x", "toggle", 1.0)),
    )
    assert actuate["element_id"] == "t" and actuate["when"] == {"channel": "lamp_x", "equals": True}
    with pytest.raises(GoalResolutionError, match="read false"):
        resolve_goal(
            {"kind": "observable_equals", "channel": "lamp_x", "value": False},
            _toy_model(("s", "lamp_x", "set", 1.0)),
        )


def test_resolve_goal_momentary_cannot_hold_a_state_and_none_does_nothing():
    momentary = _toy_model(("m", "lamp_x", "momentary", 1.0))
    with pytest.raises(GoalResolutionError, match="momentary effects cannot hold a state"):
        resolve_goal({"kind": "observable_equals", "channel": "lamp_x", "value": True}, momentary)
    decoy = _toy_model(("d", ALL_CHANNELS, "none", 1.0))
    for goal in (
        {"kind": "observable_equals", "channel": "lamp_x", "value": True},
        {"kind": "observable_equals", "channel": "lamp_x", "value": False},
        {"kind": "observable_pulse", "channel": "lamp_x"},
    ):
        with pytest.raises(GoalResolutionError, match="no element is known"):
            resolve_goal(goal, decoy)


def test_resolve_goal_pulse_prefers_momentary_then_toggle_then_set():
    pulse = {"kind": "observable_pulse", "channel": "lamp_x"}
    full = _toy_model(("s", "lamp_x", "set", 1.0), ("t", "lamp_x", "toggle", 1.0), ("m", "lamp_x", "momentary", 1.0))
    actuate, verify = resolve_goal(pulse, full)
    assert actuate["element_id"] == "m" and actuate["when"] is None
    assert verify == {"op": "verify", "kind": "observable_pulse", "channel": "lamp_x", "equals": True}
    actuate, _ = resolve_goal(pulse, _toy_model(("s", "lamp_x", "set", 1.0), ("t", "lamp_x", "toggle", 1.0)))
    assert actuate["element_id"] == "t" and actuate["when"] == {"channel": "lamp_x", "equals": False}
    actuate, _ = resolve_goal(pulse, _toy_model(("s", "lamp_x", "set", 1.0)))
    assert actuate["element_id"] == "s" and actuate["when"] is None


def test_resolve_goal_ranks_by_confidence_and_rejects_bad_goals():
    model = _toy_model(("weak", "lamp_x", "set", 0.6), ("strong", "lamp_x", "set", 1.0))
    actuate, _ = resolve_goal({"kind": "observable_equals", "channel": "lamp_x", "value": True}, model)
    assert actuate["element_id"] == "strong"
    with pytest.raises(GoalResolutionError, match="not an observable channel"):
        resolve_goal({"kind": "observable_equals", "channel": "lamp_z", "value": True}, model)
    with pytest.raises(GoalResolutionError, match="unsupported goal kind"):
        resolve_goal({"kind": "observable_hold", "channel": "lamp_x"}, model)
    with pytest.raises(GoalResolutionError, match="boolean"):
        resolve_goal({"kind": "observable_equals", "channel": "lamp_x", "value": 1}, model)


def test_resolve_goal_on_the_lab_model():
    model = lab_model()
    long_axis = np.asarray(CapabilityLab().tangent_axes()[0])
    on_b, _ = resolve_goal({"kind": "observable_equals", "channel": "lamp_b", "value": True}, model)
    assert (on_b["element_id"], on_b["action"]["kind"]) == ("element_2", "press")
    assert on_b["when"] == {"channel": "lamp_b", "equals": False}
    off_c, _ = resolve_goal({"kind": "observable_equals", "channel": "lamp_c", "value": False}, model)
    assert (off_c["element_id"], off_c["action"]["kind"], off_c["when"]) == ("element_4", "slide", None)
    assert np.asarray(off_c["action"]["direction"]) @ long_axis < -0.99
    pulse_a, _ = resolve_goal({"kind": "observable_pulse", "channel": "lamp_a"}, model)
    assert pulse_a["element_id"] == "element_1"
    with pytest.raises(GoalResolutionError, match="momentary"):
        resolve_goal({"kind": "observable_equals", "channel": "lamp_a", "value": True}, model)


# ------------------------------------------------------------------ backends


def test_classical_program_body_and_placeholder_rungs():
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    model = lab_model()
    program, reason = ClassicalBackend("mujoco").try_build(spec, model)
    assert program is not None and program.backend_id == "classical"
    assert program.body["planner"] == "mujoco_rrtconnect_v1"
    assert [s["op"] for s in program.body["steps"]] == ["actuate", "verify"]
    assert [stage["name"] for stage in program.body["constraints"][0]] == ["approach", "contact", "retract"]
    assert program.body["functional_model_sha256"] == model.sha256
    assert "toggle effect of element_2" in reason
    json.dumps(program.to_json())
    assert ClassicalBackend("mujoco").build(spec, model) == program

    for backend in (LearnedPolicyBackend(), RLBackend()):
        ok, why = backend.available()
        assert not ok and "no" in why and "checkpoint is configured" in why
        assert backend.build(spec, model) is None
    ok, why = LearnedPolicyBackend("/nonexistent/policy.ckpt").available()
    assert not ok and "does not exist" in why
    assert [b.name for b in default_ladder()] == [
        "classical[mujoco]", "classical[moveit]", "agent_program", "learned_policy", "rl_policy"
    ]


REJECTED_SOURCES = {
    "import os\n\ndef run(api):\n    return os.getcwd()\n": "may not import",
    "from os import path\n\ndef run(api):\n    return path\n": "may not import",
    "def run(api):\n    return __import__('os')\n": "may not use the name",
    "def run(api):\n    return api._session\n": "may not access ._session",
    "def run(api):\n    gen = (x for x in [1])\n    return gen.gi_frame\n": "may not access .gi_frame",
    "def run(api):\n    return api.observe.__self__\n": "may not access .__self__",
    "def run(api):\n    return {}['__builtins__']\n": "containing '__'",
    "class Thing:\n    pass\n\ndef run(api):\n    return Thing\n": "ClassDef",
    "def main(api):\n    return 1\n": "must define run",
    # Review probes: match patterns read dunders by keyword, str.format reads
    # attributes by field name, exception bindings and keywords are names too.
    "def run(api):\n    try:\n        api.wait(9)\n    except ValueError as e:\n        match e:\n"
    "            case ValueError(args=a):\n                return a\n": "may not use Match",
    "def run(api):\n    return ('{0.' + '_session}').format(api)\n": "may not access .format",
    "def run(api):\n    return '{x}'.format_map({'x': 1})\n": "may not access .format_map",
    "def run(api):\n    try:\n        api.wait(9)\n    except ValueError as _e:\n        return 1\n": "may not bind '_e'",
    "def run(api):\n    try:\n        api.wait(9)\n    except:\n        return 1\n": "bare except",
    "def run(api):\n    return dict(_hidden=1)\n": "may not pass '_hidden'",
    "def run(api):\n    with api:\n        pass\n": "may not use With",
    "def run(api):\n    yield api\n": "may not use Yield",
    "type Alias = int\n\ndef run(api):\n    return 1\n": "may not use TypeAlias",
    "def run(api):\n    global x\n    return 1\n": "may not use Global",
}


@pytest.mark.parametrize("source", sorted(REJECTED_SOURCES))
def test_agent_program_backend_rejects_imports_and_escapes(source):
    with pytest.raises(AgentProgramError, match=REJECTED_SOURCES[source].replace(".", r"\.")):
        validate_agent_source(source)
    program, reason = AgentProgramBackend(source).try_build(_spec("panel.lamp_b.turn_on", "lamp_b", True), lab_model())
    assert program is None and reason.startswith("program rejected:")


def test_agent_builtins_are_an_allow_list():
    for name in ("__import__", "open", "eval", "exec", "compile", "getattr", "setattr", "print", "globals", "type"):
        assert name not in AGENT_BUILTINS


def _rig(seed: int | None = None, perturbations=None):
    lab = CapabilityLab()
    lab.reset(seed, perturbations)
    return (
        SimArmDevice(lab),
        MujocoPlanner(lab.model, arms=(lab.arm,), seed=0),
        ArmKinematics(lab.model, lab.arm),
        lab,
    )


def _agent_run(source: str) -> RunResult:
    backend = AgentProgramBackend(source)
    program, reason = backend.try_build(_spec("panel.lamp_b.turn_on", "lamp_b", True), lab_model())
    assert program is not None, reason
    device, planner, kinematics, lab = _rig()
    return backend.run(program, device, planner, kinematics, lab)


def test_agent_program_runs_a_trivial_program():
    result = _agent_run(
        "def run(api):\n"
        "    api.wait(0.05)\n"
        "    lamps = api.observe()\n"
        "    return ','.join(sorted(name for name in lamps if not lamps[name]))\n"
    )
    assert result.success, result.message
    assert result.message == "program returned: lamp_a,lamp_b,lamp_c"
    assert result.disallowed_contacts == ()
    assert result.observations_after["lamp_b"] is False
    assert result.observations_after["joint_state"]["name"][0] == "left_shoulder_pan"
    json.dumps(result.to_json())


def test_agent_program_failures_are_recorded_not_raised():
    for source, expected in (
        ("def run(api):\n    return open('/etc/hosts')\n", "NameError"),
        ("def run(api):\n    return eval('1')\n", "NameError"),
        ("def run(api):\n    api.wait(6)\n", "0 to 5 seconds"),
        ("def run(api):\n    api.actuate('element_9', 'press')\n    raise RuntimeError('missing')\n", "missing"),
        ("def run(api):\n    for i in range(3):\n        api.wait(4.5)\n", "budget"),
        # The budget cannot be caught and swallowed by the program.
        ("def run(api):\n    try:\n        for i in range(3):\n            api.wait(4.5)\n"
         "    except (RuntimeError, ValueError):\n        return 'swallowed'\n", "budget"),
    ):
        result = _agent_run(source)
        assert not result.success and expected in result.message, (source, result.message)


def test_synthesized_agent_program_is_a_reviewed_template():
    source = synthesize_agent_source(_spec("panel.lamp_b.turn_on", "lamp_b", True), lab_model())
    validate_agent_source(source)
    assert "ACTUATIONS = [('element_2', 'press', None)]" in source and "MAX_ATTEMPTS = 3" in source
    program, reason = AgentProgramBackend().try_build(_spec("panel.lamp_b.turn_on", "lamp_b", True), lab_model())
    assert program.body["origin"] == "template:retry_until_goal_v1" and program.body["source"] == source
    with pytest.raises(GoalResolutionError):
        synthesize_agent_source(_spec("panel.lamp_a.turn_on", "lamp_a", True), lab_model())
    # Identifiers enter the source only as literals: a hostile model id cannot inject code.
    hostile = replace(lab_model(), model_id='x"""\nimport os\n"""')
    source = synthesize_agent_source(_spec("panel.lamp_b.turn_on", "lamp_b", True), hostile)
    validate_agent_source(source)
    assert "FUNCTIONAL_MODEL = " + repr(hostile.model_id) in source.splitlines()


# ------------------------------------------------------------------ evaluator


def test_freeze_evaluator_defaults():
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    manifest = freeze_evaluator(spec)
    assert dict(manifest.perturbations) == {
        "panel_xy_m": 0.004, "start_joint_rad": 0.05, "initial_lamp_state_random": 1.0
    }
    assert dict(DEFAULT_PERTURBATIONS) == dict(manifest.perturbations)
    assert manifest.development_seeds == tuple(range(1000, 1005))
    assert manifest.heldout_seeds == tuple(range(11000, 11020))
    assert manifest.min_success_lower_bound == 0.8 and manifest.max_disallowed_contacts == 0
    assert manifest.spec_sha256 == spec.sha256 and manifest.success_predicate == dict(spec.goal)
    assert manifest.evaluator_id == "panel_lamp_b_turn_on_eval_v1"
    names = set(manifest.code_identity)
    for module in ("spec", "lab", "sim_device", "primitives", "constraints", "evaluator", "backends", "compiler"):
        assert f"sim2claw.capability.{module}" in names
    assert "sim2claw.capability.planning.mujoco_planner" in names
    assert manifest.code_identity == evaluator_code_identity()
    with pytest.raises(ValueError, match="unknown perturbation"):
        freeze_evaluator(spec, perturbations={"gravity": 1.0})
    with pytest.raises(ValueError, match="cannot evaluate"):
        freeze_evaluator(replace(spec, goal={"kind": "observable_hold", "channel": "lamp_b"}))
    later = freeze_evaluator(spec, heldout_block=2)
    assert later.heldout_seeds == tuple(range(31000, 31020)) and later.development_seeds == manifest.development_seeds
    with pytest.raises(ValueError, match="development seeds"):
        freeze_evaluator(spec, base_seed=9999, development=5)


def _run_result(after: dict, seen: dict | None = None) -> RunResult:
    return RunResult(True, "ok", {}, after, seen or {})


def test_goal_satisfied():
    equals_on = {"kind": "observable_equals", "channel": "lamp_b", "value": True}
    assert goal_satisfied(equals_on, _run_result({"lamp_b": True}))
    assert not goal_satisfied(equals_on, _run_result({"lamp_b": False}))
    assert not goal_satisfied(equals_on, _run_result({}))
    equals_off = {"kind": "observable_equals", "channel": "lamp_c", "value": False}
    assert goal_satisfied(equals_off, _run_result({"lamp_c": False}))
    assert not goal_satisfied(equals_off, _run_result({}))
    pulse = {"kind": "observable_pulse", "channel": "lamp_a"}
    assert goal_satisfied(pulse, _run_result({"lamp_a": False}, {"lamp_a": True}))
    assert goal_satisfied(pulse, _run_result({"lamp_a": True}))
    assert not goal_satisfied(pulse, _run_result({"lamp_a": False}, {"lamp_a": False}))
    with pytest.raises(ValueError):
        goal_satisfied({"kind": "nope", "channel": "lamp_a"}, _run_result({}))


def test_heldout_seeds_are_reserved_for_certify(tmp_path):
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    manifest = freeze_evaluator(spec, **SMALL)
    program = ClassicalBackend().build(spec, lab_model())
    with pytest.raises(ValueError, match="held-out"):
        run_trials(manifest, program, [manifest.development_seeds[0], manifest.heldout_seeds[0]], workers=1)
    with pytest.raises(ValueError, match="held-out"):
        run_trial(manifest, program, manifest.heldout_seeds[-1])
    with pytest.raises(ValueError, match="held-out"):  # the whole held-out seed space
        run_trials(manifest, program, [HELDOUT_SEED_FLOOR + 123], workers=1)
    # Refusals happen before any trial and leave the ledger untouched.
    ledger = tmp_path / "ledger.jsonl"
    stale = replace(manifest, code_identity={**manifest.code_identity, "sim2claw.capability.lab": "0" * 64})
    with pytest.raises(CertificationRefused, match="code changed"):
        certify(stale, program, ledger_path=ledger, workers=1)
    with pytest.raises(CertificationRefused, match="no code identity"):
        certify(replace(manifest, code_identity={}), program, ledger_path=ledger, workers=1)
    with pytest.raises(CertificationRefused, match="program is for"):
        certify(manifest, replace(program, capability_id="panel.lamp_c.turn_off"), ledger_path=ledger, workers=1)
    assert read_ledger(ledger) == []


def test_development_trial_runs_in_process_and_judges_the_goal():
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    manifest = freeze_evaluator(spec, **SMALL)
    program = ClassicalBackend().build(spec, lab_model())
    trial = run_trial(manifest, program, manifest.development_seeds[0])
    assert trial.success, trial.failure_reason
    assert trial.measurements["after"]["lamp_b"] is True
    assert trial.measurements["proof_class"] == PROOF_CLASS_SIMULATION
    # The same program judged against the opposite goal fails on the predicate.
    wrong = replace(manifest, success_predicate={"kind": "observable_equals", "channel": "lamp_b", "value": False})
    trial = run_trial(wrong, program, manifest.development_seeds[0])
    assert not trial.success and trial.failure_reason.startswith("goal not satisfied")


# ------------------------------------------------------------------ full compile


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    root = tmp_path_factory.mktemp("compile")
    registry = CapabilityRegistry(root / "registry")
    compiler = CapabilityCompiler(registry, workers=4, reports_root=root / "reports")
    model = lab_model()
    reports = {}
    started = time.perf_counter()
    for spec in (
        _spec("panel.lamp_b.turn_on", "lamp_b", True),
        _spec("panel.lamp_c.turn_off", "lamp_c", False),
    ):
        evaluator = freeze_evaluator(spec, **SMALL)
        reports[spec.capability_id] = (spec, evaluator, compiler.compile(spec, model, evaluator=evaluator))
    wall = time.perf_counter() - started
    print(f"\ncompiled 2 capabilities in {wall:.1f} s")
    for capability_id, (_, _, report) in reports.items():
        cert = report.certificate
        rung = next(a for a in report.attempts if "publication" in a)
        dev = rung["development"]
        print(
            f"  {capability_id}: {report.status} via {rung['backend']}, dev "
            f"{dev['successes']}/{dev['trials']}, held-out {cert.successes}/{len(cert.trials)}, "
            f"Wilson LB {cert.success_lower_bound:.3f}, compile wall {report.wall_time_s:.1f} s"
        )
    return {"root": root, "registry": registry, "compiler": compiler, "model": model, "reports": reports}


def test_compile_publishes_certified_versions(compiled):
    registry = compiled["registry"]
    for capability_id, (spec, evaluator, report) in compiled["reports"].items():
        assert report.published, report.to_json()["attempts"]
        assert report.status == "published" and report.proof_class == PROOF_CLASS_SIMULATION
        assert report.evaluator == evaluator
        # Classical MuJoCo certified, so the ladder stopped at its first rung;
        # every rung is still listed with its availability and outcome.
        by_name = {a["backend"]: a for a in report.attempts}
        assert list(by_name) == ["classical[mujoco]", "classical[moveit]", "agent_program", "learned_policy", "rl_policy"]
        assert by_name["agent_program"]["outcome"] == "not tried: the ladder stopped at classical[mujoco] (published)"
        assert by_name["agent_program"]["build"]["built"] and "development" not in by_name["agent_program"]
        assert by_name["rl_policy"]["outcome"].startswith("unavailable")
        assert report.heldout_block["supplied"] is True
        attempt = report.attempts[0]
        assert attempt["available"] and attempt["build"]["built"]
        assert attempt["development"]["seeds"] == list(evaluator.development_seeds)
        assert attempt["development"]["successes"] == 2
        assert attempt["outcome"] == f"published {capability_id} 1.0.0 as {capability_id.replace('.', '_')}_v1"
        cert = report.certificate
        assert cert.passed and cert.backend_id == "classical"
        assert [t.seed for t in cert.trials] == list(evaluator.heldout_seeds)
        assert cert.successes == 6 and cert.success_lower_bound == pytest.approx(wilson_lower_bound(6, 6))
        assert cert.success_lower_bound >= 0.5
        assert all(t.disallowed_contacts == 0 for t in cert.trials)

        entry = registry.resolve(capability_id)
        assert entry.publication == report.publication and entry.publication.version == "1.0.0"
        assert entry.certificate.sha256 == cert.sha256 and entry.program == report.program
        assert entry.evaluator.sha256 == evaluator.sha256 and entry.spec == spec

        written = json.loads(open(report.report_path).read())
        assert written["status"] == "published" and written["certificate"]["successes"] == 6
        # Held-out outcomes appear as counts and categories only, never per seed.
        assert set(written["certificate"]) >= {"successes", "trials", "failure_categories", "passed"}
        assert "seeds" not in written["certificate"] and "failures" not in written["certificate"]
        assert "seeds" not in written["attempts"][0]["certificate"]
        assert written["publication"]["tool_name"] == report.publication.tool_name
        assert written["attempts"][0]["build"]["program"]["body"]["planner"] == "mujoco_rrtconnect_v1"
    # lamp_b's initial state is randomized, so its toggle step is conditional and
    # sometimes skipped; lamp_c's reset slide always runs.
    off_c = compiled["reports"]["panel.lamp_c.turn_off"][2].certificate
    assert all(t.measurements["actuations"] == 1 for t in off_c.trials)


def test_certification_ledger_refuses_a_repeat(compiled):
    compiler = compiled["compiler"]
    ledger = compiler.ledger_path
    rows = read_ledger(ledger)
    assert [row["kind"] for row in rows] == ["intent", "result", "intent", "result"]
    results = [row for row in rows if row["kind"] == "result"]
    assert {"evaluator_sha256", "program_sha256", "successes", "trials", "issued_at"} <= set(results[0])
    assert rows[0]["evaluation_key"] == rows[1]["evaluation_key"] and rows[0]["heldout_seeds"] == list(range(11000, 11006))
    spec, evaluator, report = compiled["reports"]["panel.lamp_b.turn_on"]
    with pytest.raises(CertificationRefused, match="already consumed"):
        certify(evaluator, report.program, ledger_path=ledger, workers=1)
    # Recompiling with the same (consumed) evaluator is refused before anything runs.
    with pytest.raises(CertificationRefused, match="supplied evaluator cannot certify"):
        compiler.compile(spec, compiled["model"], evaluator=evaluator)
    assert len(read_ledger(ledger)) == 4
    assert compiled["registry"].versions("panel.lamp_b.turn_on") == ["1.0.0"]


def test_compile_refuses_a_physical_tier_spec_before_anything_runs(tmp_path):
    from sim2claw.capability.spec import PHYSICAL_REFUSAL, PhysicalTierRefused
    from sim2claw.capability.types import AuthorityTier

    registry = CapabilityRegistry(tmp_path / "registry")
    compiler = CapabilityCompiler(registry, workers=1, reports_root=tmp_path / "reports")
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True, required_tier=AuthorityTier.PHYSICAL)
    with pytest.raises(PhysicalTierRefused) as refused:
        compiler.compile(spec, lab_model())
    assert str(refused.value) == PHYSICAL_REFUSAL
    assert not (tmp_path / "reports").exists() and not registry.ledger_path.exists()


def test_compile_matches_or_raises_the_published_bar_and_refuses_a_weaker_one(tmp_path):
    """Within a major, the same bar re-certifies (minor bump) and a weaker bar
    is refused before any held-out seed is consumed."""

    from test_capability_foundation import _certified

    registry = CapabilityRegistry(tmp_path / "registry")
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    # 1.0.0 certified at the SMALL bar (6 held-out trials, lower bound >= 0.5).
    registry.publish(spec, *_certified(registry, spec, trials=6, min_success_lower_bound=0.5))
    rows = len(read_ledger(registry.ledger_path))
    weaker = CapabilityCompiler(
        registry, workers=1, reports_root=tmp_path / "reports",
        evaluator_options={**SMALL, "heldout": 4},
    )
    with pytest.raises(ValueError, match="weaker certification bar"):
        weaker.compile(spec, lab_model())
    lower = CapabilityCompiler(
        registry, workers=1, reports_root=tmp_path / "reports",
        evaluator_options={**SMALL, "min_success_lower_bound": 0.4},
    )
    with pytest.raises(ValueError, match="minimum Wilson lower bound 0.400 < 0.500"):
        lower.compile(spec, lab_model(), evaluator=freeze_evaluator(spec, **{**SMALL, "min_success_lower_bound": 0.4}))
    assert len(read_ledger(registry.ledger_path)) == rows and not (tmp_path / "reports").exists()
    same = CapabilityCompiler(registry, workers=4, reports_root=tmp_path / "reports", evaluator_options=SMALL)
    report = same.compile(spec, lab_model())
    assert report.published, report.to_json()["attempts"]
    assert report.publication.version == "1.1.0"


def test_unknown_channel_fails_with_every_backend_reason(tmp_path):
    registry = CapabilityRegistry(tmp_path / "registry")
    compiler = CapabilityCompiler(registry, workers=1, reports_root=tmp_path / "reports")
    report = compiler.compile(_spec("panel.lamp_z.turn_on", "lamp_z", True), lab_model())
    assert report.status == "failed" and report.publication is None and report.certificate is None
    by_name = {a["backend"]: a for a in report.attempts}
    assert list(by_name) == ["classical[mujoco]", "classical[moveit]", "agent_program", "learned_policy", "rl_policy"]
    for attempt in report.attempts:
        assert attempt["outcome"] and "development" not in attempt and "certificate" not in attempt
    assert "not an observable channel" in by_name["classical[mujoco]"]["outcome"]
    assert "not an observable channel" in by_name["agent_program"]["outcome"]
    moveit = by_name["classical[moveit]"]
    assert moveit["outcome"].startswith("unavailable") or "not an observable channel" in moveit["outcome"]
    assert by_name["learned_policy"]["outcome"].startswith("unavailable: no learned-policy")
    assert by_name["rl_policy"]["outcome"].startswith("unavailable: no reinforcement-learning")
    assert json.loads(open(report.report_path).read())["status"] == "failed"
    assert registry.capability_ids() == [] and read_ledger(compiler.ledger_path) == []


HAND_WRITTEN = (
    "def run(api):\n"
    "    for attempt in range(3):\n"
    "        if api.observe()['lamp_b']:\n"
    "            return 'lamp_b on'\n"
    "        api.actuate('element_2', 'press')\n"
    "    raise RuntimeError('lamp_b stayed off')\n"
)


def test_ladder_escalates_past_a_rung_that_fails_development(tmp_path):
    """A wrong functional model (the decoy claimed to toggle lamp_b) makes the
    classical rung fail its development trials; a supplied agent program on the
    next rung certifies and is published."""

    wrong = lab_model(
        overrides={
            "element_2": (_effect(ALL_CHANNELS, "none"),),
            "element_3": (_effect("lamp_b", "toggle"),),
        }
    )
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    # Lamps start off here, so the classical toggle step always runs (on the decoy).
    evaluator = freeze_evaluator(spec, perturbations={"panel_xy_m": 0.004, "start_joint_rad": 0.05}, **SMALL)
    registry = CapabilityRegistry(tmp_path / "registry")
    compiler = CapabilityCompiler(
        registry,
        backends=[ClassicalBackend("mujoco"), AgentProgramBackend(HAND_WRITTEN)],
        workers=2,
        reports_root=tmp_path / "reports",
    )
    report = compiler.compile(spec, wrong, evaluator=evaluator)
    assert report.published, report.to_json()["attempts"]
    classical, agent = report.attempts
    assert classical["development"]["successes"] == 0
    assert classical["outcome"].startswith("development success rate 0/2")
    assert "certificate" not in classical
    assert agent["build"]["reason"].startswith("supplied program")
    assert agent["certificate"]["successes"] == 6 and agent["certificate"]["passed"]
    assert report.publication.version == "1.0.0" and report.certificate.backend_id == "agent_program"
    assert registry.resolve(spec.capability_id).program.body["source"] == HAND_WRITTEN
    rows = read_ledger(compiler.ledger_path)
    assert [(row["kind"], row["backend_id"]) for row in rows] == [("intent", "agent_program"), ("result", "agent_program")]


# ------------------------------------------------------------------ executor and gateway


def test_make_executor_runs_a_published_program(compiled):
    registry = compiled["registry"]
    executor = compiled["compiler"].make_executor()
    entry = registry.resolve("panel.lamp_b.turn_on")
    success, message, before, after, duration = executor(entry.program, entry.spec, seed=None, arguments={})
    assert success, message
    assert before["lamp_b"] is False and after["lamp_b"] is True
    assert "proof class simulation" in message and duration > 0
    json.dumps([before, after])
    assert after["joint_state"]["name"][0] == "left_shoulder_pan"

    evaluator = entry.evaluator
    success, message, _, after, _ = executor(entry.program, entry.spec, seed=evaluator.development_seeds[1], arguments={})
    assert success and after["lamp_b"] is True, message
    with pytest.raises(ValueError, match="held-out"):
        executor(entry.program, entry.spec, seed=evaluator.heldout_seeds[0], arguments={})
    # Without a registry or ledger the executor runs nominal only.
    success, message, *_ = make_executor()(entry.program, entry.spec, seed=None, arguments={})
    assert success, message
    with pytest.raises(ValueError, match="needs a registry or certification ledger"):
        make_executor()(entry.program, entry.spec, seed=evaluator.development_seeds[0], arguments={})


def test_executor_judges_a_pulse_goal_from_what_was_seen():
    spec = _spec("panel.lamp_a.flash", "lamp_a")
    program = ClassicalBackend().build(spec, lab_model())
    assert program.body["steps"][0]["element_id"] == "element_1"
    success, message, before, after, _ = make_executor()(program, spec, seed=None, arguments={})
    assert success, message
    assert before["lamp_a"] is False and after["lamp_a"] is False  # momentary: off again
    assert "lamp_a was seen true during the run" in message


def _rpc(service, *messages):
    out = io.StringIO()
    stdin = io.StringIO("\n".join(json.dumps(m) for m in messages) + "\n")
    serve(service, stdin=stdin, stdout=out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_gateway_serves_compiled_capabilities_over_mcp_stdio(compiled, tmp_path):
    registry = compiled["registry"]
    service = CapabilityGatewayService(
        registry,
        make_executor(registry=registry),
        GatewayPolicy.local_default(),
        receipts_root=tmp_path / "receipts",
        audit_log=tmp_path / "audit" / "audit.jsonl",
    )
    replies = _rpc(
        service,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "panel_lamp_b_turn_on_v1", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "panel_lamp_c_turn_off_v1", "arguments": {"tier": "simulation"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "panel_lamp_b_turn_on_v1", "arguments": {"tier": "physical"}}},
    )
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5]
    tools = {t["name"]: t for t in replies[1]["result"]["tools"]}
    assert sorted(tools) == ["panel_lamp_b_turn_on_v1", "panel_lamp_c_turn_off_v1"]
    assert "backend classical, held-out 6/6" in tools["panel_lamp_b_turn_on_v1"]["description"]
    for reply, channel, value in ((replies[2], "lamp_b", True), (replies[3], "lamp_c", False)):
        result = reply["result"]
        assert result["isError"] is False, result
        content = result["structuredContent"]
        assert content["success"] is True and content["proof_class"] == PROOF_CLASS_SIMULATION
        assert content["observations_after"][channel] is value
        assert json.loads(result["content"][0]["text"]) == content
        receipt = json.loads(open(content["receipt_path"]).read())
        assert receipt["program_sha256"] == registry.resolve(content["capability_id"]).program.sha256
    refused = replies[4]["result"]
    assert refused["isError"] is True and "physical gateway" in refused["structuredContent"]["message"]


# ------------------------------------------------------------------ fix round 1: re-rolls


def test_the_ledger_keys_on_evaluation_content_not_the_manifest(compiled, monkeypatch):
    """Renaming the evaluator, freezing it again, or freezing it after a code
    edit gives a new manifest hash but the same evaluation: all refused."""

    from sim2claw.capability import evaluator as evaluator_module

    spec, evaluator, report = compiled["reports"]["panel.lamp_b.turn_on"]
    ledger = compiled["compiler"].ledger_path
    before = read_ledger(ledger)
    renamed = replace(evaluator, evaluator_id="totally_new_eval")
    refrozen = replace(freeze_evaluator(spec, **SMALL), frozen_at="2030-01-01T00:00:00Z")

    def refused(manifest):
        assert manifest.sha256 != evaluator.sha256
        assert evaluation_key(manifest, report.program) == evaluation_key(evaluator, report.program)
        with pytest.raises(CertificationRefused, match="already consumed"):
            certify(manifest, report.program, ledger_path=ledger, workers=1)

    refused(renamed)
    refused(refrozen)
    # Simulate an edit to evaluation code, then a fresh freeze that matches it.
    edited = {**evaluator_module.evaluator_code_identity(), "sim2claw.capability.lab": "e" * 64}
    monkeypatch.setattr(evaluator_module, "evaluator_code_identity", lambda: dict(edited))
    after_code_edit = freeze_evaluator(spec, **SMALL)
    assert after_code_edit.code_identity != evaluator.code_identity
    refused(after_code_edit)
    assert read_ledger(ledger) == before
    # A different predicate on the same seeds is a different evaluation.
    flipped = replace(evaluator, success_predicate={"kind": "observable_equals", "channel": "lamp_b", "value": False})
    assert evaluation_key(flipped, report.program) != evaluation_key(evaluator, report.program)


NOOP = "def run(api):\n    return 'did nothing'\n"


def test_compile_gives_every_certification_unconsumed_heldout_seeds(tmp_path):
    """No exemption for any program: each certification gets the first fully
    unconsumed block, and the skipped blocks are recorded."""

    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    registry = CapabilityRegistry(tmp_path / "registry")

    def compile_with(backends, **options):
        compiler = CapabilityCompiler(
            registry, backends=backends, workers=4, reports_root=tmp_path / "reports", evaluator_options=options
        )
        return compiler.compile(spec, lab_model())

    # 1. A candidate certifies on block 0 and fails (no development seeds to stop it).
    failing = compile_with([AgentProgramBackend(NOOP)], development=0, heldout=6, min_success_lower_bound=0.5)
    assert failing.status == "failed" and failing.heldout_block["blocks"] == [0]
    assert failing.attempts[0]["certificate"]["trials"] == 6
    noop_sha = failing.attempts[0]["build"]["program_sha256"]
    # 2. A different program never sees block 0.
    second = compile_with([ClassicalBackend()], **SMALL)
    assert second.published and second.heldout_block["blocks"] == [1]
    assert second.heldout_block["skipped_blocks"] == [
        {"block": 0, "first_seed": 11000, "consumed_by_programs": [noop_sha]}
    ]
    # 3. The same program again: no exemption, the next fresh block.
    third = compile_with([ClassicalBackend()], **SMALL)
    assert third.published and third.heldout_block["blocks"] == [2] and third.publication.version == "1.1.0"
    # 4. More held-out seeds: every block overlapping a consumed seed is skipped.
    fourth = compile_with([ClassicalBackend()], **{**SMALL, "heldout": 7})
    assert fourth.heldout_block["blocks"] == [3] and fourth.evaluator.heldout_seeds == tuple(range(41000, 41007))
    assert fourth.published and fourth.publication.version == "1.2.0"
    # 4b. 1.2.0 raised the bar to 7 held-out trials: the 6-trial bar can no
    # longer publish in this major, and is refused before any seed is consumed.
    with pytest.raises(ValueError, match="weaker certification bar"):
        compile_with([ClassicalBackend()], **SMALL)
    # 5. Every built rung gets its own fresh block, frozen before any trial.
    ladder = compile_with([ClassicalBackend(), AgentProgramBackend()], **{**SMALL, "heldout": 7})
    assert ladder.published and ladder.heldout_block["blocks"] == [4, 5]
    assert [a["heldout"]["first_seed"] for a in ladder.attempts] == [51000, 61000]
    assert ladder.attempts[1]["outcome"].startswith("not tried")
    assert ladder.evaluator.heldout_seeds[0] == 51000
    consumed = [set(r["heldout_seeds"]) for r in read_ledger(tmp_path / "registry" / "certification-ledger.jsonl")
                if r["kind"] == "intent"]
    assert len(consumed) == 5 and all(a.isdisjoint(b) for i, a in enumerate(consumed) for b in consumed[i + 1:])


def test_consumed_heldout_seeds_are_never_reused_for_the_capability(compiled):
    """Each probe path from the review re-uses consumed seeds: all refused
    before any trial, and the ledger is unchanged."""

    spec, evaluator, report = compiled["reports"]["panel.lamp_b.turn_on"]
    compiler = compiled["compiler"]
    ledger = compiler.ledger_path
    before = read_ledger(ledger)
    retitled = replace(spec, title="Lamp B on (retitled)")
    paths = {
        "more held-out seeds": (freeze_evaluator(spec, **{**SMALL, "heldout": 7}), report.program),
        "nudged perturbation": (
            freeze_evaluator(spec, **SMALL, perturbations={**DEFAULT_PERTURBATIONS, "panel_xy_m": 0.0041}),
            report.program,
        ),
        "edited spec text": (freeze_evaluator(retitled, **SMALL), ClassicalBackend().build(retitled, lab_model())),
        "another program": (freeze_evaluator(spec, **SMALL), AgentProgramBackend().build(spec, lab_model())),
        "partial overlap": (replace(evaluator, heldout_seeds=tuple(range(11005, 11011))), report.program),
    }
    for name, (manifest, program) in paths.items():
        with pytest.raises(CertificationRefused, match="already consumed"):
            certify(manifest, program, ledger_path=ledger, workers=1)
    assert read_ledger(ledger) == before
    # A supplied evaluator gets the same check up front, with a clear error.
    for manifest in (freeze_evaluator(spec, **SMALL), paths["nudged perturbation"][0]):
        with pytest.raises(CertificationRefused, match="supplied evaluator cannot certify.*already consumed"):
            compiler.compile(spec, lab_model(), evaluator=manifest)
    with pytest.raises(CertificationRefused, match="supplied evaluator cannot certify"):
        compiler.compile(retitled, lab_model(), evaluator=paths["edited spec text"][0])
    assert read_ledger(ledger) == before


def test_heldout_seeds_must_lie_in_the_heldout_space(tmp_path):
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    low = replace(freeze_evaluator(spec, **SMALL), heldout_seeds=tuple(range(5000, 5006)))
    program = ClassicalBackend().build(spec, lab_model())
    with pytest.raises(CertificationRefused, match="below 10000"):
        certify(low, program, ledger_path=tmp_path / "ledger.jsonl", workers=1)
    compiler = CapabilityCompiler(CapabilityRegistry(tmp_path / "r"), workers=1, reports_root=tmp_path / "reports")
    with pytest.raises(CertificationRefused, match="below 10000"):
        compiler.compile(spec, lab_model(), evaluator=low)
    assert read_ledger(tmp_path / "ledger.jsonl") == []


def test_a_failed_certificate_reports_counts_and_categories_only(tmp_path):
    """No development seeds: straight to certification. A no-op program
    passes only where lamp_b happened to start on."""

    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    evaluator = freeze_evaluator(spec, development=0, heldout=6, min_success_lower_bound=0.5)
    compiler = CapabilityCompiler(
        CapabilityRegistry(tmp_path / "registry"),
        backends=[AgentProgramBackend("def run(api):\n    return 'did nothing'\n")],
        workers=4,
        reports_root=tmp_path / "reports",
    )
    report = compiler.compile(spec, lab_model(), evaluator=evaluator)
    assert report.status == "failed" and report.certificate is None
    summary = report.attempts[0]["certificate"]
    assert not summary["passed"] and summary["trials"] == 6
    assert summary["failure_categories"] == {"goal_not_satisfied": 6 - summary["successes"]}
    assert summary["successes"] < 6
    text = open(report.report_path).read()
    assert "goal not satisfied" not in text and "reads False" not in text
    assert report.attempts[0]["outcome"].startswith("certificate failed")


def test_supplied_evaluator_must_judge_the_spec_goal(tmp_path):
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    evaluator = freeze_evaluator(spec, **SMALL)
    wrong = replace(evaluator, success_predicate={"kind": "observable_pulse", "channel": "lamp_b"})
    compiler = CapabilityCompiler(CapabilityRegistry(tmp_path / "r"), workers=1, reports_root=tmp_path / "reports")
    with pytest.raises(ValueError, match="success predicate is not the spec's goal"):
        compiler.compile(spec, lab_model(), evaluator=wrong)


# ------------------------------------------------------------------ fix round 1: held-out guards


def test_executor_refuses_heldout_and_unchecked_seeds(compiled):
    registry = compiled["registry"]
    entry = registry.resolve("panel.lamp_b.turn_on")
    held = entry.evaluator.heldout_seeds
    modified = replace(entry.program, body={**entry.program.body, "functional_model_id": "edited"})
    with_registry = compiled["compiler"].make_executor()
    ledger_only = make_executor(ledger_path=compiled["compiler"].ledger_path)
    for executor in (with_registry, ledger_only):
        for program in (entry.program, modified):  # published or not, the seeds are the capability's
            with pytest.raises(ValueError, match="held-out"):
                executor(program, entry.spec, seed=held[0], arguments={})
    with pytest.raises(ValueError, match="held-out seed space"):
        with_registry(entry.program, entry.spec, seed=HELDOUT_SEED_FLOOR + 5, arguments={})
    with pytest.raises(ValueError, match="held-out seed space"):  # checked even with nothing to consult
        make_executor()(modified, entry.spec, seed=held[0], arguments={})
    with pytest.raises(ValueError, match="needs a registry or certification ledger"):
        make_executor()(modified, entry.spec, seed=entry.evaluator.development_seeds[0], arguments={})


def test_trial_worker_runs_heldout_seeds_only_for_certify(compiled):
    _, evaluator, report = compiled["reports"]["panel.lamp_b.turn_on"]
    manifest_json, program_json = evaluator.to_json(), report.program.to_json()
    for payload in (
        (manifest_json, program_json, evaluator.heldout_seeds[0]),
        (manifest_json, program_json, evaluator.heldout_seeds[0], "forged-token"),
        (manifest_json, program_json, HELDOUT_SEED_FLOOR + 77, None),
    ):
        with pytest.raises(PermissionError, match="only inside certify"):
            trial_worker(payload)
    assert trial_worker((manifest_json, program_json, evaluator.development_seeds[0])).success


# ------------------------------------------------------------------ fix round 1: time limits and crashes

LOOPING = "def run(api):\n    while True:\n        pass\n"


def test_isolated_jobs_time_out_die_or_hit_the_memory_watchdog():
    started = time.perf_counter()
    timed = run_isolated(time.sleep, [30, 0], workers=2, timeout_s=1.5)
    assert [o.status for o in timed] == ["timeout", "ok"]
    died = run_isolated(os._exit, [3], workers=1, timeout_s=30)
    assert died[0].status == "died"
    hog = run_isolated(time.sleep, [30], workers=1, timeout_s=30, memory_limit_bytes=1)
    assert hog[0].status == "memory" and "resident memory" in hog[0].message
    assert time.perf_counter() - started < 45


def test_a_looping_agent_program_times_out_in_trials_and_in_the_executor(tmp_path):
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    program = AgentProgramBackend(LOOPING).build(spec, lab_model())
    manifest = freeze_evaluator(spec, **SMALL)
    started = time.perf_counter()
    trials = run_trials(manifest, program, manifest.development_seeds, workers=2, trial_timeout_s=2.0)
    assert [t.measurements["failure_category"] for t in trials] == ["timeout", "timeout"]
    assert all(not t.success and t.failure_reason.startswith("timeout") for t in trials)
    success, message, before, after, duration = make_executor(timeout_s=2.0)(program, spec, seed=None, arguments={})
    assert not success and "stopped (timeout)" in message and before == {} and after == {}
    assert time.perf_counter() - started < 40


def test_the_ledger_lock_wait_is_bounded(compiled, tmp_path):
    import fcntl

    _, evaluator, report = compiled["reports"]["panel.lamp_b.turn_on"]
    ledger = tmp_path / "ledger.jsonl"
    with open(tmp_path / "ledger.jsonl.lock", "a") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        started = time.perf_counter()
        with pytest.raises(CertificationRefused, match="stayed locked"):
            certify(evaluator, report.program, ledger_path=ledger, workers=1, lock_timeout_s=0.3)
        assert time.perf_counter() - started < 5
    assert read_ledger(ledger) == []


CRASH_SEED = 11_002


def crash_on_one_seed(payload):
    """Pool entry for the crash test: kill the worker on CRASH_SEED."""

    if int(payload[2]) == CRASH_SEED:
        os._exit(9)
    return trial_worker(payload)


def test_a_crashing_worker_fails_its_trial_and_the_report_is_still_written(tmp_path, monkeypatch):
    from sim2claw.capability import evaluator as evaluator_module

    monkeypatch.setattr(evaluator_module, "_trial_entry", crash_on_one_seed)
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    evaluator = freeze_evaluator(spec, **SMALL)
    compiler = CapabilityCompiler(
        CapabilityRegistry(tmp_path / "registry"), backends=[ClassicalBackend()], workers=1,
        reports_root=tmp_path / "reports",
    )
    report = compiler.compile(spec, lab_model(), evaluator=evaluator)
    assert report.status == "failed" and not report.published
    summary = report.attempts[0]["certificate"]
    assert summary["successes"] == 5 and summary["failure_categories"] == {"worker_died": 1}
    assert report.attempts[0]["outcome"].startswith("certificate failed")
    assert json.loads(open(report.report_path).read())["status"] == "failed"
    rows = read_ledger(compiler.ledger_path)
    assert [r["kind"] for r in rows] == ["intent", "result"] and rows[1]["failure_categories"] == {"worker_died": 1}
    monkeypatch.undo()
    with pytest.raises(CertificationRefused, match="already consumed"):
        certify(evaluator, ClassicalBackend().build(spec, lab_model()), ledger_path=compiler.ledger_path, workers=1)


def test_an_aborted_certification_still_consumes_its_evaluation(tmp_path, monkeypatch):
    from sim2claw.capability import compiler as compiler_module
    from sim2claw.capability import evaluator as evaluator_module

    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    evaluator = freeze_evaluator(spec, **SMALL)
    program = ClassicalBackend().build(spec, lab_model())
    ledger = tmp_path / "ledger.jsonl"

    def abort(*args, **kwargs):
        raise RuntimeError("power cut")

    monkeypatch.setattr(evaluator_module, "_run_trials", abort)
    with pytest.raises(RuntimeError, match="power cut"):
        certify(evaluator, program, ledger_path=ledger, workers=1)
    monkeypatch.undo()
    assert [r["kind"] for r in read_ledger(ledger)] == ["intent"]
    with pytest.raises(CertificationRefused, match="never finished"):
        certify(evaluator, program, ledger_path=ledger, workers=1)

    # An unexpected error inside compile() is recorded and the report is written.
    monkeypatch.setattr(compiler_module, "run_trials", abort)
    compiler = CapabilityCompiler(
        CapabilityRegistry(tmp_path / "registry"), backends=[ClassicalBackend()], workers=1,
        reports_root=tmp_path / "reports",
    )
    report = compiler.compile(spec, lab_model(), evaluator=evaluator)
    assert report.status == "error" and report.error == "RuntimeError: power cut"
    assert report.attempts[0]["outcome"] == "error: RuntimeError: power cut"
    assert json.loads(open(report.report_path).read())["error"] == "RuntimeError: power cut"


# ------------------------------------------------------------------ fix round 1: MoveIt


def test_moveit_programs_carry_their_bridge_and_run_one_at_a_time():
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    url = "http://127.0.0.1:8799"
    moveit_program, _ = ClassicalBackend("moveit", moveit_url=url).try_build(spec, lab_model())
    assert moveit_program.body["moveit_url"] == url and moveit_program.body["planner"] == "moveit2_ompl_v1"
    backend = backend_for_program(moveit_program)
    assert backend.planner == "moveit" and backend.moveit_url == url
    assert trial_workers_for(moveit_program, 8) == 1
    mujoco_program = ClassicalBackend().build(spec, lab_model())
    assert "moveit_url" not in mujoco_program.body and trial_workers_for(mujoco_program, 8) == 8


# ------------------------------------------------------------------ fix round 2


def test_execute_once_guards_its_own_seeds(compiled):
    registry = compiled["registry"]
    entry = registry.resolve("panel.lamp_b.turn_on")
    base = {"program": entry.program.to_json(), "spec": entry.spec.to_json()}
    with pytest.raises(ValueError, match="held-out seed space"):
        execute_once({**base, "seed": entry.evaluator.heldout_seeds[0]})
    with pytest.raises(ValueError, match="needs a registry or certification ledger"):
        execute_once({**base, "seed": entry.evaluator.development_seeds[0]})
    checked = {
        **base,
        "seed": entry.evaluator.development_seeds[0],
        "ledger_path": str(compiled["compiler"].ledger_path),
        "registry_root": str(registry.root),
    }
    success, message, _, after, _ = execute_once(checked)
    assert success and after["lamp_b"] is True, message
    success, message, *_ = execute_once({**base, "seed": None})
    assert success, message


def test_the_isolated_executor_runs_a_successful_agent_program():
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    program = AgentProgramBackend().build(spec, lab_model())
    success, message, before, after, duration = make_executor()(program, spec, seed=None, arguments={})
    assert success, message
    assert before["lamp_b"] is False and after["lamp_b"] is True
    assert "backend agent_program" in message and duration > 0


ORPHAN_SCRIPT = '''
from sim2claw.capability.backends import AgentProgramBackend
from sim2claw.capability.evaluator import freeze_evaluator, run_trials
from sim2claw.capability.spec import CapabilitySpec, FunctionalModel

if __name__ == "__main__":
    spec = CapabilitySpec("panel.lamp_b.turn_on", "t", "d",
                          {"kind": "observable_equals", "channel": "lamp_b", "value": True})
    model = FunctionalModel("m", "capability_lab_v1", ("lamp_b",), ())
    program = AgentProgramBackend("def run(api):\\n    while True:\\n        pass\\n").build(spec, model)
    manifest = freeze_evaluator(spec, development=2, heldout=1)
    run_trials(manifest, program, manifest.development_seeds, workers=2, trial_timeout_s=300)
'''


def _processes() -> dict[int, tuple[int, str]]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True, check=True).stdout
    table = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = (int(parts[1]), parts[2])
    return table


def _ours(pid: int, command: str) -> bool:
    """Still the same process: alive and still the multiprocessing child we recorded."""

    current = _processes().get(pid)
    return current is not None and current[1] == command


def test_workers_exit_when_their_parent_is_killed(tmp_path):
    script = tmp_path / "orphan_parent.py"
    script.write_text(ORPHAN_SCRIPT)
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    children: dict[int, str] = {}
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            children = {
                pid: command for pid, (ppid, command) in _processes().items()
                if ppid == parent.pid and "spawn_main" in command
            }
            if len(children) >= 2:
                break
            assert parent.poll() is None, "the parent exited early"
            time.sleep(0.2)
        assert len(children) >= 2, "the parent's workers never started"
        time.sleep(4.0)  # let both workers build their labs and enter the loop
        parent.send_signal(signal.SIGTERM)  # unclean: no Python cleanup in the parent
        parent.wait(timeout=10)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and any(_ours(pid, cmd) for pid, cmd in children.items()):
            time.sleep(0.2)
        survivors = [pid for pid, cmd in children.items() if _ours(pid, cmd)]
        assert survivors == [], f"orphaned workers still running: {survivors}"
    finally:
        if parent.poll() is None:
            parent.kill()
        for pid, command in children.items():
            if _ours(pid, command):  # only the exact processes recorded above
                os.kill(pid, signal.SIGKILL)


# ------------------------------------------------------------------ fix round 3


def test_a_registry_publishes_only_from_its_own_ledger(tmp_path):
    """The review's probe on one registry: another ledger cannot reopen
    consumed held-out seeds, by compiling or by certifying directly."""

    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    registry = CapabilityRegistry(tmp_path / "registry")
    # A no-op program certifies and fails on block 0, in the registry's ledger.
    failing = CapabilityCompiler(
        registry, backends=[AgentProgramBackend(NOOP)], workers=4, reports_root=tmp_path / "reports",
        evaluator_options={"development": 0, "heldout": 6, "min_success_lower_bound": 0.5},
    ).compile(spec, lab_model())
    assert failing.status == "failed" and failing.heldout_block["blocks"] == [0]
    assert registry.ledger_path == tmp_path / "registry" / "certification-ledger.jsonl"

    # 1. A compiler (or executor) cannot be pointed at another ledger.
    with pytest.raises(ValueError, match="not this registry's certification ledger"):
        CapabilityCompiler(registry, ledger_path=tmp_path / "other.jsonl", backends=[ClassicalBackend()])
    with pytest.raises(ValueError, match="not this registry's certification ledger"):
        make_executor(registry=registry, ledger_path=tmp_path / "other.jsonl")
    assert CapabilityCompiler(registry, ledger_path=registry.ledger_path).ledger_path == registry.ledger_path

    # 2. Certifying block 0 against a fresh ledger succeeds there, but the
    #    registry does not publish it.
    evaluator = freeze_evaluator(spec, **SMALL)
    program = ClassicalBackend().build(spec, lab_model())
    third = tmp_path / "third.jsonl"
    certificate = certify(evaluator, program, ledger_path=third, workers=4)
    assert certificate.passed and certificate.successes == 6
    with pytest.raises(RegistryError, match="not recorded"):
        registry.publish(spec, evaluator, certificate, program)

    # 3. Splicing that ledger's rows into the registry's does not help: the
    #    seeds were consumed by the earlier (failed) certification.
    with registry.ledger_path.open("a") as handle:
        handle.write(third.read_text())
    with pytest.raises(RegistryError, match="consumed by an earlier certification"):
        registry.publish(spec, evaluator, certificate, program)
    assert registry.versions(spec.capability_id) == []


def test_repeated_heldout_seeds_cannot_inflate_a_certificate(tmp_path):
    spec = _spec("panel.lamp_b.turn_on", "lamp_b", True)
    manifest = freeze_evaluator(spec, **SMALL)
    with pytest.raises(ValueError, match="held-out seeds must be unique"):
        replace(manifest, heldout_seeds=(101000,) * 6)
    # Even a manifest forced past its own validation is refused before any trial.
    forced = freeze_evaluator(spec, **SMALL)
    object.__setattr__(forced, "heldout_seeds", (101000,) * 6)
    program = ClassicalBackend().build(spec, lab_model())
    with pytest.raises(CertificationRefused, match="must be unique"):
        certify(forced, program, ledger_path=tmp_path / "ledger.jsonl", workers=1)
    assert read_ledger(tmp_path / "ledger.jsonl") == []
