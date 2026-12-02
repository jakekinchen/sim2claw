"""Capability compiler, evaluator and executor (simulation only)."""

from __future__ import annotations

import io
import json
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
    default_ladder,
    resolve_goal,
    synthesize_agent_source,
    validate_agent_source,
)
from sim2claw.capability.compiler import CapabilityCompiler, make_executor
from sim2claw.capability.evaluator import (
    DEFAULT_PERTURBATIONS,
    CertificationRefused,
    certify,
    evaluator_code_identity,
    freeze_evaluator,
    goal_satisfied,
    read_ledger,
    run_trial,
    run_trials,
)
from sim2claw.capability.functional import ALL_CHANNELS, press_action, slide_action
from sim2claw.capability.gateway import CapabilityGatewayService, GatewayPolicy
from sim2claw.capability.gateway.mcp_stdio import serve
from sim2claw.capability.lab import CAPABILITY_LAB_ID, LAMPS, CapabilityLab
from sim2claw.capability.planning import ArmKinematics, MujocoPlanner
from sim2claw.capability.registry import CapabilityRegistry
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
    for module in ("lab", "sim_device", "primitives", "constraints", "evaluator", "backends"):
        assert f"sim2claw.capability.{module}" in names
    assert "sim2claw.capability.planning.mujoco_planner" in names
    assert manifest.code_identity == evaluator_code_identity()
    with pytest.raises(ValueError, match="unknown perturbation"):
        freeze_evaluator(spec, perturbations={"gravity": 1.0})
    with pytest.raises(ValueError, match="cannot evaluate"):
        freeze_evaluator(replace(spec, goal={"kind": "observable_hold", "channel": "lamp_b"}))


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
        dev = report.attempts[0]["development"]
        print(
            f"  {capability_id}: {report.status} via {report.attempts[-1]['backend']}, dev "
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
        # Classical MuJoCo certified, so the ladder stopped at its first rung.
        assert [a["backend"] for a in report.attempts] == ["classical[mujoco]"]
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
    assert len(rows) == 2
    assert {"evaluator_sha256", "program_sha256", "successes", "trials", "issued_at"} <= set(rows[0])
    spec, evaluator, report = compiled["reports"]["panel.lamp_b.turn_on"]
    with pytest.raises(CertificationRefused, match="already certified"):
        certify(evaluator, report.program, ledger_path=ledger, workers=1)
    # Recompiling with the same evaluator rebuilds the same program; the ledger
    # refuses it and the ladder stops instead of shopping for another backend.
    again = compiler.compile(spec, compiled["model"], evaluator=evaluator)
    assert again.status == "refused" and not again.published
    assert [a["backend"] for a in again.attempts] == ["classical[mujoco]"]
    assert again.attempts[0]["outcome"].startswith("certification refused")
    assert len(read_ledger(ledger)) == 2
    assert compiled["registry"].versions("panel.lamp_b.turn_on") == ["1.0.0"]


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
    assert [row["backend_id"] for row in read_ledger(compiler.ledger_path)] == ["agent_program"]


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
    # Without a registry the executor still runs (default perturbations for seeds).
    success, message, *_ = make_executor()(entry.program, entry.spec, seed=None, arguments={})
    assert success, message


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
