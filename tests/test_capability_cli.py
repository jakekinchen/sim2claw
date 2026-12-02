from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sim2claw.capability import cli
from sim2claw.capability.registry import REGISTRY_ENV, CapabilityRegistry
from sim2claw.capability.spec import CapabilitySpec

from test_capability_foundation import _certified, _spec

REPO = Path(__file__).resolve().parents[1]
TOOLS = sorted((REPO / ".kinex" / "tools").glob("capability_*.js"))
KINEX_ZOD = Path.home() / ".local" / "share" / "kinex" / "install" / "node_modules" / "zod"
KINEX_LAUNCHER = Path.home() / ".local" / "share" / "kinex" / "install" / "node_modules" / "kinex" / "bin" / "kinex.mjs"


def _publish(registry):
    spec = _spec()
    return registry.publish(spec, *_certified(registry, spec))  # recorded in the registry's ledger


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_specs_prints_the_examples(capsys):
    code, out, _ = run(capsys, "specs")
    payload = json.loads(out)
    ids = [s["capability_id"] for s in payload["specs"]]
    assert code == 0 and payload["proof_class"] == "simulation"
    assert ids == [
        "panel.lamp_b.turn_on", "panel.lamp_c.turn_on", "panel.lamp_c.turn_off",
        "panel.lamp_a.pulse", "panel.lamp_a.turn_on",
    ]
    for spec in payload["specs"]:
        CapabilitySpec.from_json(spec)  # each one round-trips
    assert payload["specs"][3]["goal"] == {"kind": "observable_pulse", "channel": "lamp_a"}
    assert payload["specs"][4]["goal"]["value"] is True


def test_list_on_an_empty_registry(tmp_path, capsys):
    root = tmp_path / "missing"
    code, out, _ = run(capsys, "list", "--registry", str(root))
    assert code == 0 and "no published capabilities" in out
    code, out, _ = run(capsys, "list", "--json", "--registry", str(root))
    payload = json.loads(out)
    assert code == 0 and payload["capabilities"] == [] and payload["registry"] == str(root)
    assert not root.exists()


def test_list_reads_the_registry_env(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv(REGISTRY_ENV, str(tmp_path / "env-registry"))
    code, out, _ = run(capsys, "list", "--json")
    assert json.loads(out)["registry"] == str(tmp_path / "env-registry")


def test_list_shows_a_published_capability(tmp_path, capsys):
    registry = CapabilityRegistry(tmp_path / "reg")
    _publish(registry)
    code, out, _ = run(capsys, "list", "--json", "--registry", str(tmp_path / "reg"))
    rows = json.loads(out)["capabilities"]
    assert code == 0 and len(rows) == 1
    assert rows[0]["tool_name"].endswith("_v1") and rows[0]["proof_class"] == "simulation"
    code, table, _ = run(capsys, "list", "--registry", str(tmp_path / "reg"))
    assert rows[0]["tool_name"] in table


def test_invoke_refuses_an_unknown_tool(tmp_path, capsys):
    code, out, _ = run(
        capsys, "invoke", "nope_v1", "--registry", str(tmp_path / "reg"), "--state-dir", str(tmp_path / "state")
    )
    assert code == 2
    assert "unknown tool: nope_v1" in json.loads(out)["error"]


@pytest.mark.parametrize("bad", ["not json", "[1, 2]"])
def test_invoke_rejects_bad_args(tmp_path, capsys, bad):
    code, out, _ = run(
        capsys, "invoke", "nope_v1", "--args", bad,
        "--registry", str(tmp_path), "--state-dir", str(tmp_path / "state"),
    )
    assert code == 2 and "--args" in json.loads(out)["error"]


def test_invoke_refuses_a_physical_request(tmp_path, capsys):
    registry = CapabilityRegistry(tmp_path / "reg")
    publication = _publish(registry)
    code, out, _ = run(
        capsys, "invoke", publication.tool_name, "--args", json.dumps({"tier": "physical"}),
        "--registry", str(tmp_path / "reg"), "--state-dir", str(tmp_path / "state"),
    )
    outcome = json.loads(out)
    assert code == 3 and outcome["success"] is False
    assert "physical gateway" in outcome["message"]


def test_compile_refuses_a_physical_tier_spec(tmp_path, capsys):
    from dataclasses import replace

    from sim2claw.capability.spec import PHYSICAL_REFUSAL, FunctionalModel
    from sim2claw.capability.types import AuthorityTier

    spec_path, model_path = tmp_path / "spec.json", tmp_path / "model.json"
    spec_path.write_text(json.dumps(replace(_spec(), required_tier=AuthorityTier.PHYSICAL).to_json()))
    model_path.write_text(json.dumps(FunctionalModel("m", "capability_lab_v1", ("lamp_b",), ()).to_json()))
    code, out, _ = run(
        capsys, "compile", "--spec", str(spec_path), "--model", str(model_path),
        "--registry", str(tmp_path / "reg"), "--reports-root", str(tmp_path / "reports"),
    )
    payload = json.loads(out)
    assert code == 3 and payload["error"] == PHYSICAL_REFUSAL and payload["published"] is False
    assert not (tmp_path / "reg").exists() and not (tmp_path / "reports").exists()


def test_invoke_refuses_a_tool_that_fails_verification(tmp_path, capsys):
    registry = CapabilityRegistry(tmp_path / "reg")
    publication = _publish(registry)
    path = tmp_path / "reg" / publication.capability_id / "1.0.0" / "program.json"
    payload = json.loads(path.read_text())
    payload["body"]["steps"] = []
    path.write_text(json.dumps(payload))
    code, out, _ = run(
        capsys, "invoke", publication.tool_name, "--registry", str(tmp_path / "reg"),
        "--state-dir", str(tmp_path / "state"),
    )
    assert code == 3 and "failed verification" in json.loads(out)["error"]


def test_argument_parsing():
    parser = cli.build_parser()
    args = parser.parse_args(
        ["compile", "--spec", "s.json", "--model", "m.json", "--development", "3", "--heldout", "8", "--threshold", "0.7"]
    )
    assert (args.development, args.heldout, args.threshold) == (3, 8, 0.7)
    assert cli._evaluator_options(args) == {"development": 3, "heldout": 8, "min_success_lower_bound": 0.7}
    args = parser.parse_args(["compile", "--spec", "s.json", "--model", "m.json"])
    assert cli._evaluator_options(args) == {}
    args = parser.parse_args(["invoke", "x_v1", "--args", '{"a": 1}', "--client", "kinex"])
    assert (args.tool_name, args.args, args.client) == ("x_v1", '{"a": 1}', "kinex")
    assert parser.parse_args(["serve-rest", "--port", "9"]).port == 9
    assert parser.parse_args(["serve-rest"]).client == "local"
    assert parser.parse_args(["serve-rest", "--client", "kinex"]).client == "kinex"
    assert parser.parse_args(["serve-mcp", "--client", "c", "--policy", "p.json"]).client == "c"
    assert parser.parse_args(["discover", "--out", "m.json", "--workers", "2"]).workers == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["compile", "--spec", "s.json"])  # --model is required


def test_compile_reports_missing_files(tmp_path, capsys):
    code, out, _ = run(capsys, "compile", "--spec", str(tmp_path / "no.json"), "--model", str(tmp_path / "m.json"))
    assert code == 2 and "spec file not found" in json.loads(out)["error"]


def test_top_level_hook_forwards_argv(capsys):
    from sim2claw.cli import main

    assert main(["capability", "specs"]) == 0
    assert json.loads(capsys.readouterr().out)["proof_class"] == "simulation"


def test_module_entry_point_runs(tmp_path):
    env = {**os.environ, REGISTRY_ENV: str(tmp_path / "reg")}
    done = subprocess.run(
        ["python", "-m", "sim2claw.capability", "list", "--json"],
        capture_output=True, text=True, env=env, cwd=REPO,
    )
    assert done.returncode == 0 and json.loads(done.stdout)["capabilities"] == []


# -- Kinex tools -----------------------------------------------------------------

node = shutil.which("node")


@pytest.mark.skipif(node is None, reason="node is not installed")
@pytest.mark.parametrize("path", [*TOOLS, REPO / ".kinex" / "lib" / "capability_cli.js"], ids=lambda p: p.name)
def test_kinex_tool_syntax(path):
    assert TOOLS, "no capability tools found"
    done = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_kinex_tool_set():
    assert [p.name for p in TOOLS] == [
        "capability_compile.js", "capability_discover.js", "capability_invoke.js", "capability_list.js",
    ]


PROBE = """
const names = process.argv.slice(2)
const tools = Object.fromEntries(await Promise.all(names.map(async f => [f.split('/').pop(), (await import(f)).default])))
const parse = (name, value) => tools[name].parameters.safeParse(value).success
console.log(JSON.stringify({
  shape: Object.fromEntries(Object.entries(tools).map(([k, t]) => [k, [typeof t.description, typeof t.execute]])),
  list_empty: parse('capability_list.js', {}),
  discover_ok: parse('capability_discover.js', { workers: 2, seed: 1 }),
  discover_bad: parse('capability_discover.js', { workers: 0 }),
  compile_ok: parse('capability_compile.js', {
    capability_id: 'panel.lamp_b.turn_on', title: 't', description: 'd',
    goal_kind: 'observable_equals', channel: 'lamp_b', value: true,
  }),
  compile_bad_kind: parse('capability_compile.js', {
    capability_id: 'panel.lamp_b.turn_on', title: 't', description: 'd', goal_kind: 'other', channel: 'lamp_b',
  }),
  compile_bad_id: parse('capability_compile.js', {
    capability_id: 'Bad Id', title: 't', description: 'd', goal_kind: 'observable_pulse', channel: 'lamp_a',
  }),
  invoke_ok: parse('capability_invoke.js', { tool_name: 'panel_lamp_b_turn_on_v1', arguments: {} }),
  invoke_bad: parse('capability_invoke.js', { tool_name: 'Panel; rm -rf' }),
  compile_keys: Object.keys(tools['capability_compile.js'].parameters.shape).sort(),
  compile_bar_dropped: (() => {
    const r = tools['capability_compile.js'].parameters.safeParse({
      capability_id: 'panel.lamp_a.pulse', title: 't', description: 'd', goal_kind: 'observable_pulse',
      channel: 'lamp_a', development: 0, heldout: 1, threshold: 0.2,
    })
    return r.success && !['development', 'heldout', 'threshold'].some(k => k in r.data)
  })(),
}))
"""


@pytest.mark.skipif(node is None or not KINEX_ZOD.is_dir(), reason="Kinex is not installed")
def test_kinex_tools_load_and_validate(tmp_path):
    probe = tmp_path / "probe.mjs"
    probe.write_text(PROBE)
    env = {**os.environ, "NODE_DISABLE_COMPILE_CACHE": "1"}
    done = subprocess.run(
        [node, str(probe), *[str(p) for p in TOOLS]], capture_output=True, text=True, env=env, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert all(kind == ["string", "function"] for kind in result["shape"].values())
    assert result["list_empty"] and result["discover_ok"] and result["compile_ok"] and result["invoke_ok"]
    assert not (result["discover_bad"] or result["compile_bad_kind"] or result["compile_bad_id"] or result["invoke_bad"])
    # The agent being certified cannot choose its certification bar.
    assert result["compile_keys"] == ["capability_id", "channel", "description", "goal_kind", "model", "title", "value"]
    assert result["compile_bar_dropped"]


def test_kinex_compile_tool_never_passes_a_certification_bar():
    source = (REPO / ".kinex" / "tools" / "capability_compile.js").read_text()
    assert not any(flag in source for flag in ("--development", "--heldout", "--threshold"))


@pytest.mark.skipif(node is None or not KINEX_ZOD.is_dir(), reason="Kinex is not installed")
def test_kinex_invoke_blocks_a_tier_argument(tmp_path):
    probe = tmp_path / "probe.mjs"
    probe.write_text(
        "const t = (await import(process.argv[2])).default\n"
        "const r = await t.execute({tool_name: 'x_v1', arguments: {tier: 'physical'}}, {abort: new AbortController().signal})\n"
        "console.log(JSON.stringify(r))\n"
    )
    done = subprocess.run(
        [node, str(probe), str(REPO / ".kinex" / "tools" / "capability_invoke.js")],
        capture_output=True, text=True, env={**os.environ, "NODE_DISABLE_COMPILE_CACHE": "1"}, cwd=tmp_path,
    )
    result = json.loads(done.stdout)
    assert result["isError"] is True and "simulation tier only" in result["output"]


@pytest.mark.skipif(node is None or not KINEX_LAUNCHER.is_file(), reason="Kinex is not installed")
def test_kinex_zod_resolves_from_the_launcher(tmp_path):
    probe = tmp_path / "probe.mjs"
    probe.write_text(
        f"process.argv[1] = {json.dumps(str(KINEX_LAUNCHER))}\n"
        f"const m = await import({json.dumps((REPO / '.kinex/lib/capability_cli.js').as_uri())})\n"
        "const z = m.loadZod()\nconsole.log(typeof z.object, z.string().safeParse('a').success)\n"
    )
    done = subprocess.run(
        [node, str(probe)], capture_output=True, text=True,
        env={**os.environ, "NODE_DISABLE_COMPILE_CACHE": "1"}, cwd=tmp_path,
    )
    assert done.returncode == 0 and done.stdout.split() == ["function", "true"], done.stderr


# -- demo error handling, process groups, MCP stdio ------------------------------


def test_demo_records_a_compile_error_and_exits_nonzero(tmp_path, capsys, monkeypatch):
    from types import SimpleNamespace

    from sim2claw.capability.compiler import CapabilityCompiler
    from sim2claw.capability.spec import FunctionalModel

    model = FunctionalModel(model_id="m", workcell_id="capability_lab_v1", observable_channels=(), elements=())
    monkeypatch.setattr(cli, "_discover", lambda args: (model, SimpleNamespace(wall_time_s=0.0, workers=1)))

    def boom(self, spec, model, **kwargs):
        raise ValueError("spec targets another workcell")

    monkeypatch.setattr(CapabilityCompiler, "compile", boom)
    code, out, _ = run(
        capsys, "demo", "--registry", str(tmp_path / "reg"), "--out", str(tmp_path / "m.json"),
        "--reports-root", str(tmp_path / "reports"),
    )
    payload = json.loads(out)
    assert code == 2
    assert len(payload["errors"]) == 5 and payload["published"] == []
    assert all(r["status"] == "error" and "another workcell" in r["error"] for r in payload["compiled"])


@pytest.mark.skipif(node is None, reason="node is not installed")
def test_kinex_abort_kills_the_whole_process_group(tmp_path):
    child = tmp_path / "child.py"
    child.write_text(
        "import subprocess, sys, time\n"
        "grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
        "print(grand.pid, flush=True)\n"
        "time.sleep(300)\n"
    )
    probe = tmp_path / "probe.mjs"
    probe.write_text(
        f"import {{ runGrouped }} from {json.dumps((REPO / '.kinex/lib/capability_cli.js').as_uri())}\n"
        "const ac = new AbortController()\n"
        "const done = runGrouped(process.argv[2], [process.argv[3]], { cwd: process.argv[4], signal: ac.signal, timeoutMs: 120000 })\n"
        "  .then(() => 'finished', e => e.name)\n"
        "await new Promise(r => setTimeout(r, 1500))\n"
        "ac.abort()\n"
        "console.log(await done)\n"
    )
    # The helper keeps stdout; read the grandchild pid through a file the child also writes.
    child.write_text(child.read_text().replace("print(grand.pid, flush=True)", f"open({str(tmp_path / 'pid')!r}, 'w').write(str(grand.pid))"))
    done = subprocess.run(
        [node, str(probe), "python3", str(child), str(tmp_path)],
        capture_output=True, text=True, env={**os.environ, "NODE_DISABLE_COMPILE_CACHE": "1"}, timeout=60,
    )
    assert done.stdout.strip() == "AbortError", done.stderr
    pid = int((tmp_path / "pid").read_text())
    import time as _time

    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        _time.sleep(0.1)
    else:
        os.kill(pid, 9)
        pytest.fail("the grandchild survived the abort")


def test_serve_mcp_stdout_is_only_json_rpc(tmp_path):
    registry = CapabilityRegistry(tmp_path / "reg")
    publication = _publish(registry)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": publication.tool_name, "arguments": {}}},
    ]
    done = subprocess.run(
        ["python", "-m", "sim2claw.capability", "serve-mcp",
         "--registry", str(tmp_path / "reg"), "--state-dir", str(tmp_path / "state")],
        input="".join(json.dumps(r) + "\n" for r in requests),
        capture_output=True, text=True, cwd=REPO, timeout=120,
    )
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    messages = [json.loads(line) for line in lines]  # any stray print fails here
    assert all(m.get("jsonrpc") == "2.0" for m in messages)
    assert [m["id"] for m in messages] == [1, 2, 3]
    assert [t["name"] for t in messages[1]["result"]["tools"]] == [publication.tool_name]
    assert "result" in messages[2] or "error" in messages[2]
