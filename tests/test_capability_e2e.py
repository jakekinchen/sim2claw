"""End-to-end demonstration driver (``scripts/capability_e2e.py``), reduced mode.

Runs the real driver once as a subprocess (development 2, held-out 6,
threshold 0.5, ``--skip-ros``) into a temporary directory: discovery, the
compiler on the built-in specs, the MCP gateway as a ``serve-mcp``
subprocess driven over stdio, and the receipts. The assertions read the
summary and the artifacts it points to. The ROS modes (``--moveit``,
``--ros-sim``) run only with ``SIM2CLAW_RUN_E2E_ROS=1`` and the pixi
environments installed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sim2claw.capability import e2e
from sim2claw.capability.cli import example_specs
from sim2claw.capability.gateway.service import PHYSICAL_REFUSAL
from sim2claw.capability.ros import launchers

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "scripts" / "capability_e2e.py"
REDUCED = ["--development", "2", "--heldout", "6", "--threshold", "0.5"]
FEASIBLE = [s.capability_id for s in example_specs() if s.capability_id != e2e.IMPOSSIBLE_SPEC]


def _run_driver(out: Path, *extra: str, timeout: float = 600.0):
    import subprocess

    return subprocess.run(
        [sys.executable, str(DRIVER), *REDUCED, "--out", str(out), *extra],
        capture_output=True, text=True, cwd=REPO, timeout=timeout,
    )


@pytest.fixture(scope="module")
def reduced(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e") / "run"
    started = time.monotonic()
    done = _run_driver(out, "--skip-ros", timeout=300.0)
    wall = time.monotonic() - started
    assert done.returncode == 0, f"{done.stdout[-3000:]}\n{done.stderr[-6000:]}"
    final = json.loads(done.stdout.strip().splitlines()[-1])
    summary = json.loads(Path(final["summary_path"]).read_text())
    print(f"\nreduced e2e driver: {wall:.1f} s wall\n{done.stderr[-2500:]}")
    return out, summary, final


def _by_id(summary):
    return {c["capability_id"]: c for c in summary["compile"]}


def test_driver_writes_one_summary_and_passes_its_checks(reduced):
    out, summary, final = reduced
    assert final == {"summary_path": str(out / "summary.json"), "ok": True}
    assert summary["schema"] == e2e.SUMMARY_SCHEMA
    assert summary["proof_class"] == "simulation"
    assert summary["settings"]["development"] == 2 and summary["settings"]["heldout"] == 6
    assert summary["settings"]["threshold"] == 0.5 and summary["settings"]["skip_ros"] is True
    assert summary["checks"] and all(summary["checks"].values()), summary["checks"]
    assert summary["moveit"] == {"status": "skipped", "reason": "--skip-ros"}
    assert summary["ros_sim"] == {"status": "skipped", "reason": "--skip-ros"}
    assert summary["deferred"] == list(e2e.DEFERRED)
    # A fresh registry inside the run directory, not the default one.
    assert all(Path(row["path"]).parts[0] != ".." for row in summary["artifacts"])
    assert (out / "registry").is_dir() and (out / "gateway" / "audit.jsonl").is_file()


def test_discovery_recovers_the_panel_wiring(reduced):
    out, summary, _ = reduced
    discovery = summary["discovery"]
    assert Path(discovery["path"]) == out / "functional-model.json" and Path(discovery["path"]).is_file()
    assert discovery["wall_time_s"] > 0 and discovery["trials"] == 4 * (3 + 2 * 2)
    assert not discovery["series_errors"]
    found = {
        (e["element_id"], e["action"], effect["channel"], effect["kind"])
        for e in discovery["elements"]
        for effect in e["effects"]
        if effect["kind"] != "none"
    }
    # The documented wiring (src/sim2claw/capability/lab.py): element 1 is
    # momentary on lamp A, element 2 toggles lamp B, element 3 is a decoy and
    # the switch (element 4) sets lamp C one way and resets it the other.
    assert found == {
        ("element_1", "press", "lamp_a", "momentary"),
        ("element_2", "press", "lamp_b", "toggle"),
        ("element_4", "slide", "lamp_c", "set"),
        ("element_4", "slide", "lamp_c", "reset"),
    }


def test_every_feasible_spec_is_published_and_the_impossible_one_fails_every_rung(reduced):
    _, summary, _ = reduced
    compiled = _by_id(summary)
    assert set(compiled) == {s.capability_id for s in example_specs()}
    for capability_id in FEASIBLE:
        c = compiled[capability_id]
        assert c["status"] == "published" and c["published"], c
        assert c["version"] == "1.0.0" and c["tool_name"] == capability_id.replace(".", "_") + "_v1"
        assert c["published_by"] == "classical[mujoco]"
        assert c["development"]["trials"] == 2 and c["development"]["successes"] >= 1
        assert c["heldout"]["trials"] == 6 and c["heldout"]["success_lower_bound"] >= 0.5
        assert c["evaluator"]["heldout_seeds"] == 6 and c["evaluator"]["min_success_lower_bound"] == 0.5
        assert Path(c["report_path"]).is_file()
    impossible = compiled[e2e.IMPOSSIBLE_SPEC]
    assert impossible["status"] == "failed" and not impossible["published"]
    assert [r["backend"] for r in impossible["rungs"]] == [
        "classical[mujoco]", "classical[moveit]", "agent_program", "learned_policy", "rl_policy",
    ]
    assert all(r["outcome"] for r in impossible["rungs"])
    assert not any("certificate" in r for r in impossible["rungs"])
    assert "momentary" in impossible["rungs"][0]["outcome"]
    published = sorted(row["tool_name"] for row in summary["published"])
    assert published == sorted(compiled[c]["tool_name"] for c in FEASIBLE)


EXPECTED_AFTER = {
    "panel.lamp_b.turn_on": ("lamp_b", True),
    "panel.lamp_c.turn_on": ("lamp_c", True),
    "panel.lamp_c.turn_off": ("lamp_c", False),
}


def test_every_published_tool_is_invocable_over_mcp(reduced):
    _, summary, _ = reduced
    mcp = summary["mcp"]
    assert mcp["initialize"]["protocol_version"] == e2e.MCP_PROTOCOL_VERSION
    assert mcp["initialize"]["server_info"]["name"] == "sim2claw-capabilities"
    listed = sorted(t["name"] for t in mcp["tools_list"]["tools"])
    assert listed == sorted(row["tool_name"] for row in summary["published"])
    assert all(t["input_tiers"] == ["simulation", "physical"] for t in mcp["tools_list"]["tools"])
    calls = {c["capability_id"]: c for c in mcp["calls"]}
    assert sorted(calls) == sorted(FEASIBLE)
    for capability_id, call in calls.items():
        assert call["success"] is True and call["is_error"] is False and call["rpc_error"] is None
        assert call["tier"] == "simulation" and call["proof_class"] == "simulation"
        assert call["duration_s"] > 0 and call["round_trip_s"] >= call["duration_s"]
        assert Path(call["receipt_path"]).is_file()
        if capability_id in EXPECTED_AFTER:
            channel, value = EXPECTED_AFTER[capability_id]
            assert call["lamps_after"][channel] is value
        else:
            assert "lamp_a was seen true" in call["message"]
    assert mcp["server_exit"] == {"exit_code": 0, "killed": False}
    assert mcp["non_protocol_stdout_lines"] == []
    receipts = summary["receipts"]["receipts"]
    assert len(receipts) == len(calls) and all(r["proof_class"] == "simulation" for r in receipts)
    assert summary["receipts"]["audit_statuses"] == {"ok": len(calls), "refused": 1}


def test_the_physical_request_is_refused_without_execution(reduced):
    out, summary, _ = reduced
    physical = summary["mcp"]["physical_request"]
    assert physical["arguments"] == {"tier": "physical"}
    assert physical["success"] is False and physical["is_error"] is True
    assert physical["refusal"] == PHYSICAL_REFUSAL and physical["refusal_matches_gateway"]
    assert physical["executed"] is False and physical["receipts_written"] == 0
    assert physical["duration_s"] == 0.0 and physical["tier"] == "physical"
    assert physical["audit"] == [
        {"status": "refused", "tier": "physical", "message": PHYSICAL_REFUSAL,
         "receipt_path": None, "tool_name": physical["tool_name"]}
    ]
    receipts = list((out / "gateway" / "receipts").glob("*.json"))
    assert len(receipts) == len(summary["mcp"]["calls"])
    assert all(json.loads(p.read_text())["outcome"]["tier"] == "simulation" for p in receipts)


def test_every_artifact_is_labelled_simulation(reduced):
    out, summary, _ = reduced
    labels = set()
    results = 0
    for path in out.rglob("*.json"):
        payload = json.loads(path.read_text())
        labels |= set(map(str, e2e._proof_classes(payload)))
        relative = path.relative_to(out)
        if (
            path.name in ("summary.json", "functional-model.json", "certificate.json")
            or "compile-reports" in relative.parts
            or "receipts" in relative.parts
        ):
            assert payload["proof_class"] == "simulation", relative
            results += 1
    assert labels == {"simulation"}
    # model + summary + 5 compile reports + 4 certificates + 4 receipts
    assert results == 2 + 5 + 4 + 4
    kinds = {a["kind"] for a in summary["artifacts"]}
    assert set(e2e.RESULT_KINDS) <= kinds
    assert all(a.get("proof_class") == "simulation" for a in summary["artifacts"] if a["kind"] in e2e.RESULT_KINDS)
    assert all(a["proof_class_labels"] in ([], ["simulation"]) for a in summary["artifacts"])


# -- pieces that need no simulation ------------------------------------------------


def test_run_needs_an_empty_run_directory_and_a_known_moveit_spec(tmp_path):
    (tmp_path / "old").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        e2e.run(e2e.E2EOptions(out_dir=tmp_path))
    with pytest.raises(ValueError, match="no built-in spec"):
        e2e.run(e2e.E2EOptions(out_dir=tmp_path / "new", moveit=True, moveit_spec="panel.nope"))
    assert not (tmp_path / "new").exists()


def test_mcp_client_keeps_stray_stdout_and_matches_ids(tmp_path):
    server = tmp_path / "server.py"
    server.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    print('stray log line', flush=True)\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/progress'}), flush=True)\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': {'echo': msg['method']}}), flush=True)\n"
    )
    client = e2e.McpStdioClient([sys.executable, str(server)], cwd=tmp_path, stderr_path=tmp_path / "err.log",
                                timeout_s=30)
    response, round_trip = client.request("ping")
    client.notify("notifications/initialized")
    second, _ = client.request("tools/list")
    end = client.close()
    assert response == {"jsonrpc": "2.0", "id": 1, "result": {"echo": "ping"}} and round_trip > 0
    assert second["id"] == 2 and second["result"] == {"echo": "tools/list"}
    assert client.non_protocol_lines == ["stray log line", "stray log line"]
    assert len(client.other_messages) == 2
    assert end == {"exit_code": 0, "killed": False}


def test_mcp_client_times_out_and_kills_a_silent_server(tmp_path):
    server = tmp_path / "silent.py"
    server.write_text("import sys, time\nsys.stdin.readline()\ntime.sleep(60)\n")
    client = e2e.McpStdioClient([sys.executable, str(server)], cwd=tmp_path, stderr_path=tmp_path / "err.log",
                                timeout_s=0.5)
    with pytest.raises(TimeoutError):
        client.request("initialize")
    end = client.close(timeout_s=0.5)
    assert end["killed"] is True and client.proc.returncode is not None


PS_LISTING = """\
  101   101 Wed Dec  2 01:00:00 2026     /opt/pixi/move_group --ros-args --params-file /r/ros2/generated/lab-left/move_group.yaml
  102   102 Wed Dec  2 00:59:58 2026     /opt/pixi/move_group --ros-args --params-file /r/ros2/generated/lab-left/move_group.yaml
  103   103 Wed Dec  2 01:00:05 2026     less /r/ros2/generated/canonical-left/move_group.yaml
  104   104 Wed Dec  2 01:00:05 2026     python /r/ros2/sim2claw_sim_node.py --require-world
  bad line
"""


def test_teardown_identifies_processes_by_config_and_start_time():
    table = launchers.parse_process_table(PS_LISTING)
    assert sorted(table) == [101, 102, 103, 104]
    assert table[104].command == "python /r/ros2/sim2claw_sim_node.py --require-world"
    not_before = time.mktime(time.strptime("Wed Dec 2 01:00:00 2026", "%a %b %d %H:%M:%S %Y"))
    markers = ("/r/ros2/generated/lab-left/move_group.yaml",)
    # 102 started before the launch (an older run); 103 runs another config.
    assert launchers.ours(markers, not_before, table=table) == [101]
    node = ("/r/ros2/sim2claw_sim_node.py",)
    assert launchers.ours(node, not_before, table=table) == [104]
    # The sim node is matched only by the pid its launcher logged.
    assert launchers.ours(node, not_before, only_pids=[999], table=table) == []
    assert launchers.ours(node, not_before, only_pids=[104], table=table) == [104]
    assert not launchers.is_ours(None, markers, not_before)


def test_moveit_stacks_never_share_a_config_directory(tmp_path, monkeypatch):
    """Teardown recognises a stack's processes by the config paths on their
    command lines, so every stack generates into a directory of its own and
    passes it to the launcher (``--out``)."""

    first = launchers.MoveItStack(tmp_path / "logs" / "a.log", port=1)
    second = launchers.MoveItStack(tmp_path / "logs" / "a.log", port=1)
    assert first.out_dir != second.out_dir and first.out_dir.is_absolute()
    assert first.out_dir.parent == tmp_path / "logs"
    assert all(marker.startswith(str(first.out_dir) + os.sep) for marker in first._markers())
    assert not set(first._markers()) & set(second._markers())
    assert first.pid_file == first.out_dir / "move_group.pid"
    explicit = launchers.MoveItStack(tmp_path / "c.log", port=1, out_dir=tmp_path / "x" / ".." / "cfg")
    assert explicit.out_dir == tmp_path / "cfg"
    # A config path of another run (or of a human launch in the shared
    # default) is not this run's.
    table = launchers.parse_process_table(
        f"  201   201 Wed Dec  2 01:00:00 2026     /opt/pixi/move_group --ros-args --params-file {second.out_dir}/move_group.yaml\n"
        f"  202   202 Wed Dec  2 01:00:00 2026     /opt/pixi/move_group --ros-args --params-file {first.out_dir}/move_group.yaml\n"
        "  203   203 Wed Dec  2 01:00:00 2026     /opt/pixi/move_group --ros-args --params-file /r/ros2/generated/lab-left/move_group.yaml\n"
    )
    not_before = time.mktime(time.strptime("Wed Dec 2 01:00:00 2026", "%a %b %d %H:%M:%S %Y"))
    assert launchers.ours(first._markers(), not_before, table=table) == [202]

    seen = {}
    monkeypatch.setattr(launchers, "pixi_environment_ready", lambda environment="default": (True, ""))

    def spawn(self, argv):
        seen["argv"] = list(argv)
        raise RuntimeError("not launching in this test")

    monkeypatch.setattr(launchers.MoveItStack, "_spawn", spawn)
    with pytest.raises(RuntimeError, match="not launching"):
        first.start()
    assert seen["argv"][0].endswith("launch_moveit.sh") and seen["argv"][-2:] == ["--out", str(first.out_dir)]


def test_launch_moveit_accepts_an_out_directory():
    script = (Path(__file__).resolve().parents[1] / "ros2" / "launch_moveit.sh").read_text()
    assert '--out) OUT="$2"' in script and 'OUT="$(cd "$OUT" && pwd)"' in script
    help_text = subprocess.run(
        ["bash", str(Path(__file__).resolve().parents[1] / "ros2" / "launch_moveit.sh"), "--help"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "[--out DIR]" in help_text and "stops all of them" in help_text


def test_private_domains_and_free_ports():
    domains = {launchers.private_domain_id() for _ in range(50)}
    assert all(62 <= d <= 101 for d in domains)
    assert 0 < launchers.free_port() < 65536


# -- the ROS modes (opt-in) -----------------------------------------------------------

RUN_ROS = (
    os.environ.get("SIM2CLAW_RUN_E2E_ROS") == "1"
    and launchers.pixi_environment_ready("default")[0]
    and launchers.pixi_environment_ready("sim")[0]
)


@pytest.mark.skipif(not RUN_ROS, reason="needs SIM2CLAW_RUN_E2E_ROS=1 and ros2/.pixi default + sim environments")
def test_reduced_driver_with_moveit_and_the_ros_sim_node(tmp_path):
    out = tmp_path / "run"
    done = _run_driver(out, "--moveit", "--ros-sim")
    assert done.returncode == 0, f"{done.stdout[-3000:]}\n{done.stderr[-6000:]}"
    summary = json.loads((out / "summary.json").read_text())
    moveit, ros_sim = summary["moveit"], summary["ros_sim"]
    assert moveit["moveit_rung"]["available"] and "development" in moveit["moveit_rung"]
    assert moveit["teardown"]["stopped"] and moveit["teardown"]["processes_left"] == []
    # Its own registry and ledger: the main registry holds no MoveIt program.
    assert Path(moveit["registry"]) == out / "moveit" / "registry"
    assert Path(moveit["ledger"]).parent == out / "moveit" / "registry"
    assert all(row["backend_id"] == "classical" for row in summary["published"])
    main = json.loads((out / "registry" / moveit["spec"] / "1.0.0" / "program.json").read_text())
    assert main["body"]["planner"] == "mujoco_rrtconnect_v1"
    assert ros_sim["status"] == "ok" and ros_sim["node_stepping"]
    assert ros_sim["teardown"]["processes_left"] == [] and ros_sim["teardown"]["launcher_reported_stopped"]
    assert all(summary["checks"].values()), summary["checks"]
