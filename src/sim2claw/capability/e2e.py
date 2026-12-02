"""End-to-end demonstration of the capability stack (simulation tier only).

:func:`run` drives the whole chain once against a fresh registry in its own
run directory (default ``runs/capability-e2e-<utc>/``, git-ignored) and writes
every number to ``summary.json``:

1. **Discover.** Act on the capability lab's unknown interface panel
   (:func:`~sim2claw.capability.functional.discover_with_report`) and write
   the functional model.
2. **Compile.** Compile the built-in panel specs
   (:func:`~sim2claw.capability.cli.example_specs`, the last one deliberately
   impossible) with :class:`~sim2claw.capability.compiler.CapabilityCompiler`
   and the default ladder; record each rung's outcome, the development and
   held-out successes and the Wilson lower bound.
3. **List** the published tools.
4. **Serve and call over MCP.** Start ``python -m sim2claw.capability
   serve-mcp`` as a subprocess and drive it over stdio as a real MCP client
   (:class:`McpStdioClient`): ``initialize``, ``tools/list``, ``tools/call``
   for every published tool, and one ``tier: "physical"`` request that must
   be refused without execution (no receipt, no observations, an audit row
   ``refused``).
5. **Collect** the invocation receipts and the gateway audit log.
6. Optional ``moveit``: launch the MoveIt 2 stack
   (:class:`~sim2claw.capability.ros.launchers.MoveItStack`), compile one
   spec into a registry of its own (``<run>/moveit/registry``, with its own
   certification ledger) with ``ClassicalBackend("moveit")`` first on the
   ladder, invoke it once through the gateway if it published, and stop the
   stack with the identity-checked teardown. The main registry never holds
   a program that needs a live MoveIt bridge.
7. Optional ``ros_sim``: launch the ROS 2 simulation node
   (:class:`~sim2claw.capability.ros.launchers.SimNode`), read one arm joint
   state and one lamps message through rclpy in the pixi ``sim`` environment,
   stop it.

``scripts/capability_e2e.py`` is the command-line entry point
(:func:`main`). Every artifact is labelled ``proof_class: "simulation"``;
nothing here opens a camera, serial port or servo, and the only physical
request made is the one the gateway must refuse.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..paths import REPO_ROOT
from .cli import example_specs, list_rows
from .identity import write_json_atomic
from .registry import CapabilityRegistry
from .spec import PROOF_CLASS_SIMULATION, CapabilitySpec, FunctionalModel

SUMMARY_SCHEMA = "sim2claw.capability_e2e_summary.v1"
SUMMARY_NAME = "summary.json"
IMPOSSIBLE_SPEC = "panel.lamp_a.turn_on"
DEFAULT_MOVEIT_SPEC = "panel.lamp_a.pulse"
MCP_PROTOCOL_VERSION = "2025-06-18"
MCP_CLIENT_ID = "local"  # the gateway's default policy client
DEFERRED = (
    "MJX (GPU-batched MuJoCo) trials",
    "learned-policy rung (LeRobot / SmolVLA checkpoints)",
    "reinforcement-learning rung",
    "Intrinsic platform integration (no Intrinsic SDK or service is used)",
    "physical tier (the gateway refuses every physical request)",
    "Kinex loaded against the ROS 2 sim node on a Linux host",
)


@dataclass(frozen=True)
class E2EOptions:
    """Settings for one :func:`run`. Defaults are the evaluator defaults
    (5 development seeds, 20 held-out, Wilson lower bound >= 0.8)."""

    out_dir: Path
    development: int = 5
    heldout: int = 20
    threshold: float = 0.8
    workers: int = 4
    discovery_seed: int = 0
    presses: int = 3
    slides: int = 2
    moveit: bool = False
    ros_sim: bool = False
    skip_ros: bool = False
    moveit_spec: str = DEFAULT_MOVEIT_SPEC
    mcp_timeout_s: float = 300.0

    def evaluator_options(self) -> dict[str, Any]:
        return {
            "development": int(self.development),
            "heldout": int(self.heldout),
            "min_success_lower_bound": float(self.threshold),
        }


def default_out_dir() -> Path:
    return REPO_ROOT / "runs" / f"capability-e2e-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def _progress(message: str) -> None:
    print(f"[e2e] {message}", file=sys.stderr, flush=True)


def _rounded(value: Any, digits: int = 3) -> Any:
    return None if value is None else round(float(value), digits)


# --------------------------------------------------------------------------
# MCP over stdio (client side)
# --------------------------------------------------------------------------


class McpStdioClient:
    """A minimal MCP client for newline-delimited JSON-RPC over a child's stdio.

    The server runs in its own session; :meth:`close` ends it by closing its
    stdin (a clean EOF), and only if it does not exit in time kills its
    process group while it is still unreaped (so the group id cannot have
    been reused). Every stdout line that is not a JSON-RPC 2.0 message is
    kept in ``non_protocol_lines``: a stdio MCP server must print nothing
    else.
    """

    def __init__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        stderr_path: Path,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.argv = list(argv)
        self.timeout_s = float(timeout_s)
        self.non_protocol_lines: list[str] = []
        self.other_messages: list[Any] = []
        Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
        self._stderr = Path(stderr_path).open("w")
        self.started = time.perf_counter()
        self.proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            bufsize=1,
            cwd=cwd,
            env=None if env is None else dict(env),
            start_new_session=True,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self._next_id = 1

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _send(self, message: Mapping[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = dict(params)
        self._send(message)

    def request(
        self, method: str, params: Mapping[str, Any] | None = None, *, timeout_s: float | None = None
    ) -> tuple[dict[str, Any], float]:
        """Send a request; return ``(response, round_trip_s)``."""

        request_id = self._next_id
        self._next_id += 1
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = dict(params)
        started = time.perf_counter()
        self._send(message)
        deadline = started + (self.timeout_s if timeout_s is None else float(timeout_s))
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"no MCP response to {method} (id {request_id})")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"no MCP response to {method} (id {request_id})") from None
            if line is None:
                raise RuntimeError(f"the MCP server closed stdout before answering {method}")
            line = line.strip()
            if not line:
                continue
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                self.non_protocol_lines.append(line)
                continue
            if not isinstance(response, dict) or response.get("jsonrpc") != "2.0":
                self.non_protocol_lines.append(line)
                continue
            if response.get("id") == request_id and ("result" in response or "error" in response):
                return response, time.perf_counter() - started
            self.other_messages.append(response)

    def close(self, timeout_s: float = 30.0) -> dict[str, Any]:
        """EOF on stdin, wait, and report how the server ended."""

        killed = False
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            killed = True
            os.killpg(self.proc.pid, signal.SIGKILL)  # still unreaped: the group is ours
            self.proc.wait()
        self._reader.join(timeout=5.0)
        while True:  # stray output after the last response
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                break
            if line is not None and line.strip():
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    self.non_protocol_lines.append(line.strip())
        self._stderr.close()
        return {"exit_code": self.proc.returncode, "killed": killed}

    def __enter__(self) -> "McpStdioClient":
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc.poll() is None:
            self.close()


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------


def discover_step(options: E2EOptions, run_dir: Path) -> tuple[FunctionalModel, dict[str, Any]]:
    from .functional import discover_with_report
    from .lab import CapabilityLab

    model, report = discover_with_report(
        CapabilityLab,
        seed=options.discovery_seed,
        presses=options.presses,
        slides_per_direction=options.slides,
        workers=options.workers,
    )
    path = run_dir / "functional-model.json"
    write_json_atomic(path, model.to_json())
    trials = sum(len(series["trials"]) for series in report.series)
    elements = []
    for element in model.elements:
        entry: dict[str, Any] = {
            "element_id": element.candidate.element_id,
            "action": element.action.kind,
            "effects": [
                {"channel": e.channel, "kind": e.kind, "confidence": round(e.confidence, 3), "trials": e.trials}
                for e in element.effects
            ],
        }
        if element.action.kind == "slide":
            entry["direction"] = [round(v, 4) for v in element.action.direction]
        elements.append(entry)
    return model, {
        "wall_time_s": _rounded(report.wall_time_s),
        "workers": report.workers,
        "series": len(report.series),
        "trials": trials,
        "series_errors": [s["error"] for s in report.series if s["error"]],
        "model_id": model.model_id,
        "model_sha256": model.sha256,
        "workcell_id": model.workcell_id,
        "observable_channels": list(model.observable_channels),
        "elements": elements,
        "path": str(path),
        "proof_class": model.proof_class,
    }


def _rung_summary(attempt: Mapping[str, Any]) -> dict[str, Any]:
    rung: dict[str, Any] = {
        "backend": attempt.get("backend"),
        "backend_id": attempt.get("backend_id"),
        "available": attempt.get("available"),
        "outcome": attempt.get("outcome"),
    }
    build = attempt.get("build")
    if build is not None:
        rung["built"] = bool(build.get("built"))
        rung["build_reason"] = build.get("reason")
    if attempt.get("heldout") is not None:
        rung["heldout_seeds"] = dict(attempt["heldout"])  # first seed and count of its own block
    dev = attempt.get("development")
    if dev is not None:
        rung["development"] = {
            "successes": dev["successes"],
            "trials": dev["trials"],
            "success_rate": dev["success_rate"],
            "threshold": dev["threshold"],
            "wall_time_s": dev.get("wall_time_s"),
            "failure_categories": sorted({r["failure_category"] for r in dev["results"] if r.get("failure_category")}),
        }
    cert = attempt.get("certificate")
    if cert is not None:
        if "refused" in cert:
            rung["certificate"] = {"refused": cert["refused"]}
        else:
            rung["certificate"] = {
                key: cert.get(key)
                for key in (
                    "successes", "trials", "success_lower_bound", "min_success_lower_bound", "passed",
                    "failure_categories", "wall_time_s", "proof_class", "certificate_sha256",
                )
            }
    if attempt.get("publication") is not None:
        rung["published"] = True
    return rung


def compile_summary(report: Any) -> dict[str, Any]:
    """The numbers of one :class:`CompileReport` (the full report is at ``report_path``)."""

    rungs = [_rung_summary(attempt) for attempt in report.attempts]
    summary: dict[str, Any] = {
        "capability_id": report.capability_id,
        "status": report.status,
        "published": report.published,
        "error": report.error,
        "wall_time_s": _rounded(report.wall_time_s),
        "report_path": report.report_path,
        "rungs": rungs,
        "proof_class": report.proof_class,
    }
    if report.evaluator is not None:
        summary["evaluator"] = {
            "sha256": report.evaluator.sha256,
            "development_seeds": len(report.evaluator.development_seeds),
            "heldout_seeds": len(report.evaluator.heldout_seeds),
            "min_success_lower_bound": report.evaluator.min_success_lower_bound,
            "perturbations": dict(report.evaluator.perturbations),
        }
    if report.heldout_block is not None:
        block = dict(report.heldout_block)
        summary["heldout_blocks"] = {
            "blocks": block.get("blocks"),
            "count": block.get("count"),
            "skipped_blocks": [s.get("block") for s in block.get("skipped_blocks", [])],
            "reason": block.get("reason"),
        }
    if report.publication is not None:
        summary["version"] = report.publication.version
        summary["tool_name"] = report.publication.tool_name
    winner = next((r for r in rungs if r.get("published")), None)
    if winner is not None:
        summary["published_by"] = winner["backend"]
        summary["development"] = {k: winner["development"][k] for k in ("successes", "trials")} if "development" in winner else None
        summary["heldout"] = {
            "successes": winner["certificate"]["successes"],
            "trials": winner["certificate"]["trials"],
            "success_lower_bound": winner["certificate"]["success_lower_bound"],
        }
    return summary


def compile_step(
    model: FunctionalModel, registry: CapabilityRegistry, options: E2EOptions, reports_root: Path
) -> list[dict[str, Any]]:
    from .compiler import CapabilityCompiler

    compiler = CapabilityCompiler(
        registry,
        workers=options.workers,
        reports_root=reports_root,
        evaluator_options=options.evaluator_options(),
    )
    results = []
    specs = example_specs()
    for index, spec in enumerate(specs, 1):
        _progress(f"compile {index}/{len(specs)}: {spec.capability_id}")
        try:
            results.append(compile_summary(compiler.compile(spec, model)))
        except ValueError as exc:  # a caller error for this spec: record it and go on
            results.append({"capability_id": spec.capability_id, "status": "error", "published": False, "error": str(exc)})
        last = results[-1]
        _progress(f"  {last['status']}" + (f" as {last['tool_name']}" if last.get("tool_name") else ""))
    return results


def _lamps(observations: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in observations.items() if k != "joint_state"}


def _receipt_files(state_dir: Path) -> list[Path]:
    return sorted((state_dir / "receipts").glob("*.json"))


def _audit_rows(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "audit.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mcp_step(registry: CapabilityRegistry, state_dir: Path, options: E2EOptions) -> dict[str, Any]:
    """Serve the registry over MCP stdio in a subprocess and call every tool."""

    argv = [
        sys.executable, "-m", "sim2claw.capability", "serve-mcp",
        "--registry", str(registry.root), "--state-dir", str(state_dir), "--client", MCP_CLIENT_ID,
    ]
    result: dict[str, Any] = {
        "server_command": argv,
        "client_id": MCP_CLIENT_ID,
        "calls": [],
    }
    client = McpStdioClient(argv, cwd=REPO_ROOT, stderr_path=state_dir / "serve-mcp.stderr.log",
                            timeout_s=options.mcp_timeout_s)
    try:
        _mcp_session(client, state_dir, result)
    except Exception as exc:  # recorded in the summary (its checks then fail), never hidden
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["server_exit"] = client.close()
        result["non_protocol_stdout_lines"] = client.non_protocol_lines
        result["stderr_log"] = str(state_dir / "serve-mcp.stderr.log")
    return result


def _mcp_session(client: McpStdioClient, state_dir: Path, result: dict[str, Any]) -> None:
    """initialize, tools/list, tools/call for every tool, then one physical request."""

    from .gateway.service import PHYSICAL_REFUSAL

    response, round_trip = client.request(
        "initialize",
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "sim2claw-capability-e2e", "version": "1"},
        },
    )
    init = response.get("result", {})
    result["initialize"] = {
        "protocol_version": init.get("protocolVersion"),
        "server_info": init.get("serverInfo"),
        "capabilities": init.get("capabilities"),
        "server_ready_s": _rounded(time.perf_counter() - client.started),
        "round_trip_s": _rounded(round_trip, 4),
        "error": response.get("error"),
    }
    client.notify("notifications/initialized")
    response, round_trip = client.request("tools/list")
    tools = response.get("result", {}).get("tools", [])
    result["tools_list"] = {
        "round_trip_s": _rounded(round_trip, 4),
        "tools": [
            {
                "name": tool["name"],
                "title": tool.get("title"),
                "capability_id": tool.get("_meta", {}).get("sim2claw/capability_id"),
                "version": tool.get("_meta", {}).get("version"),
                "description_facts": tool.get("description", "").splitlines()[-1:],
                "input_tiers": tool.get("inputSchema", {}).get("properties", {}).get("tier", {}).get("enum"),
            }
            for tool in tools
        ],
        "error": response.get("error"),
    }
    for tool in tools:
        _progress(f"MCP tools/call {tool['name']}")
        response, round_trip = client.request("tools/call", {"name": tool["name"], "arguments": {}})
        outcome = response.get("result", {}).get("structuredContent") or {}
        result["calls"].append(
            {
                "tool_name": tool["name"],
                "capability_id": outcome.get("capability_id"),
                "version": outcome.get("version"),
                "tier": outcome.get("tier"),
                "success": outcome.get("success"),
                "is_error": response.get("result", {}).get("isError"),
                "message": outcome.get("message"),
                "lamps_before": _lamps(outcome.get("observations_before", {})),
                "lamps_after": _lamps(outcome.get("observations_after", {})),
                "duration_s": _rounded(outcome.get("duration_s"), 4),
                "round_trip_s": _rounded(round_trip, 4),
                "receipt_path": outcome.get("receipt_path"),
                "proof_class": outcome.get("proof_class"),
                "rpc_error": response.get("error"),
            }
        )
    if tools:
        target = tools[0]["name"]
        _progress(f"MCP tools/call {target} with tier=physical (must be refused)")
        receipts_before = len(_receipt_files(state_dir))
        audit_before = len(_audit_rows(state_dir))
        response, round_trip = client.request("tools/call", {"name": target, "arguments": {"tier": "physical"}})
        outcome = response.get("result", {}).get("structuredContent") or {}
        receipts_after = len(_receipt_files(state_dir))
        new_audit = _audit_rows(state_dir)[audit_before:]
        executed = bool(
            receipts_after != receipts_before
            or outcome.get("observations_before")
            or outcome.get("observations_after")
            or outcome.get("receipt_path")
            or any(row.get("status") in ("ok", "failed") for row in new_audit)
        )
        result["physical_request"] = {
            "tool_name": target,
            "arguments": {"tier": "physical"},
            "success": outcome.get("success"),
            "is_error": response.get("result", {}).get("isError"),
            "tier": outcome.get("tier"),
            "refusal": outcome.get("message"),
            "refusal_matches_gateway": outcome.get("message") == PHYSICAL_REFUSAL,
            "executed": executed,
            "receipts_written": receipts_after - receipts_before,
            "duration_s": outcome.get("duration_s"),
            "round_trip_s": _rounded(round_trip, 4),
            "audit": [
                {k: row.get(k) for k in ("status", "tier", "message", "receipt_path", "tool_name")}
                for row in new_audit
            ],
            "proof_class": outcome.get("proof_class"),
            "rpc_error": response.get("error"),
        }


def receipts_step(state_dir: Path) -> dict[str, Any]:
    receipts = []
    for path in _receipt_files(state_dir):
        payload = json.loads(path.read_text())
        outcome = payload.get("outcome", {})
        receipts.append(
            {
                "path": str(path),
                "tool_name": payload.get("tool_name"),
                "client_id": payload.get("client_id"),
                "tier": outcome.get("tier"),
                "success": outcome.get("success"),
                "duration_s": _rounded(outcome.get("duration_s"), 4),
                "program_sha256": payload.get("program_sha256"),
                "certificate_sha256": payload.get("certificate_sha256"),
                "proof_class": payload.get("proof_class"),
            }
        )
    rows = _audit_rows(state_dir)
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[row.get("status", "?")] = statuses.get(row.get("status", "?"), 0) + 1
    return {
        "receipts": receipts,
        "audit_log": str(state_dir / "audit.jsonl"),
        "audit_rows": len(rows),
        "audit_statuses": dict(sorted(statuses.items())),
    }


def _spec_by_id(capability_id: str) -> CapabilitySpec:
    for spec in example_specs():
        if spec.capability_id == capability_id:
            return spec
    raise ValueError(f"no built-in spec {capability_id!r}; see `sim2claw capability specs`")


def moveit_step(model: FunctionalModel, run_dir: Path, options: E2EOptions) -> dict[str, Any]:
    """Compile one spec with the MoveIt rung first, against a live MoveIt stack."""

    from .backends import AgentProgramBackend, ClassicalBackend, LearnedPolicyBackend, RLBackend
    from .compiler import CapabilityCompiler, make_executor
    from .ledger import ledger_path_for
    from .gateway import CapabilityGatewayService, GatewayPolicy
    from .ros.launchers import LaunchError, MoveItStack

    spec = _spec_by_id(options.moveit_spec)
    base = run_dir / "moveit"
    # Its own generated config directory: the config paths on the processes'
    # command lines are what teardown recognises this run's processes by.
    stack = MoveItStack(base / "launch_moveit.log", workcell="lab", arm="left", out_dir=base / "moveit-config")
    result: dict[str, Any] = {"spec": spec.capability_id, "workcell": "lab", "arm": "left", "status": "error"}
    try:
        _progress(f"MoveIt: launching ros2/launch_moveit.sh --workcell lab on port {stack.port}, domain {stack.domain}")
        result["stack"] = stack.start()
        _progress(f"MoveIt: ready in {result['stack']['ready_s']} s; compiling {spec.capability_id} with classical[moveit] first")
        # A registry of its own (with its own certification ledger, which is
        # bound to the registry): the main registry's tools never depend on a
        # live MoveIt bridge, and nothing certified here is published there.
        registry = CapabilityRegistry(base / "registry")
        result["registry"] = str(registry.root)
        result["ledger"] = str(ledger_path_for(registry.root))
        ladder = [
            ClassicalBackend("moveit", moveit_url=stack.url),
            ClassicalBackend("mujoco"),
            AgentProgramBackend(),
            LearnedPolicyBackend(),
            RLBackend(),
        ]
        compiler = CapabilityCompiler(
            registry,
            backends=ladder,
            workers=options.workers,
            reports_root=base / "compile-reports",
            evaluator_options=options.evaluator_options(),
        )
        compiled = compile_summary(compiler.compile(spec, model))
        result["compile"] = compiled
        rung = next((r for r in compiled["rungs"] if r["backend"] == "classical[moveit]"), {})
        result["moveit_rung"] = rung
        result["status"] = "published" if rung.get("published") else "not_published"
        if rung.get("published"):
            service = CapabilityGatewayService(
                registry, make_executor(registry=registry), GatewayPolicy.local_default(),
                receipts_root=base / "gateway" / "receipts", audit_log=base / "gateway" / "audit.jsonl",
            )
            started = time.perf_counter()
            call = service.call(MCP_CLIENT_ID, compiled["tool_name"], {})
            result["invocation"] = {
                "tool_name": compiled["tool_name"],
                "success": call.outcome.success,
                "message": call.outcome.message,
                "lamps_after": _lamps(call.outcome.observations_after),
                "duration_s": _rounded(call.outcome.duration_s, 4),
                "wall_s": _rounded(time.perf_counter() - started, 4),
                "receipt_path": call.outcome.receipt_path,
                "proof_class": call.outcome.proof_class,
            }
    except LaunchError as exc:
        result["status"] = "launch_failed"
        result["error"] = str(exc)
    except Exception as exc:  # recorded, never faked: the stack is still stopped below
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _progress("MoveIt: stopping the stack")
        result["teardown"] = stack.stop()
    return result


def ros_sim_step(run_dir: Path) -> dict[str, Any]:
    """Launch the sim node, read one joint state and the lamps, stop it."""

    from .ros.launchers import LaunchError, SimNode
    from .ros.sim_endpoints import ARM_JOINT_NAMES

    base = run_dir / "ros-sim"
    node = SimNode(base / "launch_sim.log", ros_log_dir=base / "ros_logs")
    result: dict[str, Any] = {"status": "error"}
    try:
        _progress(f"ROS sim: launching ros2/launch_sim.sh on domain {node.domain}")
        result["launch"] = node.start()
        _progress("ROS sim: reading one joint state and the lamps through rclpy (pixi sim env)")
        probe = node.probe(timeout_s=60.0, cwd=base)
        result["probe"] = probe
        joint_state = probe.get("joint_state") or {}
        lamps = (probe.get("lamps") or {}).get("value")
        last = probe.get("last_joint_state_stamp_s")
        result["node_stepping"] = last is not None and last > float(joint_state.get("stamp_s", 0.0))
        ok = (
            probe.get("exit_code") == 0
            and tuple(joint_state.get("names", ())) == ARM_JOINT_NAMES
            and isinstance(lamps, dict)
            and set(lamps) == {"lamp_a", "lamp_b", "lamp_c"}
            and result["node_stepping"]
        )
        result["status"] = "ok" if ok else "probe_failed"
    except LaunchError as exc:
        result["status"] = "launch_failed"
        result["error"] = str(exc)
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _progress("ROS sim: stopping the node")
        result["teardown"] = node.stop()
    return result


# --------------------------------------------------------------------------
# Artifacts and checks
# --------------------------------------------------------------------------


def _proof_classes(value: Any) -> Iterable[Any]:
    """Every ``proof_class`` value anywhere in a JSON document."""

    if isinstance(value, dict):
        for key, item in value.items():
            if key == "proof_class":
                yield item
            yield from _proof_classes(item)
    elif isinstance(value, list):
        for item in value:
            yield from _proof_classes(item)


RESULT_KINDS = ("functional_model", "compile_report", "receipt", "registry_certificate")


def artifact_index(run_dir: Path) -> list[dict[str, Any]]:
    """Every JSON file under ``run_dir`` with its kind and proof-class labels.

    Result-bearing kinds (:data:`RESULT_KINDS`: the functional model, compile
    reports, invocation receipts and certificates) carry a top-level
    ``proof_class``; ``proof_class_labels`` lists every label found anywhere
    in the file.
    """

    index = []
    for path in sorted(run_dir.rglob("*.json")):
        if path.name == SUMMARY_NAME and path.parent == run_dir:
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        relative = path.relative_to(run_dir)
        kind = (
            "functional_model" if path.name == "functional-model.json"
            else "compile_report" if "compile-reports" in relative.parts
            else "receipt" if "receipts" in relative.parts
            else f"registry_{path.stem}" if "registry" in relative.parts
            else "other"
        )
        entry: dict[str, Any] = {
            "path": str(relative),
            "kind": kind,
            "proof_class_labels": sorted({str(v) for v in _proof_classes(payload)}),
        }
        if isinstance(payload, dict) and "proof_class" in payload:  # never a None label
            entry["proof_class"] = payload["proof_class"]
        index.append(entry)
    return index


def _checks(summary: Mapping[str, Any], options: E2EOptions) -> dict[str, bool]:
    compiled = summary.get("compile", [])
    feasible = [c for c in compiled if c["capability_id"] != IMPOSSIBLE_SPEC]
    impossible = [c for c in compiled if c["capability_id"] == IMPOSSIBLE_SPEC]
    published_tools = sorted(row["tool_name"] for row in summary.get("published", []))
    mcp = summary.get("mcp", {})
    listed = sorted(t["name"] for t in mcp.get("tools_list", {}).get("tools", []))
    calls = mcp.get("calls", [])
    physical = mcp.get("physical_request", {})
    artifacts = summary.get("artifacts", [])
    checks = {
        "functional_model_written": Path(summary["discovery"]["path"]).is_file(),
        "feasible_specs_published": bool(feasible) and all(c["published"] for c in feasible),
        "impossible_spec_not_published": bool(impossible) and not any(c["published"] for c in impossible),
        "mcp_lists_every_published_tool": bool(published_tools) and listed == published_tools,
        "mcp_calls_succeeded": len(calls) == len(published_tools) and all(c["success"] for c in calls),
        "physical_request_refused_without_execution": (
            physical.get("success") is False
            and physical.get("refusal_matches_gateway") is True
            and physical.get("executed") is False
        ),
        "mcp_stdout_protocol_only": not mcp.get("non_protocol_stdout_lines"),
        "receipts_for_every_call": len(summary.get("receipts", {}).get("receipts", [])) == len(calls),
        "proof_class_simulation_everywhere": (
            all(label == PROOF_CLASS_SIMULATION for a in artifacts for label in a["proof_class_labels"])
            and all(a.get("proof_class") == PROOF_CLASS_SIMULATION for a in artifacts if a["kind"] in RESULT_KINDS)
            and all(c.get("proof_class") == PROOF_CLASS_SIMULATION for c in calls)
            and physical.get("proof_class") == PROOF_CLASS_SIMULATION
        ),
    }
    moveit = summary.get("moveit", {})
    if moveit.get("status") not in ("not_requested", "skipped"):
        teardown = moveit.get("teardown", {})
        rung = moveit.get("moveit_rung", {})
        checks["moveit_rung_ran"] = bool(rung.get("available")) and "development" in rung
        checks["moveit_stack_stopped"] = teardown.get("stopped") is True and not teardown.get("processes_left")
    ros_sim = summary.get("ros_sim", {})
    if ros_sim.get("status") not in ("not_requested", "skipped"):
        teardown = ros_sim.get("teardown", {})
        checks["ros_sim_probe_read"] = ros_sim.get("status") == "ok"
        checks["ros_sim_node_stopped"] = teardown.get("stopped") is True and not teardown.get("processes_left")
    return checks


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, cwd=REPO_ROOT, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _environment() -> dict[str, Any]:
    import mujoco
    import numpy

    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "mujoco": mujoco.__version__,
        "numpy": numpy.__version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------


def _skipped(requested: bool, options: E2EOptions) -> dict[str, Any] | None:
    if options.skip_ros:
        return {"status": "skipped", "reason": "--skip-ros"}
    if not requested:
        return {"status": "not_requested"}
    return None


def run(options: E2EOptions) -> dict[str, Any]:
    """Run the demonstration; write and return the summary."""

    run_dir = Path(options.out_dir)
    if options.moveit and not options.skip_ros:
        _spec_by_id(options.moveit_spec)  # a caller error, before anything runs
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"{run_dir} is not empty: every run gets a fresh registry")
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    registry = CapabilityRegistry(run_dir / "registry")
    state_dir = run_dir / "gateway"
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "proof_class": PROOF_CLASS_SIMULATION,
        "authority": "simulation tier only; no camera, serial port, servo or physical motion",
        "run_dir": str(run_dir),
        "started_at": started_at,
        "settings": {
            "development": options.development,
            "heldout": options.heldout,
            "threshold": options.threshold,
            "workers": options.workers,
            "discovery": {"seed": options.discovery_seed, "presses": options.presses, "slides": options.slides},
            "moveit": options.moveit and not options.skip_ros,
            "ros_sim": options.ros_sim and not options.skip_ros,
            "skip_ros": options.skip_ros,
            "moveit_spec": options.moveit_spec,
        },
        "environment": _environment(),
    }

    _progress(f"discover: acting on the capability lab panel ({options.workers} workers)")
    model, summary["discovery"] = discover_step(options, run_dir)
    _progress(f"discover: {summary['discovery']['trials']} trials in {summary['discovery']['wall_time_s']} s")

    compile_started = time.perf_counter()
    summary["compile"] = compile_step(model, registry, options, run_dir / "compile-reports")
    summary["compile_wall_time_s"] = _rounded(time.perf_counter() - compile_started)
    summary["published"] = list_rows(registry)

    _progress("MCP: serving the registry over stdio")
    summary["mcp"] = mcp_step(registry, state_dir, options)
    summary["receipts"] = receipts_step(state_dir)

    summary["moveit"] = _skipped(options.moveit, options) or moveit_step(model, run_dir, options)
    summary["ros_sim"] = _skipped(options.ros_sim, options) or ros_sim_step(run_dir)

    summary["deferred"] = list(DEFERRED)
    summary["artifacts"] = artifact_index(run_dir)
    summary["wall_time_s"] = _rounded(time.perf_counter() - started)
    summary["finished_at"] = datetime.now(UTC).isoformat()
    summary["checks"] = _checks(summary, options)
    summary["ok"] = all(summary["checks"].values())
    summary["summary_path"] = str(run_dir / SUMMARY_NAME)
    write_json_atomic(run_dir / SUMMARY_NAME, summary)
    return summary


def format_summary(summary: Mapping[str, Any]) -> str:
    """A short human-readable digest of ``summary``."""

    lines = []
    d = summary["discovery"]
    lines.append(f"discovery: {d['trials']} trials, {d['wall_time_s']} s, {d['workers']} workers, model {d['model_sha256'][:12]}")
    for element in d["elements"]:
        effects = ", ".join(f"{e['channel']}:{e['kind']}({e['confidence']})" for e in element["effects"])
        lines.append(f"  {element['element_id']} {element['action']}: {effects}")
    for c in summary["compile"]:
        if c.get("published"):
            dev, held = c.get("development") or {}, c["heldout"]
            lines.append(
                f"{c['capability_id']}: published {c['tool_name']} by {c['published_by']}; development "
                f"{dev.get('successes')}/{dev.get('trials')}, held-out {held['successes']}/{held['trials']}, "
                f"Wilson LB {held['success_lower_bound']:.3f} ({c['wall_time_s']} s)"
            )
        else:
            lines.append(f"{c['capability_id']}: {c['status']}")
    mcp = summary["mcp"]
    for call in mcp.get("calls", []):
        lines.append(f"MCP {call['tool_name']}: success={call['success']} {call['duration_s']} s (round trip {call['round_trip_s']} s)")
    physical = mcp.get("physical_request", {})
    lines.append(f"MCP physical request: success={physical.get('success')} executed={physical.get('executed')}: {physical.get('refusal')}")
    for key in ("moveit", "ros_sim"):
        lines.append(f"{key}: {summary[key].get('status')}")
    lines.append(f"checks: {'all passed' if summary['ok'] else [k for k, v in summary['checks'].items() if not v]}")
    lines.append(f"summary: {summary['summary_path']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/capability_e2e.py",
        description="End-to-end demonstration of the capability stack (simulation tier only).",
    )
    parser.add_argument("--out", type=Path, default=None, help="run directory (default runs/capability-e2e-<utc>)")
    parser.add_argument("--development", type=int, default=5, help="development seeds per rung (default 5)")
    parser.add_argument("--heldout", type=int, default=20, help="held-out certification seeds (default 20)")
    parser.add_argument("--threshold", type=float, default=0.8, help="minimum Wilson lower bound (default 0.8)")
    parser.add_argument("--workers", type=int, default=4, help="worker processes for discovery and trials (default 4)")
    parser.add_argument("--discovery-seed", type=int, default=0)
    parser.add_argument("--presses", type=int, default=3, help="press trials per element (default 3)")
    parser.add_argument("--slides", type=int, default=2, help="slide trials per direction (default 2)")
    parser.add_argument("--moveit", action="store_true", help="also compile one spec with the MoveIt 2 rung first")
    parser.add_argument("--moveit-spec", default=DEFAULT_MOVEIT_SPEC, help=f"spec for --moveit (default {DEFAULT_MOVEIT_SPEC})")
    parser.add_argument("--ros-sim", action="store_true", help="also launch the ROS 2 sim node and read it")
    parser.add_argument("--skip-ros", action="store_true", help="never launch ROS (overrides --moveit and --ros-sim)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    options = E2EOptions(
        out_dir=args.out or default_out_dir(),
        development=args.development,
        heldout=args.heldout,
        threshold=args.threshold,
        workers=args.workers,
        discovery_seed=args.discovery_seed,
        presses=args.presses,
        slides=args.slides,
        moveit=args.moveit,
        ros_sim=args.ros_sim,
        skip_ros=args.skip_ros,
        moveit_spec=args.moveit_spec,
    )
    try:
        summary = run(options)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return 2
    print(format_summary(summary), file=sys.stderr, flush=True)
    print(json.dumps({"summary_path": summary["summary_path"], "ok": summary["ok"]}), flush=True)
    return 0 if summary["ok"] else 1


__all__ = [
    "DEFERRED",
    "E2EOptions",
    "IMPOSSIBLE_SPEC",
    "McpStdioClient",
    "RESULT_KINDS",
    "SUMMARY_SCHEMA",
    "artifact_index",
    "build_parser",
    "compile_summary",
    "format_summary",
    "main",
    "run",
]
