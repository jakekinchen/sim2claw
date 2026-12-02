"""Command line for the capability stack (simulation tier only).

``python -m sim2claw.capability`` and ``sim2claw capability`` run the same
entry point. Results are JSON on stdout (``list`` prints a table unless
``--json``); progress and diagnostics go to stderr. Nothing here requests the
physical tier: a call that asks for it is refused by the gateway with a
pointer to the reviewed physical gateway procedures.

Exit codes: 0 success, 1 failure of the requested work (a capability that did
not certify, an invocation that ran and failed), 2 caller error (bad
arguments, unknown tool), 3 refused by policy (including a physical request),
75 never used here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..paths import REPO_ROOT
from .registry import CapabilityRegistry, default_registry_root
from .spec import CapabilitySpec, FunctionalModel, PhysicalTierRefused

DEFAULT_MODEL_PATH = REPO_ROOT / "outputs" / "capability-model" / "functional-model.json"
DEFAULT_STATE_DIR = REPO_ROOT / "runs" / "capability-gateway"
LAB_ID = "capability_lab_v1"

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_REFUSED = 0, 1, 2, 3


class UsageError(Exception):
    """A caller mistake; reported as JSON with exit code 2."""


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _emit(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


# -- built-in example specs -------------------------------------------------


def _spec(capability_id: str, title: str, description: str, goal: Mapping[str, Any]) -> CapabilitySpec:
    return CapabilitySpec(
        capability_id=capability_id,
        title=title,
        description=description,
        goal=dict(goal),
        workcell_id=LAB_ID,
    )


def example_specs() -> list[CapabilitySpec]:
    """The panel-lamp specs. The last one is deliberately impossible."""

    return [
        _spec(
            "panel.lamp_b.turn_on", "Turn on lamp B",
            "Operate the interface panel so that lamp B is lit.",
            {"kind": "observable_equals", "channel": "lamp_b", "value": True},
        ),
        _spec(
            "panel.lamp_c.turn_on", "Turn on lamp C",
            "Operate the interface panel so that lamp C is lit.",
            {"kind": "observable_equals", "channel": "lamp_c", "value": True},
        ),
        _spec(
            "panel.lamp_c.turn_off", "Turn off lamp C",
            "Operate the interface panel so that lamp C is dark.",
            {"kind": "observable_equals", "channel": "lamp_c", "value": False},
        ),
        _spec(
            "panel.lamp_a.pulse", "Pulse lamp A",
            "Operate the interface panel so that lamp A lights at some point.",
            {"kind": "observable_pulse", "channel": "lamp_a"},
        ),
        _spec(
            "panel.lamp_a.turn_on", "Hold lamp A on (impossible example)",
            "Leave lamp A lit. Lamp A is momentary, so no program can hold it on: "
            "this spec exists to show a capability failing every rung with reasons.",
            {"kind": "observable_equals", "channel": "lamp_a", "value": True},
        ),
    ]


# -- helpers ------------------------------------------------------------------


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UsageError(f"{what} file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise UsageError(f"{what} file {path} is not valid JSON: {exc}") from None


def _registry(args: argparse.Namespace) -> CapabilityRegistry:
    root = getattr(args, "registry", None)
    return CapabilityRegistry(Path(root) if root else default_registry_root())


def _evaluator_options(args: argparse.Namespace) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if args.development is not None:
        options["development"] = args.development
    if args.heldout is not None:
        options["heldout"] = args.heldout
    if args.threshold is not None:
        options["min_success_lower_bound"] = args.threshold
    return options


def _compiler(args: argparse.Namespace, registry: CapabilityRegistry):
    from .compiler import DEFAULT_REPORTS_ROOT, CapabilityCompiler

    kwargs: dict[str, Any] = {"evaluator_options": _evaluator_options(args)}
    if args.workers is not None:
        kwargs["workers"] = args.workers
    reports = getattr(args, "reports_root", None)
    kwargs["reports_root"] = Path(reports) if reports else DEFAULT_REPORTS_ROOT
    try:
        return CapabilityCompiler(registry, **kwargs)
    except ValueError as exc:
        raise UsageError(str(exc)) from None


def summarize_report(report: Any) -> dict[str, Any]:
    """A short, JSON-ready view of a :class:`CompileReport` (full one is at ``report_path``)."""

    rungs = [
        {
            "backend": attempt.get("backend"),
            "outcome": attempt.get("outcome"),
        }
        for attempt in report.attempts
    ]
    summary: dict[str, Any] = {
        "capability_id": report.capability_id,
        "status": report.status,
        "published": report.published,
        "proof_class": report.proof_class,
        "wall_time_s": round(report.wall_time_s, 3),
        "report_path": report.report_path,
        "error": report.error,
        "rungs": rungs,
    }
    if report.publication is not None:
        summary["version"] = report.publication.version
        summary["tool_name"] = report.publication.tool_name
    if report.certificate is not None:
        summary["certificate"] = {
            "backend_id": report.certificate.backend_id,
            "successes": report.certificate.successes,
            "trials": len(report.certificate.trials),
            "success_lower_bound": round(report.certificate.success_lower_bound, 6),
            "passed": report.certificate.passed,
        }
    return summary


def list_rows(registry: CapabilityRegistry) -> list[dict[str, Any]]:
    rows = []
    for entry in registry.active_entries():
        cert = entry.certificate
        rows.append(
            {
                "capability_id": entry.spec.capability_id,
                "tool_name": entry.publication.tool_name,
                "version": entry.publication.version,
                "title": entry.spec.title,
                "backend_id": cert.backend_id,
                "successes": cert.successes,
                "trials": len(cert.trials),
                "success_lower_bound": round(cert.success_lower_bound, 6),
                "tiers": list(entry.publication.allowed_tiers),
                "proof_class": cert.proof_class,
            }
        )
    return rows


def _format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return "no published capabilities"
    header = ("tool", "version", "backend", "held-out", "lower bound")
    body = [
        (r["tool_name"], r["version"], r["backend_id"], f"{r['successes']}/{r['trials']}", f"{r['success_lower_bound']:.3f}")
        for r in rows
    ]
    widths = [max(len(str(line[i])) for line in [header, *body]) for i in range(len(header))]
    return "\n".join(
        "  ".join(str(cell).ljust(width) for cell, width in zip(line, widths)).rstrip() for line in [header, *body]
    )


def _write_model(model: FunctionalModel, path: Path) -> Path:
    from .identity import write_json_atomic

    write_json_atomic(path, model.to_json())
    return path


def _model_summary(model: FunctionalModel, report: Any | None, path: Path | None) -> dict[str, Any]:
    return {
        "model_id": model.model_id,
        "model_sha256": model.sha256,
        "workcell_id": model.workcell_id,
        "observable_channels": list(model.observable_channels),
        "elements": [
            {
                "element_id": element.candidate.element_id,
                "action": element.action.kind,
                "effects": [
                    {"channel": e.channel, "kind": e.kind, "confidence": round(e.confidence, 3), "trials": e.trials}
                    for e in element.effects
                ],
            }
            for element in model.elements
        ],
        "proof_class": model.proof_class,
        "wall_time_s": None if report is None else round(report.wall_time_s, 3),
        "workers": None if report is None else report.workers,
        "path": None if path is None else str(path),
    }


def _discover(args: argparse.Namespace) -> tuple[FunctionalModel, Any]:
    from .functional import discover_with_report
    from .lab import CapabilityLab

    try:
        return discover_with_report(
            CapabilityLab,
            seed=args.seed,
            presses=args.presses,
            slides_per_direction=args.slides,
            workers=args.workers if args.workers is not None else 4,
        )
    except ValueError as exc:
        raise UsageError(str(exc)) from None


def _service(args: argparse.Namespace, registry: CapabilityRegistry):
    from .compiler import make_executor
    from .gateway import CapabilityGatewayService, GatewayPolicy

    if getattr(args, "policy", None):
        policy = GatewayPolicy.from_json(_read_json(Path(args.policy), "policy"))
    else:
        policy = GatewayPolicy.local_default()
    state = Path(args.state_dir) if getattr(args, "state_dir", None) else DEFAULT_STATE_DIR
    return CapabilityGatewayService(
        registry,
        make_executor(registry=registry),
        policy,
        receipts_root=state / "receipts",
        audit_log=state / "audit.jsonl",
    )


# -- commands -----------------------------------------------------------------


def cmd_specs(args: argparse.Namespace) -> int:
    _emit({"proof_class": "simulation", "specs": [spec.to_json() for spec in example_specs()]})
    return EXIT_OK


def cmd_discover(args: argparse.Namespace) -> int:
    out = Path(args.out) if args.out else DEFAULT_MODEL_PATH
    _progress(f"discovering the capability lab functional model ({args.workers or 4} workers)")
    model, report = _discover(args)
    _write_model(model, out)
    _progress(f"wrote {out}")
    _emit(_model_summary(model, report, out))
    return EXIT_OK


def cmd_compile(args: argparse.Namespace) -> int:
    try:
        spec = CapabilitySpec.from_json(_read_json(Path(args.spec), "spec"))
        model = FunctionalModel.from_json(_read_json(Path(args.model), "model"))
    except UsageError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise UsageError(f"invalid spec or model: {type(exc).__name__}: {exc}") from None
    registry = _registry(args)
    compiler = _compiler(args, registry)
    _progress(f"compiling {spec.capability_id} into {registry.root}")
    try:
        report = compiler.compile(spec, model)
    except PhysicalTierRefused as exc:
        _emit({"capability_id": spec.capability_id, "error": str(exc), "published": False})
        return EXIT_REFUSED
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    _emit(summarize_report(report))
    return EXIT_OK if report.published else EXIT_FAILED


def cmd_list(args: argparse.Namespace) -> int:
    rows = list_rows(_registry(args))
    if args.json:
        _emit({"registry": str(_registry(args).root), "proof_class": "simulation", "capabilities": rows})
    else:
        print(_format_table(rows))
    return EXIT_OK


def cmd_invoke(args: argparse.Namespace) -> int:
    from .gateway import InvalidArgumentsError, ToolUnavailableError, UnknownToolError

    try:
        arguments = json.loads(args.args)
    except json.JSONDecodeError as exc:
        raise UsageError(f"--args is not valid JSON: {exc}") from None
    if not isinstance(arguments, dict):
        raise UsageError("--args must be a JSON object")
    service = _service(args, _registry(args))
    try:
        result = service.call(args.client, args.tool_name, arguments)
    except ToolUnavailableError as exc:  # fails closed (see the gateway)
        _emit({"error": str(exc)})
        return EXIT_REFUSED
    except UnknownToolError:
        raise UsageError(f"unknown tool: {args.tool_name}") from None
    except InvalidArgumentsError as exc:
        raise UsageError(f"invalid arguments: {exc}") from None
    _emit(result.outcome.to_json())
    if result.kind == "refused":
        return EXIT_REFUSED
    return EXIT_OK if result.outcome.success else EXIT_FAILED


def cmd_serve_mcp(args: argparse.Namespace) -> int:
    from .gateway.mcp_stdio import serve

    service = _service(args, _registry(args))
    _progress(f"MCP gateway on stdio for client {args.client!r} (registry {service.registry.root})")
    serve(service, client_id=args.client)
    return EXIT_OK


def cmd_serve_rest(args: argparse.Namespace) -> int:
    from .gateway.rest import make_server

    service = _service(args, _registry(args))
    server = make_server(service, "127.0.0.1", args.port, client_id=args.client)
    host, port = server.server_address[:2]
    _emit({"url": f"http://{host}:{port}", "port": port, "client": args.client})
    _progress(
        f"REST gateway listening on loopback for client {args.client!r} only "
        "(an X-Sim2claw-Client header naming another client is refused); Ctrl-C to stop"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return EXIT_OK


def cmd_demo(args: argparse.Namespace) -> int:
    registry = _registry(args)
    out = Path(args.out) if args.out else DEFAULT_MODEL_PATH
    _progress("demo 1/3: discovering the panel by acting on it")
    model, report = _discover(args)
    _write_model(model, out)
    compiler = _compiler(args, registry)
    results = []
    specs = example_specs()
    for index, spec in enumerate(specs, 1):
        _progress(f"demo 2/3: compiling {spec.capability_id} ({index}/{len(specs)})")
        try:
            results.append(summarize_report(compiler.compile(spec, model)))
        except ValueError as exc:  # a caller error for this spec: record it and go on
            _progress(f"demo: {spec.capability_id} was not compiled: {exc}")
            results.append(
                {"capability_id": spec.capability_id, "status": "error", "published": False, "error": str(exc)}
            )
    _progress("demo 3/3: listing published capabilities")
    _emit(
        {
            "proof_class": "simulation",
            "registry": str(registry.root),
            "discovery": _model_summary(model, report, out),
            "compiled": results,
            "published": list_rows(registry),
            "failed": [r["capability_id"] for r in results if not r["published"]],
            "errors": [r["capability_id"] for r in results if r["status"] == "error"],
        }
    )
    return EXIT_USAGE if any(r["status"] == "error" for r in results) else EXIT_OK


# -- parser ---------------------------------------------------------------------


def _add_registry(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--registry", type=Path, default=None,
        help="registry root (default: $SIM2CLAW_CAPABILITY_REGISTRY or outputs/capability-registry)",
    )


def _add_discovery(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", type=int, default=None, help="parallel worker processes")
    parser.add_argument("--seed", type=int, default=0, help="discovery seed")
    parser.add_argument("--presses", type=int, default=3, help="press trials per element")
    parser.add_argument("--slides", type=int, default=2, help="slide trials per direction")


def _add_compile_options(parser: argparse.ArgumentParser) -> None:
    # The certification bar is for humans: the Kinex compile tool does not pass
    # it, and within a major the registry refuses a bar weaker than the latest
    # active version's (fewer held-out seeds or a lower threshold).
    parser.add_argument("--development", type=int, default=None, help="development seeds (default 5)")
    parser.add_argument(
        "--heldout", type=int, default=None,
        help="held-out certification seeds (default 20; not below the published version's in its major)",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="minimum Wilson lower bound (default 0.8; not below the published version's in its major)",
    )
    parser.add_argument("--reports-root", type=Path, default=None, help="where compile reports are written")


def _add_gateway(parser: argparse.ArgumentParser) -> None:
    _add_registry(parser)
    parser.add_argument("--client", default="local", help="gateway client id (default local)")
    parser.add_argument("--policy", type=Path, default=None, help="gateway policy JSON (default: local client, all, simulation)")
    parser.add_argument("--state-dir", type=Path, default=None, help="receipts and audit log (default runs/capability-gateway)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim2claw capability",
        description="Discover, compile, list and invoke certified capabilities (simulation tier only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("discover", help="act on the capability lab and write a functional model")
    p.add_argument("--out", type=Path, default=None, help=f"model path (default {DEFAULT_MODEL_PATH.relative_to(REPO_ROOT)})")
    _add_discovery(p)
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("compile", help="compile a spec against a functional model and publish if certified")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--workers", type=int, default=None)
    _add_registry(p)
    _add_compile_options(p)
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("list", help="list published capabilities")
    _add_registry(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("invoke", help="run a published capability in simulation through the gateway")
    p.add_argument("tool_name")
    p.add_argument("--args", default="{}", help="JSON object of tool arguments")
    _add_gateway(p)
    p.set_defaults(func=cmd_invoke)

    p = sub.add_parser("serve-mcp", help="serve the gateway as MCP over stdio")
    _add_gateway(p)
    p.set_defaults(func=cmd_serve_mcp)

    p = sub.add_parser("serve-rest", help="serve the gateway on loopback HTTP for one client")
    _add_gateway(p)
    p.add_argument("--port", type=int, default=0, help="port (default: any free port)")
    p.set_defaults(func=cmd_serve_rest)

    p = sub.add_parser("specs", help="print the built-in example specs")
    p.set_defaults(func=cmd_specs)

    p = sub.add_parser("demo", help="discover, compile the built-in specs and list the result")
    p.add_argument("--out", type=Path, default=None, help="where to write the functional model")
    _add_discovery(p)
    _add_registry(p)
    _add_compile_options(p)
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    try:
        return int(args.func(args))
    except UsageError as exc:
        _emit({"error": str(exc)})
        return EXIT_USAGE


__all__ = ["build_parser", "example_specs", "list_rows", "main", "summarize_report"]
