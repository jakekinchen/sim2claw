from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from sim2claw.capability.gateway import (
    UnsupportedSchemaError,
    CapabilityGatewayService,
    GatewayPolicy,
    InvalidArgumentsError,
    UnknownToolError,
)
from sim2claw.capability.gateway.mcp_stdio import serve
from sim2claw.capability.gateway.rest import make_server
from sim2claw.capability.gateway.service import PHYSICAL_REFUSAL
from sim2claw.capability.registry import CapabilityRegistry
from sim2claw.capability.spec import CapabilitySpec

from test_capability_foundation import _certified, _spec

SCHEMA = {
    "type": "object",
    "properties": {"count": {"type": "integer", "minimum": 1}},
    "required": ["count"],
    "additionalProperties": False,
}


class FakeExecutor:
    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    def __call__(self, program, spec, *, seed, arguments):
        self.calls.append((spec.capability_id, seed, dict(arguments)))
        if self.fail:
            raise RuntimeError("boom")
        return True, "done", {"lamp_b": False}, {"lamp_b": True}, 1.5


def _publish(registry: CapabilityRegistry, spec: CapabilitySpec, version=None):
    evaluator, certificate, program = _certified(registry, spec)
    return registry.publish(spec, evaluator, certificate, program, version=version)


@pytest.fixture
def env(tmp_path):
    registry = CapabilityRegistry(tmp_path / "registry")
    _publish(registry, _spec(input_schema=SCHEMA))
    _publish(
        registry,
        _spec(capability_id="panel.lamp_a.turn_on", title="Turn on lamp A",
              goal={"kind": "observable_equals", "channel": "lamp_a", "value": True}),
    )
    return registry, tmp_path


def _service(env, policy=None, executor=None):
    registry, tmp = env
    executor = executor or FakeExecutor()
    service = CapabilityGatewayService(
        registry, executor, policy or GatewayPolicy.local_default(),
        receipts_root=tmp / "receipts", audit_log=tmp / "audit" / "audit.jsonl",
    )
    return service, executor


def _audit(env):
    path = env[1] / "audit" / "audit.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_list_tools_filtered_by_policy_and_shaped(env):
    policy = GatewayPolicy.from_json(
        {"clients": {"a": {"allow": ["panel.lamp_b.*"]}, "b": {"allow": ["*"]}}}
    )
    service, _ = _service(env, policy)
    names = [t["name"] for t in service.list_tools("a")]
    assert names == ["panel_lamp_b_turn_on_v1"]
    assert len(service.list_tools("b")) == 2
    assert service.list_tools("stranger") == []
    tool = service.list_tools("a")[0]
    assert tool["title"] == "Turn on lamp B"
    assert "20/20" in tool["description"] and "simulation" in tool["description"]
    assert tool["inputSchema"]["properties"]["tier"]["enum"] == ["simulation", "physical"]
    assert "tier" not in SCHEMA["properties"]
    assert tool["annotations"]["readOnlyHint"] is False
    assert tool["_meta"]["sim2claw/capability_id"] == "panel.lamp_b.turn_on"
    assert tool["_meta"]["version"] == "1.0.0"
    assert len(tool["_meta"]["certificate_sha256"]) == 64


def test_call_runs_executor_writes_receipt_and_audit(env):
    service, executor = _service(env)
    out = service.call_tool("local", "panel_lamp_b_turn_on_v1", {"count": 2, "tier": "simulation"})
    assert out.success and out.observations_after == {"lamp_b": True}
    assert executor.calls == [("panel.lamp_b.turn_on", None, {"count": 2})]
    receipt = json.loads(open(out.receipt_path).read())
    assert receipt["client_id"] == "local"
    assert receipt["outcome"]["success"] is True
    assert receipt["program_sha256"] and receipt["spec_sha256"] and receipt["certificate_sha256"]
    assert receipt["publication"]["version"] == "1.0.0"
    rows = _audit(env)
    assert len(rows) == 1 and rows[0]["status"] == "ok" and rows[0]["receipt_path"] == out.receipt_path


def test_argument_validation(env):
    service, executor = _service(env)
    for bad in ({}, {"count": "2"}, {"count": 0}, {"count": 1, "extra": 1}, {"count": True}, {"count": 1, "tier": "moon"}):
        with pytest.raises(InvalidArgumentsError):
            service.call_tool("local", "panel_lamp_b_turn_on_v1", bad)
    assert executor.calls == []
    with pytest.raises(UnknownToolError):
        service.call_tool("local", "nope_v1", {})
    with pytest.raises(UnknownToolError):
        service.call_tool("local", "panel_lamp_b_turn_on_v9", {})
    statuses = [r["status"] for r in _audit(env)]
    assert statuses.count("invalid_arguments") == 6 and statuses.count("unknown_tool") == 2


def test_physical_tier_refused_without_executor(env):
    service, executor = _service(env)
    out = service.call_tool("local", "panel_lamp_a_turn_on_v1", {"tier": "physical"})
    assert not out.success and out.message == PHYSICAL_REFUSAL and out.receipt_path is None
    assert executor.calls == []
    assert _audit(env)[0]["status"] == "refused"


def test_a_publication_that_does_not_allow_simulation_is_refused(env):
    """A publication whose allowed tiers exclude simulation (a pre-fix
    physical-tier publication) is never executed nor offered; the refusal is
    the gateway's physical refusal."""

    registry, _ = env
    service, executor = _service(env)
    path = registry.root / "panel.lamp_a.turn_on" / "1.0.0" / "publication.json"
    payload = json.loads(path.read_text())
    payload["allowed_tiers"] = ["physical"]
    path.write_text(json.dumps(payload))
    assert registry.load("panel.lamp_a.turn_on", "1.0.0").publication.allowed_tiers == ("physical",)
    for arguments in ({}, {"tier": "simulation"}, {"tier": "physical"}):
        result = service.call("local", "panel_lamp_a_turn_on_v1", arguments)
        assert result.kind == "refused" and result.outcome.message == PHYSICAL_REFUSAL
        assert result.outcome.receipt_path is None
    assert executor.calls == []
    assert [t["name"] for t in service.list_tools("local")] == ["panel_lamp_b_turn_on_v1"]
    rows = _audit(env)
    assert [r["status"] for r in rows] == ["refused"] * 3 + ["tool_skipped"]
    assert rows[-1]["message"] == PHYSICAL_REFUSAL


def test_a_physical_tier_spec_published_before_the_registry_refused_it_is_refused(env):
    """Even with a publication claiming simulation, a hash-verified spec that
    requires the physical tier never reaches the executor."""

    from dataclasses import replace

    from sim2claw.capability.identity import write_json_atomic
    from sim2claw.capability.spec import Publication
    from sim2claw.capability.types import AuthorityTier

    from test_capability_foundation import _chain

    registry, _ = env
    spec = _spec(capability_id="panel.legacy.physical", required_tier=AuthorityTier.PHYSICAL)
    evaluator, certificate, program = _chain(spec)
    publication = Publication(spec.capability_id, "1.0.0", spec.sha256, certificate.sha256, program.sha256)
    directory = registry.root / spec.capability_id / "1.0.0"
    directory.mkdir(parents=True)
    for name, record in (("spec", spec), ("evaluator", evaluator), ("certificate", certificate),
                         ("program", program), ("publication", publication)):
        write_json_atomic(directory / f"{name}.json", record.to_json())
    assert registry.load(spec.capability_id, "1.0.0").publication.allowed_tiers == ("simulation",)
    service, executor = _service(env)
    result = service.call("local", "panel_legacy_physical_v1", {})
    assert result.kind == "refused" and result.outcome.message == PHYSICAL_REFUSAL
    assert executor.calls == []
    assert "panel_legacy_physical_v1" not in [t["name"] for t in service.list_tools("local")]
    assert replace(spec, required_tier=AuthorityTier.SIMULATION).sha256 != spec.sha256


def test_a_tool_whose_latest_version_fails_verification_fails_closed(env):
    """No fallback to an older version: the tool is refused and audited."""

    from sim2claw.capability.gateway import ToolUnavailableError

    registry, _ = env
    service, executor = _service(env)
    _publish(registry, _spec(input_schema=SCHEMA))  # 1.1.0
    path = registry.root / "panel.lamp_b.turn_on" / "1.1.0" / "program.json"
    program = json.loads(path.read_text())
    program["body"]["steps"] = []
    path.write_text(json.dumps(program))
    with pytest.raises(ToolUnavailableError, match="1.1.0 failed verification"):
        service.call_tool("local", "panel_lamp_b_turn_on_v1", {"count": 1})
    assert executor.calls == []
    row = _audit(env)[-1]
    assert row["status"] == "tool_unavailable" and "1.1.0" in row["message"]
    replies = _rpc(service, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": "panel_lamp_b_turn_on_v1", "arguments": {"count": 1}}})
    assert replies[0]["error"]["code"] == -32602 and "failed verification" in replies[0]["error"]["message"]
    server = make_server(service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, body = _http(server, "POST", "/v1/tools/panel_lamp_b_turn_on_v1", {"count": 1})
        assert status == 404 and "failed verification" in body["error"]
    finally:
        server.shutdown()
        server.server_close()
    assert executor.calls == []
    # The other tool is unaffected.
    assert service.call_tool("local", "panel_lamp_a_turn_on_v1", {}).success


def test_capabilities_sharing_a_tool_name_are_refused(env, tmp_path):
    """A registry written before the collision rule (two ids, one tool name)
    resolves neither."""

    import shutil

    from sim2claw.capability.gateway import ToolUnavailableError

    registry, _ = env
    other = CapabilityRegistry(tmp_path / "other")
    _publish(other, _spec(capability_id="panel.lamp_b_turn_on", input_schema=SCHEMA))
    shutil.copytree(other.root / "panel.lamp_b_turn_on", registry.root / "panel.lamp_b_turn_on")
    service, executor = _service(env)
    with pytest.raises(ToolUnavailableError, match="share its tool name"):
        service.call_tool("local", "panel_lamp_b_turn_on_v1", {"count": 1})
    assert executor.calls == [] and _audit(env)[-1]["status"] == "tool_unavailable"


def test_policy_refusal_and_rate_limit(env):
    now = [0.0]
    policy = GatewayPolicy(
        {"c": {"allow": ["panel.lamp_a.*"], "max_calls_per_minute": 2}}, clock=lambda: now[0]
    )
    service, executor = _service(env, policy)
    denied = service.call_tool("c", "panel_lamp_b_turn_on_v1", {"count": 1})
    assert not denied.success and "may not call" in denied.message
    assert service.call_tool("c", "panel_lamp_a_turn_on_v1", {}).success
    assert service.call_tool("c", "panel_lamp_a_turn_on_v1", {}).success
    limited = service.call_tool("c", "panel_lamp_a_turn_on_v1", {})
    assert not limited.success and "rate limit" in limited.message
    now[0] = 61.0
    assert service.call_tool("c", "panel_lamp_a_turn_on_v1", {}).success
    assert len(executor.calls) == 3
    assert len(_audit(env)) == 5


def test_tier_not_allowed_by_policy(env):
    # A client without the physical tier is refused by the gateway's physical rule too.
    policy = GatewayPolicy({"c": {"allow": ["*"], "tiers": ["simulation"]}})
    assert not policy.decide("c", "panel.lamp_a.turn_on", "physical").allowed
    assert policy.decide("c", "panel.lamp_a.turn_on", "simulation").allowed


def test_executor_exception_becomes_failed_outcome(env):
    service, _ = _service(env, executor=FakeExecutor(fail=True))
    out = service.call_tool("local", "panel_lamp_a_turn_on_v1", {})
    assert not out.success and "boom" in out.message and out.receipt_path
    assert _audit(env)[0]["status"] == "failed"


def test_revoked_capability_disappears_and_old_major_resolves(env):
    registry, _ = env
    service, _ = _service(env)
    registry.revoke("panel.lamp_a.turn_on", "1.0.0")
    assert [t["name"] for t in service.list_tools("local")] == ["panel_lamp_b_turn_on_v1"]
    with pytest.raises(UnknownToolError):
        service.call_tool("local", "panel_lamp_a_turn_on_v1", {})
    # a new minor within the same major is what the tool name resolves to
    _publish(registry, _spec(input_schema=SCHEMA))
    out = service.call_tool("local", "panel_lamp_b_turn_on_v1", {"count": 1})
    assert out.version == "1.1.0"


def _rpc(service, *messages, raw=None):
    lines = [json.dumps(m) for m in messages] + (raw or [])
    out = io.StringIO()
    serve(service, stdin=io.StringIO("\n".join(lines) + "\n"), stdout=out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_mcp_session(env):
    service, _ = _service(env)
    replies = _rpc(
        service,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "panel_lamp_b_turn_on_v1", "arguments": {"count": 1}}},
        {"jsonrpc": "2.0", "id": 4, "method": "ping"},
    )
    assert [r["id"] for r in replies] == [1, 2, 3, 4]
    init = replies[0]["result"]
    assert init["protocolVersion"] == "2025-03-26"
    assert init["serverInfo"]["name"] == "sim2claw-capabilities"
    assert init["capabilities"] == {"tools": {"listChanged": False}}
    assert len(replies[1]["result"]["tools"]) == 2
    call = replies[2]["result"]
    assert call["isError"] is False and call["structuredContent"]["success"] is True
    assert json.loads(call["content"][0]["text"]) == call["structuredContent"]
    assert replies[3]["result"] == {}


def test_mcp_errors_and_refusals(env):
    service, executor = _service(env)
    replies = _rpc(
        service,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}},
        {"jsonrpc": "2.0", "id": 2, "method": "nope"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "missing_v1"}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "panel_lamp_a_turn_on_v1", "arguments": {"tier": "physical"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "panel_lamp_b_turn_on_v1", "arguments": {}}},
        raw=["{not json"],
    )
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert replies[1]["error"]["code"] == -32601
    assert replies[2]["error"]["code"] == -32602
    assert replies[3]["result"]["isError"] is True
    assert replies[3]["result"]["structuredContent"]["message"] == PHYSICAL_REFUSAL
    assert replies[4]["error"]["code"] == -32602
    assert replies[5]["error"]["code"] == -32700 and replies[5]["id"] is None
    assert executor.calls == []


def _http(server, method, path, body=None, client=None):
    url = f"http://127.0.0.1:{server.server_address[1]}{path}"
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if client:
        request.add_header("X-Sim2claw-Client", client)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_rest_round_trip(env):
    policy = GatewayPolicy.from_json({"clients": {"local": {"allow": ["*"]}, "narrow": {"allow": ["panel.lamp_a.*"]}}})
    service, executor = _service(env, policy)
    server = make_server(service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, body = _http(server, "GET", "/v1/tools")
        assert status == 200 and len(body["tools"]) == 2
        assert _http(server, "GET", "/v1/tools", client="local")[0] == 200
        status, body = _http(server, "POST", "/v1/tools/panel_lamp_b_turn_on_v1", {"count": 3})
        assert status == 200 and body["success"] is True
        assert _http(server, "POST", "/v1/tools/panel_lamp_a_turn_on_v1", {"tier": "physical"})[0] == 403
        assert _http(server, "POST", "/v1/tools/missing_v1", {})[0] == 404
        assert _http(server, "POST", "/v1/tools/panel_lamp_b_turn_on_v1", {"count": "x"})[0] == 400
        assert len(executor.calls) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_rest_client_identity_is_fixed_by_the_server(env):
    """The header cannot pick another client's permissions: a server acts for
    the one client it was made for, and a header naming any other is refused."""

    policy = GatewayPolicy.from_json({"clients": {"local": {"allow": ["*"]}, "narrow": {"allow": ["panel.lamp_a.*"]}}})
    service, executor = _service(env, policy)
    wide, narrow = make_server(service), make_server(service, client_id="narrow")
    for server in (wide, narrow):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # A narrow caller cannot claim "local" on the narrow server, nor
        # "narrow" on the local one (no silent downgrade or upgrade).
        status, body = _http(narrow, "GET", "/v1/tools", client="local")
        assert status == 403 and "'narrow' only" in body["error"]
        assert _http(narrow, "POST", "/v1/tools/panel_lamp_b_turn_on_v1", {"count": 3}, client="local")[0] == 403
        assert _http(wide, "GET", "/v1/tools", client="narrow")[0] == 403
        assert executor.calls == []
        # Without a header (or with its own name) the server's client applies.
        status, body = _http(narrow, "GET", "/v1/tools")
        assert [t["name"] for t in body["tools"]] == ["panel_lamp_a_turn_on_v1"]
        assert _http(narrow, "GET", "/v1/tools", client="narrow")[0] == 200
        assert _http(narrow, "POST", "/v1/tools/panel_lamp_b_turn_on_v1", {"count": 3})[0] == 403  # policy
        assert _http(narrow, "POST", "/v1/tools/panel_lamp_a_turn_on_v1", {})[0] == 200
        assert [call[0] for call in executor.calls] == ["panel.lamp_a.turn_on"]
        assert {row["client_id"] for row in _audit(env)} == {"narrow"}
    finally:
        for server in (wide, narrow):
            server.shutdown()
            server.server_close()
    with pytest.raises(ValueError):
        make_server(service, client_id="")


def test_rest_refuses_non_loopback(env):
    service, _ = _service(env)
    for host in ("0.0.0.0", "192.168.1.5", "example.com"):
        with pytest.raises(ValueError):
            make_server(service, host=host)


def _raw_http(server, method, path, headers, body=b""):
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for key, value in headers.items():
            conn.putheader(key, value)
        conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def test_rest_rejects_browser_and_rebinding_requests(env):
    service, executor = _service(env)
    server = make_server(service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        good = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
        path = "/v1/tools/panel_lamp_a_turn_on_v1"
        assert _raw_http(server, "POST", path, good, b"{}")[0] == 200
        assert _raw_http(server, "POST", path, {**good, "Host": f"localhost:{port}"}, b"{}")[0] == 200
        assert _raw_http(server, "POST", path, {**good, "Content-Type": "application/json; charset=utf-8"}, b"{}")[0] == 200
        # CORS "simple" content types are refused
        assert _raw_http(server, "POST", path, {**good, "Content-Type": "text/plain"}, b"{}")[0] == 415
        assert _raw_http(server, "POST", path, {"Host": good["Host"]}, b"{}")[0] == 415
        # DNS rebinding: wrong Host name or port
        assert _raw_http(server, "POST", path, {**good, "Host": f"evil.example:{port}"}, b"{}")[0] == 403
        assert _raw_http(server, "POST", path, {**good, "Host": "127.0.0.1:1"}, b"{}")[0] == 403
        assert _raw_http(server, "GET", "/v1/tools", {"Host": "evil.example"})[0] == 403
        # any browser Origin
        assert _raw_http(server, "POST", path, {**good, "Origin": "http://evil.example"}, b"{}")[0] == 403
        assert _raw_http(server, "GET", "/v1/tools", {"Host": good["Host"], "Origin": "null"})[0] == 403
        assert len(executor.calls) == 3
    finally:
        server.shutdown()
        server.server_close()


UNSUPPORTED_SCHEMAS = [
    {"type": "object", "properties": {"a": {"type": "string", "pattern": "^x"}}},
    {"type": "object", "properties": {"a": {"oneOf": [{"type": "string"}]}}},
    {"type": "object", "properties": {"a": {"$ref": "#/defs/a"}}},
    {"type": "object", "properties": {"a": {"type": "array", "minItems": 1}}},
    {"type": "object", "properties": {"a": {"type": "number", "exclusiveMinimum": 0}}},
    {"type": "object", "properties": {"a": {"const": 1}}},
    {"type": "object", "properties": {"a": {"type": "datetime"}}},
]


@pytest.mark.parametrize("schema", UNSUPPORTED_SCHEMAS)
def test_unsupported_schema_fails_closed(tmp_path, schema):
    registry = CapabilityRegistry(tmp_path / "registry")
    _publish(registry, _spec(input_schema=schema))
    _publish(registry, _spec(capability_id="panel.lamp_a.turn_on", title="A",
                             goal={"kind": "observable_equals", "channel": "lamp_a", "value": True}))
    env_ = (registry, tmp_path)
    service, executor = _service(env_)
    assert [t["name"] for t in service.list_tools("local")] == ["panel_lamp_a_turn_on_v1"]
    with pytest.raises(UnsupportedSchemaError, match="unsupported"):
        service.call_tool("local", "panel_lamp_b_turn_on_v1", {})
    assert executor.calls == []
    statuses = [r["status"] for r in _audit(env_)]
    assert "tool_skipped" in statuses and "unsupported_schema" in statuses
    replies = _rpc(service, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": "panel_lamp_b_turn_on_v1"}})
    assert replies[0]["error"]["code"] == -32602 and "unsupported" in replies[0]["error"]["message"]


def test_validate_arguments_rejects_unknown_type():
    from sim2claw.capability.gateway import validate_arguments

    with pytest.raises(InvalidArgumentsError):
        validate_arguments(1, {"type": "datetime"})


def test_receipt_write_failure_is_audited_with_arguments(env, monkeypatch):
    service, executor = _service(env)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("sim2claw.capability.gateway.service.write_json_atomic", boom)
    out = service.call_tool("local", "panel_lamp_b_turn_on_v1", {"count": 4, "tier": "simulation"})
    assert out.success and out.receipt_path is None and "receipt write failed" in out.message
    rows = _audit(env)
    assert len(rows) == 1
    assert rows[0]["status"] == "ok" and rows[0]["arguments"] == {"count": 4}
    assert "disk full" in rows[0]["receipt_error"] and rows[0]["receipt_path"] is None
    assert len(executor.calls) == 1


def test_receipt_and_audit_record_arguments(env):
    service, _ = _service(env)
    out = service.call_tool("local", "panel_lamp_b_turn_on_v1", {"count": 2, "tier": "simulation"})
    assert json.loads(open(out.receipt_path).read())["arguments"] == {"count": 2}
    assert _audit(env)[0]["arguments"] == {"count": 2}
