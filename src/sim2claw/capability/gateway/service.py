"""Gateway core: tool listing, argument validation, policy, execution, receipts."""

from __future__ import annotations

import json
import re
import secrets
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

from ..identity import write_json_atomic
from ..registry import CapabilityRegistry, RegistryEntry, RegistryError
from ..spec import PHYSICAL_REFUSAL, PROOF_CLASS_SIMULATION, InvocationOutcome, ProgramExecutor
from .policy import GatewayPolicy
TIER_SCHEMA = {"type": "string", "enum": ["simulation", "physical"], "default": "simulation"}
_TOOL_NAME = re.compile(r"^(?P<base>.+)_v(?P<major>\d+)$")


class UnknownToolError(KeyError):
    pass


class InvalidArgumentsError(ValueError):
    pass


class UnsupportedSchemaError(UnknownToolError):
    """The capability's input schema uses features this gateway cannot enforce."""

    def __str__(self) -> str:
        return str(self.args[0])


class ToolUnavailableError(UnknownToolError):
    """The tool's registry entries cannot be trusted (a version in its major
    fails hash-chain verification, or two capability ids share the tool
    name): the gateway refuses it instead of serving another version."""

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass(frozen=True)
class CallResult:
    """``kind``: ``ok`` (executor succeeded), ``failed`` (executor ran and failed or
    raised) or ``refused`` (policy or physical tier; executor never ran)."""

    outcome: InvocationOutcome
    kind: str


# -- argument validation (JSON Schema subset) ------------------------------


SUPPORTED_KEYWORDS = frozenset(
    {
        "type", "enum", "required", "properties", "additionalProperties", "items",
        "minimum", "maximum", "minLength", "maxLength",
        # annotations (never enforced, never affect validation)
        "title", "description", "default", "examples", "$comment",
    }
)
SUPPORTED_TYPES = frozenset({"string", "boolean", "integer", "number", "object", "array", "null"})


def check_schema_supported(schema: Any, path: str = "schema") -> None:
    """Raise :class:`UnsupportedSchemaError` if ``schema`` uses anything outside
    the subset :func:`validate_arguments` enforces (fail closed)."""

    if not isinstance(schema, Mapping):
        raise UnsupportedSchemaError(f"{path} must be an object schema")
    for key in schema:
        if key not in SUPPORTED_KEYWORDS:
            raise UnsupportedSchemaError(f"{path} uses unsupported schema keyword {key!r}")
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        for t in types:
            if t not in SUPPORTED_TYPES:
                raise UnsupportedSchemaError(f"{path} uses unsupported type {t!r}")
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
        raise UnsupportedSchemaError(f"{path}.required must be a list of strings")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise UnsupportedSchemaError(f"{path}.enum must be a list")
    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise UnsupportedSchemaError(f"{path}.properties must be an object")
    for name, sub in properties.items():
        check_schema_supported(sub, f"{path}.properties.{name}")
    additional = schema.get("additionalProperties", True)
    if isinstance(additional, Mapping):
        check_schema_supported(additional, f"{path}.additionalProperties")
    elif not isinstance(additional, bool):
        raise UnsupportedSchemaError(f"{path}.additionalProperties must be a boolean or schema")
    if "items" in schema:
        check_schema_supported(schema["items"], f"{path}.items")


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "null":
        return value is None
    return False  # unknown types never validate (check_schema_supported rejects them earlier)


def validate_arguments(value: Any, schema: Mapping[str, Any], path: str = "arguments") -> None:
    """Raise :class:`InvalidArgumentsError` unless ``value`` fits ``schema``.

    Supports type, enum, required, properties, additionalProperties (false or a
    schema), items, minimum, maximum, minLength, maxLength.
    """

    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_type_ok(value, t) for t in types):
            raise InvalidArgumentsError(f"{path} must be of type {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise InvalidArgumentsError(f"{path} must be one of {list(schema['enum'])}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise InvalidArgumentsError(f"{path} must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise InvalidArgumentsError(f"{path} must be <= {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise InvalidArgumentsError(f"{path} is shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise InvalidArgumentsError(f"{path} is longer than {schema['maxLength']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                raise InvalidArgumentsError(f"{path}.{name} is required")
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            if name in properties:
                validate_arguments(item, properties[name], f"{path}.{name}")
            elif additional is False:
                raise InvalidArgumentsError(f"{path}.{name} is not an allowed property")
            elif isinstance(additional, dict):
                validate_arguments(item, additional, f"{path}.{name}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            validate_arguments(item, schema["items"], f"{path}[{index}]")


# -- service ----------------------------------------------------------------


class CapabilityGatewayService:
    def __init__(
        self,
        registry: CapabilityRegistry,
        executor: ProgramExecutor,
        policy: GatewayPolicy,
        *,
        receipts_root: Path,
        audit_log: Path,
    ) -> None:
        self.registry = registry
        self.executor = executor
        self.policy = policy
        self.receipts_root = Path(receipts_root)
        self.audit_log = Path(audit_log)
        self._audit_lock = threading.Lock()

    # -- listing -----------------------------------------------------------

    def list_tools(self, client_id: str) -> list[dict[str, Any]]:
        tools = []
        for entry in self.registry.active_entries():
            if not self.policy.can_see(client_id, entry.spec.capability_id):
                continue
            if (
                "simulation" not in entry.publication.allowed_tiers
                or entry.spec.required_tier.value != "simulation"
            ):
                # Never callable here (see call); not offered either.
                self._audit(
                    client_id, entry.publication.tool_name, entry.spec.capability_id, None,
                    "tool_skipped", PHYSICAL_REFUSAL, entry.publication.version,
                )
                continue
            try:
                check_schema_supported(entry.spec.input_schema, "input_schema")
            except UnsupportedSchemaError as exc:
                self._audit(
                    client_id, entry.publication.tool_name, entry.spec.capability_id, None,
                    "tool_skipped", str(exc), entry.publication.version,
                )
                continue
            tools.append(self._tool_descriptor(entry))
        return tools

    def _tool_descriptor(self, entry: RegistryEntry) -> dict[str, Any]:
        spec, cert, pub = entry.spec, entry.certificate, entry.publication
        facts = (
            f"Version {pub.version}, backend {cert.backend_id}, held-out "
            f"{cert.successes}/{len(cert.trials)} successes, Wilson lower bound "
            f"{cert.success_lower_bound:.3f}, proof class {PROOF_CLASS_SIMULATION}."
        )
        schema = json.loads(json.dumps(dict(spec.input_schema)))
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        schema["properties"] = {**schema["properties"], "tier": dict(TIER_SCHEMA)}
        return {
            "name": pub.tool_name,
            "title": spec.title,
            "description": f"{spec.description}\n{facts}",
            "inputSchema": schema,
            "annotations": {
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": False,
            },
            "_meta": {
                "sim2claw/capability_id": spec.capability_id,
                "version": pub.version,
                "certificate_sha256": pub.certificate_sha256,
            },
        }

    # -- calling -----------------------------------------------------------

    def resolve_tool(self, tool_name: str) -> RegistryEntry:
        """Latest active version within the major encoded in ``tool_name``.

        Fails closed: raises :class:`ToolUnavailableError` when a version
        newer than the latest active one in that major (or that one itself)
        fails verification, instead of falling back to an older version, and
        when more than one capability id maps to ``tool_name``.
        """

        match = _TOOL_NAME.match(tool_name)
        if match:
            base, major = match.group("base"), match.group("major")
            owners = [c for c in self.registry.capability_ids() if c.replace(".", "_") == base]
            if len(owners) > 1:
                raise ToolUnavailableError(
                    f"{tool_name} is unavailable: capabilities {owners} share its tool name"
                )
            for capability_id in owners:
                for version in reversed(self.registry.versions(capability_id)):
                    if version.split(".")[0] != major:
                        continue
                    try:
                        entry = self.registry.load(capability_id, version)
                    except RegistryError as exc:
                        raise ToolUnavailableError(
                            f"{tool_name} is unavailable: {capability_id} {version} failed "
                            f"verification ({exc})"
                        ) from None
                    if entry.publication.status == "active":
                        return entry
        raise UnknownToolError(tool_name)

    def call_tool(self, client_id: str, tool_name: str, arguments: Mapping[str, Any] | None) -> InvocationOutcome:
        return self.call(client_id, tool_name, arguments).outcome

    def call(self, client_id: str, tool_name: str, arguments: Mapping[str, Any] | None) -> CallResult:
        arguments = {} if arguments is None else arguments
        try:
            entry = self.resolve_tool(tool_name)
        except ToolUnavailableError as exc:
            self._audit(client_id, tool_name, None, None, "tool_unavailable", str(exc))
            raise
        except UnknownToolError:
            self._audit(client_id, tool_name, None, None, "unknown_tool", "unknown tool")
            raise
        spec, pub = entry.spec, entry.publication
        # A capability the client may not see is refused with a policy reason
        # (not reported as unknown); list_tools simply omits it.
        if not self.policy.can_see(client_id, spec.capability_id):
            decision = self.policy.decide(client_id, spec.capability_id, "simulation")
            self._audit(client_id, tool_name, spec.capability_id, "simulation", "refused", decision.reason, pub.version)
            return CallResult(self._outcome(entry, "simulation", False, decision.reason), "refused")
        try:
            check_schema_supported(spec.input_schema, "input_schema")
        except UnsupportedSchemaError as exc:
            message = f"{tool_name} is unavailable: {exc}"
            self._audit(client_id, tool_name, spec.capability_id, None, "unsupported_schema", message, pub.version)
            raise UnsupportedSchemaError(message) from None
        try:
            if not isinstance(arguments, Mapping):
                raise InvalidArgumentsError("arguments must be an object")
            call_args = dict(arguments)
            tier = call_args.pop("tier", "simulation")
            validate_arguments(tier, TIER_SCHEMA, "arguments.tier")
            validate_arguments(call_args, spec.input_schema)
        except InvalidArgumentsError as exc:
            self._audit(client_id, tool_name, spec.capability_id, None, "invalid_arguments", str(exc), pub.version)
            raise

        # A physical request, a publication that does not allow this tier (the
        # only other tier is physical), or a spec (hash-verified, unlike the
        # publication's mutable fields) that requires another tier is refused
        # before the executor.
        if tier == "physical" or tier not in pub.allowed_tiers or spec.required_tier.value != tier:
            self._audit(client_id, tool_name, spec.capability_id, tier, "refused", PHYSICAL_REFUSAL, pub.version, arguments=call_args)
            return CallResult(self._outcome(entry, tier, False, PHYSICAL_REFUSAL), "refused")
        decision = self.policy.decide(client_id, spec.capability_id, tier)
        if not decision.allowed:
            self._audit(client_id, tool_name, spec.capability_id, tier, "refused", decision.reason, pub.version, arguments=call_args)
            return CallResult(self._outcome(entry, tier, False, decision.reason), "refused")

        try:
            success, message, before, after, duration = self.executor(
                entry.program, spec, seed=None, arguments=call_args
            )
            outcome = InvocationOutcome(
                capability_id=spec.capability_id,
                version=pub.version,
                tier=tier,
                success=bool(success),
                message=str(message),
                observations_before=dict(before),
                observations_after=dict(after),
                duration_s=float(duration),
            )
        except Exception as exc:  # executor faults must not crash the server
            outcome = self._outcome(entry, tier, False, f"executor error: {type(exc).__name__}: {exc}")
        receipt_error = None
        receipt = None
        try:
            receipt = self._write_receipt(client_id, tool_name, entry, outcome, call_args)
            outcome = InvocationOutcome(**{**outcome.to_json(), "receipt_path": str(receipt)})
        except Exception as exc:
            receipt_error = f"{type(exc).__name__}: {exc}"
            outcome = InvocationOutcome(
                **{**outcome.to_json(), "message": f"{outcome.message} (receipt write failed)"}
            )
        status = "ok" if outcome.success else "failed"
        self._audit(
            client_id, tool_name, spec.capability_id, tier, status, outcome.message, pub.version,
            None if receipt is None else str(receipt), arguments=call_args, receipt_error=receipt_error,
        )
        return CallResult(outcome, status)

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _outcome(entry: RegistryEntry, tier: str, success: bool, message: str) -> InvocationOutcome:
        return InvocationOutcome(
            capability_id=entry.spec.capability_id,
            version=entry.publication.version,
            tier=tier,
            success=success,
            message=message,
        )

    def _write_receipt(
        self, client_id: str, tool_name: str, entry: RegistryEntry, outcome: InvocationOutcome,
        arguments: Mapping[str, Any] | None = None,
    ) -> Path:
        self.receipts_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = self.receipts_root / f"{stamp}-{tool_name}-{secrets.token_hex(4)}.json"
        write_json_atomic(
            path,
            {
                "schema": "sim2claw.capability_invocation_receipt.v1",
                "client_id": client_id,
                "tool_name": tool_name,
                "arguments": dict(arguments or {}),
                "outcome": outcome.to_json(),
                "publication": entry.publication.to_json(),
                "spec_sha256": entry.spec.sha256,
                "certificate_sha256": entry.certificate.sha256,
                "program_sha256": entry.program.sha256,
                "proof_class": PROOF_CLASS_SIMULATION,
            },
        )
        return path

    def _audit(
        self,
        client_id: str,
        tool_name: str,
        capability_id: str | None,
        tier: str | None,
        status: str,
        message: str,
        version: str | None = None,
        receipt_path: str | None = None,
        *,
        arguments: Mapping[str, Any] | None = None,
        receipt_error: str | None = None,
    ) -> None:
        record = {
            "at": datetime.now(UTC).isoformat(),
            "client_id": client_id,
            "tool_name": tool_name,
            "capability_id": capability_id,
            "version": version,
            "tier": tier,
            "status": status,
            "message": message,
            "receipt_path": receipt_path,
        }
        if arguments is not None:
            record["arguments"] = dict(arguments)
        if receipt_error is not None:
            record["receipt_error"] = receipt_error
        line = json.dumps(record, sort_keys=True)
        with self._audit_lock:
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
