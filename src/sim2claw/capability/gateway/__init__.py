"""Capability gateway: certified capabilities as permissioned MCP tools.

Simulation tier only. The gateway never imports compiler or simulation code;
execution goes through an injected ``ProgramExecutor``. Physical requests are
always refused.
"""

from __future__ import annotations

from .policy import Decision, GatewayPolicy
from .service import (
    CallResult,
    CapabilityGatewayService,
    InvalidArgumentsError,
    ToolUnavailableError,
    UnknownToolError,
    UnsupportedSchemaError,
    check_schema_supported,
    validate_arguments,
)

__all__ = [
    "CallResult",
    "CapabilityGatewayService",
    "Decision",
    "GatewayPolicy",
    "InvalidArgumentsError",
    "ToolUnavailableError",
    "UnknownToolError",
    "UnsupportedSchemaError",
    "check_schema_supported",
    "validate_arguments",
]
