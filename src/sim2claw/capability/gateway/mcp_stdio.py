"""MCP over stdio: newline-delimited JSON-RPC 2.0. Only protocol messages go to stdout."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from .service import (
    CapabilityGatewayService,
    InvalidArgumentsError,
    ToolUnavailableError,
    UnknownToolError,
    UnsupportedSchemaError,
)

SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26")
SERVER_NAME = "sim2claw-capabilities"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def handle_message(service: CapabilityGatewayService, message: Any, client_id: str) -> dict[str, Any] | None:
    """Return the JSON-RPC response for one message, or None for notifications."""

    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        if isinstance(message, dict) and "id" in message and ("result" in message or "error" in message):
            return None  # a response from the client; nothing to do
        return _error(message.get("id") if isinstance(message, dict) else None, INVALID_REQUEST, "invalid request")
    request_id = message.get("id")
    is_notification = "id" not in message
    try:
        result = _dispatch(service, message["method"], message.get("params") or {}, client_id)
    except _RpcError as exc:
        return None if is_notification else _error(request_id, exc.code, exc.message)
    except Exception as exc:  # never crash the loop
        return None if is_notification else _error(request_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
    if is_notification:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _dispatch(service: CapabilityGatewayService, method: str, params: Any, client_id: str) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise _RpcError(INVALID_PARAMS, "params must be an object")
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {
            "protocolVersion": asked if asked in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": "1.0.0"},
        }
    if method == "notifications/initialized" or method.startswith("notifications/"):
        return {}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": service.list_tools(client_id)}
    if method == "tools/call":
        name = params.get("name")
        if not isinstance(name, str):
            raise _RpcError(INVALID_PARAMS, "tools/call needs a string 'name'")
        try:
            result = service.call(client_id, name, params.get("arguments") or {})
        except (UnsupportedSchemaError, ToolUnavailableError) as exc:
            raise _RpcError(INVALID_PARAMS, str(exc)) from None
        except UnknownToolError:
            raise _RpcError(INVALID_PARAMS, f"unknown tool: {name}") from None
        except InvalidArgumentsError as exc:
            raise _RpcError(INVALID_PARAMS, f"invalid arguments: {exc}") from None
        payload = result.outcome.to_json()
        return {
            "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
            "structuredContent": payload,
            "isError": not result.outcome.success,
        }
    raise _RpcError(METHOD_NOT_FOUND, f"method not found: {method}")


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def serve(
    service: CapabilityGatewayService,
    *,
    client_id: str = "local",
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> None:
    """Serve until stdin reaches EOF."""

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            response = _error(None, PARSE_ERROR, "parse error")
        else:
            response = handle_message(service, message, client_id)
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()
