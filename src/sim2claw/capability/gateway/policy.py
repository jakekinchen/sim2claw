"""Per-client permissions: capability patterns, tiers and a rate limit."""

from __future__ import annotations

import fnmatch
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping

WINDOW_S = 60.0


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


class GatewayPolicy:
    """Allow-list policy. Unknown clients are denied."""

    def __init__(
        self,
        clients: Mapping[str, Mapping[str, Any]],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clients: dict[str, dict[str, Any]] = {}
        for client_id, rule in clients.items():
            limit = rule.get("max_calls_per_minute")
            if limit is not None and int(limit) < 0:
                raise ValueError("max_calls_per_minute must be non-negative")
            self._clients[str(client_id)] = {
                "allow": tuple(str(p) for p in rule.get("allow", ())),
                "tiers": tuple(str(t) for t in rule.get("tiers", ("simulation",))),
                "max_calls_per_minute": None if limit is None else int(limit),
            }
        self._clock = clock
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_json(cls, payload: Mapping[str, Any], *, clock: Callable[[], float] = time.monotonic) -> "GatewayPolicy":
        return cls(payload.get("clients", {}), clock=clock)

    @classmethod
    def local_default(cls, *, clock: Callable[[], float] = time.monotonic) -> "GatewayPolicy":
        return cls({"local": {"allow": ["*"], "tiers": ["simulation"]}}, clock=clock)

    def can_see(self, client_id: str, capability_id: str) -> bool:
        rule = self._clients.get(client_id)
        return rule is not None and any(fnmatch.fnmatchcase(capability_id, p) for p in rule["allow"])

    def decide(self, client_id: str, capability_id: str, tier: str) -> Decision:
        """Check permission and, when allowed, count the call against the rate limit."""

        rule = self._clients.get(client_id)
        if rule is None:
            return Decision(False, f"unknown client {client_id!r}")
        if not self.can_see(client_id, capability_id):
            return Decision(False, f"client {client_id!r} may not call {capability_id}")
        if tier not in rule["tiers"]:
            return Decision(False, f"client {client_id!r} may not use the {tier} tier")
        limit = rule["max_calls_per_minute"]
        if limit is not None:
            with self._lock:
                now = self._clock()
                window = self._calls.setdefault(client_id, deque())
                while window and now - window[0] >= WINDOW_S:
                    window.popleft()
                if len(window) >= limit:
                    return Decision(False, f"rate limit of {limit} calls per minute exceeded")
                window.append(now)
        return Decision(True, "allowed")
