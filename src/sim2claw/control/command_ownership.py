"""Unified exclusive command ownership arbiter and powered-hold guard for SO-101 control.

Schemas:
- ``sim2claw.command_ownership.v1``: Exclusive between-move command lease arbiter with
  monotonic epochs, per-boot server identity, cooperative/forced handoff, and always-open
  status + E-STOP endpoints.
- ``sim2claw.powered_hold.v1``: Fail-closed protection against a powered or possibly loaded
  gripper left behind after a failed pickup/carry/grasp transfer (grounded in the
  December 20 13:58 F1->D1 ``pickup_verify`` / ``wrist_exposure_unstable`` hold).

Safety invariants (per sim2claw engineering rules):
- Lease expiry is checked ONLY between commands / on claim — never via a background timer
  that aborts an in-flight motion (no software deadman hold or heartbeat lockout).
- ``GET /api/status``, ``GET /api/ownership``, ``GET /api/powered-hold``, and
  ``POST /api/estop`` are ALWAYS permitted regardless of command ownership or powered hold.
- Secret credentials (``owner_token`` and ``recovery_token``) are NEVER returned in status
  snapshots, error payloads, or GET inspection endpoints.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

COMMAND_OWNERSHIP_SCHEMA = "sim2claw.command_ownership.v1"
POWERED_HOLD_SCHEMA = "sim2claw.powered_hold.v1"
DEFAULT_POWERED_HOLD_STATE_PATH = (
    Path.home() / "Library" / "Application Support" / "sim2claw" / "powered_hold_state.json"
)

VALID_CLIENT_KINDS: frozenset[str] = frozenset(
    {
        "mac_workbench",
        "paired_phone",
        "experiment_runner",
        "trial_operator",
        "cli",
    }
)

PERMITTED_NON_OWNER_OPERATIONS: tuple[str, ...] = (
    "status",
    "estop",
    "handoff_request",
)

POWERED_HOLD_STATES: frozenset[str] = frozenset(
    {
        "unknown",
        "energized",
        "retained",
        "cleared",
    }
)
POWERED_HOLD_ACTIVE_STATES: frozenset[str] = frozenset(
    {
        "unknown",
        "energized",
        "retained",
    }
)

MOTION_ENDPOINTS: frozenset[str] = frozenset(
    {
        "/api/wake",
        "/api/sleep",
        "/api/park",
        "/api/unfold",
        "/api/step",
        "/api/move",
        "/api/wrist_toggle",
        "/api/transfer",
        "/api/trajectory",
        "/api/servo/start",
        "/api/servo/intent",
    }
)

RECOVERY_PERMITTED_ENDPOINTS: frozenset[str] = frozenset(
    {
        "/api/move",
        "/api/step",
        "/api/park",
    }
)

ALWAYS_ALLOWED_ENDPOINTS: tuple[str, ...] = (
    "/api/status",
    "/api/powered-hold",
    "/api/ownership",
    "/api/estop",
)

HOLD_RISK_STAGES: frozenset[str] = frozenset(
    {
        "pickup_verify",
        "pickup_close",
        "pickup_grasp",
        "pickup_lift",
        "grasp",
        "grasp_verify",
        "lift",
        "stage2_carry",
        "carry",
        "in_hand",
        "in_hand_verify",
        "stage2_wrist_in_hand",
        "place_approach",
        "place_descent",
        "release",
        "release_verify",
    }
)

SAFE_RECOVERY_GRIPPER_OPEN_PCT = 18.0
DEFAULT_LEASE_TTL_S = 30.0
MAX_LEASE_TTL_S = 3600.0
DEFAULT_RECOVERY_TTL_S = 120.0
MAX_RECOVERY_TTL_S = 3600.0
DEFAULT_CHECK_TTL_S = 30.0
_MAX_HISTORY_ENTRIES = 256


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _parse_positive_float(value: Any, *, field: str, default: float, maximum: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a positive number, not bool")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{field} must be a finite number > 0")
    if num > maximum:
        raise ValueError(f"{field} must be <= {maximum}")
    return num


def _parse_optional_int(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer, not bool")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    return int(text)


def _header_lookup(headers: Any, *names: str) -> str | None:
    if headers is None:
        return None
    # http.client.HTTPMessage supports case-insensitive .get()
    if hasattr(headers, "get") and not isinstance(headers, dict):
        for name in names:
            val = headers.get(name)
            cleaned = _clean_optional_str(val)
            if cleaned is not None:
                return cleaned
        return None
    if isinstance(headers, Mapping):
        lowered = {str(k).lower(): v for k, v in headers.items()}
        for name in names:
            cleaned = _clean_optional_str(lowered.get(name.lower()))
            if cleaned is not None:
                return cleaned
    return None


def extract_ownership_headers(headers: Any) -> dict[str, str | None]:
    """Extract canonical and legacy fencing/ownership HTTP headers case-insensitively."""
    return {
        "owner_id": _header_lookup(headers, "X-Gyroid-Owner-Id", "X-Gyroid-Holder-Id"),
        "owner_token": _header_lookup(
            headers,
            "X-Gyroid-Owner-Token",
            "X-Gyroid-Lease-Id",
            "X-Lease-Id",
        ),
        "owner_epoch": _header_lookup(
            headers,
            "X-Gyroid-Owner-Epoch",
            "X-Gyroid-Fencing-Token",
            "X-Fencing-Token",
        ),
        "boot_id": _header_lookup(headers, "X-Gyroid-Boot-Id"),
        "client_kind": _header_lookup(headers, "X-Gyroid-Client-Kind"),
    }


def extract_recovery_headers(headers: Any) -> dict[str, str | None]:
    """Extract powered-hold recovery HTTP headers case-insensitively."""
    return {
        "recovery_token": _header_lookup(headers, "X-Gyroid-Recovery-Token"),
        "incident_id": _header_lookup(headers, "X-Gyroid-Incident-Id"),
        "boot_id": _header_lookup(headers, "X-Gyroid-Boot-Id"),
    }


def _remember_bounded(store: OrderedDict[str, Any], key: str, value: Any) -> None:
    store[key] = value
    store.move_to_end(key)
    while len(store) > _MAX_HISTORY_ENTRIES:
        store.popitem(last=False)


@dataclass
class OwnerLease:
    owner_id: str
    client_kind: str
    owner_token: str
    epoch: int
    boot_id: str
    session_id: str | None
    reason: str | None
    claimed_at: float
    renewed_at: float
    expires_at: float
    ttl_s: float

    def public_dict(self, *, now: float | None = None) -> dict[str, Any]:
        remaining = None if now is None else max(0.0, round(self.expires_at - now, 6))
        return {
            "schema": COMMAND_OWNERSHIP_SCHEMA,
            "boot_id": self.boot_id,
            "epoch": self.epoch,
            "owner_id": self.owner_id,
            "client_kind": self.client_kind,
            "session_id": self.session_id,
            "reason": self.reason,
            "claimed_at": self.claimed_at,
            "renewed_at": self.renewed_at,
            "expires_at": self.expires_at,
            "ttl_s": self.ttl_s,
            "remaining_s": remaining,
        }


@dataclass(frozen=True)
class _TokenHistoryEntry:
    owner_id: str
    epoch: int
    status: str  # "expired" | "released" | "handed_off" | "revoked"
    ended_at: float


class CommandOwnershipArbiter:
    """Exclusive between-move command ownership arbiter (``sim2claw.command_ownership.v1``)."""

    def __init__(
        self,
        *,
        boot_id: str | None = None,
        clock: Callable[[], float] = time.time,
        require_explicit_owner: bool = False,
        default_ttl_s: float = DEFAULT_LEASE_TTL_S,
    ) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        self.boot_id = _clean_optional_str(boot_id) or f"boot-{uuid4().hex}"
        self.require_explicit_owner = bool(require_explicit_owner)
        self.default_ttl_s = _parse_positive_float(
            default_ttl_s,
            field="default_ttl_s",
            default=DEFAULT_LEASE_TTL_S,
            maximum=MAX_LEASE_TTL_S,
        )
        self._epoch: int = 0
        self._active: OwnerLease | None = None
        self._token_history: OrderedDict[str, _TokenHistoryEntry] = OrderedDict()
        self._last_estop_by: str | None = None
        self._last_estop_client_kind: str | None = None
        self._last_estop_at: float | None = None
        self._last_transition: dict[str, Any] | None = None

    def _expire_if_needed_locked(self, now: float) -> None:
        if self._active is not None and now >= self._active.expires_at:
            expired = self._active
            self._active = None
            _remember_bounded(
                self._token_history,
                expired.owner_token,
                _TokenHistoryEntry(
                    owner_id=expired.owner_id,
                    epoch=expired.epoch,
                    status="expired",
                    ended_at=now,
                ),
            )
            self._last_transition = {
                "type": "expired",
                "owner_id": expired.owner_id,
                "client_kind": expired.client_kind,
                "epoch": expired.epoch,
                "at": now,
            }

    def _snapshot_locked(self, now: float) -> dict[str, Any]:
        self._expire_if_needed_locked(now)
        active = self._active
        if active is not None:
            remaining = max(0.0, round(active.expires_at - now, 6))
            return {
                "schema": COMMAND_OWNERSHIP_SCHEMA,
                "boot_id": self.boot_id,
                "require_explicit_owner": self.require_explicit_owner,
                "active": True,
                "claimed": True,
                "expired": False,
                "state": "claimed",
                "epoch": self._epoch,
                "owner_id": active.owner_id,
                "client_kind": active.client_kind,
                "session_id": active.session_id,
                "reason": active.reason,
                "acquired_at": active.claimed_at,
                "claimed_at": active.claimed_at,
                "renewed_at": active.renewed_at,
                "expires_at": active.expires_at,
                "ttl_s": active.ttl_s,
                "remaining_s": remaining,
                "last_estop_by": self._last_estop_by,
                "last_estop_client_kind": self._last_estop_client_kind,
                "last_estop_at": self._last_estop_at,
                "last_transition": dict(self._last_transition) if self._last_transition else None,
                "permitted_operations": [
                    "status",
                    "estop",
                    "jog",
                    "power",
                    "move",
                    "transfer",
                    "correction",
                    "handoff",
                    "recovery_move",
                    "clear_hold",
                ],
                "permitted_non_owner_operations": list(PERMITTED_NON_OWNER_OPERATIONS),
            }
        was_expired = bool(
            isinstance(self._last_transition, dict)
            and self._last_transition.get("type") == "expired"
        )
        return {
            "schema": COMMAND_OWNERSHIP_SCHEMA,
            "boot_id": self.boot_id,
            "require_explicit_owner": self.require_explicit_owner,
            "active": False,
            "claimed": False,
            "expired": was_expired,
            "state": "unclaimed",
            "epoch": self._epoch,
            "owner_id": None,
            "client_kind": None,
            "session_id": None,
            "reason": None,
            "acquired_at": None,
            "claimed_at": None,
            "renewed_at": None,
            "expires_at": None,
            "ttl_s": None,
            "remaining_s": None,
            "last_estop_by": self._last_estop_by,
            "last_estop_client_kind": self._last_estop_client_kind,
            "last_estop_at": self._last_estop_at,
            "last_transition": dict(self._last_transition) if self._last_transition else None,
            "permitted_operations": ["status", "estop", "handoff"],
            "permitted_non_owner_operations": list(PERMITTED_NON_OWNER_OPERATIONS),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(float(self._clock()))

    def _conflict_payload_locked(
        self,
        now: float,
        *,
        error_code: str,
        message: str,
    ) -> dict[str, Any]:
        return {
            "ok": False,
            "error_code": error_code,
            "error": message,
            "command_owner": self._snapshot_locked(now),
            "permitted_operations": list(PERMITTED_NON_OWNER_OPERATIONS),
        }

    def claim(
        self,
        *,
        owner_id: Any,
        client_kind: Any,
        session_id: Any = None,
        ttl_s: Any = None,
        reason: Any = None,
        expected_epoch: Any = None,
        owner_token: Any = None,
        boot_id: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        clean_owner = _clean_optional_str(owner_id)
        if not clean_owner:
            return 400, {"ok": False, "error_code": "invalid_ownership_request", "error": "owner_id is required"}
        clean_kind = _clean_optional_str(client_kind)
        if clean_kind not in VALID_CLIENT_KINDS:
            return 400, {
                "ok": False,
                "error_code": "invalid_ownership_request",
                "error": f"client_kind must be one of {sorted(VALID_CLIENT_KINDS)}, got {client_kind!r}",
            }
        clean_session = _clean_optional_str(session_id)
        clean_reason = _clean_optional_str(reason)
        clean_token = _clean_optional_str(owner_token)
        clean_boot = _clean_optional_str(boot_id)
        try:
            resolved_ttl = _parse_positive_float(
                ttl_s,
                field="ttl_s",
                default=self.default_ttl_s,
                maximum=MAX_LEASE_TTL_S,
            )
            parsed_expected = _parse_optional_int(expected_epoch, field="expected_epoch")
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error_code": "invalid_ownership_request", "error": str(exc)}

        with self._lock:
            now = float(self._clock())
            self._expire_if_needed_locked(now)

            if clean_boot is not None and clean_boot != self.boot_id:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_boot_mismatch",
                    message=(
                        f"Controller restarted (expected boot_id={clean_boot!r}, "
                        f"current boot_id={self.boot_id!r}); re-read status before claiming"
                    ),
                )

            if self._active is not None:
                active = self._active
                same_owner_renewal = (
                    clean_owner == active.owner_id
                    and clean_kind == active.client_kind
                    and clean_token is not None
                    and hmac.compare_digest(clean_token, active.owner_token)
                )
                if same_owner_renewal:
                    if parsed_expected is not None and parsed_expected != active.epoch:
                        return 409, self._conflict_payload_locked(
                            now,
                            error_code="command_owner_stale_epoch",
                            message=(
                                f"Expected epoch {parsed_expected} does not match active epoch {active.epoch}"
                            ),
                        )
                    active.renewed_at = now
                    active.expires_at = now + resolved_ttl
                    active.ttl_s = resolved_ttl
                    if clean_session is not None:
                        active.session_id = clean_session
                    if clean_reason is not None:
                        active.reason = clean_reason
                    self._last_transition = {
                        "type": "renew",
                        "owner_id": active.owner_id,
                        "client_kind": active.client_kind,
                        "epoch": active.epoch,
                        "at": now,
                    }
                    return 200, {
                        "ok": True,
                        "renewed": True,
                        "owner_token": active.owner_token,
                        "lease": active.public_dict(now=now),
                        "command_owner": self._snapshot_locked(now),
                    }
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_conflict",
                    message=(
                        f"Command ownership already held by {active.owner_id!r} "
                        f"({active.client_kind}, epoch={active.epoch})"
                    ),
                )

            if parsed_expected is not None and parsed_expected != self._epoch:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_stale_epoch",
                    message=f"Expected epoch {parsed_expected} does not match current epoch {self._epoch}",
                )

            self._epoch += 1
            token = f"own-{secrets.token_hex(16)}"
            lease = OwnerLease(
                owner_id=clean_owner,
                client_kind=clean_kind,
                owner_token=token,
                epoch=self._epoch,
                boot_id=self.boot_id,
                session_id=clean_session,
                reason=clean_reason,
                claimed_at=now,
                renewed_at=now,
                expires_at=now + resolved_ttl,
                ttl_s=resolved_ttl,
            )
            self._active = lease
            self._last_transition = {
                "type": "claim",
                "owner_id": lease.owner_id,
                "client_kind": lease.client_kind,
                "epoch": lease.epoch,
                "at": now,
                "reason": lease.reason,
            }
            return 200, {
                "ok": True,
                "renewed": False,
                "owner_token": token,
                "lease": lease.public_dict(now=now),
                "command_owner": self._snapshot_locked(now),
            }

    def release(
        self,
        *,
        owner_id: Any,
        owner_token: Any,
        epoch: Any = None,
        reason: Any = None,
        boot_id: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        clean_owner = _clean_optional_str(owner_id)
        clean_token = _clean_optional_str(owner_token)
        clean_reason = _clean_optional_str(reason)
        clean_boot = _clean_optional_str(boot_id)
        if not clean_owner or not clean_token:
            return 400, {
                "ok": False,
                "error_code": "invalid_ownership_request",
                "error": "owner_id and owner_token are required to release ownership",
            }
        try:
            parsed_epoch = _parse_optional_int(epoch, field="epoch")
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error_code": "invalid_ownership_request", "error": str(exc)}

        with self._lock:
            now = float(self._clock())
            self._expire_if_needed_locked(now)

            if clean_boot is not None and clean_boot != self.boot_id:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_boot_mismatch",
                    message=(
                        f"Controller restarted (expected boot_id={clean_boot!r}, "
                        f"current boot_id={self.boot_id!r})"
                    ),
                )

            hist = self._token_history.get(clean_token)
            if hist is not None:
                code = "command_owner_expired" if hist.status == "expired" else "command_owner_stale_epoch"
                return 409, self._conflict_payload_locked(
                    now,
                    error_code=code,
                    message=f"Ownership token for {hist.owner_id!r} (epoch={hist.epoch}) is already {hist.status}",
                )

            active = self._active
            if active is None:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_conflict",
                    message="No active command owner lease to release",
                )

            if clean_owner != active.owner_id or not hmac.compare_digest(clean_token, active.owner_token):
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_conflict",
                    message=f"Release rejected: active owner is {active.owner_id!r} (epoch={active.epoch})",
                )
            if parsed_epoch is not None and parsed_epoch != active.epoch:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_stale_epoch",
                    message=f"Release epoch {parsed_epoch} does not match active epoch {active.epoch}",
                )

            self._active = None
            _remember_bounded(
                self._token_history,
                active.owner_token,
                _TokenHistoryEntry(
                    owner_id=active.owner_id,
                    epoch=active.epoch,
                    status="released",
                    ended_at=now,
                ),
            )
            self._last_transition = {
                "type": "release",
                "owner_id": active.owner_id,
                "client_kind": active.client_kind,
                "epoch": active.epoch,
                "reason": clean_reason,
                "at": now,
            }
            return 200, {
                "ok": True,
                "released": True,
                "released_epoch": active.epoch,
                "command_owner": self._snapshot_locked(now),
            }

    def handoff(
        self,
        *,
        to_owner_id: Any,
        to_client_kind: Any,
        from_owner_id: Any = None,
        from_token: Any = None,
        to_session_id: Any = None,
        ttl_s: Any = None,
        reason: Any = None,
        force: Any = False,
        expected_epoch: Any = None,
        boot_id: Any = None,
        is_busy: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        clean_to_owner = _clean_optional_str(to_owner_id)
        if not clean_to_owner:
            return 400, {"ok": False, "error_code": "invalid_ownership_request", "error": "to_owner_id is required"}
        clean_to_kind = _clean_optional_str(to_client_kind)
        if clean_to_kind not in VALID_CLIENT_KINDS:
            return 400, {
                "ok": False,
                "error_code": "invalid_ownership_request",
                "error": f"to_client_kind must be one of {sorted(VALID_CLIENT_KINDS)}, got {to_client_kind!r}",
            }
        if type(force) is not bool:
            return 400, {"ok": False, "error_code": "invalid_ownership_request", "error": "force must be a boolean"}

        clean_from_owner = _clean_optional_str(from_owner_id)
        clean_from_token = _clean_optional_str(from_token)
        clean_to_session = _clean_optional_str(to_session_id)
        clean_reason = _clean_optional_str(reason) or ("forced_handoff" if force else "deliberate_handoff")
        clean_boot = _clean_optional_str(boot_id)
        try:
            resolved_ttl = _parse_positive_float(
                ttl_s,
                field="ttl_s",
                default=self.default_ttl_s,
                maximum=MAX_LEASE_TTL_S,
            )
            parsed_expected = _parse_optional_int(expected_epoch, field="expected_epoch")
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error_code": "invalid_ownership_request", "error": str(exc)}

        with self._lock:
            now = float(self._clock())
            self._expire_if_needed_locked(now)

            if clean_boot is not None and clean_boot != self.boot_id:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_boot_mismatch",
                    message=(
                        f"Controller restarted (expected boot_id={clean_boot!r}, "
                        f"current boot_id={self.boot_id!r})"
                    ),
                )

            if is_busy:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_busy",
                    message="Cannot hand off command ownership while arm motion or transfer is active",
                )

            if parsed_expected is not None and parsed_expected != self._epoch:
                return 409, self._conflict_payload_locked(
                    now,
                    error_code="command_owner_stale_epoch",
                    message=f"Expected epoch {parsed_expected} does not match current epoch {self._epoch}",
                )

            previous = self._active
            if previous is not None:
                if not force:
                    if (
                        clean_from_owner != previous.owner_id
                        or clean_from_token is None
                        or not hmac.compare_digest(clean_from_token, previous.owner_token)
                    ):
                        if clean_from_token is not None and clean_from_token in self._token_history:
                            hist = self._token_history[clean_from_token]
                            code = (
                                "command_owner_expired"
                                if hist.status == "expired"
                                else "command_owner_stale_epoch"
                            )
                            return 409, self._conflict_payload_locked(
                                now,
                                error_code=code,
                                message=(
                                    f"Handoff rejected: source token for {hist.owner_id!r} "
                                    f"(epoch={hist.epoch}) is {hist.status}"
                                ),
                            )
                        return 409, self._conflict_payload_locked(
                            now,
                            error_code="command_owner_conflict",
                            message=(
                                f"Cooperative handoff requires matching from_owner_id and from_token "
                                f"for active owner {previous.owner_id!r}"
                            ),
                        )
                _remember_bounded(
                    self._token_history,
                    previous.owner_token,
                    _TokenHistoryEntry(
                        owner_id=previous.owner_id,
                        epoch=previous.epoch,
                        status="handed_off",
                        ended_at=now,
                    ),
                )
            else:
                if not force and (clean_from_owner is not None or clean_from_token is not None):
                    if clean_from_token is not None and clean_from_token in self._token_history:
                        hist = self._token_history[clean_from_token]
                        code = (
                            "command_owner_expired"
                            if hist.status == "expired"
                            else "command_owner_stale_epoch"
                        )
                        return 409, self._conflict_payload_locked(
                            now,
                            error_code=code,
                            message=(
                                f"Handoff rejected: source token for {hist.owner_id!r} "
                                f"(epoch={hist.epoch}) is {hist.status}"
                            ),
                        )
                    return 409, self._conflict_payload_locked(
                        now,
                        error_code="command_owner_conflict",
                        message="Handoff rejected: specified from_owner does not hold an active lease",
                    )

            self._epoch += 1
            new_token = f"own-{secrets.token_hex(16)}"
            new_lease = OwnerLease(
                owner_id=clean_to_owner,
                client_kind=clean_to_kind,
                owner_token=new_token,
                epoch=self._epoch,
                boot_id=self.boot_id,
                session_id=clean_to_session,
                reason=clean_reason,
                claimed_at=now,
                renewed_at=now,
                expires_at=now + resolved_ttl,
                ttl_s=resolved_ttl,
            )
            self._active = new_lease
            self._last_transition = {
                "type": "forced_handoff" if force else "handoff",
                "from_owner_id": previous.owner_id if previous is not None else None,
                "from_epoch": previous.epoch if previous is not None else None,
                "to_owner_id": new_lease.owner_id,
                "to_client_kind": new_lease.client_kind,
                "epoch": new_lease.epoch,
                "forced": force,
                "reason": clean_reason,
                "at": now,
            }
            return 200, {
                "ok": True,
                "forced": force,
                "previous_owner_id": previous.owner_id if previous is not None else None,
                "previous_epoch": previous.epoch if previous is not None else None,
                "owner_token": new_token,
                "lease": new_lease.public_dict(now=now),
                "command_owner": self._snapshot_locked(now),
            }

    def authorize_motion(self, headers: Any) -> dict[str, Any] | None:
        """Authorize a motion/mutation request between moves.

        Returns ``None`` when permitted, or a 409 JSON error payload when refused.
        Never runs on a timer and never aborts an already-running motion.
        """
        hdrs = extract_ownership_headers(headers)
        owner_id = hdrs["owner_id"]
        owner_token = hdrs["owner_token"]
        owner_epoch_raw = hdrs["owner_epoch"]
        boot_id = hdrs["boot_id"]
        client_kind = hdrs["client_kind"]

        with self._lock:
            now = float(self._clock())
            self._expire_if_needed_locked(now)

            if boot_id is not None and boot_id != self.boot_id:
                return self._conflict_payload_locked(
                    now,
                    error_code="command_owner_boot_mismatch",
                    message=(
                        f"Controller restarted (header boot_id={boot_id!r}, "
                        f"server boot_id={self.boot_id!r}); re-claim ownership"
                    ),
                )

            owner_epoch: int | None = None
            if owner_epoch_raw is not None:
                try:
                    owner_epoch = int(owner_epoch_raw)
                except ValueError:
                    return self._conflict_payload_locked(
                        now,
                        error_code="command_owner_stale_epoch",
                        message=f"Invalid ownership epoch header: {owner_epoch_raw!r}",
                    )
                if owner_epoch <= 0:
                    return self._conflict_payload_locked(
                        now,
                        error_code="command_owner_stale_epoch",
                        message=f"Ownership epoch must be > 0, got {owner_epoch}",
                    )

            if owner_token is not None and owner_token in self._token_history:
                hist = self._token_history[owner_token]
                if hist.status == "expired":
                    return self._conflict_payload_locked(
                        now,
                        error_code="command_owner_expired",
                        message=(
                            f"Command ownership lease for {hist.owner_id!r} "
                            f"(epoch={hist.epoch}) expired; claim a new lease"
                        ),
                    )
                return self._conflict_payload_locked(
                    now,
                    error_code="command_owner_stale_epoch",
                    message=(
                        f"Command ownership token for {hist.owner_id!r} "
                        f"(epoch={hist.epoch}) was {hist.status}; current epoch is {self._epoch}"
                    ),
                )

            active = self._active
            if active is not None:
                token_matches = (
                    owner_token is not None and hmac.compare_digest(owner_token, active.owner_token)
                )
                id_matches = owner_id == active.owner_id
                epoch_matches = owner_epoch == active.epoch
                kind_matches = client_kind is None or client_kind == active.client_kind
                if id_matches and token_matches and epoch_matches and kind_matches:
                    return None
                if owner_epoch is not None and owner_epoch < active.epoch:
                    return self._conflict_payload_locked(
                        now,
                        error_code="command_owner_stale_epoch",
                        message=(
                            f"Stale ownership epoch {owner_epoch} < active epoch {active.epoch} "
                            f"(held by {active.owner_id!r})"
                        ),
                    )
                if id_matches and owner_epoch is not None and not epoch_matches:
                    return self._conflict_payload_locked(
                        now,
                        error_code="command_owner_stale_epoch",
                        message=(
                            f"Ownership epoch mismatch for {active.owner_id!r}: "
                            f"got {owner_epoch}, active is {active.epoch}"
                        ),
                    )
                return self._conflict_payload_locked(
                    now,
                    error_code="command_owner_conflict",
                    message=(
                        f"Command ownership is held by {active.owner_id!r} "
                        f"({active.client_kind}, epoch={active.epoch}); non-owner motion refused"
                    ),
                )

            # Server is currently unclaimed.
            presented_credentials = any(
                val is not None for val in (owner_id, owner_token, owner_epoch)
            )
            if presented_credentials:
                return self._conflict_payload_locked(
                    now,
                    error_code="command_owner_stale_epoch",
                    message=(
                        "Presented ownership credentials do not match any active lease "
                        "(lease expired, released, or server restarted); re-claim ownership"
                    ),
                )

            if self.require_explicit_owner:
                return self._conflict_payload_locked(
                    now,
                    error_code="command_owner_required",
                    message="Explicit command ownership claim is required before issuing motion commands",
                )

            return None

    def record_estop(
        self,
        *,
        actor_id: Any = None,
        client_kind: Any = None,
        reason: Any = None,
    ) -> dict[str, Any]:
        clean_actor = _clean_optional_str(actor_id) or "anonymous"
        clean_kind = _clean_optional_str(client_kind)
        clean_reason = _clean_optional_str(reason) or "estop"
        with self._lock:
            now = float(self._clock())
            self._last_estop_by = clean_actor
            self._last_estop_client_kind = clean_kind
            self._last_estop_at = now
            self._last_transition = {
                "type": "estop",
                "actor_id": clean_actor,
                "client_kind": clean_kind,
                "reason": clean_reason,
                "at": now,
            }
            return self._snapshot_locked(now)


def _extract_arm_power_signals(arm_state: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(arm_state, Mapping):
        return {
            "present": False,
            "connected": None,
            "stale": True,
            "estop_triggered": False,
            "awake": None,
            "any_torque_on": False,
            "gripper_torque_on": False,
            "is_energized": False,
            "gripper_pct": None,
            "ambiguous": True,
        }
    connected = arm_state.get("connected")
    stale = bool(arm_state.get("stale", False))
    estop_triggered = bool(arm_state.get("estop_triggered", False))
    torque_map = arm_state.get("torque_enabled")
    has_torque_map = isinstance(torque_map, Mapping) and len(torque_map) > 0
    any_torque_on = any(bool(v) for v in torque_map.values()) if has_torque_map else False
    gripper_torque_on = bool(torque_map.get("gripper")) if has_torque_map and "gripper" in torque_map else False
    awake_raw = arm_state.get("awake")
    awake = bool(awake_raw) if isinstance(awake_raw, bool) else None
    is_energized = bool(awake is True or any_torque_on)

    gripper_pct: float | None = None
    positions = arm_state.get("positions")
    if isinstance(positions, Mapping) and positions.get("gripper") is not None:
        try:
            val = float(positions["gripper"])
            if math.isfinite(val):
                gripper_pct = val
        except (TypeError, ValueError):
            gripper_pct = None

    ambiguous = (
        connected is not True
        or stale
        or (awake is None and not has_torque_map)
    )
    return {
        "present": True,
        "connected": connected if isinstance(connected, bool) else None,
        "stale": stale,
        "estop_triggered": estop_triggered,
        "awake": awake,
        "any_torque_on": any_torque_on,
        "gripper_torque_on": gripper_torque_on,
        "is_energized": is_energized,
        "gripper_pct": gripper_pct,
        "ambiguous": ambiguous,
    }


def classify_powered_hold(
    transfer: Mapping[str, Any] | None,
    last_transfer: Mapping[str, Any] | None,
    arm_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify powered-hold state into one of ``unknown``, ``energized``, ``retained``, ``cleared``.

    Grounded in the December 20 13:58 F1->D1 failed pickup:
    ``stage='pickup_verify'``, ``error='wrist_exposure_unstable'``,
    ``pickup_alignment.wrist_recovery='unresolved_possible_load'``,
    ``pickup_alignment.before_lift.held=True``, ``arm.awake=True``,
    ``positions.gripper=6.631%``, all 6 ``torque_enabled=1`` -> ``"retained"``.
    """
    tr = transfer if isinstance(transfer, Mapping) else {}
    lt = last_transfer if isinstance(last_transfer, Mapping) else {}
    power = _extract_arm_power_signals(arm_state)

    from_sq = _clean_optional_str(lt.get("from_sq") or tr.get("from_sq"))
    to_sq = _clean_optional_str(lt.get("to_sq") or tr.get("to_sq"))
    stage = _clean_optional_str(lt.get("stage"))
    stage_lower = (stage or "").lower()
    transfer_error = _clean_optional_str(lt.get("error") or tr.get("error"))

    pickup_alignment = lt.get("pickup_alignment") if isinstance(lt.get("pickup_alignment"), Mapping) else {}
    before_lift = (
        pickup_alignment.get("before_lift")
        if isinstance(pickup_alignment.get("before_lift"), Mapping)
        else {}
    )
    wrist_grasp_verify = (
        lt.get("wrist_grasp_verify")
        if isinstance(lt.get("wrist_grasp_verify"), Mapping)
        else {}
    )
    wrist_recovery = _clean_optional_str(
        pickup_alignment.get("wrist_recovery") or lt.get("wrist_recovery")
    )
    before_lift_held = (
        before_lift.get("held") if isinstance(before_lift.get("held"), bool) else None
    )
    verify_held = (
        wrist_grasp_verify.get("held")
        if isinstance(wrist_grasp_verify.get("held"), bool)
        else None
    )

    held_gripper_pct: float | None = None
    for candidate in (
        power["gripper_pct"],
        lt.get("held_gripper_pct"),
        pickup_alignment.get("opening_pct"),
    ):
        if candidate is not None:
            try:
                val = float(candidate)
                if math.isfinite(val):
                    held_gripper_pct = val
                    break
            except (TypeError, ValueError):
                pass

    transfer_running = bool(tr.get("running", False))
    failed = bool(lt) and (
        lt.get("ok") is False or bool(lt.get("aborted")) or bool(lt.get("error"))
    )
    unresolved_recovery = bool(wrist_recovery and "unresolved" in wrist_recovery.lower())
    is_hold_risk = (
        not transfer_running
        and failed
        and (
            stage_lower in HOLD_RISK_STAGES
            or unresolved_recovery
            or before_lift_held is True
        )
    )

    if not is_hold_risk:
        return {
            "state": "cleared",
            "reason": "no_unresolved_powered_hold",
            "hold_risk": False,
            "from_sq": from_sq,
            "to_sq": to_sq,
            "stage": stage,
            "transfer_error": transfer_error,
            "wrist_recovery": wrist_recovery,
            "before_lift_held": before_lift_held,
            "arm_connected": power["connected"],
            "arm_awake": power["awake"],
            "any_torque_on": power["any_torque_on"],
            "gripper_pct": power["gripper_pct"],
            "estop_triggered": power["estop_triggered"],
        }

    # Unresolved hold-risk failure exists.
    if power["ambiguous"] or power["estop_triggered"]:
        reason = (
            "estop_after_unresolved_hold"
            if power["estop_triggered"]
            else (
                "arm_disconnected_after_unresolved_hold"
                if power["connected"] is False
                else "arm_state_unknown_after_unresolved_hold"
            )
        )
        return {
            "state": "unknown",
            "reason": reason,
            "hold_risk": True,
            "from_sq": from_sq,
            "to_sq": to_sq,
            "stage": stage,
            "transfer_error": transfer_error,
            "wrist_recovery": wrist_recovery,
            "before_lift_held": before_lift_held,
            "arm_connected": power["connected"],
            "arm_awake": power["awake"],
            "any_torque_on": power["any_torque_on"],
            "gripper_pct": power["gripper_pct"],
            "estop_triggered": power["estop_triggered"],
        }

    if not power["is_energized"]:
        # Failed pickup/carry with torque now off, without verified recovery/inspection:
        # fail closed as "unknown" (never silently cleared).
        return {
            "state": "unknown",
            "reason": "unverified_deenergized_after_failed_pickup",
            "hold_risk": True,
            "from_sq": from_sq,
            "to_sq": to_sq,
            "stage": stage,
            "transfer_error": transfer_error,
            "wrist_recovery": wrist_recovery,
            "before_lift_held": before_lift_held,
            "arm_connected": power["connected"],
            "arm_awake": power["awake"],
            "any_torque_on": power["any_torque_on"],
            "gripper_pct": power["gripper_pct"],
            "estop_triggered": power["estop_triggered"],
        }

    # Connected, energized, not estopped after hold-risk failure:
    # distinguish confirmed/strong retention ("retained") from powered ambiguous jaws ("energized").
    gripper_closed_or_unknown = (
        held_gripper_pct is None or held_gripper_pct < SAFE_RECOVERY_GRIPPER_OPEN_PCT
    )
    retained_evidence = (
        before_lift_held is True
        or verify_held is True
        or (unresolved_recovery and power["gripper_torque_on"] and gripper_closed_or_unknown)
    )
    if retained_evidence and gripper_closed_or_unknown:
        return {
            "state": "retained",
            "reason": (
                f"{transfer_error or 'failed_pickup'}: powered arm holding confirmed load "
                f"(stage={stage or 'unknown'}, gripper={held_gripper_pct})"
            ),
            "hold_risk": True,
            "from_sq": from_sq,
            "to_sq": to_sq,
            "stage": stage,
            "transfer_error": transfer_error,
            "wrist_recovery": wrist_recovery,
            "before_lift_held": before_lift_held,
            "arm_connected": power["connected"],
            "arm_awake": power["awake"],
            "any_torque_on": power["any_torque_on"],
            "gripper_pct": power["gripper_pct"],
            "estop_triggered": power["estop_triggered"],
        }

    return {
        "state": "energized",
        "reason": (
            f"{transfer_error or 'failed_pickup'}: arm energized after failed "
            f"{stage or 'grasp'} without confirmed retention"
        ),
        "hold_risk": True,
        "from_sq": from_sq,
        "to_sq": to_sq,
        "stage": stage,
        "transfer_error": transfer_error,
        "wrist_recovery": wrist_recovery,
        "before_lift_held": before_lift_held,
        "arm_connected": power["connected"],
        "arm_awake": power["awake"],
        "any_torque_on": power["any_torque_on"],
        "gripper_pct": power["gripper_pct"],
        "estop_triggered": power["estop_triggered"],
    }


def _compute_incident_id(
    boot_id: str,
    transfer: Mapping[str, Any] | None,
    last_transfer: Mapping[str, Any] | None,
) -> str:
    tr = transfer if isinstance(transfer, Mapping) else {}
    lt = last_transfer if isinstance(last_transfer, Mapping) else {}
    from_sq = str(lt.get("from_sq") or tr.get("from_sq") or "UNK")
    to_sq = str(lt.get("to_sq") or tr.get("to_sq") or "UNK")
    stage = str(lt.get("stage") or "unknown")
    err = str(lt.get("error") or tr.get("error") or "unknown")
    started = tr.get("started_at")
    finished = tr.get("finished_at")
    material = f"{boot_id}|{from_sq}|{to_sq}|{stage}|{err}|{started}|{finished}".encode("utf-8")
    digest = hashlib.sha256(material).hexdigest()[:12]
    return f"hold-{from_sq}-{to_sq}-{stage}-{digest}"


class PoweredHoldGuard:
    """Fail-closed powered-hold guard and deliberate recovery controller (``sim2claw.powered_hold.v1``)."""

    def __init__(
        self,
        *,
        boot_id: str,
        clock: Callable[[], float] = time.time,
        check_ttl_s: float = DEFAULT_CHECK_TTL_S,
        default_recovery_ttl_s: float = DEFAULT_RECOVERY_TTL_S,
        state_path: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.boot_id = _clean_optional_str(boot_id) or f"boot-{uuid4().hex}"
        self._clock = clock
        self._state_path: Path | None = Path(state_path) if state_path is not None else None
        self.check_ttl_s = _parse_positive_float(
            check_ttl_s,
            field="check_ttl_s",
            default=DEFAULT_CHECK_TTL_S,
            maximum=MAX_LEASE_TTL_S,
        )
        self.default_recovery_ttl_s = _parse_positive_float(
            default_recovery_ttl_s,
            field="default_recovery_ttl_s",
            default=DEFAULT_RECOVERY_TTL_S,
            maximum=MAX_RECOVERY_TTL_S,
        )
        self._state: str = "cleared"
        self._incident_id: str | None = None
        self._reason: str | None = None
        self._port: str | None = None
        self._from_sq: str | None = None
        self._to_sq: str | None = None
        self._stage: str | None = None
        self._transfer_error: str | None = None
        self._transfer_started_at: float | None = None
        self._transfer_finished_at: float | None = None
        self._arm_awake: bool | None = None
        self._gripper_opening_pct: float | None = None
        self._gripper_torque_enabled: bool | None = None
        self._wrist_recovery: str | None = None
        self._before_lift_held: bool | None = None
        self._detected_at: float | None = None
        self._updated_at: float | None = None

        self._active_check_id: str | None = None
        self._check_issued_at: float | None = None
        self._check_expires_at: float | None = None
        self._expired_check_ids: OrderedDict[str, str] = OrderedDict()

        self._recovery_active: bool = False
        self._recovery_id: str | None = None
        self._recovery_token: str | None = None
        self._recovery_operator_id: str | None = None
        self._recovery_reason: str | None = None
        self._recovery_started_at: float | None = None
        self._recovery_expires_at: float | None = None
        self._recovery_steps: list[dict[str, Any]] = []
        self._expired_recovery_tokens: OrderedDict[str, str] = OrderedDict()

        self._cleared_incidents: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._last_clearance: dict[str, Any] | None = None
        self._last_transition: dict[str, Any] | None = None

        if self._state_path is not None and self._state_path.exists():
            with self._lock:
                self._load_persisted_state_locked()

    def _persist_state_locked(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        if self._state in POWERED_HOLD_ACTIVE_STATES:
            payload: dict[str, Any] = {
                "schema": POWERED_HOLD_SCHEMA,
                "state": self._state,
                "active": True,
                "incident_id": self._incident_id,
                "boot_id": self.boot_id,
                "reason": self._reason,
                "port": self._port,
                "from_sq": self._from_sq,
                "to_sq": self._to_sq,
                "stage": self._stage,
                "transfer_error": self._transfer_error,
                "transfer_started_at": self._transfer_started_at,
                "transfer_finished_at": self._transfer_finished_at,
                "arm_awake": self._arm_awake,
                "gripper_opening_pct": self._gripper_opening_pct,
                "gripper_torque_enabled": self._gripper_torque_enabled,
                "wrist_recovery": self._wrist_recovery,
                "before_lift_held": self._before_lift_held,
                "detected_at": self._detected_at,
                "updated_at": self._updated_at,
                "last_transition": dict(self._last_transition) if isinstance(self._last_transition, dict) else None,
            }
        else:
            payload = {
                "schema": POWERED_HOLD_SCHEMA,
                "state": "cleared",
                "active": False,
                "boot_id": self.boot_id,
                "updated_at": self._updated_at,
                "last_clearance": dict(self._last_clearance) if isinstance(self._last_clearance, dict) else None,
                "last_transition": dict(self._last_transition) if isinstance(self._last_transition, dict) else None,
            }
        tmp_path = self._state_path.parent / (
            f".{self._state_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self._state_path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

    def _fail_closed_corrupt_state_locked(self, now: float) -> None:
        self._state = "unknown"
        self._incident_id = f"hold-corrupt-state-{self.boot_id[-8:]}"
        self._reason = "powered_hold_state_file_corrupt"
        self._detected_at = now
        self._updated_at = now
        self._recovery_active = False
        self._mint_check_locked(now)
        self._last_transition = {
            "from": "unknown",
            "to": "unknown",
            "event": "corrupt_state_file",
            "incident_id": self._incident_id,
            "reason": self._reason,
            "at": now,
        }

    def _load_persisted_state_locked(self) -> None:
        if self._state_path is None:
            return
        now = float(self._clock())
        try:
            raw_text = self._state_path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._fail_closed_corrupt_state_locked(now)
            return

        if not isinstance(payload, dict):
            self._fail_closed_corrupt_state_locked(now)
            return

        saved_state = _clean_optional_str(payload.get("state"))
        if saved_state not in POWERED_HOLD_STATES:
            self._fail_closed_corrupt_state_locked(now)
            return

        if saved_state in POWERED_HOLD_ACTIVE_STATES:
            saved_incident = _clean_optional_str(payload.get("incident_id"))
            if not saved_incident:
                self._fail_closed_corrupt_state_locked(now)
                return

            def _opt_float(key: str) -> float | None:
                val = payload.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    return float(val)
                return None

            def _opt_bool(key: str) -> bool | None:
                val = payload.get(key)
                return val if isinstance(val, bool) else None

            self._state = saved_state
            self._incident_id = saved_incident
            self._reason = _clean_optional_str(payload.get("reason"))
            self._port = _clean_optional_str(payload.get("port"))
            self._from_sq = _clean_optional_str(payload.get("from_sq"))
            self._to_sq = _clean_optional_str(payload.get("to_sq"))
            self._stage = _clean_optional_str(payload.get("stage"))
            self._transfer_error = _clean_optional_str(payload.get("transfer_error"))
            self._transfer_started_at = _opt_float("transfer_started_at")
            self._transfer_finished_at = _opt_float("transfer_finished_at")
            self._arm_awake = _opt_bool("arm_awake")
            self._gripper_opening_pct = _opt_float("gripper_opening_pct")
            self._gripper_torque_enabled = _opt_bool("gripper_torque_enabled")
            self._wrist_recovery = _clean_optional_str(payload.get("wrist_recovery"))
            self._before_lift_held = _opt_bool("before_lift_held")
            self._detected_at = _opt_float("detected_at") or now
            self._updated_at = _opt_float("updated_at") or now
            self._recovery_active = False
            self._mint_check_locked(now)
            self._last_transition = {
                "from": self._state,
                "to": self._state,
                "event": "restored_after_restart",
                "incident_id": self._incident_id,
                "previous_boot_id": payload.get("boot_id"),
                "at": now,
            }
            return

        # saved_state == "cleared"
        if isinstance(payload.get("last_clearance"), dict):
            self._last_clearance = dict(payload["last_clearance"])
        if isinstance(payload.get("last_transition"), dict):
            self._last_transition = dict(payload["last_transition"])
        self._state = "cleared"

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._state in POWERED_HOLD_ACTIVE_STATES

    def _mint_check_locked(self, now: float) -> None:
        if self._active_check_id is not None:
            _remember_bounded(self._expired_check_ids, self._active_check_id, self._incident_id or "")
        self._active_check_id = f"chk-{secrets.token_hex(8)}"
        self._check_issued_at = now
        self._check_expires_at = now + self.check_ttl_s

    def _ensure_fresh_check_locked(self, now: float) -> None:
        if self._state not in POWERED_HOLD_ACTIVE_STATES:
            self._active_check_id = None
            self._check_issued_at = None
            self._check_expires_at = None
            return
        if (
            self._active_check_id is None
            or self._check_expires_at is None
            or now >= self._check_expires_at
        ):
            self._mint_check_locked(now)

    def _deactivate_recovery_locked(self, reason: str, now: float) -> None:
        if self._recovery_token is not None:
            _remember_bounded(self._expired_recovery_tokens, self._recovery_token, reason)
        self._recovery_active = False
        self._recovery_id = None
        self._recovery_token = None
        self._recovery_operator_id = None
        self._recovery_reason = None
        self._recovery_started_at = None
        self._recovery_expires_at = None
        self._recovery_steps = []
        self._updated_at = now

    def _expire_recovery_if_needed_locked(self, now: float) -> None:
        if (
            self._recovery_active
            and self._recovery_expires_at is not None
            and now >= self._recovery_expires_at
        ):
            self._deactivate_recovery_locked("expired", now)

    def _snapshot_locked(self, now: float) -> dict[str, Any]:
        self._expire_recovery_if_needed_locked(now)
        self._ensure_fresh_check_locked(now)
        active = self._state in POWERED_HOLD_ACTIVE_STATES
        inspection_check = (
            {
                "check_id": self._active_check_id,
                "incident_id": self._incident_id,
                "boot_id": self.boot_id,
                "issued_at": self._check_issued_at,
                "expires_at": self._check_expires_at,
            }
            if active and self._active_check_id is not None
            else None
        )
        if not active:
            permitted = ["*"]
            permitted_ops = ["status", "estop", "jog", "power", "move", "transfer", "correction"]
        elif self._recovery_active:
            permitted = list(ALWAYS_ALLOWED_ENDPOINTS) + sorted(RECOVERY_PERMITTED_ENDPOINTS)
            permitted_ops = ["status", "estop", "inspect_empty", "deliberate_recovery", "recovery_move"]
        else:
            permitted = list(ALWAYS_ALLOWED_ENDPOINTS)
            permitted_ops = (
                ["status", "estop", "inspect_empty", "deliberate_recovery"]
                if self._state in ("retained", "energized")
                else ["status", "estop", "inspect_empty"]
            )

        clearance_mode = (
            str(self._last_clearance.get("mode"))
            if isinstance(self._last_clearance, dict) and self._last_clearance.get("mode")
            else ("idle_nominal" if not active else "none")
        )
        return {
            "schema": POWERED_HOLD_SCHEMA,
            "boot_id": self.boot_id,
            "state": self._state,
            "active": active,
            "incident_id": self._incident_id,
            "reason": self._reason,
            "port": self._port,
            "from_sq": self._from_sq,
            "to_sq": self._to_sq,
            "stage": self._stage,
            "error": self._transfer_error,
            "transfer_error": self._transfer_error,
            "transfer_started_at": self._transfer_started_at,
            "transfer_finished_at": self._transfer_finished_at,
            "observation_time_epoch": now,
            "arm_awake": self._arm_awake,
            "gripper_opening_pct": self._gripper_opening_pct,
            "gripper_torque_enabled": self._gripper_torque_enabled,
            "wrist_recovery": self._wrist_recovery,
            "before_lift_held": self._before_lift_held,
            "detected_at": self._detected_at,
            "updated_at": self._updated_at,
            "check_id": self._active_check_id if active else None,
            "check_expires_at": self._check_expires_at if active else None,
            "recovery_active": self._recovery_active,
            "recovery_id": self._recovery_id,
            "recovery_operator_id": self._recovery_operator_id,
            "recovery_reason": self._recovery_reason,
            "recovery_started_at": self._recovery_started_at,
            "recovery_expires_at": self._recovery_expires_at,
            "recovery_step_count": len(self._recovery_steps),
            "inspection_check": inspection_check,
            "clearance_mode": clearance_mode,
            "cleared_at": self._last_clearance.get("cleared_at") if isinstance(self._last_clearance, dict) else None,
            "cleared_by": self._last_clearance.get("operator_id") if isinstance(self._last_clearance, dict) else None,
            "permitted_operations": permitted_ops,
            "permitted_endpoints": permitted,
            "last_clearance": dict(self._last_clearance) if self._last_clearance else None,
            "last_transition": dict(self._last_transition) if self._last_transition else None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(float(self._clock()))

    def evaluate_transfer_receipt(
        self,
        transfer: Mapping[str, Any] | None,
        last_transfer: Mapping[str, Any] | None,
        arm_state: Mapping[str, Any] | None = None,
        *,
        allow_auto_clear: bool = False,
    ) -> dict[str, Any]:
        classified = classify_powered_hold(transfer, last_transfer, arm_state)
        power = _extract_arm_power_signals(arm_state)
        tr_map = transfer if isinstance(transfer, Mapping) else {}
        arm_port = _clean_optional_str(arm_state.get("port")) if isinstance(arm_state, Mapping) else None
        started_raw = tr_map.get("started_at")
        finished_raw = tr_map.get("finished_at")
        started_val = float(started_raw) if isinstance(started_raw, (int, float)) and not isinstance(started_raw, bool) else None
        finished_val = float(finished_raw) if isinstance(finished_raw, (int, float)) and not isinstance(finished_raw, bool) else None
        with self._lock:
            now = float(self._clock())
            if arm_port is not None:
                self._port = arm_port
            if power["present"]:
                self._arm_awake = power["awake"]
                self._gripper_opening_pct = power["gripper_pct"]
                self._gripper_torque_enabled = power["gripper_torque_on"]
            if not classified["hold_risk"]:
                if allow_auto_clear or self._state == "cleared":
                    prev_state = self._state
                    if self._recovery_active:
                        self._deactivate_recovery_locked("reset", now)
                    self._state = "cleared"
                    self._incident_id = None
                    self._reason = classified["reason"]
                    self._from_sq = classified["from_sq"]
                    self._to_sq = classified["to_sq"]
                    self._stage = classified["stage"]
                    self._transfer_error = classified["transfer_error"]
                    self._transfer_started_at = started_val
                    self._transfer_finished_at = finished_val
                    self._wrist_recovery = classified["wrist_recovery"]
                    self._before_lift_held = classified["before_lift_held"]
                    self._detected_at = None
                    self._updated_at = now
                    if prev_state != "cleared":
                        self._persist_state_locked()
                return self._snapshot_locked(now)

            incident_id = _compute_incident_id(self.boot_id, transfer, last_transfer)
            if not allow_auto_clear and incident_id in self._cleared_incidents:
                return self._snapshot_locked(now)

            same_incident = self._incident_id == incident_id and self._state in POWERED_HOLD_ACTIVE_STATES
            if not same_incident:
                if self._recovery_active:
                    self._deactivate_recovery_locked("new_incident", now)
                self._incident_id = incident_id
                self._detected_at = now
                self._mint_check_locked(now)

            prev_state = self._state
            self._state = classified["state"]
            self._reason = classified["reason"]
            self._from_sq = classified["from_sq"]
            self._to_sq = classified["to_sq"]
            self._stage = classified["stage"]
            self._transfer_error = classified["transfer_error"]
            self._transfer_started_at = started_val
            self._transfer_finished_at = finished_val
            self._wrist_recovery = classified["wrist_recovery"]
            self._before_lift_held = classified["before_lift_held"]
            self._updated_at = now
            self._last_transition = {
                "from": prev_state,
                "to": self._state,
                "incident_id": incident_id,
                "reason": self._reason,
                "at": now,
            }
            self._persist_state_locked()
            return self._snapshot_locked(now)

    def reconcile_startup_arm_state(self, arm_state: Mapping[str, Any] | None) -> dict[str, Any]:
        """Reconcile controller boot state against physical arm power telemetry.

        If a persisted hold is already active, delegates to :meth:`observe_arm_state`.
        If state is ``cleared`` but the arm reports energized servos on startup with no
        active transfer, fails closed into ``retained`` (when gripper torque is enabled
        and jaws are closed/unknown) or ``energized``.
        """
        with self._lock:
            if self._state in POWERED_HOLD_ACTIVE_STATES:
                return self.observe_arm_state(arm_state)
            power = _extract_arm_power_signals(arm_state)
            arm_port = _clean_optional_str(arm_state.get("port")) if isinstance(arm_state, Mapping) else None
            now = float(self._clock())
            if arm_port is not None:
                self._port = arm_port
            if power["present"]:
                self._arm_awake = power["awake"]
                self._gripper_opening_pct = power["gripper_pct"]
                self._gripper_torque_enabled = power["gripper_torque_on"]
            if (
                self._state == "cleared"
                and power["present"]
                and power["connected"] is True
                and not power["stale"]
                and not power["estop_triggered"]
                and power["is_energized"]
            ):
                gripper_closed_or_unknown = (
                    power["gripper_pct"] is None
                    or power["gripper_pct"] < SAFE_RECOVERY_GRIPPER_OPEN_PCT
                )
                if power["gripper_torque_on"] and gripper_closed_or_unknown:
                    target_state = "retained"
                    reason = (
                        "arm_energized_on_controller_startup: powered servos with "
                        f"closed/unknown gripper ({power['gripper_pct']}%)"
                    )
                else:
                    target_state = "energized"
                    reason = "arm_energized_on_controller_startup: servos energized on controller boot"
                digest = hashlib.sha256(
                    f"{self.boot_id}|{arm_port}|{target_state}|{now}".encode("utf-8")
                ).hexdigest()[:12]
                incident_id = f"hold-startup-{target_state}-{digest}"
                self._state = target_state
                self._incident_id = incident_id
                self._reason = reason
                self._detected_at = now
                self._updated_at = now
                self._recovery_active = False
                self._mint_check_locked(now)
                self._last_transition = {
                    "from": "cleared",
                    "to": target_state,
                    "event": "startup_reconcile",
                    "incident_id": incident_id,
                    "reason": reason,
                    "at": now,
                }
                self._persist_state_locked()
            return self._snapshot_locked(now)

    def observe_arm_state(self, arm_state: Mapping[str, Any] | None) -> dict[str, Any]:
        """Fail closed to ``unknown`` if arm disconnects, goes stale, or E-STOPs during an active hold."""
        power = _extract_arm_power_signals(arm_state)
        arm_port = _clean_optional_str(arm_state.get("port")) if isinstance(arm_state, Mapping) else None
        with self._lock:
            now = float(self._clock())
            if arm_port is not None:
                self._port = arm_port
            if power["present"]:
                self._arm_awake = power["awake"]
                self._gripper_opening_pct = power["gripper_pct"]
                self._gripper_torque_enabled = power["gripper_torque_on"]
            self._expire_recovery_if_needed_locked(now)
            if self._state in ("retained", "energized"):
                if power["estop_triggered"] or power["connected"] is False or power["stale"]:
                    prev = self._state
                    self._state = "unknown"
                    if power["estop_triggered"]:
                        reason = "estop_active_during_powered_hold"
                    elif power["connected"] is False:
                        reason = "arm_disconnected_during_powered_hold"
                    else:
                        reason = "arm_status_stale_during_powered_hold"
                    self._reason = reason
                    if self._recovery_active:
                        self._deactivate_recovery_locked(reason, now)
                    self._mint_check_locked(now)
                    self._updated_at = now
                    self._last_transition = {
                        "from": prev,
                        "to": "unknown",
                        "incident_id": self._incident_id,
                        "reason": reason,
                        "at": now,
                    }
                    self._persist_state_locked()
            return self._snapshot_locked(now)

    def on_estop(self, *, actor_id: str | None = None) -> dict[str, Any]:
        """Transition any active ``retained``/``energized`` hold to ``unknown`` (never ``cleared``)."""
        with self._lock:
            now = float(self._clock())
            mutated = False
            if self._state in ("retained", "energized"):
                prev = self._state
                self._state = "unknown"
                self._reason = f"estop_triggered_during_powered_hold (by {actor_id or 'anonymous'})"
                if self._recovery_active:
                    self._deactivate_recovery_locked("estop", now)
                self._mint_check_locked(now)
                self._updated_at = now
                self._last_transition = {
                    "from": prev,
                    "to": "unknown",
                    "incident_id": self._incident_id,
                    "reason": "estop_during_powered_hold",
                    "actor_id": actor_id or "anonymous",
                    "at": now,
                }
                mutated = True
            elif self._state == "unknown":
                if self._recovery_active:
                    self._deactivate_recovery_locked("estop", now)
                self._mint_check_locked(now)
                self._updated_at = now
                mutated = True
            if mutated:
                self._persist_state_locked()
            return self._snapshot_locked(now)

    def begin_recovery(
        self,
        *,
        incident_id: Any,
        operator_id: Any,
        reason: Any,
        ttl_s: Any = None,
        boot_id: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        clean_incident = _clean_optional_str(incident_id)
        clean_operator = _clean_optional_str(operator_id)
        clean_reason = _clean_optional_str(reason)
        clean_boot = _clean_optional_str(boot_id)
        if not clean_incident or not clean_operator or not clean_reason:
            return 400, {
                "ok": False,
                "error_code": "invalid_recovery_request",
                "error": "incident_id, operator_id, and reason are required",
            }
        try:
            resolved_ttl = _parse_positive_float(
                ttl_s,
                field="ttl_s",
                default=self.default_recovery_ttl_s,
                maximum=MAX_RECOVERY_TTL_S,
            )
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error_code": "invalid_recovery_request", "error": str(exc)}

        with self._lock:
            now = float(self._clock())
            self._expire_recovery_if_needed_locked(now)

            if clean_boot is not None and clean_boot != self.boot_id:
                return 409, {
                    "ok": False,
                    "error_code": "powered_hold_clearance_mismatch",
                    "error": (
                        f"Controller boot_id mismatch (got {clean_boot!r}, current {self.boot_id!r})"
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            if self._state not in POWERED_HOLD_ACTIVE_STATES or self._incident_id is None:
                return 409, {
                    "ok": False,
                    "error_code": "powered_hold_not_active",
                    "error": "No active powered hold requires recovery",
                    "powered_hold": self._snapshot_locked(now),
                }

            if clean_incident != self._incident_id:
                code = (
                    "powered_hold_clearance_stale"
                    if clean_incident in self._cleared_incidents
                    else "powered_hold_clearance_mismatch"
                )
                return 409, {
                    "ok": False,
                    "error_code": code,
                    "error": (
                        f"Recovery incident_id mismatch (got {clean_incident!r}, active {self._incident_id!r})"
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            if self._recovery_active:
                self._deactivate_recovery_locked("superseded", now)

            recovery_id = f"rec-{uuid4().hex[:12]}"
            recovery_token = f"rtok-{secrets.token_hex(16)}"
            self._recovery_active = True
            self._recovery_id = recovery_id
            self._recovery_token = recovery_token
            self._recovery_operator_id = clean_operator
            self._recovery_reason = clean_reason
            self._recovery_started_at = now
            self._recovery_expires_at = now + resolved_ttl
            self._recovery_steps = []
            self._updated_at = now
            self._last_transition = {
                "from": self._state,
                "to": self._state,
                "event": "recovery_begin",
                "incident_id": self._incident_id,
                "recovery_id": recovery_id,
                "operator_id": clean_operator,
                "reason": clean_reason,
                "at": now,
            }
            return 200, {
                "ok": True,
                "recovery_id": recovery_id,
                "recovery_token": recovery_token,
                "incident_id": self._incident_id,
                "boot_id": self.boot_id,
                "expires_at": self._recovery_expires_at,
                "powered_hold": self._snapshot_locked(now),
            }

    def authorize_motion(
        self,
        path: str,
        headers: Any,
        *,
        arm_state: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Gate every motion endpoint while powered hold is ``unknown``, ``energized``, or ``retained``.

        Returns ``None`` if permitted, or a 409 error payload if refused.
        """
        if arm_state is not None:
            self.observe_arm_state(arm_state)
        hdrs = extract_recovery_headers(headers)
        rec_token = hdrs["recovery_token"]
        inc_id = hdrs["incident_id"]
        boot_id = hdrs["boot_id"]

        with self._lock:
            now = float(self._clock())
            self._expire_recovery_if_needed_locked(now)

            if self._state == "cleared":
                return None

            if boot_id is not None and boot_id != self.boot_id:
                return {
                    "ok": False,
                    "error_code": "powered_hold_clearance_mismatch",
                    "error": (
                        f"Controller boot_id mismatch during powered hold "
                        f"(got {boot_id!r}, current {self.boot_id!r})"
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            if path not in RECOVERY_PERMITTED_ENDPOINTS:
                return {
                    "ok": False,
                    "error_code": "powered_hold_active",
                    "error": (
                        f"Powered hold active (state={self._state!r}, incident={self._incident_id!r}); "
                        f"{path} is refused. Use deliberate recovery (/api/powered-hold/recovery/begin) "
                        "or fresh inspection clearance."
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            if rec_token is None and inc_id is None:
                return {
                    "ok": False,
                    "error_code": "powered_hold_active",
                    "error": (
                        f"Powered hold active (state={self._state!r}, incident={self._incident_id!r}); "
                        f"ordinary {path} refused with zero bus motion"
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            if rec_token is not None and rec_token in self._expired_recovery_tokens:
                return {
                    "ok": False,
                    "error_code": "powered_hold_clearance_stale",
                    "error": "Recovery token has expired or been revoked; begin a fresh recovery session",
                    "powered_hold": self._snapshot_locked(now),
                }

            if not self._recovery_active or self._recovery_token is None:
                return {
                    "ok": False,
                    "error_code": "powered_hold_active",
                    "error": (
                        f"Powered hold active (state={self._state!r}); no active recovery session"
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            if inc_id != self._incident_id or rec_token is None or not hmac.compare_digest(
                rec_token, self._recovery_token
            ):
                return {
                    "ok": False,
                    "error_code": "powered_hold_clearance_mismatch",
                    "error": "Recovery token or incident_id does not match active powered-hold recovery session",
                    "powered_hold": self._snapshot_locked(now),
                }

            self._recovery_steps.append({"path": path, "at": now})
            return None

    def clear(
        self,
        *,
        incident_id: Any,
        mode: Any,
        operator_id: Any,
        check_id: Any = None,
        recovery_token: Any = None,
        boot_id: Any = None,
        note: Any = None,
        arm_state: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        clean_incident = _clean_optional_str(incident_id)
        clean_mode = _clean_optional_str(mode)
        clean_operator = _clean_optional_str(operator_id)
        clean_check = _clean_optional_str(check_id)
        clean_token = _clean_optional_str(recovery_token)
        clean_boot = _clean_optional_str(boot_id)
        clean_note = _clean_optional_str(note)

        if clean_mode not in ("inspected_empty", "verified_recovery"):
            return 400, {
                "ok": False,
                "error_code": "invalid_clearance_request",
                "error": "mode must be 'inspected_empty' or 'verified_recovery'",
            }
        if not clean_operator:
            return 400, {
                "ok": False,
                "error_code": "invalid_clearance_request",
                "error": "operator_id is required",
            }
        if not clean_incident:
            return 400, {
                "ok": False,
                "error_code": "invalid_clearance_request",
                "error": "incident_id is required",
            }

        with self._lock:
            now = float(self._clock())
            self._expire_recovery_if_needed_locked(now)

            if clean_boot is not None and clean_boot != self.boot_id:
                return 409, {
                    "ok": False,
                    "error_code": "powered_hold_clearance_mismatch",
                    "error": (
                        f"Clearance boot_id mismatch (got {clean_boot!r}, current {self.boot_id!r})"
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            if self._state == "cleared" or self._incident_id is None:
                code = (
                    "powered_hold_clearance_stale"
                    if clean_incident in self._cleared_incidents
                    else "powered_hold_not_active"
                )
                return 409, {
                    "ok": False,
                    "error_code": code,
                    "error": "Powered hold is already cleared or inactive",
                    "powered_hold": self._snapshot_locked(now),
                }

            if clean_incident != self._incident_id:
                code = (
                    "powered_hold_clearance_stale"
                    if clean_incident in self._cleared_incidents
                    else "powered_hold_clearance_mismatch"
                )
                return 409, {
                    "ok": False,
                    "error_code": code,
                    "error": (
                        f"Clearance incident_id mismatch (got {clean_incident!r}, active {self._incident_id!r})"
                    ),
                    "powered_hold": self._snapshot_locked(now),
                }

            clearance_record: dict[str, Any]
            if clean_mode == "inspected_empty":
                if not clean_check:
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_clearance_mismatch",
                        "error": "Fresh check_id is required for mode='inspected_empty'",
                        "powered_hold": self._snapshot_locked(now),
                    }
                if clean_check in self._expired_check_ids:
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_clearance_stale",
                        "error": "Inspection check_id is stale or already consumed; refresh powered-hold status",
                        "powered_hold": self._snapshot_locked(now),
                    }
                if self._active_check_id is None or not hmac.compare_digest(
                    clean_check, self._active_check_id
                ):
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_clearance_mismatch",
                        "error": "Inspection check_id does not match the active powered-hold check",
                        "powered_hold": self._snapshot_locked(now),
                    }
                if self._check_expires_at is None or now >= self._check_expires_at:
                    self._mint_check_locked(now)
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_clearance_stale",
                        "error": "Inspection check_id expired; inspect gripper again with a fresh check",
                        "powered_hold": self._snapshot_locked(now),
                    }
                _remember_bounded(self._expired_check_ids, clean_check, self._incident_id)
                self._active_check_id = None
                self._check_issued_at = None
                self._check_expires_at = None
                clearance_record = {
                    "mode": "inspected_empty",
                    "incident_id": self._incident_id,
                    "boot_id": self.boot_id,
                    "operator_id": clean_operator,
                    "check_id": clean_check,
                    "note": clean_note,
                    "cleared_at": now,
                }
            else:
                # mode == "verified_recovery"
                if not clean_token:
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_clearance_mismatch",
                        "error": "recovery_token is required for mode='verified_recovery'",
                        "powered_hold": self._snapshot_locked(now),
                    }
                if clean_token in self._expired_recovery_tokens:
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_clearance_stale",
                        "error": "Recovery token is expired or already consumed",
                        "powered_hold": self._snapshot_locked(now),
                    }
                if (
                    not self._recovery_active
                    or self._recovery_token is None
                    or not hmac.compare_digest(clean_token, self._recovery_token)
                ):
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_clearance_mismatch",
                        "error": "Recovery token does not match active recovery session",
                        "powered_hold": self._snapshot_locked(now),
                    }
                power = _extract_arm_power_signals(arm_state)
                if power["connected"] is not True or power["stale"]:
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_unsafe_state",
                        "error": "Cannot verify recovery clearance while arm connection is missing or stale",
                        "powered_hold": self._snapshot_locked(now),
                    }
                jaw_open_safe = (
                    power["gripper_pct"] is not None
                    and power["gripper_pct"] >= SAFE_RECOVERY_GRIPPER_OPEN_PCT
                )
                deenergized_safe = not power["is_energized"]
                if not (deenergized_safe or jaw_open_safe):
                    return 409, {
                        "ok": False,
                        "error_code": "powered_hold_unsafe_state",
                        "error": (
                            "Cannot verify recovery clearance while arm is still awake/powered with "
                            f"gripper at {power['gripper_pct']}% (< {SAFE_RECOVERY_GRIPPER_OPEN_PCT}%)"
                        ),
                        "powered_hold": self._snapshot_locked(now),
                    }
                clearance_record = {
                    "mode": "verified_recovery",
                    "incident_id": self._incident_id,
                    "boot_id": self.boot_id,
                    "operator_id": clean_operator,
                    "recovery_id": self._recovery_id,
                    "recovery_step_count": len(self._recovery_steps),
                    "verified_arm_awake": power["is_energized"],
                    "verified_gripper_pct": power["gripper_pct"],
                    "note": clean_note,
                    "cleared_at": now,
                }

            prev_state = self._state
            cleared_id = self._incident_id
            if self._recovery_active:
                self._deactivate_recovery_locked("cleared", now)
            if self._active_check_id is not None:
                _remember_bounded(self._expired_check_ids, self._active_check_id, cleared_id)
                self._active_check_id = None
                self._check_issued_at = None
                self._check_expires_at = None

            _remember_bounded(self._cleared_incidents, cleared_id, clearance_record)
            self._state = "cleared"
            self._incident_id = None
            self._reason = f"cleared:{clean_mode}"
            self._updated_at = now
            self._last_clearance = clearance_record
            self._last_transition = {
                "from": prev_state,
                "to": "cleared",
                "incident_id": cleared_id,
                "mode": clean_mode,
                "operator_id": clean_operator,
                "at": now,
            }
            self._persist_state_locked()
            return 200, {
                "ok": True,
                "cleared": True,
                "clearance": clearance_record,
                "powered_hold": self._snapshot_locked(now),
            }
