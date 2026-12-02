"""Canonical JSON and content identities for capability records."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically (sorted keys, no NaN, compact)."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_of(value: Any) -> str:
    """SHA-256 hex digest of the canonical JSON form of ``value``."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_identity(*modules: Any) -> dict[str, str]:
    """Map module names to the SHA-256 of their source files.

    Used to bind an evaluator manifest or certificate to the exact code that
    produced it; any edit to a listed module changes the identity.
    """

    identity: dict[str, str] = {}
    for module in modules:
        source = getattr(module, "__file__", None)
        if not source:
            raise ValueError(f"module {module!r} has no source file")
        identity[module.__name__] = sha256_file(Path(source))
    return dict(sorted(identity.items()))


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write pretty JSON atomically (temp file + rename)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)
