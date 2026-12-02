"""Certification ledger: the record of which held-out seeds each capability consumed.

One ledger belongs to one registry: ``<registry root>/certification-ledger.jsonl``
(:func:`ledger_path_for`). It is the authority for both certification
(:func:`sim2claw.capability.evaluator.certify` refuses held-out seeds already
consumed for a capability) and publication
(:meth:`sim2claw.capability.registry.CapabilityRegistry.publish` accepts only a
certificate whose ``result`` row is in the registry's own ledger, on held-out
seeds no earlier certification of that capability consumed). A certification
recorded in any other ledger cannot be published.

Rows are JSON objects, one per line, appended (never rewritten):

* ``intent`` -- written before the first held-out trial: ``capability_id``,
  ``spec_sha256``, ``evaluation_key``, ``evaluator_sha256``,
  ``program_sha256``, ``backend_id``, ``heldout_seeds``, ``started_at``.
* ``result`` -- written after the last: the same fields plus
  ``certificate_sha256``, ``successes``, ``trials``, ``success_lower_bound``,
  ``passed``, ``failure_categories``, ``issued_at``.

Standard library only, so the registry can read it without importing the
evaluator or compiler. Locking for writers lives in the evaluator.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

LEDGER_NAME = "certification-ledger.jsonl"


class LedgerCorrupt(ValueError):
    """A ledger line is not a JSON object."""


def ledger_path_for(registry_root: Path) -> Path:
    """The authoritative ledger of the registry at ``registry_root``."""

    return Path(registry_root) / LEDGER_NAME


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Every row of the ledger at ``path`` (none if it does not exist)."""

    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerCorrupt(f"certification ledger {path} line {number} is not JSON: {exc}") from None
        if not isinstance(row, dict):
            raise LedgerCorrupt(f"certification ledger {path} line {number} is not an object")
        rows.append(row)
    return rows


def append_row(path: Path, row: Mapping[str, Any]) -> None:
    """Append one row and flush it to disk (callers hold the writer lock)."""

    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def row_seeds(row: Mapping[str, Any]) -> set[int]:
    return {int(s) for s in row.get("heldout_seeds") or ()}


def overlapping_intents(
    rows: Sequence[Mapping[str, Any]], capability_id: str, seeds: set[int]
) -> list[Mapping[str, Any]]:
    """``intent`` rows of ``capability_id`` that consumed any of ``seeds``."""

    return [
        row for row in rows
        if row.get("kind") == "intent" and row.get("capability_id") == capability_id and row_seeds(row) & seeds
    ]


def publication_problem(
    rows: Sequence[Mapping[str, Any]],
    *,
    capability_id: str,
    certificate_sha256: str,
    evaluator_sha256: str,
    program_sha256: str,
    heldout_seeds: Sequence[int],
) -> str | None:
    """Why the ledger ``rows`` do not back publishing this certificate, or None.

    Backing means: a ``result`` row for the capability with this certificate
    hash, whose evaluator, program and held-out seeds match; an ``intent`` row
    with the same evaluation key before it; and no earlier ``intent`` row of
    the capability that consumed any of those seeds.
    """

    index = next(
        (
            i for i, row in enumerate(rows)
            if row.get("kind") == "result"
            and row.get("capability_id") == capability_id
            and row.get("certificate_sha256") == certificate_sha256
        ),
        None,
    )
    if index is None:
        return (
            f"certificate {certificate_sha256[:12]} is not recorded as a result in this registry's "
            "certification ledger; certify against the registry's own ledger"
        )
    result = rows[index]
    seeds = {int(s) for s in heldout_seeds}
    if (
        result.get("evaluator_sha256") != evaluator_sha256
        or result.get("program_sha256") != program_sha256
        or row_seeds(result) != seeds
    ):
        return "the ledger's result row does not match this evaluator, program and held-out seeds"
    key = result.get("evaluation_key")
    intents = [
        i for i in range(index) if rows[i].get("kind") == "intent" and rows[i].get("evaluation_key") == key
    ]
    if not intents:
        return "no intent row precedes the certificate's result row in the ledger"
    earlier = overlapping_intents(rows[: intents[-1]], capability_id, seeds)
    if earlier:
        return (
            f"held-out seeds of this certificate were consumed by an earlier certification of "
            f"{capability_id} (program {str(earlier[0].get('program_sha256'))[:12]}, started "
            f"{earlier[0].get('started_at')}); a certificate must use seeds never consumed before"
        )
    return None


__all__ = [
    "LEDGER_NAME",
    "LedgerCorrupt",
    "append_row",
    "ledger_path_for",
    "overlapping_intents",
    "publication_problem",
    "read_rows",
    "row_seeds",
]
