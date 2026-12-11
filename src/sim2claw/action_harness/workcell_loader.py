"""Independent fail-closed loader for WorkcellDescription.v1 and WorldBundle.v1.

Verifies workcell integrity, linked bundle verification receipts, live file
digests (staleness detection), optional compiled model binary digests, and
calibration bindings on disk without importing external world-builder packages.
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any, Mapping

from .contracts import (
    WORKCELL_DESCRIPTION_SCHEMA,
    WORLD_BUNDLE_SCHEMA,
    WORLD_RECEIPT_SCHEMA,
    CalibrationRecord,
    PrerequisiteError,
    is_valid_sha256,
    parse_iso_utc,
    sha256_file,
    sha256_of,
)

CORE_BUNDLE_MANIFESTS: tuple[str, ...] = (
    "bundle.json",
    "evidence.json",
    "appearance.json",
    "collision.json",
)

REQUIRED_BUNDLE_CERTIFICATES: tuple[str, ...] = (
    "SchemaValid",
    "SourcesBound",
    "ProvenanceHonest",
    "RuntimeCompiles",
    "DynamicsSmoke",
    "ObservabilityCaptured",
)


def _read_json_fail_closed(path: Path, label: str) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise PrerequisiteError(f"Missing required {label}: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PrerequisiteError(f"Failed to parse {label} at {target}: {exc}") from exc
    if not isinstance(data, dict):
        raise PrerequisiteError(f"Expected JSON object in {label} at {target}.")
    return data


def compute_workcell_sha256(workcell_payload: Mapping[str, Any]) -> str:
    """Canonical SHA-256 of WorkcellDescription.v1 excluding workcell_sha256 and created_at."""
    body = {
        k: v
        for k, v in workcell_payload.items()
        if k not in ("workcell_sha256", "created_at")
    }
    return sha256_of(body)


def _live_bundle_input_hashes(bundle_dir: Path, bundle_spec: Mapping[str, Any]) -> dict[str, str]:
    root = Path(bundle_dir).resolve()
    hashes: dict[str, str] = {}
    for rel in CORE_BUNDLE_MANIFESTS:
        p = root / rel
        if not p.is_file():
            raise PrerequisiteError(f"Bundle missing core manifest {rel!r} in {root}")
        hashes[rel] = sha256_file(p)
    runtime = bundle_spec.get("runtime")
    if not isinstance(runtime, Mapping):
        raise PrerequisiteError(f"Bundle {root} missing runtime specification.")
    entrypoint = str(runtime.get("entrypoint", ""))
    if not entrypoint:
        raise PrerequisiteError(f"Bundle {root} missing runtime.entrypoint.")
    entry_path = (root / entrypoint).resolve()
    if root not in entry_path.parents or not entry_path.is_file():
        raise PrerequisiteError(f"Bundle entrypoint missing or invalid: {entrypoint!r} in {root}")
    hashes[entrypoint] = sha256_file(entry_path)
    for asset in runtime.get("assets", ()):
        rel = str(asset["relpath"])
        asset_path = (root / rel).resolve()
        if root not in asset_path.parents or not asset_path.is_file():
            raise PrerequisiteError(f"Bundle asset missing or invalid: {rel!r} in {root}")
        actual = sha256_file(asset_path)
        expected = asset.get("sha256")
        if expected is not None and actual != str(expected):
            raise PrerequisiteError(
                f"Bundle asset digest mismatch for {rel!r}: expected {expected}, got {actual}"
            )
        hashes[rel] = actual
    return hashes


def verify_world_bundle_dir(
    bundle_dir: Path,
    *,
    expected_world_id: str | None = None,
    expected_bundle_sha256: str | None = None,
    expected_compiled_mjb_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of a WorldBundle.v1 directory and receipt freshness."""
    root = Path(bundle_dir).resolve()
    if not root.is_dir():
        raise PrerequisiteError(f"World bundle directory does not exist: {root}")

    bundle = _read_json_fail_closed(root / "bundle.json", "bundle.json")
    if bundle.get("schema") != WORLD_BUNDLE_SCHEMA:
        raise PrerequisiteError(
            f"Unexpected bundle.json schema {bundle.get('schema')!r}; expected {WORLD_BUNDLE_SCHEMA!r}"
        )
    if bundle.get("authority_tier") != "simulation":
        raise PrerequisiteError(
            f"World bundle authority_tier must be 'simulation', got {bundle.get('authority_tier')!r}"
        )

    receipt = _read_json_fail_closed(root / "receipt.json", "receipt.json")
    if receipt.get("schema") != WORLD_RECEIPT_SCHEMA:
        raise PrerequisiteError(
            f"Unexpected receipt.json schema {receipt.get('schema')!r}; expected {WORLD_RECEIPT_SCHEMA!r}"
        )
    if receipt.get("overall_status") != "verified":
        raise PrerequisiteError(
            f"World bundle {bundle.get('world_id')!r} is not verified "
            f"(overall_status={receipt.get('overall_status')!r})."
        )

    world_id = str(bundle["world_id"])
    if expected_world_id is not None and world_id != expected_world_id:
        raise PrerequisiteError(
            f"World bundle world_id mismatch: expected {expected_world_id!r}, got {world_id!r}"
        )
    if receipt.get("world_id") != world_id:
        raise PrerequisiteError(
            f"receipt.json world_id {receipt.get('world_id')!r} != bundle.json world_id {world_id!r}"
        )

    # Verify required certificates passed AND every certificate dependency hash is fresh.
    certs_by_name: dict[str, Mapping[str, Any]] = {}
    for cert in receipt.get("certificates", ()):
        name = str(cert.get("name", ""))
        certs_by_name[name] = cert
        inputs = cert.get("inputs_sha256") or {}
        for relpath, expected_sha in inputs.items():
            target = (root / str(relpath)).resolve()
            if root not in target.parents or not target.is_file():
                raise PrerequisiteError(
                    f"Stale world bundle certificate {name!r}: missing dependency {relpath!r}"
                )
            live_sha = sha256_file(target)
            if live_sha != str(expected_sha):
                raise PrerequisiteError(
                    f"Stale world bundle certificate {name!r}: {relpath!r} changed on disk "
                    f"(receipt={expected_sha}, live={live_sha}). Re-run bundle verification."
                )

    for req_cert in REQUIRED_BUNDLE_CERTIFICATES:
        cert = certs_by_name.get(req_cert)
        if cert is None or cert.get("status") != "passed":
            status = None if cert is None else cert.get("status")
            raise PrerequisiteError(
                f"Required world bundle certificate {req_cert!r} has status={status!r} (must be 'passed')."
            )

    # Verify all receipt input_hashes and bundle_sha256 match live files on disk.
    live_hashes = _live_bundle_input_hashes(root, bundle)
    receipt_input_hashes = receipt.get("input_hashes")
    if not isinstance(receipt_input_hashes, Mapping) or not receipt_input_hashes:
        raise PrerequisiteError(f"World bundle receipt.json missing input_hashes in {root}")
    for relpath, expected_sha in receipt_input_hashes.items():
        target = (root / str(relpath)).resolve()
        if root not in target.parents or not target.is_file():
            raise PrerequisiteError(
                f"Stale world bundle: receipt input file missing: {relpath!r}"
            )
        live_sha = sha256_file(target)
        if live_sha != str(expected_sha):
            raise PrerequisiteError(
                f"Stale world bundle: {relpath!r} changed since verification "
                f"(receipt={expected_sha}, live={live_sha})."
            )

    live_bundle_sha = sha256_of(live_hashes)
    receipt_bundle_sha = str(receipt.get("bundle_sha256", ""))
    if not is_valid_sha256(receipt_bundle_sha) or live_bundle_sha != receipt_bundle_sha:
        raise PrerequisiteError(
            f"Stale world bundle digest: receipt bundle_sha256={receipt_bundle_sha!r}, "
            f"live={live_bundle_sha!r}"
        )
    if expected_bundle_sha256 is not None and receipt_bundle_sha != expected_bundle_sha256:
        raise PrerequisiteError(
            f"World bundle digest mismatch: expected {expected_bundle_sha256}, got {receipt_bundle_sha}"
        )

    compiled_mjb_sha = receipt.get("compiled_mjb_sha256")
    if compiled_mjb_sha is None:
        compile_cert = certs_by_name.get("RuntimeCompiles", {})
        compiled_mjb_sha = (compile_cert.get("details") or {}).get("compiled_mjb_sha256")
    if expected_compiled_mjb_sha256 is not None:
        if compiled_mjb_sha != expected_compiled_mjb_sha256:
            raise PrerequisiteError(
                f"World bundle compiled_mjb_sha256 mismatch: "
                f"expected {expected_compiled_mjb_sha256}, got {compiled_mjb_sha}"
            )

    entrypoint_rel = str(bundle["runtime"]["entrypoint"])
    return {
        "bundle_dir": str(root),
        "world_id": world_id,
        "version": str(bundle.get("version", "")),
        "bundle_sha256": receipt_bundle_sha,
        "compiled_mjb_sha256": None if compiled_mjb_sha is None else str(compiled_mjb_sha),
        "claimed_proof_ceiling": receipt.get("claimed_proof_ceiling"),
        "verified_proof_ceiling": receipt.get("verified_proof_ceiling"),
        "overall_status": str(receipt["overall_status"]),
        "is_stale": False,
        "entrypoint_relpath": entrypoint_rel,
        "entrypoint_path": str((root / entrypoint_rel).resolve()),
        "bundle_spec": bundle,
        "receipt": receipt,
    }


def _resolve_relative_path(raw_path: str, search_roots: tuple[Path, ...]) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate
    for base in search_roots:
        joined = (base / candidate).resolve()
        if joined.exists():
            return joined
    return (search_roots[0] / candidate).resolve()


def _extract_calibration_entries(workcell: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = workcell.get("calibrations")
    if raw is None:
        return []
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    if isinstance(raw, Mapping):
        entries: list[dict[str, Any]] = []
        for key, val in raw.items():
            if isinstance(val, Mapping):
                merged = dict(val)
                merged.setdefault("calibration_id", str(key))
                entries.append(merged)
        return entries
    raise PrerequisiteError("Workcell calibrations field must be a list or mapping.")


def load_and_verify_workcell(
    workcell_path: Path,
    *,
    bundle_dir_override: Path | None = None,
    strict_calibrated: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], tuple[CalibrationRecord, ...]]:
    """Independently load and fail-closed verify WorkcellDescription.v1 + linked WorldBundle.v1."""
    wc_path = Path(workcell_path).resolve()
    payload = _read_json_fail_closed(wc_path, "workcell description")
    if payload.get("schema") != WORKCELL_DESCRIPTION_SCHEMA:
        raise PrerequisiteError(
            f"Unexpected workcell schema {payload.get('schema')!r}; "
            f"expected {WORKCELL_DESCRIPTION_SCHEMA!r}"
        )

    declared_sha = payload.get("workcell_sha256")
    computed_sha = compute_workcell_sha256(payload)
    if not is_valid_sha256(declared_sha) or str(declared_sha) != computed_sha:
        raise PrerequisiteError(
            f"WorkcellDescription workcell_sha256 integrity failure at {wc_path}: "
            f"declared={declared_sha!r}, computed={computed_sha!r}"
        )

    # Resolve linked WorldBundle.v1 reference.
    bundle_ref = payload.get("world_bundle_ref")
    if not isinstance(bundle_ref, Mapping):
        raise PrerequisiteError(
            f"WorkcellDescription at {wc_path} is missing world_bundle_ref."
        )
    if bundle_dir_override is not None:
        resolved_bundle_dir = Path(bundle_dir_override).resolve()
    else:
        raw_bdir = (
            bundle_ref.get("bundle_dir")
            or bundle_ref.get("path")
            or bundle_ref.get("relpath")
        )
        if not raw_bdir:
            raise PrerequisiteError(
                f"WorkcellDescription world_bundle_ref missing bundle_dir/path in {wc_path}."
            )
        resolved_bundle_dir = _resolve_relative_path(str(raw_bdir), (wc_path.parent,))

    bundle_info = verify_world_bundle_dir(
        resolved_bundle_dir,
        expected_world_id=(
            None if bundle_ref.get("world_id") is None else str(bundle_ref["world_id"])
        ),
        expected_bundle_sha256=(
            None
            if bundle_ref.get("bundle_sha256") is None
            else str(bundle_ref["bundle_sha256"])
        ),
        expected_compiled_mjb_sha256=(
            None
            if bundle_ref.get("compiled_mjb_sha256") is None
            else str(bundle_ref["compiled_mjb_sha256"])
        ),
    )

    # Verify every calibration binding on disk (supports source_path, path, or relpath).
    search_roots = (wc_path.parent, Path(bundle_info["bundle_dir"]))
    now_dt = datetime.now(UTC)
    cal_records: list[CalibrationRecord] = []
    for idx, entry in enumerate(_extract_calibration_entries(payload)):
        cal_id = str(
            entry.get("calibration_id")
            or entry.get("id")
            or entry.get("name")
            or f"calibration_{idx}"
        )
        kind = str(entry.get("kind", "unknown"))
        required = bool(entry.get("required", True))
        raw_path = entry.get("source_path") or entry.get("path") or entry.get("relpath")
        expected_sha = entry.get("sha256")
        cal_utc = (
            None
            if entry.get("calibrated_utc") is None
            else str(entry["calibrated_utc"])
        )
        max_age_s = entry.get("max_age_s")

        if not raw_path:
            rec = CalibrationRecord(
                calibration_id=cal_id,
                kind=kind,
                path=None,
                sha256=None if expected_sha is None else str(expected_sha),
                calibrated_utc=cal_utc,
                status="missing_path",
                required=required,
                fresh=False,
                error=f"Calibration {cal_id!r} declares no source_path/path.",
            )
            cal_records.append(rec)
            if required and strict_calibrated:
                raise PrerequisiteError(rec.error)
            continue

        resolved = _resolve_relative_path(str(raw_path), search_roots)
        if not resolved.is_file():
            rec = CalibrationRecord(
                calibration_id=cal_id,
                kind=kind,
                path=str(resolved),
                sha256=None if expected_sha is None else str(expected_sha),
                calibrated_utc=cal_utc,
                status="missing",
                required=required,
                fresh=False,
                error=f"Calibration {cal_id!r} file missing on disk: {resolved}",
            )
            cal_records.append(rec)
            if required and strict_calibrated:
                raise PrerequisiteError(rec.error)
            continue

        actual_sha = sha256_file(resolved)
        if expected_sha is None:
            rec = CalibrationRecord(
                calibration_id=cal_id,
                kind=kind,
                path=str(resolved),
                sha256=actual_sha,
                calibrated_utc=cal_utc,
                status="unpinned",
                required=required,
                fresh=False,
                error=f"Calibration {cal_id!r} missing pinned sha256 in workcell description.",
            )
            cal_records.append(rec)
            if required and strict_calibrated:
                raise PrerequisiteError(rec.error)
            continue

        if actual_sha != str(expected_sha):
            rec = CalibrationRecord(
                calibration_id=cal_id,
                kind=kind,
                path=str(resolved),
                sha256=actual_sha,
                calibrated_utc=cal_utc,
                status="hash_mismatch",
                required=required,
                fresh=False,
                error=(
                    f"Calibration {cal_id!r} drifted on disk at {resolved}: "
                    f"expected {expected_sha}, got {actual_sha}"
                ),
            )
            cal_records.append(rec)
            if required and strict_calibrated:
                raise PrerequisiteError(rec.error)
            continue

        # Check optional max_age_s expiry.
        if max_age_s is not None:
            if cal_utc is None:
                rec = CalibrationRecord(
                    calibration_id=cal_id,
                    kind=kind,
                    path=str(resolved),
                    sha256=actual_sha,
                    calibrated_utc=None,
                    status="expired",
                    required=required,
                    fresh=False,
                    error=f"Calibration {cal_id!r} sets max_age_s without calibrated_utc.",
                )
                cal_records.append(rec)
                if required and strict_calibrated:
                    raise PrerequisiteError(rec.error)
                continue
            try:
                cal_dt = parse_iso_utc(cal_utc)
            except ValueError as exc:
                raise PrerequisiteError(
                    f"Calibration {cal_id!r} has invalid calibrated_utc: {exc}"
                ) from exc
            age_s = (now_dt - cal_dt).total_seconds()
            if age_s > float(max_age_s):
                rec = CalibrationRecord(
                    calibration_id=cal_id,
                    kind=kind,
                    path=str(resolved),
                    sha256=actual_sha,
                    calibrated_utc=cal_utc,
                    status="expired",
                    required=required,
                    fresh=False,
                    error=(
                        f"Calibration {cal_id!r} expired: age_s={age_s:.1f} > "
                        f"max_age_s={float(max_age_s):.1f}"
                    ),
                )
                cal_records.append(rec)
                if required and strict_calibrated:
                    raise PrerequisiteError(rec.error)
                continue

        cal_records.append(
            CalibrationRecord(
                calibration_id=cal_id,
                kind=kind,
                path=str(resolved),
                sha256=actual_sha,
                calibrated_utc=cal_utc,
                status="verified",
                required=required,
                fresh=True,
                error=None,
            )
        )

    # Check raw_sources drift when present on disk.
    for src in payload.get("raw_sources", ()):
        if not isinstance(src, Mapping):
            continue
        raw_p = src.get("path")
        expected_src_sha = src.get("sha256")
        if raw_p and expected_src_sha:
            cand = Path(str(raw_p))
            if cand.is_file():
                actual_src_sha = sha256_file(cand)
                if actual_src_sha != str(expected_src_sha):
                    raise PrerequisiteError(
                        f"Raw source {src.get('source_id')!r} drifted on disk at {cand}: "
                        f"expected {expected_src_sha}, got {actual_src_sha}"
                    )

    return payload, bundle_info, tuple(cal_records)
