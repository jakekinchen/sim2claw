"""File-backed registry of published capabilities.

Layout under the registry root (generated data, never committed)::

    <root>/<capability_id>/<version>/spec.json
                                    /evaluator.json
                                    /certificate.json
                                    /program.json
                                    /publication.json

Versions are immutable: publishing never overwrites an existing version, and
revocation rewrites only ``publication.json``'s status. Every load re-verifies
the hash chain spec -> evaluator -> certificate -> program -> publication.

The registry's certification ledger (``<root>/certification-ledger.jsonl``,
:mod:`sim2claw.capability.ledger`) is the authority on held-out seed use:
:meth:`CapabilityRegistry.publish` accepts a certificate only when that ledger
records it as a ``result`` on held-out seeds no earlier certification of the
capability consumed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..paths import REPO_ROOT
from .identity import write_json_atomic
from .ledger import LedgerCorrupt, ledger_path_for, publication_problem, read_rows
from .spec import (
    CapabilityProgram,
    CapabilitySpec,
    Certificate,
    EvaluatorManifest,
    Publication,
    validate_capability_id,
    validate_semver,
)

REGISTRY_ENV = "SIM2CLAW_CAPABILITY_REGISTRY"
DEFAULT_REGISTRY_ROOT = REPO_ROOT / "outputs" / "capability-registry"


class RegistryError(RuntimeError):
    pass


def default_registry_root() -> Path:
    override = os.environ.get(REGISTRY_ENV)
    return Path(override) if override else DEFAULT_REGISTRY_ROOT


@dataclass(frozen=True)
class RegistryEntry:
    spec: CapabilitySpec
    evaluator: EvaluatorManifest
    certificate: Certificate
    program: CapabilityProgram
    publication: Publication
    directory: Path


def verify_chain(
    spec: CapabilitySpec,
    evaluator: EvaluatorManifest,
    certificate: Certificate,
    program: CapabilityProgram,
    publication: Publication | None = None,
) -> None:
    """Raise :class:`RegistryError` unless every hash link holds."""

    cid = spec.capability_id
    if evaluator.capability_id != cid or certificate.capability_id != cid:
        raise RegistryError("capability ids differ across the chain")
    if program.capability_id != cid:
        raise RegistryError("program capability id differs from the spec")
    if evaluator.spec_sha256 != spec.sha256:
        raise RegistryError("evaluator was not frozen against this spec")
    if certificate.spec_sha256 != spec.sha256:
        raise RegistryError("certificate does not match the spec")
    if certificate.evaluator_sha256 != evaluator.sha256:
        raise RegistryError("certificate does not match the frozen evaluator")
    if certificate.program_sha256 != program.sha256:
        raise RegistryError("certificate does not match the program")
    if certificate.backend_id != program.backend_id:
        raise RegistryError("certificate backend differs from the program backend")
    if certificate.min_success_lower_bound < evaluator.min_success_lower_bound:
        raise RegistryError("certificate threshold is weaker than the evaluator's")
    used = {t.seed for t in certificate.trials}
    if not used or not used <= set(evaluator.heldout_seeds):
        raise RegistryError("certificate trials must use only held-out seeds")
    if sorted(t.seed for t in certificate.trials) != sorted(evaluator.heldout_seeds):
        raise RegistryError("certificate trials must cover every held-out seed exactly once")
    if any(t.disallowed_contacts > evaluator.max_disallowed_contacts and t.success for t in certificate.trials):
        raise RegistryError("a trial counted as success exceeded the contact limit")
    if publication is not None:
        if publication.capability_id != cid:
            raise RegistryError("publication capability id differs from the spec")
        if publication.spec_sha256 != spec.sha256:
            raise RegistryError("publication does not match the spec")
        if publication.certificate_sha256 != certificate.sha256:
            raise RegistryError("publication does not match the certificate")
        if publication.program_sha256 != program.sha256:
            raise RegistryError("publication does not match the program")


class CapabilityRegistry:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_registry_root()

    @property
    def ledger_path(self) -> Path:
        """This registry's authoritative certification ledger."""

        return ledger_path_for(self.root)

    # -- writing -----------------------------------------------------------

    def publish(
        self,
        spec: CapabilitySpec,
        evaluator: EvaluatorManifest,
        certificate: Certificate,
        program: CapabilityProgram,
        *,
        version: str | None = None,
    ) -> Publication:
        """Publish a certified capability as a new immutable version.

        Without ``version``, the next minor version is used when the spec is
        unchanged from the latest version, and the next major otherwise. The
        certificate must be recorded in this registry's ledger (see the
        module doc).
        """

        verify_chain(spec, evaluator, certificate, program)
        if not certificate.passed:
            raise RegistryError(
                f"certificate did not pass: lower bound {certificate.success_lower_bound:.3f}"
                f" < {certificate.min_success_lower_bound:.3f}"
            )
        try:
            rows = read_rows(self.ledger_path)
        except LedgerCorrupt as exc:
            raise RegistryError(str(exc)) from None
        problem = publication_problem(
            rows,
            capability_id=spec.capability_id,
            certificate_sha256=certificate.sha256,
            evaluator_sha256=evaluator.sha256,
            program_sha256=program.sha256,
            heldout_seeds=evaluator.heldout_seeds,
        )
        if problem:
            raise RegistryError(problem)
        if version is None:
            version = self._next_version(spec)
        validate_semver(version)
        directory = self.root / spec.capability_id / version
        if directory.exists():
            raise RegistryError(f"{spec.capability_id} {version} already exists")
        publication = Publication(
            capability_id=spec.capability_id,
            version=version,
            spec_sha256=spec.sha256,
            certificate_sha256=certificate.sha256,
            program_sha256=program.sha256,
            allowed_tiers=(spec.required_tier.value,),
        )
        directory.mkdir(parents=True)
        write_json_atomic(directory / "spec.json", spec.to_json())
        write_json_atomic(directory / "evaluator.json", evaluator.to_json())
        write_json_atomic(directory / "certificate.json", certificate.to_json())
        write_json_atomic(directory / "program.json", program.to_json())
        write_json_atomic(directory / "publication.json", publication.to_json())
        return publication

    def revoke(self, capability_id: str, version: str) -> Publication:
        entry = self.load(capability_id, version)
        revoked = entry.publication.revoked()
        write_json_atomic(entry.directory / "publication.json", revoked.to_json())
        return revoked

    # -- reading -----------------------------------------------------------

    def versions(self, capability_id: str) -> list[str]:
        validate_capability_id(capability_id)
        base = self.root / capability_id
        if not base.is_dir():
            return []
        found = [p.name for p in base.iterdir() if (p / "publication.json").is_file()]
        return sorted(found, key=validate_semver)

    def capability_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and self.versions(p.name))

    def load(self, capability_id: str, version: str) -> RegistryEntry:
        directory = self.root / validate_capability_id(capability_id) / version
        validate_semver(version)
        try:
            spec = CapabilitySpec.from_json(_read(directory / "spec.json"))
            evaluator = EvaluatorManifest.from_json(_read(directory / "evaluator.json"))
            certificate = Certificate.from_json(_read(directory / "certificate.json"))
            program = CapabilityProgram.from_json(_read(directory / "program.json"))
            publication = Publication.from_json(_read(directory / "publication.json"))
        except FileNotFoundError as exc:
            raise RegistryError(f"{capability_id} {version} is incomplete: {exc}") from exc
        verify_chain(spec, evaluator, certificate, program, publication)
        if publication.version != version:
            raise RegistryError("publication version differs from its directory")
        return RegistryEntry(spec, evaluator, certificate, program, publication, directory)

    def resolve(self, capability_id: str, version: str | None = None) -> RegistryEntry:
        """Latest active version (or the exact ``version``)."""

        if version is not None:
            entry = self.load(capability_id, version)
            if entry.publication.status != "active":
                raise RegistryError(f"{capability_id} {version} is revoked")
            return entry
        for candidate in reversed(self.versions(capability_id)):
            entry = self.load(capability_id, candidate)
            if entry.publication.status == "active":
                return entry
        raise RegistryError(f"no active version of {capability_id}")

    def active_entries(self) -> list[RegistryEntry]:
        """Latest active version of every capability."""

        entries = []
        for capability_id in self.capability_ids():
            try:
                entries.append(self.resolve(capability_id))
            except RegistryError:
                continue
        return entries

    def _next_version(self, spec: CapabilitySpec) -> str:
        versions = self.versions(spec.capability_id)
        if not versions:
            return "1.0.0"
        latest = self.load(spec.capability_id, versions[-1])
        major, minor, _ = validate_semver(versions[-1])
        if latest.spec.sha256 == spec.sha256:
            return f"{major}.{minor + 1}.0"
        return f"{major + 1}.0.0"


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text())
