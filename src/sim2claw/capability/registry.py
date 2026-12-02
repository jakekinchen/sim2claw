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

:meth:`CapabilityRegistry.publish` also refuses

* a spec that requires the physical tier (simulation certificates never back
  a physical publication);
* a capability whose MCP tool name (dots become underscores) would collide
  with another capability's already in the registry;
* a new version within a major whose certification bar is weaker than the
  latest active version's in that major: fewer held-out trials or a lower
  ``min_success_lower_bound`` (see :meth:`CapabilityRegistry.bar_problem`),
  so a recompile at a lower bar can never replace what the tool name serves.
  The same bar re-certifies (a minor bump), a higher bar publishes, and a
  changed spec starts a new major.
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
    PHYSICAL_REFUSAL,
    CapabilityProgram,
    CapabilitySpec,
    Certificate,
    EvaluatorManifest,
    Publication,
    validate_capability_id,
    validate_semver,
)
from .types import AuthorityTier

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
        certificate must be recorded in this registry's ledger, and the
        physical tier, tool-name collisions and a weaker bar within a major
        are refused (see the module doc).
        """

        if spec.required_tier is not AuthorityTier.SIMULATION:
            raise RegistryError(PHYSICAL_REFUSAL)
        collision = self.tool_name_collision(spec.capability_id)
        if collision:
            raise RegistryError(collision)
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
        weaker = self.bar_problem(
            spec, len(certificate.trials), certificate.min_success_lower_bound, version=version
        )
        if weaker:
            raise RegistryError(weaker)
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

    def tool_name_collision(self, capability_id: str) -> str | None:
        """Why ``capability_id`` may not be published here because another
        capability already has its MCP tool name (``a.b_c`` and ``a_b.c``
        are both ``a_b_c_v<major>``), or None."""

        base = validate_capability_id(capability_id).replace(".", "_")
        others = [c for c in self.capability_ids() if c != capability_id and c.replace(".", "_") == base]
        if not others:
            return None
        return (
            f"{capability_id} would share its tool name {base}_v<major> with {others}; "
            "choose a capability id that differs after dots become underscores"
        )

    def bar_problem(
        self,
        spec: CapabilitySpec,
        heldout_trials: int,
        min_success_lower_bound: float,
        *,
        version: str | None = None,
    ) -> str | None:
        """Why a certificate with this bar (held-out trial count, minimum
        Wilson lower bound) may not be published as ``version`` (default: the
        version :meth:`publish` would choose) of ``spec``, or None.

        It may not when the latest active version in the same major was
        certified on more held-out trials or with a higher minimum lower
        bound. A version in that major that fails verification is refused
        too (fail closed); revoked versions do not count.
        """

        target = self._next_version(spec) if version is None else version
        major = validate_semver(target)[0]
        for existing in reversed(self.versions(spec.capability_id)):
            if validate_semver(existing)[0] != major:
                continue
            entry = self.load(spec.capability_id, existing)  # RegistryError: fail closed
            if entry.publication.status != "active":
                continue
            trials = len(entry.certificate.trials)
            bound = entry.certificate.min_success_lower_bound
            weaker = []
            if int(heldout_trials) < trials:
                weaker.append(f"{int(heldout_trials)} held-out trials < {trials}")
            if float(min_success_lower_bound) < bound:
                weaker.append(f"minimum Wilson lower bound {float(min_success_lower_bound):.3f} < {bound:.3f}")
            if not weaker:
                return None
            return (
                f"{spec.capability_id} {target} would replace active {existing} with a weaker "
                f"certification bar ({'; '.join(weaker)}); certify on at least {trials} held-out "
                f"trials with a minimum Wilson lower bound of at least {bound:.3f}"
            )
        return None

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
