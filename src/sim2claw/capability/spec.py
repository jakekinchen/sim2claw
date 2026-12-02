"""Capability records: specs, functional models, evaluators, certificates.

Every record serializes to canonical JSON and carries a SHA-256 identity of
its content. The chain that makes a published capability trustworthy is::

    CapabilitySpec --(frozen before trials)--> EvaluatorManifest
         |                                          |
         +---- program (compiled backend) ----------+--> Certificate --> Publication

A certificate binds the spec hash, evaluator hash and program hash to the
held-out trial results. Training or compilation code never issues its own
certificate: certificates are produced only by the evaluator against a
manifest frozen before the first certification trial.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping, Protocol, Sequence

from .identity import sha256_of, utc_now_iso
from .types import AuthorityTier

SPEC_SCHEMA = "sim2claw.capability_spec.v1"
EVALUATOR_SCHEMA = "sim2claw.capability_evaluator.v1"
CERTIFICATE_SCHEMA = "sim2claw.capability_certificate.v1"
PUBLICATION_SCHEMA = "sim2claw.capability_publication.v1"
FUNCTIONAL_MODEL_SCHEMA = "sim2claw.functional_model.v1"
PROGRAM_SCHEMA = "sim2claw.capability_program.v1"

PROOF_CLASS_SIMULATION = "simulation"
# What every refusal of physical execution says (gateway, compiler, registry).
PHYSICAL_REFUSAL = (
    "physical execution requires the reviewed sim2claw physical gateway procedures; "
    "this gateway runs simulation only"
)


class PhysicalTierRefused(ValueError):
    """A spec or publication requires the physical tier; only simulation runs here."""

_CAPABILITY_ID = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
_SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def validate_capability_id(capability_id: str) -> str:
    if not _CAPABILITY_ID.match(capability_id) or len(capability_id) > 48:
        raise ValueError(
            "capability_id must be dotted snake_case segments, at most 48 chars: "
            f"{capability_id!r}"
        )
    return capability_id


def validate_semver(version: str) -> tuple[int, int, int]:
    match = _SEMVER.match(version)
    if not match:
        raise ValueError(f"version must be MAJOR.MINOR.PATCH: {version!r}")
    return tuple(int(g) for g in match.groups())  # type: ignore[return-value]


def wilson_lower_bound(successes: int, trials: int, z: float = 1.959964) -> float:
    """Lower end of the Wilson score interval (95% two-sided by default)."""

    if trials <= 0:
        return 0.0
    if not 0 <= successes <= trials:
        raise ValueError("successes must lie in [0, trials]")
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = p + z * z / (2 * trials)
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return max(0.0, (centre - margin) / denom)


# --------------------------------------------------------------------------
# Specs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CapabilitySpec:
    """What a capability must achieve, independent of how.

    ``goal`` is machine-readable. Supported kinds (extend in the compiler):

    * ``{"kind": "observable_equals", "channel": "lamp_b", "value": true}``
    * ``{"kind": "observable_pulse", "channel": "lamp_a"}`` -- the channel
      must become true at some point during execution.
    """

    capability_id: str
    title: str
    description: str
    goal: Mapping[str, Any]
    input_schema: Mapping[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": False}
    )
    required_tier: AuthorityTier = AuthorityTier.SIMULATION
    workcell_id: str = ""

    def __post_init__(self) -> None:
        validate_capability_id(self.capability_id)
        if "kind" not in self.goal:
            raise ValueError("goal needs a 'kind'")

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["required_tier"] = self.required_tier.value
        payload["schema"] = SPEC_SCHEMA
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "CapabilitySpec":
        data = {k: v for k, v in payload.items() if k != "schema"}
        data["required_tier"] = AuthorityTier(data.get("required_tier", "simulation"))
        return cls(**data)

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())


# --------------------------------------------------------------------------
# Functional model (output of discovery)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class InterfaceCandidate:
    """A place on the workcell that might be operable.

    Discovery receives candidates (from perception, or from fixture geometry
    without any wiring information) and must find out what they do.
    """

    element_id: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    extent_m: float
    source: str = "perception"


@dataclass(frozen=True)
class ActionPrimitive:
    """A parameterized way of acting on a candidate.

    ``kind`` is ``"press"`` (move along ``-normal`` by ``depth_m``, hold, retract)
    or ``"slide"`` (contact then move along ``direction`` by ``travel_m``).
    """

    kind: str
    direction: tuple[float, float, float]
    depth_m: float = 0.0
    travel_m: float = 0.0
    hold_s: float = 0.3


@dataclass(frozen=True)
class FunctionalEffect:
    """What an action does to one observable channel.

    ``kind``: ``momentary`` (true only while actuated), ``toggle`` (flips on
    each actuation), ``set`` (becomes true), ``reset`` (becomes false) or
    ``none``.
    """

    channel: str
    kind: str
    confidence: float
    trials: int


@dataclass(frozen=True)
class ElementModel:
    candidate: InterfaceCandidate
    action: ActionPrimitive
    effects: tuple[FunctionalEffect, ...]
    evidence: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class FunctionalModel:
    model_id: str
    workcell_id: str
    observable_channels: tuple[str, ...]
    elements: tuple[ElementModel, ...]
    created_at: str = field(default_factory=utc_now_iso)
    proof_class: str = PROOF_CLASS_SIMULATION

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = FUNCTIONAL_MODEL_SCHEMA
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "FunctionalModel":
        elements = []
        for item in payload["elements"]:
            cand = item["candidate"]
            elements.append(
                ElementModel(
                    candidate=InterfaceCandidate(
                        element_id=cand["element_id"],
                        position=tuple(cand["position"]),
                        normal=tuple(cand["normal"]),
                        extent_m=float(cand["extent_m"]),
                        source=cand.get("source", "perception"),
                    ),
                    action=ActionPrimitive(
                        kind=item["action"]["kind"],
                        direction=tuple(item["action"]["direction"]),
                        depth_m=float(item["action"].get("depth_m", 0.0)),
                        travel_m=float(item["action"].get("travel_m", 0.0)),
                        hold_s=float(item["action"].get("hold_s", 0.3)),
                    ),
                    effects=tuple(FunctionalEffect(**e) for e in item["effects"]),
                    evidence=tuple(item.get("evidence", ())),
                )
            )
        return cls(
            model_id=payload["model_id"],
            workcell_id=payload["workcell_id"],
            observable_channels=tuple(payload["observable_channels"]),
            elements=tuple(elements),
            created_at=payload.get("created_at", utc_now_iso()),
            proof_class=payload.get("proof_class", PROOF_CLASS_SIMULATION),
        )

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())

    def effects_on(self, channel: str) -> list[tuple[ElementModel, FunctionalEffect]]:
        return [
            (element, effect)
            for element in self.elements
            for effect in element.effects
            if effect.channel == channel and effect.kind != "none"
        ]


# --------------------------------------------------------------------------
# Evaluation and certification
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluatorManifest:
    """Frozen before any certification trial; its hash goes into certificates.

    ``development_seeds`` may be used freely while experimenting;
    ``heldout_seeds`` are used once, for certification. Each set must hold
    unique seeds and the two must be disjoint. ``perturbations`` holds named
    ranges the evaluator samples per seed (for example
    ``{"panel_xy_m": 0.004, "start_joint_rad": 0.05}``).
    """

    evaluator_id: str
    capability_id: str
    spec_sha256: str
    success_predicate: Mapping[str, Any]
    development_seeds: tuple[int, ...]
    heldout_seeds: tuple[int, ...]
    perturbations: Mapping[str, float]
    min_success_lower_bound: float
    max_disallowed_contacts: int = 0
    code_identity: Mapping[str, str] = field(default_factory=dict)
    frozen_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        validate_capability_id(self.capability_id)
        if len(set(self.development_seeds)) != len(tuple(self.development_seeds)):
            raise ValueError("development seeds must be unique")
        if len(set(self.heldout_seeds)) != len(tuple(self.heldout_seeds)):
            raise ValueError("held-out seeds must be unique (a repeated seed would count one trial twice)")
        if set(self.development_seeds) & set(self.heldout_seeds):
            raise ValueError("development and held-out seeds must be disjoint")
        if not self.heldout_seeds:
            raise ValueError("an evaluator needs held-out seeds")
        if not 0.0 < self.min_success_lower_bound <= 1.0:
            raise ValueError("min_success_lower_bound must lie in (0, 1]")

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = EVALUATOR_SCHEMA
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "EvaluatorManifest":
        data = {k: v for k, v in payload.items() if k != "schema"}
        data["development_seeds"] = tuple(data["development_seeds"])
        data["heldout_seeds"] = tuple(data["heldout_seeds"])
        return cls(**data)

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())


@dataclass(frozen=True)
class TrialResult:
    seed: int
    success: bool
    duration_s: float
    disallowed_contacts: int = 0
    failure_reason: str | None = None
    measurements: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Certificate:
    capability_id: str
    spec_sha256: str
    evaluator_sha256: str
    program_sha256: str
    backend_id: str
    trials: tuple[TrialResult, ...]
    min_success_lower_bound: float
    proof_class: str = PROOF_CLASS_SIMULATION
    issued_at: str = field(default_factory=utc_now_iso)

    @property
    def successes(self) -> int:
        return sum(1 for t in self.trials if t.success)

    @property
    def success_lower_bound(self) -> float:
        return wilson_lower_bound(self.successes, len(self.trials))

    @property
    def passed(self) -> bool:
        return bool(self.trials) and self.success_lower_bound >= self.min_success_lower_bound

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = CERTIFICATE_SCHEMA
        payload["successes"] = self.successes
        payload["success_lower_bound"] = round(self.success_lower_bound, 6)
        payload["passed"] = self.passed
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "Certificate":
        derived = {"schema", "successes", "success_lower_bound", "passed"}
        data = {k: v for k, v in payload.items() if k not in derived}
        data["trials"] = tuple(TrialResult(**t) for t in data["trials"])
        cert = cls(**data)
        if "passed" in payload and bool(payload["passed"]) != cert.passed:
            raise ValueError("certificate 'passed' does not match its trials")
        return cert

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())


# --------------------------------------------------------------------------
# Programs, publication and invocation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CapabilityProgram:
    """A compiled, re-executable capability.

    ``backend_id`` names the backend that produced it (``classical``,
    ``agent_program``, ``learned_policy`` ...). ``body`` is backend-specific
    JSON that the backend's executor interprets, re-planning at invocation
    time against the current state.
    """

    capability_id: str
    backend_id: str
    body: Mapping[str, Any]

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = PROGRAM_SCHEMA
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "CapabilityProgram":
        return cls(
            capability_id=payload["capability_id"],
            backend_id=payload["backend_id"],
            body=payload["body"],
        )

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())


@dataclass(frozen=True)
class Publication:
    capability_id: str
    version: str
    spec_sha256: str
    certificate_sha256: str
    program_sha256: str
    allowed_tiers: tuple[str, ...] = (AuthorityTier.SIMULATION.value,)
    status: str = "active"
    published_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        validate_capability_id(self.capability_id)
        validate_semver(self.version)
        if self.status not in {"active", "revoked"}:
            raise ValueError("status must be 'active' or 'revoked'")

    @property
    def tool_name(self) -> str:
        """MCP-safe tool name, e.g. ``panel_lamp_b_turn_on_v1``."""

        major = validate_semver(self.version)[0]
        return f"{self.capability_id.replace('.', '_')}_v{major}"

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = PUBLICATION_SCHEMA
        payload["tool_name"] = self.tool_name
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "Publication":
        data = {k: v for k, v in payload.items() if k not in {"schema", "tool_name"}}
        data["allowed_tiers"] = tuple(data.get("allowed_tiers", ("simulation",)))
        return cls(**data)

    def revoked(self) -> "Publication":
        return replace(self, status="revoked")


@dataclass(frozen=True)
class InvocationOutcome:
    """Result of running a published capability once."""

    capability_id: str
    version: str
    tier: str
    success: bool
    message: str
    observations_before: Mapping[str, Any] = field(default_factory=dict)
    observations_after: Mapping[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    receipt_path: str | None = None
    proof_class: str = PROOF_CLASS_SIMULATION

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class ProgramExecutor(Protocol):
    """Runs a compiled program once in a fresh simulated workcell.

    Implemented by the compiler; injected into the gateway so the gateway
    never imports backends directly.
    """

    def __call__(
        self,
        program: CapabilityProgram,
        spec: CapabilitySpec,
        *,
        seed: int | None,
        arguments: Mapping[str, Any],
    ) -> tuple[bool, str, Mapping[str, Any], Mapping[str, Any], float]:
        """Return ``(success, message, observations_before, observations_after, duration_s)``."""
        ...


def heldout_and_development_seeds(
    base: int, development: int, heldout: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deterministic disjoint seed blocks: development first, then held-out."""

    dev = tuple(range(base, base + development))
    held = tuple(range(base + 10_000, base + 10_000 + heldout))
    return dev, held


__all__ = [
    "ActionPrimitive",
    "CapabilityProgram",
    "CapabilitySpec",
    "Certificate",
    "ElementModel",
    "EvaluatorManifest",
    "FunctionalEffect",
    "FunctionalModel",
    "InterfaceCandidate",
    "InvocationOutcome",
    "PHYSICAL_REFUSAL",
    "PROOF_CLASS_SIMULATION",
    "PhysicalTierRefused",
    "ProgramExecutor",
    "Publication",
    "TrialResult",
    "heldout_and_development_seeds",
    "validate_capability_id",
    "validate_semver",
    "wilson_lower_bound",
]
