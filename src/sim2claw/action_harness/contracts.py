"""Robot-independent contracts, provenance, and success semantics for the action harness.

This module deliberately contains zero robot-specific identifiers, geometry,
joint names, hardware vendor names, or sensor names.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


ACTION_HARNESS_VERSION = "action_harness.v1"
OBSERVATION_SCHEMA = "action_harness.observation.v1"
TASK_REQUEST_SCHEMA = "action_harness.task_request.v1"
ACTION_PLAN_SCHEMA = "action_harness.action_plan.v1"
RUN_RECEIPT_SCHEMA = "action_harness.run_receipt.v1"
PHYSICAL_AUTH_SCHEMA = "action_harness.physical_authorization.v1"
FAILURE_FEEDBACK_SCHEMA = "world_forge.failure_feedback.v1"
WORKCELL_DESCRIPTION_SCHEMA = "world_forge.workcell_description.v1"
WORLD_BUNDLE_SCHEMA = "world_forge.bundle.v1"
WORLD_RECEIPT_SCHEMA = "world_forge.receipt.v1"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ALLOWED_FAILURE_FEEDBACK_CLASSES = frozenset(
    {
        "disallowed_contact",
        "tracking_or_actuation",
        "perception_ood",
        "kinematic_reachability",
        "goal_not_satisfied",
        "certification_withheld",
        "sim_to_real_gap",
        "missing_observable",
    }
)


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize ``value`` deterministically as UTF-8 canonical JSON."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_of(value: Any) -> str:
    """Return lowercase 64-hex SHA-256 of a JSON-serializable object."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def parse_iso_utc(raw: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp and require explicit timezone awareness."""
    if isinstance(raw, datetime):
        dt = raw
    else:
        text = str(raw).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Timestamp must be timezone-aware UTC, got {raw!r}")
    return dt.astimezone(UTC)


def is_valid_sha256(digest: Any) -> bool:
    return isinstance(digest, str) and bool(_SHA256_RE.match(digest))


class ProofClass(str, Enum):
    """Strictly segregated epistemic proof classes."""

    SIMULATION_NOMINAL = "simulation_nominal"
    SIMULATION_CALIBRATED = "simulation_calibrated"
    SIMULATION_BLIND_PLANT = "simulation_blind_plant"
    REPLAY_REAL_RECORDING = "replay_real_recording"
    MOCK_HARDWARE_CONFORMANCE = "mock_hardware_conformance"
    PHYSICAL_READ_ONLY = "physical_read_only"
    PHYSICAL_ROBOT_BENCH = "physical_robot_bench"


NON_PHYSICAL_PROOF_CLASSES = frozenset(
    {
        ProofClass.SIMULATION_NOMINAL,
        ProofClass.SIMULATION_CALIBRATED,
        ProofClass.SIMULATION_BLIND_PLANT,
        ProofClass.REPLAY_REAL_RECORDING,
        ProofClass.MOCK_HARDWARE_CONFORMANCE,
    }
)


class AuthorityTier(str, Enum):
    """Execution authority tiers separating simulation, mock hardware, and physical motion."""

    SIMULATION = "simulation"
    MOCK_HARDWARE = "mock_hardware"
    PHYSICAL = "physical"


class LifecyclePhase(str, Enum):
    """Standard lifecycle phases executed by the action harness runner."""

    OBSERVE = "observe"
    PLAN = "plan"
    APPROACH = "approach"
    GRASP = "grasp"
    LIFT = "lift"
    PLACE = "place"
    VERIFY = "verify"
    FAILURE = "failure"
    RECOVERY = "recovery"
    COMPLETE = "complete"
    ABORTED = "aborted"


class ActionHarnessError(RuntimeError):
    """Base error for action harness failures."""


class PrerequisiteError(ActionHarnessError):
    """Fail-closed refusal when required bundles, calibrations, models, or auth are absent/stale."""


class AuthorityViolationError(ActionHarnessError):
    """Raised when authority boundaries or proof-class honesty invariants are violated."""


@dataclass(frozen=True)
class BackendDifferences:
    """Explicit disclosure of how this execution backend differs from physical reality."""

    sensing: str
    timing: str
    actuation: str
    uncertainty: str

    def __post_init__(self) -> None:
        for attr in ("sensing", "timing", "actuation", "uncertainty"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ActionHarnessError(
                    f"BackendDifferences.{attr} must be a non-empty string."
                )

    def to_json(self) -> dict[str, str]:
        return {
            "sensing": self.sensing,
            "timing": self.timing,
            "actuation": self.actuation,
            "uncertainty": self.uncertainty,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "BackendDifferences":
        return cls(
            sensing=str(payload["sensing"]),
            timing=str(payload["timing"]),
            actuation=str(payload["actuation"]),
            uncertainty=str(payload["uncertainty"]),
        )


def _looks_like_simulation_certificate(payload: Mapping[str, Any]) -> bool:
    schema = str(payload.get("schema", "")).lower()
    authority = str(payload.get("authority_tier", "")).lower()
    proof = str(payload.get("proof_class", "")).lower()
    source_kind = str(payload.get("source_kind", "")).lower()
    if authority and authority != "physical":
        return True
    if proof and proof != "physical_robot_bench":
        return True
    if "world_forge" in schema:
        return True
    if "certificate" in schema or "bundle" in schema or "receipt" in schema:
        return True
    if "simulation" in source_kind or "certificate" in source_kind or "mock" in source_kind or "replay" in source_kind:
        return True
    if "certificates" in payload or "claimed_proof_ceiling" in payload or "verified_proof_ceiling" in payload:
        return True
    return False


@dataclass(frozen=True)
class PhysicalExecutionAuthorization:
    """Explicit operator authorization binding one reviewed physical gateway and workcell."""

    authorization_id: str
    operator_id: str
    operator_ready: bool
    reviewed_gateway_schema: str
    allowed_workcell_sha256: str
    issued_utc: str
    expires_utc: str
    max_trials: int
    notes: str = ""
    schema: str = PHYSICAL_AUTH_SCHEMA
    source_kind: str = "operator_physical_authorization"

    def __post_init__(self) -> None:
        if self.schema != PHYSICAL_AUTH_SCHEMA:
            raise AuthorityViolationError(
                f"Invalid physical authorization schema {self.schema!r}; "
                f"expected {PHYSICAL_AUTH_SCHEMA!r}. Simulation certificates are never valid physical authority."
            )
        if self.source_kind != "operator_physical_authorization":
            raise AuthorityViolationError(
                f"Invalid physical authorization source_kind {self.source_kind!r}; "
                "simulation certificates cannot authorize physical hardware."
            )
        gw_lower = str(self.reviewed_gateway_schema).lower()
        if not gw_lower.strip() or any(
            tok in gw_lower for tok in ("world_forge", "simulation", "certificate", "mock")
        ):
            raise AuthorityViolationError(
                f"reviewed_gateway_schema {self.reviewed_gateway_schema!r} is not a reviewed physical gateway schema."
            )
        if not self.authorization_id.strip() or not self.operator_id.strip():
            raise AuthorityViolationError(
                "PhysicalExecutionAuthorization requires non-empty authorization_id and operator_id."
            )
        if not is_valid_sha256(self.allowed_workcell_sha256):
            raise AuthorityViolationError(
                f"allowed_workcell_sha256 must be a 64-char hex SHA-256, got {self.allowed_workcell_sha256!r}"
            )
        if int(self.max_trials) < 1:
            raise PrerequisiteError(f"max_trials must be >= 1, got {self.max_trials}")

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())

    def validate_active(
        self,
        workcell_sha256: str | None = None,
        now_utc: datetime | str | None = None,
        *,
        expected_gateway_schema: str | None = None,
        trial_index: int = 0,
    ) -> None:
        """Fail closed if operator is not ready, authorization expired, or workcell/gateway mismatches."""
        if not self.operator_ready:
            raise PrerequisiteError(
                "Physical execution refused: operator_ready is False."
            )
        if expected_gateway_schema is not None and self.reviewed_gateway_schema != expected_gateway_schema:
            raise AuthorityViolationError(
                f"Physical authorization gateway schema {self.reviewed_gateway_schema!r} "
                f"does not match reviewed gateway {expected_gateway_schema!r}."
            )
        if workcell_sha256 is not None:
            if not is_valid_sha256(workcell_sha256):
                raise PrerequisiteError(
                    f"Active workcell SHA-256 is invalid: {workcell_sha256!r}"
                )
            if self.allowed_workcell_sha256 != workcell_sha256:
                raise AuthorityViolationError(
                    f"Physical authorization workcell hash {self.allowed_workcell_sha256} "
                    f"does not match active workcell hash {workcell_sha256}."
                )
        try:
            issued = parse_iso_utc(self.issued_utc)
            expires = parse_iso_utc(self.expires_utc)
            now = datetime.now(UTC) if now_utc is None else parse_iso_utc(now_utc)
        except ValueError as exc:
            raise PrerequisiteError(f"Invalid physical authorization timestamps: {exc}") from exc
        if issued > expires:
            raise PrerequisiteError("Physical authorization issued_utc is after expires_utc.")
        if now < issued:
            raise PrerequisiteError(
                f"Physical authorization {self.authorization_id!r} is not active yet."
            )
        if now > expires:
            raise PrerequisiteError(
                f"Physical authorization {self.authorization_id!r} expired at {self.expires_utc}."
            )
        if trial_index < 0 or trial_index >= int(self.max_trials):
            raise PrerequisiteError(
                f"Trial index {trial_index} exceeds authorized max_trials={self.max_trials}."
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_kind": self.source_kind,
            "authorization_id": self.authorization_id,
            "operator_id": self.operator_id,
            "operator_ready": bool(self.operator_ready),
            "reviewed_gateway_schema": self.reviewed_gateway_schema,
            "allowed_workcell_sha256": self.allowed_workcell_sha256,
            "issued_utc": self.issued_utc,
            "expires_utc": self.expires_utc,
            "max_trials": int(self.max_trials),
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "PhysicalExecutionAuthorization":
        if _looks_like_simulation_certificate(payload):
            raise AuthorityViolationError(
                "Simulation certificate, bundle receipt, or simulation payload cannot authorize physical hardware."
            )
        return cls(
            schema=str(payload.get("schema", "")),
            source_kind=str(payload.get("source_kind", "operator_physical_authorization")),
            authorization_id=str(payload["authorization_id"]),
            operator_id=str(payload["operator_id"]),
            operator_ready=bool(payload["operator_ready"]),
            reviewed_gateway_schema=str(payload["reviewed_gateway_schema"]),
            allowed_workcell_sha256=str(payload["allowed_workcell_sha256"]),
            issued_utc=str(payload["issued_utc"]),
            expires_utc=str(payload["expires_utc"]),
            max_trials=int(payload["max_trials"]),
            notes=str(payload.get("notes", "")),
        )


def ensure_physical_authorization(
    physical_auth: PhysicalExecutionAuthorization | Mapping[str, Any] | None,
    *,
    workcell_sha256: str | None = None,
    expected_gateway_schema: str | None = None,
    now_utc: datetime | str | None = None,
    trial_index: int = 0,
) -> PhysicalExecutionAuthorization:
    """Validate physical authorization and explicitly reject simulation certificates."""
    if physical_auth is None:
        raise PrerequisiteError(
            "Physical execution requires an explicit PhysicalExecutionAuthorization."
        )
    if isinstance(physical_auth, Mapping):
        if _looks_like_simulation_certificate(physical_auth):
            raise AuthorityViolationError(
                "Simulation certificate or WorldBundle receipt cannot authorize physical hardware execution."
            )
        try:
            auth = PhysicalExecutionAuthorization.from_json(physical_auth)
        except KeyError as exc:
            raise AuthorityViolationError(
                f"Malformed physical authorization payload (missing {exc}); "
                "cannot authorize physical execution."
            ) from exc
    elif isinstance(physical_auth, PhysicalExecutionAuthorization):
        auth = physical_auth
    else:
        raise AuthorityViolationError(
            f"Unsupported physical authorization type {type(physical_auth).__name__}; "
            "simulation certificates cannot authorize physical execution."
        )
    auth.validate_active(
        workcell_sha256=workcell_sha256,
        now_utc=now_utc,
        expected_gateway_schema=expected_gateway_schema,
        trial_index=trial_index,
    )
    return auth


@dataclass(frozen=True)
class CalibrationRecord:
    """Provenance record for one calibration artifact."""

    calibration_id: str
    kind: str
    path: str | None
    sha256: str | None
    calibrated_utc: str | None
    status: str
    required: bool
    fresh: bool
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "calibration_id": self.calibration_id,
            "kind": self.kind,
            "path": self.path,
            "sha256": self.sha256,
            "calibrated_utc": self.calibrated_utc,
            "status": self.status,
            "required": bool(self.required),
            "fresh": bool(self.fresh),
            "error": self.error,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "CalibrationRecord":
        return cls(
            calibration_id=str(payload["calibration_id"]),
            kind=str(payload["kind"]),
            path=None if payload.get("path") is None else str(payload["path"]),
            sha256=None if payload.get("sha256") is None else str(payload["sha256"]),
            calibrated_utc=(
                None
                if payload.get("calibrated_utc") is None
                else str(payload["calibrated_utc"])
            ),
            status=str(payload["status"]),
            required=bool(payload["required"]),
            fresh=bool(payload["fresh"]),
            error=None if payload.get("error") is None else str(payload["error"]),
        )


@dataclass(frozen=True)
class RunProvenance:
    """Complete immutable provenance for an action harness run."""

    world_id: str | None
    world_bundle_sha256: str | None
    compiled_mjb_sha256: str | None
    world_bundle_stale: bool | None
    workcell_id: str | None
    workcell_sha256: str | None
    action_harness_version: str
    task_id: str
    task_config_sha256: str
    action_plan_sha256: str | None
    adapter_id: str
    adapter_version: str
    robot_id: str
    morphology_family: str
    controller_id: str
    controller_config_sha256: str
    controller_settings: Mapping[str, Any]
    actuator_model_requested: bool
    actuator_model_active: bool
    actuator_model_id: str | None
    actuator_model_path: str | None
    actuator_model_sha256: str | None
    calibrations: tuple[CalibrationRecord, ...]
    proof_class: ProofClass
    authority_tier: AuthorityTier
    physical_authorized: bool
    physical_validated: bool
    gateway_schema_version: str | None
    backend_differences: BackendDifferences

    def __post_init__(self) -> None:
        if not isinstance(self.calibrations, tuple):
            object.__setattr__(self, "calibrations", tuple(self.calibrations))
        if not isinstance(self.proof_class, ProofClass):
            object.__setattr__(self, "proof_class", ProofClass(str(self.proof_class)))
        if not isinstance(self.authority_tier, AuthorityTier):
            object.__setattr__(
                self, "authority_tier", AuthorityTier(str(self.authority_tier))
            )
        if self.authority_tier != AuthorityTier.PHYSICAL:
            if self.physical_authorized:
                raise AuthorityViolationError(
                    f"Non-physical authority tier {self.authority_tier.value!r} cannot set physical_authorized=True."
                )
            if self.physical_validated:
                raise AuthorityViolationError(
                    f"Non-physical authority tier {self.authority_tier.value!r} cannot claim physical_validated=True."
                )
            if self.proof_class == ProofClass.PHYSICAL_ROBOT_BENCH:
                raise AuthorityViolationError(
                    f"Non-physical authority tier {self.authority_tier.value!r} cannot claim proof_class='physical_robot_bench'."
                )
        if self.proof_class in NON_PHYSICAL_PROOF_CLASSES and self.physical_validated:
            raise AuthorityViolationError(
                f"Proof class {self.proof_class.value!r} cannot claim physical_validated=True."
            )
        if self.actuator_model_active and not is_valid_sha256(self.actuator_model_sha256):
            raise PrerequisiteError(
                "Active actuator model must declare a valid SHA-256 digest."
            )

    def with_task_and_plan(
        self,
        *,
        task_id: str,
        task_config_sha256: str,
        action_plan_sha256: str | None,
    ) -> "RunProvenance":
        return replace(
            self,
            task_id=task_id,
            task_config_sha256=task_config_sha256,
            action_plan_sha256=action_plan_sha256,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "world_bundle_sha256": self.world_bundle_sha256,
            "compiled_mjb_sha256": self.compiled_mjb_sha256,
            "world_bundle_stale": self.world_bundle_stale,
            "workcell_id": self.workcell_id,
            "workcell_sha256": self.workcell_sha256,
            "action_harness_version": self.action_harness_version,
            "task_id": self.task_id,
            "task_config_sha256": self.task_config_sha256,
            "action_plan_sha256": self.action_plan_sha256,
            "adapter_id": self.adapter_id,
            "adapter_version": self.adapter_version,
            "robot_id": self.robot_id,
            "morphology_family": self.morphology_family,
            "controller_id": self.controller_id,
            "controller_config_sha256": self.controller_config_sha256,
            "controller_settings": dict(self.controller_settings),
            "actuator_model_requested": bool(self.actuator_model_requested),
            "actuator_model_active": bool(self.actuator_model_active),
            "actuator_model_id": self.actuator_model_id,
            "actuator_model_path": self.actuator_model_path,
            "actuator_model_sha256": self.actuator_model_sha256,
            "calibrations": [c.to_json() for c in self.calibrations],
            "proof_class": self.proof_class.value,
            "authority_tier": self.authority_tier.value,
            "physical_authorized": bool(self.physical_authorized),
            "physical_validated": bool(self.physical_validated),
            "gateway_schema_version": self.gateway_schema_version,
            "backend_differences": self.backend_differences.to_json(),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "RunProvenance":
        return cls(
            world_id=None if payload.get("world_id") is None else str(payload["world_id"]),
            world_bundle_sha256=(
                None
                if payload.get("world_bundle_sha256") is None
                else str(payload["world_bundle_sha256"])
            ),
            compiled_mjb_sha256=(
                None
                if payload.get("compiled_mjb_sha256") is None
                else str(payload["compiled_mjb_sha256"])
            ),
            world_bundle_stale=(
                None
                if payload.get("world_bundle_stale") is None
                else bool(payload["world_bundle_stale"])
            ),
            workcell_id=(
                None if payload.get("workcell_id") is None else str(payload["workcell_id"])
            ),
            workcell_sha256=(
                None
                if payload.get("workcell_sha256") is None
                else str(payload["workcell_sha256"])
            ),
            action_harness_version=str(payload["action_harness_version"]),
            task_id=str(payload["task_id"]),
            task_config_sha256=str(payload["task_config_sha256"]),
            action_plan_sha256=(
                None
                if payload.get("action_plan_sha256") is None
                else str(payload["action_plan_sha256"])
            ),
            adapter_id=str(payload["adapter_id"]),
            adapter_version=str(payload["adapter_version"]),
            robot_id=str(payload["robot_id"]),
            morphology_family=str(payload["morphology_family"]),
            controller_id=str(payload["controller_id"]),
            controller_config_sha256=str(payload["controller_config_sha256"]),
            controller_settings=dict(payload.get("controller_settings", {})),
            actuator_model_requested=bool(payload["actuator_model_requested"]),
            actuator_model_active=bool(payload["actuator_model_active"]),
            actuator_model_id=(
                None
                if payload.get("actuator_model_id") is None
                else str(payload["actuator_model_id"])
            ),
            actuator_model_path=(
                None
                if payload.get("actuator_model_path") is None
                else str(payload["actuator_model_path"])
            ),
            actuator_model_sha256=(
                None
                if payload.get("actuator_model_sha256") is None
                else str(payload["actuator_model_sha256"])
            ),
            calibrations=tuple(
                CalibrationRecord.from_json(c) for c in payload.get("calibrations", ())
            ),
            proof_class=ProofClass(str(payload["proof_class"])),
            authority_tier=AuthorityTier(str(payload["authority_tier"])),
            physical_authorized=bool(payload["physical_authorized"]),
            physical_validated=bool(payload["physical_validated"]),
            gateway_schema_version=(
                None
                if payload.get("gateway_schema_version") is None
                else str(payload["gateway_schema_version"])
            ),
            backend_differences=BackendDifferences.from_json(
                payload["backend_differences"]
            ),
        )


@dataclass(frozen=True)
class ObservationContract:
    """Robot-independent state observation emitted by any adapter."""

    timestamp_s: float
    clock_domain: str
    joint_names: tuple[str, ...]
    joint_positions: tuple[float, ...]
    joint_velocities: tuple[float, ...] | None
    joint_efforts: tuple[float, ...] | None
    joint_units: tuple[str, ...]
    end_effector_pose_m: tuple[float, ...]
    end_effector_axis: tuple[float, ...]
    gripper_state: Mapping[str, Any]
    target_estimates: Mapping[str, Mapping[str, Any]]
    sensor_health: Mapping[str, Any]
    safety_state: Mapping[str, Any]
    extra: Mapping[str, Any] = field(default_factory=dict)
    schema: str = OBSERVATION_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != OBSERVATION_SCHEMA:
            raise ActionHarnessError(
                f"Expected schema {OBSERVATION_SCHEMA!r}, got {self.schema!r}"
            )
        object.__setattr__(self, "joint_names", tuple(str(x) for x in self.joint_names))
        object.__setattr__(
            self, "joint_positions", tuple(float(x) for x in self.joint_positions)
        )
        if self.joint_velocities is not None:
            object.__setattr__(
                self, "joint_velocities", tuple(float(x) for x in self.joint_velocities)
            )
        if self.joint_efforts is not None:
            object.__setattr__(
                self, "joint_efforts", tuple(float(x) for x in self.joint_efforts)
            )
        object.__setattr__(self, "joint_units", tuple(str(x) for x in self.joint_units))
        object.__setattr__(
            self, "end_effector_pose_m", tuple(float(x) for x in self.end_effector_pose_m)
        )
        object.__setattr__(
            self, "end_effector_axis", tuple(float(x) for x in self.end_effector_axis)
        )
        n = len(self.joint_names)
        if len(self.joint_positions) != n or len(self.joint_units) != n:
            raise ActionHarnessError(
                "ObservationContract joint_names, joint_positions, and joint_units must have equal length."
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "timestamp_s": float(self.timestamp_s),
            "clock_domain": self.clock_domain,
            "joint_names": list(self.joint_names),
            "joint_positions": [float(v) for v in self.joint_positions],
            "joint_velocities": (
                None
                if self.joint_velocities is None
                else [float(v) for v in self.joint_velocities]
            ),
            "joint_efforts": (
                None
                if self.joint_efforts is None
                else [float(v) for v in self.joint_efforts]
            ),
            "joint_units": list(self.joint_units),
            "end_effector_pose_m": [float(v) for v in self.end_effector_pose_m],
            "end_effector_axis": [float(v) for v in self.end_effector_axis],
            "gripper_state": dict(self.gripper_state),
            "target_estimates": {
                str(k): dict(v) for k, v in self.target_estimates.items()
            },
            "sensor_health": dict(self.sensor_health),
            "safety_state": dict(self.safety_state),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ObservationContract":
        return cls(
            schema=str(payload.get("schema", "")),
            timestamp_s=float(payload["timestamp_s"]),
            clock_domain=str(payload["clock_domain"]),
            joint_names=tuple(str(x) for x in payload["joint_names"]),
            joint_positions=tuple(float(x) for x in payload["joint_positions"]),
            joint_velocities=(
                None
                if payload.get("joint_velocities") is None
                else tuple(float(x) for x in payload["joint_velocities"])
            ),
            joint_efforts=(
                None
                if payload.get("joint_efforts") is None
                else tuple(float(x) for x in payload["joint_efforts"])
            ),
            joint_units=tuple(str(x) for x in payload["joint_units"]),
            end_effector_pose_m=tuple(float(x) for x in payload["end_effector_pose_m"]),
            end_effector_axis=tuple(float(x) for x in payload["end_effector_axis"]),
            gripper_state=dict(payload.get("gripper_state", {})),
            target_estimates={
                str(k): dict(v)
                for k, v in payload.get("target_estimates", {}).items()
            },
            sensor_health=dict(payload.get("sensor_health", {})),
            safety_state=dict(payload.get("safety_state", {})),
            extra=dict(payload.get("extra", {})),
        )


@dataclass(frozen=True)
class PickPlaceTaskRequest:
    """Robot-independent pick-and-place task specification."""

    task_id: str
    object_id: str
    pick_pose_hint_m: tuple[float, float, float]
    place_pose_target_m: tuple[float, float, float]
    approach_clearance_m: float = 0.044
    lift_height_m: float = 0.086
    place_tolerance_m: float = 0.015
    stability_hold_s: float = 1.5
    max_grasp_retries: int = 2
    max_visual_servo_iters: int = 2
    visual_servo_tol_m: float = 0.0025
    allow_visual_servo: bool = True
    extra: Mapping[str, Any] = field(default_factory=dict)
    schema: str = TASK_REQUEST_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != TASK_REQUEST_SCHEMA:
            raise ActionHarnessError(
                f"Expected schema {TASK_REQUEST_SCHEMA!r}, got {self.schema!r}"
            )
        pick = tuple(float(v) for v in self.pick_pose_hint_m)
        place = tuple(float(v) for v in self.place_pose_target_m)
        if len(pick) != 3 or len(place) != 3:
            raise ActionHarnessError(
                "pick_pose_hint_m and place_pose_target_m must be 3-element XYZ tuples in meters."
            )
        object.__setattr__(self, "pick_pose_hint_m", pick)
        object.__setattr__(self, "place_pose_target_m", place)
        if self.place_tolerance_m <= 0.0:
            raise ActionHarnessError("place_tolerance_m must be > 0.")
        if self.max_grasp_retries < 0:
            raise ActionHarnessError("max_grasp_retries must be >= 0.")

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task_id": self.task_id,
            "object_id": self.object_id,
            "pick_pose_hint_m": [float(v) for v in self.pick_pose_hint_m],
            "place_pose_target_m": [float(v) for v in self.place_pose_target_m],
            "approach_clearance_m": float(self.approach_clearance_m),
            "lift_height_m": float(self.lift_height_m),
            "place_tolerance_m": float(self.place_tolerance_m),
            "stability_hold_s": float(self.stability_hold_s),
            "max_grasp_retries": int(self.max_grasp_retries),
            "max_visual_servo_iters": int(self.max_visual_servo_iters),
            "visual_servo_tol_m": float(self.visual_servo_tol_m),
            "allow_visual_servo": bool(self.allow_visual_servo),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "PickPlaceTaskRequest":
        return cls(
            schema=str(payload.get("schema", "")),
            task_id=str(payload["task_id"]),
            object_id=str(payload["object_id"]),
            pick_pose_hint_m=tuple(float(v) for v in payload["pick_pose_hint_m"]),  # type: ignore[arg-type]
            place_pose_target_m=tuple(float(v) for v in payload["place_pose_target_m"]),  # type: ignore[arg-type]
            approach_clearance_m=float(payload.get("approach_clearance_m", 0.044)),
            lift_height_m=float(payload.get("lift_height_m", 0.086)),
            place_tolerance_m=float(payload.get("place_tolerance_m", 0.015)),
            stability_hold_s=float(payload.get("stability_hold_s", 1.5)),
            max_grasp_retries=int(payload.get("max_grasp_retries", 2)),
            max_visual_servo_iters=int(payload.get("max_visual_servo_iters", 2)),
            visual_servo_tol_m=float(payload.get("visual_servo_tol_m", 0.0025)),
            allow_visual_servo=bool(payload.get("allow_visual_servo", True)),
            extra=dict(payload.get("extra", {})),
        )


@dataclass(frozen=True)
class AdapterActionPlan:
    """Adapter-compiled execution plan bound by hash to a PickPlaceTaskRequest."""

    plan_id: str
    adapter_id: str
    robot_id: str
    task_sha256: str
    phases: tuple[Mapping[str, Any], ...]
    expected_duration_s: float
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema: str = ACTION_PLAN_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != ACTION_PLAN_SCHEMA:
            raise ActionHarnessError(
                f"Expected schema {ACTION_PLAN_SCHEMA!r}, got {self.schema!r}"
            )
        object.__setattr__(self, "phases", tuple(dict(p) for p in self.phases))

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "plan_id": self.plan_id,
            "adapter_id": self.adapter_id,
            "robot_id": self.robot_id,
            "task_sha256": self.task_sha256,
            "phases": [dict(p) for p in self.phases],
            "expected_duration_s": float(self.expected_duration_s),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "AdapterActionPlan":
        return cls(
            schema=str(payload.get("schema", "")),
            plan_id=str(payload["plan_id"]),
            adapter_id=str(payload["adapter_id"]),
            robot_id=str(payload["robot_id"]),
            task_sha256=str(payload["task_sha256"]),
            phases=tuple(dict(p) for p in payload.get("phases", ())),
            expected_duration_s=float(payload["expected_duration_s"]),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(frozen=True)
class PhaseOutcome:
    """Structured outcome of a single lifecycle phase."""

    phase: LifecyclePhase
    ok: bool
    status: str
    started_s: float
    ended_s: float
    duration_s: float
    message: str = ""
    failure_code: str | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    events: tuple[Mapping[str, Any], ...] = ()
    disallowed_contacts: tuple[str, ...] = ()
    emergency_stop: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.phase, LifecyclePhase):
            object.__setattr__(self, "phase", LifecyclePhase(str(self.phase)))
        object.__setattr__(self, "events", tuple(dict(e) for e in self.events))
        object.__setattr__(
            self, "disallowed_contacts", tuple(str(c) for c in self.disallowed_contacts)
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "ok": bool(self.ok),
            "status": self.status,
            "started_s": float(self.started_s),
            "ended_s": float(self.ended_s),
            "duration_s": float(self.duration_s),
            "message": self.message,
            "failure_code": self.failure_code,
            "metrics": dict(self.metrics),
            "events": [dict(e) for e in self.events],
            "disallowed_contacts": list(self.disallowed_contacts),
            "emergency_stop": bool(self.emergency_stop),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "PhaseOutcome":
        return cls(
            phase=LifecyclePhase(str(payload["phase"])),
            ok=bool(payload["ok"]),
            status=str(payload["status"]),
            started_s=float(payload["started_s"]),
            ended_s=float(payload["ended_s"]),
            duration_s=float(payload["duration_s"]),
            message=str(payload.get("message", "")),
            failure_code=(
                None
                if payload.get("failure_code") is None
                else str(payload["failure_code"])
            ),
            metrics=dict(payload.get("metrics", {})),
            events=tuple(dict(e) for e in payload.get("events", ())),
            disallowed_contacts=tuple(
                str(c) for c in payload.get("disallowed_contacts", ())
            ),
            emergency_stop=bool(payload.get("emergency_stop", False)),
        )


@dataclass(frozen=True)
class TrialMetrics:
    """Standardized metrics evaluated uniformly across all adapters and backends."""

    grasp_succeeded: bool
    lift_succeeded: bool
    slip_detected: bool
    placement_error_m: float | None
    placement_error_mm: float | None
    target_displacement_m: float | None
    disallowed_contacts: int
    emergency_stops: int
    human_intervention: bool
    tracking_primary_rmse: float | None
    tracking_primary_units: str
    per_joint_rmse: Mapping[str, float]
    per_joint_max_abs: Mapping[str, float]
    visual_servo_attempts: int
    visual_servo_skipped_reasons: tuple[str, ...]
    uncertainty_mm: float | None
    duration_s: float
    phase_durations_s: Mapping[str, float]
    recovery_attempts: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "visual_servo_skipped_reasons",
            tuple(str(r) for r in self.visual_servo_skipped_reasons),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "grasp_succeeded": bool(self.grasp_succeeded),
            "lift_succeeded": bool(self.lift_succeeded),
            "slip_detected": bool(self.slip_detected),
            "placement_error_m": (
                None if self.placement_error_m is None else float(self.placement_error_m)
            ),
            "placement_error_mm": (
                None if self.placement_error_mm is None else float(self.placement_error_mm)
            ),
            "target_displacement_m": (
                None
                if self.target_displacement_m is None
                else float(self.target_displacement_m)
            ),
            "disallowed_contacts": int(self.disallowed_contacts),
            "emergency_stops": int(self.emergency_stops),
            "human_intervention": bool(self.human_intervention),
            "tracking_primary_rmse": (
                None
                if self.tracking_primary_rmse is None
                else float(self.tracking_primary_rmse)
            ),
            "tracking_primary_units": self.tracking_primary_units,
            "per_joint_rmse": {str(k): float(v) for k, v in self.per_joint_rmse.items()},
            "per_joint_max_abs": {
                str(k): float(v) for k, v in self.per_joint_max_abs.items()
            },
            "visual_servo_attempts": int(self.visual_servo_attempts),
            "visual_servo_skipped_reasons": list(self.visual_servo_skipped_reasons),
            "uncertainty_mm": (
                None if self.uncertainty_mm is None else float(self.uncertainty_mm)
            ),
            "duration_s": float(self.duration_s),
            "phase_durations_s": {
                str(k): float(v) for k, v in self.phase_durations_s.items()
            },
            "recovery_attempts": int(self.recovery_attempts),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "TrialMetrics":
        return cls(
            grasp_succeeded=bool(payload["grasp_succeeded"]),
            lift_succeeded=bool(payload["lift_succeeded"]),
            slip_detected=bool(payload["slip_detected"]),
            placement_error_m=(
                None
                if payload.get("placement_error_m") is None
                else float(payload["placement_error_m"])
            ),
            placement_error_mm=(
                None
                if payload.get("placement_error_mm") is None
                else float(payload["placement_error_mm"])
            ),
            target_displacement_m=(
                None
                if payload.get("target_displacement_m") is None
                else float(payload["target_displacement_m"])
            ),
            disallowed_contacts=int(payload["disallowed_contacts"]),
            emergency_stops=int(payload["emergency_stops"]),
            human_intervention=bool(payload["human_intervention"]),
            tracking_primary_rmse=(
                None
                if payload.get("tracking_primary_rmse") is None
                else float(payload["tracking_primary_rmse"])
            ),
            tracking_primary_units=str(payload["tracking_primary_units"]),
            per_joint_rmse={
                str(k): float(v) for k, v in payload.get("per_joint_rmse", {}).items()
            },
            per_joint_max_abs={
                str(k): float(v)
                for k, v in payload.get("per_joint_max_abs", {}).items()
            },
            visual_servo_attempts=int(payload["visual_servo_attempts"]),
            visual_servo_skipped_reasons=tuple(
                str(r) for r in payload.get("visual_servo_skipped_reasons", ())
            ),
            uncertainty_mm=(
                None
                if payload.get("uncertainty_mm") is None
                else float(payload["uncertainty_mm"])
            ),
            duration_s=float(payload["duration_s"]),
            phase_durations_s={
                str(k): float(v)
                for k, v in payload.get("phase_durations_s", {}).items()
            },
            recovery_attempts=int(payload["recovery_attempts"]),
        )


@dataclass(frozen=True)
class ActionRunReceipt:
    """Complete deterministic receipt emitted by ActionHarnessRunner."""

    run_id: str
    completed_utc: str
    passed: bool
    failure_code: str | None
    failure_reason: str
    provenance: RunProvenance
    metrics: TrialMetrics
    phases: tuple[PhaseOutcome, ...]
    initial_observation: ObservationContract | None
    final_observation: ObservationContract | None
    artifacts: Mapping[str, str | None] = field(default_factory=dict)
    schema: str = RUN_RECEIPT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RUN_RECEIPT_SCHEMA:
            raise ActionHarnessError(
                f"Expected schema {RUN_RECEIPT_SCHEMA!r}, got {self.schema!r}"
            )
        if not isinstance(self.phases, tuple):
            object.__setattr__(self, "phases", tuple(self.phases))

    @property
    def sha256(self) -> str:
        return sha256_of(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "completed_utc": self.completed_utc,
            "passed": bool(self.passed),
            "failure_code": self.failure_code,
            "failure_reason": self.failure_reason,
            "provenance": self.provenance.to_json(),
            "metrics": self.metrics.to_json(),
            "phases": [p.to_json() for p in self.phases],
            "initial_observation": (
                None
                if self.initial_observation is None
                else self.initial_observation.to_json()
            ),
            "final_observation": (
                None
                if self.final_observation is None
                else self.final_observation.to_json()
            ),
            "artifacts": {
                str(k): (None if v is None else str(v))
                for k, v in self.artifacts.items()
            },
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ActionRunReceipt":
        return cls(
            schema=str(payload.get("schema", "")),
            run_id=str(payload["run_id"]),
            completed_utc=str(payload["completed_utc"]),
            passed=bool(payload["passed"]),
            failure_code=(
                None
                if payload.get("failure_code") is None
                else str(payload["failure_code"])
            ),
            failure_reason=str(payload["failure_reason"]),
            provenance=RunProvenance.from_json(payload["provenance"]),
            metrics=TrialMetrics.from_json(payload["metrics"]),
            phases=tuple(PhaseOutcome.from_json(p) for p in payload.get("phases", ())),
            initial_observation=(
                None
                if payload.get("initial_observation") is None
                else ObservationContract.from_json(payload["initial_observation"])
            ),
            final_observation=(
                None
                if payload.get("final_observation") is None
                else ObservationContract.from_json(payload["final_observation"])
            ),
            artifacts={
                str(k): (None if v is None else str(v))
                for k, v in payload.get("artifacts", {}).items()
            },
        )


def evaluate_pick_place_success(
    *,
    grasp_succeeded: bool,
    lift_succeeded: bool,
    slip_detected: bool,
    placement_error_m: float | None,
    place_tolerance_m: float,
    disallowed_contacts: int,
    emergency_stops: int,
    human_intervention: bool,
) -> tuple[bool, str | None, str]:
    """Uniform pick-and-place success predicate shared across all backends."""
    if int(emergency_stops) > 0:
        return (
            False,
            "emergency_stop",
            f"Emergency stop triggered ({int(emergency_stops)} event(s)).",
        )
    if bool(human_intervention):
        return (False, "human_intervention", "Trial required human intervention.")
    if int(disallowed_contacts) > 0:
        return (
            False,
            "disallowed_contact",
            f"Disallowed contact detected ({int(disallowed_contacts)} event(s)).",
        )
    if not bool(grasp_succeeded):
        return (False, "grasp_failed", "Grasp did not engage or latch target object.")
    if bool(slip_detected):
        return (False, "object_slip", "Target object slipped during lift or transport.")
    if not bool(lift_succeeded):
        return (False, "lift_failed", "Target object was not lifted cleanly.")
    if placement_error_m is None or not math.isfinite(float(placement_error_m)):
        return (
            False,
            "placement_unmeasured",
            "Final placement error was not measured; cannot verify placement tolerance.",
        )
    err_m = float(placement_error_m)
    tol_m = float(place_tolerance_m)
    if err_m > tol_m:
        return (
            False,
            "placement_out_of_tolerance",
            f"Placement error {err_m * 1000.0:.2f} mm exceeds tolerance {tol_m * 1000.0:.2f} mm.",
        )
    return (
        True,
        None,
        f"Pick-and-place verified: placement error {err_m * 1000.0:.2f} mm <= {tol_m * 1000.0:.2f} mm.",
    )


@runtime_checkable
class RobotActionAdapter(Protocol):
    """Robot-independent execution adapter protocol."""

    adapter_id: str
    adapter_version: str
    robot_id: str
    morphology_family: str
    proof_class: ProofClass
    authority_tier: AuthorityTier
    backend_differences: BackendDifferences

    def validate_prerequisites(
        self,
        *,
        strict_calibrated: bool = True,
        physical_auth: PhysicalExecutionAuthorization | None = None,
    ) -> RunProvenance:
        ...

    def observe(self, phase_hint: str = "observe") -> ObservationContract:
        ...

    def plan(
        self, obs: ObservationContract, request: PickPlaceTaskRequest
    ) -> AdapterActionPlan:
        ...

    def approach(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        ...

    def grasp(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        ...

    def lift(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        ...

    def place(
        self, plan: AdapterActionPlan, obs: ObservationContract, attempt: int
    ) -> PhaseOutcome:
        ...

    def verify(
        self,
        plan: AdapterActionPlan,
        initial_obs: ObservationContract,
        final_obs: ObservationContract,
    ) -> PhaseOutcome:
        ...

    def recover(
        self, plan: AdapterActionPlan, failure: PhaseOutcome, attempt: int
    ) -> PhaseOutcome:
        ...

    def safe_finalize(self) -> PhaseOutcome:
        ...

    def collect_metrics(
        self, phases: Sequence[PhaseOutcome], verify_outcome: PhaseOutcome
    ) -> TrialMetrics:
        ...
