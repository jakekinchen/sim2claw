"""Gravity lag of the SO-101 follower's proportional-only position servos.

The follower's STS3215 servos run with P=16 and no integral term, so a servo
produces torque only in proportion to how far it sits behind its command.
Lifting or carrying a gravity load therefore needs a steady command lead of

    lead = holding torque / stiffness

Recorded holds on the shoulder lift, elbow and wrist flex all fit one
stiffness of about 0.22 N*m per degree. A joint that last moved with gravity
needs no lead: the gear train carries the load.

This module predicts that lead from the arm model. The gateway uses it so a
normal lag is not mistaken for a stall, and can add it to commands that lift.
It reads no hardware and grants no motion authority.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .paths import REPO_ROOT
from .scene import ROBOT_JOINTS


GRAVITY_LAG_SCHEMA = "sim2claw.so101_gravity_lag.v1"
DEFAULT_GRAVITY_LAG_CONFIG = (
    REPO_ROOT / "configs" / "hardware" / "so101_gravity_lag_v1.json"
)

HoldingTorque = Callable[[np.ndarray], np.ndarray]


class GravityLagError(ValueError):
    """The gravity-lag model or one of its inputs is invalid."""


def _six_finite(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(ROBOT_JOINTS),) or not np.isfinite(array).all():
        raise GravityLagError(f"{name} must be six finite joint values.")
    return array


@dataclass(frozen=True)
class GravityLagModel:
    """Command lead each joint needs to lift or carry its load at a pose.

    ``holding_torque`` maps follower joint positions in gateway units to the
    torque in N*m each servo must supply to hold still there, signed along
    the joint's positive direction. A stiffness of zero leaves a joint
    unmodelled.
    """

    holding_torque: HoldingTorque
    stiffness_newton_metres_per_degree: tuple[float, ...]
    maximum_lead_degrees: float
    lead_slew_degrees_per_second: float
    direction_deadband_degrees: float
    model_id: str = "unidentified"
    config_sha256: str | None = None

    def __post_init__(self) -> None:
        stiffness = np.asarray(
            self.stiffness_newton_metres_per_degree, dtype=np.float64
        )
        if (
            stiffness.shape != (len(ROBOT_JOINTS),)
            or not np.isfinite(stiffness).all()
            or np.any(stiffness < 0.0)
        ):
            raise GravityLagError(
                "Gravity-lag stiffness must be six finite non-negative values."
            )
        for value, name in (
            (self.maximum_lead_degrees, "maximum lead"),
            (self.lead_slew_degrees_per_second, "lead slew rate"),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise GravityLagError(f"Gravity-lag {name} must be positive.")
        if (
            not np.isfinite(self.direction_deadband_degrees)
            or self.direction_deadband_degrees < 0.0
        ):
            raise GravityLagError(
                "Gravity-lag direction deadband must be finite and non-negative."
            )
        object.__setattr__(
            self,
            "stiffness_newton_metres_per_degree",
            tuple(float(value) for value in stiffness),
        )

    def lifting_lead_degrees(self, pose_degrees: Any) -> np.ndarray:
        """Command minus position a joint settles at after lifting to ``pose``."""

        pose = _six_finite(pose_degrees, "Gravity-lag pose")
        torque = _six_finite(self.holding_torque(pose), "Holding torque")
        stiffness = np.asarray(self.stiffness_newton_metres_per_degree)
        modelled = stiffness > 0.0
        lead = np.zeros(len(ROBOT_JOINTS), dtype=np.float64)
        lead[modelled] = torque[modelled] / stiffness[modelled]
        return np.clip(lead, -self.maximum_lead_degrees, self.maximum_lead_degrees)

    def compensator(self, start_degrees: Any = None) -> "GravityLagCompensator":
        """A compensator with no lead, measuring travel from ``start_degrees``.

        Without a start, travel is measured from the first target it is given.
        """

        return GravityLagCompensator(self, start_degrees)


class GravityLagCompensator:
    """Lead to add to a stream of targets so lifting joints arrive on target.

    The lead follows the model while a joint's target moves against gravity
    and while it holds after such a move. It returns to zero once the target
    moves with gravity. A joint changes direction only after its target has
    travelled the deadband the other way, so encoder jitter in a live target
    cannot toggle the lead. Changes are slew-limited to keep commands smooth.
    """

    def __init__(self, model: GravityLagModel, start_degrees: Any = None):
        self.model = model
        # Target position at which each joint last advanced in its current
        # direction; travel back from here is what reverses the direction.
        self.turning_point: np.ndarray | None = (
            None
            if start_degrees is None
            else _six_finite(start_degrees, "Gravity-lag start").copy()
        )
        self.lifting = np.zeros(len(ROBOT_JOINTS), dtype=bool)
        self.lead = np.zeros(len(ROBOT_JOINTS), dtype=np.float64)

    def copy(self) -> "GravityLagCompensator":
        """An independent compensator in the same state, for a trial step."""

        twin = GravityLagCompensator(self.model)
        twin.turning_point = (
            None if self.turning_point is None else self.turning_point.copy()
        )
        twin.lifting = self.lifting.copy()
        twin.lead = self.lead.copy()
        return twin

    def step(self, target_degrees: Any, dt_seconds: float) -> np.ndarray:
        target = _six_finite(target_degrees, "Gravity-lag target")
        if not np.isfinite(dt_seconds) or dt_seconds < 0.0:
            raise GravityLagError("Gravity-lag interval must be finite and non-negative.")
        lifting_lead = self.model.lifting_lead_degrees(target)
        if self.turning_point is None:
            self.turning_point = target.copy()
        # Positive travel is motion against gravity since the turning point.
        travel = (target - self.turning_point) * np.sign(lifting_lead)
        # A joint with no gravity load has no lifting direction and no lead.
        loaded = lifting_lead != 0.0
        backtracking = np.where(self.lifting, travel < 0.0, travel > 0.0)
        reverses = backtracking & (
            np.abs(travel) >= self.model.direction_deadband_degrees
        )
        self.lifting = (self.lifting ^ reverses) & loaded
        follow = ~backtracking | reverses | ~loaded
        self.turning_point[follow] = target[follow]
        desired = np.where(self.lifting, lifting_lead, 0.0)
        largest_change = self.model.lead_slew_degrees_per_second * dt_seconds
        self.lead = self.lead + np.clip(
            desired - self.lead, -largest_change, largest_change
        )
        return self.lead.copy()


def so101_holding_torque(
    wrist_payload: str | None,
    *,
    mass_profile_path: Path | None = None,
) -> HoldingTorque:
    """Holding torque from the vendored SO-101 arm with the measured masses.

    This is the follower arm of the chess scene on its own: the scene mounts
    it upright and only turns it about the vertical, so gravity acts the same.
    Follower degrees map to model radians one to one for the five arm joints,
    the mapping the physical adapter in the replay candidates uses. The
    gripper stays at its model default; the jaw's weight shift is negligible.
    """

    import mujoco

    from .mass_profile_v2 import (
        apply_so101_mass_profile_any,
        load_so101_mass_profile_any,
    )
    from .paths import DEFAULT_SO101_MASS_PROFILE, SO101_MODEL_PATH

    arm = mujoco.MjSpec.from_file(str(SO101_MODEL_PATH))
    profile = load_so101_mass_profile_any(
        DEFAULT_SO101_MASS_PROFILE if mass_profile_path is None else Path(mass_profile_path)
    )
    if wrist_payload is not None and wrist_payload not in profile["payloads"]:
        raise GravityLagError(f"Unknown SO-101 wrist payload: {wrist_payload}.")
    apply_so101_mass_profile_any(arm, profile, payload_id=wrist_payload)
    model = arm.compile()
    data = mujoco.MjData(model)
    position_addresses: list[int] = []
    velocity_addresses: list[int] = []
    for joint in ROBOT_JOINTS:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if joint_id < 0:
            raise GravityLagError(f"Arm model has no joint named {joint}.")
        position_addresses.append(int(model.jnt_qposadr[joint_id]))
        velocity_addresses.append(int(model.jnt_dofadr[joint_id]))
    arm_positions = position_addresses[:5]
    bias = np.zeros(model.nv, dtype=np.float64)
    # One model instance is shared by every gateway in the process.
    lock = threading.Lock()

    def holding_torque(pose_degrees: np.ndarray) -> np.ndarray:
        with lock:
            data.qpos[arm_positions] = np.deg2rad(pose_degrees[:5])
            data.qvel[:] = 0.0
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            # With zero velocity and acceleration the inverse dynamics is gravity.
            mujoco.mj_rne(model, data, 0, bias)
            return bias[velocity_addresses].copy()

    return holding_torque


def _config_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GravityLagError(f"Gravity-lag {name} must be a number.")
    return float(value)


def load_gravity_lag_model(
    path: Path = DEFAULT_GRAVITY_LAG_CONFIG,
) -> GravityLagModel:
    try:
        raw = Path(path).read_bytes()
        config = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as error:
        raise GravityLagError(f"Gravity-lag config is unreadable: {path}") from error
    if not isinstance(config, dict) or config.get("schema_version") != GRAVITY_LAG_SCHEMA:
        raise GravityLagError("Gravity-lag config has the wrong schema.")
    stiffness_by_joint = config.get("stiffness_newton_metres_per_degree")
    if not isinstance(stiffness_by_joint, dict):
        raise GravityLagError("Gravity-lag config lacks per-joint stiffness.")
    unknown = sorted(set(stiffness_by_joint) - set(ROBOT_JOINTS))
    if unknown:
        raise GravityLagError(f"Gravity-lag config names an unknown joint: {unknown}.")
    stiffness = tuple(
        _config_number(stiffness_by_joint[joint], f"stiffness for {joint}")
        if joint in stiffness_by_joint
        else 0.0
        for joint in ROBOT_JOINTS
    )
    if not any(value > 0.0 for value in stiffness):
        raise GravityLagError("Gravity-lag config models no joint.")
    settings: dict[str, float] = {}
    for key in (
        "maximum_lead_degrees",
        "lead_slew_degrees_per_second",
        "direction_deadband_degrees",
    ):
        if key not in config:
            raise GravityLagError(f"Gravity-lag config lacks {key}.")
        settings[key] = _config_number(config[key], key)
    model_id = config.get("model_id")
    if not isinstance(model_id, str):
        raise GravityLagError("Gravity-lag config lacks a model id.")
    if "wrist_payload" not in config or not isinstance(
        config["wrist_payload"], (str, type(None))
    ):
        raise GravityLagError("Gravity-lag config lacks a wrist payload entry.")
    return GravityLagModel(
        holding_torque=so101_holding_torque(config["wrist_payload"]),
        stiffness_newton_metres_per_degree=stiffness,
        model_id=model_id,
        config_sha256=hashlib.sha256(raw).hexdigest(),
        **settings,
    )


@lru_cache(maxsize=1)
def default_gravity_lag_model() -> GravityLagModel:
    """The reviewed follower model, built once per process."""

    return load_gravity_lag_model()
