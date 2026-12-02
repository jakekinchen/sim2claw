"""Real-time driver of the capability lab for the ROS 2 simulation node.

:class:`LabRuntime` owns one :class:`~sim2claw.capability.lab.CapabilityLab`
and its :class:`~sim2claw.capability.sim_device.SimArmDevice` (left arm) and
advances physics one model timestep at a time; ``ros2/sim2claw_sim_node.py``
calls :meth:`LabRuntime.step` paced by the wall clock and maps ROS messages
onto the methods here. Nothing in this module imports ROS, so it is tested in
the uv environment.

Commands follow the Kinex device contracts and ``SimArmDevice.execute``:

* an arm trajectory (:meth:`submit_trajectory`) is timed from receipt,
  replaces the active one, is checked by ``SimArmDevice``'s own validation
  (unknown or repeated joints, targets outside the joint ranges) and is
  sampled piecewise-linearly at every physics step; a first point after
  ``t = 0`` is reached from the current command, joints it omits hold their
  command, and after its last point the arm settles for ``settle_s`` under
  the same tracking-error limit as ``execute``;
* the gripper target (:meth:`set_gripper_target`) is a jaw position inside
  the gripper joint's range that persists until replaced;
* contacts follow ``SimArmDevice``'s contact rule at every step, whether or
  not anything moves: a new disallowed contact (or a tolerated one that
  deepens or pushes harder) aborts the active trajectory and holds all six
  joints at their measured positions; the pairs in contact then become the
  tolerated baseline, so the arm can be commanded out of contact (the arm's
  momentum may push in once or twice more, and each time it holds again);
* :meth:`stop_arm` ends the trajectory and holds the measured arm posture;
  :meth:`stop_gripper` keeps the active grip target (Kinex gripper ``stop``),
  or holds the measured opening before any target was given.

:func:`hardware_request` is the node's start-up refusal: simulation only.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..lab import PANEL_CAMERA, CapabilityLab
from ..sim_device import SimArmDevice
from ..types import JointTrajectory, TrajectoryPoint
from .sim_endpoints import ARM, ARM_JOINT_NAMES, DEFAULT_DOMAIN_ID, GRIPPER_JOINT_NAME

SETTLE_S = 0.3  # SimArmDevice.execute's default settle
MAX_TRACKING_ERROR_RAD = 0.35  # SimArmDevice.execute's default limit
MAX_DOMAIN_ID = 232  # ROS 2 / Kinex RosRuntime.domain_id upper bound

PHYSICAL_REFUSAL = (
    "the sim2claw simulation node runs simulation only; physical devices go "
    "through the reviewed sim2claw physical gateway procedures"
)

# Device nodes that are hardware ports (serial, USB, cameras, buses). Terminal
# ptys (/dev/ttys*, /dev/pts/*) are not, so e.g. GPG_TTY does not trip this.
_HARDWARE_PATH = re.compile(
    r"/dev/(?:tty\.|cu\.|ttyUSB|ttyACM|ttyS\d|ttyAMA|ttyTHS|serial|video|media\d|v4l|"
    r"bus/usb|usb|hidraw|i2c-|spidev|gpiochip)"
)
_COM_PORT = re.compile(r"^(?:\\\\\.\\)?COM\d+$", re.IGNORECASE)
_HARDWARE_FLAGS = frozenset(
    {
        "--port",
        "--serial",
        "--serial-port",
        "--device",
        "--camera",
        "--video",
        "--robot-port",
        "--follower-port",
        "--leader-port",
        "--hardware",
        "--physical",
    }
)
_HARDWARE_ENV_NAME = re.compile(
    r"(?:^|_)(?:SERIAL|SERVO|ROBOT|FOLLOWER|LEADER|ARM|MOTOR|CAMERA|VIDEO|USB)_?"
    r"(?:PORT|DEVICE|DEV|INDEX|BUS)$"
)


def _names_hardware(value: str) -> bool:
    return bool(_HARDWARE_PATH.search(value) or _COM_PORT.match(value.strip()))


def hardware_request(argv: Sequence[str], environ: Mapping[str, str]) -> str:
    """Why the node must refuse to start, or ``""``.

    Refuses when any argument or environment value names a hardware port
    (serial/USB/camera device node or a COM port), any argument is a hardware
    flag (``--port``, ``--serial``, ``--camera``, ...), or an environment
    variable that selects a hardware port (``*_PORT``/``*_DEVICE``/``*_INDEX``
    /``*_BUS`` of a serial, servo, robot, follower, leader, arm, motor, camera,
    video or USB) is set.
    """

    for token in argv:
        flag, _, value = token.partition("=")
        if flag in _HARDWARE_FLAGS:
            return f"argument {flag!r} asks for hardware; {PHYSICAL_REFUSAL}"
        if _names_hardware(token) or (value and _names_hardware(value)):
            return f"argument {token!r} names a hardware port; {PHYSICAL_REFUSAL}"
    for name in sorted(environ):
        value = environ[name]
        if _names_hardware(value):
            return f"environment variable {name} names a hardware port; {PHYSICAL_REFUSAL}"
        if value.strip() and _HARDWARE_ENV_NAME.search(name.upper()):
            return f"environment variable {name} selects a hardware port; {PHYSICAL_REFUSAL}"
    return ""


def domain_id(environ: Mapping[str, str]) -> int:
    """``ROS_DOMAIN_ID`` from ``environ`` (default 61), checked to be 0..232."""

    raw = environ.get("ROS_DOMAIN_ID", "").strip()
    if not raw:
        return DEFAULT_DOMAIN_ID
    if not raw.isdigit() or int(raw) > MAX_DOMAIN_ID:
        raise ValueError(f"ROS_DOMAIN_ID must be an integer in 0..{MAX_DOMAIN_ID}, got {raw!r}")
    return int(raw)


@dataclass
class Event:
    """Something the node should log: ``kind`` is ``succeeded``, ``aborted``
    or ``collision``."""

    kind: str
    message: str
    contacts: tuple[str, ...] = ()


@dataclass
class _Active:
    columns: list[int]
    trajectory: JointTrajectory
    total_steps: int
    motion_steps: int
    step: int = 0
    worst_error: float = 0.0


@dataclass(frozen=True)
class JointReading:
    """Joint names, positions and velocities at simulation time ``time_s``."""

    name: tuple[str, ...]
    position: tuple[float, ...]
    velocity: tuple[float, ...]
    time_s: float


class LabRuntime:
    """The capability lab's left arm, stepped one timestep at a time.

    All public methods take :attr:`lock`, so ROS callbacks and the physics
    loop may call them from different threads. ``lab`` defaults to a fresh
    :class:`CapabilityLab` at its reset state.
    """

    def __init__(
        self,
        lab: CapabilityLab | None = None,
        *,
        settle_s: float = SETTLE_S,
        max_tracking_error_rad: float = MAX_TRACKING_ERROR_RAD,
    ) -> None:
        self.lab = lab if lab is not None else CapabilityLab(arm=ARM)
        self.settle_s = float(settle_s)
        self.max_tracking_error_rad = float(max_tracking_error_rad)
        if self.lab.arm != ARM:
            raise ValueError(f"the simulation node drives the {ARM} arm")
        if self.lab.joint_names != (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME):
            raise ValueError(f"unexpected lab joints {self.lab.joint_names}")
        self.device = SimArmDevice(self.lab)
        self.dt = float(self.lab.model.opt.timestep)
        self.lock = threading.RLock()
        self.steps = 0
        self._arm_columns = list(range(len(ARM_JOINT_NAMES)))
        self._gripper_column = len(ARM_JOINT_NAMES)
        self._gripper_range = tuple(float(v) for v in self.lab.joint_limits[self._gripper_column])
        self._command = self.lab.command()
        self._active: _Active | None = None
        self._gripper_commanded = False
        self._tolerated = self.lab.disallowed_contact_pairs()

    # ------------------------------------------------------------- commands
    def submit_trajectory(
        self,
        joint_names: Sequence[str],
        points: Sequence[tuple[Sequence[float], float]],
    ) -> str:
        """Start an arm trajectory now; ``""`` when accepted, else why not.

        ``points`` are ``(positions, time_from_start_s)``. A rejected
        trajectory changes nothing (an active one keeps running).
        """

        names = tuple(joint_names)
        if GRIPPER_JOINT_NAME in names:
            return (
                f"{GRIPPER_JOINT_NAME} is the gripper device's joint; command it "
                "through the gripper target"
            )
        if not points:
            return "trajectory has no points (use the stop service to stop)"
        try:
            trajectory = JointTrajectory(
                names,
                tuple(TrajectoryPoint(tuple(p), float(t)) for p, t in points),
            )
        except (TypeError, ValueError) as exc:
            return f"invalid trajectory: {exc}"
        problem = self.device._validate(trajectory)  # SimArmDevice.execute's checks
        if problem:
            return problem
        with self.lock:
            columns = [self.lab.joint_names.index(name) for name in names]
            if trajectory.points[0].time_from_start_s > 0.0:
                start = TrajectoryPoint(tuple(self._command[columns]), 0.0)
                trajectory = JointTrajectory(names, (start, *trajectory.points))
            motion_steps = math.ceil(trajectory.duration_s / self.dt - 1e-9)
            settle_steps = max(0, round(self.settle_s / self.dt))
            self._active = _Active(columns, trajectory, motion_steps + settle_steps, motion_steps)
            self._tolerated = self.lab.disallowed_contact_pairs()
        return ""

    def set_gripper_target(self, value: float) -> str:
        """Command the jaw to ``value`` rad; ``""`` when accepted, else why not."""

        low, high = self._gripper_range
        if not math.isfinite(value) or not low <= value <= high:
            return (
                f"{GRIPPER_JOINT_NAME} target {value!r} outside its range "
                f"[{low:.4f}, {high:.4f}] rad"
            )
        with self.lock:
            self._command[self._gripper_column] = float(value)
            self._gripper_commanded = True
            self._tolerated = self.lab.disallowed_contact_pairs()
        return ""

    def stop_arm(self) -> str:
        """End the active trajectory and hold the measured arm posture."""

        with self.lock:
            was_active = self._active is not None
            self._active = None
            measured = self.lab.joint_state().positions()
            self._command[self._arm_columns] = measured[self._arm_columns]
            self.lab.set_command(self._command)
            self._tolerated = self.lab.disallowed_contact_pairs()
        prefix = "stopped the active trajectory" if was_active else "no active trajectory"
        return f"{prefix}; holding the measured posture"

    def stop_gripper(self) -> str:
        """Keep the active grip target; before any target, hold the measured opening."""

        with self.lock:
            if self._gripper_commanded:
                return "keeping the active grip target"
            measured = self.lab.joint_state().positions()
            self._command[self._gripper_column] = measured[self._gripper_column]
            self.lab.set_command(self._command)
            self._tolerated = self.lab.disallowed_contact_pairs()
        return "no grip target yet; holding the measured opening"

    # -------------------------------------------------------------- physics
    def step(self) -> list[Event]:
        """Advance one timestep; return what happened to the active command."""

        with self.lock:
            active = self._active
            if active is not None:
                active.step += 1
                self._command[active.columns] = active.trajectory.sample(active.step * self.dt)
            self.lab.set_command(self._command)
            # SimArmDevice's contact rule; it appends to last_trace, which a
            # long-running node does not keep.
            contacts = self.device._step_checked(self._tolerated)
            self.device.last_trace.clear()
            self.steps += 1
            if contacts:
                self._hold_measured()
                return [
                    Event(
                        "collision",
                        f"disallowed contact at t={self.lab.data.time:.3f}s; "
                        "holding the measured posture",
                        tuple(contacts),
                    )
                ]
            if active is None:
                return []
            measured = self.lab.joint_state().positions()
            error = float(
                np.max(np.abs(measured[active.columns] - self._command[active.columns]))
            )
            active.worst_error = max(active.worst_error, error)
            if error > self.max_tracking_error_rad:
                self._hold_measured()
                return [
                    Event(
                        "aborted",
                        f"tracking error {error:.3f} rad exceeds "
                        f"{self.max_tracking_error_rad:.3f} rad; holding the measured posture",
                    )
                ]
            if active.step >= active.total_steps:
                self._active = None
                return [
                    Event(
                        "succeeded",
                        f"trajectory finished (max tracking error {active.worst_error:.3f} rad)",
                    )
                ]
            return []

    def _hold_measured(self) -> None:
        self._active = None
        self.device._hold_here()  # all six joints at their measured positions
        self._command = self.lab.command()
        self._tolerated = self.lab.disallowed_contact_pairs()

    # -------------------------------------------------------------- reading
    @property
    def time_s(self) -> float:
        with self.lock:
            return float(self.lab.data.time)

    @property
    def active(self) -> bool:
        with self.lock:
            return self._active is not None

    def joint_readings(self) -> tuple[JointReading, JointReading]:
        """Arm (five joints) and gripper readings from one physics state."""

        with self.lock:
            state = self.lab.joint_state()
        arm = len(ARM_JOINT_NAMES)
        return (
            JointReading(state.name[:arm], state.position[:arm], state.velocity[:arm], state.stamp_s),
            JointReading(state.name[arm:], state.position[arm:], state.velocity[arm:], state.stamp_s),
        )

    def lamps(self) -> tuple[dict[str, bool], float]:
        """What each lamp shows (on/off) and the simulation time."""

        with self.lock:
            return self.lab.lamp_states(), float(self.lab.data.time)

    def update_scene(self, renderer) -> float:
        """Load the ``panel_cam`` view into ``renderer`` (a ``mujoco.Renderer``);
        return the simulation time it shows. Render afterwards, unlocked."""

        with self.lock:
            renderer.update_scene(self.lab.data, camera=PANEL_CAMERA)
            return float(self.lab.data.time)

    def command(self) -> np.ndarray:
        """The six position commands (arm then gripper)."""

        with self.lock:
            return self._command.copy()


__all__ = [
    "Event",
    "JointReading",
    "LabRuntime",
    "MAX_TRACKING_ERROR_RAD",
    "PHYSICAL_REFUSAL",
    "SETTLE_S",
    "domain_id",
    "hardware_request",
]
