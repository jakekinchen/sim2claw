"""Read-only digital-twin synchronizer (Real-is-Sim adaptation).

A MuJoCo model of the workcell is kept synchronized with an observed joint
state stream (a replayed log, a synthetic signal, or, later, a ROS 2 topic).
The twin sits between policies and hardware: :meth:`TwinSynchronizer.gate`
says whether a trajectory may be forwarded, but this module never forwards
anything and has no hardware access. Everything is simulation tier; times come
from an injected clock so tests never sleep.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Protocol, Sequence, runtime_checkable

import mujoco
import numpy as np

from .types import JointState, JointTrajectory

ARM_JOINT_SUFFIXES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
GRIPPER_SUFFIX = "gripper"


# --------------------------------------------------------------------- clocks
class ManualClock:
    """Deterministic clock: ``sleep`` advances time instead of blocking."""

    def __init__(self, start_s: float = 0.0) -> None:
        self._t = float(start_s)

    def now(self) -> float:
        return self._t

    def sleep(self, dt_s: float) -> None:
        self._t += float(dt_s)


class MonotonicClock:
    """Wall-clock adapter for live use (never used by the tests)."""

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, dt_s: float) -> None:
        time.sleep(max(0.0, dt_s))


# -------------------------------------------------------------------- sources
@runtime_checkable
class JointStateSource(Protocol):
    def poll(self) -> JointState | None: ...


class ReplaySource:
    """Yield recorded states in ``stamp_s`` order as the clock reaches them."""

    def __init__(
        self, states: Sequence[JointState], now: Callable[[], float] | None = None
    ) -> None:
        self._states = sorted(states, key=lambda s: s.stamp_s)
        self._now = now
        self._i = 0

    def poll(self) -> JointState | None:
        if self._i >= len(self._states):
            return None
        state = self._states[self._i]
        if self._now is not None and state.stamp_s > self._now():
            return None
        self._i += 1
        return state


class SyntheticSource:
    """Sinusoidal joint stream, ``q_j(t) = amplitude * sin(2 pi f t + phi_j)``.

    Emits one sample per ``1/sample_rate_hz`` of the injected clock, stamped
    with the clock time, until ``dropout_after_s`` (then ``poll`` returns None).
    """

    def __init__(
        self,
        names: Sequence[str],
        *,
        amplitude: float,
        frequency_hz: float,
        noise_rad: float = 0.0,
        dropout_after_s: float | None = None,
        seed: int = 0,
        now: Callable[[], float],
        sample_rate_hz: float = 30.0,
    ) -> None:
        self.names = tuple(names)
        self.amplitude = float(amplitude)
        self.frequency_hz = float(frequency_hz)
        self.noise_rad = float(noise_rad)
        self.dropout_after_s = dropout_after_s
        self._rng = np.random.default_rng(seed)
        self._now = now
        self._period = 1.0 / float(sample_rate_hz)
        self._next_s: float | None = None
        self._phase = np.linspace(0.0, 1.0, len(self.names), endpoint=False)

    def true_position(self, t: float) -> np.ndarray:
        """Noise-free signal at time ``t``."""

        return self.amplitude * np.sin(2 * np.pi * self.frequency_hz * t + self._phase)

    def poll(self) -> JointState | None:
        t = self._now()
        if self.dropout_after_s is not None and t > self.dropout_after_s:
            return None
        if self._next_s is not None and t < self._next_s - 1e-12:
            return None
        self._next_s = t + self._period
        q = self.true_position(t)
        if self.noise_rad:
            q = q + self._rng.normal(0.0, self.noise_rad, size=q.shape)
        return JointState(name=self.names, position=tuple(q), stamp_s=t)


# ----------------------------------------------------------------- the twin
@dataclass(frozen=True)
class TwinSample:
    time_s: float
    twin_position: tuple[float, ...]  # twin arm joints (+ gripper), workcell order
    observation_age_s: float | None  # None when nothing has been ingested
    joint_residual_rad: float  # max |twin arm qpos - latest raw observation|
    tool_residual_m: float  # |FK(twin) - FK(raw observation)| of the tool point
    in_sync: bool
    reason: str = ""

    def to_json(self) -> dict:
        return asdict(self)


class TwinSynchronizer:
    """Keep one arm of the workcell model synchronized with observations."""

    def __init__(
        self,
        model: mujoco.MjModel,
        arm: str,
        *,
        rate_hz: float = 60.0,
        mode: str = "kinematic",
        max_age_s: float = 0.1,
        max_joint_residual_rad: float = 0.05,
        max_tool_residual_m: float = 0.01,
        max_extrapolation_s: float = 0.05,
    ) -> None:
        if mode not in ("kinematic", "dynamic"):
            raise ValueError("mode must be 'kinematic' or 'dynamic'")
        self.model = model
        self.arm = arm
        self.rate_hz = float(rate_hz)
        self.mode = mode
        self.max_age_s = max_age_s
        self.max_joint_residual_rad = max_joint_residual_rad
        self.max_tool_residual_m = max_tool_residual_m
        self.max_extrapolation_s = max_extrapolation_s

        self.arm_joint_names = tuple(f"{arm}_{s}" for s in ARM_JOINT_SUFFIXES)
        self.joint_names = self.arm_joint_names + (f"{arm}_{GRIPPER_SUFFIX}",)
        self._qadr = {}
        self._act = {}
        for name in self.joint_names:
            self._qadr[name] = int(model.joint(name).qposadr[0])
            self._act[name] = int(model.actuator(name).id)
        tool = f"{arm}_press_tip"
        try:
            self._tool_site = int(model.site(tool).id)
        except KeyError:
            self._tool_site = int(model.site(f"{arm}_gripperframe").id)
        self.tool_site_name = model.site(self._tool_site).name

        self._data = mujoco.MjData(model)  # the twin
        self._scratch = mujoco.MjData(model)  # FK of the raw observation
        mujoco.mj_forward(model, self._data)
        self._holds = np.array(self._data.ctrl, dtype=float)
        self._steps_per_tick = max(1, round(1.0 / (self.rate_hz * model.opt.timestep)))

        # (arrival_s, {joint: position}) for the two latest observations
        self._obs: list[tuple[float, dict[str, float]]] = []
        self._initialized = False
        self._joint_res = float("inf")
        self._tool_res = float("inf")
        self._last: TwinSample | None = None

    # ------------------------------------------------------------- accessors
    @property
    def data(self) -> mujoco.MjData:
        return self._data

    @property
    def last_sample(self) -> TwinSample | None:
        return self._last

    def twin_positions(self, names: Sequence[str] | None = None) -> np.ndarray:
        names = self.joint_names if names is None else names
        return np.asarray([self._data.qpos[self._qadr[n]] for n in names], dtype=float)

    # ---------------------------------------------------------------- ingest
    def ingest(self, state: JointState, arrival_s: float | None = None) -> None:
        """Store an observation; ``arrival_s`` defaults to its ``stamp_s``.

        Arrival times must be monotonic; an older sample is ignored.
        """

        arrival = float(state.stamp_s if arrival_s is None else arrival_s)
        if self._obs and arrival < self._obs[-1][0]:
            return
        values = {
            n: float(p)
            for n, p in zip(state.name, state.position)
            if n in self._qadr
        }
        if not values:
            return
        if self._obs:
            # carry joints this message omits (e.g. gripper) from the previous one
            merged = dict(self._obs[-1][1])
            merged.update(values)
            values = merged
        self._obs.append((arrival, values))
        self._obs = self._obs[-2:]

    # ------------------------------------------------------------------ tick
    def _observed_vector(self, which: int, now_s: float, extrapolate: bool) -> np.ndarray:
        arrival, latest = self._obs[which]
        out = np.array([latest.get(n, np.nan) for n in self.joint_names])
        if extrapolate and len(self._obs) == 2:
            t0, prev = self._obs[0]
            dt = arrival - t0
            if dt > 1e-9:
                horizon = min(max(now_s - arrival, 0.0), self.max_extrapolation_s)
                for i, n in enumerate(self.joint_names):
                    if n in prev and n in latest:
                        out[i] = latest[n] + (latest[n] - prev[n]) / dt * horizon
        return out

    def _fk_tool(self, data: mujoco.MjData) -> np.ndarray:
        mujoco.mj_kinematics(self.model, data)
        return np.array(data.site_xpos[self._tool_site])

    def tick(self, now_s: float) -> TwinSample:
        if not self._obs:
            twin = tuple(float(v) for v in self.twin_positions())
            self._last = TwinSample(now_s, twin, None, float("inf"), float("inf"), False, "no data")
            return self._last

        arrival = self._obs[-1][0]
        age = max(0.0, now_s - arrival)
        target = self._observed_vector(-1, now_s, extrapolate=True)
        raw = self._observed_vector(-1, now_s, extrapolate=False)

        if self.mode == "kinematic" or not self._initialized:
            for i, n in enumerate(self.joint_names):
                if not np.isnan(target[i]):
                    self._data.qpos[self._qadr[n]] = target[i]
            self._data.qvel[:] = 0.0
            self._initialized = True
        if self.mode == "dynamic":
            ctrl = np.array(self._holds)
            for i, n in enumerate(self.joint_names):
                if not np.isnan(target[i]):
                    ctrl[self._act[n]] = target[i]
            self._data.ctrl[:] = ctrl
            for _ in range(self._steps_per_tick):
                mujoco.mj_step(self.model, self._data)
        mujoco.mj_forward(self.model, self._data)

        # residuals against the latest raw (non-extrapolated) observation
        n_arm = len(self.arm_joint_names)
        twin_arm = self.twin_positions(self.arm_joint_names)
        raw_arm = raw[:n_arm]
        seen = ~np.isnan(raw_arm)
        joint_res = float(np.max(np.abs(twin_arm[seen] - raw_arm[seen]))) if seen.any() else 0.0

        self._scratch.qpos[:] = self._data.qpos
        for i, n in enumerate(self.joint_names):
            if not np.isnan(raw[i]):
                self._scratch.qpos[self._qadr[n]] = raw[i]
        tool_res = float(
            np.linalg.norm(self._fk_tool(self._scratch) - np.array(self._data.site_xpos[self._tool_site]))
        )

        self._joint_res, self._tool_res = joint_res, tool_res
        twin = tuple(float(v) for v in self.twin_positions())
        ok, reason = self._evaluate(age, joint_res, tool_res)
        self._last = TwinSample(now_s, twin, age, joint_res, tool_res, ok, reason)
        return self._last

    def _evaluate(self, age: float, joint_res: float, tool_res: float) -> tuple[bool, str]:
        reasons = []
        latest = self._obs[-1][1] if self._obs else {}
        missing = [n for n in self.arm_joint_names if n not in latest]
        if missing:
            reasons.append(f"incomplete arm data (missing {missing})")
        if age > self.max_age_s:
            reasons.append(f"stale observation (age {age:.3f}s > {self.max_age_s}s)")
        if joint_res > self.max_joint_residual_rad:
            reasons.append(f"joint residual {joint_res:.4f} rad > {self.max_joint_residual_rad}")
        if tool_res > self.max_tool_residual_m:
            reasons.append(f"tool residual {tool_res:.4f} m > {self.max_tool_residual_m}")
        return not reasons, "; ".join(reasons)

    # ---------------------------------------------------------------- health
    def health(self, now_s: float) -> dict:
        """Sync status at ``now_s``: observation age is re-evaluated against the
        current time, so a stalled tick loop cannot report a stale twin in sync."""

        if self._last is None or not self._obs:
            return {"in_sync": False, "reason": "no data", "proof_class": "simulation"}
        age = max(0.0, now_s - self._obs[-1][0])
        ok, reason = self._evaluate(age, self._joint_res, self._tool_res)
        return {
            "in_sync": ok,
            "reason": reason,
            "observation_age_s": age,
            "joint_residual_rad": self._joint_res,
            "tool_residual_m": self._tool_res,
            "time_s": now_s,
            "last_tick_s": self._last.time_s,
            "mode": self.mode,
            "proof_class": "simulation",
        }

    # ------------------------------------------------------------------ gate
    def gate(self, trajectory: JointTrajectory, now_s: float) -> tuple[bool, str]:
        """May this trajectory be forwarded? Pure check; forwards nothing."""

        h = self.health(now_s)
        if not h["in_sync"]:
            return False, f"twin not in sync: {h['reason'] or 'unknown'}"
        unknown = [n for n in trajectory.joint_names if n not in self._qadr]
        if unknown:
            return False, f"trajectory joints not on twin arm {self.arm}: {unknown}"
        first = np.asarray(trajectory.points[0].positions, dtype=float)
        twin = self.twin_positions(trajectory.joint_names)
        err = float(np.max(np.abs(first - twin)))
        if err > self.max_joint_residual_rad:
            return False, (
                f"trajectory start differs from twin by {err:.4f} rad "
                f"(> {self.max_joint_residual_rad})"
            )
        return True, "in sync and trajectory starts at the twin state"

    # ------------------------------------------------------------------- run
    def run(self, source: JointStateSource, duration_s: float, clock) -> list[TwinSample]:
        """Fixed-rate loop: poll, ingest, tick, then ``clock.sleep(1/rate)``."""

        period = 1.0 / self.rate_hz
        samples = []
        for _ in range(int(round(duration_s * self.rate_hz))):
            now = clock.now()
            while (state := source.poll()) is not None:
                self.ingest(state, arrival_s=now)
            samples.append(self.tick(now))
            clock.sleep(period)
        return samples
