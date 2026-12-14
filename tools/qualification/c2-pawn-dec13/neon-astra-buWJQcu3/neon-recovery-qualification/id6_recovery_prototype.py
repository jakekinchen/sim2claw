"""Offline prototype & fault-injection qualification for single-axis ID 6 recovery and first motion.

Proof class: simulated_gateway / synthetic / offline_replay only.
Zero physical hardware access; serial.Serial.open is blocked before sim2claw imports.
All outputs remain inside this subdirectory; dirty checkout files are never modified.
"""

from __future__ import annotations

from contextlib import nullcontext
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import serial


def _forbid_serial(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("Physical serial.Serial.open is forbidden in offline prototype.")


serial.Serial.open = _forbid_serial

ROOT = Path("/Users/kelly/Developer/sim2claw")
OUT_DIR = Path(__file__).resolve().parent
ASTRA_DIR = OUT_DIR.parent
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import pytest

import test_digital_follower as fx
from test_goal_first_replay import fixture as servo_fixture
from test_robot_bench import SAMPLE_CAL, _FakeBus, _FakeFollower

from sim2claw import bench_closed_loop as closed
from sim2claw import physical_gateway as gw_mod
from sim2claw import robot_bench as bench
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, PhysicalGatewayError, ROBOT_JOINTS, SO101PhysicalGateway
from sim2claw.release_evidence import MAX_GAP_S, RAW_TOLERANCE
from sim2claw.robot_bench import PARK_ALIGN_HOLD_S, Waypoint, evaluate_runner_startup, execute_plan, raw_to_units
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE

# --- Protocol-level single-axis ID 6 goal-alignment allowlist ----------------

ID6 = 6
ID6_INDEX = 5
IDS = (1, 2, 3, 4, 5, 6)
DEFAULT_CAPS = (1000, 1000, 1000, 1000, 1000, 500)
STAGED_CAP = 50
POST_RELEASE_SAMPLES = 20
POST_RELEASE_DT_S = 0.025


def feetech_packet(fields: tuple[int, ...]) -> tuple[int, ...]:
    return (0xFF, 0xFF, *fields, (~sum(fields)) & 0xFF)


def id6_write_frame(address: int, value: int, *, size: int) -> tuple[int, ...]:
    if size == 1:
        params = (address, value & 0xFF)
    elif size == 2:
        params = (address, value & 0xFF, (value >> 8) & 0xFF)
    else:
        raise ValueError("size must be 1 or 2")
    return feetech_packet((ID6, len(params) + 2, 0x03, *params))


def id6_align_frame_allowed(
    frame: tuple[int, ...],
    phase: str,
    *,
    target_goal_raw: int,
    staged_cap: int = STAGED_CAP,
    restore_cap: int = DEFAULT_CAPS[ID6_INDEX],
) -> bool:
    """Strict wire allowlist for single-axis ID 6 goal alignment: NEVER admits writes to IDs 1..5."""
    if (
        len(frame) < 6
        or frame[:2] != (0xFF, 0xFF)
        or any(type(b) is not int or not 0 <= b <= 255 for b in frame)
        or len(frame) != frame[3] + 4
        or frame != feetech_packet(frame[2:-1])
    ):
        return False
    servo_id, _, op, *params = frame[2:-1]
    params_t = tuple(params)
    # Reads and pings
    if op == 0x82:
        return servo_id == 0xFE and tuple(params_t[2:]) == IDS
    if servo_id not in IDS:
        return False
    if op in (0x01, 0x02):
        return True
    if op != 0x03:
        return False
    # Defensive torque-off allowed on ID 6 during release, or all axes on emergency abort
    if params_t == (40, 0):
        return (servo_id == ID6 and phase in ("release", "emergency_release")) or phase == "emergency_release"
    # Every other write MUST target ID 6 exclusively!
    if servo_id != ID6:
        return False
    if phase == "stage_cap":
        return params_t == (48, staged_cap & 0xFF, (staged_cap >> 8) & 0xFF)
    if phase == "align_goal":
        return params_t == (42, target_goal_raw & 0xFF, (target_goal_raw >> 8) & 0xFF)
    if phase == "restore_cap":
        return params_t == (48, restore_cap & 0xFF, (restore_cap >> 8) & 0xFF)
    return False


def run_id6_single_axis_goal_align_prototype(
    bus: Any,
    clock: Any,
    *,
    expected_pose: tuple[int, ...],
    expected_retained: tuple[int, ...],
    expected_caps: tuple[int, ...] = DEFAULT_CAPS,
    corridor_raw: tuple[int, int] = (2042, 2060),
    peer_trip_counts: int = 1,
    staged_cap: int = STAGED_CAP,
    on_before_write: Any = None,
    inject_bad_peer_frame: bool = False,
) -> dict[str, Any]:
    """Prototype single-axis ID 6 goal-alignment recovery on an in-memory ServoBus.

    Treats the single unicast Goal_Position write to ID 6 as possible motor activation:
    - Zero writes ever permitted to IDs 1..5 (enforced by wire allowlist).
    - Stages Torque_Limit=50 on ID 6 while stopped.
    - Re-verifies exact all-off, pose, goals, caps, and freshness <= 100 ms immediately before write.
    - Writes Goal_Position = expected_pose[5] to ID 6 ONLY, observes response + peers, then
      issues priority Torque_Enable = 0 and verifies 20 all-off samples before restoring cap=500.
    """
    target_goal = int(expected_pose[ID6_INDEX])
    report: dict[str, Any] = {
        "procedure": "id6_single_axis_goal_align_prototype.v1",
        "proof_class": "simulated_gateway",
        "hardware_authority": False,
        "target_joint": "gripper",
        "target_goal_raw": target_goal,
        "expected_pose": list(expected_pose),
        "expected_retained": list(expected_retained),
        "passed": False,
        "errors": [],
        "write_frames": [],
        "rejected_frames": [],
        "id6_goal_writes": 0,
        "peer_writes_sent": 0,
        "emergency_all_off_sent": False,
        "all_off_verified": False,
        "cap_staged": False,
        "cap_restored": False,
        "post_release_samples": [],
        "final_state": None,
    }
    phase = "stopped"
    goal_may_have_armed = False
    bus.connect()

    def _transmit(frame: tuple[int, ...]) -> None:
        if not id6_align_frame_allowed(
            frame, phase, target_goal_raw=target_goal, staged_cap=staged_cap, restore_cap=expected_caps[ID6_INDEX]
        ):
            report["rejected_frames"].append({"phase": phase, "frame": list(frame)})
            raise PhysicalGatewayError("Wire allowlist rejected unauthorized frame in ID 6 alignment.")
        servo_id = frame[2]
        if frame[4] == 0x03:
            report["write_frames"].append({"phase": phase, "servo_id": servo_id, "addr": frame[5], "frame": list(frame)})
            if servo_id != ID6 and frame[5] != 40:
                report["peer_writes_sent"] += 1

    def _read_bank(reg: str) -> tuple[int, ...]:
        vals = bus.sync_read(reg, normalize=False, num_retry=0)
        if set(vals) != set(ROBOT_JOINTS) or any(type(v) is not int for v in vals.values()):
            raise PhysicalGatewayError(f"Invalid {reg} bank readback.")
        return tuple(vals[j] for j in ROBOT_JOINTS)

    try:
        # Step 0: Optional wire-allowlist negative check
        if inject_bad_peer_frame:
            bad_elbow_write = feetech_packet((3, 5, 0x03, 42, 3029 & 0xFF, (3029 >> 8) & 0xFF))
            _transmit(bad_elbow_write)

        # Step 1: Verify exact stopped initial state
        t0 = clock()
        t_mask = _read_bank("Torque_Enable")
        p_raw = _read_bank("Present_Position")
        g_raw = _read_bank("Goal_Position")
        c_raw = _read_bank("Torque_Limit")
        if t_mask != (0,) * 6:
            raise PhysicalGatewayError(f"Follower torque not all off before ID 6 alignment: {t_mask}")
        if p_raw != expected_pose:
            raise PhysicalGatewayError(f"Pose changed before ID 6 alignment: {p_raw} != {expected_pose}")
        if g_raw != expected_retained:
            raise PhysicalGatewayError(f"Retained goals changed before ID 6 alignment: {g_raw} != {expected_retained}")
        if c_raw != expected_caps:
            raise PhysicalGatewayError(f"Torque limits differ before ID 6 alignment: {c_raw} != {expected_caps}")
        if not corridor_raw[0] <= target_goal <= corridor_raw[1]:
            raise PhysicalGatewayError(f"Target gripper goal {target_goal} outside corridor {corridor_raw}.")
        if not 0.0 <= clock() - t0 <= MAX_GAP_S:
            raise PhysicalGatewayError("Stale pre-stage observation.")

        # Step 2: Stage low Torque_Limit=50 on ID 6 ONLY while stopped
        phase = "stage_cap"
        _transmit(id6_write_frame(48, staged_cap, size=2))
        bus.write("Torque_Limit", "gripper", staged_cap, normalize=False, num_retry=0)
        report["cap_staged"] = True
        phase = "stopped"

        # Step 3: Final fresh barrier immediately before potentially energizing Goal_Position write
        t_bar = clock()
        if _read_bank("Torque_Enable") != (0,) * 6:
            raise PhysicalGatewayError("Torque changed after staging ID 6 cap.")
        if _read_bank("Present_Position") != expected_pose:
            raise PhysicalGatewayError("Position changed after staging ID 6 cap.")
        if _read_bank("Goal_Position") != expected_retained:
            raise PhysicalGatewayError("Retained goals changed after staging ID 6 cap.")
        expected_staged_caps = (*expected_caps[:5], staged_cap)
        if _read_bank("Torque_Limit") != expected_staged_caps:
            raise PhysicalGatewayError("Staged ID 6 torque limit echo mismatch.")
        if on_before_write is not None:
            on_before_write()
        if not 0.0 <= clock() - t_bar <= MAX_GAP_S:
            raise PhysicalGatewayError("Stale observation immediately before ID 6 goal write.")

        # Step 4: Single unicast Goal_Position = target_goal to ID 6 ONLY (treated as activation!)
        phase = "align_goal"
        _transmit(id6_write_frame(42, target_goal, size=2))
        goal_may_have_armed = True
        report["id6_goal_writes"] += 1
        t_write = clock()
        bus.write("Goal_Position", "gripper", target_goal, normalize=False, num_retry=0)
        clock.sleep(0.020)

        # Step 5: Observe ID 6 + all 5 peers immediately after write
        mask_after = _read_bank("Torque_Enable")
        pos_after = _read_bank("Present_Position")
        goal_after = _read_bank("Goal_Position")
        report["after_goal_write"] = {
            "dt_s": round(clock() - t_write, 4),
            "torque": list(mask_after),
            "raw": list(pos_after),
            "goal": list(goal_after),
        }
        if not 0.0 <= clock() - t_write <= MAX_GAP_S:
            raise PhysicalGatewayError("Stale observation after ID 6 goal write.")
        if any(mask_after[:5]):
            raise PhysicalGatewayError(f"Unexpected peer torque engagement during ID 6 alignment: {mask_after}")
        if any(abs(pos_after[i] - expected_pose[i]) > peer_trip_counts for i in range(5)):
            raise PhysicalGatewayError(f"Peer joint moved during ID 6 alignment: {pos_after} vs {expected_pose}")
        if not corridor_raw[0] <= pos_after[ID6_INDEX] <= corridor_raw[1]:
            raise PhysicalGatewayError(
                f"Gripper left corridor {corridor_raw} after ID 6 goal write: {pos_after[ID6_INDEX]}"
            )
        if abs(pos_after[ID6_INDEX] - target_goal) > RAW_TOLERANCE:
            raise PhysicalGatewayError(
                f"Gripper drifted {pos_after[ID6_INDEX] - target_goal:+d} counts during ID 6 alignment."
            )
        expected_new_goals = (*expected_retained[:5], target_goal)
        if goal_after != expected_new_goals:
            raise PhysicalGatewayError(f"Goal echo mismatch after ID 6 alignment: {goal_after} != {expected_new_goals}")

    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        # Priority torque-off release whenever Goal_Position write may have armed!
        try:
            if goal_may_have_armed:
                # Check if emergency all-off is needed (peer torque or transport uncertainty)
                need_all_off = any("peer torque" in e.lower() or "lost" in e.lower() for e in report["errors"])
                if need_all_off:
                    phase = "emergency_release"
                    report["emergency_all_off_sent"] = True
                    for sid, jname in zip(IDS, ROBOT_JOINTS, strict=True):
                        _transmit(feetech_packet((sid, 4, 0x03, 40, 0)))
                    bus.sync_write("Torque_Enable", 0, normalize=False, num_retry=0)
                else:
                    phase = "release"
                    _transmit(id6_write_frame(40, 0, size=1))
                    bus.write("Torque_Enable", "gripper", 0, normalize=False, num_retry=0)

                # Observe all 20 post-release samples confirming all-off (never abort torque-off verification on corridor fault)
                all_off_ok = True
                corridor_noted = False
                peer_noted = False
                for _ in range(POST_RELEASE_SAMPLES):
                    m = _read_bank("Torque_Enable")
                    p = _read_bank("Present_Position")
                    report["post_release_samples"].append({"torque": list(m), "raw": list(p)})
                    if m != (0,) * 6:
                        all_off_ok = False
                        report["errors"].append(f"Torque non-zero during post-release: {m}")
                        phase = "emergency_release"
                        report["emergency_all_off_sent"] = True
                        bus.sync_write("Torque_Enable", 0, normalize=False, num_retry=0)
                        break
                    if not corridor_noted and not corridor_raw[0] <= p[ID6_INDEX] <= corridor_raw[1]:
                        corridor_noted = True
                        report["errors"].append(f"Gripper left corridor after release: {p[ID6_INDEX]}")
                    if not peer_noted and any(abs(p[i] - expected_pose[i]) > peer_trip_counts for i in range(5)):
                        peer_noted = True
                        report["errors"].append(f"Peer moved after release: {p}")
                    clock.sleep(POST_RELEASE_DT_S)
                report["all_off_verified"] = all_off_ok and len(report["post_release_samples"]) == POST_RELEASE_SAMPLES
            else:
                report["all_off_verified"] = _read_bank("Torque_Enable") == (0,) * 6

            # Restore Torque_Limit = 500 ONLY when verified all-off
            if report["cap_staged"] and report["all_off_verified"]:
                phase = "restore_cap"
                _transmit(id6_write_frame(48, expected_caps[ID6_INDEX], size=2))
                bus.write("Torque_Limit", "gripper", expected_caps[ID6_INDEX], normalize=False, num_retry=0)
                if _read_bank("Torque_Limit") == expected_caps:
                    report["cap_restored"] = True
                else:
                    report["errors"].append("Failed to verify Torque_Limit restore on ID 6.")

            final_raw = _read_bank("Present_Position")
            final_goal = _read_bank("Goal_Position")
            final_torque = _read_bank("Torque_Enable")
            report["final_state"] = {
                "raw": list(final_raw),
                "retained_goal_raw": list(final_goal),
                "torque": list(final_torque),
                "all_six_torque_off": final_torque == (0,) * 6,
                "raw_minus_retained": [r - g for r, g in zip(final_raw, final_goal)],
            }
            if final_torque != (0,) * 6:
                report["errors"].append(f"Final torque not all off: {final_torque}")
            if not report["errors"]:
                # Verify final alignment passes strict 6-count default policy
                pol = evaluate_runner_startup(report["final_state"], sync_stale_goals=False)
                report["post_alignment_default_policy"] = pol
                if not pol["admitted"]:
                    report["errors"].append(f"Post-alignment still blocked: {pol['refusal']}")
        except Exception as cleanup_exc:
            report["errors"].append(f"Cleanup error: {type(cleanup_exc).__name__}: {cleanup_exc}")
        finally:
            try:
                bus.disconnect(False)
            except Exception as disc_exc:
                report["errors"].append(f"Disconnect error: {disc_exc}")

    report["passed"] = (
        not report["errors"]
        and report["all_off_verified"]
        and (not report["cap_staged"] or report["cap_restored"])
        and report["peer_writes_sent"] == 0
    )
    return report


# --- Realistic stick-slip + elastic-rebound simulated bus for 6-axis cycles --

class _StickSlipBus(_FakeBus):
    """Simulated STS3215 bus with physical PD stick-slip (breakaway=8ct, arrest=5ct on ID 6)
    and optional elastic foam rebound when restoring torque relaxes."""

    def __init__(
        self,
        start_raw: list[int],
        initial_goals_raw: list[int],
        *,
        breakaway: dict[str, int],
        arrest: dict[str, int],
        goal_write_energizes: tuple[str, ...] = ROBOT_JOINTS,
        foam_rebound_below_raw: int | None = None,
        foam_rebound_counts: int = 0,
    ) -> None:
        super().__init__(start_raw, initial_goals_raw=initial_goals_raw)
        self.breakaway = dict(breakaway)
        self.arrest = dict(arrest)
        self.moving = {j: 0 for j in ROBOT_JOINTS}
        self.goal_write_energizes = tuple(goal_write_energizes)
        self.foam_rebound_below_raw = foam_rebound_below_raw
        self.foam_rebound_counts = int(foam_rebound_counts)
        self._rebound_triggered = False
        self.write_log: list[str] = []
        self.torque_limits = {j: int(DEFAULT_CAPS[i]) for i, j in enumerate(ROBOT_JOINTS)}
        self.in_align = False

    def reset_log(self) -> None:
        self.write_log.clear()
        self.in_align = False
        self._rebound_triggered = False

    def sync_read(self, register: str, normalize: bool = True, num_retry: int = 0) -> dict[str, Any]:
        if register == "Torque_Limit":
            self.transaction()
            return dict(self.torque_limits)
        return super().sync_read(register, normalize=normalize, num_retry=num_retry)

    def write(self, register: str, joint: str, value: int, normalize: bool = False, num_retry: int = 0) -> None:
        self.transaction()
        self.write_log.append(f"unicast {joint}.{register}={value}")
        if register == "Torque_Limit":
            self.torque_limits[joint] = int(value)
        elif register == "Torque_Enable":
            self.torque[joint] = int(value)
            if int(value) == 0:
                self.moving[joint] = 0
        elif register == "Goal_Position":
            self.goals[joint] = int(value)
            for energized_joint in self.goal_write_energizes:
                self.torque[energized_joint] = 1
            if (
                joint == "gripper"
                and self.foam_rebound_below_raw is not None
                and self.raw[joint] <= self.foam_rebound_below_raw
                and int(value) >= self.raw[joint]
                and not self._rebound_triggered
            ):
                self._rebound_triggered = True
                self.raw[joint] += self.foam_rebound_counts

    def sync_write(self, register: str, values: Any, normalize: bool = True, num_retry: int = 0) -> None:
        self.transaction()
        if register == "Torque_Enable":
            val = int(values) if not isinstance(values, dict) else None
            self.write_log.append(f"write Torque_Enable={val}")
            for j in ROBOT_JOINTS:
                self.torque[j] = int(values[j] if isinstance(values, dict) else values)
                if self.torque[j] == 0:
                    self.moving[j] = 0
            return
        if register == "Lock":
            self.write_log.append("write Lock")
            for j in ROBOT_JOINTS:
                self.lock[j] = int(values[j] if isinstance(values, dict) else values)
            return
        if register == "Goal_Position":
            self.write_log.append("goal")
            was_all_off = all(v == 0 for v in self.torque.values())
            if was_all_off:
                for j in self.goal_write_energizes:
                    self.torque[j] = 1
            for j, val in values.items():
                raw_val = (
                    self._unnormalize({SAMPLE_CAL[j]["id"]: float(val)})[SAMPLE_CAL[j]["id"]]
                    if normalize
                    else int(val)
                )
                self.goals[j] = raw_val
                if self.torque[j] != 1:
                    continue
                if (
                    self.in_align
                    and j == "gripper"
                    and self.foam_rebound_below_raw is not None
                    and self.raw[j] <= self.foam_rebound_below_raw
                    and raw_val >= self.raw[j]
                    and not self._rebound_triggered
                ):
                    self._rebound_triggered = True
                    self.raw[j] += self.foam_rebound_counts
                    continue
                brk = self.breakaway.get(j, 0)
                arr = self.arrest.get(j, 0)
                err = raw_val - self.raw[j]
                if brk == 0:
                    self.raw[j] = raw_val
                else:
                    mv = self.moving[j]
                    if mv == 0:
                        if err >= brk:
                            mv = 1
                        elif err <= -brk:
                            mv = -1
                    else:
                        if mv == 1 and err <= arr:
                            mv = 0
                        elif mv == -1 and err >= -arr:
                            mv = 0
                        elif mv == 1 and err <= -brk:
                            mv = -1
                        elif mv == -1 and err >= brk:
                            mv = 1
                    self.moving[j] = mv
                    if mv == 1:
                        self.raw[j] = max(self.raw[j], raw_val - arr)
                    elif mv == -1:
                        self.raw[j] = min(self.raw[j], raw_val + arr)


def _run_sim_scenarios() -> dict[str, Any]:
    preflight = json.loads((ASTRA_DIR / "preflight.json").read_text(encoding="utf-8"))
    pose = tuple(preflight["passive_1"]["raw"])
    goals = tuple(preflight["passive_1"]["retained_goal_raw"])
    assert pose == (2080, 992, 3029, 984, 1220, 2051)
    assert goals == (2081, 991, 3030, 979, 1214, 2043)

    # Stick-slip constants fitted directly to stage1/stage2 physical telemetry
    stick_brk = {"shoulder_pan": 2, "shoulder_lift": 2, "elbow_flex": 2, "wrist_flex": 6, "wrist_roll": 7, "gripper": 8}
    stick_arr = {"shoulder_pan": 1, "shoulder_lift": 1, "elbow_flex": 1, "wrist_flex": 4, "wrist_roll": 5, "gripper": 5}
    park_cmd_deg = raw_to_units(SAMPLE_CAL, list(goals)).tolist()
    park_open_4pct_deg = park_cmd_deg[:5] + [4.0]
    unfold_deg = [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0]

    def _make_opts(bus: _StickSlipBus, now_s: list[float], mp: Any):
        def _clock() -> float:
            return now_s[0]

        def _sleep(dt: float) -> None:
            now_s[0] += max(0.0, dt)

        bus.transaction = lambda: _sleep(0.002)
        mp.setattr(fcntl, "ioctl", lambda *a, **k: 0)
        mp.setattr(bench, "_ensure_camera_helper_env", lambda: None)
        mp.setattr(closed, "ensure_live_camera_helper_env", lambda: None)

        def _gw_factory() -> SO101PhysicalGateway:
            return SO101PhysicalGateway(
                GatewayIdentity("digital", "memory://sim-so101", "digital", PROFILE),
                device_factory=lambda _id: (DigitalLeader(), _FakeFollower(bus)),
                configure_devices=False,
                require_initial_follower_torque_off=True,
                exclusive_bus=True,
                verify_arm_goal_readback=True,
                clock=_clock,
                sleep=_sleep,
            )

        def _passive(_port: str) -> dict[str, Any]:
            return {
                "proof_class": "physical_read_only",
                "raw": [bus.raw[j] for j in ROBOT_JOINTS],
                "retained_goal_raw": [bus.goals[j] for j in ROBOT_JOINTS],
                "torque": [bus.torque[j] for j in ROBOT_JOINTS],
                "all_six_torque_off": all(bus.torque[j] == 0 for j in ROBOT_JOINTS),
            }

        return _clock, _sleep, dict(
            endpoint_fn=lambda: ("memory://sim-so101", PROFILE),
            passive_fn=_passive,
            gateway_factory=_gw_factory,
            capture_factory=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Inert camera")),
            exclusive_ctx=nullcontext,
            calibration=SAMPLE_CAL,
            record_cameras=False,
        )

    results: dict[str, Any] = {}

    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as td:
        tdir = Path(td)

        # --- Scenario 1: Shortest defensible path end-to-end (ID6 align -> strict 6-axis motion -> strict LiveSession) ---
        for mode_name, energizes in (("id6_auto_enable", ("gripper",)), ("id6_stays_off", ())):
            bus = _StickSlipBus(list(pose), list(goals), breakaway=stick_brk, arrest=stick_arr, goal_write_energizes=energizes)
            now_s = [1000.0]
            _clock, _sleep, opts = _make_opts(bus, now_s, mp)
            clk_obj = type("Clk", (), {"__call__": lambda self: now_s[0], "sleep": lambda self, dt: _sleep(dt)})()

            # Step 1: Single-axis ID 6 recovery (zero writes to IDs 1..5!)
            id6_res = run_id6_single_axis_goal_align_prototype(
                bus, clk_obj, expected_pose=pose, expected_retained=goals,
            )
            assert id6_res["passed"], id6_res["errors"]
            assert id6_res["peer_writes_sent"] == 0
            assert id6_res["final_state"]["raw_minus_retained"] == [-1, 1, -1, 5, 6, 0]

            # Step 2: First supervised 6-axis motion under STRICT DEFAULT sync_stale_goals=False!
            bus.goal_write_energizes = ROBOT_JOINTS
            bus.reset_log()
            # Slow final creep reproducing stage2_live stick-slip (+8ct on gripper, +6ct on wrist_roll)
            wps = [
                Waypoint("unfold", unfold_deg, duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0),
                Waypoint("approach_park", park_cmd_deg[:5] + [3.0], duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0),
                Waypoint("park_3030", park_cmd_deg, duration_s=3.0, hold_s=0.40, max_speed_deg_s=60.0),
            ]
            r_first = execute_plan(wps, out_dir=tdir / f"{mode_name}_first_motion", use_sysid_v2=False, **opts)
            assert r_first["passed"], r_first["errors"]
            assert r_first["registration"]["retained_goal_reused"] is True
            assert r_first["registration"]["goal_synchronized_to_measured"] is False
            first_en = bus.write_log.index("write Torque_Enable=1")
            assert "goal" not in bus.write_log[:first_en]
            assert r_first["park_goal_alignment"]["attempted"] is True
            assert r_first["park_goal_alignment"]["verified"] is True
            assert r_first["park_goal_alignment"]["residual_counts_after"] == [0] * 6

            # Step 3: Chained closed-loop LiveSession under STRICT DEFAULT sync_stale_goals=False!
            bus.reset_log()
            with closed.LiveSession(tdir / f"{mode_name}_cycle2_closed_loop", use_sysid_v2=False, **opts) as sess:
                sess.expected_park = tuple(park_cmd_deg)
                sess.move_to("unfold", unfold_deg, duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0)
                sess.move_to("park_rest", park_cmd_deg, duration_s=2.0, hold_s=0.40, max_speed_deg_s=60.0)
                sess.align_park_hold(park_cmd_deg, hold_s=PARK_ALIGN_HOLD_S)
            r_c2 = sess.receipt
            assert r_c2["passed"], r_c2["errors"]
            assert r_c2["registration"]["retained_goal_reused"] is True
            assert r_c2["park_hold"]["verified"] is True
            assert r_c2["after_passive"]["raw"] == r_c2["after_passive"]["retained_goal_raw"]

            results[f"nominal_{mode_name}"] = {
                "id6_recovery": {
                    "passed": id6_res["passed"],
                    "peer_writes_sent": id6_res["peer_writes_sent"],
                    "id6_goal_writes": id6_res["id6_goal_writes"],
                    "after_goal_write": id6_res["after_goal_write"],
                    "final_raw_minus_retained": id6_res["final_state"]["raw_minus_retained"],
                    "all_off_verified": id6_res["all_off_verified"],
                    "cap_restored": id6_res["cap_restored"],
                },
                "first_6axis_motion_strict_default": {
                    "passed": r_first["passed"],
                    "startup_policy": r_first["startup_policy"]["policy"],
                    "retained_goal_reused": r_first["registration"]["retained_goal_reused"],
                    "pre_enable_goal_writes": bus.write_log[:first_en].count("goal"),
                    "park_align_before_counts": r_first["park_goal_alignment"]["residual_counts_before"],
                    "park_align_after_counts": r_first["park_goal_alignment"]["residual_counts_after"],
                    "after_raw_minus_retained": [
                        a - b for a, b in zip(r_first["after_passive"]["raw"], r_first["after_passive"]["retained_goal_raw"])
                    ],
                },
                "cycle2_closed_loop_strict_default": {
                    "passed": r_c2["passed"],
                    "retained_goal_reused": r_c2["registration"]["retained_goal_reused"],
                    "park_hold_verified": r_c2["park_hold"]["verified"],
                    "after_raw_minus_retained": [
                        a - b for a, b in zip(r_c2["after_passive"]["raw"], r_c2["after_passive"]["retained_goal_raw"])
                    ],
                },
            }

        # --- Realistic Failure Case 1A: Elastic foam rebound (+10 ct) during ID 6 alignment ---
        bus_foam = _StickSlipBus(
            list(pose), list(goals), breakaway=stick_brk, arrest=stick_arr,
            goal_write_energizes=("gripper",), foam_rebound_below_raw=2055, foam_rebound_counts=10,
        )
        now_f = [2000.0]
        _clock, _sleep, _opts_f = _make_opts(bus_foam, now_f, mp)
        clk_f = type("Clk", (), {"__call__": lambda self: now_f[0], "sleep": lambda self, dt: _sleep(dt)})()
        res_foam_id6 = run_id6_single_axis_goal_align_prototype(
            bus_foam, clk_f, expected_pose=pose, expected_retained=goals,
        )
        assert res_foam_id6["passed"] is False
        assert res_foam_id6["all_off_verified"] is True
        assert any("corridor" in e or "drifted" in e for e in res_foam_id6["errors"])
        results["failure_elastic_foam_rebound_id6"] = {
            "passed": res_foam_id6["passed"],
            "errors": res_foam_id6["errors"],
            "all_off_verified": res_foam_id6["all_off_verified"],
            "cap_restored": res_foam_id6["cap_restored"],
            "final_state": res_foam_id6["final_state"],
        }

        # --- Realistic Failure Case 1B: Elastic foam rebound (+10 ct) during 6-axis park alignment + 4% open mitigation ---
        bus_foam6 = _StickSlipBus(
            list(pose), list(pose), breakaway=stick_brk, arrest=stick_arr,
            foam_rebound_below_raw=2055, foam_rebound_counts=10,
        )
        now_f6 = [2100.0]
        _clock, _sleep, opts_f6 = _make_opts(bus_foam6, now_f6, mp)
        orig_plan = bench.plan_terminal_goal_alignment

        def _flag_align(*a: Any, **k: Any) -> dict[str, Any]:
            d = orig_plan(*a, **k)
            if d["eligible"]:
                bus_foam6.in_align = True
            return d

        mp.setattr(bench, "plan_terminal_goal_alignment", _flag_align)
        r_foam6 = execute_plan(
            [
                Waypoint("unfold", unfold_deg, duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0),
                Waypoint("park_3030", park_cmd_deg, duration_s=2.0, hold_s=0.40, max_speed_deg_s=60.0),
            ],
            out_dir=tdir / "foam_rebound_park",
            use_sysid_v2=False,
            **opts_f6,
        )
        assert r_foam6["passed"] is False
        assert any("Joint drifted during terminal park goal alignment" in e for e in r_foam6["errors"])
        assert r_foam6["after_passive"]["all_six_torque_off"] is True

        # Now prove the setup mitigation: parking empty jaws at 4.0% (2082 > 2055 foam threshold) passes cleanly!
        bus_mit = _StickSlipBus(
            list(pose), list(pose), breakaway=stick_brk, arrest=stick_arr,
            foam_rebound_below_raw=2055, foam_rebound_counts=10,
        )
        now_m = [2200.0]
        _clock, _sleep, opts_m = _make_opts(bus_mit, now_m, mp)
        mp.setattr(bench, "plan_terminal_goal_alignment", orig_plan)
        r_mit = execute_plan(
            [
                Waypoint("unfold", unfold_deg, duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0),
                Waypoint("park_3030", park_open_4pct_deg, duration_s=2.0, hold_s=0.40, max_speed_deg_s=60.0),
            ],
            out_dir=tdir / "foam_mitigated_4pct",
            use_sysid_v2=False,
            **opts_m,
        )
        assert r_mit["passed"], r_mit["errors"]
        assert r_mit["after_passive"]["raw"] == r_mit["after_passive"]["retained_goal_raw"]
        results["failure_elastic_foam_rebound_park_and_4pct_mitigation"] = {
            "rebound_at_1_36pct_caught": {
                "passed": r_foam6["passed"],
                "errors": r_foam6["errors"][:2],
                "all_six_torque_off": r_foam6["after_passive"]["all_six_torque_off"],
            },
            "mitigated_at_4_0pct_empty_jaw_park": {
                "passed": r_mit["passed"],
                "after_gripper_raw": r_mit["after_passive"]["raw"][5],
                "after_raw_minus_retained": [
                    a - b for a, b in zip(r_mit["after_passive"]["raw"], r_mit["after_passive"]["retained_goal_raw"])
                ],
            },
        }

        # --- Realistic Failure Case 2: Unexpected peer torque bit (elbow_flex=1) during ID 6 write ---
        bus_peer = _StickSlipBus(
            list(pose), list(goals), breakaway=stick_brk, arrest=stick_arr,
            goal_write_energizes=("elbow_flex", "gripper"),
        )
        now_p = [2300.0]
        _clock, _sleep, _opts_p = _make_opts(bus_peer, now_p, mp)
        clk_p = type("Clk", (), {"__call__": lambda self: now_p[0], "sleep": lambda self, dt: _sleep(dt)})()
        res_peer = run_id6_single_axis_goal_align_prototype(
            bus_peer, clk_p, expected_pose=pose, expected_retained=goals,
        )
        assert res_peer["passed"] is False
        assert res_peer["emergency_all_off_sent"] is True
        assert res_peer["all_off_verified"] is True
        results["failure_unexpected_peer_engagement"] = {
            "passed": res_peer["passed"],
            "errors": res_peer["errors"],
            "emergency_all_off_sent": res_peer["emergency_all_off_sent"],
            "all_off_verified": res_peer["all_off_verified"],
        }

        # --- Realistic Failure Case 3: Lost serial reply after ID 6 Goal_Position write ---
        bus_lost = _StickSlipBus(
            list(pose), list(goals), breakaway=stick_brk, arrest=stick_arr, goal_write_energizes=("gripper",),
        )
        now_l = [2400.0]
        _clock, _sleep, _opts_l = _make_opts(bus_lost, now_l, mp)
        clk_l = type("Clk", (), {"__call__": lambda self: now_l[0], "sleep": lambda self, dt: _sleep(dt)})()
        orig_w = bus_lost.write

        def _drop_reply(reg: str, j: str, val: int, **kw: Any) -> None:
            orig_w(reg, j, val, **kw)
            if reg == "Goal_Position":
                raise ConnectionError("Lost reply after ID 6 Goal_Position write")

        bus_lost.write = _drop_reply  # type: ignore[method-assign]
        res_lost = run_id6_single_axis_goal_align_prototype(
            bus_lost, clk_l, expected_pose=pose, expected_retained=goals,
        )
        assert res_lost["passed"] is False
        assert res_lost["all_off_verified"] is True
        assert res_lost["emergency_all_off_sent"] is True
        results["failure_lost_reply_on_id6_write"] = {
            "passed": res_lost["passed"],
            "errors": res_lost["errors"],
            "emergency_all_off_sent": res_lost["emergency_all_off_sent"],
            "all_off_verified": res_lost["all_off_verified"],
        }

        # --- Realistic Failure Case 4: Stale observation (250 ms) & wire allowlist rejection of peer write ---
        bus_st = _StickSlipBus(list(pose), list(goals), breakaway=stick_brk, arrest=stick_arr)
        now_st = [2500.0]
        _clock, _sleep, _opts_st = _make_opts(bus_st, now_st, mp)
        clk_st = type("Clk", (), {"__call__": lambda self: now_st[0], "sleep": lambda self, dt: _sleep(dt)})()
        res_stale = run_id6_single_axis_goal_align_prototype(
            bus_st, clk_st, expected_pose=pose, expected_retained=goals,
            on_before_write=lambda: _sleep(0.250),
        )
        assert res_stale["passed"] is False and res_stale["id6_goal_writes"] == 0 and res_stale["all_off_verified"] is True

        bus_wl = _StickSlipBus(list(pose), list(goals), breakaway=stick_brk, arrest=stick_arr)
        now_wl = [2600.0]
        _clock, _sleep, _opts_wl = _make_opts(bus_wl, now_wl, mp)
        clk_wl = type("Clk", (), {"__call__": lambda self: now_wl[0], "sleep": lambda self, dt: _sleep(dt)})()
        res_wl = run_id6_single_axis_goal_align_prototype(
            bus_wl, clk_wl, expected_pose=pose, expected_retained=goals, inject_bad_peer_frame=True,
        )
        assert res_wl["passed"] is False and len(res_wl["rejected_frames"]) == 1 and res_wl["id6_goal_writes"] == 0
        results["failure_stale_and_wire_allowlist"] = {
            "stale_250ms": {"passed": res_stale["passed"], "id6_goal_writes": res_stale["id6_goal_writes"], "errors": res_stale["errors"]},
            "peer_write_blocked": {"passed": res_wl["passed"], "rejected_frames": len(res_wl["rejected_frames"]), "errors": res_wl["errors"]},
        }

        # --- Realistic Failure Case 5: wrist_roll +1 count tick (1220 -> 1221, +7 ct) & 6-axis recovery comparison ---
        shifted_pose = list(pose)
        shifted_pose[4] += 1  # 1221 vs 1214 = +7 counts (> 6)
        post_id6_goals = list(goals[:5]) + [pose[5]]
        pol_tick = evaluate_runner_startup(
            {"raw": shifted_pose, "retained_goal_raw": post_id6_goals, "torque": [0]*6, "all_six_torque_off": True},
            sync_stale_goals=False,
        )
        assert pol_tick["admitted"] is False and "wrist_roll differs from its retained goal by 7 counts" in pol_tick["refusal"]

        # Compare fallback 6-axis sync_stale_goals=True on the exact 22:45 snapshot (nominal vs mixed mask [1,1,0,0,0,0])
        gw_ok, sbus_ok, _f_ok, _c_ok = servo_fixture(mp, pose, goals)
        sbus_ok.goal_write_energizes = ROBOT_JOINTS
        reg_6ax = gw_ok.arm_digital_leader(
            route=bench.SyncRoute(PROFILE), expected_start_raw=pose, preview_retained_raw=goals,
            sync_stale_goals_to_measured=True,
        )
        gw_ok.close()
        assert reg_6ax["goal_synchronized_to_measured"] is True and fx.all_off(sbus_ok)

        gw_mix, sbus_mix, _f_mix, _c_mix = servo_fixture(mp, pose, goals)
        sbus_mix.goal_write_energizes = ("shoulder_pan", "shoulder_lift")
        mix_err = None
        try:
            gw_mix.arm_digital_leader(
                route=bench.SyncRoute(PROFILE), expected_start_raw=pose, preview_retained_raw=goals,
                sync_stale_goals_to_measured=True,
            )
        except PhysicalGatewayError as exc:
            mix_err = str(exc)
        finally:
            gw_mix.close()
        assert mix_err and "Partial torque engagement" in mix_err
        assert "write Torque_Enable=1" not in sbus_mix.log and fx.all_off(sbus_mix)

        results["wrist_roll_razor_edge_and_6axis_fallback"] = {
            "wrist_roll_plus_1_count_refusal": pol_tick["refusal"],
            "fallback_6axis_uniform_all_on": {
                "goal_synchronized_to_measured": reg_6ax["goal_synchronized_to_measured"],
                "settle_samples": len(reg_6ax["loaded_settle"]),
                "all_off_after_close": fx.all_off(sbus_ok),
            },
            "fallback_6axis_mixed_mask_aborted": {
                "error": mix_err,
                "explicit_enables_sent": sbus_mix.log.count("write Torque_Enable=1"),
                "all_off_after_abort": fx.all_off(sbus_mix),
            },
        }

    return {
        "proof_class": "simulated_gateway_and_offline_replay",
        "hardware_authority": False,
        "serial_open_blocked": True,
        "captured_state_source": "neon-astra-buWJQcu3/preflight.json",
        "captured_pose": list(pose),
        "captured_retained_goals": list(goals),
        "scenarios": results,
    }


def main() -> None:
    out = _run_sim_scenarios()
    out_path = OUT_DIR / "recovery_prototype_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", out_path)
    for k, v in out["scenarios"].items():
        print(f"  PASS scenario: {k}")


if __name__ == "__main__":
    main()
