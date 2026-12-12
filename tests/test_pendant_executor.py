"""Deterministic safety & HTTP tests for Stage 2 Pendant physical execution.

All tests use fake gateways, fake clocks, and temporary receipt directories;
no physical serial port, servo bus, or camera is ever opened.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sim2claw.pendant_executor import (
    PENDANT_EXECUTE_SCHEMA,
    PENDANT_RECEIPT_SCHEMA,
    PendantExecutorError,
    PendantPhysicalExecutor,
    compute_plan_sha256,
)
from sim2claw.pendant_studio import PendantKinematicsService, _sim_rad_to_physical_units
from sim2claw.studio_server import StudioServer
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute


@dataclass
class _FakeIdentity:
    follower_calibration_sha256: str = RECALIBRATED_FOLLOWER_PROFILE


class _FakeLeader:
    def __init__(self) -> None:
        self.targets: list[np.ndarray] = []

    def set_target(self, target: np.ndarray) -> None:
        self.targets.append(np.asarray(target, dtype=np.float64).copy())


class _FakeGateway:
    def __init__(
        self,
        start_phys: np.ndarray,
        *,
        release_all_off: bool = True,
        on_sample: Any = None,
    ) -> None:
        self.identity = _FakeIdentity()
        self.leader = _FakeLeader()
        self.connected = False
        self.start_phys = np.asarray(start_phys, dtype=np.float64).copy()
        self.current_phys = self.start_phys.copy()
        limits_rad = SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits
        self.lower_limits = np.rad2deg(limits_rad[:, 0])
        self.upper_limits = np.rad2deg(limits_rad[:, 1])
        self.lower_limits[5] = 0.0
        self.upper_limits[5] = 100.0
        self.release_all_off = release_all_off
        self.on_sample = on_sample
        self.arm_calls = 0
        self.sample_calls = 0
        self.release_calls = 0
        self.close_calls = 0

    def arm_digital_leader(self, *, route: Any, reuse_nearby_retained_goal: bool = True) -> dict[str, Any]:
        del route, reuse_nearby_retained_goal
        self.arm_calls += 1
        self.connected = True
        return {
            "digital_leader_seed_degrees": self.start_phys.tolist(),
            "loaded_settle": [{"position": self.start_phys.tolist()}],
        }

    def sample(self, elapsed_s: float) -> dict[str, Any]:
        self.sample_calls += 1
        if self.leader.targets:
            # Smoothly track latest commanded target with slight realistic lag
            cmd = self.leader.targets[-1]
            self.current_phys = self.current_phys + 0.85 * (cmd - self.current_phys)
        if self.on_sample is not None:
            self.on_sample(self.sample_calls, elapsed_s, self.current_phys.copy())
        return {
            "elapsed_s": elapsed_s,
            "follower_actual_position_degrees": self.current_phys.tolist(),
        }

    def release_with_trace(self) -> dict[str, Any]:
        self.release_calls += 1
        self.connected = False
        return {
            "errors": [] if self.release_all_off else ["servo_3_torque_bit_stuck"],
            "all_off_sampled": self.release_all_off,
        }

    def close(self) -> None:
        self.close_calls += 1
        self.connected = False


class _FakeFeedforward:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.step_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def step(
        self,
        q_des_traj: np.ndarray,
        idx: int,
        dt_s: float,
        q_meas_deg: np.ndarray,
        *,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
    ) -> np.ndarray:
        del dt_s, q_meas_deg
        self.step_calls += 1
        return np.clip(q_des_traj[idx], lower_limits, upper_limits)


def _wait_terminal(executor: PendantPhysicalExecutor, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snap = executor.snapshot()
        if snap["state"] in {"completed", "stopped", "aborted", "error"} and not executor.is_active():
            return snap
        time.sleep(0.01)
    raise AssertionError(f"Executor did not terminate in time: {executor.snapshot()}")


def _home_and_c2_plan() -> tuple[list[float], list[float], np.ndarray, str]:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    home_rad = boot["home"]["joints_rad"]
    c2 = boot["workcell"]["board_squares"]["c2"]
    plan = svc.plan_trajectory(
        start_joints_rad=home_rad,
        target_tcp_xyz_m=[c2[0], c2[1], c2[2] + 0.075],
        approach_mode="downward",
    )
    assert plan["ok"] is True
    home_phys = _sim_rad_to_physical_units(
        np.asarray(home_rad, dtype=np.float64),
        SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits[-1],
    )
    return home_rad, plan["target"]["joints_rad"], home_phys, plan["plan_sha256"]


def test_executor_refuses_unconfirmed_gates_and_mismatched_plan_digest(tmp_path: Path) -> None:
    home_rad, target_rad, _home_phys, plan_sha = _home_and_c2_plan()
    executor = PendantPhysicalExecutor(
        tmp_path,
        exclusive_lock_factory=contextlib.nullcontext,
    )

    with pytest.raises(PendantExecutorError, match="workcell is clear"):
        executor.start_move(
            {
                "workcell_clear_confirmed": False,
                "supply_cutoff_ready": True,
                "preview_start_joints_rad": home_rad,
                "target_joints_rad": target_rad,
                "plan_sha256": plan_sha,
            }
        )

    with pytest.raises(PendantExecutorError, match="supply cutoff"):
        executor.start_move(
            {
                "workcell_clear_confirmed": True,
                "supply_cutoff_ready": False,
                "preview_start_joints_rad": home_rad,
                "target_joints_rad": target_rad,
                "plan_sha256": plan_sha,
            }
        )

    with pytest.raises(PendantExecutorError, match="plan_sha256"):
        executor.start_move(
            {
                "workcell_clear_confirmed": True,
                "supply_cutoff_ready": True,
                "preview_start_joints_rad": home_rad,
                "target_joints_rad": target_rad,
                "plan_sha256": "0" * 64,
            }
        )


def test_executor_completes_move_with_feedforward_heartbeat_and_verified_release(
    tmp_path: Path,
) -> None:
    home_rad, target_rad, home_phys, plan_sha = _home_and_c2_plan()
    now = [0.0]
    hook_calls: list[str] = []
    live_obs_seen: list[dict[str, Any]] = []
    ff = _FakeFeedforward()
    gw_holder: list[_FakeGateway] = []

    executor: PendantPhysicalExecutor | None = None

    def fake_sleep(dt: float) -> None:
        now[0] += dt
        assert executor is not None
        if executor.session_id:
            executor.heartbeat(executor.session_id)

    def on_sample(_step: int, _elapsed: float, _pos: np.ndarray) -> None:
        assert executor is not None
        obs = executor.live_arm_observation()
        if obs is not None:
            live_obs_seen.append(obs[0])

    def make_gw() -> _FakeGateway:
        gw = _FakeGateway(home_phys, on_sample=on_sample)
        gw_holder.append(gw)
        return gw

    executor = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=make_gw,
        feedforward_factory=lambda: (ff, "fixture/sysid_v2.json"),
        exclusive_lock_factory=contextlib.nullcontext,
        before_arm_hook=lambda: hook_calls.append("released_serial_gateway"),
        clock=lambda: now[0],
        sleep=fake_sleep,
    )

    started = executor.start_move(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "preview_start_joints_rad": home_rad,
            "target_joints_rad": target_rad,
            "plan_sha256": plan_sha,
            "speed_percent": 100,
            "use_feedforward": True,
        }
    )
    assert started["schema_version"] == PENDANT_EXECUTE_SCHEMA
    assert started["session_id"] is not None

    final = _wait_terminal(executor)
    assert final["state"] == "completed"
    assert final["stop_reason"] == "target_reached"
    assert final["release_verified"] is True
    assert final["feedforward_active"] is True
    assert final["progress"] == 1.0
    assert hook_calls == ["released_serial_gateway"]
    assert len(gw_holder) == 1
    assert gw_holder[0].arm_calls == 1
    assert gw_holder[0].sample_calls > 10
    assert gw_holder[0].release_calls == 1
    assert ff.reset_calls == 1
    assert ff.step_calls == gw_holder[0].sample_calls
    assert len(live_obs_seen) > 0
    assert final["receipt_path"] is not None
    receipt_file = tmp_path / final["receipt_path"]
    assert receipt_file.is_file()
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == PENDANT_RECEIPT_SCHEMA
    assert receipt["release_verified"] is True


def test_executor_aborts_on_deadman_heartbeat_timeout_and_releases_torque(
    tmp_path: Path,
) -> None:
    home_rad, target_rad, home_phys, plan_sha = _home_and_c2_plan()
    now = [0.0]
    gw_holder: list[_FakeGateway] = []

    def fake_sleep(dt: float) -> None:
        # Advance clock WITHOUT calling heartbeat -> triggers deadman timeout!
        now[0] += dt

    def make_gw() -> _FakeGateway:
        gw = _FakeGateway(home_phys)
        gw_holder.append(gw)
        return gw

    executor = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=make_gw,
        feedforward_factory=lambda: (None, None),
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now[0],
        sleep=fake_sleep,
        deadman_timeout_s=0.15,
    )

    executor.start_move(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "preview_start_joints_rad": home_rad,
            "target_joints_rad": target_rad,
            "plan_sha256": plan_sha,
            "speed_percent": 50,
            "use_feedforward": False,
        }
    )

    final = _wait_terminal(executor)
    assert final["state"] == "aborted"
    assert final["stop_reason"] == "deadman_heartbeat_timeout"
    assert final["release_verified"] is True
    assert gw_holder[0].release_calls == 1
    assert final["progress"] < 1.0


def test_executor_halts_immediately_on_estop_and_rejects_start_drift(
    tmp_path: Path,
) -> None:
    home_rad, target_rad, home_phys, plan_sha = _home_and_c2_plan()
    now = [0.0]
    gw_holder: list[_FakeGateway] = []
    executor_ref: list[PendantPhysicalExecutor] = []

    def on_sample(step: int, _elapsed: float, _pos: np.ndarray) -> None:
        if step == 3:
            executor_ref[0].emergency_stop()

    def fake_sleep(dt: float) -> None:
        now[0] += dt
        ex = executor_ref[0]
        if ex.session_id:
            ex.heartbeat(ex.session_id)

    executor = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw_holder.append(_FakeGateway(home_phys, on_sample=on_sample)) or gw_holder[-1],
        feedforward_factory=lambda: (None, None),
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now[0],
        sleep=fake_sleep,
    )
    executor_ref.append(executor)

    executor.start_move(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "preview_start_joints_rad": home_rad,
            "target_joints_rad": target_rad,
            "plan_sha256": plan_sha,
        }
    )
    final = _wait_terminal(executor)
    assert final["state"] == "aborted"
    assert final["stop_reason"] == "operator_estop"
    assert final["release_verified"] is True
    assert gw_holder[-1].sample_calls == 3
    assert gw_holder[-1].release_calls == 1

    # Now test real-start drift refusal (hardware is 15 deg away from previewed pose)
    drifted_start = home_phys.copy()
    drifted_start[0] += 15.0
    gw_drift = _FakeGateway(drifted_start)
    drift_exec = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw_drift,
        feedforward_factory=lambda: (None, None),
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: 0.0,
        sleep=lambda _dt: None,
    )
    drift_exec.start_move(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "preview_start_joints_rad": home_rad,
            "target_joints_rad": target_rad,
            "plan_sha256": plan_sha,
        }
    )
    drift_final = _wait_terminal(drift_exec)
    assert drift_final["state"] == "error"
    assert "differs from preview" in (drift_final["error"] or "")
    assert drift_final["release_verified"] is True
    assert gw_drift.sample_calls == 0
    assert gw_drift.release_calls == 1


def test_executor_surfaces_failed_torque_release_and_sync_route_blocks_motion(
    tmp_path: Path,
) -> None:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    home_rad = boot["home"]["joints_rad"]
    home_phys = _sim_rad_to_physical_units(
        np.asarray(home_rad, dtype=np.float64),
        SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits[-1],
    )
    # Construct a target colliding with tabletop (SyncRoute must block BEFORE any step!)
    c2 = boot["workcell"]["board_squares"]["c2"]
    bad_ik = svc.solve_ik(
        current_joints_rad=home_rad,
        target_tcp_xyz_m=[c2[0], c2[1], boot["workcell"]["table_top_z_m"] - 0.05],
        approach_mode="downward",
    )
    bad_target_rad = bad_ik["joints_rad"]
    bad_target_phys = _sim_rad_to_physical_units(
        np.asarray(bad_target_rad, dtype=np.float64),
        SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits[-1],
    )
    bad_sha = compute_plan_sha256(RECALIBRATED_FOLLOWER_PROFILE, home_phys, bad_target_phys)

    gw_bad = _FakeGateway(home_phys)
    ex_bad = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw_bad,
        feedforward_factory=lambda: (None, None),
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: 0.0,
        sleep=lambda _dt: None,
    )
    ex_bad.start_move(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "preview_start_joints_rad": home_rad,
            "target_joints_rad": bad_target_rad,
            "plan_sha256": bad_sha,
        }
    )
    bad_final = _wait_terminal(ex_bad)
    assert bad_final["state"] == "error"
    assert gw_bad.sample_calls == 0
    assert gw_bad.release_calls == 1
    assert bad_final["release_verified"] is True

    # Verify failed release_with_trace is surfaced as error + release_verified=False
    home_rad2, target_rad2, home_phys2, plan_sha2 = _home_and_c2_plan()
    now2 = [0.0]
    gw_stuck = _FakeGateway(home_phys2, release_all_off=False)
    ex_stuck_ref: list[PendantPhysicalExecutor] = []

    def fake_sleep2(dt: float) -> None:
        now2[0] += dt
        if ex_stuck_ref and ex_stuck_ref[0].session_id:
            ex_stuck_ref[0].heartbeat(ex_stuck_ref[0].session_id)

    ex_stuck = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw_stuck,
        feedforward_factory=lambda: (None, None),
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now2[0],
        sleep=fake_sleep2,
    )
    ex_stuck_ref.append(ex_stuck)
    ex_stuck.start_move(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "preview_start_joints_rad": home_rad2,
            "target_joints_rad": target_rad2,
            "plan_sha256": plan_sha2,
        }
    )
    stuck_final = _wait_terminal(ex_stuck)
    assert stuck_final["state"] == "error"
    assert stuck_final["release_verified"] is False
    assert "torque release could not be verified" in (stuck_final["error"] or "").lower()


def test_studio_server_closes_physical_pendant_by_default_and_gates_opt_in(
    tmp_path: Path,
) -> None:
    # Cannot combine --read-only with --enable-physical-pendant
    with pytest.raises(ValueError, match="loopback"):
        StudioServer(
            ("127.0.0.1", 0),
            repo_root=tmp_path,
            read_only=True,
            enable_physical_pendant=True,
        )

    # Default server keeps physical execution closed
    srv_closed = StudioServer(("127.0.0.1", 0), repo_root=tmp_path)
    t_closed = threading.Thread(target=srv_closed.serve_forever, daemon=True)
    t_closed.start()
    try:
        base = f"http://127.0.0.1:{srv_closed.server_address[1]}"
        with urllib.request.urlopen(f"{base}/api/pendant/execute/status") as resp:
            status = json.loads(resp.read().decode("utf-8"))
        assert status["enabled"] is False
        assert status["physical_authority"] is False
        assert status["state"] == "disabled"

        req = urllib.request.Request(
            f"{base}/api/pendant/execute/start",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req)
        assert exc_info.value.code == 403
    finally:
        srv_closed.shutdown()
        srv_closed.server_close()

    # Opt-in loopback server exposes status, validates gates (400), and accepts E-STOP (200)
    srv_open = StudioServer(
        ("127.0.0.1", 0),
        repo_root=tmp_path,
        enable_physical_pendant=True,
    )
    t_open = threading.Thread(target=srv_open.serve_forever, daemon=True)
    t_open.start()
    try:
        base = f"http://127.0.0.1:{srv_open.server_address[1]}"
        with urllib.request.urlopen(f"{base}/api/pendant/execute/status") as resp:
            status = json.loads(resp.read().decode("utf-8"))
        assert status["enabled"] is True
        assert status["state"] == "idle"

        req = urllib.request.Request(
            f"{base}/api/pendant/execute/start",
            data=json.dumps({"workcell_clear_confirmed": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req)
        assert exc_info.value.code == 400

        estop_req = urllib.request.Request(f"{base}/api/pendant/execute/estop", method="POST")
        with urllib.request.urlopen(estop_req) as resp:
            estop = json.loads(resp.read().decode("utf-8"))
        assert estop["ok"] is True
        assert estop["execute"]["enabled"] is True

        # Drag endpoints also reject missing gates (400) on opt-in server
        drag_req = urllib.request.Request(
            f"{base}/api/pendant/execute/drag/start",
            data=json.dumps({"workcell_clear_confirmed": True, "supply_cutoff_ready": True, "live_drag_armed": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(drag_req)
        assert exc_info.value.code == 400
    finally:
        srv_open.shutdown()
        srv_open.server_close()


def test_live_drag_refuses_missing_gates_unarmed_and_stale_measured_sample(
    tmp_path: Path,
) -> None:
    home_rad, _target_rad, _home_phys, _plan_sha = _home_and_c2_plan()
    executor = PendantPhysicalExecutor(
        tmp_path,
        exclusive_lock_factory=contextlib.nullcontext,
    )

    with pytest.raises(PendantExecutorError, match="workcell is clear"):
        executor.start_drag(
            {
                "workcell_clear_confirmed": False,
                "supply_cutoff_ready": True,
                "live_drag_armed": True,
                "measured_sample_age_s": 0.1,
                "preview_start_joints_rad": home_rad,
            }
        )

    with pytest.raises(PendantExecutorError, match="supply cutoff"):
        executor.start_drag(
            {
                "workcell_clear_confirmed": True,
                "supply_cutoff_ready": False,
                "live_drag_armed": True,
                "measured_sample_age_s": 0.1,
                "preview_start_joints_rad": home_rad,
            }
        )

    with pytest.raises(PendantExecutorError, match="arm Live Drag"):
        executor.start_drag(
            {
                "workcell_clear_confirmed": True,
                "supply_cutoff_ready": True,
                "live_drag_armed": False,
                "measured_sample_age_s": 0.1,
                "preview_start_joints_rad": home_rad,
            }
        )

    with pytest.raises(PendantExecutorError, match="stale"):
        executor.start_drag(
            {
                "workcell_clear_confirmed": True,
                "supply_cutoff_ready": True,
                "live_drag_armed": True,
                "measured_sample_age_s": 2.5,
                "preview_start_joints_rad": home_rad,
            }
        )


def test_live_drag_follows_streamed_targets_blocks_collisions_and_verifies_release(
    tmp_path: Path,
) -> None:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    home_rad = boot["home"]["joints_rad"]
    home_tcp = boot["home"]["tcp_xyz_m"]
    home_phys = _sim_rad_to_physical_units(
        np.asarray(home_rad, dtype=np.float64),
        SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits[-1],
    )
    table_z = boot["workcell"]["table_top_z_m"]
    c2 = boot["workcell"]["board_squares"]["c2"]

    now = [0.0]
    ff = _FakeFeedforward()
    hook_calls: list[str] = []
    live_obs_seen: list[dict[str, Any]] = []
    gw_holder: list[_FakeGateway] = []
    executor_ref: list[PendantPhysicalExecutor] = []
    drag_events = {"sent_valid": False, "sent_collision": False, "collision_flagged": False}

    def fake_sleep(dt: float) -> None:
        now[0] += dt
        ex = executor_ref[0]
        if ex.session_id and ex.snapshot()["state"] in {"arming", "dragging"}:
            ex.heartbeat(ex.session_id)

    def on_sample(step: int, _elapsed: float, _pos: np.ndarray) -> None:
        ex = executor_ref[0]
        obs = ex.live_arm_observation()
        if obs is not None:
            live_obs_seen.append(obs[0])
        if step == 2 and not drag_events["sent_valid"]:
            drag_events["sent_valid"] = True
            upd = ex.update_drag(
                {
                    "session_id": ex.session_id,
                    "target_tcp_xyz_m": [home_tcp[0] + 0.02, home_tcp[1], home_tcp[2] + 0.02],
                    "approach_mode": "preserve",
                }
            )
            assert upd["drag_target_blocked"] is False
            assert upd["drag_updates_accepted"] >= 1
        elif step == 10 and not drag_events["sent_collision"]:
            drag_events["sent_collision"] = True
            upd = ex.update_drag(
                {
                    "session_id": ex.session_id,
                    "target_tcp_xyz_m": [c2[0], c2[1], table_z - 0.05],
                    "approach_mode": "downward",
                }
            )
            drag_events["collision_flagged"] = bool(upd["drag_target_blocked"])
        elif step == 15:
            ex.release(ex.session_id, reason="deadman_released")

    def make_gw() -> _FakeGateway:
        gw = _FakeGateway(home_phys, on_sample=on_sample)
        gw_holder.append(gw)
        return gw

    executor = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=make_gw,
        feedforward_factory=lambda: (ff, "fixture/sysid_v2.json"),
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        before_arm_hook=lambda: hook_calls.append("released_serial_gateway"),
        clock=lambda: now[0],
        sleep=fake_sleep,
    )
    executor_ref.append(executor)

    started = executor.start_drag(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "live_drag_armed": True,
            "measured_sample_age_s": 0.08,
            "preview_start_joints_rad": home_rad,
            "speed_percent": 75,
            "use_feedforward": True,
        }
    )
    assert started["mode"] == "drag"
    assert started["session_id"] is not None

    final = _wait_terminal(executor)
    assert final["mode"] == "drag"
    assert final["state"] == "stopped"
    assert final["stop_reason"] == "deadman_released"
    assert final["release_verified"] is True
    assert final["feedforward_active"] is True
    assert drag_events["collision_flagged"] is True
    assert hook_calls == ["released_serial_gateway"]
    assert gw_holder[0].arm_calls == 1
    assert gw_holder[0].sample_calls == 15
    assert gw_holder[0].release_calls == 1
    # Arm must have actually moved away from start toward the valid dragged target
    moved_deg = float(np.max(np.abs(gw_holder[0].current_phys - home_phys)))
    assert moved_deg > 1.0
    assert len(live_obs_seen) >= 10
    assert ff.reset_calls == 1
    # Only the three 20 Hz ticks in the fresh intent window may run FF.
    assert ff.step_calls == 3
    assert final["receipt_path"] is not None
    receipt = json.loads((tmp_path / final["receipt_path"]).read_text(encoding="utf-8"))
    assert receipt["proof_class"] == "fake_gateway_drag"
    assert receipt["release_verified"] is True


def test_constrained_cartesian_drag_stops_at_boundary_and_reverses(tmp_path: Path) -> None:
    service = PendantKinematicsService()
    home = service.bootstrap()["home"]
    seed = np.asarray(home["joints_rad"])
    start = np.asarray(home["tcp_xyz_m"])
    limits = np.rad2deg(SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits)
    limits[5] = [0, 100]
    executor = PendantPhysicalExecutor(tmp_path)
    request = {"target_tcp_xyz_m": start - [0, 0, 0.5], "approach_mode": "preserve"}
    position = start

    for _ in range(30):
        candidate, goal_mm, limited, reason = executor._constrain_drag_target(
            service, seed, request, limits[:, 0], limits[:, 1]
        )
        goal = np.asarray(goal_mm) / 1000
        if candidate is None:
            assert limited and reason
            np.testing.assert_allclose(goal, position, atol=0.00002)
            break
        assert goal[2] < position[2]
        assert np.linalg.norm(goal - position) <= 0.014
        service.check_drag_transition(seed, candidate)
        seed, position = candidate, goal
    else:
        pytest.fail("The drag never met the workcell boundary")

    assert position[2] < start[2] - 0.012
    candidate, goal_mm, _, _ = executor._constrain_drag_target(
        service, seed, {"target_tcp_xyz_m": position + [0, 0, 0.008]}, limits[:, 0], limits[:, 1]
    )
    assert candidate is not None
    assert goal_mm[2] / 1000 > position[2]


def test_live_drag_aborts_on_timeout_estop_tracking_error_bad_feedback_and_drift(
    tmp_path: Path,
) -> None:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    home_rad = boot["home"]["joints_rad"]
    home_phys = _sim_rad_to_physical_units(
        np.asarray(home_rad, dtype=np.float64),
        SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits[-1],
    )

    # 1. Deadman heartbeat timeout during live drag
    now1 = [0.0]
    gw1 = _FakeGateway(home_phys)
    ex1 = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw1,
        feedforward_factory=lambda: (None, None),
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now1[0],
        sleep=lambda dt: now1.__setitem__(0, now1[0] + dt),
        deadman_timeout_s=0.15,
    )
    ex1.start_drag(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "live_drag_armed": True,
            "measured_sample_age_s": 0.05,
            "preview_start_joints_rad": home_rad,
        }
    )
    fin1 = _wait_terminal(ex1)
    assert fin1["state"] == "aborted"
    assert fin1["stop_reason"] == "deadman_heartbeat_timeout"
    assert fin1["release_verified"] is True
    assert gw1.release_calls == 1

    # 2. E-STOP during live drag
    now2 = [0.0]
    ex2_ref: list[PendantPhysicalExecutor] = []

    def on_sample_estop(step: int, _elapsed: float, _pos: np.ndarray) -> None:
        if step == 3:
            ex2_ref[0].emergency_stop()

    def sleep2(dt: float) -> None:
        now2[0] += dt
        if ex2_ref and ex2_ref[0].session_id:
            ex2_ref[0].heartbeat(ex2_ref[0].session_id)

    gw2 = _FakeGateway(home_phys, on_sample=on_sample_estop)
    ex2 = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw2,
        feedforward_factory=lambda: (None, None),
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now2[0],
        sleep=sleep2,
    )
    ex2_ref.append(ex2)
    ex2.start_drag(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "live_drag_armed": True,
            "measured_sample_age_s": 0.05,
            "preview_start_joints_rad": home_rad,
        }
    )
    fin2 = _wait_terminal(ex2)
    assert fin2["state"] == "aborted"
    assert fin2["stop_reason"] == "operator_estop"
    assert fin2["release_verified"] is True
    assert gw2.sample_calls == 3
    assert gw2.release_calls == 1

    # 3. Stale / invalid feedback from gateway during live drag
    class _BadFeedbackGateway(_FakeGateway):
        def sample(self, elapsed_s: float) -> dict[str, Any]:
            self.sample_calls += 1
            return {"elapsed_s": elapsed_s, "follower_actual_position_degrees": [float("nan")] * 6}

    now3 = [0.0]
    ex3_ref: list[PendantPhysicalExecutor] = []

    def sleep3(dt: float) -> None:
        now3[0] += dt
        if ex3_ref and ex3_ref[0].session_id:
            ex3_ref[0].heartbeat(ex3_ref[0].session_id)

    gw3 = _BadFeedbackGateway(home_phys)
    ex3 = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw3,
        feedforward_factory=lambda: (None, None),
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now3[0],
        sleep=sleep3,
    )
    ex3_ref.append(ex3)
    ex3.start_drag(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "live_drag_armed": True,
            "measured_sample_age_s": 0.05,
            "preview_start_joints_rad": home_rad,
        }
    )
    fin3 = _wait_terminal(ex3)
    assert fin3["state"] == "aborted"
    assert fin3["stop_reason"] == "stale_or_invalid_feedback"
    assert fin3["release_verified"] is True
    assert gw3.release_calls == 1

    # 4. Excessive tracking error during live drag (e.g. physical stall)
    class _StalledGateway(_FakeGateway):
        def sample(self, elapsed_s: float) -> dict[str, Any]:
            self.sample_calls += 1
            stalled = self.start_phys.copy()
            stalled[0] += 25.0  # > 18 deg tracking error limit
            return {"elapsed_s": elapsed_s, "follower_actual_position_degrees": stalled.tolist()}

    now4 = [0.0]
    ex4_ref: list[PendantPhysicalExecutor] = []

    def sleep4(dt: float) -> None:
        now4[0] += dt
        if ex4_ref and ex4_ref[0].session_id:
            ex4_ref[0].heartbeat(ex4_ref[0].session_id)

    gw4 = _StalledGateway(home_phys)
    ex4 = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw4,
        feedforward_factory=lambda: (None, None),
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: now4[0],
        sleep=sleep4,
    )
    ex4_ref.append(ex4)
    ex4.start_drag(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "live_drag_armed": True,
            "measured_sample_age_s": 0.05,
            "preview_start_joints_rad": home_rad,
        }
    )
    fin4 = _wait_terminal(ex4)
    assert fin4["state"] == "aborted"
    assert fin4["stop_reason"] == "tracking_error_limit_exceeded"
    assert fin4["release_verified"] is True
    assert gw4.release_calls == 1

    # 5. Start-pose drift refusal before motion begins
    drifted = home_phys.copy()
    drifted[1] += 14.0
    gw5 = _FakeGateway(drifted)
    ex5 = PendantPhysicalExecutor(
        tmp_path,
        gateway_factory=lambda: gw5,
        feedforward_factory=lambda: (None, None),
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: 0.0,
        sleep=lambda _dt: None,
    )
    ex5.start_drag(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "live_drag_armed": True,
            "measured_sample_age_s": 0.05,
            "preview_start_joints_rad": home_rad,
        }
    )
    fin5 = _wait_terminal(ex5)
    assert fin5["state"] == "error"
    assert "differs from live view" in (fin5["error"] or "")
    assert fin5["release_verified"] is True
    assert gw5.sample_calls == 0
    assert gw5.release_calls == 1



def _owned_drag(tmp_path):
    svc = PendantKinematicsService()
    home = svc.bootstrap()["home"]
    start = _sim_rad_to_physical_units(np.array(home["joints_rad"]), svc.joint_ranges[-1])
    gw = _FakeGateway(start)
    camera = threading.Event()
    camera.set()
    ex = PendantPhysicalExecutor(
        tmp_path, gateway_factory=lambda: gw, kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        readiness=lambda lease: lease == "fixture" and camera.is_set(),
    )
    payload = dict(gesture_id="0123456789abcdef", live_session_id="fixture",
                   workcell_clear_confirmed=True, supply_cutoff_ready=True,
                   live_drag_armed=True, measured_sample_age_s=.01,
                   preview_start_joints_rad=home["joints_rad"])
    return ex, gw, camera, payload, np.array(home["tcp_xyz_m"])


def _until(predicate):
    limit = time.monotonic() + 1.5
    while not predicate():
        assert time.monotonic() < limit, "Timed out waiting for fake gateway"
        time.sleep(.003)


def test_lost_start_response_and_release_while_arming(tmp_path):
    ex, gw, _, payload, _ = _owned_drag(tmp_path)
    ex.start_drag(payload)
    assert _wait_terminal(ex)["stop_reason"] == "deadman_heartbeat_timeout"
    assert gw.arm_calls == 0
    entered, resume = threading.Event(), threading.Event()
    original = gw.arm_digital_leader

    def delayed(**kwargs):
        registration = original(**kwargs)
        entered.set()
        assert resume.wait(1)
        return registration

    gw.arm_digital_leader = delayed
    sid = ex.start_drag(payload)["session_id"]
    ex.heartbeat(sid, payload["gesture_id"], 1)
    assert entered.wait(1)
    ex.release(sid)
    resume.set()
    assert _wait_terminal(ex)["release_verified"]
    assert not gw.leader.targets


def test_owned_drag_reordering_ack_loss_camera_drop_and_recovery(tmp_path):
    ex, gw, camera, payload, xyz = _owned_drag(tmp_path)
    owner = payload["gesture_id"]
    sid = ex.start_drag(payload)["session_id"]
    ex.heartbeat(sid, owner, 1)
    _until(lambda: ex.snapshot().get("ready_token"))
    token = ex.snapshot()["ready_token"]
    # A queued pre-arm packet cannot acknowledge the fresh challenge.
    update = dict(session_id=sid, gesture_id=owner, seq=2,
                  target_tcp_xyz_m=(xyz+[.008,0,0]).tolist())
    assert ex.update_drag(update)["state"] == "arming"
    assert gw.sample_calls == 0
    with pytest.raises(PendantExecutorError):
        ex.start_drag(payload)
    ex.heartbeat(sid, owner, 3, token)
    _until(lambda: ex.snapshot()["state"] == "dragging")
    for who, seq in [(owner, 3), (owner, 2), ("another operator", 4)]:
        with pytest.raises(PendantExecutorError, match="foreign"):
            ex.heartbeat(sid, who, seq, token)
    result = ex.update_drag({**update, "seq":4, "ready_token":token})
    assert result["drag_updates_accepted"] == 1
    _until(lambda: any(np.max(abs(row-gw.start_phys)) > .001 for row in gw.leader.targets))
    camera.clear()
    final = _wait_terminal(ex)
    assert final["stop_reason"] == "camera_or_session_lost" and final["release_verified"]
    camera.set()
    new = ex.start_drag({**payload, "gesture_id":"new-gesture-123456"})["session_id"]
    with pytest.raises(PendantExecutorError, match="Unknown"):
        ex.update_drag(update)
    ex.release(new)
    assert _wait_terminal(ex)["state"] == "stopped"
    assert gw.arm_calls == 1


def test_stalled_move_never_claims_completion(tmp_path):
    ex, gw, _, payload, _ = _owned_drag(tmp_path)
    svc = ex._get_kinematics()
    q = np.array(payload["preview_start_joints_rad"])
    target = q.copy()
    target[0] += np.deg2rad(2)
    plan = svc.plan_trajectory(start_joints_rad=q, target_joints_rad=target)
    assert plan["ok"]
    now = [0.]
    ex.clock = lambda: now[0]

    def sleep(dt):
        now[0] += dt
        ex.heartbeat(ex.session_id)

    ex.sleep = sleep
    gw.sample = lambda t: dict(elapsed_s=t, follower_actual_position_degrees=gw.start_phys.tolist())
    del payload["gesture_id"]
    ex.start_move({**payload, "target_joints_rad":target.tolist(), "plan_sha256":plan["plan_sha256"]})
    final = _wait_terminal(ex)
    assert final["stop_reason"] == "endpoint_unverified"
    assert not final["target_reached"] and final["release_verified"]


def test_motion_binding_and_missing_post_arm_ack(tmp_path):
    ex, gw, _, payload, xyz = _owned_drag(tmp_path)
    svc = ex._get_kinematics()
    q = payload["preview_start_joints_rad"]
    plan = svc.plan_trajectory(start_joints_rad=q, target_tcp_xyz_m=xyz+[.008,0,0])
    assert plan["ok"]
    move = dict(**payload, target_joints_rad=plan["target"]["joints_rad"],
                requested_tcp_xyz_m=plan["requested_tcp_xyz_m"],
                plan_sha256=plan["plan_sha256"], motion_sha256=plan["motion_sha256"])
    for change in [dict(speed_percent=50), dict(requested_tcp_xyz_m=xyz.tolist()),
                   dict(use_feedforward=True)]:
        with pytest.raises(PendantExecutorError, match="Recheck"):
            ex.start_move({**move, **change})
    sid = ex.start_move(move)["session_id"]
    ex.heartbeat(sid, payload["gesture_id"], 1)
    _until(lambda: ex.snapshot().get("ready_token"))
    assert _wait_terminal(ex)["stop_reason"] == "deadman_heartbeat_timeout"
    assert not gw.leader.targets and gw.release_calls == 1
