"""Offline simulated-gateway tests for park goal alignment, restart consistency, and faults.

Proof class: fixture / synthetic / simulated_gateway only. Hardware serial ports are
explicitly blocked for the entire module.
"""

from __future__ import annotations

from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from test_robot_bench import SAMPLE_CAL, _FakeBus, _FakeCapture, _FakeFollower

from sim2claw import bench_closed_loop as closed
from sim2claw import robot_bench as bench
from sim2claw.digital_follower import DigitalLeader
from sim2claw.physical_gateway import GatewayIdentity, PhysicalGatewayError, ROBOT_JOINTS, SO101PhysicalGateway
from sim2claw.release_evidence import RAW_TOLERANCE
from sim2claw.robot_bench import (
    DEFAULT_SYSID_V2_MODEL,
    PARK_ALIGN_HOLD_S,
    Waypoint,
    evaluate_runner_startup,
    execute_plan,
    plan_terminal_goal_alignment,
    raw_to_units,
    units_to_raw,
)
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE

# Exact recorded Dec 13 21:46 Central live-preflight state (stage2_live park endpoint).
RECORDED_2146_RAW = [2080, 992, 3029, 984, 1220, 2051]
RECORDED_2146_RETAINED = [2081, 991, 3030, 979, 1214, 2043]
STAGE2_RESIDUAL_STICTION = {
    "shoulder_pan": 1,
    "shoulder_lift": 1,
    "elbow_flex": 1,
    "wrist_flex": 5,
    "wrist_roll": 6,
    "gripper": 8,
}


@pytest.fixture(autouse=True)
def _block_physical_serial_and_ioctl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero physical serial port access in this test module."""
    monkeypatch.setattr(fcntl, "ioctl", lambda *args, **kwargs: 0)
    try:
        import serial  # type: ignore[import-untyped]
    except ImportError:
        return

    def _forbid_serial_open(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Physical serial.Serial.open is forbidden in offline tests.")

    monkeypatch.setattr(serial.Serial, "open", _forbid_serial_open)


class _SimulatedParkBus(_FakeBus):
    """Simulated STS3215 register bus supporting stiction, auto-enable modes, and fault injection."""

    def __init__(
        self,
        start_raw: list[int],
        initial_goals_raw: list[int] | None = None,
        *,
        stiction_counts: dict[str, int] | None = None,
        gravity_sag_counts: dict[str, int] | None = None,
        goal_write_energizes: tuple[str, ...] = ROBOT_JOINTS,
    ) -> None:
        super().__init__(start_raw, initial_goals_raw=initial_goals_raw)
        self.stiction_counts = dict(stiction_counts or {})
        self.gravity_sag_counts = dict(gravity_sag_counts or {})
        self.goal_write_energizes = tuple(goal_write_energizes)
        self.write_log: list[str] = []
        self.align_relax_counts: dict[str, int] = {}
        self.in_align_phase: bool = False
        self._relax_applied = False

    def reset_write_log(self) -> None:
        self.write_log.clear()
        self.in_align_phase = False
        self._relax_applied = False

    def sync_write(self, register: str, values: Any, normalize: bool = True, num_retry: int = 0) -> None:
        self.transaction()
        if register == "Torque_Enable":
            val = int(values) if not isinstance(values, dict) else None
            self.write_log.append(f"write Torque_Enable={val}" if val is not None else "write Torque_Enable=dict")
            for j in ROBOT_JOINTS:
                self.torque[j] = int(values[j] if isinstance(values, dict) else values)
        elif register == "Lock":
            self.write_log.append("write Lock")
            for j in ROBOT_JOINTS:
                self.lock[j] = int(values[j] if isinstance(values, dict) else values)
        elif register == "Goal_Position":
            self.write_log.append("goal")
            was_all_off = all(v == 0 for v in self.torque.values())
            if was_all_off:
                for j in self.goal_write_energizes:
                    self.torque[j] = 1
            for j, val in values.items():
                if normalize:
                    raw_val = self._unnormalize({SAMPLE_CAL[j]["id"]: float(val)})[SAMPLE_CAL[j]["id"]]
                else:
                    raw_val = int(val)
                prev_goal = self.goals[j]
                self.goals[j] = raw_val
                if self.torque[j] == 1:
                    if j == "gripper" and self.grip_floor_raw is not None:
                        self.raw[j] = max(raw_val, self.grip_floor_raw)
                    elif j in self.gravity_sag_counts:
                        self.raw[j] = raw_val + self.gravity_sag_counts[j]
                    elif self.stiction_counts:
                        db = self.stiction_counts.get(j, 0)
                        if raw_val > self.raw[j] + db:
                            self.raw[j] = raw_val - db
                        elif raw_val < self.raw[j] - db:
                            self.raw[j] = raw_val + db
                        elif (
                            self.in_align_phase
                            and self.align_relax_counts.get(j, 0)
                            and not self._relax_applied
                            and prev_goal != raw_val
                        ):
                            self.raw[j] += self.align_relax_counts[j]
                            self._relax_applied = True
                    else:
                        self.raw[j] = raw_val


def _make_sim_env(bus: _SimulatedParkBus, monkeypatch: pytest.MonkeyPatch, step_s: float = 0.002):
    now_s = [500.0]

    def _clock() -> float:
        return now_s[0]

    def _sleep(dt: float) -> None:
        now_s[0] += max(0.0, dt)

    bus.transaction = lambda: _sleep(step_s)
    monkeypatch.setattr(bench, "_ensure_camera_helper_env", lambda: None)
    monkeypatch.setattr(closed, "ensure_live_camera_helper_env", lambda: None)

    def _gateway_factory() -> SO101PhysicalGateway:
        return SO101PhysicalGateway(
            GatewayIdentity("digital", "/dev/sim-park", "digital", PROFILE),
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

    common_opts = dict(
        endpoint_fn=lambda: ("/dev/sim-park", PROFILE),
        passive_fn=_passive,
        gateway_factory=_gateway_factory,
        capture_factory=_FakeCapture,
        exclusive_ctx=nullcontext,
        calibration=SAMPLE_CAL,
        record_cameras=True,
    )
    return now_s, common_opts


def _unfold_and_park_waypoints(park_deg: list[float]) -> list[Waypoint]:
    unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0]
    return [
        Waypoint("unfold", unfold, duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0, max_gripper_speed_pct_s=40.0),
        Waypoint("park_rest", park_deg, duration_s=1.2, hold_s=0.40, max_speed_deg_s=60.0, max_gripper_speed_pct_s=40.0),
    ]


# --- 1. Recorded Dec 13 21:46 case & six-count limit -------------------------


def test_recorded_2146_preflight_refused_consistently_by_both_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both waypoint and closed-loop runners default to strict 6-count retained-goal policy."""
    recorded = {
        "raw": list(RECORDED_2146_RAW),
        "retained_goal_raw": list(RECORDED_2146_RETAINED),
        "torque": [0] * 6,
        "all_six_torque_off": True,
    }

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Camera or gateway must not start when default preflight refuses.")

    monkeypatch.setattr(bench, "_ensure_camera_helper_env", _forbid)
    monkeypatch.setattr(closed, "ensure_live_camera_helper_env", _forbid)

    # Waypoint runner default (sync_stale_goals=False)
    wp_dir = tmp_path / "wp_refused"
    wp_receipt = execute_plan(
        [],
        out_dir=wp_dir,
        endpoint_fn=lambda: ("/dev/sim-park", PROFILE),
        passive_fn=lambda _p: dict(recorded),
        gateway_factory=_forbid,
        capture_factory=_forbid,
        exclusive_ctx=nullcontext,
        calibration=SAMPLE_CAL,
        use_sysid_v2=False,
    )
    # Closed-loop runner default (sync_stale_goals=False)
    cl_dir = tmp_path / "cl_refused"
    with pytest.raises(PhysicalGatewayError, match="gripper differs from its retained goal by 8 counts"):
        with closed.LiveSession(
            cl_dir,
            endpoint_fn=lambda: ("/dev/sim-park", PROFILE),
            passive_fn=lambda _p: dict(recorded),
            gateway_factory=_forbid,
            capture_factory=_forbid,
            exclusive_ctx=nullcontext,
            calibration=SAMPLE_CAL,
            use_sysid_v2=False,
        ):
            pytest.fail("LiveSession must refuse before entering context.")
    cl_receipt = json.loads((cl_dir / "receipt.json").read_text())

    for receipt in (wp_receipt, cl_receipt):
        assert receipt["passed"] is False
        assert receipt["proof_class"] == "physical_read_only"
        assert receipt["registration"] is None
        assert receipt["release"] is None
        assert receipt["release_issue"] is None
        assert receipt["startup_policy"]["policy"] == "retained_goal_only"
        assert receipt["startup_policy"]["admitted"] is False
        assert receipt["startup_policy"]["will_sync_goals"] is False
        assert receipt["startup_assessment"]["state"] == "goal_mismatch"
        assert receipt["startup_assessment"]["measured_minus_goal_counts"]["gripper"] == 8
        assert "gripper differs from its retained goal by 8 counts. Restart blocked." in receipt["errors"][0]

    # Six-count limit remains intact: 6 admitted under default policy, 7 blocked.
    at_limit = dict(recorded, retained_goal_raw=[2080, 992, 3029, 984, 1220, 2051 - RAW_TOLERANCE])
    over_limit = dict(recorded, retained_goal_raw=[2080, 992, 3029, 984, 1220, 2051 - (RAW_TOLERANCE + 1)])
    p_ok = evaluate_runner_startup(at_limit, sync_stale_goals=False)
    p_block = evaluate_runner_startup(over_limit, sync_stale_goals=False)
    assert p_ok["admitted"] is True and p_ok["startup_assessment"]["state"] == "within_tolerance"
    assert p_block["admitted"] is False and "7 counts" in p_block["refusal"]


@pytest.mark.parametrize("runner", ["waypoint", "closed_loop"])
@pytest.mark.parametrize("auto_enable", [ROBOT_JOINTS, ()])
def test_recorded_2146_explicit_recovery_aligns_park_and_enables_strict_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: str, auto_enable: tuple[str, ...]
) -> None:
    """Explicit recovery starts from 2051-vs-2043, aligns park while powered, and allows strict restart."""
    bus = _SimulatedParkBus(
        RECORDED_2146_RAW,
        RECORDED_2146_RETAINED,
        stiction_counts=STAGE2_RESIDUAL_STICTION,
        goal_write_energizes=auto_enable,
    )
    _clock, opts = _make_sim_env(bus, monkeypatch)
    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()

    if runner == "waypoint":
        receipt = execute_plan(
            _unfold_and_park_waypoints(park_cmd_deg),
            out_dir=tmp_path / "recover_wp",
            use_sysid_v2=False,
            sync_stale_goals=True,
            **opts,
        )
    else:
        with closed.LiveSession(
            tmp_path / "recover_cl",
            use_sysid_v2=False,
            sync_stale_goals=True,
            **opts,
        ) as sess:
            sess.expected_park = tuple(park_cmd_deg)
            sess.move_to("unfold", [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0], duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0)
            sess.move_to("park_rest", park_cmd_deg, duration_s=1.2, hold_s=0.40, max_speed_deg_s=60.0)
            sess.align_park_hold(park_cmd_deg, hold_s=PARK_ALIGN_HOLD_S)
        receipt = sess.receipt
        assert receipt["park_hold"]["verified"] is True
        assert receipt["park_hold"]["aligned_goal_hold"] is True

    assert receipt["passed"], receipt["errors"]
    assert receipt["release_issue"] is None
    assert receipt["startup_policy"]["policy"] == "explicit_goal_sync_recovery"
    assert receipt["startup_policy"]["will_sync_goals"] is True
    assert receipt["registration"]["goal_synchronized_to_measured"] is True
    assert receipt["registration"]["retained_goal_reused"] is False
    assert receipt["park_goal_alignment"]["attempted"] is True
    assert receipt["park_goal_alignment"]["verified"] is True
    assert receipt["park_goal_alignment"]["residual_counts_before"][5] == 8
    assert receipt["park_goal_alignment"]["residual_counts_after"] == [0] * 6
    assert receipt["after_passive"]["all_six_torque_off"] is True
    assert receipt["after_passive"]["raw"] == receipt["after_passive"]["retained_goal_raw"]

    # Immediate follow-up closed-loop pickup starts under STRICT default (sync_stale_goals=False)!
    bus.reset_write_log()
    with closed.LiveSession(tmp_path / "strict_next", use_sysid_v2=False, **opts) as sess2:
        assert sess2.startup_policy["policy"] == "retained_goal_only"
        assert sess2.registration["retained_goal_reused"] is True
        assert sess2.registration["goal_synchronized_to_measured"] is False
        assert "goal" not in bus.write_log
        assert bus.write_log.count("write Torque_Enable=1") == 1
    assert sess2.receipt["passed"], sess2.receipt["errors"]


# --- 2. Reproduce stage2 failure vs aligned park fix & SysID v2 offset -------


def test_unaligned_park_reproduces_stage2_failure_while_aligned_park_prevents_recurrence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()

    # A. Without terminal alignment: reproduces exact stage2_live 8-count gripper failure + blocked restart.
    bus_unaligned = _SimulatedParkBus(
        RECORDED_2146_RAW,
        RECORDED_2146_RAW,
        stiction_counts=STAGE2_RESIDUAL_STICTION,
    )
    _clock, opts_u = _make_sim_env(bus_unaligned, monkeypatch)
    r_fail = execute_plan(
        _unfold_and_park_waypoints(park_cmd_deg),
        out_dir=tmp_path / "unaligned",
        use_sysid_v2=False,
        align_terminal_hold=False,
        **opts_u,
    )
    assert r_fail["passed"] is False
    assert "gripper differs from its retained goal by 8 counts" in r_fail["release_issue"]
    assert r_fail["release"]["peak_release_travel_counts"] == [0] * 6
    assert r_fail["after_passive"]["raw"] == RECORDED_2146_RAW
    assert r_fail["after_passive"]["retained_goal_raw"] == RECORDED_2146_RETAINED
    with pytest.raises(PhysicalGatewayError, match="gripper differs from its retained goal by 8 counts"):
        with closed.LiveSession(tmp_path / "blocked_after_unaligned", use_sysid_v2=False, **opts_u):
            pytest.fail("Unaligned park should block strict next session.")

    # B. With terminal alignment (default): zero residual and strict restart passes.
    bus_aligned = _SimulatedParkBus(
        RECORDED_2146_RAW,
        RECORDED_2146_RAW,
        stiction_counts=STAGE2_RESIDUAL_STICTION,
    )
    _clock, opts_a = _make_sim_env(bus_aligned, monkeypatch)
    r_ok = execute_plan(
        _unfold_and_park_waypoints(park_cmd_deg),
        out_dir=tmp_path / "aligned",
        use_sysid_v2=False,
        align_terminal_hold=True,
        **opts_a,
    )
    assert r_ok["passed"], r_ok["errors"]
    assert r_ok["release_issue"] is None
    assert r_ok["park_goal_alignment"]["verified"] is True
    assert r_ok["after_passive"]["raw"] == RECORDED_2146_RAW
    assert r_ok["after_passive"]["retained_goal_raw"] == RECORDED_2146_RAW

    bus_aligned.reset_write_log()
    with closed.LiveSession(tmp_path / "allowed_after_aligned", use_sysid_v2=False, **opts_a) as sess:
        assert sess.registration["retained_goal_reused"] is True
        assert "goal" not in bus_aligned.write_log
    assert sess.receipt["passed"], sess.receipt["errors"]


def test_sysid_v2_static_feedforward_offset_reconciled_at_park(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When SysID v2 adds static gravity lead (>6 counts on lift/elbow), alignment reconciles it cleanly."""
    if not DEFAULT_SYSID_V2_MODEL.exists():
        pytest.skip("world-forge SysID v2 model JSON not present on disk")
    # Simulate a plant whose gravity sag matches SysID v2's park lead so measured ~= q_park
    # while sent command is offset by ~+10 counts on shoulder_lift and ~-13 counts on elbow_flex.
    sag = {
        "shoulder_pan": 0,
        "shoulder_lift": -10,
        "elbow_flex": 13,
        "wrist_flex": -3,
        "wrist_roll": -1,
        "gripper": 7,
    }
    bus = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW, gravity_sag_counts=sag)
    # After feedforward turns off during park_goal_align_hold, simulate the parked rest supporting the arm.
    orig_write = bus.sync_write
    in_align = {"flag": False}

    def _switch_to_supported_park(register: str, values: Any, normalize: bool = True, num_retry: int = 0) -> None:
        if in_align["flag"]:
            bus.gravity_sag_counts = {}
            # Mechanical park support holds settled arm pose steady while feedforward ramps off.
            bus.stiction_counts = {j: 30 for j in ROBOT_JOINTS}
        orig_write(register, values, normalize=normalize, num_retry=num_retry)

    bus.sync_write = _switch_to_supported_park  # type: ignore[method-assign]
    orig_plan = bench.plan_terminal_goal_alignment

    def _mark_align(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_plan(*args, **kwargs)
        if res["eligible"]:
            in_align["flag"] = True
        return res

    monkeypatch.setattr(bench, "plan_terminal_goal_alignment", _mark_align)
    _clock, opts = _make_sim_env(bus, monkeypatch)
    park_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RAW).tolist()
    receipt = execute_plan(
        _unfold_and_park_waypoints(park_deg),
        out_dir=tmp_path / "sysid_park",
        use_sysid_v2=True,
        **opts,
    )
    assert receipt["passed"], receipt["errors"]
    assert receipt["park_goal_alignment"]["attempted"] is True
    assert receipt["park_goal_alignment"]["ramp_samples"] >= 1
    assert receipt["park_goal_alignment"]["verified"] is True
    assert max(abs(x) for x in receipt["park_goal_alignment"]["residual_counts_before"]) > RAW_TOLERANCE
    assert receipt["park_goal_alignment"]["residual_counts_after"] == [0] * 6
    assert receipt["release_issue"] is None


# --- 3. Repeated chained park-to-restart cycles ------------------------------


def test_repeated_park_to_restart_cycles_waypoint_and_closed_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four consecutive park-to-restart cycles (alternating waypoint & closed-loop) under strict defaults."""
    bus = _SimulatedParkBus(
        RECORDED_2146_RAW,
        RECORDED_2146_RETAINED,
        stiction_counts=STAGE2_RESIDUAL_STICTION,
        goal_write_energizes=ROBOT_JOINTS,
    )
    _clock, opts = _make_sim_env(bus, monkeypatch)
    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()

    orig_plan = bench.plan_terminal_goal_alignment

    def _mark_align_cycle(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_plan(*args, **kwargs)
        if res["eligible"]:
            bus.in_align_phase = True
        return res

    monkeypatch.setattr(bench, "plan_terminal_goal_alignment", _mark_align_cycle)
    monkeypatch.setattr(closed, "plan_terminal_goal_alignment", _mark_align_cycle)

    for cycle in range(4):
        bus.reset_write_log()
        # Cycle 2 injects a small +2 count elastic relaxation during alignment (within 6-count bound).
        bus.align_relax_counts = {"gripper": 2} if cycle == 2 else {}
        is_recovery = cycle == 0
        out = tmp_path / f"cycle_{cycle}"

        if cycle % 2 == 0:
            receipt = execute_plan(
                _unfold_and_park_waypoints(park_cmd_deg),
                out_dir=out,
                use_sysid_v2=False,
                sync_stale_goals=is_recovery,
                **opts,
            )
        else:
            with closed.LiveSession(
                out,
                use_sysid_v2=False,
                sync_stale_goals=is_recovery,
                **opts,
            ) as sess:
                sess.expected_park = tuple(park_cmd_deg)
                sess.move_to("unfold", [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0], duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0)
                sess.move_to("park_rest", park_cmd_deg, duration_s=1.2, hold_s=0.40, max_speed_deg_s=60.0)
                sess.align_park_hold(park_cmd_deg, hold_s=PARK_ALIGN_HOLD_S)
            receipt = sess.receipt
            assert receipt["park_hold"]["verified"] is True
            assert receipt["park_hold"]["aligned_goal_hold"] is True

        assert receipt["passed"], f"cycle {cycle} failed: {receipt['errors']}"
        assert receipt["release_issue"] is None
        assert receipt["park_goal_alignment"]["verified"] is True
        assert receipt["after_passive"]["all_six_torque_off"] is True

        if is_recovery:
            assert receipt["startup_policy"]["policy"] == "explicit_goal_sync_recovery"
            assert receipt["registration"]["goal_synchronized_to_measured"] is True
        else:
            # Strict default: zero pre-enable goal writes, retained goals reused every cycle!
            assert receipt["startup_policy"]["policy"] == "retained_goal_only"
            assert receipt["registration"]["retained_goal_reused"] is True
            assert receipt["registration"]["goal_synchronized_to_measured"] is False
            first_enable = bus.write_log.index("write Torque_Enable=1")
            assert "goal" not in bus.write_log[:first_enable]


# --- 4. Safety negative tests for terminal alignment & assess_park_hold ------


def test_terminal_alignment_refuses_latched_or_out_of_tolerance_and_catches_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()

    # A. Trapped object beyond 2% jaw tolerance (e.g., +45 counts = ~3.05%): alignment refused, release fails loudly.
    bus_trapped = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW)
    bus_trapped.grip_floor_raw = RECORDED_2146_RETAINED[5] + 45
    _clock, opts_t = _make_sim_env(bus_trapped, monkeypatch)
    r_trapped = execute_plan(
        _unfold_and_park_waypoints(park_cmd_deg),
        out_dir=tmp_path / "trapped",
        use_sysid_v2=False,
        **opts_t,
    )
    assert r_trapped["passed"] is False
    assert r_trapped["park_goal_alignment"]["eligible"] is False
    assert r_trapped["park_goal_alignment"]["reason"] == "outside_park_tolerance"
    assert "gripper differs" in r_trapped["release_issue"]

    # B. Elastic drift > 6 counts during terminal alignment aborts immediately and releases torque.
    bus_drift = _SimulatedParkBus(
        RECORDED_2146_RAW,
        RECORDED_2146_RAW,
        stiction_counts=STAGE2_RESIDUAL_STICTION,
    )
    bus_drift.align_relax_counts = {"gripper": 9}
    orig_plan_fn = bench.plan_terminal_goal_alignment

    def _mark_drift_align(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_plan_fn(*args, **kwargs)
        if res["eligible"]:
            bus_drift.in_align_phase = True
        return res

    monkeypatch.setattr(bench, "plan_terminal_goal_alignment", _mark_drift_align)
    _clock, opts_d = _make_sim_env(bus_drift, monkeypatch)
    r_drift = execute_plan(
        _unfold_and_park_waypoints(park_cmd_deg),
        out_dir=tmp_path / "drift_align",
        use_sysid_v2=False,
        **opts_d,
    )
    assert r_drift["passed"] is False
    assert any("Joint drifted during terminal park goal alignment" in e for e in r_drift["errors"])
    assert r_drift["release"]["all_off_sampled"] is True
    assert r_drift["after_passive"]["all_six_torque_off"] is True
    monkeypatch.setattr(bench, "plan_terminal_goal_alignment", orig_plan_fn)

    # C. Mid-trajectory fault never runs terminal alignment and releases immediately.
    bus_fault = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW, stiction_counts=STAGE2_RESIDUAL_STICTION)
    _clock, opts_f = _make_sim_env(bus_fault, monkeypatch)
    with pytest.raises(RuntimeError, match="mid-run fault"):
        with closed.LiveSession(tmp_path / "mid_fault", use_sysid_v2=False, **opts_f) as sess_f:
            sess_f.move_to("unfold", [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0], duration_s=0.6, hold_s=0.0, max_speed_deg_s=80.0)
            raise RuntimeError("mid-run fault")
    assert sess_f.receipt["park_goal_alignment"] is None
    assert sess_f.receipt["release"]["all_off_sampled"] is True
    assert sess_f.receipt["after_passive"]["all_six_torque_off"] is True

    # D. assess_park_hold rejects tampered aligned-hold telemetry.
    base_t = 100.0
    q_park = np.asarray(park_cmd_deg, float)
    q_aligned = raw_to_units(SAMPLE_CAL, RECORDED_2146_RAW)
    rows = []
    for i in range(8):
        rows.append({
            "phase": "park_rest_hold",
            "host_monotonic_s": base_t + i * 0.05,
            "desired_deg": q_park.tolist(),
            "command_deg": q_park.tolist(),
            "measured_deg": q_aligned.tolist(),
        })
    for i in range(8):
        rows.append({
            "phase": "park_goal_align_hold",
            "host_monotonic_s": base_t + (8 + i) * 0.05,
            "desired_deg": q_aligned.tolist(),
            "command_deg": q_aligned.tolist(),
            "measured_deg": q_aligned.tolist(),
        })
    release = {"release_call_started": base_t + 16 * 0.05, "before": {"raw": list(RECORDED_2146_RAW)}}
    ok = closed.assess_park_hold(rows, q_park, release, SAMPLE_CAL)
    assert ok["verified"] is True and ok["aligned_goal_hold"] is True

    # Tamper 1: feedforward left on during park_goal_align_hold (command != desired)
    bad_ff = [dict(r) for r in rows]
    bad_ff[-1]["command_deg"] = q_park.tolist()
    assert closed.assess_park_hold(bad_ff, q_park, release, SAMPLE_CAL)["verified"] is False

    # Tamper 2: missing preceding park_rest_hold
    assert closed.assess_park_hold(rows[8:], q_park, release, SAMPLE_CAL)["verified"] is False

    # Tamper 3: moved > 6 counts before disable
    bad_rel = {"release_call_started": release["release_call_started"], "before": {"raw": [2080, 992, 3029, 984, 1220, 2051 + 8]}}
    assert closed.assess_park_hold(rows, q_park, bad_rel, SAMPLE_CAL)["verified"] is False


# --- 5. Simulated gateway fault matrix across BOTH runners -------------------


@pytest.mark.parametrize("runner", ["waypoint", "closed_loop"])
@pytest.mark.parametrize(
    "fault",
    [
        "partial_engagement",
        "stale_observation",
        "drift_during_sync",
        "drift_during_settle",
        "lost_goal_reply",
        "lost_torque_reply",
    ],
)
def test_runner_startup_faults_across_waypoint_and_closed_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: str, fault: str
) -> None:
    """Startup fault injection on recorded 21:46 recovery across both waypoint and closed-loop runners."""
    auto_enable = (
        ("shoulder_pan", "shoulder_lift")
        if fault == "partial_engagement"
        else (() if fault in ("stale_observation", "drift_during_sync") else ROBOT_JOINTS)
    )
    bus = _SimulatedParkBus(
        RECORDED_2146_RAW,
        RECORDED_2146_RETAINED,
        goal_write_energizes=auto_enable,
    )
    now_s, opts = _make_sim_env(bus, monkeypatch)
    orig_read = bus.sync_read
    orig_write = bus.sync_write
    tripped = {"flag": False, "settle_reads": 0}

    if fault == "stale_observation":
        def _stale_read(register: str, **kwargs: Any) -> dict[str, Any]:
            res = orig_read(register, **kwargs)
            if not tripped["flag"] and "goal" in bus.write_log and register == "Goal_Position":
                tripped["flag"] = True
                now_s[0] += 0.15
            return res
        monkeypatch.setattr(bus, "sync_read", _stale_read)
    elif fault == "drift_during_sync":
        def _drift_sync(register: str, **kwargs: Any) -> dict[str, Any]:
            if not tripped["flag"] and "goal" in bus.write_log and register == "Present_Position":
                tripped["flag"] = True
                bus.raw["gripper"] += 1
            return orig_read(register, **kwargs)
        monkeypatch.setattr(bus, "sync_read", _drift_sync)
    elif fault == "drift_during_settle":
        def _drift_settle(register: str, **kwargs: Any) -> dict[str, Any]:
            if register == "Present_Position" and all(v == 1 for v in bus.torque.values()):
                tripped["settle_reads"] += 1
                if tripped["settle_reads"] == 6:
                    tripped["flag"] = True
                    # +40 counts (~3.5 deg) exceeds 3.0 deg startup travel limit during settle.
                    bus.raw["elbow_flex"] += 40
            return orig_read(register, **kwargs)
        monkeypatch.setattr(bus, "sync_read", _drift_settle)
    elif fault == "lost_goal_reply":
        def _lost_goal(register: str, values: Any, **kwargs: Any) -> None:
            orig_write(register, values, **kwargs)
            if not tripped["flag"] and register == "Goal_Position":
                tripped["flag"] = True
                raise RuntimeError("Lost reply after Goal_Position write")
        monkeypatch.setattr(bus, "sync_write", _lost_goal)
    elif fault == "lost_torque_reply":
        def _lost_torque(register: str, **kwargs: Any) -> dict[str, Any]:
            if not tripped["flag"] and "goal" in bus.write_log and register == "Torque_Enable":
                tripped["flag"] = True
                raise RuntimeError("Lost reply reading Torque_Enable")
            return orig_read(register, **kwargs)
        monkeypatch.setattr(bus, "sync_read", _lost_torque)

    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()
    out = tmp_path / f"{runner}_{fault}"
    if runner == "waypoint":
        receipt = execute_plan(
            _unfold_and_park_waypoints(park_cmd_deg),
            out_dir=out,
            use_sysid_v2=False,
            sync_stale_goals=True,
            **opts,
        )
    else:
        with pytest.raises(PhysicalGatewayError):
            with closed.LiveSession(out, use_sysid_v2=False, sync_stale_goals=True, **opts):
                pytest.fail(f"Expected startup fault {fault} to abort LiveSession.")
        receipt = json.loads((out / "receipt.json").read_text())

    assert receipt["passed"] is False
    assert receipt["registration"] is None
    assert receipt["after_passive"]["all_six_torque_off"] is True
    assert all(v == 0 for v in bus.torque.values())
    if fault in ("partial_engagement", "stale_observation", "drift_during_sync"):
        assert "write Torque_Enable=1" not in bus.write_log
    if fault == "partial_engagement":
        assert any("Partial torque engagement after hold goal" in e for e in receipt["errors"])
    elif fault == "stale_observation":
        assert any("after_goal_sync" in e for e in receipt["errors"])
    elif fault == "drift_during_sync":
        assert any("position changed during goal synchronization" in e for e in receipt["errors"])
    elif fault == "lost_goal_reply" or fault == "lost_torque_reply":
        assert any("Lost reply" in e for e in receipt["errors"])


# --- 6. CLI preview consistency ----------------------------------------------


def test_cli_preview_sync_stale_goals_explicit_vs_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text("[]", encoding="utf-8")
    recorded = {
        "raw": list(RECORDED_2146_RAW),
        "retained_goal_raw": list(RECORDED_2146_RETAINED),
        "torque": [0] * 6,
        "all_six_torque_off": True,
    }
    monkeypatch.setattr(bench, "exclusive_session", nullcontext)
    monkeypatch.setattr(bench, "follower_endpoint", lambda: ("fixture", PROFILE))
    monkeypatch.setattr(bench, "read_follower_passive", lambda _p: dict(recorded))
    monkeypatch.setattr(bench, "load_calibration", lambda: SAMPLE_CAL)
    monkeypatch.setattr(bench, "preview_plan", lambda *a, **k: {"ok": True})

    # Default refuses 2051-vs-2043
    monkeypatch.setattr(sys, "argv", ["bench", "preview", "--plan", str(plan), "--from-hardware"])
    assert bench._cli() == 2
    res_default = json.loads(capsys.readouterr().out)
    assert res_default["ok"] is False
    assert res_default["startup_policy"]["policy"] == "retained_goal_only"

    # Explicit --sync-stale-goals admits verified all-off goal_mismatch
    monkeypatch.setattr(sys, "argv", ["bench", "preview", "--plan", str(plan), "--from-hardware", "--sync-stale-goals"])
    assert bench._cli() == 0
    res_explicit = json.loads(capsys.readouterr().out)
    assert res_explicit["ok"] is True
    assert res_explicit["startup_policy"]["policy"] == "explicit_goal_sync_recovery"
    assert res_explicit["startup_policy"]["will_sync_goals"] is True

    # Even with --sync-stale-goals, non-zero torque still refuses!
    armed = dict(recorded, torque=[0, 0, 0, 0, 0, 1], all_six_torque_off=False)
    monkeypatch.setattr(bench, "read_follower_passive", lambda _p: dict(armed))
    assert bench._cli() == 2
    res_armed = json.loads(capsys.readouterr().out)
    assert res_armed["ok"] is False
    assert res_armed["startup_policy"]["admitted"] is False


# --- 7. Regressions from neon-verify (park.py, age.py) -----------------------


@pytest.mark.parametrize(
    "phase,expected_eligible",
    [
        ("park_3030_hold", True),
        ("park_rest_hold", True),
        ("park_hold", True),
        ("closed_grip_hold", False),
        ("open_hold", False),
        ("approach_park_hold", False),
    ],
)
def test_terminal_alignment_restricted_to_designated_final_parks(
    phase: str, expected_eligible: bool
) -> None:
    """Regression for park.py: unrelated *_hold phases like closed_grip_hold must never auto-align."""
    q_park = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED)
    q_settled = raw_to_units(SAMPLE_CAL, RECORDED_2146_RAW)
    lo, hi = bench.calibrated_bounds_units(SAMPLE_CAL)
    route = bench.SyncRoute(PROFILE)
    rows = [
        {
            "phase": phase,
            "host_monotonic_s": 100.0 + i * 0.05,
            "desired_deg": q_park.tolist(),
            "command_deg": q_park.tolist(),
            "measured_deg": q_settled.tolist(),
        }
        for i in range(8)
    ]
    decision = plan_terminal_goal_alignment(
        rows,
        q_park,
        SAMPLE_CAL,
        lower=lo,
        upper=hi,
        route=route,
        last_cmd=q_park,
        now_monotonic_s=100.35,
    )
    assert decision["eligible"] is expected_eligible
    if expected_eligible:
        assert decision["reason"] == "reconcile_terminal_hold"
        assert decision["target_raw"] == RECORDED_2146_RAW
    else:
        assert decision["reason"] == "not_designated_park_hold"


def test_unrelated_waypoint_hold_receives_zero_alignment_and_fails_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end regression for park.py / cycles.py: closed_grip waypoint is not auto-corrected."""
    bus = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW, stiction_counts=STAGE2_RESIDUAL_STICTION)
    _clock, opts = _make_sim_env(bus, monkeypatch)
    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()
    unfold = [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0]
    receipt = execute_plan(
        [
            Waypoint("unfold", unfold, duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0),
            Waypoint("closed_grip", park_cmd_deg, duration_s=1.2, hold_s=0.40, max_speed_deg_s=60.0),
        ],
        out_dir=tmp_path / "closed_grip_no_align",
        use_sysid_v2=False,
        **opts,
    )
    assert receipt["passed"] is False
    assert receipt["park_goal_alignment"]["eligible"] is False
    assert receipt["park_goal_alignment"]["attempted"] is False
    assert receipt["park_goal_alignment"]["reason"] == "not_designated_park_hold"
    assert "gripper differs from its retained goal by 8 counts" in receipt["release_issue"]


def test_stale_telemetry_rejected_before_and_during_alignment_both_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for age.py: 250 ms gap before OR during alignment sends zero stale corrections."""
    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()

    # A. Closed-loop LiveSession: 250 ms clock jump between park_rest and align_park_hold -> 0 corrections.
    bus_cl = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW, stiction_counts=STAGE2_RESIDUAL_STICTION)
    now_cl, opts_cl = _make_sim_env(bus_cl, monkeypatch)
    with closed.LiveSession(tmp_path / "age_cl_before", use_sysid_v2=False, **opts_cl) as sess:
        sess.expected_park = tuple(park_cmd_deg)
        sess.move_to("unfold", [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0], duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0)
        sess.move_to("park_rest", park_cmd_deg, duration_s=1.2, hold_s=0.40, max_speed_deg_s=60.0)
        now_cl[0] += 0.250
        goals_before = bus_cl.write_log.count("goal")
        decision = sess.align_park_hold(park_cmd_deg)
        goals_during_align = bus_cl.write_log.count("goal") - goals_before
    assert decision["eligible"] is False
    assert decision["attempted"] is False
    assert decision["reason"] == "stale_terminal_hold"
    assert goals_during_align == 0
    assert sess.receipt["passed"] is False
    assert sess.receipt["park_hold"]["verified"] is False
    assert sess.receipt["after_passive"]["all_six_torque_off"] is True

    # B. Waypoint execute_plan: 250 ms stall right before alignment planning -> 0 corrections.
    bus_wp = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW, stiction_counts=STAGE2_RESIDUAL_STICTION)
    now_wp, opts_wp = _make_sim_env(bus_wp, monkeypatch)
    orig_plan = bench.plan_terminal_goal_alignment
    goals_at_plan = {}

    def _stall_before_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
        now_wp[0] += 0.250
        kwargs["now_monotonic_s"] = now_wp[0]
        goals_at_plan["before"] = bus_wp.write_log.count("goal")
        res = orig_plan(*args, **kwargs)
        return res

    monkeypatch.setattr(bench, "plan_terminal_goal_alignment", _stall_before_plan)
    r_wp = execute_plan(
        _unfold_and_park_waypoints(park_cmd_deg),
        out_dir=tmp_path / "age_wp_before",
        use_sysid_v2=False,
        **opts_wp,
    )
    monkeypatch.setattr(bench, "plan_terminal_goal_alignment", orig_plan)
    assert r_wp["park_goal_alignment"]["eligible"] is False
    assert r_wp["park_goal_alignment"]["attempted"] is False
    assert r_wp["park_goal_alignment"]["reason"] == "stale_terminal_hold"
    assert bus_wp.write_log.count("goal") == goals_at_plan["before"]
    assert r_wp["passed"] is False
    assert r_wp["after_passive"]["all_six_torque_off"] is True

    # C. Mid-alignment 250 ms stall on BOTH runners aborts before dispatching next alignment tick!
    for runner in ("waypoint", "closed_loop"):
        bus_mid = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW, stiction_counts=STAGE2_RESIDUAL_STICTION)
        now_mid, opts_mid = _make_sim_env(bus_mid, monkeypatch)
        orig_plan_mid = bench.plan_terminal_goal_alignment
        in_mid_align = {"active": False, "align_writes": 0, "stalled": False}

        def _mark_mid(*args: Any, **kwargs: Any) -> dict[str, Any]:
            res = orig_plan_mid(*args, **kwargs)
            if res["eligible"]:
                in_mid_align["active"] = True
            return res

        orig_write_mid = bus_mid.sync_write

        def _stall_after_first_align_write(register: str, values: Any, **kwargs: Any) -> None:
            orig_write_mid(register, values, **kwargs)
            if in_mid_align["active"] and register == "Goal_Position":
                in_mid_align["align_writes"] += 1
                if in_mid_align["align_writes"] == 1 and not in_mid_align["stalled"]:
                    in_mid_align["stalled"] = True
                    now_mid[0] += 0.250

        bus_mid.sync_write = _stall_after_first_align_write  # type: ignore[method-assign]
        monkeypatch.setattr(bench, "plan_terminal_goal_alignment", _mark_mid)
        monkeypatch.setattr(closed, "plan_terminal_goal_alignment", _mark_mid)

        if runner == "waypoint":
            r_mid = execute_plan(
                _unfold_and_park_waypoints(park_cmd_deg),
                out_dir=tmp_path / f"age_mid_{runner}",
                use_sysid_v2=False,
                **opts_mid,
            )
        else:
            with pytest.raises(PhysicalGatewayError, match="Stale"):
                with closed.LiveSession(tmp_path / f"age_mid_{runner}", use_sysid_v2=False, **opts_mid) as s_mid:
                    s_mid.expected_park = tuple(park_cmd_deg)
                    s_mid.move_to("unfold", [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0], duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0)
                    s_mid.move_to("park_rest", park_cmd_deg, duration_s=1.2, hold_s=0.40, max_speed_deg_s=60.0)
                    s_mid.align_park_hold(park_cmd_deg)
            r_mid = s_mid.receipt

        monkeypatch.setattr(bench, "plan_terminal_goal_alignment", orig_plan_mid)
        monkeypatch.setattr(closed, "plan_terminal_goal_alignment", orig_plan_mid)
        assert in_mid_align["stalled"] is True
        assert in_mid_align["align_writes"] == 1  # Aborted BEFORE sending a second correction!
        assert r_mid["passed"] is False
        assert any("Stale" in e for e in r_mid["errors"])
        assert r_mid["release"]["all_off_sampled"] is True
        assert r_mid["after_passive"]["all_six_torque_off"] is True


def test_live_session_align_park_hold_preserves_expected_park_target_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LiveSession.align_park_hold refuses if expected_target differs from sess.expected_park."""
    bus = _SimulatedParkBus(RECORDED_2146_RAW, RECORDED_2146_RAW, stiction_counts=STAGE2_RESIDUAL_STICTION)
    _clock, opts = _make_sim_env(bus, monkeypatch)
    park_cmd_deg = raw_to_units(SAMPLE_CAL, RECORDED_2146_RETAINED).tolist()
    tampered = list(park_cmd_deg)
    tampered[5] += 0.5
    with closed.LiveSession(tmp_path / "mismatch_target", use_sysid_v2=False, **opts) as sess:
        sess.expected_park = tuple(park_cmd_deg)
        sess.move_to("unfold", [-10.0, -52.0, 50.0, -15.0, -35.0, 26.0], duration_s=1.2, hold_s=0.15, max_speed_deg_s=60.0)
        sess.move_to("park_rest", park_cmd_deg, duration_s=1.2, hold_s=0.40, max_speed_deg_s=60.0)
        decision = sess.align_park_hold(tampered)
    assert decision["eligible"] is False
    assert decision["reason"] == "expected_park_target_mismatch"
    assert sess.receipt["passed"] is False

