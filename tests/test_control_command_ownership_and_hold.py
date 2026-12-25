"""Mock contention, exclusive command ownership, and real 13:58 powered-hold tests for ControlServer.

Strictly offline: uses ``SO101Arm(sim=True)`` / ``MockArmBus`` and in-process
``ControlServer(..., port=0)`` inside ``tmp_path``. Zero live hardware, serial ports,
cameras, or port 4174 access.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from sim2claw.control import server as control_server
from sim2claw.control.arm import MockArmBus, SO101Arm
from sim2claw.control.command_ownership import (
    COMMAND_OWNERSHIP_SCHEMA,
    POWERED_HOLD_SCHEMA,
    PoweredHoldGuard,
    classify_powered_hold,
)
from sim2claw.control.poses import JOINTS

# Exact telemetry and receipt constants from the December 20 13:58 F1->D1 failed pickup:
# 2026-12-20/Gyroid-Neon-repeatability-1353/attempts/01_F1_to_D1/status_after.json
DEC20_1358_RAW: dict[str, int] = {
    "shoulder_pan": 2310,
    "shoulder_lift": 2020,
    "elbow_flex": 1908,
    "wrist_flex": 3146,
    "wrist_roll": 2343,
    "gripper": 2117,
}

DEC20_1358_POSITIONS: dict[str, float] = {
    "shoulder_pan": 19.824175824175825,
    "shoulder_lift": -7.6923076923076925,
    "elbow_flex": -6.549450549450549,
    "wrist_flex": 94.32967032967034,
    "wrist_roll": 25.978021978021978,
    "gripper": 6.630581867388363,
}


def _make_dec20_1358_fixture() -> dict[str, Any]:
    arm = {
        "timestamp": 1797796731.971673,
        "mode": "live",
        "port": "/dev/cu.usbmodemEXAMPLE0021",
        "connected": True,
        "raw": dict(DEC20_1358_RAW),
        "positions": dict(DEC20_1358_POSITIONS),
        "torque_enabled": {j: 1 for j in JOINTS},
        "load": {
            "shoulder_pan": 0.0,
            "shoulder_lift": 14.8,
            "elbow_flex": 12.4,
            "wrist_flex": -4.0,
            "wrist_roll": 3.2,
            "gripper": 4.8,
        },
        "awake": True,
        "busy": False,
        "active_action": None,
        "estop_triggered": False,
    }
    transfer = {
        "running": False,
        "from_sq": "F1",
        "to_sq": "D1",
        "observed": True,
        "compensate_in_hand": True,
        "shadow_release_xy": False,
        "release_profile": "pawn-first-rank-1218-v2",
        "record_video": True,
        "started_at": 1797796700.327161,
        "finished_at": 1797796731.634159,
        "error": "wrist_exposure_unstable",
    }
    last_transfer = {
        "ok": False,
        "aborted": True,
        "stage": "pickup_verify",
        "error": "wrist_exposure_unstable",
        "planner": "observed_board_ik_wrist",
        "from_sq": "F1",
        "to_sq": "D1",
        "calibration_id": "board_calibration_v3_trim_20261218T012243Z",
        "wrist_calibration_id": "wrist_calibration_v2_20261218",
        "use_wrist": True,
        "pickup_alignment": {
            "converged": True,
            "opening_pct": 6.630581867388363,
            "before_lift": {
                "ok": True,
                "held": True,
                "grip_type": "plinth",
                "gap_px": 99.0,
                "frame_seq": 815,
                "attempts": 2,
                "reason": "pawn_held_plinth",
            },
            "wrist_recovery": "unresolved_possible_load",
        },
        "wrist_grasp_verify": {
            "ok": False,
            "held": False,
            "grip_type": "none",
            "gap_px": 0.0,
            "frame_seq": 921,
            "attempts": 6,
            "reason": "wrist_exposure_unstable",
        },
        "held_gripper_pct": 6.631,
        "duration_s": 31.305,
        "state": copy.deepcopy(arm),
    }
    return {"arm": arm, "transfer": transfer, "last_transfer": last_transfer}


class _FakeClock:
    def __init__(self, start: float = 1797796800.0) -> None:
        self._now = float(start)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += float(seconds)
            return self._now


class _CountingMockArmBus(MockArmBus):
    """MockArmBus tracking write invocations to prove zero bus motion on refused calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.write_goal_calls = 0
        self.write_torque_enable_calls = 0
        self.write_torque_limit_calls = 0

    def reset_write_counters(self) -> None:
        with self._lock:
            self.write_goal_calls = 0
            self.write_torque_enable_calls = 0
            self.write_torque_limit_calls = 0

    @property
    def total_write_calls(self) -> int:
        with self._lock:
            return self.write_goal_calls + self.write_torque_enable_calls + self.write_torque_limit_calls

    def write_goal_raw(self, goals):  # type: ignore[override]
        with self._lock:
            self.write_goal_calls += 1
        super().write_goal_raw(goals)

    def write_torque_enable(self, states):  # type: ignore[override]
        with self._lock:
            self.write_torque_enable_calls += 1
        super().write_torque_enable(states)

    def write_torque_limit(self, limits):  # type: ignore[override]
        with self._lock:
            self.write_torque_limit_calls += 1
        super().write_torque_limit(limits)


def _http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        return err.code, json.loads(raw) if raw.strip() else {}


def _owner_headers(claim_resp: dict[str, Any], *, include_boot_id: bool = True) -> dict[str, str]:
    lease = claim_resp["lease"]
    hdrs = {
        "X-Gyroid-Owner-Id": lease["owner_id"],
        "X-Gyroid-Owner-Token": claim_resp["owner_token"],
        "X-Gyroid-Owner-Epoch": str(lease["epoch"]),
        "X-Gyroid-Client-Kind": lease["client_kind"],
    }
    if include_boot_id:
        hdrs["X-Gyroid-Boot-Id"] = lease["boot_id"]
    return hdrs


def _start_server(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    bus: _CountingMockArmBus | None = None,
    clock: _FakeClock | None = None,
    require_explicit_owner: bool = False,
    boot_id: str | None = None,
    default_lease_ttl_s: float = 30.0,
    powered_hold_check_ttl_s: float = 30.0,
    powered_hold_state_path: Path | None = None,
):
    monkeypatch.setattr(control_server, "list_cameras", lambda: [])
    clk = clock or _FakeClock()
    resolved_bus = bus or _CountingMockArmBus()
    arm = SO101Arm(bus=resolved_bus, telemetry_root=tmp_path / f"tel_{time.time_ns()}")
    arm.connect()
    srv = control_server.create_server(
        arm,
        host="127.0.0.1",
        port=0,
        board_calibration_path=tmp_path / f"board_cal_{time.time_ns()}.json",
        start_camera_streams=False,
        require_explicit_owner=require_explicit_owner,
        boot_id=boot_id,
        clock=clk,
        default_lease_ttl_s=default_lease_ttl_s,
        powered_hold_check_ttl_s=powered_hold_check_ttl_s,
        powered_hold_state_path=powered_hold_state_path,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    return f"http://{host}:{port}", srv, arm, resolved_bus, clk, thread


def _stop_server(srv: control_server.ControlServer, arm: SO101Arm, thread: threading.Thread) -> None:
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=3)
    arm.disconnect()


# ===========================================================================
# G04b & G04v: Exclusive Command Ownership, Racing, Expiry, Restart, Handoff
# ===========================================================================


def test_ownership_concurrent_claim_race_and_token_redaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base, srv, arm, bus, _clk, thread = _start_server(monkeypatch, tmp_path)
    try:
        contenders = [
            ("mac_wb", "mac_workbench"),
            ("iphone_1", "paired_phone"),
            ("runner_1", "experiment_runner"),
            ("trial_op", "trial_operator"),
            ("cli_1", "cli"),
        ]
        barrier = threading.Barrier(len(contenders))

        def _race(owner_id: str, client_kind: str) -> tuple[str, int, dict[str, Any]]:
            barrier.wait()
            code, payload = _http_json(
                base,
                "/api/ownership/claim",
                method="POST",
                body={"owner_id": owner_id, "client_kind": client_kind, "ttl_s": 20.0},
            )
            return owner_id, code, payload

        with ThreadPoolExecutor(max_workers=len(contenders)) as pool:
            results = list(pool.map(lambda c: _race(*c), contenders))

        winners = [(oid, p) for oid, code, p in results if code == 200]
        losers = [(oid, code, p) for oid, code, p in results if code != 200]
        assert len(winners) == 1
        assert len(losers) == len(contenders) - 1

        winner_id, winner_payload = winners[0]
        winner_token = winner_payload["owner_token"]
        assert winner_payload["lease"]["epoch"] == 1
        assert winner_payload["lease"]["owner_id"] == winner_id
        assert "owner_token" not in winner_payload["lease"]
        assert "owner_token" not in winner_payload["command_owner"]

        for _oid, code, payload in losers:
            assert code == 409
            assert payload["error_code"] == "command_owner_conflict"
            assert payload["permitted_operations"] == ["status", "estop", "handoff_request"]
            assert winner_token not in json.dumps(payload)

        # GET /api/ownership and GET /api/status are always allowed and never leak owner_token
        code, own = _http_json(base, "/api/ownership")
        assert code == 200
        assert own["schema"] == COMMAND_OWNERSHIP_SCHEMA
        assert own["owner_id"] == winner_id
        assert own["epoch"] == 1
        assert winner_token not in json.dumps(own)

        code, status = _http_json(base, "/api/status")
        assert code == 200
        assert status["command_owner"]["owner_id"] == winner_id
        assert status["powered_hold"]["schema"] == POWERED_HOLD_SCHEMA
        assert status["powered_hold"]["state"] == "cleared"
        assert winner_token not in json.dumps(status)
    finally:
        _stop_server(srv, arm, thread)


def test_ownership_between_moves_race_refuses_non_owner_on_all_motion_endpoints_allows_status_and_estop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base, srv, arm, bus, _clk, thread = _start_server(monkeypatch, tmp_path)
    try:
        code, claim_a = _http_json(
            base,
            "/api/ownership/claim",
            method="POST",
            body={"owner_id": "mac_workbench_a", "client_kind": "mac_workbench", "ttl_s": 30.0},
        )
        assert code == 200
        hdrs_a = _owner_headers(claim_a)

        # Owner A wakes and performs Move 1
        code, resp = _http_json(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02}, headers=hdrs_a)
        assert code == 200 and resp["ok"] is True
        code, resp = _http_json(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 6.0, "duration_s": 0.04},
            headers=hdrs_a,
        )
        assert code == 200

        # Between Move 1 and Move 2: Client B (paired_phone, non-owner) tries EVERY motion endpoint
        bus.reset_write_counters()
        non_owner_headers = {
            "X-Gyroid-Owner-Id": "paired_phone_b",
            "X-Gyroid-Client-Kind": "paired_phone",
            "X-Gyroid-Boot-Id": srv.boot_id,
        }
        motion_calls = [
            ("/api/wake", {"torque_ramp_s": 0.02}),
            ("/api/sleep", {"soft_ramp_s": 0.02}),
            ("/api/park", {"duration_s": 0.04, "soft_ramp_s": 0.02}),
            ("/api/unfold", {"duration_s": 0.04}),
            ("/api/step", {"joint": "shoulder_pan", "delta": -5.0, "duration_s": 0.04}),
            ("/api/move", {"targets": {"shoulder_pan": 0.0}, "duration_s": 0.04}),
            ("/api/wrist_toggle", {"angle_deg": 10.0, "duration_s": 0.04}),
            ("/api/transfer", {"from_sq": "C1", "to_sq": "C2", "speed_scale": 10.0}),
            ("/api/trajectory", {"joints": ["wrist_roll"], "points": []}),
            ("/api/servo/start", {"control_hz": 30.0, "run_loop": False}),
            ("/api/servo/intent", {"seq": 1}),
        ]
        for path, body in motion_calls:
            # Both with non-owner headers AND with no headers at all MUST be refused
            for hdrs in (non_owner_headers, {}):
                code, err = _http_json(base, path, method="POST", body=body, headers=hdrs)
                assert code == 409, f"{path} unexpectedly returned {code}: {err}"
                assert err["error_code"] == "command_owner_conflict"
                assert err["permitted_operations"] == ["status", "estop", "handoff_request"]
        assert bus.total_write_calls == 0

        # Concurrent race: Owner A runs 3 steps while Client B hammers /api/step simultaneously
        b_codes: list[int] = []
        stop_b = threading.Event()

        def _hammer_b() -> None:
            while not stop_b.is_set():
                c, _ = _http_json(
                    base,
                    "/api/step",
                    method="POST",
                    body={"joint": "shoulder_pan", "delta": -4.0, "duration_s": 0.02},
                    headers=non_owner_headers,
                )
                b_codes.append(c)

        t_b = threading.Thread(target=_hammer_b, daemon=True)
        t_b.start()
        try:
            for _ in range(3):
                c, _ = _http_json(
                    base,
                    "/api/step",
                    method="POST",
                    body={"joint": "shoulder_pan", "delta": 2.0, "duration_s": 0.03},
                    headers=hdrs_a,
                )
                assert c == 200
        finally:
            stop_b.set()
            t_b.join(timeout=3)
        assert b_codes and all(c == 409 for c in b_codes)

        # Non-owner B CAN ALWAYS read status and trigger instant E-STOP (even with motion_lock held!)
        assert srv.motion_lock.acquire(blocking=False)
        try:
            code, st = _http_json(base, "/api/status", headers=non_owner_headers)
            assert code == 200 and st["command_owner"]["owner_id"] == "mac_workbench_a"

            code, estop_resp = _http_json(
                base,
                "/api/estop",
                method="POST",
                body={"reason": "phone_safety_stop"},
                headers=non_owner_headers,
            )
            assert code == 200
            assert estop_resp["arm"]["estop_triggered"] is True
            assert all(v == 0 for v in estop_resp["arm"]["torque_enabled"].values())
            assert estop_resp["command_owner"]["last_estop_by"] == "paired_phone_b"
        finally:
            srv.motion_lock.release()

        # Non-owner B still cannot wake after E-STOP; Owner A can
        code, err = _http_json(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02}, headers=non_owner_headers)
        assert code == 409 and err["error_code"] == "command_owner_conflict"
        code, ok_wake = _http_json(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02}, headers=hdrs_a)
        assert code == 200 and ok_wake["arm"]["estop_triggered"] is False
    finally:
        _stop_server(srv, arm, thread)


def test_ownership_expiry_never_aborts_inflight_motion_and_blocks_next_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clk = _FakeClock(2000.0)
    base, srv, arm, bus, _, thread = _start_server(monkeypatch, tmp_path, clock=clk)
    try:
        code, claim_a = _http_json(
            base,
            "/api/ownership/claim",
            method="POST",
            body={"owner_id": "runner_a", "client_kind": "experiment_runner", "ttl_s": 5.0},
        )
        assert code == 200
        hdrs_a = _owner_headers(claim_a)
        code, _ = _http_json(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02}, headers=hdrs_a)
        assert code == 200

        # Pause mid-flight and advance clock WELL past lease expiry: MUST NOT abort in-flight move!
        mid_move = threading.Event()
        resume_move = threading.Event()
        orig_write = bus.write_goal_raw
        writes = 0

        def _intercept_write(goals: dict[str, int]) -> None:
            nonlocal writes
            orig_write(goals)
            writes += 1
            if writes == 3:
                mid_move.set()
                resume_move.wait(timeout=3.0)

        bus.write_goal_raw = _intercept_write  # type: ignore[method-assign]
        start_pan = arm.read_state().positions["shoulder_pan"]
        result_box: list[tuple[int, dict[str, Any]]] = []

        def _do_move() -> None:
            result_box.append(
                _http_json(
                    base,
                    "/api/move",
                    method="POST",
                    body={"targets": {"shoulder_pan": start_pan + 12.0}, "duration_s": 0.12},
                    headers=hdrs_a,
                )
            )

        t = threading.Thread(target=_do_move, daemon=True)
        t.start()
        assert mid_move.wait(timeout=3.0)
        # Advance clock past expiry while motion is in flight
        clk.advance(30.0)
        resume_move.set()
        t.join(timeout=5.0)
        bus.write_goal_raw = orig_write  # type: ignore[method-assign]

        assert len(result_box) == 1
        assert result_box[0][0] == 200
        assert abs(result_box[0][1]["arm"]["positions"]["shoulder_pan"] - (start_pan + 12.0)) < 1.5

        # Next command with expired credentials MUST be refused with command_owner_expired (zero writes)
        bus.reset_write_counters()
        code, err = _http_json(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 3.0, "duration_s": 0.04},
            headers=hdrs_a,
        )
        assert code == 409
        assert err["error_code"] == "command_owner_expired"
        assert bus.total_write_calls == 0

        # Another client can now claim with strictly incremented epoch=2
        code, claim_b = _http_json(
            base,
            "/api/ownership/claim",
            method="POST",
            body={"owner_id": "workbench_b", "client_kind": "mac_workbench", "ttl_s": 15.0},
        )
        assert code == 200
        assert claim_b["lease"]["epoch"] == 2
        code, _ = _http_json(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": -3.0, "duration_s": 0.04},
            headers=_owner_headers(claim_b),
        )
        assert code == 200
    finally:
        _stop_server(srv, arm, thread)


def test_ownership_server_restart_invalidates_prior_boot_and_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base1, srv1, arm1, _bus1, _clk1, thread1 = _start_server(monkeypatch, tmp_path, boot_id="boot-one")
    try:
        code, claim1 = _http_json(
            base1,
            "/api/ownership/claim",
            method="POST",
            body={"owner_id": "mac_a", "client_kind": "mac_workbench", "ttl_s": 60.0},
        )
        assert code == 200
        hdrs_with_boot = _owner_headers(claim1, include_boot_id=True)
        hdrs_without_boot = _owner_headers(claim1, include_boot_id=False)
        code, _ = _http_json(base1, "/api/wake", method="POST", body={"torque_ramp_s": 0.02}, headers=hdrs_with_boot)
        assert code == 200
    finally:
        _stop_server(srv1, arm1, thread1)

    # Restart server with new boot_id
    base2, srv2, arm2, bus2, _clk2, thread2 = _start_server(monkeypatch, tmp_path, boot_id="boot-two")
    try:
        assert srv2.boot_id == "boot-two"
        bus2.reset_write_counters()

        # Replaying old credentials WITH old boot_id -> 409 command_owner_boot_mismatch
        code, err = _http_json(
            base2,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 5.0, "duration_s": 0.04},
            headers=hdrs_with_boot,
        )
        assert code == 409
        assert err["error_code"] == "command_owner_boot_mismatch"

        # Replaying old credentials WITHOUT boot_id -> still 409 command_owner_stale_epoch (never silently allowed!)
        code, err2 = _http_json(
            base2,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 5.0, "duration_s": 0.04},
            headers=hdrs_without_boot,
        )
        assert code == 409
        assert err2["error_code"] == "command_owner_stale_epoch"
        assert bus2.total_write_calls == 0

        # Fresh claim on restarted server succeeds
        code, claim2 = _http_json(
            base2,
            "/api/ownership/claim",
            method="POST",
            body={"owner_id": "mac_a", "client_kind": "mac_workbench", "ttl_s": 60.0},
        )
        assert code == 200
        assert claim2["lease"]["boot_id"] == "boot-two"
        code, _ = _http_json(
            base2,
            "/api/wake",
            method="POST",
            body={"torque_ramp_s": 0.02},
            headers=_owner_headers(claim2),
        )
        assert code == 200
    finally:
        _stop_server(srv2, arm2, thread2)


def test_ownership_deliberate_handoff_forced_handoff_busy_guard_and_strict_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base, srv, arm, bus, _clk, thread = _start_server(
        monkeypatch, tmp_path, require_explicit_owner=True
    )
    try:
        # Strict mode refuses unclaimed caller
        bus.reset_write_counters()
        code, err = _http_json(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02})
        assert code == 409 and err["error_code"] == "command_owner_required"
        assert bus.total_write_calls == 0

        # Client A claims (epoch 1)
        code, claim_a = _http_json(
            base,
            "/api/ownership/claim",
            method="POST",
            body={"owner_id": "mac_a", "client_kind": "mac_workbench", "ttl_s": 30.0},
        )
        assert code == 200 and claim_a["lease"]["epoch"] == 1
        hdrs_a = _owner_headers(claim_a)
        code, _ = _http_json(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02}, headers=hdrs_a)
        assert code == 200

        # Renew keeps same epoch
        code, renewed = _http_json(
            base,
            "/api/ownership/claim",
            method="POST",
            body={
                "owner_id": "mac_a",
                "client_kind": "mac_workbench",
                "owner_token": claim_a["owner_token"],
                "ttl_s": 45.0,
            },
        )
        assert code == 200 and renewed["renewed"] is True and renewed["lease"]["epoch"] == 1

        # Cooperative handoff with wrong token rejected
        code, err = _http_json(
            base,
            "/api/ownership/handoff",
            method="POST",
            body={
                "from_owner_id": "mac_a",
                "from_token": "own-wrong",
                "to_owner_id": "phone_b",
                "to_client_kind": "paired_phone",
            },
        )
        assert code == 409 and err["error_code"] == "command_owner_conflict"

        # Cooperative handoff A -> B increments epoch to 2 and immediately invalidates A's token
        code, handoff_b = _http_json(
            base,
            "/api/ownership/handoff",
            method="POST",
            body={
                "from_owner_id": "mac_a",
                "from_token": claim_a["owner_token"],
                "to_owner_id": "phone_b",
                "to_client_kind": "paired_phone",
                "reason": "operator_switched_to_phone",
            },
        )
        assert code == 200
        assert handoff_b["lease"]["epoch"] == 2
        assert handoff_b["previous_owner_id"] == "mac_a"
        hdrs_b = _owner_headers(handoff_b)

        bus.reset_write_counters()
        code, err_a = _http_json(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 3.0, "duration_s": 0.03},
            headers=hdrs_a,
        )
        assert code == 409 and err_a["error_code"] == "command_owner_stale_epoch"
        assert bus.total_write_calls == 0

        # Client B succeeds using legacy fencing header aliases too
        legacy_hdrs_b = {
            "X-Gyroid-Holder-Id": "phone_b",
            "X-Gyroid-Lease-Id": handoff_b["owner_token"],
            "X-Gyroid-Fencing-Token": str(handoff_b["lease"]["epoch"]),
            "X-Gyroid-Boot-Id": srv.boot_id,
        }
        code, _ = _http_json(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 3.0, "duration_s": 0.03},
            headers=legacy_hdrs_b,
        )
        assert code == 200

        # force=True handoff MUST be rejected while arm is busy or transfer is running
        assert srv.motion_lock.acquire(blocking=False)
        try:
            code, err_busy = _http_json(
                base,
                "/api/ownership/handoff",
                method="POST",
                body={
                    "to_owner_id": "runner_c",
                    "to_client_kind": "experiment_runner",
                    "force": True,
                    "reason": "takeover_attempt_while_busy",
                },
            )
            assert code == 409 and err_busy["error_code"] == "command_owner_busy"
        finally:
            srv.motion_lock.release()

        with srv.state_lock:
            srv.transfer["running"] = True
        try:
            code, err_xfer = _http_json(
                base,
                "/api/ownership/handoff",
                method="POST",
                body={
                    "to_owner_id": "runner_c",
                    "to_client_kind": "experiment_runner",
                    "force": True,
                },
            )
            assert code == 409 and err_xfer["error_code"] == "command_owner_busy"
        finally:
            with srv.state_lock:
                srv.transfer["running"] = False

        # force=True handoff when idle succeeds (epoch 3) and invalidates B
        code, handoff_c = _http_json(
            base,
            "/api/ownership/handoff",
            method="POST",
            body={
                "to_owner_id": "runner_c",
                "to_client_kind": "experiment_runner",
                "force": True,
                "reason": "idle_forced_takeover",
            },
        )
        assert code == 200 and handoff_c["lease"]["epoch"] == 3 and handoff_c["forced"] is True

        code, err_b = _http_json(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 2.0, "duration_s": 0.03},
            headers=hdrs_b,
        )
        assert code == 409 and err_b["error_code"] == "command_owner_stale_epoch"

        # Release by owner C invalidates C's token
        code, rel = _http_json(
            base,
            "/api/ownership/release",
            method="POST",
            body={
                "owner_id": "runner_c",
                "owner_token": handoff_c["owner_token"],
                "epoch": 3,
                "reason": "done",
            },
        )
        assert code == 200 and rel["released"] is True and rel["command_owner"]["claimed"] is False

        code, err_c = _http_json(
            base,
            "/api/step",
            method="POST",
            body={"joint": "shoulder_pan", "delta": 2.0, "duration_s": 0.03},
            headers=_owner_headers(handoff_c),
        )
        assert code == 409 and err_c["error_code"] == "command_owner_stale_epoch"
    finally:
        _stop_server(srv, arm, thread)


# ===========================================================================
# G05a & G05v: Powered Hold 4-State Classifier, Fail-Closed Gating & Recovery
# ===========================================================================


def test_powered_hold_four_state_classification_grounded_in_dec20_1358() -> None:
    fx = _make_dec20_1358_fixture()

    # 1. Real 13:58 F1->D1 failed pickup -> "retained"
    c_ret = classify_powered_hold(fx["transfer"], fx["last_transfer"], fx["arm"])
    assert c_ret["state"] == "retained"
    assert c_ret["hold_risk"] is True
    assert c_ret["before_lift_held"] is True

    # 2. Failed pickup/carry with arm energized, no confirmed retention -> "energized"
    lt_energized = copy.deepcopy(fx["last_transfer"])
    lt_energized["stage"] = "stage2_carry"
    lt_energized["pickup_alignment"]["before_lift"]["held"] = False
    lt_energized["pickup_alignment"]["wrist_recovery"] = None
    c_en = classify_powered_hold(fx["transfer"], lt_energized, fx["arm"])
    assert c_en["state"] == "energized"
    assert c_en["hold_risk"] is True

    # 3. Disconnected / stale / estopped / unverified torque-off after failed pickup -> "unknown"
    arm_disc = {**fx["arm"], "connected": False}
    assert classify_powered_hold(fx["transfer"], fx["last_transfer"], arm_disc)["state"] == "unknown"

    arm_stale = {**fx["arm"], "stale": True}
    assert classify_powered_hold(fx["transfer"], fx["last_transfer"], arm_stale)["state"] == "unknown"

    arm_estop = {**fx["arm"], "estop_triggered": True, "awake": False, "torque_enabled": {j: 0 for j in JOINTS}}
    assert classify_powered_hold(fx["transfer"], fx["last_transfer"], arm_estop)["state"] == "unknown"

    arm_off_unverified = {**fx["arm"], "awake": False, "torque_enabled": {j: 0 for j in JOINTS}}
    assert classify_powered_hold(fx["transfer"], fx["last_transfer"], arm_off_unverified)["state"] == "unknown"

    # 4. Idle/parked or pre-grasp alignment refusal (no grasp occurred) -> "cleared"
    idle_arm = {**fx["arm"], "awake": False, "torque_enabled": {j: 0 for j in JOINTS}}
    assert classify_powered_hold({"running": False}, None, idle_arm)["state"] == "cleared"

    pregrasp_refusal = {
        "ok": False,
        "aborted": True,
        "stage": "pickup_alignment",
        "error": "alignment_tolerance_exceeded",
        "from_sq": "F1",
        "to_sq": "D1",
        "pickup_alignment": {"converged": False, "final_error_mm": 1.808},
    }
    assert classify_powered_hold({"running": False}, pregrasp_refusal, idle_arm)["state"] == "cleared"


def test_rook_a6_unstable_exposure_after_lift_stays_held() -> None:
    """Bench trial a6, H3 to H1: the wrist saw the rook held, then lost exposure during the lift."""
    base = _make_dec20_1358_fixture()
    receipt, arm = base["last_transfer"], base["arm"]
    receipt.update(from_sq="H3", to_sq="H1", piece_family="rook", held_gripper_pct=10.758)
    receipt["pickup_alignment"].update(opening_pct=10.757780784844384)
    receipt["pickup_alignment"]["before_lift"].update(grip_type="rook_body", gap_px=199.0, reason="piece_held_rook")
    arm["positions"]["gripper"] = 10.758
    base["transfer"].update(from_sq="H3", to_sq="H1")

    held = classify_powered_hold(base["transfer"], receipt, arm)
    assert (held["state"], held["hold_risk"]) == ("retained", True)
    # Losing torque is not proof that the rook was set down.
    limp = {**arm, "awake": False, "torque_enabled": {j: 0 for j in JOINTS}}
    assert classify_powered_hold(base["transfer"], receipt, limp)["state"] == "unknown"


def test_powered_hold_fail_closed_gating_reconnect_estop_and_stale_clearance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clk = _FakeClock(5000.0)
    bus = _CountingMockArmBus(initial_raw=DEC20_1358_RAW)
    base, srv, arm, _, _, thread = _start_server(
        monkeypatch, tmp_path, bus=bus, clock=clk, powered_hold_check_ttl_s=10.0
    )
    try:
        arm.wake(torque_ramp_s=0.0)
        fx = _make_dec20_1358_fixture()
        snap = srv.inject_powered_hold_from_receipt(fx["transfer"], fx["last_transfer"], fx["arm"])
        assert snap["schema"] == POWERED_HOLD_SCHEMA
        assert snap["state"] == "retained"
        assert snap["active"] is True
        incident_id = snap["incident_id"]
        assert incident_id
        check_id_1 = snap["inspection_check"]["check_id"]
        assert "recovery_token" not in json.dumps(snap)

        # Ordinary taps, holds, power, wrist_toggle, transfer, trajectory, servo MUST fail closed with ZERO bus writes
        bus.reset_write_counters()
        refused_calls = [
            ("/api/step", {"joint": "gripper", "delta": 10.0, "duration_s": 0.04}),
            ("/api/step", {"joint": "shoulder_pan", "delta": 5.0, "duration_s": 0.04}),
            ("/api/move", {"targets": {"gripper": 40.0}, "duration_s": 0.04}),
            ("/api/sleep", {"soft_ramp_s": 0.02}),
            ("/api/park", {"duration_s": 0.04, "soft_ramp_s": 0.02}),
            ("/api/unfold", {"duration_s": 0.04}),
            ("/api/wake", {"torque_ramp_s": 0.02}),
            ("/api/wrist_toggle", {"angle_deg": 15.0, "duration_s": 0.04}),
            ("/api/transfer", {"from_sq": "F1", "to_sq": "D1", "speed_scale": 10.0}),
            ("/api/trajectory", {"joints": ["wrist_roll"], "points": []}),
            ("/api/servo/start", {"control_hz": 30.0, "run_loop": False}),
            ("/api/servo/intent", {"seq": 1}),
        ]
        for path, body in refused_calls:
            code, err = _http_json(base, path, method="POST", body=body)
            assert code == 409, f"{path} returned {code}: {err}"
            assert err["error_code"] == "powered_hold_active"
            assert err["powered_hold"]["state"] == "retained"
        assert bus.total_write_calls == 0

        # Simulate disconnect + reconnect: transitions retained -> unknown and stays unknown after reconnect!
        bus._connected = False
        code, ph_disc = _http_json(base, "/api/powered-hold")
        assert code == 200
        assert ph_disc["state"] == "unknown"
        bus._connected = True
        code, ph_reconn = _http_json(base, "/api/powered-hold")
        assert code == 200
        assert ph_reconn["state"] == "unknown"
        assert ph_reconn["active"] is True
        code, err = _http_json(base, "/api/step", method="POST", body={"joint": "gripper", "delta": 5.0})
        assert code == 409 and err["error_code"] == "powered_hold_active"
        assert bus.total_write_calls == 0

        # Stale / mismatched clearances MUST fail closed
        code, err = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": "hold-wrong-id",
                "mode": "inspected_empty",
                "operator_id": "kelly",
                "check_id": check_id_1,
            },
        )
        assert code == 409 and err["error_code"] == "powered_hold_clearance_mismatch"

        code, err = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "inspected_empty",
                "operator_id": "kelly",
                "check_id": check_id_1,
                "boot_id": "boot-wrong",
            },
        )
        assert code == 409 and err["error_code"] == "powered_hold_clearance_mismatch"

        # check_id_1 was rotated when transitioning to unknown -> stale!
        code, err = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "inspected_empty",
                "operator_id": "kelly",
                "check_id": check_id_1,
            },
        )
        assert code == 409 and err["error_code"] == "powered_hold_clearance_stale"

        # Fetch fresh check_id, then expire it via clock advance -> stale!
        fresh_check = ph_reconn["inspection_check"]["check_id"]
        clk.advance(15.0)
        code, err = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "inspected_empty",
                "operator_id": "kelly",
                "check_id": fresh_check,
            },
        )
        assert code == 409 and err["error_code"] == "powered_hold_clearance_stale"

        # Refresh and clear with fresh check_id -> succeeds and transitions to cleared!
        code, ph_fresh = _http_json(base, "/api/powered-hold")
        valid_check = ph_fresh["inspection_check"]["check_id"]
        code, cleared = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "inspected_empty",
                "operator_id": "kelly",
                "check_id": valid_check,
                "boot_id": srv.boot_id,
                "note": "visually verified jaws empty",
            },
        )
        assert code == 200 and cleared["cleared"] is True
        assert cleared["powered_hold"]["state"] == "cleared"

        # Replaying consumed check_id is rejected
        code, err_replay = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "inspected_empty",
                "operator_id": "kelly",
                "check_id": valid_check,
            },
        )
        assert code == 409 and err_replay["error_code"] == "powered_hold_clearance_stale"

        # E-STOP during active retained hold disables torque and moves to unknown (never cleared!)
        srv.inject_powered_hold_from_receipt(fx["transfer"], fx["last_transfer"], fx["arm"])
        code, estop = _http_json(
            base,
            "/api/estop",
            method="POST",
            body={"actor_id": "phone_estop"},
        )
        assert code == 200
        assert all(v == 0 for v in estop["arm"]["torque_enabled"].values())
        assert estop["powered_hold"]["state"] == "unknown"
        assert estop["command_owner"]["last_estop_by"] == "phone_estop"
        # /api/wake STILL refused while unknown!
        code, err_wake = _http_json(base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02})
        assert code == 409 and err_wake["error_code"] == "powered_hold_active"
    finally:
        _stop_server(srv, arm, thread)


def test_powered_hold_deliberate_supervised_recovery_descent_release_park_and_auto_worker_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clk = _FakeClock(6000.0)
    bus = _CountingMockArmBus(initial_raw=DEC20_1358_RAW)
    fx = _make_dec20_1358_fixture()

    def _fake_failed_observed_transfer(arm: SO101Arm, **_kwargs: Any) -> dict[str, Any]:
        arm.wake(torque_ramp_s=0.0)
        return copy.deepcopy(fx["last_transfer"])

    monkeypatch.setattr(control_server, "run_observed_transfer", _fake_failed_observed_transfer)

    base, srv, arm, _, _, thread = _start_server(monkeypatch, tmp_path, bus=bus, clock=clk)
    try:
        # Claim ownership as experiment_runner
        code, claim = _http_json(
            base,
            "/api/ownership/claim",
            method="POST",
            body={"owner_id": "repeatability_runner", "client_kind": "experiment_runner", "ttl_s": 300.0},
        )
        assert code == 200
        own_hdrs = _owner_headers(claim)

        # Run observed transfer that aborts at pickup_verify -> server MUST automatically arm powered hold!
        code, started = _http_json(
            base,
            "/api/transfer",
            method="POST",
            body={
                "from_sq": "F1",
                "to_sq": "D1",
                "observed": True,
                "use_wrist": True,
                "compensate_in_hand": True,
            },
            headers=own_hdrs,
        )
        assert code == 202 and started["started"] is True

        deadline = time.monotonic() + 5.0
        status: dict[str, Any] = {}
        while time.monotonic() < deadline:
            code, status = _http_json(base, "/api/status")
            if not status["transfer"]["running"] and status["last_transfer"] is not None:
                break
            time.sleep(0.02)

        assert status["powered_hold"]["state"] == "retained"
        assert status["powered_hold"]["active"] is True
        incident_id = status["powered_hold"]["incident_id"]
        assert incident_id

        # Begin deliberate recovery: MUST NOT move arm or release jaws automatically!
        bus.reset_write_counters()
        code, rec = _http_json(
            base,
            "/api/powered-hold/recovery/begin",
            method="POST",
            body={
                "incident_id": incident_id,
                "operator_id": "repeatability_runner",
                "reason": "vertical_f1_supervised_return",
                "ttl_s": 60.0,
            },
            headers=own_hdrs,
        )
        assert code == 200 and rec["ok"] is True
        assert bus.total_write_calls == 0  # Zero automatic release!
        rec_token = rec["recovery_token"]

        # GET /api/status and /api/powered-hold MUST redact recovery_token
        code, st_rec = _http_json(base, "/api/status")
        assert code == 200 and st_rec["powered_hold"]["recovery_active"] is True
        assert rec_token not in json.dumps(st_rec)

        rec_hdrs = {
            **own_hdrs,
            "X-Gyroid-Recovery-Token": rec_token,
            "X-Gyroid-Incident-Id": incident_id,
        }

        # Non-recovery endpoints (/api/sleep, /api/unfold, /api/transfer) STILL refused even with recovery headers
        for forbidden_path, body in (
            ("/api/sleep", {"soft_ramp_s": 0.02}),
            ("/api/unfold", {"duration_s": 0.04}),
            ("/api/transfer", {"from_sq": "F1", "to_sq": "D1"}),
        ):
            code, err = _http_json(base, forbidden_path, method="POST", body=body, headers=rec_hdrs)
            assert code == 409 and err["error_code"] == "powered_hold_active"

        # Ordinary /api/move WITHOUT recovery headers STILL refused
        code, err = _http_json(
            base,
            "/api/move",
            method="POST",
            body={"targets": {"shoulder_lift": -5.0}, "duration_s": 0.04},
            headers=own_hdrs,
        )
        assert code == 409 and err["error_code"] == "powered_hold_active"

        # Premature verified_recovery clear while still awake and gripper pinched (~6.63%) MUST be refused!
        code, err_unsafe = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "verified_recovery",
                "operator_id": "repeatability_runner",
                "recovery_token": rec_token,
            },
            headers=own_hdrs,
        )
        assert code == 409 and err_unsafe["error_code"] == "powered_hold_unsafe_state"

        # Stage 1: Descent (arm axes only, gripper stays pinched at ~6.63%)
        code, s1 = _http_json(
            base,
            "/api/move",
            method="POST",
            body={
                "targets": {"shoulder_lift": -2.0, "elbow_flex": -10.0, "wrist_flex": 90.0},
                "duration_s": 0.05,
                "hold": True,
            },
            headers=rec_hdrs,
        )
        assert code == 200 and s1["ok"] is True
        assert s1["arm"]["positions"]["gripper"] < 10.0

        # Stage 2: Staged jaw release (10.8% -> 23.7% >= 18%) + vertical open retreat
        code, s2a = _http_json(
            base,
            "/api/move",
            method="POST",
            body={"targets": {"gripper": 10.8}, "duration_s": 0.04, "hold": True},
            headers=rec_hdrs,
        )
        assert code == 200
        code, s2b = _http_json(
            base,
            "/api/move",
            method="POST",
            body={"targets": {"gripper": 23.7}, "duration_s": 0.04, "hold": True},
            headers=rec_hdrs,
        )
        assert code == 200 and s2b["arm"]["positions"]["gripper"] >= 18.0

        # Stage 3: Park and soft torque-off
        code, s3 = _http_json(
            base,
            "/api/park",
            method="POST",
            body={"duration_s": 0.05, "soft_ramp_s": 0.03},
            headers=rec_hdrs,
        )
        assert code == 200 and s3["arm"]["awake"] is False
        assert all(v == 0 for v in s3["arm"]["torque_enabled"].values())

        # Hold remains active until explicit verified_recovery clear
        code, ph_pre_clear = _http_json(base, "/api/powered-hold")
        assert code == 200 and ph_pre_clear["active"] is True

        # Verified recovery clear succeeds!
        code, cleared = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "verified_recovery",
                "operator_id": "repeatability_runner",
                "recovery_token": rec_token,
                "boot_id": srv.boot_id,
                "note": "Pawn set down upright on F1, jaws opened to 23.7%, arm parked torque-off",
            },
            headers=own_hdrs,
        )
        assert code == 200 and cleared["cleared"] is True
        assert cleared["powered_hold"]["state"] == "cleared"
        assert cleared["clearance"]["mode"] == "verified_recovery"
        assert cleared["clearance"]["recovery_step_count"] == 4

        # Ordinary motion now works again
        code, wake_ok = _http_json(
            base, "/api/wake", method="POST", body={"torque_ramp_s": 0.02}, headers=own_hdrs
        )
        assert code == 200 and wake_ok["ok"] is True
    finally:
        _stop_server(srv, arm, thread)


def test_powered_hold_expired_recovery_token_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clk = _FakeClock(7000.0)
    bus = _CountingMockArmBus(initial_raw=DEC20_1358_RAW)
    base, srv, arm, _, _, thread = _start_server(monkeypatch, tmp_path, bus=bus, clock=clk)
    try:
        arm.wake(torque_ramp_s=0.0)
        fx = _make_dec20_1358_fixture()
        snap = srv.inject_powered_hold_from_receipt(fx["transfer"], fx["last_transfer"], fx["arm"])
        incident_id = snap["incident_id"]

        code, rec = _http_json(
            base,
            "/api/powered-hold/recovery/begin",
            method="POST",
            body={
                "incident_id": incident_id,
                "operator_id": "op_exp",
                "reason": "test_expiry",
                "ttl_s": 10.0,
            },
        )
        assert code == 200
        rec_token = rec["recovery_token"]

        clk.advance(15.0)
        bus.reset_write_counters()
        code, err = _http_json(
            base,
            "/api/move",
            method="POST",
            body={"targets": {"gripper": 25.0}, "duration_s": 0.04},
            headers={
                "X-Gyroid-Recovery-Token": rec_token,
                "X-Gyroid-Incident-Id": incident_id,
                "X-Gyroid-Boot-Id": srv.boot_id,
            },
        )
        assert code == 409 and err["error_code"] == "powered_hold_clearance_stale"
        assert bus.total_write_calls == 0

        code, err_clear = _http_json(
            base,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "verified_recovery",
                "operator_id": "op_exp",
                "recovery_token": rec_token,
            },
        )
        assert code == 409 and err_clear["error_code"] == "powered_hold_clearance_stale"
    finally:
        _stop_server(srv, arm, thread)


# ===========================================================================
# Powered-hold persistence across server restart & startup reconciliation
# ===========================================================================


def test_powered_hold_persists_across_server_restart_and_blocks_motion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_path = tmp_path / "powered_hold_state.json"
    clk = _FakeClock(8000.0)
    bus = _CountingMockArmBus(initial_raw=DEC20_1358_RAW)

    # Server 1: inject active hold and begin a recovery session, then stop WITHOUT clearing.
    base1, srv1, arm1, _, _, thread1 = _start_server(
        monkeypatch,
        tmp_path,
        bus=bus,
        clock=clk,
        boot_id="boot-restart-1",
        powered_hold_state_path=state_path,
    )
    try:
        arm1.wake(torque_ramp_s=0.0)
        fx = _make_dec20_1358_fixture()
        snap1 = srv1.inject_powered_hold_from_receipt(fx["transfer"], fx["last_transfer"], fx["arm"])
        incident_id = snap1["incident_id"]
        assert snap1["state"] == "retained"
        assert state_path.exists()

        code, rec1 = _http_json(
            base1,
            "/api/powered-hold/recovery/begin",
            method="POST",
            body={
                "incident_id": incident_id,
                "operator_id": "op_restart_1",
                "reason": "pre_restart_recovery",
                "ttl_s": 60.0,
            },
        )
        assert code == 200
        rec_token_1 = rec1["recovery_token"]
    finally:
        _stop_server(srv1, arm1, thread1)

    # Server 2: restart against same state_path and still-energized bus.
    bus.write_torque_enable({j: 1 for j in JOINTS})
    base2, srv2, arm2, _, _, thread2 = _start_server(
        monkeypatch,
        tmp_path,
        bus=bus,
        clock=clk,
        boot_id="boot-restart-2",
        powered_hold_state_path=state_path,
    )
    try:
        code, ph2 = _http_json(base2, "/api/powered-hold")
        assert code == 200
        assert ph2["active"] is True
        assert ph2["state"] == "retained"
        assert ph2["incident_id"] == incident_id
        assert ph2["boot_id"] == "boot-restart-2"
        assert ph2["check_id"] is not None

        bus.reset_write_counters()
        code, move_err = _http_json(
            base2, "/api/move", method="POST", body={"targets": {"gripper": 25.0}, "duration_s": 0.04}
        )
        assert code == 409 and move_err["error_code"] == "powered_hold_active"
        assert bus.total_write_calls == 0

        code, xfer_err = _http_json(
            base2, "/api/transfer", method="POST", body={"from_sq": "F1", "to_sq": "D1", "observed": True}
        )
        assert code == 409 and xfer_err["error_code"] == "powered_hold_active"
        assert bus.total_write_calls == 0

        # Pre-restart recovery token must be rejected.
        code, old_tok_err = _http_json(
            base2,
            "/api/move",
            method="POST",
            body={"targets": {"gripper": 25.0}, "duration_s": 0.04},
            headers={
                "X-Gyroid-Recovery-Token": rec_token_1,
                "X-Gyroid-Incident-Id": incident_id,
                "X-Gyroid-Boot-Id": "boot-restart-2",
            },
        )
        assert code == 409
        assert bus.total_write_calls == 0

        # Fresh recovery session -> park -> verified_recovery clear succeeds.
        code, rec2 = _http_json(
            base2,
            "/api/powered-hold/recovery/begin",
            method="POST",
            body={
                "incident_id": incident_id,
                "operator_id": "op_restart_2",
                "reason": "post_restart_setdown",
                "ttl_s": 60.0,
            },
        )
        assert code == 200
        rec_hdrs_2 = {
            "X-Gyroid-Recovery-Token": rec2["recovery_token"],
            "X-Gyroid-Incident-Id": incident_id,
            "X-Gyroid-Boot-Id": "boot-restart-2",
        }
        code, park_res = _http_json(
            base2,
            "/api/park",
            method="POST",
            body={"duration_s": 0.05, "soft_ramp_s": 0.03},
            headers=rec_hdrs_2,
        )
        assert code == 200 and all(v == 0 for v in park_res["arm"]["torque_enabled"].values())

        code, cleared = _http_json(
            base2,
            "/api/powered-hold/clear",
            method="POST",
            body={
                "incident_id": incident_id,
                "mode": "verified_recovery",
                "operator_id": "op_restart_2",
                "recovery_token": rec2["recovery_token"],
                "boot_id": "boot-restart-2",
                "note": "Recovered after restart and parked torque-off",
            },
        )
        assert code == 200 and cleared["cleared"] is True
        assert cleared["powered_hold"]["state"] == "cleared"
    finally:
        _stop_server(srv2, arm2, thread2)

    # Server 3: restart against same state_path and disarmed bus boots cleanly cleared.
    base3, srv3, arm3, _, _, thread3 = _start_server(
        monkeypatch,
        tmp_path,
        bus=bus,
        clock=clk,
        boot_id="boot-restart-3",
        powered_hold_state_path=state_path,
    )
    try:
        code, ph3 = _http_json(base3, "/api/powered-hold")
        assert code == 200
        assert ph3["state"] == "cleared"
        assert ph3["active"] is False
    finally:
        _stop_server(srv3, arm3, thread3)


def test_powered_hold_startup_reconcile_fails_closed_when_arm_already_energized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_path = tmp_path / "missing_hold_state.json"
    assert not state_path.exists()
    bus = _CountingMockArmBus(initial_raw=DEC20_1358_RAW)
    bus.connect()
    bus.write_torque_enable({j: 1 for j in JOINTS})
    bus.reset_write_counters()

    base, srv, arm, _, _, thread = _start_server(
        monkeypatch,
        tmp_path,
        bus=bus,
        boot_id="boot-energized-startup",
        powered_hold_state_path=state_path,
    )
    try:
        code, ph = _http_json(base, "/api/powered-hold")
        assert code == 200
        assert ph["state"] == "retained"
        assert ph["active"] is True
        assert state_path.exists()

        bus.reset_write_counters()
        code, sleep_err = _http_json(base, "/api/sleep", method="POST", body={"soft_ramp_s": 0.05})
        assert code == 409 and sleep_err["error_code"] == "powered_hold_active"
        assert bus.total_write_calls == 0

        code, xfer_err = _http_json(
            base, "/api/transfer", method="POST", body={"from_sq": "F1", "to_sq": "D1", "observed": True}
        )
        assert code == 409 and xfer_err["error_code"] == "powered_hold_active"
        assert bus.total_write_calls == 0
    finally:
        _stop_server(srv, arm, thread)


def test_powered_hold_startup_read_failure_is_retried_before_any_motion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bus = _CountingMockArmBus(initial_raw=DEC20_1358_RAW)
    bus.connect()
    bus.write_torque_enable({j: 1 for j in JOINTS})
    failing = [False]
    read = bus.read_positions_raw

    def flaky_read():
        if failing[0]:
            raise OSError("no status packet")
        return read()

    def create_after_bus_drops(*args: Any, **kwargs: Any):
        failing[0] = True  # connect() worked; the server's own first read does not
        return create_server(*args, **kwargs)

    create_server = control_server.create_server
    monkeypatch.setattr(control_server, "create_server", create_after_bus_drops)
    monkeypatch.setattr(bus, "read_positions_raw", flaky_read)
    base, srv, arm, _, _, thread = _start_server(
        monkeypatch,
        tmp_path,
        bus=bus,
        boot_id="boot-unread-startup",
        powered_hold_state_path=tmp_path / "unread_hold_state.json",
    )
    try:
        bus.reset_write_counters()
        for path in ("/api/sleep", "/api/park", "/api/wake"):
            code, err = _http_json(base, path, method="POST", body={})
            assert (code, err["error_code"]) == (409, "arm_state_unread_since_startup")
        assert bus.total_write_calls == 0

        failing[0] = False
        code, err = _http_json(base, "/api/sleep", method="POST", body={})
        assert (code, err["error_code"]) == (409, "powered_hold_active")
        assert srv.powered_hold.snapshot()["state"] == "retained"
        assert bus.total_write_calls == 0

        code, _ = _http_json(base, "/api/estop", method="POST", body={})
        assert code == 200 and arm.is_estop_active()
    finally:
        failing[0] = False
        _stop_server(srv, arm, thread)


def test_powered_hold_corrupt_state_file_fails_closed_to_unknown(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt_hold.json"
    corrupt_path.write_text("{not-valid-json", encoding="utf-8")

    guard = PoweredHoldGuard(boot_id="boot-corrupt", state_path=corrupt_path)
    snap = guard.snapshot()
    assert snap["state"] == "unknown"
    assert snap["active"] is True
    assert snap["reason"] == "powered_hold_state_file_corrupt"

    err = guard.authorize_motion("/api/transfer", {})
    assert err is not None
    assert err["error_code"] == "powered_hold_active"


def test_powered_hold_startup_reconcile_clean_when_parked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_path = tmp_path / "parked_hold_state.json"
    bus = _CountingMockArmBus()
    bus.connect()
    bus.write_torque_enable({j: 0 for j in JOINTS})

    base, srv, arm, _, _, thread = _start_server(
        monkeypatch,
        tmp_path,
        bus=bus,
        boot_id="boot-parked-startup",
        powered_hold_state_path=state_path,
    )
    try:
        code, ph = _http_json(base, "/api/powered-hold")
        assert code == 200
        assert ph["state"] == "cleared"
        assert ph["active"] is False
    finally:
        _stop_server(srv, arm, thread)
