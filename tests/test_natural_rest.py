"""Natural-rest recognition, startup refusals and an isolated fixture experiment."""
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json

import pytest

import test_digital_follower as fx
from test_goal_first_replay import ALL, FOLD, RETAINED, fixture
from test_robot_bench import SAMPLE_CAL
from sim2claw import digital_follower as df, robot_bench, sync_route, sync_session, teleop_recording
from sim2claw.physical_gateway import PhysicalGatewayError, ROBOT_JOINTS
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE as PROFILE
from tools.audit_natural_rest import passive_window, release_record


def passive():
    return dict(raw=list(FOLD), retained_goal_raw=list(RETAINED), torque=[0]*6,
                all_six_torque_off=True, profile_sha256=PROFILE, proof_class="physical_read_only",
                physical_leader_opened=False, register_writes_sent=0, motion_commands_sent=0,
                joints=list(ROBOT_JOINTS), port="fixture")


def test_rest_is_observation_only_even_with_aligned_goals():
    for goals in (RETAINED, FOLD):
        row = dict(passive(), retained_goal_raw=list(goals))
        before = deepcopy(row)
        status = df.natural_rest_observation(row, PROFILE)
        assert row == before and status["exact_pose_match"]
        assert status["measured_minus_reference_counts"] == [0]*6
        assert not status["hardware_authority"]
        assert "support_verified" not in status
        assert not status["powered_start_qualified"]
    for i in range(6):
        row = passive()
        row["raw"][i] -= 1
        status = df.natural_rest_observation(row, PROFILE)
        assert "support_verified" not in status
        assert not status["exact_pose_match"] and status["measured_minus_reference_counts"][i] == -1


@pytest.mark.parametrize("change", [
    {"profile_sha256": "different"}, {"motion_commands_sent": False}, {"register_writes_sent": 1},
    {"torque": [1,1,0,0,0,0]}, {"physical_leader_opened": True}, {"all_six_torque_off": False},
    {"proof_class": "simulation"}, {"raw": list(FOLD[:-1])}, {"retained_goal_raw": None},
    {"joints": list(reversed(ROBOT_JOINTS))},
])
def test_rest_rejects_unverified_observation(change):
    assert df.natural_rest_observation(dict(passive(), **change), PROFILE) is None
    assert df.natural_rest_observation(passive(), sync_route.MEASURED_FOLLOWER_PROFILE) is None


def test_observation_window_is_not_a_release():
    samples = [[t, passive()] for t in [1., 2., 3., 4.]]
    assert passive_window(samples)["exact_pose_matches"] == 4
    samples[1][1]["raw"][2] += 1
    samples[2][1]["retained_goal_raw"][2] -= 1
    result = passive_window(samples)
    assert result["exact_pose_matches"] == 3 and result["peak_range_counts"][2] == 1
    assert not result["unchanged_goals"]
    assert release_record({"after": passive()})["status"] == "no_release"
    samples[1][0] = 1.
    with pytest.raises(ValueError, match="chronology"):
        passive_window(samples)
    samples[1][0] = 2.
    samples[1][1]["torque"][1] = 1
    with pytest.raises(ValueError, match="Unverified"):
        passive_window(samples)


def test_zero_write_inspection_needs_no_supplied_pose(tmp_path, monkeypatch, capsys):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(SAMPLE_CAL))
    profile = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(sync_route, "RECALIBRATED_FOLLOWER_PROFILE", profile)
    monkeypatch.setattr(teleop_recording, "_calibration_paths", lambda: {"follower": path})
    monkeypatch.setattr(sync_session, "exclusive_session", lambda root: nullcontext())
    monkeypatch.setattr(df, "follower_endpoint", lambda: ("fixture", profile))
    monkeypatch.setattr(df, "read_follower_passive", lambda port: dict(passive(), profile_sha256=profile))
    monkeypatch.setattr(df, "make_digital_gateway", lambda: pytest.fail("unexpected gateway"))
    args = ["--directory", str(tmp_path)]
    assert df.main([*args, "--read-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["matches_anchor"] is None
    preview = report["power_transition"]
    assert preview["natural_rest"]["exact_pose_match"]
    assert preview["alignment"]["state"] == "goal_mismatch"
    assert preview["rest_geometry"] is not None and not preview["hardware_authority"]
    summary = robot_bench._housing_summary(preview)
    assert summary.startswith("Parked pose matches reference | ")
    assert "support" not in summary.lower()
    assert "Modeled wrist margin" in summary
    for mode in [[], ["--execute"]]:
        with pytest.raises(SystemExit) as error:
            df.main([*args, *mode])
        assert error.value.code == 2


def test_production_fold_blocks_stale_without_sync_and_blocks_strict_route(monkeypatch):
    gateway, bus, follower, clock = fixture(monkeypatch, FOLD, RETAINED)
    with pytest.raises(PhysicalGatewayError, match="six counts") as err:
        gateway.arm_digital_leader(route=sync_route.SyncRoute(PROFILE),
                                   expected_start_raw=FOLD, preview_retained_raw=RETAINED)
    assert err.value.details["activation_attempted"] is False
    assert not bus.log and not follower.commands and fx.all_off(bus)

    gateway2, bus2, follower2, _ = fixture(monkeypatch, FOLD, FOLD)
    with pytest.raises(PhysicalGatewayError, match="clearance") as err2:
        gateway2.arm_digital_leader(
            route=sync_route.SyncRoute(PROFILE, allow_folded_rest_departure=False),
            expected_start_raw=FOLD, preview_retained_raw=FOLD,
        )
    assert err2.value.details["activation_attempted"] is False
    assert not bus2.log and not follower2.commands and fx.all_off(bus2)


def test_first_reply_can_hide_partial_engagement(monkeypatch):
    # Two in-memory histories. No robot start and no writes, even on the mock.
    # The same host observation can follow different electrical transients.
    gateway, bus, _, clock = fixture(monkeypatch, FOLD, RETAINED)
    gateway._connect_torque_off(passive=True)
    seen = []
    try:
        for early in (ALL, (1, 1, 0, 0, 0, 0)):
            bus.state["Torque_Enable"] = fx.bank(early)
            bus.state["Goal_Position"] = fx.bank(FOLD)
            clock.sleep(.005)
            bus.state["Torque_Enable"] = fx.bank(ALL)
            seen.append((gateway._checked_torque_bank({}),
                         gateway._checked_startup_raw_bank({}, "Goal_Position"),
                         gateway._checked_startup_raw_bank({}, "Present_Position")))
        assert seen[0] == seen[1] == (fx.bank(ALL), fx.bank(FOLD), fx.bank(FOLD))
    finally:
        bus.state["Torque_Enable"] = fx.bank([0]*6)
        gateway.close()
    assert fx.all_off(bus) and not bus.log


def test_output_inhibited_controller_register_matrix(monkeypatch):
    # Hypothetical bench fixture with a separate motor output inhibit. The
    # installed STS3215 has no verified equivalent. Only the goal and flag
    # latches behind that isolation are varied. No output is ever requested.
    gateway, bus, follower, clock = fixture(monkeypatch, FOLD, RETAINED)
    gateway._connect_torque_off(passive=True)
    try:
        saved = gateway._checked_startup_raw_bank({}, "Goal_Position")
        measured = gateway._checked_startup_raw_bank({}, "Present_Position")
        assert all(saved[j] != measured[j] for j in ROBOT_JOINTS)
        masks = list(product((0, 1), repeat=6))
        coherent = stale_enabled = 0
        for delivered, flags in product(masks, repeat=2):
            bus.state["Torque_Enable"] = fx.bank(flags)
            bus.state["Goal_Position"] = {
                j: measured[j] if ok else saved[j] for j, ok in zip(ROBOT_JOINTS, delivered, strict=True)
            }
            bits = gateway._checked_torque_bank({})
            echoed = gateway._checked_startup_raw_bank({}, "Goal_Position")
            stale_enabled += any(bits[j] and echoed[j] != measured[j] for j in ROBOT_JOINTS)
            coherent += bits == fx.bank(ALL) and echoed == measured
        assert coherent == 1 and stale_enabled == 4096 - 3**6
    finally:
        bus.state["Torque_Enable"] = fx.bank([0]*6)
        gateway.close()
    assert not bus.log and not follower.commands and fx.all_off(bus)


@pytest.mark.parametrize("fault", ["lost_goal_reply", "incomplete_position", "late_and_drifted"])
def test_bad_feedback_at_recorded_fold_never_triggers_recovery(monkeypatch, fault):
    gateway, bus, follower, clock = fixture(monkeypatch, FOLD, RETAINED)
    read = bus.sync_read
    faults = []

    def inject(register, **kwargs):
        values = read(register, **kwargs)
        if register == "Goal_Position" and fault == "lost_goal_reply":
            faults.append(register)
            raise TimeoutError("no reply")
        if register == "Present_Position":
            if fault == "incomplete_position":
                faults.append(register)
                del values["elbow_flex"]
            elif fault == "late_and_drifted":
                faults.append(register)
                clock.sleep(.15)
                bus.shift([0, 0, -1, 0, 0, 0])
        return values

    monkeypatch.setattr(bus, "sync_read", inject)
    with pytest.raises(PhysicalGatewayError) as failure:
        gateway.arm_digital_leader(route=sync_route.SyncRoute(PROFILE),
                                   expected_start_raw=FOLD, preview_retained_raw=RETAINED)
    assert failure.value.details["activation_attempted"] is False
    assert len(faults) == 1 and fx.all_off(bus)
    assert not bus.log and not follower.commands
