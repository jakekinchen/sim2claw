"""Intermediate observations are evidence even if the final bank looks clean."""

import pytest

import test_digital_follower as fx
from sim2claw.physical_gateway import PhysicalGatewayError, ROBOT_JOINTS


@pytest.mark.parametrize("fault", ["one_bad_bank", "stale_diagnostics", "stale_at_dispatch",
                                   "clock_reversal", *ROBOT_JOINTS])
def test_passive_excursion_then_recovery_never_enables(monkeypatch, fault):
    gateway, bus, follower, _, clock = fx.build(monkeypatch)
    read = bus.sync_read
    block = bus.packet_handler.readTxRx
    fired = []

    def sample(register, **kwargs):
        values = read(register, **kwargs)
        trace = gateway.arm_goal_readback
        if trace and not fired and register == "Present_Position":
            if fault == "one_bad_bank":
                values["elbow_flex"] += 1
                fired.append(fault)
            if fault == "stale_at_dispatch" and len(trace["phases"][0].get("loaded_axes", [])) == 6:
                clock.sleep(.055)
                fired.append(fault)
        return values

    def diagnostic(port, servo_id, address, length):
        data, result, error = block(port, servo_id, address, length)
        if not any(bus.state["Torque_Enable"].values()):
            if fault == ROBOT_JOINTS[servo_id - 1]:
                data[0] ^= 1
                fired.append(fault)
            elif servo_id == 3 and fault in ("stale_diagnostics", "clock_reversal", "stale_at_dispatch"):
                clock.sleep({"stale_diagnostics": .12, "clock_reversal": -.001, "stale_at_dispatch": .055}[fault])
                if fault != "stale_at_dispatch":
                    fired.append(fault)
        return data, result, error

    monkeypatch.setattr(bus, "sync_read", sample)
    monkeypatch.setattr(bus.packet_handler, "readTxRx", diagnostic)
    with pytest.raises(PhysicalGatewayError, match="changed|Stale or invalid startup") as error:
        gateway.arm_digital_leader(route=fx.ROUTE, expected_start_raw=fx.PARK)
    assert fired == [fault] and error.value.details["activation_attempted"] is False
    assert fx.all_off(bus) and not bus.log and not follower.commands


@pytest.mark.parametrize("fault", ["travel", "pending", "stale", "late_goal"])
def test_loaded_diagnostic_fault_releases_before_lock(monkeypatch, fault):
    gateway, bus, follower, _, clock = fx.build(monkeypatch)
    block, read = bus.packet_handler.readTxRx, bus.sync_read
    fired = []

    def sample(register, **kwargs):
        if fault == "late_goal" and register == "Goal_Position" and all(bus.state["Torque_Enable"].values()):
            clock.sleep(.11)
            fired.append(fault)
        return read(register, **kwargs)

    def diagnostic(port, servo_id, address, length):
        data, result, error = block(port, servo_id, address, length)
        if servo_id == 3 and all(bus.state["Torque_Enable"].values()) and fault != "late_goal":
            if fault == "travel":
                data[:2] = (fx.PARK[2] + 9).to_bytes(2, "little")
            elif fault == "pending":
                data[8] = 1
            else:
                clock.sleep(.11)
            fired.append(fault)
        return data, result, error

    monkeypatch.setattr(bus, "sync_read", sample)
    monkeypatch.setattr(bus.packet_handler, "readTxRx", diagnostic)
    with pytest.raises(PhysicalGatewayError, match="travelled|pending|Stale or invalid startup") as error:
        gateway.arm_digital_leader(route=fx.ROUTE, body_travel_limit_degrees=.65)
    assert fired == [fault] and error.value.details["activation_attempted"]
    assert not error.value.details["settle"] and not follower.commands and fx.all_off(bus)
    assert bus.log[:2] == ["write Torque_Enable=1", "write Torque_Enable=0"]
    assert error.value.details["startup_abort_release"]["all_off_verified"]
