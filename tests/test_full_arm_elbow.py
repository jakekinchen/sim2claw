"""Full-arm (six connected servos) elbow probe.

The elbow is the only servo written. The five other joints are passive,
torque-off peers that are verified against their own stored settings and
used as bus witnesses. These tests cover software guards only; they do not
certify physical motor behavior.
"""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from test_isolated_servo_read_only import FakePort
from test_reduced_arm_elbow import ReducedArmSerial
from sim2claw.physical_gateway import PhysicalGatewayError, probe_full_arm_elbow

PEERS = {
    1: ((721, 3448), 1094), 2: ((900, 3307), 305), 4: ((840, 3336), 1300),
    5: ((0, 4095), 1015), 6: ((2023, 3497), 97),
}


def _word(value):
    return value & 255, value >> 8


class FullArmSerial(ReducedArmSerial):
    def __init__(self):
        super().__init__()
        for peer, ((low, high), offset) in PEERS.items():
            if peer in (1, 2):
                continue
            memory = dict(self.memories[3])
            memory.update({5: peer, 9: _word(low)[0], 10: _word(low)[1], 11: _word(high)[0],
                           12: _word(high)[1], 31: _word(offset)[0], 32: _word(offset)[1],
                           56: _word(2100)[0], 57: _word(2100)[1]})
            self.memories[peer] = memory
        # The gripper ships with half the torque ceiling of the body servos.
        self.memories[6].update({16: 244, 17: 1, 48: 244, 49: 1})


@pytest.fixture
def full_adapter():
    port = FakePort()
    port.ser = FullArmSerial()
    port.isPacketTimeout = lambda: not port.ser.pending
    identity = SimpleNamespace(device="/dev/test-servo", serial_number="expected", vid=0x1A86, pid=0x55D3)
    with patch("serial.tools.list_ports.comports", return_value=[identity]), patch("scservo_sdk.PortHandler", return_value=port):
        yield port


def run_full(port, **kwargs):
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    return probe_full_arm_elbow(
        "/dev/test-servo", "expected", raw_limits=kwargs.pop("raw_limits", (818, 3026)),
        expected_homing_offset=-1781, peer_calibrations=kwargs.pop("peer_calibrations", dict(PEERS)),
        camera_guard=kwargs.pop("camera_guard", Mock()), clock=lambda: now[0], sleep=sleep, **kwargs)


def writes(port):
    return [p for p in port.ser.frames if p[4] == 3]


def test_hold_writes_only_the_elbow_and_witnesses_all_five_peers(full_adapter):
    before = {i: dict(m) for i, m in full_adapter.ser.memories.items() if i != 3}
    result = run_full(full_adapter, upstream_witness=True)
    assert result["status"] == "one_second_hold_completed", result.get("error")
    assert result["proof_class"] == "physical_full_arm_elbow_diagnostic"
    assert result["expected_connected_ids"] == [1, 2, 3, 4, 5, 6]
    assert all(p[2] == 3 for p in writes(full_adapter))
    hold = [r for r in result["upstream_witness_samples"] if r["stage"] == "hold"]
    # Bus neighbours first: upstream 2, downstream 4, then outward.
    assert [r["servo_id"] for r in hold[:6]] == [2, 4, 1, 5, 6, 2]
    assert {r["servo_id"] for r in result["upstream_witness_samples"] if r["stage"] == "after_first_stop"} == {1, 2, 4, 5, 6}
    assert set(result["passive_peers_after"]) == {1, 2, 4, 5, 6}
    assert {i: m for i, m in full_adapter.ser.memories.items() if i != 3} == before
    assert result["goal_writes"] == 1 and result["restoration"]["torque_off"] and result["port_closed"]


@pytest.mark.parametrize("offset", [-57, 57])
def test_small_step_is_allowed_and_bounded(full_adapter, offset):
    result = run_full(full_adapter, goal_offset_raw=offset, observation_seconds=3)
    assert result["status"] == "three_second_position_probe_completed", result.get("error")
    assert result["target_raw"] == 2000 + offset
    assert all(p[2] == 3 for p in writes(full_adapter))


@pytest.mark.parametrize("arguments", [
    {"goal_offset_raw": 58}, {"goal_offset_raw": -114}, {"observation_seconds": 4},
    {"upstream_witness": True, "goal_offset_raw": 57, "observation_seconds": 3},
    {"admission_only": 1},
    {"peer_calibrations": {1: PEERS[1], 2: PEERS[2]}},
    {"peer_calibrations": {**PEERS, 3: ((818, 3026), -1781)}},
])
def test_invalid_scope_never_opens_port(full_adapter, arguments):
    with pytest.raises(PhysicalGatewayError):
        run_full(full_adapter, **arguments)
    assert not full_adapter.is_open and not full_adapter.ser.frames


def test_elbow_outside_its_stored_limits_is_refused_without_any_write(full_adapter):
    # Reassembled with a different horn alignment: present position beyond stored maximum.
    full_adapter.ser.memories[3].update({56: _word(3878)[0], 57: _word(3878)[1]})
    result = run_full(full_adapter, upstream_witness=True)
    assert result["status"] == "aborted"
    assert result["error"] == "Present position is outside the stored position limits."
    assert result["error_details"]["position_raw"] == 3878
    assert result["error_details"]["stored_limits"] == [818, 3026]
    assert result["goal_writes"] == 0 and result["setting_writes"] == []
    assert not writes(full_adapter)
    # Torque enable was never written at all, so the fake holds no value for it.
    assert full_adapter.ser.memories[3].get(40, 0) == 0 and result["port_closed"]


@pytest.mark.parametrize("position,expected_status", [(2000, "admission_only_completed"), (3878, "aborted")])
def test_admission_only_never_writes(full_adapter, position, expected_status):
    full_adapter.ser.memories[3].update({56: _word(position)[0], 57: _word(position)[1]})
    result = run_full(full_adapter, admission_only=True, upstream_witness=True)
    assert result["status"] == expected_status, result.get("error")
    assert result["admission_only"] is True
    assert not writes(full_adapter)
    assert result["goal_writes"] == 0 and result["setting_writes"] == [] and result["shutdown_attempts"] == []
    assert set(result["passive_peers_before"]) == {1, 2, 4, 5, 6}
    assert result["port_closed"]


@pytest.mark.parametrize("fault", ["missing_distal", "gripper_limit_changed", "peer_torque_on", "peer_calibration", "peer_out_of_range"])
def test_wrong_topology_or_peer_state_rejects_without_writes(full_adapter, fault):
    serial = full_adapter.ser
    if fault == "missing_distal": del serial.memories[5]
    if fault == "gripper_limit_changed": serial.memories[6].update({48: 232, 49: 3})
    if fault == "peer_torque_on": serial.memories[4][40] = 1
    if fault == "peer_calibration": serial.memories[6][31] = 0
    if fault == "peer_out_of_range": serial.memories[6].update({56: _word(1500)[0], 57: _word(1500)[1]})
    result = run_full(full_adapter)
    assert result["status"] == "aborted", result
    assert result["goal_writes"] == 0 and not writes(full_adapter) and result["port_closed"]


@pytest.mark.parametrize("fault", ["lose_goal_ack", "voltage_fault", "corrupt_feedback", "reset_limit"])
def test_elbow_fault_releases_and_never_touches_peers(full_adapter, fault):
    setattr(full_adapter.ser, fault, True)
    result = run_full(full_adapter, upstream_witness=True)
    assert result["status"] == "aborted"
    assert result["goal_writes"] == full_adapter.ser.goal_count == 1
    assert full_adapter.ser.memories[3][40] == 0
    assert all(p[2] == 3 for p in writes(full_adapter))
    assert result["restoration"]["torque_off"] and result["port_closed"]
