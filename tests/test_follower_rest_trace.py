"""Real protocol parser and a fake USB device. Never open a serial port."""
from types import SimpleNamespace

import pytest
import scservo_sdk as scs

from sim2claw import physical_gateway as gateway
from test_isolated_servo_read_only import adapter  # noqa: F401


def run():
    return gateway.inspect_isolated_servo_read_only(
        "/dev/test-servo", "expected", candidate_ids=tuple(range(1, 7)),
        include_configuration=True, trace_rest=True,
    )


@pytest.fixture
def sensor(adapter, monkeypatch):
    port = adapter.ser
    port.extra_ids = {2, 3, 4, 5, 6}
    port.memory.update({42: 163, 43: 11, 56: 235, 57: 11, 67: 235, 68: 11})
    now = [2.]
    def sleep(delta):
        now[0] += delta
    def clock():
        sleep(.000001)
        return now[0]
    monkeypatch.setattr(gateway, "time", SimpleNamespace(monotonic=clock, sleep=sleep))
    send = port.write
    def respond(packet):
        port.memory[5] = packet[2]
        return send(packet)
    monkeypatch.setattr(port, "write", respond)
    return port


def test_closed_passive_trace_preserves_distinct_goals(sensor):
    result = run()
    trace = result["rest_trace"]
    assert trace["issue"] is None and not trace["hardware_authority"] and not trace["release_observed"]
    rows = trace["samples"]
    assert len(rows) == 121 and rows[-1]["end"] - rows[0]["end"] >= 3
    assert len(sensor.frames) == 42 + 12 * 121
    assert sensor.closed and result["port_closed"]
    assert sensor.frames == result["transmitted_packets"]
    assert all(p[4] in (1, 2) and 1 <= p[2] <= 6 for p in sensor.frames)
    for row in rows:
        assert [r["address"] for r in row["reads"]] == [40, 56] * 6
        assert row["reads"][4]["data"][2:4] == [163, 11]
        assert row["reads"][5]["data"][11:13] == [235, 11]


@pytest.mark.parametrize("fault,expected", [
    (40, "torque"), (42, "configuration"), (56, "position"), (64, "non-idle"),
    (65, "non-idle"), (66, "non-idle"), (67, "feedback"), (70, "larger"),
    ("late", "stale"), ("loss", "invalid reply"), ("bad_id", "invalid reply"),
])
def test_abort_on_first_anomaly_preserves_partial_wire_trace(sensor, fault, expected):
    send = sensor.write
    def inject(packet):
        if len(sensor.frames) != 42 + 12 + (4 if fault in (40, 42) else 5):
            return send(packet)
        assert packet[2] == 3
        if isinstance(fault, int):
            sensor.memory[fault] = 1
        if fault == "late":
            gateway.time.sleep(.101)
        result = send(packet)
        if fault == "loss":
            sensor.pending = b""
        if fault == "bad_id":
            wrong = [*sensor.pending[:2], 4, *sensor.pending[3:-1]]
            sensor.pending = bytes([*wrong, (~sum(wrong[2:])) & 255])
        return result
    sensor.write = inject
    result = run()
    trace = result["rest_trace"]
    assert expected in trace["issue"]
    assert len(trace["samples"]) == 2 and "end" not in trace["samples"][-1]
    assert len(sensor.frames) == 42 + 12 + len(trace["samples"][-1]["reads"])
    assert sensor.closed and result["port_closed"] and all(p[4] in (1, 2) for p in sensor.frames)


def test_active_inventory_never_starts_trace(sensor):
    sensor.memory[40] = 1
    result = run()
    assert "inventory" in result["rest_trace"]["issue"]
    assert not result["rest_trace"]["samples"] and sensor.closed and len(sensor.frames) == 42


@pytest.mark.parametrize("sustained", [False, True])
def test_one_count_always_fails_even_if_recovered(sensor, sustained):
    send = sensor.write

    def inject(packet):
        index = len(sensor.frames) - 42
        sensor.memory[69] = int(index == 17 or (sustained and index == 29))
        return send(packet)

    sensor.write = inject
    result = run()
    trace = result["rest_trace"]
    assert trace["issue"] and not trace["hardware_authority"]
    assert trace["current_events"][0] == dict(id=3, sweep=2, raw=1)
    assert all(p[4] in (1, 2) for p in sensor.frames) and sensor.closed
    if sustained:
        assert "sustained" in trace["issue"] and len(trace["samples"]) == 3
        assert "end" not in trace["samples"][-1]
    else:
        assert len(trace["samples"]) == 121 and len(trace["current_events"]) == 1
        assert trace["samples"][2]["reads"][5]["data"][13] == 0


def test_subset_never_opens(sensor):
    with pytest.raises(gateway.PhysicalGatewayError, match="inventory"):
        gateway.inspect_isolated_servo_read_only("/dev/test-servo", "expected", trace_rest=True)
    assert not sensor.frames


def test_packet_guard_remains_in_force_in_trace(sensor, monkeypatch):
    protocol = scs.PacketHandler(0)
    read = protocol.readTxRx
    def corrupt(port, motor, address, length):
        if len(sensor.frames) >= 42:
            return protocol.write1ByteTxRx(port, motor, 40, 1)
        return read(port, motor, address, length)
    monkeypatch.setattr(protocol, "readTxRx", corrupt)
    monkeypatch.setattr(scs, "PacketHandler", lambda _: protocol)
    result = run()
    assert "rejected a packet" in result["rest_trace"]["issue"]
    assert sensor.closed and len(sensor.frames) == 42 and all(p[4] in (1, 2) for p in sensor.frames)


@pytest.mark.parametrize("fault", [False, True])
def test_recording_summary_on_early_stop_and_full_window(sensor, tmp_path, monkeypatch, fault):
    import json
    from contextlib import nullcontext
    from hashlib import sha256
    from tools import record_follower_rest as recorder

    cal = tmp_path / "calibration.json"
    cal.write_text("{}")
    profile = sha256(cal.read_bytes()).hexdigest()
    monkeypatch.setattr(recorder, "PROFILE", profile)
    monkeypatch.setattr(recorder, "_calibration_paths", lambda: {"follower": cal})
    monkeypatch.setattr(recorder.df, "follower_endpoint", lambda: ("/dev/cu.usbmodemTEST", profile))
    monkeypatch.setattr(recorder, "exclusive_session", lambda root: nullcontext())
    monkeypatch.setattr(recorder, "subprocess", SimpleNamespace(run=lambda *a, **kw:
                        SimpleNamespace(returncode=1, stdout="", stderr="")))
    monkeypatch.setattr(recorder, "inspect_isolated_servo_read_only", lambda *a, **kw: run())
    send = sensor.write
    def inject(packet):
        if fault and len(sensor.frames) == 42 + 12 + 5:
            sensor.memory[69] = 2
        return send(packet)
    sensor.write = inject
    directory = tmp_path / "first"
    result = recorder.collect(directory)
    assert result["completed_sweeps"] == (1 if fault else 121)
    assert bool(result["issue"]) == fault
    assert not result["powered_start_attempted"] and not result["hardware_authority"]
    if fault:
        assert result["last_attempted_read"]["data"][13] == 2
    else:
        assert result["initial_goal_feedback_raw"] == [3051] * 6
        assert result["inventory"]["retained_goal_raw"] == [2979] * 6
    assert json.loads(json.dumps(result)) == json.loads((directory / "summary.json").read_text())
    with pytest.raises(FileExistsError):
        recorder.collect(directory)
