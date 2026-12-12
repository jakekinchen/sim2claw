"""Bounded retained-goal observation for the assembled SO-101 shoulder at park."""

from contextlib import contextmanager
from math import isfinite
import signal

from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS, _announce_release_panic

SERVO_ID = 2
INDEX = SERVO_ID - 1
JOINT = "shoulder_lift"
IDS = tuple(range(1, 7))
ANCHOR = (2043, 1085, 2887, 1205, 3561, 2045)
GOALS = (2043, 1085, 2874, 1204, 3560, 2045)
CAPS = (1000, 1000, 1000, 1000, 1000, 500)
CAP = 50
LIMITED = (1000, CAP, 1000, 1000, 1000, 500)
OFF = (0, 0, 0, 0, 0, 0)
ACTIVE = (0, 1, 0, 0, 0, 0)
PROFILE = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"
FIRMWARE = (3, 9)
CORRIDOR = (1053, 1117)
TRIP_COUNTS = 12
PEER_TRIP_COUNTS = 1
ACTIVE_SECONDS = 0.75
OBSERVE_SECONDS = 0.30
RELEASE_RESERVE_SECONDS = 0.25
RELEASE_PRIMARY_SECONDS = 0.045
RELEASE_PEER_SECONDS = 0.018
RELEASE_READ_SECONDS = 0.045
RELEASE_ALERT_SECONDS = 0.015
ACTIVATION_BOUNDARY_SECONDS = 0.10
POST_RELEASE_SAMPLES = 20
POST_RELEASE_INTERVAL_SECONDS = 0.025
CAMERA_IDS = frozenset({"innomaker_312", "innomaker_833", "logitech_overhead"})
CAMERA_MAX_AGE = 0.25

# Feetech protocol 0 instructions and STS3215 register intervals used by this
# procedure, the stopped connection handshake and its calibration check.
_SYNC_READS = ((33, 1), (40, 1), (41, 1), (42, 2), (44, 2), (46, 2), (48, 2), (56, 2))
_UNICAST_READS = ((0, 1), (1, 1), (3, 2), (9, 2), (11, 2), (16, 2), (31, 2), (56, 15))


def _require(condition, message):
    if not condition:
        raise PhysicalGatewayError(message)


def _packet(fields):
    return (255, 255, *fields, ~sum(fields) & 255)


def frame_allowed(frame, phase):
    """Admit exact checksummed frames, with each hazardous write gated by phase."""
    frame = tuple(frame)
    if (len(frame) < 6 or frame[:2] != (255, 255)
            or not all(type(value) is int and 0 <= value <= 255 for value in frame)
            or len(frame) != frame[3] + 4 or frame != _packet(frame[2:-1])):
        return False
    servo_id, _, op, *params = frame[2:-1]
    params = tuple(params)
    if op == 0x82:
        return servo_id == 0xFE and params[:2] in _SYNC_READS and params[2:] == IDS
    if servo_id not in IDS:
        return False
    if op == 1:
        return not params
    if op == 2:
        return params in _UNICAST_READS
    if op != 3:
        return False
    if params == (40, 0):
        return phase in ("opening", "release", "closing")
    if params == (55, 0):  # The stopped connect and close helpers also clear Lock.
        return phase in ("opening", "closing")
    return servo_id == SERVO_ID and (
        (phase == "enable" and params == (40, 1))
        or (phase == "stage" and params == (48, CAP, 0))
        or (phase == "restore" and params == (48, CAPS[INDEX] & 255, CAPS[INDEX] >> 8))
    )


@contextmanager
def _deadline(clock, end):
    """Use a real main-thread timer as serial operations can block in the SDK."""
    _require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "Another host timer is running.")

    def expired(_signum, _frame):
        raise TimeoutError("ID2 host deadline expired.")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        remaining = end - clock()
        if remaining <= 0:
            expired(None, None)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
        if clock() >= end:
            expired(None, None)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _bank(bus, name):
    values = bus.sync_read(name, normalize=False, num_retry=0)
    _require(set(values) == set(ROBOT_JOINTS) and all(type(value) is int for value in values.values()),
             f"Invalid {name} bank readback.")
    return tuple(values[joint] for joint in ROBOT_JOINTS)


def execute(gateway, *, clearance_guard, activation_gate, bus_check, panic=_announce_release_panic):
    """Own one stopped gateway session, monitor one explicit enable, then release.

    The caller binds the physical follower, workcell cameras and current operator
    authority. `activation_gate` verifies and consumes that authority immediately
    before the only possible enable. A digital leader keeps the physical leader
    outside the procedure. This returns a report even on a partial activation.
    """
    _require(gateway.exclusive_bus and gateway.require_initial_follower_torque_off
             and not (gateway.configure_devices or gateway.connected or gateway.bus_pair_owned
                      or gateway.torque_enabled or gateway.goal_write_may_have_armed)
             and getattr(gateway.leader.bus, "in_process_command_source", False) is True
             and gateway.identity.follower_calibration_sha256 == PROFILE,
             "ID2 requires a disconnected, exclusive, stopped gateway with the reviewed calibration and a digital leader.")
    _require(all(callable(check) for check in (clearance_guard, activation_gate, bus_check, panic)),
             "ID2 requires camera, authority, bus and cutoff callbacks.")
    bus = gateway.follower.bus
    _require(not bus.is_connected, "Follower transport must start disconnected.")
    port = bus.port_handler
    transmit = port.writePort
    clock = gateway.clock
    release = {"after": [], "attempts": [], "immediate_all_off": False, "all_off_sampled": False}
    report = {"joint": JOINT, "status": "refused_before_power", "errors": [], "stopped": [], "samples": [],
              "release": release, "enable_attempts": 0, "position_write_attempts": 0, "write_frames": [],
              "rejected_frames": [], "minimum_delta_counts": [0] * 6, "maximum_delta_counts": [0] * 6}
    phase = "binding"
    staged = False
    baseline_voltage = None

    def fault(label, error):
        report["errors"].append(f"{label}: {type(error).__name__}: {error}")
        if (details := getattr(error, "details", None)) is not None:
            report.setdefault("failure_details", []).append({"phase": label, "details": details})

    def guarded_transmit(packet):
        nonlocal phase
        frame = tuple(packet)
        if not frame_allowed(frame, phase):
            report["rejected_frames"].append({"host_s": clock(), "phase": phase, "frame": frame})
            raise PhysicalGatewayError("Serial frame refused by the ID2 retained-goal allowlist.")
        if frame[4] == 3:
            if phase == "enable":
                _require(clock() - report["activation_boundary"]["host_start_s"] <= ACTIVATION_BOUNDARY_SECONDS,
                         "The live stopped-state check expired before the enable reached transport.")
                fresh(report["cameras_at_activation"])
            row = {"host_s": clock(), "phase": phase, "packet": frame}
            report["write_frames"].append(row)
            if phase == "enable":
                phase = "powered"  # Consume permission before the transport can partially write.
                report.update(enable_attempts=1, enable_host_s=row["host_s"])
                gateway.goal_write_may_have_armed = True
            elif phase in ("stage", "restore"):
                phase = "stopped"
            try:
                row["bytes_written"] = transmit(list(frame))
                return row["bytes_written"]
            finally:
                row["host_end_s"] = clock()
        return transmit(list(frame))

    def fresh(stamps):
        now = clock()
        _require(set(stamps) == CAMERA_IDS and all(type(t) in (int, float) and isfinite(t)
                                                  and 0 <= now - t <= CAMERA_MAX_AGE for t in stamps.values()),
                 "A workcell camera frame is missing, future-dated or stale.")
        return dict(stamps)

    def read_bank(row, field, register):
        row[field + "_host_start_s"] = clock()
        row[field] = _bank(bus, register)
        row[field + "_host_end_s"] = clock()
        return row[field]

    def travel(raw, *, initial=False):
        delta = [value - anchor for value, anchor in zip(raw, ANCHOR, strict=True)]
        for i, value in enumerate(delta):
            report["minimum_delta_counts"][i] = min(value, report["minimum_delta_counts"][i])
            report["maximum_delta_counts"][i] = max(value, report["maximum_delta_counts"][i])
        if initial and raw != ANCHOR:
            return f"Stopped position differs from the exact park: {raw}."
        for i, value in enumerate(delta):
            limit = TRIP_COUNTS if i == INDEX else PEER_TRIP_COUNTS
            if abs(value) >= limit:
                return f"{ROBOT_JOINTS[i]} exceeded the {limit}-count trip threshold: {value:+d}."
        return None

    def observe(rows, *, powered=False, initial=False, caps=LIMITED, post=False):
        row = {"host_start_s": clock(), "motors": [], "faults": []}
        rows.append(row)
        expected = ACTIVE if powered else OFF
        try:
            mask = read_bank(row, "torque", "Torque_Enable")
            _require(mask == expected, f"Unexpected follower torque mask {mask}.")
            raw = read_bank(row, "raw", "Present_Position")
            if error := travel(raw, initial=initial):
                row["faults"].append(error)
                _require(post, error)  # During activation stop as soon as the encoder bank trips.
            goals = read_bank(row, "goals", "Goal_Position")
            measured_caps = read_bank(row, "caps", "Torque_Limit")
            if goals != GOALS or measured_caps != caps:
                row["faults"].append("A stored goal or output limit changed.")
                _require(post, row["faults"][-1])
            for i, joint in enumerate(ROBOT_JOINTS):
                motor = gateway.read_motor_diagnostic_block(joint)
                row["motors"].append(motor)
                driven = powered and i == INDEX
                delta = motor["position_raw"] - ANCHOR[i]
                report["minimum_delta_counts"][i] = min(delta, report["minimum_delta_counts"][i])
                report["maximum_delta_counts"][i] = max(delta, report["maximum_delta_counts"][i])
                if abs(delta) >= (TRIP_COUNTS if i == INDEX else PEER_TRIP_COUNTS):
                    row["faults"].append(f"{joint} diagnostic encoder tripped at {delta:+d} counts.")
                inactive_shoulder_releasing = post and i == INDEX
                current_ok = abs(motor["current_raw"]) <= 50 if driven else motor["current_raw"] == 0
                if (motor["status"] or motor["data"][8] or not current_ok
                        or motor["temperature_c"] >= 50 or not 10.5 <= motor["voltage_volts"] <= 12.6
                        or (baseline_voltage is not None and motor["voltage_volts"] <= baseline_voltage[i] - .5)
                        or abs(motor["load_raw"]) > (CAP if driven else 0)
                        or (not driven and not inactive_shoulder_releasing
                            and (motor["moving"] or motor["velocity_raw"]))
                        or (initial and motor["position_raw"] != ANCHOR[i])):
                    row["faults"].append(f"{joint} health, pending command or stopped-state check failed.")
                target = int.from_bytes(bytes(motor["data"][11:13]), "little")
                if not driven and not inactive_shoulder_releasing and target != motor["position_raw"]:
                    row["faults"].append(f"{joint} has an unexpected feedback target.")
                if driven and target != ANCHOR[INDEX]:
                    row["faults"].append(f"{joint} changed its effective target.")
                _require(post or not row["faults"], row["faults"][-1] if row["faults"] else "")
            second_mask = read_bank(row, "torque_after", "Torque_Enable")
            _require(second_mask == expected, f"Unexpected follower torque mask {second_mask}.")
            if powered:
                row["camera_stamps"] = fresh(clearance_guard())
            row["complete"] = True
            return row
        finally:
            row["host_end_s"] = clock()

    def release_once(label, end):
        nonlocal phase
        phase = "release"
        row = {"label": label, "host_start_s": clock(), "writes_returned": []}
        release["attempts"].append(row)

        def off(servo_id, timeout):
            try:
                with _deadline(clock, min(end, clock() + timeout)):
                    # Clear a failed SDK receive before sending the next addressed packet.
                    port.is_using = False
                    port.ser.reset_input_buffer()
                    bus.write("Torque_Enable", ROBOT_JOINTS[servo_id - 1], 0, normalize=False, num_retry=0)
                    row["writes_returned"].append(servo_id)
            except BaseException as error:
                fault(f"{label} ID {servo_id} torque-off", error)

        def all_off(field):
            try:
                with _deadline(clock, min(end, clock() + RELEASE_READ_SECONDS)):
                    port.is_using = False
                    port.ser.reset_input_buffer()
                    row[field] = _bank(bus, "Torque_Enable")
                    _require(row[field] == OFF, f"All-off readback failed: {row[field]}.")
                    row["all_off_host_s"] = clock()
                return True
            except BaseException as error:
                fault(f"{label} {field} readback", error)
                return False

        try:
            off(SERVO_ID, RELEASE_PRIMARY_SECONDS)
            if all_off("priority_torque"):
                return True
            warn_cutoff()
            for servo_id in (SERVO_ID, *(i for i in IDS if i != SERVO_ID)):
                off(servo_id, RELEASE_PEER_SECONDS)
            return all_off("defensive_torque")
        finally:
            phase = "stopped"
            row["host_end_s"] = clock()

    def warn_cutoff():
        if not release.get("panic_announced"):
            release["panic_announced"] = True
            try:
                with _deadline(clock, clock() + RELEASE_ALERT_SECONDS):
                    panic("Shoulder release is uncertain. Use the independent motor supply cutoff now.")
                release["panic_returned"] = True
            except BaseException as error:
                fault("cutoff notice", error)

    port.writePort = guarded_transmit
    end = None
    try:
        # Refuse an unavailable real timer before any communication or cap staging.
        with _deadline(clock, clock() + RELEASE_RESERVE_SECONDS):
            pass
        report["bus_check"] = bus_check(bus)
        report["cameras_before"] = fresh(clearance_guard())
        phase = "opening"
        gateway._connect_torque_off()
        phase = "stopped"
        _require(gateway.connected and gateway.bus_pair_owned, "Follower bus ownership was not established.")
        for index, joint in enumerate(ROBOT_JOINTS):
            entry = gateway.follower.calibration[joint]
            _require(entry.id == bus.motors[joint].id == IDS[index] and entry.drive_mode == 0
                     and entry.range_min <= ANCHOR[index] <= entry.range_max,
                     "Servo IDs or stopped calibration differ from the reviewed setup.")
        entry = gateway.follower.calibration[JOINT]
        _require(entry.range_min <= CORRIDOR[0] <= CORRIDOR[1] <= entry.range_max,
                 "Shoulder corridor is outside calibration.")
        report["firmware"] = tuple(bus.read(register, JOINT, normalize=False, num_retry=0)
                                   for register in ("Firmware_Major_Version", "Firmware_Minor_Version"))
        _require(report["firmware"] == FIRMWARE, "Unexpected shoulder firmware.")
        for register in ("Operating_Mode", "Acceleration", "Goal_Time", "Goal_Velocity"):
            _require(_bank(bus, register) == OFF, f"Unexpected follower {register}.")
        baseline = observe(report["stopped"], initial=True, caps=CAPS)
        baseline_voltage = [motor["voltage_volts"] for motor in baseline["motors"]]
        maximum = bus.read("Max_Torque_Limit", JOINT, normalize=False, num_retry=0)
        _require(type(maximum) is int and maximum == CAPS[INDEX], "Unexpected shoulder persistent output limit.")
        _require(_bank(bus, "Torque_Enable") == OFF, "Cap staging needs a fresh all-off readback.")
        staged = True  # A failed ACK leaves the actual cap uncertain until readback.
        phase = "stage"
        bus.write("Torque_Limit", JOINT, CAP, normalize=False, num_retry=0)
        phase = "stopped"
        boundary = observe(report["stopped"], initial=True)
        report["cap_staging"] = {"previous": CAPS[INDEX], "readback": boundary["caps"][INDEX]}
        with _deadline(clock, clock() + RELEASE_RESERVE_SECONDS):
            authority = activation_gate()
            _require(isinstance(authority, dict) and bool(authority), "Activation authority was not confirmed.")
            report["activation_gate"] = authority
            report["activation_boundary"] = observe(report["stopped"], initial=True)
            report["cameras_at_activation"] = fresh(clearance_guard())
            _require(not port.is_using, "The follower transport is busy.")
            port.ser.reset_input_buffer()
            _require(port.getBytesAvailable() == 0, "Unread input before the enable.")
        end = clock() + ACTIVE_SECONDS
        report["host_deadline_s"] = end
        with _deadline(clock, end - RELEASE_RESERVE_SECONDS):
            phase = "enable"
            packet = list(_packet((SERVO_ID, 4, 3, 40, 1)))
            reply, result, error = bus.packet_handler.txRxPacket(port, packet)
            report["enable_ack"] = {"packet": packet, "reply": reply, "result": result, "error": error,
                                    "host_s": clock()}
            _require(report["enable_attempts"] == 1 and result == 0 and error == 0
                     and tuple(reply) == _packet((SERVO_ID, 2, 0)), "Uncertain or invalid ID2 enable ACK.")
            observe_until = report["enable_host_s"] + OBSERVE_SECONDS
            while True:
                observe(report["samples"], powered=True)
                remaining = observe_until - clock()
                if remaining <= 0:
                    break
                gateway.sleep(min(remaining, .01))
    except BaseException as error:
        fault("ID2 observation", error)
    finally:
        if gateway.bus_pair_owned and bus.is_connected:
            primary_end = end if end is not None else clock() + RELEASE_RESERVE_SECONDS
            release["immediate_all_off"] = release_once("priority", primary_end)
            if release["immediate_all_off"]:
                report["immediate_all_off_host_s"] = release["attempts"][-1]["all_off_host_s"]
                release["immediate_all_off_host_s"] = report["immediate_all_off_host_s"]
            else:
                warn_cutoff()
                release["fallback_all_off"] = release_once("fallback", clock() + RELEASE_RESERVE_SECONDS)
            verified_off = release["immediate_all_off"] or release.get("fallback_all_off")
            if verified_off and report["enable_attempts"]:
                for _ in range(POST_RELEASE_SAMPLES):
                    try:
                        with _deadline(clock, clock() + RELEASE_RESERVE_SECONDS):
                            row = observe(release["after"], post=True)
                        report["errors"].extend(f"post-release: {failure}" for failure in row["faults"])
                        gateway.sleep(POST_RELEASE_INTERVAL_SECONDS)
                    except BaseException as error:
                        fault("post-release readback", error)
                        warn_cutoff()
                        verified_off = release_once("post-release recovery", clock() + RELEASE_RESERVE_SECONDS)
                        break
                release["all_off_sampled"] = (len(release["after"]) == POST_RELEASE_SAMPLES
                                               and all(row.get("complete") for row in release["after"]))
                if release["all_off_sampled"]:
                    last = release["after"][-1]["motors"][INDEX]
                    if last["moving"] or last["velocity_raw"]:
                        report["errors"].append("The shoulder had not settled at the final torque-off sample.")
            if staged and verified_off:
                try:
                    with _deadline(clock, clock() + RELEASE_RESERVE_SECONDS):
                        port.is_using = False
                        _require(_bank(bus, "Torque_Enable") == OFF, "Cap restore needs a fresh all-off readback.")
                        before = _bank(bus, "Torque_Limit")
                        _require(before in (CAPS, LIMITED), "Cap restore found unexpected output limits.")
                        if before == LIMITED:
                            phase = "restore"
                            bus.write("Torque_Limit", JOINT, CAPS[INDEX], normalize=False, num_retry=0)
                        phase = "stopped"
                        after = _bank(bus, "Torque_Limit")
                        _require(_bank(bus, "Torque_Enable") == OFF and after == CAPS,
                                 "Original full cap bank and torque-off were not verified after restore.")
                        report["cap_restore"] = {"previous": before[INDEX], "readback": after[INDEX], "caps": after}
                        report["terminal_goals"] = _bank(bus, "Goal_Position")
                        _require(report["terminal_goals"] == GOALS, "Retained goals changed during the session.")
                except BaseException as error:
                    fault("cap restore", error)
                    if not release_once("restore recovery", clock() + RELEASE_RESERVE_SECONDS):
                        warn_cutoff()
        phase = "closing"
        try:
            port.is_using = False
            gateway.close()
        except BaseException as error:
            fault("gateway close", error)
        finally:
            port.writePort = transmit
    report["peak_absolute_delta_counts"] = [max(abs(lo), abs(hi)) for lo, hi in
                                            zip(report["minimum_delta_counts"], report["maximum_delta_counts"], strict=True)]
    shoulder = [row["motors"][INDEX] for row in report["samples"] if len(row["motors"]) > INDEX]
    report["shoulder_response"] = {
        "diagnostic_count": len(shoulder),
        "drive_observed": any(motor["load_raw"] != 0 for motor in shoulder),
        "peak_absolute_drive_raw": max((abs(motor["load_raw"]) for motor in shoulder), default=None),
        "peak_absolute_current_raw": max((abs(motor["current_raw"]) for motor in shoulder), default=None),
        "peak_absolute_delta_counts": report["peak_absolute_delta_counts"][INDEX],
    }
    if report["enable_attempts"]:
        report["status"] = ("completed" if not report["errors"] and not report["rejected_frames"]
                            and any(row.get("complete") for row in report["samples"])
                            and release["immediate_all_off"] and release["all_off_sampled"]
                            and "cap_restore" in report else "fault")
    return report
