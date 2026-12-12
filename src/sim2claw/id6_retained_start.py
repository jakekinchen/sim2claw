"""One assembled gripper torque-enable observation against a retained goal."""

from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import time

from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "runs/sync-button/id6-retained-start-20261204"
REFERENCE = (ROOT / "runs/sync-button/pawn-follow-20261203/hardware-progress"
             / "manual-wrist-1796374071001113000/whole-arm-stationary/assembled"
             / "observation-1796439336053988000/before.json")
GEOMETRY = REFERENCE.with_name("id6-corridor.json")
CAMERA_CONFIG = ROOT / "configs/studio/sync_button_cameras.json"
CAMERA_HELPER = Path("/Applications/SO101SyncButton.app/Contents/Resources/so101-camera-recorder")
SCOPE = "assembled_id6_single_retained_goal_enable_cap50"
ANCHOR = (2043, 1085, 2874, 1205, 3560, 2045)
GOALS = (1983, 928, 3060, 933, 3566, 2051)
CAPS = (1000, 1000, 1000, 1000, 1000, 500)
LIMITED = (*CAPS[:-1], 50)
OFF = (0, 0, 0, 0, 0, 0)
ACTIVE = (*OFF[:-1], 1)
CORRIDOR = (2044, 2053)
JOINT = "gripper"
FIRMWARE = [3, 9]
ACTIVE_SECONDS = .75
OBSERVE_SECONDS = .30
RELEASE_RESERVE_SECONDS = .15
CAMERA_MAX_AGE = .25
PROFILE = "5f8357c4370b2dca98c48b063b6f702144cb3f2a56176c44c4e366e49c85bb88"
CAMERA_IDS = frozenset({"innomaker_312", "innomaker_833", "logitech_overhead"})


def require(condition, message):
    if not condition:
        raise PhysicalGatewayError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bindings():
    geometry = json.loads(GEOMETRY.read_bytes())
    require(geometry.get("all_passed") is True and geometry.get("geometry_only") is True
            and geometry.get("raw") == list(ANCHOR) and geometry.get("retained_goals") == list(GOALS)
            and geometry.get("jaw_corridor") == list(CORRIDOR)
            and geometry.get("calibrated_profile_sha256") == PROFILE,
            "Geometry evidence does not cover this exact retained-goal corridor.")
    clearance = json.loads((DIRECTORY / "clearance-evidence.json").read_bytes())
    require(clearance.get("scope") == SCOPE and clearance.get("geometry_sha256") == digest(GEOMETRY)
            and clearance.get("jaw_corridor_raw") == list(CORRIDOR)
            and all(isinstance(clearance.get(key), str) and clearance[key].strip()
                    for key in ("opening_and_release_basis", "visibility_and_cable_basis")),
            "Separate current-workcell clearance evidence is missing.")
    paths = {
        "trial": Path(__file__), "runner": DIRECTORY / "run_id6.py",
        "gateway": ROOT / "src/sim2claw/physical_gateway.py",
        "session": ROOT / "src/sim2claw/sync_session.py",
        "preflight": ROOT / "src/sim2claw/teleop_recording.py",
        "camera_runner": ROOT / "src/sim2claw/sync_capture.py",
        "camera_config": CAMERA_CONFIG, "camera_helper": CAMERA_HELPER,
        "reference": REFERENCE, "geometry": GEOMETRY, "requirements": ROOT / "uv.lock",
        "clearance_review": DIRECTORY / "clearance-evidence.json",
    }
    from scservo_sdk import PortHandler
    from scservo_sdk.group_sync_read import GroupSyncRead
    from scservo_sdk.protocol_packet_handler import protocol_packet_handler
    from lerobot.motors.feetech import tables
    from lerobot.motors.feetech.feetech import FeetechMotorsBus
    from lerobot.motors.motors_bus import SerialMotorsBus
    from inspect import getfile

    paths.update(sdk_port=Path(getfile(PortHandler)), sdk_packet=Path(getfile(protocol_packet_handler)),
                 sdk_group_read=Path(getfile(GroupSyncRead)), feetech=Path(getfile(FeetechMotorsBus)),
                 feetech_tables=Path(getfile(tables)), bus=Path(getfile(SerialMotorsBus)))
    return {
        "sha256": {name: digest(path) for name, path in paths.items()},
        "anchor": list(ANCHOR), "retained_goals": list(GOALS), "original_caps": list(CAPS),
        "cap": 50, "gripper_corridor": list(CORRIDOR), "peer_drift_counts": 0,
        "host_deadline_s": ACTIVE_SECONDS, "observation_s": OBSERVE_SECONDS,
        "follower_profile_sha256": PROFILE,
    }


def read_authority(*, now=None):
    pin = (DIRECTORY / "authorized-review.sha256").read_text().strip()
    review_bytes = (DIRECTORY / "independent-review.json").read_bytes()
    operator_bytes = (DIRECTORY / "operator-confirmation.json").read_bytes()
    review, operator = json.loads(review_bytes), json.loads(operator_bytes)
    require(pin == sha256(review_bytes).hexdigest()
            and review.get("approved") is True and review.get("scope") == SCOPE
            and all(isinstance(review.get(key), str) and review[key].strip()
                    for key in ("reviewer", "decision_id"))
            and review.get("bindings") == bindings(), "Independent review does not bind this exact trial.")
    approved_at = datetime.fromisoformat(review["reviewed_utc"])
    confirmed_at = datetime.fromisoformat(operator["confirmed_utc"])
    now = now or datetime.now(UTC)
    require(approved_at.utcoffset() is not None and confirmed_at.utcoffset() is not None
            and approved_at <= confirmed_at <= now and (now - confirmed_at).total_seconds() <= 60
            and operator.get("scope") == SCOPE and operator.get("approved_review_sha256") == pin
            and operator.get("at_working_independent_supply_switch") is True
            and operator.get("hands_and_cables_clear") is True
            and operator.get("current_opening_and_release_corridor_clear") is True
            and operator.get("jaws_empty_and_pink_material_secure_or_removed") is True
            and isinstance(operator.get("confirmation_source"), str)
            and operator["confirmation_source"].strip(), "Fresh operator confirmation at the cutoff is required.")
    return {"review_sha256": pin, "operator_sha256": sha256(operator_bytes).hexdigest()}


def claim(path, value):
    """Consume this trial before changing any settings, even on interruption."""
    with path.open("x") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def host_deadline(clock, deadline):
    require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "Another host timer is active.")

    def expired(_signum, _frame):
        raise TimeoutError("ID6 host deadline reached. Use the independent cutoff if release is uncertain.")

    handler = signal.signal(signal.SIGALRM, expired)
    try:
        remaining = deadline - clock()
        require(remaining > 0, "The host deadline already passed.")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)


def _bank(bus, name):
    values = bus.sync_read(name, normalize=False, num_retry=0)
    require(set(values) == set(ROBOT_JOINTS) and all(type(v) is int for v in values.values()),
            f"Invalid {name} readback.")
    return tuple(values[joint] for joint in ROBOT_JOINTS)


def _send_enable(bus, report, clock):
    port = bus.port_handler
    require(not port.is_using, "The follower transport is busy.")
    port.ser.reset_input_buffer()
    require(port.getBytesAvailable() == 0, "Unread input before the enable.")
    # Exactly one Feetech WRITE, ID 6, address 40, value 1. The SDK fills checksum.
    packet = [0xff, 0xff, 6, 4, 3, 40, 1, 0]
    report["enable_attempts"] = 1
    report["enable_host_s"] = clock()
    rx, result, error = bus.packet_handler.txRxPacket(port, packet)
    report.update(enable_packet=packet, enable_reply=rx, enable_result=result, enable_error=error,
                  ack_completed_host_s=clock())
    require(result == 0 and error == 0 and rx == [0xff, 0xff, 6, 2, 0, 0xf7],
            "Uncertain or invalid ID6 enable acknowledgement.")
    # The status packet carries no transaction ID. It is not an activation witness.
    report["enable_ack_shape_valid"] = True


def execute(gateway, *, authority, clearance_guard):
    """Read only while powered, except for the single enable and priority release."""
    require(gateway.connected and gateway.exclusive_bus and gateway.bus_pair_owned
            and gateway.require_initial_follower_torque_off and not gateway.configure_devices
            and not gateway.torque_enabled and not gateway.goal_write_may_have_armed,
            "ID6 requires the connected, exclusively owned, stopped gateway.")
    require(gateway.identity.follower_calibration_sha256 == PROFILE, "Follower calibration changed.")
    require(read_authority() == authority, "Authority changed before ID6 preflight.")
    require(json.loads((DIRECTORY / "one-shot" / "session-claim.json").read_bytes()) == authority,
            "The session lacks its one-shot claim.")
    bus = gateway.follower.bus
    report = {"enable_attempts": 0, "position_write_attempts": 0, "stopped": [], "samples": [], "errors": []}
    baseline_volts = None

    def cameras():
        stamps = clearance_guard()
        now = gateway.clock()
        require(set(stamps) == CAMERA_IDS and all(type(t) in (int, float) and 0 <= now-t <= CAMERA_MAX_AGE
                                                 for t in stamps.values()), "Missing or stale camera frame.")
        return stamps

    def sample(powered):
        torque = _bank(bus, "Torque_Enable")
        row = {"torque": torque, "host_s": gateway.clock()}
        (report["samples"] if powered else report["stopped"]).append(row)
        require(torque == (ACTIVE if powered else OFF), f"Unexpected follower torque mask {torque}.")
        require(_bank(gateway.leader.bus, "Torque_Enable") == OFF, "Unexpected leader torque.")
        row["retained_goals"] = _bank(bus, "Goal_Position")
        row["caps"] = _bank(bus, "Torque_Limit")
        require(row["retained_goals"] == GOALS and row["caps"] == LIMITED, "Retained goal or cap changed.")
        motors = [gateway.read_motor_diagnostic_block(joint) for joint in ROBOT_JOINTS]
        row.update(motors=motors, completed_s=gateway.clock())
        raw = tuple(m["position_raw"] for m in motors)
        row["raw"] = raw
        row["effective_goal_raw"] = [int.from_bytes(bytes(m["data"][11:13]), "little") for m in motors]
        require(raw[:-1] == ANCHOR[:-1] and (CORRIDOR[0] <= raw[-1] <= CORRIDOR[1] if powered else raw == ANCHOR),
                "ID6 or a passive joint exceeded its allowed travel.")
        require(all(m["data"][8] == 0 and m["status"] == 0 and abs(m["current_raw"]) <= 50
                    and m["temperature_c"] < 50 and 10.5 <= m["voltage_volts"] <= 12.6
                    and (baseline_volts is None or m["voltage_volts"] > baseline_volts[i] - .5)
                    and ((powered and i == 5 and abs(m["load_raw"]) <= 50)
                         or (not m["moving"] and not m["velocity_raw"] and not m["load_raw"]))
                    for i, m in enumerate(motors)), "Motor health, pending, speed or drive changed.")
        require(row["effective_goal_raw"][:5] == list(ANCHOR[:5])
                and row["effective_goal_raw"][5] in ((ANCHOR[5], GOALS[5]) if powered else (ANCHOR[5],)),
                "Unexpected feedback-target readback.")
        return motors

    try:
        for servo_id, joint in enumerate(ROBOT_JOINTS, 1):
            cal = gateway.follower.calibration[joint]
            require(cal.id == bus.motors[joint].id == servo_id and cal.drive_mode == 0
                    and cal.range_min <= ANCHOR[servo_id-1] <= cal.range_max,
                    "Invalid calibration or servo ordering.")
        cal = gateway.follower.calibration[JOINT]
        require((cal.range_min, cal.range_max) == (2023, 3497), "Unexpected ID6 opening calibration.")
        require(all(_bank(bus, name) == OFF for name in ("Operating_Mode", "Acceleration", "Goal_Time", "Goal_Velocity")),
                "Unexpected follower mode or profile.")
        cameras()
        baseline_volts = [m["voltage_volts"] for m in sample(False)]
        gateway.sleep(.05)
        require(read_authority() == authority, "Authority changed before ID6 enable.")
        claim(DIRECTORY / "one-shot" / "enable-claim.json", authority)
        sample(False)
        report["boundary_camera_stamps"] = cameras()
        deadline = gateway.clock() + ACTIVE_SECONDS
        observation_deadline = deadline - RELEASE_RESERVE_SECONDS
        report["host_deadline_s"] = deadline
        gateway.goal_write_may_have_armed = True  # Preserve uncertain partial activation state.
        try:
            with host_deadline(gateway.clock, observation_deadline):
                _send_enable(bus, report, gateway.clock)
                while True:
                    sample(True)
                    report["samples"][-1]["camera_stamps"] = cameras()
                    if gateway.clock() >= observation_deadline:
                        raise TimeoutError("Insufficient release reserve.")
                    if gateway.clock() - report["enable_host_s"] >= OBSERVE_SECONDS:
                        break
                    gateway.sleep(.01)
        except BaseException as error:
            report["errors"].append(f"Observation: {type(error).__name__}: {error}")
        finally:
            if report["enable_attempts"]:
                report["release_started_host_s"] = gateway.clock()
                with host_deadline(gateway.clock, deadline):
                    # A timed-out SDK call may leave its single-threaded busy bit set.
                    bus.port_handler.is_using = False
                    bus.port_handler.ser.reset_input_buffer()
                    bus.write("Torque_Enable", JOINT, 0, normalize=False, num_retry=0)
                    require(_bank(bus, "Torque_Enable") == OFF, "Immediate all-off readback failed.")
                    report["immediate_all_off_host_s"] = gateway.clock()
    except BaseException as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        if report["enable_attempts"] and "immediate_all_off_host_s" not in report:
            print("ID6 release unverified. Operator: use the independent supply cutoff now.",
                  file=sys.stderr, flush=True)
            try:
                # The activation is never retried. Make the first recovery write ID6-off.
                with host_deadline(gateway.clock, gateway.clock() + RELEASE_RESERVE_SECONDS):
                    bus.port_handler.is_using = False
                    bus.port_handler.ser.reset_input_buffer()
                    bus.write("Torque_Enable", JOINT, 0, normalize=False, num_retry=0)
                report["fallback_release_returned"] = True
            except BaseException as error:
                report["errors"].append(f"Fallback ID6 release: {type(error).__name__}: {error}")
        try:
            bus.port_handler.is_using = False
            gateway.close()
        except BaseException as error:
            report["errors"].append(f"Gateway close: {type(error).__name__}: {error}")
    observed = [sample for sample in report["samples"] if "raw" in sample]
    if observed:
        deltas = [sample["raw"][5] - ANCHOR[5] for sample in observed]
        report["gripper_motion"] = {
            "minimum_delta_counts": min(deltas), "peak_outward_delta_counts": max(deltas),
            "last_powered_delta_counts": deltas[-1],
            "effective_targets_observed": sorted({sample["effective_goal_raw"][5] for sample in observed}),
            "peak_absolute_drive_raw": max(abs(sample["motors"][5]["load_raw"]) for sample in observed),
        }
    return report
