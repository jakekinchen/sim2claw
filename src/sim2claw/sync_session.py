"""Private stdin/stdout session for the SO101 Sync macOS app. Idle until Start."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from .gravity_lag import default_gravity_lag_model
from .physical_gateway import PhysicalGatewayError, ROBOT_JOINTS, SO101PhysicalGateway
from .sync_capture import Capture
from .sync_route import FOLDED_HOUSING_CONTACT_POSE, MEASURED_FOLLOWER_PROFILE, SyncRoute
from .teleop_recording import recorder_preflight, _gateway_identity

ROOT = Path(__file__).resolve().parents[2]
HEARTBEAT_TIMEOUT = 3.0
BENCH_ADAPTERS = {"leader_serial": "5B3D040641", "follower_serial": "5B3D044814"}
# Measured on the profiled follower in both the folded and open elbow rests.
PASSIVE_WRIST_REST_RAW = 925


class ReleaseRequested(Exception):
    pass


@contextlib.contextmanager
def exclusive_session(root):
    directory = root / "runs/sync-button"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "session.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another Sync window owns the arms. Stop it first."
            ) from exc
        yield


def make_gateway():
    preflight = recorder_preflight()
    identity = _gateway_identity(preflight)
    if not preflight["modes"]["physical_follower"]["ready"]:
        raise RuntimeError(preflight["modes"]["physical_follower"]["reason"])
    ports = [identity.leader_port, identity.follower_port]
    aliases = [
        p.replace("/cu.", "/tty.")
        for p in ports
        if Path(p.replace("/cu.", "/tty.")).exists()
    ]
    owner = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-t", *ports, *aliases],
        capture_output=True,
        text=True,
        timeout=3,
    )
    if owner.stdout.strip() or owner.returncode != 1 or owner.stderr.strip():
        raise RuntimeError(
            "Could not establish exclusive bus access. Close any other robot controller. "
            + owner.stdout.strip()
        )
    return SO101PhysicalGateway(
        identity,
        configure_devices=False,
        gravity_lag_model=default_gravity_lag_model(),
        require_initial_follower_torque_off=True,
        exclusive_bus=True,
        verify_arm_goal_readback=True,
    )


def describe_passive_rest(pair, follower_profile):
    parts = ["Rest pose accepted." if pair["paired_rest_accepted"] else "The physical arms differ at rest."]
    for joint, values in pair["rest_registration_mismatches"].items():
        unit = "%" if joint == "gripper" else "°"
        parts.append(f"{joint.replace('_', ' ').capitalize()} differs by {values['difference']:.1f}{unit} "
                     f"(pairing limit {values['limit']:g}{unit}).")
    follower = pair["follower"]
    if "wrist_flex" in follower["outside_goal_registers"] and "wrist_flex" not in pair["rest_registration_mismatches"]:
        wrist_delta = pair["calibration_offset_leader_minus_follower"][ROBOT_JOINTS.index("wrist_flex")]
        parts.append(f"Wrist readings differ by {abs(wrist_delta):.1f}°.")
    for joint, row in follower["outside_goal_registers"].items():
        parts.append(f"Follower {joint.replace('_', ' ')} reads {row['present_raw']} counts "
                     f"(powered range {row['minimum_raw']}–{row['maximum_raw']}).")
        if (
            joint == "wrist_flex"
            and follower_profile == MEASURED_FOLLOWER_PROFILE
            and row["present_raw"] == PASSIVE_WRIST_REST_RAW
            and row["present_raw"] < row["minimum_raw"]
        ):
            gap_deg = (row["minimum_raw"] - row["present_raw"]) * 360 / 4095
            parts.append(f"This wrist reading matches the measured torque-off rest, "
                         f"{gap_deg:.2f}° below the first powered target.")
    # Only these two hinges determine the relative orientation of the observed housings.
    if follower_profile == MEASURED_FOLLOWER_PROFILE and all(
        abs(follower["pose"][i] - FOLDED_HOUSING_CONTACT_POSE[i]) < 1e-6
        for i in (ROBOT_JOINTS.index("elbow_flex"), ROBOT_JOINTS.index("wrist_flex"))
    ):
        parts.append("Elbow and wrist readings match the photographed wrist-to-upper-arm contact pose.")
    return " ".join([*parts, "Follower torque is off."])


class Session:
    def __init__(
        self,
        emit,
        *,
        root=ROOT,
        gateway_factory=make_gateway,
        route_factory=SyncRoute,
        capture_factory=Capture,
        clock=time.monotonic,
    ):
        self.root, self.emit = root, emit
        self.gateway_factory, self.route_factory = gateway_factory, route_factory
        self.capture_factory, self.clock = capture_factory, clock
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.worker = None
        self.capture = None
        self.registration = None
        self.last_ping = clock()
        self.state = {
            "phase": "idle",
            "recording": "idle",
            "message": "Ready",
            "bundle": None,
        }
        self.fault_on_exit = False

    def publish(self, **changes):
        with self.lock:
            self.state.update(changes)
            self.emit(dict(self.state))

    def check_alive(self):
        if self.stop.is_set():
            raise ReleaseRequested()
        if self.clock() - self.last_ping > HEARTBEAT_TIMEOUT:
            raise RuntimeError("Sync window heartbeat lost")

    def command(self, op):
        with self.lock:
            if op == "ping":
                self.last_ping = self.clock()
            elif op == "start":
                if self.worker and self.worker.is_alive():
                    return
                self.stop.clear()
                self.registration = None
                self.last_ping = self.clock()
                self.fault_on_exit = False
                self.publish(
                    phase="aligning",
                    message="Checking the buses and aligning to the stationary leader",
                    paired_rest_accepted=False,
                )
                self.worker = threading.Thread(target=self.run, name="so101-gateway")
                self.worker.start()
            elif op == "stop":
                self.stop.set()
                if self.worker and self.worker.is_alive():
                    self.publish(phase="stopping", message="Releasing the follower")
            elif (
                op == "record"
                and self.state["phase"] == "synced"
                and self.capture is None
            ):
                self.publish(
                    recording="starting",
                    bundle=None,
                    message="Opening assigned cameras",
                )
                capture = self.capture_factory(
                    self.root, self.registration, self.capture_status
                )
                self.capture = capture
                capture.thread.start()
            elif op == "finish" and self.capture is not None:
                self.capture.stop()
                self.publish(
                    recording="saving", message="Saving telemetry and camera movies"
                )

    def capture_status(self, recording, message, bundle=None):
        with self.lock:
            if recording == "idle":
                self.capture = None
            elif self.state["recording"] == "saving":
                return
            if self.state["phase"] == "fault":
                message = self.state["message"] + " · " + message
            self.publish(recording=recording, message=message, bundle=bundle)

    def run(self):
        failure = None
        rest_message = None
        try:
            with exclusive_session(self.root):
                self.check_alive()
                gateway = self.gateway_factory()
                try:
                    pair = gateway.read_paired_rest(**BENCH_ADAPTERS)
                    self.check_alive()
                    outside = pair["follower"]["outside_own_goal_range"]
                    if "wrist_flex" in outside:
                        message = describe_passive_rest(pair, gateway.identity.follower_calibration_sha256)
                        if not pair["paired_rest_accepted"]:
                            raise PhysicalGatewayError(message, details=pair)
                        self.registration = pair
                        rest_message = message
                        return
                    route = (SyncRoute(gateway.identity.follower_calibration_sha256)
                             if self.route_factory is SyncRoute else self.route_factory())
                    self.check_alive()
                    self.registration = gateway.synchronize_and_arm(
                        countdown_seconds=1, route=route, check_alive=self.check_alive
                    )
                    if self.gateway_factory is make_gateway:
                        self.registration["proof_class"] = (
                            "physical_teleoperation_source_unqualified"
                        )
                    self.check_alive()
                    self.publish(phase="synced", message="Following the leader")
                    start = self.clock()
                    while True:
                        self.check_alive()
                        tick = self.clock()
                        sample = gateway.sample(tick - start)
                        with self.lock:
                            if self.capture is not None:
                                self.capture.sample(self.clock(), sample)
                        self.stop.wait(max(0, 1 / 30 - (self.clock() - tick)))
                finally:
                    gateway.close()
        except ReleaseRequested:
            pass
        except Exception as exc:
            failure = str(exc)
            if exc.__context__ and not isinstance(exc.__context__, ReleaseRequested):
                failure = f"{exc.__context__}; {failure}"
        finally:
            with self.lock:
                capture = self.capture
                if capture:
                    capture.stop(failure)
                    self.publish(recording="saving")
                self.fault_on_exit = bool(failure)
                self.publish(
                    phase="fault" if failure else "idle",
                    message=failure or rest_message or "Sync stopped",
                    paired_rest_accepted=bool(rest_message and not failure),
                )
            if capture:
                capture.thread.join()

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join()


def main():
    # Reserve stdout exclusively for the authenticated parent pipe. Third-party
    # diagnostic prints from hardware libraries go to stderr.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    session = Session(
        lambda state: print(
            json.dumps(state, allow_nan=False), file=protocol, flush=True
        )
    )

    def interrupt(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        session.publish()
        for line in sys.stdin:
            session.command(json.loads(line)["op"])
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        session.close()
    return int(session.fault_on_exit)


if __name__ == "__main__":
    raise SystemExit(main())
