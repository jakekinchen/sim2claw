"""Start and stop the ROS 2 launchers from Python, with identity-checked teardown.

Two launchers live in ``ros2/`` (see ``ros2/README.md``):

* :class:`MoveItStack` runs ``ros2/launch_moveit.sh`` (robot_state_publisher,
  planning-only ``move_group`` and the loopback HTTP bridge) and waits until
  :meth:`MoveItPlanner.available` answers for the lab's tool site;
* :class:`SimNode` runs ``ros2/launch_sim.sh`` (the MuJoCo capability lab as
  Kinex devices) and can :meth:`SimNode.probe` it with a small rclpy client
  inside the pixi ``sim`` environment: one arm joint state and one lamps
  message.

Both start the launcher in its own session on a random private ROS domain
(``62..101``, loopback discovery only) and stop it the way the integration
tests do: SIGTERM to the launcher, whose own cleanup stops its children
(only while they are still its children); if it hangs, its process group is
killed while the launcher is still alive and unreaped, so the group id cannot
have been reused. Anything of the run left after that is found by identity
-- a process running this run's generated configuration or node script that
started no earlier than the launch (``ps`` start times have one-second
resolution) -- never by a bare pid, and killed. Each MoveIt stack generates
its configuration into a directory of its own (``launch_moveit.sh --out``),
so those config paths name one run only. Callers get the numbers (ready
time, stop time, what was killed, what is left) as JSON-ready dicts.

Authority: simulation and planning only. Nothing here opens a camera, serial
port or servo; the sim node itself refuses hardware arguments.
"""

from __future__ import annotations

import json
import os
import random
import re
import secrets
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...paths import REPO_ROOT

ROS2_DIR = REPO_ROOT / "ros2"
PIXI_MANIFEST = ROS2_DIR / "pixi.toml"
SIM_NODE_SCRIPT = ROS2_DIR / "sim2claw_sim_node.py"
KINEX_INTERFACES = ROS2_DIR / "generated" / "kinex_interfaces" / "install" / "local_setup.bash"
SHM_DIR = Path("/tmp/boost_interprocess")
PRIVATE_DOMAINS = (62, 101)  # inside the portable 0..101 range, away from the default 61
NODE_PID = re.compile(r"\[launch\] simulation node pid (\d+)")


class LaunchError(RuntimeError):
    """A launcher did not come up (the message carries the log tail)."""


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    pgid: int
    started: float  # epoch seconds, one-second resolution
    command: str


def process_table() -> dict[int, ProcessInfo]:
    """Every process ``ps`` can see: pid -> :class:`ProcessInfo`."""

    listing = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,pgid=,lstart=,command="],
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
        check=True,
    ).stdout
    return parse_process_table(listing)


def parse_process_table(listing: str) -> dict[int, ProcessInfo]:
    """Parse ``ps -o pid=,pgid=,lstart=,command=`` output (``LC_ALL=C``)."""

    table: dict[int, ProcessInfo] = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) < 8:
            continue
        try:
            started = time.mktime(time.strptime(" ".join(fields[2:7]), "%a %b %d %H:%M:%S %Y"))
            pid, pgid = int(fields[0]), int(fields[1])
        except ValueError:
            continue
        table[pid] = ProcessInfo(pid, pgid, started, " ".join(fields[7:]))
    return table


def is_ours(info: ProcessInfo | None, markers: Sequence[str], not_before: float) -> bool:
    """A process of this run: it runs one of ``markers`` (generated config or
    node script paths) and started no earlier than the launch."""

    if info is None:
        return False
    return info.started >= not_before - 1.0 and any(marker in info.command for marker in markers)


def ours(
    markers: Sequence[str],
    not_before: float,
    *,
    only_pids: Sequence[int] | None = None,
    table: Mapping[int, ProcessInfo] | None = None,
) -> list[int]:
    """Pids of this run's live processes (optionally only among ``only_pids``)."""

    table = process_table() if table is None else table
    allowed = None if only_pids is None else set(only_pids)
    return sorted(
        pid for pid, info in table.items()
        if (allowed is None or pid in allowed) and is_ours(info, markers, not_before)
    )


def kill_ours(markers: Sequence[str], not_before: float, *, only_pids: Sequence[int] | None = None) -> list[int]:
    """SIGKILL this run's processes that outlived their launcher."""

    killed = []
    for pid in ours(markers, not_before, only_pids=only_pids):
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            pass
    return killed


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def private_domain_id() -> int:
    return random.SystemRandom().randint(*PRIVATE_DOMAINS)


def pixi_executable() -> str | None:
    return shutil.which("pixi")


def pixi_environment_ready(environment: str = "default") -> tuple[bool, str]:
    """Whether ``ros2/.pixi/envs/<environment>`` exists and pixi is on PATH."""

    if pixi_executable() is None:
        return False, "pixi is not on PATH (see ros2/README.md)"
    if not (ROS2_DIR / ".pixi" / "envs" / environment).is_dir():
        flag = "" if environment == "default" else f" -e {environment}"
        return False, f"the pixi {environment!r} environment is missing: run 'pixi install{flag}' in ros2/"
    return True, f"ros2/.pixi/envs/{environment}"


def shm_files() -> set[str]:
    return set(os.listdir(SHM_DIR)) if SHM_DIR.is_dir() else set()


def unheld(paths: Sequence[Path]) -> list[Path]:
    """Our own ``paths`` that no live process maps or holds open (``lsof``)."""

    mine = [Path(os.path.realpath(p)) for p in paths if p.exists() and p.stat().st_uid == os.getuid()]
    if not mine or shutil.which("lsof") is None:
        return []
    listing = subprocess.run(["lsof", "-Fn", "--", *map(str, mine)], capture_output=True, text=True).stdout
    held = {line[1:] for line in listing.splitlines() if line.startswith("n")}
    return [path for path in mine if path.exists() and str(path) not in held]


def _shm_report(before: set[str]) -> dict[str, Any]:
    new = sorted(SHM_DIR / name for name in shm_files() - before if name.startswith("fastdds_"))
    left = unheld(new)
    return {"new_fastdds_files": len(new), "unheld_new_fastdds_files": [p.name for p in left]}


def _tail(path: Path, chars: int = 4000) -> str:
    try:
        return path.read_text(errors="replace")[-chars:]
    except FileNotFoundError:
        return ""


class _Launcher:
    """Common start / stop for a launcher script run in its own session."""

    name = "launcher"

    def __init__(self, log_path: Path, *, domain: int | None = None) -> None:
        self.log_path = Path(log_path)
        self.domain = private_domain_id() if domain is None else int(domain)
        self.proc: subprocess.Popen[bytes] | None = None
        self.not_before = 0.0
        self.started_at = 0.0
        self._shm_before: set[str] = set()
        self._stop_report: dict[str, Any] | None = None

    def _env(self) -> dict[str, str]:
        return dict(os.environ, ROS_DOMAIN_ID=str(self.domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")

    def _markers(self) -> tuple[str, ...]:
        raise NotImplementedError

    def _known_pids(self) -> list[int] | None:
        """Pids the launcher reported (None: identify by markers alone)."""

        return None

    def _spawn(self, argv: Sequence[str]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._shm_before = shm_files()
        self.not_before = time.time()
        self.started_at = time.monotonic()
        with self.log_path.open("w") as log:
            self.proc = subprocess.Popen(
                list(argv),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=self._env(),
                cwd=REPO_ROOT,
            )

    def _check_alive(self, waited_for: str) -> None:
        assert self.proc is not None
        if self.proc.poll() is not None:
            raise LaunchError(
                f"{self.name} exited with status {self.proc.returncode} before {waited_for}:\n{_tail(self.log_path)}"
            )

    def stop(self) -> dict[str, Any]:
        """Stop the launcher and everything of this run; report what happened."""

        if self.proc is None:
            return {"stopped": False, "reason": "never started"}
        if self._stop_report is not None:  # stopped already (for example after a failed start)
            return dict(self._stop_report)
        stop_started = time.monotonic()
        forced = False
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Still alive and unreaped, so its process group id is still ours.
                forced = True
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        markers = self._markers()
        killed = kill_ours(markers, self.not_before, only_pids=self._known_pids())
        if killed:
            time.sleep(0.5)
        remaining = ours(markers, self.not_before, only_pids=self._known_pids())
        log = _tail(self.log_path, 200_000)
        self._stop_report = {
            "stopped": True,
            "launcher_status": self.proc.returncode,
            "launcher_killed": forced,
            "stop_s": round(time.monotonic() - stop_started, 3),
            "launcher_reported_stopped": "[launch] stopped" in log,
            "leftovers_killed": killed,
            "processes_left": remaining,
            "shared_memory": _shm_report(self._shm_before),
            "log": str(self.log_path),
        }
        return dict(self._stop_report)

    def __enter__(self) -> "_Launcher":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError


class MoveItStack(_Launcher):
    """``ros2/launch_moveit.sh --workcell <w> --arm <a> --port <p> --out <dir>``
    on a free loopback port, ready when :meth:`MoveItPlanner.available` is
    true.

    ``out_dir`` receives this run's generated MoveIt configuration and the
    ``move_group`` pid file; by default a directory of its own beside
    ``log_path`` (``moveit-config-<workcell>-<arm>-<random>``). The config
    paths on the processes' command lines are how teardown recognises this
    run's processes, so two stacks must never share an ``out_dir``.
    """

    name = "launch_moveit.sh"

    def __init__(
        self,
        log_path: Path,
        *,
        workcell: str = "lab",
        arm: str = "left",
        port: int | None = None,
        domain: int | None = None,
        ready_timeout_s: float = 180.0,
        out_dir: Path | None = None,
    ) -> None:
        super().__init__(log_path, domain=domain)
        self.workcell = workcell
        self.arm = arm
        self.port = free_port() if port is None else int(port)
        self.ready_timeout_s = float(ready_timeout_s)
        if out_dir is None:
            out_dir = self.log_path.parent / f"moveit-config-{workcell}-{arm}-{secrets.token_hex(4)}"
        # Absolute and normalized, as the launcher puts it on the command lines.
        self.out_dir = Path(os.path.abspath(out_dir))
        self.pid_file = self.out_dir / "move_group.pid"
        self.move_group_pid: int | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _markers(self) -> tuple[str, ...]:
        # This run's processes are the ones running its generated configs.
        return tuple(str(self.out_dir / n) for n in ("move_group.yaml", "robot_state_publisher.yaml", "bridge.json"))

    def _read_pid_file(self) -> None:
        if self.move_group_pid is None and self.pid_file.is_file():
            try:
                self.move_group_pid = int(self.pid_file.read_text().strip() or 0) or None
            except ValueError:
                self.move_group_pid = None

    def start(self) -> dict[str, Any]:
        from ..planning.moveit_planner import MoveItPlanner

        ok, why = pixi_environment_ready("default")
        if not ok:
            raise LaunchError(why)
        self.pid_file.unlink(missing_ok=True)  # never trust a pid file from an earlier run
        self._spawn([
            str(ROS2_DIR / "launch_moveit.sh"), "--workcell", self.workcell,
            "--arm", self.arm, "--port", str(self.port), "--out", str(self.out_dir),
        ])
        client = MoveItPlanner(self.url, arm=self.arm, tool_site=f"{self.arm}_press_tip", timeout_s=15.0)
        while not client.available():
            self._read_pid_file()
            self._check_alive("the MoveIt bridge answered")
            if time.monotonic() - self.started_at > self.ready_timeout_s:
                self.stop()
                raise LaunchError(f"MoveIt stack not ready in {self.ready_timeout_s:.0f} s:\n{_tail(self.log_path)}")
            time.sleep(0.5)
        self._read_pid_file()
        health = client.health()
        return {
            "ready_s": round(time.monotonic() - self.started_at, 3),
            "url": self.url,
            "ros_domain_id": self.domain,
            "workcell": health.get("workcell"),
            "tool_site": health.get("tool_site"),
            "urdf_sha256": health.get("urdf_sha256"),
            "move_group_pid": self.move_group_pid,
            "config_dir": str(self.out_dir),
        }

    def stop(self) -> dict[str, Any]:
        # move_group runs in its own session, outside the launcher's process
        # group; the identity check in _Launcher.stop (its generated
        # move_group.yaml and start time) finds it if the launcher left it.
        self._read_pid_file()
        report = super().stop()
        report["move_group_pid"] = self.move_group_pid
        return report


PROBE_SOURCE = r'''
import json, sys, time
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

cfg = json.loads(sys.argv[1])
t0 = time.monotonic()
rclpy.init()
node = rclpy.create_node("sim2claw_e2e_probe")
got = {}
counts = {"joint_state": 0, "lamps": 0}
last_stamp = [None]

def qos(q):
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=q["depth"],
        reliability=ReliabilityPolicy.RELIABLE if q["reliability"] == "reliable" else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if q["durability"] == "transient_local" else DurabilityPolicy.VOLATILE)

def keep(key):
    def callback(msg):
        counts[key] += 1
        if key == "joint_state":
            last_stamp[0] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if key not in got:
            got[key] = (msg, time.monotonic() - t0)
    return callback

node.create_subscription(JointState, cfg["joint_state"]["endpoint"], keep("joint_state"), qos(cfg["joint_state"]["qos"]))
node.create_subscription(String, cfg["lamps"]["endpoint"], keep("lamps"), qos(cfg["lamps"]["qos"]))
deadline = t0 + cfg["timeout_s"]
while len(got) < 2 and time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.1)
first_pair_s = time.monotonic() - t0
# Keep listening for a moment: the node must be stepping (simulation time advances).
counts = {key: 0 for key in counts}
listen_until = time.monotonic() + cfg["listen_s"]
while len(got) == 2 and time.monotonic() < listen_until:
    rclpy.spin_once(node, timeout_sec=0.05)
out = {
    "received": sorted(got), "elapsed_s": first_pair_s,
    "listen_s": cfg["listen_s"], "messages_while_listening": counts, "last_joint_state_stamp_s": last_stamp[0],
}
if "joint_state" in got:
    msg, at = got["joint_state"]
    out["joint_state"] = {
        "names": list(msg.name), "positions": [float(v) for v in msg.position],
        "stamp_s": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, "received_after_s": at,
    }
if "lamps" in got:
    msg, at = got["lamps"]
    out["lamps"] = {"value": json.loads(msg.data), "received_after_s": at}
print(json.dumps(out), flush=True)
node.destroy_node()
rclpy.shutdown()
sys.exit(0 if len(got) == 2 else 1)
'''


class SimNode(_Launcher):
    """``ros2/launch_sim.sh`` (Kinex ``custom_interfaces`` built on first use),
    ready once the launcher has logged the node's pid."""

    name = "launch_sim.sh"

    def __init__(
        self,
        log_path: Path,
        *,
        domain: int | None = None,
        ros_log_dir: Path | None = None,
        ready_timeout_s: float = 300.0,
    ) -> None:
        super().__init__(log_path, domain=domain)
        self.ros_log_dir = None if ros_log_dir is None else Path(ros_log_dir)
        self.ready_timeout_s = float(ready_timeout_s)

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
        env.update(ROS_DOMAIN_ID=str(self.domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
        if self.ros_log_dir is not None:
            env["ROS_LOG_DIR"] = str(self.ros_log_dir)
        return env

    def _markers(self) -> tuple[str, ...]:
        return (str(SIM_NODE_SCRIPT),)

    def _known_pids(self) -> list[int] | None:
        # Only the pid this launcher logged: a command line alone could name
        # another run's node.
        return [int(match) for match in NODE_PID.findall(_tail(self.log_path, 200_000))]

    def start(self) -> dict[str, Any]:
        ok, why = pixi_environment_ready("sim")
        if not ok:
            raise LaunchError(why)
        self._spawn([str(ROS2_DIR / "launch_sim.sh")])
        while "[launch] simulation node pid" not in _tail(self.log_path, 200_000):
            self._check_alive("the simulation node started")
            if time.monotonic() - self.started_at > self.ready_timeout_s:
                self.stop()
                raise LaunchError(f"simulation node not started in {self.ready_timeout_s:.0f} s:\n{_tail(self.log_path)}")
            time.sleep(0.2)
        pids = self._known_pids() or []
        return {
            "launched_s": round(time.monotonic() - self.started_at, 3),
            "ros_domain_id": self.domain,
            "node_pid": pids[0] if pids else None,
            "kinex_interfaces_built": KINEX_INTERFACES.is_file(),
        }

    def probe(self, *, timeout_s: float = 60.0, listen_s: float = 1.0, cwd: Path | None = None) -> dict[str, Any]:
        """Read one arm joint state and one lamps message with rclpy in the
        pixi ``sim`` environment (on this launcher's private domain), then
        count messages for ``listen_s`` more and report the last joint-state
        stamp (simulation time), which shows the node is stepping."""

        from .sim_endpoints import ARM_DEVICE, OPERATIONS, PANEL_DEVICE

        def spec(device: str, operation: str) -> dict[str, Any]:
            op = OPERATIONS[device][operation]
            return {"endpoint": op.endpoint, "qos": vars(op.qos)}

        config = {
            "joint_state": spec(ARM_DEVICE, "joint_state"),
            "lamps": spec(PANEL_DEVICE, "lamps"),
            "timeout_s": float(timeout_s),
            "listen_s": float(listen_s),
        }
        pixi = pixi_executable()
        if pixi is None:
            raise LaunchError("pixi is not on PATH")
        started = time.monotonic()
        # Its own session, so a hung probe (pixi and its python child) is
        # killed as a group while pixi is still unreaped.
        client = subprocess.Popen(
            [pixi, "run", "--manifest-path", str(PIXI_MANIFEST), "-e", "sim", "bash", "-c",
             'export ROS_DOMAIN_ID="$1" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; exec python -c "$2" "$3"',
             "probe", str(self.domain), PROBE_SOURCE, json.dumps(config)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=self._env(),
            cwd=cwd or REPO_ROOT,
            start_new_session=True,
        )
        try:
            stdout, stderr = client.communicate(timeout=timeout_s + listen_s + 120.0)
        except subprocess.TimeoutExpired:
            os.killpg(client.pid, signal.SIGKILL)
            stdout, stderr = client.communicate()
        lines = [line for line in stdout.splitlines() if line.strip()]
        try:
            result = json.loads(lines[-1]) if lines else {}
        except json.JSONDecodeError:
            result = {}
        result.update(
            {
                "exit_code": client.returncode,
                "wall_s": round(time.monotonic() - started, 3),
                "endpoints": {k: v["endpoint"] for k, v in config.items() if isinstance(v, dict)},
            }
        )
        if client.returncode != 0:
            result["stderr_tail"] = stderr[-2000:]
        return result


__all__ = [
    "KINEX_INTERFACES",
    "LaunchError",
    "MoveItStack",
    "PROBE_SOURCE",
    "ProcessInfo",
    "ROS2_DIR",
    "SimNode",
    "free_port",
    "is_ours",
    "kill_ours",
    "ours",
    "parse_process_table",
    "pixi_environment_ready",
    "private_domain_id",
    "process_table",
    "unheld",
]
