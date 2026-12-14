"""Offline 8 mm drag experiment. Only the test gateway and simulated servos are used.

Run at the sim2claw root with the same local bench evidence as benchmark_pendant.py:
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/probe_pendant_tracking.py
"""

import contextlib
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from sim2claw.pendant_executor import PendantPhysicalExecutor
from sim2claw.pendant_motion import STS3215ActuatorPlant
from sim2claw.pendant_studio import PendantKinematicsService, _sim_rad_to_physical_units
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.robot_bench import DEFAULT_SYSID_V2_MODEL
from sim2claw.sync_route import FOLDED_HOUSING_CONTACT_POSE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_pendant_executor import _FakeGateway

owner = "simulation-only-test-001"
svc = PendantKinematicsService()
recording = (
    DEFAULT_SYSID_V2_MODEL.parents[2]
    / "raw_intake/physical_so101_bench/demo_live_ab_20261210T193401Z/metadata.json"
)
grip = svc.joint_ranges[-1]

paths = [
    Path("src/sim2claw/" + name + ".py")
    for name in (
        "pendant_motion",
        "pendant_executor",
        "pendant_studio",
        "pendant_trajectory",
        "robot_bench",
        "sync_route",
        "current_workcell",
    )
]
paths.extend(
    [
        recording,
        DEFAULT_SYSID_V2_MODEL,
        DEFAULT_SYSID_V2_MODEL.parent / "frozen_split.json",
        Path("tests/test_pendant_executor.py"),
        Path(__file__),
    ]
)


def hashes():
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


class FakeServos(_FakeGateway):
    def __init__(self, start):
        super().__init__(start)
        self.plant = STS3215ActuatorPlant(start)
        self.previous = start.copy()

    def sample(self, elapsed_s):
        self.sample_calls += 1
        cmd = self.leader.targets[-1]
        self.plant.step(self.previous, 0.047 if self.sample_calls > 1 else 0.05)
        pos = self.plant.step(cmd, 0.003)
        self.previous = cmd.copy()
        return {
            "elapsed_s": elapsed_s,
            "follower_actual_position_degrees": pos.tolist(),
            "follower_command_degrees": cmd.tolist(),
        }


def probe(folder, angle, ff, mode, name, home, *, capture=False, speed_percent=75):
    xyz = np.array(svc.forward_kinematics(home)["tcp_xyz_m"])
    start = _sim_rad_to_physical_units(home, grip)
    target = (
        xyz
        if mode == "hold"
        else xyz + 0.008 * np.array([np.cos(angle), np.sin(angle), 0.0])
    )
    clock = 0.0
    last = 0
    seq = 2
    gw = FakeServos(start)
    if mode == "stress":
        # Sensitivity experiment, not an estimated probability distribution.
        gw.plant.delay_s += 0.010
        gw.plant.deadband *= 1.2
    renew = target.copy()
    intents = []

    def sleep(dt):
        nonlocal clock, last, seq, renew
        # Align the scripted input to synthetic read completion, 3 ms after dispatch.
        # The interruptible executor recalculates remaining sleep on each callback.
        clock += (
            min(dt, 0.003)
            if capture and gw.sample_calls > last and gw.sample_calls % 2
            else dt
        )
        if gw.sample_calls >= 41:
            ex.release(ex.session_id)
        elif gw.sample_calls > last and gw.sample_calls % 2:
            last = gw.sample_calls
            seq += 1
            if mode == "disconnect" and last > 1:
                return
            if mode == "reverse" and last == 21:
                renew = xyz.copy()
            if renew is None or (mode == "single" and last > 1):
                ex.heartbeat(ex.session_id, owner, seq, ex.snapshot()["ready_token"])
                return
            reply = ex.update_drag(
                {
                    "session_id": ex.session_id,
                    "gesture_id": owner,
                    "seq": seq,
                    "ready_token": ex.snapshot()["ready_token"],
                    "constrain_cartesian": True,
                    "target_tcp_xyz_m": renew.tolist(),
                    "approach_mode": "preserve",
                }
            )

            if capture:
                admitted = reply["drag_target_tcp_mm"]
                intents.append(
                    {
                        "t": clock,
                        "request_m": renew.tolist(),
                        "admitted_mm": admitted,
                        "blocked": reply["drag_target_blocked"],
                    }
                )
                if reply["drag_target_blocked"] or admitted is None:
                    renew = None
                else:
                    # While the pointer remains held the UI renews only admitted displacement.
                    renew = np.asarray(admitted) / 1000

    ex = PendantPhysicalExecutor(
        folder,
        gateway_factory=lambda: gw,
        kinematics_provider=lambda: svc,
        exclusive_lock_factory=contextlib.nullcontext,
        clock=lambda: clock,
        sleep=sleep,
    )
    ex.start_drag(
        {
            "workcell_clear_confirmed": True,
            "supply_cutoff_ready": True,
            "live_drag_armed": True,
            "preview_start_joints_rad": home.tolist(),
            "measured_sample_age_s": 0.01,
            "speed_percent": speed_percent,
            "use_feedforward": ff,
            "gesture_id": owner,
        }
    )
    ex.heartbeat(ex.session_id, owner, 1)
    deadline = time.monotonic() + 4
    while (
        not ex.snapshot()["ready_token"]
        and ex.is_active()
        and time.monotonic() < deadline
    ):
        time.sleep(0.001)
    if ex.is_active():
        ex.heartbeat(ex.session_id, owner, 2, ex.snapshot()["ready_token"])
    ex.thread.join(8)
    if ex.thread.is_alive():
        ex.release(ex.session_id)
        raise RuntimeError("Fixture timed out")
    state = ex.snapshot()
    result = {
        "pose": name,
        "mode": mode,
        "direction_deg": round(np.rad2deg(angle)),
        "feedforward": ff,
        "status": state["state"],
        "reason": state["stop_reason"],
        "samples": len(ex._trace),
        "accepted": state["drag_updates_accepted"],
        "error": state.get("error"),
        "active": state["feedforward_active"],
    }
    if capture:
        result.update(
            speed_percent=speed_percent,
            intents=intents,
            trace=ex._trace,
            start_m=xyz.tolist(),
            original_m=target.tolist(),
            release_verified=state["release_verified"],
            terminal_s=clock,
        )
    if len(ex._trace) == 41 or capture and ex._trace:
        positions = [
            svc._eval_fk_unlocked(
                physical_values_to_sim(row["actual"], grip), run_sync_route=False
            )["tcp_xyz_m"]
            for row in ex._trace
        ]
        if capture:
            result["predicted_m"] = positions
        if len(positions) != 41:
            return result
        errors = np.linalg.norm(np.array(positions) - target, axis=1) * 1000
        if mode == "reverse":
            errors[21:] = np.linalg.norm(np.array(positions[21:]) - xyz, axis=1) * 1000
        result.update(
            error_1s_mm=errors[20],
            error_2s_mm=errors[40],
            last_250ms_max_mm=max(errors[-6:]),
            displacement_mm=((np.array(positions[-1]) - xyz) * 1000).tolist(),
        )
    return result


def coverage(poses_by_name):
    import pyarrow.parquet as pq

    base = DEFAULT_SYSID_V2_MODEL.parent
    dataset = base.parents[1] / "raw_intake/physical_so101_bench_parquet_v2"
    split = json.loads((base / "frozen_split.json").read_text())
    starts = {k: _sim_rad_to_physical_units(v, grip) for k, v in poses_by_name.items()}
    result = {"start_degrees": {k: v.tolist() for k, v in starts.items()}}
    for group in ("train_motions", "test_motions"):
        poses = []
        for item in split[group]:
            path = dataset / item["relpath"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("Motion identity mismatch")
            table = pq.read_table(path).to_pydict()
            poses.append(
                np.array(
                    [
                        [
                            v
                            for f, v in zip(table["field"], table["value"])
                            if f == joint + "/actual_q"
                        ]
                        for joint in [
                            "rotation",
                            "pitch",
                            "elbow",
                            "wrist_pitch",
                            "wrist_roll",
                        ]
                    ]
                ).T
            )
        q = np.rad2deg(np.vstack(poses))
        result[group] = {
            "min": q.min(axis=0).tolist(),
            "max": q.max(axis=0).tolist(),
            "nearest_max_joint_deg": {
                k: np.min(np.max(np.abs(q - v[:5]), axis=1)) for k, v in starts.items()
            },
        }
    return result


if __name__ == "__main__":
    initial = hashes()
    if (
        initial[str(DEFAULT_SYSID_V2_MODEL)]
        != "08aec20fa57a73fa1220c9c344d9b88e948ee523cbab88b0821ebddf6295824f"
    ):
        raise ValueError("Changed actuator model")
    if (
        initial[str(recording)]
        != "02073503ac97d67ff87f39045b489562496ed11a8b49fac24ee76723d975e984"
    ):
        raise ValueError("Changed recorded start")
    if (
        initial[str(DEFAULT_SYSID_V2_MODEL.parent / "frozen_split.json")]
        != "f74667c3eeed6d8e0de9b5115753fa0a5b09aa4fc1a19694e234e2f389ff7e3b"
    ):
        raise ValueError("Changed motion split")
    recorded = json.loads(recording.read_text())["startup"]["follower_start_degrees"]
    poses = {"home": np.array(svc.bootstrap()["home"]["joints_rad"])}
    for name, seed in (
        ("recorded_ready", recorded),
        ("folded_ready", FOLDED_HOUSING_CONTACT_POSE),
    ):
        plan = svc.ready_plan(physical_values_to_sim(seed, grip))
        poses[name] = np.array(plan["target"]["joints_rad"])
    support = coverage(poses)
    with tempfile.TemporaryDirectory() as folder:
        rows = [
            probe(Path(folder), angle, ff, mode, name, pose)
            for name, pose in poses.items()
            for mode in ("hold", "single", "stream")
            for ff in (False, True)
            for angle in ([0.0] if mode == "hold" else np.arange(24) * np.pi / 12)
        ]
    summary = []
    for name in poses:
        for mode in ("hold", "single", "stream"):
            for ff in (False, True):
                cases = [
                    r
                    for r in rows
                    if (r["pose"], r["mode"], r["feedforward"]) == (name, mode, ff)
                ]
                complete = [
                    r
                    for r in cases
                    if r["reason"] == "deadman_released"
                    and r["samples"] == 41
                    and r["active"] == ff
                ]
                summary.append(
                    {
                        "pose": name,
                        "mode": mode,
                        "feedforward": ff,
                        "n": len(cases),
                        "completed": len(complete),
                        "within_3mm_at_2s": sum(
                            1 for r in complete if r["error_2s_mm"] <= 3
                        ),
                        "within_3mm_final_250ms": sum(
                            1 for r in complete if r["last_250ms_max_mm"] <= 3
                        ),
                        "completed_median_2s_mm": float(
                            np.median([r["error_2s_mm"] for r in complete])
                        )
                        if complete
                        else None,
                    }
                )
    print(
        json.dumps(
            {
                "scope": "synthetic drag only",
                "sha256": initial,
                "files_unchanged": hashes() == initial,
                "coverage": support,
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )
