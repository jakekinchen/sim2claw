"""Generate a deterministic test matrix with an injected test gateway. No device I/O."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import probe_pendant_tracking as probe

from sim2claw.motion_qualification import SPEC, digest, matrix, profile
from sim2claw.physical_sim_replay import physical_values_to_sim


def identities():
    extra = [
        SPEC,
        Path("src/sim2claw/motion_reliability.py"),
        Path("src/sim2claw/motion_qualification.py"),
        Path("tools/score_pendant_qualification.py"),
        Path("tools/audit_motion_prediction.py"),
        Path(__file__),
        Path("uv.lock"),
        Path("src/sim2claw/digital_follower.py"),
        Path("src/sim2claw/physical_gateway.py"),
        Path("src/sim2claw/release_evidence.py"),
        Path("src/sim2claw/torque_readback.py"),
        Path("tests/release_fixture.py"),
        Path("src/sim2claw/physical_sim_replay.py"),
        Path("src/sim2claw/studio_web/pendant.js"),
        Path("src/sim2claw/studio_web/pendant.html"),
    ]
    return {**probe.hashes(), **{str(p): digest(p) for p in extra}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--speed", type=int, choices=[75, 50], default=75)
    args = parser.parse_args()
    initial = identities()
    spec = profile(args.speed)
    model = probe.DEFAULT_SYSID_V2_MODEL
    for file, key in (
        (model, "model"),
        (model.parent / "frozen_split.json", "split"),
        (probe.recording, "recording"),
    ):
        if initial[str(file)] != spec[key + "_sha256"]:
            raise ValueError(f"Changed {key}")
    if (
        spec["start"],
        spec["distance_mm"],
        spec["speed_percent"],
        spec["control_hz"],
        spec["intent_hz"],
        spec["end_ms"],
        spec["feedforward"],
    ) != ("recorded_ready", 8, args.speed, 20, 10, 2000, True):
        raise ValueError("This fixture only supports the v1 motion family")
    start = json.loads(probe.recording.read_text())["startup"]["follower_start_degrees"]
    plan = probe.svc.ready_plan(physical_values_to_sim(start, probe.grip))
    if not plan["ok"]:
        raise ValueError("No admissible simulated start")
    q = np.array(plan["target"]["joints_rad"])
    angles = spec["directions_deg"]
    rng = random.Random(spec["seed"])
    schedule = [rng.choice(angles) for _ in range(spec["session_count"])]
    # Freeze the order before the first simulation. Never skip a direction that fails.
    folder = args.destination
    folder.mkdir(parents=True, exist_ok=False)
    cases = matrix(spec)
    manifest = {
        "proof_class": "simulation",
        "hardware_authority": False,
        "inputs": initial,
        "coverage": probe.coverage({spec["start"]: q}),
        "order": schedule,
        "matrix": cases,
        "spec": spec,
    }
    (folder / "design.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    with (
        tempfile.TemporaryDirectory() as tmp,
        (folder / "traces.jsonl").open("x") as out,
    ):
        for mode, ff, directions in cases:
            for deg in directions:
                row = probe.probe(
                    Path(tmp),
                    np.deg2rad(deg),
                    ff,
                    mode,
                    spec["start"],
                    q,
                    capture=True,
                    speed_percent=int(mode[5:])
                    if mode.startswith("speed")
                    else spec["speed_percent"],
                )
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
    if initial != identities():
        raise ValueError("Input changed during simulation. Do not use this run.")
    binding = {name: digest(folder / name) for name in ("design.json", "traces.jsonl")}
    (folder / "binding.json").write_text(json.dumps(binding, indent=2) + "\n")
    print("Frozen simulation", digest(folder / "binding.json"))


if __name__ == "__main__":
    main()
