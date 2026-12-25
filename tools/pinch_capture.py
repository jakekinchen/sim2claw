"""Supervised passive B–D–B recording only. No motion, light, or deployment API."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from gyroid.vision import wrist_capture as wc
from sim2claw.control.board_calibration import DEFAULT_BOARD_CALIBRATION_PATH
from sim2claw.control import wrist_observer as wo
from tools.pinch_reference import require

SIDE = "innomaker_833"
CAMERAS = (wc.WRIST, SIDE, wc.OVERHEAD)
PHASES = ("bright1", "dim", "bright2")
COUNT = 5


def calibration_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (DEFAULT_BOARD_CALIBRATION_PATH, wo.DEFAULT_WRIST_CALIBRATION_PATH)}


def identity(status: dict) -> dict:
    cameras = {}
    for name in CAMERAS:
        stream = status["camera_streams"][name]
        uid = wc._camera_unique_id(status, name)
        config = stream.get("backend_config") or {}
        require(uid and stream["running"] and stream["shared_stream"] and stream["camera_id"] == name
                and config.get("unique_id", uid) == uid, f"need identified shared stream {name}")
        cameras[name] = dict(uid=uid, restarts=stream["restart_count"], backend=stream["backend"])
    require(len({s["uid"] for s in cameras.values()}) == len(CAMERAS), "duplicate camera")
    return dict(boot=status["boot_id"], epoch=status["command_owner"]["epoch"],
                board=status["release_profile"]["board_id"], cameras=cameras)


def record(folder: Path, trial: dict, interval: float, *, plan_sha256=None) -> None:
    require(3 <= interval <= 60, "phase interval outside 3–60 seconds")
    folder.mkdir(parents=True, exist_ok=False)
    history = wc.EncoderHistoryBuffer()
    manifest = dict(trial=trial, plan_sha256=plan_sha256, wrist=wo.load_wrist_calibration().calibration_id,
                    frames=[], history=None, hardware_authority=False, complete=False)

    def poll():
        require(identity(wc.status()) == base, "controller, owner or camera changed")
        history.ingest(wc._fetch_encoder_history())

    def wait_until(target):
        while time.monotonic() < target:
            poll()
            time.sleep(0.05)

    try:
        manifest["calibrations"] = calibration_hashes()
        base = manifest["identity"] = identity(wc.status())
        previous = {}
        start = time.monotonic() + 0.5
        for i, phase in enumerate(PHASES):
            target = start + i * interval
            print(f"Waiting for {phase}", flush=True)
            wait_until(target)
            for n in range(COUNT):
                poll()
                require(time.monotonic() < target + interval, "burst overran phase")
                frames = {}
                for name in CAMERAS:
                    uid = base["cameras"][name]["uid"]
                    while True:
                        data, row = wc.capture(name, expected_unique_id=uid)
                        require(time.monotonic() < target + interval, "burst overran phase")
                        require(row["camera_unique_id"] == uid, "missing physical camera ID")
                        require(row["seq"] >= previous.get(name, -1), "reordered exposure")
                        if row["seq"] != previous.get(name):
                            break
                        time.sleep(0.02)
                        poll()
                    previous[name] = row["seq"]
                    (folder / f"{phase}-{n}-{name}.jpg").write_bytes(data)
                    frames[name] = row
                manifest["frames"].append(dict(phase=phase, views=frames))
                time.sleep(0.08)
            print(f"Recorded {phase}", flush=True)
        wait_until(time.monotonic() + wc.MAX_BRACKET_S)
        manifest["complete"] = True
    except Exception as exc:
        manifest["failure"] = str(exc)
        raise
    finally:
        manifest["history"] = history.as_dict()
        (folder / "capture.json").write_text(json.dumps(manifest, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("trial_id")
    parser.add_argument("--interval", type=float, default=8, help="seconds between burst starts")
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    trial, = [t for t in plan["trials"] if t["id"] == args.trial_id]
    require(args.trial_id.strip() and args.trial_id != ".." and Path(args.trial_id).name == args.trial_id,
            "expected a trial name")
    record(args.plan.parent / args.trial_id, trial, args.interval, plan_sha256=hashlib.sha256(raw).hexdigest())
