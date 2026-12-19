"""Read-only jog calibration. A moving ramp gives an estimate, not an exact threshold."""
import json
import math
from pathlib import Path

import numpy as np

from .robot_bench import ROBOT_JOINTS, load_calibration, raw_to_units
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE
from .teleop_recording import DEFAULT_FOLLOWER_SERIAL_SUFFIX

# Hardware records use degrees for the arm and percentage points for the jaw.
# Use the existing half-degree UI grid. Larger moves need a separate plan.
MAX_TEST_DEG = 3.0


def first_travel(start, commands, measured, jaw_tick, *, armed_start=False) -> list[tuple[int, int, int, float]]:
    """First two encoder counts sustained for three samples in the commanded direction."""
    origin = np.asarray(start, dtype=float)
    cmd = np.asarray(commands, dtype=float)
    pos = np.asarray(measured, dtype=float)
    if (origin.shape != (6,) or cmd.shape != (len(cmd), 6) or pos.shape != cmd.shape
            or not all(np.isfinite(a).all() for a in (origin, cmd, pos))):
        raise ValueError("Invalid jog telemetry")
    if not math.isfinite(jaw_tick) or jaw_tick <= 0:
        raise ValueError("Invalid gripper scale")
    scale = np.array([360 / 4095] * 5 + [jaw_tick])
    delta = (pos - origin) / scale
    offset = cmd - origin
    observations = []
    for axis in range(6):
        # Ignore isolated spikes and a single encoder tick. Counts are exact in
        # bench records, while some pendant origins are rounded to 0.001°.
        moved = np.where(abs(delta[:, axis]) >= 1.98, np.sign(delta[:, axis]), 0)
        indices = np.flatnonzero((moved[:-2] != 0) & (moved[:-2] == moved[1:-1])
                                 & (moved[:-2] == moved[2:]))
        if not len(indices):
            continue
        i = int(indices[0])
        sign = int(moved[i])
        drive = offset[:i+1, axis] * sign
        # A previous reversal or a joint already in motion is a different experiment.
        if not armed_start and (i < 3 or np.max(abs(delta[:3, axis])) > 1.02):
            continue
        if (drive[-1] <= 0
                or np.min(drive) < -scale[axis] or np.max(np.maximum.accumulate(drive)-drive) > scale[axis]):
            continue
        observations.append((axis, sign, i, float(drive[-1])))
    return observations


def estimate_steps(runs, jaw_span_rad: float) -> dict:
    """Keep opposite directions separate. Never extrapolate missing observations."""
    result = {}
    for axis, name in enumerate(ROBOT_JOINTS):
        result[name] = {}
        for key, sign in (("minus", -1), ("plus", 1)):
            values = [x for run in runs for j, d, _, x in run if (axis, sign) == (j, d)]
            median = float(np.median(values)) if values else None
            test = None
            if len(values) >= 3:
                degrees = median if axis < 5 else median * math.degrees(jaw_span_rad) / 100
                candidate = math.ceil(2 * degrees) / 2
                if 0.5 <= candidate <= MAX_TEST_DEG:
                    test = candidate
            result[name][key] = dict(count=len(values), minimum=min(values, default=None),
                                     median=median, test_deg=test)
    return result


def bench_starts(root: Path):
    """Use one ramp per gateway session, excluding simulations and copied replay receipts."""
    cal = load_calibration()
    jaw = cal["gripper"]
    jaw_tick = 100 / (jaw["range_max"] - jaw["range_min"])
    seen = set()
    for path in sorted(root.rglob("telemetry.jsonl")):
        try:
            r = json.loads(path.with_name("receipt.json").read_text())
            g, b, release = r["registration"], r["before_passive"], r["release"]
            stamp = release["release_call_started"]
            if (r["proof_class"] != "physical_robot_bench" or b["proof_class"] != "physical_read_only"
                    or g["schema_version"] != "sim2claw.so101_physical_gateway.v2"
                    or not str(g["follower_port"]).endswith(DEFAULT_FOLLOWER_SERIAL_SUFFIX)
                    or g["follower_calibration_sha256"] != RECALIBRATED_FOLLOWER_PROFILE
                    or b["raw"] != g["follower_start_raw"] or b["torque"] != [0]*6
                    or not release["all_off_sampled"] or stamp in seen):
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            times = np.array([row["host_monotonic_s"] for row in rows])
            if (len(rows) < 6 or not np.all(np.diff(times) > 0)
                    or not 0 <= stamp - times[-1] < 1):
                continue
            start = raw_to_units(cal, b["raw"])
            pos = np.array([row["measured_deg"] for row in rows])
            counts = (pos-start) / np.array([360/4095]*5+[jaw_tick])
            if not np.allclose(counts, np.rint(counts), rtol=0, atol=.001):
                continue
            commands = [row["command_deg"] for row in rows]
            obs = first_travel(start, commands, pos, jaw_tick)
            seen.add(stamp)
            yield path, obs
        except (KeyError, TypeError, ValueError, OSError, IndexError, OverflowError):
            # An incomplete or foreign recording cannot contribute any observations.
            continue


def jog_response(start, trace, jaw_tick: float) -> dict | None:
    """Summarize a single-axis command after release, including unsuccessful moves."""
    if start is None or not trace:
        return None
    cmd = np.array([s["command"] for s in trace])
    pos = np.array([s["actual"] for s in trace])
    axes = np.flatnonzero(np.max(abs(cmd-start), axis=0) > .001)
    if len(axes) != 1:
        return None
    axis = int(axes[0])
    travel = first_travel(start, cmd, pos, jaw_tick, armed_start=True)
    first = next((i for j, _, i, _ in travel if j == axis), None)
    return {
        "joint": ROBOT_JOINTS[axis],
        "unit": "percentage_points" if axis == 5 else "degrees",
        "command_at_first_response": None if first is None else float(cmd[first, axis]-start[axis]),
        "measured_delta": float(pos[-1, axis]-start[axis]),
        "peak_travel": float(np.max(abs(pos[:, axis]-start[axis]))),
    }
