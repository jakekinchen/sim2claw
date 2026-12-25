"""Offline probes run against one source tree at a time.

``run.py`` launches this file in a subprocess whose ``PYTHONPATH`` is either the
working tree or a historical commit extracted from Git. Each probe calls the
real function in that tree and returns coarse labels, never raw floats. Camera
frames are synthetic. The one release trace is rebuilt from written numbers.
No probe talks to a servo, camera, network service or model.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

PINK = (145, 110, 210)  # BGR of the rubber jaw pads in the synthetic frames.


def _dim(img: np.ndarray, gain) -> np.ndarray:
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def _lower_shade(low: float) -> np.ndarray:
    """Smooth vertical shading. A hard edge would trip the torn-frame filter."""
    return np.interp(np.arange(720), [380, 500], [1.0, low])[:, None, None]


def _jaws(*, pawn: bool, closed: bool = False, wood: int = 185) -> np.ndarray:
    """1280x720 wrist view after a lift: two pads with or without a pawn between."""
    img = np.full((720, 1280, 3), wood, np.uint8)
    if closed:
        img[280:445, 360:510] = PINK
    else:
        img[291:371, 370:510] = PINK
        img[499:579, 370:510] = PINK
    if pawn:
        cv2.rectangle(img, (333, 395), (508, 475), (28, 34, 48), -1)
        cv2.ellipse(img, (541, 435), (42, 74), 0, 0, 360, (24, 30, 44), -1)
    return cv2.GaussianBlur(img, (0, 0), 2.0)


def _verdict(result) -> str:
    if not result.ok:
        return "abstain"
    return "held" if result.held else "empty"


# --- wrist recovery ---------------------------------------------------------


def shaded_claw_history():
    """Dual-claw detector on the unmerged action-harness branch."""
    from sim2claw.bench_closed_loop import detect_wrist_jaw_and_target

    def look(low: float) -> str:
        img = np.full((1280, 1280, 3), 110, np.uint8)
        pad = np.array((80, 60, 140))
        img[430:580, 180:320] = pad
        img[1020:1130, 180:320] = (pad * low).astype(np.uint8)
        cv2.ellipse(img, (600, 560), (95, 110), 0, 0, 360, (20, 20, 20), -1)
        seen = detect_wrist_jaw_and_target(img)
        claw = "both_claws" if seen.jaw_moving_uv is not None else "lower_claw_missed"
        if seen.target_uv is None:
            return f"{claw}/no_target"
        return f"{claw}/{'centered' if abs(seen.target_uv[1] - 560) < 5 else 'target_clipped'}"

    return lambda: {"lit": look(1.0), "shaded": look(0.4), "near_black": look(0.3)}


def shaded_claw_verifier():
    """Post-lift verifier: a shaded lower pad must not turn a held pawn into 'empty'."""
    from sim2claw.control.wrist_observer import WristCalibration, analyze_grasp_verify_frame

    cal = WristCalibration()

    def look(img):
        return _verdict(analyze_grasp_verify_frame(img, cal=cal))

    return lambda: {
        "held_lit": look(_jaws(pawn=True)),
        "closed_empty_lit": look(_jaws(pawn=False, closed=True)),
        "held_shaded": look(_dim(_jaws(pawn=True), _lower_shade(0.45))),
    }


# --- dim sample -------------------------------------------------------------


def dim_jaw_tip_history():
    """Overhead jaw-tip detector, fixed thresholds versus per-frame normalization."""
    from sim2claw.bench_closed_loop import (
        BenchCameraCalibration,
        detect_pink_jaw_centroid,
        fit_camera_projection,
    )

    try:
        from sim2claw.bench_vision_adapt import detect_pink_jaw_adaptive
    except ModuleNotFoundError:
        detect_pink_jaw_adaptive = None

    # Same layout as the textured scene in tests/test_bench_vision_adapt.py at 531cc796.
    rng = np.random.default_rng(42)
    board = np.full((720, 1280, 3), 185, np.uint8)
    for r, c in itertools.product(range(8), range(8)):
        color = (95, 102, 130) if (r + c) % 2 == 0 else (175, 188, 208)
        x, y = 320 + c * 60, 140 + r * 55
        cv2.rectangle(board, (x, y), (x + 60, y + 55), color, -1)
    board = np.clip(board.astype(np.int16) + rng.integers(-3, 4, board.shape), 0, 255).astype(np.uint8)
    tip = board.copy()
    cv2.circle(tip, (640, 340), 16, (95, 40, 185), -1)
    pts = np.array([[x, y, 0.82 + dz] for dz, s in ((0, 0.08), (0.08, 0.05))
                    for x, y in ((-s, 0.65 + s), (s, 0.65 + s), (s, 0.65 - s), (-s, 0.65 - s))])
    uv = np.column_stack([640 - pts[:, 0] * 2500, 340 + (pts[:, 1] - 0.65) * 2000])
    cal = BenchCameraCalibration(
        projections={"logitech_overhead": fit_camera_projection(pts, uv)["P"]},
        board_top_z_m=0.82295, reproj_rmse_px={"logitech_overhead": 1.2}, loo_3d_rmse_mm=1.8,
    )

    def look(gain: float) -> str:
        kwargs = dict(roi_center=(640.0, 340.0), roi_radius_px=120, bg_bgr=_dim(board, gain))
        frame = _dim(tip, gain)
        if detect_pink_jaw_adaptive is None:
            found = detect_pink_jaw_centroid(frame, "logitech_overhead", **kwargs)
        else:
            found = detect_pink_jaw_adaptive(
                frame, "logitech_overhead", cal, single_tip=True, **kwargs
            )
        if found is None:
            return "missed"
        return "found" if np.hypot(found["u"] - 640, found["v"] - 356) < 5 else "wrong_place"

    return lambda: {"lit": look(1.0), "dim": look(0.35)}


def dim_empty_verifier():
    """Post-lift verifier: an evenly dim, empty gripper must not read as 'held'."""
    from sim2claw.control.wrist_observer import WristCalibration, analyze_grasp_verify_frame

    cal = WristCalibration()

    def look(pawn: bool, gain: float) -> str:
        return _verdict(analyze_grasp_verify_frame(_dim(_jaws(pawn=pawn), gain), cal=cal))

    return lambda: {
        "empty_lit": look(False, 1.0),
        "held_lit": look(True, 1.0),
        "empty_dim": look(False, 0.58),
        "held_dim": look(True, 0.58),
    }


# --- interrupted vote -------------------------------------------------------


def interrupted_vote():
    """Run the real capture, analysis and tally for every 3-frame outcome.

    H = frame showing a held pawn, E = empty frame, x = camera timeout.
    """
    from sim2claw.control.cameras import CameraFrame
    from sim2claw.control.wrist_observer import WristCalibration, WristObserver

    # Sensor grain. Without it the verifier rejects the drawing itself as blurred.
    grain = np.random.default_rng(0).normal(0, 4, (720, 1280, 1))

    def shot(pawn: bool) -> bytes:
        img = np.clip(_jaws(pawn=pawn) + grain, 0, 255).astype(np.uint8)
        return cv2.imencode(".jpg", img)[1].tobytes()

    jpeg = {key: shot(key == "H") for key in "HE"}

    class Arm:
        def pose_at(self, *_args, **_kwargs):
            return {"ok": True, "positions": {"gripper": 8.0}, "skew_ms": 0.0}

    def vote(sequence: str) -> str:
        frames = iter(enumerate(sequence, start=1))

        def provide(_after):
            seq, key = next(frames)
            if key == "x":
                return None
            return CameraFrame("innomaker_312", seq, 0.0, 0.0, 0.0, jpeg[key])

        observer = WristObserver(
            calibration=WristCalibration(), frame_provider=provide, sleeper=lambda _s: None
        )
        return _verdict(observer.verify_grasp_after_lift(Arm(), after_mono=0.0, max_attempts=3))

    def expected(sequence: str) -> str:
        if sequence.count("H") >= 2:
            return "held"
        return "empty" if sequence.count("E") >= 2 else "abstain"

    def run():
        got = {"".join(s): vote("".join(s)) for s in itertools.product("HEx", repeat=3)}
        shown = ("HHx", "HxH", "EEx", "xxx", "xxH", "xEH", "ExH", "xxE", "xHE", "HxE")
        wrong = sum(got[s] not in (expected(s), "abstain") for s in got)
        return {**{s: got[s] for s in shown}, "wrong_of_27": str(wrong)}

    return run


# --- false success ----------------------------------------------------------


def _trial_9_release(samples: int) -> dict:
    """Elbow drift after torque-off, rebuilt from the published trial-9 numbers.

    Recorded: 2984 through 787 ms, changed by 820 ms, 3050 at 1.079 s, 40 reads,
    all torque bits zero. Assumed: the values between those points, the other
    five joints, and that the arm stays at 3050 in the 121-read variant.
    """
    start = [2048, 1500, 2984, 2000, 1190, 2100]
    if samples == 40:
        stamps = np.linspace(0.004, 1.079, samples)
    else:
        stamps = 0.004 + np.arange(samples) * 0.025
    rows = []
    for t in stamps:
        raw = list(start)
        if t >= 0.820:
            raw[2] = int(round(np.interp(t, [0.820, 1.079], [2985, 3050])))
        rows.append({"read_completed": 100.0 + float(t), "torque": [0] * 6, "raw": raw})
    trace = {
        "errors": [], "all_off_sampled": True, "retained_goal_raw": start,
        "before": {"raw": start, "read_completed": 100.0},
        "release_call_started": 100.0, "release_call_completed": 100.002, "after": rows,
    }
    if samples != 40:
        trace["expected_samples"] = samples
    return trace


def release_drift():
    """Drive the real run_controller with a scripted gateway and score its release."""
    from sim2claw import agent_control

    class Gateway:
        connected = True
        identity = types.SimpleNamespace(follower_calibration_sha256="synthetic")
        lower_limits, upper_limits = [-180.0] * 6, [180.0] * 6

        def __init__(self, release):
            self.release, self.now = release, 0.0

        def arm_digital_leader(self, **_kwargs):
            return {"digital_leader_seed_degrees": [0.0] * 6,
                    "loaded_settle": [{"position": [0.0] * 6}]}

        def clock(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

        def release_with_trace(self):
            return self.release

        def close(self):
            pass

    def session(release) -> str:
        agent_control.exclusive_session = lambda *_a, **_k: contextlib.nullcontext()
        agent_control.SyncRoute = lambda *_a, **_k: None
        agent_control.make_digital_gateway = lambda *_a, **_k: Gateway(release)
        try:
            agent_control.run_controller(lambda _t, _m: None, duration_s=1.0, trace={})
        except agent_control.PhysicalGatewayError as error:
            return "rejected_for_drift" if "66 counts" in str(error) else "rejected_unverified"
        return "accepted"

    def run():
        still = _trial_9_release(121)
        for row in still["after"]:
            row["raw"] = list(still["before"]["raw"])
        stuck = _trial_9_release(121)
        stuck["all_off_sampled"] = False
        return {
            "still_arm": session(still),
            "torque_not_off": session(stuck),
            "drift_40_reads": session(_trial_9_release(40)),
            "drift_121_reads": session(_trial_9_release(121)),
        }

    return run


def stale_snapshot():
    """Call the real snapshot handler with an old frame in the shared stream."""
    from sim2claw.control.cameras import SharedCameraStream
    from sim2claw.control.server import ControlHandler

    def get(age_s: float) -> str:
        stream = SharedCameraStream("innomaker_833", manual_push=True)
        stream.start()
        try:
            stream.push_frame(b"frame", t_recv_mono=time.monotonic() - age_s)
            status: list[int] = []
            handler = ControlHandler.__new__(ControlHandler)
            handler.command, handler.path = "GET", "/api/camera/innomaker_833.jpg"
            handler.headers, handler.wfile = {}, io.BytesIO()
            handler.server = types.SimpleNamespace(
                get_or_start_camera_stream=lambda _cam: (stream, False),
                touch_camera_stream=lambda _cam: None,
            )
            handler.send_response = lambda code, *_a: status.append(int(code))
            handler.send_header = lambda *_a: None
            handler.end_headers = lambda: None
            handler.do_GET()
            return f"{status[0]}_{'image' if handler.wfile.getvalue() else 'no_image'}"
        finally:
            stream.stop()

    return lambda: {"fresh": get(0.0), "60s_old": get(60.0)}


PROBES = {
    f.__name__: f
    for f in (
        shaded_claw_history, shaded_claw_verifier, dim_jaw_tip_history, dim_empty_verifier,
        interrupted_vote, release_drift, stale_snapshot,
    )
}

_BLOCKED = {
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto",
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
}


def _block_live_access(event: str, args: tuple) -> None:
    device = event == "open" and str(args[0]).startswith(("/dev/tty", "/dev/cu", "/dev/video"))
    if event in _BLOCKED or device:
        raise PermissionError(f"offline eval blocked {event}")


def main(names: list[str]) -> None:
    import sim2claw

    ready = {name: PROBES[name]() for name in names}  # Imports may shell out. Probes may not.
    sys.addaudithook(_block_live_access)
    print(json.dumps({
        "package": str(Path(sim2claw.__file__).resolve().parent),
        "observed": {name: run() for name, run in ready.items()},
    }))


if __name__ == "__main__":
    main(sys.argv[1:])
