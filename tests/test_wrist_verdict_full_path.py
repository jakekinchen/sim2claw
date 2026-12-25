"""A post-lift verdict needs two agreeing frames, through the real capture path.

The two open cases in evals/control_regressions call the single-frame analyzer
directly. Here the same drawings go through verify_grasp_after_lift, where the
light checks must turn them into "not confirmed" and never into a wrong verdict.
Every frame is synthetic. This says nothing about real wrist images.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from evals.control_regressions.probes import _dim, _jaws, _lower_shade, _verdict
from sim2claw.control.cameras import CameraFrame
from sim2claw.control.wrist_observer import WristCalibration, WristObserver, analyze_grasp_verify_frame


class _Arm:
    def pose_at(self, *_args, **_kwargs):
        return {"ok": True, "positions": {"gripper": 8.0}, "skew_ms": 0.0}


def _jpeg(image: np.ndarray, seed: int = 0) -> bytes:
    # Without sensor grain the verifier rejects a drawing as blurred.
    grain = np.random.default_rng(seed).normal(0, 4, (720, 1280, 1))
    noisy = np.clip(image + grain, 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", noisy)[1].tobytes()


def _verify(jpegs: list[bytes | None], attempts: int) -> str:
    frames = iter(enumerate(jpegs, start=1))

    def provide(_after):
        # A damaged frame may be recaptured, so the supply can run out: that is a timeout.
        seq, jpeg = next(frames, (0, None))
        return None if jpeg is None else CameraFrame("innomaker_312", seq, 0.0, 0.0, 0.0, jpeg)

    observer = WristObserver(calibration=WristCalibration(), frame_provider=provide, sleeper=lambda _s: None)
    return _verdict(
        observer.verify_grasp_after_lift(_Arm(), after_mono=0.0, max_attempts=attempts, held_gripper_pct=8.0)
    )


@pytest.mark.parametrize("attempts", [2, 3, 4])
def test_no_sequence_gives_a_verdict_without_two_frames_that_show_it(attempts: int) -> None:
    """H held, E empty, x camera timeout, j damaged image."""
    shots = {"H": _jpeg(_jaws(pawn=True)), "E": _jpeg(_jaws(pawn=False)), "x": None, "j": b"junk"}
    got = {
        "".join(s): _verify([shots[k] for k in s], attempts)
        for s in itertools.product("HExj", repeat=attempts)
    }

    unsupported = {
        s: v
        for s, v in got.items()
        if (v == "held" and s.count("H") < 2) or (v == "empty" and s.count("E") < 2)
    }
    assert unsupported == {}
    # Clear agreement must still be answered, or refusing everything would pass.
    assert got["H" * attempts] == "held"
    assert got["E" * attempts] == "empty"


@pytest.mark.parametrize(
    ("image", "wrong"),
    [
        *[pytest.param(_dim(_jaws(pawn=False), gain), "held", id=f"empty-dim-{gain}") for gain in (0.55, 0.58, 0.61)],
        *[
            pytest.param(_dim(_jaws(pawn=True), _lower_shade(shade)), "empty", id=f"held-shaded-{shade}")
            for shade in (0.35, 0.4, 0.45)
        ],
    ],
)
def test_a_misread_single_frame_never_becomes_a_verdict(image: np.ndarray, wrong: str) -> None:
    # The analyzer still misreads this frame. If that is fixed, drop this line with the eval's open case.
    assert _verdict(analyze_grasp_verify_frame(image, cal=WristCalibration())) == wrong
    assert _verify([_jpeg(image, seed) for seed in range(4)], 4) != wrong
