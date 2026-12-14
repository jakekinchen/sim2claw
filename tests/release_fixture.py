"""Stationary simulated release. No claim about passive dynamics."""

from sim2claw.release_evidence import INTERVAL_S, RELEASE_SAMPLES


def stationary_release(off=True):
    return {
        "expected_samples": RELEASE_SAMPLES,
        "retained_goal_raw": [2048] * 6,
        "all_off_sampled": off,
        "errors": [] if off else ["servo_3_torque_bit_stuck"],
        "before": {"raw": [2048] * 6, "read_completed": 102.0},
        "release_call_started": 102.0,
        "release_call_completed": 102.001,
        "after": [
            {
                "read_completed": 102.002 + n * INTERVAL_S,
                "torque": [0, 0, int(not off), 0, 0, 0],
                "raw": [2048] * 6,
            }
            for n in range(RELEASE_SAMPLES)
        ],
    }
