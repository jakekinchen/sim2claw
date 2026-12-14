"""In-memory scoring fixtures only. No observations, sessions or hardware calls."""

import json
import math
import random
from pathlib import Path

import pytest

from sim2claw.motion_qualification import evaluate_pairs, physical_outcome

SPEC = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "configs/evaluations/pendant_unloaded_xy_v1.json"
    ).read_text()
)
START = [-4.0, -60.0, 55.0, -54.0, -72.0, 2.0]
BINDING = "a" * 64
WRITE = "follower_command_call_completed_monotonic_seconds"
READ = "follower_position_read_completed_monotonic_seconds"


def prediction(angle):
    rad = math.radians(angle)
    target = [0.008 * math.cos(rad), 0.008 * math.sin(rad), 0.2]
    return {
        "original_m": target,
        "intents": [
            {
                "t": 0.065 + i / 10,
                "request_m": target.copy(),
                "admitted_mm": [v * 1000 for v in target],
                "blocked": False,
            }
            for i in range(20)
        ],
    }


def fixture_pair(index, angle):
    from release_fixture import stationary_release

    target = prediction(angle)["original_m"]
    sid = f"fixture-{index}"
    trace = []
    for tick in range(40):
        intent = 100.0 + (tick // 2) / 10
        tx = 100.035 + tick / 20
        trace.append(
            {
                "observability_timestamps": {WRITE: tx, READ: tx + 0.003},
                "intent_received_monotonic_s": intent,
                "intent_generation": tick // 2 + 1,
                "intent_stale": False,
                "intent_blocked": False,
                "original_requested_tcp_xyz_m": target.copy(),
                "requested": target.copy(),
                "command": START.copy(),
                "actual": START.copy(),
            }
        )
    return {
        "index": index,
        "binding_sha256": BINDING,
        "direction_deg": angle,
        "independent_session": f"fixture-block-{index}",
        "receipt": {
            "session_id": sid,
            "proof_class": "physical_operator_gated_pendant_live_drag",
            "stop_reason": "deadman_released",
            "final_state": "stopped",
            "release_verified": True,
            "release_report": stationary_release(),
            "error": None,
            "feedforward_active": True,
            "speed_percent": 75,
            "measured_start_degrees": START.copy(),
            "samples_completed": len(trace),
            "trace": trace,
        },
        "external": {
            "session_id": sid,
            "source": "independent_3d_tool_tracker",
            "frame": "workcell_m",
            "total_bound_mm": 0.5,
            # Bracket both dwell edges rather than sampling precisely at them.
            "samples": [[101.725 + i / 20, *target] for i in range(7)],
        },
    }


@pytest.fixture
def pair():
    return fixture_pair(1, 0)


def outcome(pair):
    return physical_outcome(
        pair["receipt"],
        pair["external"],
        prediction(pair["direction_deg"]),
        START,
        SPEC,
    )


def test_passing_dwell_includes_external_uncertainty(pair):
    pair["external"]["samples"][2][2] = 0.0024
    assert outcome(pair) == "pass"
    # 2.6 mm is inside the tolerance alone but outside after adding uncertainty.
    pair["external"]["samples"][2][2] = 0.0026
    assert outcome(pair) == "physical_miss_or_uncertain"


def test_rejects_fixture_proof_class(pair):
    pair["receipt"]["proof_class"] = "simulation"
    with pytest.raises(ValueError, match="physical"):
        outcome(pair)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("stop_reason", "deadman_heartbeat_timeout", "execution"),
        ("final_state", "aborted", "execution"),
        ("release_verified", False, "execution"),
        ("error", "tracking_error_limit_exceeded", "execution"),
        ("feedforward_active", False, "configuration"),
        ("speed_percent", 50, "configuration"),
        ("measured_start_degrees", [-3.7, *START[1:]], "start"),
        ("measured_start_degrees", [*START[:5], 3.1], "start"),
        ("samples_completed", 39, "missing_trace"),
        ("trace", [], "missing_trace"),
    ],
)
def test_execution_and_coverage_failures(pair, field, value, reason):
    pair["receipt"][field] = value
    assert outcome(pair) == reason


@pytest.mark.parametrize(
    "field,value",
    [
        ("intent_stale", True),
        ("intent_blocked", True),
        ("intent_received_monotonic_s", 200.0),
        ("intent_generation", 99),
        ("command", [math.nan] * 6),
        ("actual", [False] * 6),
        ("original_requested_tcp_xyz_m", [0.0, 0.0, 0.2]),
        ("requested", [0.0, 0.0, 0.2]),
        ("observability_timestamps", {WRITE: 100.236, READ: 100.235}),
        ("observability_timestamps", {WRITE: 100.18, READ: 100.238}),
    ],
)
def test_bad_command_or_target_stream_never_passes(pair, field, value):
    pair["receipt"]["trace"][4][field] = value
    assert outcome(pair) != "pass"


def test_large_read_gap_even_with_all_intents_present(pair):
    trace = pair["receipt"]["trace"]
    # Remove one tick while retaining all generations and both dwell endpoints.
    del trace[5]
    trace[5]["observability_timestamps"][READ] += 0.01
    pair["receipt"]["samples_completed"] = len(trace)
    assert outcome(pair) != "pass"


def test_intent_schedule_drift_despite_fresh_ticks(pair):
    for tick in pair["receipt"]["trace"][4:6]:
        tick["intent_received_monotonic_s"] += 0.030
    assert outcome(pair) == "intent_timing"


def test_missing_last_intent_with_complete_external_observations(pair):
    receipt = pair["receipt"]
    del receipt["trace"][-2:]
    receipt["samples_completed"] = len(receipt["trace"])
    assert outcome(pair) == "short_gesture"


@pytest.mark.parametrize("bound", [None, 0.0, -0.5, math.nan, math.inf, True])
def test_external_bound_must_be_known(pair, bound):
    pair["external"]["total_bound_mm"] = bound
    assert outcome(pair) == "unknown_uncertainty"


@pytest.mark.parametrize(
    "index,reason",
    [(0, "unobserved_window"), (-1, "unobserved_window"), (2, "external_gap")],
)
def test_external_dwell_must_have_continuous_coverage(pair, index, reason):
    del pair["external"]["samples"][index]
    assert outcome(pair) == reason


def test_external_repeated_timestamp(pair):
    samples = pair["external"]["samples"]
    samples[3][0] = samples[2][0]
    assert outcome(pair) == "external_clock"


@pytest.mark.parametrize(
    "field,value",
    [
        ("source", "encoder_fk"),
        ("frame", "camera_m"),
        ("samples", []),
        ("samples", [[100.0, 0.0, 0.0, math.nan]]),
    ],
)
def test_missing_independent_evidence(pair, field, value):
    pair["external"][field] = value
    assert outcome(pair) == "missing_external"


@pytest.fixture
def design():
    rng = random.Random(SPEC["seed"])
    order = [rng.choice(SPEC["directions_deg"]) for _ in range(SPEC["session_count"])]
    manifest = {
        "spec": SPEC,
        "order": order,
        "coverage": {"start_degrees": {SPEC["start"]: START}},
    }
    nominal = {angle: prediction(angle) for angle in SPEC["directions_deg"]}
    return manifest, nominal, BINDING


def test_fixed_design_keeps_failures_and_waits_for_full_count(design):
    pairs = [fixture_pair(i, angle) for i, angle in enumerate(design[0]["order"], 1)]
    assert evaluate_pairs(*design, pairs[:-1])["status"] == "pending"
    assert evaluate_pairs(*design, pairs)["status"] == "pass"
    pairs[1]["external"] = None
    result = evaluate_pairs(*design, pairs)
    assert result["status"] == "fail"
    assert result["outcomes"][1] == "missing_external"
    assert result["successes"] == 58


@pytest.mark.parametrize(
    "defect",
    ["receipt", "independent_session", "external", "binding", "direction", "index"],
)
def test_reused_or_unmatched_observations_rejected(design, defect):
    first, second = [
        fixture_pair(i, angle) for i, angle in enumerate(design[0]["order"][:2], 1)
    ]
    if defect == "receipt":
        second["receipt"]["session_id"] = second["external"]["session_id"] = first[
            "receipt"
        ]["session_id"]
    elif defect == "independent_session":
        second["independent_session"] = first["independent_session"]
    elif defect == "external":
        second["external"]["session_id"] = first["receipt"]["session_id"]
    elif defect == "binding":
        second["binding_sha256"] = "b" * 64
    elif defect == "direction":
        second["direction_deg"] = (second["direction_deg"] + 15) % 360
    else:
        second["index"] += 1
    with pytest.raises(ValueError):
        evaluate_pairs(*design, [first, second])


def test_qualifying_release_follows_final_read(pair):
    report = pair["receipt"]["release_report"]
    for row in [report["before"], *report["after"]]:
        row["read_completed"] -= 1
    report["release_call_started"] -= 1
    report["release_call_completed"] -= 1
    assert outcome(pair) == "release"


def test_qualifying_release_needs_evidence_beyond_summary(pair):
    report = pair["receipt"].pop("release_report")
    assert outcome(pair) == "release"
    pair["receipt"]["release_report"] = report
    report["after"][33]["raw"][2] += 66
    assert outcome(pair) == "release"
