from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sim2claw.physical_canary import (
    EXCITATION_CONTROL_SOURCE,
    GATEWAY_SCHEMA,
    EXECUTION_RECEIPT_SCHEMA,
    NORMALIZATION_PACKET_SCHEMA,
    NORMALIZATION_RECEIPT_SCHEMA,
    PHYSICAL_CANARY_PACKET_SCHEMA,
    PhysicalCanaryError,
    _compile_post_normalization_actions,
    compile_physical_canary_normalization,
    compile_physical_canary_packet,
    execute_physical_canary_normalization,
    execute_physical_canary_packet,
)
from sim2claw.physical_canary_replay import (
    PhysicalCanaryReplayError,
    _pan_play_validation_gates,
    replay_physical_canary_execution,
)
from sim2claw.replay_eligibility import MANIFEST_SCHEMA, action_sha256


PORT = "/dev/follower-fixture"
CALIBRATION = "a" * 64
ANCHOR_DEGREES = np.asarray(
    [-3.6923, -105.0, 99.9121, -105.0, -74.5934, 2.9691], dtype=np.float64
)


def test_pan_play_validation_gate_requires_material_improvement() -> None:
    names = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )

    def metrics(pan_rmse: float, pan_maximum: float, pan_ptp: float):
        return {
            "per_joint": {
                name: {
                    "rmse": (
                        pan_rmse if name == "shoulder_pan" else 0.01
                    ),
                    "maximum_absolute_error": (
                        pan_maximum if name == "shoulder_pan" else 0.02
                    ),
                }
                for name in names
            },
            "pan_excursion_degrees": {
                "simulated": pan_ptp,
                "measured": 1.0,
            },
        }

    thresholds = {
        "minimum_pan_rmse_relative_reduction": 0.5,
        "pan_maximum_absolute_error_degrees_maximum": 0.4,
        "pan_excursion_disagreement_degrees_maximum": 0.25,
        "other_body_joint_rmse_regression_degrees_maximum": 0.02,
    }
    gates, diagnostics = _pan_play_validation_gates(
        metrics(0.4, 0.8, 2.0),
        metrics(0.15, 0.3, 1.1),
        thresholds,
    )
    assert all(gates.values())
    assert diagnostics["pan_rmse_relative_reduction"] == pytest.approx(
        0.625
    )
    failed, _ = _pan_play_validation_gates(
        metrics(0.4, 0.8, 2.0),
        metrics(0.25, 0.3, 1.1),
        thresholds,
    )
    assert (
        failed["pan_rmse_relative_reduction_at_least_fifty_percent"]
        is False
    )


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _preflight() -> dict[str, object]:
    return {
        "schema_version": GATEWAY_SCHEMA,
        "control_source": EXCITATION_CONTROL_SOURCE,
        "real_leader_opened": False,
        "follower_port": PORT,
        "follower_calibration_sha256": CALIBRATION,
        "follower_start_degrees": ANCHOR_DEGREES.tolist(),
        "follower_calibrated_minimum": [-180.0] * 5 + [0.0],
        "follower_calibrated_maximum": [180.0] * 5 + [100.0],
        "physical_follower_torque_enabled": False,
        "device_configuration_rewritten": False,
    }


def _bundle(path: Path, *, elbow_variation: bool = False) -> dict[str, object]:
    degrees = np.repeat(ANCHOR_DEGREES[None, :], 8, axis=0)
    degrees[:, 0] += [0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0, 0.0]
    if elbow_variation:
        degrees[2, 2] += 0.5
    actions = np.deg2rad(degrees).astype("<f8", copy=False)
    raw = actions.tobytes(order="C")
    digest = action_sha256(actions)
    bundle = {
        "schema_version": MANIFEST_SCHEMA,
        "canary_schema_version": "sim2claw.zero_contact_canary_bundle.v1",
        "simulation_only": True,
        "evaluator_admission": False,
        "physical_authority": False,
        "candidate_digest": "b" * 64,
        "identity": {
            "robot": {
                "follower_port": PORT,
                "follower_calibration_sha256": CALIBRATION,
                "gateway_schema": GATEWAY_SCHEMA,
            }
        },
        "initial_state": {"joint_position": actions[0].tolist()},
        "timestamps_seconds": (np.arange(len(actions), dtype=np.float64) / 20.0).tolist(),
        "frozen_action_payload": {
            "encoding": "little_endian_float64_c_order",
            "shape": list(actions.shape),
            "base64": base64.b64encode(raw).decode("ascii"),
            "sha256": digest,
            "simulation_consumer_sha256": digest,
        },
        "requested_actions": actions.tolist(),
        "applied_actions": actions.tolist(),
        "requested_action_sha256": digest,
        "applied_action_sha256": digest,
    }
    _write(path, bundle)
    return bundle


def _receipts(tmp_path: Path, bundle: dict[str, object]) -> tuple[Path, Path]:
    contact_path = tmp_path / "contact.json"
    _write(
        contact_path,
        {
            "candidate_digest": bundle["candidate_digest"],
            "action_consumer_sha256": bundle["frozen_action_payload"]["sha256"],
            "status": "rejected_forbidden_contact",
            "simulation_no_contact_admitted": False,
            "physical_authority": False,
            "native_contact_audit": {
                "first_forbidden_contact": {
                    "body_a": "left_shoulder",
                    "body_b": "left_lower_arm",
                }
            },
        },
    )
    normalization_path = tmp_path / "normalization-result.json"
    _write(
        normalization_path,
        {
            "schema_version": NORMALIZATION_RECEIPT_SCHEMA,
            "status": "completed_follower_normalization",
            "hardware_identity": {
                "gateway_schema": GATEWAY_SCHEMA,
                "follower_port": PORT,
                "follower_calibration_sha256": CALIBRATION,
            },
            "final_actual_degrees": ANCHOR_DEGREES.tolist(),
            "target_degrees": ANCHOR_DEGREES.tolist(),
            "physical_follower_torque_enabled": False,
            "physical_motion_commanded": True,
        },
    )
    return contact_path, normalization_path


class _Gateway:
    def __init__(self) -> None:
        self.samples: list[np.ndarray] = []
        self.closed = False

    def open(self, *, enable_motion: bool, paired_pose_confirmed: bool) -> dict[str, object]:
        assert enable_motion and paired_pose_confirmed
        return {"follower_start_degrees": ANCHOR_DEGREES.tolist()}

    def sample(self, timestamp: float, *, exact_requested_degrees: np.ndarray) -> dict[str, object]:
        del timestamp
        self.samples.append(exact_requested_degrees.copy())
        values = exact_requested_degrees.tolist()
        return {
            "follower_requested_degrees": values,
            "follower_command_degrees": values,
            "follower_actual_position_degrees": values,
            "follower_actual_velocity_degrees_s": [0.0] * 6,
            "precompiled_exact_action": True,
            "rate_limited": False,
            "safety_clamped": False,
            "stalled": False,
            "stalled_joints": [],
        }

    def close(self) -> None:
        self.closed = True


class _StallingGateway(_Gateway):
    def sample(
        self,
        timestamp: float,
        *,
        exact_requested_degrees: np.ndarray,
    ) -> dict[str, object]:
        sample = super().sample(
            timestamp,
            exact_requested_degrees=exact_requested_degrees,
        )
        sample["stalled"] = True
        sample["stalled_joints"] = ["shoulder_pan"]
        return sample


class _Capture:
    def __init__(self, draft: Path | None = None) -> None:
        self.draft = draft
        self.started = False
        self.finished = False
        self.polled = 0

    def bind(self, draft: Path) -> "_Capture":
        self.draft = draft
        return self

    def start(self) -> dict[str, object]:
        assert self.draft is not None
        self.started = True
        return {"started": True}

    def ensure_running(self) -> None:
        assert self.started and not self.finished
        self.polled += 1

    def finish(self, **kwargs: object) -> dict[str, object]:
        del kwargs
        self.finished = True
        assert self.draft is not None
        native = self.draft / "native_dual_camera"
        native.mkdir(parents=True, exist_ok=True)
        files = {
            "report": native / "native_camera_report.json",
            "callbacks": native / "camera_callback_timestamps.jsonl",
            "overhead": native / "overhead.native.mov",
            "wrist": native / "wrist.native.mov",
            "overhead_browser": self.draft / "overhead.mp4",
            "wrist_browser": self.draft / "wrist.mp4",
        }
        for name in ("report", "callbacks"):
            files[name].write_bytes(f"fixture-{name}".encode())
        for name in (
            "overhead",
            "wrist",
            "overhead_browser",
            "wrist_browser",
        ):
            writer = cv2.VideoWriter(
                str(files[name]),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (64, 48),
            )
            assert writer.isOpened()
            for index in range(3):
                writer.write(
                    np.full(
                        (48, 64, 3),
                        20 + index,
                        dtype=np.uint8,
                    )
                )
            writer.release()
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        return {
            "common_session": {
                "session_count": 1,
                "report_path": "native_dual_camera/native_camera_report.json",
                "report_sha256": digest(files["report"]),
                "callback_timestamp_path": (
                    "native_dual_camera/camera_callback_timestamps.jsonl"
                ),
                "callback_timestamp_sha256": digest(files["callbacks"]),
            },
            "overhead": {
                "status": "completed",
                "container_frame_count": 3,
                "browser_frame_count": 3,
                "action_start_video_offset_seconds": 0.1,
                "action_stop_video_offset_seconds": 0.5,
                "action_interval_enclosed_by_callback_frames": True,
                "video_path": "native_dual_camera/overhead.native.mov",
                "video_sha256": digest(files["overhead"]),
                "browser_video_path": "overhead.mp4",
                "browser_video_sha256": digest(files["overhead_browser"]),
            },
            "wrist": {
                "status": "completed",
                "container_frame_count": 3,
                "browser_frame_count": 3,
                "action_start_video_offset_seconds": 0.1,
                "action_stop_video_offset_seconds": 0.5,
                "action_interval_enclosed_by_callback_frames": True,
                "video_path": "native_dual_camera/wrist.native.mov",
                "video_sha256": digest(files["wrist"]),
                "browser_video_path": "wrist.mp4",
                "browser_video_sha256": digest(files["wrist_browser"]),
            },
        }


def _preview(
    actions: np.ndarray, bundle_path: Path, bundle: dict[str, object]
) -> dict[str, object]:
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs/sysid/recorded_action_sysid_v1.json"
    )
    candidate_config = json.loads(config_path.read_text(encoding="utf-8"))
    candidate_config["model"]["calibrated_body_ranges"] = {
        "source_calibration_sha256": CALIBRATION,
        "unit": "degree",
        "joint_names": candidate_config["bindings"]["joint_names"][:5],
        "minimum": [-180.0] * 5,
        "maximum": [180.0] * 5,
    }
    manifest_path = bundle_path.with_name("candidate_manifest.json")
    candidate_config_sha256 = hashlib.sha256(
        json.dumps(
            candidate_config,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    _write(
        manifest_path,
        {
            "schema_version": "sim2claw.geometry_timing_twin_candidate.v1",
            "candidate_digest": bundle["candidate_digest"],
            "candidate_config_sha256": candidate_config_sha256,
            "candidate_config": candidate_config,
            "simulation_only": True,
            "physical_authority": False,
            "evaluator_admission": False,
            "identity": {
                "robot": {
                    "gateway_schema": GATEWAY_SCHEMA,
                    "follower_port": PORT,
                    "follower_calibration_sha256": CALIBRATION,
                }
            },
        },
    )
    return {
        "exact_physical_action_sha256": action_sha256(actions),
        "no_new_or_worsened_kinematic_contact": True,
        "external_contact_pairs": [],
        "candidate_manifest_path": str(manifest_path.resolve()),
        "candidate_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
    }


def test_physical_canary_freshly_freezes_post_normalization_pan_bytes(tmp_path: Path) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle = _bundle(bundle_path)
    contact_path, normalization_path = _receipts(tmp_path, bundle)
    packet_path = tmp_path / "packet.json"
    packet = compile_physical_canary_packet(
        bundle_path,
        packet_path,
        contact_receipt_path=contact_path,
        normalization_receipt_path=normalization_path,
        preflight_fn=_preflight,
        preview_fn=_preview,
    )
    assert packet["schema_version"] == PHYSICAL_CANARY_PACKET_SCHEMA
    payload = packet["frozen_action_payload"]
    actions = np.frombuffer(
        base64.b64decode(payload["base64"]), dtype="<f8"
    ).reshape(payload["shape"])
    assert packet["source_pre_normalization_bundle"]["actions_used_for_hardware"] is False
    assert packet["action_sha256"] != bundle["frozen_action_payload"]["sha256"]
    assert action_sha256(actions) == packet["action_sha256"]
    assert np.array_equal(actions[-1], actions[0])
    assert np.all(actions[:, 1:] == actions[0, 1:])
    assert np.max(np.abs(actions[:, 0] - actions[0, 0])) == 1.0
    assert actions.shape == (57, 6)
    assert np.all(actions[-20:] == actions[0])
    assert packet["final_anchor_hold_seconds"] == 1.0
    assert packet["pan_direction"] == 1
    assert packet["pan_play_preexecution_prediction"] is None
    assert packet["post_normalization_simulation_preview"][
        "exact_physical_action_sha256"
    ] == packet["action_sha256"]


def test_physical_canary_negative_first_reverses_only_pan() -> None:
    positive, positive_timestamps, _ = _compile_post_normalization_actions(
        ANCHOR_DEGREES,
        pan_direction=1,
    )
    negative, negative_timestamps, _ = _compile_post_normalization_actions(
        ANCHOR_DEGREES,
        pan_direction=-1,
    )
    assert positive.shape == negative.shape == (57, 6)
    assert np.array_equal(positive_timestamps, negative_timestamps)
    assert np.array_equal(positive[:, 1:], negative[:, 1:])
    assert np.allclose(
        positive[:, 0] - ANCHOR_DEGREES[0],
        -(negative[:, 0] - ANCHOR_DEGREES[0]),
    )
    assert negative[5, 0] < negative[0, 0]
    assert np.all(negative[-20:] == negative[0])
    with pytest.raises(PhysicalCanaryError, match="exactly -1 or \\+1"):
        _compile_post_normalization_actions(
            ANCHOR_DEGREES,
            pan_direction=0,
        )


def test_physical_canary_freezes_separate_pan_play_prediction(
    tmp_path: Path,
) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle = _bundle(bundle_path)
    contact_path, normalization_path = _receipts(tmp_path, bundle)
    baseline = compile_physical_canary_packet(
        bundle_path,
        tmp_path / "baseline-packet.json",
        contact_receipt_path=contact_path,
        normalization_receipt_path=normalization_path,
        preflight_fn=_preflight,
        preview_fn=_preview,
    )
    pan_contract_path = tmp_path / "pan-play-contract.json"
    _write(
        pan_contract_path,
        {"schema_version": "fixture.pan-play-contract.v1"},
    )
    contract_sha256 = hashlib.sha256(
        pan_contract_path.read_bytes()
    ).hexdigest()
    diagnostic_path = tmp_path / "pan-play-receipt.json"
    _write(
        diagnostic_path,
        {
            "schema_version": (
                "sim2claw.shoulder_pan_play_diagnostic_receipt.v1"
            ),
            "status": "retrospective_validation_passed_no_promotion",
            "contract": {
                "path": str(pan_contract_path.resolve()),
                "sha256": contract_sha256,
            },
            "baseline_candidate_config_canonical_sha256": (
                baseline["preexecution_dynamic_prediction"][
                    "candidate_config_sha256"
                ]
            ),
            "source_split": {
                "fit": {
                    "packet_sha256": "1" * 64,
                    "execution_receipt_sha256": "2" * 64,
                    "joint_samples_sha256": "3" * 64,
                }
            },
            "selection": {"selected_radius_degrees": 0.4},
            "retrospective_validation": {
                "gates": {"fixture_gate": True}
            },
            "parameter_fitting_performed": True,
            "parameter_promoted": False,
            "promotion_eligible": False,
            "physical_authority": False,
        },
    )
    packet = compile_physical_canary_packet(
        bundle_path,
        tmp_path / "negative-first-packet.json",
        contact_receipt_path=contact_path,
        normalization_receipt_path=normalization_path,
        pan_direction=-1,
        pan_play_diagnostic_receipt_path=diagnostic_path,
        preflight_fn=_preflight,
        preview_fn=_preview,
    )
    baseline_prediction = packet["preexecution_dynamic_prediction"]
    candidate_prediction = packet["pan_play_preexecution_prediction"]
    assert packet["pan_direction"] == -1
    assert (
        candidate_prediction["physical_action_sha256"]
        == baseline_prediction["physical_action_sha256"]
        == packet["action_sha256"]
    )
    assert (
        candidate_prediction["mapped_simulator_action_sha256"]
        == baseline_prediction["mapped_simulator_action_sha256"]
    )
    assert candidate_prediction["uses_previously_fitted_parameter"] is True
    assert candidate_prediction["parameter_fitting_performed"] is False
    assert candidate_prediction["promotion_authority"] is False
    assert (
        candidate_prediction["pan_play_diagnostic"][
            "selected_radius_degrees"
        ]
        == 0.4
    )
    assert (
        candidate_prediction["simulated_joint_position_sha256"]
        != baseline_prediction["simulated_joint_position_sha256"]
    )


def test_normalization_plan_is_bounded_and_execution_is_torque_off(tmp_path: Path) -> None:
    plan_path = tmp_path / "normalization-plan.json"
    plan = compile_physical_canary_normalization(
        plan_path,
        preflight_fn=lambda: {
            **_preflight(),
            "follower_start_degrees": [-3.6923, -108.0, 99.9121, -108.0, -74.5934, 2.9691],
            "follower_calibrated_minimum": [-180.0, -107.0, -180.0, -107.0, -180.0, 0.0],
        },
    )
    assert plan["schema_version"] == NORMALIZATION_PACKET_SCHEMA
    assert plan["changed_joint_indices"] == [1, 3]
    assert plan["timestamps_seconds"][0] == 0.2
    assert np.all(np.asarray(plan["actions_degrees"])[0] >= np.asarray(plan["calibrated_minimum_degrees"]))
    assert plan["actions_degrees"][0][1] == -107.0
    assert plan["actions_degrees"][0][1] != plan["anchor_degrees"][1]
    assert max(abs(a - b) for a, b in zip(plan["anchor_degrees"], plan["target_degrees"])) <= 5.0
    assert plan["target_degrees"][1] == -107.0
    assert plan["target_degrees"][3] == -107.0


@pytest.mark.parametrize("wrist_minimum", [-105.0, -104.3])
def test_normalization_checks_observed_hold_before_opening_gateway(
    tmp_path: Path, wrist_minimum: float,
) -> None:
    plan_path = tmp_path / "normalization-plan.json"
    receipt_path = tmp_path / "normalization-receipt.json"
    preflight = _preflight()
    preflight["follower_calibrated_minimum"] = [-180.0] * 3 + [wrist_minimum, -180.0, 0.0]
    plan = compile_physical_canary_normalization(plan_path, preflight_fn=lambda: preflight)
    plan["physical_packet_execution_admitted"] = True
    plan["independent_review"] = {
        "reviewer": "fixture-reviewer",
        "reviewed_at": "2026-12-03T00:00:00Z",
        "decision_id": "fixture-admission",
        "bounded_normalization_reviewed": True,
        "clear_workspace_acknowledged": True,
    }
    del plan["plan_sha256"]
    plan["plan_sha256"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    _write(plan_path, plan)
    gateway = _Gateway()

    def gateway_factory(_identity: object) -> _Gateway:
        if wrist_minimum > ANCHOR_DEGREES[3]:
            pytest.fail("An out-of-range normalization attempted to construct a gateway")
        return gateway

    def execute() -> dict[str, object]:
        return execute_physical_canary_normalization(
            plan_path, receipt_path, operator_acknowledged=True,
            preflight_fn=lambda: preflight, gateway_factory=gateway_factory,
            clock_fn=lambda: 0.0, sleep_fn=lambda _: None,
        )

    if wrist_minimum > ANCHOR_DEGREES[3]:
        with pytest.raises(PhysicalCanaryError, match="normalization startup hold"):
            execute()
        assert not receipt_path.exists()
    else:
        result = execute()
        assert result["completed_samples"] == len(plan["actions_degrees"])
        assert gateway.closed
        np.testing.assert_array_equal(gateway.samples, plan["actions_degrees"])


def test_physical_canary_execution_requires_admission_and_never_overwrites(tmp_path: Path) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle = _bundle(bundle_path)
    contact_path, normalization_path = _receipts(tmp_path, bundle)
    packet_path = tmp_path / "packet.json"
    compile_physical_canary_packet(bundle_path, packet_path, contact_receipt_path=contact_path, normalization_receipt_path=normalization_path, preflight_fn=_preflight, preview_fn=_preview)
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    packet["physical_packet_execution_admitted"] = True
    packet["independent_review"] = {
        "reviewer": "fixture-reviewer",
        "reviewed_at": "2026-07-25T00:00:00Z",
        "decision_id": "fixture-canary",
        "frozen_action_reviewed": True,
        "hardware_clear_workspace_acknowledged": True,
        "hardware_readiness_acknowledged": True,
        "diagnostic_sim_model_mismatch_acknowledged": True,
    }
    packet["plan_sha256"] = hashlib.sha256(json.dumps({k: v for k, v in packet.items() if k != "plan_sha256"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    packet_path.write_text(json.dumps(packet, sort_keys=True) + "\n", encoding="utf-8")
    gateway = _Gateway()
    capture = _Capture()
    result = execute_physical_canary_packet(packet_path, tmp_path / "execution", operator_acknowledged=True, preflight_fn=_preflight, gateway_factory=lambda identity: gateway, capture_factory=lambda path: capture.bind(path), clock_fn=lambda: 0.0, sleep_fn=lambda delay: None)
    assert result["schema_version"] == EXECUTION_RECEIPT_SCHEMA
    assert result["physical_follower_torque_enabled"] is False
    assert result["physical_motion_commanded"] is True
    assert result["final_settled_sample_count"] == 5
    assert result["final_settled_samples_within_tolerance"] is True
    assert gateway.closed and capture.started and capture.finished
    assert capture.polled == result["completed_samples"] + 1
    with pytest.raises(PhysicalCanaryError, match="overwrite"):
        execute_physical_canary_packet(packet_path, tmp_path / "execution", operator_acknowledged=True, preflight_fn=_preflight, gateway_factory=lambda identity: _Gateway(), capture_factory=lambda path: _Capture(path), clock_fn=lambda: 0.0, sleep_fn=lambda delay: None)


def test_physical_canary_review_rejects_false_strings_and_bad_timestamp(
    tmp_path: Path,
) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle = _bundle(bundle_path)
    contact_path, normalization_path = _receipts(tmp_path, bundle)
    packet_path = tmp_path / "packet.json"
    compile_physical_canary_packet(
        bundle_path,
        packet_path,
        contact_receipt_path=contact_path,
        normalization_receipt_path=normalization_path,
        preflight_fn=_preflight,
        preview_fn=_preview,
    )
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    packet["physical_packet_execution_admitted"] = True
    packet["independent_review"] = {
        "reviewer": "fixture-reviewer",
        "reviewed_at": "not-a-timestamp",
        "decision_id": "fixture-rejected-review",
        "frozen_action_reviewed": "false",
        "hardware_clear_workspace_acknowledged": "false",
        "hardware_readiness_acknowledged": "false",
        "diagnostic_sim_model_mismatch_acknowledged": "false",
    }
    packet["plan_sha256"] = hashlib.sha256(
        json.dumps(
            {
                key: value
                for key, value in packet.items()
                if key != "plan_sha256"
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    packet_path.write_text(
        json.dumps(packet, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(PhysicalCanaryError, match="independently admitted"):
        execute_physical_canary_packet(
            packet_path,
            tmp_path / "execution",
            operator_acknowledged=True,
            preflight_fn=_preflight,
            gateway_factory=lambda identity: _Gateway(),
            capture_factory=lambda path: _Capture(path),
            clock_fn=lambda: 0.0,
            sleep_fn=lambda delay: None,
        )


def test_physical_canary_stall_warning_aborts_and_closes_gateway(
    tmp_path: Path,
) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle = _bundle(bundle_path)
    contact_path, normalization_path = _receipts(tmp_path, bundle)
    packet_path = tmp_path / "packet.json"
    compile_physical_canary_packet(
        bundle_path,
        packet_path,
        contact_receipt_path=contact_path,
        normalization_receipt_path=normalization_path,
        preflight_fn=_preflight,
        preview_fn=_preview,
    )
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    packet["physical_packet_execution_admitted"] = True
    packet["independent_review"] = {
        "reviewer": "fixture-reviewer",
        "reviewed_at": "2026-07-27T00:00:00Z",
        "decision_id": "fixture-stall-rejection",
        "frozen_action_reviewed": True,
        "hardware_clear_workspace_acknowledged": True,
        "hardware_readiness_acknowledged": True,
        "diagnostic_sim_model_mismatch_acknowledged": True,
    }
    packet["plan_sha256"] = hashlib.sha256(
        json.dumps(
            {
                key: value
                for key, value in packet.items()
                if key != "plan_sha256"
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    packet_path.write_text(
        json.dumps(packet, sort_keys=True) + "\n", encoding="utf-8"
    )
    gateway = _StallingGateway()

    with pytest.raises(PhysicalCanaryError, match="stalled"):
        execute_physical_canary_packet(
            packet_path,
            tmp_path / "execution",
            operator_acknowledged=True,
            preflight_fn=_preflight,
            gateway_factory=lambda identity: gateway,
            capture_factory=lambda path: _Capture(path),
            clock_fn=lambda: 0.0,
            sleep_fn=lambda delay: None,
        )

    assert gateway.closed is True


def test_exact_mixed_unit_canary_roundtrips_without_promoting_transform(
    tmp_path: Path,
) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle = _bundle(bundle_path)
    contact_path, normalization_path = _receipts(tmp_path, bundle)
    packet_path = tmp_path / "packet.json"
    compile_physical_canary_packet(
        bundle_path,
        packet_path,
        contact_receipt_path=contact_path,
        normalization_receipt_path=normalization_path,
        preflight_fn=_preflight,
        preview_fn=_preview,
    )
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    packet["physical_packet_execution_admitted"] = True
    packet["independent_review"] = {
        "reviewer": "fixture-reviewer",
        "reviewed_at": "2026-07-27T00:00:00Z",
        "decision_id": "fixture-canary-replay",
        "frozen_action_reviewed": True,
        "hardware_clear_workspace_acknowledged": True,
        "hardware_readiness_acknowledged": True,
        "diagnostic_sim_model_mismatch_acknowledged": True,
    }
    packet["plan_sha256"] = hashlib.sha256(
        json.dumps(
            {
                key: value
                for key, value in packet.items()
                if key != "plan_sha256"
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    packet_path.write_text(
        json.dumps(packet, sort_keys=True) + "\n", encoding="utf-8"
    )

    execution_directory = tmp_path / "execution"
    execute_physical_canary_packet(
        packet_path,
        execution_directory,
        operator_acknowledged=True,
        preflight_fn=_preflight,
        gateway_factory=lambda identity: _Gateway(),
        capture_factory=lambda path: _Capture(path),
        clock_fn=lambda: 0.0,
        sleep_fn=lambda delay: None,
    )
    result = replay_physical_canary_execution(
        packet_path,
        execution_directory / "execution_receipt.json",
        tmp_path / "reverse-replay",
    )
    episode = json.loads(
        (tmp_path / "reverse-replay/episode.json").read_text(
            encoding="utf-8"
        )
    )

    assert result["diagnostic_bounds_satisfied"] is True
    assert (
        result["status"]
        == "prospective_diagnostic_bounds_satisfied_no_promotion"
    )
    assert result["promotion_eligible"] is False
    assert result["zero_fit"] is True
    assert result["action_identity"]["physical_action_bytes_unchanged"] is True
    assert (
        episode["simulator_actions"][0][5]
        == pytest.approx(ANCHOR_DEGREES[5] * 0.0191986 - 0.17453)
    )

    rows_path = execution_directory / "joint_samples.jsonl"
    rows = rows_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(rows[0])
    first["rate_limited"] = True
    rows[0] = json.dumps(first, sort_keys=True)
    rows_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    receipt_path = execution_directory / "execution_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["joint_samples_sha256"] = hashlib.sha256(
        rows_path.read_bytes()
    ).hexdigest()
    receipt_path.write_text(
        json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(PhysicalCanaryReplayError, match="modification"):
        replay_physical_canary_execution(
            packet_path,
            receipt_path,
            tmp_path / "rejected-replay",
        )
