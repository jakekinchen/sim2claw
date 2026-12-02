"""Offline imitation and CPU evaluation of a small spiking SO-101 controller."""

from __future__ import annotations

import hashlib
import io
import json
import platform
from pathlib import Path

import mujoco
import numpy as np

from .groot_chess import (
    evaluate_groot_sampled_policy,
    groot_task_contract_sha256,
    load_groot_task_contract,
)
from .groot_execution import sample_phase
from .offline_waypoints import load_training_trajectories
from .scene import board_square_center, registered_board_center

ESPIKIFY_REVISION = "c67539e2f2b943c8278e7c3b7bd52dbf73371025"
MODELS = ("dense", "spiking")
HIDDEN = 64
ALPHA = 0.5
BETA = 0.6
THRESHOLD = 0.65
EPOCHS = 100
LEARNING_RATE = 0.003
SEED = 20261201
SCHEMA = "sim2claw.offline_spiking_chess.v1"


def _phase_schedule_sha256(contract):
    schedule = contract["episode"]["phase_physics_steps"].items()
    payload = json.dumps(list(schedule), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _episode_context(contract, split):
    episode = contract["episode"]
    phases = (*episode["phase_physics_steps"], "settle")
    intervals = (*episode["phase_physics_steps"].values(), episode["settle_steps_after"])
    decisions = sum(intervals) // episode["sample_every_physics_steps"]
    phase_index = np.array(
        [phases.index(sample_phase(contract, step)) for step in range(decisions)]
    )
    phase_clock = np.empty(decisions, dtype=np.float32)
    for index in range(len(phases)):
        active = phase_index == index
        phase_clock[active] = np.arange(active.sum()) / max(1, active.sum() - 1)
    clock = np.column_stack(
        (np.eye(len(phases), dtype=np.float32)[phase_index], phase_clock)
    )

    center = registered_board_center(contract["scene"]["scene_id"])
    cases = {case["case_id"]: case for case in contract[f"{split}_cases"]}
    pieces = sorted({case["piece"] for case in contract["training_cases"]})
    contexts = []
    for row in contract[f"{split}_episodes"]:
        case = cases[row["case_id"]]
        goal = board_square_center(
            case["target_square"], board_center_in_table_frame_xy_m=center
        )[:2]
        piece = [float(name == case["piece"]) for name in pieces]
        reset = np.float32((*goal, *row["piece_planar_offset_m"], *piece))
        fixed_inputs = np.broadcast_to(reset, (decisions, len(reset)))
        contexts.append(np.column_stack((fixed_inputs, clock)))
    return contexts


def _dataset(root, contract):
    trajectories = load_training_trajectories(root)
    contexts = _episode_context(contract, "training")
    observations = np.stack([row.joint_position_rad for row in trajectories])
    actions = np.stack([row.joint_target_rad for row in trajectories])
    features = np.concatenate((observations, np.stack(contexts)), axis=-1)
    receipt = hashlib.sha256((root / "dataset_receipt.json").read_bytes()).hexdigest()
    return features, actions - observations, receipt


def _standardize_training(features, residual):
    feature_mean = features.mean(axis=(0, 1))
    feature_scale = np.maximum(features.std(axis=(0, 1)), np.float32(1e-5))
    action_mean = residual.mean(axis=(0, 1))
    action_scale = np.maximum(residual.std(axis=(0, 1)), np.float32(1e-5))
    return {
        "feature_mean": feature_mean,
        "feature_scale": feature_scale,
        "action_mean": action_mean,
        "action_scale": action_scale,
    }


def _normalized(features, checkpoint):
    normalized = (features - checkpoint["feature_mean"]) / checkpoint["feature_scale"]
    constant = np.ones((*normalized.shape[:-1], 1), dtype=np.float32)
    return np.concatenate((normalized, constant), axis=-1)


def _fit(kind, x, y):
    import torch
    from torch.nn import functional as F

    features = torch.from_numpy(x)
    targets = torch.from_numpy(y)
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    weights = [
        torch.nn.Parameter(torch.randn(HIDDEN, x.shape[-1], generator=rng) * 0.16),
        torch.nn.Parameter(torch.randn(HIDDEN, HIDDEN, generator=rng) * 0.025),
        torch.nn.Parameter(torch.randn(y.shape[-1], HIDDEN, generator=rng) * 0.03),
    ]
    input_weights, recurrent_weights, readout_weights = weights
    optimizer = torch.optim.Adam(weights, lr=LEARNING_RATE)
    for _ in range(EPOCHS):
        current = voltage = activation = features.new_zeros((len(features), HIDDEN))
        activations = []
        for drive in F.linear(features, input_weights).unbind(dim=1):
            current = ALPHA * current + (drive + F.linear(activation, recurrent_weights))
            voltage = BETA * voltage + current
            if kind == "spiking":
                spikes = (voltage > THRESHOLD).to(voltage.dtype)
                surrogate = torch.sigmoid(5.0 * (voltage - THRESHOLD))
                activation = spikes + (surrogate - surrogate.detach())
                voltage = voltage * (1.0 - spikes)
            else:
                activation = torch.tanh(voltage)
            activations.append(activation)
        predicted = F.linear(torch.stack(activations, dim=1), readout_weights)
        loss = F.smooth_l1_loss(predicted, targets)
        if not torch.isfinite(loss):
            raise ValueError(f"{kind} training diverged")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True)
        optimizer.step()
    return {
        "input_weights": input_weights.detach().numpy(),
        "recurrent_weights": recurrent_weights.detach().numpy(),
        "readout_weights": readout_weights.detach().numpy(),
    }


def train_offline_spiking(training_root: Path, output: Path) -> dict:
    """Fit both CPU models from verified nominal demonstrations and save weights."""
    import torch

    contract = load_groot_task_contract()
    features, residual, receipt = _dataset(training_root, contract)
    norm = _standardize_training(features, residual)
    x = _normalized(features, norm)
    y = (residual - norm["action_mean"]) / norm["action_scale"]
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = {}
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for kind in MODELS:
            weights = _fit(kind, x, y)
            checkpoint = output / f"{kind}.npz"
            with checkpoint.open("xb") as handle:
                np.savez(
                    handle,
                    schema=SCHEMA,
                    kind=kind,
                    task_sha256=groot_task_contract_sha256(),
                    phase_schedule_sha256=_phase_schedule_sha256(contract),
                    training_receipt_sha256=receipt,
                    **norm,
                    **weights,
                )
            checkpoints[kind] = _sha256(checkpoint)
    finally:
        torch.set_num_threads(prior_threads)
    return {
        "schema": SCHEMA,
        "proof_class": "offline_imitation_fit_from_historical_simulation",
        "training_receipt_sha256": receipt,
        "training_episode_count": len(x),
        "training_rows": int(x.shape[0] * x.shape[1]),
        "held_out_demonstration_rows_read": 0,
        "checkpoint_sha256": checkpoints,
        "training": {"seed": SEED, "epochs": EPOCHS, "learning_rate": LEARNING_RATE},
        "runtime": {"torch": torch.__version__, "numpy": np.__version__, "device": "cpu", "dtype": "fp32"},
    }


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_checkpoint(path, kind, contract, receipt, feature_count, action_count):
    payload = path.read_bytes()
    archive = np.load(io.BytesIO(payload), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"{kind} checkpoint must be an NPZ archive")
    with archive as bundle:
        metadata = {
            "schema": SCHEMA,
            "kind": kind,
            "task_sha256": groot_task_contract_sha256(),
            "phase_schedule_sha256": _phase_schedule_sha256(contract),
            "training_receipt_sha256": receipt,
        }
        if any(
            key not in bundle or bundle[key].shape != () or bundle[key].item() != value
            for key, value in metadata.items()
        ):
            raise ValueError(f"{kind} checkpoint identity mismatch")
        shapes = {
            "feature_mean": (feature_count,),
            "feature_scale": (feature_count,),
            "action_mean": (action_count,),
            "action_scale": (action_count,),
            "input_weights": (HIDDEN, feature_count + 1),
            "recurrent_weights": (HIDDEN, HIDDEN),
            "readout_weights": (action_count, HIDDEN),
        }
        arrays = {}
        for key, shape in shapes.items():
            if key not in bundle:
                raise ValueError(f"{kind} checkpoint is missing {key}")
            value = bundle[key]
            if (
                value.shape != shape
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"{kind} checkpoint has invalid {key}")
            arrays[key] = value
    if np.any(arrays["feature_scale"] <= 0) or np.any(arrays["action_scale"] <= 0):
        raise ValueError(f"{kind} checkpoint scales must be positive")
    return arrays, hashlib.sha256(payload).hexdigest()


def _weights(checkpoint):
    return (
        checkpoint["input_weights"],
        checkpoint["recurrent_weights"],
        checkpoint["readout_weights"],
    )


def _numpy_step(checkpoint, kind):
    input_weights, recurrent_weights, readout_weights = _weights(checkpoint)
    current = voltage = activation = np.zeros(HIDDEN, dtype=np.float32)

    def advance(features):
        nonlocal current, voltage, activation
        current = ALPHA * current + (
            input_weights @ features + recurrent_weights @ activation
        )
        voltage = BETA * voltage + current
        if kind == "spiking":
            activation = (voltage > THRESHOLD).astype(np.float32)
            voltage = voltage * (1.0 - activation)
        else:
            activation = np.tanh(voltage)
        return readout_weights @ activation, activation

    return advance


def _native_step(factory, checkpoint):
    return factory(*_weights(checkpoint), alpha=ALPHA, beta=BETA, threshold=THRESHOLD)


def _training_trace_metrics(factory, bundles, features, targets):
    checkpoint = bundles["spiking"]
    normalized = _normalized(features, checkpoint)
    squared_errors = {kind: 0.0 for kind in MODELS}
    differing_spikes = 0
    maximum_error = 0.0
    for episode, episode_targets in zip(normalized, targets, strict=True):
        reference = _numpy_step(checkpoint, "spiking")
        dense = _numpy_step(bundles["dense"], "dense")
        native = _native_step(factory, checkpoint)
        for row, target in zip(episode, episode_targets, strict=True):
            expected, expected_spikes = reference(row)
            actual, actual_spikes = native(row)
            differing_spikes += int(np.count_nonzero(expected_spikes != actual_spikes))
            maximum_error = max(maximum_error, float(np.max(np.abs(expected - actual))))
            predictions = {"spiking": actual, "dense": dense(row)[0]}
            for kind, prediction in predictions.items():
                bundle = bundles[kind]
                residual = bundle["action_mean"] + prediction * bundle["action_scale"]
                squared_errors[kind] += float(np.sum((residual - target) ** 2))
    if differing_spikes or maximum_error > 1e-5:
        raise ValueError(
            f"spiking C parity failed: {differing_spikes} different spikes, "
            f"max normalized readout error {maximum_error:.8g}"
        )
    return {
        "decisions": int(features.shape[0] * features.shape[1]),
        "spike_disagreements": differing_spikes,
        "maximum_normalized_readout_error": maximum_error,
        "teacher_forced_action_rmse_rad": {
            kind: float(np.sqrt(error / targets.size))
            for kind, error in squared_errors.items()
        },
    }


def evaluate_offline_spiking(training_root: Path, checkpoints: Path) -> dict:
    """Verify the native kernel and evaluate frozen policies on held-out resets."""
    from .offline_spiking_native import spiking_native

    contract = load_groot_task_contract()
    features, residual, receipt = _dataset(training_root, contract)
    paths = {kind: checkpoints / f"{kind}.npz" for kind in MODELS}
    bundles = {}
    digests = {}
    normalization = _standardize_training(features, residual)
    for kind, path in paths.items():
        bundle, digest = _load_checkpoint(
            path, kind, contract, receipt, features.shape[-1], residual.shape[-1]
        )
        if any(
            not np.array_equal(bundle[key], value)
            for key, value in normalization.items()
        ):
            raise ValueError(f"{kind} checkpoint normalization differs from the verified cohort")
        bundles[kind] = bundle
        digests[kind] = digest
    contexts = _episode_context(contract, "held_out")
    results = []
    native_build = {}
    with spiking_native(build_info=native_build) as native:
        training_metrics = _training_trace_metrics(native, bundles, features, residual)
        for index, spec in enumerate(contract["held_out_episodes"]):
            runs = {}
            for kind, bundle in bundles.items():
                advance = (
                    _native_step(native, bundle)
                    if kind == "spiking"
                    else _numpy_step(bundle, "dense")
                )
                shadow = _numpy_step(bundle, "spiking") if kind == "spiking" else None
                spike_count = differing_spikes = 0
                shadow_max_error = 0.0

                def policy(qpos, sample):
                    nonlocal spike_count, differing_spikes, shadow_max_error
                    row = np.concatenate((qpos, contexts[index][sample]))
                    normalized = _normalized(row, bundle)
                    prediction, activation = advance(normalized)
                    if shadow is not None:
                        reference, reference_spikes = shadow(normalized)
                        spike_count += int(np.count_nonzero(activation))
                        differing_spikes += int(np.count_nonzero(activation != reference_spikes))
                        shadow_max_error = max(
                            shadow_max_error, float(np.max(np.abs(prediction - reference)))
                        )
                    residual_at_step = bundle["action_mean"] + prediction * bundle["action_scale"]
                    return qpos + residual_at_step

                verdict = evaluate_groot_sampled_policy(
                    contract, split="held_out", episode_index=index, policy=policy
                )
                runs[kind] = {"verdict": verdict}
                if kind == "spiking":
                    runs[kind]["mean_spike_fraction"] = spike_count / (
                        len(contexts[index]) * HIDDEN
                    )
                    runs[kind]["native_shadow"] = {
                        "spike_disagreements": differing_spikes,
                        "maximum_normalized_readout_error": shadow_max_error,
                    }
            results.append({"seed": spec["seed"], "case": spec["case_id"], "models": runs})
    summary = {}
    for kind in MODELS:
        verdicts = [row["models"][kind]["verdict"] for row in results]
        summary[kind] = {
            "lift_passes": sum(
                row["gates"]["minimum_piece_rise"]["passed"] for row in verdicts
            ),
            "task_passes": sum(row["success"] for row in verdicts),
            "mean_final_xy_error_m": float(np.mean([row["gates"]["final_xy_error"]["measured"]
                                                    for row in verdicts])),
        }
    return {
        "schema": SCHEMA,
        "proof_class": "simulation_closed_loop_learned_policy",
        "method_source_revision": ESPIKIFY_REVISION,
        "task_contract_sha256": groot_task_contract_sha256(),
        "training_receipt_sha256": receipt,
        "phase_schedule_sha256": _phase_schedule_sha256(contract),
        "checkpoint_sha256": digests,
        "policy_inputs": [
            "live_simulated_joint_positions",
            "destination_xy",
            "simulator_reset_piece_offset_xy",
            "piece_identity",
            "phase_and_progress_from_frozen_clock",
        ],
        "spiking_dynamics": {"current_decay": ALPHA, "voltage_decay": BETA, "threshold": THRESHOLD},
        "hidden_units": HIDDEN,
        "held_out_demonstration_rows_read": 0,
        "runtime": {
            "platform": platform.machine(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "spiking": "host_c99_fp32",
            "dense": "numpy_cpu_fp32",
        },
        "waypoint_adapter": "sample_hold",
        "native_build": native_build,
        "training_observation_diagnostics": training_metrics,
        "summary": summary,
        "results": results,
    }
