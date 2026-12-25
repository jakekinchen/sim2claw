"""Open-loop bench replay at the two host clocks; no I/O to physical devices."""

from __future__ import annotations

import mujoco
import numpy as np

from .bench_scene import NAMES
from .home_workcell import build_home_workcell_spec
from .scene import initialize_robot_poses


def historical_model(evidence, timing):
    from .recorded_replay import _apply_parameters, nominal_parameter_values

    cfg = evidence.json(
        "runs/physical_excitation/20260725-follower-only-v1/simulation-canary-v1/candidate_manifest.json"
    )["candidate_config"]
    model = build_home_workcell_spec().compile()
    axes = cfg["physical_adapter"]["joint_transform"]["joints"]
    params = {
        "scale_rad": [j["scale"] * j["sign"] for j in axes],
        "offset_rad": [j["zero_offset"] for j in axes],
        "delay_s": [0.0] * 6,
    }
    if timing:
        ranges = cfg["model"]["calibrated_body_ranges"]
        for name, lo, hi in zip(
            ranges["joint_names"], ranges["minimum"], ranges["maximum"], strict=True
        ):
            model.joint(name).range[:] = model.actuator(name).ctrlrange[:] = np.deg2rad(
                [lo, hi]
            )
        values = nominal_parameter_values(cfg)
        _apply_parameters(model, cfg, values, object_body_name=None)
        params["delay_s"] = [values["command_latency_seconds"]] * 6
    return model, params


def addresses(model):
    return np.array([model.joint(n).qposadr[0] for n in NAMES]), np.array(
        [model.actuator(n).id for n in NAMES]
    )


def rollout(model, params, trace):
    """Exact logged commands, one reset; observations are used only at t0."""
    d = mujoco.MjData(model)
    if model.nu > 6:
        initialize_robot_poses(model, d)
    qadr, acts = addresses(model)
    scale, offset = np.array(params["scale_rad"]), np.array(params["offset_rad"])
    action = trace.action * scale + offset
    d.qpos[qadr] = trace.observation[0] * scale + offset
    d.ctrl[acts] = action[0]
    d.time = trace.read_s[0]
    mujoco.mj_forward(model, d)
    dt = model.opt.timestep
    steps = int(np.ceil((trace.read_s[-1] - d.time) / dt))
    times = d.time + np.arange(steps + 1) * dt
    commands = (
        np.searchsorted(
            trace.command_s, times[:-1, None] - params["delay_s"], side="right"
        )
        - 1
    )
    controls = action[np.maximum(commands, 0), np.arange(6)]
    trajectory = np.empty((steps + 1, 6))
    trajectory[0] = d.qpos[qadr]
    for i, control in enumerate(controls):
        d.ctrl[acts] = control
        mujoco.mj_step(model, d)
        trajectory[i + 1] = d.qpos[qadr]
    if not np.isclose(d.time, times[-1]) or not np.isfinite(trajectory).all():
        raise ValueError("simulation failed to reach the observation timeline")
    return (
        np.column_stack([np.interp(trace.read_s, times, col) for col in trajectory.T])
        - offset
    ) / scale


def error_metrics(pred, target):
    err = pred - target
    return {
        "samples": len(err),
        "body_rmse_deg": float(np.sqrt(np.mean(err[:, :5] ** 2))),
        "axis_rmse_native": np.sqrt(np.mean(err**2, axis=0)).tolist(),
        "axis_bias_native": err.mean(axis=0).tolist(),
    }
