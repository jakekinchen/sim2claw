"""Reproduce the bench profile from the predeclared development partition only."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from sim2claw.bench_evidence import B1, SURVEY, Evidence, logitech_pads, wrist_landmarks
from sim2claw.bench_scene import NAMES, base_spec, pose, rotvec_pose

PAD_BODIES = ("left_gripper", "left_moving_jaw_so101_v1")


def geometry(evidence):
    spec, world_from_board = base_spec()
    m = spec.compile()
    d = mujoco.MjData(m)
    joints = [m.joint(n).qposadr[0] for n in NAMES]
    # Seed from the earlier training-only wrist bundle. The old 44.45 mm
    # convention is converted to the owner's measured 40.5 mm square size.
    for camera_file in ("logitech.jpg", "pi.jpg"):
        evidence.read(SURVEY + "physical-02/home/" + camera_file)
    old = evidence.json(SURVEY + "bundle.json")
    train = evidence.manifest["development_poses"]
    if set(old["train"]) != set(train):
        raise ValueError("prior bundle used different training observations")
    survey = evidence.json(SURVEY + "hand-eye.json")["observations"]
    pads = evidence.json(SURVEY + "pad-components.json")
    fixed = evidence.json(B1 + "board-pose-fit.json")
    cameras = {}
    for name, source, size in [
        ("bench_c922", "logitech", [1280, 720]),
        ("bench_pi", "pi-board", [864, 1536]),
    ]:
        rv = np.array(fixed[source]["camera_params"])
        rv[3:6] *= 0.0405 / 44.45
        cameras[name] = {
            "board_to_cv": rv[:6].tolist(),
            "focal_px": rv[6],
            "size_px": size,
        }
    c922 = rotvec_pose(cameras["bench_c922"]["board_to_cv"])
    pi_camera = rotvec_pose(cameras["bench_pi"]["board_to_cv"])
    pi_focal = cameras["bench_pi"]["focal_px"]
    focal = cameras["bench_c922"]["focal_px"]
    bench = np.linalg.inv(world_from_board)
    mujoco.mj_kinematics(m, d)
    base = (bench @ np.r_[d.body("left_base").xpos, 1])[:3]
    nominal = np.array(
        [m.geom("left_" + jaw + "_jaw_sph_tip2").pos for jaw in ("fixed", "moving")]
    )
    raw_limits = evidence.json(SURVEY + "physical-01/before.json")["probes"]
    limits = []
    for i, probe in enumerate(raw_limits):
        reg = probe["registers"]["identity_and_limits"]
        if probe["id"] != i + 1 or not reg["complete"]:
            raise ValueError("incomplete recorded motor limits")
        lo, hi = [int.from_bytes(reg["data"][k : k + 2], "little") for k in (9, 11)]
        half = (hi - lo) * 180 / 4095
        limits.append([-half, half] if i < 5 else [0.0, 100.0])
    model_source = evidence.json(
        "runs/physical_excitation/20260725-follower-only-v1/simulation-canary-v1/candidate_manifest.json"
    )["candidate_config"]
    axes = model_source["physical_adapter"]["joint_transform"]["joints"]
    scale = np.array([j["scale"] * j["sign"] for j in axes])
    offset = np.array([j["zero_offset"] for j in axes])
    observations = []
    for n in train:
        entry = survey[n]
        points, uv = wrist_landmarks(entry)
        observations.append(
            (
                np.asarray(entry["q"]) * scale + offset,
                points,
                uv,
                logitech_pads(pads[n]),
                np.array([x[0] for x in pads[n]["pi"]]),
                n,
            )
        )
    wrist = np.array(old["params"][6:12])
    wrist[3:] *= 0.001
    # World pose/encoder zeros have gauge freedoms. Keep the pan and roll
    # zeros fixed, constrain base tilt to zero and regularize mount translation.
    # theta = base xyz/yaw, joint 2-4 zero, tool->cam pose, f,k1,k2, two pad offsets
    start = np.r_[np.zeros(7), wrist, old["focal_px"], old["radial_k"], np.zeros(6)]

    def residual(v):
        yaw = Rotation.from_rotvec([0.0, 0.0, v[3]]).as_matrix()
        adj = pose(yaw, base + v[:3] - yaw @ base) @ bench
        cv_from_tool = rotvec_pose(v[7:13])
        tips = nominal + v[16:].reshape(2, 3)
        err = []
        for q, xyz, uv, pair, pi_pair, name in observations:
            d.qpos[joints] = q + np.r_[0.0, v[4:7], 0.0, 0.0]
            mujoco.mj_kinematics(m, d)
            bodies = [
                adj @ pose(d.body(n).xmat.reshape(3, 3), d.body(n).xpos)
                for n in PAD_BODIES
            ]
            camera = cv_from_tool @ np.linalg.inv(bodies[0])
            pts = xyz @ camera[:3, :3].T + camera[:3, 3]
            xy = pts[:, :2] / pts[:, 2, None]
            rr = (xy**2).sum(axis=1, keepdims=True)
            pred = [640.0, 360.0] + v[13] * xy * (1 + rr * (v[14] + rr * v[15]))
            err.extend(((pred - uv) / np.sqrt(len(uv) / 4)).ravel())
            pad3 = np.array(
                [
                    body[:3, :3] @ pt + body[:3, 3]
                    for body, pt in zip(bodies, tips, strict=True)
                ]
            )
            pi_xyz = pad3 @ pi_camera[:3, :3].T + pi_camera[:3, 3]
            pi_uv = [432.0, 768.0] + pi_focal * pi_xyz[:, :2] / pi_xyz[:, 2, None]
            if len(pi_pair) == 2:
                err.extend(
                    (
                        (
                            pi_uv[np.argsort(pi_uv[:, 0])]
                            - pi_pair[np.argsort(pi_pair[:, 0])]
                        )
                        / 2
                    ).ravel()
                )
            elif len(pi_pair) == 1:
                err.extend((pi_uv.mean(axis=0) - pi_pair[0]) / 4)
            if name == "home":
                # Approximate visible pivot centres and lens in the training Pi still.
                # This constrains the same-camera/base/zero tradeoff as the pad fit.
                landmarks = [
                    d.xanchor[m.joint(j).id]
                    for j in (
                        "left_shoulder_lift",
                        "left_elbow_flex",
                        "left_wrist_flex",
                    )
                ]
                pivots = np.array(landmarks) @ adj[:3, :3].T + adj[:3, 3]
                pivots = np.vstack((pivots, np.linalg.inv(camera)[:3, 3]))
                pc = pivots @ pi_camera[:3, :3].T + pi_camera[:3, 3]
                pi_landmarks = [432, 768] + pi_focal * pc[:, :2] / pc[:, 2, None]
                err.extend(
                    (
                        (pi_landmarks[[0, 2, 3]] - [[202, 620], [276, 581], [465, 450]])
                        / 2
                    ).ravel()
                )
                lc = pivots @ c922[:3, :3].T + c922[:3, 3]
                logi_landmarks = [640, 360] + focal * lc[:, :2] / lc[:, 2, None]
                err.extend(
                    (
                        (
                            logi_landmarks[[1, 2, 3]]
                            - [[1034, 510], [795, 408], [750, 165]]
                        )
                        / [2.0, 2.0]
                    ).ravel()
                )
            pad3 = pad3 @ c922[:3, :3].T + c922[:3, 3]
            projected = [640.0, 360.0] + focal * pad3[:, :2] / pad3[:, 2, None]
            err.extend((projected[np.argsort(projected[:, 0])] - pair).ravel())
        return np.r_[
            err,
            v[:3] / [0.015, 0.020, 0.004],
            v[3:7] / np.deg2rad([8.0, 12.0, 12.0, 12.0]),
            (v[13] - 875.58) / 120,
            (v[14] + 0.292) / 0.2,
            v[15] / 0.25,
            v[16:] / 0.008,
        ]

    bounds = np.r_[
        [0.08, 0.13, 0.014, 0.8],
        np.deg2rad([55.0, 55.0, 55.0]),
        [4.0, 4.0, 4.0, 0.2, 0.2, 0.2],
        1600.0,
        1.0,
        0.8,
        np.full(6, 0.013),
    ]
    low = -bounds
    low[13] = 450.0
    res = least_squares(
        residual,
        start,
        bounds=(low, bounds),
        loss="linear",
        x_scale="jac",
        max_nfev=600,
    )
    if not res.success:
        raise ValueError(res.message)
    v = res.x
    offset[1:4] += v[4:7]
    return {
        "schema": "sim2claw.dec01_bench.v1",
        "base_delta_board_m_yaw_rad": v[:4].tolist(),
        "scale_rad": scale.tolist(),
        "offset_rad": offset.tolist(),
        "native_limits": limits,
        "home_native": survey["home"]["q"],
        "fixed_cameras": cameras,
        "tool_to_cv": v[7:13].tolist(),
        "wrist_focal_px": v[13],
        "wrist_radial": v[14:16].tolist(),
        "pad_sites_m": dict(
            zip(PAD_BODIES, (nominal + v[16:].reshape(2, 3)).tolist(), strict=True)
        ),
    }


def dynamics(evidence, p):
    """Estimate quasistatic stiffness/friction from whole open-loop training runs.

    A scalar rate-independent play operator is the slow-motion limit of a
    position spring, dry friction and a gravity load. Identify it cheaply, then
    use the actual MuJoCo integrator for the independent comparison.
    """
    from sim2claw.bench_replay import addresses
    from sim2claw.bench_scene import build_bench

    m, _ = build_bench(p)
    d = mujoco.MjData(m)
    qadr, _ = addresses(m)
    dofs = [m.joint(n).dofadr[0] for n in NAMES]
    scale = np.array(p["scale_rad"])
    train = []
    for f in evidence.manifest["development_motion"]:
        t = evidence.trace(f)
        gravity = []
        for q in t.observation:
            d.qpos[qadr] = q * scale + p["offset_rad"]
            mujoco.mj_forward(m, d)
            gravity.append(d.qfrc_bias[dofs].copy())
        train.append((t, np.asarray(gravity)))
    gains = []
    friction = []
    delays = []
    damping = []
    for j in range(6):
        options = []
        for delay in (0.0, 0.025, 0.05, 0.075, 0.10, 0.15):
            signals = []
            for t, gravity in train:
                ix = np.maximum(
                    0, np.searchsorted(t.command_s, t.read_s - delay, side="right") - 1
                )
                signals.append(
                    (t.action[ix, j], gravity[:, j] / scale[j], t.observation[:, j])
                )

            def loss(params, signals=signals):
                kp, width = params
                values = []
                for u, g, y in signals:
                    center = u - g / kp
                    predicted = np.empty_like(y)
                    predicted[0] = y[0]
                    for i, (lo, hi) in enumerate(
                        zip(center[1:] - width, center[1:] + width)
                    ):
                        predicted[i + 1] = min(hi, max(lo, predicted[i]))
                    values.append(np.mean((predicted - y) ** 2))
                # Pan and roll carry little gravity information. Regularize
                # poorly identified stiffness while allowing observed lag.
                return np.mean(values) + 0.002 * np.log(kp / 40.0) ** 2

            result = minimize(
                loss,
                [40.0, 0.7],
                method="Nelder-Mead",
                bounds=[(5.0, 250.0), (0.02, 5.0)],
                options={"maxiter": 110, "xatol": 0.006, "fatol": 1e-6},
            )
            options.append((result.fun, delay, *result.x))
        _, delay, kp, width = min(options)
        gains.append(float(kp))
        friction.append(float(kp * scale[j] * width))
        # Critical damping prior with the stock reflected armature. Separate
        # fitted effective delay from the modeled second-order phase lag.
        viscous = max(
            0.1, 2 * np.sqrt(kp * m.dof_armature[dofs[j]]) - m.dof_damping[dofs[j]]
        )
        damping.append(float(viscous))
        delays.append(max(0.0, delay - (viscous + m.dof_damping[dofs[j]]) / kp))
    p.update(
        kp_Nm_per_rad=gains,
        friction_Nm=friction,
        kv_Nms_per_rad=damping,
        delay_s=delays,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Evidence(args.evidence_root)
    profile = geometry(source)
    profile.update(
        kp_Nm_per_rad=[998.22] * 6,
        kv_Nms_per_rad=[2.731] * 6,
        friction_Nm=[0.052] * 6,
        delay_s=[0.0] * 6,
    )
    dynamics(source, profile)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
