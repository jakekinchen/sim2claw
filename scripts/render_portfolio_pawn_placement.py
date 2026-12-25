"""Render an authored OR34 continuation in MuJoCo, restricted to simulation.

From an evidence-bearing Sim2Claw checkout with its environment installed, run
    uv run python /path/to/render_portfolio_pawn_placement.py . /tmp/pawn --video

The checkout must contain the OR34 trace, OR19 dependencies and original workcell
assets. A source-only checkout cannot reconstruct the private measured episode.
The headless run without --video produces the numerical receipt only. Rendering
requires ffmpeg and MuJoCo OpenGL support. The 25 fps video follows the C922 display clock from 0 to 24.6 seconds.
Use --camera c922 to reuse the original comparison's camera and board warp.
"""

import argparse
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

from sim2claw.current_workcell import current_square_center
from sim2claw.observable_registration_visible_divergence_video import (
    _candidate_config,
    _scaled_camera,
)
from sim2claw.post_hackathon_home_workspace_geometry_camera import _candidate_spec
from sim2claw.real_to_sim_transfer import _configure_camera


def c922_view(root, model, data):
    original_contract = root / (
        "configs/evaluations/observable_registration_measured_state_visual_twin_v1.json"
    )
    original = json.loads(original_contract.read_text())
    camera_contract = root / original["sources"]["or26_contract"]["path"]
    camera, _, _, _ = _scaled_camera(json.loads(camera_contract.read_text()), root=root)
    receipt_path = root / (
        "outputs/observable_registration_measured_state_visual_twin_v1/receipt.json"
    )
    registration = json.loads(receipt_path.read_text())[
        "camera_and_display_registration"
    ]
    np.testing.assert_allclose(
        camera["position_world"], registration["camera_center_world_m"]
    )
    np.testing.assert_allclose(
        camera["fovy_degrees"], registration["vertical_fov_degrees"]
    )
    _configure_camera(model, data, camera)
    return np.asarray(registration["display_homography"], dtype=np.float64)


def render(root, output, video, camera_view):
    root = root.resolve()
    contract = json.loads(
        (
            root
            / "configs/evaluations/observable_registration_unilateral_push_dynamic_replay_v1.json"
        ).read_text()
    )
    _, candidate, measured, _ = _candidate_config(contract, root=root)
    scene = root / contract["sources"]["or18_scene"]["path"]
    model = _candidate_spec(
        scene, pawn_height_m=0.034, canonical_piece_reset=True
    ).compile()
    data = mujoco.MjData(model)
    kin = mujoco.MjData(model)
    joints = [model.joint(n) for n in candidate["bindings"]["joint_names"]]
    addr = [j.qposadr[0] for j in joints]
    dofs = [j.dofadr[0] for j in joints]
    actuators = [model.actuator(n).id for n in candidate["bindings"]["actuator_names"]]
    tips = [model.geom(f"left_{side}_jaw_sph_tip2").id for side in ("fixed", "moving")]
    pawn = model.body("brown_pawn_d1").id
    src, dst = [
        np.array(current_square_center(s, config_path=scene)) for s in ("D1", "D2")
    ]
    rows = json.loads(
        (
            root
            / "outputs/observable_registration_measured_state_visual_twin_v1/trace.json"
        ).read_text()
    )["rows"]
    source_pose = rows[0]["selected_pawn_position_m"]
    pjoint = model.joint("brown_pawn_d1_free")
    pos = pjoint.qposadr[0]
    data.qpos[pos : pos + 2] = source_pose[:2]
    data.qpos[pos + 3 : pos + 7] = rows[0]["selected_pawn_quaternion_wxyz"]
    src[:2] = source_pose[:2]
    times = np.asarray([row["source_timestamp_seconds"] for row in rows])

    # The OR34 motion curves peak at a 35-sample camera-to-telemetry offset.
    def reference(t):
        return np.array([np.interp(t + 1.75, times, col) for col in measured.T])

    def tip(q):
        kin.qpos[addr] = q
        mujoco.mj_forward(model, kin)
        return kin.geom_xpos[tips].mean(0).copy()

    grip = src + [0, 0, 0.025]
    # The calibrated release position accounts for the jaw-to-pawn offset.
    destination = dst + [-0.0015, -0.0145, 0.025]
    closed = -0.115
    phases = [
        (8.0, None),
        (9.8, grip),
        (10.53, grip),
        (11.17, grip + [0, 0, 0.025]),
        (17.15, destination + [0, 0, 0.007]),
        (18.0, destination),
        (18.52, destination),
        (19.1, destination + [0, 0, 0.090]),
        (20.5, None),
    ]
    output.mkdir(parents=True, exist_ok=True)
    if video:
        if camera_view == "c922":
            width, height = 640, 480
            camera = "workcell"
            display_warp = c922_view(root, model, data)
        else:
            width, height = 960, 540
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [-0.026, 0.616, 0.854]
            camera.distance, camera.azimuth, camera.elevation = 0.43, 142, -22
            display_warp = None
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        renderer = mujoco.Renderer(model, height, width)
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                "25",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output / "placement.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    path = []
    capture_offset = None
    capture_time = None
    jaw_bodies = {
        model.body(n).id for n in ("left_gripper", "left_moving_jaw_so101_v1")
    }
    body_mass = model.body_mass[pawn]
    vel = np.zeros(6)
    grasp_contact_names = []
    released = None
    pose_at_release = None

    def residual(arm, jaw, target, ref):
        kin.qpos[addr] = np.r_[arm, jaw]
        mujoco.mj_forward(model, kin)
        return np.r_[100 * (kin.geom_xpos[tips].mean(0) - target), 0.5 * (arm - ref)]

    tip_deviation_mm = []
    joint_deviation_deg = []
    previous = reference(0)
    for frame in range(1230):
        elapsed = frame / 50
        q = reference(elapsed)
        original = q.copy()
        if phases[0][0] < elapsed < phases[-1][0]:
            jaw = np.interp(
                elapsed,
                [8, 9.8, 10.3, 18.17, 18.53, 20.5],
                [reference(8)[-1], 0.32, closed, closed, 0.32, reference(20.5)[-1]],
            )
            for (a, p0), (b, p1) in itertools.pairwise(phases):
                if elapsed <= b:
                    f = (elapsed - a) / (b - a)
                    f = f * f * (3 - 2 * f)
                    d0 = p0 - tip(reference(a)) if p0 is not None else np.zeros(3)
                    d1 = p1 - tip(reference(b)) if p1 is not None else np.zeros(3)
                    target = tip(q) + (1 - f) * d0 + f * d1
                    # Hold the tool center steady for the grip and release dwell.
                    if a in (9.8, 18.0):
                        target = (1 - f) * p0 + f * p1
                    break
            ref = q[:5].copy()
            q = np.r_[
                least_squares(
                    residual, previous[:5], args=(jaw, target, ref), max_nfev=30
                ).x,
                jaw,
            ]
        tip_deviation_mm.append(1000 * np.linalg.norm(tip(q) - tip(original)))
        joint_deviation_deg.append(np.degrees(np.abs(q[:5] - original[:5])))
        for substep in range(4):
            pose = previous + (q - previous) * (substep + 1) / 4
            data.qpos[addr] = pose
            data.qvel[dofs] = (q - previous) / 0.02
            data.ctrl[actuators] = pose
            mujoco.mj_forward(model, data)
            midpoint = data.geom_xpos[tips].mean(axis=0)
            contacts = set()
            for contact in data.contact:
                a, b = model.geom_bodyid[[contact.geom1, contact.geom2]]
                if pawn in (a, b):
                    contacts.add(b if a == pawn else a)
            if (
                capture_time is None
                and 9.8 < elapsed < 10.53
                and jaw_bodies <= contacts
            ):
                grasp_contact_names = sorted(model.body(i).name for i in jaw_bodies)
                capture_time = elapsed
                capture_offset = data.xpos[pawn].copy() - midpoint
            if capture_time is not None and elapsed < 18.17:
                # An authored compliant grasp models sticking at bilateral closure.
                # Free-body gravity, contacts, and post-release settling still run.
                mujoco.mj_objectVelocity(
                    model, data, mujoco.mjtObj.mjOBJ_BODY, pawn, vel, 0
                )
                error = midpoint + capture_offset - data.xpos[pawn]
                data.xfrc_applied[pawn, :3] = body_mass * (
                    1700 * error - 65 * vel[3:] - model.opt.gravity
                )
                up = data.xmat[pawn].reshape(3, 3)[:, 2]
                data.xfrc_applied[pawn, 3:] = np.mean(model.body_inertia[pawn]) * (
                    2400 * np.cross(up, [0, 0, 1]) - 80 * vel[:3]
                )
            else:
                data.xfrc_applied[pawn] = 0
                if elapsed >= 18.17 and released is None:
                    released = elapsed
                    pose_at_release = data.xpos[pawn].copy()
            mujoco.mj_step(model, data)
        previous = q.copy()
        path.append(data.xpos[pawn].copy())
        if video and frame % 2 == 0:
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render()
            if display_warp is not None:
                rgb = cv2.warpPerspective(
                    rgb, display_warp, (width, height), borderValue=(205, 205, 205)
                )
            writer.stdin.write(rgb.tobytes())
            if frame == 736:
                cv2.imwrite(
                    str(output / "placement.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                )
    if video:
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("ffmpeg failed")
        renderer.close()
    trajectory = np.asarray(path)
    error_mm = float(1000 * np.linalg.norm(trajectory[-1, :2] - dst[:2]))
    lift_mm = float(1000 * (trajectory[465:, 2].max() - trajectory[460, 2]))
    tilt = float(
        np.degrees(np.arccos(np.clip(data.xmat[pawn].reshape(3, 3)[2, 2], -1, 1)))
    )
    drift = float(1000 * np.linalg.norm(trajectory[-1] - trajectory[-25]))
    success = (
        capture_time is not None
        and pose_at_release is not None
        and lift_mm >= 14
        and error_mm < 5
        and tilt < 3
        and drift < 0.5
    )
    receipt = {
        "proof_class": "authored_simulation_with_compliant_grasp",
        "success": bool(success),
        "source_scene": str(scene.relative_to(root)),
        "source_trace_sha256": hashlib.sha256(
            (
                root
                / "outputs/observable_registration_measured_state_visual_twin_v1/trace.json"
            ).read_bytes()
        ).hexdigest(),
        "telemetry_lead_seconds_over_c922": 1.75,
        "mean_tip_correction_mm": float(np.mean(tip_deviation_mm)),
        "max_tip_correction_mm": float(np.max(tip_deviation_mm)),
        "peak_per_arm_joint_correction_degrees": np.max(
            joint_deviation_deg, axis=0
        ).tolist(),
        "physical_source_start_seconds": 0,
        "physical_source_end_exclusive_seconds": 24.6,
        "grasp_trigger_body_contacts": grasp_contact_names,
        "grasp_activation_physical_seconds": capture_time,
        "grasp_release_physical_seconds": released,
        "unaided_settle_seconds_after_release": elapsed - released
        if released is not None
        else None,
        "peak_lift_mm": lift_mm,
        "d2_center_xy_m": dst[:2].tolist(),
        "terminal_pawn_position_m": trajectory[-1].tolist(),
        "terminal_pawn_quaternion_wxyz": data.qpos[pos + 3 : pos + 7].tolist(),
        "terminal_tilt_deg": tilt,
        "terminal_d2_center_distance_mm": error_mm,
        "terminal_drift_over_0_48_seconds_mm": drift,
        "grasp_method": "Bilateral contact triggers a compliant translation and upright-restoring force. Applied force clears before retreat; MuJoCo integrates the free pawn throughout.",
    }
    if video:
        receipt["video_camera"] = camera_view
        receipt["video_size_px"] = [width, height]
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    if not success:
        raise RuntimeError("Authored placement did not meet its terminal checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="OR34 evidence-bearing Sim2Claw checkout"
    )
    parser.add_argument(
        "output", type=Path, help="Directory for the receipt and optional video/poster"
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--camera", choices=("closeup", "c922"), default="closeup")
    args = parser.parse_args()
    render(args.root, args.output, args.video, args.camera)
