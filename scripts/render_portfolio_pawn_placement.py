"""Render an authored OR34 continuation in MuJoCo, restricted to simulation.

From an evidence-bearing Sim2Claw checkout with its environment installed, run
    uv run python /path/to/render_portfolio_pawn_placement.py . /tmp/pawn --video

The checkout must contain the OR34 trace, OR19 dependencies and original workcell
assets. A source-only checkout cannot reconstruct the private measured episode.
The headless run without --video produces the numerical receipt only. Rendering
requires ffmpeg and MuJoCo OpenGL support. The first 7.2 s of the measured
approach are simulated but trimmed from the 25 fps video.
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
    kin.qpos[addr] = measured[185]
    mujoco.mj_forward(model, kin)
    start = kin.geom_xpos[tips].mean(0).copy()
    q = measured[185].copy()
    # Cubic interpolation keeps each approach, closure and release continuous.
    grip = src + [0, 0, 0.025]
    raised = grip + [0, 0, 0.063]
    destination = dst + [0, 0, 0.025]
    open_jaw = q[-1]
    closed = -0.115
    waypoints = [
        (0, start, open_jaw),
        (0.9, grip, open_jaw),
        (1.65, grip, closed),
        (2.75, raised, closed),
        (3.85, destination + [0, 0, 0.063], closed),
        (4.95, destination, closed),
        (5.65, destination, open_jaw),
        (6.8, destination + [0, 0, 0.063], open_jaw),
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
        return np.r_[100 * (kin.geom_xpos[tips].mean(0) - target), 0.12 * (arm - ref)]

    previous = measured[0]
    for frame in range(185 * 5 // 2 + 1 + 390):
        # 50 Hz authored trajectory. Physical replay is nominally 20 Hz.
        source_index = frame * 0.4
        elapsed = (source_index - 185) / 20
        if elapsed <= 0:
            index = int(source_index)
            fraction = source_index - index
            q = measured[index] * (1 - fraction) + measured[index + 1] * fraction
        else:
            t = min(elapsed, waypoints[-1][0])
            for (a, p0, g0), (b, p1, g1) in itertools.pairwise(waypoints):
                if t <= b:
                    f = (t - a) / (b - a)
                    f = f * f * (3 - 2 * f)
                    target, jaw = p0 + (p1 - p0) * f, g0 + (g1 - g0) * f
                    break
            ref = q[:5].copy()

            arm = least_squares(residual, ref, args=(jaw, target, ref), max_nfev=18).x
            q = np.r_[arm, jaw]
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
                and 1.35 < elapsed < 1.65
                and jaw_bodies <= contacts
            ):
                grasp_contact_names = sorted(model.body(i).name for i in jaw_bodies)
                capture_time = elapsed
                capture_offset = data.xpos[pawn].copy() - midpoint
            if capture_time is not None and elapsed < 5.25:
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
                if elapsed >= 5.25 and released is None:
                    released = elapsed
                    pose_at_release = data.xpos[pawn].copy()
            mujoco.mj_step(model, data)
        previous = q.copy()
        path.append(data.xpos[pawn].copy())
        if video and frame >= 360 and frame % 2 == 0:
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render()
            if display_warp is not None:
                rgb = cv2.warpPerspective(
                    rgb, display_warp, (width, height), borderValue=(205, 205, 205)
                )
            writer.stdin.write(rgb.tobytes())
            if frame == 626:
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
        and lift_mm >= 45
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
        "original_measured_approach_through_sample": 185,
        "grasp_trigger_body_contacts": grasp_contact_names,
        "grasp_activation_seconds_after_splice": capture_time,
        "grasp_release_seconds_after_splice": released,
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
