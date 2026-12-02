"""Compare registered observations with simulated cameras on the sealed partition."""

import hashlib

import cv2
import mujoco
import numpy as np

from .bench_evidence import B1, SURVEY, logitech_pads, wrist_landmarks
from .bench_replay import addresses
from .bench_scene import PROFILE, pose, project, rotvec_pose


class OldBundle:
    """Reconstruct the December survey prediction in its original metric convention."""

    def __init__(self, evidence, model):
        self.p = np.array(evidence.json(SURVEY + "bundle.json")["params"])
        self.fixed = evidence.json(B1 + "board-pose-fit.json")
        self.data = mujoco.MjData(model)
        self.qadr = addresses(model)[0]

    def features(self, q, board_points_m=None):
        v = self.p
        deg = np.array(q, dtype=float)
        deg[1:4] += v[17:20]
        self.data.qpos[self.qadr] = (
            deg * np.r_[np.full(5, np.pi / 180), 0.0191986]
            + np.r_[np.zeros(5), -0.17453]
        )
        mujoco.mj_kinematics(self.data.model, self.data)
        tool = self.data.body("left_gripper")
        tool_board = rotvec_pose(v[:6]) @ pose(
            tool.xmat.reshape(3, 3), 1000 * tool.xpos
        )
        cv_board = rotvec_pose(v[6:12]) @ np.linalg.inv(tool_board)
        k = np.array([[v[12], 0, 640], [0, v[12], 360], [0, 0, 1.0]])
        dist = np.r_[v[13:15], 0.0, 0.0, 0.0]
        rays = cv2.undistortPoints(
            np.array([[[407.0, 339.0]], [[413.0, 573.0]]]), k, dist
        )[:, 0]
        tips_cam = np.c_[rays, np.ones(2)] * v[15:17, None]
        tips = (tips_cam - cv_board[:3, 3]) @ cv_board[:3, :3]
        out = {}
        for name, source, center in (
            ("bench_c922", "logitech", [640, 360]),
            ("bench_pi", "pi-board", [432, 768]),
        ):
            c = self.fixed[source]["camera_params"]
            t = rotvec_pose(c)
            xyz = tips @ t[:3, :3].T + t[:3, 3]
            out[name] = center + c[6] * xyz[:, :2] / xyz[:, 2, None]
        if board_points_m is not None:
            # Old source points are millimetres on a 44.45 mm-pitch grid.
            xyz = board_points_m * (44.45 / 0.0405)
            pts = xyz @ cv_board[:3, :3].T + cv_board[:3, 3]
            out["bench_wrist"] = cv2.projectPoints(
                pts, np.zeros(3), np.zeros(3), k, dist
            )[0][:, 0]
        return out


class BenchView:
    def __init__(self, model, board, params):
        self.model, self.board, self.p = model, board, params
        self.data = mujoco.MjData(model)
        self.qadr = addresses(model)[0]

    def features(self, q, board_points_m=None):
        p = self.p
        self.data.qpos[self.qadr] = q * np.array(p["scale_rad"]) + p["offset_rad"]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        pts = np.array(
            [self.data.site("bench_pad_" + name).xpos for name in p["pad_sites_m"]]
        )
        out = {
            name: project(self.data, name, pts, c["focal_px"], c["size_px"])
            for name, c in p["fixed_cameras"].items()
        }
        if board_points_m is not None:
            xyz = board_points_m @ self.board[:3, :3].T + self.board[:3, 3]
            out["bench_wrist"] = project(
                self.data,
                "bench_wrist",
                xyz,
                p["wrist_focal_px"],
                [1280, 720],
                p["wrist_radial"],
            )
        return out


def render_camera(model, data, p, name, width, height):
    """Render the camera at its calibrated aspect and apply wrist radial distortion."""
    native = (
        [1280, 720] if name == "bench_wrist" else p["fixed_cameras"][name]["size_px"]
    )
    if min(width, height) < 32 or width * native[1] != height * native[0]:
        raise ValueError(
            f"{name} needs the {native[0]}:{native[1]} calibrated aspect ratio"
        )
    # MuJoCo renders an ideal pinhole. Render all the source rays needed by
    # the distorted image, including rays outside the undistorted output crop.
    render_w, render_h = width, height
    uv = None
    camera = model.camera(name)
    original_fovy = camera.fovy.copy()
    if name == "bench_wrist":
        f = p["wrist_focal_px"] * width / native[0]
        k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        y, x = np.indices((height, width), dtype=np.float32)
        pix = np.stack([x, y], axis=-1).reshape(-1, 1, 2)
        uv = cv2.undistortPoints(
            pix, k, np.r_[p["wrist_radial"], 0.0, 0.0, 0.0], P=k
        ).reshape(height, width, 2)
        extra = (
            np.ceil(np.max(np.abs(uv - [width / 2, height / 2]), axis=(0, 1))).astype(
                int
            )
            + 2
        )
        render_w, render_h = 2 * extra
        uv += [(render_w - width) / 2, (render_h - height) / 2]
    # The recorded Pi training view identifies an Innomaker on its own support.
    # Hide the legacy D405 mount mesh only in the display. Retain its inertia
    # proxy for the frozen physics, and the December camera housing for display.
    legacy_mount = model.geom_bodyid == model.body("left_camera_mount").id
    groups = model.geom_group[legacy_mount].copy()
    old_buffer = (model.vis.global_.offwidth, model.vis.global_.offheight)
    try:
        model.geom_group[legacy_mount] = 5
        if uv is not None:
            camera.fovy[:] = np.rad2deg(2 * np.arctan(render_h / (2 * f)))
        model.vis.global_.offwidth = max(render_w, old_buffer[0])
        model.vis.global_.offheight = max(render_h, old_buffer[1])
        with mujoco.Renderer(model, height=render_h, width=render_w) as renderer:
            renderer.update_scene(data, camera=name)
            rgb = renderer.render()
        if uv is not None:
            rgb = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
    finally:
        model.geom_group[legacy_mount] = groups
        camera.fovy[:] = original_fovy
        model.vis.global_.offwidth, model.vis.global_.offheight = old_buffer
    return rgb


def displacement_metric(trace, values, view, witness):
    # Mirror the physical evaluator's last 1.05 to 0.12 s of each phase
    # and compare the change in the projected midpoint to the recorded change.
    phases = {}
    for phase in ("baseline", "hold"):
        window = trace.wall_time[trace.phase == phase]
        if not len(window):
            raise ValueError(f"missing phase {phase}")
        mask = (
            (trace.phase == phase)
            & (trace.wall_time >= max(window[0], window[-1] - 1.05))
            & (trace.wall_time <= window[-1] - 0.12)
        )
        frames = [view.features(q) for q in values[mask]]
        phases[phase] = {
            cam: np.median([f[cam].mean(axis=0) for f in frames], axis=0)
            for cam in ("bench_c922", "bench_pi")
        }
    out = {}
    for cam, key in (("bench_c922", "logitech"), ("bench_pi", "pi-board")):
        measured = witness["views"][key].get("hold_minus_baseline_px")
        if measured is None:
            out[cam] = None
            continue
        delta = phases["hold"][cam] - phases["baseline"][cam]
        out[cam] = {
            "predicted_px": delta.tolist(),
            "measured_px": measured,
            "error_px": float(np.linalg.norm(delta - measured)),
        }
    return out


def pose_scores(evidence, old, current, output):
    observations = evidence.json(SURVEY + "hand-eye.json")["observations"]
    components = evidence.json(SURVEY + "pad-components.json")
    result = {}
    for n in evidence.manifest["held_poses"]:
        source = observations[n]
        xyz, native = wrist_landmarks(source)
        pair = logitech_pads(components[n])
        obs = {"bench_wrist": native, "bench_c922": pair}
        pi = components[n]["pi"]
        if len(pi) == 2:
            obs["bench_pi"] = np.array(sorted([x[0] for x in pi]))
        pose_result = {}
        for label, view in (("previous_bundle", old), ("bench", current)):
            f = view.features(source["q"], xyz)
            errors = {}
            for camera, points in obs.items():
                estimate = f[camera]
                if camera != "bench_wrist":
                    estimate = estimate[np.argsort(estimate[:, 0])]
                errors[camera] = {
                    "points": len(points),
                    "rms_px": float(
                        np.sqrt(np.mean(np.sum((estimate - points) ** 2, axis=1)))
                    ),
                }
            pose_result[label] = errors
        result[n] = pose_result
        # Real image and simulation side by side, with observed crosses and
        # projected circles in the real-image panel for direct inspection.
        d = (
            ("physical-04/" + n.removeprefix("unloaded_"))
            if n.startswith("unloaded_")
            else ("physical-02/" + n)
        )
        images = []
        for cam, filename in (
            ("bench_c922", "logitech.jpg"),
            ("bench_wrist", "innomaker-312.jpg"),
        ):
            raw = evidence.read(SURVEY + d + "/" + filename)
            if (
                cam == "bench_wrist"
                and hashlib.sha256(raw).hexdigest() != source["wrist_sha256"]
            ):
                raise ValueError(f"wrist landmark image mismatch: {n}")
            real = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            sim = render_camera(current.model, current.data, current.p, cam, 640, 360)
            for uv in obs[cam]:
                cv2.drawMarker(
                    real,
                    tuple(np.rint(uv).astype(int)),
                    (0, 230, 255),
                    cv2.MARKER_CROSS,
                    12,
                    2,
                )
            for uv in f[cam]:
                cv2.circle(real, tuple(np.rint(uv).astype(int)), 6, (255, 255, 0), 2)
            images.append(
                np.hstack(
                    [cv2.resize(real, (640, 360)), cv2.cvtColor(sim, cv2.COLOR_RGB2BGR)]
                )
            )
        if not cv2.imwrite(str(output / (n + ".jpg")), np.vstack(images)):
            raise OSError("failed to write visual replay")
    return result


def render_bench(path, name, width, height, steps):
    import json

    from .bench_scene import build_bench
    from .render import write_rgb_png

    if steps < 0:
        raise ValueError("settle steps must be nonnegative")
    p = json.loads(PROFILE.read_text())
    model, board = build_bench(p)
    view = BenchView(model, board, p)
    view.features(p["home_native"])
    d = view.data
    d.ctrl[addresses(model)[1]] = d.qpos[view.qadr]
    mujoco.mj_forward(model, d)
    if steps:
        mujoco.mj_step(model, d, nstep=steps)
        mujoco.mj_forward(model, d)
    native = (
        [1280, 720] if name == "bench_wrist" else p["fixed_cameras"][name]["size_px"]
    )
    if width is None and height is None:
        width, height = native
    elif width is None:
        width = round(height * native[0] / native[1])
    elif height is None:
        height = round(width * native[1] / native[0])
    write_rgb_png(path, render_camera(model, d, p, name, width, height))
    return {
        "scene": p["schema"],
        "camera": name,
        "output": str(path),
        "resolution": [width, height],
        "steps": steps,
        "sim_time_s": d.time,
    }
