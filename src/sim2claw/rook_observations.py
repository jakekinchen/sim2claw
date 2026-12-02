"""Collect calibrated observations alongside the historical, simulation-only rook expert."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .chess_task import ChessRookLiftEnv
from .grasp import _pinch_point
from .groot_chess import (
    collect_groot_expert_episode,
    groot_task_contract_sha256,
    load_groot_task_contract,
)
from .paths import REPO_ROOT
from .scene import ROBOT_JOINTS, board_square_center, registered_board_center

PROTOCOL = REPO_ROOT / "configs/data/rook_grasp_observations_v1.json"


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def split_rows(spec, piece):
    rows = []
    for goal in spec["destinations"]:
        for offset in spec["offsets_world_xy_mm"]:
            rows.append(
                {
                    "case_id": f"{piece}_to_{goal}",
                    "seed": spec["first_seed"] + len(rows),
                    "target_square": goal,
                    "piece_planar_offset_m": [v / 1000 for v in offset],
                }
            )
    return rows


def development_contract(protocol):
    task = load_groot_task_contract()
    if groot_task_contract_sha256() != protocol["base_task_sha256"]:
        raise ValueError("historical task identity changed")
    development, reserved = [
        split_rows(protocol[split], protocol["piece"])
        for split in ("development", "reserved")
    ]
    historical = task["training_episodes"] + task["held_out_episodes"]

    def identities(rows, key):
        return {tuple(r[key]) if isinstance(r[key], list) else r[key] for r in rows}

    for key in ("seed", "piece_planar_offset_m"):
        dev, hold, past = (
            identities(rows, key) for rows in (development, reserved, historical)
        )
        if dev & hold or (dev | hold) & past:
            raise ValueError(f"overlapping reset {key}")
    past_rook_gate = {
        c["target_square"]
        for c in task["held_out_cases"]
        if c["piece"] == protocol["piece"]
    }
    dev_goals = set(protocol["development"]["destinations"])
    reserved_goals = set(protocol["reserved"]["destinations"])
    if dev_goals & reserved_goals or (dev_goals | reserved_goals) & past_rook_gate:
        raise ValueError("overlapping development or evaluation goals")
    task["training_cases"] = [
        {
            "case_id": f"{protocol['piece']}_to_{goal}",
            "piece": protocol["piece"],
            "target_square": goal,
            "instruction": f"Pick up the black rook from a8 and place it on {goal}.",
        }
        for goal in protocol["development"]["destinations"]
    ]
    task["training_episodes"] = development
    return task, reserved


def jaw_pose_labels(env, d):
    """Geometric evaluator labels from kinematics forwarded at a single qpos."""
    m = env.model
    fixed = int(m.geom_bodyid[m.geom(f"{env.arm}_fixed_jaw_sph_tip2").id])
    moving = m.body(f"{env.arm}_moving_jaw_so101_v1").id
    pinch = _pinch_point(m, d, env.arm, env.pinch_local)
    rotation = d.xmat[fixed].reshape(3, 3)
    piece = d.xpos[env.piece_body].copy()
    piece_rot = d.xmat[env.piece_body].reshape(3, 3)
    touching = set()
    for contact in d.contact:
        bodies = {
            int(m.geom_bodyid[contact.geom1]),
            int(m.geom_bodyid[contact.geom2]),
        }
        if env.piece_body in bodies and contact.dist <= 0:
            touching.update(bodies & env.jaw_bodies)
    return {
        "pinch_world_m": pinch,
        "world_from_jaw_rotation": rotation.copy(),
        "piece_world_m": piece,
        "piece_in_jaw_m": rotation.T @ (piece - pinch),
        "jaw_from_piece_rotation": rotation.T @ piece_rot,
        "upright_cosine": piece_rot[2, 2],
        "fixed_contact": fixed in touching,
        "moving_contact": moving in touching,
    }


class RookCapture:
    """Record pre-command samples from read-only, freshly forwarded scratch kinematics."""

    def __init__(self, task, sampling):
        self.stride = task["episode"]["sample_every_physics_steps"]
        counts = [
            *task["episode"]["phase_physics_steps"].values(),
            task["episode"]["settle_steps_after"],
        ]
        ends = np.cumsum(counts)
        self.boundaries = {0, *ends, *(ends - self.stride)}
        self.sampling = sampling
        self.scratch = None
        self.renderer = None
        self.calibration = {}
        self.commands = []
        self.observations = defaultdict(list)
        self.labels = defaultdict(list)
        self.frames = defaultdict(list)
        self.masks = []

    def _setup(self, env):
        m = env.model
        s = self.sampling
        self.scratch = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, height=s["height"], width=s["width"])
        self.camera = m.camera(s["camera"]).id
        tip = m.geom(f"{env.arm}_fixed_jaw_sph_tip2").id
        self.fixed = int(m.geom_bodyid[tip])
        self.moving = m.body(f"{env.arm}_moving_jaw_so101_v1").id
        self.geom_labels = np.zeros(m.ngeom, dtype=np.uint8)
        for label, body in enumerate((env.piece_body, self.fixed, self.moving), 1):
            self.geom_labels[m.geom_bodyid == body] = label
        focal = s["height"] / (2 * math.tan(math.radians(m.cam_fovy[self.camera]) / 2))
        target = m.cam_targetbodyid[self.camera]
        fixed_axes = m.cam_mode[self.camera] == mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        static_target = (
            m.cam_mode[self.camera] == mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
            and target >= 0
            and m.body_weldid[target] == 0
        )
        if m.cam_bodyid[self.camera] != 0 or not (fixed_axes or static_target):
            raise ValueError("capture requires a world-fixed calibrated camera")
        self.calibration = {
            "camera": s["camera"],
            "width": s["width"],
            "height": s["height"],
            "fx": focal,
            "fy": focal,
            "cx": (s["width"] - 1) / 2,
            "cy": (s["height"] - 1) / 2,
            "pixel_origin": "top-left pixel center (0,0)",
            "world_from_optical_rotation": (
                env.data.cam_xmat[self.camera].reshape(3, 3) @ np.diag([1, -1, -1])
            ).tolist(),
            "optical_origin_world_m": env.data.cam_xpos[self.camera].tolist(),
            "optical_axes": "x right, y down, z forward; depth is optical z in metres",
        }

    def __call__(self, env: ChessRookLiftEnv, phase, step, action):
        if action is not None:
            self.commands.append(action.copy())
        if step % self.stride:
            return
        if self.scratch is None:
            self._setup(env)
        d, m = self.scratch, env.model
        d.qpos[:] = env.data.qpos
        d.qvel[:] = env.data.qvel
        d.time = env.data.time
        mujoco.mj_fwdPosition(m, d)
        row = len(self.observations["step"])
        for k, v in {
            "step": step,
            "sim_time_s": d.time,
            "joint_position_rad": d.qpos[env.qpos_addresses],
        }.items():
            self.observations[k].append(v)
        for k, v in {
            "step": step,
            "phase": phase,
            **jaw_pose_labels(env, d),
        }.items():
            self.labels[k].append(v)
        if row % self.sampling["image_every_n_samples"] == 0 or step in self.boundaries:
            self.renderer.update_scene(d, camera=self.camera)
            self.frames["rgb"].append(self.renderer.render())
            self.renderer.enable_depth_rendering()
            self.frames["depth_m"].append(self.renderer.render())
            self.renderer.disable_depth_rendering()
            self.renderer.enable_segmentation_rendering()
            seg = self.renderer.render()
            self.renderer.disable_segmentation_rendering()
            geom = seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM
            mask = np.zeros(geom.shape, dtype=np.uint8)
            mask[geom] = self.geom_labels[seg[:, :, 0][geom]]
            self.masks.append(mask)
            self.frames["step"].append(step)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

    def save(self, out: Path):
        np.savez_compressed(
            out / "commands.npz",
            joint_target_rad=np.asarray(self.commands).reshape(-1, len(ROBOT_JOINTS)),
        )
        np.savez_compressed(out / "observations.npz", **self.observations)
        np.savez_compressed(out / "camera.npz", **self.frames)
        np.savez_compressed(out / "labels.npz", **self.labels)
        np.savez_compressed(
            out / "mask_labels.npz",
            step=self.frames.get("step", []),
            instance=self.masks,
        )


def collect_development(output: Path):
    protocol = json.loads(PROTOCOL.read_text())
    task, reserved = development_contract(protocol)
    output.mkdir(parents=True, exist_ok=False)
    identity = {
        "protocol_sha256": digest(PROTOCOL),
        "base_task_sha256": protocol["base_task_sha256"],
        "collector_sha256": digest(Path(__file__)),
        "expert_sha256": digest(Path(__file__).with_name("groot_chess.py")),
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "python": platform.python_version(),
        "joint_order": list(ROBOT_JOINTS),
        "physics_dt_s": task["episode"]["physics_timestep_seconds"],
        "state_hz": task["episode"]["sample_fps"],
        "source": protocol["source"],
        "proof_class": "historical_simulation_scripted_demonstration",
        "scene_id": task["scene"]["scene_id"],
    }
    write_json(output / "collection.json", identity)
    episodes = []
    for i, row in enumerate(task["training_episodes"]):
        capture = RookCapture(task, protocol["sampling"])
        verdict, error = None, None
        with TemporaryDirectory(dir=output) as stage:
            path = Path(stage)
            try:
                episode = collect_groot_expert_episode(
                    task,
                    split="training",
                    episode_index=i,
                    render_frames=False,
                    observe_ramp_step=capture,
                )
                verdict = episode.verdict
            except RuntimeError as exc:
                if not str(exc).startswith("expert IK residual is too large:"):
                    raise
                error = str(exc)
            finally:
                capture.close()
            capture.save(path)
            status = (
                "ik_aborted"
                if error
                else "placed"
                if verdict["success"]
                else "failed_gates"
            )
            directory = f"seed-{row['seed']}"
            info = {
                **row,
                "status": status,
                "error": error,
                "verdict": verdict,
                "goal_world_m": list(
                    board_square_center(
                        row["target_square"],
                        board_center_in_table_frame_xy_m=registered_board_center(
                            task["scene"]["scene_id"]
                        ),
                    )
                ),
                "calibration": capture.calibration,
                "physics_actions": len(capture.commands),
                "pose_samples": len(capture.observations.get("step", [])),
                "frames": len(capture.masks),
                "file_sha256": {p.name: digest(p) for p in sorted(path.glob("*.npz"))},
            }
            write_json(path / "episode.json", info)
            path.rename(output / directory)
            episodes.append(
                {
                    "directory": directory,
                    "seed": row["seed"],
                    "status": status,
                    "episode_sha256": digest(output / directory / "episode.json"),
                }
            )
            print(
                f"{directory} {row['target_square']} {status} {info['frames']} frames",
                flush=True,
            )
    manifest = {
        **identity,
        "episodes": episodes,
        "reserved_reset_count": len(reserved),
        "reserved_runs": 0,
        "demonstration_seeds": [r["seed"] for r in episodes if r["status"] == "placed"],
        "diagnostic_failure_seeds": [
            r["seed"] for r in episodes if r["status"] != "placed"
        ],
    }
    write_json(output / "manifest.json", manifest)
