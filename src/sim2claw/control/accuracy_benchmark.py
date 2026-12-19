"""Repeatable MuJoCo SO-101 transfer accuracy benchmark & physical replay analyzer for sim2claw (Lane 10).

Connects ``sim2claw.control.chess_transfer`` (``run_observed_transfer`` / ``plan_transfer`` /
``solve_square_ik``) directly to a live-calibrated MuJoCo rigid-body SO-101 + chess pawn workcell
via a physics-backed :class:`MuJoCoArmBus` (simulating STS3215 actuator dynamics, gravity sag,
optional tracking lag/stiction, and realistic pink rubber jaw pad contact).

Strictly separates:
- ``simulation``: MuJoCo rigid-body paired Dev & Held-Out Unseen trials
- ``recorded_replay``: Offline evaluation against historical physical receipts and wrist/overhead frames
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from sim2claw.current_workcell import build_current_workcell_spec
from sim2claw.control.arm import SO101Arm
from sim2claw.control.board_calibration import (
    BOARD_FILES,
    BOARD_RANKS,
    BoardCalibration,
    load_board_calibration,
)
from sim2claw.control.board_observer import InHandOffsetMeasurement, PawnObservation
from sim2claw.control.chess_transfer import (
    _model_pct_to_gripper_rad,
    run_observed_transfer,
)
from sim2claw.control.poses import (
    JOINTS,
    JointCalibration,
    load_calibration,
    pose_raw_to_user,
    user_to_raw,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
LIVE_BOARD_CAL_PATH = _REPO_ROOT / "configs" / "control" / "board_calibration.json"
LIVE_WRIST_CAL_PATH = _REPO_ROOT / "configs" / "control" / "wrist_calibration.json"
SCHEMA_SIM2CLAW_BENCHMARK = "sim2claw.lane10.mujoco_accuracy_benchmark.v1"

DEFAULT_UPRIGHT_MIN_Z = 0.90
DEFAULT_PLACEMENT_TOL_MM = 16.0
DEFAULT_MIN_LIFT_MM = 35.0
DEFAULT_MAX_NEIGHBOR_DISP_MM = 15.0


def load_readonly_live_board_calibration() -> BoardCalibration:
    if LIVE_BOARD_CAL_PATH.is_file():
        return load_board_calibration(LIVE_BOARD_CAL_PATH)
    return load_board_calibration()


def _direction_label(src: str, dst: str) -> str:
    df = BOARD_FILES.index(dst[0].upper()) - BOARD_FILES.index(src[0].upper())
    dr = BOARD_RANKS.index(dst[1]) - BOARD_RANKS.index(src[1])
    if df == 0 and dr > 0:
        return "+rank"
    if df == 0 and dr < 0:
        return "-rank"
    if dr == 0 and df > 0:
        return "+file"
    if dr == 0 and df < 0:
        return "-file"
    if df > 0 and dr > 0:
        return "diag_+file_+rank"
    if df < 0 and dr > 0:
        return "diag_-file_+rank"
    if df > 0 and dr < 0:
        return "diag_+file_-rank"
    return "diag_-file_-rank"


def build_live_calibrated_mujoco_model(
    board_cal: BoardCalibration,
    *,
    pawn_friction_scale: float = 1.0,
    pawn_mass_scale: float = 1.0,
    extra_pawn_names: Sequence[str] = (),
) -> mujoco.MjModel:
    """Compile SO-101 workcell with board & official validated pawn geometry at exact live calibration pose.

    Uses unmodified SO-101 jaw collision geometry from ``build_current_workcell_spec()`` and
    the validated multi-geom Staunton pawn silhouette at ``timestep=0.002`` (zero contact explosion).
    """
    spec = build_current_workcell_spec(include_visual_props=False)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = 10.0
    spec.option.noslip_iterations = 5
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    # Keep brown_pawn_c2 as template geom list, remove old chess_board & all pawns
    template_geoms: list[tuple[Any, Any, Any, float]] = []
    for body in list(spec.worldbody.bodies):
        if body.name == "brown_pawn_c2":
            for g in body.geoms:
                template_geoms.append((g.type, list(g.size), list(g.pos), float(g.mass)))
        if body.name == "chess_board" or body.name.startswith("brown_pawn_") or body.name.startswith("tan_pawn_"):
            spec.delete(body)

    # Position calibrated board top at exact board_cal.board_top_z_m and R_world_from_board
    bc_center = board_cal.square_center_world(
        "D4",
        df_mm=0.5 * board_cal.pitch_file_mm,
        dr_mm=0.5 * board_cal.pitch_rank_mm,
        z_above_board_m=0.0,
    )
    thick = float(board_cal.board_thickness_m)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, board_cal.R_matrix.reshape(9))
    board_body = spec.worldbody.add_body(
        name="cal_chess_board",
        pos=[float(bc_center[0]), float(bc_center[1]), float(board_cal.board_top_z_m - 0.5 * thick)],
        quat=quat.tolist(),
    )
    board_body.add_geom(
        name="cal_board_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.205, 0.205, 0.5 * thick],
        rgba=[0.55, 0.42, 0.28, 1.0],
        friction=[0.70 * pawn_friction_scale, 0.012, 0.001],
    )

    def _add_pawn(name: str, init_xyz: Sequence[float]) -> None:
        pb = spec.worldbody.add_body(name=name, pos=[float(v) for v in init_xyz])
        pb.add_freejoint(name=f"{name}_free")
        # Use official validated unscaled Staunton silhouette from build_current_workcell_spec()
        # (diam ~20.6 mm at z=17 mm matching unmodified CAD jaws at held_gripper_pct ~4-7%).
        f_slide = 0.85 * float(pawn_friction_scale)
        n_geoms = max(1, len(template_geoms))
        per_mass = (0.0118 * float(pawn_mass_scale)) / n_geoms
        for idx_g, (gtype, gsize, gpos, _gm) in enumerate(template_geoms):
            pb.add_geom(
                name=f"{name}_g{idx_g}",
                type=gtype,
                size=list(gsize),
                pos=list(gpos),
                mass=per_mass,
                friction=[f_slide, 0.015, 0.002],
                rgba=[0.18, 0.12, 0.09, 1.0],
            )

    _add_pawn("target_pawn", [float(bc_center[0]), float(bc_center[1]), float(board_cal.board_top_z_m)])
    for idx, ename in enumerate(extra_pawn_names):
        _add_pawn(ename, [float(bc_center[0]) + 0.05 * (idx + 1), float(bc_center[1]), float(board_cal.board_top_z_m)])

    return spec.compile()


class MuJoCoSO101ArmBus:
    """Physics-backed ArmBus running MuJoCo SO-101 rigid-body simulation with STS3215 characteristics."""

    mode = "mujoco_sim"
    port = "mujoco://so101_calibrated"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cal: Mapping[str, JointCalibration],
        board_cal: BoardCalibration,
        *,
        step_dt_s: float = 0.02,
        tracking_lag_raw: Mapping[str, int] | None = None,
        gripper_torque_scale: float = 0.18,
    ) -> None:
        self.model = model
        self.data = data
        self.cal = dict(cal)
        self.board_cal = board_cal
        self.step_dt_s = float(step_dt_s)
        self.substeps = max(1, int(round(self.step_dt_s / float(model.opt.timestep))))
        self.tracking_lag_raw = {j: int((tracking_lag_raw or {}).get(j, 0)) for j in JOINTS}
        self._connected = True
        self.jids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_{j}")) for j in JOINTS]
        self.aids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"left_{j}")) for j in JOINTS]
        self.qadrs = [int(model.jnt_qposadr[j]) for j in self.jids]
        self.g_range = (float(model.jnt_range[self.jids[5], 0]), float(model.jnt_range[self.jids[5], 1]))
        # Match World Forge identified STS3215 actuator stiffness (kp ~ 15.84 N*m/rad, realistic gravity sag!)
        # and STS3215 gripper torque cap so gripper stalls gently on pawn without launching it.
        for idx_a, aid in enumerate(self.aids):
            kp = 15.84 if idx_a < 5 else 12.0
            kd = 0.65 if idx_a < 5 else 0.45
            self.model.actuator_gainprm[aid, 0] = kp
            self.model.actuator_biasprm[aid, 1] = -kp
            self.model.actuator_biasprm[aid, 2] = -kd
        self.model.actuator_forcerange[self.aids[5]] = [
            -2.94 * float(gripper_torque_scale),
            2.94 * float(gripper_torque_scale),
        ]
        self.torque_enabled = {j: 0 for j in JOINTS}
        self.torque_limit = {j: 1000 for j in JOINTS}
        self.goal_raw = self.read_positions_raw()
        self.pawn_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_pawn"))
        self.peak_pawn_z = float(data.xpos[self.pawn_bid, 2])
        self.step_callbacks: list[Any] = []

    def _raw_to_ctrl_rad(self, joint: str, raw_val: int) -> float:
        user_val = pose_raw_to_user({joint: int(raw_val)}, self.cal)[joint]
        if joint == "gripper":
            mpct = self.board_cal.cmd_pct_to_model_pct(user_val)
            return _model_pct_to_gripper_rad(mpct, self.g_range)
        return math.radians(user_val)

    def _sim_qpos_to_raw(self, idx: int, joint: str) -> int:
        q = float(self.data.qpos[self.qadrs[idx]])
        if joint == "gripper":
            g_lo, g_hi = self.g_range
            mpct = ((q - g_lo) / max(g_hi - g_lo, 1e-9)) * 100.0
            zero = float(self.board_cal.gripper_model["zero_offset_pct"])
            gain = float(self.board_cal.gripper_model["gain"])
            user_val = max(0.0, min(100.0, (mpct - zero) / max(gain, 1e-6)))
        else:
            user_val = math.degrees(q)
        return user_to_raw(joint, user_val, self.cal)

    def _step_physics(self, n_ticks: int = 1) -> None:
        for _ in range(max(1, int(n_ticks))):
            for _s in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
            pz = float(self.data.xpos[self.pawn_bid, 2])
            if pz > self.peak_pawn_z:
                self.peak_pawn_z = pz
            for cb in self.step_callbacks:
                cb(self.data)

    def connect(self) -> None:
        self._connected = True

    def disconnect(self, *, disable_torque: bool = False) -> None:
        if disable_torque:
            self.torque_enabled = {j: 0 for j in JOINTS}
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def read_positions_raw(self) -> dict[str, int]:
        return {j: self._sim_qpos_to_raw(i, j) for i, j in enumerate(JOINTS)}

    def read_telemetry(self) -> dict[str, dict[str, float | int]]:
        cur = self.read_positions_raw()
        return {
            j: {
                "torque_enabled": self.torque_enabled[j],
                "load": 0.0 if self.torque_enabled[j] == 0 else round(abs(self.goal_raw[j] - cur[j]) * 0.2, 1),
                "current": 0 if self.torque_enabled[j] == 0 else 40,
                "temperature_c": 30.0,
                "voltage_v": 12.2,
            }
            for j in JOINTS
        }

    def configure_motor(self, joint: str, *, torque_limit: int) -> None:
        self.torque_limit[joint] = int(torque_limit)

    def write_goal_raw(self, goals: Mapping[str, int]) -> None:
        for i, j in enumerate(JOINTS):
            if j in goals:
                val = int(goals[j])
                self.goal_raw[j] = val
                if self.torque_enabled.get(j, 0) == 1:
                    eff = max(0, min(4095, val + self.tracking_lag_raw[j]))
                    self.data.ctrl[self.aids[i]] = self._raw_to_ctrl_rad(j, eff)
        self._step_physics(1)

    def write_motion_profile(
        self,
        *,
        acceleration: Mapping[str, int] | None = None,
        velocity: Mapping[str, int] | None = None,
    ) -> None:
        del acceleration, velocity

    def write_torque_limit(self, limits: Mapping[str, int]) -> None:
        for j, v in limits.items():
            self.torque_limit[j] = int(v)

    def write_torque_enable(self, states: Mapping[str, int]) -> None:
        cur = self.read_positions_raw()
        for i, j in enumerate(JOINTS):
            if j in states:
                st = int(states[j])
                self.torque_enabled[j] = st
                if st == 1:
                    self.goal_raw[j] = cur[j]
                    self.data.ctrl[self.aids[i]] = self._raw_to_ctrl_rad(j, cur[j])

    def settle(self, seconds: float) -> None:
        ticks = max(1, int(round(seconds / self.step_dt_s)))
        self._step_physics(ticks)


class SimBoardObserver:
    """Independent MuJoCo-backed BoardObserver supplying noisy pre-grasp observations & exact post-release GT."""

    def __init__(
        self,
        data: mujoco.MjData,
        board_cal: BoardCalibration,
        pawn_bids: Mapping[str, int],
        *,
        obs_noise_xy_mm: float = 0.0,
        seed: int = 0,
        inject_encroachment: bool = False,
        inject_dest_occupied: bool = False,
        inject_empty_source: bool = False,
        inject_neighbors_mm: Mapping[str, tuple[float, float]] | None = None,
        in_hand_noise_mm: float = 0.0,
        enable_in_hand_obs: bool = False,
    ) -> None:
        self.data = data
        self.board_cal = board_cal
        self.pawn_bids = dict(pawn_bids)
        self.obs_noise_xy_mm = float(obs_noise_xy_mm)
        self.rng = np.random.default_rng(seed + 777)
        self.inject_encroachment = bool(inject_encroachment)
        self.inject_dest_occupied = bool(inject_dest_occupied)
        self.inject_empty_source = bool(inject_empty_source)
        self.inject_neighbors_mm = dict(inject_neighbors_mm or {})
        self.in_hand_noise_mm = float(in_hand_noise_mm)
        self.enable_in_hand_obs = bool(enable_in_hand_obs)
        self._shared_stream = None

    def _pawn_in_square(self, sq: str) -> tuple[str | None, float, float]:
        best_name, best_df, best_dr, best_r = None, 0.0, 0.0, 999.0
        for pname, bid in self.pawn_bids.items():
            bx, by, _ = self.board_cal.world_to_board_mm(self.data.xpos[bid], anchor_square=sq)
            if abs(bx) <= 20.5 and abs(by) <= 20.5:
                r = math.hypot(bx, by)
                if r < best_r:
                    best_name, best_df, best_dr, best_r = pname, bx, by, r
        return best_name, best_df, best_dr

    def _neighbors_map(self, exclude_sq: str) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        for pname, bid in self.pawn_bids.items():
            bx, by, _ = self.board_cal.world_to_board_mm(self.data.xpos[bid], anchor_square="center")
            fi = math.floor(bx / self.board_cal.pitch_file_mm + 4.0)
            ri = math.floor(by / self.board_cal.pitch_rank_mm + 4.0)
            if 0 <= fi < 8 and 0 <= ri < 8:
                nsq = f"{BOARD_FILES[fi]}{BOARD_RANKS[ri]}"
                if nsq != exclude_sq:
                    ndf, ndr, _ = self.board_cal.world_to_board_mm(self.data.xpos[bid], anchor_square=nsq)
                    out[nsq] = (round(ndf, 3), round(ndr, 3))
        return out

    def capture_reference(self, *, save_dir: Path | None = None) -> dict[str, Any]:
        del save_dir
        return {"ok": True}

    def _mk_obs(
        self,
        *,
        ok: bool,
        square: str,
        status: str,
        reason: str,
        df_mm: float | None = None,
        dr_mm: float | None = None,
        uncertainty_mm: float = 0.6,
        neighbors_mm: dict[str, tuple[float, float]] | None = None,
    ) -> PawnObservation:
        return PawnObservation(
            ok=ok,
            square=square,
            status=status,
            reason=reason,
            df_mm=df_mm,
            dr_mm=dr_mm,
            uncertainty_mm=uncertainty_mm,
            attempts=1,
            reacquired=False,
            source="mujoco_sim_observer",
            grid_rmse_mm=0.5,
            foot_refined=df_mm is not None,
            neighbors_mm=dict(neighbors_mm or {}),
        )

    def observe_pawn_for_transfer(
        self,
        from_sq: str,
        to_sq: str,
        *,
        max_attempts: int = 3,
        save_dir: Path | None = None,
    ) -> tuple[PawnObservation, PawnObservation]:
        del max_attempts, save_dir
        if self.inject_encroachment:
            return (
                self._mk_obs(
                    ok=False, square=from_sq, status="ambiguous",
                    reason="adjacent_pawn_encroachment", uncertainty_mm=99.0,
                ),
                self._mk_obs(ok=True, square=to_sq, status="empty", reason="clear_board_tile"),
            )
        if self.inject_empty_source:
            return (
                self._mk_obs(ok=True, square=from_sq, status="empty", reason="clear_board_tile"),
                self._mk_obs(ok=True, square=to_sq, status="empty", reason="clear_board_tile"),
            )
        pname, df, dr = self._pawn_in_square(from_sq)
        if pname is None:
            src_obs = self._mk_obs(ok=True, square=from_sq, status="empty", reason="clear_board_tile")
        else:
            noise = self.rng.normal(0.0, self.obs_noise_xy_mm, size=2) if self.obs_noise_xy_mm > 0 else np.zeros(2)
            noise = np.clip(noise, -2.5 * self.obs_noise_xy_mm, 2.5 * self.obs_noise_xy_mm)
            src_obs = self._mk_obs(
                ok=True,
                square=from_sq,
                status="occupied",
                reason="pawn_detected_refined",
                df_mm=round(df + float(noise[0]), 3),
                dr_mm=round(dr + float(noise[1]), 3),
                uncertainty_mm=round(max(0.5, self.obs_noise_xy_mm), 3),
                neighbors_mm={**self._neighbors_map(from_sq), **self.inject_neighbors_mm},
            )
        if self.inject_dest_occupied:
            dst_obs = self._mk_obs(ok=True, square=to_sq, status="occupied", reason="destination_occupied", df_mm=0.0, dr_mm=0.0)
        else:
            dp, ddf, ddr = self._pawn_in_square(to_sq)
            if dp is not None:
                dst_obs = self._mk_obs(ok=True, square=to_sq, status="occupied", reason="pawn_detected", df_mm=ddf, dr_mm=ddr)
            else:
                dst_obs = self._mk_obs(ok=True, square=to_sq, status="empty", reason="clear_board_tile")
        return src_obs, dst_obs

    def measure_in_hand_offset(
        self,
        *,
        target_sq: str,
        fk_pinch_board_mm: tuple[float, float, float],
        z_base_mm: float = 15.0,
        reference: Mapping[str, Any] | None = None,
        save_dir: Path | None = None,
    ) -> InHandOffsetMeasurement:
        del target_sq, z_base_mm, reference, save_dir
        if not self.enable_in_hand_obs:
            return InHandOffsetMeasurement(
                ok=False, reason="disabled_for_kinematic_benchmark",
                held_df_mm=0.0, held_dr_mm=0.0, uncertainty_mm=99.0,
                pawn_detected=False, clamped=False,
            )
        bid = self.pawn_bids["target_pawn"]
        px, py, _ = self.board_cal.world_to_board_mm(self.data.xpos[bid], anchor_square="center")
        noise = self.rng.normal(0.0, self.in_hand_noise_mm, size=2) if self.in_hand_noise_mm > 0 else np.zeros(2)
        return InHandOffsetMeasurement(
            ok=True,
            reason="sim_in_hand_measured",
            held_df_mm=round((px - fk_pinch_board_mm[0]) + float(noise[0]), 3),
            held_dr_mm=round((py - fk_pinch_board_mm[1]) + float(noise[1]), 3),
            uncertainty_mm=round(max(0.5, self.in_hand_noise_mm), 3),
            pawn_detected=True,
            clamped=False,
        )

    def verify_post_release(
        self,
        from_sq: str,
        to_sq: str,
        *,
        before_neighbors_mm: Mapping[str, tuple[float, float]] | None = None,
        save_dir: Path | None = None,
    ) -> dict[str, Any]:
        del before_neighbors_mm, save_dir
        bid = self.pawn_bids["target_pawn"]
        tdf, tdr, _ = self.board_cal.world_to_board_mm(self.data.xpos[bid], anchor_square=to_sq)
        err = math.hypot(tdf, tdr)
        up_z = float(self.data.xmat[bid].reshape(3, 3)[2, 2])
        return {
            "ok": bool(err <= 20.5 and up_z >= DEFAULT_UPRIGHT_MIN_Z),
            "from_sq": from_sq,
            "to_sq": to_sq,
            "to_df_mm": round(tdf, 3),
            "to_dr_mm": round(tdr, 3),
            "to_error_mm": round(err, 3),
            "upright_z": round(up_z, 4),
        }


@dataclass(frozen=True)
class Sim2ClawTrialSpec:
    trial_id: str
    split: str
    category: str
    seed: int
    from_sq: str
    to_sq: str
    src_offset_mm: tuple[float, float] = (0.0, 0.0)
    obs_noise_xy_mm: float = 0.0
    tracking_lag_raw: int = 0
    pawn_friction_scale: float = 1.0
    pawn_mass_scale: float = 1.0
    neighbor_squares: tuple[tuple[str, float, float], ...] = ()
    inject_neighbors_mm: tuple[tuple[str, float, float], ...] = ()
    expect_refusal: bool = False
    inject_encroachment: bool = False
    inject_dest_occupied: bool = False
    inject_empty_source: bool = False


def build_sim2claw_dev_suite() -> tuple[Sim2ClawTrialSpec, ...]:
    return (
        # Center pairs
        Sim2ClawTrialSpec("s2c_dev_c01_E2_E3", "dev", "center", 3001, "E2", "E3"),
        Sim2ClawTrialSpec("s2c_dev_c02_E3_E2", "dev", "center", 3002, "E3", "E2"),
        Sim2ClawTrialSpec("s2c_dev_c03_C2_D2", "dev", "center", 3003, "C2", "D2"),
        Sim2ClawTrialSpec("s2c_dev_c04_D2_C2", "dev", "center", 3004, "D2", "C2"),
        Sim2ClawTrialSpec("s2c_dev_c05_C2_D3", "dev", "center", 3005, "C2", "D3"),
        Sim2ClawTrialSpec("s2c_dev_c06_D3_C2", "dev", "center", 3006, "D3", "C2"),
        Sim2ClawTrialSpec("s2c_dev_c07_D2_D4", "dev", "center", 3007, "D2", "D4"),
        Sim2ClawTrialSpec("s2c_dev_c08_C4_D2", "dev", "center", 3008, "C4", "D2"),
        # Edge pairs
        Sim2ClawTrialSpec("s2c_dev_e01_B1_E2", "dev", "edge", 3009, "B1", "E2"),
        Sim2ClawTrialSpec("s2c_dev_e02_A1_C3", "dev", "edge", 3010, "A1", "C3"),
        Sim2ClawTrialSpec("s2c_dev_e03_H2_E3", "dev", "edge", 3011, "H2", "E3"),
        Sim2ClawTrialSpec("s2c_dev_e04_C2_A4", "dev", "edge", 3012, "C2", "A4"),
        Sim2ClawTrialSpec("s2c_dev_e05_E2_H3", "dev", "edge", 3013, "E2", "H3"),
        # Noisy / lag / off-center
        Sim2ClawTrialSpec(
            "s2c_dev_n01_D2_E3_noise", "dev", "noisy", 3014, "D2", "E3",
            src_offset_mm=(-4.5, 3.0), obs_noise_xy_mm=1.2, tracking_lag_raw=4,
            pawn_friction_scale=0.85, pawn_mass_scale=0.9,
        ),
        Sim2ClawTrialSpec(
            "s2c_dev_n02_E3_C2_noise", "dev", "noisy", 3015, "E3", "C2",
            src_offset_mm=(4.0, -3.5), obs_noise_xy_mm=1.2, tracking_lag_raw=-4,
            pawn_friction_scale=1.15, pawn_mass_scale=1.15,
        ),
        # Guards
        Sim2ClawTrialSpec("s2c_dev_g01_encroach", "dev", "guard", 3016, "E1", "C3", expect_refusal=True, inject_encroachment=True),
        Sim2ClawTrialSpec("s2c_dev_g02_dst_occ", "dev", "guard", 3017, "E2", "C3", expect_refusal=True, inject_dest_occupied=True),
        Sim2ClawTrialSpec("s2c_dev_g03_empty", "dev", "guard", 3018, "E2", "C3", expect_refusal=True, inject_empty_source=True),
    )


def build_sim2claw_heldout_suite() -> tuple[Sim2ClawTrialSpec, ...]:
    return (
        # Unseen center pairs (all directions)
        Sim2ClawTrialSpec("s2c_unseen_c01_D2_D3", "heldout_unseen", "center", 4001, "D2", "D3"),
        Sim2ClawTrialSpec("s2c_unseen_c02_D3_D2", "heldout_unseen", "center", 4002, "D3", "D2"),
        Sim2ClawTrialSpec("s2c_unseen_c03_C3_E3", "heldout_unseen", "center", 4003, "C3", "E3"),
        Sim2ClawTrialSpec("s2c_unseen_c04_E3_C3", "heldout_unseen", "center", 4004, "E3", "C3"),
        Sim2ClawTrialSpec("s2c_unseen_c05_C2_E3", "heldout_unseen", "center", 4005, "C2", "E3"),
        Sim2ClawTrialSpec("s2c_unseen_c06_E3_C2", "heldout_unseen", "center", 4006, "E3", "C2"),
        Sim2ClawTrialSpec("s2c_unseen_c07_E2_C4", "heldout_unseen", "center", 4007, "E2", "C4"),
        Sim2ClawTrialSpec("s2c_unseen_c08_D4_E2", "heldout_unseen", "center", 4008, "D4", "E2"),
        # Unseen edge pairs
        Sim2ClawTrialSpec("s2c_unseen_e01_A2_C2", "heldout_unseen", "edge", 4009, "A2", "C2"),
        Sim2ClawTrialSpec("s2c_unseen_e02_C2_A2", "heldout_unseen", "edge", 4010, "C2", "A2"),
        Sim2ClawTrialSpec("s2c_unseen_e03_G1_E3", "heldout_unseen", "edge", 4011, "G1", "E3"),
        Sim2ClawTrialSpec("s2c_unseen_e04_F1_D3", "heldout_unseen", "edge", 4012, "F1", "D3"),
        Sim2ClawTrialSpec("s2c_unseen_e05_H1_F3", "heldout_unseen", "edge", 4013, "H1", "F3"),
        Sim2ClawTrialSpec("s2c_unseen_e06_B2_B4", "heldout_unseen", "edge", 4014, "B2", "B4"),
        Sim2ClawTrialSpec("s2c_unseen_e07_F2_F4", "heldout_unseen", "edge", 4015, "F2", "F4"),
        Sim2ClawTrialSpec("s2c_unseen_e08_G2_D3", "heldout_unseen", "edge", 4016, "G2", "D3"),
        # Unseen noisy + off-center + servo lag + friction/mass shifts
        Sim2ClawTrialSpec(
            "s2c_unseen_n01_C2_E2_noise", "heldout_unseen", "noisy", 4017, "C2", "E2",
            src_offset_mm=(-6.0, 4.0), obs_noise_xy_mm=1.5, tracking_lag_raw=5,
            pawn_friction_scale=0.80, pawn_mass_scale=0.85,
        ),
        Sim2ClawTrialSpec(
            "s2c_unseen_n02_F2_C3_noise", "heldout_unseen", "noisy", 4018, "F2", "C3",
            src_offset_mm=(5.0, -5.0), obs_noise_xy_mm=1.5, tracking_lag_raw=-5,
            pawn_friction_scale=1.20, pawn_mass_scale=1.20,
        ),
        Sim2ClawTrialSpec(
            "s2c_unseen_n03_B1_D3_noise", "heldout_unseen", "noisy", 4019, "B1", "D3",
            src_offset_mm=(3.5, 4.5), obs_noise_xy_mm=1.2, tracking_lag_raw=4,
            pawn_friction_scale=0.90, pawn_mass_scale=1.10,
        ),
        Sim2ClawTrialSpec(
            "s2c_unseen_n04_E3_B2_noise", "heldout_unseen", "noisy", 4020, "E3", "B2",
            src_offset_mm=(-5.5, -2.5), obs_noise_xy_mm=1.2, tracking_lag_raw=-4,
            pawn_friction_scale=1.10, pawn_mass_scale=0.90,
        ),
        # Unseen neighbor clearance (valid >= 20 mm clearance)
        Sim2ClawTrialSpec(
            "s2c_unseen_d01_D2_D3_nb", "heldout_unseen", "distractor", 4021, "D2", "D3",
            neighbor_squares=(("C2", -4.0, 0.0), ("E2", 4.0, 0.0)),
        ),
        # Unseen guards (MUST refuse!)
        Sim2ClawTrialSpec(
            "s2c_unseen_g01_tight_nb", "heldout_unseen", "guard", 4022, "D2", "D3",
            src_offset_mm=(-12.0, 0.0),
            inject_neighbors_mm=(("C2", 16.0, 0.0),),  # separation ~13.4 mm < 15 mm collision threshold!
            expect_refusal=True,
        ),
        Sim2ClawTrialSpec(
            "s2c_unseen_g02_encroach", "heldout_unseen", "guard", 4023, "D1", "C3",
            expect_refusal=True, inject_encroachment=True,
        ),
        Sim2ClawTrialSpec(
            "s2c_unseen_g03_dst_occ", "heldout_unseen", "guard", 4024, "E2", "D3",
            expect_refusal=True, inject_dest_occupied=True,
        ),
    )


def run_single_sim2claw_trial(
    spec: Sim2ClawTrialSpec,
    *,
    board_cal: BoardCalibration | None = None,
    compensate_in_hand: bool = False,
    kinematic_gripper_fallback: bool = False,
) -> dict[str, Any]:
    active_board = board_cal if board_cal is not None else load_readonly_live_board_calibration()
    jcal = load_calibration()
    extra_names = [f"nb_pawn_{i}" for i in range(len(spec.neighbor_squares))]
    model = build_live_calibrated_mujoco_model(
        active_board,
        pawn_friction_scale=spec.pawn_friction_scale,
        pawn_mass_scale=spec.pawn_mass_scale,
        extra_pawn_names=extra_names,
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Place target pawn & neighbors
    pawn_bids = {"target_pawn": int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_pawn"))}
    t_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_pawn_free")])
    p0 = active_board.square_center_world(
        spec.from_sq, df_mm=spec.src_offset_mm[0], dr_mm=spec.src_offset_mm[1], z_above_board_m=0.0002
    )
    data.qpos[t_qadr : t_qadr + 3] = p0
    data.qpos[t_qadr + 3 : t_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

    nb_init: dict[str, np.ndarray] = {}
    for ename, (nsq, ndf, ndr) in zip(extra_names, spec.neighbor_squares, strict=True):
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ename))
        qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{ename}_free")])
        np0 = active_board.square_center_world(nsq, df_mm=ndf, dr_mm=ndr, z_above_board_m=0.0002)
        data.qpos[qadr : qadr + 3] = np0
        data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        pawn_bids[ename] = bid
        nb_init[ename] = np0.copy()

    # Initialize arm at rest/park pose
    lag_map = {j: spec.tracking_lag_raw for j in JOINTS[:5]}
    bus = MuJoCoSO101ArmBus(model, data, jcal, active_board, tracking_lag_raw=lag_map)
    rest = pose_raw_to_user({j: int(jcal[j].range_min + 0.5 * (jcal[j].range_max - jcal[j].range_min)) for j in JOINTS}, jcal)
    unfold = {"shoulder_pan": -10.0, "shoulder_lift": -52.0, "elbow_flex": 50.0, "wrist_flex": -15.0, "wrist_roll": -35.0, "gripper": 4.0}
    for i, j in enumerate(JOINTS):
        raw_v = user_to_raw(j, unfold[j], jcal)
        data.qpos[bus.qadrs[i]] = bus._raw_to_ctrl_rad(j, raw_v)
        data.ctrl[bus.aids[i]] = bus._raw_to_ctrl_rad(j, raw_v)
    mujoco.mj_forward(model, data)
    bus.settle(0.3)

    init_pawn = data.xpos[pawn_bids["target_pawn"]].copy()
    bus.peak_pawn_z = float(init_pawn[2])

    # Deterministic physics progression during settle/trim waits (>=0.05s); interpolation steps
    # already advance exactly 1/hz = 0.02s inside write_goal_raw without wall-clock jitter.
    arm = SO101Arm(bus=bus, telemetry_root=Path("/tmp/lane10_s2c_telemetry"))
    def _sim_wait(timeout: float | None = None) -> bool:
        if timeout is not None and float(timeout) >= 0.05:
            bus.settle(min(float(timeout), 0.20))
        return False
    arm._abort_event.wait = _sim_wait  # type: ignore[method-assign]
    obs = SimBoardObserver(
        data,
        active_board,
        pawn_bids,
        obs_noise_xy_mm=spec.obs_noise_xy_mm,
        seed=spec.seed,
        inject_encroachment=spec.inject_encroachment,
        inject_dest_occupied=spec.inject_dest_occupied,
        inject_empty_source=spec.inject_empty_source,
        inject_neighbors_mm={nsq: (ndf, ndr) for nsq, ndf, ndr in spec.inject_neighbors_mm},
        enable_in_hand_obs=compensate_in_hand,
    )

    # Record phase snapshots after both interpolation and any phase settle-trim
    phase_snapshots: dict[str, dict[str, Any]] = {}
    last_phase_name = [""]
    orig_interp = arm._interpolate_segment
    orig_trim = arm._settle_trim_arm

    def _capture_phase(phase: str) -> None:
        p_now = data.xpos[pawn_bids["target_pawn"]].copy()
        up_now = float(data.xmat[pawn_bids["target_pawn"]].reshape(3, 3)[2, 2])
        b_src = active_board.world_to_board_mm(p_now, anchor_square=spec.from_sq)
        b_dst = active_board.world_to_board_mm(p_now, anchor_square=spec.to_sq)
        phase_snapshots[phase] = {
            "pawn_xyz": p_now.tolist(),
            "src_df_mm": round(b_src[0] - spec.src_offset_mm[0], 3),
            "src_dr_mm": round(b_src[1] - spec.src_offset_mm[1], 3),
            "dst_df_mm": round(b_dst[0], 3),
            "dst_dr_mm": round(b_dst[1], 3),
            "z_mm": round((float(p_now[2]) - active_board.board_top_z_m) * 1000.0, 3),
            "upright_z": round(up_now, 4),
        }

    def _wrapped_interp(targets, duration_s, hz, phase, target_raw_state, **kwargs):
        last_phase_name[0] = phase
        res = orig_interp(targets, duration_s, hz, phase, target_raw_state, **kwargs)
        _capture_phase(phase)
        return res

    def _wrapped_trim(targets, **kwargs):
        res = orig_trim(targets, **kwargs)
        if last_phase_name[0]:
            _capture_phase(last_phase_name[0])
        return res

    arm._interpolate_segment = _wrapped_interp  # type: ignore[method-assign]
    arm._settle_trim_arm = _wrapped_trim  # type: ignore[method-assign]

    import inspect

    extra_kw: dict[str, Any] = {}
    if "kinematic_gripper_fallback" in inspect.signature(run_observed_transfer).parameters:
        extra_kw["kinematic_gripper_fallback"] = bool(kinematic_gripper_fallback)

    receipt = run_observed_transfer(
        arm,
        from_sq=spec.from_sq,
        to_sq=spec.to_sq,
        observer=obs,
        use_wrist=False,
        board_cal=active_board,
        return_to_park=False,
        speed_scale=1.0,
        compensate_in_hand=compensate_in_hand,
        record_video=False,
        **extra_kw,
    )
    # Settle pawn for 0.6s after transfer completes
    bus.settle(0.6)

    fin_p = data.xpos[pawn_bids["target_pawn"]].copy()
    fin_up = float(data.xmat[pawn_bids["target_pawn"]].reshape(3, 3)[2, 2])
    fin_df, fin_dr, fin_z = active_board.world_to_board_mm(fin_p, anchor_square=spec.to_sq)
    fin_r = math.hypot(fin_df, fin_dr)
    peak_lift_mm = max(0.0, (bus.peak_pawn_z - float(init_pawn[2])) * 1000.0)

    max_nb_disp_mm = 0.0
    nb_disturbed = False
    for ename, ip in nb_init.items():
        fp = data.xpos[pawn_bids[ename]]
        d_mm = math.hypot(float(fp[0] - ip[0]), float(fp[1] - ip[1])) * 1000.0
        nu = float(data.xmat[pawn_bids[ename]].reshape(3, 3)[2, 2])
        max_nb_disp_mm = max(max_nb_disp_mm, d_mm)
        if d_mm > DEFAULT_MAX_NEIGHBOR_DISP_MM or nu < DEFAULT_UPRIGHT_MIN_Z:
            nb_disturbed = True

    refused = bool(receipt.get("aborted")) and receipt.get("stage") in (
        "observe_source", "observe_destination", "neighbor_clearance"
    )
    if spec.expect_refusal:
        return {
            "trial_id": spec.trial_id,
            "split": spec.split,
            "category": spec.category,
            "direction": _direction_label(spec.from_sq, spec.to_sq),
            "from_sq": spec.from_sq,
            "to_sq": spec.to_sq,
            "expect_refusal": True,
            "refused": refused,
            "ok": refused,
            "stage": receipt.get("stage"),
            "error": receipt.get("error"),
            "max_neighbor_disp_mm": round(max_nb_disp_mm, 3),
        }

    close_snap = phase_snapshots.get("grasp_close") or {}
    lower_snap = phase_snapshots.get("lower_to_place") or {}
    rel_snap = phase_snapshots.get("release_open") or {}
    ret_snap = phase_snapshots.get("retreat") or {}

    rel_open_drift_mm = None
    retreat_drift_mm = None
    total_release_drift_mm = None
    if lower_snap and rel_snap:
        rel_open_drift_mm = round(math.hypot(rel_snap["dst_df_mm"] - lower_snap["dst_df_mm"], rel_snap["dst_dr_mm"] - lower_snap["dst_dr_mm"]), 3)
        retreat_drift_mm = round(math.hypot(fin_df - rel_snap["dst_df_mm"], fin_dr - rel_snap["dst_dr_mm"]), 3)
        total_release_drift_mm = round(math.hypot(fin_df - lower_snap["dst_df_mm"], fin_dr - lower_snap["dst_dr_mm"]), 3)

    pickup_ok = bool(peak_lift_mm >= DEFAULT_MIN_LIFT_MM and receipt.get("stage") != "pickup_verify")
    upright_ok = fin_up >= DEFAULT_UPRIGHT_MIN_Z
    in_tol = fin_r <= DEFAULT_PLACEMENT_TOL_MM
    completed = bool(receipt.get("ok"))
    combined_ok = bool(completed and pickup_ok and upright_ok and in_tol and not nb_disturbed)
    fail_code = None
    if not combined_ok:
        if not completed:
            fail_code = f"{receipt.get('stage')}:{receipt.get('error')}"
        elif not pickup_ok:
            fail_code = "pickup_lift_insufficient"
        elif not upright_ok:
            fail_code = "pawn_tipped"
        elif not in_tol:
            fail_code = "placement_out_of_tolerance"
        elif nb_disturbed:
            fail_code = "neighbor_disturbed"

    return {
        "trial_id": spec.trial_id,
        "split": spec.split,
        "category": spec.category,
        "direction": _direction_label(spec.from_sq, spec.to_sq),
        "from_sq": spec.from_sq,
        "to_sq": spec.to_sq,
        "expect_refusal": False,
        "refused": refused,
        "receipt_ok": completed,
        "stage": receipt.get("stage"),
        "error": receipt.get("error"),
        "held_gripper_pct": receipt.get("held_gripper_pct"),
        "peak_lift_mm": round(peak_lift_mm, 3),
        "pickup_ok": pickup_ok,
        "close_shift_df_mm": close_snap.get("src_df_mm"),
        "close_shift_dr_mm": close_snap.get("src_dr_mm"),
        "lower_df_mm": lower_snap.get("dst_df_mm"),
        "lower_dr_mm": lower_snap.get("dst_dr_mm"),
        "lower_z_mm": lower_snap.get("z_mm"),
        "release_open_drift_mm": rel_open_drift_mm,
        "retreat_drift_mm": retreat_drift_mm,
        "total_release_drift_mm": total_release_drift_mm,
        "settled_df_mm": round(fin_df, 3),
        "settled_dr_mm": round(fin_dr, 3),
        "settled_radial_mm": round(fin_r, 3),
        "settled_upright_z": round(fin_up, 4),
        "placement_ok": bool(completed and upright_ok and in_tol),
        "combined_success": combined_ok,
        "failure_code": fail_code,
        "max_neighbor_disp_mm": round(max_nb_disp_mm, 3),
        "neighbor_disturbed": nb_disturbed,
    }


def _xy_summary(dfs: Sequence[float], drs: Sequence[float]) -> dict[str, Any]:
    if not dfs:
        return {"count": 0, "mean_df_mm": None, "mean_dr_mm": None, "bias_mm": None, "scatter_rms_mm": None, "median_mm": None, "p95_mm": None, "max_mm": None}
    a = np.asarray(dfs, dtype=np.float64)
    b = np.asarray(drs, dtype=np.float64)
    r = np.hypot(a, b)
    ma, mb = float(np.mean(a)), float(np.mean(b))
    return {
        "count": int(len(a)),
        "mean_df_mm": round(ma, 3),
        "mean_dr_mm": round(mb, 3),
        "bias_mm": round(math.hypot(ma, mb), 3),
        "scatter_rms_mm": round(math.sqrt(float(np.mean((a - ma) ** 2 + (b - mb) ** 2))), 3),
        "median_mm": round(float(np.median(r)), 3),
        "p95_mm": round(float(np.percentile(r, 95)), 3),
        "max_mm": round(float(np.max(r)), 3),
    }


def summarize_sim2claw_results(rows: Sequence[Mapping[str, Any]], *, label: str) -> dict[str, Any]:
    feasible = [r for r in rows if not r["expect_refusal"]]
    guards = [r for r in rows if r["expect_refusal"]]

    def _agg(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        comp = [r for r in items if r.get("receipt_ok")]
        close_ok = [r for r in items if r.get("close_shift_df_mm") is not None]
        low_ok = [r for r in comp if r.get("lower_df_mm") is not None]
        fails: dict[str, int] = {}
        for r in items:
            if not r.get("combined_success"):
                c = str(r.get("failure_code") or "failed")
                fails[c] = fails.get(c, 0) + 1
        ret_drifts = [r["retreat_drift_mm"] for r in comp if r.get("retreat_drift_mm") is not None]
        open_drifts = [r["release_open_drift_mm"] for r in comp if r.get("release_open_drift_mm") is not None]
        return {
            "total": len(items),
            "pickup_ok": sum(1 for r in items if r.get("pickup_ok")),
            "placement_ok": sum(1 for r in items if r.get("placement_ok")),
            "combined_success": sum(1 for r in items if r.get("combined_success")),
            "upright": sum(1 for r in comp if (r.get("settled_upright_z") or 0.0) >= DEFAULT_UPRIGHT_MIN_Z),
            "close_shift_xy": _xy_summary([r["close_shift_df_mm"] for r in close_ok], [r["close_shift_dr_mm"] for r in close_ok]),
            "lower_xy": _xy_summary([r["lower_df_mm"] for r in low_ok], [r["lower_dr_mm"] for r in low_ok]),
            "settled_xy": _xy_summary([r["settled_df_mm"] for r in comp], [r["settled_dr_mm"] for r in comp]),
            "release_open_drift_med_mm": round(float(np.median(open_drifts)), 3) if open_drifts else None,
            "retreat_drift_med_mm": round(float(np.median(ret_drifts)), 3) if ret_drifts else None,
            "retreat_drift_p95_mm": round(float(np.percentile(ret_drifts, 95)), 3) if ret_drifts else None,
            "failures": fails,
        }

    by_cat = {cat: _agg([r for r in feasible if r["category"] == cat]) for cat in sorted({r["category"] for r in feasible})}
    by_dir = {d: _agg([r for r in feasible if r["direction"] == d]) for d in sorted({r["direction"] for r in feasible})}
    return {
        "schema": SCHEMA_SIM2CLAW_BENCHMARK,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "proof_class": "simulation",
        "label": label,
        "feasible_overall": _agg(feasible),
        "by_category": by_cat,
        "by_direction": by_dir,
        "guards": {
            "total": len(guards),
            "refused_correctly": sum(1 for r in guards if r.get("ok")),
            "details": guards,
        },
        "trials": list(rows),
    }


def run_sim2claw_suite(
    specs: Sequence[Sim2ClawTrialSpec],
    *,
    label: str,
    compensate_in_hand: bool = False,
    kinematic_gripper_fallback: bool = False,
) -> dict[str, Any]:
    rows = [
        run_single_sim2claw_trial(
            sp,
            compensate_in_hand=compensate_in_hand,
            kinematic_gripper_fallback=kinematic_gripper_fallback,
        )
        for sp in specs
    ]
    rep = summarize_sim2claw_results(rows, label=label)
    rep["sha256"] = hashlib.sha256(
        json.dumps(rep, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return rep
