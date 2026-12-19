"""Canonical calibrated board-frame geometry, bounded recalibration, and consistency audit.

Separates physical robot-to-board calibration (``T_robot_from_board``) strictly from
external camera extrinsics so a bumped tripod camera can never corrupt arm calibration.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from sim2claw.current_workcell import current_square_center
from sim2claw.paths import REPO_ROOT

BOARD_CALIBRATION_SCHEMA = "sim2claw.board_calibration.v1"
DEFAULT_BOARD_CALIBRATION_PATH = REPO_ROOT / "configs" / "control" / "board_calibration.json"

BOARD_FILES = "ABCDEFGH"
BOARD_RANKS = "12345678"
VALID_SQUARES: frozenset[str] = frozenset(f"{f}{r}" for f in BOARD_FILES for r in BOARD_RANKS)

# Fail-closed safety bounds for bounded rigid recalibration / trim
MAX_RECAL_XY_MM = 35.0
MAX_RECAL_Z_MM = 10.0
MAX_RECAL_YAW_DEG = 15.0
MAX_HISTORY_ENTRIES = 20

FRAME_NOTE = (
    "Origin at playing-field center (midpoint of D4/D5/E4/E5) on board_top_z; "
    "+X=+file (A->H), +Y=+rank (1->8), +Z=up"
)

# Verified stereo + FK physical bench baseline from board_calibration_v3.json + compiled MuJoCo left_base
_BASELINE_ROBOT_ORIGIN_WORLD_M: tuple[float, float, float] = (-0.0104775945, 0.921993745, 0.799)
_BASELINE_ROBOT_YAW_WORLD_DEG: float = -108.388574
_BASELINE_ORIGIN_C2_WORLD_M: tuple[float, float, float] = (
    -0.047022464089393694,
    0.6490534507384987,
    0.8204301030511899,
)
_BASELINE_R_WORLD_FROM_BOARD: tuple[tuple[float, float, float], ...] = (
    (-0.9668635650939245, -0.25529364757836503, 0.0),
    (0.25529364757836503, -0.9668635650939245, 0.0),
    (0.0, 0.0, 1.0),
)
_BASELINE_GRIPPER_MODEL: dict[str, float] = {
    "zero_offset_pct": 7.5,
    "gain": 1.178,
    "pinch_ref_model_pct": 14.5,
    "open_cmd_pct": 24.0,
    "grasp_z_mm": 17.5,
    "place_z_mm": 18.0,
}


def _wrap180(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _validate_square(square: str) -> str:
    sq = str(square).strip().upper()
    if sq not in VALID_SQUARES:
        raise ValueError(f"Invalid chess square {square!r}; expected A1..H8")
    return sq


def _square_c2_offset_indices(square: str) -> tuple[int, int]:
    sq = _validate_square(square)
    return BOARD_FILES.index(sq[0]) - 2, BOARD_RANKS.index(sq[1]) - 1


def _rot_z(angle_deg: float) -> np.ndarray:
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _compute_robot_in_board_frame(
    robot_origin_world_m: np.ndarray,
    robot_yaw_world_deg: float,
    origin_c2_world_m: np.ndarray,
    R_world_from_board: np.ndarray,
    pitch_file_mm: float,
    pitch_rank_mm: float,
) -> dict[str, Any]:
    pf_m = float(pitch_file_mm) / 1000.0
    pr_m = float(pitch_rank_mm) / 1000.0
    p_center = origin_c2_world_m + R_world_from_board @ np.array([1.5 * pf_m, 2.5 * pr_m, 0.0], dtype=np.float64)
    left_base_board = R_world_from_board.T @ (robot_origin_world_m - p_center)
    file_axis = R_world_from_board[:, 0]
    rank_axis = R_world_from_board[:, 1]
    file_yaw_deg = math.degrees(math.atan2(float(file_axis[1]), float(file_axis[0])))
    rank_yaw_deg = math.degrees(math.atan2(float(rank_axis[1]), float(rank_axis[0])))
    return {
        "frame_note": FRAME_NOTE,
        "left_base_origin_board_m": [float(v) for v in left_base_board],
        "left_base_yaw_rel_rank_deg": _wrap180(float(robot_yaw_world_deg) - rank_yaw_deg),
        "left_base_yaw_board_deg": _wrap180(float(robot_yaw_world_deg) - file_yaw_deg),
    }


@dataclass(frozen=True)
class BoardCalibration:
    """Canonical physical robot-to-chessboard calibration in MuJoCo world coordinates."""

    calibration_id: str
    source: str
    updated_utc: str
    robot_base_origin_world_m: tuple[float, float, float]
    robot_base_yaw_world_deg: float
    anchor_square: str
    origin_c2_world_m: tuple[float, float, float]
    R_world_from_board: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    pitch_file_mm: float
    pitch_rank_mm: float
    board_top_z_m: float
    board_thickness_m: float = 0.024
    gripper_model: dict[str, float] = field(default_factory=lambda: dict(_BASELINE_GRIPPER_MODEL))
    history: list[dict[str, Any]] = field(default_factory=list)
    robot_in_board_frame: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        anchor = _validate_square(self.anchor_square)
        if anchor != "C2":
            raise ValueError(f"Unsupported anchor_square {anchor!r}; canonical schema anchors at 'C2'")
        origin_c2 = np.asarray(self.origin_c2_world_m, dtype=np.float64)
        R_wb = np.asarray(self.R_world_from_board, dtype=np.float64)
        robot_origin = np.asarray(self.robot_base_origin_world_m, dtype=np.float64)
        if origin_c2.shape != (3,) or not np.all(np.isfinite(origin_c2)):
            raise ValueError("origin_c2_world_m must be 3 finite floats")
        if R_wb.shape != (3, 3) or not np.all(np.isfinite(R_wb)):
            raise ValueError("R_world_from_board must be a finite 3x3 matrix")
        if robot_origin.shape != (3,) or not np.all(np.isfinite(robot_origin)):
            raise ValueError("robot_base_origin_world_m must be 3 finite floats")
        board_z = float(self.board_top_z_m)
        if not math.isfinite(board_z):
            raise ValueError("board_top_z_m must be finite")
        # Keep origin_c2 Z and board_top_z_m strictly synchronized
        synced_c2 = (float(origin_c2[0]), float(origin_c2[1]), board_z)
        synced_robot = (float(robot_origin[0]), float(robot_origin[1]), float(robot_origin[2]))
        synced_R = tuple(tuple(float(R_wb[r, c]) for c in range(3)) for r in range(3))
        merged_gripper = {**_BASELINE_GRIPPER_MODEL, **{k: float(v) for k, v in self.gripper_model.items()}}
        trimmed_history = [dict(item) for item in list(self.history)[-MAX_HISTORY_ENTRIES:]]

        object.__setattr__(self, "anchor_square", anchor)
        object.__setattr__(self, "origin_c2_world_m", synced_c2)
        object.__setattr__(self, "robot_base_origin_world_m", synced_robot)
        object.__setattr__(self, "R_world_from_board", synced_R)
        object.__setattr__(self, "pitch_file_mm", float(self.pitch_file_mm))
        object.__setattr__(self, "pitch_rank_mm", float(self.pitch_rank_mm))
        object.__setattr__(self, "board_top_z_m", board_z)
        object.__setattr__(self, "board_thickness_m", float(self.board_thickness_m))
        object.__setattr__(self, "robot_base_yaw_world_deg", float(self.robot_base_yaw_world_deg))
        object.__setattr__(self, "gripper_model", merged_gripper)
        object.__setattr__(self, "history", trimmed_history)
        object.__setattr__(
            self,
            "robot_in_board_frame",
            _compute_robot_in_board_frame(
                np.asarray(synced_robot, dtype=np.float64),
                float(self.robot_base_yaw_world_deg),
                np.asarray(synced_c2, dtype=np.float64),
                np.asarray(synced_R, dtype=np.float64),
                float(self.pitch_file_mm),
                float(self.pitch_rank_mm),
            ),
        )

    @property
    def R_matrix(self) -> np.ndarray:
        return np.asarray(self.R_world_from_board, dtype=np.float64)

    @property
    def origin_c2_vec(self) -> np.ndarray:
        return np.asarray(self.origin_c2_world_m, dtype=np.float64)

    @property
    def file_axis_world(self) -> np.ndarray:
        return self.R_matrix[:, 0].copy()

    @property
    def rank_axis_world(self) -> np.ndarray:
        return self.R_matrix[:, 1].copy()

    @property
    def up_axis_world(self) -> np.ndarray:
        return self.R_matrix[:, 2].copy()

    def playing_field_center_world(self, *, z_above_board_m: float = 0.0) -> np.ndarray:
        pf_m = self.pitch_file_mm / 1000.0
        pr_m = self.pitch_rank_mm / 1000.0
        return self.origin_c2_vec + self.R_matrix @ np.array(
            [1.5 * pf_m, 2.5 * pr_m, float(z_above_board_m)],
            dtype=np.float64,
        )

    def square_center_world(
        self,
        square: str,
        *,
        df_mm: float = 0.0,
        dr_mm: float = 0.0,
        z_above_board_m: float = 0.0,
    ) -> np.ndarray:
        """Return world-frame [x, y, z] (m) for square center + optional board-frame offsets."""
        df_idx, dr_idx = _square_c2_offset_indices(square)
        local_m = np.array(
            [
                (df_idx * self.pitch_file_mm + float(df_mm)) / 1000.0,
                (dr_idx * self.pitch_rank_mm + float(dr_mm)) / 1000.0,
                float(z_above_board_m),
            ],
            dtype=np.float64,
        )
        return self.origin_c2_vec + self.R_matrix @ local_m

    def world_to_board_mm(
        self,
        xyz_world_m: Sequence[float],
        *,
        anchor_square: str = "C2",
    ) -> tuple[float, float, float]:
        """Express a world-frame point in board-frame (df_mm, dr_mm, dz_mm) relative to anchor."""
        pt = np.asarray(xyz_world_m, dtype=np.float64)
        if pt.shape != (3,):
            raise ValueError(f"Expected 3D world point, got shape {pt.shape}")
        if str(anchor_square).strip().lower() == "center":
            ref = self.playing_field_center_world()
        else:
            ref = self.square_center_world(anchor_square)
        delta_mm = (self.R_matrix.T @ (pt - ref)) * 1000.0
        return float(delta_mm[0]), float(delta_mm[1]), float(delta_mm[2])

    def cmd_pct_to_model_pct(self, cmd_pct: float) -> float:
        """Map physical LeRobot gripper command % to MuJoCo jaw percentage."""
        return float(self.gripper_model["zero_offset_pct"]) + float(self.gripper_model["gain"]) * float(cmd_pct)

    def apply_board_delta(
        self,
        *,
        df_mm: float = 0.0,
        dr_mm: float = 0.0,
        dz_mm: float = 0.0,
        dyaw_deg: float = 0.0,
        reason: str = "manual_trim",
        force: bool = False,
    ) -> BoardCalibration:
        """Return a new BoardCalibration shifted rigidly in board coordinates (fail-closed)."""
        df, dr, dz, dyaw = float(df_mm), float(dr_mm), float(dz_mm), float(dyaw_deg)
        if not all(math.isfinite(v) for v in (df, dr, dz, dyaw)):
            raise ValueError("Board delta values must be finite")
        xy_norm = math.hypot(df, dr)
        if not force:
            if xy_norm > MAX_RECAL_XY_MM:
                raise ValueError(
                    f"Board XY shift {xy_norm:.2f} mm exceeds safety bound {MAX_RECAL_XY_MM:.1f} mm (use force=True to override)"
                )
            if abs(dz) > MAX_RECAL_Z_MM:
                raise ValueError(
                    f"Board Z shift {dz:+.2f} mm exceeds safety bound +/-{MAX_RECAL_Z_MM:.1f} mm (use force=True to override)"
                )
            if abs(dyaw) > MAX_RECAL_YAW_DEG:
                raise ValueError(
                    f"Board yaw shift {dyaw:+.2f} deg exceeds safety bound +/-{MAX_RECAL_YAW_DEG:.1f} deg (use force=True to override)"
                )

        R_old = self.R_matrix
        R_new = R_old @ _rot_z(dyaw)
        pf_m = self.pitch_file_mm / 1000.0
        pr_m = self.pitch_rank_mm / 1000.0
        c_board_m = np.array([1.5 * pf_m, 2.5 * pr_m, 0.0], dtype=np.float64)

        p_center_old = self.origin_c2_vec + R_old @ c_board_m
        p_center_new = p_center_old + R_old @ np.array([df / 1000.0, dr / 1000.0, dz / 1000.0], dtype=np.float64)
        origin_c2_new = p_center_new - R_new @ c_board_m
        new_board_z = float(origin_c2_new[2])

        now_utc = datetime.now(timezone.utc)
        prev_entry = {
            "calibration_id": self.calibration_id,
            "updated_utc": self.updated_utc,
            "reason": str(reason),
            "applied_delta": {
                "df_mm": round(df, 4),
                "dr_mm": round(dr, 4),
                "dz_mm": round(dz, 4),
                "dyaw_deg": round(dyaw, 4),
            },
            "origin_c2_world_m": [float(v) for v in self.origin_c2_world_m],
            "board_top_z_m": float(self.board_top_z_m),
            "left_base_yaw_rel_rank_deg": float(self.robot_in_board_frame["left_base_yaw_rel_rank_deg"]),
        }
        new_history = [*self.history, prev_entry][-MAX_HISTORY_ENTRIES:]
        cal_id = f"board_calibration_v3_trim_{now_utc.strftime('%Y%m%dT%H%M%SZ')}"

        return BoardCalibration(
            calibration_id=cal_id,
            source=self.source,
            updated_utc=now_utc.isoformat(),
            robot_base_origin_world_m=self.robot_base_origin_world_m,
            robot_base_yaw_world_deg=self.robot_base_yaw_world_deg,
            anchor_square=self.anchor_square,
            origin_c2_world_m=(float(origin_c2_new[0]), float(origin_c2_new[1]), new_board_z),
            R_world_from_board=tuple(tuple(float(R_new[r, c]) for c in range(3)) for r in range(3)),
            pitch_file_mm=self.pitch_file_mm,
            pitch_rank_mm=self.pitch_rank_mm,
            board_top_z_m=new_board_z,
            board_thickness_m=self.board_thickness_m,
            gripper_model=dict(self.gripper_model),
            history=new_history,
        )

    def fit_board_delta_from_correspondences(
        self,
        pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
        *,
        allow_rotation: bool = True,
        max_residual_mm: float = 3.0,
        anchor_square: str = "C2",
        reason: str = "correspondence_recalibration",
        force: bool = False,
    ) -> tuple[BoardCalibration, dict[str, Any]]:
        """Fit a rigid 2D board-frame shift from (expected_fr_mm, observed_fr_mm) observations.

        1 observation (or coincident points / allow_rotation=False) fits translation ``(df_mm, dr_mm)``.
        2+ distinct observations fit 2D Kabsch rigid rotation + translation ``(df_mm, dr_mm, dyaw_deg)``
        and reject inconsistent correspondences whose residual exceeds ``max_residual_mm``.
        """
        if not pairs:
            raise ValueError("At least one (expected_fr_mm, observed_fr_mm) correspondence is required")
        if max_residual_mm <= 0 or not math.isfinite(max_residual_mm):
            raise ValueError(f"max_residual_mm must be finite and > 0, got {max_residual_mm!r}")

        exp_pts = np.asarray([list(p[0])[:2] for p in pairs], dtype=np.float64)
        obs_pts = np.asarray([list(p[1])[:2] for p in pairs], dtype=np.float64)
        if exp_pts.ndim != 2 or exp_pts.shape[1] != 2 or obs_pts.shape != exp_pts.shape:
            raise ValueError("Each correspondence pair must contain two 2D [f_mm, r_mm] coordinates")
        if not (np.all(np.isfinite(exp_pts)) and np.all(np.isfinite(obs_pts))):
            raise ValueError("Correspondence coordinates must be finite")

        mu_exp = exp_pts.mean(axis=0)
        mu_obs = obs_pts.mean(axis=0)
        E = exp_pts - mu_exp
        O = obs_pts - mu_obs
        spread_sq = float(np.sum(E * E))

        if allow_rotation and len(pairs) >= 2 and spread_sq >= 1.0:
            cos_sum = float(np.sum(E[:, 0] * O[:, 0] + E[:, 1] * O[:, 1]))
            sin_sum = float(np.sum(E[:, 0] * O[:, 1] - E[:, 1] * O[:, 0]))
            dyaw_rad = math.atan2(sin_sum, cos_sum)
            dyaw_deg = math.degrees(dyaw_rad)
            fitted_rotation = True
        else:
            dyaw_rad = 0.0
            dyaw_deg = 0.0
            fitted_rotation = False

        c, s = math.cos(dyaw_rad), math.sin(dyaw_rad)
        R_2d = np.array([[c, -s], [s, c]], dtype=np.float64)
        t_anchor = mu_obs - R_2d @ mu_exp

        pred = (exp_pts @ R_2d.T) + t_anchor
        residuals = np.linalg.norm(obs_pts - pred, axis=1)
        max_err_mm = float(np.max(residuals))
        rmse_mm = float(np.sqrt(np.mean(residuals * residuals)))

        if max_err_mm > float(max_residual_mm):
            raise ValueError(
                f"Correspondence rigid-fit residual {max_err_mm:.2f} mm exceeds limit {max_residual_mm:.2f} mm"
            )

        # Convert anchor-frame translation t_anchor into playing-field-center shift (df_mm, dr_mm)
        if str(anchor_square).strip().lower() == "center":
            center_in_anchor = np.zeros(2, dtype=np.float64)
        else:
            df_idx, dr_idx = _square_c2_offset_indices(anchor_square)
            center_in_anchor = np.array(
                [(1.5 - df_idx) * self.pitch_file_mm, (2.5 - dr_idx) * self.pitch_rank_mm],
                dtype=np.float64,
            )
        delta_center = (R_2d @ center_in_anchor + t_anchor) - center_in_anchor
        df_mm, dr_mm = float(delta_center[0]), float(delta_center[1])

        updated = self.apply_board_delta(
            df_mm=df_mm,
            dr_mm=dr_mm,
            dz_mm=0.0,
            dyaw_deg=dyaw_deg,
            reason=reason,
            force=force,
        )
        report = {
            "n_pairs": len(pairs),
            "fitted_rotation": fitted_rotation,
            "anchor_square": str(anchor_square).strip().upper()
            if str(anchor_square).strip().lower() != "center"
            else "center",
            "df_mm": round(df_mm, 4),
            "dr_mm": round(dr_mm, 4),
            "dyaw_deg": round(dyaw_deg, 4),
            "t_anchor_mm": [round(float(t_anchor[0]), 4), round(float(t_anchor[1]), 4)],
            "rmse_mm": round(rmse_mm, 4),
            "max_residual_mm": round(max_err_mm, 4),
            "per_pair_residual_mm": [round(float(r), 4) for r in residuals],
        }
        return updated, report

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": BOARD_CALIBRATION_SCHEMA,
            "calibration_id": self.calibration_id,
            "source": self.source,
            "updated_utc": self.updated_utc,
            "robot_base": {
                "origin_world_m": [float(v) for v in self.robot_base_origin_world_m],
                "yaw_world_deg": float(self.robot_base_yaw_world_deg),
            },
            "board": {
                "anchor_square": self.anchor_square,
                "origin_c2_world_m": [float(v) for v in self.origin_c2_world_m],
                "R_world_from_board": [[float(v) for v in row] for row in self.R_world_from_board],
                "pitch_file_mm": float(self.pitch_file_mm),
                "pitch_rank_mm": float(self.pitch_rank_mm),
                "board_top_z_m": float(self.board_top_z_m),
                "board_thickness_m": float(self.board_thickness_m),
            },
            "robot_in_board_frame": dict(self.robot_in_board_frame),
            "gripper_model": dict(self.gripper_model),
            "history": [dict(item) for item in self.history],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoardCalibration:
        schema = str(data.get("schema", BOARD_CALIBRATION_SCHEMA))
        if schema != BOARD_CALIBRATION_SCHEMA:
            raise ValueError(f"Unsupported board calibration schema {schema!r}; expected {BOARD_CALIBRATION_SCHEMA!r}")
        rb = data["robot_base"]
        bd = data["board"]
        origin_c2 = tuple(float(v) for v in bd["origin_c2_world_m"])
        R_wb = tuple(tuple(float(v) for v in row) for row in bd["R_world_from_board"])
        robot_origin = tuple(float(v) for v in rb["origin_world_m"])
        return cls(
            calibration_id=str(data.get("calibration_id", "board_calibration_v3_20261215")),
            source=str(data.get("source", "board_calibration_v3.json")),
            updated_utc=str(data.get("updated_utc", "2026-12-15T06:45:49.729423+00:00")),
            robot_base_origin_world_m=(robot_origin[0], robot_origin[1], robot_origin[2]),
            robot_base_yaw_world_deg=float(rb["yaw_world_deg"]),
            anchor_square=str(bd.get("anchor_square", "C2")),
            origin_c2_world_m=(origin_c2[0], origin_c2[1], origin_c2[2]),
            R_world_from_board=(R_wb[0], R_wb[1], R_wb[2]),
            pitch_file_mm=float(bd["pitch_file_mm"]),
            pitch_rank_mm=float(bd["pitch_rank_mm"]),
            board_top_z_m=float(bd.get("board_top_z_m", origin_c2[2])),
            board_thickness_m=float(bd.get("board_thickness_m", 0.024)),
            gripper_model={k: float(v) for k, v in dict(data.get("gripper_model", _BASELINE_GRIPPER_MODEL)).items()},
            history=list(data.get("history", [])),
        )


def baseline_board_calibration() -> BoardCalibration:
    """Return the verified physical bench baseline calibration (board_calibration_v3)."""
    return BoardCalibration(
        calibration_id="board_calibration_v3_20261215",
        source="board_calibration_v3.json",
        updated_utc="2026-12-15T06:45:49.729423+00:00",
        robot_base_origin_world_m=_BASELINE_ROBOT_ORIGIN_WORLD_M,
        robot_base_yaw_world_deg=_BASELINE_ROBOT_YAW_WORLD_DEG,
        anchor_square="C2",
        origin_c2_world_m=_BASELINE_ORIGIN_C2_WORLD_M,
        R_world_from_board=_BASELINE_R_WORLD_FROM_BOARD,
        pitch_file_mm=41.375,
        pitch_rank_mm=41.0,
        board_top_z_m=_BASELINE_ORIGIN_C2_WORLD_M[2],
        board_thickness_m=0.024,
        gripper_model=dict(_BASELINE_GRIPPER_MODEL),
        history=[],
    )


def load_board_calibration(path: Path | str | None = None) -> BoardCalibration:
    """Load canonical BoardCalibration JSON, falling back to verified baseline if missing."""
    cal_path = Path(path) if path is not None else DEFAULT_BOARD_CALIBRATION_PATH
    if not cal_path.exists():
        return baseline_board_calibration()
    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    return BoardCalibration.from_dict(raw)


def save_board_calibration(cal: BoardCalibration, path: Path | str | None = None) -> Path:
    """Atomically write BoardCalibration JSON to disk."""
    target = Path(path) if path is not None else DEFAULT_BOARD_CALIBRATION_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cal.to_dict(), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def audit_calibration_consistency(cal: BoardCalibration) -> dict[str, Any]:
    """Audit internal calibration invariants and quantify stale Polycam workcell discrepancy."""
    R = cal.R_matrix
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_val = float(np.linalg.det(R))
    z_clearance_mm = (cal.board_top_z_m - cal.robot_base_origin_world_m[2]) * 1000.0

    orthonormal_ok = ortho_err < 1e-6 and abs(det_val - 1.0) < 1e-6 and float(R[2, 2]) > 0.99
    pitch_ok = (35.0 <= cal.pitch_file_mm <= 50.0) and (35.0 <= cal.pitch_rank_mm <= 50.0)
    z_clearance_ok = -10.0 <= z_clearance_mm <= 60.0

    discrepancy: dict[str, dict[str, Any]] = {}
    for sq in ("C1", "C2"):
        cal_pt = cal.square_center_world(sq)
        stale_pt = np.asarray(current_square_center(sq.lower()), dtype=np.float64)
        diff_mm = (cal_pt - stale_pt) * 1000.0
        discrepancy[sq.lower()] = {
            "delta_world_mm": [round(float(v), 2) for v in diff_mm],
            "xy_mm": round(float(math.hypot(diff_mm[0], diff_mm[1])), 2),
            "dz_mm": round(float(diff_mm[2]), 2),
            "norm_mm": round(float(np.linalg.norm(diff_mm)), 2),
        }

    warnings: list[str] = []
    if not orthonormal_ok:
        warnings.append(f"R_world_from_board failed orthonormality check (err={ortho_err:.2e}, det={det_val:.6f})")
    if not pitch_ok:
        warnings.append(
            f"Square pitch ({cal.pitch_file_mm:.3f}, {cal.pitch_rank_mm:.3f}) mm outside [35, 50] mm"
        )
    if not z_clearance_ok:
        warnings.append(f"Board top Z clearance {z_clearance_mm:+.2f} mm above base outside [-10, +60] mm")

    return {
        "ok": bool(orthonormal_ok and pitch_ok and z_clearance_ok),
        "calibration_id": cal.calibration_id,
        "invariants": {
            "orthonormal_ok": orthonormal_ok,
            "orthonormal_fro_err": ortho_err,
            "det_R": det_val,
            "pitch_ok": pitch_ok,
            "pitch_file_mm": cal.pitch_file_mm,
            "pitch_rank_mm": cal.pitch_rank_mm,
            "z_clearance_ok": z_clearance_ok,
            "board_above_base_mm": round(z_clearance_mm, 3),
        },
        "stale_polycam_discrepancy": discrepancy,
        "warnings": warnings,
    }


__all__ = [
    "BOARD_CALIBRATION_SCHEMA",
    "DEFAULT_BOARD_CALIBRATION_PATH",
    "MAX_HISTORY_ENTRIES",
    "MAX_RECAL_XY_MM",
    "MAX_RECAL_YAW_DEG",
    "MAX_RECAL_Z_MM",
    "VALID_SQUARES",
    "BoardCalibration",
    "audit_calibration_consistency",
    "baseline_board_calibration",
    "load_board_calibration",
    "save_board_calibration",
]
