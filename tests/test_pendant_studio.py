"""Tests for the minimalist MuJoCo-backed Studio Pendant (`/pendant.html`)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sim2claw.pendant_studio import (
    PENDANT_BOOTSTRAP_SCHEMA,
    PENDANT_FK_SCHEMA,
    PENDANT_IK_SCHEMA,
    PENDANT_PLAN_SCHEMA,
    PendantKinematicsService,
    PendantStudioError,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _quat_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)
    return _quat_mul(_quat_mul(q, qv), q_conj)[1:]


def _axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    half = 0.5 * angle
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _eval_client_tree_fk(tree: dict, joints_rad: list[float]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Replicate pendant3d.js's exact parent-child Three.js transform chain."""
    world_pos: dict[str, np.ndarray] = {}
    world_quat: dict[str, np.ndarray] = {}
    for node in tree["nodes"]:
        parent = node["parent"]
        p_pos = world_pos[parent] if parent in world_pos else np.zeros(3, dtype=np.float64)
        p_quat = world_quat[parent] if parent in world_quat else np.array([1.0, 0.0, 0.0, 0.0])

        local_pos = np.asarray(node["pos"], dtype=np.float64)
        local_quat = np.asarray(node["quat_wxyz"], dtype=np.float64)
        ji = node["joint_index"]
        if ji is not None:
            j_rot = _axis_angle_quat(np.asarray(node["joint_axis"], dtype=np.float64), float(joints_rad[ji]))
            local_quat = _quat_mul(local_quat, j_rot)

        world_pos[node["name"]] = p_pos + _quat_rot(p_quat, local_pos)
        world_quat[node["name"]] = _quat_mul(p_quat, local_quat)

    tip = tree["tcp_site"]
    tp = tip["parent"]
    tcp_pos = world_pos[tp] + _quat_rot(world_quat[tp], np.asarray(tip["pos"], dtype=np.float64))
    return world_pos, tcp_pos


def test_pendant_bootstrap_exposes_six_reachable_poses_and_honest_authority() -> None:
    svc = PendantKinematicsService()
    payload = svc.bootstrap()

    assert payload["schema_version"] == PENDANT_BOOTSTRAP_SCHEMA
    assert payload["ok"] is True
    assert payload["dof"] == 6
    assert payload["authority"]["physical_authority"] is False
    assert payload["authority"]["robot_motion"] is False
    assert payload["authority"]["calibration_proof_claimed"] is False

    poses = payload["calibration_poses"]
    assert len(poses) == 6
    for idx, pose in enumerate(poses, start=1):
        assert pose["index"] == idx
        assert pose["total"] == 6
        assert len(pose["joints_rad"]) == 6
        assert pose["ik_residual_mm"] < 5.0
        assert pose["table_clearance_mm"] > 20.0
        norm = float(np.linalg.norm(pose["dome_direction"]))
        assert norm == pytest.approx(1.0, abs=1e-3)


def test_exported_kinematic_tree_matches_mujoco_fk_to_submillimeter() -> None:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    tree = boot["kinematic_tree"]

    # Verify across home pose and all 6 calibration poses
    test_joint_sets = [boot["home"]["joints_rad"]] + [
        pose["joints_rad"] for pose in boot["calibration_poses"]
    ]
    for q in test_joint_sets:
        fk = svc.forward_kinematics(q)
        assert fk["schema_version"] == PENDANT_FK_SCHEMA
        client_bodies, client_tcp = _eval_client_tree_fk(tree, fk["joints_rad"])
        mj_tcp = np.asarray(fk["tcp_xyz_m"], dtype=np.float64)
        np.testing.assert_allclose(client_tcp, mj_tcp, atol=1e-4)
        for body_name, pose_dict in fk["body_poses"].items():
            np.testing.assert_allclose(
                client_bodies[body_name],
                np.asarray(pose_dict["pos"], dtype=np.float64),
                atol=1e-4,
            )


def test_pendant_ik_solves_cartesian_jog_and_rejects_malformed_inputs() -> None:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    home_q = boot["home"]["joints_rad"]
    home_tcp = np.asarray(boot["home"]["tcp_xyz_m"], dtype=np.float64)

    solved = svc.solve_ik(
        current_joints_rad=home_q,
        delta_xyz_m=[0.0, 0.0, 0.035],
    )
    assert solved["schema_version"] == PENDANT_IK_SCHEMA
    assert solved["ok"] is True
    assert solved["authority"]["physical_authority"] is False
    new_tcp = np.asarray(solved["tcp_xyz_m"], dtype=np.float64)
    assert new_tcp[2] - home_tcp[2] == pytest.approx(0.035, abs=0.004)

    with pytest.raises(PendantStudioError):
        svc.forward_kinematics([0.0, 0.0])

    with pytest.raises(PendantStudioError):
        svc.solve_ik(current_joints_rad=home_q, delta_xyz_m=[float("nan"), 0.0, 0.0])


def test_pendant_web_surface_assets_exist_and_keep_minimalist_contract() -> None:
    html = (REPO_ROOT / "src/sim2claw/studio_web/pendant.html").read_text(encoding="utf-8")
    css = (REPO_ROOT / "src/sim2claw/studio_web/pendant.css").read_text(encoding="utf-8")
    js = (REPO_ROOT / "src/sim2claw/studio_web/pendant.js").read_text(encoding="utf-8")
    three_js = (REPO_ROOT / "src/sim2claw/studio_web/pendant3d.js").read_text(encoding="utf-8")
    studio_index = (REPO_ROOT / "src/sim2claw/studio_web/index.html").read_text(encoding="utf-8")

    assert 'href="/pendant.html"' in studio_index
    assert 'id="pendant-canvas"' in html
    assert 'id="hold-move-btn"' in html
    assert 'id="cal-skip-btn"' in html
    assert 'id="pip-card"' in html
    assert 'id="pip-stream"' in html
    assert 'id="btn-pip-camera"' in html
    assert 'id="teach-live-mirror-btn"' in html
    assert 'id="safety-warning-chip"' in html
    assert "Display preview · uncalibrated" in html
    assert 'data-tab="home"' in html
    assert 'data-tab="move"' in html
    assert 'data-tab="teach"' in html
    assert 'data-tab="settings"' in html
    assert "physical_authority: false" in html
    assert "@media (max-width: 760px)" in css
    assert ".pip-card" in css
    assert 'fetch("/api/pendant/bootstrap"' in js
    assert 'fetch("/api/pendant/ik"' in js
    assert 'fetch("/api/live/session"' in js
    assert "/api/live/cameras/" in js
    assert "physicalFollowerDegreesToSimRad" in js
    assert "nudgeWristOrientation" in js
    assert "evaluateSafetyFeedback" in js
    assert "releaseLiveSessionIfIdle" in js
    assert "PendantStage3D" in three_js
    assert "createCharucoTexture" in three_js
    assert "_buildTcpGizmo" in three_js
    assert "_buildCalibrationDome" in three_js
    assert "_buildClearanceHalo" in three_js
    assert "setSafetyFeedback" in three_js
    assert "onGizmoRotate" in three_js
    assert 'id="xyz-target-form"' in html
    assert 'id="sync-route-banner"' in html
    assert 'id="pip-grid"' in html
    assert 'id="top-cameras-btn"' in html
    assert 'id="estop-btn"' in html
    assert 'id="chk-workcell-clear"' in html
    assert 'id="chk-cutoff-ready"' in html
    assert 'id="chk-live-drag-arm"' in html
    assert 'id="operator-auth-box"' in html
    assert 'id="pose-legend"' in html
    assert 'id="pose-legend-ghost"' in html
    assert "Physical cameras" in html
    assert "Solid arm · measured pose" in html
    assert "Ghost arm · preview target" in html
    assert 'fetch("/api/pendant/plan"' in js
    assert 'fetch("/api/pendant/execute/start"' in js
    assert 'fetch("/api/pendant/execute/heartbeat"' in js
    assert 'fetch("/api/pendant/execute/release"' in js
    assert 'fetch("/api/pendant/execute/estop"' in js
    assert 'fetch("/api/pendant/execute/drag/start"' in js
    assert 'fetch("/api/pendant/execute/drag/update"' in js
    assert 'fetch("/api/operator/unlock"' in js
    assert 'fetch("/api/operator/lock"' in js
    assert "setPlannedTrajectory" in three_js
    assert "setGizmoFrame" in three_js
    assert "onBoardPick" in three_js
    assert "lostpointercapture" in three_js
    assert "cancelActiveDrag" in three_js
    assert "setGizmoLiveArmed" in three_js


def test_pendant_exposes_recalibrated_eeprom_bounds_and_workcell_squares() -> None:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()

    joints = {row["name"]: row for row in boot["joints"]}
    # Recalibrated December EEPROM bounds cover folded rear rest without silent clamping
    assert joints["shoulder_lift"]["min_deg"] <= -105.0
    assert joints["elbow_flex"]["max_deg"] >= 96.0
    assert joints["wrist_flex"]["min_deg"] <= -103.0

    workcell = boot["workcell"]
    assert len(workcell["board_squares"]) == 64
    assert "d4" in workcell["board_squares"]
    assert len(workcell["presets"]) >= 4


def test_pendant_plan_trajectory_checks_sync_route_and_rejects_table_collision() -> None:
    svc = PendantKinematicsService()
    boot = svc.bootstrap()
    assert boot["home"]["sync_route_ok"] is True
    home_q = boot["home"]["joints_rad"]
    c2 = boot["workcell"]["board_squares"]["c2"]

    # Valid reachable hover above c2 passes SyncRoute and returns 3D path waypoints
    good_plan = svc.plan_trajectory(
        start_joints_rad=home_q,
        target_tcp_xyz_m=[c2[0], c2[1], c2[2] + 0.075],
        approach_mode="downward",
    )
    assert good_plan["schema_version"] == PENDANT_PLAN_SCHEMA
    assert good_plan["ok"] is True
    assert good_plan["sync_route_ok"] is True
    assert good_plan["authority"]["physical_authority"] is False
    assert len(good_plan["waypoints_xyz_m"]) >= 10
    assert good_plan["min_table_clearance_mm"] > 2.0

    # Target plunging into the tabletop must be blocked by SyncRoute (not silently accepted)
    bad_plan = svc.plan_trajectory(
        start_joints_rad=home_q,
        target_tcp_xyz_m=[c2[0], c2[1], boot["workcell"]["table_top_z_m"] - 0.05],
        approach_mode="downward",
    )
    assert bad_plan["ok"] is False
    assert bad_plan["sync_route_ok"] is False
    assert bad_plan["sync_route_error"] is not None

    # Tool-frame jog works cleanly alongside world-frame jog
    tool_ik = svc.solve_ik(
        current_joints_rad=home_q,
        delta_xyz_m=[0.0, 0.0, 0.02],
        frame="tool",
        approach_mode="preserve",
    )
    assert tool_ik["ok"] is True
    assert "sync_route_ok" in tool_ik
    assert "housing_gap_mm" in tool_ik
