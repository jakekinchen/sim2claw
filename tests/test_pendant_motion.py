"""Offline unit, invariant, and benchmark tests for ``sim2claw.pendant_motion``.

Strictly offline/simulation-only: never opens cameras, serial ports, or servo torque.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.optimize import minimize

from sim2claw.pendant_motion import (
    MAX_DRAG_STEP_M,
    MAX_LOCAL_JOINT_STEP_DEG,
    PENDANT_IK_SCHEMA,
    STS3215ActuatorPlant,
    project_drag,
    sim_rad_to_physical_units,
    solve_convex_qp,
)
from sim2claw.pendant_studio import PendantKinematicsService, PendantStudioError
from sim2claw.physical_sim_replay import physical_values_to_sim
from sim2claw.sync_route import (
    FOLDED_HOUSING_CONTACT_POSE,
    RECALIBRATED_FOLLOWER_PROFILE,
    SyncRoute,
)

EDGE_POSE = np.array([-0.223276, 0.565466, -0.5011, 0.716233, 1.964844, 0.45], dtype=np.float64)


@pytest.fixture(scope="module")
def service() -> PendantKinematicsService:
    return PendantKinematicsService()


@pytest.fixture(scope="module")
def home_pose(service: PendantKinematicsService) -> tuple[np.ndarray, np.ndarray]:
    boot = service.bootstrap()
    q = np.asarray(boot["home"]["joints_rad"], dtype=np.float64)
    tcp = np.asarray(boot["home"]["tcp_xyz_m"], dtype=np.float64)
    return q, tcp


@pytest.fixture(scope="module")
def physical_limits() -> tuple[np.ndarray, np.ndarray]:
    limits = np.rad2deg(SyncRoute(RECALIBRATED_FOLLOWER_PROFILE).limits)
    limits[5] = [0.0, 100.0]
    return limits[:, 0].copy(), limits[:, 1].copy()


def test_solve_convex_qp_matches_slsqp_and_satisfies_kkt() -> None:
    rng = np.random.default_rng(42)

    # 1. Unconstrained optimum inside feasible box
    H = np.diag([4.0, 2.0, 3.0, 5.0])
    g = np.array([-0.4, 0.2, -0.3, 0.5])
    C = np.vstack([np.eye(4), -np.eye(4)])
    d = np.full(8, 1.0)
    x, feasible, mu = solve_convex_qp(H, g, C, d)
    assert feasible is True
    np.testing.assert_allclose(x, -np.linalg.solve(H, g), atol=1e-10)
    np.testing.assert_allclose(mu, 0.0, atol=1e-10)

    # 2. Random SPD QPs with active/collinear linear constraints verified against SLSQP + KKT
    for _ in range(15):
        A = rng.normal(size=(5, 5))
        H_i = A.T @ A + 0.5 * np.eye(5)
        g_i = rng.normal(size=5) * 3.0
        C_box = np.vstack([np.eye(5), -np.eye(5)])
        d_box = np.full(10, 0.4)
        # Add random oblique planes passing near origin plus a duplicate collinear row
        n1 = rng.normal(size=5)
        n2 = rng.normal(size=5)
        C_i = np.vstack([C_box, n1[None, :], n1[None, :] * 1.5, n2[None, :]])
        d_i = np.concatenate([d_box, [0.05, 0.08, 0.03]])

        x_qp, ok_qp, mu_qp = solve_convex_qp(H_i, g_i, C_i, d_i)
        assert ok_qp is True
        assert np.all(C_i @ x_qp - d_i <= 1e-7)
        assert np.all(mu_qp >= -1e-8)
        # KKT complementary slackness & stationarity
        assert float(np.max(np.abs(mu_qp * (C_i @ x_qp - d_i)))) < 1e-6
        grad_lagrangian = H_i @ x_qp + g_i + C_i.T @ mu_qp
        assert float(np.linalg.norm(grad_lagrangian)) < 1e-6

        res = minimize(
            lambda v: 0.5 * float(v @ H_i @ v) + float(g_i @ v),
            np.zeros(5),
            jac=lambda v: H_i @ v + g_i,
            constraints={"type": "ineq", "fun": lambda v: d_i - C_i @ v, "jac": lambda _v: -C_i},
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 200},
        )
        assert res.success
        np.testing.assert_allclose(x_qp, res.x, atol=1e-5)

    # 3. Strictly infeasible constraints return feasible=False cleanly
    C_bad = np.array([[1.0, 0.0], [-1.0, 0.0]])
    d_bad = np.array([-0.5, -0.5])
    _, ok_bad, _ = solve_convex_qp(np.eye(2), np.zeros(2), C_bad, d_bad)
    assert ok_bad is False


def test_project_drag_contract_zero_delta_and_validation(
    service: PendantKinematicsService,
    home_pose: tuple[np.ndarray, np.ndarray],
) -> None:
    q_home, tcp_home = home_pose

    # Exact zero-delta drag is complete (not blocked, not limited)
    r0 = project_drag(service, current_joints_rad=q_home, target_tcp_xyz_m=tcp_home)
    expected_keys = {
        "joints_rad",
        "joints_deg",
        "physical_units",
        "tcp_xyz_m",
        "tcp_xyz_mm",
        "tcp_quat_wxyz",
        "jaw_point_axis",
        "table_clearance_mm",
        "jaw_clearance_mm",
        "tcp_above_board_mm",
        "housing_gap_mm",
        "sync_route_ok",
        "sync_route_error",
        "body_poses",
        "schema_version",
        "ok",
        "requested_tcp_xyz_m",
        "ik_residual_mm",
        "limited",
        "blocked",
        "constraint",
        "reach_clamped",
        "posture",
        "authority",
    }
    assert expected_keys.issubset(r0.keys())
    assert r0["schema_version"] == PENDANT_IK_SCHEMA
    assert r0["ok"] is True
    assert r0["blocked"] is False
    assert r0["limited"] is False
    assert r0["constraint"] is None
    assert r0["sync_route_ok"] is True
    assert r0["ik_residual_mm"] < 0.05
    assert r0["authority"]["physical_authority"] is False
    assert r0["authority"]["robot_motion"] is False
    assert r0["authority"]["camera_opened"] is False
    np.testing.assert_allclose(r0["joints_rad"], q_home, atol=1e-12)

    # Validation errors raise PendantStudioError
    with pytest.raises(PendantStudioError):
        project_drag(service, current_joints_rad=q_home)
    with pytest.raises(PendantStudioError):
        project_drag(service, current_joints_rad=q_home, delta_xyz_m=[float("nan"), 0.0, 0.0])
    with pytest.raises(PendantStudioError):
        project_drag(service, current_joints_rad=q_home, target_tcp_xyz_m=[100.0, 0.0, 0.0])
    with pytest.raises(PendantStudioError):
        project_drag(service, current_joints_rad=q_home, delta_xyz_m=[0.005, 0.0])
    with pytest.raises(PendantStudioError):
        project_drag(service, current_joints_rad=q_home[:3], delta_xyz_m=[0.005, 0.0, 0.0])
    with pytest.raises(PendantStudioError):
        project_drag(
            service,
            current_joints_rad=q_home,
            delta_xyz_m=[0.005, 0.0, 0.0],
            lower=[-90.0] * 6,
            upper=None,
        )
    with pytest.raises(PendantStudioError):
        project_drag(
            service,
            current_joints_rad=q_home,
            delta_xyz_m=[0.005, 0.0, 0.0],
            lower=[10.0] * 6,
            upper=[-10.0] * 6,
        )


def test_home_24_xy_accuracy_local_travel_latency_and_wrist_invariance(
    service: PendantKinematicsService,
    home_pose: tuple[np.ndarray, np.ndarray],
) -> None:
    q_home, tcp_home = home_pose
    # Warm up cached proximity probe once before measuring p95 latency
    service.project_drag(current_joints_rad=q_home, delta_xyz_m=[0.001, 0.0, 0.0])

    hits = 0
    latencies_ms: list[float] = []
    for angle in np.arange(24) * math.pi / 12.0:
        d = np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float64) * 0.008
        t0 = time.perf_counter()
        res = service.project_drag(
            current_joints_rad=q_home,
            target_tcp_xyz_m=tcp_home + d,
            approach_mode="preserve",
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        q_next = np.asarray(res["joints_rad"], dtype=np.float64)
        actual = np.asarray(res["tcp_xyz_m"], dtype=np.float64) - tcp_home
        err_mm = float(np.linalg.norm(actual - d) * 1000.0)
        max_deg = float(np.max(np.abs(np.rad2deg(q_next - q_home))))

        assert res["ok"] is True
        assert res["sync_route_ok"] is True
        assert res["blocked"] is False
        assert max_deg <= 6.0 + 1e-6
        # Zero incidental wrist-roll or gripper drift
        assert q_next[4] == pytest.approx(q_home[4], abs=1e-12)
        assert q_next[5] == pytest.approx(q_home[5], abs=1e-12)
        service.check_drag_transition(q_home, q_next)
        if err_mm <= 1.0:
            hits += 1

    assert hits == 24
    assert float(np.percentile(latencies_ms, 95)) < 50.0


def test_large_drag_clamps_to_12mm_step_retains_destination_and_converges(
    service: PendantKinematicsService,
    home_pose: tuple[np.ndarray, np.ndarray],
) -> None:
    q_cur, tcp_home = home_pose
    # Request a 72 mm diagonal move in free space across the workspace
    destination = tcp_home + np.array([0.050, 0.040, 0.032], dtype=np.float64)

    first = service.project_drag(current_joints_rad=q_cur, target_tcp_xyz_m=destination)
    np.testing.assert_allclose(first["requested_tcp_xyz_m"], destination, atol=1e-9)
    step0_m = float(np.linalg.norm(np.asarray(first["tcp_xyz_m"]) - tcp_home))
    assert 0.011 <= step0_m <= MAX_DRAG_STEP_M + 0.0005
    assert first["blocked"] is False
    assert first["limited"] is False
    # Residual reflects honest distance to full destination, not just the 12 mm clamp
    assert first["ik_residual_mm"] > 55.0

    # Iterating with the persistent destination converges cleanly with zero SyncRoute faults
    q_iter = q_cur.copy()
    for _ in range(10):
        res = service.project_drag(current_joints_rad=q_iter, target_tcp_xyz_m=destination)
        assert res["blocked"] is False
        q_next = np.asarray(res["joints_rad"], dtype=np.float64)
        assert float(np.max(np.abs(np.rad2deg(q_next - q_iter)))) <= 6.0 + 1e-6
        service.check_drag_transition(q_iter, q_next)
        q_iter = q_next

    final_tcp = np.asarray(service.forward_kinematics(q_iter)["tcp_xyz_m"], dtype=np.float64)
    assert float(np.linalg.norm(final_tcp - destination) * 1000.0) < 0.5


def test_edge_diagonal_slide_24_xy_nullspace_and_immediate_upward_escape(
    service: PendantKinematicsService,
) -> None:
    tcp_edge = np.asarray(service.forward_kinematics(EDGE_POSE)["tcp_xyz_m"], dtype=np.float64)

    # 1. Required frozen-benchmark diagonal [8, 0, -4]: >= 7 mm lateral slide + SyncRoute clean
    res_diag = service.project_drag(
        current_joints_rad=EDGE_POSE,
        target_tcp_xyz_m=tcp_edge + np.array([0.008, 0.0, -0.004]),
        approach_mode="preserve",
    )
    q_diag = np.asarray(res_diag["joints_rad"], dtype=np.float64)
    delta_diag_mm = (np.asarray(res_diag["tcp_xyz_m"]) - tcp_edge) * 1000.0
    assert res_diag["blocked"] is False
    assert delta_diag_mm[0] >= 7.0
    assert float(np.max(np.abs(np.rad2deg(q_diag - EDGE_POSE)))) <= 6.0 + 1e-6
    assert q_diag[4] == pytest.approx(EDGE_POSE[4], abs=1e-12)
    assert q_diag[5] == pytest.approx(EDGE_POSE[5], abs=1e-12)
    service.check_drag_transition(EDGE_POSE, q_diag)

    # 2. Immediate upward escape [0, 0, 8]
    res_up = service.project_drag(
        current_joints_rad=EDGE_POSE,
        target_tcp_xyz_m=tcp_edge + np.array([0.0, 0.0, 0.008]),
        approach_mode="preserve",
    )
    q_up = np.asarray(res_up["joints_rad"], dtype=np.float64)
    delta_up_mm = (np.asarray(res_up["tcp_xyz_m"]) - tcp_edge) * 1000.0
    assert res_up["blocked"] is False
    assert delta_up_mm[2] >= 7.5
    service.check_drag_transition(EDGE_POSE, q_up)

    # 3. 24 XY directions around pawn obstacle: 5-DOF nullspace avoidance achieves >= 22/24 hits
    hits = 0
    for angle in np.arange(24) * math.pi / 12.0:
        d = np.array([math.cos(angle), math.sin(angle), 0.0]) * 0.008
        r = service.project_drag(
            current_joints_rad=EDGE_POSE,
            target_tcp_xyz_m=tcp_edge + d,
            approach_mode="preserve",
        )
        q_next = np.asarray(r["joints_rad"], dtype=np.float64)
        assert r["sync_route_ok"] is True
        assert float(np.max(np.abs(np.rad2deg(q_next - EDGE_POSE)))) <= 6.0 + 1e-6
        if not r["blocked"]:
            service.check_drag_transition(EDGE_POSE, q_next)
        err_mm = float(np.linalg.norm((np.asarray(r["tcp_xyz_m"]) - tcp_edge) - d) * 1000.0)
        if err_mm <= 1.0:
            hits += 1
    assert hits >= 22

    # 4. Multi-step descent past pawn + immediate upward reversal
    q_desc = EDGE_POSE.copy()
    p_desc = tcp_edge.copy()
    for _ in range(5):
        r = service.project_drag(
            current_joints_rad=q_desc,
            target_tcp_xyz_m=p_desc + np.array([0.0, 0.0, -0.008]),
            approach_mode="preserve",
        )
        if r["blocked"]:
            break
        q_next = np.asarray(r["joints_rad"], dtype=np.float64)
        service.check_drag_transition(q_desc, q_next)
        q_desc = q_next
        p_desc = np.asarray(r["tcp_xyz_m"], dtype=np.float64)
    assert p_desc[2] < tcp_edge[2] - 0.015

    r_rev = service.project_drag(
        current_joints_rad=q_desc,
        target_tcp_xyz_m=p_desc + np.array([0.0, 0.0, 0.008]),
        approach_mode="preserve",
    )
    assert r_rev["blocked"] is False
    assert (r_rev["tcp_xyz_m"][2] - p_desc[2]) * 1000.0 >= 7.0
    service.check_drag_transition(q_desc, np.asarray(r_rev["joints_rad"], dtype=np.float64))


def test_tabletop_and_board_boundary_stops_slides_and_escapes(
    service: PendantKinematicsService,
    home_pose: tuple[np.ndarray, np.ndarray],
) -> None:
    q_cur, tcp_home = home_pose
    plunge_target = tcp_home - np.array([0.0, 0.0, 0.5])

    hit_reason: str | None = None
    for _ in range(30):
        res = service.project_drag(
            current_joints_rad=q_cur,
            target_tcp_xyz_m=plunge_target,
            approach_mode="preserve",
        )
        if res["blocked"]:
            assert res["limited"] is True
            hit_reason = res["constraint"]
            break
        q_next = np.asarray(res["joints_rad"], dtype=np.float64)
        service.check_drag_transition(q_cur, q_next)
        q_cur = q_next
    else:
        pytest.fail("Downward drag never reached tabletop/chessboard boundary.")

    assert hit_reason is not None and ("approaches" in hit_reason or "tabletop" in hit_reason)
    p_floor = np.asarray(service.forward_kinematics(q_cur)["tcp_xyz_m"], dtype=np.float64)

    # Diagonal drag pushing into the board still slides smoothly along +X
    r_slide = service.project_drag(
        current_joints_rad=q_cur,
        target_tcp_xyz_m=p_floor + np.array([0.008, 0.0, -0.004]),
        approach_mode="preserve",
    )
    assert r_slide["blocked"] is False
    assert (r_slide["tcp_xyz_m"][0] - p_floor[0]) * 1000.0 >= 6.0
    service.check_drag_transition(q_cur, np.asarray(r_slide["joints_rad"], dtype=np.float64))

    # Immediate upward escape lifts cleanly off the boundary
    r_esc = service.project_drag(
        current_joints_rad=q_cur,
        target_tcp_xyz_m=p_floor + np.array([0.0, 0.0, 0.008]),
        approach_mode="preserve",
    )
    assert r_esc["blocked"] is False
    assert (r_esc["tcp_xyz_m"][2] - p_floor[2]) * 1000.0 >= 7.5
    service.check_drag_transition(q_cur, np.asarray(r_esc["joints_rad"], dtype=np.float64))


def test_hard_joint_bounds_damp_without_crossing_and_reverse_immediately(
    service: PendantKinematicsService,
    home_pose: tuple[np.ndarray, np.ndarray],
    physical_limits: tuple[np.ndarray, np.ndarray],
) -> None:
    q_home, tcp_home = home_pose
    lo_base, hi_base = physical_limits
    home_phys = sim_rad_to_physical_units(q_home, service.joint_ranges[-1])

    # Tighten shoulder_pan upper bound to +1.0 deg above home
    lo = lo_base.copy()
    hi = hi_base.copy()
    hi[0] = float(home_phys[0] + 1.0)

    # Push in -X (drives shoulder_pan positive at home)
    q_cur = q_home.copy()
    saw_joint_limit_label = False
    for _ in range(6):
        p_cur = np.asarray(service.forward_kinematics(q_cur)["tcp_xyz_m"], dtype=np.float64)
        res = service.project_drag(
            current_joints_rad=q_cur,
            target_tcp_xyz_m=p_cur + np.array([-0.010, 0.0, 0.0]),
            lower=lo,
            upper=hi,
        )
        q_next = np.asarray(res["joints_rad"], dtype=np.float64)
        phys_next = sim_rad_to_physical_units(q_next, service.joint_ranges[-1])
        assert np.all(phys_next >= lo - 1e-6)
        assert np.all(phys_next <= hi + 1e-6)
        if not res["blocked"]:
            service.check_drag_transition(q_cur, q_next)
        if res["constraint"] and "Joint limit" in res["constraint"]:
            saw_joint_limit_label = True
        q_cur = q_next
    assert saw_joint_limit_label is True

    # Immediate reversal away from the stop moves at full accuracy without damping
    p_stop = np.asarray(service.forward_kinematics(q_cur)["tcp_xyz_m"], dtype=np.float64)
    res_rev = service.project_drag(
        current_joints_rad=q_cur,
        target_tcp_xyz_m=p_stop + np.array([0.008, 0.0, 0.0]),
        lower=lo,
        upper=hi,
    )
    assert res_rev["blocked"] is False
    assert res_rev["limited"] is False
    assert res_rev["ik_residual_mm"] < 0.5
    service.check_drag_transition(q_cur, np.asarray(res_rev["joints_rad"], dtype=np.float64))

    # Starting exactly on the bound: pushing outward never crosses; reversing escapes cleanly
    hi_exact = hi_base.copy()
    hi_exact[0] = float(home_phys[0])
    r_wall = service.project_drag(
        current_joints_rad=q_home,
        target_tcp_xyz_m=tcp_home + np.array([-0.008, 0.0, 0.0]),
        lower=lo,
        upper=hi_exact,
    )
    phys_wall = sim_rad_to_physical_units(np.asarray(r_wall["joints_rad"]), service.joint_ranges[-1])
    assert phys_wall[0] <= hi_exact[0] + 1e-6

    r_away = service.project_drag(
        current_joints_rad=q_home,
        target_tcp_xyz_m=tcp_home + np.array([0.008, 0.0, 0.0]),
        lower=lo,
        upper=hi_exact,
    )
    assert r_away["blocked"] is False
    assert r_away["ik_residual_mm"] < 0.5


def test_folded_housing_contact_departure_is_sync_route_safe_and_unfolds(
    service: PendantKinematicsService,
) -> None:
    grip = service.joint_ranges[-1]
    q_folded = physical_values_to_sim(np.asarray(FOLDED_HOUSING_CONTACT_POSE, dtype=np.float64), grip)
    fk_folded = service.forward_kinematics(q_folded)
    tcp_folded = np.asarray(fk_folded["tcp_xyz_m"], dtype=np.float64)
    start_gap_mm = float(fk_folded["housing_gap_mm"])

    latencies_ms: list[float] = []
    admitted = 0
    for angle in np.arange(24) * math.pi / 12.0:
        d = np.array([math.cos(angle), math.sin(angle), 0.0]) * 0.008
        t0 = time.perf_counter()
        res = service.project_drag(
            current_joints_rad=q_folded,
            target_tcp_xyz_m=tcp_folded + d,
            approach_mode="preserve",
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        q_next = np.asarray(res["joints_rad"], dtype=np.float64)
        assert res["sync_route_ok"] is True
        assert float(np.max(np.abs(np.rad2deg(q_next - q_folded)))) <= 6.0 + 1e-6
        assert q_next[4] == pytest.approx(q_folded[4], abs=1e-12)
        assert q_next[5] == pytest.approx(q_folded[5], abs=1e-12)
        if not res["blocked"]:
            admitted += 1
            # Authoritative SyncRoute check confirms housing gap never closes
            service.check_drag_transition(q_folded, q_next)
            assert float(res["housing_gap_mm"]) >= start_gap_mm - 0.25

    assert admitted >= 20
    assert float(np.percentile(latencies_ms, 95)) < 50.0

    # Multi-step upward departure smoothly unfolds away from folded rest
    q_cur = q_folded.copy()
    for _ in range(5):
        p_cur = np.asarray(service.forward_kinematics(q_cur)["tcp_xyz_m"], dtype=np.float64)
        res = service.project_drag(
            current_joints_rad=q_cur,
            target_tcp_xyz_m=p_cur + np.array([0.0, 0.0, 0.008]),
            approach_mode="preserve",
        )
        assert res["blocked"] is False
        q_next = np.asarray(res["joints_rad"], dtype=np.float64)
        service.check_drag_transition(q_cur, q_next)
        q_cur = q_next
    final_tcp = np.asarray(service.forward_kinematics(q_cur)["tcp_xyz_m"], dtype=np.float64)
    assert (final_tcp[2] - tcp_folded[2]) * 1000.0 >= 25.0


def test_tool_frame_and_approach_modes(
    service: PendantKinematicsService,
    home_pose: tuple[np.ndarray, np.ndarray],
) -> None:
    q_home, tcp_home = home_pose
    fk_home = service.forward_kinematics(q_home)
    jaw_axis = np.asarray(fk_home["jaw_point_axis"], dtype=np.float64)

    # Tool-frame +X delta aligns with the gripper's pointing axis (site x-axis)
    res_tool = service.project_drag(
        current_joints_rad=q_home,
        delta_xyz_m=[0.008, 0.0, 0.0],
        frame="tool",
        approach_mode="preserve",
    )
    actual_tool = np.asarray(res_tool["tcp_xyz_m"], dtype=np.float64) - tcp_home
    np.testing.assert_allclose(actual_tool, jaw_axis * 0.008, atol=0.0005)
    service.check_drag_transition(q_home, np.asarray(res_tool["joints_rad"], dtype=np.float64))

    for mode in ("preserve", "downward", "free"):
        res = service.project_drag(
            current_joints_rad=q_home,
            delta_xyz_m=[0.006, 0.004, 0.0],
            frame="world",
            approach_mode=mode,
        )
        assert res["ok"] is True
        assert res["blocked"] is False
        assert res["ik_residual_mm"] < 1.0
        service.check_drag_transition(q_home, np.asarray(res["joints_rad"], dtype=np.float64))


def test_sts3215_actuator_plant_determinism_causality_and_deadband() -> None:
    start = [0.0, -25.0, 35.0, 50.0, 0.0, 20.0]
    p1 = STS3215ActuatorPlant(start)
    p2 = STS3215ActuatorPlant(start)

    # 1. Causality / transport delay: a step applied at t=0 does not alter motion at t=0.015 s
    #    relative to holding start (shortest delay is ~36 ms)
    p_hold = STS3215ActuatorPlant(start)
    step_cmd = [15.0, -15.0, 25.0, 60.0, 10.0, 30.0]
    out_step_early = p1.step(step_cmd, 0.015)
    out_hold_early = p_hold.step(start, 0.015)
    np.testing.assert_allclose(out_step_early, out_hold_early, atol=1e-12)

    # 2. Determinism across identical trajectories
    p1_reset = STS3215ActuatorPlant(start)
    for _ in range(25):
        y1 = p1_reset.step(step_cmd, 0.05)
        y2 = p2.step(step_cmd, 0.05)
        np.testing.assert_allclose(y1, y2, atol=1e-12)

    # 3. Plant tracks toward step command but exhibits realistic static gravity/bias offset
    assert abs(y1[0] - step_cmd[0]) < 1.5
    assert abs(y1[2] - step_cmd[2]) > 0.2  # elbow bias + gravity sag + deadband
