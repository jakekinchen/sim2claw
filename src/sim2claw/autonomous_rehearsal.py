"""Continuous offline SO-101 sequences. No bus, actuator writes, or live mode."""

from dataclasses import dataclass

import numpy as np

from .pendant_motion import STS3215ActuatorPlant
from .pendant_studio import _sim_rad_to_physical_units
from .pendant_trajectory import (
    CONTROL_HZ, EXCURSION, MAX_SESSION_DURATION_S, CommandDynamics, validate_move,
)
from .physical_sim_replay import physical_values_to_sim
from .robot_bench import SysIDv2Feedforward, Waypoint, compile_trajectory
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE, SyncRoute

DT = 1 / CONTROL_HZ
VELOCITY = np.array([7., 7., 7., 7., 12., 12.5])
WINDOW = 6
LIMIT_MM = 3.0


@dataclass(frozen=True)
class Scenario:
    label: str
    delay_ms: float = 0
    deadband_scale: float = 1
    feedback_age_ms: float = 0
    encoder_grid: bool = False


def hold_result(positions_mm, requested_mm, actual, goal):
    """Use the original requested point for all six readings, plus joint checks."""
    xyz, target, q, desired = map(np.asarray, (positions_mm, requested_mm, actual, goal))
    if (xyz.shape != (WINDOW, 3) or target.shape != (3,) or q.shape != (6,)
            or desired.shape != (6,) or not all(np.isfinite(x).all() for x in (xyz, target, q, desired))):
        raise ValueError("Invalid terminal observations")
    error = np.linalg.norm(xyz - target, axis=1)
    joint = np.abs(q - desired)
    return dict(peak_mm=float(max(error)), final_mm=float(error[-1]),
                arm_error_deg=joint[:5].tolist(), jaw_error_pct=float(joint[5]),
                final_xyz_mm=xyz[-1].tolist(), requested_mm=target.tolist(),
                verified=bool(max(error) <= LIMIT_MM and max(joint[:5]) <= 1 and joint[5] <= 2))


def tcp_mm(service, q):
    rad = physical_values_to_sim(q, service.joint_ranges[-1])
    with service._lock:
        return np.array(service._eval_fk_unlocked(rad, run_sync_route=False)["tcp_xyz_m"]) * 1000


def prepare(service, start, offsets_mm, *, depart=False, hold_s=1.5, park_cycle=False,
            separate_park=None):
    """Resolve absolute requests relative to one fixed origin before simulating."""
    start = np.array(start, dtype=float)
    offsets = np.array(offsets_mm, dtype=float)
    if (start.shape != (6,) or not np.isfinite(start).all() or offsets.ndim != 2
            or offsets.shape[1:] != (3,) or not 1 <= len(offsets) <= 12
            or not np.isfinite(offsets).all() or not WINDOW * DT <= hold_s <= 3):
        raise ValueError("Invalid rehearsal inputs")
    if service.follower_profile != RECALIBRATED_FOLLOWER_PROFILE:
        raise ValueError("Unexpected follower profile")
    grip = service.joint_ranges[-1]
    q = physical_values_to_sim(start, grip)
    if separate_park is not None and not (park_cycle and depart):
        raise ValueError("A separate park requires a departure and a park cycle")
    points, goals = [], []

    def append(label, plan, xyz):
        if not plan["ok"] or not plan["trajectory_validated"] or plan["execution_authorized"]:
            raise ValueError(plan.get("reason") or "Unverified rehearsal route")
        target = np.array(plan["target"]["joints_rad"])
        if np.linalg.norm(1000 * np.asarray(plan["target"]["tcp_xyz_m"]) - xyz) > 1:
            raise ValueError("Target projection exceeds 1 mm")
        points.append(Waypoint(label, _sim_rad_to_physical_units(target, grip),
                               hold_s=hold_s, max_speed_deg_s=7, max_gripper_speed_pct_s=12.5))
        goals.append(xyz)
        return target

    if park_cycle:
        if depart and separate_park is None:
            raise ValueError("Return to park requires strict clearance throughout")
        park_units = start if separate_park is None else np.asarray(separate_park, dtype=float)
        if park_units.shape != (6,) or not np.isfinite(park_units).all():
            raise ValueError("Invalid park pose")
        strict = SyncRoute(service.follower_profile, allow_folded_rest_departure=False)
        strict.check_observation(park_units)
        park = physical_values_to_sim(park_units, grip)
        ready = service.ready_plan(park, speed_percent=50, use_feedforward=True)
        if not ready["ok"] or not ready["trajectory_validated"] or ready["execution_authorized"]:
            raise ValueError("Unverified staging reference")
        stage = park + .40 * (np.asarray(ready["target"]["joints_rad"]) - park)
        approach = service.plan_trajectory(start_joints_rad=q, target_joints_rad=stage,
                                           speed_percent=50, use_feedforward=True)
        q = append("stage", approach, 1000 * np.array(service.forward_kinematics(stage)["tcp_xyz_m"]))
    elif depart:
        ready = service.ready_plan(q, speed_percent=50, use_feedforward=True)
        q = append("ready", ready, 1000 * np.array(ready["target"]["tcp_xyz_m"]))
    origin = 1000 * np.array(service.forward_kinematics(q)["tcp_xyz_m"])
    for i, xyz in enumerate(origin + offsets):
        plan = service.plan_trajectory(start_joints_rad=q, target_tcp_xyz_m=xyz/1000,
                                       wrist_roll_rad=q[4], gripper_rad=q[5],
                                       speed_percent=50, use_feedforward=True)
        q = append(f"target-{i+1}", plan, xyz)
    if park_cycle:
        home = service.plan_trajectory(start_joints_rad=q, target_joints_rad=park,
                                       speed_percent=50, use_feedforward=True)
        q = append("park", home, tcp_mm(service, park_units))
        if not np.allclose(q, park, rtol=0, atol=1e-8):
            raise ValueError("Park joints differ from start")
    compiled = compile_trajectory(start, points, control_hz=CONTROL_HZ)
    bounds = np.rad2deg(service.joint_ranges)
    bounds[5] = [0, 100]
    route = SyncRoute(service.follower_profile, allow_folded_rest_departure=depart)
    validate_move(compiled, route, *bounds.T, max_duration=MAX_SESSION_DURATION_S)
    if separate_park is not None:
        # Only the first phase can leave folded rest. Independently check
        # the complete nominal target and return path with no exception.
        tail = compiled["q_des"][compiled["phase_spans"][0]["end_idx"]:]
        strict.check_observation(tail[0])
        for a, b in zip(tail[:-1], tail[1:], strict=True):
            strict.check(a, b, lambda: None)
    return dict(compiled=compiled, goals=goals, origin=origin, bounds=bounds, depart=depart)


def retained_start_pose(sample, calibration_bytes, seed):
    """Bind the direct controller's stored command and independent encoder pose."""
    import hashlib
    import json
    from .digital_follower import normalize_raw
    from .release_evidence import startup_assessment
    from .scene import ROBOT_JOINTS

    if (hashlib.sha256(calibration_bytes).hexdigest() != RECALIBRATED_FOLLOWER_PROFILE
            or sample.get("profile_sha256") != RECALIBRATED_FOLLOWER_PROFILE):
        raise ValueError("Unexpected retained-start calibration")
    assessment = startup_assessment(sample)
    if assessment["issue"]:
        raise ValueError(assessment["issue"])
    cal = json.loads(calibration_bytes)
    for bank in ("raw", "retained_goal_raw"):
        for joint, count in zip(ROBOT_JOINTS, sample[bank], strict=True):
            if not cal[joint]["range_min"] <= count <= cal[joint]["range_max"]:
                raise ValueError(f"{joint} outside calibration in {bank}")
    if not np.allclose(normalize_raw(cal, sample["retained_goal_raw"]), seed, rtol=0, atol=1e-8):
        raise ValueError("Plan origin differs from the retained command")
    return normalize_raw(cal, sample["raw"])


def rehearse(service, plan, model, scenario, *, settle_gain=0.0, initial_command_phys=None,
             retained_start=None, calibration_bytes=None):
    """Keep continuous servo and controller memory. A failed waypoint ends the episode."""
    if not 0 <= settle_gain <= 1:
        raise ValueError("Invalid simulated feedback gain")
    compiled = plan["compiled"]
    trajectory = compiled["q_des"]
    start = trajectory[0].copy()
    lower, upper = plan["bounds"].T
    command = sent = actual = start
    if retained_start is not None:
        if initial_command_phys is not None or plan["depart"] or calibration_bytes is None:
            raise ValueError("Retained startup requires a strict plan, calibration and no command override")
        actual = retained_start_pose(retained_start, calibration_bytes, start)
        initial_command_phys = start
    measured = actual.copy()
    count = 360 / 4095
    plant = STS3215ActuatorPlant(actual, model_payload=model, initial_command_phys=initial_command_phys)
    plant.delay_s += scenario.delay_ms/1000
    plant.deadband *= scenario.deadband_scale
    controller = SysIDv2Feedforward(model)
    dynamics = CommandDynamics(start, VELOCITY)
    route = SyncRoute(service.follower_profile, allow_folded_rest_departure=plan["depart"])
    result = dict(proof_class="simulation", hardware_authority=False, scenario=vars(scenario),
                  duration_s=compiled["duration_s"], origin_mm=plan["origin"].tolist(),
                  phases=[], steps=0, passed=False, release_evaluated=False, settle_gain=settle_gain)
    try:
        if retained_start is not None:
            result.update(measured_start=measured.tolist(), retained_command=start.tolist())
            route.check_power_transition(measured, start, lambda: None)
        route.check_observation(actual)
        if initial_command_phys is not None:
            # Counterfactual powered hold. Preserve the actual transient in
            # this plant, including any residual at the start of the path.
            baseline = tcp_mm(service, measured)
            result.update(hold_peak_mm=0., hold_ms=0)
            limits = np.array([.65]*5 + [.6]) if retained_start is not None else np.array([1]*5 + [2])
            peak = np.zeros(6)
            for tick in range(200):
                actual = plant.step(start, .005)
                peak = np.maximum(peak, np.abs(actual - measured))
                error = float(np.linalg.norm(tcp_mm(service, actual) - baseline))
                result.update(hold_peak_mm=max(result["hold_peak_mm"], error), hold_ms=(tick+1)*5,
                              hold_peak_travel=peak.tolist())
                route.check_observation(actual)
                if error > LIMIT_MM or np.any(peak > limits):
                    raise ValueError("Initial hold departed the target envelope")
        for phase, xyz in zip(compiled["phase_spans"], plan["goals"], strict=True):
            end = phase["end_idx"]
            target = trajectory[end]
            if not np.allclose(trajectory[end-WINDOW+1:end+1], target, rtol=0, atol=1e-8):
                raise ValueError("No stationary hold")
            terminal = []
            park_hold = []
            for i in range(phase["start_idx"], end+1):
                if not 0 <= scenario.feedback_age_ms <= 100:
                    raise ValueError("Stale observation")
                # Never anticipate an unverified next phase, even during delay compensation.
                goal = controller.step(trajectory[:end+1], i, DT, actual,
                                       lower_limits=lower, upper_limits=upper)
                # Offline comparison only. Feed back the last observed error
                # during the stationary portion, upstream of the same governor.
                if settle_gain and compiled["labels"][i].endswith("_hold"):
                    goal[:5] += np.clip((target-actual)[:5]*settle_gain, -.75, .75)
                if phase["label"] == "park" and compiled["labels"][i].endswith("_hold"):
                    # Remove compensation through the same rate limiter before handoff.
                    goal = target.copy()
                proposed = dynamics.advance(goal).copy()
                if (not np.all(np.abs(proposed-command) <= VELOCITY*DT + 1e-7)
                        or np.any(abs(proposed-start) >= EXCURSION)
                        or np.any(proposed < lower) or np.any(proposed > upper)):
                    raise ValueError("Command outside session limits")
                encoded = proposed.copy()
                if scenario.encoder_grid:
                    # Synthetic arm count grid anchored to the recorded start.
                    encoded[:5] = start[:5] + count*np.floor((proposed[:5]-start[:5])/count + 1e-9)
                route.check(actual, encoded, lambda: None)
                plant.step(sent, DT if i == 1 else DT-.003)
                command = proposed
                sent = encoded
                actual = plant.step(sent, .003)
                if scenario.encoder_grid:
                    actual[:5] = start[:5] + count*np.rint((actual[:5]-start[:5])/count)
                result["steps"] = i
                route.check_observation(actual)
                if (np.any(abs(actual-start) >= EXCURSION) or
                        not np.all(abs(actual-sent) <= [6, 6, 6, 6, 8, 12])):
                    raise ValueError("Observation outside session limits")
                if i > end-WINDOW:
                    terminal.append(tcp_mm(service, actual))
                    if phase["label"] == "park":
                        park_hold.append([sent.tolist(), actual.tolist()])
            score = hold_result(terminal, xyz, actual, target)
            score.update(label=phase["label"], end_step=end)
            if phase["label"] == "park":
                score.update(park_hold=park_hold)
            result["phases"].append(score)
            if not score["verified"]:
                raise ValueError("Unverified hold at " + phase["label"])
            if phase["label"] in ("ready", "stage"):
                # No further folded-departure exception once the approach is complete.
                route = SyncRoute(service.follower_profile, allow_folded_rest_departure=False)
                route.check_observation(actual)
        result.update(passed=True, reason="all_targets_verified_in_simulation")
    except ValueError as error:
        result["reason"] = str(error)
    return result
