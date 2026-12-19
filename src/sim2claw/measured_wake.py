"""Measured wake and verified shutdown at a host-pinned seated rest."""

from dataclasses import dataclass

from .digital_follower import follower_endpoint, natural_rest_observation, read_follower_passive
from .pendant_park import park_settling
from .physical_gateway import (DIGITAL_STARTUP_SETTLE_SAMPLES, IDLE_CURRENT_ADC_NOISE_MAX_RAW,
                               PhysicalGatewayError, ROBOT_JOINTS,
                               idle_current_anomaly, inspect_isolated_servo_read_only)
from .release_evidence import INTERVAL_S, MAX_GAP_S, RELEASE_SAMPLES, release_issue, release_offsets, startup_assessment
from .robot_bench import ParkAlignment, measured_park_alignment, raw_to_units, units_to_raw
from .sync_route import RECALIBRATED_FOLLOWER_PROFILE


def inspect_seated_rest(alignment, calibration, *, guard, sleep):
    """Inspect the current seat with outputs off. Caller owns the workcell lock."""
    from .folded_rest import is_operator_rest_candidate

    if not is_operator_rest_candidate(alignment.raw, RECALIBRATED_FOLLOWER_PROFILE, calibration=calibration):
        raise PhysicalGatewayError("The encoders do not match the confirmed built-in rest.")
    wake = MeasuredWake(alignment.raw, alignment.retained)
    evidence = {}
    wake.check_idle(guard, calibration, evidence)
    # The first reader closed its port. Confirm the same banks independently
    # after the delayed dwell, with no servo commands or register writes.
    sleep(2.0)
    guard()
    port, profile = follower_endpoint()
    if port != evidence["port"] or profile != RECALIBRATED_FOLLOWER_PROFILE:
        raise PhysicalGatewayError("Follower identity changed during the rest check.")
    later = read_follower_passive(port)
    guard()
    if not wake.alignment(later, calibration, profile) or later != evidence["arm"]:
        raise PhysicalGatewayError("The torque-off reading changed during the rest check.")
    trace = evidence["trace"]
    rows = trace["samples"]
    return {
        "raw": list(alignment.raw),
        "retained_raw": list(alignment.retained),
        "samples": len(rows),
        "duration_s": rows[-1]["end"] - rows[0]["start"],
        "max_gap_s": max(b["start"] - a["start"] for a, b in zip(rows, rows[1:])),
        "current_events": trace.get("current_events", []),
        "delayed_read": later,
        "hardware_authority": False,
    }


@dataclass(frozen=True)
class MeasuredWake:
    """The host reviews both banks. The retained bank is a predicate, never a target."""

    raw: tuple[int, ...]
    retained: tuple[int, ...]

    def __post_init__(self):
        for bank in (self.raw, self.retained):
            if (type(bank) is not tuple or len(bank) != 6
                    or any(type(n) is not int or not 0 <= n <= 4095 for n in bank)):
                raise ValueError("Expected two complete host-reviewed encoder banks.")

    def to_dict(self):
        return dict(raw=self.raw, retained=self.retained, commanded_travel_counts=0)

    def alignment(self, arm, calibration, profile):
        if (profile != RECALIBRATED_FOLLOWER_PROFILE or arm.get("raw") != list(self.raw)
                or arm.get("retained_goal_raw") != list(self.retained)):
            return None
        rest = natural_rest_observation(arm, profile)
        if not rest or rest["reference"] != "operator_rest":
            return None
        delta = rest["measured_minus_reference_counts"]
        # Only the unloaded jaw changed by one count across the supervised
        # power cycle. Pin that exact new reading throughout this trial.
        if any(delta[:5]) or abs(delta[5]) > 1:
            return None
        if any(not calibration[j]["range_min"] <= n <= calibration[j]["range_max"]
               for j, n in zip(ROBOT_JOINTS, self.raw, strict=True)):
            return None
        if units_to_raw(calibration, raw_to_units(calibration, self.raw)) != list(self.raw):
            return None
        # After power cycling, all six volatile goal words were zero. Never
        # normalize that bank into a command or accept a partial reset.
        if any(self.retained) and self.retained != self.raw:
            return measured_park_alignment(arm, calibration)
        return ParkAlignment(self.raw, self.retained)

    def check_start(self, start, calibration):
        samples = start["samples"]
        if (len(samples) != 2 or samples[0]["arm"] != samples[1]["arm"]
                or start["raw"] != list(self.raw) or start["retained"] != list(self.retained)
                or not self.alignment(samples[0]["arm"], calibration, start["profile_sha256"])):
            raise PhysicalGatewayError("Fresh wake readings differ from the reviewed rest.")
        per_joint_currents: list[list[int]] = [[] for _ in ROBOT_JOINTS]
        for sample in samples:
            if len(sample["diagnostics"]) != 6:
                raise PhysicalGatewayError("Missing wake diagnostics.")
            for idx, (joint, row) in enumerate(zip(ROBOT_JOINTS, sample["diagnostics"], strict=True)):
                feedback = row["feedback"]
                if row["joint"] != joint or len(feedback) != 15:
                    raise PhysicalGatewayError(f"{joint} has malformed wake diagnostics.")
                if any(feedback[2:6] + feedback[8:11]):
                    raise PhysicalGatewayError(f"{joint} reported non-idle speed, load, or motion before wake.")
                current = feedback[13] | (feedback[14] << 8)
                per_joint_currents[idx].append(current)
        total_nonzero = 0
        for joint, currents in zip(ROBOT_JOINTS, per_joint_currents, strict=True):
            c0, c1 = currents
            if c0 > IDLE_CURRENT_ADC_NOISE_MAX_RAW or c1 > IDLE_CURRENT_ADC_NOISE_MAX_RAW or (c0 and c1):
                raise PhysicalGatewayError(
                    f"{joint} needs fresh idle current feedback before wake (raw {c0}, {c1})."
                )
            if c0 or c1:
                total_nonzero += 1
        if total_nonzero > 2:
            raise PhysicalGatewayError(
                f"Elevated idle current noise across {total_nonzero} servos before wake."
            )

    def check_idle(self, guard, calibration, evidence):
        """Once per hold under exclusive ownership. Keep the failed window in the receipt."""
        guard()
        port, profile = follower_endpoint()
        if profile != RECALIBRATED_FOLLOWER_PROFILE:
            raise PhysicalGatewayError("Unexpected wake profile.")

        def inspect(*args, **kwargs):
            inventory = inspect_isolated_servo_read_only(*args, **kwargs, trace_rest=True)
            evidence["trace"] = inventory["rest_trace"]
            return inventory

        evidence["port"] = port
        arm = evidence["arm"] = read_follower_passive(port, inspect=inspect)
        guard()
        trace = evidence["trace"]
        rows = trace["samples"]
        events = trace.get("current_events") or []
        anomaly = idle_current_anomaly(events)
        if anomaly is not None:
            names = ("base", "shoulder", "elbow", "wrist flex", "wrist roll", "gripper")
            details = ", ".join(f'{names[e["id"]-1]} (raw {e["raw"]}, sample {e["sweep"]})'
                                for e in events[:6])
            if len(events) > 6:
                details += f" and {len(events) - 6} more"
            raise PhysicalGatewayError(f"Current detected with torque off on {details} ({anomaly}).")
        if (trace["issue"] is not None
                or trace["expected_samples"] != RELEASE_SAMPLES or len(rows) != RELEASE_SAMPLES
                or not self.alignment(arm, calibration, profile)
                or not rows[-1]["end"] - rows[0]["start"] >= (RELEASE_SAMPLES - 1) * INTERVAL_S
                or any(not 0 < r["end"] - r["start"] <= MAX_GAP_S for r in rows)
                or any(not 0 < b["start"] - a["start"] <= MAX_GAP_S or b["start"] < a["end"]
                       for a, b in zip(rows, rows[1:]))
                or any(len(row["reads"]) != 12 for row in rows)):
            raise PhysicalGatewayError(trace["issue"] or "Incomplete or changed torque-off window.")

    def observe(self, gateway, route, pose, calibration, guard, sleep, releasing, *, trial=None, executor=None):
        """Release immediately after settle unless a reviewed jaw trial is installed."""
        jaw = calibration["gripper"]
        if gateway.compensate_gravity_lag or gateway.gravity_lag_compensator is not None:
            raise PhysicalGatewayError("No compensation permitted during stationary wake.")
        guard()
        gateway.command_guard = guard
        result = dict(registration=None, release={}, status="failed", errors=[],
                      all_off_verified=False, physical_park_verified=False)
        try:
            try:
                registration = result["registration"] = gateway.arm_digital_leader(
                    route=route, check_alive=guard, expected_start_raw=self.raw, expected_start_units=pose,
                    preview_retained_raw=self.retained, sync_stale_goals_to_measured=True,
                    body_travel_limit_degrees=0.5 * 360 / 4095,
                    gripper_travel_limit=0.5 * 100 / (jaw["range_max"] - jaw["range_min"]),
                )
                guard()
                rows = registration["loaded_settle"]
                if (registration["digital_leader_seed_raw"] != list(self.raw)
                        or registration["retained_goal_raw_before"] != list(self.retained)
                        or (self.raw != self.retained and registration["goal_synchronized_to_measured"] is not True)
                        or len(rows) != DIGITAL_STARTUP_SETTLE_SAMPLES
                        or any(r["raw"] != list(self.raw) or r["torque"] != [1]*6 for r in rows)):
                    raise PhysicalGatewayError("Stationary wake did not hold the measured encoders.")
                if trial is not None and trial.jaw_step is not None:
                    from .bench_jaw import run_jaw_step
                    run_jaw_step(trial, executor, gateway, route, calibration, guard, result)
                    guard()
            finally:
                # Never wait for a UI lock before shutting down. The gateway
                # owns shutdown itself if it failed during activation.
                if gateway.connected:
                    result["release"]["trace"] = gateway.release_with_trace()
            releasing()
            trace = result["release"].get("trace")
            settling = result["release"]["settling"] = park_settling(trace)
            issue = release_issue(trace) or settling["issue"]
            if issue:
                raise PhysicalGatewayError(issue)
            if trace["before"]["raw"] != list(self.raw) or trace["retained_goal_raw"] != list(self.raw):
                raise PhysicalGatewayError("Pre-release position or goal changed during wake.")
            # With outputs off and the original connection closed, retain
            # exclusive ownership for a delayed independent inspection.
            sleep(2.0)
            after = result["delayed_read"] = read_follower_passive(gateway.identity.follower_port)
            if trial is not None and trial.jaw_step is not None and (
                    result.get("jaw_returned") is not True or after["raw"] != list(self.raw)
                    or after["retained_goal_raw"] != list(self.raw)):
                raise PhysicalGatewayError("Jaw did not return to the measured rest after release.")
            result["release"]["offsets"] = release_offsets(trace, after)
            result["post_wake_startup"] = startup_assessment(after)
            issue = release_issue(trace, after)
            if (issue or after["raw"] != trace["after"][-1]["raw"]
                    or after["goal_feedback_raw"] != after["raw"]
                    or (natural_rest_observation(after, gateway.identity.follower_calibration_sha256)
                        or {}).get("reference") != "operator_rest"):
                raise PhysicalGatewayError(issue or "Delayed inspection disagrees with the settled pose.")
        except Exception as exc:
            if getattr(exc, "details", None):
                result["failure_details"] = exc.details
            result["errors"].append(str(exc))
            raise PhysicalGatewayError(str(exc), details=result) from exc
        result.update(status="completed", all_off_verified=True)
        return result
