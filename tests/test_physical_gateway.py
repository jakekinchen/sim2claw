from __future__ import annotations

import unittest
from typing import Any

import numpy as np

from sim2claw.physical_gateway import (
    BODY_EXCURSION_LIMIT_DEG,
    BUS_READ_RETRIES,
    CURRENT_TELEMETRY_HZ,
    GATEWAY_SCHEMA,
    GRIPPER_EXCURSION_LIMIT,
    MAX_CONSECUTIVE_STALL_SAMPLES,
    STALL_TIMEOUT_SECONDS,
    WRIST_ROLL_EXCURSION_LIMIT_DEG,
    GatewayIdentity,
    PhysicalGatewayError,
    SO101PhysicalGateway,
    _live_setup_command_anchor,
    bounded_relative_target,
    inspect_physical_gateway,
    synchronize_physical_gateway,
    slew_limited_target,
)
from sim2claw.scene import ROBOT_JOINTS


class FakeBus:
    def __init__(self) -> None:
        self.is_connected = False
        self.torque = False
        self.disable_calls = 0
        self.disable_num_retries: list[int] = []
        self.enable_num_retries: list[int] = []
        self.disconnect_calls = 0
        self.current_reads = 0
        self.fail_next_current_read = False

    def connect(self) -> None:
        self.is_connected = True

    def disable_torque(self, *, num_retry: int = 0) -> None:
        self.torque = False
        self.disable_calls += 1
        self.disable_num_retries.append(num_retry)

    def enable_torque(self, *, num_retry: int = 0) -> None:
        self.torque = True
        self.enable_num_retries.append(num_retry)

    def disconnect(self, _disable_torque: bool = True) -> None:
        self.torque = False
        self.is_connected = False
        self.disconnect_calls += 1

    def sync_read(
        self,
        register: str,
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> dict[str, float]:
        del normalize, num_retry
        if register == "Torque_Enable":
            return {joint: float(self.torque) for joint in ROBOT_JOINTS}
        if register == "Present_Current":
            self.current_reads += 1
            if self.fail_next_current_read:
                self.fail_next_current_read = False
                raise ConnectionError("diagnostic packet missed")
            return {joint: 0.0 for joint in ROBOT_JOINTS}
        if register == "Operating_Mode":
            return {joint: 0.0 for joint in ROBOT_JOINTS}
        raise KeyError(register)


def _action(values: np.ndarray) -> dict[str, float]:
    return {
        f"{joint}.pos": float(value)
        for joint, value in zip(ROBOT_JOINTS, values, strict=True)
    }


class FakeLeader:
    def __init__(self, values: np.ndarray, *, calibrated: bool = True) -> None:
        self.bus = FakeBus()
        self.values = values
        self.is_calibrated = calibrated
        self.failed_reads_remaining = 0
        self.configure_calls = 0

    def configure(self) -> None:
        self.configure_calls += 1
        self.bus.disable_torque()

    def get_action(self) -> dict[str, float]:
        if self.failed_reads_remaining:
            self.failed_reads_remaining -= 1
            raise ConnectionError("transient leader packet")
        return _action(self.values)


class FakeFollower:
    def __init__(self, values: np.ndarray, *, calibrated: bool = True) -> None:
        self.bus = FakeBus()
        self.values = values
        self.is_calibrated = calibrated
        self.frozen = False
        self.frozen_indices: set[int] = set()
        self.command_history: list[np.ndarray] = []
        self.failed_reads_remaining = 0
        self.configure_calls = 0

    def configure(self) -> None:
        self.configure_calls += 1
        self.bus.disable_torque()

    def get_observation(self) -> dict[str, float]:
        if self.failed_reads_remaining:
            self.failed_reads_remaining -= 1
            raise ConnectionError("transient follower packet")
        return _action(self.values)

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        requested = np.asarray(
            [action[f"{joint}.pos"] for joint in ROBOT_JOINTS],
            dtype=np.float64,
        )
        self.command_history.append(requested.copy())
        if self.bus.torque and not self.frozen:
            step = np.clip(requested - self.values, -2.0, 2.0)
            movable = self.values + step
            for index in self.frozen_indices:
                movable[index] = self.values[index]
            self.values = movable
        return _action(requested)


class PhysicalGatewayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.leader = FakeLeader(np.zeros(6, dtype=np.float64))
        self.follower = FakeFollower(np.asarray([5, 4, 3, 2, 1, 5], dtype=np.float64))
        self.identity = GatewayIdentity(
            leader_port="leader",
            follower_port="follower",
            leader_calibration_sha256="a" * 64,
            follower_calibration_sha256="b" * 64,
        )

    def factory(self, _identity: GatewayIdentity) -> tuple[Any, Any]:
        return self.leader, self.follower

    def test_stale_hold_goal_prevents_torque_activation(self) -> None:
        original_read = self.follower.bus.sync_read

        def read(register: str, **kwargs: Any) -> dict[str, float]:
            if register == "Goal_Position":
                return {joint: 0.0 for joint in ROBOT_JOINTS}
            return original_read(register, **kwargs)

        self.follower.bus.sync_read = read
        gateway = SO101PhysicalGateway(
            self.identity, device_factory=self.factory, configure_devices=False,
            verify_arm_goal_readback=True,
        )
        try:
            with self.assertRaisesRegex(PhysicalGatewayError, "Hold goal did not match"):
                gateway.open(enable_motion=True, paired_pose_confirmed=True)
            self.assertEqual(self.follower.bus.enable_num_retries, [])
        finally:
            gateway.close()

    def test_relative_target_preserves_follower_start_and_bounds_motion(self) -> None:
        leader = np.asarray([40, -20, 4, 3, 179, 40], dtype=np.float64)
        leader_start = np.asarray([0, 0, 0, 0, -179, 10], dtype=np.float64)
        follower_start = np.asarray([5, 4, 3, 2, 1, 20], dtype=np.float64)
        target, delta = bounded_relative_target(leader, leader_start, follower_start)
        self.assertTrue(np.all(np.abs(delta[:4]) <= BODY_EXCURSION_LIMIT_DEG))
        self.assertLessEqual(abs(delta[4]), WRIST_ROLL_EXCURSION_LIMIT_DEG)
        self.assertEqual(delta[4], -2.0)
        self.assertEqual(delta[5], min(30.0, GRIPPER_EXCURSION_LIMIT))
        np.testing.assert_allclose(target, follower_start + delta)

    def test_relative_target_respects_follower_calibrated_limits(self) -> None:
        target, delta = bounded_relative_target(
            np.asarray([100, 0, 0, 0, 0, 100], dtype=np.float64),
            np.zeros(6, dtype=np.float64),
            np.zeros(6, dtype=np.float64),
            lower_limits=np.asarray([-30, -40, -50, -60, -180, 0], dtype=np.float64),
            upper_limits=np.asarray([30, 40, 50, 60, 180, 100], dtype=np.float64),
        )
        self.assertEqual(target[0], 30.0)
        self.assertEqual(delta[0], 30.0)

    def test_slew_limiter_reaches_full_target_over_time(self) -> None:
        requested = np.asarray([60, 0, 0, 0, 0, 0], dtype=np.float64)
        command = np.zeros(6, dtype=np.float64)
        actual = np.zeros(6, dtype=np.float64)
        lower = np.asarray([-106] * 5 + [0], dtype=np.float64)
        upper = np.asarray([106] * 5 + [100], dtype=np.float64)
        for _ in range(20):
            command, _, _ = slew_limited_target(
                requested,
                command,
                actual,
                0.05,
                lower_limits=lower,
                upper_limits=upper,
            )
            actual = command.copy()
        self.assertEqual(command[0], 60.0)

    def test_slew_limiter_bounds_backlog_without_limiting_workspace(self) -> None:
        requested = np.asarray([60, -60, 0, 0, 0, 0], dtype=np.float64)
        command = np.zeros(6, dtype=np.float64)
        actual = np.zeros(6, dtype=np.float64)
        lower = np.asarray([-106] * 5 + [0], dtype=np.float64)
        upper = np.asarray([106] * 5 + [100], dtype=np.float64)
        for _ in range(100):
            command, _, tracking_limits = slew_limited_target(
                requested,
                command,
                actual,
                0.05,
                lower_limits=lower,
                upper_limits=upper,
            )
        self.assertEqual(command[0], tracking_limits[0])
        self.assertEqual(command[1], -tracking_limits[1])

    def test_setup_elbow_tracking_override_changes_only_elbow(self) -> None:
        requested = np.asarray([0, 0, 7, 0, 0, 0], dtype=np.float64)
        previous_command = requested.copy()
        actual = np.zeros(6, dtype=np.float64)
        lower = np.asarray([-106] * 5 + [0], dtype=np.float64)
        upper = np.asarray([106] * 5 + [100], dtype=np.float64)

        command, _, tracking_limits = slew_limited_target(
            requested,
            previous_command,
            actual,
            0.05,
            lower_limits=lower,
            upper_limits=upper,
            elbow_tracking_error_limit_degrees=7.0,
        )

        self.assertEqual(
            tracking_limits.tolist(),
            [6.0, 8.0, 7.0, 6.0, 8.0, 12.0],
        )
        self.assertEqual(command[2], 7.0)

    def test_live_setup_anchor_snap_is_elbow_only_and_bounded(self) -> None:
        lower = np.asarray([-100.0] * 6)
        upper = np.asarray([100.0] * 6)
        observed = np.zeros(6)
        observed[2] = 102.9

        command, snap = _live_setup_command_anchor(observed, lower, upper)

        self.assertEqual(command[2], 100.0)
        self.assertAlmostEqual(snap[2], -2.9)
        np.testing.assert_array_equal(snap[[0, 1, 3, 4, 5]], np.zeros(5))

        observed[2] = 103.1
        with self.assertRaisesRegex(PhysicalGatewayError, "3 degree elbow-only"):
            _live_setup_command_anchor(observed, lower, upper)
        observed[:] = 0.0
        observed[1] = 100.1
        with self.assertRaisesRegex(PhysicalGatewayError, "elbow-only"):
            _live_setup_command_anchor(observed, lower, upper)

    def test_open_sample_and_close_own_follower_torque(self) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        opened = gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.assertEqual(opened["schema_version"], GATEWAY_SCHEMA)
        self.assertTrue(opened["physical_follower_torque_enabled"])
        self.assertTrue(opened["paired_pose_registered_before_recording"])
        self.assertFalse(opened["start_alignment_motion_commanded"])
        self.assertTrue(self.follower.bus.torque)
        self.assertFalse(self.leader.bus.torque)
        self.assertEqual(
            self.follower.bus.enable_num_retries,
            [BUS_READ_RETRIES],
        )
        self.leader.values[:] = [20, 0, 0, 0, 0, 0]
        sample = gateway.sample(0.1)
        self.assertTrue(sample["safety_clamped"])
        self.assertEqual(sample["leader_relative_delta"][0], 20.0)
        self.assertEqual(sample["follower_command_degrees"][0], 11.0)
        gateway.close()
        self.assertFalse(self.follower.bus.torque)
        self.assertEqual(
            self.follower.bus.disable_num_retries[-1],
            BUS_READ_RETRIES,
        )
        self.assertFalse(self.follower.bus.is_connected)
        self.assertFalse(self.leader.bus.is_connected)

    def test_recorded_replay_can_validate_without_rewriting_configuration(self) -> None:
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            configure_devices=False,
        )
        opened = gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.assertFalse(opened["device_configuration_rewritten"])
        self.assertEqual(self.leader.configure_calls, 0)
        self.assertEqual(self.follower.configure_calls, 0)
        self.assertTrue(self.follower.bus.torque)
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_live_anchor_accepts_bounded_settle_and_rebases_exact_setup(self) -> None:
        self.leader.values[:] = self.follower.values
        sleeps = 0

        def settle(_seconds: float) -> None:
            nonlocal sleeps
            sleeps += 1
            if sleeps == 1:
                self.follower.values[2] -= 10.0
                self.leader.values[:] = self.follower.values

        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            configure_devices=False,
            sleep=settle,
        )
        try:
            opened = gateway.open_live_anchored_setup()
            self.assertEqual(opened["control_mode"], "live_anchored_setup_only")
            self.assertEqual(opened["settle_excursion_degrees"][2], -10.0)
            self.assertEqual(
                opened["settled_torque_on_anchor_degrees"][2],
                -7.0,
            )
            self.assertTrue(opened["passive_settle_observed"])
            np.testing.assert_array_equal(
                gateway.zero_displacement_arm_target,
                self.follower.values,
            )
            self.assertTrue(self.follower.bus.torque)
        finally:
            gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_twenty_degree_elbow_envelope_is_live_setup_only(self) -> None:
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            configure_devices=False,
        )
        try:
            gateway.open(enable_motion=True, paired_pose_confirmed=True)
            with self.assertRaisesRegex(
                PhysicalGatewayError,
                "restricted to exact live-anchored setup-only samples",
            ):
                gateway.sample(
                    0.1,
                    exact_requested_degrees=self.follower.values.copy(),
                    setup_elbow_tracking_error_limit_degrees=20.0,
                )
        finally:
            gateway.close()

        self.leader = FakeLeader(np.zeros(6, dtype=np.float64))
        self.follower = FakeFollower(
            np.asarray([5, 4, 3, 2, 1, 5], dtype=np.float64)
        )
        self.leader.values[:] = self.follower.values
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            configure_devices=False,
            sleep=lambda seconds: None,
        )
        try:
            gateway.open_live_anchored_setup()
            sample = gateway.sample(
                0.1,
                exact_requested_degrees=self.follower.values.copy(),
                setup_elbow_tracking_error_limit_degrees=20.0,
            )
            self.assertEqual(sample["tracking_error_limits"][2], 20.0)
            self.assertTrue(sample["precompiled_exact_action"])
        finally:
            gateway.close()

    def test_live_anchor_rejects_unstable_settle(self) -> None:
        self.leader.values[:] = self.follower.values

        def keep_moving(_seconds: float) -> None:
            self.follower.values[2] -= 2.0
            self.leader.values[:] = self.follower.values

        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            configure_devices=False,
            sleep=keep_moving,
        )
        try:
            with self.assertRaisesRegex(
                PhysicalGatewayError,
                "did not settle to a stable live torque-on anchor",
            ):
                gateway.open_live_anchored_setup()
        finally:
            gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_read_only_sample_reports_pose_without_commanding_motion(self) -> None:
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            configure_devices=False,
        )
        gateway.open(enable_motion=False)
        sample = gateway.sample_read_only()
        self.assertEqual(
            sample["schema_version"],
            "sim2claw.so101_read_only_telemetry.v1",
        )
        self.assertEqual(sample["follower_degrees"], [5, 4, 3, 2, 1, 5])
        self.assertFalse(sample["physical_follower_torque_enabled"])
        self.assertFalse(sample["physical_motion_commanded"])
        self.assertEqual(self.follower.command_history, [])
        self.assertFalse(self.follower.bus.torque)
        gateway.close()

    def test_rate_limited_motion_does_not_fail_while_follower_advances(self) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        for index in range(MAX_CONSECUTIVE_STALL_SAMPLES + 5):
            self.leader.values[0] = 10.0 if index % 2 == 0 else -10.0
            sample = gateway.sample(index / 20)
            self.assertTrue(sample["rate_limited"])
            self.assertFalse(sample["stalled"])
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_large_leader_motion_eventually_reaches_full_requested_pose(self) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.leader.values[1] = -60.0
        sample = None
        for index in range(1, 80):
            sample = gateway.sample(index / 20)
        assert sample is not None
        self.assertAlmostEqual(sample["follower_requested_degrees"][1], -56.0)
        self.assertAlmostEqual(sample["follower_command_degrees"][1], -56.0)
        self.assertAlmostEqual(sample["follower_actual_position_degrees"][1], -56.0)
        self.assertFalse(sample["rate_limited"])
        gateway.close()

    def test_runtime_current_is_decimated_and_one_miss_is_nonfatal(self) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        preflight_reads = self.follower.bus.current_reads
        self.follower.bus.fail_next_current_read = True
        first = gateway.sample(0.01)
        self.assertTrue(first["current_telemetry_stale"])
        for index in range(1, 10):
            gateway.sample(0.01 + index * 0.01)
        self.assertEqual(self.follower.bus.current_reads, preflight_reads + 1)
        recovered = gateway.sample(1.0 / CURRENT_TELEMETRY_HZ + 0.02)
        self.assertFalse(recovered["current_telemetry_stale"])
        self.assertEqual(recovered["current_telemetry_missed_samples"], 0)
        gateway.close()

    def test_sample_exposes_ordered_host_timestamps_without_claiming_actuator_ack(
        self,
    ) -> None:
        tick = [100.0]

        def clock() -> float:
            tick[0] += 0.001
            return tick[0]

        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            clock=clock,
        )
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        sample = gateway.sample(0.05)
        timestamps = sample["observability_timestamps"]
        ordered = [
            timestamps["sample_started_monotonic_seconds"],
            timestamps["leader_read_completed_monotonic_seconds"],
            timestamps["follower_command_call_started_monotonic_seconds"],
            timestamps["follower_command_call_completed_monotonic_seconds"],
            timestamps["follower_position_read_completed_monotonic_seconds"],
            timestamps["current_read_started_monotonic_seconds"],
            timestamps["current_read_completed_monotonic_seconds"],
            timestamps["sample_completed_monotonic_seconds"],
        ]
        self.assertEqual(ordered, sorted(ordered))
        self.assertTrue(sample["current_telemetry_refreshed_this_sample"])
        self.assertEqual(
            timestamps["clock_source"],
            "python_time_monotonic_same_host_process",
        )
        self.assertFalse(
            timestamps["actuator_application_or_ack_timestamp_available"]
        )
        self.assertFalse(timestamps["device_clock_synchronized"])

        cached = gateway.sample(0.06)
        self.assertFalse(cached["current_telemetry_refreshed_this_sample"])
        self.assertIsNone(
            cached["observability_timestamps"][
                "current_read_completed_monotonic_seconds"
            ]
        )
        gateway.close()

    def test_runtime_current_can_be_disabled_for_recorded_replay(self) -> None:
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            current_telemetry_hz=0.0,
        )
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        preflight_reads = self.follower.bus.current_reads
        sample = gateway.sample(0.05)
        self.assertEqual(self.follower.bus.current_reads, preflight_reads)
        self.assertEqual(sample["current_telemetry_hz"], 0.0)
        self.assertTrue(sample["current_telemetry_stale"])
        gateway.close()

    def test_one_transient_motion_packet_is_retried_but_repeated_failure_is_fatal(
        self,
    ) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.leader.values[0] = 10.0
        self.follower.failed_reads_remaining = 1
        recovered = gateway.sample(0.05)
        self.assertEqual(recovered["bus_read_retries_this_sample"], 1)
        self.assertEqual(recovered["bus_read_retries_total"], 1)
        self.follower.failed_reads_remaining = BUS_READ_RETRIES + 1
        with self.assertRaisesRegex(
            PhysicalGatewayError, "failed after 4 gateway attempts"
        ):
            gateway.sample(0.1)
        gateway.close()

    def test_startup_position_read_uses_bounded_retry_window(self) -> None:
        self.follower.failed_reads_remaining = BUS_READ_RETRIES
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        opened = gateway.open(enable_motion=False)
        self.assertEqual(opened["follower_start_degrees"], [5, 4, 3, 2, 1, 5])
        self.assertEqual(gateway.bus_read_retries_total, BUS_READ_RETRIES)
        self.assertFalse(self.follower.bus.torque)
        gateway.close()

    def test_repeated_stall_samples_fail_closed(self) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.follower.frozen = True
        self.leader.values[0] = 20.0
        with self.assertRaisesRegex(PhysicalGatewayError, "no measurable progress"):
            for index in range(1, MAX_CONSECUTIVE_STALL_SAMPLES + 5):
                gateway.sample(index / 20)
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_one_stalled_joint_is_not_hidden_by_another_advancing_joint(self) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.follower.frozen_indices.add(0)
        self.leader.values[:2] = 20.0
        with self.assertRaisesRegex(PhysicalGatewayError, "no measurable progress"):
            for index in range(1, MAX_CONSECUTIVE_STALL_SAMPLES + 5):
                gateway.sample(index / 20)
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_gripper_contact_hold_does_not_release_moving_arm(self) -> None:
        self.follower.values[5] = 10.0
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.follower.frozen_indices.add(5)
        self.leader.values[5] = -10.0
        sample: dict[str, Any] | None = None
        for index in range(1, MAX_CONSECUTIVE_STALL_SAMPLES + 20):
            self.leader.values[0] = min(20.0, index / 5)
            sample = gateway.sample(index / 20)
        assert sample is not None
        self.assertTrue(sample["gripper_contact_hold"])
        self.assertGreater(sample["gripper_contact_deflection"], 6.0)
        self.assertFalse(sample["stalled"])
        self.assertTrue(self.follower.bus.torque)
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_torque_off_inspection_never_arms_follower(self) -> None:
        report = inspect_physical_gateway(self.identity, device_factory=self.factory)
        self.assertTrue(report["passed"])
        self.assertFalse(report["physical_follower_torque_enabled"])
        self.assertTrue(report["paired_pose_registration_ready"])
        self.assertFalse(report["device_configuration_rewritten"])
        self.assertEqual(self.leader.configure_calls, 0)
        self.assertEqual(self.follower.configure_calls, 0)
        self.assertFalse(self.follower.bus.torque)

    def test_zero_displacement_hold_sends_fresh_follower_target_exactly(self) -> None:
        self.follower.values[:] = self.leader.values
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            sleep=lambda _seconds: None,
        )
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        fresh_target = gateway.zero_displacement_arm_target.copy()
        sample = gateway.sample(0.05, zero_displacement_hold=True)
        np.testing.assert_array_equal(
            sample["follower_requested_degrees"], fresh_target
        )
        np.testing.assert_array_equal(
            sample["follower_command_degrees"], fresh_target
        )
        self.assertTrue(sample["zero_displacement_hold"])
        self.assertFalse(sample["rate_limited"])
        self.assertFalse(sample["safety_clamped"])
        original_send = self.follower.send_action

        def mismatched_send(action: dict[str, float]) -> dict[str, float]:
            sent = original_send(action)
            sent[f"{ROBOT_JOINTS[0]}.pos"] += 0.01
            return sent

        self.follower.send_action = mismatched_send
        with self.assertRaisesRegex(PhysicalGatewayError, "exact hold target"):
            gateway.sample(0.05, zero_displacement_hold=True)
        gateway.close()

    def test_precompiled_target_is_sent_byte_identically(self) -> None:
        self.follower.values[:] = self.leader.values
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            sleep=lambda _seconds: None,
        )
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        target = gateway.zero_displacement_arm_target.copy()
        target[0] += 0.5

        sample = gateway.sample(0.05, exact_requested_degrees=target)

        np.testing.assert_array_equal(
            sample["follower_requested_degrees"], target
        )
        np.testing.assert_array_equal(sample["follower_command_degrees"], target)
        self.assertTrue(sample["precompiled_exact_action"])
        self.assertFalse(sample["rate_limited"])
        self.assertFalse(sample["safety_clamped"])
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_large_starting_mismatch_blocks_registration_before_torque(self) -> None:
        self.follower.values[1] = 90.0
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        with self.assertRaisesRegex(
            PhysicalGatewayError, "outside the calibration-offset"
        ) as raised:
            gateway.open(enable_motion=True, paired_pose_confirmed=True)
        self.assertEqual(
            raised.exception.details["stage"],
            "initial_paired_pose_registration",
        )
        self.assertEqual(len(raised.exception.details["leader_degrees"]), 6)
        self.assertEqual(len(raised.exception.details["follower_degrees"]), 6)
        self.assertFalse(self.follower.bus.torque)
        gateway.close()

    def test_paired_pose_registration_holds_follower_and_maps_relative_motion(
        self,
    ) -> None:
        self.leader.values[:] = [4, -3, 8, 2, 1, 5]
        self.follower.values[:] = [-4, -11, 0, -6, -7, 5]
        follower_before = self.follower.values.copy()
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        opened = gateway.open(enable_motion=True, paired_pose_confirmed=True)
        np.testing.assert_allclose(self.follower.values, follower_before)
        np.testing.assert_allclose(
            opened["leader_to_follower_zero_offset_degrees"],
            follower_before - self.leader.values,
        )
        self.leader.values[0] += 1.5
        sample = gateway.sample(0.1)
        self.assertAlmostEqual(sample["follower_requested_degrees"][0], -2.5)
        gateway.close()

    def test_calibration_mismatch_disconnects_torque_off(self) -> None:
        self.follower.is_calibrated = False
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        with self.assertRaisesRegex(PhysicalGatewayError, "Follower calibration"):
            gateway.open(enable_motion=True)
        self.assertFalse(self.follower.bus.torque)
        self.assertFalse(self.follower.bus.is_connected)

    def test_nearby_sync_ramps_follower_to_leader_and_finishes_torque_off(self) -> None:
        report = synchronize_physical_gateway(
            self.identity,
            device_factory=self.factory,
            sleep=lambda _seconds: None,
        )
        self.assertTrue(report["passed"])
        self.assertTrue(report["sync_completed_torque_off"])
        self.assertLessEqual(report["maximum_sync_residual_degrees"], 3.0)
        self.assertFalse(report["physical_follower_torque_enabled"])
        self.assertFalse(self.follower.bus.torque)
        self.assertEqual(self.leader.configure_calls, 0)
        self.assertEqual(self.follower.configure_calls, 0)

    def test_replay_origin_rebase_preserves_episode_relative_excursion(self) -> None:
        gateway = SO101PhysicalGateway(self.identity, device_factory=self.factory)
        gateway.open(enable_motion=True, paired_pose_confirmed=True)
        leader_origin = self.leader.values.copy()
        follower_origin = self.follower.values.copy()
        report = gateway.rebase_relative_origin(
            leader_origin=leader_origin,
            follower_origin=follower_origin,
        )
        self.assertEqual(
            report["control_mode"],
            "guarded_replay_episode_origin_rebase",
        )
        self.assertEqual(report["body_excursion_limit_degrees"], 90.0)
        self.leader.values[0] += 25.0
        sample = gateway.sample(0.5)
        self.assertAlmostEqual(
            sample["follower_requested_degrees"][0],
            follower_origin[0] + 25.0,
        )
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_continuous_sync_countdown_and_arm_retains_one_gateway_session(self) -> None:
        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            sleep=lambda _seconds: None,
        )
        report = gateway.synchronize_and_arm(countdown_seconds=3.0)
        self.assertTrue(report["server_owned_prestart_sequence"])
        self.assertTrue(report["single_gateway_session"])
        self.assertTrue(report["paired_pose_registered_before_recording"])
        self.assertEqual(len(report["countdown_checks"]), 3)
        self.assertTrue(report["physical_follower_torque_enabled"])
        self.assertTrue(self.follower.bus.torque)
        sample = gateway.sample(0.05)
        self.assertTrue(sample["physical_follower_torque_enabled"])
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_continuous_countdown_rejects_leader_motion_with_joint_diagnostics(
        self,
    ) -> None:
        def drift_during_countdown(seconds: float) -> None:
            if seconds == 1.0:
                self.leader.values[0] += 4.0

        gateway = SO101PhysicalGateway(
            self.identity,
            device_factory=self.factory,
            sleep=drift_during_countdown,
        )
        with self.assertRaisesRegex(
            PhysicalGatewayError, "Leader moved during the torque-held countdown"
        ) as raised:
            gateway.synchronize_and_arm(countdown_seconds=3.0)
        details = raised.exception.details
        self.assertEqual(details["stage"], "countdown_leader_motion")
        self.assertEqual(len(details["leader_degrees"]), 6)
        self.assertEqual(len(details["follower_degrees"]), 6)
        gateway.close()
        self.assertFalse(self.follower.bus.torque)

    def test_sync_hold_distinguishes_target_error_from_encoder_change(self) -> None:
        gateway = SO101PhysicalGateway(
            self.identity, device_factory=self.factory, sleep=lambda _seconds: None
        )
        measured = self.follower.values.copy()
        hold_target = measured.copy()
        hold_target[3] += 4.0
        # Simulate a projected hold goal and a stationary physical encoder.
        gateway.sync_hold_anchor = lambda _observation: hold_target.copy()
        try:
            with self.assertRaisesRegex(
                PhysicalGatewayError, r"wrist_flex target minus reading \+4.00°, encoder change \+0.00°"
            ) as raised:
                gateway.synchronize_to_leader()
            details = raised.exception.details
            np.testing.assert_allclose(details["follower_hold_start_degrees"], measured)
            np.testing.assert_allclose(details["follower_hold_target_degrees"], hold_target)
            np.testing.assert_allclose(details["follower_encoder_change_degrees"], np.zeros(6))
        finally:
            gateway.close()

    def test_sync_refuses_large_pose_mismatch_before_torque(self) -> None:
        self.follower.values[1] = STALL_TIMEOUT_SECONDS * 10
        with self.assertRaisesRegex(
            PhysicalGatewayError,
            r"roughly the same pose.*shoulder_lift delta 50\.0°.*leader 0\.0°.*follower 50\.0°",
        ) as raised:
            synchronize_physical_gateway(
                self.identity,
                device_factory=self.factory,
                sleep=lambda _seconds: None,
            )
        self.assertEqual(raised.exception.details["limiting_joint"], "shoulder_lift")
        self.assertFalse(self.follower.bus.torque)


if __name__ == "__main__":
    unittest.main()
