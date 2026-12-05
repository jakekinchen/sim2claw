from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from sim2claw.gravity_lag import default_gravity_lag_model
from sim2claw.overhead_video import OverheadVideoError
from sim2claw.physical_gateway import GatewayIdentity, PhysicalGatewayError
from sim2claw.physical_sim_replay import replay_physical_recording
from sim2claw.scene import CURRENT_TASK_LAYOUT_ID
from sim2claw.source_episode import (
    CONTRACT_PATH_V4,
    EPISODE_SCHEMA,
    RECEIPT_SCHEMA,
    SAMPLE_SCHEMA,
    load_source_episode,
    source_contract_sha256,
)
from sim2claw.teleop_recording import (
    PHYSICAL_SAMPLE_SCHEMA,
    PhysicalFollowerBackend,
    RecorderError,
    TeleopRecordingManager,
    ZeroDisplacementHoldBackend,
    _physical_excitation_gateway,
    discover_so101_devices,
    run_zero_displacement_hold_packet,
)


class FakeBackend:
    def __init__(self, request: dict[str, Any], _preflight: dict[str, Any]):
        self.request = request
        self.closed = False
        self.sample_index = 0

    def open(self) -> dict[str, Any]:
        return {
            "proof_class": "simulation_teleoperation_source_fixture",
            "leader_port": "fixture-leader",
            "follower": "fixture-simulator",
            "physical_follower_torque_enabled": False,
            "pose_inputs_available": True,
            "_initial_evaluator_privileged_state": {
                "available": True,
                "mj_state_spec": "mjSTATE_INTEGRATION",
                "integration_state_float64": [0.0],
            },
            "_live_simulation": {
                "schema_version": "sim2claw.mujoco_live_body_state.v1",
                "scene": {
                    "manifest_url": "/api/scene?layout=sparse_two_sided_pawns",
                    "manifest_revision_sha256": "fixture-revision",
                },
                "body_names": ["world", "left_base"],
                "frame_index": 0,
                "frame": {
                    "t": 0.0,
                    "phase": "teleoperation",
                    "p": [0.0] * 6,
                    "q": [1.0, 0.0, 0.0, 0.0] * 2,
                    "c": [],
                },
            },
        }

    def sample(self, elapsed_seconds: float) -> dict[str, Any]:
        self.sample_index += 1
        positions = [self.sample_index / 100.0] * 6
        return {
            "elapsed_seconds": elapsed_seconds,
            "leader_target_degrees": [0.0] * 6,
            "follower_command_rad": positions,
            "follower_actual_position_rad": positions,
            "follower_actual_velocity_rad_s": [0.0] * 6,
            "leader_follower_error_rad": [0.0] * 6,
            "selected_piece_pose_world": [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
            "continuous_target_pose_world": [0.1, 0.1, 0.1, 1.0, 0.0, 0.0, 0.0],
            "end_effector_pose_world": [0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0],
            "gripper_joint_position_rad": positions[-1],
            "contacts": [],
            "simulator_events": [],
            "pose_inputs_available": True,
            "available_motor_current": None,
            "physical_follower_torque_enabled": False,
            "_rgb_frames": {
                "top": np.zeros((8, 8, 3), dtype=np.uint8),
                "wrist": np.full((8, 8, 3), 127, dtype=np.uint8),
            },
            "_evaluator_privileged_state": {
                "available": True,
                "mj_state_spec": "mjSTATE_INTEGRATION",
                "integration_state_float64": [float(self.sample_index)],
            },
            "_live_simulation_frame": {
                "frame_index": self.sample_index,
                "frame": {
                    "t": elapsed_seconds,
                    "phase": "teleoperation",
                    "p": [0.0, 0.0, 0.0, self.sample_index / 100.0, 0.0, 0.0],
                    "q": [1.0, 0.0, 0.0, 0.0] * 2,
                    "c": [],
                },
            },
        }

    def close(self) -> None:
        self.closed = True


class FakePhysicalBackend(FakeBackend):
    def open(self) -> dict[str, Any]:
        return {
            "proof_class": "physical_teleoperation_source_unqualified",
            "leader_port": "fixture-leader",
            "follower": "fixture-physical",
            "physical_follower_torque_enabled": True,
            "pose_inputs_available": False,
        }

    def sample(self, elapsed_seconds: float) -> dict[str, Any]:
        self.sample_index += 1
        position = [float(self.sample_index) * 0.1] * 6
        return {
            "elapsed_seconds": elapsed_seconds,
            "leader_target_degrees": position,
            "leader_relative_delta": [0.0] * 6,
            "follower_requested_degrees": position,
            "follower_command_degrees": position,
            "follower_actual_position_degrees": position,
            "follower_actual_velocity_degrees_s": [0.0] * 6,
            "leader_follower_error_degrees": [0.0] * 6,
            "selected_piece_pose_world": None,
            "continuous_target_pose_world": None,
            "pose_inputs_available": False,
            "available_motor_current_raw": None,
            "physical_follower_torque_enabled": True,
            "safety_clamped": False,
            "rate_limited": False,
            "stalled": False,
            "stalled_joints": [],
            "consecutive_stall_samples_by_joint": {},
            "stall_duration_seconds_by_joint": {},
        }


class FakeVideoRecorder:
    def __init__(self, draft: Path):
        self.output_path = draft / "overhead_c922.mp4"
        self.log_path = draft / "overhead_c922.ffmpeg.log"
        self.started_monotonic: float | None = None
        self.finished = False
        self.finish_action_started: float | None = None
        self.finish_action_stopped: float | None = None
        self.finish_post_roll = 0.0

    def start(self) -> dict[str, Any]:
        self.started_monotonic = time.monotonic()
        self.output_path.write_bytes(b"fixture-c922-video")
        self.log_path.write_text("fixture camera log\n", encoding="utf-8")
        return {
            "schema_version": "sim2claw.overhead_diagnostic_video.v1",
            "status": "recording",
            "camera_name": "C922 Pro Stream Webcam",
            "configured_width": 640,
            "configured_height": 480,
            "configured_fps": 30,
            "diagnostic_only": True,
            "is_training_data": False,
        }

    def ensure_running(self) -> None:
        return

    def finish(
        self,
        *,
        action_started_monotonic: float | None,
        action_stopped_monotonic: float | None,
        post_roll_seconds: float,
    ) -> dict[str, Any]:
        self.finished = True
        self.finish_action_started = action_started_monotonic
        self.finish_action_stopped = action_stopped_monotonic
        self.finish_post_roll = post_roll_seconds
        assert self.started_monotonic is not None
        return {
            "schema_version": "sim2claw.overhead_diagnostic_video.v1",
            "status": "completed",
            "camera_name": "C922 Pro Stream Webcam",
            "configured_width": 640,
            "configured_height": 480,
            "configured_fps": 30,
            "video_path": "overhead_c922.mp4",
            "ffmpeg_log_path": "overhead_c922.ffmpeg.log",
            "action_start_video_offset_seconds": (
                action_started_monotonic - self.started_monotonic
                if action_started_monotonic is not None
                else None
            ),
            "action_stop_video_offset_seconds": (
                action_stopped_monotonic - self.started_monotonic
                if action_stopped_monotonic is not None
                else None
            ),
            "post_roll_seconds_configured": post_roll_seconds,
            "post_roll_seconds_observed": post_roll_seconds,
            "diagnostic_only": True,
            "is_training_data": False,
        }


class FakeWristVideoRecorder(FakeVideoRecorder):
    def __init__(self, draft: Path):
        super().__init__(draft)
        self.output_path = draft / "wrist_d405.mkv"
        self.browser_output_path = draft / "wrist_d405.browser.mp4"
        self.log_path = draft / "wrist_d405.ffmpeg.log"

    def start(self) -> dict[str, Any]:
        self.started_monotonic = time.monotonic()
        self.output_path.write_bytes(b"fixture-d405-source")
        self.browser_output_path.write_bytes(b"fixture-d405-browser")
        self.log_path.write_text("fixture wrist log\n", encoding="utf-8")
        return {
            "schema_version": "sim2claw.wrist_diagnostic_video.v1",
            "status": "recording",
            "camera_name": "Intel(R) RealSense(TM) Depth Camera 405  Depth",
            "configured_width": 424,
            "configured_height": 240,
            "configured_fps": 5,
            "diagnostic_only": True,
            "metric_depth": False,
            "is_training_data": False,
        }

    def finish(self, **kwargs: Any) -> dict[str, Any]:
        report = super().finish(**kwargs)
        return {
            **report,
            "schema_version": "sim2claw.wrist_diagnostic_video.v1",
            "camera_name": "Intel(R) RealSense(TM) Depth Camera 405  Depth",
            "configured_width": 424,
            "configured_height": 240,
            "configured_fps": 5,
            "video_path": "wrist_d405.mkv",
            "browser_video_path": "wrist_d405.browser.mp4",
            "ffmpeg_log_path": "wrist_d405.ffmpeg.log",
            "metric_depth": False,
        }


class FakeDualVideoRecorder:
    def __init__(self, draft: Path, events: list[str] | None = None):
        self.draft = draft
        self.events = events if events is not None else []
        self.started_monotonic: float | None = None
        self.finished = False

    def start(self) -> dict[str, Any]:
        self.events.append("common_start")
        self.started_monotonic = time.monotonic()
        native = self.draft / "native_dual_camera"
        native.mkdir()
        (native / "overhead_c922.native.mov").write_bytes(b"native-c922")
        (native / "wrist_d405.native.mov").write_bytes(b"native-d405")
        (self.draft / "overhead_c922.mp4").write_bytes(b"browser-c922")
        (self.draft / "wrist_d405.browser.mp4").write_bytes(b"browser-d405")
        (native / "camera_callback_timestamps.jsonl").write_text(
            '{"role":"c922"}\n{"role":"d405"}\n',
            encoding="utf-8",
        )
        return {
            "schema_version": "sim2claw.native_dual_camera_capture.v1",
            "status": "recording",
            "capture_mechanism": "one_native_avcapture_session",
            "session_count": 1,
            "independent_camera_sessions": 0,
            "overhead": {
                "schema_version": "sim2claw.overhead_diagnostic_video.v1",
                "status": "recording",
                "camera_name": "C922 Pro Stream Webcam",
                "video_path": "native_dual_camera/overhead_c922.native.mov",
                "browser_video_path": "overhead_c922.mp4",
            },
            "wrist": {
                "schema_version": "sim2claw.wrist_diagnostic_video.v1",
                "status": "recording",
                "camera_name": "Intel(R) RealSense(TM) Depth Camera 405  Depth",
                "video_path": "native_dual_camera/wrist_d405.native.mov",
                "browser_video_path": "wrist_d405.browser.mp4",
                "metric_depth": False,
            },
        }

    def ensure_running(self) -> None:
        return

    def finish(self, **_kwargs: Any) -> dict[str, Any]:
        self.events.append("common_finish")
        self.finished = True
        common = {
            "schema_version": "sim2claw.native_dual_camera_capture.v1",
            "capture_mechanism": "one_native_avcapture_session",
            "session_count": 1,
            "independent_camera_sessions": 0,
            "callback_timestamp_path": (
                "native_dual_camera/camera_callback_timestamps.jsonl"
            ),
        }
        base = {
            "status": "completed",
            "capture_mechanism": "one_native_avcapture_session",
            "callback_frame_count": 10,
            "container_frame_count": 10,
            "browser_frame_count": 10,
            "apple_drop_callback_count": 0,
            "writer_backpressure_count": 0,
            "callback_timestamp_path": common["callback_timestamp_path"],
            "diagnostic_only": True,
            "is_training_data": False,
        }
        return {
            "overhead": {
                **base,
                "schema_version": "sim2claw.overhead_diagnostic_video.v1",
                "camera_name": "C922 Pro Stream Webcam",
                "video_path": "native_dual_camera/overhead_c922.native.mov",
                "browser_video_path": "overhead_c922.mp4",
            },
            "wrist": {
                **base,
                "schema_version": "sim2claw.wrist_diagnostic_video.v1",
                "camera_name": "Intel(R) RealSense(TM) Depth Camera 405  Depth",
                "video_path": "native_dual_camera/wrist_d405.native.mov",
                "browser_video_path": "wrist_d405.browser.mp4",
                "metric_depth": False,
            },
            "common_session": common,
        }


class TeleopRecordingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        temporary_root = Path(self.temporary.name)
        self.repo_root = temporary_root / "repo"
        self.dev_root = temporary_root / "dev"
        self.calibration_root = temporary_root / "calibration"
        self.repo_root.mkdir()
        self.dev_root.mkdir()
        (self.dev_root / "cu.usbmodem5B3D0448141").touch()
        (self.dev_root / "cu.usbmodem5B3D0406411").touch()
        (self.dev_root / "cu.usbmodemSN234567892").touch()
        leader_calibration = (
            self.calibration_root
            / "teleoperators"
            / "so_leader"
            / "so101_leader.json"
        )
        follower_calibration = (
            self.calibration_root
            / "robots"
            / "so_follower"
            / "so101_follower.json"
        )
        leader_calibration.parent.mkdir(parents=True)
        follower_calibration.parent.mkdir(parents=True)
        leader_calibration.write_text("{}\n", encoding="utf-8")
        follower_calibration.write_text("{}\n", encoding="utf-8")
        self.backends: list[FakeBackend] = []
        self.videos: list[FakeVideoRecorder] = []

        def factory(request: dict[str, Any], preflight: dict[str, Any]) -> FakeBackend:
            backend = FakeBackend(request, preflight)
            self.backends.append(backend)
            return backend

        def video_factory(draft: Path) -> FakeVideoRecorder:
            video = FakeVideoRecorder(draft)
            self.videos.append(video)
            return video

        self.manager = TeleopRecordingManager(
            repo_root=self.repo_root,
            backend_factory=factory,
            video_recorder_factory=video_factory,
            dev_root=self.dev_root,
            calibration_root=self.calibration_root,
        )

    def tearDown(self) -> None:
        self.manager.shutdown()
        self.temporary.cleanup()

    def test_discovery_assigns_expected_buses_and_ignores_billboard(self) -> None:
        devices = discover_so101_devices(self.dev_root)
        self.assertTrue(devices["leader"]["connected"])
        self.assertTrue(devices["follower"]["connected"])
        self.assertEqual(devices["leader"]["port"], str(self.dev_root / "cu.usbmodem5B3D0406411"))
        self.assertEqual(devices["follower"]["port"], str(self.dev_root / "cu.usbmodem5B3D0448141"))
        self.assertEqual(len(devices["ignored_billboard_ports"]), 1)
        self.assertEqual(devices["unknown_serial_ports"], [])

    def test_sim_record_stop_and_label_writes_raw_source_receipt(self) -> None:
        started = self.manager.start(
            {
                "mode": "simulation_follower",
                "source_square": "b1",
                "target_square": "b2",
                "sample_hz": 20,
            }
        )
        self.assertEqual(started["status"], "recording")
        deadline = time.monotonic() + 2
        while self.manager.snapshot()["sample_count"] < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        stopped = self.manager.stop()
        self.assertEqual(stopped["status"], "awaiting_label")
        self.assertGreaterEqual(stopped["sample_count"], 2)
        saved = self.manager.finalize(
            {
                "label": "Pawn A2 to C3 clean lift",
                "skill": "grasp_lift",
                "outcome": "success",
                "notes": "Fixture only.",
            }
        )
        self.assertEqual(saved["status"], "saved")
        destination = self.repo_root / saved["saved_path"]
        rows = [
            json.loads(line)
            for line in (destination / "samples.jsonl").read_text().splitlines()
        ]
        receipt = json.loads((destination / "recording_receipt.json").read_text())
        loaded_receipt, loaded_rows = load_source_episode(destination)
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual(loaded_receipt["recording_id"], receipt["recording_id"])
        self.assertEqual(len(loaded_rows), len(rows))
        self.assertEqual(rows[0]["schema_version"], SAMPLE_SCHEMA)
        self.assertTrue(rows[0]["rgb"]["top"]["available"])
        self.assertTrue(rows[0]["rgb"]["wrist"]["available"])
        self.assertEqual(
            rows[0]["action"]["joint_target_rad"],
            rows[0]["follower_command_rad"],
        )
        self.assertNotIn("integration_state_float64", rows[0])
        self.assertEqual(receipt["schema_version"], RECEIPT_SCHEMA)
        self.assertEqual(receipt["source_episode_schema"], EPISODE_SCHEMA)
        self.assertEqual(
            receipt["source_contract_sha256"],
            source_contract_sha256(CONTRACT_PATH_V4),
        )
        self.assertEqual(receipt["outcome_label"], "success")
        self.assertEqual(
            receipt["training_admission"],
            "pending_deterministic_replay_and_separate_evaluator",
        )
        self.assertFalse(receipt["is_training_data"])
        self.assertFalse(receipt["held_out_membership"])
        self.assertEqual(receipt["piece_id"], "brown_pawn_b1")
        self.assertEqual(receipt["piece_color"], "brown")
        self.assertEqual(receipt["source_square"], "b1")
        self.assertEqual(receipt["destination_square"], "b2")
        self.assertEqual(receipt["initial_layout_id"], CURRENT_TASK_LAYOUT_ID)
        self.assertEqual(receipt["scene_id"], "operator_updated_chess_workcell_v3")
        self.assertEqual(receipt["board_pose_id"], "board_robotward_100mm_20260718_v3")
        self.assertEqual(
            receipt["workcell_registration"],
            {
                "workspace_pose_id": (
                    "workspace_board_fiducial_robotward_100mm_20260718_v3"
                ),
                "board_scene_id": "operator_updated_chess_workcell_v3",
                "board_pose_id": "board_robotward_100mm_20260718_v3",
                "board_center_in_table_frame_xy_m": [0.04, -0.065],
                "robotward_displacement_from_previous_pose_m": 0.1,
                "robotward_axis_in_table_frame": "+y",
                "fiducial_pose_id": "fiducial_robotward_100mm_20260718_v2",
                "fiducial_center_in_table_frame_xy_m": [0.02, 0.18],
                "fiducial_robotward_displacement_from_previous_pose_m": 0.1,
                "fiducial_robotward_axis_in_table_frame": "+y",
            },
        )
        self.assertIn("overhead_video_time_seconds", rows[0])
        self.assertEqual(
            receipt["overhead_video"]["camera_name"],
            "C922 Pro Stream Webcam",
        )
        self.assertTrue(receipt["overhead_video"]["diagnostic_only"])
        self.assertFalse(receipt["overhead_video"]["is_training_data"])
        self.assertTrue((destination / "overhead_c922.mp4").is_file())
        self.assertTrue((destination / "overhead_video.json").is_file())
        self.assertTrue((destination / "rgb" / "top" / "000000.png").is_file())
        self.assertTrue((destination / "rgb" / "wrist" / "000000.png").is_file())
        self.assertTrue((destination / "evaluator_privileged_state.jsonl").is_file())
        self.assertTrue(
            (destination / "initial_evaluator_privileged_state.json").is_file()
        )
        self.assertTrue(self.videos[0].finished)
        self.assertTrue(self.backends[0].closed)

    def test_sim_record_publishes_live_mujoco_state_outside_sample_rows(self) -> None:
        self.manager.start(
            {
                "mode": "simulation_follower",
                "source_square": "d1",
                "target_square": "d2",
                "sample_hz": 20,
            }
        )
        deadline = time.monotonic() + 2
        live = self.manager.live_simulation_snapshot()
        while live["frame_index"] in {None, 0} and time.monotonic() < deadline:
            time.sleep(0.02)
            live = self.manager.live_simulation_snapshot()
        self.assertTrue(live["active"])
        self.assertEqual(live["mode"], "simulation_follower")
        self.assertEqual(live["body_names"], ["world", "left_base"])
        self.assertEqual(
            live["authority"]["pose_source"],
            "mujoco.MjData.xpos+xquat",
        )
        stopped = self.manager.stop()
        self.assertEqual(stopped["status"], "awaiting_label")
        self.assertFalse(self.manager.live_simulation_snapshot()["active"])
        draft = self.repo_root / str(stopped["draft_path"])
        rows = [json.loads(line) for line in (draft / "samples.jsonl").read_text().splitlines()]
        self.assertGreaterEqual(len(rows), 1)
        self.assertNotIn("_live_simulation_frame", rows[0])

    def test_physical_record_uses_command_trace_schema_without_fake_rgb(self) -> None:
        self.manager.shutdown()
        self.manager = TeleopRecordingManager(
            repo_root=self.repo_root,
            backend_factory=lambda request, preflight: FakePhysicalBackend(
                request, preflight
            ),
            video_recorder_factory=lambda draft: FakeVideoRecorder(draft),
            wrist_video_recorder_factory=lambda draft: FakeWristVideoRecorder(
                draft
            ),
            dev_root=self.dev_root,
            calibration_root=self.calibration_root,
        )
        started = self.manager.start(
            {
                "mode": "physical_follower",
                "source_square": "a1",
                "target_square": "h2",
                "sample_hz": 20,
                "physical_safety_acknowledged": True,
                "server_owned_prestart_sequence": True,
            }
        )
        self.assertEqual(started["status"], "recording")
        deadline = time.monotonic() + 2
        while self.manager.snapshot()["sample_count"] < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        stopped = self.manager.stop()
        self.assertEqual(stopped["status"], "awaiting_label")
        saved = self.manager.finalize(
            {
                "label": "Physical brown pawn trace",
                "skill": "full_episode",
                "outcome": "unreviewed",
            }
        )
        destination = self.repo_root / saved["saved_path"]
        rows = [
            json.loads(line)
            for line in (destination / "samples.jsonl").read_text().splitlines()
        ]
        receipt = json.loads((destination / "recording_receipt.json").read_text())
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual(rows[0]["schema_version"], PHYSICAL_SAMPLE_SCHEMA)
        self.assertNotIn("rgb", rows[0])
        self.assertEqual(
            rows[0]["visual_observation"]["kind"],
            "dual_diagnostic_video",
        )
        self.assertEqual(
            rows[0]["visual_observation"]["streams"],
            {
                "overhead_workspace": "overhead_c922.mp4",
                "wrist_gripper_upward": "wrist_d405.mkv",
            },
        )
        self.assertIn("wrist_video_time_seconds", rows[0])
        self.assertEqual(receipt["source_sample_schema"], PHYSICAL_SAMPLE_SCHEMA)
        self.assertIsNone(receipt["rgb_streams"])
        self.assertEqual(
            receipt["wrist_video"]["camera_name"],
            "Intel(R) RealSense(TM) Depth Camera 405  Depth",
        )
        self.assertFalse(receipt["wrist_video"]["metric_depth"])
        self.assertTrue(
            receipt["diagnostic_video_streams"]["wrist_gripper_upward"][
                "available"
            ]
        )
        self.assertTrue(receipt["physical_motion_recorded"])
        self.assertEqual(receipt["source_square"], "a1")
        self.assertEqual(receipt["destination_square"], "h2")
        self.assertTrue((destination / "overhead_c922.mp4").is_file())
        self.assertTrue((destination / "wrist_d405.mkv").is_file())
        self.assertTrue((destination / "wrist_d405.browser.mp4").is_file())
        self.assertTrue((destination / "wrist_video.json").is_file())
        replay = replay_physical_recording(destination)
        self.assertEqual(replay["sample_count"], len(rows))
        self.assertFalse(replay["task_success_verified"])

    def test_physical_dual_camera_lifecycle_is_nested_d405_then_c922(
        self,
    ) -> None:
        events: list[str] = []

        class OrderedOverhead(FakeVideoRecorder):
            def start(self) -> dict[str, Any]:
                events.append("c922_start")
                return super().start()

            def finish(self, **kwargs: Any) -> dict[str, Any]:
                events.append("c922_finish")
                return super().finish(**kwargs)

        class OrderedWrist(FakeWristVideoRecorder):
            def start(self) -> dict[str, Any]:
                events.append("d405_start")
                return super().start()

            def finish(self, **kwargs: Any) -> dict[str, Any]:
                events.append("d405_finish")
                return super().finish(**kwargs)

        self.manager.shutdown()
        self.manager = TeleopRecordingManager(
            repo_root=self.repo_root,
            backend_factory=lambda request, preflight: FakePhysicalBackend(
                request, preflight
            ),
            video_recorder_factory=lambda draft: OrderedOverhead(draft),
            wrist_video_recorder_factory=lambda draft: OrderedWrist(draft),
            dev_root=self.dev_root,
            calibration_root=self.calibration_root,
        )
        self.manager.start(
            {
                "mode": "physical_follower",
                "source_square": "a1",
                "target_square": "h2",
                "sample_hz": 20,
                "physical_safety_acknowledged": True,
                "server_owned_prestart_sequence": True,
            }
        )
        self.manager.stop()

        self.assertEqual(
            events,
            ["d405_start", "c922_start", "c922_finish", "d405_finish"],
        )
        self.manager.discard()

    def test_physical_production_path_uses_one_native_common_session(self) -> None:
        events: list[str] = []
        common_recorders: list[FakeDualVideoRecorder] = []

        def dual_factory(draft: Path) -> FakeDualVideoRecorder:
            recorder = FakeDualVideoRecorder(draft, events)
            common_recorders.append(recorder)
            return recorder

        self.manager.shutdown()
        self.manager = TeleopRecordingManager(
            repo_root=self.repo_root,
            backend_factory=lambda request, preflight: FakePhysicalBackend(
                request, preflight
            ),
            video_recorder_factory=lambda draft: FakeVideoRecorder(draft),
            wrist_video_recorder_factory=lambda draft: FakeWristVideoRecorder(
                draft
            ),
            dual_video_recorder_factory=dual_factory,
            dev_root=self.dev_root,
            calibration_root=self.calibration_root,
        )
        self.manager.start(
            {
                "mode": "physical_follower",
                "source_square": "a1",
                "target_square": "h2",
                "sample_hz": 20,
                "physical_safety_acknowledged": True,
                "server_owned_prestart_sequence": True,
            }
        )
        deadline = time.monotonic() + 2
        while self.manager.snapshot()["sample_count"] < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        stopped = self.manager.stop()
        self.assertEqual(stopped["status"], "awaiting_label")
        self.assertEqual(events, ["common_start", "common_finish"])
        self.assertTrue(common_recorders[0].finished)
        saved = self.manager.finalize(
            {
                "label": "Native dual camera fixture",
                "skill": "full_episode",
                "outcome": "unreviewed",
            }
        )
        destination = self.repo_root / saved["saved_path"]
        receipt = json.loads((destination / "recording_receipt.json").read_text())
        rows = [
            json.loads(line)
            for line in (destination / "samples.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            rows[0]["visual_observation"]["streams"],
            {
                "overhead_workspace": (
                    "native_dual_camera/overhead_c922.native.mov"
                ),
                "wrist_gripper_upward": (
                    "native_dual_camera/wrist_d405.native.mov"
                ),
            },
        )
        self.assertEqual(
            receipt["native_common_camera_session"]["session_count"], 1
        )
        self.assertEqual(receipt["overhead_video"]["callback_frame_count"], 10)
        self.assertEqual(receipt["wrist_video"]["callback_frame_count"], 10)
        self.assertTrue(
            (destination / "native_dual_camera/overhead_c922.native.mov").is_file()
        )
        self.assertTrue(
            (destination / "native_dual_camera/wrist_d405.native.mov").is_file()
        )
        self.assertTrue((destination / "overhead_c922.mp4").is_file())
        self.assertTrue((destination / "wrist_d405.browser.mp4").is_file())

    def test_wrist_is_finalized_when_c922_start_fails(self) -> None:
        events: list[str] = []
        wrists: list[FakeWristVideoRecorder] = []

        class FailingOverhead(FakeVideoRecorder):
            def start(self) -> dict[str, Any]:
                events.append("c922_start")
                raise OverheadVideoError("fixture C922 open failure")

            def finish(self, **kwargs: Any) -> dict[str, Any]:
                events.append("c922_finish")
                raise OverheadVideoError("fixture C922 never started")

        class OrderedWrist(FakeWristVideoRecorder):
            def start(self) -> dict[str, Any]:
                events.append("d405_start")
                return super().start()

            def finish(self, **kwargs: Any) -> dict[str, Any]:
                events.append("d405_finish")
                return super().finish(**kwargs)

        def wrist_factory(draft: Path) -> OrderedWrist:
            recorder = OrderedWrist(draft)
            wrists.append(recorder)
            return recorder

        self.manager.shutdown()
        self.manager = TeleopRecordingManager(
            repo_root=self.repo_root,
            backend_factory=lambda request, preflight: FakePhysicalBackend(
                request, preflight
            ),
            video_recorder_factory=lambda draft: FailingOverhead(draft),
            wrist_video_recorder_factory=wrist_factory,
            dev_root=self.dev_root,
            calibration_root=self.calibration_root,
        )
        with self.assertRaisesRegex(RecorderError, "fixture C922 open failure"):
            self.manager.start(
                {
                    "mode": "physical_follower",
                    "source_square": "a1",
                    "target_square": "h2",
                    "sample_hz": 20,
                    "physical_safety_acknowledged": True,
                    "server_owned_prestart_sequence": True,
                }
            )

        self.assertEqual(
            events,
            ["d405_start", "c922_start", "c922_finish", "d405_finish"],
        )
        self.assertTrue(wrists[0].finished)

    def test_physical_mode_is_ready_but_requires_operator_acknowledgement(self) -> None:
        preflight = self.manager.preflight()
        self.assertTrue(preflight["modes"]["physical_follower"]["device_ready"])
        self.assertTrue(preflight["modes"]["physical_follower"]["ready"])
        with self.assertRaisesRegex(RecorderError, "acknowledgement"):
            self.manager.start(
                {
                    "mode": "physical_follower",
                    "source_square": "b1",
                    "target_square": "b2",
                    "sample_hz": 20,
                    "physical_safety_acknowledged": False,
                }
            )

    def test_legacy_error_state_returns_to_ready_automatically_on_start(self) -> None:
        self.manager.state = {
            **self.manager._idle_state(),
            "status": "error",
            "draft_path": None,
            "error": "fixture",
        }
        started = self.manager.start(
            {
                "mode": "simulation_follower",
                "source_square": "b1",
                "target_square": "b2",
                "sample_hz": 20,
            }
        )
        self.assertEqual(started["status"], "recording")
        self.manager.stop()
        self.manager.discard()

    def test_runtime_failure_is_archived_and_recorder_returns_to_ready(self) -> None:
        class FailingBackend(FakeBackend):
            def sample(self, elapsed_seconds: float) -> dict[str, Any]:
                raise RuntimeError("fixture gateway fault")

        self.manager.shutdown()
        self.manager = TeleopRecordingManager(
            repo_root=self.repo_root,
            backend_factory=lambda request, preflight: FailingBackend(request, preflight),
            video_recorder_factory=lambda draft: FakeVideoRecorder(draft),
            dev_root=self.dev_root,
            calibration_root=self.calibration_root,
        )
        try:
            self.manager.start(
                {
                    "mode": "simulation_follower",
                    "source_square": "d1",
                    "target_square": "d2",
                    "sample_hz": 20,
                }
            )
        except RecorderError as error:
            # The worker can fail before start() observes its initial state.
            self.assertIn("fixture gateway fault", str(error))
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            thread = self.manager.thread
            if self.manager.snapshot()["status"] == "idle" and (
                thread is None or not thread.is_alive()
            ):
                break
            time.sleep(0.01)
        state = self.manager.snapshot()
        self.assertEqual(state["status"], "idle")
        self.assertIn("fixture gateway fault", state["last_error"])
        self.assertTrue((self.repo_root / state["last_failed_attempt_path"]).is_dir())

    def test_sync_requires_safety_ack_and_retains_torque_off_report(self) -> None:
        with self.assertRaisesRegex(RecorderError, "acknowledgement"):
            self.manager.synchronize_physical_gateway({})
        report = {
            "passed": True,
            "paired_pose_registration_ready": True,
            "physical_follower_torque_enabled": False,
        }
        with patch(
            "sim2claw.teleop_recording.physical_gateway_sync",
            return_value=report,
        ):
            state = self.manager.synchronize_physical_gateway(
                {"physical_safety_acknowledged": True}
            )
        self.assertEqual(state["physical_gateway_sync"], report)
        self.assertFalse(state["physical_gateway_sync"]["physical_follower_torque_enabled"])

    def test_physical_recording_backends_do_not_reconfigure_devices(self) -> None:
        preflight = self.manager.preflight()
        with patch("sim2claw.teleop_recording.SO101PhysicalGateway") as gateway:
            PhysicalFollowerBackend({}, preflight)
            ZeroDisplacementHoldBackend({}, preflight)
        self.assertEqual(gateway.call_count, 2)
        for call in gateway.call_args_list:
            self.assertIs(call.kwargs["configure_devices"], False)

    def test_physical_recording_backends_allow_for_gravity_lag(self) -> None:
        preflight = self.manager.preflight()
        with patch("sim2claw.teleop_recording.SO101PhysicalGateway") as gateway:
            PhysicalFollowerBackend({}, preflight)
            ZeroDisplacementHoldBackend({}, preflight)
        self.assertEqual(gateway.call_count, 2)
        for call in gateway.call_args_list:
            self.assertIs(call.kwargs["gravity_lag_model"], default_gravity_lag_model())
            # Recording keeps sending the operator's targets as they are.
            self.assertNotIn("compensate_gravity_lag", call.kwargs)

    def test_physical_mode_requires_server_owned_prestart_sequence(self) -> None:
        with self.assertRaisesRegex(RecorderError, "Server-owned"):
            self.manager.start(
                {
                    "mode": "physical_follower",
                    "source_square": "b1",
                    "target_square": "b2",
                    "sample_hz": 20,
                    "physical_safety_acknowledged": True,
                    "physical_pose_match_acknowledged": True,
                    "prestart_countdown_completed": True,
                    "server_owned_prestart_sequence": False,
                }
            )

    def test_preteleoperation_gateway_failure_retains_video_and_joint_details(
        self,
    ) -> None:
        details = {
            "stage": "pre_record_paired_pose_registration",
            "leader_degrees": [1.0] * 6,
            "follower_degrees": [2.0] * 6,
        }

        class FailingOpenBackend(FakeBackend):
            def open(self) -> dict[str, Any]:
                raise PhysicalGatewayError("fixture pre-arm fault", details=details)

        videos: list[FakeVideoRecorder] = []

        def video_factory(draft: Path) -> FakeVideoRecorder:
            video = FakeVideoRecorder(draft)
            videos.append(video)
            return video

        self.manager.shutdown()
        self.manager = TeleopRecordingManager(
            repo_root=self.repo_root,
            backend_factory=lambda request, preflight: FailingOpenBackend(
                request, preflight
            ),
            video_recorder_factory=video_factory,
            dev_root=self.dev_root,
            calibration_root=self.calibration_root,
        )
        with self.assertRaisesRegex(RecorderError, "fixture pre-arm fault"):
            self.manager.start(
                {
                    "mode": "simulation_follower",
                    "source_square": "d1",
                    "target_square": "d2",
                }
            )
        state = self.manager.snapshot()
        failed = self.repo_root / state["last_failed_attempt_path"]
        archived = json.loads((failed / "draft_state.json").read_text())
        self.assertEqual(archived["error_details"], details)
        self.assertEqual(state["last_error_details"], details)
        self.assertTrue(videos[0].finished)
        self.assertIsNone(videos[0].finish_action_started)
        self.assertIsNotNone(videos[0].finish_action_stopped)
        self.assertEqual(videos[0].finish_post_roll, 1.0)
        overhead = json.loads((failed / "overhead_video.json").read_text())
        self.assertIsNotNone(
            overhead["prestart_sequence_stop_video_offset_seconds"]
        )
        self.assertIsNone(overhead["teleoperation_start_video_offset_seconds"])

    def test_pawn_metadata_rejects_unknown_source_and_unreachable_destination(self) -> None:
        with self.assertRaisesRegex(RecorderError, "present in the simulator scene"):
            self.manager.start(
                {
                    "mode": "simulation_follower",
                    "source_square": "c8",
                    "target_square": "b2",
                }
            )
        with self.assertRaisesRegex(RecorderError, "supported lower-board area"):
            self.manager.start(
                {
                    "mode": "simulation_follower",
                    "source_square": "b1",
                    "target_square": "b5",
                }
            )

    def test_unadmitted_hold_packet_opens_no_hardware_or_recorder(self) -> None:
        touched: list[str] = []
        packet = Path(__file__).parents[1] / (
            "configs/hardware/p6_zero_displacement_hold_packet.json"
        )
        with self.assertRaisesRegex(RecorderError, "not independently reviewed"):
            run_zero_displacement_hold_packet(
                packet,
                operator_acknowledged=True,
                preflight_fn=lambda: touched.append("gateway"),
                manager_factory=lambda **_kwargs: touched.append("recorder"),
            )
        self.assertEqual(touched, [])


class ExcitationGatewayFactoryTest(unittest.TestCase):
    # Building the gateway constructs device objects only; nothing connects.
    identity = GatewayIdentity(
        "precompiled-actions", "/dev/null-not-a-port", "a" * 64, "b" * 64
    )

    def test_excitation_gateway_allows_for_gravity_lag_but_sends_targets_unchanged(
        self,
    ) -> None:
        gateway = _physical_excitation_gateway(self.identity)

        self.assertIs(gateway.gravity_lag_model, default_gravity_lag_model())
        self.assertFalse(gateway.compensate_gravity_lag)
        self.assertFalse(gateway.connected)


if __name__ == "__main__":
    unittest.main()
