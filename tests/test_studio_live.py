from __future__ import annotations

import io
import subprocess
import threading
import unittest
from typing import Any

from sim2claw.scene import CURRENT_TASK_PIECE_LAYOUT
from sim2claw.studio_live import (
    LIVE_CAMERA_SCHEMA,
    LIVE_CAMERAS,
    LIVE_WORKSPACE_SCHEMA,
    LiveWorkspaceService,
    PhysicalPoseMirror,
    _camera_rows,
)


def _camera_inventory() -> dict[str, Any]:
    return {
        "schema_version": LIVE_CAMERA_SCHEMA,
        "checked_at": "fixture",
        "ffmpeg_path": "/fixture/ffmpeg",
        "error": None,
        "cameras": _camera_rows(
            [
                {
                    "index": 2,
                    "name": "Intel(R) RealSense(TM) Depth Camera 405  Depth",
                },
                {"index": 0, "name": "C922 Pro Stream Webcam"},
                {"index": 3, "name": "USB Camera VID:1133 PID:2075"},
            ]
        ),
    }


class FakeRecorder:
    def __init__(self, *, ready: bool = True) -> None:
        self.lock = threading.RLock()
        self.state = {
            "status": "idle",
            "mode": "simulation_follower",
            "last_sample": None,
            "overhead_video": {"status": "idle"},
            "wrist_video": {"status": "idle"},
        }
        self.ready = ready

    def preflight(self) -> dict[str, Any]:
        return {
            "devices": {
                "leader": {"port": "/dev/leader"},
                "follower": {"port": "/dev/follower"},
            },
            "calibrations": {
                "leader": {"sha256": "a" * 64},
                "follower": {"sha256": "b" * 64},
            },
            "modes": {"physical_follower": {"ready": self.ready}},
        }


class FakeGateway:
    instances: list["FakeGateway"] = []

    def __init__(self, _identity: Any, *, configure_devices: bool) -> None:
        self.configure_devices = configure_devices
        self.closed = False
        self.open_calls: list[bool] = []
        self.__class__.instances.append(self)

    def open(self, *, enable_motion: bool) -> dict[str, Any]:
        self.open_calls.append(enable_motion)
        return {"physical_follower_torque_enabled": False}

    def sample_read_only(self) -> dict[str, Any]:
        return {
            "leader_degrees": [0.0, -10.0, 20.0, -30.0, 40.0, 0.0],
            "follower_degrees": [1.0, -11.0, 21.0, -31.0, 41.0, 5.0],
            "physical_follower_torque_enabled": False,
            "physical_motion_commanded": False,
        }

    def close(self) -> None:
        self.closed = True


class FakeMirror:
    def snapshot(self, values: list[float], *, pose_source: str) -> dict[str, Any]:
        return {
            "active": True,
            "scene_url": "/api/scene?layout=sparse_two_sided_pawns",
            "manifest_revision_sha256": "fixture",
            "follower_degrees": values,
            "authority": {"pose_source": pose_source, "physical_authority": False},
        }


class FakeProcess:
    def __init__(self) -> None:
        self.stdout = io.BytesIO(b"fixture")
        self.returncode: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        return int(self.returncode or 0)


class StudioLiveTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeGateway.instances.clear()

    def test_camera_inventory_uses_stable_roles_and_current_indexes(self) -> None:
        cameras = _camera_inventory()["cameras"]
        self.assertEqual(
            [camera["id"] for camera in cameras],
            ["d405-wrist", "logitech-overhead", "logitech-workspace"],
        )
        self.assertEqual([camera["device_index"] for camera in cameras], [2, 0, 3])
        self.assertTrue(all(camera["available"] for camera in cameras))
        self.assertEqual(cameras[0]["role"], "wrist_gripper_upward")
        self.assertFalse(cameras[0]["metric_depth"])
        self.assertTrue(all(camera["stream_on_demand"] for camera in cameras))
        overhead = next(camera for camera in LIVE_CAMERAS if camera.id == "logitech-overhead")
        self.assertNotIn("hflip", overhead.video_filter)
        self.assertNotIn("vflip", overhead.video_filter)

    def test_pose_mirror_is_kinematic_and_keeps_contact_claim_closed(self) -> None:
        mirror = PhysicalPoseMirror()
        snapshot = mirror.snapshot([0.0, -20.0, 40.0, -10.0, 5.0, 25.0], pose_source="fixture")
        self.assertTrue(snapshot["active"])
        self.assertIn(f"layout={CURRENT_TASK_PIECE_LAYOUT}", snapshot["scene_url"])
        self.assertEqual(snapshot["frame"]["c"], [])
        self.assertEqual(len(snapshot["frame"]["p"]), len(snapshot["body_names"]) * 3)
        self.assertFalse(snapshot["authority"]["physical_authority"])
        self.assertEqual(snapshot["authority"]["physical_contact_state"], "not_observed")

    def test_session_samples_torque_off_and_releases_gateway(self) -> None:
        service = LiveWorkspaceService(
            FakeRecorder(),
            camera_discovery=_camera_inventory,
            gateway_factory=FakeGateway,
        )
        service.mirror = FakeMirror()  # type: ignore[assignment]
        try:
            live = service.start_session()
            self.assertEqual(live["schema_version"], LIVE_WORKSPACE_SCHEMA)
            self.assertEqual(live["arm"]["status"], "live")
            self.assertFalse(live["arm"]["physical_follower_torque_enabled"])
            self.assertFalse(live["authority"]["physical_authority"])
            self.assertTrue(live["simulator"]["active"])
            public = service.snapshot()
            self.assertFalse(public["active"])
            self.assertTrue(public["has_live_sessions"])
            self.assertNotIn(live["session_id"], str(public))
            gateway = FakeGateway.instances[0]
            self.assertFalse(gateway.configure_devices)
            self.assertEqual(gateway.open_calls, [False])
            service.end_session(live["session_id"])
            self.assertTrue(gateway.closed)
            self.assertFalse(service.snapshot()["has_live_sessions"])
        finally:
            service.shutdown()

    def test_camera_process_uses_numeric_index_and_dies_with_expired_lease(self) -> None:
        clock = [10.0]
        commands: list[list[str]] = []
        process = FakeProcess()

        def popen(command: list[str], **_kwargs: Any) -> FakeProcess:
            commands.append(command)
            return process

        service = LiveWorkspaceService(
            FakeRecorder(),
            camera_discovery=_camera_inventory,
            gateway_factory=FakeGateway,
            popen_factory=popen,  # type: ignore[arg-type]
            clock=lambda: clock[0],
        )
        service.mirror = FakeMirror()  # type: ignore[assignment]
        try:
            live = service.start_session()
            opened = service.open_camera("logitech-workspace", live["session_id"])
            self.assertIs(opened, process)
            command = commands[0]
            self.assertEqual(command[command.index("-i") + 1], "3:none")
            self.assertIn("uyvy422", command)
            clock[0] += 6.0
            service.snapshot()
            self.assertTrue(process.terminated)
            self.assertTrue(FakeGateway.instances[0].closed)
        finally:
            service.shutdown()

    def test_recorder_reserves_both_episode_cameras(self) -> None:
        recorder = FakeRecorder()
        recorder.state["overhead_video"]["status"] = "recording"
        recorder.state["wrist_video"]["status"] = "recording"
        service = LiveWorkspaceService(
            recorder,
            camera_discovery=_camera_inventory,
            gateway_factory=FakeGateway,
        )
        try:
            snapshot = service.snapshot()
            self.assertTrue(snapshot["recorder"]["owns_c922"])
            self.assertTrue(snapshot["recorder"]["owns_d405"])
            for camera_id in ("logitech-overhead", "d405-wrist"):
                status = service.camera_source_status(camera_id)
                self.assertTrue(status["busy"])
                self.assertEqual(status["busy_owner"], "recorder")
                with self.assertRaisesRegex(
                    Exception, "recorder currently owns"
                ):
                    session = service.start_session()
                    service.open_camera(camera_id, session["session_id"])
        finally:
            service.shutdown()

    def test_recorder_camera_ownership_accepts_absent_video_state(self) -> None:
        recorder = FakeRecorder()
        recorder.state["overhead_video"] = None
        recorder.state["wrist_video"] = None
        service = LiveWorkspaceService(
            recorder,
            camera_discovery=_camera_inventory,
            gateway_factory=FakeGateway,
        )
        try:
            snapshot = service.snapshot()
            self.assertFalse(snapshot["recorder"]["owns_c922"])
            self.assertFalse(snapshot["recorder"]["owns_d405"])
        finally:
            service.shutdown()

    def test_orchestrator_snapshot_uses_the_primary_overhead_inventory_role(self) -> None:
        commands: list[list[str]] = []

        def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=b"fixture-jpeg", stderr=b"")

        service = LiveWorkspaceService(
            FakeRecorder(),
            camera_discovery=_camera_inventory,
            gateway_factory=FakeGateway,
            run_factory=run,
        )
        try:
            source = service.camera_source_status("logitech-overhead")
            self.assertTrue(source["ready"])
            self.assertEqual(source["role"], "overhead_workspace")
            captured = service.capture_camera_snapshot("logitech-overhead")
            self.assertEqual(captured["body"], b"fixture-jpeg")
            self.assertEqual(captured["camera_role"], "overhead_workspace")
            command = commands[0]
            self.assertEqual(command[command.index("-i") + 1], "0:none")
            self.assertEqual(command[command.index("-frames:v") + 1], "1")
            inventory = service.orchestrator_inventory()
            self.assertEqual(inventory["primary_camera_id"], "logitech-overhead")
            overhead = next(
                row for row in inventory["cameras"] if row["id"] == "logitech-overhead"
            )
            self.assertTrue(overhead["primary_for_orchestrator"])
            self.assertFalse(inventory["physical_authority"])
        finally:
            service.shutdown()

    def test_first_discovery_renews_lease_from_completed_snapshot(self) -> None:
        clock = [0.0]

        def slow_inventory() -> dict[str, Any]:
            clock[0] += 6.0
            return _camera_inventory()

        service = LiveWorkspaceService(
            FakeRecorder(),
            camera_discovery=slow_inventory,
            gateway_factory=FakeGateway,
            clock=lambda: clock[0],
        )
        service.mirror = FakeMirror()  # type: ignore[assignment]
        try:
            live = service.start_session()
            refreshed = service.snapshot(live["session_id"], sample=True)
            self.assertTrue(refreshed["active"])
            self.assertEqual(refreshed["arm"]["status"], "live")
        finally:
            service.shutdown()

    def test_cold_gateway_handshake_starts_lease_after_open(self) -> None:
        clock = [0.0]

        class SlowGateway(FakeGateway):
            def open(self, *, enable_motion: bool) -> dict[str, Any]:
                clock[0] += 6.0
                return super().open(enable_motion=enable_motion)

        service = LiveWorkspaceService(
            FakeRecorder(),
            camera_discovery=_camera_inventory,
            gateway_factory=SlowGateway,
            clock=lambda: clock[0],
        )
        service.mirror = FakeMirror()  # type: ignore[assignment]
        try:
            live = service.start_session()
            self.assertEqual(live["arm"]["status"], "live")
            self.assertGreater(service.leases[live["session_id"]], clock[0])
        finally:
            service.shutdown()

    def test_offline_status_does_not_open_a_gateway(self) -> None:
        service = LiveWorkspaceService(
            FakeRecorder(ready=False),
            camera_discovery=_camera_inventory,
            gateway_factory=FakeGateway,
        )
        try:
            status = service.snapshot()
            self.assertEqual(status["arm"]["status"], "offline")
            self.assertEqual(FakeGateway.instances, [])
        finally:
            service.shutdown()

    def test_follower_only_passive_readback_works_without_leader_arm(self) -> None:
        class FollowerOnlyRecorder(FakeRecorder):
            def preflight(self) -> dict[str, Any]:
                return {
                    "devices": {
                        "leader": {"connected": False, "port": None},
                        "follower": {"connected": True, "port": "/dev/follower-only"},
                    },
                    "calibrations": {
                        "leader": {"present": False, "path": None, "sha256": None},
                        "follower": {
                            "present": True,
                            "path": "/tmp/so101_follower.json",
                            "sha256": "f9bcd248f93c859fac2fe51e672b514b1b87e1fc0049bebd0a77f68f8f3c3f50",
                        },
                    },
                    "modes": {"physical_follower": {"ready": False}},
                }

        reads: list[tuple[str, str]] = []

        def fake_passive_read(port: str, cal_path: Any) -> dict[str, Any]:
            if reads:
                raise ConnectionError("fixture lost readback")
            reads.append((port, str(cal_path)))
            return {
                "startup_assessment": {"state": "goal_mismatch", "hardware_authority": False},
                "schema_version": "sim2claw.live_arm_observation.v1",
                "leader_degrees": None,
                "follower_degrees": [-9.0, -105.0, 95.5, -103.0, 130.0, 0.5],
                "physical_follower_torque_enabled": False,
                "torque_bits": [0, 0, 0, 0, 0, 0],
                "all_six_torque_off": True,
                "register_writes_sent": 0,
                "physical_motion_commanded": False,
            }

        service = LiveWorkspaceService(
            FollowerOnlyRecorder(ready=False),
            camera_discovery=_camera_inventory,
            gateway_factory=FakeGateway,
            passive_follower_reader=fake_passive_read,
        )
        service.mirror = FakeMirror()  # type: ignore[assignment]
        try:
            live = service.start_session()
            self.assertEqual(FakeGateway.instances, [])
            self.assertEqual(len(reads), 1)
            self.assertEqual(live["arm"]["status"], "live")
            self.assertTrue(live["arm"]["connected"])
            self.assertTrue(live["arm"]["fresh"])
            self.assertEqual(
                live["arm"]["pose_source"], "physical_follower_passive_zero_write"
            )
            self.assertEqual(live["arm"]["register_writes_sent"], 0)
            self.assertTrue(live["arm"]["all_six_torque_off"])
            self.assertEqual(live["arm"]["follower_degrees"][1], -105.0)
            self.assertEqual(live["arm"]["startup_assessment"]["state"], "goal_mismatch")
            lost = service.snapshot(live["session_id"], sample=True)
            self.assertFalse(lost["arm"]["fresh"])
            self.assertIsNone(lost["arm"]["startup_assessment"])
        finally:
            service.shutdown()


if __name__ == "__main__":
    unittest.main()


def test_pendant_camera_activity_and_encoder_age_are_bound_to_lease():
    now = [10.]
    service = LiveWorkspaceService(FakeRecorder(), clock=lambda:now[0],
                                   camera_discovery=_camera_inventory, gateway_factory=FakeGateway)
    service.mirror = FakeMirror()
    try:
        token = service.start_session()["session_id"]
        service.stream_activity["different", "logitech-overhead"] = now[0]
        assert not service.pendant_ready(token)
        service.stream_activity[token, "logitech-overhead"] = now[0]
        assert service.pendant_ready(token)
        now[0] += .41
        assert not service.pendant_ready(token)
        service.active_arm_provider = lambda: ({"pending":True}, "arming")
        assert not service.snapshot(token, sample=True)["arm"]["fresh"]
        assert token not in service.encoder_activity
        service.end_session(token)
        assert not service.pendant_ready(token)
    finally:
        service.shutdown()


def test_live_mirror_uses_only_passive_reads_even_with_both_adapters():
    class BothAdapters(FakeRecorder):
        def preflight(self):
            data = super().preflight()
            data["devices"]["follower"]["connected"] = True
            data["calibrations"]["follower"].update(present=True, path="/fixture/calibration")
            return data

    calls = []

    def paired(*args, **kwargs):
        calls.append("paired")
        raise AssertionError("Opening the paired controller can disable torque")

    def passive(port, path):
        calls.append("passive")
        if len(calls) == 2:
            raise ConnectionError("lost observer")
        return dict(follower_degrees=[0.] * 6, register_writes_sent=0,
                    calibration_sha256=("b" if len(calls) == 1 else "c") * 64,
                    physical_follower_torque_enabled=False, all_six_torque_off=True)

    service = LiveWorkspaceService(BothAdapters(), camera_discovery=_camera_inventory,
                                   gateway_factory=paired, passive_follower_reader=passive)
    service.mirror = FakeMirror()
    try:
        live = service.start_session()
        assert calls == ["passive"]
        assert live["arm"]["pose_source"] == "physical_follower_passive_zero_write"
        assert live["arm"]["fresh"]
        lost = service.snapshot(live["session_id"], sample=True)
        assert not lost["arm"]["fresh"]
        assert calls == ["passive", "passive"]
        assert live["session_id"] not in service.encoder_activity
        changed = service.snapshot(live["session_id"], sample=True)
        assert not changed["arm"]["fresh"]
        assert "calibration changed" in changed["arm"]["error"]
        service.recorder.state.update(mode="physical_follower", status="starting")
        waiting = service.snapshot(live["session_id"], sample=True)
        assert not waiting["arm"]["fresh"]
        assert calls == ["passive"] * 3
    finally:
        service.shutdown()


def test_pendant_start_requires_this_sessions_current_passive_reading():
    import pytest
    from sim2claw.studio_live import LiveWorkspaceError, RECALIBRATED_FOLLOWER_PROFILE

    service = LiveWorkspaceService(FakeRecorder(), clock=lambda: 10., camera_discovery=_camera_inventory)
    try:
        token = "operator"
        service.leases[token] = 15.
        service.encoder_activity[token] = 9.9
        service.last_arm_sample_monotonic = 9.9
        sample = dict(calibration_sha256=RECALIBRATED_FOLLOWER_PROFILE,
                      all_six_torque_off=True, torque_bits=[0]*6,
                      register_writes_sent=0, physical_motion_commanded=False,
                      startup_assessment={"state": "exact_match"})
        service.last_arm_sample = sample
        with pytest.raises(LiveWorkspaceError, match="camera"):
            service.pendant_start(token)
        service.stream_activity[token, "logitech-overhead"] = 9.9
        assert service.pendant_start(token) == (pytest.approx(.1), None)
        for changes in (dict(startup_assessment=None), dict(calibration_sha256="other"),
                        dict(startup_assessment={"state": "within_tolerance"}),
                        dict(startup_assessment={"state": "goal_mismatch", "issue": "85 counts"}),
                        dict(all_six_torque_off=False), dict(torque_bits=[1]*6),
                        dict(register_writes_sent=1), dict(physical_motion_commanded=True)):
            service.last_arm_sample = {**sample, **changes}
            with pytest.raises(LiveWorkspaceError):
                service.pendant_start(token)
        service.last_arm_sample = sample
        for stamp in (9.95, 9., 10.1):
            service.encoder_activity[token] = stamp
            with pytest.raises(LiveWorkspaceError, match="encoder"):
                service.pendant_start(token)
    finally:
        service.shutdown()


def test_park_alignment_requires_two_matching_reads_and_current_confirmation():
    import pytest
    from sim2claw.robot_bench import ParkAlignment
    from sim2claw.studio_live import LiveWorkspaceError, RECALIBRATED_FOLLOWER_PROFILE

    clock = [10.]
    park = ParkAlignment((2087, 944, 3050, 1046, 1194, 2031), (2015, 994, 3044, 1048, 1279, 2081))
    sample = dict(calibration_sha256=RECALIBRATED_FOLLOWER_PROFILE,
                  all_six_torque_off=True, torque_bits=[0]*6,
                  register_writes_sent=0, physical_motion_commanded=False,
                  park_alignment=park, startup_assessment={"state":"goal_mismatch", "issue":"mismatch"})

    class FollowerRecorder(FakeRecorder):
        def preflight(self):
            data = super().preflight()
            data["devices"]["follower"]["connected"] = True
            data["calibrations"]["follower"].update(
                sha256=RECALIBRATED_FOLLOWER_PROFILE, present=True, path="/fixture/calibration")
            return data

    service = LiveWorkspaceService(FollowerRecorder(), clock=lambda: clock[0],
                                   camera_discovery=_camera_inventory,
                                   passive_follower_reader=lambda *_: sample.copy())
    try:
        first = service.start_session()
        token = first["session_id"]
        assert first["arm"]["park_alignment_id"] is None

        def refresh():
            clock[0] += .2
            service.stream_activity[token, "logitech-overhead"] = clock[0]
            return service.snapshot(token, sample=True)["arm"]["park_alignment_id"]

        key = refresh()
        assert key and key == refresh()
        with pytest.raises(LiveWorkspaceError, match="mismatch"):
            service.pendant_start(token)
        with pytest.raises(LiveWorkspaceError, match="changed"):
            service.pendant_start(token, "unrelated")
        assert service.pendant_start(token, key) == (0, park)
        sample["startup_assessment"] = {"state": "within_tolerance", "issue": None}
        sample["park_alignment"] = ParkAlignment(park.raw, (park.raw[0]-1, *park.raw[1:]))
        assert refresh() is None
        with pytest.raises(LiveWorkspaceError):
            service.pendant_start(token)
        near = refresh()
        assert near and service.pendant_start(token, near) == (0, sample["park_alignment"])
        sample["startup_assessment"] = {"state": "goal_mismatch", "issue": "mismatch"}
        sample["park_alignment"] = ParkAlignment(park.raw, (2016, *park.retained[1:]))
        assert refresh() is None
        with pytest.raises(LiveWorkspaceError, match="changed"):
            service.pendant_start(token, key)
        assert refresh() != key
        sample["park_alignment"] = park
        assert refresh() is None and refresh() != key
        clock[0] += 1.1
        assert refresh() is None
        assert refresh()
        other = service.start_session()
        assert other["arm"]["park_alignment_id"] is None
    finally:
        service.shutdown()


def test_dynamic_usb_and_innomaker_camera_discovery_and_streaming() -> None:
    detected = [
        {
            "index": 0,
            "name": "C922 Pro Stream Webcam",
            "unique_id": "0x83100000ffff003",
            "model_id": "UVC Camera VendorID_1133 ProductID_2140",
        },
        {
            "index": 1,
            "name": "Innomaker-U20CAM-1080p-S1",
            "unique_id": "0x83300000ffff002",
            "model_id": "UVC Camera VendorID_3141 ProductID_25446",
        },
        {
            "index": 2,
            "name": "Innomaker-U20CAM-1080p-S1",
            "unique_id": "0x31200000ffff001",
            "model_id": "UVC Camera VendorID_3141 ProductID_25446",
        },
        {
            "index": 3,
            "name": "Bench Sidecam Pro",
            "unique_id": "0xdeadbeef00112233",
            "model_id": "UVC Camera VendorID_9999 ProductID_1",
        },
        {
            "index": 4,
            "name": "Capture screen 0",
            "unique_id": "screen-0",
        },
    ]

    def inventory() -> dict[str, Any]:
        return {
            "schema_version": LIVE_CAMERA_SCHEMA,
            "checked_at": "fixture",
            "ffmpeg_path": "/fixture/ffmpeg",
            "error": None,
            "cameras": _camera_rows(detected),
        }

    rows = {row["id"]: row for row in inventory()["cameras"]}
    assert rows["logitech-overhead"]["available"] is True
    assert rows["logitech-overhead"]["device_index"] == 0
    assert rows["logitech-overhead"]["unique_id"] == "0x83100000ffff003"
    assert rows["d405-wrist"]["available"] is False
    assert rows["logitech-workspace"]["available"] is False
    assert rows["innomaker-833"]["available"] is True
    assert rows["innomaker-833"]["device_index"] == 1
    assert rows["innomaker-833"]["unique_id"] == "0x83300000ffff002"
    assert rows["innomaker-833"]["legacy_preset"] is False
    assert rows["innomaker-312"]["available"] is True
    assert rows["innomaker-312"]["device_index"] == 2
    assert rows["innomaker-312"]["unique_id"] == "0x31200000ffff001"
    assert "usb-0xdeadbeef00112233" in rows
    assert rows["usb-0xdeadbeef00112233"]["device_index"] == 3
    assert all("screen" not in cid for cid in rows)

    commands: list[list[str]] = []
    clock = [10.0]

    def popen(command: list[str], **_kwargs: Any) -> FakeProcess:
        commands.append(command)
        return FakeProcess()

    service = LiveWorkspaceService(
        FakeRecorder(),
        camera_discovery=inventory,
        gateway_factory=FakeGateway,
        popen_factory=popen,  # type: ignore[arg-type]
        clock=lambda: clock[0],
    )
    service.mirror = FakeMirror()  # type: ignore[assignment]
    try:
        live = service.start_session()
        token = live["session_id"]
        service.open_camera("innomaker-833", token)
        service.open_camera("innomaker-312", token)
        service.open_camera("usb-0xdeadbeef00112233", token)
        assert commands[0][commands[0].index("-i") + 1] == "1:none"
        assert "hflip,vflip" in commands[0][commands[0].index("-vf") + 1]
        assert commands[1][commands[1].index("-i") + 1] == "2:none"
        assert "hflip" not in commands[1][commands[1].index("-vf") + 1]
        assert commands[2][commands[2].index("-i") + 1] == "3:none"
        service.stream_activity[token, "innomaker-833"] = clock[0]
        assert service.pendant_ready(token) is True
    finally:
        service.shutdown()
