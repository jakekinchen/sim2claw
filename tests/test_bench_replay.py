import json
from dataclasses import replace

import numpy as np
import pytest

from sim2claw.bench_evidence import MANIFEST, Trace
from sim2claw.bench_replay import rollout
from sim2claw.bench_scene import PROFILE, build_bench, project
from sim2claw.bench_visual import BenchView, render_camera


def test_bench_registration_and_camera_roundtrip():
    profile = json.loads(PROFILE.read_text())
    model, board = build_bench(profile)
    assert model.nu == 6
    np.testing.assert_allclose(np.linalg.det(board[:3, :3]), 1.0)
    assert model.geom("board_collision").size[0] == pytest.approx(0.3937 / 2)
    assert model.geom("square_0_0").size[0] == pytest.approx(0.0405 / 2)
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
    view = BenchView(model, board, profile)
    view.features(profile["home_native"])
    for camera, calibration in profile["fixed_cameras"].items():
        cam = view.data.camera(camera)
        optical_axis = -cam.xmat.reshape(3, 3)[:, 2]
        pixel = project(
            view.data,
            camera,
            cam.xpos + optical_axis * 0.25,
            calibration["focal_px"],
            calibration["size_px"],
        )
        np.testing.assert_allclose(pixel[0], np.array(calibration["size_px"]) / 2)
    # The wide-angle rendering path restores its temporary lens and visibility state.
    fovy = model.cam_fovy.copy()
    groups = model.geom_group.copy()
    assert render_camera(model, view.data, profile, "bench_wrist", 320, 180).shape == (
        180,
        320,
        3,
    )
    np.testing.assert_array_equal(model.cam_fovy, fovy)
    np.testing.assert_array_equal(model.geom_group, groups)


def test_rollout_uses_only_initial_encoder_read():
    p = json.loads(PROFILE.read_text())
    m, _ = build_bench(p)
    command_s = np.array([0.0, 0.025, 0.053, 0.078])
    read_s = command_s + 0.002
    q = np.tile(p["home_native"], (len(read_s), 1))
    u = q.copy()
    u[1:, 2] -= 3.0
    trace = Trace(command_s, read_s, u, q, read_s + 1000, np.full(len(read_s), "hold"))
    output = rollout(m, p, trace)
    changed = q.copy()
    changed[1:, :] += 8.0
    np.testing.assert_array_equal(
        output, rollout(m, p, replace(trace, observation=changed))
    )
    np.testing.assert_allclose(output[0], q[0])
    np.testing.assert_array_equal(trace.action, u)


def test_whole_run_partitions_are_disjoint():
    manifest = json.loads(MANIFEST.read_text())
    digest = manifest["sha256"]
    train = {digest[n] for n in manifest["development_motion"]}
    held = {digest[n] for n in manifest["held_motion"]}
    assert len(train) == 5 and len(held) == 6 and train.isdisjoint(held)
    assert set(manifest["development_poses"]).isdisjoint(manifest["held_poses"])
