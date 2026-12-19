"""Dark squares require two successful, consistent base fits."""
import numpy as np
import pytest

from sim2claw import bench_supervised_transfer_v3 as transfer


@pytest.mark.parametrize("primary, alternate, sq, expected", [
    ([0.621, -8.374], [-0.640, 0.143], "C1", "ambiguous_base_position"),
    ([0.0, 0.0], [0.8, 0.8], "C1", "ambiguous_base_position"),
    ([0.0, 0.0], [0.0, 1.0], "C1", "primary"),
    ([0.0, 0.0], None, "C1", "unconfirmed_base_position"),
    (None, [0.0, 0.0], "C1", "unconfirmed_base_position"),
    ([0.0, 0.0], [2.0, 2.0], "D1", "primary"),
])
def test_base_agreement(monkeypatch, primary, alternate, sq, expected):
    def fit(xy, name):
        return {"status": "ok", "board_df_dr_mm": xy, "name": name} if xy else {"status": "miss"}

    monkeypatch.setattr(transfer, "measure_settled_piece_ov_independent",
                        lambda *a, **kw: fit(primary, "primary"))
    monkeypatch.setattr(transfer, "_measure_dark_pawn_base_shadow_free_v3",
                        lambda *a, **kw: fit(alternate, "alternate"))
    result = transfer._measure_piece_base_v3(
        np.zeros((4, 4, 3), np.uint8), sq, H_board_to_ov=np.eye(3), H_ov_to_board=np.eye(3)
    )
    assert result.get("name", result["status"]) == expected
    if expected == "ambiguous_base_position":
        assert result["disagreement_mm"] > 1
        assert "board_df_dr_mm" not in result


@pytest.mark.parametrize("recording", ["final-view", "tilted-confirm", "present", "e2"])
def test_dark_rim_follows_local_contrast(recording):
    from test_bench_tag_registration import _pair
    from sim2claw import bench_tag_registration as tags

    ov, side = _pair(recording)
    seed, base, _ = transfer.load_reviewed_inputs(
        transfer.DEFAULT_BENCH_CAM_CAL, transfer.DEFAULT_CAL_V3_PATH
    )
    _, reg, _ = tags.register(ov, side, seed, base)
    grid = reg["scoring_grid"]
    kw = {k: np.array(grid[k]) for k in ("H_board_to_ov", "H_ov_to_board")}
    checked = transfer._measure_piece_base_v3(ov, "C1", **kw)
    alternate = transfer._measure_dark_pawn_base_shadow_free_v3(ov, "C1", **kw)
    assert checked["status"] == alternate["status"] == "ok"
    assert checked["segmentation"]["gray_thr"] < checked["segmentation"]["bg_p80"] * 0.48
    assert np.linalg.norm(np.subtract(checked["board_df_dr_mm"], alternate["board_df_dr_mm"])) <= 1.0


def test_dark_square_contrast_ignores_bright_neighbor():
    from sim2claw.bench_placement_metrology import _segment_piece_crop_ov

    crop = np.full((128, 128, 3), 100, dtype=np.uint8)
    crop[40:82, 40:82] = 20
    crop[82:96, 45:75] = 65
    for neighbor in (145, 255):
        crop[:, :32] = neighbor
        mask, _ = _segment_piece_crop_ov(crop, dark_square_levels=(20, 100))
        assert mask[60, 60] and not mask[85, 60]


@pytest.mark.parametrize("field", ["raw", "retained", "seated"])
def test_changed_arm_preview_stops_before_arm(tmp_path, monkeypatch, field):
    from sim2claw import folded_rest
    from test_bench_tag_registration import _pair
    from test_bench_supervised_transfer_v3 import _make_sim_env

    ov, side = _pair("final-view")
    rest = [2023, 944, 3063, 910, 1097, 2020]
    monkeypatch.setattr(folded_rest, "operator_rest_reference", lambda _profile: rest)
    inputs, arms, _ = _make_sim_env(tmp_path / "fake", ov_bgr=ov, s833_bgr=side, start_raw=rest)
    assert transfer._is_offline_simulated_gateway(inputs)
    selection = dict(raw=rest.copy(), retained=rest.copy(), seated=True)
    if field == "seated":
        selection[field] = False
    else:
        selection[field][0] += 1
    with pytest.raises(transfer.PhysicalGatewayError, match="changed since preview"):
        transfer.run_supervised_transfer_v3(
            out_dir=tmp_path / "out", source_square="C1", destination_square="C2",
            neighbor_squares=("B1", "D1"), replay_fixed_tags=True,
            selected_arm=selection, live_session_kwargs=inputs,
        )
    assert arms["count"] == 0


def test_c1_photometric_reference_does_not_use_pawn_and_rejects_bad_exposure():
    h = np.array([[80., 0., 180.], [0., -80., 100.], [0., 0., 1.]])
    image = np.full((255, 360), 200, np.uint8)
    assert transfer._c1_dark_core_threshold(image, h) == 38
    image[:] = 160
    image[145:216, 145:216] = 0  # C1
    assert transfer._c1_dark_core_threshold(image, h) == 30
    image[65:136, 145:216] = 100  # C2 no longer agrees with its neighbors
    assert transfer._c1_dark_core_threshold(image, h) is None
    for gray in (50, 255):
        image[:] = gray
        assert transfer._c1_dark_core_threshold(image, h) is None
    image[:] = 200
    assert transfer._c1_dark_core_threshold(image, np.zeros_like(h)) is None
    assert transfer._c1_dark_core_threshold(image[:125], h) is None


def test_unstable_exposure_sweep_cannot_choose_the_center_that_matches(monkeypatch):
    monkeypatch.setattr(transfer, "_c1_dark_core_threshold", lambda *a: 30)
    monkeypatch.setattr(
        transfer, "_fit_dark_arc_v3",
        lambda *args: {"status": "ok", "board_df_dr_mm": [args[-1][0] - 30, 0.]},
    )
    result = transfer._measure_dark_pawn_base_shadow_free_v3(
        np.zeros((40, 40, 3), np.uint8), "C1", H_board_to_ov=np.eye(3), H_ov_to_board=np.eye(3)
    )
    assert result["status"] == "miss" and result["reason"] == "unstable_dark_arc"


def test_reframed_c1_excludes_shadow_without_approving_motion():
    import os
    import cv2
    from sim2claw import bench_camera_alignment_v3 as camera

    path = os.environ.get("SIM2CLAW_REFRAMED_OVERHEAD")
    if not path:
        pytest.skip("Needs the December 17 reframed overhead still")
    ov = cv2.imread(path)
    seed, base, _ = transfer.load_reviewed_inputs(
        transfer.DEFAULT_BENCH_CAM_CAL, transfer.DEFAULT_CAL_V3_PATH
    )
    preview, stats = camera.observe_board(ov, seed, base)
    assert stats["hardware_authority"] is False
    kw = {k: np.array(preview.board_grid[k]) for k in ("H_board_to_ov", "H_ov_to_board")}
    result = transfer._measure_piece_base_v3(ov, "C1", **kw)
    fixed = transfer._measure_dark_pawn_base_shadow_free_v3(ov, "C1", gray_thresholds=(38, 46, 54), **kw)
    stable = transfer._measure_dark_pawn_base_shadow_free_v3(ov, "C1", **kw)
    assert result["status"] == "ok" and stable["exposure_spread_mm"] <= 1.0
    assert np.linalg.norm(np.subtract(result["board_df_dr_mm"], fixed["board_df_dr_mm"])) > 7.0
    assert np.linalg.norm(np.subtract(result["board_df_dr_mm"], stable["board_df_dr_mm"])) <= 1.0
