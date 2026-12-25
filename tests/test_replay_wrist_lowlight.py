"""The offline replay must never invent a calibration, frame or measured pose."""
import json

import cv2
import numpy as np
import pytest

from sim2claw.control.poses import JOINTS
from tools import replay_wrist_lowlight as replay


@pytest.fixture
def archive(tmp_path):
    wrist = replay.wrist_observer.load_wrist_calibration()
    board = replay.chess_transfer.load_board_calibration()
    receipt = {
        "stage": "wrist_preclose_align",
        "wrist_alignment": {"frame_seq": 11, "attempts": 3, "reason": "wrist_exposure_unstable"},
        "pickup_alignment": {"steps_executed": 0},
        "wrist_calibration_id": wrist.calibration_id,
        "calibration_id": board.calibration_id,
    }
    (tmp_path / "trial_receipt.json").write_text(json.dumps(receipt))
    with (tmp_path / "wrist_A_B_frames.jsonl").open("w") as f:
        for seq in (9, 10, 11):
            assert cv2.imwrite(str(tmp_path / f"wrist_preclose_light_s{seq}.jpg"),
                               np.full((720, 1280, 3), seq, dtype=np.uint8))
            row = {"camera_id": wrist.camera_id, "seq": seq, "t_exposure_mono": 1 + seq / 30,
                   "arm_skew_ms": -1.5, "arm_positions": dict.fromkeys(JOINTS, 0.0)}
            print(json.dumps(row), file=f)
    return tmp_path


def test_numeric_sequence_order(archive):
    _, _, frames, _ = replay.load_burst(archive)
    assert [r["seq"] for r, _, _ in frames] == [9, 10, 11]
    assert [int(im[0, 0, 0]) for _, im, _ in frames] == [9, 10, 11]


@pytest.mark.parametrize("change", [
    {"arm_skew_ms": float("nan")}, {"t_exposure_mono": float("inf")},
    {"seq": 9}, {"camera_id": "side"}, {"arm_positions": None},
    {"arm_positions": dict.fromkeys(JOINTS, True)}, {"arm_skew_ms": None},
    {"arm_skew_ms": -1000}, {"t_exposure_mono": 1}, {"t_exposure_mono": None},
])
def test_bad_metadata_rejected(archive, change):
    log = archive / "wrist_A_B_frames.jsonl"
    rows = log.read_text().splitlines()
    rows[1] = json.dumps(json.loads(rows[1]) | change)
    log.write_text("\n".join(rows))
    with pytest.raises(ValueError):
        replay.load_burst(archive)


def test_missing_still_rejected(archive):
    (archive / "wrist_preclose_light_s9.jpg").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        replay.load_burst(archive)


def test_calibration_mismatch_rejected(archive):
    path = archive / "trial_receipt.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"wrist_calibration_id": "other"}))
    with pytest.raises(ValueError, match="calibration IDs"):
        replay.load_burst(archive)


@pytest.mark.parametrize("change", [
    {"from_sq": "F1", "to_sq": "D1"},
    {"pickup_alignment": {"steps_executed": 1}},
    {"pickup_alignment": {"steps_executed": False}},
    {"wrist_alignment": None}, {"stage": "done"},
    {"wrist_recording": {"ok": True, "camera_id": "side"}},
    {"wrist_alignment": {"reason": "pawn_missing", "attempts": 3, "frame_seq": 11}},
])
def test_different_transfer_or_bad_receipt_rejected(archive, change):
    path = archive / "trial_receipt.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError):
        replay.load_burst(archive)


def test_overhead_context_keeps_arm_minus_pawn_sign(monkeypatch):
    from types import SimpleNamespace

    obs = dict(ok=True, square="F1", status="occupied", source="gyroid_overhead_direct",
               df_mm=4.0, dr_mm=3.0)
    receipt = {"from_sq": "F1", "source_observation": obs}
    result = SimpleNamespace(ok=True, df_err_mm=0.0, dr_err_mm=3.0)
    monkeypatch.setattr(replay.chess_transfer, "_pinch_rel_square_mm", lambda *_: (1.0, 2.0, 46.0))
    context = replay._compare_overhead(receipt, None, {}, result)
    assert context["fk_minus_overhead_mm"] == [-3.0, -1.0]
    assert context["disagreement_mm"] == 5.0
    obs["square"] = "F2"
    assert replay._compare_overhead(receipt, None, {}, result) is None


def test_replay_dark_burst_has_no_motor_authority(archive):
    data = json.loads(json.dumps(replay.replay(archive), allow_nan=False))
    assert data["hardware_authority"] is data["live_correction_allowed"] is False
    assert data["estimate"]["ok"] is False
    assert len(data["sources"]) == 3
    assert len(data["source_sha256"]["wrist_lowlight.py"]) == 64


@pytest.mark.parametrize("damage", ["extra_index", "bad_name", "wrong_shape", "corrupt"])
def test_damaged_recordings_rejected(archive, damage):
    path = archive / "wrist_preclose_light_s9.jpg"
    if damage == "extra_index":
        (archive / "wrist_C_D_frames.jsonl").touch()
    elif damage == "bad_name":
        path.rename(archive / "wrist_preclose_light_sX.jpg")
    elif damage == "wrong_shape":
        assert cv2.imwrite(str(path), np.zeros((24, 32, 3), dtype=np.uint8))
    else:
        path.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        replay.load_burst(archive)
