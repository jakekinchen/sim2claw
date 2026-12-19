"""Local rest calibration is descriptive, independent of the powered fold range."""
import json
from contextlib import nullcontext
from hashlib import sha256

import pytest

from sim2claw import digital_follower as df, studio_live as live, sync_route


@pytest.fixture
def reference(tmp_path, monkeypatch):
    monkeypatch.setattr(df, "ROOT", tmp_path)
    cal = tmp_path / "follower.json"
    cal.write_text(json.dumps({name: dict(range_min=2023 if name == "gripper" else 0, range_max=3497)
                               for name in df.ROBOT_JOINTS}))
    profile = sha256(cal.read_bytes()).hexdigest()
    monkeypatch.setattr(sync_route, "RECALIBRATED_FOLLOWER_PROFILE", profile)
    raw = [2023, 944, 3063, 910, 1097, 2019]
    path = tmp_path / "runs/sync-button/calibration/follower_rest_v1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(schema_version="sim2claw.follower_rest.v1", raw=raw,
                                    adapter_serial_number=df.FOLLOWER_ADAPTER_SERIAL,
                                    hardware_authority=False, proof_class="physical_read_only",
                                    operator_confirmed=True, joints=list(df.ROBOT_JOINTS), profile_sha256=profile)))
    row = dict(proof_class="physical_read_only", raw=raw, goal_feedback_raw=list(raw),
               retained_goal_raw=[2087, 944, 2995, 1046, 1195, 2031], torque=[0]*6,
               all_six_torque_off=True, adapter_serial_number=df.FOLLOWER_ADAPTER_SERIAL,
               physical_leader_opened=False, register_writes_sent=0, motion_commands_sent=0)
    return path, cal, profile, row


def test_exact_rest_precedes_range_check_without_granting_motion(reference, monkeypatch):
    _, cal, profile, row = reference
    preview = df.preview_power_transition(row, profile, cal)
    rest = preview["natural_rest"]
    assert rest["at_operator_rest"] and rest["exact_pose_match"]
    assert rest["measured_minus_reference_counts"] == [0]*6
    assert not rest["in_observed_rest_range"] and not rest["powered_start_qualified"]
    assert not rest["hardware_authority"] and preview["route"] is None
    assert "gripper raw outside calibrated bounds" in preview["route_issue"]
    monkeypatch.setattr(live, "exclusive_session", lambda root: nullcontext())
    monkeypatch.setattr(live, "read_follower_passive", lambda port: row)
    with pytest.raises(live.LiveWorkspaceError, match="Rest pose recognized.*2019.*2023.*Motion blocked"):
        live._default_passive_follower_read("fixture", cal)
    row["raw"][2] -= 1
    row["goal_feedback_raw"] = list(row["raw"])
    moved = df.natural_rest_observation(row, profile)
    assert not moved["at_operator_rest"] and moved["measured_minus_reference_counts"][2] == -1
    with pytest.raises(live.LiveWorkspaceError, match="^gripper encoder outside"):
        live._default_passive_follower_read("fixture", cal)


@pytest.mark.parametrize("case", ["adapter", "profile", "changed_feedback", "powered", "order", "corrupt", "absent"])
def test_no_unbound_or_stale_operator_match(reference, case):
    path, _, profile, row = reference
    saved = json.loads(path.read_text())
    if case == "adapter":
        row["adapter_serial_number"] = "different"
    elif case == "profile":
        path.write_text(json.dumps(dict(saved, profile_sha256="0"*64)))
    elif case == "changed_feedback":
        row["goal_feedback_raw"][5] += 1
    elif case == "powered":
        row["torque"][2] = 1
    elif case == "order":
        path.write_text(json.dumps(dict(saved, joints=saved["joints"][::-1])))
    elif case == "corrupt":
        path.write_text("{")
    elif case == "absent":
        path.unlink()
    assert not (df.natural_rest_observation(row, profile) or {}).get("at_operator_rest")
