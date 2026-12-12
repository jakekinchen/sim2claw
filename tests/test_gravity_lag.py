from __future__ import annotations

import json

import numpy as np
import pytest

from sim2claw.gravity_lag import (
    DEFAULT_GRAVITY_LAG_CONFIG,
    GravityLagError,
    GravityLagModel,
    load_gravity_lag_model,
)
from sim2claw.scene import ROBOT_JOINTS


ELBOW = ROBOT_JOINTS.index("elbow_flex")
SHOULDER_LIFT = ROBOT_JOINTS.index("shoulder_lift")
WRIST_FLEX = ROBOT_JOINTS.index("wrist_flex")


def model_with_torque(torque: list[float], **overrides) -> GravityLagModel:
    """A model whose holding torque is the same at every pose."""

    settings = {
        "stiffness_newton_metres_per_degree": (0.0, 0.25, 0.25, 0.25, 0.0, 0.0),
        "maximum_lead_degrees": 5.0,
        "lead_slew_degrees_per_second": 20.0,
        "direction_deadband_degrees": 0.25,
    }
    settings.update(overrides)
    fixed = np.asarray(torque, dtype=np.float64)
    return GravityLagModel(holding_torque=lambda _pose: fixed.copy(), **settings)


def test_lifting_lead_is_holding_torque_divided_by_stiffness() -> None:
    model = model_with_torque([0.0, -0.25, -0.75, 0.5, 0.0, 0.0])

    lead = model.lifting_lead_degrees(np.zeros(6))

    np.testing.assert_allclose(lead, [0.0, -1.0, -3.0, 2.0, 0.0, 0.0])


def test_joints_without_a_stiffness_get_no_lead() -> None:
    model = model_with_torque([0.9, 0.0, 0.0, 0.0, 0.9, 0.9])

    lead = model.lifting_lead_degrees(np.zeros(6))

    np.testing.assert_array_equal(lead, np.zeros(6))


def test_lead_is_capped_at_the_configured_maximum() -> None:
    model = model_with_torque([0.0, 2.0, -2.0, 0.0, 0.0, 0.0])

    lead = model.lifting_lead_degrees(np.zeros(6))

    assert lead[SHOULDER_LIFT] == 5.0
    assert lead[ELBOW] == -5.0


def test_compensator_adds_nothing_while_the_target_has_not_moved() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    resting = np.asarray([0.0, -77.0, 97.4, -25.0, 0.0, 10.0])

    first = compensator.step(resting, 0.025)
    second = compensator.step(resting, 0.025)

    np.testing.assert_array_equal(first, np.zeros(6))
    np.testing.assert_array_equal(second, np.zeros(6))


def test_compensator_measures_travel_from_its_starting_position() -> None:
    model = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0])
    start = np.asarray([0.0, -77.0, 97.4, -25.0, 0.0, 10.0])
    first_target = start.copy()
    first_target[ELBOW] -= 0.5

    from_start = model.compensator(start).step(first_target, 0.025)
    from_first_target = model.compensator().step(first_target, 0.025)

    assert from_start[ELBOW] == pytest.approx(-0.5)
    assert from_first_target[ELBOW] == 0.0


def test_compensator_ramps_the_lead_in_while_a_joint_lifts() -> None:
    # Holding torque is negative, so moving the elbow negative is lifting.
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 97.4, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)

    leads = []
    for _ in range(10):
        target = target.copy()
        target[ELBOW] -= 0.1
        leads.append(compensator.step(target, 0.025)[ELBOW])

    # Nothing until the target has lifted past the 0.25 degree deadband, then
    # 20 deg/s for 25 ms is 0.5 degrees a step, ending at -0.75 / 0.25 = -3.
    np.testing.assert_allclose(
        leads, [0.0, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.0, -3.0]
    )


def test_compensator_keeps_the_lead_while_holding_after_a_lift() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 97.4, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)
    target = target.copy()
    target[ELBOW] -= 1.0
    for _ in range(10):
        compensator.step(target, 0.025)

    held = compensator.step(target, 0.025)

    assert held[ELBOW] == pytest.approx(-3.0)


def test_compensator_removes_the_lead_when_the_joint_lowers() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 90.0, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)
    target = target.copy()
    target[ELBOW] -= 1.0
    for _ in range(10):
        compensator.step(target, 0.025)

    leads = []
    for _ in range(10):
        target = target.copy()
        target[ELBOW] += 0.1
        leads.append(compensator.step(target, 0.025)[ELBOW])

    np.testing.assert_allclose(
        leads,
        [-3.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.0, 0.0],
        atol=1e-12,
    )


def test_compensator_never_leads_a_joint_that_only_lowers() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 60.0, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)

    leads = []
    for _ in range(5):
        target = target.copy()
        target[ELBOW] += 0.5
        leads.append(compensator.step(target, 0.025)[ELBOW])

    np.testing.assert_array_equal(leads, np.zeros(5))


def test_compensator_holds_its_lead_when_no_time_has_elapsed() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 97.4, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)
    target = target.copy()
    target[ELBOW] -= 1.0

    lead = compensator.step(target, 0.0)

    assert lead[ELBOW] == 0.0
    assert compensator.step(target, 0.025)[ELBOW] == pytest.approx(-0.5)


def test_target_jitter_does_not_start_a_lead_on_a_resting_joint() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    resting = np.asarray([0.0, -77.0, 60.0, -25.0, 0.0, 10.0])
    compensator.step(resting, 0.025)

    leads = []
    # A count of encoder noise either way spans 0.18 degrees, inside the deadband.
    for jitter in (-0.09, 0.09, -0.09, 0.0, -0.09, 0.09, -0.09):
        target = resting.copy()
        target[ELBOW] += jitter
        leads.append(compensator.step(target, 0.025)[ELBOW])

    np.testing.assert_array_equal(leads, np.zeros(7))


def test_target_jitter_does_not_drop_the_lead_of_a_lifted_joint() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 60.0, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)
    lifted = target.copy()
    lifted[ELBOW] -= 2.0
    for _ in range(10):
        compensator.step(lifted, 0.025)

    leads = []
    # A count of encoder noise either way spans 0.18 degrees, inside the deadband.
    for jitter in (0.09, -0.09, 0.09, 0.0, 0.09, -0.09, 0.09):
        target = lifted.copy()
        target[ELBOW] += jitter
        leads.append(compensator.step(target, 0.025)[ELBOW])

    np.testing.assert_allclose(leads, np.full(7, -3.0))


def test_model_rejects_a_negative_deadband() -> None:
    with pytest.raises(GravityLagError, match="deadband"):
        model_with_torque([0.0] * 6, direction_deadband_degrees=-0.1)


def test_lifting_direction_follows_the_sign_of_the_holding_torque() -> None:
    # Positive wrist torque: moving the wrist positive is the lift.
    compensator = model_with_torque([0.0, 0.0, 0.0, 0.5, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 60.0, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)

    lifted = target.copy()
    lifted[WRIST_FLEX] += 1.0
    for _ in range(10):
        lead = compensator.step(lifted, 0.025)
    assert lead[WRIST_FLEX] == pytest.approx(2.0)

    lowered = lifted.copy()
    lowered[WRIST_FLEX] -= 1.0
    for _ in range(10):
        lead = compensator.step(lowered, 0.025)
    assert lead[WRIST_FLEX] == pytest.approx(0.0)


def test_a_copied_compensator_advances_independently() -> None:
    compensator = model_with_torque([0.0, 0.0, -0.75, 0.0, 0.0, 0.0]).compensator()
    target = np.asarray([0.0, -77.0, 60.0, -25.0, 0.0, 10.0])
    compensator.step(target, 0.025)
    lifted = target.copy()
    lifted[ELBOW] -= 1.0

    trial = compensator.copy()
    trial.step(lifted, 0.025)

    assert trial.lead[ELBOW] == pytest.approx(-0.5)
    assert compensator.lead[ELBOW] == 0.0
    assert not compensator.lifting[ELBOW]
    assert compensator.turning_point[ELBOW] == 60.0


def test_model_rejects_a_negative_stiffness() -> None:
    with pytest.raises(GravityLagError, match="stiffness"):
        model_with_torque(
            [0.0] * 6,
            stiffness_newton_metres_per_degree=(0.0, 0.25, -0.25, 0.25, 0.0, 0.0),
        )


def test_model_rejects_poses_that_are_not_six_finite_joints() -> None:
    model = model_with_torque([0.0] * 6)

    with pytest.raises(GravityLagError, match="six finite"):
        model.lifting_lead_degrees(np.asarray([0.0, 1.0, np.nan, 0.0, 0.0, 0.0]))
    with pytest.raises(GravityLagError, match="six finite"):
        model.lifting_lead_degrees(np.zeros(5))


def test_loader_rejects_a_joint_the_arm_does_not_have(tmp_path) -> None:
    config = json.loads(DEFAULT_GRAVITY_LAG_CONFIG.read_text())
    config["stiffness_newton_metres_per_degree"]["elbow"] = 0.22
    path = tmp_path / "gravity_lag.json"
    path.write_text(json.dumps(config))

    with pytest.raises(GravityLagError, match="unknown joint"):
        load_gravity_lag_model(path)


@pytest.mark.parametrize("stiffness", [True, "0.22", None])
def test_loader_rejects_a_stiffness_that_is_not_a_number(tmp_path, stiffness) -> None:
    config = json.loads(DEFAULT_GRAVITY_LAG_CONFIG.read_text())
    config["stiffness_newton_metres_per_degree"]["elbow_flex"] = stiffness
    path = tmp_path / "gravity_lag.json"
    path.write_text(json.dumps(config))

    with pytest.raises(GravityLagError, match="must be a number"):
        load_gravity_lag_model(path)


def test_loader_rejects_a_config_that_models_no_joint(tmp_path) -> None:
    config = json.loads(DEFAULT_GRAVITY_LAG_CONFIG.read_text())
    config["stiffness_newton_metres_per_degree"] = {}
    path = tmp_path / "gravity_lag.json"
    path.write_text(json.dumps(config))

    with pytest.raises(GravityLagError, match="models no joint"):
        load_gravity_lag_model(path)


def test_loader_reports_an_undecodable_file_as_a_gravity_lag_error(tmp_path) -> None:
    path = tmp_path / "gravity_lag.json"
    path.write_bytes(b"\xff\xfe\x00not json")

    with pytest.raises(GravityLagError, match="unreadable"):
        load_gravity_lag_model(path)


def test_loaded_model_carries_its_config_identity() -> None:
    import hashlib

    model = load_gravity_lag_model()

    assert model.model_id == "so101_follower_gravity_lag_v1"
    assert model.config_sha256 == hashlib.sha256(
        DEFAULT_GRAVITY_LAG_CONFIG.read_bytes()
    ).hexdigest()


def test_loader_rejects_an_unknown_wrist_payload(tmp_path) -> None:
    config = json.loads(DEFAULT_GRAVITY_LAG_CONFIG.read_text())
    config["wrist_payload"] = "no_such_camera"
    path = tmp_path / "gravity_lag.json"
    path.write_text(json.dumps(config))

    with pytest.raises(GravityLagError, match="wrist payload"):
        load_gravity_lag_model(path)


def test_holding_torque_at_the_parked_pose() -> None:
    """Values from the chess scene's follower arm, which this model must equal."""

    model = load_gravity_lag_model()
    parked = np.asarray([-24.2, -77.0, 97.4, -25.7, -98.9, 14.9])

    torque = model.holding_torque(parked)

    np.testing.assert_allclose(
        torque[:4], [0.0, -0.1697, -0.7957, -0.2331], atol=2e-4
    )


def test_recorded_lifting_holds_match_the_model() -> None:
    """Every recorded hold after a lift sits behind its command by the model's lead."""

    config = json.loads(DEFAULT_GRAVITY_LAG_CONFIG.read_text())
    model = load_gravity_lag_model()
    rows = config["calibration"]["lifting_holds"]
    assert {row["joint"] for row in rows} == {
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
    }

    residuals = []
    for row in rows:
        joint = ROBOT_JOINTS.index(row["joint"])
        lead = model.lifting_lead_degrees(np.asarray(row["pose_degrees"]))[joint]
        measured = row["measured_lead_degrees"]
        assert lead == pytest.approx(measured, abs=0.65), row
        # Same side of zero and at least 60 % of the measured size, so a small
        # measured lead cannot be matched by predicting almost nothing.
        assert lead / measured > 0.6, row
        residuals.append(lead - measured)
    assert float(np.sqrt(np.mean(np.square(residuals)))) < 0.3


def test_recorded_lowering_holds_needed_no_lead() -> None:
    """After lowering, the same joints held their load with the command on top of them."""

    config = json.loads(DEFAULT_GRAVITY_LAG_CONFIG.read_text())
    model = load_gravity_lag_model()

    for row in config["calibration"]["lowering_holds"]:
        joint = ROBOT_JOINTS.index(row["joint"])
        lifting = model.lifting_lead_degrees(np.asarray(row["pose_degrees"]))[joint]
        # The measured lead is small and on the other side of zero from the
        # lead a lift would have needed at this pose.
        assert abs(row["measured_lead_degrees"]) < 0.5, row
        assert abs(lifting) > 0.5, row
        assert np.sign(row["measured_lead_degrees"]) != np.sign(lifting), row


def test_parked_elbow_lead_is_larger_than_the_plain_stall_threshold() -> None:
    """The folded elbow needs more than the 3 degree stall error just to lift off."""

    model = load_gravity_lag_model()
    parked = np.asarray([-24.2, -77.0, 97.4, -25.7, -98.9, 14.9])

    lead = model.lifting_lead_degrees(parked)

    assert -4.2 < lead[ELBOW] < -3.2
    assert abs(lead[WRIST_FLEX]) < 1.5
    assert lead[0] == 0.0
