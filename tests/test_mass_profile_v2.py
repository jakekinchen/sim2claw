from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim2claw.gravity_lag import so101_holding_torque
from sim2claw.mass_profile import RIGID_BODY_NAMES
from sim2claw.mass_profile_v2 import (
    INNOMAKER_SO101_MASS_PROFILE,
    MASS_PROFILE_SCHEMA_V2,
    apply_so101_mass_profile_any,
    load_so101_mass_profile_any,
)
from sim2claw.paths import DEFAULT_SO101_MASS_PROFILE, SO101_MODEL_PATH


def test_legacy_v1_mass_profile_sha256_preserved() -> None:
    digest = hashlib.sha256(DEFAULT_SO101_MASS_PROFILE.read_bytes()).hexdigest()
    assert digest == "bc0443d2411e7fa61a59bcde33327d0eb1e505f9224bab98c1ab2d51ed3c1648"


def test_innomaker_mass_profile_totals_components_and_bounds() -> None:
    profile = load_so101_mass_profile_any(INNOMAKER_SO101_MASS_PROFILE)
    assert profile["schema_version"] == MASS_PROFILE_SCHEMA_V2
    assert profile["applies_to"]["physical_authority"] is False

    # Bare arm unchanged from owner-measured v1
    assert profile["derived"]["printed_parts_total_g"] == 547
    assert profile["derived"]["servos_total_g"] == 330
    assert profile["derived"]["bare_arm_total_g"] == 907

    # Innomaker wrist payload components + rubber bands
    cam = profile["specified_components"]["innomaker_u20cam_1080p_s1"]
    assert cam["unit_mass_g"] == 60
    assert cam["listed_weight_oz"] == pytest.approx(2.11)

    est = profile["estimated_components"]
    assert est["custom_library_mount"]["mass_g"] == 13
    assert est["custom_library_mount"]["range_g"] == [9, 17]
    assert est["wrist_mount_fasteners"]["mass_g"] == 2
    assert est["wrist_mount_fasteners"]["range_g"] == [1, 3]
    assert est["camera_retention_rubber_bands"]["count_range"] == [3, 4]
    assert est["camera_retention_rubber_bands"]["mass_g"] == 2
    assert est["camera_retention_rubber_bands"]["range_g"] == [1, 5]
    assert est["innomaker_usb_cable"]["mass_g"] == pytest.approx(32.5)
    assert est["innomaker_usb_cable"]["range_g"] == [25, 40]

    payload = profile["payloads"]["innomaker_u20cam_wrist_v1"]
    assert payload["total_g"] == pytest.approx(109.5)
    assert payload["rigid_body_additions_g"]["camera_mount"] == pytest.approx(88.0)
    assert profile["derived"]["left_arm_with_payload_total_g"] == pytest.approx(1016.5)
    assert profile["derived"]["articulated_mass_excluding_fixed_base_g"] == pytest.approx(794.0)
    assert profile["uncertainty"]["component_bounded_left_total_range_g"] == [987, 1048]
    assert profile["uncertainty"]["reported_left_total_range_g"] == [975, 1060]


def test_innomaker_mass_profile_rejects_tampered_component_range(tmp_path: Path) -> None:
    bad = json.loads(INNOMAKER_SO101_MASS_PROFILE.read_text(encoding="utf-8"))
    bad["estimated_components"]["camera_retention_rubber_bands"]["range_g"] = [1, 10]
    path = tmp_path / "bad_profile.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="component-bounded total range"):
        load_so101_mass_profile_any(path)


def test_innomaker_profile_compiles_in_mujoco_and_increases_holding_torque() -> None:
    profile = load_so101_mass_profile_any(INNOMAKER_SO101_MASS_PROFILE)
    spec = mujoco.MjSpec.from_file(str(SO101_MODEL_PATH))
    apply_so101_mass_profile_any(spec, profile, payload_id="innomaker_u20cam_wrist_v1")
    model = spec.compile()

    total_kg = 0.0
    for body_name in (*RIGID_BODY_NAMES, "camera_mount"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        assert bid >= 0
        total_kg += float(model.body_mass[bid])
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "camera_mount")
    assert float(model.body_mass[cam_id]) == pytest.approx(0.088, abs=1e-6)
    assert total_kg == pytest.approx(1.0165, abs=1e-6)

    parked = np.asarray([-24.2, -77.0, 97.4, -25.7, -98.9, 14.9])
    tau_d405 = so101_holding_torque("d405_wrist_v1")(parked)
    tau_inno = so101_holding_torque(
        "innomaker_u20cam_wrist_v1", mass_profile_path=INNOMAKER_SO101_MASS_PROFILE
    )(parked)
    # Heavier wrist camera+cable+rubber-band payload (+10.5 g total, +5.0 g distal) increases
    # elbow and wrist holding torque magnitudes slightly over D405.
    assert abs(float(tau_inno[2])) > abs(float(tau_d405[2]))
    assert abs(float(tau_inno[3])) > abs(float(tau_d405[3]))
