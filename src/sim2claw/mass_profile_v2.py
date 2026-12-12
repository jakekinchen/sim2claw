"""Generalized v2 SO-101 mass profile loader (preserves v1 hashes untouched).

Supports ``calibration/so101/follower_mass_profile_innomaker_v1.json`` and
future wrist payloads (e.g. Innomaker-U20CAM-1080p-S1 + rubber-band retention)
without mutating ``mass_profile.py`` or ``follower_mass_profile_v1.json``,
whose SHA-256 hashes are locked by historical studio assets and evaluations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco

from .mass_profile import (
    MASS_PROFILE_SCHEMA,
    RIGID_BODY_NAMES,
    _configure_d405_payload,
    _positive_number,
    _remove_camera_payload_mass,
    _scale_body_inertial,
    apply_so101_mass_profile,
    load_so101_mass_profile,
    mass_profile_summary,
)
from .paths import DEFAULT_SO101_MASS_PROFILE, REPO_ROOT


MASS_PROFILE_SCHEMA_V2 = "sim2claw.so101_mass_profile.v2"
INNOMAKER_SO101_MASS_PROFILE = (
    REPO_ROOT / "calibration" / "so101" / "follower_mass_profile_innomaker_v1.json"
)


def load_so101_mass_profile_any(
    path: Path = INNOMAKER_SO101_MASS_PROFILE,
) -> dict[str, Any]:
    """Load and validate either a v1 (legacy D405) or v2 (generalized) mass profile."""

    with Path(path).open(encoding="utf-8") as handle:
        profile = json.load(handle)
    schema = profile.get("schema_version")
    if schema == MASS_PROFILE_SCHEMA:
        return load_so101_mass_profile(Path(path))
    if schema != MASS_PROFILE_SCHEMA_V2:
        raise ValueError(f"unsupported SO-101 mass profile schema: {path} ({schema!r})")

    rigid_body_masses = profile.get("derived", {}).get("rigid_body_masses_g")
    if not isinstance(rigid_body_masses, dict) or set(rigid_body_masses) != set(
        RIGID_BODY_NAMES
    ):
        raise ValueError("derived.rigid_body_masses_g has the wrong body set")
    bare_total = sum(
        _positive_number(rigid_body_masses[name], field=f"rigid body {name}")
        for name in RIGID_BODY_NAMES
    )
    expected_bare_total = _positive_number(
        profile["derived"]["bare_arm_total_g"], field="bare arm total"
    )
    if not math.isclose(bare_total, expected_bare_total, abs_tol=1e-9):
        raise ValueError("bare arm total does not match rigid-body masses")

    printed_total = sum(float(row["mass_g"]) for row in profile["printed_groups"])
    if not math.isclose(
        printed_total, float(profile["derived"]["printed_parts_total_g"]), abs_tol=1e-9
    ):
        raise ValueError("printed-parts total does not match measurement rows")

    servo = profile["specified_components"]["servo"]
    servos_total = float(servo["count"]) * float(servo["unit_mass_g"])
    if not math.isclose(
        servos_total, float(profile["derived"]["servos_total_g"]), abs_tol=1e-9
    ):
        raise ValueError("servo total does not match specified count and unit mass")

    hardware = profile["estimated_components"][
        "arm_fasteners_horns_and_passive_hardware"
    ]
    bare_component_total = printed_total + servos_total + float(hardware["mass_g"])
    if not math.isclose(bare_component_total, expected_bare_total, abs_tol=1e-9):
        raise ValueError("bare arm total does not match its component classes")

    payloads = profile.get("payloads")
    if not isinstance(payloads, dict) or not payloads:
        raise ValueError("payloads must be a non-empty object")
    for payload_id, payload in payloads.items():
        additions = payload.get("rigid_body_additions_g")
        if not isinstance(additions, dict):
            raise ValueError(f"payload {payload_id} additions must be an object")
        for body_name, mass_g in additions.items():
            if body_name not in {*RIGID_BODY_NAMES, "camera_mount"}:
                raise ValueError(f"payload {payload_id} has unknown body {body_name}")
            _positive_number(mass_g, field=f"payload {payload_id} body {body_name}")
        payload_total = sum(float(value) for value in additions.values())
        expected_payload_total = _positive_number(
            payload["total_g"], field=f"payload {payload_id} total"
        )
        if not math.isclose(payload_total, expected_payload_total, abs_tol=1e-9):
            raise ValueError(f"payload {payload_id} total does not match additions")
        camera_breakdown = payload.get("camera_mount_breakdown_g")
        if not isinstance(camera_breakdown, dict):
            raise ValueError(f"payload {payload_id} camera breakdown must be an object")
        if not math.isclose(
            sum(float(value) for value in camera_breakdown.values()),
            float(additions["camera_mount"]),
            abs_tol=1e-9,
        ):
            raise ValueError(f"payload {payload_id} camera breakdown does not match")

        camera_key = payload["camera_component"]
        camera_spec = profile["specified_components"][camera_key]
        est_keys = list(payload["estimated_components"])
        component_sum = float(camera_spec["unit_mass_g"]) + sum(
            float(profile["estimated_components"][k]["mass_g"]) for k in est_keys
        )
        if not math.isclose(component_sum, expected_payload_total, abs_tol=1e-9):
            raise ValueError(
                f"payload {payload_id} total ({expected_payload_total}) does not match "
                f"component sum ({component_sum})"
            )

    left_payload_id = profile["scene_defaults"]["robot_payloads"]["left"]
    left_payload = payloads[left_payload_id]
    left_total = expected_bare_total + float(left_payload["total_g"])
    if not math.isclose(
        left_total,
        float(profile["derived"]["left_arm_with_payload_total_g"]),
        abs_tol=1e-9,
    ):
        raise ValueError("left-arm total does not match arm and payload totals")

    base_total = float(rigid_body_masses["base"]) + float(
        left_payload["rigid_body_additions_g"].get("base", 0.0)
    )
    if not math.isclose(
        left_total - base_total,
        float(profile["derived"]["articulated_mass_excluding_fixed_base_g"]),
        abs_tol=1e-9,
    ):
        raise ValueError("articulated_mass_excluding_fixed_base_g mismatch")

    estimates = profile["estimated_components"]
    servo_tol = float(servo["unit_tolerance_g"])
    cam_mass = float(
        profile["specified_components"][left_payload["camera_component"]]["unit_mass_g"]
    )
    component_low = (
        printed_total
        + float(servo["count"]) * (float(servo["unit_mass_g"]) - servo_tol)
        + float(hardware["range_g"][0])
        + cam_mass
        + sum(float(estimates[k]["range_g"][0]) for k in left_payload["estimated_components"])
    )
    component_high = (
        printed_total
        + float(servo["count"]) * (float(servo["unit_mass_g"]) + servo_tol)
        + float(hardware["range_g"][1])
        + cam_mass
        + sum(float(estimates[k]["range_g"][1]) for k in left_payload["estimated_components"])
    )
    uncertainty = profile["uncertainty"]
    if not (
        math.isclose(
            component_low,
            float(uncertainty["component_bounded_left_total_range_g"][0]),
            abs_tol=1e-9,
        )
        and math.isclose(
            component_high,
            float(uncertainty["component_bounded_left_total_range_g"][1]),
            abs_tol=1e-9,
        )
    ):
        raise ValueError("component-bounded total range does not match source ranges")
    margin = _positive_number(
        uncertainty["additional_conservative_margin_g"],
        field="additional conservative margin",
    )
    reported_low, reported_high = component_low - margin, component_high + margin
    for field_vals in (
        uncertainty["reported_left_total_range_g"],
        profile["derived"]["left_arm_total_range_g"],
    ):
        if not (
            math.isclose(reported_low, float(field_vals[0]), abs_tol=1e-9)
            and math.isclose(reported_high, float(field_vals[1]), abs_tol=1e-9)
        ):
            raise ValueError("reported total range does not match bounds and margin")
    return profile


def apply_so101_mass_profile_any(
    spec: mujoco.MjSpec,
    profile: dict[str, Any],
    *,
    payload_id: str | None,
) -> None:
    """Apply either a v1 or v2 mass profile to an SO-101 ``MjSpec``."""

    if profile.get("schema_version") == MASS_PROFILE_SCHEMA:
        apply_so101_mass_profile(spec, profile, payload_id=payload_id)
        return

    masses_g = profile["derived"]["rigid_body_masses_g"]
    additions_g: dict[str, float] = {}
    if payload_id is not None:
        try:
            additions_g = profile["payloads"][payload_id]["rigid_body_additions_g"]
        except KeyError as error:
            raise ValueError(f"unknown SO-101 payload: {payload_id}") from error

    for body_name in RIGID_BODY_NAMES:
        body = spec.body(body_name)
        if body is None:
            raise ValueError(f"SO-101 body is missing: {body_name}")
        mass_g = float(masses_g[body_name]) + float(additions_g.get(body_name, 0.0))
        _scale_body_inertial(body, mass_g / 1000.0)

    camera_mount_mass_g = additions_g.get("camera_mount")
    if camera_mount_mass_g is None:
        _remove_camera_payload_mass(spec)
    else:
        payload = profile["payloads"][payload_id]
        mount_mass_g = float(
            payload["camera_mount_breakdown_g"]["custom_library_mount"]
        )
        dims_mm = payload["camera_dimensions_mm"]
        camera_dimensions_m = (
            float(dims_mm[0]) / 1000.0,
            float(dims_mm[1]) / 1000.0,
            float(dims_mm[2]) / 1000.0,
        )
        _configure_d405_payload(
            spec,
            camera_mount_mass_kg=float(camera_mount_mass_g) / 1000.0,
            printed_mount_mass_kg=mount_mass_g / 1000.0,
            camera_dimensions_m=camera_dimensions_m,
        )


__all__ = [
    "DEFAULT_SO101_MASS_PROFILE",
    "INNOMAKER_SO101_MASS_PROFILE",
    "MASS_PROFILE_SCHEMA_V2",
    "apply_so101_mass_profile_any",
    "load_so101_mass_profile_any",
    "mass_profile_summary",
]
