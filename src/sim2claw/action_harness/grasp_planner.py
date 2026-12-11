"""Robot-independent, digital-twin-derived grasp and release geometry planning.

Computes approach aperture, release aperture, vertical clearance height, and
contact-pinch reference commands directly from a validated ``WorkcellDescription.v1``
payload (object dimensions + gripper capability), rather than hardcoding
gripper-specific open/release constants inside adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

GRASP_GEOMETRY_SPEC_SCHEMA = "action_harness.grasp_geometry_spec.v1"
GRASP_APERTURE_BAND_SCHEMA = "action_harness.grasp_aperture_band.v1"


@dataclass(frozen=True)
class GraspApertureBand:
    """Twin-derived command band separating empty-air misses, edge pinches, full waists, and jams."""

    gripper_kind: str
    command_units: str
    empty_air_max_command: float
    full_waist_min_command: float
    full_waist_max_command: float
    oversized_jam_min_command: float
    expected_waist_command: float
    schema: str = GRASP_APERTURE_BAND_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "gripper_kind": self.gripper_kind,
            "command_units": self.command_units,
            "empty_air_max_command": round(float(self.empty_air_max_command), 4),
            "full_waist_min_command": round(float(self.full_waist_min_command), 4),
            "full_waist_max_command": round(float(self.full_waist_max_command), 4),
            "oversized_jam_min_command": round(float(self.oversized_jam_min_command), 4),
            "expected_waist_command": round(float(self.expected_waist_command), 4),
        }


@dataclass(frozen=True)
class GraspGeometrySpec:
    """Typed grasp/release aperture and clearance specification derived from a workcell twin."""

    object_id: str
    gripper_id: str
    gripper_kind: str
    object_grasp_width_m: float
    object_clear_width_m: float
    object_height_m: float
    grasp_height_m: float
    approach_open_width_m: float | None
    release_open_width_m: float | None
    approach_open_command: float
    release_open_command: float
    pinch_ref_command: float
    vertical_retreat_clear_m: float
    command_units: str
    provenance_status: str
    workcell_id: str | None = None
    workcell_sha256: str | None = None
    notes: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)
    schema: str = GRASP_GEOMETRY_SPEC_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "object_id": self.object_id,
            "gripper_id": self.gripper_id,
            "gripper_kind": self.gripper_kind,
            "object_grasp_width_m": round(float(self.object_grasp_width_m), 5),
            "object_clear_width_m": round(float(self.object_clear_width_m), 5),
            "object_height_m": round(float(self.object_height_m), 5),
            "grasp_height_m": round(float(self.grasp_height_m), 5),
            "approach_open_width_m": (
                None if self.approach_open_width_m is None else round(float(self.approach_open_width_m), 5)
            ),
            "release_open_width_m": (
                None if self.release_open_width_m is None else round(float(self.release_open_width_m), 5)
            ),
            "approach_open_command": round(float(self.approach_open_command), 4),
            "release_open_command": round(float(self.release_open_command), 4),
            "pinch_ref_command": round(float(self.pinch_ref_command), 4),
            "vertical_retreat_clear_m": round(float(self.vertical_retreat_clear_m), 5),
            "command_units": self.command_units,
            "provenance_status": self.provenance_status,
            "workcell_id": self.workcell_id,
            "workcell_sha256": self.workcell_sha256,
            "notes": self.notes,
            "extra": dict(self.extra),
        }


def _extract_object_dimensions(obj: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Return ``(grasp_width_m, upper_clear_width_m, total_height_m, grasp_height_m)``.

    Supports tapered profiles (``waist_radius_m`` / ``head_radius_m`` / ``base_radius_m``),
    cylinders (``radius_m``), and boxes (``width_m`` / ``size_m``).
    """
    dims = obj.get("dimensions_m") or {}
    if not isinstance(dims, Mapping):
        dims = {}

    # Total height
    height_m = float(
        dims.get("total_height_m")
        or dims.get("height_m")
        or (dims.get("size_m")[2] if isinstance(dims.get("size_m"), (list, tuple)) and len(dims["size_m"]) >= 3 else 0.030)
    )
    grasp_height_m = float(obj.get("grasp_height_m") or (0.5 * height_m))

    # Grasp cross-section width
    if "waist_radius_m" in dims:
        grasp_width_m = 2.0 * float(dims["waist_radius_m"])
        head_width_m = 2.0 * float(dims.get("head_radius_m", dims["waist_radius_m"]))
        # Widest cross-section the jaws must clear when retreating vertically above grasp height
        clear_width_m = max(grasp_width_m, head_width_m)
    elif "radius_m" in dims:
        grasp_width_m = 2.0 * float(dims["radius_m"])
        clear_width_m = grasp_width_m
    elif "width_m" in dims:
        grasp_width_m = float(dims["width_m"])
        clear_width_m = max(grasp_width_m, float(dims.get("top_width_m", grasp_width_m)))
    elif isinstance(dims.get("size_m"), (list, tuple)) and len(dims["size_m"]) >= 2:
        grasp_width_m = float(min(dims["size_m"][0], dims["size_m"][1]))
        clear_width_m = grasp_width_m
    else:
        raise ValueError(
            f"Manipulable object {obj.get('object_id')!r} lacks recognizable width dimensions in dimensions_m."
        )

    if grasp_width_m <= 0.0 or clear_width_m <= 0.0 or height_m <= 0.0:
        raise ValueError(
            f"Manipulable object {obj.get('object_id')!r} has non-positive dimensions: "
            f"grasp_width={grasp_width_m}, clear_width={clear_width_m}, height={height_m}"
        )
    return grasp_width_m, clear_width_m, height_m, grasp_height_m


def _find_object(workcell: Mapping[str, Any], object_id: str) -> Mapping[str, Any]:
    objs = ((workcell.get("objects_and_environment") or {}).get("manipulable_objects")) or []
    for obj in objs:
        if isinstance(obj, Mapping) and str(obj.get("object_id")) == str(object_id):
            return obj
    if len(objs) == 1 and isinstance(objs[0], Mapping):
        return objs[0]
    raise KeyError(f"Object {object_id!r} not found in workcell manipulable_objects.")


def _find_gripper(workcell: Mapping[str, Any], gripper_id: str | None) -> Mapping[str, Any]:
    grippers = workcell.get("grippers") or []
    if gripper_id is not None:
        for g in grippers:
            if isinstance(g, Mapping) and str(g.get("gripper_id")) == str(gripper_id):
                return g
        raise KeyError(f"Gripper {gripper_id!r} not found in workcell grippers.")
    if grippers and isinstance(grippers[0], Mapping):
        return grippers[0]
    raise KeyError("Workcell contains no gripper descriptions.")


def compute_release_command_from_latch(
    spec: GraspGeometrySpec,
    *,
    latched_command: float | None,
    min_delta_past_latch: float = 4.5,
    max_command: float | None = None,
) -> float:
    """Compute tight release command anchored to both the twin spec and observed grasp latch.

    When an object was grasped at ``latched_command``, opening only slightly beyond
    the twin's upper-profile clearance and ``latched_command + min_delta_past_latch``
    prevents excessive jaw sweep into neighboring objects and minimizes asymmetric
    single-moving-jaw release disturbance.
    """
    if spec.gripper_kind == "suction":
        return float(spec.release_open_command)
    target = float(spec.release_open_command)
    if latched_command is not None:
        target = max(target, float(latched_command) + float(min_delta_past_latch))
    if max_command is not None:
        target = min(target, float(max_command))
    return float(target)


def compute_twin_grasp_spec(
    workcell_desc: Mapping[str, Any],
    object_id: str,
    *,
    gripper_id: str | None = None,
    aperture_to_command_fn: Callable[[float], float] | None = None,
    command_units_override: str | None = None,
    approach_xy_uncertainty_m: float = 0.0045,
    pad_thickness_m: float = 0.0045,
    approach_extra_margin_m: float = 0.0040,
    release_margin_m: float = 0.0045,
    vertical_clearance_margin_m: float = 0.012,
    latched_command: float | None = None,
    min_release_delta_past_latch: float = 4.5,
) -> GraspGeometrySpec:
    """Derive approach/release gripper openings and retreat clearances from ``WorkcellDescription.v1``.

    Parameters
    ----------
    workcell_desc:
        Parsed ``WorkcellDescription.v1`` mapping.
    object_id:
        Target object identifier under ``objects_and_environment.manipulable_objects``.
    aperture_to_command_fn:
        Optional adapter-supplied monotonic kinematic inverse mapping desired jaw-tip
        separation in meters to adapter command units (e.g., percent ``[0, 100]`` or radians).
        When omitted, linearly interpolates over ``gripper.aperture_range_m`` to
        ``[closed_command, open_command]``.
    """
    obj = _find_object(workcell_desc, object_id)
    grip = _find_gripper(workcell_desc, gripper_id)
    grasp_w_m, clear_w_m, height_m, grasp_h_m = _extract_object_dimensions(obj)
    g_kind = str(grip.get("kind", "unknown"))
    g_id = str(grip.get("gripper_id", "gripper_0"))
    cmd_units = str(command_units_override or grip.get("command_units", "units"))
    status = str(obj.get("status", "unknown"))

    # Vertical clearance required before any wrist pitch/reorientation so tips clear the object top
    head_above_grasp_m = max(0.005, height_m - grasp_h_m)
    vertical_retreat_clear_m = head_above_grasp_m + float(vertical_clearance_margin_m) + 0.015

    if g_kind == "suction" or grip.get("aperture_range_m") is None:
        open_cmd = float(grip.get("open_command", 0.0))
        closed_cmd = float(grip.get("closed_command", 1.0))
        return GraspGeometrySpec(
            object_id=str(obj.get("object_id", object_id)),
            gripper_id=g_id,
            gripper_kind=g_kind,
            object_grasp_width_m=grasp_w_m,
            object_clear_width_m=clear_w_m,
            object_height_m=height_m,
            grasp_height_m=grasp_h_m,
            approach_open_width_m=None,
            release_open_width_m=None,
            approach_open_command=open_cmd,
            release_open_command=open_cmd,
            pinch_ref_command=closed_cmd,
            vertical_retreat_clear_m=vertical_retreat_clear_m,
            command_units=cmd_units,
            provenance_status=status,
            workcell_id=workcell_desc.get("workcell_id"),
            workcell_sha256=workcell_desc.get("workcell_sha256"),
            notes="Non-jaw gripper (e.g. suction): uses workcell open/closed valve commands.",
        )

    ap_range = grip["aperture_range_m"]
    ap_min, ap_max = float(ap_range[0]), float(ap_range[1])
    if ap_max <= ap_min:
        raise ValueError(f"Invalid aperture_range_m for gripper {g_id!r}: {ap_range}")

    # Approach must capture object upper profile + compliant pad thickness + 2*XY uncertainty + margin
    approach_w_m = min(
        ap_max,
        max(
            ap_min,
            clear_w_m
            + float(pad_thickness_m)
            + 2.0 * float(approach_xy_uncertainty_m)
            + float(approach_extra_margin_m),
        ),
    )
    # Release only needs to clear the widest cross-section above grasp height + pads + small rebound margin
    release_w_m = min(
        ap_max,
        max(
            ap_min,
            clear_w_m + float(pad_thickness_m) + float(release_margin_m),
        ),
    )
    # Expected pinch width when grasping object waist (plus pad thickness)
    pinch_w_m = min(ap_max, max(ap_min, grasp_w_m + float(pad_thickness_m)))

    if aperture_to_command_fn is not None:
        approach_cmd = float(aperture_to_command_fn(approach_w_m))
        release_cmd = float(aperture_to_command_fn(release_w_m))
        pinch_ref_cmd = float(aperture_to_command_fn(pinch_w_m))
    else:
        closed_cmd = float(grip.get("closed_command", 0.0))
        open_cmd = float(grip.get("open_command", 1.0))

        def _lin(width_m: float) -> float:
            frac = (width_m - ap_min) / (ap_max - ap_min)
            return closed_cmd + frac * (open_cmd - closed_cmd)

        approach_cmd = _lin(approach_w_m)
        release_cmd = _lin(release_w_m)
        pinch_ref_cmd = _lin(pinch_w_m)

    if latched_command is not None:
        pinch_ref_cmd = float(latched_command)
        release_cmd = max(release_cmd, float(latched_command) + float(min_release_delta_past_latch))

    return GraspGeometrySpec(
        object_id=str(obj.get("object_id", object_id)),
        gripper_id=g_id,
        gripper_kind=g_kind,
        object_grasp_width_m=grasp_w_m,
        object_clear_width_m=clear_w_m,
        object_height_m=height_m,
        grasp_height_m=grasp_h_m,
        approach_open_width_m=approach_w_m,
        release_open_width_m=release_w_m,
        approach_open_command=approach_cmd,
        release_open_command=release_cmd,
        pinch_ref_command=pinch_ref_cmd,
        vertical_retreat_clear_m=vertical_retreat_clear_m,
        command_units=cmd_units,
        provenance_status=status,
        workcell_id=workcell_desc.get("workcell_id"),
        workcell_sha256=workcell_desc.get("workcell_sha256"),
        notes=(
            f"Twin-derived jaw apertures from {object_id} (grasp={grasp_w_m*1e3:.1f}mm, "
            f"clear={clear_w_m*1e3:.1f}mm, H={height_m*1e3:.1f}mm): "
            f"approach={approach_w_m*1e3:.1f}mm, release={release_w_m*1e3:.1f}mm."
        ),
        extra={
            "pad_thickness_m": float(pad_thickness_m),
            "approach_xy_uncertainty_m": float(approach_xy_uncertainty_m),
            "release_margin_m": float(release_margin_m),
        },
    )


def compute_grasp_aperture_band(
    spec: GraspGeometrySpec,
    *,
    empty_air_max_command: float = 2.5,
    full_waist_low_fraction: float = 0.65,
    full_waist_high_fraction: float = 1.60,
) -> GraspApertureBand:
    """Derive expected full-waist vs edge-pinch vs oversized-jam command bands from a twin spec."""
    if spec.gripper_kind == "suction":
        return GraspApertureBand(
            gripper_kind=spec.gripper_kind,
            command_units=spec.command_units,
            empty_air_max_command=0.5,
            full_waist_min_command=0.5,
            full_waist_max_command=1.5,
            oversized_jam_min_command=1.5,
            expected_waist_command=float(spec.pinch_ref_command),
        )
    exp = max(float(spec.pinch_ref_command), float(empty_air_max_command) + 1.0)
    low_full = max(float(empty_air_max_command) + 0.5, exp * float(full_waist_low_fraction))
    high_full = max(
        low_full + 1.0,
        min(
            max(float(spec.approach_open_command) * 0.90, exp * float(full_waist_high_fraction)),
            exp * float(full_waist_high_fraction),
        ),
    )
    return GraspApertureBand(
        gripper_kind=spec.gripper_kind,
        command_units=spec.command_units,
        empty_air_max_command=float(empty_air_max_command),
        full_waist_min_command=float(low_full),
        full_waist_max_command=float(high_full),
        oversized_jam_min_command=float(high_full),
        expected_waist_command=float(exp),
    )


def classify_grasp_latch(
    spec: GraspGeometrySpec,
    measured_command: float | None,
    *,
    band: GraspApertureBand | None = None,
) -> dict[str, Any]:
    """Classify an observed grasp latch width into an auditable quality category.

    Returns ``classification`` in:
    - ``"empty_air"``: jaws closed past object width (miss)
    - ``"edge_pinch"``: contact detected below full-waist band (off-center side/neck graze)
    - ``"full_waist"``: centered grasp squarely inside twin object-width band
    - ``"oversized_jam"``: jaws stalled wider than object profile (e.g., scale/neighbor obstacle)
    - ``"suction_engaged"`` / ``"suction_missed"`` for vacuum grippers
    """
    b = band or compute_grasp_aperture_band(spec)
    if measured_command is None:
        return {
            "classification": "unknown",
            "measured_command": None,
            "within_full_waist_band": False,
            "band": b.to_json(),
        }
    val = float(measured_command)
    if spec.gripper_kind == "suction":
        engaged = val >= b.full_waist_min_command
        return {
            "classification": "suction_engaged" if engaged else "suction_missed",
            "measured_command": round(val, 4),
            "within_full_waist_band": engaged,
            "band": b.to_json(),
        }
    if val < b.empty_air_max_command:
        cls = "empty_air"
    elif val < b.full_waist_min_command:
        cls = "edge_pinch"
    elif val <= b.full_waist_max_command:
        cls = "full_waist"
    else:
        cls = "oversized_jam"
    return {
        "classification": cls,
        "measured_command": round(val, 4),
        "within_full_waist_band": cls == "full_waist",
        "band": b.to_json(),
    }
