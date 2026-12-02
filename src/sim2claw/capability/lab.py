"""Capability lab: the canonical workcell plus an unfamiliar interface panel.

The lab adds one fixture to :func:`build_current_workcell_spec`: a small
``interface_panel`` on the tabletop, within reach of the left arm. Its top face
carries four operable elements (three spring-returned push buttons and one
friction-held slide switch) and three lamps. What each element does is hidden
in :data:`_WIRING`; capability discovery has to find it out by acting on the
elements and watching the lamps. Nothing public in this module (candidates,
names, geometry) states an element's type or wiring.

Frames
------
Panel frame (body ``interface_panel``): origin at the centre of the housing's
bottom face, on the tabletop; ``+z`` is the housing's outward normal (world
up), ``+x`` is the long axis, parallel to the table's long edge and pointing
away from the left arm's base, and ``+y`` points toward the table edge the arms
are clamped to. Elements sit in one row along ``+x`` (``element_1`` has the
lowest panel-x and is nearest the left base); lamps sit in a second row nearer
that table edge, and ``panel_cam`` looks back at them from beyond it, low
enough to see under a pressing gripper's camera mount. Rendered lamp readings
report a lamp the arm does hide as ``None`` rather than guessing.

Tool frame (site ``<arm>_press_tip`` on body ``<arm>_gripper``): the distal
point of the fixed jaw's collision geometry along the jaw axis: 6.1 mm further
out than, and 2 mm beside, the fixed-jaw tip-sphere cluster that
``grasp._jaw_tip_point`` averages.
``+z`` points out of the tip (the gripper body's ``-z``), ``+x`` is the gripper
body's ``+x`` (from the fixed jaw toward the moving jaw) and ``+y`` is the
gripper body's ``-y``. A downward press has the site's ``+z`` along world
``-z``; no arm collision geometry within 12 mm of the site's z axis extends
past its ``z = 0`` plane (the closed moving jaw ends 2 mm short of it).

Authority: simulation only. Nothing here touches a camera, serial port or
physical motion.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple

import mujoco
import numpy as np

from ..current_workcell import (
    ROBOT_JOINTS,
    build_current_workcell_spec,
    initialize_robot_poses,
)
from .spec import InterfaceCandidate
from .types import JointState

CAPABILITY_LAB_ID = "capability_lab_v1"
LAB_ARMS = ("left", "right")
ARM_JOINTS = ROBOT_JOINTS[:5]
GRIPPER_JOINT = ROBOT_JOINTS[5]

# Gripper command that closes the jaw (lower values close it): just inside the
# lower joint limit (-0.1745 rad), so the servo holds the jaw without leaning
# on the limit. Closed, the moving jaw's collision mesh ends 2 mm behind the
# press tip and 4-12 mm to its side (tool +x), so at full button travel it
# stays >= 8 mm above the housing; it may touch the pressed element itself.
GRIPPER_CLOSED_RAD = -0.17

# Left-arm start pose. The canonical parked pose (initialize_robot_poses) sinks
# the left gripper's camera box (left_camera_box2) 11.8 mm into brown_pawn_e2,
# so every reset starts the left arm here instead, whichever arm the lab
# drives. Derived from park by turning the pan toward the panel and raising the
# arm (pan -0.2233 -> -1.5, shoulder_lift 0.6556 -> -0.5, elbow_flex -0.5257 ->
# 0.4, wrist_flex 0.7046 -> 1.2, wrist_roll 1.9648 -> 0.8, gripper closed).
# The press tip then sits at about world (0.163, 0.801, 0.895): over the
# panel's board side, 7.4 cm above the press surfaces. The arm is >= 3.9 cm
# from everything but its own mount clamp (2.4 cm, fixed by the base), also
# under +/-0.1 rad of joint noise, and a straight joint-space move from here to
# 3 cm above any element is contact-free. The wrist roll matters: IK seeded
# from park's roll (~1.9) presses element_1 with the camera mount jammed into
# the arm's own shoulder; seeded from 0.8 it does not. The right arm keeps its
# collision-free park pose.
READY_POSE_LEFT: Mapping[str, float] = MappingProxyType(
    {
        "left_shoulder_pan": -1.5,
        "left_shoulder_lift": -0.5,
        "left_elbow_flex": 0.4,
        "left_wrist_flex": 1.2,
        "left_wrist_roll": 0.8,
        "left_gripper": GRIPPER_CLOSED_RAD,
    }
)

PRESS_TIP_LOCAL_POS = (-0.0101, 0.0, -0.1048)
PRESS_TIP_LOCAL_QUAT = (0.0, 1.0, 0.0, 0.0)  # 180 deg about the gripper's x

PANEL_BODY = "interface_panel"
PANEL_CAMERA = "panel_cam"
# Chosen pose (world). The suggested start (0.22, 0.74) is 0.29 m from the left
# base, beyond the SO-101's reach with a vertical tool; nearer points on that
# bearing overlap the fiducial sheet. This pose sits in the strip between the
# sheet and the table edge (>= 1.9 cm from the sheet, >= 2.2 cm from the edge,
# >= 15 cm from the board), with press points 0.12-0.21 m from the left base.
PANEL_CENTER_XY_M = (0.135, 0.835)
PANEL_YAW_RAD = -0.3558  # long axis parallel to the table's long edge
HOUSING_HALF_SIZE_M = (0.065, 0.04, 0.0125)
# Element centres along panel x: buttons 3 cm apart, and the switch's travel
# centre 3.8 cm past the last button so its press surface stays >= 3 cm from
# every button anywhere in its +/-8 mm travel.
ELEMENT_X_M = (-0.05, -0.02, 0.01, 0.048)
ELEMENT_ROW_Y_M = -0.012
LAMP_ROW_Y_M = 0.026
LAMP_PITCH_M = 0.03
LAMP_RADIUS_M = 0.006
LAMP_HALF_HEIGHT_M = 0.0015

BUTTON_CAP_RADIUS_M = 0.009
BUTTON_CAP_HALF_HEIGHT_M = 0.008
BUTTON_PROTRUSION_M = 0.012
BUTTON_TRAVEL_M = 0.006
BUTTON_MASS_KG = 0.01
BUTTON_STIFFNESS_N_PER_M = 300.0
BUTTON_SPRINGREF_M = 0.004  # preload against the top stop: 1.2 N at rest
BUTTON_DAMPING_NS_PER_M = 6.0
BUTTON_ARMATURE_KG = 0.1

SWITCH_HALF_SIZE_M = (0.005, 0.007, 0.006)
SWITCH_TRAVEL_M = 0.008
SWITCH_MASS_KG = 0.01
SWITCH_FRICTIONLOSS_N = 1.5
SWITCH_DAMPING_NS_PER_M = 2.0
SWITCH_ARMATURE_KG = 0.1

# Element travel stops: the stiffest stable soft limit at the 5 ms timestep
# (time constant 2 * timestep). The button's spring preload then sits it
# within ~0.05 mm of its top stop, and 5 N over-travel moves it ~0.1 mm.
ELEMENT_LIMIT_SOLREF = (0.01, 1.0)
ELEMENT_LIMIT_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)

LAMPS = ("lamp_a", "lamp_b", "lamp_c")
LAMP_OFF_RGBA = (0.16, 0.16, 0.16, 1.0)
LAMP_ON_RGBA = {
    "lamp_a": (1.0, 0.12, 0.08, 1.0),
    "lamp_b": (0.12, 1.0, 0.18, 1.0),
    "lamp_c": (1.0, 0.78, 0.05, 1.0),
}
LAMP_BRIGHTNESS_THRESHOLD = 0.6  # measured: off 0.29, on 1.00
LAMP_GEOM_GROUP = 1  # only the lamps use group 1, so it renders them alone
LAMP_MIN_VISIBLE_FRACTION = 0.5

PERTURBATION_KEYS = ("panel_xy_m", "start_joint_rad", "initial_lamp_state_random")

ELEMENT_COUNT = len(ELEMENT_X_M)
_ELEMENT_KINDS = ("button", "button", "button", "switch")

# Hidden wiring: element index -> (behaviour, lamp). Private on purpose.
_WIRING: dict[int, tuple[str, str | None]] = {
    1: ("momentary", "lamp_a"),
    2: ("toggle", "lamp_b"),
    3: ("none", None),
    4: ("switch", "lamp_c"),
}
_PRESS_ON_FRACTION = 0.5
_TOGGLE_REARM_FRACTION = 0.25
_SWITCH_ON_FRACTION = 0.4


def element_body_name(index: int) -> str:
    return f"panel_element_{index}"


def element_joint_name(index: int) -> str:
    return f"panel_element_{index}_joint"


def element_geom_name(index: int) -> str:
    return f"panel_element_{index}_geom"


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def _look_at_quat(eye: np.ndarray, target: np.ndarray) -> list[float]:
    """Quaternion of a MuJoCo camera at ``eye`` looking at ``target`` (z up)."""

    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross(np.array([0.0, 0.0, 1.0]), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([right, up, back]).ravel())
    return quat.tolist()


def _table_top_z(spec: mujoco.MjSpec) -> float:
    top = spec.geom("tabletop")
    return float(top.parent.pos[2] + top.pos[2] + top.size[2])


def build_capability_lab_spec() -> mujoco.MjSpec:
    """Canonical workcell plus the interface panel, its camera and tool sites."""

    spec = build_current_workcell_spec()
    for arm in LAB_ARMS:
        spec.body(f"{arm}_gripper").add_site(
            name=f"{arm}_press_tip",
            pos=list(PRESS_TIP_LOCAL_POS),
            quat=list(PRESS_TIP_LOCAL_QUAT),
            size=[0.002, 0.0, 0.0],
            rgba=[0.1, 0.6, 1.0, 0.6],
            group=4,
        )

    lamp_material = spec.add_material(name="panel_lamp_material")
    lamp_material.emission = 1.0
    lamp_material.specular = 0.0

    hx, hy, hz = HOUSING_HALF_SIZE_M
    top_z = 2.0 * hz
    panel = spec.worldbody.add_body(
        name=PANEL_BODY,
        pos=[PANEL_CENTER_XY_M[0], PANEL_CENTER_XY_M[1], _table_top_z(spec)],
        quat=_yaw_quat(PANEL_YAW_RAD),
    )
    panel.add_geom(
        name="panel_housing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, hz],
        pos=[0.0, 0.0, hz],
        rgba=[0.32, 0.34, 0.38, 1.0],
    )
    for index, x in enumerate(ELEMENT_X_M, start=1):
        body = panel.add_body(
            name=element_body_name(index), pos=[x, ELEMENT_ROW_Y_M, top_z]
        )
        # The panel is welded to the world, so MuJoCo's parent/child filter
        # does not apply; the element sits in its housing recess by design.
        spec.add_exclude(bodyname1=PANEL_BODY, bodyname2=element_body_name(index))
        if _ELEMENT_KINDS[index - 1] == "button":
            body.add_joint(
                name=element_joint_name(index),
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=[0.0, 0.0, 1.0],
                limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                range=[-BUTTON_TRAVEL_M, 0.0],
                stiffness=BUTTON_STIFFNESS_N_PER_M,
                springref=BUTTON_SPRINGREF_M,
                damping=BUTTON_DAMPING_NS_PER_M,
                armature=BUTTON_ARMATURE_KG,
                solref_limit=list(ELEMENT_LIMIT_SOLREF),
                solimp_limit=list(ELEMENT_LIMIT_SOLIMP),
            )
            body.add_geom(
                name=element_geom_name(index),
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[BUTTON_CAP_RADIUS_M, BUTTON_CAP_HALF_HEIGHT_M, 0.0],
                pos=[0.0, 0.0, BUTTON_PROTRUSION_M - BUTTON_CAP_HALF_HEIGHT_M],
                mass=BUTTON_MASS_KG,
                rgba=[0.85, 0.85, 0.82, 1.0],
            )
        else:
            body.add_joint(
                name=element_joint_name(index),
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=[1.0, 0.0, 0.0],
                limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                range=[-SWITCH_TRAVEL_M, SWITCH_TRAVEL_M],
                frictionloss=SWITCH_FRICTIONLOSS_N,
                damping=SWITCH_DAMPING_NS_PER_M,
                armature=SWITCH_ARMATURE_KG,
                solref_limit=list(ELEMENT_LIMIT_SOLREF),
                solimp_limit=list(ELEMENT_LIMIT_SOLIMP),
            )
            body.add_geom(
                name=element_geom_name(index),
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=list(SWITCH_HALF_SIZE_M),
                pos=[0.0, 0.0, SWITCH_HALF_SIZE_M[2]],
                mass=SWITCH_MASS_KG,
                rgba=[0.85, 0.85, 0.82, 1.0],
            )
    for offset, lamp in zip((-1, 0, 1), LAMPS):
        panel.add_geom(
            name=lamp,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[LAMP_RADIUS_M, LAMP_HALF_HEIGHT_M, 0.0],
            pos=[offset * LAMP_PITCH_M, LAMP_ROW_Y_M, top_z + LAMP_HALF_HEIGHT_M],
            rgba=list(LAMP_OFF_RGBA),
            material="panel_lamp_material",
            group=LAMP_GEOM_GROUP,
            contype=0,
            conaffinity=0,
        )
    # Low (36 deg) view from beyond the table edge: a pressing gripper's camera
    # mount hangs >= 4 cm above the lamp row, and this view looks under it.
    eye = np.array([0.0, 0.22, 0.18])
    target = np.array([0.0, 0.01, top_z + 0.002])
    panel.add_camera(
        name=PANEL_CAMERA, pos=eye.tolist(), quat=_look_at_quat(eye, target), fovy=40.0
    )
    return spec


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise KeyError(f"capability lab model has no {kind.name} named {name!r}")
    return int(index)


class ContactPair(NamedTuple):
    """One disallowed arm contact pair: deepest distance (negative is
    penetration) and summed normal force over its contact points."""

    distance_m: float
    normal_force_n: float


def _validated_perturbations(
    perturbations: Mapping[str, float] | None,
) -> dict[str, float]:
    values = dict(perturbations or {})
    unknown = sorted(set(values) - set(PERTURBATION_KEYS))
    if unknown:
        raise ValueError(
            f"unknown perturbation(s) {unknown}; expected a subset of {PERTURBATION_KEYS}"
        )
    out: dict[str, float] = {}
    for key, value in values.items():
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"perturbation {key} must be finite and >= 0, got {value!r}")
        out[key] = number
    return out


class _PanelLogic:
    """The hidden controller behind the lamps. Reads element joint positions."""

    def __init__(self) -> None:
        self.lamps = {lamp: False for lamp in LAMPS}
        self._armed = {index: True for index in _WIRING}

    def reset(self, fractions: Mapping[int, float], lamps: Mapping[str, bool]) -> None:
        self.lamps = {lamp: bool(lamps.get(lamp, False)) for lamp in LAMPS}
        self._armed = {
            index: fractions[index] < _TOGGLE_REARM_FRACTION for index in _WIRING
        }
        self.update(fractions)

    def update(self, fractions: Mapping[int, float]) -> None:
        for index, (behaviour, lamp) in _WIRING.items():
            value = fractions[index]
            if behaviour == "momentary":
                self.lamps[lamp] = value > _PRESS_ON_FRACTION
            elif behaviour == "toggle":
                if self._armed[index] and value > _PRESS_ON_FRACTION:
                    self.lamps[lamp] = not self.lamps[lamp]
                    self._armed[index] = False
                elif not self._armed[index] and value < _TOGGLE_REARM_FRACTION:
                    self._armed[index] = True
            elif behaviour == "switch":
                if value > _SWITCH_ON_FRACTION:
                    self.lamps[lamp] = True
                elif value < -_SWITCH_ON_FRACTION:
                    self.lamps[lamp] = False


class CapabilityLab:
    """One compiled capability-lab scene driven for a single arm.

    ``model`` and ``data`` are public so planners and tests can inspect the
    scene. Callers advance time through :meth:`step` so the hidden panel logic
    and lamp colours stay current. ``joint_names`` are the lab arm's five arm
    joints then its gripper (prefixed); ``joint_limits`` is their (6, 2) joint
    range array; ``tool_site`` names the arm's press-tip site.
    """

    def __init__(self, *, arm: str = "left") -> None:
        if arm not in LAB_ARMS:
            raise ValueError(f"arm must be one of {LAB_ARMS}, got {arm!r}")
        self.arm = arm
        self.model = build_capability_lab_spec().compile()
        self.data = mujoco.MjData(self.model)
        model = self.model
        Obj = mujoco.mjtObj

        self.joint_names = tuple(f"{arm}_{joint}" for joint in ROBOT_JOINTS)
        joint_ids = [_id(model, Obj.mjOBJ_JOINT, name) for name in self.joint_names]
        self._qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self._dof_adr = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self._actuator_ids = np.array(
            [_id(model, Obj.mjOBJ_ACTUATOR, name) for name in self.joint_names]
        )
        self.joint_limits = np.array(model.jnt_range[joint_ids], dtype=float)
        self.tool_site = f"{arm}_press_tip"
        self._tool_site_id = _id(model, Obj.mjOBJ_SITE, self.tool_site)

        self._panel_body = _id(model, Obj.mjOBJ_BODY, PANEL_BODY)
        self._panel_nominal_pos = np.array(model.body_pos[self._panel_body])
        self._element_geoms = tuple(
            _id(model, Obj.mjOBJ_GEOM, element_geom_name(i))
            for i in range(1, ELEMENT_COUNT + 1)
        )
        self._element_qpos_adr = tuple(
            int(model.jnt_qposadr[_id(model, Obj.mjOBJ_JOINT, element_joint_name(i))])
            for i in range(1, ELEMENT_COUNT + 1)
        )
        self._lamp_geoms = {lamp: _id(model, Obj.mjOBJ_GEOM, lamp) for lamp in LAMPS}
        self._camera_id = _id(model, Obj.mjOBJ_CAMERA, PANEL_CAMERA)

        base = _id(model, Obj.mjOBJ_BODY, f"{arm}_base")
        self._arm_bodies = frozenset(
            body for body in range(model.nbody) if _is_descendant(model, body, base)
        )
        self._logic = _PanelLogic()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(
        self,
        seed: int | None = None,
        perturbations: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Restore the start state, apply seeded perturbations, return ``observe()``.

        Start state: the canonical park pose with the left arm moved to
        :data:`READY_POSE_LEFT`, the lab arm's gripper closed, buttons up, the
        switch at its ``-x`` end and every lamp off. Perturbations (any subset
        of :data:`PERTURBATION_KEYS`, each a non-negative magnitude) are drawn
        from ``numpy.random.default_rng(seed)``: ``panel_xy_m`` shifts the panel
        uniformly in world x and y, ``start_joint_rad`` adds uniform noise to
        the lab arm's five joints (clipped to their ranges), and a positive
        ``initial_lamp_state_random`` randomizes the toggle state and the
        switch position (``lamp_c`` follows the switch outside its hysteresis
        band and is random inside it).
        """

        values = _validated_perturbations(perturbations)
        model, data = self.model, self.data
        model.body_pos[self._panel_body] = self._panel_nominal_pos
        mujoco.mj_resetData(model, data)
        initialize_robot_poses(model, data)
        for joint, value in READY_POSE_LEFT.items():
            self._set_joint(joint, value)
        self._set_joint(f"{self.arm}_{GRIPPER_JOINT}", GRIPPER_CLOSED_RAD)
        switch_adr = self._element_qpos_adr[ELEMENT_COUNT - 1]
        data.qpos[switch_adr] = -SWITCH_TRAVEL_M
        lamps = {lamp: False for lamp in LAMPS}

        rng = np.random.default_rng(seed)
        if "panel_xy_m" in values:
            offset = rng.uniform(-values["panel_xy_m"], values["panel_xy_m"], size=2)
            model.body_pos[self._panel_body, :2] = self._panel_nominal_pos[:2] + offset
        if "start_joint_rad" in values:
            noise = rng.uniform(
                -values["start_joint_rad"], values["start_joint_rad"], size=len(ARM_JOINTS)
            )
            adr = self._qpos_adr[: len(ARM_JOINTS)]
            limits = self.joint_limits[: len(ARM_JOINTS)]
            q = np.clip(data.qpos[adr] + noise, limits[:, 0], limits[:, 1])
            data.qpos[adr] = q
            data.ctrl[self._actuator_ids[: len(ARM_JOINTS)]] = q
        if values.get("initial_lamp_state_random", 0.0) > 0.0:
            lamps["lamp_b"] = bool(rng.random() < 0.5)
            data.qpos[switch_adr] = rng.uniform(-SWITCH_TRAVEL_M, SWITCH_TRAVEL_M)
            lamps["lamp_c"] = bool(rng.random() < 0.5)

        mujoco.mj_forward(model, data)
        self._logic.reset(self._element_fractions(), lamps)
        self._apply_lamp_colours()
        return self.observe()

    def step(self, n: int = 1) -> None:
        """Advance physics ``n`` steps, updating the panel logic after each."""

        for _ in range(int(n)):
            mujoco.mj_step(self.model, self.data)
            self._logic.update(self._element_fractions())
            self._apply_lamp_colours()

    # ---------------------------------------------------------------- reading
    def lamp_states(self) -> dict[str, bool]:
        return dict(self._logic.lamps)

    def joint_state(self) -> JointState:
        data = self.data
        return JointState(
            name=self.joint_names,
            position=tuple(data.qpos[self._qpos_adr]),
            velocity=tuple(data.qvel[self._dof_adr]),
            stamp_s=float(data.time),
        )

    def observe(self) -> dict[str, Any]:
        observation: dict[str, Any] = self.lamp_states()
        observation["joint_state"] = self.joint_state()
        return observation

    def observe_rendered(
        self, renderer: mujoco.Renderer | None = None
    ) -> dict[str, bool | None]:
        """Read each lamp from the ``panel_cam`` image alone.

        Returns ``True`` / ``False`` per lamp, or ``None`` when the lamp is
        hidden: fewer than :data:`LAMP_MIN_VISIBLE_FRACTION` of the pixels the
        lamp covers with nothing else drawn still show that lamp in the full
        scene (segmentation rendering decides which pixels are lamp). A visible
        lamp is on when the mean per-pixel max channel over its visible pixels,
        one-pixel-eroded to drop blended edges, exceeds
        :data:`LAMP_BRIGHTNESS_THRESHOLD`. Pixels of whatever hides a lamp
        never count. A caller-supplied renderer is left in colour mode.
        """

        own = renderer is None
        if own:
            renderer = mujoco.Renderer(self.model, 240, 320)
        try:
            renderer.disable_depth_rendering()
            renderer.disable_segmentation_rendering()
            renderer.update_scene(self.data, camera=PANEL_CAMERA)
            image = renderer.render()
            renderer.enable_segmentation_rendering()
            try:
                segments = renderer.render()
                lamps_only = mujoco.MjvOption()
                lamps_only.geomgroup[:] = 0
                lamps_only.geomgroup[LAMP_GEOM_GROUP] = 1
                renderer.update_scene(
                    self.data, camera=PANEL_CAMERA, scene_option=lamps_only
                )
                unoccluded = renderer.render()
            finally:
                renderer.disable_segmentation_rendering()
        finally:
            if own:
                renderer.close()
        return {
            lamp: self._read_lamp(image, segments, unoccluded, lamp) for lamp in LAMPS
        }

    def interface_candidates(self) -> tuple[InterfaceCandidate, ...]:
        """The four elements, ``element_1`` ... in increasing panel-x order."""

        data = self.data
        rotation = data.xmat[self._panel_body].reshape(3, 3)
        normal = rotation[:, 2]
        origin = data.xpos[self._panel_body]
        candidates = []
        for geom in self._element_geoms:
            half_height, extent = self._surface_extent(geom)
            centre = data.geom_xpos[geom] + normal * half_height
            candidates.append((float(rotation[:, 0] @ (centre - origin)), centre, extent))
        candidates.sort(key=lambda item: item[0])
        return tuple(
            InterfaceCandidate(
                element_id=f"element_{index}",
                position=tuple(float(v) for v in centre),
                normal=tuple(float(v) for v in normal),
                extent_m=extent,
                source="fixture_geometry",
            )
            for index, (_, centre, extent) in enumerate(candidates, start=1)
        )

    def tangent_axes(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The panel's in-plane unit axes in the world frame, long axis first."""

        rotation = self.data.xmat[self._panel_body].reshape(3, 3)
        return (
            tuple(float(v) for v in rotation[:, 0]),
            tuple(float(v) for v in rotation[:, 1]),
        )

    def disallowed_contacts(self) -> list[str]:
        """Contacts between the lab arm and anything but an operable element.

        Each is named ``"<arm geom>|<other geom>"``; unnamed geoms appear as
        ``"<body>/geom<id>"``. Arm self-contacts are not included.
        """

        return list(self.disallowed_contact_pairs())

    def disallowed_contact_pairs(self) -> dict[str, ContactPair]:
        """:meth:`disallowed_contacts` mapped to each pair's deepest contact
        distance and total normal force."""

        model, data = self.model, self.data
        pairs: dict[str, ContactPair] = {}
        wrench = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            in_arm_1 = int(model.geom_bodyid[contact.geom1]) in self._arm_bodies
            in_arm_2 = int(model.geom_bodyid[contact.geom2]) in self._arm_bodies
            if in_arm_1 == in_arm_2:
                continue  # arm self-contact, or not the arm at all
            arm_geom, other = (
                (contact.geom1, contact.geom2) if in_arm_1 else (contact.geom2, contact.geom1)
            )
            if other in self._element_geoms:
                continue
            name = f"{_geom_label(model, arm_geom)}|{_geom_label(model, other)}"
            mujoco.mj_contactForce(model, data, index, wrench)
            previous = pairs.get(name, ContactPair(math.inf, 0.0))
            pairs[name] = ContactPair(
                min(previous.distance_m, float(contact.dist)),
                previous.normal_force_n + float(wrench[0]),
            )
        return pairs

    def tool_position(self) -> np.ndarray:
        return np.array(self.data.site_xpos[self._tool_site_id])

    # ---------------------------------------------------------------- driving
    def command(self) -> np.ndarray:
        """Current position-actuator commands for ``joint_names``."""

        return np.array(self.data.ctrl[self._actuator_ids])

    def set_command(self, positions: np.ndarray) -> None:
        self.data.ctrl[self._actuator_ids] = np.asarray(positions, dtype=float)

    # -------------------------------------------------------------- internals
    def _set_joint(self, name: str, value: float) -> None:
        model = self.model
        joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        self.data.qpos[model.jnt_qposadr[joint]] = value
        self.data.ctrl[_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)] = value

    def _element_fractions(self) -> dict[int, float]:
        qpos = self.data.qpos
        fractions = {}
        for index, adr in enumerate(self._element_qpos_adr, start=1):
            if _ELEMENT_KINDS[index - 1] == "button":
                fractions[index] = float(-qpos[adr] / BUTTON_TRAVEL_M)
            else:
                fractions[index] = float(qpos[adr] / SWITCH_TRAVEL_M)
        return fractions

    def _apply_lamp_colours(self) -> None:
        for lamp, geom in self._lamp_geoms.items():
            rgba = LAMP_ON_RGBA[lamp] if self._logic.lamps[lamp] else LAMP_OFF_RGBA
            self.model.geom_rgba[geom] = rgba

    def _surface_extent(self, geom: int) -> tuple[float, float]:
        size = self.model.geom_size[geom]
        if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            return float(size[1]), float(size[0])
        return float(size[2]), float(max(size[0], size[1]))

    def _read_lamp(
        self,
        image: np.ndarray,
        segments: np.ndarray,
        unoccluded: np.ndarray,
        lamp: str,
    ) -> bool | None:
        geom = self._lamp_geoms[lamp]
        expected = _segment_mask(unoccluded, geom)
        visible = _segment_mask(segments, geom)
        if not expected.any() or visible.sum() < LAMP_MIN_VISIBLE_FRACTION * expected.sum():
            return None
        core = _erode(visible)
        pixels = image[core if core.sum() >= 4 else visible]
        return bool(pixels.max(axis=1).mean() / 255.0 > LAMP_BRIGHTNESS_THRESHOLD)


def _segment_mask(segments: np.ndarray, geom: int) -> np.ndarray:
    return (segments[..., 0] == geom) & (segments[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)


def _erode(mask: np.ndarray) -> np.ndarray:
    core = mask.copy()
    core[1:, :] &= mask[:-1, :]
    core[:-1, :] &= mask[1:, :]
    core[:, 1:] &= mask[:, :-1]
    core[:, :-1] &= mask[:, 1:]
    return core


def _is_descendant(model: mujoco.MjModel, body: int, ancestor: int) -> bool:
    while body != ancestor:
        if body == 0:
            return False
        body = int(model.body_parentid[body])
    return True


def _geom_label(model: mujoco.MjModel, geom: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    if name:
        return name
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom]))
    return f"{body}/geom{geom}"


__all__ = [
    "CAPABILITY_LAB_ID",
    "CapabilityLab",
    "ContactPair",
    "GRIPPER_CLOSED_RAD",
    "LAMPS",
    "PANEL_BODY",
    "PANEL_CAMERA",
    "PERTURBATION_KEYS",
    "READY_POSE_LEFT",
    "build_capability_lab_spec",
]
