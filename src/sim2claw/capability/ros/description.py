"""SO-101 robot description and MoveIt 2 configuration generated from MuJoCo.

Everything here is derived from a compiled :class:`mujoco.MjModel` of the
workcell, so MoveIt plans against the same kinematics the simulator runs:

* :func:`export_urdf` writes the kinematic chain of one arm, ``<arm>_base``
  through the gripper and its moving jaw, with joint origins, axes and limits
  read from the compiled model. Joint and link names keep the workcell's
  ``<arm>_`` prefix so MoveIt trajectories map 1:1 onto MuJoCo joints. The
  base hangs from a ``world`` link at its MuJoCo world pose, so planning
  happens in MuJoCo world coordinates. A fixed ``tool_link`` sits at the tool
  site (``<arm>_press_tip`` when the model has it, else
  ``<arm>_gripperframe``), oriented so that its ``+z`` axis is the MuJoCo
  planner's tool axis (:class:`sim2claw.capability.planning.kinematics.ArmKinematics`:
  the press tip's ``+z``; for the ``gripperframe`` fallback the site's ``+x``,
  the direction the gripper points). An ``approach_axis`` refers to it.
* Geometry is a primitive approximation of the MuJoCo *collision* geoms
  (``contype`` or ``conaffinity`` non-zero): boxes, spheres and cylinders are
  kept, a capsule becomes a cylinder plus two end spheres, an ellipsoid and a
  mesh become their bounding boxes. Visual and collision geometry are the
  same primitives; no mesh files are referenced.
* :func:`export_srdf` declares the ``<arm>_arm`` chain group, a ``parked``
  group state from :func:`sim2claw.scene.initialize_robot_poses` and a
  disabled-collision list computed by sampling random in-limit configurations
  in MuJoCo.
* :func:`write_moveit_config` writes a planning-only MoveIt configuration
  (no trajectory execution, no controllers).
* :func:`planning_scene_objects` converts every collision geom that is not
  part of the planned arm (table, board, pieces, fixtures, the other arm) to
  MoveIt collision-object primitives in world coordinates.

This module only reads the model. It has no ROS dependency; the generated
files are consumed by ``ros2/launch_moveit.sh`` inside the pixi environment.
Command line: ``python -m sim2claw.capability.ros.description --workcell lab
--arm left --out ros2/generated/lab-left``. ``--workcell lab`` (the default)
is the capability lab (:func:`sim2claw.capability.lab.build_capability_lab_spec`:
tool site ``<arm>_press_tip``, interface panel in the scene); ``canonical`` is
:func:`sim2claw.current_workcell.build_current_workcell_spec` (tool site
``<arm>_gripperframe``). The MuJoCo planner and MoveIt must be given the same
workcell: :class:`~sim2claw.capability.planning.moveit_planner.MoveItPlanner`
refuses a model whose tool site or URDF differs from the bridge's.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
TOOL_LINK = "tool_link"
WORLD_LINK = "world"
TOOL_SITES = ("press_tip", "gripperframe")
DEFAULT_MAX_VELOCITY = 1.0  # rad/s, matches the MuJoCo planner's default
DEFAULT_MAX_ACCELERATION = 3.0  # rad/s^2
DEFAULT_COLLISION_SAMPLES = 10000
PLANNER_CONFIG = "RRTConnectkConfigDefault"
WORKCELLS = ("lab", "canonical")

_GEOM = mujoco.mjtGeom
_BODY = mujoco.mjtObj.mjOBJ_BODY
_JOINT = mujoco.mjtObj.mjOBJ_JOINT
_SITE = mujoco.mjtObj.mjOBJ_SITE
_GEOMOBJ = mujoco.mjtObj.mjOBJ_GEOM


# --------------------------------------------------------------------------
# small rigid-transform helpers (4x4 homogeneous matrices)


def _quat_to_mat(quat_wxyz: Sequence[float]) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat_wxyz, dtype=float))
    return out.reshape(3, 3)


def _mat_to_quat_xyzw(rot: np.ndarray) -> list[float]:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(rot, dtype=float).reshape(9))
    quat /= np.linalg.norm(quat)
    w, x, y, z = (float(v) for v in quat)
    return [x, y, z, w]


def _tf(pos: Sequence[float] = (0.0, 0.0, 0.0), rot: np.ndarray | None = None) -> np.ndarray:
    out = np.eye(4)
    if rot is not None:
        out[:3, :3] = rot
    out[:3, 3] = np.asarray(pos, dtype=float)
    return out


def _tf_pq(pos: Sequence[float], quat_wxyz: Sequence[float]) -> np.ndarray:
    return _tf(pos, _quat_to_mat(quat_wxyz))


def _axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) * c + s * k + (1.0 - c) * np.outer(axis, axis)


def _inv(tf: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = tf[:3, :3].T
    out[:3, 3] = -tf[:3, :3].T @ tf[:3, 3]
    return out


def _rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """URDF fixed-axis roll/pitch/yaw with ``R = Rz(yaw) Ry(pitch) Rx(roll)``."""

    pitch = math.atan2(-rot[2, 0], math.hypot(rot[0, 0], rot[1, 0]))
    if math.cos(pitch) > 1e-9:
        roll = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(rot[1, 0], rot[0, 0])
    else:  # gimbal lock: put the whole rotation about z into yaw
        roll = 0.0
        yaw = math.atan2(-rot[0, 1], rot[1, 1])
    return roll, pitch, yaw


def _num(value: float) -> str:
    text = format(float(value), ".12g")
    return "0" if text in ("-0", "0", "-0.0") else text


def _vec(values: Sequence[float]) -> str:
    return " ".join(_num(v) for v in values)


def _origin(tf: np.ndarray) -> str:
    return f'<origin xyz="{_vec(tf[:3, 3])}" rpy="{_vec(_rpy(tf[:3, :3]))}"/>'


# --------------------------------------------------------------------------
# arm structure read from the compiled model


def _name(model: mujoco.MjModel, obj: mujoco.mjtObj, index: int) -> str:
    return mujoco.mj_id2name(model, obj, index) or ""


def _body_id(model: mujoco.MjModel, name: str) -> int:
    index = mujoco.mj_name2id(model, _BODY, name)
    if index < 0:
        raise ValueError(f"model has no body {name!r}")
    return index


def build_workcell_model(workcell: str = "lab") -> mujoco.MjModel:
    """Compile the named workcell (``"lab"`` or ``"canonical"``)."""

    if workcell == "lab":
        from sim2claw.capability.lab import build_capability_lab_spec

        return build_capability_lab_spec().compile()
    if workcell == "canonical":
        from sim2claw.current_workcell import build_current_workcell_spec

        return build_current_workcell_spec().compile()
    raise ValueError(f"workcell must be one of {WORKCELLS}, got {workcell!r}")


def urdf_sha256(model: mujoco.MjModel, arm: str = "left") -> str:
    """SHA-256 of :func:`export_urdf` -- identifies the robot MoveIt plans for."""

    return hashlib.sha256(export_urdf(model, arm).encode("utf-8")).hexdigest()


def tool_site_name(model: mujoco.MjModel, arm: str = "left") -> str:
    """``<arm>_press_tip`` when the model has it, else ``<arm>_gripperframe``.

    The same choice :class:`~sim2claw.capability.planning.kinematics.ArmKinematics`
    makes, so MoveIt and the MuJoCo planner share one tool point.
    """

    for suffix in TOOL_SITES:
        name = f"{arm}_{suffix}"
        if mujoco.mj_name2id(model, _SITE, name) >= 0:
            return name
    raise ValueError(f"model has no tool site for arm {arm!r} (tried {TOOL_SITES})")


def _rotation_z_to(axis: np.ndarray) -> np.ndarray:
    """The smallest rotation taking local ``+z`` onto unit ``axis``."""

    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, axis)
    sin = float(np.linalg.norm(cross))
    cos = float(z @ axis)
    if sin < 1e-12:
        return np.eye(3) if cos > 0 else _axis_angle((1.0, 0.0, 0.0), math.pi)
    return _axis_angle(cross / sin, math.atan2(sin, cos))


def _is_collision_geom(model: mujoco.MjModel, geom: int) -> bool:
    return bool(model.geom_contype[geom] or model.geom_conaffinity[geom])


class _ArmStructure:
    """URDF links of one arm: MuJoCo bodies with a hinge joint, plus the base.

    A jointless body is welded to its parent and merges into the parent's
    link. A link frame is its body frame shifted to the joint anchor
    (``jnt_pos``) so that the URDF joint rotates about the link origin.
    """

    def __init__(self, model: mujoco.MjModel, arm: str) -> None:
        self.model = model
        self.arm = arm
        self.base_body = _body_id(model, f"{arm}_base")
        if model.body_jntnum[self.base_body] != 0:
            raise ValueError(f"{arm}_base must be welded to its parent")
        bodies = [self.base_body]
        for body in range(self.base_body + 1, model.nbody):
            if model.body_parentid[body] in bodies:
                bodies.append(body)
        self.bodies = tuple(bodies)
        self.link_of_body: dict[int, str] = {}
        self.body_in_link: dict[int, np.ndarray] = {}
        self.links: list[str] = []  # tree order, parents first
        self.joints: list[dict[str, Any]] = []
        for body in self.bodies:
            name = _name(model, _BODY, body)
            if body == self.base_body:
                self.links.append(name)
                self.link_of_body[body] = name
                self.body_in_link[body] = np.eye(4)
                continue
            parent = int(model.body_parentid[body])
            to_parent = _tf_pq(model.body_pos[body], model.body_quat[body])
            jntnum = int(model.body_jntnum[body])
            if jntnum == 0:
                self.link_of_body[body] = self.link_of_body[parent]
                self.body_in_link[body] = self.body_in_link[parent] @ to_parent
                continue
            if jntnum != 1:
                raise ValueError(f"body {name!r} has {jntnum} joints; expected one hinge")
            joint = int(model.body_jntadr[body])
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"joint on body {name!r} is not a hinge")
            anchor = _tf(model.jnt_pos[joint])
            axis = np.asarray(model.jnt_axis[joint], dtype=float)
            # MuJoCo rotates a hinge by (qpos - qpos0); URDF rotates by q.
            ref = float(model.qpos0[model.jnt_qposadr[joint]])
            origin = self.body_in_link[parent] @ to_parent @ anchor
            if ref:
                origin = origin @ _tf(rot=_axis_angle(axis, -ref))
            self.links.append(name)
            self.link_of_body[body] = name
            self.body_in_link[body] = _inv(anchor)
            self.joints.append(
                {
                    "name": _name(model, _JOINT, joint),
                    "id": joint,
                    "parent": self.link_of_body[parent],
                    "child": name,
                    "origin": origin,
                    "axis": axis / np.linalg.norm(axis),
                    "range": tuple(float(v) for v in model.jnt_range[joint]),
                    "limited": bool(model.jnt_limited[joint]),
                }
            )
        self.arm_joint_names = tuple(f"{arm}_{j}" for j in ARM_JOINTS)
        self.gripper_joint_name = f"{arm}_{GRIPPER_JOINT}"
        names = [j["name"] for j in self.joints]
        missing = [n for n in (*self.arm_joint_names, self.gripper_joint_name) if n not in names]
        if missing:
            raise ValueError(f"arm {arm!r} is missing joints {missing}")
        from sim2claw.capability.planning.kinematics import ArmKinematics

        kinematics = ArmKinematics(model, arm)
        self.tool_site = kinematics.tool_site
        if self.tool_site != tool_site_name(model, arm):
            raise ValueError("tool site choice differs from ArmKinematics")
        site = mujoco.mj_name2id(model, _SITE, self.tool_site)
        site_body = int(model.site_bodyid[site])
        if site_body not in self.link_of_body:
            raise ValueError(f"tool site {self.tool_site!r} is not on arm {arm!r}")
        self.tool_parent = self.link_of_body[site_body]
        # tool_link +z is the MuJoCo planner's tool axis (site-local).
        self.tool_origin = (
            self.body_in_link[site_body]
            @ _tf_pq(model.site_pos[site], model.site_quat[site])
            @ _tf(rot=_rotation_z_to(np.asarray(kinematics.tool_axis_local, dtype=float)))
        )

    def joint(self, name: str) -> dict[str, Any]:
        for joint in self.joints:
            if joint["name"] == name:
                return joint
        raise KeyError(name)

    def link_geoms(self, link: str) -> list[tuple[int, np.ndarray]]:
        """Collision geoms of ``link`` with their pose in the link frame."""

        out = []
        for body in self.bodies:
            if self.link_of_body[body] != link:
                continue
            start = int(self.model.body_geomadr[body])
            for geom in range(start, start + int(self.model.body_geomnum[body])):
                if not _is_collision_geom(self.model, geom):
                    continue
                pose = self.body_in_link[body] @ _tf_pq(
                    self.model.geom_pos[geom], self.model.geom_quat[geom]
                )
                out.append((geom, pose))
        return out

    def links_with_geometry(self) -> list[str]:
        return [link for link in self.links if self.link_geoms(link)]


def _primitives(model: mujoco.MjModel, geom: int, pose: np.ndarray) -> list[dict[str, Any]]:
    """Primitive approximation of one geom at ``pose`` (4x4)."""

    kind = int(model.geom_type[geom])
    size = np.asarray(model.geom_size[geom], dtype=float)
    if kind == _GEOM.mjGEOM_BOX:
        return [{"type": "box", "dimensions": list(2.0 * size), "pose": pose}]
    if kind == _GEOM.mjGEOM_SPHERE:
        return [{"type": "sphere", "dimensions": [size[0]], "pose": pose}]
    if kind == _GEOM.mjGEOM_CYLINDER:
        return [{"type": "cylinder", "dimensions": [2.0 * size[1], size[0]], "pose": pose}]
    if kind == _GEOM.mjGEOM_CAPSULE:
        radius, half = size[0], size[1]
        return [
            {"type": "cylinder", "dimensions": [2.0 * half, radius], "pose": pose},
            {"type": "sphere", "dimensions": [radius], "pose": pose @ _tf((0, 0, half))},
            {"type": "sphere", "dimensions": [radius], "pose": pose @ _tf((0, 0, -half))},
        ]
    if kind == _GEOM.mjGEOM_ELLIPSOID:
        return [{"type": "box", "dimensions": list(2.0 * size), "pose": pose}]
    if kind == _GEOM.mjGEOM_PLANE:
        half_x = size[0] if size[0] > 0 else 10.0
        half_y = size[1] if size[1] > 0 else 10.0
        thickness = 0.02
        return [
            {
                "type": "box",
                "dimensions": [2.0 * half_x, 2.0 * half_y, thickness],
                "pose": pose @ _tf((0, 0, -thickness / 2.0)),
            }
        ]
    # mesh, hfield, sdf: bounding box in the geom frame
    aabb = np.asarray(model.geom_aabb[geom], dtype=float)
    return [{"type": "box", "dimensions": list(2.0 * aabb[3:]), "pose": pose @ _tf(aabb[:3])}]


def _geometry_xml(prims: list[dict[str, Any]]) -> str:
    out = []
    for prim in prims:
        dims = prim["dimensions"]
        if prim["type"] == "box":
            out.append(f'<box size="{_vec(dims)}"/>')
        elif prim["type"] == "sphere":
            out.append(f'<sphere radius="{_num(dims[0])}"/>')
        else:
            out.append(f'<cylinder radius="{_num(dims[1])}" length="{_num(dims[0])}"/>')
    return "".join(out)


# --------------------------------------------------------------------------
# public API


def export_urdf(model: mujoco.MjModel, arm: str = "left") -> str:
    """URDF of one arm (``world`` -> ``<arm>_base`` -> ... -> ``tool_link``)."""

    arm_s = _ArmStructure(model, arm)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    base_world = _tf(data.xpos[arm_s.base_body], data.xmat[arm_s.base_body].reshape(3, 3))
    base_name = arm_s.links[0]
    lines = [
        '<?xml version="1.0"?>',
        f"<!-- Generated by sim2claw.capability.ros.description from the compiled MuJoCo "
        f"model; arm {arm}, tool site {arm_s.tool_site}. Do not edit. -->",
        f'<robot name="sim2claw_so101_{arm}">',
        f'  <link name="{WORLD_LINK}"/>',
    ]
    for link in arm_s.links:
        lines.append(f'  <link name="{link}">')
        for geom, pose in arm_s.link_geoms(link):
            prims = _primitives(model, geom, pose)
            for index, prim in enumerate(prims):
                tag = f"{link}_g{geom}" + (f"_{index}" if len(prims) > 1 else "")
                body = f"{_origin(prim['pose'])}<geometry>{_geometry_xml([prim])}</geometry>"
                lines.append(f'    <visual name="{tag}">{body}</visual>')
                lines.append(f'    <collision name="{tag}">{body}</collision>')
        lines.append("  </link>")
    lines.append(f'  <link name="{TOOL_LINK}"/>')
    lines.append(
        f'  <joint name="{arm}_world_mount" type="fixed"><parent link="{WORLD_LINK}"/>'
        f'<child link="{base_name}"/>{_origin(base_world)}</joint>'
    )
    actuator_force = _actuator_force_limits(model)
    for joint in arm_s.joints:
        lower, upper = joint["range"]
        if not joint["limited"]:
            raise ValueError(f"joint {joint['name']!r} has no range; URDF needs limits")
        effort = actuator_force.get(joint["id"], 1.0)
        lines.append(
            f'  <joint name="{joint["name"]}" type="revolute">'
            f'<parent link="{joint["parent"]}"/><child link="{joint["child"]}"/>'
            f'{_origin(joint["origin"])}<axis xyz="{_vec(joint["axis"])}"/>'
            f'<limit lower="{_num(lower)}" upper="{_num(upper)}" '
            f'effort="{_num(effort)}" velocity="{_num(DEFAULT_MAX_VELOCITY)}"/></joint>'
        )
    lines.append(
        f'  <joint name="{arm}_tool_mount" type="fixed"><parent link="{arm_s.tool_parent}"/>'
        f'<child link="{TOOL_LINK}"/>{_origin(arm_s.tool_origin)}</joint>'
    )
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def _actuator_force_limits(model: mujoco.MjModel) -> dict[int, float]:
    out: dict[int, float] = {}
    for act in range(model.nu):
        if model.actuator_trntype[act] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        if not model.actuator_forcelimited[act]:
            continue
        joint = int(model.actuator_trnid[act, 0])
        out[joint] = float(np.max(np.abs(model.actuator_forcerange[act])))
    return out


def parked_configuration(model: mujoco.MjModel, arm: str = "left") -> dict[str, float]:
    """Arm and gripper joint values of the workcell's parked pose."""

    from sim2claw.scene import initialize_robot_poses

    data = mujoco.MjData(model)
    initialize_robot_poses(model, data)
    names = [f"{arm}_{j}" for j in (*ARM_JOINTS, GRIPPER_JOINT)]
    out = {}
    for name in names:
        joint = mujoco.mj_name2id(model, _JOINT, name)
        out[name] = float(data.qpos[model.jnt_qposadr[joint]])
    return out


def self_collision_statistics(
    model: mujoco.MjModel,
    arm: str = "left",
    *,
    samples: int = DEFAULT_COLLISION_SAMPLES,
    seed: int = 0,
) -> dict[tuple[str, str], int]:
    """Per link pair, the number of random in-limit configurations in contact.

    Runs MuJoCo collision detection on a private model copy in which only the
    arm's collision geoms are active and parent/child filtering is disabled,
    so every geometric overlap between two links is reported. All six arm
    joints (gripper included) are sampled uniformly within their limits.
    """

    if samples < 1:
        raise ValueError("samples must be positive")
    arm_s = _ArmStructure(model, arm)
    work = _private_model(model)
    work.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    arm_geoms = {g for link in arm_s.links for g, _ in arm_s.link_geoms(link)}
    for geom in range(work.ngeom):
        if geom in arm_geoms:
            work.geom_margin[geom] = 0.0
            work.geom_gap[geom] = 0.0
        else:
            work.geom_contype[geom] = 0
            work.geom_conaffinity[geom] = 0
    geom_link = {
        g: arm_s.link_of_body[int(model.geom_bodyid[g])] for g in arm_geoms
    }
    links = arm_s.links_with_geometry()
    counts = {pair: 0 for pair in itertools.combinations(sorted(links), 2)}
    joints = [arm_s.joint(n) for n in (*arm_s.arm_joint_names, arm_s.gripper_joint_name)]
    adrs = [int(model.jnt_qposadr[j["id"]]) for j in joints]
    lows = np.array([j["range"][0] for j in joints])
    highs = np.array([j["range"][1] for j in joints])
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(work)
    for _ in range(samples):
        data.qpos[adrs] = rng.uniform(lows, highs)
        mujoco.mj_kinematics(work, data)
        mujoco.mj_collision(work, data)
        seen = set()
        for index in range(data.ncon):
            contact = data.contact[index]
            a = geom_link.get(int(contact.geom1))
            b = geom_link.get(int(contact.geom2))
            if a is None or b is None or a == b:
                continue
            seen.add(tuple(sorted((a, b))))
        for pair in seen:
            counts[pair] += 1
    return counts


def _private_model(model: mujoco.MjModel) -> mujoco.MjModel:
    import copy

    return copy.deepcopy(model)


def disabled_collision_pairs(
    model: mujoco.MjModel,
    arm: str = "left",
    *,
    samples: int = DEFAULT_COLLISION_SAMPLES,
    seed: int = 0,
) -> list[tuple[str, str, str]]:
    """``(link1, link2, reason)`` for Adjacent, Always and Never pairs."""

    arm_s = _ArmStructure(model, arm)
    adjacent = {tuple(sorted((j["parent"], j["child"]))) for j in arm_s.joints}
    adjacent.add(tuple(sorted((WORLD_LINK, arm_s.links[0]))))
    adjacent.add(tuple(sorted((arm_s.tool_parent, TOOL_LINK))))
    counts = self_collision_statistics(model, arm, samples=samples, seed=seed)
    out: list[tuple[str, str, str]] = [(a, b, "Adjacent") for a, b in sorted(adjacent)]
    for (a, b), hits in sorted(counts.items()):
        if (a, b) in adjacent:
            continue
        if hits == samples:
            out.append((a, b, "Always"))
        elif hits == 0:
            out.append((a, b, "Never"))
    return out


def export_srdf(
    model: mujoco.MjModel,
    arm: str = "left",
    *,
    samples: int = DEFAULT_COLLISION_SAMPLES,
    seed: int = 0,
) -> str:
    """SRDF: the ``<arm>_arm`` chain group, ``parked`` state, disabled pairs."""

    arm_s = _ArmStructure(model, arm)
    group = f"{arm}_arm"
    parked = parked_configuration(model, arm)
    lines = [
        '<?xml version="1.0"?>',
        f"<!-- Generated by sim2claw.capability.ros.description; {samples} sampled "
        f"configurations, seed {seed}. Do not edit. -->",
        f'<robot name="sim2claw_so101_{arm}">',
        f'  <group name="{group}"><chain base_link="{arm_s.links[0]}" tip_link="{TOOL_LINK}"/></group>',
        f'  <group_state name="parked" group="{group}">',
    ]
    for name in arm_s.arm_joint_names:
        lines.append(f'    <joint name="{name}" value="{_num(parked[name])}"/>')
    lines.append("  </group_state>")
    for a, b, reason in disabled_collision_pairs(model, arm, samples=samples, seed=seed):
        lines.append(f'  <disable_collisions link1="{a}" link2="{b}" reason="{reason}"/>')
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def planning_scene_objects(
    model: mujoco.MjModel,
    arm: str = "left",
    *,
    data: mujoco.MjData | None = None,
) -> list[dict[str, Any]]:
    """MoveIt collision objects for every collision geom not on ``arm``.

    One object per MuJoCo body (its id is the body name; geoms on the world
    body become one object each, named after the geom). Poses come from
    ``data`` when given (its ``qpos``; the caller's ``data`` is not
    modified), else from the parked workcell
    (:func:`sim2claw.scene.initialize_robot_poses`). Each primitive is
    ``{"type": "box"|"sphere"|"cylinder", "dimensions": [...],
    "position": [x, y, z], "orientation_xyzw": [x, y, z, w], "geom": id}`` in
    the ``world`` frame with ``shape_msgs/SolidPrimitive`` dimensions
    (box: full extents; sphere: radius; cylinder: height, radius).
    """

    arm_s = _ArmStructure(model, arm)
    work = mujoco.MjData(model)
    if data is None:
        from sim2claw.scene import initialize_robot_poses

        initialize_robot_poses(model, work)
    else:
        work.qpos[:] = data.qpos
        work.mocap_pos[:] = data.mocap_pos
        work.mocap_quat[:] = data.mocap_quat
    mujoco.mj_kinematics(model, work)
    arm_bodies = set(arm_s.bodies)
    objects: dict[str, dict[str, Any]] = {}
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        if body in arm_bodies or not _is_collision_geom(model, geom):
            continue
        if body == 0:
            object_id = _name(model, _GEOMOBJ, geom) or f"world_geom_{geom}"
        else:
            object_id = _name(model, _BODY, body) or f"body_{body}"
        pose = _tf(work.geom_xpos[geom], work.geom_xmat[geom].reshape(3, 3))
        entry = objects.setdefault(
            object_id, {"id": object_id, "frame_id": WORLD_LINK, "body": body, "primitives": []}
        )
        for prim in _primitives(model, geom, pose):
            entry["primitives"].append(
                {
                    "type": prim["type"],
                    "dimensions": [float(v) for v in prim["dimensions"]],
                    "position": [float(v) for v in prim["pose"][:3, 3]],
                    "orientation_xyzw": _mat_to_quat_xyzw(prim["pose"][:3, :3]),
                    "geom": geom,
                }
            )
    return list(objects.values())


# --------------------------------------------------------------------------
# MoveIt configuration files


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = repr(value)
        return text if any(c in text for c in ".en") else text + ".0"
    if isinstance(value, str):
        return json.dumps(value)
    raise TypeError(f"unsupported YAML scalar {value!r}")


def to_yaml(mapping: Mapping[str, Any], indent: int = 0) -> str:
    """Minimal block-style YAML for ROS 2 parameter files.

    Strings are double-quoted (JSON escapes are valid YAML), floats keep a
    decimal point so ROS types them as doubles, and lists must be non-empty
    and homogeneous (ROS parameter arrays).
    """

    pad = "  " * indent
    out = []
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            out.append(f"{pad}{key}:")
            out.append(to_yaml(value, indent + 1).rstrip("\n"))
        elif isinstance(value, (list, tuple)):
            if not value:
                raise ValueError(f"empty list for {key!r}: ROS cannot type it")
            out.append(f"{pad}{key}: [{', '.join(_yaml_scalar(v) for v in value)}]")
        else:
            out.append(f"{pad}{key}: {_yaml_scalar(value)}")
    return "\n".join(out) + "\n"


def moveit_parameters(model: mujoco.MjModel, arm: str = "left") -> dict[str, dict[str, Any]]:
    """The planning-only MoveIt configuration as parameter dictionaries."""

    arm_s = _ArmStructure(model, arm)
    group = f"{arm}_arm"
    kinematics = {
        group: {
            "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
            "kinematics_solver_search_resolution": 0.005,
            "kinematics_solver_timeout": 0.05,
            # five joints: KDL solves position only; the tool axis is a constraint
            "position_only_ik": True,
        }
    }
    joint_limits = {
        "joint_limits": {
            name: {
                "has_velocity_limits": True,
                "max_velocity": DEFAULT_MAX_VELOCITY,
                "has_acceleration_limits": True,
                "max_acceleration": DEFAULT_MAX_ACCELERATION,
            }
            for name in (*arm_s.arm_joint_names, arm_s.gripper_joint_name)
        }
    }
    ompl = {
        "planning_plugins": ["ompl_interface/OMPLPlanner"],
        "request_adapters": [
            "default_planning_request_adapters/ResolveConstraintFrames",
            "default_planning_request_adapters/ValidateWorkspaceBounds",
            "default_planning_request_adapters/CheckStartStateBounds",
            "default_planning_request_adapters/CheckStartStateCollision",
        ],
        "response_adapters": [
            "default_planning_response_adapters/AddTimeOptimalParameterization",
            "default_planning_response_adapters/ValidateSolution",
        ],
        # Time-optimal parameterization: stay within 0.01 rad of the
        # collision-checked OMPL path and sample every 20 ms.
        "totg": {"path_tolerance": 0.01, "resample_dt": 0.02, "min_angle_change": 0.001},
        "planner_configs": {
            PLANNER_CONFIG: {"type": "geometric::RRTConnect", "range": 0.0},
            "RRTstarkConfigDefault": {
                "type": "geometric::RRTstar",
                "range": 0.0,
                "goal_bias": 0.05,
                "delay_collision_checking": 1,
            },
        },
        group: {
            "default_planner_config": PLANNER_CONFIG,
            "planner_configs": [PLANNER_CONFIG, "RRTstarkConfigDefault"],
            "projection_evaluator": f"joints({arm}_shoulder_pan,{arm}_shoulder_lift)",
            "longest_valid_segment_fraction": 0.002,
        },
    }
    controllers = {
        # Planning only: sim2claw never executes a trajectory through MoveIt.
        "allow_trajectory_execution": False,
        "moveit_manage_controllers": False,
    }
    return {
        "kinematics": kinematics,
        "joint_limits": joint_limits,
        "ompl_planning": ompl,
        "moveit_controllers": controllers,
    }


def write_moveit_config(
    model: mujoco.MjModel,
    out_dir: str | Path,
    arm: str = "left",
    *,
    samples: int = DEFAULT_COLLISION_SAMPLES,
    seed: int = 0,
    workcell: str = "",
    gripper_default: float | None = None,
) -> dict[str, Path]:
    """Write the planning-only MoveIt configuration for ``arm`` into ``out_dir``.

    Files: ``robot.urdf``, ``robot.srdf``, ``kinematics.yaml``,
    ``joint_limits.yaml``, ``ompl_planning.yaml``, ``moveit_controllers.yaml``
    (planning only: execution disabled, no controllers), the combined ROS 2
    parameter files ``move_group.yaml`` and ``robot_state_publisher.yaml``,
    and ``bridge.json`` (names the HTTP bridge needs, the tool site, the
    URDF SHA-256 and ``workcell``; ``gripper_default``, else the parked
    gripper, is the gripper value the bridge assumes until a scene sets it).
    Returns name -> path.
    """

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arm_s = _ArmStructure(model, arm)
    urdf = export_urdf(model, arm)
    srdf = export_srdf(model, arm, samples=samples, seed=seed)
    params = moveit_parameters(model, arm)
    move_group = {
        "robot_description": urdf,
        "robot_description_semantic": srdf,
        "robot_description_kinematics": params["kinematics"],
        "robot_description_planning": params["joint_limits"],
        "planning_pipelines": {"pipeline_names": ["ompl"]},
        "default_planning_pipeline": "ompl",
        "ompl": params["ompl_planning"],
        **params["moveit_controllers"],
        "disable_capabilities": (
            "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupExecuteService"
        ),
    }
    files = {
        "urdf": ("robot.urdf", urdf),
        "srdf": ("robot.srdf", srdf),
        "kinematics": ("kinematics.yaml", to_yaml(params["kinematics"])),
        "joint_limits": ("joint_limits.yaml", to_yaml(params["joint_limits"])),
        "ompl_planning": ("ompl_planning.yaml", to_yaml(params["ompl_planning"])),
        "moveit_controllers": ("moveit_controllers.yaml", to_yaml(params["moveit_controllers"])),
        "move_group": (
            "move_group.yaml",
            to_yaml({"move_group": {"ros__parameters": move_group}}),
        ),
        "robot_state_publisher": (
            "robot_state_publisher.yaml",
            to_yaml({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf}}}),
        ),
        "bridge": (
            "bridge.json",
            json.dumps(
                {
                    "arm": arm,
                    "workcell": workcell,
                    "urdf_sha256": hashlib.sha256(urdf.encode("utf-8")).hexdigest(),
                    "group": f"{arm}_arm",
                    "planning_frame": WORLD_LINK,
                    "tool_link": TOOL_LINK,
                    "tool_site": arm_s.tool_site,
                    "arm_joints": list(arm_s.arm_joint_names),
                    "gripper_joint": arm_s.gripper_joint_name,
                    "gripper_default": (
                        parked_configuration(model, arm)[arm_s.gripper_joint_name]
                        if gripper_default is None
                        else float(gripper_default)
                    ),
                    "links": list(arm_s.links),
                    "pipeline": "ompl",
                    "planner": PLANNER_CONFIG,
                },
                indent=2,
            )
            + "\n",
        ),
    }
    paths = {}
    for key, (filename, text) in files.items():
        path = out / filename
        path.write_text(text, encoding="utf-8")
        paths[key] = path
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workcell", default="lab", choices=WORKCELLS)
    parser.add_argument("--arm", default="left", choices=("left", "right"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=DEFAULT_COLLISION_SAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    model = build_workcell_model(args.workcell)
    gripper_default = None
    if args.workcell == "lab":
        from sim2claw.capability.lab import GRIPPER_CLOSED_RAD

        gripper_default = GRIPPER_CLOSED_RAD  # the lab presses with the gripper closed
    paths = write_moveit_config(
        model,
        args.out,
        args.arm,
        samples=args.samples,
        seed=args.seed,
        workcell=args.workcell,
        gripper_default=gripper_default,
    )
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
