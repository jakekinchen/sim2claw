"""ROS 2 endpoints of the sim2claw simulation node (no ROS, no MuJoCo import).

``ros2/sim2claw_sim_node.py`` serves exactly these endpoints, and the Kinex
device profiles under ``.kinex/devices/`` declare exactly these operations
(:mod:`sim2claw.capability.ros.kinex_profiles` renders them from here). One
node, one ROS domain (``ROS_DOMAIN_ID``, default :data:`DEFAULT_DOMAIN_ID`),
loopback discovery only.

Devices (Kinex 1.1.4 device types):

* ``so101_left`` (``joint``): the lab's left SO-101 arm, five joints.
* ``so101_left_gripper`` (``gripper``): its jaw.
* ``interface_panel`` (``other``): the lamps an observer can see.
* ``panel_camera`` (``rgb``): the lab's ``panel_cam`` view.
* ``sim_world`` (``world``): world time (``now``/``wait``/``stop``) and the
  domain's ``/clock``; served only when Kinex's ``custom_interfaces`` are
  built (see ``ros2/build_kinex_interfaces.sh``).

Authority: simulation only. None of these endpoints reaches hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_DOMAIN_ID = 61
NODE_NAME = "sim2claw_sim"
ARM = "left"

ARM_DEVICE = "so101_left"
GRIPPER_DEVICE = "so101_left_gripper"
PANEL_DEVICE = "interface_panel"
CAMERA_DEVICE = "panel_camera"
WORLD_DEVICE = "sim_world"
DEVICES = (ARM_DEVICE, GRIPPER_DEVICE, PANEL_DEVICE, CAMERA_DEVICE, WORLD_DEVICE)

ARM_JOINT_NAMES = tuple(
    f"{ARM}_{joint}"
    for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
)
GRIPPER_JOINT_NAME = f"{ARM}_gripper"

JOINT_STATE_HZ = 50.0
LAMPS_HZ = 20.0
IMAGE_HZ = 5.0
IMAGE_WIDTH = 320
IMAGE_HEIGHT = 240
IMAGE_ENCODING = "rgb8"

CLOCK_TOPIC = "/clock"
CLOCK_TYPE = "rosgraph_msgs/msg/Clock"


@dataclass(frozen=True)
class Qos:
    """Kinex operation QoS (``depth``, ``reliability``, ``durability``)."""

    depth: int = 1
    reliability: str = "reliable"
    durability: str = "volatile"


@dataclass(frozen=True)
class Endpoint:
    """One Kinex operation as the node serves it."""

    transport: str  # topic | service
    direction: str  # input | output (device-relative, as Kinex declares it)
    endpoint: str
    type: str
    qos: Qos = Qos()
    timeout_s: float = 10.0


STATE_QOS = Qos(depth=1, reliability="reliable", durability="transient_local")
COMMAND_QOS = Qos(depth=1, reliability="reliable", durability="volatile")
IMAGE_QOS = Qos(depth=1, reliability="reliable", durability="volatile")
CLOCK_QOS = Qos(depth=1, reliability="reliable", durability="transient_local")


def _path(device: str, operation: str) -> str:
    return f"/kinex/{device}/{operation}"


TRIGGER = "std_srvs/srv/Trigger"

OPERATIONS: dict[str, dict[str, Endpoint]] = {
    ARM_DEVICE: {
        "joint_state": Endpoint(
            "topic", "output", _path(ARM_DEVICE, "joint_state"), "sensor_msgs/msg/JointState", STATE_QOS
        ),
        "joint_target": Endpoint(
            "topic",
            "input",
            _path(ARM_DEVICE, "joint_target"),
            "trajectory_msgs/msg/JointTrajectory",
            COMMAND_QOS,
        ),
        "stop": Endpoint("service", "input", _path(ARM_DEVICE, "stop"), TRIGGER),
    },
    GRIPPER_DEVICE: {
        "joint_state": Endpoint(
            "topic",
            "output",
            _path(GRIPPER_DEVICE, "joint_state"),
            "sensor_msgs/msg/JointState",
            STATE_QOS,
        ),
        "target": Endpoint(
            "topic", "input", _path(GRIPPER_DEVICE, "target"), "std_msgs/msg/Float64", COMMAND_QOS
        ),
        "stop": Endpoint("service", "input", _path(GRIPPER_DEVICE, "stop"), TRIGGER),
    },
    PANEL_DEVICE: {
        "lamps": Endpoint(
            "topic", "output", _path(PANEL_DEVICE, "lamps"), "std_msgs/msg/String", STATE_QOS
        ),
    },
    CAMERA_DEVICE: {
        "image": Endpoint(
            "topic", "output", _path(CAMERA_DEVICE, "image"), "sensor_msgs/msg/Image", IMAGE_QOS
        ),
    },
    WORLD_DEVICE: {
        "now": Endpoint("service", "input", _path(WORLD_DEVICE, "now"), "custom_interfaces/srv/Now"),
        "wait": Endpoint(
            "service",
            "input",
            _path(WORLD_DEVICE, "wait"),
            "custom_interfaces/srv/Wait",
            timeout_s=120.0,
        ),
        "stop": Endpoint("service", "input", _path(WORLD_DEVICE, "stop"), TRIGGER),
    },
}


def endpoint(device: str, operation: str) -> str:
    """The ROS name of ``device``'s ``operation``."""

    return OPERATIONS[device][operation].endpoint


__all__ = [
    "ARM",
    "ARM_DEVICE",
    "ARM_JOINT_NAMES",
    "CAMERA_DEVICE",
    "CLOCK_QOS",
    "CLOCK_TOPIC",
    "CLOCK_TYPE",
    "DEFAULT_DOMAIN_ID",
    "DEVICES",
    "Endpoint",
    "GRIPPER_DEVICE",
    "GRIPPER_JOINT_NAME",
    "IMAGE_ENCODING",
    "IMAGE_HEIGHT",
    "IMAGE_HZ",
    "IMAGE_WIDTH",
    "JOINT_STATE_HZ",
    "LAMPS_HZ",
    "NODE_NAME",
    "OPERATIONS",
    "PANEL_DEVICE",
    "Qos",
    "WORLD_DEVICE",
    "endpoint",
]
