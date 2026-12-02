"""ROS 2 / MoveIt 2 integration generated from the MuJoCo workcell.

:mod:`.description` turns the compiled MuJoCo model into a URDF, an SRDF, a
planning-only MoveIt configuration and planning-scene collision objects. It
has no ROS dependency; the ROS processes themselves run in the separate pixi
environment under ``ros2/``. Names are loaded lazily so that
``python -m sim2claw.capability.ros.description`` runs cleanly.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "build_workcell_model",
    "export_srdf",
    "export_urdf",
    "planning_scene_objects",
    "tool_site_name",
    "urdf_sha256",
    "write_moveit_config",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import description

        return getattr(description, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
