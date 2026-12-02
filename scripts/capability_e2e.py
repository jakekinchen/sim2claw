#!/usr/bin/env python3
"""End-to-end demonstration of the sim2claw capability stack (simulation only).

Discover the capability lab's unknown panel, compile the built-in specs with
the default evaluator settings, serve the published capabilities over MCP
stdio and call each one (plus one physical-tier request that must be
refused), and optionally exercise the MoveIt 2 rung (--moveit) and the ROS 2
simulation node (--ros-sim). Everything goes to a fresh run directory under
runs/ (git-ignored), with every number in its summary.json.

    uv run --locked python scripts/capability_e2e.py [--moveit] [--ros-sim]
    uv run --locked python scripts/capability_e2e.py --development 2 --heldout 6 --threshold 0.5 --skip-ros

The logic lives in sim2claw.capability.e2e; this script only calls it.
"""

from __future__ import annotations

from sim2claw.capability.e2e import main

if __name__ == "__main__":
    raise SystemExit(main())
