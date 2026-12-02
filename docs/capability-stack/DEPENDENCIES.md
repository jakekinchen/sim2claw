# Capability stack dependencies

Every upstream dependency the capability stack adopted or relies on, with
version, source, license and reason (AGENTS.md: "Record the source and reason
for every adopted dependency"). Versions come from the lock files and the
installed packages on 2026-12-02, not from memory:

- Python application: `uv.lock` and the installed wheels' metadata;
- ROS 2 runtime: `ros2/pixi.lock` and `ros2/.pixi/envs/{default,sim}/conda-meta/*.json`
  (the conda packages' `license` and `channel` fields);
- Kinex: `~/.local/share/kinex/install/package.json` and each package's
  `package.json` / `package.xml`.

No dependency was vendored: nothing in this list is copied into the
repository. Generated environments (`ros2/.pixi/`, `ros2/generated/`) are
git-ignored.

## Python application (uv, `pyproject.toml` / `uv.lock`)

The capability stack added no Python dependency; it uses the ones the
project already had.

| Package | Version | Source | License | Why |
| --- | --- | --- | --- | --- |
| MuJoCo (`mujoco`) | 3.10.0 (existing pin, `mujoco[sysid]==3.10.0`) | PyPI; https://github.com/google-deepmind/mujoco | Apache-2.0 | Physics for the capability lab, the simulated arm device, discovery and every certification trial; the MuJoCo-native planner's collision checking. |
| SciPy (`scipy`) | 1.18.0 (existing pin) | PyPI; https://scipy.org | BSD-3-Clause (metadata: OSI BSD License) | `scipy.optimize.minimize` solves the constraint stages in `constraints.py` (ReKep-style subgoal and path constraints). |
| NumPy (`numpy`) | 2.2.6 (existing pin) | PyPI; https://numpy.org | BSD-3-Clause (metadata: OSI BSD License) | Arrays everywhere (kinematics, planning, evaluation). |

Everything else in `src/sim2claw/capability/` is the Python 3.12 standard
library (`concurrent.futures`, `multiprocessing`, `http.server`, `ast`,
`fcntl`, `subprocess`, ...). The MCP server (`gateway/mcp_stdio.py`) is a
stdlib implementation of newline-delimited JSON-RPC 2.0 for MCP protocol
versions 2025-06-18 and 2025-03-26; no MCP SDK is used.

## ROS 2 runtime (pixi workspace `ros2/`)

Native `osx-arm64` (macOS 14 or later), outside the uv environment so MuJoCo
and ROS never share an interpreter except in the `sim` environment below.

| Package | Version | Source | License | Why |
| --- | --- | --- | --- | --- |
| pixi | 0.85.0 | Homebrew `pixi`; https://pixi.sh | BSD-3-Clause | Reproducible conda environment for ROS 2 on macOS without Docker (MoveIt has no arm64 container images), lock file `ros2/pixi.lock`. |
| RoboStack ROS 2 Lyrical (`ros-lyrical-ros-base`, `ros2-ros-core`) | 0.13.0 | channel https://prefix.dev/robostack-lyrical; https://robostack.github.io | Apache-2.0 | ROS 2 builds for macOS arm64 (rclpy, rclcpp, message packages, launch-free process model). |
| rclpy (`ros2-rclpy`) | 10.0.11 | robostack-lyrical | Apache-2.0 | The MoveIt HTTP bridge (`ros2/sim2claw_moveit_bridge.py`), the simulation node (`ros2/sim2claw_sim_node.py`) and the e2e probe client. |
| Fast DDS (`ros2-fastdds`) and `rmw_fastrtps_cpp` | Fast DDS 3.6.2, Fast CDR 2.3.6, rmw_fastrtps_cpp 9.4.10 | robostack-lyrical; https://github.com/eProsima/Fast-DDS | Apache-2.0 | The DDS middleware (ROS 2's default RMW). Runs on a private `ROS_DOMAIN_ID` with `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`; its `fastdds shm clean` tool removes shared-memory segments a killed participant leaves. |
| robot_state_publisher (`ros-lyrical-robot-state-publisher`) | 3.5.6 | robostack-lyrical | BSD-3-Clause | Publishes the generated URDF for `move_group`. |
| MoveIt 2 (`ros-lyrical-moveit-ros-move-group`, `-moveit-planners-ompl`, `-moveit-kinematics`, `ros2-moveit-core`) | 2.15.2 | robostack-lyrical; https://github.com/moveit/moveit2 | BSD-3-Clause | Second classical planning backend, planning only (`move_group` with execution disabled, no controllers), behind `ros2/sim2claw_moveit_bridge.py`. |
| moveit_msgs (`ros-lyrical-moveit-msgs`) | 2.7.2 | robostack-lyrical | BSD-3-Clause | Planning service and message types the bridge calls. |
| OMPL (`ompl`, `ros2-ompl`) | 2.0.2 | conda-forge / robostack-lyrical; https://ompl.kavrakilab.org | BSD-3-Clause | Sampling-based planners behind MoveIt (RRTConnect default). No seed is exposed, so MoveIt plans are not deterministic. |
| Orocos KDL (`orocos-kdl`), kdl_parser | 1.5.4; kdl_parser 3.0.1 | conda-forge; robostack-lyrical | LGPL-2.1-or-later (KDL, dynamically linked by MoveIt's KDL kinematics plugin); BSD-3-Clause (kdl_parser) | Position-only IK for the five-joint arm (`kinematics.yaml`: KDL, `position_only_ik: true`). |
| urdf, srdfdom | 2.13.2; 2.0.9 | robostack-lyrical | BSD-3-Clause | Parsing the generated robot description in `move_group`. |
| Python (pixi) | 3.12.16 | conda-forge | Python-2.0 (PSF) | Interpreter for rclpy and the bridge / node scripts. |

`sim` environment (features `sim` + `interfaces`; `pixi install -e sim`),
for the simulation node and for building Kinex's interfaces:

| Package | Version | Source | License | Why |
| --- | --- | --- | --- | --- |
| MuJoCo (PyPI, inside pixi) | 3.10.0 (`mujoco-3.10.0-cp312-cp312-macosx_11_0_arm64` wheel) | PyPI; https://github.com/google-deepmind/mujoco | Apache-2.0 | The same MuJoCo as the uv application, so the node runs the same capability lab model next to rclpy. |
| NumPy (conda-forge) | 2.5.5 | conda-forge | BSD-3-Clause | Pulled in by rclpy; differs from the uv environment's 2.2.6. The node only runs the lab model; certification never runs here. |
| Pillow | 13.0.0 | conda-forge | HPND | The lab imports `sim2claw.capture`, which needs it. |
| colcon-common-extensions | 0.3.0 | conda-forge; https://colcon.readthedocs.io | Apache-2.0 | Builds Kinex's `custom_interfaces` (`ros2/build_kinex_interfaces.sh`). |
| c-compiler / cxx-compiler (clang) | 2.0.0 (clang 21.1.8) | conda-forge | BSD-3-Clause (metapackages); Apache-2.0 WITH LLVM-exception (clang) | Compiler for the interface type support. |
| ninja | 1.13.2 | conda-forge | Apache-2.0 | Build tool for the interface build. |

Disk: the `default` environment is about 1.5 GB in `ros2/.pixi/`, the `sim`
environment about 2.3 GB more (mostly shared through the pixi cache).

## Kinex

| Package | Version | Source | License | Why |
| --- | --- | --- | --- | --- |
| Kinex (`kinex`, `@kinex/core`, `@kinex/setup`) | 1.1.4 | GitHub releases https://github.com/stacx-lab/kinex/releases (installer `https://raw.githubusercontent.com/stacx-lab/kinex/main/install.sh`; docs https://stacx-lab.github.io/kinex/), installed under `~/.local/share/kinex/` | Apache-2.0 | The agent-facing robotics runtime: device profiles (`.kinex/devices/`), tools (`.kinex/tools/capability_*.js`) and the skill (`.kinex/skills/capability-compiler/`). The repository only adds files Kinex reads; nothing is written into the Kinex install. |
| Kinex `custom_interfaces` | 1.1.0 (`package.xml` inside `@kinex/core` 1.1.4) | `~/.local/share/kinex/install/node_modules/@kinex/core/assets/ros/custom_interfaces/` | Apache-2.0 | World `Now` / `Wait` services for the `sim_world` device. `ros2/build_kinex_interfaces.sh` copies the sources out of the installed package at build time into `ros2/generated/kinex_interfaces/` (git-ignored) and builds them with colcon in the pixi `sim` environment; they are not committed. |
| Zod | 4.6.7 | Kinex's own dependency (`~/.local/share/kinex/install/node_modules/zod`); https://zod.dev | MIT | Parameter schemas of the Kinex tools. Resolved at run time from the Kinex launcher (`.kinex/lib/capability_cli.js`), never installed into the repository. |
| Node.js | v25.5.0 (runtime used here) | https://nodejs.org | MIT | Kinex's runtime; the tests also use it to syntax-check and load the tool modules. |

Kinex's own ROS runtime is published for linux-64 only, so on this Mac the
device profiles are validated with Kinex's own schema and checks, and the ROS
side is exercised with rclpy (see `.kinex/devices/README.md`).

## Clean-room notes

- **Robot description.** The URDF, SRDF and MoveIt configuration
  (`kinematics.yaml`, `joint_limits.yaml`, `ompl_planning.yaml`,
  `moveit_controllers.yaml`, `move_group.yaml`) are generated by
  `sim2claw.capability.ros.description` from the compiled MuJoCo model of the
  workcell (joint origins, axes and limits, primitive collision geometry,
  disabled collision pairs found by sampling 10 000 seeded configurations in
  MuJoCo). No upstream SO-101 URDF, SRDF or MoveIt configuration was copied.
  The Kinex device URDFs are split from the same export.
- **Planners.** The MuJoCo-native planner (`mujoco_rrtconnect_v1`: RRT-Connect,
  shortcutting, trapezoidal timing) and the constraint stages were written
  here from the published algorithms (RRT-Connect, Kuffner and LaValle 2000;
  ReKep, Huang et al. 2024); no implementation code was copied.
- **Archive.** Nothing was copied from `sim2claw-imported-archive` or the
  read-only prior checkout: no implementation, script, configuration,
  receipt, dataset, checkpoint or output.
- **Interfaces.** Kinex's `custom_interfaces` are built from the installed
  package at build time and stay git-ignored; the `.msg` / `.srv` sources are
  not copied into the repository.
