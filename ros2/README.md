# ROS 2 + MoveIt 2 planning runtime

MoveIt 2 is sim2claw's second classical planning backend. It sits behind the
same `MotionPlanner` protocol as the MuJoCo-native planner
(`sim2claw.capability.planning.moveit_planner.MoveItPlanner`) and is
**planning only**: nothing here executes a trajectory, loads a controller or
opens a camera, serial port or servo. MuJoCo stays in the uv application
environment; this directory holds a separate pixi environment for ROS.

## Runtime

- [pixi](https://pixi.sh) workspace (`pixi.toml`, `pixi.lock`), native
  `osx-arm64` (macOS ≥ 14), Python 3.12.
- Channels: `https://prefix.dev/robostack-lyrical` (RoboStack ROS 2 Lyrical
  builds) and `conda-forge`.
- Packages: `ros-lyrical-ros-base`, `ros-lyrical-robot-state-publisher`,
  `ros-lyrical-moveit-msgs`, `ros-lyrical-moveit-ros-move-group`,
  `ros-lyrical-moveit-planners-ompl`, `ros-lyrical-moveit-kinematics`
  (MoveIt 2.15.2, OMPL 2.0.2). No RViz, setup assistant, ros2_control
  hardware or serial/servo packages.

Install (about 1.5 GB in `ros2/.pixi/`, which is git-ignored):

```bash
brew install pixi            # once
cd ros2
~/.local/bin/agent-storage run --kind build --gib 6 -- pixi install
```

## Run

```bash
ros2/launch_moveit.sh --workcell lab --arm left --port 8765
```

`--workcell` selects the MuJoCo model MoveIt plans for and **must match the
model given to `MoveItPlanner.sync_scene`** (and to the MuJoCo planner):

- `lab` (default): the capability lab
  (`sim2claw.capability.lab.build_capability_lab_spec`): tool site
  `<arm>_press_tip`, interface panel and its elements in the planning scene,
  gripper assumed closed until a scene says otherwise;
- `canonical`: `sim2claw.current_workcell.build_current_workcell_spec`: tool
  site `<arm>_gripperframe`.

The bridge's `/health` reports the workcell, tool site and URDF SHA-256;
`MoveItPlanner.sync_scene(model)` raises and `available()` turns False when
they differ from the model's, so MoveIt's tool point cannot silently differ
from the MuJoCo planner's.

The script

1. generates the robot description and MoveIt configuration from the selected
   MuJoCo workcell into `ros2/generated/<workcell>-<arm>/` (git-ignored) with
   `uv run --locked python -m sim2claw.capability.ros.description`;
2. activates the pixi environment and starts `robot_state_publisher`,
   `move_group` (planning only, in its own session so a terminal Ctrl-C does
   not reach it) and `sim2claw_moveit_bridge.py` on a private,
   loopback-only ROS graph (`ROS_DOMAIN_ID=61` unless set,
   `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `LC_NUMERIC=en_US.UTF-8`);
3. stops all three when any of them exits or the script gets SIGINT/SIGTERM.

Never leave the stack running: stop it with Ctrl-C (or SIGTERM to the
script). `move_group` is stopped with SIGKILL because MoveIt 2.15.2 on this
platform segfaults in its node teardown after a clean shutdown. While it runs
its pid is in `ros2/generated/<workcell>-<arm>/move_group.pid` (written
atomically, removed at start and on cleanup); pids are reused, so confirm the
process still runs that directory's `move_group.yaml` and started after the
launch before signalling it. The launcher itself only signals processes that
are still its children. The script
then runs `fastdds shm clean` to drop the shared-memory segments a killed
Fast DDS participant leaves in `/tmp/boost_interprocess`.

## Plans are not deterministic

OMPL's sampling planners behind MoveIt expose no random seed, so the same
request can return a different (equally valid) trajectory on every call.
`MoveItPlanner` marks every result `diagnostics["deterministic"] = False`.
Selection and certification must not rely on repeatable MoveIt trajectories;
the MuJoCo-native planner (`mujoco_rrtconnect_v1`) is the seeded,
deterministic backend.

## Generated configuration

`sim2claw.capability.ros.description` derives everything from the compiled
`mujoco.MjModel` (clean room; no upstream SO-101 URDF/SRDF/config is copied):

- `robot.urdf` — `world` → `<arm>_base` (at its MuJoCo world pose) → the five
  arm joints → gripper and moving jaw, with prefixed MuJoCo joint/link names,
  joint origins, axes and limits from the model, and a fixed `tool_link` at
  `<arm>_press_tip` (else `<arm>_gripperframe`). `tool_link` +z is the MuJoCo
  planner's tool axis (`ArmKinematics`: the press tip's +z; the gripperframe
  site's +x, the pointing direction) and is what an `approach_axis` refers
  to. Geometry is primitive approximations of
  the MuJoCo collision geoms (capsule → cylinder + two spheres, ellipsoid and
  mesh → bounding box).
- `robot.srdf` — group `<arm>_arm` (chain `<arm>_base` → `tool_link`), group
  state `parked`, and disabled collision pairs (Adjacent, or Always/Never in
  contact over 10 000 seeded random in-limit configurations in MuJoCo).
- `kinematics.yaml` (KDL, `position_only_ik: true`), `joint_limits.yaml`
  (1 rad/s, 3 rad/s²), `ompl_planning.yaml` (RRTConnect default),
  `moveit_controllers.yaml` (execution disabled, no controllers), and the
  combined ROS parameter files `move_group.yaml` and
  `robot_state_publisher.yaml`; `bridge.json` names the workcell, tool site,
  URDF SHA-256, group, links and joints for the bridge.

## Bridge endpoints (JSON over HTTP, 127.0.0.1 only)

| Endpoint | MoveIt service | Body |
| --- | --- | --- |
| `GET /health` | — | workcell, tool site, URDF SHA-256, `move_group_ready` |
| `POST /scene` | `/apply_planning_scene` (+ `/get_planning_scene` for the ACM) | `objects` (required), `allowed`, `robot_state`, `padding_m` |
| `POST /plan` | `/plan_kinematic_path` | `start`, `goal: {joints}` or `goal: {position, approach_axis?, position_tolerance_m, axis_tolerance_rad}` |
| `POST /cartesian` | `/compute_ik`, `/compute_fk`, `/compute_cartesian_path` | `start`, `waypoints`, `approach_axis?`, `max_step_m` |
| `POST /ik` | `/compute_ik` | `seed`, `position`, `approach_axis?` |

The HTTP layer (`ros2/moveit_bridge_http.py`, stdlib only, tested without
ROS) assumes a web page in the user's browser can reach a loopback port. It
answers 403 unless `Host` is `127.0.0.1:<port>` or `localhost:<port>` (DNS
rebinding) and to any request carrying an `Origin` header (cross-origin
browser requests); POST bodies must be `Content-Type: application/json`
(415) with a `Content-Length` (411) between 0 and 1 MiB (400/413); required
fields are checked (an empty `/scene` request cannot wipe the scene), and
`planning_time_s` ≤ 30, `attempts` ≤ 10, `timeout_s` ≤ 60 and
`ik_timeout_s` ≤ 5 are clamped. The socket has a 10 s timeout.

Trajectories are time-parameterized by MoveIt (time-optimal, 20 ms samples
for `/plan`). The arm has five joints, so KDL solves position only; an
approach axis is an orientation constraint on `tool_link` +z with free
rotation about it. For Cartesian lines the bridge first walks the line with
seeded IK and passes MoveIt the orientations those solutions actually have,
because MoveIt's Cartesian interpolator otherwise rejects the orientation
drift a five-joint arm cannot avoid.

## Tests

```bash
uv run --locked pytest -q tests/test_capability_ros_description.py tests/test_capability_moveit_bridge.py  # no ROS
SIM2CLAW_RUN_MOVEIT=1 uv run --locked pytest -q -s tests/test_capability_moveit_integration.py
```

The integration test launches the stack for the lab workcell on a free
loopback port and a random private ROS domain, plans in the lab (including a
downward approach above a panel element), checks every plan with the MuJoCo
planner's `CollisionChecker` and `ArmKinematics`, and stops every process
afterwards. Plans are simulation-class evidence only.
