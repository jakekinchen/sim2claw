# ROS 2 runtime: MoveIt 2 planning and the simulation node

MoveIt 2 is sim2claw's second classical planning backend. It sits behind the
same `MotionPlanner` protocol as the MuJoCo-native planner
(`sim2claw.capability.planning.moveit_planner.MoveItPlanner`) and is
**planning only**: nothing here executes a trajectory on hardware, loads a
controller or opens a camera, serial port or servo. MoveIt runs in the pixi
`default` environment, without MuJoCo. The
[simulation node](#simulation-node-the-capability-lab-as-kinex-devices) runs
the MuJoCo capability lab in a second pixi environment, `sim`, and executes
trajectories in simulation only.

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

The simulation node (below) uses a second environment, `sim` (features `sim`
and `interfaces`, about 2.3 GB on disk, mostly shared with the pixi cache):
`pixi install -e sim`. The `default` environment's lock is unchanged by it.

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
   MuJoCo workcell into `--out DIR` (default `ros2/generated/<workcell>-<arm>/`,
   git-ignored) with `uv run --locked python -m sim2claw.capability.ros.description`;
2. activates the pixi environment and starts `robot_state_publisher`,
   `move_group` (planning only, in its own session so a terminal Ctrl-C does
   not reach it) and `sim2claw_moveit_bridge.py` on a private,
   loopback-only ROS graph (`ROS_DOMAIN_ID=61` unless set,
   `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `LC_NUMERIC=en_US.UTF-8`);
3. stops all three when any of them exits or the script gets SIGINT/SIGTERM.

Never leave the stack running: stop it with Ctrl-C (or SIGTERM to the
script). `move_group` is stopped with SIGKILL because MoveIt 2.15.2 on this
platform segfaults in its node teardown after a clean shutdown. While it runs
its pid is in `<out>/move_group.pid` (written
atomically, removed at start and on cleanup); pids are reused, so confirm the
process still runs that directory's `move_group.yaml` and started after the
launch before signalling it. That check only identifies a run if no other
stack uses the same directory: programs and tests that may run beside another
stack (`MoveItStack`, the e2e driver, the integration test) always pass an
`--out` directory of their own, and only a human launch uses the shared
default. The launcher itself only signals processes that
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

## Simulation node: the capability lab as Kinex devices

`sim2claw_sim_node.py` makes the MuJoCo capability lab
(`sim2claw.capability.lab`, left arm through `SimArmDevice`) reachable as ROS 2
devices, so Kinex and any ROS tool can drive it. **Simulation only**: it opens
no serial port, servo or camera, and refuses to start when an argument or
environment variable names a hardware port (`/dev/tty.*`, `/dev/cu.*`,
`/dev/ttyUSB*`, `/dev/video*`, `COM3`, `--port`, `FOLLOWER_PORT`, ...).

```bash
ros2/launch_sim.sh            # or --no-world
```

The launcher

1. builds Kinex's `custom_interfaces` (world `Now`/`Wait` services) with colcon
   when they are missing or stale (`build_kinex_interfaces.sh`: copies the
   sources out of the installed Kinex package, builds them in the `sim`
   environment into `ros2/generated/kinex_interfaces/`, about 10 s); without
   Kinex installed it runs without the `sim_world` device;
2. activates the pixi `sim` environment, puts `../src` on `PYTHONPATH` (no
   install) and starts the node in its own process group on a private,
   loopback-only graph (`ROS_DOMAIN_ID`, default 61;
   `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`);
3. on exit (Ctrl-C, SIGTERM, or the node exiting; the script then exits with
   the node's status, e.g. 2 when it refused a hardware request) stops the
   node's process group (SIGTERM, then SIGKILL after 10 s, only while the node
   is still its child), runs `fastdds shm clean` as `launch_moveit.sh` does
   (it removes zombie segments of any run, by their locks) and then
   `fastdds_shm_cleanup.sh`, which removes only the `fastdds_*` files in
   `/tmp/boost_interprocess` that appeared during this run, belong to the
   current user and that no process `lsof` can see still has open or mapped
   (compared by resolved path, `/private/tmp/...` on macOS). The port files
   `fastdds shm clean` leaves behind are the usual leftovers. Files of other
   users, and files present before the run, are never touched; another
   user's process that holds one of this run's files is invisible to `lsof`,
   which is why only private, per-run domains are fully safe here.

The node steps physics at the model timestep (5 ms) paced by the wall clock
(real-time factor 1.00 measured), publishes simulation time on `/clock`
(reliable, transient local) and serves:

| Endpoint | Type | Notes |
| --- | --- | --- |
| `/kinex/so101_left/joint_state` | `sensor_msgs/JointState` | 5 arm joints, prefixed names, 50 Hz, transient local |
| `/kinex/so101_left/joint_target` | `trajectory_msgs/JointTrajectory` | timed from receipt, replaces the active one |
| `/kinex/so101_left/stop` | `std_srvs/Trigger` | end the trajectory, hold the measured posture |
| `/kinex/so101_left_gripper/joint_state` | `sensor_msgs/JointState` | `left_gripper`, 50 Hz |
| `/kinex/so101_left_gripper/target` | `std_msgs/Float64` | jaw position (rad), persists |
| `/kinex/so101_left_gripper/stop` | `std_srvs/Trigger` | keep the grip target (Kinex gripper semantics) |
| `/kinex/interface_panel/lamps` | `std_msgs/String` | JSON `{"lamp_a": bool, "lamp_b": bool, "lamp_c": bool}`, 20 Hz |
| `/kinex/panel_camera/image` | `sensor_msgs/Image` | rgb8 320x240 of `panel_cam`, 5 Hz, frame `panel_camera/base` |
| `/kinex/sim_world/now`, `/wait`, `/stop` | Kinex `custom_interfaces` Now/Wait, Trigger | world time; waits are real time |

The endpoints are the constants in `sim2claw.capability.ros.sim_endpoints`;
the command semantics are `sim2claw.capability.ros.sim_runtime.LabRuntime`
(the node's ROS-free core): trajectories are checked with `SimArmDevice`'s own
validation (unknown or repeated joints, out-of-range targets) and rejected
with a logged warning, and every step applies `SimArmDevice`'s contact rule,
so a new disallowed contact (or tracking error above 0.35 rad) aborts the
trajectory and holds the measured arm posture, at the same step as
`SimArmDevice.execute` would (tested step for step). The gripper keeps its
target through an arm collision unless the moving jaw is in the contact.
Contact baselines are captured only at start-up and after a collision, so a
stream of commands cannot ratchet the allowed penetration or force. The camera renders on its own thread (about
35-50 ms per frame), so it never delays physics. The node holds about 1.2 GB
(the lab model and its renderer) and uses about 30 % of one core.

The matching Kinex device profiles are in `.kinex/devices/` (see the README
there). Kinex's own ROS runtime is linux-64 only and the node discovers peers
on loopback only, so Kinex has to run on the same host as the node; this
workspace has no linux-64 platform yet.

### Runtime additions

- `sim` feature: `mujoco == 3.10.0` from PyPI (the uv application's version;
  wheels `mujoco-3.10.0-cp312-cp312-macosx_11_0_arm64`, with `absl-py`,
  `etils`, `glfw`, `pyopengl` from PyPI) and `pillow` from conda-forge (the lab
  imports `sim2claw.capture`). NumPy differs: 2.5.5 (conda-forge, used by
  rclpy) here, 2.2.6 in the uv environment.
- `interfaces` feature: `c-compiler`, `cxx-compiler` (clang 21), `ninja`,
  `colcon-common-extensions` from conda-forge, to build Kinex's
  `custom_interfaces`. The built libraries link against the `sim`
  environment, so they are rebuilt when `pixi.lock` changes.

## Tests

```bash
uv run --locked pytest -q tests/test_capability_ros_description.py tests/test_capability_moveit_bridge.py  # no ROS
SIM2CLAW_RUN_MOVEIT=1 uv run --locked pytest -q -s tests/test_capability_moveit_integration.py
uv run --locked pytest -q tests/test_capability_kinex_profiles.py tests/test_capability_ros_sim_node.py
SIM2CLAW_RUN_ROS_SIM=1 uv run --locked pytest -q -s tests/test_capability_ros_sim_node.py
```

The sim-node integration test launches `launch_sim.sh` on a random private ROS
domain, drives it from an rclpy client in the `sim` environment (joint state,
an in-range trajectory, a rejected one, `stop` mid-motion, the gripper, lamps,
one image, `/clock`, `now`/`wait`/`stop`), stops it and checks that no node
process and no unheld Fast DDS file of the run is left. Further gated tests
check that the launcher exits with the node's refusal status (2) and that a
camera-thread failure is logged and stops the node; the always-on tests cover
`LabRuntime`, the refusal patterns and `fastdds_shm_cleanup.sh` (a file
another process holds open or maps, through a symlinked directory, survives).

The integration test launches the stack for the lab workcell on a free
loopback port, a random private ROS domain and a config directory of its own
(`--out` under pytest's temporary directory), plans in the lab (including a
downward approach above a panel element), checks every plan with the MuJoCo
planner's `CollisionChecker` and `ArmKinematics`, and stops every process
afterwards. Plans are simulation-class evidence only.
