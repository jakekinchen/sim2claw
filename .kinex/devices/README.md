# Kinex device profiles for the sim2claw simulation node

These are Kinex 1.1.4 (`kinex`, `@kinex/core`) device profiles
(`<name>/profile.yaml`) for the devices that `ros2/sim2claw_sim_node.py` serves
from the MuJoCo capability lab. **Simulation only**: no profile names a serial
port, USB device or camera, and the node refuses to start when asked for one.

| Device | Kinex type | Operations (ROS endpoints under `/kinex/<device>/`) |
| --- | --- | --- |
| `so101_left` | `joint` | `joint_state` (JointState, 5 arm joints, 50 Hz), `joint_target` (JointTrajectory), `stop` (Trigger: hold measured posture) |
| `so101_left_gripper` | `gripper` | `joint_state` (50 Hz), `target` (Float64, rad), `stop` (Trigger: keep the grip target) |
| `interface_panel` | `other` | `lamps` (String, JSON `{"lamp_a": bool, "lamp_b": bool, "lamp_c": bool}`, 20 Hz) |
| `panel_camera` | `rgb` (mono) | `image` (Image, rgb8 320x240 of `panel_cam`, 5 Hz) |
| `sim_world` | `world` | `now`, `wait` (Kinex `custom_interfaces`), `stop`; the node also publishes `/clock` |

Every profile has `runtime.nodes: []` (Kinex binds to the endpoints the running
node already serves instead of starting a node), `runtime.domain_id: 61` (the
node's default `ROS_DOMAIN_ID`) and `loaded: false`. The actuators declare
`limits: strict` (arm) and `stop` behaviour `hold`. `sim_world:base` is the
MuJoCo world frame; the arm, panel and camera are mounted on it at their lab
poses, and the gripper on the arm's `left_gripper` link. The interface panel
exposes only what an observer sees (the lamps), never which element drives
which lamp.

## Files

- `profile.yaml` (committed): rendered by
  `uv run --locked python -m sim2claw.capability.ros.kinex_profiles --write-profiles`
  from `sim2claw.capability.ros.sim_endpoints` (the node's endpoint constants)
  and the compiled lab model. Do not edit by hand; `--check` reports drift and
  `tests/test_capability_kinex_profiles.py` fails on it.
- `so101_left/so101_left.urdf` and `so101_left_gripper/so101_left_gripper.urdf`
  (git-ignored, derived data): generated from the MuJoCo model by
  `uv run --locked python -m sim2claw.capability.ros.kinex_profiles`. Run it
  once after a checkout and again whenever the workcell model changes. The arm
  URDF is `sim2claw.capability.ros.description.export_urdf` without the moving
  jaw (it ends at `tool_link`, the lab's press tip); the gripper URDF is the jaw
  joint and moving jaw below `left_gripper`.

Add `--validate` to either command to check every profile with the installed
Kinex package's own code (its Zod schema, its Python URDF reader and its
joint/grip/frame checks; skipped when Kinex or Node is missing). Set
`SIM2CLAW_KINEX_CORE` if `@kinex/core` is not at
`~/.local/share/kinex/install/node_modules/@kinex/core`.

## Using them

Start the node (`ros2/launch_sim.sh`, see `ros2/README.md`), then load the
devices in Kinex on the same ROS domain. Kinex writes back to these files when
it loads a device (`loaded`, `meta.updated_at`); restore them with
`--write-profiles` or `git checkout` before committing. Kinex's own ROS runtime
is published for linux-64 only, so on this Mac the profiles are checked against
Kinex's schema and the ROS side is exercised with rclpy
(`SIM2CLAW_RUN_ROS_SIM=1 uv run --locked pytest -q -s tests/test_capability_ros_sim_node.py`).
The node discovers peers on the loopback interface only, so Kinex must run on
the same host as the node.
