# Capability stack implementation plan (2026-12-01)

Spec: the user's 2026-12-01 request ("build this entire project") adopting
Kinex + ROS 2 + MuJoCo + MoveIt + our capability compiler as the minimum
viable foundation, with three original components: automatic functional
modeling, automatic capability compilation, and a capability gateway
(versioned, permissioned MCP tools). Progress is tracked in the claude.ai doc
"sim2claw Capability Stack — Build Tracker".

Foundation already on branch `capability-stack` (commit 82107b3c):
`src/sim2claw/capability/{types,spec,registry,identity}.py` and
`tests/test_capability_foundation.py`. Read those files first; every task
builds against their contracts and must not change their public API (adding
helpers is fine; changing a signature needs a ruling from the controller).

## Global Constraints

- Python 3.12, run everything with `uv run --locked ...` from your worktree.
  Do not add or upgrade Python dependencies (no `uv add`, no edits to
  `pyproject.toml` / `uv.lock`) unless your task says so.
- New code lives under `src/sim2claw/capability/`; tests under
  `tests/test_capability_*.py`. Do not edit other existing modules unless your
  task names them. Never touch `src/sim2claw/physical_gateway.py`.
- Authority: everything runs at the `simulation` tier. No camera, serial,
  servo or physical-motion access. Do not import `sim2claw.physical_gateway`.
  Any physical request is refused with a message pointing to the reviewed
  physical gateway procedures.
- Proof classes stay separate: simulation results are labelled
  `proof_class: "simulation"` and are never described as physical success.
- Held-out seeds are frozen in an `EvaluatorManifest` before certification
  trials and are used only for certification.
- Generated output goes under `outputs/` or `runs/` (both git-ignored); never
  commit generated data, receipts, renders or caches.
- MuJoCo is 3.10 (`mujoco` package). The canonical workcell comes from
  `sim2claw.current_workcell.build_current_workcell_spec()`; it compiles to two
  SO-101 arms with prefixed joints/actuators `left_*` / `right_*`
  (`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`),
  sites `<arm>_baseframe` / `<arm>_gripperframe`, timestep 0.005 s, tabletop
  top at z ≈ 0.784 m. Left base at world (−0.0105, 0.922, 0.799); the chess
  board centre is near (−0.085, 0.491). Use `initialize_robot_poses(model, data)`
  for the parked pose.
- Tests must be deterministic (seeded) and each test file should run in under
  ~90 s on this Mac. Do not run the whole repository suite (it takes ~33 min
  and has ~220 unrelated failures); run your own test files plus
  `tests/test_capability_foundation.py`.
- Record every adopted upstream dependency (name, version, source URL, reason)
  in your report.
- Commit on your task branch with a clear message ending with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push.

## Task 1: Capability lab workcell, interface panel and simulated arm device

Files: `src/sim2claw/capability/lab.py`, `src/sim2claw/capability/sim_device.py`,
`tests/test_capability_lab.py`.

Build a simulated "capability lab": the canonical workcell plus an unfamiliar
interface panel the left arm can reach.

1. `build_capability_lab_spec() -> mujoco.MjSpec`: start from
   `build_current_workcell_spec()` and add:
   - A panel body `interface_panel` fixed on the tabletop, within comfortable
     reach of the LEFT arm and clear of the board, pieces and the right arm
     (start your search near world (0.22, 0.74); choose and document the final
     pose; verify reachability of every element's press point from above with
     a quick damped-least-squares IK of your own in the test helpers, and
     verify zero contacts at reset).
   - A housing box (about 12 × 8 × 2.5 cm) and four operable elements on its
     top face, spaced ≥ 3 cm apart:
     - three push buttons, each a cylinder cap on a slide joint along the
       housing normal, spring-returned (joint `stiffness` + `springref` +
       `damping`), travel about 6 mm, cap radius about 9 mm;
     - one slide switch, a small block on a slide joint along the panel's
       long axis, travel ±8 mm, held in place by `frictionloss` so it stays
       where it is pushed.
   - Three lamps (`lamp_a`, `lamp_b`, `lamp_c`): visual-only geoms
     (contype=conaffinity=0) on the housing whose rgba the hidden logic sets
     (dim grey off, bright colour on).
   - A tool site `<arm>_press_tip` on each arm's gripper at the tip of the
     fixed jaw (see `grasp.py::_jaw_tip_point` for where the tip is), with the
     site's +z axis pointing out of the tip. Document the frame.
2. Hidden wiring (the thing discovery must find out; keep it in a private
   `_WIRING` constant, never exported, never in candidate data):
   - element at index 1 (button) → `lamp_a` **momentary**: on while the
     button is depressed past 50 % of travel;
   - index 2 (button) → `lamp_b` **toggle**: flips on each press (rising edge
     past 50 %, re-armed below 25 %);
   - index 3 (button) → nothing (decoy);
   - index 4 (switch) → `lamp_c` on when the switch sits past +40 % of its
     travel toward +axis, off when past −40 %; unchanged in between.
3. `class CapabilityLab`:
   - `__init__(self, *, arm: str = "left")` compiles once and keeps `model`,
     `data`.
   - `reset(self, seed: int | None = None, perturbations: Mapping[str, float] | None = None) -> dict`:
     restores the parked pose (`initialize_robot_poses`), gripper closed
     (pressing uses the closed jaw tip), lamps per wiring defaults; then, with
     a seeded `numpy.random.default_rng(seed)`, applies optional
     perturbations: `panel_xy_m` (uniform offset of the panel body in x and y,
     via `model.body_pos`), `start_joint_rad` (uniform noise on the 5 arm
     joints), `initial_lamp_state_random` (if > 0: randomize the toggle state
     and switch position). Returns the observation after `mj_forward`.
     Unknown perturbation keys raise `ValueError`.
   - `step(self, n: int = 1)`: `mj_step` n times, updating the hidden logic and
     lamp rgba after each step.
   - `observe(self) -> dict`: `{"lamp_a": bool, "lamp_b": bool, "lamp_c": bool,
     "joint_state": JointState}` (joint state of the lab's arm: 5 arm joints +
     gripper, prefixed names, positions and velocities, `stamp_s=data.time`).
   - `observe_rendered(self, renderer: mujoco.Renderer | None = None) -> dict[str, bool]`:
     render a fixed camera `panel_cam` (add it to the spec, looking down at
     the panel) and decide each lamp from mean pixel brightness in its
     projected region. Must agree with `observe()` in tests.
   - `interface_candidates(self) -> tuple[InterfaceCandidate, ...]`: the four
     elements as `element_1` … `element_4` in increasing panel-x order, with
     world press-surface centre, outward normal, extent, and
     `source="fixture_geometry"`. Nothing about type or wiring.
   - `tangent_axes(self) -> tuple[tuple[float,float,float], tuple[float,float,float]]`:
     the panel's two in-plane unit axes (long axis first), so discovery can
     try slides without being told which element slides.
   - `disallowed_contacts(self) -> list[str]`: names of current contacts
     involving any geom of the lab's arm and anything other than the four
     element caps/blocks (arm self-contacts excluded). Contacts between the
     arm and the board, pieces, table, housing or lamps are disallowed.
   - `tool_position(self) -> np.ndarray`: world position of `<arm>_press_tip`.
4. `class SimArmDevice` (implements `ArmDevice` from `capability.types`):
   `SimArmDevice(lab: CapabilityLab)`; `arm`, `joint_names` (5 arm + gripper,
   prefixed), `tier = AuthorityTier.SIMULATION`.
   - `joint_state()`, `observe()` delegate to the lab.
   - `execute(trajectory, *, settle_s=0.3, max_tracking_error_rad=0.35)`:
     reject (status `REJECTED`) names outside `joint_names` or targets outside
     joint ranges; otherwise drive the position actuators by sampling the
     trajectory at every physics step, then settle. Abort with `COLLISION` at
     the first disallowed contact (report names), `ABORTED` if tracking error
     exceeds the limit. Joints the trajectory omits hold their current
     command. Record each step's observation channels into
     `self.last_trace: list[dict]` (time + lamp booleans) so callers can see
     transient effects (momentary lamps).
   - `hold(self, seconds: float)`: keep current commands, step, append to trace.
   - Measure and report (in your report, and as a test assertion with a
     generous bound) the steady-state tool-tip error from gravity sag at a
     typical press pose: the SO-101 position actuators are P-only and sag
     under gravity. Do not add gravity compensation; downstream primitives
     correct using measured joint state.
5. Tests: compile + zero contacts at reset; candidates carry no wiring;
   rendered lamps agree with logical lamps; reset determinism and
   perturbation effect; each element is physically operable by direct joint
   manipulation in a test helper (set the button joint past travel → lamp
   behaviour matches wiring; momentary returns off after release; toggle flips
   once per press; switch latches); `SimArmDevice` rejects out-of-range and
   unknown joints, executes a short joint trajectory within tolerance, and
   aborts with `COLLISION` when driven into the table.

## Task 2: MuJoCo-native classical motion planner

Files: `src/sim2claw/capability/planning/__init__.py`,
`src/sim2claw/capability/planning/kinematics.py`,
`src/sim2claw/capability/planning/mujoco_planner.py`,
`tests/test_capability_planner.py`.

Implements `MotionPlanner` (see `capability/types.py`) on a compiled
`mujoco.MjModel`, independent of any panel code (tests use the canonical
workcell, adding obstacles with `MjSpec` in the test).

1. `ArmKinematics(model, arm, tool_site: str | None = None)`: tool site
   defaults to `<arm>_press_tip` when the model has it, else
   `<arm>_gripperframe`. Private `MjData`. `joint_names` (5 prefixed arm
   joints), `limits` (n×2).
   - `fk(q) -> (position (3,), rotation (3,3))` of the tool site.
   - `tool_axis(q) -> (3,)`: the tool site's +z axis in world.
   - `ik(target_position, *, approach_axis=None, q_seed=None, restarts=8, seed=0, pos_tol=1e-3, axis_tol_rad=0.15) -> IKResult`
     (dataclass: `success, q, position_error_m, axis_error_rad, iterations`):
     damped least squares on position with approach-axis alignment as a
     weighted secondary task, joint-limit clamping, deterministic restarts.
     The SO-101 arm has 5 joints, so full orientation is not reachable;
     align only the tool axis.
2. `CollisionChecker(model, arm, *, allowed_bodies: Iterable[str] = (), margin_m=0.0)`:
   private `MjData` (and a private model copy when `margin_m > 0`, with
   inflated `geom_margin` for the arm's geoms). `contacts(q, gripper=None) ->
   list[str]` (pairs involving the arm and anything except its own geoms and
   bodies in `allowed_bodies`); `is_free(q, gripper=None) -> bool`;
   `segment_free(q0, q1, resolution_rad=0.02) -> bool`.
3. `MujocoPlanner(model, *, arms=("left",), allowed_bodies=(), seed=0, max_joint_velocity=1.0, max_joint_acceleration=3.0, cartesian_speed_m_s=0.03)`
   with `planner_id = "mujoco_rrtconnect_v1"`:
   - `plan_to_joint`: validate start/goal are within limits and free; try
     the straight segment; otherwise RRT-Connect in joint space (step 0.15
     rad, ≤ 4000 iterations, seeded), then shortcut smoothing; time-
     parameterize with a synchronized trapezoidal profile under the velocity
     and acceleration limits; output a `JointTrajectory` over the five
     prefixed arm joints with points every ≤ 0.02 s.
   - `plan_to_pose`: IK (try several seeds, keep the collision-free solution
     closest to `q_start`) then `plan_to_joint`.
   - `plan_cartesian`: straight tool-point lines through the waypoints with IK
     every ≤ 2 mm (seeded from the previous solution), rejecting joint jumps
     > 0.2 rad between consecutive samples; collision-checked except for
     `allowed_bodies`; timed so the tool point moves at
     `cartesian_speed_m_s`.
   - Failures return `PlanResult(success=False, message=...)` with
     diagnostics; never raise for an unreachable goal.
4. Tests: FK/IK round trip on random reachable configurations (≥ 95 % within
   1 mm); IK with `approach_axis=(0,0,-1)` reaches a point 5 cm above the
   tabletop near (0.15, 0.75) with axis error < 0.15 rad; collision checker
   flags a configuration that puts the gripper into the table; a plan around a
   box obstacle placed on the straight-line path is collision-free at
   0.01 rad resolution and respects velocity limits; cartesian line of 3 cm
   downward tracks within 1.5 mm; determinism (same seed → identical
   trajectory); unreachable target → `success=False`.

## Task 3: Capability gateway (MCP stdio, loopback REST, permissions)

Files: `src/sim2claw/capability/gateway/__init__.py`,
`gateway/policy.py`, `gateway/service.py`, `gateway/mcp_stdio.py`,
`gateway/rest.py`, `tests/test_capability_gateway.py`.

Publishes registry entries (`capability/registry.py`) as tools. It never
imports compiler or simulation code: execution goes through an injected
`ProgramExecutor` (see `capability/spec.py`). Use only the standard library.

1. `GatewayPolicy` (`policy.py`): from JSON
   `{"clients": {"<client_id>": {"allow": ["panel.*"], "tiers": ["simulation"], "max_calls_per_minute": 30}}}`
   (fnmatch patterns over capability ids). `GatewayPolicy.local_default()`
   allows client `local` everything at the simulation tier.
   `decide(client_id, capability_id, tier) -> Decision(allowed: bool, reason: str)`;
   rate limiting by a sliding 60 s window (inject a clock for tests).
2. `CapabilityGatewayService(registry, executor, policy, *, receipts_root, audit_log)`:
   - `list_tools(client_id) -> list[dict]`: for each active registry entry the
     client may call: `{"name": publication.tool_name, "title": spec.title,
     "description": <spec description + one line: version, backend, held-out
     successes/trials, Wilson lower bound, proof class "simulation">,
     "inputSchema": <spec.input_schema plus an optional "tier" enum
     ["simulation", "physical"] defaulting to "simulation">,
     "annotations": {"readOnlyHint": false, "destructiveHint": false,
     "idempotentHint": false, "openWorldHint": false}}`. Include
     `"_meta": {"sim2claw/capability_id", "version", "certificate_sha256"}`.
   - `call_tool(client_id, tool_name, arguments) -> InvocationOutcome`:
     resolve the tool name to the latest active version with that major;
     validate arguments against the input schema (types, required,
     `additionalProperties: false`; implement the subset you need, no new
     dependency); apply the policy; a `physical` tier request is always
     refused with message "physical execution requires the reviewed
     sim2claw physical gateway procedures; this gateway runs simulation only"
     and never calls the executor. Otherwise run the executor with
     `seed=None`, write a receipt JSON to `receipts_root/<utc>-<tool>-<rand>.json`
     (outcome + publication/spec/certificate/program hashes + client id), and
     return the outcome with `receipt_path`.
   - Every call (allowed, refused, failed) appends one JSON line to
     `audit_log`.
3. `mcp_stdio.py`: `serve(service, *, client_id="local", stdin=sys.stdin, stdout=sys.stdout)`:
   MCP over newline-delimited JSON-RPC 2.0. Handle `initialize` (accept
   protocol versions "2025-06-18" and "2025-03-26"; reply with the client's
   version if supported, else "2025-06-18"; `serverInfo` name
   `sim2claw-capabilities`; `capabilities: {"tools": {"listChanged": false}}`),
   `notifications/initialized` (no reply), `ping`, `tools/list`, `tools/call`
   (result `{"content": [{"type": "text", "text": <outcome JSON>}],
   "structuredContent": <outcome>, "isError": not success}`; policy refusals
   are tool results with `isError: true`, unknown tools are JSON-RPC errors
   -32602). Parse errors → -32700, unknown methods → -32601. Never write
   anything but protocol messages to stdout (logs go to stderr).
4. `rest.py`: `make_server(service, host="127.0.0.1", port=0)` returning a
   `ThreadingHTTPServer`; refuse non-loopback hosts. `GET /v1/tools`,
   `POST /v1/tools/<tool_name>` (JSON body = arguments), client id from
   header `X-Sim2claw-Client` (default `local`). JSON responses; 403 for
   policy refusals, 404 unknown tool, 400 invalid arguments.
5. Tests: build a temporary registry with two published capabilities using
   the same pattern as `tests/test_capability_foundation.py::_chain`, inject a
   fake executor; cover listing filtered by policy, argument validation,
   physical refusal without executor call, rate limit, receipt and audit
   content, revoked capability disappears, full MCP session over in-memory
   streams (initialize → initialized → tools/list → tools/call → ping),
   error codes, and REST round trip on an ephemeral port.

## Task 4: Digital-twin synchronizer (Real-is-Sim adaptation)

Files: `src/sim2claw/capability/twin.py`, `tests/test_capability_twin.py`.

Real-is-Sim keeps a simulator continuously synchronized with the robot and
puts it between policies and hardware. Adapt that idea, read-only.

1. Sources: `class JointStateSource(Protocol)` with `poll() -> JointState | None`.
   Provide `ReplaySource(states: Sequence[JointState])` (yields in order by
   `stamp_s`, driven by an injected clock) and
   `SyntheticSource(names, *, amplitude, frequency_hz, noise_rad, dropout_after_s=None, seed)`
   for tests.
2. `TwinSynchronizer(model: mujoco.MjModel, arm: str, *, rate_hz=60.0, mode="kinematic", max_age_s=0.1, max_joint_residual_rad=0.05, max_tool_residual_m=0.01, max_extrapolation_s=0.05)`:
   - `ingest(state)`: store with a monotonic arrival time.
   - `tick(now_s) -> TwinSample`: kinematic mode sets the twin's arm qpos to
     the latest observation, linearly extrapolated by its age (capped at
     `max_extrapolation_s`) using the two latest samples; dynamic mode drives
     the twin's position actuators toward the observation and steps physics
     for `1/rate_hz`. Computes joint residual, tool-point residual (FK of
     twin vs FK of observation) and observation age.
   - `health() -> dict`: `in_sync` plus the metrics and the reason when false
     (stale, joint residual, tool residual, no data).
   - `gate(trajectory) -> tuple[bool, str]`: whether a trajectory may be
     forwarded: requires `in_sync` and that the trajectory's first point is
     within `max_joint_residual_rad` of the twin. The synchronizer never
     forwards anything itself; physical forwarding is out of scope.
   - `run(source, duration_s, clock) -> list[TwinSample]`: fixed-rate loop
     over an injected clock (no wall-clock sleeps in tests).
3. Tests: kinematic tracking of a synthetic sinusoid stays in sync; dropout →
   stale → `in_sync` false within `max_age_s + 1/rate_hz`; extrapolation
   reduces residual against a known-velocity signal; an injected constant
   joint offset beyond the threshold is flagged; dynamic mode tracks within a
   looser bound; `gate` refuses when out of sync or when the trajectory starts
   away from the twin. Use the canonical workcell model.

## Task 5: ROS 2 + MoveIt 2 runtime, SO-101 description and planning bridge

Files: `ros2/pixi.toml`, `ros2/pixi.lock`, `ros2/README.md`,
`ros2/sim2claw_moveit_bridge.py`, `ros2/launch_moveit.sh`,
`src/sim2claw/capability/ros/__init__.py`,
`src/sim2claw/capability/ros/description.py`,
`src/sim2claw/capability/planning/moveit_planner.py` (create
`capability/planning/__init__.py` empty if it does not exist yet; Task 2 owns
its content), `tests/test_capability_ros_description.py`,
`tests/test_capability_moveit_integration.py`. Add `ros2/.pixi/` and generated
`ros2/generated/` to `.gitignore`.

Research findings (2026-12-01): RoboStack publishes osx-arm64 builds of ROS 2
with MoveIt 2 (Lyrical: MoveIt 2.15.2, Python 3.12 builds since 2026-11-09;
Kilted: 2.14.3, Python 3.12; Jazzy: 2.12.4, Python 3.14 only). Official
MoveIt Docker images are amd64-only, so use RoboStack natively. Known macOS
issue: joint-limit YAML parsing is locale-sensitive; export
`LC_NUMERIC=en_US.UTF-8`. Use `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` and a
private `ROS_DOMAIN_ID` (e.g. 61). MuJoCo stays in the uv app.

1. Runtime: install pixi with `brew install pixi` if `which pixi` is empty.
   Create a pixi workspace in `ros2/` with channels
   `https://prefix.dev/robostack-lyrical` and `conda-forge`, platform
   `osx-arm64` (macOS ≥ 14), Python 3.12, packages: ROS base, robot state
   publisher, xacro if needed, MoveIt move_group, OMPL planner, kinematics
   plugins, `moveit-configs-utils` if useful. No RViz, no setup assistant, no
   ros2_control hardware, no serial/servo packages. If Lyrical fails to solve
   or run, fall back to Kilted and record why. Run installs through
   `~/.local/bin/agent-storage run --kind build --gib 6 -- pixi install`.
   Commit `pixi.toml` and `pixi.lock`; never commit `.pixi/`.
2. Robot description generated from our MuJoCo model (clean room: do not copy
   upstream URDF/SRDF/config files; you may read them for reference):
   `description.py` exposes
   `export_urdf(model: mujoco.MjModel, arm: str = "left") -> str` (kinematic
   chain of the arm from `<arm>_base` through the gripper, joint origins/axes
   and limits read from the compiled model, a `tool_link` fixed at the tool
   site (`<arm>_press_tip` when present, else `<arm>_gripperframe`), visual and
   collision geometry as primitive approximations of the MuJoCo collision
   geoms (boxes/cylinders/capsules → cylinders/spheres; meshes → their
   bounding boxes), and the base placed at its world pose under a `world`
   link so planning happens in MuJoCo world coordinates);
   `export_srdf(model, arm) -> str` (group `<arm>_arm` as a chain to
   `tool_link`, a `parked` group state from `initialize_robot_poses`, and a
   disabled-collision list computed by sampling ≥ 2000 random in-limit
   configurations in MuJoCo: disable pairs that are adjacent or always /
   never in contact);
   `write_moveit_config(model, out_dir, arm)` writing URDF, SRDF,
   `kinematics.yaml` (KDL with `position_only_ik: true` — the arm has 5
   joints), `joint_limits.yaml`, `ompl_planning.yaml`, and a planning-only
   controllers config (no execution); and
   `planning_scene_objects(model, arm) -> list[dict]` that converts the
   workcell's non-arm collision geoms (table, board, pieces, any fixture) to
   MoveIt collision-object primitives in world coordinates.
3. Bridge: `ros2/sim2claw_moveit_bridge.py` runs inside the pixi env
   (rclpy). It serves JSON over HTTP on 127.0.0.1 only (stdlib
   `http.server`): `GET /health`, `POST /scene` (apply collision objects via
   `/apply_planning_scene`), `POST /plan` (joint goal, or position goal with
   optional approach-axis tolerance via `/plan_kinematic_path`), `POST
   /cartesian` (`/compute_cartesian_path`), `POST /ik` (`/compute_ik`).
   Returned trajectories are time-parameterized by MoveIt.
   `ros2/launch_moveit.sh` generates the config into `ros2/generated/` (via
   `uv run --locked python -m sim2claw.capability.ros.description ...`),
   starts `robot_state_publisher` + `move_group` (planning only) + the bridge
   with the environment variables above, and stops all of them on exit.
4. `moveit_planner.py`: `MoveItPlanner(base_url="http://127.0.0.1:8765", *, arm="left", timeout_s=10.0)`
   implements `MotionPlanner` (`planner_id = "moveit2_ompl_v1"`) with stdlib
   `urllib`; `available() -> bool` (health check); `sync_scene(model)` posts
   `planning_scene_objects`. Converts MoveIt trajectories into our
   `JointTrajectory` over the prefixed joint names.
5. Tests: `test_capability_ros_description.py` (runs in the uv env, no ROS):
   URDF parses with `xml.etree`, has the 5 revolute joints with limits equal
   to the MuJoCo model's; forward kinematics computed from the URDF (write a
   tiny URDF FK in the test) matches MuJoCo's tool-site position within
   0.5 mm on 50 random configurations; SRDF names the group and disables
   adjacent links; planning-scene objects include the tabletop.
   `test_capability_moveit_integration.py`: skipped unless `ros2/.pixi` exists
   and `SIM2CLAW_RUN_MOVEIT=1`; when enabled it launches the stack, plans a
   joint goal and a position goal in the canonical workcell scene, and checks
   the result is collision-free in MuJoCo (use Task 2's `CollisionChecker` if
   it is present on your branch; otherwise a direct `mj_forward` contact
   check). Run it once with the env var set and report the result.

## Task 6: Constraint stages, action primitives and functional modeling

Files: `src/sim2claw/capability/constraints.py`,
`src/sim2claw/capability/primitives.py`,
`src/sim2claw/capability/functional.py`,
`tests/test_capability_functional.py`.

Inputs now on `capability-stack`: `CapabilityLab` / `SimArmDevice`
(`capability/lab.py`, `capability/sim_device.py`) and `ArmKinematics`,
`CollisionChecker`, `MujocoPlanner` (`capability/planning/`). Read their
docstrings and tests before starting.

1. `constraints.py` — ReKep-style geometric layer. ReKep expresses a task as
   stages of keypoint constraints (subgoal constraints that must hold at the
   end of a stage, path constraints that hold during it) and solves them by
   optimization. Implement a small, inspectable version:
   - `Constraint` (frozen dataclass): `kind` in {`tool_at`, `tool_axis_along`,
     `keep_height`}, plus `target` (xyz), `axis` (xyz), `weight`,
     `tolerance`. JSON round trip.
   - `ConstraintStage`: `name`, `motion` (`"free"` = planned collision-free
     motion, `"linear"` = straight tool-point line), `subgoal:
     tuple[Constraint, ...]`, `path: tuple[Constraint, ...]`.
   - `stages_for(candidate: InterfaceCandidate, action: ActionPrimitive, *, clearance_m=0.03) -> tuple[ConstraintStage, ...]`:
     press → `approach` (free: tool_at surface+normal·clearance, tool axis
     along −normal), `contact` (linear: tool_at surface − normal·depth),
     `retract` (linear: back to the approach point). Slide → `approach`
     (free: above the start point behind the element: surface −
     direction·(extent/2 + 0.012) + normal·clearance), `lower` (linear: down
     to surface − normal·depth), `push` (linear: along direction by
     travel_m + extent/2, path constraint keep_height), `retract` (linear: up
     by clearance).
   - `solve_stage(stage, kinematics, q_seed, *, seed=0) -> SolveResult`
     (`success, q, cost, residuals`): start from `kinematics.ik` for the
     `tool_at` target, then refine the weighted sum of constraint costs with
     `scipy.optimize.minimize` (L-BFGS-B within joint limits). Success when
     each subgoal constraint is within its tolerance.
2. `primitives.py`:
   - `PrimitiveOutcome` (frozen dataclass): `success`, `message`,
     `channels_before: dict[str, bool]`, `channels_after: dict[str, bool]`,
     `channels_seen_true: dict[str, bool]` (true at any time during the
     contact/push stages), `stages: tuple[dict, ...]` (name, planned,
     executed, status, tool error), `disallowed_contacts: tuple[str, ...]`.
   - `execute_action(device, planner, kinematics, candidate, action, *, clearance_m=0.03, settle_s=0.4, correction_iterations=2) -> PrimitiveOutcome`:
     for each stage, solve it, then move: `free` stages through
     `planner.plan_to_joint`; `linear` stages through
     `planner.plan_cartesian` for the approach-side part and, for the part
     that enters the element (contact/lower/push), an IK-interpolated
     trajectory without planner collision checks (the device's
     disallowed-contact monitor guards this phase, and it allows contact with
     the element caps only). Correct gravity sag: after reaching each stage,
     compare the tool position computed by FK from the MEASURED joint state
     with the stage target and re-command with the error subtracted, up to
     `correction_iterations` times. Hold the gripper at its current command.
     Observe channels before, during (from the device trace) and after a
     settle.
3. `functional.py`:
   - `discover(lab_factory: Callable[[], CapabilityLab], *, seed=0, presses=3, slides_per_direction=2, workers=4) -> FunctionalModel`.
     Inputs it may use from the lab: `interface_candidates()`,
     `tangent_axes()`, `observe()` channel names, and the device/planner it
     builds. It must not read the panel wiring or element types.
   - For every candidate, try: `press` (depth = 60 % of a nominal 6 mm
     travel unless the candidate extent suggests otherwise; document the
     rule) `presses` times; and `slide` along ±(long tangent axis)
     alternating +, −, +, − (`slides_per_direction` each), travel 12 mm.
     Run the action series for one (candidate, action family) sequentially
     in one lab (state carries across trials); run different series in
     parallel worker processes (`concurrent.futures.ProcessPoolExecutor`
     with the spawn context), each with a fresh lab and a seed derived from
     `seed`.
   - Classify each channel per action: `momentary` (false before and after,
     seen true during, every trial), `toggle` (after ≠ before every trial),
     `set` (true after every trial, false before at least once), `reset`
     (false after every trial, true before at least once), else `none`.
     Confidence = fraction of trials consistent with the chosen kind.
     Effects on channels with kind `none` are omitted from `effects` unless
     no channel changed (then a single `none` effect is kept for the
     element). Each `ElementModel` holds one action; a switch with set/reset
     directions yields two `ElementModel`s. Evidence records every trial's
     before/after/seen-true and the primitive's success.
   - Trials whose primitive failed (plan failure, collision) count as
     inconsistent, and the evidence says why.
4. Tests (`test_capability_functional.py`): constraint JSON round trip;
   `solve_stage` for a press approach above element_1 meets tolerances;
   `execute_action` press on element_1 lights `lamp_a` during and not after,
   without disallowed contacts; slide on the switch changes `lamp_c`; and a
   full `discover()` on the default lab recovers the hidden wiring exactly
   (ground truth read from the lab module's private wiring ONLY inside the
   test): element_1 → lamp_a momentary, element_2 → lamp_b toggle,
   element_3 → none, element_4 → lamp_c set (one direction) and reset (the
   other), each with confidence 1.0. Keep total test time reasonable (use
   `workers` > 1); report the discovery wall time.

## Task 7: Capability compiler, evaluator and executor

Files: `src/sim2claw/capability/backends.py`,
`src/sim2claw/capability/evaluator.py`,
`src/sim2claw/capability/compiler.py`,
`tests/test_capability_compiler.py`.

1. `backends.py` — the escalation ladder. `Backend` protocol:
   `backend_id`, `available() -> tuple[bool, str]`,
   `build(spec, model: FunctionalModel) -> CapabilityProgram | None` (None +
   reason when it cannot express the goal), and
   `run(program, device, planner, kinematics, lab) -> RunResult`
   (`success, message, observations_before, observations_after,
   channels_seen_true, disallowed_contacts`).
   - Goal resolution shared helper `resolve_goal(goal, model) -> list[dict]`
     (steps): `observable_equals` true → prefer an element whose effect is
     `set` (unconditional actuate), else `toggle` (actuate only if the
     channel currently reads false), else fail ("momentary effects cannot
     hold a state"); false → `reset`, else `toggle` when currently true;
     `observable_pulse` → prefer `momentary`, else `toggle`/`set`. Steps are
     JSON: `{"op": "actuate", "element_id", "action": <ActionPrimitive JSON>,
     "candidate": <InterfaceCandidate JSON>, "when": {"channel", "equals"} | null}`
     followed by `{"op": "verify", ...}`.
   - `ClassicalBackend(planner="mujoco")`: program body
     `{"steps": [...], "planner": "<planner_id>", "constraints": [<stage JSON per actuate step>]}`;
     run executes steps with `primitives.execute_action`.
     `ClassicalBackend(planner="moveit")` is available only when
     `MoveItPlanner().available()` (import lazily; if the module does not
     exist yet, report unavailable).
   - `AgentProgramBackend(source: str | None = None)`: a program is Python
     source defining `run(api)` where `api` offers `observe() -> dict`,
     `actuate(element_id, kind, direction=None)` and `wait(seconds)`. With no
     source given, it synthesizes one from the functional model by template
     (retry an actuation up to 3 times until the goal reads true) — the stand-
     in for Kinex/LLM-generated programs. Execute with `exec` in a namespace
     whose `__builtins__` is a small allow-list (no import, open, eval,
     exec, getattr); document that this is a trust boundary for local,
     reviewed programs, not a sandbox.
   - `LearnedPolicyBackend` and `RLBackend`: `available()` returns
     `(False, "<reason>")` unless a checkpoint path is configured; `build`
     returns None. They exist so the ladder records why it did not escalate.
2. `evaluator.py`:
   - `freeze_evaluator(spec, *, evaluator_id=None, development=5, heldout=20, base_seed=1000, perturbations=None, min_success_lower_bound=0.8) -> EvaluatorManifest`
     with default perturbations `{"panel_xy_m": 0.004, "start_joint_rad": 0.05, "initial_lamp_state_random": 1.0}`
     and `code_identity` from `identity.module_identity` over the lab,
     sim_device, primitives, constraints, planner and evaluator modules.
   - `goal_satisfied(predicate, run_result) -> bool` for the goal kinds above.
   - `run_trial(manifest, program, seed) -> TrialResult` (fresh lab, reset
     with the manifest perturbations, run the program's backend, judge with
     `success_predicate`; disallowed contacts make the trial fail);
     `run_trials(manifest, program, seeds, *, workers=4)` in a spawn
     process pool.
   - `certify(manifest, program, *, ledger_path, workers=4) -> Certificate`:
     runs ALL held-out seeds once; appends `{evaluator_sha256,
     program_sha256, successes, trials, issued_at}` to the JSONL ledger and
     refuses (raises) if that (evaluator, program) pair was already
     certified. Development seeds are never used here.
3. `compiler.py`:
   - `CapabilityCompiler(registry, *, backends=None, workers=4, reports_root=REPO_ROOT/"runs"/"capability-compile")`
     with the default ladder `[ClassicalBackend("mujoco"),
     ClassicalBackend("moveit"), AgentProgramBackend(), LearnedPolicyBackend(), RLBackend()]`.
   - `compile(spec, model, *, evaluator=None) -> CompileReport`: freeze the
     evaluator first if none is given (Evaluate is fixed before Experiment);
     for each available backend: build → development trials → if the
     development success rate is ≥ the manifest threshold, certify on
     held-out seeds → if the certificate passes, publish to the registry and
     stop; otherwise record why and escalate. The report (JSON, also written
     under `reports_root`) lists every backend's availability, build result,
     development results, certificate summary and the publication.
   - `make_executor() -> ProgramExecutor` (module-level function too): runs
     a program once in a fresh nominal lab (no perturbations when
     `seed is None`, else the evaluator's perturbations) and returns the
     tuple the gateway expects.
4. Tests: `resolve_goal` cases (set/toggle/momentary/none, true/false);
   AgentProgramBackend rejects `import` and runs a trivial program; a full
   compile of `panel.lamp_b.turn_on` (toggle) and `panel.lamp_c.turn_off`
   (reset) using a functional model built in the test (no need to run
   discovery) with small seed counts (development=2, heldout=6,
   min_success_lower_bound=0.5) publishes a certified version; the
   certification ledger refuses a repeat; a goal on an unknown channel fails
   compilation with every backend's reason recorded; `make_executor` runs a
   published program and reports success. Report total wall time.

## Task 8: CLI and Kinex tools

Files: `src/sim2claw/capability/cli.py`, `src/sim2claw/capability/__main__.py`,
a minimal hook in `src/sim2claw/cli.py` (one `capability` subcommand that
forwards the remaining argv to `capability.cli.main`), `.kinex/tools/capability_*.js`,
`.kinex/skills/capability-compiler/SKILL.md`, `.kinex/CAPABILITIES.md`,
`tests/test_capability_cli.py`.

1. CLI (`python -m sim2claw.capability` and `sim2claw capability`):
   `discover [--out PATH] [--workers N]`; `compile --spec SPEC.json --model MODEL.json [--development N --heldout N --threshold X]`;
   `list [--json]`; `invoke TOOL_NAME [--args JSON] [--client ID]`;
   `serve-mcp [--client ID] [--policy PATH]`; `serve-rest [--port N] [--policy PATH]`;
   `specs` (prints the built-in example specs for the panel lamps);
   `demo` (discover → compile the built-in specs → list). Default registry
   from `SIM2CLAW_CAPABILITY_REGISTRY` or `outputs/capability-registry`.
   JSON output on stdout; human progress on stderr.
2. Kinex tools (JavaScript ES modules, Kinex 1.1.4 contract: default export
   `{description, parameters, execute(args, ctx)}`, `parameters` a Zod v4
   schema; resolve Kinex's own zod at runtime with
   `createRequire(process.argv[1])` from the Kinex launcher script, falling
   back to `~/.local/share/kinex/install/node_modules/zod`; return
   `{title, output, isError}`; spawn `uv run --locked sim2claw capability ...`
   with `ctx.abort`). Tools: `capability_discover`, `capability_compile`
   (spec fields as parameters), `capability_list`, `capability_invoke`
   (tool name + JSON args, simulation tier only). Follow the style of the
   existing `.kinex/tools/chess_pawn_simulation.js` in the main checkout
   (read-only reference at /Users/kelly/Developer/sim2claw/.kinex/tools/).
3. Skill `capability-compiler`: when to discover vs compile vs invoke, the
   proof class, and that physical execution stays with the reviewed gateway.
4. Tests: CLI `specs`, `list` on an empty registry, `invoke` refusal for an
   unknown tool, argument parsing; a Node syntax check of each tool
   (`node --check`) and an import test that loads each tool module with
   Kinex's zod and validates sample parameters (skip if Kinex is not
   installed).

## Task 9: ROS 2 simulation node and Kinex device profiles

Files: `ros2/sim2claw_sim_node.py`, `ros2/launch_sim.sh`, `ros2/pixi.toml` and
`ros2/pixi.lock` (add what the node needs), `ros2/README.md` (section),
`.kinex/devices/so101_left/profile.yaml`, `.kinex/devices/so101_left_gripper/profile.yaml`,
`.kinex/devices/interface_panel/profile.yaml`, `.kinex/devices/panel_camera/profile.yaml`,
`.kinex/devices/sim_world/profile.yaml` (only if the world interfaces build),
`.kinex/devices/README.md`, `tests/test_capability_ros_sim_node.py`,
`tests/test_capability_kinex_profiles.py`.

ROS 2 is the shared device interface: the same MuJoCo capability lab
(`capability/lab.py`, `capability/sim_device.py`) must be reachable as ROS 2
devices so Kinex (on a Linux host) and any ROS tool can drive it. Kinex 1.1.4
research (2026-12-01): devices live in `.kinex/devices/<name>/profile.yaml`
(Zod schema in the installed Kinex package under
`~/.local/share/kinex/install/node_modules/@kinex/core`, files
`src/device/profile/schema.ts`, `operations.ts`, `joint.ts`, or their compiled
`dist` equivalents); types include `world`, `joint`, `gripper`, `rgb`,
`other`; each operation is `{description, transport: topic|service|action,
direction, endpoint, type, qos, timeout_s}`; commanded actuators must declare
`stop` as `std_srvs/srv/Trigger`; a device with `runtime.nodes: []` binds to
endpoints an external node already serves; recommended joint operations are
`joint_state` (sensor_msgs/JointState), `joint_target`
(trajectory_msgs/JointTrajectory), `stop`; gripper `joint_state`, `target`
(std_msgs/Float64), `stop`; rgb `image` (sensor_msgs/Image rgb8); a `world`
device serves `now`/`wait` (Kinex `custom_interfaces`, sources under the Kinex
package's `core/assets/ros/custom_interfaces`), `stop`, and `/clock`. Kinex's
own ROS runtime is pinned to linux-64, so on this Mac Kinex cannot load these
devices; verify the ROS side here and the profiles against Kinex's schema.

1. Runtime: extend the `ros2/` pixi workspace so the node can import the lab:
   `mujoco == 3.10.0` from PyPI (same version as the uv app; record the numpy
   version difference if any), plus `pillow`/`defusedxml` or whatever the lab
   import chain needs, and make `src/` importable (PYTHONPATH in the launcher,
   not an install). If building Kinex `custom_interfaces` with colcon in a
   separate pixi feature is feasible in reasonable effort, do it and serve the
   world device; otherwise ship without the world device and document why.
2. `ros2/sim2claw_sim_node.py` (rclpy, `ROS_DOMAIN_ID` from env, default 61,
   `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`): owns one `CapabilityLab` +
   `SimArmDevice` (left arm), steps physics in real time at the model
   timestep (paced by wall clock, publishing `/clock`), and serves
   - `/kinex/so101_left/joint_state` (5 arm joints, prefixed names, transient_local, 50 Hz),
     `/kinex/so101_left/joint_target` (JointTrajectory topic; validated like
     `SimArmDevice.execute`: unknown joints or out-of-range targets are
     rejected with a logged warning; collisions abort and hold),
     `/kinex/so101_left/stop` (Trigger: hold measured posture);
   - `/kinex/so101_left_gripper/joint_state`, `/target` (Float64), `/stop`;
   - `/kinex/interface_panel/lamps` (std_msgs/String JSON `{"lamp_a": bool, ...}`, 20 Hz)
     — observable channels only, never the wiring;
   - `/kinex/panel_camera/image` (sensor_msgs/Image rgb8 from `panel_cam`, 5 Hz).
   No hardware, no serial, simulation only; the node refuses to start if any
   argument or env var asks for a hardware port.
3. `ros2/launch_sim.sh`: starts the node in the pixi env and stops it (process
   group) on exit, cleaning only the Fast DDS shared-memory files this run
   created (same approach as `launch_moveit.sh`).
4. Kinex profiles: write the profiles above with `runtime.nodes: []`,
   `loaded: false`, endpoints matching the node, the arm's URDF generated by
   `capability/ros/description.py` (write it next to the profile; generated
   at install time by a small `uv run python -m sim2claw.capability.ros.kinex_profiles`
   helper if it must not be committed — your call, document it), `limits:
   strict`, and `stop` behaviour `hold`. Validate each profile against Kinex's
   own Zod schema by loading it with Node from the installed Kinex package
   (skip with a clear message if Kinex is not installed).
5. Tests: `test_capability_kinex_profiles.py` (schema validation via Node;
   endpoints in profiles equal the node's endpoint constants; no profile
   mentions serial/USB devices). `test_capability_ros_sim_node.py` skipped
   unless `ros2/.pixi` exists and `SIM2CLAW_RUN_ROS_SIM=1`: launch the node,
   with an rclpy client inside the pixi env read a joint state, publish a
   short in-range JointTrajectory and observe the arm move, call `stop`,
   read lamps JSON and one image frame, then shut down cleanly with no
   leftover processes. Run it once enabled and report timings.

## Task 10: End-to-end demonstration and documentation

Files: `docs/capability-stack/README.md`, `docs/capability-stack/DEPENDENCIES.md`,
`scripts/capability_e2e.py` (a thin driver; the logic lives in the package),
`tests/test_capability_e2e.py`. Generated output only under `runs/`.

1. `scripts/capability_e2e.py` runs, against a fresh temporary registry under
   `runs/capability-e2e-<utc>/`:
   discover → write the functional model → compile the built-in panel specs
   with default evaluator settings → list published tools → start the MCP
   gateway as a subprocess (`python -m sim2claw.capability serve-mcp`) and
   drive it over stdio as a real MCP client (initialize, tools/list,
   tools/call for every published tool, plus one physical-tier request that
   must be refused) → collect receipts. Optional `--moveit`: launch the
   MoveIt stack (`ros2/launch_moveit.sh --workcell lab`), compile one spec
   with the ladder forced to `ClassicalBackend("moveit")` first, then stop the
   stack with the same identity-checked teardown as the integration test.
   Optional `--ros-sim`: launch `ros2/launch_sim.sh`, read one joint state and
   the lamps topic via the pixi env, stop it. It writes one summary JSON
   (`summary.json`) with every number: discovery time and model, per-spec
   ladder outcome, development and held-out successes, Wilson lower bounds,
   invocation outcomes and durations, refusal text, and the proof class.
2. `tests/test_capability_e2e.py`: runs the driver in a reduced mode
   (development 2, held-out 6, threshold 0.5, `--skip-ros`) into `tmp_path`
   and asserts the summary: every built-in spec except the impossible one is
   published and invocable over MCP, the physical request is refused without
   execution, and every artifact says `proof_class: simulation`.
3. `docs/capability-stack/README.md`: what was built and why (the three
   original components on Kinex + ROS 2 + MuJoCo + MoveIt), a layer diagram
   in text, how to run each piece (discover, compile, serve, MoveIt, ROS sim,
   Kinex tools), the authority and proof-class boundaries, what is verified
   and in which proof class (with the e2e numbers), what is deliberately
   deferred (MJX, LeRobot/SmolVLA, RL, Intrinsic, physical tier, Kinex on a
   Linux host) and the reopening conditions.
4. `docs/capability-stack/DEPENDENCIES.md`: every adopted dependency with
   version, source URL, license and reason (AGENTS.md requires this): Kinex
   1.1.4, RoboStack Lyrical ROS 2 + MoveIt 2.15.2 + OMPL, pixi, Fast DDS,
   MuJoCo 3.10 (existing), scipy (existing), the Kinex `custom_interfaces`
   built from the installed package, and the clean-room notes (robot
   description generated from MuJoCo; no upstream URDF/SRDF copied).
