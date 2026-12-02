# sim2claw capability stack

A robot arm meets an interface panel it has never seen: three unlabeled push
buttons, a slide switch and three lamps. The capability stack lets it find
out what the panel does, turn a stated goal ("lamp B on") into a certified,
re-executable program, and offer the certified programs to agents as
versioned, permissioned tools. Everything runs in simulation; the proof class
of every result here is `simulation`, and nothing here is evidence of
physical success.

Built 2026-12-01 to 2026-12-02 on branch `capability-stack` (Tasks 1-10 of
`docs/superpowers/plans/2026-12-01-capability-stack.md`). Dependencies, with
versions, sources and licenses: [DEPENDENCIES.md](DEPENDENCIES.md).

## What was built, and why

Three original components, on an adopted foundation instead of a home-grown
one:

1. **Automatic functional modeling** (`functional.py`). Discovery acts on
   every candidate element of an unfamiliar panel (press it, slide it both
   ways along the panel's long axis) and watches the observable channels
   (the lamps). It never reads the panel's wiring, element types or joints.
   Each element/action gets an effect per channel (`momentary`, `toggle`,
   `set`, `reset` or `none`) with a confidence and the evidence of every
   trial: the *functional model*.
2. **Automatic capability compilation** (`compiler.py`, `evaluator.py`,
   `backends.py`). A spec states a goal on a channel. The compiler climbs a
   ladder of backends, cheapest first: classical planning with the
   MuJoCo-native planner, classical planning through MoveIt 2, an agent
   program, a learned policy, an RL policy. Before any trial it freezes an
   evaluator: development seeds, a held-out block per rung, perturbations
   (panel offset, start-joint noise, random initial lamp/switch state), the
   success predicate and the threshold. A rung is published only if its
   Wilson lower bound on held-out success reaches the threshold (default
   0.8 on 20 seeds, which only 20/20 passes). Held-out seeds are single-use
   per capability and registry. Compile reports, tool descriptions and the
   CLI and Kinex outputs give held-out results as counts and failure
   categories only; the registry's `certificate.json` keeps the per-seed
   held-out trials (the evidence behind the certificate, on seeds that are
   never used again for that capability). Within a major version the
   certification bar (held-out trial count, minimum lower bound) can only be
   matched or raised: the registry refuses a weaker one, and the Kinex
   compile tool does not expose it.
3. **Capability gateway** (`gateway/`). Certified capabilities are
   published to a hash-chained registry (spec -> evaluator -> certificate ->
   program -> publication, immutable versions) and served as MCP tools over
   stdio (and a loopback REST mirror) with a per-client policy (capability
   patterns, tiers, rate limit), a receipt per invocation and an audit log.
   A physical-tier request is always refused.

The foundation:

- **MuJoCo 3.10** runs the *capability lab* (`lab.py`): the canonical
  two-arm SO-101 workcell plus the unfamiliar panel with hidden wiring
  (button 1 lights lamp A while pressed; button 2 toggles lamp B; button 3 is
  a decoy; the switch turns lamp C on one way and off the other).
- **ROS 2 Lyrical** (RoboStack, pixi, `ros2/`) is the device transport: a
  simulation node serves the lab as Kinex devices.
- **MoveIt 2.15.2 + OMPL** is a second classical planner behind the same
  `MotionPlanner` protocol, planning only, through a loopback HTTP bridge.
  The action primitives need nothing beyond that protocol (their contact
  checks use checkers they own), and MoveIt's planning scene follows the
  live simulation through the protocol's optional `set_scene_qpos` hook.
  Verified live for a press program (`panel.lamp_a.pulse`, default settings)
  and a slide program (`panel.lamp_c.turn_on`, reduced settings); see "What
  is verified".
- **Kinex 1.1.4** is the agent-facing runtime: device profiles for the sim
  node, and tools plus a skill that drive the stack through its CLI.

Why this shape: the cheapest program that provably works should win
(classical before learned), certification must not be steerable by the
thing being certified (frozen evaluator, single-use held-out seeds, counts
only), and an agent should reach a capability only through one reviewed,
permissioned, receipted interface that cannot reach hardware.

## Layers

```
  agents, Kinex tools (.kinex/tools), MCP clients, CLI (sim2claw capability ...)
        |  MCP over stdio  |  loopback REST  |  CLI
  +-----v-------------------------------------------------------------------+
  | capability gateway        gateway/service.py, mcp_stdio.py, rest.py     |
  |   per-client policy, tier check (physical always refused), receipts,    |
  |   audit log; executes through an injected ProgramExecutor              |
  +-----+-------------------------------------------------------------------+
        |  registry.py: versioned, hash-chained publications
  +-----v-------------------------------------------------------------------+
  | capability compiler       compiler.py, evaluator.py, backends.py        |
  |   ladder: classical[mujoco] > classical[moveit] > agent_program >       |
  |           learned_policy > rl_policy                                    |
  |   frozen evaluator, development trials, held-out certification (Wilson) |
  +-----+-------------------------------------------------------------------+
        |  functional model: element + action -> effect on channel
  +-----v-------------------------------------------------------------------+
  | functional modeling       functional.py                                 |
  +-----+-------------------------------------------------------------------+
        |
  +-----v-------------------------------------------------------------------+
  | actions      primitives.py (press / slide), constraints.py (stages)    |
  | planning     planning/mujoco_planner.py, planning/moveit_planner.py     |
  | devices      sim_device.py (ArmDevice), twin.py (read-only twin gate)   |
  +-----+--------------------------------------------+----------------------+
        |                                            |
  +-----v-----------------------------+   +----------v-----------------------+
  | MuJoCo 3.10 capability lab        |   | ROS 2 Lyrical (pixi, ros2/)      |
  | lab.py: workcell + unknown panel  |-->| sim node: the lab as Kinex       |
  | (hidden wiring, lamps, camera)    |   |   devices (ros/sim_runtime.py)   |
  +-----------------------------------+   | MoveIt 2 move_group + HTTP bridge|
                                          +----------------------------------+
```

## Module map

| Path | Role |
| --- | --- |
| `src/sim2claw/capability/types.py`, `spec.py`, `registry.py`, `identity.py` | Foundation: ROS-shaped joint state / trajectory types, the `ArmDevice` and `MotionPlanner` protocols, specs, functional models, evaluator manifests, certificates (Wilson lower bound), publications, the registry and content hashes. |
| `lab.py`, `sim_device.py` | The capability lab and its simulated arm (contact rule: a new disallowed contact or tracking error stops the motion and holds). |
| `planning/` | `mujoco_rrtconnect_v1` (seeded, deterministic) and `MoveItPlanner` (HTTP client of the MoveIt bridge; not deterministic). |
| `constraints.py`, `primitives.py` | Press and slide as constraint stages, solved and executed through a device, with sag correction from measured joints. |
| `functional.py` | Discovery and classification. |
| `backends.py`, `evaluator.py`, `ledger.py`, `compiler.py` | The ladder; trials in isolated worker processes (time and memory limits); the certification ledger, bound to its registry (publication requires its `result` row, and held-out seeds it records are never reused for the capability); the compiler and the executor the gateway uses. |
| `gateway/` | Policy, MCP stdio server, REST mirror. |
| `twin.py` | Read-only digital-twin synchronizer: keeps a MuJoCo model in step with an observed joint-state stream and gates trajectories; forwards nothing. |
| `ros/description.py`, `ros/kinex_profiles.py`, `ros/sim_endpoints.py`, `ros/sim_runtime.py`, `ros/launchers.py` | Robot description and MoveIt config generated from MuJoCo; Kinex device profiles; the sim node's endpoints and ROS-free core; launching and identity-checked teardown of the ROS launchers. |
| `cli.py`, `e2e.py` | `sim2claw capability ...`; the end-to-end demonstration. |
| `ros2/` | pixi workspace, `launch_moveit.sh`, `launch_sim.sh`, the bridge and the sim node (see `ros2/README.md`). |
| `.kinex/` | Kinex tools, skill and device profiles (see `.kinex/CAPABILITIES.md`, `.kinex/devices/README.md`). |
| `scripts/capability_e2e.py` | Thin entry point to `sim2claw.capability.e2e`. |

## How to run it

All commands from the repository root. The Python side needs only
`uv sync --locked` (already the project's setup). The ROS side needs pixi
(`brew install pixi`) and, once:

```bash
cd ros2
~/.local/bin/agent-storage run --kind build --gib 6 -- pixi install          # MoveIt (default env)
~/.local/bin/agent-storage run --kind build --gib 6 -- pixi install -e sim    # sim node env
```

### The whole chain, once

```bash
uv run --locked python scripts/capability_e2e.py                    # discover, compile, MCP, receipts
uv run --locked python scripts/capability_e2e.py --moveit --ros-sim # plus the MoveIt rung and the ROS sim node
uv run --locked python scripts/capability_e2e.py --development 2 --heldout 6 --threshold 0.5 --skip-ros  # reduced (the test)
```

Each run writes a fresh registry, compile reports, receipts, logs and
`summary.json` under `runs/capability-e2e-<utc>/` (git-ignored), prints a
digest on stderr and exits 0 only if every check in the summary passed.
`--moveit` launches `ros2/launch_moveit.sh --workcell lab` on a free loopback
port and a random private ROS domain, compiles `panel.lamp_a.pulse` (or
`--moveit-spec`) with `classical[moveit]` first on the ladder into
`<run>/moveit/registry` (its own registry and ledger, so the main registry
never holds a program that needs a live MoveIt bridge), invokes it once
through the gateway and stops the stack. `--ros-sim` launches
`ros2/launch_sim.sh`, reads one arm joint state and the lamps with rclpy in
the pixi `sim` environment, listens one more second to check that simulation
time advances, and stops the node. Both stop by SIGTERM to the launcher, then
kill only processes of this run identified by their generated config or node
script and start time.

### Piece by piece

```bash
uv run --locked sim2claw capability discover                  # -> outputs/capability-model/functional-model.json
uv run --locked sim2claw capability specs                     # the five built-in specs (the last is impossible)
uv run --locked sim2claw capability specs \
  | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["specs"][0]))' \
  > outputs/lamp_b_turn_on.spec.json
uv run --locked sim2claw capability compile --spec outputs/lamp_b_turn_on.spec.json \
  --model outputs/capability-model/functional-model.json      # publishes if it certifies
uv run --locked sim2claw capability list
uv run --locked sim2claw capability invoke panel_lamp_b_turn_on_v1
uv run --locked sim2claw capability demo                      # discover + compile all five + list
```

The registry is `outputs/capability-registry` unless `--registry` or
`$SIM2CLAW_CAPABILITY_REGISTRY` says otherwise; compile reports go to
`runs/capability-compile/`, gateway receipts and the audit log to
`runs/capability-gateway/`. Exit codes: 0 ok, 1 the work failed (not
certified, invocation failed), 2 caller error (including a certification bar
weaker than the published one in the same major), 3 refused (by policy, a
physical-tier spec or request, or a tool whose registry entries fail
verification).

**Serve.** `uv run --locked sim2claw capability serve-mcp [--client ID]
[--policy POLICY.json]` speaks MCP (protocol 2025-06-18 or 2025-03-26) over
stdio; stdout carries only JSON-RPC. To use it from an MCP client, register a
stdio server with command `uv` and arguments
`["--directory", "<repo>", "run", "--locked", "sim2claw", "capability", "serve-mcp"]`.
`serve-rest [--client ID] --port N` serves `GET /v1/tools` and
`POST /v1/tools/<name>` on 127.0.0.1 only, for the one gateway client `ID`
(default `local`). The client is fixed by the server, not chosen per request:
an `X-Sim2claw-Client` header is optional and must name that same client (any
other is refused with 403). The REST server cannot tell local callers apart,
so anything that can reach its loopback port acts as that client: run one
server per client and keep the port to it. The
default policy allows client `local` every capability at the simulation tier;
a policy file is `{"clients": {"<id>": {"allow": ["panel.*"], "tiers":
["simulation"], "max_calls_per_minute": 30}}}`. Each tool's description
states its version, backend, held-out successes, Wilson lower bound and
proof class.

**MoveIt.** `ros2/launch_moveit.sh --workcell lab --port 8765` (Ctrl-C to
stop) makes the `classical[moveit]` rung available to compiles, since the
default ladder probes `http://127.0.0.1:8765`; it is second on the ladder,
so it runs only when the MuJoCo rung does not certify. Press and slide
programs both run on it (live evidence below: one press spec at default
settings, one slide spec at reduced settings; the other specs have not been
certified through MoveIt). Programs and tests that launch a stack beside
others pass `--out DIR` so its generated config, and so the identity of its
processes, is theirs alone. Details, bridge endpoints and the integration
test: `ros2/README.md`.

**ROS sim node and Kinex devices.** `ros2/launch_sim.sh` serves the lab arm,
gripper, panel lamps, panel camera and world clock under `/kinex/<device>/`
on a private, loopback-only ROS domain; `.kinex/devices/*/profile.yaml` are
the matching Kinex device profiles (`uv run --locked python -m
sim2claw.capability.ros.kinex_profiles` generates their URDFs after a
checkout). Kinex's ROS runtime is linux-64 only, so on this Mac the profiles
are checked against Kinex's own schema and the node is driven with rclpy.

**Kinex tools.** With Kinex 1.1.4 started in this repository, the tools in
`.kinex/tools/` (`capability_discover`, `capability_compile`,
`capability_list`, `capability_invoke`) and the skill
`.kinex/skills/capability-compiler/SKILL.md` run the CLI above. The compile
tool always uses the CLI's default certification bar (5 development and 20
held-out seeds, Wilson lower bound at least 0.8): the agent being certified
cannot choose it, while `--development/--heldout/--threshold` stay on the
CLI for humans. None of them
can request the physical tier. See `.kinex/CAPABILITIES.md`. The tool modules
are loaded and executed with Kinex's own Zod in `tests/test_capability_cli.py`;
no live Kinex agent session has driven them yet.

### Tests

```bash
uv run --locked pytest -q tests/test_capability_e2e.py tests/test_capability_cli.py tests/test_capability_foundation.py
uv run --locked pytest -q tests/test_capability_{lab,planner,functional,compiler,gateway,twin}.py
uv run --locked pytest -q tests/test_capability_{ros_description,moveit_bridge,kinex_profiles,ros_sim_node}.py
SIM2CLAW_RUN_MOVEIT=1 uv run --locked pytest -q -s tests/test_capability_moveit_integration.py
SIM2CLAW_RUN_ROS_SIM=1 uv run --locked pytest -q -s tests/test_capability_ros_sim_node.py
SIM2CLAW_RUN_E2E_ROS=1 uv run --locked pytest -q -s tests/test_capability_e2e.py
```

The last three launch ROS processes (private domain, loopback only) and
check by process identity that nothing is left afterwards. Do not run the
whole repository suite for this work: it takes about 33 minutes and has
about 220 unrelated failures.

## Authority and proof-class boundaries

- **Simulation tier only.** Nothing in `sim2claw.capability`, `ros2/`,
  the capability tools `.kinex/tools/capability_*.js`, `.kinex/lib/` or
  `.kinex/devices/` opens a physical camera, serial port or servo or
  commands physical motion (the "panel camera" is a MuJoCo render), and
  nothing there imports `sim2claw.physical_gateway`. This covers only those
  files: other Kinex tools a checkout keeps in `.kinex/tools/` (for example
  an untracked camera-capture tool) are outside this stack and may well open
  hardware. The gateway
  refuses every `tier: "physical"` request with "physical execution requires
  the reviewed sim2claw physical gateway procedures; this gateway runs
  simulation only", runs nothing, writes no receipt and logs the refusal; it
  refuses with the same message a publication whose allowed tiers exclude
  simulation, and omits it from the tool list. The compiler and the registry
  refuse a spec whose `required_tier` is not `simulation` with that message,
  so a simulation certificate never backs a physical-tier publication.
  The sim node refuses to start when an argument or environment variable
  names a hardware port. MoveIt runs with execution disabled and no
  controllers. The Kinex profiles name no port, and the Kinex invoke tool
  rejects any `tier` argument.
- **One path to a robot, later.** Physical motion stays with the existing
  physical gateway and its operator procedures. Documentation, shell access,
  ROS access and these receipts grant no camera, serial, servo or motion
  authority.
- **Proof classes stay separate.** Every functional model, compile report,
  certificate, invocation outcome, receipt and summary here is labelled
  `proof_class: "simulation"`. A simulation certificate says the program
  met the goal on frozen, perturbed simulated trials without disallowed
  contacts; it says nothing about a real panel or arm, and it is never
  relabelled as physical, replay or learned-policy evidence.
- **Certification cannot be steered.** The evaluator (seeds, perturbations,
  predicate, threshold and the hashes of the evaluation code) is frozen
  before any trial. A held-out seed consumed for a capability is never used
  again for it in that registry; development and gateway runs refuse
  held-out seeds; compile reports, tool descriptions and the CLI and Kinex
  outputs give held-out outcomes only as counts and failure categories. The
  registry's `certificate.json` does keep the per-seed held-out trials, as
  the certificate's evidence; those seeds are single-use, so reading them
  cannot steer a later certification of the capability. Within a major the
  bar cannot be lowered: the registry refuses a version certified on fewer
  held-out trials or with a lower minimum Wilson lower bound than the latest
  active one (the compiler checks before any trial), and the Kinex compile
  tool has no bar parameters. The gateway fails closed: if a version of a
  tool's major fails hash-chain verification it refuses the tool (and
  audits it) instead of serving an older version, and the registry refuses
  a capability id whose tool name would collide with another's (`a.b_c` and
  `a_b.c`). Training code (none yet) never promotes itself.
- **Agent programs are a trust boundary, not a sandbox.** They run with an
  allow-listed AST and builtins, an actuation and wait budget, in a child
  process under a wall-clock limit and a memory watchdog. Run only reviewed
  program source; its SHA-256 is bound into the certificate.

## What is verified, and in which proof class

The end-to-end run below is **simulation-class** evidence on this Mac
(arm64, macOS 27.2, Python 3.12.12, MuJoCo 3.10.0); the component tests are
simulation, fixture or synthetic evidence as labelled in the last table.
Nothing is physical, replayed from hardware or learned.

### End-to-end run (default evaluator settings, `--moveit --ros-sim`)

`uv run --locked python scripts/capability_e2e.py --moveit --ros-sim` at
commit `d5454486`, run directory `runs/capability-e2e-20261202T073407Z/` (git-ignored; numbers
copied from its `summary.json`). Settings: development 5, held-out 20,
Wilson threshold 0.8, 4 workers, discovery seed 0 (3 presses per element,
2 slides per direction). Total wall time 55.2 s; every check passed.

**Discovery.** 28 trials on 4 elements in 4.54 s with 4 workers; model
`functional_capability_lab_v1_seed0`. It recovered the hidden wiring with
confidence 1.0 on every effect: `element_1` press -> lamp A momentary,
`element_2` press -> lamp B toggle, `element_3` -> nothing, `element_4`
slide -> lamp C set (one direction) and reset (the other); no other action
changed any lamp.

**Compilation** (all published as 1.0.0 by `classical[mujoco]`, on held-out
seeds 11000-11019; compile wall time 17.9 s for all five):

| Spec | Outcome | Development | Held-out | Wilson lower bound | Compile wall time |
| --- | --- | --- | --- | --- | --- |
| `panel.lamp_b.turn_on` | published `panel_lamp_b_turn_on_v1` | 5/5 | 20/20 | 0.839 | 3.36 s |
| `panel.lamp_c.turn_on` | published `panel_lamp_c_turn_on_v1` | 5/5 | 20/20 | 0.839 | 5.17 s |
| `panel.lamp_c.turn_off` | published `panel_lamp_c_turn_off_v1` | 5/5 | 20/20 | 0.839 | 5.08 s |
| `panel.lamp_a.pulse` | published `panel_lamp_a_pulse_v1` | 5/5 | 20/20 | 0.839 | 4.22 s |
| `panel.lamp_a.turn_on` (impossible by design) | failed on every rung, no trial run | - | - | - | 0.01 s |

For the impossible spec every rung recorded why: `classical[mujoco]` and
`agent_program` "cannot express the goal: momentary effects cannot hold a
state ..."; `classical[moveit]` unavailable (no bridge on the default port
in the main run); `learned_policy` and `rl_policy` unavailable (no
checkpoint configured).

**MCP.** `python -m sim2claw.capability serve-mcp` as a subprocess, driven
over stdio: `initialize` (protocol 2025-06-18) answered 0.73 s after
start, `tools/list` returned exactly the four published tools, and
`tools/call` succeeded for each, starting from the nominal lab (all lamps
off):

| Tool | Result | Lamps after | Server duration | Round trip |
| --- | --- | --- | --- | --- |
| `panel_lamp_a_pulse_v1` | success: lamp A was seen true during the run | all off | 0.381 s | 0.384 s |
| `panel_lamp_b_turn_on_v1` | success | lamp B on | 0.340 s | 0.343 s |
| `panel_lamp_c_turn_off_v1` | success | all off | 0.422 s | 0.424 s |
| `panel_lamp_c_turn_on_v1` | success | lamp C on | 0.498 s | 0.501 s |

One receipt per call (4), audit log `ok` 4 and `refused` 1. The server
printed nothing but JSON-RPC on stdout and exited 0 on EOF. Note that the
nominal start has lamp C already off, so the `turn_off` invocation proves
only that the program runs cleanly there; its certificate (random initial
lamp and switch state) is the evidence that it turns lamp C off.

**Physical refusal.** `tools/call panel_lamp_a_pulse_v1` with
`{"tier": "physical"}`: `isError: true`, success false, message "physical
execution requires the reviewed sim2claw physical gateway procedures; this
gateway runs simulation only", duration 0, no observations, no receipt
written, one audit row `refused` (tier `physical`, no receipt path).

**MoveIt rung.** The stack (`move_group` + `robot_state_publisher` + bridge,
workcell `lab`, tool site `left_press_tip`) was ready in 2.04 s (warm; the
first launch after `pixi install` took 9.2 s in a pilot run).
`panel.lamp_a.pulse` compiled with `classical[moveit]` first: development
5/5 in 4.87 s, held-out 20/20 on seeds 11000-11019 of its own
registry in 17.07 s, Wilson lower bound 0.839, published 1.0.0 in
`<run>/moveit/registry`; one gateway invocation succeeded in 0.79 s.
The stack stopped in 1.70 s with no process of the run left. MoveIt
plans are not deterministic (OMPL exposes no seed), so this certificate is
evidence for the program, not for a repeatable trajectory.

**MoveIt rung, slide program** (after the final review's fix wave; the run
above predates it and covers a press only). `uv run --locked python
scripts/capability_e2e.py --moveit --moveit-spec panel.lamp_c.turn_on
--development 2 --heldout 6 --threshold 0.5`, run directory
`runs/capfix-moveit-slide-20261202T081458Z/` (git-ignored): the stack was ready in 2.04 s with its
generated config in the run's own `moveit/moveit-config/`;
`panel.lamp_c.turn_on` (a slide of `element_4`) compiled with
`classical[moveit]` first: development 2/2 in 2.75 s, held-out 6/6 on seeds
11000-11005 of its own registry in 6.43 s, Wilson lower bound 0.610
(threshold 0.5), published 1.0.0; one gateway invocation turned lamp C on in
1.05 s; the stack stopped in 1.01 s with no process of the run left. These
are reduced settings: a slide through MoveIt has not been certified at the
default 20 held-out seeds. Before the fix the same compile failed every
trial: first because the primitives called a MuJoCo-planner-only method,
then because a Cartesian move through MoveIt holds the tool axis only to
0.15 rad and the following tool line corrected that in its first
millimetre (a joint jump); a tool line now re-aligns such an axis in place
first.

**ROS sim node.** `launch_sim.sh` started the node in 0.43 s (Kinex
interfaces already built; building them the first time took about 13 s in a
pilot run) and an rclpy client in the pixi `sim` environment read the
first `/kinex/so101_left/joint_state` (the five `left_*` arm joints at the
ready pose) and `/kinex/interface_panel/lamps` (`{"lamp_a": false,
"lamp_b": false, "lamp_c": false}`) 0.20 s after it started, then
49 joint states and 19 lamp messages in the next second
(simulation time 1.08 s at the end). The node stopped in 0.92 s
with no process of the run left.

### Per-component evidence

| Component | Tests | Proof class |
| --- | --- | --- |
| Lab, panel, simulated arm | `tests/test_capability_lab.py` | simulation |
| MuJoCo planner | `tests/test_capability_planner.py` | simulation |
| Constraint stages, primitives, discovery | `tests/test_capability_functional.py` | simulation (classification rules also on fixture trials) |
| Compiler, evaluator, executor, agent programs | `tests/test_capability_compiler.py` | simulation (real lab trials and certifications) |
| Gateway (policy, MCP, REST, receipts) | `tests/test_capability_gateway.py` | fixture: hand-built certified chains and a fake executor; the real executor behind the gateway is exercised by the compiler tests and the e2e run |
| Twin synchronizer | `tests/test_capability_twin.py` | synthetic: joint streams generated in the test (no recorded log, no ROS topic yet) against the MuJoCo workcell |
| Robot description, MoveIt bridge | `tests/test_capability_ros_description.py` (simulation: generated from the MuJoCo model), `tests/test_capability_moveit_bridge.py` (fixture: the HTTP layer against a fake backend), gated `tests/test_capability_moveit_integration.py` (simulation: live MoveIt planning in the lab) | as noted |
| Sim node, Kinex profiles | `tests/test_capability_ros_sim_node.py` (the node's core in-process; the gated part launches the node), `tests/test_capability_kinex_profiles.py` (profiles against the node's endpoints and Kinex's schema) | simulation |
| CLI, Kinex tools | `tests/test_capability_cli.py` | fixture registries; the Kinex tool modules are loaded in Node |
| End to end | `tests/test_capability_e2e.py` (reduced mode; gated ROS modes) | simulation |

## Deliberately deferred, and when to reopen

| Item | State | Reopen when |
| --- | --- | --- |
| **MJX** (GPU-batched MuJoCo) | Trials run on CPU MuJoCo in worker processes (well under a second of simulation work per trial; 25 trials of a spec in about 3-5 s with 4 workers). | Trial throughput becomes the bottleneck (thousands of seeds, a learned or RL rung). Selection still uses a separately owned CPU/fp32 evaluator. |
| **LeRobot / SmolVLA** (the `learned_policy` rung) | The rung reports "no learned-policy (VLA) checkpoint is configured". | A goal the classical and agent rungs cannot express, plus a dataset and a checkpoint. It is certified by the same frozen evaluator; training never promotes itself; Mac MPS and CUDA may train differently. |
| **Reinforcement learning** (the `rl_policy` rung) | The rung reports "no reinforcement-learning policy checkpoint is configured". | Same as above, plus a reward and a bounded compute budget (paid compute stopped as soon as the task ends). |
| **Intrinsic** platform integration | Not integrated; no Intrinsic SDK or service is used. | The user selects it as a runtime or orchestration target and access exists. |
| **Physical tier** | Always refused by the gateway. | Only through the reviewed physical gateway procedures: a reviewed gateway as the single robot path, current device and calibration identity, physical read-only evidence before any motion, its own proof class. A simulation certificate is never relabelled as physical evidence. |
| **Kinex loaded on a Linux host** | Profiles validated against Kinex's schema; ROS side driven with rclpy on macOS. | A linux-64 host (or VM) with the pixi `sim` environment: run Kinex 1.1.4 on the same host as the node (loopback discovery), load `.kinex/devices/`, and record Kinex-in-the-loop evidence. |

Known limitations that stay open:

- The simulated SO-101 actuators are much stiffer than the hardware's P-only
  servos (gravity sag of a fraction of a millimetre versus the real arm's
  gain droop); this is a sim-to-real fidelity gap, not a solved problem.
- MoveIt plans are not deterministic; the MuJoCo planner stays first on the
  ladder and is the deterministic, seeded backend.
- `launch_moveit.sh` runs `fastdds shm clean`, which leaves Fast DDS port
  files (`/tmp/boost_interprocess/fastdds_port*`) behind; the e2e run
  reports them (one `fastdds_port*` file in the run above). `launch_sim.sh` removes its own.
- Held-out seeds are single-use per registry (the certification ledger is
  bound to its registry): two registries may certify different programs on
  the same seed values, as the main and MoveIt registries of the e2e run do.
- Arm self-contact is checked in the action primitives, not yet in the
  planner or the simulated device.
- A publication's `status` and `allowed_tiers` are not covered by the hash
  chain (`status` must change on revocation). The gateway therefore also
  checks the hash-verified spec's `required_tier`, so an edited
  `allowed_tiers` can only make a tool less callable, but an edited `status`
  can hide or re-activate a version. Reopen when the registry gets a signed
  or append-only revocation log.
- The e2e driver's `checks` require the MoveIt rung to have run, not to have
  published; read `moveit.status` for the outcome.
