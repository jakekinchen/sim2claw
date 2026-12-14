# Decision 0014: Managed robotics execution and intelligence substitutability

Status: proposed for owner review; documentation-only strategic direction
Date: 2026-12-14 America/Chicago

## Context and scope

Gyroid should become a coherent agentic robotics workspace, not a collection
of competing runtimes. The owner has directed consolidation, minimal agent
interfaces, unified experience acquisition and local-first execution with
frontier-assisted bootstrapping and progressive inference localization.
This decision guides successor software work; it does not activate a campaign.
The generated GOAL.md, live role compiler, frozen contracts, native evaluators
and hardware authority remain authoritative within their scopes. In particular,
OR156 remains at its existing external-input boundary.

Lento/Min ARI ([paper](https://arxiv.org/abs/2612.18627), [RPent](https://github.com/RLinf/RPent))
and Binh Pham's [robot-use VLM post-training article](https://garden.binhph.am/articles/post-training-robot-use-vlm)
are research references, not adopted dependencies or reproduced Gyroid results.
Prefer the managed structured-action interface as the engineering default.
Use the latter work's constructive teachers and experience-generation ideas
where useful; do not preserve alternate abstractions merely for symmetry.
A measured generalization, reliability or efficiency gain can justify changing
the default. Neither checkpoint nor its portability is assumed verified.

## Decision

One canonical execution semantics, not necessarily one process, transport,
language, simulator or actuator ABI. Intelligence providers, operator clients
and policy backends are substitutable; the runtime owns deterministic execution
and safety. Keep native high-frequency policy/control loops out of the
reasoning loop. Expose only the necessary, embodiment- and task-relevant
capabilities to a model; the internal registry can be richer.

| Layer | Owns | Reuse first |
| --- | --- | --- |
| Studio / operator | Task intent, inspection, explicit controls, timeline | Studio and local workbench |
| Task orchestration / provider | Semantic interpretation, uncertain grounding, goal decomposition, action selection, novel recovery | Codex/frontier agent harness initially; existing orchestrator/provider seam; qualified local VLM adapters later |
| Agent-facing capability gateway | Discovery, per-client permission, schema validation, versioned invocation | Capability gateway and certified registry |
| Managed execution | Preconditions, frames, planning, measured completion, scheduling, bounded recovery, fresh observations, cancellation, safe terminal state | Action harness lifecycle and domain primitives/planners |
| Embodiment adapter / hardware boundary | Native commands, feedback, watchdogs and hardware-specific enforcement | Existing simulation adapters and reviewed physical gateway |
| Evidence and learning | Trace lineage, independent admission/certification, twin qualification and data derivation | Source episodes, action receipts, SAIL/ClawLoop and compiler/evaluator |

The gateway exposing model tools and the sole reviewed hardware gateway are
different trust boundaries. Never let a model, ROS device, MCP client,
planner or code interpreter bypass the physical gateway. Simulation permission,
read-only perception, certification and physical task authority are distinct.

Prefer classical or already certified behaviors where they meet a frozen task
gate. Use model reasoning, learned policies or RL when a demonstrated gap
justifies them, not to replace deterministic functionality that already works.
Preserve the existing compiler's evidence-gated escalation; its current
panel-specific ladder is not a universal theorem about all tasks. The
pick/place state machine likewise remains a domain implementation; do not
require locomotion or button presses to traverse grasp/lift/place phases.

## Intelligence strategy: frontier-assisted bootstrapping

Local-first execution is not local-first inference. Initially use the existing
Codex harness (cloud-hosted frontier reasoning), other explicitly authorized
frontier providers where useful, and deterministic teachers to develop,
discover, test and operate capabilities in the permitted environment. The
agent interacts through the managed runtime; the simulator, native control
loops, hardware safety boundary, evaluation and evidence storage stay local
or at the edge. Cloud reasoning must never be a motor-control or safety-loop
dependency. Reuse the existing harness; no mandatory new cloud provider,
billing arrangement, routing layer or parallel execution path.

Qualify local multimodal inference early, in parallel once the action and
observation seam is clear. Local model availability, conversion, performance
and parity are not prerequisites for runtime integration, capability
discovery or initial acquisition. Compare local candidates with the frontier
reference and classical baseline under comparable tasks, observations and
authority; document any harness/compute differences. Use bounded local
models for routine reasoning or high-volume simulation experience when
independent evaluation shows acceptable task success, recovery, generality,
latency and resource use for that workload. Keep frontier reasoning available
for harder or novel problems; do not add automatic model routing until a
measured need justifies it. Keep certified deterministic skills first when
sufficient, regardless of where reasoning occurs.

Collect provider/model and harness identity, decision inputs/outputs,
requested and executed actions, costs and independent outcomes from the
start so that early frontier-assisted work contributes reusable evidence.
A cloud provider, subscription, or existing tool access is not additional
authorization to transmit sensitive observations, use paid compute, access
hardware or start an unattended campaign. Preserve existing data handling,
budget, execution and evaluation boundaries.

## Execution and observation semantics

Converge existing contracts through a narrow adapter and compatibility tests
before inventing a new schema. The first agent-facing slice should expose
bounded pose or relative motion, gripper control, reliable grounding/observation
and task completion where supported. Certified composite capabilities may
also be exposed selectively. These are candidate capability categories, not
a mandatory set of five functions or a frozen API. Preserve explicit frame,
units, tool/embodiment, calibration and version identities; a five-axis arm
must refuse infeasible six-axis poses rather than silently projecting them.

A request binds its unique invocation identity, target and current observation
or world revision, authority tier, applicable capability/adapter identity,
deadline and constraints. The runtime validates feasibility, freshness and
permissions, then executes against measured feedback using the native loop.
It owns settling, completion criteria, observation synchronization, deadlines
and safe cleanup; routine movement never requires an agent to guess a sleep
duration or repeatedly poll. Allow event-conditioned observation or bounded
dwell only for tasks whose temporal behavior is material. Return abstention
or an observation request when localization is unreliable; never substitute
simulator privileged state for a deployable observation.

Return an acknowledgement separately from execution outcome. Short actions
may return a terminal result synchronously; longer actions may return a
handle and emit completion events. Both share status and receipt semantics:
succeeded, failed, blocked, refused, timed out or cancelled, with measured
postcondition, reason and relevant fresh observation (or an explicit
unavailable/stale status). A duplicate request must not actuate twice; a
cancelled or timed-out action requires a verified safe disposition or an
explicit unknown/fault requiring operator intervention. Recheck authorization
and preconditions before dispatch; serialize conflicting device ownership.
Model-declared completion is intent, never evaluator-owned task success.

Keep full native traces out of the model prompt, retain them immutably for
inspection and replay, and select bounded relevant context for each decision.
Keep raw joint actions, timing, units and policy ABIs native and preserve
commanded versus measured state. No new generic scripting surface, wait
primitive, registry, model router or unified control daemon without a
demonstrated need. Existing reviewed bounded agent programs may remain
compiler/acquisition backends; their constraints do not constitute a
general-purpose sandbox and they acquire no physical authority.

## Integration with existing work (pinned review inputs)

These are branch snapshots, not claims about what is merged or locally running.

- [Capability stack README](https://github.com/jakekinchen/sim2claw/blob/c16959bde636dca47df6ac7482beec83bbe8a35c/docs/capability-stack/README.md)
  and [December implementation plan](https://github.com/jakekinchen/sim2claw/blob/c16959bde636dca47df6ac7482beec83bbe8a35c/docs/superpowers/plans/2026-12-01-capability-stack.md):
  retain the registry, compiler, frozen evaluator, MCP/REST policy boundary,
  ArmDevice/MotionPlanner protocols, constraints and ROS/MoveIt integration.
  Existing physical requests are refused and learned/RL rungs are deferred.
  The successor milestone is integration, not a second registry or planner.
  When this branch is integrated, link its plan to this decision instead of
  copying its historical Tasks 1–10 into the main roadmap.
- [Action harness contracts](https://github.com/jakekinchen/sim2claw/blob/3d69e8ea3543aca070dcd5e2747d0b2d238e0122/src/sim2claw/action_harness/contracts.py)
  and [runner](https://github.com/jakekinchen/sim2claw/blob/3d69e8ea3543aca070dcd5e2747d0b2d238e0122/src/sim2claw/action_harness/lifecycle.py):
  reuse ObservationContract, phase outcomes, provenance and safe finalization;
  generalize only the common invocation/outcome seam, not every task phase.
  Preserve its physical adapter's sole reviewed gateway.
- [Neon localization](https://github.com/jakekinchen/sim2claw/blob/c895f753544b02cf98b51c0aeb4be08a711f863d/docs/NEON_BOARD_PAWN_LOCALIZATION.md)
  and [collection review](https://github.com/jakekinchen/sim2claw/blob/c895f753544b02cf98b51c0aeb4be08a711f863d/docs/research/2026-12-13-neon-collection.md):
  reuse calibration and uncertainty/abstention contracts, SkillBridge geometry,
  measured-controller and release checks. Saved-image and simulated results
  do not establish physical pick/place readiness; unresolved startup, support,
  power-transition and release evidence remains a separate qualification lane.
- [Local workbench harness](https://github.com/jakekinchen/sim2claw/blob/e30be5a626617a5601b521bb6c747b136161b609/src/sim2claw/harness.py):
  retain the offline API/Swift workbench as operator and replay surfaces, not
  another execution authority. The branch does not prove local VLM inference.
- [Unified experience acquisition proposal](https://github.com/jakekinchen/sim2claw/blob/c0bc89285d5553669618a35e158b9175d27b63fa/docs/BUILD_PLAN.md):
  retain the owner direction in Phase 4D of the [build plan](../BUILD_PLAN.md).
  Reference [canonical source episodes](0007-canonical-manipulation-source-episodes.md)
  and independent admission verdicts rather than rewriting source data.

## Ordered successor work

These are dependencies and proposed acceptance gates, not active task cards.

1. **Contract and branch reconciliation (first).** Compare actual local and
   published heads with owners; inventory duplicated observation/action,
   execution, ownership and receipt semantics. Choose the smallest compatible
   existing seam. Do not bulk-merge preservation branches or replace the
   capability compiler. Document migration and conformance against the
   current action-harness, capability-stack and physical-gateway contracts.
2. **Simulation execution seam.** Show one existing pick/place and one
   existing panel interaction through common request/outcome semantics while
   preserving their native lifecycle and evaluator. Exercise stale frame,
   invalid action, duplicate, blocked motion, timeout, cancellation, lost
   observation, conflicting lease and refusal fixtures. No serial/camera/
   hardware I/O. Require matching trace identities and no silent action
   mutation. Keep existing tests and golden receipts intact.
3. **Frontier-assisted baseline and parallel local inference canary.** Use
   Codex through the existing harness for initial agentic development and
   simulation trials within existing authority, recording a reproducible
   frontier reference alongside deterministic baselines. Reuse the existing
   provider seam to qualify a single MLX-VLM backend with saved images and
   structured actions; pin checkpoint, processor, quantization, prompt/adapter
   and runtime versions. Compare available base models and fine-tuned
   candidates (Lento, Binh's Gemma if compatible/available) against those
   references. Keep interface and observations comparable; separate model-
   native interface comparisons as explicit ablations. This local canary is
   non-blocking: it may fail or be deferred without blocking runtime work.
   Validate schema/action parity, grounding, memory peak, prefill/decode/
   perception latency, end-to-end task time and refusal/recovery. If conversion
   fails, retain the blocker and try a supported candidate rather than
   reimplementing NVIDIA serving infrastructure. No inference speed or
   checkpoint compatibility claim before measurement.
4. **Experience envelope and replay.** Map existing source episodes, action
   receipts, gateway records and native adapters to a small versioned index
   of immutable evidence; add only missing decision-level fields. Include
   source, policy/model/interface/runtime identity, task/scene/embodiment,
   observation/frame/clock, requested and realized action, uncertainty,
   interventions, termination, evaluator and admission outcome. Preserve
   rejected and failed traces; keep proof classes and train/held-out identities
   separate. Fixture adapters for constructive sim and historical teleop
   precede any acquisition run. No privileged teacher/evaluator state leaks
   into deployable VLM inputs.
5. **Bounded experience acquisition; progressively localize inference.**
   After the applicable software gates, propose a locally executed simulation
   campaign with constructive teachers, Codex/frontier-assisted exploration,
   randomized scenarios and recovery cases. Local inference is optional until
   qualified for a given workload. Compare autonomous-only, demonstration-
   seeded and hybrid methods on frozen equivalent tasks, budgets and
   independent evaluators; measure provider cost and marginal local energy
   separately. A local-inference canary is not a prerequisite for acquisition.
   Report task success/generalization, intervention minutes, decisions and
   tokens per successful task, compute/wall time, useful admitted episodes per
   compute-hour, energy when measured, and safety refusals. Count rejected
   episodes too; do not optimize raw volume. Use existing workers, receipts
   and explicit resource ceilings. Teleoperation is optional, not mandatory.
6. **Physical qualification (independent).** Continue Neon and native safety/
   fidelity work without model-driven motion authority. Require exact hardware
   and calibration identity, independent readiness and supported startup/
   release evidence, shadow checks, reviewed gateway and separately authorized
   bounded canary. Never infer readiness from a simulated episode or a local
   model benchmark. Keep existing stops, thresholds and frozen gates.
7. **Learning only for a measured gap.** Reuse the existing capability
   compiler, source adapters and separate CPU/fp32 evaluator. Try constructive
   or verified skills first and supervised imitation before RL when suitable.
   Train/fine-tune only with approved data, a held-out split, a named deficiency
   and resource budget. Reuse SAIL to diagnose structural simulator error;
   no action rewriting in action-frozen studies. A policy cannot promote
   itself, and a new model must not invalidate a previously frozen experiment.

## Local-first execution compute and interoperability

The [shared workcell plan](../operations/SHARED_WORKCELL.md) already records an
M3 Ultra / 96 GiB workstation at inspection time; recheck current available
memory and competing jobs before selecting precision and concurrency. Prefer
existing Mac simulation, runtime and training resources for applicable jobs.
Initially leverage authorized cloud frontier reasoning; shift inference to the
Mac for independently qualified workloads. Record actual wall power
where available; electricity is a marginal expense, not total cost, and
throughput, memory, cooling, storage and workload contention matter.
A future DGX Spark is an optional CUDA node for compatible inference/training
or research tooling, not a prerequisite or a promised speedup. Preserve
native Mac/Metal/MPS and CPU reference evaluators. Do not acquire hardware,
download models, start jobs or spend money on authority from this decision.

MicroDuck retains native locomotion policy timing, actions and evaluator;
Fleet Ops retains mission/lease/incident authority. Share task-level
capability, event and evidence metadata only when needed. Follow the existing
workspace exchange and arm/duck workcell gates rather than standardizing all
actuators or merging native runtimes. A metadata conformance result is not
policy portability or multi-robot physical readiness.

## Acceptance and reopening

A later implementation slice is accepted only with its scoped conformance and
negative tests, independently evaluated outcomes and exact receipt identities.
Compare alternate interfaces on equal tasks, information access and budgets
where possible; disclose unequal model training or interface-native conditions.
Use the simpler approach unless additional complexity provides a demonstrated
benefit. This decision authorizes no campaign activation, physical access,
training, promotion or paid compute. No frozen contracts or live-state files
are changed by the planning amendment.
