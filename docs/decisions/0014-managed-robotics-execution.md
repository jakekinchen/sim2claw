# Decision 0014: Managed robotics execution and intelligence substitutability

**Proposed for owner review** · 2026-12-14 America/Chicago · Planning only

Gyroid should be useful in a workspace where it has **zero task skills**.
Give the agent bounded ways to observe, measure and try a method. As evidence
accumulates, let it delegate more of the job. The first product test is
whether one ordinary request can combine existing abilities in a way that
was never rehearsed, with the intended result independently verified.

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

Use a single execution contract across providers, clients and policy
backends. Keep high-frequency feedback and enforcement local. The agent can
select a bounded primitive, compose several, or invoke a qualified routine
through the same runtime. Neither certification nor a more capable model
expands the permitted action space.

| Layer | Owns | Reuse first |
| --- | --- | --- |
| Studio / operator | Task intent, inspection, explicit controls, timeline | Studio and local workbench |
| Task orchestration / provider | Semantic interpretation, uncertain grounding, goal decomposition, action selection, novel recovery | Codex/frontier agent harness initially; existing orchestrator/provider seam; qualified local VLM adapters later |
| Agent-facing capability gateway | Expose permitted primitives and optional routines, check caller scope and schema, bind versions | Existing gateway, adapter capabilities and certified registry |
| Workspace estimates | Frames, calibration, timing, object hypotheses, uncertainty, validity and scope of supporting evidence | Existing observation contracts, calibration records, WorldBundle and episode references |
| Managed execution | Preconditions, frames, planning, measured completion, scheduling, bounded recovery, fresh observations, cancellation, safe terminal state | Action harness lifecycle and domain primitives/planners |
| Embodiment adapter / hardware boundary | Native commands, feedback, watchdogs and hardware-specific enforcement | Existing simulation adapters and reviewed physical gateway |
| Evidence and learning | Trace lineage, independent admission/certification, twin qualification and data derivation | Source episodes, action receipts, SAIL/ClawLoop and compiler/evaluator |

The gateway exposing model tools and the sole reviewed hardware gateway are
different trust boundaries. Never let a model, ROS device, MCP client,
planner or code interpreter bypass the physical gateway. Simulation permission,
read-only perception, certification and physical task authority are distinct.

For a known job, prefer the simplest independently qualified behavior that
meets the task gate. For a new job, try binding different parameters and
composing existing behaviors before adding a skill or training a policy.
Preserve the existing compiler's evidence-gated escalation; its current
panel-specific ladder is not a universal theorem about all tasks. The
pick/place state machine likewise remains a domain implementation; do not
require locomotion or button presses to traverse grasp/lift/place phases.

## Starting in an unfamiliar workspace

Commission only what the requested job needs. Reuse valid evidence on a
return visit. A missing skill should lead to measurement or a bounded
experiment if permitted. A missing permission or an unknown safe operating
region must never trigger exploratory motion.

| Question | Action through the same runtime | Evidence needed to proceed |
| --- | --- | --- |
| What can I observe here? | Inspect the adapter's declared sensors, controlled axes, available views, tool, frames, limits and permissions. Start with available passive observations. | A time-aligned view with uncertainty, occlusions and unknown regions marked. With no admissible view, request specific missing evidence or stop. |
| Where can I move? | Register the relevant workspace and check calibration on independent landmarks. An active viewpoint change is a motion request, allowed only inside an already established envelope. | Frame transforms, residuals and a bounded usable region. A missing world transform cannot justify a motion that depends on that transform. |
| How does this robot respond? | Where needed, compare permitted contact-free test motions with measured response. Estimate only identifiable quantities such as latency, tracking error or repeatability. | Validate predictions on separate motions. Keep weakly identified parameters unknown and reduce scope or stop if they matter to this task. |
| How does this object behave? | Where contact is separately permitted, compare bounded methods on suitable test objects. Vary one factor such as approach direction under matched starting conditions. | Record attempts, misses, slip, displacement, retention, release, uncertainty, resets and effort. Check the result on a fresh case before relying on a method. |

For example, compare two approaches to the same part on matched development
layouts. Estimate how often each method completes the transfer and leaves
the part usable for the next step. Include failed attempts, elapsed time,
resets and operator help. A quick pickup that prevents the next operation
fails the sequence. Stop probing once the evidence supports a method for
this job or the budget is spent. If neither method qualifies, report the
remaining uncertainty. A handling estimate can guide the next choice
without becoming a certified skill.

Attach estimates to the relevant robot, tool, sensor, object class, frame
and workspace revisions with their evidence and range of validity. A
camera bump invalidates dependent geometry and queued targets. A gripper
change invalidates affected contact assumptions. Invalidate affected
handoffs and recheck only the missing dependencies before resuming.
Changing a method, issuing a retry or switching models cannot reset the
shared time, motion, contact, intervention or compute budget.

Start with deliberately unfamiliar **simulation** fixtures. A proposed
probe states the unknown, observable result that would change the decision,
limits, stop condition and disposition if interrupted. Decline a probe whose
outcome cannot distinguish the alternatives or whose reset or safe stop is
unsupported. Reuse [staged identification](0010-recorded-action-replay-and-staged-sysid.md)
for fitting and validation where applicable. Workspace readiness is specific
to the job and evidence class. It grants no physical access.

## Choosing how much to delegate

Expose a small, relevant set of supported observations, trajectory previews,
bounded pose changes and gripper requests even with an empty task registry.
Apply the same authorization, collision and feasibility checks, leases,
timeouts, cancellation and receipts at every level. Separate what the
provider **sees** from what the runtime **permits**. A primitive-only view
must remain testable even after a library exists.

For each reusable skill, declare parameters and ranges, observable entry
conditions, effects and protected invariants, evidence required on exit,
failure reasons, retry limits and safe interruption points. On an uncertain
grasp, return the observed change, uncertainty and available next checks
before another discretionary attempt. Record every internal attempt.
Automatic protective responses remain local and immediate. A routine must
yield at a safe boundary before the agent changes strategy. Never leave
control or a held object dependent on a network reply.

At each handoff, check the actual result against the next step's entry
conditions. Preserve identity and the original goal across re-observation.
If a condition no longer holds, reacquire evidence, recover within scope
or stop. A completed movement, a verified subgoal and a verified whole job
are three different outcomes. Qualify transitions on preceding stages'
actual endpoints and full sequences without resets. Use [Decision 0009](0009-pawn-bidirectional-composability-evaluation.md)
as an endpoint diagnostic only. Keep geometry and thresholds specific to
each task and workcell.

[Apple AMP §2D.2](https://arxiv.org/html/2611.09892v4#S2.SS4.SSS2)
found that adding optional pick/place routines hurt the four strongest
models in its comparison even though direct control remained available.
[Figure 4M](https://arxiv.org/html/2611.09892v4#S2.SS3) separately found
benefits from inheriting another model's experience. Test assistance and
experience transfer independently. Neither result prescribes a permanent
interface for a model tier. [Experience-time Scaling, Figure 13](https://experience-time-scaling.github.io/#where-the-gains-from-rl-come-from)
motivates whole-job practice after isolated rehearsal. These are external
results. Gyroid needs its own qualification evidence.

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
measured need justifies it. Select the level of delegation by observed
workload results, regardless of where reasoning occurs.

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

### Two independent checks for simulator dependence

The simulator owns dynamics and sensor synthesis. At decision time, the
agent **and every execution branch** may consume only the declared sensor
stream, measured state, public calibration, authorized goal and their
observable derivatives. Include capture, arrival and decision times,
uncertainty and missing measurements. Native feedback can be faster than
the agent's view. The information must still exist on the target device.

1. **Observation check.** Construct the decision view from an allowlist,
   including nested history, identifiers, paths, status and error messages.
   Keep hidden fixture labels, true object identities and poses, exact
   simulator contacts and evaluation results out of the view. Exercise real
   serialization, including failures and retries. Use opaque case IDs.
2. **Execution check.** Restrict planning, grasp detection, carry, recovery
   and completion to observable inputs. With identical sensor streams,
   goals and controller state, changing only private labels or scoring data
   must leave actions and branches unchanged. Then vary the sensor evidence
   for a miss or slip and require appropriate correction or abstention.
   Test closed-loop motion as well as recorded decisions.

Separate privileged simulation setup, resets, constructive teachers and the
independent evaluator from the deployable path. Retain private truth for
scoring and audit. A privileged demonstration can inform development only
with explicit lineage and independent admission. Its success cannot
qualify an observable controller. Development feedback may guide the next
revision between rounds. Keep hidden validation traces out of that loop.

**Why both checks matter.** In the separate Gyroid checkout at `d3f3fc4`,
the executor forwards execution metrics into history, and the chess
routine consults simulated pawn height before transport. In the v4 saved
simulation review, all 243 proposed action kinds and parameters matched
without history. This leaves the motion routine untested under observable
feedback. A separate selector probe changed the proposed source correctly
in 31/31 discriminating scenes by reordering eligible squares. No alternate
move was executed. Keep those cases as development diagnostics only.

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
3. **Experience envelope and replay.** Map existing source episodes, action
   receipts, gateway records and native adapters to a small versioned index
   of immutable evidence; add only missing decision-level fields. Include
   source, policy/model/interface/runtime identity, task/scene/embodiment,
   observation/frame/clock, requested and realized action, uncertainty,
   interventions, termination, evaluator and admission outcome. Preserve
   rejected and failed traces; keep proof classes and train/held-out identities
   separate. Fixture adapters for constructive sim and historical teleop
   precede any acquisition run. Pass both simulator-dependence checks
   before counting a result as evidence for deployment-compatible practice.
4. **First product benchmark.** Demonstrate commissioning in an unfamiliar
   simulated workspace with no task routines, then explicit parameter
   binding and a Codex-driven composition on fresh cases. Compare against
   deterministic execution. Test handoffs from the first sequence onward.
   Freeze the benchmark before improving the library. See the
   [build plan](../BUILD_PLAN.md#first-product-benchmark) for controls.
   In parallel, once the interface is stable, try one MLX-VLM adapter on
   saved observations and bounded simulation. Pin the model, processor,
   quantization, prompt, adapter and runtime. Record grounding, action
   parity, memory, perception and inference latency, recovery and total
   time. If conversion fails, record the blocker and try a supported
   candidate. This canary never blocks the frontier baseline.
5. **Bounded practice and measured transfer.**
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
   Keep the executing library fixed within a round. An improvement agent
   may compare development traces, branch simulator checkpoints, and
   propose changes to code, parameters or concise usage notes. Validate
   from ordinary starts after targeted practice. The independent compiler
   and evaluator decide promotion and rollback eligibility.

   Measure each proposed addition against the prior version on paired
   unseen combinations, including regressions, cost and human effort.
   Consolidate overlapping routines, retain job-specific improvements as
   scoped recipes, replace dominated versions and retire stale entries
   from discovery. Preserve old receipts, version bindings and rollback
   history. Recheck dependent compositions before advertising them.
   Compare the same frozen versions across providers before claiming
   that cheaper models inherited an improvement.
6. **Physical qualification (independent).** Continue Neon and native safety/
   fidelity work without model-driven motion authority. Require exact hardware
   and calibration identity, independent readiness and supported startup/
   release evidence, shadow checks, reviewed gateway and separately authorized
   bounded canary. Never infer readiness from a simulated episode or a local
   model benchmark. Keep existing stops, thresholds and frozen gates.
7. **Weight training only for a measured gap.** Reuse the existing capability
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
