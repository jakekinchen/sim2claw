# Manual Build Plan

The build proceeds from requirements to fresh implementation. No phase imports
implementation from `sim2claw-imported-archive`.

## Forward architecture direction — 2026-12-14

[Decision 0014](decisions/0014-managed-robotics-execution.md) defines the
proposed common execution boundary and dependency order for future Gyroid
integration. It reconciles the December capability stack, action harness,
Neon qualification, Studio orchestration and experience acquisition without
creating a parallel robotics stack. Bootstrap agentic reasoning using Codex
and authorized frontier inference, execute locally, and qualify cheaper local
inference progressively without blocking the runtime. It is a roadmap, not
a new live campaign.

**Next product milestone.** Can an agent enter an unfamiliar simulated
workspace and fulfill a new request without coaching, using capabilities
we already have? Follow the [first product benchmark](#first-product-benchmark)
before scaling autonomous practice. Phase 4D describes the evidence used
throughout. Phase 5 supplies the execution and evaluation path.

The July implementation state and frozen research claims below remain
historical evidence; the live manifest and role compiler govern execution.

## Current implementation state — 2026-07-18

The owner-directed Polycam chess-table request advanced the repository through
the runtime foundation and the photo-aligned portion of Phase 2:

- Phase 1 runtime bootstrap, lock, Mac doctor, and NVIDIA/EGL fail-closed
  contract are implemented.
- A fresh table-and-chess MuJoCo scene with two articulated SO-101 arms
  compiles, settles, and renders on Mac.
- The correction photo's major workcell elements are represented, with every
  non-RoomPlan transform labeled as a visual estimate.
- Phase 3 now has one frozen chess-rook task, disjoint training/evaluation
  seeds, and a separately invoked CPU/fp32 consequence evaluator.
- Phase 4 has one narrow state-based ACT imitation-learning slice and a passed
  held-out episode. It also has a separate language/RGB GR00T N1.7 dataset and
  frozen sparse-board pick/place evaluator. Official loader, post-training,
  learned-policy consequences, broader occupancy, and promotion remain open.
- The next primary learning program is a new hierarchical, goal-conditioned
  state ACT lane. The old rook-lift task remains frozen. The new lane will use
  continuous object/target poses, object- and target-relative demonstration
  retargeting, strict MuJoCo validation, combinatorial held-outs, and the GR00T
  task's evaluator semantics. GR00T remains the RGB/language challenger.
- Five owner-local physical pawn teleoperation sources are now checksummed and
  indexed by `configs/data/physical_teleop_episode_intake_20260718.json`. They
  contain 2,186 joint/action samples and finalized C922 videos, but zero rows
  are admitted: three move labels conflict with recorder metadata, one episode
  is push-only, all formal outcomes remain unreviewed, and authoritative
  piece/target poses plus physical consequence verdicts are absent.
- The final product scorecard is frozen in
  `configs/evaluations/pawn_rank12_bidirectional_v1.json`: 16 directed pawn
  transfers covering A1↔A2 through H1↔H2, three fixed simulation realizations
  per case, zero evaluator training rows, and one separately reported physical
  trial per directed case. It is a task-coverage benchmark; compositional
  generalization remains a separate held-out claim.

## Phase 0 — Documentation boundary

Preserve the available documents with exact byte identities, mark them as
inert reference history, and define fresh active rules and goals. This phase is
complete when the new repository contains documentation only.

## Phase 1 — Runtime foundation

Select Python, MuJoCo, LeRobot, PyTorch, and supporting upstream pins. Document
Mac and NVIDIA host requirements. Implement a new bootstrap that creates one
runtime and a doctor that reports exact dependency and accelerator state.

Gate: a clean clone can create the runtime, and unsupported hosts fail closed.

## Phase 2 — Simulator foundation

Create a minimal SO-101 workcell from reviewed upstream robot geometry and a
new repo-native scene definition. Keep rollout and rendering in process. Add a
small simulator command that compiles, steps, and renders without camera,
network, optimizer, or hardware access.

Gate: fresh Mac proof plus a contract-tested NVIDIA/EGL preflight.

## Phase 3 — Task and evaluator contracts

Define the first task through registry data, freeze training and held-out
seeds, and implement a separately invoked CPU/fp32 evaluator. Do this before
training code exists.

Gate: disjoint seeds, deterministic verdict fixtures, and cross-host-identical
evaluator output.

## Phase 4 — Data and learning lanes

Add short state episodes and one state-RL baseline. Add ACT only after the
dataset and evaluator contracts are stable. Introduce PI0.5 on NVIDIA as a
separate bounded experiment; do not let VLA work block the first end-to-end
simulator path.

Gate: immutable run receipts, separately owned evaluation decisions, and
replayable counterexamples.

### Phase 4A — Frozen narrow ACT proof

Preserve `chess_rook_lift_v1`, its timed/phase-conditioned input, checkpoint,
and receipt as immutable evidence for one fixed simulation task. Do not broaden
its claim or use it as the mutable base for general pick-and-place.

Gate: existing task/config/checkpoint identities remain unchanged.

### Phase 4B — State/goal contract and retargeting foundation

Create `chess_pick_place_act_state_v1` with joint/velocity, end-effector,
gripper, selected-piece, continuous-target, relative-transform, and
object-family inputs. Remove fixed episode/phase progress. Freeze observable
skill transitions, generator lineage, continuous pose cells,
object/destination holdouts, distractors, seeds, and the placement consequence
gates before producing training rows.

Implement source-trajectory segmentation in object/target frames, collision-
free connecting motion, SO-101 IK, full MuJoCo replay, and strict-success
admission. Every candidate records source and transform lineage plus an explicit
rejection reason. Retargeted data is a dataset result, not policy proof.

Gate: schema/negative fixtures pass, zero held-out rows are proven, and a
deterministic mini-batch of candidates reproduces accepted/rejected verdicts.

### Phase 4C — Hierarchical ACT curriculum

Use planned/constructive free-space stand-off, transit, and retreat first; use
ACT for contact-sensitive grasp/lift and place/release. Debug separate skill
policies before testing a shared model conditioned on an observable skill
token. Progress only through:

1. variable-pose grasp/lift;
2. variable-target placement from already grasped state;
3. sparse-board full pick/place;
4. object/target-pair and continuous-pose-cell held-outs;
5. nearby-distractor and full-board collision avoidance; and
6. corrective recovery under frozen perturbations.

Gate: the separately owned CPU/fp32 evaluator passes every consequence and
action-ownership gate for the declared rung. Planned stages and actions remain
explicit in the claim.

### Phase 4D — Unified experience acquisition (owner direction, 2026-12-14)

Treat teleoperation as an optional experience source, not a prerequisite for
skill acquisition. Preserve previous teleoperation cohorts and frozen
experiments as historical evidence; the earlier 10–20 demonstration /
500–2,000 episode recipe is a comparison baseline, not a required quota.

Use a common versioned experience envelope across constructive simulation
teachers, Codex/frontier-assisted exploration, qualified local model trials,
motion planning, simulated exploration/RL, authorized physical
practice, retrieved or egocentric demonstrations, and operator teleoperation.
Code-as-policy is an optional experimental teacher, not a parallel runtime. Record
task and embodiment identity, source type, observation/action timestamps and
frames, commands versus measured state, uncertainty, intervention provenance,
termination, outcomes, evaluator identity and admission/rejection reasons.
Keep raw evidence immutable; adapters normalize metadata without pretending
different proof classes or action spaces are interchangeable. Reference the
existing canonical source episode and action receipts by identity; add decision
observations, requested actions, executed outcomes and model/runtime lineage
only where not already represented. Do not duplicate native telemetry.

Select acquisition methods by expected information gain, cost, safety and
evidence quality, deterministically when possible. Prefer constructive experts,
executable hypotheses and simulation;
request additional viewpoints when geometry is uncertain; request human
guidance when autonomous discovery is inefficient or the objective is
ambiguous. Learned ACT/VLA/flow-matching policies may distill validated
agent-generated or human trajectories; RL may refine contact-sensitive
behavior. Prefer supervised imitation of verified demonstrations before RL
when a learning deficit is identified; no particular learning method is mandatory. A separate evaluator
owns reward/outcome verification and promotion; no self-certified success.

For an unfamiliar workspace, collect the smallest amount of evidence that
resolves a decision. Record the prior uncertainty, proposed probe, alternative
methods, accepted action, measured outcome, new estimate and residual unknowns.
Keep confidence and validity tied to the relevant setup. Distinguish a fresh
frame from a viewpoint change that requires motion. Fiducials are optional.
Begin with saved observations and simulated sensors. Physical capture and
movement require their own authority.

First proposed software slice: map existing episode/source-recorder,
gateway, SkillBridge and Neon localization interfaces to the envelope; build
fixture adapters for constructive simulation and existing teleop evidence,
plus an abstention/additional-observation request. Keep physical execution
disabled. After the initial composition baseline, compare autonomous-only,
demonstration-seeded and hybrid acquisition on identical frozen tasks and
evaluation budgets. Track verified
skill success/generalization, human intervention minutes per accepted skill,
attempts, compute/wall time, resets, safety refusals and evidence completeness.
For model-driven acquisition also track decisions/tokens per successful task,
verified useful episodes per compute-hour and, when measured, per kWh.
Record frontier/harness identity and provider cost separately from local
execution resources; local inference qualification is not an acquisition gate.

Gate: schema and negative fixtures, immutable lineage, source-specific proof
classes, no held-out leakage, independently evaluated outcomes, replayable
rejections and no authority inferred from acquisition. This is a strategic
roadmap proposal only: no campaign activation, hardware access, training,
paid compute or policy promotion is authorized by this edit. The live role
compiler and existing safety/physical prerequisites remain authoritative.

## Phase 5 — Managed execution and gateway convergence

Retain the existing policy-server/MuJoCo transport proof and native policy
ABIs. For successor integration, reconcile the published action harness,
capability registry/gateway and motion primitives against [Decision 0014](decisions/0014-managed-robotics-execution.md).
Reuse existing contracts and adapters before introducing new types. The
pick/place lifecycle and panel press/slide are domain implementations, not
competing general runtimes. The model sees a task-relevant structured
action surface; the runtime owns measured completion, timeouts, recovery
limits, cancellation, safety and fresh observations. Preserve the reviewed
physical gateway as a separate hardware enforcement boundary.

First acceptance: one existing pick/place scenario and one panel interaction
in simulation share invocation/outcome semantics and evidence references,
with fault fixtures for stale observations, refusal, blocked motion, timeout,
cancellation and duplicate requests. Independent consequence evaluators and
proof classes remain unchanged. This is an integration gate, not a new
universal joint ABI or a requirement to rewrite either domain runner.

### First product benchmark

**P0 · Establish the baseline before autonomous improvement.** In simulation,
freeze task feasibility, object identities, admissible sensors, tolerances,
perturbations, seeds, action and time budgets, allowed interventions and
evaluator behavior before comparing candidates. Use separate development
cases for design. Reserve new cases for each promotion decision. Keep
prior v4 diagnostics and the frozen pawn scorecards separate.

| Order | Deliverable | Discriminating test |
| --- | --- | --- |
| 1 | Deployment-compatible feedback | Test history and executor branches independently as specified in [Decision 0014](decisions/0014-managed-robotics-execution.md#two-independent-checks-for-simulator-dependence). Show that private scoring changes cannot steer execution and that observable loss of grasp can. |
| 2 | Workspace commissioning with zero task routines | Start with a known device envelope and an unfamiliar layout. Recover a useful calibration, validate a response estimate on a different trajectory and compare permitted object-handling methods. Withhold a required observation or invalidate calibration and require a scoped stop or remeasurement. |
| 3 | Parameterized transfer and independent task scoring | Bind source selector, destination, exclusions and preserved identities explicitly. Test rightmost and leftmost on identical scenes, and one goal on rearranged scenes. Execute both alternatives from separate resets. Reject unsupported rules and occupied targets. |
| 4 | Codex composition through the existing provider | Give one natural-language request. Compare interpreted goals, actual movements, handoffs and final state against the same deterministic controller with the correct structured goal. Include changed instructions, no-action requests, ambiguous intent and mid-sequence disruptions. |

**Example.** “Move the leftmost dark pawn in A2–C2 to C3. Put the next
dark pawn from that original row into the vacated square. Leave everything
else alone.” Use independently feasible two-pawn layouts. Bind both original
identities and the vacancy. Re-observe after the first move and verify the
destination, vacancy and protected pieces before the second. Include a
counterexample where the first move finishes but the second is no longer
valid. Score the whole sequence without intervening resets or privileged
corrections. A justified stop can pass a refusal test without earning a
completed job.

**Primary measure.** Report independently verified, unassisted completions
over all feasible, unambiguous requests, including timeouts, unnecessary
refusals and requests for coaching in the denominator. Report counts,
uncertainty and paired wins and regressions. Break out new wording, new
layouts, unseen combinations of known operations and entirely new task
families. If a family has no reserved cases, mark it untested. Separate
first visits from repeat visits and include setup time and interventions.

Score correct refusals, clarifications and intentional no-ops separately.
Show wrong-object actions, unintended disturbances, false completion,
handoff failures, successful recoveries, retries, time, operator minutes and
cost per verified completion including failed attempts. Preserve the current
negative controls. A false pass or unauthorized action blocks promotion.

**P1 · Improve from development failures and test inheritance.** Rehearse
weak transitions from checkpoints, then rerun complete jobs. Compare the
following four cells once the local candidate is available. Freeze both
libraries and disable updates during evaluation.

| Reasoning provider | Original library | Improved library |
| --- | --- | --- |
| Codex / frontier reference | A | B |
| Qualified local candidate | C | D |

Hold case assignments, starting observations, sensor access, authority,
runtime, evaluator and budgets fixed. Later observations must reflect each
run's actual actions. Compare B−A and D−C for library gains, A−C and B−D
for provider differences, and (D−C)−(B−A) for interaction. Attribute
inherited gains only when the recipient had no extra practice. Record
differences in prompts, reasoning budgets and compute. Report unsupported
cells as unmeasured. Keep same-task rehearsal separate from transfer.

In a separate paired comparison, show the same model primitives alone
versus primitives plus optional routines with the same observation access.
Record which it chose, the first visible failure, internal retries and when
it could intervene. Keep task-level checks and local protections identical.
Select the simplest interface meeting the frozen workload requirements.
Repeat this comparison after a material model or routine change.

### Phase 5A — Frontier bootstrapping and progressive inference localization

Use the existing Codex harness and authorized frontier inference initially for
agentic development, discovery and bounded simulation trials. Keep the
runtime, safety, native control loops, simulation and evaluation local or at
the edge. Preserve deterministic and certified execution wherever sufficient;
record model/harness identity, decisions, measured outcomes and costs.

Qualify one local vision-language inference adapter on the existing Mac in
parallel once the common action/observation seam is clear. Reuse the existing
provider interface; use pinned model and quantization identities, structured
output validation, bounded context, cancellation, memory and latency
telemetry. Compare available base and fine-tuned checkpoints with classical
baselines and the authorized frontier reference; Lento and Gemma are
experiments, not dependencies. Migrate individual workloads only when
independent evaluation demonstrates sufficient reliability, generality and
efficiency. Do not introduce routing or new compute infrastructure without a
measured need. Track useful verified work per compute-hour and costs, not just
token rate. See Decision 0014 for the experiment and promotion boundaries.

Local-provider gate: a saved-observation replay and bounded simulation run
return compatible outcomes and fail closed on malformed actions or unavailable
models. This gate applies to local-provider adoption, not to runtime
development, initial frontier-assisted operation or experience acquisition.
No physical authority, paid compute, training or policy-quality claim follows
from transport or inference compatibility alone.

## Phase 6 — Physical prerequisites

Only after simulation selection and gateway proof: calibration, estimator
inputs, shadow mode, explicit owner authority, and a bounded canary. No
reference document can skip this phase.

## Implemented slices

1. Runtime foundation: dependency decision record, project manifest, lock,
   clean bootstrap, fail-closed host doctor, and tests.
2. Scene foundation: verified Polycam acquisition/conversion, measured table,
   estimated/configurable chessboard, 32 dynamic pieces, compile/step/render
   command, and scan-reference overlay.
3. Photo-aligned robot slice: pinned public SO-101 model, two independently
   controlled instances, edge mounts, fiducial/background props, portrait
   camera, and compile/step/render contract tests.
4. First task/evaluator slice: a frozen black-rook lift, disjoint training and
   evaluation seeds, CPU/fp32 consequence gates, and immutable ignored receipts.
5. First learning slice: fresh state-based ACT training on eight synthetic
   episodes and one evaluator-accepted held-out simulation episode.
6. First VLA data slice: 24 accepted GR00T LeRobot v2.1 training episodes for
   two named pieces and three instructions, plus four zero-training-row held-out
   expert consequences for unseen destination cases.
7. Strategic ACT successor boundary: accepted Decision 0004 and a durable goal
   define one continuous-goal policy, hierarchical skill execution,
   retarget-and-validate generation, grasp families, held-outs, distractors,
   recovery, and proof-class boundaries. No new ACT capability is claimed yet.

## Next reviewed slice

Implement and test the frozen 16-case board-reset builder and strategy-agnostic
consequence evaluator before rendering any of its 48 zero-row simulation
episodes. Keep the five physical sources outside training while the three
coordinate conflicts and five formal outcomes are adjudicated; add versioned
pose/video annotation and contact-skill segmentation without rewriting raw
receipts. Generate training variations from disjoint seeds and compare fixed
ACT checkpoints only on the frozen scorecard. Do not add this cohort or the new
evaluation rows to frozen GR00T v1; a future pawn GR00T lane requires a new
versioned LeRobot modality/dataset contract and a separately bounded Brev run.
