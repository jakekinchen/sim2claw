# Documentation Index

## Start with current state

- [`../AGENTS.md`](../AGENTS.md) — current repository operating rules.
- [`../configs/agent/current_state_v1.json`](../configs/agent/current_state_v1.json)
  — selects the live project state, campaign graph, queue and generated goal.
  Use `sim2claw check --profile agent` and `sim2claw agent-context --role <role>`
  to resolve that authority; historical filenames do not select active work.
- [`../GOAL.md`](../GOAL.md) — generated current-state projection. Its history
  links preserve evidence and do not reopen a closed campaign.
- [`operations/README.md`](operations/README.md) — operations CLI, source-linked
  history retrieval, human feedback, map and interactive report.
- [`DEVELOPMENT.md`](DEVELOPMENT.md) — lightweight setup, exact local/CI test
  groups, dependency diagnostics, and checkout/worktree behavior.
- [`refactor-opportunities.md`](refactor-opportunities.md) — ranked development,
  reliability, and performance findings with verification and deferred limits.
- [`operations/DOJO_ADAPTER.md`](operations/DOJO_ADAPTER.md) — Sim2Claw/MicroDuck
  responsibilities, native metadata adapters and compatibility checks.
- [`operations/organization-plan.md`](operations/organization-plan.md) — the
  owner's separate repository-organization and shared-workcell software lane.
- [`operations/SHARED_WORKCELL.md`](operations/SHARED_WORKCELL.md) — staged
  arm/duck interoperability, existing battery mechanics and local compute plan.
- [`operations/artifact-policy.md`](operations/artifact-policy.md) — retained
  evidence, human annotations and derived-cache ownership.

New operations and interoperability documents live in `docs/operations/`;
their structured catalogs live in `configs/operations/`. Generated reports,
indexes and local inspection receipts live under ignored `outputs/operations/`;
independent audit receipts also live under `outputs/operations-audit/`.
Preserve the feedback journal there. Existing evidence and frozen source paths
remain in place so citations and hashes retain their meaning.

## Forward Gyroid architecture (2026-12-14)

- [Decision 0014](decisions/0014-managed-robotics-execution.md) defines one
  managed runtime for [unfamiliar workspaces](decisions/0014-managed-robotics-execution.md#starting-in-an-unfamiliar-workspace),
  bounded primitives, optional skills and independently verified handoffs.
- The [first product benchmark](BUILD_PLAN.md#first-product-benchmark)
  tests one-request composition with Codex in simulation, then measures
  whether improved skills transfer to other models. Local inference
  qualification proceeds in parallel.
- [Studio](briefs/006-studio-task-orchestrator.md) and the
  [shared workcell](operations/SHARED_WORKCELL.md) apply those boundaries
  to operator interaction and coordination between robots.

These are successor planning documents, not active campaign cards or grants of
authority. Existing implementation and historical proof remain scoped to
their actual commits and evaluators.

## Historical implementation and reference index

The links below preserve the July 2026 implementation index. Descriptions such
as "current" describe that record's source context, not present execution
authority. Consult the live manifest above for current admission and use the
operations CLI to find exact evidence spans.

- [`decisions/0010-recorded-action-replay-and-staged-sysid.md`](./decisions/0010-recorded-action-replay-and-staged-sysid.md)
  — strict recorded-action replay, staged bounded system identification,
  whole-episode splits, and held-out acceptance boundary.
- [`run-logs/2026-07-19-recorded-action-replay-sysid.md`](./run-logs/2026-07-19-recorded-action-replay-sysid.md)
  — implementation, verification, isolated input capability, and canonical
  post-cherry-pick commands.
- [`reference/SYSID_INPUT_CAPABILITY_20260719.json`](./reference/SYSID_INPUT_CAPABILITY_20260719.json)
  — fail-closed input inventory for this isolated checkout only.
- [`reference/MUJOCO_SYSID_CAPABILITY_20260719.json`](./reference/MUJOCO_SYSID_CAPABILITY_20260719.json)
  — pinned official toolbox exports and exercised bounded-fit receipt.
- [`../GOAL.md`](../GOAL.md) — generated current status and authority projection.
- [`BUILD_PLAN.md`](./BUILD_PLAN.md) — dependency-ordered manual construction
  plan.
- [`goals/GOAL_CONDITIONED_ACT_PICK_PLACE.md`](./goals/GOAL_CONDITIONED_ACT_PICK_PLACE.md)
  — durable long-horizon prompt for continuous-goal ACT, retargeted data,
  hierarchical skills, held-outs, distractors, and recovery.
- [`briefs/002-goal-conditioned-act-contract.md`](./briefs/002-goal-conditioned-act-contract.md)
  — completed M6 contract slice: the observation/action, transition, split,
  lineage, evaluator, and negative-fixture contract is frozen; data generation
  and learned-policy milestones remain pending.
- [`briefs/006-studio-task-orchestrator.md`](./briefs/006-studio-task-orchestrator.md)
  — implemented bounded Studio Task Orchestrator: protected Silicon snapshot
  contract, deduplication, square-level B--G restoration, exact-model adapter,
  serialized promoted-skill gate, inactivity pause, receipts, and closed
  physical authority; exact `gpt-5.6-luna` live proof passed while Silicon live
  connectivity remains intentionally unclaimed without the feed/token.
- [`run-logs/2026-07-19-studio-task-orchestrator.md`](./run-logs/2026-07-19-studio-task-orchestrator.md)
  — implementation, synthetic-proof boundary, visual audit, 435-test receipt,
  package build, exact-model live proof, and explicit Silicon/physical limits.
- [`briefs/007-learning-factory-automation-map.md`](./briefs/007-learning-factory-automation-map.md)
  — implemented stage-by-stage learning-factory inputs, outputs, proof
  ownership, bounded Codex roles, automation readiness, and current physical
  blocker.
- [`autonomous-workflow/goal-loop-learning-factory.md`](./autonomous-workflow/goal-loop-learning-factory.md)
  — completed Codex execution task and evidence closeout for the resumable
  twin-calibration, curriculum, training, counterexample, evaluation, and
  promotion factory without a secondary LLM provider.
- [`research/2026-07-19-pawn-composability-study.md`](./research/2026-07-19-pawn-composability-study.md)
  — current B--G endpoint, exact-replay, calibration, composition, language,
  and checkpoint evidence boundary.
- [`reference/IPHONE_VIDEO_3DGS_RELEASE_20260719.md`](./reference/IPHONE_VIDEO_3DGS_RELEASE_20260719.md)
  — current Robo Scanner / iPhone-video Gaussian Splat release, immutable hashes,
  and visual-only authority boundary.
- [`POLYCAM_CHESS_TABLE_SCENE.md`](./POLYCAM_CHESS_TABLE_SCENE.md) — historical
  initial-scene alignment record; it is not the current capture pipeline.
- [`VISUALIZATION_STUDIO.md`](./VISUALIZATION_STUDIO.md) — browser replay,
  task/episode contact sheet, live process rail, and authority boundary.
- [`run-logs/2026-07-18-physical-episode-intake.md`](./run-logs/2026-07-18-physical-episode-intake.md)
  — five saved physical pawn sources, hashes, visual review, simulator
  joint-response comparisons, metadata conflicts, and ACT/GR00T routing.
- [`run-logs/2026-07-18-robo-scanner-studio-integration.md`](./run-logs/2026-07-18-robo-scanner-studio-integration.md)
  — immutable Robo Scanner and physical-release parity, Studio calibration and
  multi-feed adapters, transfer audit, and remaining remote-SSH limitation.
- [`decisions/0006-pawn-rank12-bidirectional-evaluation.md`](./decisions/0006-pawn-rank12-bidirectional-evaluation.md)
  — historical v1 A--H benchmark and campaign plan; preserved for provenance,
  but superseded as current product authority by the B--G v2 contract.
- [`decisions/0009-pawn-bidirectional-composability-evaluation.md`](./decisions/0009-pawn-bidirectional-composability-evaluation.md)
  — implemented non-promoting B–G endpoint, self-centering, precondition,
  repeatability, and alternating-composition diagnostic.
- [`run-logs/2026-07-19-pawn-bidirectional-composability-eval.md`](./run-logs/2026-07-19-pawn-bidirectional-composability-eval.md)
  — implementation proof, current no-pose-evidence result, and system-ID
  handoff boundary.
- [`run-logs/2026-07-19-pawn-b-g-language-semantics.md`](./run-logs/2026-07-19-pawn-b-g-language-semantics.md)
  — exact 12-semantic prompt contract, group-aware leakage controls, and the
  zero-source-group/no-paid-training result.
- [`run-logs/2026-07-19-groot-n17-multisource-v2.md`](./run-logs/2026-07-19-groot-n17-multisource-v2.md)
  — completed 1,000-step off-product challenger, terminal-negative development
  result, sealed held-outs, missing checkpoint weights, and future identity
  requirements.
- [`goals/NVIDIA_MACHINE_2_GR00T_ROBUSTNESS_OVERNIGHT.md`](./goals/NVIDIA_MACHINE_2_GR00T_ROBUSTNESS_OVERNIGHT.md)
  — unattended second-machine GR00T recovery and robustness research lane.
- [`decisions/0001-runtime-and-scene-foundation.md`](./decisions/0001-runtime-and-scene-foundation.md)
  — adopted runtime dependencies, sources, and host support matrix.
- [`decisions/0002-state-act-chess-rook-lift.md`](./decisions/0002-state-act-chess-rook-lift.md)
  — first ACT architecture, dependency, evaluator, and proof boundary.
- [`decisions/0004-goal-conditioned-act-pick-place.md`](./decisions/0004-goal-conditioned-act-pick-place.md)
  — accepted successor architecture: continuous state/goal inputs,
  object/target-relative data generation, skill hierarchy, and evaluator gates.
- [`decisions/0003-contributor-m3-change-review.md`](./decisions/0003-contributor-m3-change-review.md)
  — disposition of the proposed M3/runtime, training-recipe, and scripted-task
  changes from contributor branch `jeff_differences_0`.
- [`run-logs/2026-07-17-polycam-chess-table.md`](./run-logs/2026-07-17-polycam-chess-table.md)
  — commands, artifact identities, proof results, and remaining gaps.
- [`run-logs/2026-07-17-photo-polycam-alignment.md`](./run-logs/2026-07-17-photo-polycam-alignment.md)
  — corrected scan transform, planar registration, dimension results, overlays,
  residuals, and remaining calibration boundary.
- [`run-logs/2026-07-17-act-chess-rook-lift.md`](./run-logs/2026-07-17-act-chess-rook-lift.md)
  — frozen task/evaluator, bounded ACT training, failed attempts, accepted
  held-out episode, and artifact identities.
- [`reference/ARCHIVE_INDEX.md`](./reference/ARCHIVE_INDEX.md) — freshly
  authored map of the read-only prior-project archive without imported files.
- [`reference/PRIOR_RESULTS_SUMMARY.md`](./reference/PRIOR_RESULTS_SUMMARY.md)
  — historical lessons only; no live capability or authority.

## Read-only prior-project references

Prior-project material remains in
[`jakekinchen/sim2claw-imported-archive`](https://github.com/jakekinchen/sim2claw-imported-archive)
at commit `798491e` or the designated local read-only `sim-link` checkout. No
source, dataset, checkpoint, configuration, receipt, or generated output is
copied into this repository; only the two freshly authored maps above live
here.

If a prior reference says a simulator, model, gateway, host, or robot path
passed, that statement applies only to its archived source context. Fresh
capability claims require current repo-native evidence and native evaluator
and authority checks, not membership in this index.
