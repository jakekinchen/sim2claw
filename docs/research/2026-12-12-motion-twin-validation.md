# When a passing SO-101 simulation can predict a passing demo

**December 12, 2026 · Offline assessment · No hardware operation or promotion**

Use the twin for software regression and for estimating unloaded servo motion in the region we have measured. Keep the new drag demo in development. Its strongest evidence so far is for predicting encoder motion given a known stream of commands. We have no calibrated probability that a new gesture will land the physical gripper on target.

## How accurately can we replay the same commands?

I replayed both complete held-out motions from the December 10 local bench split, with no fitting or time alignment. Each model got the first measured pose, timestamped commands and the sample times. No later position readings went into the prediction. I compared the predicted and measured angles through the pendant's own forward kinematics at `left_gripperframe`. Distances are 3D errors in millimeters. The seed is excluded from distance statistics.

| Recorded motion | Samples | Pendant median | Pendant p95 | Pendant peak | World Forge p95 | Last command as pose p95 |
|---|---:|---:|---:|---:|---:|---:|
| Board inspection | 616 | 0.87 | 2.27 | 5.66 | 2.41 | 23.68 |
| Coupled frequency sweep | 622 | 0.93 | 3.37 | 6.45 | 3.64 | 36.76 |

The pendant servo model reduced p95 error by about tenfold versus assuming the last command had already been reached. Five-joint RMS error was 0.187° and 0.199°. Last-sample error was about 0.38 mm on both. An endpoint-only check would have hidden the moving error. The pendant and World Forge use the same fitted parameters with different integration steps.

**What the numbers mean.** The two sides share the same geometry. A bent mount, offset tool, camera registration error or wrong link length can disappear from this comparison. Host command and read completion times also differ from device application times. A p95 over samples describes those particular paths. It gives no coverage guarantee for the next motion. A closed-loop controller can issue different commands in response to its own observations, so a replay of commands that already contain corrections cannot validate the whole controller.

**Additional checks.** In four completed, separately timestamped bench records the pendant p95 ranged from 2.25 to 3.69 mm. Two failed rest-to-board attempts remain in the record and have insufficient data for scoring. In the baseline A/B active window the model predicted motion within 1.87 mm at p95 while the arm missed the desired path by 28.30 mm at p95. In the v2 compensated window those numbers were 1.66 and 2.99 mm. This is why the twin must score both prediction and goal attainment.

Four later manipulation traces gave 4.44–5.76 mm p95, up to 11.15 mm peak. Their timestamps lump writes and reads together and include 1.34–1.53 s gaps. Treat these as stress diagnostics only. The [C1 to C2](../../../action-harness-worktrees/sim2claw/runs/physical_ab_20261211/targeting_v2_validation_c1_to_c2_waistfix/independent_metrology.json) and [reverse](../../../action-harness-worktrees/sim2claw/runs/physical_ab_20261211/targeting_v2_validation_c2_to_c1/independent_metrology.json) overhead estimates put the **object** about 18 and 15 mm from target. The side view did not match. These measurements cannot isolate gripper error or establish 3D accuracy.

## The live drag case

The [active planner benchmark](../../runs/pendant-dec12/after.json) asks for an 8 mm horizontal step in 24 directions. Within 1 mm, the solver hit 24/24 from Home, 4/24 from the recorded start and 2/24 from folded. Both Get Ready destinations restored 24/24 in the planner. This checks reachability under the controller's constraints.

| Pose in the planner | Nearest training sample | Nearest held-out sample | What to conclude |
|---|---:|---:|---|
| Home | 65.4° | 85.2° | Shoulder lift, elbow and wrist roll outside recorded ranges |
| Get Ready from the recorded start | 11.9° | 11.9° | Best of the three to characterize first |
| Get Ready from folded | 86.1° | 104.4° | Wrist roll alone exceeds the training maximum by 84.7° |

Distances are the smallest possible maximum absolute difference across the five arm joints, using mechanically bounded angles. They flag missing coverage, not a conversion to Cartesian error. Even 11.9° leaves an untested neighborhood. The two Get Ready destinations are partial transitions, not identical to the named preset.

### Earlier closed-loop experiment

**Update.** The [qualification run](2026-12-12-pendant-qualification.md) supersedes this exploratory experiment for held XY input. It models renewal of the admitted target. The historical table below resends the original request.

The [servo probe](../../tools/probe_pendant_tracking.py) runs the actual drag executor with an injected test gateway and the fitted pendant servo model. It starts at each destination, with no claim about getting there. The simulated loop runs at 20 Hz, speed setting 75%, fixed 3 ms write-to-read offset and no browser or transport jitter. It uses the same parameter file for feedforward and the simulated plant, which can make compensation look optimistic. No real device is involved.

For each pose and compensation setting I tested a stationary target, then 24 directions with one target followed by heartbeats, then the same targets refreshed every 100 ms. I measured 3D error from the original request at 2 s relative to the first sample and across the last 250 ms. Stops count against the full denominator. The 3 mm screen below is exploratory, chosen to match the existing point-move endpoint tolerance. It is not an approved live drag criterion.

| Start pose | Feedforward | Single update, within 3 mm at 2 s | Refreshed, within 3 mm at 2 s | Refreshed, stayed within 3 mm for last 250 ms |
|---|---|---:|---:|---:|
| Home | Off | 0/24 | 0/24 | 0/24 |
| Home | On | 0/24 | 23/24 | 23/24 |
| Recorded Get Ready | Off | 0/24 | 9/24 | 9/24 |
| Recorded Get Ready | On | 8/24 | 24/24 | 23/24 |
| Folded Get Ready | Off | 0/24 | 5/24 | 5/24 |
| Folded Get Ready | On | 8/24 | 21/24 | 20/24 |

Across 294 simulated cases the strongest candidate was **recorded Get Ready with refreshed targets and compensation**. Its median final miss was 0.81 mm. Keep the 135° direction as a regression case. It ended 2.86 mm from target but missed by as much as 3.94 mm during the final quarter-second. These are diagnostic counts over fixed directions, not a measured success probability. Shorter or faster motion, pointer release and reversal require separate cases.

At Home the simulated stationary target alone missed by 13.24 mm after 2 s without compensation and 2.00 mm with it. Eight uncompensated refreshed directions stopped because the simulated camera mount approached the modeled e2 pawn. Treat this as a reason to investigate model extrapolation and starting equilibrium before attributing any of that drift to the real arm. No real collision was observed. The simulated start assumes the measured angle and initial command coincide. A real loaded hold may require a different command.

The [browser](../../src/sim2claw/studio_web/pendant.js) now renews an admitted Cartesian step while the pointer is held. A heartbeat can keep the session alive without renewing that target. The [executor](../../src/sim2claw/pendant_executor.py) brakes after 150 ms without fresh intent. For direct drag, score the stop and stopping distance when input ceases. If a user expects a destination to be reached, test that as a separately confirmed point move with a measured endpoint. Keep the timeout. Never silently turn an old pointer position into continuing motion.

## Proposed rule for future demos

**Ask one operational question per feature class.** Among *new, representative, independent episodes that this frozen simulator predicts will pass*, how often does hardware meet the same predeclared criteria? Also track how often the simulator declines to predict, how often a sim failure would have passed, and the reason for every stop. Do not trade away useful coverage by only predicting trivial cases.

| Class | What simulation can decide today | Evidence required for a short hardware check |
|---|---|---|
| Coordinate transforms, bounded wrist path, lifecycle logic | Deterministic cases and invariants, including unreachable targets and stale inputs | Same code and configuration, device integration check for anything touching I/O |
| Unloaded motion in a sampled region | Rank regressions and flag discrepancies against the frozen records | Fresh paired whole moves covering start, speed, direction and reversals. Validate timing, path and settled error separately |
| Interactive drag and point moves | Exercise controller, feedback and failure handling in simulation | Paired target streams through the same controller, plus measured input, command, motion and visible feedback times |
| Gripper relative to board, near obstacles | Screen geometry for problems | Independently registered 3D tool and obstacle measurements, with uncertainty and visibility checks |
| Contact, grasp, slip, release and placement | Generate hypotheses and reject obvious misses | Object-level evidence per task, load and object family, including unsuccessful attempts |

**Proposed engineering thresholds.** Keep the exact two replay cases as regression fixtures. Flag either exceeding 4 mm p95 or 7 mm peak for investigation, alongside the individual baselines. These rounded limits were chosen after seeing these runs. They are neither physical tolerances nor collision margins. For the next 8 mm demo, freeze a proposed 1 mm planner error limit and a separate 3 mm physical target limit over the final 250 ms for sustained targets. Count a wrong direction, unplanned stop or loss of observation as a failed demonstration. For the one-update case, freeze the intended stop semantics and a stopping-distance budget separately. Do not declare tracking accuracy from that case. Verify latency from actual timestamps and report stalls separately.

For a new move, reserve room inside its tolerance for model error and measurement uncertainty. For example, a predicted 1 mm miss against a 3 mm requirement has only 2 mm left for both. Require a validated bound on their combined contribution for this same metric and pose family. Never subtract a sample p95 from a clearance or add several marginal p95s and call the result a 95% bound. Prefer validating the complete pass event directly. Keep independent hardware protections and the reviewed gateway in every class.

### How validation compounds

1. **Illustrate and calibrate first.** Start with the recorded Get Ready neighborhood. Freeze the model, controller, geometry, measured start and payload, allowed speeds, timing range, target streams, outcome definition and test split. Use separate characterization runs for no-motion drift, repeatability of identical commands, direction changes and clock alignment. Measure repeatability between physical repeats as well as prediction residuals. Large trial-to-trial spread limits what a deterministic model can promise.
2. **Predict before observation.** Save the target stream, simulated command stream, predicted trajectory and pass/abstain decision before the physical run. Under separate hardware authorization collect the actual request, accepted target, commands, host write/read times, encoder state, external tool position, visible feedback and final outcome. Replay the sent commands to diagnose actuator error. Compare the independent pre-run prediction to the physical outcome to score the feature. Never use future measurements, shift traces to maximize agreement or replace failed trials.
3. **Earn a nominal reliability claim.** I propose at least **95% hardware success among sim passes, with a one-sided 95% lower confidence bound**, per low-risk feature class. With a fixed sample size and zero failures the exact lower bound is `0.05^(1/n)`. That takes 59/59 independent matched passes for 95%, or 29/29 for an explicitly lower 90% pilot tier. A five-for-five smoke test supports only 54.9%. With failures use the exact binomial lower bound and the original fixed design. Do not repeatedly peek until passing. Frames, repeated directions in one session and deterministic reruns are not independent trials. Sample across days and setups, grouping correlated trials by session or using a cluster-aware analysis. A different risk standard is needed for safety.
4. **Reuse only within scope.** Once qualified, run the expanded sim suite for every change, then a short physical drift check at a representative and a difficult in-scope case, including a reversal. That check detects drift and cannot establish the original reliability alone. Preserve unaffected evidence. Reopen affected claims after calibration, load, model, controller, timing or workspace changes, unexpected stops or false passes. Add the failure as a regression fixture and use fresh, unseen trials for qualification after tuning.

The method follows [NASA's guidance on validation domains per output](https://standards.nasa.gov/sites/default/files/standards/NASA/B/1/NASA-STD-7009B-Final-3-5-2024.pdf#page=68) and [NIST's one-sided exact binomial limits](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm). The tolerances and reliability targets above are proposed project decisions.

## Reproduction and scope

Sim2Claw base `400706e4`, World Forge base `6dd92ee8`, both with local changes. The local [replay data](../../runs/twin-motion-audit/replay_dec12.json) and [drag data](../../runs/twin-motion-audit/drag_checked.json) include file digests. The replay tool uses the adjacent World Forge checkout for its original loader, causal reference and data, and existing Sim2Claw dependencies for kinematics. The frozen split, model, manifest and six files are hash checked. Both reference and previous-command joint RMS reproduce the archived evaluator. The generic report caveat mentions NVIDIA data, but the bound split, manifest and calibration identify the local six-motion bench. Four traces trained the model and two tested it. These cases are now known regression data.

Run from the owning checkout with the local evidence present.

```sh
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/audit_motion_prediction.py --bench --harness ../action-harness-worktrees/sim2claw/runs/physical_ab_20261211
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/probe_pendant_tracking.py
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B -m pytest -q tests/test_motion_prediction_audit.py
```

The replay tool also accepts `--pendant PATH` for a local receipt containing a trace. A single tick time does not establish write-to-read timing. The project agent check, reviewer context and brief refresh rejected the existing external outputs symlink. I used the historical prebuilt context and original records directly, leaving the link intact. No live gateway, serial, camera, model fitting or physical motion. The prior [fidelity review](../run-logs/2026-07-24-twin-fidelity-multilevel-hil-terminal-partial.md) remains separate from this narrower offline assessment.
