# What a returning wrist command actually predicts

**SO-101 follower · December 12, 2026**  
Keep the fitted actuator model for simulation. The strongest evidence for its deadband comes from replaying real commands. The exact threshold for a physical reversal remains open. Treat communication reliability, tracking accuracy and task success as separate outcomes.

## What happened on the arm

In the [completed trial](2026-12-12-physical-hold-and-wrist.md), the stored wrist goal was 1190 and the wrist started at 1191. A smooth +12-count excursion returned the goal to 1190. The encoder rose five counts to 1196 and stayed there through the last sample and post-release read. This left **0.440° relative to the starting pose** and **0.527° relative to the goal**. The frozen twin predicted 0.421° outward and 0.351° remaining relative to the start. The discrepancy in predicted recovery was less than one encoder count.

The [next attempt](../../runs/qualification/actuator-characterization/block-01/receipt.json) began at 1196. The [frozen simulation](../../runs/qualification/actuator-characterization/preview.json) covered six out-and-back cycles over 16.3 seconds, within 1.055° of the stored goal. **Zero of 326 motion updates ran.** The [gateway](../../src/sim2claw/physical_gateway.py#L2268) verified the retained goals and issued group enable. Its first activation read of Torque_Enable returned an incorrect status packet before the controller received a sample. The gateway closed. The separate passive read found all six torque bits zero and all six positions and goals identical to the pre-session read. No powered retry was made.

The installed servo SDK maps both a partial response at timeout and a bad checksum to this error. The receipt lacks the packet bytes needed to distinguish them or identify a particular device. The last source timestamps on the three cameras fell approximately 27–60 ms after the start of that read. Brief activation or a transient cannot be excluded. Keep this as a startup failure in the operational record. It supplies no reversal observation. An [injected fault test](../../tests/test_agent_control_trace.py) verifies one enable attempt, release and no callback in the fixture. It cannot diagnose the bus.

## Why a small reversal can disappear

The [plant](../../src/sim2claw/pendant_motion.py#L1002) delays the command, adds bias and pose-dependent sag, and moves only in response to the portion of error outside the fitted deadband. For roll the delay is 38 ms, the time constant is 47.9 ms and the sag term is zero. Once a command stops changing, the modeled wrist can remain anywhere with goal minus position between −0.439° and +0.546°. Starting from one settled edge, the command must cross about **0.985° or 11.2 counts** to reach the other edge. The starting side matters. A one-degree round trip can therefore produce a fraction of a degree of travel and almost no recovery.

On the [two previously inspected recordings held out from fitting](2026-12-12-wrist-reversals.md), all 11 eligible hold endpoints had errors opposite the direction of arrival. The same zero-degree goal ended at both −0.484° and +0.484°. This supports history dependence. Encoder data alone cannot separate friction, controller behavior, gearing and flex at the tool.

![Simulated travel and return by starting error and signed command](../../runs/qualification/actuator-characterization/history.png)

The [grid](../../runs/qualification/actuator-characterization/history.json) resets the plant for every combination of 13 initial offsets and 41 excursions, holding timing and the other axes fixed at the first trial's conditions. It measures peak travel from the corresponding stationary control after preload. At +12 counts, travel ranges from 0.80 to 11.79 modeled counts. At the earlier +1 start it predicts 4.79. At the new +6 start it predicts 0.80. The model itself predicts about one count of drift during preload at +6. Starting a second trial without measuring that change would confound the result.

For both signs, the first integer excursion yielding at least two counts of return from peak across all three final readings is **14 counts (1.23°)** throughout this grid. At the earlier start the +12, +13 and +14 excursions yield 0.79, 1.79 and 2.79 counts of sustained return. Two counts is an analysis convention. Only the ringed cell has a matched physical test. The interrupted block stayed within 12 counts and predicted zero two-count returns. Even a complete run would only have tested the low side of this transition.

## How much of this generalizes across the arm?

The [joint audit](../../tools/audit_joint_deadbands.py) independently removed each joint's deadband, leaving all other parameters fixed. One measured state seeds each replay. It then uses the recorded write and read clocks without correcting from the measurements. The [full results](../../runs/qualification/actuator-characterization/joint-replay-v2.json) include command ranges, peaks, hold errors and source hashes. Pairs below show board inspection / coupled frequency sweep, with 616 / 622 samples. Units are degrees except for jaw opening in percentage points.

| Axis | Delay (ms) | Full modeled band | Mean absolute error | Mean error magnitude without own band | 95th percentile absolute error |
|---|---:|---:|---:|---:|---:|
| Base | 38 | 0.826 | 0.049 / 0.049 | 0.334 / 0.295 | 0.146 / 0.175 |
| Shoulder | 36 | 1.956 | 0.209 / 0.195 | 1.016 / 0.942 | 0.453 / 0.452 |
| Elbow | 62 | 2.501 | 0.204 / 0.222 | 1.203 / 1.176 | 0.474 / 0.538 |
| Wrist pitch | 45 | 1.284 | 0.120 / 0.118 | 0.611 / 0.593 | 0.285 / 0.325 |
| Wrist roll | 38 | 0.985 | 0.119 / 0.142 | 0.423 / 0.458 | 0.307 / 0.362 |
| Jaw | 36 | 0.902 | 0.118 / 0.131 | 0.343 / 0.391 | 0.279 / 0.287 |

Removing the band increased trajectory and hold-end mean absolute error on every axis in both recordings. The full width assumes a fixed equilibrium. Shoulder, elbow and wrist pitch have coupled gravity terms, so changing pose can also shift the edges. These numbers describe two historical paths. They cannot certify physical limits or serve as feedforward corrections.

## Does learning the residual help?

A separate subagent built the [offline comparison](../../tools/benchmark_wrist_residual.py). Four whole recordings supplied training data. Two whole recordings, already inspected in prior work, remained outside fitting. Each starts with fresh history. The models use command history, elapsed time and simulated state. A lagged linear regression competes with a fixed recurrent reservoir and fitted linear readout. The [frozen rule](../../runs/qualification/wrist-residual/v1/design.json) requires at least 5% lower trajectory MAE than both baselines on each recording, with no worsening in p95 or mean absolute error at the end of constant commands lasting at least 350 ms.

| Mean absolute wrist error in degrees | Fitted plant | Lagged regression | Recurrent residual |
|---|---:|---:|---:|
| Board trajectory | 0.1192 | 0.0887 | 0.0825 |
| Sweep trajectory | 0.1418 | 0.0880 | 0.0793 |
| Board hold ends, 8 | 0.0703 | 0.0639 | 0.0764 |
| Sweep hold ends, 3 | 0.0911 | 0.0717 | 0.0951 |
| Earlier small reversal, nominal clock only | 0.0313 | 0.1075 | 0.1143 |

**[Decision](../../runs/qualification/wrist-residual/v1/report.json) — keep both residual models offline.** Recurrence improves moving-path MAE by 7% and 10% over lagged regression and also reduces p95. It loses to both baselines on hold ends in both recordings. The separate wrist diagnostic also shows why the final frame is insufficient. The linear model missed that last angle by only 0.007° while predicting 0.181° of recovery that never occurred. Freeze a new candidate before collecting fresh sessions. Require performance on small reversals as a separate condition.

## What carries into the motion target demo

| Contract | Required evidence |
|---|---|
| Intention | Preserve the original user target, frame, tolerance, dwell and expiry separately from any projected goal. |
| Freshness | Bind start pose, stored goals, recent history, calibration and observation age. Keep write, read and external tracker times separate. |
| Feasibility | Check the whole path and flag starts, loads, speeds or directions outside the tested range. |
| Execution | Save the actual request, sent command, measured response, refusals, startup failures and release. A host timestamp cannot establish device acceptance. |
| Outcome | Score prediction against observation, and observation against the original target. Report completion and failures over all attempts. |

These contracts can transfer to another robot. The dynamics, sensing, coordinate mapping, feasible region, limits and stopping policy require their own evidence. The [controller trace](../../src/sim2claw/agent_control.py) now retains separate host events for each completed sample when enabled.

For the [8 mm unloaded XY demo](2026-12-12-pendant-qualification.md), the simulated 50% speed profile with feedforward passed 65/65 cases. There are still **zero independent qualifying physical pairs**. Use the simulation for regression. To claim at least 95% physical success given a simulated pass with one-sided 95% confidence under the existing fixed design requires 59/59 independent successes over its specified direction mixture, with independent calibrated 3D tracking throughout the hold. Neither a wrist test nor hundreds of correlated frames increase that count. A change in pose distribution, controller, hardware, load, calibration or measurement protocol requires review of applicability.

## Reopening conditions and reproduction

First resolve the activation read failure through the reviewed gateway. Check synchronized read integrity with torque off under comparable recording load. A separate successful passive read cannot settle that question. Any future powered session needs fresh setup and operator confirmation. Freeze new predictions from its actual starting state. Balance approaches from both sides, include stationary controls and test near the predicted transition only within separately reviewed bounds. Preserve whole sessions for independent testing. Record goal echoes, clocks and independent angle measurements to distinguish motor behavior from tool movement. Never reuse the interrupted block as authorization.

The project preflight, executor context and evidence refresh rejected an external closeout path or symlink. The evidence above comes from original local files checked by digest. The [140 offline checks](../../runs/qualification/actuator-characterization/suite.log) and [14 focused rechecks](../../runs/qualification/actuator-characterization/final-focused.log) used fixtures and local replay. Generated evidence remains under ignored runs. From the checkout with the adjacent World Forge data, run the audits separately.

```sh
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/audit_joint_deadbands.py
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B runs/qualification/actuator-characterization/history.py
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B -m pytest -q tests/test_characterize_wrist_block.py tests/test_agent_control_trace.py tests/test_wrist_residual.py
```
