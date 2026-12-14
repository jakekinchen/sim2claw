# How small a wrist reversal can the twin predict?

**Decision, December 12.** Keep the current roll deadband as the baseline. Score whether a reversal produces detectable motion separately from average trajectory error. Treat small residuals near the threshold as uncertain until a controlled physical sweep is available. No controller, calibration, model weights or hardware state changed in this analysis.

![Measured offsets following 11 holds and simulated positive reversals](../../runs/qualification/wrist-reversals/wrist-map.png)

## Why the wrist stayed put

The [physical trial](2026-12-12-physical-hold-and-wrist.md) started at count 1191 with a stored goal of 1190. The requested goal climbed 12 counts and returned to 1190. The encoder rose five counts to 1196 and stayed there for the final 1.795 seconds of sampled input, including about 0.30 s back at the starting goal. The independent post-release read was still 1196. Five counts is 0.440° from the measured start. Six counts is 0.527° from the final goal. Those two errors answer different questions.

For roll the [current actuator model](../../src/sim2claw/pendant_motion.py#L970) uses the delayed command minus current angle, plus a fitted bias of −0.05375°. It subtracts a 0.49251° deadband from the magnitude of that error, floored at zero, then applies a first-order response (47.9 ms time constant, 38 ms delay, velocity capped). The modeled gravity term acts only on the planar joints. A constant request inside the roll band makes no further progress in this model.

| Model quantity | Degrees | Encoder counts |
|---|---:|---:|
| Positive goal minus measured angle needed to start | >0.546 | >6.21 |
| Negative error magnitude needed to start | >0.439 | >4.99 |
| Command reversal from a settled edge before reverse movement begins | >0.985 | >11.20 |

Reversing from one settled edge to the other crosses twice the deadband. The bias cancels. In this trial that leaves only 1.055° − 0.985° = **0.070° of predicted reverse movement**, less than one 0.08791° encoder count. The twin predicted a final offset of 0.351° and the arm reported 0.440°. The encoder cannot rule out smaller movement within one count. Using the original stored goal as the reference also matters. The first positive excursion must make up the initial one-count offset, so the positive onset in this sweep is about 0.634° from that stored goal. The negative onset is about 0.351°.

The [inspection](../../runs/qualification/drag_v1/inspection-20261212T201100Z.json) recorded raw values of 1 and 1 in the [clockwise and counterclockwise dead-zone fields](https://hex.pm/packages/feetech/0.2.2/files/lib/feetech/control_table/sts3215.ex) at offsets 26 and 27. The fitted 5.60-count half-width describes the whole actuator response. It cannot identify the contribution of servo control, friction, gear play, compliance, load or quantization. A separately calibrated output-angle measurement and synchronized raw goal, position and current are needed to distinguish them.

## Evidence for repeatability

* On two earlier held-out [recordings](../../../world-forge/outputs/sysid/so101_physical_bench_v2/frozen_split.json), I scored all constant roll requests lasting at least 350 ms after a command change. The last observation at each hold was used, without selecting for success. Five approaches from below ended below the request and six from above ended above it. Absolute offsets ranged from 0.429° to 0.648°. Within the coupled sweep, the same nominal zero target at the same other arm joint commands ended at −0.484° and +0.484°. The separation was 0.967° against the modeled 0.985°. These are correlated samples from two trajectories. They provide no population reliability estimate.
* [Dec 5](../../runs/sync-button/id5-digital-follow-20261205/park-0854/one-shot/receipt.json) and [Dec 8](../../runs/sync-button/wrist-repeat-YXIz4FWQ/one-shot/receipt.json) repeated 201 matching nominal roll goal samples. Both produced +5 counts on +13 requested, −13 on −28, then +8 and +6 on +20. Both showed zero count change during the last −6 correction. The largest difference between runs at any matched sample was two counts. Only roll was energized, at an earlier pose with output cap 50. Applying the current model at nominal 10 Hz predicts about −16.8 counts on the −28 leg. This overprediction illustrates why pose and drive configuration matter.
* A [19° command](../../runs/kinex-wrist19-qyht9X/result.json) at another setup produced 18.374° measured travel. It recovered 97.1% with 0.527° remaining. Similar absolute errors can dominate a tiny gesture and barely register on a large arc. There is still only one exact Dec 12 trial.

## Does deadband improve predictions?

These are mean absolute wrist-roll errors in degrees, reusing the same timestamps and other parameters with no refit. The Dec 12 comparison uses nominal sample indices and a 3 ms write-to-read assumption. Earlier recordings use separate host command and observation times, seeded once. Only the original Dec 12 prediction was frozen before this physical trial.

| Evidence | Current | Zero deadband | Zero bias | Integer goal approximation |
|---|---:|---:|---:|---:|
| Dec 12 reversal, 60 samples | 0.031 | 0.335 | 0.030 | 0.035 |
| Board inspection, 616 samples | 0.119 | 0.423 | 0.120 | 0.128 |
| Coupled sweep, 622 samples | 0.142 | 0.458 | 0.145 | 0.142 |

Across the 11 hold endpoints, keeping deadband reduces average error from 0.524° to 0.076°. Removing bias or estimating integer goals does not consistently improve the three traces. Integer goals use the installed LeRobot degree conversion with truncation. We lack per-tick motor register acknowledgement for Dec 12. No mechanism is proven by an ablation.

## Where to test next

The [offline map](../../runs/qualification/wrist-reversals/map.json) contains 73 signed excursions in one-count increments from −36 to +36 at the Dec 12 start and timing. For positive excursions, up to seven counts show no movement, eight through eleven show outward motion with no return, twelve yield less than one count of return and thirteen yield about 1.8 counts. Large positive excursions leave about +0.35° in the model. Large negative ones leave about −0.63°. These are predictions for this start and motion duration. Do not treat them as hardware bounds, controller tolerances or correction commands.

1. Freeze the actual starting encoder **and retained goal**, approach direction, actuator settings, pose, load and timing. Vary approach history independently. Compare the same final goals reached from opposite directions.
2. For separately supervised characterization, prioritize matched nominal excursions of 6, 8, 10, 11, 12, 13, 14, 16 and 20 counts in both directions, plus stationary controls. Start with randomized blocks in three independent sessions. Repeat near the transition, varying speed, dwell and then pose one at a time. Keep failures and refusals. Reserve fresh sessions and a different pose for evaluation.
3. Record all requested, sent and read-back goals, separate command and encoder clocks, current, temperature, voltage, cap, and independent output angle. Report no detectable return, one count, and sustained return of at least two counts across consecutive readings separately. Estimate onset and reversal curves with session-level uncertainty. Report offsets after 0.3, 1 and 3 s to separate slow creep from persistent error.
4. Compare the frozen model against a candidate with distinct breakaway and moving thresholds by direction. Add explicit backlash only if output sensing shows slack. Require better held-out reversal detection and absolute trajectory and final errors across sessions before changing the model. Never apply a fixed one-degree correction from this evidence. These roll results do not qualify 3D translation, contact or another joint.

## Reproduce offline

Run from Sim2Claw with the adjacent World Forge data and local receipts. The [audit](../../tools/audit_wrist_reversals.py) checks the trial binding, frozen model and split, replays the two held-out paths and saves source hashes in the output. The [tests](../../tests/test_wrist_reversals.py) include the initial seed alignment and hold selection. The existing agent preflight and brief refresh refused an external closeout path and symlink. This analysis used the original local evidence directly.

```sh
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/audit_wrist_reversals.py > runs/qualification/wrist-reversals/replay.json
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B -m pytest -q tests/test_wrist_reversals.py tests/test_motion_prediction_audit.py
```
