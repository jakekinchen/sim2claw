# SO-101 wrist reversal and release evidence

The [follow-up inspection and controller changes](2026-12-12-release-recovery.md)
supersede the initial 40-sample release check and update the passive position below.

**December 12, 2026 · Powered testing stopped after delayed elbow movement.** The last passive inspection found all six torque bits off, with elbow count 3050 and goal 2979. The difference of 71 counts exceeds the six-count direct startup limit. No attempt was made to reposition the arm, rewrite that goal or re-enable torque. Electrical power at the supply is unverified.

![Wrist reversal results and delayed elbow movement](../../runs/qualification/reversal-boundary/boundary.png)

## Communication

The [first failed attempt](../../runs/qualification/actuator-characterization/block-01/receipt.json) lost the torque status reply at activation. The [disarmed test](../../runs/qualification/reversal-boundary/off-01/receipt.json) passed 128 six-motor sync reads, half immediately following a group torque-off write, with three cameras recording. The [instrumented stationary engagement](../../runs/qualification/reversal-boundary/hold-01/receipt.json) reproduced a failure at the same phase. One complete ID 1 torque-on reply arrived. The SDK timed out without the other five replies after approximately 50.5 ms. The gateway released before any callback. A separate passive inspection confirmed all off. The exact earlier packet contents are unknown.

For retained-goal digital starts the [gateway](../../src/sim2claw/physical_gateway.py) now checks each drive separately immediately after group enable, then requires the original full sync read. The [reply validator](../../src/sim2claw/torque_readback.py) preserves bytes and host chunk times and checks framing, ordered IDs, status, payload, checksum and agreement with the SDK. No enable or readback retries were added. A missing or bad reply aborts. The individual sequence checks a 15 ms elapsed limit after each returned read. A blocking SDK timeout can take longer.

The [revised disarmed test](../../runs/qualification/reversal-boundary/off-02/receipt.json) passed 64 cycles. The [first](../../runs/qualification/reversal-boundary/check-01/receipt.json) and [second](../../runs/qualification/reversal-boundary/check-02/receipt.json) stationary engagements passed with no motion target and zero encoder change. All nine later wrist sessions also passed activation. From start of activation verification to a complete sync reply took 7.38–7.47 ms across those 11 starts. This is a working mitigation. The extra direct reads also change timing, so these results cannot distinguish timing, bus interference or drive behavior. The physical cause is open. The improvement concerns activation only.

## What reverses

The first [moving run](../../runs/qualification/reversal-boundary/trial-1/receipt.json) hit the 0.75° tracking stop at update 221. The wrist lagged nine counts on return from −16. Torque release was verified. Its first two cycles returned three counts at −12 and five at +14. This interrupted run used a different center and speed and stays separate. Its final stored wrist goal was 1188, two counts below the original 1190.

The next seven sessions each opened a new gateway connection from an independently checked torque-off start, ran a frozen command sequence, released, and verified the result with a new passive read. The stored center was 1188. The probes moved one encoder count every 150 ms, held the excursion for at least 400 ms, then returned to the same goal and held for at least 650 ms. A return requires two counts outward and at least two counts back from the held position for the last three readings. These sequential trials share the same hardware and environment. Same-session cycles and ticks are correlated.

| Signed request in counts | Sustained returns | Return travel in counts |
|---|---:|---|
| +9, +10, +11 | 0/4 | 0 |
| +12 | 4/4 | 4, 3, 4, 4 |
| −9, −10, −11 | 0/3 | 0 |
| −12 | 0/3 | 0 |
| −13 | 0/2 | 0 |

The +12 result persisted when the excursion came second or third. On these specific runs the positive transition falls between +11 and +12 counts (0.967–1.055°). The negative transition extends past 13 counts (1.143°) in the accepted sample. The final excluded run complicates both estimates. Do not hardcode either number.

The **measured wrist angle at the turn** was more informative than the nominal excursion. All 12 turns within six counts (0.527°) of the return goal stayed put. All four at eight counts (0.703°) returned. Seven counts is unobserved. In the earlier [Dec 12 smooth trial](2026-12-12-physical-hold-and-wrist.md) the same +12 command left only six counts of gap and no return. At the slower cadence +12 left eight. The gap is observed after the outbound move. It is useful for a shadow predictor and unavailable to a command-only forecast unless the simulator predicts the outbound state correctly.

The [review](../../runs/qualification/reversal-boundary/review.json) covers 1,472 paired readings from 16 cycles. Per-session mean absolute angle error was 0.073–0.133°, p95 was 0.176–0.202° and maximum across all readings was 0.306°. The nominal-clock plant forecast **zero** sustained returns. It correctly classified all 12 nonreturns and missed 4/4 returns. Do not qualify reversal behavior from mean error. No model weights, compensation or runtime tracking limits were changed. This sample supports neither a universal bound nor independent 3D tool accuracy.

## Release failure and corrective checks

[Session 9](../../runs/qualification/reversal-boundary/trial-9/receipt.json) completed its wrist waveform. The −14 probe returned five counts and +11 returned three. Both started the return from gaps of at least eight counts. These are diagnostic observations only. The elbow stayed at 2984 through the pre-release read. It remained at 2984 at 787 ms, first changed at 820 ms, reached 3050 at 1.079 s, and stayed there through the separate passive read. All 40 torque masks were zero. [Camera frames](../../runs/qualification/reversal-boundary/trial-9/release.jpg) show the arm shifting around the same time. Times use host observations. The motion is consistent with passive settling, but the cause is unconfirmed.

The original receipt's pass flag checked torque-off and missed the 66-count (5.80°) drift. The immutable receipt is superseded for disposition by the [review](../../runs/qualification/reversal-boundary/review.json). The [direct controller](../../src/sim2claw/agent_control.py) now checks all 40 post-release positions against the last pre-release reading and reports travel over six counts as a fault, including transient departures. The [offline scorer](../../tools/audit_reversal_boundary.py) also checks the fresh post-release read against the original pose at release and retained goals. These checks detect movement after shutdown. They cannot prevent it or establish later stability. This final change was tested offline only.

Keep powered work paused until the physical support and clearance have been inspected, the cause of delayed movement addressed and the arm independently verified stable within the existing startup envelope. Reopen with stationary release observations over a longer window. Then reserve new independently reset sessions, counterbalance approach histories, target the missing seven-count gap and measure tool angle separately. Evaluate a direction-dependent breakaway model on entire new recordings, with return detection, false positives, path error, hold error and release stability scored separately.

## Reproduction

Run the [local review](../../runs/qualification/reversal-boundary/review.py) from the repository root with the original ignored evidence. It checks plan and source digests, replays the scoring logic, preserves failure dispositions and has no device calls. The [plot](../../runs/qualification/reversal-boundary/plot.py) consumes that review. The [test suite](../../runs/qualification/reversal-boundary/suite.log) passed 196 tests and eight subtests, including delayed drift, bad packets, partial engagement and prior gateway behavior. The project agent preflight and brief refresh still reject the external closeout path and symlink. Evidence was read directly.

```sh
uv run --locked python -B runs/qualification/reversal-boundary/review.py
uv run --locked python -B runs/qualification/reversal-boundary/plot.py
```
