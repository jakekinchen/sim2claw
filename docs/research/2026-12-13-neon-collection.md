# SO-101 collection review after the two Neon runs

The physical arm **started at the exact folded rest** and later swept the workspace. The
first start replaced a stale goal. The second reused the updated goals. The two trials
therefore give one example of each startup method.

| Supervised bench trial, Dec 13 Central | Encoder evidence | Outcome |
|---|---|---|
| [Wrist and jaw, 18:50](../../runs/qualification/folded-start-fix-dec13/stage1_live/receipt.json) | 96 samples in 4.8 scheduled seconds. Wrist roll spanned 14.59° and the jaw spanned 22.32 percentage points. | Passed |
| [Unfold, pan and park, 18:52](../../runs/qualification/folded-start-fix-dec13/stage2_live/receipt.json) | 454 samples in 22.7 scheduled seconds. Lift spanned 56.26°, elbow 52.57° and wrist flex 60.75°. Five-axis tracking RMSE was 1.37°. | Completed the trajectory. Receipt failed the final gripper alignment check. |

Both used the digital leader in exact-follow mode with SysID v2 off. The
[second timeline](../../runs/qualification/folded-start-fix-dec13/stage2_live/timeline.jpg)
shows the sweep and return. These are useful motion and controller records. Neither
contains a demonstrated pick or transfer.

## Startup and park

At the first start the elbow encoder read 3051 and the stored goal read 2979.
Neon's new branch synchronized the goals to measured angles and the route accepted a
folded departure. The initial −0.913 mm was a **modeled margin deficit**. The run
did not measure the physical bracket or cable gap. All six torque bits were on
at the first check after the goal write, consistent with the
[FEETECH STS table, section 4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/).
The first position read completed 40 ms after the write began. That reading and
all 40 settle reads showed zero count displacement. Simultaneous onset and
travel inside that interval remain unresolved.

At the second park the jaw measured 1.900% against 1.360% commanded for **all 20**
final hold rows. The encoder immediately before disable read 2051. The retained
bank subsequently read 2043. All six axes had **zero recorded travel** through
121 torque-off observations over 3.87 seconds. The [independent observation](../../runs/qualification/folded-start-fix-dec13/after_observe/state.json)
repeated the same six readings, all off, with +3.03 mm modeled margin.
Foam contact and servo deadband remain possible explanations for the jaw offset.
The data distinguish a tracking residual from release travel, without identifying its cause.

The [offline collector replay](../../runs/qualification/neon-data-review-dec13/collector-replay.json)
reproduced refusal on the jaw alone. At the time of the review the closed-loop
collector required retained alignment. The waypoint runner defaulted to
synchronization on mismatch and proceeded from a mixed torque mask when
goals echoed correctly.
The physical trial observed an all-on mask. Mixed engagement has only fixture
coverage here. Keep this case out of unattended collection until the first-output
interval and partial or missing replies have been qualified on a restrained setup.
Qualify a repeatable empty-jaw park against independent readbacks before chaining
episodes. No tolerance change is supported by these two holds alone.

### Later offline repair

Both runners now default to the six-count check. They can reconcile a stationary
designated park while the arm is still holding it. They check sample age at
dispatch and keep the original release checks. Explicit startup recovery remains
a potentially energizing operation. The gateway aborts on a sampled mixed mask
and rechecks the all-off branch after diagnostics before any explicit enable.

The [independent replay and fault tests](../../runs/qualification/c2-pawn-dec13/neon-verify-RG9L3T/README.md)
reproduced the eight-count residual and passed seven simulated restarts after a
simulated recovery. Both default paths still refuse the [21:46 physical reading](../../runs/qualification/c2-pawn-dec13/live-preflight-214613-S65uPv/receipt.json).
The repair changes future controller behavior. It has no effect on the already
parked servo until a separately qualified physical recovery occurs.

## Recording quality

The [audit](../../runs/qualification/neon-data-review-dec13/audit.json) matched
550 desired vectors and phase labels to the compiler and all 550 samples to the camera
logs. All 3,182 frames decoded across six files and matched the index counts.
The first plan's zero-displacement `hold_start` had a movement duration and no
hold duration. The compiler emitted zero rows for that phase. The 40 gateway
settle observations are separate. Use recorded phase labels when segmenting the runs.

The [frame map](../../runs/qualification/neon-data-review-dec13/frame-map.csv)
uses the last camera callback by sample return. For 21 of 550 rows at least one
view was over 50 ms old by that measure. Camera callback times and source
presentation times also differ. These pairings are for inspection only.
Neither run stored exact command call times or current freshness per row.
Avoid using same-row images as pre-action inputs. On future captures, select
frames available before command dispatch, retain the view age and verify the
camera time base separately before drawing latency conclusions.

The two recorders now keep existing gateway timestamps, rate limiting, retries
and motor-current freshness. Receipts identify joint units and separate signed
endpoint offsets from travel through the independent observation. Existing
release checks and source receipts are unchanged. [157 offline tests](../../runs/qualification/neon-data-review-dec13/offline-tests.log)
passed with serial opening disabled. The new fields still need verification on
a future supervised capture. No additional physical session occurred in this review.

Local review used Python 3.12.12, ffprobe 8.0.1 and separate 4 GiB RAM claims.
The local checkout at `400706e4` includes uncommitted changes and diverges from
`origin/main` at `a14ed59e`. [Review file hashes](../../runs/qualification/neon-data-review-dec13/review.sha256)
describe the local review only. Recheck after changes to startup, calibration,
park target, cable routing or capture timing.
