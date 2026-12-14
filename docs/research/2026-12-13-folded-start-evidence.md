# Why the SO-101 moved before

Earlier runs used two different starts. On December 10 the controller
replaced stale targets with the measured pose and allowed a departure
from the fold. On December 12 it kept nearby targets. The earlier runs
show that each method has worked under some conditions. Neither established
simultaneous engagement, the load path at this fold or a safe response
to loss of drive. This investigation used recorded physical data, model
calculations and a simulated bus. It issued no hardware commands.

[Recorded elbow motion and modeled release energy](../../runs/qualification/previous-fold-dec13/comparison.png)
· [Reproduced comparisons and input hashes](../../runs/qualification/previous-fold-dec13/verified.json)
· [Raw startup feedback comparison](../../runs/qualification/previous-fold-dec13/feedback.json)

## Two different ways the stock arm started

In the 43 distinct sessions with release traces in the December 10–12
[audit](../../runs/qualification/natural-rest-dec13/evidence.json), each
activation check and the subsequent 40 settle checks recorded six drives
enabled. This sample excludes attempts that failed before reaching release.
It cannot give an activation success rate.

- **29 replaced stale goals.** The first saved phase already had six
  active flags. All six stored goals echoed the measured start. For lift,
  elbow and wrist flex, feedback at 67 also matched that start. The
  [recovered implementation](2026-12-13-goal-first-replay.md) issued a
  position command, requested group enable and waited 20 ms before checking.
  The receipts lack timing at the first output. Exact December 10 executable
  identity is unknown.
- **14 kept their targets.** One began with exact agreement. In the other
  13, the same three joints repeatedly showed positions 954, 2984, 980 and
  stored targets 960, 2979, 985. In both the last pre-enable and first
  activation diagnostics, current target feedback at 67 equaled the
  measured position at 56 on each of these joints while the writable
  targets at 42 remained unchanged. All 520 subsequent settle samples had
  zero reported travel on all six axes. Only the initial diagnostics contain
  those feedback words. The last settle checks were 634–716 ms after the
  activation phase timestamp.
- The [decoder](../../runs/qualification/previous-fold-dec13/feedback.py)
  checked all 22 saved six-drive torque replies across 11 of these 13
  starts, including IDs, lengths, checksums, status and values. The two
  others have decoded values only. The elbow diagnostics completed 7.5–14.0
  ms after the activation phase timestamp. Those are host intervals. None
  measures first output or rules out an earlier pulse. This is repeated
  evidence at **one five-count elbow mismatch**.

[FEETECH's STS memory table, §§2.3–2.4, 3.1 and 4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
distinguishes the two target words and describes automatic torque enable
on a position write. On December 3 the two first goal-write checks reported
000000 and 110000 in motor order. In both, subsequent sequential diagnostics
on motors 2–4 showed moving flags and feedback targets one count from
their then-measured positions in directions −, +, − respectively. The
retained comparison had three clear moving flags and zero feedback offsets.
The [December 10 wrist attempt](../../runs/agent-control/wrist-20261210T043345709291Z.json)
reported 011000. These observations establish inconsistent sampled states.
They cannot resolve output timing, whether a drive missed a command or
whether all six were ever physically in the sampled configuration at once.

## What changed between the two December 10 departures

Times below are Central. Both use the current follower calibration hash.
Positive elbow changes close the fold. Margins use today's strict model.

| Observation | [11:16 run](../../../world-forge/outputs/raw_intake/physical_so101_bench/stageA_rest_to_board_20261210T171632Z/metadata.json) | [11:44 run](../../../world-forge/outputs/raw_intake/physical_so101_bench/stageA_rest_to_board_20261210T174452Z/metadata.json) | [December 13 inspection](../../runs/qualification/engagement-audit-dec13/live/summary.json) |
|---|---:|---:|---:|
| Lift, elbow, wrist flex | 913, 3061, 917 | 985, 3063, 978 | 954, 3051, 980 |
| Position minus goal, same order | −158, +57, −77 | +72, +12, +61 | −6, +72, −5 |
| Clearance margin | −1.790 mm | −2.633 mm | −0.913 mm |
| Maximum body travel in 40 settling reads | 1 count | 1 count | No activation |
| Third requested change, count equivalents | 0, −5.44, 0 | +1.54, −3.30, 0 | No request |
| Third measured change at 150 ms | −22, +23, −19 | 0, +1, 0 | No measurement |
| Result | Stopped after 3 logged steps | Completed 450 steps | Passive only |

The first run was already moving opposite the elbow request when the
folded departure check tripped. Just before release the lift and elbow
read 870 and 3110, 20 counts beyond their respective configured lower and
upper limits. In the 40 release samples all torque flags read off. The
arm settled at [2077, 985, 3063, 978, 1211, 2035] by the eleventh read,
338 ms from the start of the release call. All of the remaining reads,
the [11:40 check](../../../world-forge/outputs/raw_intake/physical_so101_bench/multiturn_verified_20261210T174045Z.json)
and the successful start agreed exactly. An intervening camera failure
recorded no startup. No repositioning is needed to explain the recorded
positions. The interval between recordings was unobserved.

The 11:40 comparison reported no extra turns on any axis. Its phase,
angle limits and homing-offset bytes matched all six December 13 inventories
by motor ID. The [later diagnostic](../../../world-forge/outputs/raw_intake/physical_so101_bench/multiturn_preflight_live_receipt.json)
recorded 24 phase/lock writes and zero counter resets. Neither establishes
the earlier failed run's internal turn count or proves that an intervention
between runs fixed it. The local multi-turn procedure changes registers even
in inspection mode. It was not run here.

## Mechanical evidence

[Overhead sequence](../../runs/qualification/previous-fold-dec13/stopped-over.png)
· [Side sequence](../../runs/qualification/previous-fold-dec13/stopped-fast.png)
· [Image measurements](../../runs/qualification/previous-fold-dec13/images.json)

The side camera shows the upper arm actually changing position. Relative to
the initial frame 20, the pink band region moved down 9 pixels at frames
67–68, then up to 29–30 pixels above baseline at frames 79–102. At the
next powered run it was 29 pixels above that same baseline before departure
(frames 5–82). Two reference regions near the base moved at most one pixel
on either axis over those comparisons. The arm patch correlation exceeded
0.95. These are native image pixels after 180° rotation. The movie index
and decoded presentation timestamps agree within 0.77 ms in the windows.
Camera latency relative to the servo bus is unknown. No dedicated prop
or supporting hand is evident in the compared views. The inner seam and
any contact with cabling or fabric cannot be resolved from them.

The [energy calculation](../../runs/qualification/previous-fold-dec13/energy.json)
used the measured counts, two mass profiles and 13 angular mappings per
profile, including the unadjusted mapping and earlier sensitivity cases.
It calculated changes in gravitational potential from body masses and
center-of-mass heights and checked against MuJoCo potential energy. Relative
to the first sampled all-off position, the first run rose **126–133 mJ**
by 142 ms after release began. This was the largest rise among the 43
traces. Its final position was still 91–102 mJ above the first sample.
The successful run had zero observed release travel. December 12 trial 9
lost 41–48 mJ as the elbow slipped. These ranges describe model choices,
without a statistical uncertainty bound.

Gravity alone from stationary rest cannot supply the modeled rise. Motion
already underway, elastic preload, continued motor work, an external force
or discrepancies between encoder angles and link angles remain possible.
The readings do not measure drive current at release, kinetic energy,
contact force or cable tension. A candidate support must handle motion
in both directions. A simple catch below the arm would leave upward
rebound unresolved. The [photo and mesh comparison](2026-12-13-rest-gap.md)
also shows why the −0.91 mm margin cannot identify the supporting surface.

## Local correction and remaining qualification

The [new tests](../../tests/test_retained_handoff.py) reproduced a fault
after the first controller write. Following a changed command, the next
command could mask a dropped drive or an incorrect stored goal. During a
repeated hold, some faults were detected only after another callback.
The [gateway](../../src/sim2claw/physical_gateway.py) now verifies the
six torque flags followed by the exact raw goal bank after position feedback
for each retained hold and the first changed command. An incomplete mask
stops the check before the goal read. It preserves the fault and does not
issue a corrective goal. This adds two normal group reads during that
interval. Powered timing and pulses between observations remain unverified.

[Ten failing tests before the change](../../runs/qualification/previous-fold-dec13/pre.log)
covered dropped torque, wrong goals, lost replies, late replies and partial
banks. The expanded suite passed [490 tests and eight subtests](../../runs/qualification/previous-fold-dec13/tests.log),
including all 63 incomplete torque masks following first departure. The
serial-disabled [verification](../../runs/qualification/previous-fold-dec13/verify.py)
replayed all three folded poses on the actual gateway's simulated bus.
Each failed target alignment and, with hypothetical alignment, strict
geometry. Neither check produced any write. The earlier starts from trials
7 and 9 passed a hold and a small synthetic wrist departure on the same
fixture. The simulated bus does not reproduce electrical behavior.

The most informative stock-drive experiment is an **intentional, independently
restrained enable** on matching isolated equipment, comparing the previously
observed five-count elbow difference with the present 72-count difference.
Use synchronized per-drive output measurements, serial capture, independent
angle sensing and force measurements. Determine whether the first output
tracks the measured angle, the retained goal or another target, including
after lost replies or incomplete group delivery. A torque-only start that
initially holds the measured angle would still require verification through
the first target change. A genuinely passive goal change needs a verified
independent output inhibit. See the [qualification plan](2026-12-13-non-energizing-restart.md#qualification-plan).

For the assembled fold, establish the load path and cable clearance under
verified isolation and independent restraint. Measure support reaction
and link motion through load transfer and loss of output. The earlier
[retractable support concept](2026-12-13-supported-start.md) is unbuilt and
has no rebound containment qualification. Reopen powered testing once both
mechanical and electrical behavior are bounded and the gateway identity is
reviewed. See [OSHA integration and validation guidance](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4).
The autonomous preflight declined admission at local 400706e4 vs origin/main
a14ed59e. Nothing was deployed.

Local reproduction uses the [analysis directory](../../runs/qualification/previous-fold-dec13/).
Run images.py, energy.py, feedback.py, verify.py and plot.py there from the
repository root, each via its own training-ram 4 GiB claim and the locked
Python runtime. The targeted pytest list is in suite.txt. The older triangle
library, audit index, original videos and receipt trees are local dependencies.
