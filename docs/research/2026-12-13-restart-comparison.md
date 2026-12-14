# Why a previously running arm can fail its next start

**Physical startup remains blocked.** The December 13 read-only inspection
returned elbow 3051 against a stored 2979, torque off on all six axes, and no
writes. Both the six-count check and the strict housing clearance check
failed. See the [inspection](../../runs/qualification/restart-audit-dec13/read-only-20261213T173504931816Z.json)
and [recovery conditions](2026-12-13-power-transition.md).

## Camera check

The [three assigned cameras](../../runs/qualification/restart-audit-dec13/cameras/receipt.json)
recorded 169 frames with no reported camera errors. The serial read and camera
recording were separate observations. No powered transition was requested.

| Overhead, before release | End of release | Current |
| --- | --- | --- |
| [Trial 9 at 16.25 s](../../runs/qualification/restart-audit-dec13/cameras/over-16.25.jpg) | [18.45 s](../../runs/qualification/restart-audit-dec13/cameras/over-18.45.jpg) | [Fresh frame](../../runs/qualification/restart-audit-dec13/cameras/over-1.jpg) |

Full-resolution grayscale [template comparisons](../../runs/qualification/restart-audit-dec13/cameras/alignment.json)
found the wrist camera moved (−14, −27) pixels during the release in the
overhead image, with the pawns and base reference stationary. Against the end
frame, the four fresh frames all matched the wrist camera and pawns at
(0, 0) pixels, with wrist correlation 0.896–0.897. The jaw matched poorly
across lighting changes and was excluded as a quantitative reference.
The [side view](../../runs/qualification/restart-audit-dec13/cameras/view-1.jpg)
has substantially different framing from the [earlier view](../../runs/qualification/restart-audit-dec13/cameras/view-18.45.jpg).
Revalidate side-camera calibration before using it for triangulation. The
[gripper camera](../../runs/qualification/restart-audit-dec13/cameras/innomaker_312/scene.jpg)
faces up. The views cannot measure the hidden housing gap, establish the
load-bearing contact or exclude trapped cabling.

## Why the previous runs matter

The [December 10 board approach](../../../world-forge/outputs/raw_intake/physical_so101_bench/stageA_rest_to_board_20261210T174452Z/metadata.json)
completed from a similarly folded elbow at 3063. The shoulder was 72 counts
from goal, elbow 12 and wrist flex 61. The old code replaced goals before
group activation. Today's large mismatch is at the elbow. A previous
[partial engagement](../../runs/sync-button/instrumented-rest-sync-20261203T181308085816Z/receipt.json)
makes repeating a goal write unsuitable as a passive reconciliation method.

[Trial 7](../../runs/qualification/reversal-boundary/trial-7/receipt.json) and
[trial 9](../../runs/qualification/reversal-boundary/trial-9/receipt.json)
started with identical measured and target banks. Over 281 samples, commanded
and measured positions differed between runs only on wrist roll. The maximum
command difference there was 0.176 degrees. The last powered positions were
one wrist-roll count apart. Trial 7 held still through 40 release reads.
Trial 9 moved 66 elbow counts starting roughly 0.8 s after disable. The
elbow target stayed unchanged.

[Static MuJoCo replay](../../runs/qualification/restart-audit-dec13/gravity.json)
estimates 0.447 N·m of gravity torque toward folding at both releases, and
a 0.047 J potential energy decrease during the slip. This uses the model
mass distribution with zero velocity at each observed pose. Gravity favors
the observed direction. It cannot explain why only one release moved.
Unmodeled support, friction or cable forces remain plausible. No measured
torque or causal determination follows from the calculation.

## Fixed target replay

The [offline benchmark](../../tools/benchmark_retained_restart.py) binds the
initial encoder pose separately from the retained command. The plant now
keeps that command throughout a one-second simulated hold when using this
mode. The earlier delayed-goal experiment remains available as a separate
counterfactual. The comparison uses the direct controller's tighter travel
limits and full clearance. It does not model the electrical enable transient.

Of [18 recorded inputs](../../runs/qualification/restart-audit-dec13/comparison/report.json),
12 failed alignment and five failed geometry, with overlap. Five passed
both screens, including the duplicate starts of trials 7 and 9. Four
distinct starts times three plant conditions gave 12 simulated approaches to
the same point (−47.619, 843.734, 1152.860) mm and returns to their respective
stored parks. All 12 passed the powered simulation. Worst target hold
error was 1.0463 mm. The cases share one fitted plant.

Transferring trial 7's observed relative release motion onto those endpoints
left all 12 within alignment and geometry limits. Transferring trial 9's
motion failed alignment in all 12 and geometry in eight. These are sensitivity
tests with the two observed excursions, not physical repetitions or estimates
of slip likelihood. Neither short release record qualifies the current
three-second shutdown requirement. The [140 offline tests](../../runs/qualification/restart-audit-dec13/checks.log)
include recovery from a transient slip in the data, stale starts, inconsistent
command origins and invalid release clocks.

## Next physical evidence

A qualified on-site inspection must establish the support and clearance,
resolve the elbow shift, and recover an aligned parked state by a procedure
appropriate to this assembly. Verify stationary engagement and a complete
release across independent sessions before repeating the point benchmark.
The side-camera change also needs checking before physical targeting claims.
The changes remain local on a divergent checkout. No deployment or powered
session was performed.
