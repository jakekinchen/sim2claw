# Which SO-101 starts would today's checks reject?

**Scope update.** This comparison predates the two [Neon bench runs](2026-12-13-neon-collection.md).
The first of those runs started at the exact six encoder readings in question.

**Both checks reject some previously completed movements.** The records
also show why that result does not establish a safe rollback. Each of the
23 rejected starts with recorded motion and a completion flag replaced
the stored targets. No recorded start retained an elbow error over five
counts. None of the 43 starts in this comparison began at today's exact six encoder readings.

## What the controller compares

The [passive report replay](../../runs/qualification/startup-causality-dec13/preview.json)
matches the natural rest reference. The [raw recording](../../runs/qualification/controller-test-dec13/live/inspection.json)
reports elbow 3051 at address 56, goal feedback 3051 at 67 and command
2979 at 42. All 121 sweeps agree. The two isolated current flags remain
in the report. The 72 counts compare position to the stored command.
The feedback difference is zero. The first powered target is unknown.
[FEETECH's STS table](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
distinguishes these registers and describes automatic torque enable on
position writes.

The [release record](2026-12-13-retained-handoff.md) accounts for five
counts before release, 66 during the observation window and one more
afterward. The six-count tolerance is a project rule. The data do not
establish the physical cause of the settling.

The [box calculation](../../runs/qualification/startup-causality-dec13/geometry.json)
places the simplified upper-arm and wrist shapes 4.50248 mm apart.
The modeled margin is 4.50248 − 3.41557 − 2.00000 = **−0.91309 mm**.
The middle term represents an earlier reported touch with an unidentified
contact pair. Converting that reference into the current calibration frame
gives 3.59421 mm and a margin of **−1.09173 mm**. That frame discrepancy
cannot explain away today's refusal. Physical separation remains unknown.
The bracket on the lower arm is a separate surface. See the
[assembly analysis](2026-12-13-rest-gap.md) and [upstream model description](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/README.md).

## Test against recorded motion

The [comparison definition](../../runs/qualification/startup-causality-dec13/design.json)
uses the existing index of 44 same-profile records. One lacked a release
trace. The remaining 43 had distinct activation timestamps, 40 loaded
settle readings each and 40 release observations each. Selection for
recorded release excludes early startup failures. These counts cannot
estimate reliability.

For each start I evaluated alignment, the powered check at the measured
pose and the path to the retained command. The path added no refusals.
The last column requires both a positive source completion flag and
measured movement of more than six counts on at least one of the five
arm joints relative to the starting pose. Five sessions lacked a usable
motion series and two lacked a completion flag. Neither absence earned
a success. A completion flag describes the recorded run only.

| Current check that would stop the start | Starts | With measured motion | Completed with measured motion |
|---|---:|---:|---:|
| Neither | 16 | 12 | 11 |
| Alignment only | 22 | 22 | 21 |
| Clearance only | 1 | 0 | 0 |
| Both | 4 | 3 | 2 |

Of six starts over the elbow tolerance, four recorded motion and completion.
One recorded motion and a fault, and one had no movement series. All six
replaced the target. Of the 23 completed movements that would be refused,
21 also stayed within six counts throughout their short release recordings.
One start that passed both checks later moved 66 counts after disable.
The checks alone cannot predict release stability.

## What changed locally

Passive reports retain the goal feedback separately without new bus
requests. The workcell dashboard shows the two targets and clearance
arithmetic. A diagnostic solver checks the four oriented box pairs using
bounded least squares. Feasible points bound distance from above and
their separating projection bounds it from below. One earlier pose
returned zero from the original distance query despite the independent
bounds agreeing at 3.39888 mm. Correcting that reading would still leave
the pose below the modeled floor. Today's distance agrees with the
independent bounds. No admission decision changed.

**Engineering decision.** Keep a restart that reuses a stored command
separate from a start that deliberately captures the present pose. The
second needs measured first-output behavior on restrained matching
hardware, including partial activation and lost replies. Validate the
actual limiting surfaces and cable clearance in the installed fold
before revising the geometry model. These are the material differences
from the [earlier controller](2026-12-13-goal-first-replay.md). No
threshold, activation sequence or release behavior changed here.

[Comparison and hashes](../../runs/qualification/startup-causality-dec13/comparison.json)
· [Replay](../../runs/qualification/startup-causality-dec13/compare.py)
· [Independent calculation](../../runs/qualification/startup-causality-dec13/geometry.py)
· [267 passing tests](../../runs/qualification/startup-causality-dec13/tests.log)

Offline replay only, with separate 4 GiB RAM claims for the locked Python
jobs. Existing local and remote main differed at preflight. No deployment
or physical access occurred during this comparison.
