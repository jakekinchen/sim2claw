# Why the previous starts differ from today's fold

At 17:36 Central on December 13 the [new physical recording](../../runs/qualification/engagement-audit-dec13/live/summary.json)
showed one distinct six-axis position across 121 sweeps spanning 5.35 seconds.
The elbow was at 3051, its writable goal was 2979, and feedback at register
67 was 3051. All torque reads returned zero. Wrist roll reported one raw
current count on sweep 48 and zero on both adjacent sweeps. The diagnostic
retained this flag. The session closed after six pings and 1,488 reads.
It sent zero register writes or motion commands. There was no power change.

## A delayed release accounts for most of the discrepancy

The [release in trial 9](../../runs/qualification/reversal-boundary/trial-9/receipt.json)
started with the elbow at 2984, already five counts from the goal. It
remained there through 787.9 ms after the disable call started. At 821.0
ms the encoder read 2987, then climbed to 3050. All 40 sampled torque
masks were off. Another count separates that endpoint from the latest
reading. Together this accounts for the 72-count error. In
[trial 7](../../runs/qualification/reversal-boundary/trial-7/receipt.json)
the same pre-release elbow position held through 1.26 seconds. The
[mechanics analysis](2026-12-13-restart-comparison.md) supports gravity
as a contributor. The different outcomes leave the exact trigger open.

## What actually happened after earlier commands

I compared pre-command raw banks with first post-command readings and
later passive inspections. The [matched records](../../runs/qualification/engagement-audit-dec13/history.json)
preserve each input hash. In ID order, the first post-goal torque flags
were 000000, 110000 and 011000. There were eight cases where a goal
changed and its drive first reported off, and one case where an unchanged
goal coincided with an on flag. Changes to stored values alone cannot
explain the observed flags.

In [one December 3 run](../../runs/sync-button/instrumented-rest-sync-20261203T180947570981Z/receipt.json)
the group first read all off. Diagnostic reads of axes 2, 3 and 4 starting
4.3 to 6.8 ms after the phase timestamp all reported the moving flag set.
The [partial run](../../runs/sync-button/instrumented-rest-sync-20261203T181308085816Z/receipt.json)
had the same three moving flags. During a [retained hold](../../runs/sync-button/instrumented-rest-sync-20261203T181413534142Z/receipt.json)
they were clear at that stage. These were sequential software observations.
They cannot establish motor current, shaft motion, simultaneous activation
or the exact first tick. The December 10 [wrist attempt](../../runs/agent-control/wrist-20261210T043345709291Z.json)
has a later goal readback only. [FEETECH's STS table, section 4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
documents automatic torque enable on a position write.

### Separate December 10 stationary hold

The [three recorded callback requests](../../runs/agent-control/lift-20261210T073502107277Z/trial.json)
were unchanged. The [camera analysis](../../runs/qualification/engagement-audit-dec13/timing.json)
uses the third logged callback as time zero. The side-view link shifted
2.01 pixels at −56.8 ms versus a fixed patch at 0.08 pixels. The wrist
camera's background shifted 6.12 pixels relative to the gripper patch at
−28.7 ms. Overhead motion appeared later. These are relative image
measurements on 1080 by 612 frames. Some tracks fail during fast movement.
Frame matching residuals stayed below 0.74 ms against the movie index.
Camera timing relative to the motor electronics remains unknown. The
[side frames](../../runs/qualification/engagement-audit-dec13/lift.png)
show the wrist rising away from striped fabric and coming down again.
There is no measurement of contact force, support, supply voltage or
the physical write times. This incident differs from trial 9, where
encoder travel began well after disable. Neither identifies the cause of
the other.

## Software fault reproduced and corrected locally

In the [baseline fixture](../../runs/qualification/engagement-audit-dec13/baseline.json)
the first controller hold after startup could be followed by a drive
dropping out, an elbow excursion of 66 counts or a goal changing by 72.
A second identical hold command could overwrite the changed state before
the next sample. The fixture intentionally tracks commands perfectly
and can re-enable a missing drive on a goal. A lost torque reply was
first noticed at release. These are injected faults, not a diagnosis of
the electronics on the physical arm.

The [gateway](../../src/sim2claw/physical_gateway.py) now rechecks the
goal, position, loaded travel, geometry and torque bank after the callback
during a retained digital start that uses the retained goal as its control
origin. The check stays active through dispatch of the first changed raw
target. It checks freshness again after route validation, verifies measured
travel after a repeated hold and latches a failed handoff until close.
The [direct controller](../../src/sim2claw/agent_control.py) records the
handoff and preserves a controller fault if release verification also
fails. The additional reads take time and cannot make the bank checks
atomic. Their powered timing has not been measured. Normal trajectory
tracking after departure remains a separate path.

The [same fixture after the patch](../../runs/qualification/engagement-audit-dec13/patched.json)
withheld the second write for all four faults. The unaffected control
completed both. [Regression tests](../../tests/test_retained_handoff.py)
also cover a first movement request, stale observations, post-command
drift, transient recovery and raw quantization. The [suite](../../runs/qualification/engagement-audit-dec13/tests.log)
passed 479 tests and eight subtests.

## Reopening physical work

[Offline verification with serial disabled](../../runs/qualification/engagement-audit-dec13/verified.json)
checked all 1,452 repeated replies against their wire bytes. The two
earlier trial inputs reached a simulated initial hold. Today's single
distinct state was refused before any activation. Hypothetically matching
the goal still failed the [modeled clearance margin](2026-12-13-rest-gap.md)
by 0.913 mm. No physical overlap was established.

For a powered trial, first establish a restrained load path and check the
bracket, housing and cable throughout the departure. Separately resolve
the first command's behavior using [independent current, voltage and motion
measurement](2026-12-13-non-energizing-restart.md#qualification-plan).
The [support design](2026-12-13-supported-start.md) is unbuilt. The local
gateway changes have no deployment or powered qualification. The agent
preflight remains blocked by local 400706e4 differing from origin/main
a14ed59e. No prior work was reset.
