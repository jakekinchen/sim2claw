# Autonomous starts from folded rest

**Local software changes, offline replay and simulation. No physical execution.**
The [saved passive observation](../../runs/qualification/rest-reconciliation-dec13/passive-1797144823007351000.json)
has elbow position 3051, retained goal 2979 and torque sampled off. The
72-count gap remains outside the existing six-count alignment check. This
assessment describes the recorded state, with no assertion of current power,
support or clearance. The [prior park experiment](2026-12-13-rest-reconciliation.md)
started at the retained position. This comparison starts at the measured pose.

## What previous autonomous runs establish

The [replay](../../runs/qualification/adaptive-start-dec13/history.json) covers
14 December 11 bench receipts on the same calibration, including incomplete
and aborted runs. Ten exceed the current alignment limit on at least one
axis. Thirteen reported replacing goals, and one reused a matching goal.
Every first recorded position matched the initial reading and every first
goal echo matched the measured start. All 40 subsequent settle readings per
session reported zero travel. The logs lack the interval from the potentially
energizing write to the first position sample. The timing of electrical
activation remains unknown.

Two releases peaked at 76 and 161 elbow counts even though the sampled
torque masks were off. A successful powered hold does not predict passive
settling. These readings also cannot establish that gravity, a support or a
cable caused the motion. The earlier wrist-only release is a separate event.

## Changes for autonomous operation

The shared passive assessment reports signed gaps by joint, exact alignment,
alignment within tolerance, stale goals, unverified torque-off or incomplete
observations. It grants no hardware authority. The hardware preview reports
path feasibility separately. The bench runners check the passive banks
before starting cameras, bind both banks to the preview, then require them
to match on the owned bus before activation. A refusal preserves the cause.
The digital follower also checks before consuming its one-shot attempt.
Studio drops old passive results on read failure.

The gateway records host timestamps around goal and enable calls and initial
position reads. They bound the observation gap without adding bus traffic.
They cannot show what happened between reads. The six-count policy, drift,
clearance, ownership and shutdown checks remain in force. No automatic
retry of an uncertain activation or physical goal reset was added.

## Initial command history changes the prediction

The [one-second comparison](../../runs/qualification/adaptive-start-dec13/transient/summary.json)
tests 28 combinations of delay history, stale-command duration and actuator
parameters. The nominal powered model predicts these tip departures from a
matched hold, sampled every 5 ms.

| Initial history | Peak deviation | At one second |
|---|---:|---:|
| Matched throughout | 0 mm | 0 mm |
| Old input for 5 ms, initially matched buffer | 2.00 mm | 0.012 mm |
| Old input for 20 ms, initially matched buffer | 8.00 mm | 0.012 mm |
| Old input already pending, matched input from time zero | 13.58 mm | 0.012 mm |
| Old input sustained | 13.58 mm | 13.58 mm |

The model represents ordinary powered response. It cannot identify which
history an actual drive uses on enable, electrical activation, partial
engagement, contact forces or passive settling. These simulated durations
do not define a safe timing window. A small final error can obscure a
large peak.

## Same world targets from the observed start

The [frozen comparison](../../runs/qualification/adaptive-start-dec13/departure/design.json)
uses the previous 11 offsets and three plant settings. Each hypothesis
begins with a one-second simulated hold. The same plant continues through
departure, the point and return to a separate hypothetical supported park.
Only departure can use the simulator's folded clearance exception. The
target and return require strict clearance. The assumed park remains
unverified and its coordinates are for offline analysis only.

[Results](../../runs/qualification/adaptive-start-dec13/departure/report.json)
show 33 of 33 trajectory checks passed with a matched history. The worst
target hold was 2.425 mm, worst park hold 2.674 mm and maximum endpoint
discrepancy five counts. Movement took 17.05–19.20 seconds excluding the
initial hold. The 8 mm upward point took 18.10 seconds plus the hold and
stayed within 0.826 mm across all three variants. With the old command
already pending, every case stopped at the same 10 ms hold violation
before the first route command. These are repeated deterministic conditions,
not independent trials or physical success rates.

## Conditions for a physical comparison

Resolve the mechanical support and clearance at the resting configuration
with a qualified on-site inspection and a supported recovery method for this
assembly. A position write can [energize an STS3215](https://github.com/iory/feetech-cli#torque).
The local checkout also fails the agent identity check against origin/main.
No deployment or merge was performed. After resolving those blocks,
establish a supervised stationary start and release with independent
observation spanning the first write, peak displacement, passive stability
and the next fresh start. Keep that evidence separate from target accuracy.

[Offline tests](../../runs/qualification/adaptive-start-dec13/tests.log)
passed 358 cases and eight subtests. After adding timing instrumentation,
the [focused rerun](../../runs/qualification/adaptive-start-dec13/timing.log)
passed 233 cases and eight subtests, including two new timing regressions.
The suites overlap. The tests used synthetic hardware.
