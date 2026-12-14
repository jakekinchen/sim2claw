# Elbow movement after release and what the twin can predict

**December 12, 2026. Keep powered trials paused.** The elbow was 72 counts from
its stored target at the latest read. No powered recovery, goal rewrite,
calibration change or controller deployment was performed in this review.

## What changed physically

The [ninth wrist session](../../runs/qualification/reversal-boundary/trial-9/receipt.json)
completed the waveform. All 40 torque masks read zero. Elbow motion first
appeared between 788 and 821 ms after the disable call began. The encoder
advanced from 2984 to 3050 by 1.08 s. The
[camera comparison](../../runs/qualification/reversal-boundary/trial-9/release.jpg)
also shows movement. The old pass flag is superseded. Keep this episode as
a failure in the release record and exclude it from successful wrist sessions.

The [release audit](../../runs/qualification/release-review/history.json)
found zero elbow travel in 13 comparable prior observation windows, including
one December 11 bench run. Those short windows and shared setup cannot
establish a failure probability. Timing is consistent with passive settling
under gravity or support shifting. The record does not isolate the mechanical
cause. The earlier loss of activation replies occurred in a different phase.
The [readback mitigation](2026-12-12-physical-reversal-boundary.md) passed
11 subsequent starts. The underlying communication fault remains unexplained.

Four [fresh passive reads](../../runs/qualification/release-review/passive-1797134881556331000.json)
over 3.55 s found identical positions and six torque bits off throughout.
The measured minus retained differences were −3, −6, **+72**, −5, +5, +3
in joint order. Only elbow flex exceeded the startup tolerance, at 3051
versus 2979 (6.33°). Supply isolation was not verified. No register writes
or motion commands were sent.

[Forward kinematics](../../runs/qualification/release-review/pose.json)
with the matching calibration estimates 20.50 mm peak tool displacement on
release and 19.87 mm between the latest and stored poses. The release
displacement vector was approximately (−5.65, −17.49, −8.52) mm.
This estimate depends on encoder calibration and rigid geometry. Independent
tool metrology is still missing. The 3 mm powered hold budget is a useful
scale comparison only.

## Changes in the current checkout

* Digital follower startup rejects a discrepancy over six counts on any
  axis before writing a goal or enabling torque, including when an alternate
  startup path would otherwise replace a target. The frozen session runner
  also checks the input pose and an independent post-run read.
* The [shared check](../../src/sim2claw/release_evidence.py) requires 121
  post-disable observations spanning at least three seconds, zero torque
  on all axes, no observation gap over 100 ms and at most six counts of
  travel from the pre-disable position at **every** observation. A nonzero
  torque bit interrupts observation and invokes the existing shutdown path.
  Six counts is a conservative diagnostic policy borrowed from startup.
  It is neither a safe clearance nor a model of the mechanics. A delayed
  shift outside the window can still occur.
* Direct control, the digital follower, both bench paths and pendant move
  and drag now score the trace. The pendant retains exclusive access through
  release and allows the worker to finish before shutdown. Physical drag
  qualification requires the observed release trace following the final
  telemetry read. Legacy short traces are for historical review only.
* Source identities cover the current release checks and torque diagnostics.
  The existing hardware review gate remains closed. Other checkouts and
  running services need their own version checks before use.

## Predicting the wrist turn

The [whole-session analysis](../../runs/qualification/release-review/verified/turn-gap.json)
reuses the seven completed, comparable recordings (trials 2–8). Each fold
withholds every cycle from one session. A return requires at least two counts
outward and two back for all three final samples. The 16 cycles include
four returns. Features were chosen after seeing these records, so these
results guide the next experiment and cannot support a reliability claim.

| Method | Returns detected | Stays correct | Abstained |
|---|---:|---:|---:|
| Frozen plant | 0/4 | 12/12 | 0 |
| Nearest request in the same direction | 4/4 | 11/12 | 1 |
| Gap measured at the turn | 4/4 | 12/12 | 0 |

The nearest-request baseline abstains on conflicting ties. A single threshold
on absolute request size or on the simulated turn gap could not separate the
training classes in any fold. The measured gap separated them at six counts
or less versus eight counts, leaving seven unobserved. It becomes available
only after the outward move. For example, the plant predicted gaps of 5.79
counts at +12 and 8.01 at −13. The encoders showed eight and six respectively.
The next actuator model should predict the outbound position by direction
and recent motion history before trying to predict a return. Do not use
a fixed wrist correction. Keep the [recurrent residual](../../runs/qualification/wrist-residual/v1/report.json)
offline because its previous whole-recording comparison failed.

## Demonstration and reopening conditions

Use the [50% simulation](../../runs/qualification/release-review/verified/score50.json)
with feedforward for the unloaded 8 mm XY gesture from recorded ready.
The worst final-hold error across the 24 renewed directions was 1.10 mm.
The [75% comparison](../../runs/qualification/release-review/verified/score75.json)
misses at 135° with 3.34 mm. The stationary release fixture exercises the scoring path
and assumes zero post-disable drift. Neither simulation forecasts a passive
drop. Report powered accuracy, return detection and post-release stability
separately. There are zero externally validated gesture pairs. The
[predefined qualification rule](2026-12-12-pendant-qualification.md) requires
59/59 independent representative successes for a one-sided 95% lower bound
of at least 95% on the specified gesture mixture.

Before further powered work, have a qualified person isolate the supply,
secure the arm against gravity and inspect the support, elbow assembly,
cable loading and calibration. Follow applicable equipment procedures and
[robotics safety guidance](https://www.osha.gov/enforcement/directives/std-01-12-002).
Resolve the physical cause and reconcile the measured and retained poses in a
reviewed, supported recovery. Do not silently rewrite goals or widen the gate.
Require fresh passive evidence within the startup envelope. Resume first with
supervised stationary checks and independent observation of the complete
release. Any drift or missing evidence stops the sequence. Only then collect
new counterbalanced sessions targeting seven counts and varying approach
history, speed and direction with a frozen model and independent sensing.

Reproduce the historical analysis using [release audit](../../tools/audit_release_history.py),
[pose review](../../tools/review_release_pose.py) and [turn-gap review](../../tools/audit_turn_gap.py).
Use the project RAM launcher for model evaluations. Outputs are local under
`runs/qualification/release-review/`. The final simulation bindings are in
`verified/`. Earlier drafts in the parent directory predate the ownership fix.
