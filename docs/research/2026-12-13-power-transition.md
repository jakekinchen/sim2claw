# Natural rest and digital power transition

**Keep powered operation paused.** A reliable restart needs a load-bearing
park that the arm returns to after release. The current fold is repeatable
while stationary but fails both retained-goal alignment and modeled clearance.
There is no qualified powered recovery from this state.

## What changed on the arm

Four [passive inspections](../../runs/qualification/transition-dec13/1797182653689850000/)
spanning 4.22 seconds returned six STS3215-family devices (model 777,
firmware bytes 3 and 9), position mode, torque off and no status errors.
The speed, moving, load and current fields read zero. PING and READ were
the only requests. These snapshots cannot exclude an intermittent fault
during engagement or establish mechanical support.

The [December 12 inspection](../../runs/qualification/drag_v1/inspection-20261212T201100Z.json)
and the new readings agree byte for byte on the persistent registers
sampled at addresses 0 through 39 of every servo. Of runtime registers
40 through 49, only the wrist-roll target changed, by two counts. The
elbow goal remained 2979. The observed elbow went from 2984 to 3051.
The [recorded release](2026-12-12-release-recovery.md) explains 66 counts
of the difference. The remaining one count is outside that recording.
There is no evidence of a changed elbow calibration in these reads. The
load path, support, cable routing and mechanical alignment remain unresolved.

## Separate the two startup conditions

| Passive input | Elbow error | Modeled housing margin beyond 2 mm | Exact-hold grid passing geometry |
| --- | ---: | ---: | ---: |
| Earlier rest | +5 counts | +11.47 mm | 169 of 169 |
| Current fold | +72 counts | −0.91 mm | 13 of 169 |

The [offline comparison](../../runs/qualification/transition-dec13/comparison.json)
uses the measured calibration and current workcell. For each row, vary elbow
flex and wrist flex independently over every integer offset from −6 to +6
counts, fix all other joints, and hypothetically match each goal to the
resulting position. Check strict geometry with no motion. The best margin
near today's fold is just +0.14 mm. These are deterministic sensitivity
tests. They establish neither a physical contact measurement nor a success
probability. No hypothetical goal was transmitted.

## Local change

The digital gateway now checks the measured-to-retained path with full
clearance even when the planning route allows folded departure. A matching
goal still needs clearance. The measured program origin and actual stored
command remain distinct for rate limiting. The gateway verifies the retained
bank, torque and exact position again after motor diagnostics. It issues no
goal write during digital startup. The first activation sample and all 40
settle samples share the caller's travel limits and strict geometry. The
first subsequent command is checked from the settled observation.

A [previous physical startup](../../runs/sync-button/instrumented-rest-sync-20261203T181308085816Z/receipt.json)
reported just two active drives after sending a goal. An [independent
STS3215 bench test](https://github.com/iory/feetech-cli#torque) also observed
engagement on a goal write. No non-energizing replacement procedure has
been verified for this assembly. Earlier paired leader and live-anchor
modes are outside this change and are unsuitable as recovery shortcuts.

## Reopening physical work

1. A qualified on-site technician needs to establish why the elbow settled
   farther, verify the support, elbow alignment, cable path and housing
   clearance, and establish a manufacturer-supported recovery for this
   assembly. Record the observed support and any service changes. See
   [robot servicing guidance](https://www.osha.gov/enforcement/directives/std-01-12-002).
2. Reinspect independently with torque off. Require all six positions and
   targets inside calibrated bounds, differences within six counts, and
   strict clearance with the current geometry. The read-only digital
   follower report includes separate alignment and simulated route results.
   Neither grants authority. A changed fixture or calibration requires a
   corresponding model update and a fresh preview.
3. With the supervised gateway, qualify a stationary start and shutdown
   first. Record activation, loaded settle, at least 121 passive samples
   over three seconds, independent final readback and camera evidence.
   Reject delayed drift or incomplete evidence. Repeat across independent
   sessions before claiming restart repeatability.
4. Recompute the [8 mm target and park comparison](2026-12-13-rest-reconciliation.md)
   from the verified start. Score independent physical tip observations,
   tracking and post-release stability separately. The existing simulation
   cannot validate the mechanical transition or the first unsampled transient.

## Validation scope

A fifth [physical read-only check with the updated preview](../../runs/qualification/transition-dec13/updated/read-only-20261213T173155223247Z.json)
reported both blockers, six torque bits off and zero writes. The supplied
anchor matched the measurement. That match says nothing about the separate
retained target comparison.

The [offline suite](../../runs/qualification/transition-dec13/suite.log)
passed 290 tests and 8 subtests. The [focused rerun](../../runs/qualification/transition-dec13/updated.log)
after adding the read-only preview passed 125 tests, overlapping the suite.
Fixture coverage includes a late change to each passive bank, a transient
visible only at activation, and a loaded pose differing from the seed.
These checks do not demonstrate a physical torque transition.

Local working tree at 400706e4 with pre-existing changes. The agent profile
and executor context reject divergence from origin/main a14ed59e. This is a
separate campaign issue. No branch update, deployment, powered trial or
autonomy promotion occurred. Preserve the original evidence and repeat the
comparison if the calibration, mechanism or workcell changes.
