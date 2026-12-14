# Rest, startup and return to park

**Physical motion blocked.** Natural rest is where the unpowered mechanism
settles. A park suitable for restart also needs verified mechanical support,
clearance and alignment with the retained servo targets. The arm has two
observed resting configurations. The cause of the transition remains open.

## Physical measurements

Four [read-only gateway inspections](../../runs/qualification/rest-reconciliation-dec13/passive-1797144823007351000.json)
over 3.26 seconds returned identical positions, retained goals and six torque
bits off. There were zero register writes or motion requests. The readings
precede the software changes below.

| Joint | Measured | Retained | Difference in counts |
|---|---:|---:|---:|
| Shoulder pan | 2079 | 2082 | −3 |
| Shoulder lift | 954 | 960 | −6 |
| Elbow flex | 3051 | 2979 | +72 |
| Wrist flex | 980 | 985 | −5 |
| Wrist roll | 1193 | 1188 | +5 |
| Jaw | 2056 | 2053 | +3 |

The [previous release](2026-12-12-release-recovery.md) recorded 66 counts
of elbow travel beginning about 0.8 seconds after disable. The 72-count
difference today measures position relative to a goal. These quantities
have different references. The recorded motion is consistent with settling
under load but does not identify the cause. No evidence here warrants a
calibration change.

The strict model places this resting configuration 0.91 mm inside the
required clearance margin. This estimate cannot establish physical contact.
Even if the goals matched here, the clearance issue would remain. A write
can itself activate a servo, as observed on an [STS3215 bench](https://github.com/iory/feetech-cli#torque).
No reset, goal replacement, power cycle or torque enable was attempted.
The existing six-count startup limit remains in force.

## What changed locally

The digital gateway rereads all retained goals on the owned bus before
the final torque and position checks. A changed bank aborts startup.
A normal shutdown now captures all six retained goals ahead of the last
position and torque sample. The verifier checks peak travel over all 121
reads spanning at least three seconds and final alignment within six
counts on every joint. Where a separate passive inspection follows, it must
agree on the goals and also meet the alignment test. Missing evidence
fails verification. Historical short traces remain useful for drift review
only. Fault shutdown still attempts immediate disable without waiting for
a parking maneuver. No new motion command was added to the live path.

A clean torque mask can coexist with failed alignment. In the simulated
pawn fixture the latched jaw ends 33 counts from its goal. The grasp event
remains recorded, and the overall receipt fails. The open-jaw case checks
the successful end state separately.

The [offline regression run](../../runs/qualification/rest-reconciliation-dec13/verified.log)
passed 313 tests and eight subtests. Coverage includes a changed goal before
enable, lost goal readback at shutdown, a simulated 66-count slip followed
by an attempted restart, the aligned restart case, and the closed-loop
pick-and-place fixture. That fixture now removes simulated jaw contact once
the pawn is released. All gateway tests used simulated devices.

## Offline experiment

The [original rehearsal](2026-12-13-autonomous-movement.md) ended at Ready.
The [new benchmark](../../tools/benchmark_park_cycle.py) assumes a supported
park exactly at the retained goals, with 12.46 mm of modeled margin above
the clearance threshold. It does not move from the current pose into that
state. Support, initial energization and passive settling are outside the
powered plant model.

The route approaches an intermediate pose, targets one point relative to
that pose and returns to the original six joints. Strict clearance is
required throughout. Compensation is removed through the command governor
during the park hold. Each phase must meet the 3 mm limit for six readings,
plus final joint tolerances. The endpoint check compares estimated measured
counts against the goal and park, and the goal against park, over the final
six readings. Count conversion uses a simulated grid. It cannot prove
actual register contents.

The [first comparison](../../runs/qualification/rest-reconciliation-dec13/cycle/report.json)
staged 35% of the way to Ready and passed 18 of 21 cases. Two returns failed
clearance, and one target hold failed. After a [staging comparison](../../runs/qualification/rest-reconciliation-dec13/stages.log),
the candidate used 40% and tested four additional diagonal offsets. Changing
the staging pose also changes absolute target locations.

The [frozen inputs](../../runs/qualification/rest-reconciliation-dec13/candidate/design.json)
bind the model, calibration, software and passive inspection. The
[candidate results](../../runs/qualification/rest-reconciliation-dec13/candidate/report.json)
cover 11 offsets under nominal conditions, 10 ms extra delay with 20% larger
deadband, and that stress with encoder quantization. All 33 simulated
cycles passed in 16.00–18.15 seconds of powered trajectory time. The
worst target hold reached 2.991 mm, with little margin. Worst park hold
was 2.656 mm and peak count discrepancy was five. These are deterministic
cases sharing a fitted plant. They give no physical success probability.

For a future paired benchmark, the 8 mm upward request reached a maximum
0.861 mm simulated target error across three cases. The 17.05 second route
includes return to park. Its requested world point was
(−47.619, 843.734, 1152.860) mm. Regenerate and recheck it if the starting
configuration changes. There is no live execution mode in this benchmark.

## What would resolve the block

A [sensitivity check](../../runs/qualification/rest-reconciliation-dec13/sensitivity.json)
substituted four earlier passive endpoints from December 11 on the same
calibration. All four are within six counts of each simulated final goal.
Their original release windows were only about 1.3 seconds. If today's
resting position recurs, all 33 final goals would fail by an elbow gap of
72–73 counts. This substitution tests sensitivity only. No simulated
command was paired with a new physical trial.

A qualified on-site inspection needs to establish the load-bearing rest,
cable and housing clearance, and a supported recovery procedure for this
assembly. A repeatable supported park near the retained targets is a
candidate. Using the folded rest would also require resolving the clearance
deficit. Neither candidate is verified. See [robot servicing precautions](https://www.osha.gov/enforcement/directives/std-01-12-002).

Before physical benchmarking, require a fresh aligned all-off inspection,
strict clearance, an admitted reviewed gateway and a supervised stationary
hold and release with independent passive readback. Repeat across independent
sessions before claiming reliable restarts. Compare the same frozen target,
path and timestamps with independent physical tip measurements. The
pendant hardware review flag remains false. The agent preflight also
rejected the divergent checkout at 400706e4 versus origin/main a14ed59e.
No deployment, merge or promotion occurred.
