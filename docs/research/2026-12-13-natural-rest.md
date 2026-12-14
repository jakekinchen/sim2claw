# Starting from the December 13 natural rest

**The folded pose is now a passive reference for the calibrated follower.**
The software can recognize this pose and initialize an offline digital leader
without a person positioning the arm. Repeated settling, mechanical support
and powered startup remain unqualified. The production gateway refused
this state on its simulated bus before any write.

## What the arm actually did

The raw reference in shoulder pan, lift, elbow, wrist flex, roll and jaw
order is `[2079, 954, 3051, 980, 1193, 2056]`. The six targets still read
`[2082, 960, 2979, 985, 1188, 2053]`. The reference is used only for
comparison. Nothing sends it to the follower or treats it as a park goal.

All [24 readings in six windows](../../runs/qualification/natural-rest-dec13/evidence.json)
matched over 17 h 49 min, including four
[new passive reads](../../runs/qualification/transition-dec13/1797199047463454000/)
at about 15:57 Central. Each reported six torque bits off and zero writes
and motion commands. Persistent bytes 0–39 matched the earlier inspection.
The windows sample the same settling episode with long gaps between them.
They cannot establish continuous stability, electrical isolation or support.

The [release review](../../tools/audit_natural_rest.py) deduplicated the
December 10–12 inputs. Of 44 records, 43 had distinct release traces and
42 had a separate passive read afterward. None ended exactly at this
reference. Only [trial 9](../../runs/qualification/reversal-boundary/trial-9/receipt.json)
came within six counts on all axes. It ended one count short after the
delayed 66-count elbow slip. Eleven releases began within six counts of
trial 9's pre-disable position on every axis. Only trial 9 reached the
neighborhood. These were different tasks and short, 40-read observations.
They do not estimate a failure rate or pass today's 121-sample release test.

## Why a repeatable reading is insufficient

The [two side photographs and mesh audit](2026-12-13-rest-gap.md)
put the narrow seam near the motor bracket. A single frictionless contact
between the bracket and shoulder case can balance the modeled elbow load
yet leave at least 0.14 N·m of shoulder lift torque unexplained even with
nominal joint friction. [Static balance](../../runs/qualification/natural-rest-dec13/support.json)
uses the model gravity bias and the derivative of triangle separation
with respect to lift and elbow. Two finite difference sizes agreed.

A [second possible contact](../../runs/qualification/natural-rest-dec13/base.json)
is the printed upper arm near the shoulder motor mount. In a
[two-contact model](../../runs/qualification/natural-rest-dec13/seat.json)
the load could be shared, assuming unverified angular offsets and nearly
touching surfaces. Even that hypothesis leaves wrist flex torque beyond
the nominal friction model. Gear friction, compliance, cables, additional
contacts and model errors remain possible. Neither contact nor the loads
were measured. No encoder calibration was changed.

## Departure test at the measured position

The [offline departure](../../runs/qualification/natural-rest-dec13/depart.json)
replayed a one-second hold, departure, 8 mm upward point and return to
a separate hypothetical park. It assumed motor output and used the
existing simulator departure model. The strict powered gateway was tested
separately. The contact checks are geometric postprocessing at selected
samples. They do not simulate forces, the enable transient or release.

- With the measured position already in the controller history, all
  three plant variants completed the rehearsal. At three seconds into
  departure the two candidate contacts were separated by at least
  2.56 mm and 21.04 mm across the three mesh checks.
- With the retained target pending, each simulation stopped at 10 ms,
  about 4 mm from the initial tip position, before the first route step.
  This is model behavior, not a measured timing limit.
- Transferring just the initial relative movement of the successful
  December 10 departure to the two-contact model closed the bracket
  gap at the first sample. The prior success does not establish
  separation from this pose.

## Automatic recognition and controlled startup

The [passive preview](../../src/sim2claw/digital_follower.py) recognizes
an exact match on the measured profile independently of goal alignment.
Read-only inspection no longer needs a caller-supplied anchor. Planning
and execution still require one. The [dashboard](../../src/sim2claw/robot_bench.py)
shows support unverified. A [serial-disabled replay](../../runs/qualification/natural-rest-dec13/verified.json)
decoded all four new register captures, recognized the reference and
seeded the host from each observation. Alignment still failed at the
elbow by 72 counts. Even an exact goal fails the modeled power clearance.

[FEETECH's STS table, §4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
says a position write can engage torque. The
[simulated gateway tests](../../tests/test_natural_rest.py) reproduced
identical first replies after partial and full early engagement. Only
one of 4,096 synthetic combinations of goal delivery and torque flags
had every goal updated and every flag on. The combinations are a logic
test with no assumed probabilities. No test establishes a physical
output inhibit.

A route to unattended starts without hand positioning requires these
separate demonstrations.

1. Identify the actual contacts and cable loading under verified isolation.
   Verify independent support for the loaded axes at this pose. An indexed
   cradle with independent seating and load sensing is one candidate if
   the natural stops cannot be verified. Include a way to contain gravity
   motion on partial power or power loss. Validate the as-built contact
   model, intended unloading and clearance of every other surface.
2. Establish the first active target on a guarded matching actuator and
   then a group fixture. Test the [controlled first command](2026-12-13-goal-first-replay.md)
   under independent restraint with current, output and shaft measurements.
   If passive goal replacement is required, use a controller with a
   separately verified output inhibit that keeps logic and feedback alive.
   Verify the complete target bank before intentional enable and measure
   the first output under stale and partial delivery. The installed stock
   drives have no verified such path.
3. Require a reviewed stationary engagement, independently observed
   unloading, complete release and separate passive reread across
   independent cycles before unattended operation. Lost replies, drift,
   stale data or uncertain support must stop progression without a retry.
   See the [qualification plan](2026-12-13-non-energizing-restart.md#qualification-plan)
   and [robot safety and acceptance testing guidance](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4).

## Validation

[293 tests and eight subtests passed](../../runs/qualification/natural-rest-dec13/tests.log).
The [replay](../../runs/qualification/natural-rest-dec13/verify.py)
binds code and evidence hashes. The [departure driver](../../runs/qualification/natural-rest-dec13/depart.py)
uses the earlier mesh audit files and local fitted model. Run from the
checkout with a separate 4 GiB training-ram claim per model job. The agent
check and executor context both reported repository identity drift at
400706e4 versus origin/main a14ed59e. No deployment, physical motor test,
calibration change or gate relaxation occurred.
