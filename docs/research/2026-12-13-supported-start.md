# A supported departure from the observed fold

**The first physical start remains blocked.** The new result is a candidate
mechanical handoff and an offline check of subsequent warm restarts. This
design keeps the starting pose fixed. A qualified fixture would have to
support it in place and contain a fall throughout the transition. No such
fixture or independently inhibited drive has been verified on the arm.

[Side projections of the three support points and the interference](../../runs/qualification/start-bounds-dec13/concept.png)
· [Numerical results](../../runs/qualification/start-bounds-dec13/envelope.json)
· [Independent geometry check](../../runs/qualification/start-bounds-dec13/verified.json)

## Why the arm cannot be declared seated

The last [passive readings](2026-12-13-natural-rest.md) show elbow 3051
against goal 2979. The software recognizes the pose with no goal writes.
The −0.91 mm value is a shortfall against a biased model threshold.
The [two side photographs](2026-12-13-rest-gap.md) show that the close seam
is near the motor bracket and leave cable depth and actual contact unresolved.

I checked the earlier [elbow mapping](../../runs/sync-button/elbow-release-existing-evidence/holder-cable-map-9WPg0lpb/RESULT.md)
against full triangle distances and 42 post-release observations. The
December 3 [hand-guided sweep](../../runs/sync-button/targeted-shoulder-elbow-20261203T174213458135Z/readings.jsonl)
has 877 observations with all torque flags off. The sampled homing bytes
were unchanged between the two register captures even though the calibration
ranges changed. That permits a raw-count comparison, subject to assembly
changes, backlash and compliance.

The [recalculation](../../runs/qualification/start-bounds-dec13/contact.json)
puts the first near-touch at extension at −101.62° on the upper and lower
arm meshes, versus the earlier extrapolation of −101.85°. The folded
bracket and upper arm approach within 0.001 mm near +90.71°. The modeled
span of 192.33° is smaller than both the 875–3066 sweep (192.62°)
and the span to the later passive 3069 reading (192.88°). Using 4096
instead of the repository convention of 4095 still gives 192.57° and
192.83°. One constant offset cannot explain all of those counts as
rigid travel between these two stops. The hinge was occluded at extension
and hand force was present in the sweep. The 3069 reading is an attained
position with different shoulder and wrist positions, without a measured stop.

| Assumed calibration reference | Bracket to shoulder case today | Bracket to arm today | Rounded shell to arm today |
|---|---:|---:|---:|
| Extension at 875 | 1.73 mm | 1.89 mm | 16.63 mm |
| Fold at 3066 | 2.26 mm | 2.34 mm | 17.18 mm |
| Fold at 3069 | 2.74 mm | 2.75 mm | 17.69 mm |

These are scenarios at nominal shoulder mapping. Their spread is not an
uncertainty interval. The earlier model that puts two surfaces in contact
today gives intersecting surfaces at both previous December 10 starts
and at 3069. It cannot establish a repeatable seat. The model guard,
calibration and physical minimum have been left unchanged.

## An in-place support concept

I screened a retractable three-point support outside the narrow fold. One
reaction is on the upper arm near the elbow and two are on the wrist
housing. Using the [Innomaker payload estimate](../../calibration/so101/follower_mass_profile_innomaker_v1.json)
and the older mass profile, positive normal reactions balance shoulder
lift, elbow and wrist flex in each of the three fits above. The other
axes retain small residual moments. This is a static calculation.
It neither sizes the support nor establishes structural capacity, stability,
or the ability to arrest a moving load.

Each fit requires independent adjustment. Reusing the middle fit's fixed
locations gives about 0.64 mm interference at one wrist contact under the
extension fit and about 0.59 mm of air at that point under the other fold
fit. A pose match cannot replace direct load and seating measurements.

I then added a stationary transfer waypoint to the earlier simulated
departure. The model starts at the saved six-axis position with a hypothetical
matching drive history. Its first leg uses the existing simulation-only
folded departure allowance. The transfer pose and subsequent nominal route
were also checked with strict geometry. The actual gateway continues to
reject this starting position even when fed aligned goals on a simulated bus.

- Three actuator cases completed the hold, transfer, 8 mm target and
  return to the previously proposed separate park. The final 0.30 s of
  the transfer hold had 13 sampled positions per case with less than
  1e−9 degrees or percentage points of spread. The worst terminal
  six-sample tip error at transfer was 0.52 mm. With the stale command
  pending, all three stopped at 10 ms in simulation before any departure.
- A fixed upper wrist support intersects the moving bracket or servo in
  all nine combinations of path and mapping. This rejects that fixed design.
  Retraction at the transfer hold clears the modeled arm. The first
  distance routine, capped at 8 mm from tip center, established at least
  3.5 mm of clearance along withdrawal after a spatial sampling allowance.
  An independent triangle calculation enclosing the entire center segment
  found a minimum of 9.1187 mm after subtracting the tip radius and a
  numerical allowance. This number applies to the withdrawing tips at
  the pause only. It describes neither the folded seam nor the rest of the cell.
- The virtual tips have 4 mm radius and slide 80 mm parallel to the pitch
  axes, toward the tag side in the drawing. The 2 mm radius telescoping
  stem model had a conservative 1.5 mm lower bound to the arm during
  initial unloading. That bound cannot establish a 2 mm margin. One
  refitted tip had a 0.000021 mm numerical overlap near lift-off.
  Motion checks are sampled. No cable, band, actual mount, crossbar,
  contact-force, print-strength, electrical transient, person or power-loss
  model is included. The support is unbuilt. Do not use a timer to infer
  unloading or withdrawal.

## What happens at the next start

The [cycle test](../../runs/qualification/start-bounds-dec13/cycles.json)
takes the final command and actual position of each simulated path,
rounds both to the nearest encoder count and carries them forward separately.
The real gateway on its in-memory bus ran three consecutive warm starts
per case, with 40 loaded readings and 121 release readings per cycle.
All nine had four counts maximum initial error and no goal rewrites.
The fixture holds the released joint positions fixed. It assumes a
supported park and does not simulate how to seat or reset the support.
These are nine deterministic checks from three endpoints, with no
independent physical reread. Six additional runs rejected delayed
66-count elbow slips including three that recovered before the final read.

The [gateway](../../src/sim2claw/physical_gateway.py) now treats intermediate
position changes as evidence even if the final passive bank looks clean.
It applies the existing 100 ms freshness limit across the diagnostic
phase through dispatch, validates transaction timing, and checks individual
loaded positions and pending writes before the lock operation. No new
transactions or actuation modes were added. The [14 fault cases](../../tests/test_startup_intermediate.py)
all [failed before the change](../../runs/qualification/start-bounds-dec13/before.log).
Twelve faults were missed, and two stale replies only stopped at settle.
The bench fixture now charges 5 ms per bus operation instead of each clock
lookup and accepts passive disconnect. The [full targeted suite](../../runs/qualification/start-bounds-dec13/tests.log)
passed 431 tests and eight subtests.

## Physical qualification still needed

1. Under verified isolation and independent gravity restraint, have a
   qualified integrator identify the load path at this exact fold, inspect
   cable and band clearances and establish the as-built geometry. Check
   feasibility of positioning supports from outside without lifting the arm.
   Qualify loss of support, jammed withdrawal and loss of power throughout.
   Require independent contact, load and fully withdrawn indications and
   protected stopping behavior. Recheck stem, enclosure and complete cell
   clearance including tolerances. Verify seating at the return park.
2. Resolve first output separately. [FEETECH's STS table, §4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
   documents automatic torque engagement on a position command. The
   [December 3 record](../../runs/sync-button/instrumented-rest-sync-20261203T181308085816Z/receipt.json)
   sampled motors 1 and 2 on, and the [December 10 record](../../runs/agent-control/wrist-20261210T043345709291Z.json)
   sampled 2 and 3 on. The latter subsequently echoed all six requested
   goals. An echoed goal cannot establish uniform engagement. Apply the
   [guarded single and group fixture plan](2026-12-13-non-energizing-restart.md#qualification-plan)
   with synchronized electrical, bus and independent position measurements.
   A truly passive change of the committed goal requires a verified
   independent motor-output inhibit with live logic and feedback.
3. Reopen assembled trials only after both checks and a reviewed gateway
   identity. Require observed stationary engagement, load transfer and
   clearance before support withdrawal, confirmed retraction before
   continuing, and qualified release and fresh reread at the supported
   park. Validate across independent cycles under supervision. See
   [OSHA robot integration and acceptance guidance](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4).

## Reproduction

The [local evidence directory](../../runs/qualification/start-bounds-dec13/)
contains the source, [input hashes](../../runs/qualification/start-bounds-dec13/verified.json)
and [test invocation](../../runs/qualification/start-bounds-dec13/suite.txt).
From the checkout use separate 4 GiB training-ram runs of
`uv run --locked python -B` for `contact.py`, `record.py`, `envelope.py`,
`cycles.py`, `diagram.py` and `validate.py` in order. They use earlier local
inputs including the triangle library and fitted actuator model.
The agent and executor prechecks still report identity drift at local
400706e4 against origin/main a14ed59e. No serial port or camera was
opened during this follow-up. No hardware, power, gate threshold or deployment changed.
