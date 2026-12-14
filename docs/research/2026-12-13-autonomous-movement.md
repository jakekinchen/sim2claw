# Autonomous motion from natural rest

**December 13, 2026 · Simulation only.** The operator identified the current
position as natural rest and confirmed it is supported. The stored goal still
differs, and the cause or alignment remains unresolved. This work sent no goal
or torque commands. The hardware gateway and physical authorization are unchanged.

## Startup and movement are separate

The [four passive reads](../../runs/qualification/autonomous-dec13/passive-1797144000305741000.json)
agree on all six positions and show six torque bits off. Elbow position 3051
versus goal 2979 gives a 72-count gap (6.33°). The strict model of the
wrist and upper arm places this configuration 0.91 mm inside the required
clearance margin. This is a modeled margin deficit, not a measurement of
physical penetration. Rest can be repeatable with a stale powered target.

The [startup comparison](../../runs/qualification/autonomous-dec13/candidate/design.json)
uses a fitted powered servo model for one second from the observed pose.
Following the retained target predicts about 3.89° elbow travel and 13.58 mm
tip displacement. A matched initial hold predicts no displacement. Neither
case models the electrical enable transient or the physical cause of settling.
The first is a risk estimate, the second an unverified initial condition.

Do not use a goal write as a passive reset. The local gateway treats that write
as potentially energizing, consistent with an [independent STS3215 bench
observation](https://github.com/iory/feetech-cli). The earlier
[release incident](2026-12-12-release-recovery.md) remains relevant.
A qualified on-site recovery needs to establish how the load is carried,
resolve the elbow and holder alignment, and provide a supported configuration
whose measured pose and retained targets already agree within the existing
six-count limit. Verify independent clearance, then supervised stationary
engagement and release before trying any autonomous route. Torque-off
telemetry does not establish supply isolation or support. See
[OSHA robotics safety guidance](https://www.osha.gov/enforcement/directives/std-01-12-002).

## What ran

Each simulated episode starts with a hypothetical matched hold at the measured
pose. The existing folded-departure route checks the approach to Ready. At
Ready the strict clearance check takes over. A fixed absolute point is
approached and the arm returns to Ready. One servo model, controller and
command governor retain history across all three phases. Only the current
phase is visible to command lookahead. The next phase starts only after
verification, with no intermediate torque release.

Each phase requires six samples spanning 250 ms, all within 3 mm of the
original point. Final arm errors must each be at most 1° and jaw error at most
two percentage points. The 50% simulation uses the existing speed governor,
limits and route checks. The candidate adds a bounded proportional correction
from measured arm error only during stationary holds and increases the hold
from 1.5 to 2.15 seconds. The changes are confined to the simulation module.
The longest simulated episode takes 19.75 s of the 20 s nominal limit. That
leaves little real-time margin, and no physical timing claim is made.

| Conditions | Initial 26 routes | Revised, same 26 | Revised, eight additional angles |
|---|---:|---:|---:|
| Nominal | 23 | 26 | 8 |
| 10 ms extra delay and 20% greater deadband | 11 | 26 | 8 |
| Same stress plus arm encoder quantization | — | 26 | 8 |

The original set covers 24 horizontal directions at 8 mm, a vertical lift
of 8 mm and a 2 mm X offset. The new angles begin at 7.5° and step by 45°.
The [scorecard](../../runs/qualification/autonomous-dec13/scorecard.html)
and [candidate results](../../runs/qualification/autonomous-dec13/candidate/summary.json)
show 102 completed simulated episodes and 39,357 updates. Worst scored hold
error was 2.85 mm. The controller and simulated plant use the same fitted
model. The grid was used for development and is not a probability estimate.
No episode includes support, passive release physics, independent 3D
measurement or a physical trial. A successful return to Ready does not make
Ready a safe place to release torque.

An extra [absolute XYZ request](../../runs/qualification/autonomous-dec13/one.json)
passed the three simulated cases. An [unreachable request](../../runs/qualification/autonomous-dec13/negative.json)
was rejected before movement. The [tests](../../runs/qualification/autonomous-dec13/tests.log)
also cover stale feedback, missing observations and termination before the
next target on a failed hold.

## Reproduction

From the owning checkout, use the archived read-only snapshot below.
All paths are offline. The arbitrary point command accepts workcell
millimeters and exits 2 if the requested episode fails. The grid requires a
new output directory. Baseline, candidate, and single-point runs each use a
separate RAM claim.

```sh
D=runs/qualification/autonomous-dec13
P="$D/passive-1797144000305741000.json"
~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B tools/rehearse_point.py "$P" --xyz-mm -67.353 739.907 1153.657
~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B tools/benchmark_autonomous.py "$P" "$D/baseline-repeat"
~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B tools/benchmark_autonomous.py "$P" "$D/candidate-repeat" --candidate
```

Project preflight and executor context still report repository identity drift
between local HEAD and origin/main. No merge, production deployment or
hardware promotion was attempted.
