# Picking a point in the SO-101 simulator

**Dec 12, 2026.** The right starting point for a simulation demo is recorded Ready
at 50% speed with feedforward. The [physical recovery hold](2026-12-12-release-recovery.md)
still applies. This benchmark used read-only Studio, simulated servos and
existing Dec 10 recordings. It sent no commands to hardware.

## One point through the stack

I selected **(−38.671, 526.047, 902.857) mm** in the workcell, 8 mm along
positive X from simulator Home. The browser entered the coordinates, clicked
Solve, held Sim Preview and released on the first “At target” indication.
[Before the fix](../../runs/qualification/point-target-dec12/before/point-x.png),
that happened 4.23 mm short along X. The 0.012 rad joint tolerance could
hide most of the requested travel. The [corrected preview](../../runs/qualification/point-target-dec12/point-x.png)
waited for the trajectory to finish and displayed (−38.7, 526.1, 902.9) mm.
The displayed error is 0.07 mm at 0.1 mm readout resolution. The 8 mm
diagonal, 8 mm vertical and 2 mm fine moves also finished within 0.1 mm.
The [unreachable target](../../runs/qualification/point-target-dec12/point-outside.png)
220 mm above Home was blocked, with a 72.95 mm solver residual.

The preview interpolates joint waypoints. A second test verified the original
plan and motion identities and passed that same plan through the move executor
with simulated actuators. On the X move the default controller finished
10.33 mm from the requested point. Turning on feedforward reduced that to
4.97 mm. Both missed. The identical plan check applies to the UI settings.
The feedforward and extended holds have separate compiled motion identities.

## Benchmark rule and results

Score distance to the original requested XYZ at each of the last six 20 Hz
samples. Require a stationary goal, complete execution and **every sample
within 3 mm** during this final 250 ms. The executor now checks that window
for XYZ moves and withholds its success indication until release verification.
A recorded-center lift previously reported success at 2.78 mm despite reaching
4.62 mm error during the window. Retesting the same commands rejected it.
The benchmark has no mechanism for authorizing a physical start.

Simulation passes out of four selected displacements at 50% speed are shown
below. Each case starts fresh. The second and third rows use the same relative
displacements from different starts, so they target different world points.

| Simulated start | Default | Feedforward | Feedforward with 1.5 s hold | Longer hold with added lag and deadband |
|---|---:|---:|---:|---:|
| UI Home | 0 | 0 | 2 | 1 |
| Recorded Ready | 2 | 4 | 4 | 4 |
| Recorded center | 1 | 3 | 4 | 4 |

Normal hold is 0.35 s. The longer hold and added 10 ms delay and 20%
deadband were offline sensitivity tests. No default hold, speed, compensation
or hardware permission changed. At Ready with standard hold and feedforward,
the peak hold errors were 1.59, 1.39, 1.65 and 1.04 mm for X, diagonal,
lift and fine respectively. The [raw benchmark](../../runs/qualification/point-target-dec12/final.json)
preserves command traces, predicted results, source digests and start coverage.

Home lies outside the fitted pose range. Even the closest training sample
differs by 65.4° on at least one arm joint versus 11.9° for Ready and
3.25° for the recorded center. These are distances to examples, not error
bounds. The simulated actuator and compensation share the same fitted model.
The test assumes zero release drift. The result at Home signals extrapolation
risk and cannot establish that the physical arm would miss by that amount.

## Historical check on the physical arm

Three earlier A/B recordings each visited three stationary joint targets,
once with baseline commands and once with compensation. I replayed each
806-step command stream from its first encoder sample, without correcting
later simulated states from measurements. The old logs lack separate dispatch
and read clocks. Replay assumes 20 Hz and a 3 ms command-to-read interval.

| Prior holds | Encoder-derived passes | Simulated passes | Worst simulation-to-encoder distance during scored holds |
|---|---:|---:|---:|
| Baseline | 3/9 | 3/9 | 1.85 mm |
| Compensated | 9/9 | 9/9 | 1.43 mm |

All 18 individual pass/fail labels agreed. The holds repeat three targets in
three recordings. They are correlated and were reviewed retrospectively.
Both positions use current gripper-frame forward kinematics. Legacy
`ee_err_mm` values differ and are preserved separately. There was no
independent 3D tracker or fresh physical test of any browser selection.

## Reproduction and next physical comparison

Use [read-only Studio](pendant-control.md) under the project RAM launcher.
In a clean evidence directory, run [the browser probe](../../tools/check_point_target.js)
with Playwright CLI run-code and save its JSON result as preview.json.
Stop the server and run the [offline benchmark](../../tools/benchmark_point_target.py)
from the checkout with a separate RAM claim. The tool expects the local
World Forge recordings and the repository test fixtures.

```sh
D=runs/qualification/point-target-dec12
~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B tools/benchmark_point_target.py "$D/preview.json"
```

After mechanical recovery and stationary release verification, independently
review the actual start pose, register a 3D tracker to the workcell and freeze
a fresh plan from that pose. Preserve the original point, command sequence,
speed, feedforward setting, timestamps and measured tool path. Record
start discrepancies or replanning separately. Compare the trajectory,
peak final-window error including tracker uncertainty, and release drift.
The first new pair will be a diagnostic. A reliability claim needs the
[separate qualification protocol](2026-12-12-pendant-qualification.md).
