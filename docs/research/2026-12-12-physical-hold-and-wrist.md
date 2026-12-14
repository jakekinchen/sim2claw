# A first prospective test of small wrist movements

December 12, 2026. SO-101 follower only. Two supervised powered sessions using the [direct agent controller](../../README.md#direct-control-from-an-agent-script) through the physical gateway. The operator confirmed the cutoff position, clear workspace, unloaded arm and support on release. The browser pendant remained outside this test. Its hardware review is still open. All run links point to evidence kept locally.

## Result

The wrist only moved about half a degree for a one-degree request, then stayed there even when the goal returned. **The twin anticipated most of the residual.** Across 60 nominally paired readings, prediction error averaged 0.031°, with p95 of 0.108° and maximum of 0.183°. The other five encoder channels showed no change. These are within-run metrics from a single wrist trial.

![Requested, predicted and measured wrist roll](../../runs/qualification/drag_v1/direct-roll-01/wrist-trial.png)

| Relative to the measured start | Twin | Encoder |
|---|---:|---:|
| Maximum rotation | 0.421° | 0.440° |
| Final rotation | 0.351° | 0.440° |

The actual increase was five encoder counts. The original stored goal was one count below the measured wrist angle. The final command was six counts below the final observation, at the direct controller's startup limit. No correction or retry was attempted. Any later session needs fresh readback and review of the new starting position. Never reuse this plan as a movement instruction.

## How to read the evidence

1. **Before power.** [Inspection](../../runs/qualification/drag_v1/inspection-20261212T201100Z.json) showed all six torque bits off, matching calibration registers and no status faults. [Geometry check](../../runs/qualification/drag_v1/hold-preview.json) passed with folded departure exceptions disabled. The roughly 2 mm difference between the pose and stored goals is a kinematic separation assuming perfect tracking. It is not an actuator prediction. The [gateway test suite](../../runs/qualification/drag_v1/prehold-tests.log) passed 40 tests.
2. **Stationary engagement.** [Hardware receipt](../../runs/qualification/drag_v1/direct-hold-01/receipt.json) shows all axes engaged, no new motion target, 40 unchanged loaded readings and 40 all-off readings during release. A [retrospective replay](../../runs/qualification/drag_v1/direct-hold-01/comparison.json) using the retained goals also showed no encoder movement. This did not test dynamic stopping.
3. **Prospective motion.** The [frozen prediction](../../runs/qualification/drag_v1/roll-only-prediction.json) used a 1.055° smooth excursion from the stored goal over one second, a 0.4 s hold and a one-second return. No feedforward. The [physical receipt](../../runs/qualification/drag_v1/direct-roll-01/receipt.json) binds its digest. All 60 updates completed. The [comparison](../../runs/qualification/drag_v1/direct-roll-01/comparison.json) pairs each callback observation with the preceding command by index at nominal 20 Hz. The controller retained the last complete gateway sample and callback observations. Individual hardware write and sample timestamps for every tick are unavailable. The 0.5° exploratory limits for maximum prediction disagreement and final offset from the measured start both held. This does not mean the wrist reached its command.
4. **Independent observation.** The [wrist video check](../../runs/qualification/drag_v1/direct-roll-01/image-motion.json) tracked two background regions in the camera view. The median apparent rotation after release was about 0.56°, compared with [near zero in the stationary trial](../../runs/qualification/drag_v1/direct-hold-01/image-motion.json). Camera perspective, lens distortion and mount motion are unresolved. This supports persistent movement qualitatively. It cannot establish the true joint angle or 3D tool position.
5. **Shutdown.** Both sessions recorded all-off torque masks and a separate post-session passive read with six zeros. The application did not move the arm to Get Ready, run the 8 mm pendant trials or change the hardware review gate.

The actuator model was more informative than assuming the wrist reached each requested angle. The return discrepancy is consistent with small-command deadband or friction. One trial cannot identify the mechanism. Preserve this reversal for regression and collect synchronized command and read traces on future independently supervised trials. The [XY qualification](2026-12-12-pendant-qualification.md) still has zero eligible physical trials. Its reopening requires a reviewed controller, verified staging and independent 3D tracking.
