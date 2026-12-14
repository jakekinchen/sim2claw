# What the twin predicts for an 8 mm drag

**December 12, 2026 · SO-101 · Offline only**

Use **50% speed with feedforward** for the next simulated demonstration from the recorded Get Ready pose. It passed all 65 required simulation cases. Physical reliability remains unknown. The 75% profile fails its simulation gate. Both profiles leave the hardware and UI defaults unchanged.

## What passed

The [specification](../../configs/evaluations/pendant_unloaded_xy_v1.json) defines an unloaded horizontal step in 24 directions, spaced every 15°. A pass requires the first admitted target within 1 mm of the original request, live intent, verified release and 3D tool error within 3 mm at **every** 20 Hz sample from 1.75 through 2.00 seconds. A stop or rejected target cannot count as a hit. This is a sampled tolerance. Motion between observations remains unmeasured.

| Speed | Compensation | Directions passing | Largest error during final hold |
|---|---|---:|---:|
| 75% · UI default | Off | 7/24 | 8.68 mm |
| 75% · original test | On | 23/24 | 3.34 mm |
| 25% · comparison | On | 24/24 | 1.25 mm |
| **50% · selected candidate** | **On** | **24/24** | **1.10 mm** |
| 100% · comparison | On | 16/24 | 4.53 mm |

At 75% with compensation, an endpoint check would pass all 24. At 135° the six errors were **2.88, 3.27, 3.34, 3.30, 2.99, 2.54 mm**. At peak the miss included 2.29 mm in Y and 2.26 mm vertically despite a horizontal request. Keep this direction as a regression case.

After the speed comparison, I froze a separate [50% design](../../runs/qualification/drag_v1/speed50/design.json) with its own identity and session order. It repeats the same 24 nominal cases and adds 24 cases with 10 ms more modeled delay and 20% greater deadband (worst 1.48 mm), eight reversals at one second (worst 2.56 mm), one stationary hold, four stale targets with heartbeats and four lost connections. All passed. The 24 uncompensated comparisons at 50% scored 7/24 and are outside the required set. The selection uses known simulation results. Repeating cases adds no independent statistical evidence.

The stop checks verify the braking goal, termination and fake gateway release. After input went stale but heartbeats continued, simulated movement from the last sample before braking reached 2.85 mm at 50% and 7.12 mm at 75%. These diagnostics cannot establish a physical stopping distance or safe clearance. The fixture ends at release.

[50% scorecard](../../runs/qualification/drag_v1/score50.json) · [75% scorecard](../../runs/qualification/drag_v1/score75.json) · [Same-command replay](../../runs/qualification/drag_v1/replay_timed.json)

## Where confidence ends

* **Same actuator commands.** On two held-out recordings, tool error derived from joint encoders was 2.27 and 3.37 mm at p95, peaking at 5.66 and 6.45 mm. Both clear the proposed 4 mm p95 and 7 mm peak regression budgets chosen after inspecting these traces. Shared geometry can hide absolute positioning errors. The closest recorded pose in the frozen split is still 11.88° away on its largest joint difference. See the [evidence review and classes](2026-12-12-motion-twin-validation.md).
* **Same requested gesture.** The executor closes the loop on simulated measurements. The fixture models the browser renewing the last admitted target every 100 ms with a fixed 3 ms command-to-read interval. It uses the fitted plant for both compensation and nominal response. No browser transport, jitter, live camera, payload, contact, move to Get Ready or other initial pose was tested. The 1.10 mm result describes simulated targeting error. Absolute simulation-to-hardware error for this gesture is still unknown.
* **Physical pass rate given a simulated pass.** Zero qualifying pairs. The proposed standard is a one-sided 95% lower confidence bound of at least 95% over the specified uniform mixture of 24 directions. With the fixed 59 independent trials, only 59/59 passes clear it (95.05% lower bound using the [exact binomial method](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm)). This applies to the mixture as a whole. It cannot support the same claim for each direction, arbitrary drags, contact or safety.

## What would change the decision

1. Independently review the controller, hardware identity, setup, starting equilibrium, timing and a calibrated external 3D tracker. Characterize uncertainty and session independence separately before enrolling any trials. Hardware operation requires its own approval and reviewed gateway.
2. Archive the design, binding digest and exact sources before observing outcomes. Use the 50% order drawn uniformly with replacement. Count one independently reset, representative session per scheduled trial. Never replace a miss or count frames as trials. Record all attempts, including missing evidence. Audit original files, calibration, session independence and enrollment externally. File hashes and distinct identifiers alone cannot prove them.
3. Supply an ordered JSON array to the [scorer](../../tools/score_pendant_qualification.py) via `--reviewed-pairs PATH`. The [fixture](../../tests/test_motion_qualification.py) illustrates the input shape. Each item binds its one-based index, direction, prediction digest, independent session, original pendant receipt and same-session tracker record. Require a start within 0.25° per arm joint and one percentage point of jaw travel. Check the original request, renewed targets, 20 updates at 10 Hz within 25 ms of schedule, and separate host command and read clocks.
4. Tracker samples are `[host_monotonic_seconds, x_m, y_m, z_m]` in the workcell frame. Bracket the final hold with gaps of at most 55 ms. Measured distance to the original goal **plus** a reviewed error bound for tracking, registration and time synchronization must stay within 3 mm. Also replay actual commands with `--pendant PATH` to distinguish servo prediction error from a controller miss.
5. Only after independent review of a successful fixed cohort, use the frozen suite on changes and short physical drift checks at representative and difficult directions. Reopen affected claims on a false pass, unexpected stop or material change to model, calibration, control, timing, load, tool, pose or workspace. Preserve misses as regression cases and use fresh observations after tuning.

## Verification

Both scorecards reproduced byte for byte. The 50% nominal results also matched the exploratory comparison in all 24 directions. The [82 qualification, replay and trace tests](../../runs/qualification/drag_v1/suite_final.log) and [21 controller and timing tests](../../runs/qualification/drag_v1/pendant_final.log) passed. A [separate combined run](../../runs/pendant-dec12/combined-cookie.log) had previously measured 138 ms p95 against 50 ms for departure from folded. That test passed on recheck. Timing under load remains open and folded starts are outside this claim.

The project agent preflight, executor context and evidence refresh rejected the external outputs symlink. I left it intact and used prebuilt context and the original evidence directly.

## Reproduce offline

From the repository root with the adjacent World Forge evidence available, use a fresh destination. Each simulation uses an injected test gateway. The scorer exits 2 for a blocked or pending decision. It never authorizes motion or automatically promotes a model.

```sh
mkdir -p runs/qualification
D=$(mktemp -d runs/qualification/drag.XXXXXX)
~/.local/bin/training-ram run --gib 2 -- uv run --locked python -B tools/audit_motion_prediction.py --bench > "$D/replay.json"
~/.local/bin/training-ram run --gib 3 -- uv run --locked python -B tools/freeze_pendant_predictions.py "$D/speed50" --speed 50
uv run --locked python -B tools/score_pendant_qualification.py "$D/speed50" "$D/replay.json" > "$D/score50.json"
```

Use `--speed 75` and a different destination for the primary comparison. A changed source, incomplete run, missing case or inconsistent prediction binding invalidates reuse. Run files stay local under ignored `runs/`.
