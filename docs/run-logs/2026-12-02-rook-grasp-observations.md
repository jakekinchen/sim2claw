# Rook grasp observations on the historical SO-101 simulation

**Three of 20 scripted development attempts placed the rook. All three used the same starting offset.** The frozen translated-waypoint reference placed zero on the same resets. The new corpus contains calibrated synthetic RGB-D, full-rate commands and jaw-relative pose labels through the attempted pickups and placements. Many attempts reached the evaluator's lift threshold and then entered transit with neither jaw touching the rook.

## Frozen design and provenance

Commit `98cd0af1e2c3a8b2c8194346103bdb0bc69f9a65` fixed the design before collection. Development crossed a8 → b6, a7, b7 and c7 with five world XY offsets in mm, (−2, −1.5), (−2, +1.5), (+2, −1.5), (+2, +1.5) and (0, +0.25), using seeds 31001–31020. The four destinations repeat the same five pickup geometries. This is a crossed diagnostic design with five distinct starts. Reserve seeds 32001–32008 cross a6 and b5 with four disjoint offsets. The collector has one development entry point. The reserved cases and the historical evaluation resets contributed zero rollouts to this study.

Collection ran on local compute at `65052033b68a4cdf0f70e59471caab19b608e283`, using the existing physics-ramp expert and full ten-gate evaluator, MuJoCo 3.10.0, and task digest `473915817b3a8474f796df53e199df92031d17fad152599a1d43ccecd3f15683`. It uses the historical sparse, registered board, black rook and protected king. The expert uses simulator state when solving its targets. The frozen translated-waypoint reference uses archived training donor seed 1301 and same-phase interpolation, with the opt-in post-lift translation from `d679b7a6`. The donor parquet SHA-256 is `5cbadd5538f8dab36c49563a8b8dc266b08b6e8f93a8c63ca667c6985cfc07d3`.

| Destination | Scripted full passes | Scripted final XY error at (+2, +1.5) mm | Translated donor full passes |
| --- | ---: | ---: | ---: |
| b6 | 1/5 | 14.56 mm | 0/5 |
| a7 | 1/5 | 3.56 mm | 0/5 |
| b7 | 1/5 | 6.37 mm | 0/5 |
| c7 | 0/5 | 9.43 mm | 0/5 |

## Where the failures occurred

- **At pickup.** Only (+2, +1.5) mm produced contact with both jaw bodies at the end of the scripted lift. The other four starts had zero jaw contacts at that instant in all 16 attempts. Twelve completed trials ended tipped, and their final continuous interval below the 0.95 uprightness threshold began in the lift phase. All 19 completed trials passed the peak-height gate. The twentieth preserved 2,220 commands through transit before the lower-target IK exceeded the 3 mm tolerance, with a 46.22 mm residual.
- **With the frozen reference.** Peak lift passed 16/20. At lift end eight resets had zero jaw contacts. Twelve still had both contacts. Of those twelve, four lost both by the end of lowering. The remaining eight were only 2.9–7.4 mm from the requested square at transit end, then 17.4–25.6 mm away by the end of lowering, beyond the 15 mm placement threshold. The rook shifted 11.1–13.3 mm relative to the jaw between lift end and lower end in these eight trials. These are phase-boundary measurements. They localize errors before release without identifying a single physical cause.
- **With the protected king.** At c7 the scripted expert from (+2, +1.5) mm reached the rook's target upright, but displaced the king by 269.94 mm against a 6 mm limit. The frozen reference from that start displaced the king by 51.69 mm. Scoring only rook XY would admit both as placements.

## What the images support

The five start positions span at most 0.714 pixel between projected rook origins in the 256 × 256 workcell view. The rook occupies 27–31 labeled pixels at reset. At least one rook pixel and one pixel from each jaw body are visible in all 1,763 captured frames. These visibility counts use simulator instance masks and do not imply the contact patches are visible.

A depth-only check back-projected the first frame, kept a half-square-radius neighborhood around the registered a8 center and points 3–85 mm above the board, then took median surface XY. It received no masks or simulator poses. Its mean absolute planar error (Euclidean distance) was 7.12 mm across the five starts. The square-center prior averaged 2.05 mm. The metric-depth check compared the rendered depth to independent MuJoCo rays whose first hit was the rook. Across the five starts, the median absolute depth difference was 0.033 mm and the maximum was 0.301 mm. This validates this synthetic camera calculation at the sampled pixels. Accurate relative-pose estimation from the current view remains an open gate.

**Next dataset priority.** Obtain successful retained grasps at multiple independent XY starts. In simulation, pair the frozen view with a closer calibrated view of the jaw pads and rook and validate an image-based measurement against the existing labels. Score retained contact at lift end and relative drift during lowering as diagnostics alongside every original consequence gate. Keep a6/b5 reserved for an independently frozen method.

## Reading and verifying the local dataset

The local dataset is `datasets/rook_grasp_observations_v1/`. Its manifest separates three demonstration seeds (31004, 31009, 31014) from the 17 diagnostic failures. It links a per-seed receipt with the registered goal, full verdict or abort reason, calibration, shape counts, and hashes. Generated data stays local. The recorded payload is approximately 294 MiB.

| File in each seed directory | Clock and contents |
| --- | --- |
| `commands.npz` | Requested six-joint targets in radians as float64, one per 5 ms physics step. Row index is the zero-based step. Joint order is in the manifest. |
| `observations.npz` | Step, simulator time in seconds and measured joint angles in radians, sampled immediately before the corresponding command at 20 Hz. A completed episode also has a terminal row without a command. |
| `camera.npz` | RGB uint8 and metric optical-axis depth float32 from the same forwarded pose, keyed by step. Captured every fifth observation, plus first/last samples of each phase and the completed terminal state. The registered camera is world-fixed. |
| `labels.npz` | Phase, world translations in metres, jaw and piece rotations, jaw-relative piece pose, uprightness, and separate fixed/moving jaw contact flags. Contacts use a nonpositive geometry distance. The jaw frame origin is the calibrated pinch and its axes are those of the fixed jaw body. These are simulator annotations. |
| `mask_labels.npz` | Integer instance labels synchronized by camera step. Values 0, 1, 2 and 3 denote other scene geometry, rook, fixed-jaw body and moving-jaw body. |

The 19 completed episodes and one partial attempt contain 71,190 requested commands, 7,138 state samples and 1,763 RGB-D frame pairs. The audit verified payload hashes, split identities, time and transform checks, exact replay of all sampled joint states and identical full verdicts for the 19 completed trajectories. A fresh instrumented run of seed 31004 reproduced all five NPZ files byte-for-byte. The audit uses geometric labels only for scoring. The local renderer reported limited depth precision on this host.

From the isolated worktree, these commands regenerate the dataset in a fresh directory, audit it, and run the frozen reference on the same development protocol.

```sh
uv run --locked python scripts/collect_rook_grasp_observations.py --output datasets/rook_grasp_observations_reproduction
uv run --locked python scripts/audit_rook_grasp_observations.py --dataset datasets/rook_grasp_observations_reproduction --output runs/rook-grasp-reproduction-audit.json
uv run --locked python scripts/diagnose_offline_waypoint_placement.py --training-dataset /Users/kelly/Developer/sim2claw/datasets/chess_pick_place_groot_v1 --rook-development > runs/rook-grasp-reference-reproduction.json
```

The recorded manifest SHA-256 is `31c3f352a921d6ef12ff4048e5303e9638f6138c1affb1e11421218916370682`. The audit receipt is `runs/rook-grasp-audit-v1.json` (`08cfa25b8bc510a1f861c13795b886f3620258b3f16577e40e38a6ded12d1f0d`). The paired reference is `runs/rook-grasp-frozen-reference-final-v1.json` (`6651d1f9b62b8c4d4e4edbd473a0d8680204c00e5b27fd0abac5635fca814464`). Source hashes in collection receipts identify the exact collector used, so an equivalent refactor can change the manifest digest while preserving payload bytes.

Two new regression tests passed, including native-observer trajectory parity. Twenty existing development and contract checks also passed. A separate existing sample-hold test failed its 3 mm lower-target IK tolerance with a 43.384 mm residual. Re-running the pre-change expert from `ca2bf076` reproduced that residual. One existing test that executes historical held-out episodes was excluded. The repository's autonomous-agent profile requires the main branch and reported branch drift on the isolated research branch. All evidence here concerns the historical simulator.
