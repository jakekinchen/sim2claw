# SO-101 chess precision study

This branch preserves the in-progress bench source as of December 14, 2026. It builds on the December 12 source snapshot `1459db97`. The checkpoint leaves the active checkout and the default branch unchanged. It does not approve hardware execution or establish physical repeatability.

## Start here

- [Fixed-jaw measurement plan](neon-astra-buWJQcu3/fixed-jaw-review/plan.md) and [pickup geometry](../../../src/sim2claw/bench_pickup_stage0a.py) cover row alignment, opening, crown clearance and descent uncertainty.
- [Placement scorer](../../../src/sim2claw/bench_placement_metrology.py) measures the settled base relative to the painted grid and separates bias from scatter. The [saved-run audit](neon-ready-to-run/precision_audit_dec14/audit_runs_11_13.py) and [independent contour check](neon-astra-buWJQcu3/placement-review/check.py) describe how to review the three prior pawn transfers.
- [Vision](../../../src/sim2claw/bench_vision_adapt.py) and [controller](../../../src/sim2claw/bench_closed_loop.py) retain a baseline and an opt-in adaptive controller.
- [Validation design](neon-ready-to-run/precision_campaign_dec14/build_staged_validation_matrix.py), [offline comparison](neon-ready-to-run/precision_campaign_dec14/offline_baseline_vs_candidate_eval.py) and [pickup supplement](neon-ready-to-run/precision_campaign_dec14/stage0a_fixed_jaw/build_stage0a_pickup_study.py) separate development cases from reserved routes.

## Evidence and limitations

The three physical pawn moves have different start and end squares. They cannot establish repeated-move variation. Seven simulated runs using a blocked serial interface passed, including rook, bishop and knight cases. The simulation uses an assumed error model. It does not establish multi-piece pickup on this board. The target of 0.67 mm describes within-condition radial RMS variation. Clearance requires a separate bound on inward error over a whole descent.

The placement scorer SHA-256 is `d22cf0b04244443936df3f997fb77ca56db85f35b39d65319b68d2ad56f7edc1`. The six reserved route definitions hash to `6c07bc745381860cc0d9e4faa592b4473a8a7419333d0749a180c6c44ef22bbc` using sorted compact JSON. The simulation uses a smaller destination set. Do not use its outcomes to tune the reserved physical trials.

### Simulated within-condition radial RMS in millimeters

The paired error model used 24 samples per destination and controller. These were simulation samples generated from assumptions informed by earlier pawns. The measurements below describe the model alone.

| Destination | Baseline | Adaptive | Adaptive with frozen bias |
|---|---:|---:|---:|
| E3 | 2.823 | 2.176 | 2.175 |
| C3 | 2.325 | 1.471 | 1.470 |
| F1 | 2.343 | 1.986 | 1.987 |
| A1 | 2.021 | 1.675 | 1.675 |

In this simulation the within-move correction accounts for nearly all of the reduction in scatter. A constant offset can change the mean place position while leaving the spread essentially unchanged. Repeated physical trials at the same start, destination and piece configuration are needed to estimate actual scatter.

## Source snapshot boundaries

This directory preserves the authored experiment scripts in their original relative layout. Some are historical, assume the local `runs/qualification/c2-pawn-dec13` layout, require local calibration or companion repositories, and write beside their source. Others include live entry points or run at import time. Read them as source records. Do not import or launch them as a suite. Keep the actual run tree, data, model files, camera recordings and receipts outside Git. Local bench inputs are necessary to reproduce those experiments. Source checks alone cannot validate them.

Before considering physical use, reconcile board height and sleeve geometry, verify piece and neighbor clearance and enforce all independent project gates. The staged driver currently checks only part of the manifest, enables a [route exception](../../../src/sim2claw/sync_route.py#L363) for jaw contact with modeled pawns without checking which pawn is the target and defines a scoring helper without invoking it on the live return path. A successful motion receipt alone is insufficient for a scored placement.
