# Offline waypoint placement on the historical SO-101 scene

## Development protocol

Start from `8dad77b30f3556c88c3adb8698f9c9119b225228` and the pinned nominal rook/king cohort. Fix donor seeds 1301, 1311 and 1321 (the lowest in each nominal case). Use the other seven resets in each case for development. Compare the same-piece, same-goal donor against the other-goal donor wherever both exist. Only the king has two nominal destinations. Replay identical donor controls with sample hold and same-phase linear interpolation. Measure the achieved piece position at lift, lower, release and settle relative to both the donor and requested squares. Simulator object coordinates are scoring observations.

Test a post-lift goal translation only if the paired development controls implicate the donor destination. Preserve the pickup controls, jaw schedule and cadence. Advance to one evaluation on the original four resets only if translation preserves lift count and improves both mean final XY error and the full placement pass count in **each** nominal king direction. Freeze code before the single evaluation. Continue to use the original full evaluator and its 15 mm XY tolerance.

## Nominal evidence and candidate

The two king destinations differ by 44.45 mm in the registered historical board plane. Going from c6 to d6 adds (42.07, −14.35) mm in world XY. The evaluator and the demonstration loader both use this registration. The nearest-demonstration reference uses the destination to select a plan, then executes the donor's absolute joint targets. On a different requested square, the recorded transport and release still aim at the donor's square.

| Nominal king trials | Lift | Full placement | Mean XY error after lowering | Mean final XY error |
| --- | ---: | ---: | ---: | ---: |
| Same-goal donor, sample hold | 14/14 | 4/14 | 6.3 mm | 31.1 mm |
| Same-goal donor, same-phase interpolation | 14/14 | 12/14 | 7.1 mm | 12.3 mm |
| c6 donor → d6 request, interpolated | 7/7 | 0/7 | 45.0 mm | 49.9 mm |
| d6 donor → c6 request, interpolated | 7/7 | 0/7 | 44.1 mm | 51.3 mm |
| c6 donor → d6 request, translated | 7/7 | 7/7 | 3.3 mm | 9.8 mm |
| d6 donor → c6 request, translated | 7/7 | 4/7 | 11.5 mm | 15.4 mm |

Timing mattered at release and settle on the same-goal controls. On the cross-goal controls the piece was already one square away by the end of lowering. The interpolated baseline finished 15.0 and 14.6 mm from its donor square in the two directions. On the seven same-goal rook resets, interpolation lifted seven and placed three. Rook seed 1302 was already 305 mm from the goal at the end of transit. A single rook destination limits the development evidence for transferring a rook grasp.

The 24 training episodes have 13 distinct injected XY offsets and **one** bit-identical six-joint starting observation. The task instruction supplies the piece and target square. The reset offset is simulator metadata. At the 256 × 256 workcell camera resolution, the largest nominal object-origin displacement projects to 0.1765 pixel. The camera calculation describes geometric sensitivity. An image-based estimator would need independent validation. All candidate plans use the donor commands, static arm kinematics and the requested square.

The candidate translates the donor's post-lift pinch endpoints by the difference between the requested and donor square centers, solves reach in a scratch model and applies each joint correction along the recorded phase ramp. The gripper commands and pickup trajectory are byte-identical. The model rejects endpoints beyond the expert's 3 mm reach tolerance. Both nominal directions met the development advancement rule.

To reproduce the nominal diagnostics on Kelly's Mac Studio, run these commands from this worktree:

```sh
dataset=/Users/kelly/Developer/sim2claw/datasets/chess_pick_place_groot_v1
uv run --locked python scripts/diagnose_offline_waypoint_placement.py --training-dataset "$dataset"
uv run --locked python scripts/diagnose_offline_waypoint_placement.py --training-dataset "$dataset" --translate-goal
```

## Frozen evaluation

Candidate code was committed at `d679b7a6f006dedef28005e469d8d3ab668b29a3` before running the four-reset gate once. The comparison reuses the previous interpolated reference receipt, SHA-256 `88c83f884852a36a1f35bcc336010eed5995047b272d0177af665424e7a39d1a`. Each method used the same donor and the original full consequence evaluator. The evaluation read zero held-out demonstration rows.

| Held-out reset and requested goal | Reference XY error | Translated XY error | Translated full verdict |
| --- | ---: | ---: | --- |
| 9301, rook a8 → c6 | 50.60 mm | 47.02 mm | Failed XY, uprightness, final height and speed |
| 9302, rook a8 → c6 | 48.92 mm | 69.98 mm | Failed XY, uprightness and final height |
| 9311, king e8 → e6 | 46.01 mm | 4.81 mm | Passed all gates |
| 9312, king e8 → e6 | 56.01 mm | 5.54 mm | Passed all gates |

Full placement rose from 0/4 to 2/4 with 4/4 lifts for both methods. Mean final XY error fell from 50.39 to 31.84 mm overall, while the rook-only mean rose from 49.76 to 58.50 mm. Both translated rook trials ended tipped. Four previously benchmarked resets covering two goals support only this historical simulation comparison.

**Priority dataset gap.** Add nominal rook demonstrations across several destinations and independently varied starting poses. Pair each trajectory with a calibrated observation of the piece relative to the jaws before pickup, after lift, and through release. Include failed and tipped placements in the diagnostic set. Reserve new destinations and offsets before developing the next method. This would distinguish a poor initial grasp from transport or release slip using signals a controller could actually receive.

The exact evaluation command was

```sh
uv run --locked sim2claw offline-waypoint-reference --training-dataset "$dataset" --translate-goal
```

The local evaluation JSON is `runs/waypoint-placement/heldout-d679b7a.json`, SHA-256 `260bd82d2099eae12f57099f78571720b188263df598e9ee925bddbccc530eff`. The nominal baseline and translated reports have SHA-256 `2cae08f5a43eb1905f8f63901c021723d72e34f08550784ee923d3296684e2b0` and `fe6636f0a2428cb71f99c0f111e9f4f3bc1ce585d3f7060040b78a966e097f4b`. All 15 focused tests passed (offline waypoints, native spiking kernel and multisource dataset). The work used only the local CPU and the historical simulation scene.
