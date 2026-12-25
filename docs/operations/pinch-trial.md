# Which way is the pawn?

This experiment measures alignment at a stationary, open, noncontact observation pose. It has no connection to the live correction path. Execute live captures within an active physical-test authorization window covering this bench scope (see `AGENTS.md` and `docs/operations/operating-contract.md` — supervision is assumed throughout the specified duration without repeated supervision prompts, while pose, lighting, recovery, E-STOP, and safe shutdown safeguards remain intact). No automated test may use the real controller or a camera.

## Measure the two points independently

Use the extrapolated interior checker grid. Origin is the crossing at the field center, +X toward H, +Y toward rank 8 and +Z up from the playing surface. Pitch is 41.375 × 41.0 mm. F1 is (+62.0625, −143.5) mm. Using the midpoint of the shortened first row moves the origin by 1.42 mm in rank.

**Check the marker family before printing.** The Gyroid external transfer kit uses AprilTag 36h11. The pinch scorer decodes OpenCV `DICT_4X4_50` only. Even with matching ID numbers, the existing kit cannot serve as the pinch targets. Leave existing workcell tags in place.

* Survey at least two noncoplanar ArUco 4×4/50 tags per body in millimeters. Use unique IDs, matte print, known lens intrinsics for the exact 1280×720 stream and generous image margins. Place board tags on a rigid stepped jig registered to the grid. Survey the black square corners in decoded marker order (top left clockwise in the original printed orientation). Do not infer scale from print settings.
* Attach the jaw witness rigidly to the fixed finger carrier. Off the workcell, measure both pad centers against a symmetric gauge at the actual pickup opening corresponding to the nominal closed reference (14.5 model percent, about 5.94 command percent). The midpoint at the contact section is the jaw frame origin. Measure witness corners relative to that origin with a height gauge or calibrated metrology stage. Repeat removal, seating and closure to bound play, flex and offset. Preserve the finger mounting. This predicts an unloaded pinch with the jaws open. It cannot measure a loaded grasp.
* Seat a real upright pawn in an independently surveyed locating nest with visible external tags. Make the pawn base center on the board the nest frame origin. Bound clearance and tilt. A hidden or loose base invalidates the reading. Keep both fixtures outside the wrist detection region and verify that neither changes pose or occludes the head. No pickup with the fixture present.
* Prefer two fixed views with a large intersection angle. Verify line of sight separately, especially on the side camera. Use surveyed boards in both views, with separate tags per face if needed. Both views use the same local coordinates per body. Each side layout and the overhead board need two noncoplanar tags. Aim for two visible tags per moving body overhead as well, including an angled face. The solver accepts one. Spread the markers around the measured points where practical. A long distance from a marker cluster to the contact point amplifies orientation errors. The program fits both projections jointly. It never feeds the overhead pawn recognition result back into the reference. Shared optical errors can still correlate these comparisons.
* For every square and light regime make independent gauge images with known jaw and pawn XYZ, including at least three noncollinear relative positions spanning both axes at working height. Cover the expected displacements. Use an independently measured fixture or stage with the same witness geometry. Use distinct images for validation and trials. Include calibration, marker localization, timing, flex and repeatability in conservative 3D bounds for each body. The scorer rejects a gauge error plus gauge uncertainty above either bound. These checks can falsify a budget. They cannot prove a bound everywhere. If the summed bounds swamp the 1.5 mm decision, improve the optics or use a metrology fixture.

## Freeze the plan before recording

Copy [the example](pinch-trial.example.json) into a fresh evidence folder as plan.json. Replace all empty survey fields and illustrative settings. Put the gauge images under that folder. Keep the survey notes, intrinsic calibration, physical gauge references and sequence of approach receipts there. Each marker map uses string IDs as keys and four XYZ arrays per marker as values. K is a 3×3 camera matrix and dist is [k1,k2,p1,p2,k3] for raw pixels. The stereo section contains the overhead view. Omit that section only for separately validated side-only measurements. Each check needs an image and sha256 plus overhead and overhead_sha256 in stereo. Bright and dim refer to the conditions used for gauge validation.

Choose the view skew limit from measured stream timing and the stationarity budget. Verify all three physical IDs in the controller inventory and check which view each stream actually shows. When JPEG headers omit the physical UID, the recorder relies on status and restart counters. The optional optics and optics_sha256 top-level fields select a frozen copy of the Gyroid overhead optics JSON for simultaneous comparison against the existing refined pawn detector. Include these for the F1 discrepancy. Without them, only FK minus independently measured pawn and wrist are scored.

Keep the whole triplet together. Expand the example before capture with repeated independent approaches on both sides of zero and the 1.5 mm threshold on each axis, including obstructed trials. Use the first F1 direction for development. Reserve the reverse approach, all D2 and a later session. Record actual approach signs from separate motion receipts. The plan labels are operator annotations. No geometry is learned by the scorer.

## Supervised recording

From sim2claw with the sibling Gyroid checkout available, use a separate RAM claim per run. Set plan to the absolute path. The following recording command is for the future bench operator only.

```sh
export PYTHONPATH="$PWD:$PWD/src:$PWD/../Gyroid/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
~/.local/bin/training-ram run --gib 4 -- .venv/bin/python -B -m tools.pinch_capture "$plan" f1-a --interval 8
```

Start with all shared streams already running, the controller at rest and light stable. The recorder calls the existing status, history and JPEG GET endpoints. Status can read the arm and the controller can start a dropped stream on a JPEG request. Never run it during another session. It changes no lights or motor settings. Each burst has five sets of three JPEGs. After “Recorded bright1” the operator sets the dim condition, then restores bright after “Recorded dim”. Allow settling before the next scheduled start. Maintain the same pose throughout and restore the original lighting afterward. The recorder preserves history while changing lighting, refuses to overwrite a take and saves incomplete captures. Give each repeat a new planned ID.

## Offline analysis

```sh
~/.local/bin/training-ram run --gib 4 -- .venv/bin/python -B -m tools.pinch_score "$plan" > "$report"
```

Use a fresh report path. The scorer makes no controller requests. It reselects two-sided encoder brackets on both clocks from stored history for all three views and uses the nearest wrist bracket endpoint for FK. The optical shutter lag remains unverified. It checks all samples for motion and clock discontinuity, detects gaps above the survey bracket limit, and checks side-view motion in 3D. Motion between samples cannot be excluded. Five distinct wrist frames must measure P90 ≥90, 57–67 and ≥90 respectively. Bright repeat disagreement beyond summed provisional wrist uncertainty rejects the triplet.

Read coverage before accuracy. The main denominator includes missing and rejected triplets. Phase statistics on accepted pairs give signed file/rank and radial errors, reference ambiguity and direction. A negative residual implies a positive correction. Direction uses the sign of the dot product with a margin for reference uncertainty. No correction is sent. Compare the two bright errors with the dim error per trial. Check both availability and signed errors by square, approach and later session. Matched approaches compare jaw displacement at similar encoder values and pawn locations. This comparison can include approach-dependent compliance. Neither repeated frames nor multiple labels on one held-out trial are independent trials. A successful replay or a small synthetic delta cannot establish physical equality.

## Interpreting the first triplet

* Verify the wrist P90s and count light-valid, available and paired trials separately. The shadow estimator's uncertainty is a repeatability check only. The survey contributes a separate worst-case radius equal to the sum of the jaw and pawn bounds. An interval that straddles 1.5 mm leaves the decision unresolved. A full correction based on an estimate would leave an error equal in magnitude to its reported radial error under ideal motion.
* Compare `fk_jaw_error_mm` with the jaw bound and `overhead_pawn_error_mm` with the pawn bound. Their difference is the signed error of FK minus overhead. A persistent FK error across approaches points to the board or arm model, finger geometry or joint zeros. A change with approach at matched encoders points to mechanical play or compliance. A stable jaw and pawn with a wrist-only shift under changed light points to perception. Repeat at E2 and at a second surveyed height in a separate plan to check transfer of the wrist center and height slope.
* Before collecting held-out data, specify the maximum acceptable dim loss and required coverage for the application. For each paired dim minus mean bright radial error, conservatively allow twice the summed reference bound unless correlated errors have been measured. Compare this range, decision errors and direction errors on fresh approaches. A small median alone cannot establish equivalence.

For offline regression testing from the same checkout and environment, the two suites below use synthetic geometry and mocked transport. The trial suite requires the Gyroid source on PYTHONPATH.

```sh
~/.local/bin/training-ram run --gib 4 -- .venv/bin/python -B -m pytest -p no:cacheprovider -v tests/test_pinch_stereo.py tests/test_pinch_trial.py
```

### Reading the rates

Start with `by_axis.square.D2` for the held-out site. Each rate gives count, total and fraction. A zero denominator produces null. `unpaired` includes all planned triplets that did not complete, including missing evidence. Phase `wrist_rejected` counts unavailable estimates among light-valid bursts, including bursts in rejected triplets. Read counts of missing and light-invalid captures alongside it.

Accuracy uses only complete, stationary matched triplets. Each phase contributes one estimate per method and triplet when available. `wrong_direction` counts opposite vectors among directions resolved against the independent bound. `wrong_correction_direction` restricts that comparison to estimates and references both outside the 1.5 mm band. `wrong_decision` includes false corrections and missed corrections among resolved reference decisions. Direction flips between lights alone cannot identify which estimate is wrong. The dim minus mean bright interval includes twice the combined reference bound in each direction. It does not include sampling uncertainty. Keep development data, held-out D2 and later sessions separate.
