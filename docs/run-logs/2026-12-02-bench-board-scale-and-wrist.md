# Board pitch and wrist registration on the December bench

The best archival estimate is **about 42 mm per square**. Three July RGB-D frames measure the same three adjacent squares. The December C922 sees compatible geometry if the July outside width still applies. The frozen December replay retains its 40.5 mm scene so it can reproduce its original results. The preferred wrist observation now uses the December Kinex bundle and addresses points by square, independently of either metric convention.

## Where the scale comes from

| Evidence | Result | Scope |
| --- | --- | --- |
| July 25 stationary D405, frames 60 and 61 | Three-square mean pitch 42.045 and 41.977 mm | Same camera pose, different depth samples |
| July 25 D405 elbow-90 hold, frame 430 | Three-square mean pitch 42.002 mm | A second viewpoint of the same seams |
| December 1 native C922 home image | Outside edges span 9.410, 9.365, 9.432 and 9.369 squares, clockwise from the near edge | Dimensionless measurement from 26 grid corners, 0.59 px RMS |
| December spans conditioned on July's 393.7 mm outer side | 41.84, 42.04, 41.74 and 42.02 mm per square | The outside width and the assumption that it applies to both axes are material |
| July 30 owner-reported single-square range | 40–41 mm, midpoint 40.5 mm | Direct manual reading. The same record gives a rough 30 ± 5 mm border. |
| December Kinex calibration | 44.45 mm assigned to each grid interval | The fixed-camera and wrist fitting scripts multiply observed square indices by this constant before estimating a camera pose. |

The July D405 measurements use the paired native 848 × 480 RGB and metric depth CSVs. The audit maps depth to color using the recorded device intrinsics and internal transform, fits the visible tile surface and measures perpendicular distances between four adjacent dark/light seams. Across all frames the individual widths are 41.77–42.32 mm. The depth residual at the 95th percentile is 0.48–0.71 mm. Repetition tests viewpoint and sampling sensitivity. The factory calibration shares a systematic error across these frames, and this strip measures one board axis. The two original read-only recording databases have identical device-info, camera-info, depth-unit and internal-transform payloads. The D405 supplied July scale only. The December wrist camera was an Innomaker.

The December C922 measurement starts from the earlier Kinex grid to identify intersections, then redetects corners in the December home JPEG and fits a homography in square units. The archived home ruler gave 393.7 ± 0.5 mm for one outside side and 387.5 ± 5 mm for the rough orthogonal cross-check. Applying the latter central value instead gives 41.08–41.38 mm across the four edges. Shifting each annotated rim corner by ±4 px in both image axes and varying the primary ruler reading by ±0.5 mm gives a combined edge envelope of 40.58–43.44 mm. That sensitivity excludes lens-model error, weak visibility at the far-left rim and uncertainty in board identity. The July workspace photo and December home image show a similar folding wood board, near-edge clasps and the same corner-counter setting. The December near-rim fiducials differ, and the archive does not establish continuous board identity.

The July OR12 receipt carried forward a 355.6 mm playing width from earlier work. The earlier IMG_5349 study checked that width against an 80 mm nominal print in an older setup. Its printed black edge was unmeasured. IMG_5431 records a later 20 mm full tag and leaves the black boundary unspecified. A December ruler image or a measured black tag edge tied to that board could not be located. The 44.45 mm Kinex convention remains necessary to reproduce its coupled camera parameters. Changing only that constant would invalidate the optical projection.

## Wrist comparison at observed encoder states

Both candidates used the original fourteen development poses. The four reserved poses remained outside both fits. The native check starts each board intersection at the archived label, redistorted into native pixels, then refines it in a 5 × 5 half-window on the original 1280 × 720 JPEG. Every stored corner is scored. The largest label shift is 1.05 px. The extraction uses only archived pixel labels and image intensity. Re-reading these same frames checks sensitivity to image processing within the original recording session.

| Reserved pose | Points | Kinex RMS, native px | Coupled December fit RMS, native px |
| --- | ---: | ---: | ---: |
| held_a | 8 | 3.29 | 5.54 |
| held_b | 13 | 12.07 | 20.07 |
| repeat | 11 | 3.87 | 5.47 |
| unloaded_probe_middle | 10 | 12.60 | 24.47 |
| Pooled by point | 42 | **9.43** | **16.76** |
| Equal weight per pose | 4 poses | 9.08 | 16.30 |

On the original annotations, the respective pooled errors are 9.39 and 16.73 px. The retained projector uses the prior's FK, encoder corrections, optical transform, focal length of 828.79 px and radial coefficients together. The archived single-view Kinex stereo check had fitted 875.58 px on its own frame. Capture receipts identify the 312 device, native size and orientation. The JPEG EXIF stores pixel dimensions and color metadata. Neither source supplies a factory lens matrix or measured tool transform for this mode.

The retained bundle reaches two encoder-zero fit bounds of ±30°. A planar projection is unchanged by scaling its board coordinates and camera translation together. Multiple known metric robot baselines can constrain scale in principle, but the archived fit adjusts base and joint zeros as well as the wrist mount. Kinex's held gripper-center comparisons reported 1.49–14.55 mm using image-derived triangulation. Absolute camera-to-tool geometry and millimetre placement remain unresolved. The grid projector is supported for planar wrist features in the sampled poses. The December physical-scene renderer still displays the coupled geometry.

The separate, already completed open-loop joint replay scored 0.492° stock and 0.185° with the December actuator profile across six reserved runs. Its original receipt SHA-256 is `7e245e6b0aa91f0e6b99dd59d4857e8f3b2e6d5e00fdf06222c8d480347541f0`. The camera audit reads observed static joints, without replaying actions or fitting servo response. Compensation is off.

## Reproduce

The audit protocol and both frozen cameras were committed at `a7fdde0` before the native-label comparison. Run in the isolated checkout.

```sh
.venv/bin/sim2claw bench-registration --check \
  --evidence-root /Users/kelly/Developer/sim2claw \
  --output-directory outputs/bench-registration-v1

.venv/bin/sim2claw bench-wrist-grid \
  --observed -23.516 -74.066 97.407 -19.780 -91.209 14.858 \
  --grid 1 1 --grid 1.5 0.5
```

The first command writes the receipt, three marked RGB-D frames, the December rim overlay and four overlaid native wrist images. Wrist overlays mark the observed corners with yellow crosses, the retained prediction with cyan circles and the coupled fit with magenta circles. The contract binds the native inputs and Kinex calibration sources by SHA-256. Regression checks cover each reserved pose and each measured edge. The second command uses the tracked grid projector and reports native pixels and visibility, so it needs no private archive. Its B1 centre gives (92.17, 474.72) px for these example readings.

The offline CLI passed its per-pose and per-edge regression. Six focused tests passed, including the archived run, a synthetic metric-depth test and an intentionally perturbed wrist score. The generated receipt SHA-256 is `75c9135f0cb5f20765aa361587d289848de9708a82f8e6086505678cb0e4cf85`.

## December 1 user-reported playing span

Jake reported **33 cm long** in response to the request for the span along
rank 1, from the outer playing edge of a1 to the outer playing edge of h1,
excluding both wooden borders. Record the report as a nominal **330 mm**.
The ruler endpoints and rounding to the nearest millimetre are unverified.
There is no measurement for the perpendicular axis.

If the report covers all eight playing squares, it implies a nominal
**41.25 mm pitch along rank 1** (330 ÷ 8). This is the user-measurement
candidate for a separate offline calibration pass. The approximately 42 mm
result above is the archival depth estimate, 44.45 mm is the original Kinex
fit input, and 40.5 mm is the frozen December replay pitch.

Confirm the endpoints and measurement precision before using 330 mm as a
metric fit constraint. A two-axis metric fit also needs an independent
perpendicular span.
