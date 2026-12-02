# December SO-101 bench replay

The December profile reduces pooled arm-position RMS error from 0.492° to 0.185° on six reserved recordings. Absolute wrist registration still favors the earlier survey bundle. Use the new profile for offline, slow free-space motion in the sampled poses. The evidence leaves contact timing, grasp success and absolute millimetre placement open.

A subsequent archive audit measured about 42 mm per square from July RGB-D and retained the earlier Kinex wrist projector for board features. It supplies one measurement request for the current board. [Board scale and wrist registration](2026-12-02-bench-board-scale-and-wrist.md)

## Reproduce on Kelly's Mac

Run in the isolated checkout. The render needs the tracked profile and vendored meshes only. The regression additionally reads the hash-bound local survey and motion recordings.

```sh
uv run --offline --locked sim2claw render --camera bench_c922 \
  --width 640 --settle-steps 0 --output outputs/bench/december.png

uv run --offline --locked sim2claw bench-replay --check --export-development \
  --evidence-root /Users/kelly/Developer/sim2claw \
  --output-directory outputs/bench-dec01-v1

uv run --offline --locked python scripts/fit_so101_bench.py \
  --evidence-root /Users/kelly/Developer/sim2claw \
  --output outputs/bench/reproduced-profile.json
```

The other named cameras are `bench_wrist` and `bench_pi`. The output directory contains the full JSON receipt, an encoder/command/rollout graph, per-episode arrays, and four real-versus-sim image comparisons. The comparison's left column uses the real pixels with measured features as yellow crosses and projected features as cyan circles. The right column shows the rendered camera at the measured pose. The upper row is the C922 and the lower row is the wrist. The render applies radial distortion with overscan and hides the historical D405 housing from the display. This display correction leaves physics and all scoring projections identical.

## Source identities and bench identity

| Component | Evidence used | Uncertainty and scope |
| --- | --- | --- |
| Bench and fixtures | December 1 survey, white SO-101 follower, rubber finger pads, wrist Innomaker 312, C922, Pi, folding board with two front tags and alternating pawn rows, corner counter and backsplash. The single follower and these three views are modeled. | Home-wall clearances, tabletop footprint, tag patterns and pawn centres are approximations. A second Innomaker 833 appears in retained receipts but has no registered view in this profile. The keyboard, loose bench objects, detailed cabling and their contacts are outside the model. |
| Prior environments | The original Polycam scan, IMG_5349 splat, older 72/100 mm robotward fixtures, historical D405 and the dual-arm scene preserve earlier configurations. July home visual workcell, OR12 base survey and OR13 board/pawn metrology supply the starting scene. | The old table size and height set a display/world datum. December board-relative results do not establish a survey of the current counter or an absolute room pose. The July base and C922 pose estimates cannot establish the December mounts. |
| Dimensions | Owner's 393.7 ± 0.5 mm outer board, 24 ± 2 mm thickness, 40–41 mm squares and 34 ± 2 mm pawn height. These give a 324 mm playing surface and a 34.85 mm border. | Continued identity with the measured home board is assumed. The December survey used 44.45 mm pitch. Its fixed-camera translations and corner coordinates were rescaled to 40.5 mm. For scale sensitivity, rough outer-corner readings from the training home C922 still, (443,477), (1078,431), (857,147), (439,161), give 41.3–42.9 mm per square when intersected with the recorded grid homography and conditioned on a 393.7 mm outer side. Perspective, picking the upper rim and board identity remain material. |
| Follower and gravity | December survey binds adapter 5B3D044814 and follower calibration SHA-256 `746139d0b5e821f8e7342285bc6605e61955581642ab7fbe177cf9d68d2c66f9`. Saved complete six-motor register snapshots set the December travel endpoints. MuJoCo uses the existing CAD/link mass model with gravity at 9.81 m/s². | The July manifest references another calibration digest. November's hand-guided elbow wrap and later December register bounds show why July range limits cannot establish the present assembly. The nominal 907 g bare / 1,006 g loaded model still carries the earlier D405-based payload mass prior. The Innomaker assembly's mass, centre of mass and cable torque remain unmeasured. |
| Robot and sensor registration | Fourteen named development poses, retained wrist board corners and pad annotations, and an approximate three-landmark reading on each fixed camera's training home image. Link lengths come from the vendored SO-101. A level base, base XYZ/yaw correction, three encoder zeros, optical wrist pose/intrinsics and two pad locations were jointly fitted. | Fitted lift/elbow/wrist zeros are +5.16°, −2.29°, −1.21°. The base shifts −43.2, +69.1, −14.0 mm in board coordinates at +1.61° yaw relative to the home ruler/CAD reconstruction. Height reaches its fit bound, as do two moving-pad offsets. These are correlated effective parameters. The older unconstrained December fit reached ±30° joint bounds. |
| Fixed cameras | The recorded grid fit supplies C922 focal 981 px and Pi focal 590 px. Earlier grid tests reported 0.51 px RMS on nine reserved C922 intersections and 12.36 px on three Pi intersections, with a 21.10 px Pi maximum. | Pi focal reached the survey's lower bound. Unresolved Pi finger silhouettes support displacement only in those views. New wrist focal is 795.5 px at 1280 × 720, with radial coefficients −0.316 and +0.0674. These are effective calibrations for the retained framing. |
| Actuation | Five development files, 5,541 command/read pairs over 138.4 s. Estimate position stiffness, friction and effective delay using the slow-motion limit of a position spring under modeled gravity. Run the actual held-out rollout with MuJoCo position actuators, dry joint friction and a 5 ms physics step. | Fitted stiffness is 33.5–40.4 N·m/rad, close to the 40 prior on weakly observable axes. The earlier shadow analysis found about 0.22 N·m/degree on selected lifting holds under another model. Friction, gain, payload and damping trade off. Damping uses a critical-damping prior with nominal reflected inertia. The model applies recorded absolute targets, without command compensation. |
| Timing | The six held-out recordings give a median read interval of 24.75 ms, 5th–95th percentile 17.93–33.11 ms. Host command call completion to read completion is 1.89 ms median, 1.43–2.29 ms over the same percentiles. | Timestamped commands are held between writes. Simulated states are interpolated onto read times. Actual servo application and optical exposure times are unavailable. Fitted effective additional delays of 0–96 ms combine several mechanisms. |

The frozen evidence manifest lists input paths, hashes and partitions. Earlier geometry and gravity work is documented in the OR12/OR13 decisions, July timing candidate and local gravity shadow review at `fb374f4b`. No hardware entry point, motor settings or safety logic participates.

## Held-out results

Split and evaluator semantics were recorded at `438f505b`. The fitted profile and initial evaluator were committed at `5b490c14` before evaluation. The primary dynamic comparison covers 1,896 samples in six whole runs, totaling 47.28 s. Each uses identical command bytes, one measured initial position and zero initial velocity. The targets range up to three degrees around one bench posture. Wrist roll and jaw were stationary in all six primary tests. Visual static evaluation uses four reserved poses within the calibration campaign. Static and dynamic evidence have different independence units.

| RMS measure | Stock MuJoCo | July timing candidate | December profile |
| --- | ---: | ---: | ---: |
| Five arm joints, pooled degrees | 0.492 | 0.397 | **0.185** |
| Elbow alone, degrees | 0.935 | 0.718 | **0.375** |
| C922 pad displacement, px | 7.42 | 9.17 | **4.37** |
| Pi pad displacement, px | 7.67 | 9.40 | **4.09** |

The July comparison applies its 82.58 ms latency, half gain/damping and historical ranges. Both historical models use the existing December optical bundle for the image-displacement calculation. The new profile improves pooled angular error 62.4% versus stock and 53.4% versus the timing candidate. Omitting one whole held-out run at a time gives 0.181–0.188° for the new model and 54.6–64.5% improvement over stock. This range describes sensitivity to these six runs. It cannot measure uncertainty at a new load or pose.

| Whole-run arm RMSE, ° | Stock | July timing | December |
| --- | ---: | ---: | ---: |
| Pan | 0.336 | 0.151 | 0.188 |
| Lift | 0.364 | 0.202 | 0.179 |
| Elbow | 0.805 | 0.774 | 0.202 |
| Wrist flex | 0.393 | 0.248 | 0.171 |
| Approach | 0.454 | 0.323 | 0.182 |
| Depth | 0.442 | 0.335 | 0.186 |

The elbow probe remains a visual counterexample. Physical C922 pad displacement was (+0.3,+0.1) px. The simulated displacement was (−0.1,−7.0) px. Pixel-level movement improves on aggregate while the model still predicts movement on this almost stationary hold.

| Four reserved poses at measured encoder states | Earlier December bundle | New joint-and-camera fit |
| --- | ---: | ---: |
| Wrist grid corners, 42 points pooled | **9.39 px** | 16.73 px |
| C922 pad centres, 8 points pooled | **4.14 px** | 4.40 px |

The wrist image Jacobian, camera mount and arm placement still require independent constraints. The previous survey's triangulated held tip-centre errors were 1.49, 6.37, 10.49 and 14.55 mm against its 3 mm target. Those estimates share optics and image annotations with the calibration. An independent physical tip metric is missing. The new model has no 3 mm qualification.

A secondary one-reset replay across all 3,159 rows of physical-02 gives 0.544°, 0.442° and 0.290° for stock, July and December. The three reserved images were associated 2–11 ms from a host-stamped telemetry row. December wrist projection errors from predicted joints were 15.70, 26.79 and 11.59 px. Other poses from this same file contributed to geometry, and the earlier gravity analysis inspected it. This secondary result is a within-session diagnostic.

The full-run error checks include all six channels independently in their recorded units, every scored camera displacement, pose and feature count, plus input identity. The numeric tolerances are reproducibility tolerances of 0.005° or percentage points per axis and 0.1 px per visual score. The campaign agent profile and executor packet require a branch named main, so they report branch drift in this deliberately isolated checkout. The offline simulator, source-bound regression, and targeted tests run independently.

## Measurements that would improve this profile

Existing measurements or files Jake can supply, in priority order:

1. Outside top width and depth, thickness, and the full eight-square span along both axes of the current board, in millimetres. Name a1 and include the ruler endpoints. These resolve the 40.5/44.45 mm scale discrepancy.
2. Board-frame XYZ of three non-collinear follower-base mounting holes or repeatable base landmarks, plus the identities of those landmarks on the CAD. A vertical from the playing plane to the base plane and the distance between the two front holes constrain height and yaw separately.
3. Existing intrinsics/distortion files for the active 1280 × 720 Innomaker 312 and C922 modes and the Pi capture mode before rotation/resizing. Include crop, focus, camera identity and any known camera-to-tool transform. A saved independent gripper-centre location at a named board point would enable a metric check.
4. Mass and centre-of-mass location of the installed camera, bracket, fasteners and moving cable segment, in grams and millimetres from the wrist-roll axis, plus an existing record of the installed servo gains and supply voltage at the time of the runs.
5. Existing separately recorded runs with command/read timestamps, measured elbow and wrist response in both directions at several arm postures, and moving jaw/roll channels. A known synchronization event or exposure timestamp would separate camera latency from actuator lag. A measured jaw opening in millimetres at several recorded gripper percentages would constrain the load-side aperture.

The frozen poses and runs remain reserved. New calibration evidence and freshly separated validation runs would justify a successor model.

## Verification record

On the isolated arm64 checkout, Python 3.12.12 and MuJoCo 3.10.0 reproduced the fitted profile byte for byte (SHA-256 `6ce3a4521b5e671567e6537075026789fd18eeec47d5ce5d4b0b71a037b4a5d6`). Repeated runs produced the same full receipt (SHA-256 `7e245e6b0aa91f0e6b99dd59d4857e8f3b2e6d5e00fdf06222c8d480347541f0`). The existing render entry point worked for the original workcell and the December C922, wrist and Pi cameras. All 91 selected bench, home-workcell, legacy-workcell and home-metrology tests passed. The three historical metrology tests initially lacked their git-ignored inputs. Their pinned local input files were hash checked and staged in the isolated checkout before the passing run. An artificial 0.1° change to one elbow score triggered the regression check. All eleven NPZ exports loaded with six channels, increasing clocks and the intended partition.
