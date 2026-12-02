# SO-101 bench replay v1

This interface is for offline Sim2Claw and NEAR exchange. The baseline is origin/main a14ed59e. The retained bench session is December 1, 2026. No command destination is part of this interface.

| Field | Meaning |
| --- | --- |
| joint_order | shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper |
| action | Exact logged follower_command_degrees, first five in degrees, gripper in percent of calibrated travel |
| observation | follower_actual_position_degrees in the same order and units |
| command_s, read_s | Same-host monotonic call completion and position-read completion in seconds, relative to the first command completion of the run |
| board_xyz_m | Right-handed, origin on playing surface at outer corner of a1, +x toward h1, +y toward a8, +z above board |
| camera_uv_px | Image origin upper left, +u right, +v down. C922 and Innomaker 312 at 1280 × 720. Pi at 864 × 1536 after clockwise rotation and resizing. |
| model joints | MuJoCo radians, with an explicit encoder-to-model map and inverse. Keep the sixth channel distinct from angular telemetry. |

Read time is a host proxy. Servo acknowledgment, exposure and device-synchronized time are unknown. Hold commands piecewise-constant. Initialize each rollout once from its first observed position with zero velocity. Do not feed later measured positions back. FK evaluated on observations is scored separately from the command-driven dynamic rollout.

## Frozen partitions and evaluation

- Use the December survey's 14 named training poses for geometric fitting. Retain its four reserved poses (held_a, held_b, repeat, unloaded_probe_middle). Fit only to annotated board corners and training pad pixels. Evaluate native wrist corner and C922 pad reprojection by pose. Report visibility failures.
- Use physical-01, physical-04 and the three jaw correspondence/bracket runs for actuator development. Allow the earlier July timing prior and the earlier gravity analysis as literature within the project. Exclude the whole physical-02 trace from new actuator fitting. The previous gravity analysis used physical-02, so exclude that run from the primary held-out dynamic result.
- Primary held-out dynamic tests are the five individual b1-vision pan/lift/elbow/wrist/approach runs plus b1-vision-depth-test. Compare stock MuJoCo, the historical timing candidate and the frozen new model. Report body RMS degrees, per-axis RMS in native units, run breakdown and image-space C922/Pi hold-minus-baseline pad movement. Camera evidence is associated by retained host observation windows. The board-relative crown cancels for this displacement metric.
- Geometry and actuator candidates freeze before evaluating holdouts. Pixel, angle and metric evidence stay separate. Missing observations have no score. The regression compares deterministic results to the frozen model's output and retains negative results.

## Method handoff

The parallel method branch's SimTrajectory at eaec64b3 uses six absolute joint targets and positions in radians. Its historical 20 Hz timestamps and world-space goal belong to its original scene. The bench export uses the same joint order and radian field names. One NPZ file contains one complete run. Read with numpy.load and allow_pickle=False.

| NPZ field | Units or convention |
| --- | --- |
| schema, partition | sim2claw.bench_trajectory.v1 and development or held_out |
| joint_names | Left-prefixed MuJoCo joint names in the order above |
| joint_target_rad, joint_position_rad | N × 6 absolute calibrated model angles on command_s and read_s, respectively |
| action_native, observation_native | Original native-degree/percentage values |
| predicted_joint_position_rad | December open-loop result on read_s, exported for evaluation runs |
| board_to_world_m | 4 × 4 rigid transform. Multiply a board point in homogeneous metres to obtain its simulation-world position. |
| source_sha256, profile_sha256 | Identities of original telemetry bytes and the fitted scene/encoder model |

The five development exports are available under development/ with --export-development. Keep the six held_out files out of method fitting. No task-goal position was observed in these no-contact traces. No synthetic goal, fixed 20 Hz clock, or measured action-ack time is supplied. See the December bench replay run log for exact reproduction and scores.

## Wrist grid projection v1

For December planar wrist observations, use `sim2claw bench-wrist-grid` or `WristGrid.retained().project_grid(observation_native, file_rank)`. Supply the same five observed angles in degrees and jaw percentage as the native replay interface. Grid coordinates count squares from the a1 outside playing corner towards h1 and a8. The centre of b1 is (1.5, 0.5). Image coordinates are native 1280 × 720 pixels, increasing right and down on Innomaker 312. This projection accepts a measured or explicitly labeled simulated pose without a timestamp. The caller supplies the corresponding observation time for a sequence. Use `bench-registration --check` for the four-pose static comparison. The projector, its unit convention and its retained FK are bound together. Its physical metric mount remains unresolved. [Archival calibration and held-out errors](../run-logs/2026-12-02-bench-board-scale-and-wrist.md)
