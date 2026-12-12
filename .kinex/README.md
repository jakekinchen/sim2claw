# SO-101 chess skills for Kinex

Start Kinex 1.1.4 from the Sim2Claw repository root with `~/.local/bin/kinex`. In a session with a model connected, try this prompt:

> Load chess-move-pawn and run the offline c8-to-a6 benchmark. Use chess-verify-placement to explain the two results.

| Skill | Use |
| --- | --- |
| [Observe the board](skills/chess-observe-board/SKILL.md) | Identify the piece, square, camera coverage, and clear corridor. |
| [Move one pawn](skills/chess-move-pawn/SKILL.md) | Rehearse an empty-square transfer and check prerequisites for physical execution. |
| [Verify placement](skills/chess-verify-placement/SKILL.md) | Check the endpoint before advancing the game state. |
| [Recover a move](skills/chess-recover-move/SKILL.md) | Preserve the last verified state and reassess after a failed or uncertain move. |

The [benchmark tool](tools/chess_pawn_simulation.js) runs the locked Sim2Claw source evaluator against two existing local MuJoCo episodes. It requires `uv` and the two source directories under `runs/geometric-pawn-sequence/`. Missing local episode payloads block the benchmark. New receipts go under `runs/kinex-chess-*`. This is a manipulation benchmark for one square pair. The canonical and alternate cases respectively test acceptance and rejection.

Kinex provides skill discovery and tool invocation. Sim2Claw supplies the scene, episode validation, and consequence evaluator. The physical route remains the Sim2Claw gateway. Kinex's bundled ROS 2 workspace specifies Linux x86-64, and there is no Kinex device profile for this workcell. [Kinex setup and skill documentation](https://kinex-agent.org/docs/).

## December 1, 2026 verification

The installed Kinex runtime discovered and loaded all four project skills through its `skill` tool and ran `chess_pawn_simulation`. Both cases reproduced exact sample-hold replay. The canonical trajectory lifted the pawn 100.6 mm and released it upright 10.0 mm from the goal without touching another piece. The alternate wrist trajectory contacted another piece and finished 182.1 mm from the goal. Its strict verdict was a failure. These results measure replay and verdict handling on a fixed maneuver. Online planning and recovery remain untested.

Independent read-only gateway inspection found six responsive servos on each arm with torque off, zero register writes, and both ports closed. All six EEPROM calibration entries per arm matched the saved files. The connected leader uses port suffix `0406411`, and the follower uses `0448141`. Sim2Claw now assigns those adapters to the matching roles, verified through `sim2claw teleop-preflight`.

For physical observation, `chess_capture_cameras` captures the Logitech board view, InnoMaker 833 side view, InnoMaker 312 wrist view, and a close board-level view from the `imx708_wide` camera on `vexy.local`. The Mac cameras are bound by USB identity. The Pi is reached through SSH with its existing trusted host key. A Pi outage leaves the Mac images available and records the error. The tool returns JPEGs and writes a receipt under `runs/kinex-uvc-*`. The stills are taken sequentially and provide visual evidence for a stationary workcell.

The local B1–B2 patch is visible in the Logitech image, with a brown pawn on B1 and B2 clear. In the checked pose the wrist view points upward. The historical B1–B2 recording includes shoulder and elbow commands beyond the current calibration limits. The existing offline packet compiler also rejected the retained simulator-transfer candidate because its physical transform lacks calibration approval. A supervised movement still needs a fresh in-limit approach checked against the current arm and camera views.

Kinex also exposes `chess_rehearse_b1_b2`. It uses the measured parked pose, the source recording's two unfolding poses, the current-task board orientation, and the measured follower limits to rehearse a side grasp in MuJoCo. The local inputs are the December 1 `runs/kinex-uvc-IDexqF/follower-read-only.json`, the July 19 B1 demonstration, and the July 25 follower simulation manifest. The December 1 rehearsal lifted the pawn 77 mm and placed it upright 13.7 mm from B2’s center with zero wrong-piece contacts. This is development simulation evidence. The Pi camera tool now preserves a full-sensor 4608 × 2592 image and returns an upright preview that includes the parked jaws and the board.

For a stationary physical B1 approach, call `chess_measure_b1_alignment`. It captures all four cameras, registers the Logitech and Pi views against the checksum-bound images in `runs/kinex-uvc-Y0AORN`, and measures the pink jaw pads relative to the visible B1 crown. It requires the same camera placement, board setup and reference files. The measurement is local to the above-board approach where the pads and crown are visible. Its receipt identifies missing or ambiguous observations per view.

In the December 1 physical trial, three separate joint movements measured each camera's response. A separate combined movement tested the prediction. At a subsequent standoff, the median horizontal offset was 0.4 pixels in the Logitech and 42.7 pixels in the Pi. The arm returned with all six motors reporting torque off. The readings and annotated standoff views are in `runs/kinex-physical-b1-bdz_jfzu/b1-vision-standoff/`. This trial establishes camera-guided approach feedback. Grasp, lift and placement still need physical verification.

`chess_plan_camera_trajectory` solves fixed-elbow and articulated candidates from the recorded December 1 survey. The receipt includes the per-pose camera error and endpoint reach at the recorded gripper opening. The camera fit missed the 3 mm held-out criterion in three of four poses. The fixed-elbow model missed the B2 release point by about 22 mm. The survey and generated routes live under `runs/`.

`chess_review_b1_b2_cameras` captures the workcell and returns labeled crown search regions and image matches from the Logitech and Pi. Use the crops with the full before-and-after images to check B1 occupancy and whether the pawn is upright and released on B2. The report records stationary image evidence. Physical placement qualification also requires the base and surrounding pieces to be reviewed.

### Offline board-scale observation

On December 1, Jake reported a 33 cm span in response to the request for the distance from the outer playing edge of A1 to the outer playing edge of H1, excluding the wood. Record the report as 330 mm. The endpoints and nearest-millimetre precision are unverified. If this is the eight-square playing span, it implies a nominal pitch of 41.25 mm along the files. The B-file center would then lie 61.875 mm from the A1 playing edge, 4.8 mm closer to that edge than in the 44.45 mm-pitch survey.

At Jake’s direction, the separate offline calibration uses 41.25 mm on both axes under the square-grid assumption. B1→B2 advances along the ranks. The earlier D405 experiment measured about 42 mm on one axis, so the offline comparison also refits 42 mm and reproduces the original 44.45 mm camera model. Each fit uses the same 14 development poses and is scored on the same four reserved poses. No additional perpendicular measurement was used. The frozen 40.5 mm bench replay and the rook-study split retain their original inputs.

For 41.25 mm, the reserved wrist reprojection error is 9.02 px RMS, versus 9.07 px at 42 mm and 9.39 px at 44.45 mm. The Logitech pad error at 41.25 mm is 4.64 px RMS, versus 4.55 px and 4.14 px. The camera-derived grip-center estimates still exceed 3 mm on three poses. A separate search across wrist postures at the last recorded elbow angle finds a 21.25 mm modeled miss at B2. At an elbow angle of 86°, the modeled endpoint miss falls to 1.27 mm at the survey jaw opening. This is a kinematic endpoint calculation before clearance, grasp, or loaded tracking checks.

The local comparison and the three candidate trajectories are under `runs/kinex-board-pitch-refit-5J3SRS/`. The trajectory planner now accepts an explicit survey pitch when both bound camera inputs carry that same value.
