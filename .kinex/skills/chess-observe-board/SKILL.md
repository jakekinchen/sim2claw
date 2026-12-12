---
name: chess-observe-board
description: Check chessboard orientation, piece identity, occupancy, and visibility before planning an SO-101 chess move.
---

# Observe the chessboard

1. Identify the evidence mode and timestamp. In MuJoCo use the current workcell and canonical orientation from `configs/scenes/chessboard_canonical_orientation_v1.json`. For physical observation call `chess_capture_cameras` for independent views. Use the Logitech for square occupancy, the Raspberry Pi for a close view of the near pawns and board surface, InnoMaker 833 for a wider side view, and InnoMaker 312 for the jaws. The tool presents the fixed side images upright.
2. Resolve the source piece by its base center, square, color, and type. Check the destination and approach corridor across the views. A local patch of the board is enough for square and occupancy observation. A metric robot target additionally requires a board-to-arm transform matching the current setup. Use the wrist view to check jaw clearance when it faces the work area.
3. Record the frame IDs, board registration identity, source and destination occupancy, and any occluded area. Report `blocked` if the board orientation, source identity, destination occupancy, or relevant clearance is uncertain.

This skill observes the workcell. Physical frame acquisition and robot state reads use the project's approved observation paths.

For the December 1 B1 approach, call `chess_measure_b1_alignment` with the arm stationary. It captures all four views and reports the difference between the pink pad center and the visible B1 crown in Logitech and Pi image pixels. Positive x points right and positive y points down in each upright image. The Pi sees the two pads superimposed and D1 hides part of B1. Inspect the wrist and side views for jaw opening and clearance. A missing crown, ambiguous pads or a shifted board can make a view unavailable. Approach offsets alone do not establish finger clearance, grip height or B2 placement.

At the registered close wrist viewpoint, read `wrist.b1_neck_px`, `wrist.a2_base_px`, and `wrist.inward_pad_marks_px` together. The nearest pawn to a finger in this view can be A2. The wrist tracker checks three board landmarks and matches the B1 and A2 features separately. Consult `wrist_and_pi_measured` when both cameras are required. The fixed-camera result can still be available after the arm returns and the wrist view loses B1. The local reference is the held exposure under `runs/kinex-physical-b1-bdz_jfzu/b1-wrist-pi-registration/`.

The rolled wrist viewpoint has a separate registration. An opening test identified the fixed and moving fingers independently. Read `wrist.b1_crown_px` and `identified_fingers_px.fixed` and `.moving` in the wrist and Pi observations. B1 may lie horizontally between the pad marks while visibly below both pads. Verify height and contact independently before claiming a grasp. In a Pi view with overlapping fingers, `feature_kind` is `overlapping_pad_silhouette` and `projected_midpoint_px` is null. Compare matching physical features between views. A lone silhouette cannot locate the midpoint of two fingers.
