---
name: chess-verify-placement
description: Score an SO-101 chess placement and decide if its observed endpoint can be used for the next move.
---

# Verify placement

1. Retain before-and-after evidence tied to the same board registration, requested square pair, and piece identity. Check that the source is empty, the pawn is upright and stable on the destination, the gripper has released and cleared it, and neighbors are undisturbed.
2. For simulation, use the strict consequence result from `sim2claw source-eval`. Report the terminal outcome, final XY error, lift, and other-piece contact. For the registered B1/B2 setup, run `chess_review_b1_b2_cameras` before the attempt and after the gripper clears. Review the annotated Logitech and Pi crops with the full images. A crown match locates a candidate pawn in the image. Check the base, jaw clearance, and adjacent squares in the images. For physical endpoint qualification, use reviewed metric base-center measurements and the applicable `pawn-composability-eval` contract.
3. Return `passed`, `failed`, or `blocked` with the evidence class and evaluator or observation identity. Advance the chess state or queue another move only after the placement is verified at the proof level required for that run. Use the observed endpoint as the next source pose.
