---
name: chess-move-pawn
description: Rehearse or prepare one SO-101 pawn pickup, transfer to an empty square, and release.
---

# Move one pawn

1. Resolve the requested source, destination, and pawn identity with `chess-observe-board`. For a game move, check legality against the supplied game state before planning. An arbitrary transfer in a simulation benchmark tests manipulation only.
2. For B1 to B2, call `chess_rehearse_b1_b2`. The CPU simulation starts from the December 1 measured parked posture and uses the canonical board orientation. Approach the pawn from the robot side, grasp below the crown, lift clear of A2 and C2, then carry one rank and release. The tool reports lift, landing error, upright orientation, and contact with other pieces. For the fixed C8 to A6 benchmark, call `chess_pawn_simulation`. For other moves use the repository's simulator and evaluator with an episode bound to the requested squares.
3. Keep the plan in phases: approach, grasp, lift, transfer, place, and clear. Check grasp and lift before transfer, and use `chess-verify-placement` for the outcome. Send an uncertain or failed stage to `chess-recover-move`.
4. A physical run requires current device and calibration identity, a fresh pose and workcell observation, a matching evaluator-admitted and reviewed packet, and the existing Sim2Claw gateway operator procedures. Stop planning for execution if any prerequisite fails. Captures, castling, and promotion require separately qualified procedures.
