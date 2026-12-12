---
name: chess-recover-move
description: Triage an uncertain grasp, dropped or displaced chess piece, failed placement, or lost camera or gateway state.
---

# Recover a chess move

1. Stop issuing new moves. In a physical run use the existing gateway's stop procedure with the operator. Record the last verified phase and reason for the stop.
2. Refresh observation with `chess-observe-board`. Identify the pawn and nearby pieces, the jaw state, and the current arm and board pose. Ask the operator to resolve physical ambiguity or an obstructed scene before planning another attempt.
3. Resume from a newly verified board state with a newly checked plan. If the endpoint is still uncertain, report `blocked` and retain the failure receipt. Keep the game state at its last verified state.
