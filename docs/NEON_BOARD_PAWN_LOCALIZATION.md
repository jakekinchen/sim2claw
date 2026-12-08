# Neon Board-Pawn Localization (Offline Saved-Image Workflow)

This document describes Sim2Claw's offline saved-image pawn-localization workflow
(`sim2claw neon-board-pawn` and `scripts/localize_neon_board_pawn.py`), which
pairs Sim2Claw's C922 chessboard pose check and pawn template matcher with an
explicitly resolved, contract-verified `skill_bridge.perception` geometry
implementation.

## Scope and Proof Boundaries

- **Offline only:** Reads saved `1280x720` C922 stills and pinned local
  calibration inputs. It never opens a camera, serial bus, servo, or physical
  gateway and issues zero hardware writes.
- **Claim limit:** Localizes dark pawns on observed squares `A1..C4` (square
  label and image base landmark only) and verifies fail-closed abstention on
  displaced registrations.
- **Proof classes:**
  - Saved capture observations: `physical_read_only_camera_analysis` (inputs
    originally acquired under `physical_read_only_camera`).
  - Shifted registration control: `digital_perturbation`.
  - Offline bundle replay receipt: `offline_saved_image_verification`.
- **Physical execution status:** Whole-arm startup and physical pawn pickup
  remain **blocked** by `runs/sync-button/id2-retained-start-20261205/independent-review.json`
  (`decision_id`: `id2-parked-72c86beffd8b-independent-physical-review`,
  `physical_verdict`: `refused_unbounded_disturbed_release_and_power_loss`),
  as also recorded in `runs/neon-physical-pickup-ryuA2y/result.json`.

## Explicit, Verifiable SkillBridge Integration

No developer worktree path is hardcoded. `sim2claw.neon_board_pawn` resolves
`skill_bridge.perception` in this explicit order and fails closed if none is
available:

1. `--skill-bridge-src <path>` (accepts a SkillBridge repository root, `src/`,
   `skill_bridge/`, or `skill_bridge/perception.py`).
2. `SIM2CLAW_SKILL_BRIDGE_SRC=<path>` environment variable.
3. An installed/importable `skill_bridge` package in the active Python
   environment.

Before processing any image, the loader verifies the runtime geometry contract:

- Checks callable signatures of `project_world_to_pixel` and
  `ray_plane_intersection`.
- Runs an analytical round-trip probe across three non-collinear points on the
  `z = 0` board plane (requiring round-trip error `<= 1e-9 m` and positive
  finite propagated standard deviations).
- Verifies fail-closed refusal on a behind-camera point (`depth <= 0`, `NaN`
  pixel) and a plane-parallel ray (`ValueError`).
- Records `perception.py` SHA-256, git commit/dirty status (when inside a git
  checkout), and resolution mode in every receipt. Pass
  `--expected-skill-bridge-sha256 <hex>` to require an exact file digest.

## Pinned Calibration Assets

By default, the workflow resolves and SHA-256-verifies both bench calibration
inputs under `--runs` (or via explicit `--reference-image` / `--board-pose-fit`):

| Asset | Default relative path under `--runs` | Pinned SHA-256 |
| --- | --- | --- |
| Reference pawn crop source | `kinex-uvc-umPmag/logitech.jpg` | `e1511874a6f6e4904151e51996b99e4fa9f07dfa85061b029049ef8f448c0b2b` |
| Board camera intrinsics fit | `kinex-physical-b1-bdz_jfzu/board-pose-fit.json` | `a839cad556287ef2b079cc3d1d8212e81d19b3eb066e91c8ca5d77685805af1d` |

## Runnable Commands

Verify the saved December 8 capture bundle (`A2`, `B1`, `C2` across three
distinct captures plus abstention on `registration-shift.png`) into a fresh
output directory:

```bash
uv run --locked sim2claw neon-board-pawn verify \
  --input-dir /path/to/sim2claw/runs/neon-pawn-4UE6G0 \
  --output-dir /path/to/output-dir \
  --runs /path/to/sim2claw/runs \
  --skill-bridge-src /path/to/skill-bridge
```

Observe a single saved frame via the CLI:

```bash
uv run --locked sim2claw neon-board-pawn observe \
  /path/to/sim2claw/runs/neon-pawn-4UE6G0/capture-1.jpg \
  /path/to/output-dir/capture-1 \
  --runs /path/to/sim2claw/runs \
  --skill-bridge-src /path/to/skill-bridge
```

Or via the compatibility script wrapper:

```bash
uv run --locked python scripts/localize_neon_board_pawn.py \
  /path/to/sim2claw/runs/neon-pawn-4UE6G0/capture-1.jpg \
  /path/to/output-dir/capture-1 \
  --runs /path/to/sim2claw/runs \
  --skill-bridge-src /path/to/skill-bridge
```
