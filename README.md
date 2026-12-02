# sim2claw

See where a robot grasp works, slips, or falls short. Replay tabletop manipulation
with an SO-101 arm in 3D, step through the action, and inspect the measurements
behind the outcome.

## Quick start

Use Python 3.9 or newer and a browser with WebGL 2. The demo runs locally
with seven bundled MuJoCo replays. It needs no extra packages, account, robot,
or camera.

```bash
git clone https://github.com/jakekinchen/sim2claw.git
cd sim2claw
python3 src/sim2claw/demo.py
```

The demo opens in your browser. You can also use the URL printed in the
terminal. Add `--no-open` to open the browser yourself, or `--port 4173` to
choose a fixed port. Press **Ctrl+C** in the terminal to stop the demo.

1. Start with **C2 → C1**, the first sample replay.
2. Play the run, scrub the timeline, or jump to the grasp phase.
3. Read the outcome and metrics alongside the replay. The pawn rose 58 mm and
   ended about 10 mm from its target. Another piece was displaced by up to
   254 mm. The replay missed the limits for final placement and
   other-piece movement.

All seven samples ended in partial outcomes or near misses.

## Explore the full Studio

Studio brings the replay library, recorded camera feeds, workcell calibration,
and evidence details into one browser workspace. From the checkout, use `uv`
to open it in read-only mode. The full runtime uses Python 3.12 and needs
network access for the first dependency sync. [Install uv](https://docs.astral.sh/uv/)

```bash
uv run --locked sim2claw studio --read-only
```

- **Use Studio with your workcell.** [Studio and hardware guide](./docs/VISUALIZATION_STUDIO.md)
- **Download recordings and related data.** [Workspace data release](./docs/reference/WORKSPACE_DATA_RELEASE_20260728.md)
- **Run a simulator experiment or inspect the evidence.** [Research and runtime reference](./docs/PROJECT_REFERENCE.md)
- **Set up development or find project history.** [Development guide](./docs/DEVELOPMENT.md), [Documentation index](./docs/README.md)

## Team

- Jake Kinchen — Team Lead and Robotics Engineer
- Aishwarya Badlani — Data Engineer
- Jeff Pape — Software Engineer
- Mahata Abhinav — Product Manager

[MIT License](./LICENSE)
