# Operating Contract

Keep engineering work direct, code-first, and free of process theater.

## Practical Workflow

1. **Read the code first.** Inspect the relevant source files, configs, and tests directly rather than relying on stale docs, ledgers, or archived notes.
2. **Make the minimal direct change.** Write clean, minimal, typed code scoped to the task. Use `src/sim2claw/control/` (`sim2claw control` / `sim2claw arm`) for all physical SO-101 control.
3. **Test offline against `MockArmBus` first.** Run `pytest` on mock/simulated buses before touching hardware. Never energize or move the physical arm during automated tests.
4. **Run on hardware when requested.** When the user asks to move the arm or run a physical test, execute it directly through `sim2claw.control` using standard LeRobot STS3215 limits, calibration min/max clamping, measured-pose wake, soft torque-ramp park/sleep, and instant E-STOP.
5. **Report concrete facts.** State what changed, exact commands and test results, and observed hardware behavior.

## What Not To Do

- Do not invent artificial gates, approval packets, checksum locks (`reviewed.sha256`), software deadman holds, 5% torque caps, 12-count tracking aborts, 6-count gravity-settle lockouts, or 0-current noise aborts.
- Do not play "authorization vs. readiness vs. experimental validity" word games or ask redundant confirmation/cutoff questions once the user asks for an action.
- Do not block arm movement on optional camera, AprilTag, or vision checks.
- Do not add workflow frameworks, extra ledgers, or proof theater unless explicitly asked.

## Repo & Compute Hygiene

- Keep `runs/`, `outputs/`, checkpoints, datasets, caches, and credentials out of Git.
- Keep Brev compute bounded to one task and stop or delete instances as soon as the task completes.
