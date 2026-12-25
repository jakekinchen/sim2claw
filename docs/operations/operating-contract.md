# Operating Contract

Keep engineering work direct, code-first, and free of process theater.

## Practical Workflow

1. **Read the code first.** Inspect the relevant source files, configs, and tests directly rather than relying on stale docs, ledgers, or archived notes.
2. **Make the minimal direct change.** Write clean, minimal, typed code scoped to the task. Use `src/sim2claw/control/` (`sim2claw control` / `sim2claw arm`) for all physical SO-101 control.
3. **Test offline against `MockArmBus` first.** Run `pytest` on mock/simulated buses before touching hardware. Never energize or move the physical arm during automated tests.
4. **Run on hardware directly when asked.** A direct user request to move the arm or run a physical test IS the authorization — execute it directly through `src/sim2claw/control/` with no JSON grant files, no `expires_at` deadlines, no confirmation dialogs, no presence sensing, and no repeat supervision questions. Keep all actual hardware safeguards intact: standard LeRobot STS3215 limits, calibration min/max clamping, measured-pose wake, soft torque-ramp park/sleep, collision/clearance, retained powered-hold protection, exclusive command ownership, sensor validity, and instant E-STOP. Never spoof observations or confirmations.
5. **Report concrete facts.** State what changed, exact commands and test results, and observed hardware behavior.

## What Not To Do

- Do not invent artificial gates, approval packets, checksum locks (`reviewed.sha256`), software deadman holds, 5% torque caps, 12-count tracking aborts, 6-count gravity-settle lockouts, 0-current noise aborts, `PhysicalTestAuthorization` / `physical_authorization.py` / `expires_at` grant-window bureaucracy, or supervision-only hardware/software gates.
- Do not play "authorization vs. readiness vs. experimental validity" word games, ask repeated supervision/presence/cutoff questions, show 90-second confirmation popups (`osascript` dialogs), or require separate appointments when Kelly asks for a physical run.
- Do not block arm movement on optional camera, AprilTag, or vision checks.
- Do not add workflow frameworks, extra ledgers, or proof theater unless explicitly asked.

## Repo & Compute Hygiene

- Keep `runs/`, `outputs/`, checkpoints, datasets, caches, and credentials out of Git.
- Keep Brev compute bounded to one task and stop or delete instances as soon as the task completes.
