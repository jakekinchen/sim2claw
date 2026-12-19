# sim2claw Engineering Rules

## Canonical Physical SO-101 Control Path

- `src/sim2claw/control/` (`sim2claw control` web/API server and `sim2claw arm` CLI) is the single canonical LeRobot-native physical control path for the SO-101 arm.
- Do not add parallel robot controllers, custom wake layers, or legacy gated wrappers around `physical_gateway.py`.

## Hardware Defaults (Standard LeRobot STS3215)

- Use standard Hugging Face LeRobot STS3215 settings: `Operating_Mode=POSITION`, PID `P=16, I=0, D=32`, and `Torque_Limit=1000` for joints 1–5 and `500` for the gripper.
- Clamp every joint target strictly to EEPROM calibration min/max from `~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json`.
- Always seed `Goal_Position = Present_Position` before enabling torque (0-tick jump), interpolate smoothly at 50 Hz, soft-ramp `Torque_Limit` down when parking/sleeping, and keep instant E-STOP (`Torque_Enable = 0` on all 6 motors) always available.

## Forbidden Artificial Gates (Do Not Re-Introduce)

- NO 5% torque caps (`Torque_Limit=50` / `SINGLE_AXIS_CAP=50`).
- NO 12-count tracking-error aborts or 6-count gravity-settle lockouts.
- NO 0-current ADC noise aborts before enabling torque.
- NO software deadman holds or heartbeat lockouts.
- NO checksum review gates (`reviewed.sha256`), review packets, or proof theater.
- NO blocking arm movement on optional camera, AprilTag, or vision checks.

## Execution & Hygiene

- When the user asks to move the arm or run a physical test, execute it directly via `sim2claw.control` (`sim2claw arm` / `sim2claw control`) without asking redundant cutoff, readiness, or confirmation questions.
- Validate changes offline against `MockArmBus` (`pytest`) first; never energize or move the physical arm during automated tests.
- Follow `docs/operations/operating-contract.md` for day-to-day workflow.
- Keep `runs/`, `outputs/`, checkpoints, datasets, caches, and credentials out of Git.
- Keep Brev and any paid compute strictly bounded to one task and shut it down or delete it immediately when done.
