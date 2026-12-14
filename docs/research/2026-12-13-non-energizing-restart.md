# SO-101 restart from unpowered rest

The stock follower has no documented way to replace its active position goal
with motor output inhibited. Reading the encoders and seeding the digital
leader is possible with zero register writes. With the existing drives,
repeated autonomous starts depend on a mechanically supported park that
settles near the unchanged servo goals, then passes a separate controlled
enable under the current gateway. The [recovered historical startup](2026-12-13-goal-first-replay.md)
used the position command as a potentially energizing first action and
can be investigated as a distinct controlled start on stock actuators.
The current assembled-arm position remains blocked.

## What the hardware evidence establishes

- The four [passive bus captures](../../runs/qualification/transition-dec13/1797182653689850000/)
  identify six position-mode STS3215-family drives, model 777, firmware bytes
  3 and 9. In the captures, torque, speed, load, current, moving and pending
  write fields were zero. The separately read command at address 42 held
  elbow 2979. The encoder at 56 and the feedback word at 67 both read 3051.
  FEETECH labels 67 as goal feedback. Its observed equality with the encoder
  cannot establish which internal setpoint would be used on enable.
  Model 777 identifies the family. Confirm the voltage, gear and board
  variant from physical markings or the supplier before bench qualification.
  [FEETECH STS memory table](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/).
- The December 3 [startup receipt](../../runs/sync-button/instrumented-rest-sync-20261203T181308085816Z/receipt.json)
  shows two drives on and four off on the first readback after a goal write.
  FEETECH documents that a direct position write sets the torque switch to
  enabled. A previous digital [retained-goal attempt](../../runs/qualification/actuator-characterization/block-01/receipt.json)
  also lost its first group reply after explicit enable. A later passive
  read showed all six off. The timing and magnitude of any drive output
  before that later read remain unknown. [FEETECH STS memory table, §4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/).
- The [restart audit](2026-12-13-restart-comparison.md) records a 72-count
  elbow mismatch, about 6.33 degrees, and a separate modeled clearance
  failure. Trial 9 moved 66 elbow counts starting roughly 0.8 seconds after
  torque-off. Its cameras corroborate the visible pose change. The views
  leave the hidden gap, load path and cable clearance unresolved. Trial 7
  shows that a similar prior hold can have a different release outcome.

## Which kind of reconciliation is possible

| Operation | Result and limit |
| --- | --- |
| Read position and seed the host | Creates a current planning origin. The drive's command and the mechanical load path are separate. |
| Read an already-aligned retained goal | Supports a passive start check. The next explicit torque-on is the point of intentional energization. |
| Write a matching or different goal | The position command can engage a drive. An exact count match can still produce holding current, and a partially addressed group can energize unevenly. |
| Stage a registered write | `REG WRITE` stores data in a pending buffer. The goal becomes effective on `ACTION`, which can engage outputs. A flag at 64 records pending state. An abandoned stage leaves a latent command. |
| Send torque-on by itself | This is intentional energization. The public table does not specify the first control tick's target source for every startup history on firmware 3.9. |
| Write torque-off after the goal, zero a cap, or cycle servo power | These lack a documented independent motor-output inhibit for goal staging. Releasing or limiting output after the write can miss the first pulse. The command bank is volatile across power loss. |

The stock three-wire harness has one published Vcc pin, ground and serial
data. An upstream power cutoff can isolate the servos, but also interrupts
their logic and volatile goals. There is no documented separate inhibit pin.
Treat combined writes, damping, calibration, and mode changes as outside
passive reconciliation. [FEETECH STS protocol, §§4.4–4.6](https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/)
· [FEETECH ST-3215-C018 connector specification](https://www.feetechrc.com/Data/feetechrc/upload/file/20240507/6385067068652648096680943.pdf#page=4)
· [LeRobot SO-101 assembly](https://huggingface.co/docs/lerobot/so101).

An independent report observed a stationary horn after explicit torque-on
in one setup. Another reported automatic engagement after writing an
in-range goal exactly equal to the encoder. The `feetech-cli` interface's
hold-at-current shortcut explicitly sends a position command before its
torque-on call. These results leave the stock 3.9 first-tick target and
current transient unresolved.
[LeRobot issue and physical observations](https://github.com/huggingface/lerobot/issues/3585)
· [feetech-cli source](https://github.com/iory/feetech-cli/blob/e928ed851c510b40b4a87c184224ac9e00e8a958/feetech_cli/tui.py#L956).

## Gateway changes

The [digital startup](../../src/sim2claw/physical_gateway.py) opens the
exclusive follower bus with a read-only preflight. LeRobot's normal torque
disable helper sends torque-off and unlock writes. The digital path skips
that helper before activation and disconnects passively when a check fails
while disarmed. All six drives must show stationary diagnostic feedback
and no pending registered writes. The existing alignment and geometry limits
still apply.

The final raw goal, torque and position reads must be complete and match
the reviewed state immediately before the sole enable attempt. Raw serial
replies, where available, are checked for completeness, status and payload
agreement. A host observation or dispatch gap over the existing 100 ms
control limit fails startup. That limit governs software freshness.
Electrical output or movement between samples requires instrumentation.

An uncertain enable, partial engagement or unacceptable loaded settle sends
group torque-off first, follows with the existing per-drive shutdown, and
attempts a complete torque readback before disconnect. A detected unexpected
active drive on the owned bus also takes that abort path. Missing readback
leaves release unverified. The torque readback reports sampled firmware
state, with gravity motion and electrical isolation evaluated independently.

## Qualification plan

1. **Qualify a single matching actuator independently.** Obtain the
   exact FEETECH variant and revision and a supplier answer on whether any
   supported command changes the committed target while the bridge is
   inhibited. Use an isolated, guarded actuator fixture with bounded travel.
   Record synchronized serial, differential motor-terminal voltage, motor
   current and an independent shaft encoder. Verify instrumentation with an
   intentional enabled control before relying on its sensitivity. Set the
   detection limits and sample bandwidth against the shortest credible PWM
   pulse. Compare already-aligned and deliberately distinct old-goal/encoder
   states, warm release and cold boot. Track the stored command, feedback
   word, enable state and pending flag. If FEETECH identifies a candidate
   command, require a changed committed command with independent evidence of
   zero drive through the staging interval, including interrupt and retry
   cases. Evaluate the first controlled enable separately. A handful of quiet
   runs can reject some hypotheses. A guarantee needs an independent hardware
   inhibit or vendor-supported fail-safe behavior with fault qualification.
2. **Retain the stock actuators with an indexed, load-bearing park.** Have a
   qualified technician establish and inspect the gravity load path, correct
   the elbow and cable clearance, and use a base-referenced forearm cradle
   with a seating sensor independent of the servo encoders. Seat into the
   cradle during shutdown, release there and require stable final alignment
   within the existing six-count limit. Measure clearance with uncertainty
   across the seating envelope, payload and cable configurations. Verify that
   loss of power during approach has an independently qualified mechanical
   outcome. A dock sensor by itself only proves seating. Recovery from any
   other rest pose requires a separate procedure.
3. **If the committed goal must change with motor output independently
   inhibited**, one option is a vendor-supported drive with a separately powered
   logic/encoder path and an independent monitored motor-output inhibit
   such as a drive's specified Safe Torque Off function. Require a documented
   way to stage and verify an inactive hold under inhibit, with a separate
   intentional activation after fresh position and support checks. Use
   gravity support or an independently designed holding brake where needed.
   Qualify the inhibit with independent electrical measurement and inject
   dropped and delayed replies, host stops, brownouts, partial drive
   availability and stale commands on the bench. Check that a reboot or a
   recovered link always demands a fresh start decision.
   [OSHA robotics guidance on hazardous energy](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)
   · [DGUV report on drive safety functions and gravity loads](https://www.dguv.de/medien/ifa/en/pub/rep/pdf/reports2018/report-gesamt.pdf#page=13).
4. **Reopen assembled-arm testing only with physical evidence.** Require
   independent support and clearance evidence, a stationary, aligned passive
   inspection and a current reviewed authority packet. In supervised trials,
   record the first electrical activation and peak travel, loaded settle,
   at least 121 passive reads over three seconds, and a separate final
   inspection. Repeat complete warm and cold starts for each admitted
   hardware configuration. A missing reply, delayed drift, lost seating or
   out-of-limit start remains a refusal. Consider autonomous use only after
   those transitions pass, with cold starts that fail alignment remaining
   blocked on the stock hardware.

The gateway and related offline regression suites passed 278 tests and eight
subtests. Fault fixtures covered partial activation, an ambiguous enable
send, lost replies before and after enable, stale timestamps, malformed reply
bytes, pending commands and delayed drift.
The [focused gateway rerun](../../runs/qualification/restart-gateway-dec13/gateway.log)
passed 229 tests and eight subtests, overlapping the broader suite.

This work used saved physical read-only captures plus a simulated servo bus.
The assembled arm was left untouched. The local checkout was already
divergent from `origin/main`, and the agent and executor checks rejected
that identity. No physical authority changed.
