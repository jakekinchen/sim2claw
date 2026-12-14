# Bench-style targets for the SO-101 Python controller

The first Python control target can now come from the measured pose.
This restores the earlier bench convention for programs that choose it.
It does **not** qualify an autonomous start from the current fold.
This change was tested offline with no device access.

## Where the choice takes effect

1. Both origins use the same gateway checks. A supplied start observation
   must still match the endpoint, profile, torque state and both six-axis
   banks. Activation uses the already retained goals and requires a verified
   hold and 40 settle samples before control passes to Python.
2. In [run_controller](../../src/sim2claw/agent_control.py),
   `origin="retained"` stays the default so existing and frozen programs
   keep their first target. With `origin="measured"`, all six initial
   targets come from the pre-enable encoders. Live feedback still comes
   from the last loaded observation. A first `{}` asks for the encoder
   pose and can change servo targets. A partial update leaves other axes
   at that origin. Returning `None` immediately skips the position command.
3. The [gateway](../../src/sim2claw/physical_gateway.py) now checks both
   origins through repeated holds and the first departure. It checks
   goals, pose, travel, geometry, torque and observation age before sending,
   then verifies feedback, torque and exact target echo. Once it verifies
   the change to measured targets it expects those targets on the next
   cycle. A repeated command could otherwise hide a dropped drive.

The [earlier bench sequence](2026-12-13-goal-first-replay.md) also sent a
position command **before** verifying engagement. That part stays out of
the live controller. [FEETECH's STS table, section 4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
describes automatic torque enable on a direct position write.
[Prior partial engagement](2026-12-13-folded-start-evidence.md) makes that
distinction consequential on this arm.

## Production controller on the in-memory bus

The [replay](../../runs/qualification/measured-controller-dec13/replay.json)
uses the calibrated route and virtual clock with encoder tracking disabled.
The two accepted cases issued a hold followed by a small wrist-roll target
change. Command echoes verify which targets the controller sent. They do
not establish tracking. Both cases finished with six simulated drives off.

| Start | Retained program | Measured program |
| --- | --- | --- |
| [Trial 9](../../runs/qualification/reversal-boundary/trial-9/receipt.json), elbow 2984, goal 2979 | First hold requested 2979 | First hold requested 2984 |
| [Recorded fold](../../runs/qualification/engagement-audit-dec13/live/summary.json), elbow 3051, goal 2979 | Refused before any write | Refused before any write |
| Same fold with all six goals hypothetically matched | Clearance refusal before any write | Clearance refusal before any write |

The 72-count difference exceeds the six-count startup limit. The separate
0.913 mm [clearance shortfall](2026-12-13-rest-gap.md) is relative to a
modeled minimum. Hidden surfaces, cable clearance and support remain
unmeasured.

## Isolating the elbow in simulation

The actuator simulation starts at the recorded fold and asks for a
one-second hold, staged departure, 8 mm upward offset and separate park.
It uses the existing offline folded departure model. Only the assumed
prior command history in the actuator delay line changes between rows.
The second case adds 10 ms of lag, scales deadband by 1.2 and enables
encoder quantization.

| Prior commands in simulated actuators | Nominal | Added lag and quantization |
| --- | --- | --- |
| All measured | Completed 362 steps | Completed 362 steps |
| Only elbow measured | Completed 362 steps | Completed 362 steps |
| Only elbow retained | Failed hold at 10 ms | Failed hold at 10 ms |
| All retained | Failed hold at 10 ms | Failed hold at 10 ms |

In the failed cases the simulated elbow moved 1.146° and the tool moved
4.002 mm. This isolates the controlling assumption in this model. It
does not identify the installed servo's internal target during enable.
The simulator does not test electrical engagement, cable forces, support
or release. Reopening physical operation still requires the
[electrical and mechanical qualification](2026-12-13-folded-start-evidence.md)
and reviewed gateway identity.

## Local verification

The expanded offline suite passed 528 tests and 8 subtests. The simulated
visual servo run completed two grasp attempts and verified six stationary
park samples over 250 ms. No change was deployed. The local branch and
remote main differed at the execution preflight.

The [regression tests](../../tests/test_measured_controller.py) cover
both origins, mismatched observations, partial activation, drift, stale
and missing replies, repeated holds, first partial updates and immediate
release. The additional closed-loop camera fixture also
[failed on the pre-change gateway](../../runs/qualification/measured-controller-dec13/clock-before.log)
because each timestamp advanced simulated time by 5 ms. Its virtual clock
now advances on simulated bus reads and sleeps. Production timing limits
are unchanged.

The [local replay script](../../runs/qualification/measured-controller-dec13/replay.py)
records input digests, rejects serial opens and uses the saved runs.
The [test list](../../runs/qualification/measured-controller-dec13/suite.txt)
and [test log](../../runs/qualification/measured-controller-dec13/final-tests.log)
belong to the same local checkout. Replay and tests each use a separate
4 GiB training-ram claim with the locked Python runtime.

## Follow-up with the physical follower at 18:20 Central

The [read-only capture](../../runs/qualification/controller-test-dec13/live/summary.json)
completed 121 sweeps in 4.95 seconds. There were six pings, 1,488 reads,
zero register writes and zero motion commands. All torque samples were
off. The elbow held at 3051, goal 2979, feedback word 3051. Current
feedback was one raw count on wrist roll at sweep 30 and elbow at sweep
87. Each returned to zero by the next sweep. The diagnostic failed.
The sequential samples cannot distinguish sensor noise from brief motor
output or establish the physical support.

The point rehearsal previously [stopped at file loading](../../runs/qualification/controller-test-dec13/old-interface.log)
on these recordings. [The offline tool](../../tools/rehearse_point.py)
now checks the raw sweeps against their wire replies and preserves the
diagnostic flags. The [recorded-pose comparison](../../runs/qualification/controller-test-dec13/known.json)
uses the prior absolute point request and return to Ready. All three
measured-history cases completed 375 steps each. All three retained-history
cases failed the initial simulated hold at 10 ms, before any route step.
The report separates the assumed aligned route (`route_passed`) from
the combined result (`passed`, false). Neither is hardware authority.

An [out-of-reach point](../../runs/qualification/controller-test-dec13/route.json)
still failed planning. The [legacy capture](../../runs/qualification/controller-test-dec13/legacy.json)
still worked. [Focused tests](../../runs/qualification/controller-test-dec13/rehearsal-tests.log)
exercise the recorder, replay and gateway with no connected device needed.
The physical startup policy and the controller on the workstation were
unchanged by this follow-up.
