# Stationary SO-101 bus measurements on the assembled arm

The follower stayed in the observed fold at every sampled encoder read. No
motor command was sent. We could initialize the software's position from
this pose. The elbow still held a different command in its writable goal
register. The [previously observed partial engagement](2026-12-13-goal-first-replay.md)
and [support and clearance questions](2026-12-13-supported-start.md) remain open.

## Physical read-only evidence

The [inspection gateway](../../src/sim2claw/physical_gateway.py) now has an
optional fixed-length trace with the same unicast PING and READ allowlist.
The [recorder](../../tools/record_follower_rest.py) checks exclusive session
and port ownership, the follower profile and USB identity. Its only device
operation is read-only inspection. It saves received bytes and monotonic
times for the repeated reads, retains incomplete traces and has no powered
mode. All three inspections closed the port. The original four snapshots
were about 1.4 seconds apart. The longest interval between consecutive
replies to the same register on a given drive in these traces was 48.03 ms.

| December 13, Central | Complete sweeps | Nonzero current register | What followed |
|---|---:|---|---|
| [17:16:47](../../runs/qualification/rest-trace-dec13/assembled/summary.json) | 47 | Elbow, sweep 48, raw 1 | Stopped on this reading |
| [17:18:36](../../runs/qualification/rest-trace-dec13/followup/summary.json) | 4 | Gripper, sweep 5, raw 1 | Stopped on this reading |
| [17:20:22](../../runs/qualification/rest-trace-dec13/current-window/summary.json) | 121 | Wrist roll, sweep 24, raw 1 | Zero at sweeps 23 and 25 |

For the third recording the instrument kept the failure flag and continued
observing after a single positive least-significant bit. A repeat on the
next sweep or any other nonzero value ends the recording. No run cleared
the zero-current diagnostic. This diagnostic never supplies startup
authority. No powered limit changed. In the third window the read before
the event was 39.0 ms earlier and the next was 44.0 ms later. This does
not establish pulse duration or the servo's internal sampling rate.

[FEETECH's STS table](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
specifies 6.5 mA per count at 69. Each one-count report had a valid
checksum and zero status. Its own torque flag read off roughly 1 ms
earlier. No paired change in position, speed, load or moving flag was
observed. The data do not distinguish readout noise from actual current.
An [earlier wrist-roll reading](../../runs/qualification/rest-trace-dec13/comparison.json)
also showed one count among 96 distinct six-drive inventory contents with
torque off. That comparison includes different configurations. The first
two runs stopped on an event, so these are unsuitable for estimating
event frequency.

## Offline verification and startup decision

The [serial-disabled verification](../../runs/qualification/rest-trace-dec13/verified.json)
checked 2,208 transmitted packets and re-decoded 1,041 repeated telemetry
replies plus the corresponding runtime replies. It checked motor identity,
length, checksum, status, bytes and time order. Each of 172 complete
sweeps had the same position and retained command. The read-only goal
feedback word at 67 equaled the measured position at 56. The writable
goal at 42 stayed different. On the elbow these values were 3051, 3051
and 2979, respectively. This is one resting state observed repeatedly,
with no new release or enable.

The digital leader accepted the measured pose in memory. The startup
assessment rejected all 172 observations for the 72-count elbow error
against the six-count tolerance. On the single distinct state the actual
gateway logic with simulated hardware stopped before activation. With
hypothetically aligned commands it stopped on the separate modeled
clearance margin of −0.913 mm. The [photo analysis](2026-12-13-rest-gap.md)
explains why this cannot establish a physical overlap.

[Focused regression run](../../runs/qualification/rest-trace-dec13/tests.log)
passed 253 tests and eight subtests, including transport rejection, loss,
stale observations, transient and sustained feedback, and drift. No new
dependencies or deployment. Local HEAD 400706e4 still differs from
origin/main and the autonomous workflow preflight declined admission.

To reopen the powered experiment, establish support and cable clearance
in the actual fold and independently measure the first command's electrical
and mechanical effects under restraint using the
[qualification procedure](2026-12-13-non-energizing-restart.md#qualification-plan).
A preexisting software hold or delayed bus read cannot establish the
state at the first control tick.
