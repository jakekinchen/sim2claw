# Gravity-lag safety review: do not use the predictor to clear a fault

Evidence class: offline fake bus / simulated obstruction and retrospective telemetry analysis only. No real device, deployment or motion. The original receipt is the documentation-only commit a5461fa0. This isolated review reproduces its candidate on a14ed59eec7475c34a58cb8b6d18eea3e3423cdf as 4c2b165db9d6587b656922ddf8f745fe336c9359. No fit coefficients were changed.

## Fault found

On a fully frozen fake elbow with compensation off, the candidate missed modest commanded lifts within the modeled lag envelope: the baseline faulted at 5.1 s; candidate did not fault within the 7 s fixture. Larger pinned and downhill fixtures still faulted. This was reproducible with the packaged v1 model at the first observed calibration pose, not only with a constant-torque test model. Angles and the paired counterexample are in the regression tests. Predicted gravity sag does not establish *why* measured motion stopped.

Three ordinary constructors in the proposed code automatically installed the model: PhysicalFollowerBackend, ZeroDisplacementHoldBackend and the shared physical excitation factory (including precompiled excitation). Disabling command compensation alone did not restore the measured watchdog.

## Correction and containment

- No normal physical entry point installs the candidate. Analyze recorded command/position offline first; do not add a real-time model dependency to collect shadow data.
- Even explicit model injection can only **annotate** the measured stall candidates. The instantaneous body-joint list is not a parallel time-windowed watchdog or a physical obstruction label. A benign simulated hold can still trigger the conservative existing stop; that is intentional.
- The watchdog exception itself is not evidence of torque release. The recorder and excitation callers own shutdown via finally/close. The revised fault text does not claim a physical state it did not verify. A fake bus releases after close. Direct callers must execute cleanup; a physical shutdown receipt needs independent readback.
- Precompiled-target compensation remains unqualified and default-off; no live permission, executor or control-plane change is implied.

## What the historical data can and cannot support

The earlier seven-recording result (63 flagged samples out of 6,126 to zero) counted correlated **samples**, not 63 independent or labeled false alarms. Eight fitted lifting holds came from four source files; four of those holds came from one run. Leaving each whole source file out and refitting torque = stiffness × measured lead gave slopes 0.2132–0.2354 N·m/degree, worst absolute held-out error 0.67 degrees. This retrospective check supports a local lag estimate, not its use as a collision detector. Shoulder measurements span only small lifts; the model's wrist payload differs from the installed camera, and servo gains were assumed from an earlier audit. The model's reported command-compensation benefit is a projection, not measured motion.

## Release gate

Do not classify the disappearance of alarms as a success criterion. Preserve the raw watchdog, separate its deadline and the actual stop/disable acknowledgment, and require synthetic obstruction/no-progress timing parity. Only with a separately operator-approved bench window: first collect independent, bounded no-contact telemetry, verification of payload/gains, operator stop and verified shutdown; include held-out poses and both movement directions. Never intentionally jam an energized joint. Any proposal to suppress faults needs a separate validated witness of movement/contact because two mechanically different conditions can produce the same position histories.

### Separate stopped-bus diagnostic (not motion qualification)

The follower-only preflight can optionally be called with `verify_torque_witnesses=True`. It requires complete six-motor `Torque_Enable` readbacks: once **before the first follower disable**, and again **after the final disable immediately before disconnect**, all zero. Both raw dictionaries are returned with the pose and calibration identity, without reopening the port. If a response is missing, partial, nonzero or errors, there is no passing witness; cleanup is still attempted. This verifies two instants, not continuous or post-disconnect torque state. These reads are not a claim about contact or output torque. The normal close path does not acquire a new read. This is non-energizing, not zero-write: existing torque-disable writes remain, including cleanup on failure. The human must first confirm support, clearance, exclusive control, available physical stop, and authorize this scope. No commanded motion, deliberate obstruction or bench execution was part of these fake-bus regression tests.
