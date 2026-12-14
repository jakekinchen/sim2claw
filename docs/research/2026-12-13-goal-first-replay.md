# Recovering the SO-101's earlier startup

The stock follower did start from stale goals. The earlier software used
the measured position as the first potentially powered command. An
intentional start of that kind is a candidate for qualification on stock
hardware. Requiring a **passive change to a committed goal** is a stronger
requirement. [FEETECH's STS table, §4.1](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
says sending a position directly can switch torque on.

No device access, power change, deployment or physical trial occurred here.
All present-tense pose comparisons refer to the [last saved inspection](../../runs/qualification/restart-audit-dec13/read-only-20261213T173504931816Z.json).

## Recovered physical evidence

| Saved session | Starting condition | What was recorded |
| --- | --- | --- |
| [December 10 folded departure](../../../world-forge/outputs/raw_intake/physical_so101_bench/stageA_rest_to_board_20261210T174452Z/metadata.json) | Elbow 3063. Shoulder, elbow and wrist flex differed by 72, 12 and 61 counts. | Goal replaced. Peak body travel during 40 settle samples was one count. Completed 450 steps. |
| [December 10 interrupted hold](../../../world-forge/outputs/raw_intake/physical_so101_bench/sysid_02_step_holds_train_20261210T174731Z/metadata.json) | The controller stopped for lack of progress. The elbow read 2417 just before release with 2380 retained afterward. | Elbow moved 214 counts to 2631 after release, with all six torque bits sampled off. |
| [Next December 10 start](../../../world-forge/outputs/raw_intake/physical_so101_bench/sysid_01_multisine_train_20261210T175023Z/metadata.json) | Both six-axis banks exactly matched the preceding passive inspection. Elbow 2631 versus 2380, a 251-count difference. | Measured pose became the commanded goal. First recorded activation had all six on and exact goal echo. Zero reported travel at all 40 settle readings. Completed 582 steps. |

The large elbow mismatch was real and followed a release excursion. It was
in an open configuration with 60.25 mm modeled margin beyond the 2 mm
minimum. The folded departure instead had a **−2.63 mm** modeled margin
under today's check. An [earlier folded attempt](../../../world-forge/outputs/raw_intake/physical_so101_bench/stageA_rest_to_board_20261210T171632Z/metadata.json)
stopped after the modeled gap closed further. These observations do not
establish the actual housing distance or a safe contact load.

## Reproducing the historical decision

The December 11 [runner](../../../action-harness-worktrees/sim2claw/src/sim2claw/robot_bench.py#L1168)
selected immediate group enable. The [gateway](../../../action-harness-worktrees/sim2claw/src/sim2claw/physical_gateway.py#L3102)
at commit `060cff69323656dce1174c59daae11f100b9c11d` matches the saved December
12 gateway byte for byte. When the banks differed, it sent the measured
pose, [requested group torque and waited 20 ms](../../../action-harness-worktrees/sim2claw/src/sim2claw/physical_gateway.py#L2247)
before the first activation check. Its route allowed folded departure.
The receipts establish the echoed goals and sample order. The code supplies
the timing hypothesis. No December 10 binary attestation or electrical
timing measurement is implied.

The [historical replay](../../runs/qualification/goal-first-dec13/legacy.json)
ran that gateway and its simulated bus with the measured calibration.
The seed, phase names and settle count matched both completed December 10
examples and all 14 December 11 records, including aborted sessions.
The fixture holds position fixed and has a synthetic clock. It also
accepted the December 13 banks. It makes no prediction of actual travel.

| Injected fault at the December 13 banks | Historical startup outcome |
| --- | --- |
| Only drives 1 and 2 engaged on goal receipt, all goals stored | Group enable hid the partial state. The later check passed. A similar initial mask was [physically recorded on December 3](../../runs/sync-button/instrumented-rest-sync-20261203T181308085816Z/receipt.json) in a different session. |
| Elbow missed the goal packet | Group enable turned the simulated elbow on with 2979 still stored. The subsequent echo check failed and released it. |
| Partial state persisted, or activation reply lost | Failed and released. |
| First reply delayed by 150 ms in addition to the 20 ms wait | Accepted with a 170 ms simulated observation gap. |

The [test-only alternative](../../tests/test_goal_first_replay.py) treats one
measured-pose broadcast as deliberate activation. There is no second
enable to energize a nonrecipient. At the December 10 open pose, the full
delivery case passed. All 63 incomplete delivery masks were rejected,
including total loss. The two-drive mask with all goals stored, wrong goal
echo, lost reply, drift, stale timing and a changed pre-command pose also
failed. A drive receiving the first packet can still engage before any
read. This test cannot bound that current or demonstrate simultaneous
engagement. No production entry point was added for it.

## Keeping the existing restart checks

Twelve consecutive pairs of December 10 sessions from the 17:50:23 UTC
multisine to the 19:34:01 demo give a useful comparison. In each pair
the release window showed zero sampled position change and the next
preflight matched both post-session banks exactly. Every pair nevertheless
failed today's six-count check on at least one joint by one to three
counts. This distinguishes a small end-of-hold tracking offset from a
post-release slip.

The [shutdown comparison](../../runs/qualification/goal-first-dec13/shutdown.json)
uses an alternative **planned final hold while already powered**. It
simulates a goal at the last measured pose, initially retaining the old
input in the actuator delay line, for one second at 5 ms resolution.
It transfers the recorded relative release and passive reread to that
endpoint and runs the current gateway on a fresh simulated bus with
strict clearance and the direct controller's travel limits.

- The original banks gave 0 of 12 accepted restarts. The proposed final
  hold gave 12 of 12 nominally and 12 of 12 with 10 ms extra delay and
  20% higher deadband. The largest simulated hold excursion was two
  counts. Every accepted restart reused its retained goal and verified
  40 loaded samples. The smallest modeled margin was +2.66 mm.
- The same screen rejected the 214-count and 66-count release excursions
  under both settings. Real release motion could change with the final
  hold. The old 40-read traces do not satisfy the present release window.
- An independent stationary bus fixture ran the actual gateway's command,
  121-read release and fresh-start methods. The final measured hold
  allowed restart without a goal write. Leaving a nine-count error or
  adding the delayed 66-count slip blocked it. The fixture assumes a
  stationary load during the hold.

These are paired sensitivity tests. They share input data and a fitted
plant. The shutdown comparison assumes the post-release goal had been
the last command. A future planned hold needs the normal path, rate,
tracking, support and release checks. It must never run during a fault
shutdown or delay an emergency release.

## Current disposition

The [preview](../../src/sim2claw/digital_follower.py#L214) now reports
clearance at the measured pose separately from the path toward retained
goals. Elbow 3051 versus 2979 fails alignment. Even a hypothetical exact
goal failed the current gateway before any fixture write because the
modeled margin is **−0.91 mm**. The previous successful narrower fold
justifies measuring the real gap and reconciling the model. The visible
pose alone cannot establish the hidden gap or explain the slip.

The next discriminating physical evidence is a qualified inspection of the
load path, hidden gap, cables and elbow alignment at rest. Establish a
supported recovery and verify geometry independently before supervised
assembled trials. For the stock goal-first candidate, use a guarded,
matched spare actuator and then an instrumented group fixture. Measure
the first motor output, old versus new target, peak travel and release
under incomplete delivery, early engagement, delayed replies, loss of
power and warm/cold restarts. Require independent containment for partial
engagement. See the [qualification plan](2026-12-13-non-energizing-restart.md#qualification-plan).
The current gateway still rejects both historical mismatches. The local
agent check also reports repository identity drift.

## Reproduction

The local [historical driver](../../runs/qualification/goal-first-dec13/history_replay.py)
requires the matching worktree, checks its source hashes and uses its fake
devices. The [shutdown driver](../../runs/qualification/goal-first-dec13/shutdown.py)
uses this checkout's fixture and local receipts. Both prohibit serial
opening. Run each under a separate 4 GiB training-ram claim. The
[offline regression run](../../runs/qualification/goal-first-dec13/checks.log)
passed 232 tests and eight subtests.

```sh
~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B runs/qualification/goal-first-dec13/history_replay.py
~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B runs/qualification/goal-first-dec13/shutdown.py
~/.local/bin/training-ram run --gib 4 -- uv run --locked python -B -m pytest -q tests/test_goal_first_replay.py tests/test_digital_follower.py tests/test_release_evidence.py tests/test_bench_startup.py tests/test_bench_release_guard.py tests/test_agent_control_trace.py tests/test_torque_readback.py tests/test_physical_gateway.py tests/test_startup_transient.py
```
