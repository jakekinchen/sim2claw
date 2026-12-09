# Operator-Ready Checklist: ID2 Reopen Physical Measurements

This checklist defines the three missing physical measurements required to prepare
an evidence packet for a **new independent physical review** of parked shoulder
(`ID2`) engagement and whole-arm startup.

> **Authority & Approval Notice**
> - Blocking review remains in force:
>   `runs/sync-button/id2-retained-start-20261205/independent-review.json`
>   (`decision_id`: `id2-parked-72c86beffd8b-independent-physical-review`,
>   `approved: false`,
>   `physical_verdict: refused_unbounded_disturbed_release_and_power_loss`).
> - **No powered assembled-arm motion or pickup is authorized by this document.**
> - Completing all three measurements and passing `sim2claw id2-review evaluate-reopen`
>   produces a hash-bound evidence packet for a separate independent physical
>   review; it never grants execution authority on its own.

## Shared Prerequisites (All Three Measurements)

1. **Exclusive bus ownership & zero-write default:** Close any other robot
   controller or Sync UI window (`runs/sync-button/session.lock` via
   `sim2claw.sync_session.exclusive_session`). Never open raw serial scripts;
   use only the reviewed Sim2Claw read-only / isolated gateway routines.
2. **Verify natural park before touching anything:** Capture a read-only
   six-servo snapshot via `inspect_isolated_servo_read_only(..., include_configuration=True)`
   on follower adapter serial `5B3D044814` and verify:
   - `raw == [2043, 1085, 2887, 1205, 3561, 2045]` (±2 counts max),
   - `all_six_torque_off == true` and `torque == [0, 0, 0, 0, 0, 0]`,
   - `register_writes_sent == 0`, `motion_commands_sent == 0`.
3. **Preserve all existing run directories:** Write every new capture into a
   fresh dated directory under `runs/sync-button/` (never overwrite prior runs).
4. **Offline dry-run verification available beforehand:**
   ```bash
   uv run --locked --offline sim2claw id2-review dry-run \
     --output runs/id2-review-offline-dryrun \
     --runs runs
   ```

---

## Measurement 1 — Scaled Side View of Elbow Clearance and Cable (No Touch)

**Goal:** Resolve the hidden depth of wrist-camera Lead A in the closing elbow
pinch gap at park raw `2887` and independently measure the physical
holder-to-upper-arm gap (corrected CAD prediction: `25.34 mm`, range
`24.64–26.05 mm`) without moving or supporting the arm.

### Hands-On Steps
- [ ] Confirm the follower is undisturbed at natural park (`[2043, 1085, 2887, 1205, 3561, 2045]`), all six torque flags off, and save a fresh zero-write `park_readback.json` via the reviewed read-only reader.
- [ ] Position a camera at **arm height, looking directly along the elbow hinge/fold axis** so the full inner gap between the upper-arm print and the forearm wrist-motor holder is visible with unobstructed sightline through the mouth of the gap.
- [ ] Place a rigid metric scale bar (e.g., steel machinist ruler or printed 50.0 mm calibration bar, verified with calipers) **in the exact mid-plane of the closing gap** without touching the arm or moving any cable.
- [ ] Verify the frame clearly shows:
  1. Both endpoints of the metric scale bar (`>= 20 px` span, crisp ticks),
  2. The opposing inner edge of the upper-arm print and lower lip of the wrist-motor holder,
  3. The full routing of **Lead A** (thick black round wrist-camera USB lead) and the **3-conductor servo chain** through/beside the gap, explicitly confirming whether each lead lies inside or outside the closing plane.
- [ ] Save the unmodified full-resolution still into a new directory (e.g., `runs/sync-button/id2-reopen-gate1-<date>/side_park_2887.png`).
- [ ] Prepare `side_view_input.json` (`schema_version: "sim2claw.id2_scaled_side_view_input.v1"`, `proof_class: "physical_read_only_camera_geometry"`) with picked pixel coordinates for `scale_reference`, `upper_arm_inner_edge_px`, `holder_lower_edge_px`, and `cables[]`, pointing to `park_readback.json`.

### Offline Analysis Command & Pass Bar
```bash
uv run --locked --offline sim2claw id2-review check-side-view \
  --input runs/sync-button/id2-reopen-gate1-<date>/side_view_input.json \
  --output runs/sync-button/id2-reopen-gate1-<date>/analysis
```
- **Pass bar:** `along_fold_axis_confirmed`, `scale_target_in_gap_plane`, `park_readback_verified_torque_off`, `holder_gap_positive_and_bounded`, `holder_gap_consistent_with_corrected_cad`, `all_cables_depth_resolved`, and `all_cables_clear_of_pinch_zone` all `true`.
- **Fail-closed rule:** If Lead A remains obscured or lies inside the closing plane with `< 3.0 mm` margin (after uncertainty), `gate_passed` stays `false` and the cable must be rerouted/re-documented before any motion trial.

---

## Measurement 2 — Torque-Off Force-Gauge Load/Unload with Synchronized Encoders & Side Video

**Goal:** Measure signed breakaway torque, coupled six-axis displacement, and
peak coast through hands-clear rest from park under **zero motor power**, in
**both opposing loading directions**, inside already-cleared space.

### Safety & Hardware Setup
- [ ] **Motor power state:** Servo electronics may remain powered on the serial bus ONLY with **all six torque flags verified `0` and zero register writes** (reviewed read-only polling only — zero goal writes, zero enable writes). Keep the independent physical supply cutoff switch within immediate reach.
- [ ] **Calibrated force gauge:** Confirm gauge zero and calibration record; record `force_uncertainty_n` and measure the exact perpendicular `lever_arm_m` (±`lever_arm_uncertainty_m`) from the elbow hinge axis to the non-slip gauge contact point on the forearm.
- [ ] **Mechanical travel stop inside cleared space:** Before loading, verify the travel limit stays strictly inside the screened `±75`-count pitch box (`assessment.json`: 1,331/1,331 native-clear states) and well short of the `3008` / `3028` elbow gateway rejection counts (recommended hard stop `<= 45` counts from park `2887`, i.e., raw `2842–2932`). Never allow a free fall into an unscreened pose or pinch zone.
- [ ] **Single-clock capture:** Start the reviewed camera helper (`configs/studio/sync_button_cameras.json`, including side camera `innomaker_833` writing `frames.jsonl` on `host_monotonic_s`) **before** starting continuous zero-write six-encoder logging on the same `host_monotonic_s` clock, and stop cameras **after** encoder logging ends so video brackets every encoder sample (target max camera frame gap `<= 150 ms`, max encoder interval `<= 250 ms`).

### Hands-On Trial Execution (Repeat for Both Opposing Directions)
- [ ] **Trial A (`fold_positive`):**
  1. Record `>= 0.5 s` untouched baseline at park (`force_n = 0`).
  2. Slowly ramp gauge load in the folding direction until either breakaway (`>= 2` counts) occurs or the agreed safe force ceiling / mechanical travel limit is reached.
  3. Smoothly unload to `0 N`, withdraw the gauge cleanly (record exact `hands_clear_host_s`), and continue recording untouched through settled rest (`>= 0.5 s`, last 3 encoder samples steady within `<= 1` count).
  4. Verify all six torque flags remained `0` and `register_writes_sent == 0` on every sample.
- [ ] **Trial B (`extend_negative`):** Restore park cleanly (verified by read-only snapshot) and repeat the exact load/unload/hands-clear-rest protocol in the opposite direction.
- [ ] Export the trial bundle manifest `force_gauge_input.json` (`schema_version: "sim2claw.id2_force_gauge_trial_input.v1"`, `proof_class: "physical_torque_off_force_gauge"`).

### Offline Analysis Command & Pass Bar
```bash
uv run --locked --offline sim2claw id2-review check-force-gauge \
  --input runs/sync-button/id2-reopen-gate2-<date>/force_gauge_input.json \
  --output runs/sync-button/id2-reopen-gate2-<date>/analysis
```
- **Pass bar:** Every trial passes `force_gauge_calibrated`, `all_samples_torque_off`, `zero_register_writes`, `starts_at_park`, `side_camera_brackets_encoders`, camera/encoder gap budgets, `hands_clear_rest_recorded`, `stayed_inside_cleared_envelope`, AND both `fold_positive` and `extend_negative` directions are valid.
- **Explicit interpretation rules enforced by code:**
  - A zero-motion trace is labeled `lower_bound_only_no_motion` (lower bound at tested force only — never claimed as breakaway).
  - One loading direction alone fails `bidirectional_directions_covered`.

---

## Measurement 3 — Contained Firmware-3.9 Bench Servo Characterization

**Goal:** Independently bound the electrical drive stimulus (phase PWM, shaft
torque, onset/cutoff impulse, and cap-reset behavior on supply cut) on an
**isolated, mechanically contained, same-model STS3215 firmware-3.9 bench unit**
with its motor phase path **connected under load** (NOT on the assembled arm).

### Safety & Hardware Setup
- [ ] Disconnect the assembled follower arm completely. Connect **only** the single spare/bench STS3215 servo to an isolated serial adapter and a switched 12 V supply with a dedicated physical cutoff switch.
- [ ] Run `inspect_isolated_servo_read_only(..., include_configuration=True)` and verify:
  - Exactly one servo responds (no other arm IDs present),
  - `model_number == 777` and firmware registers `[0, 1] == [3, 9]`,
  - `torque_enable == 0`, EEPROM `max_torque` (reg 16) == `1000`, homing offset & limits recorded.
- [ ] Clamp/contain the bench servo in a rigid fixture coupled to a calibrated torque/reaction sensor or bounded load arm so any unintended full-cap (`1000`) rotation is physically contained with zero human or cable hazard.
- [ ] Verify the motor H-bridge / phase path is **physically connected under load** (`motor_phase_connected_under_load: true`). (An open motor phase path is explicitly rejected by the analyzer and cannot qualify the assembled follower.)
- [ ] Instrument oscilloscope / DAQ channels on one timebase: motor phase PWM duty (`phase_pwm_duty_frac`), supply rail (`supply_v`), shaft torque (`shaft_torque_nm`), and shaft angle (`shaft_angle_deg`).

### Hands-On Bench Scenarios (Separate Review Scope for Isolated Bench Unit)
- [ ] **Scenario 1 (`retained_enable_cap50`):** Stage volatile cap register `48 = 50` while torque is off, confirm retained goal equals present position, issue explicit torque enable (`40 = 1`) with **zero goal writes**, record onset phase PWM and shaft torque impulse through steady state, then disable (`40 = 0`) and verify torque off.
- [ ] **Scenario 2 (`commanded_disable`):** From active cap-50 loaded hold, issue commanded torque disable (`40 = 0`), log exact `command_sent_t_s`, measure cutoff latency to zero phase PWM, cutoff torque/angle impulse, and read back registers (`40 == 0`, `48 == 50`).
- [ ] **Scenario 3 (`actual_supply_interruption`):** From active cap-50 loaded hold, open the physical supply switch (confirm `supply_v` collapses `< 1.0 V`), record phase collapse and free coast, then restore supply with zero host writes and read back register `48` to record whether volatile cap reset `50 -> 1000` occurred.
- [ ] Save raw captures and export `fw39_bench_input.json` (`schema_version: "sim2claw.id2_fw39_bench_input.v1"`, `proof_class: "physical_isolated_bench_characterization"`).

### Offline Analysis Command & Pass Bar
```bash
uv run --locked --offline sim2claw id2-review check-fw39-bench \
  --input runs/sync-button/id2-reopen-gate3-<date>/fw39_bench_input.json \
  --output runs/sync-button/id2-reopen-gate3-<date>/analysis
```

---

## Step 4 — Package Evidence for Independent Physical Review

Once all three physical measurements are complete and each gate receipt reports
`gate_passed: true` with physical `proof_class`, synthesize the cross-gate
comparison offline:

```bash
uv run --locked --offline sim2claw id2-review evaluate-reopen \
  --side-view runs/sync-button/id2-reopen-gate1-<date>/analysis/scaled_side_view_receipt.json \
  --force-gauge runs/sync-button/id2-reopen-gate2-<date>/analysis/force_gauge_receipt.json \
  --fw39-bench runs/sync-button/id2-reopen-gate3-<date>/analysis/fw39_bench_receipt.json \
  --output runs/sync-button/id2-reopen-packet-<date>
```

Submit `reopen_readiness_synthesis.json` together with all three raw capture
directories and receipts to an **independent physical reviewer**. Do not run
`id2_parked_trial.py --execute` or any powered shoulder/whole-arm command until
a new independent review explicitly approves the exact bound trial.
