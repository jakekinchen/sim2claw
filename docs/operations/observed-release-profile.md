# Observed transfer release profiles

The default observed wrist transfer uses the guarded wrist correction. An optional, locally calibrated profile replaces only release XY for a specified directed route. Shadow mode records the wrist estimate with zero release XY. All three modes retain grasp, height, clearance and release verification. The experimental route measurements apply to the pawn, board, pads and camera geometry on which they were collected. Keep the profile opt-in.

## Discover support

Check the same controller's `GET /api/status` before selecting a profile. The capability is a boolean. A top-level descriptor names the configured profile and lists validated routes. The descriptor is null if none is available or calibration identifiers disagree. Legacy servers can ignore unknown request fields. Treat an absent capability or descriptor as unavailable. Never infer profile support from a previous transfer or a successful HTTP response.

```json
{
  "capabilities": {"release_profile_v1": true},
  "release_profile": {
    "name": "example",
    "board_id": "board-example",
    "wrist_id": "wrist-example",
    "routes": [{"from_sq": "D1", "to_sq": "F1"}],
    "max_shift_mm": 5.0
  }
}
```

For a compatible route, include the advertised name as the string field `release_profile` on the existing observed transfer request with `observed`, `use_wrist` and `compensate_in_hand` all true. The profile and `shadow_release_xy` are mutually exclusive. Confirm the acknowledged name in `transfer.release_profile`. Use the final result to determine the outcome. Do not retry a transfer automatically on a mismatch.

## Interpret the result

The controller reads `configs/control/release_profile.json` locally. The fields are `name`, `board_id`, `wrist_id`, `held_gripper_pct` and `settled_minus_pinch_mm`. The last maps a route such as `D1->F1` to the signed file and rank residual in millimeters. The controller applies the negative residual, limited to 5 mm in total. A profile requires matching grip classes and a grip within 0.3 percentage points of the calibrated hold. A mismatch withholds XY. Recalibrate when the setup changes.

The result's `release_compensation_mm.release_profile` records the selected route, residual and bounded shift. Only `source == "release_profile"` with reason `route_residual` indicates that the profile supplied XY. Inspect `df_mm` and `dr_mm` for the actual command. The `applied` flag can also describe a height adjustment alone. Check final occupancy and `to_error_mm` in `post_release_verification` separately.

## Automatic wrist re-observation during pickup

Before lift, the pawn still has board support. A guided close with insufficient opening or unconfirmed contact follows the existing release-miss and retreat path. After lift the jaws may contain a load. Keep the transfer at the lift pose while checking the wrist.

For a guided `pawn-first-rank-1218-v2` pickup with a verified plinth grasp, a settled opening of 6.5–6.8% within 0.1 percentage point of the close can qualify for one extra pair of exposures. The ordinary window must contain at least four frames and fail exclusively on marginal silhouette support (32–47 of 80 columns). A contradictory gap or rim ends verification, including conflicts in color probes.

The retry uses new sequence numbers, exposure times and matched poses. Each acquisition has a 0.5 second timeout. Each retry frame first gets the ordinary check. Only weak column evidence permits re-metering against the uniform moving finger. The dark threshold rises by at most 12% and stays fixed across perturbations. Both images must independently confirm the plinth with the rim present and the gap within 10 pixels of the close and each other. Recheck the live pose and E-stop before proceeding to normal lift clearance and carry checks.

Look for `pickup_alignment.wrist_recovery` and `wrist_grasp_verify.diagnostics` in the transfer receipt. A stationary confirmation describes the lift stage alone. A disagreement, timeout or unresolved exposure stops the transfer with a possible load. The controller never retries the pickup, tightens the jaws or descends automatically from this state. Do not resubmit the whole transfer on an uncertain receipt. Inspect the current pose, gripper and scene before deciding how to recover. A confirmed empty grasp has a separate existing retract path.

The re-metering settings are experimental. Characterize them with independent held and empty post-lift observations at comparable apertures. The mock transfer checks are in `tests/test_wrist_recovery.py`.

### Reading conflicting wrist observations

On the calibrated wrist, a dark patch between the pink pads can come from the background. A hold vote also requires an unobstructed pawn rim and direct contrast across it. An occluded rim can leave a real hold unresolved. Read `ok` and `held` together. A result with `ok=false` provides no evidence that it is safe to release or retract.

When the guided lift has a contact reference, the ordinary two-frame check compares both held votes with the close using each shared, trusted measurement method. Pink pad edges and shadow contact columns measure different landmarks. A gap change greater than 10 pixels within a method, or a change from a plinth grasp to a waist grasp, stops verification. For example, a 90-pixel reference followed by 104 and 96 pixels fails on the first observation even though the two observations agree within 8 pixels. Inspect `diagnostics.attempts_log` and `diagnostics.pre_lift_reference.method_checks` for the detector and per-vote differences.

For replay, retain the two distinct contact exposures, every lift attempt, their sequence numbers, exposure times, measured poses and the final receipt. A repeated still can test the code but cannot establish that a physical pickup recovered. See `tests/test_wrist_verifier_same_method.py` and `tests/test_ordinary_pink_pawn_evidence.py`.
