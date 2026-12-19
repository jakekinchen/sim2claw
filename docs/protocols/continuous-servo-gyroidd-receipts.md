# Continuous-Servo `gyroidd` Receipt Interoperability

Optional receipt emission from `sim2claw.control.servo` (`SO101ContinuousServo` / `_AsyncGyroiddEmitter`) is disabled unless `ServoConfig.gyroidd_url` is set and runs strictly off the 20-50 Hz control thread.

## Endpoint Split

When `gyroidd_url` is a base `gyroidd` URL (e.g. `http://127.0.0.1:8770`) or workcell root (`/v1/workcells/{env}`):

| Event class | `event_type` | `receipt_kind` | `gyroidd` endpoint | Storage & revision behavior |
| --- | --- | --- | --- | --- |
| High-rate samples | `servo_started`, `servo_state_change`, `servo_telemetry` | `sample` | `POST /v1/workcells/{env}/servo/samples` | Bounded ring buffer; drop-oldest on sender overflow; does not advance `workcells.revision` or emit SSE deltas |
| Terminal run receipts | `servo_stopped`, `servo_estop` | `terminal` | `POST /v1/workcells/{env}/receipts/servo` | Dedicated sender queue; advances `workcells.revision` once per run and emits one `servo_receipt_ingested` SSE delta |

Explicit custom path URLs (outside `/` and `/v1/workcells/{env}`) are preserved verbatim for mock/webhook receivers. Continuous-servo payloads are never routed to `/v1/workcells/{env}/receipts/physical`.

## Mutation Metadata, Idempotency & Revision Handling

Every POST carries all five `gyroidd` mutation fields in both `X-Gyroid-*` headers and matching top-level JSON fields:

- `idempotency_key`: deterministic per emitted event (`{run_id}:sample:{seq}:{event_type}` or `{run_id}:terminal:{event_type}`), reused verbatim across retries.
- `expected_revision`: initialized lazily via `GET /v1/workcells/{env}` (gracefully skipped with fallback `0` if a POST-only mock returns `404`/`405`/`501`), updated from `result.revision`, and recovered on `409 revision_conflict` from `error.details.current_revision` with bounded retries reusing the same `idempotency_key`.
- `actor_id`: `sim2claw.control.servo.sim` or `sim2claw.control.servo.live` (overridable via `ServoConfig.gyroidd_actor_id`).
- `interface`: `sim2claw_control_servo` (overridable via `ServoConfig.gyroidd_interface`).
- `authority_tier`: `simulation` when `sim=true`; `supervised_live` or `live_passive` when `sim=false`.

## Epistemic Boundaries

- Simulation runs (`sim=true`) always carry `execution_domain="simulation"` and `authority_tier="simulation"` and are rejected if sent to `/receipts/physical`.
- Live runs (`sim=false`) carry `execution_domain="physical"` without requiring a pre-published binding or adding servo operational gates.
- Continuous-servo receipts never infer object pickup, contact, or task score without independent observations (`outcome_status="unobserved"`, `independent_observation_present=false`, `pickup_inferred=false`, `score_inferred=false`).
- Network, auth, conflict, or timeout failures increment emitter error counters and never stall the continuous-servo loop or block `stop()`/`estop()` beyond the bounded drain deadline.
