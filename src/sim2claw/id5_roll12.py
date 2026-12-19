"""File-bound admission for the sole assembled ID5 +12 comparison."""

from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from contextlib import contextmanager
import time

ROOT = Path(__file__).resolve().parents[2]
EPISODE = ROOT/'runs/sync-button/pawn-follow-20261203'
PARENT = EPISODE/'hardware-progress/manual-wrist-1796374071001113000'
DIRECTORY = PARENT/'roll12'
ATTEMPT = DIRECTORY/'one-shot-bench'
PREVIOUS = PARENT/'roll/one-shot-bench/receipt.json'
REFERENCE = EPISODE/'opus-handoff/physical/after-supervised-roll-1796401273038807000.json'
RECHECK = EPISODE/'opus-handoff/physical/independent-wrist-investigation-1796402185659046000.json'
REGISTERED = PARENT/'route/roll-counterfactual/compare.json'
STOCK = PARENT/'roll-diagnosis/retained-drive-comparison.json'
CAMERA_CONFIG = ROOT/'configs/studio/sync_button_cameras.json'
CAMERA_HELPER = Path('/Applications/SO101SyncButton.app/Contents/Resources/so101-camera-recorder')
REFERENCE_SHA = 'ce4699f4e9446980c8c54551a35f06aad9d1937cf2a11331d6d84105eca08a52'
RECHECK_SHA = 'ba4b95fed0c238c8206b7af6942ac6b48a74fa8ea6b30f4139da3443b6c1d437'
PREVIOUS_SHA = 'c860415b4a9d6d85579c9f7832aa9ec28608e03d578170f552fd370255ef9e75'
REGISTERED_SHA = '7f4e6f070efadfdc13608febffa94f6db2b2637914b4ce7b79d37d5f49ecf804'
STOCK_SHA = '2cc0b2ab7a1c96d914a85c61e72d8f9b8c9dc5bf07a940d057edbfaa13208677'
PRIOR_RUNNER_SHA = '6e9b95a520ae821bbc283b0d672b2ca4bb6f4cd28dd88a15c603267042911e2f'
SCOPE = 'one_supervised_assembled_id5_plus12_plain_goal_same_cap50'
JOINT, ID, INDEX = 'wrist_roll', 5, 4
ANCHOR = (2040, 926, 2985, 1203, 3548, 2045)
ABSOLUTE_CENTER = (2040, 926, 2984, 1203, 3548, 2045)
PREVIOUS_GOALS = (1983, 928, 3060, 933, 3554, 2051)
ORIGINAL_CAPS = (1000, 1000, 1000, 1000, 1000, 500)
TARGET, CAP = 3560, 50
CORRIDOR = (3547, 3562)
ACTIVE_SECONDS = .75
OPERATOR_SECONDS = 60
CAMERA_FRAME_MAX_AGE_SECONDS = .25


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_bound(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f'Bound asset changed: {path.name}')
    return json.loads(data)


def references():
    prior = read_bound(PREVIOUS, PREVIOUS_SHA)
    reference = read_bound(REFERENCE, REFERENCE_SHA)
    recheck = read_bound(RECHECK, RECHECK_SHA)
    registered = read_bound(REGISTERED, REGISTERED_SHA)
    stock = read_bound(STOCK, STOCK_SHA)['proposed_comparison']
    require(prior['independent_terminal_verified'] and not prior['errors']
            and prior['goal_write_attempts'] == 1 and prior['action']['target_raw'] == 3554
            and prior['outcome'] == 'sub_deadband_or_no_measured_motion'
            and prior['restore']['readback'] == 1000
            and prior['terminal']['banks']['raw'] == list(ANCHOR)
            and prior['terminal']['banks']['goals'] == list(PREVIOUS_GOALS),
            'Invalid prior shutdown')
    require(reference['paired_rest']['follower']['raw'] == list(ANCHOR)
            and reference['all_six_follower_torque_enable_zero'] is True
            and reference['register_writes_sent'] == 0 and reference['physical_motion_commanded'] is False,
            'Reference is not the exact independently stopped follower')
    require(recheck['identity'] == reference['identity']
            and recheck['paired_rest']['follower']['raw'] == list(ANCHOR)
            and recheck['all_six_follower_torque_enable_zero'] is True
            and recheck['register_writes_sent'] == 0 and recheck['physical_motion_commanded'] is False,
            'Latest independent read does not match the stopped reference')
    require(stock['stock_static_route_and_combinations_passed'] and stock['candidate_target'] == TARGET
            and stock['exact_raw_anchor'] == list(ANCHOR) and stock['roll_observation_envelope'] == list(CORRIDOR),
            'Stock candidate envelope changed')
    modeled = registered['sampled_corridors']['plus_12_tracking_pm2']
    require(registered['current_raw'] == list(ANCHOR) and modeled['native_fail'] == 0
            and modeled['range'][0] <= CORRIDOR[0] <= CORRIDOR[1] <= modeled['range'][1],
            'Registered geometry does not cover the candidate')
    return recheck


def bindings():
    references()
    prior_runner = PARENT/'roll/run_roll.py'
    require(digest(prior_runner) == PRIOR_RUNNER_SHA, 'Consumed +6 code changed')
    paths = {
        'runner': DIRECTORY/'run_roll12.py', 'authority': Path(__file__),
        'prior_runner': prior_runner, 'gateway': ROOT/'src/sim2claw/physical_gateway.py',
        'sync_session': ROOT/'src/sim2claw/sync_session.py', 'sync_route': ROOT/'src/sim2claw/sync_route.py',
        'camera_runner': ROOT/'src/sim2claw/sync_capture.py',
        'camera_config': CAMERA_CONFIG, 'camera_helper': CAMERA_HELPER,
    }
    return {
        'source_sha256': {key: digest(path) for key, path in paths.items()},
        'after_prior_shutdown_sha256': REFERENCE_SHA, 'prior_plus6_receipt_sha256': PREVIOUS_SHA,
        'latest_independent_recheck_sha256': RECHECK_SHA,
        'stock_geometry_sha256': STOCK_SHA, 'registered_geometry_sha256': REGISTERED_SHA,
        'anchor_raw': list(ANCHOR), 'retained_pre_step_goals_raw': list(PREVIOUS_GOALS),
        'target_raw': TARGET, 'observed_id5_corridor_raw': list(CORRIDOR),
        'absolute_peer_center_raw': list(ABSOLUTE_CENTER), 'peer_drift_counts': 1,
        'cap': CAP, 'original_caps': list(ORIGINAL_CAPS), 'observation_deadline_seconds': ACTIVE_SECONDS,
        'camera_frame_max_age_seconds': CAMERA_FRAME_MAX_AGE_SECONDS,
    }


def read_authority(*, now=None):
    return _read_authority(DIRECTORY, SCOPE, bindings, 'sim2claw.id5_roll12_review.v1',
                           'sim2claw.id5_roll12_operator.v1', now=now)


def _read_authority(directory, scope, describe, review_kind, operator_kind, *, now=None):
    """Admission is separate from the invitation to review. Nothing creates these files."""
    try:
        pinned = (directory/'authorized-review.sha256').read_text().strip()
        review = read_bound(directory/'independent-review.json', pinned)
        attestation = (directory/'operator-confirmation.json').read_bytes()
    except FileNotFoundError as exc:
        raise RuntimeError('Independent review, independent review pin and fresh operator confirmation are required') from exc
    require(review.get('kind') == review_kind and review.get('approved') is True
            and review.get('scope') == scope and review.get('bindings') == describe()
            and review.get('requires_operator_at_working_switch_and_clear_cable') is True
            and all(isinstance(review.get(k), str) and review[k].strip() for k in ('reviewer', 'decision_id')),
            'Independent review does not bind this exact candidate')
    operator = json.loads(attestation)
    timestamp = datetime.fromisoformat(operator['confirmed_utc'].replace('Z', '+00:00'))
    reviewed = datetime.fromisoformat(review['reviewed_utc'].replace('Z', '+00:00'))
    now = now or datetime.now(UTC)
    require(operator.get('kind') == operator_kind
            and operator.get('approved_review_sha256') == pinned and operator.get('scope') == scope
            and operator.get('at_working_physical_supply_switch') is True
            and operator.get('observed_cable_corridor_clear_and_hands_clear') is True
            and isinstance(operator.get('confirmation_source'), str) and operator['confirmation_source'].strip()
            and reviewed.utcoffset() is not None and timestamp.utcoffset() is not None
            and reviewed <= timestamp <= now and (now-timestamp).total_seconds() <= OPERATOR_SECONDS,
            'Fresh operator switch and cable/workspace confirmation is required for this exact review')
    return {'review_sha256': pinned, 'operator_sha256': sha256(attestation).hexdigest(),
            'operator_confirmed_utc': operator['confirmed_utc'], 'operator_confirmation_source': operator['confirmation_source']}


def verify_seal(authority):
    return _verify_seal(authority, read_authority, ATTEMPT, SCOPE, ANCHOR, PREVIOUS_GOALS, ORIGINAL_CAPS)


def _verify_seal(authority, read_current, attempt, scope, anchor, goals, caps, *, required_evidence=None):
    require(read_current() == authority, 'Current authorization differs from the sealed trial')
    try:
        seal = json.loads((attempt/'before-goal.json').read_bytes())
        intent = json.loads((attempt/'intent.json').read_bytes())
    except FileNotFoundError as exc:
        raise RuntimeError('Missing immutable pre-goal or one-shot intent record') from exc
    require(seal['authorization'] == intent['authorization'] == authority
            and seal['permitted_scope'] == intent['permitted_scope'] == scope
            and seal['goal_write_attempts'] == intent['goal_write_attempts'] == 0
            and seal['fresh_start']['banks']['raw'] == list(anchor)
            and seal['fresh_start']['banks']['goals'] == list(goals)
            and seal['fresh_start']['banks']['caps'] == list(caps)
            and all(seal.get(key) == intent.get(key) == value for key,value in (required_evidence or {}).items()),
            'Sealed trial no longer matches the guarded start')
    require(not (attempt/'transport-claim.json').exists(), 'Comparison goal has already been claimed')
    return seal['effective_voltage_baseline_v']


def claim_transport(authority):
    _claim_transport(authority, ATTEMPT, TARGET)


def _claim_transport(authority, attempt, target, *, evidence=None):
    """Burn a single durable goal attempt before entering transport, including lost ACK."""
    path = attempt/'transport-claim.json'
    with path.open('x') as stream:
        json.dump({'authorization': authority, 'raw_goal': target,
                   'host_monotonic_s': time.monotonic(), **(evidence or {})}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(attempt, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def observation_deadline():
    require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), 'Another process timer is active')

    def expired(_number, _frame):
        raise TimeoutError('ID5 powered deadline reached. The operator owns the physical cutoff if release is uncertain.')

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        deadline = time.monotonic()+ACTIVE_SECONDS
        signal.setitimer(signal.ITIMER_REAL, ACTIVE_SECONDS)
        yield deadline
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
