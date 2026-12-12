"""Exact same-cap repeatability scope for the next prospective digital endpoint."""

from . import id5_roll12 as previous
from .id5_roll12 import (
    ABSOLUTE_CENTER, ACTIVE_SECONDS, CAMERA_CONFIG, CAMERA_FRAME_MAX_AGE_SECONDS,
    CAMERA_HELPER, CAP, EPISODE, ID, INDEX, JOINT, ORIGINAL_CAPS, PARENT, ROOT,
    digest, observation_deadline, read_bound, require,
)

DIRECTORY = PARENT/'roll12-repeat'
ATTEMPT = DIRECTORY/'one-shot-bench'
PREVIOUS = previous.ATTEMPT/'receipt.json'
REFERENCE = EPISODE/'opus-handoff/physical/post-reviewed-roll12-1796402931361751000.json'
RECHECK = EPISODE/'opus-handoff/physical/pre-repeat-roll12-1796404718448164000.json'
DIGITAL = PARENT/'roll12-repeat-sim/digital-step.json'
GEOMETRY = PARENT/'route/roll12-repeat/native-and-registered.json'
DYNAMICS = GEOMETRY.with_name('dynamics.json')
SNAPSHOT = DIRECTORY/'source-snapshot/prior-roll12/manifest.json'
REFERENCE_SHA = '06fd93d95d5d4ab154488990abd7c613e2eb90ce11d4b3fc6348ce778e850587'
RECHECK_SHA = '6c84be6041546804c952eb4ef1e135eb73b41ba0bb2e32373ea609c7397cbfd2'
PREVIOUS_SHA = '3ae1212929bf7204c16f1eed584f32bd72b9726ebcd7c00aba7ab27e22012974'
DIGITAL_SHA = '960b356f8651a47574590256f2f01872cd065891b6ac6f555efc7dd1635348ee'
GEOMETRY_SHA = '093ff3feed129448942834fc7c3492158bf9b9721f68bb7c8fac149b9d881876'
DYNAMICS_SHA = 'bff5740258935a4b67d7f06fdf898ace4e875014229472a439bd05abced0817f'
SNAPSHOT_SHA = '036698fdc6db98905ba94a4d458a955812d8d43504996394afa98d678f6cace3'
SCOPE = 'one_supervised_assembled_id5_plus12_repeat_same_cap50'
REVIEW_KIND = 'sim2claw.id5_roll12_repeat_review.v1'
OPERATOR_KIND = 'sim2claw.id5_roll12_repeat_operator.v1'
ANCHOR = (2040, 926, 2985, 1203, 3554, 2045)
PREVIOUS_GOALS = (1983, 928, 3060, 933, 3560, 2051)
TARGET, DIGITAL_ENDPOINT = 3566, 3560
CORRIDOR = (3553, 3568)
DIGITAL_TOLERANCE_COUNTS = 2
DIGITAL_STEP_ID = 'id5-anchor3554-intent3560-goal3566-cap50-v1'


def references():
    prior = read_bound(PREVIOUS, PREVIOUS_SHA)
    source = read_bound(REFERENCE, REFERENCE_SHA)
    latest = read_bound(RECHECK, RECHECK_SHA)
    require(prior['independent_terminal_verified'] and not prior['errors']
            and prior['goal_write_attempts'] == 1 and prior['action']['target_raw'] == 3560
            and prior['peak_powered_delta_counts'] == 6 and prior['restore']['readback'] == 1000
            and prior['outcome'] == 'positive_id5_step_without_verified_settle'
            and prior['terminal']['banks']['raw'] == list(ANCHOR)
            and prior['terminal']['banks']['goals'] == list(PREVIOUS_GOALS)
            and prior['terminal']['banks']['caps'] == list(ORIGINAL_CAPS),
            'Earlier same-cap trial does not bind this repeat')
    require(source['identity'] == latest['identity'], 'Independent gateway identity changed')
    for evidence in (source, latest):
        require(evidence['paired_rest']['follower']['raw'] == list(ANCHOR)
                and evidence['all_six_follower_torque_enable_zero'] is True
                and evidence['register_writes_sent'] == 0 and evidence['physical_motion_commanded'] is False,
                'Independent pose read is not the exact stopped repeat')
    return latest


def plan_evidence():
    packet = read_bound(DIGITAL, DIGITAL_SHA)
    expected = {'sequence_index': 1, 'joint': JOINT, 'servo_id': ID, 'anchor_raw': list(ANCHOR),
                'target_raw': TARGET, 'intent_target_raw': DIGITAL_ENDPOINT, 'output_limit_raw': CAP,
                'goal_write_count': 1, 'host_observation_limit_s': ACTIVE_SECONDS,
                'expected_rest_caps_raw': list(ORIGINAL_CAPS),
                'expected_retained_pre_step_goals_raw': list(PREVIOUS_GOALS),
                'goal_register': 'Goal_Position', 'operating_mode_raw': 0}
    criteria = {'endpoint_tolerance_counts': DIGITAL_TOLERANCE_COUNTS, 'expected_endpoint_raw': DIGITAL_ENDPOINT,
                'endpoint_settle_consecutive_identical_samples': 3, 'endpoint_sample_requires_raw_velocity_zero': True,
                'endpoint_sample_requires_internal_profile_target_raw': TARGET,
                'endpoint_requires_independent_terminal_read_in_band': True,
                'minimum_sustained_positive_progress_counts': 3, 'local_replication_early_progress_counts': 2,
                'local_replication_early_progress_by_s': .15, 'local_replication_first_three_read_plateau_by_s': .25,
                'local_replication_observe_plateau_through_s': .5, 'last_required_powered_sample_by_s': .575}
    require(packet['schema_version'] == 'sim2claw.digital_leader_isolated_wrist_step.v1'
            and packet['step_id'] == DIGITAL_STEP_ID
            and all(packet['command'].get(key) == val for key,val in expected.items())
            and all(packet['acceptance'].get(key) == val for key,val in criteria.items()),
            'Prospective digital plan differs from the sole fixed repeat target and evaluator')
    return {'digital_step_sha256': DIGITAL_SHA, 'digital_step_id': DIGITAL_STEP_ID, 'digital_step_sequence_index': 1,
            'digital_intent_target_raw': DIGITAL_ENDPOINT,
            'digital_intent_tolerance_counts': DIGITAL_TOLERANCE_COUNTS}


def bindings():
    references()
    plan = plan_evidence()
    geometry = read_bound(GEOMETRY, GEOMETRY_SHA)['proposed_comparison']
    require(geometry['exact_raw_anchor'] == list(ANCHOR) and geometry['candidate_target'] == TARGET
            and geometry['candidate_cap'] == CAP and geometry['roll_observation_envelope'] == list(CORRIDOR)
            and geometry['stock_static_route_and_combinations_passed'], 'Exact native repeat geometry changed')
    read_bound(DYNAMICS, DYNAMICS_SHA)
    read_bound(previous.REGISTERED, previous.REGISTERED_SHA)
    read_bound(SNAPSHOT, SNAPSHOT_SHA)
    sources = {
        'runner': DIRECTORY/'run_repeat.py', 'shared_runner': previous.DIRECTORY/'run_roll12.py',
        'authority': ROOT/'src/sim2claw/id5_roll12_repeat.py', 'shared_authority': ROOT/'src/sim2claw/id5_roll12.py',
        'prior_consumed_source_manifest': SNAPSHOT, 'original_plus6_runner': PARENT/'roll/run_roll.py',
        'gateway': ROOT/'src/sim2claw/physical_gateway.py', 'sync_session': ROOT/'src/sim2claw/sync_session.py',
        'sync_route': ROOT/'src/sim2claw/sync_route.py', 'camera_runner': ROOT/'src/sim2claw/sync_capture.py',
        'camera_config': CAMERA_CONFIG, 'camera_helper': CAMERA_HELPER,
    }
    require(digest(sources['original_plus6_runner']) == previous.PRIOR_RUNNER_SHA, 'Prior helper source changed')
    return {'source_sha256': {key: digest(path) for key,path in sources.items()},
            'prior_plus12_receipt_sha256': PREVIOUS_SHA, 'post_plus12_shutdown_sha256': REFERENCE_SHA,
            'latest_independent_recheck_sha256': RECHECK_SHA, 'exact_geometry_sha256': GEOMETRY_SHA,
            'wider_archived_geometry_sha256': previous.REGISTERED_SHA, 'dynamics_sensitivity_sha256': DYNAMICS_SHA,
            'anchor_raw': list(ANCHOR), 'retained_pre_step_goals_raw': list(PREVIOUS_GOALS),
            'target_raw': TARGET, 'observed_id5_corridor_raw': list(CORRIDOR),
            'absolute_peer_center_raw': list(ABSOLUTE_CENTER), 'peer_drift_counts': 1,
            'cap': CAP, 'original_caps': list(ORIGINAL_CAPS), 'observation_deadline_seconds': ACTIVE_SECONDS,
            'camera_frame_max_age_seconds': CAMERA_FRAME_MAX_AGE_SECONDS, **plan}


def read_authority(*, now=None):
    return previous._read_authority(DIRECTORY, SCOPE, bindings, REVIEW_KIND, OPERATOR_KIND, now=now)


def verify_seal(authority):
    return previous._verify_seal(authority, read_authority, ATTEMPT, SCOPE, ANCHOR, PREVIOUS_GOALS,
                                 ORIGINAL_CAPS, required_evidence=plan_evidence())


def claim_transport(authority):
    previous._claim_transport(authority, ATTEMPT, TARGET, evidence=plan_evidence())
