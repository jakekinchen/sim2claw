"""Rehearse the B1 side grasp in CPU MuJoCo using the December 1 parked pose."""
import json
from pathlib import Path

import mujoco
import numpy as np

from sim2claw.bidirectional_pawn_push_v2_scene_labels import validate_modeled_source_position
from sim2claw.board_orientation import canonical_square_center
from sim2claw.grasp import JAW_OPEN_RAD, _actuator_map, _drive, _jaw_body_ids, _pinch_offset, _pinch_point, _solve_reach
from sim2claw.recorded_replay import _compile_model
from sim2claw.scene import ROBOT_JOINTS, initialize_robot_poses
from sim2claw.wrist_view_reposition import _physical_to_model_position

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'runs/physical_excitation/20260725-follower-only-v1/simulation-canary-v1/candidate_manifest.json'
OBSERVATION = ROOT / 'runs/kinex-uvc-IDexqF/follower-read-only.json'
DEMO = ROOT / 'datasets/manipulation_source_recordings/b1-to-b2__20260719T030059Z-a26f8400/samples.jsonl'


def rehearse():
    config = json.loads(MANIFEST.read_text())['candidate_config']
    model, _ = _compile_model(config, base_directory=None, current_scene_piece_square_transform='rotate_180')
    data = mujoco.MjData(model)
    initialize_robot_poses(model, data)
    actuators = _actuator_map(model, 'left')
    jaw_bodies = _jaw_body_ids(model, 'left')
    pawn = model.body('brown_pawn_b1').id
    validate_modeled_source_position(selected_piece_id='brown_pawn_b1', source_square='b1', modeled_source_xyz=data.xpos[pawn])
    probes = json.loads(OBSERVATION.read_text())['probes']
    if [probe['id'] for probe in probes] != list(range(1, 7)):
        raise ValueError('The stored starting pose requires all six follower IDs in joint order.')
    parked = []
    for joint, probe in zip(ROBOT_JOINTS, probes, strict=True):
        registers = probe['registers']
        if not all(registers[key]['complete'] for key in ('identity_and_limits', 'present_telemetry')):
            raise ValueError(f'Incomplete stored position or limits for {joint}')
        identity = bytes(registers['identity_and_limits']['data'])
        lower = int.from_bytes(identity[9:11], 'little')
        upper = int.from_bytes(identity[11:13], 'little')
        raw = int.from_bytes(registers['present_telemetry']['data'][:2], 'little')
        if not lower <= raw <= upper or upper == lower:
            raise ValueError(f'Stored {joint} position or range is invalid.')
        if joint == 'gripper':
            parked.append(100 * (raw - lower) / (upper - lower))
        else:
            parked.append((raw - (upper + lower) / 2) * 360 / 4095)
            limit = np.deg2rad((upper - lower) * 180 / 4095)
            model.jnt_range[model.joint('left_' + joint).id] = [-limit, limit]
            model.actuator_ctrlrange[actuators[joint]] = [-limit, limit]

    def model_pose(physical):
        return _physical_to_model_position(np.asarray([physical], dtype=float), config)[0]

    for joint, angle in zip(ROBOT_JOINTS, model_pose(parked), strict=True):
        data.qpos[model.jnt_qposadr[model.joint('left_' + joint).id]] = angle
        data.ctrl[actuators[joint]] = angle
    mujoco.mj_forward(model, data)
    offset = _pinch_offset(model, data, 'left')
    for _ in range(300):
        mujoco.mj_step(model, data)
    source = data.xpos[pawn].copy()
    target = np.array(canonical_square_center('b2'))
    target[2] = source[2]
    protected = {i for i in range(model.nbody) if model.body(i).name.startswith(('brown_pawn', 'tan_pawn'))} - {pawn}
    robot = {i for i in range(model.nbody) if model.body(i).name.startswith('left_')}
    wrong = set()
    phases = []

    def check_contacts():
        for contact in data.contact:
            pair = {model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]}
            if pair & robot:
                wrong.update(model.body(int(i)).name for i in pair & protected)

    def drive(label, pose, jaw, steps):
        count, _ = _drive(model, data, actuators, pose, jaw, steps, piece_body=pawn, jaw_bodies=jaw_bodies, on_step=check_contacts)
        phases.append(dict(phase=label, jaw_contact_steps=count, pawn_rise_m=float(data.xpos[pawn][2] - source[2])))

    def reach(label, position, jaw):
        pose, residual = _solve_reach(model, data, 'left', position, offset)
        if residual > .003:
            raise RuntimeError(f'{label} IK residual exceeded 3 mm.')
        drive(label, pose, jaw, 460)
        return pose

    rows = [json.loads(line) for line in DEMO.read_text().splitlines()]
    elbow_clear = parked.copy()
    elbow_clear[2] -= 3
    wrist_seed = rows[120]['follower_actual_position_degrees'].copy()
    wrist_seed[4] = 90
    for label, physical in [('elbow clear', elbow_clear), ('unfold', rows[72]['follower_actual_position_degrees']), ('orient wrist', wrist_seed)]:
        angles = model_pose(physical)
        drive(label, dict(zip(ROBOT_JOINTS, angles, strict=True)), angles[-1], 500)
    neck = source + [0, 0, .026]
    toward_robot = data.body('left_base').xpos[:2] - source[:2]
    toward_robot /= np.linalg.norm(toward_robot)
    reach('high approach', neck + np.r_[.070 * toward_robot, .075], .6)
    reach('side approach', neck + np.r_[.055 * toward_robot, .030], JAW_OPEN_RAD)
    grasp = reach('enter B1', neck, JAW_OPEN_RAD)
    drive('close', grasp, -.15, 420)
    reach('lift', neck + [0, 0, .075], -.15)
    lift = float(data.xpos[pawn][2] - source[2])
    if lift >= .040:
        held_offset = _pinch_point(model, data, 'left', offset) - data.xpos[pawn]
        reach('carry', target + held_offset + [0, 0, .075], -.15)
        place = reach('place', target + held_offset + [0, 0, .002], -.15)
        drive('release', place, .15, 300)
        reach('retreat', target + held_offset + [0, 0, .09], .15)
        for _ in range(250):
            mujoco.mj_step(model, data)
            check_contacts()
    error = float(np.linalg.norm(data.xpos[pawn][:2] - target[:2]))
    up = float(data.xmat[pawn].reshape(3, 3)[2, 2])
    return dict(proof_class='development_mujoco_rehearsal', move='b1b2', lift_m=lift,
                final_xy_error_m=error, final_upright_cosine=up, wrong_piece_contacts=sorted(wrong),
                rehearsal_passed=lift >= .040 and error <= .015 and up >= .95 and not wrong,
                phases=phases, starting_observation=str(OBSERVATION.relative_to(ROOT)))


if __name__ == '__main__':
    print(json.dumps(rehearse(), indent=2))
