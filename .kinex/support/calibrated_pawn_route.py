"""Plan a B1 to B2 kinematic candidate from a frozen physical camera survey."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sim2claw.recorded_replay import _compile_model
from sim2claw.wrist_view_reposition import _physical_to_model_position


# Scale used to construct the December 1 survey's camera and tool transforms.
DECEMBER_SURVEY_SQUARE_PITCH_MM = 44.45


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(parameters):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(parameters[:3]).as_matrix()
    matrix[:3, 3] = parameters[3:6]
    return matrix


def measured_angles(readback):
    angles, bounds = [], []
    if not readback['port_closed'] or [p['id'] for p in readback['probes']] != list(range(1, 7)):
        raise ValueError('Incomplete six-servo snapshot.')
    for probe in readback['probes']:
        regs = probe['registers']
        if probe['device_error'] or regs['torque_enable']['data'] != [0] or not all(v['complete'] for v in regs.values()):
            raise ValueError('Snapshot must contain a complete stationary torque-off read.')
        ident = bytes(regs['identity_and_limits']['data'])
        lo = int.from_bytes(ident[9:11], 'little')
        hi = int.from_bytes(ident[11:13], 'little')
        tick = int.from_bytes(bytes(regs['present_telemetry']['data'])[:2], 'little')
        if not lo <= tick <= hi or hi == lo:
            raise ValueError('Encoder position outside recorded limits.')
        if probe['id'] == 6:
            angles.append(100 * (tick-lo) / (hi-lo))
        else:
            angles.append((tick - (hi+lo)/2) * 360/4095)
            bounds.append((hi-lo)*180/4095)
    return np.array(angles), np.array(bounds)


def project_board_point(calibrations, name, point):
    center = {"logitech": (640, 360), "pi-board": (432, 768)}[name]
    r = calibrations[name]['camera_params']
    focal = r[6]
    camera = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.]])
    return cv2.projectPoints(np.asarray(point).reshape(1, 3), np.array(r[:3]), np.array(r[3:6]), camera, None)[0].ravel()


def crown_position(calibrations, views):
    def residual(point):
        errors = []
        for name in ('logitech', 'pi-board'):
            pixel = project_board_point(calibrations, name, point)
            errors.extend(pixel - views[name]['crown_px'])
        return errors
    solution = least_squares(residual, [66.675,22.225,33.])
    if not solution.success or np.max(np.abs(solution.fun)) > 5:
        raise ValueError('Current two-view crown observations could not be triangulated.')
    return solution.x


def plan(packet_path, output):
    packet = load(packet_path)
    paths = {}
    for name, entry in packet['inputs'].items():
        path = Path(entry['path'])
        if digest(path) != entry['sha256']:
            raise ValueError(f'Survey input changed: {name}')
        paths[name] = path
    readback = load(paths['readback'])
    if readback['adapter_serial_number'] != packet['follower_serial']:
        raise ValueError('Survey and follower identity do not match.')
    start, limits = measured_angles(readback)
    fitted = load(paths['camera_fit'])
    fixed_cameras = load(paths['fixed_cameras'])
    pitch = float(packet.get('board_square_pitch_mm', DECEMBER_SURVEY_SQUARE_PITCH_MM))
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError('Board square pitch must be finite and positive.')
    for source in (fitted, fixed_cameras):
        source_pitch = source.get('board_square_pitch_mm', DECEMBER_SURVEY_SQUARE_PITCH_MM)
        if source_pitch != pitch:
            raise ValueError('The board pitch does not match the camera fit.')
    par = np.array(fitted['params'])
    if len(par) != 20 or not np.all(np.isfinite(par)):
        raise ValueError('Incomplete fitted kinematic parameters.')
    config = load(paths['model_manifest'])['candidate_config']
    model, _ = _compile_model(config, base_directory=None, current_scene_piece_square_transform='rotate_180')
    data = mujoco.MjData(model)
    joints = [model.joint(name).qposadr[0] for name in config['bindings']['joint_names']]
    gripper = data.body('left_gripper')
    to_board = transform(par[:6])
    tool_to_camera = transform(par[6:12])
    lens = np.array([[par[12],0,640],[0,par[12],360],[0,0,1.]])
    rays = cv2.undistortPoints(np.array(packet['wrist_pad_px'], dtype=float), lens, np.r_[par[13:15],0.,0.,0.])[:,0]
    fingertips = np.c_[rays,np.ones(2)] * par[15:17,None]
    in_tool = np.linalg.inv(tool_to_camera) @ np.r_[fingertips.mean(0),1.]

    def grip(q):
        corrected = q.copy()
        corrected[1:4] += par[17:20]
        data.qpos[joints] = _physical_to_model_position(corrected[None], config)[0]
        mujoco.mj_forward(model, data)
        sim_xyz = gripper.xmat.reshape(3,3) @ in_tool[:3] + 1000*gripper.xpos
        return (to_board @ np.r_[sim_xyz,1.])[:3]

    crown = crown_position(fixed_cameras, load(paths['alignment'])['views'])
    neck = crown - [0,0,packet['assumed_crown_to_neck_mm']]
    b2_center = 1.5 * pitch
    b2 = np.array([b2_center, b2_center, neck[2]])
    waypoints = [('hover B1',neck+[0,0,80]),('descend to B1',neck),('lift B1',neck+[0,0,64]),
                 ('carry to B2',b2+[0,0,64]),('lower to B2',b2+[0,0,2]),('withdraw',b2+[0,0,80])]
    modes = {}
    for label, active in [('elbow_fixed',[0,1,3,4]),('elbow_free',[0,1,2,3,4])]:
        q = start.copy()
        elapsed = 0.
        samples, stages = [], []
        previous_target = grip(q)
        for stage, target in waypoints:
            count = max(1, int(np.ceil(np.linalg.norm(target-previous_target)/2)))
            stage_errors = []
            for fraction in np.linspace(0.,1.,count+1)[1:]:
                requested = previous_target + fraction*(target-previous_target)
                prior = q.copy()
                def error(values):
                    joint = prior.copy()
                    joint[active] = values
                    return np.r_[grip(joint)-requested, .008*(values-prior[active])]
                bound = limits[active] - .3
                res = least_squares(error, prior[active], bounds=(-bound,bound), max_nfev=220)
                if not res.success:
                    raise ValueError('Bounded IK solver failed to converge.')
                q[active] = res.x
                elapsed += max(.025, float(np.max(abs(q-prior))) / 3)
                err = float(np.linalg.norm(grip(q)-requested))
                stage_errors.append(err)
                samples.append({'phase':stage,'time_s':round(elapsed,4),'target_board_mm':requested.tolist(),
                                'q_degrees_and_survey_opening_percent':q.tolist(),'model_error_mm':err})
            stages.append({'phase':stage,'target_board_mm':target.tolist(),'end_error_mm':stage_errors[-1],
                           'peak_error_mm':max(stage_errors),'elbow_degrees':float(q[2])})
            previous_target = target
        modes[label] = {'stages':stages,'stations':samples}
    actual_tests = {name:fitted['scores'][name]['tip_center_error_mm'] for name in packet['holdout_names']}
    result = {'proof_class':'camera_fitted_kinematic_candidate','move':'b1b2','survey_sha256':digest(packet_path),
              'follower_serial':packet['follower_serial'],'follower_calibration_sha256':packet['follower_calibration_sha256'],
              'start_deg_pct':start.tolist(),'crown_board_mm':crown.tolist(),'grasp_board_mm':neck.tolist(),
              'release_board_mm':waypoints[-2][1].tolist(),'assumed_crown_to_neck_mm':packet['assumed_crown_to_neck_mm'],
              'assumed_survey_square_pitch_mm':pitch,
              'holdout_errors_mm':actual_tests,'holdout_limit_mm':packet['holdout_limit_mm'],
              'model_offset_estimates_deg':par[17:20].tolist(),'motion_sent':False,'contact_qualified':False,
              'jaw_events':[{'after_phase':'descend to B1','intent':'close around pawn and verify lift'},
                            {'after_phase':'lower to B2','intent':'release after support and verify after withdrawal'}],
              'limitations':['The camera survey scale requires a direct measurement of this board’s square pitch.',
                             'Joint stations use the survey opening. The loaded grip and release require physical calibration.',
                             'No loaded collision or grasp-retention test exists for this camera-fitted path.'],
              'candidates':modes}
    output.write_text(json.dumps(result,indent=2)+'\n')
    return {'trajectory':str(output),'holdout_errors_mm':actual_tests,'contact_qualified':False,
            'candidates':{k:v['stages'] for k,v in modes.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    print(json.dumps(plan(args.survey,args.output)))
