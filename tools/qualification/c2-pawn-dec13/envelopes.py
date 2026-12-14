"""Static sampled shape query only. No gateway, simulation stepping, write or execution."""
import serial
def deny(*args, **kw):
    raise RuntimeError("offline only")
serial.Serial.open=deny
from pathlib import Path
import cv2, numpy as np,json
from sim2claw.bench_closed_loop import BenchCameraCalibration,detect_dark_pawns_epipolar
root=Path("runs/qualification/c2-pawn-dec13")
frame=root/'settled'
s=json.loads((frame/'state.json').read_text())
a=cv2.imread(str(frame/'logitech_overhead.jpg'))
b=cv2.imread(str(frame/'innomaker_833.jpg'))
cal=BenchCameraCalibration.load()

import mujoco
from sim2claw.robot_bench import RobotKinematics,compile_trajectory,Waypoint
from sim2claw.bench_closed_loop import solve_pinch_ik
data=json.loads((root/'replay.json').read_text())['jpeg']
calcs=data['c2_diagnostics'][0]
kin=RobotKinematics(s['profile_sha256'])
M=kin.model;D=mujoco.MjData(M);D.qpos[:]=kin.data.qpos[:]
# Only the local scratch state is used for distances. No production geometry changes.
which={'B2':'brown_pawn_b1','C2':'brown_pawn_c2','D2':'brown_pawn_d1','E2':'brown_pawn_e2'}
parts={}
for sq,body in which.items():
    start=int(M.joint(body+'_free').qposadr[0])
    D.qpos[start:start+3]=cal.intersect_board('logitech_overhead',data['pieces'][sq]['base_estimate_px'])
    parts[sq]=np.flatnonzero(M.geom_bodyid==M.body(body).id)
jaw=[g for g in kin.route.collision_geoms if M.geom_bodyid[g] in kin._jaw_bodies]
def measure(case,center,z):
    p=np.array([*case[:2],cal.board_top_z_m+z])
    pre=solve_pinch_ik(kin,p+[0,0,.044],seed_deg=[-25.,-16.,22.,70.,-15.,26.],pitch_deg=21.,pinch_ref_grip_pct=center,gripper_pct=center)
    q=solve_pinch_ik(kin,p,seed_deg=pre,pitch_deg=10.,pinch_ref_grip_pct=center,gripper_pct=center)
    seq=compile_trajectory(pre,[Waypoint('descend',q,max_speed_deg_s=11.)])
    record={}
    for i,pose in enumerate(seq['q_des']):
        kin._set_pose(pose)
        D.qpos[kin.addresses]=kin.data.qpos[kin.addresses]
        mujoco.mj_forward(M,D)
        for sq,pg in parts.items():
            gap,g,j=min((mujoco.mj_geomDistance(M,D,g,j,.15,None)*1000,g,j)
                  for g in jaw for j in pg if np.linalg.norm(D.geom_xpos[g]-D.geom_xpos[j]) < .15+M.geom_rbound[g]+M.geom_rbound[j])
            h=record.setdefault(sq,dict(min_gap_mm=150,first_touch=None))
            if gap<h['min_gap_mm']:h.update(min_gap_mm=round(gap,3),jaw_geom=int(g),pawn_geom=int(j))
            if gap<=0 and h['first_touch'] is None:h['first_touch']=i
    tip=kin.fk(q)
    close=kin.fk(q[:5]+[6.])
    def mid(fk):return (np.array(fk['fixed_tip_xyz_m'])+np.array(fk['moving_tip_xyz_m']))/2
    gap=1000*np.linalg.norm(mid(tip)-mid(close))
    return dict(aperture_mm=tip['jaw_aperture_mm'],centering_shift_mm=gap,open_center_err_mm=1000*np.linalg.norm(mid(tip)-p),samples=len(seq['q_des']),pawn_gaps=record)

results=[]
for opening in [26.,34.,42.]:
    for z in [.008,.018,.024]:
        metrics={k:measure(pt,opening,z) for k,pt in [('overhead',calcs['overhead_body_m']),('stereo',calcs['stereo_body_m']),('foot',data['base_estimate_m'])]}
        res=dict(aperture_mm=round(metrics['foot']['aperture_mm'],2),tip_above_camera_plane_mm=z*1000,
            worst_target=min(m['pawn_gaps']['C2']['min_gap_mm'] for m in metrics.values()),
            worst_neighbor=min(m['pawn_gaps'][sq]['min_gap_mm'] for m in metrics.values() for sq in ['B2','D2','E2']))
        print(res,flush=True)
        results.append(dict(summary=res,estimates=metrics))
        (root/'envelopes.json').write_text(json.dumps(dict(proof_class='simulation only',hardware_authority=False,source=s['observed_utc'],scope='Exploratory open-jaw static distance sampling only at 3 targeting estimates. Same four approximate pawn bases in every scenario. No collision or grasp guarantee, wrist camera not modeled, no route authorization.',scenarios=results),indent=2))
