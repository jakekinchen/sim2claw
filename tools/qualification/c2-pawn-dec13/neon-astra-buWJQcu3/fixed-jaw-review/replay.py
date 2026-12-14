"""From sim2claw root use ~/.local/bin/training-ram run --gib 2 -- uv run --locked --offline --no-sync python -B runs/qualification/c2-pawn-dec13/neon-astra-buWJQcu3/fixed-jaw-review/replay.py
No real I/O beyond saved files and report. No controller instantiation.
"""
import hashlib, json
from pathlib import Path
import serial, cv2
def blocked(*a,**k):
    raise AssertionError("offline geometry only")
serial.Serial.open=blocked
cv2.VideoCapture=blocked
import numpy as np
from sim2claw import robot_bench as bench
bench.SO101PhysicalGateway=bench.Capture=bench.read_follower_passive=blocked
bench.follower_endpoint=lambda:('/dev/fake','offline')
out=Path(__file__).resolve().parent
root=out.parents[1]/'neon-ready-to-run'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
calpath=Path('runs/sync-button/calibration/bench_cameras_v1.json')
manifest=json.loads((root/'precision_campaign_dec14/frozen_protocol_manifest.json').read_text())
assert sha(calpath)==manifest['active_daylight_calibration_sha256']
cal=json.loads(calpath.read_text())
grid=cal['board_grid']
axis=np.subtract(grid['d2_xy_m'],grid['c2_xy_m'])
axis/=np.linalg.norm(axis)
rank=np.array([axis[1],-axis[0]])
assert rank@np.subtract(grid['c2_xy_m'],grid['c1_xy_m'])>0
z=cal['board_top_z_m']
kin=bench.RobotKinematics(calibration={})
model=kin.model
idx=[model.geom('left_fixed_jaw_sph_tip'+str(i)).id for i in (1,2,3)]
mov=model.geom('left_moving_jaw_sph_tip1').id
def pose(q):
    kin._set_pose(q)
    xyz=kin.data.geom_xpos
    t=(xyz[idx[0]]-[0,0,z])*1000
    face=xyz[idx[1],:2]-xyz[idx[2],:2]
    angle=np.degrees(np.arctan2(face@rank,face@axis))
    opening=xyz[mov,:2]-xyz[idx[0],:2]
    return t, (angle+90)%180-90,opening/np.linalg.norm(opening)
def norm(v):return np.linalg.norm(v,axis=-1)
report={'proof_class':'offline_replay','hardware_authority':False,
 'limitations':'Modeled bare fixed tip1 sphere center from joint samples, not measured pad surface, clearance or physical XY error. File axis is local C2 to D2 from saved camera calibration. Depth relative to camera board plane. No intersample guarantee or time lag correction.',
 'source_sha256':{str(f):sha(f) for f in [calpath,Path(__file__),Path('src/sim2claw/robot_bench.py'),Path('src/sim2claw/bench_closed_loop.py'),Path('src/sim2claw/sync_route.py'),Path('src/sim2claw/bench_vision_adapt.py')]},
 'board_top_z_mm_camera':z*1000,'board_top_z_mm_model':kin.board_top_z_m*1000,'axis_world_xy':axis.tolist(),'trials':[]}
for a in json.loads((root/'multi_square_campaign_dec14/campaign_summary.json').read_text())['runs'][1:]:
    d=Path(a['dir'])
    receipt=json.loads((d/'receipt.json').read_text())
    seq=[json.loads(s) for s in (d/'telemetry.jsonl').read_text().splitlines()]
    def last(ph):return [s for s in seq if s['phase']==ph][-1]
    seq=[last('pre_grasp_open_a0_hold')]+[s for s in seq if s['phase']=='descend_a0']+[last('descend_a0_hold')]
    r=dict(src=a['pick'],dst=a['place'],dir=str(d),telemetry_sha256=sha(d/'telemetry.jsonl'),receipt_sha256=sha(d/'receipt.json'),vision_height_mm=receipt['servo_events'][0]['est_height_mm'])
    samples=[]
    for key in ('desired_deg','measured_deg'):
        line=[pose(t[key]) for t in seq]
        v=np.stack([t[0] for t in line])
        samples.append(v)
        xy=v[:,:2]
        u=line[-1][2]
        near=(v[:,2]<=35)
        f=norm(xy-xy[0])
        r[key]=dict(open_z_mm=v[0,2],end_z_mm=v[-1,2],open_to_end_xy_mm=norm(xy[-1]-xy[0]),peak_xy_from_open_mm=f.max(),xy_span_below_35mm=norm(xy[near,None,:]-xy[near]).max(),fixed_edge_vs_file_deg_open=line[0][1],fixed_edge_vs_file_deg_end=line[-1][1],end_opening_direction_file_rank=[u@axis,u@rank])
    diff=samples[1]-samples[0]
    r['end_tip_xy_tracking_mm']=norm(diff[-1,:2])
    r['end_tip_z_tracking_mm']=diff[-1,2]
    r['end_tip_tracking_toward_moving_jaw_mm']=diff[-1,:2]@u
    r['peak_xy_same_sample_tracking_mm']=norm(diff[:,:2]).max()
    r['samples']=[dict(phase=t['phase'],step=t['step'],s=t['host_monotonic_s'],desired_tip_mm=p.tolist(),encoder_tip_mm=m.tolist()) for t,p,m in zip(seq,*samples)]
    report['trials'].append(r)
    print(json.dumps({k:v for k,v in r.items() if k!='samples'}))
(out/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
