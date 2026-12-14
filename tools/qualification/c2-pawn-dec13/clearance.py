"""Pure kinematic reach review, never exports a motion plan or opens a device."""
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

from tempfile import TemporaryDirectory
from contextlib import nullcontext
from sim2claw.bench_closed_loop import solve_pinch_ik,LiveSession,PhysicalGatewayError
from sim2claw.robot_bench import RobotKinematics, preview_plan, Waypoint,DEFAULT_CALIBRATION_PATH
import hashlib,mujoco
assert hashlib.sha256(DEFAULT_CALIBRATION_PATH.read_bytes()).hexdigest()==s['profile_sha256']
with TemporaryDirectory() as tmp:
    try:
        with LiveSession(Path(tmp),endpoint_fn=lambda:('fixture',s['profile_sha256']),
                exclusive_ctx=nullcontext,passive_fn=lambda _:s['passive'],record_cameras=False,
                gateway_factory=deny,capture_factory=deny,use_sysid_v2=False):
            raise AssertionError('unexpected readiness')
    except PhysicalGatewayError as e:
        reason=str(e)
    assert reason==s['startup_assessment']['issue']
j=json.loads((root/'replay.json').read_text())
d=j['jpeg']['c2_diagnostics'][0]
kin=RobotKinematics(s['profile_sha256'])
M=kin.model;D=kin.data
def bottom(g):
    z=D.geom_xpos[g,2];axis=D.geom_xmat[g].reshape(3,3)[2];kind=M.geom_type[g];dims=M.geom_size[g]
    if kind==mujoco.mjtGeom.mjGEOM_SPHERE: return z-dims[0]
    if kind==mujoco.mjtGeom.mjGEOM_CAPSULE: return z-dims[0]-abs(axis[2])*dims[1]
    if kind==mujoco.mjtGeom.mjGEOM_BOX: return z-abs(axis)@dims
    if kind==mujoco.mjtGeom.mjGEOM_MESH:
        mid=M.geom_dataid[g]; k=M.mesh_vertadr[mid]
        return z+min(M.mesh_vert[k:k+M.mesh_vertnum[mid]]@axis)
    raise ValueError(str(kind))
def run(xy,grasp_height):
    p=np.array([*xy,grasp_height+.008])
    pre=solve_pinch_ik(kin,p+[0,0,.044],seed_deg=[-25.,-16.,22.,70.,-15.,26.],pitch_deg=21.)
    q=solve_pinch_ik(kin,p,seed_deg=pre,pitch_deg=10.)
    qpinch=q[:5]+[6.]
    fk=kin.fk(qpinch)
    center=.5*(np.array(fk['fixed_tip_xyz_m'])+fk['moving_tip_xyz_m'])
    # Replay the open approach and the jaw arc in the absence of an object.
    parts=[Waypoint('unfold',[-10.,-52.,50.,-15.,-35.,26.],max_speed_deg_s=24.),
           Waypoint('approach',pre,max_speed_deg_s=20.),Waypoint('descend',q,max_speed_deg_s=11.),
           Waypoint('jaw_arc',q[:5]+[0.],max_speed_deg_s=12.,max_gripper_speed_pct_s=10.)]
    v=preview_plan(s['q_deg'],parts,follower_profile=s['profile_sha256'])
    series=v['compiled']
    minimum={}
    for angles,label in zip(series['q_des'],series['labels']):
        if label=='start':continue
        kin._set_pose(angles)
        h,g=min((bottom(k),k) for k in kin.route.collision_geoms if M.geom_bodyid[k] in kin._jaw_bodies)
        if label not in minimum or h<minimum[label][0]:minimum[label]=(h,g)
    a={k:dict(geom=M.geom(g).name or int(g),gap_to_camera_plane_mm=round(1000*(h-cal.board_top_z_m),3),
        gap_to_twin_plane_mm=round(1000*(h-kin.board_top_z_m),3)) for k,(h,g) in minimum.items()}
    return dict(ik_miss_mm=round(1000*float(np.linalg.norm(center-p)),3),trajectory_check=v['ok'],
                violations=v['violations'][:2],jaw_lower_envelope=a)
r=dict(proof_class='offline replay and simulation only',hardware_authority=False,source=s['observed_utc'],preflight_refusal=reason,
       board_camera_estimate_mm=1000*cal.board_top_z_m,board_sim_mm=1000*kin.board_top_z_m,assumptions='kinematic samples only, static horizontal planes, modeled collision surfaces, no contact response, no cable or camera mount clearance claim',
       results={})
for scenario,pnt,z in [('overhead',d['overhead_body_m'],cal.board_top_z_m),('stereo',d['stereo_body_m'],cal.board_top_z_m),('twin_z_sensitivity',d['overhead_body_m'],kin.board_top_z_m)]:
    try:r['results'][scenario]=run(pnt[:2],z)
    except Exception as e:r['results'][scenario]=dict(error=str(e))
    print(scenario, r['results'][scenario],flush=True)
(root/'clearance.json').write_text(json.dumps(r,indent=2))
