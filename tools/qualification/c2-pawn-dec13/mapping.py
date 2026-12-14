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

from sim2claw.robot_bench import RobotKinematics
from sim2claw.scene import board_square_center
kin=RobotKinematics(s['profile_sha256'])
M,D=kin.model,kin.data
observed=json.loads((root/'replay.json').read_text())['jpeg']
result={"proof_class":"offline comparison, camera projection is an estimate", "hardware_authority":False,"model":{}, "observed":{}}
for i in range(M.nbody):
 n=M.body(i).name
 if not n.startswith("brown_pawn"):continue
 p=D.xpos[i].copy()
 p[2]=kin.board_top_z_m
 result["model"][n]=dict(xy_mm=(p[:2]*1000).tolist(),predicted_base_px=cal.project('logitech_overhead',p).tolist())
for sq,record in observed['pieces'].items():
 xy=cal.intersect_board('logitech_overhead',record['base_estimate_px'])[:2]*1000
 by_dist=sorted((float(np.linalg.norm(xy-v['xy_mm'])),k) for k,v in result['model'].items())
 result['observed'][sq]=dict(camera_estimate_xy_mm=xy.tolist(),observed_base_px=record['base_estimate_px'],nearest_in_model=by_dist[:2])
print(json.dumps(result,indent=1)[:2400])
(root/'mapping.json').write_text(json.dumps(result,indent=2))
