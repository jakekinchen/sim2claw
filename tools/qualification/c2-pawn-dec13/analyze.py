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

from sim2claw.neon_board_pawn import CHECK, GRID
import sys
cv2.setNumThreads(2)
# Approximate grid crossings from this capture. Use the established held-out split.
grid=np.float32([[[779,448],[886,441],[991,431]],[[766,376],[869,369],[969,362]],[[754,307],[853,303],[949,297]],[[743,246],[838,241],[930,237]],[[732,190],[824,186],[914,183]],[[724,138],[812,135],[898,133]]]).reshape(-1,1,2)
def measure(a,b):
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    points=cv2.cornerSubPix(gray,grid.copy(),(8,8),(-1,-1),(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))[:,0]
    contrasts=[]
    for (x,y),(i,j) in zip(points.round().astype(int),GRID):
        def patch(dx,dy):
            return float(np.median(gray[y+dy-2:y+dy+3,x+dx-2:x+dx+3]))
        pair=[patch(-12,-9),patch(12,9)]
        other=[patch(12,-9),patch(-12,9)]
        if (i+j)%2:pair,other=other,pair
        contrasts.append(min(pair)-max(other))
    train=np.ones(len(GRID),bool);train[CHECK]=False
    H,_=cv2.findHomography(GRID[train],points[train],0)
    def xy(p,m=H):return cv2.perspectiveTransform(np.float64(p).reshape(1,-1,2),m)[0]
    err=np.linalg.norm(xy(GRID[CHECK])-points[CHECK],axis=1)
    binary=((gray<48)&(a.max(2)<65)).astype(np.uint8)*255
    for op,w in [(cv2.MORPH_OPEN,7),(cv2.MORPH_CLOSE,9)]:
        binary=cv2.morphologyEx(binary,op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(w,w)))
    _,lab,stats,uv=cv2.connectedComponentsWithStats(binary)
    pieces={}
    for k,(x,y,w,h,area) in enumerate(stats):
        if w>120 or h>140 or h<50 or area<450 or area>9000:continue
        bottom=np.where(lab[y+h-12:y+h,x:x+w]==k)[1]
        foot=[float(x+np.median(bottom)),float(y+h-1-.3*w)]
        file,rank=xy(foot,np.linalg.inv(H))[0]
        if not (0<file<5 and 1<rank<2): continue
        name=chr(65+int(file))+str(int(rank+1))
        assert name not in pieces
        pieces[name]=dict(full_area=int(area),uv=uv[k].tolist(),base_estimate_px=foot,grid_estimate=[file,rank])
    p=pieces['C2']
    ref=cal.intersect_board('logitech_overhead',p['uv'],height_above_board_m=.016)
    foot3=cal.intersect_board('logitech_overhead',p['base_estimate_px'])
    import inspect
    diag=[]
    options={"diagnostics":diag} if "diagnostics" in inspect.signature(detect_dark_pawns_epipolar).parameters else {}
    detected=detect_dark_pawns_epipolar(a,b,cal,**options)
    selected=[q for q in detected if np.linalg.norm(np.subtract(q['uv_overhead'],p['uv']))<45]
    assert len(selected)<=1
    return dict(min_contrast=min(contrasts),heldout_max_px=max(err),pieces=pieces,c2_diagnostics=[q for q in diag if np.linalg.norm(np.subtract(q["uv_overhead"],p["uv"]))<45],
        projected_square_center=xy([2.5,1.5])[0].tolist(),detected=selected,
        full_body_estimate_m=ref.tolist(),base_estimate_m=foot3.tolist(),
        body_to_base_xy_difference_mm=1000*np.linalg.norm(ref[:2]-foot3[:2]),
        estimate_to_body_xy_difference_mm=1000*np.linalg.norm(ref[:2]-selected[0]['xyz_grasp_m'][:2]) if selected else None)
def frames(cam,idxs):
    cap=cv2.VideoCapture(str(frame/'camera_snap'/cam/'video.mov'))
    keep={}
    for i in range(max(idxs)+1):
        ok,im=cap.read()
        assert ok
        if i in idxs:keep[i]=im if cam=='logitech_overhead' else cv2.rotate(im,cv2.ROTATE_180)
    cap.release()
    return keep
def times(cam):
    return np.array([json.loads(l)['host_monotonic_s'] for l in (frame/'camera_snap'/cam/'frames.jsonl').read_text().splitlines()])
ta=times('logitech_overhead');tb=times('innomaker_833')
ids=np.linspace(len(ta)-60,len(ta)-1,12).round().astype(int).tolist()
js=[int(np.argmin(abs(tb-ta[i]))) for i in ids]
left=frames('logitech_overhead',ids);right=frames('innomaker_833',js)
data=[dict(overhead_frame=i,side_frame=j,delta_ms=1000*(tb[j]-ta[i]),**measure(left[i],right[j])) for i,j in zip(ids,js)]
print('jpeg:',measure(a,b))
for row in data:print(row['overhead_frame'],round(row['min_contrast'],1),round(row['heldout_max_px'],1),row['pieces']['C2']['full_area'],[x['area_ov'] for x in row['detected']],row['estimate_to_body_xy_difference_mm'])
(root/(sys.argv[1]+'.json')).write_text(json.dumps(dict(proof='offline camera analysis, board coordinates estimated, no movement authority',jpeg=measure(a,b),frames=data),indent=2))
