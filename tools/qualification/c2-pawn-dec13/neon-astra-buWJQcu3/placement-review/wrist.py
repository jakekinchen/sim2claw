"""Development diagnostic only. Pixel movements of the outer dark silhouette relative to a nearby board crossing. Fixed sections chosen by inspecting the three wrist movies, not held-out."""
from pathlib import Path
import json,cv2,numpy as np
d=Path(__file__).resolve().parent
runs=json.loads((d/'check.json').read_text())['runs']
base=Path('runs/sync-button/recordings')
out={'proof_class':'offline_replay','hardware_authority':False,'units':'pixels at 576x324, positive image right','results':{}}
for r in runs:
 sq=r['target']
 x,y={'C2':(325,189),'D1':(301,224),'B1':(325,184)}[sq]
 f=base/r['bundle']/'innomaker_312'
 t0={'C2':446804.917,'D1':446893.978,'B1':446999.528}[sq]
 idx=[json.loads(i) for i in (f/'frames.jsonl').read_text().splitlines()]
 assert (f/'video.mov').is_file()
 cap=cv2.VideoCapture(str((f/'video.mov').resolve()),cv2.CAP_FFMPEG)
 assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(idx)
 i0=next(i['frame'] for i in idx if i['source_pts_s']>=t0-.18)
 cap.set(cv2.CAP_PROP_POS_FRAMES,i0)
 result=[]
 for i in range(i0,len(idx)):
  dt=idx[i]['source_pts_s']-t0
  if dt>2.47:break
  ok,img=cap.read()
  assert ok and idx[i]['frame']==i and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==i+1
  gray=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(576,324),interpolation=cv2.INTER_AREA)
  if i==i0: tpl=gray[y-14:y+15,x-14:x+15]
  _,c,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(gray[y-30:y+31,x-30:x+31],tpl,cv2.TM_CCOEFF_NORMED))
  du,dv=u-16,v-16
  edges=[]
  for threshold in (75,95,115):
   segment=gray[173:190,201:285]<threshold
   edge=np.where(segment.any(axis=1),284-segment[:,::-1].argmax(axis=1),np.nan)
   med=np.nanmedian(edge)
   assert np.isfinite(med) and med<284 and c>.85
   edges.append(float(med)-du)
  result.append(dict(t=round(dt,3),board_motion=[du,dv],corr=round(c,3),x_minus_board_motion=edges))
 cap.release()
 def delta(lo,hi):
  return np.median([j['x_minus_board_motion'] for j in result if lo<j['t']<hi],axis=0)
 change=(delta(2.25,2.47)-delta(-.2,0)).tolist()
 out['results'][sq]=dict(roi_center=[x,y],relative_edge_change_px=change,trace=result)
 print(sq,change,'min correlation',min(j['corr'] for j in result),'sampled trace',[(j['t'],j['board_motion'],j['x_minus_board_motion'][1]) for j in result[::10]])
(d/'wrist.json').write_text(json.dumps(out,indent=1)+'\n')
