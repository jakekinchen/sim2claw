"""Retrospective overhead template consistency check, development only. File video only.
Run via uv run --locked --offline --no-sync python -B from repo root with this file.
"""
import json, hashlib
from pathlib import Path
import cv2, numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]/'neon-ready-to-run'
data=json.loads((root/'multi_square_campaign_dec14/campaign_summary.json').read_text())['runs'][1:]
out={'proof_class':'offline_replay','hardware_authority':False,'note':'Uses future still as template. Pixel shifts only. Occlusion and case selection preclude causal or metric inference.', 'runs':[]}
for run,(u,v) in zip(data,[(938,396),(839,494),(1052,467)],strict=True):
 rd=Path(run['dir'])
 cam=Path(json.loads((rd/'receipt.json').read_text())['camera_bundle'])/'logitech_overhead'
 video=cam/'video.mov'
 assert video.is_file()
 still=cv2.imread(str(cam/'latest.jpg'),0)
 times=[json.loads(s) for s in (cam/'frames.jsonl').read_text().splitlines()]
 events=[json.loads(s) for s in (rd/'telemetry.jsonl').read_text().splitlines()]
 t0=next(i['host_monotonic_s'] for i in events if i['phase']=='release_open')
 phases=['lower_to_place_hold','release_open','release_open_hold','retreat_up','retreat_up_hold']
 cap=cv2.VideoCapture(str(video.resolve()),cv2.CAP_FFMPEG)
 assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(times)
 first=next(i['frame'] for i in times if i['source_pts_s']>=t0-.5)
 cap.set(cv2.CAP_PROP_POS_FRAMES,first)
 samples=[]
 for idx in range(first,len(times)):
  s=times[idx]
  if s['source_pts_s']>t0+5.6:break
  ok,img=cap.read()
  assert ok and s['frame']==idx and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==idx+1
  gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
  phase=next(i['phase'] for i in reversed(events) if i['host_monotonic_s']<=s['source_pts_s'])
  if phase not in phases:continue
  matches=[]
  for w,h in [(27,12),(21,8)]:
   y=v-h-4
   tpl=still[y:v+6,u-w:u+w]
   search=gray[y-24:v+6+24,u-w-24:u+w+24]
   res=cv2.matchTemplate(search,tpl,cv2.TM_CCOEFF_NORMED)
   _,peak,_,(x1,y1)=cv2.minMaxLoc(res)
   matches.append([x1-24,y1-24,round(peak,4)])
  a,b=matches
  valid=min(a[2],b[2])>=.90 and max(abs(a[0]-b[0]),abs(a[1]-b[1]))<=1 and max(abs(z) for z in a[:2]+b[:2])<24
  samples.append(dict(frame=idx,phase=phase,pts_rel_release_ms=round(1000*(s['source_pts_s']-t0)),matches=matches,consistent=valid))
 cap.release()
 summary={}
 for ph in phases:
  group=[s for s in samples if s['phase']==ph]
  good=[s['matches'][0][:2] for s in group if s['consistent']]
  summary[ph]=dict(n=len(group),usable=len(good),median_px=np.median(good,axis=0).tolist() if good else None,range_px=[np.min(good,axis=0).tolist(),np.max(good,axis=0).tolist()] if good else None)
 print(run['place'],summary)
 out['runs'].append(dict(target=run['place'],bundle=cam.parent.name,template_location=[u,v],summary=summary,samples=samples))
(here/'release.json').write_text(json.dumps(out,indent=1)+'\n')
