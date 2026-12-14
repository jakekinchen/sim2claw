"""Independent retrospective sensitivity analysis. Saved files only. From sim2claw root:
uv run --locked --offline --no-sync python -B runs/qualification/c2-pawn-dec13/neon-astra-buWJQcu3/placement-review/check.py
"""
from pathlib import Path
import json, hashlib
import numpy as np
import cv2
from scipy.optimize import least_squares
here=Path(__file__).resolve().parent
root=here.parents[1]/'neon-ready-to-run'
meta=root/'multi_square_campaign_dec14/campaign_summary.json'
runs=json.loads(meta.read_bytes())['runs'][1:]
# Manual TL TR BR BL approximate boundary pixels in the final overhead image.
# Camera file direction points LEFT, rank direction points UP. Local projective fits.
seeds={'C2':[[869,367],[970,362],[993,433],[888,442]],'D1':[[779,449],[888,442],[906,514],[792,526]],'B1':[[993,433],[1094,424],[1121,493],[1014,504]]}
corners=np.float32([[.5,.5],[-.5,.5],[-.5,-.5],[.5,-.5]])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def measure(gray,sq,threshold,pitch,radius,refine):
 pts=np.float32(seeds[sq])
 if refine:
  cv2.cornerSubPix(gray,pts,(5,5),(-1,-1),(3,30,.01))
 H=cv2.getPerspectiveTransform(pts,corners)
 cu,cv=np.rint(pts.mean(axis=0)).astype(int)
 # Isolate the lower silhouette of the dark pawn against the light target square.
 # Accept a component crossing its central region, then fit to the visible front arc.
 crop=gray[cv-37:cv+31,cu-41:cu+41]
 n,labels,stats,centroids=cv2.connectedComponentsWithStats(np.uint8(crop<threshold))
 good=[i for i in range(1,n) if stats[i,4]>500 and abs(centroids[i,0]-41)<26 and 32<=stats[i,2]<=60]
 assert len(good)==1,(sq,threshold,stats)
 y,x=np.where(labels==good[0])
 assert y.max()<crop.shape[0]-1
 uv=np.float32([[i+cu-41,y[x==i].max()+cv-37+.5] for i in np.unique(x)])
 uv=uv[uv[:,1]>=uv[:,1].max()-12]
 xy=cv2.perspectiveTransform(uv[None],H)[0]*pitch
 def resid(z):return np.linalg.norm(xy-z,axis=1)-radius
 res=least_squares(resid,[np.median(xy[:,0]),min(xy[:,1])+radius],loss='soft_l1',f_scale=.4)
 assert res.success and len(xy)>22 and np.linalg.norm(res.x)<22
 return dict(file_rank_mm=res.x.round(3).tolist(),distance_mm=round(float(np.linalg.norm(res.x)),3),points=len(xy),arc_rms_mm=round(float(np.mean(res.fun**2)**.5),3),corners_px=pts.round(2).astype(float).round(2).tolist())
data=dict(proof_class='offline_replay',hardware_authority=False,summary_sha256=sha(meta),script_sha256=sha(Path(__file__)),assumptions='Same wood set as Gyroid ruler record assumed for sensitivity only. Manual seeds for these three light squares only. Repeated stills are not repeated trials. Host and PTS differences are timing proxies.',runs=[])
for k,row in enumerate(runs):
 rec=Path(row['dir'])/'receipt.json'
 r=json.loads(rec.read_bytes())
 p=Path(r['camera_bundle'])
 img=p/'logitech_overhead/latest.jpg'
 gray=cv2.imread(str(img),0)
 t={'target':row['place'],'bundle':p.name,'image_sha256':sha(img),'receipt_sha256':sha(rec),'camera_statistics':{},'observations':{},'campaign_signed_xy_mm':row['placed_dx_dy_mm'],'applied_command_shift_mm':np.round(1e3*(np.array(r['final_place_xyz_m'])-r['place_xyz_m'])[:2],3).tolist()}
 for cam in ('logitech_overhead','innomaker_833'):
  f=p/cam/'frames.jsonl'
  rows=[json.loads(v) for v in f.read_text().splitlines()]
  m=[(i['host_monotonic_s']-i['source_pts_s'])*1000 for i in rows]
  t['camera_statistics'][cam]=dict(n=len(rows),index_sha256=sha(f),host_minus_pts_ms_p05_median_p95=np.percentile(m,[5,50,95]).round(2).tolist())
 for placed in runs[:k+1]:
  sq=placed['place']
  obs=measure(gray,sq,70,[41.375,41],9.75,True)
  variants=[]
  obs['failed_variants']=[]
  from itertools import product
  for thr,pitch,rad,ref in product((55,70,85),([41.375,41],[39.73,39.73]),(8.5,9.75),(True,False)):
   try: variants.append(measure(gray,sq,thr,pitch,rad,ref)['distance_mm'])
   except AssertionError: obs['failed_variants'].append([thr,pitch,rad,ref])
  obs['accepted_variants']=len(variants)
  obs['sensitivity_min_max_mm']=[min(variants),max(variants)]
  t['observations'][sq]=obs
 data['runs'].append(t)
 print(row['place'], {a:{b:c for b,c in d.items() if b!='failed_variants'} for a,d in t['observations'].items()})
(here/'check.json').write_text(json.dumps(data,indent=2)+'\n')
