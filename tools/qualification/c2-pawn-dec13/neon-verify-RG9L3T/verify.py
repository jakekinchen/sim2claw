import json,hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
def read(filename):return json.loads((out/(filename+'.json')).read_text())
def sha(n):return hashlib.sha256(Path('src/sim2claw',n+'.py').read_bytes()).hexdigest()
before, after=read("before"),read("after")
park,cycles,masks,late,age = (read(n) for n in ["park","cycles","masks","late","age"])
for n,h in after['sha256'].items():assert sha(n)==h,n
for n,h in cycles['sha256'].items():assert sha(n.split('.')[-1])==h,n
assert sha('physical_gateway')==masks['sha256']
assert sha('robot_bench')==park['bench_sha256']
r=cycles['results']
stop="reached inert gateway boundary"
def admission(v):
    return [k for k,o in v.items() if o==stop]
assert admission(before["cases"]["recorded"])==["waypoints"]
for k,v in after['cases'].items():
    assert sorted(admission(v))==(['pickup','waypoints'] if k in ('exact','in_band') else []),k
assert park['cases']['recorded']['eligible']
assert park['cases']['recorded']['residual_counts_before']==[-1,1,-1,5,6,8]
assert all(not d['eligible'] for k,d in park['cases'].items() if k!='recorded')
assert not r[0]['actions'] and not r[0]['passed']
for x in r:
    assert x['after']['all_six_torque_off']
    if x['label']=='closed_grip':
        assert not (x['park'] or {}).get("attempted")
        assert x['after']['retained_goal_raw'][5]==2043
    elif x['simulated_release_drift']>0 or not x['align_requested'] or x is r[0]:
        assert not x['passed'] and not x['admission'],x
    else:
        assert x['passed'] and x['admission'] and x['park']['verified'] and x['after']['raw']==x['after']['retained_goal_raw'],x
assert len(r)==13 and len([x for x in r if x['passed'] and not x['explicit_recovery']])==7
m=masks['masks']
assert len(m)==64 and len([x for x in m if x['errored'] and x['enables']==0])==62
assert all(x['disabled'] and x['disconnected'] for x in m+masks['faults'])
assert len(masks['faults'])==9 and all(x['errored'] and x['enables']==0 for x in masks['faults'])
assert all(x['fault_injected'] and x['errored'] and x['enables']==0 and x['disabled'] and x['disconnected'] for x in late['results'])
assert read("dispatch-age")["result"]["delayed_dispatches"]==0
assert age['result']['delayed_dispatches']==0
print("All admission, parking, cycle, partial, delayed activation, drift, freshness and reply-loss checks passed.")

