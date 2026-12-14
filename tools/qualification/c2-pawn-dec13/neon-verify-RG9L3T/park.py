"""Replay the saved endpoint through the current planner only. No device or gateway."""
from pathlib import Path
import copy, json, serial, hashlib
def forbidden(*args, **kwargs):
    raise AssertionError("No device access")
serial.Serial.open = forbidden
from sim2claw import robot_bench as b
out=Path(__file__).resolve().parent
rows_file=out.parents[1]/"folded-start-fix-dec13/stage2_live/telemetry.jsonl"
rows=[json.loads(line) for line in rows_file.read_text().splitlines()][-20:]
pre=json.loads((out.parent/'live-preflight-214613-S65uPv/preflight.json').read_text())
cal=b.load_calibration()
lo,hi=b.calibrated_bounds_units(cal)
route=b.SyncRoute(pre["follower_profile"])
def check(rs):
    d=b.plan_terminal_goal_alignment(rs, rows[-1]["desired_deg"], cal, lower=lo,upper=hi,route=route,last_cmd=rows[-1]["command_deg"])
    return {k:d.get(k) for k in ('eligible','reason','residual_counts_before','before_command_raw','target_raw','verified')}
cases={"recorded":check(rows)}
for key in ('drift','short','duplicate_time','gap','latched','unrelated_hold','nan'):
    rs=copy.deepcopy(rows)
    if key=='drift':rs[-2]['measured_deg'][5]+=0.65
    if key=='short':rs=rs[-3:]
    if key=='duplicate_time':rs[-1]['host_monotonic_s']=rs[-2]['host_monotonic_s']
    if key=='gap':rs[-1]['host_monotonic_s']+=0.2
    if key=='latched':rs[-1]['latched_grip_pct']=1.65
    if key=='unrelated_hold':
        for r in rs:r['phase']='closed_grip_hold'
    if key=='nan':rs[-1]['measured_deg'][5]=float('nan')
    cases[key]=check(rs)
print(cases['recorded'])
for key, case in cases.items():
    print(key,case['eligible'],case['reason'])
data=dict(proof_class="offline terminal planning only",hardware_authority=False,source=str(rows_file),source_sha256=hashlib.sha256(rows_file.read_bytes()).hexdigest(),bench_sha256=hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest(),cases=cases)
(out/'park.json').write_text(json.dumps(data,indent=2))

