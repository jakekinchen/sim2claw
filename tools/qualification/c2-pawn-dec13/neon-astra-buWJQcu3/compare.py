"""Offline register comparison and simulated geometry only."""
import serial, json, hashlib, os, time
from datetime import UTC,datetime
from pathlib import Path
from copy import deepcopy
attempts=[]
def deny(*args,**kwargs):
    attempts.append(True)
    raise AssertionError("serial disabled in simulation")
serial.Serial.open=deny
start=datetime.now(UTC).isoformat()
from sim2claw.digital_follower import preview_power_transition
from sim2claw.robot_bench import DEFAULT_CALIBRATION_PATH
from sim2claw import paths
out=Path(__file__).resolve().parent
base=out.parent/"live-preflight-214613-S65uPv"
def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):
    with (out/name).open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False,default=lambda x:x.item())
        f.write("\n")
e=load(out/"physical.json")
assert e["stage"]=="complete" and e["released"]["monotonic_ns"] < time.monotonic_ns() and e["pid"]!=os.getpid()
before=load(out/"before.json")
assert all(sha(p)==h for p,h in before["module_sha256"].items())
assert all(sha(base/p)==h for p,h in before["baseline_sha256"].items())
rec,prior,hist=[load(base/f) for f in ("receipt.json","preflight.json","comparison.json")]
b=rec["before_passive"]
assert b==rec["after_passive"]==prior["passive"]
assert rec["completed_utc"]==hist["latest_live_preflight"]==prior["completed_utc"]
names=["passive_1","passive_2"]
keys=["raw","retained_goal_raw","torque","goal_feedback_raw"]
def diff(x,y):
    return [i-j for i,j in zip(x,y,strict=True)] if x is not None and y is not None else None
def residual(row): return diff(row.get("raw"),row.get("retained_goal_raw"))
def delta(row,ref):
    return {**{k:diff(row.get(k),ref.get(k)) for k in keys},
            "raw_minus_retained_goal_raw":diff(residual(row),residual(ref))}
def valid(row):
    return all(isinstance(row.get(k),list) and len(row[k])==6 and all(type(v) is int and 0<=v<=4095 for v in row[k])
               for k in keys[:3]) and row["torque"]==[0]*6 and row["all_six_torque_off"] is True
e["raw_minus_retained_goal_raw"]={k:residual(e[k]) for k in names}
e["stationarity_delta_2_minus_1"]=d=delta(e["passive_2"],e["passive_1"])
e["inter_read_wait_s"]=(e["timing"]["passive_2"]["start"]["monotonic_ns"]-e["timing"]["passive_1"]["end"]["monotonic_ns"])/1e9
e["stationarity_criterion_met"]=(all(valid(e[k]) for k in names) and max(map(abs,d["raw"]))<=1 and d["retained_goal_raw"]==[0]*6)
e["observed_fields"]={k:{f:e[k].get(f) for f in ("register_writes_sent","motion_commands_sent","goal_feedback_raw","diagnostics")} for k in names}
previews={k:preview_power_transition(deepcopy(e[k]),e["profile"],DEFAULT_CALIBRATION_PATH) for k in names}
previous=preview_power_transition(deepcopy(b),prior["follower_profile"],DEFAULT_CALIBRATION_PATH)
def margin(q):return (q.get("housing") or {}).get("guard_margin_mm")
assert all(q["hardware_authority"] is False and q["proof_class"]=="simulation" for q in [previous,*previews.values()])
e["preview_power_transition"]=previews["passive_1"]
e["preview_power_transition_passive_2"]=previews["passive_2"]
e["simulation_run"]=dict(started_utc=start,completed_utc=datetime.now(UTC).isoformat(),pid=os.getpid(),serial_open_attempts=len(attempts),
    script_sha256=sha(__file__),file_sha256={str(p):sha(p) for p in (DEFAULT_CALIBRATION_PATH,paths.DEFAULT_CAPTURE_CONFIG,paths.DEFAULT_SO101_MASS_PROFILE,paths.SO101_MODEL_PATH) if p and Path(p).is_file()})
comparison=dict(proof_class="physical_read_only",hardware_authority=False,joints=e["joints"],
    baseline=dict(directory=str(base),completed_utc=rec["completed_utc"],profile=prior["follower_profile"],
        passive=b,raw_minus_retained_goal_raw=residual(b),receipt_before_after_and_preflight_identical=True,
        comparison_timestamp_matches=True,errors=hist["issue"],sha256=before["baseline_sha256"]),
    profile_matches=prior["follower_profile"]==e["profile"],direction="fresh minus 21:46 Central baseline",
    delta={k:delta(e[k],b) for k in names},unchanged=all(e[k]==b for k in names),
    guard_margin_mm=dict(proof_class="simulation",hardware_authority=False,
        baseline_recorded=None,baseline_recomputed=margin(previous),
        method="No historical margin in the three baseline files. All three observations evaluated offline using current code and their recorded profiles.",
        fresh={k:margin(previews[k]) for k in names},
        delta={k:margin(previews[k])-margin(previous) if None not in (margin(previews[k]),margin(previous)) else None for k in names},
        baseline_preview=previous))
assert serial.Serial.open is deny and not attempts
save("preflight.json",e)
save("comparison.json",comparison)
print(json.dumps({k:comparison[k] for k in ("unchanged","profile_matches","delta","guard_margin_mm")},indent=2,default=lambda x:x.item()))
print(e["simulation_run"],e["inter_read_wait_s"],e["stationarity_criterion_met"])
