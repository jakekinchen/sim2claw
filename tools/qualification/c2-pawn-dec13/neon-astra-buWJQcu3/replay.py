"""Offline admission checks. The only endpoint is an in-memory copy of passive_1."""
import serial
serial_attempts=[]
def deny_open(*a,**k):
    serial_attempts.append(True)
    raise AssertionError("Serial access denied in offline replay")
serial.Serial.open=deny_open

from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, UTC
import hashlib, inspect, json, os, time
from pathlib import Path
from unittest.mock import Mock
def utc():return datetime.now(UTC).isoformat()
started=utc()
from sim2claw import robot_bench as wp, bench_closed_loop as cl, release_evidence as rel
out=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
e=load(out/"physical.json")
assert e["stage"]=="complete" and e["released"]["monotonic_ns"] < time.monotonic_ns() and e["pid"]!=os.getpid()
before=load(out/"before.json")
assert all(sha(p)==h for p,h in before["module_sha256"].items())
assert rel.RAW_TOLERANCE==6 and wp.evaluate_runner_startup is cl.evaluate_runner_startup
assert sha(wp.DEFAULT_CALIBRATION_PATH)==e["profile"]
assert not (out/"policy-eval.json").exists()
assert serial.Serial.open is deny_open
s=e["passive_1"]
def evaluate(row,sync=False):
    return wp.evaluate_runner_startup(deepcopy(row),sync_stale_goals=sync)
default=evaluate(s)
diagnostic=evaluate(s,True)
defaults={k:inspect.signature(fn).parameters["sync_stale_goals"].default for k,fn in
          [("waypoint",wp.execute_plan),("closed_loop",cl.LiveSession),("evaluator",wp.evaluate_runner_startup)]}
fakeport="memory://passive_1"
fields="startup_policy startup_assessment proof_class passed errors registration release release_issue".split()
class InertGateway(AssertionError): pass
def run(kind,row,parent):
    dest=parent/("replay_"+kind)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"OFFLINE_REPLAY.txt").write_text("Inert replay only. Any receipt proof class describes the controller path. Both passive banks are injected copies. No physical observation occurred here.\n")
    gateway=Mock(side_effect=InertGateway("Inert gateway boundary"))
    camera=Mock(side_effect=AssertionError("Camera boundary forbidden"))
    endpoint=Mock(return_value=(fakeport,e["profile"]))
    def snapshot(port):
        assert port==fakeport
        return deepcopy(row)
    copies=Mock(side_effect=snapshot)
    kw=dict(use_sysid_v2=False,record_cameras=False,endpoint_fn=endpoint,passive_fn=copies,
            gateway_factory=gateway,capture_factory=camera,exclusive_ctx=nullcontext)
    err=None
    receipt=None
    try:
        if kind=="waypoint":
            receipt=wp.execute_plan([],out_dir=dest,**kw)
        else:
            with cl.LiveSession(dest,**kw):
                raise AssertionError("Unexpected session entry")
    except Exception as exc:
        err=dict(type=type(exc).__name__,message=str(exc))
    file=dest/"receipt.json"
    raw=load(file) if file.is_file() else {}
    assert receipt is None or receipt==raw
    return {**{k:raw.get(k) for k in fields}, "missing_receipt_fields":[k for k in fields if k not in raw],
            "receipt_path":str(file.relative_to(out)) if raw else None,"receipt_sha256":sha(file) if raw else None,
            "exception":err,"endpoint_calls":endpoint.call_count,"injected_snapshot_calls":copies.call_count,
            "gateway_factory_calls":gateway.call_count,"capture_factory_calls":camera.call_count,
            "identical_injected_banks":raw.get("before_passive")==raw.get("after_passive")==row if raw else None,
            "reached_inert_gateway":gateway.call_count==1 and err is not None and err["type"]=="InertGateway"}
def runners(row,parent):
    return {name:run(name,row,parent) for name in ("waypoint","closed_loop")}
observed=runners(s,out)
def agrees(kind,r,policy):
    if r["capture_factory_calls"] or r["endpoint_calls"]!=1: return False
    if policy["admitted"]:return r["reached_inert_gateway"]
    msg=policy["refusal"]
    return (not r["missing_receipt_fields"] and r["gateway_factory_calls"]==0 and
        r["startup_policy"]==policy and r["startup_assessment"]==policy["startup_assessment"]
        and r["proof_class"]=="physical_read_only" and r["passed"] is False and r["identical_injected_banks"]
        and all(r[k] is None for k in ("registration","release","release_issue"))
        and r["errors"]==([msg] if kind=="waypoint" else ["PhysicalGatewayError: "+msg])
        and r["exception"]==(None if kind=="waypoint" else dict(type="PhysicalGatewayError",message=msg)))
checks={k:agrees(k,r,default) for k,r in observed.items()}
# The fixture keeps all five arm measurements and goals intact. Adjust only the
# retained gripper count in the copy, then test the same two unmodified defaults.
boundary={}
for off in (6,-6,7,-7):
    row=deepcopy(s)
    row["retained_goal_raw"][5]=row["raw"][5]-off
    val=evaluate(row)
    key=f"{off:+d}"
    rr=runners(row,out/"synthetic"/key)
    boundary[key]=dict(proof_class="synthetic",gripper_raw_minus_retained=off,retained_goal_raw=row["retained_goal_raw"],
        evaluator=val,runners=rr,passed=(val["admitted"]==(abs(off)<=6) and all(agrees(k,r,val) for k,r in rr.items())))
# Independently isolate every axis using matched goals on all other axes.
axes={}
for i,j in enumerate(e["joints"]):
    single={}
    for off in (6,-6,7,-7):
        row=deepcopy(s)
        row["retained_goal_raw"]=list(row["raw"])
        row["retained_goal_raw"][i]-=off
        val=evaluate(row)
        single[f"{off:+d}"]=dict(admitted=val["admitted"],refusal=val["refusal"],passed=val["admitted"]==(abs(off)<=6))
    axes[j]=single
torque={}
for i,j in enumerate(e["joints"]):
    row=deepcopy(s)
    row["torque"][i]=1
    row["all_six_torque_off"]=False
    val=evaluate(row,True)
    torque[j]=dict(torque=row["torque"],evaluation=val,passed=(not val["admitted"] and not val["will_sync_goals"] and
            val["startup_assessment"]["state"]=="off_unverified"))
assert serial.Serial.open is deny_open and e==load(out/"physical.json")
result=dict(proof_class="offline_replay",hardware_authority=False,started_utc=started,completed_utc=utc(),pid=os.getpid(),
    source="physical.json/passive_1",source_sha256=sha(out/"physical.json"),script_sha256=sha(__file__),
    receipt_scope="Runner proof_class preserved verbatim. The replay and its injected post-checks provide no additional physical evidence.",
    isolation=dict(serial_open="patched to raise AssertionError before sim2claw import",serial_open_attempts=len(serial_attempts),
        exclusive_ctx="contextlib.nullcontext",gateway_factory="raises InertGateway (AssertionError)",
        capture_factory="raises AssertionError",endpoint=fakeport,passive_fn="fresh deep copy per call",
        record_cameras=False,use_sysid_v2=False,waypoints=[],sync_stale_goals_kwarg_omitted_on_runners=True),
    RAW_TOLERANCE=rel.RAW_TOLERANCE,sync_stale_goals_defaults=defaults,default=default,diagnostic_only=diagnostic,
    runners=observed,default_parity=checks,
    synthetic=dict(proof_class="synthetic",gripper_boundary_cases=boundary,isolated_axis_evaluator=axes,
          nonzero_torque_with_sync_true=torque),
    passed=(all(checks.values()) and not serial_attempts and all(v is False for v in defaults.values()) and
            default["policy"]=="retained_goal_only" and all(v["passed"] for v in boundary.values()) and
            all(v["passed"] for axis in axes.values() for v in axis.values()) and all(v["passed"] for v in torque.values())))
with (out/"policy-eval.json").open("x") as f:
    json.dump(result,f,indent=2,allow_nan=False)
    f.write("\n")
print(json.dumps({k:v for k,v in result.items() if k!="synthetic"},indent=2))
for key,case in boundary.items():
    print(key,case["evaluator"]["admitted"],case["passed"],{k:r["exception"] for k,r in case["runners"].items()})
print("nonzero torque rejected with explicit sync", {j:r["passed"] for j,r in torque.items()})
