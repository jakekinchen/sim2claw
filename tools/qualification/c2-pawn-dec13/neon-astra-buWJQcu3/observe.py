"""Single-use, passive-only evidence capture. No controller entry points."""
import hashlib, importlib.metadata, json, os, subprocess, sys, time
from datetime import datetime, UTC
from pathlib import Path
from sim2claw import digital_follower as df, sync_session, physical_gateway, release_evidence
from sim2claw.digital_follower import follower_endpoint, read_follower_passive
from sim2claw.sync_session import exclusive_session

ROOT = Path("/Users/kelly/Developer/sim2claw")
OUT = ROOT / "runs/qualification/c2-pawn-dec13/neon-astra-buWJQcu3"
BASE = OUT.parent / "live-preflight-214613-S65uPv"
VERIFY = OUT.parent / "neon-verify-RG9L3T"
assert Path.cwd() == ROOT == df.ROOT == sync_session.ROOT
assert Path(__file__).resolve().parent == OUT and OUT.resolve() == OUT
assert not (OUT/"preflight.json").exists() and not (OUT/"physical.json").exists()
assert release_evidence.RAW_TOLERANCE == 6
assert read_follower_passive.__kwdefaults__["inspect"] is physical_gateway.inspect_isolated_servo_read_only
assert (ROOT/"runs/sync-button/session.lock").is_file()
def stamp():
    return dict(utc=datetime.now(UTC).isoformat(), monotonic_ns=time.monotonic_ns())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*args):
    return subprocess.check_output(["git", *args], text=True).rstrip("\n")
def save(path,data):
    with (OUT/path).open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
files = ["src/sim2claw/"+stem+".py" for stem in
         "physical_gateway robot_bench bench_closed_loop release_evidence digital_follower sync_route sync_session teleop_recording scene current_workcell physical_sim_replay".split()]
sources={p:sha(p) for p in files}
review=dict((f,h) for h,f in (s.split() for s in (VERIFY/"verified.sha256").read_text().splitlines()) if f in files)
status=git("status","--short")
before=dict(started=stamp(),root=str(ROOT),branch=git("branch","--show-current"),head=git("rev-parse","HEAD"),
            relevant_status=git("status","--short","--",*files).splitlines(),
            status_line_count=len(status.splitlines()),status_sha256=hashlib.sha256(status.encode()).hexdigest(),
            module_sha256=sources,prior_verified_sha256=review,verified_matches={p:h==sources[p] for p,h in review.items()},
            RAW_TOLERANCE=release_evidence.RAW_TOLERANCE,observer_sha256=sha(__file__),order_sha256=sha(OUT/"neon-order.md"),
            runtime=dict(executable=sys.executable,version=sys.version,uv_lock_sha256=sha("uv.lock"),
                packages={name:importlib.metadata.version(name) for name in ("sim2claw","pyserial","feetech-servo-sdk","lerobot","numpy","scipy","mujoco")}),
            baseline_sha256={p:sha(BASE/p) for p in ("receipt.json","preflight.json","comparison.json","evidence.sha256")})
# Lock the one-shot record before entering the live section.
save("before.json",before)
assert before["head"] == "400706e495cb5e85ed786f838a035778ec6b950a"
assert sources[files[0]] == "46e9ea8dd8cd4f6f204c4cea3497af9b8ce795fed9fadd0d81b823623ec5c76d"
assert sources[files[4]] == "ab6c47b71358088ccc9765f45b0b88dad3429e16176267c3bc57825280a87cd9"
assert sources[files[6]] == "43c163cc57a09d0cb2c30ca9d297ca2afac096ae1a925e3553584405799ffe24"
assert sources[files[7]] == "6b77c59178de77c27153dbeb1a9f2414d401d0e064c603cceef21e03807e88e6"
# Listen only for the existing inspector's return, after it closes the port.
# Never replace the inspector, its port, packet guard, or any other function.
reports=[]
def returned(code, offset, value):
    reports.append(value)
monitor=sys.monitoring
code=physical_gateway.inspect_isolated_servo_read_only.__code__
monitor.use_tool_id(3,"passive-return-evidence")
monitor.register_callback(3,monitor.events.PY_RETURN,returned)
monitor.set_local_events(3,code,monitor.events.PY_RETURN)
e=dict(proof_class="physical_read_only",hardware_authority=False,pid=os.getpid(),started=stamp(),
       exclusive_lock=str(ROOT/"runs/sync-button/session.lock"),acquired=None,released=None,port=None,profile=None,
       passive_1=None,passive_2=None,timing={},error=None,stage="exclusive_session",joints=list(physical_gateway.ROBOT_JOINTS))
try:
    with exclusive_session(ROOT):
        e["acquired"]=stamp()
        e["stage"]="follower_endpoint"
        port,profile=follower_endpoint()
        e.update(port=port,profile=profile)
        for label in ("passive_1","passive_2"):
            e["stage"]=label
            e["timing"][label]=dict(start=stamp())
            try:
                e[label]=read_follower_passive(port)
            finally:
                e["timing"][label]["end"]=stamp()
            if label=="passive_1":
                time.sleep(0.5)
        e["stage"]="exit"
    e["stage"]="complete"
except BaseException as exc:
    e["error"]=dict(stage=e["stage"],type=type(exc).__name__,message=str(exc),repr=repr(exc),at=stamp())
finally:
    if e["acquired"]:
        e["released"]=stamp()
    monitor.set_local_events(3,code,0)
    monitor.register_callback(3,monitor.events.PY_RETURN,None)
    monitor.free_tool_id(3)
e["completed"]=stamp()
save("physical.json",e)
if e["error"]:
    save("preflight.json",e)
print(json.dumps(e,indent=2))
audit=[]
for report in reports:
    packets=report.get("transmitted_packets")
    detail={k:report.get(k) for k in ("schema_version","proof_class","port","candidate_ids","baudrate","port_closed","register_writes_sent","motion_commands_sent")}
    detail["transmitted_packets"]=packets
    if packets:
        detail["ping"]=sum(f[4]==1 for f in packets)
        detail["read"]=sum(f[4]==2 for f in packets)
        detail["other"]=sum(f[4] not in (1,2) for f in packets)
        detail["valid_frames"]=all(f[:2]==[255,255] and 1<=f[2]<=6 and len(f)==f[3]+4 and sum(f[2:])%256==255 and
                          ((len(f)==6 and f[4]==1) or (len(f)==8 and f[4]==2 and tuple(f[5:7]) in
                          {(3,2),(0,16),(40,1),(56,15),(0,40),(40,10)})) for f in packets)
    audit.append(detail)
    print({k:v for k,v in detail.items() if k!="transmitted_packets"})
save("packet-audit.json",dict(source="Unmodified inspector return observed via local PY_RETURN, in call order",reads=audit))
if e["error"]:
    raise SystemExit(1)
