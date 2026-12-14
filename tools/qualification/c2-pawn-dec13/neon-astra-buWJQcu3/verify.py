"""Verify persisted evidence only. No hardware libraries or controller imports."""
import hashlib, json, subprocess
from datetime import datetime, UTC
from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent/"live-preflight-214613-S65uPv"
def get(name):return json.loads((out/name).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*args):return subprocess.check_output(["git",*args],text=True).rstrip("\n")
a=get("before.json")
obs=get("physical.json")
e=get("preflight.json")
c=get("comparison.json")
policy=get("policy-eval.json")
audit=get("packet-audit.json")["reads"]
checks={}
def check(k,test):
    checks[k]=bool(test)
    print("PASS" if test else "FAIL",k)
check("immutable_physical_payload",all(e[k]==v for k,v in obs.items()) and sha(out/"physical.json")==policy["source_sha256"])
check("timing",e["acquired"]["monotonic_ns"]<e["timing"]["passive_1"]["start"]["monotonic_ns"]<
      e["timing"]["passive_1"]["end"]["monotonic_ns"]<e["timing"]["passive_2"]["start"]["monotonic_ns"]<
      e["timing"]["passive_2"]["end"]["monotonic_ns"]<e["released"]["monotonic_ns"] and
      0.49<=e["inter_read_wait_s"]<=0.55 and e["released"]["utc"]<e["simulation_run"]["started_utc"]<policy["started_utc"])
expected=[(i,inst,*params) for i in range(1,7) for inst,params in
          [(1,()),(2,(3,2)),(2,(0,16)),(2,(40,1)),(2,(56,15)),(2,(0,40)),(2,(40,10))]]
check("packet_sequence",len(audit)==2 and all(
    [(f[2],*f[4:-1]) for f in x["transmitted_packets"]]==expected and all(
    f[:2]==[255,255] and f[3]+4==len(f) and sum(f[2:])%256==255 for f in x["transmitted_packets"]) and
    x["port"]==e["port"] and x["port_closed"] and x["motion_commands_sent"]==x["register_writes_sent"]==0 for x in audit))
rows=["passive_1","passive_2"]
check("integer_banks_and_off",all(
    all(len(e[k][f])==6 and all(type(i) is int and 0<=i<=4095 for i in e[k][f]) for f in ("raw","retained_goal_raw","torque","goal_feedback_raw")) and
    e[k]["all_six_torque_off"] is True and e[k]["torque"]==[0]*6 and e[k]["register_writes_sent"]==e[k]["motion_commands_sent"]==0
    and e[k]["physical_leader_opened"] is False for k in rows))
check("baseline_and_deltas",e["passive_1"]==e["passive_2"]==json.loads((base/"receipt.json").read_text())["before_passive"] and
      all(all(v==[0]*6 for v in delta.values()) for delta in [*c["delta"].values(),e["stationarity_delta_2_minus_1"]]) and
      e["stationarity_criterion_met"] and c["profile_matches"] and c["unchanged"] and
      all(e["raw_minus_retained_goal_raw"][k]==[r-g for r,g in zip(e[k]["raw"],e[k]["retained_goal_raw"],strict=True)] for k in rows))
m=c["guard_margin_mm"]
check("simulation_only",m["baseline_recorded"] is None and all(m["fresh"][k]==m["baseline_recomputed"] and m["delta"][k]==0 for k in rows) and
    all(p["proof_class"]=="simulation" and p["hardware_authority"] is False and p["housing"]["physical_gap_mm"] is None and
    p["rest_geometry_issue"] is None and p["housing"]["guard_margin_mm"]==m["baseline_recomputed"]
    for p in (e["preview_power_transition"],e["preview_power_transition_passive_2"],m["baseline_preview"])))
check("serial_isolation",policy["proof_class"]=="offline_replay" and policy["hardware_authority"] is False and
      policy["isolation"]["serial_open_attempts"]==e["simulation_run"]["serial_open_attempts"]==0 and
      len({policy["pid"],obs["pid"],e["simulation_run"]["pid"]})==3)
check("policy",policy["passed"] and a["RAW_TOLERANCE"]==policy["RAW_TOLERANCE"]==6 and
    policy["default"]["policy"]=="retained_goal_only" and not policy["default"]["admitted"] and
    policy["default"]["refusal"]=="gripper differs from its retained goal by 8 counts. Restart blocked." and
    policy["diagnostic_only"]["admitted"] and policy["diagnostic_only"]["will_sync_goals"])
for name,x in policy["runners"].items():
    receipt=get(x["receipt_path"])
    check(name,sha(out/x["receipt_path"])==x["receipt_sha256"] and
        all(x[k]==v for k,v in receipt.items() if k in x) and receipt["startup_policy"]==policy["default"]
        and receipt["startup_assessment"]==policy["default"]["startup_assessment"] and receipt["passed"] is False
        and receipt["proof_class"]=="physical_read_only" and receipt["before_passive"]==receipt["after_passive"]==obs["passive_1"]
        and all(receipt[k] is None for k in ("registration","release","release_issue","telemetry_path","camera_bundle","park_goal_alignment"))
        and x["gateway_factory_calls"]==x["capture_factory_calls"]==0 and policy["default_parity"][name])
synthetic=policy["synthetic"]
check("boundary_cases",all(
    synthetic["gripper_boundary_cases"][key]["evaluator"]["admitted"]==ok and all(
    r["gateway_factory_calls"]==int(ok) and r["reached_inert_gateway"]==ok and not r["capture_factory_calls"]
    for r in synthetic["gripper_boundary_cases"][key]["runners"].values()) and all(
    synthetic["isolated_axis_evaluator"][joint][key]["admitted"]==ok for joint in e["joints"])
    for key,ok in {"+6":True,"-6":True,"+7":False,"-7":False}.items()))
check("nonzero_torque",all(synthetic["nonzero_torque_with_sync_true"][j]["passed"] for j in e["joints"]))
status=git("status","--short")
after=dict(utc=datetime.now(UTC).isoformat(),branch=git("branch","--show-current"),head=git("rev-parse","HEAD"),
    relevant_status=git("status","--short","--",*a["module_sha256"]).splitlines(),
    status_line_count=len(status.splitlines()),status_sha256=hashlib.sha256(status.encode()).hexdigest(),
    module_sha256={p:sha(p) for p in a["module_sha256"]})
check("code_and_git_identity",all(after[k]==a[k] for k in ("head","branch","relevant_status","module_sha256")))
check("status_summary",after["status_sha256"]==a["status_sha256"])
check("inputs_and_scripts",a["order_sha256"]==sha(out/"neon-order.md") and a["observer_sha256"]==sha(out/"observe.py")
      and sha(out/"compare.py")==e["simulation_run"]["script_sha256"] and sha(out/"replay.py")==policy["script_sha256"]
      and all(sha(p)==h for p,h in e["simulation_run"]["file_sha256"].items()) and
      all(sha(base/p)==h for p,h in a["baseline_sha256"].items()) and sha("uv.lock")==a["runtime"]["uv_lock_sha256"])
data={**a,"after":after,"checks":checks,"verified":all(checks.values()),"no_source_edits_by_astra":True,
      "evidence_directory":str(out),"review_scope":"Read-only inspection and offline startup decision only. No campaign authority.",
      "commands":["uv run --locked --no-sync python -B \"$OUT/observe.py\"",
        "~/.local/bin/training-ram run --gib 4 -- uv run --locked --no-sync python -B \"$OUT/compare.py\"",
        "~/.local/bin/training-ram run --gib 4 -- uv run --locked --no-sync python -B \"$OUT/replay.py\"",
        "uv run --locked --no-sync python -B \"$OUT/verify.py\""],
      "env":{"TMPDIR":str(out),"UV_NO_CACHE":"1","PYTHONDONTWRITEBYTECODE":"1","UV_OFFLINE":"1","GIT_OPTIONAL_LOCKS":"0"}}
if not (out/"provenance.json").exists():
    with (out/"provenance.json").open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
print(after["head"],after["status_line_count"],after["status_sha256"],after["utc"])
assert all(checks.values())
