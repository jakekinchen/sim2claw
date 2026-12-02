"""Evaluate the frozen December profile on disjoint, hash-bound local evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .bench_evidence import Evidence, MANIFEST, SURVEY
from .bench_replay import error_metrics, historical_model, rollout
from .bench_scene import NAMES, PROFILE, build_bench
from .bench_visual import BenchView, OldBundle, displacement_metric, pose_scores


def evaluate(root: Path, output: Path):
    output.mkdir(parents=True,exist_ok=True)
    e=Evidence(root)
    p=json.loads(PROFILE.read_text())
    m,b=build_bench(p)
    stock,sp=historical_model(e,False)
    timing,tp=historical_model(e,True)
    previous=OldBundle(e,stock)
    current=BenchView(m,b,p)
    models={"stock":(stock,sp,previous),"july_timing":(timing,tp,previous),"bench":(m,p,current)}
    all_errors={label:[] for label in models}
    report=dict(schema="sim2claw.bench_regression.v1",mujoco=mujoco.__version__,
                profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
                evidence_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                board_to_world_m=b.tolist(),episodes={},geometry={},summary={})
    for name in e.manifest["held_motion"]:
        t=e.trace(name)
        witness=e.json(name.replace("motion.jsonl","measured-step.json"))
        case=Path(name).parent.name
        run={"source_sha256":e.manifest["sha256"][name],"models":{},
             "read_interval_ms_p05_p50_p95":np.percentile(1000*np.diff(t.read_s),[5,50,95]).tolist(),
             "command_to_read_ms_p05_p50_p95":np.percentile(1000*(t.read_s-t.command_s),[5,50,95]).tolist()}
        report["episodes"][case]=run
        for label,(model,params,view) in models.items():
            pred=rollout(model,params,t)
            all_errors[label].append(pred-t.observation)
            result=error_metrics(pred,t.observation)
            result["pad_displacement"]=displacement_metric(t,pred,view,witness)
            run["models"][label]=result
        # Named arrays, one episode per file. Only the first observation enters
        # the forward prediction. Retain clocks separately for method consumers.
        scale=np.array(p["scale_rad"])
        np.savez_compressed(output/(case+".npz"),partition="held_out",source_sha256=run["source_sha256"],
                            profile_sha256=report["profile_sha256"],joint_names=NAMES,
                            command_s=t.command_s,read_s=t.read_s,joint_target_rad=t.action*scale+p["offset_rad"],
                            joint_position_rad=t.observation*scale+p["offset_rad"],
                            predicted_joint_position_rad=pred*scale+p["offset_rad"],
                            action_native=t.action,observation_native=t.observation,board_to_world_m=b)
    for label,errors in all_errors.items():
        combined=np.vstack(errors)
        totals=error_metrics(combined,np.zeros_like(combined))
        for cam in ("bench_c922","bench_pi"):
            valid=[r["models"][label]["pad_displacement"][cam] for r in report["episodes"].values()]
            vals=[v["error_px"] for v in valid if v is not None]
            totals[cam+"_displacement_rms_px"]=float(np.sqrt(np.mean(np.square(vals)))) if vals else None
            totals[cam+"_runs"]=len(vals)
        report["summary"][label]=totals
    report["geometry"]=pose_scores(e,previous,current,output)
    envelope={}
    for camera in ("bench_wrist","bench_c922","bench_pi"):
        envelope[camera]={}
        for label in ("previous_bundle","bench"):
            cohort=[r[label][camera] for r in report["geometry"].values() if camera in r[label]]
            if cohort:
                envelope[camera][label]=float(np.sqrt(np.average([x["rms_px"]**2 for x in cohort],weights=[x["points"] for x in cohort])))
    report["geometry_pooled_rms_px"]=envelope
    (output/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report
