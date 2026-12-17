#!/usr/bin/env python3
"""Local research batch automation: Python training/validation, Go scheduling, Rust math.

Default Python reference backend is portable; native backend uses prebuilt binaries.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import engine
from mathcore import protocol

VERSION="math-protocol-v1"

def config_frame(a):
    engine.verify_artifact(a)
    mm=a["markov"]
    values=[*(v for row in mm["transition_counts"] for v in row),
            *(v for row in mm["terminal_counts"] for v in row),
            *a["blend_weights"],*a["calibration"]]
    frame="M1\t"+"\t".join(map(str,values))
    protocol.parse_model(frame)
    return frame

def job_frame(a,row,index,seed,draws):
    engine.validate(row)
    engine.require(engine.identity(row)==a["estimator"],"estimator/version mismatch")
    engine.require(row["step_seconds"]==a["step_seconds"],"time step mismatch")
    engine.require(row["as_of"]>a["fit_available_after"],"forecast precedes fitting label availability")
    # Stable seed uses the frozen artifact and observed input, not worker order.
    derived=int(engine.digest([VERSION,seed,a["artifact_id"],engine.digest(row)])[:16],16)
    p=row["prior"]; mp=row["model_probability"]
    pl,ph=engine.bounds(row,"prior_bounds",p); ml,mh=engine.bounds(row,"model_bounds",mp)
    counts=Counter(e["group"] for e in row["evidence"])
    evidence=[]
    for e in sorted(row["evidence"],key=lambda e:(e["group"],e["id"])):
        ll=e["log_lr"]; lo,hi=e.get("log_lr_bounds",[ll,ll])
        evidence.extend([e.get("weight",1)/counts[e["group"]],ll,lo,hi])
    values=[index,derived,row["history"][-1],row["horizon_steps"],draws,p,pl,ph,mp,ml,mh,
            row.get("price_micros",-1),row.get("cost_micros",0),len(row["evidence"]),*evidence]
    frame="P1\t"+"\t".join(map(str,values))
    protocol.parse_job(frame)
    return frame,derived

def decode(line,expected):
    fields=line.split()
    engine.require(len(fields)==17 and fields[0]=="R1" and int(fields[1])==expected,"bad worker response/order")
    def value(i):
        return None if fields[i]=="NA" else float(fields[i])
    p=engine.probability(value(2),"forecast")
    q=int(fields[7]);engine.integer(q,0,engine.SCALE,"p_q32")
    engine.require(abs(q/engine.SCALE-p)<=1/engine.SCALE,"inconsistent quantized forecast")
    vals=[value(i) for i in [3,4,5,6,9,10,11,12,13,14,15,16]]
    for v in vals:
        if v is not None: engine.probability(v,"worker probability or entropy")
    out={"probability":p,"uncalibrated_probability":value(3),"markov_probability":value(4),
         "bayesian_probability":value(5),"entropy_bits":value(6),"p_q32":q,
         "hypothetical_ev_micros_per_share":None if fields[8]=="NA" else int(fields[8]),
         "input_interval_fixed_markov":[value(9),value(10)],
         "scenario_interval_90":None if fields[11]=="NA" else [value(11),value(12)],
         "scenario_mean":value(13),"temporal_state_distribution":[value(i) for i in (14,15,16)]}
    engine.require(out["input_interval_fixed_markov"][0]-1e-12<=p<=out["input_interval_fixed_markov"][1]+1e-12,"invalid input interval")
    engine.require(abs(sum(out["temporal_state_distribution"])-1)<1e-10,"invalid Markov distribution")
    if out["scenario_interval_90"] is not None:
        engine.require(out["scenario_interval_90"][0]<=out["scenario_interval_90"][1],"invalid scenario bounds")
    return out

def run_reference(cfg,jobs):
    model=protocol.parse_model(cfg)
    return [protocol.output(protocol.score(model,protocol.parse_job(line))) for line in jobs]

def run_native(cfg,jobs,runner,worker,workers,chunk,timeout,worker_args=()):
    root=Path(__file__).resolve().parent
    args=[str(Path(runner).resolve()),"-worker",str(Path(worker).resolve()),"-workers",str(workers),
          "-chunk",str(chunk),"-timeout",f"{timeout}s"]
    for extra in worker_args:
        args.extend(["-worker-arg",str(extra)])
    proc=subprocess.run(args,input="\n".join([cfg,*jobs])+"\n",text=True,capture_output=True,
                        check=True,timeout=timeout+5,cwd=root)
    return proc.stdout.splitlines()

def compare_ref(a,b):
    """Cross-language approximate FP parity and exact integer arithmetic if Q32 agrees."""
    for key in ("probability","uncalibrated_probability","markov_probability","bayesian_probability","entropy_bits","scenario_mean"):
        x,y=a[key],b[key]
        engine.require((x is None and y is None) or (x is not None and y is not None and math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-10)),f"parity mismatch: {key}")
    for key in ("input_interval_fixed_markov","scenario_interval_90","temporal_state_distribution"):
        x,y=a[key],b[key]
        engine.require((x is None and y is None) or (x is not None and y is not None and all(math.isclose(q,r,rel_tol=1e-9,abs_tol=1e-10) for q,r in zip(x,y))),f"parity mismatch: {key}")
    engine.require(abs(a["p_q32"]-b["p_q32"])<=1,"Q32 disagreement")
    if a["p_q32"]==b["p_q32"]:
        engine.require(a["hypothetical_ev_micros_per_share"]==b["hypothetical_ev_micros_per_share"],"EV disagreement")

def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix="."+path.name+".",suffix=".tmp")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(value,f,indent=2,sort_keys=True,allow_nan=False); f.write("\n")
        os.replace(temp,path)
    finally:
        if os.path.exists(temp): os.unlink(temp)

def run_batch(a,rows,seed=2026,draws=128,runner=None,worker=None,workers=2,chunk=256,timeout=600,verify=False,worker_args=()):
    engine.integer(seed,0,2**63-1,"seed");engine.integer(draws,0,100000,"draws")
    engine.integer(workers,1,128,"workers");engine.integer(chunk,1,100000,"chunk")
    engine.integer(timeout,1,86400,"timeout")
    engine.require(bool(runner)==bool(worker),"runner and worker must be supplied together")
    engine.require(isinstance(rows,list) and bool(rows),"nonempty observation list required")
    engine.require(len({r["event_id"] for r in rows})==len(rows),"unique event ids required per batch")
    begin=time.perf_counter()
    cfg=config_frame(a); frames=[]; seeds=[]
    for i,row in enumerate(rows):
        frame,derived=job_frame(a,row,i,seed,draws);frames.append(frame);seeds.append(derived)
    prepared=time.perf_counter()
    if runner:
        raw=run_native(cfg,frames,runner,worker,workers,chunk,timeout,worker_args)
    else:
        raw=run_reference(cfg,frames)
    computed=time.perf_counter()
    engine.require(len(raw)==len(rows),"incomplete worker response")
    records=[]
    # Verify fixed-point execution arithmetic for every job and point-reference parity if requested.
    for i,(line,row) in enumerate(zip(raw,rows)):
        result=decode(line,i)
        ev=result["hypothetical_ev_micros_per_share"]
        if "price_micros" in row:
            engine.require(ev==engine.expected_value(result["p_q32"],row["price_micros"],row.get("cost_micros",0)),"fixed-point EV mismatch")
        else:
            engine.require(ev is None,"unexpected EV")
        expected_scenario = draws>0
        engine.require((result["scenario_interval_90"] is not None)==expected_scenario,"scenario mode mismatch")
        if verify:
            ref=decode(run_reference(cfg,[frames[i]])[0],i)
            compare_ref(result,ref)
            point=engine.blend(a,engine.vector(row,a["markov"]))[1]
            engine.require(math.isclose(point,result["probability"],rel_tol=1e-9,abs_tol=1e-10),"existing engine point mismatch")
        out={"protocol":VERSION,"event_id":row["event_id"],"as_of":row["as_of"],"input_hash":engine.digest(row),
             "artifact_id":a["artifact_id"],"estimator_id":engine.digest(a["estimator"]),"context_hash":row["context_hash"],
             "scenario_seed":seeds[i],"scenario_draws":draws,**result}
        out["forecast_id"]=engine.digest(out);records.append(out)
    finished=time.perf_counter()
    timings={"prepare_seconds":prepared-begin,"worker_seconds":computed-prepared,"verify_merge_seconds":finished-computed,
             "total_seconds":finished-begin,"worker_forecasts_per_second":len(rows)/max(computed-prepared,1e-12)}
    report={"protocol":VERSION,"backend":"external-worker-pool" if runner else "python-reference",
            "workers":workers if runner else 1,"draws":draws,"count":len(rows),"parity_checked":verify,"timings":timings,
            "artifact_id":a["artifact_id"],"forecast_ids_hash":engine.digest([r["forecast_id"] for r in records])}
    return records,report

def api_flags(p):
    p.add_argument("--runner",help="prebuilt Go runner executable")
    p.add_argument("--worker",help="prebuilt Rust math-worker executable")
    p.add_argument("--worker-arg",action="append",default=[],help="explicit worker argument; for testing with Python")
    p.add_argument("--workers",type=int,default=2);p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--draws",type=int,default=128);p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--timeout",type=int,default=600);p.add_argument("--verify",action="store_true")

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    b=sub.add_parser("batch"); b.add_argument("--artifact",required=True);b.add_argument("--input",required=True)
    b.add_argument("--out",required=True);b.add_argument("--report",required=True);api_flags(b)
    d=sub.add_parser("demo");d.add_argument("--outdir",default="automation-results");d.add_argument("--n",type=int,default=800);api_flags(d)
    a=p.parse_args()
    if a.cmd=="demo":
        rows=engine.synthetic(a.n);artifact,calibration_report=engine.fit(rows)
        observations=[engine.observation(r) for r in rows if r["as_of"]>artifact["fit_available_after"]]
        root=Path(a.outdir);atomic_json(root/"artifact.json",artifact);atomic_json(root/"observations.json",observations)
        atomic_json(root/"calibration-report.json",calibration_report);out=root/"forecasts.json";rep=root/"benchmark.json"
    else:
        artifact=engine.load(a.artifact); observations=engine.load(a.input);out=a.out;rep=a.report
    forecasts,report=run_batch(artifact,observations,a.seed,a.draws,a.runner,a.worker,a.workers,a.chunk,a.timeout,a.verify,a.worker_arg)
    atomic_json(out,forecasts);atomic_json(rep,report);print(json.dumps(report,indent=2))
if __name__=="__main__":main()
