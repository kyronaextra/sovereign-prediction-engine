#!/usr/bin/env python3
"""Reproducible benchmark sweep using one frozen synthetic artifact and input batch."""
import argparse
import json
import platform
import statistics
from pathlib import Path
import automation
import engine

def ints(text):
    values=[int(x) for x in text.split(",")]
    if not values or any(x<0 for x in values): raise argparse.ArgumentTypeError("nonnegative comma-separated integers required")
    return values

def summarize(samples):
    keys=("prepare_seconds","worker_seconds","verify_merge_seconds","total_seconds","worker_forecasts_per_second")
    return {key:{"median":statistics.median(s[key] for s in samples),
                 "min":min(s[key] for s in samples),"max":max(s[key] for s in samples)} for key in keys}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n",type=int,default=800);p.add_argument("--draws",type=ints,default=[0,128])
    p.add_argument("--workers",type=ints,default=[1,2,4,6]);p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--runner");p.add_argument("--worker");p.add_argument("--out",default="benchmark-results.json")
    p.add_argument("--seed",type=int,default=2026);p.add_argument("--skip-native-verification",action="store_true")
    args=p.parse_args()
    engine.require(bool(args.runner)==bool(args.worker),"runner and worker must be supplied together")
    engine.require(1<=args.repeats<=100 and all(1<=w<=128 for w in args.workers),"invalid sweep parameters")
    rows=engine.synthetic(args.n);a,_=engine.fit(rows)
    observations=[engine.observation(r) for r in rows if r["as_of"]>a["fit_available_after"]]
    runs=[]
    for draws in args.draws:
        # Reference and native use identical input, calibration and scenario seed.
        backends=[("python-reference",None,None,1)]
        if args.runner: backends += [("native-worker-pool",args.runner,args.worker,w) for w in args.workers]
        for name,runner,worker,w in backends:
            if runner and not args.skip_native_verification:
                automation.run_batch(a,observations,args.seed,draws,runner,worker,w,verify=True)
            timings=[];hashes=set()
            for _ in range(args.repeats):
                _,report=automation.run_batch(a,observations,args.seed,draws,runner,worker,w)
                timings.append(report["timings"]);hashes.add(report["forecast_ids_hash"])
            engine.require(len(hashes)==1,"non-reproducible benchmark outputs")
            runs.append({"backend":name,"workers":w,"draws":draws,"repeats":args.repeats,
                         "native_parity_verified":bool(runner and not args.skip_native_verification),
                         "forecast_ids_hash":next(iter(hashes)),"timing":summarize(timings)})
    for draws in args.draws:
        native_hashes={r["forecast_ids_hash"] for r in runs if r["draws"]==draws and r["backend"]=="native-worker-pool"}
        engine.require(len(native_hashes)<=1,"native result differs by worker count")
    out={"synthetic_only":True,"protocol":automation.VERSION,"artifact_id":a["artifact_id"],"events":len(observations),
         "seed":args.seed,"platform":platform.platform(),"python_version":platform.python_version(),"runs":runs}
    automation.atomic_json(Path(args.out),out);print(json.dumps(out,indent=2))
if __name__=="__main__":main()
