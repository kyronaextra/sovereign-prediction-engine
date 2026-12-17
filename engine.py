#!/usr/bin/env python3
"""Versioned, local binary-event forecasting research engine. Standard library only."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

VERSION = "0.1.0"
EPS = 1e-6
SCALE = 1 << 32
MICROS = 1_000_000
FEATURES = ("prior_logit", "bayes_logit", "markov_logit", "model_logit",
            "bayes_entropy", "markov_entropy", "model_entropy")
IDENTITY_KEYS = ("model_id", "prompt_hash", "context_pipeline_hash")

def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()

def require(test, message):
    if not test:
        raise ValueError(message)

def number(x, lo, hi, name):
    require(type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi, f"invalid {name}")
    return float(x)

def probability(x, name):
    return number(x, 0, 1, name)

def integer(x, lo, hi, name):
    require(type(x) is int and lo <= x <= hi, f"invalid {name}")
    return x

def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)

def clip(p):
    return min(1-EPS, max(EPS, p))

def logit(p):
    p = clip(p)
    return math.log(p) - math.log1p(-p)

def entropy(p):
    if p == 0 or p == 1:
        return 0.0
    return -p*math.log2(p)-(1-p)*math.log2(1-p)

def identity(row):
    ident = row["estimator"]
    require(isinstance(ident, dict) and set(ident) == set(IDENTITY_KEYS), "estimator identity required")
    for k in IDENTITY_KEYS:
        require(isinstance(ident[k], str) and bool(ident[k]), f"invalid estimator {k}")
    for k in ("prompt_hash", "context_pipeline_hash"):
        require(len(ident[k]) == 64 and all(c in "0123456789abcdef" for c in ident[k]), f"invalid {k}")
    return ident

def bounds(row, key, point):
    lo, hi = row.get(key, [point, point])
    lo = probability(lo, key); hi = probability(hi, key)
    require(lo <= point <= hi, f"{key} must contain point estimate")
    return lo, hi

def validate(row, labels=False):
    require(isinstance(row, dict), "row must be object")
    require(isinstance(row.get("event_id"), str) and bool(row["event_id"]), "event_id required")
    require(isinstance(row.get("context_hash"), str) and len(row["context_hash"]) == 64
            and all(c in "0123456789abcdef" for c in row["context_hash"]), "context_hash required")
    identity(row)
    t = integer(row["as_of"], 0, 2**53-1, "as_of")
    end = integer(row["resolution_at"], 1, 2**53-1, "resolution_at")
    require(end > t, "resolution must follow forecast")
    prior = probability(row["prior"], "prior")
    model = probability(row["model_probability"], "model_probability")
    bounds(row, "prior_bounds", prior)
    bounds(row, "model_bounds", model)
    history = row["history"]
    require(isinstance(history, list) and 1 <= len(history) <= 1000, "state history required")
    for s in history:
        integer(s, 0, 2, "state")
    h = integer(row["horizon_steps"], 1, 100, "horizon_steps")
    step_seconds = integer(row["step_seconds"], 1, 2**31-1, "step_seconds")
    require(end-t == h*step_seconds, "resolution does not align with horizon steps")
    require(t >= (len(history)-1)*step_seconds, "history starts before time origin")
    evidence = row["evidence"]
    require(isinstance(evidence, list) and len(evidence) <= 1000, "evidence list required")
    seen = set()
    for e in evidence:
        require(isinstance(e.get("id"), str) and bool(e["id"]) and e["id"] not in seen, "unique evidence id required")
        seen.add(e["id"])
        require(isinstance(e.get("group"), str) and bool(e["group"]), "evidence group required")
        integer(e["observed_at"], 0, t, "evidence observed_at")
        llr = number(e["log_lr"], -30, 30, "log_lr")
        w = number(e.get("weight", 1), 0, 1, "evidence weight")
        lo, hi = e.get("log_lr_bounds", [llr, llr])
        require(number(lo, -30, 30, "log_lr lower") <= llr <= number(hi, -30, 30, "log_lr upper"), "invalid evidence interval")
    if labels:
        integer(row["outcome"], 0, 1, "outcome")
        future = row["future_path"]
        require(isinstance(future, list) and len(future) == h, "future_path must have horizon_steps states")
        for s in future:
            integer(s, 0, 2, "future state")
    else:
        require("outcome" not in row and "future_path" not in row, "prediction input must exclude future labels")
    if "price_micros" in row:
        integer(row["price_micros"], 0, MICROS, "price_micros")
        integer(row.get("cost_micros", 0), 0, MICROS, "cost_micros")
    elif "cost_micros" in row:
        raise ValueError("cost_micros requires price_micros")
    return row

def observation(row):
    return {k:v for k,v in row.items() if k not in ("outcome", "future_path")}

def bayes(row, rng=None, endpoint=None):
    prior = row["prior"]
    if rng:
        prior = rng.uniform(*bounds(row, "prior_bounds", prior))
    elif endpoint:
        prior = bounds(row, "prior_bounds", prior)[0 if endpoint=="lo" else 1]
    groups = {}
    for e in sorted(row["evidence"], key=lambda e: e["id"]):
        llr = e["log_lr"]
        lo, hi = e.get("log_lr_bounds", [llr, llr])
        if rng:
            llr = rng.uniform(lo, hi)
        elif endpoint:
            llr = lo if endpoint=="lo" else hi
        groups.setdefault(e["group"], []).append((e.get("weight", 1), llr))
    # Temper and average within declared correlated groups; independent groups add log odds.
    contributions = {g: sum(w*x for w,x in vals)/len(vals) for g,vals in sorted(groups.items())}
    return sigmoid(logit(prior) + sum(contributions.values())), contributions

def fit_markov(rows):
    counts = [[1.0]*3 for _ in range(3)]
    hits = [[1.0,1.0] for _ in range(3)]  # [negative, positive] beta prior
    for r in rows:
        path = r["history"] + r["future_path"]
        for a,b in zip(path,path[1:]):
            counts[a][b] += 1
        hits[path[-1]][r["outcome"]] += 1
    return {"transition_counts":counts, "terminal_counts":hits}

def dirichlet(alpha, rng):
    values = [rng.gammavariate(a,1) for a in alpha]
    return [v/sum(values) for v in values]

def markov(model, row, rng=None):
    matrix = [dirichlet(c,rng) if rng else [v/sum(c) for v in c]
              for c in model["transition_counts"]]
    emissions = [rng.betavariate(c[1],c[0]) if rng else c[1]/sum(c)
                 for c in model["terminal_counts"]]
    dist = [float(k==row["history"][-1]) for k in range(3)]
    for _ in range(row["horizon_steps"]):
        dist = [sum(dist[i]*matrix[i][j] for i in range(3)) for j in range(3)]
    return sum(p*e for p,e in zip(dist,emissions)), dist

def feature_vector(prior,bayes_p,markov_p,model_p):
    return [1.0, logit(prior),logit(bayes_p),logit(markov_p),logit(model_p),
            entropy(bayes_p),entropy(markov_p),entropy(model_p)]

def vector(row, mm, rng=None):
    bp,_ = bayes(row)
    mp,_ = markov(mm,row,rng)
    prior = row["prior"]
    model_p = row["model_probability"]
    if rng:
        # Sample a single shared prior for Bayesian and stack components.
        prior = rng.uniform(*bounds(row,"prior_bounds",prior))
        same = dict(row, prior=prior, prior_bounds=[prior,prior])
        bp,_ = bayes(same,rng)
        model_p = rng.uniform(*bounds(row,"model_bounds",model_p))
    return feature_vector(prior,bp,mp,model_p)

def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b))

def logistic_loss(z,y):
    return max(z,0)-y*z+math.log1p(math.exp(-abs(z)))

def fit_logistic(xs, ys, reg=0.02, steps=700, monotone=False):
    """Convex penalized logistic loss; deterministic projected backtracking GD."""
    require(len(xs)==len(ys) and len(ys)>0, "empty fit")
    require(len(set(ys))==2, "fit requires both labels")
    d = len(xs[0])
    w = [0.0]*d
    def objective(v):
        return sum(logistic_loss(dot(v,x),y) for x,y in zip(xs,ys))/len(ys)+reg*sum(a*a for a in v[1:])/2
    loss=objective(w)
    for _ in range(steps):
        grad=[0.0]*d
        for x,y in zip(xs,ys):
            residual=sigmoid(dot(w,x))-y
            for j in range(d): grad[j]+=residual*x[j]
        grad=[g/len(ys)+(reg*w[j] if j else 0) for j,g in enumerate(grad)]
        rate=1.0
        while rate>1e-10:
            candidate=[a-rate*g for a,g in zip(w,grad)]
            if monotone: candidate[1]=max(0.0,candidate[1])
            next_loss=objective(candidate)
            if next_loss<=loss+1e-14: break
            rate*=0.5
        else: break
        change=max(abs(a-b) for a,b in zip(w,candidate))
        w,loss=candidate,next_loss
        if change<1e-8: break
    return w

def blend(artifact,x):
    score=dot(artifact["blend_weights"],x)
    return sigmoid(score), sigmoid(artifact["calibration"][0]+artifact["calibration"][1]*score)

def partition(rows):
    """Disjoint ordered base, stack, calibration and test segments with label purging."""
    rows=sorted(rows,key=lambda r:(r["as_of"],r["event_id"]))
    n=len(rows); require(n>=100,"at least 100 labeled rows required")
    require(len({r["event_id"] for r in rows})==n,"one forecast per unique event required in v0.1")
    borders=[0,int(n*.45),int(n*.65),int(n*.82),n]
    parts=[]
    for i in range(4):
        chunk=rows[borders[i]:borders[i+1]]
        if i<3:
            cutoff=rows[borders[i+1]]["as_of"]
            chunk=[r for r in chunk if r["resolution_at"]<cutoff and r["as_of"]<cutoff]
        require(len(chunk)>=10 and len({r["outcome"] for r in chunk})==2,
                f"partition {i} too small or lacks both classes after purging")
        parts.append(chunk)
    return parts

def metrics(ps, ys, bins=10):
    require(len(ps)==len(ys)>0,"no metrics")
    ps=[probability(p,"metric forecast") for p in ps]
    groups=[]
    for i in range(bins):
        idx=[j for j,p in enumerate(ps) if min(bins-1,int(p*bins))==i]
        if idx:
            mp=sum(ps[j] for j in idx)/len(idx); my=sum(ys[j] for j in idx)/len(idx)
            groups.append({"bin":i,"n":len(idx),"mean_forecast":mp,"observed_rate":my})
    return {"n":len(ys),"brier":sum((p-y)**2 for p,y in zip(ps,ys))/len(ys),
            "log_loss":-sum(y*math.log(clip(p))+(1-y)*math.log1p(-clip(p)) for p,y in zip(ps,ys))/len(ys),
            "ece":sum(g["n"]*abs(g["mean_forecast"]-g["observed_rate"]) for g in groups)/len(ys),
            "reliability_bins":groups}

def fit(rows):
    rows=[validate(r,True) for r in rows]
    rows=sorted(rows,key=lambda r:(r["as_of"],r["event_id"]))
    require(all(identity(r)==identity(rows[0]) for r in rows),"mixed estimator identity; fit separately")
    require(len({r["step_seconds"] for r in rows})==1,"mixed state step durations")
    base,stack,cal,test=partition(rows)
    mm=fit_markov(base)
    w=fit_logistic([vector(r,mm) for r in stack],[r["outcome"] for r in stack])
    cw=fit_logistic([[1.0,dot(w,vector(r,mm))] for r in cal],[r["outcome"] for r in cal],reg=.001,monotone=True)
    artifact={"version":VERSION,"estimator":identity(rows[0]),"feature_names":["intercept",*FEATURES],
              "markov":mm,"blend_weights":w,"calibration":cw,"step_seconds":rows[0]["step_seconds"],
              "base_rate":sum(r["outcome"] for r in base)/len(base),
              "training_dataset_hash":digest(base+stack+cal),
              "partition_counts":{"markov":len(base),"stack":len(stack),"calibration":len(cal),"holdout":len(test)},
              "fit_available_after":max(r["resolution_at"] for r in base+stack+cal)}
    artifact["artifact_id"]=digest(artifact)
    test_ps=[blend(artifact,vector(r,mm))[1] for r in test]
    y=[r["outcome"] for r in test]
    report={"artifact_id":artifact["artifact_id"],"holdout_hash":digest(test),"holdout_count":len(test),
            "calibrated":metrics(test_ps,y),"uncalibrated":metrics([blend(artifact,vector(r,mm))[0] for r in test],y),
            "prior_baseline":metrics([r["prior"] for r in test],y),"model_baseline":metrics([r["model_probability"] for r in test],y),
            "constant_baseline":metrics([artifact["base_rate"]]*len(test),y)}
    return artifact,report

def verify_artifact(a):
    require(a.get("version")==VERSION,"unsupported engine version")
    require(a.get("artifact_id")==digest({k:v for k,v in a.items() if k!="artifact_id"}),"artifact digest mismatch")
    require(a.get("feature_names")==["intercept",*FEATURES],"unsupported feature schema")
    return a

def entropy_range(lo,hi):
    return min(entropy(lo),entropy(hi)), 1.0 if lo<=.5<=hi else max(entropy(lo),entropy(hi))

def interval(a,row,markov_p):
    """Interval propagation for bounded input variation, with fitted Markov parameters fixed."""
    p0,p1=bounds(row,"prior_bounds",row["prior"]); m0,m1=bounds(row,"model_bounds",row["model_probability"])
    b0=bayes(row,endpoint="lo")[0]; b1=bayes(row,endpoint="hi")[0]
    ranges=[(1.,1.),(logit(p0),logit(p1)),(logit(b0),logit(b1)),
            (logit(markov_p),logit(markov_p)),(logit(m0),logit(m1)),
            entropy_range(b0,b1),(entropy(markov_p),entropy(markov_p)),entropy_range(m0,m1)]
    scores=[]
    for i in range(2):
        scores.append(sum((min if i==0 else max)(w*lo,w*hi) for w,(lo,hi) in zip(a["blend_weights"],ranges)))
    return [sigmoid(a["calibration"][0]+a["calibration"][1]*s) for s in scores]

def quantile(values,q):
    sorted_values=sorted(values); pos=(len(values)-1)*q; i=int(pos)
    return sorted_values[i]*(1-(pos-i))+sorted_values[min(i+1,len(values)-1)]*(pos-i)

def expected_value(p_q32,price,cost):
    """USD micros per share, floor rounding after fixed-point arithmetic."""
    integer(p_q32,0,SCALE,"p_q32")
    integer(price,0,MICROS,"price_micros"); integer(cost,0,MICROS,"cost_micros")
    numerator=p_q32*MICROS-(price+cost)*SCALE
    return numerator//SCALE

def predict(artifact,row,seed=2026,draws=512,rust_core=None):
    verify_artifact(artifact); validate(row)
    require(identity(row)==artifact["estimator"],"estimator identity differs from calibrated artifact")
    require(row["step_seconds"]==artifact["step_seconds"],"state time step differs from artifact")
    require(row["as_of"]>artifact["fit_available_after"],"forecast precedes training label availability")
    integer(seed,0,2**63-1,"seed"); integer(draws,1,100000,"draws")
    bp,groups=bayes(row); mp,dist=markov(artifact["markov"],row)
    uncal,p=blend(artifact,feature_vector(row["prior"],bp,mp,row["model_probability"]))
    input_hash=digest(row)
    rng=random.Random(int(digest([seed,artifact["artifact_id"],input_hash])[:16],16))
    samples=[blend(artifact,vector(row,artifact["markov"],rng))[1] for _ in range(draws)]
    p_q32=min(SCALE,max(0,round(p*SCALE)))
    out={"version":VERSION,"artifact_id":artifact["artifact_id"],"estimator":identity(row),
         "estimator_id":digest(identity(row)),"event_id":row["event_id"],"as_of":row["as_of"],
         "context_hash":row["context_hash"],"input_hash":input_hash,
         "probability":p,"p_q32":p_q32,"uncalibrated_probability":uncal,
         "components":{"prior":row["prior"],"bayesian":bp,"markov":mp,"model":row["model_probability"],
                       "temporal_state_distribution":dist,"evidence_group_log_odds":groups},
         "entropy_bits":entropy(p),"input_interval_fixed_markov":interval(artifact,row,mp),
         "scenario_interval_90":[quantile(samples,.05),quantile(samples,.95)],
         "scenario_mean":sum(samples)/len(samples),"scenario_draws":draws,"seed":seed}
    if "price_micros" in row:
        ev=expected_value(p_q32,row["price_micros"],row.get("cost_micros",0))
        if rust_core is not None:
            result=subprocess.run([str(Path(rust_core).resolve()),str(p_q32),str(row["price_micros"]),str(row.get("cost_micros",0))],
                                  check=True, capture_output=True,text=True,timeout=5)
            require(int(result.stdout.strip())==ev,"Rust/Python arithmetic mismatch")
        out["hypothetical_ev_micros_per_share"]=ev
        out["ev_is_research_preview"]=True
        out["rust_ev_verified"]=rust_core is not None
    out["forecast_id"]=digest(out)
    return out

def sample_state(rng, probs):
    u=rng.random(); cumulative=0
    for i,p in enumerate(probs):
        cumulative+=p
        if u<cumulative: return i
    return len(probs)-1

def synthetic(n=800,seed=73):
    rng=random.Random(seed)
    trans=[[.7,.25,.05],[.2,.6,.2],[.06,.24,.7]]
    ident={"model_id":"synthetic-model-v1","prompt_hash":digest("synthetic prompt"),
           "context_pipeline_hash":digest("synthetic states/evidence")}
    rows=[]
    for i in range(n):
        state=rng.randrange(3); history=[state]
        for j in range(5):
            state=sample_state(rng,trans[state]); history.append(state)
        as_of=1700000000+i*86400
        future=[]; horizon=rng.randint(1,5)
        for j in range(horizon):
            state=sample_state(rng,trans[state]); future.append(state)
        z=rng.gauss(0,1)
        p_true=sigmoid(-.2+1.1*(state-1)+.95*z)
        y=int(rng.random()<p_true)
        prior=sigmoid(-.15+.5*(history[-1]-1)+rng.gauss(0,.5))
        model_p=sigmoid(.7*z+.55*(history[-1]-1)+rng.gauss(0,.8))
        llr=.8*z+rng.gauss(0,.45)
        row={"event_id":f"synthetic-{i:05}","as_of":as_of,"resolution_at":as_of+horizon*3600,"step_seconds":3600,
             "estimator":ident,"context_hash":digest([i,history,llr]),
             "prior":prior,"prior_bounds":[max(0,prior-.03),min(1,prior+.03)],
             "model_probability":model_p,"model_bounds":[max(0,model_p-.08),min(1,model_p+.08)],
             "history":history,"horizon_steps":horizon,"outcome":y,"future_path":future,
             "evidence":[{"id":"signal-"+str(i),"group":"signal","observed_at":as_of,"log_lr":llr,
                          "log_lr_bounds":[llr-.25,llr+.25],"weight":.9}],
             "price_micros":round(prior*MICROS),"cost_micros":2500}
        rows.append(row)
    return rows

def load(path):
    with Path(path).open(encoding="utf-8") as f: return json.load(f)
def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("generate"); a.add_argument("--out",required=True); a.add_argument("--n",type=int,default=800); a.add_argument("--seed",type=int,default=73)
    a=s.add_parser("train"); a.add_argument("--data",required=True); a.add_argument("--artifact",required=True); a.add_argument("--report",required=True)
    a=s.add_parser("predict"); a.add_argument("--artifact",required=True); a.add_argument("--input",required=True); a.add_argument("--draws",type=int,default=512); a.add_argument("--seed",type=int,default=2026); a.add_argument("--out"); a.add_argument("--rust-core",help="path to compiled sovereign-ev binary")
    a=s.add_parser("demo"); a.add_argument("--outdir",default="demo-results"); a.add_argument("--n",type=int,default=800)
    args=p.parse_args()
    if args.cmd=="generate":
        save(args.out,synthetic(args.n,args.seed))
    elif args.cmd=="train":
        artifact,report=fit(load(args.data)); save(args.artifact,artifact); save(args.report,report)
    elif args.cmd=="predict":
        result=predict(load(args.artifact),load(args.input),args.seed,args.draws,args.rust_core)
        if args.out: save(args.out,result)
        else: print(json.dumps(result,indent=2))
    elif args.cmd=="demo":
        dest=Path(args.outdir); dest.mkdir(parents=True,exist_ok=True)
        rows=synthetic(args.n); artifact,report=fit(rows)
        sample=observation(rows[-1]); prediction=predict(artifact,sample)
        for name,val in [("synthetic-data",rows),("artifact",artifact),("report",report),("example-input",sample),("example-forecast",prediction)]:
            save(dest/(name+".json"),val)
        print(json.dumps({"synthetic_only":True,"holdout":{k:{m:v[m] for m in ("brier","log_loss","ece")} for k,v in report.items() if isinstance(v,dict) and "brier" in v},"forecast":prediction},indent=2))
if __name__=="__main__":
    main()
