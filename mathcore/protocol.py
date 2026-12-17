"""Versioned dependency-free numeric protocol for persistent native workers.

M1 config: 9 transition counts, 6 terminal counts, 8 blend weights, 2 calibration values.
P1 job: seq, seed, state, horizon, draws, prior/lo/hi, model/lo/hi,
        price, cost, N, then N tuples of normalized weight, logLR, lo, hi.
R1 result: seq, p, raw, markov, bayes, entropy, q32, EV, input lo/hi,
           scenario lo/hi/mean (NA when draws=0), terminal state probabilities.
"""
from __future__ import annotations
import math
import sys

EPS = 1e-6
SCALE = 1 << 32
MASK = (1 << 64) - 1
TWO53 = 1 << 53

class RNG:
    """SplitMix64 + Box-Muller + Marsaglia-Tsang; same design in Rust."""
    def __init__(self, seed):
        self.state = seed & MASK
    def uniform(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        z ^= z >> 31
        return ((z >> 11) + .5) / TWO53
    def normal(self):
        return math.sqrt(-2*math.log(self.uniform()))*math.cos(2*math.pi*self.uniform())
    def gamma(self, a):
        if not 1 <= a <= 1e12:
            raise ValueError("gamma shape out of range")
        d = a-1/3
        c = 1/math.sqrt(9*d)
        for _ in range(10000):
            x = self.normal(); v = 1+c*x
            if v <= 0:
                continue
            v = v*v*v
            u = self.uniform()
            if u < 1-.0331*x**4 or math.log(u) < .5*x*x+d*(1-v+math.log(v)):
                return d*v
        raise RuntimeError("gamma sampler did not converge")
    def between(self,lo,hi):
        return lo+(hi-lo)*self.uniform()

def sig(x):
    if x >= 0: return 1/(1+math.exp(-x))
    e=math.exp(x); return e/(1+e)
def logit(p):
    p=min(1-EPS,max(EPS,p)); return math.log(p)-math.log1p(-p)
def entropy(p):
    return 0.0 if p==0 or p==1 else -p*math.log2(p)-(1-p)*math.log2(1-p)
def entropy_range(lo,hi):
    a,b=entropy(lo),entropy(hi)
    return (min(a,b),1.0 if lo<=.5<=hi else max(a,b))
def finite(x, lo, hi):
    x=float(x)
    if not math.isfinite(x) or not lo<=x<=hi: raise ValueError("invalid numeric field")
    return x
def int_field(x,lo,hi):
    if not isinstance(x,str) or not x or x.strip()!=x or any(c not in "0123456789-" for c in x):
        raise ValueError("invalid integer field")
    v=int(x)
    if not lo<=v<=hi: raise ValueError("integer outside range")
    return v

def parse_model(line):
    f=line.split()
    if len(f)!=26 or f[0]!="M1": raise ValueError("invalid config frame")
    x=[finite(v,1,1e12) for v in f[1:16]]
    w=[finite(v,-1e6,1e6) for v in f[16:24]]
    cal=[finite(f[24],-1e6,1e6),finite(f[25],0,1e6)]
    return ([x[i:i+3] for i in range(0,9,3)],[x[i:i+2] for i in range(9,15,2)],w,cal)

def parse_job(line):
    f=line.split()
    if len(f)<15 or f[0]!="P1": raise ValueError("invalid job frame")
    seq=int_field(f[1],0,2**64-1); seed=int_field(f[2],0,MASK)
    state=int_field(f[3],0,2); horizon=int_field(f[4],1,100); draws=int_field(f[5],0,100000)
    p,pl,ph,m,ml,mh=[finite(v,0,1) for v in f[6:12]]
    if not pl<=p<=ph or not ml<=m<=mh: raise ValueError("bad probability bounds")
    price=int_field(f[12],-1,1_000_000); cost=int_field(f[13],0,1_000_000)
    if price==-1 and cost!=0: raise ValueError("cost needs price")
    n=int_field(f[14],0,1000)
    if len(f)!=15+4*n: raise ValueError("bad evidence count")
    ev=[]
    for i in range(n):
        w=finite(f[15+4*i],0,1)
        ll,lo,hi=[finite(v,-30,30) for v in f[16+4*i:19+4*i]]
        if not lo<=ll<=hi: raise ValueError("bad likelihood bounds")
        ev.append((w,ll,lo,hi))
    return seq,seed,state,horizon,draws,(p,pl,ph),(m,ml,mh),price,cost,ev

def normalize(v):
    s=sum(v); return [x/s for x in v]
def markov(model,state,horizon,rng=None):
    tc,ec,_,_=model
    mat=[normalize([rng.gamma(a) for a in row] if rng else row) for row in tc]
    terminal=[normalize([rng.gamma(a) for a in row] if rng else row)[1] for row in ec]
    dist=[float(i==state) for i in range(3)]
    for _ in range(horizon):
        dist=[sum(dist[i]*mat[i][j] for i in range(3)) for j in range(3)]
    return min(1.0,max(0.0,sum(a*b for a,b in zip(dist,terminal)))),dist
def fuse(model,prior,bayes,markov_p,model_p):
    w,cal=model[2],model[3]
    x=[1,logit(prior),logit(bayes),logit(markov_p),logit(model_p),
       entropy(bayes),entropy(markov_p),entropy(model_p)]
    raw=sum(a*b for a,b in zip(w,x))
    return sig(cal[0]+cal[1]*raw),sig(raw)
def quantile(xs,q):
    k=(len(xs)-1)*q;i=int(k);f=k-i
    return xs[i]*(1-f)+xs[min(i+1,len(xs)-1)]*f

def score(model,job):
    seq,seed,state,horizon,draws,pr,mp,price,cost,evidence=job
    prior,pl,ph=pr; model_p,ml,mh=mp
    m,dist=markov(model,state,horizon)
    bp=sig(logit(prior)+sum(w*ll for w,ll,_,_ in evidence))
    p,raw=fuse(model,prior,bp,m,model_p)
    b0=sig(logit(pl)+sum(w*lo for w,_,lo,_ in evidence))
    b1=sig(logit(ph)+sum(w*hi for w,_,_,hi in evidence))
    ranges=[(1,1),(logit(pl),logit(ph)),(logit(b0),logit(b1)),(logit(m),logit(m)),
            (logit(ml),logit(mh)),entropy_range(b0,b1),(entropy(m),entropy(m)),entropy_range(ml,mh)]
    w,cal=model[2],model[3]
    low=sum(min(a*l,a*h) for a,(l,h) in zip(w,ranges))
    high=sum(max(a*l,a*h) for a,(l,h) in zip(w,ranges))
    q32=round(p*SCALE)
    ev=None if price<0 else (q32*1_000_000-(price+cost)*SCALE)//SCALE
    scenario=[None]*3
    if draws:
        rng=RNG(seed); xs=[]
        for _ in range(draws):
            pp=rng.between(pl,ph)
            bb=sig(logit(pp)+sum(w*rng.between(lo,hi) for w,_,lo,hi in evidence))
            mm,_=markov(model,state,horizon,rng)
            mod=rng.between(ml,mh)
            xs.append(fuse(model,pp,bb,mm,mod)[0])
        xs.sort()
        scenario=[quantile(xs,.05),quantile(xs,.95),sum(xs)/len(xs)]
    return [seq,p,raw,m,bp,entropy(p),q32,ev,sig(cal[0]+cal[1]*low),
            sig(cal[0]+cal[1]*high),*scenario,*dist]

def output(values):
    return "R1\t"+"\t".join("NA" if x is None else str(x) for x in values)

def main():
    model=parse_model(sys.stdin.readline())
    print("OK1",flush=True)
    for line in sys.stdin:
        if not line.strip(): continue
        print(output(score(model,parse_job(line))),flush=True)
if __name__=="__main__":
    main()
