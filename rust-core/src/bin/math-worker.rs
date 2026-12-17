//! Persistent numeric worker; all I/O is versioned numeric frames over stdin/stdout.
use std::io::{self, BufRead, Write};
use sovereign_ev::expected_value;
const EPS:f64=1e-6;
const Q:f64=4294967296.0;
type E = Box<dyn std::error::Error>;
type R<T> = Result<T,E>;
fn ensure(ok:bool,msg:&str)->R<()> { if ok {Ok(())} else {Err(msg.to_owned().into())} }
fn number(s:&str,lo:f64,hi:f64)->R<f64>{ let v:f64=s.parse()?; ensure(v.is_finite() && v>=lo && v<=hi,"invalid numeric field")?;Ok(v)}
fn uint(s:&str,lo:u64,hi:u64)->R<u64>{let v:u64=s.parse()?;ensure(v>=lo&&v<=hi,"integer outside range")?;Ok(v)}
fn sig(x:f64)->f64 { if x>=0. {1./(1.+(-x).exp())} else {let e=x.exp();e/(1.+e)} }
fn logit(p:f64)->f64 {let p=p.clamp(EPS,1.-EPS);p.ln()-(-p).ln_1p()}
fn entropy(p:f64)->f64{ if p==0.||p==1.{0.}else{-p*p.log2()-(1.-p)*(1.-p).log2()} }
fn entropy_range(lo:f64,hi:f64)->(f64,f64){let a=entropy(lo);let b=entropy(hi);(a.min(b),if lo<=0.5&&hi>=0.5{1.}else{a.max(b)})}
struct Rng(u64);
impl Rng {
    fn uniform(&mut self)->f64 {
        self.0=self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z=self.0;
        z=(z^(z>>30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z=(z^(z>>27)).wrapping_mul(0x94D049BB133111EB);
        z^=z>>31;
        (((z>>11) as f64)+0.5)/9007199254740992.
    }
    fn normal(&mut self)->f64 {(-2.*self.uniform().ln()).sqrt()*(2.*std::f64::consts::PI*self.uniform()).cos()}
    fn gamma(&mut self,a:f64)->R<f64>{
        ensure((1.0..=1e12).contains(&a),"gamma shape outside range")?;
        let d=a-1./3.; let c=1./(9.*d).sqrt();
        for _ in 0..10000{
            let x=self.normal();let mut v=1.+c*x;
            if v<=0.{continue;} v=v*v*v;
            let u=self.uniform();
            if u<1.-0.0331*x.powi(4)||u.ln()<0.5*x*x+d*(1.-v+v.ln()){return Ok(d*v);}
        }
        Err("gamma sampler did not converge".into())
    }
    fn between(&mut self,lo:f64,hi:f64)->f64{lo+(hi-lo)*self.uniform()}
}
struct Model{tc:[[f64;3];3],ec:[[f64;2];3],w:[f64;8],cal:[f64;2]}
struct Job{seq:u64,seed:u64,state:usize,horizon:usize,draws:usize,pr:[f64;3],mp:[f64;3],price:Option<u64>,cost:u64,ev:Vec<[f64;4]>}
fn parse_model(line:&str)->R<Model>{
    let f:Vec<_>=line.split_whitespace().collect();
    ensure(f.len()==26&&f[0]=="M1","invalid config frame")?;
    let mut tc=[[0.;3];3];let mut ec=[[0.;2];3];let mut w=[0.;8];
    for i in 0..3{for j in 0..3{tc[i][j]=number(f[1+i*3+j],1.,1e12)?;}}
    for i in 0..3{for j in 0..2{ec[i][j]=number(f[10+i*2+j],1.,1e12)?;}}
    for i in 0..8{w[i]=number(f[16+i],-1e6,1e6)?;}
    Ok(Model{tc,ec,w,cal:[number(f[24],-1e6,1e6)?,number(f[25],0.,1e6)?]})
}
fn parse_job(line:&str)->R<Job>{
    let f:Vec<_>=line.split_whitespace().collect();
    ensure(f.len()>=15&&f[0]=="P1","invalid job frame")?;
    let seq=uint(f[1],0,u64::MAX)?;let seed=uint(f[2],0,u64::MAX)?;
    let state=uint(f[3],0,2)? as usize;let horizon=uint(f[4],1,100)? as usize;let draws=uint(f[5],0,100000)? as usize;
    let mut pr=[0.;3];let mut mp=[0.;3];
    for i in 0..3{pr[i]=number(f[6+i],0.,1.)?;mp[i]=number(f[9+i],0.,1.)?;}
    ensure(pr[1]<=pr[0]&&pr[0]<=pr[2]&&mp[1]<=mp[0]&&mp[0]<=mp[2],"bad probability bounds")?;
    let price=if f[12]=="-1"{None}else{Some(uint(f[12],0,1_000_000)?)};
    let cost=uint(f[13],0,1_000_000)?;ensure(price.is_some()||cost==0,"cost needs price")?;
    let n=uint(f[14],0,1000)? as usize;ensure(f.len()==15+4*n,"bad evidence count")?;
    let mut ev=Vec::with_capacity(n);
    for i in 0..n{let k=15+4*i;let v=[number(f[k],0.,1.)?,number(f[k+1],-30.,30.)?,number(f[k+2],-30.,30.)?,number(f[k+3],-30.,30.)?];
        ensure(v[2]<=v[1]&&v[1]<=v[3],"bad likelihood bounds")?;ev.push(v);}
    Ok(Job{seq,seed,state,horizon,draws,pr,mp,price,cost,ev})
}
fn normalize<const N:usize>(mut a:[f64;N])->[f64;N]{let s:f64=a.iter().sum();for x in &mut a{*x/=s;}a}
fn markov(m:&Model,state:usize,horizon:usize,mut rng:Option<&mut Rng>)->R<(f64,[f64;3])>{
    let mut mat=m.tc;let mut terminal=m.ec;
    if let Some(r)=rng.as_mut(){for row in &mut mat{for a in row{*a=r.gamma(*a)?;}}}
    for row in &mut mat{*row=normalize(*row);}
    if let Some(r)=rng.as_mut(){for row in &mut terminal{for a in row{*a=r.gamma(*a)?;}}}
    for row in &mut terminal{*row=normalize(*row);}
    let mut d=[0.;3];d[state]=1.;
    for _ in 0..horizon{let mut next=[0.;3];for j in 0..3{for i in 0..3{next[j]+=d[i]*mat[i][j];}}d=next;}
    Ok(((0..3).map(|i|d[i]*terminal[i][1]).sum::<f64>().clamp(0.,1.),d))
}
// Cache the exact posterior-mean state propagation for the 3 x 100 supported
// point-forecast combinations. Sampling bypasses this immutable point cache.
type PointCache = [[(f64,[f64;3]);100];3];
fn point_cache(m:&Model)->PointCache {
    let mat=m.tc.map(|row|normalize(row));
    let terminal=m.ec.map(|row|normalize(row));
    let mut cache=[[(0.0,[0.0;3]);100];3];
    for state in 0..3 {
        let mut d=[0.;3];d[state]=1.;
        for h in 0..100 {
            let mut next=[0.;3];
            for j in 0..3 {for i in 0..3{next[j]+=d[i]*mat[i][j];}}
            d=next;
            cache[state][h]=((0..3).map(|i|d[i]*terminal[i][1]).sum::<f64>().clamp(0.,1.),d);
        }
    }
    cache
}
fn fuse(m:&Model,p:f64,b:f64,t:f64,a:f64)->(f64,f64){
    let x=[1.,logit(p),logit(b),logit(t),logit(a),entropy(b),entropy(t),entropy(a)];
    let raw:f64=m.w.iter().zip(x).map(|(w,v)|w*v).sum();
    (sig(m.cal[0]+m.cal[1]*raw),sig(raw))
}
fn q32(p:f64)->u64{
    // Nearest-even rounding, compatible with Python round for representable ties.
    let x=p*Q;let a=x.floor();let f=x-a;
    (if f>0.5||(f==0.5&&(a as u64)%2==1){a+1.}else{a}) as u64
}
fn quantile(xs:&[f64],q:f64)->f64{let k=(xs.len()-1) as f64*q;let i=k as usize;let f=k-i as f64;xs[i]*(1.-f)+xs[(i+1).min(xs.len()-1)]*f}
fn score(m:&Model,cache:&PointCache,j:&Job)->R<String>{
    let (t,d)=cache[j.state][j.horizon-1];
    let b=sig(logit(j.pr[0])+j.ev.iter().map(|v|v[0]*v[1]).sum::<f64>());
    let (p,raw)=fuse(m,j.pr[0],b,t,j.mp[0]);
    let b0=sig(logit(j.pr[1])+j.ev.iter().map(|v|v[0]*v[2]).sum::<f64>());
    let b1=sig(logit(j.pr[2])+j.ev.iter().map(|v|v[0]*v[3]).sum::<f64>());
    let ranges=[(1.,1.),(logit(j.pr[1]),logit(j.pr[2])),(logit(b0),logit(b1)),(logit(t),logit(t)),(logit(j.mp[1]),logit(j.mp[2])),entropy_range(b0,b1),(entropy(t),entropy(t)),entropy_range(j.mp[1],j.mp[2])];
    let mut lo=0.;let mut hi=0.;for (w,(l,h)) in m.w.iter().zip(ranges){lo+=(w*l).min(w*h);hi+=(w*l).max(w*h);}
    let q=q32(p);
    let ev=match j.price{Some(price)=>expected_value(q,price,j.cost)?.to_string(),None=>"NA".to_string()};
    let mut s=["NA".to_string(),"NA".to_string(),"NA".to_string()];
    if j.draws>0{
        let mut rng=Rng(j.seed);let mut xs=Vec::with_capacity(j.draws);
        for _ in 0..j.draws{
            let pp=rng.between(j.pr[1],j.pr[2]);
            let ll:f64=j.ev.iter().map(|v|v[0]*rng.between(v[2],v[3])).sum();
            let bb=sig(logit(pp)+ll);
            let (tt,_)=markov(m,j.state,j.horizon,Some(&mut rng))?;
            let aa=rng.between(j.mp[1],j.mp[2]);
            xs.push(fuse(m,pp,bb,tt,aa).0);
        }
        xs.sort_by(f64::total_cmp);s=[quantile(&xs,0.05).to_string(),quantile(&xs,0.95).to_string(),(xs.iter().sum::<f64>()/xs.len() as f64).to_string()];
    }
    Ok(format!("R1\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        j.seq,p,raw,t,b,entropy(p),q,ev,sig(m.cal[0]+m.cal[1]*lo),sig(m.cal[0]+m.cal[1]*hi),s[0],s[1],s[2],d[0],d[1],d[2]))
}
fn main()->R<()>{
    let stdin=io::stdin();let mut lines=stdin.lock().lines();
    let cfg=lines.next().ok_or("missing config")??;let m=parse_model(&cfg)?;let cache=point_cache(&m);
    let stdout=io::stdout();let mut out=io::BufWriter::new(stdout.lock());
    writeln!(out,"OK1")?;out.flush()?;
    for line in lines{let line=line?;if line.trim().is_empty(){continue;}let j=parse_job(&line)?;writeln!(out,"{}",score(&m,&cache,&j)?)?;out.flush()?;}
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn fixed_point(){assert_eq!(q32(0.5),1<<31);assert_eq!(q32(1.),1_u64<<32);}
    #[test]fn rng_replay(){let mut a=Rng(42);let mut b=Rng(42);for _ in 0..100{assert_eq!(a.uniform(),b.uniform());}}
    #[test]fn cached_markov_matches_uncached(){
        let m=Model{tc:[[3.,2.,1.],[1.,4.,2.],[2.,1.,4.]],ec:[[2.,1.],[4.,5.],[1.,5.]],w:[0.;8],cal:[0.,1.]};
        let c=point_cache(&m);
        for state in 0..3 {for horizon in [1,5,100] {assert_eq!(c[state][horizon-1],markov(&m,state,horizon,None).unwrap());}}
    }
    #[test]fn rejects_bad_frame(){assert!(parse_model("M1 1").is_err());assert!(parse_job("P1 0").is_err());}
}
