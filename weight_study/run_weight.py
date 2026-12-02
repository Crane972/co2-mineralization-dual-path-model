"""Run the paired sampling-weight experiment from its synthetic input seeds."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import NormalDist
import time

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
TIMES = np.array([.25,.5,1.,1.5,2.,3.])
N = 192
NODES = 65536
COV_W = .05**2*np.eye(6)+.02**2*np.ones((6,6))
COV_C = .8**2*np.eye(6)+.25**2*np.ones((6,6))
INV_C = np.linalg.inv(COV_C)
FACT_W = np.linalg.inv(np.linalg.cholesky(COV_W)).T
METHODS = ("F", "H", "U", "A")
SCENARIOS = (.70,.80,.90)
COLS = ["mae_pctI","coverage_pct","over_pct","width_pctI","bias_pctI"]

def response(p, w):
    # Vectorized analytic solution of archived model.py/features() for its two paths.
    if np.ndim(w):
        w=np.asarray(w)[:,None]
    V,kp,cb,old=(a[:,None] for a in p[:,:4].T)
    t=TIMES[None,:]
    on=np.minimum(1.,t)
    after=np.maximum(t-1.,0.)
    dic=np.zeros((len(p),6))
    d_inj=np.zeros_like(dic)
    z=np.zeros(len(p))
    def itg(l,t):
        return np.expm1(l*t)/l
    for q,frac in [(.8,w),(.2,1-w)]:
        v=.5*V
        rate=q/v
        sm=rate+kp+.03
        gap=np.sqrt(sm**2-4*rate*.03)
        l1=(-sm+gap)/2
        l2=(-sm-gap)/2
        h1=(-rate-kp-l2)/gap
        h2=(l1+rate+kp)/gap
        g=kp/gap
        p1=itg(l1,on)*np.exp(l1*after)
        p2=itg(l2,on)*np.exp(l2*after)
        ai=q*(h1*p1+h2*p2)
        pi=q*g*(p1-p2)
        def bg(l):
            return cb*v*np.exp(l*t)+cb*q*itg(l,t)+.12*.5*old*np.exp(-.12*t)*itg(l+.12,t)
        ab=h1*bg(l1)+h2*bg(l2)
        dic+=(ai+ab)*frac/v
        d_inj+=ai*frac/v
        z+=pi[:,-1]
    return dic,d_inj/dic,z

def draw_parameters(n,seed,D):
    r=np.random.default_rng(seed)
    return np.column_stack((np.clip(np.exp(r.normal(0,.5,n)),.2,6),
                            np.clip(np.exp(r.normal(np.log(.8),.65,n)),.08,3),
                            r.uniform(.05,.6,n),r.uniform(0,.8,n),
                            r.normal(-8,1,n),r.normal(-8-D,.4,n)))

def generate(n, D, w, paramseed, noiseseed, auxseed):
    p=draw_parameters(n,paramseed,D)
    dic,f,z=response(p,w)
    db,di=p[:,4,None],p[:,5,None]
    rng=np.random.default_rng(noiseseed)
    out={"W":dic+rng.normal(size=(n,6))@np.linalg.cholesky(COV_W).T}
    C_raw=np.column_stack((db+(di-db)*f,db[:,0],di[:,0]))
    c8=np.diag([.8**2]*6+[.4**2]*2)
    c8[:6,:6]+=.25**2
    out["C"]=C_raw+rng.normal(size=(n,8))@np.linalg.cholesky(c8).T
    rng.normal(size=(n,6)) # archive generates tracer noise before G
    out["G"]=np.column_stack((np.log(p[:,0]),p[:,3],p[:,2]))+rng.normal(size=(n,3))*[.25,.15,.05]
    out["aux"]=float(w)+.05*np.random.default_rng(auxseed).normal(size=n)
    return out,z

def qa_archive(folder):
    md={}
    for ci,D in [(2,2),(3,20)]:
        for name,w in [('base',.90),('weight_070',.70)]:
            f=folder/f'p3_confirm_{ci}_{name}.npz'
            with np.load(f) as archive:
                seed=61130000+1000*ci
                data,z=generate(1024,D,w,seed+5,seed+6,1)
                o=archive['observation']
                e=np.max(np.abs(np.column_stack((data['W']-o[:,:6],data['G']-o[:,12:15],
                          data['C']-np.column_stack((o[:,18:24],o[:,-2:])),z-archive['truth']))))
                md[f.name]={"max_abs_observation_or_inventory_error":float(e),"sha256":hashlib.sha256(f.read_bytes()).hexdigest()}
                assert e<1e-10,(f,e)
    return md

def prior(seed):
    u=np.empty((NODES,5))
    shift=np.random.default_rng(seed).random(5)
    for j,b in enumerate([2,3,5,7,11]):
        ints=np.arange(1,NODES+1)
        out=np.zeros(NODES)
        radix=1/b
        while np.any(ints):
            out+=radix*(ints%b)
            ints//=b
            radix/=b
        u[:,j]=(out+shift[j])%1.
    nd=NormalDist().inv_cdf
    def normal(col):
        return np.fromiter((nd(v) for v in u[:,col]),float,count=NODES)
    phys=np.column_stack((np.clip(np.exp(.5*normal(0)),.2,6),np.clip(np.exp(np.log(.8)+.65*normal(1)),.08,3),
                          .05+.55*u[:,2],.8*u[:,3]))
    return phys,.5+.5*u[:,4]

def isotope_terms(f):
    f_inv=f@INV_C
    b=f_inv.sum(1)
    bb=(f_inv*f).sum(1)
    t=INV_C.sum()
    aa=t-2*b+bb
    ab=b-bb
    va=.16/1.16
    vb=.08
    a=aa+1/va
    d=bb+1/vb
    det=a*d-ab**2
    return f_inv,b,bb,ab,a,d,det,np.log(det*va*vb)

def iso_ll(c,D,terms):
    f_inv,b,bb,ab,a,d,det,logdet=terms
    ma=-8.+(c[:,-2]+8.)/1.16
    mb=-8.-D+.5*(c[:,-1]+8.+D)
    dif=(mb-ma)[:,None]
    s=c[:,:6]-ma[:,None]
    si=s@INV_C
    sy=(s*si).sum(1)[:,None]
    sf=s@f_inv.T
    b0=sf-dif*bb
    a0=si.sum(1)[:,None]-sf-dif*ab
    rr=sy-2*dif*sf+dif*dif*bb
    return -.5*(rr-(d*a0*a0-2*ab*a0*b0+a*b0*b0)/det+logdet)

def summarize(ll,z):
    wt=np.exp(ll-np.max(ll,axis=1)[:,None])
    tot=wt.sum(1)
    mean=(wt@z)/tot
    cdf=np.cumsum(wt,axis=1)
    lo=np.array([z[np.searchsorted(c,l*.05)] for c,l in zip(cdf,tot)])
    hi=np.array([z[np.searchsorted(c,l*.95)] for c,l in zip(cdf,tot)])
    return np.column_stack((mean,lo,hi))

def run_inference(node_seed,queries):
    p,omega=prior(node_seed)
    result={}
    for tag,w in [('F',.8),('H',.9),('U',omega)]:
        dic,f,z=response(p,w)
        order=np.argsort(z)
        z=z[order]
        zz=dic[order]@FACT_W
        wn=(zz*zz).sum(1)
        gg=(np.column_stack((np.log(p[:,0]),p[:,3],p[:,2]))/[.25,.15,.05])[order]
        gn=(gg*gg).sum(1)
        iso=isotope_terms(f[order])
        for (ctx,w0),(obs,truth) in queries.items():
            ow=obs['W']@FACT_W
            og=obs['G']/[.25,.15,.05]
            out=[]
            extra=[]
            for begin in range(0,len(ow),12):
                sl=slice(begin,begin+12)
                ll=ow[sl]@zz.T-.5*wn
                if ctx==2:
                    ll+=og[sl]@gg.T-.5*gn
                else:
                    ll+=iso_ll(obs['C'][sl],20,iso)
                out.append(summarize(ll,z))
                if tag=='U':
                    adjustment=-.5*((obs['aux'][sl,None]-omega[order][None,:])/.05)**2
                    extra.append(summarize(ll+adjustment,z))
            result[ctx,w0,tag]=np.concatenate(out)
            if extra: result[ctx,w0,'A']=np.concatenate(extra)
    return result

def row_metrics(p,y):
    e=p[:,0]-y
    return 100*np.column_stack((abs(e),(p[:,1]<=y)&(y<=p[:,2]),e>.10,p[:,2]-p[:,1],e))

def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as file:
        wr=csv.DictWriter(file,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def main():
    par=argparse.ArgumentParser()
    par.add_argument('--output-dir', type=Path, required=True)
    par.add_argument('--archive-results', type=Path,
                     help='Optional previously saved perturbation checkpoints for an additional comparison.')
    args=par.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    begin=time.time()
    qa = {'performed': False}
    if args.archive_results:
        qa = {'performed': True, 'checks': qa_archive(args.archive_results)}
        print('Archived generator match',qa,flush=True)
    queries={(ctx,w):generate(N,D,w,26111801+k,26111811+k,26111821+k) for k,(ctx,D) in enumerate([(2,2),(3,20)]) for w in SCENARIOS}
    np.savez_compressed(output/'test_inputs.npz',**{f'c{ctx}_w{w:.2f}_{key}':v for (ctx,w),(data,y) in queries.items() for key,v in dict(data,truth=y).items()})
    summaries=[]
    pairs=[]
    predictions=[]
    for pool in range(2):
        results=run_inference(26111831+pool,queries)
        for (ctx,w),(data,y) in queries.items():
            stats={}
            for method in METHODS:
                p=results[ctx,w,method]
                m=row_metrics(p,y)
                stats[method]=m
                summaries.append(dict(pool=pool,context=ctx,weight=w,method=method,n=len(y),**dict(zip(COLS,m.mean(0)))))
                for ix,(v,(mean,lo,hi)) in enumerate(zip(y,p)):
                    predictions.append(dict(pool=pool,context=ctx,weight=w,method=method,system=ix,truth=v,mean=mean,lower90=lo,upper90=hi))
            rng=np.random.default_rng(26111850+ctx)
            inds=rng.integers(len(y),size=(2000,len(y)))
            for lhs,rhs in [('A','F'),('U','F'),('A','H'),('A','U'),('H','F')]:
                diff=stats[lhs]-stats[rhs]
                ci=np.quantile(diff[inds].mean(1),[.025,.975],axis=0)
                pairs.append(dict(pool=pool,context=ctx,weight=w,lhs=lhs,rhs=rhs,**{key+suffix:val for key,d,l,h in zip(COLS,diff.mean(0),*ci) for suffix,val in [('_diff',d),('_lo',l),('_hi',h)]}))
        print('Finished pool',pool,'elapsed seconds',time.time()-begin,flush=True)
        save_csv(output/'metrics.csv',summaries)
        save_csv(output/'paired.csv',pairs)
        save_csv(output/'predictions.csv',predictions)
    meta=dict(protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),archive_QA=qa,systems_per_context=N,integration_nodes=NODES,pools=2,runtime_seconds=time.time()-begin)
    (output/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
