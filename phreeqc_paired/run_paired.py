"""Paired PHREEQC sample mixtures and dual-path inverse benchmark."""
import csv
import hashlib
import json
import argparse
from pathlib import Path
from statistics import NormalDist
import numpy as np

T = np.array([.25, .5, 1., 1.5, 2., 3.])
BT = np.array([1., 2., 3.])
Q = np.array([.8, .2])
W = (.7, .8, .9)
GROUPS = ('WT', 'WTGB')
METHODS = ('F', 'H', 'U', 'K')
L = np.linalg.cholesky(np.linalg.inv(.05**2*np.eye(6)+.02**2*np.ones((6,6))))


def write(name, rows):
    with open(OUT/name, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(case):
    return np.genfromtxt(SOURCE/'reference_runs'/case/'mass_and_observation.csv', delimiter=',', names=True)


def record(d, clock):
    return np.array([np.interp(T,d[clock],d[x]) for x in ('DIC','tracer')])


def boundary(d):
    return np.interp(BT, d['day'], d['out'])/.01


def build(archive):
    cases, sources = [], []
    for family in ('R0','R1a','R1b','R2'):
        for rate in ('0.001','0.003','0.01'):
            ids = [next(i for i,r in archive.items() if r['family']==family and
                        float(r['volume'])==v and float(r['rate'])==float(rate)) for v in (.5,2.)]
            paths = [load(i) for i in ids]
            for i,d in zip(ids,paths,strict=True):
                fp = SOURCE/'reference_runs'/i/'mass_and_observation.csv'
                sources.append(dict(case=i, sha256=hashlib.sha256(fp.read_bytes()).hexdigest()))
                assert abs(d['day'][-1]-3)<1e-9 and abs(d['injected'][-1]-.01)<1e-12
                assert abs(d['solid'][-1]/.01-float(archive[i]['final_z']))<1e-12
                assert np.max(abs(d['aq']+d['solid']+d['out']-d['injected']))<1e-10
            aq,z,out,I = [sum(q*d[key][-1] for q,d in zip(Q,paths,strict=True))
                          for key in ('aq','solid','out','injected')]
            closure = (aq+z+out-I)/I
            assert abs(closure)<1e-9
            data = np.array([record(d,'effluent_day') for d in paths])
            alt = np.array([record(d,'day') for d in paths])
            info = dict(case=f'{family}_k{rate}', family=family, rate=rate, fast=ids[0], slow=ids[1],
                        z=z/I, aq=aq, solid=z, out=out, injected=I, relative_closure=closure,
                        dic_contrast_rms=np.sqrt(np.mean((data[0,0]-data[1,0])**2)))
            cases.append((info,data,alt,Q@np.array([boundary(d) for d in paths])))
    return cases,sources


def halton(n,seed):
    shifts=np.random.default_rng(seed).random(3)
    columns=[]
    for b,offset in zip((2,3,5),shifts,strict=True):
        index=np.arange(1,n+1)
        x=np.zeros(n)
        power=1./b
        while np.any(index):
            x+=(index%b)*power
            index//=b
            power/=b
        columns.append((x+offset)%1)
    return np.column_stack(columns)


def pool(n,seed,broad=False):
    u=halton(n,seed)
    inv=np.vectorize(NormalDist().inv_cdf,otypes=[float])
    v=np.clip(np.exp(.9*inv(u[:,0])),.2,6)
    k=np.exp(np.log(1e-4)+u[:,1]*np.log(30/1e-4)) if broad else np.clip(.8*np.exp(.65*inv(u[:,1])),.08,3)
    vol=v[:,None,None]/2
    q=Q[None,:,None]
    r=q/vol
    k=k[:,None,None]
    kd=.03
    gap=np.sqrt((r+k+kd)**2-4*r*kd)
    l1,l2=(-r-k-kd+gap)/2,(-r-k-kd-gap)/2
    on,after=np.minimum(T,1.),np.maximum(T-1.,0.)
    def pulse(rate):
        return np.expm1(rate*on)/rate*np.exp(rate*after)
    p1,p2=pulse(l1),pulse(l2)
    aq=q*((-r-k-l2)/gap*p1+(l1+r+k)/gap*p2)
    solid=q*k/gap*(p1-p2)
    z=solid.sum(axis=1)[:,-1]
    order=np.argsort(z)
    return ((aq/vol)[order],(q*pulse(-r)/vol)[order],np.log(v[order]),
            (on*q-aq-solid).sum(axis=1)[order][:,[2,4,5]], z[order], .5+.5*u[order,2])


def standardize(c,t,v,b,g):
    return np.concatenate([c@L,t@L]+([np.expand_dims(v/.25,-1),b/.12] if g=='WTGB' else []),axis=-1)


def design(p,weight,g):
    c,t,v,b,z,w=p
    w=np.asarray(w if weight=='U' else weight).reshape(-1,1)
    return standardize(w*c[:,0]+(1-w)*c[:,1],w*t[:,0]+(1-w)*t[:,1],v,b,g)


def infer(x,z,y):
    norm=np.sum(x*x,axis=1)
    result=[]
    for obs in y:
        score=x@obs-.5*norm
        prob=np.exp(score-score.max())
        prob/=prob.sum()
        lo,hi=np.searchsorted(np.cumsum(prob),[.05,.95])
        result.append((prob@z,z[lo],z[hi],1/(prob@prob)))
    return np.asarray(result)


def noise(seed):
    rng=np.random.default_rng(seed)
    return (rng.normal(0,.05,6)+rng.normal(0,.02),rng.normal(0,.05,6)+rng.normal(0,.02),
            rng.normal(0,.25),rng.normal(0,.12,3))


def evaluate(cases,p,use_alt):
    result=[]
    for g in GROUPS:
        model={w:design(p,w,g) for w in (*W,'U')}
        for w in W:
            obs=[]
            for i,(info,d,alt,b) in enumerate(cases):
                scene=alt if use_alt else d
                c,t=w*scene[0]+(1-w)*scene[1]
                for j in range(8):
                    e,f,h,k=noise(2911202600+100*i+j)
                    obs.append(standardize(c+e,t+f,np.log(.8)+h,b+k,g))
            predictions={key:infer(model[key],p[-2],obs) for key in dict.fromkeys((.8,.9,'U',w))}
            fits=dict(zip(METHODS,(predictions[key] for key in (.8,.9,'U',w)),strict=True))
            for i,(info,*_) in enumerate(cases):
                z=info['z']
                for j in range(8):
                    pos=i*8+j
                    for method,values in fits.items():
                        m,lo,hi,ess=values[pos]
                        result.append(dict(group=g,w=w,case=info['case'],rep=j,method=method,z=z,mean=m,
                                           lo=lo,hi=hi,ess=ess,error=m-z,covered=int(lo<=z<=hi),
                                           delta=m-fits['K'][pos,0]))
    assert all(r['delta']==0 for r in result if (r['w'],r['method']) in ((.8,'F'),(.9,'H')))
    return result


def summarize(rows):
    result=[]
    for g in GROUPS:
        for w in W:
            for m in METHODS:
                data=[r for r in rows if (r['group'],r['w'],r['method'])==(g,w,m)]
                e,hit,width,d=np.array([(r['error'],r['covered'],r['hi']-r['lo'],r['delta']) for r in data]).T
                result.append(dict(group=g,w=w,method=m,n=len(e),MAE=np.abs(e).mean(),bias=e.mean(),
                                   coverage=hit.mean(),width=width.mean(),delta=d.mean(),abs_delta=np.abs(d).mean()))
    return result


def diagnose(archive):
    items=list(archive.values())
    chosen=[min(range(len(items)), key=lambda i:abs(float(items[i]['final_z'])-z)) for z in (0.,.5,1.)]
    rows=[]
    for n,broad in ((16384,False),(131072,False),(131072,True)):
        for seed in (29112044,29112045):
            p=pool(n,seed,broad)
            x=design(p,.9,'WTGB')
            for i in chosen:
                info=items[i]
                d=load(info['id'])
                c,t=record(d,'effluent_day')
                b=boundary(d)
                v=np.log(float(info['volume']))
                obs=[]
                for j in range(8):
                    e,f,h,k=noise(61111020+100*i+j)
                    obs.append(standardize(c+e,t+f,v+h,b+k,'WTGB'))
                fit=infer(x,p[-2],obs)
                z=float(info['final_z'])
                rows.append(dict(case=info['id'],z=z,n=n,seed=seed,broad=broad,lower_support=p[-2].min(),
                                 upper_support=p[-2].max(),mean=fit[:,0].mean(),mae=np.abs(fit[:,0]-z).mean(),
                                 coverage=np.mean((fit[:,1]<=z)&(z<=fit[:,2]))))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forward_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    SOURCE, OUT = args.forward_dir, args.output_dir
    with open(SOURCE/'results/reference_cases.csv',encoding='utf-8-sig',newline='') as f:
        archive={r['id']:r for r in csv.DictReader(f) if r['status']=='complete'}
    if len(archive) != 48:
        parser.error("Run all 48 reference decks before the paired inversion.")
    OUT.mkdir(parents=True, exist_ok=False)
    cases,sources=build(archive)
    write('paired_cases.csv',[c[0] for c in cases])
    write('source_hashes.csv',sources)
    write('diagnostics.csv',diagnose(archive))
    summaries={}
    for key,n,seed,alt in [('main',65536,29112027,False),('repeat',65536,29112028,False),
                           ('fine',131072,29112027,False),('clock',65536,29112027,True)]:
        rows=evaluate(cases,pool(n,seed),alt)
        write(f'{key}_predictions.csv',rows)
        summaries[key]=summarize(rows)
        write(f'{key}_summary.csv',summaries[key])
        print(key, len(rows), flush=True)
    checks={'max_relative_closure':max(abs(c[0]['relative_closure']) for c in cases),
            'max_MAE_difference_pp':{k:100*max(abs(a['MAE']-b['MAE'])
                 for a,b in zip(summaries['main'],v,strict=True)) for k,v in summaries.items() if k!='main'}}
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
