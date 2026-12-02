"""Parameter draws and observation model for the original synthetic experiments."""
from pathlib import Path
import sys, os, json, time, hashlib, argparse, itertools
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.linalg import cholesky, solve_triangular

TIMES=np.array([.25,.5,1.,1.5,2.,3.])
PACKS=['C','T','G','B']
NAMES=['V','kp','cb','old','db','di']
CONTEXTS=[(v,d) for v in [.15,.5,.9] for d in [2.,20.]]

def sample(n, seed, vwidth, contrast):
    rng=np.random.default_rng(seed)
    # Bounded priors are declared design ranges, not fitted field distributions.
    v=np.clip(np.exp(rng.normal(0,vwidth,n)),.2,6.)
    kp=np.clip(np.exp(rng.normal(np.log(.8),.65,n)),.08,3.)
    return np.c_[v,kp,rng.uniform(.05,.6,n),rng.uniform(0,.8,n),
                 rng.normal(-8,1,n),rng.normal(-8-contrast,.4,n)]

def model(p,dt=.01,variant='base',recycle=0.):
    n=len(p);v,kp,cb,old,db,di=p.T
    if variant=='three_path':
        frac=np.array([.35,.35,.3]);q=np.array([.65,.25,.1]);obs=np.array([.8,.18,.02]);mult=np.array([.7,1.1,1.6])
    else:
        frac=np.array([.5,.5]);q=np.array([.8,.2]);obs=np.array([.9,.1]);mult=np.ones(2)
    nj=len(q);vol=v[:,None]*frac;rate=q[None,:]/vol
    k=kp[:,None]*mult;kd=.03;ko=.12
    # ai,ab,pi,pb,old,tracer,export_i,export_b,export_t
    x=np.zeros((n,nj,9));x[:,:,1]=cb[:,None]*vol;x[:,:,4]=old[:,None]*frac
    history=[];checks=[];unreacted=[];iso_approx=[]
    def deriv(x,pulse):
        ai,ab,pi,pb,r,tr,ei,eb,et=np.moveaxis(x,-1,0)
        oi=rate*ai;ob=rate*ab;ot=rate*tr
        # Recovered outflow is reinjected: only (1-r) crosses the system boundary.
        ii=(pulse+recycle*oi.sum(1))[:,None]*q if np.ndim(pulse) else (np.full(n,pulse)+recycle*oi.sum(1))[:,None]*q
        ib=((1-recycle)*cb+recycle*ob.sum(1))[:,None]*q
        it=(np.full(n,pulse)+recycle*ot.sum(1))[:,None]*q
        z=np.empty_like(x)
        z[:,:,0]=ii-oi-k*ai+kd*pi;z[:,:,2]=k*ai-kd*pi
        z[:,:,1]=ib-ob-k*ab+kd*pb+ko*r;z[:,:,3]=k*ab-kd*pb
        z[:,:,4]=-ko*r;z[:,:,5]=it-ot
        z[:,:,6]=(1-recycle)*oi;z[:,:,7]=(1-recycle)*ob;z[:,:,8]=(1-recycle)*ot
        return z
    for step in range(int(round(3/dt))):
        tm=step*dt;pulse=float(tm<1-1e-9)
        a=deriv(x,pulse);b=deriv(x+dt*a/2,pulse);c=deriv(x+dt*b/2,pulse);d=deriv(x+dt*c,pulse)
        x+=dt/6*(a+2*b+2*c+d)
        t=(step+1)*dt
        if np.any(np.isclose(t,TIMES,atol=dt/10)):
            ci=(x[:,:,0]/vol*obs).sum(1);ct=((x[:,:,0]+x[:,:,1])/vol*obs).sum(1)
            frac_i=ci/ct
            # Exact abundance mixing for fixed source endmembers; no isotope fractionation in base.
            r_i=.01118*(1+di/1000);r_b=.01118*(1+db/1000)
            h=frac_i*r_i/(1+r_i)+(1-frac_i)*r_b/(1+r_b)
            exact_delta=(h/(1-h)/.01118-1)*1000
            delta=db+(di-db)*frac_i
            iso_approx.append(np.max(abs(delta-exact_delta)))
            tracer=(x[:,:,5]/vol*obs).sum(1)
            ei=x[:,:,6].sum(1);eb=x[:,:,7].sum(1);total=ei+eb
            hf=ei/total*r_i/(1+r_i)+eb/total*r_b/(1+r_b)
            exact_de=(hf/(1-hf)/.01118-1)*1000
            de=db+(di-db)*ei/total
            iso_approx.append(np.max(abs(de-exact_de)))
            if variant=='isotope_bias': delta+=.8*(1-np.exp(-t))
            history.append(np.c_[ct,delta,tracer,total,de])
            checks.append(np.max(np.abs((x[:,:,0]+x[:,:,2]+x[:,:,6]).sum(1)-min(t,1))))
            checks.append(np.max(np.abs((x[:,:,1]+x[:,:,3]+x[:,:,4]+x[:,:,7]).sum(1)-(cb*v+old+(1-recycle)*cb*t))))
            unreacted.append(x[:,:,0].sum(1))
    h=np.stack(history,1)
    y={'W':h[:,:,0], 'C':np.c_[h[:,:,1],db,di], 'T':h[:,:,2],
       'G':np.c_[np.log(v),old,cb], 'B':h[:,[2,4,5],3:5].reshape(n,-1)}
    target=x[:,:,2].sum(1)
    net=target+x[:,:,3].sum(1)+x[:,:,4].sum(1)-old
    stats={'max_source_balance_error':float(max(checks)), 'min_state':float(x.min()),
           'max_injected_target':float(target.max()),'max_delta_linearization_error_permille':float(max(iso_approx)),
           'variant':variant,'recycle':recycle}
    return y,np.c_[target,net],stats

def covariance(name, dim):
    if name in ['W','T']: return .05**2*np.eye(dim)+.02**2*np.ones((dim,dim))
    if name=='C':
        z=np.diag([.8**2]*6+[.4**2]*2);z[:6,:6]+=.25**2;return z
    if name=='G': return np.diag(np.array([.25,.15,.05])**2)
    return np.diag(np.tile([.12,1.],3)**2)

def cost(mask,prices=None):
    prices=np.array([2,2,3,5]) if prices is None else np.asarray(prices)
    bits=np.array([(mask>>i)&1 for i in range(4)])
    return float(1+bits@prices-.25*bits[0]*bits[1])

def observe(means,seed):
    rng=np.random.default_rng(seed);out={}
    for name,z in means.items():
        l=cholesky(covariance(name,z.shape[1]),lower=True)
        out[name]=z+rng.normal(size=z.shape)@l.T
    return out

def marginal_isotope_likelihood(prior_y,obs,use_c,use_b,contrast):
    """Analytically integrate shared Gaussian endmembers; rank-2 Woodbury update.
    Endmember measurements are conditioned on only when C is purchased.
    Joint C/B handling avoids falsely treating their source uncertainty as independent.
    """
    npart=len(prior_y['W']);nt=len(obs['W'])
    if not(use_c or use_b):return np.zeros((nt,npart))
    db=prior_y['C'][:,-2];di=prior_y['C'][:,-1]
    blocks=[];values=[];covs=[]
    if use_c:
        blocks.append((prior_y['C'][:,:6]-db[:,None])/(di-db)[:,None]);values.append(obs['C'][:,:6])
        covs.append(.8**2*np.eye(6)+.25**2*np.ones((6,6)))
    if use_b:
        blocks.append((prior_y['B'][:,1::2]-db[:,None])/(di-db)[:,None]);values.append(obs['B'][:,1::2]);covs.append(np.eye(3))
    from scipy.linalg import block_diag
    f=np.concatenate(blocks,axis=1);y=np.concatenate(values,axis=1)
    inv=np.linalg.inv(block_diag(*covs));a=1-f;b=f
    va=1.;vb=.16;ma=np.full(nt,-8.);mb=np.full(nt,-8-contrast)
    if use_c:
        ma+=1/1.16*(obs['C'][:,-2]+8);mb+=.5*(obs['C'][:,-1]+8+contrast)
        va=1*.16/1.16;vb=.08
    aa=np.einsum('ni,ij,nj->n',a,inv,a);ab=np.einsum('ni,ij,nj->n',a,inv,b);bb=np.einsum('ni,ij,nj->n',b,inv,b)
    m00=aa+1/va;m11=bb+1/vb;det=m00*m11-ab**2
    ya=y@inv@a.T;yb=y@inv@b.T;yy=np.einsum('ni,ij,nj->n',y,inv,y)[:,None]
    ra=ya-ma[:,None]*aa-mb[:,None]*ab;rb=yb-ma[:,None]*ab-mb[:,None]*bb
    rr=yy-2*ma[:,None]*ya-2*mb[:,None]*yb+ma[:,None]**2*aa+2*ma[:,None]*mb[:,None]*ab+mb[:,None]**2*bb
    quad=rr-(m11*ra**2-2*ab*ra*rb+m00*rb**2)/det
    return -.5*(quad+np.log(det*va*vb)[None,:])

def infer(prior_y,targets,obs,chunk=32,contrast=None):
    n=len(obs['W']);npart=len(targets);out=np.zeros((16,n,7))
    idx=np.argsort(targets[:,0]);sy=targets[idx,0]
    transformed={}
    if contrast is None:raise ValueError('Declared endmember context is required')
    # C and B isotope data share latent endmembers and must be integrated jointly.
    for name in ['W','T','G','B']:
        z=prior_y[name]
        ob=obs[name]
        if name=='B':z=z[:,0::2];ob=ob[:,0::2]
        cov=.12**2*np.eye(3) if name=='B' else covariance(name,z.shape[1])
        l=cholesky(cov,lower=True)
        a=solve_triangular(l,z.T,lower=True).T
        b=solve_triangular(l,ob.T,lower=True).T
        transformed[name]=(a,b)
    for start in range(0,n,chunk):
        end=min(n,start+chunk);ll={}
        for name,(a,b) in transformed.items():
            b=b[start:end];ll[name]=-.5*np.maximum((b*b).sum(1)[:,None]+(a*a).sum(1)[None,:]-2*b@a.T,0)
        subset={k:v[start:end] for k,v in obs.items()}
        iso={(c,b):marginal_isotope_likelihood(prior_y,subset,c,b,contrast) for c,b in [(False,False),(True,False),(False,True),(True,True)]}
        for mask in range(16):
            z=ll['W'].copy()
            for j,name in enumerate(PACKS):
                if mask>>j&1 and name!='C':z+=ll[name]
            z+=iso[(bool(mask&1),bool(mask&8))]
            z-=logsumexp(z,axis=1)[:,None];w=np.exp(z)
            mean=w@targets[:,0];var=np.maximum(w@(targets[:,0]**2)-mean**2,1e-12)
            cdf=np.cumsum(w[:,idx],axis=1)
            lo=sy[np.argmax(cdf>=.05,axis=1)];hi=sy[np.argmax(cdf>=.95,axis=1)]
            out[mask,start:end]=np.c_[mean,lo,hi,1/(w*w).sum(1),var,w@targets[:,1],-.5*np.log(var)]
    return out

def metrics(pred,y):
    err=pred[:,0]-y[:,0]
    return {'mae':float(np.mean(np.abs(err))), 'rmse':float(np.sqrt(np.mean(err**2))),
            'coverage90':float(np.mean((y[:,0]>=pred[:,1])&(y[:,0]<=pred[:,2]))),
            'width90':float(np.mean(pred[:,2]-pred[:,1])), 'overestimate_gt_0_1':float(np.mean(err>.1)),
            'p95_abs_error':float(np.quantile(np.abs(err),.95)), 'ess_p10':float(np.quantile(pred[:,3],.1)),
            'ess_median':float(np.median(pred[:,3])), 'net_mae':float(np.mean(abs(pred[:,5]-y[:,1]))),
            'gaussian_entropy_reduction_score':float(pred[:,6].mean())}

def run(pilot=False):
    cfg={'pilot':pilot,'nprior':4096 if pilot else 16384,'ndesign':32 if pilot else 128,
         'ntest':64 if pilot else 256,'seeds':[17] if pilot else [17,43,91], 'dt':.01,
         'contexts':CONTEXTS,'target':'injected-source carbon retained in minerals at t=3',
         'data_type':'synthetic reduced-model experiments; not field validation'}
    folder=ROOT/('pilot' if pilot else 'main');folder.mkdir(exist_ok=True)
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    configpath=folder/'config.json'
    full=dict(cfg,code_sha256=digest,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    if configpath.exists():
        old=json.loads(configpath.read_text())
        if old['code_sha256']!=digest:raise RuntimeError('Code changed: preserve run and use a new run directory')
    else:configpath.write_text(json.dumps(full,indent=2),encoding='utf-8')
    rows=[];start=time.perf_counter()
    for ci,(vw,de) in enumerate(CONTEXTS):
        for seed in cfg['seeds']:
            dest=folder/f'context{ci}_seed{seed}.npz'
            if dest.exists():
                saved=np.load(dest);pdsg,ptest,yd,yt=saved['pred_design'],saved['pred_test'],saved['target_design'],saved['target_test']
            else:
                prior=sample(cfg['nprior'],10000+seed,vw,de)
                design=sample(cfg['ndesign'],20000+seed,vw,de)
                test=sample(cfg['ntest'],30000+seed,vw,de)
                yp,tp,sp=model(prior);ydm,yd,sd=model(design);ytm,yt,st=model(test)
                od=observe(ydm,40000+seed);ot=observe(ytm,50000+seed)
                pdsg=infer(yp,tp,od,contrast=de);ptest=infer(yp,tp,ot,contrast=de)
                np.savez_compressed(dest,prior_parameters=prior,design_parameters=design,test_parameters=test,
                    target_prior=tp,target_design=yd,target_test=yt,pred_design=pdsg,pred_test=ptest,
                    **{'prior_'+k:v for k,v in yp.items()},**{'observed_design_'+k:v for k,v in od.items()},
                    **{'observed_test_'+k:v for k,v in ot.items()})
                (folder/f'context{ci}_seed{seed}_balance.json').write_text(json.dumps([sp,sd,st],indent=2))
            for split,pred,y in [('design',pdsg,yd),('test',ptest,yt)]:
                for mask in range(16):
                    rows.append(dict(context=ci,volume_prior_sd=vw,source_contrast=de,seed=seed,split=split,mask=mask,
                        combination='W'+''.join(name for j,name in enumerate(PACKS) if mask>>j&1),cost=cost(mask),
                        n=len(y),**metrics(pred[mask],y)))
            pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
            print(json.dumps({'completed_context':ci,'seed':seed,'elapsed_s':round(time.perf_counter()-start,1)},ensure_ascii=True),flush=True)
    (folder/'COMPLETED.json').write_text(json.dumps({'elapsed_s':time.perf_counter()-start,'runs':len(CONTEXTS)*len(cfg['seeds']),
        'code_sha256':digest,'numpy':np.__version__,'python':sys.version,'metrics_rows':len(rows)},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--main',action='store_true');a=ap.parse_args()
    run(pilot=a.pilot)
