from pathlib import Path
import sys,json
N=Path(__file__).resolve().parent;OLD=N.parent/'historical/base_model'
sys.path.insert(0,str(OLD));from model import *
from integration import gaussian_w,stats
import pandas as pd
from scipy.stats import qmc
from scipy.special import ndtri
MASKS=np.array([0,2,4,6,8,10,12,14],dtype=np.int64)
@njit(cache=True)
def single_features(p):
    v,k=p[:2];r=1/v;kd=.03;a=-r-k;sm=r+k+kd;gap=np.sqrt(sm*sm-4*r*kd)
    l1,l2=(-sm+gap)/2,(-sm-gap)/2;h1,h2,g=(a-l2)/gap,(l1-a)/gap,k/gap
    y=np.zeros(27);target=0.
    for i,t in enumerate(TIMES):
        on,after=min(t,1.),max(t-1,0.)
        p1,p2=integral(l1,on)*np.exp(l1*after),integral(l2,on)*np.exp(l2*after)
        aq=h1*p1+h2*p2;solid=g*(p1-p2)
        y[i]=aq/v;y[6+i]=integral(-r,on)*np.exp(-r*after)/v
        if i in [2,4,5]:y[15+(0 if i==2 else i-3)]=on-aq-solid
        if i==5:target=solid
    y[12]=np.log(v)
    return y,target
def pool(seed,structure):
    u=qmc.Sobol(2,scramble=True,seed=seed).random_base2(14)
    params=np.c_[np.clip(np.exp(.9*ndtri(u[:,0])),.2,6),np.clip(.8*np.exp(.65*ndtri(u[:,1])),.08,3),np.zeros((len(u),2))]
    if structure=='dual':y,z=batch_features(params);z=z[:,0]
    else:
        pairs=[single_features(p) for p in params];y=np.array([p[0] for p in pairs]);z=np.array([p[1] for p in pairs])
    order=np.argsort(z);return y[order],z[order]
@njit(cache=True,nogil=True)
def infer(y,z,obs):
    ans=np.empty((len(obs),len(MASKS),6));fit=np.empty((len(obs),len(MASKS),6));logs=np.empty(len(z))
    for row,o in enumerate(obs):
        base=np.empty((len(z),4))
        for i,p in enumerate(y):
            base[i,0]=gaussian_w(p,o,0);base[i,1]=gaussian_w(p,o,6)
            base[i,2]=-.5*(p[12]-o[12])**2/.0625
            base[i,3]=-.5*np.sum((p[15:18]-o[15:18])**2)/.0144
        for j,m in enumerate(MASKS):
            for i in range(len(z)):logs[i]=base[i,0]+(base[i,1] if m&2 else 0)+(base[i,2] if m&4 else 0)+(base[i,3] if m&8 else 0)
            maxlog=logs.max();ans[row,j],_=stats(logs,z,np.arange(len(z)),len(z),maxlog)
            w=np.exp(logs-maxlog);w/=w.sum()
            for t in range(6):fit[row,j,t]=np.sum(w*y[:,t])
    return ans,fit
def observations_from_forward(forward, cases):
    observations, truth, raws = [], [], []
    for index, case in enumerate(cases.itertuples()):
        data = pd.read_csv(forward/'reference_runs'/case.id/'mass_and_observation.csv')
        raw = np.zeros(29)
        raw[:6] = np.interp(TIMES, data.effluent_day, data.DIC)
        raw[6:12] = np.interp(TIMES, data.effluent_day, data.tracer)
        raw[12] = np.log(case.volume)
        raw[15:18] = np.interp([1, 2, 3], data.day, data.out / .01)
        for rep in range(8):
            rng = np.random.default_rng(61111020+100*index+rep)
            observed = raw.copy()
            observed[:6] += rng.normal(0,.05,6)+rng.normal(0,.02)
            observed[6:12] += rng.normal(0,.05,6)+rng.normal(0,.02)
            observed[12] += rng.normal(0,.25)
            observed[15:18] += rng.normal(0,.12,3)
            observations.append(observed)
            truth.append(case.final_z)
            raws.append(raw)
    return np.array(observations), np.array(truth), np.array(raws)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--forward-dir", type=Path, required=True)
    parser.add_argument("--write-dir", type=Path, required=True)
    args = parser.parse_args()
    cases = pd.read_csv(args.forward_dir/'results/reference_cases.csv')
    if len(cases) != 48 or not (cases.status == 'complete').all():
        parser.error("Run all 48 reference decks before the paper inversion.")
    args.write_dir.mkdir(parents=True, exist_ok=False)
    ident = [dict(id=case.id, family=case.family, rep=i) for case in cases.itertuples() for i in range(8)]
    observations, truth, raws = observations_from_forward(args.forward_dir, cases)
    rows=[]
    for structure in ['single','dual']:
        preds=[];prior_ranges=[]
        for q in range(2):
            path=args.write_dir/f'reference_{structure}_q{q}.npz'
            y,z=pool(61111500+q,structure);prior_ranges.append([float(z.min()),float(z.max())])
            p,fit=infer(y,z,observations);np.savez_compressed(path,p=p,fit=fit,truth=truth,masks=MASKS)
            preds.append(p)
            for i,meta in enumerate(ident):
                for k,m in enumerate(MASKS):
                    if structure == 'single' and m != 14:
                        continue
                    err=p[i,k,0]-truth[i]
                    rows.append(dict(**meta,structure=structure,pool=q,mask=m,true_z=truth[i],mean=p[i,k,0],lo=p[i,k,1],hi=p[i,k,2],error=err,abs_error=abs(err),within_node_target_range=bool(z.min()<=truth[i]<=z.max()),covered=bool(p[i,k,1]<=truth[i]<=p[i,k,2]),over=bool(err>.1),width=p[i,k,2]-p[i,k,1],dic_fit_rmse=float(np.sqrt(np.mean((fit[i,k]-raws[i,:6])**2)))))
            print('Reference inversion',structure,q,flush=True)
        (args.write_dir/f'reference_{structure}_numerics.json').write_text(json.dumps({'node_target_ranges':prior_ranges,'max_mean_difference':float(abs(preds[0][...,0]-preds[1][...,0]).max()),'mean_sensitive_count':int((abs(preds[0][...,0]-preds[1][...,0])>.002).sum()),'endpoint_sensitive_count':int((abs(preds[0][...,1:3]-preds[1][...,1:3]).max(-1)>.005).sum())},indent=2))
    d=pd.DataFrame(rows);d.to_csv(args.write_dir/'reference_predictions.csv',index=False)
    summary=d.groupby(['structure','pool','family','mask']).agg(n=('id','size'),systems=('id','nunique'),mae=('abs_error','mean'),bias=('error','mean'),coverage=('covered','mean'),over=('over','mean'),width=('width','mean'),dic_rmse=('dic_fit_rmse','mean')).reset_index()
    summary.to_csv(args.write_dir/'reference_metrics.csv',index=False)
if __name__=='__main__':main()
